# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Discover a deployment identity once, before an AMTB service becomes ready.

This verifies the currently implemented TP2/SIO tree lane. It neither
hashes large weights nor infers online load from a cached hardware snapshot.
File and topology reads belong to deployment preparation, never a proposal.
"""

import hashlib
import json
import os
import platform
import subprocess
from pathlib import Path

import regex as re

WORKLOAD_SCOPE = "csv-columnmap-v1"


def source_digest(paths) -> str:
    digest = hashlib.sha256()
    for path in paths:
        content = Path(path).read_bytes()
        digest.update(len(content).to_bytes(8, "big"))
        digest.update(content)
    return digest.hexdigest()


def validate_sio_topology(text: str, visible: str, tp: int) -> str:
    """Validate the actual selected pair; physical pair IDs are not a profile key."""
    if tp != 2 or not isinstance(visible, str):
        raise ValueError("Calibrated AMTB currently requires an explicit TP2 pair")
    fields = visible.split(",")
    if len(fields) != tp or any(not value.strip().isdigit() for value in fields):
        raise ValueError("ASCEND_RT_VISIBLE_DEVICES must identify exactly two physical chips")
    pair = tuple(int(value.strip()) for value in fields)
    if len(set(pair)) != tp:
        raise ValueError("TP2 physical chips must differ")
    lines = [line.split() for line in text.splitlines() if line.strip()]
    header = next((line for line in lines if all(re.fullmatch(r"Phy-ID\d+", cell) for cell in line)), None)
    if header is None:
        raise ValueError("Cannot identify the physical topology header")
    columns = {int(cell.removeprefix("Phy-ID")): index for index, cell in enumerate(header)}
    rows = {
        int(line[0].removeprefix("Phy-ID")): line[1:]
        for line in lines
        if len(line) == len(header) + 1 and re.fullmatch(r"Phy-ID\d+", line[0])
    }
    try:
        if any(rows[left][columns[right]] != "SIO" for left, right in (pair, pair[::-1])):
            raise ValueError("The selected TP2 chips do not have a bidirectional SIO link")
    except (KeyError, IndexError) as error:
        raise ValueError("Selected physical chips are absent from the actual topology") from error
    return "tp2-local-SIO"


def _multimodal_identity(config) -> dict | None:
    """Bind the actual encoder/input mode once during worker startup."""
    mm_config = config.multimodal_config
    if mm_config is None:
        return None

    from vllm.multimodal import MULTIMODAL_REGISTRY

    info = MULTIMODAL_REGISTRY.get_processing_info(config)
    return {
        "language_model_only": mm_config.language_model_only,
        "effective_limits": dict(sorted(info.allowed_mm_limits.items())),
        "enable_mm_embeds": mm_config.enable_mm_embeds,
        "skip_mm_profiling": mm_config.skip_mm_profiling,
    }


def _model_identity(config) -> str:
    """Bind configured assets and multimodal execution, not weight-file contents.

    Local deployment assets must remain immutable under this identity. A new
    weight release needs a versioned path or explicit revision and calibration.
    """
    payload = {
        "model": config.model,
        "revision": config.revision,
        "config": config.hf_config.to_dict(),
        "multimodal": _multimodal_identity(config),
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str).encode()
    return "configured-model-sha256:" + hashlib.sha256(encoded).hexdigest()


def _cann_version() -> str:
    root = Path(os.environ.get("ASCEND_HOME_PATH", "/usr/local/Ascend/ascend-toolkit/latest"))
    info = root / (platform.machine() + "-linux") / "ascend_toolkit_install.info"
    values = dict(line.split("=", 1) for line in info.read_text().splitlines() if "=" in line)
    if not values.get("version") or not values.get("innerversion"):
        raise ValueError("The actual CANN installation has no complete version identity")
    return values["version"] + "/" + values["innerversion"]


def _execution_environment() -> dict[str, str]:
    """Snapshot external runtime settings once at worker deployment.

    These existing SDK/kernel/thread controls change communication or execution
    costs. Preserve their exact configured values; an absent setting delegates
    to the runtime default, which need not equal a particular explicit value.
    Settings must remain static for the worker lifetime. This records the
    configured expansion mode, not an inference about HCCL's selected algorithm.
    """
    result = {}
    for name in (
        "HCCL_OP_EXPANSION_MODE",
        "HCCL_DETERMINISTIC",
        "LCCL_DETERMINISTIC",
        "HCCL_BUFFSIZE",
        "HCCL_ALGO",
        "OMP_NUM_THREADS",
        "FLA_USE_FAST_OPS",
    ):
        value = os.environ.get(name)
        result["env." + name] = "default" if value is None else "set:" + value
    return result


def backend_source_files(tree: Path) -> tuple[Path, ...]:
    """Bind production tree kernels/state once at startup, never per proposal."""
    ascend_root = tree.parents[3]
    # These are the actual Python packages selected by the worker. Reading
    # source bytes avoids importing scheduler/allocator owners into a worker
    # merely to discover their implementation identity.
    return (
        tuple(sorted(tree.glob("*.py")))
        + tuple(sorted((ascend_root / "ops/triton/spec_decode/tree").glob("*.py")))
        + tuple(sorted((ascend_root / "ops").glob("stable_*.py")))
        + tuple(
            ascend_root / path
            for path in (
                "core/amtb_reservation.py",
                "core/tree_scheduler.py",
                "core/tree_prefill.py",
                "worker/v2/model_runner.py",
                "worker/worker.py",
                "ascend_config.py",
                "worker/v2/input_batch.py",
                "worker/v2/states.py",
                "worker/v2/attn_utils.py",
                "worker/v2/model_states/tree_mamba_hybrid.py",
                "worker/v2/spec_decode/dflash/speculator.py",
                "patch/platform/patch_mamba_manager.py",
                "ops/triton/spec_decode/fused_spec_prep.py",
                "ops/gdn.py",
                "ops/gdn_attn_builder.py",
                "ops/gdn_tree_triton.py",
                "attention/attention_v1.py",
                "ops/linear.py",
                "ops/layernorm.py",
                "models/qwen3_5_vl.py",
            )
        )
    )


def discover_deployment_identity(vllm_config, kv_cache_config, device) -> dict:
    # Worker-isolated imports: no SDK initialization in the host-only parser.
    import torch
    import torch_npu
    import triton
    import vllm

    config = vllm_config
    backend_files = backend_source_files(Path(__file__).resolve().parent)
    core_root = Path(vllm.__file__).resolve().parent
    core_files = tuple(
        core_root / path
        for path in (
            "v1/engine/core.py",
            "v1/outputs.py",
            "v1/core/sched/scheduler.py",
            "v1/core/sched/output.py",
            "v1/core/kv_cache_manager.py",
            "v1/core/single_type_kv_cache_manager.py",
            "v1/core/kv_cache_coordinator.py",
            "v1/core/kv_cache_planning.py",
            "v1/worker/gpu/model_runner.py",
            "v1/worker/gpu/input_batch.py",
            "v1/worker/worker_base.py",
            "v1/executor/multiproc_executor.py",
            "distributed/device_communicators/shm_broadcast.py",
            "distributed/device_communicators/shm_tensor_arena.py",
            "v1/worker/gpu/spec_decode/utils.py",
            "v1/worker/gpu/spec_decode/dflash/utils.py",
            "model_executor/layers/vocab_parallel_embedding.py",
            "model_executor/layers/linear.py",
            "model_executor/layers/layernorm.py",
            "model_executor/models/qwen3_5.py",
            "third_party/flash_linear_attention/ops/fused_recurrent.py",
            "third_party/flash_linear_attention/ops/op.py",
        )
    )
    try:
        topology = subprocess.run(
            ["npu-smi", "info", "-t", "topo"], capture_output=True, text=True, timeout=15, check=True
        ).stdout
    except subprocess.SubprocessError as error:
        raise ValueError("Cannot read the actual NPU topology at deployment") from error
    tp = config.parallel_config.tensor_parallel_size
    from vllm_ascend.ascend_config import get_ascend_config, get_tree_spec_config

    tree_config = get_tree_spec_config(config)
    from .node_profile import resolve_node_selector

    return {
        "target": _model_identity(config.model_config),
        "draft": _model_identity(config.speculative_config.draft_model_config),
        "backend_revision": source_digest(backend_files) + ":node-selector=" + resolve_node_selector(tree_config),
        "device_type": torch.npu.get_device_name(device),
        "topology": validate_sio_topology(topology, os.environ.get("ASCEND_RT_VISIBLE_DEVICES", ""), tp),
        "tp": tp,
        "dtype": str(config.model_config.dtype),
        "attention_backend": "ascend-native-fia-gdn",
        "execution_mode": (
            "eager-synchronous-isolated-complete-prefill"
            if getattr(tree_config, "amtb_profile", None) not in (None, "fixed_nodes24_v1", "fixed_nodes15_v1")
            else "eager-synchronous-native-prefill"
        ),
        "runtime_versions": {
            "torch": str(torch.__version__),
            "torch_npu": str(torch_npu.__version__),
            "triton": str(triton.__version__),
            "vllm": str(vllm.__version__),
            "cann": _cann_version(),
            "native_execution_sha256": source_digest(core_files),
            "target_numerics": get_ascend_config().target_numerics,
            **_execution_environment(),
        },
        "resource_limits": {
            "max_tree_budget": tree_config.amtb_max_budget or tree_config.budget,
            "max_model_len": config.model_config.max_model_len,
            "max_num_seqs": config.scheduler_config.max_num_seqs,
            "num_blocks": kv_cache_config.num_blocks,
            "live_reclaim_enabled": bool(getattr(tree_config, "amtb_live_reclaim", False)),
        },
        "workload": getattr(tree_config, "amtb_workload_scope", WORKLOAD_SCOPE),
    }
