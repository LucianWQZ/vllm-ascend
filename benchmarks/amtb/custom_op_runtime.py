# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Register the complete pinned operator package before importing torch."""

import json
import os
import sys
from pathlib import Path

_PREPARED_VENDOR = None


def check_custom_op_package(source_root=None):
    """Check required Ascend 910B/93 assets before importing the model runtime."""
    root = Path(source_root) if source_root is not None else Path(__file__).resolve().parents[2]
    vendor = root / "vllm_ascend/_cann_ops_custom/vendors/custom_transformer"
    tbe = vendor / "op_impl/ai_core/tbe"
    directories = [vendor / name for name in ("bin", "op_api", "op_impl", "op_proto", "scripts")]
    files = [
        vendor / "version.info",
        vendor / "op_api/lib/libcust_opapi.so",
        tbe / "config/ascend910_93/aic-ascend910_93-ops-info.json",
        tbe / "kernel/config/ascend910_93/binary_info_config.json",
        tbe / "kernel/config/ascend910_93/add_rms_norm_bias.json",
    ]
    missing = [str(path) for path in directories if not path.is_dir()]
    missing += [str(path) for path in files if not path.is_file()]
    if not missing:
        config = tbe / "kernel/config/ascend910_93/add_rms_norm_bias.json"
        try:
            binaries = json.loads(config.read_text())["binList"]
            if not binaries:
                raise ValueError("empty AddRmsNormBias binary list")
            for row in binaries:
                metadata = tbe / "kernel" / row["binInfo"]["jsonFilePath"]
                if not metadata.is_file():
                    missing.append(str(metadata))
                    continue
                info = json.loads(metadata.read_text())
                binary = metadata.parent / (info["binFileName"] + info["binFileSuffix"])
                if not binary.is_file():
                    missing.append(str(binary))
        except (OSError, ValueError, KeyError, TypeError) as error:
            raise RuntimeError(f"Invalid custom OPP metadata below {vendor}: {error}") from error
    if missing:
        raise RuntimeError(
            "Incomplete custom OPP package: install the complete matching custom_transformer "
            "vendor, including op_impl kernels and SoC configuration; copying API .so files "
            "alone is insufficient. Missing: " + ", ".join(missing)
        )
    return vendor.resolve()


def prepare_custom_op_environment():
    global _PREPARED_VENDOR
    torch_loaded = "torch" in sys.modules or "torch_npu" in sys.modules
    if _PREPARED_VENDOR is not None:
        entries = os.environ.get("ASCEND_CUSTOM_OPP_PATH", "").split(":")
        if not entries or entries[0] != _PREPARED_VENDOR:
            raise RuntimeError("Custom OPP registration changed after its early binding")
        return dict(vendor=_PREPARED_VENDOR, prepared_before_torch=True, reused=True)
    if torch_loaded:
        raise RuntimeError("Start this benchmark before importing torch or torch_npu")
    # This import contains only argparse, JSON and path helpers. Its complete
    # package check also verifies the referenced SoC kernel binaries.
    vendor = check_custom_op_package()
    api = Path(vendor) / "op_api/lib"
    os.environ["ASCEND_CUSTOM_OPP_PATH"] = str(vendor)
    os.environ["LD_LIBRARY_PATH"] = str(api) + ":" + os.environ.get("LD_LIBRARY_PATH", "")
    _PREPARED_VENDOR = str(vendor)
    receipt = dict(vendor=str(vendor), prepared_before_torch=True, reused=False)
    print("AMTB custom OPP binding: " + str(vendor), flush=True)
    return receipt
