# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Fixed-budget node selection frontend; general benchmark options are forwarded."""

import argparse
import json
import sys
from pathlib import Path

NUMERICS = "qwen3_5_fixed64_ba16_norm16_q1b16kv128_v6"
DEFAULT_BUDGET = 15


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


def continuous_argv(argv):
    parser = argparse.ArgumentParser(
        allow_abbrev=False,
        description="AMTB ON selects history at the chosen budget; OFF uses that native physical budget. "
        "Pass model, draft, inputs, output and --run as in run_continuous.py.",
    )
    parser.add_argument("--amtb", choices=("OFF", "ON"), default="OFF")
    parser.add_argument(
        "--budget",
        type=int,
        choices=(15, 24),
        default=DEFAULT_BUDGET,
        help="Valid non-root candidate nodes per request; physical capacity matches",
    )
    parser.add_argument(
        "--node-selector",
        choices=("native", "history_direct_v1", "history_pair15_v1", "conditional_execution_identity_v1"),
        help=argparse.SUPPRESS,
    )
    parser.add_argument("--context", type=int, choices=(2048,), default=2048)
    parser.add_argument("--max-num-seqs", type=int, choices=range(1, 9), default=8)
    args, forwarded = parser.parse_known_args(argv)
    bound = {
        "--budget",
        "--native-budget",
        "--fixed-budget",
        "--hard-budget-cap",
        "--amtb-profile",
        "--calibration-profile",
        "--target-numerics",
        "--tree-backend",
        "--target-only",
        "--reference-candidates",
        "--live-reclaim",
        "--context",
        "--max-num-seqs",
        "--node-selector",
    }
    flags = [token.split("=", 1)[0] for token in forwarded if token.startswith("--")]
    # The delegated parser permits abbreviations: reject every prefix of a
    # bound option as well, so forwarding cannot override this fixed profile.
    invalid = [flag for flag in flags if any(option.startswith(flag) for option in bound)]
    if invalid:
        parser.error("The node frontend binds these options: " + ", ".join(invalid))
    if args.amtb == "OFF" and args.node_selector not in (None, "native"):
        parser.error("History node selection requires AMTB ON")
    result = [
        "--amtb",
        args.amtb,
        "--native-budget",
        str(args.budget),
        "--tree-backend",
        "megatree",
        "--target-numerics",
        NUMERICS,
        "--context",
        str(args.context),
        "--max-num-seqs",
        str(args.max_num_seqs),
    ]
    if args.amtb == "ON":
        result += ["--amtb-profile", f"fixed_nodes{args.budget}_v1"]
        if args.budget == 15 and args.node_selector is None:
            result += ["--node-selector", "history_pair15_v1"]
        elif args.node_selector is not None:
            result += ["--node-selector", args.node_selector]
    return result + forwarded


def main():
    argv = continuous_argv(sys.argv[1:])
    if "--run" in argv:
        try:
            from custom_op_runtime import prepare_custom_op_environment

            prepare_custom_op_environment()
        except RuntimeError as error:
            raise SystemExit(str(error)) from error
    from run_continuous import main as run_continuous_main

    sys.argv = [str(Path(__file__).with_name("run_continuous.py")), *argv]
    return run_continuous_main()


if __name__ == "__main__":
    raise SystemExit(main())
