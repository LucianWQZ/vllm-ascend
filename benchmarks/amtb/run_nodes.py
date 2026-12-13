# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Fixed-budget node selection frontend; general benchmark options are forwarded."""

import argparse
import sys
from pathlib import Path

NUMERICS = "qwen3_5_fixed64_ba16_norm16_q1b16kv128_v6"
DEFAULT_BUDGET = 24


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
        choices=("native", "history_direct_v1", "conditional_execution_identity_v1"),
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
        if args.node_selector is not None:
            result += ["--node-selector", args.node_selector]
    return result + forwarded


def main():
    argv = continuous_argv(sys.argv[1:])
    from run_continuous import main as run_continuous_main

    sys.argv = [str(Path(__file__).with_name("run_continuous.py")), *argv]
    return run_continuous_main()


if __name__ == "__main__":
    raise SystemExit(main())
