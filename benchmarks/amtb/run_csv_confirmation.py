#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Replay the public CSV48 recipe; default prints commands without running them."""

import argparse
import ast
import contextlib
import io
import json
import math
import subprocess
import sys
import tempfile
import time
import types
import unittest
from pathlib import Path
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
SEED = 202612060100
LAYOUT_SEED = 202612060200
COHORTS = 6
COHORTS_PER_SERVICE = 2
TECHNICAL_REPEATS = 2
ROLE_ORDERS = (("OFF", "ON", "STATIC15"), ("ON", "STATIC15", "OFF"), ("STATIC15", "OFF", "ON"))


def service_orders(services=3, static_budget=15):
    if type(services) is not int or services not in (3, 6):
        raise ValueError("Use exactly 3 or 6 independent 16-request service groups")
    if type(static_budget) is not int or static_budget not in (15, 24, 32):
        raise ValueError("Use a native static budget of 15, 24 or 32")
    return tuple(
        tuple(
            f"STATIC{static_budget}" if role == "STATIC15" else role for role in ROLE_ORDERS[index % len(ROLE_ORDERS)]
        )
        for index in range(services)
    )


def gains(rows, static_role="STATIC15"):
    return {
        role: rows["ON"]["throughput_tokens_s"] / rows[role]["throughput_tokens_s"] - 1 for role in ("OFF", static_role)
    }


def summarize_output(output, service_count=3, static_budget=15):
    """Accounting of producer-qualified results, not a raw-result safety reader."""
    totals = {
        role: dict(complete_hot_service_wall_s=0.0, visible_tokens=0)
        for role in service_orders(service_count, static_budget)[0]
    }
    services, source = [], None
    for index, order in enumerate(service_orders(service_count, static_budget)):
        name, rows, inputs = f"S{index:02d}", {}, None
        for role in order:
            result = json.loads((Path(output) / f"{name}_{role.lower()}" / "results.json").read_text())
            if not all(result.get(k) is True for k in ("passed", "all_quality_before_cost_comparison")) or (
                result["role"],
                result["workload"],
                result["distinct_requests"],
                result["technical_repeats"],
            ) != (role, "columnmap", 16, TECHNICAL_REPEATS):
                raise ValueError("Complete producer-qualified CSV role required")
            current = result["loaded_source_identity"]
            if not current or (source is not None and source != current):
                raise ValueError("Missing or different recorded source identity")
            source = current
            summary = result["summary"]
            wall, tokens = summary["complete_hot_service_wall_s"], summary["visible_tokens"]
            if not (
                type(wall) in (int, float) and math.isfinite(wall) and wall > 0 and type(tokens) is int and tokens > 0
            ):
                raise ValueError("Finite positive complete hot wall and integer visible tokens required")
            if not result["inputs"] or (
                rows and (inputs != result["inputs"] or tokens != next(iter(rows.values()))["visible_tokens"])
            ):
                raise ValueError("Matched role input identity or visible tokens differ")
            inputs = result["inputs"]
            rows[role] = dict(
                complete_hot_service_wall_s=wall, visible_tokens=tokens, throughput_tokens_s=tokens / wall
            )
            totals[role]["complete_hot_service_wall_s"] += wall
            totals[role]["visible_tokens"] += tokens
        services.append(
            dict(service=name, inputs=inputs, roles=rows, ON_TPS_gain=gains(rows, f"STATIC{static_budget}"))
        )
    for row in totals.values():
        if not math.isfinite(row["complete_hot_service_wall_s"]):
            raise ValueError("Pooled complete hot wall must remain finite")
        row["throughput_tokens_s"] = row["visible_tokens"] / row["complete_hot_service_wall_s"]
    return dict(
        status="ACCOUNTING_ONLY",
        loaded_source_identity=source,
        pooled=totals,
        pooled_ON_TPS_gain=gains(totals, f"STATIC{static_budget}"),
        services=services,
        independent_service_groups=service_count,
        technical_repeats_per_service=TECHNICAL_REPEATS,
        distinct_requests=service_count * COHORTS_PER_SERVICE * 8,
        all_return_instances=service_count * COHORTS_PER_SERVICE * 8 * (TECHNICAL_REPEATS + 1) * 3,
        primary_metric="visible_tokens_per_complete_hot_service_second",
        cost_boundary="complete measured hot services; warmup, cold and deployment preparation excluded",
        qualification="producer flags assumed; no raw, Oracle or retirement requalification",
        inference=(
            f"n={service_count} matched services; technical repeats are not independent; no automatic CI or verdict"
        ),
        independent_comparison="REQUIRED",
    )


def commands(args):
    orders = service_orders(getattr(args, "services", 3), getattr(args, "static_budget", 15))
    root = Path(args.output or "<fresh-output>")
    population = root / "population"
    result = [
        [
            sys.executable,
            str(HERE / "generate_columnmap.py"),
            "--generate",
            "--cohorts",
            str(COHORTS_PER_SERVICE * len(orders)),
            "--seed",
            str(getattr(args, "seed", SEED)),
            "--layout-seed",
            str(getattr(args, "layout_seed", LAYOUT_SEED)),
            "--cohorts-per-service",
            str(COHORTS_PER_SERVICE),
            "--output",
            str(population),
        ]
    ]
    for index, roles in enumerate(orders):
        service = f"S{index:02d}"
        data = population / service
        reference = root / f"{service}_{roles[0].lower()}" / "results.json"
        for role in roles:
            argv = [
                sys.executable,
                str(HERE / "run_columnmap.py"),
                "--run",
                "--workload",
                "columnmap",
                "--role",
                role,
                "--model",
                args.model or "<target-model>",
                "--draft",
                args.draft or "<draft-model>",
                "--requests",
                str(data / "requests.json"),
                "--batches",
                str(data / "batches.json"),
                "--warmup-cohorts",
                str(COHORTS_PER_SERVICE),
                "--repeats",
                str(TECHNICAL_REPEATS),
                "--output",
                str(root / f"{service}_{role.lower()}"),
            ]
            if role != roles[0]:
                argv.extend(("--reference", str(reference)))
            result.append(argv)
    return result


def execute(args):
    if not all((args.model, args.draft, args.output)):
        raise ValueError("--run requires --model, --draft and a fresh --output")
    plan = commands(args)
    root = Path(args.output)
    root.mkdir(parents=True, exist_ok=False)
    (root / "commands.json").write_text(json.dumps(plan, indent=2) + "\n")
    for argv in plan:
        subprocess.run(argv, check=True)
    result = summarize_output(root, getattr(args, "services", 3), getattr(args, "static_budget", 15))
    (root / "summary.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    return result


class SelfCheck(unittest.TestCase):
    def test_selected_static_budget_keeps_population_and_dynamic_summary_keys(self):
        args = argparse.Namespace(model="target", draft="draft", output="fresh")
        baseline = commands(args)
        for budget in (15, 24, 32):
            with self.subTest(budget=budget):
                selected = commands(argparse.Namespace(**vars(args), static_budget=budget))
                expected = [
                    [
                        value.replace("STATIC15", f"STATIC{budget}").replace("_static15", f"_static{budget}")
                        for value in argv
                    ]
                    for argv in baseline
                ]
                self.assertEqual(selected, expected)
                with tempfile.TemporaryDirectory() as directory:
                    root = Path(directory)
                    for index, order in enumerate(service_orders(3, budget)):
                        for role in order:
                            output = root / f"S{index:02d}_{role.lower()}"
                            output.mkdir()
                            row = dict(
                                passed=True,
                                all_quality_before_cost_comparison=True,
                                role=role,
                                workload="columnmap",
                                distinct_requests=16,
                                technical_repeats=2,
                                inputs={"population": index},
                                loaded_source_identity={"fixture": "same source"},
                                summary=dict(complete_hot_service_wall_s=3.0, visible_tokens=100),
                            )
                            (output / "results.json").write_text(json.dumps(row))
                    summary = summarize_output(root, 3, budget)
                    self.assertEqual(set(summary["pooled"]), {"OFF", "ON", f"STATIC{budget}"})
                    self.assertEqual(set(summary["pooled_ON_TPS_gain"]), {"OFF", f"STATIC{budget}"})
        with contextlib.redirect_stdout(io.StringIO()) as stdout:
            self.assertEqual(main(["--static-budget", "24"]), 0)
        self.assertIn("STATIC24", [value for argv in json.loads(stdout.getvalue())["commands"] for value in argv])
        with self.assertRaises(ValueError):
            service_orders(3, True)

    def test_accounting_and_missing_failed_mixed_role_results(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for index, order in enumerate(ROLE_ORDERS):
                for role in order:
                    output = root / f"S{index:02d}_{role.lower()}"
                    output.mkdir()
                    row = dict(
                        passed=True,
                        all_quality_before_cost_comparison=True,
                        role=role,
                        workload="columnmap",
                        distinct_requests=16,
                        technical_repeats=2,
                        inputs={"population": index},
                        loaded_source_identity={"fixture": "recorded source"},
                        summary=dict(
                            complete_hot_service_wall_s={"OFF": 4.0, "ON": 3.0, "STATIC15": 2.0}[role] + index,
                            visible_tokens=100 + 10 * index,
                        ),
                    )
                    (output / "results.json").write_text(json.dumps(row))
            with (
                patch.object(subprocess, "run", side_effect=AssertionError("Offline; no children")),
                patch.object(Path, "write_text", side_effect=AssertionError("Read-only summary")),
                contextlib.redirect_stdout(io.StringIO()) as stdout,
            ):
                self.assertEqual(main(["--summarize", "--output", str(root)]), 0)
            summary = json.loads(stdout.getvalue())
            self.assertEqual(summary["status"], "ACCOUNTING_ONLY")
            self.assertEqual(summary["pooled"]["OFF"]["visible_tokens"], 330)
            self.assertEqual(summary["pooled"]["OFF"]["complete_hot_service_wall_s"], 15)
            self.assertEqual(summary["pooled"]["OFF"]["throughput_tokens_s"], 22)
            self.assertEqual(summary["pooled_ON_TPS_gain"]["OFF"], 0.25)
            self.assertEqual(summary["independent_service_groups"], 3)
            self.assertNotIn("passed", summary)
            path = root / "S00_on/results.json"
            original = path.read_text()
            for key, value in (("passed", False), ("role", "OFF")):
                with self.subTest(key=key):
                    row = json.loads(original)
                    row[key] = value
                    path.write_text(json.dumps(row))
                    with self.assertRaises(ValueError):
                        summarize_output(root)
                    path.write_text(original)
            path.rename(path.with_suffix(".missing"))
            with self.assertRaises(FileNotFoundError):
                summarize_output(root)

    def test_default_only_prints_plan(self):
        with (
            patch.object(Path, "mkdir", side_effect=AssertionError("No output writes")),
            patch.object(subprocess, "run", side_effect=AssertionError("No child processes")),
            contextlib.redirect_stdout(io.StringIO()) as stdout,
        ):
            self.assertEqual(main([]), 0)
        plan = json.loads(stdout.getvalue())
        self.assertEqual(plan["status"], "DRY_RUN_NOT_EXECUTED")
        self.assertEqual(len(plan["commands"]), 10)

    def test_explicit_seed_dry_run_only_changes_population_draw(self):
        args = argparse.Namespace(model="target", draft="draft", output="fresh")
        baseline = commands(args)
        defaults = argparse.Namespace(**vars(args), seed=SEED, layout_seed=LAYOUT_SEED)
        self.assertEqual(commands(defaults), baseline)
        with (
            patch.object(Path, "mkdir", side_effect=AssertionError("No output writes")),
            patch.object(subprocess, "run", side_effect=AssertionError("No child processes")),
            contextlib.redirect_stdout(io.StringIO()) as stdout,
        ):
            argv = ["--model", "target", "--draft", "draft", "--output", "fresh"]
            argv.extend(("--seed", "0", "--layout-seed", "202612070200"))
            self.assertEqual(main(argv), 0)
        result = json.loads(stdout.getvalue())
        self.assertEqual(result["status"], "DRY_RUN_NOT_EXECUTED")
        expected = [list(argv) for argv in baseline]
        expected[0][expected[0].index("--seed") + 1] = "0"
        expected[0][expected[0].index("--layout-seed") + 1] = "202612070200"
        self.assertEqual(result["commands"], expected)
        for first in range(1, 10, 3):
            for option in ("--requests", "--batches"):
                paths = {argv[argv.index(option) + 1] for argv in expected[first : first + 3]}
                self.assertEqual(len(paths), 1)

    def test_six_services_share_one_draw_and_use_actual_unique_service_slices(self):
        args = argparse.Namespace(model=None, draft=None, output=None)
        self.assertEqual(commands(args), commands(argparse.Namespace(**vars(args), services=3)))
        with (
            patch.object(Path, "mkdir", side_effect=AssertionError("No output writes")),
            patch.object(subprocess, "run", side_effect=AssertionError("No children")),
            contextlib.redirect_stdout(io.StringIO()) as stdout,
        ):
            self.assertEqual(main(["--services", "6"]), 0)
        plan = json.loads(stdout.getvalue())["commands"]
        self.assertEqual(len(plan), 19)
        self.assertEqual(plan[0][plan[0].index("--cohorts") + 1], "12")
        self.assertEqual(
            [argv[argv.index("--role") + 1] for argv in plan[1:]],
            [role for order in ROLE_ORDERS * 2 for role in order],
        )
        for index in range(6):
            for argv in plan[1 + index * 3 : 4 + index * 3]:
                self.assertEqual(Path(argv[argv.index("--requests") + 1]).parent.name, f"S{index:02d}")
                self.assertEqual(argv[argv.index("--warmup-cohorts") + 1], "2")
                self.assertEqual(argv[argv.index("--repeats") + 1], "2")
        source = HERE / "generate_columnmap.py"
        tree = ast.parse(source.read_text())
        nodes = [
            n
            for n in tree.body
            if isinstance(n, ast.FunctionDef)
            and n.name in ("service_payloads", "validate_service_size", "require", "encoded")
        ]
        namespace = dict(json=json)
        exec(compile(ast.Module(body=nodes, type_ignores=[]), str(source), "exec"), namespace)
        # Synthetic ownership rows exercise real slicing, without RNG/prompts or population writes.
        batches = [{"id": f"B{i:03d}", "groups": [f"B{i:03d}_R{j}" for j in range(8)]} for i in range(12)]
        rows = [{"group": group} for batch in batches for group in batch["groups"]]
        pieces = namespace["service_payloads"](rows, batches, rows, 2)
        flattened = []
        for index in range(6):
            part = json.loads(pieces[f"S{index:02d}/requests.json"])
            self.assertEqual(part, rows[index * 16 : (index + 1) * 16])
            flattened.extend(row["group"] for row in part)
        self.assertEqual(len(flattened), 96)
        self.assertEqual(len(set(flattened)), 96)
        for count in (0, 4, True):
            with self.assertRaises(ValueError):
                service_orders(count)

    def test_six_service_accounting_keeps_complete_population_counts(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for index, order in enumerate(service_orders(6)):
                for role in order:
                    output = root / f"S{index:02d}_{role.lower()}"
                    output.mkdir()
                    row = dict(
                        passed=True,
                        all_quality_before_cost_comparison=True,
                        role=role,
                        workload="columnmap",
                        distinct_requests=16,
                        technical_repeats=2,
                        inputs={"population": index},
                        loaded_source_identity={"fixture": "same source"},
                        summary=dict(complete_hot_service_wall_s=3.0, visible_tokens=100),
                    )
                    (output / "results.json").write_text(json.dumps(row))
            summary = summarize_output(root, 6)
            self.assertEqual(summary["independent_service_groups"], 6)
            self.assertEqual(summary["distinct_requests"], 96)
            self.assertEqual(summary["all_return_instances"], 864)
            self.assertEqual(len(summary["services"]), 6)
            (root / "S05_on/results.json").rename(root / "S05_on/results.missing")
            with self.assertRaises(FileNotFoundError):
                summarize_output(root, 6)

    def test_real_child_parsers_and_matched_references(self):
        args = argparse.Namespace(model="target", draft="draft", output="fresh")
        plan = commands(args)
        modules = []
        for name in ("generate_columnmap", "run_columnmap"):
            source = HERE / f"{name}.py"
            tree = ast.parse(source.read_text())
            # Compile the unchanged real parser functions without importing any backend dependencies.
            nodes = [
                node
                for node in tree.body
                if isinstance(node, ast.FunctionDef)
                and node.name in ("main", "validate_service_size", "require")
                or isinstance(node, ast.Assign)
                and any(
                    isinstance(target, ast.Name) and target.id in ("RPC", "GSM8K_MAX_TOKEN_CAPS")
                    for target in node.targets
                )
            ]
            module = types.ModuleType(name)
            module.__dict__.update(argparse=argparse, json=json, Path=Path, time=time, write_population=None)
            exec(compile(ast.Module(body=nodes, type_ignores=[]), str(source), "exec"), module.__dict__)
            modules.append(module)
        for seed, layout_seed, services in ((SEED, LAYOUT_SEED, 3), (0, 202612070200, 6)):
            generation = commands(
                argparse.Namespace(**vars(args), seed=seed, layout_seed=layout_seed, services=services)
            )[0]
            with (
                patch.object(modules[0], "write_population", return_value={}) as writer,
                contextlib.redirect_stdout(io.StringIO()),
            ):
                self.assertEqual(modules[0].main(generation[2:]), 0)
            self.assertEqual(writer.call_count, 1)
            self.assertEqual(writer.call_args.args[0].cohorts, services * COHORTS_PER_SERVICE)
            self.assertEqual((writer.call_args.args[0].seed, writer.call_args.args[0].layout_seed), (seed, layout_seed))
        roles = []
        for index, argv in enumerate(plan[1:]):
            with contextlib.redirect_stdout(io.StringIO()) as stdout:
                modules[1].main([value for value in argv[2:] if value != "--run"])
            row = json.loads(stdout.getvalue())
            self.assertEqual(row["status"], "DRY_RUN_NOT_EXECUTED")
            roles.append(row["role"])
            if index % 3:
                first = plan[1 + index // 3 * 3]
                self.assertEqual(
                    argv[argv.index("--reference") + 1], first[first.index("--output") + 1] + "/results.json"
                )
            else:
                self.assertNotIn("--reference", argv)
        self.assertEqual(roles, ["OFF", "ON", "STATIC15", "ON", "STATIC15", "OFF", "STATIC15", "OFF", "ON"])

    def test_one_draw_and_nine_sequential_fresh_children(self):
        with tempfile.TemporaryDirectory() as directory:
            args = argparse.Namespace(model="target", draft="draft", output=str(Path(directory) / "fresh"))
            with (
                patch.object(subprocess, "run") as child,
                patch.dict(execute.__globals__, summarize_output=lambda *_: {}),
            ):
                execute(args)
            actual = [call.args[0] for call in child.call_args_list]
            self.assertEqual(actual, commands(args))
            self.assertTrue(all(call.kwargs == {"check": True} for call in child.call_args_list))
            outputs = [argv[argv.index("--output") + 1] for argv in actual]
            self.assertEqual(len(set(outputs)), 10)
            self.assertTrue((Path(args.output) / "commands.json").is_file())

    def test_child_failure_stops_without_retry(self):
        with tempfile.TemporaryDirectory() as directory:
            args = argparse.Namespace(model="target", draft="draft", output=str(Path(directory) / "fresh"))
            with (
                patch.object(subprocess, "run", side_effect=[None, subprocess.CalledProcessError(1, "child")]) as child,
                self.assertRaises(subprocess.CalledProcessError),
            ):
                execute(args)
            self.assertEqual(child.call_count, 2)
            self.assertTrue((Path(args.output) / "commands.json").is_file())

    def test_run_rejects_missing_arguments_and_existing_output(self):
        with patch.object(subprocess, "run") as child:
            with self.assertRaises(ValueError):
                execute(argparse.Namespace(model=None, draft=None, output=None))
            with tempfile.TemporaryDirectory() as directory, self.assertRaises(FileExistsError):
                execute(argparse.Namespace(model="target", draft="draft", output=directory))
            child.assert_not_called()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--run", action="store_true")
    mode.add_argument(
        "--summarize", action="store_true", help="Account existing nine results under --output; no models"
    )
    mode.add_argument("--self-test", action="store_true")
    for name in ("model", "draft", "output"):
        parser.add_argument("--" + name)
    parser.add_argument(
        "--services",
        type=int,
        choices=(3, 6),
        default=3,
        help="Independent 16-request service groups: 3=48 or 6=96; one shared population draw",
    )
    parser.add_argument(
        "--static-budget",
        type=int,
        choices=(15, 24, 32),
        default=15,
        help="True native static capacity; ON remains the legacy 15-to-32 C48 profile",
    )
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--layout-seed", type=int, default=LAYOUT_SEED)
    args = parser.parse_args(argv)
    if args.self_test:
        result = unittest.TextTestRunner().run(unittest.defaultTestLoader.loadTestsFromTestCase(SelfCheck))
        return 0 if result.wasSuccessful() else 1
    if args.summarize:
        if not args.output:
            parser.error("--summarize requires --output")
        result = summarize_output(args.output, args.services, args.static_budget)
    else:
        result = execute(args) if args.run else {"status": "DRY_RUN_NOT_EXECUTED", "commands": commands(args)}
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
