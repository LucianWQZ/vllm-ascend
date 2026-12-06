#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Replay the public CSV48 recipe; default prints commands without running them."""

import argparse
import ast
import contextlib
import io
import json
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


def commands(args):
    root = Path(args.output or "<fresh-output>")
    population = root / "population"
    result = [
        [
            sys.executable,
            str(HERE / "generate_columnmap.py"),
            "--generate",
            "--cohorts",
            str(COHORTS),
            "--seed",
            str(SEED),
            "--layout-seed",
            str(LAYOUT_SEED),
            "--cohorts-per-service",
            str(COHORTS_PER_SERVICE),
            "--output",
            str(population),
        ]
    ]
    for index, roles in enumerate(ROLE_ORDERS):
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
    return {"status": "CHILD_PROCESSES_COMPLETED", "model_jobs": len(plan) - 1, "independent_comparison": "REQUIRED"}


class SelfCheck(unittest.TestCase):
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
                and any(isinstance(target, ast.Name) and target.id == "RPC" for target in node.targets)
            ]
            module = types.ModuleType(name)
            module.__dict__.update(argparse=argparse, json=json, Path=Path, time=time, write_population=None)
            exec(compile(ast.Module(body=nodes, type_ignores=[]), str(source), "exec"), module.__dict__)
            modules.append(module)
        with (
            patch.object(modules[0], "write_population", return_value={}) as writer,
            contextlib.redirect_stdout(io.StringIO()),
        ):
            self.assertEqual(modules[0].main(plan[0][2:]), 0)
        self.assertEqual(writer.call_count, 1)
        self.assertEqual((writer.call_args.args[0].seed, writer.call_args.args[0].layout_seed), (SEED, LAYOUT_SEED))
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
            with patch.object(subprocess, "run") as child:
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
    mode.add_argument("--self-test", action="store_true")
    for name in ("model", "draft", "output"):
        parser.add_argument("--" + name)
    args = parser.parse_args(argv)
    if args.self_test:
        result = unittest.TextTestRunner().run(unittest.defaultTestLoader.loadTestsFromTestCase(SelfCheck))
        return 0 if result.wasSuccessful() else 1
    result = execute(args) if args.run else {"status": "DRY_RUN_NOT_EXECUTED", "commands": commands(args)}
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
