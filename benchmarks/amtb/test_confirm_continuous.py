# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Small host-only fixtures; never construct the six real seed populations."""

import contextlib
import copy
import hashlib
import io
import json
import math
import statistics
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import confirm_continuous as confirmation


def profile():
    return dict(
        capabilities=dict(storage_capacity=48),
        measured_budgets=[15, 24, 32, 48],
        identity=dict(resource_limits=dict(max_tree_budget=48, num_blocks=2176)),
    )


def contract():
    return dict(
        runtime=dict(
            model="fixture-target",
            draft="fixture-draft",
            tree_backend="megatree",
            amtb_profile="continuous_v2",
            context=2048,
            max_num_seqs=8,
            num_gpu_blocks=2176,
            hard_budget_cap=None,
            timeout=180,
        ),
        actions=dict(
            reference=dict(amtb="OFF", native_budget=48, fixed_budget=None, calibration_profile=None),
            candidate=dict(amtb="ON", native_budget=48, fixed_budget=None, calibration_profile="profile.json"),
            auto_selected_fixed=dict(amtb="ON", native_budget=48, fixed_budget=24, calibration_profile=None),
            best_native_fixed=dict(amtb="OFF", native_budget=24, fixed_budget=None, calibration_profile=None),
        ),
        orders=[list(confirmation.ROLES), list(reversed(confirmation.ROLES))],
    )


class Caps:
    def plan(self, value):
        if type(value) is not int or value not in (15, 24, 32, 48):
            raise ValueError("Fixture unsupported budget")


BACKEND = SimpleNamespace(experimental=False, capabilities=lambda _: Caps())


def units():
    return [dict(unit=i, directory=f"unit_{i:02d}", seeds=confirmation.seeds(i), files={}) for i in range(6)]


def commands():
    config = contract()
    actions, aliases = confirmation.validate_actions(config, profile(), BACKEND)
    return confirmation.make_commands(
        config, units(), actions, aliases, "fixture-python", "../source/run_continuous.py"
    )


def fixture_public(duplicate=False):
    """No public generator, tokenizer, model or formal prompt is invoked here."""

    def sha(text):
        return hashlib.sha256(text.encode()).hexdigest()

    oracle = SimpleNamespace(
        PREFIX="independent CPU fixture",
        sha=sha,
        CAPS={4: 10, 8: 20, 28: 30, 32: 40},
        expected_csv=lambda text: "answer:" + text,
        expected_split=lambda text: "answer:" + text,
    )
    oracle.PREFIX_SHA256 = sha(oracle.PREFIX)

    def make(count, seed, layout, order, prefix):
        return [
            dict(
                group=f"{prefix}_{i}",
                source_row_count=(4, 8, 28, 32)[i % 4],
                text="same fixture" if duplicate else f"fixture:{prefix}:{i}",
                prompt_sha256=sha("same fixture" if duplicate else f"fixture:{prefix}:{i}"),
                sampling=dict(temperature=0, max_tokens=oracle.CAPS[(4, 8, 28, 32)[i % 4]]),
            )
            for i in range(count)
        ]

    return SimpleNamespace(
        columnmap=oracle,
        make_requests=Mock(side_effect=make),
        open_arrivals=lambda rows: [dict(group=row["group"], at_s=at) for row, at in zip(rows, confirmation.ARRIVALS)],
    )


def arm(batch, ratio=1):
    labels = confirmation.FULL if batch == "full_set" else confirmation.WINDOW
    services, plans = {}, {}
    for label in labels:
        service = dict(label=label, mode="open" if "OPEN" in label else "closed", requests=[dict(group="fixture")])
        summary = dict(request_count=32, output_tokens=100, complete_hot_wall_s=10 / ratio, token_per_s=10 * ratio)
        signature = {"fixture": ([1], [2, 3], "fixture text", "stop", None)}
        services[(label, 0)] = service, summary, signature
        plans[label] = (
            dict(request_file_sha256="fixture-sha", arrival_file_sha256=None, arrivals=None, concurrency=8),
            [],
        )
    return dict(
        services=services,
        plans=plans,
        eos={"effective_ids": [3]},
        warm_signature={"fixture-warm": (1, 2)},
        path="fixture-raw",
        sha256="fixture-sha",
        native_capacity=48,
        action_configuration={},
        cold_load_and_ready_s=1,
        warmup={},
        process={},
        identity=dict(resource_limits=dict(max_tree_budget=48, num_blocks=2176)),
        controls=dict(gpu_memory_utilization=0.85),
        sources=dict(files=[dict(sha256="fixture-source")]),
    )


PUBLIC_READER = SimpleNamespace(
    effect=lambda left, right: dict(token_per_s_gain_fraction=right["token_per_s"] / left["token_per_s"] - 1)
)


class ConfirmationTests(unittest.TestCase):
    def test_reclaim_contract_keeps_fixed_references_disabled(self):
        configured = profile()
        configured["identity"]["resource_limits"]["live_reclaim_enabled"] = True
        self.assertEqual(confirmation.reclaim_control("candidate", configured), (True, "auto"))
        for role in ("reference", "auto_selected_fixed", "best_native_fixed"):
            self.assertEqual(confirmation.reclaim_control(role, configured), (False, "disabled"))
        configured["identity"]["resource_limits"]["live_reclaim_enabled"] = "true"
        with self.assertRaisesRegex(ValueError, "must be a bool"):
            confirmation.reclaim_control("candidate", configured)

    def test_default_has_no_file_io_import_or_request_draw(self):
        with (
            patch.object(Path, "read_text", side_effect=AssertionError("Unexpected read")),
            patch.object(Path, "read_bytes", side_effect=AssertionError("Unexpected read")),
            patch.object(Path, "mkdir", side_effect=AssertionError("Unexpected write")),
            patch.object(confirmation, "public_modules", side_effect=AssertionError("Unexpected public import")),
            contextlib.redirect_stdout(io.StringIO()) as out,
        ):
            self.assertEqual(confirmation.main([]), 0)
        result = json.loads(out.getvalue())
        self.assertEqual(result["files_read"], 0)
        self.assertEqual(result["status"], "DRY_PROTOCOL_ONLY")

    def test_generation_protocol_calls_only_the_mock_and_preserves_every_input(self):
        public = fixture_public()
        payloads, generated_units = confirmation.populations(public)
        self.assertEqual(public.make_requests.call_count, 12)
        for i in range(6):
            seed = confirmation.seeds(i)
            self.assertEqual(
                public.make_requests.call_args_list[2 * i].args,
                (32, seed["measured"], seed["layout"], seed["order"], f"CONFIRM_U{i:02d}_MEASURED"),
            )
            self.assertEqual(
                public.make_requests.call_args_list[2 * i + 1].args,
                (8, seed["warmup"], seed["layout"] + 1, seed["order"] + 1, f"CONFIRM_U{i:02d}_WARMUP"),
            )
        self.assertEqual(len(generated_units), 6)
        self.assertEqual(
            sum(len(json.loads(payload)) for name, payload in payloads.items() if name.endswith("/requests.json")), 192
        )
        self.assertEqual(
            sum(
                len(json.loads(payload)) for name, payload in payloads.items() if name.endswith("/warmup_requests.json")
            ),
            48,
        )
        self.assertEqual(
            tuple(row["at_s"] for row in json.loads(payloads["unit_00/arrivals.json"])), confirmation.ARRIVALS
        )
        self.assertEqual(json.loads(payloads["unit_00/oracles.json"])[0]["normalization"], "NONE")

    def test_public_helpers_must_come_from_the_same_source_directory(self):
        directory = Path(confirmation.__file__).resolve().parent

        def module(name):
            return SimpleNamespace(__file__=str(directory / name))

        public, continuous, compare = [
            module(name) for name in ("prepare_continuous.py", "run_continuous.py", "compare_continuous.py")
        ]
        public.columnmap = module("generate_columnmap.py")
        compare.common, compare.calibration = module("run_columnmap.py"), module("collect_budget_calibration.py")
        compare.calibration.reduction = module("calibrate_budgets.py")
        with patch.object(confirmation.importlib, "import_module", side_effect=[public, continuous, compare]):
            self.assertEqual(confirmation.public_modules(), (public, continuous, compare))
        public.columnmap.__file__ = str(directory.parent / "foreign_columnmap.py")
        with (
            patch.object(confirmation.importlib, "import_module", side_effect=[public, continuous, compare]),
            self.assertRaisesRegex(ValueError, "source-local"),
        ):
            confirmation.public_modules()

    def test_explicit_replacement_seeds_are_frozen_and_used_without_redrawing(self):
        rows = [{key: value + 1000000 for key, value in confirmation.seeds(i).items()} for i in range(6)]
        frozen = confirmation.validate_protocol(confirmation.protocol(rows))
        public = fixture_public()
        _, generated = confirmation.populations(public, frozen["unit_seeds"])
        self.assertEqual([unit["seeds"] for unit in generated], rows)
        self.assertEqual(public.make_requests.call_count, 12)
        self.assertEqual(
            public.make_requests.call_args_list[0].args[1:4], tuple(rows[0][k] for k in ("measured", "layout", "order"))
        )
        rows[0]["measured"] += 1
        self.assertNotEqual(frozen["unit_seeds"][0], rows[0])

    def test_replacement_seeds_cannot_change_loads_or_statistics(self):
        for field, value in (("technical_repeats", 3), ("injection_window_s", 30), ("primary", "OPEN")):
            changed = confirmation.protocol()
            changed[field] = value
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "Only predeclared seed"):
                confirmation.validate_protocol(changed)

    def test_invalid_or_reused_seed_rows_are_rejected_before_generation(self):
        for invalid in (True, -1, 2**32):
            rows = confirmation.protocol()["unit_seeds"]
            rows[0]["measured"] = invalid
            with self.subTest(value=invalid), self.assertRaisesRegex(ValueError, "seed rows"):
                confirmation.protocol(rows)
        rows = confirmation.protocol()["unit_seeds"]
        rows[0]["warmup"] = rows[1]["measured"]
        with self.assertRaisesRegex(ValueError, "must be distinct"):
            confirmation.protocol(rows)

    def test_duplicate_or_oracle_mismatch_rejects_whole_generation(self):
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            confirmation.populations(fixture_public(duplicate=True))
        public = fixture_public()
        public.columnmap.expected_split = lambda text: "different"
        with self.assertRaisesRegex(ValueError, "oracles disagree"):
            confirmation.populations(public)

    def test_prepare_and_check_use_real_backend_loader_and_bind_profile_and_source(self):
        # Exercise the real loader and complete writer/checker without files or
        # public seed draws. Repeated loads create distinct dataclass types.
        base = Path(confirmation.__file__).resolve().parents[2]
        config_path, profile_path = base / "fixture-contract.json", base / "fixture-profile.json"
        output = base / "CPU_FIXTURE_ONLY_NO_FILES"
        snapshot = dict(commit="fixture-commit", tracked_dirty=[], dirty_sha256={})
        config = contract()
        continuous = confirmation.public_modules()[1]
        calibration = continuous.backend_module()
        fixture_identity = dict.fromkeys(calibration.IDENTITY_FIELDS, "fixture")
        fixture_identity.update(
            tp=2,
            dtype="torch.bfloat16",
            runtime_versions={"torch": "fixture"},
            resource_limits=dict(max_model_len=2048, max_num_seqs=8, max_tree_budget=48, num_blocks=2176),
        )
        calibrated, _ = calibration.calibrate_profile(
            fixture_identity,
            calibration.tree_backend("megatree").capabilities(48),
            [calibration.LoadBand("all", 1, 8, 2048)],
            [
                calibration.BudgetMeasurement("all", budget, "fixture", 1.0, 100, 8, 8, True, 8, budget, 48)
                for budget in (15, 24)
            ],
            fallback_budget=15,
        )
        calibrated = calibrated.to_dict()
        config.update(
            schema="continuous-confirmation-contract-v1",
            protocol=confirmation.protocol(
                [{key: value + 1000000 for key, value in confirmation.seeds(i).items()} for i in range(6)]
            ),
            sources={name: dict(root=root, **snapshot) for name, root in (("ascend", "."), ("core", "core-fixture"))},
        )
        config["runtime"]["gpu_memory_utilization"] = 0.85
        config["runtime"]["hard_budget_cap"] = 48
        config["actions"]["best_native_fixed"]["native_budget"] = 15
        memory = {profile_path: confirmation.encoded(calibrated)}
        config["profile"] = dict(path=profile_path.name, sha256=hashlib.sha256(memory[profile_path]).hexdigest())
        memory[config_path] = confirmation.encoded(config)
        public = fixture_public()
        public.columnmap.PROVENANCE = {"fixture": True}

        class Buffer(io.BytesIO):
            def __init__(self, path):
                super().__init__()
                self.path = path.resolve()

            def __exit__(self, *args):
                memory[self.path] = self.getvalue()
                return super().__exit__(*args)

        def digest(path):
            data = memory.get(Path(path).resolve())
            return hashlib.sha256(data).hexdigest() if data is not None else "e" * 64

        with (
            patch.object(confirmation, "read", side_effect=lambda path: json.loads(memory[Path(path).resolve()])),
            patch.object(confirmation, "digest", side_effect=digest),
            patch.object(confirmation, "git_snapshot", return_value=snapshot) as git,
            patch.object(confirmation, "public_modules", return_value=(public, continuous, None)),
            patch.object(confirmation.subprocess, "run"),
            patch.object(Path, "exists", return_value=False),
            patch.object(Path, "is_symlink", return_value=False),
            patch.object(Path, "mkdir"),
            patch.object(Path, "read_bytes", lambda path: memory[path.resolve()]),
            patch.object(Path, "open", lambda path, mode: Buffer(path)),
        ):
            result = confirmation.prepare(config_path, output, "fixture-python")
            self.assertEqual((result["logical_arm_positions"], result["engine_invocations"]), (96, 96))
            jobs = json.loads(memory[output / "commands.json"])
            native = next(job for job in jobs if job["role"] == "best_native_fixed")
            self.assertEqual(native["expected_args"]["hard_budget_cap"], 15)
            self.assertEqual(native["customer_hard_budget_cap"], 48)
            manifest = confirmation.check_suite(output)
            self.assertEqual(len(manifest["units"]), 6)
            self.assertEqual(manifest["protocol"], config["protocol"])
            self.assertEqual(public.make_requests.call_count, 12)
            original_manifest = memory[output / "manifest.json"]
            manifest["protocol"]["unit_seeds"][0]["measured"] += 1
            memory[output / "manifest.json"] = confirmation.encoded(manifest)
            with self.assertRaisesRegex(ValueError, "Suite seeds differ"):
                confirmation.check_suite(output)
            memory[output / "manifest.json"] = original_manifest
            memory[output / "profile.json"] += b"\n"
            with self.assertRaisesRegex(ValueError, "Frozen suite file changed"):
                confirmation.check_suite(output)
            memory[output / "profile.json"] = memory[profile_path]
            git.return_value = dict(snapshot, commit="changed-source")
            with self.assertRaisesRegex(ValueError, "source changed"):
                confirmation.check_suite(output)

    def test_auto_fixed_profile_ambiguity_and_wrong_native_mode_are_rejected(self):
        config = contract()
        config["actions"]["auto_selected_fixed"]["calibration_profile"] = "profile.json"
        with self.assertRaisesRegex(ValueError, "calibration_profile=null"):
            confirmation.validate_actions(config, profile(), BACKEND)
        config = contract()
        config["actions"]["best_native_fixed"]["amtb"] = "ON"
        with self.assertRaisesRegex(ValueError, "true OFF"):
            confirmation.validate_actions(config, profile(), BACKEND)

    def test_native_default_is_caller_selected_and_hard_cap_is_kept(self):
        config = contract()
        config["actions"]["reference"]["native_budget"] = 32
        actions, _ = confirmation.validate_actions(config, profile(), BACKEND)
        self.assertEqual(actions["reference"]["native_budget"], 32)
        config["runtime"]["hard_budget_cap"] = 24
        with self.assertRaisesRegex(ValueError, "hard cap"):
            confirmation.validate_actions(config, profile(), BACKEND)

    def test_customer48_generates_runnable_caps_for_each_native_capacity_and_on48(self):
        for budget in (15, 24, 32, 48):
            with self.subTest(native_budget=budget):
                config = contract()
                config["runtime"]["hard_budget_cap"] = 48
                for role in ("reference", "best_native_fixed"):
                    config["actions"][role]["native_budget"] = budget
                original = copy.deepcopy(config)
                actions, aliases = confirmation.validate_actions(config, profile(), BACKEND)
                jobs, _ = confirmation.make_commands(config, units(), actions, aliases, "python3", "runner.py")
                self.assertEqual(config, original)
                for job in jobs:
                    expected = budget if job["role"] in ("reference", "best_native_fixed") else 48
                    self.assertEqual(job["customer_hard_budget_cap"], 48)
                    self.assertEqual(job["effective_hard_budget_cap"], expected)
                    self.assertEqual(job["expected_args"]["hard_budget_cap"], expected)
                    self.assertLessEqual(expected, job["expected_args"]["native_budget"])
                    self.assertEqual(job["argv"][job["argv"].index("--hard-budget-cap") + 1], str(expected))
                    self.assertNotIn("customer_hard_budget_cap", job["expected_args"])
                    self.assertNotIn("effective_hard_budget_cap", job["expected_args"])

    def test_absent_customer_cap_remains_absent_in_every_runner(self):
        jobs, _ = commands()
        for job in jobs:
            self.assertIsNone(job["customer_hard_budget_cap"])
            self.assertIsNone(job["effective_hard_budget_cap"])
            self.assertIsNone(job["expected_args"]["hard_budget_cap"])

    def test_prepared_argv_paths_do_not_depend_on_launcher_working_directory(self):
        config = contract()
        actions, aliases = confirmation.validate_actions(config, profile(), BACKEND)
        jobs, _ = confirmation.make_commands(
            config,
            units(),
            actions,
            aliases,
            "fixture-python",
            "../source/run_continuous.py",
            command_root="/fixture/suite",
        )
        for job in jobs:
            self.assertEqual(job["argv"][:2], ["fixture-python", "/fixture/source/run_continuous.py"])
            for key in ("load_plan", "output", "warmup_file", "calibration_profile"):
                value = job["expected_args"][key]
                if value is not None:
                    self.assertTrue(value.startswith("/fixture/suite/"))
                    self.assertEqual(job["argv"][job["argv"].index("--" + key.replace("_", "-")) + 1], value)
            self.assertFalse(Path(job["raw"]).is_absolute())
            self.assertNotIn("--hard-budget-cap", job["argv"])

    def test_customer24_caps_on48_and_keeps_legal_native_actions(self):
        config = contract()
        config["runtime"]["hard_budget_cap"] = 24
        config["actions"]["reference"]["native_budget"] = 24
        config["actions"]["best_native_fixed"]["native_budget"] = 15
        calibrated = profile()
        calibrated["identity"]["resource_limits"]["max_tree_budget"] = 24
        actions, aliases = confirmation.validate_actions(config, calibrated, BACKEND)
        jobs, _ = confirmation.make_commands(config, units(), actions, aliases, "python3", "runner.py")
        for job in jobs:
            self.assertEqual(job["customer_hard_budget_cap"], 24)
            self.assertEqual(job["effective_hard_budget_cap"], 15 if job["role"] == "best_native_fixed" else 24)
            self.assertLessEqual(job["expected_args"]["hard_budget_cap"], 24)
            if job["role"] in ("candidate", "auto_selected_fixed"):
                self.assertEqual(job["expected_args"]["native_budget"], 48)

    def test_customer24_rejects_native32_or48_and_auto_fixed32(self):
        for role in ("reference", "best_native_fixed"):
            for budget in (32, 48):
                with self.subTest(role=role, native_budget=budget):
                    config = contract()
                    config["runtime"]["hard_budget_cap"] = 24
                    config["actions"]["reference"]["native_budget"] = 24
                    config["actions"][role]["native_budget"] = budget
                    with self.assertRaisesRegex(ValueError, "Native OFF exceeds"):
                        confirmation.validate_actions(config, profile(), BACKEND)
        config = contract()
        config["runtime"]["hard_budget_cap"] = 24
        config["actions"]["reference"]["native_budget"] = 24
        config["actions"]["auto_selected_fixed"]["fixed_budget"] = 32
        with self.assertRaisesRegex(ValueError, "measured legal"):
            confirmation.validate_actions(config, profile(), BACKEND)

    def test_commands_reverse_separate_windows_and_distinguish_both_fixed24_actions(self):
        jobs, index = commands()
        self.assertEqual((len(jobs), len(index["entries"])), (96, 96))
        self.assertEqual([job["role"] for job in jobs[:4]], list(confirmation.ROLES))
        self.assertEqual([job["role"] for job in jobs[4:8]], list(reversed(confirmation.ROLES)))
        auto = next(job for job in jobs if job["role"] == "auto_selected_fixed")
        native = next(job for job in jobs if job["role"] == "best_native_fixed")
        self.assertEqual(
            (
                auto["expected_args"]["amtb"],
                auto["expected_args"]["native_budget"],
                auto["expected_args"]["fixed_budget"],
            ),
            ("ON", 48, 24),
        )
        self.assertEqual(
            (
                native["expected_args"]["amtb"],
                native["expected_args"]["native_budget"],
                native["expected_args"]["fixed_budget"],
            ),
            ("OFF", 24, None),
        )
        self.assertNotIn("--calibration-profile", auto["argv"])
        self.assertTrue(all(job["expected_args"]["repeats"] == 1 for job in jobs))
        self.assertTrue(
            all((job["expected_args"]["injection_window"] == 20) == (job["batch"] == "window20s") for job in jobs)
        )

    def test_only_explicit_best_native_reference_alias_folds_commands(self):
        config = contract()
        config["actions"]["best_native_fixed"] = {"same_as": "reference"}
        actions, aliases = confirmation.validate_actions(config, profile(), BACKEND)
        jobs, index = confirmation.make_commands(config, units(), actions, aliases, "python3", "runner.py")
        self.assertEqual((len(jobs), len(index["entries"])), (72, 96))
        self.assertEqual([job["role"] for job in jobs[:3]], ["reference", "candidate", "auto_selected_fixed"])
        self.assertEqual([job["role"] for job in jobs[3:6]], ["auto_selected_fixed", "candidate", "reference"])
        self.assertEqual(index["aliases"]["best_native_fixed"], "reference")

    def test_technical_repetitions_sum_work_and_time_before_ratio(self):
        pairs = []
        for tokens, left_wall, right_wall in ((100, 1, 1), (900, 9, 3)):
            pairs.append(
                dict(
                    primary_eligible=True,
                    reference=dict(output_tokens=tokens, complete_hot_wall_s=left_wall, request_count=32),
                    candidate=dict(output_tokens=tokens, complete_hot_wall_s=right_wall, request_count=32),
                )
            )
        result = confirmation.combine_repetitions(pairs)
        self.assertEqual(result["ratio"], 2.5)
        self.assertEqual(result["reference"]["request_count"], 64)

    def test_six_unit_t_interval_and_failure_suppression(self):
        rows = []
        ratios = [0.9, 1.0, 1.1, 1.2, 1.3, 1.4]
        for i, ratio in enumerate(ratios):
            rows.append(
                dict(
                    unit=i,
                    errors=[],
                    primary=dict(
                        ratio=ratio,
                        reference=dict(output_tokens=100, complete_hot_wall_s=10),
                        candidate=dict(output_tokens=100, complete_hot_wall_s=10 / ratio),
                    ),
                )
            )
        result = confirmation.summarize_units(rows)
        logs = list(map(math.log, ratios))
        self.assertAlmostEqual(result["geometric_tps_ratio"], math.exp(statistics.mean(logs)))
        self.assertAlmostEqual(
            result["paired_log_ratio_t95"]["lower"],
            math.exp(statistics.mean(logs) - 2.57058 * statistics.stdev(logs) / math.sqrt(6)),
        )
        rows[2]["primary"] = None
        rows[2]["errors"] = ["Fixture missing service"]
        failed = confirmation.summarize_units(rows)
        self.assertEqual(failed["valid_n"], 5)
        self.assertEqual(len(failed["unit_results"]), 6)
        self.assertIsNone(failed["paired_log_ratio_t95"])
        self.assertIsNone(failed["geometric_tps_ratio"])

    def test_load_job_preserves_actual_on_mode_and_requires_successful_exit(self):
        job = next(job for job in commands()[0] if job["role"] == "auto_selected_fixed")
        frozen_profile = profile()
        frozen_profile["identity"]["resource_limits"]["live_reclaim_enabled"] = True
        worker = dict(
            amtb="ON",
            profile="continuous_v2",
            H=15,
            pool=64,
            child_topk=64,
            eager=True,
            target_graphs=0,
            tree_graphs=0,
            failed=False,
            live_reclaim_enabled=False,
            live_reclaim_control_mode="disabled",
            continuous_lifecycle=dict(fixed_budget=24),
        )
        raw = dict(args=job["expected_args"], loaded_worker_identity=[dict(worker, rank=0), dict(worker, rank=1)])
        receipt = dict(argv=job["argv"], returncode=0, started_at=1, ended_at=2)
        loaded = arm("full_set")
        loaded.update(identity=copy.deepcopy(frozen_profile["identity"]), controls=dict(gpu_memory_utilization=0.85))
        loaded["identity"]["resource_limits"]["live_reclaim_enabled"] = False
        reader = SimpleNamespace(load_arm=Mock(return_value=loaded))

        def read(path):
            return copy.deepcopy(
                frozen_profile if path.name == "profile.json" else receipt if path.name == "exit.json" else raw
            )

        known = {}
        with patch.object(confirmation, "read", side_effect=read), patch.object(confirmation, "check_loaded_sources"):
            confirmation.load_job(job, Path("fixture-suite"), dict(units=units()), reader, known)
            self.assertEqual(reader.load_arm.call_args.args[1:3], ("ON", Path("fixture-suite/unit_00")))
            self.assertIs(reader.load_arm.call_args.args[3], known)
            first = raw["loaded_worker_identity"][0]
            for field in ("live_reclaim_enabled", "live_reclaim_control_mode"):
                saved = first.pop(field)
                with self.assertRaisesRegex(ValueError, "missing or invalid"):
                    confirmation.load_job(job, Path("fixture-suite"), dict(units=units()), reader, known)
                first[field] = saved
            first["live_reclaim_enabled"] = 0
            with self.assertRaisesRegex(ValueError, "missing or invalid"):
                confirmation.load_job(job, Path("fixture-suite"), dict(units=units()), reader, known)
            first["live_reclaim_enabled"] = False
            raw["loaded_worker_identity"][0]["live_reclaim_enabled"] = True
            with self.assertRaisesRegex(ValueError, "reclaim control"):
                confirmation.load_job(job, Path("fixture-suite"), dict(units=units()), reader, known)
            raw["loaded_worker_identity"][0]["live_reclaim_enabled"] = False
            loaded["identity"]["resource_limits"]["live_reclaim_enabled"] = True
            with self.assertRaisesRegex(ValueError, "frozen calibration identity"):
                confirmation.load_job(job, Path("fixture-suite"), dict(units=units()), reader, known)
            loaded["identity"]["resource_limits"]["live_reclaim_enabled"] = False
            receipt["returncode"] = 1
            with self.assertRaisesRegex(ValueError, "shutdown"):
                confirmation.load_job(job, Path("fixture-suite"), dict(units=units()), reader, known)

    def test_full_work_mismatch_rejected_and_window_sets_remain_descriptive(self):
        left, right = arm("full_set"), arm("full_set")
        key = (confirmation.FULL[0], 0)
        right["services"][key][2]["fixture"] = ([1], [9], "changed", "stop", None)
        with self.assertRaisesRegex(ValueError, "inputs/output"):
            confirmation.paired_services(left, right, "full_set", PUBLIC_READER)
        left, right = arm("window20s"), arm("window20s")
        right["services"][(confirmation.WINDOW[0], 0)][2].clear()
        pairs = confirmation.paired_services(left, right, "window20s", PUBLIC_READER)
        self.assertTrue(all(not pair["primary_eligible"] and pair["effect"] is None for pair in pairs))

    def test_missing_primary_job_retains_all_six_units_and_other_auxiliary_modes(self):
        jobs, index = commands()
        missing = next(
            job["id"]
            for job in jobs
            if job["unit"] == 2 and job["batch"] == "full_set" and job["repeat"] == 1 and job["role"] == "reference"
        )
        receipts = {job["exit"]: dict(started_at=2 * i, ended_at=2 * i + 1) for i, job in enumerate(jobs)}

        def read(path):
            if path.name == "commands.json":
                return jobs
            if path.name == "raw_index.json":
                return index
            return receipts[path.as_posix().removeprefix("fixture-suite/")]

        def load(job, *args):
            if job["id"] == missing:
                raise ValueError("Fixture missing raw")
            return arm(job["batch"], ratio=1.2 if job["role"] == "candidate" else 1)

        with (
            patch.object(
                confirmation, "check_suite", return_value=dict(units=units(), protocol=confirmation.protocol())
            ),
            patch.object(confirmation, "public_modules", return_value=(None, None, PUBLIC_READER)),
            patch.object(confirmation, "read", side_effect=read),
            patch.object(confirmation, "load_job", side_effect=load),
        ):
            result = confirmation.aggregate(Path("fixture-suite"))
        primary = result["comparisons"]["reference"]
        self.assertEqual((len(primary["unit_results"]), primary["valid_n"]), (6, 5))
        self.assertIsNone(primary["paired_log_ratio_t95"])
        self.assertFalse(result["qualified"])
        auxiliary = result["comparisons"]["auto_selected_fixed"]
        self.assertEqual(auxiliary["valid_n"], 6)
        self.assertEqual(auxiliary["unit_results"][0]["raw"][0]["actual_modes"], ["ON", "ON"])


if __name__ == "__main__":
    unittest.main()
