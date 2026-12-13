# SPDX-License-Identifier: Apache-2.0
"""CPU contract regressions for natural tasks and the unchanged CSV quality gate."""

import copy
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import collect_budget_calibration as calibration
import generate_columnmap as csv_data
import gsm8k_adapter as gsm
import run_continuous as continuous


def request():
    question = "What is 2 plus 2?"
    return dict(
        group="CPU_FIXTURE",
        source_split="train",
        source_index=6145,
        text=question,
        question_sha256=gsm.sha(question),
        sampling=dict(temperature=0, max_tokens=1536),
    )


def service(row, *, text="#### 5", ids=None, finish="stop"):
    return dict(
        completed=True,
        client_outstanding_ids=[],
        submitted=1,
        not_submitted_groups=[],
        requests=[
            dict(
                group=row["group"],
                rendered_input_ids=[1, 2],
                output=dict(
                    input_token_ids=[1, 2],
                    finished=True,
                    outputs=[dict(output_token_ids=ids or [10, 99], text=text, finish_reason=finish, stop_reason=None)],
                ),
            )
        ],
    )


class NaturalServiceContract(unittest.TestCase):
    def test_off_keeps_native_selector_unless_common_pool_is_explicit(self):
        backend = SimpleNamespace(name="megatree", experimental=False)
        args = SimpleNamespace(
            amtb="OFF",
            hard_budget_cap=None,
            native_budget=24,
            tree_backend="megatree",
            amtb_profile="continuous_v2",
            fixed_budget=None,
            calibration_profile=None,
        )
        with patch.object(continuous, "backend_module", return_value=SimpleNamespace(tree_backend=lambda _: backend)):
            native = continuous.tree_configuration(args)
            self.assertIsNone(native["amtb_profile"])
            self.assertEqual(native["budget"], 24)
            self.assertEqual(native["candidate_size"], 64)
            args.native_selector = "common_top64"
            self.assertEqual(continuous.tree_configuration(args)["amtb_profile"], "continuous_v2")
            args.amtb = "ON"
            args.native_selector = "native"
            self.assertEqual(continuous.tree_configuration(args)["amtb_profile"], "continuous_v2")

    def test_same_wrong_mathematics_stays_in_full_work(self):
        row, reference = request(), {}
        raw = service(row)
        self.assertFalse(gsm.score("#### 5", "reasoning\n#### 4")["passed"])
        continuous.qualify_service(raw, [row], {99}, reference)
        self.assertEqual(raw["requests"][0]["output_tokens_before_terminal"], 1)
        self.assertFalse(raw["requests"][0]["mathematical_accuracy_evaluated"])
        signatures, passed = calibration.output_signature(raw, [row], {99})
        self.assertTrue(passed)
        self.assertEqual(set(signatures), {row["group"]})

    def test_token_divergence_or_truncation_still_fails(self):
        row, reference = request(), {}
        continuous.qualify_service(service(row), [row], {99}, reference)
        with self.assertRaisesRegex(ValueError, "Same-input greedy"):
            continuous.qualify_service(service(row, ids=[11, 99]), [row], {99}, reference)
        raw = service(row, finish="length")
        with self.assertRaisesRegex(ValueError, "Truncation"):
            continuous.qualify_service(raw, [row], {99}, {})
        self.assertFalse(calibration.output_signature(raw, [row], {99})[1])
        no_eos = service(row, ids=[10, 11])
        with self.assertRaisesRegex(ValueError, "terminal EOS"):
            continuous.qualify_service(no_eos, [row], {99}, {})
        self.assertFalse(calibration.output_signature(no_eos, [row], {99})[1])

    def test_runtime_answers_and_mixed_caps_are_rejected(self):
        leaked = dict(request(), official_answer_host_only="#### 4")
        with self.assertRaisesRegex(ValueError, "answers"):
            gsm.validate_service_inputs([leaked])
        other = copy.deepcopy(request())
        other.update(group="SECOND_FIXTURE", source_index=1710)
        other["sampling"]["max_tokens"] = 512
        with self.assertRaisesRegex(ValueError, "uniform cap"):
            gsm.validate_service_inputs([request(), other])

    def test_csv_oracle_remains_a_strict_gate(self):
        rows, _, _, _ = csv_data.make_population(1, 2026121036, 1210)
        row = rows[0]
        raw = service(row, text="incorrect CSV")
        with self.assertRaisesRegex(ValueError, "Exact CSV"):
            continuous.qualify_service(raw, [row], {99}, {})
        self.assertFalse(calibration.output_signature(raw, [row], {99})[1])


if __name__ == "__main__":
    unittest.main()
