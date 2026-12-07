# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Small host-only ownership/width failures; no torch, model, or matmul."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from diagnose_gsm_same_budget import configuration, main
from diagnostic_same_budget import SameBudgetAudit

ROOT = Path(__file__).resolve().parents[2]


class Data:
    def __init__(self, data):
        self.data = data
        self.shape = (len(data), len(data[0])) if data and isinstance(data[0], list) else (len(data),)

    def detach(self):
        return self

    def cpu(self):
        return self

    def tolist(self):
        return self.data

    def __getitem__(self, key):
        indices, columns = key if isinstance(key, tuple) else (key, slice(None))
        if isinstance(indices, slice):
            indices = range(len(self.data))[indices]
        return Data([self.data[index][columns] for index in indices])


class States:
    def __init__(self):
        self.req_id_to_index = {}
        self.draft_tokens = Data([[1000 * slot + column for column in range(48)] for slot in range(8)])

    def add_request(self, req_id, slot=0):
        self.req_id_to_index[req_id] = slot


class Builder:
    def __init__(self, kernel, controller):
        self.kernel, self.adaptive_budget = kernel, controller
        self.common_top64 = controller is not None
        self.out = SimpleNamespace(tokens=Data([[0] * 48]), num_nodes=Data([0]))

    def build(self, ids, logits, hidden, roots, out):
        count = 48 if self.adaptive_budget is None else self.adaptive_budget.active.budget
        return self.kernel.build_tree_from_sorted_child_scores(
            ids,
            logits,
            hidden,
            out,
            selection_budget=count,
            allow_continuous_budget=self.adaptive_budget is not None,
        )


class Speculator:
    def __init__(self, builder, controller):
        self.tree_builder, self.adaptive_budget = builder, controller
        self.budget, self.suppress_build = 48, False

    def propose(self, batch, *, num_speculative_tokens=None):
        if num_speculative_tokens == 0 or self.suppress_build:
            # Match the actual DFlash/core interface: no builder, yet the
            # returned reusable physical buffer still has all C48 columns.
            return self.tree_builder.out.tokens
        if self.adaptive_budget is not None:
            self.adaptive_budget.active = SimpleNamespace(budget=15)
        tree = self.tree_builder.build(SimpleNamespace(shape=(1, 15, 64)), None, None, None, self.tree_builder.out)
        if self.adaptive_budget is not None:
            self.adaptive_budget.active = None
        return tree.tokens


class Handler:
    def __init__(self, states, speculator):
        self.req_states, self.speculator = states, speculator
        self._draft_tokens_by_req, self.original_calls = {}, 0

    def set_draft_tokens(self, batch, tokens):
        self.original_calls += 1
        width = tokens.shape[1]
        self._draft_tokens_by_req[batch.req_ids[0]] = (15 if width else 0) if self.speculator.adaptive_budget else width


class Runner:
    def __init__(self, states, speculator, handler):
        self.req_states, self.speculator, self.draft_tokens_handler = states, speculator, handler

    def _remove_request(self, req_id):
        self.req_states.req_id_to_index.pop(req_id)
        self.draft_tokens_handler._draft_tokens_by_req.pop(req_id, None)
        return True

    def prepare_inputs(self, batch):
        return batch


def batch(*, prefill=False, count=15, width=None, slot=0):
    return SimpleNamespace(
        num_reqs=1,
        req_ids=["request"],
        idx_mapping=[slot],
        idx_mapping_np=[slot],
        num_draft_tokens_per_req=[0 if prefill else count],
        is_prefilling_np=[prefill],
        query_start_loc_np=[0, width or (81 if prefill else count + 1)],
        num_tokens=width or (81 if prefill else count + 1),
    )


class TestSameBudgetAudit(unittest.TestCase):
    def fixture(self, directory, mode="native", *, corrupt_kernel=False, corrupt_publish=False, kernel_error=False):
        self.kernel_calls, self.core_views = [], []

        def kernel(ids, logits, hidden, out, **kwargs):
            self.kernel_calls.append(kwargs.copy())
            if kernel_error:
                raise ValueError("kernel fixture failure")
            out.num_nodes = Data([48 if corrupt_kernel else kwargs["selection_budget"]])
            return out

        kernel_module = SimpleNamespace(build_tree_from_sorted_child_scores=kernel)
        controller = (
            None
            if mode == "native"
            else SimpleNamespace(fixed_budget=15, profile=None, active=None, last_consumed=(), _live_peaks={})
        )
        states = States()
        builder = Builder(kernel_module, controller)
        speculator = Speculator(builder, controller)
        handler = Handler(states, speculator)
        runner = Runner(states, speculator, handler)

        def core_publish(owner, current, view):
            self.core_views.append(view.data)
            owner._draft_tokens_by_req[current.req_ids[0]] = 48 if corrupt_publish else view.shape[1]

        audit = SameBudgetAudit(
            runner,
            mode=mode,
            rank=0,
            path=Path(directory) / "audit.jsonl",
            kernel_module=kernel_module,
            core_publish=core_publish,
        )
        audit.install()
        audit.set_phase("UNTRACED")
        states.add_request("request")
        first = runner.prepare_inputs(batch(prefill=True))
        return audit, runner, first, kernel

    def publish(self, runner, first, *, num_speculative_tokens=15, publication_width=None):
        tokens = runner.speculator.propose(first, num_speculative_tokens=num_speculative_tokens)
        self.assertEqual(tokens.shape, (1, 48))
        # The actual core slices only at publication, not at proposal return.
        width = num_speculative_tokens if publication_width is None else publication_width
        runner.draft_tokens_handler.set_draft_tokens(first, tokens[:, :width])

    def test_both_arms_build_publish_consume_actual15_in_C48_and_restore(self):
        for mode in ("native", "on"):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory(dir=ROOT) as directory:
                audit, runner, first, kernel = self.fixture(directory, mode)
                self.publish(runner, first)
                runner.prepare_inputs(batch())
                self.assertEqual(self.kernel_calls[0]["selection_budget"], 15)
                self.assertEqual(runner.speculator.budget, 48)
                self.assertEqual(audit.consumptions, 1)
                self.assertIs(runner.speculator.tree_builder.kernel.build_tree_from_sorted_child_scores, kernel)
                if mode == "native":
                    self.assertEqual(self.core_views, [[list(range(15))]])
                    self.assertEqual(runner.draft_tokens_handler.original_calls, 0)
                else:
                    self.assertEqual(runner.draft_tokens_handler.original_calls, 1)
                runner._remove_request("request")
                audit.restore()
                self.assertTrue(audit.restored)
                self.assertEqual(runner.speculator.tree_builder.common_top64, mode == "on")

    def test_builder_only_fix_cannot_silently_publish48(self):
        with tempfile.TemporaryDirectory(dir=ROOT) as directory:
            audit, runner, first, _ = self.fixture(directory, corrupt_publish=True)
            with self.assertRaisesRegex(RuntimeError, "handler did not publish"):
                self.publish(runner, first)
            self.assertTrue(audit.failed)
            audit.stream.close()

    def test_wrong_actual_num_nodes_is_rejected(self):
        with tempfile.TemporaryDirectory(dir=ROOT) as directory:
            audit, runner, first, _ = self.fixture(directory, corrupt_kernel=True)
            with self.assertRaisesRegex(RuntimeError, "num_nodes is not15"):
                self.publish(runner, first)
            audit.stream.close()

    def test_same_width_with_wrong_target_M_is_rejected(self):
        with tempfile.TemporaryDirectory(dir=ROOT) as directory:
            audit, runner, first, _ = self.fixture(directory)
            self.publish(runner, first)
            with self.assertRaisesRegex(RuntimeError, "query shape"):
                runner.prepare_inputs(batch(width=49))
            audit.stream.close()

    def test_changed_slot_or_generation_cannot_consume_pending(self):
        for corruption in ("slot", "generation"):
            with self.subTest(corruption=corruption), tempfile.TemporaryDirectory(dir=ROOT) as directory:
                audit, runner, first, _ = self.fixture(directory)
                self.publish(runner, first)
                if corruption == "slot":
                    runner.req_states.req_id_to_index["request"] = 1
                else:
                    audit.pending["request"]["owner"] = ("request", 0, 99)
                with self.assertRaisesRegex(RuntimeError, "slot mapping|stale/unknown"):
                    runner.prepare_inputs(batch())
                audit.stream.close()

    def test_kernel_exception_restores_callable_but_never_claims_state_rollback(self):
        with tempfile.TemporaryDirectory(dir=ROOT) as directory:
            audit, runner, first, kernel = self.fixture(directory, kernel_error=True)
            with self.assertRaisesRegex(ValueError, "kernel fixture"):
                self.publish(runner, first)
            self.assertIs(runner.speculator.tree_builder.kernel.build_tree_from_sorted_child_scores, kernel)
            with self.assertRaisesRegex(RuntimeError, "fresh engine"):
                runner.speculator.propose(first)
            self.assertFalse(audit.restored)
            audit.stream.close()

    def test_skip0_and_retirement_slot_reuse_remain_real(self):
        for mode in ("native", "on"):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory(dir=ROOT) as directory:
                audit, runner, first, _ = self.fixture(directory, mode)
                self.publish(runner, first, num_speculative_tokens=0)
                self.assertEqual(self.kernel_calls, [])
                self.assertEqual(audit.builds, 0)
                self.assertEqual(audit.skips, 1)
                self.assertEqual(runner.draft_tokens_handler._draft_tokens_by_req["request"], 0)
                self.assertEqual(self.core_views, [])
                runner.prepare_inputs(batch(count=0))
                runner._remove_request("request")
                runner.req_states.add_request("request")
                self.assertEqual(audit.live["request"], (0, 2))
                self.assertFalse(audit.pending)
                runner._remove_request("request")
                audit.restore()

    def test_missing_build_with_physical48_cannot_be_relabelled_skip(self):
        with tempfile.TemporaryDirectory(dir=ROOT) as directory:
            audit, runner, first, _ = self.fixture(directory)
            runner.speculator.suppress_build = True
            with self.assertRaisesRegex(RuntimeError, "Real build/skip action differs"):
                self.publish(runner, first)
            self.assertTrue(audit.failed)
            audit.stream.close()

    def test_real_skip_requires_later_empty_handler_slice(self):
        with tempfile.TemporaryDirectory(dir=ROOT) as directory:
            audit, runner, first, _ = self.fixture(directory)
            with self.assertRaisesRegex(RuntimeError, "Publication changed proposal skip state"):
                self.publish(runner, first, num_speculative_tokens=0, publication_width=15)
            self.assertTrue(audit.failed)
            self.assertFalse(audit.pending)
            audit.stream.close()

    def test_both_arm_startup_parameters_match_outside_declared_controller(self):
        native, on = (configuration(mode, "target", "draft") for mode in ("native", "on"))
        nt, ot = native.pop("additional_config"), on.pop("additional_config")
        self.assertEqual(native, on)
        self.assertEqual(native["max_num_seqs"], 8)
        self.assertEqual(native["num_gpu_blocks_override"], 2176)
        native_tree, on_tree = nt["tree_spec_config"], ot["tree_spec_config"]
        self.assertEqual(native_tree.pop("amtb"), "OFF")
        self.assertEqual(on_tree.pop("amtb"), "ON")
        self.assertNotIn("amtb_fixed_budget", native_tree)
        self.assertEqual(on_tree.pop("amtb_fixed_budget"), 15)
        self.assertEqual(native_tree, on_tree)
        self.assertEqual(native_tree["amtb_profile"], "continuous_v2")

    def test_default_is_no_model_and_no_input_io(self):
        self.assertEqual(main([]), 0)


if __name__ == "__main__":
    unittest.main()
