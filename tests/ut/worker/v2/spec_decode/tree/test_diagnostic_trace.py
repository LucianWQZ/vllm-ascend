# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import importlib.util
import sys
import unittest
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

SOURCE = Path(__file__).resolve().parents[6] / "vllm_ascend/worker/v2/spec_decode/tree/diagnostic_trace.py"
SPEC = importlib.util.spec_from_file_location("target_commit_diagnostic_under_test", SOURCE)
TRACE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(TRACE)
STATE_SPEC = importlib.util.spec_from_file_location(
    "committed_state_diagnostic_under_test", SOURCE.with_name("diagnostic_state.py")
)
STATE = importlib.util.module_from_spec(STATE_SPEC)
STATE_SPEC.loader.exec_module(STATE)
READER_SPEC = importlib.util.spec_from_file_location(
    "committed_state_reader_under_test", SOURCE.parents[5] / "benchmarks/amtb/read_gsm_committed_state.py"
)
STATE_READER = importlib.util.module_from_spec(READER_SPEC)
READER_SPEC.loader.exec_module(STATE_READER)


class TestOrderedTargetCommit(unittest.TestCase):
    def row(self):
        return {
            "request_id": "request-a",
            "slot_generation": 2,
            "output_offset_before": 57,
            "tree_verification": True,
            "query_start": 10,
            "query_end": 15,
            "logit_start": 3,
            "logit_end": 8,
        }

    def test_bonus_token_uses_last_accepted_node_actual_logit(self):
        row = self.row()
        argmax = [0, 0, 0, 40, 41, 42, 43, 44]
        indices = [0, 1, 2, 10, 11, 12, 13, 14]
        links = TRACE.target_token_links(row, [40, 42, 44], [2, 4], argmax, indices)
        self.assertEqual([x["output_offset"] for x in links], [57, 58, 59])
        self.assertEqual([x["target_query_row"] for x in links], [10, 12, 14])
        self.assertEqual([x["target_logit_row"] for x in links], [3, 5, 7])

    def test_prefill_is_last_prompt_row_not_root_at_query_start(self):
        row = self.row()
        row.update(tree_verification=False, output_offset_before=0, logit_end=4)
        links = TRACE.target_token_links(row, [91], [], [0, 0, 0, 91], [0, 1, 2, 14])
        self.assertEqual(links[0]["target_query_row"], 14)
        self.assertIsNone(links[0]["source_node_id"])

    def test_wrong_verifier_token_and_cross_request_row_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "argmax"):
            TRACE.target_token_links(self.row(), [99], [], [0, 0, 0, 40], [0, 1, 2, 10])
        with self.assertRaisesRegex(ValueError, "another request"):
            TRACE.target_token_links(self.row(), [40], [], [0, 0, 0, 40], [0, 1, 2, 99])

    def test_incomplete_path_cannot_invent_target_connection(self):
        with self.assertRaisesRegex(ValueError, "accepted path"):
            TRACE.target_token_links(self.row(), [40, 42, 44], [2], [0] * 8, list(range(8)))

    def events(self):
        row = self.row()
        row["token_links"] = [{"output_offset": 58, "target_query_row": 12, "token_id": 42}]
        sample = {"event": "sample", "event_seq": 6, "target_id": 3, "rows": [row]}
        commit = {"event": "commit", "event_seq": 7, "target_id": 3, "sample_event_seq": 6}
        return sample, commit

    def test_only_successfully_committed_sample_can_produce_first_difference(self):
        sample, commit = self.events()
        matched = TRACE.find_committed_token([sample, commit], "request-a", 58)
        self.assertEqual(matched["sample"]["target_id"], 3)
        self.assertEqual(matched["row"]["slot_generation"], 2)
        with self.assertRaisesRegex(ValueError, "found 0"):
            TRACE.find_committed_token([sample], "request-a", 58)
        with self.assertRaisesRegex(ValueError, "earlier"):
            TRACE.find_committed_token([commit, sample], "request-a", 58)

    def test_duplicate_request_generation_and_wrong_sample_sequence_fail_closed(self):
        sample, commit = self.events()
        with self.assertRaisesRegex(ValueError, "found 2"):
            TRACE.find_committed_token([sample, commit, sample, commit], "request-a", 58)
        commit["sample_event_seq"] = 5
        with self.assertRaisesRegex(ValueError, "different sample generation"):
            TRACE.find_committed_token([sample, commit], "request-a", 58)

    def test_actual_tree_ancestry_reads_nonroot_parent_layout_and_real_packed_rows(self):
        inputs = {
            "input_ids": [99, 90, 91, 92, 93],
            "positions": [99, 80, 81, 81, 82],
            "kv_cache_positions": [99, 80, 81, 82, 83],
            "tree": {
                "parents": [[0, 0, 1]],
                "depths": [[1, 1, 2]],
                "visibility": [[[True, False, False], [False, True, False], [True, False, True]]],
            },
        }
        row = {"query_start": 1, "query_end": 5, "row_in_batch": 0}
        token = {"source_node_id": 3, "target_query_row": 4}
        path = TRACE.target_semantic_path(inputs, row, token)
        self.assertEqual([item["token_id"] for item in path], [90, 91, 93])
        self.assertEqual([item["position"] for item in path], [80, 81, 82])
        self.assertEqual([item["kv_cache_position"] for item in path], [80, 81, 83])
        inputs["tree"]["visibility"][0][2][1] = True
        with self.assertRaisesRegex(ValueError, "visibility mask"):
            TRACE.target_semantic_path(inputs, row, token)

    def test_metadata_enum_and_opaque_event_are_distinguished(self):
        class AttentionState(Enum):
            SPEC = 4

        @dataclass
        class Metadata:
            state: AttentionState
            device_event: object

        opaque = []
        copied = TRACE.snapshot_metadata(Metadata(AttentionState.SPEC, object()), opaque)
        self.assertEqual(copied["state"]["value"], 4)
        self.assertEqual(opaque[0]["path"], "metadata.device_event")
        self.assertFalse(copied["device_event"]["independent_copy_supported"])

    @unittest.skipUnless(importlib.util.find_spec("torch"), "CPU torch is needed for cache-page evidence")
    def test_snapshot_uses_allocated_pages_and_copies_padded_payload_independently(self):
        import torch

        # These pages have padding between payloads. The unallocated block-table
        # tail deliberately names real stale pages and must not become evidence.
        storage = torch.arange(10 * 16).reshape(10, 16)
        cache = storage[:, :3]
        counter = SimpleNamespace(gpu=torch.tensor([9]))
        runner = SimpleNamespace(
            speculator=SimpleNamespace(draft_attn_layer_names={"draft"}),
            compilation_config=SimpleNamespace(static_forward_context={"target": SimpleNamespace(kv_cache=cache)}),
            kv_cache_config=SimpleNamespace(kv_cache_groups=[SimpleNamespace(layer_names=["target", "draft"])]),
            block_tables=SimpleNamespace(
                block_tables=[SimpleNamespace(gpu=torch.tensor([[2, 5, 7, 8]]))],
                num_blocks=SimpleNamespace(np={(0, 0): 2}),
            ),
            req_states=SimpleNamespace(
                num_computed_tokens=counter,
                total_len=counter,
                last_sampled_tokens=torch.tensor([42]),
            ),
            model_state=SimpleNamespace(
                _tree_prev_path=torch.tensor([[0, 1]]),
                _tree_prev_num_sampled=torch.tensor([2]),
                num_accepted_tokens_gpu=torch.tensor([1]),
            ),
        )
        batch = SimpleNamespace(num_reqs=1, idx_mapping_np=[0], idx_mapping=torch.tensor([0]), req_ids=["r"])
        fake_layout = SimpleNamespace(iter_unique_kv_cache_tensors=lambda tensor: [tensor])
        with patch.dict(sys.modules, {"vllm_ascend.worker.v2.spec_decode.tree.kv_layout": fake_layout}):
            snapshot = TRACE.snapshot_live_target_state(runner, batch, {"index": torch.tensor([2])})
            pages = snapshot["cache_pages"]["0:target:0"]
            self.assertEqual(pages["page_ids"].tolist(), [2, 5])
            self.assertEqual(pages["stride"], (16, 1))
            expected = torch.stack([cache[2].clone(), cache[5].clone()])
            self.assertTrue(torch.equal(pages["values"], expected))
            cache[2].fill_(-1)
            self.assertTrue(torch.equal(pages["values"], expected))
            self.assertFalse(snapshot["physical_state_replay_qualified"])
            runner.block_tables.num_blocks.np[0, 0] = 5
            with self.assertRaisesRegex(RuntimeError, "ownership exceeds"):
                TRACE.snapshot_live_target_state(runner, batch, {})

    @unittest.skipUnless(importlib.util.find_spec("torch"), "CPU torch is needed for cache-page evidence")
    def test_committed_gdn_reads_only_actual_root_and_ordered_history(self):
        import torch

        conv = torch.arange(8 * 10 * 6).reshape(8, 10, 6)[:, :7, :4]
        ssm = torch.arange(8 * 2 * 2 * 4).reshape(8, 2, 2, 4)[:, :, :, :3]
        init, states = torch.tensor([[5, 2, 3, 2]]), torch.tensor([[2, 3, 4, 6]])
        spec = SimpleNamespace(
            init_state_indices=init,
            conv_prefix_src=torch.tensor([[4, 6, 5]]),
            conv_window_rows=torch.zeros(4, 4, dtype=torch.int),
            spec_causal_conv1d=SimpleNamespace(cache_indices=states),
            verify_plan=SimpleNamespace(
                rows=1,
                actual_seq_lengths=torch.tensor([0, 4]),
                token_indices=torch.arange(4),
                out_indices=torch.arange(4),
                init_state_indices=init,
                state_indices=states,
            ),
        )
        metadata = SimpleNamespace(
            num_actual_tokens=4,
            num_prefills=0,
            num_decodes=0,
            spec_decode_metadata=spec,
            spec_state_indices_tensor=states,
        )
        copies = STATE.BoundedCopies(4096)
        result = STATE.gdn_committed_reads(conv, ssm, metadata, torch.tensor([0, 1, 0]), copies, conv_dim_first=False)
        self.assertTrue(torch.equal(result["root_ssm"], ssm[5]))
        expected_history = torch.stack([conv[2, 4], conv[2, 6], conv[2, 5]])
        self.assertTrue(torch.equal(result["committed_conv_history_oldest_first"], expected_history))
        self.assertEqual(result["consumer_route"], "indexed")
        self.assertEqual(result["conv_source_columns"], [4, 6, 5])
        ssm[5].fill_(-1)
        conv[2, 4].fill_(-1)
        self.assertFalse(bool((result["root_ssm"] == -1).any()))
        self.assertTrue(torch.equal(result["committed_conv_history_oldest_first"], expected_history))
        init[0, 2] = 7
        with self.assertRaisesRegex(ValueError, "earlier parent"):
            STATE.gdn_committed_reads(
                conv, ssm, metadata, torch.tensor([0, 1, 0]), STATE.BoundedCopies(4096), conv_dim_first=False
            )

    @unittest.skipUnless(importlib.util.find_spec("torch"), "CPU torch is needed for cache-page evidence")
    def test_linear_committed_prefix_ignores_uncomputed_tail_and_enforces_byte_limit(self):
        import torch

        cache = torch.arange(10 * 4 * 2 * 3).reshape(10, 4, 2, 3)
        result = STATE.linear_prefix_read(cache, torch.tensor([7, 2, 99]), 5, 4, STATE.BoundedCopies(4096))
        self.assertEqual(result["physical_pages"], [7, 2])
        self.assertTrue(torch.equal(result["computed_prefix_values"], torch.cat([cache[7], cache[2, :1]])))
        with self.assertRaisesRegex(ValueError, "byte limit"):
            STATE.linear_prefix_read(cache, torch.tensor([7, 2]), 5, 4, STATE.BoundedCopies(1))
        copies = STATE.BoundedCopies(8)
        tensor = torch.tensor([1, 2], dtype=torch.int32)
        self.assertIs(copies.copy(tensor), copies.copy(tensor))
        self.assertEqual(copies.bytes, 8)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "CPU torch is needed for state evidence")
    def test_state_reader_compares_semantic_reads_and_keeps_replay_unqualified(self):
        import copy

        import torch

        state = {
            "computed_prefix": 129,
            "target_id": 9,
            "input_ids": torch.tensor([310]),
            "positions": torch.tensor([129]),
            "actual_target_tokens": 49,
            "copied_tensor_payload_bytes": 80,
            "layers": {
                "model.layers.0.linear_attn": {
                    "kind": "gdn_committed_reads",
                    "read_state": {
                        "root_ssm": torch.tensor([1.0, 2.0]),
                        "committed_conv_history_oldest_first": torch.tensor([[3.0]]),
                        "root_ssm_page": 4,
                        "conv_page": 5,
                        "conv_source_columns": [3],
                        "consumer_route": "indexed",
                    },
                }
            },
        }
        other = copy.deepcopy(state)
        other["actual_target_tokens"] = 33
        other["layers"]["model.layers.0.linear_attn"]["read_state"]["root_ssm_page"] = 19
        result = STATE_READER.compare_states(state, other)
        self.assertTrue(result["all_captured_existing_state_reads_bitwise_equal"])
        self.assertFalse(result["physical_state_replay_qualified"])
        other["layers"]["model.layers.0.linear_attn"]["read_state"]["root_ssm"][1] = 2.125
        result = STATE_READER.compare_states(state, other)
        self.assertEqual(
            result["first_transformer_layer_with_different_preexisting_read_state"], "model.layers.0.linear_attn"
        )
        self.assertFalse(result["all_captured_existing_state_reads_bitwise_equal"])


if __name__ == "__main__":
    unittest.main()
