# SPDX-License-Identifier: Apache-2.0
"""Host ownership/ordered-KV/fallback checks for shared short-tree packets."""

import importlib.util
import unittest
from pathlib import Path

PATH = Path(__file__).resolve().parents[3] / "vllm_ascend/ops/stable_cross_request_plan.py"
SPEC = importlib.util.spec_from_file_location("_cross_request_plan_test", PATH)
PLAN = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(PLAN)


def requests(widths, lengths):
    result = []
    begin = 0
    for req, (width, length) in enumerate(zip(widths, lengths)):
        result.append(
            dict(
                request=req,
                begin=begin,
                end=begin + width,
                kv_length=length,
                rows=[(begin + local, list(range(length - width + local + 1))) for local in range(width)],
            )
        )
        begin += width
    return result


class TestCrossRequestB16Plan(unittest.TestCase):
    def test_two_width8_requests_keep_distinct_sources_and_order(self):
        (group,) = PLAN.tail_groups(requests([8, 8], [128, 128]))
        (packet,) = PLAN.packet_map(group)
        self.assertEqual((group["old_SDK_calls"], group["new_SDK_calls"]), (2, 1))
        self.assertEqual([row for _, row, _ in packet], list(range(16)))
        self.assertEqual([source for source, _, _ in packet], [0] * 8 + [1] * 8)
        for source, row, visible in packet:
            self.assertEqual(visible, tuple(range(121 + row % 8)))

    def test_eight_requests_use_four_packets_without_dummy_scatter(self):
        (group,) = PLAN.tail_groups(requests([8] * 8, [2097] * 8))
        packets = PLAN.packet_map(group)
        self.assertEqual(len(packets), 4)
        self.assertEqual(sorted(row for p in packets for _, row, _ in p), list(range(64)))
        self.assertTrue(all(len(p) == 16 for p in packets))

    def test_distinct_buckets_never_share_a_packet(self):
        groups = PLAN.tail_groups(requests([8] * 4, [128, 128, 256, 256]))
        self.assertEqual([g["bucket"] for g in groups], [128, 256])
        self.assertEqual([[r["request"] for r in g["requests"]] for g in groups], [[0, 1], [2, 3]])

    def test_crossing_request_and_wide_requests_keep_original_path(self):
        groups = PLAN.tail_groups(requests([8] * 3, [131, 128, 128]))
        self.assertEqual([r["request"] for r in groups[0]["requests"]], [1, 2])
        self.assertEqual(PLAN.tail_groups(requests([16, 25, 33, 49], [128] * 4)), [])

    def test_no_call_saving_keeps_original_path(self):
        self.assertEqual(PLAN.tail_groups(requests([15, 15], [128, 128])), [])
        self.assertEqual(PLAN.tail_groups(requests([8], [128])), [])

    def test_duplicate_request_is_rejected(self):
        data = requests([8, 8], [128, 128])
        data[1]["request"] = 0
        with self.assertRaises(AssertionError):
            PLAN.tail_groups(data)


if __name__ == "__main__":
    unittest.main()
