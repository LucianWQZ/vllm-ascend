"""Exact request-local n3/n4/n5 index with bounded context and no answer cache.

One owner inserts followers in committed-token order. Open addressing compares
the complete key, so a hash collision changes probe cost, never the suggestion.
The production device version uses the same int32 table rows and FNV-1a hash.
"""

from array import array

MAX_CONTEXT = 2048
TABLE_CAPACITY = 16384
ENTRY_WIDTH = 8
MIN_N, MAX_N = 3, 5


def key_hash(tokens):
    value = 2166136261
    for token in tokens:
        value = ((value ^ int(token)) * 16777619) & 0xFFFFFFFF
    return value


class HistoryIndex:
    def __init__(self, prompt=()):
        if len(prompt) > MAX_CONTEXT:
            raise ValueError("History index supports the declared context2048")
        self.table = array("i", [0]) * (TABLE_CAPACITY * ENTRY_WIDTH)
        self.last_indexed = -1
        self.entries = 0
        self.max_probe = 0
        self.insert_probes = 0
        self.extend(prompt)

    def _find(self, key):
        slot = key_hash(key) & (TABLE_CAPACITY - 1)
        expected = list(map(int, key))
        for probe in range(TABLE_CAPACITY):
            offset = slot * ENTRY_WIDTH
            length = self.table[offset]
            if length == 0 or (
                length == len(key) and list(self.table[offset + 6 - length : offset + 6]) == expected
            ):
                return offset, probe + 1, length == 0
            slot = (slot + 1) & (TABLE_CAPACITY - 1)
        raise AssertionError("Index capacity exceeds all legal context keys")

    def extend(self, complete_committed_prefix):
        if not self.last_indexed < len(complete_committed_prefix) <= MAX_CONTEXT:
            if self.last_indexed == len(complete_committed_prefix) - 1:
                return
            raise ValueError("Committed prefix cannot shrink within an owner generation")
        for end in range(self.last_indexed + 1, len(complete_committed_prefix)):
            for n in range(MIN_N, MAX_N + 1):
                if end < n:
                    continue
                key = tuple(complete_committed_prefix[end - n : end])
                offset, probes, empty = self._find(key)
                expected = [n, *([-1] * (MAX_N - n)), *map(int, key)]
                self.table[offset : offset + 6] = array("i", expected)
                self.table[offset + 6] = int(complete_committed_prefix[end])
                self.table[offset + 7] = end
                self.entries += int(empty)
                self.insert_probes += probes
                self.max_probe = max(self.max_probe, probes)
        self.last_indexed = len(complete_committed_prefix) - 1

    def lookup(self, context):
        for n in range(min(MAX_N, len(context)), MIN_N - 1, -1):
            offset, _, empty = self._find(tuple(context[-n:]))
            if not empty:
                return self.table[offset + 6], n, self.table[offset + 7]
        return -1, 0, -1
