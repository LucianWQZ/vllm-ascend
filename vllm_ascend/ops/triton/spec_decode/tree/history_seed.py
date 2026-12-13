"""Same-table CPU construction with fewer temporary Python containers.

Hash, full-key collision checks, insertion order and every device-visible byte
match HistoryIndex. No cross-request state or answer cache is added.
"""

from .history_index_layout import MAX_CONTEXT, TABLE_CAPACITY, HistoryIndex


class FastHistoryIndex(HistoryIndex):
    def extend(self, complete_committed_prefix):
        length = len(complete_committed_prefix)
        if not self.last_indexed < length <= MAX_CONTEXT:
            if self.last_indexed == length - 1:
                return
            raise ValueError("Committed prefix cannot shrink within an owner generation")
        prefix = list(map(int, complete_committed_prefix))
        table = self.table
        for end in range(max(3, self.last_indexed + 1), length):
            follower = prefix[end]
            for n in range(3, min(5, end) + 1):
                start = end - n
                value = 2166136261
                for position in range(start, end):
                    value = ((value ^ prefix[position]) * 16777619) & 0xFFFFFFFF
                slot = value & (TABLE_CAPACITY - 1)
                for probe in range(1, TABLE_CAPACITY + 1):
                    offset = slot * 8
                    old_length = table[offset]
                    empty = old_length == 0
                    if empty:
                        break
                    if old_length == n:
                        for j in range(n):
                            if table[offset + 6 - n + j] != prefix[start + j]:
                                break
                        else:
                            break
                    slot = (slot + 1) & (TABLE_CAPACITY - 1)
                else:
                    raise AssertionError("Index capacity exceeds all legal context keys")
                if empty:
                    table[offset] = n
                    for column in range(1, 6 - n):
                        table[offset + column] = -1
                    for j in range(n):
                        table[offset + 6 - n + j] = prefix[start + j]
                    self.entries += 1
                table[offset + 6] = follower
                table[offset + 7] = end
                self.insert_probes += probe
                self.max_probe = max(self.max_probe, probe)
        self.last_indexed = length - 1
