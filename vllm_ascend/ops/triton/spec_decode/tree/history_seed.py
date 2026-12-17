"""Same-table CPU construction with fewer temporary Python containers.

Hash, full-key collision checks, insertion order and every device-visible byte
match HistoryIndex in default mode. The immutable prompt option uses bigram padding. No cross-request state or answer cache is added.
"""

from .history_index_layout import MAX_CONTEXT, TABLE_CAPACITY, HistoryIndex


class FastHistoryIndex(HistoryIndex):
    def __init__(self, prompt=(), *, decline_conflicts=False, prefix_hints=False):
        self.prefix_hints = prefix_hints
        self.decline_conflicts = decline_conflicts
        super().__init__(prompt)

    def extend(self, complete_committed_prefix):
        length = len(complete_committed_prefix)
        if not self.last_indexed < length <= MAX_CONTEXT:
            if self.last_indexed == length - 1:
                return
            raise ValueError("Committed prefix cannot shrink within an owner generation")
        prefix = list(map(int, complete_committed_prefix))
        table = self.table
        minimum = 2 if self.prefix_hints else 3
        for end in range(max(minimum, self.last_indexed + 1), length):
            follower = prefix[end]
            for n in range(minimum, min(5, end) + 1):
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
                if self.prefix_hints and n == 2:
                    # A unique pair determines the follower of all longer
                    # matches. -1 marks the prompt boundary, -2 a repeat.
                    table[offset + 1] = (prefix[start - 3] if start >= 3 else -1) if empty else -2
                    table[offset + 2] = prefix[start - 2] if start >= 2 else -1
                    table[offset + 3] = prefix[start - 1] if start >= 1 else -1
                # A negative endpoint vetoes this exact suffix, including
                # when a third occurrence repeats the most recent follower.
                conflict = self.decline_conflicts and not empty and (
                    table[offset + 7] < 0 or table[offset + 6] != follower
                )
                table[offset + 6] = follower
                table[offset + 7] = -1 if conflict else end
                self.insert_probes += probe
                self.max_probe = max(self.max_probe, probe)
        self.last_indexed = length - 1
