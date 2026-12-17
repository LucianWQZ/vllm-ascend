# SPDX-License-Identifier: Apache-2.0
"""Build an immutable prompt index for repetitive inputs. Never add generated tokens."""

from dataclasses import replace

from .history_selector15 import RequestLocalHistory15


def may_copy(prompt: list[int]) -> bool:
    """One bounded admission pass, independent of the generated continuation."""
    if len(prompt) < 128:
        return False
    seen = set()
    repeats = 0
    for i in range(2, len(prompt)):
        key = (prompt[i - 2], prompt[i - 1], prompt[i])
        if key in seen:
            repeats += 1
            if repeats == 8:
                return True
        else:
            seen.add(key)
    return False


class GatedHistory15(RequestLocalHistory15):
    name = "history_pair15_v1"

    def __init__(self, max_requests, device, expansion=None):
        super().__init__(max_requests, device)
        self.expansion = expansion
        self.index_expansions = 0
        self.unindexed = set()
        self.bypassed = self.mixed_rows = self.mixed_skipped = 0

    def _seed(self, slot, prompt):
        if may_copy(prompt):
            hints = prompt if self.expansion is None else self.expansion(prompt)
            probes = super()._seed(slot, prompt, hints=hints)
            self.index_expansions += int(hints is not prompt)
            return probes
        # This generation never enters history mode. A later indexed owner
        # overwrites the entire table before the first build on this slot.
        self.last_positions[slot].fill_(-2)
        self.unindexed.add(slot)
        self.bypassed += 1
        return 0

    def on_removed(self, request_id):
        owner = self.owners.get(request_id)
        super().on_removed(request_id)
        if owner is not None:
            self.unindexed.discard(owner[0])

    def context(self, batch, req_states, positions, root_position_stride):
        ctx = super().context(batch, req_states, positions, root_position_stride)
        if self.unindexed:
            skipped = sum(self.owners[r][0] in self.unindexed for r in batch.req_ids)
            if skipped == len(batch.req_ids):
                return replace(ctx, native_only=True)
            if skipped:
                self.mixed_rows += len(batch.req_ids)
                self.mixed_skipped += skipped
        return ctx

    def status(self, *, include_device_metrics=False):
        return dict(
            super().status(include_device_metrics=include_device_metrics),
            index_policy="bounded_suffix_guarded_v1" if self.expansion is not None else "original",
            index_expansions=self.index_expansions,
            unindexed_active=len(self.unindexed),
            unindexed_admissions=self.bypassed,
            mixed_top64_rows=self.mixed_rows,
            mixed_unindexed_rows=self.mixed_skipped,
        )
