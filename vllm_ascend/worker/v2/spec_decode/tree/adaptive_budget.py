# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Host-only budget and publication state for an explicitly finite cohort.

This is the V36 finite-eight state machine expressed at native call sites.
The signal describes this proposal, after the current Target forward. It does
not predict how many requests the scheduler will execute on the next forward.
"""

from collections.abc import Mapping
from dataclasses import dataclass

PROFILE = "finite8_15_32_v1"
COHORT_SIZE = 8
NARROW_BUDGET = 15
WIDE_BUDGET = 32
MAX_WIDE_OWNERS = 4
STORAGE_CAPACITY = 48


def select_budget(rows: int | None, has_prefill: bool | None) -> int:
    """Unknown/empty states start narrow; only known decode batches widen."""
    if rows is not None and (type(rows) is not int or not 0 <= rows <= COHORT_SIZE):
        raise ValueError("AMTB requires an actual proposal request count in 1..8")
    if has_prefill is not None and type(has_prefill) is not bool:
        raise ValueError("AMTB requires the proposal's host prefill flag")
    if rows is None or has_prefill is None or rows == 0:
        return NARROW_BUDGET
    return NARROW_BUDGET if has_prefill or rows > MAX_WIDE_OWNERS else WIDE_BUDGET


@dataclass(frozen=True)
class BudgetDecision:
    generation: int
    batch_identity: int
    request_ids: tuple[str, ...]
    slots: tuple[int, ...]
    budget: int


class AdaptiveTreeBudget:
    """Freeze one decision through build and publication; fail closed on error.

    A cohort contains eight independent requests, isolated complete prefills,
    followed by decode batches containing the entire remaining resident set.
    No request joins during decode. Reuse starts after native retirement has
    removed every old request and its pending publication.
    """

    def __init__(self, profile: str = PROFILE):
        if profile != PROFILE:
            raise ValueError(f"Unsupported AMTB profile: {profile}")
        self.generation = 0
        self.cohort_index = -1
        self.initial_ids: set[str] = set()
        self.last_decode_ids: set[str] | None = None
        self.wide_owners: set[str] = set()
        self.active: BudgetDecision | None = None
        self.completed: BudgetDecision | None = None
        self.built = False
        self.failed = False
        self.histogram: dict[str, int] = {}

    def _require(self, condition: bool, message: str) -> None:
        if not condition:
            self.failed = True
            raise RuntimeError(message)

    def begin(self, batch, residents: Mapping[str, int], pending_ids: set[str], cached_ids: set[str]) -> BudgetDecision:
        self._require(not self.failed, "AMTB failed; restart the worker before reuse")
        self._require(self.active is None and self.completed is None, "Unconsumed AMTB proposal")
        self._require(not pending_ids, "Earlier tree publication is still pending")
        self._require(not getattr(batch, "is_dummy", False), "AMTB does not support graph capture")
        self._require(not batch.has_structured_output_reqs, "AMTB does not support structured decoding")
        rows = batch.num_reqs
        prefill = batch.has_prefill
        self._require(type(rows) is int and 1 <= rows <= COHORT_SIZE, "Invalid proposal request count")
        self._require(type(prefill) is bool, "Missing actual host prefill flag")
        self._require(
            type(batch.num_tokens) is int
            and batch.num_tokens > 0
            and type(batch.num_tokens_after_padding) is int
            and batch.num_tokens_after_padding >= batch.num_tokens
            and type(batch.num_reqs_after_padding) is int
            and rows <= batch.num_reqs_after_padding <= COHORT_SIZE,
            "Invalid current Target execution shape",
        )
        request_ids = tuple(batch.req_ids[:rows])
        slots = tuple(int(slot) for slot in batch.idx_mapping_np[:rows])
        ids = set(request_ids)
        self._require(
            len(request_ids) == len(slots) == len(ids) == len(set(slots)) == rows
            and all(slot >= 0 and residents.get(req) == slot for req, slot in zip(request_ids, slots)),
            "AMTB proposal request/slot mapping changed",
        )
        resident_ids = set(residents)
        if prefill:
            self._require(rows == 1, "AMTB requires isolated complete prefills")
            if not self.initial_ids or self.last_decode_ids is not None:
                self._require(
                    not (self.initial_ids & (resident_ids | cached_ids)) and resident_ids == ids,
                    "New AMTB cohort before complete native retirement",
                )
                self.cohort_index += 1
                self.initial_ids = set()
                self.last_decode_ids = None
                self.wide_owners = set()
            self._require(
                len(self.initial_ids) < COHORT_SIZE and not (ids & self.initial_ids),
                "Duplicate or excess AMTB prefill request",
            )
            self._require(resident_ids == self.initial_ids | ids, "Foreign AMTB prefill resident")
            self.initial_ids.update(ids)
        else:
            self._require(len(self.initial_ids) == COHORT_SIZE, "Decode before all eight prefills")
            self._require(
                ids == resident_ids and ids <= self.initial_ids, "AMTB requires the entire resident decode set"
            )
            if self.last_decode_ids is None:
                self._require(
                    rows == COHORT_SIZE and batch.num_tokens == COHORT_SIZE * 16,
                    "First AMTB decode must consume eight 15-node proposals",
                )
            else:
                self._require(ids <= self.last_decode_ids, "AMTB does not allow joining a decode cohort")
            self.last_decode_ids = ids
        budget = select_budget(rows, prefill)
        if budget > NARROW_BUDGET:
            self._require(len(self.wide_owners | ids) <= MAX_WIDE_OWNERS, "Too many AMTB wide-state owners")
            self.wide_owners.update(ids)
        self.generation += 1
        self.active = BudgetDecision(self.generation, id(batch), request_ids, slots, budget)
        self.built = False
        return self.active

    def mark_built(self, rows: int, capacity: int) -> int:
        decision = self.active
        self._require(decision is not None and not self.built, "Build outside a fresh AMTB proposal")
        self._require(
            rows == len(decision.request_ids) and capacity == STORAGE_CAPACITY,
            "AMTB build differs from its frozen rows or storage capacity",
        )
        self.built = True
        return decision.budget

    def complete(self) -> None:
        self._require(self.active is not None, "No active AMTB proposal to complete")
        self.completed, self.active = self.active, None

    def publish(self, batch, residents: Mapping[str, int], *, skipped: bool) -> BudgetDecision:
        decision = self.completed
        self._require(decision is not None and decision.batch_identity == id(batch), "Stale AMTB publication")
        ids = tuple(batch.req_ids[: batch.num_reqs])
        slots = tuple(int(slot) for slot in batch.idx_mapping_np[: batch.num_reqs])
        self._require(
            ids == decision.request_ids
            and slots == decision.slots
            and all(residents.get(req) == slot for req, slot in zip(ids, slots)),
            "AMTB publication request/slot mapping changed",
        )
        self._require(self.built != skipped, "AMTB skipped/build state mismatch")
        self.completed = None
        self.built = False
        budget = 0 if skipped else decision.budget
        key = f"{len(ids)}/{budget}"
        self.histogram[key] = self.histogram.get(key, 0) + 1
        return BudgetDecision(decision.generation, decision.batch_identity, ids, slots, budget)

    def abort(self) -> None:
        # A failed model/build may have changed device state. Do not reuse it.
        self.failed = True
        self.active = self.completed = None
        self.built = False
