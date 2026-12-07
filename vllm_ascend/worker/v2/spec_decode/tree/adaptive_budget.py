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
CONTINUOUS_PROFILE = "continuous_v2"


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


class ContinuousTreeBudget(AdaptiveTreeBudget):
    """Freeze proposals while allowing isolated prefills among live decodes.

    A request keeps its published tree length until its next actual proposal;
    another request's prefill cannot change that length. Request slots may be
    reused only after native worker removal, with a fresh local generation.
    The first implementation uses a fixed qualified budget. Load-dependent
    selection is added separately from lifecycle qualification.
    """

    def __init__(self, fixed_budget: int = NARROW_BUDGET):
        super().__init__()
        if type(fixed_budget) is not int or fixed_budget != NARROW_BUDGET:
            raise ValueError("Continuous lifecycle qualification currently requires fixed 15")
        self.fixed_budget = fixed_budget
        self._live_slots: dict[str, int] = {}
        self._slot_generations: dict[int, int] = {}
        self._request_generations: dict[str, tuple[int, int]] = {}
        self._publications: dict[str, tuple[int, int, int]] = {}
        self.joined_prefills = 0
        self.slot_reuses = 0

    def begin(self, batch, residents: Mapping[str, int], pending_ids: set[str], cached_ids: set[str]) -> BudgetDecision:
        self._require(not self.failed, "AMTB failed; restart the worker before reuse")
        self._require(self.active is None and self.completed is None, "Unconsumed AMTB proposal")
        self._require(not pending_ids, "Earlier tree publication is still pending")
        self._require(not getattr(batch, "is_dummy", False), "AMTB does not support graph capture")
        self._require(not batch.has_structured_output_reqs, "AMTB does not support structured decoding")
        rows, prefill = batch.num_reqs, batch.has_prefill
        self._require(type(rows) is int and 1 <= rows <= COHORT_SIZE, "Invalid proposal request count")
        self._require(type(prefill) is bool, "Missing actual host prefill flag")
        self._require(
            type(batch.num_tokens) is int and batch.num_tokens > 0
            and type(batch.num_tokens_after_padding) is int
            and batch.num_tokens_after_padding >= batch.num_tokens
            and type(batch.num_reqs_after_padding) is int
            and rows <= batch.num_reqs_after_padding <= COHORT_SIZE,
            "Invalid current Target execution shape",
        )
        request_ids = tuple(batch.req_ids[:rows])
        slots = tuple(int(slot) for slot in batch.idx_mapping_np[:rows])
        resident_ids = set(residents)
        self._require(
            len(request_ids) == len(slots) == len(set(request_ids)) == len(set(slots)) == rows
            and len(set(residents.values())) == len(residents)
            and all(slot >= 0 and residents.get(req) == slot for req, slot in zip(request_ids, slots)),
            "AMTB proposal request/slot mapping changed",
        )
        # Host request removal is the worker's native slot retirement boundary.
        for req in self._live_slots.keys() - resident_ids:
            self._request_generations.pop(req, None)
            self._publications.pop(req, None)
        self._live_slots = {req: slot for req, slot in self._live_slots.items() if req in resident_ids}
        self._require(
            all(residents[req] == slot for req, slot in self._live_slots.items()),
            "A live request changed its native slot",
        )
        self._require(cached_ids <= resident_ids, "Retired request retains a tree publication")
        if prefill:
            self._require(rows == 1, "AMTB requires isolated complete prefills")
            req, slot = request_ids[0], slots[0]
            self._require(req not in self._live_slots, "Duplicate continuous prefill")
            previous = self._slot_generations.get(slot, 0)
            self._slot_generations[slot] = previous + 1
            self._request_generations[req] = (slot, previous + 1)
            self.joined_prefills += int(bool(self._live_slots))
            self.slot_reuses += int(previous > 0)
            self._live_slots[req] = slot
        else:
            self._require(
                all(self._live_slots.get(req) == slot for req, slot in zip(request_ids, slots)),
                "Decode request has no native completed prefill",
            )
        self.generation += 1
        self.active = BudgetDecision(self.generation, id(batch), request_ids, slots, self.fixed_budget)
        self.built = False
        return self.active

    def publish(self, batch, residents: Mapping[str, int], *, skipped: bool) -> BudgetDecision:
        decision = super().publish(batch, residents, skipped=skipped)
        for req, slot in zip(decision.request_ids, decision.slots):
            self._require(self._request_generations.get(req, (None,))[0] == slot, "Stale request generation")
            self._publications[req] = (decision.budget, slot, decision.generation)
        return decision

    def publication_matches(self, req: str, budget: int, slot: int, generation: int) -> bool:
        """Validate a request-local publication, not the latest batch counter."""
        return self._publications.get(req) == (budget, slot, generation) and self._live_slots.get(req) == slot
