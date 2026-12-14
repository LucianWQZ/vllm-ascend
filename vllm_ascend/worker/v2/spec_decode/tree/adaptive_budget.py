# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Host-only budget and publication state for finite and continuous service.

This is the V36 finite-eight state machine expressed at native call sites.
The signal describes this proposal, after the current Target forward. It does
not predict how many requests the scheduler will execute on the next forward.
"""

from collections import deque
from collections.abc import Mapping
from dataclasses import dataclass

PROFILE = "finite8_15_32_v1"
COHORT_SIZE = 8
NARROW_BUDGET = 15
WIDE_BUDGET = 32
MAX_WIDE_OWNERS = 4
STORAGE_CAPACITY = 48
CONTINUOUS_PROFILE = "continuous_v2"
CONTINUOUS_C15_PROFILE = "continuous_c15_7_15_top32_v1"
PACKED_C15_PROFILE = "continuous_c15_start15_pack64_v2"
SMALL_C15_PROFILES = (CONTINUOUS_C15_PROFILE, PACKED_C15_PROFILE)
CONTINUOUS_PROFILES = (CONTINUOUS_PROFILE, *SMALL_C15_PROFILES)
CONTINUOUS_BUDGETS = (15, 24, 32, 48)
CONTINUOUS_UPSHIFT_CONFIRMATIONS = 2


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
        self.storage_capacity = STORAGE_CAPACITY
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
        self.prefill_histogram: dict[str, int] = {}
        self.decode_histogram: dict[str, int] = {}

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
            rows == len(decision.request_ids) and capacity == self.storage_capacity,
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
        phase_histogram = self.prefill_histogram if batch.has_prefill else self.decode_histogram
        phase_histogram[key] = phase_histogram.get(key, 0) + 1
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
    Deployment profiles select legal actions; fixed actions support diagnosis.
    """

    def __init__(
        self,
        fixed_budget: int = NARROW_BUDGET,
        max_requests: int = COHORT_SIZE,
        *,
        capabilities=None,
        lifecycle_profile: str = CONTINUOUS_PROFILE,
        initial_budget: int = NARROW_BUDGET,
    ):
        super().__init__()
        if lifecycle_profile not in CONTINUOUS_PROFILES:
            raise ValueError("Unknown continuous lifecycle profile")
        small = lifecycle_profile in SMALL_C15_PROFILES
        packed = lifecycle_profile == PACKED_C15_PROFILE
        self.initial_budget = initial_budget
        self.storage_capacity = 15 if small else STORAGE_CAPACITY
        if small and (
            capabilities is None
            or capabilities.budgets != (7, 15)
            or capabilities.backend
            != ("dflash2-megatree-top32-c15-start15-pack64-v2" if packed else "dflash2-megatree-top32-c15-7-15-v1")
            or capabilities.child_topk != 32
            or capabilities.candidate_pool != 64
            or capabilities.horizon != 15
            or capabilities.max_requests != 8
        ):
            raise ValueError("Small C15 requires its explicit 7/15 Top32 capability")
        expected_initial = 15 if packed else (min(capabilities.budgets) if small else NARROW_BUDGET)
        if type(initial_budget) is not int or initial_budget != expected_initial:
            raise ValueError("Startup budget must match the explicit lifecycle contract")
        if type(max_requests) is not int or not 1 <= max_requests <= COHORT_SIZE:
            raise ValueError("Continuous max requests must be in 1..8")
        self.max_requests = max_requests
        self.supported_budgets = CONTINUOUS_BUDGETS if capabilities is None else capabilities.budgets
        if (
            self.initial_budget not in self.supported_budgets
            or not set(self.supported_budgets) <= set((7, 15) if small else CONTINUOUS_BUDGETS)
            or capabilities is not None
            and capabilities.storage_capacity != self.storage_capacity
        ):
            raise ValueError("Continuous backend actions/storage differ from its explicit lifecycle")
        if type(fixed_budget) is not int or fixed_budget not in self.supported_budgets:
            raise ValueError("Continuous budgets must use the explicit lifecycle actions")
        self.fixed_budget = fixed_budget
        self._live_slots: dict[str, int] = {}
        self._slot_generations: dict[int, int] = {}
        self._request_generations: dict[str, tuple[int, int]] = {}
        self._publications: dict[str, tuple[int, int, int]] = {}
        self._live_peaks: dict[str, int] = {}
        self._total_blocks: int | None = None
        self.profile = None
        self.hard_budget_limit = self.storage_capacity
        self.target_budget_histogram: dict[str, int] = {}
        self.capacity_fallbacks = 0
        self.draft_capacity_limited = False
        self.upshift_holds = self.confirmed_upshifts = 0
        self.high_load_holds = self.confirmed_downshifts = self.confirmed_default_restores = 0
        self.admission_pressure_proposals = self.ordinary_waiting_proposals = 0
        self._calibrated_budget = self.initial_budget
        self._upshift_signature = None
        self._upshift_matches = 0
        self._online_signature = None
        self._online_observations = 0
        self.last_consumed: tuple[tuple[str, int, int, int, int], ...] = ()
        self.joined_prefills = 0
        self.slot_reuses = 0
        # Bounded host evidence, using already available proposal/consumer data.
        # This is a tail of changes, not a full per-token production trace.
        self.proposal_transitions = deque(maxlen=64)
        self.consumption_transitions = deque(maxlen=64)
        self.proposal_transition_count = self.consumption_transition_count = self.target_steps = 0
        self._last_proposal_shape = self._last_consumption_shape = None

    def on_requests_finished(self, finished_req_ids: set[str]) -> None:
        """Retire host ownership at the native completion callback.

        The runtime removes native slots after this callback. Slot generation
        counters survive so a later owner always receives a fresh generation.
        """
        self._require(not self.failed, "AMTB failed; restart the worker before reuse")
        self._require(self.active is None and self.completed is None, "Retirement during an unfinished proposal")
        changed = any(req in self._live_slots for req in finished_req_ids)
        for req in finished_req_ids:
            self._live_slots.pop(req, None)
            self._request_generations.pop(req, None)
            self._publications.pop(req, None)
            self._live_peaks.pop(req, None)
        if changed:
            self._upshift_signature, self._upshift_matches = None, 0

    def begin(self, batch, residents: Mapping[str, int], pending_ids: set[str], cached_ids: set[str]) -> BudgetDecision:
        self._require(not self.failed, "AMTB failed; restart the worker before reuse")
        self._require(self.active is None and self.completed is None, "Unconsumed AMTB proposal")
        self._require(not pending_ids, "Earlier tree publication is still pending")
        self._require(not getattr(batch, "is_dummy", False), "AMTB does not support graph capture")
        self._require(not batch.has_structured_output_reqs, "AMTB does not support structured decoding")
        rows, prefill = batch.num_reqs, batch.has_prefill
        self._require(type(rows) is int and 1 <= rows <= self.max_requests, "Invalid proposal request count")
        self._require(type(prefill) is bool, "Missing actual host prefill flag")
        waiting_prefills = getattr(batch, "amtb_waiting_prefills", None)
        admission_pressure = getattr(batch, "amtb_admission_pressure", None)
        self._require(
            admission_pressure is None or type(admission_pressure) is bool, "Invalid host admission-pressure snapshot"
        )
        self._require(
            waiting_prefills is None or type(waiting_prefills) is int and waiting_prefills >= 0,
            "Invalid host waiting-prefill snapshot",
        )
        self._require(
            type(batch.num_tokens) is int
            and batch.num_tokens > 0
            and type(batch.num_tokens_after_padding) is int
            and batch.num_tokens_after_padding >= batch.num_tokens
            and type(batch.num_reqs_after_padding) is int
            and rows <= batch.num_reqs_after_padding <= self.max_requests,
            "Invalid current Target execution shape",
        )
        request_ids = tuple(batch.req_ids[:rows])
        slots = tuple(int(slot) for slot in batch.idx_mapping_np[:rows])
        resident_ids = set(residents)
        self._require(
            len(request_ids) == len(slots) == len(set(request_ids)) == len(set(slots)) == rows
            and len(set(residents.values())) == len(residents)
            and all(
                0 <= slot < self.max_requests and residents.get(req) == slot for req, slot in zip(request_ids, slots)
            )
            and len(residents) <= self.max_requests,
            "AMTB proposal request/slot mapping changed",
        )
        # Host request removal is the worker's native slot retirement boundary.
        for req in self._live_slots.keys() - resident_ids:
            self._request_generations.pop(req, None)
            self._publications.pop(req, None)
            self._live_peaks.pop(req, None)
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
            self._live_peaks[req] = self.initial_budget
        else:
            self._require(
                all(self._live_slots.get(req) == slot for req, slot in zip(request_ids, slots)),
                "Decode request has no native completed prefill",
            )
        self.generation += 1
        feasible = self.feasible_budgets(request_ids)
        context = None
        if hasattr(batch, "seq_lens_np") and batch.seq_lens_np is not None:
            context = max(int(value) for value in batch.seq_lens_np[:rows])
        if self.profile is None:
            preferred = self.initial_budget if prefill else self.fixed_budget
            legal = tuple(n for n in feasible if n <= preferred)
            budget = max(legal) if legal else None
        elif getattr(self.profile, "online_policy", None) is not None:
            self._require(
                context is None or 0 <= context <= self.profile.limits.max_model_len,
                "Proposal exceeds the calibrated deployment context limit",
            )
            preferred = self._online_preference(batch, request_ids, prefill, waiting_prefills, admission_pressure)
            legal = tuple(n for n in feasible if n <= preferred and n in self.profile.measured_budgets)
            budget = max(legal) if legal else None
        else:
            if waiting_prefills is None:
                # Unknown queue cannot authorize a measured load rule. Missing
                # rows in this lookup explicitly selects the profile fallback.
                budget, preferred = self.profile._choose_with_preference(None, prefill, context, feasible)
            else:
                budget, preferred = self.profile._choose_with_preference(
                    rows,
                    prefill,
                    context,
                    feasible,
                    waiting_prefills=waiting_prefills,
                    admission_pressure=admission_pressure,
                )
        self._require(budget is not None, "No legal resident budget remains; restart this worker")
        if self.profile is not None and getattr(self.profile, "online_policy", None) is not None:
            policy = self.profile.online_policy
            if hasattr(policy, "small_budget"):
                if budget != self._calibrated_budget:
                    self.confirmed_downshifts += int(budget == policy.small_budget)
                    self.confirmed_default_restores += int(budget == policy.default_budget)
            elif budget > policy.anchor_budget and budget != self._calibrated_budget:
                self.confirmed_upshifts += 1
            self._calibrated_budget = budget
        self.admission_pressure_proposals += int(not prefill and admission_pressure is True)
        self.ordinary_waiting_proposals += int(not prefill and bool(waiting_prefills) and admission_pressure is False)
        self.capacity_fallbacks += int(not prefill and budget < preferred)
        self.draft_capacity_limited = not prefill and budget < preferred
        if self.profile is not None and getattr(self.profile, "online_policy", None) is None:
            budget = self._stabilize_calibrated_budget(
                request_ids, prefill, waiting_prefills, feasible, budget, preferred
            )
        self.active = BudgetDecision(self.generation, id(batch), request_ids, slots, budget)
        self.built = False
        return self.active

    def _stabilize_calibrated_budget(self, request_ids, prefill, waiting, feasible, budget, preferred):
        """Confirm only upward changes; queue and capacity reductions act now.

        A stable decode set needs two consecutive legal observations before
        growth. An intervening prefill, unknown/positive waiting, changed
        request generation or changed preference restarts that confirmation.
        This is a host policy hold, not reclamation of any live peak.
        """
        if prefill or waiting != 0 or budget <= self._calibrated_budget:
            self._upshift_signature, self._upshift_matches = None, 0
            self._calibrated_budget = budget
            return budget
        signature = (
            frozenset((req, *self._request_generations[req]) for req in request_ids),
            preferred,
            budget,
        )
        self._upshift_matches = self._upshift_matches + 1 if signature == self._upshift_signature else 1
        self._upshift_signature = signature
        if self._upshift_matches >= CONTINUOUS_UPSHIFT_CONFIRMATIONS:
            self.confirmed_upshifts += 1
            self._calibrated_budget = budget
            self._upshift_signature, self._upshift_matches = None, 0
            return budget
        # A remembered lower action must still pass today's capacity, measured
        # action and customer-limit guards. Never hold an infeasible old N.
        legal_hold = tuple(
            n
            for n in feasible
            if n <= min(budget, self._calibrated_budget, self.hard_budget_limit) and n in self.profile.measured_budgets
        )
        self._require(bool(legal_hold), "No legal calibrated holding budget remains; restart this worker")
        self.upshift_holds += 1
        self._calibrated_budget = max(legal_hold)
        return self._calibrated_budget

    def publish(self, batch, residents: Mapping[str, int], *, skipped: bool) -> BudgetDecision:
        decision = super().publish(batch, residents, skipped=skipped)
        for req, slot in zip(decision.request_ids, decision.slots):
            self._require(self._request_generations.get(req, (None,))[0] == slot, "Stale request generation")
            self._publications[req] = (decision.budget, slot, decision.generation)
            self._live_peaks[req] = max(self._live_peaks[req], decision.budget)
        requests = tuple(
            (req, slot, self._request_generations[req][1]) for req, slot in zip(decision.request_ids, decision.slots)
        )
        shape = decision.budget, bool(batch.has_prefill), requests, getattr(batch, "amtb_waiting_prefills", None)
        if shape != self._last_proposal_shape:
            self._last_proposal_shape = shape
            self.proposal_transition_count += 1
            self.proposal_transitions.append((decision.generation, len(decision.request_ids), *shape))
        return decision

    def publication_matches(self, req: str, budget: int, slot: int, generation: int) -> bool:
        """Validate a request-local publication, not the latest batch counter."""
        return self._publications.get(req) == (budget, slot, generation) and self._live_slots.get(req) == slot

    def configure_capacity(self, total_blocks: int) -> None:
        """Bind immutable pool geometry once, before real requests are admitted."""
        self._require(
            type(total_blocks) is int
            and total_blocks >= 10 * (self.initial_budget + 1) + 17
            and self._total_blocks is None
            and not self._live_slots,
            "Continuous capacity must be configured once before service",
        )
        self._total_blocks = total_blocks

    def feasible_budgets(self, request_ids: tuple[str, ...]) -> tuple[int, ...]:
        if self._total_blocks is None:
            # CPU call-chain checks and conservative initial operation cannot
            # authorize any growth without the actual initialized pool size.
            return (self.initial_budget,)
        selected = set(request_ids)
        return tuple(
            n
            for n in self.supported_budgets
            if n <= self.hard_budget_limit
            and sum(10 * (max(peak, n if req in selected else 0) + 1) + 16 for req, peak in self._live_peaks.items())
            <= self._total_blocks - 1
        )

    def observe_consumed(self, batch) -> None:
        """Bind actual host Target row lengths to earlier request publications."""
        if getattr(batch, "is_dummy", False):
            return
        rows = batch.num_reqs
        counts = batch.num_draft_tokens_per_req
        consumed = []
        for index, req in enumerate(batch.req_ids[:rows]):
            count = 0 if counts is None else int(counts[index])
            publication = self._publications.get(req)
            if count:
                self._require(
                    publication is not None and 0 <= count <= publication[0], "Target consumes an unknown tree"
                )
                _, slot, generation = publication
                self._require(int(batch.idx_mapping_np[index]) == slot, "Target consumes a stale request slot")
                consumed.append((req, slot, self._request_generations[req][1], generation, count))
            key = f"{rows}/{count}"
            self.target_budget_histogram[key] = self.target_budget_histogram.get(key, 0) + 1
        self.last_consumed = tuple(consumed)
        self.target_steps += 1
        # Identity changes matter even when a reused slot has the same width.
        # Exclude publication generation so unchanged decode rounds stay cheap.
        shape = tuple((req, slot, local_generation, count) for req, slot, local_generation, _, count in consumed)
        if shape != self._last_consumption_shape:
            self._last_consumption_shape = shape
            self.consumption_transition_count += 1
            self.consumption_transitions.append((self.target_steps, rows, self.last_consumed))

    def _online_preference(self, batch, request_ids, prefill, waiting, pressure):
        """Use only host observations known before freezing this proposal.

        Native begin has already verified prior publication consumption and
        assigned current request/slot generations. No tensor, clock, future
        Target row count, accepted path or arrival plan enters this rule.
        """
        policy = self.profile.online_policy
        if hasattr(policy, "small_budget"):
            # Ordinary waiting alone does not imply admission/pool pressure.
            # Only current proposal identities are observed; next Target R
            # and current unfinished acceptance are unavailable here.
            high = (
                not prefill
                and len(request_ids) >= policy.minimum_requests
                and pressure is False
                and getattr(batch, "seq_lens_host_exact", None) is True
            )
            signature = tuple((req, *self._request_generations[req]) for req in request_ids) if high else None
            self._online_observations = (
                self._online_observations + 1 if high and signature == self._online_signature else int(high)
            )
            self._online_signature = signature
            if prefill:
                return self.initial_budget
            if high and self._online_observations >= policy.minimum_observations:
                return policy.small_budget
            self.high_load_holds += int(high)
            return policy.default_budget
        safe = (
            not prefill
            and len(request_ids) == 1
            and waiting == 0
            and pressure is False
            and getattr(batch, "seq_lens_host_exact", None) is True
        )
        signature = tuple((req, *self._request_generations[req]) for req in request_ids) if safe else None
        self._online_observations = (
            self._online_observations + 1 if safe and signature == self._online_signature else int(safe)
        )
        self._online_signature = signature
        if prefill:
            return self.profile.fallback_budget
        if safe and self._online_observations >= policy.minimum_observations:
            return policy.upshift_budget
        if safe and policy.upshift_budget > policy.anchor_budget:
            self.upshift_holds += 1
        return policy.anchor_budget
