# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Instance-local state reservations for an explicitly declared finite batch.

Nothing is installed on import or construction. A synchronous scheduler must
route all allocations for its declared eight requests through ``allocate_slots``
and call ``on_request_finished`` *after* native freeing. The lock serializes this
helper; it cannot protect native calls that bypass it. Physical C48 state layout
and all native allocation, admission and retirement formulae remain unchanged.
The scheduler may explicitly bind ``kv.allocate_slots = helper.allocate_slots``;
only that exact instance dispatch is accepted, and the saved native method is
still called once. Construction itself never changes the KV manager.
``close`` only removes this dispatch after proven native retirement; it does
not change worker/policy configuration. Runtime ON-to-OFF switching is not
supported: construct a fresh native OFF48 engine.
"""

from __future__ import annotations

import importlib
import inspect
import sys
import threading
from dataclasses import dataclass
from typing import Any

PHYSICAL_CAPACITY = 48
NARROW_BUDGET = 15
WIDE_BUDGET = 32
CONTEXT_BOUND = 2048
COHORT_SIZE = 8
MAX_WIDE_OWNERS = 4
MINIMUM_BLOCKS = 2025
GDN_GROUPS = 10
TARGET_GROUPS = 4
DRAFT_GROUPS = 1
ATTENTION_BLOCK_SIZE = 896
PAGES_PER_WIDE_OWNER = 506  # 10 * 49 + 4 * 3 + 1 * 4; conservative C48 bound.
_MANAGER_METHODS = (
    "get_num_blocks_to_allocate",
    "allocate_new_blocks",
    "pop_blocks_for_free",
    "free",
    "remove_skipped_blocks",
    "get_num_skipped_tokens",
)


class ReservationError(RuntimeError):
    """The finite-batch reservation contract no longer holds; abort the job."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ReservationError(message)


@dataclass(frozen=True)
class _NativeTypes:
    kv: type
    coordinator: type
    pool: type
    block: type
    mamba: type
    full: type
    sliding: type
    mamba_spec: type
    full_spec: type
    sliding_spec: type
    request: type
    tokens: type


def _native_types() -> _NativeTypes:
    """Resolve already installed native owners, without installing a patch."""
    core = importlib.import_module("vllm.v1.core.single_type_kv_cache_manager")
    ascend = sys.modules.get("vllm_ascend.patch.platform.patch_mamba_manager")
    _require(
        ascend is not None and core.MambaManager is ascend.AscendMambaManager,
        "The native AscendMambaManager must already be installed",
    )
    specs = importlib.import_module("vllm.v1.kv_cache_interface")
    return _NativeTypes(
        importlib.import_module("vllm.v1.core.kv_cache_manager").KVCacheManager,
        importlib.import_module("vllm.v1.core.kv_cache_coordinator").KVCacheCoordinatorNoPrefixCache,
        importlib.import_module("vllm.v1.core.block_pool").BlockPool,
        importlib.import_module("vllm.v1.core.kv_cache_utils").KVCacheBlock,
        core.MambaManager,
        core.FullAttentionManager,
        core.SlidingWindowManager,
        specs.MambaSpec,
        specs.FullAttentionSpec,
        specs.SlidingWindowSpec,
        importlib.import_module("vllm.v1.request").Request,
        importlib.import_module("vllm.v1.token_buffer").TokenBuffer,
    )


def _bound(obj: Any, name: str, function: Any) -> bool:
    value = getattr(obj, name, None)
    return getattr(value, "__self__", None) is obj and getattr(value, "__func__", None) is function


class AdaptiveTreeReservation:
    """Retain each request's successful peak while reclaiming narrow reserves.

    ``begin_cohort`` receives actual host request IDs, never user sampling flags
    or inferred CSV metadata. Supported geometry is ten GDN, four full-attention
    and one draft-SWA group in one uncached pool at context 2048. Unknown modes
    fail before reservation mutation. An allocation failure is sticky: there is
    no rollback, retry or live fallback after the native call has started.
    """

    def __init__(
        self,
        kv_cache_manager: Any,
        *,
        continuous: bool = False,
        initial_budget: int = NARROW_BUDGET,
        physical_capacity: int = PHYSICAL_CAPACITY,
        lifecycle_profile: str | None = None,
    ) -> None:
        small = lifecycle_profile in ("continuous_c15_7_15_top32_v1", "continuous_c15_start15_pack64_v2")
        _require(
            lifecycle_profile
            in (None, "continuous_v2", "continuous_c15_7_15_top32_v1", "continuous_c15_start15_pack64_v2"),
            "Unsupported reservation lifecycle profile",
        )
        _require(
            type(continuous) is bool
            and type(initial_budget) is int
            and initial_budget == (7 if lifecycle_profile == "continuous_c15_7_15_top32_v1" else NARROW_BUDGET),
            "Unsupported continuous startup budget",
        )
        _require(
            type(physical_capacity) is int
            and (continuous and physical_capacity == 15 if small else physical_capacity in (48,)),
            "Unsupported physical reservation capacity",
        )
        self._legal_budgets = (
            (0, 7, 15) if small else (0, 15, 24, 32, 48) if continuous else (0, NARROW_BUDGET, WIDE_BUDGET)
        )
        self._physical_capacity = physical_capacity
        self._continuous = continuous
        self._initial_budget = initial_budget
        self._allocation_denials = 0
        self._last_denied_prefill_id = None
        self._admission_pressure = False
        self._admission_pressure_activations = self._admission_pressure_clears = 0
        self._continuous_admissions = 0
        self._continuous_finishes = 0
        self._published: dict[str, int] = {}
        self._types = _native_types()
        t = self._types
        kv = kv_cache_manager
        if continuous:
            _require(
                type(getattr(kv, "watermark_blocks", 0)) is int and getattr(kv, "watermark_blocks", 0) == 0,
                "Continuous full-context reservations require zero native watermark",
            )
        _require(
            type(kv) is t.kv and type(kv.coordinator) is t.coordinator,
            "Native no-prefix KV manager/coordinator required",
        )
        _require(
            kv.enable_caching is False and kv.use_eagle is False and kv.max_model_len == CONTEXT_BOUND,
            "Uncached, non-EAGLE context 2048 required",
        )
        self._kv, self._coordinator, self._pool = kv, kv.coordinator, kv.block_pool
        self._managers = self._coordinator.single_type_managers
        _require(
            type(self._pool) is t.pool
            and self._coordinator.block_pool is self._pool
            and self._pool.enable_caching is False,
            "One native uncached pool required",
        )
        _require(
            type(self._managers) is tuple
            and len(self._managers) == GDN_GROUPS + TARGET_GROUPS + DRAFT_GROUPS
            and len({id(m) for m in self._managers}) == len(self._managers),
            "Fifteen distinct native managers required",
        )
        self._gdn = []
        self._bounds = []
        counts = [0, 0, 0]
        for index, manager in enumerate(self._managers):
            spec = manager.kv_cache_spec
            _require(
                manager.kv_cache_group_id == index
                and manager.block_pool is self._pool
                and manager.enable_caching is False
                and isinstance(manager.req_to_blocks, dict),
                "Manager group, pool, cache or host table mismatch",
            )
            if type(manager) is t.mamba:
                _require(
                    type(spec) is t.mamba_spec
                    and manager.block_size == CONTEXT_BOUND
                    and manager.mamba_cache_mode == "none"
                    and spec.mamba_cache_mode == "none"
                    and manager.num_speculative_blocks == self._physical_capacity
                    and spec.num_speculative_blocks == self._physical_capacity
                    and spec.num_prefill_checkpoint_blocks == 0
                    and spec.is_draft is False
                    and getattr(spec.mamba_type, "name", None) == "GDN_ATTN",
                    "Unsupported native GDN geometry",
                )
                self._gdn.append(manager)
                self._bounds.append(self._physical_capacity + 1)
                counts[0] += 1
            elif type(manager) is t.full:
                _require(
                    type(spec) is t.full_spec
                    and manager.block_size == ATTENTION_BLOCK_SIZE
                    and spec.is_draft is False
                    and spec.sliding_window is None
                    and spec.attention_chunk_size is None
                    and spec.non_causal is False,
                    "Unsupported native target-attention geometry",
                )
                self._bounds.append(3)
                counts[1] += 1
            elif type(manager) is t.sliding:
                _require(
                    type(spec) is t.sliding_spec
                    and manager.block_size == ATTENTION_BLOCK_SIZE
                    and spec.is_draft is True
                    and spec.sliding_window == CONTEXT_BOUND
                    and spec.extra_retained_tokens == 0,
                    "Unsupported native draft-SWA geometry",
                )
                self._bounds.append(4)
                counts[2] += 1
            else:
                raise ReservationError("Unknown native manager class")
        _require(counts == [GDN_GROUPS, TARGET_GROUPS, DRAFT_GROUPS], "Unexpected cache group composition")
        self._gdn = tuple(self._gdn)
        self._signatures = tuple((type(m), m.kv_cache_spec, m.block_size) for m in self._managers)
        self._hooks = []
        for obj, names in (
            (kv, ("allocate_slots", "free", "remove_skipped_blocks")),
            (self._coordinator, ("free", "pop_blocks_for_free", "remove_skipped_blocks")),
            (self._pool, ("get_num_free_blocks", "get_new_blocks", "free_blocks")),
            *((m, _MANAGER_METHODS) for m in self._managers),
        ):
            for name in names:
                function = getattr(type(obj), name)
                _require(name not in vars(obj) and _bound(obj, name, function), "Instance native hook override")
                self._hooks.append((obj, type(obj), name, function))
        self._blocks = self._pool.blocks
        self._total_blocks = self._pool.num_gpu_blocks
        self._native_allocate = kv.allocate_slots
        self._native_signature = inspect.signature(self._native_allocate)
        self._lock = threading.RLock()
        self._thread = threading.get_ident()
        self._active = False
        self._closed = False
        self._failed: str | None = None
        self._cohort: str | None = None
        self._expected: frozenset[str] = frozenset()
        self._admitted: set[str] = set()
        self._finished: set[str] = set()
        self._wide: frozenset[str] | None = None
        self._peak: dict[str, int] = {}
        self._historical_successful_peaks: dict[str, int] = {}
        self._retired_peaks: dict[str, int] = {}
        self._ever_wide: set[str] = set()
        self._pending: dict[str, int] = {}
        self._last_stock: dict[str, int] | None = None
        self._last_completed: dict[str, Any] | None = None
        self._completed_cohorts = 0
        self._ledger(idle=True)

    @property
    def active_cohort(self) -> str | None:
        """The declared cohort, or None after all native state has retired."""
        with self._lock:
            return self._cohort

    @property
    def last_cohort_receipt(self) -> dict[str, Any] | None:
        """Compact native retirement facts; the scheduler may log this once."""
        with self._lock:
            if self._last_completed is None:
                return None
            return {**self._last_completed, "peak_hist": dict(self._last_completed["peak_hist"])}

    def mark_failed(self, reason: str) -> None:
        """Make a scheduler failure sticky without mutating native state."""
        with self._lock:
            if self._failed is None:
                self._failed = str(reason)

    def _identities(self) -> None:
        _require(
            threading.get_ident() == self._thread and not self._active and not self._closed,
            "Only the owning synchronous scheduler may call this helper",
        )
        _require(
            self._kv.coordinator is self._coordinator
            and self._kv.block_pool is self._pool
            and self._coordinator.block_pool is self._pool
            and self._coordinator.single_type_managers is self._managers
            and self._pool.blocks is self._blocks
            and self._pool.num_gpu_blocks == self._total_blocks
            and self._kv.enable_caching is False
            and self._kv.use_eagle is False
            and self._kv.max_model_len == CONTEXT_BOUND
            and self._pool.enable_caching is False,
            "Native manager/pool/config identity changed",
        )
        _require(
            not self._continuous
            or (
                type(getattr(self._kv, "watermark_blocks", 0)) is int and getattr(self._kv, "watermark_blocks", 0) == 0
            ),
            "Continuous native watermark changed",
        )
        for obj, cls, name, function in self._hooks:
            value = getattr(obj, name, None)
            own_dispatch = (
                obj is self._kv
                and name == "allocate_slots"
                and getattr(value, "__self__", None) is self
                and getattr(value, "__func__", None) is AdaptiveTreeReservation.allocate_slots
            )
            _require(
                type(obj) is cls
                and getattr(cls, name) is function
                and (own_dispatch or (name not in vars(obj) and _bound(obj, name, function))),
                "Native lifecycle hook changed",
            )
        for manager, (cls, spec, block_size) in zip(self._managers, self._signatures):
            _require(
                type(manager) is cls
                and manager.kv_cache_spec is spec
                and manager.block_size == block_size
                and manager.block_pool is self._pool
                and manager.enable_caching is False,
                "Actual manager geometry changed",
            )
        _require(
            all(m.num_speculative_blocks == self._physical_capacity for m in self._gdn),
            "Nested/global speculative reservation mutation",
        )

    def _owners(self) -> set[str]:
        owners = set(self._gdn[0].req_to_blocks)
        _require(
            all(set(m.req_to_blocks) == owners for m in self._managers), "All fifteen actual owner sets must agree"
        )
        return owners

    def _ledger(self, *, idle: bool = False) -> set[str]:
        self._identities()
        owners, seen, held = self._owners(), set(), 0
        for manager, limit in zip(self._managers, self._bounds):
            for blocks in manager.req_to_blocks.values():
                _require(type(blocks) is list and 0 < len(blocks) <= limit, "Owned native table outside typed bound")
                held += len(blocks)
                for block in blocks:
                    block_id = getattr(block, "block_id", None)
                    _require(
                        type(block) is self._types.block
                        and type(block_id) is int
                        and 0 <= block_id < self._total_blocks
                        and self._blocks[block_id] is block
                        and block.pool is not None
                        and block.pool() is self._pool
                        and block.is_null is False
                        and type(block.ref_cnt) is int
                        and block.ref_cnt == 1
                        and block_id not in seen,
                        "Owned block is NULL, shared, aliased, foreign or noncanonical",
                    )
                    seen.add(block_id)
        free = self._pool.get_num_free_blocks()
        _require(
            type(self._total_blocks) is int
            and self._total_blocks
            >= (1 + self._request_bound(self._initial_budget) if self._continuous else MINIMUM_BLOCKS)
            and type(free) is int
            and free >= 0,
            (
                "Actual typed pool below the startup reservation or invalid free stock"
                if self._continuous
                else "Actual typed pool below 2025 or invalid free stock"
            ),
        )
        _require(self._total_blocks == 1 + free + held, "Pool stock does not close: pop/deferred/unowned blocks")
        if idle:
            _require(
                not owners and held == 0 and free == self._total_blocks - 1,
                "Cohort boundary requires all fifteen groups idle and all blocks returned",
            )
        self._last_stock = {"B": self._total_blocks, "F": free, "P": held}
        return owners

    def begin_cohort(self, cohort_id: str, request_ids: Any) -> None:
        """Declare exactly eight actual requests at a fully retired boundary."""
        with self._lock:
            _require(self._failed is None and self._cohort is None, "Previous cohort failed or is still active")
            _require(not isinstance(request_ids, (str, bytes)), "Eight request IDs must be an explicit collection")
            ids = tuple(request_ids)
            _require(
                type(cohort_id) is str
                and bool(cohort_id)
                and len(ids) == COHORT_SIZE
                and all(type(x) is str and bool(x) for x in ids)
                and len(set(ids)) == COHORT_SIZE,
                "An explicit cohort ID and eight unique request IDs are required",
            )
            self._ledger(idle=True)
            self._cohort, self._expected = cohort_id, frozenset(ids)
            self._admitted, self._finished, self._wide = set(), set(), None
            self._peak, self._pending = {}, {}
            self._retired_peaks, self._ever_wide = {}, set()

    def _published_budget(self, request: Any, num_new_tokens: int) -> int:
        _require(type(request) is self._types.request, "Native Request required")
        _require(type(num_new_tokens) is int and num_new_tokens > 0, "Positive native token count required")
        prompt, maximum = request.prompt_token_ids, request.sampling_params.max_tokens
        _require(
            type(prompt) is self._types.tokens
            and type(maximum) is int
            and maximum > 0
            and len(prompt) == request.num_prompt_tokens
            and len(prompt) + maximum + self._physical_capacity + 1 <= CONTEXT_BOUND,
            "Actual request context exceeds 2048 or has unknown host tokens",
        )
        _require(
            getattr(request, "kv_transfer_params", None) is None
            and getattr(request, "ec_transfer_params", None) is None
            and not getattr(request, "resumable", False),
            "KV transfer/streaming outside finite-batch scope",
        )
        ids = request.spec_token_ids
        _require(ids is None or type(ids) is list, "Native published proposal list required")
        count = len(ids or ())
        _require(0 <= count <= self._physical_capacity, "Published tree exceeds physical capacity")
        if not count and request.num_computed_tokens >= request.num_prompt_tokens and num_new_tokens > 1:
            count = self._physical_capacity  # Unknown padding is never a root-only proposal.
        _require(
            count in self._legal_budgets,
            "Only real published 0/15/24/32/48 budgets are supported"
            if self._continuous
            else "Only real published 0/15/32 budgets are supported",
        )
        return count

    @staticmethod
    def _request_bound(peak: int) -> int:
        # Reserve a request's full supported context, not only today's rows.
        # State pages retain the successful non-root peak plus its root.
        return GDN_GROUPS * (peak + 1) + TARGET_GROUPS * 3 + DRAFT_GROUPS * 4

    def observe_publications(self, requests: Any) -> None:
        """Reserve already published pending growth before admitting a prefill.

        This runs at the owning scheduler boundary. Published proposal lengths
        are host metadata from an earlier completed draft, never future Target
        acceptance. Allocated peaks and pending lengths remain distinct.
        """
        with self._lock:
            _require(self._continuous and self._failed is None, "Healthy continuous scheduler required")
            self._identities()
            published = {}
            for request in requests:
                _require(type(request) is self._types.request, "Native Request required")
                ids = request.spec_token_ids
                _require(ids is None or type(ids) is list, "Native published proposal list required")
                count = len(ids or ())
                _require(
                    count in self._legal_budgets and count <= self._physical_capacity,
                    "Unsupported pending continuous tree length",
                )
                if request.request_id in self._peak:
                    published[request.request_id] = count
            _require(set(published) == set(self._peak), "Live reservation is absent from scheduler running requests")
            commitment = sum(self._request_bound(max(n, published[req])) for req, n in self._peak.items())
            _require(commitment <= self._total_blocks - 1, "Published trees exceed the real pool commitment")
            self._published = published

    def _continuous_before(self, request: Any, count: int) -> bool:
        self._identities()
        request_id, owners = request.request_id, self._owners()
        _require(owners == set(self._peak), "Native owners differ from the continuous live peak ledger")
        if request_id not in owners:
            _require(
                count == 0 and request.num_computed_tokens < request.num_prompt_tokens,
                "A new continuous request must enter through its native complete prefill",
            )
        effective = max(self._peak.get(request_id, self._initial_budget), self._published.get(request_id, 0), count)
        commitment = sum(
            self._request_bound(max(n, self._published.get(req, 0)))
            for req, n in self._peak.items()
            if req != request_id
        )
        commitment += self._request_bound(effective)
        if commitment > self._total_blocks - 1:
            # No native call, owner insertion, peak growth or block mutation.
            self._allocation_denials += 1
            if request_id not in owners:
                self._last_denied_prefill_id = request_id
            return False
        return True

    def _before(self, request: Any, count: int) -> None:
        _require(self._cohort is not None and self._failed is None, "No healthy explicit finite cohort")
        self._identities()
        request_id, owners = request.request_id, self._owners()
        _require(
            request_id in self._expected
            and request_id not in self._finished
            and owners <= self._admitted
            and not owners & self._finished,
            "Foreign, retired or reentered request",
        )
        if count == 0:
            _require(
                self._wide is None
                and request_id not in self._admitted
                and owners == self._admitted
                and request.num_computed_tokens < request.num_prompt_tokens,
                "Prefill join/reentry/early retirement outside finite eight",
            )
            self._admitted.add(request_id)
        else:
            _require(request_id in owners, "Decode must consume an actual admitted owner")
        if count > NARROW_BUDGET and self._wide is None:
            _require(
                all(len(blocks) <= NARROW_BUDGET + 1 for m in self._gdn for blocks in m.req_to_blocks.values())
                and all(peak <= NARROW_BUDGET for peak in self._peak.values()),
                "First growth must start from narrow reservations",
            )
            owners = self._ledger()
            _require(
                self._admitted == self._expected and request_id in owners and 1 <= len(owners) <= MAX_WIDE_OWNERS,
                "First growth requires eight admitted and at most four live owners",
            )
            _require(
                self._last_stock is not None and self._last_stock["B"] >= 1 + PAGES_PER_WIDE_OWNER * len(owners),
                "Insufficient future stock for all first-wide owners",
            )
            self._wide = frozenset(owners)
        elif self._wide is not None:
            _require(request_id in owners and owners <= self._wide, "Wide owner set gained/reentered requests")

    def allocate_slots(self, request: Any, num_new_tokens: int, *args: Any, **kwargs: Any) -> Any:
        """Run the one native allocation with a temporary request-local reserve."""
        with self._lock:
            _require(self._failed is None, "Reservation previously failed; abort the job")
            try:
                count = self._published_budget(request, num_new_tokens)
                bound = self._native_signature.bind(request, num_new_tokens, *args, **kwargs)
                bound.apply_defaults()
                for name in ("num_new_computed_tokens", "num_external_computed_tokens", "num_encoder_tokens"):
                    _require(
                        bound.arguments.get(name, 0) == 0, "Computed/remote/encoder blocks outside finite-batch scope"
                    )
                computed_blocks = bound.arguments.get("new_computed_blocks")
                _require(
                    (computed_blocks is None or computed_blocks is self._kv.empty_kv_cache_blocks)
                    and bound.arguments.get("delay_cache_blocks", False) is False
                    and not bound.arguments.get("skip_zeroing_group_ids", ()),
                    "Prefix hits, delayed caching and external writes are unsupported",
                )
                if self._continuous:
                    if not self._continuous_before(request, count):
                        return None
                else:
                    self._before(request, count)
                request_id = request.request_id
                _require(not self._pending, "Nested native allocation")
                self._pending[request_id] = count
                effective = max(self._peak.get(request_id, self._initial_budget if self._continuous else 0), count)
                self._active = True
                try:
                    for manager in self._gdn:
                        manager.num_speculative_blocks = effective
                    result = self._native_allocate(request, num_new_tokens, *args, **kwargs)
                finally:
                    for manager in self._gdn:
                        manager.num_speculative_blocks = self._physical_capacity
                    self._active = False
                    self._pending.clear()
                _require(result is not None, "Native allocation refused; abort cohort without rollback")
                if self._continuous and request_id not in self._peak:
                    self._admitted.add(request_id)
                    self._continuous_admissions += 1
                _require(
                    self._owners() == self._admitted - self._finished
                    and all(len(m.req_to_blocks[request_id]) >= effective + 1 for m in self._gdn),
                    "Native allocation did not retain the required state pages",
                )
                self._peak[request_id] = effective
                if self._continuous:
                    self._historical_successful_peaks[request_id] = max(
                        effective, self._historical_successful_peaks.get(request_id, 0)
                    )
                if effective > NARROW_BUDGET and not self._continuous:
                    self._ever_wide.add(request_id)
                return result
            except BaseException as exc:
                self._failed = type(exc).__name__ + ": " + str(exc)
                raise

    def on_request_finished(self, request_id: str) -> bool | None:
        """Observe native freeing; never treat pop or a finished ID as free stock."""
        with self._lock:
            if self._continuous:
                owners = self._ledger()
                _require(request_id not in owners, "Finished request still owns native state")
                self._peak.pop(request_id, None)
                self._historical_successful_peaks.pop(request_id, None)
                self._published.pop(request_id, None)
                self._admitted.discard(request_id)
                self._continuous_finishes += 1
                return not self._peak
            _require(
                self._cohort is not None and request_id in self._expected and request_id not in self._finished,
                "Unknown/duplicate finished request",
            )
            owners = self._ledger()
            _require(request_id not in owners, "Finished request still owns native state")
            self._finished.add(request_id)
            if request_id in self._peak:
                self._retired_peaks[request_id] = self._peak[request_id]
            self._peak.pop(request_id, None)
            if self._finished == self._expected:
                self.end_cohort()

    def end_cohort(self) -> None:
        """Close only after actual full return, including an aborted finite batch."""
        with self._lock:
            _require(self._cohort is not None and not self._pending, "No cohort or allocation still pending")
            _require(self._admitted | self._finished == self._expected, "Unaccounted requests remain in cohort")
            self._ledger(idle=True)
            peaks = {**self._retired_peaks, **self._peak}
            self._last_completed = {
                "cohort_id": self._cohort,
                **self._last_stock,
                "owners_closed": True,
                "minimum_blocks": MINIMUM_BLOCKS,
                "peak_hist": {str(n): sum(value == n for value in peaks.values()) for n in sorted(set(peaks.values()))},
                "ever_wide_count": len(self._ever_wide),
                "failed": self._failed,
            }
            self._cohort, self._expected = None, frozenset()
            self._admitted, self._finished, self._wide = set(), set(), None
            self._peak = {}
            self._retired_peaks, self._ever_wide = {}, set()
            self._completed_cohorts += 1

    def receipt(self) -> dict[str, Any]:
        """Host state only; no device reads, snapshots or source hashing."""
        with self._lock:
            return {
                "continuous": self._continuous,
                "physical_capacity": self._physical_capacity,
                "initial_budget": self._initial_budget,
                "legal_budgets": self._legal_budgets,
                "continuous_admissions": self._continuous_admissions,
                "continuous_finishes": self._continuous_finishes,
                "allocation_denials": self._allocation_denials,
                "admission_pressure": self._admission_pressure,
                "last_denied_prefill_id": self._last_denied_prefill_id,
                "admission_pressure_activations": self._admission_pressure_activations,
                "admission_pressure_clears": self._admission_pressure_clears,
                "committed_bound": sum(
                    self._request_bound(max(n, self._published.get(req, 0))) for req, n in self._peak.items()
                )
                if self._continuous
                else None,
                "published": dict(self._published),
                "cohort": self._cohort,
                "admitted": sorted(self._admitted),
                "finished": sorted(self._finished),
                "wide_owners": sorted(self._wide) if self._wide else [],
                "peak": dict(self._peak),
                "current_retained": dict(self._peak) if self._continuous else None,
                "historical_successful_peak": dict(self._historical_successful_peaks) if self._continuous else None,
                "pending": dict(self._pending),
                "failed": self._failed,
                "completed_cohorts": self._completed_cohorts,
                "closed": self._closed,
                "last_stock": dict(self._last_stock) if self._last_stock is not None else None,
            }

    def close(self) -> None:
        """Unbind only our dispatch at a truly idle boundary, without a mode switch."""
        with self._lock:
            _require(self._cohort is None and not self._pending, "Cannot close an active finite cohort")
            self._ledger(idle=True)
            value = self._kv.allocate_slots
            if (
                getattr(value, "__self__", None) is self
                and getattr(value, "__func__", None) is AdaptiveTreeReservation.allocate_slots
            ):
                del self._kv.allocate_slots
            self._closed = True

    def admission_pressure(self, waiting_head_id: str | None) -> bool:
        """Observe an unresolved actual denial, without allocating or freeing.

        The owner ID only binds the failed FCFS admission to its current
        queue entry. Once that owner leaves the head or current retained
        and published commitments permit its minimum prefill, clear it.
        """
        with self._lock:
            _require(self._continuous and self._failed is None, "Healthy continuous owner required")
            _require(waiting_head_id is None or type(waiting_head_id) is str, "Invalid waiting owner")
            commitment = sum(self._request_bound(max(n, self._published.get(req, 0))) for req, n in self._peak.items())
            pressure = bool(
                waiting_head_id is not None
                and waiting_head_id == self._last_denied_prefill_id
                and waiting_head_id not in self._peak
                and commitment + self._request_bound(self._initial_budget) > self._total_blocks - 1
            )
            self._admission_pressure_activations += int(pressure and not self._admission_pressure)
            self._admission_pressure_clears += int(self._admission_pressure and not pressure)
            self._admission_pressure = pressure
            if not pressure:
                self._last_denied_prefill_id = None
            return pressure
