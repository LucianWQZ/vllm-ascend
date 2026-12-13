# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from vllm.logger import init_logger
from vllm.utils.math_utils import cdiv
from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.kv_cache_interface import MambaSpec
from vllm.v1.spec_decode.metrics import SpecDecodingStats

from vllm_ascend.ascend_config import get_tree_spec_config
from vllm_ascend.core.amtb_reservation import AdaptiveTreeReservation
from vllm_ascend.core.tree_prefill import PROFILE, execute_once, require, validate_native_controls, validate_scope
from vllm_ascend.worker.v2.spec_decode.tree.node_profile import FIXED_NODE_PROFILES, validate_fixed_node_profile
from vllm_ascend.worker.v2.spec_decode.tree.shape import TreeShape

logger = init_logger("vllm." + __name__)


class TreeScheduler(Scheduler):
    """Reserve target tree rows while keeping the DFlash2 draft depth unchanged."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        shape = TreeShape.from_config(self.vllm_config)
        assert shape is not None
        self.tree_budget = shape.draft_node_budget

        # DFlash2 drafts beyond the target query rows. The KV admission
        # estimate covers both widths, and Mamba accounts for its own states.
        step_tokens = shape.target_verification_width + self.num_lookahead_tokens
        self._spec_decode_step_blocks = sum(
            cdiv(step_tokens, manager.block_size)
            for manager in self.kv_cache_manager.coordinator.single_type_managers
            if not isinstance(manager.kv_cache_spec, MambaSpec)
        )
        self._tree_finite_profile = False
        self._tree_continuous_profile = False
        self._tree_schedule_failed = None
        self._amtb_reservation = None
        self.after_engine_step = None
        self._amtb_last_scheduled = None
        self._amtb_live_reclaim = None
        self._amtb_draft_capacity_limited = False
        self._amtb_reclaim_completed_denials = 0
        self._amtb_cohort_sequence = 0
        config = get_tree_spec_config(self.vllm_config)
        mode, profile = getattr(config, "amtb", "OFF"), getattr(config, "amtb_profile", None)
        # Fixed calibration keeps the same enable identity but never runs AUTO.
        self._amtb_live_reclaim_enabled = bool(
            getattr(config, "amtb_live_reclaim", False) and config.amtb_calibration_profile is not None
        )
        require(mode in ("OFF", "ON"), "Unknown AMTB mode")
        if profile is None:
            require(mode == "OFF", "AMTB ON requires an explicit finite8 profile")
            return
        if profile in FIXED_NODE_PROFILES:
            validate_fixed_node_profile(config)
            # Budget selection is disabled: retain the original allocator and
            # native mixed-prefill schedule. No finite/continuous lifecycle
            # flags, admission reservation or waiting downgrade are installed.
            allocate = self.kv_cache_manager.allocate_slots
            require(
                getattr(allocate, "__func__", None) is type(self.kv_cache_manager).allocate_slots
                and "allocate_slots" not in vars(self.kv_cache_manager),
                "Fixed-node selection requires the original native allocator",
            )
            self._fixed_node_lifecycle = dict(
                profile=profile,
                physical_capacity=self.tree_budget,
                budget_controller=None,
                reservation=None,
                native_prefill=True,
                allocator_class=type(self.kv_cache_manager).__name__,
                allocator_source=allocate.__func__.__code__.co_filename,
                allocator_instance_override=False,
            )
            logger.info("AMTB fixed-node native lifecycle: %s", self._fixed_node_lifecycle)
            return
        require(profile in (PROFILE, "continuous_v2"), "Unsupported tree lifecycle profile")
        self._tree_continuous_profile = profile == "continuous_v2"
        self._tree_finite_profile = True
        validate_native_controls(self)
        validate_scope(self)
        if mode == "ON":
            require(self.tree_budget == 48, "Adaptive reservations require native C48")
            self._amtb_reservation = (
                AdaptiveTreeReservation(self.kv_cache_manager, continuous=True)
                if self._tree_continuous_profile
                else AdaptiveTreeReservation(self.kv_cache_manager)
            )
            # Explicit instance dispatch; the helper retains the original bound
            # native allocator and calls it once. No class hook is installed.
            self.kv_cache_manager.allocate_slots = self._amtb_reservation.allocate_slots
        if self._amtb_live_reclaim_enabled:
            require(
                mode == "ON"
                and profile == "continuous_v2"
                and config.amtb_calibration_profile is not None
                and getattr(config, "backend", "megatree") == "megatree"
                and self.tree_budget == 48
                and not self.vllm_config.parallel_config.enable_fault_tolerance,
                "Only calibrated continuous MegaTree supports live reclaim",
            )
            from vllm_ascend.worker.v2.spec_decode.tree.live_reclaim import HostLiveReclaim, reclaim_candidate

            self._amtb_live_reclaim_factory = HostLiveReclaim
            self._amtb_reclaim_candidate = reclaim_candidate
            self.after_engine_step = self._after_live_reclaim_step

    def schedule(self, throttle_prefills: bool = False) -> SchedulerOutput:
        self._amtb_draft_capacity_limited = False
        if self._tree_finite_profile:
            require(self._tree_schedule_failed is None, "A previous finite8 schedule failed; abort this engine")
            try:
                validate_scope(self)
                helper = self._amtb_reservation
                if helper is not None and self._tree_continuous_profile:
                    helper.observe_publications(self.running)
                if helper is not None and not self._tree_continuous_profile and helper.active_cohort is None:
                    require(not self.running, "Running requests outside an explicit finite8 cohort")
                    if self.waiting and getattr(self._pause_state, "name", None) == "UNPAUSED":
                        require(len(self.waiting) == 8, "A new finite8 cohort requires exactly eight waiting requests")
                        self._amtb_cohort_sequence += 1
                        helper.begin_cohort(str(self._amtb_cohort_sequence), tuple(r.request_id for r in self.waiting))
                output = execute_once(
                    self,
                    lambda scheduler, **options: super(TreeScheduler, scheduler).schedule(**options),
                    throttle_prefills=throttle_prefills,
                )
                if self._tree_continuous_profile:
                    # Remaining queue after this schedule, not a future Target R.
                    output.amtb_waiting_prefills = len(self.waiting)
                    if self._amtb_live_reclaim_enabled:
                        self._amtb_last_scheduled = output
                return output
            except BaseException as exc:
                self._mark_finite_failure(exc)
                raise
        # Padding, KV admission, and async placeholders use the target's
        # verifier width. Workers still generate at the draft depth.
        depth = self.num_spec_tokens
        self.num_spec_tokens = self.tree_budget
        try:
            output = super().schedule(throttle_prefills=throttle_prefills)
        finally:
            self.num_spec_tokens = depth
        output.num_spec_tokens_to_schedule = depth
        return output

    def update_draft_token_ids(self, draft_token_ids):
        super().update_draft_token_ids(draft_token_ids)
        if self._amtb_live_reclaim_enabled:
            limited = getattr(draft_token_ids, "draft_capacity_limited", False)
            require(type(limited) is bool, "Host capacity nomination must be a bool")
            self._amtb_draft_capacity_limited = limited

    def _after_live_reclaim_step(self, engine, model_executed):
        try:
            if self._amtb_live_reclaim is None:
                if self._amtb_reclaim_candidate(self, model_executed) is None:
                    return
                self._amtb_live_reclaim = self._amtb_live_reclaim_factory(engine)
            self._amtb_live_reclaim.tick(model_executed)
        except BaseException as exc:
            self._mark_finite_failure(exc)
            raise

    def _mark_finite_failure(self, exc: BaseException) -> None:
        self._tree_schedule_failed = type(exc).__name__ + ": " + str(exc)
        if self._amtb_reservation is not None:
            self._amtb_reservation.mark_failed(self._tree_schedule_failed)

    def _free_request(self, request, delay_free_blocks: bool = False):
        try:
            result = super()._free_request(request, delay_free_blocks=delay_free_blocks)
            helper = self._amtb_reservation
            if helper is not None and (self._tree_continuous_profile or helper.active_cohort is not None):
                retired_all = helper.on_request_finished(request.request_id)
                if self._amtb_live_reclaim is not None:
                    self._amtb_live_reclaim.on_request_finished(request.request_id)
                if self._tree_continuous_profile and retired_all:
                    logger.info("AMTB continuous native retirement: %s", helper.receipt())
                if not self._tree_continuous_profile and helper.active_cohort is None:
                    logger.info("AMTB finite8 native retirement: %s", helper.last_cohort_receipt)
            return result
        except BaseException as exc:
            if self._tree_finite_profile:
                self._mark_finite_failure(exc)
            raise

    def make_spec_decoding_stats(
        self,
        spec_decoding_stats: SpecDecodingStats | None,
        num_draft_tokens: int,
        num_accepted_tokens: int,
        num_invalid_spec_tokens: dict[str, int] | None,
        request_id: str,
    ) -> SpecDecodingStats | None:
        if not self.log_stats or not num_draft_tokens:
            return None
        if spec_decoding_stats is None:
            spec_decoding_stats = SpecDecodingStats.new(self.num_spec_tokens)
        num_draft_tokens -= (num_invalid_spec_tokens or {}).get(request_id, 0)
        # Log the whole tree in the scalar draft count. Per-position metric
        # arrays retain the draft depth expected by upstream logging.
        positions = min(num_draft_tokens, self.num_spec_tokens)
        spec_decoding_stats.observe_draft(positions, num_accepted_tokens)
        spec_decoding_stats.num_draft_tokens += num_draft_tokens - positions
        return spec_decoding_stats


class TreeAsyncScheduler(AsyncScheduler, TreeScheduler):
    """Combine native asynchronous request publication with Tree scheduling."""
