# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Opt-in calibrated tail release at an owning EngineCore settled boundary."""

from collections import deque

from .reclaim_protocol import HostReclaimProtocol, WorkerReclaimProtocol, both_ranks, committed, require

NARROW_BUDGET = 15
RETAINED_BUDGETS = (24, 32, 48)
MAX_WAIT_MODEL_STEPS = 16


def reclaim_candidate(scheduler, model_executed):
    """Nominate only stranded tails after real pressure and small execution.

    Host lengths nominate work. They never authorize native freeing; both TP
    workers must subsequently prove a fresh actual commit and table fence.
    """
    helper, output = scheduler._amtb_reservation, scheduler._amtb_last_scheduled
    if not model_executed or output is None or output.total_num_scheduled_tokens <= 0:
        return None
    denied = bool(scheduler.waiting) and helper._allocation_denials > scheduler._amtb_reclaim_completed_denials
    if not denied and not scheduler._amtb_draft_capacity_limited:
        return None
    for request in scheduler.running:
        req = request.request_id
        if (
            helper._peak.get(req) in RETAINED_BUDGETS
            and len(output.scheduled_spec_decode_tokens.get(req, ())) == NARROW_BUDGET
            and len(request.spec_token_ids or ()) == NARROW_BUDGET
        ):
            return req
    return None


class WorkerLiveReclaim(WorkerReclaimProtocol):
    def __init__(self, worker):
        spec = worker.model_runner.speculator
        require(
            spec.tree_config.amtb_live_reclaim and spec.adaptive_budget.profile is not None, "Calibrated reclaim only"
        )
        super().__init__(worker, allow_live=True, allow_calibrated=True)

    def prepare_inputs(self, original, *args, **kwargs):
        batch = super().prepare_inputs(original, *args, **kwargs)
        live = self.runner.req_states.req_id_to_index
        for mapping in (self.commits, self.historical_peaks, self.retained):
            for req in mapping.keys() - live.keys():
                del mapping[req]
        return batch

    def hold_narrow(self, freeze):
        require(not self.failed and self.prepared is None and self.installed_epoch is None, "Unsettled reclaim hold")
        self.controller.hard_budget_limit = (
            min(self.initial_hard_limit, NARROW_BUDGET) if freeze else self.initial_hard_limit
        )
        self.locked_n = NARROW_BUDGET if freeze else None
        return dict(rank=self.rank, frozen_n=self.locked_n, hard_budget_limit=self.controller.hard_budget_limit)


def worker_live_reclaim(worker, *, action, plan=None, historical_peak=None, freeze=False):
    """Reached through the registered string worker method, without pickle RPC."""
    if action == "install_observer":
        require(not hasattr(worker.model_runner, "_live_reclaim"), "Reclaim observer already installed")
        worker.model_runner._live_reclaim = WorkerLiveReclaim(worker)
        return dict(rank=worker.rank, installed=True)
    observer = worker.model_runner._live_reclaim
    if action == "hold_narrow":
        return observer.hold_narrow(freeze)
    if action == "status":
        return observer.status()
    if action == "prepare":
        return observer.prepare(plan)
    if action == "install":
        return observer.install(plan)
    if action == "finalize":
        return observer.finalize(plan, historical_peak)
    raise ValueError("Unknown live reclaim action")


class HostLiveReclaim(HostReclaimProtocol):
    """Reuse all-TP protocol only after a host pressure nomination."""

    def __init__(self, engine):
        super().__init__(engine, allow_live=True)
        self.request_id = None
        self.observer_installed = False
        self.wait_model_steps = 0
        self.retry_after_model_steps = 0
        self.transitions = deque(maxlen=8)
        self.completed_transitions = 0
        self.deferred_transitions = 0

    def rpc(self, action, **kwargs):
        return self.engine.collective_rpc("amtb_live_reclaim", timeout=60, kwargs=dict(action=action, **kwargs))

    def _finish_hold(self):
        closed = both_ranks(self.rpc("hold_narrow", freeze=False))
        require(closed["frozen_n"] is None, "Reclaim hold did not close")
        self.scheduler._amtb_reclaim_completed_denials = self.helper._allocation_denials
        self.request_id = None

    def on_request_finished(self, request_id):
        self.historical_peaks.pop(request_id, None)

    def tick(self, model_executed):
        require(not self.failed, "Failed reclaim requires instance exit")
        try:
            if self.request_id is None:
                if self.retry_after_model_steps:
                    self.retry_after_model_steps -= int(model_executed)
                    return
                request_id = reclaim_candidate(self.scheduler, model_executed)
                if request_id is None:
                    return
                self.helper.observe_publications(self.scheduler.running)
                if not self.observer_installed:
                    require(both_ranks(self.rpc("install_observer"))["installed"], "Observer installation failed")
                    self.observer_installed = True
                require(both_ranks(self.rpc("hold_narrow", freeze=True))["frozen_n"] == NARROW_BUDGET, "Missing hold")
                self.request_id, self.wait_model_steps = request_id, 0
                return
            if self.request_id not in self.helper._peak:
                self._finish_hold()
                return
            if not model_executed:
                return
            self.wait_model_steps += 1
            if self.wait_model_steps > MAX_WAIT_MODEL_STEPS:
                # No prepare/install/free has begun. Both workers must confirm
                # that the temporary policy hold can close before deferring.
                deferred_request = self.request_id
                self._finish_hold()
                self.deferred_transitions += 1
                self.transitions.append(
                    dict(phase="deferred", request_id=deferred_request, reason="no_fresh_small_commit")
                )
                self.retry_after_model_steps = MAX_WAIT_MODEL_STEPS
                return
            output = self.scheduler._amtb_last_scheduled
            req = self.request_id
            if output is None or len(output.scheduled_spec_decode_tokens.get(req, ())) != NARROW_BUDGET:
                return
            self.helper.observe_publications(self.scheduler.running)
            if self.helper._published.get(req) != NARROW_BUDGET:
                return
            if not committed(self.rpc("status"), (req,), NARROW_BUDGET):
                return
            self.transition(req, mode="reclaim")
            self.completed_transitions += 1
            self._finish_hold()
        except BaseException as error:
            self.failed = True
            self.helper.mark_failed("Live reclaim failed: " + str(error))
            self.scheduler._tree_schedule_failed = "Live reclaim failed; exit instance"
            raise
