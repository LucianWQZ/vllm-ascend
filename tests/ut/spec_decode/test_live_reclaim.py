"""CPU pressure and ownership failures; these do not qualify an NPU service."""

import importlib.util
import sys
from pathlib import Path
from types import ModuleType
from types import SimpleNamespace as NS

import pytest

ROOT = Path(__file__).resolve().parents[3]
TREE = ROOT / "vllm_ascend/worker/v2/spec_decode/tree"
package = ModuleType("live_reclaim_fixture")
package.__path__ = [str(TREE)]
sys.modules[package.__name__] = package
spec = importlib.util.spec_from_file_location(package.__name__ + ".live_reclaim", TREE / "live_reclaim.py")
live = importlib.util.module_from_spec(spec)
spec.loader.exec_module(live)


def scheduler(*, retained=24, actual=15, pending=15, waiting=False, denied=0, fallback=False):
    helper = NS(_peak={"A": retained}, _published={"A": pending}, _allocation_denials=denied)
    helper.observe_publications = lambda requests: None
    helper.mark_failed = lambda message: setattr(helper, "failed", message)
    return NS(
        _amtb_reservation=helper,
        _amtb_last_scheduled=NS(
            total_num_scheduled_tokens=actual + 1, scheduled_spec_decode_tokens={"A": [0] * actual}
        ),
        _amtb_draft_capacity_limited=fallback,
        _amtb_reclaim_completed_denials=0,
        _tree_schedule_failed=None,
        running=[NS(request_id="A", spec_token_ids=[0] * pending)],
        waiting=[NS(request_id="C")] if waiting else [],
    )


@pytest.mark.parametrize("retained", [24, 32, 48])
@pytest.mark.parametrize("pressure", ["denial", "capacity"])
def test_only_actual_pressure_and_stranded_committed_small_owner_can_nominate(retained, pressure):
    state = scheduler(retained=retained, waiting=pressure == "denial", denied=1, fallback=pressure == "capacity")
    assert live.reclaim_candidate(state, True) == "A"
    assert live.reclaim_candidate(state, False) is None


@pytest.mark.parametrize(
    "case", ["no_pressure", "no_waiter", "current24", "pending24", "retained15", "retained16", "empty"]
)
def test_normal_work_and_active_wide_trees_never_nominate(case):
    state = scheduler(waiting=True, denied=1)
    if case == "no_pressure":
        state._amtb_reservation._allocation_denials = 0
    elif case == "no_waiter":
        state.waiting.clear()
    elif case == "current24":
        state._amtb_last_scheduled.scheduled_spec_decode_tokens["A"] = [0] * 24
    elif case == "pending24":
        state.running[0].spec_token_ids = [0] * 24
    elif case == "retained15":
        state._amtb_reservation._peak["A"] = 15
    elif case == "retained16":
        state._amtb_reservation._peak["A"] = 16
    else:
        state._amtb_last_scheduled.total_num_scheduled_tokens = 0
    assert live.reclaim_candidate(state, True) is None


@pytest.mark.parametrize("actual,pending", [(48, 15), (15, 48), (48, 48)])
def test_retained48_never_authorizes_an_active_or_pending_wide_tree(actual, pending):
    state = scheduler(retained=48, actual=actual, pending=pending, waiting=True, denied=1)
    assert live.reclaim_candidate(state, True) is None


def host_fixture(state):
    host = live.HostLiveReclaim.__new__(live.HostLiveReclaim)
    host.scheduler, host.helper = state, state._amtb_reservation
    host.failed, host.observer_installed = False, False
    host.request_id, host.wait_model_steps, host.completed_transitions = None, 0, 0
    host.retry_after_model_steps, host.deferred_transitions = 0, 0
    host.transitions = []
    host.historical_peaks = {}
    calls = []

    def rpc(action, **kwargs):
        calls.append((action, kwargs))
        if action == "install_observer":
            return [dict(rank=rank, installed=True) for rank in (0, 1)]
        if action == "hold_narrow":
            return [dict(rank=rank, frozen_n=15 if kwargs["freeze"] else None) for rank in (0, 1)]
        if action == "status":
            return []
        pytest.fail("Unexpected RPC action")

    host.rpc = rpc
    host.transition = lambda req, **kwargs: calls.append(("native_transition", dict(request_id=req, **kwargs)))
    return host, calls


def test_no_pressure_or_empty_admission_produces_zero_rpc():
    host, calls = host_fixture(scheduler())
    host.tick(True)
    host.tick(False)
    assert calls == [] and host.request_id is None


def test_late_observer_waits_for_a_new_small_target_and_missing_peer_never_frees():
    host, calls = host_fixture(scheduler(waiting=True, denied=1))
    host.tick(True)
    assert [action for action, _ in calls] == ["install_observer", "hold_narrow"]
    assert host.request_id == "A" and host.wait_model_steps == 0
    host.tick(False)
    assert len(calls) == 2
    host.tick(True)
    assert [action for action, _ in calls] == ["install_observer", "hold_narrow", "status"]
    assert host.completed_transitions == 0


def test_retiring_selected_owner_closes_hold_without_free():
    host, calls = host_fixture(scheduler(fallback=True))
    host.tick(True)
    host.helper._peak.clear()
    host.tick(False)
    assert [action for action, _ in calls] == ["install_observer", "hold_narrow", "hold_narrow"]
    assert calls[-1][1] == {"freeze": False} and host.request_id is None


def test_missing_fresh_commit_defers_before_prepare_and_retries_after_bounded_cooldown():
    host, calls = host_fixture(scheduler(fallback=True))
    host.tick(True)
    for _ in range(live.MAX_WAIT_MODEL_STEPS + 1):
        host.tick(True)
    assert not host.failed and host.request_id is None and host.deferred_transitions == 1
    assert host.completed_transitions == 0 and calls[-1] == ("hold_narrow", {"freeze": False})
    count = len(calls)
    for _ in range(live.MAX_WAIT_MODEL_STEPS):
        host.tick(True)
    assert len(calls) == count
    host.tick(True)
    assert len(calls) == count + 1 and calls[-1] == ("hold_narrow", {"freeze": True})


def test_deferred_hold_disagreement_is_fatal():
    host, calls = host_fixture(scheduler(fallback=True))
    host.tick(True)
    host.wait_model_steps = live.MAX_WAIT_MODEL_STEPS
    original = host.rpc
    host.rpc = lambda action, **kwargs: [] if action == "hold_narrow" else original(action, **kwargs)
    with pytest.raises(RuntimeError, match="Both TP ranks"):
        host.tick(True)
    assert host.failed and host.deferred_transitions == 0


def test_protocol_failure_is_fatal_and_cannot_hot_fallback(monkeypatch):
    host, calls = host_fixture(scheduler(fallback=True))
    host.tick(True)
    monkeypatch.setattr(live, "committed", lambda *_: True)
    host.transition = lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("post-free peer failure"))
    with pytest.raises(RuntimeError, match="post-free"):
        host.tick(True)
    assert host.failed and host.helper.failed
    assert host.scheduler._tree_schedule_failed.endswith("exit instance")
    assert not any(action == "hold_narrow" and kwargs["freeze"] is False for action, kwargs in calls)
    with pytest.raises(RuntimeError, match="instance exit"):
        host.tick(True)


def test_transition_success_releases_hold_and_preserves_original_policy(monkeypatch):
    host, calls = host_fixture(scheduler(fallback=True))
    host.tick(True)
    monkeypatch.setattr(live, "committed", lambda *_: True)
    host.tick(True)
    assert [action for action, _ in calls] == [
        "install_observer",
        "hold_narrow",
        "status",
        "native_transition",
        "hold_narrow",
    ]
    assert host.request_id is None and host.completed_transitions == 1
    controller = NS(hard_budget_limit=32, profile=object(), fixed_budget=24)
    worker = live.WorkerLiveReclaim.__new__(live.WorkerLiveReclaim)
    worker.failed, worker.prepared, worker.installed_epoch = False, None, None
    worker.controller, worker.initial_hard_limit, worker.rank = controller, 32, 0
    profile = controller.profile
    worker.hold_narrow(True)
    assert controller.hard_budget_limit == 15
    worker.hold_narrow(False)
    assert controller.hard_budget_limit == 32 and controller.profile is profile and controller.fixed_budget == 24


def test_production_transport_uses_string_method_without_insecure_callable():
    calls = []
    host = live.HostLiveReclaim.__new__(live.HostLiveReclaim)
    host.engine = NS(collective_rpc=lambda *args, **kwargs: calls.append((args, kwargs)))
    host.rpc("status")
    assert calls == [(("amtb_live_reclaim",), {"timeout": 60, "kwargs": {"action": "status"}})]
