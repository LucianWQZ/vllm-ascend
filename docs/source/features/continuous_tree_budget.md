# Continuous tree budgets: experimental V2

AMTB V2 selects one draft-tree size for each proposal while requests continue
to arrive. A finished request can be replaced before older requests finish.
Deployment calibration produces a small reusable policy; online execution
reads host scheduling information and chooses among its legal measured sizes.

See the [uniform-query execution follow-up](continuous_tree_budget_execution.md) for its separate source and confirmation.

The feature is disabled by default. This document covers controlled CSV
local-engine replay. Lifecycle, calibration and profile reuse have actual device
evidence; independent ON/OFF gain is confirmed in the declared CSV contract.
The selected native24 static reference is faster than full ON. Final publication
qualification is reported with [PR3](https://github.com/LucianWQZ/vllm-ascend/pull/3).
Earlier finite8 V1 results do not establish V2 performance.

## Dependencies and scope

This follows [AMTB V1](https://github.com/LucianWQZ/vllm-ascend/pull/2) and its
[runtime prerequisite](https://github.com/LucianWQZ/vllm-ascend/pull/1).
Use public core `c410543d9ffff03f5f6c4a8c0ae1d3ad082c4a15` with all three
companion patches: `vllm-c410-prefill-isolation.patch`,
`vllm-c410-calibration-pool-cap.patch`, and
`vllm-c410-live-reclaim-post-step.patch` under `patches/amtb/`.
These are static, version-pinned core diffs maintained with the AMTB
integration, rather than runtime imports into the plugin patch registry.
The scheduler patch exposes isolated prefill/decode boundaries inside the native
scheduling loop, which c410's plugin hooks cannot select. The post-step patch
caches an optional scheduler callback at the owning EngineCore's settled-step
boundary and adds a host-only capacity nomination; it does not authorize release.
The planner patch allows a smaller explicit common pool only after checking its
required bytes against every worker's real profiled memory. Native scheduler,
EngineCore and cache manager retain scheduling, completion and allocation ownership.
Without the lifecycle profile, the scheduling flags/callback are inactive.
Continuous native OFF and ON share prefill isolation and planner safeguards;
OFF retains its native fixed budget. No new environment variable is needed.

Existing plugin hooks do not expose these scheduler/settled-step points or a
safe planner pool-cap interface in the pinned core. Remove each corresponding
diff when an equivalent upstream scheduler/post-commit hook or safe pool-cap API
is available, then repeat complete state/output and capacity regressions. No
upstream PR for these hooks is claimed; these remain a narrowly validated pinned
integration. See the [patch lifecycle guidance](../developer_guide/Design_Documents/patch.md).

Together they reproduce the changed core files at companion
`84a26fbf650a85227320158d42d4c376ebeb560a`. Check each patch before applying it;
do not apply it twice or reset an existing checkout. The confirmation helper
and comparison reader require tracked-clean Ascend and core checkouts. For a
fresh core checkout at public c410, use a new task branch, apply all three
patches and commit their five files before editable installation. Run from the
plugin checkout in the prepared environment; choose an unused branch name:

```bash
(
set -eu
test "$(git -C ../vllm-core rev-parse HEAD)" = c410543d9ffff03f5f6c4a8c0ae1d3ad082c4a15
git -C ../vllm-core diff --exit-code
git -C ../vllm-core diff --cached --exit-code
git -C ../vllm-core switch -c amtb-core-local
git -C ../vllm-core apply --check \
  "$PWD/patches/amtb/vllm-c410-prefill-isolation.patch" \
  "$PWD/patches/amtb/vllm-c410-calibration-pool-cap.patch" \
  "$PWD/patches/amtb/vllm-c410-live-reclaim-post-step.patch"
git -C ../vllm-core apply \
  "$PWD/patches/amtb/vllm-c410-prefill-isolation.patch" \
  "$PWD/patches/amtb/vllm-c410-calibration-pool-cap.patch" \
  "$PWD/patches/amtb/vllm-c410-live-reclaim-post-step.patch"
git -C ../vllm-core add -- \
  vllm/v1/core/sched/scheduler.py \
  tests/v1/core/test_kv_cache_planning.py \
  vllm/v1/core/kv_cache_planning.py \
  vllm/v1/engine/core.py \
  vllm/v1/outputs.py
git -C ../vllm-core diff --cached --check
git -C ../vllm-core commit -s -m "fix: apply AMTB core companion patches"
git -C ../vllm-core rev-parse HEAD
git -C ../vllm-core diff --exit-code
git -C ../vllm-core diff --cached --exit-code
git -C ../vllm-core status --short
(
  cd ../vllm-core
  VLLM_TARGET_DEVICE=empty python -m pip install --no-deps --no-build-isolation -e .
)
git -C ../vllm-core diff --exit-code
git -C ../vllm-core diff --cached --exit-code
)
```

The five staged paths are the unique `+++ b/` files in these patches. Record
their patch hashes and the printed new local commit SHA with the profile and
contract. The resulting five files match the companion commit byte for byte;
your local SHA can differ because commit history, author or time can differ.
A clean checkout already at the companion commit needs no patch or second commit.
Continue with the [plugin installation](adaptive_tree_budgets.md#installation),
skipping its core patch/install steps already completed above. See the
[pinned core installation](tree_speculation.md#install-the-pinned-core) for the
prepared build environment; a package version alone is insufficient.
The tested stack is Torch2.10.0, torch-npu2.10.0.post7 and CANN9.1.0; core
isolated-build dependency declarations differ from this prepared environment.

The measured lane is Qwen3.8-27B + Qwen3.8-27B-DFlash2, Ascend910_9382/A3,
local-SIO tensor parallelism across two chips, BF16, greedy text generation,
MegaTree Best-first, synchronous eager execution, isolated complete prefill,
prefix/chunked-prefill disabled, Mamba cache `none`, and ReplaySSM disabled.
Horizon 15, candidate pool 64, common child Top64 and context limit 2048 are fixed.
Context2048 is a limit, not coverage of every context length. Original DEV
prompts span265–785 rendered input tokens and79–606 returned IDs including EOS;
per-Target-step context was not recorded. Calibration used request limit8/
pool2176/cap48 and limit4/pool1500/cap24 on this same backend. A later native
OFF48 capacity-discovery calibration resolved P2198 on this same backend;
its selected policy and cost are separate DEV evidence, not another independent
performance confirmation.
Other models, backends, hardware, Graph execution, sampling and cancellation
require separate qualification. The adapter interface does not establish them.

## What is selected and what remains allocated

| Quantity | Meaning |
| --- | --- |
| B | Non-root nodes constructed or explored |
| N | Non-root nodes published for Target verification |
| C | Physical non-root tree storage capacity |
| H | Maximum proposal depth |
| Proposal R / Target R | Actual requests in construction / verification, respectively |

The current builder stops directly at the frozen budget: B=N. It does not
build 48 then prune. Continuous ON retains C48 backing and permits measured
N=15/24/32/48 candidates; legal capability and device qualification are distinct.
The candidate pool and Top64 are separate from N. Smaller N does not imply
all candidate scoring, padding or physical state storage becomes smaller.

One N applies to the current proposal. Older pending trees retain their own
published lengths and ownership until consumed; they are never reinterpreted
using the next proposal's N or R. This is not per-request value allocation.

## Continuous requests and safe capacity

New requests enter at safe decode boundaries with an isolated complete prefill
while older requests remain live. Normal native scheduling, allocation and
retirement retain ownership of physical resources. Request IDs, slot
generations, proposal versions and Target consumption are checked together.
Finished slots become reusable only after actual native retirement and required
device completion; a client response alone is insufficient.

Current N, retained request-state width, historical successful reservation peak,
pending growth commitments and free native blocks are accounted separately.
Admission first checks the live request set and pending work. Insufficient
capacity means a legal smaller action or waiting for new admission while
resident requests continue; it does not authorize fictitious capacity.
Lowering N does not itself release retained wide state. Optional guarded
[live reclaim](../user_guide/feature_guide/amtb_live_reclaim.md) requires a fresh
narrow commit, matching owner/generation, no conflicting pending tree and
acknowledgement/fences from both workers. Shared C48 backing remains allocated.

A real automatic-reclaim RPC exposed a missing inference context. The entry
was repaired and the failed population retained as DEV. Failure after native
mutation requires instance exit; no rollback or hot OFF recovery is claimed.
The public close/reopen path uses fresh engines, with startup cost retained.

## Calibration and online selection

The [bounded collector and profile format](adaptive_tree_budget_calibration.md)
measure complete production services on representative, correct requests.
Native OFF supplies the full-output reference. Independent candidate instances
run isolated warmup, complete services, actual budget-consumption checks and
both-worker retirement. Warmup is excluded from the selection objective.
By default the collector omits a fixed pool, reads the first native OFF48
engine's actual P and gives that common P to later C48 candidates. Each fresh
worker still checks its memory capacity. An explicit pool remains a shared
resource limit; 2176 is the C1 reproduction condition, not a deployment default.

Candidates come from backend capabilities and the customer's hard budget cap.
The reducer prefers the smaller qualified budget within a predeclared 2% of the
best measured complete-service rate. It does not infer throughput from random
tokens or assemble a dynamic trajectory from static counterfactuals.
The current main profile prefers 32/32/15 in proposal-R bands 1/2–4/5–8.
These are preferences, not actual usage proportions; 24 is a separate selected
native fixed reference. Stable load may legitimately keep one action.

Online selection uses cached rules and existing host metadata: actual proposal
R, context, waiting prefill and feasible reservations. Prefill, waiting or an
uncovered state prefers the measured fallback 15. Resource and pending-tree
constraints can reduce that preference; they do not automatically increase it.
Growth needs two consistent queue-free observations with matching slot/request
ownership; reductions act immediately. All control, packing, synchronization,
reclaim and required waiting remain in complete ON time. No online budget sweep
or new per-step utilization polling is used. The table is not updated online
from acceptance feedback. Bounded host publication/consumption tails record slot
generations; truncated tails are not a complete token/commit ledger.

Profiles bind configured model/draft releases, backend/core source bytes,
dtype, device type/topology, parallelism, execution environment, resource limits
and workload scope. Actual free pages and queue state remain live information.
Startup validates the complete identity; mismatch means fresh startup failure
or new bounded calibration, not an in-place fallback after mutation. Profile
reuse skips collection, not model loading, identity checks or warmup.

## Reproduce a bounded local-engine run

Use a prepared installation and an actually free compatible TP2 pair. Keep the
same common environment in calibration, OFF, ON and every fixed/AR reference:

```bash
export ASCEND_RT_VISIBLE_DEVICES=14,15  # Example physical SIO pair; logical ranks remain 0/1.
export HCCL_OP_EXPANSION_MODE=AICPU_CacheDisable FLA_USE_FAST_OPS=0 OMP_NUM_THREADS=4
export HCCL_DETERMINISTIC=true LCCL_DETERMINISTIC=1 HCCL_BUFFSIZE=1024
unset HCCL_ALGO
```

The following explicitly reproduces the pool 2176/request-cap 8 condition.
2176 is an experimental override, not the card's natural capacity or a universal
default. The native planner rejects overrides exceeding either worker's real
profiled memory. The runner defaults to cap8 and passes it to the engine;
omitting that flag does not select vLLM's unconfigured native default.

```bash
python benchmarks/amtb/prepare_continuous.py --generate --preset smoke \
  --model /path/to/Qwen3.8-27B --draft /path/to/Qwen3.8-27B-DFlash2 \
  --output continuous-dev
python - <<'PY'
import json
from pathlib import Path
path = Path("continuous-dev/calibration_plan_m8.json")
plan = json.loads(path.read_text())
plan.update(num_gpu_blocks=2176, reference_budget=48,
            hard_budget_cap=48, live_reclaim=True)
path.write_text(json.dumps(plan, indent=2) + "\n")
PY
python benchmarks/amtb/collect_budget_calibration.py --run \
  --plan continuous-dev/calibration_plan_m8.json --output continuous-calibration \
  --max-seconds 2400 --max-model-loads 5 --max-services 35
```

Preparation creates 16 measured and 8 separate warmup requests. Collector warmup
instead reuses its declared first 8 tasks; separate warmup files are for direct
replay. These generated inputs are DEV/demo, not a new held-out confirmation.
The input/oracle code derives the expected CSV through two independent parsers
and checks their agreement. Full greedy IDs, text, EOS and finish checks remain
required; an answer-only match does not qualify performance.
Collector and runner print a dry plan unless `--run` is supplied.
Use new output directories for every invocation.

```bash
python benchmarks/amtb/run_continuous.py --run \
  --model /path/to/Qwen3.8-27B --draft /path/to/Qwen3.8-27B-DFlash2 \
  --load-plan continuous-dev/load_plan_closed_m8.json \
  --warmup-file continuous-dev/warmup_requests.json --warmup-requests 8 \
  --max-num-seqs 8 --context 2048 --num-gpu-blocks 2176 --hard-budget-cap 48 \
  --amtb OFF --native-budget 48 --output continuous-off
```

For full ON, use a fresh output directory, replace `--amtb OFF` with `--amtb ON`,
and add `--calibration-profile continuous-calibration/profile.json`.
Retain the profile's resource/cap settings. OFF keeps the customer's actual
configured native budget;48 is this example, not a rewrite of all defaults.
The main comparison uses explicit2176 in every role.

Startup pool selection passed18 CPU checks and the separate
[omitted-user-pool DEV](#deployment-without-a-user-pool-override). Explicit pool
wins; otherwise ON reuses its profile-bound pool, while OFF/AR omission keeps
native planning. This profile-restored override differs from the collector's
initial native capacity discovery, and neither resizes a running pool.
The explicit-pool recipe above preserves the measured C1 condition.
For the frozen open arrival stream, use `load_plan_open_m8.json` in both arms.
Closed replay replaces finished requests immediately; open arrivals are fixed
independently of completion. Neither drains every eight requests.

```bash
python benchmarks/amtb/compare_continuous.py \
  --reference continuous-off/raw_results.json \
  --candidate continuous-on/raw_results.json --output continuous-comparison.json
```

The reader checks complete input/output IDs, EOS/text/finish/stop, CSV oracles,
actual N/query accounting and native/device drain. See the collector guide for
the cap 24/request-limit 4 condition and configuration invalidation rules.

## Independent service confirmation

Measured runtime: `bf96667a8c8c9af9aa15e0eab0088ca9d2f00463`, companion core
above, main7207-byte profile SHA256
`83874f691071cbd8adc124d0b6f5f9961e79fb3ea992ea0055e1a3baa33ecd21`.
Production/benchmark bytes of publication head3a71dbc matched that runtime.
The literal final publication head, differences from this measured source,
fresh OFF→ON→OFF regression, local checks and remote CI are reported with
[PR3](https://github.com/LucianWQZ/vllm-ascend/pull/3); the C1 identity above
remains the source of the independent result.

All 96 frozen jobs and 192 measured services passed the unchanged public reader.
Six independent request/arrival sequences of 32 requests use eight separate warmups and two
technical repeats per role, balanced serially on physical8/9. The repeats are
combined within each sequence before inference: independent n=6, not 96 jobs
or 384 requests. Full-set roles match complete greedy IDs/text/EOS/finish/stop,
CSV oracles and both-worker retirement. Requests join while older requests
remain live; the engine does not drain every eight requests.

The primary complete closed-high result contains 129136 measured output tokens
and 384 completed requests per role. Arrival latency is scheduled arrival to
completion; its p95 pools actual requests descriptively, not service p95s.

| Role | Complete hot wall/s | token/s | Arrival latency p95/s | Actual Target Rmax |
| --- | ---: | ---: | ---: | ---: |
| Native default OFF48 | 489.795850 | 263.652703 | 15.371979 | 4 |
| Automatic fixed32, ON/C48 | 376.173897 | 343.288040 | 11.812804 | 6 |
| DEV-selected native24 | 323.698997 | 398.938523 | 10.400273 | 8 |
| Full calibrated ON | 334.713286 | 385.810799 | 10.934834 | 8 |

Full ON/native default has geometric paired TPS gain **46.3389%**, t95(df5)
**[40.6713%,52.2349%]**. Pooled gain is 46.3330%; hot wall falls 31.6627%.
Against automatic fixed32, geometric gain is 12.3871% [9.4195%,15.4352%].
Against native24 it is **-3.2810% [-4.6762%,-1.8654%]**: the selected native
static reference is faster. Auxiliary intervals share ON observations.
The result confirms the complete ON/OFF product gain in this contract, not a
dynamic advantage over the best measured static configuration. Budget,
reservation/admission and execution effects are joint; fixed controls differ
in reclaim policy, so differences do not isolate switching.

Complete fixed-arrival stable/burst/recovery services use the same 384 requests
and 129136 output tokens per role; wall includes all arrival gaps and drain.

| Role | Complete hot wall/s | token/s | Arrival latency p95/s |
| --- | ---: | ---: | ---: |
| Native default OFF48 | 515.425619 | 250.542455 | 28.898114 |
| Automatic fixed32, ON/C48 | 418.889376 | 308.281869 | 22.144117 |
| DEV-selected native24 | 359.005697 | 359.704598 | 17.873649 |
| Full calibrated ON | 368.995390 | 349.966431 | 18.804444 |

Window rows below sum twelve distinct 20s windows, not one 240s run. Injection
stops at 20s and every accepted request completes. Accepted sets can differ;
these chunk-visible rates never enter primary equal-work totals or token ITL.
Outstanding is at cutoff; no accepted request remains after complete drain.

| Window | Role | Accepted/completed at 20s | Outstanding | Due not injected | Visible chunk token/s | Post-cutoff drain p95/s |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Closed | Native default OFF48 | 271/175 | 96 | 113 | 266.608333 | 13.073650 |
| Closed | Automatic fixed32, ON/C48 | 314/218 | 96 | 70 | 353.933333 | 9.187356 |
| Closed | DEV-selected native24 | 369/274 | 95 | 15 | 429.225000 | 8.056307 |
| Closed | Full calibrated ON | 360/264 | 96 | 24 | 414.354167 | 7.849714 |
| Open | Native default OFF48 | 384/153 | 231 | 0 | 235.433333 | 25.295443 |
| Open | Automatic fixed32, ON/C48 | 384/188 | 196 | 0 | 291.012500 | 17.476564 |
| Open | DEV-selected native24 | 384/229 | 155 | 0 | 345.054167 | 11.238132 |
| Open | Full calibrated ON | 384/215 | 169 | 0 | 331.058333 | 12.707936 |

The full ON closed-high decode proposals used N15 in 83.1243% and N32 in 16.8757%
of proposals; N24/N48 were unused. These are proposal counts, not execution-time
shares. Capacity fallbacks were 0; 16 growth holds and 12 confirmed upshifts were
observed. Selection follows the calibrated R preference, waiting rule and
hysteresis; resource filtering is not the only source of small actions.

One host observer failed reading COMMAND during a concurrent launcher write.
The same model continued to actual native EXIT0 without retry. Its original
failure remains preserved; a separate receipt view joins actual completion to
the unchanged raw output. A replacement signal watcher attached during engine
initialization, leaving an explicit earlier startup observation gap. The final
unstarted reference ran once; the unchanged 96-job reader and aggregate passed.
No model result was retried, removed, retimed or reselected.

Per-role recorded constructor medians were 151.870/151.099/151.840/151.784s
in table order (24 fresh engines each), separate from warmup and hot service.
Complete COMMAND-to-service-ready elapsed was not timestamped and remains unknown.
Current one-time collection cost is 1918.473995s; profile reuse does not remove
model startup. Collection plus this ON hot sample sums 2253.187281s versus
489.795850s OFF hot time, excluding both arms' cold/warmup costs. If the measured
hot difference persisted, collection-only amortization would need 13 equivalent
384-request worksets; this is arithmetic, not a measured deployment break-even.
See [calibration costs](adaptive_tree_budget_calibration.md#completed-calibration-and-current-scope).

| Acceptance field | Final status and evidence |
| --- | --- |
| `continuous_lifecycle_correct` | Validated in the declared CSV lane: old/new overlap, slot reuse, historical pending lengths, both-worker drain |
| `calibration_and_profile_reuse_validated` | Validated across declared same-backend conditions, matching startup including omitted user pool, and resource/source mismatch rejection |
| `product_off_on_gain_confirmed` | True for the independent full closed-high ON/OFF comparison above |
| `dynamic_incremental_advantage_confirmed` | False for this candidate: native24 is significantly faster; controls also differ in reclaim policy |
| `validated_backend_and_hardware_scope` | MegaTree/A3 local-SIO TP2, the model/runtime/resource conditions above; no cross-model/backend qualification |
| `delivery_ready_for_declared_scope` | Reported with the final publication-source regression/check receipts in PR3 |

The public [confirmation entry](../../../benchmarks/amtb/confirm_continuous.py)
prints its protocol by default; `--prepare --contract study.json --output study`
emits serial commands, `--check --suite study` checks immutable inputs, and
`--aggregate --suite study --output summary.json` retains every full/window gate.
Original contract SHA256 is
`ac79ad9f5da85aae102fbe24f32298e5ab23ae819485fae2a08998917cc6362b`,
ordered commands SHA256 is
`f81b61ce75ae3121ecd091fa360496b33151ce0d9d3818f7d02b39f04d488c86`,
and complete summary SHA256 is
`ca16b84efba3475a1fea6dbaeb3353e17f632378fe8fe40158c5cde7c9179ea1`.
The portable [C1 semantic template](../../../benchmarks/amtb/examples/continuous_confirmation_c1.json)
preserves the original six seed rows, arrivals, role order and metrics. Bind it
to clean actual source checkouts, a qualified profile and explicit native settings:

```bash
python benchmarks/amtb/examples/make_continuous_confirmation.py \
  --ascend-source "$PWD" --core-source ../vllm-core \
  --python /path/to/model-python \
  --model /path/to/Qwen3.8-27B --draft /path/to/Qwen3.8-27B-DFlash2 \
  --profile continuous-calibration/profile.json \
  --native-default-budget 48 --best-native-budget 24 \
  --output c1-contract.json
python benchmarks/amtb/confirm_continuous.py --prepare \
  --contract c1-contract.json --output c1-contract-suite --python /path/to/model-python
python benchmarks/amtb/confirm_continuous.py --check --suite c1-contract-suite
```

Here 48 is the actual OFF setting in this example; change it to the customer's
setting. 24 is the separately DEV-selected true native control, not an inferred
customer default. The helper retains the profile's explicit hard cap and native
pool, rejects incompatible C1 resources, and derives the automatic fixed action
from qualified complete calibration-band costs using the recorded tolerance.
Choose the true native fixed reference on separate DEV requests first: use the
OFF runner above with each legal `--native-budget` and a fresh output, preserve
the common resource/quality contract, and supply the selected action explicitly.
That true-native selection is separate from the helper's fixed C48 selection.
It never runs a model. CPU binding/preparation reproduced all 42 frozen unit-file
hashes; invalid profile/path, over-cap and overwrite cases were rejected.
The profile's configured model/runtime/hardware identity is still checked by
workers before ready. Local model/config paths must exist; opaque model identity
is not re-created by this host helper.

The original C1 runner settings are below. All four roles explicitly use shared
P2176, request cap8, context2048, TP2 and memory fraction0.85. This is a controlled
common-pool recipe, not natural per-role planning or an omitted-profile startup
test. New bindings use the actual profile's P and selected fixed action.

| Role | Runner action | Reclaim control |
| --- | --- | --- |
| Customer native default | `--amtb OFF --native-budget 48` | Disabled |
| Automatically selected fixed | `--amtb ON --native-budget 48 --fixed-budget 32`, no profile | Disabled |
| DEV-selected true native | `--amtb OFF --native-budget 24`, native C24 | Disabled |
| Full ON | `--amtb ON --native-budget 48 --calibration-profile .../profile.json`, no fixed budget | Restored from the profile (`true/auto` for C1) |

The customer hard cap remains an upper bound. Native roles retain their actual
chosen shape, with effective cap no greater than that native budget; ON keeps
C48 backing while its logical action stays within the profile's customer cap.
48/32/24 are original C1 settings, not universal defaults or automatically
verified choices for a new deployment.

`--prepare` does not execute commands. The following thin serial launcher uses
the emitted argv unchanged and records actual child exit and UTC clocks after
shutdown. It creates fresh log/receipt paths, forwards INT/TERM to its own child
session, stops on failure and never retries or overwrites. Run it only with the
same reserved TP2 pair/environment; separately verify owned device release.

```bash
python - c1-contract-suite <<'PY'
import datetime as dt
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

suite = Path(sys.argv[1]).resolve()
child, received = None, None
def forward(signum, frame):
    global received
    received = signum
    if child is not None and child.poll() is None:
        try:
            os.killpg(child.pid, signum)
        except ProcessLookupError:
            pass
for signum in (signal.SIGINT, signal.SIGTERM):
    signal.signal(signum, forward)
for job in json.loads((suite / "commands.json").read_text()):
    if received is not None:
        raise SystemExit(128 + received)
    receipt = suite / job["exit"]
    receipt.parent.mkdir(parents=True, exist_ok=False)
    with (receipt.parent / "process.log").open("xb") as log:
        started = time.time()
        child = subprocess.Popen(job["argv"], stdout=log, stderr=subprocess.STDOUT,
                                 start_new_session=True)
        if received is not None:
            forward(received, None)
        code = child.wait()
        ended = time.time()
    result = dict(argv=job["argv"], returncode=code, started_at=started, ended_at=ended,
                  started_utc=dt.datetime.fromtimestamp(started, dt.timezone.utc).isoformat(),
                  ended_utc=dt.datetime.fromtimestamp(ended, dt.timezone.utc).isoformat(),
                  pid=child.pid, pgid=child.pid)
    with receipt.open("x") as stream:
        json.dump(result, stream, indent=2)
    if code != 0 or received is not None:
        raise SystemExit(128 + received if received is not None else code)
    try:
        os.killpg(child.pid, 0)
    except ProcessLookupError:
        pass
    else:
        raise RuntimeError("Owned process group still exists; preserve this run and inspect it")
    child = None
PY
python benchmarks/amtb/confirm_continuous.py --aggregate \
  --suite c1-contract-suite --output c1-summary.json
```

Aggregation checks complete output/state, native retirement, actual imported
sources, exact argv and serial process receipts; writing a receipt is not a
quality pass. Keep partial failures and logs. The existing runner remains the
only model execution path; this example adds no online controller work.
Binding a new deployment changes absolute argv, source/profile identity and
contract hashes. It reproduces the semantic inputs/order, not a claim of
re-running the original measured source or matching its performance. Rebinding
is required when deployment assets move. Original host failure and recovery
provenance remain in server evidence.

## Seen development references

Each point is one service on physical8/9 with the measured runtime above,
16 seen requests and5423 counted output tokens. Complete IDs/EOS/finish and
both-worker drain match. These are DEV estimates without independent intervals;
the low/mid regressions remain visible.

| Load | OFF48 token/s | Auto fixed32 | Native24 | Full ON | ON/OFF |
| --- | ---: | ---: | ---: | ---: | ---: |
| Closed1 |78.365|76.285|72.691|75.128|-4.130%|
| Closed4 |259.141|253.031|242.025|251.801|-2.832%|
| Closed8 |264.679|302.437|359.410|362.777|+37.063%|
| Frozen open stable/burst/recovery |245.769|271.936|315.765|324.693|+32.113%|

At closed8, Target Rmax is4/6/8/8 and full ON is+0.9368% versus native24.
Three closed points total108.668752s ON versus110.618023s OFF (+1.7938% TPS).
Open wall includes arrival gaps. Fixed15/C48 gives ON descriptive gains
7.5587%/9.3659%/6.8433%/7.1180% across these loads, but disables reclaim;
that difference does not isolate switching.

The auxiliary true Target-only AR has matching complete signatures,
109.330472s/49.601908token/s and Rmax8. Its native pool is869 blocks versus2176
for tree roles. Both request0.85 memory utilization; equal used bytes were not
measured. Startup/warmup/calibration are separate, and AR is not a same-layout
OFF/ON product pair. This is one seen16 DEV service, excluded from C1's n6 and
its confidence intervals; the actual speculator is absent.

## Resource and decode policy DEV

Separate benchmark source `1bd4fd57` with companion core84 ran on physical0/1,
completing six roles, each with four complete seen16 services and a separate
warm8. All24 measured
services and six warmups passed full-output/EOS/finish, budget and both-TP
retirement checks. Conditions are explicit common P2198, cap8, context2048,
TP2 and memory fraction0.85. Each cell below is one service (n=1 per role/load),
not independent confirmation; there is no confidence interval. Each service
counts5423 output
tokens. Equal pool block counts across C48/C24 layouts do not imply equal bytes.

| Role | Closed1 token/s | Closed4 | Closed8 | Frozen open |
| --- | ---: | ---: | ---: | ---: |
| Native48 |78.352|265.989|269.728|246.708|
| Native15 |71.479|238.164|347.334|310.186|
| Native24 |75.729|261.503|369.839|333.916|
| Native32 |75.140|248.812|300.874|273.760|
| Full ON |75.271|251.250|355.323|323.665|
| Same implementation, fixed preference24 |72.291|235.849|353.008|309.505|

Full ON/OFF48 is −3.932%/−5.541%/+31.734%/+31.193% across the four loads;
native48 still reaches at most Target R4. The four complete workloads total
21692 tokens: ON 172.642 token/s, native48 164.722, native24 175.997 and matched
fixed24 165.722. Thus ON is +4.808% versus native48,+4.176% versus matched24,
and −1.906% versus native24. This pooling describes these four workloads,
including open arrival gaps; it is not a measured saturated capacity.
P2198 adds only 22 blocks to historical2176; it does not test ample capacity
for eight simultaneous N48 requests.

The predeclared high-load native selection chooses24. Native48 is fastest at
Closed1/4, and native24 at Closed8/open. ON loses to the best measured native
at every point. Its Closed8 gain over matched24 is only +0.656%, so this DEV
does not confirm an independent dynamic advantage or replace C1's n6 result.

Matched24 retains C48, prefill15, waiting fallback15, hysteresis, admission,
reclaim `true/auto` and lifecycle behavior. Only decode rules change from
32/32/15 to24/24/24; actual publication and consumption include both 15 and 24.
The full ON versus matched difference includes the resulting future rounds
and resource commitments. Matched24 versus true native24 also changes C48/C24
layout, prefill, holds, reclaim and later execution; its loss is not isolated
controller overhead.

Across 735 full ON decode proposals, waiting changed the preferred action 14
times, capacity fallbacks were 0 and growth holds 28. Published N15/N32 counts
were 145/590; no N24/N48 was published. These are counts, not execution-time
fractions. Most high-load N15 choices came from the calibrated rule, rather
than waiting or capacity filtering. Spare resources still cannot promote above
the stored preference.

The new calibration cost2129.745542s/4256.596758 chip-seconds and 7591-byte
profile are separate from C1's collection. Reuse did not repeat collection;
one short DEV replay does not amortize it. Strict summary SHA256 is
`63574d89cdb780507f6b17b5bde914293170233686b41190b0dade0e9b599e27`.
The server evidence retains `RESOURCE_SIX_D01_ANALYSIS.json` and
`POLICY_LOSS_CAUSAL_BOUNDS.md`; raw results are not included in this PR.

## Deployment without a user pool override

A separate five-role Closed8 seen DEV ran source `1bd4fd57`/core84 on physical0/1,
TP2, cap8, context2048 and memory fraction0.85. All five actual argv omitted
`--num-gpu-blocks`; each completed16 requests/5423 counted output tokens plus
separate warmup, passing full output/EOS/finish, real budget consumption and
both-worker retirement. Each row is n=1, with no confidence interval or new
independent confirmation.

| Role | Actual pool P | Pool source | Physical C | Target Rmax | Hot token/s | Arrival p95/s |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| Native48 |2198|native|48|4|269.856|16.043|
| Native15 |2523|native|15|8|344.178|11.347|
| Native24 |2489|native|24|8|371.476|10.610|
| Native32 |2384|native|32|7|331.287|10.612|
| Full ON |2198|profile override|48|8|354.700|11.439|

Each OFF uses its own native safe planning. ON restores the calibrated P2198
as an internal override, with matching actual identity on both TP workers and
native memory checks. This qualifies omitted-user-pool profile reuse; it does
not make ON's pool unbound or resize a running pool. Normal performance raw
results did not record allocated backing bytes or full page geometry, so these
pool counts are not a physical-byte comparison.

Native24 is selected again from this condition's actual native measurements.
ON/OFF48 is +31.440396%, while ON/native24 is −4.516021%. Native32 reaches R7
rather than the explicit-P2198 DEV's R6; this describes the changed deployment,
not an isolated capacity effect. Native48 remains R4: this does not test eight
simultaneous N48 requests or establish a dynamic advantage.

The existing7591-byte profile is reused without collection. Its one-time cost
remains2129.745542s/4256.596758 chip-seconds. This ON canonical instance took
230.342854s including startup/shutdown; adding collection gives2360.088396s,
versus228.129468s for native48's canonical instance. Hot TPS excludes collection,
constructor and warmup; the full command-to-service-ready interval remains
unknown. Strict summary SHA256 is
`9acbf3956ff918898c89bb615f9f4cc46750a636dc90acd9944d2a455673c9ee`;
server evidence retains `NATURAL_FIVE_D01_ANALYSIS.json` and the CPU readback.

## Boundaries and additional research

[GSM diagnosis](amtb_gsm8k_research.md#follow-up-numerical-intervention) includes
a completed same-local-operand projection intervention: both361-ID outputs
terminated normally and token58 changed271→198. This demonstrates downstream
numerical propagation, while full-model same-state/same-budget closure, a unique
root cause and a production output fix remain unqualified. Qualified GSM gain
remains null; answer-only agreement cannot replace full tokens.
Native-reference capacity discovery completed five fresh calibration engines
and 30 measured services at P2198, with strict full-output validation and
rules 32/32/15. See the [separate cost and scope](adaptive_tree_budget_calibration.md#completed-calibration-and-current-scope).
The explicit-pool six-role DEV and separate omitted-user-pool five-role DEV
are complete in the declared scope. Explicit user limits remain authoritative;
OFF/AR retain native planning and full worker/native memory checks. Final
publication-source qualification is recorded with PR3. A separate
[startup-margin mechanism DEV](adaptive_tree_budget_calibration.md#startup-safety-margin-mechanism-dev)
passed at reference P2199→profile P2197: fresh ON consumed15/24/48 under new
48/48/24 rules, including three historical mixed15/24 Target rounds. It has no
same-pool native performance control, qualified gain or confidence interval.
None of these results qualifies runtime physical pool expansion or a generic optimum.
No B>N post-pruning gain was validated; the declared backend builds directly B=N.
