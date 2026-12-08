# Continuous tree budgets: experimental V2

V2 admits replacement requests while older requests decode, reusing native
scheduling, isolated complete prefills, MegaTree construction, Target verification
and state commit. Deployment calibration prepares a cached budget table. An
independent service exposed an automatic-reclaim RPC inference-context defect;
that failed run is retained as development data. The entry context is repaired,
and final-source calibration and service qualification are being repeated.
There is currently no independently confirmed V2 gain. V1 results do not
establish a V2 gain.

This lane is a controlled CSV continuous local-engine replay through
`run_continuous.py`. Its qualification covers the declared model, hardware and
load contract; HTTP serving and other models need their own qualification. The
normal user path remains the calibration-plan entry and the existing ON/profile
automatic mode. Internal calibration and transition modes are not additional
user controls. OFF retains the actual customer default48; a separate customer
cap/default24 condition uses its own explicit reference24 and calibration. All
roles use the same BF16 TP2 startup warmup, multimodal configuration and frozen
execution environment.

## Dependencies and scope

This is an increment on [AMTB V1](https://github.com/LucianWQZ/vllm-ascend/pull/2)
and its [tree runtime prerequisite](https://github.com/LucianWQZ/vllm-ascend/pull/1).
Its PR base is `feat/amtb-dynamic-tree-v1`. The live-reclaim lane is pinned to
companion core `84a26fbf650a85227320158d42d4c376ebeb560a`: public core
`c410543d9ffff03f5f6c4a8c0ae1d3ad082c4a15` plus all three companion patches
listed below. The complete three-patch projection reproduces the five changed
core files at that pinned commit. A matching package version alone does not
establish this source identity. Follow the
[runtime installation guide](tree_speculation.md#install-the-pinned-core) and
[AMTB installation instructions](adaptive_tree_budgets.md#installation).

For a fresh core checkout at `c410543d9ffff03f5f6c4a8c0ae1d3ad082c4a15`,
check and apply all three patches from the plugin checkout before the normal
editable core installation:

```bash
git -C ../vllm-core rev-parse HEAD
git -C ../vllm-core apply --check \
  "$PWD/patches/amtb/vllm-c410-prefill-isolation.patch" \
  "$PWD/patches/amtb/vllm-c410-calibration-pool-cap.patch" \
  "$PWD/patches/amtb/vllm-c410-live-reclaim-post-step.patch"
git -C ../vllm-core apply \
  "$PWD/patches/amtb/vllm-c410-prefill-isolation.patch" \
  "$PWD/patches/amtb/vllm-c410-calibration-pool-cap.patch" \
  "$PWD/patches/amtb/vllm-c410-live-reclaim-post-step.patch"
git -C ../vllm-core diff c410543d9ffff03f5f6c4a8c0ae1d3ad082c4a15 --stat -- \
  vllm/v1/core/sched/scheduler.py vllm/v1/core/kv_cache_planning.py \
  tests/v1/core/test_kv_cache_planning.py vllm/v1/engine/core.py vllm/v1/outputs.py
sha256sum patches/amtb/vllm-c410-prefill-isolation.patch \
  patches/amtb/vllm-c410-calibration-pool-cap.patch \
  patches/amtb/vllm-c410-live-reclaim-post-step.patch
```

The expected changes are the two native scheduler control sites, planner memory
bound and tests, owning EngineCore settled-step callback, and host capacity
nomination field in `DraftTokenIds`. The last two require the third patch. These
are source changes on top of `c410`; recording only its unchanged HEAD omits
them. Keep the exact core commit, all three patch hashes and actual diff with run
evidence. A checkout already at the pinned companion commit needs no second
application. For an existing patched checkout, use
`git apply --reverse --check /path/to/that.patch` to check each patch without
modifying it; do not apply it twice or reset existing work.

The second patch checks an explicitly requested state-pool limit against the
actual memory profile on each worker. The replay's optional `--num-gpu-blocks`
passes this shared resource limit to every compared arm; the generated profile
also binds the actual allocated pool count.

The development lane is Ascend A3, Qwen3.8-27B + DFlash2, BF16, TP2, greedy
single-output text, eager/synchronous execution, context/scheduling limit 2048,
no chunked prefill or prefix cache, Mamba cache mode `none` and ReplaySSM disabled.
The interface accepts `max_num_seqs` in 1..8; the calibrated deployments use
8/2176 blocks/cap48 and 4/1500 blocks/cap24. Actual R1..8 measurements do not
qualify every possible request-limit deployment. Graph execution, cancellation, other checkpoints,
hardware and backends are unqualified.

Context2048 is a deployment limit. The seen calibration/DEV prompts span actual
rendered input lengths of 265–785 and complete output lengths of 79–606 including EOS;
per-Target-step context ranges were not recorded. See the
[measured calibration scope](adaptive_tree_budget_calibration.md#completed-calibration-and-current-scope).

The quantities are distinct:

| Quantity | Meaning in this implementation |
| --- | --- |
| H=15 | DFlash2 proposal depth |
| Pool64 / Top64 | Candidate lattice and common child selection |
| B=N | Non-root nodes built and published for verification |
| C=48 | Physical non-root storage capacity, with 49 root-inclusive state slots |
| R | Actual requests in the current proposal, independent of client concurrency |

The C48 adapter mechanically permits N15/24/32/48; device qualification is
separate. Prefills use N15. One selected N applies to the whole current proposal.

Use the same per-process execution environment for CAL, DEV, profile reuse and
every performance role, including native OFF, automatic-fixed, best-native
fixed and any separately reported target-only AR. The measured common settings
for this source are:

```bash
export HCCL_OP_EXPANSION_MODE="AICPU_CacheDisable"
export FLA_USE_FAST_OPS="0"
export OMP_NUM_THREADS="4"
export HCCL_DETERMINISTIC="true"
export LCCL_DETERMINISTIC="1"
export HCCL_BUFFSIZE="1024"
unset HCCL_ALGO
```

These settings alone did not resolve earlier initialization failures. The
current source also warms TP2 communication before the normal model startup;
this common change applies to every arm. Both calibration conditions and the
first OFF/ON development replay completed on this source. The SDK failure's
root cause and independent performance confirmation remain unresolved. Any
later change to a recorded execution setting requires fresh same-condition
calibration and evaluation across all roles.

Keep the other startup HCCL settings fixed as well. The
[calibration identity](adaptive_tree_budget_calibration.md#startup-reuse-and-online-lookup)
records seven execution settings and seventeen native core files. An unset
setting and an explicit value, including an empty string, are distinct. These
settings are part of every arm's execution cost; do not subtract their cost
from ON or compare against a differently configured OFF process. They describe
this lane and do not establish support for other hardware or communication modes.

## Public switch and lifecycle

`additional_config.tree_spec_config.amtb` defaults to `OFF`. The benchmark also
defaults to native budget 48 and explicitly selects `amtb_profile="continuous_v2"`
for shared continuous scheduling. Other OFF callers retain their requested native
budget. ON requires C48 and either a validated
`amtb_calibration_profile` or an explicit `amtb_fixed_budget` diagnostic action;
an uncalibrated ON configuration is rejected.

```text
TreeSpecConfig(amtb="ON", amtb_profile="continuous_v2")
  -> startup identity/profile checks
  -> ContinuousTreeBudget.begin: actual R, waiting prefills, live capacity
  -> DFlash2MegaTreeBuilder: frozen selection_budget N
  -> native Best-first kernel stops after B=N nodes
  -> TreeDraftTokensHandler: request/slot/publication generation
  -> native scheduler and NPUModelRunner: actual Target consumption
  -> greedy tree verification and TreeCommitCoordinator.commit
  -> completed-request hook retires controller ownership at a safe boundary
  -> native request removal frees its pages before slot reuse
```

New complete prefills enter at safe scheduling boundaries while older requests
retain their pending proposal lengths. Publication checks ownership; Target
preparation checks the consumed count and slot. Native removal permits slot
reuse with a fresh local generation. There is no drain after each eight requests.

Status includes bounded tails of the last 64 proposal and Target changes,
including request identity, slot reuse and width changes even at unchanged
budgets, with publication and slot generations. Total change counters reveal
when a tail is truncated. These host-only observations use existing metadata;
they add no tensor readback or device synchronization. Their runtime and final
status-delivery costs are included in ON. They are not a full token trace.

The scheduler reserves full context, retained state peaks and published pending
growth before admission. Lowering N does not free older wide state. Candidate
budgets respect that ownership, the actual pool and the hard budget cap. Denied
new allocations leave native state unchanged and allow resident decode progress.
The scheduler passes its remaining waiting-prefill count through the existing
host batch metadata. Positive or unknown waiting pressure selects the profile's
conservative fallback, allowing narrow requests to enter before residents grow.
Retained wide peaks remain owned until native retirement or a validated live
transition releases its proven tail. Lowering the selected budget alone never
releases that ownership. Failures after mutation latch the engine; recovery
requires a fresh engine. Profiles are checked after attention/resource
initialization and before ready. A source/resource/profile mismatch fails
startup; callers may start a fresh OFF engine or recalibrate offline. There is
no automatic rollback, hot mode switch, or silent profile fallback.

Live reclaim defaults to disabled. A calibrated continuous MegaTree profile
explicitly records `resource_limits.live_reclaim_enabled`; the runner restores
that policy from the validated profile. Enabled profiles must include a measured
N15 fallback. The supported nomination considers retained N24/32/48 tails only
after actual waiting-allocation or draft-capacity pressure and narrow execution.
Release then requires fresh actual N15/M16 Target commits on both TP workers,
matching request/slot/publication ownership, no stale wide pending proposal,
settled worker state, and the complete table/fence protocol. Host lengths only
nominate a candidate and never authorize freeing pages.

The enabled full-ON scheduler performs host bookkeeping at each settled engine
step even when no release completes. After real pressure activates the worker
observer, it tracks subsequent actual prepare/commit metadata. This normal
bookkeeping, observer work and any service-time RPC, table readback,
synchronization or transition work are included in ON's hot wall time. They are
not deducted as diagnostics. Constructor, warmup and one-time calibration costs
remain separately reported.

Calibrated growth requires two consecutive decode proposals with the same live
request generations and legal preferred action. Prefill, unknown/positive queue
pressure, or a changed decode set resets confirmation; a smaller legal action
takes effect immediately. This policy does not delay required capacity reductions
or reclaim physical state. Fixed diagnostic actions bypass it. Bounded host
counters report held and confirmed increases without a device readback.

Completed acceptance remains available in the existing per-request speculative
decoding metrics. The current policy uses the calibrated table and host load and
capacity signals; it does not search budgets online or change its table from
acceptance feedback.

## Reproduce a bounded development replay

From the prepared plugin checkout, supply validated model paths and an available
TP2 pair using the normal launch environment. Output directories must be new.

```bash
python benchmarks/amtb/prepare_continuous.py --generate --preset smoke \
  --model /path/to/Qwen3.8-27B --draft /path/to/Qwen3.8-27B-DFlash2 \
  --output continuous-dev

python benchmarks/amtb/run_continuous.py \
  --model /path/to/Qwen3.8-27B --draft /path/to/Qwen3.8-27B-DFlash2 \
  --load-plan continuous-dev/load_plan_closed_m8.json \
  --warmup-file continuous-dev/warmup_requests.json --warmup-requests 8 \
  --max-num-seqs 8 --context 2048 --num-gpu-blocks 2176 \
  --hard-budget-cap 48 --output continuous-off \
  --amtb OFF --native-budget 48
```

CPU-only preparation generates 16 measured requests plus eight independent
warmups (`smoke`), or 64 plus eight (`measure`). Omitting `--generate` creates
no files. These are DEV/demo inputs. The runner prints a plan until `--run` is
added. For a fixed diagnostic, use a fresh output directory, replace
`--amtb OFF` with `--amtb ON`, and add `--fixed-budget 15`; retain
`--native-budget 48`. For calibrated ON,
use `--amtb ON --calibration-profile profile.json` without `--fixed-budget`.
Keep the same explicit pool, cap and request limit as the calibration profile;
the runner does not infer them from the file. The example above matches the
main condition. The second condition instead requires the m4 plan,
`--max-num-seqs 4 --num-gpu-blocks 1500 --hard-budget-cap 24` and its own profile.
Native OFF rejects an action above an explicit cap; it never silently reduces
the requested native budget to fit.
[Calibration instructions](adaptive_tree_budget_calibration.md) explain bounded
collection, full-output qualification, profile generation and startup reuse.

Closed-loop replay immediately replaces finished requests up to client
concurrency. `load_plan_open_m8.json` uses frozen absolute stable/burst/recovery
arrivals independent of completion. Custom replay accepts `--requests` with an
ordered `--arrivals` list of `{"group": "request-id", "at_s": 0.0}` entries.
The m4 plans use four request slots with the same backend/context, a separate
resource condition. They do not qualify different context strata.
`--target-only` constructs AR without a drafter/tree. One high-load development
reference completed with matching full CSV outputs; it does not qualify other
tasks or execution modes.

For a separately declared fixed injection window, add `--injection-window 20`
to each arm and use fresh output directories. The runner stops admitting requests
at that deadline, then completes every accepted request and both workers' native
drain. It retains chunk-visible output, completed and outstanding requests,
due-but-uninjected requests, future arrivals, source exhaustion and the full
accepted-set cost. Due-but-uninjected is client backlog, not an instantaneous
native waiting-queue count. An exhausted source retains the window's idle tail.
Keep a separate full-population replay for the equal-work comparison; window
accepted sets may differ between arms. Choose the duration before looking at
results; it is a measurement choice rather than a customer latency SLO.

## Validation and interpretation

The runner retains every request, full IDs/text, EOS/finish reasons, independent
CSV oracles, proposal/consumption counters and both TP retirement/drain checks.
Hot service time includes rendering/enqueue through final delivery and TP drain.
Cold loading, warmup and calibration costs are separate. Client chunk overlap
does not establish per-token latency or worker lifecycle correctness.

Qualification belongs to the exact measured plugin/core bytes, profile,
resources and workload. Historical device checks from another revision do not
qualify this source. Compare fresh OFF/ON services with identical input/arrivals,
external resource controls, execution mode and timing; retain failures and check
full IDs/EOS/finish. Report complete-service throughput/latency and best-static
comparisons separately. Source-matched CAL/DEV, real profile reuse/invalidation
and independent confirmation are required for a supported performance claim.

A deployment profile hashes its actual backend and core implementation files;
it does not identify them solely by a package version or git HEAD. A later
documentation-only release must record both measured and published heads,
verify every identity-file byte is unchanged, and retain a minimal real
regression on the published source. That source-equivalence check does not
constitute a new independent performance confirmation.

Product gain versus native OFF and incremental advantage over an independently
selected fixed action are separate results. Automatic selection may legitimately
choose one stable N; that alone does not demonstrate a benefit from dynamic
switching. Controlled CSV results do not qualify GSM. Until the declared GSM
full-output contract passes on the measured source, its qualified gain remains
`null`; answer-only agreement or partial token prefixes cannot replace it.

## Recompute an offline comparison

```bash
python benchmarks/amtb/compare_continuous.py \
  --reference continuous-off/raw_results.json \
  --candidate continuous-on/raw_results.json --output comparison.json
```

Both path arguments accept ordered lists: pair files by position, then match their
explicit service labels, bands, repeats, frozen request hashes and arrival programs.
After relocating data, `--input-root DIR` resolves recorded input basenames and
checks their hashes. Raw files remain unchanged; the summary path must be new.
The CPU reader rechecks full IDs/text, EOS, CSV, both TP counters and native drain,
then reports complete hot wall/TPS, actual R/N/query/padding and client latency.
Cold/warm costs are separate. Primary equal-work totals contain only closed-loop
services. Open-loop bands retain their complete-set cost, latency and descriptive
effects, including any external arrival gaps; these do not establish saturated
throughput. Injection-window services are descriptive and excluded from primary
totals. Window reads also recheck the declared deadline, enqueue boundaries,
unfinished and waiting populations, and complete drain clocks. A window with no
accepted requests reports zero tokens and a zero-size latency population with
null latency values. Distinct populations and technical repeats are reported
separately, without assuming statistical independence or inventing an ITL.
Native C and actual pool blocks may differ and are shown explicitly; external
maxseq/context and resource controls must match. The pinned runner fixes memory
utilization to 0.85; legacy raw does not independently record that value. This
comparison exception for pool size does not relax calibration-profile identity.

### Six-sequence continuous confirmation

`confirm_continuous.py` prints its protocol without reading inputs or drawing
requests by default. Explicit preparation uses a frozen portable contract and a
fresh directory. The current recipe covers native MegaTree, TP2/BF16/eager,
context2048, Top64/H15 and controlled CSV tasks; CPU tests qualify the tool only.
Tree budgets and physical capacity C exclude root; native state has C+1 slots.

Save one JSON contract with schema `continuous-confirmation-contract-v1`:

- `protocol`: copy the exact `protocol` object from the default invocation. It
  declares six seed rows,32 measured plus eight independent warmup requests per
  sequence, two technical repetitions, the4/8/28/32 source-row mixture and fixed
  absolute arrivals ending at15.8s. These public seeds are reproduction inputs,
  not a fresh holdout after they have been viewed.
- `sources.ascend` and `sources.core`: relative `root`, frozen `commit`, exact
  `tracked_dirty` porcelain lines and repository-relative `dirty_sha256` map.
  Clean checkouts use `[]` and `{}`. Include companion core patches and commit
  this entry before freezing; the tool contains no final source SHA.
- `profile`: relative `path` and exact `sha256` of a deployment calibration
  profile. It is copied unchanged as `profile.json`; actual identity is checked.
- `runtime`: explicit `model`, `draft`, `tree_backend`, `amtb_profile`, `context`,
  `max_num_seqs`, `num_gpu_blocks`, `gpu_memory_utilization`, `hard_budget_cap`,
  `timeout`. Use `megatree`, `continuous_v2`,2048,8, the common chosen pool,0.85,
  the customer hard limit or `null`, and timeout>20s. Keep model assets immutable.
- `actions`: the four actual controls below, selected on independent CAL/DEV
  before preparation. These numbers illustrate this study, not universal optima;
  retain the actual customer's default budget and hard limit.

```json
{
  "reference": {"amtb":"OFF", "native_budget":48, "fixed_budget":null, "calibration_profile":null},
  "candidate": {"amtb":"ON", "native_budget":48, "fixed_budget":null, "calibration_profile":"profile.json"},
  "auto_selected_fixed": {"amtb":"ON", "native_budget":48, "fixed_budget":32, "calibration_profile":null},
  "best_native_fixed": {"amtb":"OFF", "native_budget":24, "fixed_budget":null, "calibration_profile":null}
}
```

The four roles validate their actual worker policy before cross-arm resource
comparison:

| Role | Actual control | Live reclaim worker policy |
| --- | --- | --- |
| `reference` | Native OFF at its declared physical C | `false/disabled` |
| `candidate` | Calibrated ON/C48, no fixed action | Profile-enabled `true/auto` for this lane |
| `auto_selected_fixed` | ON/C48, CAL-selected fixed action, no profile | `false/disabled` |
| `best_native_fixed` | Native OFF at its selected physical C | `false/disabled` |

Fixed CAL collection is a separate role: `live_reclaim: true` in the collection
plan yields `true/fixed_calibration` on fixed candidates, with no automatic
observer; its native reference remains `false/disabled`. These measurements
prepare a live-enabled profile and do not turn auto-fixed into dynamic ON.
The common execution environment above applies to all of these roles.
Only the validated policy flag and declared tree cap are projected for formal
cross-arm physical resource comparison; every other limit remains equal.

Declare `orders` as the four role names followed by their exact reverse. ON
fixed32 keeps C48 and a fixed decode preference with legal prefill/capacity
fallback; native24 is OFF/C24. Only a truly identical best-native/reference may
explicitly reuse data with `"best_native_fixed":{"same_as":"reference"}`.

The contract keeps the customer's `runtime.hard_budget_cap`. Each generated job
records that value and passes an effective cap of `min(customer cap, physical C)`
to its runner; `null` remains unset. With customer cap48, native15/24/32/48 receive
caps15/24/32/48, while ON retains C48 and cap48. A native action above the customer
cap is rejected, so customer cap24 cannot run native32/48. ON may retain C48 with
cap24 when its own calibration profile matches that limit.

```bash
python benchmarks/amtb/confirm_continuous.py
python benchmarks/amtb/confirm_continuous.py --prepare --contract study.json --output study --python /path/to/qualified/python
python benchmarks/amtb/confirm_continuous.py --check --suite study
```

Preparation rejects duplicates across all240 prompts without resampling and
retains full inputs, both oracles, hashes and serial argv/raw index. It emits96
fresh engines, or72 with the explicit reference alias. Full closed/open services
share one engine per arm/repetition;20s window services use a separate engine.
Every engine warms eight independent requests and uses `--repeats 1`.

Use the same exclusive legal TP2 pair/environment for every ordered command.
Freeze and retain the actual launch environment alongside the contract and
COMMAND/EXIT receipts; the generated argv does not assign these environment
variables. Existing launchers can consume each `argv`; a minimal serial recipe,
run from inside the suite directory, is:

```python
import json, os, pathlib, subprocess, time
root = pathlib.Path.cwd()
jobs = json.loads((root / "commands.json").read_text())
manifest = json.loads((root / "manifest.json").read_text())
entry = root / manifest["sources"]["ascend"]["root"] / "benchmarks/amtb/confirm_continuous.py"
env = os.environ.copy()  # Keep the same legal TP2 pair and other frozen settings.
# These settings are shared by every measured arm and bound into the profile.
env.pop("HCCL_ALGO", None)
env.update(HCCL_OP_EXPANSION_MODE="AICPU_CacheDisable",
           FLA_USE_FAST_OPS="0", OMP_NUM_THREADS="4",
           HCCL_DETERMINISTIC="true", LCCL_DETERMINISTIC="1",
           HCCL_BUFFSIZE="1024")
for job in jobs:
    subprocess.run([job["argv"][0], str(entry), "--check", "--suite", str(root)], check=True, env=env)
    folder = root / job["directory"]
    folder.mkdir(parents=True, exist_ok=False)
    started = time.time()
    with (folder / "stdout.log").open("xb") as log:
        run = subprocess.run(job["argv"], cwd=root, env=env, stdout=log, stderr=subprocess.STDOUT)
    with (root / job["exit"]).open("x") as out:
        json.dump(dict(argv=job["argv"], returncode=run.returncode,
                       started_at=started, ended_at=time.time()), out)
    if run.returncode:
        break  # Preserve failure; no retry or replacement sequence.
```

The receipt follows return from shutdown. Preserve all outputs, including
failures, then run `python benchmarks/amtb/confirm_continuous.py --aggregate
--suite study --output study-summary.json` from the checkout. Strict public
`load_arm` checks full IDs/text/EOS/finish/stop, oracles, consumed queries,
source/profile/resources and both-rank native/device drain with actual modes.
Each sequence first combines its technical repetitions' tokens and hot wall;
only six full closed-high paired log TPS ratios enter t95(df5,t=2.57058).
Missing/failed primary sequences suppress combined effects/intervals. ON/ON
fixed and native auxiliaries stay descriptive and reuse fullON observations.

Windows stop injection at20s and drain every accepted request. Report chunk
output, requests still running, requests waiting, arrivals not sent and source exhaustion.
Different accepted sets never enter primary totals. Open wall includes arrival
gaps. Cold constructor, warmup, process time and one-time calibration cost are
separate; this tool measures neither calibration cost nor token ITL. Retain the
source checkout and recorded source paths for strict imported-source checks.

## Final-source qualification status

These states describe the repaired candidate. A CPU check or configured
whitelist does not replace actual lifecycle, calibration or independent
confirmation. Historical profiles and development measurements do not qualify
the changed runtime. Final publication also requires source readback and
regression.

| Acceptance field | Status |
| --- | --- |
| `continuous_lifecycle_correct` | Pending repaired-source device qualification |
| `calibration_and_profile_reuse_validated` | Pending fresh repaired-source calibration and reuse |
| `product_off_on_gain_confirmed` | false; previous confirmation failed without a complete pair |
| `dynamic_incremental_advantage_confirmed` | false; no new confirmation |
| `validated_backend_and_hardware_scope` | Candidate restricted to MegaTree, Ascend910_9382 local-SIO TP2, BF16 greedy eager, controlled CSV; requalification pending |
| `delivery_ready_for_declared_scope` | false; Draft |

GSM qualified gain remains `null`: the current source still forks on problem
6145 across native budgets. Development point estimates do not establish an
independent service gain or a general-task correctness claim.
