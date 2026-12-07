# Continuous tree budgets: experimental V2

V2 admits replacement requests while older requests decode, reusing native
scheduling, isolated complete prefills, MegaTree construction, Target verification
and state commit. Deployment calibration prepares a cached budget table. Real
calibration and independent performance confirmation remain pending; V1 results
do not establish a V2 gain.

## Dependencies and scope

This is an increment on [AMTB V1](https://github.com/LucianWQZ/vllm-ascend/pull/2)
and its [tree runtime prerequisite](https://github.com/LucianWQZ/vllm-ascend/pull/1).
Its PR base is `feat/amtb-dynamic-tree-v1`. Use public core commit
`c410543d9ffff03f5f6c4a8c0ae1d3ad082c4a15` and the existing
`patches/amtb/vllm-c410-prefill-isolation.patch` and
`patches/amtb/vllm-c410-calibration-pool-cap.patch`, following the
[runtime installation guide](tree_speculation.md#install-the-pinned-core) and
[AMTB installation instructions](adaptive_tree_budgets.md#installation).

For a fresh core checkout at that commit, check and apply both companion patches
from the plugin checkout before the normal editable core installation:

```bash
git -C ../vllm-core rev-parse HEAD
git -C ../vllm-core apply --check \
  "$PWD/patches/amtb/vllm-c410-prefill-isolation.patch" \
  "$PWD/patches/amtb/vllm-c410-calibration-pool-cap.patch"
git -C ../vllm-core apply \
  "$PWD/patches/amtb/vllm-c410-prefill-isolation.patch" \
  "$PWD/patches/amtb/vllm-c410-calibration-pool-cap.patch"
git -C ../vllm-core diff --stat -- vllm/v1/core/sched/scheduler.py \
  vllm/v1/core/kv_cache_planning.py tests/v1/core/test_kv_cache_planning.py
```

The expected changes are two native scheduler control sites, the planner memory
bound, and its tests. These are source changes on top of `c410`; recording only
`git rev-parse HEAD` omits them. Keep the patch identities or the actual diff with
run evidence. If an existing checkout already contains a patch, use
`git apply --reverse --check /path/to/that.patch` to check that state without
modifying it; do not apply it twice or reset existing work.

The second patch checks an explicitly requested state-pool limit against the
actual memory profile on each worker. The replay's optional `--num-gpu-blocks`
passes this shared resource limit to every compared arm; the generated profile
also binds the actual allocated pool count.

The development lane is Ascend A3, Qwen3.8-27B + DFlash2, BF16, TP2, greedy
single-output text, eager/synchronous execution, context/scheduling limit 2048,
no chunked prefill or prefix cache, `max_num_seqs` in 1..8, Mamba cache mode
`none` and ReplaySSM disabled. Graph execution, cancellation, other checkpoints,
hardware and backends are unqualified.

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
  -> native request free, followed by reservation/slot retirement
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
Previously retained wide peaks still require native retirement before reuse.
Failures after mutation latch the engine; switch modes/profiles or recover using
a fresh engine.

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
  --max-num-seqs 8 --context 2048 --output continuous-off \
  --amtb OFF --native-budget 48
```

CPU-only preparation generates 16 measured requests plus eight independent
warmups (`smoke`), or 64 plus eight (`measure`). Omitting `--generate` creates
no files. These are DEV/demo inputs. The runner prints a plan until `--run` is
added. For a fixed diagnostic, use a fresh output directory, replace
`--amtb OFF` with `--amtb ON`, and add `--fixed-budget 15`; retain
`--native-budget 48`. For calibrated ON,
use `--amtb ON --calibration-profile profile.json` without `--fixed-budget`.
[Calibration instructions](adaptive_tree_budget_calibration.md) explain bounded
collection, full-output qualification, profile generation and startup reuse.

Closed-loop replay immediately replaces finished requests up to client
concurrency. `load_plan_open_m8.json` uses frozen absolute stable/burst/recovery
arrivals independent of completion. Custom replay accepts `--requests` with an
ordered `--arrivals` list of `{"group": "request-id", "at_s": 0.0}` entries.
The m4 plans use four request slots with the same backend/context, a separate
resource condition. They do not qualify different context strata.
`--target-only` constructs AR without a drafter/tree; device qualification is pending.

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

Development device checks exercised replacement, slot reuse and constrained fixed
actions. Calibrated-policy acceptance remains pending. Compare fresh OFF/ON
services with identical source, input/arrivals, capacity, mode and timing; retain
failures and check full IDs/EOS. Report complete-service throughput/latency and
best-static comparisons separately. Independent services, real profile
reuse/invalidation and performance evidence remain required before merge readiness.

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
