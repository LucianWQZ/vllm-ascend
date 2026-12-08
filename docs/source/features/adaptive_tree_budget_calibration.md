# Tree budget calibration

This module turns a small table of retained production measurements into a
deployment profile. It does not run a model or establish new hardware support.
The collector runs the production path; continuous scheduling and reuse of the
generated policy have separate device checks described below.

The current capability provider describes the DFlash2 MegaTree Best-first
builder with H15, candidate pool64, common child Top64 and at most eight proposal
requests. Budgets count non-root nodes. The builder stops at the selected
budget: construction budget B equals verification budget N. Storage capacity C
is separate and reserves C+1 root-inclusive state slots. The continuous C48
adapter declares N15/24/32/48 as mechanical candidates. C32 retains only N15/32;
the native C24 layout only permits N24. Capability declaration is not device
qualification: each dynamic candidate needs actual consumption/state checks.

## Bounded collection

`collect_budget_calibration.py` reuses `run_continuous.py`: one persistent
instance per fixed candidate, isolated warmup, then the configured complete
services. It first measures the explicit native OFF `reference_budget` as the
strict output reference. Both `reference_budget` and `hard_budget_cap` default
to48. ON keeps physical C48 storage and passes the customer's hard cap to the
runner; its measured actions must remain within that cap. The collector never
silently changes the native reference to fit a smaller cap.

Install the [exact pinned core and all three companion patches](continuous_tree_budget.md#dependencies-and-scope)
before collection. Use the same launch environment for calibration, fresh-engine
profile reuse and every compared performance role. For the current development
lane, the completed collectors used this common environment:

```bash
export HCCL_OP_EXPANSION_MODE=AICPU_CacheDisable
export FLA_USE_FAST_OPS=0
export OMP_NUM_THREADS=4
export HCCL_DETERMINISTIC=true
export LCCL_DETERMINISTIC=1
export HCCL_BUFFSIZE=1024
unset HCCL_ALGO
```

An earlier P2 native-initialization attempt failed before ready under the same
settings; the settings alone are not an established remedy. The completed
collectors below use the common startup communication warmup in the pinned
implementation. Keep failures and use identical settings for every role; any
recorded setting change requires fresh calibration. Communication and
kernel/thread costs remain included. This does not qualify another runtime mode.

Prepare CSV inputs with the existing generator and a new seed. The resulting
flat request list is replayed with immediate replacement at the specified
concurrency; it is not drained every eight requests.

```bash
python benchmarks/amtb/generate_columnmap.py --generate \
  --mode new-seeds --seed 2026120701 --layout-seed 2026120702 \
  --cohorts 2 --output calibration-inputs
```

Save a deployment-specific `calibration-plan.json`. Paths below are relative
to that file; replace the model paths with the installed, validated pair.

```json
{
  "model": "/path/to/Qwen3.8-27B",
  "draft": "/path/to/Qwen3.8-27B-DFlash2",
  "context": 2048,
  "max_num_seqs": 8,
  "num_gpu_blocks": 2176,
  "reference_budget": 48,
  "hard_budget_cap": 48,
  "live_reclaim": true,
  "budgets": [15, 24, 32, 48],
  "fallback_budget": 15,
  "warmup_requests": 8,
  "repeats": 2,
  "loads": [
    {"requests": "calibration-inputs/requests.json", "concurrency": 1,
     "band": {"name": "low", "min_rows": 1, "max_rows": 1, "max_context": 2048}},
    {"requests": "calibration-inputs/requests.json", "concurrency": 4,
     "band": {"name": "mid", "min_rows": 2, "max_rows": 4, "max_context": 2048}},
    {"requests": "calibration-inputs/requests.json", "concurrency": 8,
     "band": {"name": "high", "min_rows": 5, "max_rows": 8, "max_context": 2048}}
  ]
}
```

`live_reclaim` defaults to `false`. The explicit `true` above prepares a profile
for the experimental [live-reclaim lane](../user_guide/feature_guide/amtb_live_reclaim.md).
Its fixed candidates use `true/fixed_calibration` and do not install the
automatic observer. The native OFF reference remains `false/disabled`.
Deployment with the resulting profile restores `true/auto`; the formal
automatic-fixed control instead uses `false/disabled` and no profile. Do not
attribute online observer or transition performance to fixed CAL measurements.

The current consumer requires `context=2048`. Collection supports only the full
context range, `min_context=0` (the default) and `max_context=2048`. It does not
measure context strata; narrower bands are rejected rather than labelled as
calibrated. Load bands may still divide the actual proposal request count.

`num_gpu_blocks` pins the actual shared state-pool block count across model
instances. Choose this deployment limit below the measured capacity; 2176 is
an example for the current development machine, not a hardware-independent
constant. Apply `patches/amtb/vllm-c410-calibration-pool-cap.patch` to the pinned
core: it rejects a requested pool larger than either worker's real profiled
capacity before allocation. All reference and candidate instances receive the
same limit, and collection checks the actual allocated count. Without an
explicit pool limit, small startup-profile fluctuations can invalidate the
strict resource identity; the collector does not silently merge such runs.

For a separate capacity-four condition, retain the model/draft/context fields
above and explicitly replace the remaining configuration with:

```json
{
  "max_num_seqs": 4,
  "num_gpu_blocks": 1500,
  "reference_budget": 24,
  "hard_budget_cap": 24,
  "live_reclaim": true,
  "budgets": [15, 24],
  "fallback_budget": 15,
  "warmup_requests": 8,
  "repeats": 1,
  "loads": [
    {"requests": "calibration-inputs/requests.json", "concurrency": 1,
     "band": {"name": "low", "min_rows": 1, "max_rows": 1, "max_context": 2048}},
    {"requests": "calibration-inputs/requests.json", "concurrency": 2,
     "band": {"name": "mid", "min_rows": 2, "max_rows": 2, "max_context": 2048}},
    {"requests": "calibration-inputs/requests.json", "concurrency": 4,
     "band": {"name": "high", "min_rows": 3, "max_rows": 4,
              "min_context": 0, "max_context": 2048}}
  ]
}
```

Save this as `calibration-plan-cap24.json` and use a separate output directory. The
reference runs native OFF24; ON runs physical C48 with actions15/24 and hard
cap24. Supported reference/cap values are15/24/32/48. Candidates, fallback and
reference must all be supported and no greater than the cap. Setting cap24
while omitting `reference_budget` rejects the default OFF48; candidates are
also never silently filtered. Both resource/load settings above completed real
collection; generating new inputs still creates a new calibration dataset.

The caller assigns an available TP2 pair using its normal launch environment.
The default command prints a plan without loading models; adding `--run`
collects serially on that pair.

```bash
python benchmarks/amtb/collect_budget_calibration.py \
  --plan calibration-plan.json --output calibration-output \
  --max-seconds 2400 --max-model-loads 5 --max-services 35

python benchmarks/amtb/collect_budget_calibration.py \
  --plan calibration-plan-cap24.json --output calibration-output-cap24 \
  --max-seconds 2400 --max-model-loads 3 --max-services 12
```

The elapsed deadline, model-load limit and service-call limit include the
reference and warmup calls. A timeout stops only the tool's registered child
session, preserves partial evidence and emits no ready profile. The final
directory contains raw service results/logs, `measurements.json`, `profile.json`
and `collection_state.json`. Service raw files are
`native_reference/service/raw_results.json` and
`fixed_N/service/raw_results.json`; process receipts/logs are in their parent
instance directories. The state separates cold/ready, warmup, total
calibration time and allocated accelerator chip-seconds. Two TP chips are
counted once each; TP rank timings are not added as service wall time.

The service bound is `(number of bands * repeats + 1) * (number of candidates + 1)`:
the extra service is isolated warmup and the extra instance is native OFF.
The main plan's three bands, two repeats and four fixed candidates require five
model loads and 35 calls.
The second condition with three bands, one repeat and two fixed candidates
requires three loads and 12 calls. The tool still requires every planned service
to complete; retain actual failures, unfinished instances and partial costs.

Report `calibration_wall_s` and `accelerator_chip_seconds` from
`collection_state.json`, plus the actual profile size and hash. The latter time
is `2 * sum(run.process_wall_s)` for the serial TP2 child instances, including
their loading, warmup, services and shutdown; it is not twice the collector's
overall elapsed time. Report cold/ready, warmup and process times separately
from complete hot service wall. A later reuse skips one-time collection only
after a fresh engine validates the same deployment identity; it still pays its
own startup and warmup costs. `confirm_continuous.py` does not measure CAL cost.

The collector obtains the identity from both actual workers. It checks frozen
inputs/arrivals, full IDs/text/EOS and independent CSV oracles, native retirement
and the actual decode proposal budgets. A nominal fixed32 run that falls back
to15 is retained as mixed execution and cannot become a pure N32 cost sample.
Prefill15 and skipped native proposals remain part of the measured work.
Both sides must report the planned context and request capacity. The OFF
identity must report its native reference budget; the ON identity must report
the customer cap and physical C48. ON candidates must retain identical full
deployment identities. Native OFF and ON may have different measured cache
block counts; their model/source/runtime, input, renderer/EOS and full output
contracts must still match.
When `num_gpu_blocks` is specified, OFF and ON must both report that exact
count. This does not imply that different native layouts consume identical
bytes per block; physical capacity, allocation geometry and memory limits
remain part of the reported system comparison.

## Completed calibration and current scope

The following development measurements used plugin source
`fc1c33bfe9d4bff9bb023ccb004fd545903db66c` and companion core
`84a26fbf650a85227320158d42d4c376ebeb560a`. Each service replayed the same 16
seen CSV requests; these are calibration results, not independent ON/OFF gain
confirmation. The low/mid/high proposal-R bands are 1/2–4/5–8 for the main
condition and 1/2/3–4 for the second condition.

Those 16 distinct prompts have 265–785 actual rendered input tokens and 79–606
complete returned tokens, including one terminal EOS each. Counted output
excludes EOS: 78–605 per request and 5423 per service. The deployment context
limit is 2048; these samples do not cover every context up to that limit. Normal
run evidence does not retain per-Target-step context or sequence lengths, so
that range is unknown. Client input plus complete output is 344–1391 tokens;
this derived length must not be substituted for measured Target context.

| Condition | Resource limits | Uniform N at low/mid/high load | Automatic fixed N | Complete collector wall | Accelerator chip-seconds | Profile size |
| --- | --- | --- | --- | ---: | ---: | ---: |
| Main | maxseq 8, 2176 blocks, cap 48 | 48/32/15 | 32 | 1932.803 s | 3863.106 | 7208 B |
| Second | maxseq 4, 1500 blocks, cap 24 | 15/15/24 | 15 | 918.161 s | 1835.376 | 5081 B |

The main collector completed on physical 12/13 and the second on 4/5, each using
one local-SIO TP2 pair serially. Main completed 30 measured services plus 5
warmups across 5 model loads; second completed 9 plus 3 across 3 loads. Collector
cost already includes its model loading/ready, warmup and complete services.
Charge the relevant condition once per new calibration, then separately charge
the serving instance's startup, warmup and complete service costs. Reusing a
matching profile skips collection, not serving startup.

Per-band selection uses complete-service throughput with a predeclared 2%
tolerance, choosing the smaller near-best legal budget. The automatic fixed
reference instead combines all three bands and selects the smallest qualified
N reaching 98% of the best aggregate rate. Main selects 32: 15/24 fall below 98%,
while 48 does not qualify for the high band because its actual maximum proposal
R is 4, below 5–8. Fixed 32 reached maximum proposal R6 in that band. Second
selects 15 because it reaches 98.432% of 24's aggregate rate; its high band still
selects 24. These are same-implementation calibration controls, not a selection
of the best true-native fixed configuration or a generic optimum.

Both profiles passed valid loading and 13 host identity/capability mutation
checks. The main profile was then loaded by a fresh 4/5 engine and completed
the four-load continuous DEV replay without recollection. A fresh second-condition
engine also reused its profile on 4/5: all 16 requests matched the same-source
native calibration reference in full tokens, EOS and finish state; actual
proposal and Target R reached 4, and Target consumed both N15 and N24. Both TP
workers drained correctly. Loading the main profile under the second resource
limits exited with the expected identity mismatch during LLM construction,
before benchmark-ready, warmup or user requests. Root verified that both
registered worker groups and physical 4/5 were released after these checks.
These are real configuration-reuse and invalidation checks on the declared
backend, not independent OFF/ON gain confirmation.

An unfinished second-condition run was stopped to return 12–15 for the user's
other work: EXIT143, 630.537 s and 1260.739 chip-seconds, with no profile. Its
partial work was not combined with the successful rerun. Four earlier
no-profile failures cost 2044.951 s and 4088.342 chip-seconds in total, including
the P2 before-ready failure; these research costs are separate from one
successful deployment calibration. Earlier-source successful profiles were
also retained rather than reused on the measured source.

Actual calibration scope is Qwen3.8-27B + Qwen3.8-27B-DFlash2 on Ascend A3
(`Ascend910_9382`), BF16 TP2, greedy, MegaTree Best-first/H15/Top64, C48,
context 2048, eager synchronous execution with isolated complete prefills,
Mamba cache mode `none`, ReplaySSM disabled and no prefix cache. The two cases
validate recalibration under different resource/load limits on that same
backend. They do not qualify another model, backend, Graph, cancellation or
general natural-language/mathematical workload.

## Select from retained measurements

Collect measurements before accepting customer traffic. Use correct,
representative requests and a bounded number of complete service runs. The
collector must enforce its elapsed-time and model-call limits. Include prepare,
budget control, tree construction, Target verification, state commit, output
delivery and required asynchronous drain in each full-service wall time.
Report model loading, compilation and total calibration/ready cost separately.

Every candidate in one load band must use the same frozen input/run IDs,
request counts and output token counts. Full token/EOS/state checks supply
`correctness_passed`; matching numeric answers alone is insufficient. Failed,
unfinished or different-work candidates remain visible in the reduction
summary and cannot win. The recorded `actual_max_rows` is maximum actual
decode proposal R, distinct from Target R, client concurrency or `max_num_seqs`.

The reducer chooses complete-service token throughput, preferring a smaller
budget within the specified relative tolerance. This is a calibration
heuristic. Different static trajectories must not be assembled into a claimed
dynamic service measurement; independently replay the complete selected
policy. Cost-only measurements keep the explicitly supplied conservative
budget and are labelled `cost-only-conservative`.

```bash
python benchmarks/amtb/calibrate_budgets.py \
  --measurements collected-budget-measurements.json \
  --output new-budget-profile.json \
  --max-samples 48 --relative-tolerance 0.02
```

The input JSON contains `identity`, `storage_capacity`, `fallback_budget`,
`bands` and `measurements`. Band fields are `name`, `min_rows`, `max_rows`,
`max_context`, optional `min_context` and `max_waiting_prefills`. Measurement
fields follow `BudgetMeasurement` in `calibration_profile.py`; `sample_id`
identifies the same frozen input and technical repetition across candidates.
`actual_budget` records the consumed, non-prefill proposal budget, with0 for a
mixed run; `storage_capacity` must match the profile's actual physical capacity.
The command preserves an existing output file and reloads the new profile to
check its startup identity path. It does not collect measurements itself.

## Startup reuse and online lookup

The identity includes target/draft identities, backend source revision, device
type/topology, TP, dtype, attention backend, execution mode, runtime versions,
resource limits and workload scope. Put source identities in the corresponding
version values; no repeated large-weight hashing is required. Resource limits
use integer units and include `max_model_len`, `max_num_seqs` and the customer's
hard `max_tree_budget`. Current free pages and request peaks are live state,
and must not be placed in this deployment identity.

The startup source revision hashes the production tree Python modules, all
Python kernels in `ops/triton/spec_decode/tree`, the hybrid recurrent model
state and the named scheduler/runner/attention dependencies. Changes to a
verifier, state commit or tree kernel invalidate an earlier profile even when
the builder itself is unchanged. This reads small source files once per worker
at startup; online selection performs no file scan or hash.

The pinned core inventory contains these seventeen files, relative to the
`vllm` package directory:

```text
v1/engine/core.py
v1/outputs.py
v1/core/sched/scheduler.py
v1/core/sched/output.py
v1/core/kv_cache_manager.py
v1/core/single_type_kv_cache_manager.py
v1/core/kv_cache_coordinator.py
v1/core/kv_cache_planning.py
v1/worker/gpu/model_runner.py
v1/worker/gpu/input_batch.py
v1/worker/worker_base.py
v1/executor/multiproc_executor.py
distributed/device_communicators/shm_broadcast.py
distributed/device_communicators/shm_tensor_arena.py
v1/worker/gpu/spec_decode/utils.py
third_party/flash_linear_attention/ops/fused_recurrent.py
third_party/flash_linear_attention/ops/op.py
```

The FLA `op.py` dependency selects execution helpers used by the recurrent
kernel; matching only `fused_recurrent.py` is insufficient. Profile
`runtime_versions` also records `env.HCCL_OP_EXPANSION_MODE`,
`env.HCCL_DETERMINISTIC`, `env.LCCL_DETERMINISTIC`, `env.HCCL_BUFFSIZE`,
`env.HCCL_ALGO`, `env.OMP_NUM_THREADS` and `env.FLA_USE_FAST_OPS` once at worker
startup. An unset variable is `default`; an explicit string is `set:` followed
by its exact value, including an empty value. These settings must remain fixed
for the worker lifetime. This records configured HCCL expansion mode, without
inferring the algorithm the communication library actually selected. A change
to any recorded setting or source byte requires fresh calibration. Profiles
from an older source/inventory are not reusable on this revision.

`configured-model-sha256` hashes the actual configured model path, explicit
revision and Hugging Face configuration. It is a configuration identity, not
a hash of weight contents. Local model directories must represent immutable,
validated releases. Replacing weights in place while retaining the same path,
revision and configuration is not detected. Use new versioned `--model` and
`--draft` paths and recalibrate after a weight release. An embedding deployment
can instead update the target `revision` and draft `speculative_config.revision`
along with its validated asset; the supplied runner accepts model paths and
does not expose revision arguments. An arbitrary revision label alone does
not verify that the intended weight bytes were loaded.

```python
caps = megatree_capabilities(storage_capacity)
profile = BudgetProfile.load(profile_path, deployment_identity, caps)
budget = profile.choose(
    actual_proposal_rows,
    has_prefill,
    max_context,
    feasible_budgets=live_feasible_budgets,
    waiting_prefills=waiting_prefills,
)
```

The worker checks the profile during startup, after the required attention and
resource initialization and before service-ready or the first user request.
A mismatch fails that startup. The caller can then start a fresh native OFF
engine or run bounded offline recalibration; neither action is an automatic
rollback of initialized state or a hot mode switch.

The lifecycle owner supplies legal plans after accounting for current retained
reservation, hard limits and pending proposals. Lookup reads host values and
cached rules only. Prefill, unknown queue metadata, positive waiting-prefill
count or uncovered states prefer the calibrated fallback 15. The current rules
require no waiting prefills. The final action is the largest measured feasible
N no greater than that preference or the customer's hard cap.

An upshift needs two consecutive matching queue-free decode observations with
the same request IDs/slot generations and legal action. Prefill, waiting or a
changed preference restarts confirmation; reductions act immediately. Lack of
pool commitment or an older pending tree can prevent growth even at low R.
Logical downshift does not release wide state: only the acknowledged native
reclaim protocol lowers current retained reservations. Historical successful
peaks remain separate evidence.

An empty/missing feasible set returns `None`; the scheduler must retain a legal
forward-progress path for resident requests and wait safely for new admission.
The selector never releases historical wide state or promotes beyond its
preferred budget just because only a larger plan is offered.

CPU tests validate these contracts using explicitly synthetic times. They do
not prove continuous lifecycle correctness, profile transfer across real
conditions, or an ON/OFF performance gain.
