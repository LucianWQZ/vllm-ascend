# Tree budget calibration

This module turns a small table of retained production measurements into a
deployment profile. It does not run a model or establish new hardware support.
Continuous scheduling and the generated policy require separate device checks.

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
  "budgets": [15, 24, 32, 48],
  "fallback_budget": 15,
  "warmup_requests": 8,
  "repeats": 1,
  "loads": [
    {"requests": "calibration-inputs/requests.json", "concurrency": 4,
     "band": {"name": "low", "min_rows": 1, "max_rows": 4, "max_context": 2048}},
    {"requests": "calibration-inputs/requests.json", "concurrency": 8,
     "band": {"name": "high", "min_rows": 5, "max_rows": 8, "max_context": 2048}}
  ]
}
```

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
  "budgets": [15, 24],
  "fallback_budget": 15,
  "warmup_requests": 8,
  "repeats": 1,
  "loads": [
    {"requests": "calibration-inputs/requests.json", "concurrency": 4,
     "band": {"name": "capacity4", "min_rows": 1, "max_rows": 4,
              "min_context": 0, "max_context": 2048}}
  ]
}
```

Save this as a new plan and use the same collection command below. The
reference runs native OFF24; ON runs physical C48 with actions15/24 and hard
cap24. Supported reference/cap values are15/24/32/48. Candidates, fallback and
reference must all be supported and no greater than the cap. Setting cap24
while omitting `reference_budget` rejects the default OFF48; candidates are
also never silently filtered. This is a CPU-checked interface example, not
device qualification or measured evidence for the second resource condition.

The caller assigns an available TP2 pair using its normal launch environment.
The default command prints a plan without loading models; adding `--run`
collects serially on that pair.

```bash
python benchmarks/amtb/collect_budget_calibration.py \
  --plan calibration-plan.json --output calibration-output \
  --max-seconds 3600 --max-model-loads 5 --max-services 32
```

The elapsed deadline, model-load limit and service-call limit include the
reference and warmup calls. A timeout stops only the tool's registered child
session, preserves partial evidence and emits no ready profile. The final
directory contains raw service results/logs, `measurements.json`, `profile.json`
and `collection_state.json`. The latter separates cold/ready, warmup, total
calibration time and allocated accelerator chip-seconds. Two TP chips are
counted once each; TP rank timings are not added as service wall time.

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
summary and cannot win. The recorded `actual_max_rows` is the actual executed
request count, rather than client concurrency or `max_num_seqs`.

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

The lifecycle owner supplies legal plans after accounting for live reservation
peaks, hard limits and pending proposals. Lookup reads host values and cached
rules only. Unknown/prefill or uncovered states prefer the calibrated fallback.
An empty/missing feasible set returns `None`; the scheduler must retain a legal
forward-progress path for resident requests and wait safely for new admission.
The selector never releases historical wide state or promotes beyond its
preferred budget just because only a larger plan is offered.

CPU tests validate these contracts using explicitly synthetic times. They do
not prove continuous lifecycle correctness, profile transfer across real
conditions, or an ON/OFF performance gain.
