# Tree budget calibration

This module turns a small table of retained production measurements into a
deployment profile. It does not run a model or establish new hardware support.
Continuous scheduling and the generated policy require separate device checks.

The current capability provider describes the DFlash2 MegaTree Best-first
builder with H15, candidate pool64, common child Top64 and at most eight proposal
requests. Budgets count non-root nodes. The builder stops at the selected
budget: construction budget B equals verification budget N. Storage capacity C
is separate and reserves C+1 root-inclusive state slots. C48 supports N15/32/48;
the native C24/N24 path does not establish dynamic N24 support inside C48.

## Collect and select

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

Load and check the profile before installing the controller or modifying model
state. A mismatch raises an error so startup can keep native OFF or perform a
bounded recalibration. It does not permit an in-flight rollback of dirty state.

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
