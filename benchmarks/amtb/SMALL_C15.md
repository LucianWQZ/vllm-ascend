# Small C15 tree budgets

The explicit `continuous_c15_7_15_top32_v1` profile lets the continuous
MegaTree lifecycle use 7 or 15 non-root nodes in physical C15 storage. It
keeps draft horizon H15 and candidate pool64. Both actions use the same
Top32 child competition. Logical tree state has16 slots including the root;
the native GDN reservation remains16 slots at H15. Changing N does not
shrink the initialized state pool.

This experimental path requires the existing BF16 Qwen3.x/DFlash2 TP2,
eager, synchronous, context2048 setup with active request capacity1..8,
isolated complete prefills, no prefix caching and no live reclaim. Default
OFF uses the native selector. Native C7 is also available as a fixed
comparison and retains the H15 GDN reservation.

For a fixed C15 diagnostic action, use the existing continuous runner with:

```bash
python benchmarks/amtb/run_continuous.py --run \
  --model TARGET --draft DRAFT --requests requests.json --output fixed7 \
  --amtb ON --amtb-profile continuous_c15_7_15_top32_v1 \
  --native-budget 15 --fixed-budget 7 --max-num-seqs 8
```

Use `--fixed-budget 15` for its matched C15 action. For a native C7
comparison use `--amtb OFF --native-budget 7` and omit the fixed action.
Select the same common Target numerical implementation, inputs, resource
limits and complete service plan for all compared roles. Natural-task
output equivalence requires an independently qualified Target reference;
calibration is separate from that qualification.

The existing bounded collector accepts these additional plan fields:

```json
{
  "lifecycle_profile": "continuous_c15_7_15_top32_v1",
  "storage_capacity": 15,
  "budgets": [7, 15],
  "fallback_budget": 7,
  "reference_budget": 15,
  "hard_budget_cap": 15,
  "warmup_file": "warmup.json",
  "warmup_requests": 2,
  "online_policy": {
    "anchor_budget": 7,
    "upshift_budget": 15,
    "minimum_observations": 2
  }
}
```

Supply the other existing plan fields (`model`, `draft`, `context`,
`max_num_seqs` and complete `loads`). Run
`collect_budget_calibration.py --plan plan.json --output new-calibration`
for input checks, then add `--run` on an assigned TP2 pair to collect actual
production measurements. The collector runs a native C15 output reference
and both fixed C15 actions serially. It retains complete hot service wall,
all outputs, actual consumed budgets, cold load, warmup and retirement
evidence. The automatic pool rule derives its exact candidate pool from
the native C15 planner with the declared safety margin. An explicit pool
must be identical across candidates.

`online_policy` is optional. Without it, collection emits the existing
schema1 load lookup. With it, only the explicit C15 policy `(7,15,2)` is
accepted and the generated profile uses schema2. Both actions must pass
complete-service calibration. These costs establish eligibility; whole
service throughput does not identify the causal cost of an instantaneous
request count or establish online benefit.
Schema2 keeps its serialized load rules at fallback7; the explicit host
policy owns promotion. The calibration summary retains the complete-service
cost observations.

To enable that generated policy, replace `--fixed-budget` with
`--calibration-profile new-calibration/profile.json`. The worker checks the
profile against its actual source, model, hardware, runtime, resource and
workload identity before installing it. A changed checkout needs a new
calibration. No shipped table or default numerical threshold substitutes
for that check.

For example, save this complete public calibration plan as `plan.json`.
The request files use the existing continuous runner's input format; use
matching workload, prompt template and token cap in every file.

```json
{
  "model": "TARGET",
  "draft": "DRAFT",
  "context": 2048,
  "max_num_seqs": 8,
  "lifecycle_profile": "continuous_c15_7_15_top32_v1",
  "storage_capacity": 15,
  "budgets": [7, 15],
  "fallback_budget": 7,
  "reference_budget": 15,
  "hard_budget_cap": 15,
  "warmup_file": "warmup.json",
  "warmup_requests": 2,
  "online_policy": {
    "anchor_budget": 7,
    "upshift_budget": 15,
    "minimum_observations": 2
  },
  "loads": [
    {
      "requests": "c1_requests.json",
      "concurrency": 1,
      "band": {"name": "c1", "min_rows": 1, "max_rows": 1, "max_context": 2048}
    },
    {
      "requests": "closed_requests.json",
      "concurrency": 8,
      "band": {"name": "closed8", "min_rows": 2, "max_rows": 8, "max_context": 2048}
    }
  ]
}
```

Set the assigned two-chip SIO pair and the same numerical implementation
for collection and serving. The following public commands first check the
plan without a model, then collect the measurements and produce the policy
profile, then load that profile with `--amtb ON`:

```bash
export ASCEND_RT_VISIBLE_DEVICES=PHYSICAL_PAIR
python benchmarks/amtb/collect_budget_calibration.py \
  --plan plan.json --output new-calibration \
  --target-numerics qwen3_5_fixed64_ba16_norm16_q1b16kv128_v6
python benchmarks/amtb/collect_budget_calibration.py --run \
  --plan plan.json --output new-calibration \
  --target-numerics qwen3_5_fixed64_ba16_norm16_q1b16kv128_v6
python benchmarks/amtb/run_continuous.py --run \
  --model TARGET --draft DRAFT --requests service.json --output online \
  --amtb ON --amtb-profile continuous_c15_7_15_top32_v1 \
  --native-budget 15 --max-num-seqs 8 \
  --calibration-profile new-calibration/profile.json \
  --target-numerics qwen3_5_fixed64_ba16_norm16_q1b16kv128_v6
```

The collector creates `profile.json`; serving reads it directly. There is
no separate policy binder, private script, hand-edited identity or additional
runtime policy switch. The explicit profile names the supported physical
layout, while the AMTB switch enables its control policy. Keep the generated
profile and its retained calibration output together. This example describes
the runnable interface; it does not establish a performance advantage.

The policy promotes to15 after two consecutive proposal-time host
observations of the same single request/slot generation, with no waiting
prefill, no admission pressure and exact host lengths. Prefill, multiple
requests, waiting, pressure, unknown host state or a changed generation
resets the confirmation and prefers7. Legal live reservations and customer
limits still dominate the preference. It reads no clock, future arrival,
accepted path, reference answer or later Target row count. Retirement and a
new prefill ensure a reused request/slot starts a fresh confirmation.

The proposer still obtains960 candidate IDs and scores61440 conditional
child entries per request (`H15 × Pool64 × Pool64`). Top32 is the sorted
output width per child stream, rather than the number of draft candidate
tokens. Selection accepts7 or15 non-root nodes; the root, C15 padding,
Target rows and initialized GDN storage are reported separately.


## Startup15 and the finite high-load variant

`continuous_c15_start15_pack64_v2` retains physical capacity15, horizon15, Pool64 and child TopK32. It starts each new request with15 non-root candidate nodes. Both fixed preferences share this startup rule: fixed7 means7 non-root nodes for later decode proposals, so its first actual tree still has15. A hard cap of7 is rejected for this variant; use a cap of15. The original v1 profile keeps its original startup7 and schema2 behavior.

The new schema3 policy defaults to15. It requests7 only after the same current proposal request/slot generations have been observed twice with at least5 requests, exact host sequence lengths and explicitly absent admission pressure. An ordinary waiting prefill does not block this decode rule. A newly prefilling request uses its independent startup15 rule, and existing resident publications remain unchanged. The original hard capacity check still controls every requested budget. Lowering a tree does not release its retained peak automatically.

A public collector plan selects this variant with the following fields, alongside the same complete model, input, resource and load declarations required above:

```json
{
  "lifecycle_profile": "continuous_c15_start15_pack64_v2",
  "storage_capacity": 15,
  "budgets": [7, 15],
  "fallback_budget": 15,
  "hard_budget_cap": 15,
  "online_policy": {
    "default_budget": 15,
    "small_budget": 7,
    "minimum_requests": 5,
    "minimum_observations": 2
  }
}
```

The collector creates and validates a fresh source-bound profile using both complete-cost fixed preferences. Whole-service timings qualify the actions; they do not become instantaneous request-count rewards. Run with the generated calibration profile, `--amtb ON --amtb-profile continuous_c15_start15_pack64_v2`; the public runner needs no private profile editor. Startup optimization is shared engineering, and dynamic benefit requires a separate complete-service comparison with the matching strong fixed references. This source addition alone does not establish NPU correctness or performance.
