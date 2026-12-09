# Tree budget calibration

Deployment calibration measures complete real services and writes a small
reusable policy; online selection does not sweep budgets. The reducer itself
runs no model. Current DFlash2 MegaTree uses H15/pool64/common Top64 and at
most eight proposal requests. Budgets exclude root and build directly B=N;
C+1 state slots are separate. C48 permits15/24/32/48 mechanically, C32 only
15/32, native C24 only24. Capabilities alone do not qualify dynamic consumption
or another model/backend.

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
export HCCL_OP_EXPANSION_MODE=AICPU_CacheDisable FLA_USE_FAST_OPS=0 OMP_NUM_THREADS=4
export HCCL_DETERMINISTIC=true LCCL_DETERMINISTIC=1 HCCL_BUFFSIZE=1024
unset HCCL_ALGO
```

The current common TP2 startup also verifies communication once before model
loading. These settings alone do not establish the earlier SDK failure's cause
or remedy. Keep every failure and identical settings/costs across roles;
a recorded setting change requires fresh calibration.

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

Omit `num_gpu_blocks` to start with native capacity planning. The first native
OFF48 engine starts without a pool override. The collector checks both workers'
real deployment identities and reads their actual common pool P. For this
backend the collector reserves two startup blocks by default, then supplies
P−2 to every following C48 candidate. The internal plan field
`native_pool_safety_blocks` accepts0..2; explicit `num_gpu_blocks` remains exact
and requires a zero margin. This small allowance is not a guarantee against
future memory changes; each worker still checks actual bytes. The reference establishes
capacity and the full-output contract; its services do not enter candidate
cost and progress samples. Each fixed candidate then measures real complete
service cost and output progress in the declared load bands.

An explicit positive `num_gpu_blocks` remains a deployment resource limit,
used unchanged by the reference and every candidate. Historical 2176 and 1500
are reproduction conditions, not product defaults. A native reference below 48
requires an explicit safe common pool: its narrower layout can naturally plan
more blocks than C48 candidates can hold. The separate cap24 plan below
therefore keeps reference24 and its explicit 1500-block limit.

Apply `patches/amtb/vllm-c410-calibration-pool-cap.patch` to the pinned core.
Every fresh worker still rejects a requested pool above its own profiled byte
capacity. A later startup may have less available memory than the reference;
collection stops and preserves that failure rather than resizing tensors,
silently reducing P, retrying a candidate or merging mismatched identities.
A revised explicit common limit requires a fresh bounded collection. The
state/profile `calibration_pool` records requested mode, requested/resolved P
and the actual native-reference raw path. Pool blocks are separate from N.

For the separately measured cap24 condition, save `calibration-plan-cap24.json` with
maxseq4/pool1500/reference24/hard-cap24/budgets[15,24]/fallback15/repeats1,
and loads at concurrency1/2/4 with proposal bands1/2/3–4. Preserve the model,
context2048 and runtime. OFF uses native C24; ON retains C48 backing with legal
N15/24. Supported reference/cap values are15/24/32/48. Candidates, fallback and
reference must be supported and no greater than cap; none are silently filtered.
Cap24 without explicit reference24 correctly rejects default OFF48.
Both actual resource conditions completed calibration; new inputs remain DEV.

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

Bounds include reference and isolated warmup:
`(bands * repeats + 1) * (candidates + 1)`. The main plan uses five model
loads/35 calls; second uses three/12. Timeout stops only registered child
sessions, preserves partial evidence and emits no ready profile. Every planned
service must complete; failures/unfinished candidates stay visible.

Output retains raw results/logs, `measurements.json`, `profile.json` and
`collection_state.json`. Service paths are `native_reference/service/raw_results.json`
and `fixed_N/service/raw_results.json`. Report cold/ready, warmup, hot service,
process, `calibration_wall_s` and `accelerator_chip_seconds` separately.
The latter is `2 * sum(run.process_wall_s)` for serial TP2 children, including
load through shutdown, not twice collector elapsed time. A matching profile
skips collection but still pays fresh serving startup/warmup.

Both actual worker identities, frozen inputs/arrivals, complete IDs/text/EOS,
CSV oracles, budget consumption and native retirement are checked. Nominal32
with decode fallback15 is a mixed run, not a pure32 cost sample; prefill15 and
skipped proposals remain measured work. ON binds physical C48 and customer cap;
OFF binds its true native reference. Model/source/runtime and quality contracts
must match. An explicit pool, or P resolved from native OFF48, means all
following candidates allocate that exact block count. Different native layouts
need not consume identical bytes per block.

## Native capacity and startup pool reuse

2176 is a common reproduction override, not a customer-wide default or whole
device capacity. Early native C48 starts returned2198–2199 blocks; exact
resource identities could not be merged, so the experiment pinned2176. The
exact22-block margin has no recorded derivation. Native24 has different layout;
equal block counts do not prove equal physical bytes.

The configured0.85 memory fraction is not the cache fraction after weights and
overhead. Separate physical memory, instance quota, native pool P, current free
F, live/retained/pending commitments and backend request demand. AMTB chooses
inside the native pool; native vLLM owns actual allocation and release.

The replay runner's startup-pool reuse passed18 CPU checks and a separate
[five-role device DEV](continuous_tree_budget.md#deployment-without-a-user-pool-override).
It preserves these rules:

| Caller input | Effective configuration |
| --- | --- |
| Explicit `--num-gpu-blocks` | Preserve the user's override for every role |
| ON/profile, pool omitted | Reuse that profile's bound pool with full identity/native-memory checks |
| Native OFF or Target-only AR, pool omitted | Retain native startup planning |

Profile-restored capacity is labelled as an override, not natural planning or
runtime physical expansion. An explicit pool that conflicts with the ON profile
still fails fresh-start identity validation; precedence never edits the profile.
Raw `state_pool_configuration.source` distinguishes explicit/profile/native,
while `args.num_gpu_blocks` retains the original user argument. Other limits
are not inferred: supply
matching maxseq/context/hard cap. The script defaults maxseq8 and passes it
explicitly to the engine; omission does not use native vLLM's unspecified
default. The explicit2176 recipe reproduces C1; it is not the deployment default.

## Completed calibration and current scope

These measurements used plugin `bf96667a8c8c9af9aa15e0eab0088ca9d2f00463`
and core `84a26fbf650a85227320158d42d4c376ebeb560a` after the reclaim RPC
inference-context repair. Older-source profiles are rejected. Each service uses
the same16 seen CSV requests and5423 counted output tokens before EOS. Actual
rendered input lengths are265–785; complete returned lengths79–606 include EOS.
Per-Target-step context was not recorded; context2048 is a deployment limit.

| Condition | maxseq / pool / cap | Preferred N by R band | Auto fixed N | Full outer call/s | Collector wall/s | TP2 capacity hours | Profile bytes |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| Earlier main,4/5 |8 /2176 /48|48/32/15|24|1963.531|1946.923|1.090851|7205|
| Second,4/5 |4 /1500 /24|24/24/24|24|908.583|892.248|0.504768|5081|
| Current main,8/9 |8 /2176 /48|32/32/15|32|1918.474|1901.791|1.065819|7207|

Each main completed30 measured services plus five warmups; second completed
nine plus three. Repeated main uses frozen same calibration inputs, not an
independent population. Outer call includes wrapper/shutdown; collector wall
already contains loading, warmup and services. Capacity hours are two chips
times outer duration, not measured utilization or energy.

Fresh current-main reuse on8/9 took296.161596s: constructor116.889295s,
isolated warmup10.696671s and125.370691s across four hot services. Per-worker
profile parsing took0.322800/0.271290ms within constructor, not added to it.
Second-condition reuse on8/9 took186.141252s; its collector was not repeated
there. Matching reuse,13 host identity/capability negatives and actual fresh
resource/source mismatch rejection passed before ready. This is same-backend
validation across conditions, not a second model/algorithm/device type.

Current calibration plus its separate reuse call totals2214.635591s
(1.230353106 chip-hours), excluding the gap. It is not a measured uninterrupted
deployment-ready interval. Earlier main/second reuse took325.403/223.564s,
with constructor149.285/147.604s and profile parsing0.257–0.284ms.
Calibration-plus-reuse sums were2288.935/1132.147s. Three successful collection
envelopes total4790.588550s (2.661438083 chip-hours), separate campaign cost.

A later native-capacity DEV collection at benchmark source
`1bd4fd577cbc4933ee4d60250e1d38b00f795884` completed five fresh engines,
30 measured services and five separate warmups. Its native OFF48 used no
override and resolved P2198; fixed N15/24/32/48 candidates then used explicit
common P2198 with C48. All five raw outputs passed the strict public reader.
The 24 candidate band/repetition records selected 32/32/15 using the same 2%
tolerance; the six native-reference services were excluded from selection.
Low/mid use the original 16 seen requests; high uses predeclared 32, with two
technical repeats. This is calibration DEV, not independent confirmation or
evidence that input count alone caused an action change.

That collector recorded 2129.745542s and 4256.596758 accelerator-chip-seconds,
with a 7591-byte profile.
Its canonical model collection exited 0; the outer continuation subsequently
failed during CPU metadata preparation. The failure is preserved and metadata
was repaired separately without rerunning models. These costs are separate
from C1's 1918.473995s collection. Fresh matching reuse at explicit P2198 and
the [six-role decode-policy DEV](continuous_tree_budget.md#resource-and-decode-policy-dev)
passed complete quality/retirement. It remains seen DEV: ON is faster than
matched fixed preference24 but slower than true native24 over those four loads.
A later five-role Closed8 DEV omitted the user pool flag throughout. Native
OFF48/15/24/32 planned P2198/2523/2489/2384; ON restored its profile-bound
P2198 and matched actual identity on both workers. All five strict readers
passed, qualifying that omitted-user-pool startup path. Its ON/OFF48 gain is
+31.440396%, while native24 is faster by the measured ON/native24 comparison
of −4.516021%. This is n=1 seen DEV, not independent confirmation. The profile
was reused without collection; all startup/warmup costs remain separate, and
complete command-to-ready time and physical backing bytes were not measured.
Those1bd tests do not establish a startup-margin effect or independent dynamic
advantage. The separate mechanism qualification below uses another profile.

At current1918.473995s collection cost, collection adds53.290944%/6.661368%/
2.220456% relative to1/8/24 hours of hot service. Serving startup is additional;
the complete COMMAND-to-ready interval was not timestamped. For equal work,
collection-only break-even is `ceil(calibration_s / (off_s - on_s))` when
off_s>on_s. It excludes startup differences and is not a measured deployment
break-even. Per-proposal selection latency was not isolated; all control stays
inside ON hot time.

Current-profile reuse passed full output/drain but did not install a reclaim
observer in one DEV trajectory; its extra coverage check stopped before
independent data generation. A separate same-pair regression with the earlier
genuinely calibrated48/32/15 profile exercised actual observer installation and
a healthy closed epoch. Its exact freed-block count is unknown. Mechanism
coverage does not replace the frozen32/32/15 candidate or establish its gain.
Independent six-sequence confirmation now establishes the complete ON/OFF gain
for the frozen main contract; native24 is significantly faster than full ON.
See the [four-role results](continuous_tree_budget.md#independent-service-confirmation).
This does not establish a globally optimal profile or a dynamic switching gain.

## Startup safety margin mechanism DEV

Source `9ca7b0fa437f993adc820d0c8786dcb5ed03e229`/core84 completed five fresh
engines,15 measured services and five separate warmups with one technical repeat.
The native reference planned2199 blocks; candidates and the profile used2197
after the two-block allowance. Collection cost1469.384363s/2936.381388 chip-seconds,
writing a7781-byte profile. Its independently generated low/mid/high rules are
48/48/24, rather than the earlier32/32/15. Different repeats, resources and
measurements mean this change cannot be attributed to the margin alone.

A fresh Closed8 ON omitted the user pool flag and restored P2197 on both TP
workers. Complete warm8 and seenDEV16 token IDs/text/EOS/finish, historical
publications, guards and both-worker retirement passed. Actual consumption
included15/24/48; three Target rounds consumed historical widths15 and24 together.
This qualifies the startup/transition mechanism, not an optimum or new performance
gain. There is no same-pool native performance control, gain or confidence interval.

The outer host continuation returned1 because its9ca reader checked an older1bd
raw result against the wrong checkout path. Original failure receipts remain.
CPU-only recovery used each checkout's own public reader and compared complete
warm and measured outputs in1.950175s; no model was retried and no raw timing was
changed. Server evidence is `FINAL_MECHANISM_QUALIFICATION_RECOVERED.json`.

## Select from retained measurements

Use correct representative requests before accepting customer traffic. Retain
every failed/different-work candidate; full output/EOS/state checks determine
eligibility, not answer-only accuracy. `actual_max_rows` is actual decode
proposal R, separate from Target R, external concurrency and maxseq.

The reducer prefers the smallest qualified N within the predeclared2% of best
complete-service throughput. It measures joint control/build/verify/commit/
delivery/drain cost. Cost-only data keep an explicitly supplied conservative
prior labelled `cost-only-conservative`. Static trajectories are not spliced
into claimed dynamic measurements; replay the complete selected policy.

```bash
python benchmarks/amtb/calibrate_budgets.py \
  --measurements collected-budget-measurements.json \
  --output new-budget-profile.json --max-samples 48 --relative-tolerance 0.02
```

Input contains `identity`, `storage_capacity`, `fallback_budget`, `bands` and
`measurements`; exact fields are in `calibration_profile.py`. `sample_id` binds
frozen input/repetition; `actual_budget=0` labels mixed decode. Output creation
preserves existing files and reloads the profile to check its identity.
Current main selects32/32/15 by R1/2–4/5–8 and automatic fixed32. Second selects
24 in all bands, a valid stable result. Native48 remains the product reference
despite actual Rmax4; it is not a qualified high-R calibration sample. True-native
fixed selection is a separate DEV comparison, not implied by this reducer.

## Startup reuse and online lookup

Profiles bind configured model/draft releases, backend/core source bytes,
device type/topology, TP/dtype, attention/execution mode, runtime versions,
resource limits and workload scope. Free pages and live retained/pending state
are runtime signals, not static identity. The startup inventory covers tree/
verifier/commit, scheduler/runner/attention dependencies and17 pinned core files.
Both FLA `fused_recurrent.py` and `op.py` are included; exact inventories are in
`runtime_profile.py`. Files are hashed once per worker; online lookup scans no files.

The seven configured communication/math/thread settings above distinguish unset
`default` from explicit `set:` values, including empty. Configured HCCL expansion
does not identify the actual SDK algorithm. Any recorded setting or production
byte change invalidates the profile.

`configured-model-sha256` covers configured path, explicit revision and HF
configuration, not full weight bytes. Use immutable validated model releases
and new versioned paths after a weight change. In-place replacement with the
same configuration is not detected. The runner accepts paths without revision
CLI; an embedding can provide validated target/draft revisions.

Workers validate after attention/resource initialization and before ready.
Mismatch rejects that fresh startup. A caller can then start a fresh OFF engine
or recalibrate offline; there is no mutated-state rollback or hot fallback.

Lookup reads cached rules and host R/context/waiting state. Prefill,
unknown/positive waiting-prefill count or uncovered state prefers15. The final
action is the largest measured feasible N no greater than that preference and
hard cap. Spare capacity alone never promotes beyond preference. Growth needs
two consistent queue-free observations with the same request IDs/generations;
reductions apply immediately. Missing feasible action returns `None`, with new
admission waiting safely while resident requests progress.

Logical downshift does not free retained wide state; acknowledged native
reclaim or request retirement does. Historical successful peaks stay separate.
CPU synthetic tests check these contracts; device lifecycle, reuse and gain
require their own evidence.
