# Batch uniform 25-token tree verification

This follow-up adds 25 to the existing FIA batching widths 16/33. With 24 non-root
nodes (N24), complete uniform rows can use the existing batched attention route.
C48 still reserves 49 root-including tree slots; changing N does not release C or
a retained peak. Eligibility still requires the qualified AMTB profile, eager
Target, no prefill, 1–8 complete contiguous rows, exact host boundaries and the
same resident mask view. Uniform 25-token rows previously used the general
path; mixed/partial rows keep their existing route. Online controller logic is
unchanged; this follow-up regenerated its deployment profile from new complete
calibration measurements. Tree ranking, accepted-path semantics, state layout
and quality checks are unchanged.
All roles use the same source/core/common fixes; native OFF keeps its native route.

This extends the existing A3/Qwen3.8-27B+DFlash2/BF16/TP2/greedy/eager MegaTree
CSV scope. It adds no backend, graph, hardware or natural-task qualification.
[PR3/C1](continuous_tree_budget.md#independent-service-confirmation) retains its
original measured-source identity; its gain and interval do not belong to this
follow-up. This follow-up's measured source is
`d628ccfe902024fd8c542c9e3182c39c34509972`.
GSM full-token equivalence remains unresolved and its gain is null.

The independent confirmation completed four units, one repeat, 16 fresh engines
and 32 measured services without failures. Each role/load completed 128 requests
and 43082 metered output tokens. Complete Closed8 is the frozen primary; complete
open service is secondary. Both use cap 8, common P2196 and the same 0/1 TP2 pair.
The native24 reference was selected on the 6/7 DEV group, followed by a profile
check on 0/1; four native budgets were not rescanned on 0/1.

| Configuration | Closed8 hot wall (s) / TPS | Open hot wall (s) / TPS | Closed8 request p95 range (s) | Open request p95 range (s) | Actual max Target R |
|---|---:|---:|---:|---:|---:|
| Native OFF48 | 163.469915 / 263.547 | 172.522494 / 249.718 | 15.243–16.669 | 29.252–31.968 | 4 |
| Full ON, calibrated 48/48/24 | 111.257002 / 387.230 | 124.023381 / 347.370 | 10.378–10.913 | 17.776–20.244 | 8 |
| Same implementation, constant preference24 | 110.147445 / 391.130 | 123.837548 / 347.891 | 10.278–10.991 | 17.419–20.598 | 8 |
| DEV-selected true native24 | 109.568454 / 393.197 | 120.295407 / 358.135 | 9.785–11.414 | 16.937–19.329 | 8 |

Wall/TPS pools complete work across the four units. Latency is arrival-to-request
completion; each range contains four observed unit p95 values, not a pooled p95.
All requests completed, with zero outstanding/unsubmitted requests and two-worker
native retirement. The measured post-client tail across all services was
0.001849–0.022733s and remains in hot wall. Queue-depth curves, asymptotic queue
stability and token ITL are unknown. No 20-second window or failure filtering is
used, and neither two loads nor request counts expand independent n.

| Full ON comparison | Primary pooled TPS gain | Primary paired geometric gain [t95 interval] | Open pooled TPS gain | Open paired geometric gain [t95 interval] |
|---|---:|---:|---:|---:|
| Native OFF48 | +46.930% | +46.960% [+41.628%, +52.492%] | +39.105% | +39.032% [+33.165%, +45.157%] |
| Constant preference24 | −0.997% | −1.040% [−4.224%, +2.251%] | −0.150% | −0.219% [−3.925%, +3.629%] |
| True native24 | −1.518% | −1.588% [−6.130%, +3.173%] | −3.006% | −3.086% [−7.034%, +1.028%] |

These descriptive paired-log t95 intervals use n 4/df 3. The combined-load
auxiliary pooled gains are +42.805%, −0.551% and −2.302% against the same three
controls. Corresponding geometric gains and intervals are +42.803%
[+38.060%, +47.709%], −0.598% [−3.667%, +2.570%] and −2.356%
[−5.826%, +1.242%]. The product ON/OFF gain is confirmed in this declared scope;
dynamic incremental advantage over the two competitive fixed references is not.

| Evidence status | Result |
|---|---|
| `continuous_lifecycle_correct` | True: new requests execute before old requests finish; join/reuse and both-worker retirement are checked. |
| `calibration_and_profile_reuse_validated` | True for the declared fresh profile, including the same-model local-SIO 6/7-to-0/1 short check. |
| `product_off_on_gain_confirmed` | True for complete Closed8 and the declared open stream versus native OFF48. |
| `dynamic_incremental_advantage_confirmed` | False: both competitive primary intervals cross zero. |
| `validated_backend_and_hardware_scope` | The MegaTree/A3/Qwen3.8+DFlash2/BF16/TP2/eager/greedy CSV scope above; no extra model or backend. |
| `delivery_ready_for_declared_scope` | Determined separately by the final [PR4 delivery record](https://github.com/LucianWQZ/vllm-ascend/pull/4), publication-source regression and checks. |

Across both loads, Full ON's actual decode proposals at N15/N24/N32/N48 were
550/379/0/303; proposal non-root request-nodes were 59610/65904/0/31920.
Historical Target consumption was 4104/2652/0/629 request rows, or
61560/63648/0/30192 non-root nodes. These separate ledgers are not time shares;
N0 additionally accounts for 256 root-only prefill rows. Bounded retained traces
link 59 non-prefill, zero-wait distinct preferences to real consumption, so the
policy difference executed. They do not reconstruct every decision or feasible
allocator state. Per-N execution seconds and pure controller seconds are unknown.
Compared with constant preference24, Closed8 used 12 fewer Target request rows
and four fewer forwards, but 5064 more consumed non-root nodes and 5052 more
actual queries; open used 29 fewer rows and two fewer forwards, but 9156 more
non-root nodes and 9127 more queries. These complete-work tradeoffs do not
identify the wall-time cause or convert node/query counts linearly into TPS.

Fresh calibration passed all five fresh engines: 30 complete measured services
and five warmups. Native capacity discovery returned P2198; the two-block startup
allowance gave candidate/profile P2196. The collector calibration timer measured
2143.587688s, recorded accelerator cost was 4284.184430 chip-seconds, and the
profile 7789 bytes. Its canonical start-to-exit was 2159.461906s; the
outside-timer difference is not segmented. Chip-seconds count two device
lifetimes per child instance. The collector interval includes all child loading,
warmup, measured work, cleanup and reduction.
Candidate measured hot wall of 1031.784338s is only one component of that total.
The native reference provides capacity/output qualification across different
pools, not a product performance comparison. Full command-to-ready remains
unknown; profile parsing time is not a ready-time measurement. These are new
calibration results for this follow-up, separate from PR3/C1 and its cost.
The fixed preference selected from complete qualifying calibration costs is N24.
Across four fresh engines per role, measured cold constructor segments sum to
650.895/620.538/623.602/627.110s for OFF48/Full ON/constant preference24/native24;
separate warmups sum to 52.543/45.328/45.696/44.929s. These sums are not a single
service-ready latency. For unit0's complete closed+open work, adding one fresh
collector-timed calibration gives an arithmetic ON total 2366.181s versus OFF
253.853s, including each own startup/warmup but excluding the calibration
work outside that timer. Dividing calibration by the observed 26.603s hot saving
gives 80.576 such cohorts; this is an amortization illustration, not a measured
joined deployment, long-run result or customer promise. A valid cached profile
reuses calibration; profile-load time alone is not full ready time.
N48's high-load output was correct, but its actual maximum R4 did not qualify
for the high R5–8 band. These two calibration repeats are not independent
confirmation or a comparison at identical actual R.

A second same-backend condition was separately calibrated at client cap 4,
P1500 and hard N cap 24, using legal N15/N24 candidates and native OFF24 as
reference. Its rules are 24/24/24 and its profile is 5421 bytes. The AMTB
candidates and fresh ON retain physical C48; only native OFF24 uses C24.
The hard N cap is not a storage-capacity or equal-byte claim. All three fresh
calibration instances and a fresh profile-reuse engine passed complete greedy
output, isolated warmup and both-worker retirement checks, with automatic live
reclaim retained. Identity/capability mismatch checks rejected incompatible
profiles in memory without loading negative-case models or changing the profile.
Collector calibration wall was 928.587982s, canonical start-to-exit 945.035260s
and recorded cost 1856.165640 chip-seconds; the outside-timer difference is
unsegmented. This validates same-backend recalibration and reuse across resource
conditions. Product/dynamic gains remain null for this seen-DEV condition,
with no independent performance confirmation or new backend qualification.

A separate P2197 development bracket ran the original source before and after
this follow-up, using C48, prefill15, fixed decode24, no profile and disabled
reclaim. It kept full outputs and query counts. Against the mean of the two
original-source walls,
TPS changed +2.242%/+2.448%/+6.703%/+3.877% for Closed1/4/8/open. This is a
technical DEV bracket with no independent interval; the n4 product comparison
above does not independently compare the code change against the old source.

Seen DEV used common P2196 and cap 8 on physical devices 6/7. Each point
completed the same 16 requests (5423 output tokens), plus eight warmups. All six
roles passed full-output/EOS/finish and two-worker retirement checks. One repeat
and four load points do not constitute independent confirmation.

| Seen DEV TPS | Native48 | Native15 | Native24 | Native32 | Full ON | Constant preference24 |
|---|---:|---:|---:|---:|---:|---:|
| Closed 1 | 78.894 | 70.703 | 71.937 | 75.273 | 76.593 | 72.452 |
| Closed 4 | 262.993 | 240.538 | 251.119 | 258.272 | 248.661 | 245.527 |
| Closed 8 | 268.017 | 351.079 | 362.471 | 316.657 | 363.630 | 359.439 |
| Open frozen stream | 247.508 | 311.829 | 321.993 | 278.059 | 316.123 | 323.412 |

Native24 was selected by minimum complete Closed8 wall on this DEV group;
the calibration independently selected preference24. Full ON was slower than
Native48 at Closed1/4 and slower than both 24 references on the open stream.
The complete four-load mixture gives ON +5.472% over Native48, +3.292% over
Native24 and +3.298% over the matched preference control, with no independent CI.
The two 24 arms differ in physical C24/C48 and lifecycle/prefill behavior, so
their difference cannot be assigned entirely to controller overhead.

Full ON actually published decode budgets N15/N24/N48 in 81/63/574 proposals;
N32 was unused. These counts are not execution-time shares. The policy recorded
47 waiting-rule changes, 34 upshift holds and two capacity fallbacks. The open
stream remained slower than the constant-preference control despite 106 versus
107 Target forwards; this summary does not isolate a kernel or waiting-rule
cause. Independent evaluation runs all four roles on the same 0/1 group after a
short profile-reuse check; the native choice came from the 6/7 DEV group.

Publication must preserve the 54 runtime files used for these measurements.
Consult the PR delivery record for the final head and actual results of its
three-fresh-engine functional regression, local checks and remote CI. That source
verification does not remeasure n4 or transfer PR3/C1's confidence interval.

## Reproduce from a clean checkout

Use the [pinned dependencies and TP2 launch environment](continuous_tree_budget.md#dependencies-and-scope)
and [bounded calibration](adaptive_tree_budget_calibration.md). Run all model
commands serially on the same available pair. Here 48 is the declared native
default and hard cap; it does not replace another customer's actual setting.
The runner fixes synchronous/eager, Top64/H15, context 2048, no prefix cache and
0.85 memory utilization. Its request cap 8 is explicit, not vLLM's unset default.

```bash
set -euo pipefail
PYTHON=python
MODEL=/path/to/Qwen3.8-27B
DRAFT=/path/to/Qwen3.8-27B-DFlash2
OUT=execution-confirmation-new
mkdir "$OUT"
"$PYTHON" benchmarks/amtb/generate_columnmap.py --generate --cohorts 4 \
  --seed 20261209103200 --layout-seed 202612090032 --output "$OUT/cal-high32"
"$PYTHON" - "$OUT" "$MODEL" "$DRAFT" <<'PY'
import hashlib, json, random, sys
from pathlib import Path
sys.path.insert(0, "benchmarks/amtb")
import generate_columnmap as g
root = Path(sys.argv[1]).resolve()
def frozen_rows(base, counts, order, prefix):
    rows = []
    for i, count in enumerate(counts):
        rng, items = random.Random(base+i), []
        for _ in range(count):
            city, tier, action = rng.choice(g.CITIES), rng.choice(g.TIERS), rng.choice(g.ACTIONS)
            items.append((format(rng.getrandbits(48), "012x"), city, tier, action))
        text = g.PREFIX + "\n".join(",".join(item) for item in items)
        assert g.expected_csv(text) == g.expected_split(text)
        rows.append(dict(group=f"{prefix}_TASK_{i:04d}",
            batch=f"{prefix}_SOURCE_COHORT_{i//8:03d}", position=i%8,
            seed=base+i, amtb_scene=g.SCENE, scenario=g.SCENE,
            source_row_count=count, kind="short_task" if count in (4,8) else "long_task",
            inference_template_family="ascii_routing_column_permutation_v1",
            prompt_version="ascii_routing_pipe_example_proposal_v1", text=text,
            prompt_sha256=g.sha(text), sampling=dict(temperature=0, max_tokens=g.CAPS[count])))
    return g.encoded([rows[i] for i in order])
low = frozen_rows(202612071000, [32,32,4,28,4,28,8,8,8,8,28,4,28,4,32,32],
                  [7,9,5,6,14,10,12,8,1,2,13,15,4,11,0,3], "DEV_MEASURED")
warm = frozen_rows(202612079000, [8,4,28,8,32,28,4,32], [6,7,4,3,1,5,2,0], "DEV_WARMUP")
assert hashlib.sha256(low).hexdigest() == "9e78f9e5e48376075d472f3aa8c354b02af541ddf34a471432c59af0e3ee7148"
assert hashlib.sha256(warm).hexdigest() == "9b125adba9bbeacf125e204aabc072042d84463ecfe55ac117298a65cdac8376"
dev = root / "dev"
dev.mkdir()
for name, data in (("requests.json", low), ("warmup_requests.json", warm)):
    with (dev / name).open("xb") as f:
        f.write(data)
high = root / "cal-high32/requests.json"
assert hashlib.sha256(high.read_bytes()).hexdigest() == "6cd7a030a88a0bd9e313431ca4f5621aed24ae00162b3418683f0cf5cbf19465"
p = dict(backend="megatree", model=sys.argv[2], draft=sys.argv[3], context=2048,
         max_num_seqs=8, budgets=[15,24,32,48], fallback_budget=15,
         reference_budget=48, hard_budget_cap=48, live_reclaim=True,
         native_pool_safety_blocks=2, repeats=2, warmup_requests=8, service_timeout=600,
         qualification="HISTORICAL_B_CAL_INPUT_REPLAY_NOT_NEW_HELD")
p["loads"] = [dict(band=dict(name=name, min_rows=lo, max_rows=hi, max_context=2048),
    concurrency=hi, requests=str(high if name == "high" else dev / "requests.json"))
    for name, lo, hi in (("low",1,1), ("mid",2,4), ("high",5,8))]
with (root / "calibration-plan.json").open("x") as f:
    json.dump(p, f, indent=2)
with (dev / "load_plan_closed_m8.json").open("xb") as f:
    f.write(g.encoded([dict(label="DEV_FROZEN_HIGH_C8", requests="requests.json", concurrency=8)]))
PY
"$PYTHON" benchmarks/amtb/collect_budget_calibration.py --run \
  --plan "$OUT/calibration-plan.json" --output "$OUT/cal" \
  --max-seconds 2400 --max-model-loads 5 --max-services 35
"$PYTHON" benchmarks/amtb/examples/make_execution_confirmation.py \
  --output "$OUT/inputs" --generate
```

Omitting `--generate` prints a plan without creating output. `--repo` defaults
to the example's own checkout, so generation also works from another directory.
It reproduces the frozen four units: 32 measured plus 8 separate warmups each,
using public generators and two independent CSV oracles; 24 payload hashes match
the frozen input set. Reusing these seeds reproduces historical inputs, not a
new held-out population. The load plan is full 32 Closed8 then the same absolute
open stable/burst/recovery arrivals, with no window cutoff or failure filtering.
Calibration uses the original frozen low/mid 16 and high 32 inputs. The low16
layout and order above are explicit historical data; their original layout and
shuffle seeds are unknown. Each fresh calibration engine warms on the first
eight low16 tasks, then runs two repeats of each band. Native DEV below uses
the same low16 measured tasks and the separately frozen warmup8, matching the
historical selection population. A fresh run may select a different policy; source, resources
and profile are revalidated rather than forcing historical results or hashes.

Derive a constant decode preference from complete calibration costs, choosing
the smallest measured candidate within the recorded 2% tolerance. Preserve all
non-rule metadata, including pool/identity, fallback, waiting and reclaim behavior.
Capacity constraints and hysteresis can select a smaller legal budget, and the
waiting-prefill rule is retained. This arm does not force every proposal or
historical pending tree to use the preference.
This is an auxiliary control, not a claim of a universally optimal fixed size.

```bash
"$PYTHON" - "$OUT" <<'PY'
import copy, hashlib, json, sys
from pathlib import Path
sys.path[:0] = ["benchmarks/amtb", "benchmarks/amtb/examples"]
import collect_budget_calibration as collector
from make_continuous_confirmation import fixed_reference
root = Path(sys.argv[1])
source = (root / "cal/profile.json").read_bytes()
p = json.loads(source)
m = collector.reduction.calibration_module()
caps = m.tree_backend("megatree").capabilities(p["capabilities"]["storage_capacity"])
m.BudgetProfile.from_dict(p, p["identity"], caps)
n = fixed_reference(p, 48)
q = copy.deepcopy(p)
for rule in q["rules"]:
    assert rule["band"]["max_waiting_prefills"] == 0
    rule["budget"] = n
q["control_derivation"] = dict(source_profile_sha256=hashlib.sha256(source).hexdigest(),
                               budget=n, method="complete-calibration fixed_reference")
m.BudgetProfile.from_dict(q, p["identity"], caps)
with (root / "fixed-profile.json").open("x") as f:
    json.dump(q, f, indent=2)
(root / "pool.txt").write_text(str(p["identity"]["resource_limits"]["num_blocks"]))
print("calibration-selected constant decode preference:", n)
PY
POOL=$(cat "$OUT/pool.txt")
common=(--model "$MODEL" --draft "$DRAFT" --max-num-seqs 8 --context 2048
        --num-gpu-blocks "$POOL" --repeats 1 --timeout 180)
for n in 48 15 24 32; do
  "$PYTHON" benchmarks/amtb/run_continuous.py --run "${common[@]}"     --amtb OFF --native-budget "$n" --load-plan "$OUT/dev/load_plan_closed_m8.json"     --warmup-file "$OUT/dev/warmup_requests.json" --warmup-requests 8     --output "$OUT/native-dev-$n"
done
"$PYTHON" - "$OUT" <<'PY'
import sys
from pathlib import Path
sys.path.insert(0, "benchmarks/amtb")
import compare_continuous as public
root = Path(sys.argv[1])
arms = {n: public.load_arm(root / f"native-dev-{n}/raw_results.json", "OFF", None, {})
        for n in (15, 24, 32, 48)}
first = arms[15]
for arm in arms.values():
    assert arm["warm_signature"] == first["warm_signature"]
    assert {k: v[2] for k, v in arm["services"].items()} == {k: v[2] for k, v in first["services"].items()}
best = min(arms, key=lambda n: (sum(v[1]["complete_hot_wall_s"] for v in arms[n]["services"].values()), n))
(root / "native-best.txt").write_text(str(best))
print("native DEV minimum complete wall:", best)
PY
NATIVE_BEST=$(cat "$OUT/native-best.txt")
```

This is the minimal reproducible native C8 selection. The full historical
six-role DEV also ran low, mid and open loads, plus Full ON and the
constant-preference control; the loop above does not repeat that entire study.

The native reference first discovers a safe pool; candidates use its recorded
startup allowance. Every role below uses the resulting common P and each worker
still checks memory. Equal block counts are not a claim of equal backing bytes.
No runtime physical pool resize occurs. Freeze both selections before n4;
never select a budget on these confirmation requests. Each engine serves both
loads, and each unit rotates the same four roles to balance their positions.
The constant-preference profile keeps C48 and automatic lifecycle/reclaim; use no
`--fixed-budget` override, which represents a different ablation.

```bash
roles=(off48 on fixed native_best)
for u in 0 1 2 3; do
  unit=$(printf '%s/inputs/unit_%02d' "$OUT" "$u")
  for j in 0 1 2 3; do
    role=${roles[$(((u+j)%4))]}
    case "$role" in
      off48) mode=(--amtb OFF --native-budget 48) ;;
      on) mode=(--amtb ON --native-budget 48 --hard-budget-cap 48 --live-reclaim --calibration-profile "$OUT/cal/profile.json") ;;
      fixed) mode=(--amtb ON --native-budget 48 --hard-budget-cap 48 --live-reclaim --calibration-profile "$OUT/fixed-profile.json") ;;
      native_best) mode=(--amtb OFF --native-budget "$NATIVE_BEST") ;;
    esac
    "$PYTHON" benchmarks/amtb/run_continuous.py --run "${common[@]}" "${mode[@]}"       --load-plan "$unit/load_plan_full_set.json" --warmup-file "$unit/warmup_requests.json"       --warmup-requests 8 --output "$OUT/u${u}_${role}"
  done
done
refs=(); on_results=(); fixed=(); best=()
for u in 0 1 2 3; do
  refs+=("$OUT/u${u}_off48/raw_results.json"); on_results+=("$OUT/u${u}_on/raw_results.json")
  fixed+=("$OUT/u${u}_fixed/raw_results.json"); best+=("$OUT/u${u}_native_best/raw_results.json")
done
"$PYTHON" benchmarks/amtb/compare_continuous.py --reference "${refs[@]}" --candidate "${on_results[@]}" --output "$OUT/off-on.json"
"$PYTHON" benchmarks/amtb/compare_continuous.py --reference "${best[@]}" --candidate "${on_results[@]}" --output "$OUT/best-on.json"
"$PYTHON" benchmarks/amtb/compare_continuous.py --reference "${refs[@]}" --candidate "${fixed[@]}" --output "$OUT/off-fixed.json"
```

These readers recheck complete tokens/text/EOS/finish, offered requests, actual
budgets, native/two-worker retirement and client latency. All failed arms stay
in the record. The public CLI's `independent_n` and CI remain null deliberately;
its closed-loop primary totals and open full-service bands are distinct.
For the same-implementation ON/ON comparison, after all three strict reports pass:

```bash
"$PYTHON" - "$OUT" <<'PY'
import sys
from pathlib import Path
sys.path.insert(0, "benchmarks/amtb")
import compare_continuous as public
root = Path(sys.argv[1])
for u in range(4):
    a, b = [public.load_arm(root / f"u{u}_{r}/raw_results.json", "ON", None, {}) for r in ("fixed", "on")]
    assert a["warm_signature"] == b["warm_signature"] and a["services"].keys() == b["services"].keys()
    for key in a["services"]:
        sa, ma, ia = a["services"][key]
        sb, mb, ib = b["services"][key]
        assert ia == ib
        print(u, key, ma["token_per_s"], mb["token_per_s"])
PY
```

For each comparison and load, take exactly four independent unit ratios:
`x_i = log(TPS_candidate_i / TPS_reference_i)`. Report geometric gain
`100*(exp(mean(x))-1)` and the preregistered t interval
`100*(exp(mean(x) ± 3.182446305284263*stdev(x)/sqrt(4))-1)`, df 3.
For combined services, first sum tokens/wall within each unit; do not promote
eight services to n 8. Open costs include arrival gaps, not saturated capacity.
Report calibration wall/chip-time/profile bytes, constructor-ready and warmup
separately from hot service; full command-to-ready requires its own actual clock.
The frozen dynamic-advantage gate requires both primary Closed8 paired interval
lower bounds above zero: Full ON versus the calibration-selected constant
preference and versus the DEV-selected true native fixed arm. Different policy
preferences must also be published and consumed in real decode. Winning only
against the matched control, identical rules, or exercising only the shared
fallback leaves this status false. Product ON/OFF gain is assessed independently.
Keep lifecycle, profile reuse, product gain, dynamic incremental advantage,
validated scope and delivery readiness as separate evidence statuses.
