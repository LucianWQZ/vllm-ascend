# Adaptive draft-tree budgets: experimental finite8 profile

AMTB adjusts the number of non-root candidates built by the native DFlash2
Best-first tree builder. It preserves the selector, candidate ordering, and
Target verification. This first integration explicitly serves isolated finite
cohorts of eight requests; it is not an unlimited-arrival serving policy.

## Scope and switch

The public switch is `additional_config.tree_spec_config.amtb`, default `OFF`.
`ON` requires `amtb_profile="finite8_15_32_v1"`, physical budget/capacity 48,
the Qwen3.8-27B Target with Qwen3.8-27B-DFlash2 in BF16, TP2, greedy, H15, Pool64,
eager execution, context 2048, synchronous scheduling, no prefix caching,
Mamba cache mode `none`, ReplaySSM disabled, and `max_num_seqs=8`. The pinned
core’s Ascend align/ReplaySSM context modes are explicitly rejected; they are
not qualified by this profile. Unsupported configuration is rejected before activation.
Other checkpoints are not qualified. There is no automatic semantic classifier
or answer-dependent routing. Checkpoints are supplied by the caller, not shipped
with this repository. The [current-source CSV96 confirmation](#current-source-csv96-confirmation)
measured the complete product path; earlier a877 CSV48 and prototype results
remain separately identified below.

The client enqueues all eight requests together; actual native Target R can be
smaller. Each complete prefill runs in isolation; the finite request set drains
naturally without replacement arrivals. ON prefill proposals use
15 nodes. At each actual ON proposal, decode request count R>=5 selects 15;
R<=4 selects 32. The decision is frozen through construction and publication.
This R is host metadata for the current proposal, not a prediction of the next
Target batch. Root adds one verification/state row; capacity 48 stores 49 states.

Shared prefill isolation and common Top64 selection are used by every profiled
comparison arm. The ON allocator reserves each request's highest successfully
allocated budget, never shrinking live state on a later lower decision. It
requires eight initial requests and at most four owners of the larger budget.
Native request release and complete cohort retirement are checked before reuse.
The initial controller also requires all eight prefills to finish before any
request retires. A one-token cap or EOS during that admission phase is outside
this prototype's supported lifecycle and fails closed. The declared CSV
conversion workload has longer, input-checkable expected outputs; this does
not imply arbitrary text requests are qualified. A failure after mutation
latches the instance; restart it rather than continuing with an assumed
native state. Midflight insertion/cancellation, Graph, and
unbounded arrivals are outside the declared initial scope. To return to OFF48,
start a fresh default-OFF native instance; this does not promise an in-place
capacity conversion or recovery from a failed worker.

The external finite8 submission is not a promise of eight actual Target rows.
All comparison arms use `max_num_seqs=8`, a 2048-token scheduling/context limit,
`gpu_memory_utilization=0.85`, and the same enqueue/drain protocol. The native
KV allocator still decides admission from actual free blocks and headroom.
After an unsuccessful complete-prefill admission, the common scheduler can
advance the resident decode set before admitting another request. ON's
request-local reservation can retain 16 narrow GDN states instead of native
C48's 49 while preserving the physical C48 layout. Each successful request
peak remains allocated until native release; lowering a later logical budget
does not reclaim live peak state.

The ON helper validates all fifteen native cache groups and stock conservation,
`B = 1 + free + held`, with an actual typed-pool lower bound of 2025 blocks.
This is not a token count, memory size, or fixed actual pool size: the conservative
wide-owner bound is `10*49 + 4*3 + 1*4 = 506` blocks, and `1 + 4*506 = 2025`
includes the null block. First growth requires all eight requests admitted and
at most four live owners. At most four distinct owners may grow during a cohort;
retired owners cannot reenter and new requests cannot join. These checks,
retained peaks, budget publications and native admission jointly affect the
execution path. The measured ON/OFF gain cannot be described solely as fewer
verification nodes per round or isolated dynamic-policy benefit.

## Installation

First install the pinned public core and prerequisite plugin runtime described
in [the runtime documentation](tree_speculation.md). This feature also carries
a small, explicit companion patch for the pinned core's two scheduler control
leaves. Apply it to that core checkout before its normal editable installation:

```bash
git -C ../vllm-core apply --check "$PWD/patches/amtb/vllm-c410-prefill-isolation.patch"
git -C ../vllm-core apply "$PWD/patches/amtb/vllm-c410-prefill-isolation.patch"
(cd ../vllm-core && VLLM_TARGET_DEVICE=empty python -m pip install --no-deps --no-build-isolation -e .)
```

These installation flags require the preinstalled tested dependency stack;
see the runtime guide's [build-environment distinction](tree_speculation.md#install-the-pinned-core).
They are not a shortcut for installing dependencies into an empty virtualenv.
Rebuild the selected prerequisite/feature checkout with normal custom kernels
enabled and the pinned public Catlass dependency. No experiment-local native
binary links or old private runtime directory are needed.

The two opt-in flags let the custom tree scheduler admit one complete prefill
or decode the resident set without admitting a replacement. Without the flags,
upstream scheduling is unchanged. Profile initialization checks that the loaded
core really contains these leaves. The companion patch can be removed when the
upstream scheduler offers equivalent admission hooks. It is not fetched from a
private experiment directory.

### Optional compiler temporary directories on NFS

The Ascend Triton compiler loads callback libraries from its temporary directory.
On NFS, an open library can leave a `.nfs` file and cause native cleanup to fail
with `ENOTEMPTY`. For a caller-owned temporary directory on this filesystem, the
repository includes an explicit, inherited Python startup hook:

```bash
export AMTB_NFS_COMPILER_TASK_ROOT="$PWD/amtb-runs"
mkdir -p "$AMTB_NFS_COMPILER_TASK_ROOT"
export TMPDIR="$(mktemp -d "$AMTB_NFS_COMPILER_TASK_ROOT/compiler.XXXXXXXX")"
export AMTB_NFS_COMPILER_TEMP_DIR="$TMPDIR"
export PYTHONPATH="$PWD/benchmarks/amtb/bootstrap${PYTHONPATH:+:$PYTHONPATH}"
```

Apply the same environment to every comparison arm before starting Python.
The hook changes only the compiler's local `tempfile` reference. It defers
cleanup only after `ENOTEMPTY` with at most 64 remaining regular `.nfs` files,
or resolves a bounded empty-directory metadata race. Other cleanup and compiler
errors propagate. It changes no compiler arithmetic, global `tempfile`, or
installed SDK file, and performs no background deletion. The temporary directory
must be an exact, strict descendant of the declared task root. Use a fresh
caller-owned directory and ordinary Python startup; `-I`, `-E`, or `-S` disable
this explicit hook. Without `AMTB_NFS_COMPILER_TEMP_DIR` it does not import the
backend. Its SDK-free checks are:

```bash
python3 -I -S -B benchmarks/amtb/bootstrap/test_compiler_temp.py
```

## CSV transformation workload

Each independent request supplies one CSV table and asks for its columns in
reverse order, separated by literal pipes. For example, the first four-row
table in the published historical reconstruction contains

```text
row_id,city,tier,action
d97997c82d11,Osaka,Pro,Close
d25001a944dd,Doha,Elite,Ship
4f3c7de03a65,Tokyo,Elite,Create
3312278081b6,Sydney,Plus,Review
```

has the exact expected output

```text
action|tier|city|row_id
Close|Pro|Osaka|d97997c82d11
Ship|Elite|Doha|d25001a944dd
Create|Elite|Tokyo|4f3c7de03a65
Review|Plus|Sydney|3312278081b6
```

The actual prompt includes precise formatting instructions and an unrelated
worked example; the generator retains its exact bytes. One finite batch has
eight tables with row counts [4,4,8,8,28,28,32,32], four short and four long.
Each row is data within a request. Row count is not R. No requests replenish a
finished slot. Output caps are 256 for 4/8-row tables and 1024 for 28/32-row tables.
The vocabulary, draw order, seeds, expected conversion, and cap checks are
published in `benchmarks/amtb/generate_columnmap.py`.

## Reproduction and current validation

From the repository root, these are real generator commands:

```bash
python benchmarks/amtb/generate_columnmap.py --self-test
python benchmarks/amtb/generate_columnmap.py --generate --mode reproduce-v36-held48 --output ./columnmap_v36
```

The explicit 48-request layout reconstructs all 48 old prompt strings, input
token-ID arrays and dual reference conversions in the recorded
[CPU identity audit](../../../benchmarks/amtb/fixtures/CPU_OLD48_IDENTITY_AUDIT.json).
Token identity is conditional on its tokenizer and chat-template hashes.
Public group aliases intentionally differ from the historical ones; this is not
identity of the complete request files, internal IDs or model outputs. The
layout's `cpu_identity_receipt` is a historical label, not a runtime dependency.
The audit records the historical generator/layout content hashes; their Git
commits were not recorded and remain null. Later edits do not inherit a new
CPU or model qualification from that receipt.

The exact mode uses both the original per-request seeds and frozen row plan.
Using the seeds with the default public layout matched only 37/48 old prompts
in the audit. New seed mode is a same-family retest, not a reconstruction of
those 48 requests. The exposed historical 48 inputs are regression data, not a
new independent confirmation. No answers are fed to the model. Use the same
runner with role `OFF`, `ON`, `STATIC15`, `STATIC24`, or
`STATIC32`. Bounded public OFF-to-ON-to-OFF smoke passed using fresh engines.
Earlier a877 calibration selected native fixed15 for CSV48; the current ee8
five-arm development calibration selected native fixed24 before the new CSV96
draw. Both confirmations and their distinct sources are reported below. Current
runner status is printed on default invocation; it must not be mistaken for a
successful model measurement. Model and draft paths are explicit user arguments.

```bash
python benchmarks/amtb/run_columnmap.py --role OFF --model ./target --draft ./draft --requests ./columnmap_v36/requests.json --batches ./columnmap_v36/batches.json --output ./off48 --run
```

For a small smoke run, generate one new, explicitly developmental cohort and
use the same backend with one warmup and one measured pass. Select two idle,
authorized NPU chips through the standard runtime device setting first:

```bash
export ASCEND_RT_VISIBLE_DEVICES=0,1
python benchmarks/amtb/generate_columnmap.py --generate --cohorts 1 --seed 12345 --layout-seed 67890 --output ./columnmap_smoke
python benchmarks/amtb/run_columnmap.py --role OFF --model ./target --draft ./draft --requests ./columnmap_smoke/requests.json --batches ./columnmap_smoke/batches.json --warmup-cohorts 1 --repeats 1 --output ./smoke_off48 --run
python benchmarks/amtb/run_columnmap.py --role ON --model ./target --draft ./draft --requests ./columnmap_smoke/requests.json --batches ./columnmap_smoke/batches.json --warmup-cohorts 1 --repeats 1 --reference ./smoke_off48/results.json --output ./smoke_on --run
```

The formal reconstruction command above uses six historical cohorts and the
runner's default two technical repetitions; run each role in a fresh engine,
with the same files and warmup count. Balance role order in complete repeated
runs. `--reference` checks full output IDs, text, and finish against a completed
matched-input role. It is not an answer shortcut. Historical inputs are now
regression data, not a new independent confirmation population.

### Separate independently loaded services

Use `--cohorts-per-service 2` to slice one complete six-cohort draw into three
ordered 16-request services. The option must be a positive integer dividing
the cohort count. It adds `S00`, `S01`, and `S02`, each with its own
`requests.json`, `batches.json`, and `oracles.json`. Every prompt, group, seed,
cap, Oracle, and batch ID is retained without renaming or another RNG draw.
Concatenating the slices reproduces the three full root files exactly. The
root files and `metadata.json` are identical with and without this option for
the same generator revision. Its existing generator self-hash still identifies
the actual revision. Without the option, output behavior is unchanged.

The completed confirmation recipe is public. Replaying its now-published seeds
is regression/reproduction data, not another fresh confirmation. Generating it
alone does not establish device qualification. Do not redraw a frozen population.
The selected static reference is `STATIC15`; `STATIC32` remains available for
separate calibration, not an extra role in this three-arm recipe:

```bash
python benchmarks/amtb/generate_columnmap.py --generate --cohorts 6 --seed 202612060100 --layout-seed 202612060200 --cohorts-per-service 2 --output ./columnmap_confirmation
python benchmarks/amtb/run_columnmap.py --role OFF --model ./target --draft ./draft --requests ./columnmap_confirmation/S00/requests.json --batches ./columnmap_confirmation/S00/batches.json --warmup-cohorts 2 --repeats 2 --output ./s00_off --run
python benchmarks/amtb/run_columnmap.py --role ON --model ./target --draft ./draft --requests ./columnmap_confirmation/S00/requests.json --batches ./columnmap_confirmation/S00/batches.json --warmup-cohorts 2 --repeats 2 --reference ./s00_off/results.json --output ./s00_on --run
python benchmarks/amtb/run_columnmap.py --role STATIC15 --model ./target --draft ./draft --requests ./columnmap_confirmation/S00/requests.json --batches ./columnmap_confirmation/S00/batches.json --warmup-cohorts 2 --repeats 2 --reference ./s00_off/results.json --output ./s00_static15 --run
```

Select two idle authorized chips as in the smoke example. Every command starts
a fresh engine. Repeat the selected three commands for `S01` and `S02`, with
fresh output names and these balanced role orders:

| Service | Role order | Reference for subsequent roles |
|---|---|---|
| S00 | OFF, ON, STATIC15 | completed S00 OFF result |
| S01 | ON, STATIC15, OFF | completed S01 ON result |
| S02 | STATIC15, OFF, ON | completed S02 STATIC15 result |

Omit `--reference` for each service's first role; point the remaining commands
at that service's first completed result. Never reference another population.
Each engine warms on its two cohorts, then measures two technical repetitions
of those same 16 requests. They are three independently loaded service groups,
not six independent measured repetitions or new tasks from warmup. Three groups
give limited interval evidence. The same slicing option works in historical
reproduction mode, where the effective cohort count is six; those inputs remain
public historical regression data, never a new independent population.

For the same fixed six-cohort recipe in one command, the small wrapper invokes
the existing generator once and the existing runner nine times in that order:

```bash
python benchmarks/amtb/run_csv_confirmation.py --model ./target --draft ./draft --output ./csv48_reproduction --run
```

The wrapper also accepts `--seed` and `--layout-seed`. Their defaults are
`202612060100` and `202612060200`, preserving the published CSV48 recipe.
Different seeds create a same-family retest. Freeze both seeds before evaluating
a new population; changing them does not reconstruct the historical V36 inputs.

Omit `--run` to print the complete plan without creating files or starting child
processes. `--self-test` checks the real child parsers and mocked sequencing
without a model. An actual run requires a fresh output directory and two idle,
authorized chips selected through the same environment as above. The wrapper
uses one deterministic population for all roles, gives every job a fresh engine,
and stops at the first failed child without retry or resampling. It does not
perform independent result review, infer confidence intervals, or declare a
published population fresh again. A partial run is retained for diagnosis;
the wrapper never overwrites or resumes it automatically.

After all nine producer-qualified children complete, the wrapper writes
`summary.json` with each role's pooled hot wall, visible tokens and TPS, plus
the three matched service effects. Recompute the same accounting from existing
results without starting a model:

```bash
python benchmarks/amtb/run_csv_confirmation.py --summarize --output ./csv48_reproduction
```

The output is explicitly `ACCOUNTING_ONLY`, with
`independent_comparison="REQUIRED"`. It checks recorded producer flags and
identities/matched token work; it does not independently requalify raw outputs,
Oracles or retirement, infer confidence intervals, or declare success. The three
independently loaded service groups give n=3; their technical repetitions are
not additional independent observations.

The primary current-run metric is the complete hot finite-service wall after
warmup: request preparation, enqueue/resume, all generation, each cohort's
required retirement checks, and both TP drains are inside it. A loaded engine
serves multiple fully drained cohorts. Cold model initialization, one-time
source audit, deployment preparation, and offline grading/export are reported
separately. These clocks differ from the old four-stage prototype clock and
must not inherit its percentage. No per-request completion timestamps are
invented: the current runner reports the client delivery bound available from
its batch API.

Both TP workers expose a named status/drain RPC. The runner checks the actual
capacity, loaded source, budget publications, Target R/Query counters, native
retirement, and both worker-local device synchronizations. Logical budget,
physical capacity, and actual admitted request count are separate observations.

### Six-service recipe for the current CSV96 confirmation

Public integration source `ee8de81bbf7ea0e44c54c6b94c31f2d3df8b5a1f` adds
shared execution improvements equally to all roles; ON remains the 15-to-32
C48 profile. Its complete five-arm development run passed all 240 returns on
16 already seen requests and two technical repeats. ON/OFF was +31.568647%
TPS, while ON was 1.438599% lower in TPS than the best measured native STATIC24.
Those development values are not an independent confirmation or a measurement
of a877. Source, common execution configuration, profile, static reference,
population and complete-hot metric were frozen before the independent CSV96
draw. All eighteen jobs and the independent full-quality review subsequently
completed; the [CSV96 result](#current-source-csv96-confirmation) is separate
from that development selection.

The actual wrapper parser accepts `--services 6 --static-budget 24`. With the
new frozen seeds, one complete population draw creates twelve cohorts and
slices them into six 16-request services; it never redraws between roles:

```bash
export ASCEND_RT_VISIBLE_DEVICES=0,1 CUDA_VISIBLE_DEVICES=0,1
python benchmarks/amtb/run_csv_confirmation.py --model ./target --draft ./draft --services 6 --static-budget 24 --seed 2026120609001 --layout-seed 2026120609002 --output ./csv96_reproduction --run
```

Select two authorized idle chips for your own run. This command uses the public
Python environment and checkpoints supplied by the caller, without an internal
launcher or task deadline. Each of eighteen sequential children loads a fresh
engine, warms on two full cohorts, then measures both cohorts twice. Role order
is OFF/ON/STATIC24, ON/STATIC24/OFF, STATIC24/OFF/ON, repeated over S00 through S05.
All roles use the same source, common profile and service inputs. There are
96 distinct tasks, six independent service groups and 864 warm/measured returns;
technical repetitions do not increase independent n.

The main clock remains the complete measured hot service, including production
prepare, enqueue/control/generation, cohort retirement and both TP drains.
Warmup, cold initialization, deployment preparation and offline work remain
separate. Required lifecycle checks stay inside production timing. The public
recipe does not claim an in-place ON-to-OFF restore, arbitrary arrivals, native
per-request finish times or general GSM8K support. Early EOS before all prefills
still fails closed. Replaying published seeds is reproduction data, not a fresh
independent confirmation; changing source after exposure requires new validation.

Without `--run` the same command only prints its plan. Accounting of the complete
existing eighteen results is also public and starts no models:

```bash
python benchmarks/amtb/run_csv_confirmation.py --summarize --services 6 --static-budget 24 --output ./csv96_reproduction
```

Its `ACCOUNTING_ONLY` summary assumes producer-qualified results and reports
pooled wall/tokens/TPS and all six service effects. It does not replace independent
raw/Oracle/state/source qualification or declare a statistical success. The
earlier a877 CSV48 evidence below and historical V36 result remain separate.

## Current-source CSV96 confirmation

Measured source `ee8de81bbf7ea0e44c54c6b94c31f2d3df8b5a1f` uses the
documented pinned core/companion patch and common execution changes equally
across OFF, ON and the selected true native STATIC24. OFF and ON keep physical
C48/49 root-inclusive states; STATIC24 uses native C24/25. Static24 was selected
on the separate seen16 five-arm development run before drawing this population.
This is not a post-hoc choice on the confirmation data.

All **96 new requests** were retained: twelve finite8 cohorts, split into
**six independently loaded 16-request service groups**, two technical repetitions
per role, and eighteen fresh-engine jobs in balanced order. All **864 returns**
(288 warm, 576 measured) passed full input/output IDs, text, exact CSV conversion,
EOS/finish, H15 and actual budget consumption, source/profile, native retirement and both-TP
drain before costs were compared. Technical repeats do not increase independent n.

| Role | Pooled measured hot wall/s | Visible token/s | Actual Target Rmax |
|---|---:|---:|---:|
| OFF, C48 | 270.592433420 | 239.718455 | 4 |
| Native STATIC24, C24 | 219.813063230 | 295.096202 | 8 |
| ON, C48, proposal budgets 15/32 | 218.500628000 | 296.868712 | 8 |

Each role produced **64,866 measured visible tokens**. ON/OFF pooled TPS was
**+23.8406%**; complete hot wall decreased **19.2510%**, computed as
`1 - 218.5006280001253 / 270.5924334197771`. All six matched service effects
were positive. ON/STATIC24 pooled TPS was **+0.6007%**, with five positive
service effects and one negative effect. These data confirm the declared
OFF-to-ON product comparison, but **do not confirm stable additional dynamic
benefit over native STATIC24** and do not establish equivalence.

The descriptive paired log-ratio Student-t summaries use n=6 and df=5:

| Reference | Geometric mean service TPS gain | Descriptive log-t interval |
|---|---:|---:|
| OFF48 | +23.4937% | [+14.1346%, +33.6202%] |
| Native STATIC24 | +0.6078% | [-0.4524%, +1.6792%] |

These intervals assume independent service groups and approximately normal
paired log ratios, with only six groups. They are descriptive and are **not
confidence intervals for the different pooled-TPS estimand**. Neither the two
technical repeats nor the 96 requests/864 returns add independent service n.
The static interval crosses zero; no stable win or equivalence is inferred.

The public [eighteen-row results CSV](../../../benchmarks/amtb/results/csv_finite8_ee8de81.csv)
retains every service-role observation at original numeric precision: complete
measured hot wall, visible tokens/TPS, cold initialization, deployment preparation,
and worst measured batch-delivery upper bound. The cold/deployment ranges and
largest delivery bounds across the six jobs per role are:

| Role | Cold initialization range/s | Deployment preparation range/s | Worst batch-delivery bound/s |
|---|---:|---:|---:|
| OFF48 | 147.138857–158.989575 | 14.059569–14.538762 | 12.878368 |
| Native STATIC24 | 149.835367–161.065409 | 13.980464–14.524205 | 9.675537 |
| ON | 148.287627–159.272314 | 13.925341–14.568152 | 9.651862 |

Hot timing includes production preparation/render, enqueue/resume, control and
generation, required cohort retirement and both TP drains. Warm service, cold
initialization/compilation, deployment and offline audit/validation/export are
separate; nested clock sums do not manufacture a complete wall. Delivery bounds
are client batch observations, not native individual finish latency or p99.
Ordered Target/request-commit mapping, numeric preemptions and a separate fallback
count were not emitted and are not inferred from retirement.

The following totals cover both measured repetitions across all six services.
Both TP replicas agreed; count rank0 once rather than summing ranks. All Target
forwards include 192 prefills per role, so the totals are not all decode rounds.

| Role | Target forwards including prefill | Logical Query = physical Query |
|---|---:|---:|
| OFF48 | 1,732 | 354,358 |
| Native STATIC24 | 1,402 | 235,740 |
| ON | 1,402 | 239,254 |

The emitted logical/physical Query totals are equal; internal kernel padding
was not separately emitted. ON's actual per-request consumed budgets were
N15×2,476 and N32×3,006, with 96 adjacent request-local 15→32 observations.
Those observations are not independent samples or an ordered Target ledger.
The proposal histogram's `1/15=192` entries are isolated prefills, not R1 decode.
Actual Target R4 versus R8 and different Query work demonstrate why the product
comparison combines policy, retained reservations/admission and current-width
execution. All common execution improvements were the same across roles; none
of the 23.8406% is assigned exclusively to dynamic policy or a single kernel.

<a id="current-source-csv48-confirmation"></a>

## Earlier a877 CSV48 confirmation

Feature commit `a87779c0e853c65b9c6e6a1e5fc418d45e73c3ca` completed the
declared CSV confirmation with prerequisite
`6358b29475307edc3a25d85f5a05a9cc43aadf73`, pinned core
`c410543d9ffff03f5f6c4a8c0ae1d3ad082c4a15`, and its documented companion
patch. The common profile, prefill isolation, and Top64 path were the same in
all arms. OFF and ON both used physical C48/49 root-inclusive states; native
STATIC15 used C15/16 states. This is a system comparison, not an isolated
attribution of improvement to dynamic switching.

All 48 newly drawn requests were retained: six finite8 cohorts, split into
three independently loaded 16-request service groups on the same TP2 pair.
Each role warmed on its two cohorts and measured two technical repetitions.
All nine fresh-engine jobs and **432 returns** passed complete input/output ID,
text, CSV task, terminal EOS, finish, native retirement, and both-TP drain checks
before costs were compared. There were 144 warm and 288 measured returns;
repetitions are not additional distinct tasks or independent service samples.

| Role | Pooled measured hot wall/s | Visible token/s | Actual Target Rmax |
|---|---:|---:|---:|
| OFF, C48 | 201.785435 | 160.160 | 4 |
| Native STATIC15, C15 | 138.049428 | 234.105 | 8 |
| ON, C48, proposal budgets 15/32 | 151.708898 | 213.026 | 8 |

Every role produced 32,318 measured visible tokens. ON/OFF pooled TPS improved
**33.0083%**, while ON was **9.0037% slower than native STATIC15**; both
directions held separately in all three service groups. Native STATIC15 is the
best measured static reference. These data do not establish additional benefit
from dynamic switching over that reference or generalize to arbitrary arrivals.
The independent unit is the complete loaded service, so n=3, not six technical
repetitions or 48 task-level timing samples. Descriptive paired log-ratio
intervals use df=2 under strong assumptions and have a different estimand from
pooled TPS; this small experiment is not a broad stability claim.

The public [nine-row results CSV](../../../benchmarks/amtb/results/csv_finite8_a877.csv)
retains every service-role observation at its original numeric precision:
T1/T2 and complete hot walls, warm/cold/deployment/audit clocks, visible tokens,
worst batch delivery bound, actual Target R, logical/physical Query rows,
prefill/decode forward counts, proposal R/budget histograms, and draft/accept
totals. Rows are service-role accounting units, not request observations.
Target counters include measured prefills; the two TP ranks agree and are
counted once. No per-R duration is inferred from a histogram.

For OFF/STATIC15/ON respectively, the three-job cold sums were
463.030906/461.154935/463.558024 s and deployment preparation sums were
43.764144/43.787029/44.443095 s. The worst observed measured batch delivery
bounds were 19.066711/11.915967/13.002031 s. These bounds are not native
per-request finish latency or p99. Cold, deployment, audit, and validation
clocks are separate from the complete hot primary; nested clocks must not be
added to manufacture an entry wall. Numeric native preemptions and ordered
Target frame traces were not emitted; retirement is not a substitute for a
numeric preemption observation. Recovery here means native retirement and
both-TP drain before engine shutdown, not a live ON-to-OFF state conversion.

The source supplement identifying these nine rows has SHA-256
`696bad1c906708413bb62e1c53347184c4054e22d34694b0f574dc63ee1f1459`;
the independent complete report has SHA-256
`e10ceabb968dd839febbaa69ff3de18589e0749407017f4a08cdfb31550430ae`.
The small public table contains no internal paths, model outputs, or raw logs.
This documentation/recipe follow-up does not rerun the measured implementation.

## Historical evidence, not measurements of this port

The frozen prototype used 48 new requests in 6 independent finite cohorts with
2 technical repetitions. Its complete hot clock included production prepare,
begin, generation, and retirement with both TP devices drained. Cold model
loading and compilation were separate. This is not a continuous online-arrival
throughput result.

| Configuration | Token/s | Relative to native 48 |
|---|---:|---:|
| Native fixed 48 nodes | 173.052 | baseline |
| Dynamic 15 to 32 nodes | 229.670 | +32.72% |
| Native fixed 15 nodes | 230.733 | +33.33% |

Dynamic versus native 15 was -0.46%; its interval crossed zero. Dynamic switching
has not demonstrated stable additional benefit over the best measured static
configuration. These historical figures selected a candidate; they do not
qualify the current port. The current-source confirmation above is separate.

Input reconstruction and model correctness are separate checks. The frozen
model report records exact task success for all 48 historical requests on
all four arms, including every warm and measured return; no failed task was
removed from that comparison. Earlier development did retain failures,
including one comma/pipe formatting error in 16 CSV warmup returns and a
Python task answered incorrectly by every compared arm. Those different
development populations are outside this frozen CSV confirmation. Their
failures do not qualify or invalidate new-port outputs, which need their own
checks.

## GSM8K migration: research, not yet device-qualified

The same finite8 execution constraints can carry question-only requests;
GSM8K is explicitly identified as a separate workload, without CSV metadata.
The adapter validates the official file hash, excludes previously prepared
question IDs, and freezes 16 training questions with seed 20261205 before any
model results. Each question is one request; batch order is random and fixed,
with natural EOS and no replenishment. Questions alone enter the prompt;
answers remain in a separate file read only after generation and raw export.

```bash
git clone https://github.com/openai/grade-school-math.git
git -C grade-school-math checkout 3101c7d5072418e28b9008a6636bde82a006892c
python benchmarks/amtb/gsm8k_adapter.py --self-test
python benchmarks/amtb/gsm8k_adapter.py --prepare --train ./grade-school-math/grade_school_math/data/train.jsonl --exclude-official-ids benchmarks/amtb/gsm8k_known_official_ids.json --seed 20261205 --output ./gsm8k_dev16
python benchmarks/amtb/run_columnmap.py --run --workload gsm8k-natural --role OFF --model ./target --draft ./draft --requests ./gsm8k_dev16/requests.json --batches ./gsm8k_dev16/batches.json --oracles ./gsm8k_dev16/oracles.json --warmup-cohorts 2 --repeats 2 --output ./gsm8k_off48
```

Repeat with `--role ON`, `STATIC32`, and `STATIC15`, distinct output paths,
and `--reference ./gsm8k_off48/results.json`. All use the same question-only
chat template with thinking disabled, greedy decoding, and a 512-token cap.
The official training and test hashes, sampling rule, and numeric extraction
are in the adapter. This small training subset is developmental; it is not a
full official GSM8K score or an independent held-out claim. The conservative
exclusion list covers known prepared populations, not every possible prior use.

Strict full-token/EOS/finish equality and numeric answer accuracy are separate.
Shared math errors and extraction failures stay in the results; they are not
removed to improve performance. Normal exceptions after model construction
preserve all returned outputs in `raw_results.json` before task or cross-role
validation. Cold initialization failure or a forced process kill cannot
promise a complete raw export. A failed run is not a qualified speed result.

The first native OFF device attempt completed production and retirement/drain,
but 2/16 questions hit cap 512 in each of WARM/T1/T2: six `length` finishes
failed the strict EOS qualification gate. Subsequent arms made zero calls.
All 16 questions were retained in local research source
`0bec9274aff54eeb66f164568c3e2d4481cb92d9` for uniform cap1536, without changing
prompts, seeds, or policy. OFF completed naturally; STATIC15/STATIC32/ON each
truncated the same question and also differed from OFF in full-token outputs.
That matrix has no qualified speed comparison. This benchmark-only migration
admits explicit uniform caps512/1024/1536; the public default remains512 and CSV
caps are unchanged. [The GSM8K research recipe](amtb_gsm8k_research.md) gives the
fixed official source, minimal exclusion record, actual commands and retained
negative outcomes. Those local studies do not qualify the current ee8 source;
its separately planned question-only four-arm validation is still pending.
Shared mathematical errors remain permissible in the separate task score when
implementation equality passes; truncation is a distinct lifecycle failure.
GSM research does not block the qualified bounded CSV scope. BS1 requires its
own qualified profile and is not implemented by this eight-request runner.
CSV evidence does not establish general mathematical reasoning gains.
