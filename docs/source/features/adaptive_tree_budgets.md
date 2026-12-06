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
with this repository.

All eight requests enter together. Complete prefills run in isolation, then
the batch drains naturally without replacement arrivals. Prefill proposals use
15 nodes. At each actual proposal, decode request count R>=5 selects 15;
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

## Installation

First install the pinned public core and prerequisite plugin runtime described
in [the runtime documentation](tree_speculation.md). This feature also carries
a small, explicit companion patch for the pinned core's two scheduler control
leaves. Apply it to that core checkout before its normal editable installation:

```bash
git -C ../vllm-core apply --check "$PWD/patches/amtb/vllm-c410-prefill-isolation.patch"
git -C ../vllm-core apply "$PWD/patches/amtb/vllm-c410-prefill-isolation.patch"
(cd ../vllm-core && VLLM_TARGET_DEVICE=empty python -m pip install -e .)
```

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

The explicit 48-request layout reconstructs every old prompt, tokenizer input,
and dual reference conversion exactly in the CPU identity audit. New seed mode
is a same-family retest, not a reconstruction of those 48 requests. No answers
are fed to the model. Use the same runner with role `OFF`, `ON`, `STATIC15`, or
`STATIC32`. Bounded public OFF-to-ON-to-OFF smoke passed using fresh engines;
the four-arm calibration has completed with native fixed15 selected as the
static reference. Independent confirmation remains pending. No unfinished
confirmation gain is claimed. Current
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

The planned confirmation recipe is public; generating it alone does not
establish freshness or device qualification. Do not redraw a frozen population.
The commands show both available static baselines. For a three-arm confirmation,
run only the static role selected and frozen by prior calibration, not both:

```bash
python benchmarks/amtb/generate_columnmap.py --generate --cohorts 6 --seed 202612060100 --layout-seed 202612060200 --cohorts-per-service 2 --output ./columnmap_confirmation
python benchmarks/amtb/run_columnmap.py --role OFF --model ./target --draft ./draft --requests ./columnmap_confirmation/S00/requests.json --batches ./columnmap_confirmation/S00/batches.json --warmup-cohorts 2 --repeats 2 --output ./s00_off --run
python benchmarks/amtb/run_columnmap.py --role ON --model ./target --draft ./draft --requests ./columnmap_confirmation/S00/requests.json --batches ./columnmap_confirmation/S00/batches.json --warmup-cohorts 2 --repeats 2 --reference ./s00_off/results.json --output ./s00_on --run
python benchmarks/amtb/run_columnmap.py --role STATIC15 --model ./target --draft ./draft --requests ./columnmap_confirmation/S00/requests.json --batches ./columnmap_confirmation/S00/batches.json --warmup-cohorts 2 --repeats 2 --reference ./s00_off/results.json --output ./s00_static15 --run
python benchmarks/amtb/run_columnmap.py --role STATIC32 --model ./target --draft ./draft --requests ./columnmap_confirmation/S00/requests.json --batches ./columnmap_confirmation/S00/batches.json --warmup-cohorts 2 --repeats 2 --reference ./s00_off/results.json --output ./s00_static32 --run
```

Select two idle authorized chips as in the smoke example. Every command starts
a fresh engine. Repeat the selected three commands for `S01` and `S02`, with
fresh output names and these balanced role orders. Here `STATIC` means the
predeclared `STATIC15` or `STATIC32` role, not a new runner option:

| Service | Role order | Reference for subsequent roles |
|---|---|---|
| S00 | OFF, ON, STATIC | completed S00 OFF result |
| S01 | ON, STATIC, OFF | completed S01 ON result |
| S02 | STATIC, OFF, ON | completed S02 STATIC result |

Omit `--reference` for each service's first role; point the remaining commands
at that service's first completed result. Never reference another population.
Each engine warms on its two cohorts, then measures two technical repetitions
of those same 16 requests. They are three independently loaded service groups,
not six independent measured repetitions or new tasks from warmup. Three groups
give limited interval evidence. The same slicing option works in historical
reproduction mode, where the effective cohort count is six; those inputs remain
public historical regression data, never a new independent population.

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
configuration. These figures select a candidate; they do not qualify this
newly integrated commit. Current-port results will be reported separately.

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

Natural finite8 model migration is pending. BS1 requires its own qualified
profile and is not implemented by this eight-request runner. CSV evidence does
not establish general mathematical reasoning gains.
