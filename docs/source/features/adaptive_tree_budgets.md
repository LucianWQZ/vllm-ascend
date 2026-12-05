# Adaptive draft-tree budgets: experimental finite8 profile

AMTB adjusts the number of non-root candidates built by the native DFlash2
Best-first tree builder. It preserves the selector, candidate ordering, and
Target verification. This first integration explicitly serves isolated finite
cohorts of eight requests; it is not an unlimited-arrival serving policy.

## Scope and switch

The public switch is `additional_config.tree_spec_config.amtb`, default `OFF`.
`ON` requires `amtb_profile="finite8_15_32_v1"`, physical budget/capacity 48,
the Qwen3.8-27B Target with Qwen3.8-27B-DFlash2 in BF16, TP2, greedy, H15, Pool64,
eager execution, context2048, synchronous scheduling, no prefix caching,
and `max_num_seqs=8`. Unsupported configuration is rejected before activation.
Other checkpoints are not qualified. There is no automatic semantic classifier
or answer-dependent routing. Checkpoints are supplied by the caller, not shipped
with this repository.

All eight requests enter together. Complete prefills run in isolation, then
the batch drains naturally without replacement arrivals. Prefill proposals use
15 nodes. At each actual proposal, decode request count R>=5 selects 15;
R<=4 selects 32. The decision is frozen through construction and publication.
This R is host metadata for the current proposal, not a prediction of the next
Target batch. Root adds one verification/state row; capacity48 stores49 states.

Shared prefill isolation and common Top64 selection are used by every profiled
comparison arm. The ON allocator reserves each request's highest successfully
allocated budget, never shrinking live state on a later lower decision. It
requires eight initial requests and at most four owners of the larger budget.
Native request release and complete cohort retirement are checked before reuse.
A failure after mutation latches the instance; restart it rather than continuing
with an assumed native state. Midflight insertion/cancellation, Graph, and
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

## CSV transformation workload

Each independent request supplies one CSV table and asks for its columns in
reverse order, separated by literal pipes. For example, the data portion

```text
row_id,city,tier,action
0123456789ab,Oslo,core,create
abcdef012345,Paris,plus,update
```

has the exact expected output

```text
action|tier|city|row_id
create|core|Oslo|0123456789ab
update|plus|Paris|abcdef012345
```

The actual prompt includes precise formatting instructions and an unrelated
worked example; the generator retains its exact bytes. One finite batch has
eight tables with row counts [4,4,8,8,28,28,32,32], four short and four long.
Each row is data within a request. Row count is not R. No requests replenish a
finished slot. Output caps are256 for4/8-row tables and1024 for28/32-row tables.
The vocabulary, draw order, seeds, expected conversion, and cap checks are
published in `benchmarks/amtb/generate_columnmap.py`.

## Reproduction and current validation

From the repository root, these are real generator commands:

```bash
python benchmarks/amtb/generate_columnmap.py --self-test
python benchmarks/amtb/generate_columnmap.py --generate --mode reproduce-v36-held48 --output ./columnmap_v36
```

The explicit48-request layout reconstructs every old prompt, tokenizer input,
and dual reference conversion exactly in the CPU identity audit. New seed mode
is a same-family retest, not a reconstruction of those48 requests. No answers
are fed to the model. Use the same runner with role `OFF`, `ON`, `STATIC15`, or
`STATIC32`; actual device qualification of this new port is pending. Current
runner status is printed on default invocation; it must not be mistaken for a
successful model measurement. Model and draft paths are explicit user arguments.

```bash
python benchmarks/amtb/run_columnmap.py --role OFF --model ./target --draft ./draft --requests ./columnmap_v36/requests.json --batches ./columnmap_v36/batches.json --output ./off48 --run
```

Both TP workers expose a named status/drain RPC. The runner checks the actual
capacity, loaded source, budget publications, Target R/Query counters, native
retirement, and both worker-local device synchronizations. Logical budget,
physical capacity, and actual admitted request count are separate observations.

## Historical evidence, not measurements of this port

The frozen prototype used48 new requests in6 independent finite cohorts with
2 technical repetitions. Its complete hot clock included production prepare,
begin, generation, and retirement with both TP devices drained. Cold model
loading and compilation were separate. This is not a continuous online-arrival
throughput result.

| Configuration | Token/s | Relative to native48 |
|---|---:|---:|
| Native fixed48 nodes | 173.052 | baseline |
| Dynamic15 to32 nodes | 229.670 | +32.72% |
| Native fixed15 nodes | 230.733 | +33.33% |

Dynamic versus native15 was -0.46%; its interval crossed zero. Dynamic switching
has not demonstrated stable additional benefit over the best measured static
configuration. These figures select a candidate; they do not qualify this
newly integrated commit. Current-port results will be reported separately.

GSM8K uses separate question-only data adaptation and offline numeric grading.
Its natural finite8/BS1 migration and full-token equivalence are not yet
validated. CSV results do not establish general mathematical reasoning gains.
