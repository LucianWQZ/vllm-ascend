# Common numerical reference for finite GSM regressions

The optional `target_numerics` mode
`qwen3_5_fixed64_ba16_norm16_qs1_ref_v5` gives the qualified BF16 Qwen3.5
Target a common execution rule for tree decoding and ordinary greedy decoding.
The application default remains `native`. The earlier
`qwen3_5_all_target_fixed16_qs1_dense_attention_ref_v4` mode remains available
as a separate numerical version.

The reference addresses observed differences when the same semantic query is
evaluated beside different numbers of tree queries. It has substantial costs.
Finite regression results do not establish invariance for arbitrary requests,
models, SDKs, or hardware. The supported configuration is eager execution, two
tensor-parallel workers, the 64-layer, width-5120 Qwen3.5 Target, and BF16 ND
weights. Loading rejects unsupported configurations and inventories actual sites.

The common rule is:

| Component | v5 | Earlier v4 |
| --- | --- | --- |
| 48 GDN BA projections, actual shape 48 by 5120 | Fixed 16 rows | Fixed 16 rows |
| Other 256 Target decoder matrices | Fixed 64 rows | Fixed 16 rows |
| Target output head and all calls through its drafter alias | Fixed 64 rows | Fixed 16 rows |
| Target residual-present fused-add RMS normalization | Fixed 16 rows | Fixed 16 rows |
| Full attention | One-query dense BSND, ordered valid keys | Same |

The first normalization without a residual retains its ordinary path. Tree
queries use their ancestor mask; prefill queries use their causal prefix.
Physical page lookup, outer KV writes, and transfer fences remain in the
attention backend. A CPU mask snapshot and visible-index cache belong to one
forward's metadata and do not persist across requests or steps. There is no
new NPU attention-plan cache. The drafter decoder, embeddings, vision, GDN
state operations, and TP reductions retain their existing implementations.

The small BA projections retain 16 rows because the actual 64-row primitive
failed a row-permutation check. The selected matrix primitives were checked
on both TP workers for M=1/16/25/33/49/98/200, moved semantic rows, and both
sides of a tile boundary. These are finite operator checks, not a universal
floating-point guarantee. The installation checks all 305 matrix sites, the
129 marked normalization sites, and 16 full-attention sites before warmup.

Padding, copies, gather, host reads, synchronization, and SDK calls all belong
to the mode's cost. All corresponding target-only, fixed-tree, and AMTB roles
must use the same numerical version in a performance comparison. v5 changes
some complete greedy outputs relative to v4 and native; neither an ON output
nor an official answer is selected as a numerical truth. The independent
Target-only implementation is checked under the same declared rule. Earlier
native-arithmetic performance results remain separate results.

## Reproduce complete outputs

Use the pinned vLLM companion and this Ascend checkout in the matching Ascend
environment. Supply official GSM8K training JSONL, target and draft weights,
and a new task-owned output directory. The reader sends only the question
through the common chat template, with thinking disabled.

```bash
ASCEND_RT_VISIBLE_DEVICES=0,1 python benchmarks/amtb/reproduce_gsm_numerics.py \
  --model /path/to/target --draft /path/to/draft \
  --gsm-jsonl /path/to/gsm8k/train.jsonl \
  --target-numerics qwen3_5_fixed64_ba16_norm16_qs1_ref_v5 \
  --selector native --output /path/to/task/new-regression --run
```

Omit `--run` to inspect the plan without importing the model runtime. The
default rows are the known regression and negative-control rows 6145 and 1710,
with a uniform 1536-token limit. With `--selector native`, the fixed tree roles
use 32 and 48 non-root candidates per request and their actual native child
candidate settings. The default controlled selector instead uses common Top64.
Each role uses its own safe memory planner unless an explicit `--pool` is
supplied. These distinct layouts are recorded, not described as a same-pool
performance pair. The third role is true Target-only decoding with no drafter.

The output records input hashes, actual bindings on both workers, actual
resource geometry, complete prompt and generated IDs, text, EOS and finish
fields, retirement, and shutdown. Every complete-output field must match.
Official answers are not used by this check. Functional wall times are not
paired service performance measurements.

The idle-only named `common_numerics_status` RPC observes already-loaded
methods. It never installs a numerical implementation or reads model tensors
back to the host. Target-only and tree status RPCs expose request ownership
for dual-worker retirement checks.

## Continuous natural requests

Prepare question-only requests with `gsm8k_adapter.py`, using a uniform template
and token limit. Use `run_continuous.py` with the same model, draft, requests,
warmup file and numerical mode:

```bash
ASCEND_RT_VISIBLE_DEVICES=0,1 python benchmarks/amtb/run_continuous.py \
  --model /path/to/target --draft /path/to/draft \
  --requests /path/to/dev12.json --warmup-file /path/to/warm8.json \
  --target-numerics qwen3_5_fixed64_ba16_norm16_qs1_ref_v5 \
  --amtb OFF --native-budget 24 --native-selector native \
  --concurrency 8 --max-num-seqs 8 --output /path/to/task/new-service --run
```

Here 24 means 24 non-root candidate nodes per request. To run the independent
ordinary greedy reference, replace the native-budget/selector arguments with
`--target-only`; it loads no drafter. The engine remains alive while requests
finish, retire, and are replaced. Before warmup, the driver observes and
validates actual numerical bindings on both workers.

The driver records cold loading, warmup and complete hot wall separately,
complete outputs, the actual native memory plan and dual-worker retirement.
Mathematical accuracy is scored offline. Common wrong answers remain in the
service and its denominator. Truncation or any token divergence fails quality.

The v5 development checks passed rows 1710/6145 across native32, native48 and
true Target-only (204 and 364 complete IDs respectively), and a separate
12-request natural closed8 service plus eight warmup requests across native24
and true Target-only (4678 hot and 2193 warm IDs). Both workers retired cleanly,
with new requests joining while old requests remained alive. The offline
mathematical score was 10/12, descriptive development data with common errors
retained. These checks used overlapping functional jobs and establish no
performance gain. v5's old/new output boundary is explicit; no v4 performance
or accuracy result is transferred to it.

CPU tests check matrix binding and row shapes, mixed tree/prefill visibility,
physical page routing, causal prefixes, observational status, and retirement.
Actual SDK arithmetic, further budgets/selectors, fresh natural requests and
continuous performance still require their own TP2 runs. Each changed source
or numerical mode needs fresh calibration and independent confirmation.

## Bounded physical-page copies

For padded BF16 ND NPU KV pages, the common reference now gathers only the
ordered, consumed page-table prefix with the existing strided-page copy kernel.
This avoids a full-pool contiguous temporary inside NPU `index_select`. The
page IDs, duplicates, valid token prefix and downstream one-query SDK arithmetic
are preserved. Consumed page IDs must be valid physical blocks, as required by
the caller's metadata contract. CPU, contiguous ND and BNSD caches retain the
existing lookup path. No attention arithmetic or KV write/transfer rule changes.

Each lookup still pays for its selected-page output allocation and gather launch;
there is no persistent scratch or page-result cache. Profiling the earlier helper
found 32 padded-cache AsStrided operations per Target window, totaling about
143 ms in each of four observed windows. This observation motivated the copy
change and is not a measured speedup for it. Cold compilation, copies, launch
costs and synchronization remain part of the common reference's cost. All
Target-only, fixed-tree and AMTB roles must use this helper revision and fresh
calibration together; its benefit is shared common execution work.

The page-copy regression passed 86 finite TP2 operator cases, including ordered
duplicates, storage offsets, varied padded strides, BF16 payload bits, and
contiguous/BNSD fallback. A fresh native24 service passed six complete hot
requests (including 6145/1710) and two warm requests against the frozen same-v5
true Target-only outputs: 1782 hot and 525 warm output IDs, all six output
fields, terminal EOS and dual-worker retirement. Two CPU dispatch tests and the
four existing attention tests also passed. These checks do not qualify other
budgets, independent HELD requests or service performance for this helper.
Use the continuous command above with the same numerical mode and shared
helper to reproduce generation; a separate fresh Target-only run supplies the
reference. Earlier v5 evidence belongs to its original source revision.

## Batched one-query attention candidate

The separate optional mode
`qwen3_5_fixed64_ba16_norm16_q1b16kv128_v6` retains v5's projection,
normalization, visibility and state rules. It batches up to 16 semantic
queries from one request into the same fixed physical BSND shape. Each
physical lane still has query length one. Its ordered visible keys are
gathered into a physical KV length rounded to a multiple of 128. That
length depends only on the query's own visible prefix, including its tree
ancestors; another request or a wider tree cannot select its KV bucket.
The supported bound is 2097 valid KV rows and a 2176-row physical bucket,
covering the existing 2048-token context and temporary 48-node tree.

Unused lanes contain a zero query and a legal one-key prefix. Only real
lanes are scattered into verifier rows. `actual_seq_lengths_kv` limits
each lane to its valid ordered keys; padded keys are never visible.
Causal prefill batches are streamed so that the host does not retain all
quadratic prefix lists. There is no persistent attention-plan or output
cache. Page lookup, outer cache writes, state commit and transfer fences
remain in their existing owners. Every gather, allocation, SDK call and
scatter remains inside the service wall.

The common worker conservatively subtracts an additional 128 MiB per worker
from the actual available KV-memory budget before cache planning for this
mode. Target-only and every fixed or dynamic tree role pay the same amount.
This is available workspace, not an unused persistent tensor allocation.
It may overlap memory already observed by startup profiling; that deliberate
extra conservatism is retained. Additional selector memory remains a separate
cost. The total configured memory fraction remains 0.85 in the reproducer.
`common_numerics_status` reports the actual shared workspace deduction.

To reproduce, use the commands above with
`--target-numerics qwen3_5_fixed64_ba16_norm16_q1b16kv128_v6` and a fresh
output directory. The pinned companion for the finite validation is vLLM
`84a26fbf650a85227320158d42d4c376ebeb560a`; the model, draft and official
GSM inputs are supplied by the operator. The original v4/v5 modes and
the default `native` path remain available.

Finite Ascend checks covered both actual TP operands, 66 cases and 666
position/shape comparisons, including local M=16/25/33/49, request counts
1/2/8 and KV bucket boundaries through 2097. All observed BF16 attention
words matched v5. The production minimal regression then passed rows
1710/6145 across native32, native48 and a fresh Target-only reference:
204 and 364 complete output IDs, with every output field and both-worker
retirement matching. That limited old/new output bridge is not permission
to reuse an old calibration profile or a performance percentage.

These functional checks do not establish a service speedup. Batching was
slower on the long-KV single-group primitive test. Fresh continuous natural
qualification, full service measurements and fixed-budget comparisons are
reported separately when available. CPU tests exercise actual packing,
mixed tree/prefill visibility, request isolation, dummy exclusion, bounded
prefix streaming and memory deduction with an SDK spy; they do not run
Ascend arithmetic.

## Optional fixed16 common reference and two-family BMM execution

`qwen3_5_fixed16_norm16_q1b16kv128_v7` selects fixed 16-row decoder
projections and output-head calls. It retains v6's 16-row normalization and
per-request batched one-query attention with 128-row KV buckets. The supported
configuration remains the supported Qwen3.5 implementation geometry, BF16 ND
weights, TP2 and eager execution; unsupported configurations fail validation.
The default numerical mode remains `native`. Existing v6 selection is unchanged.

The separate opt-in `target_linear_execution=bmm16_two_families_v1` requires
v7. It batches canonical 16-row tiles for the two decoder weight shapes
`(48, 5120)` and `(5120, 3072)` when the flattened input has 32 through 128
rows and no bias. Other row counts and biased calls retain the fixed-row path.
Binding requires exactly 112 eligible decoder matrices; the other 192 decoder
matrices and the output head retain fixed16 execution. This is a common Target
execution option shared by Target-only, fixed-tree and AMTB roles.

For the benchmark entry points, select both options explicitly:

```bash
python benchmarks/amtb/run_continuous.py \
  --model "$TARGET_MODEL" --draft "$DRAFT_MODEL" \
  --requests "$REQUESTS_JSON" --warmup-file "$WARMUP_JSON" \
  --warmup-requests 2 \
  --target-numerics qwen3_5_fixed16_norm16_q1b16kv128_v7 \
  --target-linear-execution bmm16_two_families_v1 \
  --amtb OFF --native-budget 15 --native-selector native \
  --concurrency 4 --max-num-seqs 4 --output "$FRESH_OUTPUT" --run
```

Supply fresh output paths, the supported model and draft, compatible request
JSON (two warmup requests in this example), a writable log directory and an
operator-selected TP2 device pair. Use an environment that loads this source
revision and its matching core dependency. The request files carry their
output caps. Use a separate invocation with `--target-only --amtb OFF` and a
fresh output directory for the same-mode Target-only reference. The benchmark
reproducer also accepts these two options. Direct engine construction uses
`additional_config` keys `target_numerics` and `target_linear_execution` with
the same values. Omitting `--run` produces the continuous-run plan.

The v7 mode pays the same additional 128 MiB per-worker deduction before KV
planning as v6. Padding, allocation, BMM launches, page gathers and retirement
remain charged to the complete service. No cross-request attention plan,
controller, history selector or A/B performance result is introduced here.
Changing the linear primitive requires new complete-output and lifecycle
qualification on the actual source revision; donor-source checks do not supply
that qualification. Compare all six output fields, terminal EOS and both TP
workers' retirement against a fresh same-mode Target-only reference. This
option alone establishes no service speedup or AMTB gain.
