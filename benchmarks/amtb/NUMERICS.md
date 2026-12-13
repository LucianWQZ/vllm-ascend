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
