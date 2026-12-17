# Fixed-budget request-local node selection

The default in `run_nodes.py` is OFF with 15 valid non-root candidates per
request (N15). The root takes a separate slot. Switch to ON at that budget to
use `history_pair15_v1`. Physical capacity stays at 15, with 16 state slots
including the root. Required ancestors consume candidate slots. There is no
online change of budget, admission reservation or live reclaim.

## What changes when enabled

At admission, count repeated token triples in the prompt. A prompt with at
least 128 tokens and eight repeat occurrences qualifies for a request-local
successor index. The index is immutable during generation. Lookups use the
committed prefix, current root and candidate ancestors. A two-token key can
identify a unique continuation. For repeated keys the selector checks longer
suffixes from five to three tokens and declines ambiguous continuations.
The table belongs to one request and slot generation. Retirement releases
ownership and a new indexed owner overwrites the table before use.

### Guarded lookup hints for local edits

This revision of ON loads `tokenizer.json` from the configured local tokenizer
directory at initialization. A missing or incompatible file fails startup.
OFF does not require this extra loader. In a supported deployment, use
`--amtb OFF --budget 15` to return to native selection.

For prompts that qualify for indexing, `bounded_suffix_guarded_v1` looks
for a unique longer word ending in an earlier word with the same surrounding
punctuation. If the earlier word recurs later, the selector can index a
private copy with those later occurrences replaced. This is a guess about
future text. It can be wrong, especially outside local renaming tasks.

The prompt must round-trip through the tokenizer. Growth is limited to 2048
characters and the resulting index input must contain 1 to 2047 tokens.
The added-token IDs and spans must agree after accounting for the edits.
When the checks reject a guess, indexing uses the original prompt and still
costs time. The model always receives the original input IDs. Positions,
slot ownership and target verification use the actual request state.
The diagnostic fields `index_policy` and `index_expansions` distinguish this
variant from the original prompt selector.

### Candidate selection

Keep the first seven native nodes. Up to eight further nodes compete using
match length and the native conditional path score, with the native frontier
available when there is no usable proposal. Every decode still verifies 15
distinct valid non-root nodes. The 15-step draft horizon and pool width 64
give 960 candidate IDs and 61,440 conditional score positions per build.
Locating proposed children can add up to 15 searches of 64 ranked children.
Those searches are separate from the verified node count.

When all requests bypass indexing, reuse native Top32. Mixed and indexed
batches pay for Top64. Bypassed rows in a mixed batch skip history proposals.
Even a fully bypassed request incurs the admission check, ownership tracking
and storage reservation. OFF uses native Top32. To roll back, restart with
OFF and the same budget. The general `run_continuous.py` default OFF48 uses
a different layout and must be measured separately.

The older `--node-selector history_direct_v1` keeps eleven native nodes and
four competing positions at N15. The N24 profile still keeps eighteen plus
six and uses its previous selector. `run_nodes24.py` remains available.

## Deployment

Use the matching Qwen3.5-family implementation and DFlash2 draft with TP2,
BF16, greedy, synchronous eager execution, context 2048 and one to eight
request slots. Prefix caching, chunked prefill, explicit KV byte limits and
unsupported budgets fail closed.

At eight slots history storage is 4,194,752 bytes per rank. Planning charges the
maximum of actual storage, isolated allocated delta and isolated reserved delta
before pool conversion. The current C24 receipt measured 20 MiB per worker;
C15 must retain its own actual receipt. The fused raw-score engineering control
pays an additional 1 MiB per worker for observed non-allocator setup cost and
margin. It does not establish a bound on every CANN transient peak.

All roles share `qwen3_5_fixed64_ba16_norm16_q1b16kv128_v6` and pay its 128 MiB
attention workspace allowance before native KV planning. Common numerical
repair and its cost belong to every reference, not to node selection.

Build or install the complete matching `custom_transformer` custom OPP vendor
for Ascend 910B/93 before running. It must include `bin`, `op_api`, `op_impl`,
`op_proto`, `scripts` and `version.info`, including the SoC operator metadata,
`binary_info_config.json` and compiled kernels below `op_impl/ai_core/tbe`.
Copying only `libcust_opapi.so` and the two extension `.so` files leaves an
incomplete package. The frontend checks required files before model loading
and reports missing assets; it does not install an SDK or change global OPP
configuration. A task-local link to an already built, version-matched complete
vendor is also valid; preserve and record that link's resolved target.
The public node and continuous CLIs register the canonical package before the
first Torch import. Worker bootstrap keeps that canonical path after spawning;
this shared loading rule applies to ON and its reference roles. It does not
change the model or node scores.

```bash
python benchmarks/amtb/prepare_continuous.py --generate --preset smoke \
  --model "$MODEL" --draft "$DRAFT" --output nodes_data
for mode in OFF ON; do
  python benchmarks/amtb/run_nodes.py --run --amtb "$mode" --budget 15 \
    --model "$MODEL" --draft "$DRAFT" \
    --requests nodes_data/requests.json \
    --warmup-file nodes_data/warmup_requests.json --warmup-requests 8 \
    --output "nodes15_$mode" --max-num-seqs 8 --concurrency 8 || exit 1
done
```

Use a fresh output and engine for OFF at the same budget. Internal ON
`--node-selector native` uses original Top64 selection; ON
`--node-selector conditional_execution_identity_v1` uses fused raw-score
execution. These controls support attribution and remain distinct from the
actual native Top32 deployment.

Retain complete input IDs, output IDs, text, EOS/finish, actual consumption,
physical layout, owners, both-worker drain, numerical binding and memory
receipts. Logical prefill and decode are reported separately. Extra prefill
rows and query work stay in full cost; an unknown cause remains unknown.
Strict fixed-budget evidence requires every actual decode consumption to use
the declared budget. This fixed profile does not consume a fitted budget table.

The sample command exercises the switch on smoke inputs. Performance
qualification requires separate paired runs with new inputs, independent
engines, matching warmup and complete output checks. Include all scheduling,
history, verification, retirement and final drain time in hot wall time.
The admission rule targets prompt reuse. Leave OFF as the default for
unqualified workloads. Finite output agreement gives no general guarantee
for arithmetic tasks or for models with different tokenization.

Run the CPU checks from the repository root.

```bash
for suite in history_selector nodes_frontend fixed_nodes nodes24_frontend; do
  python3 -B "tests/ut/spec_decode/test_${suite}_cpu.py" || exit 1
done
```
