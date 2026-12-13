# Fixed-budget request-local node selection

N15 and N24 mean 15 and 24 valid non-root candidate nodes per request.
`run_nodes.py --budget {15,24} --amtb ON|OFF` binds the matching physical
capacity and numerical implementation. ON uses committed request-local history.
N15 preserves eleven native nodes and competes for four tail places; N24
preserves eighteen and competes for six. Required ancestors consume the same
budget. These profiles have no adaptive budget controller, admission reservation
or live reclaim.

The supported configuration is Qwen3.5/DFlash2, TP2, BF16, greedy, eager
synchronous execution, context2048, one to eight native request slots and mixed
prefill. Physical C15 has16 state slots; C24 has25. Prefix caching, chunked
prefill, explicit KV byte limits and unsupported budgets fail closed.

OFF in this frontend uses the chosen physical budget with native child Top32.
The previously delivered general customer entry defaults to OFF48/Top64; that
is a separate comparison, not the same role as frontend OFF15 or OFF24.
`run_nodes24.py` remains the fixed-24 compatibility entry. The default is15, selected among the two implemented history budgets on
matching CSV DEV. Independent confirmation remains separate.

Each build uses H15/Pool64:960 candidate IDs and61,440 conditional score slots.
ON uses the common Top64 interface. Its index belongs to the request and slot
generation, uses committed tokens, and clears the owner at retirement. Indexing,
transfers, probes, frontier work, packing, memory planning and retirement all
remain in complete service cost. A local direct-ahead counter does not prove
coverage outside the complete native tree or real acceptance.

At eight slots history storage is4,194,752 bytes per rank. Planning charges the
maximum of actual storage, isolated allocated delta and isolated reserved delta
before pool conversion. The current C24 receipt measured20 MiB per worker;
C15 must retain its own actual receipt. The fused raw-score engineering control
pays an additional1 MiB per worker for observed non-allocator setup cost and
margin. It does not establish a bound on every CANN transient peak.

All roles share `qwen3_5_fixed64_ba16_norm16_q1b16kv128_v6` and pay its128 MiB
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
python benchmarks/amtb/run_nodes.py --run --amtb ON --budget 15 \
  --model "$MODEL" --draft "$DRAFT" \
  --requests nodes_data/requests.json \
  --warmup-file nodes_data/warmup_requests.json --warmup-requests 8 \
  --output history15 --max-num-seqs 8 --concurrency 8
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

CPU, TP2, model/lifecycle and independent performance qualification are separate.
The current development results remain DEV until source, data, resource,
comparison roles, sample count and statistics freeze before a new confirmation.
No general GSM speed or accuracy claim follows from finite output agreement.
