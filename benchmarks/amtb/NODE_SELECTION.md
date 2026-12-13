# Fixed request-local selection of 24 non-root candidate nodes

N24 means 24 non-root candidate nodes per request. The node frontend has one external
AMTB switch. ON selects request-local history
with exactly 24 non-root nodes, physical C24 and 25 state slots. It preserves
18 native nodes and lets committed n3–5 suffix followers compete for six places;
all ancestors count toward N24. This is fixed node selection with no online
budget changes, adaptive controller, admission reservation or live reclaim.
OFF uses genuine native C24 and child Top32. The internal native-selector
control uses ON/C24 with the same child Top64 interface as history.

The supported node profile is Qwen3.5/DFlash2, TP2, BF16, eager synchronous
execution, context2048, one to eight request slots, native allocation and mixed
prefill. It supports only N24. Prefix caching, chunked prefill, explicit KV byte
limits and other history budgets fail closed. General native benchmark profiles
retain their separate capabilities.

Each build pays for H15/Pool64: 960 candidate IDs and 61,440 conditional score
slots. History also pays for request indexing, transfers, probes, frontier work,
packing and retirement in complete service time. The index is request/slot-
generation local. Only committed tokens seed it, failed transfers publish no
owner, and retirement clears the owner. A same-budget control is not a substitute
for the real native Top32 deployment reference.

The history storage is 4,194,752 bytes per rank at eight slots. Memory planning
charges the maximum of actual storage, isolated allocated delta and isolated
reserved delta before pool conversion. A new public run must retain its actual
allocator receipt; a previous 20MiB reserve is not a constant or qualification.

Generate a separate public DEV example using prepare_continuous.py, then run
fresh engines sequentially on the same TP2 group, with unused output paths:

```bash
python benchmarks/amtb/prepare_continuous.py --generate --preset smoke \
  --model "$MODEL" --draft "$DRAFT" --output nodes24_data
python benchmarks/amtb/run_nodes24.py --run --amtb ON \
  --model "$MODEL" --draft "$DRAFT" \
  --requests nodes24_data/requests.json \
  --warmup-file nodes24_data/warmup_requests.json --warmup-requests 8 \
  --output nodes24_history --max-num-seqs 8 --concurrency 8
```

Use AMTB OFF in a fresh output for the true native Top32 reference. The internal
ON option `--node-selector native` is the original matched Top64 mechanism
control. `--node-selector conditional_execution_identity_v1` is the stronger
fused raw-score control. The frozen conditional-temperature variant remains
an internal DEV candidate until independently confirmed; its score correction
and normalization work are included in service time.
The frontend binds common `qwen3_5_fixed64_ba16_norm16_q1b16kv128_v6`.
All roles pay its 128 MiB per-worker attention workspace allowance before KV
planning, in addition to each selector's actual allocation charge. The fused
raw-score control and conditional-temperature DEV candidate each pay an
additional 1 MiB per worker for observed non-allocator setup cost. This
allowance does not prove every CANN transient peak is bounded. Common numerical
repair and its cost are shared by all references and are not B contributions.

Retain complete input IDs, output IDs, text, EOS/finish, actual consumed N24,
C24/state25/H15/Pool64/childTop64, native prefill/allocation, owners and retirement,
common numerical binding, full service work and memory receipts. A local
`direct_ahead` counter does not show acceptance outside the complete native tree.
CPU/device qualification and independent confirmation are separate. Until an
independent confirmation completes, any result is DEV. No general GSM speed or
accuracy claim follows from a finite token-consistency gate.

Small CAL is a predeclared separate CSV load-plan band in the same engine,
with disjoint warm/CAL/DEV inputs. Retain its full service cost, actual C24
deployment identity, source and numerical mode. The generic C48 budget
collector is a separate entry. This fixed profile does not consume a runtime
budget calibration table. The raw service artifact records logical prefill
and decode separately in `target_phase_budget_histogram`; strict N24 evidence
requires every actual positive decode consumption to be 24, with prefill
rows accounted for independently. Independent performance confirmation uses
fresh service units after source, data, resource and comparison roles freeze.
