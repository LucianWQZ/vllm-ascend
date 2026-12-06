# Natural GSM8K: bounded research reproduction

This is a research recipe, **not qualified GSM8K or BS1 support**. The supported
CSV result remains in [Adaptive tree budgets](adaptive_tree_budgets.md).
This revision ports only benchmark cap admission and its CPU tests from local
research source `0bec9274aff54eeb66f164568c3e2d4481cb92d9` (G). That source ran
the finite8 observations below; it is not a published release reference.
The public migration has made **zero new model calls**. Earlier CSV measurement
source `a87779c0e853c65b9c6e6a1e5fc418d45e73c3ca` lacks this cap option.

## Fixed official source and question-only DEV16

Use [openai/grade-school-math](https://github.com/openai/grade-school-math) at
commit `3101c7d5072418e28b9008a6636bde82a006892c`, preserving its license.
The complete official files have these SHA256 identities:

| File | Rows | SHA256 |
|---|---:|---|
| `grade_school_math/data/train.jsonl` | 7473 | `17f347dc51477c50d4efb83959dbb7c56297aba886e5544ee2aaed3024813465` |
| `grade_school_math/data/test.jsonl` | 1319 | `3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14` |

```bash
git clone https://github.com/openai/grade-school-math.git
git -C grade-school-math checkout 3101c7d5072418e28b9008a6636bde82a006892c
sha256sum grade-school-math/grade_school_math/data/{train,test}.jsonl
```

Only train is sampled. Known prepared/reserved IDs conservatively exclude
train0..199; test0..151 is recorded but never sampled. Unknown historical40
IDs/split remain unresolved: this is seen development data, not globally unseen
HELD. The parser accepts this minimal nested exclusion record; no private
history manifest is needed. Its bytes differ from the original full record.

```bash
WORK=./gsm8k_research
mkdir -p "$WORK"
python - "$WORK/exclusions.json" <<'PY'
import json, sys
from pathlib import Path
value = {
    "schema": "public-gsm8k-official-ID-exclusions-v1",
    "official_commit": "3101c7d5072418e28b9008a6636bde82a006892c",
    "train_sha256": "17f347dc51477c50d4efb83959dbb7c56297aba886e5544ee2aaed3024813465",
    "test_sha256": "3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14",
    "excluded_official_indices_zero_based": {
        "train": list(range(200)), "test": list(range(152)),
    },
}
with Path(sys.argv[1]).open("x") as stream:
    json.dump(value, stream, indent=2)
    stream.write("\n")
PY
```

Selection is one `random.Random(20261205).sample(ascending_eligible_ids,16)`;
there is no length/answer filter, retry, or resampling. Returned zero-based
official train IDs, in order, are:

```text
318,6145,3541,5305,385,355,5413,6921,
3422,3827,4844,1710,1068,4494,6934,4756
```

The **unchanged official question alone** is one user message, with the real
Target chat template, generation prompt enabled and thinking disabled. No
reasoning/boxed instruction, examples or reference answer is appended.
Official answers/rationales stay in host-only `oracles.json`, opened only after
generation and raw export. `question_sha256` checks the unchanged question.

## Prepare once; retain the entire population

Install the [native runtime and companion patch](adaptive_tree_budgets.md#installation)
first. Supply your own compatible Target/draft weights and tokenizer files.
The adapter uses `regex`; optional CPU token admission also uses `tokenizers`
and Jinja2, without an inference SDK. This checks all16 against2048 context
with49 reserved root-inclusive states. It does not prove EOS or math accuracy.

```bash
TARGET=./target
DRAFT=./draft
DATA="$WORK/train16_cap1536"
python benchmarks/amtb/gsm8k_adapter.py --prepare \
  --train ./grade-school-math/grade_school_math/data/train.jsonl \
  --exclude-official-ids "$WORK/exclusions.json" --seed 20261205 \
  --max-tokens 1536 --tokenizer-json "$TARGET/tokenizer.json" \
  --chat-template "$TARGET/chat_template.jinja" --output "$DATA"
```

The cap must be uniform over the entire population and match the runner option:
512(default),1024 or1536. CSV keeps its existing per-row256/1024 caps and rejects
a nondefault `--max-tokens`. Different exclusion-record metadata bytes do not
change these selected requests/batches/oracles when exclusion sets match.

## Same runner, four genuine finite8 roles

Use the documented installed environment and exclusive TP2 devices; for example
`export ASCEND_RT_VISIBLE_DEVICES=0,1 CUDA_VISIBLE_DEVICES=0,1`.
The runner fixes BF16, greedy/seed42, eager Target/draft, H15/Pool64/Top64,
ctx2048 and maxseq8. OFF/ON are C48/49; STATIC15 and STATIC32 are true native
C15/16 and C32/33, without the controller. All use the same common profile;
ON alone chooses prefill15, proposal decode R>=5 N15 and R<=4 N32.

```bash
run_role() {
  role="$1"; shift
  python benchmarks/amtb/run_columnmap.py --run --workload gsm8k-natural \
    --role "$role" --model "$TARGET" --draft "$DRAFT" \
    --requests "$DATA/requests.json" --batches "$DATA/batches.json" \
    --oracles "$DATA/oracles.json" --max-tokens 1536 \
    --warmup-cohorts 2 --repeats 2 --output "$WORK/$role" "$@"
}
run_role OFF
```

Inspect completion first. Each retained diagnostic below is a separate explicit
run, using an already-qualified OFF result. Never continue an automatic
performance queue after failure; these commands are not a quality-gate bypass.

```bash
run_role STATIC32 --reference "$WORK/OFF/results.json"
```

```bash
run_role ON --reference "$WORK/OFF/results.json"
```

```bash
run_role STATIC15 --reference "$WORK/OFF/results.json"
```

Default without `--run` is zero-input/model dry.
Each role has one warm16 and two measured16 services:48 returns,16 different
questions, one fixed population with two technical repeats, no independent CI.
Complete hot service includes render/release/wait/native retirement and both-TP
drain; cold/deployment/offline grading are separate. No client sync substitutes
for worker drain. Batch-delivery latency is an upper bound, not native p99.

## Raw preservation and the actual grading API

Returned IDs/text/EOS/finish/metrics are saved in `raw_results.json` before task
or cross-role checks, outside hot timing. Scores are exported before EOS/reference
checks; normal later failures retain them with `failure.json`. A kill/cold failure
cannot promise complete raw. Do not rename failed raw to a qualified result.
The runner grades automatically; there is **no `--grade` CLI**. Offline API:

```python
import json, runpy
from pathlib import Path
ns = runpy.run_path("benchmarks/amtb/run_columnmap.py", run_name="offline_grade")
data, arm = Path("gsm8k_research/train16_cap1536"), Path("gsm8k_research/OFF")
rows = json.loads((data / "requests.json").read_text())
raw = json.loads((arm / "raw_results.json").read_text())
scores = ns["score_gsm"](raw["services"], {r["group"]: r for r in rows}, data / "oracles.json")
print({k: scores[k] for k in ("distinct_questions", "complete_answer_accuracy", "parse_failures", "length_failures")})
```

The scalar API is `gsm8k_adapter.score(prediction, official_answer)`: signed
exact `Decimal`, unique `####`, last boxed scalar, otherwise a recorded last-number
heuristic. Shared mathematical errors remain, with accuracy/parse/length separate
from full IDs/token/text/finish and lifecycle equality. No answer steers the model.

## Observed G finite8 failures; no qualified speed comparison

| G role | Full returns / terminal EOS | First-measured completed math | Outcome |
|---|---:|---:|---|
| OFF48 | 48 / 48 | 13/16 | own EOS/repeat/drain gate passed |
| STATIC15 | 48 / 45 | 12/16 | cap/EOS failure |
| STATIC32 | 48 / 45 | 12/16 | cap/EOS failure |
| ON15/32 | 48 / 45 | 12/16 | cap/EOS failure |

All three failed roles hit train5305 at1536 in warm/T1/T2. Three stopped math
errors (6145,5413,3422) were shared; zero numeric parse failures. Within each
role outputs repeated exactly. Across roles, OFF/STATIC32 differed on6/16 full
token trajectories, OFF/STATIC15 and OFF/ON on8/16. All questions and raw failures
remain. Truncation and output divergence block matched TPS; shared math mistakes
alone do not. No speed gain or single numerical cause is established.

Separate local BS1 source `1efbfba2c377b35291428c03531fb62ba3c566c5`
used these same16 questions/cap1536, one warm and one measured pass. Actual R
was always1. OFF48 and ON each had32/32 natural EOS returns and13/16 completed
math answers; native32 had30/32 EOS and12/16, with train5305 truncated twice.
ON consumed prefill15 then32 for every question. Complete outputs differed on
7/16 questions versus OFF48 and8/16 versus native32, despite exact within-mode
repeats and completed retirement checks. These are different trajectories,
so no valid BS1 TPS gain is reported. R1 does not test a load-switch advantage.
The BS1 profile is not implemented by this public finite8 runner and remains
outside supported scope. Neither the failures nor this small subset establish
a result for all GSM8K or isolate a single numerical/state cause.
