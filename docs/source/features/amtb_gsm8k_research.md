# Natural GSM8K: bounded research reproduction

This is a research recipe, **not qualified GSM8K or BS1 support**. The supported
CSV96 result remains in [Adaptive tree budgets](adaptive_tree_budgets.md#current-source-csv96-confirmation).
This revision ports only benchmark cap admission and its CPU tests from local
research source `0bec9274aff54eeb66f164568c3e2d4481cb92d9` (G). That source ran
the finite8 observations below; it is not a published release reference.
Current public source `ee8de81bbf7ea0e44c54c6b94c31f2d3df8b5a1f` has
completed its separate CSV96 confirmation and the current-source natural
question-only GSM8K DEV16 comparison below. The GSM8K comparison failed strict
cross-arm output/completion qualification; no qualified speed gain is reported.
Earlier CSV measurement source
`a87779c0e853c65b9c6e6a1e5fc418d45e73c3ca` lacks this cap option. The G
and separate local BS1 studies below do not validate the current public source.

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

Inspect completion first. The matched-performance commands below require an
already-qualified OFF result. Do not blindly continue a performance queue after
a failed completion or retirement check; `--reference` is not a quality-gate bypass.

```bash
run_role STATIC32 --reference "$WORK/OFF/results.json"
```

```bash
run_role ON --reference "$WORK/OFF/results.json"
```

```bash
run_role STATIC15 --reference "$WORK/OFF/results.json"
```

A separately frozen **diagnostic** protocol can instead retain all four
independent roles even when an earlier arm fails EOS or cross-arm equivalence.
It must predeclare the same16 question-only inputs, cap1536, source/profile and
four roles; omit `--reference` in every role so a completed OFF output is not a
precondition for collecting the remaining raw. This does not waive each
runner's own completion, ownership or drain guards. Use a separate fresh `WORK`
for this alternative, not the existing matched-performance output directories.

After a child fully exits, check retirement evidence and retention of its raw,
scores and terminal records. Before the next fresh engine, require native
retirement and both-TP drain, no remaining owned process/context, and fresh
idle-device admission through the normal device tooling. A missing cleanup or
retirement proof, occupied device or transport failure requires resolution;
it is not permission to continue automatically. These safety conditions differ
from a task/length/equivalence failure after complete retirement.

For such an explicitly controlled diagnostic, the later calls are `run_role
STATIC32`, `run_role ON`, and `run_role STATIC15` without references, after the
checks above. There is no blind `for` loop here. Preserve every raw, score,
`results.json` or `failure.json` and process exit; do not replace failed inputs
or resample. Only after all four roles finish, compare complete IDs/text/finish,
actual source/profile/consumed budgets and drains. Shared mathematical errors
are scored separately, but length/EOS or implementation mismatches prevent a
qualified comparative TPS/gain. A diagnostic queue reaching its last child
is not model qualification or a performance success.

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

## Current public-source DEV16: completed, not qualified

The exact measured plugin was `ee8de81bbf7ea0e44c54c6b94c31f2d3df8b5a1f`,
using the same public common execution base as CSV96. Four fresh engines ran
OFF48, native32, ON and native15 on the frozen question-only population above.
Each completed warm16 plus two measured16 services: 192 return instances over
16 already-seen questions. Technical repeats add no independent population.

| Current-source role | Stop / all returns | Completed math /16 | Actual Target Rmax | Outcome |
|---|---:|---:|---:|---|
| Native fixed48 | 48 /48 | 13 | 4 | own completion gate passed |
| Native fixed32 | 45 /48 | 12 | 7 | train5305 truncated |
| ON15/32 | 45 /48 | 12 | 8 | train5305 truncated |
| Native fixed15 | 45 /48 | 12 | 8 | train5305 truncated |

All modes repeated their full outputs and per-request metrics exactly across
warm/T1/T2. Native48 versus native32 differed on six complete outputs;
native48 versus ON differed on eight. Controller presence is not required for
a divergence, but budget, layout/capacity and scheduling shapes remain mixed:
this does not identify BF16, prove a physical state snapshot or clear every
possible state issue. First4 diagnostics retain two controls, a deterministic
wording change on train318, and train5305's repeated discussion of whether a
multiplier means two or three times. No failed question was removed.

ON actually consumed N15 on 1,016 measured request steps and N32 on 650.
All six ON native retirements passed the original peak/owner/stock checks,
and both-TP drains completed. These state observations do not override the
output/completion failure. Mathematics is assessed separately: three stopped
errors were shared, and the capped problem adds another task failure.

The [four-row observation CSV](../../../benchmarks/amtb/results/gsm8k_question_only_ee8de81.csv)
retains complete measured hot wall and visible-token counts. Work differs across
arms, so the comparison gain is blank and all comparative-performance flags are
false. Those walls are diagnostic observations, not a matched performance
result or evidence of a GSM8K speedup. This subset is not the full official
benchmark and does not qualify the CSV profile for general mathematical tasks.
Same-current-base BS1 lifecycle adaptation and a uniform brief-answer template
remain separate research work; neither inherits CSV96 qualification.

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

Eight admitted requests are not necessarily eight actual Target rows. For one
measured service (both finite8 cohorts), the completed G diagnostics recorded
the following. T2 had the same counters. Decode/all separates decode forwards
from all Target forwards, including 16 prefill forwards; Query is the recorded
logical and physical row total. The two TP workers agreed: count one replica,
not their sum.

| G role | Actual Target Rmax | Decode / all forwards | Logical = physical Query |
|---|---:|---:|---:|
| OFF48 | 4 | 258 / 274 | 35,646 |
| STATIC15 | 8 | 297 / 313 | 15,057 |
| STATIC32 | 7 | 303 / 319 | 27,862 |
| ON15/32 | 8 | 280 / 296 | 20,150 |

ON's proposal R/budget histogram is a decision observation, not an ordered join
to later Target frames. Across both measured repetitions, per-request metrics
recorded consumed N15×1016 and N32×650; eight distinct questions showed an
adjacent consumed 15→32 transition per repetition. Repetition does not make 16
independent transition samples, and fewer forwards do not prove equal work or
qualified speed. Ordered Target/request commit mapping and per-R times were
not emitted.

Separate local BS1 source `1efbfba2c377b35291428c03531fb62ba3c566c5`
used these same16 questions/cap1536, one warm and one measured pass. Actual R
was always1. OFF48 and ON each had32/32 natural EOS returns and13/16 completed
math answers; native32 had30/32 EOS and12/16, with train5305 truncated twice.
Each question first consumed N15 and then N32. Complete outputs differed on
7/16 questions versus OFF48 and8/16 versus native32, despite exact within-mode
repeats and completed retirement checks. These are different trajectories,
so no valid BS1 TPS gain is reported. R1 does not test a load-switch advantage.
The BS1 profile is not implemented by this public finite8 runner and remains
outside supported scope. Neither the failures nor this small subset establish
a result for all GSM8K or isolate a single numerical/state cause.

## Separate same-N15 BS1 diagnostic: equal outputs, retained truncation

Local source `38efd7bb974f91fd2efc476e839380b742a32f91` used
`finite1_fixed15_v1` for three already-seen train questions: 6145, 5305, 1710.
Both arms consumed only N15 at actual R1; native STATIC15 had C15/16 state
slots, while fixed-N15 ON kept C48/49. Each arm returned warm 3 plus two measured
technical repetitions of 3: 9 returns per arm, 18 total, 3 distinct selected
questions and one seen population. No new independent population was drawn.

The independent report found exact cross-arm equality of full prompt/output
token IDs, text and finish/EOS signatures in all three services, together with
all per-request accepted/drafted metrics. This is full-output evidence, not
merely similar mathematical answers. Source/H15/N15/R1, ownership/slot-boundary
and both-TP drain checks also passed.

| Train index | Tokens per return | Finish / terminal EOS | First-measured math |
|---|---:|---|---|
| 6145 | 361 | stop / present | incorrect, parsed |
| 5305 | 1536 | length / absent | incorrect, truncated |
| 1710 | 202 | stop / present | correct |

Question 5305 hit the cap in warm/T1/T2 in both arms: six retained length returns.
Both producers exited 1 on natural-completion checks. The report explicitly
keeps `all_natural_completion_and_output_equivalence_passed=false` and
`valid_comparative_TPS_gain=null`. Each arm's accuracy was 1/3 over the three
distinct questions, with zero parse failures. Shared mathematical errors are allowed in this research;
they do not waive EOS/cap requirements. No qualified TPS or gain is reported.

The preceding BS1 N32/ON divergence on 8/16 questions and this three-question
same-N15 result change source, selected question set and budget policy. They
are different interventions: the latter neither reverses the earlier failure
nor isolates BF16, concurrency, controller or physical capacity as its cause.
It does not demonstrate broad GSM8K/BS1 support or a load-switch advantage.
The compact independent report's SHA256 is
`06880e316cda6259541b589fb48198682faa38d80bd1f71ee7495c0e0b45dba2`;
native request-finish timestamps and ordered Target-to-request commit mapping
were not emitted. This public documentation update adds zero model calls.
