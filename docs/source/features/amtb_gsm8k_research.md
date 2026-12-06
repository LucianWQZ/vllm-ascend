# Natural GSM8K: bounded research reproduction

This is a research recipe, **not qualified GSM8K or BS1 support**. The qualified
finite8 CSV96 result remains in [Adaptive tree budgets](adaptive_tree_budgets.md#current-source-csv96-confirmation).
Public measured runtime `ee8de81bbf7ea0e44c54c6b94c31f2d3df8b5a1f` completed
the natural question-only DEV16 study below; strict cross-arm completion/output
qualification failed. Public head `b289accc7f7a35a206d8d6b672d6788aed033c44`
publishes that negative result without a new model measurement. Private earlier
G/BS1 studies and the new same-current-G BS1 study are separate evidence, not
released execution references or inherited support. Earlier CSV measurement
`a87779c0e853c65b9c6e6a1e5fc418d45e73c3ca` lacks the uniform GSM cap option.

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

A separately frozen **diagnostic** may collect all four independent roles after
an EOS/equivalence failure. Predeclare the same16 question-only inputs,
cap1536, source/profile and roles; use a fresh `WORK` and omit `--reference`
from every call. The later calls are `run_role STATIC32`, `run_role ON` and
`run_role STATIC15`, after the safety checks below, not a blind `for` loop.

Each child must fully exit with native retirement and both-TP drain, no remaining
owned process/context, and fresh idle-device admission before the next engine.
Resolve missing cleanup/retirement proof, occupied devices or transport errors;
a diagnostic protocol never waives runner ownership/state guards. Retain all
raw, scores, terminal files and exits; no replacement or resampling. Only after
all four roles finish compare full IDs/text/finish, actual source/profile/N and
drains. Shared math errors are scored separately; length/EOS or implementation
mismatches still prevent qualified TPS/gain. Completing a diagnostic queue
is not model qualification or performance success.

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

## Current public finite8 DEV16: completed, not qualified

Measured source `ee8de81bbf7ea0e44c54c6b94c31f2d3df8b5a1f` uses the same
common execution base as CSV96. Four fresh engines ran the fixed question-only
population: warm16 plus measured16 twice per role, 192 returns over16 known DEV
questions. Technical repeats do not add independent populations or justify CI.

| Current-source role | Stop / all returns | Completed math /16 | Actual Target Rmax | Outcome |
|---|---:|---:|---:|---|
| Native fixed48 | 48 /48 | 13 | 4 | own completion passed |
| Native fixed32 | 45 /48 | 12 | 7 | train5305 truncated |
| ON15/32 | 45 /48 | 12 | 8 | train5305 truncated |
| Native fixed15 | 45 /48 | 12 | 8 | train5305 truncated |

Every mode repeated full outputs and per-request metrics exactly across
warm/T1/T2. Complete outputs differed on6/16 for native48/native32,8/16 for
native48/ON,8/16 for native48/native15,6/16 for native32/ON and
native32/native15, and2/16 for ON/native15. Controller presence is not required
for a fork, but budget, physical layout and scheduling shapes remain mixed;
this does not identify BF16 or clear every numerical/state mechanism.

Train5305 hit1536 in all three returns of each failed role; no question was
removed. Three stopped math errors were shared, all parse failures were zero,
and the capped question adds another task failure. ON consumed N15 on1,016
measured request steps and N32 on650. Its six finite8 native retirements passed
peak/owner/stock checks, with both-TP drains; state evidence does not override
output/completion failure. Per-request observations are not an ordered
Target-to-request commit ledger or native request-finish latency.

The [public four-row CSV](../../../benchmarks/amtb/results/gsm8k_question_only_ee8de81.csv)
retains complete raw hot walls and visible-token counts. Different trajectories
make those diagnostic observations: comparative gain is blank, not zero, and
all qualified-comparison flags are false. This is not a qualified GSM speedup,
full official benchmark, new HELD, or evidence of general mathematical support.

## Relation to the older BS1 script

The archived `qwen38_test.original.py` declared TP2, `max_num_seqs=1`,
non-root budget32, Pool64, TopK8, H15, context2048, batched-token limit1024,
greedy temperature0, a step-by-step/boxed-answer prompt and cap512. It did not
force eager execution; TopK8 was a declared option, not proof that every old
consumer used it. Its40 historical question IDs/split remain unresolved.
The current study uses explicit eager, common Top64, question-only/cap1536,
finite8 submission and independently recorded actual R. This is not a literal
reproduction or a matched speed comparison against that older script. The
current native32 arm is measured anew under the same current finite8 contract.
An actual R1 adaptation below selects32 for decode, with15 for prefill; it does
not demonstrate load-switch advantage.

## Same-current-G BS1 first4: closed and unqualified

Separate **private** source `777ae59cd4c3a41e7bfbdb512c77c6e4e9fc98a1`,
profile `finite1_15_32_v1`, adapted BS1 lifecycle to the current common runtime.
It is not the public finite8 runner or a public BS1 CLI. The original16 inputs
and Oracle were validated; indices318/6145/3541/5305 were fixed before results.
OFF48/native32/ON each returned warm4 plus measured4 twice:36 total returns,
four known questions, one population, no new HELD or independent CI.

| Private BS1 role | Math correct /4 | Truncated distinct questions | Full-output differences |
|---|---:|---:|---|
| OFF48 | 3 | 0 | versus native32:2/4; versus ON:3/4 |
| Native fixed32 | 2 | 1: train5305 | versus ON:3/4 |
| ON15/32 | 3 | 0 | differs from both native baselines |

All modes self-repeated complete outputs and metrics deterministically.
Source/H15, actualR1, budget mapping, slot boundaries and both-worker drain
checks passed; ON required12 finite1 stock closures, not the finite8 count6.
STATIC32 exited1 on its retained EOS/cap failure; OFF and ON exited0 but their
cross-mode full-output forks still block implementation-equivalent comparison.
**Status: closed, preserved, unqualified; comparative gain=null.** No speed
ranking, mathematical-transfer qualification or public BS1 support follows.
The numerical/physical-state cause remains unresolved: do not attribute this
to BF16, controller or capacity alone. Independent reader SHA256:
`9aa66fa8001afebd66cd2485f7a0e6f37e7b0073c1d898837379cc00662a0258`.

## Uniform concise template: completion passed, cross-arm comparison failed

Measured research source `c5a60527c353c3332c37bed882a548f8db8e9402` used the same16
known train questions with explicit `concise-final-v1`: a uniform brief
calculation instruction and final `####` numeric answer, not an answer-specific
hint, final-only prompt, new stop string or increased cap. Official question
text/IDs/hash remain unchanged, but model_prompt and rendered tokens are a
**different input contract**. Host answers never enter prompt or routing.

All four roles completed warm16+measure16 twice:192/192 EOS returns; actual
source/input/render/mapping/H15/native retirement and both-TP gates passed.
Within-mode full outputs and metrics repeated exactly.

| c5 template role | Stop / all returns | Math correct /16 | Target Rmax | Comparison |
|---|---:|---:|---:|---|
| Native48 | 48 /48 | 15 | 4 | cross-mode forks retained |
| Native32 | 48 /48 | 16 | 7 | cross-mode forks retained |
| ON15/32 | 48 /48 | 15 | 8 | cross-mode forks retained |
| Native15 | 48 /48 | 15 | 8 | cross-mode forks retained |

Parse and length failures were zero, but OFF/ON differed on6/16 complete
outputs, OFF/native32 on8/16, OFF/native15 on6/16, native32/ON and
native32/native15 on5/16, and ON/native15 on2/16. The study is therefore
**cross-arm unqualified: gain=null, no CI, new HELD or general GSM support**.
Observed completion does not establish strict token equivalence or a BF16,
controller or physical-state cause. Raw walls/tokens differ and cannot supply
qualified TPS or prompt-to-prompt acceleration. Independent reader SHA256:
`c600049270c3a3514226f70acf4efa9d12324558cdf0ca7c0703c200ff80b728`.

### Explicit research-template commands

The explicit template is included in the public benchmark. Its measured
research ancestor is c5; the inference implementation is byte-identical to ee8.
The default remains `question-only`, and all preceding question-only commands
keep their original behavior. This optional recipe does not qualify GSM8K.
Reuse the fixed official train/exclusions/seed above, create a separate output,
and do not reuse question-only rendered IDs for the new model prompt:

```bash
CONCISE_DATA="$WORK/train16_concise"
python benchmarks/amtb/gsm8k_adapter.py --prepare \
  --train ./grade-school-math/grade_school_math/data/train.jsonl \
  --exclude-official-ids "$WORK/exclusions.json" --seed 20261205 \
  --gsm-template concise-final-v1 --max-tokens 1536 \
  --tokenizer-json "$TARGET/tokenizer.json" \
  --chat-template "$TARGET/chat_template.jinja" --output "$CONCISE_DATA"
```

For a separately admitted diagnostic, retain all four arms without references:

```bash
CONCISE_WORK="$WORK/concise_runs"
run_concise_role() {
  role="$1"
  python benchmarks/amtb/run_columnmap.py --run --workload gsm8k-natural \
    --gsm-template concise-final-v1 --role "$role" \
    --model "$TARGET" --draft "$DRAFT" \
    --requests "$CONCISE_DATA/requests.json" \
    --batches "$CONCISE_DATA/batches.json" --oracles "$CONCISE_DATA/oracles.json" \
    --max-tokens 1536 --warmup-cohorts 2 --repeats 2 \
    --output "$CONCISE_WORK/$role"
}
run_concise_role OFF
```

After each full exit, check native retirement/both-worker drains, cleanup and
fresh device admission before running the next line. No blind failure loop:

```bash
run_concise_role STATIC32
```

```bash
run_concise_role ON
```

```bash
run_concise_role STATIC15
```

Keep every raw/score/terminal and all16 questions. Existing offline `score_gsm`
and scalar scoring APIs remain valid for generated requests; they do not waive
source/prompt identities, completion or cross-arm gates. No public BS1 CLI is
introduced by this template.

The [four-row concise result file](../../../benchmarks/amtb/results/gsm8k_concise_same16_c5a6052.csv)
retains raw walls and token counts with every qualified-comparison flag false.
It cannot be used to rank speed across different complete outputs.

## Earlier private studies: retained failures, no inherited qualification

The initial OFF-only cap512 attempt retained two truncated questions in each
of warm/T1/T2; it stopped before any other arm ran. The whole same16 population
was then retained with a uniform cap1536 in all arms. No long question was deleted.

These are earlier sources and different interventions, not measurements on
ee8 or b289. Cap1536, question-only and host-only Oracle isolation remain
important; identical same-mode repeats do not establish cross-mode equality.

| Historical source | Population / returns | Retained observations | Qualified gain |
|---|---|---|---|
| G `0bec9274aff54eeb66f164568c3e2d4481cb92d9` | same16;48 per role | OFF48 EOS48/math13; native15/native32/ON EOS45/math12, train5305 capped in warm/T1/T2 | null |
| BS1 `1efbfba2c377b35291428c03531fb62ba3c566c5` | same16;warm16+measure16,32 per role | OFF/ON EOS32/math13; native32 EOS30/math12; ON/OFF fork7/16, ON/native32 fork8/16 | null |
| Same-N15 BS1 `38efd7bb974f91fd2efc476e839380b742a32f91` | three seen questions;warm3+2×measure3 per arm,18 total | exact full inputs/output IDs/text/finish and accepted/drafted metrics; train5305 still capped six times | null |

In G, stopped math errors6145/5413/3422 were shared; parse failures were zero.
OFF/native32 differed on6/16 full trajectories, OFF/native15 and OFF/ON on8/16.
Actual TargetR was4/8/7/8 for OFF/native15/native32/ON, not external finite8.
For one measured service, decode/all forwards and logical=physical Query were
OFF258/274 and35,646; native15 297/313 and15,057; native32 303/319 and27,862;
ON280/296 and20,150. All includes16 prefills; T2 and both TP replicas agreed,
so count one replica, not two. Both measured repetitions recorded ON consumed
N15×1016/N32×650 with eight distinct local15→32 transitions per repetition;
these are not16 independent transition samples or an ordered Target ledger.

Earlier BS1 used actualR1; each question first consumed15 then32. It did not
test load-switch benefit. The same-N15 study changed source, selected questions
and policy: C15/16 native versus C48/49 fixed-N15 ON, both atR1. It retained
train6145:361tokens/stop/incorrect;5305:1536/length/incorrect;1710:202/stop/correct.
Both producers exited1, accuracy1/3 each, zero parse failures, and
`all_natural_completion_and_output_equivalence_passed=false`. Its compact
reader SHA256 is `06880e316cda6259541b589fb48198682faa38d80bd1f71ee7495c0e0b45dba2`.
Full equality on those three does not reverse earlier16-question forks or
isolate BF16, concurrency, controller or physical capacity as their cause.

## Research boundary

Uniform concise research has the completed negative cross-arm outcome above;
its optional public parser is a reproduction aid, not qualified GSM support.
It does not change the default question-only recipe or relax any gate. Separate current-G15→24 research completed192
correct seen-DEV returns, but was preserved without promotion, new HELD or
public support; its negative native24 point estimate and disclosed worktree I/O
do not establish stable regression. Neither branch inherits CSV96 or GSM
qualification. Detailed history remains in the server handoff; no private path,
unpublished profile or extra BS1 flag is required by the commands above.
