# Natural GSM8K: bounded research reproduction

This is a research recipe, **not qualified GSM8K or BS1 support**.
Full-output divergence is unresolved and qualified GSM gain is null. The later
bounded diagnosis establishes a local shape effect without a full-model fix.
The separate finite8 CSV96 result remains in
[Adaptive tree budgets](adaptive_tree_budgets.md#current-source-csv96-confirmation).
The separate [continuous CSV V2 confirmation](continuous_tree_budget.md#independent-service-confirmation)
does not qualify GSM output equivalence or change its gain=null status.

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

## Run independent diagnostic roles

Use the installed runtime and an exclusively available TP2 pair. The finite8
runner uses BF16/greedy/eager/H15/Pool64/commonTop64/context2048. OFF/ON retain
C48; native STATIC15/32 use their true layouts. ON chooses prefill15 and
decode N15 for R>=5/N32 for R<=4. This is the historical V1 research recipe,
not the deployment-calibrated continuous V2 policy.

```bash
python benchmarks/amtb/run_columnmap.py --run --workload gsm8k-natural \
  --role OFF --model "$TARGET" --draft "$DRAFT" \
  --requests "$DATA/requests.json" --batches "$DATA/batches.json" \
  --oracles "$DATA/oracles.json" --max-tokens 1536 \
  --warmup-cohorts 2 --repeats 2 --output "$WORK/OFF"
```

For a separately frozen diagnostic, run STATIC32/ON/STATIC15 independently
with fresh output paths and no `--reference`. Each previous engine must exit
with native retirement, both-worker drain and actual owned-process/device
release. Preserve failures and every question. A performance comparison instead
requires a qualified OFF reference; omitting reference is not a quality bypass.
Default without `--run` loads no inputs/model.

Each role returns warm16 plus measured16 twice, not independent populations.
Hot wall includes render/release/wait/retirement/drain; cold startup and offline
grading are separate. Raw results/scores export before later quality gates
where possible; a kill or cold failure may leave incomplete raw. The runner
scores automatically; there is no `--grade` CLI. Host-only scalar grading uses
signed exact Decimal with recorded ####/boxed/last-number parsing. Accuracy,
parse/length failures and full-token equality remain separate.

## Current public finite8 DEV16: completed, not qualified

Measured source `ee8de81bbf7ea0e44c54c6b94c31f2d3df8b5a1f` ran warm16 plus
measured16 twice in each of four fresh engines:192 returns over16 known
questions, two technical repeats, no independent CI.

| Role | Stop / all returns | Math correct /16 | Actual Target Rmax |
| --- | ---: | ---: | ---: |
| Native48 |48/48|13|4|
| Native32 |45/48|12|7|
| ON15/32 |45/48|12|8|
| Native15 |45/48|12|8|

Train5305 reached1536 in all three returns of failed roles. Nothing was removed.
Self-repeated outputs/metrics were exact; cross-mode full differences were
OFF/native32=6/16, OFF/ON=8/16, OFF/native15=8/16, native32/ON=6/16,
native32/native15=6/16 and ON/native15=2/16. Shared stopped math errors were
6145/5413/3422; parse failures were zero. ON measured consumption was
N15×1016/N32×650 request steps. Native retirement and both-worker drain passed,
without overriding output/completion failure. Request-local arrays are not an
ordered Target-to-commit ledger. Public head `b289accc7f7a35a206d8d6b672d6788aed033c44`
publishes these negative results without a new model measurement.

The [question-only result CSV](../../../benchmarks/amtb/results/gsm8k_question_only_ee8de81.csv)
retains raw walls/tokens with qualified flags false and gain blank, not zero.

## Uniform concise template: completion passed, cross-arm comparison failed

Research source `c5a60527c353c3332c37bed882a548f8db8e9402` retained the same16
questions with the uniform `concise-final-v1` brief-calculation/#### template.
Rendered model inputs changed; official answers never entered prompts/routing.
All192 returns reached EOS and self-repeated. Math correct counts were
15/16/15/15 for native48/native32/ON/native15, with zero parse/length failures.
Actual Rmax was4/7/8/8. Full-output differences remained OFF/ON=6/16,
OFF/native32=8/16, OFF/native15=6/16, native32/ON=5/16,
native32/native15=5/16 and ON/native15=2/16. Gain stays null.

To reproduce this different diagnostic contract, add `--gsm-template concise-final-v1`
both to preparation and `run_columnmap.py`, use a separate dataset/output, and
keep source/exclusions/seed/cap uniform. No reference answer enters the model.
Default stays question-only; every output/source/retirement gate remains.
[Concise results](../../../benchmarks/amtb/results/gsm8k_concise_same16_c5a6052.csv)
retain raw costs with every qualified flag false. No speed ranking follows.

## Earlier private studies: retained failures, no inherited qualification

| Source / intervention | Retained observation | Qualified gain |
| --- | --- | --- |
| `0bec9274aff54eeb66f164568c3e2d4481cb92d9`, question-only16 | OFF EOS48/math13; other roles EOS45/math12,5305 capped; OFF/ON fork8/16 | null |
| `1efbfba2c377b35291428c03531fb62ba3c566c5`, BS1 same16 | OFF/ON EOS32/math13; native32 EOS30/math12; OFF/ON fork7/16, ON/native32 fork8/16 | null |
| `777ae59cd4c3a41e7bfbdb512c77c6e4e9fc98a1`, same-current BS1 first4 | Math3/4,2/4,3/4; native32 truncated5305; OFF/ON and native32/ON fork3/4 | null |
| `38efd7bb974f91fd2efc476e839380b742a32f91`, same-N15 BS1 | Three seen questions matched full outputs;5305 still capped six times, accuracy1/3 | null |

The initial cap512 OFF attempt retained two truncations per repetition. The
whole population was rerun with uniform1536; no long question was dropped.
Same-N15 changed source/questions/capacity/policy, so its equality does not
reverse16-question forks or isolate BF16/concurrency/controller/capacity.
Native budgets also fork, so controller presence is not a necessary cause.

The old archived BS1 script declared TP2/maxseq1, budget32, TopK8, H15,
context2048, batched tokens1024, boxed reasoning/cap512 without forcing eager.
Its40 historical IDs are unresolved. Current Top64/question-only/eager tests
are not a matched reproduction or speed comparison. Same-current first4 used
318/6145/3541/5305 fixed before results; no public BS1 CLI is introduced.
A separate current-G15→24 branch retained192 correct seen-DEV returns without
promotion or independent holdout. No private branch inherits CSV qualification.

## Bounded projection replay

A separate diagnostic snapshot examined the previously seen train question6145.
It used plugin `fc1c33bf` with companion core `84a26fbf`, before the final P5
release snapshot. It is local diagnostic evidence, not a P5 GSM qualification.
Native budgets48 and32 each preserved their complete361-token output under
tracing, but differed from each other at output offset58 (zero-based). Among
the selected ordered observations, the first differing boundary was layer0's
output projection before TP reduction. Replaying the actual native linear
primitive with independently copied, identical operands and weights reproduced
each original result exactly: repeated49-row calls matched native48, and
repeated33-row calls matched native32, including differences on accepted rows.
This establishes local sensitivity to the number of rows processed together.
The first full-output difference is offset58: Target9/proposal8, slot7
generation1, prefix129, query/source-node9, sample44→commit45. Native48 selected
271 at21.875 versus198 at21.75; native32 tied both at21.75 and selected198.
These later logits and the earlier operator difference are separate facts.
The checked next Target SSM/conv consumers read their own committed writes.
Maximum local pre-TP differences were0.00006103515625/0.000244140625 on TP0/1.

This does not establish the earliest difference across the full model or prove
that repairing this projection alone removes the final fork. Complete replay
from the same full committed state, and same-budget native-versus-ON replay on
that source, remain missing. This diagnostic does not qualify the final release
for GSM. Full-token equivalence remains required; qualified GSM gain is null.

The bound executable entry, packet/readers and original actual commands remain
in the server run's `validation/gsm_resume/projection_a2`. Full-model same-state,
same-N native/ON closure, unique low-level kernel identity and current1710/5305
regressions remain unqualified. No current release GSM fix or gain is claimed.

### Follow-up numerical intervention

A separate two-worker diagnostic completed on physical0/1. CONTROL and
INTERVENTION each returned361 IDs, terminal EOS248046, finish `stop` and no
stop reason. Their first output difference remained offset58: token271 became198.
Both TP workers bind it to Target9/query/logit row9, committed prefix129,
output offset before49, proposal8/N48 and slot7/generation1 through real sample
and commit: CONTROL top271/198 has21.875/21.75; INTERVENTION top198/271 ties
at21.75/21.75, changing the actual argmax271→198.
On each TP worker, the intervention replaced the common33 rows of the selected
layer0 projection with its same-operand33-row result, retaining the extra16
actual rows. Local operand/native-output checks passed. T2 accepted SSM/conv
writes were connected by address and value to the real T3 reads.

This is causal propagation evidence: a controlled local numerical perturbation
reaches the later output argmax. Complete model committed-state equality was
not established; full-model same-S0 replay, same-N native/ON equivalence and a
unique earliest root cause remain unqualified. The intervention is not a
production correction: `GSM_output_equivalence_fixed=false`, qualified gain=null.
The actual execution exited0 and its diagnostic gates and full terminal contract
passed. Server evidence retains `ACTUAL_INTERVENTION_READBACK.json` and the
original prelaunch/host failures separately; no failed receipt was rewritten.
