#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GSM8K train16 CPU adapter. Default reads/writes nothing; never imports a model."""

import argparse
import contextlib
import hashlib
import io
import json
import random
import unittest
from decimal import Decimal, InvalidOperation
from pathlib import Path
from unittest.mock import patch

import regex as re

COMMIT = "3101c7d5072418e28b9008a6636bde82a006892c"
TRAIN_SHA = "17f347dc51477c50d4efb83959dbb7c56297aba886e5544ee2aaed3024813465"
TEST_SHA = "3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14"
MAX_TOKEN_CAPS = (512, 1024, 1536)
GSM8K_TEMPLATES = ("question-only", "concise-final-v1")
CONCISE_FINAL_INSTRUCTION = (
    "Solve the problem with a brief calculation. End with exactly one final line of the form #### <number>.\n\n"
)
NUMBER = r"[-+]?(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\.[0-9]+)?"


def require(value, message):
    if not value:
        raise ValueError(message)


def sha(text):
    return hashlib.sha256(text.encode("utf8")).hexdigest()


def format_question(question, template="question-only"):
    require(type(template) is str and template in GSM8K_TEMPLATES, "Unknown GSM8K prompt template")
    require(type(question) is str and question.strip(), "Original question required")
    return question if template == "question-only" else CONCISE_FINAL_INSTRUCTION + question


def model_prompt(request):
    """Keep official question identity separate from the exact model user content."""
    question, template = request["text"], request.get("prompt_template", "question-only")
    prompt = format_question(question, template)
    require(sha(question) == request["question_sha256"], "Original question hash differs")
    require(request.get("question_only", True) is (template == "question-only"), "Question-only marker differs")
    require(
        template == "question-only" or "model_prompt_sha256" in request,
        "Research template requires a separate model prompt hash",
    )
    require(request.get("model_prompt_sha256", sha(prompt)) == sha(prompt), "Model prompt hash differs")
    return prompt


def numeric(text):
    text = text.strip()
    require(re.fullmatch(NUMBER, text) is not None, "One exact signed decimal scalar required")
    value = Decimal(text.replace(",", ""))
    require(value.is_finite(), "Finite scalar required")
    return value


def extract_reference(answer):
    require(type(answer) is str and answer.count("####") == 1, "Official final-answer delimiter required")
    return numeric(answer.split("####", 1)[1])


def extract_prediction(text):
    require(type(text) is str and text.strip(), "Nonempty output required")
    require(not any(c in text for c in ("−", "＋", "٫", "٬")), "Unsupported numeric notation")
    if "####" in text:
        require(text.count("####") == 1, "Ambiguous final-answer markers")
        return numeric(text.split("####", 1)[1]), "final_hash_marker"
    boxed = re.findall(r"\\boxed\{([^{}]+)\}", text)
    if boxed:
        return numeric(boxed[-1]), "last_boxed_scalar"
    tokens = re.findall(NUMBER, text)
    require(tokens, "No numeric prediction")
    # This fallback is explicitly a heuristic; keep its method in every score.
    return numeric(tokens[-1]), "last_numeric_token_heuristic"


def score(prediction, official_answer):
    wanted = extract_reference(official_answer)
    try:
        actual, method = extract_prediction(prediction)
    except (ValueError, InvalidOperation) as exc:
        return {
            "passed": False,
            "parse_passed": False,
            "extraction_method": None,
            "reason": str(exc),
            "numeric_equality_only": True,
        }
    return {
        "passed": actual == wanted,
        "parse_passed": True,
        "extraction_method": method,
        "numeric_equality_only": True,
        "predicted_scalar": str(actual),
        "expected_scalar": str(wanted),
    }


def indices_sha(indices):
    return hashlib.sha256(json.dumps(indices, separators=(",", ":")).encode("ascii")).hexdigest()


def load_exclusions(path):
    raw = Path(path).read_bytes()
    data = json.loads(raw)
    require(
        data["schema"] == "public-gsm8k-official-ID-exclusions-v1"
        and data["official_commit"] == COMMIT
        and data["train_sha256"] == TRAIN_SHA,
        "Exclusions must refer to the same complete official train source",
    )
    excluded = data["excluded_official_indices_zero_based"]["train"]
    require(
        type(excluded) is list
        and excluded == sorted(set(excluded))
        and all(type(i) is int and 0 <= i < 7473 for i in excluded),
        "Sorted unique official train IDs required",
    )
    return excluded, hashlib.sha256(raw).hexdigest()


def uniform_sampling_cap(requests):
    """One explicit greedy cap for the complete, unfiltered population."""
    require(type(requests) is list and requests, "Nonempty GSM8K population required")
    caps = set()
    for request in requests:
        sampling = request["sampling"]
        require(
            type(sampling) is dict
            and set(sampling) == {"temperature", "max_tokens"}
            and type(sampling["temperature"]) in (int, float)
            and sampling["temperature"] == 0
            and type(sampling["max_tokens"]) is int
            and sampling["max_tokens"] in MAX_TOKEN_CAPS,
            "GSM8K requires temperature0 and cap512/1024/1536",
        )
        caps.add(sampling["max_tokens"])
    require(len(caps) == 1, "Whole GSM8K population must use one uniform cap")
    return caps.pop()


def validate_service_inputs(requests):
    """Validate question-only runtime data; official answers remain offline.

    This checks the frozen request identity and uniform generation contract. It
    does not claim that a model's generated mathematics is correct.
    """
    cap = uniform_sampling_cap(requests)
    allowed = {
        "group",
        "source_index",
        "source_split",
        "question_sha256",
        "text",
        "sampling",
        "question_only",
        "prompt_template",
        "model_prompt_sha256",
        "official_data_sha256",
    }
    seen, templates, splits = set(), set(), set()
    for request in requests:
        require(set(request) <= allowed, "Runtime GSM8K inputs cannot contain answers or extra routing fields")
        require(type(request.get("group")) is str and request["group"], "Explicit request group required")
        split, index = request.get("source_split"), request.get("source_index")
        require(split in ("train", "test"), "Official GSM8K train/test identity required")
        require(
            type(index) is int and 0 <= index < (7473 if split == "train" else 1319),
            "Official zero-based GSM8K source index required",
        )
        require((split, index) not in seen, "Repeated official question in one service population")
        seen.add((split, index))
        splits.add(split)
        expected_sha = TRAIN_SHA if split == "train" else TEST_SHA
        require(
            request.get("official_data_sha256", expected_sha) == expected_sha,
            "Official data hash differs from the pinned source",
        )
        model_prompt(request)
        templates.add(request.get("prompt_template", "question-only"))
    require(len(splits) == 1 and len(templates) == 1, "One split and one template per population required")
    template = templates.pop()
    return dict(
        workload="gsm8k",
        split=splits.pop(),
        template=template,
        max_tokens=cap,
        profile_scope=f"gsm8k-natural-v1/{template}/cap{cap}",
        mathematical_accuracy_evaluated=False,
    )


def select_train16(rows, seed, excluded_indices=(), max_tokens=512, gsm_template="question-only"):
    require(type(max_tokens) is int and max_tokens in MAX_TOKEN_CAPS, "GSM8K cap must be512/1024/1536")
    require(gsm_template in GSM8K_TEMPLATES, "Unknown GSM8K prompt template")
    require(type(seed) is int and seed >= 0, "Explicit nonnegative seed required")
    excluded = set(excluded_indices)
    require(all(type(i) is int and 0 <= i < len(rows) for i in excluded), "Unknown excluded source ID")
    eligible = [i for i in range(len(rows)) if i not in excluded]
    require(len(eligible) >= 16, "At least sixteen eligible source questions required")
    indices = random.Random(seed).sample(eligible, 16)
    requests, oracles = [], []
    for position, source_index in enumerate(indices):
        source = rows[source_index]
        question, reference = source["question"], source["answer"]
        require(type(question) is str and question.strip(), "Original question required")
        extract_reference(reference)
        group = f"PUBLIC_GSM8K_TRAIN_B{position // 8:02d}_P{position % 8}"
        requests.append(
            {
                "group": group,
                "source_index": source_index,
                "source_split": "train",
                "question_sha256": sha(question),
                "text": question,
                "sampling": {"temperature": 0, "max_tokens": max_tokens},
            }
        )
        if gsm_template != "question-only":
            requests[-1].update(
                question_only=False,
                prompt_template=gsm_template,
                model_prompt_sha256=sha(format_question(question, gsm_template)),
            )
        oracles.append(
            {
                "group": group,
                "question_sha256": sha(question),
                "official_answer_host_only": reference,
                "official_answer_sha256": sha(reference),
            }
        )
    batches = [
        {"id": f"PUBLIC_GSM8K_TRAIN_B{i:02d}", "groups": [r["group"] for r in requests[i * 8 : (i + 1) * 8]]}
        for i in range(2)
    ]
    return requests, batches, oracles, indices


def tokenizer_admission(requests, tokenizer_json, chat_template):
    """Optional CPU codec check; imports no inference framework or device SDK."""
    cap = uniform_sampling_cap(requests)
    templates = {request.get("prompt_template", "question-only") for request in requests}
    require(len(templates) == 1, "Whole GSM8K population must use one prompt template")
    template_id = templates.pop()
    import jinja2
    import tokenizers
    from jinja2.sandbox import ImmutableSandboxedEnvironment

    tokenizer_path, template_path = Path(tokenizer_json), Path(chat_template)
    tokenizer = tokenizers.Tokenizer.from_file(str(tokenizer_path))
    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=["jinja2.ext.loopcontrols"])

    def raise_exception(message):
        raise ValueError(message)

    env.globals["raise_exception"] = raise_exception
    template = env.from_string(template_path.read_text())
    records = []
    for request in requests:
        rendered = template.render(
            messages=[{"role": "user", "content": model_prompt(request)}],
            add_generation_prompt=True,
            enable_thinking=False,
        )
        ids = tokenizer.encode(rendered, add_special_tokens=False).ids
        records.append(
            {
                "group": request["group"],
                "source_index": request["source_index"],
                "question_sha256": request["question_sha256"],
                "rendered_sha256": sha(rendered),
                "input_token_ids": ids,
                "input_token_count": len(ids),
                "cap": cap,
                "native_state_slots": 49,
                "context": 2048,
                "admitted": len(ids) + cap + 49 <= 2048,
            }
        )
    return {
        "schema": "public-gsm8k-train16-CPU-tokenizer-admission-v1",
        "passed": all(row["admitted"] for row in records),
        "requests": records,
        "tokenizer_json_sha256": hashlib.sha256(tokenizer_path.read_bytes()).hexdigest(),
        "chat_template_sha256": hashlib.sha256(template_path.read_bytes()).hexdigest(),
        "tokenizers_version": tokenizers.__version__,
        "jinja2_version": jinja2.__version__,
        "messages": "one unchanged question-only user message"
        if template_id == "question-only"
        else "one verbatim question with a fixed zero-shot format instruction",
        "enable_thinking": False,
        "add_generation_prompt": True,
        "add_special_tokens": False,
        "whole_population_retained": True,
        "resampling": False,
        "SDK_imports": 0,
        "model_calls": 0,
        "actual_model_or_profile_admission": "NOT_QUALIFIED_BY_CPU_CODEC",
    }


def prepare(args):
    content = Path(args.train).read_bytes()
    require(hashlib.sha256(content).hexdigest() == TRAIN_SHA, "Exact official train hash required")
    rows = [json.loads(line) for line in content.splitlines() if line.strip()]
    require(len(rows) == 7473, "Complete official train source required")
    excluded, exclusion_sha = load_exclusions(args.exclude_official_ids)
    eligible = [i for i in range(len(rows)) if i not in set(excluded)]
    requests, batches, oracles, indices = select_train16(rows, args.seed, excluded, args.max_tokens, args.gsm_template)
    payloads = {"requests.json": requests, "batches.json": batches, "oracles.json": oracles}
    require(bool(args.tokenizer_json) == bool(args.chat_template), "Pass both CPU codec files or neither")
    admission = None
    if args.tokenizer_json:
        admission = tokenizer_admission(requests, args.tokenizer_json, args.chat_template)
        payloads["TOKENIZATION_ADMISSION.json"] = admission
    encoded = {k: (json.dumps(v, indent=2, ensure_ascii=False) + "\n").encode("utf8") for k, v in payloads.items()}
    metadata = {
        "schema": "public-gsm8k-train16-preparation-v2",
        "qualification": (
            "CPU_TOKENIZER_PASSED_MODEL_AND_PROFILE_PENDING"
            if admission and admission["passed"]
            else "WHOLE_POPULATION_TOKENIZER_REJECTED"
            if admission
            else "TOKENIZATION_AND_SOURCE_PROFILE_ADMISSION_PENDING"
        ),
        "official_commit": COMMIT,
        "source_train_sha256": TRAIN_SHA,
        "seed": args.seed,
        "sampling": {"temperature": 0, "max_tokens": args.max_tokens},
        "selection": (
            "random.Random(seed).sample(ascending official train IDs minus frozen exclusions,16), returned order"
        ),
        "excluded_official_indices_zero_based": excluded,
        "eligible_count": len(eligible),
        "eligible_ordered_indices_sha256": indices_sha(eligible),
        "exclusion_file": {"path": Path(args.exclude_official_ids).name, "sha256": exclusion_sha},
        "known_prepared_train_ID_overlap": len(set(indices).intersection(excluded)),
        "globally_historical_unseen_claim": False,
        "unknown_old40_split_or_IDs_resolved": False,
        "source_indices_zero_based": indices,
        "distinct_questions": 16,
        "cohorts": 2,
        "question_only_prompt": args.gsm_template == "question-only",
        "references_sent_to_model": False,
        "length_or_answer_filtering": False,
        "resampling": False,
        "fresh_HELD_claim": False,
        "model_calls": 0,
        "files": {k: hashlib.sha256(v).hexdigest() for k, v in encoded.items()},
    }
    if args.gsm_template != "question-only":
        metadata.update(
            prompt_template=args.gsm_template,
            prompt_instruction_sha256=sha(CONCISE_FINAL_INSTRUCTION),
        )
    encoded["metadata.json"] = (json.dumps(metadata, indent=2) + "\n").encode()
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=False)
    for name, value in encoded.items():
        with (out / name).open("xb") as stream:
            stream.write(value)
    return {
        "output": str(out),
        "distinct_questions": 16,
        "model_calls": 0,
        "passed": admission["passed"] if admission else None,
        "qualification": metadata["qualification"],
    }


class SelfCheck(unittest.TestCase):
    def test_signed_decimal_and_commas(self):
        self.assertTrue(score("\\boxed{-1,234.50}", "explanation\n#### -1234.5")["passed"])
        self.assertFalse(score("1234", "#### -1234")["passed"])
        self.assertTrue(score("Reasoning ends with 0.25 dollars.", "#### 0.250")["passed"])
        self.assertEqual(score("#### 42", "#### 42")["extraction_method"], "final_hash_marker")

    def test_ambiguous_or_malformed_rejected(self):
        for text in ("", "not a number", "#### 1 #### 2", "\\boxed{1/2}", "−2"):
            self.assertFalse(score(text, "#### 2")["parse_passed"])

    def test_question_only_and_no_length_filter(self):
        rows = [{"question": "Q" * (i + 1), "answer": f"private rationale\n#### {i}"} for i in range(32)]
        requests, batches, oracles, indices = select_train16(rows, 19)
        self.assertEqual(indices, random.Random(19).sample(range(32), 16))
        self.assertEqual([len(b["groups"]) for b in batches], [8, 8])
        for req, ref in zip(requests, oracles):
            self.assertEqual(req["text"], rows[req["source_index"]]["question"])
            self.assertNotIn("answer", req)
            self.assertNotIn("private rationale", req["text"])
            self.assertEqual(ref["question_sha256"], req["question_sha256"])

    def test_exclusion_before_one_sample(self):
        rows = [{"question": f"Q{i}", "answer": f"#### {i}"} for i in range(48)]
        excluded = list(range(12))
        requests, _, _, indices = select_train16(rows, 20261205, excluded)
        self.assertEqual(indices, random.Random(20261205).sample(list(range(12, 48)), 16))
        self.assertFalse(set(indices).intersection(excluded))
        self.assertEqual([r["text"] for r in requests], [rows[i]["question"] for i in indices])
        with self.assertRaises(ValueError):
            select_train16(rows, 1, list(range(40)))
        with self.assertRaises(ValueError):
            select_train16(rows, 1, [48])

    def test_default_zero_io(self):
        with (
            patch.object(Path, "read_bytes", side_effect=AssertionError("input read")),
            patch.object(Path, "mkdir", side_effect=AssertionError("output created")),
            contextlib.redirect_stdout(io.StringIO()) as output,
        ):
            self.assertEqual(main([]), 0)
        self.assertEqual(json.loads(output.getvalue())["status"], "PENDING_TRAIN16_ADMISSION")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--prepare", action="store_true")
    mode.add_argument("--self-test", action="store_true")
    parser.add_argument("--train", type=Path)
    parser.add_argument("--seed", type=int, default=20261205)
    parser.add_argument("--max-tokens", type=int, choices=MAX_TOKEN_CAPS, default=512)
    parser.add_argument("--gsm-template", choices=GSM8K_TEMPLATES, default="question-only")
    parser.add_argument("--exclude-official-ids", type=Path)
    parser.add_argument("--tokenizer-json", type=Path)
    parser.add_argument("--chat-template", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    if args.self_test:
        result = unittest.TextTestRunner(verbosity=1).run(unittest.defaultTestLoader.loadTestsFromTestCase(SelfCheck))
        return 0 if result.wasSuccessful() else 1
    if args.prepare:
        require(
            args.train and args.output and args.exclude_official_ids,
            "Explicit official --train, --exclude-official-ids and fresh --output required",
        )
        value = prepare(args)
    else:
        value = {
            "status": "PENDING_TRAIN16_ADMISSION",
            "seed": args.seed,
            "official_train_sha256": TRAIN_SHA,
            "input_reads": 0,
            "model_calls": 0,
        }
    print(json.dumps(value, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
