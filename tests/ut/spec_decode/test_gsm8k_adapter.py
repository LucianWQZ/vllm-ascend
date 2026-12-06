# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU-only population/cap admission; inference packages are never imported."""

import builtins
import contextlib
import copy
import importlib.util
import io
import json
import random
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[3]


def load(name, filename):
    spec = importlib.util.spec_from_file_location(name, ROOT / "benchmarks/amtb" / filename)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


adapter = load("_gsm8k_cap_cpu", "gsm8k_adapter.py")
runner = load("_gsm8k_runner_cpu", "run_columnmap.py")


class TestGSM8KCaps(unittest.TestCase):
    def population(self, cap=512, gsm_template="question-only"):
        rows = [{"question": f"Question {i}?", "answer": f"Private reasoning\n#### {i}"} for i in range(48)]
        return adapter.select_train16(rows, 19, list(range(4)), max_tokens=cap, gsm_template=gsm_template)

    def files(self, directory, requests, batches):
        reqs, groups = Path(directory) / "requests.json", Path(directory) / "batches.json"
        reqs.write_text(json.dumps(requests))
        groups.write_text(json.dumps(batches))
        return reqs, groups

    def test_cap_does_not_change_one_draw_questions_order_or_host_oracles(self):
        default = self.population()
        self.assertEqual(default[3], random.Random(19).sample(list(range(4, 48)), 16))
        self.assertEqual(default, self.population(512))
        for cap in (1024, 1536):
            actual = self.population(cap)
            self.assertEqual(actual[1:], default[1:])
            normalized = copy.deepcopy(actual[0])
            for request in normalized:
                self.assertEqual(request["sampling"], {"temperature": 0, "max_tokens": cap})
                request["sampling"]["max_tokens"] = 512
                self.assertNotIn("answer", request)
                self.assertNotIn("Private reasoning", request["text"])
            self.assertEqual(normalized, default[0])
        for cap in (True, 0, 513, 2048, 1536.0):
            with self.subTest(cap=cap), self.assertRaises(ValueError):
                self.population(cap)

    def test_real_population_loader_accepts_only_the_selected_uniform_cap(self):
        with tempfile.TemporaryDirectory() as directory:
            for cap in adapter.MAX_TOKEN_CAPS:
                requests, batches, _, _ = self.population(cap)
                paths = self.files(directory, requests, batches)
                self.assertEqual(runner.load_population(*paths, None, "gsm8k-natural", cap)[:2], (requests, batches))
                if cap != 512:
                    with self.assertRaisesRegex(ValueError, "Explicit GSM8K cap"):
                        runner.load_population(*paths, None, "gsm8k-natural")
            for bad in ("mixed_cap", "temperature", "extra_sampling", "boolean_cap", "answer", "changed_prompt"):
                requests, batches, _, _ = self.population(1536)
                if bad == "mixed_cap":
                    requests[0]["sampling"]["max_tokens"] = 512
                elif bad == "temperature":
                    requests[0]["sampling"]["temperature"] = 0.1
                elif bad == "extra_sampling":
                    requests[0]["sampling"]["top_p"] = 1
                elif bad == "boolean_cap":
                    requests[0]["sampling"]["max_tokens"] = True
                elif bad == "answer":
                    requests[0]["answer"] = "Host-only answer must not enter requests"
                else:
                    requests[0]["text"] += "Changed"
                paths = self.files(directory, requests, batches)
                with self.subTest(bad=bad), self.assertRaises(ValueError):
                    runner.load_population(*paths, None, "gsm8k-natural", 1536)

    def test_actual_cpu_codec_reads_cap_and_rejects_whole_overcontext_population(self):
        from tokenizers import Tokenizer, models, pre_tokenizers

        with tempfile.TemporaryDirectory() as directory:
            codec, template = Path(directory) / "tokenizer.json", Path(directory) / "template.jinja"
            tokenizer = Tokenizer(models.WordLevel({"[UNK]": 0, "word": 1}, unk_token="[UNK]"))
            tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
            tokenizer.save(str(codec))
            template.write_text("{{ messages[0].content }}")
            requests = self.population()[0]
            for cap in adapter.MAX_TOKEN_CAPS:
                for request in requests:
                    request["sampling"]["max_tokens"] = cap
                result = adapter.tokenizer_admission(requests, codec, template)
                self.assertTrue(result["passed"])
                self.assertEqual({r["cap"] for r in result["requests"]}, {cap})
            requests = requests[:2]
            for request, count in zip(requests, (463, 464)):
                request["text"] = " ".join(["word"] * count)
                request["question_sha256"] = adapter.sha(request["text"])
            result = adapter.tokenizer_admission(requests, codec, template)
            self.assertFalse(result["passed"])
            self.assertEqual([r["input_token_count"] for r in result["requests"]], [463, 464])
            self.assertEqual([r["admitted"] for r in result["requests"]], [True, False])
            self.assertTrue(result["whole_population_retained"])
            self.assertFalse(result["resampling"])
            requests[0]["sampling"]["max_tokens"] = 512
            with self.assertRaisesRegex(ValueError, "uniform cap"):
                adapter.tokenizer_admission(requests, "not-read", "not-read")

    def test_actual_parsers_keep_defaults_and_forward_explicit_caps(self):
        for module in (adapter, runner):
            with contextlib.redirect_stdout(io.StringIO()) as output:
                self.assertEqual(module.main([]), 0)
            default = json.loads(output.getvalue())
            self.assertEqual(default["input_reads"], 0)
            self.assertEqual(default["model_calls"], 0)
        for cap in adapter.MAX_TOKEN_CAPS:
            with (
                patch.object(adapter, "prepare", return_value={}) as prepare,
                contextlib.redirect_stdout(io.StringIO()),
            ):
                adapter.main(
                    [
                        "--prepare",
                        "--train",
                        "train",
                        "--exclude-official-ids",
                        "exclude",
                        "--output",
                        "out",
                        "--max-tokens",
                        str(cap),
                    ]
                )
            self.assertEqual(prepare.call_args.args[0].max_tokens, cap)
            with (
                patch.object(runner, "execute", return_value={}) as execute,
                contextlib.redirect_stdout(io.StringIO()),
            ):
                runner.main(["--run", "--workload", "gsm8k-natural", "--max-tokens", str(cap)])
            self.assertEqual(execute.call_args.args[0].max_tokens, cap)
        for module in (adapter, runner):
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as error:
                module.main(["--max-tokens", "2048"])
            self.assertEqual(error.exception.code, 2)

    def test_real_main_rejects_population_mismatch_before_sdk(self):
        sdk = ("torch", "torch_npu", "vllm", "vllm_ascend")
        before = {name: sys.modules[name] for name in sdk if name in sys.modules}
        original_import = builtins.__import__

        def no_sdk_import(name, *args, **kwargs):
            self.assertNotIn(name.partition(".")[0], sdk)
            return original_import(name, *args, **kwargs)

        requests, batches, _, _ = self.population(1536)
        requests[0]["sampling"]["max_tokens"] = 512
        with tempfile.TemporaryDirectory() as directory:
            reqs, groups = self.files(directory, requests, batches)
            with (
                patch.object(builtins, "__import__", side_effect=no_sdk_import),
                self.assertRaisesRegex(ValueError, "uniform cap"),
            ):
                runner.main(
                    [
                        "--run",
                        "--workload",
                        "gsm8k-natural",
                        "--max-tokens",
                        "1536",
                        "--model",
                        "unused",
                        "--draft",
                        "unused",
                        "--oracles",
                        "unopened",
                        "--requests",
                        str(reqs),
                        "--batches",
                        str(groups),
                        "--output",
                        str(Path(directory) / "not-created"),
                    ]
                )
            self.assertFalse((Path(directory) / "not-created").exists())
        self.assertEqual({name: sys.modules[name] for name in sdk if name in sys.modules}, before)

    def test_csv_sampling_contract_is_unchanged(self):
        oracle = load("_csv_cap_cpu", "generate_columnmap.py")
        requests, batches, _, _ = oracle.make_population(1, 19, 23)
        with tempfile.TemporaryDirectory() as directory:
            paths = self.files(directory, requests, batches)
            self.assertEqual(runner.load_population(*paths, oracle)[:2], (requests, batches))
            requests[0]["sampling"]["max_tokens"] = 1536
            paths = self.files(directory, requests, batches)
            with self.assertRaisesRegex(ValueError, "Greedy cap mismatch"):
                runner.load_population(*paths, oracle)

    def test_concise_template_keeps_questions_mapping_and_host_oracles(self):
        original = self.population(1536)
        self.assertEqual(original, self.population(1536, "question-only"))
        concise = self.population(1536, "concise-final-v1")
        self.assertEqual(concise[1:], original[1:])
        for prior, request in zip(original[0], concise[0]):
            restored = dict(request)
            for key in ("question_only", "prompt_template", "model_prompt_sha256"):
                restored.pop(key)
            self.assertEqual(restored, prior)
            self.assertFalse(request["question_only"])
            prompt = adapter.model_prompt(request)
            self.assertEqual(prompt, adapter.CONCISE_FINAL_INSTRUCTION + prior["text"])
            self.assertEqual(request["model_prompt_sha256"], adapter.sha(prompt))
            self.assertEqual(request["question_sha256"], adapter.sha(prior["text"]))
            self.assertNotEqual(request["model_prompt_sha256"], request["question_sha256"])
            self.assertNotIn("Private reasoning", prompt)
            self.assertEqual(set(request["sampling"]), {"temperature", "max_tokens"})
        changed_answers = [
            {"question": f"Question {i}?", "answer": f"Different private answer\n#### {90000 + i}"} for i in range(48)
        ]
        changed = adapter.select_train16(changed_answers, 19, range(4), 1536, "concise-final-v1")
        self.assertEqual(changed[0], concise[0])
        self.assertNotEqual(changed[2], concise[2])

    def test_actual_render_uses_only_question_and_frozen_instruction(self):
        class Tokenizer:
            def apply_chat_template(self, messages, **kwargs):
                self.messages, self.kwargs = messages, kwargs
                return [1, 2, 3]

        tokenizer = Tokenizer()
        for template in adapter.GSM8K_TEMPLATES:
            request = self.population(1536, template)[0][0]
            self.assertEqual(runner.render(tokenizer, request), [1, 2, 3])
            self.assertEqual(tokenizer.messages, [{"role": "user", "content": adapter.model_prompt(request)}])
            self.assertFalse(tokenizer.kwargs["enable_thinking"])
            self.assertFalse(tokenizer.kwargs["return_dict"])
        runner.render(tokenizer, {"text": "unchanged CSV input"})
        self.assertEqual(tokenizer.messages, [{"role": "user", "content": "unchanged CSV input"}])

    def test_explicit_template_loader_rejects_tampering_or_mixed_population(self):
        with tempfile.TemporaryDirectory() as directory:
            requests, batches, _, _ = self.population(1536, "concise-final-v1")
            paths = self.files(directory, requests, batches)
            actual = runner.load_population(*paths, None, "gsm8k-natural", 1536, "concise-final-v1")
            self.assertEqual(actual[:2], (requests, batches))
            with self.assertRaisesRegex(ValueError, "References must remain|template"):
                runner.load_population(*paths, None, "gsm8k-natural", 1536)
            for bad in ("unknown", "prompt_hash", "question", "answer", "missing_hash", "mixed"):
                changed = copy.deepcopy(requests)
                if bad == "unknown":
                    changed[0]["prompt_template"] = "arbitrary-instructions"
                elif bad == "prompt_hash":
                    changed[0]["model_prompt_sha256"] = adapter.sha("changed instruction")
                elif bad == "question":
                    changed[0]["text"] += " changed"
                elif bad == "answer":
                    changed[0]["answer"] = "Host-only secret"
                elif bad == "missing_hash":
                    changed[0].pop("model_prompt_sha256")
                else:
                    changed[0] = self.population(1536)[0][0]
                paths = self.files(directory, changed, batches)
                with self.subTest(bad=bad), self.assertRaises(ValueError):
                    runner.load_population(*paths, None, "gsm8k-natural", 1536, "concise-final-v1")
        with self.assertRaisesRegex(ValueError, "Unknown GSM8K"):
            self.population(1536, "arbitrary-instructions")
        request = self.population(1536, "concise-final-v1")[0][0]
        with (
            patch.object(adapter, "CONCISE_FINAL_INSTRUCTION", "Changed fixed instruction\n"),
            self.assertRaises(ValueError),
        ):
            adapter.model_prompt(request)

    def test_concise_codec_and_final_answer_extraction(self):
        from tokenizers import Tokenizer, models

        with tempfile.TemporaryDirectory() as directory:
            codec, template = Path(directory) / "tokenizer.json", Path(directory) / "template.jinja"
            Tokenizer(models.WordLevel({"[UNK]": 0}, unk_token="[UNK]")).save(str(codec))
            template.write_text("{{ messages[0].content }}")
            requests = self.population(1536, "concise-final-v1")[0]
            admission = adapter.tokenizer_admission(requests, codec, template)
            self.assertTrue(admission["passed"])
            for request, observed in zip(requests, admission["requests"]):
                self.assertEqual(observed["question_sha256"], request["question_sha256"])
                self.assertEqual(observed["rendered_sha256"], request["model_prompt_sha256"])
            self.assertEqual(admission["SDK_imports"], 0)
        self.assertTrue(adapter.score("A brief calculation.\n#### 42", "private reasoning\n#### 42")["passed"])
        self.assertEqual(adapter.extract_prediction("#### -1,234.5"), (adapter.Decimal("-1234.5"), "final_hash_marker"))

    def test_template_parsers_remain_explicit_and_default_dry(self):
        self.assertEqual(adapter.GSM8K_TEMPLATES, runner.GSM8K_TEMPLATES)
        with patch.object(adapter, "prepare", return_value={}) as prepare, contextlib.redirect_stdout(io.StringIO()):
            adapter.main(
                [
                    "--prepare",
                    "--train",
                    "unused",
                    "--exclude-official-ids",
                    "unused",
                    "--output",
                    "unused",
                    "--max-tokens",
                    "1536",
                    "--gsm-template",
                    "concise-final-v1",
                ]
            )
        self.assertEqual(prepare.call_args.args[0].gsm_template, "concise-final-v1")
        with patch.object(runner, "execute", return_value={}) as execute, contextlib.redirect_stdout(io.StringIO()):
            runner.main(["--run", "--workload", "gsm8k-natural", "--gsm-template", "concise-final-v1"])
        self.assertEqual(execute.call_args.args[0].gsm_template, "concise-final-v1")
        for module in (adapter, runner):
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as error:
                module.main(["--gsm-template", "unknown"])
            self.assertEqual(error.exception.code, 2)


if __name__ == "__main__":
    unittest.main()
