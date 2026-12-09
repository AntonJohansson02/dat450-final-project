import io
import json
import sys
import tempfile
import tomllib
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import generate


def read_config(name: str) -> dict:
    path = Path(__file__).parent / "configs" / f"{name}.toml"
    return tomllib.loads(path.read_text(encoding="utf-8"))


class SamplingTests(unittest.TestCase):
    def test_benchmark_configs(self) -> None:
        thinking = read_config("benchmark")
        self.assertTrue(thinking["enable_thinking"])
        expected = dict(thinking, run_name="benchmark-no-thinking", enable_thinking=False)
        self.assertEqual(read_config("benchmark-no-thinking"), expected)

    def test_training_configs(self) -> None:
        thinking = read_config("medqa-train")
        self.assertTrue(thinking["enable_thinking"])
        self.assertEqual(thinking["prompt_template"], read_config("benchmark")["prompt_template"])
        expected = dict(thinking, run_name="medqa-train-no-thinking", enable_thinking=False, questions_per_chunk=1000)
        self.assertEqual(read_config("medqa-train-no-thinking"), expected)

    def test_seed_ranges_do_not_overlap(self) -> None:
        config = {"seed": 17, "samples_per_question": 5}
        self.assertEqual(generate.question_seed(config, 0), 17)
        self.assertEqual(generate.question_seed(config, 1), 22)
        self.assertEqual(generate.question_seed(config, 100), 517)

    def test_single_token_required(self) -> None:
        tokenizer = Mock()
        tokenizer.encode.return_value = [1, 2]
        with self.assertRaisesRegex(ValueError, "single token"):
            generate.single_token_id(tokenizer, " A")

    def test_generation_requests_the_configured_letters_and_saves_scores(self) -> None:
        config = read_config("benchmark")
        options = {"A": "red", "B": "green", "C": "blue", "D": "yellow"}
        question = {"question": "Which colour?", "options": options, "answer_idx": "B"}
        model = Mock()
        tokenizer = model.get_tokenizer.return_value
        tokenizer.encode.side_effect = lambda text, add_special_tokens: [
            {"</think>": 8, " A": 1, " B": 2, " C": 3, " D": 4}[text]
        ]
        scores = {token: SimpleNamespace(logprob=-float(token)) for token in range(1, 5)}
        output = SimpleNamespace(
            token_ids=[8, 2], logprobs=[{8: SimpleNamespace(logprob=-0.1)}, scores],
            finish_reason="stop", text="</think> B", index=0,
        )
        model.generate.return_value = [SimpleNamespace(prompt_token_ids=[10], outputs=[output])]
        self.enterContext(patch.dict(sys.modules, {"vllm": SimpleNamespace(SamplingParams=SimpleNamespace)}))
        records = generate.generate_chunk(model, [question], 3, config, {})
        params = model.generate.call_args.args[1][0]
        self.assertEqual(params.logprob_token_ids, [1, 2, 3, 4])
        self.assertEqual(params.seed, 15)
        self.assertEqual(records[0]["output_logprobs"], [-0.1, -2.0])
        self.assertEqual(records[0]["option_logprobs"], [[-1.0, -2.0, -3.0, -4.0]])

        no_thinking = read_config("benchmark-no-thinking")
        stop_scores = {**scores, 7: SimpleNamespace(logprob=-0.4)}
        output.token_ids = [2, 7]
        output.logprobs = [scores, stop_scores]
        output.text = " B"
        records = generate.generate_chunk(model, [question], 3, no_thinking, {})
        self.assertFalse(tokenizer.apply_chat_template.call_args.kwargs["enable_thinking"])
        self.assertEqual(records[0]["output_logprobs"], [-2.0, -0.4])
        self.assertEqual(records[0]["option_logprobs"], [[-1.0, -2.0, -3.0, -4.0]] * 2)

    def test_scores_follow_sampled_ids_through_the_stop_token(self) -> None:
        sample = SimpleNamespace(
            token_ids=(9, 8, 2, 7),
            finish_reason="stop",
            logprobs=[
                {9: SimpleNamespace(logprob=-0.1)},
                {8: SimpleNamespace(logprob=-0.2)},
                {1: SimpleNamespace(logprob=-1.5), 2: SimpleNamespace(logprob=-0.3)},
                {1: SimpleNamespace(logprob=-5.0), 2: SimpleNamespace(logprob=-6.0), 7: SimpleNamespace(logprob=-0.4)},
            ],
        )
        scores = generate.token_scores(sample, 8, [1, 2])
        self.assertEqual(scores["output_token_ids"], [9, 8, 2, 7])
        self.assertEqual(scores["output_logprobs"], [-0.1, -0.2, -0.3, -0.4])
        self.assertEqual(scores["option_logprobs"], [[-1.5, -0.3], [-5.0, -6.0]])

    def test_truncated_or_missing_delimiter(self) -> None:
        for reason, delimiter in [("length", 8), ("length", None), ("stop", 99)]:
            sample = SimpleNamespace(
                token_ids=[8, 7],
                logprobs=[{8: SimpleNamespace(logprob=-1.0)}, {7: SimpleNamespace(logprob=-2.0)}],
                finish_reason=reason,
            )
            scores = generate.token_scores(sample, delimiter, [1, 2])
            self.assertEqual(scores["option_logprobs"], [])
            self.assertEqual(scores["output_logprobs"], [-1.0, -2.0])

    def test_missing_scores_fail(self) -> None:
        for scores in [None, []]:
            sample = SimpleNamespace(token_ids=[3], logprobs=scores)
            with self.assertRaisesRegex(ValueError, "logprob"):
                generate.token_scores(sample, 8, [1, 2])


class ChunkTests(unittest.TestCase):
    def setUp(self) -> None:
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.run_dir = Path(temporary.name)
        self.config = {
            "run_name": "example",
            "hf_dataset_repo": "example/traces",
            "question_count": 3,
            "questions_per_chunk": 1,
            "samples_per_question": 5,
            "upload_attempts": 3,
            "upload_retry_seconds": 0,
        }
        self.records = [{"question_index": 0, "sample_index": index} for index in range(5)]
        self.chunk = self.run_dir / "chunk-00000.jsonl"
        self.api = Mock()
        self.messages = io.StringIO()
        self.enterContext(redirect_stdout(self.messages))

    def test_final_partial_chunk(self) -> None:
        config = dict(self.config, question_count=10178, questions_per_chunk=100)
        records = [
            {"question_index": question, "sample_index": sample}
            for question in range(10100, 10178)
            for sample in range(5)
        ]
        generate.validate_chunk(records, 101, config)
        with self.assertRaises(ValueError):
            generate.validate_chunk(records[:-1], 101, config)

    def test_duplicate_extra_or_unexpected_sample(self) -> None:
        for records in [
            self.records[:-1] + [self.records[0]],
            self.records + [self.records[0]],
            self.records[:-1] + [{"question_index": 0, "sample_index": 5}],
            self.records[:-1] + [{"question_index": 1, "sample_index": 4}],
        ]:
            with self.assertRaises(ValueError):
                generate.validate_chunk(records, 0, self.config)

    def test_resume_retries_only_finished_local_chunks(self) -> None:
        self.chunk.write_text("".join(json.dumps(record) + "\n" for record in self.records), encoding="utf-8")
        (self.run_dir / "chunk-00001.tmp").write_text("unfinished", encoding="utf-8")
        todo = generate.pending_chunks(self.config, self.run_dir, self.api, {"chunk-00002.jsonl"}, 0, 1)
        self.assertEqual(todo, [1])
        self.api.upload_file.assert_called_once()
        self.assertEqual(self.api.upload_file.call_args.kwargs["path_in_repo"], "example/chunk-00000.jsonl")
        self.api.hf_hub_download.assert_not_called()

    def test_incomplete_chunk_never_uploaded(self) -> None:
        self.chunk.write_text(json.dumps(self.records[0]), encoding="utf-8")
        with self.assertRaises(ValueError):
            generate.pending_chunks(self.config, self.run_dir, self.api, set(), 0, 1)
        self.api.upload_file.assert_not_called()

    def test_retry_success(self) -> None:
        self.api.upload_file.side_effect = [OSError("offline"), OSError("timeout"), None]
        generate.upload(self.api, self.config, self.chunk)
        self.assertEqual(self.api.upload_file.call_count, 3)
        self.assertEqual(self.messages.getvalue().count("failed"), 2)

    def test_retry_exhausted(self) -> None:
        self.api.upload_file.side_effect = OSError("offline")
        with self.assertRaisesRegex(OSError, "offline"):
            generate.upload(self.api, self.config, self.chunk)
        self.assertEqual(self.api.upload_file.call_count, 3)
        self.assertEqual(self.messages.getvalue().count("failed"), 3)

    def test_check_write_access_before_resuming(self) -> None:
        self.api.auth_check.side_effect = PermissionError("read only")
        with self.assertRaises(PermissionError):
            generate.store_or_check_config(b"config", self.config, self.run_dir, self.api)
        self.api.auth_check.assert_called_once_with("example/traces", repo_type="dataset", write=True)
        self.api.upload_file.assert_not_called()

    def test_config_mismatch(self) -> None:
        saved = self.run_dir / "config.toml"
        saved.write_bytes(b"old")
        with self.assertRaises(SystemExit):
            generate.store_or_check_config(b"new", self.config, self.run_dir, None)
        self.api.list_repo_files.return_value = ["example/config.toml"]
        self.api.hf_hub_download.return_value = str(saved)
        with self.assertRaises(SystemExit):
            generate.store_or_check_config(b"new", self.config, self.run_dir / "other", self.api)
        self.api.upload_file.assert_not_called()

    def test_deadline_stops_before_next_chunk(self) -> None:
        benchmark = Path(__file__).parent / "configs" / "benchmark.toml"
        config = tomllib.loads(benchmark.read_text(encoding="utf-8"))
        config.update(output_dir=str(self.run_dir), question_count=2, questions_per_chunk=1)
        self.enterContext(patch("generate.tomllib.loads", return_value=config))
        args = ["generate.py", str(benchmark), "--worker", "0", "--workers", "1", "--stop-after-minutes", "1"]
        modules = {
            "torch": SimpleNamespace(cuda=Mock(), __version__="test"),
            "vllm": SimpleNamespace(LLM=Mock(), __version__="test"),
            "datasets": SimpleNamespace(load_dataset=Mock(return_value=[{}, {}])),
        }
        self.enterContext(patch.dict(sys.modules, modules))
        self.enterContext(patch.object(sys, "argv", args))
        self.enterContext(patch.dict(generate.os.environ))
        self.enterContext(patch("generate.time.monotonic", side_effect=[0, 1, 2, 61, 62]))
        records = [dict(record, output_tokens=1, output="test", finish_reason="stop") for record in self.records]
        with patch("generate.generate_chunk", return_value=records) as generate_chunk:
            generate.main()
        generate_chunk.assert_called_once()
        finished = self.run_dir / "benchmark" / "chunk-00000.jsonl"
        self.assertEqual(len(finished.read_text(encoding="utf-8").splitlines()), 5)
        self.assertIn("stopping before chunk-00001.jsonl", self.messages.getvalue())
