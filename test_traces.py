import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import traces

CONFIG = """question_count = 3
questions_per_chunk = 2
samples_per_question = 2
"""


def write_chunk(run_dir: Path, name: str, question_indices: list[int]) -> None:
    with (run_dir / name).open("w", encoding="utf-8") as file:
        for question_index in question_indices:
            for sample_index in range(2):
                record = {
                    "question_index": question_index,
                    "sample_index": sample_index,
                }
                file.write(json.dumps(record) + "\n")


class ReadRunTests(unittest.TestCase):
    def setUp(self) -> None:
        self.download_dir = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.run_dir = self.download_dir / "test-run"
        self.run_dir.mkdir()
        (self.run_dir / "config.toml").write_text(CONFIG, encoding="utf-8")
        download = patch.object(
            traces,
            "snapshot_download",
            return_value=str(self.download_dir),
        )
        self.download = self.enterContext(download)

    def test_reads_every_chunk_in_order(self) -> None:
        write_chunk(self.run_dir, "chunk-00000.jsonl", [0, 1])
        write_chunk(self.run_dir, "chunk-00001.jsonl", [2])
        run_config, records = traces.read_run("org/repo", "abc123", "test-run")
        self.assertEqual(run_config["question_count"], 3)
        pairs = []
        for record in records:
            pairs.append((record["question_index"], record["sample_index"]))
        self.assertEqual(pairs, [(0, 0), (0, 1), (1, 0), (1, 1), (2, 0), (2, 1)])
        self.download.assert_called_once_with(
            "org/repo",
            repo_type="dataset",
            revision="abc123",
            allow_patterns="test-run/*",
        )

    def test_chunks_are_read_and_checked_one_at_a_time(self) -> None:
        write_chunk(self.run_dir, "chunk-00000.jsonl", [0, 1])
        write_chunk(self.run_dir, "chunk-00001.jsonl", [2, 2])
        _, chunks = traces.read_chunks("org/repo", "abc123", "test-run")
        self.assertEqual(len(next(chunks)), 4)
        with self.assertRaises(ValueError):
            next(chunks)

    def test_missing_chunk_fails(self) -> None:
        write_chunk(self.run_dir, "chunk-00000.jsonl", [0, 1])
        with self.assertRaises(FileNotFoundError):
            traces.read_run("org/repo", "abc123", "test-run")

    def test_incomplete_chunk_fails(self) -> None:
        write_chunk(self.run_dir, "chunk-00000.jsonl", [0])
        write_chunk(self.run_dir, "chunk-00001.jsonl", [2])
        with self.assertRaises(ValueError):
            traces.read_run("org/repo", "abc123", "test-run")

    def test_duplicate_sample_fails(self) -> None:
        write_chunk(self.run_dir, "chunk-00000.jsonl", [0, 1])
        write_chunk(self.run_dir, "chunk-00001.jsonl", [2, 2])
        with self.assertRaises(ValueError):
            traces.read_run("org/repo", "abc123", "test-run")
