import json
import math
import tomllib
from collections.abc import Iterator
from pathlib import Path

from huggingface_hub import snapshot_download

import generate


def read_run(repo_id: str, revision: str, run_name: str) -> tuple[dict, list[dict]]:
    run_config, chunks = read_chunks(repo_id, revision, run_name)
    return run_config, [record for chunk in chunks for record in chunk]


def read_chunks(repo_id: str, revision: str, run_name: str) -> tuple[dict, Iterator[list[dict]]]:
    download_dir = snapshot_download(
        repo_id,
        repo_type="dataset",
        revision=revision,
        allow_patterns=f"{run_name}/*",
    )
    run_dir = Path(download_dir) / run_name
    run_config = tomllib.loads((run_dir / "config.toml").read_text(encoding="utf-8"))
    return run_config, iter_chunks(run_dir, run_config)


def iter_chunks(run_dir: Path, run_config: dict) -> Iterator[list[dict]]:
    question_count = run_config["question_count"]
    questions_per_chunk = run_config["questions_per_chunk"]
    chunk_count = math.ceil(question_count / questions_per_chunk)
    for chunk_index in range(chunk_count):
        chunk_path = run_dir / generate.chunk_file_name(chunk_index)
        chunk_records = []
        with chunk_path.open(encoding="utf-8") as file:
            for line in file:
                chunk_records.append(json.loads(line))
        generate.validate_chunk(chunk_records, chunk_index, run_config)
        yield chunk_records
