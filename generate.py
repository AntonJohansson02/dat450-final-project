from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import socket
import time
import tomllib
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from huggingface_hub import HfApi
    from vllm import LLM
    from vllm.outputs import CompletionOutput
    from vllm.tokenizers import TokenizerLike


def chunk_file_name(chunk_index: int) -> str:
    return f"chunk-{chunk_index:05d}.jsonl"


def question_indices(chunk_index: int, config: dict) -> range:
    chunk_size = config["questions_per_chunk"]
    first = chunk_index * chunk_size
    return range(first, min(first + chunk_size, config["question_count"]))


def validate_chunk(records: list[dict], chunk_index: int, config: dict) -> None:
    expected = {
        (question_index, sample_index)
        for question_index in question_indices(chunk_index, config)
        for sample_index in range(config["samples_per_question"])
    }
    actual = {(record["question_index"], record["sample_index"]) for record in records}
    if len(records) != len(expected) or actual != expected:
        raise ValueError(f"{chunk_file_name(chunk_index)} has missing, duplicate or unexpected samples")


def upload(api: HfApi, config: dict, local_path: Path) -> None:
    remote_path = f"{config['run_name']}/{local_path.name}"
    attempts = config["upload_attempts"]
    if attempts < 1:
        raise ValueError("upload_attempts must be positive")
    for attempt in range(1, attempts + 1):
        try:
            api.upload_file(
                path_or_fileobj=str(local_path),
                path_in_repo=remote_path,
                repo_id=config["hf_dataset_repo"],
                repo_type="dataset",
                commit_message=f"{config['run_name']}: add {local_path.name}",
            )
            return
        except Exception as error:
            print(f"{remote_path} upload {attempt}/{attempts} failed: {error}", flush=True)
            if attempt == attempts:
                raise
            time.sleep(config["upload_retry_seconds"])


def store_or_check_config(config_bytes: bytes, config: dict, run_dir: Path, api: HfApi | None) -> set[str]:
    local_path = run_dir / "config.toml"
    if local_path.exists():
        if local_path.read_bytes() != config_bytes:
            raise SystemExit(f"{local_path} differs from this config, use a new run_name")
    elif any(run_dir.glob("chunk-*.jsonl")):
        raise SystemExit(f"Missing {local_path} for existing chunks")

    remote_files = set()
    repo_id = config["hf_dataset_repo"]
    prefix = config["run_name"] + "/"
    if api is not None:
        api.auth_check(repo_id, repo_type="dataset", write=True)
        paths = api.list_repo_files(repo_id, repo_type="dataset")
        remote_files = {path.removeprefix(prefix) for path in paths if path.startswith(prefix)}
        if "config.toml" in remote_files:
            remote_path = api.hf_hub_download(repo_id, prefix + "config.toml", repo_type="dataset")
            if Path(remote_path).read_bytes() != config_bytes:
                raise SystemExit(f"{repo_id}/{prefix}config.toml differs from this config, use a new run_name")
        elif remote_files:
            raise SystemExit(f"Missing {repo_id}/{prefix}config.toml for existing files")

    if not local_path.exists():
        local_path.write_bytes(config_bytes)
    if api is not None and "config.toml" not in remote_files:
        upload(api, config, local_path)
    return remote_files


def pending_chunks(
    config: dict, run_dir: Path, api: HfApi | None, remote_files: set[str], worker: int, workers: int
) -> list[int]:
    chunk_count = math.ceil(config["question_count"] / config["questions_per_chunk"])
    assigned = range(worker, chunk_count, workers)
    todo = []
    for chunk_index in assigned:
        name = chunk_file_name(chunk_index)
        if name in remote_files:
            continue
        chunk_path = run_dir / name
        if not chunk_path.exists():
            todo.append(chunk_index)
            continue
        with chunk_path.open(encoding="utf-8") as file:
            records = [json.loads(line) for line in file]
        validate_chunk(records, chunk_index, config)
        if api is not None:
            print(f"uploading {name}, finished earlier but not uploaded")
            upload(api, config, chunk_path)
    print(f"{config['run_name']}: {chunk_count} chunks, {len(assigned)} for worker {worker}, {len(todo)} left")
    return todo


def single_token_id(tokenizer: TokenizerLike, text: str) -> int:
    token_ids = tokenizer.encode(text, add_special_tokens=False)
    if len(token_ids) != 1:
        raise ValueError(f"Expected a single token for {text!r}")
    return token_ids[0]


def token_scores(sample: CompletionOutput, end_think_id: int | None, option_ids: list[int]) -> dict:
    token_ids = list(sample.token_ids)
    if sample.logprobs is None or len(sample.logprobs) != len(token_ids):
        raise ValueError("Expected one logprob entry per sampled token")
    output_logprobs = []
    option_logprobs = []
    after_thinking = end_think_id is None
    for token_id, scores in zip(token_ids, sample.logprobs, strict=True):
        output_logprobs.append(scores[token_id].logprob)
        if after_thinking and sample.finish_reason != "length":
            option_logprobs.append([scores[option_id].logprob for option_id in option_ids])
        if token_id == end_think_id:
            after_thinking = True
    return {
        "output_token_ids": token_ids,
        "output_logprobs": output_logprobs,
        "option_logprobs": option_logprobs,
    }


def question_seed(config: dict, question_index: int) -> int:
    # vLLM adds the sample index to the request seed.
    return config["seed"] + question_index * config["samples_per_question"]


def build_prompt(row: dict, config: dict, tokenizer: TokenizerLike) -> str:
    options_text = "\n".join(f"{letter}. {row['options'][letter]}" for letter in config["option_letters"])
    user_text = config["prompt_template"].format(question=row["question"], options=options_text)
    messages = [{"role": "user", "content": user_text}]
    return tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=config["enable_thinking"],
    )


def generate_chunk(llm: LLM, questions: list[dict], first_question_index: int, config: dict, provenance: dict) -> list[dict]:
    from vllm import SamplingParams

    tokenizer = llm.get_tokenizer()
    end_think_id = single_token_id(tokenizer, "</think>") if config["enable_thinking"] else None
    option_ids = [single_token_id(tokenizer, " " + letter) for letter in config["option_letters"]]
    prompts = []
    sampling_params = []
    for offset, row in enumerate(questions):
        question_index = first_question_index + offset
        prompts.append(build_prompt(row, config, tokenizer))
        sampling_params.append(
            SamplingParams(
                n=config["samples_per_question"],
                temperature=config["temperature"],
                top_p=config["top_p"],
                top_k=config["top_k"],
                min_p=config["min_p"],
                max_tokens=config["max_tokens"],
                seed=question_seed(config, question_index),
                logprob_token_ids=option_ids,
            )
        )

    request_outputs = llm.generate(prompts, sampling_params)

    generated_at = datetime.now(timezone.utc).isoformat()
    records = []
    for offset, request_output in enumerate(request_outputs):
        row = questions[offset]
        for sample in request_output.outputs:
            records.append(
                {
                    "run_name": config["run_name"],
                    "question_index": first_question_index + offset,
                    "sample_index": sample.index,
                    "question": row["question"],
                    "options": {letter: row["options"][letter] for letter in config["option_letters"]},
                    "gold": row[config["gold_column"]],
                    "output": sample.text,
                    "output_tokens": len(sample.token_ids),
                    **token_scores(sample, end_think_id, option_ids),
                    "prompt_tokens": len(request_output.prompt_token_ids),
                    "finish_reason": sample.finish_reason,
                    "generated_at": generated_at,
                    **provenance,
                }
            )
    return records


def main() -> None:
    started = time.monotonic()
    parser = argparse.ArgumentParser()
    parser.add_argument("config", type=Path)
    parser.add_argument("--worker", type=int, required=True, help="this machine's index, from 0")
    parser.add_argument("--workers", type=int, required=True, help="number of machines sharing the run")
    parser.add_argument("--stop-after-minutes", type=int, help="stop starting new chunks after this many minutes")
    args = parser.parse_args()
    if args.stop_after_minutes is not None and args.stop_after_minutes <= 0:
        raise SystemExit("--stop-after-minutes must be positive")
    if not 0 <= args.worker < args.workers:
        raise SystemExit("--worker must be in 0 .. --workers - 1")

    config_bytes = args.config.read_bytes()
    config = tomllib.loads(config_bytes.decode("utf-8"))
    run_name = config["run_name"]
    repo_id = config["hf_dataset_repo"]
    run_dir = Path(config["output_dir"]) / run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    api = None
    if repo_id:
        from huggingface_hub import HfApi

        api = HfApi()
    remote_files = store_or_check_config(config_bytes, config, run_dir, api)
    todo = pending_chunks(config, run_dir, api, remote_files, args.worker, args.workers)
    if not todo:
        return

    # FlashInfer compiles its sampler at startup, which fails on Minerva, and T4s cannot run it.
    os.environ["VLLM_USE_FLASHINFER_SAMPLER"] = config["vllm_use_flashinfer_sampler"]
    import torch
    import vllm
    from datasets import load_dataset

    dataset = load_dataset(config["dataset"], revision=config["dataset_revision"], split=config["split"])
    if config["question_count"] > len(dataset):
        raise SystemExit(f"question_count {config['question_count']} exceeds the {len(dataset)} questions in the split")

    provenance = {
        "config_sha256": hashlib.sha256(config_bytes).hexdigest(),
        "code_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "host": socket.gethostname(),
        "gpu": torch.cuda.get_device_name(0),
        "vllm_version": vllm.__version__,
        "torch_version": torch.__version__,
    }
    llm = vllm.LLM(
        model=config["model"],
        revision=config["model_revision"],
        dtype=config["dtype"],
        max_model_len=config["max_model_len"],
        gpu_memory_utilization=config["gpu_memory_utilization"],
        max_num_seqs=config["max_num_seqs"],
        enable_prefix_caching=config["enable_prefix_caching"],
        logprobs_mode=config["logprobs_mode"],
        seed=config["seed"],
    )

    for chunk_index in todo:
        if args.stop_after_minutes is not None and time.monotonic() - started >= args.stop_after_minutes * 60:
            print(f"Reached {args.stop_after_minutes} minutes, stopping before {chunk_file_name(chunk_index)}")
            break
        indices = question_indices(chunk_index, config)
        questions = [dataset[index] for index in indices]

        start_time = time.monotonic()
        records = generate_chunk(llm, questions, indices.start, config, provenance)
        seconds = time.monotonic() - start_time
        validate_chunk(records, chunk_index, config)

        chunk_path = run_dir / chunk_file_name(chunk_index)
        temporary_path = chunk_path.with_suffix(".tmp")
        with open(temporary_path, "w", encoding="utf-8") as file:
            for record in records:
                file.write(json.dumps(record, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n")
        temporary_path.rename(chunk_path)
        if api is not None:
            upload(api, config, chunk_path)

        output_tokens = sum(record["output_tokens"] for record in records)
        truncated = sum(record["finish_reason"] == "length" for record in records)
        empty = sum(not record["output"].strip() for record in records)
        print(
            f"{chunk_path.name}: {len(questions)} questions, {len(records)} traces, {output_tokens} output tokens, "
            f"{truncated} truncated, {empty} empty, {seconds:.0f} s, {output_tokens / seconds:.0f} tokens/s"
        )


if __name__ == "__main__":
    main()
