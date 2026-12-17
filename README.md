# Predicting correctness from reasoning traces

DAT450 final project, Chalmers, December 2026 to January 2027. A small reasoning model (Qwen3-1.7B) answers multiple-choice medical questions. A second model reads the reasoning and predicts whether the answer is correct.

Two questions. Does enabling thinking improve Qwen's accuracy? Can a reader tell from the reasoning alone whether the answer is correct?

Deadlines, 23:59: presentation 12 January 2027; report and code 17 January; peer review of presentations 21 January.

What has been decided and why: DECISIONS.md. How we work: CLAUDE.md.

## Generating traces

On Linux with an NVIDIA GPU, run `uv sync --frozen` once before starting workers. For uploads, log in with `.venv/bin/hf auth login` using a token with write access to the dataset.

```
.venv/bin/python generate.py configs/benchmark.toml --worker 0 --workers 1
```

Each finished chunk goes to `outputs/<run_name>/` and, if configured, Hugging Face. A rerun checks the config, uploads any pending local chunks for this worker and skips finished chunks. Keep the same `--workers` and assign distinct `--worker` numbers across users and machines.

On Minerva, give each worker a unique job name and reuse it with `--dependency=singleton` to queue that user's jobs for the worker one at a time.

```
sbatch --job-name=gen-w0 --dependency=singleton minerva.sh configs/benchmark.toml --worker 0 --workers 1
```

The two-hour job stops starting chunks after 100 minutes. The remaining 20 minutes let the last chunk finish.

`output_token_ids` and `output_logprobs` cover every sampled token, including any stop token. Each row of `option_logprobs` holds the raw log probabilities of the space-prefixed letters in config order for one output token. With thinking on, the rows start after `</think>` and are empty if that delimiter is missing. With thinking off, they start at the first output token. Truncated outputs have an empty table in both modes.

Run the synthetic tests with `python -m unittest` on Python 3.12.

Coding assistants are used in this project; every change is reviewed and committed by one of us.
