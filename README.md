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

## Evaluating

Run `python evaluate.py configs/evaluate-validation.toml` in the project environment, or use this CPU-only command without installing vLLM.

```
uv run --no-project --python 3.12 --with huggingface-hub==2.6.0 --with scikit-learn==1.10.0 --with numpy==2.3.5 --with datasets==5.2.0 python evaluate.py configs/evaluate-validation.toml
```

With `evaluated_questions = "validation"`, the thinking comparison uses all MedQA training questions and reader scores use the validation questions after overlap removal. `configs/evaluate-test.toml` sets `evaluated_questions = "test"`: both then use the 1,096 MetaMedQA questions with a correct option among A–D, and the baselines are fitted on the training questions as for validation. Run it only after every setting is fixed on validation (2.2). The script saves `results.json`, both config files and the commit of this repository (`commit.txt`) in `output_dir`.

Under `[kev_scores]`, give the released model one JSONL path, `untrained = "outputs/kev-score-untrained-validation/scores.jsonl"`, and each fine-tuning setting the list of its runs' paths, `mixed = ["outputs/kev-score-mixed-seed0-validation/scores.jsonl", ...]`. Each evaluated trace needs one row per file with `question_index`, `sample_index` and a finite `score` (higher predicts correct). A setting is reported as the mean of its runs' results within each bootstrap draw, with each run's estimate next to it, and its differences from the baselines, from `untrained` and from the settings listed before it use the same means.

## Reading traces with Kev

Kev-0.8B runs from its own checkout of github.com/jaredpalmer/kev and that checkout's environment, at the commit named in the configs. Set `KEV_DIR` to the checkout before submitting a job.

All training and scoring runs use the same optimized kernels. Kev's environment already has flash-linear-attention, fla-core, einops and triton at the versions in the `[kernels]` table of each config (triton 3.4.0 is the one torch 2.8 needs). Install causal-conv1d into it once from the prebuilt wheel, since Minerva cannot build it. The jobs stop if a kernel is missing or has another version, and save the versions in `run.json`.

```
uv pip install --python "$KEV_DIR/.venv/bin/python" --no-deps "causal-conv1d @ https://github.com/Dao-AILab/causal-conv1d/releases/download/v1.7.0/causal_conv1d-1.7.0%2Bcu12torch2.8cxx11abiTRUE-cp313-cp313-linux_x86_64.whl"
```

Build the input files on any machine with the command prefix from the evaluation section. They hold the thinking text and label of the training traces Kev learns from and of every validation and test trace. `answers-validation.jsonl` and `answers-test.jsonl` hold the question and options of every validation and test question, for Kev answering without a trace (6.2).

```
python kev_inputs.py configs/kev-inputs.toml
```

Before copying, save the commit of this repository to `outputs/code-commit.txt`; the Minerva jobs copy it into each output folder and stop if it is missing.

```
python commit.py
```

Copy the repository, including `outputs/kev-inputs/` and `outputs/code-commit.txt`, to Minerva. Fine-tune with seeds 0, 1 and 2 on the mixed questions and on the random sample, and score the validation and test traces with the released model and with each fine-tuned one. Scoring jobs ask for one hour instead of the script's eight.

```
sbatch --gres=gpu:L40s:1 minerva-kev.sh kev_train.py configs/kev-train-mixed-seed0.toml
sbatch --gres=gpu:L40s:1 --time=01:00:00 minerva-kev.sh kev_score.py configs/kev-score-mixed-seed0-validation.toml
```

The test traces are scored now but evaluated only after every setting is fixed on validation (2.2).

Kev's limit of 8,192 tokens holds the trace alone; the question comes on top. A longer trace is shortened to its last tokens that fit before training and scoring. A job stops if its output folder already holds a model or scores, so a finished run is never overwritten. Each step saves its config and the commit of this repository next to its output; training and scoring also save the SHA-256 of their input file and their counts in `run.json`. To evaluate, copy the `outputs/kev-score-*/` folders back and list each validation `scores.jsonl` under `[kev_scores]`; `configs/evaluate-test.toml` already lists the test ones.

For Kev's own knowledge (6.2), the released Kev answers every validation and test question without a trace. On Minerva, in the same folder as the scoring jobs:

```
sbatch --gres=gpu:L40s:1 --time=01:00:00 minerva-kev.sh kev_answer.py configs/kev-answer-validation.toml
sbatch --gres=gpu:L40s:1 --time=01:00:00 minerva-kev.sh kev_answer.py configs/kev-answer-test.toml
```

Copy the `outputs/kev-answer-*/` folders back. The evaluation configs list them under `[kev_answers]`, and each trace's score is Kev's probability for the option Qwen chose.

Run the synthetic tests with `python -m unittest` on Python 3.12.

Coding assistants are used in this project; every change is reviewed and committed by one of us.
