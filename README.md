# Predicting correctness from reasoning traces

DAT450 final project, Chalmers, December 2026 to January 2027. A small reasoning model (Qwen3-1.7B) answers multiple-choice medical questions. A second model reads the reasoning and predicts whether the answer is correct.

Two questions. Does enabling thinking improve Qwen's accuracy? Can a reader tell from the reasoning alone whether the answer is correct?

Deadlines, 23:59: presentation 12 January 2027; report and code 17 January; peer review of presentations 21 January.

[Project decisions](DECISIONS.md) · [Working guidelines](CLAUDE.md)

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

## Training and scoring Kev

Kev-0.8B runs from its own checkout of github.com/jaredpalmer/kev and that checkout's environment, at the commit named in the configs. Set `KEV_DIR` to the checkout before submitting a job.

All training and scoring runs use the same optimized kernels. Kev's environment already has flash-linear-attention, fla-core, einops and triton at the versions in the `[kernels]` table of each config (triton 3.4.0 is the one torch 2.8 needs). Install causal-conv1d into it once from the prebuilt wheel, since Minerva cannot build it. The jobs stop if a kernel is missing or has another version, and save the versions in `run.json`.

```
uv pip install --python "$KEV_DIR/.venv/bin/python" --no-deps "causal-conv1d @ https://github.com/Dao-AILab/causal-conv1d/releases/download/v1.7.0/causal_conv1d-1.7.0%2Bcu12torch2.8cxx11abiTRUE-cp313-cp313-linux_x86_64.whl"
```

Build the input files on any machine with the command prefix from [Evaluation](#evaluation). They hold the thinking text and label of the training traces Kev learns from and of every validation and test trace. `answers-validation.jsonl` and `answers-test.jsonl` hold the question and options of every validation and test question, for Kev answering without a trace (6.2).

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

## Evaluation

Run `python evaluate.py configs/evaluate-validation.toml` in the project environment, or use this CPU-only command without installing vLLM.

```
uv run --no-project --python 3.12 --with huggingface-hub==2.6.0 --with scikit-learn==1.10.0 --with numpy==2.3.5 --with datasets==5.2.0 python evaluate.py configs/evaluate-validation.toml
```

With `evaluated_questions = "validation"`, the thinking comparison uses all MedQA training questions and reader scores use the validation questions after overlap removal. `configs/evaluate-test.toml` sets `evaluated_questions = "test"`: both then use the 1,096 MetaMedQA questions with a correct option among A–D, and the baselines are fitted on the training questions as for validation. Run it only after every setting is fixed on validation (2.2). The thinking comparison also reports the answers gained and lost as shares of all answers, the change in the share of questions with five identical answers, and the accuracy by the rank of the correct option among Qwen's probabilities without thinking. These probabilities are read at the output token with the most probability on the options and averaged over the five answers; ties go to the earlier option. The script saves `results.json`, both config files and the commit of this repository (`commit.txt`) in `output_dir`.

Under `[kev_scores]`, give the released model one JSONL path, `untrained = "outputs/kev-score-untrained-validation/scores.jsonl"`, and each fine-tuning setting the list of its runs' paths, `mixed = ["outputs/kev-score-mixed-seed0-validation/scores.jsonl", ...]`. Each evaluated trace needs one row per file with `question_index`, `sample_index` and a finite `score` (higher predicts correct). A setting is reported as the mean of its runs' results within each bootstrap draw, with each run's estimate next to it, and its differences from the baselines, from `untrained` and from the settings listed before it use the same means.

For exploratory validation scripts that reconstruct Qwen tokens, use this CPU prefix for preparation and evaluation.

```
uv run --no-project --python 3.12 --with huggingface-hub==2.6.0 --with scikit-learn==1.10.0 --with numpy==2.3.5 --with datasets==5.2.0 --with tokenizers==0.23.3 --with pyarrow==26.0.1 --with transformers==5.22.2 --with jinja2==3.1.6 python
```

## Exploratory analyses

### Qwen at fixed token budgets

On Linux, run from the project root after `uv sync --frozen`. Preparation uses saved Qwen token IDs, reconstructs the original prompt and checks the validation input against the archived checksum. If scoring on another machine, copy the checkout with the prepared inputs and saved commit.

```
.venv/bin/python qwen_stops.py prepare configs/qwen-stops.toml
.venv/bin/python commit.py
.venv/bin/python qwen_stops.py score configs/qwen-stops.toml
.venv/bin/python qwen_stops.py evaluate configs/qwen-stops.toml
```

For CPU preparation or evaluation without vLLM, use the CPU command under [Evaluation](#evaluation) with the extra tokenizer packages listed there.

Only scoring requires a GPU. To replay the archived predictions instead, put the Minerva `qwen-stops/results/` directory under `outputs/qwen-stops/` and skip scoring. The original job recorded GPU and library versions only. Replay checks a checksum over the original score and run files in filename order. New runs save both configs, the input checksum and the commit. Use a fresh directory for each run. The report goes to `outputs/qwen-stops/report/results.json`.

Each probe appends the answer cue and reads one token, choosing the highest probability among A–D. Ties go to the first option in config order. Zero tokens uses a shared empty thinking block, so this differs from sampled thinking-off accuracy. For a trace that has already ended, budget accuracy uses its full forced choice. At the same token budget, short traces may be complete while long ones have barely started, so accuracy also reflects the distribution of trace lengths. Confidence uses the maximum probability normalized over A–D, only on traces still thinking at that budget. Its within-question AUROC uses eventual sampled correctness and 10,000 resamples of eligible questions. The full probe includes all traces, even those cut off. The agreement check excludes unreadable sampled answers, which still count as wrong for correctness.

### Qwen at each tenth of reasoning

An exploratory analysis on the 645 mixed MedQA validation questions (3.9). Each trace is cut after 0, 10, …, 100% of its thinking tokens, moved back to the last sentence end. The thinking is closed, `Answer:` is written, and Qwen's log probabilities for A–D at the next token are read, one forward pass per cut and nothing sampled. The option with the highest probability is the forced answer.

```
python qwen_cuts.py prepare configs/qwen-cuts.toml
python commit.py
sbatch --gres=gpu:L40s:1 --time=02:00:00 minerva-kev.sh qwen_cuts.py score configs/qwen-cuts.toml
python qwen_cuts.py evaluate configs/qwen-cuts.toml
python qwen_cuts.py figure configs/qwen-cuts.toml
```

Preparation and evaluation run on any machine with the CPU command under [Evaluation](#evaluation); the figure also needs `--with matplotlib`. Scoring needs a GPU and uses plain `transformers` in half precision, as in generation. Preparation checks the input against the checksum of the original run.

The results in the report come from the original run of 17 December (Minerva job 325425), made before this script was in the repository. To replay it, put its `cut_answers.jsonl` under `outputs/qwen-cuts/results/` and skip scoring. Replay checks the file's checksum and that every cut is at the position this script computes. New runs save both configs, the input checksum and the commit.

The report goes to `outputs/qwen-cuts/report/results.json` and the figure to `outputs/qwen-cuts/figure/cut_answers.pdf`. Shares are over answers, with intervals from 10,000 resamples of questions. An answer's final option is the option it gave after its full trace. A change of the forced answer is clear when the leading option is ahead of the second by more than 0.5 in probability at both cuts around it. Two scores are compared with the answers' correctness within each question: Qwen's probability for its forced answer at each cut, and the number of cuts, counted back from the full trace, at which the forced answer is the final option. In the figure, the main wrong option of a question is the wrong option its wrong answers end on most often; answers without a readable option and questions without a readable wrong answer are left out.

### Exploratory Kev comparison

Use the project environment (`uv sync --frozen`) for preparation and evaluation. Use separate frozen Kev environments for scoring, at commit `799b730ac52de0933323fadb5174f7e639e52242`. The two readers share the same 645 mixed questions. Every trace reaches 200 Qwen tokens, so the early comparison covers all 3,225 traces. Preparation preserves the original 400- and 800-token fields solely to verify the archived input checksum. The full view keeps up to 8,192 Kev text tokens before adding the state marker. The replacement control adds the answer after that cap.

For CPU preparation or evaluation without vLLM, use the CPU command under [Evaluation](#evaluation) with the extra tokenizer packages listed there.

```
.venv/bin/python kev_parts.py prepare configs/kev-parts.toml
.venv/bin/python commit.py
```

For a fresh run, point `KEV_DIR` at a clean checkout of the pinned Kev revision and run `uv sync --frozen --no-dev` there. From this project root on Linux, run the small reader on an L4 in the plain environment. The original jobs divided the views across workers. Here each reader runs them in sequence.

```
export KEV_DEVICE_PROBE_TIMEOUT=3600
export PYTHONPATH="$KEV_DIR"
PY="$KEV_DIR/.venv/bin/python"
"$PY" kev_parts.py kev-0.8b configs/kev-parts.toml
```

For the 4B reader on an A100, use the same clean setup and variables. Recreate the Colab kernel overlay separately from the training environment. The two check runs compare 24 outputs on four questions. The fast run checks that Transformers selected both optimized kernels and stops if the maximum absolute difference exceeds 0.1.

```
uv pip install --python "$PY" --target outputs/kev-parts/kernels --no-deps --only-binary :all: --require-hashes -r configs/kev-parts-kernels.txt
"$PY" kev_parts.py kev-4b configs/kev-parts.toml --check plain
export PYTHONPATH="$PWD/outputs/kev-parts/kernels:$KEV_DIR"
"$PY" kev_parts.py kev-4b configs/kev-parts.toml --check fast
"$PY" kev_parts.py kev-4b configs/kev-parts.toml
unset PYTHONPATH
```

Collect `kev-0.8b/` and `kev-4b/` under `outputs/kev-parts/`. To replay saved scores instead, copy these two directories from the Minerva and Colab results after preparation. Keep the per-view run metadata. Replay checks the original scores and metadata for the retained views by checksum in filename order. Run `.venv/bin/python evaluate_kev_parts.py configs/kev-parts.toml` to write `report/results.json`. Use a fresh output directory for each run.

Within-question AUROC and paired differences use 10,000 question resamples on eligible comparisons. The length reference uses total Qwen output tokens, including future tokens. The middle cut removes roughly as much text as the ending cut, using sentence boundaries. We count unchanged traces.

Both readers see the question and options with either Qwen's answer (`question_answer`) or its reasoning (`question_trace`). We report the paired difference in within-question AUROC. Each reader also answers each question independently once. Its accuracy (`own_accuracy`) uses the most probable option, with ties going to the first option in config order.

The wrong-choice analysis compares traces with different readable wrong answers and a strict Kev-4B preference from the question and options alone. It compares full-trace scores against the shorter-trace rule, averaging within each question with half credit for ties. This measures association. It cannot identify the reader’s reasoning process or isolate model size from numerical precision and kernels.

## Tests

Run the synthetic tests with `python -m unittest` on Python 3.12.

Coding assistants are used in this project; every change is reviewed and committed by one of us.
