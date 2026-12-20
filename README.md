# Predicting correctness from reasoning traces

DAT450 final project, Chalmers, December 2026 to January 2027. Qwen3-1.7B answers multiple-choice medical questions. Does enabling thinking improve its accuracy? Can Kev predict whether an answer is correct from Qwen's reasoning alone?

All deadlines are at 23:59 in January 2027. The presentation is due on 12 January, the report and code on 17 January, and presentation peer reviews on 21 January.

[Project decisions](DECISIONS.md) · [Working guidelines](CLAUDE.md)

## Generating traces

On Linux with an NVIDIA GPU, run `uv sync --frozen` once before starting workers. For uploads, log in with `.venv/bin/hf auth login` using a token with write access to the dataset.

```
.venv/bin/python generate.py configs/benchmark.toml --worker 0 --workers 1
```

Each finished chunk goes to `outputs/<run_name>/` and, if configured, Hugging Face. A rerun checks the config, uploads any pending local chunks for this worker and skips finished chunks. Keep the same `--workers` and assign distinct `--worker` numbers across users and machines.

On Minerva, give each worker a unique job name. Reuse it with `--dependency=singleton` to run one job at a time per user and worker. The two-hour job starts no new chunks after 100 minutes, leaving 20 minutes for the last chunk to finish.

```
sbatch --job-name=gen-w0 --dependency=singleton minerva.sh configs/benchmark.toml --worker 0 --workers 1
```

`output_token_ids` and `output_logprobs` cover every sampled token, including any stop token. Each `option_logprobs` row gives raw log probabilities for space-prefixed letters in config order. Rows start after `</think>` with thinking on, or at the first output token with thinking off. The table is empty for truncated outputs or a missing `</think>` with thinking on.

## Training and scoring Kev

Set `KEV_DIR` to a separate [Kev checkout](https://github.com/jaredpalmer/kev) at the commit pinned in the configs. Its environment includes flash-linear-attention, fla-core, einops and Triton 3.4.0 for Torch 2.8. Install the causal-conv1d wheel once because Minerva cannot build it. Minerva jobs use that environment, check the versions in `[kernels]` and record them in `run.json`.

```
uv pip install --python "$KEV_DIR/.venv/bin/python" --no-deps "causal-conv1d @ https://github.com/Dao-AILab/causal-conv1d/releases/download/v1.7.0/causal_conv1d-1.7.0%2Bcu12torch2.8cxx11abiTRUE-cp313-cp313-linux_x86_64.whl"
```

Build the inputs in the project environment or use the [CPU command](#evaluation) up to and including `python`. Each training, validation and test trace includes the thinking text and label. For the baseline without traces (6.2), `answers-validation.jsonl` and `answers-test.jsonl` contain the questions and options.

```
python kev_inputs.py configs/kev-inputs.toml
```

Run `commit.py` before copying. The Minerva jobs copy `outputs/code-commit.txt` into each output folder and stop if it is missing.

```
python commit.py
```

Copy the repository to Minerva, including `outputs/kev-inputs/` and `outputs/code-commit.txt`. Fine-tune Kev-0.8B with seeds 0, 1 and 2 on mixed questions (those with both correct and incorrect traces) and on a fixed random sample. Score validation and test traces with the released model and each fine-tuned model. Training jobs request eight hours and scoring jobs one.

```
sbatch --gres=gpu:L40s:1 minerva-kev.sh kev_train.py configs/kev-train-mixed-seed0.toml
sbatch --gres=gpu:L40s:1 --time=01:00:00 minerva-kev.sh kev_score.py configs/kev-score-mixed-seed0-validation.toml
```

Kev reads up to 8,192 tokens per trace, keeping the end of longer traces. The question is added separately. Jobs refuse to overwrite models or scores. Each step saves its config and commit. Training and scoring also record the input file's SHA-256 and counts in `run.json`.

For the knowledge baseline (6.2), run these jobs in the same Minerva folder. The released Kev answers each validation and test question without a trace. The score is Kev's probability for Qwen's chosen option, or zero for an unreadable answer.

```
sbatch --gres=gpu:L40s:1 --time=01:00:00 minerva-kev.sh kev_answer.py configs/kev-answer-validation.toml
sbatch --gres=gpu:L40s:1 --time=01:00:00 minerva-kev.sh kev_answer.py configs/kev-answer-test.toml
```

## Evaluation

Copy `outputs/kev-score-*/` and `outputs/kev-answer-*/` back from Minerva. The [validation config](configs/evaluate-validation.toml) expects `outputs/kev-answer-validation/answers.jsonl` under `[kev_answers]`. To include Kev's trace scores, list the validation files under `[kev_scores]`. Run `python evaluate.py configs/evaluate-validation.toml` in the project environment or use this CPU-only command without vLLM.

```
uv run --no-project --python 3.12 --with huggingface-hub==2.6.0 --with scikit-learn==1.10.0 --with numpy==2.3.5 --with datasets==5.2.0 python evaluate.py configs/evaluate-validation.toml
```

With `evaluated_questions = "validation"`, we compare thinking modes on all MedQA training questions and readers on validation questions after overlap removal. Once all settings are fixed on validation (2.2), use [`configs/evaluate-test.toml`](configs/evaluate-test.toml). It lists the test scores and sets `evaluated_questions = "test"` so both comparisons use the 1,096 MetaMedQA questions with a correct option among A–D. Both configs fit baselines on training questions. The thinking comparison also reports answers gained and lost, the change in questions with five identical answers, and accuracy by the rank of the correct option without thinking. The rank averages the five answers' option probabilities, each read at the output token most probable on A–D; ties go to the earlier option.

Under `[kev_scores]`, give the released model one path (`untrained = "outputs/kev-score-untrained-validation/scores.jsonl"`) and each fine-tuning setting a list (`mixed = ["outputs/kev-score-mixed-seed0-validation/scores.jsonl", ...]`). Each `scores.jsonl` needs one row per evaluated trace with `question_index`, `sample_index` and a finite `score` (higher predicts correct).

Each bootstrap draw averages runs within a setting. Comparisons with baselines, `untrained` and earlier settings use those means. The report includes each run's estimate. The script saves `results.json`, both configs and `commit.txt` in `output_dir`.

## Exploratory analyses

These analyses use MedQA validation data. Run from the project root on Linux after `uv sync --frozen`. Only scoring needs a GPU. To prepare inputs or evaluate on a CPU without vLLM, replace `python` or `.venv/bin/python` in those commands with this prefix.

```
uv run --no-project --python 3.12 --with huggingface-hub==2.6.0 --with scikit-learn==1.10.0 --with numpy==2.3.5 --with datasets==5.2.0 --with tokenizers==0.23.3 --with pyarrow==26.0.1 --with transformers==5.22.2 --with jinja2==3.1.6 python
```

Use a fresh output directory per run. Preparation checks the archived input checksum. New scoring runs save both configs, the input checksum and the commit. To replay archived predictions, prepare the inputs, copy the files described below and skip scoring. Intervals use 10,000 question resamples.

### Qwen at fixed token budgets

How much accuracy does stopping at a fixed token budget cost (3.8)? Preparation reconstructs the original prompt and uses saved Qwen token IDs. If scoring on another machine, copy the checkout with the prepared inputs and saved commit.

```
.venv/bin/python qwen_stops.py prepare configs/qwen-stops.toml
.venv/bin/python commit.py
.venv/bin/python qwen_stops.py score configs/qwen-stops.toml
.venv/bin/python qwen_stops.py evaluate configs/qwen-stops.toml
```

To replay, copy Minerva's `qwen-stops/results/` into `outputs/qwen-stops/`. The original job recorded only GPU and library versions. Replay checks the combined checksum of score and run files in filename order. Results go to `outputs/qwen-stops/report/results.json`.

Both Qwen analyses append `Answer:` and pick the most probable next token among A–D, breaking ties in config order. At zero tokens, the fixed-budget analysis shares one empty thinking block per question. This differs from sampled thinking-off accuracy. Finished traces keep their full forced choice, so budget accuracy also reflects trace length.

Confidence is the highest probability normalized over A–D. At each budget, within-question AUROC measures how well confidence predicts eventual sampled correctness among traces still thinking. Intervals resample eligible questions. The full probe includes truncated outputs. Unreadable sampled answers count as wrong but are excluded from agreement.

### Qwen at each tenth of reasoning

When does Qwen settle on its final answer (3.9)? On 645 mixed questions, probe each trace from 0% to 100% in tenths, moving intermediate cuts back to sentence ends. Each distinct cut takes one forward pass with half-precision `transformers`, without sampling.

The scoring job uses `KEV_DIR` as in [Training and scoring Kev](#training-and-scoring-kev). For the figure, add `--with matplotlib` before `python` in the CPU prefix.

```
python qwen_cuts.py prepare configs/qwen-cuts.toml
python commit.py
sbatch --gres=gpu:L40s:1 --time=02:00:00 minerva-kev.sh qwen_cuts.py score configs/qwen-cuts.toml
python qwen_cuts.py evaluate configs/qwen-cuts.toml
python qwen_cuts.py figure configs/qwen-cuts.toml
```

To replay, copy `cut_answers.jsonl` from the original 17 December run (Minerva job 325425, predating this script) to `outputs/qwen-cuts/results/`. Replay verifies the checksum and every cut position. The report goes to `outputs/qwen-cuts/report/results.json` and the figure to `outputs/qwen-cuts/figure/cut_answers.pdf`.

Shares are over answers. A change counts as clear when the leading option beats the runner-up by more than 0.5 in probability at both adjacent cuts. Within each question, compare correctness with confidence at each cut and with the number of consecutive cuts matching the sampled final answer, counting backwards from the full trace.

The figure highlights each question's most frequent wrong answer. It omits unreadable answers and questions without a readable wrong answer.

### Exploratory Kev comparison

Both readers use the same 645 mixed questions (5.10). All 3,225 traces reach 200 Qwen tokens. Preparation keeps the 400- and 800-token prefixes solely to verify the archived checksum. The 8,192-token limit applies before adding Kev's state marker or the replacement answer.

```
.venv/bin/python kev_parts.py prepare configs/kev-parts.toml
.venv/bin/python commit.py
```

For fresh scoring runs, use separate frozen Kev environments at commit `799b730ac52de0933323fadb5174f7e639e52242`. Set `KEV_DIR` to each clean checkout and run `uv sync --frozen --no-dev` there. The original jobs split views across workers. Here each reader scores them in sequence. Run Kev-0.8B from the project root on an L4 in the plain environment.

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

Collect `kev-0.8b/` and `kev-4b/` under `outputs/kev-parts/`. To replay, copy both directories from Minerva and Colab with their per-view metadata. Replay verifies the combined checksum of retained scores and metadata in filename order. Run `.venv/bin/python evaluate_kev_parts.py configs/kev-parts.toml` to write `outputs/kev-parts/report/results.json`.

Within-question AUROC and paired differences use eligible questions. The length baseline counts all Qwen output tokens, including future tokens. The middle cut uses sentence boundaries to match the ending cut's length approximately. We count unchanged traces.

Both readers see the question and options with either Qwen's answer (`question_answer`) or its reasoning (`question_trace`). We report the paired difference in within-question AUROC. For `own_accuracy`, each reader answers once per question, choosing the most probable option and breaking ties in config order.

The wrong-choice analysis compares traces with different readable wrong answers and a strict Kev-4B preference from the question and options alone. It compares full-trace scores against the shorter-trace rule, averaging within each question with half credit for ties. This measures association. It cannot identify the reader’s reasoning process or isolate model size from numerical precision and kernels.

## Tests

Run the synthetic tests with `python -m unittest` on Python 3.12.

Coding assistants are used in this project. Every change is reviewed and committed by one of us.
