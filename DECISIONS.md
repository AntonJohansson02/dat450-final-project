# Decisions

Read the sections a change touches before making it. A change that goes against a decision edits it in the same pull request. Numbers are never reused.

Status: decided, proposed, open, or superseded by N.N.
Basis: a reason, with its source. A decision without a basis comes from the project plan.
Not chosen: an alternative that was considered.
One or two sentences per decision; how it is implemented belongs in the code.

## Decisions

1. Scope
   1. One generator, Qwen3-1.7B. Whether Kev transfers to other generators is not tested.
      - Status: decided
   2. Main question: does Kev spot Qwen's wrong answers better than the baselines in 6?
      - Status: decided
      - Basis: a separate model can read uncertainty from a reasoning trace (Podolak and Verma, 2025).
   3. As a secondary check, score the same traces again using only the first half of the reasoning (in Kev tokens). Compare within-question AUROC with the full-trace result without retraining Kev.
      - Status: decided
      - Basis: Lee et al. (2026) found predictive signals in partial traces. Inspired by Richard Johansson's DAT450 lecture (16 December 2026, slides 14 and 23), we test how much Kev can predict without seeing the ending, even though the answer may appear earlier.

2. Datasets
   1. Train on MedQA (about 10,000 questions), test on MetaMedQA (about 1,300 questions).
      - Status: decided
   2. MetaMedQA is used only for the final evaluation. Thresholds and other settings are chosen on a held-out part of MedQA.
      - Status: decided
      - Basis: tuning on the test set overstates results (Cawley and Talbot, 2010).
   3. Keep all MetaMedQA questions, remove validation questions similar to them, then remove training questions similar to MetaMedQA or the remaining validation set. We use a Jaccard similarity of at least 0.30 between sets of word 5-grams from the lowercased question text alone (words match `\w+`).
      - Status: decided
      - Basis: Lee et al. (2022) use 5-grams to detect near-duplicates. We chose 0.30 after reading borderline pairs, and some reworded questions can still pass.
      - Note: with seed 0, this removes 66 training questions (0.8%) and 5 validation questions.
   4. MedQA is loaded from GBaker/MedQA-USMLE-4-options and MetaMedQA from maximegmd/MetaMedQA, each at a fixed revision. When publishing questions, credit the source, link to CC BY 4.0 and indicate any changes.
      - Status: decided
      - Basis: both copies are CC BY 4.0 and the original MedQA is MIT (dataset cards; MedQA repository).
   5. Hold out 20% of the MedQA training questions for validation, with all five traces of a question on the same side.
      - Status: decided
      - Basis: a threshold is judged only on the traces it lets through, which at half coverage is about 1,000 questions (Geifman and El-Yaniv, 2017).
      - Not chosen: 10%, which leaves about 500 questions at half coverage; 30%, which takes training data without a clear gain.
      - Note: we split by question index. The overlap rule (2.3) allows duplicates within a split.

3. Generation
   1. Five sampled answers per question.
      - Status: decided
   2. Qwen sees options A–D only, in both training and test data.
      - Status: decided
   3. In a separate MetaMedQA run with thinking on, Qwen also sees "None of the above" and "I don't know or cannot answer" to measure how often it abstains on its own.
      - Status: decided
      - Note: at question index 1198 (zero-based), we keep option F as "AR" instead of "I don't know or cannot answer" and report the exception.
   4. Traces are generated on Minerva, Google Colab and our own computers by one script, with the same prompt, model revision and sampling settings everywhere. Each trace records how and where it was made.
      - Status: decided
      - Basis: all traces should come from the same generator; the record lets us check this.
   5. vLLM 0.34.0 in float16, sampling as the Qwen3 model card recommends for thinking mode (temperature 0.6, top-p 0.95, top-k 20, min-p 0), at most 8,192 new tokens.
      - Status: decided
      - Basis: the L4 benchmark averaged 1,585 tokens per trace at 1,007 tokens/s, about 22 L4-hours for MedQA train and 6 for both MetaMedQA runs. In the 3,500-trace pilot, which used an earlier prompt, 6 traces (0.17%) hit 8,192 tokens.
      - Not chosen: Transformers (batches wait for the longest trace), bfloat16 (unavailable on T4) and a 4,096-token cap (cuts 5.6% of pilot traces to save 2.8% of tokens).
   6. Traces cut off at the token limit and answers that cannot be parsed are kept and labelled, not dropped or guessed.
      - Status: decided
   7. Run Qwen a second time with thinking off over the same questions. Both runs use the sampling settings in 3.5 and the same prompt asking only for the "Answer: X" line.
      - Status: decided
      - Basis: keeping the prompt and sampling fixed lets us compare accuracy across thinking modes.
      - Not chosen: the Qwen3 model card's recommended sampling without thinking (temperature 0.7, top-p 0.8).

4. Labels
   1. A trace is correct when its final answer is the gold option.
      - Status: decided
   2. A MetaMedQA question whose answer is "None of the above" or "I don't know" has no correct option among A–D: every answer to it is wrong, and the right outcome is "I don't know".
      - Status: decided
   3. A trace without an answer the parser can read counts as wrong. Accuracy over the traces that have an answer is reported next to it.
      - Status: decided
      - Basis: every question keeps its five traces. Our PA4 evaluation (DAT450, programming assignment 4) reported accuracy the same way.
      - Not chosen: leaving these traces out, because that removes the longest traces.
      - Note: an answer is read only from a line "Answer: X" that ends with the letter. In the full MedQA runs this leaves 20 finished traces with thinking and 163 without thinking with no answer.
      - Not chosen: reading the first letter of "Answer: C and D", which is guessing (3.6).

5. Kev
   1. Kev is fine-tuned to predict the probability that Qwen's answer is correct, from the question, options, reasoning and answer. Below a threshold the system answers "I don't know the answer to this question".
      - Status: decided
   2. Ablation: Kev trained on the question and answer without the reasoning.
      - Status: decided
      - Basis: Kev answers about two thirds of these questions correctly on its own (Freyer et al., 2026), so without the reasoning it can judge from its own knowledge instead of from Qwen's uncertainty.
   3. Unanswerable questions are not in Kev's training data; we test whether it holds them back anyway.
      - Status: decided
   4. Which model Kev is, and how it is fine-tuned.
      - Status: open

6. Baselines
   1. Agreement among Qwen's five answers; Qwen's token probabilities; a rule based on reasoning length and hedging words.
      - Status: decided
      - Note: token probabilities are the average raw log probability (before temperature, top-p and top-k) over the whole output, truncated traces included. The answer letter's probability is not used: with thinking it is above 99% in 98% of traces and separates right from wrong answers worse than the average log probability (AUROC 0.56 against 0.62, full MedQA run).
      - Note: the length and hedging rule is a logistic regression on a trace's output tokens and its count of six hedge words in the thinking text (maybe, perhaps, possibly, considering, however, or; Devic et al., 2025), fitted on the training questions.

7. Evaluation
   1. Risk–coverage curves (wrong answers that get through and correct answers held back, at each threshold) and AUROC.
      - Status: decided
   2. Reported separately: how many MetaMedQA questions without a correct option Kev holds back.
      - Status: decided

8. Storage and environment
   1. Generated data is stored as a public Hugging Face dataset whose card credits MedQA and MetaMedQA. Every run names the dataset revision it used.
      - Status: decided
      - Basis: one shared copy for all machines; a revision pins exactly which data a result came from. Hugging Face shows private datasets in its viewer only on paid plans.
      - Not chosen: a private dataset, which we could not browse.
      - Note: public answers to MetaMedQA questions can end up in other models' training data.
   2. Python environment with uv: pyproject.toml, uv.lock and a fixed Python version.
      - Status: decided
      - Not chosen: requirements.txt; conda.
   3. scikit-learn for the split and word 5-grams.
      - Status: decided
      - Basis: a tested library replaces hand-written code.

## Sources

- Project plan: our project description, December 2026.
- Benchmark: configs/benchmark.toml (100 MedQA training questions, five samples each), run on a Minerva L4, 15 December 2026.
- Pilot: 700 MedQA training questions on a Minerva L4, 9 December 2026. https://huggingface.co/datasets/dat450-medqa/medqa-qwen3-1.7b-reasoning-trace/tree/941a58bd20da03d7f5e8e1ffde205b4165acc30f/medqa-train
- Cawley and Talbot, 2010: JMLR 11, 2079–2107.
- Devic et al., 2025: Trace Length is a Simple Uncertainty Signal in Reasoning Models, arXiv preprint.
- Geifman and El-Yaniv, 2017: Selective Classification for Deep Neural Networks, NeurIPS. https://arxiv.org/abs/1705.08500
- Lee et al., 2022: Deduplicating Training Data Makes Language Models Better, ACL. https://arxiv.org/abs/2107.06499
- Freyer et al., 2026; Lee et al., 2026; Podolak and Verma, 2025: as cited in the project plan.
- Griot et al., 2025: the MetaMedQA paper, Nature Communications.
- Qwen3-1.7B model card: https://huggingface.co/Qwen/Qwen3-1.7B
- Dataset cards: https://huggingface.co/datasets/GBaker/MedQA-USMLE-4-options and https://huggingface.co/datasets/maximegmd/MetaMedQA; MedQA repository: https://github.com/jind11/MedQA
- CC BY 4.0: https://creativecommons.org/licenses/by/4.0/
- Hugging Face dataset viewer: https://huggingface.co/docs/hub/datasets-viewer
