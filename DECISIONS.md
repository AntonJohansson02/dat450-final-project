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
   3. If time allows: Kev predicting from the first half of the trace.
      - Status: decided
      - Basis: possible on other tasks (Lee et al., 2026).

2. Datasets
   1. Train on MedQA (about 10,000 questions), test on MetaMedQA (about 1,300 questions).
      - Status: decided
   2. MetaMedQA is used only for the final evaluation. Thresholds and other settings are chosen on a held-out part of MedQA.
      - Status: proposed
      - Basis: tuning on the test set overstates results (Cawley and Talbot, 2010).
   3. Overlap between the MedQA questions we train on and MetaMedQA.
      - Status: open
      - Note: MetaMedQA is built from MedQA questions (Griot et al., 2025); which split, and whether any overlap remains, is to be checked.
   4. Which copy of each dataset we load (source and revision), and whether its license lets us publish question text.
      - Status: open

3. Generation
   1. Five sampled answers per question.
      - Status: decided
   2. Qwen sees options A–D only, in both training and test data.
      - Status: decided
   3. A separate baseline run on MetaMedQA where Qwen also sees "None of the above" and "I don't know", to measure how often it abstains on its own.
      - Status: decided
   4. Traces are generated on Minerva, Google Colab and our own computers by one script, with the same prompt, model revision and sampling settings everywhere. Each trace records how and where it was made.
      - Status: proposed
      - Basis: all traces should come from the same generator; the record lets us check this.
   5. Sampling settings, token limit, precision and inference library (vLLM or Transformers).
      - Status: open
      - Note: the Qwen3 model card recommends temperature 0.6, top-p 0.95 and top-k 20 in thinking mode. Colab's T4 GPU has no bfloat16.
   6. Traces cut off at the token limit and answers that cannot be parsed are kept and labelled, not dropped or guessed.
      - Status: proposed

4. Labels
   1. A trace is correct when its final answer is the gold option.
      - Status: decided
   2. A MetaMedQA question whose answer is "None of the above" or "I don't know" has no correct option among A–D: every answer to it is wrong, and the right outcome is "I don't know".
      - Status: decided
   3. Whether traces without a parsed answer count as wrong or are left out.
      - Status: open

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

7. Evaluation
   1. Risk–coverage curves (wrong answers that get through and correct answers held back, at each threshold) and AUROC.
      - Status: decided
   2. Reported separately: how many MetaMedQA questions without a correct option Kev holds back.
      - Status: decided

8. Storage and environment
   1. Generated data is stored as a Hugging Face dataset, private while the project runs. Every run names the dataset revision it used.
      - Status: proposed
      - Basis: one shared copy for all machines; a revision pins exactly which data a result came from.
   2. Python environment with uv: pyproject.toml, uv.lock and a fixed Python version.
      - Status: proposed
      - Not chosen: requirements.txt; conda.

## Sources

- Project plan: our project description, December 2026.
- Cawley and Talbot, 2010: JMLR 11, 2079–2107.
- Freyer et al., 2026; Lee et al., 2026; Podolak and Verma, 2025: as cited in the project plan.
- Griot et al., 2025: the MetaMedQA paper, Nature Communications.
- Qwen3-1.7B model card: https://huggingface.co/Qwen/Qwen3-1.7B
