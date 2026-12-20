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
   2. Two questions. Does enabling thinking improve Qwen's accuracy? Can a reader tell from the reasoning alone whether the answer is correct?
      - Status: decided
      - Basis: a separate model can read uncertainty from a reasoning trace (Podolak and Verma, 2025). In the Kev pilot, untrained Kev-4B spotted Qwen's wrong answers from the question and answer alone (AUROC 0.85 against 0.68 for the baselines in 6) and worse with the reasoning added (0.71), so a reader that sees the question judges from its own knowledge.
      - Not chosen: "does Kev spot Qwen's wrong answers better than the baselines in 6?", which the Kev pilot answers without the reasoning; a system that answers "I don't know" when Kev's score is low, which is an application of the second question and is left as future work.
   3. If time allows: Kev predicting from the first half of the trace.
      - Status: decided
      - Basis: possible on other tasks (Lee et al., 2026).

2. Datasets
   1. Train on MedQA (about 10,000 questions), test on MetaMedQA (about 1,300 questions).
      - Status: decided
   2. MetaMedQA is used only for the final evaluation. Settings are chosen on a held-out part of MedQA.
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
      - Basis: 20% gives about 2,000 validation questions, about 640 of them with both right and wrong traces, enough for a within-question score with an interval of about ±0.03.
      - Not chosen: 10%, which leaves about 320 such questions; 30%, which takes training data without a clear gain.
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
   8. On MedQA validation, force Qwen to pick an option at fixed thinking budgets and after the full trace. Measure accuracy at each budget and how well confidence ranks eventual correctness among traces still running.
      - Status: decided
      - Basis: fixed budgets are available during generation. Forcing a choice probes the saved prefix and differs from sampling with thinking disabled.
   9. On the mixed MedQA validation questions, force Qwen to pick an option after each tenth of its thinking, cut at a sentence end, and follow each answer through its cuts: whether the forced answer changes, and from which cut it stays on the answer's final option. The figure is drawn with matplotlib.
      - Status: decided
      - Basis: tenths put traces of different length at the same relative point, so the cuts show where in a trace an answer reaches its final option (early answering, Lanham et al., 2023). Exploratory, decided after the main design.

4. Labels
   1. A trace is correct when its final answer is the gold option.
      - Status: decided
   2. A MetaMedQA question whose answer is "None of the above" or "I don't know" has no correct option among A–D: every answer to it is wrong.
      - Status: decided
   3. A trace without an answer the parser can read counts as wrong. Accuracy over the traces that have an answer is reported next to it.
      - Status: decided
      - Basis: every question keeps its five traces. Our PA4 evaluation (DAT450, programming assignment 4) reported accuracy the same way.
      - Not chosen: leaving these traces out, because that removes the longest traces.
      - Note: an answer is read only from a line "Answer: X" that ends with the letter. In the full MedQA runs this leaves 20 finished traces with thinking and 163 without thinking with no answer.
      - Not chosen: reading the first letter of "Answer: C and D", which is guessing (3.6).

5. Kev
   1. Kev is fine-tuned to predict the probability that Qwen's answer is correct, from Qwen's thinking text alone: not the question, the options or the final answer line.
      - Status: decided
      - Basis: Kev is not given the question to answer itself (1.2). The thinking text still restates much of the case and often names the chosen option (7.3).
      - Not chosen: Kev also reading the question and options.
   2. Ablation: Kev trained on the question and answer without the reasoning.
      - Status: superseded by 5.1
      - Basis: Kev answers about two thirds of these questions correctly on its own (Freyer et al., 2026), so without the reasoning it can judge from its own knowledge instead of from Qwen's uncertainty.
   3. Unanswerable questions are not in Kev's training data; we test whether it holds them back anyway.
      - Status: superseded by 7.2
   4. Kev-0.8B, fine-tuned from the released checkpoint and also scored untrained.
      - Status: decided
      - Basis: in the Kev pilot Kev-0.8B answered 37% of the questions correctly and Qwen 53%, so the reader knows less than the writer. It runs on an L4.
      - Not chosen: Kev-4B, which answered 69% and could answer the questions itself.
   5. Kev reads the whole thinking text, up to 8,192 Kev tokens, the length it is validated for. Of a longer trace, Kev reads the last tokens that fit within 8,192; the question comes on top.
      - Status: decided
      - Basis: in the full run 55% of traces are longer than 1,024 tokens and 22% longer than 2,048, so a low limit would cut most traces; 49 of 50,890 are longer than 8,192 Kev tokens.
      - Not chosen: only the last part of the reasoning, where the conclusion is already made.
   6. Kev is fine-tuned in two settings, each run three times (5.9), with the same training settings and the same number of training questions: on a random sample of all training questions, and on the questions that have both right and wrong traces. The second shows whether a trace carries a signal of its own; the first shows what knowing which questions are hard adds. A good score shows that the traces contain a useful signal, not that Kev understands the reasoning.
      - Status: decided
      - Basis: in the full run, 69% of questions have five traces with the same label, and 75% of the label variance lies between questions, so training on all questions mostly teaches which questions are hard. Both settings are decided before any result, so neither is chosen afterwards.
      - Not chosen: one run on all questions; the first run on every training question, about three times the traces of the second; weighting the mixed questions; a loss over pairs within a question.
   7. Kev is fine-tuned with LoRA from the released model, three times per setting (5.9), with the settings of Kev's own fine-tuning recipe: learning rate 2e-5, two passes over the data, eight traces per update.
      - Status: decided
      - Basis: fewer trainable weights for 12,605 training traces per run, less memory, small adapter files. We used LoRA in programming assignment 5. The recipe is the one Kev's documentation gives for fine-tuning a released model. Four traces at a time, twice per update, was the fastest setting that fit in memory in the training test.
      - Not chosen: full fine-tuning, which is not tried.
   8. Kev is asked "Does this reasoning arrive at the right answer?" about each thinking text. The untrained Kev and every fine-tuned one get the same question.
      - Status: decided
      - Basis: the question names only what Kev sees and tells it nothing about the case.
   9. Each fine-tuning in 5.6 is run three times, with training seeds 0, 1 and 2. The three random runs use the same random sample, so in both settings only the training seed changes.
      - Status: decided
      - Basis: one run per setting cannot tell a difference between the settings from variation between runs.
      - Not chosen: one run per setting; a new random sample for each run.
   10. As an exploratory check on mixed MedQA validation questions, compare the released Kev readers (0.8B and 4B) on different parts of the trace and with access to the question or chosen answer. For traces with different wrong answers, compare how often Kev-4B’s scores and a shorter-trace rule agree with its independent option preference.
      - Status: decided
      - Basis: the trace can reveal both the case and the answer. Agreement is descriptive and cannot establish how the reader judged the trace.

6. Baselines
   1. Agreement among Qwen's five answers; Qwen's token probabilities; a rule based on reasoning length and hedging words; a TF-IDF model of the words in the thinking text.
      - Status: decided
      - Note: token probabilities are the average raw log probability (before temperature, top-p and top-k) over the whole output, truncated traces included. The answer letter's probability is not used: with thinking it is above 99% in 98% of traces and separates right from wrong answers worse than the average log probability (AUROC 0.56 against 0.62, full MedQA run).
      - Note: the length and hedging rule is a logistic regression on a trace's output tokens and its count of six hedge words in the thinking text (maybe, perhaps, possibly, considering, however, or; Devic et al., 2025), fitted on the training questions.
      - Note: the TF-IDF model is a logistic regression on words and word pairs of the thinking text, fitted once on each of Kev's two training sets (5.6), so each fit differs from a Kev run only in the reader.
      - Note: the length and hedging rule shows whether Kev reads more than length and hedging (Mann and Madhyastha, 2026). Agreement and token probabilities use what Kev does not get, Qwen's other answers and Qwen's own probabilities, and are reference points.
   2. Kev's own knowledge: the released Kev answers each question from the question and options alone, asked "Which option is the correct answer to this medical question?", and a trace's score is Kev's probability for the option Qwen chose, 0 when the answer cannot be read.
      - Status: decided
      - Basis: Kev-0.8B answers 38% of the MedQA training questions by itself (Kev answering run), and a trace restates the case and often names the chosen option (5.1), so Kev reading a trace may judge the answer instead of reading the reasoning. This score uses only Kev's knowledge and serves as a reference point; Kev gets a different input and question here, so the gap from it does not cleanly separate the two.
      - Not chosen: Kev's score on the traces split by whether Kev answers the question correctly, which leaves fewer mixed questions in each part; the fine-tuned Kevs answering, which are trained only to judge traces.

7. Evaluation
   1. AUROC of each score against whether the trace is correct.
      - Status: decided
      - Not chosen: risk–coverage curves, which describe a system that withholds answers (1.2).
   2. The test uses the 1,096 MetaMedQA questions that have a correct option among A–D. The other 277 are left out.
      - Status: decided
      - Basis: every answer to those 277 is wrong (4.2), so they cannot show whether a reader tells right from wrong.
   3. Every score is reported over all traces and within questions. Within questions, an AUROC is computed for each question that has both a right and a wrong trace, and the average over those questions is reported, so each question counts once; the number of questions where all traces are right or all are wrong is reported next to it. Every score has a 95% bootstrap interval over questions. The within-question score is the main one for Kev.
      - Status: decided
      - Basis: a trace restates the case, so a reader can learn which questions are hard without reading how the reasoning went. In the Kev pilot, a word-count model on the reasoning scored AUROC 0.64 over all traces and 0.52 within questions.
   4. Question 1: accuracy with thinking on and off on the test questions, the difference with a 95% bootstrap interval over questions, and how many questions reasoning helps and how many it hurts. Questions that change by at least three answers of five are counted separately. The MedQA questions are reported as support.
      - Status: decided
      - Basis: a change of one or two answers of five can be sampling noise.
   5. Best-of-five accuracy is reported next to the AUROCs: the accuracy when the highest-scored of a question's five answers is selected, averaged over ties.
      - Status: decided
      - Basis: it shows in accuracy what a score gains by choosing among Qwen's answers.
   6. A fine-tuning setting run three times (5.9) is reported as the mean of its three runs' results, computed within each bootstrap draw, with the three runs' values next to it.
      - Status: decided
      - Basis: the interval then covers which questions were drawn, and the three values show how much the runs differ, which the interval does not.
      - Not chosen: averaging the three runs' scores for each trace, which describes no trained model; reporting the six runs as separate readers.

8. Storage and environment
   1. Generated data is stored as a public Hugging Face dataset whose card credits MedQA and MetaMedQA. Every run names the dataset revision it used.
      - Status: decided
      - Basis: one shared copy for all machines; a revision pins exactly which data a result came from. Hugging Face shows private datasets in its viewer only on paid plans.
      - Not chosen: a private dataset, which we could not browse.
      - Note: public answers to MetaMedQA questions can end up in other models' training data.
   2. Python environment with uv: pyproject.toml, uv.lock and a fixed Python version.
      - Status: decided
      - Not chosen: requirements.txt; conda.
   3. scikit-learn for the split, word 5-grams and AUROC, and NumPy for the bootstrap.
      - Status: decided
      - Basis: a tested library replaces hand-written code.

## Sources

- Project plan: our project description, December 2026.
- Benchmark: configs/benchmark.toml (100 MedQA training questions, five samples each), run on a Minerva L4, 15 December 2026.
- Pilot: 700 MedQA training questions on a Minerva L4, 9 December 2026. https://huggingface.co/datasets/dat450-medqa/medqa-qwen3-1.7b-reasoning-trace/tree/941a58bd20da03d7f5e8e1ffde205b4165acc30f/medqa-train
- Kev pilot: untrained Kev-0.8B and Kev-4B on 697 questions of the pilot, run by Harry outside the repo, 11–12 December 2026; scripts and numbers are not in the repo.
- Kev README: "Fine-Tune on Your Own Data", https://github.com/jaredpalmer/kev at commit 799b730.
- Kev answering run: untrained Kev-0.8B answering the 10,178 MedQA training questions without a trace on a Minerva L40S, run by Harry outside the repo, 16 December 2026; 3,880 correct.
- Training test: the 80 longest and 400 random traces on a Minerva L40S, run by Harry outside the repo, 16 December 2026.
- Cawley and Talbot, 2010: JMLR 11, 2079–2107.
- Devic et al., 2025: Trace Length is a Simple Uncertainty Signal in Reasoning Models, arXiv preprint.
- Lee et al., 2022: Deduplicating Training Data Makes Language Models Better, ACL. https://arxiv.org/abs/2107.06499
- Mann and Madhyastha, 2026: Effort and Confidence: Surface Markers in Reasoning Traces Predict Correctness on Insight Puzzles, INLG.
- Freyer et al., 2026; Lee et al., 2026; Podolak and Verma, 2025: as cited in the project plan.
- Griot et al., 2025: the MetaMedQA paper, Nature Communications.
- Qwen3-1.7B model card: https://huggingface.co/Qwen/Qwen3-1.7B
- Dataset cards: https://huggingface.co/datasets/GBaker/MedQA-USMLE-4-options and https://huggingface.co/datasets/maximegmd/MetaMedQA; MedQA repository: https://github.com/jind11/MedQA
- CC BY 4.0: https://creativecommons.org/licenses/by/4.0/
- Hugging Face dataset viewer: https://huggingface.co/docs/hub/datasets-viewer
