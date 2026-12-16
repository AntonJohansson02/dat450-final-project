# Working in this repository

Anton and Harry work in this repository, each with Claude Code. This file is the instruction set for both people and both assistants; Claude Code loads it automatically.

## Project

DAT450 final project, Chalmers, December 2026 to January 2027; deadlines are in README.md. Qwen3-1.7B answers multiple-choice medical questions with reasoning, five samples per question. A second model, Kev, reads a reasoning trace and predicts the probability that Qwen's answer is correct; below a threshold the system answers "I don't know". Training data comes from MedQA, test data from MetaMedQA. Kev is compared with simple baselines and with Kev trained without the reasoning.

## Decisions

- Before changing anything, read the sections of DECISIONS.md that the change touches. If the change conflicts with a decision, stop and say so; do not work around it.
- A change that goes against a decision edits it in DECISIONS.md in the same pull request. A pull request that implements a proposed decision sets it to decided.
- An assistant may draft a decision; a person approves it.

## Branches and pull requests

- One branch per change, kept small: one step of the pipeline or one fix. Names: `anton/<topic>`, `harry/<topic>`. Each branch has its own worktree, in a folder next to the main checkout.
- Every change goes through a pull request to main. Anton and Harry may override this when they judge it right.
- Open the pull request as a draft as soon as you start, so the other person can see who is doing what. It stays a draft while it waits on a decision or another pull request.
- A pull request that depends on another is branched from it, and rebased onto main once that one merges.
- The author may merge their own pull request. Review comments get a reply saying what changed.
- Pull requests are merged with rebase; squash and merge commits are switched off, and the branch is deleted on merge.
- No merge commits, on main or on a branch. Bring a branch up to date with `git rebase origin/main`, then `git push --force-with-lease`. Never force-push main.
- Assistants do not push to main or merge unless asked.
- Whoever opens a pull request has read every line of it and can explain it.

## Commits

- Every commit lands on main as it is, so each one is clean and complete, and tests pass on every commit, not only the last.
- The title says what the commit adds or changes: "Add answer parser". A short body says what it does and ends with the decisions it follows, e.g. "Decisions: 3.5, 3.6."
- Review changes are pushed as fixup commits (`git commit --fixup <commit>`), so the reviewer sees what changed. After approval the author squashes them (`git rebase --autosquash origin/main`) before merging. No fixup or "address feedback" commits on main.

## Writing

- Write as little as possible. A pull request: at most three sentences, then the decision lines from the template.
- No file lists, test output, headings or emojis in pull requests. No new documents unless asked.
- DECISIONS.md has one or two sentences per decision; how something is implemented belongs in the code.

## Code

- The simplest code that runs the experiment. No code for later use, no general frameworks.
- Explicit over compact: descriptive names, not single letters; one step per line, with intermediate results named; type hints on function signatures. Edge cases, such as a truncated trace or a missing answer, are handled where they can be seen.
- Clarity first. Vectorize or batch when the code runs over the whole dataset or a run is measurably too slow, and keep the names readable when you do.
- Every setting is written out and comes from a config file that is saved with the outputs. No defaults, in our own code or in library calls: vLLM's default `max_tokens` is 16.
- No docstrings. A comment only when the reason for something cannot be seen in the code. No commented-out code.
- Errors fail loudly, with short messages. No `try`/`except` that hides a failure.
- Tests use small made-up data, never the real datasets.
- No new dependency without a decision.
- No notebooks in the repository.

## Data

- No datasets, generated traces, checkpoints or outputs in git, not even on a branch. Small result tables and figures for the report may be committed.
- Nothing is dropped or corrected silently: every exclusion or fix is counted and reported.

## Report

- Overleaf holds the shared report. In the main checkout, clone it once into `report/`. Leave it out of branch worktrees.
- Copy the Git URL from the Overleaf project and run `git clone <overleaf-git-url> report`. When prompted, use `git` as the username and a personal Git token from Overleaf Account Settings as the password.
- Agree who edits each section and pause browser edits to that section during local work. Use one `.tex` file per section under `report/sections/` and one sentence per line.
- From the main checkout, run `git -C report pull --rebase` before editing. Review and commit changes in `report/`, then repeat the pull before pushing. Stop on conflicts.
- Avoid Git pushes during review in Overleaf. A push can move or erase comments and tracked changes.
- Assistants push to Overleaf only when asked. Never force-push to Overleaf.
