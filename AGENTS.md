# Project: brando90/potential-based-guarantees-for-ai

**Doc link:** <https://github.com/brando90/potential-based-guarantees-for-ai/blob/main/AGENTS.md>

**TLDR:** Research repository on potential-function and individual-sequence guarantees from online learning (Cover's 1965 potential-function lemma, minimax regret, relax-and-randomize), applied to 2026 LLMs and agents: scalable oversight, LLM judges, RL environments, VeriBench, the difficulty confound, and post-Putnam-AXIOM math reasoning. The project plans Lean 4 formalization of the potential lemma and regret bounds, using models' strength at math and Lean 4, plus experiments that test the guarantees on real model, judge, and agent behavior. Work in numbered dated `experiments/` folders straight on `origin/main` (experiments over branches; no feature branches, PRs, or issues), and follow Brando's shared `agents-config` standards. This repository is **public**: never commit the raw mirror of course notes, PDFs, or web pages. `AGENTS.md` and `CLAUDE.md` are byte-identical.

## Start here

At each new non-trivial task, refresh and read the home-level index `~/agents-config/INDEX_RULES.md`, and follow its triggered rules:

```bash
if [ -d "$HOME/agents-config/.git" ]; then git -C "$HOME/agents-config" pull --ff-only
else git clone https://github.com/brando90/agents-config.git "$HOME/agents-config"; fi
```

If offline, read <https://raw.githubusercontent.com/brando90/agents-config/main/INDEX_RULES.md>. Also read `~/agent-sync/PRIORITIES.md`, `~/agent-sync/coding/STATE.md`, and the last 20 lines of `~/agent-sync/coding/log.md` at task start, and append one log line (plus update `coding/STATE.md` if state changed) at task end.

Then read [README.md](README.md), including the core research questions and application threads.

## 1. Repository identity and layout

- **Standalone repository:** `origin` is `brando90/potential-based-guarantees-for-ai` (<https://github.com/brando90/potential-based-guarantees-for-ai>, not a fork). Single `main` branch. Public.
- **Naming:** the repository and its title are named after the science (potential-based, individual-sequence guarantees). Cite source authors normally in references and notes, but do not rename the repo or retitle it after a person.
- **Four-bucket root layout** (agents-config `skills/expt-folders/references/research-repo-layout.md`):
  - [experiments/](experiments/README.md): every study, with its scripts, protocols, logs, and results; unstarted proposals in `experiments/ideas/`.
  - [paper_latex_and_notes/](paper_latex_and_notes/README.md): papers, research notes, project memos (`memos/`), and [course-notes references](paper_latex_and_notes/course_notes_references.md).
  - [src/](src/README.md): shared code (online learners, potential computations, simulations) and shared prompts.
  - [lean/](lean/README.md): Lean 4 (`v4.36.0`) formalization of Cover's 1965 potential-function lemma, regret bounds, and relaxations.
- **Status:** Active (`12-29-2026`). All six research memos, 34 experiment folders (`00`–`33`), the shared `src/potential_guarantees/` Python library (including the hardened kernel-level `PotentialBench` evaluator, `237/237` `pytest` checks passing as of `12-30-2026`), thirteen Lean 4.36.0 modules (`Cover.lean`, `CoverPotential.lean`, `Judges.lean`, `HistoryDifficulty.lean`, `CoverLemma.lean`, `CoverCert.lean`, `OversightLadder.lean`, `CoreExtensions.lean`, `PotentialBench.lean`, `AdmissibleRelaxations.lean`, `AdaptiveOversightMinimax.lean`, `PotentialBench60.lean`, `RLVRSupportAndSpotCheck.lean`), the 34-result chronological `mega_tech_report.pdf`, and the double-blind ICML 2027 + arXiv paper manuscripts (`paper_latex_and_notes/ICML_2027_Potential_Guarantees/{00_main_icml_2027.pdf,00_main_arxiv.pdf}`) are committed on `main`. Never invent results, numbers, or citations.

## 2. Research workflow: numbered dated experiment folders straight to `main`

Commit and push directly to `main`, following the owner's standing instruction.
Inspect changes and preserve concurrent work: `git pull --rebase` before pushing,
never force-push, and never clobber in-flight edits. Each piece of work lives in
`experiments/<name>/` on `main`, never in a long-lived branch. Use
`experiments/NN_<setup_name>_start_<DDMonYYYY>/` as the canonical record.
Do not create branches or pull requests for that work. Shared files such as
`README.md`, `AGENTS.md`, `CLAUDE.md` and the manuscript stay where they belong.

- **Experiments over branches:** put every new experiment, analysis, literature review, or course-note summary in its own numbered dated folder on `main`, using the local `America/Los_Angeles` date. New studies take the next free two-digit number; never reuse or overwrite an existing folder. Put unstarted proposals in `experiments/ideas/<descriptive_setup>/`.
- **Keep data and code together:** keep each experiment's `README.md` (question, hypothesis, decision criterion), frozen `PROTOCOL.md`, scripts, configs, logs, results, and `results.md` inside its folder, and update [experiments/README.md](experiments/README.md) in the same commit.
- **Stray branches:** if any non-`main` branch exists locally or on `origin`, inspect its diff against `main` so no unique work is lost, merge it into `main`, push `main`, and delete the merged branch so only `main` remains.
- **Clean staging:** stage with explicit pathspecs (`git add -- <files>`), never `git add -A`. Do not edit root `.gitignore` unless Brando explicitly asks. Credentials, API keys, `.env`, and private secrets never enter Git.
- **Public-repo rule for course material:** the local mirror of online-learning course notes, slides, and web pages lives in `paper_latex_and_notes/course_notes_archive/` and is gitignored. Never commit it or force-add it. Link the original URLs and their Wayback Machine snapshots in [paper_latex_and_notes/course_notes_references.md](paper_latex_and_notes/course_notes_references.md) instead. Before pushing, check `git ls-files paper_latex_and_notes/course_notes_archive` lists only its `README.md`.
- **Synchronized instructions:** keep `AGENTS.md` and `CLAUDE.md` byte-identical (`cmp -s AGENTS.md CLAUDE.md`) and consistent with [`.cursor/rules/`](.cursor/rules/).

## 3. Research directions and standards

- **Core method:** guarantees that hold on every individual sequence, with no stochastic assumptions. Cover (1965): if a mistake bound $\phi$ changes by at most $1/n$ per flipped label and has expectation at least $1/2$ under fair coin-flip labels, some algorithm makes at most $\phi$ mistakes on every sequence, by predicting toward the label with the lower future mistake allowance when the future is simulated with random labels (putting mistake risk on the higher-allowance branch). Related tools: minimax regret, potential-based analyses, relaxations and sequential Rademacher complexity, experts and bandits.
- **Application threads:** scalable oversight, LLM judges (mixture of judges), RL environments, VeriBench, the difficulty confound, and post-Putnam-AXIOM math reasoning. Each thread has a memo in `paper_latex_and_notes/memos/`.
- **Frame for 2026 LLMs and agents:** state clearly which sequence is adversarial or adaptive (inputs, users, agents, judges), what the comparator class is, and what the guarantee buys in practice.
- **Lean formalization (planned):** guarantees stated as theorems are machine-checked in Lean 4 (pinned toolchain, zero `sorry`, `#print axioms` within `propext`, `Classical.choice`, `Quot.sound`, compiler output saved), alongside deterministic seeded `pytest` numerical checks. Models may draft or repair proofs, but a claim counts as formalized only when Lean checks it. Label anything not Lean-checked explicitly (`"numerically checked, Lean pending"`, `"analytical"`, or `"cited"`).
- **Checking assumptions against reality:** individual-sequence guarantees avoid distributional assumptions, but applying them needs a faithful mapping (what is the loss, the comparator, the feedback). State each modeling assumption explicitly and test it against real model, judge, and agent behavior; record where it holds or fails.
- **Pre-registration:** commit `PROTOCOL.md` (question, hypotheses, metrics, splits, decision rules, budget) before measured runs. Use `train` / `validation` / `test` splits only, with no train/eval overlap.
- **Retain counterevidence:** report `NOT_ESTABLISHED` and `NOT_SUPPORTED` gates with the same prominence as `SUPPORTED` gates.
- **Research precision:** read every number, setting, and citation from committed files or receipts before writing it; never fabricate.

## 4. Result clarity and reporting

- Every reported number, table, plot, and caption states the data and split with exact `n`, the metric (name, definition, range, better direction), the difference order in words, the uncertainty (interval type, resampling unit, draws), and the model/judge, harness, and compute used.
- Call `ax.grid(True)` on every new or regenerated Matplotlib data subplot. Keep `results.md` and `CKPT_*.md` live.
- Keep replies short and results-first, and end with `TLDR-end: [potential-based-guarantees-for-ai: <task>] ...`.

## 5. Verification and opt-in QA

- **Before pushing:** run relevant `pytest` / `test_*.py` suites and `lake build` if Lean files changed, `cmp -s AGENTS.md CLAUDE.md`, check that local Markdown links resolve on edited docs, confirm no mirrored course files are staged, and run `git diff --check`.
- **Model-reviewer QA** (`light qa`, `mid qa`, `mega qa`) is explicit opt-in only (agents-config Hard Rule 3).

## 6. Related repositories

- `brando90/agents-config`
- `brando90/agent-sync`
- `brando90/sublinear-scalable-oversight`
- `brando90/the-difficulty-confound`
- `brando90/provable-reward-hacking-tests-vs-proofs`
- `brando90/trustworthy-theorem-judges`
