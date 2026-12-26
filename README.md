# Potential-Based Guarantees for AI

**Doc link:** <https://github.com/brando90/potential-based-guarantees-for-ai/blob/main/README.md>

**TLDR:** Some learning guarantees hold on **every individual sequence**, with no stochastic assumption about the data. The starting point is Cover's 1965 result: if a target bound $\phi$ on the number of mistakes changes by at most $1/n$ when one label is flipped, and $\mathbb{E}\phi \ge 1/2$ when the labels are fair coin flips, then some algorithm makes at most $\phi$ mistakes on every sequence. It predicts toward the label with the lower future mistake allowance when the remaining future is filled in with random coin flips (putting mistake risk on the higher-allowance branch). This "potential function" / "relax-and-randomize" idea, together with minimax regret and its modern descendants (sequential Rademacher complexity, relaxations), is the core method of this repository. The goal is to apply it to 2026 AI systems, meaning LLMs and agents whose inputs are adversarial, non-stationary, or adaptively chosen, and to use today's models' strength at mathematics and Lean 4 to formalize and stress-test the guarantees.

**Status:** Active (`12-25-2026`). All six research memos, 27 completed experiment folders (`00`–`26`, see [`experiments/README.md`](experiments/README.md), [`paper_latex_and_notes/RESULTS_COMPANION_12-14-2026.md`](paper_latex_and_notes/RESULTS_COMPANION_12-14-2026.md), [`paper_latex_and_notes/mega_tech_report/mega_tech_report.pdf`](paper_latex_and_notes/mega_tech_report/mega_tech_report.pdf), [`paper_latex_and_notes/HONEST_ICML2027_READINESS_ASSESSMENT_12-25-2026.md`](paper_latex_and_notes/HONEST_ICML2027_READINESS_ASSESSMENT_12-25-2026.md), and the double-blind ICML 2027 + arXiv manuscripts in [`paper_latex_and_notes/ICML_2027_Potential_Guarantees/`](paper_latex_and_notes/ICML_2027_Potential_Guarantees/00_main_icml_2027.tex)), the shared [`src/potential_guarantees/`](src/README.md) Python library (`170/170` unified `pytest` checks passing across `src/` and all 22 experiment test suites), and twelve Lean `v4.36.0` modules (`Cover.lean`, `CoverPotential.lean`, `Judges.lean`, `HistoryDifficulty.lean`, `CoverLemma.lean`, `CoverCert.lean`, `OversightLadder.lean` `28/28`, `CoreExtensions.lean` `40/40`, `PotentialBench.lean` `24/24`, `AdmissibleRelaxations.lean` `43/43`, `AdaptiveOversightMinimax.lean` `49/49`, and `PotentialBench60.lean` `120/120`; `70/70` counterexample-certified semantically false mutants killed; see [`lean/README.md`](lean/README.md)) are live on `main` with `0` `sorry` and `0` `native_decide`.

**Author:** Brando Miranda

## Motivation

Most guarantees used to evaluate AI systems assume the data is drawn i.i.d. from a fixed distribution. Deployed LLMs and agents rarely face that setting: users, other agents, and the model itself choose the next input, distributions drift, and benchmarks are selected or contaminated. Online learning offers an alternative: bound performance on every sequence, however it was generated, relative to the best fixed strategy in hindsight (regret), or relative to a potential function chosen in advance.

Potential-function methods are attractive here because they are **deterministic and constructive**. A potential $\phi$ that satisfies a stability condition and a condition on random futures certifies an algorithm, and the algorithm is read off the potential by comparing $\phi$ after each possible move with the future randomized. The same idea reappears in minimax analyses of online learning, where the value of the game is a potential over the remaining rounds.

### Why now: 2026 LLMs and agents

- **Adaptive, adversarial inputs.** Agents act over long horizons and face inputs chosen in response to their outputs, which is exactly the setting individual-sequence guarantees are built for.
- **Models that are strong at math and Lean 4.** Frontier models can now draft and repair Lean 4 proofs. That makes it realistic to formalize potential-function lemmas and regret bounds in Lean 4, and to let models search for potentials or relaxations, with the Lean kernel as the final check.
- **Evaluation without distributional assumptions.** LLM-as-judge pipelines, scalable oversight, RL environment curricula, and benchmark difficulty claims all involve sequences of decisions whose statistics are not fixed in advance.

## Core research questions

- **Q:** Can potential-function / individual-sequence guarantees give useful, assumption-light guarantees for 2026 LLM and agent systems?
- **Q:** Can we formalize Cover's 1965 potential-function lemma and standard regret bounds in Lean 4, with the help of models that are strong at math and Lean?
- **Q:** Can these guarantees be applied to scalable oversight, LLM judges, RL environments, formal-verification benchmarks (VeriBench), the difficulty confound, and math reasoning after Putnam-AXIOM?

### Application threads (early, subject to change)

- **Scalable oversight.** Treat the choice of what to audit, and which auditor to trust, as an online game against an adaptive agent; ask whether minimax or potential arguments give guarantees that survive adaptive outputs. See [brando90/sublinear-scalable-oversight](https://github.com/brando90/sublinear-scalable-oversight).
- **LLM judges (mixture of judges).** Combine several judges as experts in a prediction-with-expert-advice game, and track which judge to trust over time with regret guarantees.
- **RL environments.** Choose which prompts or environments to train on as a bandit/online-learning problem, with regret as the measure of curriculum quality.
- **VeriBench.** Use sequential guarantees for benchmark evaluation and for checking formal-verification pipelines.
- **Difficulty confound.** Ask whether "difficulty" of a fixed task can be defined relative to a training history in a way that individual-sequence analyses make precise. See [brando90/the-difficulty-confound](https://github.com/brando90/the-difficulty-confound).
- **Post-Putnam-AXIOM math reasoning.** Apply potential-function guarantees to sequences of math problems and proof attempts, where the difficulty and the solver both change over time.

## Planned repository layout

Following the four-bucket research-repo layout used in Brando's other repos:

```
potential-based-guarantees-for-ai/
├── experiments/              # numbered dated studies: experiments/NN_<setup>_start_<DDMonYYYY>/
│   ├── README.md             # experiment index
│   └── ideas/                # unstarted proposals
├── paper_latex_and_notes/    # papers, notes, project memos, course-notes references
│   ├── memos/                # one memo per application thread
│   ├── course_notes_references.md   # original course URLs + Wayback Machine snapshots
│   └── course_notes_archive/ # local private mirror only (gitignored; not committed)
├── src/                      # shared code (online learners, potentials, simulations)
├── lean/                     # Lean 4 formalization (Cover 1965 potential lemma, regret bounds)
├── README.md  AGENTS.md  CLAUDE.md  LICENSE  .cursor/rules/
```

## Project memos

Each memo maps potential-function and online-learning tools onto one application thread. Targets:

| Thread | Memo path | Status |
|---|---|---|
| Scalable oversight | [`paper_latex_and_notes/memos/scalable-oversight.md`](paper_latex_and_notes/memos/scalable-oversight.md) | committed (revision 2) |
| LLM judges / mixture of judges | [`paper_latex_and_notes/memos/mixture-of-judges.md`](paper_latex_and_notes/memos/mixture-of-judges.md) | committed |
| RL environments | [`paper_latex_and_notes/memos/rl-env-scaling.md`](paper_latex_and_notes/memos/rl-env-scaling.md) | committed (revision 2) |
| Difficulty confound | [`paper_latex_and_notes/memos/difficulty-confound.md`](paper_latex_and_notes/memos/difficulty-confound.md) | committed |
| VeriBench | [`paper_latex_and_notes/memos/veribench.md`](paper_latex_and_notes/memos/veribench.md) | committed |
| Post-Putnam-AXIOM math reasoning | [`paper_latex_and_notes/memos/post-putnam-axiom-potential-functions.md`](paper_latex_and_notes/memos/post-putnam-axiom-potential-functions.md) | committed |

## Lean 4 formalization (planned)

[`lean/`](lean/README.md) is reserved for machine-checked statements, starting with:

1. **Cover's 1965 potential-function lemma:** existence of an algorithm whose mistakes are bounded by $\phi$ on every sequence, under the stability and random-future conditions on $\phi$.
2. **Regret bounds** for prediction with expert advice (for example Hedge / multiplicative weights) and the minimax value of the online prediction game as a potential.
3. **Relaxations:** upper bounds on the minimax value (sequential Rademacher complexity and admissible relaxations) as potentials.

## Course notes and references

The online-learning course notes that motivate this repository are linked, with Wayback Machine snapshots, in [`paper_latex_and_notes/course_notes_references.md`](paper_latex_and_notes/course_notes_references.md). The raw mirror of those notes is kept locally only and is not committed.

- T. M. Cover, "Behavior of sequential predictors of binary sequences," *Transactions of the Fourth Prague Conference on Information Theory, Statistical Decision Functions, Random Processes*, 1965.
- N. Cesa-Bianchi and G. Lugosi, *Prediction, Learning, and Games*, Cambridge University Press, 2006.

## Related repositories

- [brando90/sublinear-scalable-oversight](https://github.com/brando90/sublinear-scalable-oversight)
- [brando90/the-difficulty-confound](https://github.com/brando90/the-difficulty-confound)
- [brando90/provable-reward-hacking-tests-vs-proofs](https://github.com/brando90/provable-reward-hacking-tests-vs-proofs)
- [brando90/trustworthy-theorem-judges](https://github.com/brando90/trustworthy-theorem-judges)
- [brando90/agents-config](https://github.com/brando90/agents-config)

## License

[Apache License 2.0](LICENSE).
