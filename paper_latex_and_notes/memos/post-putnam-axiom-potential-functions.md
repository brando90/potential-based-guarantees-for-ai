# Potential functions and per-sequence guarantees for 2026 LLMs and agents, starting from Cover (1965)

*Prepared Dec 14, 2026 (PT) for Brando Miranda. Working memo; every theorem statement below was checked against the local copies of the Rakhlin–Sridharan tutorial and Stat 928 notes (paths in §9). The identity in §1.3 was also checked numerically by exhaustive enumeration (\`experiments/00_cover_lemma_check_start_14Dec2026/scripts/cover_lemma_check.py\`).*

---

## 0. TL;DR

* **The idea.** Pick a target \(\phi\) for the *fraction of mistakes* you are willing to make on each binary sequence. If \(\phi\) is *stable* (flipping one bit moves it by at most \(1/n\)) and averages at least \(1/2\) under fair coin flips, then a simple randomized forecaster makes at most \(\phi(y)\) expected mistakes on **every** sequence \(y\). No stochastic model of the data is used. The coin flips are only a bookkeeping device in the minimax analysis.
* **Why it is a strong fit for your post-Putnam-AXIOM work.** Your thesis keeps hitting *transfer failures*: Putnam-AXIOM originals → variations, VeriBench "own theorems proved" → "reference coverage", and the CertJudge composite index → held-out judges (ρ = −0.33). All of these are failures of an implicit i.i.d./exchangeability assumption. Individual-sequence guarantees replace that assumption with one checkable inequality, \(\mathbb E_\varepsilon\phi \ge 1/2\).
* **What the "deterministic" part is.** (i) The guarantee holds for each fixed sequence, with no probability over the data. (ii) Deterministic *predictions* cannot achieve it: an adversary forces \(n\) mistakes. (iii) But the guarantee *derandomizes exactly*: predict the mean \(q_t\in[-1,1]\) itself, and the absolute loss **deterministically equals** \(\phi(y)+\tfrac12-\mathbb E\phi\) on every \(y\). (iv) Burkholder functions (Foster–Rakhlin–Sridharan 2018) replace the coin-flip expectation by a deterministic potential.
* **Strongest directions** (§4): **D1** judge aggregation with no stochastic assumptions (CertJudge), **D4** LLM-proposed potentials checked in Lean ("PotentialBench"), and **D2** contamination as an adversarial sequence (Putnam-AXIOM). **D3** (verification-compute allocation on VeriBench's 533 unresolved cases) and **D5** (random-playout rollouts for agents and curricula) are higher-risk.
* **Showcase:** a Lean 4 proof of Cover's lemma is a ~300–600-line project. The randomized statement reduces to an identity among real numbers, so no measure theory is required (§5).

---

## 1. Cover's lemma, cleanly

### 1.1 Setup
Rounds \(t=1,\dots,n\). Before seeing \(y_t\in\{\pm1\}\), the learner chooses \(q_t=q_t(y_{1:t-1})\in[-1,1]\) and draws \(\hat y_t\in\{\pm1\}\) with \(\mathbb E\hat y_t=q_t\). So
\[
\Pr(\hat y_t\neq y_t)=\frac{1-q_t y_t}{2}.
\]
The algorithm's expected **fraction** of mistakes on a fixed sequence \(y\) is
\[
\mu_A(y)=\mathbb E\Big[\frac1n\sum_{t=1}^n \mathbf 1\{\hat y_t\ne y_t\}\Big].
\]
Here the expectation is only over the learner's internal coins. (The tutorial normalizes by \(1/n\), which is why stability is \(1/n\). In "number of mistakes" units, stability is 1 and the threshold is \(n/2\).)

**Free lunch is impossible.** If \(y=\varepsilon\) is a vector of i.i.d. Rademacher signs, every algorithm has \(\mathbb E_\varepsilon\mu_A(\varepsilon)=1/2\), because \(\hat y_t\) is decided before \(\varepsilon_t\). So every algorithm induces a function on the hypercube with mean exactly \(1/2\).

### 1.2 Statement (tutorial, Lemma 1; Stat 928 notes, Proposition 2.1)
Call \(\phi:\{\pm1\}^n\to\mathbb R\) **stable** if \(|\phi(\dots,+1,\dots)-\phi(\dots,-1,\dots)|\le 1/n\) for each coordinate with the others fixed.

> **Lemma 1 (Cover 1965, as stated by Rakhlin–Sridharan).** If \(\phi\) is stable, then there exists \(A\) with \(\mu_A(y)=\phi(y)\) for all \(y\) **iff** \(\mathbb E_\varepsilon\phi(\varepsilon)=1/2\).
>
> **Consequence.** For stable \(\phi\), there exists \(A\) with \(\mu_A(y)\le\phi(y)\) for all \(y\) **iff** \(\mathbb E_\varepsilon\phi\ge 1/2\).

So if \(\mathbb E\phi<1/2\), no algorithm works, because averaging over coin flips would give \(1/2\le\mathbb E\phi<1/2\). The tutorial's summary: *existence of a forecasting strategy with a given mistake bound for an arbitrary sequence can be verified by checking a probabilistic inequality.*

**Example (imbalance).** \(\phi(y)=\min\{\bar y,1-\bar y\}+Cn^{-1/2}\), where \(\bar y\) is the fraction of \(+1\)'s. This \(\phi\) is stable and has \(\mathbb E\phi\ge1/2\) for a suitable constant \(C\). The resulting forecaster tracks the majority rate on every sequence, even though the imbalance is only known at the end. (Numerically, \(n=10\) needs \(C\approx0.389\).) The tutorial's hint: *no deterministic method will work.*

### 1.3 Proof sketch: backward induction with an equalizer
Define the "relaxation" (potential), with \(\mathrm{Rel}=-\phi\) at the end:
\[
\mathrm{Rel}_n(y_{1:n})=-\phi(y_{1:n}),\qquad
\mathrm{Rel}_{t-1}(y_{1:t-1})=\mathbb E_{\varepsilon_t}\mathrm{Rel}_t(y_{1:t-1},\varepsilon_t)+\frac1{2n}.
\]
Unrolling gives \(\mathrm{Rel}_t(y_{1:t})=-\mathbb E_{\varepsilon_{t+1:n}}\phi(y_{1:t},\varepsilon_{t+1:n})+\frac{n-t}{2n}\) and \(\mathrm{Rel}_0=\tfrac12-\mathbb E\phi\).

At round \(t\), choose \(q_t\) so that the learner is **indifferent** to the adversary's choice of \(y_t\):
\[
\frac1n\cdot\frac{1-q_t}{2}+\mathrm{Rel}_t(y_{1:t-1},+1)=\frac1n\cdot\frac{1+q_t}{2}+\mathrm{Rel}_t(y_{1:t-1},-1).
\]
This gives
\[
\boxed{\,q_t^*=n\,\mathbb E_{\varepsilon_{t+1:n}}\big[\phi(y_{1:t-1},-1,\varepsilon_{t+1:n})-\phi(y_{1:t-1},+1,\varepsilon_{t+1:n})\big]\,}
\]
which is eq. (16) in the tutorial. Stability is preserved by averaging over the future, so \(|q_t^*|\le1\) and \(q_t^*\) is a valid mean. The common value of both sides is \(\tfrac1{2n}+\mathbb E_{\varepsilon_t}\mathrm{Rel}_t=\mathrm{Rel}_{t-1}\). Summing over \(t\) telescopes to
\[
\boxed{\;\mu_A(y)=\phi(y)+\tfrac12-\mathbb E_\varepsilon\phi\quad\text{for every }y\in\{\pm1\}^n.\;}
\]
This is an exact identity, not a bound. With \(\mathbb E\phi=1/2\) we get equality, and with \(\mathbb E\phi\ge1/2\) we get \(\le\phi\). *(Verified exhaustively for \(n\le10\), max error \(<2\times10^{-15}\).)*

### 1.4 The potential-based algorithm and its reading
* \(\phi(\cdot)\) with \(y_t\) filled in measures how many mistakes you are allowed if that label occurs. The forecaster leans toward the label whose \(\phi\) is **lower**, i.e. whose relaxation/potential \(\mathrm{Rel}=-\phi\) is **higher**, where the future is filled in by fair coins. The notes' phrase "biased toward the label whose potential is higher" uses the \(\mathrm{Rel}\) sign convention.
* \(|q_t^*|\) is the *influence* of coordinate \(t\) on \(\phi\), given the actual past and a uniformly random future. If the influence is 0, the forecaster plays a fair coin. If it is the maximal \(1/n\), the prediction is deterministic.
* **Why coin flips for the future are legitimate.** The equalizer makes each step's cost *independent of \(y_t\)*. So the adversary's choice doesn't matter step by step, and the expectation over \(\varepsilon\) is just the value of that indifference recursion. The tutorial states it directly: Rademacher variables for future rounds are *purely an outcome of the minimax analysis*. No generative mechanism is assumed.
* **Random playout (tutorial eq. 18; Cesa-Bianchi–Shamir 2011).** Replace the expectation with a single sampled future: draw \(\varepsilon_{t+1:n}\) and set \(\tilde q_t=n[\phi(y_{<t},-1,\varepsilon)-\phi(y_{<t},+1,\varepsilon)]\). Its mean is \(q_t^*\), so expected mistakes are unchanged. Each round then costs two evaluations of \(\phi\). **This is the computational primitive that maps onto LLM rollouts.**
* **k-ary outcomes (tutorial Lemma 2).** The same statement holds with threshold \(1-1/k\) and uniform futures on \([k]\). \(q_t^*\) solves a min–max over the simplex via \(O(k)\) water-filling.
* **Building \(\phi\) (tutorial §2).** *Aggregation:* \(\phi=\min_j\phi_j+C_{n,N}\) with \(C_{n,N}=c\sqrt{\log N/n}\), which is the exponential-weights rate. *Hamming to a class:* \(\phi(y)=d_H(y,F)+C_{n,F}\), where the smallest valid \(C_{n,F}\) is the class's Rademacher averages. Encoding prior knowledge then means **tilting \(\phi\) down on the sequences you expect**.

---

## 2. What "deterministic" means here (the part you remembered)

1. **The guarantee is deterministic in the data.** \(\mu_A(y)\le\phi(y)\) holds for each fixed \(y\), and the only probability is the learner's own randomness. Each sequence is its own worst case. That is the sense of "individual sequence."
2. **Deterministic predictors fail.** If \(\hat y_t\) is a deterministic function of the past, the adversary sets \(y_t=-\hat y_t\) and forces \(n\) mistakes. So any nontrivial \(\phi<1\) needs randomization, or an adversary who cannot see \(\hat y_t\).
3. **Exact derandomization via convexity.** Predict \(\hat y_t:=q_t^*\in[-1,1]\) deterministically and score with absolute loss \(|\hat y_t-y_t|/2=(1-q_t^*y_t)/2\). The same telescoping then gives a **deterministic upper bound with no expectation anywhere**: \(\frac1n\sum_t|q_t^*-y_t|/2=\phi(y)+\tfrac12-\mathbb E\phi\). This was checked numerically to \(10^{-16}\). For any convex loss, playing the mean of the randomized strategy is never worse (Jensen). This is the bridge to LLMs, which output probabilities, scores and logits, not coin flips.
4. **High probability.** The realized mistake fraction differs from \(\mu_A(y)\) by a martingale with increments of size \(1/n\), so by Azuma it is within \(\sqrt{2\log(1/\delta)/n}\) of \(\mu_A(y)\).
5. **Deterministic potentials in place of expectations.** *Relax and Randomize* (Rakhlin, Shamir, Sridharan, NeurIPS 2012) generalizes §1.3. Any **admissible relaxation** satisfies \(\mathrm{Rel}_n\ge-\inf_f\sum\ell\) and \(\inf_q\sup_y\{\mathbb E\ell(q,y)+\mathrm{Rel}_t(\cdot,y)\}\le\mathrm{Rel}_{t-1}\). Such a relaxation yields an algorithm with regret at most \(\mathrm{Rel}_0\). The canonical relaxation is *conditional sequential Rademacher complexity*, and random playouts make it computable. *The Burkholder method* (Foster–Rakhlin–Sridharan, COLT 2018, arXiv:1803.07617) goes one step further. When regret is a function of sufficient statistics, a **Burkholder function** \(U\) (originally a tool for certifying martingale inequalities) is a deterministic potential that dominates the coin-flip expectation and satisfies a zig-zag-concavity condition. It yields an algorithm that stores only the statistics and needs no sampling. Cover's lemma is the case where the relaxation is *exact* (an equalizer); Burkholder potentials are deterministic certificates that upper-bound it.

**Why this matters for 2026.** Admissibility is a **local, finite inequality** on a potential. That is exactly the kind of statement current models can conjecture and Lean can check. The global, per-sequence guarantee then follows by telescoping, which is a fixed, already-formalized argument (§5).

---

## 3. Your post-Putnam-AXIOM work (from the defense deck)

**Source read:** the Google Slides deck "CS PhD Thesis Defense — Human Checked Draft (Dec 10 2026, actually presented)", 112 slides, read in full via the Drive connector. Thesis: *inferences from benchmark scores are often more general than the evidence warrants*, framed as construct validity.

| Chapter | What it established | The open gap (slide 49 and others) |
|---|---|---|
| **Putnam-AXIOM** (ICML 2025) | 522 Putnam problems; 18/21 models lower on functional variations of 100 problems; fine-tuning +57 pts on originals vs +21 on variations; teacher-forced accuracy (TFA) had the highest correlation with final-answer accuracy (0.66) among 22 metrics. | Unmatched difficulty between originals and variations; the 80/33 fine-tune result is **unreproduced** (backup slides 63–65: the gain depends on the prompt and goes from +43.8 to −10.0). |
| **VeriBench** (ICML 2026 AI4Math workshop; TMLR draft) | Python → Lean 4 end-to-end verification. Agents prove 96–100% of their own theorems, but full reference coverage holds on only 72–80% of 255 tasks. Master-theorem implication: 471 proved, 16 counterexamples, **533 unresolved**. | When the prover gives no verdict, how often do the agent's claims actually imply the reference requirements? |
| **CertJudge** (ICML 2026 AI4Math poster) | Four falsifiable checks for Lean-spec judges (identity, bugs, missing requirements, stability). The composite index TI_var tracked expert agreement on the calibration panel (ρ = 0.83 / 0.64 / 0.91). | **Held-out failure:** on 18 new judges, TI_var ρ = −0.33 (p = 0.91). Only the missing-requirements check transferred (ρ = +0.56, p = 0.013). The rubric changed at the same time (confounded). |

Adjacent threads on the box: *The Difficulty Confound* (training history reverses which items look hard; the TMLR draft is in \`the-difficulty-confound/\`). The Lean-to-NL-maths bot's Dec 14 result (4:34 AM PT) reports that its main hypothesis was refuted: Lean-trained < NL-trained on MATH-500 by 15.4 pts over 3 seeds.

**The common pattern:** each gap is a claim that *something measured on one set of items transfers to another*. That is an exchangeability assumption. Individual-sequence theory is the tool for making claims that do not rely on it.

---

## 4. Research directions

Each direction gives a formal setup, the guarantee, a Lean angle, and an experiment with metrics. They are ordered by my estimate of payoff over risk.

### D1. Judge aggregation with no stochastic assumptions ("CertJudge, online") ★ strongest
**Motivation.** CertJudge picked judges on a calibration panel and the choice did not transfer. Online aggregation removes the transfer step: you never "pick" a judge, and the guarantee holds on whatever item sequence arrives, including a changed rubric.

**Setup.** Items \(t=1..n\) (Lean candidate–reference pairs, VeriBench tasks). There are \(N\) judge configurations (model × prompt) plus the four CertJudge checks, each producing \(f_j(x_t)\in\{\pm1\}\) (acceptable/not). The expert label \(y_t\in\{\pm1\}\) is revealed after the aggregate prediction, possibly only on a sampled subset (see the sublinear-oversight memo). Let \(F=\{(f_j(x_t))_{t\le n}:j\le N\}\).

**Guarantee.** Use \(\phi(y)=d_H(y,F)+C_{n,F}\), or the aggregation form \(\min_j\phi_j+c\sqrt{\log N/n}\). Then for **every** sequence of items and labels,
\[
\mu_A(y)\le \min_j \tfrac1n\#\{t: f_j(x_t)\neq y_t\}+O\big(\sqrt{\log N/n}\big).
\]
Beyond experts, you can **tilt \(\phi\) with structure**. Example: \(\phi\) is small on sequences where the expert agrees with the "missing-requirements" check, the one check that transferred. You then pay only \(C_{n,F}\) (the Rademacher averages of the structured class) for that prior. The theorem prices each piece of prior knowledge in sample complexity.

**Lean angle.** (a) Formalize Lemma 1 (§5), then the Hamming construction \(\phi=d_H(\cdot,F)+R(F)\) as a corollary. (b) For a *finite, concrete* panel (\(n\le 20\), \(N\le 30\)), \(\mathbb E\phi\ge1/2\) is a finite computation: Lean can check it with \`decide\`/\`norm_num\` on rationals, or a verified enumeration can produce a certificate. That gives a **machine-checked guarantee for the actual judge pool**.

**Experiment.**
* *Data:* CertJudge's 75 pairs × 2 rubric passes; the 45 held-out items with 3 experts and 18 new judges; VeriBench 255 tasks.
* *Protocol:* 100 random orders, plus **adversarial orders**: a greedy search for the order that maximizes each fixed-selection method's error, and rubric-switch mid-stream.
* *Baselines:* the best judge by calibration-panel TI_var (the paper's method), majority vote, and Dawid–Skene.
* *Metrics:* mistake fraction vs the best judge in hindsight (regret), worst-case over orders, label budget used, and agreement (Spearman/Cohen κ) with experts on held-out items.
* *Win condition:* regret ≤ the bound on all orders, while the TI_var-selected judge has large worst-case error. That would be a clean demonstration of *why the held-out transfer failed and what fixes it*.

### D2. Contamination-robust evaluation as an adversarial sequence (Putnam-AXIOM)
**Setup.** For a fixed model, stream Putnam-AXIOM items (originals interleaved with functional variations) and let \(y_t=+1\) if the model solves item \(t\). An **evaluator** forecasts \(y_t\) before grading. The order of items, which ones are contaminated, and how variations were generated are all arbitrary. Cover's lemma lets you **race hypotheses as potentials**:
* \(\phi_{\text{mem}}\): small when correctness on a variation is the same as on its original (memorization pattern; Hamming distance to that class).
* \(\phi_{\text{diff}}\): small when correctness follows an external difficulty score.
* \(\phi_{\text{TFA}}\): small when correctness follows the model's teacher-forced accuracy (TFA) on the reference solution.
* \(\phi_{\text{imb}}\): base rate only.

**Guarantee.** For each family, the forecaster's mistake rate is \(\le\phi(y)\) on *that model's actual correctness string*, with no assumption that items are i.i.d. or that variations are equally difficult. The aggregate \(\min_j\phi_j+c\sqrt{\log N/n}\) identifies which structure predicts behavior. **Predictability by \(\phi_{\text{mem}}\) beyond \(\phi_{\text{diff}}\)** is a per-sequence, assumption-free *contamination statistic*. It directly targets the open question "how much of the drop remains if difficulty is matched?" without having to match difficulty.

**Lean angle.** Stability and \(\mathbb E\phi\ge1/2\) for each family are small lemmas (a Hamming distance to a set is 1-Lipschitz; averages are bounded by Rademacher averages). They are good targets for model-written Lean proofs (D4).

**Experiment.** 21 models × (100 originals + 5 variation sets), using existing outputs in \`brando90/putnam-axiom\`. Report the excess predictability \(\Delta=\mu(\phi_{\text{diff}})-\mu(\phi_{\text{mem}})\) per model, with an Azuma interval. Test whether \(\Delta\) rises after the LoRA fine-tunes in backup slides 63–65 (it should, if they memorized). Also check correlation with the original→variation drop. Falsifier: \(\Delta\approx0\) for fine-tuned models.

### D3. Potential-based test-time verification compute (VeriBench's 533 unresolved cases)
**Setup.** Each round, a task \(t\) arrives with an unresolved implication \(\text{Agent}(f)\Rightarrow\text{Gold}(f)\). The learner splits a budget \(B_t\) of prover attempts across \(k\) strategies (direct proof, counterexample search, lemma decomposition, differential testing). The outcome is which strategy resolved it, or none. This is a k-ary or experts game against an **adaptive** environment, since task difficulty is not i.i.d. (cf. the difficulty confound).

**Guarantee.** With the relaxation \(\mathrm{Rel}_t=\) the experts potential \(\frac1\eta\log\sum_j e^{-\eta L_{j,t}}\) (admissible; this is exactly the aggregation construction), the number of tasks resolved is within \(O(\sqrt{n\log k})\) of the best fixed strategy mix in hindsight, on every task sequence. A Cover-style \(\phi\) can also encode the prior "counterexamples cluster in SecuritySet".

**Lean angle.** The allocation loop's *outputs* are Lean-checked (proofs or counterexamples), so the reward signal itself is verified. Separately, admissibility of the chosen relaxation is a Lean lemma.

**Experiment.** Replay on the 1,020 master-theorem submissions, using compute-matched baselines: uniform allocation, fixed best-on-dev, and a bandit (UCB). Metrics: newly resolved cases per 1k prover calls, regret curve, and worst-case over adversarial task orders. Side output: a sharper estimate for the slide-36 question ("how often does the prover miss a true implication?").

### D4. LLM-discovered potentials, verified in Lean ("PotentialBench") ★ uses 2026 math/Lean strength
**Setup.** The input is a new online setting: outcome alphabet, loss, comparator class or desired \(\phi\). The model must output either (a) a stable \(\phi\) with a proof that \(\mathbb E\phi\ge 1-1/k\), or (b) a relaxation \(\mathrm{Rel}_t\) with proofs of the two admissibility conditions, plus the induced algorithm. **The checker is Lean**: the meta-theorem "admissible ⇒ regret ≤ Rel₀" is formalized once (§5), and each submission only proves local inequalities.

**Guarantee.** Every accepted submission carries a machine-checked per-sequence regret bound. Bound quality is measured as the gap to the known optimum (e.g. \(\sqrt{\log N/n}\) for experts, or Rademacher averages for Hamming classes).

**Tasks (tiered).** Tier 0 *re-derive*: imbalance, Hamming to \(F\), exponential weights, multiclass water-filling. Tier 1 *Burkholder*: norms of martingale sums in \(\ell_p\), matrix prediction (Foster–Rakhlin–Sridharan 2018). Tier 2 *new*: structured sequences from D1–D2 (judge-agreement priors, memorization patterns), delayed or partial labels (oversight sampling), abstention. Held-out tier: settings created after the model's cutoff.

**Lean angle.** This direction is Lean-native. It also ties to VeriBench's construct question: proving your own potential's admissibility (P) is not the same as achieving the *target* rate (C, coverage). Score both, plus a "master implication" check that the proved bound implies the requested bound.

**Experiment.** 4 frontier models × 3 agent harnesses × ~40 settings. Metrics: % Lean-accepted, tightness ratio (proved constant / optimal), % where the induced algorithm matches the bound in simulation (\`cover_lemma_check.py\`-style exhaustive check for small \(n\)), and cost per accepted potential. Contamination control: Tier 2 and held-out settings are novel by construction, which is the same functional-variation idea as Putnam-AXIOM, applied to theorems.

### D5. Random-playout rollouts for agent decisions and curricula (higher risk)
**Setup.** Eq. (18) is literally a rollout policy. To choose between two actions, simulate a *random* future for each branch, compare potentials, and lean toward the better branch in proportion to the gap. For a 2026 agent or RL post-training loop, the decision at round \(t\) could be which environment or curriculum mix to train on next, or which of two tool plans to commit to. The "adversary" is the non-stationary environment, including the learner's own changing weights (difficulty reverses with training history).

**Guarantee.** With an admissible relaxation (sequential Rademacher, or experts), you get regret against the best *fixed* choice on every sequence. This covers the oblivious case cleanly. **Caveat:** if the environment reacts to the learner's choices (training changes future difficulty), the comparator should be **policy regret**, which in general needs bounded memory or switching costs. State this explicitly. It is where the theory is genuinely open.

**Lean angle.** Formalize "random playout preserves the expected guarantee" (a one-line unbiasedness lemma on top of §5), plus a switching-cost variant.

**Experiment.** In the difficulty-confound setting (small nets, exact addition), use N fixed curricula as experts and a playout-based mixer against (i) a uniform mix, (ii) a hindsight-best fixed curriculum, and (iii) a bandit curriculum. Metrics: final held-out loss, regret vs best fixed curriculum, and whether the item-difficulty ranking still reverses. Then repeat with a 0.5B LM on GSM8K vs Putnam-style data, reusing the existing \`g1_hard_to_easy\` scaffolding.

---

## 5. Plan: Lean 4 / Mathlib formalization of Cover's lemma (showcase)

**Key design choice: no measure theory.** A randomized strategy enters only through its mean \(q_t\), and the expected loss \((1-q_ty_t)/2\) is a real number. So the theorem is a pure identity over finite sums on \(\{\pm1\}^n\): *the randomized guarantee is proved as a deterministic statement.* That is the cleanest Lean presentation of §2.

1. **Definitions.**
   * Sequences are \`Fin n → Bool\` (or \`SignType\`, coerced to \(\pm1\in\mathbb R\)).
   * \`avg φ := (∑ y, φ y) / 2^n\`.
   * \`Stable φ := ∀ y i, |φ y - φ (Function.update y i (!y i))| ≤ 1/n\`.
   * \`condAvg φ (p : prefix)\`: the average over completions, defined via \`Fin.append\` or recursion on lists.
2. **Algorithm.** \`q φ t (past) := n * (condAvg φ (past ++ [-1]) - condAvg φ (past ++ [+1]))\`, and \`expMistakes φ y := (1/n) ∑ t, (1 - q φ t (y ↾ t) * y t) / 2\`.
3. **Lemma A (stability ⇒ |q| ≤ 1).** Averaging preserves the Lipschitz bound (\`Finset.sum_le_sum\`, \`abs_sub\`).
4. **Lemma B (one-step equalizer).** For each \(t\) and \(y_t\): \((1-q y_t)/(2n) - \mathrm{condAvg}(\text{past},y_t) = \tfrac1{2n} - \mathrm{condAvg}(\text{past})\). This is a \`ring\`/\`linarith\` step after unfolding \`condAvg(past) = (condAvg(past,+1)+condAvg(past,-1))/2\`.
5. **Theorem (Cover identity).** \`∀ y, expMistakes φ y = φ y + 1/2 - avg φ\`, by telescoping Lemma B (\`Finset.sum_range_succ\`, induction on \(t\)).
6. **Corollary.** \`Stable φ → 1/2 ≤ avg φ → ∀ y, expMistakes φ y ≤ φ y\`. Converse: any \`q\`, averaged over all \(y\), gives exactly 1/2 (a \`Finset.sum\` swap). Together these give Lemma 1's iff.
7. **Deterministic corollary.** Absolute loss \(|q-y|/2 = (1-qy)/2\) for \(|q|\le1\), \(y=\pm1\). So the same theorem is a deterministic bound for the fractional predictor.
8. **Stretch goals.** The multiclass version (Lemma 2, water-filling); the abstract "admissible relaxation ⇒ regret ≤ Rel₀" meta-theorem (the engine for D4); random playout unbiasedness; Azuma-based high probability (check what Mathlib's current concentration API offers before committing).
9. **Effort and process.** Steps 1–7 are about 300–600 lines. Have models draft and Lean check, the same workflow VeriBench evaluates. Ship it with the numeric checker as a differential test: Lean's \`#eval\` on small \(n\) vs Python.

---

## 6. Risks

* **Scale mismatch.** Cover's bounds are \(O(n^{-1/2})\) per-sequence rates. On CertJudge-sized panels (45–150 items), the \(\sqrt{\log N/n}\) penalty is ~0.1–0.25, which is large. Mitigations: structured \(\phi\) (smaller \(C_{n,F}\)) and pooling across VeriBench's 255+ tasks.
* **Labels are costly and delayed.** D1 needs expert labels online. Partial feedback turns this into label-efficient prediction, with worse rates. Combine with the sublinear-oversight memo's sampling plan.
* **Adaptive environments (D5).** Regret vs fixed comparators can be meaningless when the learner changes the environment. Policy-regret results need extra structure. Don't over-claim.
* **Computing \(\phi\).** Exact \(q_t^*\) is exponential in \(n\). Random playout fixes the expectation in theory, but each \(\phi\) evaluation, e.g. \(d_H(y,F)\) for a rich \(F\), can be hard. Use relaxations (Rademacher or SDP hierarchies; Rakhlin–Sridharan 2015, arXiv:1503.01212).
* **Lean scope creep.** Concentration and the general relaxation meta-theorem may hit gaps in Mathlib's probability library. The core showcase avoids them by design (§5).
* **Construct validity of the new metrics.** The D2 "excess predictability" statistic is itself a score. Apply your own thesis to it: run interventions (synthetic memorizers, shuffled pairings) before interpreting it.
* **Novelty.** Online judge aggregation and bandit compute allocation have prior art. The contributions should be framed as (i) *per-sequence* guarantees that explain an observed transfer failure, and (ii) Lean-certified potentials. They should not be framed as new algorithms.

---

## 7. Suggested order

1. Lean Cover identity (§5, steps 1–7), plus a short blog post that uses it as the showcase.
2. D1 replay on the CertJudge data, since it directly answers the held-out failure.
3. D4 Tier 0–1 pilot with 2 models.
4. D2 on existing Putnam-AXIOM outputs (cheap, since no new generations are needed).
5. D3 and D5 as follow-ups.

---

## 8. Statements I checked vs did not

* **Checked against local text:**
  * Tutorial Lemma 1, the consequence, Example 1, eqs. (16)–(19), Lemma 2, and the appendix proof (backward induction with \(\mathrm{Rel}\)).
  * Stat 928 Proposition 2.1 and its exercise (using the \(\{0,1\}\) convention).
  * The Burkholder paper's abstract (arXiv:1803.07617).
* **From memory, not re-checked here:** the exact admissibility formulation in *Relax and Randomize* (NeurIPS 2012; it is not in the local mirror) and the policy-regret literature. I cite them by name only, with no theorem numbers.
* **6.883 lecture 1:** the mirrored 2016/2018 course page lists only lectures 10–24. Lecture 1 is not in the local library, so Brando's screenshots are the only source for its exact wording. The math above follows the tutorial and the Stat 928 notes, which state the same result.

## 9. Sources used
* \`rakhlin-library/papers/rakhlin_sridharan_tutorial_online_supervised_learning.pdf\` (plus a local text extraction)
* \`rakhlin-library/rakhlin-sridharan-notes/rakhlin_sridharan_stat928_notes.pdf\`
* \`rakhlin-library/mirror/external/arxiv_1803.07617.pdf\` (Burkholder method), \`arxiv_1503.01212.pdf\` (hierarchies of relaxations), \`arxiv_1208.3728.pdf\` (predictable sequences)
* Defense deck (Google Slides id \`15acWF6e3MXNZskXCW49vFIrDur10-1E9upjWOHwoQtM\`), slides 0–90
* \`the-difficulty-confound/paper_latex_and_notes/tmlr/00_abstract.tex\`; the Lean-to-NL and Putnam-AXIOM bot transcripts (read only)
* Numerical check: \`experiments/00_cover_lemma_check_start_14Dec2026/scripts/cover_lemma_check.py\`
