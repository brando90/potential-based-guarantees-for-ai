# Mixture of Judges, through Rakhlin-style online learning (2026 framing)

Prepared 2026-12-14 (PT) for Brando Miranda. Nothing in this file was sent to anyone.
Files: this note; `sources/` (primary-source PDFs/text I read); `lean/` (Lean 4 checks); `checks/sanity.py` (numeric sanity check). All in the local working folder.

**Evidence tags used throughout.**
- **[V]** = I read the statement in the primary source text (locator given). I only cite as theorems what carries [V].
- **[D]** = derived by me from [V] results; proof sketch included. **[D·L]** = also machine-checked in Lean 4 / Mathlib (v4.36, standard axioms only, no `sorry`).
- **[U]** = lead from memory that I did **not** verify; do not cite without checking.
- **[P]** = fact about Brando's projects taken from the teammate bot transcripts or GitHub READMEs/results files I read (locator given).

---

## 0. The ten-line version

1. **A judge pool is a prediction-with-expert-advice problem under a proper score.** With Brier/RPS (square loss on a probability vector or on its cumulative vector), the pooled forecaster pays only a *constant* $\ln N$ (Brier, optimal, Vovk–Zhdanov [V]) or $2\ln N$ (normalized RPS, my derivation [D·L]) over the best judge, on *every* sequence. No i.i.d. assumption.
2. **That constant explains the MoG nulls.** At $N=29$, $T=75$ (Exp 06) the worst-case guarantee is $2\ln N/T\approx0.09$, as large as the RPS itself (~0.13), and the effects tested were $\sim10^{-3}$. Detecting a $0.005$ RPS edge needs about $1{,}000$–$1{,}350$ labelled items [D]. The experiments were underpowered *by theory*, not just by luck.
3. **Mixing gain has an exact formula.** For a linear pool under square loss, $\text{loss(pool)}=\text{avg judge loss}-\text{diversity}$ [D·L]. A mixture beats the best judge only if diversity exceeds the quality spread. This predicts "plain averaging of all judges is worse than the best single judge" (Exp 06) and gives an ex-ante diagnostic.
4. **Correlation has no regret theory.** Pearson/Spearman are not sums of per-item losses and are invariant to recalibration, so no online guarantee can be stated for them. Proper scores are additive, so every result above applies. Putting judge×recalibration-map in the expert set costs only a $\log$ factor [D].
5. **Label-efficient prediction is the right model for "ground truth is costly"** (Cesa-Bianchi–Lugosi–Stoltz [V]): regret $\le n\sqrt{2\ln N/m}$ with $m$ queried labels, matched by a lower bound. At $N=29$, $m=100$ the per-item bound is $0.26$, so *which* items to label matters more than the aggregator.
6. **Routing = contextual bandit.** SquareCB (Foster–Rakhlin [V]) gives $\sqrt{AT\log|\mathcal F|}$ regret but is vacuous at $T=250$ ($\approx0.37$/item). Because the strategy-score matrix is cached (full information), routing should be learned offline, and the bandit machinery matters only for *deployment cost*. The Exp 07/08 router failures are what "estimation error > routing headroom" looks like.
7. **Cover's potential lemma gives individual-sequence guarantees with no stochastic model** (Rakhlin 6.883 Lecture 1 [V]; Lean-checked here [D·L]): to certify that an algorithm with mistake profile $\phi$ exists on *every* sequence, check one probabilistic inequality $\mathbb E\phi\ge 1/2$ plus a bounded-difference condition. Randomization is *necessary* (Cover's impossibility): a deterministic judge can be driven to 100% error by an adaptive policy, which is reward hacking in one line.
8. **Lean + strong models change what is practical:** models propose potentials/bounds, Lean checks the algebra (done for three lemmas here), and Lean verdicts are zero-noise "experts" on the formalizable subset, so label-free rounds exist (§5).
9. **Strongest paper-shaped ideas:** (a) a regret/power analysis that explains and predicts MoG-style nulls; (b) "judge×recalibrator" experts + label-efficient selection as the principled replacement for correlation-based judge selection; (c) certificate-carrying judges via Cover-style potentials checked in Lean.
10. **Biggest caveats:** worst-case bounds are loose at your sample sizes (they give scaling, not numbers); the novelty of "proper scores for judges" is narrow (Li et al. already prove consistency of proper rewards [P]); several tests were on previously-seen splits.

---

## 1. Provenance and library status

- The requested library `rakhlin-library/INDEX.md` **did not exist** (directory empty at 09:10 PT). I fetched what I needed into `sources/`:
  - Foster–Rakhlin, *Foundations of Reinforcement Learning and Interactive Decision Making*, arXiv:2312.16730 (the copy served is **v3, dated 4 Dec 2026**; numbering below is for that version and may differ from v1/v2). File `2312.16730.txt`.
  - Rakhlin–Sridharan, *STAT928: Statistical Learning Theory and Sequential Prediction*, lecture notes, Aug 10 2012 (`ln.txt`; from home.ttic.edu/~karthik/lecnotes.pdf).
  - Rakhlin, 6.883 *Online Methods in Machine Learning*, Lecture 1 (`l01.txt`; https://www.mit.edu/~rakhlin/6.883/lectures/lecture01.pdf).
  - Rakhlin–Sridharan–Tewari, *Online Learning via Sequential Complexities* (arXiv:1006.1138); Foster–Rakhlin, *Beyond UCB* (arXiv:2002.04926); Foster–Rakhlin–Sekhari–Sridharan, *On the Complexity of Adversarial Decision Making* (arXiv:2206.13063); Foster et al., *Statistical Complexity of Interactive Decision Making* (arXiv:2112.13487); Agarwal et al., *Taming the Monster* (arXiv:1402.0555).
  - Cesa-Bianchi–Lugosi–Stoltz, *Minimizing regret with label efficient prediction* (conference version LNAI 3120, pp. 77–92, and the IEEE Trans. Inf. Theory journal version); Vovk–Zhdanov, *Prediction with expert advice for the Brier game* (arXiv:0710.0485); Gneiting–Raftery 2007 (JASA); Foster–Vohra 1998 (Biometrika); Bartók–Foster–Pál–Rakhlin–Szepesvári 2014 (abstract only).
- **Which course did you take?** Rakhlin's course page lists, for 2018: *9.520/6.860 Statistical Learning Theory and Applications* (MIT, Fall 2018) and *STAT 405/705 Statistical Computing with R* (Penn, Winter 2018). *6.883 Online Methods in ML* was Spring 2016 (MIT) and *STAT 991 Online Methods* was Spring 2017 (Penn). Lecture-1 material (mind-reading machine, Cover's lemma) is from 6.883/STAT 991-era notes. If you remember "online learning" in 2018, confirm which course it was; the notes I used are the closest public match. His Fall 2026 course is *9.522 Statistical Reinforcement Learning and Decision Making*, which is the Foster–Rakhlin monograph.
- Rakhlin's page also lists other notes (https://www.mit.edu/~rakhlin/notes.html); I did not mine them.

---

## 2. Why this is a 2026 problem and not a toy one

Map the online-learning objects to the systems you actually run:

| Online learning | 2026 object in your projects |
|---|---|
| expert $i$ | an LLM judge $\times$ prompt/protocol (e.g. one of 13 MoG grading strategies; 29 FSC judge setups), a frontier agent with a harness, a Lean/lake verifier, a reward model used in RL post-training |
| round $t$ / item $x_t$ | a graded solution, a formal spec, or a *trajectory step/episode* of a long-horizon tool-using agent |
| loss | a strictly proper score of the judge's forecast of the human rating distribution (RPS on 0–5 rubrics; Brier/CE for binary) |
| feedback | a human rating (costly, partial) or a Lean verdict (cheap, exact, only on the formalizable subset) |
| adversary | distribution shift in benchmarks, **and an RL policy that optimizes against the judge** (adaptive) |
| action cost | LLM calls/tokens/\$ (13 strategies $\times$ 5 runs = 65 calls vs 5), human minutes |

Three 2026 facts make the online view natural rather than decorative: judges are *updated* by vendors (non-stationary experts), policies trained with RL against judge/verifier rewards are *adaptive* adversaries, and both labels and judge calls are *budgeted*. Individual-sequence guarantees are exactly the ones that survive these.

---

## 3. Current state of the projects (what the theory has to explain)

All items [P]; I read the teammate bots' last ~80 messages (plus full MoG history) and the repo READMEs/results files through the GitHub connector on 2026-12-14.

| Project (bot) | Repo | State as of 12-14-2026 | Source |
|---|---|---|---|
| **Mixture of Judges / Graders (MoG)** (14527a56…) | `eric-h-chen/mixture-of-graders` (private upstream), `brando90/mixture-of-graders` (fork, stale Feb 21) | ICML 2026 AI4Math workshop paper; ICLR 2027 submission (decisions Dec 16). **Exp 06** (VeriBench FSC R_v1, 75 items × 29 judge setups): learned pool vs best single judge on held-out tasks, RPS 0.1334 vs 0.1348, $\Delta=-0.0014$ [−0.0093,+0.0063], inconclusive; plain average of all judges *significantly worse* than best single. **Exp 07** (Putnam, 13 strategies, 250 sealed problems): main hypothesis **refuted** under matched calls and calibration (−0.0023 [−0.0049,+0.0003] at 5 calls; −0.0015 under matched calibration; raw 65-call gain −0.0138 reproduces; calibrated single strategy beats raw 65-call mixture by 0.0097). **Exp 08**: retrained ModernBERT router does *not* rescue (+0.0091 [+0.0056,+0.0125], i.e. hurts; picks the best strategy 10–21% of the time). Note to Eric/coauthors drafted, **unsent**. | MoG transcript msgs 247, 303, 392, 409 (positions); `experiments/06…/results.md`, `experiments/07…/results.md` in `brando90/mixture-of-graders` |
| **Corr is the wrong metric for LLM judges** (5a61f034…) | `brando90/corr-vs-ce-llm-judges-need-proper-scores-evals` | Draft evals paper, 14 pp, sole author, v2 on main (`e74ea49`), two Cursor/Gemini review rounds. Claim: for human rating *distributions*, correlation/majority-label agreement cannot certify a judge; strictly proper scores (Brier/CE categorical, RPS ordinal, CRPS continuous) can. Lean-checked identification (same-mean forecasts tie on Pearson/Spearman/Kendall/MSE; every strictly proper score separates them). Largest remaining gap: external validity (no set grades LLM-written outputs); a preregistered run on ≥3 such sets likely needs paid judges. | transcript msgs 2038–2040; repo README |
| **Trustworthy AI Judges for VB** (3359155b…) | `brando90/trustworthy-theorem-judges` | **Exp 54** (cue-free crossed spec soundness): Opus, Astra, Sol each flag 64/64 bad and 0/64 correct specs: a **ceiling** result (RPS ≈ −0.25 vs constant), cannot rank models, silent on quantified/complete specs. Paper 26 pp, author still "Anonymous". | transcript msgs 762, 777 |
| **Cert Judge** (c824872d…) | `brando90/cert-judge` | Mixed result. Exp 97: 3-judge plain average beats constant by −0.020 RPS [−0.047,+0.008] (CI includes 0); newer task files −0.037 [−0.068,−0.012], older files +0.002; 5 placeholder-gold tasks carried 89% of the old pooled gain. Only ~6–8 tasks can hold an over-strong spec vs a preregistered bar of 15, so "judge correct on specs" can only be *inconclusive*. Exp 98 (re-run stability + new Gemini judge) pending. | transcript msgs 644, 649, 651 |
| **corr is not trust – properties** (8ef96365…) | `brando90/correlation-is-not-trust` | Descriptive H1 **confirmed**: every judge beating the constant baseline still breaks Lean-checkable properties (e.g. gpt-6-astra ΔRPS −0.041 yet fails V_weak 63%). Inferential H1 (selecting by correlation causes worse decisions) **inconclusive** once pick uncertainty is resampled (Exp 18). Surviving claim: human metrics can't separate judges that Lean decisions separate (ΔRPS 0.008 [−0.009,0.054] vs Lean-loss difference 0.286 [0.167,0.408]). Exp 19 (forced choice gold-vs-defective, 245 Lean pairs + 611 non-Lean pairs, six open judges) queued. | transcript msgs 292, 306, 313; repo README |
| **Anchoring biases of judges** (7f7441f2…) | `brando90/judge-reference-anchoring` (fork of `aryanguls/…`) | AAAI-27 paper (camera-ready Dec 14 if accepted). Open judges anchor on the reference (Exp 06: gpt-oss-20b +0.80, Qwen3-14B +0.53 credit lost under a different valid reference); Opus 5.5 on "is this correct?" loses only +0.007 [−0.005,+0.021] but +0.090 on "does this match the reference?". Sanmi's Kedlaya solution-swap check pending (stalled on Gemini auth). | transcript msgs 588, 593; MoG msgs 170 |

**Four empirical regularities the theory should reproduce** (these are the targets, not assumptions):
R1. At matched calls and calibration, no learned mixture/router beats the best single strategy by a practically relevant margin (Exps 06–08).
R2. Gains attributed to "mixing" were mostly *number of calls* and *calibration* (Exp 07).
R3. Correlation / human-agreement metrics fail to separate judges that exact (Lean) decisions separate (Corr, corr-is-not-trust).
R4. Ceiling effects (Exp 54) and tiny pools of informative items (Cert Judge) make rankings non-identifiable.

---

## 4. Formal setups and the theorems that apply

### 4.0 Notation

Ratings $r\in\{0,\dots,K-1\}$ ($K=6$ for the 0–5 rubrics). Judge $i\in[N]$ emits a forecast $q_{t,i}\in\Delta_K$ on item $x_t$. Cumulative map $F:\Delta_K\to[0,1]^{K-1}$, $F(q)_k=\sum_{j\le k}q_j$. Normalized ranked probability score (the repo describes "normalized RPS, range 0 to 1" [P]; confirm the MoG repos use the same normalization):
$$\ell(q,r)=\frac1{K-1}\bigl\|F(q)-\mathbf 1_{r}\bigr\|_2^2,\qquad (\mathbf 1_r)_k=\mathbf 1\{r\le k\}\in[0,1].$$
Binary/categorical case: Brier. A linear pool $p_t(w)=\sum_i w_i q_{t,i}$; $F$ is linear so $F(p_t(w))=\sum_i w_iF(q_{t,i})$. Cumulative losses $L_T(i)=\sum_t\ell(q_{t,i},r_t)$.

Regrets (adaptive $w_t$ chosen before $r_t$ is revealed):
$$\mathrm{Reg}^{J}_T=\sum_t \ell(p_t(w_t),r_t)-\min_i L_T(i),\qquad \mathrm{Reg}^{\Delta}_T=\sum_t \ell(p_t(w_t),r_t)-\min_{w\in\Delta_N}\sum_t\ell(p_t(w),r_t),$$
and the **mixing gain** $G_T=\min_i L_T(i)-\min_{w}L_T(w)=\mathrm{Reg}^J_T-\mathrm{Reg}^\Delta_T\ge0$. MoG's hypothesis is "$G_T/T$ is large and learnable".

### 4.1 Judges as experts (full information)

**T1 [V] Exponential weights, bounded losses.** STAT928 notes, Lemma 14.1 (§14.2): for loss in $[0,1]$ and $\eta=\sqrt{8\ln N/T}$, randomized EWA satisfies $\mathbb E\bigl\{\frac1T\sum\ell(\hat y_t,y_t)-\inf_f\frac1T\sum\ell(f(x_t),y_t)\bigr\}\le\sqrt{\ln N/(2T)}$ "no matter how the sequence $(x_1,y_1),\dots$ is chosen". Foster–Rakhlin Prop. 2.4(1) restates $\frac1T\mathrm{Reg}\lesssim\sqrt{\log|\mathcal F|/T}$.

**T2 [V] Fast rates for square and log loss.** Foster–Rakhlin Prop. 2.4(2): for square loss (bounded $\mathcal Y$) and conditional density estimation with log loss, averaged exponential weights give $\frac1T\mathrm{Reg}\lesssim\log|\mathcal F|/T$; the remark after it says the bound "holds for every sequence: deterministically for the averaged variant". Lemma 2.5 (Bayes mixture, log loss): $\mathrm{Reg}\le\log|\mathcal F|$ for any sequence.

**T3 [V] Brier is mixable; constant regret is optimal.** Vovk–Zhdanov (arXiv:0710.0485), Theorem 1: with $\lambda(\omega,\gamma)=\sum_{o}(\gamma\{o\}-\delta_\omega\{o\})^2$ the strong aggregating algorithm satisfies $L_N\le\min_kL^k_N+\ln K$ for all $N$ ($K$ experts), and no algorithm guarantees additive constant $A<\ln K$.

**T4 [D·L] Normalized RPS: $2\ln N$.** *Claim:* exponential weights with $\eta=\tfrac12$ on normalized RPS ($w_{t,i}\propto\exp(-\tfrac12L_{t-1}(i))$, pool $p_t=\sum_iw_{t,i}q_{t,i}$) has $\mathrm{Reg}^J_T\le2\ln N$ for every sequence.
*Proof.* Let $g(c)=\exp\bigl(-\tfrac{\eta}{K-1}\|c-y\|^2\bigr)$ and $a=c-y$. Its Hessian is $g\cdot\bigl(-\tfrac{2\eta}{K-1}I+\tfrac{4\eta^2}{(K-1)^2}aa^\top\bigr)$; since $\|a\|^2\le K-1$ this is $\preceq g\cdot\tfrac{2\eta}{K-1}(2\eta-1)I\preceq0$ exactly when $\eta\le\tfrac12$ (numerically checked on 20,000 random points, 0 violations, `checks/sanity.py`). Jensen then gives $e^{-\eta\ell(p_t,r_t)}\ge\sum_iw_{t,i}e^{-\eta\ell(q_{t,i},r_t)}$, which telescopes to $\sum_t\ell(p_t,r_t)\le L_T(i)+\ln N/\eta$. The telescoping step is **machine-checked** as `OLR.aggregating_regret` (`lean/Judges.lean`): from the one-step mixability inequality it proves $\sum_{t<T}\mathrm{lp}_t\le L_T(i)+\ln N/\eta$ for all $i$. *Not* formalized: the exp-concavity inequality itself (analytic, uses Hessian/Jensen). Simulation: against a greedy label adversary over 300 random configs, observed regret / $(2\ln N)$ was at most $0.156$ (bound respected, loose). Normalized binary Brier is the $K=2$ case; $\eta=1/2$ matches the exp-concavity of $(p-y)^2$ on $[0,1]$ [standard; not re-derived here].

**T5 [D·L] Ambiguity (diversity) decomposition ⇒ when mixing helps.** For any weights $w\in\Delta_N$ and any labels,
$$\ell(p(w),r)=\sum_iw_i\,\ell(q_i,r)\;-\;\frac1{K-1}\sum_iw_i\bigl\|F(q_i)-\textstyle\sum_jw_jF(q_j)\bigr\|^2.$$
Coordinatewise this is `OLR.ambiguity` (Lean, `lean/Judges.lean`; also numerically checked). Hence
$$\text{mixing gain at }w=\underbrace{\min_i L(i)}_{}-\Bigl[\sum_iw_iL(i)-D_T(w)\Bigr]\quad\text{with }D_T(w)=\tfrac1{K-1}\sum_t\sum_iw_i\|F(q_{t,i})-\bar F_t\|^2 .$$
So **a pool beats the best judge iff total diversity exceeds the weighted quality spread $\sum_iw_iL(i)-\min_iL(i)$**. The uniform average over 29 judges has a large spread (it includes weak judges), which is why "a plain average of all judges was significantly worse than the best single judge" in Exp 06 [P] is *predicted*, not surprising. It also means diversity measured on the *same* labels you evaluate with is an ex-ante, label-light diagnostic: diversity needs no labels, spread needs a few.

**T6 [V+D] Online-to-batch ⇒ a sample-complexity statement.** Foster–Rakhlin Prop. 2.2 [V]: for i.i.d. data and a loss convex in its first argument, the averaged iterate $\bar f=\frac1T\sum_t\hat f_t$ has $\mathbb E\,\mathcal E(\bar f)\le\frac1T\mathbb E[\mathrm{Reg}]$ (same statement: STAT928 Lemma 22.1 [V]). Applied to judge pooling (pool is linear in $w$, RPS convex): $\mathbb E\,\ell(p(\bar w),r)-\min_i\mathbb E\,\ell(q_i,r)\le 2\ln N/T$ for i.i.d. items. **Consequence [D]:** to certify that a learned pool is within $\varepsilon$ of the best judge you need $T\ge2\ln N/\varepsilon$:

| setting | $N$ | $T$ available | worst-case gap $2\ln N/T$ | $T$ needed for $\varepsilon=0.005$ | for $\varepsilon=0.0015$ |
|---|---|---|---|---|---|
| Exp 06, FSC R_v1 | 29 | 75 (30 test items, 10 tasks) | 0.090 | ≈1,350 | ≈4,490 |
| Exp 07, Putnam | 13 | 250 sealed | 0.021 | ≈1,030 | ≈3,420 |

These are worst-case, and your data are clustered by task/problem so the effective $T$ is smaller. They say the *finite-sample cost of learning the weights* is of the same order as or larger than the effects measured in Exps 06–08. **Caveat:** T6 bounds the gap to the best *judge*, not to the best *mixture*; competing with the best fixed convex combination under exp-concave loss needs different algorithms (online Newton-type, [U]: Hazan–Agarwal–Kale 2007, not verified).

### 4.2 Costly ground truth: label-efficient prediction and partial monitoring

Protocol: after each item the learner may *query* the human label; at most $m$ queries over $n$ rounds.

**T7 [V] Label-efficient forecaster.** Cesa-Bianchi–Lugosi–Stoltz, Thm 1 (conference version, LNAI 3120): the label-efficient exponentially weighted forecaster with $\epsilon=m/n$, $\eta=\sqrt{2m\ln N}/n$ reveals $m$ labels in expectation and $\mathbb E L_n-\min_iL_{i,n}\le n\sqrt{2\ln N/m}$ (losses in $[0,1]$). **Thm 3 [V]:** there is a loss such that any randomized forecaster asking for at most $m$ labels has $\sup\mathbb E[\cdots]\ge c\,n\sqrt{\ln(N-1)/m}$ for $n\ge m\ge c'\ln(N-1)$ (explicit constants in the paper; universal $c>0$). (Note: this is the generic bounded-loss slow rate; I did **not** verify whether exp-concave losses admit faster label-efficient rates [U].) Numbers, per item: $N=29$, $m=100$: $\sqrt{2\ln N/m}=0.26$; $N=13$, $m=250$: $0.14$; $N=29$, $m=1000$: $0.08$. So with ~100 human ratings the *worst case* cannot certify a judge ranking; active choice of items matters (E4).

**T8 [V+D] Query cost and the $T^{2/3}$ regime.** Bartók–Foster–Pál–Rakhlin–Szepesvári (MOR 2014) [V, abstract]: for finite partial-monitoring games the minimax regret is $0$, $\Theta(T^{1/2})$, $\Theta(T^{2/3})$, or $\Theta(T)$. If each query costs $c$, minimizing $n\sqrt{2\ln N/m}+cm$ over $m$ gives $m^\star=\bigl(n\sqrt{2\ln N}/(2c)\bigr)^{2/3}$ and total cost $\propto n^{2/3}c^{1/3}(\ln N)^{1/3}$ [D, calculus]; this is the $T^{2/3}$ signature. I did **not** verify the classification of the cost-sensitive label-efficient game in the Bartók et al. taxonomy [U].

**Lean as a free label.** A Lean/lake verdict is an exact label on the formalizable subset (coverage $\kappa$). In the protocol this is a round with $m$-budget-free feedback. Judge selection then splits into free rounds (full-information, $O(\sqrt{\ln N/T_{\rm free}})$) and paid rounds (T7). This is the "sleeping/specialist expert" setting; the relevant classical result is Freund–Schapire–Singer–Warmuth 1997 [U, not verified].

### 4.3 Contextual bandits for routing items to judges/strategies

Setting: context $x_t$ (problem text/embedding), action $a_t\in[A]$ (which strategy/judge/agent to run), observed reward only for $a_t$ (the cost of running all $A$ is exactly what routing wants to avoid). Realizability: $\mathbb E[\text{score}\mid x,a]=f^\star(x,a)\in\mathcal F$.

**T9 [V] Exp3 (adversarial MAB).** FR Prop. 3.3: $\mathbb E[\mathrm{Reg}]\lesssim\sqrt{AT\log A}$.
**T10 [V] SquareCB.** FR Thm 4.2: for any $\gamma>0$ and any context sequence, $\mathrm{Reg}\le TA/\gamma+\gamma\cdot\mathrm{Est}_{\rm Sq}$ for every realization; with an online regression oracle, $\gamma=\sqrt{TA/\mathrm{Est}_{\rm Sq}}$ gives $\mathrm{Reg}\lesssim\sqrt{AT\,\mathrm{Est}_{\rm Sq}(\mathcal F,T,\delta)}$ w.p. $1-\delta$; finite $\mathcal F$ with averaged exponential weights: $\mathrm{Reg}\lesssim\sqrt{AT\log(|\mathcal F|/\delta)}$. Foster–Rakhlin 2020 (arXiv:2002.04926), Thm 1: $\mathrm{Reg}_{\rm CB}(T)\le4\sqrt{KT\,\mathrm{Reg}_{\rm Sq}(T)}+8\sqrt{KT\log(2\delta^{-1})}$. EXP4-type optimal rate $O(\sqrt{KT\log(|\Pi|/\delta)})$ is quoted in Agarwal et al. (arXiv:1402.0555) intro [V as a quotation there; original Auer et al. 2002 not fetched].
**T11 [V] E2D / DEC.** FR eq. (5.15): $\mathrm{dec}_\gamma(\mathcal F,\hat f)=\min_{p\in\Delta(\Pi)}\max_{f\in\mathcal F}\mathbb E_{\pi\sim p}\bigl[f(\pi_f)-f(\pi)-\gamma(f(\pi)-\hat f(\pi))^2\bigr]$; Thm 5.1: $\mathrm{Reg}\le\mathrm{dec}_\gamma(\mathcal F)\cdot T+\gamma\cdot\mathrm{Est}_{\rm Sq}$; Prop. 5.2: for the unstructured $A$-armed bandit, inverse gap weighting is the exact minimizer and $\mathrm{dec}_\gamma=\frac{A-1}{4\gamma}$; Thm 8.1: a constrained-DEC *lower bound* $\sup\mathbb E[\mathrm{Reg}(T)]/T\ge\tfrac18\mathrm{dec}^{\rm c}_{\varepsilon}(\mathcal M)-6\varepsilon-1/\sqrt T$ for $\varepsilon=1/(24\sqrt T)$, so exploration prescribed by the DEC is optimal and what is lost is lost to estimation.

**Reading for MoG routing [D].** (i) *Routing headroom:* $G^{\rm route}=\mathbb E_x\max_af^\star(x,a)-\max_a\mathbb E_xf^\star(x,a)\ge0$ (value of context). Any router can gain at most $G^{\rm route}$ over the best fixed strategy. (ii) The Exp 07/08 routers lose because $\mathrm{Est}_{\rm Sq}$ (regressing scores from text features on ≤250–400 problems) exceeds $G^{\rm route}$; the DEC bound is *minimax*, so it cannot be beaten without structure. (iii) Numerically the worst-case scale is vacuous at your $T$: $\sqrt{A\ln A/T}=\sqrt{13\cdot2.565/250}=0.37$ per item (up to constants). (iv) **The cached matrix is full information**: all 13 strategy scores exist per problem, so *training* the router is an expert/online-regression problem with $\sqrt{\ln N/T}$ rates (T1), not a bandit; bandit theory governs only *deployment* when you want to pay for 1 call instead of 65. (v) 2026 agentic version: actions are also *tool calls / verifier invocations per step* in a long-horizon rollout; costs enter the reward as $-\text{score}-\lambda\cdot\text{calls}$, and the same $f^\star(x,a)$ regression oracle applies. The monograph's RL sections (6–9) cover tabular/function-approximation RL; I do **not** claim a ready theorem for judge routing inside multi-step agent episodes beyond treating each step's routing as a contextual bandit with adversarial/ adaptive contexts (SquareCB allows adversarial contexts [V: FR §4]).

### 4.4 Adversarial robustness of aggregation

**What is guaranteed [V]:** T1/T2 hold "for every sequence", including adaptively chosen ones (STAT928 intro: sequence "allowed to be picked ... during the process", adaptive adversary protocol [V]); the *averaged* (pooled) variant is deterministic, the *randomized* variant is in expectation over the algorithm's randomness (FR Prop. 2.4 remark [V]). Experts' advice is arbitrary in the Vovk–Zhdanov protocol (experts announce anything) [V]. So corrupted/colluding judges cannot push the pool's loss above (best *honest* judge's loss) $+\ln N$-type constants.

**What is not:** the guarantee is *relative*. If all judges share a bias, regret says nothing. Anchoring is exactly this: a context-dependent shift common to a model family. The online fix is a *better expert class*: include invariance-enforced experts (e.g. judge-with-reference-masked, judge-with-reference-swapped-and-averaged) and **evaluate regret on the off-reference slice** (Sanmi's Check 1), otherwise exponential weights will correctly up-weight anchored judges whenever references are right most of the time.

**Cover's impossibility / why randomization is needed [V].** Lecture 1: a deterministic predictor can be forced to err on every round by an adversary who sees its prediction ("the time, thus incurring an average loss of 1"), while a randomized one has expected error $1/2$ on *every* sequence, and averaged over all $2^n$ sequences every algorithm errs exactly $1/2$ (so no algorithm beats chance on all sequences). 2026 reading: an RL policy optimizing against a *deterministic, fixed* judge/verifier is the adaptive adversary; a randomized pool (sample a judge from $w_t$, or pool forecasts) retains per-round guarantees. This does not address *non-adversarial* reward hacking via spec gaps (that is what Cert Judge is for).

**T12 [V] Adversarial DEC.** Foster–Rakhlin–Sekhari–Sridharan (arXiv:2206.13063), abstract: the Decision-Estimation Coefficient is necessary and sufficient for low regret in *adversarial* decision making, but must be applied to the **convex hull** of the model class; "the price of accommodating adversarial rewards or dynamics is governed by the behavior of the model class under convexification." Use: if judge-reward models are adversarial, routing among them costs $\mathrm{dec}(\mathrm{co}(\mathcal F))$ rather than $\mathrm{dec}(\mathcal F)$.

**T13 [V] Individual-sequence value ≤ sequential Rademacher.** RST 2014 (arXiv:1006.1138), Thm 7: $V_T(\mathcal F)\le\sup_P\mathbb E\sup_{g}\frac1T\sum_t(\mathbb E[g(Z_t)\mid Z_{<t}]-g(Z_t))\le2R_T(\ell(\mathcal F))$; Thm 8 (supervised, $L$-Lipschitz convex loss): $V_T(\mathcal F)\le2LR_T(\mathcal F)$. Use: capacity of *infinite* judge classes (e.g. learned routers/stackers) controls individual-sequence regret through sequential Rademacher complexity.

### 4.5 Calibration and proper scoring as the principled alternative to correlation

**T14 [V] Savage–Gneiting–Raftery.** Theorem 1 of Gneiting–Raftery (JASA 2007): a regular scoring rule is proper iff $S(P,\omega)=G(P)-\int G^*(P,\omega)\,dP(\omega)+G^*(P,\omega)$ with $G$ convex and $G^*$ a subtangent; "the statement holds with proper replaced by strictly proper, and convex replaced by strictly convex". (Brier and RPS are the quadratic/cumulative-quadratic cases.)
**T15 [V] Calibration is attainable on any sequence by randomization.** Foster–Vohra (Biometrika 1998), abstract: a forecaster who may randomize can make forecasted and empirical probabilities arbitrarily close for *every* data sequence; a deterministic forecaster cannot. (Rates not verified [U].)

**P1 [D] Correlation is blind to calibration and is not an online loss.** (a) For $a>0$, $\rho(aq+b,y)=\rho(q,y)$: Pearson/Spearman/Kendall are invariant under monotone recalibration, so they cannot see miscalibration, which is exactly what the Corr project's Lean-checked identification says ("same conditional mean ties on every correlation"). (b) Correlation is not $\sum_t$ of a per-item loss, so "regret in correlation" is not defined by any of T1–T6; proper scores are additive, so every guarantee above applies, with paired comparisons and anytime-valid use of the potential $W_t=\sum_ie^{-\eta L_t(i)}$ [the latter as an idea, not verified, U].
**P2 [D] Calibration–refinement identity.** Binary case, $\pi(P)=\mathbb E[Y\mid P]$: $\mathbb E(P-Y)^2=\mathbb E(P-\pi(P))^2+\mathbb E[\pi(1-\pi)]$ (law of total variance; calibration error + refinement). And the best affine recalibration of $P$ attains $\mathrm{Var}(Y)(1-\rho^2)$ (OLS identity). So **$\rho^2$ is "recalibrated skill"; raw Brier minus recalibrated Brier is the miscalibration that correlation discards.** This is the formal reason a calibrated single strategy beat the raw 65-call mixture in Exp 07 (R2).
**P3 [D] Online recalibration is cheap.** Make each expert a pair (judge $i$, recalibration map $g\in\mathcal G$) with $|\mathcal G|=G$ (e.g. a grid of shift/width or isotonic knots). Exponential weights pays $2\ln(NG)=2\ln N+2\ln G$ in total regret, a *log* price for recalibration, whereas Exp 07 shows recalibration is worth $10^{-2}$ RPS per item.
**P4 [V] Properties as vector payoffs: Blackwell.** STAT928 Thm 21.1 and Thm 21.3: for vector payoffs $\ell(q,p)\in\mathbb R^d$ and a closed convex target set $S$, $S$ is approachable iff every half-space containing $S$ is approachable (equivalently, iff for every opponent mixed strategy $p$ there is a response $q$ with $\ell(q,p)\in S$). Use [D]: encode a judge's trust profile (calibration error, ordering violations $V_{\rm ord}$, weakened-statement ties $V_{\rm weak}$, anchoring penalty) as a vector payoff and ask which targets $S$ are *simultaneously approachable by any forecaster on every sequence*; failures are impossibility results about "trustworthy judge" desiderata, a route to the *properties* paper's inferential half. Foster–Vohra calibration is usually proved via approachability [U: I did not re-read that proof].

### 4.6 Cover's potential-function lemma and individual-sequence guarantees (new section)

**Statement [V]** (Rakhlin, 6.883 Lecture 1, Lemma 1 and Corollary 2, attributed to Cover 1965, *Behaviour of sequential predictors of binary sequences*, Proc. 4th Prague Conf.). Labels $y\in\{\pm1\}^n$, randomized algorithm $A=(q_1,\dots,q_n)$, $q_t=q_t(y_{<t})\in[-1,1]$ the mean of the $\pm1$ prediction, loss $\ell(A;y)=\mathbb E[\frac1n\sum_t\mathbf1\{\hat y_t\ne y_t\}]$. Let $\phi:\{\pm1\}^n\to\mathbb R$ have bounded differences,
$$|\phi(\dots,+1,\dots)-\phi(\dots,-1,\dots)|\le\tfrac1n\quad(1)$$
and $\mathbb E_{\epsilon}\phi(\epsilon)=\tfrac12$ under independent fair coin flips. Then there is $A$ with $\ell(A;y)=\phi(y)$ for **every** $y$; if only $\mathbb E\phi\ge\tfrac12$, then $\ell(A;y)\le\phi(y)$ for every $y$ (Cor. 2). Conversely if $\mathbb E\phi<\tfrac12$ no algorithm can achieve $\phi$ on all sequences, because $\frac1{2^n}\sum_y\ell(A;y)=\tfrac12$ for every $A$.
**The algorithm [V]** (equalizer): with $\phi_t(y_{1:t})=\mathbb E\,\phi(y_{1:t},\epsilon_{t+1:n})$, play $q_t(y_{<t})=n\bigl(\phi_t(y_{<t},-1)-\phi_t(y_{<t},+1)\bigr)$: bias the prediction toward the label whose coin-flip future has the higher potential, even though the real future is arbitrary.
**Proof core [V], and what Lean checked [D·L].** Per round, expected normalized mistakes $+\phi_{t-1}-\phi_t-\frac1{2n}=0$ for either outcome; summing gives, on every sequence, $\ell(A;y)=\phi(y)-\mathbb E\phi+\tfrac12$. `lean/Cover.lean` proves: `one_step` (the round identity), `q_mem` ($q_t\in[-1,1]$ from the bounded-difference hypothesis), `cover_sum` (exact sum identity by induction on every sequence, with the potentials supplied abstractly as a family satisfying the conditional-expectation recursion $\Phi_t(p)=\frac12(\Phi_{t+1}(p{+}{+})+\Phi_{t+1}(p{-}{-}))$), and `cover_corollary` (if $\Phi_0\ge\frac12$ then expected mistake rate $\le\Phi_n(\text{prefix})$). Fidelity caveat: the recursion is a *hypothesis*, true when $\Phi_t$ is defined as the coin-flip conditional expectation of $\phi$; I did not formalize that definition via a probability measure.

**Individual-sequence guarantees and where they apply to this project.**
- *Experts via a potential [V + D].* Lecture 1: with $\phi^j$ the mistake rate of expert $j$, $\min_j\phi^j$ has $\mathbb E<\tfrac12$ and "we need only a small correction" $\phi=\min_j\phi^j+\sqrt{c\log k/n}$ (homework: find $c$). **My derivation [D]:** each $\phi^j$ is an average of $n$ conditionally-fair Bernoulli indicators (a martingale-difference average, sub-Gaussian with variance proxy $\frac1{4n}$ by Azuma–Hoeffding), so $\mathbb E\max_{j\le k}(\tfrac12-\phi^j)\le\sqrt{\ln k/(2n)}$ and $c=\tfrac12$ suffices, i.e. $\phi=\min_j\phi^j+\sqrt{\ln k/(2n)}$ gives $\mathbb E\phi\ge\tfrac12$. **Caveat [D, a check you should not skip]:** condition (1) is *not automatic* for $\min_j\phi^j$ when experts depend on the past (flipping $y_s$ changes later expert predictions); the lecture says the lemma "requires us to be able to simulate the values of experts on some hypothetical future" and that Exponential Weights removes both requirements. So use Cover for *design/certification* and exponential weights for *deployment*.
- *The constant baseline is Cover's predictor.* Lecture 1's closing example [V]: a simple algorithm makes at most $\min\{\bar p,1-\bar p\}+O(1/\sqrt n)$ mistakes on *any* sequence with fraction $\bar p$ of ones, without knowing $\bar p$ and without an i.i.d. assumption. This is the individual-sequence analogue of the "CONST_train" baseline against which all your RPS skill scores are reported. **Use:** report skill against this adaptive baseline when the item stream is not exchangeable (benchmarks ordered by difficulty, task-clustered files, long-horizon trajectories).
- *Encoding priors about verdict streams.* Lecture's remark that $\phi$ can be tilted to "smooth" labelings on a graph [V] is the hook for **agent trajectories**: set $\phi$ low on step-verdict sequences with few pass/fail switches (errors cluster) or consistent with a dependency DAG of tool calls. $\mathbb E\phi\ge\frac12$ is then a checkable *certificate* that an algorithm exists that realizes the profile on every sequence.
- *Binary verifiers in RL post-training.* For a pass/fail verifier (Lean kernel, unit tests) used as reward, Cover's impossibility says a deterministic *meta*-predictor of its verdicts can be forced to 100% error; randomization is mandatory for any cheap proxy that tries to predict a verifier's verdict while a policy adapts.
- *Where it does not apply:* statements about the *human rating distribution* $p^\star(r\mid x)$ (they need a stochastic model); SquareCB/E2D (they assume realizability); anything that needs fast rates beyond the potential's own bounded-difference constant ($1/n$ per coordinate caps the gains by $\Theta(\sqrt{\log k/n})$-type terms).

---

## 5. Exploiting 2026 models' math and Lean 4 ability

What is realistic now and how this project can use it (items marked ✔ are done in this deliverable):

1. ✔ **Lean-checked guarantees for the judge layer.** `lean/Cover.lean` (Cover's lemma, $\Phi_0\ge\tfrac12\Rightarrow$ rate $\le\Phi_n$ on every sequence), `lean/Judges.lean` (ambiguity decomposition; aggregating-algorithm regret from a mixability hypothesis). Reproduce: `cd lean && lake env lean Cover.lean` (Mathlib v4.36 built in `lean/.lake`, ~7.4 GB, rebuildable by `lake exe cache get`; delete if disk is tight). Axioms: `propext, Classical.choice, Quot.sound` only.
2. **Model-proposed, Lean-checked bound instantiation.** A strong model proposes the instance (e.g. "for $N=29$, normalized RPS, $\eta=\tfrac12$: regret $\le2\ln29$"), writes the Lean statement using `aggregating_regret` plus an exp-concavity lemma, and the kernel checks it. Next lemma to formalize (not done): exp-concavity of $c\mapsto\exp(-\eta\|c-y\|^2)$ on the ball $\|c-y\|^2\le1/(2\eta)$ (Mathlib convexity API), which closes T4 end to end.
3. **Model-proposed potentials.** Ask a model to propose $\phi$ for a stream of agent step-verdicts (e.g. encoding "failures cluster", or "verdict depends on a tool-call DAG") and *check* $\mathbb E\phi\ge\tfrac12$ and (1) by exact enumeration for small $n$ or by a Lean proof; the pair $(\phi,\text{proof})$ is a certificate. Risk: the model can propose a $\phi$ that satisfies the inequalities but encodes the wrong prior (valid guarantee, useless profile), so the *content* of $\phi$ still needs a human/benchmark check.
4. **Lean as a zero-noise expert (verifier-in-the-pool).** On the formalizable subset (coverage $\kappa$) the Lean verdict is the label; on the rest, LLM judges forecast. The pool is a specialist-expert system. This gives *free* labelled rounds for judge selection and a principled way to reweight LLM judges toward *properties Lean can check* (corr-is-not-trust).
5. **Lean-validated experiment claims.** Your repos already Lean-check Brier/RPS propriety per item and pooling inequalities (Exp 06 "Lean 4 proofs of the pooling inequalities and the RPS identities build with zero sorry" [P]). Add T4–T6 and the ambiguity identity to those proofs so every number in the regret tables of the paper is backed by a kernel-checked lemma plus a data-dependent computation.
6. **The Cert-Judge failure mode applies to the bounds themselves.** A model can prove a *wrong-but-true* statement (spec gaming: a weakened or vacuous theorem). Every Lean-proved bound should pass the same "spec judge" you are building for VeriBench: is the theorem the *intended* regret statement, are the hypotheses vacuous (e.g. `hmix` satisfiable only for trivial losses?), does it quantify over every sequence?

---

## 6. Experiments (3–5, plus one optional), all runnable on cached data at \$0

Common design: preregistered, CPU only, reuse cached judge forecasts (R_v1 75×29 from cert-judge Exp 44 and TTJ Exps 27/28/38; Putnam 500×13 strategies×4 judges×5 runs; 245+611 pairs for Exp 19), problem/task-clustered bootstrap, Holm correction, SESOI declared first. R_v1 test split was seen in earlier work, so results there are diagnostic only [P].

**E1. Regret curves vs theory (judges as experts).**
Run exponential weights ($\eta\in\{\tfrac12,\sqrt{8\ln N/T}\}$) and the uniform pool on (a) Exp 06 panel, (b) Putnam per-judge forecasts over strategies, (c) Cert-Judge Exp 97 pool, in *random order and adversarial order* (sort by difficulty / task file). Metrics: cumulative $\mathrm{Reg}^J_T$ vs the $2\ln N$ bound; $T_\varepsilon$ = first $T$ with per-item regret $\le\varepsilon$; online-to-batch pool $\bar w$ held-out RPS vs best judge and vs best convex mixture (hindsight, convex program). Prediction: empirical regret $\ll2\ln N$ but per-item gap at $T\le250$ is $\ge10^{-2}$; best-mixture hindsight gain $G_T/T$ is of the order of the Exp 07 value ($10^{-3}$).

**E2. Ambiguity audit: predict the mixing gain before fitting weights.**
For every subset/weighting of judges compute spread $S=\sum_iw_iL(i)-\min_iL(i)$ and diversity $D$ from forecasts alone. Test whether $D-S$ *predicts* the realized mixing gain across thousands of subsets (T5 is an identity, so the test is about *label-free estimation*: $D$ is label-free, $S$ needs few labels). Metrics: rank correlation of predicted vs realized gain, calibration of "mix / don't mix" decision, labels needed to estimate $S$ to ±0.002. Directly explains Exp 06's "plain average worse than best single". Deliverable: a one-line pre-fit rule for MoG ("don't build a mixture unless $D>S$").

**E3. Routing headroom and counterfactual SquareCB replay (strategy routing, cost-aware).**
On the 500×13 Putnam matrix (full information, so counterfactual replay is exact): (i) estimate the oracle-router headroom $G^{\rm route}$ with cross-fitting (the max over noisy estimates is upward-biased, so use a held-out half for argmax and the other for evaluation); (ii) replay IGW/SquareCB with a ridge/ModernBERT-feature online regression oracle, reward $=-\mathrm{RPS}-\lambda\cdot\text{calls}$ for $\lambda\in\{0,0.0005,0.002\}$; (iii) report regret to best fixed strategy and to the oracle router, calls used, and $\mathrm{Est}_{\rm Sq}$ vs $\gamma$ (T10). Prediction: $\mathrm{Est}_{\rm Sq}$ exceeds headroom at $T\le500$; with $\lambda>0$ a *cheap fixed* strategy dominates the Pareto front. 2026 variant: replace strategies by agent harness configurations (tool budgets).

**E4. Label-efficient judge selection vs correlation (resolves the inconclusive Exp 18).**
Pool of 29 judges, human 0–5 ratings. For label budgets $m\in\{10,25,50,100,200\}$ and 2,000 random label draws, select the judge by (a) minimum RPS, (b) maximum Pearson, (c) maximum Spearman, (d) CBLS-style importance-weighted queries on *disagreement-ranked* items, (e) uniform random. Metrics: selection regret in RPS and in **Lean best-of-n loss** on weakened statements (the downstream decision metric from corr-is-not-trust Exp 17), $P$(selected judge within $\varepsilon$ of best), sample complexity $m^\star(\varepsilon)$, vs T7's $n\sqrt{2\ln N/m}$ and lower bound. This isolates the *pick uncertainty* that made Exp 18 inconclusive and tests the position paper's claim as a label-budget statement: correlation selection should show higher selection regret *at small $m$* and the same *non-identifiability* when judges are tied.

**E5. Adaptive adversary vs aggregators (reward-hacking drill, 2026 RL setting).**
Simulate RL pressure with best-of-$n$ / hill-climbing over candidate outputs (e.g. Lean specs of graded strength, or Putnam solutions) *against* (a) the single best judge (deterministic), (b) uniform pool, (c) EWA pool, (d) randomized judge-per-round, (e) pool with injected anchored/colluding judges (shift toward the reference; copies of one judge). Metrics: the *Goodhart gap* $=$ judge score of the selected output $-$ gold/Lean score, as a function of optimization pressure $n$; weight mass on anchored judges; anchoring penalty $A_G$ of the pool on the off-reference slice. Prediction (T1/T12 + Cover): the deterministic single judge's gap grows fastest; randomized/pooled aggregation bounds the *relative* loss but not a shared bias, so the pool with correlated anchored judges still fails on the off-reference slice unless that slice is in the loss.

**E6 (optional, Lean).** *Certified bound audit.* Formalize exp-concavity (§5 item 2) and state the instance bounds for each of your panels in Lean; compare the certified bound with E1's empirical regret and report the *tightness ratio*. Also instantiate `cover_corollary` for $\phi=\min_j\phi^j+\sqrt{\ln k/(2n)}$ on binary Lean-verdict streams and check $\mathbb E\phi\ge\frac12$ by exact enumeration at $n\le20$.

---

## 7. Risks and what would make this wrong

1. **Looseness.** Worst-case regret at $T\in[25,250]$ is of the same order as the quantities being measured (§4.1 table); the theory gives *structure and scaling* (what must be controlled for), not tight numbers. Do not present $2\ln N$ as a predicted effect size.
2. **Exchangeability and clustering.** T6 (online-to-batch) needs i.i.d./exchangeable items; your items are task/problem-clustered and R_v1 has 10 held-out tasks. Cluster-aware effective $T$ is smaller; use cluster bootstrap and be explicit that T1–T5 are *individual-sequence* statements (no assumption), T6 is not.
3. **Realizability.** SquareCB/E2D need $f^\star\in\mathcal F$; routing from text features likely violates it. Use the guarantees only to explain scale, and treat misspecification as a separate empirical issue.
4. **Label noise and multiple raters.** Proper scores remain valid for a *sampled* human rating (expected score), but single-rater labels, inter-rater disagreement (5-rater exact agreement 0.29 [P]), and the proxy-label bias of using strong LLM judges as labels (Cert Judge's $p^\star$ proxy) add a bias term not covered by T1–T7.
5. **Mixing gain vs regret to best *judge*.** T3/T4/T6 bound regret to the best *judge*; MoG's claim is about beating it. T5 is an identity about gain, but competing with the best fixed *mixture* online is not covered by what I verified (§4.1 caveat).
6. **Novelty.** Proper-score aggregation of forecasters (Vovk; Brier mixability) is old; proper scores for judges are partly done (Li et al., with a Fisher-consistency result [P, Corr transcript msg 1116]). The defensible contribution is *applying regret/power/label-efficiency analysis to judge pools and judge selection*, not the aggregation algorithm. Also remember Cover 1965 / Vovk / CBLS are not Rakhlin's results: cite them to their authors.
7. **Post-hoc and seen data.** Several Exp 06/07/08 conclusions already used seen splits; anything run on R_v1 is diagnostic. MoG's refutation is real; the theory should *explain* the null, not rescue the hypothesis. Also coauthor/publication constraints (Exp 07 corrects a co-authored paper: needs Eric, Sanmi, Zeyu, Aryan; note to Eric is drafted and **unsent** [P]).
8. **Lean overclaim.** My Lean results are lemmas, not the full theorems: exp-concavity (T4) and the coin-flip expectation behind Cover's $\phi_t$ are not formalized, and the Cover bounded-difference hypothesis for $\min_j\phi^j$ is unchecked (§4.6). A kernel-checked statement can still be the wrong statement (§5 item 6).
9. **Unverified items.** Everything tagged [U] (Hazan et al. ONS, specialist experts, Foster–Vohra rates, label-efficient fast rates, partial-monitoring class of the cost-sensitive label game, anytime-valid potential tests) must be checked before it appears in a paper.
10. **Version drift.** The monograph copy is v3 (Dec 4, 2026); equation/theorem numbers may differ from the published v1/v2. The 6.883 lecture is a 2016-era lecture; confirm it matches what you took.

---

## 8. Verification ledger

| Item | Locator in the source I read | Status |
|---|---|---|
| Exponential weights, $\sqrt{\ln N/2T}$ | STAT928 Lemma 14.1 (§14.2) | [V] |
| EWA finite class, fast rates square/log loss; Bayes mixture $\log|\mathcal F|$ | FR Prop. 2.4, Lemma 2.5 | [V] |
| Online-to-batch | FR Prop. 2.2; STAT928 Lemma 22.1 | [V] |
| Exp3 $\sqrt{AT\log A}$ | FR Prop. 3.3 | [V] |
| SquareCB regret | FR Thm 4.2; Foster–Rakhlin 2020 Thm 1 | [V] |
| DEC definition, E2D bound, IGW $=\frac{A-1}{4\gamma}$, lower bound | FR eq. (5.15), Thm 5.1, Prop. 5.2, Thm 8.1 | [V] |
| Adversarial DEC on convex hull | FRSS abstract (arXiv:2206.13063) | [V] |
| Sequential Rademacher bound on the value | RST Thm 7, Thm 8 | [V] |
| Label-efficient upper/lower bound | CBLS Thm 1, Thm 3 (conference version) | [V] |
| Partial-monitoring trichotomy | Bartók et al. 2014 abstract | [V] |
| Brier game mixable, $\ln K$ optimal | Vovk–Zhdanov Thm 1 | [V] |
| Savage representation | Gneiting–Raftery 2007 Thm 1 | [V] |
| Calibration via randomization | Foster–Vohra 1998 abstract | [V] |
| Blackwell approachability statements | STAT928 Thm 21.1, 21.3 | [V] |
| Cover potential lemma, algorithm, imbalance example | Rakhlin 6.883 Lecture 1 (Lemma 1, Cor. 2) | [V] |
| EXP4-type $\sqrt{KT\log(|\Pi|/\delta)}$ | quoted in Agarwal et al. 2014 intro | [V as quotation] |
| RPS $2\ln N$, ambiguity identity, sample-size table, headroom, $T^{2/3}$ calculus, $c=\tfrac12$ for the Cover expert potential | this note | [D]; ambiguity + aggregating telescoping + Cover sum are [D·L] |
| Hazan ONS, specialist experts, Foster–Vohra rate, label-efficient fast rates | memory | [U] |

Lean files (compile cleanly, no `sorry`, axioms propext/Classical.choice/Quot.sound): `lean/Cover.lean` (`one_step, q_mem, cover_sum, cover_corollary`), `lean/Judges.lean` (`ambiguity, aggregating_regret`).
