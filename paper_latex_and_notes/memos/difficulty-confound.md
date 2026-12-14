# The Difficulty Confound through Rakhlin-style online learning theory

Prepared for Brando Miranda, 2026-12-14. Nothing was pushed to the repo and nobody was contacted.
Repo state read: github.com/brando90/the-difficulty-confound at commit e6a4186e (Exp. 33, 2026-12-13).
Files made for this note:
- difficulty-confound.md (this file)
- lean/CoverPotential.lean and lean/HistoryDifficulty.lean (Lean 4.22 + Mathlib, compile with no errors, no sorry; axioms are only propext, Classical.choice, Quot.sound)
- analysis/qstar_bump_exp03_04.py (re-analysis of committed CSVs; the Exp. 06 version was run inline and is reproduced in Section 4.4)

Epistemic labels used throughout: **[V]** verified against a primary source I opened (Rakhlin–Sridharan notes in the library, or an arXiv abstract/PDF); **[L]** machine-checked in Lean here; **[D]** derived by me on paper (elementary, checkable); **[N]** numerical re-analysis of committed data (exploratory, post hoc, not a frozen gate); **[H]** heuristic or conjecture, not proved for neural networks.

---

## 0. Summary of the strongest ideas

1. **Difficulty is a function of the pair (learner, history), and online learning already has the right object.** Write $D_A(x\mid h)$ for the loss of learner $A$ on item $x$ after training history $h$. The paper's claim is that the ranking of items under $D_A(\cdot\mid h)$ is not invariant in $h$. Rakhlin's protocol with an *adaptive* environment (notes, Sec. 3) is exactly the setting where per-round loss depends on the learner's own past; trained nets are *history-dependent strategies* and Theorem 30.2 (regret against strategies) is the formal home for that.
2. **A two-line decomposition makes the paper's own numbers interpretable.** Split $D = c + a$ (best-in-class "structure" offset plus "alignment gap" left by the history). With mirror-image exposures, the ranking reverses iff $|\Delta c| < A$ (alignment half-contrast). In Exp. 06 this is literally $A=(22.35+17.74)/2=20.05$ vs $|\Delta c|=(22.35-17.74)/2=2.30$, which are the paper's "20.05 alignment contrast" and "2.30 structure contrast". Proved in Lean (reversal_iff).
3. **The width caveat has a clean online-learning reading, and the committed data support it.** In a decoupled (high-capacity) model each stratum improves only when it is sampled, so the lead between a rare and a frequent stratum is $e^{-\kappa q_1 t}-e^{-\kappa q_2 t}$: it rises, peaks at $t^\star=\ln(q_2/q_1)/(\kappa(q_2-q_1))$, then decays (Lean: bump'_pos_iff). Re-analysis of Exp. 03, 04, 06 checkpoints (steps 300/1000/3000) shows the alignment half-contrast $A(t)$ is non-monotone and its peak moves earlier as width grows (Section 4). This turns "the reversal is a finite-capacity effect" into a falsifiable time-to-peak prediction.
4. **Exposure-equivalent difficulty.** The crossover exposure $q^\star$ at which two strata tie is a unit-free estimate of *intrinsic* difficulty that the paper does not report (it reports endpoints only). Re-analysis: $q^\star\approx0.5$ at small and medium widths, and 0.60–0.67 (wide intervals) at the largest widths, suggesting a residual structural offset once the alignment effect shrinks. Needs a preregistered replication.
5. **Prequential code length (Exp. 07) is already cumulative log-loss regret.** That gives (i) an initialization-dependent regret bound $\|\theta(h_0)-u_S\|^2/(2\eta)+\frac\eta2\sum\|g_t\|^2$ (notes, proof of Lemma 20.1) and (ii) an exact mixture identity that turns difficulty into a *history-conditional description length* $-\ln\pi_h(\theta^\star_S)$. That answers the Kolmogorov-complexity objection in the blog: conditional complexity given only (input, answer, task, machine) is fixed, but complexity *given the learner's history* is not.
6. **Probe value = explained variance.** For population conditional-mean predictors, $\mathrm{MSE}_0-\mathrm{MSE}_1=\mathbb E\,\mathrm{Var}(\mathbb E[D\mid b,s]\mid b)$. Converting the paper's RMSE reductions $r$ to $1-(1-r)^2$ gives 3.8–6.8% (shared warmups) vs 59–81% (heterogeneous histories): the probe pays exactly when the history statistic varies conditional on the baseline features.
7. **Curricula for 2026 post-training are bandits with state-dependent, non-stationary rewards**; the right regret is *policy regret* (Arora–Dekel–Tewari) and the right non-stationarity measure is a variation budget (Besbes–Gur–Zeevi, minimax $(KV_T)^{1/3}T^{2/3}$). In RLVR/GRPO the informative fraction of a group is exactly $1-p^G-(1-p)^G$ ($p$ = current pass rate), so history-conditional difficulty $p(x\mid\theta_t)$ directly sets the learning signal.
8. **Cover's potential lemma gives assumption-free guarantees for binary pass/fail streams** (verifier outcomes, judge agreement, agent success). I machine-checked the telescoping core (Section 6). It does not bound a gradient-trained network's loss; it bounds a *forecaster* of difficulty on every sequence.
9. **Lean/LLM leverage is real but scoped.** The checked statements are about the idealized models. The bridge to networks is empirical. Section 8 gives a workflow where a strong model proposes bounds and Lean certifies them.

---

## 1. Paper summary (what the TMLR draft and repo currently claim)

**Draft:** "Training History Reverses Observed Difficulty on a Fixed Addition Task" (paper_latex_and_notes/tmlr/, sole author). Central claim: on exact addition of two three-digit integers, with test items, checker and algorithm fixed, changing only the *training mixture* reverses which items look harder.

- **Setup.** Two-hidden-layer MLPs (widths 32, 64, 96, 128, 256/384), later causal transformers. AdamW, lr $10^{-3}$, 256 examples/update, 8 paired seeds, 95% percentile intervals from 20,000 paired seed-block bootstrap draws, p-val=n/a. Eleven archived studies, frozen gates reported pass or fail.
- **Reversal.** Answer-matched (Exp. 03): no-carry leads by 25.30 [23.14, 27.26] points under 90% no-carry exposure; two-carry leads by 24.58 [22.88, 26.19] under 90% two-carry. Replicated in Exp. 04, and after matching per-column carry rates (Exp. 06: 22.35 and 17.74 points; residual structure contrast 2.30 vs alignment contrast 20.05). Transformers at $T_{pre}=300$ (Exp. 11): 15.67 and 15.70 points.
- **Forecasting.** A probed starting loss cuts joint held-out RMSE by 47.20% [42.88, 53.08] after heterogeneous pretraining (Exp. 05) and 36.22% / 56.93% (loss / prequential code length, Exp. 07), but only 3.48% and 1.94% under a shared warmup (Exp. 04, 06), below the 10% line.
- **Online code and RL.** Prequential (online) code length reverses with history for MLPs (0.4423 vs 0.1773 bits/item) but not for the transformers (Exp. 11, gate not established). RLVR (leave-one-out GRPO, $G=16$) utility reverses (+29.07 / +32.70 points, Exp. 08); a headroom-bounded utility law repairs the additive law (73.72% RMSE reduction, Exp. 09) but probe features inside the bound are 8.10%, below 10%.
- **Failures kept visible:** retention (Exp. 01, −6.08 points), the 85% remediation line (81.09%), the additive utility law (−15.78%), all five Exp. 10 gates, online-code reversal on transformers.
- **Width caveat (Exp. 32, in abstract/limitations).** The pooled leads are concentrated in small networks: at the largest width the eight-seed lead is 0.24–7.51 points (below the 10-point pooled threshold), with least-squares slopes of roughly −12 to −22 points per doubling of width.
- **Exp. 31 (IRT, repo).** Item difficulty does not carry over across mixtures: CE gap 0.467 and 0.300 nats (D1, D2), cross-mixture Spearman −0.72 and −0.34 vs within-mixture ceilings 0.92 and 0.83; a per-item-type shift removes 95% / 88% of the gap; but item-level departures inside a stratum are not negligible (G3b missed). Exp. 31 already contains a Lean 4 file (DifficultyInvariance.lean) proving that complexity and exposure are not separately identified from a shared-exposure matrix.

**Blog:** "Difficulty needs a training history" restates the thesis for general audiences and addresses the Kolmogorov-complexity objection by fixing (input, answer, task, machine).

**The online-learning gap in the paper.** Related work currently cites curriculum learning (Bengio 2009), compositional benchmarks, scaling laws, dataset cartography, V-usable information, GRPO. It cites *no* sequential-prediction or regret theory, even though (a) its central object is a loss that depends on the learner's own training sequence, (b) its Exp. 07 measure is a prequential code length, i.e. a cumulative online loss, and (c) its Exp. 08/09 are an RL post-training loop.

---

## 2. Why this matters for 2026 LLMs and agents (framing)

The addition networks are a *controlled instrument*. The objects they instrument are 2026 objects:

| Online-learning object | Toy setting in the paper | 2026 setting |
|---|---|---|
| Learner state $\theta_t$ after history $z_{1:t-1}$ | MLP/transformer after a carry mixture | An LLM checkpoint after pretraining, SFT, RLVR; an agent with memory/context/tools |
| Item difficulty $D_A(x\mid h)$ | accuracy on carry strata | pass rate $p(x\mid\theta_t)$ of a prompt/task for the current policy; benchmark score of a checkpoint |
| Curriculum = ordering/mixture of $z_t$ | exposure fraction $q$ | prompt/environment sampling in RL post-training; data mixture; hard-to-easy vs easy-to-hard (repo plan g1: Qwen2.5-0.5B) |
| Environment adaptive to learner | none (fixed streams) | long-horizon tool-using agent: the next observation, tool output and context depend on the agent's earlier actions (adaptive adversary / policy regret) |
| Per-round binary outcome | exact-sum correctness | verifier pass/fail, unit-test result, judge verdict (Cover-type binary individual sequences) |
| Experts / comparators | probe-law candidates | a pool of LLM judges or verifiers; sequential judge selection (Hedge, regret $\sqrt{\ln N/(2n)}$, notes Lemma 18.1) |

Practical consequence for benchmark and judge design (the argument of the paper, stated in online-learning terms): reporting "this task is hard" without naming the learner's history is like reporting a regret without naming the comparator class and the initialization. The theory below says *which* additional quantities one has to report: the history statistic $s(h)$, the budget, the alignment/structure split, and (for adaptive agents) the memory horizon.

I did not verify specific 2026 benchmark or agent papers for this note. Where I mention agents, judges or verifiers I mean the abstract mapping above; the cited theorems are the verified ones in Section 5.

---

## 3. Formal mapping

### 3.1 Protocol

Rakhlin–Sridharan define "sequential prediction with adaptive environment": at each $t$ the learner picks $\hat y_t$, Nature picks $z_t$, both observe $(\hat y_t,z_t)$; for a non-adaptive adversary the sequence is fixed in advance [V] (notes, Sec. 3, "Sequential prediction with adaptive environment"). The minimax value against adaptive adversaries is eq. (5.15) [V].

Our instance. Let $A=(\text{architecture},\text{optimizer},\xi)$ with seed $\xi$. State update $\theta_t=U_A(\theta_{t-1},z_t)$. A training stream is $h=(z_1,\dots,z_T)$ (possibly multi-phase: pretrain mixture $q_{pre}$, then adaptation). Items $x\in\mathcal X$ with loss $\ell(\theta,x)$.

### 3.2 Definition (history-conditional difficulty)

$$D_A(x\mid h)\;:=\;\mathbb E_\xi\,\ell\big(\theta_A(h;\xi),x\big),\qquad D_A(S\mid h)=\tfrac1{|S|}\sum_{x\in S}D_A(x\mid h).$$

Write $x\preceq_h x'$ if $D_A(x\mid h)\le D_A(x'\mid h)$ (so $x$ is easier). The *difficulty profile* of an item is the map $h\mapsto D_A(x\mid h)$.

**Definition (rank invariance relative to a history class $\mathcal H$).** The ranking is *intrinsic on $\mathcal H$* if there is a score $\delta:\mathcal X\to\mathbb R$ with $x\preceq_h x'\iff\delta(x)\le\delta(x')$ for all $h\in\mathcal H$. A *reversal* is a pair $(x,x')$ and histories $h,h'\in\mathcal H$ with strictly opposite orderings. Any reversal refutes intrinsic ranking on $\mathcal H$ (immediate). Exp. 03/06/07 exhibit reversals for strata means; Exp. 31 shows cross-mixture rank correlations of −0.72 and −0.34.

This is the sense in which difficulty is a property of the *(learner, sequence) pair*, not the item. The relaxed version used empirically is Kendall/Spearman agreement of $D_A(\cdot\mid h)$ across $h\in\mathcal H$ above a tolerance, which is what Exp. 31's G2a/G2b measure.

### 3.3 Decomposition and the reversal criterion  [D][L]

For a stratum $S$ let $c(S)=\min_{\theta\in\Theta_A}\ell(\theta,S)$ (best achievable by one parameter in the learner's class) and $a(S\mid h)=D_A(S\mid h)-c(S)\ge0$ (the *alignment gap* the history leaves). For two strata,
$$\Delta_h:=D(S\mid h)-D(S'\mid h)=\Delta c+\Delta a_h .$$

**Proposition 1.** If $\Delta_h>0>\Delta_{h'}$ (a reversal), then $\Delta a_h>-\Delta c>\Delta a_{h'}$; in particular $|\Delta c|<\max(|\Delta a_h|,|\Delta a_{h'}|)$. If the two histories are mirror images, $\Delta a_h=-\Delta a_{h'}=A$, then reversal holds **iff** $|\Delta c|<A$.

*Proof.* Rearrange the two sign conditions. $\square$

**Paper numbers.** In Exp. 06 let $L_{lo}=22.35$ (single-carry lead at $q=0.1$) and $L_{hi}=17.74$ (two-carry lead at $q=0.9$). With the mirror parametrization, $A=(L_{lo}+L_{hi})/2=20.05$ and $|\Delta c|=(L_{lo}-L_{hi})/2=2.30$. These coincide with the "alignment contrast 20.05" and "residual structure contrast 2.30" already printed in the paper. Prop. 1 says the criterion for the reversal to exist is $2.30<20.05$, and it says the paper's "residual structure" is exactly the intrinsic part.

**Caveat:** $c(S)$ depends on the capacity class $\Theta_A$; as width grows $c$ and $a$ both shrink, so any split is relative to $A$'s class (this is also the honest answer to "is it intrinsic?": intrinsic *to that class*).

### 3.4 Exact toy dynamics: reversals are generic  [L]

Strata $a\in\{1,2\}$ with loss $c_a+\tfrac12(\theta-u_a)^2$. SGD with step $\eta$ samples stratum 2 with probability $q$: $\theta_{t+1}=\theta_t-\eta(\theta_t-u_{a_t})$. Then:

1. $\mathbb E\theta_t-\bar u_q=(1-\eta)^t(\theta_0-\bar u_q)$ with $\bar u_q=(1-q)u_1+qu_2$. (Lean: meanIter_closed.)
2. At stationarity the loss gap is
$$D_1-D_2=(c_1-c_2)+\tfrac12(u_2-u_1)^2(2q-1),$$
because the stationary variance term is common to both strata. (Lean: gap_formula.)
3. **Reversal** between exposure $q$ and $1-q$ holds iff $|c_1-c_2|<\tfrac12(u_2-u_1)^2(2q-1)$. (Lean: reversal_iff.) The crossover exposure is $q^\star=\tfrac12-(c_1-c_2)/(u_2-u_1)^2$.

So with *no* intrinsic difference ($c_1=c_2$) the ranking is set by exposure alone and flips at $q=\tfrac12$; intrinsic difficulty is exactly the displacement of the crossover from $\tfrac12$. This is the quantitative content of "alignment vs structure".

**Decoupled/high-capacity limit.** If each stratum has its own parameter updated only when sampled, the expected loss is $\tfrac12 r^2(1-\kappa q_a)^t\approx\tfrac12 r^2e^{-\kappa q_at}$ with $\kappa=\eta(2-\eta)$. The lead is a difference of exponentials, which rises to a peak at $t^\star=\ln(q_2/q_1)/(\kappa(q_2-q_1))$ and then decays. (Lean: bump'_tstar and bump'_pos_iff: derivative zero at $t^\star$, positive before, negative after.) Prediction **[H]**: the reversal at large capacity is a *transient in training time*; larger capacity (larger effective $\kappa$) moves the peak earlier and, at a fixed late checkpoint, shrinks the measured lead toward zero. This is precisely the shape of the paper's width caveat.

This toy is not a theorem about ReLU networks. It is the minimal model in which the paper's qualitative findings are provable; Section 4 tests its two predictions on the committed checkpoints.

### 3.5 Regret along a curriculum; prequential code length as regret  [V][D]

Exp. 07 records, for each stream example *before* the update, the code length $-\log p_{\theta_{t-1}}(y_t\mid x_t)$. This is the cumulative loss of an online predictor, the standard prequential/online code (Blier–Ollivier 2018; Voita–Titov 2020, already cited). Define for stratum $S$ and starting history $h_0$:
$$C_n(S\mid h_0)=\sum_{t\le n,\;x_t\in S}\ell_t(\theta_{t-1}),\qquad \mathrm{Reg}_n(S\mid h_0)=C_n-\min_{u}\sum_{t\le n,\;x_t\in S}\ell_t(u).$$
Two streams that share the post-training mixture and differ only in $h_0$ differ only through $\theta_0=\theta(h_0)$, so the *entire* difference in code length is an initialization/prior effect.

**Proposition 2 (initialization-dependent regret) [V for the inequality's proof].** For online gradient descent $\theta_{t+1}=\Pi(\theta_t-\eta g_t)$ with $g_t\in\partial\ell_t(\theta_t)$ and convex $\ell_t$, for every comparator $u$:
$$\sum_t\big[\ell_t(\theta_t)-\ell_t(u)\big]\le\frac{\|\theta_1-u\|^2}{2\eta}+\frac\eta2\sum_t\|g_t\|^2 .$$
The notes derive exactly this chain for linear losses ($\langle\hat y_t-f^*,x_t\rangle$) in the proof of Lemma 20.1; convexity reduces the general case to the linear one. With $\|g_t\|\le G$ and $\eta=D/(G\sqrt n)$ the bound is $DG\sqrt n$ where $D=\|\theta_1-u\|$.

*Reading.* History enters the bound only through $\|\theta(h_0)-u_S\|^2/(2\eta)$. A stratum is "hard after history $h_0$" when the history leaves $\theta(h_0)$ far from that stratum's comparator, and the cost of that distance is divided by the learning rate. Testable corollary **[H]**: the *transient* part of code length scales as $1/\eta$ while the steady-state part scales as $\eta$ (U-shaped total, minimizing at $\eta^\star\propto D/(G\sqrt n)$); heterogeneous pretraining increases $D$ for the mismatched stratum.

*Caveat.* An upper bound reversing is not a reversal of the realized cost; the exact statement for reversals is Section 3.4.

**Proposition 3 (mixture identity, history as prior) [D].** Let $\Theta$ be finite, $\pi_h$ a prior encoding the learner's history, and $p_{mix}$ the Bayes mixture forecaster. Then exactly
$$\sum_{t\le n}-\ln p_{mix}(y_t\mid y_{<t},x_{\le t})=-\ln\sum_\theta\pi_h(\theta)\prod_t p_\theta(y_t\mid x_t)\;\le\;\min_\theta\Big[-\ln\pi_h(\theta)+\sum_t-\ln p_\theta(y_t\mid x_t)\Big].$$
(Chain rule, then keep one term of the sum.) So the learner-relative description length of a stratum whose best parameter is $\theta^\star_S$ is $-\ln\pi_h(\theta^\star_S)$ plus the comparator loss. Different histories $h,h'$ give code lengths differing by the log Bayes factor $-\ln[\sum\pi_h P_\theta(S)/\sum\pi_{h'}P_\theta(S)]$. See Cesa-Bianchi–Lugosi (2006), Ch. 9 "Logarithmic Loss" (§9.2 mixture forecasters; I verified the table of contents, not the page text). Minimax regret for log loss is characterized in §9.4.

**Reply to the Kolmogorov-complexity objection.** The blog fixes (input, answer, task, reference machine); then $K(y\mid x,\text{task})$ is indeed the same across exposure conditions. A learner-relative complexity conditions on the *learner's history* too, $K(\theta^\star_S\mid h)\approx-\ln\pi_h(\theta^\star_S)$, and that is the quantity that moves. For a finite class with halving (notes §18.1, mistakes $\le\log_2|\mathcal F|$ [V]), the "remaining mistakes" after history $h$ is at most $\log_2|V_h|$, where $V_h$ is the version space consistent with $h$: history-dependent by construction, non-increasing in $h$.
This is an idealization (neural nets are not Bayesian mixtures); it is meant as a precise sense in which the objection's premise does not apply, not as a mechanism claim.

### 3.6 Adaptive adversaries, memory and policy regret  [V]

When the curriculum is chosen by a teacher (human or bandit) and the "environment" is the learner's own dynamics, the teacher's round-$t$ loss depends on its *entire past action sequence*. That is a game against an adaptive adversary, and ordinary regret against the best fixed arm is the wrong benchmark. Arora–Dekel–Tewari (ICML 2012) define **policy regret** and prove: no bandit algorithm guarantees sublinear policy regret against an adaptive adversary with unbounded memory; if the adversary has bounded memory $m$, a mini-batching conversion turns any bandit algorithm with regret $O(T^q)$ into one with policy regret $O(T^{1/(2-q)})$, giving $O(T^{2/3})$ for $k$-armed bandits [V: arXiv 1206.6400, abstract and Sec. 1].

Memory in our setting. In the toy model of Sec. 3.4 the influence of an exposure at time $s$ on the mean iterate at time $t$ decays as $(1-\eta)^{t-s}$ (Lean: meanIter_closed), so the $\varepsilon$-effective memory is $m(\varepsilon)\approx\ln(1/\varepsilon)/\eta$. For real LLM post-training, weight decay, finite horizon and KL-regularized objectives play the role of contraction; the effective memory is an *empirical quantity to estimate* (Experiment E3 below).

Non-stationary rewards: Besbes–Gur–Zeevi show that when the total change in mean rewards is bounded by a variation budget $V_T$, the minimax regret against the dynamic oracle is of order $(KV_T)^{1/3}T^{2/3}$ [V: arXiv 1405.3316]. Rotting bandits (Levine–Crammer–Mannor 2017) are the special case where an arm's mean reward decays with the number of pulls of that arm [V: arXiv 1702.07274 abstract]. A curriculum arm whose reward is "learning progress" rots as the stratum is mastered, but our finding (Sec. 3.4) is stronger: the reward of arm $a$ also depends on pulls of arm $b$, which the rotting model does not capture.

Prior art for bandit curricula: Graves et al. (2017) feed learning-progress signals to Exp3.S, explicitly because "the expected reward for each task changes as the model learns" [V]; Matiisen et al. (2017) Teacher–Student Curriculum Learning includes **addition of decimal numbers with an LSTM** and the forgetting problem [V: abstract]. *This is direct prior art for the bandit-curriculum experiment on addition and must be cited and differentiated.*

### 3.7 Adversarial orderings and lower bounds  [V]

- **Value and sequential Rademacher complexity.** For binary classification with indicator loss, $\mathcal R^{seq}(\mathcal F)\le\mathcal V^{seq}(\mathcal F,n)\le2\mathcal R^{seq}(\mathcal F)$, and $\mathcal V^{seq}(\mathcal F,n)\to0$ iff $\mathrm{ldim}(\mathcal F)<\infty$ (notes Thm 13.11; definitions 7.13, 13.5; upper bound Cor. 7.16). $\mathrm{vc}(\mathcal F)\le\mathrm{ldim}(\mathcal F)$ (Lemma 13.6).
- **Thresholds.** Thresholds on $[0,1]$ have $\mathrm{vc}=1$ but $\mathrm{ldim}=\infty$ (Example 15), and $\mathcal V^{seq}\ge\tfrac12$ (Thm 8.2): no learner can drive worst-case-order error to zero although the i.i.d. problem is easy. [V]
- **Why this is relevant.** The decimal carry out of the low $k$ digits is $\mathbf 1[(a\bmod10^k)+(b\bmod10^k)\ge10^k]$, a threshold of a sum of lower parts **[D]**. So "carry difficulty" is the difficulty of learning a threshold, and thresholds are exactly the textbook case where *order* (not data volume) decides whether error can vanish. For a finite domain of $N$ ordered values, halving gives $\le\log_2(N+1)$ mistakes (notes §18.1) and the binary-search tree of Example 15 restricted to $N$ points gives $\Omega(\log N)$ for any deterministic learner **[D]**; for the gradient-trained nets in the paper, which are far from halving, the order effect can be larger. This is a statement about the *ideal* learner; the empirical order effect is an experiment (E2).
- **Intermediate adversaries.** Real curricula are neither i.i.d. nor worst case. Rakhlin–Sridharan–Tewari's constrained-adversary framework interpolates "from i.i.d. to worst-case" and shows online/batch equivalence for the i.i.d. adversary [V: arXiv 1104.5070 abstract]; smoothed adversaries (Haghtalab–Roughgarden–Shetty 2020) give regret depending only on VC dimension and the perturbation magnitude, bypassing the infinite Littlestone dimension of thresholds and neural networks [V: arXiv 2006.10129 abstract]. A natural formalization of "a realistic curriculum" is a *smoothed* ordering; whether smoothness removes the order effect is testable.

### 3.8 Trained networks as history-dependent strategies  [V]

Notes Sec. 30: let $\Pi=\{\pi=(\pi_t):\pi_t:\mathcal Z^{t-1}\to\mathcal F\}$ be a set of strategies mapping histories to actions. Theorem 30.2: the value of the game with regret measured against the best $\pi\in\Pi$ satisfies
$$V(\Pi)\le2\sup_{w,z}\mathbb E_\epsilon\sup_{\pi\in\Pi}\frac1n\sum_t\epsilon_t\,\ell\big(\pi_t(w_1(\epsilon),\dots,w_{t-1}(\epsilon)),z_t(\epsilon)\big)=2\mathcal R^{seq}(\Pi),$$
with $w,z$ trees and $w$ a *history tree* (Def. 30.1). For static (history-independent) experts it reduces to the classical Rademacher average (Sec. 30.2).

Mapping. A trained model *is* a strategy $\pi^A_t(z_{1:t-1})=\theta_A(z_{1:t-1})$, and the class $\Pi_{arch}$ = {(architecture, optimizer, initialization)} is a set of strategies. The paper's ranking reversals are statements that the comparator in "how hard is $x$?" is a strategy, not a fixed function; Theorem 30.2 says the complexity that controls how well any learner can compete with that class is the sequential complexity of strategies, which is larger than the static Rademacher complexity in general (Sec. 30.2: static experts recover the classical case). It also gives a clean statement of what the paper's $q_{pre}$/$q_{post}$ design varies: the first segment of $\pi$.

### 3.9 Online-to-batch: when difficulty is history-free  [V]

Notes Lemma 28.1 (online-to-batch): if a strategy has regret bound $R_n$ against oblivious sequences and the loss is convex, then the average iterate $\bar f=\frac1n\sum f_t$ has excess risk $\le\mathbb ER_n$ under i.i.d. data, hence $V^{iid}(\mathcal F,n)\le V^{obliv}(\mathcal F,n)$. Cesa-Bianchi–Conconi–Gentile (IEEE T-IT 50(9):2050–2057, 2004) is the source the notes cite.

Reading for this project: *batch* difficulty (excess risk of a class under a fixed distribution) is history-free by definition, and the conversion says regret guarantees imply it for a single i.i.d. phase. Everything the paper measures sits outside that regime: the stream is piecewise-stationary (pretrain mixture then adaptation), the average iterate is not the deployed model, and the loss is non-convex. So the batch notion of "task difficulty as excess risk" and the paper's history-dependent notion differ exactly because the data are not one i.i.d. phase. Adding this one paragraph to the related work clarifies why the confound exists at all.

### 3.10 What the probe measures: explained variance  [D]

Let $b$ be baseline features (size, updates, stratum), $s$ the probe, $D$ the target, and consider *population* conditional-mean predictors $g_0=\mathbb E[D\mid b]$, $g_1=\mathbb E[D\mid b,s]$. By the law of total variance,
$$\mathrm{MSE}_0-\mathrm{MSE}_1=\mathbb E\,\mathrm{Var}\big(\mathbb E[D\mid b,s]\,\big|\,b\big)\ \ge0 .$$
With relative RMSE reduction $r=1-\sqrt{\mathrm{MSE}_1/\mathrm{MSE}_0}$, the fraction of baseline MSE the probe removes is $1-(1-r)^2$. Applying this to the paper's reported reductions (fitted ridge laws only approximate conditional means, so read as indicative):

| Study | $r$ | Fraction of baseline MSE removed |
|---|---|---|
| 06 shared warmup | 1.94% | 3.8% |
| 04 shared warmup | 3.48% | 6.8% |
| 09 inside headroom bound | 8.10% | 15.5% |
| 11 online MDL | 18.84% | 34.1% |
| 07 loss | 36.22% | 59.3% |
| 08 post-RLVR loss | 39.87% | 63.8% |
| 05 heterogeneous | 47.20% | 72.1% |
| 07 online MDL | 56.93% | 81.4% |

Interpretation: the probe helps iff $s$ varies conditional on $b$, i.e. iff histories differ at fixed width/budget. That is the paper's heterogeneous-vs-shared-warmup contrast, stated as an identity rather than a post-hoc diagnosis. It also gives a design rule for 2026 evaluations: a history statistic is worth measuring only if checkpoints in your pool differ in history conditional on the usual scale covariates.

A related analogy **[H]**: Rakhlin–Sridharan "Online Learning with Predictable Sequences" (COLT 2013) obtain regret bounds that adapt to how well a predictable process $M_t$ describes the sequence and fall back to worst-case otherwise [V: arXiv 1208.3728 abstract]. The probe plays the role of $M_t$: informative when histories are heterogeneous, redundant otherwise. I do not claim the paper's probe satisfies that theorem's conditions.

---

## 4. Evidence from the committed data (re-analysis, exploratory)  [N]

All numbers below are recomputed from the committed per-seed CSVs (test_metrics.csv or cell_test_metrics.csv in expt_v1/results of archive Exp. 03, 04, 06; eight seeds). My definition of the lead reproduces the paper's pooled 3000-step values (Exp. 06: pooled lead at $q=0.1$ is −22.3 and at $q=0.9$ is 17.74 points). These are post hoc, three checkpoints only (300, 1000, 3000 updates), accuracy scale; they are not frozen gates and should be described that way if used.

Notation: lead$(q)$ is two-carry (or compositional) accuracy minus its comparison stratum, in percentage points, at exposure fraction $q$ to the compositional/two-carry stratum. $A=\tfrac12[\text{lead}(0.9)-\text{lead}(0.1)]$ is the alignment half-contrast; $s=\tfrac12[\text{lead}(0.9)+\text{lead}(0.1)]$ the structure offset.

### 4.1 Alignment half-contrast $A(t)$ is non-monotone and its peak moves earlier with width

| Study, width | $A$ at 300 | $A$ at 1000 | $A$ at 3000 | Argmax among checkpoints |
|---|---|---|---|---|
| Exp 03, 32 | 9.1 | 39.1 | 66.8 | ≥3000 |
| Exp 03, 64 | 19.1 | 63.8 | 33.3 | 1000 |
| Exp 03, 96 | 28.8 | 45.5 | 14.3 | 1000 |
| Exp 03, 128 | 37.5 | 22.1 | 8.4 | 300 |
| Exp 03, 256 | 5.7 | 2.8 | 1.9 | ≤300 |
| Exp 04, 32 | 9.2 | 41.4 | 61.9 | ≥3000 |
| Exp 04, 64 | 17.9 | 65.5 | 37.7 | 1000 |
| Exp 04, 96 | 31.9 | 48.3 | 13.3 | 1000 |
| Exp 04, 128 | 37.3 | 26.4 | 8.1 | 300 |
| Exp 04, 384 | 0.9 | 0.5 | 0.4 | ≤300 |
| Exp 06, 32 | 8.2 | 19.3 | 47.1 | ≥3000 |
| Exp 06, 64 | 14.6 | 41.1 | 29.6 | 1000 |
| Exp 06, 96 | 31.0 | 56.2 | 12.3 | 1000 |
| Exp 06, 128 | 36.6 | 40.3 | 6.2 | 300–1000 |
| Exp 06, 384 | 16.0 | 6.9 | 5.0 | ≤300 |

The pattern replicates across three independent seed sets and two task contrasts: width 32 is still rising at 3000 updates; widths 64–96 peak by 1000; width 128 by 300–1000; the largest widths are already at or past the peak by 300 and tiny afterward. This matches the decoupled-model prediction (Sec. 3.4) qualitatively, and it implies that the paper's width-averaged 3000-update leads mix networks at different points of the same rise-and-fall curve. **Caveats:** only three checkpoints, so peaks are bracketed, not located; accuracy saturation near 100% can by itself produce rise-and-fall in a difference of two learning curves, so the claim "capacity decouples strata" is a hypothesis, not established; a bits-scale version is needed (the paper's limitations already note that log-loss leads stay positive on all eight seeds at the largest width but shrink 86%–99.7% from width 32).

### 4.2 Crossover exposure $q^\star$ (exposure-equivalent difficulty)

Linear interpolation of the sign change of lead$(q)$ across the five exposures, with a seed-block bootstrap (1,000 draws):

- Widths 32–128 at 1000 and 3000 updates: $q^\star$ mostly 0.48–0.57 (e.g. Exp 04 width 64 at 1000: 0.518 [0.508, 0.529]; Exp 03 width 64 at 1000: 0.492 [0.480, 0.506]). Structure offset is small.
- Largest widths at 3000: Exp 06 width 384: 0.646 [0.599, 0.694]; Exp 03 width 256: 0.633 [0.550, 0.700]; Exp 04 width 384: 0.650 [0.500, 0.800] (very wide). Leads there are 0.2–3 points, so $q^\star$ is noisy.

Toy-model reading (Sec. 3.4): $q^\star=\tfrac12-(c_1-c_2)/(u_2-u_1)^2$; as capacity shrinks $(u_2-u_1)^2$ (interference) the displacement of $q^\star$ from $\tfrac12$ grows even if $c_1-c_2$ is fixed. $q^\star>\tfrac12$ at large width would mean the two-carry stratum needs more than half the exposure to tie. Suggestive of a residual structural cost that survives capacity, consistent with Exp. 31's G3b (item-level departures within strata) and with the paper's limitations paragraph; **not** evidence of intrinsic difficulty by itself, because near-ceiling noise inflates $q^\star$ uncertainty and only five exposures are used.

### 4.3 Reproduction

- experiments/11_difficulty_confound_qstar_crossover_start_14Dec2026/scripts/qstar_bump_exp03_04.py reproduces the Exp. 03 and Exp. 04 rows.
- Exp. 06 rows use cell_id 3 minus the mean of cell_ids 1 and 2 (cell_id: 0=(0,0), 1=(1,0), 2=(0,1), 3=(1,1)) from cell_test_metrics.csv, which reproduces the paper's pooled 22.35 and 17.74.

### 4.4 Interpretation limits

Three checkpoints, three studies, one family of tasks. Treat as motivation for Experiment E1, not as a result.

---

## 5. Exact theorems and sources (only what I verified)

| # | Statement | Source and what I checked |
|---|---|---|
| T1 | Sequential prediction with adaptive environment (protocol); eq. (5.15) minimax value against adaptive adversaries | Rakhlin–Sridharan, *Statistical Learning and Sequential Prediction* (draft Sept 7, 2014), Sec. 3 and eq. (5.15): text read in library PDF |
| T2 | $\mathcal V^{seq}(\mathcal F,n)\le2\sup_{\mathbf z}\mathbb E\sup_g T_g$ (Cor. 7.16); $\mathcal R^{seq}\le\mathcal V^{seq}\le2\mathcal R^{seq}$ and $\mathcal V^{seq}\to0\iff\mathrm{ldim}<\infty$ (Thm 13.11) | same notes: statements read; proofs not re-derived |
| T3 | Thresholds: $\mathrm{vc}=1$, $\mathrm{ldim}=\infty$, $\mathcal V^{seq}\ge1/2$ (Example 15, Thm 8.1, Thm 8.2); $\mathrm{vc}\le\mathrm{ldim}$ (Lemma 13.6) | same notes |
| T4 | Halving: realizable case, mistakes $\le\log_2|\mathcal F|$ (§18.1); exponential weights: regret $\le\sqrt{\ln N/(2n)}$ for $[0,1]$ losses (Lemma 18.1) | same notes |
| T5 | OGD: $\sum_t\langle\hat y_t-f^*,x_t\rangle\le\|\hat y_1-f^*\|^2/(2\eta)+\frac\eta2\sum\|x_t\|^2$ (proof of Lemma 20.1, §20.2) | same notes |
| T6 | Online-to-batch (Lemma 28.1): regret bound $R_n$ + convexity ⇒ excess risk of average iterate $\le\mathbb ER_n$; $V^{iid}\le V^{obliv}$ | same notes; originally Cesa-Bianchi–Conconi–Gentile 2004 (reference [14] in the notes; existence of the paper confirmed via IEEE Xplore record in search) |
| T7 | Regret against history-dependent strategies: $V(\Pi)\le2\mathcal R^{seq}(\Pi)$ (Thm 30.2, Def. 30.1) | same notes, Sec. 30 |
| T8 | Cover's potential lemma (Prop. 2.1 in the notes, "due to T. Cover"; proof in §25.2 via the relaxation (25.7)) | same notes; original: T. M. Cover, "Behavior of sequential predictors of binary sequences", Proc. 4th Prague Conf. Information Theory, Statistical Decision Functions, Random Processes (1965): existence of the article confirmed by a search record; I did not open the original |
| T9 | Policy regret: no sublinear policy regret against unbounded-memory adaptive adversaries; bounded memory: $O(T^q)$ regret ⇒ $O(T^{1/(2-q)})$ policy regret, $O(T^{2/3})$ for $k$-armed bandits | Arora–Dekel–Tewari, ICML 2012, arXiv 1206.6400: abstract and Sec. 1 read |
| T10 | Non-stationary bandits: minimax regret of order $(KV_T)^{1/3}T^{2/3}$ | Besbes–Gur–Zeevi, arXiv 1405.3316 (Stochastic Systems 2019; NeurIPS 2014 extended abstract): intro read |
| T11 | Constrained adversaries interpolating i.i.d. and worst-case; online/batch equivalence for i.i.d. adversary | Rakhlin–Sridharan–Tewari, arXiv 1104.5070: abstract read |
| T12 | Smoothed adversaries: regret depends on VC dimension and bracketing number rather than Littlestone dimension | Haghtalab–Roughgarden–Shetty, arXiv 2006.10129: abstract read |
| T13 | Sequential complexities characterize online learnability (necessary and sufficient conditions in supervised learning) | Rakhlin–Sridharan–Tewari, "Online Learning via Sequential Complexities", JMLR 16 (2015) (arXiv 1006.1138): abstract read; I did not check theorem numbers in the journal version, so cite results via the notes' numbering |
| T14 | Log-loss mixture forecasters and the minimax optimal forecaster | Cesa-Bianchi–Lugosi 2006, Ch. 9 ("Logarithmic Loss", §9.2, §9.4): table of contents only |

Statements I derived myself and did not take from a source: Prop. 1, Prop. 3 (mixture identity), the decimal-carry-as-threshold observation, the variance-decomposition identity of Sec. 3.10, the informative-fraction formula of Sec. 7, and the numerical constant in Sec. 6.

---

## 6. Cover's 1965 potential-function lemma and individual-sequence guarantees

### 6.1 Statement  [V]

Binary prediction of $y_1,\dots,y_n\in\{0,1\}$; the predictor commits to $\hat y_t$ before seeing $y_t$ and may randomize. Call $\phi_n:\{0,1\}^n\to\mathbb R$ *stable* if $|\phi_n(a)-\phi_n(a')|\le1/n$ whenever $a,a'$ differ in one coordinate (notes eq. (2.3)). **Proposition (Cover; notes Prop. 2.1):** for stable $\phi_n$ there is a randomized algorithm with
$$\mathbb E\Big[\frac1n\sum_{t=1}^n\mathbf 1\{\hat y_t\ne y_t\}\Big]\le\phi_n(y_1,\dots,y_n)\quad\text{for every sequence }y,$$
**iff** $\mathbb E\,\phi_n(Y)\ge\tfrac12$ under uniform coin flips. Necessity is immediate: on fair coin flips every algorithm errs w.p. $\tfrac12$ per round. A $\phi$ can be small on structured sequences if it is compensated by being large on others.

### 6.2 Proof via a potential (the part I checked)  [D][L]

Let $\Phi_t(y_{\le t})=\mathbb E[\phi\mid y_{\le t}]$ (average over uniformly random continuations). Predict $1$ with probability
$$q_t=\tfrac12-\tfrac n2\big(\Phi_t(y_{<t},1)-\Phi_t(y_{<t},0)\big)$$
(notes (22.18) with relaxation (25.7)). Stability gives $|n(\Phi_t(\cdot,1)-\Phi_t(\cdot,0))|\le1$, hence $q_t\in[0,1]$ (no clipping). Since $\Phi_{t-1}=\tfrac12(\Phi_t(\cdot,1)+\Phi_t(\cdot,0))$, the probability of a mistake on round $t$ is
$$m_t(y)=\tfrac12+n\big(\Phi_t(y_{\le t})-\Phi_{t-1}(y_{<t})\big)\quad\text{for either value of }y_t .$$
Summing, the potential telescopes: $\sum_tm_t(y)=\tfrac n2+n(\phi(y)-\mathbb E\phi)\le n\phi(y)$ if $\mathbb E\phi\ge\tfrac12$.

**Lean (CoverPotential.lean).** Machine-checked: the one-step identity mistake_eq, the pathwise telescoping bound cover_total ($\sum_{t<n}$ roundMistake $\le n\phi(y)$ whenever avg $\phi\,n\,[\,]\ge\tfrac12$, for every list $y$ of length $n$), and q_mem_unit (if $|n(\Phi(\cdot1)-\Phi(\cdot0))|\le1$ then $q\in[0,1]$). **Not formalized:** the step "stability of $\phi$ implies $|n(\Phi(\cdot1)-\Phi(\cdot0))|\le1$" (a one-line coupling argument on paper: flip coordinate $t$ in every continuation), and the necessity direction.

### 6.3 A concrete corollary  [D][N]

Take $\phi_n(y)=\min(\bar y,1-\bar y)+\mathbb E|\bar Y-\tfrac12|$ with $\bar Y$ the mean of $n$ fair coins. Since $\min(\bar y,1-\bar y)=\tfrac12-|\bar y-\tfrac12|$ changes by at most $1/n$ per flip, $\phi_n$ is stable and $\mathbb E\phi_n=\tfrac12$, so the guarantee is
$$\mathbb E[\text{mistake rate}]\le\min(\bar y,1-\bar y)+\mathbb E|\bar Y-\tfrac12|,\qquad\mathbb E|\bar Y-\tfrac12|\approx\frac1{\sqrt{2\pi n}}.$$
Numerically $\mathbb E|\bar Y-\tfrac12|\sqrt n=0.3891,0.3970,0.3979,0.3987,0.3988$ at $n=10,50,100,400,1000$ (exact binomial sums), matching $1/\sqrt{2\pi}=0.3989$. This answers the notes' exercise on the constant $C$ (hint: random-walk length). The notes' further exercises give *best-of-$k$* potentials and a *$k$-part partition* potential for sequences with imbalance inside unknown segments.

### 6.4 Where individual-sequence guarantees apply in this project

| Place | Binary / bounded stream | What the guarantee gives | Caveat |
|---|---|---|---|
| Forecasting an agent's next pass/fail (unit tests, verifier, exact-sum check) | per-task outcome $y_t$ | mistake rate $\le\phi(y)$ on *every* order of tasks, including adversarial or selection-biased orders; $\phi$ can encode learning-curve structure | bounds the *forecaster*, not the agent; needs horizon $n$ (use doubling for anytime) |
| Regime changes (pretrain→SFT→RLVR, tool or prompt updates) | pass/fail with unknown change points | $k$-partition potentials (notes exercise) give guarantees without knowing the change points | $k$ and the stability constant enter the bound |
| Choosing among forecast laws (stable_base, stable_difficulty, oracle_history …) sequentially | bounded forecast errors | exponential weights: average regret $\le\sqrt{\ln N/(2n)}$ for $[0,1]$ losses, no i.i.d. assumption (Lemma 18.1) | losses must be rescaled to $[0,1]$; the paper's 8-seed bootstrap assumes exchangeable seed blocks, this does not |
| LLM judge selection | judge–gold agreement stream | same Hedge bound over a pool of $N$ judges | agreement must be observed (labels), otherwise partial feedback |
| Adaptive adversaries | each $m_t$ depends only on the past | pathwise identity $\sum m_t(y)\le n\phi(y)$ holds for every $y$, so it holds against adversaries that choose $y_t$ from the past (including past predictions), as long as they do not see the current coin | the *realized* mistake count is only controlled in expectation |

**Where it does not apply.** It does not say anything about the training loss of a neural network on addition; SGD is not a Cover predictor. For the learner itself the relevant individual-sequence results are the convex-loss ones (Prop. 2) and they require convexity, which the networks violate. For general losses use the relaxation framework (notes Chs. 22, 25) rather than Cover's bit-prediction special case.

---

## 7. 2026 post-training specifics

### 7.1 RLVR/GRPO: history-conditional difficulty sets the learning signal  [D]

For a prompt with current pass rate $p=p(x\mid\theta_t)$ and a group of $G$ i.i.d. rollouts with 0/1 reward and group-relative (leave-one-out) advantage, the advantage is identically zero iff all $G$ rewards agree. So the probability a group carries gradient signal is exactly
$$\rho_G(p)=1-p^G-(1-p)^G .$$
For $G=16$: $\rho=0.149$ at $p=0.01$, $0.560$ at $p=0.05$, $0.815$ at $p=0.1$, $1.0$ at $p=0.5$; for $G=4$: $0.039,0.185,0.344,0.875$; for $G=64$: $0.474$ at $p=0.01$ and $\ge0.96$ for $p\ge0.05$. This formula is why *difficulty must be indexed by the current policy*: the same prompt has $\rho\approx0$ at the start (too hard), $\rho\approx1$ in the middle, and $\rho\approx0$ again once mastered, so the "signal-bearing" difficulty band moves as the policy learns. It is also the quantity a bandit curriculum should use as an arm-reward component. (The repo's Exp. 08/09 define signal density in their own protocol; I did not verify equality with $\rho_G$.)

### 7.2 Agents and verifiers

For a long-horizon tool-using agent, per-round "loss" depends on the agent's earlier actions and tool outputs, so evaluating it on a fixed task list is evaluation under one particular history. Policy regret (Sec. 3.6) is the correct comparison to a fixed policy; the bounded-memory result says sublinear policy regret is only possible if the effect of old actions fades, which suggests measuring *context/memory half-life* as a benchmark covariate. For verifiers and judges, the stream of binary outcomes is a Cover-type sequence (Sec. 6).

---

## 8. Using strong 2026 models for math and Lean 4

What I did here, as a template:

1. **Propose.** From the paper's numbers (A=20.05 vs 2.30; width-dependent leads) a model proposes a minimal dynamical model with provable reversal and a time-to-peak formula.
2. **Verify in Lean.** HistoryDifficulty.lean (Lean 4.22.0, Mathlib; compiled with lake env lean against an existing Mathlib build on the box): meanIter_closed, gap_formula, reversal_iff, bump_hasDeriv, bump'_tstar, bump'_pos_iff. CoverPotential.lean: mistake_eq, roundMistake_eq, cover_total, q_mem_unit. #print axioms for reversal_iff, bump'_pos_iff, bump'_tstar, meanIter_closed, cover_total lists only propext, Classical.choice, Quot.sound.
3. **Check against data.** Section 4 re-analysis tests the predictions (peak step moving earlier with width; $q^\star$).

Scoped claims to keep honest: Lean certifies *the model's* theorems, not that the networks obey the model; the bridge is the experiment in Section 4 and E1/E2 below. Lean also gives a guard against drift: Exp. 31 already stores axioms_output and QA, so adding these two files as an experiment folder follows the repo's convention.

Further targets where a model could propose and Lean/numerics verify:
- A sharper bound for the potential $\phi$ in Section 6: exact $\mathbb E\phi\ge\tfrac12$ by enumeration for small $n$ (decide or norm_num on rationals) for LLM-proposed regime-aware potentials (best-of-$k$, $k$-partition).
- Formalize "stability implies no clipping" for the Cover predictor (the missing step in CoverPotential.lean).
- Formalize Prop. 3 (mixture identity) for finite classes, and the variance-decomposition identity in Sec. 3.10.
- Machine-check OGD's regret inequality (Prop. 2) for linear losses over a ball (a standard exercise; the notes' proof is three lines).
- Search for counterexamples to the monotonicity conjecture "effective memory decreases with width" using the decoupled model (a proof assistant plus numerics loop).

Risk: LLM-proposed bounds are frequently off by constants or need extra assumptions. Rule: nothing goes into the paper unless Lean (or an independent numeric check against the exact formula) agrees.

---

## 9. Suggestions for strengthening the TMLR paper

**A short theory section (about one page) in Sec. 3 or a new Sec. 7.** Contents, in order:
1. Definition of history-conditional difficulty and rank invariance (Sec. 3.2 above). One sentence: the paper's reversals refute rank invariance over mixtures; Exp. 31's Spearman values quantify it.
2. Proposition 1 (decomposition + reversal criterion) with the Exp. 06 plug-in (20.05 vs 2.30). This replaces the current ad hoc "alignment contrast / residual structure" wording by a definition and a criterion.
3. Proposition 2 (toy model) as an *illustration*, not a claim about the nets: reversals generic; intrinsic difficulty = displacement of $q^\star$; finite-capacity transient prediction. Put the Lean statements in an appendix or the repo.
4. A paragraph relating prequential code length to online regret and Prop. 3, answering the Kolmogorov objection precisely.
5. One paragraph on when the probe helps (explained-variance identity and table).

**Empirical additions that cost no new training:** report $A(t)$ and $q^\star$ (Sec. 4) as exploratory analyses in the width-caveat paragraph, with clear labels (post hoc, three checkpoints).

**Related work to add** (suggested bib keys; all verified as existing, see Section 5): Rakhlin–Sridharan notes; Rakhlin–Sridharan–Tewari JMLR 2015 and NIPS 2011; Arora–Dekel–Tewari 2012; Auer et al. 2002 (EXP3, SIAM J. Comput. 32(1):48–77, verified via the Microsoft Research record); Cesa-Bianchi–Lugosi 2006; Cesa-Bianchi–Conconi–Gentile 2004; Blier–Ollivier 2018; Graves et al. 2017; Matiisen et al. 2017; Besbes–Gur–Zeevi; Levine–Crammer–Mannor 2017; Evron et al. 2022 (forgetting depends on task ordering: cyclic ordering bound $T^2\min\{1/\sqrt k,d/k\}$, and the $T^2$ factor can be lifted for random ordering [V: arXiv 2205.09588 abstract]); Toneva et al. 2019 (forgetting events: a learner-and-trajectory-dependent difficulty score, cross-architecture stable [V abstract]); Baldock et al. 2021 (example difficulty through prediction depth; I opened the page but did not read the claims, so cite only the title); Weinshall et al. 2018, Hacohen–Weinshall 2019, Saglietti et al. 2022 (curriculum theory; titles verified, claims not read).

**Wording to avoid:** "intrinsic" without "to the model class"; any claim that Lean verified the neural-network result; any statement that the toy model *explains* the width effect (it predicts a shape the data are consistent with).

---

## 10. Experiments (concrete, with predictions)

**E1. Finer time grid and bits scale for the rise-and-fall (cheap, highest value).** Re-run the Exp. 06 design (and one answer-matched study) logging test loss and accuracy every 100 updates up to 6,000, widths 32–384, 8 fresh seeds, preregistered gates: (a) $A(t)$ has an interior peak for widths ≥64; (b) peak time decreases with width (Spearman across widths); (c) on the bits scale the lead stays positive but peaks earlier; (d) $q^\star(t)$ is within ±0.05 of 0.5 at the peak and drifts above 0.5 at late times for the largest width. Falsifies the capacity-decoupling story if the peak time does not move or if the bits-scale curve is monotone. Compute: the same order as an existing archive study.

**E2. Order-only effects with identical data multiset.** Take Exp. 03's 4,680-pair intervention set and run four orderings: shuffled, blocked easy→hard, blocked hard→easy, interleaved-adversarial (items nearest the carry threshold first). Same optimizer, same total updates. Predictions: (i) the shuffled order reproduces the existing result; (ii) blocked orders produce a recency effect: the last block dominates, with the sign set by order, not by mixture; (iii) effect size shrinks with width. Reports the *ordering spread* $\sup_\sigma D-\inf_\sigma D$ at fixed mixture, the cleanest "order, not exposure" evidence and a direct tie to Rakhlin's adversarial-order lower bounds (Sec. 3.7) and Evron et al. Add a smoothed-adversary variant (random perturbations of the adversarial order) to test whether smoothing removes the effect.

**E3. Influence kernel and effective memory.** Inject a burst of $B$ two-carry examples at update $s\in\{100,300,\dots,2900\}$ into an otherwise balanced stream; measure the final lead. Fit $\kappa(T-s)$; compare to $(1-\eta)^{T-s}$ and to AdamW's effective behavior. Output: an estimated memory $m(\varepsilon)$ per width, which is the number the policy-regret theory (Sec. 3.6) needs and the missing covariate for agent evaluation.

**E4. Bandit curriculum with state-dependent rewards on addition and on one real RLVR model.** Arms: carry strata (addition) or prompt-difficulty buckets (repo plan g1: Qwen2.5-0.5B with GRPO). Reward: learning progress (Graves) and the informative fraction $\rho_G(p)$ (Sec. 7.1). Algorithms: Exp3.S, discounted-UCB, sliding-window UCB, and the fixed-$q$ grid oracle. Metrics: policy regret vs the best fixed mixture at matched budget, measured variation budget $V_T$ of the realized reward series, and whether the reward of arm $a$ depends on pulls of arm $b$ (fit a state-dependent reward model). Predictions: bandits match the best fixed mixture within noise on addition; discounting helps because $V_T$ is large; the cross-arm dependence is non-zero (breaks rotting-bandit assumptions). Differentiate from Matiisen et al. (addition with LSTM) by (a) the matched-answer/matched-carry-marginal design, (b) transformer/RLVR settings, (c) reporting $q^\star$ and $V_T$.

**E5. Individual-sequence forecaster for agent/verifier streams (Cover + Hedge), no training.** Take logged verifier outcomes from an RLVR run (the repo's Exp. 08/09 trajectories, or any agent evaluation log) as a binary sequence per task family; implement (i) the Cover predictor with $\phi=\min(\bar y,1-\bar y)+\mathbb E|\bar Y-\tfrac12|$ and a $k$-partition $\phi$ for known phases, (ii) Hedge over forecast laws. Report realized vs guaranteed mistake rates on the original order and on adversarially permuted orders. Prediction: the guarantee holds on every order; phase-aware $\phi$ beats the plain $\phi$ when histories have phases. Use Lean to certify $\mathbb E\phi\ge\tfrac12$ for the chosen potentials at the log lengths used (exact for small $n$).

Optional **E6. Exp. 31 extension.** Repeat the IRT invariance gates across *orderings* with fixed mixture to separate "mixture" from "order" contributions to non-invariance.

---

## 11. Risks and limitations

1. **Toy-to-network gap.** The quadratic/decoupled model is a lens; the bump-and-peak pattern in Sec. 4 is consistent with it but could also come from accuracy saturation or from optimizer-specific effects (AdamW, not SGD). Mitigation: E1 on the bits scale and with SGD arm.
2. **Post hoc analysis.** Sec. 4 was run after the studies and the repo's own standard (AGENTS.md: freeze PROTOCOL.md before measured runs) means it must stay labeled exploratory until E1 is preregistered.
3. **Over-claiming "intrinsic".** $c(S)$ is class-relative; $q^\star>0.5$ at large width has wide intervals and few exposures.
4. **Novelty risk.** Bandit curricula and curricula on addition exist (Graves 2017; Matiisen 2017). The novelty must lie in the matched-confound design, $q^\star$, the explained-variance identity, and the width/time transient, not in the bandit idea.
5. **Convexity.** Prop. 2 and online-to-batch are convex-loss statements; the networks are non-convex. Use them as design intuition and for linear/probe-head sub-models.
6. **Horizon dependence of Cover's lemma.** Needs known $n$ and stability constant $1/n$; anytime versions cost extra factors. It bounds a forecaster, not the model being trained.
7. **Verification coverage.** Original Cover (1965), Cesa-Bianchi–Conconi–Gentile, Auer et al. and the Cesa-Bianchi–Lugosi chapter were verified by metadata/TOC or via the notes' text, not by reading the originals; theorem numbers I give are the notes' numbers. The JMLR 2015 theorem numbers were not checked.
8. **Scope of the 2026 framing.** Mapping to agents, judges and verifiers is conceptual; I did not verify specific 2026 agent-benchmark literature and cite none.
9. **Library status.** The shared INDEX.md at rakhlin-library/ was not present when I looked; I used the downloaded notes PDF (rakhlin-sridharan-notes/rakhlin_sridharan_stat928_notes.pdf) directly. The library also holds MIT 6.883 (2016) lectures and 9.520 Fall 2018 class PDFs; I did not claim which of these courses Brando took.

---

## Appendix A. Lean file inventory

- lean/PotentialBasedGuarantees/HistoryDifficulty.lean (meanIter_closed, gap_formula, reversal_iff, bump_hasDeriv, bump'_tstar, bump'_pos_iff)
- lean/PotentialBasedGuarantees/CoverPotential.lean (avg, q, mistake, mistake_eq, Phi, roundMistake_eq, cover_total, q_mem_unit)
- lean/smoke.lean (scratch, not committed)
- To re-check: cd lean && lake exe cache get && lake build (Mathlib v4.36.0).

## Appendix B. Notation

$\ell(\theta,x)$ loss; $D_A(x\mid h)$ history-conditional difficulty; $q$ exposure fraction to the compositional stratum; $A$, $s$ alignment half-contrast and structure offset; $q^\star$ crossover exposure; $\mathcal R^{seq}$, $\mathcal V^{seq}$ sequential Rademacher complexity and minimax value; $\rho_G(p)=1-p^G-(1-p)^G$ informative fraction of a GRPO group.
