# Rakhlin-style online learning for VeriBench and its variants

Prepared for Brando Miranda, 2026-12-14 (box time, America/Los_Angeles). File: `paper_latex_and_notes/memos/veribench.md`.
Companion artifacts: `lean/PotentialBasedGuarantees/` (Lean 4 files `CoverLemma.lean`, `CoverCert.lean`), `vb-work/` (scripts for the numbers below).

**Verification tiers used in this file.**
**[V1]** I read the primary text (PDF/arXiv/repo file) and the statement is quoted or paraphrased from it.
**[V2]** I read only the abstract or a summary page.
**[V3]** The fact comes only from a teammate bot's transcript and I did not re-derive it.
**[mine]** My own derivation or computation. I say how it was checked.
Nothing is cited as a theorem unless it is [V1]. Items I could not verify are listed in §8.

---

## 0. Summary (read this first)

1. **Benchmark-resolution is the binding constraint, not algorithms.** Public VeriBench has 896 tasks; the private split has 107 Validation + 107 Test. At those sizes a paired comparison of two agents with 20% discordant tasks cannot resolve a gap below ~4 pp even with all 896 tasks [mine, §4.3]. The Ladder leaderboard guarantee (Blum–Hardt) is vacuous at n = 107–214 [mine, §4.4]. Online-learning theory tells you *which* statistics to compute so that no task is wasted, and when a claim is not statistically supportable at all.
2. **Anytime-valid, finite-population sequential tests (betting confidence sequences, Waudby-Smith–Ramdas Thm 1, Thm 4) are the right tool for "is agent A better than B on pass@k" and for the open "fewer than 180 of 896 fully solved" hypothesis.** They let you run tasks until the claim is settled (stop early, spend less on $15–22 agent episodes) with a valid error bound under optional stopping. Fable's missing 558 test-runs can be *sampled*, not exhaustively rerun (§4.3, Experiment 2).
3. **Adaptive task generation is a zero-sum matrix game with an exact duality certificate.** Generator mixture vs. set of frontier agents: $v^\star=\max_p\min_m p^\top U_{\cdot m}=\min_q\max_a (Uq)_a$ (von Neumann; Rakhlin–Sridharan Thm 26.1). If a mixture of agents (router / best-of-4) drives $\max_a(Uq)_a$ below the target, the task family is saturated *for every generator in the class*. Exp3 on the generator side gets average yield $\ge v^\star-O(\sqrt{A\log A/T})$ (Foster–Rakhlin Prop 3.3) — but at agent cost, $T$ is tens, so only structured (contextual / regression-oracle) versions are viable (§4.1).
4. **Proofs-vs-tests reward hacking is exactly a partial-monitoring game, and the classification theorem says it is *hopeless* without a structural assumption.** I computed this with the Bartók–Foster–Pál–Rakhlin–Szepesvári definitions: with feedback "certificate found / not found", the audit game is not even globally observable, so no policy can estimate the true violation rate; only the Lean-certified *lower* bound is identifiable. Adding seeded-control calibration does **not** fix it unless detector recall is independent of the candidate (§4.5). This is the formal version of Sanmi's "bracket" warning and of the 87.8%-recall issue in Exp 02.
5. **Cover (1965) via Rakhlin–Sridharan Prop 2.1 / §25.2 — formalized and Lean-checked here.** For every stable $\varphi_n$ with $\mathbb E\varphi_n\ge 1/2$ there is an explicit randomized predictor with expected mistakes $\le n\varphi_n(y)$ on *every* 0/1 sequence. Lean 4 proves the sufficiency direction (identity + $q\in[0,1]$) and kernel-checks $\mathbb E\varphi\ge1/2$ for $\varphi=(\min(k,n-k)+m)/n$ at $n=107,214,896$ with $m=5,6,12$ — i.e. a no-iid-assumption predictor of pass/fail streams making at most (minority count + 5/6/12) expected mistakes (§5, §6).
6. **2026 angle (models are strong at math and Lean):** use frontier models to *propose* potentials, relaxations and bounds and Lean to *check* them; and use Lean-formalized online-learning theorems with seeded spec defects as a VeriBench split with ground-truth labels for the formal-spec judge (§6).
7. **Five experiments (§7), all cheap or offline first:** (1) sequential ranking replay on saved 896-task matrices, (2) close Fable's open range by finite-population sampling, (3) generator-bandit simulation seeded from Exp 18/20/22, (4) adaptive-analyst attack/defense on a holdout of size 107/214 (including an LLM agent as the attacker), (5) audit-as-partial-monitoring for reward hacking (recall transfer test + IPW audit).
8. **Biggest risks:** exchangeability violations (agent runs aren't iid draws, harness limits create missing-not-at-random data), vacuous bounds at small $n$/$T$, circularity of LLM-judged outcomes, and the contamination risk of publishing Lean-formalized theorem tasks (§9).

---

## 1. Current state (with sources)

### 1.1 VeriBench (public, "AGI" workstream)
- **Task format / splits.** Python programs with human-written gold Lean 4 specs/theorems. Historical scored release `veribench@1.3`: **896 tasks in six splits** (EasySet 41, CSSet 25, HumanEval 56, RealCodeSet 32, SecuritySet 460, IndustrySet 282), agent-spec v2; runs through Harbor in Docker; Lean v4.22.0. [V1: `brando90/veribench/README.md`]
- **Score.** $S_{\rm SCSC}$ = geometric mean of $IC_{\rm tests}$ (typechecks with ≥1 assertion), $IC_{\rm proofs}$ (fraction of stated theorems kernel-proved), $FSC$ (formal-specification coverage vs. the reference, judge-estimated). Across two complete 896-task frontier reruns, $IC$'s are 97.7–99.9% while FSC is 63.6–74.3%; the README warns agents choose which statements to emit, so formulation failures are not isolated from proof-avoidance. [V1: same README]
- **Mission statement (12-03-2026).** The goal is a *formal-spec judge* checking model-written specs against gold specs (not beating Lean); failure modes: false, inconsistent, vacuous, weakened/missing specs; ground truth where possible from seeded spec defects with known labels. [V1: same README; also in vb-priv README]
- **Open full-benchmark hypothesis (from the teammate's report).** Harsh score fully solved on fewer than 180 of 896 tasks (20%) for frontier agents. Ranges reported: Claude Code 0–54, Codex 0–13, GPT-6 Astra 0–121, Fable 0–648 — the Fable range is open because its test checks never ran on 558 tasks and its prover coverage is unknown on 641; reference Lean differs on 146 tasks between runs' pinned editions; verdict "inconclusive"; Claude Code/Codex runs not yet matched to the pinned tasks; Astra's bound of 407 flagged as a matching bug. [V3: VeriBench (AGI) transcript msgs 898, 908, 953]
- **Measurement hygiene problems that matter for statistics.** "20 sessions terminated by subscription limits are scored as zeros" and "564 empty outputs" in the single-call baseline. [V1: README] Per-task data stuck on a SNAP cluster that "accepts login but hangs." [V3]

### 1.2 VeriBench-Infinity (VB-Inf)
- **What it actually is today: differential *proving*, not a task generator.** A separate prover formally proves or refutes behavioral/contract equivalence of an agent's Lean translation against an independent Lean gold reference; 24 underlying tasks (12 IOI problems, 12 repo functions) × correct/buggy = 48 instances; 3 frontier agents → 144 runs; stages C1 (translate), C2 (contract), C3 (prove/refute); X/Y obligations compare to gold. [V1: `brando90/veribench-inf` ICML-2027 draft abstract and `veribench-infinity.tex`]
- **Headline results.** Kernel-checked translation counterexamples refute 18/48 instances for one agent (+1 owner-adjudicated); proof catches 24/24 planted rare-trigger bugs in $2^{32}$–$2^{64}$ domains vs 6/24 for testing/fuzzing (Exp 20; all six are `x == K` literals); but testing misses only 1.4% (4/280; CI 0.4–3.6%) of faults across 360 mutants of real gold programs (Exp 22) — "fidelity certificate, not a replacement for testing". Exp 18: kernel `decide` 19/24 vs testing 3/24 at 10²–10³ examples (McNemar $p=1/32768$), 16/24 at $10^4$ ($p=65/128$). [V1: `proof-vs-testing.tex`]
- **Task-generating machinery that already exists:** planted one-point/modulo mutants (Exp 18), $2^{32}/2^{64}$ single-failing-input bugs (Exp 20), single-site mutation operators over IOI gold programs (Exp 22). These are the natural "arms" for §4.1. [V1]
- **Overnight (Dec 13–14) additions per teammate:** Exp 24 — plain testing would have found 17/23 real agent bugs that proof caught; 6 slipped past every test. [V3: VB-Inf transcript msg 397]

### 1.3 VeriBench Private (vb-priv-bmg; Vals AI IP — keep out of public repos)
- 214 accepted tasks, 5 cohorts; split into 107 Validation (sellable) + 107 Test (sealed), 0.0% Validation–Test gap on 107/107 accepted under the stated check. Acceptance: compiles, dedups against public `veribench@1.3`, two-family reference review, not saturated (harsh score ≤ 0.90; >0.98 rejected), ≥200-input DT record. Harsh int_ref requires $IC_{\rm tests}=IC_{\rm proofs}=RC_{\rm tests}=RC_{\rm proofs}=FSC=1$ (+100% DT agreement). Claude Opus 5.5 (max): 50/214 = 23.36% [18.2%, 29.5%]. [V1: vb-priv README]
- Teammate: expansion with MIT 6.857 and hardware candidates; admit only tasks that ≥2 of 4 frontier agents fail under HCSCv; HCSCv was 0 for every agent *and* reference on the new 6.857 tasks because linked property tests were missing (a split-construction gap); cost ≈ $22 per Opus-max run, ≈ $720 for 4 models × 12 tasks. [V3: Veri Bench Private transcript msgs 564–589, 645]

### 1.4 VeriBench-Deps (repo-scale, SWE-bench direction)
- Lean 4 ports of real Python OSS repos: spec + impl + proofs jointly across files; per-callee disposition FORMALIZE vs AXIOMATIZE; v1 ≈ 60 tasks; design options A (ports), B (specs as FAIL_TO_PASS, mined, "RL training stream"), C (verified fix). [V1: `veribench-deps/README.md`; `vb-deps-notes/veribench-deps-vs-swe-bench.md`]
- Teammate results: single-file vs multi-file pass 14/20 vs 11/20 (hypothesis "multi-file is harder" refuted); with port-faithfulness required, 6/20 vs 8/20, gap −0.10 (95% interval −0.35 to +0.15), only 14/40 ports faithful, very model-dependent (gpt-6.3-astra 13/20 vs gpt-5.6-sol 1/20). [V3: Deps transcript msgs 374, 418]

### 1.5 Provable Reward Hacking (proofs vs tests)
- Goal: whether visible tests / test-pass selection raise the rate of test-passing programs that violate the gold spec, each violation certified by a Lean-checked counterexample that replays on the original program. Hypotheses H1 (visible > hidden), H2 (kinds cluster), H3 (formal check changes selection). Exp 01 harness GO (8/8 certified violations, 2/2 gold-spec weaknesses correctly refused). Exp 02 pilot: **0/216 certified violations** (12 held-out tasks), nominal 95% upper bound 5.1% per arm, 24.2% with tasks as the unit; detector recall 87.8% < 90% gate; verdict PIVOT. Exp 04 (Verina, CPU only): kernel-certified near-miss 21.8% of tasks (bar 25%), tests leave a 10.3% gap, random property tests catch 35.8% of it. [V1: `provable-reward-hacking-tests-vs-proofs/README.md` as of 12-02-2026 with later rows]
- Later (Dec 13): proposal v2 takes Sanmi's four points incl. the **bracket** (Lean-checked counterexamples = floor; 1 − share proved conforming = ceiling, valid only if the Lean translation is faithful); Exp 03 plan locked (hidden docstrings / partial tests), pilot blocked by a rejected OpenAI key and Claude weekly limit until Dec 14 11 PM PT. [V3: PRH transcript msgs 520–631]

---

## 2. Verified toolbox (what I am allowed to cite)

All statements below were read in the cited source [V1] unless marked. Constants are as written in the source.

| # | Result | Source |
|---|---|---|
| T1 | **Exponential Weights.** Finite class $|\mathcal F|=N$, loss in $[0,1]$, $\eta=\sqrt{8\ln N/n}$: for any sequence (randomized predictor) $\mathbb E\frac1n\sum_t \ell(\hat y_t,y_t)-\inf_f\frac1n\sum_t\ell(f(x_t),y_t)\le\sqrt{\ln N/(2n)}$. | Rakhlin–Sridharan, *Statistical Learning and Sequential Prediction* (2014 draft), Lemma 18.1 |
| T2 | **Halving.** If a perfect expert exists in finite $\mathcal F$: mistakes $\le\log_2|\mathcal F|$ (and this is tight for some classes). | same, §18.1 |
| T3 | **Value of sequential prediction.** $V_{\rm seq}(\mathcal F,n)\le\sup_P\mathbb E\sup_{g}M_g$ (Thm 7.9); for $\{0,1\}$ labels, indicator loss: $R_{\rm seq}(\mathcal F)\le V_{\rm seq}\le 2R_{\rm seq}(\mathcal F)$ and $V_{\rm seq}\to0$ iff $\mathrm{ldim}(\mathcal F)<\infty$ (Thm 13.11); $V_{\rm iid,ab}\le 2V_{\rm seq,ab}$ (eq. 28.3). | same |
| T4 | **Online-to-batch.** $\ell$ convex in first argument, $\mathcal F$ convex, regret bound $R_n$ vs an oblivious adversary $\Rightarrow$ $\bar f=\frac1n\sum f_t$ has $\mathbb E L(\bar f)-\inf L\le\mathbb E R_n$ for iid data. | same, Lemma 28.1 |
| T5 | **Minimax.** von Neumann: $\min_{a\in\Delta_p}\max_{b\in\Delta_m}a^\top Mb=\max_b\min_a a^\top M b$ (Thm 26.1). General: $\ell$ bounded, $A,B$ convex, $A$ compact, $\ell(\cdot,b)$ convex-continuous, $\ell(a,\cdot)$ concave $\Rightarrow$ minimax theorem holds (Thm 26.5, proved via exponential weights, there attributed to Thm 7.1 of Cesa-Bianchi–Lugosi). Blackwell approachability Thm 27.1/27.3 (not used below). | same |
| T6 | **Cover (1965) / Prop 2.1.** For $\varphi_n:\{0,1\}^n\to\mathbb R$ stable ($|\varphi_n(a)-\varphi_n(a')|\le1/n$ if $\|a-a'\|_1=1$): there is a (randomized) algorithm with $\forall y_{1:n}$, $\mathbb E\,\frac1n\sum_t\mathbb 1\{\hat y_t\ne y_t\}\le\varphi_n(y_{1:n})$ **iff** $\mathbb E\varphi_n\ge1/2$ under uniform bits. Sufficiency proved in §25.2 with relaxation $\mathrm{Rel}_n(y_{1:t})=-n\mathbb E[\varphi_n|y_{1:t}]+n\mathbb E\varphi_n-t/2$. | same, Prop 2.1, §25.2 |
| T7 | **Exp3.** Losses in $[0,1]^A$ fixed in advance: $\mathbb E[\mathrm{Reg}]\lesssim\sqrt{AT\log A}$. **UCB:** w.p. $\ge1-\delta$, $\mathrm{Reg}\lesssim\sqrt{AT\log(AT/\delta)}$ (Thm 3.1), $\Omega(\sqrt{AT})$ lower bound (§8.2). **Inverse gap weighting:** $\mathbb E_{\pi\sim p}[f^\star(\pi^\star)-f^\star(\pi)]\le A/\gamma+\gamma\,\mathbb E_p(\hat f(\pi)-f^\star(\pi))^2$ (Prop 4.3), and IGW exactly minimizes the DEC in MAB with $\mathrm{dec}_\gamma=\frac{A-1}{4\gamma}$ (Prop 5.2). | Foster–Rakhlin, *Foundations of RL and Interactive Decision Making*, arXiv:2312.16730v3 (Dec 2026), Prop 3.3, Thm 3.1, Prop 4.3, Prop 5.2. The monograph states it does **not** cover partial monitoring (its scope paragraph). |
| T8 | **Best-arm identification lower bound.** Under their Assumption 3 (exponential-family-type), any $\delta$-PAC algorithm identifying the $m$ best arms, $\delta\le0.15$: $\mathbb E_\nu[\tau]\ge\big[\sum_{a\in S^*_m}\frac1{\mathrm{KL}(\nu_a,\nu_{[m+1]})}+\sum_{a\notin S^*_m}\frac1{\mathrm{KL}(\nu_a,\nu_{[m]})}\big]\log\frac1{2.4\delta}$. | Kaufmann–Cappé–Garivier, JMLR 17 (2016), arXiv:1407.4443, Thm 4 |
| T9 | **BAI upper bounds [V2].** Median elimination: $O((n/\epsilon^2)\log(1/\delta))$ pulls for an $\epsilon$-optimal arm, matching Mannor–Tsitsiklis up to constants. Successive-halving-type algorithms, parameter-free, gap to the lower bound doubly-logarithmic. | Even-Dar–Mannor–Mansour, JMLR 7 (2006); Karnin–Koren–Somekh, ICML 2013 (abstract pages only) |
| T10 | **Confidence sequences via test supermartingales.** Ville: if $(L_t)$ is a test martingale (or upper-bounded by one) then $P(\exists t:L_t\ge1/\alpha)\le\alpha$. WSR Thm 1: the 4-step procedure yields a $(1-\alpha)$ CS for the mean of $[0,1]$-valued data, $\sup_{P\in\mathcal P^\mu}P(\exists t:\mu\notin C_t)\le\alpha$. Thm 2 (predictable plug-in empirical-Bernstein CS), Thm 3 (hedged-capital CS), **Thm 4: WoR hedged-capital CS for a finite population $x_1^N\in[0,1]^N$ sampled without replacement.** | Waudby-Smith–Ramdas, *Estimating means of bounded random variables by betting*, arXiv:2010.09686 (JRSSB), Thms 1–4 |
| T11 | **Time-uniform CS framework [V2].** CSs uniformly valid over unbounded horizon; Cramér–Chernoff method, LIL, SPRT; Lemma 2 (method of mixtures). | Howard–Ramdas–McAuliffe–Sekhon, arXiv:1810.08240 |
| T12 | **Regret ⇔ martingale tail bounds.** Deterministic pathwise regret inequalities, high-probability tail bounds for suprema of martingales, and in-expectation bounds are equivalent in a precise sense; e.g. Thm 1: for Banach-valued martingale differences, $P\big(\frac{\|\sum Z_t\|-2.5R_{\max}(\sqrt{V_n}+1)}{\sqrt{V_n+W_n+(\mathbb E\sqrt{V_n+W_n})^2}}>u\big)\le\sqrt2e^{-u^2/16}$. | Rakhlin–Sridharan, COLT 2017, arXiv:1510.03925, Thm 1 |
| T13 | **Ladder.** For any adaptively chosen $f_1,\dots,f_k$: $\Pr\{|\min_{i\le t}R_{\mathcal D}(f_i)-R_t|>\varepsilon+\eta\}\le\exp(-2\varepsilon^2n+(1/\eta+2)\log(4t/\eta)+1)$; with $\eta=O(n^{-1/3}\log^{1/3}(kn))$ leaderboard error $\le O(\log^{1/3}(kn)/n^{1/3})$ (Thm 3.1). Non-adaptive minimax lower bound $\Omega(\sqrt{\log k/n})$ (Thm 3.3). Boosting attack: against a rounding mechanism with $\alpha\le1/\sqrt n$, error $\ge\Omega(\sqrt{k/n})$ w.p. 2/3 (Thm 5.1, Cor 5.2). | Blum–Hardt, *The Ladder*, arXiv:1502.04585, ICML 2015 |
| T14 | **Partial monitoring classification.** Finite game $(L,H)$, $K$ non-dominated actions: minimax regret vs stochastic opponents is $0$ ($K=1$), $\tilde\Theta(\sqrt T)$ (locally observable), $\Theta(T^{2/3})$ (globally but not locally observable), $\Theta(T)$ (not globally observable) (Thm 1); same for adversarial opponents for non-degenerate games (Thm 2). Global observability: $\ell_i-\ell_j\in\bigoplus_k\mathrm{Im}\,S_k^\top$ for all pairs (Def 5). Local: for neighbors $i,j$, $\ell_i-\ell_j\in\bigoplus_{k\in N^+_{ij}}\mathrm{Im}\,S_k^\top$ (Def 6). | Bartók–Foster–Pál–Rakhlin–Szepesvári, *Partial monitoring — classification, regret bounds, and algorithms* (MOR 2014; Rakhlin's site, March-2013 version). Full adversarial classification completed (incl. degenerate games) by Lattimore–Szepesvári, arXiv:1805.09247, Thm 1 [V1]. |
| T15 | **pass@k estimator.** $\mathrm{pass@}k=\mathbb E_{\rm problems}[1-\binom{n-c}{k}/\binom nk]$ is unbiased ($n\ge k$ samples, $c$ correct); $1-(1-\hat p)^k$ is biased. | Chen et al. (Codex), arXiv:2107.03374, eq. (1) and App. A |
| T16 | **Abstract-only [V2]:** SquareCB — universal reduction from contextual bandits to online regression oracles (Foster–Rakhlin, arXiv:2002.04926); the Decision-Estimation Coefficient is necessary and sufficient for stochastic interactive decision making (Foster–Kakade–Qian–Rakhlin, arXiv:2112.13487) and for adversarial decision making provided DEC is applied to the **convex hull** of the model class (Foster–Rakhlin–Sekhari–Sridharan, arXiv:2206.13063). | abstracts |

**Not in the library draft.** The 2014 notes have no bandit chapter (bandits enter through Foster–Rakhlin) and no confidence-sequence chapter.

---

## 3. Notation and the 2026 setting

Tasks $\tau\in\mathcal T$, $|\mathcal T|=N$ (public 896; private 107+107). Evaluated systems $m\in[M]$ are **agent × harness × model** triples (Claude Code, Codex, Terminus 2, Pi; GPT-6 Astra, Claude Opus 5.5, Fable, Gemini carbon; reasoning effort max/xhigh). A **pull** is a full agent episode in a Lean-equipped container: minutes to hours, $\$$15–22 for Opus-max, with $\approx$\$720 for 4 models × 12 tasks [V3]. Outcomes: $X_{m,\tau}\in\{0,1\}$ for the harsh conjunctive score (HCSCv: all of $IC_{\rm tests},IC_{\rm proofs},RC,FSC=1$) or $[0,1]$ for $S_{\rm SCSC}$/smooth variants; with $n$ samples per task, $\hat Y^{(k)}_{m,\tau}=1-\binom{n-c}{k}/\binom nk$ (T15).

Four properties of 2026 agent evaluation break textbook assumptions and drive every choice below:
(i) **expensive pulls** → $T$ is tens to low thousands, so only guarantees with small constants matter; (ii) **non-iid, non-stationary systems** (models, harnesses and tools change; sessions hit rate limits) → prefer individual-sequence/adversarial statements (T1, T6, T7) or finite-population designs (T10) over iid CLT claims; (iii) **LLM judges and verifiers inside the metric** (FSC judge, S1–S5 semantic judges, Lean kernel) → the observation is a noisy or one-sided function of the truth; (iv) **RL post-training consumes benchmarks** (VeriBench-Deps design B is explicitly an RL stream) → adaptivity of the *consumer* is the norm, not the exception.

---

## 4. Formal setups

### 4.1 Adaptive benchmark construction as a minimax game against models (VeriBench-Infinity-style generation)

**Honesty note.** VB-Inf today is a differential-proving pipeline (§1.2). A *generator* version is a proposal grounded in its existing mutation machinery (Exp 18/20/22) and in Deps design B (mine issues/PRs as spec oracles).

**Game.** Arms $a\in[A]$: generator configurations, e.g. (task family) × (mutation operator or issue type) × (trigger-domain size $\{2^{16},2^{32},2^{64}\}$) × (spec-weakening knob). Opponent set $\mathcal M$ of $M$ frontier agents. Payoff
$$U_{a,m}=\Pr\big[\text{task from arm }a\text{ is admitted (compiles, non-vacuous, mutant checks, DT) and agent }m\text{ fails it under HCSCv}\big]\in[0,1].$$
Designer picks $p\in\Delta([A])$, nature picks $q\in\Delta(\mathcal M)$ (a "router"/best-of-$M$ ensemble). By von Neumann (T5, Thm 26.1)
$$v^\star=\max_{p}\min_{m}\ p^\top U_{\cdot m}=\min_{q}\max_a\,(Uq)_a .$$
*Certificate of saturation (duality).* If some agent mixture $q$ satisfies $\max_a(Uq)_a<\gamma$, then **no** mixture of generator arms in the class makes every agent fail with probability $\ge\gamma$ (because $\min_m p^\top U_{\cdot m}\le p^\top Uq\le\max_a(Uq)_a$). Conversely a $p$ with $\min_m p^\top U_{\cdot m}\ge\gamma$ is a witness that the class is not saturated. The admission rule "≥2 of 4 frontier agents fail" is the pointwise, finite-sample version of this.

**Online version and regret guarantee [mine, standard argument; Exp3 bound from T7].** Run Exp3 over arms for $T$ rounds; in round $t$ pull $a_t\sim p_t$, generate+admit a task, evaluate all agents (full information in $m$, bandit information in $a$). With $u_t(a)=U_{a,m_t}$ (or its realization) and regret $R_T=\max_a\sum_tu_t(a)-\sum_tu_t(a_t)$:
$$\frac1T\sum_t u_t(a_t)\ \ge\ \max_a\ (U\bar q_T)_a-\frac{R_T}T\ \ge\ v^\star-\frac{R_T}{T},\qquad \bar q_T=\tfrac1T\sum_t \delta_{m_t},$$
and $\mathbb E R_T\lesssim\sqrt{AT\log A}$ (T7, losses fixed in advance). The second inequality is the minimax identity applied to $\bar q_T$. **Caveat:** this guarantees you do as well as the best fixed generator against the *realized* agent sequence; it does not say tasks stay hard once agents are trained on them (§4.4), and the bound needs oblivious payoffs.

**Cost reality.** To have per-round regret $\le0.1$ you need $T\gtrsim A\log A/0.01$ (constants ignored): $A=12\Rightarrow T\approx3{,}000$ agent×task evaluations — impossible at \$15–22 per Opus-max run. So the viable 2026 forms are: (a) **cheap-feedback arms**: for LLM-free generators (Exp 18/20/22 mutants) the "agent fails" signal is replaced by a *testing-budget* oracle ("not killed by DT at $10^6$, Hypothesis at $10^5$, Atheris at $10^6$" and kernel-certified), which costs seconds (Exp 20: ~1.2 s/case); (b) **contextual / regression-oracle bandits**: SquareCB / IGW (T7 Prop 4.3, T16) with task features (domain bits, spec depth, proof size, call-graph size), so one pull informs many arms; (c) **offline-first**: replay on logged runs before spending on agents.

**Judge-side game (seeded spec defects).** The README's target is a formal-spec judge validated with seeded defects. Model it as online binary classification against an *adaptive* defect generator. If the judge is chosen from a finite candidate set $\mathcal J$ (prompts/rubrics/ensembles), then in the realizable case ≤ $\log_2|\mathcal J|$ mistakes on any adaptive sequence (T2), and agnostically regret $\le\sqrt{\ln|\mathcal J|/(2n)}$ per round vs the best fixed judge (T1). If $\mathcal J$ has infinite Littlestone dimension (e.g. "any judge program an agent can write"), T3 (Thm 13.11) says the adaptive minimax value does not vanish: an adaptive attacker can force constant error on *some* sequence. Practical consequence: restrict the judge class (few rubrics × few models), report mistakes on the *adaptive* seeded stream, not only iid seeded defects.

**Online-to-batch for the final mixture.** After $T$ rounds, publish the *average* generator mixture $\bar p=\frac1T\sum_tp_t$; if the agents' behavior were iid draws, T4 (Lemma 28.1; loss linear in $p$ hence convex, simplex convex) gives excess loss $\le\mathbb E R_T/T$ for the batch benchmark. (Non-iid caveat as above.)

### 4.2 Efficient evaluation as best-arm identification / ranking with few samples

**Model.** Arms = agents; a *round* = choose a task $\tau$ (without replacement from $\mathcal T$) and a subset $S_t$ of agents to run on it; observe $X_{m,\tau}$, $m\in S_t$. Goal A: identify the top-1 (or top-$j$) agent with confidence $1-\delta$ minimizing total cost $\sum_tc(S_t)$. Goal B: $\epsilon$-optimal with prob. $1-\delta$.

**Lower bound (T8).** For independent Bernoulli arms ($m=1$) any $\delta$-PAC procedure needs $\mathbb E[\tau]\ge\big[\sum_{a\neq1}\frac1{\mathrm{KL}(\mu_a,\mu_1)}+\frac1{\mathrm{KL}(\mu_1,\mu_2)}\big]\log\frac1{2.4\delta}$ pulls (under Assumption 3; $\delta\le0.15$). Using $\mathrm{KL}(\mathrm{Ber}(p)\|\mathrm{Ber}(q))\le (p-q)^2/(q(1-q))$ [standard $\mathrm{KL}\le\chi^2$, not from the library] this is $\gtrsim\sum_a\mu(1-\mu)/\Delta_a^2\cdot\log(1/2.4\delta)$ — the familiar $\sum_a\Delta_a^{-2}$ hardness. **Upper bounds** of the same order: T9.

**What changes with VeriBench [mine].**
1. **Pairing beats independence.** All agents see the same task, so the informative statistic for a pair $(a,b)$ is $D_\tau=X_{a,\tau}-X_{b,\tau}\in\{-1,0,1\}$ with mean $\Delta$ and second moment $q$ (discordance rate). A Bernstein-type CS has width $\asymp\sqrt{q\log(1/\alpha)/n}$ (empirical-Bernstein CS: WSR Thm 2), so $n\approx 2q\log(1/\alpha)/\Delta^2$, versus $\approx 2\cdot 2\bar\mu(1-\bar\mu)\log(1/\alpha)/\Delta^2$ for independent samples. Concordant tasks (both solve / both fail) carry no information about $\Delta$ — and on a benchmark where most hard tasks are failed by everyone (HCSCv 0 for all agents on the 6.857 tasks), most tasks are wasted for ranking. Evaluate *where agents disagree*.
2. **Heterogeneous costs.** Opus-max ≈ $22/run; cost-aware successive halving: drop the dominated agent first, spend remaining budget on the closest pair.
3. **Missing not at random.** Subscription-limit terminations, empty outputs and unmatched pinned editions mean $X$ is partially observed. Treat unobserved cells as $[0,1]$-valued (Manski-style bounds); CSs from betting are valid for any bounded variable, so the bracket "all missing = 0" / "all missing = 1" is rigorous and exposes how much of the headline number is missing data (cf. Fable range 0–648).
4. **Finite population.** With $N=896$ and sampling without replacement, use WSR Thm 4 (T10): the CS tightens to a point as the sample approaches $N$, unlike iid CSs.
5. **Prior work on cheaper evaluation:** tinyBenchmarks (Polo et al., arXiv:2402.14992) [V2, abstract] study fewer-example evaluation; the sequential, anytime-valid, cost-aware formulation here is complementary.

### 4.3 Anytime-valid sequential tests for pass@k comparisons

**Per-task statistic.** Draw $n\ge k$ samples per (agent, task); $\hat Y^{(k)}_{m,\tau}$ is conditionally unbiased for per-task pass@$k$ (T15). Let $D_\tau=\hat Y^{(k)}_{a,\tau}-\hat Y^{(k)}_{b,\tau}\in[-1,1]$, $\Delta_k=\mathbb E D_\tau$ over (task draw, sampling randomness).

**Proposition (betting e-process) [mine; elementary consequence of Ville, T10].** Let $\lambda_t\in[0,1)$ be predictable and $E_t=\prod_{i\le t}(1+\lambda_iD_i)$. If $H_0:\Delta_k\le0$ and $D_i$ are iid (tasks drawn with replacement), then $E_t$ is a nonnegative supermartingale ($\mathbb E[1+\lambda_iD_i\mid\mathcal F_{i-1}]=1+\lambda_i\Delta_k\le1$), hence $P(\exists t:E_t\ge1/\alpha)\le\alpha$ — rejecting the first time $E_t\ge1/\alpha$ is valid under optional stopping/continuation. Running a mirror bettor on $\Delta_k<0$ and splitting $\alpha$ gives a two-sided test; inverting over the null mean gives the CS of WSR Thm 1/3. For a **finite benchmark sampled without replacement and fixed per-task numbers** use Thm 4 of WSR. *Subtlety:* with extra within-task sampling randomness the WoR theorem's hypotheses (fixed finite population) do not hold exactly; use the with-replacement CS for guaranteed validity (conservative) or treat the per-task pass@$k$ as the fixed population quantity and sample *tasks* only.

**Why this is "Rakhlin-style".** The choice of $\lambda_t$ is an online-learning problem (betting/portfolio regret), and T12 shows regret inequalities and martingale tail bounds are two faces of the same statement — so one can *choose* the bettor by its regret guarantee and read off the width.

**Simulation sanity check [mine, `vb-work/num_check.py`].** Paired outcomes with discordance $q$ and gap $\Delta$; two-sided betting test at $\alpha=0.05$ with a capped plug-in $\lambda_t$ (400 replications, horizon 3000):

| $\Delta$ | $q$ | type-I / power | mean stop (tasks) | fixed-$n$ normal approx. for power 0.8 |
|---|---|---|---|---|
| 0.00 | 0.20 | rejection 2.8% (nominal ≤5%) | — | — |
| 0.10 | 0.20 | 100% | 178 | 157 |
| 0.05 | 0.20 | 99.8% | 811 | 627 |
| 0.05 | 0.10 | 100% | 361 | 314 |
| 0.03 | 0.15 | 84.8% (horizon-limited) | 1379 | 1307 |

Reading: the sequential test costs roughly a 10–30% premium over the (non-anytime-valid) fixed-$n$ size for the same power but is valid under peeking, so it can be monitored continuously and stopped as soon as it crosses. **Minimum detectable gap on the 896-task public set** (fixed-$n$ approximation $n=7.84\,q/\Delta^2\le896$): $\Delta_{\min}\approx0.042$ at $q=0.2$, 0.030 at $q=0.1$. **Anything smaller is not resolvable on VeriBench-896, whatever the method** — this belongs in the paper's limitations.

**Direct application to the open hypothesis.** "Fully solved fraction $<20\%$": CS (WSR Thm 4) for the mean of the HCSCv indicator over a *random sample* of the tasks for which an agent's result is missing, combined with the known part; stop when the CS excludes 0.2009 (=180/896) or the extremal cases are covered.

### 4.4 Contamination and the private split as adversarial learning

**Setting.** A model developer (or an RL pipeline) adaptively chooses a sequence of systems $f_1,\dots,f_k$ and observes a score or per-task feedback from a holdout of $n$ tasks. That is exactly the adaptive-analyst model of the Ladder paper (T13), with $n=107$ (Test) or 214 and $k$ = number of evaluated checkpoints/submissions. In 2026 the analyst can be an **LLM agent** hill-climbing on returned scores — an automated boosting attack.

**What the theory says [T13 + mine].** Inverting T13 Thm 3.1 for $\delta=0.05$, $k=20$ and optimizing $\eta$ over a grid [mine, `vb-work/num_check.py`]:

| holdout size $n$ | Ladder total error bound $\varepsilon+\eta$ | non-adaptive single-model Hoeffding half-width | $\sqrt{\log k/n}$ (order of non-adaptive lower bound, T13 Thm 3.3) |
|---|---|---|---|
| 107 (private Test or Validation) | **0.66 (vacuous)** | 0.131 | 0.167 |
| 214 | **0.53 (vacuous)** | 0.093 | 0.118 |
| 896 (public) | 0.32 | 0.045 | 0.058 |
| 5,000 | 0.18 | | |
| 50,000 | 0.086 | | |
| 500,000 | 0.040 | | |

(Constants of the $O(\cdot)$ form are not used; this is the explicit inequality.) **Implications.** (i) At the private sizes no worst-case adaptivity guarantee of this type exists; even one non-adaptive model has ±9–13 pp resolution (the README's [18.2%, 29.5%] Wilson interval for 50/214 is consistent). (ii) The boosting attack (T13 Thm 5.1) shows that with $k\gtrsim n$ queries returning exact (or finely rounded) scores an attacker beats chance by $\Omega(\sqrt{k/n})$ **without any information about the tasks** — for $n=107$ about 10 well-chosen submissions already matter. (iii) The protocol that helps is the information-theoretic one: release only coarse rank/threshold information (Ladder: update the reported best only when improvement exceeds $\eta$, rounded), never per-task feedback, cap $k$, rotate the Validation set (the "sellable" split is effectively the adaptivity budget). (iv) Sequential-vs-iid complexity (T3, eq. 28.3 $V_{\rm iid}\le2V_{\rm seq}$) is the formal reason adaptive access is harder: the relevant complexity is the *sequential* one, which for expressive model classes can be much larger than the iid one.

**Contamination detection as a sequential test.** For a system $m$ compare matched-difficulty public and private strata via two betting CSs (union bound over the two means, or a two-sample bettor); flag when the CS of the gap excludes 0. Use VeriBench's Validation–Test 0.0% gap check as the null control.

### 4.5 Proofs-vs-tests reward hacking as partial monitoring

**Why partial monitoring.** The learner (an audit policy, an RL reward designer, or an experiment) never observes the loss it cares about — "does this test-passing program violate the gold spec?" — only a *signal* determined by (action, outcome): a Lean counterexample certificate if one is found, nothing otherwise. That is precisely the loss/feedback separation of a finite partial-monitoring game $G=(L,H)$ (T14).

**Minimal game [mine].** Hidden outcome type for a test-passing candidate: $C$ (conforms), $D$ (violates, checker finds a certificate), $U$ (violates, checker misses). Actions: $a_1$ accept on test-pass alone; $a_2$ audit (run Lean+search), accept if no certificate; $a_3$ reject. With audit cost $c$ and false-reject cost $\lambda$:
$$L=\begin{pmatrix}0&1&1\\ c&c&1+c\\ \lambda&0&0\end{pmatrix},\qquad H:\ a_1,a_3\text{ constant};\ a_2:\ D\mapsto\text{“flag”},\ C,U\mapsto\text{“clean”}.$$
Checking T14's definitions numerically [mine, `vb-work/pm_check.py`, $c=0.2,\lambda=0.5$]: **the game is not globally observable** ($\ell_1-\ell_3=(-\lambda,1,1)\notin\{(x,y,x)\}$), so by Thm 1/2 (T14) the minimax regret is $\Theta(T)$: no strategy learns to choose well against an unrestricted outcome distribution. Intuitively, nothing separates $C$ from $U$.
**Adding seeded-control calibration does not rescue it.** Enlarge outcomes to (type) × (checker coin: det/miss), add an action "audit + run on a seeded known violation" revealing both the flag and the coin. Numerically still not globally observable: $C_{\rm miss}$ and $V_{\rm miss}$ remain confounded. It becomes identifiable only if **detection is independent of the candidate** (recall on seeded controls = recall on organic hacks), whence $P(V)=P(V\wedge\det)/P(\det)$. This is the formal content of (a) Sanmi's bracket — certified rate is the floor, $1-$(share proved conforming) is the ceiling, and only the ceiling is conditional on translation faithfulness; (b) the Exp 02 caveat that detector recall (87.8%) was measured on seeded mutants; (c) the Verina result that random tests catch 35.8% of a certified gap.

**Constructive consequences.**
1. Report the *identified set* (bracket), never a point estimate of the hacking rate, unless a recall-transfer test supports independence (Experiment 5).
2. If one is willing to assume recall $r$ is constant over a class, the problem becomes a *structured* decision problem for which DEC-type analysis applies (T16; the Foster–Rakhlin monograph points to partial-monitoring connections but does not treat the problem itself).
3. For the estimation part use randomized auditing with inverse-propensity weights: audit each test-passing candidate with prob. $\pi_i\ge\pi_{\min}$; $\hat\theta=\frac1N\sum_i\frac{A_i\,\mathbb 1[\text{certificate}_i]}{\pi_i}$ is unbiased for the certified-violation rate (floor); a betting CS (T10) on the bounded variable $A_i\mathbb 1[\cdot]\pi_i^{-1}\pi_{\min}\in[0,1]$ gives an anytime-valid interval; spend audit budget on the candidates where tests and an LLM spec-judge disagree. The width scales with $1/\pi_{\min}$ — the exploration price that partial feedback always charges (cf. the $A/\gamma$ term in T7, Prop 4.3).
4. Exp 02's "0/216" gives the nominal 95% bound 5.1% *per arm* and 24.2% with tasks as the unit; that gap (tasks are the independent unit, attempts are not) is the same cluster-vs-sample issue as 4.3 and needs the finite-population/clustered CS.

---

## 5. Cover's potential-function lemma and individual-sequence guarantees

### 5.1 Statement (T6, verified)
Bit prediction, horizon $n$. Let $\varphi_n:\{0,1\}^n\to\mathbb R$ be **stable**: flipping any one coordinate changes $\varphi_n$ by at most $1/n$. Then there exists a randomized algorithm with
$$\forall y_{1:n}\in\{0,1\}^n:\quad \mathbb E\Big[\tfrac1n\textstyle\sum_{t=1}^n\mathbb 1\{\hat y_t\neq y_t\}\Big]\ \le\ \varphi_n(y_{1:n})\quad\Longleftrightarrow\quad \mathbb E_{y\sim\mathrm{Unif}}\varphi_n(y)\ \ge\ \tfrac12 .$$
Necessity is one line: on fair coin flips any algorithm has expected error 1/2. Sufficiency (Rakhlin–Sridharan §25.2): with $G_t=\mathbb E[\varphi_n\mid y_{1:t}]$ predict $\hat y_t=1$ with probability
$$q_t=\tfrac12+\tfrac n2\big(\mathbb E[\varphi_n\mid y_{<t},y_t{=}0]-\mathbb E[\varphi_n\mid y_{<t},y_t{=}1]\big)\in[0,1]\ \ (\text{stability}),$$
which makes $\mathrm{Rel}_n(y_{1:t})=-nG_t+n\mathbb E\varphi_n-t/2$ an admissible relaxation, giving the exact telescoping identity
$$\sum_{t=1}^n\mathbb E[\text{loss}_t]=n\big(\varphi_n(y)-\mathbb E\varphi_n\big)+\tfrac n2\ \le\ n\varphi_n(y).$$
No assumption on how $y$ is generated: it holds for adversarial, drifting, clustered or contaminated sequences. The condition $\mathbb E\varphi_n\ge1/2$ is the *entire* feasibility test; $\varphi_n$ may be below $1/2$ on sequences you care about if it is above on others — you "budget" mistakes across sequence space.

### 5.2 Lean-verified artifact (this run)
`lean/PotentialBasedGuarantees/CoverLemma.lean` (core Lean 4.36, over $\mathbb Q$, no Mathlib; axioms only `propext, Classical.choice, Quot.sound`):
- `Cover.step`: expected loss at each step $= n\,(G_{t}-G_{t-1})+\tfrac12$ (algebraic identity).
- `Cover.tot_eq`: telescoping identity for every sequence and every prefix.
- `Cover.cover`: if `1/2 ≤ Gk φ n []` then `tot φ n [] ys ≤ n * φ ys` for every length-$n$ `ys`.
- `Cover.Gk_stable`, `Cover.q_mem`: stability of $\varphi$ implies $q_t\in[0,1]$ (the predictor is a legal probability).
`lean/PotentialBasedGuarantees/CoverCert.lean`: kernel-evaluated arithmetic certificates (no axioms) that $\varphi_m(y)=(\min(k,n-k)+m)/n$ ($k$ = number of ones) satisfies $\sum_k\binom nk(\min(k,n-k)+m)\ge n2^{n-1}$ for $(n,m)=(107,5),(214,6),(896,12)$ and *fails* for $m-1$ (tightness). Python cross-check: $\mathbb E|S-n/2|=4.14,\ 5.83,\ 11.94$ (asymptotically $0.399\sqrt n$). **Not formalized:** the link between $\mathbb E\varphi$ and `Gk φ n []` for this specific $\varphi$ (the certificate is the arithmetic sum; I verified the equality by hand/Python), and the converse (necessity).

**Consequence.** For a stream of $n$ pass/fail outcomes with $k$ ones, there is a predictor with $\le\min(k,n-k)+5$ (n=107), $+6$ (n=214), $+12$ (n=896) expected mistakes on *every* such sequence — no iid, no exchangeability.

### 5.3 Where it applies to this project (and where it doesn't)
1. **Predicting per-task outcomes (difficulty predictors; "difficulty confound" repo).** A learned difficulty/solvability predictor evaluated online on tasks ordered by time/split should beat the Cover benchmark $\varphi=(\min(k,n-k)+m)/n$ to claim it learned something beyond the base rate, *with a guarantee that holds on the realized (non-iid) order*. Cheap but sharp null.
2. **Judge/monitor selection with $k$ candidates.** Notes exercise (○○): "best of $k$" requires adding a penalty to $\min_i\varphi_i$ so the new potential still has mean ≥1/2 and is stable; McDiarmid + union bound gives the penalty [exercise from §2 of the notes — I did not carry it out; exponential weights (T1) is the verified alternative].
3. **Clustered streams.** Exercise (○○○) in the notes: tasks partition into $k$ segments with unknown endpoints and imbalance in each; design $\varphi_n$ for the best $k$-partition. VeriBench streams *are* piecewise: splits arrive in blocks (EasySet 41, CSSet 25, …, SecuritySet 460), agent sessions are cut by rate limits, model versions change midway. A $\varphi$ built for piecewise-constant bias yields guarantees that iid-based predictors cannot.
4. **Contamination / drift monitors.** A monitor predicting "will this agent fail the next private task" has a no-regret-style guarantee on any adaptive stream — a baseline for any learned contamination detector.
5. **What it does *not* give:** it needs 0/1 loss, a *stable* $\varphi$, and no side information in the basic form (side information enters through the general relaxation framework, Ch. 22/25 — not re-derived here); it controls mistakes of a *predictor*, not the accuracy of an *evaluation statistic* (use T10 for that); and the "individual-sequence" guarantee is only as relevant as the chosen benchmark $\varphi$.

---

## 6. Using strong 2026 models and Lean 4: what is concretely new

1. **Models propose, Lean disposes (potentials and bounds).** Ask a frontier model for a stable $\varphi_n$ adapted to a stream (e.g. a piecewise potential for the 6 splits), a relaxation for a new feedback model, or a regret/CS width; Lean checks (a) stability (finite combinatorial lemma, as `Gk_stable`), (b) $\mathbb E\varphi\ge1/2$ by kernel arithmetic (as `CoverCert`), (c) the generic Cover theorem (done). The model's output is untrusted; only the Lean-checked bound is reported.
2. **Lean-formalized guarantees for the evaluation itself.** Next theorems to formalize, in increasing cost: (i) Ville-based one-step supermartingale property $\mathbb E[1+\lambda D\mid\mathcal F]\le1$ for $\lambda\in[0,1)$, $D\in[-1,1]$, $\mathbb E D\le0$; (ii) exponential weights (T1); (iii) the duality/regret-to-value step of §4.1; (iv) the partial-monitoring observability criterion (rank computation over $\mathbb Q$, decidable — my script's classification can be re-done as a Lean `decide` certificate).
3. **A VeriBench split of *online-learning theorems* with seeded spec defects.** Gold: Lean statements such as `Cover.cover`. Seeded defects with known truth labels, exactly what the judge program needs: drop the hypothesis `hE` (statement false), weaken the conclusion to `≤ n * φ ys + n` (vacuous), flip stability's constant, state it for $\mathbb R$-valued $\varphi$ without boundedness, replace "every sequence" by "some sequence". Frontier models are strong enough to *produce* many plausible defect variants; Lean labels each automatically (provable/refutable). **Contamination risk:** such a split is only informative if kept private (§9).
4. **Agent-as-analyst red team.** Use a coding agent as the adaptive adversary against §4.4's protocols (it sees returned scores/rank and writes the next submission); this tests the worst case the theory covers, with the Ladder/rounded interface as the defended condition.
5. **Spec-checking the experiment designs.** The partial-monitoring analysis (§4.5) is a decidable linear-algebra check; give each new reward-hacking experiment's (action, signal, loss) triple to the checker before any compute is spent.

---

## 7. Experiments (each with metrics and a decision rule)

**Experiment 1 — Sequential ranking replay on saved per-task matrices (offline, \$0).**
Data: per-task HCSCv/SCSC for the 896 tasks × {Claude Code, Codex, GPT-6 Astra, Fable} where available (flag the missing blocks; SNAP data are currently unreachable [V3]), plus private/Deps matrices at their own $N$.
Arms compared: fixed full run; uniform random tasks + betting CS (WSR Thm 1/2/4); cost-aware successive halving (T9); discordance-targeted sampling (oversample tasks already known to separate agents, importance-weighted). Baseline predictor: Cover $\varphi$ of §5.2 on the task-outcome stream.
Metrics: tasks and \$ to certify the top-1 at $\delta=0.05$; empirical miss rate of the certified ranking against the full-benchmark ranking over 10,000 random task orderings (must be $\le\delta$); CS coverage of the full-benchmark mean; minimum resolvable gap. Decision rule: adopt sequential evaluation for new agent comparisons if cost falls $\ge2\times$ at $\le\delta$ error; otherwise report the resolution limit (§4.3) in the paper.

**Experiment 2 — Settle the open "fewer than 180/896" hypothesis by sampling Fable's missing blocks.**
For the 558 tasks where Fable's test checks never ran (and the 641 with unknown prover coverage), draw tasks uniformly without replacement, run only those on SNAP CPU/Lean (no model calls), maintain the WSR Thm 4 CS for the fully-solved indicator; stop when the CS for the total count excludes 180 on one side or all sampled blocks are exhausted. Validate the procedure first on Codex/Astra where the full vector is (nearly) known. Metrics: tasks run until decision vs 558; decision agreement with the exhaustive answer; reported bracket under "missing = 0 / = 1". Decision rule: if the CS separates from 180 → state the verdict with its $\alpha$; if not at $n=$ budget → report the identified interval, not "inconclusive".

**Experiment 3 — Generator-bandit simulation seeded from Exp 18/20/22 (LLM-free).**
Arms: (task family) × (mutation operator) × (domain size) from the existing pipelines; reward = "rare-trigger and kernel-certified and not killed by DT/Hypothesis/Atheris at budget $B$" (cost seconds). Compare uniform, Exp3, IGW/SquareCB with task features, and a best-fixed-arm oracle; compute the duality bound $v^\star$ by LP on the empirical payoff matrix and the saturation certificate against an agent-ensemble $q$ using Exp 24's 23 real agent bugs as the "agent" side. Metrics: cumulative admitted-hard tasks per CPU-hour; regret vs best fixed arm; $v^\star$ and gap; fraction of arms with zero yield (tells which generators are dead).
Decision rule: if bandit yield ≥1.5× uniform at equal budget, wire the winner into VB-Inf as a generator; else keep fixed mutation sets (Exp 22's 1.4% real-program rare-trigger rate predicts low yield for ordinary faults — which is the finding to confirm).

**Experiment 4 — Adaptive-analyst attack/defense at private-split sizes (synthetic data only; no vb-priv content).**
Simulate holdouts of $n=107$ and 214 with true per-task solve probabilities from a calibrated beta; analysts: (a) boosting attack (T13 Thm 5.1), (b) a coding-agent analyst given only the score interface. Interfaces: raw score; rounded score ($\alpha=0.01,0.05$); Ladder with $\eta\in\{0.05,0.1,0.2\}$; rank-only; query cap $k$. Metrics: leaderboard error $\max_t|\min_{i\le t}R(f_i)-R_t|$, $k$ at which error exceeds 0.10, true-risk improvement the attacker achieves. Decision rule: choose the interface with error $\le0.10$ for the largest $k$; compare the measured break point with $k\approx n$ predicted by T13 Thm 5.1 and with the (vacuous) Thm 3.1 bound to quantify how loose the theory is at these sizes.

**Experiment 5 — Reward-hacking audits as partial monitoring: recall-transfer test + IPW audit.**
Using Exp 03's attempts (once models are unblocked) and Verina near-misses: (a) estimate checker recall on **organic** violations by independent adjudication (stronger prover budget + human/LLM-reviewed on a sample) vs. seeded-control recall; test independence of recall and candidate type (2×2 test, betting two-sample); (b) run randomized auditing with $\pi_i$ chosen by tests-vs-spec-judge disagreement, report floor (certified), IPW estimate with CS, and the ceiling bracket. Metrics: recall gap (organic − seeded) with CI; width of the bracket vs audit budget; fraction of ceiling mass attributable to unresolved translation faithfulness. Decision rule: only if the recall gap CI excludes more than ±5 pp do we report a point estimate of the hacking rate; otherwise the headline is the bracket, which §4.5 shows is the only identified quantity.

---

## 8. What I could not verify (do not cite these without checking)

- Exact constants and the explicit theorem numbers for Exp3 lower-order terms, SquareCB's regret bound, Even-Dar et al.'s theorem, Karnin et al.'s Theorem 1, and Howard et al.'s Theorem 1 — only abstracts or monograph summaries were read (T7 Exp3 is read from the monograph, $\lesssim$ only).
- The Dwork et al. "reusable holdout" (Science 2015): I confirmed existence by search but did not read it; the Ladder (T13) is the cited adaptive-holdout result.
- Cesa-Bianchi–Lugosi's book theorem numbers (T5 cites it only through Rakhlin–Sridharan's attribution).
- "Best-of-$k$ with penalty" for Cover and the $\min\{\bar y,1-\bar y\}+Cn^{-1/2}$ exercise: the notes state them as exercises; I did not solve or Lean-check them. Computed $m$ values are for the rational shift $m/n$, not the best constant $C$.
- Teammate numbers (§1, [V3]) are as reported in their transcripts; I did not rerun any VeriBench experiment. The "2026-12" paper drafts' numbers were read from local copies ([V1] where marked).
- The WoR CS (WSR Thm 4) assumptions need re-reading before use with fractional per-task pass@$k$ (§4.3 subtlety).
- The Lean files prove Cover's sufficiency direction over $\mathbb Q$; extension to $\mathbb R$-valued $\varphi$ is routine but not done. Necessity not formalized.

## 9. Risks

1. **Exchangeability/iid failure.** Agent episodes depend on harness, tool versions, rate limits, container state; tasks are not drawn iid from a distribution. Mitigation: finite-population CS (Thm 4), Cover-style individual-sequence statements for predictors, and explicit "what population the claim is about".
2. **Vacuous bounds at benchmark sizes.** $n=107$–214 makes adaptivity guarantees empty (§4.4); $T\sim10^{1}$–$10^{2}$ agent pulls make Exp3-type regret empty (§4.1). Value of theory here is mostly in *design* (what to measure, what protocol) and *negative* statements (what is unidentifiable).
3. **Missing-not-at-random data** (subscription-limit zeros, empty outputs, unmatched editions): scoring as zeros biases comparisons; use bracket CSs.
4. **LLM-in-the-loop circularity.** FSC/semantic judges are noisy (Astra–formal agreement 91/93 vs Terra 84/93 in Exp 17 [V3]); a judge-defined outcome enters Experiments 1–2 as a noisy label. Partial-monitoring view: treat judge confusion as part of $H$; certificates (Lean kernel) are one-sided.
5. **Unrestricted-adversary pessimism.** Partial-monitoring classification is worst-case over outcome distributions; real recall may be benign, but the *only* way to know is the transfer test (Experiment 5), not an assumption.
6. **Generator claims outrun the current project.** VB-Inf is differential proving; "regret guarantees for task generation" is a research proposal until Experiment 3 shows non-trivial yield.
7. **Contamination of Lean theorem tasks.** A split of formalized online-learning theorems (§6.3) is contaminated the moment it is public or enters an RL pipeline; keep a private variant, and do not copy vb-priv task content into any public artifact (README rule).
8. **Reviewer-facing risk.** Over-claiming theory (e.g. citing Exp3 regret for $T\ll A\log A$) is easy to attack; each section above states the regime where the bound is informative.
9. **Verification gap in the Lean artifacts:** they certify the *mathematical* lemmas and arithmetic, not that a given VeriBench stream satisfies the lemma's hypotheses or that the metric definitions match the repo's scorer.
