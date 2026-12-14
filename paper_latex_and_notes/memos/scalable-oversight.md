# Sublinear Algorithms for Scalable Oversight for 2026 LLM agents, seen through Rakhlin-style online learning

**For:** Brando Miranda · **Project:** `brando90/sublinear-scalable-oversight` · **Written:** Mon Dec 14, 2026 (America/Los_Angeles)
**Revision 2** (Mon Dec 14, 2026, ~9:25 AM PT) adds three things Brando asked for later:
1. The memo is now framed for **2026 LLMs and agents**: long-horizon, tool-using agents; RL post-training; LLM judges; verifiers (§0.5).
2. It uses the fact that current models are strong at math and Lean 4. Models can propose audit bounds that Lean checks, and auto-formalize the assumption ladder (§2.6, plus a ladder column in §5).
3. There is a new section on **Cover's 1965 potential-function lemma**, individual-sequence guarantees, and where they apply to oversight (§2.5).

The earlier version is kept as `scalable-oversight.v1.bak.md`. While revising I also fixed ten broken cross-references, where a section sign had been turned into a backtick.

**Status of this note:** research memo, nothing has been run for it. Every theorem marked **[cited]** was checked against the source text listed in §7. Anything marked **[derived here]** is a short elementary argument written for this memo; it still needs a proof in Lean or on paper before it goes into a paper.

---

## 0. TL;DR

1. **Sampling gives real confidence for *rate* claims and no guarantee for *existence* claims.** With an ideal judge, $q=\lceil \ln(1/\delta)/\varepsilon\rceil$ uniform samples certify "defect rate $<\varepsilon$" at confidence $1-\delta$, independent of $N$. With $B$ planted defects, though, *every* $q$-query auditor, adaptive or not, has worst-case miss probability at least $\binom{N-B}{q}/\binom{N}{q}\ge 1-qB/N$. Uniform sampling without replacement achieves exactly this value, so it is the **minimax-optimal** audit against an agent that places defects knowing the audit policy (§2.3). One subtle spec bug among $N$ ($B=1$) costs $\Omega(N)$ queries. That matches the repo's Regime A/B split and `single_bug_linear_lower_bound`.
2. **A noisy two-sided judge turns $1/\varepsilon$ into $1/\varepsilon^2$.** It also turns "property testing" into **tolerant testing** (Parnas–Ron–Rubinfeld). The constant that matters is the signal gap $s-\alpha$, and a blind spot ($s_c=\alpha$) cannot be detected *at any* $q$ by that judge alone. The repo's Lean v2 bound is Chebyshev ($\propto 1/\delta$). A Hoeffding/Chernoff version ($\propto \ln(1/\delta)$) is the obvious next Lean target.
3. **The online-learning toolkit addresses the three gaps that Exp 02's Differential Testing (DT) exposed:**
   (i) *A5 two-sided noise:* use anytime-valid sequential tests (testing by betting with Ville's inequality, and Waudby-Smith–Ramdas confidence sequences, which also cover sampling **without replacement**). These stop early, stay valid under optional stopping, and parallelize in a few batches.
   (ii) *A4 blind spots:* use **prediction-powered inference (PPI)**. The LLM judge scores all $N$ items and a human labels a sublinear sample. The confidence interval is valid whatever the judge's quality, and it is tighter when the judge is good.
   (iii) *A6 correlated judges:* with pairwise error correlation $\rho$, $K$ judges are worth only $K/(1+(K-1)\rho)\le 1/\rho$ independent judges. At the measured $\rho\in[0.70,0.91]$ that is $\le 1.43$ judges. So an ensemble does not replace a human or Lean gold oracle.
4. **Adversarial agents call for game-theoretic audits.** Within one episode, randomized uniform audits are minimax. Across episodes, treat "which audit strategy or category to spend budget on" as an adversarial bandit (Exp3, $\tilde O(\sqrt{AT\log A})$ regret), and treat "which judge to trust" as experts with label-efficient feedback. The Foster–Rakhlin Decision–Estimation Coefficient (DEC) lower bound tells you when adaptive auditing *cannot* beat simple sampling.
5. **Sparse critical defects ($B=1$) need interaction, not more sampling.** Interactive proofs of proximity (Rothblum–Vadhan–Wigderson: sublinear verifiers with a prover, plus an explicit **rounds-vs-queries trade-off**) and doubly-efficient debate (Brown-Cohen–Irving–Piliouras: $O(1)$ human-oracle queries) are the theoretical bridge from Rubinfeld's property testing to scalable oversight.
6. **DT can make the Lean assumptions honest,** with a clean recipe. Lean proves "if the parameters are in region $R$, then guarantee $G$". A statistically valid DT procedure certifies "the parameters are in $R$" with probability $\ge 1-\delta_{\rm DT}$. A union bound then gives $G$ with probability $\ge 1-\delta-\delta_{\rm DT}$. DT can falsify an assumption but never prove it, and it has to be re-run under distribution shift (use anytime-valid monitors).
7. **2026 framing (§0.5).** The units to audit are agent-written *specs* and *trajectories*, not proofs, which Lean already checks. The cheap oracles are LLM judges, reward models, and execution or Lean verifiers. RL post-training against those signals makes the adversarial model the default. Models that are strong at math and Lean 4 can propose and formalize the bounds, with the kernel as the trust anchor (§2.6).
8. **Cover's 1965 lemma (§2.5).** For a stable (bounded-difference) potential $\phi$ on the hypercube, a randomized strategy has expected mistake rate $\le\phi(y)$ on **every** sequence iff $\mathbb E\phi\ge1/2$ under coin flips. The strategy predicts toward the label with the higher potential when the future is filled with random coin flips, which equalizes the adversary's choices. This gives individual-sequence guarantees with no stochastic assumption. For oversight, they apply to predicting defects in an adversarial or RL-driven agent stream, to aggregating audit heuristics with per-sequence guarantees, and to reading uniform random auditing as an equalizer audit.

---

## 0.5 Framing: 2026 LLMs and agents [derived here: a design framing, not a theorem]

The audit units, oracles and adversaries in this memo are the ones that 2026 agent stacks actually produce and use:

| Object in the theory | 2026 instantiation |
|---|---|
| Units $x_1,\dots,x_N$ | specs, theorem statements, Lean files, interface contracts; or steps of a long-horizon, tool-using trajectory (tool calls, file edits, intermediate plans, sub-agent handoffs) |
| The agent | a frontier LLM running a multi-step agent loop, often post-trained with RL against verifiable rewards (RLVR) or judge rewards |
| Cheap oracle on all $N$ units | an LLM judge (often the same model family as the agent), a reward model, a unit-test or execution verifier, Lean kernel checks of *proofs*, linters, static checks |
| Expensive gold oracle on $n\ll N$ units | human reviewers; Lean-constructed mutation probes whose defects are known by construction (CINT10-style) |
| Adversary | an agent that optimizes against the audit or reward signal during RL, or one that reacts to the oversight policy in deployment |

Three facts about this setting drive the theory choices below.
1. **Verifiers are cheap but partial.** Lean checks that a proof proves its stated theorem, but not that the theorem or spec says what a human meant. This is the repo's $P$-vs-$C$ split. Tests and execution verifiers likewise check behaviour, not intent. So the objects that need oversight are **specs and intent**, not proofs. Spec oversight is where sublinear sampling, judges, and interaction apply.
2. **RL post-training makes the adversarial model the default, not a worst case.** An agent trained to maximize a judge or test reward is trained to find inputs where the reward signal is wrong. That is the planting adversary of §2.3 and rung L7.
   - The same pressure acts *across* training steps. The sequence of reward-hacking attempts is non-stationary and adapts to the monitor.
   - This is why individual-sequence guarantees (§2.5, Cover) and anytime-valid monitors (§2.2) fit better than i.i.d. guarantees.
3. **Models can now write and check math.** Frontier models do competition math and write Lean 4. So the formalization itself can be partly automated, with the Lean kernel as the trust anchor: models propose bounds and formalizations, and Lean accepts or rejects them (§2.6).
   - This changes the *cost* of climbing the assumption ladder, not its logic.
   - It also adds a new oversight target: the model-written *statements* of assumptions. These fall under spec coverage $C$, exactly like any other spec.

---

## 1. Where the project stands (as of Dec 14, 2026)

Sources: the repo README and experiment files on `main` (read through the GitHub connector), and the teammate bot "Sublinear Algorithms for Scalable Oversight (AGI)" (transcript read, id `5b41ff9e-…`).

- **Repo:** https://github.com/brando90/sublinear-scalable-oversight (public, Apache-2.0, created Dec 14, 2026). It follows "experiments > branches" with numbered experiment folders on `main`.
- **Scope (from the README):** Lean proofs ($P$) need no oversight, because the kernel checks them. **Specifications/theorem statements/unproven claims ($C$) do.** The question is whether a human or LLM judge can gain confidence that an agent's $N$ formal specs match intent while examining $o(N)$ of them. This comes from the Proof-Completion vs. Specification-Coverage separation in the Dec 10, 2026 defense.
- **Experiment 01** (`experiments/01_rubinfeld_sublinear_oversight_taxonomy_and_pilot_start_14Dec2026/`):
  - Ingested 42/42 Rubinfeld course files (MIT 6.5240 F26, TAU F14, MIT 6.896 S07) into a 10-family map (`paper_latex_and_notes/rubinfeld_sublinear_oversight_map.md`).
  - Highlighted TAU F14 Lec. 12, "Testing approximate correctness of delegated computations", as the closest ancestor.
  - Lean 4 v4.36.0, `lean/SublinearOversight/Core.lean`, 12/12 declarations, no `sorry`:
    - `sublinear_noisy_audit_bound`: miss $\le 2^{-t}$ for $q=tm$ when $DN\le m\,sB$
    - `single_bug_linear_lower_bound`: $B=1$, $q\le N/2$ gives miss $\ge 1/2$
    - `error_amplification_restores_sublinear`
    - `blind_spot_zero_detection`
    - `noisy_judge_strictly_higher_miss`
  - DT assumption registry A1–A6 (`dt_assumption_registry.md`).
- **Experiment 02** (zero-spend DT on frozen data: `CINT10`, `TTJ28`, `VB200`):
  - **A2 (defect density) supported.** In VB200, "refuted" outputs are sparse (0.78–2.35%) and "non-proved" outputs are dense (49–59%).
  - **A4 (constant sensitivity) falsified.** Per-class sensitivity for BUG is 8.1% (Astra) and 14.7% (Opus), while VAC is 100%.
  - **A5 (zero FPR) falsified.** $\hat\alpha$ is 1.0–4.2%, which gives a 61–98% one-strike false-reject rate at $q=91$.
  - **A6 (independent judges) falsified.** Cross-family residual correlation is 0.70–0.91.
  - **Lean v2:** `lean/SublinearOversight/TwoSided.lean`, 14/14 declarations. It proves a two-sided midpoint-threshold auditor whose false-reject and false-accept probabilities are both $\le D^2/(q(a_1-a_0)^2)$ (Chebyshev, independent of $N$). It also proves `one_strike_false_reject_blowup`.
  - **Open items listed by the repo:** correlated judges (A6), non-stationarity, Regime-B error amplification (Exp 03), and Parnas–Ron local-ball cost (Exp 04).
- **Related repos (GitHub search, user `brando90`):**
  - `provable-reward-hacking-tests-vs-proofs` (private)
  - `trustworthy-theorem-judges` (source of TTJ28)
  - `corr-vs-ce-llm-judges-need-proper-scores-evals`
  - `cert-judge` (private)
  - `judge-and-gold-free-eval`
  - `no-gold-ref-judge` (private)
  - `veribench` (private; source of VB200)
  - `tvdmi-judge-asymptotics`
- **Rakhlin library:** the local mirror of the online-learning course notes (not committed to this public repository; see `paper_latex_and_notes/course_notes_references.md`) had only MIT 9.520 Fall 2018 class PDFs and no `INDEX.md` when the first version was written. By revision 2 it also held Rakhlin-Sridharan notes, Foster-Rakhlin, the Rakhlin-Sridharan 2016 tutorial (the Cover exposition used in §2.5), and Rubinfeld 6.5240 F24/F26 material. There is still no `INDEX.md`. I fetched the primary sources myself into a local working folder: Rakhlin-Sridharan notes, Foster-Rakhlin arXiv:2312.16730, Brown-Cohen et al. arXiv:2311.14125, and Angelopoulos et al. arXiv:2301.09633, each as PDF plus `pdftotext`.

---

## 2. Formal problem setups

**2026 reading (§0.5).** "The agent" below is a 2026 frontier LLM agent, often RL post-trained. The cheap judge $J$ is typically an LLM judge or a reward model. The gold oracle is a human or a Lean-constructed mutation probe. For long-horizon, tool-using agents, a "unit" can be a trajectory step: a tool call, a file edit, or an intermediate plan.

**Common notation.** The agent emits $N$ units (specs/theorem statements/trace steps) $x_1,\dots,x_N$. The ground-truth defect indicators are $y_i\in\{0,1\}$, with $B=\sum_i y_i$ defects and defect rate $\varepsilon^\star=B/N$. A query reveals the verdict $J(x_i)\in\{0,1\}$ of a judge (human, LLM, or Lean-backed check). The cost is the number of queries $q$, plus the number of adaptive **rounds** $r$ when wall-clock time matters.

### 2.1 Auditing as property testing (query complexity)

- **Property.** $\mathcal P_0=\{y: B=0\}$ ("no defects"), or the tolerant version $\mathcal P_{\varepsilon_0}=\{y: B\le \varepsilon_0 N\}$.
- **Distance.** $\mathrm{dist}(y,\mathcal P_0)=B/N$ (normalized Hamming distance).
- **Tester.** It must accept $y\in\mathcal P$ with probability $\ge 2/3$ (or $1-\delta$) and reject any $y$ that is $\varepsilon$-far with probability $\ge 2/3$ (or $1-\delta$). *One-sided* means it always accepts $y\in\mathcal P$.

**Fact 2.1 (ideal one-sided tester) [derived here; standard].** Draw $q$ indices i.i.d. uniformly, query an ideal judge ($J=y$), and reject iff any defect is seen. If $B/N\ge\varepsilon$, then $\Pr[\text{miss}]=(1-B/N)^q\le e^{-\varepsilon q}$, so $q=\lceil\ln(1/\delta)/\varepsilon\rceil$ suffices. This is independent of $N$.
*(This is what Core.lean proves with exact $\mathrm{Nat}$ arithmetic, using $(1-1/m)^{tm}\le 2^{-t}$.)*

**Fact 2.2 (tolerant / noisy setting) [derived here via Hoeffding].**
- Assume the judge has sensitivity $s=\Pr[J=1\mid y=1]$ and false-positive rate $\alpha=\Pr[J=1\mid y=0]$, independently across queries.
- A uniformly sampled unit is then flagged with probability $p(\varepsilon^\star)=\alpha+\varepsilon^\star(s-\alpha)$.
- Test: reject iff $\hat p>\tau:=\alpha+\tfrac{\varepsilon}{2}(s-\alpha)$. Hoeffding gives both error probabilities $\le\exp\!\big(-q\,\varepsilon^2(s-\alpha)^2/2\big)$. So
$$q\;\ge\;\frac{2\ln(1/\delta)}{\varepsilon^2(s-\alpha)^2}$$
separates $\varepsilon^\star=0$ from $\varepsilon^\star\ge\varepsilon$.
- Compare the repo's Lean v2 (Chebyshev): $q\ge D^2/(\delta (a_1-a_0)^2)$, which scales as $1/\delta$ instead of $\ln(1/\delta)$.
- The jump from $1/\varepsilon$ to $1/\varepsilon^2$ is the price of two-sided noise. This is exactly the standard-vs-*tolerant* testing distinction formalized by Parnas, Ron and Rubinfeld **[cited, ECCC TR04-010 abstract]**: accept objects $\varepsilon_1$-close and reject objects $\varepsilon_2$-far. A judge with FPR $\alpha$ effectively makes every clean object look about $\alpha$-close to defective.

**Fact 2.3 (blind spots are information-theoretically invisible) [derived here].** Suppose defect class $c$ has $s_c=\alpha$. Then the judge's output distribution is identical on class-$c$ defects and on clean units. By data processing, no auditor that sees only judge outputs can tell "all clean" apart from "an $\varepsilon$ fraction of class-$c$ defects", for any $q$.
*Consequence:* Exp 02's BUG sensitivity of 8.1% against $\alpha\approx 1.35\%$ (Astra, CINT10) leaves a gap of about $0.07$. The $1/(s-\alpha)^2$ factor in Fact 2.2 then costs about $200\times$ more queries than an ideal judge would need.

### 2.2 Adaptive sampling as sequential testing / best-arm identification, with anytime-valid confidence

**Setup.** Units arrive in a stream (sampled without replacement from the $N$ outputs). After each verdict the auditor may stop and declare "certified" (rate $<\varepsilon$) or "rejected".

**Testing by betting [derived here; the tool is cited].**
- To certify, test $H_0:\ \varepsilon^\star\ge\varepsilon$, which under the noise model means flag rate $\ge p_\varepsilon:=\alpha+\varepsilon(s-\alpha)$.
- Define the wealth process
$$M_t=\prod_{i\le t}\big(1+\lambda_i\,(p_\varepsilon-J_i)\big),\qquad \lambda_i\in\big[0,\tfrac{1}{1-p_\varepsilon}\big)\ \text{predictable}.$$
- Under $H_0$, $\mathbb E[1+\lambda_i(p_\varepsilon-J_i)\mid\mathcal F_{i-1}]\le 1$, so $M_t$ is a nonnegative supermartingale with $M_0=1$.
- Ville's inequality gives $\Pr_{H_0}[\exists t: M_t\ge 1/\delta]\le\delta$. So "certify as soon as $M_t\ge1/\delta$" is valid **under optional stopping and continuous monitoring**.
- Ville's inequality is used this way in Foster–Rakhlin (arXiv:2312.16730, near the end, citing Howard et al.) **[cited]**.
- Waudby-Smith & Ramdas, *Estimating means of bounded random variables by betting* (arXiv:2010.09686) **[cited, abstract]**:
  - build time-uniform confidence sequences (CS) for bounded means from such composite nonnegative martingales;
  - extend them to **sampling without replacement**, which is exactly a finite audit population;
  - report that these CS are variance-adaptive and empirically much tighter than Hoeffding or empirical-Bernstein CS.

**Why adaptivity pays.** The expected stopping time adapts to the true flag rate. When the fleet is clean ($p=\alpha$), the test stops after roughly $\ln(1/\delta)/\mathrm{kl}(\alpha\,\|\,p_\varepsilon)$ samples. That is far fewer than the worst-case fixed $q$ when $\alpha\ll p_\varepsilon$.

**Lower bound [cited].** Garivier & Kaufmann (2016), Thm 1: for any $\delta$-PAC strategy in an exponential-family bandit with a unique optimal arm,
$$\mathbb E_\mu[\tau_\delta]\ \ge\ T^\star(\mu)\,\mathrm{kl}(\delta,1-\delta),\qquad T^\star(\mu)^{-1}=\sup_{w\in\Sigma_K}\inf_{\lambda\in\mathrm{Alt}(\mu)}\sum_a w_a\, d(\mu_a,\lambda_a),$$
with $\mathrm{kl}(\delta,1-\delta)\ge\ln(1/(2.4\delta))$. Track-and-Stop attains it asymptotically.

**Bandit version for oversight.**
- The arms are $K$ strata of the agent's output: task families, spec classes (BUG/WEAK/OVERC/VAC), or files/modules.
- Two goals fit:
  - *identify the worst stratum*: best-arm identification on defect rates;
  - *certify every stratum below $\varepsilon$*: a thresholding variant.
- The $T^\star$ weights $w^\star(\mu)$ give the optimal fraction of audit budget per stratum. This is the principled replacement for i.i.d.-uniform A3 when defects cluster.
- *2026 reading:* the strata can be trajectory phases of a long-horizon agent (planning, tool use, final answer) or reward-model score buckets from RL post-training.
- *Caveat [derived here]:* the cited theorem is for BAI. The thresholding/certification analogue uses the same change-of-measure argument but is not the cited statement.

**Validity under adaptive (model-guided) sampling.**
- Zrnic & Candès, *Active Statistical Inference* (arXiv:2403.03208) **[cited, abstract]**: an ML model decides which points get labeled under a budget. It prioritizes points where the model is uncertain and relies on the model elsewhere. The confidence intervals and tests remain provably valid for any black-box model and data distribution.
- This is the right frame for "the LLM judge picks which specs a human checks."

### 2.3 Adversarial agent outputs: an online game with minimax lower bounds

**One-shot game (agent knows the audit policy) [derived here].**
- The agent picks the set $S$ of $B$ defective positions. The auditor picks a (possibly adaptive, randomized) query strategy with $q$ queries.
- *Lower bound (Yao).* Let the agent place $S$ uniformly at random. Fix any deterministic adaptive auditor. Until the first hit, every answer is "clean", so its query sequence is a fixed set $Q$ with $|Q|=q$. Hence $\Pr[\text{miss}]=\binom{N-B}{q}/\binom{N}{q}$.
- *Upper bound.* Uniform sampling without replacement has exactly this miss probability against every fixed $S$.
- Therefore
$$\min_{\text{auditor}}\ \max_{S:|S|=B}\ \Pr[\text{miss}]\;=\;\frac{\binom{N-B}{q}}{\binom{N}{q}}\;\ge\;1-\frac{qB}{N}.$$
- **Uniform random auditing is exactly minimax-optimal**, and any deterministic or predictable audit (for example "audit the top-$k$ judge-flagged specs") has worst-case miss $=1$.
- For $B=1$, detection probability $1-\delta$ requires $q\ge(1-\delta)N$.
- This is a clean, finite, Lean-friendly theorem that strengthens `single_bug_linear_lower_bound` into an equality. The minimax-swap viewpoint is Rakhlin–Sridharan Ch. 26 ("The Minimax Theorem", including a proof via exponential weights) **[cited, table of contents and chapter]**.

**Repeated game (many episodes / many agents; in 2026, successive RL post-training checkpoints or deployment episodes).**
- At each round $t=1..T$:
  1. The auditor picks an audit strategy $a_t\in\mathcal A$, such as "uniform", "judge-top-$k$", "stratum $c$", "longest specs", or "specs with many dependents".
  2. The agent produces outputs.
  3. The auditor observes only whether $a_t$ caught a defect. That is **bandit feedback**.
- Exp3 guarantees $\mathbb E[\mathrm{Reg}_T]\lesssim\sqrt{AT\log A}$ against any loss sequence fixed in advance (Foster–Rakhlin, Prop. 3.3) **[cited]**. So the auditor's long-run catch rate approaches that of the best fixed audit heuristic in hindsight.
- *Caveats:*
  - the guarantee is against oblivious adversaries;
  - an agent that adapts to the auditor needs policy-regret notions;
  - "caught nothing" is ambiguous (clean, or missed), so this is really partial monitoring, and the loss has to be defined with care.
- *Online-to-batch.* If an online audit-policy learner has regret $R_n$ against an oblivious adversary, then on i.i.d. episodes the averaged policy $\bar f=\frac1n\sum_t f_t$ has excess loss $\le\mathbb E R_n$ for convex losses. This is Rakhlin–Sridharan Lemma 28.1, which also gives $\mathcal V^{iid}\le\mathcal V^{obliv}$ **[cited]**. It lets you learn a deployable audit policy online, with a batch guarantee.
- *Sequential complexity.* For non-i.i.d. streams of outputs, uniform convergence of audit statistics over a class $\mathcal F$ of detectors is governed by sequential Rademacher complexity:
$$\mathcal R^{seq}(\mathcal F;\mathbf x)\le\inf_{\alpha\ge0}\Big\{\alpha+\sqrt{\tfrac{2\log\mathcal N_1(\mathcal F,\alpha,\mathbf x)}{n}}\Big\}$$
  (Rakhlin–Sridharan, Prop. 14.2) **[cited]**. This is the tool for saying "our audit statistics are valid even when the agent's outputs are generated adaptively."

**When can adaptive auditing beat uniform sampling at all? (DEC).**
- Model the oversight loop as interactive decision making:
  - decision $\pi$ = which item, judge, or stratum to query;
  - observation = verdict;
  - model class $\mathcal M$ = hypotheses about (defect distribution, judge noise).
- Foster–Rakhlin (arXiv:2312.16730, Thm 8.1) **[cited]**: for any $T$-round algorithm,
$$\sup_{M\in\mathcal M}\mathbb E^M\!\left[\tfrac{\mathrm{Reg}(T)}{T}\right]\ge \tfrac18\,\mathrm{dec}^c_{\varepsilon}(\mathcal M)-6\varepsilon-\tfrac1T,\qquad \varepsilon=\tfrac{1}{24\sqrt T},$$
  and the constrained-DEC variant of Estimation-to-Decisions (E2D) nearly matches it (up to $\log|\mathcal M|$ and estimation terms). The DEC itself was introduced in Foster, Kakade, Qian & Rakhlin (arXiv:2112.13487) **[cited, abstract]**.
- *Research proposal [derived here, conjectural]:* compute the DEC of simple audit model classes.
  - In an unstructured class (defects anywhere, no side information), the DEC should look like a $K$-armed bandit. No adaptive auditor beats near-uniform allocation by more than constants.
  - In structured classes (defects concentrated in a low-dimensional set of strata, or predicted by judge scores), the DEC shrinks, and that measures *how much* adaptivity can buy.
  - This would give the project a crisp "adaptivity helps iff $\mathrm{dec}$ is small" theorem template.

### 2.4 Noisy judges as imperfect oracles

**Model hierarchy.** Write $J(x)\sim\mathrm{Ber}(\,s_{c(x)}y(x)+\alpha_{c(x)}(1-y(x))\,)$ with class-dependent rates, and a latent difficulty that induces correlation across judges and repeats.

- **Experts view (judge selection).**
  - With $K$ judges (model families, prompts, rubrics) and losses in $[0,1]$, exponential weights guarantees
$$\mathbb E\Big[\tfrac1n\textstyle\sum_t\ell(\hat y_t,y_t)\Big]-\min_k\tfrac1n\sum_t\ell(f_k(x_t),y_t)\le\sqrt{\tfrac{\ln K}{2n}}$$
    for every sequence (Rakhlin–Sridharan, Lemma 18.1) **[cited]**.
  - Human labels are expensive, so the realistic protocol is *label-efficient prediction*: the forecaster sees $y_t$ only when it asks, under a query budget. Cesa-Bianchi, Lugosi & Stoltz (IEEE Trans. IT 2005) **[cited, abstract]** give matching upper and lower bounds on excess error for a fixed number of queries. They also show that Hannan consistency needs only slightly super-logarithmically many queries. *(I could not extract the exact rate formula from the PDF text, so it is not quoted here.)*
- **PPI view (gold-oracle-anchored estimation).**
  - The LLM judge $f$ scores all $N$ units. A human (or a Lean-backed gold check) labels $n\ll N$ uniformly sampled units.
  - The estimator is
$$\hat\theta^{PP}=\frac1N\sum_{i=1}^N f(\tilde X_i)-\frac1n\sum_{i=1}^n\big(f(X_i)-Y_i\big),\qquad \hat\theta^{PP}\pm z_{1-\alpha/2}\sqrt{\tfrac{\hat\sigma^2_{f-Y}}{n}+\tfrac{\hat\sigma^2_f}{N}}$$
    with asymptotically valid coverage and no assumptions on the predictor (Angelopoulos, Bates, Fannjiang, Jordan, Zrnic, arXiv:2301.09633, §1.3 and Prop. 1) **[cited]**.
  - **Key point for oversight:** validity does *not* depend on the judge being good. Blind spots (A4) inflate $\sigma^2_{f-Y}$ and so the width of the interval, but they do not bias the interval.
  - *Worked number [derived here, from the Exp 02 rates]:* take $s=0.66$, $\alpha=0.01$, prevalence $0.30$. Then $\sigma^2_Y=0.21$ and $\sigma^2_{f-Y}\approx 0.10$, so with $N\gg n$, PPI is worth about $2.1\times$ as many human labels. At prevalence $0.05$ the gain is about $1.8\times$. For BUG-class defects ($s\approx0.08$) the gain is about $1\times$. PPI is honest about blind spots, but it does not fix them.
- **Correlated judges [derived here].**
  - If $K$ judges' errors have pairwise correlation $\rho$, the variance of their average is $\sigma^2(\rho+(1-\rho)/K)$. The effective number of independent judges is therefore $K_{\rm eff}=K/(1+(K-1)\rho)\le 1/\rho$.
  - At the measured $\rho=0.70$–$0.91$, $K_{\rm eff}\le1.43$–$1.10$.
  - This matches Exp 02, where the cross-family OR gained little over Opus alone.
- **Interactive oracles (for $B=1$).**
  - *Interactive proofs of proximity* (Rothblum–Vadhan–Wigderson, STOC 2013) **[cited, abstract]**:
    - sublinear-time verifiers with an untrusted prover;
    - every language in NC has an IPP with roughly $\sqrt n$ query and communication complexity and $\mathrm{polylog}(n)$ rounds;
    - there is a 2-round protocol with roughly $n^{3/4}$ queries;
    - some NC$^1$ languages need polynomial queries plus communication in constant-round IPPs.
  - *Doubly-efficient debate* (Brown-Cohen, Irving, Piliouras, arXiv:2311.14125, Thms 5.1 and 5.3) **[cited]**:
    - polynomial-time computations, including stochastic ones, can be verified with $O(1)$ queries to the human-judgment oracle;
    - the honest debater needs only polynomially many simulation steps;
    - with cross-examination, verifier time is $O(l\log T)$.
  - *PAC verification* (Goldwasser, Rothblum, Shafer, Yehudayoff, ECCC TR20-058) **[cited, abstract]**: verifying that a hypothesis is approximately correct can need much less data than learning it.
  - Reading for this project: sampling alone hits the minimax wall of §2.3. **A second (red-team) agent acting as prover**, pointing at the defect with a checkable witness, turns the human's job into $O(1)$ local checks. The new assumption is then about the prover/debate protocol, not about defect density.


### 2.5 Cover's 1965 potential-function lemma and individual-sequence guarantees

**Sources checked.**
- Rakhlin–Sridharan lecture notes, Ch. 2 (Prop. 2.1) and §25.2.
- Rakhlin–Sridharan, *A Tutorial on Online Supervised Learning with Applications to Node Classification in Social Networks* (2016), §1 (Lemma 1), §5.1–5.2 (the algorithm, Eqs. 16 and 18), and §8 (Lemma 7, adaptive adversaries).
- Cover's paper itself (Proc. 4th Prague Conf., 1965, as listed in the tutorial's references) was **not** read directly. Everything below is as stated in Rakhlin and Sridharan's expositions.
- Convention: the notes use $\{0,1\}$ labels and the tutorial uses $\{\pm1\}$. They are equivalent.

**Setup.**
- A forecaster predicts bits $y_1,\dots,y_n$ one at a time. At round $t$ it outputs a randomized prediction $\hat y_t\sim q_t$, then sees $y_t$.
- Its expected mistake rate on a sequence is $\mu_A(y)=\mathbb E\big[\tfrac1n\sum_t \mathbf 1\{\hat y_t\ne y_t\}\big]$.
- Every algorithm averages exactly $1/2$ over the uniform distribution on sequences, because on coin flips each prediction is wrong with probability $1/2$ (tutorial, Eq. 4) **[cited]**.

**Cover's lemma (Lemma 1 of the tutorial; Prop. 2.1 of the notes) [cited].** Call $\phi:\{0,1\}^n\to\mathbb R$ *stable* (bounded differences) if
$$|\phi(a)-\phi(a')|\le \tfrac1n\qquad\text{for all } a,a'\in\{0,1\}^n \text{ that differ in one coordinate}.$$
For a stable $\phi$, there is an algorithm with $\mu_A(y)=\phi(y)$ for every sequence $y$ **iff** $\mathbb E\,\phi=\tfrac12$ under the uniform distribution.
- Equivalently, **the inequality form**: there is a randomized algorithm with $\mu_A(y)\le\phi(y)$ for *every* sequence iff $\mathbb E\phi\ge\tfrac12$ (tutorial, "immediate consequence").
- *Necessity* is easy. If an algorithm achieves the bound, average over coin flips: $\tfrac12\le \mathbb E\phi$.
- *Sufficiency* is the surprise. **Checking one probabilistic inequality certifies the existence of a strategy with a per-sequence mistake bound.** The tutorial puts it this way: "Existence of a forecasting strategy with a given mistake bound for an arbitrary sequence can be verified by checking a probabilistic inequality."

**The algorithm (tutorial Eq. 16) [cited].** On round $t$, after seeing $y_{1:t-1}$, predict $+1$ with probability $(1+q_t^\ast)/2$ under $\pm1$ labels, where
$$q_t^\ast(y_{1:t-1}) \;=\; n\cdot \mathbb E_{\varepsilon_{t+1:n}}\Big[\phi(y_{1:t-1},\,\underbrace{-1}_{y_t},\,\varepsilon_{t+1:n})-\phi(y_{1:t-1},\,\underbrace{+1}_{y_t},\,\varepsilon_{t+1:n})\Big].$$
- In words: **predict toward the label that gives the higher potential $\phi$ when the future is filled with uniform coin flips.**
- If the two values are equal, $q_t^\ast=0$ and the prediction is a fair coin. If they differ by the maximum $1/n$ allowed by stability, the prediction is deterministic.
- The Rademacher future is "purely an outcome of the minimax analysis", and no generative model of $y$ is assumed (tutorial, §5.1).

**Equalizer strategy.**
- The proof in the tutorial's appendix (for the $k$-ary extension, Lemma 2) picks the prediction distribution so that **all choices of the next label give the same expected cost-to-go**. The text says "we can choose $q_n$ to equalize the choices of $y_n$", and calls the construction a water-filling step (tutorial, around Eq. 57 and Fig. 3) **[cited]**.
- The notes call the adversary's coin-flip strategy an equalizer too: "the move of the learner becomes irrelevant" (notes, p. 57) **[cited]**.
- So an equalizer is a move that makes the opponent indifferent. In the sufficiency proof, the forecaster equalizes the adversary's labels.
- Stability is what makes equalization possible: the labels' values differ by at most $1/n$.

**Worked potential and aggregation [cited, tutorial].**
- Example 1: $\phi(y)=\min\{\bar y,1-\bar y\}+Cn^{-1/2}$ is stable with $\mathbb E\phi\ge1/2$ for a suitable $C$. So some randomized algorithm makes at most that fraction of mistakes on **every** sequence.
- Aggregation: if each $\phi_j$ is stable with $\mathbb E\phi_j\ge1/2$, then $\min_j\phi_j+c\sqrt{\log N/n}$ is too. That recovers expert-style guarantees as a special case.
- Adaptive adversaries and side information: Lemma 7 extends the characterization to $x_t$ and $y_t$ chosen **adversarially and adaptively**. The coin-flip expectation is replaced by an expectation over predictable trees $z$, and the smallest penalty becomes the **sequential Rademacher complexity** $\sup_z\mathcal R^{\rm seq}(\mathcal F,z)$ **[cited]**.

**Individual-sequence, no-stochastic-assumption guarantees.**
- A bound of the form $\forall y:\ \mu_A(y)\le\phi(y)$ holds for every sequence, including sequences produced by an adaptive adversary that reacts to the forecaster's past moves (tutorial §9; notes Ch. 3 discuss adaptive environments and "Cover's impossibility result").
- This is a stronger robustness statement than an i.i.d. guarantee. It is the right one when the data come from an optimizing agent whose distribution shifts in response to the oversight policy, as in RL post-training against a judge or monitor (§0.5).

**What carries over to oversight [derived here, unless marked].**

1. **Predicting whether the next audited unit will be defective (streaming audit).**
   - Suppose a deployment produces a stream of agent outputs, for example RL rollouts or agent tasks, and a gold check occasionally labels "defective / not".
   - Model this as bit prediction of the defect indicator $d_t\in\{0,1\}$.
   - Choose a potential that is small when defects are predictable from audit-time side information $x_t$ (judge score, task family, trajectory length, tool-call count). For example, $\phi(x;d)=d_H(d,\mathcal F|_x)+C$, with the canonical $C$ equal to the (sequential) Rademacher complexity of the detector class $\mathcal F$ (tutorial §8) **[cited for the construction]**.
   - Cover's algorithm then flags units with a guarantee on **every** stream, with no assumption that defects are i.i.d.
   - This gives an *allocation* policy for which units are likely defective. It does **not** by itself certify a rate. Certification still needs the sampled gold labels of §2.1–2.2 or PPI.

2. **Choosing which audit heuristic or judge to use, per sequence.**
   - Aggregation over $N$ potentials gives a guarantee against $\min_j\phi_j$ plus $O(\sqrt{\log N/n})$ on every sequence (tutorial, Eq. 8).
   - For oversight, the "experts" are audit heuristics or judges. The guarantee is **sequence-dependent**: if *some* heuristic happens to be good on *this* agent's stream, the aggregate is nearly as good, even if that heuristic differs from stream to stream.
   - This complements the Exp3/EWA view in §2.3–2.4. Those give regret against the best *fixed* expert, while a Cover-style potential can encode a best-*per-sequence* or combinatorial benchmark.

3. **Equalizing audits against a policy-aware agent.**
   - The minimax result of §2.3 says that uniform random auditing is the minimax audit within one library. It is also an **equalizer**: its miss probability $\binom{N-B}{q}/\binom{N}{q}$ is the same for *every* placement of the $B$ defects, so the agent's placement choice is irrelevant.
   - Any deterministic or score-based audit can be "beaten" by placing the defect where the audit does not look.
   - Cover's construction shows the general pattern for sequential problems. The auditor picks its randomized action to equalize the adversary's moves, and the resulting value is controlled by a potential.
   - Caveat: the lemma is stated for bit *prediction* with full feedback. Applying it to audit *selection* with partial (bandit) feedback, where the auditor sees a verdict only for the units it queries, is **not** covered by the cited statement. It would need a label-efficient or partial-monitoring variant.

4. **Certificates that survive drift and RL pressure.**
   - Drift monitors and audit-policy learners trained during RL post-training see streams that change in response to them.
   - A per-sequence guarantee, $\forall$ streams, lets you state "the audit-allocation policy's mistake rate is at most $\phi(\text{stream})$" without a stationarity assumption.
   - It does **not** remove the need for DT. Whether the gold labels used to score mistakes are themselves correct is rung L10.

5. **Lean formalization target (§2.6).**
   - Cover's lemma is finite and combinatorial: hypercube, bounded differences, expectations over coin flips. It is a plausible Lean target that needs no measure theory beyond finite sums over $\{0,1\}^n$.
   - A natural statement: $\text{stable }\phi\ \Rightarrow\ \big(\mathbb E\phi\ge\tfrac12\ \iff\ \exists\ \text{randomized strategy }A:\ \forall y,\ \mu_A(y)\le\phi(y)\big)$, proved by backward induction, the "potential function" argument the tutorial mentions.
   - The equalizer/water-filling step at each round is an explicit finite construction. That lets a model-proposed proof be checked end to end.


### 2.6 Using 2026 models' math and Lean 4 strength: propose, verify, and auto-formalize the ladder [derived here: a workflow proposal]

**Principle.** Models propose, Lean's kernel disposes, and DT checks the hypotheses.
- A model-written proof that Lean accepts is as trustworthy as any other Lean proof. The kernel does not care who wrote it.
- What remains untrusted is (i) whether the Lean *statement* is the intended one, and (ii) whether its *hypotheses* hold of real agents and judges.
- (i) is spec coverage $C$, the project's own oversight target. (ii) is DT (§4(e)).

**Workflow.**
1. **Propose.** A prover model (or a coding agent driving Lean) proposes the next rung's theorem statement and proof: L2 Hoeffding, the L4 correlated-judge bound, the L7 minimax equality, or Cover's lemma.
2. **Kernel check.** `lake build` plus the repo's `lean_check.py`, with an axiom audit (`propext`, `Quot.sound` only, as in Exp 01/02) and **no `sorry`**.
3. **Statement audit (guards against vacuity and weakening).**
   - Every theorem needs a **concrete satisfiability witness**, as the repo already does (`witness_*`).
   - Add an automated **specialization check**: instantiate the new rung at the ideal parameter value ($\alpha=0$, $\rho=0$, $s=1$) and prove it implies the previous rung. This enforces "each rung strictly generalizes the one below".
   - Add **mutation tests of statements**: weaken a hypothesis or strengthen a conclusion and confirm that the proof *fails*. A statement that survives mutation is suspicious, like the VAC/WEAK mutations in CINT10.
   - Sublinearly audit the model-written statements themselves with the project's own audit (a human or a trusted judge on a sample). The ladder's statements are specs too.
4. **Auto-formalize the assumption ladder.**
   - Encode the ladder (§5) as a Lean module of *assumption structures*, one per rung, for example `structure NoisyJudge where s α : ℚ; hs : s ≤ 1; …`.
   - Write each theorem as `theorem ... (A : Rung k) ...`.
   - Record rung implications as lemmas `Rung k → Rung (k−1)` under the ideal parameters.
   - Models translate the natural-language registry (A1–A6 in `dt_assumption_registry.md`) into these structures. Lean checks that the theorems use exactly the declared hypotheses, and `#print axioms` and the dependency graph show which assumptions each guarantee rests on.
5. **Bind hypotheses to measurements.** Each hypothesis parameter gets a DT estimator and CI. An executable Lean or Python auditor then instantiates the theorem at the **worst-case** CI endpoint. This makes the §4(e) bridge $\Pr[\text{err}]\le\delta+\delta_{\rm DT}$ mechanical.
6. **Counterexample search.** Models look for instances where a rung's conclusion fails when a hypothesis is dropped, which is the contrapositive of "the assumption is needed". Lean checks the counterexample. This is the same move as in Brando's `provable-reward-hacking-tests-vs-proofs` repo: Lean-checked counterexamples showing when passing tests is not meeting the spec.

**What this buys, and what it does not.**
- It buys speed up the ladder and fewer hand-proof bottlenecks, and it makes the dependency of each guarantee on its assumptions explicit and auditable.
- It does **not** buy truth about reality. Lean certifies "hypotheses ⇒ guarantee", not the hypotheses. It does not certify that a statement matches intent either. Both remain DT plus human review, possibly sublinear.

---

## 3. Theorem/bound cheat-sheet (verified)

| # | Statement | Source (verified) | Use here |
|---|---|---|---|
| T1 | EWA regret $\le\sqrt{\ln N/(2n)}$ (normalized), any sequence, losses in $[0,1]$ | Rakhlin–Sridharan notes, Lemma 18.1 | judge/heuristic selection |
| T2 | Online-to-batch: $\mathbb E L(\bar f)-\inf L\le\mathbb E R_n$; $\mathcal V^{iid}\le\mathcal V^{obliv}$ | R–S, Lemma 28.1 | deploy an online-learned audit policy |
| T3 | $\mathcal R^{seq}\le\inf_\alpha\{\alpha+\sqrt{2\log\mathcal N_1(\mathcal F,\alpha,\mathbf x)/n}\}$ | R–S, Prop. 14.2 | audit statistics under adaptive outputs |
| T4 | Exp3: $\mathbb E[\mathrm{Reg}]\lesssim\sqrt{AT\log A}$ | Foster–Rakhlin 2312.16730, Prop. 3.3 | budget allocation across audit strategies |
| T5 | DEC lower bound (Thm 8.1, formula in §2.3); E2D near-matching upper bound | Foster–Rakhlin 2312.16730; FKQR 2112.13487 | when adaptivity can help |
| T6 | BAI: $\mathbb E[\tau_\delta]\ge T^\star(\mu)\mathrm{kl}(\delta,1-\delta)$; Track-and-Stop asymptotically optimal | Garivier–Kaufmann 2016, Thm 1 | stratified adaptive audits |
| T7 | Betting CS/CI for bounded means, incl. without replacement | Waudby-Smith–Ramdas 2010.09686 | anytime-valid audits |
| T8 | PPI mean CI, valid for any predictor | Angelopoulos et al. 2301.09633, Prop. 1 | judge + sublinear human labels |
| T9 | Active inference: model-guided label collection with valid CIs | Zrnic–Candès 2403.03208 | judge chooses what the human checks |
| T10 | Tolerant testing / distance approximation | Parnas–Ron–Rubinfeld, ECCC TR04-010 | two-sided noisy judges |
| T11 | IPP: $\approx\sqrt n$ queries, polylog rounds for NC; 2 rounds at $\approx n^{3/4}$ | Rothblum–Vadhan–Wigderson, STOC'13 | prover-assisted sublinear audits; rounds-vs-queries |
| T12 | Debate with $O(1)$ human-oracle queries | Brown-Cohen–Irving–Piliouras 2311.14125, Thms 5.1, 5.3 | $B=1$ regime |
| T13 | Batched MAB: BaSE is rate-optimal (up to logs) with few batches; matching lower bounds even with adaptive batch sizes | Gao, Han, Ren, Zhou, arXiv:1904.01763 (abstract) | parallel audits |
| T14 | Label-efficient prediction: matching bounds for a fixed query budget | Cesa-Bianchi–Lugosi–Stoltz 2005 (abstract) | budgeted human labels |
| T15 | Cover's lemma: for stable $\phi$, $\phi$ achievable iff $\mathbb E\phi=1/2$; inequality form: $\exists A\ \forall y:\ \mu_A(y)\le\phi(y)$ iff $\mathbb E\phi\ge1/2$ | Rakhlin–Sridharan notes Prop. 2.1; R–S tutorial 2016 Lemma 1 | individual-sequence audit-allocation guarantees |
| T16 | Cover algorithm: $q_t^\ast=n\,\mathbb E_\varepsilon[\phi(y_{1:t-1},-1,\varepsilon_{t+1:n})-\phi(y_{1:t-1},+1,\varepsilon_{t+1:n})]$; doubly randomized version Eq. 18 | R–S tutorial 2016, Eqs. 16, 18, Lemma 3 | predict toward the higher-potential label |
| T17 | Equalizer/water-filling choice in the backward-induction proof; adversary coin flips are an equalizer | R–S tutorial 2016, appendix near Eq. 57; notes p. 57 | uniform random audit as an equalizer |
| T18 | Adaptive adversary + side information: achievability iff a tree-based coin-flip expectation of $\phi$ is $\ge1/2$; minimal penalty = sequential Rademacher complexity | R–S tutorial 2016, Lemma 7 and §8 | guarantees against adaptive agents |
| T19 | Aggregation: $\min_j\phi_j+c\sqrt{\log N/n}$ is achievable if each $\phi_j$ is | R–S tutorial 2016, Eq. 8 | per-sequence best audit heuristic |
| D1–D5 | Facts 2.1–2.3, the minimax miss formula, and $K_{\rm eff}$ | **derived here**, elementary | Lean targets |

---

## 4. Answers to the handwritten questions

### (a) Can we get higher confidence by looking at only a sublinear part of the agent's output, with a human or LLM judge?

**Yes for distributional/rate claims. No for "every unit is fine" claims, unless there is structure or interaction.**

1. **Rate claims are cheap.** "At most $\varepsilon$ of the $N$ specs fail intent" can be certified with $q=O(\ln(1/\delta)/\varepsilon)$ queries to an ideal judge, and $O(\ln(1/\delta)/(\varepsilon^2(s-\alpha)^2))$ to a noisy one (Facts 2.1–2.2). Neither depends on $N$. Exp 02's VB200 backtest already shows this: about 16% of tasks gives pass-rate estimates within ±10 pp with probability 0.83.
2. **Existence claims are expensive.** "No spec is subtly wrong" costs $\Omega(N)$ for every sampling auditor, and uniform sampling is exactly minimax (§2.3). VB200's sparse "refuted" class (about 1–2%) shows it in practice: detection is only 0.64 at $q=40$.
3. **Three ways around the wall:**
   - **Error amplification:** make the agent emit locally checkable witnesses so that a single bug spreads into many detectable violations. This is TAU F14 Lec. 12 and the repo's `error_amplification_restores_sublinear`.
   - **Interaction:** a red-team prover or debate, with $O(1)$ human queries (T11, T12).
   - **Cheap full coverage, then a sublinear audit of the coverage:** run Lean, linters, or an LLM judge on all $N$, then use PPI or active inference so that a sublinear human sample *calibrates* the judge (T8, T9).
4. **Confidence gets "higher" only if the judge's blind spots are measured.** Report guarantees per defect class, as $\varepsilon_c$-certificates, and treat classes with $s_c\approx\alpha$ as *uncovered*, not as certified.
5. **2026 specifics.** For long-horizon agents, "output" includes the trajectory (tool calls, edits, intermediate claims), not only the final artifact. Cheap verifiers (tests, execution, Lean proof checks) cover *behaviour* and *proofs*, but intent and spec coverage still need judges plus sampled gold labels. For RL post-trained agents, expect the defect distribution to shift toward judge blind spots, so measure $s_c$ per class on post-RL outputs and not only on pre-RL outputs.
6. **Cover-style allocation (§2.5).** If the goal is to *find* defects with a limited gold-label budget on a stream, Cover's algorithm with a detector-class potential prioritizes likely-defective units, with a per-sequence mistake guarantee. Certification of a defect *rate* still needs sampled gold labels or PPI.

### (b) How can parallelism help? What are the trade-offs? Does output-to-output dependence limit it?

- **Non-adaptive testers are one round.** Uniform-sampling audits and BLR-style triple tests are fully parallel: $q$ judges run at once.
- **Adaptivity saves queries but costs rounds.** Sequential and betting tests stop early, which can save many queries on clean fleets. The batched-bandit literature shows that a *small number of batches* recovers near-optimal performance (T13).
  - *Practical recipe:* a geometric batch schedule, for example $q_1=\ln(1/\delta)$ and $q_{k+1}=2q_k$, with the betting CS checked between batches. This gives anytime validity and $O(\log(q_{\max}/q_1))$ rounds.
  - IPPs make the trade-off explicit: polylog rounds with about $\sqrt n$ queries versus 2 rounds with about $n^{3/4}$ (T11).
- **Correlation kills the effective parallelism of *judges*.** Running $K$ LLM judges in parallel on the same item buys at most $1/\rho$ independent opinions. At the measured $\rho$ that is about 1.1–1.4. Parallelism over *items* is fine; parallelism over *correlated judges* is mostly wasted. Diversify the oracle type instead (human, Lean property tests, execution), not the model family.
- **Output-to-output dependence ($O\to O$)** limits parallelism only when checking unit $i$ requires *recomputing* the state produced by units $<i$.
  - With a dependency DAG of max degree $\Delta$ and checking radius $r$, a local check costs $O(\Delta^r)$ queries. This is the Parnas–Ron framework the repo already uses (Exp 01, F26 Lec. 5). A linear chain whose state must be recomputed has depth $N$.
  - **The fix is to make the agent emit intermediate claims**: lemma statements, invariants, or the state after each step. Then each step "claimed state$_{i-1}$ → claimed state$_i$" is checkable locally and in parallel, as with checking a computation tableau. Any inconsistency is a local witness.
  - This is the same move as error amplification and as Lean's own lemma decomposition. Dependence becomes a *depth* cost only when there are no emitted certificates.
  - **Trade-off:** emitted claims enlarge the object and add a new spec-coverage question ("are the intermediate claims the right ones?").
- **Wall-clock model.** Let $c_J$ be the cost per query and $L$ the latency per round. Non-adaptive: time $\approx L$, cost $\approx c_J q_{\rm worst}$. Sequential: time $\approx L\cdot\#\text{rounds}$, cost $\approx c_J\,\mathbb E[\tau]$. Pick the number of batches by minimizing $L\cdot\#\text{rounds}+c_J\,\mathbb E[\tau]$. For human judges, $c_J$ dominates and adaptivity wins. For LLM judges, $L$ often dominates and one round wins.

- **2026 specifics.** Long-horizon trajectories have $O\to O$ dependence by construction: later tool calls depend on earlier tool results. Emitting intermediate claims (plans, post-conditions after each tool call, lemma statements) makes per-step checks local and parallel. Many cheap LLM-judge calls can run in parallel across steps. Human review cannot, so spend it on PPI calibration samples.

### (c) The most current MIT notes, plus the illegible name

- **MIT 6.5240 Sublinear Time Algorithms, Fall 2026** (Ronitt Rubinfeld; TA Sijin Peng), https://people.csail.mit.edu/~ronitt/COURSE/F26. Fetched today. Topics include graph-parameter estimation, local access to optimization solutions, distribution testing (uniformity, independence, monotonicity, entropy, support size), and function testing (linearity, low degree, monotonicity, LTFs). Scribe notes for Lec. 5 (Parnas–Ron) and Lec. 8 (greedy → sublinear, intro to property testing) are linked in the repo README. Exp 01 indexed 42 course files.
- **Older full sets:** TAU F14 Sublinear Time Algorithms (scribe notes for distribution testing, lower bounds, dense-graph testing, Fourier linearity testing, and Lec. 12 on delegated computation), https://www.cs.tau.ac.il/~ronit/COURSES/F14sublin/. MIT 6.896 S07, http://theory.csail.mit.edu/~ronitt/COURSE/S07/index.html.
- **Additions that matter most for oversight**, verified above:
  - tolerant testing (Parnas–Ron–Rubinfeld);
  - IPPs (Rothblum–Vadhan–Wigderson; Guy Rothblum gave the MIT CSAIL talk on 22 March 2013);
  - PAC verification (Goldwasser et al.).
- **Rakhlin side:**
  - Rakhlin–Sridharan *Statistical Learning and Sequential Prediction*, https://web.mit.edu/rakhlin/www/courses/stat928/stat928_notes.pdf;
  - Foster–Rakhlin *Foundations of Reinforcement Learning and Interactive Decision Making*, arXiv:2312.16730;
  - MIT 9.520 Fall 2018 class PDFs in `rakhlin-library/`.
- **Illegible name: flagged, not resolved.** The note reads something like "msg [Kavin / Kavia?] from the lab". The teammate bot transcribed it as "Kavin" and was unsure. I have not guessed who this is and have not contacted anyone. Brando should fill in the name.

### (d) Encode increasingly accurate assumptions so the Lean proofs approach reality (ladder in §5)

Guiding principle: **make every theorem a function of measurable parameters**, with $(s_c,\alpha_c,\rho,\Delta,r,\ldots)$ as explicit hypotheses rather than baked-in constants. Each rung relaxes one assumption and *strictly generalizes* the rung below it, so the earlier theorem is the special case with the parameter set to its ideal value (for example $\rho=0$ or $\alpha=0$). Every rung needs a concrete satisfiability witness, as the repo already does, so that the hypotheses are not vacuous.

**2026 addition: let models climb the ladder.** Use models strong at math and Lean 4 to propose each rung's statement and proof, and have Lean check them (§2.6). Auto-formalize the ladder as a chain of assumption structures with machine-checked specialization lemmas $\text{Rung }k\Rightarrow\text{Rung }(k-1)$ at ideal parameters. Add statement-level audits (witnesses, mutation tests of statements, sampled human review) so that auto-formalization does not quietly weaken the claims.

### (e) Can differential testing against reality make the assumptions accurate?

**Yes, as a falsification-and-calibration loop, but not as proof.** The proposed protocol:

1. **Executable spec.** Keep the Lean auditor *executable* (`#eval` or a Python mirror checked against it). The same audit policy then runs on the formal model and on real artifacts (CINT10/TTJ28/VB200, live agent runs).
2. **Two levels of DT.**
   - *Assumption-level:* estimate each hypothesis parameter directly, e.g. $\hat s_c$, $\hat\alpha$, $\hat\rho$, defect clustering, dependency radius.
   - *Conclusion-level:* backtest the theorem's conclusion, i.e. observed miss and false-reject rates against the Lean bound. Exp 02 already does both.
3. **Statistically valid bridge [derived here].**
   - State the Lean theorem as $\forall\theta\in R:\ \Pr_\theta[\text{audit errs}]\le\delta$.
   - Let DT produce a confidence region $\hat R$ with $\Pr[\theta^\star\in\hat R]\ge1-\delta_{\rm DT}$, using Clopper–Pearson/betting CIs for $s_c,\alpha$ and a CI for $\rho$.
   - Plug the *worst case over $\hat R$* into the theorem: use $s_{\min}=$ lower CI, $\alpha_{\max}=$ upper CI.
   - Then $\Pr[\text{audit errs}]\le\delta+\delta_{\rm DT}$ by a union bound.
   - This turns "approach reality" into a quantitative statement.
4. **Pre-register thresholds and correct for multiplicity** across A1–A$k$ and classes. The repo already pre-registers.
5. **Monitor continuously.** Agents and judges drift, so a DT pass is valid only for the distribution it was measured on. Run anytime-valid monitors (e-processes / betting CS, T7) on live audit streams and alarm when a parameter leaves $\hat R$. This is where online learning is *necessary* rather than decorative.
6. **Limits.**
   - DT on the judge cannot reveal blind spots that the gold oracle shares (Fact 2.3 applied to the human). Use orthogonal gold sources: Lean-checked mutation probes like CINT10 (defects known by construction), execution, and human experts.
   - Passing DT only means "not falsified on this distribution."
   - An adaptive agent can behave differently once it knows the audit (Goodhart). Assume the adversarial rung (L7) for anything safety-critical.
7. **2026 addition: model-assisted DT.** Models can generate the DT probes: Lean-verified mutations (BUG/WEAK/OVERC/VAC-style) with defects known by construction, and red-team agents that plant defects adaptively (Exp C). Because the defects are Lean-verified, the gold label does not depend on a human or LLM judge. DT can also be run *during* RL post-training, comparing assumption parameters before and after RL, since reward optimization is the most likely cause of drift toward judge blind spots.

---

## 5. Ladder of Lean-formalizable assumptions (idealized → realistic) and how DT validates each

| Rung | Assumption (Lean hypothesis) | Theorem shape | Repo status | DT probe / falsifier | Data | Auto-formalization / model role (§2.6) |
|---|---|---|---|---|---|---|
| L0 | Perfect judge; i.i.d. uniform queries; $\varepsilon$-far | miss $\le(1-\varepsilon)^q$ | Core.lean ✔ | n/a (ideal) | — | exact counting; easy auto-formalization target |
| L1 | One-sided noisy judge, sensitivity $s$, $\alpha=0$ | miss $\le(1-\varepsilon s)^q$ | Core.lean ✔ | $\hat\alpha>0.01$ falsifies (it did) | CINT10, TTJ28 | as L0 |
| L2 | Two-sided $(s,\alpha)$, independent queries | both errors $\le e^{-q\varepsilon^2(s-\alpha)^2/2}$ (Hoeffding) | TwoSided.lean has the Chebyshev version; **Hoeffding/Chernoff TODO** | backtest false-accept/false-reject vs. bound (Exp 02 found +0.007 heterogeneity) | TTJ28 cv5 | model-proposed Hoeffding proof; specialization L2$\Rightarrow$L1 at $\alpha=0$ |
| L3 | Class-dependent $s_c$; blind-spot classes $\mathcal C_0$ with $s_c\le\alpha$ | guarantee only on visible mass $\varepsilon_{\rm vis}=\sum_{c\notin\mathcal C_0}\varepsilon_c$; impossibility for $\mathcal C_0$ (Fact 2.3) | partly (`blind_spot_zero_detection`) | per-class lower CI on $s_c-\alpha$; a class with CI containing 0 goes into $\mathcal C_0$ | CINT10 mutation classes | model proposes per-class statements + impossibility (Fact 2.3) |
| L4 | Correlated judge errors: latent difficulty $Z_i$, errors i.i.d. given $Z_i$; pairwise $\rho$ | variance $\times(1+(K-1)\rho)/K$; Chebyshev/Bernstein with $K_{\rm eff}$ | TODO (A6 falsified) | $\hat\rho$ between families and repeats; check the bound with $K_{\rm eff}$ | TTJ28, CINT10 repeats | model proposes $K_{\rm eff}$ bound; DT supplies $\rho$ CI |
| L5 | Without replacement; stratified/clustered defects | hypergeometric miss formula; Neyman / $w^\star$ allocation | TODO | uniform vs. stratified vs. contiguous miss rate at fixed $q$ | VB200, Exp 01 synthetic | hypergeometric counting in $\mathrm{Nat}$ |
| L6 | Dependence DAG (degree $\Delta$, radius $r$) | query cost $O(\Delta^r)$ per local check; with emitted certificates, depth $O(1)$ | Exp 04 planned | standalone vs. radius-$r$-context judge accuracy; measured $\Delta,r$ | veribench specs | needs a dependency-DAG model; auto-formalize with care (mapping risk) |
| L7 | Adaptive adversary placing $B$ defects knowing the policy | minimax miss $=\binom{N-B}{q}/\binom{N}{q}$ (§2.3); Exp3 regret across episodes | lower-bound half ✔ (B=1) | red-team planting game (Exp C below) | synthetic + CINT10 mutations | model-proposed minimax equality + witness; mutation-test the statement |
| L8 | Non-stationarity: parameters drift over time | anytime-valid CS / e-process monitors; regret vs. shifting comparator | TODO | sequential monitor false-alarm and detection delay on time-ordered logs | live runs | finite-horizon Ville by induction; Cover-style per-sequence allocation (§2.5) |
| L9 | Sparse critical defects ($B=1$) with a prover/red-team | IPP/debate-style: $O(1)$ human queries given prover soundness; guarantee conditional on red-team recall $\geq\beta$ | Exp 03 (amplification) planned | measure red-team recall on planted bugs; DT the "recall $\ge\beta$" hypothesis | planted BUG/WEAK | formalize the protocol assumptions explicitly; DT red-team recall |
| L10 | Imperfect gold oracle (human error $\eta$) | PPI with noisy gold; bounds degrade by $O(\eta)$ | TODO | inter-human agreement; Lean-constructed probes as gold | TTJ28 445 ratings | PPI with noisy gold; DT inter-human agreement |

**Lean engineering notes.**
- Keep $\mathrm{Nat}$/$\mathbb Q$ exact arithmetic for counting statements (L0, L7). Those are the repo's strength: zero Mathlib, axioms `propext` and `Quot.sound` only.
- L2 Hoeffding and the L8 martingale/Ville statements likely need Mathlib's probability library (`MeasureTheory`, martingales).
- An alternative is to prove Ville's inequality for finite horizons combinatorially. The finite-horizon form (a maximal inequality for nonnegative supermartingales on a finite tree) is provable by induction and is a good self-contained Lean exercise.

---

## 6. Concrete experiments (3–5), with metrics

**Exp A: Anytime-valid sequential audit vs. fixed-$q$ (zero spend, reuses frozen data).**
- *Protocol:* on TTJ28 and VB200 bootstrap fleets ($\varepsilon^\star\in\{0,0.01,0.05,0.1,0.3\}$), compare four auditors:
  1. one-strike, $q=91$ (Lean v1);
  2. two-sided midpoint threshold (Lean v2);
  3. Hoeffding threshold;
  4. betting test / CS, both with and without replacement.
- Also run 1, 2, 4, 8, and ∞ batches.
- *Metrics:* empirical type-I (certify a bad fleet) at $\delta=0.05$; power; $\mathbb E[\#\text{queries}]$; number of rounds; time-uniform coverage.
- *Success:* the betting test keeps type-I $\le 0.05$ under continuous monitoring and needs ≥2× fewer queries than fixed $q$ on clean fleets, with ≤4 batches.

**Exp B: PPI/active-inference audit (judge everywhere, human on a sublinear sample).**
- *Protocol:* treat the TTJ28 human mean as $Y$ and each frontier judge, or majority, as $f$. Subsample $n\in\{10,20,40,80\}$ human-labeled items. Estimate the defect rate with classical, PPI, and active (judge-uncertainty-weighted) sampling.
- Repeat per CINT10 class to show blind-spot behaviour.
- *Metrics:* coverage of the true rate over 5,000 resamples, CI width, effective label gain $\hat\sigma_Y^2/\hat\sigma^2_{f-Y}$. Per class, verify that coverage holds even where $s_c$ is low.
- *Success:* nominal coverage in all classes, width reduced in high-$s$ classes, and no false certification in BUG.

**Exp C: Red-team planting game (adversarial rung L7 + Exp3).**
- *Protocol:* a planting agent inserts $B\in\{1,3,10\}$ Lean-verified mutations (BUG/WEAK/OVERC/VAC generators from CINT10) into a spec library of size $N$. It plays (i) oblivious, (ii) policy-aware (it knows the auditor's heuristic), and (iii) adaptive across rounds.
- Auditors: uniform; judge-top-$k$; $\gamma$-mixed (uniform w.p. $\gamma$ plus heuristic); Exp3 over 5 heuristics; Exp3 over 5 heuristics plus uniform.
- *Metrics:* per-episode detection rate against the minimax formula; cumulative regret against the best fixed heuristic over $T=200$ episodes; worst-case detection over planter types.
- *Success:* deterministic heuristics collapse against the policy-aware planter, the mixed and Exp3 auditors stay at or above the uniform minimax value, and the gap to the formula is ≤ CI.

**Exp D: Correlation-aware judge ensembles and label-efficient expert weighting.**
- *Protocol:* run exponential weights over $K$ judges and prompts, where the human label is revealed with probability $p\in\{0.05,0.1,0.2\}$ (label-efficient). Compare with majority vote and with an oracle-best judge.
- Separately, fit a latent-difficulty model and estimate $K_{\rm eff}$.
- *Metrics:* excess error against the best judge in hindsight, as a function of labels used; observed variance of the ensemble against $\sigma^2(\rho+(1-\rho)/K)$; the gain from adding a *different oracle type* (a Lean property test) against adding another LLM family.
- *Success:* the $K_{\rm eff}$ prediction is within CI, and an orthogonal oracle beats a third LLM family.

**Exp E: Dependence and parallel depth (L6).**
- *Protocol:* on veribench Lean spec files, build the definition-dependency DAG and measure $\Delta$, the radius $r$ needed for correct judging, and judge accuracy standalone vs. with radius-$r$ context.
- Then ask the agent to emit intermediate claims or lemma statements, and re-measure local-check accuracy and parallel depth.
- *Metrics:* accuracy drop (pp), context size as a fraction of $N$, critical-path depth, total queries, and wall-clock time at a fixed number of parallel judges.
- *Success:* emitted certificates reduce depth to $O(1)$ rounds at ≤15 pp accuracy loss.

**Exp F (revision 2): Cover-style individual-sequence audit allocation vs. i.i.d.-style baselines.**
- *Protocol:* build streams of agent outputs, e.g. TTJ28/VB200 items in time order, plus RL-checkpoint streams if available. Include (i) stationary, (ii) drifting, and (iii) adaptive streams, where a red-team planter reacts to the allocator's past flags.
- At each step the allocator predicts "defective?" using side information (judge score, task family, length), and a gold label is revealed with probability $p\in\{0.1,0.2,1\}$.
- Compare: Cover's algorithm (tutorial Eq. 16/18) with the detector-class potential $\phi=d_H+\mathcal R^{\rm seq}$; exponential weights over the same detectors; a fixed judge threshold; random.
- *Metrics:* mistake rate against $\phi(\text{stream})$ on each stream type; defect recall at a fixed gold budget; guarantee violations (count of streams where the mistake rate exceeds $\phi$); compute per prediction (exact expectation vs. the doubly randomized playout).
- *Success:* no guarantee violations beyond Monte-Carlo error on any stream type, including adaptive ones, and recall at least as good as exponential weights.

**Exp G (revision 2): model-proposed, Lean-verified ladder rungs.**
- *Protocol:* give a frontier Lean-capable model the ladder (§5) and ask it to (i) auto-formalize rungs L2-Hoeffding, L4, L7 (minimax equality) and Cover's lemma as assumption structures plus theorems, (ii) prove them, and (iii) prove the specialization lemmas $\text{Rung }k\Rightarrow\text{Rung }(k-1)$.
- Run the kernel check, axiom audit, witness check, and statement-mutation tests. A human reviews a sample of statements against the intended natural-language claims.
- *Metrics:* fraction of rungs kernel-accepted without `sorry`; attempts per accepted rung; mutation-survival rate of statements (should be 0); specialization lemmas proved; statement-vs-intent mismatch rate in the human sample; wall-clock and cost.
- *Success:* at least two new rungs accepted with witnesses and specialization lemmas, zero surviving statement mutations, and a measured mismatch rate to decide how much human statement review is needed.

---

## 7. Sources actually checked for this memo

Local copies of the fetched sources were kept alongside the working notes.

- A. Rakhlin, K. Sridharan, *Statistical Learning and Sequential Prediction* (lecture notes), https://web.mit.edu/rakhlin/www/courses/stat928/stat928_notes.pdf: Lemma 18.1 (EWA), Prop. 14.2 (sequential Rademacher), Lemma 28.1 (online-to-batch), Ch. 26 (minimax theorem).
- D. Foster, A. Rakhlin, *Foundations of RL and Interactive Decision Making*, arXiv:2312.16730 (PDF fetched Dec 14, 2026): Prop. 2.4, Prop. 3.3 (Exp3), Thm 8.1 (constrained-DEC lower bound), Ville's inequality usage. Theorem numbering may differ across arXiv versions.
- D. Foster, S. Kakade, J. Qian, A. Rakhlin, *The Statistical Complexity of Interactive Decision Making*, arXiv:2112.13487 (abstract).
- A. Garivier, E. Kaufmann, *Optimal Best Arm Identification with Fixed Confidence*, COLT 2016 / arXiv:1602.04589, Thm 1 and Remark 2.
- I. Waudby-Smith, A. Ramdas, *Estimating means of bounded random variables by betting*, arXiv:2010.09686 (abstract).
- A. Angelopoulos, S. Bates, C. Fannjiang, M. Jordan, T. Zrnic, *Prediction-Powered Inference*, arXiv:2301.09633: §1.3, Prop. 1, Alg. 1.
- T. Zrnic, E. Candès, *Active Statistical Inference*, arXiv:2403.03208 (abstract).
- M. Parnas, D. Ron, R. Rubinfeld, *Tolerant property testing and distance approximation*, ECCC TR04-010 / JCSS 2006 (abstract).
- G. Rothblum, S. Vadhan, A. Wigderson, *Interactive Proofs of Proximity: Delegating Computation in Sublinear Time*, STOC 2013 (abstract via Vadhan's publication page).
- J. Brown-Cohen, G. Irving, G. Piliouras, *Scalable AI Safety via Doubly-Efficient Debate*, arXiv:2311.14125 / ICML 2024: Thms 5.1, 5.3.
- S. Goldwasser, G. Rothblum, J. Shafer, A. Yehudayoff, *Interactive Proofs for Verifying Machine Learning*, ECCC TR20-058 (abstract).
- Z. Gao, Y. Han, Z. Ren, Z. Zhou, *Batched Multi-armed Bandits Problem*, arXiv:1904.01763 (abstract).
- N. Cesa-Bianchi, G. Lugosi, G. Stoltz, *Minimizing Regret with Label Efficient Prediction*, IEEE Trans. Inf. Theory 2005 (abstract and Theorem 1 heading; the rate formula was not extractable).
- R. Rubinfeld, MIT 6.5240 F26 course page (fetched).
- A. Rakhlin, K. Sridharan, *A Tutorial on Online Supervised Learning with Applications to Node Classification in Social Networks*, preprint, Aug 31, 2016: §1 Lemma 1 and Example 1, Eq. 8 (aggregation), §5.1–5.2 Eqs. 16–18 and Lemma 3, §8 Lemma 7, appendix near Eq. 57 (equalizer/water-filling). Used for Cover's lemma in §2.5.
- Rakhlin–Sridharan notes, Ch. 2 (Prop. 2.1, stability condition (2.3)), §25.2 (relaxation proof of Prop. 2.1), p. 57 (coin-flip equalizer), Ch. 3 (adaptive environments; "Cover's impossibility result").
- T. Cover, *Behaviour of sequential predictors of binary sequences*, Proc. 4th Prague Conf., 1965: **not read directly**; cited only as the origin, via the R–S expositions above.
- The repo files listed in §1.

**Not verified, so not cited as theorems:** Goldreich's property-testing textbook, thresholding-bandit papers, policy-regret/partial-monitoring results, and the exact label-efficient rate.

---

## 8. Open risks

1. **Blind spots are not a sampling problem** (Fact 2.3). If the gold oracle shares a blind spot with the judge, for example humans also miss subtle WEAK specs, no audit design reveals it. Mitigation: Lean-constructed mutation probes with defects known by construction.
2. **$\varepsilon$-far may be the wrong metric.** Oversight cares about severity-weighted risk, and one catastrophic spec gap matters more than 5% cosmetic ones. Weighted versions put you back in Regime B ($\Omega(N)$) unless there are witnesses or interaction.
3. **Goodhart / adaptive agents.** Once the audit policy is used as a training signal, the agent learns where audits look. Keep audits randomized (minimax) and keep the audit policy out of the training loop.
4. **Correlated judges ($\rho\approx0.7$–$0.9$)** make "more LLM judges" an illusion of confidence. Report $K_{\rm eff}$.
5. **Non-stationarity.** Fold-to-fold heterogeneity (+0.007 in Exp 02) hints at task heterogeneity. Guarantees need per-stratum or time-uniform versions.
6. **Lean–reality gap.** Exact-$\mathrm{Nat}$ theorems are sound, but the *mapping* (what a "unit", "query", or "defect" is) lives outside Lean. Document the mapping as a typed interface and DT it (rung L6/L10 probes).
7. **Asymptotic vs. finite-sample validity.** PPI Prop. 1 is asymptotic (CLT). For small human samples, use the betting/finite-sample variants.
8. **The DEC idea is conjectural** here: the DEC of audit classes has not been computed.
9. **Theory gap for the prover route.** Debate and IPP results assume an honest prover strategy exists and is efficient, and the debate paper's guarantees are for its formal model. Its fit to LLM red-teamers is an assumption to DT (rung L9).
10. **Data naming/provenance.** The Exp 02 judge names (e.g., "GPT-6 Astra", "Gemini 4 Argon") and datasets come from the repo. I did not re-run any of the numbers quoted from Exp 02.
11. **Auto-formalization can weaken statements.** A model may formalize a rung with a subtly weaker statement or a stronger hypothesis. The kernel will accept it. Mitigations: witnesses, specialization lemmas, statement-mutation tests, and sampled human statement review (§2.6).
12. **Model-generated DT probes inherit generator bias.** Lean-verified mutations have known defects, but they may not match the defects real agents produce. Compare mutation-probe statistics with defects found in real agent outputs (VB200).
13. **Cover's lemma is about prediction, not certification.** Its guarantees bound mistake rates of a predictor on a sequence. They do not by themselves give confidence intervals for defect rates, and the cited form assumes full feedback after each prediction. Oversight with partial audit feedback needs a label-efficient or partial-monitoring extension, which is not established here.
14. **RL-induced non-stationarity.** Post-training against judges or verifiers changes both the agent and, if co-trained, the judge. Per-sequence guarantees help with allocation, but DT parameters must be re-estimated per checkpoint.
