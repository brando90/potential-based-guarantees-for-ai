# Rakhlin's online-learning ideas for 2026 LLM/agent RL environments, and for the RL-env startup

*Revision 2, Mon Dec 14, 2026 (PT). Changes from revision 1: (a) a new §0 framing for 2026 LLMs and agents (long-horizon tool-using agents, multi-turn agentic RL environments, RL post-training), with agent-specific caveats added to §3.1, §3.3, §3.5; (b) a new §3.6 on exploiting current models' strength in math and Lean 4; (c) a new §3.7 on Cover's 1965 potential-function lemma and individual-sequence guarantees; (d) matching additions to the experiments (§5), risks (§6) and sources (§7). Revision 1 is kept at `rl-env-work/rl-env-scaling.v1.bak.md`. Tags: **[V]** checked against the text of a cited source, **[D]** derived here, **[U]** unverified or a judgment call, **[L]** checked by the Lean 4 kernel on this box.*

Prepared Mon Dec 14, 2026 (PT) for Brando Miranda. Source files: `rakhlin-library/` (the INDEX.md was not there yet when I started, so I used the PDFs directly) and the scratch text extractions in `rl-env-work/`.

**Your question:** "Can we use Sasha Rakhlin's online algorithm ideas to improve current LLM stuff, especially w.r.t. my RL-env stuff / my RL-env startup stuff?"

**Short answer: yes, in four concrete places, and in one place only as language.**

1. **Sampling which prompts/environments to train on (a bandit problem).** Your own "usable signal" quantity ρ is, in expectation, exactly the Foster-et-al. "learnability" score p(1-p) (derivation in §3.1, mine). That makes prompt/environment selection a contextual bandit whose reward you already compute every step. SquareCB / inverse gap weighting (Foster–Rakhlin 2020) gives a regret guarantee for that sampler. Your D11 run had 56.7% of GRPO steps with no response in the loss; this is the target.
2. **Regret-based environment QA.** The minimax-regret criterion (PAIRED) automatically gives zero weight to prompts that no policy can solve. D11 had 18–21% unrewardable prompts from a verifier bug in the low-signal quadrants. A regret score catches those without reading the verifier.
3. **Hack-robust verifiers as a full-information expert-advice game.** Running every verifier on every rollout is cheap, so Hedge (not Exp3) applies. This gives a finite-time guarantee against an adaptive hacker. It also fits Sanmi's "bracket" suggestion.
4. **Online-to-batch / progressive validation** to turn the training curve into a cheap estimate of environment quality, with the gap to held-out measuring your "alignment" axis.
5. **Decision-Estimation Coefficient (DEC):** a *language and lower-bound tool* for "which environment families are efficiently searchable". I do not claim a computable DEC for LLM RL. See §3.4 for what is and is not proven.

Everything labelled **[V]** was checked against the text of the cited source in this session. **[D]** means derived here by me. **[U]** means unverified or a judgment call.

---


## 0. Scope: 2026 LLMs and agents

Everything below is written for the setting you are actually building environments for: **RL post-training of LLMs and tool-using agents in 2026**, not tabular RL. The earlier math still applies, but the objects change. [D/U throughout this section: the taxonomy is mine; the facts about your repos are the ones sourced in §1.]

| Setting | What a "round" is | What an "environment" is | What the reward is | What changes for the theory |
|---|---|---|---|---|
| Single-turn RLVR (math, code) | One GRPO step: 4 prompts × $G=8$ responses | A prompt plus a checker | Verifiable answer check | The bandit/Hedge setups of §3.1 and §3.3 apply directly. |
| Lean / formal verification RL | One GRPO step on theorem statements or autoformalization tasks | Statement + Lean kernel | Kernel accepts a proof / statement implies gold spec | Rewards are exact when they fire, but sparse (Experiment 05: mixed-group share 0.000 for small Qwen on VeriBench). §3.6. |
| Multi-turn agentic RL (tool use, SWE, computer use, cyber) | One training step over a batch of *trajectories* of many turns | Task instance + tool sandbox + verifier (+ a simulated user or environment dynamics) | Often only terminal and binary; sometimes per-step | Reward is delayed and credit assignment matters (your axis $Q$); rollouts are expensive, so each sampling decision costs more; the environment itself can be non-stationary (tool state, user simulator, drift). |
| Agent evaluation / red-teaming | One attack or task attempt | Task + harness | Judge or checker | The "attacker" is an adaptive agent; full-information Hedge (§3.3) and per-sequence guarantees (§3.7) are the right tools. |

**Consequences for the online-learning mappings (short version).**
1. **Arms become (task, environment configuration, horizon) tuples**, and the sampler can choose *where to spend a rollout budget*, not just which prompt. Long-horizon trajectories make the per-decision cost vary, so the budget should be counted in tokens or tool calls, not steps.
2. **Non-stationarity is structural.** The policy, the tool stack and (for generated tasks) the task generator all change. That is why individual-sequence guarantees, which assume nothing about the data-generating process, are attractive (§3.7). They bound the *loss of the sampler on the sequence that actually occurred*, whatever drove it.
3. **Delayed reward breaks the "ρ = learnability" identity in §3.1 as stated.** The identity uses a *binary, terminal* success with i.i.d. samples in a group. For agents with partial credit or per-step rewards it needs restating in terms of the variance of group returns [D, not done]. Use mixed-group rate or return variance as the practical stand-in and test it.
4. **Credit assignment and reward hacking interact.** An agent can exploit the *environment* (tool outputs, graders, state resets), not only the checker. The verifier ensemble of §3.3 should include environment-level checks (for example: the state the agent reports vs. the sandbox state).
5. **Current models are strong at math and Lean 4**, which lets you make the environment's own guarantees machine-checked (§3.6). The strongest version of the startup pitch is not "we guarantee X" but "here is a Lean-checked certificate that X holds for this environment and this sampler".

---
## 1. Current state (with sources)

### 1.1 rl-env-scaling (private repo `brando90/rl-env-scaling`, read via the GitHub connector on Dec 14)

- **Question and working form [V: README.md].** $P = f(N, C_{\mathrm{RL}}, \text{environment properties})$. Candidate axes: difficulty/learnability, coverage, target alignment, environment scale, verifier/reward quality. Fixed for phase 1: GRPO, harness, **and task-selection/curriculum** (`docs/research_overview.md`: "Dynamic task selection / curriculum is a training-policy variable… fix it initially"; `docs/HANDOFF.md`: "static / uniform unless otherwise logged").
  - Consequence: any sampler experiment below is a *separate arm or paper*, not a change to the environment-axis study.
- **Long-term coordinates [V: `docs/progress/37_universal_env_coordinates.md`].** $X_{\mathrm{env}}^{\mathrm{deep}} = (L_\pi, A, R, S_{\mathrm{eff}}, Q)$: policy-relative learnability, target transfer, reward fidelity, effective experience scale, credit-assignment structure. "Difficulty is a proxy for learnability." It already lists "learning progress" and "hint-regret teachability" as later upgrades. That is the online-learning vocabulary.
- **The ρ–H law [V: `brando90/rl-4-code-verification` README and `docs/PLAN.md`; `replication/cross_family/PREREGISTRATION.md`].**
  - ρ = admitted |leave-one-out (LOO) advantage| per million generated tokens (Eq. 5 in the paper). H = effective coverage (Eq. 6, not read by me).
  - A five-coefficient model fit at 1.7B–8B predicted untouched 14B utility curves at 2.29-point RMSE.
  - Training contract: GRPO, **unnormalized LOO advantage**, token-level loss, no KL, overlong filtering on (capped responses get zero loss weight), 4 prompts × 8 responses per step, 128 steps.
  - The 2×2 factors are *group signal* (mixed group = $0<K<G$ correct out of $G=8$) and *admission* (share of non-capped responses).
- **Cross-family replication, D11 (Llama-3.2-3B, Gemma-3-4B-PT) [V: `experiments/261213_d11_independent_verdict_and_publishability/results.md`].**
  - Effects not reproduced, and the arm is not a valid test.
  - RL did not learn: step-128 held-out gain −0.53 pp (Llama) and −1.03 pp (Gemma).
  - **1,742 of 3,072 GRPO steps (56.7%) had no response with nonzero loss weight.** Cause: all responses in mixed groups were capped (812 steps), or no group had reward variance (930 steps).
  - **18–21% of the training prompts in the low-group-signal cells have gold answers the scorer cannot parse, so they can never be rewarded.**
  - Gemma HH kept gradient flowing (about 8 active responses per step) yet its training reward fell on all 3 seeds.
- **D12 plan [V: `experiments/261213_gold_parse_fix_stall_diagnosis_d12/`].** Fixed verifier, 12,288 cap, Qwen3-4B-Base positive control. Planned, not launched; it needs the RL owner (ub9sc) and your go-ahead.
  - Measured cost per 128-step run on one L40S at a 4,096 cap: 4.02 h (Llama-3B), 5.06 h (Gemma-4B), about 15M generated tokens. Projected 10.1–15.1 L40S-h at 12,288.
  - Planning conversion used there: 1 L40S-h = 0.5 H100-h.

### 1.2 RL for code verification (`brando90/rl-4-code-verification`; bot "RL 4 Code Verification", transcript position 88–93, Dec 13–14)

- Experiment 26 (running on skampere3): 15 GRPO runs, Qwen3-1.7B, five Lean environments × 3 seeds, forecast frozen before training. Hard stop Thu Dec 17. The reproduction check passed at 11:22 PM PT (48/1,080 = 4.44%, inside the 37–69 band). Training runs expected to start about 3–5 AM PT Dec 14. As of the last transcript line I read (Dec 14, ~12:01 AM PT), no training result existed.
- Experiment 05: Qwen3-1.7B/4B/8B-Base on VeriBench V1 give kernel_binary mixed-group share 0.000 / 0.006 / 0.000, so a Lean SFT warm start is needed at every size.

### 1.3 Abundant fellowship proposal [V: Google Doc "Abundant Research Fellowship: proposal draft (private)", and Sanmi's Dec 13 reply]

- Title: "Provable reward hacking: when passing the tests is not satisfying the specification." Q1 gap between test-passing and Lean-checked specification violation, with and without visible tests. Q2 taxonomy from machine-checked counterexamples. Q3 whether a formal check or a validated judge changes which of n test-passing solutions gets selected. "This is evaluation and environment design, not RL training: the output is environments ready for Abundant's own RL runs."
- Sanmi's points that matter here: report the gap as a bracket (Lean-checked counterexamples as floor, 1 − proved-conforming fraction as ceiling); compare within task because conditioning on passing tests biases difficulty; check the base rate early (Tiny-256 gold-spec error 4.2% is about the effect size); drop the judge comparison to reduce scope; and **read the IP terms and tell Abundant about the startup, since the proposal promises environments for their RL runs.** I did not contact anyone.

### 1.4 Startup state
No startup-specific document found in these sources beyond Brando's Dec 3 email ("2 days a week… other 3 days on my RL startup"). The product angles in §4 are therefore my proposals, not a record of what you decided.

---

## 2. Dictionary: Rakhlin's objects ↔ RL-env objects

| Online-learning object | RL-env object |
|---|---|
| Round $t$ | One GRPO step (4 prompts × $G=8$ responses) |
| Decision $\pi_t \in \Pi$ | Which prompt / environment / env-mixture to train on this step |
| Reward / loss | Learning-signal mass $r_t=\tfrac1G\sum_i |A_i|\,(1-\mathrm{cap}_i)$ (a per-step version of ρ), or learning progress |
| Context $x_t$ | Current-policy summary (pass rates, length, cap rate), prompt features |
| Nature / adversary | The training policy itself (non-stationary), or a reward hacker |
| Online regression oracle | A small model predicting $p_\pi(\text{prompt})$ or $r_t$, updated on rollouts you already generate |
| Regret | Signal lost vs the best fixed sampler in hindsight (see caveats in §3.1) |
| Minimax value | Value of the designer-vs-policy game (§3.2) |
| Online-to-batch | Training-stream loss ⇒ held-out loss of the averaged iterate (§3.5) |

---

## 3. Formal setups

### 3.1 Environment/prompt selection as a (non-stationary) bandit with a learning-progress reward

**Setup.** Arms $e\in[A]$ are environments, buckets of prompts, or individual prompts. At step $t$ the sampler draws $e_t\sim q_t$. The trainer runs GRPO and returns a reward $r_t(e_t)\in[0,1]$.

**Observation [D]: ρ is the learnability score in expectation.** Take a binary reward with success probability $p=p_{\pi_t}(e)$ and $G$ i.i.d. samples. Let $K\sim\mathrm{Bin}(G,p)$ be the number correct. Under unnormalized LOO advantage $A_i=r_i-\frac1{G-1}\sum_{j\ne i}r_j$, a correct sample has $A=\frac{G-K}{G-1}$ and an incorrect one has $A=-\frac{K}{G-1}$. So
$$\sum_{i=1}^G |A_i| \;=\; \frac{2K(G-K)}{G-1}.$$
Using $\mathbb{E}[K(G-K)] = G\,\mathbb{E}K-\mathbb{E}K^2 = G(G-1)p(1-p)$,
$$\mathbb{E}\Big[\sum_i |A_i|\Big] \;=\; 2G\,p(1-p).$$
- Sanity check, $G=8$, $K=1$: one correct sample with $A=1$ and seven incorrect with $A=-1/7$ give total 2; the formula gives $2\cdot1\cdot7/7=2$ ✓.
- So the per-step reward $r_t=\frac1G\sum_i|A_i|$ has mean $2p(1-p)\le \tfrac12$.
- The cap mask multiplies each term by $(1-\mathrm{cap}_i)$, which is your "admission" factor.
- Foster et al. ("Learning to Reason at the Frontier of Learnability", arXiv 2502.12272 **[V: abstract]**) prioritize questions with high variance of success, i.e. $p(1-p)$. Bae et al. (arXiv 2504.03380 **[V: abstract]**) say expected policy improvement is lower-bounded by the variance of task-level success probabilities. I did not extract the exact theorem statement from Bae et al., so I cite only the abstract-level claim.
- Also $\Pr[\text{mixed}]=1-p^G-(1-p)^G$, so your "mixed-group rate" and ρ both peak near $p=1/2$.

**Theorems that apply (adversarial / non-stationary bandit).**
- **Exp3 [V: F–R monograph Prop 3.3, Alg 3.4].** For losses in $[0,1]^A$ fixed in advance, Exp3 with suitable $\eta$ has $\mathbb{E}[\mathrm{Reg}]\lesssim\sqrt{AT\log A}$.
- **Exp3.S, used by Graves et al. [V: arXiv 1704.03003]** for a learning-progress curriculum: a nonstationary bandit over tasks, with the reward a loss-decrease signal such as prediction gain. This is the closest published template to the idea.
- **Drift budget, minimax rate [V: Besbes–Gur–Zeevi, arXiv 1405.3316, Thm 1–2].** If total variation of the mean rewards is at most $V_T$, every policy has worst-case regret $\ge C K^{1/3}V_T^{1/3}T^{2/3}$ for Bernoulli rewards. The Rexp3 policy achieves $\le \bar C (K\log K)^{1/3}V_T^{1/3}T^{2/3}$. So the minimax regret order is $(K V_T)^{1/3} T^{2/3}$ (up to log in $K$); this is the price of non-stationarity, and no tuned heuristic can beat it in the worst case.
- **SEC [V: arXiv 2505.14970, abstract]** is the same idea for LLM RL: categories as arms, absolute advantage as reward, TD(0) updates. It is a baseline, not a theorem.

**Caveat that changes what "regret" means [D].** These bounds compare to the best fixed arm (or drifting arm) under the *realized* reward sequence. Here the reward sequence depends on your own past choices, because the policy is what changes. Regret vs. a fixed arm in hindsight is not "regret vs. the best curriculum". It is a legitimate guarantee about not wasting signal *relative to the arms' own signal levels*, but it does not certify held-out gain. The held-out link has to come from the ρ–H law (§3.1.1 and §5).

**Agentic-RL variant [D].** For multi-turn environments, define the arm as a task instance $e$ and the per-step reward as the fraction of trajectories in the group that are *neither all successful nor all failed* (mixed-group rate), or the variance of group returns when rewards are graded. The group-relative signal still vanishes when all rollouts agree, so the same "sample near the learnable frontier" logic applies, but three things differ: (i) a group of $G$ trajectories costs $G$ times a long rollout, so exploration of arms is expensive and the $\sqrt{AT}$ term is paid in expensive units; (ii) horizon and tool budget are themselves knobs (a task too long for the policy is unlearnable even if solvable), so the arm space is larger; (iii) terminal binary rewards make $p$ estimates noisier. None of these is a theorem; they are design constraints to test in E6.

#### 3.1.1 Contextual version: SquareCB / inverse gap weighting (the one I'd start with)
- **Inverse Gap Weighting [V: F–R Def 4.2, Prop 4.3].** For $\hat f\in\mathbb{R}^A$, $\mathrm{IGW}_\gamma(\hat f)(\pi)=\dfrac{1}{\lambda+2\gamma(\hat f(\hat\pi)-\hat f(\pi))}$ with $\hat\pi=\arg\max\hat f$ and $\lambda\in[1,A]$ normalizing. For every $f^\star\in\mathbb{R}^A$,
$$\mathbb{E}_{\pi\sim p}\big[f^\star(\pi^\star)-f^\star(\pi)\big]\;\le\;\frac{A}{\gamma}+\gamma\,\mathbb{E}_{\pi\sim p}\big(\hat f(\pi)-f^\star(\pi)\big)^2 .$$
- **SquareCB [V: F–R Alg 4.3, Thm 4.2; original: Foster & Rakhlin 2020, arXiv 2002.04926].** Given a class $F\ni f^\star$ (realizability), any $\gamma>0$ and any context sequence, $\mathrm{Reg}\le \frac{TA}{\gamma}+\gamma\cdot\mathrm{Est}_{\mathrm{Sq}}$ for every realization. With an online regression oracle and $\gamma=\sqrt{TA/\mathrm{Est}_{\mathrm{Sq}}(F,T,\delta)}$, $\mathrm{Reg}\lesssim\sqrt{AT\,\mathrm{Est}_{\mathrm{Sq}}(F,T,\delta)}$ w.p. $\ge1-\delta$. For finite $F$ (averaged exponential weights) $\mathrm{Est}_{\mathrm{Sq}}\lesssim\log(|F|/\delta)$, so $\mathrm{Reg}\lesssim\sqrt{AT\log(|F|/\delta)}$.
- **Why it fits.** The theorem holds for *arbitrary* context sequences, so you can put a summary of the current policy into $x_t$ (pass rates, cap rate, mean length, step). The non-stationarity is then absorbed into the context, and the only assumption is that the *conditional mean* reward $f^\star(x_t,e)$ is realizable by your regressor. Regret is then against the best *context-dependent* choice, which is a much stronger benchmark than a fixed arm.
- **Why this addresses D11.** IGW never sets $p_t(e)=0$ for any arm but puts mass on arms with high predicted signal, so every step has a fair chance of landing mixed, uncapped groups. The regression oracle is trained from rollouts you generate anyway, so there is no extra generation.
- **Many arms.** For individual prompts $A$ is in the thousands, so the $\sqrt{A}$ factor is bad. Use the structured version below, or bucket prompts by predicted $p$ (e.g., 10 bins) and sample prompts uniformly within a bin.

**Structured arms [V: F–R Prop 5.5, Prop 5.12].** If $f(x,e)=\langle\phi(x,e),g(x)\rangle$ with $d$-dimensional features $\phi$, then $\sup_x\mathrm{dec}_\gamma(F(x,\cdot))\lesssim d/\gamma$, giving $\mathrm{Reg}\lesssim\sqrt{dT\,\mathrm{Est}_{\mathrm{Sq}}}$, independent of the number of arms.
- Natural features: pre-RL coordinates already measured in the project (mean success, mean length, cap rate, q_mixed, a prompt embedding). That is exactly "arms are described by what you can measure before RL".

#### 3.1.2 Coverage warning [D]
A pure signal-maximizer concentrates on $p\approx1/2$ prompts and collapses the coverage H that the ρ–H law says matters. Two fixes: (a) IGW's built-in exploration plus a floor $q_t(e)\ge\epsilon/A$; (b) make the *meta-objective* the law itself: choose $q$ to maximize the predicted held-out utility $U(\rho(q),H(q))$ from the fitted five-coefficient model, using the bandit only to estimate ρ. This is "forecast-guided sampling" and is the most startup-relevant combination (§4). Whether $U$ is well-behaved enough to optimize is **[U]**.

### 3.2 Environment generation as a game against the policy: regret-based UED vs. Rakhlin minimax

**Definitions.** Policy $\pi$, environment parameter $\theta$, utility $U(\pi,\theta)$. UED asks the designer for a distribution $\Lambda$ over $\theta$.
- *Maximin:* the designer picks $\theta$ to minimize the policy's utility, $\pi^{\mathrm{MM}}\in\arg\max_\pi\min_\theta U(\pi,\theta)$; it favors unsolvable environments.
- *Minimax regret:* $\mathrm{Reg}(\pi,\theta)=\max_{\pi'}U(\pi',\theta)-U(\pi,\theta)$, $\;\pi^{\mathrm{MR}}\in\arg\min_\pi\max_\theta\mathrm{Reg}(\pi,\theta)$ is the policy that is least regretful in the worst environment; the designer plays the max side, and the induced designer distribution is $\Lambda^{\mathrm{MR}}$.
- **PAIRED [V: arXiv 2012.02096 Thm 1].** If outcomes are SUCCESS/FAILURE with the stated reward-gap conditions, and some policy succeeds on every $\vec\theta$ on which any policy can succeed, then the minimax-regret policy has that property. This is the formal reason regret-based design avoids unsolvable levels, and the same paper notes domain randomization and maximin fail this property. (Stated at the equilibrium; PAIRED itself has no finite-time guarantee.)
- **ACCEL [V: arXiv 2203.01302, abstract].** Regret-based curriculum with level editing; claims to keep the equilibrium-robustness benefits of earlier regret-based methods.

**Where Rakhlin enters.**
- **Minimax value and the learnability condition [V: Rakhlin–Sridharan notes, Prop 26.3, Thm 26.5].** If the one-round minimax theorem fails for $(\Delta(F),\Delta(Z),\mathbb{E}\ell)$, regret is lower-bounded by a constant, so the problem is not learnable. Conversely Thm 26.5 gives the minimax theorem for convex–concave bounded losses (proved from exponential weights). For finite pools of environments and policies, mixed strategies make the game bilinear, so the value exists and a no-regret learner finds it.
- **Finite-time version for a finite environment pool [D, built on V: Lemma 18.1 of R–S notes; Prop 2.4 of F–R].** Let the designer run exponential weights over the $N$ environments with loss $-\widehat{\mathrm{Reg}}_t(e)\in[0,1]$ rescaled. Then for *any* sequence of regrets (including those generated by a learning policy), the designer's average is within $\sqrt{\ln N/(2n)}$ of the best fixed mixture in hindsight, in expectation. That is a finite-time guarantee PAIRED lacks, for a restricted (finite, full-information) designer.
- **A practical LLM regret estimate [D].** Use $\widehat{\mathrm{Reg}}(e)=p_{\mathrm{ref}}(e)-p_\pi(e)$ where the reference is a stronger policy: best-of-$k$, a larger sibling model, or the same model with a hint (the repo's "hint-regret teachability" in doc 37 is this).
  - Zero when the environment is solved ($p_\pi\approx1$) or unsolvable *by every policy* ($p_{\mathrm{ref}}=p_\pi=0$), and large exactly on learnable-but-not-yet-learned prompts.
  - **This is the free lunch for QA:** your 18–21% unrewardable prompts in D11 have $p_{\mathrm{ref}}=p_\pi=0$ for any scorer, so a regret-based sampler never trains on them, and a regret audit would have flagged them without reading the verifier.
  - Failure mode: if the reference is also wrong (a shared verifier bug can make a *wrong* answer the reference), regret is zero for the wrong reason. The check is only as good as the reference being independent of the bug.

### 3.3 Reward-hacking-robust environments: a full-information expert-advice game

**Setup [D].** A pool of $N$ verifiers $v\in\mathcal V$ (visible tests, hidden tests, Lean spec check, judge, fuzzer). A spec-level truth $R_{\mathrm{spec}}$ exists on a subset (Lean-checked). The "hack gap" of verifier $v$ on solution $y$ is
$$h(v,y)=R_v(y)-R_{\mathrm{spec}}(y)\in[-1,1]\;\;(\text{clip to }[0,1]\text{ for the one-sided hack loss}).$$
Each round the designer picks $q_t\in\Delta(\mathcal V)$ and the attacker (the policy being trained, or a red-team agent) produces solutions $y_t$.

**Why this is *full information*:** after each attack you can run *every* verifier on $y_t$ (it is cheap compared to generating), so the designer observes $h(v,y_t)$ for all $v$. Use Hedge/exponential weights, not Exp3.

**Guarantee [V: R–S Lemma 18.1; F–R Prop 2.4, same statement].** Exponential weights with losses in $[0,1]$ over $N$ experts guarantees
$$\mathbb{E}\Big[\tfrac1n\sum_t \ell_t(v_t)\Big]-\min_{v}\tfrac1n\sum_t\ell_t(v)\;\le\;\sqrt{\tfrac{\ln N}{2n}},$$
"no matter how the sequence is chosen" (R–S wording). Applied with $\ell_t(v)=h^+(v,y_t)$, the verifier mixture's average hack gap is within $\sqrt{\ln N/(2n)}$ of the best single verifier *in hindsight against the realized attacks*.
- **Honest limits.** (i) The attacker adapts to $q_t$ because the policy learns from the mixture. The lemma as stated in the notes covers arbitrary sequences; I did not verify the version for attackers that react to the learner's distribution, which holds for full-information Hedge in the standard analysis **[U]**. (ii) The bound is relative to the best single verifier; it says nothing if *all* verifiers share a blind spot (this is Sanmi's point that "tests and proofs nearly agree" on Tiny-256). (iii) Mixing only helps when exploits do not transfer across verifiers; measure transfer first.
- **Sanmi's bracket fits.** Floor = Lean-checked counterexample rate; ceiling = 1 − proved-conforming fraction. The bracket is the hack-gap evaluation; the Hedge mixture is how to pick which verifier to train against.
- **Lean as an unhackable verifier class in the Hedge ensemble [D].** Put the Lean-checked specification check in the ensemble as one expert. Its *one-sided* property matters: in the proposal, the specification-coverage prover accepted 0 of 499 known-false specifications (95% upper bound 0.8%) and proved 466 of 466 known-true rewrites (see §1.3). So a Lean *pass* is a proof of the statement as formalized, while a Lean *failure* means "not verified", not "wrong". Consequences: (i) define the hack loss on *passes*: a verifier is hacked when it passes a solution that is Lean-refuted (Lean-checked counterexample). (ii) The Lean expert then has hack loss 0 on refuted solutions by construction, so in hindsight the best expert is at least as good as Lean, and Hedge's guarantee says the mixture is within $\sqrt{\ln N/2n}$ of it. (iii) But the mixture can be *worse* than Lean alone only in that Lean abstains often (misses), which lowers its reward signal; that is a coverage problem, not a soundness problem, and it is why a mixture with cheaper verifiers can still be useful. (iv) "Unhackable" holds for the *formalized* statement only: a translation error from Python to Lean, or a weak gold specification, is outside the guarantee (the proposal plans to replay every counterexample on the original Python for this reason). Sanmi's bracket (Lean-checked counterexamples as floor, 1 − proved-conforming as ceiling) is the right way to report it.
- **Cost-aware variant [D, U].** Add verifier cost as a constraint; this becomes online learning with budgets (not covered by the cited results).

### 3.4 Decision-Estimation Coefficient: which environment families are efficiently searchable

**Formal objects [V: F–R Def. 5.2, eq. (5.15)–(5.16), Thm 5.1].** For decision set $\Pi$ and model class $F$ (here: $\Pi$ = candidate environments/samplers; $F$ = possible reward functions),
$$\mathrm{dec}_\gamma(F,\hat f)=\min_{p\in\Delta(\Pi)}\max_{f\in F}\;\mathbb{E}_{\pi\sim p}\Big[f(\pi_f)-f(\pi)-\gamma\big(f(\pi)-\hat f(\pi)\big)^2\Big],\qquad \mathrm{dec}_\gamma(F)=\sup_{\hat f\in\mathrm{co}(F)}\mathrm{dec}_\gamma(F,\hat f).$$
E2D guarantees $\mathrm{Reg}\le \mathrm{dec}_\gamma(F)\,T+\gamma\,\mathrm{Est}_{\mathrm{Sq}}$ for every realization, which for finite $F$ gives $\mathrm{Reg}\lesssim\inf_\gamma\max\{\mathrm{dec}_\gamma(F)T,\ \gamma\log(|F|/\delta)\}$.
- **MAB: [V Prop 5.2]** $\mathrm{dec}_\gamma=\frac{A-1}{4\gamma}$, attained by $\mathrm{IGW}_{2\gamma}$. **Linear: [V Prop 5.5]** $\mathrm{dec}_\gamma\lesssim d/\gamma$ (and $\gtrsim d/\gamma$).
- **Lower bound [V: Thm 8.1].** For any $T$-round algorithm, $\sup_{M\in\mathcal M}\mathbb{E}\,\mathrm{Reg}(T)/T\ge \frac18\,\mathrm{dec}^{\mathrm c}_\varepsilon(\mathcal M)-6\varepsilon-\frac1T$ at $\varepsilon=\frac{1}{24\sqrt T}$. The monograph's gloss: "whatever is lost relative to the minimax regret is lost in estimation, not in exploration".
- **Cheating code [V: Prop 5.3].** $\mathrm{dec}_\gamma\lesssim\log^2 A/\gamma$ on a class where UCB and posterior sampling incur $\sqrt{AT}$ regret. Informative side feedback makes exploration cheap even when reward is rare.

**How I would use it for environments (and what I am *not* claiming).**
- Define the class $F$ by the features you can measure pre-RL. If per-environment signal is (approximately) linear in $d$ measured features, then §3.1.1 says search regret scales as $\sqrt{dT\,\mathrm{Est}}$ with no dependence on the number of environments. That is a precise statement of "environment families with few measurable, predictive axes are cheap to optimize". Your five-coefficient law suggests $d\approx5$ **[U: the law predicts held-out gain, not per-prompt signal, so this link is a hypothesis]**.
- Sparse binary kernel rewards (mixed-group share 0.000 at 1.7B on VeriBench) are the regime where the DEC would be large and Thm 8.1 says no sampler helps; densify (decomposed families, partial-credit factors) or warm start. This is a *qualitative* reading: I have not computed a DEC for the Lean environment class, and the monograph's examples are for classes with explicit structure.
- Practical output: "searchability report" = the smallest $d$ and the Est curve of a regressor predicting per-prompt signal from features. If a regressor cannot beat constant, no sampler can beat uniform by much (a consequence of the same decomposition, not a separate theorem).

### 3.5 Online-to-batch for evaluating environment quality

**Theorem [V: F–R Prop 2.2; R–S Lemma 28.1].** For i.i.d. data and loss convex in the prediction, the averaged iterate $\bar f=\frac1T\sum_t \hat f^t$ satisfies $\mathbb{E}\,\mathcal{E}(\bar f)\le\frac1T\mathbb{E}[\mathrm{Reg}_{\mathrm{OL}}]$.
- Key mechanism in the proof [V]: the cumulative loss on fresh samples is a sum of out-of-sample errors.
- **Usable part for LLM RL [D].** If each step uses a *fresh* prompt from the environment distribution $\mathcal D_e$, the reward at step $t$ satisfies $\mathbb{E}[r_t\mid\mathcal H_{t-1}]=J_{\mathcal D_e}(\pi_t)$ (progressive validation). So the training-reward curve is an unbiased trace of the policy's performance **on $\mathcal D_e$**, for free. Only the convexity/averaging step of the theorem fails for LLM policies (non-convex; you can't average policies, except by weight averaging, which has no guarantee here **[U]**).
- **What this buys the startup:** a per-environment quality score from the training stream itself, plus the *gap* between train-stream performance and held-out performance on the target. That gap estimates your alignment axis $A$.
- **Agentic note [D].** For multi-turn agents the training stream is a sequence of trajectories whose tasks may be drawn from a changing distribution (generated tasks, curriculum), so "fresh sample from $\mathcal D_e$" may fail. The train-stream estimate is then unbiased only for the distribution actually sampled at that step; log the sampling distribution, and compare against a *fixed* held-out panel of target tasks. D11 is the failure case: Llama HH had positive training-reward slopes on all three seeds but a held-out change of −1.07 pp, i.e. a large train/target gap that the fresh-sample estimate would have flagged.

---

### 3.6 Exploiting that current models are strong at math and Lean 4

The ideas above become much more useful if the environment's guarantees are *machine-checked*. Current frontier models are strong at math and at Lean 4, and your own work already uses Lean as a checker (VeriBench, the Abundant proposal). Three uses, in increasing order of ambition. All are proposals [D/U] unless tagged otherwise.

**3.6.1 Lean-verified environments and rewards.**
- *Verified tasks:* an environment instance is a task plus a formal specification plus, where possible, a proof that the task is solvable (a reference solution checked by Lean) or a machine-checked statement of what "solved" means. This directly attacks the D11 failure where 18–21% of training prompts in the low-signal cells could never be rewarded: a task whose reference cannot be checked is rejected before RL.
- *Verified rewards:* use Lean acceptance as the reward where the task is formal, and Lean-checked counterexamples as the negative label where it is not. Rewards are then exact when they fire. The weakness is sparsity: kernel_binary mixed-group share was 0.000/0.006/0.000 for Qwen3-1.7B/4B/8B-Base on VeriBench V1 (§1.2), so a Lean reward needs a warm start or decomposed partial credit. Soundness is one-sided (§3.3).
- *Agentic environments:* for tool-using agents, the analogue is a formal model of the tool/environment state machine and invariants (for example "no irreversible action without confirmation"), checked against the recorded trace. Feasibility depends on how much of the environment can be formalized **[U]**.

**3.6.2 Models proving regret and learnability bounds for environment samplers.**
- Use a strong model to *write* Lean proofs of the sampler guarantees in this document, and the Lean kernel to check them. The proof is then a certificate you can hand to a customer, independent of which model produced it.
- Feasibility evidence from this box **[L]**: there is a Lean 4 + Mathlib project at `lean/` (Lean toolchain v4.36.0, created by another worker in this session). I compiled `CoverPotential.lean` (exit code 0; one deprecation warning) and checked that its theorems `cover_total` and `q_mem_unit` depend only on the standard axioms `propext`, `Classical.choice`, `Quot.sound`, with no `sorry`. `cover_total` proves the core of Cover's lemma: if the average of φ over fair coin flips is at least 1/2, then on every sequence of length $n$ the potential-based predictor's total expected mistakes are at most $n\,\phi(y)$. `Cover.lean` in the same folder also compiled (exit code 0) with the same axiom list.
- **Caveat on what is formalized:** the Lean statement of `cover_total` takes the hypothesis that the average is at least 1/2 but, as written, does *not* take the bounded-difference (stability) hypothesis; stability is what guarantees the strategy is a legal probability, and it is stated separately as `q_mem_unit` (the hypothesis is that the scaled difference is at most 1). So the formalized core is the telescoping argument, and a full statement of the lemma needs the two joined. I did not modify those files.
- *Candidate theorems to formalize next* (all finite, algebraic, and small): (i) the Hedge regret bound of R–S Lemma 18.1; (ii) the inverse-gap-weighting inequality, F–R Prop 4.3; (iii) the identity $\mathbb{E}\sum_i|A_i| = 2Gp(1-p)$ of §3.1; (iv) the Exp3 bound is harder because it needs expectation over importance weights. Effort is a guess: days for (i)–(iii) with a strong model plus a human reviewer **[U]**.
- *What this buys:* the startup can publish "this sampler's regret bound is Lean-checked", and the customer's own checker verifies it. It does not prove that the *assumptions* (realizability, stationarity of the loss) hold for their environment; see the differential-testing idea in your handwritten notes, which is a separate way to probe assumptions **[U: not developed here]**.

**3.6.3 Lean as an unhackable verifier class.** Covered in §3.3: Lean is the one expert whose *passes* are proofs, so its one-sided hack loss is zero. Use it as the anchor of the Hedge ensemble and as the ground truth for evaluating the other verifiers, reporting the bracket.

**3.6.4 LLM-proposed potentials.** In §3.7 the guarantee depends on choosing a potential φ. A strong model can propose φ (for example, "fraction of steps with no reward variance") and Lean can check stability and $\mathbb{E}\phi\ge 1/2$. The sibling memo `potential-functions-post-putnam-axiom.md` (direction D4, "PotentialBench") develops this; I did not check its claims.

---

### 3.7 Cover's 1965 potential-function lemma, and individual-sequence guarantees

#### 3.7.1 Statement

**Sources [V].** Rakhlin's MIT 6.883 Lecture 1 notes (local: `rakhlin-library/mit-6.883-2016/lecture01.pdf`), Lemma 1 and Corollary 2, citing Cover 1965 ("Behaviour of sequential predictors of binary sequences", Proc. 4th Prague Conf.); and Rakhlin–Sridharan notes, Prop. 2.1 and §25.2. I also read Cornell CS 6783 Lecture 2 (Fall 2025), which states the lemma in "number of mistakes" units.

**Setup.** Rounds $t=1,\dots,n$; bits $y_t\in\{\pm1\}$. The learner outputs a randomized prediction with mean $q_t\in[-1,1]$ (probability $\tfrac{1+q_t}{2}$ of $+1$), so the probability of a mistake is $\tfrac{1-q_ty_t}{2}$ [V: lecture 1 uses $\mathbf 1\{\hat y\ne y\}=\tfrac12(1-\hat y y)$]. Write $\ell(A;y_1,\dots,y_n)$ for the expected *fraction* of mistakes.

**Stability.** $\phi:\{±1\}^n\to\mathbb R$ is stable if flipping any one coordinate changes it by at most $1/n$ [V: lecture 1, eq. (1)].

> **Lemma 1 (Cover 1965) [V: lecture 1].** If $\phi$ is stable and $\mathbb{E}\phi = 1/2$ under the uniform distribution on $\{±1\}^n$, then there is a randomized algorithm $A$ with $\ell(A;y_1,\dots,y_n)=\phi(y_1,\dots,y_n)$ for every sequence.
>
> **Corollary 2 [V: lecture 1].** For stable $\phi$ with $\mathbb{E}\phi\ge 1/2$, there is a randomized algorithm making, on average over its own randomization, a fraction of mistakes at most $\phi(y_1,\dots,y_n)$, for every sequence.
>
> **Necessity [V: lecture 1; R–S Prop 2.1].** If $\mathbb{E}\phi<1/2$ no algorithm can achieve the bound, because on fair coin flips every algorithm has expected mistake fraction $1/2$. R–S Prop. 2.1 states the "if and only if" for the stable case.

**The algorithm [V: lecture 1, eq. (5)].** Let $\phi_t(y_{1:t})=\mathbb{E}_{\epsilon_{t+1:n}}\phi(y_{1:t},\epsilon_{t+1:n})$ be the potential of the prefix, averaging φ over *uniform random future coin flips*. Then
$$q_t(y_{1:t-1}) \;=\; n\Big(\phi_t(y_{1:t-1},-1)-\phi_t(y_{1:t-1},+1)\Big).$$
Lecture 1's reading [V]: "the prediction should be biased towards that label whose potential (under a random evolution of future) is higher", and the coin flips for the future are justified "even though the sequence ... will continue to evolve in reality in an arbitrary way on which we place no stochastic assumptions", a "fortuitous consequence of our choice of an equalizer strategy".

**Equalizer [V: lecture 1].** $q_t$ is chosen so that the quantity "loss plus change of potential" is the same whichever bit Nature plays: the adversary's choice does not matter, so no stochastic assumption is needed. R–S notes use the same idea via relaxations (§25.2, eqs. (25.7)–(25.10)) and call the i.i.d. coin-flip strategy of the adversary an "equalizer strategy" in the lower-bound direction (p. 57).

**Exact identity [D from V].** The proof gives, for the equalizer strategy and stable φ, $\ell(A;y)=\phi(y)+\tfrac12-\mathbb{E}\phi$ for every $y$ (telescoping; the sibling memo states the same identity and reports a numerical check in `checks/cover_lemma_check.py`, which I did not rerun). The Lean theorem `cover_total` (§3.6.2) machine-checks the inequality direction.

**Units.** In "number of mistakes" units, stability is a change of at most 1 and the threshold is $n/2$ (Cornell lecture 2, Lemma 2 [V]); the strategy there is $q_t=\tfrac12+\tfrac12\mathbb{E}[\phi(\dots,-1,\dots)-\phi(\dots,+1,\dots)]$, which is the same formula.

#### 3.7.2 Why this is different from the guarantees used above

- Hedge, Exp3, SquareCB and the DEC bounds in §3 are *worst-case over sequences* (or depend on a realizability assumption for the reward model). They give one number for all sequences.
- Cover's lemma gives a **per-sequence** bound $\phi(y)$ that can be small on the sequences you care about and large elsewhere. The only price is that φ must be stable and average at least $1/2$ under coin flips: you cannot be good everywhere, but you can choose *where* to be good [V: lecture 1 makes this point about sequences "produced by humans"].
- No assumption is made on how the sequence is generated: it may be adversarial, adaptive, or non-stationary. This matches the "individual sequences" framing of the R–S notes.

#### 3.7.3 Where it applies to RL environments and agents (2026 setting)

**A. Environment sampler against a non-stationary policy: per-sequence guarantees.**
- *Binary reduction [D].* Cover's lemma is about predicting bits. To use it for a sampler, first reduce to a binary event per step, for example $y_t=+1$ if step $t$ produced a usable learning signal (a mixed, uncapped group) and $-1$ otherwise, or "did the environment produce signal above a threshold". Then a "sampler" that has to *predict* or *bet on* whether the next environment will be productive is a bit predictor, and φ can encode the target mistake rate.
- *What is guaranteed.* If φ is stable and $\mathbb{E}\phi\ge1/2$, the equalizer strategy has expected mistake fraction $\le\phi(y)$ on **every** realized sequence of signal events, including sequences generated by a policy that is learning, drifting, or being adversarially perturbed by the environment. There is no need to assume the policy's learning curve is stationary or has bounded drift (contrast Besbes–Gur–Zeevi, §3.1, which needs a variation budget).
- *Limits [D].* (i) This is a guarantee about *prediction of* signal, not about *choosing* the best environment: the lemma is for full-information bit prediction, while a sampler observes the signal only for the environment it picked (bandit feedback). Extending potential arguments to bandit feedback is not covered by the sources I read **[U]**. (ii) The reduction throws away graded signal (ρ). (iii) The horizon $n$ must be fixed in advance for the basic statement.
- *Choosing φ.* Make φ small on sequences where the signal is predictable from the recent past (for example, "signal present in long runs"), and large on sequences that look like coin flips. A frontier model can propose such φ and Lean can check stability and the average condition (§3.6.4).

**B. Non-stationary curricula as sequences.** A curriculum is a sequence of environment choices; the realized sequence of per-step signals is arbitrary. A per-sequence bound of the form "loss ≤ φ(sequence)" would say: *if the sequence of signals turns out to be predictable, the sampler did well; if not, the bound degrades gracefully*. This is the adaptive-bound idea in R–S §25.1 (bounds that depend on the sequence) [V: the section heading and eqs. (25.1)–(25.2) exist; I did not read the theorems there].

**C. Reward-hacking detection as sequential prediction.** Treat "did this rollout exploit the verifier" as a bit to be predicted from earlier rollouts. A per-sequence guarantee gives a detector whose error is controlled on whatever sequence of attacks the agent produces, without assuming attacks are i.i.d. Combine with the Lean anchor of §3.3 for labels.

**D. Agent evaluation under distribution shift.** When evaluating long-horizon agents, tasks arrive as a sequence that may be contaminated or adaptively chosen. Individual-sequence guarantees avoid the i.i.d. assumption behind held-out evaluation. (The sibling memo discusses contamination for Putnam-AXIOM; I did not check it.)

**E. What does *not* transfer.** Regret against a comparator (best fixed environment) is not what Cover's lemma gives; it bounds mistakes against a designed φ. For regret, use Hedge/Exp3 (§3.1, §3.3).

---


## 4. Product angles (startup)

What a customer buys is, I would argue, **less wasted RL compute and a smaller reward-hacking risk, with a number attached**. The theory gives the following selling points, each with the strongest honest statement.

1. **Curriculum-as-a-service with an exploration guarantee (§3.1).** Pitch: "we sample your training prompts so that, over a run, the signal you get is within $O(\sqrt{AT\,\mathrm{Est}})$ of the best context-aware sampler." Honest caveat: it certifies *signal*, not held-out gain, and only under realizability. State it that way or it will not survive a technical buyer.
2. **Pre-RL forecast + sampler.** Use the ρ–H forecast (RMSE 2.29 points on 14B math) to choose the *mixture*, then run the bandit to track it online. This is the measure → model → intervene arc stated in `docs/progress/11_mvp_claim_and_prediction.md`. It is only sellable after it works in a second domain (Lean/code), which is exactly what Experiment 26 and D12 test.
3. **Environment audit ("regret report").** For each customer environment: fraction unsolvable by every reference ($p_{\mathrm{ref}}=p_\pi=0$), fraction already solved, fraction in the learnable band, and the hack-gap bracket (Lean-checked floor, proved-conforming ceiling) where a spec exists. The D11 verifier bug is a ready case study (16–38% of cell prompts with changed reward semantics, 18–21% never rewardable), though only after D12 confirms the fix.
4. **Verifier portfolio with a regret bound (§3.3).** "A mixture of checks whose average hack gap is within $\sqrt{\ln N/2n}$ of your best single check against the attacks we actually found." Valid only against the attacks observed; say so.
5. **Searchability / "will RL work here" gate (§3.4).** Before spending the RL budget, report whether per-prompt signal is predictable from features and whether the mixed-group share is above a viability threshold (the code-verification repo already uses 0.05). That is a defensible, cheap product (CPU plus a G=8 probe).

6. **Lean-certified environments and samplers (revision 2).** Sell environments whose tasks and rewards carry Lean-checked specifications, and sampler guarantees with a Lean-checked proof (§3.6). The customer can verify the certificate without trusting the vendor. Honest limit: the certificate covers the theorem, not the fit of its assumptions to the customer's environment.
7. **Agentic-environment audit.** Extend the regret report of item 3 to multi-turn tool-using environments: unsolvable-task fraction, learnable-band fraction, and tool/state-level exploit checks.

**IP/conflict note, from Sanmi's email:** he told you to read the Abundant IP terms and disclose the startup because the proposal promises environments for their RL runs. The ideas above sit close to that, so settle the scope before building product pieces that overlap with the Abundant deliverable.

---

## 5. Experiments (E1–E5 from revision 1; E6–E7 added in revision 2)

**Common cost basis (measured, from D11/D12 notes above):** about 4.0–5.1 L40S-h per 128-step run at a 4,096 cap (about 15M generated tokens); 10–15 L40S-h at 12,288; 1 L40S-h = 0.5 H100-h; per-checkpoint G=1 eval 0.37–0.40 L40S-h. For Qwen3-1.7B I assume 0.5–0.8× of the 3–4B run cost **[U]**. The repo rule is not to launch RL until the model's coordinates are committed and, for D12, until you and the RL owner give the go. Experiments 2–5 below respect that; Experiment 1 needs no GPU.

**E1. Offline sampler replay and the ρ identity (CPU only; hours).**
- Purpose: check $\mathbb{E}\sum|A_i|=2Gp(1-p)$ against stored G=8 probes, and measure how many 4-prompt batches would have mixed, uncapped groups under each sampler, holding the policy fixed (static approximation).
- Samplers: uniform; top-$k$ by $\hat p(1-\hat p)$ (Foster et al.); IGW/SquareCB on a regressor of $p$ from pre-RL features; Exp3.S over difficulty bins.
- Metrics: mean active responses per step (compare with D11's 3.2/0.02/1.9/1.7 for Llama steps 113–128), fraction of empty-loss steps (D11 overall 56.7%), identity error.
- Compute: CPU; **[U]** needs the per-prompt probe tables (the D12 README says the panels are on Sherlock/SNAP, gitignored).

**E2. Four samplers, one fixed GRPO contract, math (needs the D12 positive control to pass first).**
- Design: Qwen3-1.7B-Base after the repo's warm start; arms = uniform, $p(1-p)$ top-$k$, SquareCB-IGW, Exp3.S over bins; 3 seeds → 12 runs; same budget in generated tokens.
- Metrics: held-out pass@1 gain ΔP on the 1,000-prompt panel at matched tokens (primary); active responses per step; empty-loss step fraction; train-stream vs held-out gap (§3.5); sampler's coverage H of the visited set.
- Compute: 12 runs × (2.5–5 L40S-h) + 7 checkpoint evals × 0.4 ≈ 70–95 L40S-h ≈ 35–48 H100-eq h at a 4,096 cap; roughly 2.5–3× that at 12,288.
- Pre-registered decision: SquareCB beats uniform only if ΔP differs by ≥ 2× pooled seed SD (the repo's own rule style). With 3 seeds, D11 had a minimum detectable factor effect of about 1.7–2.0 pp, so do not expect to resolve small gains.

**E3. Regret audit as environment QA (cheap; G=8 probes plus a reference).**
- Design: on the 4,000-prompt construction pool compute $\widehat{\mathrm{Reg}}=p_{\mathrm{ref}}-p_\pi$ with a stronger reference (e.g., Qwen3-8B/14B or best-of-32) under *both* the v1 and v2 gold-parse scorers.
- Metrics: recall/precision of "$p_{\mathrm{ref}}=p_\pi=0$" for prompts where v1 and v2 gold semantics differ (ground truth is known: 1,301 of 4,000 construction prompts, per D12); fraction of prompts with $\widehat{\mathrm{Reg}}>0$; agreement with the pre-RL difficulty bands.
- Compute: D12 prices probes A–D at about 13 H100-h per mid model at 4,096 (×1.65 at 12,288), so roughly 15–25 H100-h per model. Run it for Qwen3-1.7B and one reference.
- Expected failure: a reference sharing the same parse bug will also score zero; test with the fixed scorer for the reference.

**E4. Lean-environment bandit after Experiment 26 (offline first).**
- Design: use Exp 26's five environments and per-step logs; replay Exp3.S and IGW against each environment's own logged ρ-signal sequence (oblivious approximation, since each run's trajectory is tied to its environment). Then, if signal differs across environments, one online mixed-environment run with a bandit over the five.
- Metrics: does the bandit's weighting rank environments the way the frozen ρ–H forecast does (Kendall τ over the 5; the repo uses exact permutation p over 24 orders for 4 items, here 120 orderings); regret of the replay vs. best fixed environment.
- Compute: offline replay ≈ 0 GPU. The online run costs the same per run as Experiment 26's runs (I do not have that figure; ask the RL 4 Code Verification bot). Gate: the 1.7B Lean runs must show nonzero mixed-group share first (Experiment 05 says kernel_binary share was 0.000 without SFT).

**E5. Hedge over verifiers on the Abundant task set (Tiny-256).**
- Design: verifiers = visible tests, hidden tests, Lean spec check, (judge only if validated). Run agents with/without visible tests over 256 tasks × 4 rounds, running all verifiers on every output; Hedge picks $q_t$; compare the mixture's hack gap to each fixed verifier.
- Metrics: hack-gap with Lean-checked counterexample floor and proved-conforming ceiling (Sanmi's bracket); within-task comparison; transfer of exploits across verifiers (the key unknown); translation-error rate.
- Compute: about 2,048 frontier-agent runs (256 × 2 conditions × 4 rounds) plus CPU for Lean; the cost is dominated by API spend, which I cannot estimate without current pricing **[U]**. Start with the base-rate check Sanmi asked for (hardest tasks first), because gold-spec error 4.2% is about the size of the effect.

**E6. Agentic sampler on multi-turn environments (new in revision 2).**
- Design: pick a multi-turn, tool-using task family that already has a runnable harness and a terminal verifier (for example a Lean or code environment with tool calls; the repos list SWE/computer-use/cyber as later domains). Arms = task buckets by horizon and starting success. Compare uniform, mixed-group/return-variance top-$k$, and IGW on a regressor that uses trajectory features. Use a small open model with an agent harness; 3 seeds.
- Metrics: held-out task success gain at matched *token/tool-call* budget (primary); fraction of groups with no reward variance; cost per usable group; horizon-stratified results.
- Compute [U]: agentic rollouts are longer than the math runs, so cost per run is plausibly several times the 4–5 L40S-h of a 128-step math run; measure on a pilot of 1 run before committing. Gate: a positive control showing the harness learns at all.

**E7. Per-sequence (Cover) guarantee for signal prediction, and a Lean certificate (new in revision 2).**
- Design (CPU + Lean, no RL needed): from stored per-step logs (D11, Experiment 26 once finished) build the binary sequence $y_t\in\{\pm1\}$ = "step $t$ had a usable learning signal". Define candidate potentials φ (constant 1/2; imbalance $\min\{\bar y,1-\bar y\}+C/\sqrt n$; a potential that rewards runs of predictable signal). Check stability and $\mathbb{E}\phi\ge1/2$ by enumeration for small $n$ or Monte Carlo for larger $n$; run the equalizer strategy and compare its mistake fraction with φ(y) on each log.
- Metrics: empirical mistake fraction vs φ(y) per log (should never exceed it, up to Monte Carlo error of the conditional expectations); stability margin; how often the guarantee is vacuous (φ ≥ 1/2 on the observed sequence).
- Lean part: extend the existing CoverPotential.lean core by joining stability with the telescoping argument, then formalize Hedge (R–S Lemma 18.1) and the identity $\mathbb{E}\sum_i|A_i|=2Gp(1-p)$. Metric: compiles with no sorry, axiom list only propext, Classical.choice, Quot.sound. Compute: CPU/minutes for Lean; model-proposal cost is API spend [U].
- Honest limit: this tests a *prediction* guarantee on logged sequences, not a guarantee on the sampler's choices (bandit feedback), see §3.7.3 A.

---

## 6. Risks and open problems

1. **Regret ≠ held-out gain.** All bandit guarantees are about the signal proxy. D11 shows signal can flow and held-out still fall (Gemma HH, Llama HH). The proxy–target link must be tested (E2), not assumed.
2. **Non-stationarity and policy dependence.** Rewards depend on the policy that the sampler is shaping. Contexts absorb part of this (§3.1.1), but realizability may fail. The monograph cites misspecification-adaptive refinements (Foster, Gentile, Mohri, Zimmert [81]); I did not read them, so I have no misspecified bound **[U]**.
3. **Coverage collapse and breaking the ρ–H law.** The law was fit under uniform sampling within controlled cells. A sampler changes the training distribution, so out-of-law behavior is possible. Mitigation: floors and forecast-guided objective (§3.1.2).
4. **Estimation noise in $\hat p$.** G=8 gives a very noisy $p$ estimate; selecting on noisy $\hat p(1-\hat p)$ is subject to winner's-curse bias.
5. **Capped-response interaction.** Masking capped responses already biases updates toward short answers (D11); a sampler that chases signal mass can amplify length effects. Track the cap rate as a first-class metric.
6. **Positive control missing.** D11 shows RL did not learn under the relaxed contract; every sampler experiment is uninformative until D12's positive control passes.
7. **Verifier-bug confound.** Regret QA (§3.2) fails if the reference shares the bug. The same applies to Hedge verifiers if all share a spec error.
8. **Mixing verifiers may not reduce hacking** if exploits transfer; measure transfer first (E5).
9. **Theory vs product claims.** The $\lesssim$ bounds hide constants; "within $\sqrt{\cdot}$ of the best fixed X in hindsight" is a statement relative to that X. Do not sell it as a guarantee on model quality.
10. **Citation/version risk.** Theorem numbers refer to the arXiv 2312.16730v3 PDF in the library (its header says v3, 4 Dec 2026) and to the 2014 draft of Rakhlin–Sridharan; numbering may differ in other versions. I did not extract exact theorem statements from arXiv 2504.03380, 2505.14970 and 2203.01302, only their abstracts; the DAPO paper (2503.14476) was fetched but I did not use any claim from it.
11. **Process.** The repo's AGENTS.md says the Sherlock `xf-*` jobs belong to ub9cw/ub9sc and RL runs wait for coords and your approval. Nothing here launches or changes any job.
12. **Agentic-specific.** Long horizons make rewards delayed and rollouts expensive; the ρ identity of §3.1 is stated for binary terminal rewards with i.i.d. group samples and needs restating for graded or per-step agent rewards. Environments can be exploited at the tool/state level, not only at the checker.
13. **Lean guarantees are only as good as the formalization.** A Lean pass proves the statement as formalized; translation errors and weak gold specifications are outside it. Small models get almost no Lean reward signal without a warm start (§1.2).
14. **Cover's lemma is full-information bit prediction.** Using it for a sampler needs a reduction to predicting signal bits, and it does not cover bandit feedback or regret against the best fixed environment (§3.7.3). The Lean core I checked does not include the stability hypothesis in the main theorem statement (§3.6.2).

---

## 7. Sources actually consulted

- Foster & Rakhlin, *Foundations of Reinforcement Learning and Interactive Decision Making*, arXiv 2312.16730v3: Prop 2.2, Lemma 2.3, Prop 2.4, Prop 3.3, Def 4.2, Prop 4.3, Alg 4.3 / Thm 4.2, Def 5.2, Thm 5.1, Prop 5.2, Prop 5.3, Prop 5.5, Prop 5.12, Thm 8.1, §7.5 (constrained DEC). Local: `rakhlin-library/foster-rakhlin-rl/foster_rakhlin_2023_foundations_rl_arxiv_2312.16730.pdf`.
- Rakhlin & Sridharan, *Statistical Learning and Sequential Prediction*, draft Sept 7, 2014: Lemma 18.1 (exponential weights), Prop 26.3, Thm 26.5, Lemma 28.1 (online-to-batch). Local: `rakhlin-library/rakhlin-sridharan-notes/rakhlin_sridharan_stat928_notes.pdf`.
- Foster & Rakhlin 2020, *Beyond UCB*, arXiv 2002.04926 (abstract; the theorem statements above come from the monograph's restatement).
- Dennis et al., PAIRED, arXiv 2012.02096 (Thm 1 text); Parker-Holder et al., ACCEL, arXiv 2203.01302 (abstract); Graves et al., arXiv 1704.03003 (abstract and Exp3.S text); Besbes–Gur–Zeevi, arXiv 1405.3316 (Thms 1–2); Foster et al., arXiv 2502.12272 (abstract); Chen et al. SEC, arXiv 2505.14970 (abstract and absolute-advantage reward); Bae et al., arXiv 2504.03380 (abstract).
- Brando's repos via GitHub connector: `rl-env-scaling` (README, docs/research_overview, docs/HANDOFF, docs/progress/37 and 11, AGENTS.md, replication/cross_family/PREREGISTRATION.md, D11 verdict, D12 README/results/deviation) and `rl-4-code-verification` (README, docs/PLAN.md). Gmail thread with Sanmi (Dec 3 and Dec 13) and the Abundant proposal Google Doc. Teammate-bot transcripts (summary positions 54–93).
- Revision 2 additions: Rakhlin, MIT 6.883 Lecture 1 (rakhlin-library/mit-6.883-2016/lecture01.pdf; Lemma 1, Corollary 2, eqs. (1)–(5), reference [Cov65]); Rakhlin–Sridharan notes Prop. 2.1, §25.1–25.2, and the "equalizer strategy" remark (p. 57); Cornell CS 6783 Fall 2025 Lecture 2 (Lemma 2, Cover '65), downloaded to rl-env-work/cornell_lec2.pdf. Cover's original paper was not read; the statements are as given by these lecture notes.
- Lean: lean/CoverPotential.lean and Cover.lean (another worker's files; compiled by me with lake env lean, exit code 0, #print axioms = propext, Classical.choice, Quot.sound). I did not edit them. A patched copy of an earlier failing version of Cover.lean is in rl-env-work/leancheck/; it is superseded.
- Sibling memo potential-functions-post-putnam-axiom.md exists in the same folder; I read its headings and §1 only.
- Not found / not done: no INDEX.md in the library at the time; no startup-specific doc; I did not search other GitHub repos beyond the two above, did not open the five-environment Lean pool definitions, and did not contact anyone.
