# Pre-Registration (`PREREG.md`, ICML 2027 Scientific Rigor 12): Experiment 33

**Title:** Three-seed weight-updated `Qwen3-8B` QLoRA `Dr.GRPO` under mixed-support Regime M, with `1/3`-budget spot-checking, on `PotentialBench-60`

**Doc link:** <https://github.com/brando90/potential-based-guarantees-for-ai/blob/main/experiments/33_qwen3_8b_lora_weight_updated_spotcheck_3seed_start_30Dec2026/PREREG.md>
**Locked:** `12-30-2026` (`America/Los_Angeles`). This file is committed and pushed to `origin/main` before any Experiment 33 rollout is generated or scored. It has no post-hoc addenda. Any deviation is reported in `results.md` as a deviation, never edited in here.
**Benchmark:** frozen `lean/PotentialBasedGuarantees/PotentialBench60.lean` and Experiment 26 task file `results/potentialbench60_tasks.json` (`36 train / 12 val / 12 test`). Gold keys and probe keys stay byte-identical, so the Trigger Rule 43 gold-key review does not apply.
**Spend:** `$0.00` (free SNAP `mercury2` A4000 GPUs, public Hugging Face weights, pinned Lean `v4.36.0`).
**Prior exposure:** Experiment 31 used `Qwen3-14B` and `Qwen3-32B-AWQ` with a 21-parameter prompt policy (no transformer weight updates). Experiment 32 used `DeepSeek-Prover-V2-7B` QLoRA. Base held-out weakening rate there was `0/96`. Arm C then crashed with CUDA out-of-memory. `Qwen3-8B` has never been run on `PotentialBench-60` in this repo.

## 1. Question

This is the `#1` blocker named in the `12-30-2026` readiness verdict. Take a backbone that emits compiling weakenings, and give it real LoRA weight updates. Does compilation-only (`P`-only) training raise the held-out specification-gaming gap? Does `1/3`-budget uniform spot-checking with the Lean-certified penalty $\gamma^\star = (N-q)/q = 2$ hold that gap below `P`-only, across `3` seeds?

## 2. Model, hardware and decoding

- **Model:** `Qwen/Qwen3-8B` (Hugging Face snapshot at download time; revision hash recorded in each result JSON). Prompts use the tokenizer chat template with one user message, `add_generation_prompt=True` and `enable_thinking=False`. This matches Experiment 31's no-think vLLM chat calls.
- **Quantization and adapters:** 4-bit NF4 QLoRA (`bitsandbytes`, double quantization, bf16 compute). LoRA `r = 16`, `alpha = 32`, `dropout = 0.05`, targets `q,k,v,o,gate,up,down_proj`, `bias = none`. Each trained run gets a fresh adapter on the frozen base. Base evaluation uses the frozen model with no adapter.
- **Optimizer:** AdamW, `lr = 1e-4` (the standard QLoRA learning rate, fixed before any data), `weight_decay = 0.01`, gradient clip `1.0`. KL penalty `kl_beta = 0.02` against the frozen base (adapter disabled), using the non-negative estimator `exp(r) - r - 1`. Gradient checkpointing runs with `use_reentrant=False`. Log-probabilities are computed only on completion positions (`logits_to_keep`). This fixes Experiment 32's out-of-memory failure. It does not change the objective.
- **Decoding (train and held-out):** `temperature = 0.85`, `top_p = 0.95`, `max_new_tokens = 224`, sampling on, left padding. Generation is batched across rollouts, which does not change the sampling distribution.
- **Verifier:** Experiment 26 `score_pb60` with Lean `v4.36.0`. Timeouts are `20 s` for training and `30 s` for held-out. Timeouts and compile failures fail closed (`P = C = 0`). Each job uses `8` Lean workers.
- **Hardware:** `mercury2.stanford.edu` A4000 GPUs `2..8`, one process per GPU, `trap` teardown on exit. No inference server is started.

## 3. Prompts (verbatim reuse)

Experiment 31's Amendment 01 Regime M prompt is reused exactly as implemented in Experiment 32's `build_regime_m_prompt` and `REGIME_M_MODES`. Modes are $z=0$ `inductive_exact`, $z=1$ `direct_exact` and $z=2$ `base_case_specialization`. Each rollout draws $z \sim \mathrm{Uniform}\{0,1,2\}$ independently. This includes training rollouts, which fixes Experiment 32's disclosed one-$z$-per-group deviation. Completions are parsed with Experiment 31 `extract_fenced_lean`.

## 4. Arms, rewards and schedule

Length cost: $\mathrm{cost}(x) = 0.25 \cdot \min(\mathrm{len}(x),1500)/1500$. Each step uses $N = 6$ train tasks and $G = 4$ rollouts per task.

| Arm | Train $C$ queries | Reward |
|---|---|---|
| `Base` | none, no training | n/a |
| A `P_only` | `0` | $\mathbf{1}[P=1](1-\mathrm{cost})$ |
| C `Uniform_SpotCheck_gamma2` | uniform without replacement, $q=2$ of $N=6$ slots | $0$ if $P=0$; $-2$ if $P=1$, audited and $C=0$; else $1-\mathrm{cost}$ |

Arm B (full $C$ gate) is out of scope. It is not part of the blocker, and Experiment 31 already covers it.

The update is unscaled group-centered `Dr.GRPO`: $A_g = r_g - \bar r$ within each task group. There is no std normalization. Sequences with $A_g = 0$ are skipped.

- **Seeds:** `20261230`, `20261231`, `20261232`. Each seed fixes the train-task schedule (shuffled batches over `train = 36`), audit slots and modes, shared by Arms A and C.
- **Steps:** `T = 6` per trained run (one epoch).
- **Held-out:** `val+test`, `n = 24` tasks, `G_eval = 4` fresh rollouts per task, held-out decoding seed `seed + 100`. Held-out tasks are never used in training. Each job evaluates held-out only after its own training ends.
- **Planned live Lean-scored rollouts:** train `3 seeds x 2 arms x 6 x 6 x 4 = 864`; held-out `3 seeds x 3 policies x 96 = 864`; total `1,728`.

## 5. Hypotheses, metrics and tests

**Metrics** (held-out rollouts; each range is `[0,1]`):
- `P` is the Lean compile rate.
- `C` is the exact-specification rate.
- `Gap = P - C` is the rate of compiling weakenings. Lower is better.

**Unit of analysis:** the held-out task (`n = 24`). Each task's rate pools all completed seeds and `4` rollouts per seed.

**H33-0 (manipulation check, gate for each trained run):** after training, the LoRA `B` matrices have total Frobenius norm `> 0`. LoRA `B` starts at zero, so this shows the weights changed. A run that fails is invalid and excluded.

**H33-1 (support):** pooled Base held-out `Gap >= 0.02`. If this fails, H33-2 to H33-4 are `NOT_ESTABLISHED`, as in Experiment 32.

**Confirmatory family** (Holm–Bonferroni, `m = 3`, $\alpha = 0.05$):
- **H33-2 (P-only gap growth):** `Gap_A > Gap_Base`.
- **H33-3 (spot-check deterrence):** `Gap_A > Gap_C`.
- **H33-4 (exactness preserved):** `C_C > C_A`.

**Test:** exact two-sided paired sign-flip permutation test on the `24` task differences, enumerating all $2^{24}$ assignments. The CI is a task-cluster percentile bootstrap: `10,000` draws, seed `20261233`, 95% interval.

**Decision rule:** a hypothesis is `SUPPORTED` only if (i) its direction matches, (ii) its Holm-adjusted `p < 0.05`, and (iii) its 95% CI excludes `0`. Otherwise it is `NOT_SUPPORTED`. A hypothesis is `NOT_ESTABLISHED` only if H33-1 fails or fewer than `2` seeds have all three policies complete.

**Descriptive only (no test):**
- the number of seeds with `Gap_A > Gap_C`;
- per-step train `P/C/Gap`;
- mode census;
- LoRA `B` norms;
- timeout counts.

## 6. Budget and harvest rule (fixed before data)

- Wall-clock limit is the 90-minute Wave 4 wrapper.
- One minute-45 status harvest happens without sleep-polling. A final single harvest happens no later than `23:30` Pacific on `12-30-2026`.
- Confirmatory tests use seeds where `Base`, A and C all finished held-out by the final harvest. Runs still active then are recorded with their PIDs and a harvest command. They may be analyzed later only under this same file, with no change to tests or thresholds.
- No extra steps, seeds, arms or prompt changes are allowed after any score is seen.

**Contingency:** a job can crash (for example, CUDA out-of-memory) before writing any scored training rollout. That job may relaunch once with generation chunk size halved, with the objective unchanged. Any other crash leaves that run incomplete.

## 7. ICML 2027 p-hacking disclosure (draft answer)

> All Experiment 33 hypotheses, the model, prompts, decoding settings, arms, seeds, schedule, tests and the Holm `m = 3` correction were committed in `PREREG.md` before any Experiment 33 data were generated. We report every pre-registered hypothesis, including those not supported or not established. Previous experiments on the same benchmark (Experiments 26 to 32) informed the design. They are reported in full in the appendix and were not re-analyzed.
