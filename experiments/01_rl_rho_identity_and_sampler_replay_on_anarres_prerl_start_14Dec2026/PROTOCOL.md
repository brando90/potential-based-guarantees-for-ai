# Frozen protocol · Experiment 01 · 12-14-2026

## Question and hypotheses (analytical)

For the starting Qwen3 Base policies at 1.7B, 4B, 8B and 14B on OpenR1-Math, which binary advantage identity recovers the published usable signal density? Can a single prompt sampler raise that density by at least 1.5× over uniform at every scale? This is the static, oblivious replay in [the project memo, §3.1 and §5 E1](../../paper_latex_and_notes/memos/rl-env-scaling.md). The probe outcomes stay fixed as the sampler adapts. The model never updates. This design cannot estimate held-out utility.

- H1. Direct response sums agree with the masked count formulas below. The expected unmasked leave-one-out (LOO) sum for independent Bernoulli draws is $2Gp(1-p)$. Check the release's coordinate convention separately from the training flags.
- H2. At least one of top-k and IGW meets the effect and interval gates below at every scale. Exp3.S is descriptive.

## Data and split (cited design, analytical choices)

Use only the public [Anarres mathematics release](https://github.com/anarres-organization/anarres/tree/67e10457d40edca9efaaf5673f31fb3a83523ce0/experiments/mathematics/environment-utility) at the linked revision. Retain the shallow clone under ignored `data_local/anarres`. File and source inspection precedes this freeze. The README describes a 4,000-prompt pool per scale and HH, HL, LH, LL selections of 256 prompts apiece. Verify the actual units in each phase.

All candidate prompts, pre-RL probes and replay draws belong to **train**. This is a descriptive measurement on training environments. No validation, tuning, held-out evaluation or cross-scale fitting. Check disjointness from the public test panel by ID and normalized prompt hash. The required upstream endpoint printout is a regression check only. Keep it out of the samplers and decision. Reuse of train probes for ranking and scoring can favor top-k. Do not interpret this as generalization.

## Ordered checks and metrics (analytical plan)

**A. Regression.** First run the unmodified `scripts/summarize_prerl.py` and `scripts/reproduce_tables.py` in that order. Compare the regenerated mechanism CSV to the immutable Git blob, including SHA-256. Verify endpoint coverage against the released tables. Check the study manifest. Record both processes' full stdout and stderr. The second script prints endpoint tables from CSV.

**B. Identities.** For every released Stage-D train group in `data/prerl_measurements`, join by scale, cell and example ID. Check group sizes and sample indices, training manifests, and config flags. Use binary `math_correct` rewards, with $K$ successes among $G$ responses and $a,b$ admitted successes and failures (`truncated` false). Baselines and standard deviations include all responses. For $N=a(G-K)+bK$, compare direct sums of admitted absolute deviations with:

- mean baseline $N/G$ and LOO $N/(G-1)$,
- each of these divided by the full-group reward standard deviation, both population and sample, with zero mass at zero spread and no epsilon,
- the same forms without masking, taking $a=K,b=G-K$.

Report mean and maximum absolute errors over groups in float64. Independently recompute and compare every cell's coordinates to the original `results/mechanism/prerl_rho_h.csv` using the summarizer's full mean. Also report LOO, check the sensitivity coordinate table separately and state any disagreement. Test the expectation formulas by exact binomial summation at $p=j/100$ for integers $0\le j\le100$ for each observed group size. These exhaustive checks have no sampling intervals.

For group mass $m_i$ under the summarizer and generated token count $t_i$ including truncated tokens, report $\rho=10^6\sum m_i/\sum t_i$ and $H=(\sum m_i)^2/(n\sum m_i^2)$ (zero at zero mass), the fraction with $m_i=0$, and token-weighted mean mass per token $\rho/10^6$. Also give the unweighted mean of $m_i/t_i$ to distinguish the two averages. Density and mass/token are nonnegative, higher means more signal. Coverage and empty fraction are in $[0,1]$, higher means broader coverage and lower means fewer empty groups, respectively.

**C. Replay eligibility.** Before drawing, require the specified 4,000 distinct candidates per scale with joinable response rewards, truncation, generated tokens and prompt metadata. Search the public study tree, manifests, results, other public release files and asset listings. If required data are absent, record the missing inputs, search and remedy in `BLOCKED.md`, commit and stop. Do not substitute the selected quadrants, mix policies, impute outcomes or use private data.

**C. Sampling if eligible.** At each scale run 1,000 independent resets per method. Draw 256 distinct prompts per reset without replacement, breaking ties uniformly. Use the released pre-RL success fraction $\hat p$ per prompt (prefer earlier independent selection probes when supplied). Score fixed probe groups. Use only pre-RL information.

- Uniform over remaining prompts.
- Top 256 by $\hat p(1-\hat p)$, inspired by [Foster et al.](https://arxiv.org/abs/2502.12272) (cited).
- [SquareCB](https://arxiv.org/abs/2002.04926) inverse gap weighting (cited), with online ridge regression of success fraction on an intercept, standardized log(1 + prompt characters), one-hot source and problem type, and pre-RL parseable fraction when available. Use unit ridge on all coefficients around an intercept of 0.5 and zero slopes. Update only from selected groups. Clip predictions to $[0,1]$, score by predicted Bernoulli variance. With $A$ remaining actions, a nonbest action gets probability $1/(A+16A\,\text{score gap})$, a best action gets the remainder.
- [Exp3.S](https://www.schapire.net/papers/AuerCeFrSc01.pdf#page=21) (cited), with five equal-width bins of $\hat p$ on $[0,1]$, rightmost bin includes 1. Sample uniformly within the chosen bin. With $B$ nonempty bins, mix normalized weights with 0.2 uniform exploration. Initialize weights to one. Update by multiplying the chosen weight by $\exp(0.2(m_i/G)/(Bq_i))$ for chosen bin probability $q_i$ and add $e\sum w/(256 B)$ from old weights to each active bin. Drop exhausted bins.

Average each set metric over resets. Compare with each released quadrant at that scale using signed differences (sampler minus quadrant) and fractions of draws above it. For each sampler versus uniform compute ratio of mean set densities and a two-sided 95% percentile interval from 10,000 bootstrap replicates, resampling whole resets with replacement independently per method. This measures simulation variability conditional on the pool.

## Decisions and budget (analytical)

- H1 requires maximum absolute identity error below $10^{-9}$ and all primary released densities within $10^{-9}$ absolute error. Report the unconverted LOO comparison even when the primary check passes.
- H2 requires the same eligible method to have ratio ≥1.5 and lower interval endpoint >1 at each scale. List misses by method and scale. SUPPORTED requires both H1 and H2. A measured failure is NOT_SUPPORTED. Missing required evidence is NOT_ESTABLISHED with status BLOCKED. Preserve individual outcomes.
- Seed 20261214, independent streams by scale, sampler and reset for simulation and a separate bootstrap stream. Deterministic checks also log the seed. Use local CPU only, at most 16,000 sets and the specified resamples, no training, paid API, GPU, other account or overage. On usage limit checkpoint and stop with `NEXT_STEPS.md`. Save stdout and stderr under `logs/`. Publish only code, documentation and aggregate evidence.
