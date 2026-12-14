# Train and validation replay · 12-14-2026

**Numerically checked · NOT_SUPPORTED on each scale.** Each rule already fails at least one necessary condition on each of the three development scales. Even a successful test scale could not meet the frozen requirement of three successes. The released crossover decisions are confined to the test audit. No result below assumes a crossover action or uses test outcomes.

Each row covers 10,000 paired permutations of four 256-prompt Stage-D panels on Qwen3 Base. Agreement and token use are fractions. Regret is observed best minus selected pass@1 gain in percentage points, averaged over supported training budgets. Costs exclude quadrant construction. Brackets give Monte Carlo standard errors for halving regret. See the [protocol](PROTOCOL.md) for sampling, conditioning, ranges and hypotheses, the [log](logs/development.txt) for execution, and [aggregate data](logs/development.json) for the budget breakdown, resolution and uncertainties.

| Scale | Split | Betting agreement | Betting cost | Betting and fixed HL regret | Halving agreement | Halving cost | Halving regret [SE] |
|---|---|---:|---:|---:|---:|---:|---:|
| 1.7B | train | 1 | 0.999731 | 1.054835 | 0.9999 | 0.482294 | 1.054916 [0.000081] |
| 4B | train | 1 | 1 | 0.167021 | 0.9982 | 0.482299 | 0.167859 [0.000197] |
| 8B | validation | 1 | 1 | 0.632175 | 0.9998 | 0.482084 | 0.632188 [0.000009] |

**Numerically checked.** Betting exceeds the token ceiling. Halving costs less than half on average but exceeds the fixed HL regret point estimate on all three scales. Full probing selects HL at all three. The held-out utility maximizer is HH at both supported 1.7B budgets, LL then HL twice at 4B, and LL then HH twice at 8B. Costs support only 8M and 16M at 1.7B. The other scales also include 24M. The upstream gate [rejects 1.7B on balance](logs/release_development.txt), although the input integrity checks pass. Both historical fit scales and validation were used to develop the final predictor.

**Analytical.** A reliable choice under random probe ordering can still have positive allocation regret. The comparison concerns the four fixed panels at each scale and two trajectories per arm. A small positive estimate against HL can fail the point-estimate gate without demonstrating a population difference.
