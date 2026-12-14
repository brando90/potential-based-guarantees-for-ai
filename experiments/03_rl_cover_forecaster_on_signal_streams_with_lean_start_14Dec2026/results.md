# Can we predict which prompt groups carry admitted signal?

**SUPPORTED · numerically checked · 12-14-2026.** Both Cover forecasts matched their
bounds exactly on every replay. There were **0 violations in 64,032 comparisons**.
In all **16 of 16** scale–quadrant cells, both bounds were strictly below ½ on
every tested order. The whole-stream forecast had mean expected mistake rate
**0.207527** on released order, compared with **0.217810** after a midpoint
reset and **0.210726** for Hedge. [Decision log](logs/replay.txt) ·
[aggregate checks and tables](logs/summary.txt)

**Lean-checked.** The fair mean is ½ for both potentials. On any 256-bit
sequence the whole-stream forecast's expected mistake rate is at most the
minority fraction plus **0.03125**. [Compiler output](logs/lean.txt) · [axiom audit](logs/audit.txt)

**Analytical.** The result concerns predicting the next signal bit with
full feedback. It gives no guarantee for a sampler that observes only the
environment it chose, or for improvement on held-out problems.

## What counts as a mistake?

**Analytical.** The forecast p is the probability of predicting 1. For the
observed bit y, its absolute loss |p − y| equals the probability of a mistake.
Averaging these values gives the expected mistake fraction on that fixed
sequence, the quantity in [the memo, §3.7](../../paper_latex_and_notes/memos/rl-env-scaling.md).
We separately drew one hard prediction per forecast. A particular draw can
exceed the expectation.

**Numerically checked.** The signed difference (expected loss minus φ) was
exactly 0 for both forecasts throughout. With sampled bits, whole-stream
mistakes exceeded φ on **15,274 of 32,016** replays and two-phase mistakes
exceeded φ on **14,300 of 32,016**. The [frozen protocol](PROTOCOL.md)
scores the expectation for the guarantee. A claim that each realized draw
obeys the bound is **NOT_SUPPORTED**.

## Orders and baselines

**Numerically checked.** Each test stream has 256 prompts. Each cell contributes
the released order, 1,000 uniform random permutations and 1,000 greedy restarts.
The adversary favors the label with larger current two-phase loss while
preserving counts. The selected row shows the largest two-phase loss per cell,
breaking ties by larger Hedge loss, then earlier restart. It is a subset of
greedy and counted only once in the total. Restarts can repeat an order.

All rates below are means over the indicated replays. Whole and phase are
expected fractions, hard columns are sampled mistake fractions and each
“Above” counts sampled fractions strictly above the corresponding φ.
Best law is the lowest loss among Hedge's fixed laws in hindsight.
Regret is Hedge minus best law per bit. Rates range from 0 to 1 and regret
from −1 to 1, with lower better. Values are rounded for display.
[Full precision, ranges and counts by order](logs/totals.csv)

| Order | Replays | Whole | Phase | Hedge | Best law | Regret | Hard whole | Above | Hard phase | Above |
|---|---|---|---|---|---|---|---|---|---|---|
| original | 16 | 0.207527 | 0.217810 | 0.210726 | 0.182617 | 0.028109 | 0.205811 | 8 | 0.218506 | 8 |
| random | 16,000 | 0.207527 | 0.217810 | 0.210829 | 0.182617 | 0.028212 | 0.207511 | 7,554 | 0.217931 | 6,937 |
| greedy | 16,000 | 0.207527 | 0.217790 | 0.215649 | 0.182617 | 0.033032 | 0.207329 | 7,712 | 0.217707 | 7,355 |
| selected | 16 | 0.207527 | 0.217810 | 0.216193 | 0.182617 | 0.033576 | 0.217529 | 13 | 0.217285 | 6 |
| all | 32,016 | 0.207527 | 0.217800 | 0.213238 | 0.182617 | 0.030620 | 0.207419 | 15,274 | 0.217819 | 14,300 |

**Numerically checked.** In released order the midpoint reset raised expected
loss by 0.010283. No original cell reduced its minority count by allowing a
different constant prediction in each half. The reset therefore paid the
larger correction without improving the comparator. Only 2 cells had any
greedy restart with a reduced minority count. On released order Hedge's
loss minus whole-stream loss was 0.003200. [Differences](logs/summary.txt)

## Results by scale and quadrant

**Numerically checked.** Positive counts and all rates in this table use the
released order, with 256 prompts per row. The last column counts orders with
φ < ½ **for each potential separately**, across the original and both
permutation families. Both passed on every order, including the selected
restart. Each row has 0 violations. The [cell table](logs/cells.csv) gives
the family means, minima, maxima, violation counts, selected restart indices
and signal-stream hashes. H and L mean high and low, first for mixed rewards
and then for admission.

| Scale | Cell | Positive | Whole φ = loss | Phase φ = loss | Hedge | Hard whole | Hard phase | Below ½ each |
|---|---|---|---|---|---|---|---|---|
| 1.7B | HH | 180 | 0.321785 | 0.332068 | 0.327518 | 0.296875 | 0.316406 | 2,001/2,001 |
| 1.7B | HL | 173 | 0.349128 | 0.359412 | 0.353001 | 0.351562 | 0.343750 | 2,001/2,001 |
| 1.7B | LH | 62 | 0.267097 | 0.277381 | 0.270633 | 0.238281 | 0.292969 | 2,001/2,001 |
| 1.7B | LL | 43 | 0.192878 | 0.203162 | 0.195837 | 0.207031 | 0.179688 | 2,001/2,001 |
| 4B | HH | 219 | 0.169441 | 0.179724 | 0.172555 | 0.164062 | 0.171875 | 2,001/2,001 |
| 4B | HL | 214 | 0.188972 | 0.199256 | 0.191963 | 0.187500 | 0.214844 | 2,001/2,001 |
| 4B | LH | 37 | 0.169441 | 0.179724 | 0.172266 | 0.164062 | 0.175781 | 2,001/2,001 |
| 4B | LL | 31 | 0.146003 | 0.156287 | 0.148332 | 0.148438 | 0.175781 | 2,001/2,001 |
| 8B | HH | 228 | 0.134285 | 0.144568 | 0.136899 | 0.156250 | 0.156250 | 2,001/2,001 |
| 8B | HL | 216 | 0.181160 | 0.191443 | 0.184040 | 0.179688 | 0.199219 | 2,001/2,001 |
| 8B | LH | 54 | 0.235847 | 0.246131 | 0.238887 | 0.226562 | 0.257812 | 2,001/2,001 |
| 8B | LL | 33 | 0.153816 | 0.164099 | 0.156506 | 0.156250 | 0.148438 | 2,001/2,001 |
| 14B | HH | 210 | 0.204597 | 0.214881 | 0.207828 | 0.195312 | 0.191406 | 2,001/2,001 |
| 14B | HL | 218 | 0.173347 | 0.183631 | 0.176390 | 0.179688 | 0.203125 | 2,001/2,001 |
| 14B | LH | 56 | 0.243660 | 0.253943 | 0.247086 | 0.250000 | 0.253906 | 2,001/2,001 |
| 14B | LL | 42 | 0.188972 | 0.199256 | 0.191882 | 0.191406 | 0.214844 | 2,001/2,001 |

**Numerically checked.** At 4B, HH had 219 positive groups and LH had 37.
Both had the same whole-stream bound of 0.169441.

**Analytical.** A low mistake rate can reflect either many or few positive
groups. The bound measures imbalance and cannot distinguish which
environment provides more signal.

## What was measured

**Cited.** We used the public [Anarres mathematics release](https://github.com/anarres-organization/anarres/tree/67e10457d40edca9efaaf5673f31fb3a83523ce0/experiments/mathematics/environment-utility),
which measures experience under each starting Qwen3 Base policy. Following
[its summarizer](https://github.com/anarres-organization/anarres/blob/67e10457d40edca9efaaf5673f31fb3a83523ce0/experiments/mathematics/environment-utility/scripts/summarize_prerl.py),
we took the mean of the 8 binary `math_correct` rewards for each
`example_id`, including truncated responses. We summed absolute deviations
from that mean over untruncated responses only. A strictly positive sum gives
bit 1. This requires mixed rewards and at least one untruncated response.
All other groups contribute bit 0. The binary reduction discards magnitude,
token cost and effective coverage. It addresses one part of Anarres's
measurement step without estimating environment utility.

**Numerically checked.** The [extractor](scripts/streams.py) checked the input files
against the release manifest and reproduced total admitted mass in every cell. The
`groups` order agreed with first occurrence in `detail` throughout.
Of 4,096 groups from 32,768 responses, 2,016 had positive admitted mass.
The mixed count equaled the positive count in every cell. No new verifier,
judge, model inference or training was used. [Input checks](logs/replay.txt)

**Analytical.** The test split contains the entire public probe.
No examples went to training or tuning. Permutations reuse the same prompts
and scales may share problems. The ranges describe these particular orders.
There is no population confidence interval or inference about unseen prompts.
The released order need not be a training chronology.

## Forecast computation

**Analytical.** For k ones in a block of m prompts, the rate is
`φ = min(k, m−k)/m + c(m)`, where `c(m) = E|X/m − ½|` for a fair binomial
count X on m flips. For h = floor(m/2), binomial symmetry and cancellation of
adjacent coefficients give the correction
`c(m) = binom(2h,h) / 2^(2h+1)`. The phase potential averages the two
128-prompt block rates, resetting the forecast at the midpoint. A single
flip changes the minority count by at most 1. Consequently the full rate
changes by at most 1/256 in either design.

**Analytical.** With s previous ones and r future positions after the current
prediction, let X be a fair binomial count for r flips. Predict 1 with the
probability that ones outnumber zeros among the other positions after
completion, giving ties half weight. This is the upper tail for s + X.
The algorithm uses only the observed prefix and horizon. The adversary alone
knows the remaining counts. See [forecast code](scripts/cover.py) and
[replay](scripts/replay.py).

**Numerically checked.** Exact tail probabilities matched backward fair-future
recursion for every prefix count at lengths 1 through 20, 128 and 256.
The corrections were 0.024909554968070076 for 256 and 0.03519304608500757
for 128. The bound comparisons use integer arithmetic. Monte Carlo error and
tolerance are both 0. The order draws and hard predictions are separate from
this calculation. Hedge starts uniform over always 0, always 1, repeat last
and Laplace-smoothed frequency, with learning rate 0.20813865278942442.
The local CPU replay used Python 3.11.6 on arm64 Darwin and seed 20261214.
All 25 [synthetic tests](logs/tests.txt) passed. [Run settings and exact fractions](logs/replay.txt)

## Proof scope

**Lean-checked.** The [experiment-local module](lean/Signal.lean) imports the
repository's [core Cover lemma](../../lean/PotentialBasedGuarantees/CoverLemma.lean)
with the shared v4.36.0 pin.
`fair_rate` and `fair_phase_rate` prove the fair mean exactly.
`valid_predict` and `predict_tail` establish valid probabilities and the
tie-adjusted tail rule. `cover_identity` and `phase_identity` telescope the
expected errors on arbitrary bit lists. `cover_squared` bounds the squared
excess in mistake counts by n/4 for any horizon. `cover_sqrt` gives the
positive-square case with C = ½, and `rate_256` states the normalized bound
with sqrt(256) = 16. For the shared library, `expected_potential` proves the
fair mean in `Cover.Gk`, `repository_predict` matches `Cover.q` to the walk
forecast, and `repository_rate` proves the same bound for `Cover.tot`.
The [build](logs/lean.txt) and [audit](logs/audit.txt) cover 26 experiment
theorems, 0 placeholders and only `propext`, `Classical.choice` and `Quot.sound`.

**Cited.** The [shared project notes](../../lean/README.md) document build
problems in unrelated modules. This experiment builds the core Cover lemma
and its signal extension only.

**Numerically checked.** The Python implementation, binomial arithmetic and
data extraction were tested separately. The Lean proofs cover the mathematical
forecaster. [Reproduction instructions](README.md)
