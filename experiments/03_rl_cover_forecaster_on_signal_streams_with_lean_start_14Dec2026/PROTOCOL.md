# Frozen protocol for experiment 03 · 12-14-2026

**Question (analytical).** On logged prompt groups under a fixed starting policy,
can Cover's full-information forecaster certify a mistake fraction below a fair
guess, even when the order changes? This tests the measurement step in the
[Anarres mathematics program](https://github.com/anarres-organization/anarres/tree/67e10457d40edca9efaaf5673f31fb3a83523ce0#research-program)
and [memo §3.7 and E7](../../paper_latex_and_notes/memos/rl-env-scaling.md).
It cannot certify bandit sampling, learning progress or held-out utility.

## Data and split (cited)

Pin public Anarres `67e10457d40edca9efaaf5673f31fb3a83523ce0`, shallow
clone in ignored `data_local/anarres`. Use only the test split for measured
replay. No training, tuning or validation on these prompts. Synthetic
arithmetic tests use no release examples. All orders of a cell reuse the
same prompts. Do not treat them or the scales as independent samples.

Use every JSON in [data/prerl_measurements](https://github.com/anarres-organization/anarres/tree/67e10457d40edca9efaaf5673f31fb3a83523ce0/experiments/mathematics/environment-utility/data/prerl_measurements)
under `experiments/mathematics/environment-utility`. Expect Qwen3 Base
1.7B, 4B, 8B and 14B, each with HH, HL, LH and LL (high/low mixed,
then high/low admission). Check manifest hashes, 256 distinct prompts per
file, 8 responses per prompt and total admitted mass against the released
summary. Keep the JSON `groups` array order. Join `detail` by `example_id`.

Follow the [release summarizer](https://github.com/anarres-organization/anarres/blob/67e10457d40edca9efaaf5673f31fb3a83523ce0/experiments/mathematics/environment-utility/scripts/summarize_prerl.py).
Let r be the indicator of `math_correct`, p its mean over **all** responses
in the group. Set y = 1 iff the sum of |r − p| over responses with
`truncated == false` is positive. Thus a mixed group with even one admitted
response counts. A group with no admitted mass remains in the stream as 0.
Do not use quadrant names, future counts or prompt features for predictions.
If required data are missing, record BLOCKED.md and stop.

## Hypotheses and procedure (analytical)

- H1. On every replay the mean absolute loss of each Cover forecast equals
  its terminal potential. The guarantee concerns the expected fraction of
  randomized mistakes conditional on a fixed sequence.
- H2. The whole-stream guarantee is strictly below 1/2 on at least one cell.
  Also evaluate non-vacuity of the phase version independently.
- For m bits with k ones use B(m,k) = min(k,m−k) + m c(m) in counts,
  c(m) = E|Bin(m,1/2)/m − 1/2|. The whole potential is B(n,k)/n.
  The two-phase potential is the sum of B on the first and last 128
  positions divided by 256. Reset at the fixed midpoint. These benchmark
  the better constant bit globally or separately in each half.
- Use exact binomial arithmetic at all lengths, including m ≤ 20, 128
  and 256. With h = floor(m/2), c(m) = binom(2h,h)/2^(2h+1).
  After s ones in the prefix and with r draws after the current bit,
  predict 1 with probability (1 + E[f(s+X) − f(s+1+X)])/2 for
  f(j) = min(j,m−j), X ~ Bin(r,1/2). Use binomial tails, with half
  weight on a tie. Verify against exact fair-future recursion, the fair
  mean 1/2 and flip stability (at most 1/n in rate) before replay.
  There is no Monte Carlo error or floating tolerance in the bound test.
- Score a forecast p by |p − y|, averaged over all positions (range
  [0,1], lower is better). Separately draw a hard bit from each Cover p,
  report realized mistake fractions and counts above the bound. These
  draws do not enter the guarantee gate. Track signed loss minus potential,
  strictly positive violations, equality failures and strict non-vacuity.
- Compare full-information Hedge over always 0, always 1, repeat last
  (initially 1/2) and Laplace-smoothed prefix frequency (s+1)/(t+2)
  after t observations. Start uniform, use weights proportional to
  exp(−eta × cumulative absolute loss), eta = sqrt(8 ln(4)/n).
  Report mixture loss and regret per bit versus its best fixed law in
  hindsight. No selection or gate on Hedge.
- Use seed 20261214 with separate deterministic streams for permutations,
  greedy choices and hard draws. Per cell evaluate released order, 1,000
  uniform prompt permutations and a greedy adversary with 1,000 restarts.
  When both labels remain, choose the larger current two-phase expected
  mistake (random tie), with a 1/10 chance of a random available label
  on restarts after the first. Otherwise take the remaining label.
  Keep counts fixed. Score **all** restarts and identify the worst by
  two-phase loss, then Hedge loss, then earliest index. Include duplicates.
  Neither forecaster sees future counts. Summarize empirical means,
  ranges and counts by cell, order family and potential, with the selected
  restart separately. No population intervals or extrapolation from draws.

## Decision and budget (analytical)

**SUPPORTED** iff zero strict Cover violations for both potentials over
every tested cell and order and at least one cell has whole-stream
potential below 1/2 with loss at most that potential. Report **NOT_SUPPORTED**
for a violation or no such cell, **NOT_ESTABLISHED** for incomplete
evidence. Report identity failures independently. Report original-order
and permutation results even if a gate fails.

One local CPU replay, deterministic tests and verification, no RL,
model calls or paid services. Use only the launched account. On a usage
limit checkpoint with NEXT_STEPS.md and stop. Spend up to 45 minutes
after the numerical work on Lean. Extend the repository's placeholder
library with an experiment-local module built against its pinned Lean
4 v4.36.0 project. Target the fair expectation and a Cover mistake
bound min(ybar,1−ybar) + C/sqrt(n) at n = 256. Save lake build and
#print axioms output. Count a proof only with no placeholders and
axioms contained in propext, Classical.choice and Quot.sound. Otherwise
label the relevant claim “numerically checked, Lean pending”. The formal
status is separate from the empirical decision.
