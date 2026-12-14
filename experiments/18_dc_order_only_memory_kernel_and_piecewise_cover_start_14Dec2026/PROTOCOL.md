# Pre-Registered Protocol: 18_dc_order_only_memory_kernel_and_piecewise_cover_start_14Dec2026

**Doc link:** <https://github.com/brando90/potential-based-guarantees-for-ai/blob/main/experiments/18_dc_order_only_memory_kernel_and_piecewise_cover_start_14Dec2026/PROTOCOL.md>

**Date locked:** 12-14-2026 11:12 PST (committed prior to measured runs)

## 1. Research Question

Holding the exact Exp 03 balanced (q=0.50) training multiset identical, does changing only presentation order induce a large ordering spread sup D - inf D that shrinks with width, does burst-injection measure an effective memory half-life m_1/2 per width, and does a 2-partition piecewise Cover potential beat plain Cover on phased RLVR streams?

## 2. Hypotheses

H1 (E2 Order-only): Blocked easy->hard vs. hard->easy orders produce opposite-sign recency leads on identical multisets, with ordering spread shrinking with width and reduced by smoothed-adversary swaps. H2 (E3 Memory kernel): Impulse response kappa(T-s) decays with lag T-s, yielding a measurable memory half-life m_1/2 per width. H3 (E5 Piecewise Cover): 0 violations of Cover and Hedge bounds across 500 permutations on logged Exp 08 RLVR trajectories, with 2-partition Cover beating plain Cover on phased regimes.

## 3. Metrics, Uncertainty, and Seed

Ordering spread (pp, 8-seed bootstrap 95% CI), impulse response kappa(T-s) and half-life m_1/2 (updates), Cover/Hedge expected mistake fraction vs. phi(y) (0 violations). Seed=20261214.

## 4. Data and Splits

In-place read-only ~/the-difficulty-confound/experiments/archive/03_answer_matched_alignment/expt_v1/ and 08_rlvr_verifiable_reward_utility_laws/expt_v1/results/ (never modifying ~/the-difficulty-confound or saving .pt weights).

## 5. Decision Rules

Evaluate H1, H2, and H3 separately; report SUPPORTED / NOT_SUPPORTED / NOT_ESTABLISHED transparently.

## 6. Budget and Hygiene

- Compute: Local Mac CPU / core Lean v4.36.0 (`$0.00` billed API spend).
- Public-repo rule: No private `vb-priv` / `veribench-6857-private-receipts` data or raw course PDFs committed.
