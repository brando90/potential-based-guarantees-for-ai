# Experiment 12: Online Proper-Score Judge Transfer and Label-Efficient Selection vs. Correlation on CertJudge and CINT10

**Status: COMPLETED on 12-14-2026 10:45 PST** on personal-google-agy (Antigravity) — **H1: SUPPORTED**; **H2: SUPPORTED (held-out proper scores) / NOT_ESTABLISHED (downstream CINT10_2x75 Lean violations under uniform queries)**; `pytest` `8/8` passed; `0` regret-bound violations. See [results.md](results.md).

**Project:** Mixture of Judges / CertJudge / Correlation Is Not Trust.

## Hypothesis

Online normalized Ranked Probability Score (nRPS) exponential weights over judge x affine-recalibrator pairs stay within 2 ln(NG)/T of the best recalibrated judge under rubric/domain shift and adversarial item orderings where static calibration selection (TI_var / Spearman) degrades, and label-efficient nRPS selection reduces downstream Lean specification-violation loss (V_weak, V_bug, V_overc) at m <= 50 labels relative to Pearson/Spearman selection.

## Data

Frozen local panels in ~/cert-judge/experiments/, ~/trustworthy-theorem-judges/experiments/, and ~/correlation-is-not-trust/experiments/10_prospective_zero_exposure_multi_property_and_order_invariance/results/ (zero paid API calls).

## Success criterion

SUPPORTED on H1 if online judge x recalibrator nRPS beats or matches static calibration selection across rubric-shift and adversarial orders with 0 regret-bound violations; SUPPORTED on H2 if label-efficient nRPS achieves lower downstream Lean decision loss or lower held-out nRPS than correlation selection at m <= 50 with 95% task-clustered bootstrap CI excluding 0; otherwise report NOT_SUPPORTED / NOT_ESTABLISHED transparently.

## Budget

CPU only, `$0.00` billed API spend.
