# Retrospective analysis protocol for Experiment 35

**As of 01-01-2027.** This protocol precedes the new calculations. Experiment 33's published outcomes were already known. This study has no new confirmatory hypothesis or eligibility threshold.

## Inputs and acceptance

Use the nine authorized archived Experiment 33 cell receipts and the frozen gate JSON at Git commit `a3e52a2b28bc38e61fbfb4b794863dcc556f8f0c`. Accept the run only with all nine cells, 24 aligned task positions per cell, four rollouts per task, and all 864 stored pairs of binary compilation and exact-specification labels accounted for. Check `C <= P` and stored `Gap = P - C` per rollout. Reconcile published cell, arm and assigned-mode counts. Verify Experiment 33's original gate decisions and independently reproduce the exact sign-flip and Holm arithmetic on the archived task counts, retaining the original decisions and intervals. Missing or inconsistent input stops the run. Persist aggregates only, with task ordinals in archive order. No benchmark task definitions, reference checks, submissions, raw labels or scorer invocations are needed for the outputs.

## Estimands

The primary estimand is the archived average difference in `Gap = P - C` (range zero to one, lower is better) in the order proxy-only minus uniform spot-checking. The 24 validation-plus-test tasks and the three recorded training seeds receive equal weight, with four rollouts per arm in each seed-task cell. Positive differences favor spot-checking descriptively. Report pooled, per-seed and per-task estimates, all leave-one-seed-out and leave-one-task-out estimates, and every pairwise difference between seed contrasts.

For each grouping, let $q_{a,z}$ be the observed assignment share and $r_{a,z}$ the weakening rate for arm $a$ and mode $z$. The additive contribution of mode $z$ is $q_{A,z}r_{A,z}-q_{C,z}r_{C,z}$. Decompose it symmetrically into a frequency term $(q_A-q_C)(r_A+r_C)/2$ and a within-mode term $(q_A+q_C)(r_A-r_C)/2$. Apply the same formula to all seed-pair comparisons within each arm and subtract the two decompositions to explain each seed-to-seed change in the arm contrast. Also estimate the equal-third standardized contrast $\sum_z(r_{A,z}-r_{C,z})/3$. Use the binary outcome range $[0,1]$ for every empty arm-mode stratum, and optimize each linear term over the missing rates. Component bounds can share unknowns and cannot be added as independent intervals for the observed total. Show bounds for equal-third standardization both after pooling, and when equally averaging task-specific or seed-task-specific contrasts. No borrowing across empty cells.

## Uncertainty and limits

Use 10,000 paired task-cluster percentile bootstrap draws at 95%, with a Python standard-library random number generator fixed to seed `20270101`. Each draw uses the same task indices for the arms, seeds and modes under comparison. Keep seed identities fixed. Report intervals for the pooled, per-seed, leave-one-seed-out, leave-one-task-out and between-seed observed contrasts. Keep support bounds and bootstrap intervals conceptually separate. Report sensitivity over the finite archived tasks and seeds. This reuse cannot establish a new confirmatory claim or quantify uncertainty over fresh training seeds. Missing historical timeout telemetry leaves training-time effects unknown. Prompt-assigned modes do not estimate policy-chosen behavior. Any later live study needs its own authorization and preregistration, while retaining fail-closed scoring and all existing eligibility gates.

## Budget

Local deterministic Python and Git objects only. Zero new training, scoring, external evaluations, dependencies or spend. Generated work stays below 12 MiB.
