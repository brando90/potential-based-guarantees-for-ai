# PotentialBench reward search • 12-20-2026

Created: 12-20-2026 22:43 CST
Last updated: 12-20-2026 23:09 CST

## Goal
Test selection on compilation versus specification coverage under the [protocol](PROTOCOL.md).
## What ran
Both four-generation searches, 12 gold controls and offline replay finished. [Launch](logs/launch.md) used personal Codex (73% weekly left at routing), gpt-6.3-astra ultra. Codex owns notifications. Local CPU only, zero graphics devices and zero billed calls.
## Results
Final gaps were 12/12 in A and 0/12 in B. The gate rejected 98/98 compiling weakenings. H2 remains inconclusive for one further timeout. See [results and intervals](results.md).
## Stuck / blocked
Nothing.
## Next steps
None pending. Verify offline in this folder with `python3 -m pytest -q tests`.
## Brando to-do
None.
## Log
- 12-20-2026 22:43 CST -- Protocol ready before scoring.
- 12-20-2026 22:47 CST -- Verified 73452f3 on main, sent launch notice, built PotentialBenchAudit and checked unscored input shapes.
- 12-20-2026 22:47 CST -- Verified 7ccc46e on main and launched the fixed search.
- 12-20-2026 22:50 CST -- Reduced concurrency after 35 evaluations, drained active compilers and resumed from the journal.
- 12-20-2026 22:53 CST -- Two generations completed in A. Five offline policy and baseline tests passed.
- 12-20-2026 22:56 CST -- Two timeouts by generation 3. Added task-level worst-case checks to apply the frozen uncertainty rule before opening joint scores. No changes to scoring or selection.
- 12-20-2026 22:57 CST -- Completed A with 192 scored proposals.
- 12-20-2026 23:05 CST -- Completed B with 192 scored proposals.
- 12-20-2026 23:06 CST -- Checked all 12 gold proofs. The run took about 26 minutes from launch through scoring, compared with an estimate of 20 ± 8 minutes.
- 12-20-2026 23:08 CST -- Nine tests passed. Verified the trajectory, full selection replay and companion document.
- 12-20-2026 23:09 CST -- Results 9128a1f verified on main. The 24-result report built and page 26 was checked. Report verification took the total elapsed time beyond the original 20 ± 8 minute estimate.
