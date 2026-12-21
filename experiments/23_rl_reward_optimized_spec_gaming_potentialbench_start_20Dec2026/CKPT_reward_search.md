# PotentialBench reward search • 12-20-2026

Created: 12-20-2026 22:43 CST
Last updated: 12-20-2026 22:56 CST

## Goal
Test selection on compilation versus specification coverage under the [protocol](PROTOCOL.md).
## What ran
Read archived submissions and grader. [Launch](logs/launch.md) used personal Codex (73% weekly left at routing), gpt-6.3-astra ultra. Codex owns notifications. Local CPU only, zero graphics devices and zero billed calls.
## Results
A completed at least 144/192 proposals. Joint scores withheld until both arms finish.
## Stuck / blocked
Nothing.
## Next steps
Monitor `logs/search.txt`. If interrupted, resume in this folder via `python3 scripts/run.py --out results --workers 1`. Run `python3 scripts/analyze.py` after completion.
## Brando to-do
None.
## Log
- 12-20-2026 22:43 CST -- Protocol ready before scoring.
- 12-20-2026 22:47 CST -- Verified 73452f3 on main, sent launch notice, built PotentialBenchAudit and checked unscored input shapes.
- 12-20-2026 22:47 CST -- Verified 7ccc46e on main and launched the fixed search.
- 12-20-2026 22:50 CST -- Reduced concurrency after 35 evaluations, drained active compilers and resumed from the journal.
- 12-20-2026 22:53 CST -- Two generations completed in A. Five offline policy and baseline tests passed.
- 12-20-2026 22:56 CST -- Two timeouts by generation 3. Added task-level worst-case checks to apply the frozen uncertainty rule before opening joint scores. No changes to scoring or selection.
