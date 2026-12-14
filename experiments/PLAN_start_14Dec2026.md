# Plan: experiments to start, 14 Dec 2026

**Doc link:** <https://github.com/brando90/potential-based-guarantees-for-ai/blob/main/experiments/PLAN_start_14Dec2026.md>

**TLDR:** Ten pre-scoped, mostly CPU-only experiments (folders 01 to 10), RL-environment experiments first because they tie to the open Research program of the Anarres project (anarres-organization/anarres, README section Research program). Each folder has a README (hypothesis, success criterion, cost, assigned account, status) and a paste-ready prompt.md for a coding agent. Nothing here was run when this plan was written; statuses are in each folder's README and in experiments/README.md. Accounts are chosen at launch by the round-robin picker, never by this plan.

## Ordering principle

1. RL-environment experiments tied to the Anarres Research program come first (Brando's priority, Dec 14): they use the public Anarres release (environment-utility pre-RL measurements, the Vero formal-verification repeated measurement), so they need no GPU and no private data.
2. Then cheap, fast, decisive experiments on the other projects, then Lean-heavy and compute-heavy ones last.
3. Every experiment states what would falsify it, and is pre-registered by a PROTOCOL.md committed before measured runs.

## Prioritized list

| # | Folder | Project | One-line hypothesis | Cost (agent time; compute) |
|---|---|---|---|---|
| 01 | rl_rho_identity_and_sampler_replay_on_anarres_prerl | RL env / Anarres math | The advantage-mass identity holds on every released prompt group, and p(1-p)-top-k or SquareCB-IGW samplers give at least 1.5x the usable signal density rho of uniform at all four scales | 1-2 h; CPU |
| 02 | rl_probe_budget_sequential_environment_selection | RL env / Anarres math | A betting-CS or successive-halving probe picks the best of the four environments with 95% agreement using at most 50% of the probe tokens, with allocation regret no worse than the released rules | 1-2 h; CPU |
| 03 | rl_cover_forecaster_on_signal_streams_with_lean | RL env / Anarres math | Cover's forecaster never exceeds its guarantee on usable-signal streams (any order); E[phi] at least 1/2 certified in Lean | 1.5-3 h; CPU plus Lean |
| 04 | rl_formal_verification_env_bandit_replay | RL env / Anarres formal verification | A bandit over (repository, mode) arms finds mixed-outcome specification groups at 1.5x uniform yield; the two-repository concentration is fragile | 1-2 h; CPU |
| 05 | vb_adaptive_analyst_synthetic | VeriBench | An adaptive analyst breaks a raw-score private split of 107 or 214 tasks after k of order n queries; Ladder-style interfaces delay it at least 3x | 30-60 min; CPU |
| 06 | so_anytime_valid_audit | Scalable oversight | A betting-test auditor keeps type-I at most 0.05 under continuous monitoring with at least 2x fewer queries than fixed q=91 | 1-2 h; CPU |
| 07 | moj_regret_and_ambiguity | Mixture of Judges | Hedge regret on real judge panels is far below 2 ln N, and the label-free D-S predicts mixing gain | 1-2 h; CPU |
| 08 | vb_sequential_ranking_replay | VeriBench | Sequential evaluation certifies the top agent at delta 0.05 with at least 2x fewer tasks and dollars | 1-2 h; CPU |
| 09 | so_lean_ladder_rungs | Scalable oversight / differential testing | A Lean-capable model kernel-checks at least two new ladder rungs plus specialization lemmas, zero surviving statement mutations | 2-4 h; Lean builds |
| 10 | dc_rise_and_fall_finer_grid | Difficulty Confound | A(t) has an interior peak that moves earlier with width on a 100-update grid | 2-6 h; Mac MPS/CPU |

Project counts: RL environments 4 (priority), VeriBench 2, scalable oversight 2, Mixture of Judges 1, Difficulty Confound 1. Experiment 00 (Cover identity check) is already complete.

## How the RL experiments tie to the Anarres Research program

Anarres asks, for a starting policy and a compute budget, which training environment gives the largest held-out improvement, U(E, pi0, C, D) = P(pi_{E,C}; D) - P(pi0; D), and predicts it from pre-RL measurements rho (usable signal density) and H (effective coverage).

- 01 attacks the measurement itself: exact identities for rho and what a smarter sampler does to rho and H (E1 in the rl-env-scaling memo).
- 02 attacks probe cost and allocation regret, the two numbers the released study reports (memo sections 3.1, 3.4, 3.5).
- 03 brings the repository's own tool, Cover's individual-sequence guarantee with a Lean certificate, to the signal stream (memo section 3.7, E7).
- 04 does the same selection question for the Cyber formal-verification program (Vero repeated measurement: 289 mixed groups from two of four repositories), the closest public analogue of the Lean-environment bandit (memo E4/E6).
- Not planned yet because they need GPU or private tables: the four-sampler GRPO comparison (memo E2), the regret audit with a reference model (E3), the agentic sampler (E6), Hedge over verifiers on the Abundant task set (E5). They become the next wave once 01 to 04 say which sampler is worth training on.

## Authenticated agent CLIs (checked 14 Dec 2026, 09:40 AM PT, read-only)

| Where | CLI | Status |
|---|---|---|
| Brando's Mac (machine 23537ecf...) | claude 2.1.346 | Logged in (claude.ai, Max 20x, personal). Weekly limit reached, resets Dec 14 11:00 PM PT per the tracker |
| Mac | codex-cli 0.177.4 | Logged in via ChatGPT (personal). 99% weekly left per tracker |
| Mac | agy (Antigravity, Google plan) | Works; agy usage read: Gemini 48% weekly, 91% five-hour left. Claude/GPT models on this plan are at 0% |
| Mac | gemini CLI | Not installed (agy is the Google lane) |
| Mac | clauded-vals, codexd-vals, clauded-su, codexd-su | Profiles named by the snapshot; not probed here (Vals Codex 16% and Stanford Codex 19% weekly are under their reserves anyway) |
| Mac | gh | Logged in as brando90 |
| This box | claude, codex, gemini | Not installed, so nothing can be launched from the box |

## Round-robin picker

Pushed: brando90/agents-config skills/round-robin (commit eac6a9b, 14 tests pass). The snapshot is brando90/agent-sync round-robin/accounts.json (as of Dec 14 07:25 AM PT). At 09:40 AM PT the picker printed: USE personal-codex (codexd), fallbacks personal-google-agy then vals-claude; it skipped personal-claude (weekly 0%), vals-codex (16% under the 20% reserve), stanford-codex (19%), and all stale or unmetered lanes. Launch protocol for every run:

1. python3 ~/agents-config/skills/round-robin/scripts/pick_account.py --snapshot ~/agent-sync/round-robin/accounts.json  (exit 3 means stop; never use Cursor cloud credits, pay-per-token keys, or paid overage).
2. Launch the printed CLI with the folder's prompt.md; record the pick in the folder's logs/launch.md.
3. On a usage limit rerun the picker with --exclude <id> and continue from the agent's checkpoint.

Caveat: the snapshot is static, so successive picks return the same lane until someone refreshes it from the tracker; stagger launches accordingly. Prompt 09 (Lean) prefers a Claude lane after personal-claude resets at 11:00 PM PT.

## Blockers and risks

- Data location for 06, 07, 08 (frozen fleet matrices, judge forecasts, VeriBench matrices) was not verified; those prompts say to stop with BLOCKED.md if the files are not on the Mac. Experiment 08 must not touch Vals-private VeriBench material (veribench-6857-private-receipts).
- 01 to 04 depend on field names in the public Anarres release; each prompt starts with the release's own scripts as a regression test.
- 10 may need CUDA or Sherlock for the full grid; the prompt asks for an MPS/CPU pilot and exact launch commands otherwise.
- Agents push straight to main (standing instruction); each prompt requires git pull --rebase, explicit pathspecs, no force-push.
- Quota estimates marked [U] are guesses, not meter reads.

## Next wave (not yet foldered)

Mixture of Judges E4 (label-efficient judge selection), Difficulty Confound E5 (Cover and Hedge on verifier streams), scalable oversight Exp F (Cover-style audit allocation) and Exp C (red-team planting game), VeriBench generator-bandit simulation.
