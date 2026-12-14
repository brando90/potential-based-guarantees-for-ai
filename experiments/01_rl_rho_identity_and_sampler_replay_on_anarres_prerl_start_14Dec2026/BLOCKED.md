# Sampler replay blocked by missing candidate measurements

**NOT_ESTABLISHED · 12-14-2026** — The [regression and identity checks](results.md) are complete. The [frozen protocol](PROTOCOL.md) stops before sampling.

## Missing inputs (numerically checked)

The [public study](https://github.com/anarres-organization/anarres/tree/67e10457d40edca9efaaf5673f31fb3a83523ce0/experiments/mathematics/environment-utility) describes construction from 4,000 candidates per starting policy. The [inventory](logs/inventory.txt) counts distinct train IDs with both prompt features and response measurements. Each released quadrant contains 256 prompts. The counts below exhaust the pinned files, so there is no resampling uncertainty.

| Qwen3 Base | Required | Joined | Missing |
|---|---:|---:|---:|
| 1.7B | 4,000 | 1,024 | 2,976 |
| 4B | 4,000 | 1,024 | 2,976 |
| 8B | 4,000 | 1,024 | 2,976 |
| 14B | 4,000 | 1,024 | 2,976 |

## Where the search ended (cited and numerically checked)

- Checked the shallow clone in `data_local/anarres`, commit `67e10457d40edca9efaaf5673f31fb3a83523ce0`. Under `experiments/mathematics/environment-utility/`, [verified the study manifest](logs/regression.txt) and joined `data/prerl_measurements/*/*.json` to `data/training_cells/*.jsonl`. The other data directories hold evaluation panels.
- Reviewed `results/` and the inputs named in [the selection script](https://github.com/anarres-organization/anarres/blob/67e10457d40edca9efaaf5673f31fb3a83523ce0/experiments/mathematics/environment-utility/scripts/select_v4_abc_cells.py). The release lacks the upstream panel, shortlists and scored shards referenced under `stage0/` and `stage_a/` through `stage_c/`. The 14B file in `results/independent_candidate/14b_uniform_v4_256_manifest.json` selects 64 IDs from each published quadrant and contributes zero new IDs.
- Searched the [entire pinned tree](logs/inventory.txt) for candidate paths, OpenR1 IDs, the reward field, pre-RL directory references and selection metadata. The [public GitHub release assets](logs/assets.txt) list CLI packages and related files. No full study pool was located.

## What would unblock replay (analytical)

A versioned public supplement must identify the complete candidate pool per scale and supply the missing starting-policy groups. For each prompt it needs a join key, prompt length or text, source, problem type, parseability and the response records with sample index, binary correctness, truncation and generated token count. Include a normalized prompt hash or the means to check test disjointness. Earlier selection probes, if available, would separate ranking from scoring.

The quadrants were deliberately selected on signal and admission. Sampling only their union changes the uniform comparator and the top-k frontier. Pooling across scales mixes policies. Neither recovers the requested comparison. No substitute replay, private data or new model calls were used.
