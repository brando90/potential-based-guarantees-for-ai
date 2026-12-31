# Experiment 33 results (live)

**Status:** `RUNNING` (launched `12-30-2026 22:36 PST`). PREREG locked at [`7f55a55`](https://github.com/brando90/potential-based-guarantees-for-ai/commit/7f55a55) before any rollout. The analyzer and 7 deterministic tests landed at [`036a772`](https://github.com/brando90/potential-based-guarantees-for-ai/commit/036a772), also before any result.

**Model / harness / compute:** `Qwen/Qwen3-8B` (snapshot `b968826d9c46dd6066d109eabc6255188de91218`), 4-bit NF4 QLoRA `r=16`, `lr=1e-4`, `kl_beta=0.02`, chat template with `enable_thinking=False`. `mercury2.stanford.edu` A4000 GPUs `2..8`, one process per GPU. Verifier: Lean `v4.36.0` `score_pb60` (`20 s` train, `30 s` held-out, fail-closed). Spend: `$0.00`.

| GPU | Cell | Log |
|---|---|---|
| 2 / 4 / 6 | Arm A `P_only`, seeds `20261230 / 20261231 / 20261232` | `/lfs/mercury2/0/brando9/pbg_exp33/logs/exp33_P_only_g{2,4,6}.log` |
| 3 / 5 / 7 | Arm C `Uniform_SpotCheck_gamma2`, same seeds | `/lfs/mercury2/0/brando9/pbg_exp33/logs/exp33_Uniform_SpotCheck_gamma2_g{3,5,7}.log` |
| 8 | Base, 3 seeds in sequence | `/lfs/mercury2/0/brando9/pbg_exp33/logs/exp33_Base_g8.log` |

## Early train telemetry (descriptive only)

At step 1, train weakening rates were `4/24` to `10/24` per cell. `Qwen3-8B` therefore puts compiling weakenings into on-policy training support, unlike Experiment 32's DeepSeek backbone. After step 1 the LoRA-B norm was `0.467` (it starts at `0`), so the weights are updating.

Held-out results and the pre-registered gates go here once harvested.
