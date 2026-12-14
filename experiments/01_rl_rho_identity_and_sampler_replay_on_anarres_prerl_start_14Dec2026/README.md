# Experiment 01: rho identity and offline sampler replay on Anarres pre-RL measurements

**Status: NOT_ESTABLISHED · replay BLOCKED (12-14-2026).** [Identity SUPPORTED](results.md) (numerically checked). [Missing candidate measurements](BLOCKED.md) prevent the full sampler comparison.

**Project:** RL env scaling startup / Anarres mathematics program. **Memo:** paper_latex_and_notes/memos/rl-env-scaling.md §3.1 and §5 E1.

**Anarres tie-in:** Mathematics: environment utility across model scale.

## Hypothesis

Analytical hypothesis from the [frozen protocol](PROTOCOL.md) — for independent binary rewards before admission, expected absolute leave-one-out advantage mass is $2Gp(1-p)$. The full mean gives $2(G-1)p(1-p)$. We test the masked identities and ask whether either top-k or IGW improves static density by at least 1.5× at every scale.

## Data

The [public Anarres study](https://github.com/anarres-organization/anarres/tree/67e10457d40edca9efaaf5673f31fb3a83523ce0/experiments/mathematics/environment-utility) describes 4,000 candidates per Qwen3 Base scale (cited). The [inventory](logs/inventory.txt) found 1,024 measured prompts per scale, all in the four selected quadrants (numerically checked). Only public data were used.

## Success criterion

SUPPORTED if (B) reproduces released rho within floating-point tolerance and the identity error is < 1e-9 for the stated advantage form, AND top-k or IGW achieves >= 1.5x uniform's rho at every scale with 95% bootstrap CI excluding 1.0. Report scales where it fails.

## Estimated cost

1-2 h agent time, CPU only, the Anarres data is small. Marginal cost $0 (subscription). Quota share small [U].

## Assigned account

Picker output at 09:40 AM PT Dec 14 (snapshot as of 07:25 AM PT): USE personal-codex (codexd, weekly 99% left, reserve 20%); fallbacks in order: personal-google-agy (agy), vals-claude (clauded-vals). Gated: personal-claude (weekly 0% until Dec 14 11:00 PM PT), vals-codex 16%, stanford-codex 19%. Re-run the picker at launch; the real pick is whatever it prints then.

Record the actual pick (account id, CLI, picker reading) in `logs/launch.md` when launched.

## Exact prompt

[`prompt.md`](prompt.md) holds the exact prompt (paste verbatim into the chosen CLI). Launch from the Mac clone after running the picker:

```bash
cd ~/potential-based-guarantees-for-ai && mkdir -p experiments/01_rl_rho_identity_and_sampler_replay_on_anarres_prerl_start_14Dec2026/logs
# personal-codex -> codexd
nohup codexd exec "$(cat experiments/01_rl_rho_identity_and_sampler_replay_on_anarres_prerl_start_14Dec2026/prompt.md)" > experiments/01_rl_rho_identity_and_sampler_replay_on_anarres_prerl_start_14Dec2026/logs/agent_run.log 2>&1 &
# personal-google-agy -> agy
nohup agy --dangerously-skip-permissions -p "$(cat experiments/01_rl_rho_identity_and_sampler_replay_on_anarres_prerl_start_14Dec2026/prompt.md)" > experiments/01_rl_rho_identity_and_sampler_replay_on_anarres_prerl_start_14Dec2026/logs/agent_run.log 2>&1 &
# personal-claude or vals-claude -> clauded / clauded-vals
nohup clauded -p "$(cat experiments/01_rl_rho_identity_and_sampler_replay_on_anarres_prerl_start_14Dec2026/prompt.md)" > experiments/01_rl_rho_identity_and_sampler_replay_on_anarres_prerl_start_14Dec2026/logs/agent_run.log 2>&1 &
```

## Logs and results

See [results](results.md), [the data blocker](BLOCKED.md), [aggregate logs](logs/) and [scripts](scripts/). The launch instructions above are historical. To reproduce the CPU checks from this folder, use Python 3.11, Git and curl. The tests also run under pytest.

```bash
# For a fresh checkout only
mkdir -p data_local
git clone --depth 1 https://github.com/anarres-organization/anarres.git data_local/anarres
git -C data_local/anarres fetch --depth 1 origin 67e10457d40edca9efaaf5673f31fb3a83523ce0
git -C data_local/anarres checkout --detach FETCH_HEAD

python3 -Bu scripts/regression.py > logs/regression.txt 2>&1
python3 -Bu scripts/identity.py > logs/identity.txt 2>&1
python3 -Bu scripts/test_identity.py > logs/tests.txt 2>&1
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python3 -Bm pytest -p no:cacheprovider -q scripts/test_identity.py >> logs/tests.txt 2>&1
python3 -Bu scripts/assets.py > logs/assets.txt 2>&1
python3 -Bu scripts/inventory.py > logs/inventory.txt 2>&1
```

The public asset listing is live. The pinned inventory exits with code 2 for the missing pool. The regression script writes only inside the ignored clone, apart from the redirected logs.
