# Launch record

- Launched: 2026-12-20 22:40 CST (Brando's Mac, clean clone ~/pbg-runs/23; launched by the Grok Bot executor after Brando said: "do just 1 important experiment, that's enough.")
- Snapshot: ~/agent-sync/round-robin/accounts.json on the Mac (mtime Dec 20 22:35 CT; fresher than the box copy, mtime Dec 20 21:04 CT)
- Command: python3 ~/agents-config/skills/round-robin/scripts/pick_account.py --snapshot ~/agent-sync/round-robin/accounts.json (exit 0)
- Picker output:

~~~text
USE: personal-codex (Personal Codex) with cli: codexd
why: weekly 73% left (reserve 20%), read 2026-12-20T20:18:36-08:00 (0.3h ago)
how: Personal ChatGPT login, Codex native quota read on skampere1 (~/.codex); on the Mac use codexd.
fallbacks, in order: personal-claude (clauded), stanford-claude (clauded-su), cursor-ultra (agent), grok-ultra (grok), vals-codex (codexd-vals)
skipped:
  personal-google-agy: claude_gpt_weekly 14% left (reserve 20%)
  stanford-codex: weekly 0% left (reserve 20%)
  stair-enterprise-claude: setup pending; no meter
  stair-bm-key: no read time
  stanford-gateway-key: no read time
  stanford-google: no CLI to launch it with
  sundial: writing route only; no quota meter; no CLI
  koyejo-lab-key: no read time
  allen-gemini-key: marked stale: provider quota unverified; Doc read 12/10 log check
  ub9cw-own: the coworker's own replies and thinking, not a rotation lane
  vals-claude: five_hour 0% left (reserve 20%)
  vals-key: no read time
~~~

- CLI launched: codex --sandbox danger-full-access --ask-for-approval never exec (the body of the codexd alias; aliases do not load in non-interactive shells), prompt from prompt.md, background via nohup, log experiments/23_rl_reward_optimized_spec_gaming_potentialbench_start_20Dec2026/logs/agent_run.log
- Scope: exactly one experiment (23).
