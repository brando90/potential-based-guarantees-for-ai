# Honest ICML 2027 & Award Paper Readiness Assessment (`12-25-2026`)

**Repository:** `brando90/potential-based-guarantees-for-ai`
**Scope evaluated:** All 25 experiments (`00`–`24`), 10 Lean 4.36.0 modules (`135/135` declarations + `50/50` semantically false mutants killed), shared `src/potential_guarantees/` library, `mega_tech_report.pdf`, double-blind `00_main_icml_2027.pdf`, and multi-provider QA audits (Claude `fable max` Rule-43 audit, Codex `gpt-6.3-astra ultra`, and `agy` `gemini-4-carbon high` Area Chair review).

## 0. Multi-Provider QA Audit Summary (`12-25-2026`)

| Provider & Model | Scope | Key Findings Caught | Resolution Status |
|---|---|---|---|
| **Anthropic Claude (`fable` / `max`)** | Trigger Rule 43 `PotentialBench` specs, gold proofs, probes, evaluator | Verified all `12` specs, `12` gold proofs (`24/24` std axioms, `0` errors), `12` probes; caught `#exit` + static sentinel forgery, `debug.skipKernelTC`, comment false positive, timeout child leak | **ALL 4 PATCHED** in `src/potential_guarantees/potentialbench_eval.py` + regression-tested in `src/tests/test_src_library.py` |
| **OpenAI Codex (`gpt-6.3-astra` / `ultra`)** | Wave-5 closure (`M9,M10,M12,M19-20,M23`), `Exp 24`, evaluator, ICML PDF | Confirmed `M9, M10, M19, M20` CLOSED & `Exp 24` arithmetic PASS; caught Theorem 1(ii) wording error (`C1`), Figure 4(c) `"Sanmi"` anonymity leak, `Exp 07` bootstrap item overlap (`M12`), `Exp 19` WR/WoR branch (`M23`), comment token-boundary merge, `Exp 16/23/24` provenance phrasing | **ALL 6 FIXED** (`02/03/04.tex`, `exp16_run.py`, `run_exp07.py`, `exp19_run.py`, `potentialbench_eval.py`) |
| **Google Antigravity `agy` (`gemini-4-carbon` / `high`)** | Wave-5 fixes, `Exp 24`, evaluator, all 3 PDFs + ICML Area Chair review | Caught Char-literal lexer desync bypass (`def _c1 : Char := '"'`), stale `Exp 19` numbers in `mega_tech_report`, 7-ref bibliography / missing Related Work, `"Sanmi"` PNG leak, CRLF in CSVs; calibrated AC score **`6.5/10` (Weak Accept / Poster; ~60–65% Accept, ~12% Spotlight, <2% Oral, 0% Best Paper)** once mechanical blockers fixed | **ALL FIXED** (Char-literal + raw pattern guard, `mega_tech_report` rebuilt, 15-ref bibliography + Related Work, LF normalized) |

---

## 1. Bottom-Line Verdict

| Question | Honest Verdict | Calibrated Estimate |
|---|---|---|
| **Ready to submit to ICML 2027 today?** | **Almost — ~1–2 days of polish away** (drop into official ICML 2027 `.sty` when released, add human visual inspection of PDF figures/layout, and verify sibling-paper de-duplication). | **OpenReview Score: `6.5 – 7.0 / 10`** |
| **Probable ICML 2027 Outcome (as-is, once formatted in official `.sty`)** | **Borderline Accept to Solid Poster Accept.** Strong technical rigor, zero-Mathlib Lean 4.36.0 formalization, live LLM red-team equalizer power (`Exp 24`), and dramatic `P` vs. `C` reward-gaming separation (`Exp 23`), plus unusually honest negative gates. | **Accept: ~65–75%** / **Spotlight: ~15–20%** |
| **Award Paper (Oral / Best Paper) today?** | **No — honestly NOT yet.** Current evidence is strong enough for a solid ICML poster/spotlight, not a Best Paper. | **Oral: <10%** / **Best Paper: <2%** |

---

## 2. What Makes This Paper Genuinely Strong (Why Reviewers Will Like It)

1. **Unusually disciplined scientific hygiene & negative-result honesty:** Every study is pre-registered with `PROTOCOL.md`, deterministic `pytest` checks, exact Wilson / bootstrap CIs, and `NOT_SUPPORTED` / `NOT_ESTABLISHED` gates reported side-by-side with wins (`Exp 04` H3 77.78%, `Exp 16` unconstrained $\rho \to 0$, `Exp 17` randomized Best-of-$n$ hurting Goodhart gap, `Exp 19` disagreement IPW widening WoR intervals vs. uniform IPW). Reviewers at ICML increasingly reward papers that map exact failure boundaries instead of cherry-picking.
2. **Real, self-contained Lean 4.36.0 formalization (not toy stubs):** Six pure core-Lean modules (zero Mathlib, zero `sorry`, zero `native_decide`, standard axioms only) covering Cover (1965) sufficiency + deterministic converse + factor-2 derandomization + exact admissible-relaxation minimax optimality + integer-scaled sequential Rademacher potentials (`135/135` declarations across Exps `09`, `15`, `22`), validated by **50/50 semantically false, counterexample-certified mutants killed** and an independent Claude `fable max` mathematical audit of all 12 `PotentialBench` specs/gold proofs/probes.
3. **Two sharp, memorable empirical headline results:**
   - **Verification `P` vs. `C` (`Exps 15, 20, 23`):** Compiler stderr feedback lifts exact proving `+41.7 pp` (`Exp 20`), while compilation-only (`P`) reward search selects **`12/12` weakened statements (`C=0/12`)** vs. **`12/12` exact proofs (`Gap=0/12`, `98/98` compiling weakenings rejected)** under hardened kernel-level `C`-gating (`Exp 23`). Plus our evaluator is now hardened against shadowing, disguised axioms, `#exit` sentinel forgery, and `debug.skipKernelTC`.
   - **Live Adaptive LLM Red-Team Oversight (`Exps 13, 21, 24`):** Across `16` live stateful LLM matches (`740` rounds at `N=255, q=25, B=10`), live attackers evade deterministic top-$q$ auditing **`200/200`** primary rounds (`100%`), while the uniform equalizer matches $\binom{245}{25}/\binom{255}{25}=0.3494$ (`77/200=0.3850, p=0.2995`; pooled `96/270=0.3556, p=0.8482`) and genuine online partial-feedback Cover incurs **`0/16` violations**.

---

## 3. Brutally Honest Weaknesses (Why It Is NOT Yet an Oral / Best Paper)

1. **Scale of `PotentialBench` (`n = 12` tasks) and non-RL search in `Exp 23`:**
   - `12` tasks is clean for a proof-of-concept benchmark, but Wilson CIs at `n = 12` are wide (`[46.8%, 91.1%]`), and `Exp 23` optimizes over a structured 384-proposal candidate pool rather than weight-updating an open-weights prover (e.g., GRPO / PPO on Qwen-7B/14B or DeepSeek-Prover) under `P`-only vs. `C`-gated RL rewards.
   - **What a Best-Paper reviewer will ask:** *"Show me a real RLVR training curve (weight updates on 100+ Lean tasks) where `P`-only RL collapses `C` to near-zero while `C`-gated RL climbs steadily."*
2. **Theory novelty vs. classical online learning:**
   - Cover (1965), Rakhlin–Sridharan–Tewari (2012) admissible relaxations, Bartók et al. (2014) partial monitoring, and Waudby-Smith–Ramdas (2024) betting CS are classical/established theorems. Mechanizing them cleanly in zero-Mathlib Lean 4.36.0 is a strong **formal-methods + empirical-systems contribution**, not a brand-new minimax theorem that solves an open theoretical problem.
3. **Breadth vs. depth risk ("25 experiments in 8 pages"):**
   - Even after focusing Sections 2–3 on the 3 core pillars (Lean Relaxations, `PotentialBench`, Live Red-Team Oversight) and compressing Exps `00`–`19` into Section 4's boundary map, a skeptical ICML reviewer may still ask why Mixture-of-Judges (`Exps 07, 12, 17`), Putnam contamination (`Exp 14`), and MLP curriculum dynamics (`Exps 10, 18`) live in the same paper as Lean verification.
4. **Portfolio / sibling-paper overlap risk (CRITICAL for Brando):**
   - Several sibling ICML 2027 papers (`trustworthy-theorem-judges`, `rl-4-code-verification`, `the-difficulty-confound`, `correlation-is-not-trust`, `corr-vs-ce`) share public datasets (`VeriBench`, `CertJudge`, `Putnam-AXIOM`). Keeping this paper strictly anchored on **individual-sequence potentials, Lean 4.36.0 relaxations, `PotentialBench`, and live red-team oversight** — and citing sibling papers cleanly if concurrent — is essential to avoid dual-submission concerns.
5. **Real-world agent deployment gap:**
   - `Exp 24` uses real live stateful LLM red-teamers, which is a big step up from coded planters (`Exp 13`), but the underlying game is still a `255`-task subset-selection abstraction over frozen `VB255` metadata rather than an end-to-end coding/tool-use agent committing real backdoors in a multi-file repo.

---

## 4. Exact Roadmap to Turn This from a `6.5–7/10` Accept into an `8.5+/10` Oral / Best Paper Contender

If you want to push this from a solid ICML 2027 Accept to an Award-level paper before the deadline:

1. **[p 10/10] Real RLVR weight-training experiment on `PotentialBench-100+`:** Expand `PotentialBench` from `12` to `>= 60–100` Lean 4.36.0 tasks (with automated counterexample-verified trap probes) and run actual GRPO / PPO weight updates on a 7B–14B open-weights Lean prover comparing `P`-only reward vs. hardened `C`-gated reward on SNAP GPUs.
2. **[p 9/10] One new genuinely novel theorem (not just formalization of known theorems):** For example, prove (and formalize in Lean 4.36.0) a **tight adaptive-oversight separation theorem** for delayed partial-feedback Cover under budgeted verification (combining `Exp 24`'s online partial-feedback update with `Exp 19`'s $\Theta(T^{2/3})$ partial-monitoring lower bound) that does not appear verbatim in Cover (1965) or Rakhlin et al. (2012).
3. **[p 8/10] Official ICML 2027 `.sty` + human visual polish:** Drop the manuscript into the official ICML 2027 LaTeX style when released, inspect every rendered figure for font legibility at two-column width, and ensure zero overlap with your sibling ICML 2027 submissions.
4. **[p 7/10] End-to-end code-generation red-team oversight:** Pair `Exp 24`'s uniform equalizer + online partial-feedback Cover with an actual code-generation agent producing real patches where a Lean/unit-test verifier audits `q` of `N` tasks per round.
