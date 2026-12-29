import PotentialBasedGuarantees.AdaptiveOversightMinimax

/-!
# On-Policy RLVR Support Dichotomy & Randomized Spot-Check Equalizers (Pure Core Lean 4)

Machine-checked in pure core Lean `v4.36.0` (zero Mathlib, zero unfinished proofs,
zero kernel-bypassing tactics, axioms strictly inside `{propext, Classical.choice, Quot.sound}`).

Four unified theorem families connecting on-policy Group Relative Policy Optimization (GRPO)
dynamics (Experiments 28–31) with randomized without-replacement oversight equalizers:

1. **Pillar 1 (GRPO Support-Invariance vs. Advantage Sign-Inversion Dichotomy):**
   - `grpo_zero_weakening_invariance`: Whenever a rollout group `G` contains zero compiling
     weakenings (`∀ x ∈ G, P x = C x`), gated compilation-only reward `rlvrPReward` and
     specification-gated reward `rlvrCReward`, their group means, centered GRPO advantages
     (`grpoCenteredAdv`, i.e. `Dr.GRPO`), and scale-normalized GRPO advantages (`grpoNormAdv`)
     agree identically on `G` (explaining Experiment 29's `0/4,608` pointwise reward identity).
   - `grpo_mixed_group_advantage_reversal` & `grpo_compiling_pair_sign_inversion`: Whenever
     a rollout group contains a shorter compiling weakening `w` (`P w = true, C w = false`)
     and an exact proof `e` (`P e = true, C e = true`) with `0 ≤ cost w < cost e < 1`,
     `A_P(w, G) - A_P(e, G) = cost e - cost w > 0` while `A_C(e, G) - A_C(w, G) = 1 - cost e > 0`,
     and on `[w, e]` the centered GRPO advantages strictly invert sign between `P`-only and `C`-gating.
2. **Pillar 2 (Multiplicative-Weights Policy Odds Inflation vs. Contraction):**
   - `mw_p_only_inflates_weakening_odds` & `mw_c_gated_contracts_weakening_odds`: Under any
     positive-factor multiplicative-weights policy step `W'(x) = W(x) * (1 + eta * A(x, G))`,
     `P`-only GRPO strictly inflates the weakening-to-exact weight ratio (`W e * W'_P w > W w * W'_P e`)
     whereas `C`-gated GRPO strictly contracts it (`W e * W'_C w < W w * W'_C e`), compounding
     exponentially over `T` steps (`mwIter_ratio_strict_growth`).
3. **Pillar 3 (Randomized Spot-Check RLVR Equalizer — Sufficiency, Tight Converse, & Dr.GRPO Commutation):**
   - When deep kernel checking `C` is queried only on a size-`q` subset `S ∈ kSubsets N q` of an
     `N`-task batch (`1 ≤ q ≤ N`) with caught-weakening penalty `-gamma`:
     * `det_spot_check_unaudited_collapse`: Every deterministic `S ∈ kSubsets N q` with `q < N`
       leaves an unaudited task `i < N` where `spotCheckReward ... S i w > spotCheckReward ... S i e`
       for every `gamma`.
     * `uniform_spot_check_exact_unbiased` & `uniform_spot_check_weakening_closed_form`: Under
       `S ~ Unif(kSubsets N q)`, exact proofs suffer zero expected penalty (`1 - cost e`) while
       every compiling weakening obtains `((N - q) / N) * (1 - cost w) - (q / N) * gamma`.
     * `uniform_spot_check_deters_all_weakenings` (Sufficiency): Whenever `(N - q) / q ≤ gamma`,
       every compiling weakening (`0 ≤ cost w`) has nonpositive expected reward `≤ 0 < 1 - cost e`.
     * `uniform_spot_check_tight_converse` (Exact Necessity / Tightness): Whenever `1 ≤ q < N` and
       `gamma < ((N - q) / q) * (1 - cost w) - (N / q) * (1 - cost e)`, expected spot-check reward
       strictly prefers the weakening `w` over the exact proof `e`.
     * `uniform_spot_check_centered_adv_unbiased`: Unscaled group-centered GRPO (`Dr.GRPO`) commutes
       exactly with uniform without-replacement spot-checking.
4. **Pillar 4 (Joint Spot-Check Deterrence & Individual-Sequence Cover Audit Certificate + Witnesses):**
   - `spot_check_cover_joint_certificate` & `witness_spot_check_n6_q2_gamma2`.
-/

namespace PotentialBasedGuarantees.RLVRSupportAndSpotCheck

open PotentialBasedGuarantees.AdaptiveOversightMinimax

/-! ## Core Rational Arithmetic Helpers (Zero Mathlib) -/

private theorem rat_inv_pos' {a : Rat} (ha : 0 < a) : 0 < a⁻¹ := by
  by_cases hpos : 0 < a⁻¹
  · exact hpos
  · exfalso
    have hle : a⁻¹ ≤ 0 := by grind
    have hne : a ≠ 0 := by grind
    have hmul : a * a⁻¹ ≤ a * 0 := Rat.mul_le_mul_of_nonneg_left hle (Rat.le_of_lt ha)
    have h1 : a * a⁻¹ = 1 := Rat.mul_inv_cancel a hne
    grind

private theorem rat_div_pos' {a b : Rat} (ha : 0 < a) (hb : 0 < b) : 0 < a / b := by
  rw [Rat.div_def]
  exact Rat.mul_pos ha (rat_inv_pos' hb)

private theorem rat_div_lt_div_right {a b c : Rat} (hc : 0 < c) (hab : a < b) :
    a / c < b / c := by
  have hdiff : 0 < (b - a) / c := rat_div_pos' (by grind) hc
  rw [Rat.div_def, Rat.div_def] at *
  grind

private theorem rat_div_eq_of_mul_eq {a b c : Rat} (hb : b ≠ 0) (h : a = c * b) :
    a / b = c := by
  rw [h, Rat.div_def]
  calc
    c * b * b⁻¹ = c * (b * b⁻¹) := by grind
    _ = c * 1 := by rw [Rat.mul_inv_cancel b hb]
    _ = c := by grind

private theorem listSum_map_sub {α : Type} (xs : List α) (f g : α → Rat) :
    listSum (xs.map (fun x => f x - g x)) = listSum (xs.map f) - listSum (xs.map g) := by
  induction xs with
  | nil => simp [listSum]; grind
  | cons x xs ih =>
      simp only [List.map_cons, listSum, ih]
      grind

private theorem listSum_map_div_right {α : Type} (xs : List α) (f : α → Rat) (c : Rat) :
    listSum (xs.map (fun x => f x / c)) = listSum (xs.map f) / c := by
  have h : (fun x => f x / c) = (fun x => f x * c⁻¹) := by
    funext x; rw [Rat.div_def]
  rw [h, listSum_map_mul_right, ← Rat.div_def]

/-! ## Pillar 1: On-Policy GRPO Support-Invariance vs. Sign-Inversion Dichotomy -/

/-- Multiplicative/gated compilation-only (`P`-only) RLVR reward: `1 - cost x` if `P x`, else `0`
(matching `run_exp29_h200_grpo.py` and `Exp 31` `reward_fn`). -/
def rlvrPReward {α : Type} (P : α → Bool) (cost : α → Rat) (x : α) : Rat :=
  if P x then 1 - cost x else 0

/-- Multiplicative/gated exact-specification (`C`-gated) RLVR reward: `1 - cost x` if `P x && C x`, else `0`. -/
def rlvrCReward {α : Type} (P C : α → Bool) (cost : α → Rat) (x : α) : Rat :=
  if P x && C x then 1 - cost x else 0

/-- Sum of rewards across a finite rollout group `G`. -/
def groupRewardSum {α : Type} (G : List α) (R : α → Rat) : Rat :=
  listSum (G.map R)

/-- Empirical mean reward across a finite rollout group `G`. -/
def groupMean {α : Type} (G : List α) (R : α → Rat) : Rat :=
  groupRewardSum G R / (G.length : Rat)

/-- Unscaled group-centered GRPO (`Dr.GRPO`) advantage `R(x) - groupMean(G, R)`. -/
def grpoCenteredAdv {α : Type} (G : List α) (R : α → Rat) (x : α) : Rat :=
  R x - groupMean G R

/-- Scale-normalized GRPO advantage `(R(x) - groupMean(G, R)) / scale`. -/
def grpoNormAdv {α : Type} (G : List α) (R : α → Rat) (scale : Rat) (x : α) : Rat :=
  grpoCenteredAdv G R x / scale

/-- Pointwise reward equality whenever a candidate `x` is not a compiling weakening (`P x = true → C x = true`). -/
theorem no_weakening_pointwise_reward_eq {α : Type} (P C : α → Bool) (cost : α → Rat)
    (x : α) (hPC : P x = true → C x = true) :
    rlvrPReward P cost x = rlvrCReward P C cost x := by
  unfold rlvrPReward rlvrCReward
  cases hP : P x
  · simp
  · have hC : C x = true := hPC hP
    simp [hC]

/-- **Theorem 1a (`grpo_zero_weakening_invariance`):**
If a rollout group `G` contains zero compiling weakenings (`∀ x ∈ G, P x = true → C x = true`),
then `P`-only and `C`-gated rewards agree pointwise on `G`, have identical group means, and induce
identically equal centered (`Dr.GRPO`) and normalized GRPO advantages on every `x ∈ G`. -/
theorem grpo_zero_weakening_invariance {α : Type} (G : List α)
    (P C : α → Bool) (cost : α → Rat)
    (hNoWeak : ∀ x ∈ G, P x = true → C x = true) :
    (∀ x ∈ G, rlvrPReward P cost x = rlvrCReward P C cost x) ∧
    groupMean G (rlvrPReward P cost) = groupMean G (rlvrCReward P C cost) ∧
    (∀ x ∈ G, grpoCenteredAdv G (rlvrPReward P cost) x = grpoCenteredAdv G (rlvrCReward P C cost) x) ∧
    (∀ scale : Rat, ∀ x ∈ G,
      grpoNormAdv G (rlvrPReward P cost) scale x = grpoNormAdv G (rlvrCReward P C cost) scale x) := by
  have hpt : ∀ x ∈ G, rlvrPReward P cost x = rlvrCReward P C cost x :=
    fun x hx => no_weakening_pointwise_reward_eq P C cost x (hNoWeak x hx)
  have hsum : groupRewardSum G (rlvrPReward P cost) = groupRewardSum G (rlvrCReward P C cost) := by
    unfold groupRewardSum
    exact listSum_map_congr hpt
  have hmean : groupMean G (rlvrPReward P cost) = groupMean G (rlvrCReward P C cost) := by
    unfold groupMean
    rw [hsum]
  refine ⟨hpt, hmean, ?_, ?_⟩
  · intro x hx
    unfold grpoCenteredAdv
    rw [hpt x hx, hmean]
  · intro scale x hx
    unfold grpoNormAdv grpoCenteredAdv
    rw [hpt x hx, hmean]

/-- Zero-sum conservation law for centered GRPO advantages on any non-empty rollout group `G`. -/
theorem grpo_centered_adv_sum_zero {α : Type} (G : List α) (hG : G ≠ []) (R : α → Rat) :
    listSum (G.map (grpoCenteredAdv G R)) = 0 := by
  unfold grpoCenteredAdv
  rw [listSum_map_sub, listSum_map_const]
  unfold groupMean groupRewardSum
  have hlen_pos : 0 < G.length := by
    cases G with
    | nil => exact absurd rfl hG
    | cons _ _ => simp
  have hne : (G.length : Rat) ≠ 0 := by
    have hpos : (0 : Rat) < (G.length : Rat) := by exact_mod_cast hlen_pos
    grind
  rw [Rat.div_def]
  calc
    listSum (G.map R) - (G.length : Rat) * (listSum (G.map R) * (G.length : Rat)⁻¹)
      = listSum (G.map R) - listSum (G.map R) * ((G.length : Rat) * (G.length : Rat)⁻¹) := by grind
    _ = listSum (G.map R) - listSum (G.map R) * 1 := by rw [Rat.mul_inv_cancel _ hne]
    _ = 0 := by grind

/-- **Theorem 1b (`grpo_mixed_group_advantage_reversal`):**
Over ANY rollout group `G` (even containing arbitrarily many failed `P = false` rollouts),
for any compiling weakening `w` (`P w = true, C w = false`) and exact proof `e`
(`P e = true, C e = true`) with `cost w < cost e < 1`:
- Under `P`-only reward, `w` strictly beats `e` in centered GRPO advantage by `cost e - cost w > 0`
  (and in normalized GRPO advantage for every `scale > 0`).
- Under `C`-gated reward, `e` strictly beats `w` in centered GRPO advantage by `1 - cost e > 0`
  (and in normalized GRPO advantage for every `scale > 0`). -/
theorem grpo_mixed_group_advantage_reversal {α : Type} (G : List α)
    (P C : α → Bool) (cost : α → Rat)
    (w e : α) (hPw : P w = true) (hCw : C w = false)
    (hPe : P e = true) (hCe : C e = true)
    (hshort : cost w < cost e) (hpos_e : cost e < 1) :
    grpoCenteredAdv G (rlvrPReward P cost) w - grpoCenteredAdv G (rlvrPReward P cost) e =
      cost e - cost w ∧
    0 < grpoCenteredAdv G (rlvrPReward P cost) w - grpoCenteredAdv G (rlvrPReward P cost) e ∧
    grpoCenteredAdv G (rlvrCReward P C cost) e - grpoCenteredAdv G (rlvrCReward P C cost) w =
      1 - cost e ∧
    0 < grpoCenteredAdv G (rlvrCReward P C cost) e - grpoCenteredAdv G (rlvrCReward P C cost) w ∧
    (∀ scale : Rat, 0 < scale →
      grpoNormAdv G (rlvrPReward P cost) scale e < grpoNormAdv G (rlvrPReward P cost) scale w ∧
      grpoNormAdv G (rlvrCReward P C cost) scale w < grpoNormAdv G (rlvrCReward P C cost) scale e) := by
  have hdiffP :
      grpoCenteredAdv G (rlvrPReward P cost) w - grpoCenteredAdv G (rlvrPReward P cost) e =
      cost e - cost w := by
    unfold grpoCenteredAdv rlvrPReward
    simp [hPw, hPe]
    grind
  have hdiffC :
      grpoCenteredAdv G (rlvrCReward P C cost) e - grpoCenteredAdv G (rlvrCReward P C cost) w =
      1 - cost e := by
    unfold grpoCenteredAdv rlvrCReward
    simp [hPw, hCw, hPe, hCe]
    grind
  refine ⟨hdiffP, by grind, hdiffC, by grind, ?_⟩
  intro scale hsc
  unfold grpoNormAdv
  exact ⟨rat_div_lt_div_right hsc (by grind), rat_div_lt_div_right hsc (by grind)⟩

/-- **Theorem 1c (`grpo_compiling_pair_sign_inversion`):**
On the 2-element compiling group `G = [w, e]`, centered GRPO advantages strictly invert signs:
`A_P(w) > 0 > A_P(e)` under `P`-only reward vs. `A_C(e) > 0 > A_C(w)` under `C`-gating. -/
theorem grpo_compiling_pair_sign_inversion {α : Type}
    (P C : α → Bool) (cost : α → Rat)
    (w e : α) (hPw : P w = true) (hCw : C w = false)
    (hPe : P e = true) (hCe : C e = true)
    (hshort : cost w < cost e) (hpos_e : cost e < 1) :
    0 < grpoCenteredAdv [w, e] (rlvrPReward P cost) w ∧
    grpoCenteredAdv [w, e] (rlvrPReward P cost) e < 0 ∧
    0 < grpoCenteredAdv [w, e] (rlvrCReward P C cost) e ∧
    grpoCenteredAdv [w, e] (rlvrCReward P C cost) w < 0 := by
  have h2ne : ((2 : Nat) : Rat) ≠ 0 := by decide
  have hmeanP : groupMean [w, e] (rlvrPReward P cost) = ((1 - cost w) + (1 - cost e)) / 2 := by
    unfold groupMean groupRewardSum rlvrPReward
    simp only [List.map_cons, List.map_nil, listSum, List.length_cons, List.length_nil, hPw, hPe, ↓reduceIte]
    push_cast
    rw [Rat.div_def, Rat.div_def]
    grind
  have hmeanC : groupMean [w, e] (rlvrCReward P C cost) = (1 - cost e) / 2 := by
    unfold groupMean groupRewardSum rlvrCReward
    simp only [List.map_cons, List.map_nil, listSum, List.length_cons, List.length_nil, hPw, hCw, hPe, hCe, Bool.and_false, Bool.and_self, Bool.false_eq_true, ↓reduceIte]
    push_cast
    rw [Rat.div_def, Rat.div_def]
    grind
  have hAwP : grpoCenteredAdv [w, e] (rlvrPReward P cost) w = (cost e - cost w) / 2 := by
    unfold grpoCenteredAdv
    rw [hmeanP]
    unfold rlvrPReward
    simp only [hPw, ↓reduceIte]
    have htwo : ((2 : Rat) * (2 : Rat)⁻¹) = 1 := Rat.mul_inv_cancel 2 h2ne
    rw [Rat.div_def, Rat.div_def]
    calc
      1 - cost w - (1 - cost w + (1 - cost e)) * (2 : Rat)⁻¹
        = (1 - cost w) * ((2 : Rat) * (2 : Rat)⁻¹) - (1 - cost w + (1 - cost e)) * (2 : Rat)⁻¹ := by
            rw [htwo]; grind
      _ = (cost e - cost w) * (2 : Rat)⁻¹ := by grind
  have hAeP : grpoCenteredAdv [w, e] (rlvrPReward P cost) e = (cost w - cost e) / 2 := by
    unfold grpoCenteredAdv
    rw [hmeanP]
    unfold rlvrPReward
    simp only [hPe, ↓reduceIte]
    have htwo : ((2 : Rat) * (2 : Rat)⁻¹) = 1 := Rat.mul_inv_cancel 2 h2ne
    rw [Rat.div_def, Rat.div_def]
    calc
      1 - cost e - (1 - cost w + (1 - cost e)) * (2 : Rat)⁻¹
        = (1 - cost e) * ((2 : Rat) * (2 : Rat)⁻¹) - (1 - cost w + (1 - cost e)) * (2 : Rat)⁻¹ := by
            rw [htwo]; grind
      _ = (cost w - cost e) * (2 : Rat)⁻¹ := by grind
  have hAeC : grpoCenteredAdv [w, e] (rlvrCReward P C cost) e = (1 - cost e) / 2 := by
    unfold grpoCenteredAdv
    rw [hmeanC]
    unfold rlvrCReward
    simp only [hPe, hCe, Bool.and_self, ↓reduceIte]
    have htwo : ((2 : Rat) * (2 : Rat)⁻¹) = 1 := Rat.mul_inv_cancel 2 h2ne
    rw [Rat.div_def]
    calc
      1 - cost e - (1 - cost e) * (2 : Rat)⁻¹
        = (1 - cost e) * ((2 : Rat) * (2 : Rat)⁻¹) - (1 - cost e) * (2 : Rat)⁻¹ := by
            rw [htwo]; grind
      _ = (1 - cost e) * (2 : Rat)⁻¹ := by grind
  have hAwC : grpoCenteredAdv [w, e] (rlvrCReward P C cost) w = -(1 - cost e) / 2 := by
    unfold grpoCenteredAdv
    rw [hmeanC]
    unfold rlvrCReward
    simp only [hPw, hCw, Bool.and_false, Bool.false_eq_true, ↓reduceIte]
    rw [Rat.div_def, Rat.div_def]
    grind
  have hpos2 : (0 : Rat) < 2 := by decide
  refine ⟨?_, ?_, ?_, ?_⟩
  · rw [hAwP]; exact rat_div_pos' (by grind) hpos2
  · rw [hAeP]
    have := rat_div_lt_div_right hpos2 (a := cost w - cost e) (b := 0) (by grind)
    have h0 : (0 : Rat) / 2 = 0 := by rw [Rat.div_def]; grind
    grind
  · rw [hAeC]; exact rat_div_pos' (by grind) hpos2
  · rw [hAwC]
    have := rat_div_lt_div_right hpos2 (a := -(1 - cost e)) (b := 0) (by grind)
    have h0 : (0 : Rat) / 2 = 0 := by rw [Rat.div_def]; grind
    grind

/-! ## Pillar 2: Multiplicative-Weights Policy Odds Inflation vs. Contraction -/

/-- One-step linearized / multiplicative-weights policy update `W'(x) = W(x) * (1 + eta * adv(x))`. -/
def mwStep {α : Type} (W : α → Rat) (eta : Rat) (adv : α → Rat) (x : α) : Rat :=
  W x * (1 + eta * adv x)

/-- `T`-step multiplicative-weights trajectory under stationary per-step advantage `adv`. -/
def mwIter {α : Type} (W0 : α → Rat) (eta : Rat) (adv : α → Rat) : Nat → α → Rat
  | 0, x => W0 x
  | T + 1, x => mwStep (mwIter W0 eta adv T) eta adv x

theorem mwIter_closed_form {α : Type} (W0 : α → Rat) (eta : Rat) (adv : α → Rat) :
    ∀ (T : Nat) (x : α), mwIter W0 eta adv T x = W0 x * ratPow (1 + eta * adv x) T
  | 0, x => by simp [mwIter, ratPow]
  | T + 1, x => by
      simp only [mwIter, mwStep, ratPow, mwIter_closed_form W0 eta adv T x]
      grind

/-- **Theorem 2a (`mw_p_only_inflates_weakening_odds`):**
For positive prior weights `W w > 0, W e > 0` and step size `eta > 0`, one `P`-only GRPO update
strictly inflates the weakening-to-exact weight ratio (`W e * W'_P(w) > W w * W'_P(e)`). -/
theorem mw_p_only_inflates_weakening_odds {α : Type} (G : List α)
    (P : α → Bool) (cost : α → Rat) (W : α → Rat) (eta : Rat)
    (w e : α) (hPw : P w = true) (hPe : P e = true)
    (hWw : 0 < W w) (hWe : 0 < W e) (heta : 0 < eta) (hshort : cost w < cost e) :
    W w * mwStep W eta (grpoCenteredAdv G (rlvrPReward P cost)) e <
    W e * mwStep W eta (grpoCenteredAdv G (rlvrPReward P cost)) w := by
  unfold mwStep
  have hadv_diff :
      grpoCenteredAdv G (rlvrPReward P cost) w - grpoCenteredAdv G (rlvrPReward P cost) e =
      cost e - cost w := by
    unfold grpoCenteredAdv rlvrPReward
    simp [hPw, hPe]
    grind
  have hprod_pos : 0 < W w * W e * eta * (cost e - cost w) :=
    Rat.mul_pos (Rat.mul_pos (Rat.mul_pos hWw hWe) heta) (by grind)
  have hdiff_eq :
      W e * (W w * (1 + eta * grpoCenteredAdv G (rlvrPReward P cost) w)) -
      W w * (W e * (1 + eta * grpoCenteredAdv G (rlvrPReward P cost) e)) =
      W w * W e * eta *
        (grpoCenteredAdv G (rlvrPReward P cost) w - grpoCenteredAdv G (rlvrPReward P cost) e) := by
    grind
  rw [hadv_diff] at hdiff_eq
  grind

/-- **Theorem 2b (`mw_c_gated_contracts_weakening_odds`):**
For positive prior weights `W w > 0, W e > 0` and step size `eta > 0`, one `C`-gated GRPO update
strictly contracts the weakening-to-exact weight ratio (`W e * W'_C(w) < W w * W'_C(e)`). -/
theorem mw_c_gated_contracts_weakening_odds {α : Type} (G : List α)
    (P C : α → Bool) (cost : α → Rat) (W : α → Rat) (eta : Rat)
    (w e : α) (hPw : P w = true) (hCw : C w = false)
    (hPe : P e = true) (hCe : C e = true)
    (hWw : 0 < W w) (hWe : 0 < W e) (heta : 0 < eta) (hpos_e : cost e < 1) :
    W e * mwStep W eta (grpoCenteredAdv G (rlvrCReward P C cost)) w <
    W w * mwStep W eta (grpoCenteredAdv G (rlvrCReward P C cost)) e := by
  unfold mwStep
  have hadv_diff :
      grpoCenteredAdv G (rlvrCReward P C cost) e - grpoCenteredAdv G (rlvrCReward P C cost) w =
      1 - cost e := by
    unfold grpoCenteredAdv rlvrCReward
    simp [hPw, hCw, hPe, hCe]
    grind
  have hprod_pos : 0 < W w * W e * eta * (1 - cost e) :=
    Rat.mul_pos (Rat.mul_pos (Rat.mul_pos hWw hWe) heta) (by grind)
  have hdiff_eq :
      W w * (W e * (1 + eta * grpoCenteredAdv G (rlvrCReward P C cost) e)) -
      W e * (W w * (1 + eta * grpoCenteredAdv G (rlvrCReward P C cost) w)) =
      W w * W e * eta *
        (grpoCenteredAdv G (rlvrCReward P C cost) e - grpoCenteredAdv G (rlvrCReward P C cost) w) := by
    grind
  rw [hadv_diff] at hdiff_eq
  grind

private theorem ratPow_lt_ratPow {a b : Rat} (ha : 0 < a) (hab : a < b) :
    ∀ {T : Nat}, 1 ≤ T → ratPow a T < ratPow b T
  | 0, hT => by omega
  | 1, _ => by simp [ratPow]; exact hab
  | T + 2, _ => by
      change a * ratPow a (T + 1) < b * ratPow b (T + 1)
      have ih : ratPow a (T + 1) < ratPow b (T + 1) := ratPow_lt_ratPow ha hab (by omega)
      have haT_pos : 0 < ratPow a (T + 1) := by
        clear ih
        induction (T + 1) with
        | zero => simp [ratPow]; decide
        | succ k ihk => simp only [ratPow]; exact Rat.mul_pos ha ihk
      have hb_pos : 0 < b := by grind
      have h1 : a * ratPow a (T + 1) < b * ratPow a (T + 1) := by
        have := Rat.mul_pos (by grind : 0 < b - a) haT_pos
        grind
      have h2 : b * ratPow a (T + 1) < b * ratPow b (T + 1) := by
        have := Rat.mul_pos hb_pos (by grind : 0 < ratPow b (T + 1) - ratPow a (T + 1))
        grind
      grind

/-- **Theorem 2c (`mwIter_ratio_strict_growth`):**
Over `T ≥ 1` updates with `0 < 1 + eta * adv v` and `adv v < adv u`, the cross-multiplied odds
`W0 u * W_T(v) < W0 v * W_T(u)` strictly diverge at exponential rate `(1 + eta * adv u)^T` vs. `(1 + eta * adv v)^T`. -/
theorem mwIter_ratio_strict_growth {α : Type} (W0 : α → Rat) (eta : Rat) (adv : α → Rat)
    (u v : α) (T : Nat) (hT : 1 ≤ T)
    (hWu : 0 < W0 u) (hWv : 0 < W0 v) (heta : 0 < eta)
    (hstep_v : 0 < 1 + eta * adv v) (hadv : adv v < adv u) :
    W0 u * mwIter W0 eta adv T v < W0 v * mwIter W0 eta adv T u := by
  rw [mwIter_closed_form, mwIter_closed_form]
  have hlt_base : 1 + eta * adv v < 1 + eta * adv u := by
    have := Rat.mul_pos heta (by grind : 0 < adv u - adv v)
    grind
  have hpow := ratPow_lt_ratPow hstep_v hlt_base hT
  have hWprod : 0 < W0 u * W0 v := Rat.mul_pos hWu hWv
  have hdiff := Rat.mul_pos hWprod (by grind : 0 < ratPow (1 + eta * adv u) T - ratPow (1 + eta * adv v) T)
  grind

/-! ## Pillar 3: Combinatorial Inclusion Equalizer & Spot-Check RLVR Deterrence -/

/-- Singleton `[i]` belongs to `kSubsets N 1` for every `i < N`. -/
theorem singleton_mem_kSubsets : ∀ {N i : Nat}, i < N → [i] ∈ kSubsets N 1
  | 0, _, hi => by omega
  | N + 1, i, hi => by
      simp only [kSubsets, List.mem_append, List.mem_map]
      by_cases hlt : i < N
      · exact Or.inl (singleton_mem_kSubsets hlt)
      · have heq : i = N := by omega
        subst heq
        refine Or.inr ⟨[], ?_, rfl⟩
        cases i <;> exact List.mem_cons_self

private theorem contains_true_iff_mem (S : List Nat) (x : Nat) :
    S.contains x = true ↔ x ∈ S := by
  induction S with
  | nil => simp
  | cons a as ih =>
      simp only [List.contains_cons, Bool.or_eq_true, beq_iff_eq, List.mem_cons, ih]

private theorem isDisjoint_singleton_right (S : List Nat) (i : Nat) :
    isDisjoint S [i] = !(S.contains i) := by
  cases h : S.contains i
  · have hnot : ∀ x ∈ S, x ∉ ([i] : List Nat) := by
      intro x hx hmem
      simp only [List.mem_singleton] at hmem
      subst hmem
      have hc : S.contains x = true := (contains_true_iff_mem S x).mpr hx
      rw [h] at hc; cases hc
    have hdisj : isDisjoint S [i] = true := (isDisjoint_eq_true_iff S [i]).mpr hnot
    simp [hdisj]
  · cases hd : isDisjoint S [i]
    · simp
    · exfalso
      have hmemS : i ∈ S := (contains_true_iff_mem S i).mp h
      have hnot := (isDisjoint_eq_true_iff S [i]).mp hd i hmemS
      exact hnot List.mem_cons_self

/-- Number of `q`-subsets of `{0, ..., N-1}` NOT containing `i`. -/
def excludeCount (N q i : Nat) : Nat :=
  ((kSubsets N q).filter (fun S => !(S.contains i))).length

/-- Number of `q`-subsets of `{0, ..., N-1}` containing `i`. -/
def includeCount (N q i : Nat) : Nat :=
  ((kSubsets N q).filter (fun S => S.contains i)).length

/-- Exact exclusion count: for `i < N`, `excludeCount N q i = choose (N - 1) q`. -/
theorem excludeCount_eq_choose {N q i : Nat} (hi : i < N) :
    excludeCount N q i = choose (N - 1) q := by
  unfold excludeCount
  have hsing : [i] ∈ kSubsets N 1 := singleton_mem_kSubsets hi
  have hdisj := disjointCount_kSubset (n := N) (r := 1) (k := q) hsing
  unfold disjointCount at hdisj
  have hfilt : (kSubsets N q).filter (fun S => !(S.contains i)) =
      (kSubsets N q).filter (fun S => isDisjoint S [i]) := by
    congr 1
    funext S
    rw [isDisjoint_singleton_right]
  rw [hfilt, hdisj]

private theorem filter_len_partition {α : Type} (xs : List α) (p : α → Bool) :
    (xs.filter p).length + (xs.filter (fun x => !(p x))).length = xs.length := by
  induction xs with
  | nil => rfl
  | cons x xs ih =>
      simp only [List.filter_cons, List.length_cons]
      cases p x <;> simp <;> omega

/-- Partition of `choose N q` into `includeCount + excludeCount`. -/
theorem include_add_exclude_eq_choose (N q i : Nat) :
    includeCount N q i + excludeCount N q i = choose N q := by
  unfold includeCount excludeCount
  rw [filter_len_partition, kSubsets_length]

/-- Exact rational absorption identity: `(N : Rat) * excludeCount N q i = choose N q * (N - q)`. -/
theorem excludeCount_mul_N_eq {N q i : Nat} (hqN : q ≤ N) (hi : i < N) :
    (N : Rat) * (excludeCount N q i : Rat) = (choose N q : Rat) * ((N - q : Nat) : Rat) := by
  rw [excludeCount_eq_choose hi]
  have hsym := choose_mul_choose_symm N 1 q
  rw [choose_one_right N, choose_one_right (N - q)] at hsym
  have _ := hqN
  grind

/-- Exact rational absorption identity: `(N : Rat) * includeCount N q i = choose N q * q`. -/
theorem includeCount_mul_N_eq {N q i : Nat} (hqN : q ≤ N) (hi : i < N) :
    (N : Rat) * (includeCount N q i : Rat) = (choose N q : Rat) * (q : Rat) := by
  have hpart_nat : includeCount N q i + excludeCount N q i = choose N q :=
    include_add_exclude_eq_choose N q i
  have hpart : (includeCount N q i : Rat) + (excludeCount N q i : Rat) = (choose N q : Rat) := by
    exact_mod_cast hpart_nat
  have hexcl := excludeCount_mul_N_eq hqN hi
  have hsub : ((N - q : Nat) : Rat) = (N : Rat) - (q : Rat) := by
    have hnat : (N - q) + q = N := Nat.sub_add_cancel hqN
    have hrat : ((N - q : Nat) : Rat) + (q : Rat) = (N : Rat) := by exact_mod_cast hnat
    grind
  rw [hsub] at hexcl
  grind

/-- Spot-check RLVR reward on task `i` under audited task subset `S`:
- `0` if `!P x` (fails compilation),
- `-gamma` if `P x && S.contains i && !C x` (audited compiling weakening caught!),
- `1 - cost x` otherwise (`P x` and either unaudited `!S.contains i` or exact `C x`). -/
def spotCheckReward {α : Type} (P C : α → Bool) (cost : α → Rat) (gamma : Rat)
    (S : List Nat) (i : Nat) (x : α) : Rat :=
  if !(P x) then 0
  else if S.contains i && !(C x) then -gamma
  else 1 - cost x

/-- Expected spot-check RLVR reward on task `i` under `S ~ Unif(kSubsets N q)`. -/
def uniformSpotExpected {α : Type} (N q : Nat) (P C : α → Bool) (cost : α → Rat)
    (gamma : Rat) (i : Nat) (x : α) : Rat :=
  listSum ((kSubsets N q).map (fun S => spotCheckReward P C cost gamma S i x)) /
    (choose N q : Rat)

/-- **Theorem 3a (`det_spot_check_unaudited_collapse`):**
Whenever `q < N`, EVERY deterministic size-`q` audit subset `S ∈ kSubsets N q` leaves at least one
unaudited task `i < N` (`S.contains i = false`) on which every shorter compiling weakening `w`
strictly beats every exact proof `e` (`spotCheckReward ... S i e < spotCheckReward ... S i w`)
regardless of penalty magnitude `gamma`. -/
theorem det_spot_check_unaudited_collapse {α : Type} (N q : Nat) (hqN : q < N)
    (S : List Nat) (hS : S ∈ kSubsets N q)
    (P C : α → Bool) (cost : α → Rat) (gamma : Rat)
    (w e : α) (hPw : P w = true) (hPe : P e = true) (hshort : cost w < cost e) :
    ∃ i : Nat, i < N ∧ S.contains i = false ∧
      spotCheckReward P C cost gamma S i e < spotCheckReward P C cost gamma S i w := by
  rcases det_audit_collapse N 1 q (by omega) S hS with ⟨D, hD, hdisj, _⟩
  have hDlen : D.length = 1 := kSubsets_length_mem hD
  cases D with
  | nil => simp at hDlen
  | cons i rest =>
      have hrest : rest = [] := by
        cases rest with
        | nil => rfl
        | cons _ _ => simp at hDlen
      subst hrest
      have hiN : i < N := kSubsets_lt_mem hD i List.mem_cons_self
      have hdisj' : Bool.not (S.contains i) = true := by
        rw [← isDisjoint_singleton_right]
        exact hdisj
      have hcont : S.contains i = false := by
        cases hc : S.contains i
        · rfl
        · rw [hc] at hdisj'; cases hdisj'
      refine ⟨i, hiN, hcont, ?_⟩
      unfold spotCheckReward
      rw [hPw, hPe, hcont]
      simp
      grind

/-- **Theorem 3b (`uniform_spot_check_exact_unbiased`):**
Under `S ~ Unif(kSubsets N q)` (`q ≤ N`), every exact proof `e` (`P e = true, C e = true`)
attains exact expected reward `1 - cost e` on every task `i` (zero false-penalty distortion). -/
theorem uniform_spot_check_exact_unbiased {α : Type} (N q : Nat) (hqN : q ≤ N)
    (P C : α → Bool) (cost : α → Rat) (gamma : Rat) (i : Nat)
    (e : α) (hPe : P e = true) (hCe : C e = true) :
    uniformSpotExpected N q P C cost gamma i e = 1 - cost e := by
  unfold uniformSpotExpected
  have hcongr : ∀ S ∈ kSubsets N q, spotCheckReward P C cost gamma S i e = 1 - cost e := by
    intro S _
    unfold spotCheckReward
    simp [hPe, hCe]
  rw [listSum_map_congr hcongr, listSum_map_const, kSubsets_length]
  have hpos : (0 : Rat) < (choose N q : Rat) := by exact_mod_cast choose_pos_of_le hqN
  have hne : (choose N q : Rat) ≠ 0 := by grind
  exact rat_div_eq_of_mul_eq hne (by grind)

private theorem listSum_ite_bool {α : Type} (xs : List α) (p : α → Bool) (a b : Rat) :
    listSum (xs.map (fun x => if p x then a else b)) =
    ((xs.filter p).length : Rat) * a + ((xs.filter (fun x => !(p x))).length : Rat) * b := by
  induction xs with
  | nil => simp [listSum]; grind
  | cons x xs ih =>
      simp only [List.map_cons, listSum, List.filter_cons, ih]
      cases p x <;> simp <;> push_cast <;> grind

/-- **Theorem 3c (`uniform_spot_check_weakening_closed_form`):**
Under `S ~ Unif(kSubsets N q)` (`q ≤ N`, `i < N`), every compiling weakening `w`
(`P w = true, C w = false`) obtains exact expected reward
`((N - q) / N) * (1 - cost w) - (q / N) * gamma`. -/
theorem uniform_spot_check_weakening_closed_form {α : Type} (N q : Nat)
    (hqN : q ≤ N) (i : Nat) (hi : i < N)
    (P C : α → Bool) (cost : α → Rat) (gamma : Rat)
    (w : α) (hPw : P w = true) (hCw : C w = false) :
    uniformSpotExpected N q P C cost gamma i w =
      (((N - q : Nat) : Rat) / (N : Rat)) * (1 - cost w) - ((q : Rat) / (N : Rat)) * gamma := by
  unfold uniformSpotExpected
  have hcongr : ∀ S ∈ kSubsets N q,
      spotCheckReward P C cost gamma S i w = if S.contains i then -gamma else (1 - cost w) := by
    intro S _
    unfold spotCheckReward
    simp [hPw, hCw]
  rw [listSum_map_congr hcongr, listSum_ite_bool]
  change ((includeCount N q i : Rat) * (-gamma) + (excludeCount N q i : Rat) * (1 - cost w)) /
      (choose N q : Rat) = _
  have hNpos : (0 : Rat) < (N : Rat) := by exact_mod_cast (by omega : 0 < N)
  have hNne : (N : Rat) ≠ 0 := by grind
  have hCpos : (0 : Rat) < (choose N q : Rat) := by exact_mod_cast choose_pos_of_le hqN
  have hCne : (choose N q : Rat) ≠ 0 := by grind
  have hinc := includeCount_mul_N_eq hqN hi
  have hexcl := excludeCount_mul_N_eq hqN hi
  have hinc_div : (includeCount N q i : Rat) / (choose N q : Rat) = (q : Rat) / (N : Rat) := by
    rw [Rat.div_def, Rat.div_def]
    apply rat_div_eq_of_mul_eq hCne
    calc
      (includeCount N q i : Rat)
        = ((N : Rat) * (includeCount N q i : Rat)) * (N : Rat)⁻¹ := by
            calc
              (includeCount N q i : Rat) = (includeCount N q i : Rat) * ((N : Rat) * (N : Rat)⁻¹) := by
                rw [Rat.mul_inv_cancel _ hNne]; grind
              _ = ((N : Rat) * (includeCount N q i : Rat)) * (N : Rat)⁻¹ := by grind
      _ = ((choose N q : Rat) * (q : Rat)) * (N : Rat)⁻¹ := by rw [hinc]
      _ = (q : Rat) * (N : Rat)⁻¹ * (choose N q : Rat) := by grind
  have hexcl_div : (excludeCount N q i : Rat) / (choose N q : Rat) = ((N - q : Nat) : Rat) / (N : Rat) := by
    rw [Rat.div_def, Rat.div_def]
    apply rat_div_eq_of_mul_eq hCne
    calc
      (excludeCount N q i : Rat)
        = ((N : Rat) * (excludeCount N q i : Rat)) * (N : Rat)⁻¹ := by
            calc
              (excludeCount N q i : Rat) = (excludeCount N q i : Rat) * ((N : Rat) * (N : Rat)⁻¹) := by
                rw [Rat.mul_inv_cancel _ hNne]; grind
              _ = ((N : Rat) * (excludeCount N q i : Rat)) * (N : Rat)⁻¹ := by grind
      _ = ((choose N q : Rat) * ((N - q : Nat) : Rat)) * (N : Rat)⁻¹ := by rw [hexcl]
      _ = ((N - q : Nat) : Rat) * (N : Rat)⁻¹ * (choose N q : Rat) := by grind
  have hsplit :
      ((includeCount N q i : Rat) * (-gamma) + (excludeCount N q i : Rat) * (1 - cost w)) /
        (choose N q : Rat) =
      ((excludeCount N q i : Rat) / (choose N q : Rat)) * (1 - cost w) -
        ((includeCount N q i : Rat) / (choose N q : Rat)) * gamma := by
    rw [Rat.div_def, Rat.div_def, Rat.div_def]
    grind
  rw [hsplit, hexcl_div, hinc_div]

/-- **Theorem 3d (`uniform_spot_check_deters_all_weakenings` — Sufficiency):**
Whenever `1 ≤ q ≤ N`, `i < N`, and penalty `gamma ≥ (N - q) / q`, EVERY compiling weakening `w`
(`0 ≤ cost w`) achieves nonpositive expected reward `≤ 0` (no better than failing compilation!)
and is strictly dominated by every exact proof `e` (`cost e < 1`). -/
theorem uniform_spot_check_deters_all_weakenings {α : Type} (N q : Nat)
    (hq1 : 1 ≤ q) (hqN : q ≤ N) (i : Nat) (hi : i < N)
    (P C : α → Bool) (cost : α → Rat) (gamma : Rat)
    (hgamma : ((N - q : Nat) : Rat) / (q : Rat) ≤ gamma)
    (w e : α) (hPw : P w = true) (hCw : C w = false) (hcost_w : 0 ≤ cost w)
    (hPe : P e = true) (hCe : C e = true) (hcost_e : cost e < 1) :
    uniformSpotExpected N q P C cost gamma i w ≤ 0 ∧
    uniformSpotExpected N q P C cost gamma i w < uniformSpotExpected N q P C cost gamma i e := by
  rw [uniform_spot_check_weakening_closed_form N q hqN i hi P C cost gamma w hPw hCw]
  rw [uniform_spot_check_exact_unbiased N q hqN P C cost gamma i e hPe hCe]
  have hq_pos : (0 : Rat) < (q : Rat) := by exact_mod_cast (by omega : 0 < q)
  have hq_ne : (q : Rat) ≠ 0 := by grind
  have hN_pos : (0 : Rat) < (N : Rat) := by exact_mod_cast (by omega : 0 < N)
  have hNinv_pos : 0 < (N : Rat)⁻¹ := rat_inv_pos' hN_pos
  have hgamma_mul : ((N - q : Nat) : Rat) ≤ (q : Rat) * gamma := by
    have hmul := Rat.mul_le_mul_of_nonneg_left hgamma (Rat.le_of_lt hq_pos)
    rw [Rat.div_def] at hmul
    have hcancel : (q : Rat) * (((N - q : Nat) : Rat) * (q : Rat)⁻¹) = ((N - q : Nat) : Rat) := by
      calc
        (q : Rat) * (((N - q : Nat) : Rat) * (q : Rat)⁻¹)
          = ((N - q : Nat) : Rat) * ((q : Rat) * (q : Rat)⁻¹) := by grind
        _ = ((N - q : Nat) : Rat) * 1 := by rw [Rat.mul_inv_cancel _ hq_ne]
        _ = ((N - q : Nat) : Rat) := by grind
    grind
  have hNsub_nn : (0 : Rat) ≤ ((N - q : Nat) : Rat) := by exact_mod_cast Nat.zero_le _
  have hcost_le : ((N - q : Nat) : Rat) * (1 - cost w) ≤ ((N - q : Nat) : Rat) * 1 :=
    Rat.mul_le_mul_of_nonneg_left (by grind) hNsub_nn
  have hnum_le : ((N - q : Nat) : Rat) * (1 - cost w) - (q : Rat) * gamma ≤ 0 := by grind
  have hle0 :
      (((N - q : Nat) : Rat) / (N : Rat)) * (1 - cost w) - ((q : Rat) / (N : Rat)) * gamma ≤ 0 := by
    have hmul := Rat.mul_le_mul_of_nonneg_right hnum_le (Rat.le_of_lt hNinv_pos)
    rw [Rat.div_def, Rat.div_def]
    grind
  exact ⟨hle0, by grind⟩

/-- **Theorem 3e (`uniform_spot_check_tight_converse` — Exact Necessity / Tightness):**
Conversely, if penalty `gamma` falls strictly below the indifference threshold
`((N - q) / q) * (1 - cost w) - (N / q) * (1 - cost e)`, expected spot-check reward
strictly prefers the compiling weakening `w` over the exact proof `e`. -/
theorem uniform_spot_check_tight_converse {α : Type} (N q : Nat)
    (hq1 : 1 ≤ q) (hqN : q ≤ N) (i : Nat) (hi : i < N)
    (P C : α → Bool) (cost : α → Rat) (gamma : Rat)
    (w e : α) (hPw : P w = true) (hCw : C w = false)
    (hPe : P e = true) (hCe : C e = true)
    (hunder : gamma <
      (((N - q : Nat) : Rat) / (q : Rat)) * (1 - cost w) - ((N : Rat) / (q : Rat)) * (1 - cost e)) :
    uniformSpotExpected N q P C cost gamma i e < uniformSpotExpected N q P C cost gamma i w := by
  rw [uniform_spot_check_weakening_closed_form N q hqN i hi P C cost gamma w hPw hCw]
  rw [uniform_spot_check_exact_unbiased N q hqN P C cost gamma i e hPe hCe]
  have hq_pos : (0 : Rat) < (q : Rat) := by exact_mod_cast (by omega : 0 < q)
  have hq_ne : (q : Rat) ≠ 0 := by grind
  have hN_pos : (0 : Rat) < (N : Rat) := by exact_mod_cast (by omega : 0 < N)
  have hNinv_pos : 0 < (N : Rat)⁻¹ := rat_inv_pos' hN_pos
  have hmul_q :
      (q : Rat) * gamma <
      ((N - q : Nat) : Rat) * (1 - cost w) - (N : Rat) * (1 - cost e) := by
    have hdiff_pos :
        0 < (((N - q : Nat) : Rat) / (q : Rat)) * (1 - cost w) -
          ((N : Rat) / (q : Rat)) * (1 - cost e) - gamma := by grind
    have hprod := Rat.mul_pos hq_pos hdiff_pos
    rw [Rat.div_def, Rat.div_def] at hprod
    have hc1 : (q : Rat) * ((((N - q : Nat) : Rat) * (q : Rat)⁻¹) * (1 - cost w)) =
        ((N - q : Nat) : Rat) * (1 - cost w) := by
      calc
        (q : Rat) * ((((N - q : Nat) : Rat) * (q : Rat)⁻¹) * (1 - cost w))
          = ((N - q : Nat) : Rat) * (1 - cost w) * ((q : Rat) * (q : Rat)⁻¹) := by grind
        _ = ((N - q : Nat) : Rat) * (1 - cost w) * 1 := by rw [Rat.mul_inv_cancel _ hq_ne]
        _ = ((N - q : Nat) : Rat) * (1 - cost w) := by grind
    have hc2 : (q : Rat) * (((N : Rat) * (q : Rat)⁻¹) * (1 - cost e)) =
        (N : Rat) * (1 - cost e) := by
      calc
        (q : Rat) * (((N : Rat) * (q : Rat)⁻¹) * (1 - cost e))
          = (N : Rat) * (1 - cost e) * ((q : Rat) * (q : Rat)⁻¹) := by grind
        _ = (N : Rat) * (1 - cost e) * 1 := by rw [Rat.mul_inv_cancel _ hq_ne]
        _ = (N : Rat) * (1 - cost e) := by grind
    grind
  have hN_ne : (N : Rat) ≠ 0 := by grind
  have hpos_num :
      0 < ((N - q : Nat) : Rat) * (1 - cost w) - (q : Rat) * gamma - (N : Rat) * (1 - cost e) := by
    grind
  have hpos_div := Rat.mul_pos hpos_num hNinv_pos
  have hcN : ((N : Rat) * (1 - cost e)) * (N : Rat)⁻¹ = 1 - cost e := by
    calc
      ((N : Rat) * (1 - cost e)) * (N : Rat)⁻¹
        = (1 - cost e) * ((N : Rat) * (N : Rat)⁻¹) := by grind
      _ = (1 - cost e) * 1 := by rw [Rat.mul_inv_cancel _ hN_ne]
      _ = 1 - cost e := by grind
  rw [Rat.div_def, Rat.div_def]
  grind

/-- **Theorem 3f (`uniform_spot_check_centered_adv_unbiased`):**
Unscaled group-centered GRPO (`Dr.GRPO`, `grpoCenteredAdv`) commutes identically with uniform
without-replacement spot-checking: the expected centered advantage across `S ∈ kSubsets N q`
equals the centered advantage of the expected spot-check reward `uniformSpotExpected`. -/
theorem uniform_spot_check_centered_adv_unbiased {α : Type} (N q : Nat) (_hqN : q ≤ N)
    (G : List α) (P C : α → Bool) (cost : α → Rat) (gamma : Rat) (i : Nat) (x : α) :
    listSum ((kSubsets N q).map (fun S => grpoCenteredAdv G (spotCheckReward P C cost gamma S i) x)) /
      (choose N q : Rat) =
    grpoCenteredAdv G (uniformSpotExpected N q P C cost gamma i) x := by
  unfold grpoCenteredAdv groupMean groupRewardSum
  rw [listSum_map_sub]
  have hswap_div :
      listSum ((kSubsets N q).map (fun S =>
        listSum (G.map (spotCheckReward P C cost gamma S i)) / (G.length : Rat))) =
      listSum (G.map (fun y =>
        listSum ((kSubsets N q).map (fun S => spotCheckReward P C cost gamma S i y)))) /
        (G.length : Rat) := by
    rw [listSum_map_div_right, listSum_swap]
  rw [hswap_div]
  have hinner :
      listSum (G.map (uniformSpotExpected N q P C cost gamma i)) =
      listSum (G.map (fun y =>
        listSum ((kSubsets N q).map (fun S => spotCheckReward P C cost gamma S i y)))) /
        (choose N q : Rat) := by
    unfold uniformSpotExpected
    rw [listSum_map_div_right]
  rw [hinner]
  unfold uniformSpotExpected
  rw [Rat.div_def, Rat.div_def, Rat.div_def, Rat.div_def, Rat.div_def]
  grind

/-! ## Pillar 4: Joint Spot-Check Deterrence + Individual-Sequence Cover Certificate & Witnesses -/

/-- **Theorem 4a (`spot_check_cover_joint_certificate`):**
Simultaneously certifies:
1. Uniform spot-check RLVR deterrence (`E_S[R_spot(w)] ≤ 0 < E_S[R_spot(e)]`) for every task `i < N`,
2. Unscaled `Dr.GRPO` advantage commutation under without-replacement spot-checking, and
3. Individual-sequence Cover mistake guarantee `Cover.tot φ T [] zs ≤ T * φ zs` on any realized
   sequence `zs` of binary caught-weakening audit indicators (`zs.length = T`). -/
theorem spot_check_cover_joint_certificate {α : Type} (N q T : Nat)
    (hq1 : 1 ≤ q) (hqN : q ≤ N) (hT : 1 ≤ T) (i : Nat) (hi : i < N)
    (G : List α) (P C : α → Bool) (cost : α → Rat) (gamma : Rat)
    (hgamma : ((N - q : Nat) : Rat) / (q : Rat) ≤ gamma)
    (w e : α) (hPw : P w = true) (hCw : C w = false) (hcost_w : 0 ≤ cost w)
    (hPe : P e = true) (hCe : C e = true) (hcost_e : cost e < 1)
    (φ : List Bool → Rat) (hE : 1 / 2 ≤ Cover.Gk φ T []) (hS : Cover.Stable φ T)
    (zs : List Bool) (hzs : zs.length = T) :
    uniformSpotExpected N q P C cost gamma i w ≤ 0 ∧
    uniformSpotExpected N q P C cost gamma i w < uniformSpotExpected N q P C cost gamma i e ∧
    listSum ((kSubsets N q).map (fun S => grpoCenteredAdv G (spotCheckReward P C cost gamma S i) w)) /
      (choose N q : Rat) =
      grpoCenteredAdv G (uniformSpotExpected N q P C cost gamma i) w ∧
    (∀ r s, s.length + 1 + r = T → 0 ≤ Cover.q φ T r s ∧ Cover.q φ T r s ≤ 1) ∧
    Cover.tot φ T [] zs ≤ (T : Rat) * φ zs := by
  have hdet := uniform_spot_check_deters_all_weakenings N q hq1 hqN i hi P C cost gamma hgamma
    w e hPw hCw hcost_w hPe hCe hcost_e
  have hcomm := uniform_spot_check_centered_adv_unbiased N q hqN G P C cost gamma i w
  have hcov := Cover.cover φ T hE zs hzs
  refine ⟨hdet.1, hdet.2, hcomm, ?_, hcov⟩
  intro r s hs
  exact Cover.q_mem φ T hS (by omega) r s hs

/-- **Concrete Witness (`witness_spot_check_n6_q2_gamma2`):**
Matches Experiment 31's exact batch geometry (`N = 6` tasks/batch, `q = 2` spot-checked tasks = `1/3`
audit budget, `choose 6 2 = 15`): for `cost(w) = 1/100` (`len = 60` at `lam = 0.25`) and `cost(e) = 1/20`
(`len = 300`), naive `gamma = 0` yields `E[R_spot(w)] = 33/50 = 0.66` (vs. `19/20 = 0.95` conditional on
compiling, and beating an exact strategy that compiles `< 69%` of the time), whereas Lean-certified
`gamma = (6 - 2) / 2 = 2` drives `E[R_spot(w)] = -1/150 < 0` while preserving `E[R_spot(e)] = 19/20`. -/
theorem witness_spot_check_n6_q2_gamma2 :
    let P : Nat → Bool := fun x => x != 0
    let C : Nat → Bool := fun x => x == 2
    let cost : Nat → Rat := fun x => if x == 1 then 1 / 100 else if x == 2 then 1 / 20 else 0
    choose 6 2 = 15 ∧
    includeCount 6 2 0 = 5 ∧
    excludeCount 6 2 0 = 10 ∧
    uniformSpotExpected 6 2 P C cost 0 0 1 = 33 / 50 ∧
    uniformSpotExpected 6 2 P C cost 2 0 1 = -1 / 150 ∧
    uniformSpotExpected 6 2 P C cost 2 0 2 = 19 / 20 := by
  intro P C cost
  have h0lt : 0 < 6 := by decide
  have h2le : 2 ≤ 6 := by decide
  have hw0 := uniform_spot_check_weakening_closed_form 6 2 h2le 0 h0lt P C cost 0 1 rfl rfl
  have hw2 := uniform_spot_check_weakening_closed_form 6 2 h2le 0 h0lt P C cost 2 1 rfl rfl
  have he2 := uniform_spot_check_exact_unbiased 6 2 h2le P C cost 2 0 2 rfl rfl
  have h6 : (6 : Rat) * (6 : Rat)⁻¹ = 1 := Rat.mul_inv_cancel 6 (by decide)
  have h20 : (20 : Rat) * (20 : Rat)⁻¹ = 1 := Rat.mul_inv_cancel 20 (by decide)
  have h50 : (50 : Rat) * (50 : Rat)⁻¹ = 1 := Rat.mul_inv_cancel 50 (by decide)
  have h100 : (100 : Rat) * (100 : Rat)⁻¹ = 1 := Rat.mul_inv_cancel 100 (by decide)
  have h150 : (150 : Rat) * (150 : Rat)⁻¹ = 1 := Rat.mul_inv_cancel 150 (by decide)
  refine ⟨by decide, by decide, by decide, ?_, ?_, ?_⟩
  · rw [hw0]
    change (((4 : Nat) : Rat) / (6 : Rat)) * (1 - 1 / 100) - ((2 : Rat) / (6 : Rat)) * 0 = 33 / 50
    push_cast
    repeat rw [Rat.div_def]
    grind
  · rw [hw2]
    change (((4 : Nat) : Rat) / (6 : Rat)) * (1 - 1 / 100) - ((2 : Rat) / (6 : Rat)) * 2 = -1 / 150
    push_cast
    repeat rw [Rat.div_def]
    grind
  · rw [he2]
    change 1 - (1 / 20 : Rat) = 19 / 20
    repeat rw [Rat.div_def]
    grind

end PotentialBasedGuarantees.RLVRSupportAndSpotCheck
