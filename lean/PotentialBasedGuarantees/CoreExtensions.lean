import PotentialBasedGuarantees.CoverLemma

/-!
PotentialBasedGuarantees.CoreExtensions

Pure core Lean 4 (v4.36.0, zero Mathlib) formalization of five core theorems
extending Cover (1965):
1. `cover_necessity_converse`: Cover's necessity/converse over all 2^n binary sequences.
2. `cover_l1_derandomization`: deterministic Cover predictor vs. randomized future simulation.
3. `grpo_loo_mass_closed_form` and `grpo_loo_expectation`: leave-one-out binary GRPO
   advantage mass and exact 2*G*p*(1-p) binomial expectation.
4. `ville_step_supermartingale`: discrete one-step Ville / supermartingale inequality.
5. `piecewise2_stable` and `piecewise2_cert_n20`: 2-partition piecewise Cover potential
   stability and exact n = 20 certificate.

Each theorem is paired with a named non-vacuous `witness_*` theorem.
-/

namespace PotentialBasedGuarantees
namespace CoreExtensions

open Cover

/-! ## 1. Cover's (1965) Necessity / Converse -/

/-- Cumulative 0/1 mistakes of a deterministic online learner `alg` on remaining bits `ys`
    given history prefix `s`. -/
def detMistakes (alg : List Bool → Bool) : List Bool → List Bool → Nat
  | _, [] => 0
  | s, y :: ys => (if alg s = y then 0 else 1) + detMistakes alg (s ++ [y]) ys

theorem detMistakes_append_singleton (alg : List Bool → Bool) (p s : List Bool) (y : Bool) :
    detMistakes alg p (s ++ [y]) =
      detMistakes alg p s + (if alg (p ++ s) = y then 0 else 1) := by
  induction s generalizing p with
  | nil =>
    simp [detMistakes]
  | cons b bs ih =>
    simp only [List.cons_append, detMistakes]
    rw [ih (p ++ [b])]
    simp only [List.append_assoc, List.singleton_append]
    omega

theorem Gk_detMistakes (alg : List Bool → Bool) :
    ∀ (r : Nat) (s : List Bool),
      Gk (fun x => (detMistakes alg [] x : Rat)) r s =
        (detMistakes alg [] s : Rat) + (r : Rat) / 2 := by
  intro r
  induction r with
  | zero =>
    intro s
    simp [Gk]
    grind
  | succ r ih =>
    intro s
    simp only [Gk, ih]
    rw [detMistakes_append_singleton, detMistakes_append_singleton]
    simp only [List.nil_append]
    rcases Bool.eq_false_or_eq_true (alg s) with hb | hb <;> simp [hb] <;> push_cast <;> grind

theorem Gk_detMistakes_nil (alg : List Bool → Bool) (n : Nat) :
    Gk (fun x => (detMistakes alg [] x : Rat)) n [] = (n : Rat) / 2 := by
  rw [Gk_detMistakes]
  simp [detMistakes]
  grind

theorem Gk_scale (c : Rat) (φ : List Bool → Rat) :
    ∀ (r : Nat) (s : List Bool),
      Gk (fun x => c * φ x) r s = c * Gk φ r s := by
  intro r
  induction r with
  | zero =>
    intro s
    simp [Gk]
  | succ r ih =>
    intro s
    simp only [Gk, ih]
    grind

theorem Gk_exists_lt (f g : List Bool → Rat) :
    ∀ (r : Nat) (s : List Bool),
      Gk f r s < Gk g r s →
      ∃ ys : List Bool, ys.length = r ∧ f (s ++ ys) < g (s ++ ys) := by
  intro r
  induction r with
  | zero =>
    intro s h
    exact ⟨[], rfl, by simpa [Gk] using h⟩
  | succ r ih =>
    intro s h
    simp only [Gk] at h
    by_cases hF : Gk f r (s ++ [false]) < Gk g r (s ++ [false])
    · obtain ⟨ys, hlen, hlt⟩ := ih (s ++ [false]) hF
      refine ⟨false :: ys, by simp [hlen], ?_⟩
      simpa [List.append_assoc] using hlt
    · have hT : Gk f r (s ++ [true]) < Gk g r (s ++ [true]) := by grind
      obtain ⟨ys, hlen, hlt⟩ := ih (s ++ [true]) hT
      refine ⟨true :: ys, by simp [hlen], ?_⟩
      simpa [List.append_assoc] using hlt

/-- Cover's (1965) necessity/converse: if `0 < n` and the fair-coin expectation of `φ`
    lies strictly below `1/2`, then for every deterministic online learner `alg` there exists
    a binary sequence `ys` of length `n` on which `alg` strictly violates the bound `n * φ ys`. -/
theorem cover_necessity_converse (φ : List Bool → Rat) (n : Nat) (hn : 0 < n)
    (hE : Gk φ n [] < 1 / 2) (alg : List Bool → Bool) :
    ∃ ys : List Bool, ys.length = n ∧ (n : Rat) * φ ys < (detMistakes alg [] ys : Rat) := by
  have hnpos : (0 : Rat) < (n : Rat) := by exact_mod_cast hn
  have hlt_gk : Gk (fun x => (n : Rat) * φ x) n [] < Gk (fun x => (detMistakes alg [] x : Rat)) n [] := by
    rw [Gk_scale, Gk_detMistakes_nil]
    have hdiff : (0 : Rat) < 1 / 2 - Gk φ n [] := by grind
    have hmul : (0 : Rat) < (n : Rat) * (1 / 2 - Gk φ n []) := Rat.mul_pos hnpos hdiff
    grind
  obtain ⟨ys, hlen, hlt⟩ := Gk_exists_lt _ _ n [] hlt_gk
  exact ⟨ys, hlen, by simpa using hlt⟩

/-- Concrete non-vacuous witness for `cover_necessity_converse`: `n = 2`, constant `φ = 1/4`. -/
theorem witness_cover_necessity_converse :
    ∀ alg : List Bool → Bool,
      ∃ ys : List Bool, ys.length = 2 ∧ (2 : Rat) * ((1 : Rat) / 4) < (detMistakes alg [] ys : Rat) := by
  intro alg
  have hE : Gk (fun _ => (1 : Rat) / 4) 2 [] < 1 / 2 := by
    simp [Gk]
    grind
  exact cover_necessity_converse (fun _ => (1 : Rat) / 4) 2 (by omega) hE alg


/-! ## 2. Deterministic Cover Prediction vs. Randomized Future Simulation (L1 Derandomization) -/

/-- Deterministic Cover predictor: predicts `true` iff the future potential after `true`
    is at most the future potential after `false`. -/
def detCoverPred (φ : List Bool → Rat) (r : Nat) (s : List Bool) : Bool :=
  decide (Gk φ r (s ++ [true]) ≤ Gk φ r (s ++ [false]))

/-- 0/1 loss of the deterministic Cover predictor. -/
def detCoverLoss (φ : List Bool → Rat) (r : Nat) (s : List Bool) (y : Bool) : Rat :=
  if detCoverPred φ r s = y then 0 else 1

/-- Rational absolute value (pure core Lean). -/
def ratAbs (x : Rat) : Rat :=
  if 0 ≤ x then x else -x

theorem ratAbs_nonneg (x : Rat) : 0 ≤ ratAbs x := by
  unfold ratAbs
  split <;> grind

theorem ratAbs_mul_nonneg {c : Rat} (hc : 0 ≤ c) (x : Rat) :
    ratAbs (c * x) = c * ratAbs x := by
  unfold ratAbs
  by_cases hx : 0 ≤ x
  · have hcx : 0 ≤ c * x := Rat.mul_nonneg hc hx
    simp [hx, hcx]
  · have hnx : 0 ≤ -x := by grind
    have hcn : 0 ≤ c * (-x) := Rat.mul_nonneg hc hnx
    by_cases hcx : 0 ≤ c * x
    · have h0 : c * x = 0 := by grind
      simp [hx, hcx]
      grind
    · simp [hx, hcx]
      grind

/-- Exact L1 / expectation identity connecting randomized Cover loss `Cover.loss` and
    deterministic future-potential difference:
    (1) Fair-coin expectation of randomized Cover loss is `1/2`.
    (2) Fair-coin expectation of deterministic Cover loss is `1/2`.
    (3) The L1 loss gap `|loss true - loss false|` equals `|2*q - 1|` and `n * |Gk(false) - Gk(true)|`. -/
theorem cover_l1_derandomization (φ : List Bool → Rat) (n r : Nat) (s : List Bool) :
    (loss φ n r s false + loss φ n r s true) / 2 = 1 / 2 ∧
    (detCoverLoss φ r s false + detCoverLoss φ r s true) / 2 = 1 / 2 ∧
    ratAbs (loss φ n r s false - loss φ n r s true) =
      (n : Rat) * ratAbs (Gk φ r (s ++ [false]) - Gk φ r (s ++ [true])) := by
  refine ⟨?_, ?_, ?_⟩
  · simp [loss]; grind
  · unfold detCoverLoss
    cases detCoverPred φ r s <;> simp <;> grind
  · have hdiff :
        loss φ n r s false - loss φ n r s true =
          (n : Rat) * (Gk φ r (s ++ [false]) - Gk φ r (s ++ [true])) := by
      simp [loss, q]
      grind
    rw [hdiff]
    have hn0 : (0 : Rat) ≤ (n : Rat) := by exact_mod_cast Nat.zero_le n
    exact ratAbs_mul_nonneg hn0 _

/-- Factor-2 derandomization bound: whenever `q ∈ [0, 1]` (e.g., via `Cover.q_mem`),
    the deterministic Cover predictor's 0/1 loss on every bit `y` is at most twice
    the randomized Cover predictor's expected loss. -/
theorem cover_det_le_two_rand (φ : List Bool → Rat) (n r : Nat) (s : List Bool)
    (hq : 0 ≤ q φ n r s ∧ q φ n r s ≤ 1) (y : Bool) :
    detCoverLoss φ r s y ≤ 2 * loss φ n r s y := by
  have hn0 : (0 : Rat) ≤ (n : Rat) := by exact_mod_cast Nat.zero_le n
  unfold detCoverLoss detCoverPred loss
  by_cases hcmp : Gk φ r (s ++ [true]) ≤ Gk φ r (s ++ [false])
  · have hqge : (1 : Rat) / 2 ≤ q φ n r s := by
      unfold q
      have hd : (0 : Rat) ≤ Gk φ r (s ++ [false]) - Gk φ r (s ++ [true]) := by grind
      have hm : (0 : Rat) ≤ (n : Rat) * (Gk φ r (s ++ [false]) - Gk φ r (s ++ [true])) :=
        Rat.mul_nonneg hn0 hd
      grind
    cases y <;> simp [hcmp] <;> grind
  · have hqle : q φ n r s ≤ (1 : Rat) / 2 := by
      unfold q
      have hd : (0 : Rat) ≤ Gk φ r (s ++ [true]) - Gk φ r (s ++ [false]) := by grind
      have hm : (0 : Rat) ≤ (n : Rat) * (Gk φ r (s ++ [true]) - Gk φ r (s ++ [false])) :=
        Rat.mul_nonneg hn0 hd
      grind
    cases y <;> simp [hcmp] <;> grind

/-- Concrete non-vacuous witness for `cover_l1_derandomization` and `cover_det_le_two_rand`. -/
theorem witness_cover_l1_derandomization :
    let φ : List Bool → Rat := fun xs => if xs = [true] then 0 else 1
    (loss φ 1 0 [] false + loss φ 1 0 [] true) / 2 = 1 / 2 ∧
    ratAbs (loss φ 1 0 [] false - loss φ 1 0 [] true) = 1 ∧
    detCoverLoss φ 0 [] true ≤ 2 * loss φ 1 0 [] true := by
  dsimp only
  refine ⟨?_, ?_, ?_⟩
  · exact (cover_l1_derandomization _ 1 0 []).1
  · have h3 := (cover_l1_derandomization (fun xs => if xs = [true] then 0 else 1) 1 0 []).2.2
    rw [h3]
    simp [Gk, ratAbs]
    grind
  · refine cover_det_le_two_rand _ 1 0 [] ?_ true
    simp [q, Gk]
    grind


/-! ## 3. Leave-One-Out Binary GRPO Variance / Advantage Mass (`2 * G * p * (1 - p)`) -/

/-- Exact integer LOO binary GRPO advantage mass numerator for `k` successes in a group of `G`. -/
def grpoLooMassNat (G k : Nat) : Nat :=
  k * (G - k) + (G - k) * k

/-- Closed-form Nat identity for LOO binary GRPO advantage mass numerator. -/
theorem grpo_loo_mass_closed_form (G k : Nat) :
    grpoLooMassNat G k = 2 * k * (G - k) := by
  unfold grpoLooMassNat
  have hcomm : (G - k) * k = k * (G - k) := Nat.mul_comm (G - k) k
  rw [hcomm]
  have h2 : 2 * k * (G - k) = k * (G - k) + k * (G - k) := by
    rw [Nat.two_mul, Nat.add_mul]
  exact h2.symm

/-- Rational LOO binary GRPO L1 advantage mass for `k` successes out of `G ≥ 2` rollouts:
    `k * (1 - (k-1)/(G-1)) + (G - k) * (k/(G-1)) = 2 * k * (G - k) / (G - 1)`. -/
def grpoLooMassRat (G k : Nat) : Rat :=
  (k : Rat) * (1 - ((k : Rat) - 1) / ((G : Rat) - 1)) +
    ((G : Rat) - (k : Rat)) * ((k : Rat) / ((G : Rat) - 1))

theorem grpo_loo_mass_rat_eq (G k : Nat) (hG : 2 ≤ G) :
    grpoLooMassRat G k = 2 * (k : Rat) * ((G : Rat) - (k : Rat)) / ((G : Rat) - 1) := by
  have hG1 : ((G : Rat) - 1) ≠ 0 := by
    have : (2 : Rat) ≤ (G : Rat) := by exact_mod_cast hG
    grind
  unfold grpoLooMassRat
  grind

/-- Exact Binomial(G, p) expectation operator over `Rat`. -/
def binomExp : Nat → Rat → (Nat → Rat) → Rat
  | 0, _, f => f 0
  | G + 1, p, f => (1 - p) * binomExp G p f + p * binomExp G p (fun k => f (k + 1))

theorem binomExp_const (G : Nat) (p c : Rat) :
    binomExp G p (fun _ => c) = c := by
  induction G with
  | zero => rfl
  | succ G ih =>
    simp only [binomExp, ih]
    grind

theorem binomExp_add (G : Nat) (p : Rat) (f g : Nat → Rat) :
    binomExp G p (fun k => f k + g k) = binomExp G p f + binomExp G p g := by
  induction G generalizing f g with
  | zero => rfl
  | succ G ih =>
    simp only [binomExp, ih]
    grind

theorem binomExp_mul_const (G : Nat) (p c : Rat) (f : Nat → Rat) :
    binomExp G p (fun k => c * f k) = c * binomExp G p f := by
  induction G generalizing f with
  | zero => rfl
  | succ G ih =>
    simp only [binomExp, ih]
    grind

theorem binomExp_id (G : Nat) (p : Rat) :
    binomExp G p (fun k => (k : Rat)) = (G : Rat) * p := by
  induction G with
  | zero => simp [binomExp]
  | succ G ih =>
    simp only [binomExp, ih]
    have hshift :
        binomExp G p (fun k => ((k + 1 : Nat) : Rat)) =
          binomExp G p (fun k => (k : Rat) + 1) := by
      congr 1
      funext k
      push_cast
      rfl
    rw [hshift, binomExp_add, ih, binomExp_const]
    push_cast
    grind

theorem binomExp_k_mul_G_sub_k (G : Nat) (p : Rat) :
    binomExp G p (fun k => (k : Rat) * ((G : Rat) - (k : Rat))) =
      (G : Rat) * ((G : Rat) - 1) * p * (1 - p) := by
  induction G with
  | zero => simp [binomExp]
  | succ G ih =>
    simp only [binomExp]
    have h1 :
        binomExp G p (fun k => (k : Rat) * (((G + 1 : Nat) : Rat) - (k : Rat))) =
          binomExp G p (fun k => (k : Rat) * ((G : Rat) - (k : Rat)) + (k : Rat)) := by
      congr 1
      funext k
      push_cast
      grind
    have h2 :
        binomExp G p (fun k => ((k + 1 : Nat) : Rat) * (((G + 1 : Nat) : Rat) - ((k + 1 : Nat) : Rat))) =
          binomExp G p (fun k => (k : Rat) * ((G : Rat) - (k : Rat)) + ((G : Rat) - (k : Rat))) := by
      congr 1
      funext k
      push_cast
      grind
    have hsub :
        binomExp G p (fun k => (G : Rat) - (k : Rat)) = (G : Rat) * (1 - p) := by
      have heq :
          binomExp G p (fun k => (G : Rat) - (k : Rat)) =
            binomExp G p (fun k => (G : Rat) + (-1) * (k : Rat)) := by
        congr 1
        funext k
        grind
      rw [heq, binomExp_add, binomExp_const, binomExp_mul_const, binomExp_id]
      grind
    rw [h1, h2, binomExp_add, binomExp_add, ih, binomExp_id, hsub]
    push_cast
    grind

/-- Exact expectation characterization of leave-one-out binary GRPO advantage mass:
    for all `G ≥ 2` and `p : Rat`, `E_{K ~ Bin(G, p)}[grpoLooMassRat G K] = 2 * G * p * (1 - p)`. -/
theorem grpo_loo_expectation (G : Nat) (hG : 2 ≤ G) (p : Rat) :
    binomExp G p (fun k => grpoLooMassRat G k) = 2 * (G : Rat) * p * (1 - p) := by
  have hG1 : ((G : Rat) - 1) ≠ 0 := by
    have : (2 : Rat) ≤ (G : Rat) := by exact_mod_cast hG
    grind
  have hfun :
      binomExp G p (fun k => grpoLooMassRat G k) =
        binomExp G p (fun k => (2 / ((G : Rat) - 1)) * ((k : Rat) * ((G : Rat) - (k : Rat)))) := by
    congr 1
    funext k
    rw [grpo_loo_mass_rat_eq G k hG]
    grind
  rw [hfun, binomExp_mul_const, binomExp_k_mul_G_sub_k]
  grind

/-- Concrete non-vacuous witness for `grpo_loo_mass_closed_form` and `grpo_loo_expectation`:
    `G = 4`, `k = 2`, `p = 1/2`. -/
theorem witness_grpo_loo :
    grpoLooMassNat 4 2 = 8 ∧
    binomExp 4 ((1 : Rat) / 2) (fun k => grpoLooMassRat 4 k) = 2 := by
  refine ⟨?_, ?_⟩
  · rw [grpo_loo_mass_closed_form]
  · rw [grpo_loo_expectation 4 (by omega) ((1 : Rat) / 2)]
    grind


/-! ## 4. Discrete One-Step Ville / Supermartingale Inequality -/

/-- Weighted sum over a finite list of outcomes. -/
def wsum {α : Type} (f : α → Nat) : List α → Nat
  | [] => 0
  | x :: xs => f x + wsum f xs

/-- Total weight of outcomes where wealth `W1` reaches or exceeds threshold `M`. -/
def hitWeight {α : Type} (w W1 : α → Nat) (M : Nat) : List α → Nat
  | [] => 0
  | x :: xs => (if M ≤ W1 x then w x else 0) + hitWeight w W1 M xs

theorem hitWeight_mul_le_wsum {α : Type} (w W1 : α → Nat) (M : Nat) (xs : List α) :
    hitWeight w W1 M xs * M ≤ wsum (fun x => w x * W1 x) xs := by
  induction xs with
  | nil => simp [hitWeight, wsum]
  | cons x xs ih =>
    simp only [hitWeight, wsum, Nat.add_mul]
    by_cases hM : M ≤ W1 x
    · simp only [hM, ↓reduceIte]
      have hterm : w x * M ≤ w x * W1 x := Nat.mul_le_mul_left (w x) hM
      omega
    · simp only [hM, ↓reduceIte, Nat.zero_mul, Nat.zero_add]
      omega

/-- Discrete one-step Ville / supermartingale inequality (exact Nat form):
    if the weighted expected next-step wealth `∑ w(x) W1(x)` is at most `Z * W0`,
    then the hitting weight `hitWeight w W1 M xs` satisfies `hitWeight * M ≤ Z * W0`. -/
theorem ville_step_supermartingale {α : Type} (w W1 : α → Nat) (W0 M Z : Nat) (xs : List α)
    (hsuper : wsum (fun x => w x * W1 x) xs ≤ Z * W0) :
    hitWeight w W1 M xs * M ≤ Z * W0 :=
  Nat.le_trans (hitWeight_mul_le_wsum w W1 M xs) hsuper

/-- Rational probability form of one-step Ville's inequality: `Pr[W1 ≥ M] ≤ W0 / M`. -/
theorem ville_step_supermartingale_rat {α : Type} (w W1 : α → Nat) (W0 M Z : Nat) (xs : List α)
    (hZ : 0 < Z) (hM : 0 < M)
    (hsuper : wsum (fun x => w x * W1 x) xs ≤ Z * W0) :
    (hitWeight w W1 M xs : Rat) / (Z : Rat) ≤ (W0 : Rat) / (M : Rat) := by
  have hnat := ville_step_supermartingale w W1 W0 M Z xs hsuper
  have hrat : (hitWeight w W1 M xs : Rat) * (M : Rat) ≤ (Z : Rat) * (W0 : Rat) := by
    exact_mod_cast hnat
  have hZpos : (0 : Rat) < (Z : Rat) := by exact_mod_cast hZ
  have hMpos : (0 : Rat) < (M : Rat) := by exact_mod_cast hM
  have hZM : (0 : Rat) < (Z : Rat) * (M : Rat) := Rat.mul_pos hZpos hMpos
  have h1 : (hitWeight w W1 M xs : Rat) / (Z : Rat) * ((Z : Rat) * (M : Rat)) =
      (hitWeight w W1 M xs : Rat) * (M : Rat) := by grind
  have h2 : (W0 : Rat) / (M : Rat) * ((Z : Rat) * (M : Rat)) = (Z : Rat) * (W0 : Rat) := by grind
  by_cases hle : (hitWeight w W1 M xs : Rat) / (Z : Rat) ≤ (W0 : Rat) / (M : Rat)
  · exact hle
  · exfalso
    have hdiff : (0 : Rat) < (hitWeight w W1 M xs : Rat) / (Z : Rat) - (W0 : Rat) / (M : Rat) := by
      grind
    have hpos := Rat.mul_pos hdiff hZM
    have hlt : (W0 : Rat) / (M : Rat) * ((Z : Rat) * (M : Rat)) <
        (hitWeight w W1 M xs : Rat) / (Z : Rat) * ((Z : Rat) * (M : Rat)) := by grind
    rw [h1, h2] at hlt
    grind

/-- Concrete non-vacuous witness for `ville_step_supermartingale`:
    fair double-or-nothing step from `W0 = 1` with threshold `M = 2`, hitting mass `≤ 1/2`. -/
theorem witness_ville_step_supermartingale :
    let xs : List Bool := [false, true]
    let w : Bool → Nat := fun _ => 1
    let W1 : Bool → Nat := fun b => if b then 2 else 0
    hitWeight w W1 2 xs * 2 ≤ 2 * 1 ∧
    (hitWeight w W1 2 xs : Rat) / (2 : Rat) ≤ (1 : Rat) / (2 : Rat) := by
  dsimp only
  have hsuper : wsum (fun x : Bool => 1 * (if x then 2 else 0)) [false, true] ≤ 2 * 1 := by
    decide
  exact ⟨ville_step_supermartingale _ _ 1 2 2 [false, true] hsuper,
         ville_step_supermartingale_rat _ _ 1 2 2 [false, true] (by omega) (by omega) hsuper⟩


/-! ## 5. 2-Partition Piecewise Cover Potential Stability and Exact n = 20 Certificate -/

/-- Count of `true` bits in a Boolean list. -/
def countTrue : List Bool → Nat
  | [] => 0
  | b :: bs => (if b then 1 else 0) + countTrue bs

theorem countTrue_append (a b : List Bool) :
    countTrue (a ++ b) = countTrue a + countTrue b := by
  induction a with
  | nil => simp [countTrue]
  | cons x xs ih =>
    simp only [List.cons_append, countTrue, ih]
    omega

/-- Best-constant-expert mistake count on a block of length `len` with `k` ones. -/
def blockBest (len k : Nat) : Nat :=
  min k (len - k)

/-- 2-partition piecewise Cover potential for horizon `n1 + n2` with regret budget `m`. -/
def piecewise2Phi (n1 n2 m : Nat) (s : List Bool) : Rat :=
  ((blockBest n1 (countTrue (s.take n1)) +
    blockBest n2 (countTrue (s.drop n1)) + m : Nat) : Rat) / ((n1 + n2 : Nat) : Rat)

theorem blockBest_step (len k : Nat) :
    blockBest len k ≤ blockBest len (k + 1) + 1 ∧
    blockBest len (k + 1) ≤ blockBest len k + 1 := by
  unfold blockBest
  omega

theorem take_flip_left (n1 : Nat) (a c : List Bool) (ha : a.length < n1) (b : Bool) :
    (a ++ [b] ++ c).take n1 = a ++ [b] ++ c.take (n1 - a.length - 1) ∧
    (a ++ [b] ++ c).drop n1 = c.drop (n1 - a.length - 1) := by
  have h1 : (a ++ ([b] ++ c)).take n1 = a ++ ([b] ++ c).take (n1 - a.length) := by
    rw [List.take_append]
    have hle : a.length ≤ n1 := by omega
    rw [List.take_of_length_le hle]
  have h2 : ([b] ++ c).take (n1 - a.length) = b :: c.take (n1 - a.length - 1) := by
    cases h : n1 - a.length with
    | zero => omega
    | succ d =>
      simp only [List.singleton_append, List.take_succ_cons]
      simp
  have h3 : (a ++ ([b] ++ c)).drop n1 = ([b] ++ c).drop (n1 - a.length) := by
    rw [List.drop_append]
    have hle : a.length ≤ n1 := by omega
    rw [List.drop_of_length_le hle, List.nil_append]
  have h4 : ([b] ++ c).drop (n1 - a.length) = c.drop (n1 - a.length - 1) := by
    cases h : n1 - a.length with
    | zero => omega
    | succ d =>
      simp only [List.singleton_append, List.drop_succ_cons]
      simp
  constructor
  · simpa [List.append_assoc] using h1.trans (congrArg (a ++ ·) h2)
  · simpa [List.append_assoc] using h3.trans h4

theorem take_flip_right (n1 : Nat) (a c : List Bool) (ha : n1 ≤ a.length) (b : Bool) :
    (a ++ [b] ++ c).take n1 = a.take n1 ∧
    (a ++ [b] ++ c).drop n1 = a.drop n1 ++ [b] ++ c := by
  constructor
  · rw [List.append_assoc, List.take_append_of_le_length ha]
  · rw [List.append_assoc, List.drop_append_of_le_length ha, List.append_assoc]

/-- Stability of the 2-partition piecewise Cover potential: flipping any single bit
    changes `piecewise2Phi n1 n2 m` by at most `1 / (n1 + n2)`. -/
theorem piecewise2_stable (n1 n2 m : Nat) :
    Stable (piecewise2Phi n1 n2 m) (n1 + n2) := by
  intro a c hlen
  have hN0 : (0 : Rat) ≤ ((n1 + n2 : Nat) : Rat) := by exact_mod_cast Nat.zero_le (n1 + n2)
  unfold piecewise2Phi
  by_cases ha : a.length < n1
  · obtain ⟨htF, hdF⟩ := take_flip_left n1 a c ha false
    obtain ⟨htT, hdT⟩ := take_flip_left n1 a c ha true
    rw [htF, hdF, htT, hdT]
    have hcF : countTrue (a ++ [false] ++ c.take (n1 - a.length - 1)) =
        countTrue a + countTrue (c.take (n1 - a.length - 1)) := by
      simp [countTrue_append, countTrue]
    have hcT : countTrue (a ++ [true] ++ c.take (n1 - a.length - 1)) =
        countTrue a + countTrue (c.take (n1 - a.length - 1)) + 1 := by
      simp [countTrue_append, countTrue]
      omega
    rw [hcF, hcT]
    have hstep := blockBest_step n1 (countTrue a + countTrue (c.take (n1 - a.length - 1)))
    have hle1 : (blockBest n1 (countTrue a + countTrue (c.take (n1 - a.length - 1))) : Rat) ≤
        (blockBest n1 (countTrue a + countTrue (c.take (n1 - a.length - 1)) + 1) : Rat) + 1 := by
      exact_mod_cast hstep.1
    have hle2 : (blockBest n1 (countTrue a + countTrue (c.take (n1 - a.length - 1)) + 1) : Rat) ≤
        (blockBest n1 (countTrue a + countTrue (c.take (n1 - a.length - 1))) : Rat) + 1 := by
      exact_mod_cast hstep.2
    push_cast
    by_cases hN : n1 + n2 = 0
    · omega
    · have hNpos : (0 : Rat) < ((n1 + n2 : Nat) : Rat) := by exact_mod_cast Nat.pos_of_ne_zero hN
      have hinv : (0 : Rat) ≤ 1 / ((n1 + n2 : Nat) : Rat) := by
        have := Rat.inv_pos.mpr hNpos
        grind
      have hdiv : ∀ x y : Rat, x - y ≤ 1 → x / ((n1 + n2 : Nat) : Rat) - y / ((n1 + n2 : Nat) : Rat) ≤ 1 / ((n1 + n2 : Nat) : Rat) := by
        intro x y hxy
        have h1 : (0 : Rat) ≤ 1 - (x - y) := by grind
        have hm := Rat.mul_nonneg h1 hinv
        grind
      have hd1 :
          ((blockBest n1 (countTrue a + countTrue (c.take (n1 - a.length - 1))) : Rat) +
           (blockBest n2 (countTrue (c.drop (n1 - a.length - 1))) : Rat) + (m : Rat)) -
          ((blockBest n1 (countTrue a + countTrue (c.take (n1 - a.length - 1)) + 1) : Rat) +
           (blockBest n2 (countTrue (c.drop (n1 - a.length - 1))) : Rat) + (m : Rat)) ≤ 1 := by
        grind
      have hd2 :
          ((blockBest n1 (countTrue a + countTrue (c.take (n1 - a.length - 1)) + 1) : Rat) +
           (blockBest n2 (countTrue (c.drop (n1 - a.length - 1))) : Rat) + (m : Rat)) -
          ((blockBest n1 (countTrue a + countTrue (c.take (n1 - a.length - 1))) : Rat) +
           (blockBest n2 (countTrue (c.drop (n1 - a.length - 1))) : Rat) + (m : Rat)) ≤ 1 := by
        grind
      exact ⟨by simpa using hdiv _ _ hd1, by simpa using hdiv _ _ hd2⟩
  · have hge : n1 ≤ a.length := by omega
    obtain ⟨htF, hdF⟩ := take_flip_right n1 a c hge false
    obtain ⟨htT, hdT⟩ := take_flip_right n1 a c hge true
    rw [htF, hdF, htT, hdT]
    have hcF : countTrue (a.drop n1 ++ [false] ++ c) =
        countTrue (a.drop n1) + countTrue c := by
      simp [countTrue_append, countTrue]
    have hcT : countTrue (a.drop n1 ++ [true] ++ c) =
        countTrue (a.drop n1) + countTrue c + 1 := by
      simp [countTrue_append, countTrue]
      omega
    rw [hcF, hcT]
    have hstep := blockBest_step n2 (countTrue (a.drop n1) + countTrue c)
    have hle1 : (blockBest n2 (countTrue (a.drop n1) + countTrue c) : Rat) ≤
        (blockBest n2 (countTrue (a.drop n1) + countTrue c + 1) : Rat) + 1 := by
      exact_mod_cast hstep.1
    have hle2 : (blockBest n2 (countTrue (a.drop n1) + countTrue c + 1) : Rat) ≤
        (blockBest n2 (countTrue (a.drop n1) + countTrue c) : Rat) + 1 := by
      exact_mod_cast hstep.2
    push_cast
    by_cases hN : n1 + n2 = 0
    · omega
    · have hNpos : (0 : Rat) < ((n1 + n2 : Nat) : Rat) := by exact_mod_cast Nat.pos_of_ne_zero hN
      have hinv : (0 : Rat) ≤ 1 / ((n1 + n2 : Nat) : Rat) := by
        have := Rat.inv_pos.mpr hNpos
        grind
      have hdiv : ∀ x y : Rat, x - y ≤ 1 → x / ((n1 + n2 : Nat) : Rat) - y / ((n1 + n2 : Nat) : Rat) ≤ 1 / ((n1 + n2 : Nat) : Rat) := by
        intro x y hxy
        have h1 : (0 : Rat) ≤ 1 - (x - y) := by grind
        have hm := Rat.mul_nonneg h1 hinv
        grind
      have hd1 :
          ((blockBest n1 (countTrue (a.take n1)) : Rat) +
           (blockBest n2 (countTrue (a.drop n1) + countTrue c) : Rat) + (m : Rat)) -
          ((blockBest n1 (countTrue (a.take n1)) : Rat) +
           (blockBest n2 (countTrue (a.drop n1) + countTrue c + 1) : Rat) + (m : Rat)) ≤ 1 := by
        grind
      have hd2 :
          ((blockBest n1 (countTrue (a.take n1)) : Rat) +
           (blockBest n2 (countTrue (a.drop n1) + countTrue c + 1) : Rat) + (m : Rat)) -
          ((blockBest n1 (countTrue (a.take n1)) : Rat) +
           (blockBest n2 (countTrue (a.drop n1) + countTrue c) : Rat) + (m : Rat)) ≤ 1 := by
        grind
      exact ⟨by simpa using hdiv _ _ hd1, by simpa using hdiv _ _ hd2⟩

/-! ### Exact `n = 20` (`n1 = 10, n2 = 10`) finite certificate via block factorization -/

theorem Gk_add (f g : List Bool → Rat) :
    ∀ (r : Nat) (s : List Bool),
      Gk (fun x => f x + g x) r s = Gk f r s + Gk g r s := by
  intro r
  induction r with
  | zero => intro s; simp [Gk]
  | succ r ih => intro s; simp only [Gk, ih]; grind

theorem Gk_const (c : Rat) :
    ∀ (r : Nat) (s : List Bool), Gk (fun _ => c) r s = c := by
  intro r
  induction r with
  | zero => intro s; simp [Gk]
  | succ r ih => intro s; simp only [Gk, ih]; grind

theorem Gk_split (f : List Bool → Rat) (r1 r2 : Nat) (s : List Bool) :
    Gk f (r1 + r2) s = Gk (fun t => Gk f r2 t) r1 s := by
  induction r1 generalizing s with
  | zero => simp [Gk]
  | succ r1 ih =>
    have h : r1 + 1 + r2 = (r1 + r2) + 1 := by omega
    rw [h, Gk, Gk, ih, ih]

theorem Gk_indep_suffix (g : List Bool → Rat) (n1 : Nat) :
    ∀ (r2 : Nat) (s : List Bool), n1 ≤ s.length →
      Gk (fun x => g (x.take n1)) r2 s = g (s.take n1) := by
  intro r2
  induction r2 with
  | zero => intro s _; simp [Gk]
  | succ r2 ih =>
    intro s hs
    simp only [Gk]
    have hF : (s ++ [false]).take n1 = s.take n1 := List.take_append_of_le_length hs
    have hT : (s ++ [true]).take n1 = s.take n1 := List.take_append_of_le_length hs
    rw [ih (s ++ [false]) (by simp; omega), ih (s ++ [true]) (by simp; omega), hF, hT]
    grind

theorem Gk_shift_drop (g : List Bool → Rat) (n1 : Nat) :
    ∀ (r2 : Nat) (p u : List Bool), p.length = n1 →
      Gk (fun x => g (x.drop n1)) r2 (p ++ u) = Gk g r2 u := by
  intro r2
  induction r2 with
  | zero =>
    intro p u hp
    simp only [Gk]
    rw [List.drop_append_of_le_length (by omega), List.drop_of_length_le (by omega), List.nil_append]
  | succ r2 ih =>
    intro p u hp
    simp only [Gk, List.append_assoc]
    rw [ih p (u ++ [false]) hp, ih p (u ++ [true]) hp]

theorem Gk_piecewise2_eq (n1 n2 m : Nat) :
    Gk (piecewise2Phi n1 n2 m) (n1 + n2) [] =
      (Gk (fun x => (blockBest n1 (countTrue x) : Rat)) n1 [] +
       Gk (fun x => (blockBest n2 (countTrue x) : Rat)) n2 [] + (m : Rat)) /
        ((n1 + n2 : Nat) : Rat) := by
  have hrew :
      piecewise2Phi n1 n2 m =
        fun s => (1 / ((n1 + n2 : Nat) : Rat)) *
          ((blockBest n1 (countTrue (s.take n1)) : Rat) +
           (blockBest n2 (countTrue (s.drop n1)) : Rat) + (m : Rat)) := by
    funext s
    unfold piecewise2Phi
    push_cast
    grind
  rw [hrew, Gk_scale, Gk_add, Gk_add, Gk_const]
  have h1 :
      Gk (fun s => (blockBest n1 (countTrue (s.take n1)) : Rat)) (n1 + n2) [] =
        Gk (fun x => (blockBest n1 (countTrue x) : Rat)) n1 [] := by
    rw [Gk_split]
    have hinner :
        ∀ (r : Nat) (s : List Bool), s.length + r = n1 →
          Gk (fun t => Gk (fun x => (blockBest n1 (countTrue (x.take n1)) : Rat)) n2 t) r s =
            Gk (fun x => (blockBest n1 (countTrue x) : Rat)) r s := by
      intro r
      induction r with
      | zero =>
        intro s hs
        simp only [Gk]
        rw [Gk_indep_suffix (fun u => (blockBest n1 (countTrue u) : Rat)) n1 n2 s (by omega)]
        rw [List.take_of_length_le (by omega)]
      | succ r ih =>
        intro s hs
        simp only [Gk]
        rw [ih (s ++ [false]) (by simp; omega), ih (s ++ [true]) (by simp; omega)]
    exact hinner n1 [] (by simp)
  have h2 :
      Gk (fun s => (blockBest n2 (countTrue (s.drop n1)) : Rat)) (n1 + n2) [] =
        Gk (fun x => (blockBest n2 (countTrue x) : Rat)) n2 [] := by
    rw [Gk_split]
    have hinner :
        ∀ (r : Nat) (s : List Bool), s.length + r = n1 →
          Gk (fun t => Gk (fun x => (blockBest n2 (countTrue (x.drop n1)) : Rat)) n2 t) r s =
            Gk (fun x => (blockBest n2 (countTrue x) : Rat)) n2 [] := by
      intro r
      induction r with
      | zero =>
        intro s hs
        simp only [Gk]
        have hsh := Gk_shift_drop (fun u => (blockBest n2 (countTrue u) : Rat)) n1 n2 s [] (by omega)
        simpa using hsh
      | succ r ih =>
        intro s hs
        simp only [Gk]
        rw [ih (s ++ [false]) (by simp; omega), ih (s ++ [true]) (by simp; omega)]
        grind
    exact hinner n1 [] (by simp)
  rw [h1, h2]
  grind

/-- Exact integer numerator `2^n * E[blockBest n (countTrue x)]` computed via Pascal row. -/
def pascal : Nat → List Nat
  | 0 => [1]
  | n + 1 => let p := pascal n; List.zipWith (· + ·) (0 :: p) (p ++ [0])

def blockSum (n : Nat) : Nat :=
  (pascal n).zipIdx.foldl (fun acc (c, k) => acc + c * blockBest n k) 0

/-- Exact `Gk` value for `blockBest 10 (countTrue x)` over all `2^10 = 1024` sequences. -/
theorem Gk_blockBest_10 :
    Gk (fun x => (blockBest 10 (countTrue x) : Rat)) 10 [] = (3860 : Rat) / 1024 := by
  decide +kernel

/-- Exact `n = 20` (`n1 = 10, n2 = 10`) finite certificate for the 2-partition piecewise Cover
    potential: regret budget `m = 3` certifies `Gk ≥ 1/2`. -/
theorem piecewise2_cert_n20 :
    (1 : Rat) / 2 ≤ Gk (piecewise2Phi 10 10 3) 20 [] := by
  have h := Gk_piecewise2_eq 10 10 3
  rw [h, Gk_blockBest_10]
  push_cast
  grind

/-- Sharpness of the `n = 20` certificate: `m = 2` strictly fails the `1/2` threshold. -/
theorem piecewise2_cert_n20_sharp :
    Gk (piecewise2Phi 10 10 2) 20 [] < (1 : Rat) / 2 := by
  have h := Gk_piecewise2_eq 10 10 2
  rw [h, Gk_blockBest_10]
  push_cast
  grind

/-- Concrete non-vacuous witness for `piecewise2_stable` and `piecewise2_cert_n20`:
    Cover's algorithm achieves the 2-partition piecewise bound with `m = 3` on every length-20 sequence. -/
theorem witness_piecewise2 (ys : List Bool) (hy : ys.length = 20) :
    Stable (piecewise2Phi 10 10 3) 20 ∧
    tot (piecewise2Phi 10 10 3) 20 [] ys ≤ (20 : Rat) * piecewise2Phi 10 10 3 ys :=
  ⟨piecewise2_stable 10 10 3, cover (piecewise2Phi 10 10 3) 20 piecewise2_cert_n20 ys hy⟩

end CoreExtensions
end PotentialBasedGuarantees
