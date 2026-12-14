import Mathlib
open Finset

namespace OLR

/-- Ambiguity (Krogh-Vedelsby) decomposition for the squared loss of a linear pool:
    loss(pool) = weighted-average loss - weighted diversity.  Coordinatewise this is the
    Brier / RPS identity (RPS = sum over cumulative coordinates of such terms). -/
theorem ambiguity {ι : Type*} (s : Finset ι) (w c : ι → ℝ) (hw : ∑ i ∈ s, w i = 1) (y : ℝ) :
    (∑ i ∈ s, w i * c i - y) ^ 2
      = ∑ i ∈ s, w i * (c i - y) ^ 2 - ∑ i ∈ s, w i * (c i - ∑ j ∈ s, w j * c j) ^ 2 := by
  set m := ∑ j ∈ s, w j * c j with hm
  have e1 : ∑ i ∈ s, w i * (c i - y) ^ 2 = ∑ i ∈ s, w i * c i ^ 2 - 2 * y * m + y ^ 2 := by
    have : ∀ i ∈ s, w i * (c i - y) ^ 2 = w i * c i ^ 2 - 2 * y * (w i * c i) + y ^ 2 * w i := by
      intro i _; ring
    rw [sum_congr rfl this, sum_add_distrib, sum_sub_distrib, ← mul_sum, ← mul_sum, hw, hm]; ring
  have e2 : ∑ i ∈ s, w i * (c i - m) ^ 2 = ∑ i ∈ s, w i * c i ^ 2 - m ^ 2 := by
    have : ∀ i ∈ s, w i * (c i - m) ^ 2 = w i * c i ^ 2 - 2 * m * (w i * c i) + m ^ 2 * w i := by
      intro i _; ring
    rw [sum_congr rfl this, sum_add_distrib, sum_sub_distrib, ← mul_sum, ← mul_sum, hw, ← hm]; ring
  rw [e1, e2]; ring

/-- Aggregating-algorithm regret bound from a mixability hypothesis: if the pooled learner's per-round loss
    lp t satisfies  sum_i exp(-eta L_{t+1,i}) <= exp(-eta lp_t) * sum_i exp(-eta L_{t,i})   (this is what eta-mixability /
    exp-concavity of the loss gives for exponential weights), then regret to every judge is <= ln N / eta. -/
theorem aggregating_regret {N : ℕ} (hN : 0 < N) (η : ℝ) (hη : 0 < η) (T : ℕ)
    (L : ℕ → Fin N → ℝ) (hL0 : ∀ i, L 0 i = 0) (lp : ℕ → ℝ)
    (hmix : ∀ t, ∑ i, Real.exp (-η * L (t+1) i) ≤ Real.exp (-η * lp t) * ∑ i, Real.exp (-η * L t i)) :
    ∀ i, ∑ t ∈ range T, lp t ≤ L T i + Real.log N / η := by
  intro i
  have hW : ∀ n : ℕ, ∑ j, Real.exp (-η * L n j) ≤ (N:ℝ) * Real.exp (-η * ∑ t ∈ range n, lp t) := by
    intro n
    induction n with
    | zero => simp [hL0]
    | succ n ih =>
      calc ∑ j, Real.exp (-η * L (n+1) j) ≤ Real.exp (-η * lp n) * ∑ j, Real.exp (-η * L n j) := hmix n
        _ ≤ Real.exp (-η * lp n) * ((N:ℝ) * Real.exp (-η * ∑ t ∈ range n, lp t)) :=
            mul_le_mul_of_nonneg_left ih (Real.exp_pos _).le
        _ = (N:ℝ) * Real.exp (-η * ∑ t ∈ range (n+1), lp t) := by
            rw [sum_range_succ, mul_add, show -η * ∑ t ∈ range n, lp t + -η * lp n = -η * ∑ t ∈ range n, lp t + -η * lp n from rfl, Real.exp_add]; ring_nf
  have h1 : Real.exp (-η * L T i) ≤ (N:ℝ) * Real.exp (-η * ∑ t ∈ range T, lp t) :=
    le_trans (single_le_sum (f := fun j => Real.exp (-η * L T j)) (fun j _ => (Real.exp_pos _).le) (mem_univ i)) (hW T)
  have hNpos : (0:ℝ) < N := by exact_mod_cast hN
  have h2 := Real.log_le_log (Real.exp_pos _) h1
  rw [Real.log_exp, Real.log_mul hNpos.ne' (Real.exp_pos _).ne', Real.log_exp] at h2
  have h3 : η * ∑ t ∈ range T, lp t ≤ η * L T i + Real.log N := by linarith
  have h4 : ∑ t ∈ range T, lp t ≤ L T i + Real.log N / η := by
    have h5 : ∑ t ∈ range T, lp t - L T i ≤ Real.log N / η := by
      rw [le_div_iff₀ hη]; linarith
    linarith
  exact h4

end OLR

#print axioms OLR.ambiguity
#print axioms OLR.aggregating_regret
