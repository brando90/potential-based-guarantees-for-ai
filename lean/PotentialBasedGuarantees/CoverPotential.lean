import Mathlib

/-!
# Cover (1965) potential-function lemma, finite-horizon bit prediction
(Statement as in Rakhlin-Sridharan, "Statistical Learning and Sequential Prediction", Prop. 2.1, proved there
via a relaxation in Sec. 25.2; here: the telescoping core, machine-checked.)

`avg φ k p` averages the potential φ over all k-bit continuations of the prefix p
(uniform coin flips).  The randomized predictor puts probability q on "next bit = true".
-/
namespace CoverPotential

noncomputable def avg (φ : List Bool → ℝ) : ℕ → List Bool → ℝ
  | 0, p => φ p
  | (k+1), p => (avg φ k (p ++ [false]) + avg φ k (p ++ [true])) / 2

/-- probability of predicting `true` after prefix p, at horizon n, with k bits still to be revealed after this one -/
noncomputable def q (φ : List Bool → ℝ) (n k : ℕ) (p : List Bool) : ℝ :=
  1/2 - (n:ℝ)/2 * (avg φ k (p ++ [true]) - avg φ k (p ++ [false]))

/-- probability that the randomized prediction is wrong when the true bit is b -/
noncomputable def mistake (φ : List Bool → ℝ) (n k : ℕ) (p : List Bool) (b : Bool) : ℝ :=
  if b then 1 - q φ n k p else q φ n k p

/-- one-step identity: mistake probability = 1/2 + n * (change of the conditional-expectation potential) -/
theorem mistake_eq (φ : List Bool → ℝ) (n k : ℕ) (p : List Bool) (b : Bool) :
    mistake φ n k p b = 1/2 + (n:ℝ) * (avg φ k (p ++ [b]) - avg φ (k+1) p) := by
  cases b <;> simp [mistake, q, avg] <;> ring

/-- Potential along a sequence y of length n: Φ_t = E[φ | y_1..y_t] -/
noncomputable def Phi (φ : List Bool → ℝ) (n : ℕ) (y : List Bool) (t : ℕ) : ℝ :=
  avg φ (n - t) (y.take t)

theorem take_succ_eq (y : List Bool) (t : ℕ) (ht : t < y.length) :
    y.take (t+1) = y.take t ++ [y.getD t false] := by
  rw [List.take_succ]
  have : y[t]? = some (y.getD t false) := by
    simp [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem ht]
  rw [this]; rfl

/-- the round-(t+1) mistake probability (0-indexed t) of the potential-based predictor -/
noncomputable def roundMistake (φ : List Bool → ℝ) (n : ℕ) (y : List Bool) (t : ℕ) : ℝ :=
  mistake φ n (n - t - 1) (y.take t) (y.getD t false)

theorem roundMistake_eq (φ : List Bool → ℝ) (n : ℕ) (y : List Bool) (hy : y.length = n)
    (t : ℕ) (ht : t < n) :
    roundMistake φ n y t = 1/2 + (n:ℝ) * (Phi φ n y (t+1) - Phi φ n y t) := by
  unfold roundMistake Phi
  rw [mistake_eq]
  have h1 : n - t - 1 + 1 = n - t := by omega
  have h2 : n - (t+1) = n - t - 1 := by omega
  rw [h2, h1, take_succ_eq y t (by omega)]

/-- Cover's lemma, core: if E φ ≥ 1/2 under fair coin flips then on EVERY sequence of length n the total
expected number of mistakes of the potential-based predictor is at most n * φ(y). -/
theorem cover_total (φ : List Bool → ℝ) (n : ℕ) (hE : 1/2 ≤ avg φ n []) (y : List Bool) (hy : y.length = n) :
    ∑ t ∈ Finset.range n, roundMistake φ n y t ≤ (n:ℝ) * φ y := by
  have hsum : ∑ t ∈ Finset.range n, roundMistake φ n y t
      = (n:ℝ)/2 + (n:ℝ) * (Phi φ n y n - Phi φ n y 0) := by
    have : ∀ t ∈ Finset.range n, roundMistake φ n y t
        = 1/2 + (n:ℝ) * (Phi φ n y (t+1) - Phi φ n y t) := fun t ht =>
      roundMistake_eq φ n y hy t (Finset.mem_range.mp ht)
    rw [Finset.sum_congr rfl this, Finset.sum_add_distrib, ← Finset.mul_sum,
      Finset.sum_range_sub (fun t => Phi φ n y t)]
    simp; ring
  have hn : Phi φ n y n = φ y := by
    simp only [Phi, Nat.sub_self, avg]
    rw [List.take_of_length_le (by omega)]
  have h0 : Phi φ n y 0 = avg φ n [] := by simp [Phi]
  rw [hsum, hn, h0]
  have hn0 : (0:ℝ) ≤ n := Nat.cast_nonneg n
  nlinarith [mul_le_mul_of_nonneg_left hE hn0]

/-- No clipping needed iff |n (Φ(p1) - Φ(p0))| ≤ 1; then q is a probability. -/
theorem q_mem_unit (φ : List Bool → ℝ) (n k : ℕ) (p : List Bool)
    (h : |(n:ℝ) * (avg φ k (p ++ [true]) - avg φ k (p ++ [false]))| ≤ 1) :
    0 ≤ q φ n k p ∧ q φ n k p ≤ 1 := by
  unfold q
  have := abs_le.mp h
  constructor <;> nlinarith [this.1, this.2]

end CoverPotential

