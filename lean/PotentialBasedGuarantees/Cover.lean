import Mathlib

/-! Cover (1965) potential-function lemma, as stated in Rakhlin's 6.883 Lecture 1 (Lemma 1 / Corollary 2).
Labels are Bool (true = +1, false = -1).  Phi t p is the "potential" of a length-t prefix p. -/

namespace OLR

/-- sign of a label -/
def sgn (b : Bool) : ℝ := if b then 1 else -1

/-- prefix of the first t labels of an infinite sequence -/
def pre (y : ℕ → Bool) (t : ℕ) : List Bool := (List.range t).map y

lemma pre_succ (y : ℕ → Bool) (t : ℕ) : pre y (t+1) = pre y t ++ [y t] := by
  simp [pre, List.range_succ]

/-- the equalizer strategy q_t(p) = n (Phi_{t+1}(p,-1) - Phi_{t+1}(p,+1)) (mean of a ±1 prediction) -/
noncomputable def q (n : ℕ) (Phi : ℕ → List Bool → ℝ) (t : ℕ) (p : List Bool) : ℝ :=
  (n:ℝ) * (Phi (t+1) (p ++ [false]) - Phi (t+1) (p ++ [true]))

/-- expected normalised mistake of a randomized predictor with mean q on outcome sign s -/
noncomputable def eloss (n : ℕ) (qq s : ℝ) : ℝ := (1 / (n:ℝ)) * ((1 - qq * s) / 2)

/-- one-step identity (eq. (3)-(4) in the lecture notes): loss + Phi_{t} - Phi_{t+1} - 1/(2n) = 0 for either outcome -/
lemma one_step (n : ℕ) (hn : 0 < n) (Phi : ℕ → List Bool → ℝ) (t : ℕ) (p : List Bool)
    (hrec : Phi t p = (Phi (t+1) (p ++ [true]) + Phi (t+1) (p ++ [false])) / 2) (b : Bool) :
    eloss n (q n Phi t p) (sgn b) + Phi t p - Phi (t+1) (p ++ [b]) - 1 / (2 * (n:ℝ)) = 0 := by
  have hn' : (n:ℝ) ≠ 0 := by positivity
  cases b <;> simp [eloss, q, sgn, hrec] <;> field_simp <;> ring

/-- the algorithm is a legal randomized predictor (q in [-1,1]) when Phi has 1/n-bounded differences -/
lemma q_mem (n : ℕ) (hn : 0 < n) (Phi : ℕ → List Bool → ℝ) (t : ℕ) (p : List Bool)
    (hd : |Phi (t+1) (p ++ [true]) - Phi (t+1) (p ++ [false])| ≤ 1 / (n:ℝ)) :
    -1 ≤ q n Phi t p ∧ q n Phi t p ≤ 1 := by
  have hn' : (0:ℝ) < n := by exact_mod_cast hn
  have h := abs_le.mp hd
  unfold q
  constructor
  · have : (n:ℝ) * (Phi (t+1) (p ++ [true]) - Phi (t+1) (p ++ [false])) ≤ 1 := by
      have := mul_le_mul_of_nonneg_left h.2 hn'.le
      have e : (n:ℝ) * (1 / (n:ℝ)) = 1 := by field_simp
      linarith
    nlinarith
  · have : -1 ≤ (n:ℝ) * (Phi (t+1) (p ++ [true]) - Phi (t+1) (p ++ [false])) := by
      have := mul_le_mul_of_nonneg_left h.1 hn'.le
      have e : (n:ℝ) * (-(1 / (n:ℝ))) = -1 := by field_simp
      linarith
    nlinarith

/-- Cover's lemma, exact form: on EVERY sequence, expected normalised mistakes = Phi_N(prefix) - Phi_0 + N/(2n). -/
theorem cover_sum (n : ℕ) (hn : 0 < n) (Phi : ℕ → List Bool → ℝ)
    (hrec : ∀ t p, p.length = t → Phi t p = (Phi (t+1) (p ++ [true]) + Phi (t+1) (p ++ [false])) / 2)
    (y : ℕ → Bool) (N : ℕ) :
    ∑ t ∈ Finset.range N, eloss n (q n Phi t (pre y t)) (sgn (y t))
      = Phi N (pre y N) - Phi 0 [] + (N:ℝ) / (2 * (n:ℝ)) := by
  induction N with
  | zero => simp [pre]
  | succ N ih =>
    rw [Finset.sum_range_succ, ih]
    have hlen : (pre y N).length = N := by simp [pre]
    have h1 := one_step n hn Phi N (pre y N) (hrec N (pre y N) hlen) (y N)
    rw [pre_succ]
    push_cast
    have : (↑N + 1 : ℝ) / (2 * (n:ℝ)) = (N:ℝ) / (2 * (n:ℝ)) + 1 / (2 * (n:ℝ)) := by ring
    rw [this]
    linarith

/-- Corollary 2 (Cover): if Phi_0 = E phi >= 1/2 then the algorithm's expected average mistake rate is <= phi(y) on every sequence. -/
theorem cover_corollary (n : ℕ) (hn : 0 < n) (Phi : ℕ → List Bool → ℝ)
    (hrec : ∀ t p, p.length = t → Phi t p = (Phi (t+1) (p ++ [true]) + Phi (t+1) (p ++ [false])) / 2)
    (h0 : 1 / 2 ≤ Phi 0 []) (y : ℕ → Bool) :
    ∑ t ∈ Finset.range n, eloss n (q n Phi t (pre y t)) (sgn (y t)) ≤ Phi n (pre y n) := by
  rw [cover_sum n hn Phi hrec y n]
  have hn' : (n:ℝ) ≠ 0 := by positivity
  have : (n:ℝ) / (2 * (n:ℝ)) = 1 / 2 := by field_simp
  rw [this]; linarith

end OLR

#print axioms OLR.cover_corollary
#print axioms OLR.cover_sum
#print axioms OLR.q_mem
