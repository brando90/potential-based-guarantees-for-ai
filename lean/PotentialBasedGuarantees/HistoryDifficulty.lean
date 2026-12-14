import Mathlib

/-!
# Toy model for history-conditional difficulty (quadratic strata, SGD with exposure fraction q)

Stratum a ∈ {1,2} has loss  c_a + (θ - u_a)^2 / 2.  SGD with step η draws stratum 2 w.p. q and 1 w.p. 1-q:
  θ_{t+1} = θ_t - η (θ_t - u_{a_t}).
Facts machine-checked here:
 (1) the mean iterate is ū_q + (1-η)^t (m_0 - ū_q),  ū_q = (1-q) u_1 + q u_2;
 (2) at stationarity the loss gap D_1 - D_2 = c_1 - c_2 + (u_2-u_1)^2 (2q-1)/2 (variance term cancels);
 (3) the ranking of the two strata reverses between exposure q and 1-q  iff  |c_1 - c_2| < (u_2-u_1)^2 (2q-1)/2;
 (4) in a decoupled (high-capacity) model the gap  e^{-κ q1 t} - e^{-κ q2 t}  has a unique turning point
     t* = log(q2/q1) / (κ (q2 - q1)): rises before t*, falls after.
-/
namespace HistoryDifficulty

noncomputable def ubar (q u1 u2 : ℝ) : ℝ := (1 - q) * u1 + q * u2

/-- mean iterate recursion -/
noncomputable def meanIter (η ub m0 : ℝ) : ℕ → ℝ
  | 0 => m0
  | (t+1) => (1 - η) * meanIter η ub m0 t + η * ub

theorem meanIter_closed (η ub m0 : ℝ) (t : ℕ) :
    meanIter η ub m0 t - ub = (1 - η) ^ t * (m0 - ub) := by
  induction t with
  | zero => simp [meanIter]
  | succ t ih =>
    simp only [meanIter, pow_succ]
    have : meanIter η ub m0 t = ub + (1 - η) ^ t * (m0 - ub) := by linarith
    rw [this]; ring

/-- stationary loss of stratum with optimum u, offset c, common variance v -/
noncomputable def Dstat (q u1 u2 c v u : ℝ) : ℝ := c + (ubar q u1 u2 - u) ^ 2 / 2 + v

noncomputable def gap (q u1 u2 c1 c2 v : ℝ) : ℝ := Dstat q u1 u2 c1 v u1 - Dstat q u1 u2 c2 v u2

theorem gap_formula (q u1 u2 c1 c2 v : ℝ) :
    gap q u1 u2 c1 c2 v = (c1 - c2) + (u2 - u1) ^ 2 * (2 * q - 1) / 2 := by
  unfold gap Dstat ubar; ring

/-- Reversal between exposure q and 1-q iff intrinsic offset is smaller than the alignment half-contrast -/
theorem reversal_iff (q u1 u2 c1 c2 v : ℝ) :
    (0 < gap q u1 u2 c1 c2 v ∧ gap (1 - q) u1 u2 c1 c2 v < 0) ↔
      |c1 - c2| < (u2 - u1) ^ 2 * (2 * q - 1) / 2 := by
  rw [gap_formula, gap_formula, abs_lt]
  constructor
  · rintro ⟨h1, h2⟩; constructor <;> nlinarith
  · rintro ⟨h1, h2⟩; constructor <;> nlinarith

/-- decoupled model: stratum a only improves when sampled; gap between rare and frequent stratum -/
noncomputable def bump (κ q1 q2 t : ℝ) : ℝ := Real.exp (-(κ * q1 * t)) - Real.exp (-(κ * q2 * t))

noncomputable def bump' (κ q1 q2 t : ℝ) : ℝ :=
  -(κ * q1) * Real.exp (-(κ * q1 * t)) + (κ * q2) * Real.exp (-(κ * q2 * t))

theorem bump_hasDeriv (κ q1 q2 t : ℝ) : HasDerivAt (bump κ q1 q2) (bump' κ q1 q2 t) t := by
  unfold bump bump'
  have h1 : HasDerivAt (fun t : ℝ => -(κ * q1 * t)) (-(κ * q1)) t := by
    have h := ((hasDerivAt_id t).const_mul (κ * q1)).neg
    convert h using 1 <;> first | (funext x; rfl) | ring
  have h2 : HasDerivAt (fun t : ℝ => -(κ * q2 * t)) (-(κ * q2)) t := by
    have h := ((hasDerivAt_id t).const_mul (κ * q2)).neg
    convert h using 1 <;> first | (funext x; rfl) | ring
  have := (h1.exp).sub (h2.exp)
  convert this using 1
  ring

noncomputable def tstar (κ q1 q2 : ℝ) : ℝ := Real.log (q2 / q1) / (κ * (q2 - q1))

/-- first-order condition at t* -/
theorem bump'_tstar (κ q1 q2 : ℝ) (hκ : 0 < κ) (h1 : 0 < q1) (h12 : q1 < q2) :
    bump' κ q1 q2 (tstar κ q1 q2) = 0 := by
  have h2 : 0 < q2 := lt_trans h1 h12
  have hd : κ * (q2 - q1) ≠ 0 := by
    have : 0 < κ * (q2 - q1) := mul_pos hκ (by linarith)
    exact this.ne'
  have key : κ * q2 * tstar κ q1 q2 = κ * q1 * tstar κ q1 q2 + Real.log (q2 / q1) := by
    unfold tstar; field_simp; ring
  unfold bump'
  have e : Real.exp (-(κ * q2 * tstar κ q1 q2)) = Real.exp (-(κ * q1 * tstar κ q1 q2)) * (q1 / q2) := by
    rw [key, neg_add, Real.exp_add, Real.exp_neg (Real.log (q2 / q1)), Real.exp_log (div_pos h2 h1)]
    field_simp
  rw [e]; field_simp; ring

/-- sign: derivative positive before t*, negative after (t ≥ any real) -/
theorem bump'_pos_iff (κ q1 q2 t : ℝ) (hκ : 0 < κ) (h1 : 0 < q1) (h12 : q1 < q2) :
    0 < bump' κ q1 q2 t ↔ t < tstar κ q1 q2 := by
  have h2 : 0 < q2 := lt_trans h1 h12
  have hd : 0 < κ * (q2 - q1) := mul_pos hκ (by linarith)
  have hlt : t < tstar κ q1 q2 ↔ κ * (q2 - q1) * t < Real.log (q2 / q1) := by
    unfold tstar; rw [lt_div_iff₀ hd]; constructor <;> intro h <;> linarith
  rw [hlt]
  have hfac : bump' κ q1 q2 t = κ * Real.exp (-(κ * q1 * t)) * (q2 * Real.exp (-(κ * (q2 - q1) * t)) - q1) := by
    unfold bump'
    have : Real.exp (-(κ * q2 * t)) = Real.exp (-(κ * q1 * t)) * Real.exp (-(κ * (q2 - q1) * t)) := by
      rw [← Real.exp_add]; congr 1; ring
    rw [this]; ring
  rw [hfac]
  have hpos : 0 < κ * Real.exp (-(κ * q1 * t)) := mul_pos hκ (Real.exp_pos _)
  rw [mul_pos_iff_of_pos_left hpos, sub_pos]
  -- q1 < q2 * exp(-d t)  <->  d t < log(q2/q1)
  have : q1 < q2 * Real.exp (-(κ * (q2 - q1) * t)) ↔ q1 / q2 < Real.exp (-(κ * (q2 - q1) * t)) := by
    rw [div_lt_iff₀ h2]; constructor <;> intro h <;> linarith
  rw [this, ← Real.log_lt_iff_lt_exp (div_pos h1 h2), Real.log_div h1.ne' h2.ne', Real.log_div h2.ne' h1.ne']
  constructor <;> intro h <;> linarith

end HistoryDifficulty

#print axioms HistoryDifficulty.reversal_iff
#print axioms HistoryDifficulty.bump'_pos_iff
#print axioms HistoryDifficulty.bump'_tstar
#print axioms HistoryDifficulty.meanIter_closed

