import PotentialBasedGuarantees.CoverLemma
import Std

/-!
An exact fair-walk model of the signal forecaster, using only Lean's standard library.
The state z is ones minus zeros so far. A branch has probability 1/2.
The recursion uses integers with cleared denominators. Rates are exact rationals.
-/

namespace SignalCover

def paths (n : Nat) : Int := 2 ^ n

theorem paths_pos (n : Nat) : 0 < paths n := Int.pow_pos (by decide)

theorem paths_step (n : Nat) : paths (n + 1) = paths n * 2 := Int.pow_succ _ _

/-- Sum over the 2^r equally likely continuations. -/
def fair (f : Int → Int) : Nat → Int → Int
  | 0, z => f z
  | r + 1, z => fair f r (z - 1) + fair f r (z + 1)

def mag (z : Int) : Int := z.natAbs

def walk := fair mag

/-- Divide by 2*n*paths n for the terminal rate.
The first term counts minority labels, the second is the fair absolute deviation. -/
def phi (n : Nat) (z : Int) : Int :=
  paths n * ((n : Int) - mag z) + walk n 0

theorem fair_affine (a b : Int) (f : Int → Int) (r : Nat) (z : Int) :
    fair (fun x => a * f x + b) r z = a * fair f r z + paths r * b := by
  induction r generalizing z with
  | zero => simp [fair, paths]
  | succ r ih =>
    simp only [fair, ih, paths_step]
    grind

theorem conditional_phi (n r : Nat) (z : Int) :
    fair (phi n) r z = paths r * (paths n * n + walk n 0) - paths n * walk r z := by
  have e : phi n = fun x => (-paths n) * mag x + (paths n * n + walk n 0) := by
    funext x
    unfold phi
    grind
  rw [e, fair_affine]
  unfold walk
  grind

/-- E_eps[phi] = 1/2 for any positive horizon, in cleared units. -/
theorem fair_phi (n : Nat) : fair (phi n) n 0 = paths n * paths n * n := by
  rw [conditional_phi]
  grind

theorem stable (r : Nat) (z : Int) :
    -2 * paths r ≤ walk r (z + 1) - walk r (z - 1) ∧
    walk r (z + 1) - walk r (z - 1) ≤ 2 * paths r := by
  unfold walk
  induction r generalizing z with
  | zero =>
    simp only [fair, mag, paths, Int.pow_zero]
    omega
  | succ r ih =>
    have h₁ := ih (z - 1)
    have h₂ := ih (z + 1)
    simp only [fair, paths_step] at *
    simp only [Int.sub_add_cancel, Int.add_sub_cancel] at *
    omega

/-- Probability of predicting true, scaled by 4*paths r, with r future bits. -/
def predict (r : Nat) (z : Int) : Int :=
  2 * paths r + walk r (z + 1) - walk r (z - 1)

theorem valid_predict (r : Nat) (z : Int) :
    0 ≤ predict r z ∧ predict r z ≤ 4 * paths r := by
  have h := stable r z
  unfold predict
  omega

/-- The forecast equals the upper tail of the fair walk on all positions
except the current one. A tied balance contributes half a vote. -/
theorem predict_tail (r : Nat) (z : Int) :
    predict r z = fair (fun x => if x < 0 then 0 else if x = 0 then 2 else 4) r z := by
  induction r generalizing z with
  | zero =>
    simp only [predict, walk, fair, paths, Int.pow_zero, mag]
    split <;> omega
  | succ r ih =>
    rw [fair, ← ih, ← ih]
    simp only [predict, paths_step, walk, fair, Int.sub_add_cancel, Int.add_sub_cancel]
    omega

def step (z : Int) (y : Bool) := if y then z + 1 else z - 1

/-- Expected number of mistakes, multiplied by 2*paths ys.length.
The current prediction sees only the balance and remaining horizon.
The factor two rescales the tail to the current denominator. -/
def mistakes : List Bool → Int → Int
  | [], _ => 0
  | y :: ys, z =>
    (if y then 4 * paths ys.length - predict ys.length z else predict ys.length z)
      + 2 * mistakes ys (step z y)

theorem telescope (ys : List Bool) (z : Int) :
    mistakes ys z = paths ys.length * ((ys.length : Int) - mag (ys.foldl step z))
      + walk ys.length z := by
  induction ys generalizing z with
  | nil => simp [mistakes, paths, walk, fair] <;> omega
  | cons y ys ih =>
    cases y <;>
      simp only [mistakes, ih, List.foldl_cons, List.length_cons, Int.natCast_succ,
                 paths_step, predict, step, Bool.false_eq_true, ↓reduceIte, walk, fair] <;>
      grind

theorem cover_identity (ys : List Bool) :
    mistakes ys 0 = phi ys.length (ys.foldl step 0) := telescope ys 0

/-- The squared mean absolute balance is bounded by the second moment.
The average of (z ± 1)^2 is z^2 + 1. -/
theorem walk_sq (r : Nat) (z : Int) :
    (walk r z)^2 ≤ (paths r)^2 * (z^2 + r) := by
  induction r generalizing z with
  | zero =>
    simp only [walk, fair, paths, Int.pow_zero, Int.ofNat_zero, mag]
    have hsq : (z.natAbs : Int) * z.natAbs = z * z := by
      rw [← Int.natCast_mul, Int.natAbs_mul_self]
    grind
  | succ r ih =>
    have h := Int.add_le_add (ih (z - 1)) (ih (z + 1))
    have hsq := Int.sq_nonneg (walk r (z - 1) - walk r (z + 1))
    rw [paths_step, Int.natCast_succ]
    unfold walk at *
    rw [fair]
    grind

theorem correction_bound (n : Nat) (s : Int) (pos : 0 < s) (sq : s * s = n) :
    walk n 0 ≤ paths n * s := by
  have h := walk_sq n 0
  have hp := Int.mul_pos (paths_pos n) pos
  apply Int.le_of_not_gt
  intro contra
  have hh := Int.mul_self_lt_mul_self (Int.le_of_lt hp) contra
  rw [← sq] at h
  grind

theorem balance (ys : List Bool) (z : Int) :
    ys.foldl step z = z + 2 * (ys.count true : Int) - ys.length := by
  induction ys generalizing z with
  | nil => simp
  | cons y ys ih =>
    cases y <;> simp [ih, step] <;> omega

def minority (ys : List Bool) : Int :=
  min (ys.count true : Int) ((ys.length : Int) - ys.count true)

theorem twice_minority (ys : List Bool) :
    (ys.length : Int) - mag (ys.foldl step 0) = 2 * minority ys := by
  rw [balance]
  unfold mag minority
  omega

/-- All horizons, including non-squares. The excess over the better constant,
in expected mistake counts, has square at most n/4. -/
theorem cover_squared (ys : List Bool) :
    (mistakes ys 0 - 2 * paths ys.length * minority ys)^2 ≤
      (paths ys.length)^2 * ys.length := by
  rw [cover_identity, phi, twice_minority]
  have h := walk_sq ys.length 0
  grind

/-- Positive square n = s^2. Divide by 2*n*paths n to get
mean mistakes ≤ min(ybar, 1-ybar) + 1/(2*sqrt n). -/
theorem cover_sqrt (ys : List Bool) (s : Int) (pos : 0 < s) (sq : s * s = ys.length) :
    mistakes ys 0 ≤ paths ys.length * (2 * minority ys + s) := by
  rw [cover_identity, phi, twice_minority, Int.mul_add]
  exact Int.add_le_add_left (correction_bound ys.length s pos sq) _

theorem cover_256 (ys : List Bool) (h : ys.length = 256) :
    mistakes ys 0 ≤ paths 256 * (2 * minority ys + 16) := by
  rw [← h]
  exact cover_sqrt ys 16 (by decide) (by omega)

/-- Normalized statement on the release horizon. -/
theorem rate_256 (ys : List Bool) (h : ys.length = 256) :
    (mistakes ys 0 : Rat) / (2 * 256 * (paths 256 : Rat)) ≤
      (minority ys : Rat) / 256 + 1 / (2 * 16) := by
  have pos : 0 < (2 * 256 * (paths 256 : Rat)) :=
    Rat.mul_pos (by grind) (Rat.intCast_pos.mpr (paths_pos _))
  rw [← Rat.not_lt, Rat.lt_div_iff pos, Rat.not_lt]
  have bound := Rat.intCast_le_intCast.mpr (cover_256 ys h)
  apply Rat.le_trans bound
  simp only [Rat.intCast_mul, Rat.intCast_add, Rat.intCast_ofNat]
  grind

/-- Two equal blocks of m bits. Divide by 4*m*paths m for the rate.
The two fair sums average independently over the two blocks. -/
def phasePhi (m : Nat) (z w : Int) := phi m z + phi m w

theorem fair_phase (m : Nat) :
    fair (fun z => fair (phasePhi m z) m 0) m 0 =
      2 * m * paths m * paths m * paths m := by
  have inner : (fun z => fair (phasePhi m z) m 0) =
      fun z => paths m * phi m z + paths m * paths m * m := by
    funext z
    have he : phasePhi m z = fun w => 1 * phi m w + phi m z := by
      funext w
      unfold phasePhi
      grind
    rw [he, fair_affine, fair_phi]
    grind
  rw [inner, fair_affine, fair_phi]
  grind

theorem phase_identity (a b : List Bool) (m : Nat) (ha : a.length = m) (hb : b.length = m) :
    mistakes a 0 + mistakes b 0 = phasePhi m (a.foldl step 0) (b.foldl step 0) := by
  rw [cover_identity, cover_identity, ha, hb, phasePhi]

/-- The denominator includes both the rate normalization and the number of paths. -/
theorem fair_rate (n : Nat) (hn : 0 < n) :
    (fair (phi n) n 0 : Rat) / (2 * n * (paths n : Rat) * paths n) = 1 / 2 := by
  have pos := Rat.intCast_pos.mpr (paths_pos n)
  have denom : 0 < (2 * n * (paths n : Rat) * paths n) :=
    Rat.mul_pos (Rat.mul_pos (Rat.mul_pos (by grind) (Rat.natCast_pos.mpr hn)) pos) pos
  rw [fair_phi]
  simp only [Rat.intCast_mul, Rat.intCast_natCast]
  have hd := Rat.div_mul_cancel (a := (paths n : Rat) * paths n * n) (Rat.ne_of_gt denom)
  grind

theorem fair_phase_rate (m : Nat) (hm : 0 < m) :
    (fair (fun z => fair (phasePhi m z) m 0) m 0 : Rat) /
      (4 * m * (paths m : Rat) * paths m * paths m) = 1 / 2 := by
  have pos := Rat.intCast_pos.mpr (paths_pos m)
  have denom : 0 < (4 * m * (paths m : Rat) * paths m * paths m) :=
    Rat.mul_pos (Rat.mul_pos (Rat.mul_pos
      (Rat.mul_pos (by grind) (Rat.natCast_pos.mpr hm)) pos) pos) pos
  rw [fair_phase]
  simp only [Rat.intCast_mul, Rat.intCast_natCast, Rat.intCast_ofNat]
  have hd := Rat.div_mul_cancel (a := 2 * m * (paths m : Rat) * paths m * paths m)
    (Rat.ne_of_gt denom)
  grind

/- Relate the integer walk to the repository's rational Cover algorithm. -/

def potential (n : Nat) (ys : List Bool) : Rat :=
  (phi n (ys.foldl step 0) : Rat) / (2 * n * (paths n : Rat))

theorem conditional (n r : Nat) (ys : List Bool) :
    Cover.Gk (potential n) r ys * (paths r : Rat) =
    (fair (phi n) r (ys.foldl step 0) : Rat) / (2 * n * (paths n : Rat)) := by
  induction r generalizing ys with
  | zero => simp [Cover.Gk, fair, paths, potential]
  | succ r ih =>
    have hf := ih (ys ++ [false])
    have ht := ih (ys ++ [true])
    simp only [List.foldl_append, List.foldl_cons, List.foldl_nil, step,
               Bool.false_eq_true, ↓reduceIte] at hf ht
    rw [Cover.Gk, paths_step, fair]
    push_cast
    grind

theorem expected_potential (n : Nat) (hn : 0 < n) :
    Cover.Gk (potential n) n [] = 1 / 2 := by
  have h := conditional n n []
  rw [List.foldl_nil, fair_phi] at h
  push_cast at h
  have pos := Rat.intCast_pos.mpr (paths_pos n)
  have denom := Rat.mul_pos (Rat.mul_pos (show (0 : Rat) < 2 by grind)
    (Rat.natCast_pos.mpr hn)) pos
  have hd := Rat.div_mul_cancel (a := (paths n : Rat) * paths n * n) (Rat.ne_of_gt denom)
  grind

/-- The repository's probability and the tie-adjusted tail probability agree. -/
theorem repository_predict (n r : Nat) (hn : 0 < n) (ys : List Bool) :
    Cover.q (potential n) n r ys * (4 * (paths r : Rat)) =
      (predict r (ys.foldl step 0) : Rat) := by
  have hf := conditional n r (ys ++ [false])
  have ht := conditional n r (ys ++ [true])
  simp only [List.foldl_append, List.foldl_cons, List.foldl_nil, step,
             Bool.false_eq_true, ↓reduceIte, conditional_phi] at hf ht
  push_cast at hf ht
  have pos := Rat.intCast_pos.mpr (paths_pos n)
  have denom := Rat.mul_pos (Rat.mul_pos (show (0 : Rat) < 2 by grind)
    (Rat.natCast_pos.mpr hn)) pos
  have hi := Rat.inv_mul_cancel _ (Rat.ne_of_gt denom)
  unfold Cover.q predict
  push_cast
  grind

theorem repository_rate (ys : List Bool) (h : ys.length = 256) :
    Cover.tot (potential 256) 256 [] ys / 256 ≤
      (minority ys : Rat) / 256 + 1 / (2 * 16) := by
  have eq : Cover.tot (potential 256) 256 [] ys / 256 = potential 256 ys := by
    rw [Cover.tot_eq, h, expected_potential 256 (by decide), List.nil_append]
    push_cast
    grind
  rw [eq]
  have hphi := cover_identity ys
  rw [h] at hphi
  unfold potential
  rw [← hphi]
  exact rate_256 ys h

#check fair_rate 256 (by decide)
#check fair_rate 128 (by decide)
#check fair_phase_rate 128 (by decide)
#check expected_potential 256 (by decide)
#check repository_predict
#check repository_rate
#check rate_256
#check cover_squared
#check cover_sqrt
#check cover_identity
#check phase_identity

#print axioms paths_pos
#print axioms paths_step
#print axioms fair_affine
#print axioms conditional_phi
#print axioms fair_phi
#print axioms stable
#print axioms valid_predict
#print axioms predict_tail
#print axioms telescope
#print axioms cover_identity
#print axioms walk_sq
#print axioms correction_bound
#print axioms balance
#print axioms twice_minority
#print axioms cover_squared
#print axioms cover_sqrt
#print axioms cover_256
#print axioms rate_256
#print axioms fair_phase
#print axioms phase_identity
#print axioms fair_rate
#print axioms fair_phase_rate
#print axioms conditional
#print axioms expected_potential
#print axioms repository_predict
#print axioms repository_rate

end SignalCover
