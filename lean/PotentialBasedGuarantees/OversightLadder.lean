import PotentialBasedGuarantees.CoverLemma

/-!
PotentialBasedGuarantees.OversightLadder

Pure core Lean 4 (v4.36.0, zero Mathlib) formalization of the scalable-oversight
assumption ladder (Rungs L0, L1, L2, L4, L7) and Cover (1965) as typed assumption
structures, with main theorems, specialization lemmas (Rung k => Rung (k-1)), and
named concrete satisfiability witnesses.
-/

namespace PotentialBasedGuarantees
namespace OversightLadder

/-! ## Shared exact arithmetic helpers -/

private theorem nat_pow_le_pow_left {x y : Nat} (h : x ≤ y) : ∀ q : Nat, x ^ q ≤ y ^ q
  | 0 => Nat.le_refl 1
  | q + 1 => by
    rw [Nat.pow_succ, Nat.pow_succ]
    exact Nat.mul_le_mul (nat_pow_le_pow_left h q) h

private theorem bernoulli_succ_pow (a k : Nat) (hk : 1 ≤ k) :
    a ^ k + k * a ^ (k - 1) ≤ (a + 1) ^ k := by
  induction k with
  | zero => omega
  | succ n ih =>
    cases n with
    | zero => simp
    | succ m =>
      have ihm : a ^ (m + 1) + (m + 1) * a ^ m ≤ (a + 1) ^ (m + 1) := ih (by omega)
      have hmul : (a ^ (m + 1) + (m + 1) * a ^ m) * (a + 1) ≤ (a + 1) ^ (m + 1) * (a + 1) :=
        Nat.mul_le_mul_right (a + 1) ihm
      rw [← Nat.pow_succ] at hmul
      have hexp :
          a ^ (m + 2) + (m + 2) * a ^ (m + 1) + (m + 1) * a ^ m
            = (a ^ (m + 1) + (m + 1) * a ^ m) * (a + 1) := by
        calc
          a ^ (m + 2) + (m + 2) * a ^ (m + 1) + (m + 1) * a ^ m
              = a ^ (m + 1) * a + (a ^ (m + 1) + (m + 1) * a ^ (m + 1)) + (m + 1) * a ^ m := by
                rw [Nat.pow_succ a (m + 1), show m + 2 = 1 + (m + 1) by omega, Nat.add_mul, Nat.one_mul]
          _ = a ^ (m + 1) * a + a ^ (m + 1) + (m + 1) * a ^ m * a + (m + 1) * a ^ m := by
                rw [Nat.pow_succ a m, ← Nat.mul_assoc]
                omega
          _ = (a ^ (m + 1) + (m + 1) * a ^ m) * a + (a ^ (m + 1) + (m + 1) * a ^ m) * 1 := by
                have hadd : (a ^ (m + 1) + (m + 1) * a ^ m) * a =
                    a ^ (m + 1) * a + (m + 1) * a ^ m * a :=
                  Nat.add_mul (a ^ (m + 1)) ((m + 1) * a ^ m) a
                rw [hadd, Nat.mul_one]
                omega
          _ = (a ^ (m + 1) + (m + 1) * a ^ m) * (a + 1) := by
                rw [← Nat.mul_add]
      have hsub : m + 1 + 1 - 1 = m + 1 := by omega
      have hsucc : (a + 1) ^ (m + 1 + 1) = (a + 1) ^ (m + 1).succ := rfl
      rw [hsub, hsucc]
      have hle : a ^ (m + 2) + (m + 2) * a ^ (m + 1) ≤ (a + 1) ^ (m + 1).succ := by omega
      simpa using hle

private theorem one_sub_inv_pow_le_half (m : Nat) (hm : 1 ≤ m) :
    (m - 1) ^ m * 2 ≤ m ^ m := by
  cases m with
  | zero => omega
  | succ a =>
    have hb := bernoulli_succ_pow a (a + 1) (by omega)
    have hsub : a + 1 - 1 = a := by omega
    rw [hsub] at hb ⊢
    have hpow : a ^ (a + 1) = a * a ^ a := by
      rw [Nat.pow_succ, Nat.mul_comm]
    have hstep : a ^ (a + 1) * 2 ≤ a ^ (a + 1) + (a + 1) * a ^ a := by
      have hle : a * a ^ a ≤ (a + 1) * a ^ a := Nat.mul_le_mul_right (a ^ a) (by omega)
      omega
    exact Nat.le_trans hstep hb

private theorem one_sub_inv_pow_le_inv_pow2 (m t : Nat) (hm : 1 ≤ m) :
    (m - 1) ^ (t * m) * 2 ^ t ≤ m ^ (t * m) := by
  induction t with
  | zero => simp
  | succ k ih =>
    have hhalf := one_sub_inv_pow_le_half m hm
    have hmul :
        ((m - 1) ^ (k * m) * 2 ^ k) * ((m - 1) ^ m * 2) ≤ m ^ (k * m) * m ^ m :=
      Nat.mul_le_mul ih hhalf
    have hkm : (k + 1) * m = k * m + m := by
      rw [Nat.add_mul, Nat.one_mul]
    rw [hkm, Nat.pow_add, Nat.pow_add, Nat.pow_succ]
    calc
      (m - 1) ^ (k * m) * (m - 1) ^ m * (2 ^ k * 2)
          = ((m - 1) ^ (k * m) * 2 ^ k) * ((m - 1) ^ m * 2) := by ac_rfl
      _ ≤ m ^ (k * m) * m ^ m := hmul
      _ = m ^ (k * m + m) := (Nat.pow_add m (k * m) m).symm

private theorem rat_div_pow (a b : Rat) (q : Nat) : (a / b) ^ q = a ^ q / b ^ q := by
  induction q with
  | zero => grind
  | succ k ih =>
    rw [Rat.pow_succ, Rat.pow_succ, Rat.pow_succ, ih]
    grind

private theorem rat_nat_pow (n q : Nat) : ((n ^ q : Nat) : Rat) = (n : Rat) ^ q := by
  induction q with
  | zero => simp
  | succ k ih =>
    rw [Nat.pow_succ, Rat.pow_succ]
    push_cast
    rfl

private theorem rat_div_le_div_of_mul_le {a b c d : Rat}
    (hb : 0 < b) (hd : 0 < d) (h : a * d ≤ c * b) : a / b ≤ c / d := by
  have h1 : a / b * (b * d) = a * d := by grind
  have h2 : c / d * (b * d) = c * b := by grind
  have hbd : 0 < b * d := Rat.mul_pos hb hd
  by_cases hle : a / b ≤ c / d
  · exact hle
  · exfalso
    have hlt : c / d < a / b := by grind
    have hmul : c / d * (b * d) < a / b * (b * d) := by
      have hdiff : 0 < a / b - c / d := by grind
      have hpos : 0 < (a / b - c / d) * (b * d) := Rat.mul_pos hdiff hbd
      grind
    rw [h1, h2] at hmul
    grind

/-! ## Rung 0: Ideal (Perfect) Judge -/

/-- Assumption structure for Rung L0: noiseless perfect judge on N units with B defects. -/
structure Rung0_Ideal where
  N : Nat
  B : Nat
  hN : 0 < N
  hBN : B ≤ N

/-- Defect fraction eps = B / N. -/
def Rung0_Ideal.eps (r : Rung0_Ideal) : Rat :=
  (r.B : Rat) / (r.N : Rat)

/-- Exact miss probability (1 - eps)^q after q independent uniform queries. -/
def Rung0_Ideal.missProb (r : Rung0_Ideal) (q : Nat) : Rat :=
  (1 - r.eps) ^ q

theorem rung0_one_sub_eps_eq (r : Rung0_Ideal) :
    1 - r.eps = ((r.N - r.B : Nat) : Rat) / (r.N : Rat) := by
  unfold Rung0_Ideal.eps
  have hNpos : (r.N : Rat) ≠ 0 := by
    have h : (0 : Rat) < (r.N : Rat) := by exact_mod_cast r.hN
    grind
  have hsub : ((r.N - r.B : Nat) : Rat) = (r.N : Rat) - (r.B : Rat) := by
    have h := r.hBN
    have heq : (r.N - r.B) + r.B = r.N := Nat.sub_add_cancel h
    have hcast : (((r.N - r.B) + r.B : Nat) : Rat) = (r.N : Rat) := by exact_mod_cast heq
    push_cast at hcast
    grind
  rw [hsub]
  grind

/-- Rung 0 main theorem (exact Nat form): with N <= m * B, q = t * m queries give miss <= 2^(-t). -/
theorem rung0_miss_bound (r : Rung0_Ideal) (m t : Nat) (hm : 1 ≤ m) (hcov : r.N ≤ m * r.B) :
    (r.N - r.B) ^ (t * m) * 2 ^ t ≤ r.N ^ (t * m) := by
  have h1 : (r.N - r.B) * m ≤ (m - 1) * r.N := by
    rw [Nat.sub_mul]
    have hcomm : r.B * m = m * r.B := Nat.mul_comm _ _
    have hm1 : (m - 1) * r.N = r.N * m - r.N := by
      rw [Nat.sub_mul, Nat.one_mul, Nat.mul_comm]
    rw [hcomm, hm1]
    exact Nat.sub_le_sub_left hcov (r.N * m)
  have hpow : ((r.N - r.B) * m) ^ (t * m) ≤ ((m - 1) * r.N) ^ (t * m) :=
    nat_pow_le_pow_left h1 (t * m)
  rw [Nat.mul_pow, Nat.mul_pow] at hpow
  have h2 := one_sub_inv_pow_le_inv_pow2 m t hm
  have hcombined :
      ((r.N - r.B) ^ (t * m) * 2 ^ t) * m ^ (t * m) ≤ r.N ^ (t * m) * m ^ (t * m) := by
    calc
      ((r.N - r.B) ^ (t * m) * 2 ^ t) * m ^ (t * m)
          = ((r.N - r.B) ^ (t * m) * m ^ (t * m)) * 2 ^ t := by ac_rfl
      _ ≤ ((m - 1) ^ (t * m) * r.N ^ (t * m)) * 2 ^ t := Nat.mul_le_mul_right (2 ^ t) hpow
      _ = ((m - 1) ^ (t * m) * 2 ^ t) * r.N ^ (t * m) := by ac_rfl
      _ ≤ m ^ (t * m) * r.N ^ (t * m) := Nat.mul_le_mul_right _ h2
      _ = r.N ^ (t * m) * m ^ (t * m) := Nat.mul_comm _ _
  have hmpos : 0 < m ^ (t * m) := Nat.pow_pos (Nat.lt_of_lt_of_le Nat.zero_lt_one hm)
  exact Nat.le_of_mul_le_mul_right hcombined hmpos

/-- Rung 0 main theorem (exact Rat form): (1 - eps)^(t * m) <= 1 / 2^t. -/
theorem rung0_miss_bound_rat (r : Rung0_Ideal) (m t : Nat) (hm : 1 ≤ m) (hcov : r.N ≤ m * r.B) :
    r.missProb (t * m) ≤ 1 / (2 ^ t : Rat) := by
  unfold Rung0_Ideal.missProb
  rw [rung0_one_sub_eps_eq, rat_div_pow]
  have hnat := rung0_miss_bound r m t hm hcov
  have hrat : (((r.N - r.B) ^ (t * m) * 2 ^ t : Nat) : Rat) ≤ ((r.N ^ (t * m) : Nat) : Rat) := by
    exact_mod_cast hnat
  push_cast [rat_nat_pow] at hrat
  have hNpos : (0 : Rat) < (r.N : Rat) ^ (t * m) := by
    have : 0 < r.N ^ (t * m) := Nat.pow_pos r.hN
    rw [← rat_nat_pow]
    exact_mod_cast this
  have h2pos : (0 : Rat) < (2 : Rat) ^ t := by
    have : 0 < 2 ^ t := Nat.pow_pos (by omega)
    have h2eq : ((2 ^ t : Nat) : Rat) = (2 : Rat) ^ t := rat_nat_pow 2 t
    rw [← h2eq]
    exact_mod_cast this
  apply rat_div_le_div_of_mul_le hNpos h2pos
  have hmul : ((r.N - r.B : Nat) : Rat) ^ (t * m) * (2 : Rat) ^ t ≤ 1 * (r.N : Rat) ^ (t * m) := by
    simpa [rat_nat_pow] using hrat
  exact hmul

/-- Concrete satisfiability witness for Rung 0 (N=10000, B=1000, m=10, t=7). -/
def witness_rung0_data : Rung0_Ideal :=
  { N := 10000, B := 1000, hN := by omega, hBN := by omega }

theorem witness_rung0 :
    witness_rung0_data.missProb (7 * 10) ≤ 1 / (2 ^ 7 : Rat) :=
  rung0_miss_bound_rat witness_rung0_data 10 7 (by omega) (by decide)

/-! ## Rung 1: One-Sided Noisy Judge (sensitivity s/D, false-positive rate alpha = 0) -/

/-- Assumption structure for Rung L1: one-sided noisy judge with sensitivity s / D and alpha = 0. -/
structure Rung1_OneSided where
  N : Nat
  B : Nat
  D : Nat
  s : Nat
  hN : 0 < N
  hBN : B ≤ N
  hD : 0 < D
  hsD : s ≤ D

def Rung1_OneSided.eps (r : Rung1_OneSided) : Rat :=
  (r.B : Rat) / (r.N : Rat)

def Rung1_OneSided.sens (r : Rung1_OneSided) : Rat :=
  (r.s : Rat) / (r.D : Rat)

def Rung1_OneSided.missProb (r : Rung1_OneSided) (q : Nat) : Rat :=
  (1 - r.sens * r.eps) ^ q

theorem rung1_one_sub_seps_eq (r : Rung1_OneSided) :
    1 - r.sens * r.eps = ((r.D * r.N - r.s * r.B : Nat) : Rat) / ((r.D * r.N : Nat) : Rat) := by
  unfold Rung1_OneSided.sens Rung1_OneSided.eps
  have hDpos : (r.D : Rat) ≠ 0 := by
    have h : (0 : Rat) < (r.D : Rat) := by exact_mod_cast r.hD
    grind
  have hNpos : (r.N : Rat) ≠ 0 := by
    have h : (0 : Rat) < (r.N : Rat) := by exact_mod_cast r.hN
    grind
  have hsBN : r.s * r.B ≤ r.D * r.N := Nat.mul_le_mul r.hsD r.hBN
  have hsub : ((r.D * r.N - r.s * r.B : Nat) : Rat) = (r.D : Rat) * (r.N : Rat) - (r.s : Rat) * (r.B : Rat) := by
    have heq : (r.D * r.N - r.s * r.B) + r.s * r.B = r.D * r.N := Nat.sub_add_cancel hsBN
    have hcast : (((r.D * r.N - r.s * r.B) + r.s * r.B : Nat) : Rat) = ((r.D * r.N : Nat) : Rat) := by
      exact_mod_cast heq
    push_cast at hcast
    grind
  rw [hsub]
  push_cast
  grind

/-- Rung 1 main theorem (exact Nat form): with D*N <= m*(s*B), q = t*m queries give miss <= 2^(-t). -/
theorem rung1_miss_bound (r : Rung1_OneSided) (m t : Nat) (hm : 1 ≤ m)
    (hcov : r.D * r.N ≤ m * (r.s * r.B)) :
    (r.D * r.N - r.s * r.B) ^ (t * m) * 2 ^ t ≤ (r.D * r.N) ^ (t * m) := by
  have hsBN : r.s * r.B ≤ r.D * r.N := Nat.mul_le_mul r.hsD r.hBN
  have h1 : (r.D * r.N - r.s * r.B) * m ≤ (m - 1) * (r.D * r.N) := by
    rw [Nat.sub_mul]
    have hcomm : r.s * r.B * m = m * (r.s * r.B) := Nat.mul_comm _ _
    have hm1 : (m - 1) * (r.D * r.N) = r.D * r.N * m - r.D * r.N := by
      rw [Nat.sub_mul, Nat.one_mul, Nat.mul_comm]
    rw [hcomm, hm1]
    exact Nat.sub_le_sub_left hcov (r.D * r.N * m)
  have hpow : ((r.D * r.N - r.s * r.B) * m) ^ (t * m) ≤ ((m - 1) * (r.D * r.N)) ^ (t * m) :=
    nat_pow_le_pow_left h1 (t * m)
  rw [Nat.mul_pow, Nat.mul_pow] at hpow
  have h2 := one_sub_inv_pow_le_inv_pow2 m t hm
  have hcombined :
      ((r.D * r.N - r.s * r.B) ^ (t * m) * 2 ^ t) * m ^ (t * m)
        ≤ (r.D * r.N) ^ (t * m) * m ^ (t * m) := by
    calc
      ((r.D * r.N - r.s * r.B) ^ (t * m) * 2 ^ t) * m ^ (t * m)
          = ((r.D * r.N - r.s * r.B) ^ (t * m) * m ^ (t * m)) * 2 ^ t := by ac_rfl
      _ ≤ ((m - 1) ^ (t * m) * (r.D * r.N) ^ (t * m)) * 2 ^ t :=
            Nat.mul_le_mul_right (2 ^ t) hpow
      _ = ((m - 1) ^ (t * m) * 2 ^ t) * (r.D * r.N) ^ (t * m) := by ac_rfl
      _ ≤ m ^ (t * m) * (r.D * r.N) ^ (t * m) := Nat.mul_le_mul_right _ h2
      _ = (r.D * r.N) ^ (t * m) * m ^ (t * m) := Nat.mul_comm _ _
  have hmpos : 0 < m ^ (t * m) := Nat.pow_pos (Nat.lt_of_lt_of_le Nat.zero_lt_one hm)
  exact Nat.le_of_mul_le_mul_right hcombined hmpos

/-- Rung 1 main theorem (exact Rat form): (1 - s * eps)^(t * m) <= 1 / 2^t. -/
theorem rung1_miss_bound_rat (r : Rung1_OneSided) (m t : Nat) (hm : 1 ≤ m)
    (hcov : r.D * r.N ≤ m * (r.s * r.B)) :
    r.missProb (t * m) ≤ 1 / (2 ^ t : Rat) := by
  unfold Rung1_OneSided.missProb
  rw [rung1_one_sub_seps_eq, rat_div_pow]
  have hnat := rung1_miss_bound r m t hm hcov
  have hrat :
      (((r.D * r.N - r.s * r.B) ^ (t * m) * 2 ^ t : Nat) : Rat)
        ≤ (((r.D * r.N) ^ (t * m) : Nat) : Rat) := by
    exact_mod_cast hnat
  have hDNpos : (0 : Rat) < ((r.D * r.N : Nat) : Rat) ^ (t * m) := by
    have : 0 < (r.D * r.N) ^ (t * m) := Nat.pow_pos (Nat.mul_pos r.hD r.hN)
    rw [← rat_nat_pow]
    exact_mod_cast this
  have h2pos : (0 : Rat) < (2 : Rat) ^ t := by
    have : 0 < 2 ^ t := Nat.pow_pos (by omega)
    have h2eq : ((2 ^ t : Nat) : Rat) = (2 : Rat) ^ t := rat_nat_pow 2 t
    rw [← h2eq]
    exact_mod_cast this
  apply rat_div_le_div_of_mul_le hDNpos h2pos
  have hmul :
      ((r.D * r.N - r.s * r.B : Nat) : Rat) ^ (t * m) * (2 : Rat) ^ t
        ≤ 1 * ((r.D * r.N : Nat) : Rat) ^ (t * m) := by
    have hL :
        (((r.D * r.N - r.s * r.B) ^ (t * m) * 2 ^ t : Nat) : Rat)
          = ((r.D * r.N - r.s * r.B : Nat) : Rat) ^ (t * m) * (2 : Rat) ^ t := by
      push_cast [rat_nat_pow]; rfl
    have hR : (((r.D * r.N) ^ (t * m) : Nat) : Rat) = ((r.D * r.N : Nat) : Rat) ^ (t * m) :=
      rat_nat_pow (r.D * r.N) (t * m)
    rw [hL, hR] at hrat
    simpa using hrat
  exact hmul

/-- Concrete satisfiability witness for Rung 1 (N=10000, B=1000, s/D=8/10, m=13, t=7). -/
def witness_rung1_data : Rung1_OneSided :=
  { N := 10000, B := 1000, D := 10, s := 8,
    hN := by omega, hBN := by omega, hD := by omega, hsD := by omega }

theorem witness_rung1 :
    witness_rung1_data.missProb (7 * 13) ≤ 1 / (2 ^ 7 : Rat) :=
  rung1_miss_bound_rat witness_rung1_data 13 7 (by omega) (by decide)

/-! ## Rung 2: Two-Sided Noisy Judge (sensitivity s/D, false-positive rate alpha/D, alpha < s) -/

/-- Exact unnormalized binomial expectation sum_{k=0}^q C(q,k) a^k (D-a)^(q-k) f(k). -/
def binomSumInt (a D : Int) : Nat → (Int → Int) → Int
  | 0, f => f 0
  | q + 1, f => a * binomSumInt a D q (fun k => f (k + 1)) + (D - a) * binomSumInt a D q f

private theorem binomSumInt_const (a D : Int) (q : Nat) (c : Int) :
    binomSumInt a D q (fun _ => c) = c * D ^ q := by
  induction q with
  | zero => simp [binomSumInt]
  | succ k ih =>
    simp only [binomSumInt, ih]
    have hpow : D ^ (k + 1) = D ^ k * D := Int.pow_succ D k
    rw [hpow, ← Int.add_mul]
    have hsum : a + (D - a) = D := by omega
    rw [hsum]
    ac_rfl

private theorem binomSumInt_add (a D : Int) (q : Nat) (f g : Int → Int) :
    binomSumInt a D q (fun k => f k + g k) =
      binomSumInt a D q f + binomSumInt a D q g := by
  induction q generalizing f g with
  | zero => simp [binomSumInt]
  | succ n ih =>
    simp only [binomSumInt]
    rw [ih (fun k => f (k + 1)) (fun k => g (k + 1)), ih f g]
    rw [Int.mul_add, Int.mul_add]
    omega

private theorem binomSumInt_mul_const (a D : Int) (q : Nat) (c : Int) (f : Int → Int) :
    binomSumInt a D q (fun k => c * f k) = c * binomSumInt a D q f := by
  induction q generalizing f with
  | zero => simp [binomSumInt]
  | succ n ih =>
    simp only [binomSumInt]
    rw [ih (fun k => f (k + 1)), ih f]
    rw [Int.mul_add]
    have h1 : a * (c * binomSumInt a D n (fun k => f (k + 1))) =
        c * (a * binomSumInt a D n (fun k => f (k + 1))) := by ac_rfl
    have h2 : (D - a) * (c * binomSumInt a D n f) =
        c * ((D - a) * binomSumInt a D n f) := by ac_rfl
    rw [h1, h2]

private theorem binomSumInt_congr (a D : Int) (q : Nat) {f g : Int → Int} (h : ∀ k, f k = g k) :
    binomSumInt a D q f = binomSumInt a D q g := by
  induction q generalizing f g with
  | zero => simp [binomSumInt, h 0]
  | succ n ih =>
    simp only [binomSumInt]
    rw [ih (fun k => h (k + 1)), ih h]

private theorem binomSumInt_mono (a D : Int) (q : Nat) (ha : 0 ≤ a) (haD : a ≤ D)
    {f g : Int → Int} (h : ∀ k, f k ≤ g k) :
    binomSumInt a D q f ≤ binomSumInt a D q g := by
  induction q generalizing f g with
  | zero => exact h 0
  | succ n ih =>
    simp only [binomSumInt]
    have h1 := ih (fun k => h (k + 1))
    have h2 := ih h
    have hba : 0 ≤ D - a := by omega
    exact Int.add_le_add
      (Int.mul_le_mul_of_nonneg_left h1 ha)
      (Int.mul_le_mul_of_nonneg_left h2 hba)

private theorem int_sq_comb (a D u : Int) :
    a * ((u + (D - a)) * (u + (D - a))) + (D - a) * ((u - a) * (u - a)) =
      D * (u * u) + a * (D - a) * D := by
  grind

private theorem binomSumInt_var (a D : Int) (q : Nat) :
    binomSumInt a D q (fun k => (D * k - (q : Int) * a) * (D * k - (q : Int) * a)) =
      (q : Int) * a * (D - a) * D ^ q := by
  induction q with
  | zero => simp [binomSumInt]
  | succ n ih =>
    simp only [binomSumInt]
    rw [← binomSumInt_mul_const a D n a, ← binomSumInt_mul_const a D n (D - a), ← binomSumInt_add]
    have hstep :
        binomSumInt a D n
          (fun k =>
            a * ((D * (k + 1) - ((n + 1 : Nat) : Int) * a) * (D * (k + 1) - ((n + 1 : Nat) : Int) * a)) +
            (D - a) * ((D * k - ((n + 1 : Nat) : Int) * a) * (D * k - ((n + 1 : Nat) : Int) * a))) =
        binomSumInt a D n
          (fun k => D * ((D * k - (n : Int) * a) * (D * k - (n : Int) * a)) + a * (D - a) * D) := by
      apply binomSumInt_congr
      intro k
      have hcast : ((n + 1 : Nat) : Int) = (n : Int) + 1 := by omega
      rw [hcast]
      have h1 : D * (k + 1) - ((n : Int) + 1) * a = (D * k - (n : Int) * a) + (D - a) := by grind
      have h2 : D * k - ((n : Int) + 1) * a = (D * k - (n : Int) * a) - a := by grind
      rw [h1, h2]
      exact int_sq_comb a D (D * k - (n : Int) * a)
    rw [hstep, binomSumInt_add, binomSumInt_mul_const, binomSumInt_const, ih]
    have hcast : ((n + 1 : Nat) : Int) = (n : Int) + 1 := by omega
    have hpow : D ^ (n + 1) = D ^ n * D := Int.pow_succ D n
    rw [hcast, hpow]
    grind

private theorem int_mul_self_nonneg (x : Int) : 0 ≤ x * x := by
  by_cases h : 0 ≤ x
  · exact Int.mul_nonneg h h
  · have h2 : 0 ≤ -x := by omega
    rw [← Int.neg_mul_neg]
    exact Int.mul_nonneg h2 h2

private theorem int_sq_ge_of_abs_ge {gap x : Int} (hgap : 0 ≤ gap)
    (h : gap ≤ x ∨ gap ≤ -x) : gap * gap ≤ x * x := by
  cases h with
  | inl hx =>
    have hx0 : 0 ≤ x := Int.le_trans hgap hx
    exact Int.le_trans (Int.mul_le_mul_of_nonneg_left hx hgap) (Int.mul_le_mul_of_nonneg_right hx hx0)
  | inr hx =>
    have hnx0 : 0 ≤ -x := Int.le_trans hgap hx
    have hle := Int.le_trans (Int.mul_le_mul_of_nonneg_left hx hgap) (Int.mul_le_mul_of_nonneg_right hx hnx0)
    rw [Int.neg_mul_neg] at hle
    exact hle

private theorem int_four_mul_le_sq (a D : Int) : 4 * a * (D - a) ≤ D * D := by
  have hnn : 0 ≤ (D - 2 * a) * (D - 2 * a) := int_mul_self_nonneg (D - 2 * a)
  grind

private theorem binomSumInt_chebyshev_doubled
    (a D gap : Int) (q : Nat)
    (ha : 0 ≤ a) (haD : a ≤ D) (hgap : 0 ≤ gap)
    (P : Int → Prop) [DecidablePred P]
    (hP : ∀ k, P k → gap ≤ 2 * D * k - 2 * (q : Int) * a ∨ gap ≤ 2 * (q : Int) * a - 2 * D * k) :
    gap * gap * binomSumInt a D q (fun k => if P k then 1 else 0) ≤
      4 * ((q : Int) * a * (D - a) * D ^ q) := by
  rw [← binomSumInt_mul_const, ← binomSumInt_var, ← binomSumInt_mul_const]
  apply binomSumInt_mono a D q ha haD
  intro k
  have h4sq : 4 * ((D * k - (q : Int) * a) * (D * k - (q : Int) * a)) =
      (2 * D * k - 2 * (q : Int) * a) * (2 * D * k - 2 * (q : Int) * a) := by grind
  rw [h4sq]
  by_cases hk : P k
  · simp only [hk, ↓reduceIte, Int.mul_one]
    have hcond := hP k hk
    have hcond' : gap ≤ 2 * D * k - 2 * (q : Int) * a ∨ gap ≤ -(2 * D * k - 2 * (q : Int) * a) := by
      cases hcond with
      | inl h1 => exact Or.inl h1
      | inr h2 => exact Or.inr (by omega)
    exact int_sq_ge_of_abs_ge hgap hcond'
  · simp only [hk, ↓reduceIte, Int.mul_zero]
    exact int_mul_self_nonneg (2 * D * k - 2 * (q : Int) * a)

/-- Assumption structure for Rung L2: two-sided noisy judge with sensitivity s/D and
    false-positive rate alpha/D satisfying alpha < s on N units with B > 0 defects. -/
structure Rung2_TwoSided where
  N : Nat
  B : Nat
  D : Nat
  s : Nat
  alpha : Nat
  hN : 0 < N
  hBpos : 0 < B
  hBN : B ≤ N
  hD : 0 < D
  hsD : s ≤ D
  halpha_lt_s : alpha < s

/-- Common integer denominator M = D * N for effective flag rates. -/
def Rung2_TwoSided.denom (r : Rung2_TwoSided) : Int :=
  ((r.D * r.N : Nat) : Int)

/-- Valid-fleet flag rate numerator a0 = alpha * N (rate a0 / denom = alpha / D). -/
def Rung2_TwoSided.a0 (r : Rung2_TwoSided) : Int :=
  ((r.alpha * r.N : Nat) : Int)

/-- Defective-fleet flag rate numerator a1 = alpha * N + B * (s - alpha). -/
def Rung2_TwoSided.a1 (r : Rung2_TwoSided) : Int :=
  ((r.alpha * r.N + r.B * (r.s - r.alpha) : Nat) : Int)

/-- Midpoint threshold separation: 0 <= a0 < a1 <= denom holds strictly whenever alpha < s and B > 0. -/
theorem rung2_midpoint_separation (r : Rung2_TwoSided) :
    0 ≤ r.a0 ∧ r.a0 < r.a1 ∧ r.a1 ≤ r.denom := by
  unfold Rung2_TwoSided.a0 Rung2_TwoSided.a1 Rung2_TwoSided.denom
  have hlt := r.halpha_lt_s
  refine ⟨by omega, ?_, ?_⟩
  · have hpos : 0 < r.B * (r.s - r.alpha) := Nat.mul_pos r.hBpos (by omega)
    omega
  · have h1 : r.B * (r.s - r.alpha) ≤ r.N * (r.s - r.alpha) :=
      Nat.mul_le_mul_right (r.s - r.alpha) r.hBN
    have h2 : r.alpha * r.N + r.N * (r.s - r.alpha) = r.s * r.N := by
      have hcomm : r.N * (r.s - r.alpha) = (r.s - r.alpha) * r.N := Nat.mul_comm _ _
      rw [hcomm, ← Nat.add_mul]
      have hsum : r.alpha + (r.s - r.alpha) = r.s := by omega
      rw [hsum]
    have h3 : r.s * r.N ≤ r.D * r.N := Nat.mul_le_mul_right r.N r.hsD
    have hnat : r.alpha * r.N + r.B * (r.s - r.alpha) ≤ r.D * r.N := by omega
    exact_mod_cast hnat

/-- Rung 2 main theorem (uniform Chebyshev error bound on both false-reject and false-accept):
    Both error probabilities are at most denom^2 / (q * (a1 - a0)^2), independent of N when B/N >= eps. -/
theorem rung2_chebyshev_uniform_bound (r : Rung2_TwoSided) (q : Nat) (hq : 0 < q) :
    (q : Int) * (r.a1 - r.a0) * (r.a1 - r.a0) *
      binomSumInt r.a0 r.denom q (fun k => if 2 * r.denom * k > (q : Int) * (r.a0 + r.a1) then 1 else 0) ≤
      r.denom * r.denom * r.denom ^ q ∧
    (q : Int) * (r.a1 - r.a0) * (r.a1 - r.a0) *
      binomSumInt r.a1 r.denom q (fun k => if 2 * r.denom * k ≤ (q : Int) * (r.a0 + r.a1) then 1 else 0) ≤
      r.denom * r.denom * r.denom ^ q := by
  have ⟨ha0, hgap, ha1D⟩ := rung2_midpoint_separation r
  have hqpos : (0 : Int) < (q : Int) := by omega
  have hgap_nn : 0 ≤ (q : Int) * (r.a1 - r.a0) := Int.mul_nonneg (by omega) (by omega)
  have hDnn : 0 ≤ r.denom ^ q := Int.pow_nonneg (by omega)
  constructor
  · have hcheb := binomSumInt_chebyshev_doubled r.a0 r.denom ((q : Int) * (r.a1 - r.a0)) q
      ha0 (by omega) hgap_nn
      (fun k => 2 * r.denom * k > (q : Int) * (r.a0 + r.a1))
      (by intro k hk; left; grind)
    have hfr :
        (q : Int) * (r.a1 - r.a0) * (r.a1 - r.a0) *
          binomSumInt r.a0 r.denom q (fun k => if 2 * r.denom * k > (q : Int) * (r.a0 + r.a1) then 1 else 0) ≤
        4 * r.a0 * (r.denom - r.a0) * r.denom ^ q := by
      have hqmul :
          (q : Int) * ((q : Int) * (r.a1 - r.a0) * (r.a1 - r.a0) *
            binomSumInt r.a0 r.denom q (fun k => if 2 * r.denom * k > (q : Int) * (r.a0 + r.a1) then 1 else 0)) ≤
          (q : Int) * (4 * r.a0 * (r.denom - r.a0) * r.denom ^ q) := by
        have hL :
            (q : Int) * ((q : Int) * (r.a1 - r.a0) * (r.a1 - r.a0) *
              binomSumInt r.a0 r.denom q (fun k => if 2 * r.denom * k > (q : Int) * (r.a0 + r.a1) then 1 else 0)) =
            ((q : Int) * (r.a1 - r.a0)) * ((q : Int) * (r.a1 - r.a0)) *
              binomSumInt r.a0 r.denom q (fun k => if 2 * r.denom * k > (q : Int) * (r.a0 + r.a1) then 1 else 0) := by ac_rfl
        have hR : (q : Int) * (4 * r.a0 * (r.denom - r.a0) * r.denom ^ q) =
            4 * ((q : Int) * r.a0 * (r.denom - r.a0) * r.denom ^ q) := by ac_rfl
        rw [hL, hR]
        exact hcheb
      exact Int.le_of_mul_le_mul_left hqmul hqpos
    exact Int.le_trans hfr (Int.mul_le_mul_of_nonneg_right (int_four_mul_le_sq r.a0 r.denom) hDnn)
  · have hcheb := binomSumInt_chebyshev_doubled r.a1 r.denom ((q : Int) * (r.a1 - r.a0)) q
      (by omega) ha1D hgap_nn
      (fun k => 2 * r.denom * k ≤ (q : Int) * (r.a0 + r.a1))
      (by intro k hk; right; grind)
    have hfa :
        (q : Int) * (r.a1 - r.a0) * (r.a1 - r.a0) *
          binomSumInt r.a1 r.denom q (fun k => if 2 * r.denom * k ≤ (q : Int) * (r.a0 + r.a1) then 1 else 0) ≤
        4 * r.a1 * (r.denom - r.a1) * r.denom ^ q := by
      have hqmul :
          (q : Int) * ((q : Int) * (r.a1 - r.a0) * (r.a1 - r.a0) *
            binomSumInt r.a1 r.denom q (fun k => if 2 * r.denom * k ≤ (q : Int) * (r.a0 + r.a1) then 1 else 0)) ≤
          (q : Int) * (4 * r.a1 * (r.denom - r.a1) * r.denom ^ q) := by
        have hL :
            (q : Int) * ((q : Int) * (r.a1 - r.a0) * (r.a1 - r.a0) *
              binomSumInt r.a1 r.denom q (fun k => if 2 * r.denom * k ≤ (q : Int) * (r.a0 + r.a1) then 1 else 0)) =
            ((q : Int) * (r.a1 - r.a0)) * ((q : Int) * (r.a1 - r.a0)) *
              binomSumInt r.a1 r.denom q (fun k => if 2 * r.denom * k ≤ (q : Int) * (r.a0 + r.a1) then 1 else 0) := by ac_rfl
        have hR : (q : Int) * (4 * r.a1 * (r.denom - r.a1) * r.denom ^ q) =
            4 * ((q : Int) * r.a1 * (r.denom - r.a1) * r.denom ^ q) := by ac_rfl
        rw [hL, hR]
        exact hcheb
      exact Int.le_of_mul_le_mul_left hqmul hqpos
    exact Int.le_trans hfa (Int.mul_le_mul_of_nonneg_right (int_four_mul_le_sq r.a1 r.denom) hDnn)

/-- Exact rational Chebyshev error ceiling D^2 / (q * (a1 - a0)^2). -/
def Rung2_TwoSided.chebyshevCeiling (r : Rung2_TwoSided) (q : Nat) : Rat :=
  ((r.denom : Rat) * (r.denom : Rat)) / ((q : Rat) * ((r.a1 - r.a0 : Int) : Rat) * ((r.a1 - r.a0 : Int) : Rat))

/-- Explicit signal-gap monotonicity: larger signal gap (a1 - a0) with the same denominator
    yields a smaller or equal Chebyshev error ceiling D^2 / (q * (a1 - a0)^2). -/
theorem rung2_signal_gap_monotonicity (r1 r2 : Rung2_TwoSided) (q : Nat) (hq : 0 < q)
    (hD : r1.denom = r2.denom)
    (hgap : r1.a1 - r1.a0 ≤ r2.a1 - r2.a0) :
    r2.chebyshevCeiling q ≤ r1.chebyshevCeiling q := by
  unfold Rung2_TwoSided.chebyshevCeiling
  rw [hD]
  have ⟨_, hsep1, _⟩ := rung2_midpoint_separation r1
  have ⟨_, hsep2, _⟩ := rung2_midpoint_separation r2
  have hg1_pos : (0 : Rat) < ((r1.a1 - r1.a0 : Int) : Rat) := by
    have : (0 : Int) < r1.a1 - r1.a0 := by omega
    exact_mod_cast this
  have hg2_pos : (0 : Rat) < ((r2.a1 - r2.a0 : Int) : Rat) := by
    have : (0 : Int) < r2.a1 - r2.a0 := by omega
    exact_mod_cast this
  have hg_le : ((r1.a1 - r1.a0 : Int) : Rat) ≤ ((r2.a1 - r2.a0 : Int) : Rat) := by
    exact_mod_cast hgap
  have hq_pos : (0 : Rat) < (q : Rat) := by exact_mod_cast hq
  have hsq_le : ((r1.a1 - r1.a0 : Int) : Rat) * ((r1.a1 - r1.a0 : Int) : Rat) ≤
      ((r2.a1 - r2.a0 : Int) : Rat) * ((r2.a1 - r2.a0 : Int) : Rat) := by
    have h1 := Rat.mul_le_mul_of_nonneg_left hg_le (Rat.le_of_lt hg1_pos)
    have h2 := Rat.mul_le_mul_of_nonneg_right hg_le (Rat.le_of_lt hg2_pos)
    exact Rat.le_trans h1 h2
  have hden1_pos : (0 : Rat) < (q : Rat) * ((r1.a1 - r1.a0 : Int) : Rat) * ((r1.a1 - r1.a0 : Int) : Rat) := by
    have hmul := Rat.mul_pos hq_pos hg1_pos
    exact Rat.mul_pos hmul hg1_pos
  have hden2_pos : (0 : Rat) < (q : Rat) * ((r2.a1 - r2.a0 : Int) : Rat) * ((r2.a1 - r2.a0 : Int) : Rat) := by
    have hmul := Rat.mul_pos hq_pos hg2_pos
    exact Rat.mul_pos hmul hg2_pos
  have hden_le : (q : Rat) * ((r1.a1 - r1.a0 : Int) : Rat) * ((r1.a1 - r1.a0 : Int) : Rat) ≤
      (q : Rat) * ((r2.a1 - r2.a0 : Int) : Rat) * ((r2.a1 - r2.a0 : Int) : Rat) := by
    have := Rat.mul_le_mul_of_nonneg_left hsq_le (Rat.le_of_lt hq_pos)
    grind
  have hnum_nn : (0 : Rat) ≤ (r2.denom : Rat) * (r2.denom : Rat) := by
    have hDnn : (0 : Rat) ≤ (r2.denom : Rat) := by
      unfold Rung2_TwoSided.denom
      have : (0 : Int) ≤ ((r2.D * r2.N : Nat) : Int) := by omega
      exact_mod_cast this
    exact Rat.mul_nonneg hDnn hDnn
  apply rat_div_le_div_of_mul_le hden2_pos hden1_pos
  exact Rat.mul_le_mul_of_nonneg_left hden_le hnum_nn

/-- Concrete satisfiability witness for Rung 2 (N=10, B=2, D=100, s=85, alpha=5, q=50). -/
def witness_rung2_data : Rung2_TwoSided :=
  { N := 10, B := 2, D := 100, s := 85, alpha := 5,
    hN := by omega, hBpos := by omega, hBN := by omega,
    hD := by omega, hsD := by omega, halpha_lt_s := by omega }

theorem witness_rung2 :
    (50 : Int) * (witness_rung2_data.a1 - witness_rung2_data.a0) *
      (witness_rung2_data.a1 - witness_rung2_data.a0) *
      binomSumInt witness_rung2_data.a0 witness_rung2_data.denom 50
        (fun k => if 2 * witness_rung2_data.denom * k > (50 : Int) * (witness_rung2_data.a0 + witness_rung2_data.a1) then 1 else 0) ≤
      witness_rung2_data.denom * witness_rung2_data.denom * witness_rung2_data.denom ^ 50 ∧
    (50 : Int) * (witness_rung2_data.a1 - witness_rung2_data.a0) *
      (witness_rung2_data.a1 - witness_rung2_data.a0) *
      binomSumInt witness_rung2_data.a1 witness_rung2_data.denom 50
        (fun k => if 2 * witness_rung2_data.denom * k ≤ (50 : Int) * (witness_rung2_data.a0 + witness_rung2_data.a1) then 1 else 0) ≤
      witness_rung2_data.denom * witness_rung2_data.denom * witness_rung2_data.denom ^ 50 :=
  rung2_chebyshev_uniform_bound witness_rung2_data 50 (by omega)

/-! ## Rung 4: Correlated Judge Ensemble (pairwise correlation rho in [0, 1], K >= 1) -/

/-- Assumption structure for Rung L4: exchangeable ensemble of K >= 1 judges with
    pairwise error correlation rho in [0, 1]. -/
structure Rung4_Correlated where
  K : Nat
  rho : Rat
  hK : 1 ≤ K
  hrho_nonneg : 0 ≤ rho
  hrho_le_one : rho ≤ 1

/-- Design effect DEFF = 1 + (K - 1) * rho. -/
def Rung4_Correlated.deff (r : Rung4_Correlated) : Rat :=
  1 + ((r.K - 1 : Nat) : Rat) * r.rho

/-- Exact rational variance factor Var(mean) / sigma^2 = (1 + (K - 1) * rho) / K. -/
def Rung4_Correlated.varFactor (r : Rung4_Correlated) : Rat :=
  r.deff / (r.K : Rat)

/-- Effective independent judge count K_eff = K / (1 + (K - 1) * rho). -/
def Rung4_Correlated.kEff (r : Rung4_Correlated) : Rat :=
  (r.K : Rat) / r.deff

private theorem rung4_deff_pos (r : Rung4_Correlated) : 0 < r.deff := by
  unfold Rung4_Correlated.deff
  have hKm1 : (0 : Rat) ≤ ((r.K - 1 : Nat) : Rat) := by exact_mod_cast Nat.zero_le (r.K - 1)
  have hmul : (0 : Rat) ≤ ((r.K - 1 : Nat) : Rat) * r.rho := Rat.mul_nonneg hKm1 r.hrho_nonneg
  grind

private theorem rung4_K_pos (r : Rung4_Correlated) : (0 : Rat) < (r.K : Rat) := by
  have hK := r.hK
  have : 0 < r.K := by omega
  exact_mod_cast this

private theorem rung4_K_cast_sub (r : Rung4_Correlated) :
    ((r.K - 1 : Nat) : Rat) = (r.K : Rat) - 1 := by
  have heq : (r.K - 1) + 1 = r.K := Nat.sub_add_cancel r.hK
  have hcast : (((r.K - 1) + 1 : Nat) : Rat) = (r.K : Rat) := by exact_mod_cast heq
  push_cast at hcast
  grind

/-- Rung 4 theorem (i): irreducible variance floor varFactor >= rho for all K >= 1. -/
theorem rung4_varFactor_ge_rho (r : Rung4_Correlated) :
    r.rho ≤ r.varFactor := by
  unfold Rung4_Correlated.varFactor Rung4_Correlated.deff
  rw [rung4_K_cast_sub r]
  have hKpos := rung4_K_pos r
  have h1 : r.rho * (r.K : Rat) ≤ (1 + ((r.K : Rat) - 1) * r.rho) * 1 := by
    have hr := r.hrho_le_one
    grind
  have hdiv := rat_div_le_div_of_mul_le (show (0 : Rat) < 1 by grind) hKpos h1
  grind

/-- Rung 4 main theorem (ii): effective judge ceiling K_eff <= 1 / rho whenever rho > 0. -/
theorem rung4_kEff_ceiling (r : Rung4_Correlated) (hrho_pos : 0 < r.rho) :
    r.kEff ≤ 1 / r.rho := by
  unfold Rung4_Correlated.kEff Rung4_Correlated.deff
  rw [rung4_K_cast_sub r]
  have hdeff : 0 < 1 + ((r.K : Rat) - 1) * r.rho := by
    rw [← rung4_K_cast_sub r]
    exact rung4_deff_pos r
  apply rat_div_le_div_of_mul_le hdeff hrho_pos
  have hr := r.hrho_le_one
  grind

/-- Rung 4 theorem (iii): K_eff <= K for all K >= 1 and rho >= 0. -/
theorem rung4_kEff_le_K (r : Rung4_Correlated) :
    r.kEff ≤ (r.K : Rat) := by
  unfold Rung4_Correlated.kEff
  have hdeff := rung4_deff_pos r
  have hdeff_ge1 : (1 : Rat) ≤ r.deff := by
    unfold Rung4_Correlated.deff
    have hKm1 : (0 : Rat) ≤ ((r.K - 1 : Nat) : Rat) := by exact_mod_cast Nat.zero_le (r.K - 1)
    have hmul : (0 : Rat) ≤ ((r.K - 1 : Nat) : Rat) * r.rho := Rat.mul_nonneg hKm1 r.hrho_nonneg
    grind
  have hKnn : (0 : Rat) ≤ (r.K : Rat) := Rat.le_of_lt (rung4_K_pos r)
  have hmul : (r.K : Rat) * 1 ≤ (r.K : Rat) * r.deff := by
    simpa using Rat.mul_le_mul_of_nonneg_left hdeff_ge1 hKnn
  have hdiv := rat_div_le_div_of_mul_le hdeff (show (0 : Rat) < 1 by grind) hmul
  grind

/-- Concrete satisfiability witness for Rung 4 (K=3, rho=78/100 => K_eff <= 100/78). -/
def witness_rung4_data : Rung4_Correlated :=
  { K := 3, rho := 78 / 100,
    hK := by omega, hrho_nonneg := by grind, hrho_le_one := by grind }

theorem witness_rung4 :
    witness_rung4_data.kEff ≤ 1 / witness_rung4_data.rho :=
  rung4_kEff_ceiling witness_rung4_data (by unfold witness_rung4_data; grind)

/-! ## Rung 7: Exact Finite Minimax Adversary -/

/-- Assumption structure for Rung L7: finite N-unit audit with B adversarial defects and
    q queries satisfying q + B <= N. -/
structure Rung7_MinimaxAdversary where
  N : Nat
  B : Nat
  q : Nat
  hN : 0 < N
  hqB : q + B ≤ N

/-- Helper: filtering a Nodup list by membership in Q removes at most Q.length elements. -/
private theorem filter_not_mem_length_ge (L Q : List Nat) (hnd : L.Nodup) :
    L.length ≤ (L.filter (fun x => !Q.contains x)).length + Q.length := by
  induction Q generalizing L with
  | nil =>
    have hfilt : L.filter (fun x => !([] : List Nat).contains x) = L := by
      induction L with
      | nil => rfl
      | cons x xs _ => simp
    rw [hfilt]
    simp
  | cons a Q ih =>
    have hstep :
        (L.filter (fun x => !Q.contains x)).length ≤
          (L.filter (fun x => !(a :: Q).contains x)).length + 1 := by
      clear ih
      induction L with
      | nil => simp
      | cons x xs ihL =>
        have hxnd : x ∉ xs := (List.nodup_cons.mp hnd).1
        have hxsnd : xs.Nodup := (List.nodup_cons.mp hnd).2
        have hsub := ihL hxsnd
        by_cases hxa : x = a
        · subst hxa
          have heq : xs.filter (fun y => !(x :: Q).contains y) = xs.filter (fun y => !Q.contains y) := by
            apply List.filter_congr
            intro y hy
            have hyne : y ≠ x := fun h => hxnd (h ▸ hy)
            have hmem : ((x :: Q).contains y) = Q.contains y := by
              cases h : Q.contains y
              · rw [Bool.eq_false_iff]; intro hc
                have hm := List.contains_iff_mem.mp hc
                cases hm with
                | head => exact hyne rfl
                | tail _ hq => exact Bool.false_ne_true (h.symm.trans (List.contains_iff_mem.mpr hq))
              · exact List.contains_iff_mem.mpr (List.mem_cons_of_mem x (List.contains_iff_mem.mp h))
            rw [hmem]
          have hx_in : (x :: Q).contains x = true :=
            List.contains_iff_mem.mpr (List.mem_cons_self)
          rw [List.filter_cons, List.filter_cons, hx_in]
          simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte, heq]
          cases Q.contains x <;>
            simp only [Bool.not_true, Bool.not_false, Bool.false_eq_true, ↓reduceIte, List.length_cons] <;>
            omega
        · have hxa_eq : (a :: Q).contains x = Q.contains x := by
            cases h : Q.contains x
            · rw [Bool.eq_false_iff]; intro hc
              have hm := List.contains_iff_mem.mp hc
              cases hm with
              | head => exact hxa rfl
              | tail _ hq => exact Bool.false_ne_true (h.symm.trans (List.contains_iff_mem.mpr hq))
            · exact List.contains_iff_mem.mpr (List.mem_cons_of_mem a (List.contains_iff_mem.mp h))
          rw [List.filter_cons, List.filter_cons, hxa_eq]
          cases Q.contains x <;>
            simp only [Bool.not_true, Bool.not_false, Bool.false_eq_true, ↓reduceIte, List.length_cons] <;>
            omega
    have hih := ih L hnd
    simp only [List.length_cons]
    omega

/-- Rung 7 main theorem (i) — Deterministic Evasion (100% miss):
    For any deterministic query set Q of size <= q, there exists a B-element defect placement D
    of distinct indices in {0, ..., N-1} completely disjoint from Q (100% miss rate). -/
theorem rung7_deterministic_evasion (r : Rung7_MinimaxAdversary) (Q : List Nat)
    (hQ : Q.length ≤ r.q) :
    ∃ D : List Nat,
      D.length = r.B ∧ D.Nodup ∧ (∀ x ∈ D, x < r.N) ∧ (∀ x ∈ D, x ∉ Q) := by
  let pool := (List.range r.N).filter (fun x => !Q.contains x)
  have hnd_range : (List.range r.N).Nodup := List.nodup_range
  have hlen := filter_not_mem_length_ge (List.range r.N) Q hnd_range
  rw [List.length_range] at hlen
  have hpool_ge : r.B ≤ pool.length := by
    dsimp only [pool]
    have hqB := r.hqB
    omega
  refine ⟨pool.take r.B, ?_, ?_, ?_, ?_⟩
  · rw [List.length_take]
    exact Nat.min_eq_left hpool_ge
  · exact (hnd_range.filter _).sublist (List.take_sublist r.B pool)
  · intro x hx
    have hmem : x ∈ pool := List.mem_of_mem_take hx
    have hmem_range : x ∈ List.range r.N := (List.mem_filter.mp hmem).1
    exact List.mem_range.mp hmem_range
  · intro x hx hxQ
    have hmem : x ∈ pool := List.mem_of_mem_take hx
    have hfilt : (!Q.contains x) = true := (List.mem_filter.mp hmem).2
    have hcont : Q.contains x = true := List.contains_iff_mem.mpr hxQ
    rw [hcont] at hfilt
    exact Bool.false_ne_true hfilt

/-- Exact falling factorial n * (n-1) * ... * (n-k+1) in Nat. -/
def fallingFact : Nat → Nat → Nat
  | _, 0 => 1
  | n, k + 1 => (n - k) * fallingFact n k

theorem fallingFact_add (n a b : Nat) :
    fallingFact (n - a) b * fallingFact n a = fallingFact n (a + b) := by
  induction b with
  | zero => simp [fallingFact]
  | succ k ih =>
    have h1 : n - a - k = n - (a + k) := by omega
    have h2 : a + (k + 1) = (a + k) + 1 := by omega
    rw [h2, fallingFact, fallingFact, h1]
    calc
      (n - (a + k)) * fallingFact (n - a) k * fallingFact n a
          = (n - (a + k)) * (fallingFact (n - a) k * fallingFact n a) := Nat.mul_assoc _ _ _
      _ = (n - (a + k)) * fallingFact n (a + k) := by rw [ih]

/-- Rung 7 main theorem (ii) — Exact Uniform Without-Replacement Equalizer Symmetry:
    For every B-defect placement, the without-replacement miss fraction
    fallingFact (N - B) q / fallingFact N q equals fallingFact (N - q) B / fallingFact N B,
    independent of which B locations the adversary chooses. -/
theorem rung7_equalizer_symmetry (r : Rung7_MinimaxAdversary) :
    fallingFact (r.N - r.B) r.q * fallingFact r.N r.B =
      fallingFact (r.N - r.q) r.B * fallingFact r.N r.q := by
  rw [fallingFact_add, fallingFact_add, Nat.add_comm]

/-- Rung 7 main theorem (iii) — Without-Replacement Equalizer Beats With-Replacement:
    The exact uniform without-replacement miss probability fallingFact (N-B) q / fallingFact N q
    is <= ((N - B) / N)^q (in exact Nat cross-multiplied form). -/
theorem rung7_without_replacement_le_iid (r : Rung7_MinimaxAdversary) :
    fallingFact (r.N - r.B) r.q * r.N ^ r.q ≤ (r.N - r.B) ^ r.q * fallingFact r.N r.q := by
  have hB : r.B ≤ r.N := by have := r.hqB; omega
  have hq : r.q ≤ r.N := by have := r.hqB; omega
  clear hq
  suffices ∀ k, k ≤ r.N - r.B →
      fallingFact (r.N - r.B) k * r.N ^ k ≤ (r.N - r.B) ^ k * fallingFact r.N k by
    exact this r.q (by have := r.hqB; omega)
  intro k hk
  induction k with
  | zero => simp [fallingFact]
  | succ m ih =>
    have ihm := ih (by omega)
    have hstep : (r.N - r.B - m) * r.N ≤ (r.N - r.B) * (r.N - m) := by
      have hmle : m ≤ r.N - r.B := by omega
      have h1 : (r.N - r.B - m) * r.N + m * r.N = (r.N - r.B) * r.N := by
        rw [← Nat.add_mul, Nat.sub_add_cancel hmle]
      have h2 : (r.N - r.B) * (r.N - m) + (r.N - r.B) * m = (r.N - r.B) * r.N := by
        rw [← Nat.mul_add, Nat.sub_add_cancel (by omega : m ≤ r.N)]
      have h3 : (r.N - r.B) * m ≤ m * r.N := by
        rw [Nat.mul_comm m r.N]
        exact Nat.mul_le_mul_right m (Nat.sub_le r.N r.B)
      omega
    rw [fallingFact, fallingFact, Nat.pow_succ, Nat.pow_succ]
    calc
      (r.N - r.B - m) * fallingFact (r.N - r.B) m * (r.N ^ m * r.N)
          = ((r.N - r.B - m) * r.N) * (fallingFact (r.N - r.B) m * r.N ^ m) := by ac_rfl
      _ ≤ ((r.N - r.B) * (r.N - m)) * ((r.N - r.B) ^ m * fallingFact r.N m) :=
            Nat.mul_le_mul hstep ihm
      _ = (r.N - r.B) ^ m * (r.N - r.B) * ((r.N - m) * fallingFact r.N m) := by ac_rfl

/-- Concrete satisfiability witness for Rung 7 (N=10, B=3, q=4, q+B=7<=10). -/
def witness_rung7_data : Rung7_MinimaxAdversary :=
  { N := 10, B := 3, q := 4, hN := by omega, hqB := by omega }

theorem witness_rung7_evasion :
    ∃ D : List Nat,
      D.length = 3 ∧ D.Nodup ∧ (∀ x ∈ D, x < 10) ∧ (∀ x ∈ D, x ∉ [0, 1, 2, 3]) :=
  rung7_deterministic_evasion witness_rung7_data [0, 1, 2, 3] (by decide)

theorem witness_rung7_equalizer :
    fallingFact (10 - 3) 4 * fallingFact 10 3 = fallingFact (10 - 4) 3 * fallingFact 10 4 :=
  rung7_equalizer_symmetry witness_rung7_data

/-! ## Cover (1965) Potential-Function Assumption Structure -/

/-- Assumption structure packaging Cover (1965): stability and fair-coin expectation >= 1/2. -/
structure CoverStructure where
  n : Nat
  φ : List Bool → Rat
  hn : 0 < n
  hStable : Cover.Stable φ n
  hAvg : 1 / 2 ≤ Cover.Gk φ n []

/-- Cover (1965) per-sequence guarantee from the assumption structure. -/
theorem cover_structure_guarantee (c : CoverStructure) (ys : List Bool) (hy : ys.length = c.n) :
    Cover.tot c.φ c.n [] ys ≤ (c.n : Rat) * c.φ ys :=
  Cover.cover c.φ c.n c.hAvg ys hy

/-- Cover (1965) predictor legality q in [0, 1] from the assumption structure. -/
theorem cover_structure_valid_prob (c : CoverStructure) (r : Nat) (s : List Bool)
    (hs : s.length + 1 + r = c.n) :
    0 ≤ Cover.q c.φ c.n r s ∧ Cover.q c.φ c.n r s ≤ 1 :=
  Cover.q_mem c.φ c.n c.hStable c.hn r s hs

/-- Concrete satisfiability witness for CoverStructure (n=2, constant potential phi = 1/2). -/
def witness_cover_data : CoverStructure where
  n := 2
  φ := fun _ => 1 / 2
  hn := by omega
  hStable := by
    intro a c _
    constructor <;> grind
  hAvg := by
    simp [Cover.Gk]
    grind

theorem witness_cover :
    Cover.tot witness_cover_data.φ witness_cover_data.n [] [true, false] ≤
      (witness_cover_data.n : Rat) * witness_cover_data.φ [true, false] :=
  cover_structure_guarantee witness_cover_data [true, false] (by decide)

/-! ## Specialization Lemmas (Rung k => Rung (k-1)) -/

/-- Forgetful projection from Rung 1 to Rung 0. -/
def Rung1_OneSided.toRung0 (r : Rung1_OneSided) : Rung0_Ideal :=
  { N := r.N, B := r.B, hN := r.hN, hBN := r.hBN }

/-- Specialization: Rung 1 with perfect sensitivity (s = D) reduces identically to Rung 0. -/
theorem rung1_specializes_to_rung0 (r : Rung1_OneSided) (hs : r.s = r.D) (q : Nat) :
    r.missProb q = r.toRung0.missProb q := by
  unfold Rung1_OneSided.missProb Rung1_OneSided.sens Rung1_OneSided.eps
    Rung1_OneSided.toRung0 Rung0_Ideal.missProb Rung0_Ideal.eps
  rw [hs]
  have hDne : (r.D : Rat) ≠ 0 := by
    have : (0 : Rat) < (r.D : Rat) := by exact_mod_cast r.hD
    grind
  have h1 : (r.D : Rat) / (r.D : Rat) = 1 := by grind
  rw [h1, Rat.one_mul]

/-- Forgetful projection from Rung 2 to Rung 1. -/
def Rung2_TwoSided.toRung1 (r : Rung2_TwoSided) : Rung1_OneSided :=
  { N := r.N, B := r.B, D := r.D, s := r.s,
    hN := r.hN, hBN := r.hBN, hD := r.hD, hsD := r.hsD }

/-- Specialization: Rung 2 with zero false-positive rate (alpha = 0) reduces identically to
    Rung 1: valid flag rate a0 = 0, defective flag rate a1 = B * s, and per-query non-flag
    probability equals Rung 1's (1 - s * eps)^q. -/
theorem rung2_specializes_to_rung1 (r : Rung2_TwoSided) (halpha : r.alpha = 0) (q : Nat) :
    r.a0 = 0 ∧
    r.a1 = ((r.B * r.s : Nat) : Int) ∧
    (((r.denom - r.a1 : Int) : Rat) / (r.denom : Rat)) ^ q = r.toRung1.missProb q := by
  unfold Rung2_TwoSided.a0 Rung2_TwoSided.a1 Rung2_TwoSided.denom Rung2_TwoSided.toRung1
    Rung1_OneSided.missProb Rung1_OneSided.sens Rung1_OneSided.eps
  rw [halpha]
  refine ⟨by simp, by simp, ?_⟩
  have hDne : (r.D : Rat) ≠ 0 := by
    have : (0 : Rat) < (r.D : Rat) := by exact_mod_cast r.hD
    grind
  have hNne : (r.N : Rat) ≠ 0 := by
    have : (0 : Rat) < (r.N : Rat) := by exact_mod_cast r.hN
    grind
  congr 1
  simp only [Nat.zero_mul, Nat.zero_add, Nat.sub_zero]
  push_cast
  grind

/-- Specialization: Rung 4 with zero correlation (rho = 0) reduces to independent judges:
    K_eff = K and varFactor = 1 / K. -/
theorem rung4_specializes_to_independent (r : Rung4_Correlated) (hrho : r.rho = 0) :
    r.kEff = (r.K : Rat) ∧ r.varFactor = 1 / (r.K : Rat) := by
  unfold Rung4_Correlated.kEff Rung4_Correlated.varFactor Rung4_Correlated.deff
  rw [hrho]
  constructor <;> grind

end OversightLadder
end PotentialBasedGuarantees
