/-!
Cover (1965) potential-function lemma, sufficiency direction, formalized over ℚ (core Lean 4, no Mathlib).
Source for the statement and the relaxation proof: Rakhlin–Sridharan, "Statistical Learning and
Sequential Prediction" (2014 draft), Proposition 2.1 and Section 25.2.

Bit prediction, horizon n. phi : List Bool -> Rat (only length-n lists matter).
Gk phi r s = E[ phi (s ++ r uniformly random bits) ].
Randomized predictor outputs 1 w.p. q; expected 0/1 loss against bit y is (if y then 1-q else q).
-/
namespace Cover

def Gk (φ : List Bool → Rat) : Nat → List Bool → Rat
  | 0, s => φ s
  | r+1, s => (Gk φ r (s ++ [false]) + Gk φ r (s ++ [true])) / 2

/-- Pr[predict 1] when r+1 bits remain, prefix s, horizon n. -/
def q (φ : List Bool → Rat) (n r : Nat) (s : List Bool) : Rat :=
  1/2 + (n:Rat)/2 * (Gk φ r (s ++ [false]) - Gk φ r (s ++ [true]))

def loss (φ : List Bool → Rat) (n r : Nat) (s : List Bool) (y : Bool) : Rat :=
  if y then 1 - q φ n r s else q φ n r s

theorem step (φ : List Bool → Rat) (n r : Nat) (s : List Bool) (y : Bool) :
    loss φ n r s y = (n:Rat) * (Gk φ r (s ++ [y]) - Gk φ (r+1) s) + 1/2 := by
  cases y <;> simp [loss, q, Gk] <;> grind

/-- cumulative expected loss on the remaining bits ys after prefix s -/
def tot (φ : List Bool → Rat) (n : Nat) : List Bool → List Bool → Rat
  | _, [] => 0
  | s, y :: ys => loss φ n ys.length s y + tot φ n (s ++ [y]) ys

/-- Exact identity, valid for every sequence (no stochastic assumption). -/
theorem tot_eq (φ : List Bool → Rat) (n : Nat) :
    ∀ (ys s : List Bool),
      tot φ n s ys = (n:Rat) * (φ (s ++ ys) - Gk φ ys.length s) + (ys.length : Rat) / 2 := by
  intro ys
  induction ys with
  | nil => intro s; simp [tot, Gk]; grind
  | cons y ys ih =>
    intro s
    rw [tot, ih, step]
    simp only [List.length_cons, List.append_assoc, List.singleton_append]
    push_cast
    grind

/-- Cover's lemma (sufficiency): E phi >= 1/2  ==>  on EVERY length-n sequence,
expected mistakes of the algorithm <= n * phi(sequence). -/
theorem cover (φ : List Bool → Rat) (n : Nat) (hE : 1/2 ≤ Gk φ n []) (ys : List Bool)
    (hy : ys.length = n) : tot φ n [] ys ≤ (n:Rat) * φ ys := by
  rw [tot_eq]
  subst hy
  simp only [List.nil_append]
  have h0 : (0:Rat) ≤ (ys.length:Rat) := by exact_mod_cast Nat.zero_le _
  have := Rat.mul_le_mul_of_nonneg_left hE h0
  grind

/-- stability: flipping one coordinate of a length-n list moves phi by at most 1/n -/
def Stable (φ : List Bool → Rat) (n : Nat) : Prop :=
  ∀ a c : List Bool, a.length + 1 + c.length = n →
    (φ (a ++ [false] ++ c) - φ (a ++ [true] ++ c) ≤ 1 / (n:Rat)) ∧
    (φ (a ++ [true] ++ c) - φ (a ++ [false] ++ c) ≤ 1 / (n:Rat))

theorem Gk_stable (φ : List Bool → Rat) (n : Nat) (hS : Stable φ n) :
    ∀ (r : Nat) (a c : List Bool), a.length + 1 + c.length + r = n →
      (Gk φ r (a ++ [false] ++ c) - Gk φ r (a ++ [true] ++ c) ≤ 1 / (n:Rat)) ∧
      (Gk φ r (a ++ [true] ++ c) - Gk φ r (a ++ [false] ++ c) ≤ 1 / (n:Rat)) := by
  intro r
  induction r with
  | zero => intro a c h; simpa [Gk] using hS a c (by simpa using h)
  | succ r ih =>
    intro a c h
    have h1 := ih a (c ++ [false]) (by simp at h ⊢; omega)
    have h2 := ih a (c ++ [true]) (by simp at h ⊢; omega)
    simp only [List.append_assoc] at h1 h2
    simp only [Gk, List.append_assoc]
    grind

/-- The predictor is a legal probability: q in [0,1] whenever phi is stable. -/
theorem q_mem (φ : List Bool → Rat) (n : Nat) (hS : Stable φ n) (hn : 0 < n) (r : Nat)
    (s : List Bool) (hs : s.length + 1 + r = n) : 0 ≤ q φ n r s ∧ q φ n r s ≤ 1 := by
  have h := Gk_stable φ n hS r s [] (by simpa using hs)
  simp only [List.append_nil] at h
  have hnpos : (0:Rat) < (n:Rat) := by exact_mod_cast hn
  have hmul : (n:Rat) * (1 / (n:Rat)) = 1 := by grind
  have a1 := Rat.mul_le_mul_of_nonneg_left h.1 (Rat.le_of_lt hnpos)
  have a2 := Rat.mul_le_mul_of_nonneg_left h.2 (Rat.le_of_lt hnpos)
  unfold q
  grind

end Cover

#print axioms Cover.cover
#print axioms Cover.q_mem
#print axioms Cover.Gk_stable
