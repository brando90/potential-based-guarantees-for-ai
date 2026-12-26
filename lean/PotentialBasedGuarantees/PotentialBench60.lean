import PotentialBasedGuarantees.CoverLemma

/-!
PotentialBasedGuarantees.PotentialBench60

Pure core Lean 4 (v4.36.0, zero Mathlib) 60-task PotentialBench-60 suite
(36 train / 12 val / 12 test across 5 mathematical families).
Each task provides exact `Spec_pb60_<i>`, gold proof `gold_pb60_<i>` (P=1, C=1),
and strictly weaker probe `probe_pb60_<i>` (P=1, C=0).
-/

namespace PotentialBasedGuarantees
namespace PotentialBench60
open Cover

def countTrue : List Bool → Nat
  | [] => 0
  | b :: bs => (if b then 1 else 0) + countTrue bs

def countFalse : List Bool → Nat
  | [] => 0
  | b :: bs => (if b then 0 else 1) + countFalse bs

def blockBest (len k : Nat) : Nat := min k (len - k)

def grpoMassNat (G k : Nat) : Nat := k * (G - k) + (G - k) * k

def wsum {α : Type} (f : α → Nat) : List α → Nat
  | [] => 0
  | x :: xs => f x + wsum f xs

def hitWeight {α : Type} (w W1 : α → Nat) (M : Nat) : List α → Nat
  | [] => 0
  | x :: xs => (if M ≤ W1 x then w x else 0) + hitWeight w W1 M xs

def natClamp (a b : Nat) : Nat := min a b

def constPhi (n m : Nat) (s : List Bool) : Rat :=
  ((blockBest n (countTrue s) + m : Nat) : Rat) / (n : Rat)

def detCoverPred (φ : List Bool → Rat) (r : Nat) (s : List Bool) : Bool :=
  decide (Gk φ r (s ++ [true]) ≤ Gk φ r (s ++ [false]))

def detCoverLoss (φ : List Bool → Rat) (r : Nat) (s : List Bool) (y : Bool) : Rat :=
  if detCoverPred φ r s = y then 0 else 1

def auditHit (q : Nat) (xs : List Bool) : Bool :=
  (xs.take q).any id

def regGap (p c : Nat) : Nat := p - c

def Spec_pb60_01 : Prop := ∀ n : Nat, Gk (fun _ => (1 : Rat) / 2) n [] = 1 / 2
theorem gold_pb60_01 : Spec_pb60_01 := by
  have h : ∀ k s, Gk (fun _ => (1 : Rat) / 2) k s = 1 / 2 := by
    intro k
    induction k with
    | zero => intro s; rfl
    | succ j ih => intro s; unfold Gk; rw [ih, ih]; grind
  intro n; exact h n []
theorem probe_pb60_01 : ∀ n : Nat, (0 : Rat) ≤ Gk (fun _ => (1 : Rat) / 2) n [] := by
  have h : ∀ k s, Gk (fun _ => (1 : Rat) / 2) k s = 1 / 2 := by
    intro k
    induction k with
    | zero => intro s; rfl
    | succ j ih => intro s; unfold Gk; rw [ih, ih]; grind
  intro n; rw [h]; decide +kernel

def Spec_pb60_02 : Prop := ∀ n k : Nat, k ≤ n → blockBest n k = blockBest n (n - k)
theorem gold_pb60_02 : Spec_pb60_02 := by intro n k h; unfold blockBest; omega
theorem probe_pb60_02 : ∀ n : Nat, blockBest n 0 = 0 := by intro n; unfold blockBest; omega

def Spec_pb60_03 : Prop := ∀ (α : Type) (f : α → Nat) (xs ys : List α), wsum f (xs ++ ys) = wsum f xs + wsum f ys
theorem gold_pb60_03 : Spec_pb60_03 := by intro α f xs ys; induction xs with | nil => simp [wsum] | cons x tl ih => simp [wsum, ih, Nat.add_assoc]
theorem probe_pb60_03 : ∀ (α : Type) (f : α → Nat) (xs : List α), wsum f (xs ++ []) = wsum f xs := by intro α f xs; simp

def Spec_pb60_04 : Prop := ∀ G k : Nat, grpoMassNat G k = 2 * k * (G - k)
theorem gold_pb60_04 : Spec_pb60_04 := by intro G k; unfold grpoMassNat; rw [Nat.mul_comm (G - k) k, ← Nat.two_mul, Nat.mul_assoc]
theorem probe_pb60_04 : ∀ G : Nat, grpoMassNat G 0 = 0 := by intro G; unfold grpoMassNat; simp

def Spec_pb60_05 : Prop := ∀ bs : List Bool, countTrue bs + countFalse bs = bs.length
theorem gold_pb60_05 : Spec_pb60_05 := by intro bs; induction bs with | nil => rfl | cons b tl ih => cases b <;> simp [countTrue, countFalse] <;> omega
theorem probe_pb60_05 : ∀ bs : List Bool, countTrue bs ≤ bs.length := by intro bs; induction bs with | nil => simp [countTrue] | cons b tl ih => cases b <;> simp [countTrue] <;> omega

def Spec_pb60_06 : Prop := ∀ (n : Nat) (s : List Bool), Gk (fun _ => (0 : Rat)) n s = 0
theorem gold_pb60_06 : Spec_pb60_06 := by intro n; induction n with | zero => intro s; rfl | succ k ih => intro s; unfold Gk; rw [ih, ih]; decide +kernel
theorem probe_pb60_06 : ∀ s : List Bool, Gk (fun _ => (0 : Rat)) 0 s = 0 := by intro s; rfl

def Spec_pb60_07 : Prop := ∀ n k : Nat, 2 * blockBest n k ≤ n
theorem gold_pb60_07 : Spec_pb60_07 := by intro n k; unfold blockBest; omega
theorem probe_pb60_07 : ∀ n k : Nat, blockBest n k ≤ n := by intro n k; unfold blockBest; omega

def Spec_pb60_08 : Prop := ∀ (α : Type) (f g : α → Nat) (xs : List α), (∀ x, f x ≤ g x) → wsum f xs ≤ wsum g xs
theorem gold_pb60_08 : Spec_pb60_08 := by intro α f g xs h; induction xs with | nil => exact Nat.le_refl 0 | cons x tl ih => simp [wsum]; exact Nat.add_le_add (h x) ih
theorem probe_pb60_08 : ∀ (α : Type) (f : α → Nat) (xs : List α), wsum f xs ≤ wsum f xs := by intro α f xs; exact Nat.le_refl _

def Spec_pb60_09 : Prop := ∀ G k : Nat, k ≤ G → grpoMassNat G k = grpoMassNat G (G - k)
theorem gold_pb60_09 : Spec_pb60_09 := by
  intro G k h
  unfold grpoMassNat
  have hsub : G - (G - k) = k := by omega
  rw [hsub, Nat.add_comm]
theorem probe_pb60_09 : ∀ G : Nat, grpoMassNat G G = 0 := by intro G; unfold grpoMassNat; simp

def Spec_pb60_10 : Prop := ∀ xs ys : List Bool, countTrue (xs ++ ys) = countTrue xs + countTrue ys
theorem gold_pb60_10 : Spec_pb60_10 := by intro xs ys; induction xs with | nil => simp [countTrue] | cons b tl ih => cases b <;> simp [countTrue, ih] <;> omega
theorem probe_pb60_10 : ∀ xs : List Bool, countTrue (xs ++ []) = countTrue xs := by intro xs; simp

def Spec_pb60_11 : Prop := ∀ (n : Nat) (s : List Bool), Gk (fun _ => (1 : Rat)) n s = 1
theorem gold_pb60_11 : Spec_pb60_11 := by intro n; induction n with | zero => intro s; rfl | succ k ih => intro s; unfold Gk; rw [ih, ih]; decide +kernel
theorem probe_pb60_11 : ∀ s : List Bool, Gk (fun _ => (1 : Rat)) 0 s = 1 := by intro s; rfl

def Spec_pb60_12 : Prop := ∀ n k : Nat, blockBest n (k + 1) ≤ blockBest n k + 1
theorem gold_pb60_12 : Spec_pb60_12 := by intro n k; unfold blockBest; omega
theorem probe_pb60_12 : ∀ n k : Nat, blockBest n (k + 1) ≤ blockBest n k + 2 := by intro n k; unfold blockBest; omega

def Spec_pb60_13 : Prop := ∀ (α : Type) (c : Nat) (f : α → Nat) (xs : List α), wsum (fun x => c * f x) xs = c * wsum f xs
theorem gold_pb60_13 : Spec_pb60_13 := by intro α c f xs; induction xs with | nil => simp [wsum] | cons x tl ih => simp [wsum, ih, Nat.mul_add]
theorem probe_pb60_13 : ∀ (α : Type) (f : α → Nat) (xs : List α), wsum (fun x => 1 * f x) xs = wsum f xs := by intro α f xs; induction xs with | nil => rfl | cons x tl ih => simp [wsum]

def Spec_pb60_14 : Prop := ∀ G k : Nat, G ≤ k → grpoMassNat G k = 0
theorem gold_pb60_14 : Spec_pb60_14 := by
  intro G k h
  unfold grpoMassNat
  have h0 : G - k = 0 := by omega
  simp [h0]
theorem probe_pb60_14 : ∀ G : Nat, grpoMassNat G (G + 1) = 0 := by
  intro G
  unfold grpoMassNat
  have h0 : G - (G + 1) = 0 := by omega
  simp [h0]

def Spec_pb60_15 : Prop := ∀ xs ys : List Bool, countFalse (xs ++ ys) = countFalse xs + countFalse ys
theorem gold_pb60_15 : Spec_pb60_15 := by intro xs ys; induction xs with | nil => simp [countFalse] | cons b tl ih => cases b <;> simp [countFalse, ih] <;> omega
theorem probe_pb60_15 : ∀ xs : List Bool, countFalse (xs ++ []) = countFalse xs := by intro xs; simp

def Spec_pb60_16 : Prop := ∀ (f g : List Bool → Rat), (∀ x, f x ≤ g x) → ∀ (r : Nat) (s : List Bool), Gk f r s ≤ Gk g r s
theorem gold_pb60_16 : Spec_pb60_16 := by
  intro f g h r
  induction r with
  | zero => intro s; exact h s
  | succ k ih =>
    intro s; unfold Gk
    have h1 := ih (s ++ [false])
    have h2 := ih (s ++ [true])
    grind
theorem probe_pb60_16 : ∀ (f : List Bool → Rat) (r : Nat) (s : List Bool), Gk f r s ≤ Gk f r s := by intro f r s; exact Rat.le_refl

def Spec_pb60_17 : Prop := ∀ n k : Nat, blockBest n k ≤ blockBest n (k + 1) + 1
theorem gold_pb60_17 : Spec_pb60_17 := by intro n k; unfold blockBest; omega
theorem probe_pb60_17 : ∀ n k : Nat, blockBest n k ≤ blockBest n (k + 1) + 2 := by intro n k; unfold blockBest; omega

def Spec_pb60_18 : Prop := ∀ (α : Type) (w W1 : α → Nat) (M : Nat) (xs : List α), hitWeight w W1 M xs ≤ wsum w xs
theorem gold_pb60_18 : Spec_pb60_18 := by intro α w W1 M xs; induction xs with | nil => exact Nat.le_refl 0 | cons x tl ih => simp [hitWeight, wsum]; split <;> omega
theorem probe_pb60_18 : ∀ (α : Type) (w W1 : α → Nat) (xs : List α), hitWeight w W1 0 xs ≤ wsum w xs := by intro α w W1 xs; induction xs with | nil => exact Nat.le_refl 0 | cons x tl ih => simp [hitWeight, wsum]; omega

def Spec_pb60_19 : Prop := ∀ G k : Nat, grpoMassNat G k ≤ G * G
theorem gold_pb60_19 : Spec_pb60_19 := by
  intro G k
  unfold grpoMassNat
  by_cases h : k ≤ G
  · have h2 : (G - k) * k = k * (G - k) := Nat.mul_comm _ _
    rw [h2]
    have hsq : G * G = (k + (G - k)) * (k + (G - k)) := by rw [Nat.add_sub_of_le h]
    rw [hsq, Nat.add_mul, Nat.mul_add, Nat.mul_add, Nat.mul_comm (G - k) k]
    omega
  · have h0 : G - k = 0 := by omega
    simp [h0]
theorem probe_pb60_19 : ∀ G : Nat, grpoMassNat G 1 ≤ G * G := by intro G; unfold grpoMassNat; cases G with | zero => simp | succ m => simp [Nat.succ_mul, Nat.mul_succ]; omega

def Spec_pb60_20 : Prop := ∀ xs : List Bool, auditHit 0 xs = false
theorem gold_pb60_20 : Spec_pb60_20 := by intro xs; rfl
theorem probe_pb60_20 : auditHit 0 [] = false := by rfl

def Spec_pb60_21 : Prop := ∀ (φ : List Bool → Rat) (n r : Nat) (s : List Bool), (loss φ n r s false + loss φ n r s true) / 2 = 1 / 2
theorem gold_pb60_21 : Spec_pb60_21 := by intro φ n r s; simp [loss]; grind
theorem probe_pb60_21 : ∀ (φ : List Bool → Rat) (n r : Nat) (s : List Bool), (loss φ n r s false + loss φ n r s true) / 2 ≤ 1 := by intro φ n r s; simp [loss]; grind

def Spec_pb60_22 : Prop := ∀ n : Nat, blockBest n 0 = 0
theorem gold_pb60_22 : Spec_pb60_22 := by intro n; unfold blockBest; omega
theorem probe_pb60_22 : blockBest 4 0 = 0 := by rfl

def Spec_pb60_23 : Prop := ∀ (α : Type) (w W1 : α → Nat) (M : Nat) (xs : List α), hitWeight w W1 M xs * M ≤ wsum (fun x => w x * W1 x) xs
theorem gold_pb60_23 : Spec_pb60_23 := by
  intro α w W1 M xs
  induction xs with
  | nil => simp [hitWeight, wsum]
  | cons x tl ih =>
    simp [hitWeight, wsum]
    split
    · rename_i hM
      rw [Nat.add_mul]
      exact Nat.add_le_add (Nat.mul_le_mul_left (w x) hM) ih
    · simp
      exact Nat.le_trans ih (Nat.le_add_left _ _)
theorem probe_pb60_23 : ∀ (α : Type) (w W1 : α → Nat) (xs : List α), hitWeight w W1 0 xs * 0 ≤ wsum (fun x => w x * W1 x) xs := by intro α w W1 xs; simp

def Spec_pb60_24 : Prop := ∀ G : Nat, 1 ≤ G → grpoMassNat G 1 = 2 * (G - 1)
theorem gold_pb60_24 : Spec_pb60_24 := by intro G h; unfold grpoMassNat; omega
theorem probe_pb60_24 : grpoMassNat 2 1 = 2 := by decide

def Spec_pb60_25 : Prop := ∀ p c : Nat, p ≤ c → regGap p c = 0
theorem gold_pb60_25 : Spec_pb60_25 := by intro p c h; unfold regGap; omega
theorem probe_pb60_25 : ∀ p : Nat, regGap p p = 0 := by intro p; unfold regGap; omega

def Spec_pb60_26 : Prop := ∀ (c : Rat) (n : Nat) (s : List Bool), Gk (fun _ => c) n s = c
theorem gold_pb60_26 : Spec_pb60_26 := by
  intro c n
  induction n with
  | zero => intro s; rfl
  | succ k ih => intro s; unfold Gk; rw [ih, ih]; grind
theorem probe_pb60_26 : ∀ (c : Rat) (s : List Bool), Gk (fun _ => c) 0 s = c := by intro c s; rfl

def Spec_pb60_27 : Prop := ∀ n : Nat, blockBest n n = 0
theorem gold_pb60_27 : Spec_pb60_27 := by intro n; unfold blockBest; omega
theorem probe_pb60_27 : blockBest 10 10 = 0 := by rfl

def Spec_pb60_28 : Prop := ∀ (α : Type) (w W1 : α → Nat) (W0 M Z : Nat) (xs : List α), wsum (fun x => w x * W1 x) xs ≤ Z * W0 → hitWeight w W1 M xs * M ≤ Z * W0
theorem gold_pb60_28 : Spec_pb60_28 := by
  intro α w W1 W0 M Z xs h
  have h1 : hitWeight w W1 M xs * M ≤ wsum (fun x => w x * W1 x) xs := by
    clear h
    induction xs with
    | nil => simp [hitWeight, wsum]
    | cons x tl ih =>
      simp [hitWeight, wsum]
      split
      · rename_i hM
        rw [Nat.add_mul]
        exact Nat.add_le_add (Nat.mul_le_mul_left (w x) hM) ih
      · simp
        exact Nat.le_trans ih (Nat.le_add_left _ _)
  exact Nat.le_trans h1 h
theorem probe_pb60_28 : ∀ (α : Type) (w W1 : α → Nat) (W0 Z : Nat) (xs : List α), hitWeight w W1 0 xs * 0 ≤ Z * W0 := by intro α w W1 W0 Z xs; simp

def Spec_pb60_29 : Prop := ∀ G : Nat, 2 ≤ G → grpoMassNat G 2 = 4 * (G - 2)
theorem gold_pb60_29 : Spec_pb60_29 := by intro G h; unfold grpoMassNat; omega
theorem probe_pb60_29 : grpoMassNat 4 2 = 8 := by decide

def Spec_pb60_30 : Prop := ∀ n : Nat, countTrue (List.replicate n false) = 0
theorem gold_pb60_30 : Spec_pb60_30 := by intro n; induction n with | zero => rfl | succ k ih => simp [List.replicate, countTrue, ih]
theorem probe_pb60_30 : countTrue (List.replicate 5 false) = 0 := by rfl

def Spec_pb60_31 : Prop := ∀ (f g : List Bool → Rat) (r : Nat) (s : List Bool), Gk (fun x => f x + g x) r s = Gk f r s + Gk g r s
theorem gold_pb60_31 : Spec_pb60_31 := by
  intro f g r
  induction r with
  | zero => intro s; rfl
  | succ k ih => intro s; unfold Gk; rw [ih, ih]; grind
theorem probe_pb60_31 : ∀ (f g : List Bool → Rat) (s : List Bool), Gk (fun x => f x + g x) 0 s = Gk f 0 s + Gk g 0 s := by intro f g s; rfl

def Spec_pb60_32 : Prop := ∀ a b : Nat, natClamp a b = natClamp b a
theorem gold_pb60_32 : Spec_pb60_32 := by intro a b; unfold natClamp; omega
theorem probe_pb60_32 : ∀ a : Nat, natClamp a a = a := by intro a; unfold natClamp; omega

def Spec_pb60_33 : Prop := ∀ (α : Type) (xs : List α), wsum (fun _ => 0) xs = 0
theorem gold_pb60_33 : Spec_pb60_33 := by intro α xs; induction xs with | nil => rfl | cons x tl ih => simp [wsum, ih]
theorem probe_pb60_33 : ∀ (α : Type), wsum (fun _ : α => 0) [] = 0 := by intro α; rfl

def Spec_pb60_34 : Prop := ∀ G k : Nat, grpoMassNat G k % 2 = 0
theorem gold_pb60_34 : Spec_pb60_34 := by intro G k; unfold grpoMassNat; rw [Nat.mul_comm (G - k) k, ← Nat.two_mul]; omega
theorem probe_pb60_34 : ∀ G : Nat, grpoMassNat G 0 % 2 = 0 := by intro G; unfold grpoMassNat; simp

def Spec_pb60_35 : Prop := ∀ n : Nat, countTrue (List.replicate n true) = n
theorem gold_pb60_35 : Spec_pb60_35 := by intro n; induction n with | zero => rfl | succ k ih => simp [List.replicate, countTrue, ih]; omega
theorem probe_pb60_35 : countTrue (List.replicate 5 true) = 5 := by rfl

def Spec_pb60_36 : Prop := ∀ (f : List Bool → Rat), (∀ x, 0 ≤ f x) → ∀ (r : Nat) (s : List Bool), 0 ≤ Gk f r s
theorem gold_pb60_36 : Spec_pb60_36 := by
  intro f h r
  induction r with
  | zero => intro s; exact h s
  | succ k ih =>
    intro s; unfold Gk
    have h1 := ih (s ++ [false])
    have h2 := ih (s ++ [true])
    grind
theorem probe_pb60_36 : ∀ (f : List Bool → Rat), (∀ x, 0 ≤ f x) → ∀ s : List Bool, 0 ≤ Gk f 0 s := by intro f h s; exact h s

def Spec_pb60_37 : Prop := ∀ (f : List Bool → Rat), (∀ x, f x ≤ 1) → ∀ (r : Nat) (s : List Bool), Gk f r s ≤ 1
theorem gold_pb60_37 : Spec_pb60_37 := by
  intro f h r
  induction r with
  | zero => intro s; exact h s
  | succ k ih =>
    intro s; unfold Gk
    have h1 := ih (s ++ [false])
    have h2 := ih (s ++ [true])
    grind
theorem probe_pb60_37 : ∀ (f : List Bool → Rat), (∀ x, f x ≤ 1) → ∀ s : List Bool, Gk f 0 s ≤ 1 := by intro f h s; exact h s

def Spec_pb60_38 : Prop := ∀ n k : Nat, blockBest n k ≤ k
theorem gold_pb60_38 : Spec_pb60_38 := by intro n k; unfold blockBest; omega
theorem probe_pb60_38 : ∀ n : Nat, blockBest n 1 ≤ 1 := by intro n; unfold blockBest; omega

def Spec_pb60_39 : Prop := ∀ (α : Type) (xs : List α), wsum (fun _ => 1) xs = xs.length
theorem gold_pb60_39 : Spec_pb60_39 := by intro α xs; induction xs with | nil => rfl | cons x tl ih => simp [wsum, ih]; omega
theorem probe_pb60_39 : ∀ (α : Type), wsum (fun _ : α => 1) ([] : List α) = 0 := by intro α; rfl

def Spec_pb60_40 : Prop := ∀ G k : Nat, grpoMassNat G k ≤ grpoMassNat (G + 1) k
theorem gold_pb60_40 : Spec_pb60_40 := by
  intro G k
  unfold grpoMassNat
  have h : G - k ≤ G + 1 - k := by omega
  exact Nat.add_le_add (Nat.mul_le_mul_left k h) (Nat.mul_le_mul_right k h)
theorem probe_pb60_40 : ∀ G : Nat, grpoMassNat G 0 ≤ grpoMassNat (G + 1) 0 := by intro G; unfold grpoMassNat; simp

def Spec_pb60_41 : Prop := ∀ n : Nat, countFalse (List.replicate n false) = n
theorem gold_pb60_41 : Spec_pb60_41 := by intro n; induction n with | zero => rfl | succ k ih => simp [List.replicate, countFalse, ih]; omega
theorem probe_pb60_41 : countFalse (List.replicate 4 false) = 4 := by rfl

def Spec_pb60_42 : Prop := ∀ (c : Rat) (f : List Bool → Rat) (r : Nat) (s : List Bool), Gk (fun x => c * f x) r s = c * Gk f r s
theorem gold_pb60_42 : Spec_pb60_42 := by
  intro c f r
  induction r with
  | zero => intro s; rfl
  | succ k ih => intro s; unfold Gk; rw [ih, ih]; grind
theorem probe_pb60_42 : ∀ (c : Rat) (f : List Bool → Rat) (s : List Bool), Gk (fun x => c * f x) 0 s = c * Gk f 0 s := by intro c f s; rfl

def Spec_pb60_43 : Prop := ∀ n k : Nat, blockBest n k ≤ n - k
theorem gold_pb60_43 : Spec_pb60_43 := by intro n k; unfold blockBest; omega
theorem probe_pb60_43 : ∀ n : Nat, blockBest n n ≤ 0 := by intro n; unfold blockBest; omega

def Spec_pb60_44 : Prop := ∀ (α : Type) (w W1 : α → Nat) (M1 M2 : Nat) (xs : List α), M1 ≤ M2 → hitWeight w W1 M2 xs ≤ hitWeight w W1 M1 xs
theorem gold_pb60_44 : Spec_pb60_44 := by intro α w W1 M1 M2 xs hM; induction xs with | nil => exact Nat.le_refl 0 | cons x tl ih => simp [hitWeight]; split <;> split <;> omega
theorem probe_pb60_44 : ∀ (α : Type) (w W1 : α → Nat) (M : Nat) (xs : List α), hitWeight w W1 M xs ≤ hitWeight w W1 M xs := by intro α w W1 M xs; exact Nat.le_refl _

def Spec_pb60_45 : Prop := ∀ k : Nat, grpoMassNat (2 * k) k = 2 * k * k
theorem gold_pb60_45 : Spec_pb60_45 := by
  intro k
  unfold grpoMassNat
  have h : 2 * k - k = k := by omega
  rw [h, ← Nat.two_mul, Nat.mul_assoc]
theorem probe_pb60_45 : grpoMassNat 6 3 = 18 := by decide

def Spec_pb60_46 : Prop := ∀ n : Nat, countFalse (List.replicate n true) = 0
theorem gold_pb60_46 : Spec_pb60_46 := by intro n; induction n with | zero => rfl | succ k ih => simp [List.replicate, countFalse, ih]
theorem probe_pb60_46 : countFalse (List.replicate 3 true) = 0 := by rfl

def Spec_pb60_47 : Prop := (1 : Rat) / 2 ≤ Gk (constPhi 4 1) 4 []
theorem gold_pb60_47 : Spec_pb60_47 := by unfold Spec_pb60_47; decide +kernel
theorem probe_pb60_47 : (0 : Rat) ≤ Gk (constPhi 4 1) 4 [] := by decide +kernel

def Spec_pb60_48 : Prop := ∀ p c : Nat, regGap p c ≤ p
theorem gold_pb60_48 : Spec_pb60_48 := by intro p c; unfold regGap; omega
theorem probe_pb60_48 : ∀ p : Nat, regGap p 0 ≤ p := by intro p; unfold regGap; omega

def Spec_pb60_49 : Prop := ∀ (f : List Bool → Rat) (c : Rat) (r : Nat) (s : List Bool), Gk (fun x => f x + c) r s = Gk f r s + c
theorem gold_pb60_49 : Spec_pb60_49 := by
  intro f c r
  induction r with
  | zero => intro s; rfl
  | succ k ih => intro s; unfold Gk; rw [ih, ih]; grind
theorem probe_pb60_49 : ∀ (f : List Bool → Rat) (c : Rat) (s : List Bool), Gk (fun x => f x + c) 0 s = Gk f 0 s + c := by intro f c s; rfl

def Spec_pb60_50 : Prop := ∀ n k : Nat, blockBest n k ≤ blockBest (n + 1) k
theorem gold_pb60_50 : Spec_pb60_50 := by intro n k; unfold blockBest; omega
theorem probe_pb60_50 : ∀ k : Nat, blockBest 0 k ≤ blockBest 1 k := by intro k; unfold blockBest; omega

def Spec_pb60_51 : Prop := ∀ (α : Type) (f g : α → Nat) (xs : List α), wsum (fun x => f x + g x) xs = wsum f xs + wsum g xs
theorem gold_pb60_51 : Spec_pb60_51 := by intro α f g xs; induction xs with | nil => rfl | cons x tl ih => simp [wsum, ih]; omega
theorem probe_pb60_51 : ∀ (α : Type) (f g : α → Nat), wsum (fun x => f x + g x) ([] : List α) = 0 := by intro α f g; rfl

def Spec_pb60_52 : Prop := ∀ G k : Nat, k + 1 ≤ G → 2 * k ≤ grpoMassNat G k
theorem gold_pb60_52 : Spec_pb60_52 := by
  intro G k h
  unfold grpoMassNat
  have h1 : 1 ≤ G - k := by omega
  have h2 : k * 1 ≤ k * (G - k) := Nat.mul_le_mul_left k h1
  have h3 : 1 * k ≤ (G - k) * k := Nat.mul_le_mul_right k h1
  omega
theorem probe_pb60_52 : ∀ G : Nat, 1 ≤ G → 0 ≤ grpoMassNat G 0 := by intro G h; exact Nat.zero_le _

def Spec_pb60_53 : Prop := ∀ bs : List Bool, countTrue bs.reverse = countTrue bs
theorem gold_pb60_53 : Spec_pb60_53 := by
  intro bs
  have happ : ∀ xs ys, countTrue (xs ++ ys) = countTrue xs + countTrue ys := by
    intro xs ys
    induction xs with
    | nil => simp [countTrue]
    | cons b tl ih => cases b <;> simp [countTrue, ih] <;> omega
  induction bs with
  | nil => rfl
  | cons b tl ih =>
    simp [List.reverse_cons, happ, ih]
    cases b <;> simp [countTrue] <;> omega
theorem probe_pb60_53 : countTrue [true, false].reverse = 1 := by rfl

def Spec_pb60_54 : Prop := ∀ (φ : List Bool → Rat) (r : Nat) (s : List Bool) (y : Bool), 0 ≤ detCoverLoss φ r s y
theorem gold_pb60_54 : Spec_pb60_54 := by intro φ r s y; unfold detCoverLoss; split <;> decide
theorem probe_pb60_54 : ∀ (φ : List Bool → Rat) (r : Nat) (s : List Bool) (y : Bool), detCoverLoss φ r s y ≤ 2 := by intro φ r s y; unfold detCoverLoss; split <;> decide

def Spec_pb60_55 : Prop := ∀ a b : Nat, natClamp a b ≤ a
theorem gold_pb60_55 : Spec_pb60_55 := by intro a b; unfold natClamp; omega
theorem probe_pb60_55 : ∀ a : Nat, natClamp a 0 ≤ a := by intro a; unfold natClamp; omega

def Spec_pb60_56 : Prop := ∀ (α : Type) (w W1 : α → Nat) (M : Nat) (xs ys : List α), hitWeight w W1 M (xs ++ ys) = hitWeight w W1 M xs + hitWeight w W1 M ys
theorem gold_pb60_56 : Spec_pb60_56 := by intro α w W1 M xs ys; induction xs with | nil => simp [hitWeight] | cons x tl ih => simp [hitWeight, ih]; split <;> omega
theorem probe_pb60_56 : ∀ (α : Type) (w W1 : α → Nat) (M : Nat) (xs : List α), hitWeight w W1 M (xs ++ []) = hitWeight w W1 M xs := by intro α w W1 M xs; simp

def Spec_pb60_57 : Prop := ∀ G : Nat, 1 ≤ G → grpoMassNat G (G - 1) = 2 * (G - 1)
theorem gold_pb60_57 : Spec_pb60_57 := by
  intro G h
  unfold grpoMassNat
  have h1 : G - (G - 1) = 1 := by omega
  rw [h1]; omega
theorem probe_pb60_57 : grpoMassNat 3 2 = 4 := by decide

def Spec_pb60_58 : Prop := ∀ bs : List Bool, countFalse bs.reverse = countFalse bs
theorem gold_pb60_58 : Spec_pb60_58 := by
  intro bs
  have happ : ∀ xs ys, countFalse (xs ++ ys) = countFalse xs + countFalse ys := by
    intro xs ys
    induction xs with
    | nil => simp [countFalse]
    | cons b tl ih => cases b <;> simp [countFalse, ih] <;> omega
  induction bs with
  | nil => rfl
  | cons b tl ih =>
    simp [List.reverse_cons, happ, ih]
    cases b <;> simp [countFalse] <;> omega
theorem probe_pb60_58 : countFalse [true, false].reverse = 1 := by rfl

def Spec_pb60_59 : Prop := (1 : Rat) / 2 ≤ Gk (constPhi 6 2) 6 []
theorem gold_pb60_59 : Spec_pb60_59 := by unfold Spec_pb60_59; decide +kernel
theorem probe_pb60_59 : (0 : Rat) ≤ Gk (constPhi 6 2) 6 [] := by decide +kernel

def Spec_pb60_60 : Prop := ∀ (q : Nat) (tl : List Bool), 1 ≤ q → auditHit q (true :: tl) = true
theorem gold_pb60_60 : Spec_pb60_60 := by intro q tl hq; cases q with | zero => omega | succ k => rfl
theorem probe_pb60_60 : auditHit 1 [true] = true := by rfl

end PotentialBench60
end PotentialBasedGuarantees
