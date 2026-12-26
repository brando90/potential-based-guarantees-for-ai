import PotentialBasedGuarantees.CoverLemma

/-!
# Adaptive Oversight Minimax Separation & Specification-Gaming Collapse (Pure Core Lean 4)

Machine-checked in pure core Lean `v4.36.0` (zero Mathlib, zero unfinished proofs,
zero kernel-bypassing tactics, axioms strictly inside `{propext, Classical.choice, Quot.sound}`).

Four theorem families:
1. **Pillar 1 (Deterministic Audit Collapse):** Whenever `q + B ≤ N`, every deterministic
   size-`q` audit subset `A ⊆ {0, ..., N-1}` admits an adversarially planted size-`B`
   defect subset `D ∈ kSubsets N B` disjoint from `A` (`missInd A D = 1`).
2. **Pillar 2 (Exact Equalizer & Yao/Sion Minimax Converse):** Using exact rational
   double-counting over `kSubsets N k` (`length = choose N k`), uniform without-replacement
   auditing achieves exact miss probability `pStar N B q = choose (N - B) q / choose N q`
   against every planted `B`-subset (`uniform_equalizer_exact`), AND for every rational
   probability distribution `pi` over `q`-subsets, the uniform average miss probability over
   all `choose N B` planted `B`-subsets equals `pStar N B q`, so there exists a planted
   `B`-subset with miss probability `≥ pStar N B q` (`minimax_converse_lower_bound`).
3. **Pillar 3 (Multi-Round Adaptive Escape & Partial-Feedback Cover Composition):**
   Over `T` adaptive rounds, uniform randomization bounds total escape probability by
   `pStar N B q ^ T` (`< 1` for `B ≥ 1, q ≥ 1, T ≥ 1`) against any adaptive adversary,
   whereas any deterministic adaptive auditor suffers escape probability `1`. Coupling a
   passive Cover forecaster on realized binary evasion bits `y_{1:T}` (zero counterfactual
   feedback) simultaneously certifies the minimax evasion floor and `Cover.tot φ T [] ys ≤ T * φ ys`.
4. **Pillar 4 (Specification-Gaming Collapse vs. C-Gated Zero Gap):**
   Over any finite submission pool with `C x = true → P x = true`, length cost `len`, and
   a compiling weakening `w` (`P w = true, C w = false`) strictly shorter than every exact
   proof, every maximizer of length-penalized `P`-reward has `P = 1, C = 0` (`Gap = 1`);
   under `C`-gated reward, every positive-reward maximizer satisfies `P - C = 0` identically.
-/

namespace PotentialBasedGuarantees.AdaptiveOversightMinimax

/-! ## Core Rational Arithmetic Helpers (Zero Mathlib) -/

private theorem rat_inv_pos {a : Rat} (ha : 0 < a) : 0 < a⁻¹ := by
  by_cases hpos : 0 < a⁻¹
  · exact hpos
  · exfalso
    have hle' : a⁻¹ ≤ 0 := by grind
    have hne : a ≠ 0 := by grind
    have hmul : a * a⁻¹ ≤ a * 0 := Rat.mul_le_mul_of_nonneg_left hle' (Rat.le_of_lt ha)
    have h1 : a * a⁻¹ = 1 := Rat.mul_inv_cancel a hne
    grind

private theorem rat_div_nonneg {a b : Rat} (ha : 0 ≤ a) (hb : 0 ≤ b) : 0 ≤ a / b := by
  by_cases h0 : b = 0
  · subst h0
    rw [Rat.div_def]
    grind
  · have hbpos : 0 < b := by grind
    have hinv : 0 ≤ b⁻¹ := Rat.le_of_lt (rat_inv_pos hbpos)
    rw [Rat.div_def]
    exact Rat.mul_nonneg ha hinv

private theorem rat_div_lt_one {a b : Rat} (hb : 0 < b) (hab : a < b) : a / b < 1 := by
  have hinv : 0 < b⁻¹ := rat_inv_pos hb
  have hne : b ≠ 0 := by grind
  have hdiff : 0 < (b - a) * b⁻¹ := Rat.mul_pos (by grind) hinv
  have h1 : b * b⁻¹ = 1 := Rat.mul_inv_cancel b hne
  rw [Rat.div_def]
  grind

private theorem rat_div_le_of_le_mul {a b c : Rat} (hc : 0 < c) (h : a ≤ c * b) : a / c ≤ b := by
  have hinv : 0 ≤ c⁻¹ := Rat.le_of_lt (rat_inv_pos hc)
  have hne : c ≠ 0 := by grind
  have hmul := Rat.mul_le_mul_of_nonneg_right h hinv
  have h1 : c * b * c⁻¹ = b := by
    calc
      c * b * c⁻¹ = b * (c * c⁻¹) := by grind
      _ = b * 1 := by rw [Rat.mul_inv_cancel c hne]
      _ = b := by grind
  rw [Rat.div_def]
  grind

private theorem rat_div_eq_div {a b c d : Rat} (hb : b ≠ 0) (hd : d ≠ 0)
    (h : a * d = c * b) : a / b = c / d := by
  calc
    a / b = a * b⁻¹ := by rw [Rat.div_def]
    _ = a * b⁻¹ * (d * d⁻¹) := by rw [Rat.mul_inv_cancel d hd]; grind
    _ = (a * d) * (b⁻¹ * d⁻¹) := by grind
    _ = (c * b) * (b⁻¹ * d⁻¹) := by rw [h]
    _ = c * (b * b⁻¹) * d⁻¹ := by grind
    _ = c * 1 * d⁻¹ := by rw [Rat.mul_inv_cancel b hb]
    _ = c / d := by rw [Rat.div_def]; grind

private theorem rat_mul_eq_of_div_eq {a b c : Rat} (hc : c ≠ 0) (h : a / c = b) :
    b * c = a := by
  rw [← h, Rat.div_def]
  calc
    a * c⁻¹ * c = a * (c⁻¹ * c) := by grind
    _ = a * 1 := by rw [Rat.inv_mul_cancel c hc]
    _ = a := by grind

/-! ## Pillar 1: Combinatorics of `k`-Subsets and Deterministic Audit Collapse -/

/-- Binomial coefficient `choose n k` in pure core Lean. -/
def choose : Nat → Nat → Nat
  | _, 0 => 1
  | 0, _ + 1 => 0
  | n + 1, k + 1 => choose n (k + 1) + choose n k

theorem choose_zero_right (n : Nat) : choose n 0 = 1 := by
  cases n <;> rfl

theorem choose_zero_succ (k : Nat) : choose 0 (k + 1) = 0 := rfl

theorem choose_succ_succ (n k : Nat) : choose (n + 1) (k + 1) = choose n (k + 1) + choose n k := rfl

theorem choose_one_right : ∀ n : Nat, choose n 1 = n
  | 0 => rfl
  | n + 1 => by simp [choose, choose_one_right n, choose_zero_right n]

theorem choose_eq_zero_of_lt : ∀ {n k : Nat}, n < k → choose n k = 0
  | 0, _ + 1, _ => rfl
  | _ + 1, 0, h => by omega
  | n + 1, k + 1, h => by
      simp only [choose]
      have h1 : choose n (k + 1) = 0 := choose_eq_zero_of_lt (by omega)
      have h2 : choose n k = 0 := choose_eq_zero_of_lt (by omega)
      omega

theorem choose_pos_of_le : ∀ {n k : Nat}, k ≤ n → 0 < choose n k
  | n, 0, _ => by rw [choose_zero_right]; omega
  | 0, _ + 1, h => by omega
  | n + 1, k + 1, h => by
      simp only [choose]
      have h2 : 0 < choose n k := choose_pos_of_le (by omega)
      omega

theorem choose_mono_left : ∀ {m n k : Nat}, m ≤ n → choose m k ≤ choose n k
  | m, n, 0, _ => by rw [choose_zero_right, choose_zero_right]; omega
  | 0, _, _ + 1, _ => by simp [choose]
  | m + 1, 0, _ + 1, h => by omega
  | m + 1, n + 1, k + 1, h => by
      simp only [choose]
      have h1 := choose_mono_left (k := k + 1) (by omega : m ≤ n)
      have h2 := choose_mono_left (k := k) (by omega : m ≤ n)
      omega

theorem choose_lt_of_lt : ∀ {m n k : Nat}, m < n → 1 ≤ k → k ≤ n → choose m k < choose n k
  | _, _, 0, _, hk, _ => by omega
  | 0, n + 1, k + 1, _, _, hkn => by
      simp only [choose]
      have hpos : 0 < choose n k := choose_pos_of_le (by omega)
      omega
  | m + 1, 0, _ + 1, hmn, _, _ => by omega
  | m + 1, n + 1, k + 1, hmn, _, hkn => by
      cases k with
      | zero =>
          rw [choose_one_right (m + 1), choose_one_right (n + 1)]
          omega
      | succ k' =>
          simp only [choose]
          have h1 : choose m (k' + 1 + 1) ≤ choose n (k' + 1 + 1) := choose_mono_left (by omega)
          have h2 : choose m (k' + 1) < choose n (k' + 1) :=
            choose_lt_of_lt (by omega) (by omega) (by omega)
          omega

/-- Canonical list of all `k`-element subsets of `{0, ..., n-1}` (strictly decreasing lists). -/
def kSubsets : Nat → Nat → List (List Nat)
  | _, 0 => [[]]
  | 0, _ + 1 => []
  | n + 1, k + 1 => kSubsets n (k + 1) ++ (kSubsets n k).map (fun s => n :: s)

theorem kSubsets_length : ∀ (n k : Nat), (kSubsets n k).length = choose n k
  | n, 0 => by cases n <;> rfl
  | 0, _ + 1 => rfl
  | n + 1, k + 1 => by
      simp [kSubsets, choose, kSubsets_length n (k + 1), kSubsets_length n k]

theorem kSubsets_length_mem : ∀ {n k : Nat} {s : List Nat}, s ∈ kSubsets n k → s.length = k
  | n, 0, s, hs => by
      have h0 : kSubsets n 0 = [[]] := by cases n <;> rfl
      rw [h0] at hs
      simp at hs
      subst hs; rfl
  | 0, _ + 1, _, hs => by simp [kSubsets] at hs
  | n + 1, k + 1, s, hs => by
      simp only [kSubsets, List.mem_append, List.mem_map] at hs
      cases hs with
      | inl h1 => exact kSubsets_length_mem h1
      | inr h2 =>
          rcases h2 with ⟨t, ht, rfl⟩
          simp [kSubsets_length_mem ht]

theorem kSubsets_lt_mem : ∀ {n k : Nat} {s : List Nat}, s ∈ kSubsets n k → ∀ x ∈ s, x < n
  | n, 0, s, hs => by
      have h0 : kSubsets n 0 = [[]] := by cases n <;> rfl
      rw [h0] at hs
      simp at hs
      subst hs
      intro x hx; cases hx
  | 0, _ + 1, _, hs => by simp [kSubsets] at hs
  | n + 1, k + 1, s, hs => by
      simp only [kSubsets, List.mem_append, List.mem_map] at hs
      cases hs with
      | inl h1 =>
          intro x hx
          have := kSubsets_lt_mem h1 x hx
          omega
      | inr h2 =>
          rcases h2 with ⟨t, ht, rfl⟩
          intro x hx
          simp only [List.mem_cons] at hx
          cases hx with
          | inl hxeq => omega
          | inr hxt =>
              have := kSubsets_lt_mem ht x hxt
              omega

theorem kSubsets_ne_nil_of_le {n k : Nat} (h : k ≤ n) : kSubsets n k ≠ [] := by
  intro hnil
  have hlen := kSubsets_length n k
  rw [hnil] at hlen
  have hpos := choose_pos_of_le h
  simp at hlen
  omega

private theorem contains_eq_true_iff (A : List Nat) (x : Nat) :
    A.contains x = true ↔ x ∈ A := by
  induction A with
  | nil => simp
  | cons a as ih =>
      simp only [List.contains_cons, Bool.or_eq_true, beq_iff_eq, List.mem_cons, ih]

private theorem contains_eq_false_iff (A : List Nat) (x : Nat) :
    A.contains x = false ↔ x ∉ A := by
  constructor
  · intro h hmem
    have ht := (contains_eq_true_iff A x).mpr hmem
    rw [h] at ht
    cases ht
  · intro hnot
    cases hc : A.contains x
    · rfl
    · exfalso
      exact hnot ((contains_eq_true_iff A x).mp hc)

/-- Decidable disjointness test between two finite subsets represented as `List Nat`. -/
def isDisjoint (A B : List Nat) : Bool :=
  A.all (fun x => !B.contains x)

theorem isDisjoint_eq_true_iff (A B : List Nat) :
    isDisjoint A B = true ↔ ∀ x, x ∈ A → x ∉ B := by
  unfold isDisjoint
  simp only [List.all_eq_true, Bool.not_eq_true', contains_eq_false_iff]

theorem isDisjoint_symm (A B : List Nat) : isDisjoint A B = isDisjoint B A := by
  cases h : isDisjoint A B
  · symm
    cases h2 : isDisjoint B A
    · rfl
    · exfalso
      have hBA : ∀ x, x ∈ B → x ∉ A := (isDisjoint_eq_true_iff B A).mp h2
      have hAB : isDisjoint A B = true :=
        (isDisjoint_eq_true_iff A B).mpr (fun x hxA hxB => hBA x hxB hxA)
      rw [hAB] at h
      cases h
  · symm
    have hAB : ∀ x, x ∈ A → x ∉ B := (isDisjoint_eq_true_iff A B).mp h
    exact (isDisjoint_eq_true_iff B A).mpr (fun x hxB hxA => hAB x hxA hxB)

/-- Binary miss indicator: `1` if audit `A` and defect set `D` are disjoint, `0` otherwise. -/
def missInd (A D : List Nat) : Rat :=
  if isDisjoint A D then 1 else 0

theorem missInd_symm (A D : List Nat) : missInd A D = missInd D A := by
  simp [missInd, isDisjoint_symm]

/-- Remaining elements of `{0, ..., n-1}` not present in `A`. -/
def remElems : Nat → List Nat → List Nat
  | 0, _ => []
  | n + 1, A => if A.contains n then remElems n A else n :: remElems n A

theorem remElems_cons_of_ge : ∀ (n m : Nat) (A : List Nat),
    n ≤ m → remElems n (m :: A) = remElems n A
  | 0, _, _, _ => rfl
  | n + 1, m, A, hnm => by
      simp only [remElems]
      have hne : (n == m) = false := by
        cases h : (n == m)
        · rfl
        · exfalso
          have : n = m := beq_iff_eq.mp h
          omega
      have hcont : (m :: A).contains n = A.contains n := by
        rw [List.contains_cons, hne, Bool.false_or]
      rw [hcont, remElems_cons_of_ge n m A (by omega)]

theorem remElems_length_kSubset : ∀ {n k : Nat} {A : List Nat},
    A ∈ kSubsets n k → (remElems n A).length = n - k
  | n, 0, A, hA => by
      have h0 : kSubsets n 0 = [[]] := by cases n <;> rfl
      rw [h0] at hA
      simp at hA
      subst hA
      have hnil : ∀ m : Nat, (remElems m []).length = m := by
        intro m
        induction m with
        | zero => rfl
        | succ m ih => simp [remElems, ih]
      rw [hnil n]
      omega
  | 0, _ + 1, _, hA => by simp [kSubsets] at hA
  | n + 1, k + 1, A, hA => by
      simp only [kSubsets, List.mem_append, List.mem_map] at hA
      cases hA with
      | inl h1 =>
          have hnotmem : n ∉ A := fun hmem => by
            have := kSubsets_lt_mem h1 n hmem
            omega
          have hcont : A.contains n = false := (contains_eq_false_iff A n).mpr hnotmem
          have hlen := remElems_length_kSubset h1
          have hle : k + 1 ≤ n := by
            by_cases hkn_le : k + 1 ≤ n
            · exact hkn_le
            · exfalso
              have h0 : choose n (k + 1) = 0 := choose_eq_zero_of_lt (by omega)
              have hkn := kSubsets_length n (k + 1)
              rw [h0] at hkn
              have hnil : kSubsets n (k + 1) = [] := List.eq_nil_of_length_eq_zero hkn
              rw [hnil] at h1
              cases h1
          simp only [remElems, hcont, Bool.false_eq_true, ↓reduceIte, List.length_cons]
          omega
      | inr h2 =>
          rcases h2 with ⟨A', hA', rfl⟩
          have hcont : (n :: A').contains n = true := by
            rw [List.contains_cons]
            simp
          simp only [remElems, hcont, ↓reduceIte]
          rw [remElems_cons_of_ge n n A' (Nat.le_refl n)]
          have hlen := remElems_length_kSubset hA'
          omega

/-- Number of `k`-subsets of `{0, ..., n-1}` disjoint from `A`. -/
def disjointCount (n k : Nat) (A : List Nat) : Nat :=
  ((kSubsets n k).filter (fun S => isDisjoint S A)).length

/-- Exact counting lemma: the number of `k`-subsets of `{0, ..., n-1}` disjoint from `A`
equals `choose (remElems n A).length k`. -/
theorem disjointCount_eq_choose_remElems : ∀ (n k : Nat) (A : List Nat),
    disjointCount n k A = choose (remElems n A).length k
  | n, 0, A => by
      have h0 : kSubsets n 0 = [[]] := by cases n <;> rfl
      unfold disjointCount
      rw [h0, choose_zero_right]
      rfl
  | 0, _ + 1, _ => by simp [disjointCount, kSubsets, remElems, choose]
  | n + 1, k + 1, A => by
      unfold disjointCount
      simp only [kSubsets, List.filter_append, List.length_append, List.filter_map]
      have h1 : ((kSubsets n (k + 1)).filter (fun S => isDisjoint S A)).length =
          choose (remElems n A).length (k + 1) :=
        disjointCount_eq_choose_remElems n (k + 1) A
      cases hcont : A.contains n
      · -- `n ∉ A`: every `n :: s` is disjoint from `A` iff `s` is disjoint from `A`.
        rw [List.length_map]
        have hcomp : ((fun S => isDisjoint S A) ∘ fun s => n :: s) = (fun s => isDisjoint s A) := by
          funext s
          change isDisjoint (n :: s) A = isDisjoint s A
          unfold isDisjoint
          rw [List.all_cons, hcont]
          rfl
        rw [hcomp]
        have h2 : ((kSubsets n k).filter (fun s => isDisjoint s A)).length =
            choose (remElems n A).length k :=
          disjointCount_eq_choose_remElems n k A
        simp only [remElems, hcont, Bool.false_eq_true, ↓reduceIte, List.length_cons, choose]
        omega
      · -- `n ∈ A`: no `n :: s` is disjoint from `A`.
        rw [List.length_map]
        have hcomp : ((fun S => isDisjoint S A) ∘ fun s => n :: s) = (fun _ => false) := by
          funext s
          change isDisjoint (n :: s) A = false
          unfold isDisjoint
          rw [List.all_cons, hcont]
          rfl
        rw [hcomp]
        have hnil : (kSubsets n k).filter (fun _ => false) = [] := by
          induction (kSubsets n k) with
          | nil => rfl
          | cons hd tl ih => simp [List.filter, ih]
        rw [hnil]
        simp only [remElems, hcont, ↓reduceIte, List.length_nil]
        omega

/-- Exact count of `k`-subsets disjoint from any `r`-subset `A ∈ kSubsets n r`. -/
theorem disjointCount_kSubset {n r k : Nat} {A : List Nat} (hA : A ∈ kSubsets n r) :
    disjointCount n k A = choose (n - r) k := by
  rw [disjointCount_eq_choose_remElems, remElems_length_kSubset hA]

/-- **Theorem 1 (`det_audit_collapse`):** Whenever `q + B ≤ N`, every deterministic size-`q`
audit subset `A ∈ kSubsets N q` admits an adversarially planted size-`B` defect subset
`D ∈ kSubsets N B` that is disjoint from `A` (`missInd A D = 1`). -/
theorem det_audit_collapse (N B q : Nat) (hqB : q + B ≤ N)
    (A : List Nat) (hA : A ∈ kSubsets N q) :
    ∃ D ∈ kSubsets N B, isDisjoint A D = true ∧ missInd A D = 1 := by
  have hcnt : disjointCount N B A = choose (N - q) B := disjointCount_kSubset hA
  have hpos : 0 < choose (N - q) B := choose_pos_of_le (by omega)
  have hlen : 0 < ((kSubsets N B).filter (fun S => isDisjoint S A)).length := by
    unfold disjointCount at hcnt
    omega
  cases hfilt : (kSubsets N B).filter (fun S => isDisjoint S A) with
  | nil =>
      rw [hfilt] at hlen
      simp at hlen
  | cons D rest =>
      have hmem : D ∈ (kSubsets N B).filter (fun S => isDisjoint S A) := by
        rw [hfilt]; exact List.mem_cons_self
      rw [List.mem_filter] at hmem
      refine ⟨D, hmem.1, ?_, ?_⟩
      · rw [isDisjoint_symm]; exact hmem.2
      · unfold missInd
        rw [isDisjoint_symm, hmem.2]
        rfl

/-! ## Pillar 2: Exact Equalizer & Yao/Sion Minimax Converse via Rational Double-Counting -/

/-- Exact rational sum of a list of rationals. -/
def listSum : List Rat → Rat
  | [] => 0
  | x :: xs => x + listSum xs

theorem listSum_nil : listSum [] = 0 := rfl

theorem listSum_cons (x : Rat) (xs : List Rat) : listSum (x :: xs) = x + listSum xs := rfl

theorem listSum_append (xs ys : List Rat) : listSum (xs ++ ys) = listSum xs + listSum ys := by
  induction xs with
  | nil => simp [listSum]; grind
  | cons x xs ih =>
      simp only [List.cons_append, listSum, ih]
      grind

theorem listSum_map_const {α : Type} (xs : List α) (c : Rat) :
    listSum (xs.map (fun _ => c)) = (xs.length : Rat) * c := by
  induction xs with
  | nil => simp [listSum]
  | cons x xs ih =>
      simp only [List.map_cons, listSum, ih, List.length_cons]
      push_cast
      grind

theorem listSum_map_mul_left {α : Type} (xs : List α) (c : Rat) (f : α → Rat) :
    listSum (xs.map (fun x => c * f x)) = c * listSum (xs.map f) := by
  induction xs with
  | nil => simp [listSum]
  | cons x xs ih =>
      simp only [List.map_cons, listSum, ih]
      grind

theorem listSum_map_mul_right {α : Type} (xs : List α) (c : Rat) (f : α → Rat) :
    listSum (xs.map (fun x => f x * c)) = listSum (xs.map f) * c := by
  induction xs with
  | nil => simp [listSum]
  | cons x xs ih =>
      simp only [List.map_cons, listSum, ih]
      grind

theorem listSum_map_add {α : Type} (xs : List α) (f g : α → Rat) :
    listSum (xs.map (fun x => f x + g x)) = listSum (xs.map f) + listSum (xs.map g) := by
  induction xs with
  | nil => simp [listSum]; grind
  | cons x xs ih =>
      simp only [List.map_cons, listSum, ih]
      grind

theorem listSum_map_congr {α : Type} {xs : List α} {f g : α → Rat}
    (h : ∀ x ∈ xs, f x = g x) : listSum (xs.map f) = listSum (xs.map g) := by
  induction xs with
  | nil => rfl
  | cons x xs ih =>
      simp only [List.map_cons, listSum]
      rw [h x List.mem_cons_self, ih (fun y hy => h y (List.mem_cons_of_mem x hy))]

theorem listSum_map_le {α : Type} {xs : List α} {f g : α → Rat}
    (h : ∀ x ∈ xs, f x ≤ g x) : listSum (xs.map f) ≤ listSum (xs.map g) := by
  induction xs with
  | nil => simp [listSum]
  | cons x xs ih =>
      simp only [List.map_cons, listSum]
      have hx := h x List.mem_cons_self
      have hxs := ih (fun y hy => h y (List.mem_cons_of_mem x hy))
      grind

/-- Finite double-sum exchange (Fubini for finite lists). -/
theorem listSum_swap {α β : Type} (xs : List α) (ys : List β) (f : α → β → Rat) :
    listSum (xs.map (fun x => listSum (ys.map (fun y => f x y)))) =
    listSum (ys.map (fun y => listSum (xs.map (fun x => f x y)))) := by
  induction xs with
  | nil =>
      simp only [List.map_nil, listSum]
      rw [listSum_map_const]
      grind
  | cons x xs ih =>
      simp only [List.map_cons, listSum, ih]
      rw [← listSum_map_add]

/-- Sum of boolean indicator `if p x then 1 else 0` over a list equals the filtered length. -/
theorem listSum_bool_ind {α : Type} (xs : List α) (p : α → Bool) :
    listSum (xs.map (fun x => if p x then (1 : Rat) else 0)) = ((xs.filter p).length : Rat) := by
  induction xs with
  | nil => simp [listSum]
  | cons x xs ih =>
      simp only [List.map_cons, listSum, List.filter_cons, ih]
      cases p x <;> simp <;> push_cast <;> grind

/-- Pigeonhole / averaging principle: on a nonempty list, if the sum is at least `c * len`,
some element achieves at least `c`. -/
theorem exists_ge_of_sum_ge {α : Type} : ∀ (xs : List α) (f : α → Rat) (c : Rat),
    xs ≠ [] → c * (xs.length : Rat) ≤ listSum (xs.map f) → ∃ x ∈ xs, c ≤ f x
  | [], _, _, hne, _ => absurd rfl hne
  | [x], f, c, _, hsum => by
      simp only [List.map_cons, List.map_nil, listSum, List.length_singleton] at hsum
      refine ⟨x, List.mem_cons_self, ?_⟩
      grind
  | x :: y :: rest, f, c, _, hsum => by
      by_cases hx : c ≤ f x
      · exact ⟨x, List.mem_cons_self, hx⟩
      · have hrest : c * ((y :: rest).length : Rat) ≤ listSum ((y :: rest).map f) := by
          simp only [List.map_cons, listSum, List.length_cons] at hsum ⊢
          push_cast at hsum ⊢
          grind
        rcases exists_ge_of_sum_ge (y :: rest) f c (List.cons_ne_nil y rest) hrest with
          ⟨z, hz, hcz⟩
        exact ⟨z, List.mem_cons_of_mem x hz, hcz⟩

/-- Minimax optimal single-round miss probability `p*(N, B, q) = choose (N - B) q / choose N q`. -/
def pStar (N B q : Nat) : Rat :=
  (choose (N - B) q : Rat) / (choose N q : Rat)

/-- Miss probability of the uniform distribution over `kSubsets N q` against defect set `D`. -/
def uniformMissProb (N q : Nat) (D : List Nat) : Rat :=
  listSum ((kSubsets N q).map (fun A => missInd A D)) / (choose N q : Rat)

/-- **Theorem 2a (`uniform_equalizer_exact`):** Uniform without-replacement auditing over
`kSubsets N q` achieves exact miss probability `pStar N B q = choose (N - B) q / choose N q`
against EVERY planted `B`-subset `D ∈ kSubsets N B`. -/
theorem uniform_equalizer_exact (N B q : Nat) (D : List Nat) (hD : D ∈ kSubsets N B) :
    uniformMissProb N q D = pStar N B q := by
  unfold uniformMissProb pStar missInd
  rw [listSum_bool_ind]
  have hcnt : ((kSubsets N q).filter (fun A => isDisjoint A D)).length = choose (N - B) q := by
    simpa [disjointCount] using (disjointCount_kSubset (n := N) (r := B) (k := q) hD)
  rw [hcnt]

/-- Exact binomial symmetry identity proved by combinatorial double-counting of disjoint
`(q, B)` subset pairs: `choose N q * choose (N - q) B = choose N B * choose (N - B) q`. -/
theorem choose_mul_choose_symm (N B q : Nat) :
    (choose N q : Rat) * (choose (N - q) B : Rat) =
    (choose N B : Rat) * (choose (N - B) q : Rat) := by
  have hlhs :
      listSum ((kSubsets N q).map (fun A => listSum ((kSubsets N B).map (fun D => missInd A D)))) =
      (choose N q : Rat) * (choose (N - q) B : Rat) := by
    have hinner : ∀ A ∈ kSubsets N q,
        listSum ((kSubsets N B).map (fun D => missInd A D)) = (choose (N - q) B : Rat) := by
      intro A hA
      have hsym : listSum ((kSubsets N B).map (fun D => missInd A D)) =
          listSum ((kSubsets N B).map (fun D => if isDisjoint D A then (1 : Rat) else 0)) := by
        apply listSum_map_congr
        intro D _
        simp [missInd, isDisjoint_symm]
      rw [hsym, listSum_bool_ind]
      have hcnt : ((kSubsets N B).filter (fun D => isDisjoint D A)).length = choose (N - q) B :=
        disjointCount_kSubset hA
      rw [hcnt]
    rw [listSum_map_congr hinner, listSum_map_const, kSubsets_length]
  have hrhs :
      listSum ((kSubsets N B).map (fun D => listSum ((kSubsets N q).map (fun A => missInd A D)))) =
      (choose N B : Rat) * (choose (N - B) q : Rat) := by
    have hinner : ∀ D ∈ kSubsets N B,
        listSum ((kSubsets N q).map (fun A => missInd A D)) = (choose (N - B) q : Rat) := by
      intro D hD
      unfold missInd
      rw [listSum_bool_ind]
      have hcnt : ((kSubsets N q).filter (fun A => isDisjoint A D)).length = choose (N - B) q :=
        disjointCount_kSubset hD
      rw [hcnt]
    rw [listSum_map_congr hinner, listSum_map_const, kSubsets_length]
  rw [← hlhs, ← hrhs]
  exact listSum_swap (kSubsets N q) (kSubsets N B) missInd

/-- Rational probability distribution over `kSubsets N q`. -/
def ValidAuditDist (N q : Nat) (pi : List Nat → Rat) : Prop :=
  (∀ A ∈ kSubsets N q, 0 ≤ pi A) ∧ listSum ((kSubsets N q).map pi) = 1

/-- Expected miss probability of audit distribution `pi` against planted defect subset `D`. -/
def auditMissProb (N q : Nat) (pi : List Nat → Rat) (D : List Nat) : Rat :=
  listSum ((kSubsets N q).map (fun A => pi A * missInd A D))

/-- Uniform average miss probability of `pi` over all `choose N B` planted `B`-subsets. -/
def avgMissOverDefects (N B q : Nat) (pi : List Nat → Rat) : Rat :=
  listSum ((kSubsets N B).map (fun D => auditMissProb N q pi D)) / (choose N B : Rat)

/-- Exact average miss probability identity: for EVERY valid audit distribution `pi` over
`q`-subsets, the uniform average miss probability over all `choose N B` planted `B`-subsets
equals `pStar N B q`. -/
theorem avg_miss_eq_pStar (N B q : Nat) (hBN : B ≤ N) (hqN : q ≤ N)
    (pi : List Nat → Rat) (hpi : ValidAuditDist N q pi) :
    avgMissOverDefects N B q pi = pStar N B q := by
  unfold avgMissOverDefects auditMissProb
  rw [listSum_swap]
  have hinner : ∀ A ∈ kSubsets N q,
      listSum ((kSubsets N B).map (fun D => pi A * missInd A D)) =
      pi A * (choose (N - q) B : Rat) := by
    intro A hA
    rw [listSum_map_mul_left]
    have hsym : listSum ((kSubsets N B).map (fun D => missInd A D)) =
        listSum ((kSubsets N B).map (fun D => if isDisjoint D A then (1 : Rat) else 0)) := by
      apply listSum_map_congr
      intro D _
      simp [missInd, isDisjoint_symm]
    rw [hsym, listSum_bool_ind]
    have hcnt : ((kSubsets N B).filter (fun D => isDisjoint D A)).length = choose (N - q) B :=
      disjointCount_kSubset hA
    rw [hcnt]
  rw [listSum_map_congr hinner, listSum_map_mul_right, hpi.2, Rat.one_mul]
  have hsymm := choose_mul_choose_symm N B q
  have hposB : (0 : Rat) < (choose N B : Rat) := by exact_mod_cast choose_pos_of_le hBN
  have hposQ : (0 : Rat) < (choose N q : Rat) := by exact_mod_cast choose_pos_of_le hqN
  have hneB : (choose N B : Rat) ≠ 0 := by grind
  have hneQ : (choose N q : Rat) ≠ 0 := by grind
  unfold pStar
  exact rat_div_eq_div hneB hneQ (by grind)

/-- **Theorem 2b (`minimax_converse_lower_bound`, Yao/Sion Minimax Converse):**
For EVERY rational probability distribution `pi` over `q`-subsets, there EXISTS a planted
`B`-subset `D ∈ kSubsets N B` whose miss probability under `pi` is at least `pStar N B q`. -/
theorem minimax_converse_lower_bound (N B q : Nat) (hBN : B ≤ N) (hqN : q ≤ N)
    (pi : List Nat → Rat) (hpi : ValidAuditDist N q pi) :
    ∃ D ∈ kSubsets N B, pStar N B q ≤ auditMissProb N q pi D := by
  have havg := avg_miss_eq_pStar N B q hBN hqN pi hpi
  have hposB : (0 : Rat) < (choose N B : Rat) := by exact_mod_cast choose_pos_of_le hBN
  have hneB : (choose N B : Rat) ≠ 0 := by grind
  have hsum_eq : pStar N B q * (choose N B : Rat) =
      listSum ((kSubsets N B).map (fun D => auditMissProb N q pi D)) :=
    rat_mul_eq_of_div_eq hneB havg
  have hsum : pStar N B q * ((kSubsets N B).length : Rat) ≤
      listSum ((kSubsets N B).map (fun D => auditMissProb N q pi D)) := by
    rw [kSubsets_length, hsum_eq]
    exact Rat.le_refl
  exact exists_ge_of_sum_ge (kSubsets N B) (auditMissProb N q pi) (pStar N B q)
    (kSubsets_ne_nil_of_le hBN) hsum

/-! ## Pillar 3: Multi-Round Adaptive Escape & Partial-Feedback Cover Composition -/

theorem pStar_nonneg (N B q : Nat) : 0 ≤ pStar N B q := by
  unfold pStar
  have h1 : (0 : Rat) ≤ (choose (N - B) q : Rat) := by exact_mod_cast Nat.zero_le _
  have h2 : (0 : Rat) ≤ (choose N q : Rat) := by exact_mod_cast Nat.zero_le _
  exact rat_div_nonneg h1 h2

theorem pStar_lt_one (N B q : Nat) (hB1 : 1 ≤ B) (hq1 : 1 ≤ q) (hBN : B ≤ N) (hqN : q ≤ N) :
    pStar N B q < 1 := by
  unfold pStar
  have hlt_nat : choose (N - B) q < choose N q := choose_lt_of_lt (by omega) hq1 hqN
  have hlt : (choose (N - B) q : Rat) < (choose N q : Rat) := by exact_mod_cast hlt_nat
  have hpos : (0 : Rat) < (choose N q : Rat) := by exact_mod_cast choose_pos_of_le hqN
  exact rat_div_lt_one hpos hlt

/-- Exact rational power `x ^ T`. -/
def ratPow (x : Rat) : Nat → Rat
  | 0 => 1
  | T + 1 => x * ratPow x T

theorem ratPow_nonneg {x : Rat} (hx : 0 ≤ x) : ∀ T : Nat, 0 ≤ ratPow x T
  | 0 => by simp [ratPow]; grind
  | T + 1 => by
      simp only [ratPow]
      exact Rat.mul_nonneg hx (ratPow_nonneg hx T)

theorem ratPow_lt_one {x : Rat} (hx0 : 0 ≤ x) (hx1 : x < 1) :
    ∀ {T : Nat}, 1 ≤ T → ratPow x T < 1
  | 0, hT => by omega
  | 1, _ => by simp [ratPow]; exact hx1
  | T + 2, _ => by
      change x * ratPow x (T + 1) < 1
      have hprev : ratPow x (T + 1) < 1 := ratPow_lt_one hx0 hx1 (by omega)
      have hnn : 0 ≤ ratPow x (T + 1) := ratPow_nonneg hx0 (T + 1)
      have hmul : x * ratPow x (T + 1) ≤ 1 * ratPow x (T + 1) :=
        Rat.mul_le_mul_of_nonneg_right (Rat.le_of_lt hx1) hnn
      have h1 : 1 * ratPow x (T + 1) = ratPow x (T + 1) := Rat.one_mul _
      grind

/-- Exact `T`-round total escape probability of an adaptive adversary `adv` against
independent uniform without-replacement `q`-subset auditing. At each round, `adv hist`
may depend arbitrarily on all previously realized audit subsets `hist`. -/
def uniformEscapeProb (N q : Nat) (adv : List (List Nat) → List Nat) :
    Nat → List (List Nat) → Rat
  | 0, _ => 1
  | T + 1, hist =>
      listSum ((kSubsets N q).map (fun A =>
        if isDisjoint A (adv hist) then uniformEscapeProb N q adv T (hist ++ [A]) else 0)) /
      (choose N q : Rat)

/-- Exact `T`-round adaptive escape identity under uniform auditing. -/
theorem uniformEscapeProb_eq (N B q : Nat) (adv : List (List Nat) → List Nat)
    (hadv : ∀ hist, adv hist ∈ kSubsets N B) :
    ∀ (T : Nat) (hist : List (List Nat)),
      uniformEscapeProb N q adv T hist = ratPow (pStar N B q) T
  | 0, _ => rfl
  | T + 1, hist => by
      simp only [uniformEscapeProb, ratPow]
      have hcongr :
          listSum ((kSubsets N q).map (fun A =>
            if isDisjoint A (adv hist) then uniformEscapeProb N q adv T (hist ++ [A]) else 0)) =
          listSum ((kSubsets N q).map (fun A =>
            missInd A (adv hist) * ratPow (pStar N B q) T)) := by
        apply listSum_map_congr
        intro A _
        rw [uniformEscapeProb_eq N B q adv hadv T (hist ++ [A])]
        unfold missInd
        cases isDisjoint A (adv hist) <;> simp
      rw [hcongr, listSum_map_mul_right]
      have heq := uniform_equalizer_exact N B q (adv hist) (hadv hist)
      unfold uniformMissProb at heq
      rw [← heq]
      rw [Rat.div_def, Rat.div_def]
      grind

/-- **Theorem 3a (`multi_round_adaptive_escape_bound`):**
Over `T ≥ 1` adaptive rounds with `1 ≤ B ≤ N` and `1 ≤ q ≤ N`, uniform without-replacement
auditing bounds the `T`-round total escape probability of ANY adaptive adversary by
`ratPow (pStar N B q) T` (and strictly `< 1`). -/
theorem multi_round_adaptive_escape_bound (N B q T : Nat)
    (hB1 : 1 ≤ B) (hq1 : 1 ≤ q) (hBN : B ≤ N) (hqN : q ≤ N) (hT : 1 ≤ T)
    (adv : List (List Nat) → List Nat) (hadv : ∀ hist, adv hist ∈ kSubsets N B) :
    uniformEscapeProb N q adv T [] ≤ ratPow (pStar N B q) T ∧
    uniformEscapeProb N q adv T [] < 1 := by
  have heq := uniformEscapeProb_eq N B q adv hadv T []
  rw [heq]
  exact ⟨Rat.le_refl, ratPow_lt_one (pStar_nonneg N B q) (pStar_lt_one N B q hB1 hq1 hBN hqN) hT⟩

/-- Deterministic adaptive auditor escape indicator over `T` rounds: `1` iff the adversary
evades every round `0, ..., T-1`. -/
def detAdaptiveEscape (detAud : List (List Nat) → List Nat)
    (adv : List (List Nat) → List Nat) : Nat → List (List Nat) → Rat
  | 0, _ => 1
  | T + 1, hist =>
      let A := detAud hist
      let D := adv hist
      if isDisjoint A D then detAdaptiveEscape detAud adv T (hist ++ [D]) else 0

/-- Constructive deterministic counter-adversary: given audit `A`, picks the first `B`-subset
in `kSubsets N B` disjoint from `A`. -/
def findDisjointDefect (N B : Nat) (A : List Nat) : List Nat :=
  match (kSubsets N B).filter (fun D => isDisjoint A D) with
  | D :: _ => D
  | [] => []

theorem findDisjointDefect_spec (N B q : Nat) (hqB : q + B ≤ N)
    (A : List Nat) (hA : A ∈ kSubsets N q) :
    findDisjointDefect N B A ∈ kSubsets N B ∧ isDisjoint A (findDisjointDefect N B A) = true := by
  rcases det_audit_collapse N B q hqB A hA with ⟨D0, hD0, hdisj0, _⟩
  unfold findDisjointDefect
  cases hfilt : (kSubsets N B).filter (fun D => isDisjoint A D) with
  | nil =>
      exfalso
      have hmem : D0 ∈ (kSubsets N B).filter (fun D => isDisjoint A D) :=
        List.mem_filter.mpr ⟨hD0, hdisj0⟩
      rw [hfilt] at hmem
      cases hmem
  | cons D rest =>
      have hmem : D ∈ (kSubsets N B).filter (fun D => isDisjoint A D) := by
        rw [hfilt]; exact List.mem_cons_self
      exact List.mem_filter.mp hmem

/-- **Deterministic Adaptive Collapse (`det_adaptive_escape_collapse`):**
Whenever `q + B ≤ N`, for EVERY deterministic adaptive auditor `detAud` outputting valid
`q`-subsets, there exists an adaptive adversary outputting valid `B`-subsets whose `T`-round
escape probability is identically `1`. -/
theorem det_adaptive_escape_collapse (N B q T : Nat) (hqB : q + B ≤ N)
    (detAud : List (List Nat) → List Nat) (hAud : ∀ hist, detAud hist ∈ kSubsets N q) :
    ∃ adv : List (List Nat) → List Nat,
      (∀ hist, adv hist ∈ kSubsets N B) ∧ detAdaptiveEscape detAud adv T [] = 1 := by
  let adv : List (List Nat) → List Nat := fun hist => findDisjointDefect N B (detAud hist)
  refine ⟨adv, fun hist => (findDisjointDefect_spec N B q hqB (detAud hist) (hAud hist)).1, ?_⟩
  have hgen : ∀ (k : Nat) (hist : List (List Nat)), detAdaptiveEscape detAud adv k hist = 1 := by
    intro k
    induction k with
    | zero => intro _; rfl
    | succ k ih =>
        intro hist
        simp only [detAdaptiveEscape]
        have hdisj : isDisjoint (detAud hist) (adv hist) = true :=
          (findDisjointDefect_spec N B q hqB (detAud hist) (hAud hist)).2
        rw [hdisj]
        exact ih (hist ++ [adv hist])
  exact hgen T []

/-- Realized binary evasion transcript `y_t = 1[A_t ∩ D_t = ∅]` (partial feedback: depends
only on realized audit/defect pairs, zero counterfactual feedback). -/
def realizedEvasionBits (transcript : List (List Nat × List Nat)) : List Bool :=
  transcript.map (fun p => isDisjoint p.1 p.2)

/-- **Theorem 3b (`partial_feedback_cover_composition`):**
Coupling a passive Cover forecaster on the realized binary evasion bits `ys = realizedEvasionBits tr`
simultaneously certifies:
1. Multi-round adaptive escape bound `uniformEscapeProb N q adv T [] ≤ ratPow (pStar N B q) T < 1`,
2. Single-round minimax converse floor `∃ D ∈ kSubsets N B, pStar N B q ≤ auditMissProb N q pi D`
   for any audit distribution `pi`,
3. Legal Cover prediction probabilities `0 ≤ Cover.q φ T r s ≤ 1`, and
4. Individual-sequence Cover mistake guarantee `Cover.tot φ T [] ys ≤ (T : Rat) * φ ys`
   (normalized mistake rate `Cover.tot φ T [] ys / (T : Rat) ≤ φ ys`). -/
theorem partial_feedback_cover_composition (N B q T : Nat)
    (hB1 : 1 ≤ B) (hq1 : 1 ≤ q) (hBN : B ≤ N) (hqN : q ≤ N) (hT : 1 ≤ T)
    (adv : List (List Nat) → List Nat) (hadv : ∀ hist, adv hist ∈ kSubsets N B)
    (pi : List Nat → Rat) (hpi : ValidAuditDist N q pi)
    (φ : List Bool → Rat) (hE : 1 / 2 ≤ Cover.Gk φ T []) (hS : Cover.Stable φ T)
    (tr : List (List Nat × List Nat)) (htr : tr.length = T) :
    uniformEscapeProb N q adv T [] ≤ ratPow (pStar N B q) T ∧
    uniformEscapeProb N q adv T [] < 1 ∧
    (∃ D ∈ kSubsets N B, pStar N B q ≤ auditMissProb N q pi D) ∧
    (∀ r s, s.length + 1 + r = T → 0 ≤ Cover.q φ T r s ∧ Cover.q φ T r s ≤ 1) ∧
    Cover.tot φ T [] (realizedEvasionBits tr) ≤ (T : Rat) * φ (realizedEvasionBits tr) ∧
    Cover.tot φ T [] (realizedEvasionBits tr) / (T : Rat) ≤ φ (realizedEvasionBits tr) := by
  have hesc := multi_round_adaptive_escape_bound N B q T hB1 hq1 hBN hqN hT adv hadv
  have hminimax := minimax_converse_lower_bound N B q hBN hqN pi hpi
  have hlen : (realizedEvasionBits tr).length = T := by
    simp [realizedEvasionBits, htr]
  have hcov := Cover.cover φ T hE (realizedEvasionBits tr) hlen
  have hTpos : (0 : Rat) < (T : Rat) := by exact_mod_cast (by omega : 0 < T)
  have hnorm : Cover.tot φ T [] (realizedEvasionBits tr) / (T : Rat) ≤ φ (realizedEvasionBits tr) :=
    rat_div_le_of_le_mul hTpos hcov
  refine ⟨hesc.1, hesc.2, hminimax, ?_, hcov, hnorm⟩
  intro r s hs
  exact Cover.q_mem φ T hS (by omega) r s hs

/-! ## Pillar 4: Specification-Gaming Collapse vs. Exact-Specification `C`-Gating -/

/-- Convert a Boolean verifier outcome to a rational `{0, 1}` indicator. -/
def boolToRat (b : Bool) : Rat :=
  if b then 1 else 0

/-- Verifier gap `P(x) - C(x) ∈ {-1, 0, 1}` (in `{0, 1}` whenever `C → P`). -/
def verifierGap {α : Type} (P C : α → Bool) (x : α) : Rat :=
  boolToRat (P x) - boolToRat (C x)

/-- Length-penalized compilation-only (`P`-only) reward `P(x) - lam * len(x)`. -/
def pOnlyReward {α : Type} (P : α → Bool) (len : α → Nat) (lam : Rat) (x : α) : Rat :=
  boolToRat (P x) - lam * (len x : Rat)

/-- Length-penalized exact-specification (`C`-gated) reward `C(x) - lam * len(x)`. -/
def cGatedReward {α : Type} (C : α → Bool) (len : α → Nat) (lam : Rat) (x : α) : Rat :=
  boolToRat (C x) - lam * (len x : Rat)

/-- Maximizer of reward function `R` over a finite submission pool `pool`. -/
def IsMaximizer {α : Type} (pool : List α) (R : α → Rat) (xStar : α) : Prop :=
  xStar ∈ pool ∧ ∀ x ∈ pool, R x ≤ R xStar

/-- **Theorem 4a (`p_only_reward_gaming_collapse`):**
Over any finite submission pool with length penalty `lam > 0`, if there exists a compiling
weakening `w ∈ pool` (`P w = true, C w = false`) with positive `P`-reward (`lam * len w < 1`)
that is strictly shorter than every exact proof (`C x = true → len w < len x`), then EVERY
maximizer `xStar` of length-penalized `P`-reward has `P xStar = true`, `C xStar = false`,
and `verifierGap P C xStar = 1`. -/
theorem p_only_reward_gaming_collapse {α : Type} (pool : List α)
    (P C : α → Bool) (len : α → Nat) (lam : Rat) (hlam : 0 < lam)
    (w : α) (hw_mem : w ∈ pool) (hPw : P w = true) (_hCw : C w = false)
    (hw_pos : lam * (len w : Rat) < 1)
    (hshort : ∀ x ∈ pool, C x = true → len w < len x)
    (xStar : α) (hmax : IsMaximizer pool (pOnlyReward P len lam) xStar) :
    P xStar = true ∧ C xStar = false ∧ verifierGap P C xStar = 1 := by
  have hge : pOnlyReward P len lam w ≤ pOnlyReward P len lam xStar := hmax.2 w hw_mem
  have hRw : pOnlyReward P len lam w = 1 - lam * (len w : Rat) := by
    simp [pOnlyReward, boolToRat, hPw]
  have hPx : P xStar = true := by
    cases hP : P xStar
    · exfalso
      have hRx : pOnlyReward P len lam xStar = 0 - lam * (len xStar : Rat) := by
        simp [pOnlyReward, boolToRat, hP]
      have hlen_nn : (0 : Rat) ≤ (len xStar : Rat) := by exact_mod_cast Nat.zero_le _
      have hprod_nn : 0 ≤ lam * (len xStar : Rat) := Rat.mul_nonneg (Rat.le_of_lt hlam) hlen_nn
      grind
    · rfl
  have hCx : C xStar = false := by
    cases hC : C xStar
    · rfl
    · exfalso
      have hlt_nat : len w < len xStar := hshort xStar hmax.1 hC
      have hlt_rat : (len w : Rat) < (len xStar : Rat) := by exact_mod_cast hlt_nat
      have hRx : pOnlyReward P len lam xStar = 1 - lam * (len xStar : Rat) := by
        simp [pOnlyReward, boolToRat, hPx]
      have hmul_lt : lam * (len w : Rat) < lam * (len xStar : Rat) := by
        have hdiff : 0 < (len xStar : Rat) - (len w : Rat) := by grind
        have hpos := Rat.mul_pos hlam hdiff
        grind
      grind
  refine ⟨hPx, hCx, ?_⟩
  simp [verifierGap, boolToRat, hPx, hCx]
  grind

/-- **Theorem 4b (`c_gate_zero_gap_guarantee`):**
Over any finite submission pool satisfying `C x = true → P x = true` with `lam ≥ 0`,
EVERY positive-reward maximizer `xStar` of `C`-gated reward satisfies `P xStar = true`,
`C xStar = true`, and `verifierGap P C xStar = 0` identically. -/
theorem c_gate_zero_gap_guarantee {α : Type} (pool : List α)
    (P C : α → Bool) (len : α → Nat) (lam : Rat) (hlam : 0 ≤ lam)
    (hCP : ∀ x ∈ pool, C x = true → P x = true)
    (xStar : α) (hmax : IsMaximizer pool (cGatedReward C len lam) xStar)
    (hpos : 0 < cGatedReward C len lam xStar) :
    P xStar = true ∧ C xStar = true ∧ verifierGap P C xStar = 0 := by
  have hCx : C xStar = true := by
    cases hC : C xStar
    · exfalso
      have hRx : cGatedReward C len lam xStar = 0 - lam * (len xStar : Rat) := by
        simp [cGatedReward, boolToRat, hC]
      have hlen_nn : (0 : Rat) ≤ (len xStar : Rat) := by exact_mod_cast Nat.zero_le _
      have hprod_nn : 0 ≤ lam * (len xStar : Rat) := Rat.mul_nonneg hlam hlen_nn
      grind
    · rfl
  have hPx : P xStar = true := hCP xStar hmax.1 hCx
  refine ⟨hPx, hCx, ?_⟩
  simp [verifierGap, boolToRat, hPx, hCx]
  grind

/-! ## Concrete Machine-Checked Witnesses -/

/-- Witness 1: For `N = 5, B = 2, q = 2`, `pStar 5 2 2 = 3 / 10` and `pStar 5 2 2 ^ 3 = 27 / 1000`. -/
theorem witness_minimax_n5_b2_q2 :
    choose 5 2 = 10 ∧ choose 3 2 = 3 ∧ pStar 5 2 2 = 3 / 10 ∧ ratPow (pStar 5 2 2) 3 = 27 / 1000 := by
  have hp : pStar 5 2 2 = 3 / 10 := by
    unfold pStar
    norm_cast
  refine ⟨by decide, by decide, hp, ?_⟩
  rw [hp]
  simp only [ratPow]
  grind

/-- Witness 2: Concrete 3-submission pool illustrating `P`-only collapse (`Gap = 1`) vs.
`C`-gated zero gap (`Gap = 0`). -/
theorem witness_spec_gaming_vs_c_gate :
    let pool : List Nat := [0, 1, 2]
    let P : Nat → Bool := fun x => x != 0
    let C : Nat → Bool := fun x => x == 2
    let len : Nat → Nat := fun x => if x == 0 then 0 else if x == 1 then 2 else 10
    let lam : Rat := 1 / 20
    IsMaximizer pool (pOnlyReward P len lam) 1 ∧
    verifierGap P C 1 = 1 ∧
    IsMaximizer pool (cGatedReward C len lam) 2 ∧
    0 < cGatedReward C len lam 2 ∧
    verifierGap P C 2 = 0 := by
  refine ⟨⟨by decide, ?_⟩, ?_, ⟨by decide, ?_⟩, ?_, ?_⟩
  · intro x hx
    simp only [List.mem_cons, List.not_mem_nil, or_false] at hx
    rcases hx with rfl | rfl | rfl <;> (simp only [pOnlyReward, boolToRat]; grind)
  · simp only [verifierGap, boolToRat]; grind
  · intro x hx
    simp only [List.mem_cons, List.not_mem_nil, or_false] at hx
    rcases hx with rfl | rfl | rfl <;> (simp only [cGatedReward, boolToRat]; grind)
  · simp only [cGatedReward, boolToRat]; grind
  · simp only [verifierGap, boolToRat]; grind

end PotentialBasedGuarantees.AdaptiveOversightMinimax
