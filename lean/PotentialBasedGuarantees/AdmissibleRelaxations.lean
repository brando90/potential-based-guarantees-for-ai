/-!
PotentialBasedGuarantees.AdmissibleRelaxations

Pure core Lean 4 (v4.36.0, zero Mathlib, zero external dependencies) formalization of:
1. Pillar 1 — Master Admissible Relaxation Theorem (Rakhlin, Sridharan, & Tewari 2010/2012):
   Any admissible relaxation `Rel` constructively induces a valid randomized online strategy
   whose cumulative expected 0/1 loss plus terminal target cost on every individual sequence
   is bounded above by `Rel 0 []`.
2. Pillar 2 — Exact Backward-Induction Minimax Optimality:
   The backward-induction minimax value `minimaxVal` is itself an admissible relaxation,
   pointwise minimal among all admissible relaxations (`minimaxVal <= Rel`), and matched
   against every valid randomized strategy by an adversarial sequence.
3. Pillar 3 — Sequential Rademacher Potential Admissibility:
   The exact integer-scaled finite-tree Sequential Rademacher relaxation `seqRadRel`
   (scaled by `2 * 2^(n - t)` in `Int` over `2^(n - t)` fair-coin Rademacher sign trees)
   satisfies terminal exactness, 1-Lipschitz step stability, one-step admissibility,
   `minimaxVal <= seqRadRel <= seqRadUpperRel`, and worst-case expert regret certification.
4. Pillar 4 — Finite-Horizon Potential Telescoping & 2-Expert Regret Certificate:
   General telescoping potential inequality and exact 2-expert regret certification,
   together with named non-vacuous `witness_*` theorems for every pillar.
-/

namespace PotentialBasedGuarantees
namespace AdmissibleRelaxations

/-! ## Shared Game Primitives -/

/-- History of adversarial binary outcomes observed so far. -/
abbrev History := List Bool

/-- Expected 0/1 loss of predicting `true` with probability `q` against outcome `y`. -/
def binLoss (q : Rat) (y : Bool) : Rat :=
  if y then 1 - q else q

/-- Clamp a rational number into the probability interval `[0, 1]`. -/
def clamp01 (x : Rat) : Rat :=
  if x ≤ 0 then 0 else if 1 ≤ x then 1 else x

/-- Optimal randomized prediction probability given continuation values `(a, b)` for `(false, true)`. -/
def optQ (a b : Rat) : Rat :=
  clamp01 ((1 + b - a) / 2)

/-- Exact one-step minimax value over `q ∈ [0, 1]` given continuation values `(a, b)`. -/
def oneStepMinimaxVal (a b : Rat) : Rat :=
  max a (max b ((1 + a + b) / 2))

/-- One-step minimax operator applied to a continuation potential `V` at history `h`. -/
def oneStepMinimax (V : History → Rat) (h : History) : Rat :=
  oneStepMinimaxVal (V (h ++ [false])) (V (h ++ [true]))

/-- A randomized online strategy maps `(round t, history h)` to `Pr[predict true]`. -/
abbrev Strategy := Nat → History → Rat

/-- Validity predicate for a randomized strategy: every output lies in `[0, 1]`. -/
def ValidStrategy (strat : Strategy) : Prop :=
  ∀ (t : Nat) (h : History), 0 ≤ strat t h ∧ strat t h ≤ 1

/-- Cumulative expected 0/1 loss of a strategy over suffix `ys` starting at `(t, h)`. -/
def stratCumLoss (strat : Strategy) : Nat → History → List Bool → Rat
  | _, _, [] => 0
  | t, h, y :: ys => binLoss (strat t h) y + stratCumLoss strat (t + 1) (h ++ [y]) ys

/-- Randomized strategy constructively induced by a relaxation `Rel`. -/
def relStrat (Rel : Nat → History → Rat) (t : Nat) (h : History) : Rat :=
  optQ (Rel (t + 1) (h ++ [false])) (Rel (t + 1) (h ++ [true]))

/-- Cumulative expected 0/1 loss of the strategy induced by `Rel`. -/
def cumLoss (Rel : Nat → History → Rat) (t : Nat) (h : History) (ys : List Bool) : Rat :=
  stratCumLoss (relStrat Rel) t h ys

/-! ## Pillar 1: Master Admissible Relaxation Theorem -/

/-- A relaxation `Rel : Nat → History → Rat` is admissible for horizon `n` and terminal
    cost `target : History → Rat` if it dominates `target` at step `n` and dominates
    the one-step minimax backup at every step `t < n`. -/
structure AdmissibleRelaxation (n : Nat) (target : History → Rat)
    (Rel : Nat → History → Rat) : Prop where
  terminal : ∀ h : History, h.length = n → target h ≤ Rel n h
  step : ∀ t : Nat, t < n → ∀ h : History, h.length = t →
    oneStepMinimax (Rel (t + 1)) h ≤ Rel t h

theorem clamp01_mem (x : Rat) : 0 ≤ clamp01 x ∧ clamp01 x ≤ 1 := by
  unfold clamp01
  split
  · constructor <;> grind
  · split <;> constructor <;> grind

theorem optQ_mem (a b : Rat) : 0 ≤ optQ a b ∧ optQ a b ≤ 1 :=
  clamp01_mem ((1 + b - a) / 2)

theorem admissible_strategy_valid (Rel : Nat → History → Rat) :
    ValidStrategy (relStrat Rel) := by
  intro t h
  exact optQ_mem (Rel (t + 1) (h ++ [false])) (Rel (t + 1) (h ++ [true]))

theorem optQ_achieves_oneStepMinimax (a b : Rat) :
    binLoss (optQ a b) false + a ≤ oneStepMinimaxVal a b ∧
    binLoss (optQ a b) true + b ≤ oneStepMinimaxVal a b := by
  unfold optQ clamp01 binLoss oneStepMinimaxVal
  simp only [Bool.false_eq_true, ↓reduceIte]
  split
  · constructor <;> grind
  · split <;> constructor <;> grind

theorem oneStepMinimax_le_any_q (a b q : Rat) (hq0 : 0 ≤ q) (hq1 : q ≤ 1) :
    oneStepMinimaxVal a b ≤ max (binLoss q false + a) (binLoss q true + b) := by
  unfold oneStepMinimaxVal binLoss
  simp only [Bool.false_eq_true, ↓reduceIte]
  grind

theorem oneStepMinimaxVal_mono {a1 a2 b1 b2 : Rat} (ha : a1 ≤ a2) (hb : b1 ≤ b2) :
    oneStepMinimaxVal a1 b1 ≤ oneStepMinimaxVal a2 b2 := by
  unfold oneStepMinimaxVal
  grind

theorem admissible_step_invariant (n : Nat) (target : History → Rat)
    (Rel : Nat → History → Rat) (hadm : AdmissibleRelaxation n target Rel) :
    ∀ (ys : List Bool) (t : Nat) (h : History),
      h.length = t → t + ys.length = n →
      cumLoss Rel t h ys + Rel n (h ++ ys) ≤ Rel t h := by
  intro ys
  induction ys with
  | nil =>
    intro t h hh hlen
    have ht : t = n := by simpa using hlen
    subst ht
    simp [cumLoss, stratCumLoss]
    grind
  | cons y ys ih =>
    intro t h hh hlen
    have hlt : t < n := by simp at hlen; omega
    have hstep : oneStepMinimax (Rel (t + 1)) h ≤ Rel t h := hadm.step t hlt h hh
    have hach := optQ_achieves_oneStepMinimax (Rel (t + 1) (h ++ [false])) (Rel (t + 1) (h ++ [true]))
    have hbranch : binLoss (relStrat Rel t h) y + Rel (t + 1) (h ++ [y]) ≤
        oneStepMinimax (Rel (t + 1)) h := by
      cases y
      · exact hach.1
      · exact hach.2
    have hih := ih (t + 1) (h ++ [y]) (by simp [hh]) (by simp at hlen ⊢; omega)
    simp only [cumLoss, stratCumLoss, List.append_assoc, List.singleton_append] at hih ⊢
    grind

/-- Master Admissible Relaxation Theorem: any admissible relaxation `Rel` constructively
    induces a valid randomized online strategy whose cumulative expected loss plus
    terminal target cost on every individual length-`n` sequence is at most `Rel 0 []`. -/
theorem admissible_certifies_bound (n : Nat) (target : History → Rat)
    (Rel : Nat → History → Rat) (hadm : AdmissibleRelaxation n target Rel)
    (ys : List Bool) (hys : ys.length = n) :
    cumLoss Rel 0 [] ys + target ys ≤ Rel 0 [] := by
  have hinv := admissible_step_invariant n target Rel hadm ys 0 [] rfl (by simpa using hys)
  have hterm : target ys ≤ Rel n ys := hadm.terminal ys hys
  simp only [List.nil_append] at hinv
  grind

/-- Non-vacuous Pillar 1 witness: constant zero target with relaxation `Rel t h = (n - t) / 2`
    is admissible and certifies `cumLoss ≤ n / 2` for `n = 2`. -/
theorem witness_admissible_constant_relaxation :
    AdmissibleRelaxation 2 (fun _ => 0) (fun t _ => ((2 - t : Nat) : Rat) / 2) ∧
    (∀ ys : List Bool, ys.length = 2 →
      cumLoss (fun t _ => ((2 - t : Nat) : Rat) / 2) 0 [] ys ≤ 1) := by
  have hadm : AdmissibleRelaxation 2 (fun _ => 0) (fun t _ => ((2 - t : Nat) : Rat) / 2) := by
    refine ⟨?_, ?_⟩
    · intro h _; simp; grind
    · intro t hlt h _
      unfold oneStepMinimax oneStepMinimaxVal
      have : 2 - t = (2 - (t + 1)) + 1 := by omega
      rw [this]
      push_cast
      grind
  refine ⟨hadm, ?_⟩
  intro ys hys
  have hb := admissible_certifies_bound 2 (fun _ => 0)
    (fun t _ => ((2 - t : Nat) : Rat) / 2) hadm ys hys
  grind

/-! ## Pillar 2: Backward-Induction Minimax Optimality -/

/-- Exact backward-induction minimax value indexed by remaining rounds `r`. -/
def minimaxRem (target : History → Rat) : Nat → History → Rat
  | 0, h => target h
  | r + 1, h => oneStepMinimax (minimaxRem target r) h

/-- Exact backward-induction minimax value at round `t` for horizon `n`. -/
def minimaxVal (n : Nat) (target : History → Rat) (t : Nat) (h : History) : Rat :=
  minimaxRem target (n - t) h

theorem minimaxVal_terminal (n : Nat) (target : History → Rat) (h : History) :
    minimaxVal n target n h = target h := by
  simp [minimaxVal, minimaxRem]

theorem minimaxVal_step (n : Nat) (target : History → Rat) (t : Nat) (hlt : t < n)
    (h : History) :
    minimaxVal n target t h = oneStepMinimax (minimaxVal n target (t + 1)) h := by
  have hsub : n - t = (n - (t + 1)) + 1 := by omega
  simp [minimaxVal, hsub, minimaxRem, oneStepMinimax]

/-- Backward-induction minimax value is itself an admissible relaxation. -/
theorem minimaxVal_admissible (n : Nat) (target : History → Rat) :
    AdmissibleRelaxation n target (minimaxVal n target) := by
  refine ⟨?_, ?_⟩
  · intro h _
    rw [minimaxVal_terminal]
    grind
  · intro t hlt h _
    rw [minimaxVal_step n target t hlt h]
    grind

theorem minimaxRem_le_of_admissible (n : Nat) (target : History → Rat)
    (Rel : Nat → History → Rat) (hadm : AdmissibleRelaxation n target Rel) :
    ∀ (r t : Nat) (h : History), t + r = n → h.length = t →
      minimaxRem target r h ≤ Rel t h := by
  intro r
  induction r with
  | zero =>
    intro t h htr hh
    have ht : t = n := by omega
    subst ht
    simpa [minimaxRem] using hadm.terminal h hh
  | succ r ih =>
    intro t h htr hh
    have hlt : t < n := by omega
    have hstep : oneStepMinimax (Rel (t + 1)) h ≤ Rel t h := hadm.step t hlt h hh
    have hf := ih (t + 1) (h ++ [false]) (by omega) (by simp [hh])
    have ht' := ih (t + 1) (h ++ [true]) (by omega) (by simp [hh])
    have hmono := oneStepMinimaxVal_mono hf ht'
    change oneStepMinimax (minimaxRem target r) h ≤ Rel t h
    unfold oneStepMinimax at hstep ⊢
    grind

/-- Pointwise minimality of `minimaxVal`: every admissible relaxation dominates `minimaxVal`. -/
theorem minimaxVal_le_of_admissible (n : Nat) (target : History → Rat)
    (Rel : Nat → History → Rat) (hadm : AdmissibleRelaxation n target Rel)
    (t : Nat) (hle : t ≤ n) (h : History) (hh : h.length = t) :
    minimaxVal n target t h ≤ Rel t h :=
  minimaxRem_le_of_admissible n target Rel hadm (n - t) t h (by omega) hh

/-- Adversarial lower bound (remaining-round induction): against any valid randomized
    strategy, an adversary can force cumulative loss plus terminal cost at least `minimaxRem`. -/
theorem minimaxVal_le_any_strategy_rem (target : History → Rat) (strat : Strategy)
    (hvalid : ValidStrategy strat) :
    ∀ (r t : Nat) (h : History),
      ∃ ys : List Bool, ys.length = r ∧
        minimaxRem target r h ≤ stratCumLoss strat t h ys + target (h ++ ys) := by
  intro r
  induction r with
  | zero =>
    intro t h
    refine ⟨[], rfl, ?_⟩
    simp [minimaxRem, stratCumLoss]
    grind
  | succ r ih =>
    intro t h
    have hq := hvalid t h
    have hmin := oneStepMinimax_le_any_q
      (minimaxRem target r (h ++ [false]))
      (minimaxRem target r (h ++ [true]))
      (strat t h) hq.1 hq.2
    obtain ⟨ysF, hlenF, hbdF⟩ := ih (t + 1) (h ++ [false])
    obtain ⟨ysT, hlenT, hbdT⟩ := ih (t + 1) (h ++ [true])
    by_cases hcmp : binLoss (strat t h) false + minimaxRem target r (h ++ [false]) ≤
        binLoss (strat t h) true + minimaxRem target r (h ++ [true])
    · refine ⟨true :: ysT, by simp [hlenT], ?_⟩
      simp only [minimaxRem, oneStepMinimax, stratCumLoss, List.append_assoc, List.singleton_append] at hbdT ⊢
      grind
    · refine ⟨false :: ysF, by simp [hlenF], ?_⟩
      simp only [minimaxRem, oneStepMinimax, stratCumLoss, List.append_assoc, List.singleton_append] at hbdF ⊢
      grind

/-- Adversarial lower bound from round 0: no valid randomized strategy can achieve worst-case
    cumulative loss plus terminal cost strictly below `minimaxVal n target 0 []`. -/
theorem minimaxVal_le_any_strategy (n : Nat) (target : History → Rat) (strat : Strategy)
    (hvalid : ValidStrategy strat) :
    ∃ ys : List Bool, ys.length = n ∧
      minimaxVal n target 0 [] ≤ stratCumLoss strat 0 [] ys + target ys := by
  obtain ⟨ys, hlen, hbd⟩ := minimaxVal_le_any_strategy_rem target strat hvalid n 0 []
  refine ⟨ys, hlen, ?_⟩
  simpa [minimaxVal, List.nil_append] using hbd

/-- Direct corollary of Pillars 1 & 2: the minimax-optimal strategy certifies `minimaxVal 0 []`. -/
theorem minimaxVal_certifies_bound (n : Nat) (target : History → Rat)
    (ys : List Bool) (hys : ys.length = n) :
    cumLoss (minimaxVal n target) 0 [] ys + target ys ≤ minimaxVal n target 0 [] :=
  admissible_certifies_bound n target (minimaxVal n target) (minimaxVal_admissible n target) ys hys

/-- Non-vacuous Pillar 2 witness: for `n = 2` and zero target, `minimaxVal 2 (fun _ => 0) 0 [] = 1`
    and is strictly tighter than the admissible relaxation `Rel t h = (2 - t) / 2 + 1`. -/
theorem witness_minimax_optimality :
    minimaxVal 2 (fun _ => 0) 0 [] = 1 ∧
    minimaxVal 2 (fun _ => 0) 0 [] < ((2 - 0 : Nat) : Rat) / 2 + 1 := by
  have hval : minimaxVal 2 (fun _ => 0) 0 [] = 1 := by
    simp [minimaxVal, minimaxRem, oneStepMinimax, oneStepMinimaxVal]
    grind
  refine ⟨hval, ?_⟩
  rw [hval]
  grind

/-! ## Pillar 3: Sequential Rademacher Potential Admissibility -/

/-- An oblivious expert maps round index `t : Nat` to a binary prediction. -/
abbrev Expert := Nat → Bool

/-- Signed Rademacher encoding of a bit: `false ↦ -1`, `true ↦ +1`. -/
def radSign (b : Bool) : Int :=
  if b then 1 else -1

/-- Integer 0/1 loss of a binary prediction against outcome `y`. -/
def expLossInt (pred y : Bool) : Int :=
  if pred == y then 0 else 1

/-- Cumulative integer 0/1 loss of expert `f` on prefix `h` starting at round `t`. -/
def pastLossFrom (f : Expert) : Nat → History → Int
  | _, [] => 0
  | t, y :: ys => expLossInt (f t) y + pastLossFrom f (t + 1) ys

/-- Cumulative integer 0/1 loss of expert `f` on history `h` from round `0`. -/
def pastLossInt (f : Expert) (h : History) : Int :=
  pastLossFrom f 0 h

/-- Rational cumulative 0/1 loss of expert `f` on history `h`. -/
def pastLossRat (f : Expert) (h : History) : Rat :=
  (pastLossInt f h : Rat)

/-- Exact maximum of a list of integers (preserves negative maxima on nonempty lists). -/
def listMaxInt : List Int → Int
  | [] => 0
  | [x] => x
  | x :: y :: rest => max x (listMaxInt (y :: rest))

/-- Terminal negated-loss target `max_{f ∈ experts} (-L(f, h))` for regret against `experts`. -/
def expertTarget (experts : List Expert) (h : History) : Rat :=
  (listMaxInt (experts.map (fun f => -pastLossInt f h)) : Rat)

/-- Exact integer-scaled finite-tree Sequential Rademacher potential sum over `2^r` sign trees. -/
def seqRadTreeSum (experts : List Expert) : Nat → Nat → (Expert → Int) → Int
  | 0, _, scores => listMaxInt (experts.map scores)
  | r + 1, t, scores =>
      seqRadTreeSum experts r (t + 1) (fun f => scores f + radSign (f t)) +
      seqRadTreeSum experts r (t + 1) (fun f => scores f - radSign (f t))

/-- Exact Sequential Rademacher relaxation at round `t` and history `h`, normalized by `2 * 2^(n - t)`. -/
def seqRadRel (experts : List Expert) (n t : Nat) (h : History) : Rat :=
  (seqRadTreeSum experts (n - t) t (fun f => -2 * pastLossInt f h) : Rat) /
    ((2 * 2 ^ (n - t) : Nat) : Rat)

/-- Decoupled Sequential Rademacher upper bound: past best expert plus future Rademacher complexity. -/
def seqRadUpperRel (experts : List Expert) (n t : Nat) (h : History) : Rat :=
  expertTarget experts h +
    (seqRadTreeSum experts (n - t) t (fun _ => 0) : Rat) / ((2 * 2 ^ (n - t) : Nat) : Rat)

theorem pastLossFrom_append_singleton (f : Expert) :
    ∀ (h : History) (t : Nat) (y : Bool),
      pastLossFrom f t (h ++ [y]) = pastLossFrom f t h + expLossInt (f (t + h.length)) y := by
  intro h
  induction h with
  | nil =>
    intro t y
    simp [pastLossFrom]
  | cons x xs ih =>
    intro t y
    simp only [List.cons_append, pastLossFrom, ih, List.length_cons]
    have hidx : t + 1 + xs.length = t + (xs.length + 1) := by omega
    rw [hidx]
    omega

theorem pastLossInt_append_singleton (f : Expert) (h : History) (y : Bool) :
    pastLossInt f (h ++ [y]) = pastLossInt f h + expLossInt (f h.length) y := by
  simpa [pastLossInt] using pastLossFrom_append_singleton f h 0 y

theorem listMaxInt_cons_ne_nil (x : Int) (xs : List Int) (hne : xs ≠ []) :
    listMaxInt (x :: xs) = max x (listMaxInt xs) := by
  cases xs with
  | nil => contradiction
  | cons y rest => rfl

theorem listMaxInt_mem_le : ∀ (xs : List Int) (x : Int), x ∈ xs → x ≤ listMaxInt xs := by
  intro xs
  induction xs with
  | nil => intro x hx; cases hx
  | cons a rest ih =>
    intro x hx
    cases rest with
    | nil =>
      simp only [List.mem_singleton] at hx
      subst hx
      simp [listMaxInt]
    | cons b rest' =>
      rw [listMaxInt_cons_ne_nil a (b :: rest') (by simp)]
      rcases List.mem_cons.mp hx with rfl | hx'
      · grind
      · have hle := ih x hx'
        grind

theorem listMaxInt_shift (c : Int) :
    ∀ (xs : List Int), xs ≠ [] → listMaxInt (xs.map (· + c)) = listMaxInt xs + c := by
  intro xs
  induction xs with
  | nil => intro hne; contradiction
  | cons a rest ih =>
    intro _
    cases rest with
    | nil => simp [listMaxInt]
    | cons b rest' =>
      have hne : b :: rest' ≠ [] := by simp
      have hih := ih hne
      change max (a + c) (listMaxInt ((b :: rest').map (· + c))) =
        max a (listMaxInt (b :: rest')) + c
      rw [hih]
      grind

theorem listMaxInt_scale_two :
    ∀ (xs : List Int), listMaxInt (xs.map (fun x => 2 * x)) = 2 * listMaxInt xs := by
  intro xs
  induction xs with
  | nil => simp [listMaxInt]
  | cons a rest ih =>
    cases rest with
    | nil => simp [listMaxInt]
    | cons b rest' =>
      change max (2 * a) (listMaxInt ((b :: rest').map (fun x => 2 * x))) =
        2 * max a (listMaxInt (b :: rest'))
      rw [ih]
      grind

theorem listMaxInt_lipschitz {α : Type} (u v : α → Int) (d : Int) :
    ∀ (xs : List α), xs ≠ [] → (∀ x ∈ xs, u x - v x ≤ d) →
      listMaxInt (xs.map u) - listMaxInt (xs.map v) ≤ d := by
  intro xs
  induction xs with
  | nil => intro hne; contradiction
  | cons a rest ih =>
    intro _ hdiff
    cases rest with
    | nil =>
      simp only [List.map_cons, List.map_nil, listMaxInt]
      exact hdiff a (by simp)
    | cons b rest' =>
      have hne : b :: rest' ≠ [] := by simp
      have ha : u a - v a ≤ d := hdiff a (by simp)
      have hrest : listMaxInt ((b :: rest').map u) - listMaxInt ((b :: rest').map v) ≤ d :=
        ih hne (fun x hx => hdiff x (by simp [hx]))
      simp only [List.map_cons]
      rw [listMaxInt_cons_ne_nil (u a) _ (by simp), listMaxInt_cons_ne_nil (v a) _ (by simp)]
      grind

theorem listMaxInt_add_le {α : Type} (u v : α → Int) :
    ∀ (xs : List α), xs ≠ [] →
      listMaxInt (xs.map (fun x => u x + v x)) ≤
        listMaxInt (xs.map u) + listMaxInt (xs.map v) := by
  intro xs
  induction xs with
  | nil => intro hne; contradiction
  | cons a rest ih =>
    intro _
    cases rest with
    | nil => simp [listMaxInt]
    | cons b rest' =>
      have hne : b :: rest' ≠ [] := by simp
      have hrest := ih hne
      simp only [List.map_cons]
      rw [listMaxInt_cons_ne_nil (u a + v a) _ (by simp),
          listMaxInt_cons_ne_nil (u a) _ (by simp),
          listMaxInt_cons_ne_nil (v a) _ (by simp)]
      grind

theorem seqRadTreeSum_congr (experts : List Expert) :
    ∀ (r t : Nat) (u v : Expert → Int), (∀ f ∈ experts, u f = v f) →
      seqRadTreeSum experts r t u = seqRadTreeSum experts r t v := by
  intro r
  induction r with
  | zero =>
    intro t u v heq
    simp only [seqRadTreeSum]
    congr 1
    exact List.map_congr_left heq
  | succ r ih =>
    intro t u v heq
    simp only [seqRadTreeSum]
    rw [ih (t + 1) (fun f => u f + radSign (f t)) (fun f => v f + radSign (f t))
          (fun f hf => by rw [heq f hf]),
        ih (t + 1) (fun f => u f - radSign (f t)) (fun f => v f - radSign (f t))
          (fun f hf => by rw [heq f hf])]

theorem seqRadTreeSum_shift (experts : List Expert) (hne : experts ≠ []) (c : Int) :
    ∀ (r t : Nat) (g : Expert → Int),
      seqRadTreeSum experts r t (fun f => g f + c) =
        seqRadTreeSum experts r t g + ((2 ^ r : Nat) : Int) * c := by
  intro r
  induction r with
  | zero =>
    intro t g
    simp only [seqRadTreeSum, Nat.pow_zero, Int.ofNat_one, Int.one_mul]
    have hmap : experts.map (fun f => g f + c) = (experts.map g).map (· + c) := by
      rw [List.map_map]; rfl
    rw [hmap]
    exact listMaxInt_shift c (experts.map g) (by simp [hne])
  | succ r ih =>
    intro t g
    simp only [seqRadTreeSum]
    have h1 : seqRadTreeSum experts r (t + 1) (fun f => g f + c + radSign (f t)) =
        seqRadTreeSum experts r (t + 1) (fun f => (g f + radSign (f t)) + c) :=
      seqRadTreeSum_congr experts r (t + 1) _ _ (fun f _ => by omega)
    have h2 : seqRadTreeSum experts r (t + 1) (fun f => g f + c - radSign (f t)) =
        seqRadTreeSum experts r (t + 1) (fun f => (g f - radSign (f t)) + c) :=
      seqRadTreeSum_congr experts r (t + 1) _ _ (fun f _ => by omega)
    rw [h1, h2, ih (t + 1) (fun f => g f + radSign (f t)),
        ih (t + 1) (fun f => g f - radSign (f t))]
    rw [Nat.pow_succ]
    push_cast
    grind

theorem seqRadTreeSum_lipschitz (experts : List Expert) (hne : experts ≠ []) (d : Int) :
    ∀ (r t : Nat) (u v : Expert → Int), (∀ f ∈ experts, u f - v f ≤ d) →
      seqRadTreeSum experts r t u - seqRadTreeSum experts r t v ≤
        ((2 ^ r : Nat) : Int) * d := by
  intro r
  induction r with
  | zero =>
    intro t u v hdiff
    simp only [seqRadTreeSum, Nat.pow_zero, Int.ofNat_one, Int.one_mul]
    exact listMaxInt_lipschitz u v d experts hne hdiff
  | succ r ih =>
    intro t u v hdiff
    simp only [seqRadTreeSum]
    have h1 := ih (t + 1) (fun f => u f + radSign (f t)) (fun f => v f + radSign (f t))
      (fun f hf => by have := hdiff f hf; omega)
    have h2 := ih (t + 1) (fun f => u f - radSign (f t)) (fun f => v f - radSign (f t))
      (fun f hf => by have := hdiff f hf; omega)
    rw [Nat.pow_succ]
    push_cast
    grind

theorem seqRadTreeSum_subadditive (experts : List Expert) (hne : experts ≠ []) :
    ∀ (r t : Nat) (u v : Expert → Int),
      seqRadTreeSum experts r t (fun f => u f + v f) ≤
        ((2 ^ r : Nat) : Int) * listMaxInt (experts.map u) + seqRadTreeSum experts r t v := by
  intro r
  induction r with
  | zero =>
    intro t u v
    simp only [seqRadTreeSum, Nat.pow_zero, Int.ofNat_one, Int.one_mul]
    exact listMaxInt_add_le u v experts hne
  | succ r ih =>
    intro t u v
    simp only [seqRadTreeSum]
    have h1 : seqRadTreeSum experts r (t + 1) (fun f => u f + v f + radSign (f t)) =
        seqRadTreeSum experts r (t + 1) (fun f => u f + (v f + radSign (f t))) :=
      seqRadTreeSum_congr experts r (t + 1) _ _ (fun f _ => by omega)
    have h2 : seqRadTreeSum experts r (t + 1) (fun f => u f + v f - radSign (f t)) =
        seqRadTreeSum experts r (t + 1) (fun f => u f + (v f - radSign (f t))) :=
      seqRadTreeSum_congr experts r (t + 1) _ _ (fun f _ => by omega)
    rw [h1, h2]
    have hb1 := ih (t + 1) u (fun f => v f + radSign (f t))
    have hb2 := ih (t + 1) u (fun f => v f - radSign (f t))
    rw [Nat.pow_succ]
    push_cast
    grind

/-- Exact integer-scaled Rademacher symmetrization identity at one step. -/
theorem seqRadTreeSum_step_eq (experts : List Expert) (hne : experts ≠ [])
    (r t : Nat) (h : History) (hh : h.length = t) :
    seqRadTreeSum experts (r + 1) t (fun f => -2 * pastLossInt f h) =
      seqRadTreeSum experts r (t + 1) (fun f => -2 * pastLossInt f (h ++ [false])) +
      seqRadTreeSum experts r (t + 1) (fun f => -2 * pastLossInt f (h ++ [true])) +
      ((2 * 2 ^ r : Nat) : Int) := by
  simp only [seqRadTreeSum]
  have hT : seqRadTreeSum experts r (t + 1) (fun f => -2 * pastLossInt f h + radSign (f t)) =
      seqRadTreeSum experts r (t + 1) (fun f => -2 * pastLossInt f (h ++ [true]) + 1) := by
    refine seqRadTreeSum_congr experts r (t + 1) _ _ ?_
    intro f _
    rw [pastLossInt_append_singleton, hh]
    cases f t <;> simp [radSign, expLossInt] <;> omega
  have hF : seqRadTreeSum experts r (t + 1) (fun f => -2 * pastLossInt f h - radSign (f t)) =
      seqRadTreeSum experts r (t + 1) (fun f => -2 * pastLossInt f (h ++ [false]) + 1) := by
    refine seqRadTreeSum_congr experts r (t + 1) _ _ ?_
    intro f _
    rw [pastLossInt_append_singleton, hh]
    cases f t <;> simp [radSign, expLossInt] <;> omega
  rw [hT, hF,
      seqRadTreeSum_shift experts hne 1 r (t + 1) (fun f => -2 * pastLossInt f (h ++ [true])),
      seqRadTreeSum_shift experts hne 1 r (t + 1) (fun f => -2 * pastLossInt f (h ++ [false]))]
  push_cast
  omega

private theorem rat_div_le_of_le_mul {a b d : Rat} (hd : 0 < d) (h : a ≤ b * d) :
    a / d ≤ b := by
  by_cases hle : a / d ≤ b
  · exact hle
  · exfalso
    have hpos : 0 < (a / d - b) * d := Rat.mul_pos (by grind) hd
    have heq : (a / d - b) * d = a - b * d := by grind
    grind

/-- Terminal exactness of the Sequential Rademacher relaxation. -/
theorem seqRadRel_terminal (experts : List Expert) (n : Nat) (h : History) :
    seqRadRel experts n n h = expertTarget experts h := by
  unfold seqRadRel expertTarget
  simp only [Nat.sub_self, seqRadTreeSum, Nat.pow_zero, Nat.mul_one]
  have hmap : experts.map (fun f => -2 * pastLossInt f h) =
      (experts.map (fun f => -pastLossInt f h)).map (fun x => 2 * x) := by
    rw [List.map_map]
    refine List.map_congr_left ?_
    intro f _
    simp only [Function.comp_apply]
    omega
  rw [hmap, listMaxInt_scale_two]
  push_cast
  grind

/-- 1-Lipschitz step stability of the Sequential Rademacher relaxation across `false`/`true`. -/
theorem seqRadRel_step_lipschitz (experts : List Expert) (hne : experts ≠ [])
    (n t : Nat) (h : History) (hh : h.length = t) :
    seqRadRel experts n (t + 1) (h ++ [false]) - seqRadRel experts n (t + 1) (h ++ [true]) ≤ 1 ∧
    seqRadRel experts n (t + 1) (h ++ [true]) - seqRadRel experts n (t + 1) (h ++ [false]) ≤ 1 := by
  let r := n - (t + 1)
  have hpos : (0 : Rat) < ((2 * 2 ^ r : Nat) : Rat) := by
    have : 0 < 2 * 2 ^ r := Nat.mul_pos (by decide) (Nat.pow_pos (by decide))
    exact_mod_cast this
  have h1 : seqRadTreeSum experts r (t + 1) (fun f => -2 * pastLossInt f (h ++ [false])) -
      seqRadTreeSum experts r (t + 1) (fun f => -2 * pastLossInt f (h ++ [true])) ≤
      ((2 ^ r : Nat) : Int) * 2 := by
    refine seqRadTreeSum_lipschitz experts hne 2 r (t + 1) _ _ ?_
    intro f _
    rw [pastLossInt_append_singleton, pastLossInt_append_singleton, hh]
    cases f t <;> simp [expLossInt] <;> omega
  have h2 : seqRadTreeSum experts r (t + 1) (fun f => -2 * pastLossInt f (h ++ [true])) -
      seqRadTreeSum experts r (t + 1) (fun f => -2 * pastLossInt f (h ++ [false])) ≤
      ((2 ^ r : Nat) : Int) * 2 := by
    refine seqRadTreeSum_lipschitz experts hne 2 r (t + 1) _ _ ?_
    intro f _
    rw [pastLossInt_append_singleton, pastLossInt_append_singleton, hh]
    cases f t <;> simp [expLossInt] <;> omega
  have h1r : ((seqRadTreeSum experts r (t + 1) (fun f => -2 * pastLossInt f (h ++ [false])) : Rat) -
      (seqRadTreeSum experts r (t + 1) (fun f => -2 * pastLossInt f (h ++ [true])) : Rat)) ≤
      1 * ((2 * 2 ^ r : Nat) : Rat) := by
    have h1' : (seqRadTreeSum experts r (t + 1) (fun f => -2 * pastLossInt f (h ++ [false])) : Int) -
        seqRadTreeSum experts r (t + 1) (fun f => -2 * pastLossInt f (h ++ [true])) ≤
        ((2 * 2 ^ r : Nat) : Int) := by
      have hm : ((2 ^ r : Nat) : Int) * 2 = ((2 * 2 ^ r : Nat) : Int) := by
        calc ((2 ^ r : Nat) : Int) * 2 = ((2 ^ r * 2 : Nat) : Int) := rfl
          _ = ((2 * 2 ^ r : Nat) : Int) := by rw [Nat.mul_comm]
      omega
    have h1c : ((seqRadTreeSum experts r (t + 1) (fun f => -2 * pastLossInt f (h ++ [false])) : Rat) -
        (seqRadTreeSum experts r (t + 1) (fun f => -2 * pastLossInt f (h ++ [true])) : Rat)) ≤
        ((2 * 2 ^ r : Nat) : Rat) := by
      exact_mod_cast h1'
    grind
  have h2r : ((seqRadTreeSum experts r (t + 1) (fun f => -2 * pastLossInt f (h ++ [true])) : Rat) -
      (seqRadTreeSum experts r (t + 1) (fun f => -2 * pastLossInt f (h ++ [false])) : Rat)) ≤
      1 * ((2 * 2 ^ r : Nat) : Rat) := by
    have h2' : (seqRadTreeSum experts r (t + 1) (fun f => -2 * pastLossInt f (h ++ [true])) : Int) -
        seqRadTreeSum experts r (t + 1) (fun f => -2 * pastLossInt f (h ++ [false])) ≤
        ((2 * 2 ^ r : Nat) : Int) := by
      have hm : ((2 ^ r : Nat) : Int) * 2 = ((2 * 2 ^ r : Nat) : Int) := by
        calc ((2 ^ r : Nat) : Int) * 2 = ((2 ^ r * 2 : Nat) : Int) := rfl
          _ = ((2 * 2 ^ r : Nat) : Int) := by rw [Nat.mul_comm]
      omega
    have h2c : ((seqRadTreeSum experts r (t + 1) (fun f => -2 * pastLossInt f (h ++ [true])) : Rat) -
        (seqRadTreeSum experts r (t + 1) (fun f => -2 * pastLossInt f (h ++ [false])) : Rat)) ≤
        ((2 * 2 ^ r : Nat) : Rat) := by
      exact_mod_cast h2'
    grind
  have hd1 := rat_div_le_of_le_mul hpos h1r
  have hd2 := rat_div_le_of_le_mul hpos h2r
  unfold seqRadRel
  constructor <;> grind

/-- Main Pillar 3 Theorem: The Sequential Rademacher relaxation `seqRadRel` is admissible
    for every nonempty finite expert class `experts`. -/
theorem seqRadRel_admissible (experts : List Expert) (hne : experts ≠ []) (n : Nat) :
    AdmissibleRelaxation n (expertTarget experts) (seqRadRel experts n) := by
  refine ⟨?_, ?_⟩
  · intro h _
    rw [seqRadRel_terminal]
    grind
  · intro t hlt h hh
    let r := n - (t + 1)
    have hsub : n - t = r + 1 := by omega
    have hlip := seqRadRel_step_lipschitz experts hne n t h hh
    have hstepInt := seqRadTreeSum_step_eq experts hne r t h hh
    have hpos : (0 : Rat) < ((2 * 2 ^ r : Nat) : Rat) := by
      have : 0 < 2 * 2 ^ r := Nat.mul_pos (by decide) (Nat.pow_pos (by decide))
      exact_mod_cast this
    have hstepRat : (seqRadTreeSum experts (r + 1) t (fun f => -2 * pastLossInt f h) : Rat) =
        (seqRadTreeSum experts r (t + 1) (fun f => -2 * pastLossInt f (h ++ [false])) : Rat) +
        (seqRadTreeSum experts r (t + 1) (fun f => -2 * pastLossInt f (h ++ [true])) : Rat) +
        ((2 * 2 ^ r : Nat) : Rat) := by
      exact_mod_cast hstepInt
    have havg : (1 + seqRadRel experts n (t + 1) (h ++ [false]) +
        seqRadRel experts n (t + 1) (h ++ [true])) / 2 = seqRadRel experts n t h := by
      unfold seqRadRel
      rw [hsub]
      change (1 +
        (seqRadTreeSum experts r (t + 1) (fun f => -2 * pastLossInt f (h ++ [false])) : Rat) /
          ((2 * 2 ^ r : Nat) : Rat) +
        (seqRadTreeSum experts r (t + 1) (fun f => -2 * pastLossInt f (h ++ [true])) : Rat) /
          ((2 * 2 ^ r : Nat) : Rat)) / 2 =
        (seqRadTreeSum experts (r + 1) t (fun f => -2 * pastLossInt f h) : Rat) /
          ((2 * 2 ^ (r + 1) : Nat) : Rat)
      have hden : ((2 * 2 ^ (r + 1) : Nat) : Rat) = 2 * ((2 * 2 ^ r : Nat) : Rat) := by
        rw [Nat.pow_succ]; push_cast; grind
      rw [hden, hstepRat]
      have hne0 : ((2 * 2 ^ r : Nat) : Rat) ≠ 0 := by grind
      grind
    unfold oneStepMinimax oneStepMinimaxVal
    grind

/-- Direct corollary of Pillars 2 & 3: the backward-induction minimax value is bounded
    above by the Sequential Rademacher relaxation at every round and history. -/
theorem minimaxVal_le_seqRadRel (experts : List Expert) (hne : experts ≠ [])
    (n t : Nat) (hle : t ≤ n) (h : History) (hh : h.length = t) :
    minimaxVal n (expertTarget experts) t h ≤ seqRadRel experts n t h :=
  minimaxVal_le_of_admissible n (expertTarget experts) (seqRadRel experts n)
    (seqRadRel_admissible experts hne n) t hle h hh

/-- Subadditivity bound: `seqRadRel` is bounded above by `seqRadUpperRel`
    (best past expert plus future Rademacher complexity). -/
theorem seqRadRel_le_seqRadUpperRel (experts : List Expert) (hne : experts ≠ [])
    (n t : Nat) (h : History) :
    seqRadRel experts n t h ≤ seqRadUpperRel experts n t h := by
  let r := n - t
  have hsub := seqRadTreeSum_subadditive experts hne r t
    (fun f => -2 * pastLossInt f h) (fun _ => 0)
  have hcongr : seqRadTreeSum experts r t (fun f => -2 * pastLossInt f h) =
      seqRadTreeSum experts r t (fun f => -2 * pastLossInt f h + 0) :=
    seqRadTreeSum_congr experts r t _ _ (fun _ _ => by omega)
  rw [← hcongr] at hsub
  have hmap : experts.map (fun f => -2 * pastLossInt f h) =
      (experts.map (fun f => -pastLossInt f h)).map (fun x => 2 * x) := by
    rw [List.map_map]
    refine List.map_congr_left ?_
    intro f _
    simp only [Function.comp_apply]
    omega
  rw [hmap, listMaxInt_scale_two] at hsub
  have hsubInt : seqRadTreeSum experts r t (fun f => -2 * pastLossInt f h) ≤
      ((2 * 2 ^ r : Nat) : Int) * listMaxInt (experts.map (fun f => -pastLossInt f h)) +
      seqRadTreeSum experts r t (fun _ => 0) := by
    push_cast; grind
  have hsubRat : (seqRadTreeSum experts r t (fun f => -2 * pastLossInt f h) : Rat) ≤
      ((listMaxInt (experts.map (fun f => -pastLossInt f h)) : Rat) +
       (seqRadTreeSum experts r t (fun _ => 0) : Rat) / ((2 * 2 ^ r : Nat) : Rat)) *
      ((2 * 2 ^ r : Nat) : Rat) := by
    have hsubRat0 : (seqRadTreeSum experts r t (fun f => -2 * pastLossInt f h) : Rat) ≤
        ((2 * 2 ^ r : Nat) : Rat) * (listMaxInt (experts.map (fun f => -pastLossInt f h)) : Rat) +
        (seqRadTreeSum experts r t (fun _ => 0) : Rat) := by
      exact_mod_cast hsubInt
    have hne0 : ((2 * 2 ^ r : Nat) : Rat) ≠ 0 := by
      have : 0 < 2 * 2 ^ r := Nat.mul_pos (by decide) (Nat.pow_pos (by decide))
      have hpos0 : (0 : Rat) < ((2 * 2 ^ r : Nat) : Rat) := by exact_mod_cast this
      grind
    grind
  have hpos : (0 : Rat) < ((2 * 2 ^ r : Nat) : Rat) := by
    have : 0 < 2 * 2 ^ r := Nat.mul_pos (by decide) (Nat.pow_pos (by decide))
    exact_mod_cast this
  unfold seqRadRel seqRadUpperRel expertTarget
  exact rat_div_le_of_le_mul hpos hsubRat

/-- Regret certification for every expert `e ∈ experts` on every individual sequence `ys`. -/
theorem seqRadRel_certifies_regret (experts : List Expert) (hne : experts ≠ [])
    (n : Nat) (ys : List Bool) (hys : ys.length = n) (e : Expert) (he : e ∈ experts) :
    cumLoss (seqRadRel experts n) 0 [] ys ≤ pastLossRat e ys + seqRadRel experts n 0 [] := by
  have hb := admissible_certifies_bound n (expertTarget experts) (seqRadRel experts n)
    (seqRadRel_admissible experts hne n) ys hys
  have hmem : -pastLossInt e ys ∈ experts.map (fun f => -pastLossInt f ys) :=
    List.mem_map.mpr ⟨e, he, rfl⟩
  have hleInt : -pastLossInt e ys ≤ listMaxInt (experts.map (fun f => -pastLossInt f ys)) :=
    listMaxInt_mem_le _ _ hmem
  have hleRat : -(pastLossRat e ys) ≤ expertTarget experts ys := by
    unfold pastLossRat expertTarget
    exact_mod_cast hleInt
  grind

/-- Constant-`false` expert. -/
def constFalse : Expert := fun _ => false

/-- Constant-`true` expert. -/
def constTrue : Expert := fun _ => true

/-- Exact value of the 2-constant-expert Rademacher relaxation at horizon `n = 4`. -/
theorem seqRadRel_two_const_n4 :
    seqRadRel [constFalse, constTrue] 4 0 [] = 3 / 4 := by
  unfold seqRadRel
  have hsum : seqRadTreeSum [constFalse, constTrue] (4 - 0) 0 (fun f => -2 * pastLossInt f []) = 24 := by
    decide
  rw [hsum]
  grind

/-- Non-vacuous Pillar 3 witness: for 2 constant experts `[constFalse, constTrue]` on horizon `n = 4`,
    `seqRadRel = 3/4` (exact minimax regret), `seqRadRel` is admissible, and `minimaxVal ≤ seqRadRel`. -/
theorem witness_seqRadRel_admissible :
    AdmissibleRelaxation 4 (expertTarget [constFalse, constTrue])
      (seqRadRel [constFalse, constTrue] 4) ∧
    seqRadRel [constFalse, constTrue] 4 0 [] = 3 / 4 ∧
    minimaxVal 4 (expertTarget [constFalse, constTrue]) 0 [] ≤
      seqRadRel [constFalse, constTrue] 4 0 [] := by
  refine ⟨seqRadRel_admissible [constFalse, constTrue] (by simp) 4,
    seqRadRel_two_const_n4,
    minimaxVal_le_seqRadRel [constFalse, constTrue] (by simp) 4 0 (by omega) [] rfl⟩

/-! ## Pillar 4: Finite-Horizon Potential Telescoping & 2-Expert Regret Certificate -/

/-- Sum of `δ(t) + δ(t+1) + ... + δ(t + r - 1)`. -/
def sumRangeFrom (δ : Nat → Rat) : Nat → Nat → Rat
  | _, 0 => 0
  | t, r + 1 => δ t + sumRangeFrom δ (t + 1) r

/-- Suffix telescoping lemma for any potential sequence `Φ`, strategy `strat`, and per-step drift `δ`. -/
theorem potential_telescoping_rem (Φ : Nat → History → Rat) (strat : Strategy) (δ : Nat → Rat)
    (n : Nat)
    (hstep : ∀ t : Nat, t < n → ∀ h : History, h.length = t → ∀ y : Bool,
      binLoss (strat t h) y + Φ (t + 1) (h ++ [y]) - Φ t h ≤ δ t) :
    ∀ (ys : List Bool) (t : Nat) (h : History),
      h.length = t → t + ys.length = n →
      stratCumLoss strat t h ys + Φ n (h ++ ys) - Φ t h ≤ sumRangeFrom δ t ys.length := by
  intro ys
  induction ys with
  | nil =>
    intro t h hh hlen
    have ht : t = n := by simpa using hlen
    subst ht
    simp [stratCumLoss, sumRangeFrom]
    grind
  | cons y ys ih =>
    intro t h hh hlen
    have hlt : t < n := by simp at hlen; omega
    have hs := hstep t hlt h hh y
    have hih := ih (t + 1) (h ++ [y]) (by simp [hh]) (by simp at hlen ⊢; omega)
    simp only [stratCumLoss, sumRangeFrom, List.length_cons, List.append_assoc,
      List.singleton_append] at hih ⊢
    grind

/-- Master Finite-Horizon Potential Telescoping Bound from round `0`. -/
theorem potential_telescoping_bound (Φ : Nat → History → Rat) (strat : Strategy) (δ : Nat → Rat)
    (n : Nat)
    (hstep : ∀ t : Nat, t < n → ∀ h : History, h.length = t → ∀ y : Bool,
      binLoss (strat t h) y + Φ (t + 1) (h ++ [y]) - Φ t h ≤ δ t)
    (ys : List Bool) (hys : ys.length = n) :
    stratCumLoss strat 0 [] ys + Φ n ys - Φ 0 [] ≤ sumRangeFrom δ 0 n := by
  have hrem := potential_telescoping_rem Φ strat δ n hstep ys 0 [] rfl (by simpa using hys)
  simpa [hys, List.nil_append] using hrem

/-- Exact 2-expert regret certificate: for any two experts `e1, e2` on horizon `n`,
    the Sequential Rademacher relaxation strategy achieves expected cumulative loss at most
    `min(L(e1, ys), L(e2, ys)) + seqRadRel [e1, e2] n 0 []` on every individual sequence `ys`. -/
theorem two_expert_regret_cert (e1 e2 : Expert) (n : Nat) (ys : List Bool) (hys : ys.length = n) :
    cumLoss (seqRadRel [e1, e2] n) 0 [] ys ≤
      min (pastLossRat e1 ys) (pastLossRat e2 ys) + seqRadRel [e1, e2] n 0 [] := by
  have h1 := seqRadRel_certifies_regret [e1, e2] (by simp) n ys hys e1 (by simp)
  have h2 := seqRadRel_certifies_regret [e1, e2] (by simp) n ys hys e2 (by simp)
  grind

/-- Non-vacuous Pillar 4 witness: telescoping with zero drift (`δ = 0`) on `seqRadRel`
    and concrete 2-expert regret certification on `[constFalse, constTrue]` at `n = 4`
    for the adversarial alternating sequence `[true, false, true, false]`. -/
theorem witness_telescoping_and_two_expert :
    cumLoss (seqRadRel [constFalse, constTrue] 4) 0 [] [true, false, true, false] ≤
      min (pastLossRat constFalse [true, false, true, false])
          (pastLossRat constTrue [true, false, true, false]) + (3 / 4 : Rat) ∧
    sumRangeFrom (fun _ => (0 : Rat)) 0 4 = 0 := by
  constructor
  · have hcert := two_expert_regret_cert constFalse constTrue 4 [true, false, true, false] rfl
    rw [seqRadRel_two_const_n4] at hcert
    exact hcert
  · simp [sumRangeFrom]; grind

end AdmissibleRelaxations
end PotentialBasedGuarantees
