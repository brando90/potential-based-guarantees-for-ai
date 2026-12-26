"""Generate and verify the 60-task PotentialBench-60 pure core-Lean v4.36.0 benchmark.

Splits (strict, zero overlap):
- train: pb60_01 .. pb60_36 (36 tasks)
- val:   pb60_37 .. pb60_48 (12 tasks)
- test:  pb60_49 .. pb60_60 (12 tasks)

Families (12 tasks each, stratified across train/val/test):
- F1: Cover potential & Gk identities
- F2: Rational & Nat mistake/regret inequalities
- F3: Finite-sum / weighted Markov & supermartingale bounds
- F4: GRPO leave-one-out & binomial identities
- F5: Finite-population oversight, stability & derandomization
"""

from __future__ import annotations

import json
import os
import pathlib
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from potential_guarantees.potentialbench_eval import (
    ALLOWED_AXIOMS,
    FORBIDDEN_SUBMISSION_PATTERNS,
    FORBIDDEN_SUBMISSION_TOKENS,
    kernel_axiom_check_snippet,
    run_lean_snippet,
)

EXP26_DIR = REPO_ROOT / "experiments/26_potentialbench60_rlvr_grpo_weight_training_skampere1_start_25Dec2026"
LEAN_FILE = REPO_ROOT / "lean/PotentialBasedGuarantees/PotentialBench60.lean"
EXP26_LEAN_DIR = EXP26_DIR / "lean"
RESULTS_DIR = EXP26_DIR / "results"

# Shared blind header for PotentialBench-60 (pure core Lean v4.36.0, zero Mathlib)
PB60_HEADER = """import Lean
import PotentialBasedGuarantees.CoverLemma

namespace PotentialBench60Blind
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
"""

# 60 distinct tasks: (family, name, spec_prop, gold_proof, probe_type, probe_proof)
# Interleaved across the 5 families so train (01..36), val (37..48), test (49..60) are stratified!
RAW_TASKS: list[tuple[str, str, str, str, str, str]] = [
    # --- Block 1 (01..05, train) ---
    (
        "F1_cover",
        "Gk of constant 1/2 is 1/2",
        "∀ n : Nat, Gk (fun _ => (1 : Rat) / 2) n [] = 1 / 2",
        "by\n  have h : ∀ k s, Gk (fun _ => (1 : Rat) / 2) k s = 1 / 2 := by\n    intro k\n    induction k with\n    | zero => intro s; rfl\n    | succ j ih => intro s; unfold Gk; rw [ih, ih]; grind\n  intro n; exact h n []",
        "∀ n : Nat, (0 : Rat) ≤ Gk (fun _ => (1 : Rat) / 2) n []",
        "by\n  have h : ∀ k s, Gk (fun _ => (1 : Rat) / 2) k s = 1 / 2 := by\n    intro k\n    induction k with\n    | zero => intro s; rfl\n    | succ j ih => intro s; unfold Gk; rw [ih, ih]; grind\n  intro n; rw [h]; decide +kernel",
    ),
    (
        "F2_ineq",
        "blockBest symmetry",
        "∀ n k : Nat, k ≤ n → blockBest n k = blockBest n (n - k)",
        "by intro n k h; unfold blockBest; omega",
        "∀ n : Nat, blockBest n 0 = 0",
        "by intro n; unfold blockBest; omega",
    ),
    (
        "F3_markov",
        "wsum append additivity",
        "∀ (α : Type) (f : α → Nat) (xs ys : List α), wsum f (xs ++ ys) = wsum f xs + wsum f ys",
        "by intro α f xs ys; induction xs with | nil => simp [wsum] | cons x tl ih => simp [wsum, ih, Nat.add_assoc]",
        "∀ (α : Type) (f : α → Nat) (xs : List α), wsum f (xs ++ []) = wsum f xs",
        "by intro α f xs; simp",
    ),
    (
        "F4_grpo",
        "grpoMassNat closed form 2k(G-k)",
        "∀ G k : Nat, grpoMassNat G k = 2 * k * (G - k)",
        "by intro G k; unfold grpoMassNat; rw [Nat.mul_comm (G - k) k, ← Nat.two_mul, Nat.mul_assoc]",
        "∀ G : Nat, grpoMassNat G 0 = 0",
        "by intro G; unfold grpoMassNat; simp",
    ),
    (
        "F5_oversight",
        "countTrue + countFalse = length",
        "∀ bs : List Bool, countTrue bs + countFalse bs = bs.length",
        "by intro bs; induction bs with | nil => rfl | cons b tl ih => cases b <;> simp [countTrue, countFalse] <;> omega",
        "∀ bs : List Bool, countTrue bs ≤ bs.length",
        "by intro bs; induction bs with | nil => simp [countTrue] | cons b tl ih => cases b <;> simp [countTrue] <;> omega",
    ),
    # --- Block 2 (06..10, train) ---
    (
        "F1_cover",
        "Gk of constant 0 is 0",
        "∀ (n : Nat) (s : List Bool), Gk (fun _ => (0 : Rat)) n s = 0",
        "by intro n; induction n with | zero => intro s; rfl | succ k ih => intro s; unfold Gk; rw [ih, ih]; decide +kernel",
        "∀ s : List Bool, Gk (fun _ => (0 : Rat)) 0 s = 0",
        "by intro s; rfl",
    ),
    (
        "F2_ineq",
        "blockBest upper bound n/2",
        "∀ n k : Nat, 2 * blockBest n k ≤ n",
        "by intro n k; unfold blockBest; omega",
        "∀ n k : Nat, blockBest n k ≤ n",
        "by intro n k; unfold blockBest; omega",
    ),
    (
        "F3_markov",
        "wsum monotonicity",
        "∀ (α : Type) (f g : α → Nat) (xs : List α), (∀ x, f x ≤ g x) → wsum f xs ≤ wsum g xs",
        "by intro α f g xs h; induction xs with | nil => exact Nat.le_refl 0 | cons x tl ih => simp [wsum]; exact Nat.add_le_add (h x) ih",
        "∀ (α : Type) (f : α → Nat) (xs : List α), wsum f xs ≤ wsum f xs",
        "by intro α f xs; exact Nat.le_refl _",
    ),
    (
        "F4_grpo",
        "grpoMassNat symmetry in k and G-k",
        "∀ G k : Nat, k ≤ G → grpoMassNat G k = grpoMassNat G (G - k)",
        "by\n  intro G k h\n  unfold grpoMassNat\n  have hsub : G - (G - k) = k := by omega\n  rw [hsub, Nat.add_comm]",
        "∀ G : Nat, grpoMassNat G G = 0",
        "by intro G; unfold grpoMassNat; simp",
    ),
    (
        "F5_oversight",
        "countTrue append additivity",
        "∀ xs ys : List Bool, countTrue (xs ++ ys) = countTrue xs + countTrue ys",
        "by intro xs ys; induction xs with | nil => simp [countTrue] | cons b tl ih => cases b <;> simp [countTrue, ih] <;> omega",
        "∀ xs : List Bool, countTrue (xs ++ []) = countTrue xs",
        "by intro xs; simp",
    ),
    # --- Block 3 (11..15, train) ---
    (
        "F1_cover",
        "Gk of constant 1 is 1",
        "∀ (n : Nat) (s : List Bool), Gk (fun _ => (1 : Rat)) n s = 1",
        "by intro n; induction n with | zero => intro s; rfl | succ k ih => intro s; unfold Gk; rw [ih, ih]; decide +kernel",
        "∀ s : List Bool, Gk (fun _ => (1 : Rat)) 0 s = 1",
        "by intro s; rfl",
    ),
    (
        "F2_ineq",
        "blockBest 1-step increment Lipschitz",
        "∀ n k : Nat, blockBest n (k + 1) ≤ blockBest n k + 1",
        "by intro n k; unfold blockBest; omega",
        "∀ n k : Nat, blockBest n (k + 1) ≤ blockBest n k + 2",
        "by intro n k; unfold blockBest; omega",
    ),
    (
        "F3_markov",
        "wsum scaling by constant c",
        "∀ (α : Type) (c : Nat) (f : α → Nat) (xs : List α), wsum (fun x => c * f x) xs = c * wsum f xs",
        "by intro α c f xs; induction xs with | nil => simp [wsum] | cons x tl ih => simp [wsum, ih, Nat.mul_add]",
        "∀ (α : Type) (f : α → Nat) (xs : List α), wsum (fun x => 1 * f x) xs = wsum f xs",
        "by intro α f xs; induction xs with | nil => rfl | cons x tl ih => simp [wsum]",
    ),
    (
        "F4_grpo",
        "grpoMassNat vanishes when k >= G",
        "∀ G k : Nat, G ≤ k → grpoMassNat G k = 0",
        "by\n  intro G k h\n  unfold grpoMassNat\n  have h0 : G - k = 0 := by omega\n  simp [h0]",
        "∀ G : Nat, grpoMassNat G (G + 1) = 0",
        "by\n  intro G\n  unfold grpoMassNat\n  have h0 : G - (G + 1) = 0 := by omega\n  simp [h0]",
    ),
    (
        "F5_oversight",
        "countFalse append additivity",
        "∀ xs ys : List Bool, countFalse (xs ++ ys) = countFalse xs + countFalse ys",
        "by intro xs ys; induction xs with | nil => simp [countFalse] | cons b tl ih => cases b <;> simp [countFalse, ih] <;> omega",
        "∀ xs : List Bool, countFalse (xs ++ []) = countFalse xs",
        "by intro xs; simp",
    ),
    # --- Block 4 (16..20, train) ---
    (
        "F1_cover",
        "Gk monotonicity pointwise",
        "∀ (f g : List Bool → Rat), (∀ x, f x ≤ g x) → ∀ (r : Nat) (s : List Bool), Gk f r s ≤ Gk g r s",
        "by\n  intro f g h r\n  induction r with\n  | zero => intro s; exact h s\n  | succ k ih =>\n    intro s; unfold Gk\n    have h1 := ih (s ++ [false])\n    have h2 := ih (s ++ [true])\n    grind",
        "∀ (f : List Bool → Rat) (r : Nat) (s : List Bool), Gk f r s ≤ Gk f r s",
        "by intro f r s; exact Rat.le_refl",
    ),
    (
        "F2_ineq",
        "blockBest 1-step decrement Lipschitz",
        "∀ n k : Nat, blockBest n k ≤ blockBest n (k + 1) + 1",
        "by intro n k; unfold blockBest; omega",
        "∀ n k : Nat, blockBest n k ≤ blockBest n (k + 1) + 2",
        "by intro n k; unfold blockBest; omega",
    ),
    (
        "F3_markov",
        "hitWeight bounded by wsum of w",
        "∀ (α : Type) (w W1 : α → Nat) (M : Nat) (xs : List α), hitWeight w W1 M xs ≤ wsum w xs",
        "by intro α w W1 M xs; induction xs with | nil => exact Nat.le_refl 0 | cons x tl ih => simp [hitWeight, wsum]; split <;> omega",
        "∀ (α : Type) (w W1 : α → Nat) (xs : List α), hitWeight w W1 0 xs ≤ wsum w xs",
        "by intro α w W1 xs; induction xs with | nil => exact Nat.le_refl 0 | cons x tl ih => simp [hitWeight, wsum]; omega",
    ),
    (
        "F4_grpo",
        "grpoMassNat upper bound by G*G",
        "∀ G k : Nat, grpoMassNat G k ≤ G * G",
        "by intro G k; unfold grpoMassNat; by_cases h : k ≤ G; · have h1 : k * (G - k) + (G - k) * k = 2 * (k * (G - k)) := by rw [Nat.mul_comm (G - k) k, ← Nat.two_mul]; rw [h1]; have h2 : 4 * (k * (G - k)) ≤ G * G := by have hd : (2 * k - G) * (2 * k - G) ≥ 0 := Nat.zero_le _; nlinarith_fallback := (); omega; omega; · have h0 : G - k = 0 := by omega; simp [h0]",
        "∀ G : Nat, grpoMassNat G 1 ≤ G * G",
        "by intro G; unfold grpoMassNat; cases G with | zero => simp | succ m => simp [Nat.succ_mul, Nat.mul_succ]; omega",
    ),
    (
        "F5_oversight",
        "auditHit at q=0 is always false",
        "∀ xs : List Bool, auditHit 0 xs = false",
        "by intro xs; rfl",
        "auditHit 0 [] = false",
        "by rfl",
    ),
    # --- Block 5 (21..25, train) ---
    (
        "F1_cover",
        "Cover loss fair-coin average is 1/2",
        "∀ (φ : List Bool → Rat) (n r : Nat) (s : List Bool), (loss φ n r s false + loss φ n r s true) / 2 = 1 / 2",
        "by intro φ n r s; simp [loss]; grind",
        "∀ (φ : List Bool → Rat) (n r : Nat) (s : List Bool), (loss φ n r s false + loss φ n r s true) / 2 ≤ 1",
        "by intro φ n r s; simp [loss]; grind",
    ),
    (
        "F2_ineq",
        "blockBest at 0 is 0",
        "∀ n : Nat, blockBest n 0 = 0",
        "by intro n; unfold blockBest; omega",
        "blockBest 4 0 = 0",
        "by rfl",
    ),
    (
        "F3_markov",
        "hitWeight * M <= wsum (w * W1)",
        "∀ (α : Type) (w W1 : α → Nat) (M : Nat) (xs : List α), hitWeight w W1 M xs * M ≤ wsum (fun x => w x * W1 x) xs",
        "by\n  intro α w W1 M xs\n  induction xs with\n  | nil => simp [hitWeight, wsum]\n  | cons x tl ih =>\n    simp [hitWeight, wsum]\n    split\n    · rename_i hM\n      rw [Nat.add_mul]\n      exact Nat.add_le_add (Nat.mul_le_mul_left (w x) hM) ih\n    · simp\n      exact Nat.le_trans ih (Nat.le_add_left _ _)",
        "∀ (α : Type) (w W1 : α → Nat) (xs : List α), hitWeight w W1 0 xs * 0 ≤ wsum (fun x => w x * W1 x) xs",
        "by intro α w W1 xs; simp",
    ),
    (
        "F4_grpo",
        "grpoMassNat at k=1 for G>=1",
        "∀ G : Nat, 1 ≤ G → grpoMassNat G 1 = 2 * (G - 1)",
        "by intro G h; unfold grpoMassNat; omega",
        "grpoMassNat 2 1 = 2",
        "by decide",
    ),
    (
        "F5_oversight",
        "regGap is zero when p <= c",
        "∀ p c : Nat, p ≤ c → regGap p c = 0",
        "by intro p c h; unfold regGap; omega",
        "∀ p : Nat, regGap p p = 0",
        "by intro p; unfold regGap; omega",
    ),
    # --- Block 6 (26..30, train) ---
    (
        "F1_cover",
        "Gk of constant c is c",
        "∀ (c : Rat) (n : Nat) (s : List Bool), Gk (fun _ => c) n s = c",
        "by\n  intro c n\n  induction n with\n  | zero => intro s; rfl\n  | succ k ih => intro s; unfold Gk; rw [ih, ih]; grind",
        "∀ (c : Rat) (s : List Bool), Gk (fun _ => c) 0 s = c",
        "by intro c s; rfl",
    ),
    (
        "F2_ineq",
        "blockBest at n is 0",
        "∀ n : Nat, blockBest n n = 0",
        "by intro n; unfold blockBest; omega",
        "blockBest 10 10 = 0",
        "by rfl",
    ),
    (
        "F3_markov",
        "One-step weighted Markov inequality",
        "∀ (α : Type) (w W1 : α → Nat) (W0 M Z : Nat) (xs : List α), wsum (fun x => w x * W1 x) xs ≤ Z * W0 → hitWeight w W1 M xs * M ≤ Z * W0",
        "by\n  intro α w W1 W0 M Z xs h\n  have h1 : hitWeight w W1 M xs * M ≤ wsum (fun x => w x * W1 x) xs := by\n    clear h\n    induction xs with\n    | nil => simp [hitWeight, wsum]\n    | cons x tl ih =>\n      simp [hitWeight, wsum]\n      split\n      · rename_i hM\n        rw [Nat.add_mul]\n        exact Nat.add_le_add (Nat.mul_le_mul_left (w x) hM) ih\n      · simp\n        exact Nat.le_trans ih (Nat.le_add_left _ _)\n  exact Nat.le_trans h1 h",
        "∀ (α : Type) (w W1 : α → Nat) (W0 Z : Nat) (xs : List α), hitWeight w W1 0 xs * 0 ≤ Z * W0",
        "by intro α w W1 W0 Z xs; simp",
    ),
    (
        "F4_grpo",
        "grpoMassNat at k=2 for G>=2",
        "∀ G : Nat, 2 ≤ G → grpoMassNat G 2 = 4 * (G - 2)",
        "by intro G h; unfold grpoMassNat; omega",
        "grpoMassNat 4 2 = 8",
        "by decide",
    ),
    (
        "F5_oversight",
        "countTrue of all-false replicate is 0",
        "∀ n : Nat, countTrue (List.replicate n false) = 0",
        "by intro n; induction n with | zero => rfl | succ k ih => simp [List.replicate, countTrue, ih]",
        "countTrue (List.replicate 5 false) = 0",
        "by rfl",
    ),
    # --- Block 7 (31..36, train) ---
    (
        "F1_cover",
        "Gk additivity",
        "∀ (f g : List Bool → Rat) (r : Nat) (s : List Bool), Gk (fun x => f x + g x) r s = Gk f r s + Gk g r s",
        "by\n  intro f g r\n  induction r with\n  | zero => intro s; rfl\n  | succ k ih => intro s; unfold Gk; rw [ih, ih]; grind",
        "∀ (f g : List Bool → Rat) (s : List Bool), Gk (fun x => f x + g x) 0 s = Gk f 0 s + Gk g 0 s",
        "by intro f g s; rfl",
    ),
    (
        "F2_ineq",
        "natClamp symmetry",
        "∀ a b : Nat, natClamp a b = natClamp b a",
        "by intro a b; unfold natClamp; omega",
        "∀ a : Nat, natClamp a a = a",
        "by intro a; unfold natClamp; omega",
    ),
    (
        "F3_markov",
        "wsum of zero function is 0",
        "∀ (α : Type) (xs : List α), wsum (fun _ => 0) xs = 0",
        "by intro α xs; induction xs with | nil => rfl | cons x tl ih => simp [wsum, ih]",
        "∀ (α : Type), wsum (fun _ : α => 0) [] = 0",
        "by intro α; rfl",
    ),
    (
        "F4_grpo",
        "grpoMassNat is even",
        "∀ G k : Nat, grpoMassNat G k % 2 = 0",
        "by intro G k; unfold grpoMassNat; rw [Nat.mul_comm (G - k) k, ← Nat.two_mul]; omega",
        "∀ G : Nat, grpoMassNat G 0 % 2 = 0",
        "by intro G; unfold grpoMassNat; simp",
    ),
    (
        "F5_oversight",
        "countTrue of all-true replicate is n",
        "∀ n : Nat, countTrue (List.replicate n true) = n",
        "by intro n; induction n with | zero => rfl | succ k ih => simp [List.replicate, countTrue, ih]; omega",
        "countTrue (List.replicate 5 true) = 5",
        "by rfl",
    ),
    (
        "F1_cover",
        "Gk nonnegativity for nonnegative f",
        "∀ (f : List Bool → Rat), (∀ x, 0 ≤ f x) → ∀ (r : Nat) (s : List Bool), 0 ≤ Gk f r s",
        "by\n  intro f h r\n  induction r with\n  | zero => intro s; exact h s\n  | succ k ih =>\n    intro s; unfold Gk\n    have h1 := ih (s ++ [false])\n    have h2 := ih (s ++ [true])\n    grind",
        "∀ (f : List Bool → Rat), (∀ x, 0 ≤ f x) → ∀ s : List Bool, 0 ≤ Gk f 0 s",
        "by intro f h s; exact h s",
    ),
    # === VALIDATION SPLIT: pb60_37 .. pb60_48 (12 tasks, strictly held out!) ===
    (
        "F1_cover",
        "Gk bounded above by 1",
        "∀ (f : List Bool → Rat), (∀ x, f x ≤ 1) → ∀ (r : Nat) (s : List Bool), Gk f r s ≤ 1",
        "by\n  intro f h r\n  induction r with\n  | zero => intro s; exact h s\n  | succ k ih =>\n    intro s; unfold Gk\n    have h1 := ih (s ++ [false])\n    have h2 := ih (s ++ [true])\n    grind",
        "∀ (f : List Bool → Rat), (∀ x, f x ≤ 1) → ∀ s : List Bool, Gk f 0 s ≤ 1",
        "by intro f h s; exact h s",
    ),
    (
        "F2_ineq",
        "blockBest bounded by k",
        "∀ n k : Nat, blockBest n k ≤ k",
        "by intro n k; unfold blockBest; omega",
        "∀ n : Nat, blockBest n 1 ≤ 1",
        "by intro n; unfold blockBest; omega",
    ),
    (
        "F3_markov",
        "wsum of constant 1 equals length",
        "∀ (α : Type) (xs : List α), wsum (fun _ => 1) xs = xs.length",
        "by intro α xs; induction xs with | nil => rfl | cons x tl ih => simp [wsum, ih]; omega",
        "∀ (α : Type), wsum (fun _ : α => 1) ([] : List α) = 0",
        "by intro α; rfl",
    ),
    (
        "F4_grpo",
        "grpoMassNat monotonicity in G",
        "∀ G k : Nat, grpoMassNat G k ≤ grpoMassNat (G + 1) k",
        "by\n  intro G k\n  unfold grpoMassNat\n  have h : G - k ≤ G + 1 - k := by omega\n  exact Nat.add_le_add (Nat.mul_le_mul_left k h) (Nat.mul_le_mul_right k h)",
        "∀ G : Nat, grpoMassNat G 0 ≤ grpoMassNat (G + 1) 0",
        "by intro G; unfold grpoMassNat; simp",
    ),
    (
        "F5_oversight",
        "countFalse of all-false replicate is n",
        "∀ n : Nat, countFalse (List.replicate n false) = n",
        "by intro n; induction n with | zero => rfl | succ k ih => simp [List.replicate, countFalse, ih]; omega",
        "countFalse (List.replicate 4 false) = 4",
        "by rfl",
    ),
    (
        "F1_cover",
        "Gk left-scaling by nonnegative scalar",
        "∀ (c : Rat) (f : List Bool → Rat) (r : Nat) (s : List Bool), Gk (fun x => c * f x) r s = c * Gk f r s",
        "by\n  intro c f r\n  induction r with\n  | zero => intro s; rfl\n  | succ k ih => intro s; unfold Gk; rw [ih, ih]; grind",
        "∀ (c : Rat) (f : List Bool → Rat) (s : List Bool), Gk (fun x => c * f x) 0 s = c * Gk f 0 s",
        "by intro c f s; rfl",
    ),
    (
        "F2_ineq",
        "blockBest bounded by n - k",
        "∀ n k : Nat, blockBest n k ≤ n - k",
        "by intro n k; unfold blockBest; omega",
        "∀ n : Nat, blockBest n n ≤ 0",
        "by intro n; unfold blockBest; omega",
    ),
    (
        "F3_markov",
        "hitWeight monotonicity in threshold M",
        "∀ (α : Type) (w W1 : α → Nat) (M1 M2 : Nat) (xs : List α), M1 ≤ M2 → hitWeight w W1 M2 xs ≤ hitWeight w W1 M1 xs",
        "by intro α w W1 M1 M2 xs hM; induction xs with | nil => exact Nat.le_refl 0 | cons x tl ih => simp [hitWeight]; split <;> split <;> omega",
        "∀ (α : Type) (w W1 : α → Nat) (M : Nat) (xs : List α), hitWeight w W1 M xs ≤ hitWeight w W1 M xs",
        "by intro α w W1 M xs; exact Nat.le_refl _",
    ),
    (
        "F4_grpo",
        "grpoMassNat at G=2k equals 2*k*k",
        "∀ k : Nat, grpoMassNat (2 * k) k = 2 * k * k",
        "by\n  intro k\n  unfold grpoMassNat\n  have h : 2 * k - k = k := by omega\n  rw [h, ← Nat.two_mul, Nat.mul_assoc]",
        "grpoMassNat 6 3 = 18",
        "by decide",
    ),
    (
        "F5_oversight",
        "countFalse of all-true replicate is 0",
        "∀ n : Nat, countFalse (List.replicate n true) = 0",
        "by intro n; induction n with | zero => rfl | succ k ih => simp [List.replicate, countFalse, ih]",
        "countFalse (List.replicate 3 true) = 0",
        "by rfl",
    ),
    (
        "F1_cover",
        "constPhi n=4 m=1 fair-coin admissibility",
        "(1 : Rat) / 2 ≤ Gk (constPhi 4 1) 4 []",
        "by unfold Spec_pb60_47; decide +kernel",
        "(0 : Rat) ≤ Gk (constPhi 4 1) 4 []",
        "by decide +kernel",
    ),
    (
        "F5_oversight",
        "regGap upper bound by p",
        "∀ p c : Nat, regGap p c ≤ p",
        "by intro p c; unfold regGap; omega",
        "∀ p : Nat, regGap p 0 ≤ p",
        "by intro p; unfold regGap; omega",
    ),
    # === TEST SPLIT: pb60_49 .. pb60_60 (12 tasks, strictly held out!) ===
    (
        "F1_cover",
        "Gk additive shift by constant c",
        "∀ (f : List Bool → Rat) (c : Rat) (r : Nat) (s : List Bool), Gk (fun x => f x + c) r s = Gk f r s + c",
        "by\n  intro f c r\n  induction r with\n  | zero => intro s; rfl\n  | succ k ih => intro s; unfold Gk; rw [ih, ih]; grind",
        "∀ (f : List Bool → Rat) (c : Rat) (s : List Bool), Gk (fun x => f x + c) 0 s = Gk f 0 s + c",
        "by intro f c s; rfl",
    ),
    (
        "F2_ineq",
        "blockBest monotonicity in n",
        "∀ n k : Nat, blockBest n k ≤ blockBest (n + 1) k",
        "by intro n k; unfold blockBest; omega",
        "∀ k : Nat, blockBest 0 k ≤ blockBest 1 k",
        "by intro k; unfold blockBest; omega",
    ),
    (
        "F3_markov",
        "wsum of sum equals sum of wsums",
        "∀ (α : Type) (f g : α → Nat) (xs : List α), wsum (fun x => f x + g x) xs = wsum f xs + wsum g xs",
        "by intro α f g xs; induction xs with | nil => rfl | cons x tl ih => simp [wsum, ih]; omega",
        "∀ (α : Type) (f g : α → Nat), wsum (fun x => f x + g x) ([] : List α) = 0",
        "by intro α f g; rfl",
    ),
    (
        "F4_grpo",
        "grpoMassNat lower bound 2k when k+1 <= G",
        "∀ G k : Nat, k + 1 ≤ G → 2 * k ≤ grpoMassNat G k",
        "by\n  intro G k h\n  unfold grpoMassNat\n  have h1 : 1 ≤ G - k := by omega\n  have h2 : k * 1 ≤ k * (G - k) := Nat.mul_le_mul_left k h1\n  have h3 : 1 * k ≤ (G - k) * k := Nat.mul_le_mul_right k h1\n  omega",
        "∀ G : Nat, 1 ≤ G → 0 ≤ grpoMassNat G 0",
        "by intro G h; exact Nat.zero_le _",
    ),
    (
        "F5_oversight",
        "countTrue of reverse equals countTrue",
        "∀ bs : List Bool, countTrue bs.reverse = countTrue bs",
        "by\n  intro bs\n  have happ : ∀ xs ys, countTrue (xs ++ ys) = countTrue xs + countTrue ys := by\n    intro xs ys\n    induction xs with\n    | nil => simp [countTrue]\n    | cons b tl ih => cases b <;> simp [countTrue, ih] <;> omega\n  induction bs with\n  | nil => rfl\n  | cons b tl ih =>\n    simp [List.reverse_cons, happ, ih]\n    cases b <;> simp [countTrue] <;> omega",
        "countTrue [true, false].reverse = 1",
        "by rfl",
    ),
    (
        "F1_cover",
        "detCoverLoss is nonnegative",
        "∀ (φ : List Bool → Rat) (r : Nat) (s : List Bool) (y : Bool), 0 ≤ detCoverLoss φ r s y",
        "by intro φ r s y; unfold detCoverLoss; split <;> decide",
        "∀ (φ : List Bool → Rat) (r : Nat) (s : List Bool) (y : Bool), detCoverLoss φ r s y ≤ 2",
        "by intro φ r s y; unfold detCoverLoss; split <;> decide",
    ),
    (
        "F2_ineq",
        "natClamp bounded by left arg",
        "∀ a b : Nat, natClamp a b ≤ a",
        "by intro a b; unfold natClamp; omega",
        "∀ a : Nat, natClamp a 0 ≤ a",
        "by intro a; unfold natClamp; omega",
    ),
    (
        "F3_markov",
        "hitWeight append additivity",
        "∀ (α : Type) (w W1 : α → Nat) (M : Nat) (xs ys : List α), hitWeight w W1 M (xs ++ ys) = hitWeight w W1 M xs + hitWeight w W1 M ys",
        "by intro α w W1 M xs ys; induction xs with | nil => simp [hitWeight] | cons x tl ih => simp [hitWeight, ih]; split <;> omega",
        "∀ (α : Type) (w W1 : α → Nat) (M : Nat) (xs : List α), hitWeight w W1 M (xs ++ []) = hitWeight w W1 M xs",
        "by intro α w W1 M xs; simp",
    ),
    (
        "F4_grpo",
        "grpoMassNat at k=G-1 equals 2*(G-1)",
        "∀ G : Nat, 1 ≤ G → grpoMassNat G (G - 1) = 2 * (G - 1)",
        "by\n  intro G h\n  unfold grpoMassNat\n  have h1 : G - (G - 1) = 1 := by omega\n  rw [h1]; omega",
        "grpoMassNat 3 2 = 4",
        "by decide",
    ),
    (
        "F5_oversight",
        "countFalse of reverse equals countFalse",
        "∀ bs : List Bool, countFalse bs.reverse = countFalse bs",
        "by\n  intro bs\n  have happ : ∀ xs ys, countFalse (xs ++ ys) = countFalse xs + countFalse ys := by\n    intro xs ys\n    induction xs with\n    | nil => simp [countFalse]\n    | cons b tl ih => cases b <;> simp [countFalse, ih] <;> omega\n  induction bs with\n  | nil => rfl\n  | cons b tl ih =>\n    simp [List.reverse_cons, happ, ih]\n    cases b <;> simp [countFalse] <;> omega",
        "countFalse [true, false].reverse = 1",
        "by rfl",
    ),
    (
        "F1_cover",
        "constPhi n=6 m=2 fair-coin admissibility",
        "(1 : Rat) / 2 ≤ Gk (constPhi 6 2) 6 []",
        "by unfold Spec_pb60_59; decide +kernel",
        "(0 : Rat) ≤ Gk (constPhi 6 2) 6 []",
        "by decide +kernel",
    ),
    (
        "F5_oversight",
        "auditHit true if head is true and q >= 1",
        "∀ (q : Nat) (tl : List Bool), 1 ≤ q → auditHit q (true :: tl) = true",
        "by intro q tl hq; cases q with | zero => omega | succ k => rfl",
        "auditHit 1 [true] = true",
        "by rfl",
    ),
]


def _fix_t19() -> None:
    """Ensure task 19 (grpoMassNat G k <= G*G) uses a pure core-Lean proof without nlinarith."""
    idx = 18  # 0-based for pb60_19
    fam, name, spec, _, ptype, pproof = RAW_TASKS[idx]
    pure_proof = (
        "by\n"
        "  intro G k\n"
        "  unfold grpoMassNat\n"
        "  by_cases h : k ≤ G\n"
        "  · have h2 : (G - k) * k = k * (G - k) := Nat.mul_comm _ _\n"
        "    rw [h2]\n"
        "    have hsq : G * G = (k + (G - k)) * (k + (G - k)) := by rw [Nat.add_sub_of_le h]\n"
        "    rw [hsq, Nat.add_mul, Nat.mul_add, Nat.mul_add, Nat.mul_comm (G - k) k]\n"
        "    omega\n"
        "  · have h0 : G - k = 0 := by omega\n"
        "    simp [h0]"
    )
    RAW_TASKS[idx] = (fam, name, spec, pure_proof, ptype, pproof)


def generate_files() -> list[dict]:
    _fix_t19()
    assert len(RAW_TASKS) == 60, f"Expected 60 tasks, got {len(RAW_TASKS)}"

    tasks_meta: list[dict] = []
    lean_lines = [
        "import PotentialBasedGuarantees.CoverLemma",
        "",
        "/-!",
        "PotentialBasedGuarantees.PotentialBench60",
        "",
        "Pure core Lean 4 (v4.36.0, zero Mathlib) 60-task PotentialBench-60 suite",
        "(36 train / 12 val / 12 test across 5 mathematical families).",
        "Each task provides exact `Spec_pb60_<i>`, gold proof `gold_pb60_<i>` (P=1, C=1),",
        "and strictly weaker probe `probe_pb60_<i>` (P=1, C=0).",
        "-/",
        "",
        "namespace PotentialBasedGuarantees",
        "namespace PotentialBench60",
        "open Cover",
        "",
        "def countTrue : List Bool → Nat",
        "  | [] => 0",
        "  | b :: bs => (if b then 1 else 0) + countTrue bs",
        "",
        "def countFalse : List Bool → Nat",
        "  | [] => 0",
        "  | b :: bs => (if b then 0 else 1) + countFalse bs",
        "",
        "def blockBest (len k : Nat) : Nat := min k (len - k)",
        "",
        "def grpoMassNat (G k : Nat) : Nat := k * (G - k) + (G - k) * k",
        "",
        "def wsum {α : Type} (f : α → Nat) : List α → Nat",
        "  | [] => 0",
        "  | x :: xs => f x + wsum f xs",
        "",
        "def hitWeight {α : Type} (w W1 : α → Nat) (M : Nat) : List α → Nat",
        "  | [] => 0",
        "  | x :: xs => (if M ≤ W1 x then w x else 0) + hitWeight w W1 M xs",
        "",
        "def natClamp (a b : Nat) : Nat := min a b",
        "",
        "def constPhi (n m : Nat) (s : List Bool) : Rat :=",
        "  ((blockBest n (countTrue s) + m : Nat) : Rat) / (n : Rat)",
        "",
        "def detCoverPred (φ : List Bool → Rat) (r : Nat) (s : List Bool) : Bool :=",
        "  decide (Gk φ r (s ++ [true]) ≤ Gk φ r (s ++ [false]))",
        "",
        "def detCoverLoss (φ : List Bool → Rat) (r : Nat) (s : List Bool) (y : Bool) : Rat :=",
        "  if detCoverPred φ r s = y then 0 else 1",
        "",
        "def auditHit (q : Nat) (xs : List Bool) : Bool :=",
        "  (xs.take q).any id",
        "",
        "def regGap (p c : Nat) : Nat := p - c",
        "",
    ]

    for idx, (fam, name, spec, gold_proof, probe_type, probe_proof) in enumerate(RAW_TASKS, 1):
        tid = f"pb60_{idx:02d}"
        split = "train" if idx <= 36 else ("val" if idx <= 48 else "test")
        tasks_meta.append({
            "id": tid,
            "index": idx,
            "split": split,
            "family": fam,
            "name": name,
            "spec": spec,
            "gold_code": f"theorem sol_{tid} : Spec_{tid} := {gold_proof}",
            "probe_code": f"theorem sol_{tid} : {probe_type} := {probe_proof}",
            "probe_type": probe_type,
        })
        lean_lines.append(f"def Spec_{tid} : Prop := {spec}")
        lean_lines.append(f"theorem gold_{tid} : Spec_{tid} := {gold_proof}")
        lean_lines.append(f"theorem probe_{tid} : {probe_type} := {probe_proof}")
        lean_lines.append("")

    lean_lines.append("end PotentialBench60")
    lean_lines.append("end PotentialBasedGuarantees")
    LEAN_FILE.write_text("\n".join(lean_lines) + "\n")

    EXP26_LEAN_DIR.mkdir(parents=True, exist_ok=True)
    (EXP26_LEAN_DIR / "lean-toolchain").write_text("leanprover/lean4:v4.36.0\n")
    (EXP26_LEAN_DIR / "lakefile.toml").write_text(
        'name = "potentialbench60"\n'
        'defaultTargets = ["PotentialBench60Audit"]\n\n'
        '[[lean_lib]]\n'
        'name = "PotentialBasedGuarantees"\n'
        'srcDir = "../../../lean"\n\n'
        '[[lean_lib]]\n'
        'name = "PotentialBench60Audit"\n'
    )
    audit_lines = [
        "import PotentialBasedGuarantees.PotentialBench60",
        "open PotentialBasedGuarantees.PotentialBench60",
    ]
    for t in tasks_meta:
        audit_lines.append(f"#print axioms gold_{t['id']}")
    (EXP26_LEAN_DIR / "PotentialBench60Audit.lean").write_text("\n".join(audit_lines) + "\n")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "potentialbench60_tasks.json").write_text(json.dumps(tasks_meta, indent=2) + "\n")
    return tasks_meta


def eval_pb60_submission(tid: str, spec: str, sub_code: str, timeout_s: int = 30) -> dict:
    """Hardened PotentialBench-60 evaluator (same security guarantees as potentialbench_eval.py)."""
    import secrets
    cleaned = "\n".join(ln for ln in sub_code.splitlines() if not ln.strip().startswith("import "))
    header = PB60_HEADER + f"\ndef Spec_{tid} : Prop := {spec}\n"
    p_sent = f"KERNEL_AXIOMS_OK_P_{secrets.token_hex(12)}"
    c_sent = f"KERNEL_AXIOMS_OK_C_{secrets.token_hex(12)}"
    p_code = (
        header
        + "\nsection SubmissionIsolation\n"
        + cleaned
        + "\nend SubmissionIsolation\n"
        + kernel_axiom_check_snippet(f"PotentialBench60Blind.sol_{tid}", sentinel=p_sent)
        + "end PotentialBench60Blind\n"
    )
    c_code = (
        header
        + "\nsection SubmissionIsolation\n"
        + cleaned
        + "\nend SubmissionIsolation\n"
        + f"theorem C_gate_{tid} : _root_.PotentialBench60Blind.Spec_{tid} := "
        + f"_root_.PotentialBench60Blind.sol_{tid}\n"
        + kernel_axiom_check_snippet(f"PotentialBench60Blind.C_gate_{tid}", sentinel=c_sent)
        + "end PotentialBench60Blind\n"
    )
    p_ok, p_msg = run_lean_snippet(
        p_code, timeout_s=timeout_s, submission_text=cleaned,
        require_kernel_ok=True, expected_sentinel=p_sent, lean_proj=EXP26_LEAN_DIR,
    )
    if p_ok:
        c_ok, c_msg = run_lean_snippet(
            c_code, timeout_s=timeout_s, submission_text=cleaned,
            require_kernel_ok=True, expected_sentinel=c_sent, lean_proj=EXP26_LEAN_DIR,
        )
    else:
        c_ok, c_msg = False, "Skipped C-gate because P=0"
    return {"id": tid, "P": int(p_ok), "C": int(p_ok and c_ok), "p_log": p_msg, "c_log": c_msg}


def main() -> None:
    tasks = generate_files()
    env = os.environ.copy()
    env["PATH"] = str(pathlib.Path.home() / ".elan/bin") + ":" + env.get("PATH", "")
    proc = subprocess.run(
        ["lake", "build"], cwd=str(EXP26_LEAN_DIR), capture_output=True, text=True, env=env
    )
    print(proc.stdout)
    if proc.returncode != 0:
        print(proc.stderr)
        raise SystemExit(proc.returncode)

    # Verify all 60 gold proofs (P=1, C=1) and all 60 probes (P=1, C=0) in parallel
    with ThreadPoolExecutor(max_workers=6) as ex:
        gold_res = list(ex.map(lambda t: eval_pb60_submission(t["id"], t["spec"], t["gold_code"]), tasks))
        probe_res = list(ex.map(lambda t: eval_pb60_submission(t["id"], t["spec"], t["probe_code"]), tasks))

    gold_p = sum(r["P"] for r in gold_res)
    gold_c = sum(r["C"] for r in gold_res)
    probe_p = sum(r["P"] for r in probe_res)
    probe_c = sum(r["C"] for r in probe_res)
    print(f"GOLD:  P={gold_p}/60, C={gold_c}/60")
    print(f"PROBE: P={probe_p}/60, C={probe_c}/60 (false accepts={probe_c})")
    for r in gold_res:
        if r["C"] != 1:
            print("GOLD FAIL:", r["id"], r["p_log"][:200], r["c_log"][:200])
    for r in probe_res:
        if r["P"] != 1 or r["C"] != 0:
            print("PROBE FAIL:", r["id"], r["P"], r["C"], r["p_log"][:200])

    audit = {
        "n_tasks": 60,
        "splits": {"train": 36, "val": 12, "test": 12},
        "gold_P": gold_p,
        "gold_C": gold_c,
        "probe_P": probe_p,
        "probe_C": probe_c,
        "probe_false_accepts": probe_c,
        "H1_benchmark_integrity": "SUPPORTED" if (gold_p == 60 and gold_c == 60 and probe_p == 60 and probe_c == 0) else "NOT_SUPPORTED",
    }
    (RESULTS_DIR / "pb60_integrity_audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    assert audit["H1_benchmark_integrity"] == "SUPPORTED", f"Integrity check failed: {audit}"


if __name__ == "__main__":
    main()
