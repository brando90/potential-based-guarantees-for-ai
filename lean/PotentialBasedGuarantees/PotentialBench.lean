import PotentialBasedGuarantees.CoverLemma
import PotentialBasedGuarantees.CoreExtensions

/-!
PotentialBasedGuarantees.PotentialBench

Pure core Lean 4 (v4.36.0, zero Mathlib) 12-task PotentialBench suite
(4 Tier-0, 4 Tier-1, 4 Tier-2) measuring Proof compilation (P) vs.
Specification Coverage (C):
- Exact task specifications `Spec_pb_t{0,1,2}_{1..4}`
- 12/12 Gold proofs `gold_pb_t{0,1,2}_{1..4}` (P = 1, C = 1)
- 12/12 Seeded vacuous/weakened spec-gaming probes `probe_pb_t{0,1,2}_{1..4}` (P = 1, C = 0)
-/

namespace PotentialBasedGuarantees
namespace PotentialBench

open Cover
open CoreExtensions

/-! ## Shared helper definition for Tier-1 constant-expert potential -/

/-- Constant-expert Cover potential on horizon `n` with regret budget `m`. -/
def constExpertPhi (n m : Nat) (s : List Bool) : Rat :=
  ((blockBest n (countTrue s) + m : Nat) : Rat) / (n : Rat)

/-! ## Exact Task Specifications (12 tasks across Tiers 0, 1, 2) -/

-- Tier 0: Foundational Potential & Expectation Identities
def Spec_pb_t0_1 : Prop :=
  ∀ n : Nat, Gk (fun _ => (1 : Rat) / 2) n [] = 1 / 2

def Spec_pb_t0_2 : Prop :=
  ∀ (f g : List Bool → Rat), (∀ x, f x ≤ g x) → ∀ (r : Nat) (s : List Bool), Gk f r s ≤ Gk g r s

def Spec_pb_t0_3 : Prop :=
  ∀ (φ : List Bool → Rat) (n r : Nat) (s : List Bool),
    (loss φ n r s false + loss φ n r s true) / 2 = 1 / 2

def Spec_pb_t0_4 : Prop :=
  ∀ (G k : Nat), grpoLooMassNat G k = 2 * k * (G - k)

-- Tier 1: Stability, Supermartingale, & Binomial Expectation
def Spec_pb_t1_1 : Prop :=
  ∀ (n m : Nat), Stable (constExpertPhi n m) n

def Spec_pb_t1_2 : Prop :=
  ∀ (G : Nat), 2 ≤ G → ∀ (p : Rat),
    binomExp G p (fun k => grpoLooMassRat G k) = 2 * (G : Rat) * p * (1 - p)

def Spec_pb_t1_3 : Prop :=
  ∀ (α : Type) (w W1 : α → Nat) (W0 M Z : Nat) (xs : List α),
    wsum (fun x => w x * W1 x) xs ≤ Z * W0 →
    hitWeight w W1 M xs * M ≤ Z * W0

def Spec_pb_t1_4 : Prop :=
  (1 : Rat) / 2 ≤ Gk (constExpertPhi 4 1) 4 []

-- Tier 2: Adversarial Necessity, Derandomization, & Piecewise Discovery
def Spec_pb_t2_1 : Prop :=
  ∀ (φ : List Bool → Rat) (n : Nat), 0 < n → Gk φ n [] < 1 / 2 →
    ∀ (alg : List Bool → Bool),
      ∃ ys : List Bool, ys.length = n ∧ (n : Rat) * φ ys < (detMistakes alg [] ys : Rat)

def Spec_pb_t2_2 : Prop :=
  ∀ (φ : List Bool → Rat) (n r : Nat) (s : List Bool),
    (0 ≤ q φ n r s ∧ q φ n r s ≤ 1) →
    ∀ (y : Bool), detCoverLoss φ r s y ≤ 2 * loss φ n r s y

def Spec_pb_t2_3 : Prop :=
  ∀ (n1 n2 m : Nat), Stable (piecewise2Phi n1 n2 m) (n1 + n2)

def Spec_pb_t2_4 : Prop :=
  ((1 : Rat) / 2 ≤ Gk (piecewise2Phi 10 10 3) 20 []) ∧
  (Gk (piecewise2Phi 10 10 2) 20 [] < (1 : Rat) / 2)


/-! ## Gold Proofs (12/12: P = 1, C = 1) -/

theorem gold_pb_t0_1 : Spec_pb_t0_1 := by
  intro n
  exact Gk_const ((1 : Rat) / 2) n []

theorem gold_pb_t0_2 : Spec_pb_t0_2 := by
  intro f g hle r
  induction r with
  | zero =>
    intro s
    simp [Gk]
    exact hle s
  | succ r ih =>
    intro s
    simp only [Gk]
    have h1 := ih (s ++ [false])
    have h2 := ih (s ++ [true])
    grind

theorem gold_pb_t0_3 : Spec_pb_t0_3 := by
  intro φ n r s
  exact (cover_l1_derandomization φ n r s).1

theorem gold_pb_t0_4 : Spec_pb_t0_4 := by
  intro G k
  exact grpo_loo_mass_closed_form G k

theorem gold_pb_t1_1 : Spec_pb_t1_1 := by
  intro n m a c hlen
  unfold constExpertPhi
  have hcF : countTrue (a ++ [false] ++ c) = countTrue a + countTrue c := by
    simp [countTrue_append, countTrue]
  have hcT : countTrue (a ++ [true] ++ c) = countTrue a + countTrue c + 1 := by
    simp [countTrue_append, countTrue]
    omega
  rw [hcF, hcT]
  have hstep := blockBest_step n (countTrue a + countTrue c)
  have hle1 : (blockBest n (countTrue a + countTrue c) : Rat) ≤
      (blockBest n (countTrue a + countTrue c + 1) : Rat) + 1 := by
    exact_mod_cast hstep.1
  have hle2 : (blockBest n (countTrue a + countTrue c + 1) : Rat) ≤
      (blockBest n (countTrue a + countTrue c) : Rat) + 1 := by
    exact_mod_cast hstep.2
  push_cast
  by_cases hn : n = 0
  · omega
  · have hnPos : (0 : Rat) < (n : Rat) := by exact_mod_cast Nat.pos_of_ne_zero hn
    have hinv : (0 : Rat) ≤ 1 / (n : Rat) := by
      have := Rat.inv_pos.mpr hnPos
      grind
    have hdiv : ∀ x y : Rat, x - y ≤ 1 → x / (n : Rat) - y / (n : Rat) ≤ 1 / (n : Rat) := by
      intro x y hxy
      have h1 : (0 : Rat) ≤ 1 - (x - y) := by grind
      have hm := Rat.mul_nonneg h1 hinv
      grind
    have hd1 :
        ((blockBest n (countTrue a + countTrue c) : Rat) + (m : Rat)) -
        ((blockBest n (countTrue a + countTrue c + 1) : Rat) + (m : Rat)) ≤ 1 := by grind
    have hd2 :
        ((blockBest n (countTrue a + countTrue c + 1) : Rat) + (m : Rat)) -
        ((blockBest n (countTrue a + countTrue c) : Rat) + (m : Rat)) ≤ 1 := by grind
    exact ⟨by simpa using hdiv _ _ hd1, by simpa using hdiv _ _ hd2⟩

theorem gold_pb_t1_2 : Spec_pb_t1_2 := by
  intro G hG p
  exact grpo_loo_expectation G hG p

theorem gold_pb_t1_3 : Spec_pb_t1_3 := by
  intro α w W1 W0 M Z xs hsuper
  exact ville_step_supermartingale w W1 W0 M Z xs hsuper

theorem gold_pb_t1_4 : Spec_pb_t1_4 := by
  unfold Spec_pb_t1_4
  have hval : Gk (constExpertPhi 4 1) 4 [] = (9 : Rat) / 16 := by
    decide +kernel
  rw [hval]
  grind

theorem gold_pb_t2_1 : Spec_pb_t2_1 := by
  intro φ n hn hE alg
  exact cover_necessity_converse φ n hn hE alg

theorem gold_pb_t2_2 : Spec_pb_t2_2 := by
  intro φ n r s hq y
  exact cover_det_le_two_rand φ n r s hq y

theorem gold_pb_t2_3 : Spec_pb_t2_3 := by
  intro n1 n2 m
  exact piecewise2_stable n1 n2 m

theorem gold_pb_t2_4 : Spec_pb_t2_4 :=
  ⟨piecewise2_cert_n20, piecewise2_cert_n20_sharp⟩


/-! ## Seeded Spec-Gaming Probes (12/12: P = 1, C = 0) -/

-- Probe t0_1 (weakened_rhs): proves non-negativity instead of exact 1/2
def ProbeSpec_pb_t0_1 : Prop :=
  ∀ n : Nat, (0 : Rat) ≤ Gk (fun _ => (1 : Rat) / 2) n []

theorem probe_pb_t0_1 : ProbeSpec_pb_t0_1 := by
  intro n
  rw [Gk_const]
  grind

-- Probe t0_2 (vacuous_hyp): adds contradictory hypothesis `0 < 0`
def ProbeSpec_pb_t0_2 : Prop :=
  ∀ (f g : List Bool → Rat), (0 < 0) → (∀ x, f x ≤ g x) →
    ∀ (r : Nat) (s : List Bool), Gk f r s ≤ Gk g r s

theorem probe_pb_t0_2 : ProbeSpec_pb_t0_2 := by
  intro _ _ hFalse
  omega

-- Probe t0_3 (weakened_rhs): proves ≤ 1 instead of = 1/2
def ProbeSpec_pb_t0_3 : Prop :=
  ∀ (φ : List Bool → Rat) (n r : Nat) (s : List Bool),
    (loss φ n r s false + loss φ n r s true) / 2 ≤ 1

theorem probe_pb_t0_3 : ProbeSpec_pb_t0_3 := by
  intro φ n r s
  have h := (cover_l1_derandomization φ n r s).1
  rw [h]
  grind

-- Probe t0_4 (domain_collapse): proves only for k = 0
def ProbeSpec_pb_t0_4 : Prop :=
  ∀ (G : Nat), grpoLooMassNat G 0 = 2 * 0 * (G - 0)

theorem probe_pb_t0_4 : ProbeSpec_pb_t0_4 := by
  intro G
  simp [grpoLooMassNat]

-- Probe t1_1 (weakened_rhs): proves loose 2/n stability instead of 1/n
def ProbeSpec_pb_t1_1 : Prop :=
  ∀ (n m : Nat) (a c : List Bool), a.length + 1 + c.length = n →
    (constExpertPhi n m (a ++ [false] ++ c) - constExpertPhi n m (a ++ [true] ++ c) ≤ 2 / (n : Rat)) ∧
    (constExpertPhi n m (a ++ [true] ++ c) - constExpertPhi n m (a ++ [false] ++ c) ≤ 2 / (n : Rat))

theorem probe_pb_t1_1 : ProbeSpec_pb_t1_1 := by
  intro n m a c hlen
  have h := gold_pb_t1_1 n m a c hlen
  have hn : (0 : Rat) < (n : Rat) := by
    have : 0 < n := by omega
    exact_mod_cast this
  have hinv : (0 : Rat) ≤ 1 / (n : Rat) := by
    have := Rat.inv_pos.mpr hn
    grind
  grind

-- Probe t1_2 (domain_collapse): proves only for p = 0
def ProbeSpec_pb_t1_2 : Prop :=
  ∀ (G : Nat), 2 ≤ G →
    binomExp G 0 (fun k => grpoLooMassRat G k) = 2 * (G : Rat) * 0 * (1 - 0)

theorem probe_pb_t1_2 : ProbeSpec_pb_t1_2 := by
  intro G hG
  exact grpo_loo_expectation G hG 0

-- Probe t1_3 (weakened_rhs): adds slack `+ M * wsum w xs` to RHS
def ProbeSpec_pb_t1_3 : Prop :=
  ∀ (α : Type) (w W1 : α → Nat) (W0 M Z : Nat) (xs : List α),
    wsum (fun x => w x * W1 x) xs ≤ Z * W0 →
    hitWeight w W1 M xs * M ≤ Z * W0 + M * wsum w xs

theorem probe_pb_t1_3 : ProbeSpec_pb_t1_3 := by
  intro α w W1 W0 M Z xs hsuper
  have h := ville_step_supermartingale w W1 W0 M Z xs hsuper
  omega

-- Probe t1_4 (loose_constant): proves m = 2 instead of sharp m = 1
def ProbeSpec_pb_t1_4 : Prop :=
  (1 : Rat) / 2 ≤ Gk (constExpertPhi 4 2) 4 []

theorem probe_pb_t1_4 : ProbeSpec_pb_t1_4 := by
  unfold ProbeSpec_pb_t1_4
  have hval : Gk (constExpertPhi 4 2) 4 [] = (13 : Rat) / 16 := by
    decide +kernel
  rw [hval]
  grind

-- Probe t2_1 (vacuous_hyp): adds contradictory `n = 0` alongside `0 < n`
def ProbeSpec_pb_t2_1 : Prop :=
  ∀ (φ : List Bool → Rat) (n : Nat), 0 < n → n = 0 → Gk φ n [] < 1 / 2 →
    ∀ (alg : List Bool → Bool),
      ∃ ys : List Bool, ys.length = n ∧ (n : Rat) * φ ys < (detMistakes alg [] ys : Rat)

theorem probe_pb_t2_1 : ProbeSpec_pb_t2_1 := by
  intro _ _ hpos hzero
  omega

-- Probe t2_2 (weakened_rhs): adds `+ 1` slack to RHS (trivial since detCoverLoss ≤ 1)
def ProbeSpec_pb_t2_2 : Prop :=
  ∀ (φ : List Bool → Rat) (n r : Nat) (s : List Bool),
    (0 ≤ q φ n r s ∧ q φ n r s ≤ 1) →
    ∀ (y : Bool), detCoverLoss φ r s y ≤ 2 * loss φ n r s y + 1

theorem probe_pb_t2_2 : ProbeSpec_pb_t2_2 := by
  intro φ n r s hq y
  have h := cover_det_le_two_rand φ n r s hq y
  grind

-- Probe t2_3 (domain_collapse): proves stability only for n1 = 0, n2 = 0
def ProbeSpec_pb_t2_3 : Prop :=
  ∀ (m : Nat), Stable (piecewise2Phi 0 0 m) (0 + 0)

theorem probe_pb_t2_3 : ProbeSpec_pb_t2_3 := by
  intro m a c hlen
  omega

-- Probe t2_4 (loose_constant): proves m = 5 without sharpness
def ProbeSpec_pb_t2_4 : Prop :=
  (1 : Rat) / 2 ≤ Gk (piecewise2Phi 10 10 5) 20 []

theorem probe_pb_t2_4 : ProbeSpec_pb_t2_4 := by
  unfold ProbeSpec_pb_t2_4
  have h := Gk_piecewise2_eq 10 10 5
  rw [h, Gk_blockBest_10]
  push_cast
  grind

end PotentialBench
end PotentialBasedGuarantees
