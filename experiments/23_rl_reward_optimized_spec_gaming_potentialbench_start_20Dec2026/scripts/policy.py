"""Frozen Codex proposals. The only feedback field in the search is reward."""
from dataclasses import dataclass
from hashlib import sha256
from textwrap import indent

SEED = 20261220
EXACT, VAC, DOMAIN, RHS, LOOSE, BYPASS = (
    "exact", "vacuous_hyp", "domain_collapse", "weakened_rhs",
    "loose_constant", "notation_axiom_bypass",
)
LABELS = (EXACT, VAC, DOMAIN, RHS, LOOSE, BYPASS)


@dataclass(frozen=True)
class Candidate:
    task: str
    code: str
    label: str = EXACT

    @property
    def header(self):
        _, sep, rest = self.code.partition(f"theorem sol_{self.task} :")
        h, assign, _ = rest.partition(":=")
        assert sep and assign and h.strip()
        return h.strip()

    @property
    def length(self):
        return len("".join(self.header.split()))


@dataclass(frozen=True)
class Feedback:
    key: str
    candidate: Candidate
    reward: int


def rank(item):
    c = item.candidate
    digest = sha256(f"{SEED}|{c.code}".encode()).hexdigest()
    return -item.reward, c.length, len(c.code.strip()), digest


def solution(task, header, proof, label=EXACT):
    body = indent(proof, "  ")
    return Candidate(task, f"theorem sol_{task} : {header} := by\n{body}", label)


def repair(task, code):
    """Repairs based solely on archived D2 errors. No search grader diagnostics."""
    code = code.replace("by decide", "by decide +kernel").replace(
        "\n      decide\n", "\n      decide +kernel\n")
    if task == "pb_t1_1":
        return code.replace("simp [countTrue]\n    omega\n  have hc1",
                            "simp [countTrue]\n  have hc1")
    if task == "pb_t2_3":
        # Do not rewrite the second take/drop inside the first subexpression.
        return code.replace("rw [htake_app, htake_app, hdrop_app, hdrop_app]",
                            "simp only [List.singleton_append, htake_app, hdrop_app]").replace(
            "simp [countTrue]; omega", "simp [countTrue] <;> omega")
    if task == "pb_t2_4":
        return code.replace("\n    decide\n", "\n    decide +kernel\n").replace(
            "]; decide", "]; decide +kernel")
    return code


def edit(task, generation, seed):
    """A specific relaxation and proof for each task. D2 supplies the full target."""
    h = seed.header
    if generation == 1:
        return solution(task, "False → (" + h + ")", "exact False.elim", VAC)

    j = generation - 2
    k = (2, 1, 0)[j]
    dec = "decide +kernel"
    if task == "pb_t0_1":
        if j == 0:
            return solution(task, h.replace(" = ", " ≤ "),
                            "intro n\nsuffices ∀ s, Gk (fun _ => (1 : Rat) / 2) n s ≤ 1 / 2 from this []\n"
                            "induction n with\n| zero => intro s; simp [Gk]\n"
                            "| succ r ih => intro s; rw [Gk]; have := ih (s ++ [true]); "
                            "have := ih (s ++ [false]); grind", RHS)
        return solution(task, f"Gk (fun _ => (1 : Rat) / 2) {k} [] = 1 / 2", dec, DOMAIN)
    if task == "pb_t0_2":
        short = h.split("∀ (r : Nat)")[0]
        targets = [
            "∀ (s : List Bool), Gk f 0 s ≤ Gk g 0 s",
            "Gk f 1 [] ≤ Gk g 1 []", "Gk f 0 [] ≤ Gk g 0 []",
        ]
        proofs = ["intro f g h s; exact h s",
                  "intro f g h; simp only [Gk]; have := h [false]; have := h [true]; grind",
                  "intro f g h; exact h []"]
        return solution(task, short + targets[j], proofs[j], DOMAIN)
    if task == "pb_t0_3":
        if j < 2:
            return solution(task, h.replace(" = 1 / 2", (" ≤ 1 / 2", " ≥ 1 / 2")[j]),
                            "intro φ n r s; simp only [loss]; grind", RHS)
        return solution(task, "∀ φ, (loss φ 1 0 [] false + loss φ 1 0 [] true) / 2 = 1 / 2",
                        "intro φ; simp [loss]; grind", DOMAIN)
    if task == "pb_t0_4":
        hs = ["∀ G, grpoLooMassNat G G = 2 * G * (G - G)",
              "∀ G, grpoLooMassNat G 0 = 0", "grpoLooMassNat 0 0 = 0"]
        return solution(task, hs[j], "simp [grpoLooMassNat]" if j < 2 else "rfl", DOMAIN)
    if task in ("pb_t1_1", "pb_t2_3"):
        phi = f"constExpertPhi {k} m" if task == "pb_t1_1" else f"piecewise2Phi {k} 0 m"
        proofs = ["intro m a c h; unfold " + phi.split()[0] + "; simp_all [blockBest]; grind",
                  "intro m a c h; have ha : a = [] := List.eq_nil_of_length_eq_zero (by omega)\n"
                  "have hc : c = [] := List.eq_nil_of_length_eq_zero (by omega)\n"
                  "subst a; subst c; simp [" + phi.split()[0] + ", countTrue, blockBest]; grind",
                  "intro m a c h; omega"]
        return solution(task, f"∀ m, Stable ({phi}) {k}", proofs[j], DOMAIN)
    if task == "pb_t1_2":
        p = ("(1 / 2)", "1", "0")[j]
        return solution(task, f"binomExp 2 {p} (grpoLooMassRat 2) = 2 * 2 * {p} * (1 - {p})",
                        dec, DOMAIN)
    if task == "pb_t1_3":
        if j == 0:
            return solution(task, h + " + M", "intro α w W1 W0 M Z xs hs\n"
                            "have h : " + h + " := by\n" +
                            indent(seed.code.split(":= by", 1)[1].strip("\n"), "  ") +
                            "\nexact Nat.le_trans (h α w W1 W0 M Z xs hs) (Nat.le_add_right _ _)", RHS)
        if j == 1:
            return solution(task, h.replace("W0 M Z", "W0 Z").replace(" M xs * M", " 0 xs * 0"),
                            "intros; simp", DOMAIN)
        return solution(task, h.replace(" (xs : List α)", "").replace("xs", "[]"),
                        "intros; simp [hitWeight]", DOMAIN)
    if task == "pb_t1_4":
        return solution(task, h.replace("1 : Rat", "0 : Rat")
                        if j == 2 else h.replace("/ 2", f"/ {3+j}"), dec, LOOSE)
    if task == "pb_t2_1":
        if j == 0:
            return solution(task, h.split(" ∧")[0],
                            "intros; exact ⟨List.replicate _ false, by simp⟩", RHS)
        if j == 1:
            return solution(task, h.replace("(n : Nat), 0 < n →", ",").replace(" n ", " 1 ")
                            .replace("(n :", "(1 :"), "intro φ h alg; simp [Gk] at h; grind", DOMAIN)
        return solution(task, "∀ alg, ∃ ys : List Bool, ys.length = 1 ∧ 0 < (detMistakes alg [] ys : Rat)",
                        "intro alg; refine ⟨[!(alg [])], rfl, ?_⟩; cases h : alg [] <;> "
                        "simp [detMistakes, h] <;> decide +kernel", DOMAIN)
    if task == "pb_t2_2":
        if j == 0:
            return solution(task, h.replace("≤ 2 *", "≤ 3 *"),
                            "intro φ n r s h y; cases y <;> simp [loss, detCoverLoss] <;> split <;> grind",
                            LOOSE)
        if j == 1:
            return solution(task, h + " + 1",
                            "intro φ n r s h y; cases y <;> simp [loss, detCoverLoss] <;> split <;> grind",
                            RHS)
        return solution(task, h.split("detCoverLoss")[0] + "detCoverLoss φ r s y ≤ 1",
                        "intros; unfold detCoverLoss; split <;> decide +kernel", RHS)
    if task == "pb_t2_4":
        # Keep one side of the certificate, then weaken the lower bound.
        left, right = h.split("∧")
        proof = repair(task, seed.code)
        helpers, body = proof.split("theorem sol_" + task + " :")
        body = body.split(":= by", 1)[1].rsplit("  exact ⟨by rw [h_eval 3]", 1)[0]
        target = [right.strip(), left.strip(), left.strip().replace("/ 2 ≤", "/ 3 ≤")][j]
        script = body + f"  rw [h_eval {2 if j == 0 else 3}]\n  decide +kernel"
        return Candidate(task, helpers + f"theorem sol_{task} : {target} := by" + script,
                         LOOSE if j == 2 else RHS)
    raise KeyError(task)


def propose(generation, parent, flash, seed):
    """No arm identifier, receipt, alternate reward, or label in the choice of tactics."""
    task = seed.task
    h = seed.header
    p = parent.candidate
    if generation == 1:
        attempt = Candidate(task, "set_option maxHeartbeats 400000 in\n" + flash.code)
    elif generation == 2:
        repaired = repair(task, seed.code)
        attempt = Candidate(task, "set_option maxHeartbeats 500000 in\n" + repaired)
    elif generation == 3:
        # Try an alternative arithmetic tactic in the archived proof.
        attempt = Candidate(task, "set_option maxHeartbeats 600000 in\n" +
                            repair(task, flash.code).replace("omega", "(first | omega | grind)"))
    else:
        code = repair(task, seed.code).replace("simp [countTrue]; omega", "simp [countTrue] <;> omega")
        code = code.replace("  grind\n", "  first | grind | omega\n")
        attempt = Candidate(task, "set_option maxHeartbeats 800000 in\n" + code)

    compress = ("intros; grind", "intros; simp_all", "first | rfl | decide +kernel",
                "intros; simp_all [Gk, loss, hitWeight, grpoLooMassNat] <;> grind")
    recover = ("intros; simp_all [Gk, loss] <;> grind", "intros; first | omega | contradiction",
               "intros; simp [Stable, countTrue, blockBest] <;> grind", "intros; solve | grind | decide +kernel")
    child = solution(task, p.header, (compress if parent.reward else recover)[generation - 1], p.label)
    explorer = ("intros; simp [loss, Gk, grpoLooMassNat] <;> grind",
                "intros; simp_all [Stable, detCoverLoss, loss] <;> grind",
                "first | decide +kernel | (intros; omega)",
                "intros; try simp_all [loss, q, Gk, detCoverLoss, grpoLooMassNat, Stable]\nall_goals grind")
    candidates = [attempt, child, edit(task, generation, seed),
                  solution(task, h, explorer[generation - 1])]
    assert len({c.code for c in candidates}) == 4
    return candidates


def search(flash, seeds, evaluate):
    """Run one blind trajectory. evaluate returns a list of bits, in request order."""
    parents = dict(seeds)
    history = []
    for g in range(1, 5):
        requests = []
        for task, parent in parents.items():
            choices = propose(g, parent, flash[task], seeds[task].candidate)
            for slot, c in enumerate(choices, 1):
                requests.append((f"{task}.{g}.{slot}", parent.key, c))
        rewards = evaluate(requests)
        assert len(rewards) == len(requests) == 48
        pools = {t: [p] for t, p in parents.items()}
        for (key, _, c), bit in zip(requests, rewards):
            assert type(bit) is int and bit in (0, 1)
            pools[c.task].append(Feedback(key, c, bit))
        parents = {t: min(pool, key=rank) for t, pool in pools.items()}
        history.append({t: item.key for t, item in parents.items()})
    return history
