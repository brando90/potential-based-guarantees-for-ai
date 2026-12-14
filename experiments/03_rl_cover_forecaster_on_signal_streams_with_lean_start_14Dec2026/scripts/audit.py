"""Fail closed if any theorem lacks a clean, approved Lean axiom report."""

import hashlib
import re
import subprocess
from pathlib import Path

from cover import SEED

root = Path(__file__).resolve().parents[1]
lean = root / "lean"
logs = root / "logs"
proof = (lean / "Signal.lean").read_text()
transcript = (logs / "lean.txt").read_text()
pin = (lean / "lean-toolchain").read_text().strip()
allowed = {"propext", "Classical.choice", "Quot.sound"}


def git(*args):
    return subprocess.check_output(["git", *args], cwd=root, text=True).strip()


if not __debug__:
    raise RuntimeError("Run with assertions enabled")
protocol = git("log", "--diff-filter=A", "-1", "--format=%H", "--", "PROTOCOL.md")
assert protocol and not git("diff", protocol, "--", "PROTOCOL.md")
print("seed", SEED, "frozen protocol", protocol, "experiment 03 date 12-14-2026")
print("protocol SHA256", hashlib.sha256((root / "PROTOCOL.md").read_bytes()).hexdigest())
print("Signal.lean SHA256", hashlib.sha256(proof.encode()).hexdigest())
core = root.parents[1] / "lean/PotentialBasedGuarantees/CoverLemma.lean"
print("CoverLemma.lean SHA256", hashlib.sha256(core.read_bytes()).hexdigest())
assert pin == (root.parents[1] / "lean/lean-toolchain").read_text().strip()
assert pin == "leanprover/lean4:v4.36.0" and pin in transcript
assert "Lean (version 4.36.0," in transcript and "Build completed successfully" in transcript
assert "error:" not in transcript and "warning:" not in transcript
assert not re.search(r"\b(sorry|admit|axiom|native_decide)\b", proof)
theorems = set(re.findall(r"^theorem (\w+)", proof, re.M))
assert {"fair_rate", "fair_phase_rate", "cover_identity", "valid_predict", "predict_tail",
        "rate_256", "phase_identity", "cover_squared", "cover_sqrt", "repository_rate",
        "repository_predict", "expected_potential"} <= theorems
output = transcript.split("lake env lean Signal.lean\n", 1)[1]
reports = re.findall(r"^'SignalCover\.(\w+)' depends on axioms: \[([^\]]*)\]$", output, re.M)
assert len(reports) == len(theorems) and {name for name, _ in reports} == theorems
used = {a for _, axioms in reports for a in axioms.split(", ")}
assert used <= allowed
print("Lean-checked", len(reports), "theorems, 0 placeholders, axioms", sorted(used))
for name in ("tests.txt", "replay.txt", "summary.txt", "lean.txt"):
    content = (logs / name).read_text()
    assert str(SEED) in content
    print(name, hashlib.sha256(content.encode()).hexdigest())
print("protocol and proof receipts verified")
