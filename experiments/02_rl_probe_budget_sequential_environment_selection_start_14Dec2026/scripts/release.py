"""Hash the public source and run unmodified upstream commands, one split at a time."""
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "data_local"
REPO = CACHE / "anarres"
PIN = "67e10457d40edca9efaaf5673f31fb3a83523ce0"
STUDY = REPO / "experiments/mathematics/environment-utility"
PROS = STUDY / "results/prospective"
STREAMS = STUDY / "data/prerl_measurements"
BASE_SEED = 20261214
SPLITS = {"1p7": "train", "4b": "train", "8b": "validation", "14b": "test"}


def load(p):
    return json.loads(p.read_text())


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def git(*args, cwd=ROOT):
    return subprocess.check_output(["git", *args], cwd=cwd, text=True).strip()


def start(mode):
    os.chdir(ROOT)
    assert __debug__ and mode in ("development", "test")
    assert git("rev-parse", "HEAD", cwd=REPO) == PIN
    assert not git("status", "--porcelain", "--untracked-files=no", cwd=REPO)
    if mode == "test":
        # Require committed analysis in this working copy before opening test.
        for f in ("logs/development.json", "logs/development.txt", "logs/release_development.txt",
                  "PROTOCOL.md", "scripts/replay.py", "scripts/release.py", "scripts/bets.cpp"):
            assert git("rev-parse", "HEAD:./" + f) == git("hash-object", f)
        assert list(load(Path("logs/development.json"))["scales"]) == list(SPLITS)[:3]
        print("Committed development receipt", git("rev-parse", "HEAD:./logs/development.json"))
    print("source", PIN, "phase", mode, "base seed", BASE_SEED, "Python", platform.python_version(),
          "NumPy", np.__version__, platform.system(), platform.machine(), "CPU only", flush=True)


def upstream(name, *args):
    cmd = [sys.executable, "-B", str((STUDY / "scripts" / name).relative_to(ROOT)), *map(str, args)]
    print("python", *cmd[1:], flush=True)
    rc = subprocess.run(cmd).returncode
    print(name, "exit", rc, flush=True)
    return rc


def run(mode):
    start(mode)
    records = {}
    for line in (STUDY / "MANIFEST.sha256").read_text().splitlines():
        h, f = line.split("  ", 1)
        if mode == "development" and ("14b" in f or "independent_candidate" in f):
            continue
        assert digest(STUDY / f) == h, f
        records[f] = h
    print("SHA256 verified", len(records), "release files")
    slots = ("14b",) if mode == "test" else ("1p7b_4b", "8b")
    for slot in slots:
        small = slot == "1p7b_4b"
        if small:
            # The upstream script reads this argument only to record its hash.
            # Use an inventory of the measured inputs, never a simulated preregistration.
            root = CACHE / "gate_inputs"
            root.mkdir(exist_ok=True)
            for alias, folder in (("1p7", "1p7b"), ("4b", "4b")):
                link = root / alias
                if not link.exists():
                    link.symlink_to(os.path.relpath(STREAMS / folder, root))
                assert link.resolve() == STREAMS / folder
            manifest = root / "measured_file_hashes.json"
            subset = {f: h for f, h in records.items() if f.startswith(
                ("data/prerl_measurements/1p7b/", "data/prerl_measurements/4b/"))}
            assert len(subset) == 8
            manifest.write_text(json.dumps(subset, sort_keys=True))
            print("Local measured input inventory only. Upstream bootstrap seeds 2609041501 2609041502")
            script = "evaluate_v4_stage_d_gate.py"
        else:
            root = STREAMS / slot
            manifest = PROS / (slot + "_stage_d_manifest.json")
            script = f"evaluate_{slot}_stage_d.py"
            print("Upstream bootstrap seed", load(manifest)["decision"]["bootstrap_seed"])
        output = Path("data_local") / (slot + "_gate.json")
        rc = upstream(script, "--scored-root", root.relative_to(ROOT), "--manifest",
                      manifest.relative_to(ROOT), "--output", output)
        assert rc in (0, 20)
        gate = load(output)
        assert (rc == 0) == (gate["status"] == "PROMOTE")
        if small:
            print(json.dumps(gate, indent=2))
            for x in gate["scales"].values():
                assert x["integrity_pass"]
        else:
            original = load(PROS / (slot + "_stage_d_decision.json"))
            for key in ("status", "integrity_pass", "balance_pass", "admissibility_main_effect",
                        "admissibility_one_sided_90_bounds", "max_binary_success_smd",
                        "max_success_spread", "mixed_main_effect"):
                assert gate[key] == original[key], key
            assert gate["integrity_pass"]
            print(slot, "gate equals released decision and numerical checks")
    if mode == "test":
        assert upstream("inspect_release.py") == 0


if __name__ == "__main__":
    run(sys.argv[1])
