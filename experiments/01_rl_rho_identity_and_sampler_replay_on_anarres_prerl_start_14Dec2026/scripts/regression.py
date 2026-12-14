"""Run Anarres entry points first, then validate their outputs and release inputs."""
import csv
import hashlib
import os
from pathlib import Path
import platform
import random
import subprocess
import sys

HOME = Path(__file__).resolve().parents[1]
REPO = HOME / "data_local/anarres"
STUDY = Path("experiments/mathematics/environment-utility")
ROOT = REPO / STUDY
REV = "67e10457d40edca9efaaf5673f31fb3a83523ce0"
SEED = 20261214
TABLE = Path("results/mechanism/prerl_rho_h.csv")


def git(*args):
    return subprocess.check_output(["git", *args], cwd=REPO)


def original(path):
    return git("show", f"{REV}:{STUDY / path}")


def start():
    if not __debug__:
        raise RuntimeError("Do not disable validation with -O")
    random.seed(SEED)
    print(f"seed={SEED} deterministic CPU {platform.machine()} {platform.system()} "
          f"Python {platform.python_version()}")
    print(f"Anarres {REV} / {STUDY}")
    assert git("rev-parse", "HEAD").decode().strip() == REV


def run():
    start()
    output = []
    for name in ("summarize_prerl.py", "reproduce_tables.py"):
        path = Path("scripts", name)
        assert (ROOT / path).read_bytes() == original(path)
        print(f"$ python3 {path}", flush=True)
        result = subprocess.run([sys.executable, str(path)], cwd=ROOT, text=True,
                                stdout=subprocess.PIPE, env={**os.environ, "PYTHONHASHSEED": str(SEED)})
        print(result.stdout, end="")
        result.check_returncode()
        output.append(result.stdout.splitlines())

    frozen, generated = original(TABLE), (ROOT / TABLE).read_bytes()
    for tag, data in (("published", frozen), ("regenerated", generated)):
        print(f"{tag} {TABLE} SHA-256 {hashlib.sha256(data).hexdigest()}")
    print(f"byte_identical={frozen == generated}")
    assert len(output[0][1:]) == 16
    g1, g4 = output[1][1:5], output[1][7:]
    with (ROOT / "results/g4/endpoint_summary.csv").open() as f:
        policies = list(csv.DictReader(f))
    assert [line.split(":")[0].strip() for line in g1] == ["1p7", "4b", "8b", "14b"]
    assert all(all(f"{key}=" in line for key in ("HH", "HL", "LH", "LL")) for line in g1)
    assert [line.split()[:2] for line in g4] == [[r["scale"], r["policy"]] for r in policies]
    print(f"endpoint coverage G=1 step=128 cells={4 * len(g1)} G=4 policies={len(g4)}")
    manifest = original("MANIFEST.sha256").decode().splitlines()
    for line in manifest:
        digest, name = line.split("  ", 1)
        payload = frozen if name == str(TABLE) else (ROOT / name).read_bytes()
        assert hashlib.sha256(payload).hexdigest() == digest, name
    print(f"manifest OK files={len(manifest)} (immutable mechanism table)")
    assert frozen == generated


if __name__ == "__main__":
    run()
