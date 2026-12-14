"""Read only the public mathematics pre-RL release. Never emit prompt records."""

import csv
import hashlib
import json
import subprocess
from collections import defaultdict
from fractions import Fraction
from pathlib import Path

from cover import N

ROOT = Path(__file__).resolve().parents[1]
CLONE = ROOT / "data_local/anarres"
PIN = "67e10457d40edca9efaaf5673f31fb3a83523ce0"
STUDY = CLONE / "experiments/mathematics/environment-utility"
DATA = STUDY / "data/prerl_measurements"
SCALES = ("1p7b", "4b", "8b", "14b")
CELLS = {a[0].upper() + b[0].upper(): f"{a}_mixed_{b}_adm"
         for a in ("high", "low") for b in ("high", "low")}
G = 8


def admitted_mass(rows):
    """Exactly G times the released absolute centered admitted mass."""
    assert len(rows) == G and len({r["sample_index"] for r in rows}) == G
    assert all(type(r[k]) is bool for r in rows for k in ("math_correct", "truncated"))
    hits = sum(r["math_correct"] for r in rows)
    mass = sum(abs(G * int(r["math_correct"]) - hits) for r in rows if not r["truncated"])
    mixed = 0 < hits < G
    assert (mass > 0) == (mixed and any(not r["truncated"] for r in rows))
    return mass, mixed


def extract(payload):
    groups = [g["example_id"] for g in payload["groups"]]
    rows = defaultdict(list)
    for row in payload["detail"]:
        rows[row["example_id"]].append(row)
    assert len(set(groups)) == len(groups) and set(rows) == set(groups)
    masses, mixed = zip(*(admitted_mass(rows[key]) for key in groups))
    bits = [int(x > 0) for x in masses]
    return bits, Fraction(sum(masses), G), sum(mixed), list(rows) == groups


def streams():
    sha = subprocess.check_output(["git", "-C", CLONE, "rev-parse", "HEAD"], text=True).strip()
    assert sha == PIN
    manifest_file = STUDY / "MANIFEST.sha256"
    pinned = subprocess.check_output(["git", "-C", CLONE, "show",
                                      f"{PIN}:{manifest_file.relative_to(CLONE)}"])
    manifest = {path: digest for digest, path in
                (line.split(maxsplit=1) for line in pinned.decode().splitlines())}

    def checked(path):
        raw = path.read_bytes()
        assert hashlib.sha256(raw).hexdigest() == manifest[str(path.relative_to(STUDY))]
        return raw.decode()

    summary = checked(STUDY / "results/mechanism/prerl_rho_h.csv")
    reference = {(r["scale"], r["cell"]): Fraction(r["admitted_advantage_mass"])
                 for r in csv.DictReader(summary.splitlines())}
    assert set(DATA.glob("*/*.json")) == {
        DATA / scale / (name + ".json") for scale in SCALES for name in CELLS.values()
    }
    for scale in SCALES:
        seen = set()
        for cell, name in CELLS.items():
            path = DATA / scale / (name + ".json")
            data = json.loads(checked(path))
            bits, total, mixed, aligned = extract(data)
            assert len(bits) == N and total == reference[scale, name]
            ids = {g["example_id"] for g in data["groups"]}
            assert not seen.intersection(ids)
            seen.update(ids)
            yield scale, cell, bits, dict(mixed=mixed, admitted=sum(bits), mass=float(total),
                                         detail_order_matches=aligned,
                                         bit_sha256=hashlib.sha256(bytes(bits)).hexdigest())
