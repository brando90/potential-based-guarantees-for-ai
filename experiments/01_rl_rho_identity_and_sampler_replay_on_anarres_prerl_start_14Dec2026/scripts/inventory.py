"""Check eligibility for replay without sampling anything. Only aggregate output."""
from collections import Counter
import json
import re

from identity import SCALES, jsonl
from regression import HOME, ROOT, STUDY, REV, git, start

TARGET = 4000


def report():
    start()
    print("Study README", next(line for line in (ROOT / "README.md").read_text().splitlines()
                               if "4,000 candidate prompts" in line))
    files = git("ls-tree", "-r", "--name-only", REV).decode().splitlines()
    print("Public repository paths", len(files))
    prefix = str(STUDY) + "/"
    paths = [p[len(prefix):] for p in files if p.startswith(prefix)]
    manifest = [s.split("  ", 1)[1] for s in (ROOT / "MANIFEST.sha256").read_text().splitlines()]
    assert set(paths) == set(manifest) | {"MANIFEST.sha256"}
    print("MANIFEST.sha256 covers study tree apart from itself")
    print("Study data and results, file counts")
    for folder, count in sorted(Counter("/".join(p.split("/")[:-1]) for p in paths
                                        if p.startswith(("data/", "results/"))).items()):
        print(folder, count)
    print("Selector inputs matching stage0, stage_a/b/c or shortlist patterns in tree",
          [p for p in files if re.search(r"/(stage0|stage_[abc]|shortlist)/|_stage_b_unique_union|openr1_v4_stage0", p)])
    print("Archive or columnar data paths in the mathematics study",
          [p for p in paths if re.search(r"[.](gz|bz2|xz|zip|zst|tar|arrow|parquet|npz|sqlite)$", p)])
    for field in ("math_correct", "openr1:", "v4_abc_selection", "prerl_measurements"):
        hits = git("grep", "-ilF", field, REV, "--").decode().splitlines()
        names = [name.split(":", 1)[1] for name in hits]
        print(field, "public repo hits", len(names),
              "outside study", sum(not p.startswith(prefix) for p in names))
        print("  excluding quadrant probes and manifests:",
              [p.removeprefix(prefix) for p in names
               if not p.startswith((prefix+"data/prerl_measurements/", prefix+"data/training_cells/"))])
    print("train scale | cells | response rows | probe IDs | manifest IDs | joined | required | shortfall")
    missing = []
    for scale, model in SCALES.items():
        probes = sorted((ROOT / "data/prerl_measurements" / scale).glob("*.json"))
        responses = [row for path in probes for row in json.loads(path.read_text())["detail"]]
        probe_ids = {r["example_id"] for r in responses}
        short = "1p7" if scale == "1p7b" else scale
        prompts = [r for p in sorted((ROOT / "data/training_cells").glob(short + "_*.jsonl")) for r in jsonl(p)]
        assert all({"prompt", "problem_type", "source"} <= p.keys() for p in prompts)
        assert all({"num_tokens", "truncated", "math_correct", "math_parseable"} <= r.keys() for r in responses)
        manifest_ids = {r["example_id"] for r in prompts}
        joined = len(probe_ids & manifest_ids)
        print(f"{model} | {len(probes)} | {len(responses)} | {len(probe_ids)} | {len(manifest_ids)} | "
              f"{joined} | {TARGET} | {TARGET-joined}")
        if joined < TARGET:
            missing.append(model)
        if scale == "14b":
            extra = ROOT / "results/independent_candidate/14b_uniform_v4_256_manifest.json"
            uniform = json.loads(extra.read_text())
            selected = {r["example_id"] for r in uniform["selected"]}
            print("14B independent_candidate IDs", len(selected), "new IDs", len(selected - probe_ids),
                  "source counts", uniform["counts"])
    protocol = (HOME / "PROTOCOL.md").read_text()
    for line in protocol.splitlines():
        if line.startswith(("**C. Sampling", "Average each set metric", "- H2 requires")):
            print("planned:", line)
    if missing:
        print("C BLOCKED / H2 NOT_ESTABLISHED", ", ".join(missing),
              "eligible sets drawn=0 bootstrap replicates=0")
        return 2
    print("Pool count requirement met. Verify the complete join and split before replay.")
    return 0


if __name__ == "__main__":
    raise SystemExit(report())
