#!/usr/bin/env python3
"""Write the run provenance of this round: which run produced which artifact.

The maturity judge only checks that the declared artifacts exist; a human (or a
later audit) needs to know *which run* produced them and whether the bytes
still match.  This script records the cluster job ids, the local stages, the
git commit and the sha256 of every declared artifact.

    PYTHONPATH=src python benchmarks/cross_validation/nebb_steady_followup_rounds/xval_history/XVAL-LBM-FORCE-CORRECTED-NEBB-BODY-FORCE-DRIVER-S/make_provenance.py \
        --cluster-jobs cj6901 cj6905 --local-stages 5-transient 6-evidence
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
NODE = "XVAL-LBM-FORCE-CORRECTED-NEBB-BODY-FORCE-DRIVER-S"
ART = REPO / "xval" / NODE / "artifacts"


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cluster-jobs", nargs="*", default=[])
    ap.add_argument("--local-stages", nargs="*", default=[])
    ap.add_argument("--out", default=f"benchmarks/cross_validation/nebb_steady_followup_rounds/xval_history/{NODE}/artifacts/run_provenance.json")
    args = ap.parse_args(argv)

    ev = json.loads((ART / "evidence.json").read_text())
    artifacts = []
    for rel in ev.get("run_artifacts", []):
        p = REPO / rel
        artifacts.append({
            "path": rel,
            "exists": p.is_file(),
            "bytes": p.stat().st_size if p.is_file() else 0,
            "sha256": sha256(p) if p.is_file() else None,
        })
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True,
                                text=True, timeout=30).stdout.strip()
        branch = subprocess.run(["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=REPO,
                                capture_output=True, text=True, timeout=30).stdout.strip()
    except Exception:
        commit, branch = None, None

    out = {
        "node": NODE,
        "mission": 29164,
        "cluster_jobs": list(args.cluster_jobs),
        "local_stages": list(args.local_stages),
        "git_commit": commit,
        "git_branch": branch,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "declared_run_artifacts": artifacts,
        "claimed_level": ev.get("claimed_level"),
        "gate_check": "benchmarks/cross_validation/nebb_steady_followup_rounds/xval_history/%s/artifacts/gate_check.json" % NODE,
        "note": ("the judge-facing paths are relative to the repository root; the sha256 column "
                 "pins the bytes that were checked"),
    }
    p = REPO / args.out
    p.write_text(json.dumps(out, indent=2))
    print(f"wrote {p.relative_to(REPO)} ({len(artifacts)} artifacts pinned)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
