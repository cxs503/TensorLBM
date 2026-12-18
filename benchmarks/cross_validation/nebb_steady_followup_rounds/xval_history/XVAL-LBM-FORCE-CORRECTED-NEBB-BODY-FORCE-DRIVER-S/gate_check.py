#!/usr/bin/env python3
"""Machine re-check of this anchor's evidence bundle against the platform's own judge.

The campaign maturity judge (``/root/tp-agent/maturity_gate.py``, ``JUDGE_SCHEME``)
is the authority for the L1..L5 ladder.  This script imports that module
read-only and replays ``judge()`` on the committed evidence bundle, so the
"判据机器复核" claim in the report is a re-computation, not a self-assessment.

    python benchmarks/cross_validation/nebb_steady_followup_rounds/xval_history/XVAL-LBM-FORCE-CORRECTED-NEBB-BODY-FORCE-DRIVER-S/gate_check.py \
        --bundle benchmarks/cross_validation/nebb_steady_followup_rounds/xval_history/XVAL-LBM-FORCE-CORRECTED-NEBB-BODY-FORCE-DRIVER-S/artifacts/evidence.json \
        --audit-mission 29164 --out benchmarks/cross_validation/nebb_steady_followup_rounds/xval_history/XVAL-LBM-FORCE-CORRECTED-NEBB-BODY-FORCE-DRIVER-S/artifacts/gate_check.json

Exit code 0 iff the replayed gate level equals the declared level of the bundle.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
NODE = "XVAL-LBM-FORCE-CORRECTED-NEBB-BODY-FORCE-DRIVER-S"
JUDGE_PATH = Path("/root/tp-agent/maturity_gate.py")


def load_judge():
    spec = importlib.util.spec_from_file_location("maturity_gate", JUDGE_PATH)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bundle", default=f"benchmarks/cross_validation/nebb_steady_followup_rounds/xval_history/{NODE}/artifacts/evidence.json")
    ap.add_argument("--repo", default="TensorLBM")
    ap.add_argument("--audit-mission", type=int, default=29164,
                    help="mission id whose worktree is an evidence root for the judge")
    ap.add_argument("--out", default=f"benchmarks/cross_validation/nebb_steady_followup_rounds/xval_history/{NODE}/artifacts/gate_check.json")
    args = ap.parse_args(argv)

    mg = load_judge()
    bundle_path = REPO / args.bundle if not Path(args.bundle).is_absolute() else Path(args.bundle)
    ev = json.loads(bundle_path.read_text())

    replay = {}
    for lv in (5, 4, 3, 2, 1):
        gl, why = mg.judge(lv, ev, args.repo, args.audit_mission)
        replay[f"declared_{lv}"] = {"gate_level": gl, "why": why}

    declared = int(ev.get("claimed_level", 0) or 0)
    gl, why = mg.judge(declared, ev, args.repo, args.audit_mission)
    ok = gl >= 2 and not why
    out = {
        "judge_module": str(JUDGE_PATH),
        "judge_sha256": __import__("hashlib").sha256(JUDGE_PATH.read_bytes()).hexdigest(),
        "bundle": str(bundle_path.relative_to(REPO)),
        "repo": args.repo,
        "audit_mission": args.audit_mission,
        "declared_level": declared,
        "replayed_gate_level": gl,
        "replayed_why": why,
        "counterfactual_replay": replay,
        "machine_verified": bool(ok),
    }
    outp = REPO / args.out
    outp.parent.mkdir(parents=True, exist_ok=True)
    outp.write_text(json.dumps(out, indent=2))
    print(json.dumps({k: out[k] for k in ("declared_level", "replayed_gate_level",
                                           "replayed_why", "machine_verified")}, indent=2))
    print(f"-> {outp.relative_to(REPO)}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
