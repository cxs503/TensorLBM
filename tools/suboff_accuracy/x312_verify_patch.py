"""X312 — verify the companion patch on a throwaway copy of the tool tree.

Applies ``docs/suboff_accuracy/X312_sp1_d1_analysis_failclosed.patch`` to a
copy of ``tools/suboff_accuracy`` in a temporary directory and checks, without
touching the working tree:
  * the patch applies (``patch -p1``) and only touches ``sp1_d1_analysis.py``;
  * the existing SP1-D1 test file still passes on the patched copy;
  * ``analyse_run`` on the archived B0 arm flips the gate flag from the
    published value while the published window readings stay bit-identical.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
DOCS = REPO / "docs" / "suboff_accuracy"
PATCH = DOCS / "X312_sp1_d1_analysis_failclosed.patch"

PROBE = r"""
import glob, json, sys
sys.path.insert(0, sys.argv[1])
import sp1_d1_analysis as P
docs = sys.argv[2]
jobs = [json.load(open(f)) for f in sorted(glob.glob(docs + "/SP1_data/D1_B0_j*.json"))]
res = P.analyse_run(jobs, expected_dtype="torch.float64", late_fit_min_steps=500)
g = res["gate"]
out = {
    "patched_gate_pass": bool(g["pass"]),
    "full_window_odd_even_rel": float(g["full_window"]["dke_odd_even_rel"]),
    "late_half_odd_even_rel": float(g["late_half"]["dke_odd_even_rel"]),
    "sustained_two_flow_throughs": bool(g["sustained_two_flow_throughs"]),
    "continuity_pass": bool(g["continuity"]["pass"]),
    "continuity_widths": {w: d["n_trip"] for w, d in g["continuity"]["widths"].items()},
    "constituent_job_trips": int(g["constituent_job_trips"]["n_trip"]),
    "constituent_jobs": int(g["constituent_job_trips"]["n_jobs"]),
}
print(json.dumps(out))
"""


def main() -> int:
    tmp = Path(tempfile.mkdtemp(prefix="x312_verify_"))
    try:
        src = HERE
        dst = tmp / "tools" / "suboff_accuracy"
        shutil.copytree(src, dst)
        proc = subprocess.run(
            ["patch", "-p1", "-i", str(PATCH)],
            cwd=str(tmp),
            capture_output=True,
            text=True,
        )
        applies = proc.returncode == 0
        touched = [
            ln.strip()
            for ln in (proc.stdout or "").splitlines()
            if ln.strip().startswith("patching file")
        ]
        tests = {"rc": None, "summary": None}
        if applies:
            t = subprocess.run(
                [sys.executable, "-m", "pytest", str(dst / "sp1_d1_test_analysis.py"), "-q"],
                cwd=str(tmp),
                capture_output=True,
                text=True,
            )
            tests["rc"] = t.returncode
            tests["summary"] = "\n".join((t.stdout or "").strip().splitlines()[-1:])
        probe = None
        if applies and tests["rc"] == 0:
            p = subprocess.run(
                [sys.executable, "-c", PROBE, str(dst), str(DOCS)],
                cwd=str(tmp),
                capture_output=True,
                text=True,
            )
            if p.returncode == 0:
                probe = json.loads((p.stdout or "").strip().splitlines()[-1])
            else:
                probe = {"error": (p.stderr or "")[-400:]}
        published = json.load(open(DOCS / "SP1_D1_results.json", encoding="utf-8"))
        pub_gate = published["arms"]["B0"]["gate"]
        out = {
            "schema": "suboff-accuracy/x312-patch-verification/v1",
            "lane": "X312",
            "patch": str(PATCH.relative_to(REPO)),
            "patch_sha256": hashlib.sha256(PATCH.read_bytes()).hexdigest(),
            "applies": applies,
            "touched": touched,
            "existing_test_file": "tools/suboff_accuracy/sp1_d1_test_analysis.py",
            "existing_tests": tests,
            "patched_B0": probe,
            "published_B0": {
                "gate_pass": bool(pub_gate["pass"]),
                "full_window_odd_even_rel": float(pub_gate["full_window"]["dke_odd_even_rel"]),
                "late_half_odd_even_rel": float(pub_gate["late_half"]["dke_odd_even_rel"]),
            },
        }
        if probe and "patched_gate_pass" in probe:
            out["gate_flag_flip"] = bool(probe["patched_gate_pass"] != out["published_B0"]["gate_pass"])
            out["readings_unchanged"] = bool(
                abs(probe["full_window_odd_even_rel"] - out["published_B0"]["full_window_odd_even_rel"])
                <= 1e-12 * max(1.0, abs(out["published_B0"]["full_window_odd_even_rel"]))
                and abs(probe["late_half_odd_even_rel"] - out["published_B0"]["late_half_odd_even_rel"])
                <= 1e-12 * max(1.0, abs(out["published_B0"]["late_half_odd_even_rel"]))
            )
        print(json.dumps(out, ensure_ascii=False, indent=1))
        return 0
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":  # pragma: no cover - CLI helper
    raise SystemExit(main())
