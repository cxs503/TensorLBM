"""X315 — pre-registered fail-open probes P1-P6 on the merged X312 gate.

Each probe has a pre-declared expected outcome (see prereg/X315.json).  P1-P4
and P6 run against the standalone tool ``x312_failclosed_gate``; P5 applies the
companion patch to a throwaway copy and tests the patched in-tree
``continuity_gate`` to expose any guard asymmetry between the tool and the patch.
"""
from __future__ import annotations

import json
import math
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import x312_failclosed_gate as G  # noqa: E402

FT = 2000.0
GATE = 1.0e-3


def _quiet(n=4000, seed=3, amp=1.0e-6):
    rng = np.random.default_rng(seed)
    return [1.0 + amp * float(v) for v in rng.standard_normal(n)]


def _job(name, series, index=1):
    return {"name": name, "driver": {"job_index": index, "start_step": 0},
            "series": {"ke_roi": series}}


def p1_empty():
    r = G.arm_verdict([], [], FT)
    return {"probe": "P1_empty_series", "pass": r["pass"],
            "fail_reasons": r["fail_reasons"],
            "expected": "fail-closed (pass=False)",
            "verdict": "CONFIRMED_FAIL_CLOSED" if r["pass"] is False else "FAIL_OPEN_HOLE"}


def p2_single():
    r = G.arm_verdict([1.0], [], FT)
    return {"probe": "P2_single_sample", "pass": r["pass"],
            "fail_reasons": r["fail_reasons"],
            "expected": "fail-closed (pass=False)",
            "verdict": "CONFIRMED_FAIL_CLOSED" if r["pass"] is False else "FAIL_OPEN_HOLE"}


def p3_threshold_boundary():
    # construct a period-2 series whose odd_even_rel is as close to the gate as
    # possible from below/above; the strict '<' must trip at/above the gate.
    # odd_even_rel of m + a*(-1)^t with scale~m is ~2a/m (peak-to-peak / scale).
    # target 2a/m = 1e-3  ->  a = 5e-4 * m, m=1.
    a = 5.0e-4
    at_gate = [1.0 + a * (-1.0) ** t for t in range(4000)]
    v = G.window_verdict(at_gate[:250])
    # a clearly-above-gate mode must trip
    above = [1.0 + 1.0e-3 * (-1.0) ** t for t in range(4000)]
    va = G.window_verdict(above[:250])
    return {"probe": "P3_threshold_boundary",
            "at_gate_odd_even_rel": v["odd_even_rel_worst"],
            "at_gate_c1": v["criterion_1"],
            "above_gate_odd_even_rel": va["odd_even_rel_worst"],
            "above_gate_c1": va["criterion_1"],
            "expected": "strict '<': at/above gate trips (c1=False); below passes",
            "verdict": ("BOUNDARY_OK" if (v["criterion_1"] is False and va["criterion_1"] is False)
                        else "CHECK")}


def p4_job_min_samples_hole():
    # a 39-sample job (below JOB_MIN_SAMPLES=40) with a STRONG period-2 mode
    # (odd_even_rel ~ 5e-3, 5x the gate); all other jobs clean.
    good = _quiet(4000, seed=3)
    strong = [1.0 + 5.0e-3 * (-1.0) ** t for t in range(39)]
    jobs = [_job("j01_clean", good, 1), _job("j02_short_strong", strong, 2)]
    r = G.arm_verdict(good, jobs, FT, widths=(1000, 250, 100))
    j02 = [x for x in r["jobs"]["rows"] if x["name"] == "j02_short_strong"][0]
    return {"probe": "P4_job_min_samples_hole",
            "job_min_samples": G.JOB_MIN_SAMPLES,
            "j02_n_samples": j02["n_samples"], "j02_gated": j02["gated"],
            "j02_trip": j02["trip"],
            "arm_pass": r["pass"], "arm_fail_reasons": r["fail_reasons"],
            "expected": "39-sample strong-mode job NOT gated -> arm can pass (hole)",
            "verdict": ("HOLE_CONFIRMED" if (j02["gated"] is False and r["pass"] is True)
                        else ("HOLE_PARTIAL" if j02["gated"] is False else "NO_HOLE"))}


def p6_criterion2_drift():
    # strong linear drift + period-2 mode: nyquist_stats detrends, so c2 must
    # still see the mode (trip) and not be masked by the drift.
    a = 5.0e-3
    drift = 2.0e-3
    s = [1.0 + a * (-1.0) ** t + drift * t for t in range(4000)]
    v = G.window_verdict(s[:250])
    return {"probe": "P6_criterion2_drift_robust",
            "nyquist_amp_rel": v["nyquist_amp_rel"],
            "c2": v["criterion_2"], "trip": v["trip"],
            "expected": "detrended nyquist still trips c2 (no drift hole)",
            "verdict": "CONFIRMED_ROBUST" if (v["criterion_2"] is False and v["trip"] is True) else "CHECK"}


def p5_patch_guard_asymmetry():
    # apply the patch to a throwaway copy; test the patched in-tree
    # continuity_gate on an empty series (no finite/scale/span guard in the patch).
    repo = HERE.parent.parent
    tmp = Path("/tmp/x315_patch_copy")
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    # copy the whole tools dir so the patched module's imports resolve
    for f in (HERE.parent / "suboff_accuracy").glob("*.py"):
        shutil.copy(f, tmp / f.name)
    patch = repo / "docs" / "suboff_accuracy" / "X312_sp1_d1_analysis_failclosed.patch"
    ptext = patch.read_text(encoding="utf-8")
    ptext = ptext.replace("a/tools/suboff_accuracy/sp1_d1_analysis.py", "a/sp1_d1_analysis.py")
    ptext = ptext.replace("b/tools/suboff_accuracy/sp1_d1_analysis.py", "b/sp1_d1_analysis.py")
    (tmp / "p.patch").write_text(ptext, encoding="utf-8")
    proc = subprocess.run(["git", "apply", "--check", str(tmp / "p.patch")],
                          cwd=str(tmp), capture_output=True, text=True)
    applied = proc.returncode == 0
    if applied:
        subprocess.run(["git", "apply", str(tmp / "p.patch")], cwd=str(tmp),
                       capture_output=True, text=True)
    # now import the patched module in a subprocess and probe empty series
    probe = (
        "import sys; sys.path.insert(0, r'%s');\n"
        "import sp1_d1_analysis as A;\n"
        "r = A.continuity_gate([]);\n"
        "print('PATCHED_EMPTY_PASS=' + str(r['pass']));\n"
        % tmp
    )
    out = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True)
    patched_empty_pass = None
    for line in out.stdout.splitlines():
        if line.startswith("PATCHED_EMPTY_PASS="):
            patched_empty_pass = line.split("=", 1)[1].strip()
    # standalone tool on empty series
    standalone_empty_pass = G.arm_verdict([], [], FT)["pass"]
    return {"probe": "P5_patch_guard_asymmetry",
            "patch_applied_to_copy": applied,
            "patched_continuity_gate_empty_pass": patched_empty_pass,
            "standalone_arm_verdict_empty_pass": standalone_empty_pass,
            "expected": "patched in-tree gate lacks finite/scale/span guards -> "
                        "empty series may pass (asymmetry vs standalone tool)",
            "verdict": ("ASYMMETRY_CONFIRMED"
                        if (patched_empty_pass == "True" and standalone_empty_pass is False)
                        else "CHECK")}


def main():
    res = [p1_empty(), p2_single(), p3_threshold_boundary(),
           p4_job_min_samples_hole(), p6_criterion2_drift(), p5_patch_guard_asymmetry()]
    text = json.dumps(res, ensure_ascii=False, indent=1)
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
