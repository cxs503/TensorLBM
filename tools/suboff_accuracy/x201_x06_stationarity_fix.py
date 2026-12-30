#!/usr/bin/env python3
"""X201 — minimal repair proposal for the three fail-open defects of the X06
stationarity gate (``tools/suboff_accuracy/x06_stationarity.py``).

This module is a *repair proposal* only.  It does not modify the existing
X06 file.  It provides:

* ``check_stationarity_fixed`` — a drop-in replacement for X06's
  ``check_stationarity`` with the three minimal repairs applied (same
  signature, same return schema, same thresholds).
* ``FIX_DIFF`` — the exact unified diff that would be applied to
  ``x06_stationarity.py`` to land the repair.
* a self-check CLI (``--selfcheck``) that replays the six deterministic
  synthetic series (three X06 fail-open counterexamples + positive control +
  ramp + oscillation) through the old X06 gate, the fixed gate, and the X53
  fail-closed reference gate, and writes derived evidence.

The three repaired regions (and only these) are:

* FIX-1 (window precondition): reject when the post-warm-up sampling window
  covers less than 20% of all steps (protocol section 4).  X06 never checked
  this, so a 150/1000 (15%) window was accepted.
* FIX-2 (CI95 block unit): partition the CI95 blocks by *steps per FTT*
  (``flow_through_time / dt``), not by dividing the step count by the FTT in
  seconds.  X06's seconds/steps mix aliased opposite-sign half-FTT blocks to
  zero when ``dt != 1``.
* FIX-3 (no equal-block fallback + CI must exist): when fewer than
  ``min_blocks`` complete FTT blocks exist, do NOT fall back to equal blocks;
  report ``ci95_pct = None`` and require the CI item to be present (not
  ``None``) for a stationary verdict.  X06 replaced zero FTT blocks with eight
  equal blocks and treated a missing CI as a pass.

No solver steps are performed and no remote job is submitted.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
X06_PATH = REPO_ROOT / "tools" / "suboff_accuracy" / "x06_stationarity.py"
OUT_PATH = REPO_ROOT / "docs" / "suboff_accuracy" / "X201_x06_stationarity_fix.json"
MD_PATH = REPO_ROOT / "docs" / "suboff_accuracy" / "X201_x06_stationarity_fix.md"


# ---------------------------------------------------------------------------
# Repaired gate (drop-in replacement for X06 check_stationarity)
# ---------------------------------------------------------------------------
def check_stationarity_fixed(
    ct_series: np.ndarray,
    total_steps: int,
    warmup_steps: int,
    flow_through_time: float,
    dt: float = 1.0,
    ci_threshold_pct: float = 1.0,
    half_window_diff_threshold_pct: float = 2.0,
    trend_threshold_pct: float = 1.0,
    min_blocks: int = 8,
    min_window_fraction: float = 0.20,
) -> Dict[str, Any]:
    """X06 ``check_stationarity`` with the three minimal repairs applied.

    Identical signature (plus an explicit ``min_window_fraction`` knob that
    defaults to the protocol value 0.20) and identical return schema to X06.
    """
    ct = np.asarray(ct_series, dtype=np.float64)
    n = len(ct)

    # 1. warm-up check (unchanged)
    if warmup_steps < 2 * flow_through_time / dt:
        return {
            "stationary": False,
            "half_window_diff_pct": None,
            "ci95_pct": None,
            "flow_through": total_steps * dt / flow_through_time,
            "warmup_steps": warmup_steps,
            "n_blocks": 0,
            "trend_slope": None,
            "note": f"Warmup {warmup_steps} steps < 2 flow-throughs ({2 * flow_through_time / dt} steps)",
        }

    # sampling window (unchanged)
    sample_start = warmup_steps
    sample_end = n
    sample_ct = ct[sample_start:sample_end]
    n_sample = len(sample_ct)

    if n_sample < 2:
        return {
            "stationary": False,
            "half_window_diff_pct": None,
            "ci95_pct": None,
            "flow_through": total_steps * dt / flow_through_time,
            "warmup_steps": warmup_steps,
            "n_blocks": 0,
            "trend_slope": None,
            "note": "Sample window too short (< 2 steps)",
        }

    # FIX-1: sampling-window precondition (protocol section 4: window >= 20%).
    if total_steps > 0 and (n_sample / total_steps) < min_window_fraction:
        frac = n_sample / total_steps
        return {
            "stationary": False,
            "half_window_diff_pct": None,
            "ci95_pct": None,
            "flow_through": total_steps * dt / flow_through_time,
            "warmup_steps": warmup_steps,
            "n_blocks": 0,
            "trend_slope": None,
            "note": f"Sample window {n_sample}/{total_steps} = {frac * 100.0:.1f}% < {min_window_fraction * 100.0:.0f}%",
        }

    # 2. half-window difference (unchanged)
    half = n_sample // 2
    ct1 = sample_ct[:half]
    ct2 = sample_ct[half:]
    mean1 = np.mean(ct1)
    mean2 = np.mean(ct2)

    if abs(mean1) + abs(mean2) > 1e-15:
        half_diff_pct = 2.0 * abs(mean1 - mean2) / (abs(mean1) + abs(mean2)) * 100.0
    else:
        half_diff_pct = 0.0

    # 3. trend test (unchanged)
    if len(ct2) > 1:
        x = np.arange(len(ct2))
        coeffs = np.polyfit(x, ct2, 1)
        slope = coeffs[0]
        trend_pct = abs(slope) * len(ct2) / (abs(mean2) + 1e-15) * 100.0
    else:
        slope = 0.0
        trend_pct = 0.0

    # 4. CI95 (partition by flow-through time).
    # FIX-2: block size is steps-per-FTT (flow_through_time / dt), not the
    #       seconds-based division X06 used.
    # FIX-3: no equal-block fallback; fewer than min_blocks complete FTT
    #        blocks => ci95_pct stays None.
    block_size = max(1, int(round(flow_through_time / dt)))
    n_blocks = n_sample // block_size

    if n_blocks >= min_blocks:
        block_means = []
        for i in range(n_blocks):
            start = i * block_size
            end = start + block_size
            block_means.append(np.mean(sample_ct[start:end]))
        block_means = np.array(block_means)
        mean_ct = np.mean(block_means)
        std_ct = np.std(block_means, ddof=1)
        if n_blocks > 1:
            from scipy import stats

            t_val = stats.t.ppf(0.975, n_blocks - 1)
        else:
            t_val = 1.96
        ci95 = t_val * std_ct / np.sqrt(n_blocks)
        if abs(mean_ct) > 1e-15:
            ci95_pct = ci95 / abs(mean_ct) * 100.0
        else:
            ci95_pct = 0.0
    else:
        ci95_pct = None
        block_means = None

    # combined verdict.
    # FIX-3 (cont.): the CI item must be present (not None) to pass; X06
    # treated a missing CI as a pass (fail-open).
    stationary = (
        half_diff_pct <= half_window_diff_threshold_pct
        and trend_pct <= trend_threshold_pct
        and (ci95_pct is not None and ci95_pct <= ci_threshold_pct)
    )

    note_parts = []
    if half_diff_pct > half_window_diff_threshold_pct:
        note_parts.append(f"Half-window diff {half_diff_pct:.2f}% > {half_window_diff_threshold_pct}%")
    if trend_pct > trend_threshold_pct:
        note_parts.append(f"Trend {trend_pct:.2f}% > {trend_threshold_pct}%")
    if ci95_pct is None:
        note_parts.append(f"Fewer than {min_blocks} complete FTT blocks (CI95 unavailable)")
    elif ci95_pct > ci_threshold_pct:
        note_parts.append(f"CI95 {ci95_pct:.2f}% > {ci_threshold_pct}%")

    return {
        "stationary": bool(stationary),
        "half_window_diff_pct": round(float(half_diff_pct), 4),
        "ci95_pct": round(float(ci95_pct), 4) if ci95_pct is not None else None,
        "flow_through": round(total_steps * dt / flow_through_time, 4),
        "warmup_steps": warmup_steps,
        "n_blocks": n_blocks,
        "trend_slope": round(float(slope), 6),
        "note": "; ".join(note_parts) if note_parts else "All criteria met",
    }


# ---------------------------------------------------------------------------
# Exact minimal unified diff for x06_stationarity.py
# ---------------------------------------------------------------------------
FIX_DIFF = """\
--- a/tools/suboff_accuracy/x06_stationarity.py
+++ b/tools/suboff_accuracy/x06_stationarity.py
@@ check_stationarity: sampling-window block @@
     if n_sample < 2:
         return {
             "stationary": False,
             "half_window_diff_pct": None,
             "ci95_pct": None,
             "flow_through": total_steps * dt / flow_through_time,
             "warmup_steps": warmup_steps,
             "n_blocks": 0,
             "trend_slope": None,
             "note": "Sample window too short (< 2 steps)"
         }
 
+    # FIX-1: sampling-window precondition (protocol section 4: window >= 20%).
+    if total_steps > 0 and (n_sample / total_steps) < 0.20:
+        frac = n_sample / total_steps
+        return {
+            "stationary": False,
+            "half_window_diff_pct": None,
+            "ci95_pct": None,
+            "flow_through": total_steps * dt / flow_through_time,
+            "warmup_steps": warmup_steps,
+            "n_blocks": 0,
+            "trend_slope": None,
+            "note": f"Sample window {n_sample}/{total_steps} = {frac * 100.0:.1f}% < 20%"
+        }
+
     # 2. half-window difference
     half = n_sample // 2
     ct1 = sample_ct[:half]
@@ check_stationarity: CI95 partition @@
-    # 4. CI95 (partition by flow-through time)
-    block_duration = flow_through_time
-    n_blocks = int(n_sample / block_duration)
-    block_size = int(n_sample / n_blocks) if n_blocks > 0 else n_sample
-
-    if n_blocks < min_blocks:
-        # if too few blocks, partition by fixed step count (at least 8 blocks)
-        block_size = max(1, n_sample // min_blocks)
-        n_blocks = n_sample // block_size
-        if n_blocks < min_blocks:
-            n_blocks = 0
+    # 4. CI95 (partition by flow-through time).
+    # FIX-2: block size is steps-per-FTT (flow_through_time / dt), not the
+    #       seconds-based division used before.
+    # FIX-3: no equal-block fallback; fewer than min_blocks complete FTT
+    #        blocks => ci95_pct stays None.
+    block_size = max(1, int(round(flow_through_time / dt)))
+    n_blocks = n_sample // block_size
 
     if n_blocks >= min_blocks:
         block_means = []
@@ check_stationarity: combined verdict @@
     stationary = (
         half_diff_pct <= half_window_diff_threshold_pct and
         trend_pct <= trend_threshold_pct and
-        (ci95_pct is None or ci95_pct <= ci_threshold_pct)
+        # FIX-3 (cont.): the CI item must be present (not None) to pass.
+        (ci95_pct is not None and ci95_pct <= ci_threshold_pct)
     )
"""


# ---------------------------------------------------------------------------
# Synthetic series (deterministic; identical construction to X53)
# ---------------------------------------------------------------------------
def _low_noise(total_steps: int, *, base: float = 0.003142, amplitude: float = 2e-4) -> list:
    return [
        base
        * (
            1.0
            + amplitude * math.sin(2.0 * math.pi * i / 7.0)
            + 0.37 * amplitude * math.cos(2.0 * math.pi * i / 11.0)
        )
        for i in range(total_steps)
    ]


def synthetic_cases() -> list:
    cases = []

    values = _low_noise(280)
    cases.append(
        {
            "name": "zero_ftt_blocks_equal_block_fallback",
            "values": values,
            "total_steps": 280,
            "warmup_steps": 200,
            "flow_through_time": 100.0,
            "dt": 1.0,
            "expected_stationary": False,
            "defect": "X06 replaces zero FTT blocks with eight equal blocks",
        }
    )

    values = _low_noise(1000)
    cases.append(
        {
            "name": "sample_window_below_20pct",
            "values": values,
            "total_steps": 1000,
            "warmup_steps": 850,
            "flow_through_time": 100.0,
            "dt": 1.0,
            "expected_stationary": False,
            "defect": "X06 never checks the 20% sampling-window precondition",
        }
    )

    base = 0.003142
    signs = (1, -1, 1, -1, 1, -1, 1, -1, -1, 1, -1, 1, 1, -1, 1, -1)
    values = [base] * 10 + [base * (1.0 + 0.05 * sign) for sign in signs for _ in range(5)]
    cases.append(
        {
            "name": "nonunit_dt_ftt_block_aliasing",
            "values": values,
            "total_steps": 90,
            "warmup_steps": 10,
            "flow_through_time": 10.0,
            "dt": 2.0,
            "expected_stationary": False,
            "defect": "X06 divides step count by seconds instead of steps per FTT",
        }
    )

    values = _low_noise(2000, amplitude=2e-3)
    cases.append(
        {
            "name": "stationary_positive_control",
            "values": values,
            "total_steps": 2000,
            "warmup_steps": 200,
            "flow_through_time": 100.0,
            "dt": 1.0,
            "expected_stationary": True,
            "defect": None,
        }
    )

    values = [0.001 + 0.005 * i / 1999.0 for i in range(2000)]
    cases.append(
        {
            "name": "nonstationary_ramp",
            "values": values,
            "total_steps": 2000,
            "warmup_steps": 200,
            "flow_through_time": 100.0,
            "dt": 1.0,
            "expected_stationary": False,
            "defect": None,
        }
    )

    values = [base * (1.0 + 0.20 * math.sin(2.0 * math.pi * i / 67.0)) for i in range(2000)]
    cases.append(
        {
            "name": "nonstationary_oscillation",
            "values": values,
            "total_steps": 2000,
            "warmup_steps": 200,
            "flow_through_time": 100.0,
            "dt": 1.0,
            "expected_stationary": False,
            "defect": None,
        }
    )
    return cases


def _run_x06(case: dict) -> dict:
    from tools.suboff_accuracy.x06_stationarity import check_stationarity

    return check_stationarity(
        np.asarray(case["values"], dtype=np.float64),
        total_steps=case["total_steps"],
        warmup_steps=case["warmup_steps"],
        flow_through_time=case["flow_through_time"],
        dt=case["dt"],
    )


def _run_x53(case: dict) -> dict:
    from tools.suboff_accuracy.x53_stationarity_audit import assess_stationarity

    ftt_steps = case["flow_through_time"] / case["dt"]
    return assess_stationarity(
        case["values"],
        total_steps=case["total_steps"],
        warmup_steps=case["warmup_steps"],
        flow_through_steps=ftt_steps,
    )


def _jsonable(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {k: _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    return value


def selfcheck() -> dict:
    rows = []
    for case in synthetic_cases():
        old = _run_x06(case)
        fixed = check_stationarity_fixed(
            np.asarray(case["values"], dtype=np.float64),
            total_steps=case["total_steps"],
            warmup_steps=case["warmup_steps"],
            flow_through_time=case["flow_through_time"],
            dt=case["dt"],
        )
        ref = _run_x53(case)
        rows.append(
            {
                "name": case["name"],
                "defect": case["defect"],
                "expected_stationary": case["expected_stationary"],
                "x06_stationary": bool(old["stationary"]),
                "fixed_stationary": bool(fixed["stationary"]),
                "x53_reference_stationary": bool(ref["stationary"]),
                "fixed_ci95_pct": fixed["ci95_pct"],
                "fixed_n_blocks": fixed["n_blocks"],
                "fixed_note": fixed["note"],
            }
        )

    counterexamples = [r for r in rows if r["defect"] is not None]
    controls = [r for r in rows if r["defect"] is None]
    old_false_positives = sum(1 for r in counterexamples if r["x06_stationary"])
    fixed_false_positives = sum(1 for r in counterexamples if r["fixed_stationary"])
    fixed_vs_ref_mismatch = sum(
        1 for r in rows if r["fixed_stationary"] != r["x53_reference_stationary"]
    )
    control_errors = sum(
        1 for r in controls if r["fixed_stationary"] != r["expected_stationary"]
    )

    ok = (
        old_false_positives == len(counterexamples)
        and fixed_false_positives == 0
        and fixed_vs_ref_mismatch == 0
        and control_errors == 0
    )
    result = {
        "lane": "X201",
        "target": "X06 (tools/suboff_accuracy/x06_stationarity.py)",
        "n_cases": len(rows),
        "n_counterexamples": len(counterexamples),
        "old_x06_false_positives": old_false_positives,
        "fixed_false_positives": fixed_false_positives,
        "fixed_vs_x53_reference_mismatch": fixed_vs_ref_mismatch,
        "control_errors": control_errors,
        "selfcheck_pass": bool(ok),
        "rows": rows,
    }
    return result


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="X201 X06 stationarity repair self-check")
    parser.add_argument("--selfcheck", action="store_true", help="replay synthetic series")
    parser.add_argument("--write", action="store_true", help="write evidence json/md")
    args = parser.parse_args(argv)

    if args.selfcheck or args.write:
        result = selfcheck()
        if args.write:
            OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
            OUT_PATH.write_text(
                json.dumps(_jsonable(result), ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
        print(json.dumps(_jsonable(result), ensure_ascii=False, indent=2))
        return 0 if result["selfcheck_pass"] else 1
    print(__doc__)
    return 0


if __name__ == "__main__":
    sys.exit(main())
