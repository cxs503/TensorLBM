"""X296 — Q6 minimal fix proposal for X114-F1 (X10 dynamic-pressure omission).

Defect (X114 audit, merged; re-verified live by this tool):
    The production ``run_suboff_fast`` returns the RAW lattice force
    (momentum exchange, units rho0*u_in^2*cell^2).  X10's normalization
    helpers treat it as already divided by the dynamic pressure
    ``q = 0.5*rho0*u_in^2``:

        X10 analytical : fx / (S/L^2)        correct: fx / (q * (S/L^2) * L^2)
        X10 piDL       : fx / (pi*2*r_over_l) correct: fx / (q * pi*2*r_over_l * L^2)

    hence ``X10/correct = q*L^2`` (2.88 at L=40, 6.48 at L=60 for
    u_in=0.06, rho0=1; X114 measured the identity to <=8.9e-16).

Deliverable (new files only, Q6 pattern per X201/X268/X273/X144/X150):
    * corrected_ct_analytical / corrected_ct_pidl — the fixed formulas;
    * build_fix_diff() — minimal unified diff for
      tools/suboff_accuracy/x10_reynolds_staircase.py, generated from the
      live file (each replacement must match exactly once);
    * --check — defect-alive (committed X114 evidence + fresh L=12 micro
      case) + fix-verified (ratio -> 1.0) + diff applies (git apply --check,
      temp apply + py_compile + restore);
    * --micro — container micro-run only (L<=12, tens of steps).

No existing file is modified.  No physical accuracy claim: the micro case
is not stationary (protocol s4); only the normalization identity is tested.
"""

from __future__ import annotations

import argparse
import difflib
import hashlib
import json
import math
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
X10_PATH = REPO_ROOT / "tools" / "suboff_accuracy" / "x10_reynolds_staircase.py"
X114_EVIDENCE = REPO_ROOT / "docs" / "suboff_accuracy" / "X114_x10_normalization_audit.json"

# X01 geometry fidelity audit constant (same value X10 uses)
ANALYTICAL_AREA_RATIO = 0.315764851302  # S / L^2


# ----------------------------------------------------------------------
# corrected formulas (independent re-implementation of the fix)
# ----------------------------------------------------------------------

def dynamic_pressure(u_in: float, rho0: float = 1.0) -> float:
    """Dynamic pressure q = 0.5*rho0*u_in^2 in lattice units."""
    if not math.isfinite(u_in) or not math.isfinite(rho0):
        raise ValueError("u_in and rho0 must be finite")
    if u_in <= 0.0 or rho0 <= 0.0:
        raise ValueError("u_in and rho0 must be positive")
    return 0.5 * rho0 * u_in * u_in


def corrected_ct_analytical(fx: float, L: float, u_in: float, rho0: float = 1.0) -> float:
    """C_T = fx / (q * (S/L^2) * L^2) with fx the raw lattice force."""
    if not math.isfinite(fx):
        raise ValueError("fx must be finite")
    if not math.isfinite(L) or L <= 0.0:
        raise ValueError("L must be positive and finite")
    q = dynamic_pressure(u_in, rho0)
    return fx / (q * ANALYTICAL_AREA_RATIO * L * L)


def corrected_ct_pidl(fx: float, r_over_l: float, L: float, u_in: float, rho0: float = 1.0) -> float:
    """C_T = fx / (q * pi*2*r_over_l * L^2) with fx the raw lattice force."""
    if not math.isfinite(fx):
        raise ValueError("fx must be finite")
    if not math.isfinite(r_over_l) or r_over_l <= 0.0:
        raise ValueError("r_over_l must be positive and finite")
    if not math.isfinite(L) or L <= 0.0:
        raise ValueError("L must be positive and finite")
    q = dynamic_pressure(u_in, rho0)
    return fx / (q * math.pi * 2.0 * r_over_l * L * L)


def x10_ct_analytical_old(fx: float) -> float:
    """X10's current (defective) analytical normalization, re-implemented."""
    return fx / ANALYTICAL_AREA_RATIO


def x10_ct_pidl_old(fx: float, r_over_l: float) -> float:
    """X10's current (defective) piDL normalization, re-implemented."""
    return fx / (math.pi * 2.0 * r_over_l)


def rel_diff(a: float, b: float) -> float:
    """Relative difference |a-b|/max(|a|,|b|,1e-300)."""
    return abs(a - b) / max(abs(a), abs(b), 1e-300)


# ----------------------------------------------------------------------
# minimal fix diff (generated from the live file; each old block must
# occur exactly once)
# ----------------------------------------------------------------------

REPLACEMENTS: List[Dict[str, str]] = [
    {
        "old": (
            "def compute_ct_analytical(fx: float) -> float:\n"
            "    \"\"\"从无量纲力 fx 计算 C_T，使用解析湿表面积归一化。\n"
            "\n"
            "    C_T = fx / (S / L^2) = fx / 0.315764851302\n"
            "    \"\"\"\n"
            "    return fx / ANALYTICAL_AREA_RATIO\n"
        ),
        "new": (
            "def compute_ct_analytical(fx: float, q: float) -> float:\n"
            "    \"\"\"从原始格子力 fx 计算 C_T，使用解析湿表面积归一化。\n"
            "\n"
            "    fx 为原始格子力（量纲 rho0*u_in^2*cell^2）；q = 0.5*rho0*u_in^2 为动压。\n"
            "    C_T = fx / (q * S / L^2) = fx / (q * 0.315764851302)\n"
            "    \"\"\"\n"
            "    return fx / (q * ANALYTICAL_AREA_RATIO)\n"
        ),
    },
    {
        "old": (
            "def compute_ct_pidl(fx: float, r_over_l: float, L: float) -> float:\n"
            "    \"\"\"从无量纲力 fx 计算 C_T，使用 pi*D*L 归一化。\n"
            "\n"
            "    S = pi * D * L = pi * 2 * r_over_l * L^2\n"
            "    C_T = fx / (pi * 2 * r_over_l * L^2 / L^2) = fx / (pi * 2 * r_over_l)\n"
            "    \"\"\"\n"
            "    return fx / (math.pi * 2.0 * r_over_l)\n"
        ),
        "new": (
            "def compute_ct_pidl(fx: float, r_over_l: float, L: float, q: float) -> float:\n"
            "    \"\"\"从原始格子力 fx 计算 C_T，使用 pi*D*L 归一化。\n"
            "\n"
            "    S = pi * D * L = pi * 2 * r_over_l * L^2\n"
            "    C_T = fx / (q * pi * 2 * r_over_l * L^2 / L^2) = fx / (q * pi * 2 * r_over_l)\n"
            "    \"\"\"\n"
            "    return fx / (q * math.pi * 2.0 * r_over_l)\n"
        ),
    },
    {
        "old": (
            "    steps: int = 500,\n"
            "    warm_steps: int = 100,\n"
            "    log_every: int = 50,\n"
            "    u_in: float = 0.06,\n"
            ") -> Dict[str, Any]:\n"
        ),
        "new": (
            "    steps: int = 500,\n"
            "    warm_steps: int = 100,\n"
            "    log_every: int = 50,\n"
            "    u_in: float = 0.06,\n"
            "    rho0: float = 1.0,\n"
            ") -> Dict[str, Any]:\n"
        ),
    },
    {
        "old": (
            "            config = SuboffFastConfig(\n"
            "                L=L,\n"
            "                steps=steps,\n"
            "                re=Re,\n"
            "                u_in=u_in,\n"
            "                P=1,\n"
        ),
        "new": (
            "            config = SuboffFastConfig(\n"
            "                L=L,\n"
            "                steps=steps,\n"
            "                re=Re,\n"
            "                u_in=u_in,\n"
            "                rho0=rho0,\n"
            "                P=1,\n"
        ),
    },
    {
        "old": (
            "            # Compute C_T using analytical area normalization\n"
            "            ct_analytical = compute_ct_analytical(fx_avg)\n"
        ),
        "new": (
            "            # X296/X114-F1: fx is the raw lattice force; divide by dynamic pressure q\n"
            "            q_dyn = 0.5 * rho0 * u_in * u_in\n"
            "            # Compute C_T using analytical area normalization\n"
            "            ct_analytical = compute_ct_analytical(fx_avg, q_dyn)\n"
        ),
    },
    {
        "old": "            ct_pidl = compute_ct_pidl(fx_avg, r_over_l, L)\n",
        "new": "            ct_pidl = compute_ct_pidl(fx_avg, r_over_l, L, q_dyn)\n",
    },
]


def build_fix_diff() -> str:
    """Generate the minimal unified diff from the live X10 file.

    Raises RuntimeError if any old block does not occur exactly once
    (i.e. the file drifted and the proposal must be regenerated).
    """
    src = X10_PATH.read_text(encoding="utf-8")
    patched = src
    for i, rep in enumerate(REPLACEMENTS):
        n = patched.count(rep["old"])
        if n != 1:
            raise RuntimeError(
                "replacement %d: old block occurs %d times (expected 1); "
                "x10_reynolds_staircase.py drifted, regenerate the proposal" % (i, n)
            )
        patched = patched.replace(rep["old"], rep["new"])
    old_lines = src.splitlines(keepends=True)
    new_lines = patched.splitlines(keepends=True)
    diff = difflib.unified_diff(
        old_lines, new_lines,
        fromfile="a/tools/suboff_accuracy/x10_reynolds_staircase.py",
        tofile="b/tools/suboff_accuracy/x10_reynolds_staircase.py",
    )
    out = "".join(diff)
    if not out:
        raise RuntimeError("empty diff: replacements produced no change")
    return out


def check_diff_applies(diff_text: str) -> Dict[str, Any]:
    """git apply --check, then temp apply + py_compile + restore."""
    res: Dict[str, Any] = {}
    with tempfile.NamedTemporaryFile("w", suffix=".diff", delete=False) as tf:
        tf.write(diff_text)
        diff_path = tf.name
    try:
        p = subprocess.run(
            ["git", "apply", "--check", diff_path],
            cwd=REPO_ROOT, capture_output=True, text=True, timeout=60,
        )
        res["git_apply_check_rc"] = p.returncode
        res["git_apply_check_stderr"] = p.stderr.strip()[:300]
        if p.returncode != 0:
            return res
        before = hashlib.sha256(X10_PATH.read_bytes()).hexdigest()
        p2 = subprocess.run(
            ["git", "apply", diff_path],
            cwd=REPO_ROOT, capture_output=True, text=True, timeout=60,
        )
        res["temp_apply_rc"] = p2.returncode
        if p2.returncode == 0:
            try:
                p3 = subprocess.run(
                    [sys.executable, "-m", "py_compile", str(X10_PATH)],
                    cwd=REPO_ROOT, capture_output=True, text=True, timeout=120,
                )
                res["py_compile_rc"] = p3.returncode
                res["py_compile_stderr"] = p3.stderr.strip()[:300]
                # semantic check on the patched functions via ast
                res["patched_semantics"] = _patched_function_semantics()
            finally:
                subprocess.run(["git", "checkout", "--", str(X10_PATH.relative_to(REPO_ROOT))],
                               cwd=REPO_ROOT, capture_output=True, text=True, timeout=60)
        after = hashlib.sha256(X10_PATH.read_bytes()).hexdigest()
        res["restored_identical"] = before == after
    finally:
        Path(diff_path).unlink(missing_ok=True)
    return res


def _patched_function_semantics() -> Dict[str, Any]:
    """Extract the two patched functions via ast and verify the formulas."""
    import ast
    src = X10_PATH.read_text(encoding="utf-8")
    tree = ast.parse(src)
    fns = {}
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in (
            "compute_ct_analytical", "compute_ct_pidl"
        ):
            fns[node.name] = ast.get_source_segment(src, node)
    ns = {"math": math, "ANALYTICAL_AREA_RATIO": ANALYTICAL_AREA_RATIO}
    out: Dict[str, Any] = {}
    for name, seg in fns.items():
        exec(compile(seg, "<patched>", "exec"), ns)
    q = 0.0018
    fx = 123.456
    r_over_l = 0.058343056589365005
    L = 40.0
    got_a = ns["compute_ct_analytical"](fx, q)
    want_a = fx / (q * ANALYTICAL_AREA_RATIO)
    got_p = ns["compute_ct_pidl"](fx, r_over_l, L, q)
    want_p = fx / (q * math.pi * 2.0 * r_over_l)
    out["analytical_rel_diff"] = rel_diff(got_a, want_a)
    out["pidl_rel_diff"] = rel_diff(got_p, want_p)
    out["old_formula_would_give_ratio"] = rel_diff(
        fx / ANALYTICAL_AREA_RATIO, got_a
    )
    return out


# ----------------------------------------------------------------------
# defect-alive checks
# ----------------------------------------------------------------------

def check_committed_x114_evidence() -> Dict[str, Any]:
    """Re-verify X10/correct = q*L^2 on the committed X114 evidence (6 runs)."""
    d = json.loads(X114_EVIDENCE.read_text(encoding="utf-8"))
    rows = []
    max_rel = 0.0
    for r in d["runs"]:
        cfg = r["config"]
        norm = r["normalization"]
        q = 0.5 * cfg["rho0"] * cfg["u_in"] ** 2
        expected = q * cfg["L"] ** 2
        for key in ("x10_over_correct_analytic", "x10_over_correct_pidl"):
            val = norm[key]
            rd = rel_diff(val, expected)
            max_rel = max(max_rel, rd)
            rows.append({"run_id": r["run_id"], "key": key, "value": val,
                         "expected_qL2": expected, "rel_diff": rd})
    return {
        "evidence_path": str(X114_EVIDENCE.relative_to(REPO_ROOT)),
        "n_runs": len(d["runs"]),
        "max_rel_diff_vs_qL2": max_rel,
        "committed_summary_max_rel_error": d["summary"]["max_x10_over_correct_rel_error"],
        "rows": rows,
    }


def run_micro_case(L: float = 12.0, re: float = 1000.0, steps: int = 60,
                   warm: int = 20, log_every: int = 5, u_in: float = 0.06,
                   rho0: float = 1.0) -> Dict[str, Any]:
    """Container micro-run (L<=12, tens of steps): end-to-end identity.

    Runs the production path once and checks, on the SAME fx sequence, that
    old_formula/corrected == q*L^2 for both normalizations.  Not stationary
    (warm < 2 flow-through times); no C_T accuracy claim.
    """
    sys.path.insert(0, str(REPO_ROOT / "src"))
    from tensorlbm.suboff_fast_cpu import SuboffFastConfig, run_suboff_fast

    cfg = SuboffFastConfig(
        L=L, steps=steps, re=re, u_in=u_in, rho0=rho0,
        P=1, threads=1, warm=warm, log_every=log_every,
        init="rest", tag="x296_micro",
    )
    t0 = time.time()
    rec = run_suboff_fast(cfg)
    wall_s = time.time() - t0
    if "error" in rec:
        return {"error": rec["error"][:300], "wall_s": wall_s}

    fx = rec.get("fx_mean_tail")
    if fx is None:
        return {"error": "no fx_mean_tail in record", "wall_s": wall_s}

    q = dynamic_pressure(u_in, rho0)
    expected_ratio = q * L * L
    out: Dict[str, Any] = {
        "config": {"L": L, "Re": re, "steps": steps, "warm": warm,
                   "log_every": log_every, "u_in": u_in, "rho0": rho0,
                   "init": "rest", "P": 1},
        "fx_mean_tail": fx,
        "fx_last": rec.get("fx_last"),
        "r_over_l": rec.get("r_over_l"),
        "dynamic_pressure": q,
        "expected_ratio_qL2": expected_ratio,
        "wall_s": wall_s,
        "stationary": "未定常 (warm < 2 流经时间；仅验证归一化恒等式，无 C_T 精度声明)",
    }
    old_a = x10_ct_analytical_old(fx)
    new_a = corrected_ct_analytical(fx, L, u_in, rho0)
    out["analytical"] = {
        "x10_old": old_a, "corrected": new_a,
        "ratio": old_a / new_a,
        "ratio_rel_diff": rel_diff(old_a / new_a, expected_ratio),
    }
    r_over_l = rec.get("r_over_l")
    if r_over_l is not None and math.isfinite(r_over_l) and r_over_l > 0:
        old_p = x10_ct_pidl_old(fx, r_over_l)
        new_p = corrected_ct_pidl(fx, r_over_l, L, u_in, rho0)
        out["pidl"] = {
            "x10_old": old_p, "corrected": new_p,
            "ratio": old_p / new_p,
            "ratio_rel_diff": rel_diff(old_p / new_p, expected_ratio),
        }
    else:
        out["pidl"] = {"skipped": "r_over_l not finite in record"}
    return out


# ----------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------

def check(output: str | None) -> int:
    report: Dict[str, Any] = {
        "schema": "suboff-accuracy-x296-x10-dynamic-pressure-fix/v1",
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "scope": {"solver_runs": 1, "remote_jobs": 0, "gpu_jobs": 0,
                  "node_hours": 0.0, "physical_accuracy_claim": False,
                  "valid_ct_claim": False},
    }
    ok = True

    # 1. defect alive on committed X114 evidence
    ev = check_committed_x114_evidence()
    report["committed_x114_evidence"] = ev
    ok &= ev["max_rel_diff_vs_qL2"] <= 1e-12

    # 2. fresh micro case end-to-end
    micro = run_micro_case()
    report["micro_case"] = micro
    if "error" in micro:
        ok = False
    else:
        ok &= micro["analytical"]["ratio_rel_diff"] <= 1e-12
        if "ratio_rel_diff" in micro.get("pidl", {}):
            ok &= micro["pidl"]["ratio_rel_diff"] <= 1e-12

    # 3. fix diff applies + patched semantics
    try:
        diff = build_fix_diff()
    except RuntimeError as e:
        report["fix_diff"] = {"error": str(e)}
        ok = False
        diff = ""
    if diff:
        report["fix_diff_sha256"] = hashlib.sha256(diff.encode()).hexdigest()
        report["fix_diff"] = check_diff_applies(diff)
        fd = report["fix_diff"]
        ok &= fd.get("git_apply_check_rc") == 0
        ok &= fd.get("temp_apply_rc") == 0
        ok &= fd.get("py_compile_rc") == 0
        ok &= fd.get("restored_identical") is True
        sem = fd.get("patched_semantics", {})
        ok &= sem.get("analytical_rel_diff", 1.0) <= 1e-12
        ok &= sem.get("pidl_rel_diff", 1.0) <= 1e-12
        report["fix_diff_text"] = diff

    report["all_checks_pass"] = bool(ok)
    if output:
        Path(output).parent.mkdir(parents=True, exist_ok=True)
        Path(output).write_text(
            json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        print("evidence written to", output)
    print(json.dumps({k: v for k, v in report.items() if k != "fix_diff_text"},
                     indent=2, ensure_ascii=False)[:2500])
    return 0 if ok else 1


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true", help="run full check")
    p.add_argument("--micro", action="store_true", help="micro case only")
    p.add_argument("--output", type=str, default=None)
    args = p.parse_args()
    if args.micro:
        print(json.dumps(run_micro_case(), indent=2, ensure_ascii=False)[:2500])
        return 0
    if args.check:
        return check(args.output)
    p.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
