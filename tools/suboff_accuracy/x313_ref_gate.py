"""X313 fail-closed SUBOFF reference gate (Q6 / X52 defect-fix proposal).

Defect (X52): the wall-model LES runner dataclass defaults to
``ct_reference = 0.003667`` -- the fully-appended hull (AFF-8) anchor-1 value.
The in-repo ``validate()`` guard rejects that *exact* value for a BARE_HULL
configuration, but it only *rejects the AFF-8 value*; it does not *affirm* the
correct per-anchor AFF-1 (bare-hull, Table 14 configuration 1) reference. A
bare-hull artifact carrying a wrong-but-not-AFF-8 reference (e.g. 0.0035) slips
through ``validate()`` and silently shifts every reported deviation.

This gate closes that gap. It is fail-closed: a bare-hull ``ct_reference``
passes only if it matches one of the frozen per-anchor AFF-1 reference values,
which are computed at run time (zero hand-copy) from the in-repo Table 14
configuration-1 registry (``tensorlbm.suboff_reference_data``) and the locked
geometry/assumptions (``refs_lock.json``). Anything else -- the inherited
AFF-8 default, a wrong value, or a missing field -- is a VIOLATION.

Usage (CLI):
    python3 tools/suboff_accuracy/x313_ref_gate.py --artifact <verdict.json>
Exit code 0 = all references legitimate AFF-1; 1 = at least one violation.

This file is a *proposal* artifact (Q6): it does not modify the runner.
"""
from __future__ import annotations

import argparse
import json
import math
import pathlib
import sys

# AFF-8 (fully appended hull) anchor-1 reference -- the runner dataclass default.
AFF8_DEFAULT_CT = 0.003667
# Relative tolerance for "is this the inherited AFF-8 default?" (matches the
# runner's FULL_HULL_REFERENCE_REL_TOL so the gate and the guard agree).
AFF8_REL_TOL = 1e-3
# Relative tolerance for "does this match a frozen AFF-1 per-anchor value?".
AFF1_MATCH_REL_TOL = 1e-6

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
_REFS_LOCK_REL = pathlib.Path("benchmarks/pending/suboff_highre_resistance/refs_lock.json")


def _repo_root() -> pathlib.Path:
    return _REPO_ROOT


def load_frozen_aff1_references(repo_root: pathlib.Path | None = None) -> dict:
    """Compute the frozen per-anchor AFF-1 (bare-hull) reference C_T values.

    Zero hand-copy: each value is derived from the in-repo Table 14
    configuration-1 registry and the locked WSA/rho, using the same formula the
    benchmark runner uses:  C_T = RT_N / (0.5 * rho * V_mps^2 * WSA_m2).

    Returns a dict keyed by anchor speed (knots) -> expected C_T.
    """
    root = pathlib.Path(repo_root) if repo_root is not None else _repo_root()
    sys.path.insert(0, str(root / "src"))
    from tensorlbm.suboff_reference_data import get_tow_tank_resistance_points

    refs = json.loads((root / _REFS_LOCK_REL).read_text(encoding="utf-8"))
    rho = float(refs["assumptions"]["rho"])
    wsa = float(refs["S1_Table1_verbatim"]["WSA_m2"])
    kn_to_ms = float(refs["assumptions"].get("kn_to_ms", 0.514444))

    out: dict[float, float] = {}
    for pt in get_tow_tank_resistance_points("bare_hull"):
        v_ms = pt.speed_knots * kn_to_ms
        ct = pt.resistance_n / (0.5 * rho * v_ms * v_ms * wsa)
        out[round(pt.speed_knots, 6)] = ct
    return out


def check_ct_reference(
    ct_reference,
    aff1_map: dict,
    aff8_default: float = AFF8_DEFAULT_CT,
    aff8_rel_tol: float = AFF8_REL_TOL,
    aff1_rel_tol: float = AFF1_MATCH_REL_TOL,
) -> dict:
    """Fail-closed check of one bare-hull ct_reference against frozen AFF-1.

    Returns {"pass": bool, "reason": str, "matched_speed_kn": float|None}.
    """
    if ct_reference is None:
        return {"pass": False, "reason": "missing ct_reference (fail-closed)",
                "matched_speed_kn": None}
    try:
        val = float(ct_reference)
    except (TypeError, ValueError):
        return {"pass": False, "reason": f"non-numeric ct_reference={ct_reference!r} (fail-closed)",
                "matched_speed_kn": None}
    if not math.isfinite(val) or val <= 0.0:
        return {"pass": False, "reason": f"non-positive/non-finite ct_reference={val} (fail-closed)",
                "matched_speed_kn": None}

    # 1) Inherited AFF-8 default? (the X52 defect)
    if math.isclose(val, aff8_default, rel_tol=aff8_rel_tol, abs_tol=0.0):
        return {"pass": False,
                "reason": "inherited AFF-8 (fully appended hull) default reference; "
                          "bare-hull must use the per-anchor Table 14 configuration-1 value",
                "matched_speed_kn": None}

    # 2) Affirm: must match a frozen AFF-1 per-anchor value.
    for speed_kn, expected in aff1_map.items():
        if math.isclose(val, expected, rel_tol=aff1_rel_tol, abs_tol=0.0):
            return {"pass": True,
                    "reason": f"matches frozen AFF-1 reference at {speed_kn} kn",
                    "matched_speed_kn": speed_kn}

    return {"pass": False,
            "reason": "not a legitimate frozen AFF-1 per-anchor reference "
                      "(wrong-but-not-AFF-8 value slips past the runner guard)",
            "matched_speed_kn": None}


def _iter_anchor_refs(artifact: dict):
    """Yield (label, ct_reference) pairs from a verdict.json / results.json."""
    crit = artifact.get("criteria", {})
    m1 = crit.get("M1_primary_anchor_error", {})
    for row in m1.get("per_anchor", []):
        if "CT_ref_S0" in row:
            yield f"M1/{row.get('run_id', row.get('anchor', '?'))}", row["CT_ref_S0"]
    # results.json style: top-level CT_ref_S0 occurrences
    for key, val in artifact.items():
        if key == "CT_ref_S0" and isinstance(val, (int, float)):
            yield "top/CT_ref_S0", val


def scan_artifact(artifact_path: str | pathlib.Path, repo_root: pathlib.Path | None = None) -> dict:
    root = pathlib.Path(repo_root) if repo_root is not None else _repo_root()
    aff1_map = load_frozen_aff1_references(root)
    artifact = json.loads(pathlib.Path(artifact_path).read_text(encoding="utf-8"))
    checks = []
    for label, ct in _iter_anchor_refs(artifact):
        res = check_ct_reference(ct, aff1_map)
        res = {"label": label, "ct_reference": ct, **res}
        checks.append(res)
    n_pass = sum(1 for c in checks if c["pass"])
    return {
        "artifact": str(artifact_path),
        "frozen_aff1_references": {str(k): v for k, v in sorted(aff1_map.items())},
        "n_checked": len(checks),
        "n_pass": n_pass,
        "n_violation": len(checks) - n_pass,
        "overall_pass": bool(checks) and n_pass == len(checks),
        "checks": checks,
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="X313 fail-closed SUBOFF reference gate")
    ap.add_argument("--artifact", required=True, help="path to verdict.json / results.json")
    ap.add_argument("--repo-root", default=None)
    args = ap.parse_args(argv)
    report = scan_artifact(args.artifact, args.repo_root)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if report["overall_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
