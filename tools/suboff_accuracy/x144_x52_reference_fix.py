#!/usr/bin/env python3
"""X144 — minimal repair proposal for the X52 defect (Q6 ticket, kind: audit, target: X52).

X52 verdict (findings, 2026-12-29): the four bare-hull raw artifacts of
``benchmarks/LBM-SUBOFF-BENCH`` retain the AFF-8 runner default reference
because ``solver_run.py`` constructs ``SuboffWallModelLesConfig`` without
passing ``ct_reference``. The dataclass default is ``0.003667`` (AFF-8 /
full-configuration anchor 1), so every bare-hull artifact carries
``result.ct_reference = 0.003667`` and the runner's ``reference_error_pct``
is computed against the wrong reference.

This module (new file only; no existing file is modified) provides:

* ``repaired_ct_reference(hull_type, speed_knots, refs)`` — per-anchor
  experimental C_T from the in-repo Table 14 registry and the refs lock
  (zero hand-copy; identical derivation to the benchmark's own
  ``run.py`` path P1: ``RT / (0.5 * rho * V^2 * WSA)``).
* ``detect_artifact_defects(repo_root)`` — scans the bare-hull
  ``solver_runs`` artifacts and flags every artifact whose
  ``result.ct_reference`` is not the repaired per-anchor value.
* ``apply_minimal_diff_to_source(source_text)`` — applies the minimal
  ``solver_run.py`` fix to an in-memory copy of the source (the patch text
  itself is returned by ``minimal_diff_text()`` for the coordinator to
  decide the merge path).
* ``--check`` — recomputes everything, writes the evidence JSON next to
  this module's docs file, and exits non-zero on any inconsistency.

No solver steps, no remote jobs: static audit plus deterministic
recomputation only.
"""
from __future__ import annotations

import json
import math
import pathlib
import sys

REPO = pathlib.Path(__file__).resolve().parents[2]
BENCH_REL = "benchmarks/LBM-SUBOFF-BENCH"
CASE_REL = BENCH_REL + "/case.json"
RESULTS_REL = BENCH_REL + "/results.json"
SOLVER_RUNS_REL = BENCH_REL + "/solver_runs"
REFS_REL = "benchmarks/pending/suboff_highre_resistance/refs_lock.json"
SOLVER_RUN_REL = BENCH_REL + "/solver_run.py"
EVIDENCE_REL = "docs/suboff_accuracy/X144_x52_reference_fix.json"

# SuboffWallModelLesConfig.ct_reference dataclass default (AFF-8 anchor 1).
AFF8_DEFAULT_CT_REFERENCE = 0.003667

# Relative tolerance for "artifact carries the repaired per-anchor reference".
REPAIR_MATCH_REL_TOL = 1e-9


def _finite_positive(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a real number, got {value!r}")
    value = float(value)
    if not math.isfinite(value) or value <= 0.0:
        raise ValueError(f"{name} must be finite and positive, got {value!r}")
    return value


def repaired_ct_reference(hull_type: object, speed_knots: object, refs: object) -> float:
    """Per-anchor experimental C_T for one Table 14 configuration row.

    Zero hand-copy: the force comes from the in-repo Table 14 registry
    (``tensorlbm.suboff_reference_data.get_tow_tank_resistance_points``) and
    the fluid constants from the refs lock, exactly like the benchmark's own
    ``run.py`` path P1. Fail-closed: every invalid input raises ValueError.
    """
    if not isinstance(hull_type, str) or not hull_type:
        raise ValueError(f"hull_type must be a non-empty string, got {hull_type!r}")
    ht = hull_type.upper()
    if ht == "BARE_HULL":
        table_key = "bare_hull"
    elif ht == "FULL":
        table_key = "full"
    else:
        raise ValueError(f"hull_type must be BARE_HULL or FULL, got {hull_type!r}")
    v_kn = _finite_positive(speed_knots, "speed_knots")
    if not isinstance(refs, dict):
        raise ValueError(f"refs must be the refs_lock dict, got {type(refs).__name__}")
    try:
        rho = _finite_positive(refs["assumptions"]["rho"], "refs.assumptions.rho")
        wsa = _finite_positive(
            refs["S1_Table1_verbatim"]["WSA_m2"], "refs.S1_Table1_verbatim.WSA_m2"
        )
    except (KeyError, TypeError) as exc:
        raise ValueError(f"refs_lock missing required key: {exc}") from exc

    from tensorlbm.suboff_reference_data import get_tow_tank_resistance_points

    match = None
    for point in get_tow_tank_resistance_points(table_key):
        if abs(float(point.speed_knots) - v_kn) <= 1e-9:
            match = point
            break
    if match is None:
        raise ValueError(f"no Table 14 {table_key} row at speed {v_kn} kn")
    v_ms = float(match.speed_mps)
    return float(match.resistance_n) / (0.5 * rho * v_ms * v_ms * wsa)


def load_refs(repo_root: pathlib.Path | None = None) -> dict:
    root = pathlib.Path(repo_root) if repo_root is not None else REPO
    return json.loads((root / REFS_REL).read_text(encoding="utf-8"))


def detect_artifact_defects(repo_root: pathlib.Path | None = None) -> list[dict]:
    """Scan the bare-hull solver_runs artifacts for the X52 reference defect.

    Returns one dict per artifact with the artifact's recorded reference,
    the repaired per-anchor reference, and the defect flag.
    """
    root = pathlib.Path(repo_root) if repo_root is not None else REPO
    refs = load_refs(root)
    case = json.loads((root / CASE_REL).read_text(encoding="utf-8"))
    anchor_speed = {a["id"]: float(a["speed_kn"]) for a in case["anchors"]}
    out: list[dict] = []
    for path in sorted((root / SOLVER_RUNS_REL).glob("*.json")):
        art = json.loads(path.read_text(encoding="utf-8"))
        meta = art.get("benchmark_meta", {})
        cfg = art.get("configuration", {})
        res = art.get("result", {})
        anchor = meta.get("anchor")
        hull = cfg.get("hull_type")
        speed_kn = meta.get("anchor_speed_kn")
        if speed_kn is None and anchor in anchor_speed:
            speed_kn = anchor_speed[anchor]
        ct_ref = res.get("ct_reference")
        ct_cv = res.get("Ct_cv")
        err_pct = res.get("reference_error_pct")
        row: dict = {
            "file": str(path.relative_to(root)),
            "run_id": meta.get("run_id"),
            "anchor": anchor,
            "hull_type": hull,
            "anchor_speed_kn": speed_kn,
            "artifact_ct_reference": ct_ref,
            "artifact_Ct_cv": ct_cv,
            "artifact_reference_error_pct": err_pct,
        }
        try:
            repaired = repaired_ct_reference(hull, speed_kn, refs)
        except ValueError as exc:
            row.update(
                {
                    "repaired_ct_reference": None,
                    "defective": None,
                    "defect_kind": f"unrepairable_input: {exc}",
                    "repaired_reference_error_pct": None,
                }
            )
            out.append(row)
            continue
        matches = (
            isinstance(ct_ref, (int, float))
            and math.isfinite(ct_ref)
            and abs(float(ct_ref) - repaired) <= REPAIR_MATCH_REL_TOL * repaired
        )
        row["repaired_ct_reference"] = repaired
        row["defective"] = not matches
        if not matches:
            row["defect_kind"] = (
                "aff8_default_inherited"
                if isinstance(ct_ref, (int, float))
                and abs(float(ct_ref) - AFF8_DEFAULT_CT_REFERENCE) <= 1e-15
                else "reference_mismatch"
            )
        else:
            row["defect_kind"] = None
        if isinstance(ct_cv, (int, float)) and math.isfinite(ct_cv):
            row["repaired_reference_error_pct"] = (
                abs(float(ct_cv) - repaired) / repaired * 100.0
            )
        else:
            row["repaired_reference_error_pct"] = None
        out.append(row)
    return out


def minimal_diff_text() -> str:
    """The minimal fix for solver_run.py (documentation; not applied here)."""
    return (
        "--- a/benchmarks/LBM-SUBOFF-BENCH/solver_run.py\n"
        "+++ b/benchmarks/LBM-SUBOFF-BENCH/solver_run.py\n"
        "@@ SuboffWallModelLesConfig constructor call @@\n"
        "     cfg = SuboffWallModelLesConfig(\n"
        "         nx=int(grid[\"nx\"]),\n"
        "         ny=int(grid[\"ny\"]),\n"
        "         nz=int(grid[\"nz\"]),\n"
        "         hull_length=float(grid[\"hull_length_lu\"]),\n"
        "         hull_type=case[\"hull_configuration\"][\"solver_hull_type\"],\n"
        "         mesh_source=case[\"hull_configuration\"][\"solver_mesh_source\"],\n"
        "+        # X144/X52 repair: the dataclass default ct_reference=0.003667 is the\n"
        "+        # AFF-8 full-configuration anchor; the bare-hull benchmark must use the\n"
        "+        # per-anchor Table 14 configuration-1 reference (zero hand-copy, same\n"
        "+        # derivation as run.py path P1).\n"
        "+        ct_reference=repaired_ct_reference(\n"
        "+            case[\"hull_configuration\"][\"solver_hull_type\"],\n"
        "+            float(\n"
        "+                next(a for a in case[\"anchors\"] if a[\"id\"] == args.anchor)[\"speed_kn\"]\n"
        "+            ),\n"
        "+            refs,\n"
        "+        ),\n"
        "         reynolds=re_anchor,\n"
        "         resolved_reynolds=resolved_re,\n"
    )


def apply_minimal_diff_to_source(source_text: str) -> str:
    """Apply the minimal fix to an in-memory copy of solver_run.py source.

    Inserts the ``ct_reference=`` keyword into the ``SuboffWallModelLesConfig``
    constructor call, right after the ``mesh_source=`` line. Raises ValueError
    if the anchor line is not found (fail-closed) or already patched.
    """
    if "ct_reference=repaired_ct_reference(" in source_text:
        raise ValueError("source already carries the X144 repair")
    anchor_line = '        mesh_source=case["hull_configuration"]["solver_mesh_source"],\n'
    if anchor_line not in source_text:
        raise ValueError("SuboffWallModelLesConfig mesh_source anchor line not found")
    insertion = (
        "        # X144/X52 repair: per-anchor Table 14 reference (zero hand-copy);\n"
        "        # the dataclass default 0.003667 is the AFF-8 full-configuration anchor.\n"
        "        ct_reference=repaired_ct_reference(\n"
        '            case["hull_configuration"]["solver_hull_type"],\n'
        "            float(\n"
        '                next(a for a in case["anchors"] if a["id"] == args.anchor)["speed_kn"]\n'
        "            ),\n"
        "            refs,\n"
        "        ),\n"
    )
    return source_text.replace(anchor_line, anchor_line + insertion, 1)


def build_evidence(repo_root: pathlib.Path | None = None) -> dict:
    """Recompute the full evidence bundle (deterministic, no solver steps)."""
    root = pathlib.Path(repo_root) if repo_root is not None else REPO
    refs = load_refs(root)
    case = json.loads((root / CASE_REL).read_text(encoding="utf-8"))
    results = json.loads((root / RESULTS_REL).read_text(encoding="utf-8"))
    bench_refs = {
        r["run_id"]: r.get("CT_ref_S0")
        for r in results.get("solver_runs", [])
    }

    anchors = {}
    for a in case["anchors"]:
        repaired = repaired_ct_reference(
            case["hull_configuration"]["solver_hull_type"], float(a["speed_kn"]), refs
        )
        anchors[a["id"]] = {
            "speed_kn": float(a["speed_kn"]),
            "repaired_ct_reference": repaired,
        }

    artifacts = detect_artifact_defects(root)
    n_defective = sum(1 for r in artifacts if r["defective"])

    # Cross-check the repair against the benchmark's own per-run reference.
    cross = []
    for r in artifacts:
        bench = bench_refs.get(r["run_id"])
        rel = None
        if bench is not None and r["repaired_ct_reference"] is not None:
            rel = abs(r["repaired_ct_reference"] - float(bench)) / float(bench)
        cross.append(
            {
                "run_id": r["run_id"],
                "anchor": r["anchor"],
                "repaired": r["repaired_ct_reference"],
                "benchmark_own_CT_ref_S0": bench,
                "rel_diff": rel,
            }
        )
    max_rel = max((c["rel_diff"] for c in cross if c["rel_diff"] is not None), default=None)

    # Source-level defect: solver_run.py must currently omit ct_reference.
    src = (root / SOLVER_RUN_REL).read_text(encoding="utf-8")
    ctor = src[src.index("SuboffWallModelLesConfig("):]
    ctor = ctor[: ctor.index(")\n", ctor.index("device="))]
    source_defect = "ct_reference" not in ctor
    patched = apply_minimal_diff_to_source(src)
    patched_ctor = patched[patched.index("SuboffWallModelLesConfig("):]
    patched_ctor = patched_ctor[: patched_ctor.index(")\n", patched_ctor.index("device="))]
    patched_ok = "ct_reference=repaired_ct_reference(" in patched_ctor

    return {
        "lane": "X144",
        "target": "X52",
        "kind": "audit",
        "defect": (
            "LBM-SUBOFF-BENCH bare-hull artifacts inherit the AFF-8 default "
            "ct_reference=0.003667 because solver_run.py never passes ct_reference"
        ),
        "aff8_default_ct_reference": AFF8_DEFAULT_CT_REFERENCE,
        "anchors": anchors,
        "artifacts": artifacts,
        "n_artifacts": len(artifacts),
        "n_defective": n_defective,
        "cross_check_vs_benchmark_own_reference": cross,
        "max_rel_diff_vs_benchmark_own_reference": max_rel,
        "source_level_defect_present": source_defect,
        "patched_source_carries_repair": patched_ok,
        "minimal_diff": minimal_diff_text(),
        "checks": {
            "all_artifacts_defective": n_defective == len(artifacts) and len(artifacts) == 4,
            "repair_matches_benchmark_own_reference_1e-12": (
                max_rel is not None and max_rel <= 1e-12
            ),
            "source_defect_present": source_defect,
            "patch_applies_and_carries_repair": patched_ok,
        },
    }


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if "--check" not in argv:
        print(__doc__)
        return 2
    ev = build_evidence()
    out = REPO / EVIDENCE_REL
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(ev, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    ok = all(ev["checks"].values())
    print(
        json.dumps(
            {
                "check": "PASS" if ok else "FAIL",
                "n_defective": ev["n_defective"],
                "n_artifacts": ev["n_artifacts"],
                "max_rel_diff_vs_benchmark_own_reference": ev[
                    "max_rel_diff_vs_benchmark_own_reference"
                ],
                "source_defect_present": ev["source_level_defect_present"],
                "patched_source_carries_repair": ev["patched_source_carries_repair"],
                "evidence": str(out),
            },
            ensure_ascii=False,
        )
    )
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
