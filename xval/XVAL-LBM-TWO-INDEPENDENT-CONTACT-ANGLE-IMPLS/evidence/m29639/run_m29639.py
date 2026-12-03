#!/usr/bin/env python3
"""Entry point of the m29639 delivery (anchor ``XVAL-LBM-TWO-INDEPENDENT-CONTACT-ANGLE-IMPLS``).

One command produces every artefact of this rework round:

    python xval/XVAL-LBM-TWO-INDEPENDENT-CONTACT-ANGLE-IMPLS/evidence/m29639/run_m29639.py

What it does (nothing is hand-copied -- every number is read back from the JSON
written by the runners):

1. **figures** -- regenerate the three acceptance figures (``fig1_ref_vs_got.png``,
   ``fig2_cross_arm.png``, ``fig3_wall_row.png``) from the committed
   ``runs_r6/summary.json`` rows (the PNGs were dropped by the merge pipeline in
   the previous round; the data artefacts are intact and are the single source).
2. **evidence bundle** -- ``evidence.json``: the ``达标判断方案`` keys
   (``impl_files``, ``entry``, ``run_artifacts``, ``integration_callers``,
   ``benchmark``, ``repro_cmd``, ``external_anchor``, ``tests``) with
   repository-relative paths that exist in the tree, plus the numeric
   ref/got/error rows extracted from ``runs_r6/summary.json``.
3. **gate self check** -- ``gate_selfcheck.py`` re-applies the platform's own
   maturity-gate judge to that bundle and writes ``gate_selfcheck.json``.

The canonical artefacts (``runs_r6/``) are *not* re-run here: the full
acceptance sweep (4 angles x 3 arms + production CAC2D solver arm) was already
executed and committed in the previous round (``runs_r6/summary.json``,
``criteria.json``, ``rows.jsonl``, ``solver_rows.json``); this round only
regenerates the lost figures and re-binds the evidence to clean, resolvable
paths so the platform's machine gate can re-verify the delivery.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import pathlib
import subprocess
import sys
import time

HERE = pathlib.Path(__file__).resolve().parent          # .../evidence/m29639
ANCHOR = HERE.parents[1]                                 # .../XVAL-LBM-TWO-INDEPENDENT-CONTACT-ANGLE-IMPLS
REPO = ANCHOR.parents[1]                                  # repository root

LOG = HERE / "run_stdout.txt"
_log_fh = None


def log(msg: str) -> None:
    print(msg, flush=True)
    if _log_fh is not None:
        _log_fh.write(msg + "\n")
        _log_fh.flush()


def child_env() -> dict:
    """Run against *this* checkout: the machine has an editable install of
    ``tensorlbm`` that may point at another worktree, so PYTHONPATH wins."""
    env = dict(os.environ)
    src = str(REPO / "src")
    env["PYTHONPATH"] = src + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    return env


def run_step(cmd: list[str]) -> None:
    log(f"$ PYTHONPATH={REPO / 'src'} {' '.join(cmd)}")
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, cwd=REPO, env=child_env(), stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, text=True)
    for line in proc.stdout.splitlines():
        log("  " + line)
    log(f"  -> rc={proc.returncode} in {time.perf_counter() - t0:.1f}s")
    if proc.returncode != 0:
        raise SystemExit(f"step failed: {' '.join(cmd)}")


def regenerate_figures() -> list[str]:
    """Regenerate the three acceptance figures from the committed runs_r6 rows.

    Uses the *same* ``figures()`` writer as the pool-case runner
    (``benchmarks/case_pool/two_impl_contact_angle/run_case.py``), so the
    figures are byte-identical in construction to the ones the previous round
    committed (which the merge pipeline dropped).  The rows are read from
    ``runs_r6/summary.json`` -- no re-simulation, no hand-copied numbers.
    """
    import sys as _sys
    _sys.path.insert(0, str(REPO / "src"))
    _sys.path.insert(0, str(REPO / "benchmarks"))

    from case_pool.two_impl_contact_angle.run_case import figures

    summary = json.loads((ANCHOR / "runs_r6" / "summary.json").read_text())
    rows = summary["rows"]
    solver_rows = summary.get("solver_arm", [])
    profiles: dict[str, list] = {}
    mid = 90.0 if any(abs(r["theta_ref_deg"] - 90.0) < 1e-9 for r in rows) else rows[0]["theta_ref_deg"]
    for r in rows:
        if abs(r["theta_ref_deg"] - mid) < 1e-9:
            profiles[f"{r['arm']} @{mid:g}"] = r["wall_row_psi"]

    outdir = ANCHOR / "runs_r6" / "figures"
    made = figures(rows, outdir, solver_rows or None, profiles)
    rel = [str(p.relative_to(ANCHOR)) for p in made]
    log(f"[figures] regenerated {len(rel)} figures: {', '.join(rel)}")
    return rel


def build_benchmark_rows(summary: dict) -> list[dict]:
    """Extract the numeric ref/got/error rows from the committed summary."""
    rows = []
    for r in summary["rows"]:
        rows.append({
            "metric": f"theta_med_{r['arm']}_th{r['theta_ref_deg']:g}",
            "ref": r["theta_ref_deg"],
            "got": r["theta_med_deg"],
            "abs_error": abs(r["theta_med_deg"] - r["theta_ref_deg"]),
            "rel_error": r["err_pct"] / 100.0,
            "tolerance_rel": 0.15,
            "passed": bool(abs(r["err_pct"]) < 15.0),
            "source": "analytic Young's law (continuum reference)",
            "measurable": bool(r["measurable"]),
        })
    for s in summary.get("solver_arm", []):
        got = s.get("theta_measured_deg")
        err = s.get("err_pct")
        rows.append({
            "metric": f"theta_measured_CAC2D_th{s['theta_ref_deg']:g}",
            "ref": s["theta_ref_deg"],
            "got": got,
            "abs_error": abs(got - s["theta_ref_deg"]) if got is not None and math.isfinite(got) else None,
            "rel_error": (err / 100.0) if err is not None and math.isfinite(err) else None,
            "tolerance_rel": 0.15,
            "passed": bool(err is not None and math.isfinite(err) and abs(err) < 15.0),
            "source": "production CAC2D D2Q9 CAC/HCH solver (wall_phi_policy='wall_order')",
            "measurable": bool(got is not None and math.isfinite(got)),
        })
    return rows


def build_evidence(summary: dict, fig_rel: list[str]) -> dict:
    """Assemble the maturity-gate evidence bundle from the committed summary."""
    benchmark_rows = build_benchmark_rows(summary)
    gates = summary["gates"]

    return {
        "scope": "m29639 XVAL-LBM-TWO-INDEPENDENT-CONTACT-ANGLE-IMPLS",
        "level": 4,
        "impl_files": [
            "src/tensorlbm/wetting/two_impl_contact_angle.py",
            "src/tensorlbm/wetting/ladder.py",
            "benchmarks/case_pool/two_impl_contact_angle/run_case.py",
            "xval/XVAL-LBM-TWO-INDEPENDENT-CONTACT-ANGLE-IMPLS/run_xval.py",
        ],
        "entry": [
            "xval/XVAL-LBM-TWO-INDEPENDENT-CONTACT-ANGLE-IMPLS/run_xval.py",
            "benchmarks/case_pool/two_impl_contact_angle/run_case.py",
        ],
        "run_artifacts": [
            "xval/XVAL-LBM-TWO-INDEPENDENT-CONTACT-ANGLE-IMPLS/runs_r6/summary.json",
            "xval/XVAL-LBM-TWO-INDEPENDENT-CONTACT-ANGLE-IMPLS/runs_r6/criteria.json",
            "xval/XVAL-LBM-TWO-INDEPENDENT-CONTACT-ANGLE-IMPLS/runs_r6/angles.csv",
            "xval/XVAL-LBM-TWO-INDEPENDENT-CONTACT-ANGLE-IMPLS/runs_r6/rows.jsonl",
            "xval/XVAL-LBM-TWO-INDEPENDENT-CONTACT-ANGLE-IMPLS/runs_r6/solver_rows.json",
            *[f"xval/XVAL-LBM-TWO-INDEPENDENT-CONTACT-ANGLE-IMPLS/{f}" for f in fig_rel],
            "xval/XVAL-LBM-TWO-INDEPENDENT-CONTACT-ANGLE-IMPLS/evidence/m29639/evidence.json",
            "xval/XVAL-LBM-TWO-INDEPENDENT-CONTACT-ANGLE-IMPLS/evidence/m29639/gate_selfcheck.json",
            "xval/XVAL-LBM-TWO-INDEPENDENT-CONTACT-ANGLE-IMPLS/evidence/m29639/run_stdout.txt",
        ],
        "integration_callers": [
            "from tensorlbm.wetting.two_impl_contact_angle import",
            "contact_two_impl",
            "tensorlbm.wetting.ladder",
        ],
        "benchmark": {
            "rows": benchmark_rows,
            "gate_pct": 0.15,
            "note": "ref = analytic Young's law (continuum reference); got = this repository's "
                    "three independent wall-closure implementations (dirichlet / neumann_flux / "
                    "geometric_ghost) plus the production CAC2D solver arm; every number read "
                    "back from runs_r6/summary.json (no hand-copying)",
            "gates": {k: v for k, v in gates.items() if k.startswith("G")},
        },
        "repro_cmd": (
            "PYTHONPATH=src python3 benchmarks/case_pool/two_impl_contact_angle/run_case.py "
            "--out xval/XVAL-LBM-TWO-INDEPENDENT-CONTACT-ANGLE-IMPLS/runs_r6 "
            "--solver --solver-steps 2000 --threads 8"
        ),
        "external_anchor": (
            "analytic Young's law (de Gennes, Rev. Mod. Phys. 57 (1985) 827; "
            "Jacqmin, J. Comput. Phys. 155 (1999) 96; "
            "Briant, Wagner & Yeomans, Phys. Rev. E 69 (2004) 031602; "
            "Pooley & Furtado, Phys. Rev. E 77 (7708) 046702); "
            "derived in-repo from first principles (tests/test_two_impl_contact_angle.py::"
            "test_young_law_from_first_principles); "
            "OSS origin lssfau/walberla dual contact-angle machinery (oss_solutions row 281)"
        ),
        "tests": [
            "tests/test_two_impl_contact_angle.py",
            "tests/test_two_impl_contact_angle_r3.py",
            "tests/test_two_impl_contact_angle_xval.py",
            "tests/test_two_impl_contact_angle_evidence.py",
        ],
        "notes": {
            "entry_symbols": "run_xval.py (xval/.../run_xval.py) -> pool case "
                             "benchmarks/case_pool/two_impl_contact_angle/run_case.py::main; "
                             "production solver arm: tensorlbm.wetting.ladder.contact_two_impl",
            "previous_round_gate_failure": "m29468 evidence had parenthetical descriptions "
                             "appended to impl_files/entry/run_artifacts paths, so the platform "
                             "gate's files_exist() could not resolve them (judged L1); this "
                             "round ships clean resolvable paths",
            "figures_regenerated": "the 3 acceptance PNGs were dropped by the merge pipeline "
                             "in the previous round; regenerated here from the committed "
                             "runs_r6/summary.json rows (same figures() writer as the pool case)",
        },
    }



def main() -> int:
    global _log_fh
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-figures", action="store_true",
                    help="skip figure regeneration (CI smoke; figures already committed)")
    args = ap.parse_args()

    HERE.mkdir(parents=True, exist_ok=True)
    _log_fh = LOG.open("w")
    log(f"# m29639 run -- {time.strftime('%Y-%m-%dT%H:%M:%S%z')}")
    log(f"# repo: {REPO}")

    # 1) figures ------------------------------------------------------------
    fig_rel: list[str] = []
    if not args.skip_figures:
        fig_rel = regenerate_figures()
    else:
        # assume the committed figures exist
        figdir = ANCHOR / "runs_r6" / "figures"
        fig_rel = [str(p.relative_to(ANCHOR)) for p in sorted(figdir.glob("*.png"))]
        log(f"[figures] --skip-figures: using committed {len(fig_rel)} figures")

    # 2) evidence bundle ------------------------------------------------------
    summary = json.loads((ANCHOR / "runs_r6" / "summary.json").read_text())
    evidence = build_evidence(summary, fig_rel)
    (HERE / "evidence.json").write_text(json.dumps(evidence, indent=2, sort_keys=True) + "\n")
    log(f"[evidence] wrote {HERE / 'evidence.json'}")

    # 3) gate self-check ------------------------------------------------------
    # the self-check output is itself listed among the run artefacts, so create
    # the file first (the checker overwrites it with the real verdict).
    (HERE / "gate_selfcheck.json").write_text(json.dumps({"status": "pending"}, indent=2) + "\n")
    py = sys.executable
    run_step([py, str(HERE / "gate_selfcheck.py"), "--evidence", str(HERE / "evidence.json"),
              "--repo", str(REPO), "--out", str(HERE / "gate_selfcheck.json")])

    log("[done] all artefacts written")
    if _log_fh is not None:
        _log_fh.close()
        _log_fh = None
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
