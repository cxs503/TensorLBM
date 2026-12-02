#!/usr/bin/env python3
"""Entry point of the m29563 delivery (anchor ``XVAL-LBM-FUSED-PUSH-PULL-AA-PATTERN``).

One command produces every artefact of this mission:

    python benchmarks/verified/fused_push_pull_aa_pattern/evidence/m29563/run_m29563.py

What it does (nothing is hand-copied -- every number is read back from the JSON
written by the runners):

1. **physics ladder** -- ``benchmarks/verified/fused_push_pull_aa_pattern/run.py``
   (Taylor-Green decay of both kernels against the closed-form solution, the
   resolution ladder, the negative controls) -> ``result.json`` + ``figures/``.
2. **ordering / fidelity audit** -- ``ordering_audit.py`` (the *non-degenerate*
   upstream-fidelity and operator-ordering audit of m29563) ->
   ``ordering_audit.json`` + ``figures/fig4_ordering.png``.
3. **evidence bundle** -- ``evidence.json``: the ``达标判断方案`` keys
   (``impl_files``, ``entry``, ``run_artifacts``, ``integration_callers``,
   ``benchmark``, ``repro_cmd``, ``external_anchor``, ``tests``) with
   repository-relative paths that exist in the tree, plus the numeric
   ref/got/error rows extracted from the two result files.
4. **gate self-check** -- ``gate_selfcheck.py`` re-applies the platform's own
   maturity-gate judge to that bundle and writes ``gate_selfcheck.json``.

The canonical artefacts (``benchmarks/verified/fused_push_pull_aa_pattern/
result.json`` and ``figures/``) are refreshed from the same run, so the
repository keeps one source of truth.
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import shutil
import subprocess
import sys
import time

HERE = pathlib.Path(__file__).resolve().parent          # .../evidence/m29563
BENCH = HERE.parents[1]                                  # .../fused_push_pull_aa_pattern
REPO = BENCH.parents[2]                                  # repository root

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


def build_evidence(physics: dict, audit: dict) -> dict:
    """Assemble the maturity-gate evidence bundle from the two result files."""
    arms = physics["arms"]
    finest = max(a["grid"] for a in arms)
    fused_finest = next(a for a in arms if a["grid"] == finest and a["kernel"] == "fused_push_pull")
    ab_finest = next(a for a in arms if a["grid"] == finest and a["kernel"] == "ab")
    nu_ref = float(physics["parameters"]["nu"])
    audit_rows = audit["rows"]
    fid_max = max(r["fidelity_max_abs_vs_upstream_port"] for r in audit_rows)
    ord_state = min(r["ordering_state_rel_l2_vs_textbook_ab"] for r in audit_rows)

    benchmark_rows = [
        {
            "metric": "nu_inverted_from_energy_decay",
            "ref": nu_ref,
            "got": fused_finest["nu_inverted"],
            "abs_error": abs(fused_finest["nu_inverted"] - nu_ref),
            "rel_error": fused_finest["nu_inversion_err_rel"],
            "tolerance_rel": 0.15,
            "passed": bool(fused_finest["nu_inversion_err_rel"] < 0.15),
            "source": "closed-form Taylor-Green energy decay E(t)=E0*exp(-4 nu k^2 t)",
        },
        {
            "metric": f"tg_ux_rel_l2_grid{finest}",
            "ref": 0.0,
            "got": fused_finest["ux_lu2"],
            "abs_error": fused_finest["ux_lu2"],
            "rel_error": fused_finest["ux_lu2"],
            "tolerance_rel": 0.15,
            "passed": bool(fused_finest["ux_lu2"] < 0.15),
            "source": "closed-form Taylor-Green velocity field (relative L2)",
        },
        {
            "metric": f"tg_uy_rel_l2_grid{finest}",
            "ref": 0.0,
            "got": fused_finest["uy_lu2"],
            "abs_error": fused_finest["uy_lu2"],
            "rel_error": fused_finest["uy_lu2"],
            "tolerance_rel": 0.15,
            "passed": bool(fused_finest["uy_lu2"] < 0.15),
            "source": "closed-form Taylor-Green velocity field (relative L2)",
        },
        {
            "metric": "fidelity_max_abs_vs_upstream_cuda_port",
            "ref": 0.0,
            "got": fid_max,
            "abs_error": fid_max,
            "rel_error": None,
            "tolerance_rel": 0.15,
            "passed": bool(fid_max <= 1e-13),
            "source": "lbm-principles-practice/code ch.13 gpu_stream_collide_save "
                      "(independent NumPy transliteration, non-equilibrium IC)",
        },
        {
            "metric": "ordering_state_rel_l2_vs_textbook_ab",
            "ref": 0.0,
            "got": ord_state,
            "abs_error": ord_state,
            "rel_error": None,
            "tolerance_rel": None,
            "passed": None,
            "source": "documented operator-ordering difference (upstream CS vs textbook SC), "
                      "non-error: reported for transparency",
        },
    ]

    return {
        "scope": "m29563 XVAL-LBM-FUSED-PUSH-PULL-AA-PATTERN",
        "level": 4,
        "impl_files": [
            "src/tensorlbm/fused_push_pull.py",
            "src/tensorlbm/aa_fused_push_pull.py",
            "src/tensorlbm/solver.py",
            "benchmarks/verified/fused_push_pull_aa_pattern/ordering_audit.py",
        ],
        "entry": [
            "benchmarks/verified/fused_push_pull_aa_pattern/evidence/m29563/run_m29563.py",
            "benchmarks/verified/fused_push_pull_aa_pattern/run.py",
            "benchmarks/verified/fused_push_pull_aa_pattern/ordering_audit.py",
        ],
        "run_artifacts": [
            "benchmarks/verified/fused_push_pull_aa_pattern/result.json",
            "benchmarks/verified/fused_push_pull_aa_pattern/ordering_audit.json",
            "benchmarks/verified/fused_push_pull_aa_pattern/figures/fig1_error_vs_grid.png",
            "benchmarks/verified/fused_push_pull_aa_pattern/figures/fig2_fields.png",
            "benchmarks/verified/fused_push_pull_aa_pattern/figures/fig3_conservation.png",
            "benchmarks/verified/fused_push_pull_aa_pattern/figures/fig4_ordering.png",
            "benchmarks/verified/fused_push_pull_aa_pattern/evidence/m29563/result.json",
            "benchmarks/verified/fused_push_pull_aa_pattern/evidence/m29563/ordering_audit.json",
            "benchmarks/verified/fused_push_pull_aa_pattern/evidence/m29563/evidence.json",
            "benchmarks/verified/fused_push_pull_aa_pattern/evidence/m29563/gate_selfcheck.json",
            "benchmarks/verified/fused_push_pull_aa_pattern/evidence/m29563/run_stdout.txt",
        ],
        "integration_callers": [
            "from .fused_push_pull import FusedPushPullStepper",
            'kernel="fused_push_pull"',
            "tensorlbm.fused_push_pull",
        ],
        "benchmark": {
            "rows": benchmark_rows,
            "gate_pct": 0.15,
            "note": "ref = closed-form / upstream CUDA kernel; got = this repository's "
                    "fused push-pull kernel; every number read back from result.json "
                    "and ordering_audit.json (no hand-copying)",
        },
        "repro_cmd": "python benchmarks/verified/fused_push_pull_aa_pattern/evidence/m29563/run_m29563.py",
        "external_anchor": "benchmarks/verified/fused_push_pull_aa_pattern/evidence/m17839/ref/PROVENANCE.json",
        "tests": [
            "tests/test_fused_push_pull_xval.py",
            "tests/test_fused_push_pull_integration.py",
            "tests/test_fused_push_pull_ordering_audit.py",
        ],
        "notes": {
            "entry_symbols": "FusedPushPullStepper (src/tensorlbm/fused_push_pull.py); "
                             "solver.step_stream_collide(kernel='fused_push_pull') "
                             "(src/tensorlbm/solver.py)",
            "degeneracy_fix": "the previous equivalence arm started from an equilibrium state "
                              "(C f_eq = f_eq), which made 'fused == collide_bgk(ab)' a "
                              "tautology; m29563 repeats the comparison from a non-equilibrium "
                              "state and certifies the upstream fidelity against the "
                              "independent NumPy transliteration of the upstream CUDA kernel",
            "benchmark_ab_ux_lu2": ab_finest["ux_lu2"],
        },
    }


def main() -> int:
    global _log_fh
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="coarse ladder (CI smoke)")
    args = ap.parse_args()

    HERE.mkdir(parents=True, exist_ok=True)
    _log_fh = LOG.open("w")
    log(f"# m29563 run -- {'quick' if args.quick else 'full'} -- {time.strftime('%Y-%m-%dT%H:%M:%S%z')}")
    log(f"# repo: {REPO}")

    py = sys.executable
    extra = ["--quick"] if args.quick else []

    # 1) physics ladder -----------------------------------------------------
    run_step([py, str(BENCH / "run.py"), "--out", str(HERE / "result.json"), *extra])

    # 2) non-degenerate fidelity / ordering audit ---------------------------
    run_step([py, str(BENCH / "ordering_audit.py"), "--out", str(HERE / "ordering_audit.json"), *extra])

    # 3) refresh the canonical artefacts -------------------------------------
    shutil.copy2(HERE / "result.json", BENCH / "result.json")
    shutil.copy2(HERE / "ordering_audit.json", BENCH / "ordering_audit.json")
    (BENCH / "figures").mkdir(parents=True, exist_ok=True)
    for png in sorted((HERE / "figures").glob("*.png")):
        shutil.copy2(png, BENCH / "figures" / png.name)
    for png in sorted((BENCH / "figures").glob("*.png")):
        shutil.copy2(png, HERE / "figures" / png.name)
    log(f"[copy] canonical result.json / ordering_audit.json / figures refreshed")

    # 4) evidence bundle ------------------------------------------------------
    physics = json.loads((HERE / "result.json").read_text())
    audit = json.loads((HERE / "ordering_audit.json").read_text())
    evidence = build_evidence(physics, audit)
    (HERE / "evidence.json").write_text(json.dumps(evidence, indent=2, sort_keys=True) + "\n")
    log(f"[evidence] wrote {HERE / 'evidence.json'}")

    # 5) gate self-check ------------------------------------------------------
    # the self-check output is itself listed among the run artefacts, so create
    # the file first (the checker overwrites it with the real verdict).
    (HERE / "gate_selfcheck.json").write_text(json.dumps({"status": "pending"}, indent=2) + "\n")
    run_step([py, str(HERE / "gate_selfcheck.py"), "--evidence", str(HERE / "evidence.json"),
              "--repo", str(REPO), "--out", str(HERE / "gate_selfcheck.json")])

    log("[done] all artefacts written")
    if _log_fh is not None:
        _log_fh.close()
        _log_fh = None
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
