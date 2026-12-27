#!/usr/bin/env python3
"""Zero-hand-copy verdict builder for BENCH-LBM-SQUARE-CYL-RE100-NORBERG-VERIFIED (R2).

Reads the run artifacts produced by ``run.py`` (results.json + series.npz) and
the case spec (refs/tolerance), and writes ``verdict.json``.  Every number in
the verdict is injected from the artifacts — nothing is typed by hand.

Beyond the headline comparison it records

* **integrity checks** — finite field, no checkpoint resume, warm-up discarded,
  artifact digests matching the ones recorded inside ``results.json``;
* **window sensitivity** — Cd/St re-estimated over the last 50 % / 25 % / 12.5 %
  of the run (stationarity check that needs no extra simulation);
* **Cd block SEM** — standard error of the window mean over blocks of one
  shedding period (statistical uncertainty of the scored quantity);
* **prior evidence** — the R1 independent run and its D=10 resolution study,
  passed with ``--prev-results`` / ``--sens-results`` and labelled as *not*
  measured in this round;
* **cross-device repeatability** — optional GPU rerun (``--gpu-results``).

Usage::

    python3 benchmarks/LBM-SQUARE-CYL-RE100-NORBERG-VERIFIED/make_verdict.py \
        --results runs/LBM-SQUARE-CYL-RE100-NORBERG-VERIFIED-r2/results.json \
        --case benchmarks/LBM-SQUARE-CYL-RE100-NORBERG-VERIFIED/case.json \
        --out benchmarks/LBM-SQUARE-CYL-RE100-NORBERG-VERIFIED/verdict.json \
        --mission-id 35475 --round 2 --job-id cjNNNNN --node m22
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def _load_run_module():
    spec = importlib.util.spec_from_file_location("_norberg_run", HERE / "run.py")
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


RUN = _load_run_module()


def _sha256(path: Path) -> str | None:
    try:
        return hashlib.sha256(Path(path).read_bytes()).hexdigest()
    except OSError:
        return None


def window_sensitivity(series_path: Path, res: dict) -> dict:
    """Re-estimate Cd/St over progressively shorter trailing windows."""
    ser = np.load(series_path)
    cd, cl = ser["cd"], ser["cl"]
    n = int(cd.size)
    D, u_in = float(res["D"]), float(res["u_in"])
    out = {}
    for frac in (0.5, 0.25, 0.125):
        start = int(round((1.0 - frac) * n))
        st, st_cross = RUN.strouhal_from_lift(cl[start:], 1.0, D, u_in)
        out[f"last_{int(frac * 100)}_pct"] = {
            "analyze_from": start,
            "n_samples": int(n - start),
            "Cd": round(float(cd[start:].mean()), 4),
            "St_fft": round(st, 4) if math.isfinite(st) else None,
            "St_crossing": round(st_cross, 4) if math.isfinite(st_cross) else None,
        }
    return out


def cd_block_sem(series_path: Path, res: dict) -> dict:
    """Standard error of the window-mean Cd over blocks of one shedding period."""
    ser = np.load(series_path)
    cd = ser["cd"]
    w0 = int(res.get("analyze_from", cd.size // 2))
    win = cd[w0:]
    D, u_in, st = float(res["D"]), float(res["u_in"]), res.get("st")
    if not st:
        return {"n_blocks": 0, "sem": None}
    period = int(round(D / (float(st) * u_in)))  # dt = 1 lattice step
    n_blocks = win.size // period
    if n_blocks < 2:
        return {"n_blocks": n_blocks, "sem": None}
    blocks = win[: n_blocks * period].reshape(n_blocks, period).mean(axis=1)
    sem = float(blocks.std(ddof=1) / math.sqrt(n_blocks))
    return {
        "block_len_steps": period,
        "n_blocks": int(n_blocks),
        "sem": round(sem, 5),
        "rel_sem": round(sem / float(win.mean()), 5),
    }


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--case", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--mission-id", type=int, required=True)
    ap.add_argument("--round", type=int, default=2)
    ap.add_argument("--job-id", default="")
    ap.add_argument("--node", default="")
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--notes", default="")
    ap.add_argument(
        "--series", default=None, help="series.npz (defaults to <results dir>/series.npz)"
    )
    ap.add_argument(
        "--artifact-prefix", default="benchmarks/LBM-SQUARE-CYL-RE100-NORBERG-VERIFIED/"
    )
    ap.add_argument("--docs-dir", default="docs/m35475/figures/")
    ap.add_argument(
        "--prev-results", default=None, help="R1 results.json (prior evidence, not this round)"
    )
    ap.add_argument("--prev-job-id", default="")
    ap.add_argument("--prev-series", default=None, help="R1 series.npz (freshness evidence)")
    ap.add_argument(
        "--sens-results", default=None, help="R1 D=10 sensitivity results.json (prior evidence)"
    )
    ap.add_argument("--sens-job-id", default="")
    ap.add_argument("--gpu-results", default=None, help="cross-device (cuda) rerun results.json")
    ap.add_argument("--gpu-job-id", default="")
    ap.add_argument(
        "--control-results",
        default=None,
        help="deliberately mis-specified smoke run (positive control)",
    )
    args = ap.parse_args(argv)

    res_path = Path(args.results)
    res = json.loads(res_path.read_text())
    case = json.loads(Path(args.case).read_text())
    refs = {r["quantity"]: r for r in case["ref"] if r.get("scored", True)}
    tol = float(case["tolerance"]["rel_tol"])

    got_cd = res["cd"]
    got_st = res["st"]
    ref_cd = float(refs["Cd"]["value"])
    ref_st = float(refs["St"]["value"])
    err_cd = abs(got_cd - ref_cd) / ref_cd
    err_st = abs(got_st - ref_st) / ref_st if got_st is not None else None

    series_path = Path(args.series) if args.series else res_path.parent / "series.npz"
    windows = window_sensitivity(series_path, res) if series_path.exists() else None
    sem = cd_block_sem(series_path, res) if series_path.exists() else None

    prov = res.get("provenance", {})
    st_cross = res.get("st_crossing")
    integrity = {
        "finite_field": bool(res.get("finite")),
        "no_checkpoint_resume": int(res.get("resumed_from", 0)) == 0,
        "warmup_discarded": int(res.get("analyze_from", 0))
        == int(res["steps"] * res.get("warmup_frac", 0.5)),
        "series_digest_matches_results": (
            prov.get("series_sha256") == _sha256(series_path) if series_path.exists() else False
        ),
        "st_estimators_agree_within_2pct": (
            bool(st_cross and got_st and abs(st_cross - got_st) / got_st <= 0.02)
        ),
    }
    integrity_ok = all(integrity.values())

    pass_cd = bool(err_cd <= tol)
    pass_st = bool(err_st is not None and err_st <= tol)
    verdict = "PASS" if (pass_cd and pass_st and integrity_ok) else "FAIL"

    prior = None
    if args.prev_results:
        pres = json.loads(Path(args.prev_results).read_text())
        prior = {
            "what": "R1 independent rerun (mission 35460) — prior evidence, not measured in this round",
            "job_id": args.prev_job_id,
            "Cd": pres["cd"],
            "St": pres["st"],
            "St_crossing": pres.get("st_crossing"),
            "Cl_amp": pres.get("cl_amp"),
            "elapsed_s": pres.get("elapsed_s"),
            "delta_vs_this_round": {
                "Cd_rel": round(abs(pres["cd"] - got_cd) / got_cd, 5),
                "St_rel": round(abs(pres["st"] - got_st) / got_st, 5)
                if pres.get("st") and got_st
                else None,
            },
        }
        if args.prev_series and Path(args.prev_series).exists() and series_path.exists():
            a = np.load(args.prev_series)
            b = np.load(series_path)
            d_cd = np.abs(a["cd"] - b["cd"])
            d_cl = np.abs(a["cl"] - b["cl"])
            prior["series_vs_this_round"] = {
                "what": "element-wise comparison of the two full Cd/Cl histories (fresh-run evidence)",
                "cd_max_abs_diff": float(d_cd.max()),
                "cl_max_abs_diff": float(d_cl.max()),
                "bitwise_identical": bool(d_cd.max() == 0.0 and d_cl.max() == 0.0),
            }

    sens = None
    if args.sens_results:
        sres = json.loads(Path(args.sens_results).read_text())
        sens = {
            "what": "R1 resolution study: square side D=10 instead of D=20 (domain still 40D x 40D) — prior evidence",
            "job_id": args.sens_job_id,
            "D": sres["D"],
            "nx": sres["nx"],
            "ny": sres["ny"],
            "steps": sres["steps"],
            "tau": sres["tau"],
            "Cd": sres["cd"],
            "St": sres["st"],
            "St_crossing": sres.get("st_crossing"),
            "Cl_amp": sres.get("cl_amp"),
            "delta_vs_D20_this_round": {
                "Cd_rel": round(abs(sres["cd"] - got_cd) / got_cd, 4),
                "St_rel": (
                    round(abs(sres["st"] - got_st) / got_st, 4)
                    if sres.get("st") and got_st
                    else None
                ),
            },
        }

    cross = None
    if args.gpu_results:
        gres = json.loads(Path(args.gpu_results).read_text())
        d_cd = abs(gres["cd"] - got_cd) / got_cd
        d_st = abs(gres["st"] - got_st) / got_st if gres.get("st") and got_st else None
        cross = {
            "what": "cross-device repeatability: identical case run with --device cuda (float32 on GPU)",
            "job_id": args.gpu_job_id,
            "device": gres.get("provenance", {}).get("device"),
            "Cd": gres["cd"],
            "St": gres["st"],
            "St_crossing": gres.get("st_crossing"),
            "Cl_amp": gres.get("cl_amp"),
            "elapsed_s": gres.get("elapsed_s"),
            "delta_vs_cpu": {
                "Cd_rel": round(d_cd, 5),
                "St_rel": round(d_st, 5) if d_st is not None else None,
            },
            "agreement_within_1pct": bool(d_cd <= 0.01 and (d_st is None or d_st <= 0.01)),
        }

    control = None
    if args.control_results:
        cres = json.loads(Path(args.control_results).read_text())
        control = {
            "what": "positive control for the failure detector: deliberately mis-specified smoke run "
            "(8D x 8D domain, blockage 12.5 %, 300 steps) must be rejected",
            "nx": cres["nx"],
            "ny": cres["ny"],
            "steps": cres["steps"],
            "blockage": cres["blockage"],
            "Cd": cres["cd"],
            "pass": cres["benchmark"]["pass"],
            "rejected_as_expected": not any(cres["benchmark"]["pass"].values()),
        }

    pre = args.artifact_prefix
    artifact_files = [
        (f"{pre}results_r2.json", res_path),
        (f"{pre}series_r2.npz", series_path),
    ]
    if args.control_results:
        control_path = Path(args.control_results)
        artifact_files.append((f"{pre}{control_path.name}", control_path))
    artifact_docs = sorted(str(path) for path in Path(args.docs_dir).glob("*.png"))
    artifacts = [name for name, _ in artifact_files] + artifact_docs
    digests = {name: _sha256(p) for name, p in artifact_files if p.exists()}

    out = {
        "mission_id": args.mission_id,
        "round": args.round,
        "anchor": case.get("anchor", "BENCH-LBM-SQUARE-CYL-RE100-NORBERG-VERIFIED"),
        "case_code": case.get("code"),
        "verdict": verdict,
        "ref": {
            "Cd": {
                "value": ref_cd,
                "source": refs["Cd"]["source"],
                "locator": refs["Cd"]["locator"],
            },
            "St": {
                "value": ref_st,
                "source": refs["St"]["source"],
                "locator": refs["St"]["locator"],
            },
            "Cd_numerical_cluster": {
                "value": 1.488,
                "source": "Okajima 1982, JFM 132:209-227, Fig. 8 (cross-check, not scored)",
            },
        },
        "got": {
            "Cd": got_cd,
            "St": got_st,
            "St_crossing": st_cross,
            "Cl_amp": res.get("cl_amp"),
            "Cd_std_window": res.get("cd_std"),
            "shedding_periods_in_window": res.get("n_shedding_periods_in_window"),
        },
        "rel_error": {
            "Cd": round(err_cd, 4),
            "St": round(err_st, 4) if err_st is not None else None,
        },
        "tolerance": {"rel_tol": tol, "quantity": "Cd", "st_note": "St 同取 8%（锚点惯例）"},
        "pass": {"Cd": pass_cd, "St": pass_st, "integrity": integrity_ok},
        "integrity_checks": integrity,
        "run": {
            "job_id": args.job_id,
            "node": args.node,
            "threads": args.threads,
            "elapsed_s": res.get("elapsed_s"),
            "steps": res["steps"],
            "nx": res["nx"],
            "ny": res["ny"],
            "D": res["D"],
            "tau": res["tau"],
            "u_in": res["u_in"],
            "Re": res["Re"],
            "blockage": res.get("blockage"),
            "finite": res.get("finite"),
            "resumed_from": res.get("resumed_from"),
            "seed": res.get("seed"),
            "sponge": res.get("sponge"),
            "analyze_from": res.get("analyze_from"),
            "provenance": prov,
        },
        "cd_uncertainty": sem,
        "window_sensitivity": windows,
        "prior_evidence": {"r1_rerun": prior, "r1_resolution_D10": sens},
        "cross_device_repeatability": cross,
        "positive_control": control,
        "repro_cmd": (
            "PYTHONPATH=src python3 benchmarks/LBM-SQUARE-CYL-RE100-NORBERG-VERIFIED/run.py "
            "--case benchmarks/LBM-SQUARE-CYL-RE100-NORBERG-VERIFIED/case.json "
            "--out runs/LBM-SQUARE-CYL-RE100-NORBERG-VERIFIED-r2 --threads 48"
        ),
        "artifacts": artifacts,
        "artifact_sha256": digests,
        "artifacts_not_committed": [
            "field.npz (6.1 MB, final vorticity/velocity field) + full run dir: cluster fetch tarball "
            "/root/tp-agent/cluster/fetch/%s_%s.tar.gz"
            % (args.job_id or "cjNNNNN", args.node or "node"),
            *([] if artifact_docs else [args.docs_dir]),
        ],
        "notes": args.notes,
    }
    Path(args.out).write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n")
    print(
        json.dumps(
            {k: out[k] for k in ("verdict", "got", "rel_error", "pass", "integrity_checks")},
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
