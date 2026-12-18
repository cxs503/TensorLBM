#!/usr/bin/env python3
"""Entry point: XVAL-LBM-PYTEST-BASELINE-REFERENCE (m29177 / m18463 / m18235).

Cross-validation of TensorLBM against the upstream ``pylbm``
pytest-baseline-reference practice (OSS pylbm/pylbm, inventoried at
``/root/oss-cache/pylbm``): commit a small reference block produced by a
real production run, and let plain ``pytest`` catch any silent numerical
regression with machine-precision tolerances.

Usage
-----
Generate a candidate baseline from a fresh production run::

    python benchmarks/cross_validation/cavity_cpu_baseline_reference/run_xval.py --generate

Default: run the production solver, compare the run's reference block
against the committed baseline, and write the machine-checkable
artifacts (regression JSON with ref-vs-got benchmark table, Ghia
centreline figure, run metadata) under ``outputs/cavity_cpu_baseline_reference/``::

    python benchmarks/cross_validation/cavity_cpu_baseline_reference/run_xval.py

Exit code 0 = regression PASS, 1 = FAIL, 2 = environment error.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT / "src"))

from tensorlbm.lid_driven_cavity import (  # noqa: E402
    GHIA_RE100,
    LidDrivenCavityConfig,
    run_lid_driven_cavity,
)
from tensorlbm.verification.baseline_reference import (  # noqa: E402
    generate_baseline,
    run_baseline_regression,
)

DEFAULT_OUTPUT = REPO_ROOT / "outputs" / "cavity_cpu_baseline_reference"
BASELINE = REPO_ROOT / "tests" / "reference" / "cavity_re100_nx33_u0.1_s300.npz"

# Fixed case definition (Re=100, u_lid=0.1, nx=33, 300 steps):
# small enough for a plain pytest run, large enough to be a real flow.
CASE = dict(nx=33, u_lid=0.1, re=100.0, n_steps=300, output_interval=300, seed=0)


def _run_case(output_root: Path) -> Path:
    cfg = LidDrivenCavityConfig(
        **CASE,
        output_root=output_root,
        overwrite=True,
        device="cpu",
        use_compile=False,
    )
    return run_lid_driven_cavity(cfg)


def _ghia_figure(run_dir: Path, out_png: Path) -> None:
    """Centreline u/u_lid vs Ghia (1982) Re=100 – the ref-vs-got curve."""
    meta = json.loads((run_dir / "run_metadata.json").read_text(encoding="utf-8"))
    csv_path = run_dir / "ghia_comparison.csv"
    rows = np.genfromtxt(csv_path, delimiter=",", names=True)
    y_pos = rows["y_pos"]
    u_lbm = rows["u_lbm"]
    ref = GHIA_RE100
    ref_y = np.asarray(ref["y"])
    ref_u = np.asarray(ref["u"])
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4.2))
    ax1.plot(ref_u, ref_y, "o-", ms=3, lw=1, label="Ghia 1982 (ref)")
    ax1.plot(u_lbm, y_pos, "s-", ms=3, lw=1, label="TensorLBM (got)")
    ax1.set_xlabel("u / u_lid")
    ax1.set_ylabel("y")
    ax1.set_title("Vertical centreline, Re=100")
    ax1.legend()
    ax1.grid(alpha=0.3)
    gh = meta.get("ghia_errors", {})
    ax2.bar(
        ["RMSE_u", "RMSE_v"],
        [gh.get("rmse_u", float("nan")), gh.get("rmse_v", float("nan"))],
        color=["tab:blue", "tab:orange"],
    )
    ax2.axhline(0.15, color="red", ls="--", lw=1, label="owner 15% gate")
    ax2.set_title("Ghia RMSE (headline convention)")
    ax2.legend()
    ax2.grid(alpha=0.3, axis="y")
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_png, dpi=140)
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--generate", action="store_true", help="write a candidate baseline")
    ap.add_argument(
        "--baseline", type=Path, help="reference to compare, or destination with --generate"
    )
    ap.add_argument("--out", type=Path, default=DEFAULT_OUTPUT, help="run output directory")
    args = ap.parse_args(argv)
    baseline = args.baseline or (args.out / "candidate_baseline.npz" if args.generate else BASELINE)

    args.out.mkdir(parents=True, exist_ok=True)
    run_dir = _run_case(args.out / "run")

    if args.generate:
        from tensorlbm.baseline_io import load_baseline_block

        block = load_baseline_block(run_dir / "reference_block.npz")
        fields = {k: v for k, v in block.items() if k != "meta"}
        generate_baseline(
            baseline,
            fields,
            case=block["meta"]["case"],
            config=block["meta"].get("config", {}),
        )
        print(f"baseline written: {baseline}")
        return 0

    payload = run_baseline_regression(
        run_dir,
        baseline,
        args.out / "baseline_regression.json",
        case="cavity_re100_nx33_u0.1_s300",
    )
    _ghia_figure(run_dir, args.out / "figures" / "fig1_ghia_centerlines.png")
    (args.out / "run_metadata.json").write_text(
        (run_dir / "run_metadata.json").read_text(encoding="utf-8"), encoding="utf-8"
    )
    verdict = payload["verdict"]
    print(json.dumps({"verdict": verdict, "compare": payload["compare"]}, indent=2))
    return 0 if verdict == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
