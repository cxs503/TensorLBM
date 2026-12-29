#!/usr/bin/env python3
"""Render the audit figures from the committed evidence file.

The figures are written outside the repository by default because the audit
evidence is kept to text formats; pass ``--out-dir`` to choose the location.
Every plotted number is read from ``audit.json`` or recomputed with the
production solver, so the figures cannot drift from the evidence.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import torch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from tensorlbm.theme_adapp_1229_1732_31_implicit_wall_ad import (  # noqa: E402
    differentiable_solve_u_tau,
)
from tensorlbm.wall_model_les.laws import solve_u_tau  # noqa: E402

EVIDENCE = ROOT / "docs" / "theme_adapp_1229_1809_62" / "audit.json"


def figure_reference(evidence, out_dir):
    rows = evidence["reference_roots"]["rows"]
    figure, axis = plt.subplots(figsize=(7.2, 4.2))
    for law, marker in (("log", "o"), ("spalding", "s"), ("reichardt", "^")):
        selected = [row for row in rows if row["law"] == law]
        x = [row["y_plus_reference"] for row in selected]
        y = [max(row["rel_err"], 1.0e-17) for row in selected]
        axis.scatter(x, y, s=18, marker=marker, label=law)
    affected = evidence["reference_roots"]["per_law"]["reichardt"]
    axis.axvspan(
        affected["affected_y_plus_min"],
        affected["affected_y_plus_max"],
        color="tab:red",
        alpha=0.12,
        label="Reichardt affected window",
    )
    axis.set_xscale("log")
    axis.set_yscale("log")
    axis.set_xlabel("y+ at the independent reference root")
    axis.set_ylabel("relative error of the production root")
    axis.set_title("Production u_tau against an independent wide-bracket reference")
    axis.grid(True, which="both", alpha=0.3)
    axis.legend(loc="lower right", fontsize=8)
    figure.tight_layout()
    path = out_dir / "audit_reference_roots.png"
    figure.savefig(path, dpi=110)
    plt.close(figure)
    return path


def figure_zero_velocity(evidence, out_dir):
    y = evidence["zero_velocity"]["y"]
    nu = evidence["zero_velocity"]["nu"]
    kappa = 0.41
    b = 5.2
    log_law = evidence["zero_velocity"]["laws"]["log"]
    grid = [10.0**exponent for exponent in range(-30, 0)]
    roots = []
    grads = []
    for value in grid:
        u_tensor = torch.tensor([value], dtype=torch.float64, requires_grad=True)
        out = differentiable_solve_u_tau(u_tensor, y, nu, law="log", kappa=kappa, b=b)
        grad = torch.autograd.grad(out.sum(), u_tensor)[0]
        roots.append(float(out))
        grads.append(float(grad))
    figure, axes = plt.subplots(1, 2, figsize=(9.6, 4.0))
    axes[0].plot(grid, roots, marker="o", markersize=3, label="production u_tau")
    axes[0].axhline(
        log_law["analytic_root_limit"], color="tab:red", linestyle="--", label="exp(-kappa B) nu / y"
    )
    axes[0].set_xscale("log")
    axes[0].set_yscale("log")
    axes[0].set_xlabel("tangential velocity u")
    axes[0].set_ylabel("u_tau")
    axes[0].set_title("Log law: non-vanishing root as u -> 0+")
    axes[0].grid(True, which="both", alpha=0.3)
    axes[0].legend(fontsize=8)
    axes[1].plot(grid, grads, marker="o", markersize=3, label="probe du_tau/du")
    axes[1].axhline(kappa, color="tab:red", linestyle="--", label="one-sided limit kappa")
    axes[1].set_xscale("log")
    axes[1].set_xlabel("tangential velocity u")
    axes[1].set_ylabel("du_tau / du")
    axes[1].set_title(
        "Gradient jumps to "
        f"{log_law['gradients']['0']['du_tau_du']:.3g} at exactly u = 0"
    )
    axes[1].grid(True, which="both", alpha=0.3)
    axes[1].legend(fontsize=8)
    figure.tight_layout()
    path = out_dir / "audit_zero_velocity.png"
    figure.savefig(path, dpi=110)
    plt.close(figure)
    return path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", default=tempfile.gettempdir())
    args = parser.parse_args(argv)
    torch.set_num_threads(1)
    evidence = json.loads(EVIDENCE.read_text(encoding="utf-8"))
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for path in (figure_reference(evidence, out_dir), figure_zero_velocity(evidence, out_dir)):
        print(path)


if __name__ == "__main__":
    main()
