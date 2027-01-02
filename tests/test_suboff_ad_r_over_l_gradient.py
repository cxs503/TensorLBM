"""Adjoint gradient verification for SUBOFF r_over_l parameter.

This test verifies that the AD gradient of the drag coefficient with respect to
the radius-to-length ratio (r_over_l) matches the finite difference (FD) gradient
within a tolerance of 1e-4.

Scenario: infra-for:suboff
Serves: pending-card (SUBOFF 主锚 C_T 相对实验偏差：几何参数灵敏度验证是形状优化的前提)
"""

import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from tensorlbm.suboff_ad import (  # noqa: E402
    SuboffAdConfig,
    SuboffAdGeometry,
    suboff_bare_hull_rollout,
    suboff_drag_loss,
)


def _run_gradient_check() -> dict[str, float | int | str]:
    """Compare AD with central FD for the frozen SUBOFF regression."""
    # Configuration
    L = 12.0
    Re = 1000.0
    n_steps = 50
    device = "cpu"
    dtype = torch.float64
    r_over_l_base = 0.0583
    fd_eps = 1e-5

    # Setup config
    cfg = SuboffAdConfig(
        L=L,
        n_steps=n_steps,
        re=Re,
        u_in=0.06,
        rho0=1.0,
        device=device,
        dtype="float64",
        mults={"r_over_l": r_over_l_base},
        solver="gemm",
        form="split",
        weight_mode="sdf",
        checkpoint=True,
        wall_method="free-slip",
        backward_precision="float64",
        init="rest",
    )

    # Setup geometry
    geom = SuboffAdGeometry(
        cfg.grid,
        mults={"r_over_l": r_over_l_base},
        epsilon=0.5,
        device=device,
        dtype=dtype,
        weight_dtype="float64",
    )

    # Run AD
    run = suboff_bare_hull_rollout(geom, cfg)
    loss = suboff_drag_loss(run, cfg)
    loss.backward()

    ad_grad = geom.params.r_over_l.grad.item()

    # Run FD
    def get_drag(r_ol):
        """Helper to get drag coefficient for a given r_over_l."""
        # Create a new geometry with the perturbed r_over_l
        geom_pert = SuboffAdGeometry(
            cfg.grid,
            mults={"r_over_l": r_ol},
            epsilon=0.5,
            device=device,
            dtype=dtype,
            weight_dtype="float64",
        )
        run_pert = suboff_bare_hull_rollout(geom_pert, cfg)
        loss_pert = suboff_drag_loss(run_pert, cfg)
        return loss_pert.item()

    get_drag(r_over_l_base)
    drag_plus = get_drag(r_over_l_base + fd_eps)
    drag_minus = get_drag(r_over_l_base - fd_eps)

    fd_grad = (drag_plus - drag_minus) / (2.0 * fd_eps)

    # Compare
    rel_err = abs(ad_grad - fd_grad) / abs(fd_grad) if fd_grad != 0 else abs(ad_grad - fd_grad)

    print(f"r_over_l base: {r_over_l_base}")
    print(f"AD gradient: {ad_grad}")
    print(f"FD gradient: {fd_grad}")
    print(f"Relative error: {rel_err}")

    # Assert
    assert rel_err <= 1e-4, f"AD vs FD relative error {rel_err} exceeds 1e-4"

    return {
        "r_over_l_base": r_over_l_base,
        "ad_grad": ad_grad,
        "fd_grad": fd_grad,
        "rel_err": rel_err,
        "L": L,
        "Re": Re,
        "n_steps": n_steps,
        "device": device,
        "dtype": "float64",
    }


def test_r_over_l_gradient_ad_vs_fd() -> None:
    _run_gradient_check()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--receipt",
        type=Path,
        default=Path("outputs/suboff_ad/test_r_over_l_gradient_results.json"),
        help="destination for the verified AD/FD gradient JSON",
    )
    args = parser.parse_args()
    results = _run_gradient_check()
    args.receipt.parent.mkdir(parents=True, exist_ok=True)
    args.receipt.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"Gradient check passed. Wrote {args.receipt}")


if __name__ == "__main__":
    main()
