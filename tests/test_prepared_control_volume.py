"""Static sparse observer parity, differentiation and real cylinder integration."""

from dataclasses import replace

import pytest
import torch

from tensorlbm.control_volume_force import (
    PreparedControlVolumeObserver,
    box_control_volume,
    observe_control_volume_force,
)
from tensorlbm.cylinder_bfl_control_volume import (
    CylinderBFLControlVolumeConfig,
    run_cylinder_bfl_control_volume,
)


@pytest.mark.parametrize("q", [19, 27])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("periodic", [(), ("z",), ("x", "y", "z")])
def test_prepared_parity_and_gradient(q, dtype, periodic):
    shape = (5, 9, 11)
    cv = box_control_volume(
        shape,
        x0=0 if "x" in periodic else 2,
        x1=8,
        y0=0 if "y" in periodic else 2,
        y1=7,
        z0=0 if "z" in periodic else 1,
        z1=5 if "z" in periodic else 3,
        periodic_axes=periodic,
    )
    solid = torch.zeros(shape, dtype=torch.bool)
    solid[1, 3, 4] = True
    generator = torch.Generator().manual_seed(17)
    old = torch.rand((q, *shape), dtype=dtype, generator=generator)
    new = (old + 0.001 * torch.rand(old.shape, dtype=dtype, generator=generator)).requires_grad_()
    post = (old + 0.01 * torch.rand(old.shape, dtype=dtype, generator=generator)).requires_grad_()
    prepared = PreparedControlVolumeObserver(old, cv, solid=solid, periodic_axes=periodic)
    a = observe_control_volume_force(old, new, post, cv, solid=solid, periodic_axes=periodic)
    b = prepared(old, new, post)
    for name in ("force_on_body", "momentum_import", "fluid_momentum_change"):
        torch.testing.assert_close(getattr(a, name), getattr(b, name), rtol=0, atol=2e-12)
    for x, y in zip(
        torch.autograd.grad(a.force_on_body.sum(), (new, post)),
        torch.autograd.grad(b.force_on_body.sum(), (new, post)),
    ):
        torch.testing.assert_close(x, y, rtol=0, atol=0)


def test_planar_real_cylinder_and_checkpoint_backend(tmp_path):
    common = CylinderBFLControlVolumeConfig(
        nx=64,
        ny=64,
        nz=1,
        radius=4,
        reynolds=100,
        lattice_speed=0.08,
        steps=32,
        warmup_steps=8,
        ramp_steps=4,
        sponge_width=4,
        cv_margin=3,
        report_interval=0,
        checkpoint_path=str(tmp_path / "dense.pt"),
        collision_model="planar_cumulant_d2q9",
        bfl_backend="sparse_stationary",
    )
    run_cylinder_bfl_control_volume(common)
    sparse = replace(
        common, cv_observer_backend="prepared_sparse", checkpoint_path=str(tmp_path / "sparse.pt")
    )
    run_cylinder_bfl_control_volume(sparse)
    a = torch.load(common.checkpoint_path, weights_only=True)
    b = torch.load(sparse.checkpoint_path, weights_only=True)
    assert torch.equal(a["populations"], b["populations"])
    for name in ("drag_force_history", "bfl_drag_history", "lift_force_history"):
        torch.testing.assert_close(a[name], b[name], rtol=0, atol=2e-12)
    with pytest.raises(ValueError, match="configuration"):
        run_cylinder_bfl_control_volume(
            replace(sparse, steps=36, resume=True, cv_observer_backend="dense")
        )
    run_cylinder_bfl_control_volume(replace(sparse, steps=36, resume=True))
