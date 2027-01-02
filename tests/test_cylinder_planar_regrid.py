"""Real CPU coarse cylinder regrid and fresh-time restart contract."""

import pytest
import torch

from tensorlbm.cylinder_bfl_control_volume import (
    CylinderBFLControlVolumeConfig,
    run_cylinder_bfl_control_volume,
)
from tensorlbm.cylinder_regrid import build_planar_cylinder_regrid


def test_real_cylinder_regrid_preserves_local_moments_and_fresh_history(tmp_path):
    coarse = tmp_path / "coarse.pt"
    init = tmp_path / "init.pt"
    fine = tmp_path / "fine.pt"
    common = dict(
        nx=48,
        ny=40,
        nz=1,
        radius=4,
        reynolds=30,
        lattice_speed=0.04,
        warmup_steps=2,
        ramp_steps=4,
        sponge_width=3,
        cv_margin=2,
        report_interval=0,
        steps=24,
        device="cpu",
        collision_model="planar_cumulant_d2q9",
        bfl_backend="sparse_stationary",
    )
    run_cylinder_bfl_control_volume(
        CylinderBFLControlVolumeConfig(
            **common,
            checkpoint_path=str(coarse),
        )
    )
    state = build_planar_cylinder_regrid(coarse)
    assert state["source_step"] == 24
    assert not any("history" in key for key in state)
    assert max(state["diagnostics"]["max_local_density_momentum_error"]) <= 2e-7
    torch.save(state, init)
    settings = common | dict(
        nx=96,
        ny=80,
        radius=8,
        ramp_steps=0,
        sponge_width=6,
        cv_margin=4,
        warmup_steps=4,
        steps=12,
        checkpoint_path=str(fine),
    )
    out = run_cylinder_bfl_control_volume(
        CylinderBFLControlVolumeConfig(**settings),
        initial_state_path=init,
    )
    ck = torch.load(fine, weights_only=True)
    assert ck["step"] == 12 and len(ck["drag_force_history"]) == 8
    assert out["configuration"]["resumed_from_step"] == 0
    assert out["configuration"]["initial_state"]["source_step"] == 24
    assert out["result"]["finite"]
    with pytest.raises(ValueError, match="target"):
        run_cylinder_bfl_control_volume(
            CylinderBFLControlVolumeConfig(**(settings | {"reynolds": 31})),
            initial_state_path=init,
        )
    with pytest.raises(ValueError, match="configuration"):
        run_cylinder_bfl_control_volume(
            CylinderBFLControlVolumeConfig(**(settings | {"steps": 14, "resume": True})),
        )
    out = run_cylinder_bfl_control_volume(
        CylinderBFLControlVolumeConfig(**(settings | {"steps": 14, "resume": True})),
        initial_state_path=init,
    )
    assert out["configuration"]["resumed_from_step"] == 12
    assert len(torch.load(fine, weights_only=True)["drag_force_history"]) == 10


def test_lateral_expansion_exact_core_and_fresh_checkpoint(tmp_path):
    from tensorlbm.cylinder_regrid import DOMAIN_SCHEMA, build_planar_cylinder_lateral_expansion

    common = dict(
        nx=64,
        ny=64,
        nz=1,
        radius=4,
        reynolds=100,
        lattice_speed=0.08,
        warmup_steps=2,
        ramp_steps=0,
        sponge_width=4,
        cv_margin=3,
        report_interval=0,
        steps=12,
        device="cpu",
        collision_model="planar_cumulant_d2q9",
        bfl_backend="sparse_stationary",
    )
    source = tmp_path / "source.pt"
    target = tmp_path / "target.pt"
    initial = tmp_path / "initial.pt"
    run_cylinder_bfl_control_volume(
        CylinderBFLControlVolumeConfig(**common, checkpoint_path=str(source))
    )
    state = build_planar_cylinder_lateral_expansion(source, target_ny=96)
    assert (
        state["schema"] == DOMAIN_SCHEMA and state["diagnostics"]["core_population_bitwise_equal"]
    )
    assert not any("history" in k for k in state)
    old = torch.load(source, weights_only=True)
    assert torch.equal(state["populations"][:, :, 20:76, :], old["populations"][:, :, 4:60, :])
    torch.save(state, initial)
    out = run_cylinder_bfl_control_volume(
        CylinderBFLControlVolumeConfig(
            **(common | dict(ny=96, steps=8, checkpoint_path=str(target)))
        ),
        initial_state_path=initial,
    )
    ck = torch.load(target, weights_only=True)
    assert out["configuration"]["initial_state"]["schema"] == DOMAIN_SCHEMA
    assert ck["step"] == 8 and len(ck["drag_force_history"]) == 6
    with pytest.raises(ValueError, match="symmetric"):
        build_planar_cylinder_lateral_expansion(source, target_ny=97)
