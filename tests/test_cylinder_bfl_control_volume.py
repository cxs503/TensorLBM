from __future__ import annotations

import json
import math
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from tensorlbm.cylinder_bfl_control_volume import (
    CYLINDER_RE100_CD_REFERENCE,
    CYLINDER_RE100_PRESSURE_CD_REFERENCE,
    CYLINDER_RE100_ST_REFERENCE,
    CYLINDER_RE100_VISCOUS_CD_REFERENCE,
    CylinderBFLControlVolumeConfig,
    estimate_strouhal_from_lift,
    run_cylinder_bfl_control_volume,
)


def test_cylinder_reference_and_tau() -> None:
    cfg = CylinderBFLControlVolumeConfig(radius=10, reynolds=100, lattice_speed=0.05)
    assert CYLINDER_RE100_CD_REFERENCE == pytest.approx(1.35, abs=1e-7)
    assert CYLINDER_RE100_VISCOUS_CD_REFERENCE == pytest.approx(
        2.5818 / 100.0**0.4369,
    )
    assert CYLINDER_RE100_PRESSURE_CD_REFERENCE == pytest.approx(
        1.4114 - 0.2668 * 100.0**0.1648 * math.exp(-3.375e-3 * 100.0),
    )
    assert CYLINDER_RE100_ST_REFERENCE == 0.164
    assert math.isclose(cfg.tau, 0.53)


def test_reference_domain_requires_unconfined_clearance() -> None:
    compact = CylinderBFLControlVolumeConfig(radius=12, nx=320, ny=200)
    unconfined = CylinderBFLControlVolumeConfig(radius=12, nx=480, ny=480)

    assert compact.domain_reference_adequate is False
    assert unconfined.domain_clearance_diameters == {
        "upstream_center_distance": 6.0,
        "downstream_center_distance": 14.0,
        "lateral_center_distance": 10.0,
    }
    assert unconfined.domain_reference_adequate is True


def test_short_periodic_cylinder_composition_is_finite() -> None:
    cfg = CylinderBFLControlVolumeConfig(
        nx=56,
        ny=40,
        nz=3,
        radius=4,
        center_x_fraction=0.35,
        reynolds=20,
        lattice_speed=0.04,
        steps=4,
        warmup_steps=2,
        ramp_steps=2,
        sponge_width=3,
        cv_margin=2,
        device="cpu",
    )
    artifact = run_cylinder_bfl_control_volume(cfg)
    result = artifact["result"]
    assert result["finite"] is True
    assert math.isfinite(result["cd_control_volume"])
    assert math.isfinite(result["cd_bfl_link"])
    assert result["drag_stationarity"]["sufficiently_sampled"] is False
    assert artifact["schema"] == "tensorlbm-cylinder-bfl-control-volume-v4"
    assert artifact["configuration"]["link_force_frame"] == ("laboratory_after_wall_activation")
    assert artifact["configuration"]["bfl_link_fraction_convention"] == (
        "ray_parameter_q_equals_t_v2"
    )
    assert artifact["acceptance"]["domain_reference_target_met"] is False
    assert isinstance(result["cd_bfl_link"], float)
    assert isinstance(result["observer_difference_pct"], float)
    assert isinstance(artifact["acceptance"]["force_observer_target_met"], bool)
    json.dumps(artifact)


def test_short_natural_kbc_cylinder_composition_is_finite() -> None:
    cfg = CylinderBFLControlVolumeConfig(
        nx=56,
        ny=40,
        nz=3,
        radius=4,
        center_x_fraction=0.35,
        reynolds=20,
        lattice_speed=0.04,
        steps=4,
        warmup_steps=2,
        ramp_steps=2,
        sponge_width=3,
        cv_margin=2,
        device="cpu",
        collision_model="natural_kbc_d3q19",
        collision_chunk_cells=56 * 40,
    )

    artifact = run_cylinder_bfl_control_volume(cfg)

    assert artifact["result"]["finite"] is True
    assert artifact["configuration"]["collision_model"] == "natural_kbc_d3q19"
    assert artifact["result"]["collision_execution"]["collision_calls"] == 12


def test_short_planar_cumulant_cylinder_is_finite_and_extruded() -> None:
    cfg = CylinderBFLControlVolumeConfig(
        nx=56,
        ny=40,
        nz=3,
        radius=4,
        center_x_fraction=0.35,
        reynolds=20,
        lattice_speed=0.04,
        steps=4,
        warmup_steps=2,
        ramp_steps=2,
        sponge_width=3,
        cv_margin=2,
        device="cpu",
        collision_model="planar_cumulant_d2q9",
    )
    artifact = run_cylinder_bfl_control_volume(cfg)
    assert artifact["result"]["finite"] is True
    assert artifact["acceptance"]["planar_extrusion_target_met"] is True
    assert artifact["result"]["collision_execution"]["collision_calls"] == 4


def test_compiled_cylinder_collision_requires_natural_kbc() -> None:
    with pytest.raises(ValueError, match="natural_kbc"):
        CylinderBFLControlVolumeConfig(compile_natural_kbc=True).validate()


def test_negative_cylinder_collision_chunk_is_rejected() -> None:
    with pytest.raises(ValueError, match="collision_chunk_cells"):
        CylinderBFLControlVolumeConfig(collision_chunk_cells=-1).validate()


def test_unknown_cylinder_collision_model_is_rejected() -> None:
    with pytest.raises(ValueError, match="collision_model"):
        CylinderBFLControlVolumeConfig(collision_model="magic").validate()


def test_strouhal_estimator_recovers_synthetic_lift_frequency() -> None:
    speed, diameter, target = 0.08, 20.0, 0.16
    frequency = target * speed / diameter
    lift = [math.sin(2.0 * math.pi * frequency * step) for step in range(20000)]
    estimated, cycles = estimate_strouhal_from_lift(
        lift,
        lattice_speed=speed,
        diameter=diameter,
    )
    assert estimated == pytest.approx(target, rel=0.02)
    assert cycles == pytest.approx(12.8, rel=0.02)


def test_cylinder_cli_help() -> None:
    source_root = Path(__file__).parents[1] / "src"
    completed = subprocess.run(
        [sys.executable, "examples/cylinder_bfl_cv_validate.py", "--help"],
        check=True,
        capture_output=True,
        text=True,
        env=os.environ | {"PYTHONPATH": str(source_root)},
    )
    assert "--far-field-mode" in completed.stdout
    assert "--collision-chunk-cells" in completed.stdout
    assert "--compile-natural-kbc" in completed.stdout


def test_cylinder_checkpoint_can_resume(tmp_path) -> None:
    checkpoint = tmp_path / "cylinder.ckpt"
    common = {
        "nx": 48,
        "ny": 36,
        "nz": 3,
        "radius": 4,
        "center_x_fraction": 0.35,
        "reynolds": 20,
        "lattice_speed": 0.04,
        "warmup_steps": 2,
        "ramp_steps": 2,
        "sponge_width": 3,
        "cv_margin": 2,
        "report_interval": 0,
        "checkpoint_interval": 2,
        "checkpoint_path": str(checkpoint),
        "device": "cpu",
    }
    run_cylinder_bfl_control_volume(
        CylinderBFLControlVolumeConfig(
            **common,
            steps=4,
        )
    )
    resumed = run_cylinder_bfl_control_volume(
        CylinderBFLControlVolumeConfig(
            **common,
            steps=6,
            resume=True,
        )
    )
    assert checkpoint.exists()
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    assert state["schema"] == "tensorlbm-cylinder-checkpoint-v4"
    assert resumed["configuration"]["resumed_from_step"] == 4
    assert resumed["result"]["finite"] is True
    assert resumed["configuration"]["statistics_window_steps_requested"] == 0
    with pytest.raises(ValueError, match="configuration"):
        run_cylinder_bfl_control_volume(
            CylinderBFLControlVolumeConfig(
                **(common | {"sponge_width": 4}),
                steps=6,
                resume=True,
            )
        )


def test_cylinder_restart_rejects_incompatible_or_corrupt_state(tmp_path) -> None:
    """A resumed run cannot silently mix old BFL semantics or lose force samples."""
    checkpoint = tmp_path / "restart.pt"
    common = dict(
        nx=48, ny=36, nz=1, radius=4, reynolds=20, lattice_speed=0.04,
        warmup_steps=2, ramp_steps=2, sponge_width=3, cv_margin=2,
        report_interval=0, checkpoint_interval=2, checkpoint_path=str(checkpoint),
        device="cpu", collision_model="planar_cumulant_d2q9",
    )
    run_cylinder_bfl_control_volume(CylinderBFLControlVolumeConfig(**common, steps=4))
    pristine = torch.load(checkpoint, weights_only=True)
    assert pristine["configuration"]["bfl_moving_wall_correction"] == "far_branch_scaled_v1"

    import copy

    for reason in ("old_wall", "schema", "step", "shape", "dtype", "nan", "history", "history_nan"):
        state = copy.deepcopy(pristine)
        if reason == "old_wall":
            del state["configuration"]["bfl_moving_wall_correction"]
        elif reason == "schema":
            state["schema"] = "unknown"
        elif reason == "step":
            state["step"] = 0
        elif reason == "shape":
            state["populations"] = state["populations"][..., :-1]
        elif reason == "dtype":
            state["populations"] = state["populations"].double()
        elif reason == "nan":
            state["populations"][0, 0, 0, 0] = torch.nan
        elif reason == "history":
            state["drag_force_history"] = state["drag_force_history"][:-1]
        else:
            state["lift_force_history"][0] = torch.nan
        torch.save(state, checkpoint)
        with pytest.raises(ValueError, match="checkpoint"):
            run_cylinder_bfl_control_volume(
                CylinderBFLControlVolumeConfig(**common, steps=6, resume=True)
            )

    torch.save(pristine, checkpoint)
    resumed = run_cylinder_bfl_control_volume(
        CylinderBFLControlVolumeConfig(**common, steps=6, resume=True)
    )
    from_restart = torch.load(checkpoint, weights_only=True)
    uninterrupted_path = tmp_path / "uninterrupted.pt"
    uninterrupted = run_cylinder_bfl_control_volume(
        CylinderBFLControlVolumeConfig(
            **(common | {"checkpoint_path": str(uninterrupted_path)}), steps=6
        )
    )
    direct = torch.load(uninterrupted_path, weights_only=True)
    for field in ("populations", "drag_force_history", "bfl_drag_history", "lift_force_history"):
        assert torch.equal(from_restart[field], direct[field]), field
    assert resumed["result"]["cd_control_volume"] == uninterrupted["result"]["cd_control_volume"]


@pytest.mark.parametrize("nz", [1, 3])
def test_sparse_stationary_cylinder_matches_dense_trajectory(tmp_path, nz):
    common = dict(
        nx=48, ny=40, nz=nz, radius=4, reynolds=30, lattice_speed=0.04,
        warmup_steps=2, ramp_steps=4, sponge_width=3, cv_margin=2,
        report_interval=0, steps=24, device="cpu",
        collision_model="planar_cumulant_d2q9",
    )
    states = []
    for backend in ("dense", "sparse_stationary"):
        path = tmp_path / f"{backend}.pt"
        run_cylinder_bfl_control_volume(CylinderBFLControlVolumeConfig(
            **common, bfl_backend=backend, checkpoint_path=str(path)
        ))
        states.append(torch.load(path, weights_only=True))
    for field in ("populations", "drag_force_history", "bfl_drag_history", "lift_force_history"):
        assert torch.equal(states[0][field], states[1][field]), field


def test_wake_stationarity_rejects_growing_envelope():
    from tensorlbm.cylinder_bfl_control_volume import assess_cylinder_wake_stationarity

    # Known mathematical signals test the diagnostic; actual CFD tests below
    # and in the benchmark archive provide independent physical evidence.
    speed, diameter, st = .08, 10., .164
    period = diameter / (speed * st)
    steps = int(12 * period)
    steady = [0.2 * math.sin(2 * math.pi * i / period) for i in range(steps)]
    growing = [value * (0.05 + i / steps) for i, value in enumerate(steady)]
    kwargs = dict(lattice_speed=speed, diameter=diameter)
    assert assess_cylinder_wake_stationarity(steady, **kwargs)["admitted"]
    result = assess_cylinder_wake_stationarity(growing, **kwargs)
    assert result["sufficiently_sampled"]
    assert result["amplitude_drift_pct"] > 10
    assert not result["admitted"]
    for signal in ([0.0] * steps, [float("nan")] * steps, steady[:20]):
        assert not assess_cylinder_wake_stationarity(signal, **kwargs)["admitted"]


def test_wake_stationarity_rejects_frequency_change():
    from tensorlbm.cylinder_bfl_control_volume import assess_cylinder_wake_stationarity

    speed, diameter = .08, 10.
    n = 5000
    first = [0.2 * math.sin(2 * math.pi * .14 * speed * i / diameter) for i in range(n)]
    second = [0.2 * math.sin(2 * math.pi * .18 * speed * i / diameter) for i in range(n)]
    result = assess_cylinder_wake_stationarity(
        first + second, lattice_speed=speed, diameter=diameter,
    )
    assert result["sufficiently_sampled"]
    assert result["frequency_drift_pct"] > 5
    assert not result["admitted"]


def test_bfl_mean_matches_fp64_checkpoint_history(tmp_path):
    ck = tmp_path / "force.pt"
    cfg = CylinderBFLControlVolumeConfig(
        nx=48, ny=40, nz=1, radius=4, reynolds=30, lattice_speed=.04,
        warmup_steps=2, ramp_steps=4, sponge_width=3, cv_margin=2,
        report_interval=0, steps=24, device="cpu",
        collision_model="planar_cumulant_d2q9", checkpoint_path=str(ck),
        bfl_backend="sparse_stationary",
    )
    result = run_cylinder_bfl_control_volume(cfg)
    state = torch.load(ck, weights_only=True)
    history = state["bfl_drag_history"].tolist()
    den = .5 * cfg.lattice_speed**2 * 2 * cfg.radius * cfg.nz
    expected = math.fsum(history) / len(history) / den
    assert result["result"]["cd_bfl_link"] == expected


def test_prepared_sponge_checkpoint_and_trajectory(tmp_path):
    common = dict(nx=48, ny=40, nz=1, radius=4, reynolds=30, lattice_speed=.04,
        warmup_steps=2, ramp_steps=4, sponge_width=3, cv_margin=2,
        report_interval=0, steps=24, device="cpu", collision_model="planar_cumulant_d2q9",
        bfl_backend="sparse_stationary")
    paths={k:tmp_path/(k+".pt") for k in ("dense","prepared_sparse")}
    states={}
    for key,path in paths.items():
        run_cylinder_bfl_control_volume(CylinderBFLControlVolumeConfig(
            **common,sponge_backend=key,checkpoint_path=str(path)))
        states[key]=torch.load(path,weights_only=True)
    for field in ("populations","drag_force_history","bfl_drag_history","lift_force_history"):
        assert torch.equal(states["dense"][field],states["prepared_sparse"][field]),field
    assert "sponge_backend" not in states["dense"]["configuration"]
    assert states["prepared_sparse"]["configuration"]["sponge_backend"]=="prepared_sparse"
    common["steps"]=25
    with pytest.raises(ValueError,match="configuration"):
        run_cylinder_bfl_control_volume(CylinderBFLControlVolumeConfig(
            **common,sponge_backend="prepared_sparse",checkpoint_path=str(paths["dense"]),resume=True))
