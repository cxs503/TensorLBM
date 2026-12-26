import torch

from tensorlbm.boundaries3d import (
    bounce_back_cells_3d,
    make_channel_wall_mask_3d,
    zou_he_inlet_velocity_3d,
    zou_he_outlet_pressure_3d,
)
from tensorlbm.d3q19 import equilibrium3d
from tensorlbm.obstacles import compute_obstacle_forces_3d
from tensorlbm.solver3d import collide_mrt3d, stream3d
from tensorlbm.suboff_cad import SuboffHullType, build_suboff_mask
from tensorlbm.suboff_validation_runner import (
    SuboffValidationConfig,
    _pressure_drag_x,
    run_suboff_d3q19_mrt_validation,
)


def test_suboff_shared_step():
    cfg = SuboffValidationConfig(nx=32, ny=16, nz=16, hull_length=16, n_steps=3, warmup=0)
    actual = run_suboff_d3q19_mrt_validation(cfg)
    solid, _ = build_suboff_mask(
        hull_type=SuboffHullType.BARE_HULL,
        nx=cfg.nx,
        ny=cfg.ny,
        nz=cfg.nz,
        cx=cfg.nx * 0.35,
        cy=cfg.ny / 2,
        cz=cfg.nz / 2,
        length=cfg.hull_length,
        device="cpu",
    )
    walls = make_channel_wall_mask_3d(cfg.nz, cfg.ny, cfg.nx, solid, device=torch.device("cpu"))
    rho = torch.ones(cfg.nz, cfg.ny, cfg.nx)
    ux = torch.full_like(rho, cfg.u_in)
    ux[solid] = 0
    f = equilibrium3d(rho, ux, torch.zeros_like(rho), torch.zeros_like(rho))
    assert actual.dynamic_pressure > 0
    for step in range(cfg.n_steps):
        f = stream3d(collide_mrt3d(f, tau=cfg.tau))
        fx, fy, fz = [float(v.item()) for v in compute_obstacle_forces_3d(f, solid)]
        dp = _pressure_drag_x(f, solid)
        assert actual.force_time_series[step] == dict(step=step + 1, fx=fx, fy=fy, fz=fz)
        assert actual.ct_time_series[step]["ct"] == fx / actual.dynamic_pressure
        assert actual.ct_time_series[step]["ct_pres"] == dp / actual.dynamic_pressure
        f = bounce_back_cells_3d(f, solid)
        f = zou_he_inlet_velocity_3d(f, cfg.u_in)
        f = zou_he_outlet_pressure_3d(f)
        f = bounce_back_cells_3d(f, walls)
    assert actual.runtime["all_populations_finite"]
    assert actual.physical_validation is False
