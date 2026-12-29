"""3-level nested body-fitted shell AMR sphere drag workload (AG-04).

Shared by the ``TP-AMR-SPHERE-RE100-CD`` benchmark runner and the unit
tests.  Assembles the four-level hierarchy (root + L1 body-fitted shell
block + L2/L3 surface-hugging shells, factor 2 per level) from library
public entrances only, steps it with per-interface conservation recording
(``tensorlbm.amr_shell_contract``), and supports the segmented
checkpoint/resume twin (``tensorlbm.amr_checkpoint``).

The default parameters reproduce the baseline L3 run of
``docs/amr-validation-2026-08.md`` (Reproduce section) parameter-for-
parameter.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import asdict, dataclass
from typing import Any

import torch

from .amr_checkpoint import (
    build_checkpoint_signature,
    resume_amr_checkpoint,
    save_amr_checkpoint,
)
from .amr_shell_contract import ShellAMRConservationLedger
from .amr_shell_planning import plan_body_shell_box
from .d3q19 import equilibrium3d
from .d3q27 import equilibrium27
from .sphere_amr_common import (
    build_control_volume,
    build_fine_block_geometry,
    build_l2_shell_geometry,
    build_sphere_geometry,
    distinct_level_shapes,
    fine_sphere_advance,
    level_index_of,
    root_advance,
    summarize_force_history,
)
from .sponge_layer import build_sponge_sigma_3d
from .static_block_amr import (
    AMRAdvanceResult,
    NestedStaticBlockAMR3D,
    StaticBlockAMRConfig,
)

_SPONGE_FACES = ("x+", "y-", "y+", "z-", "z+")


@dataclass(frozen=True)
class ShellWorkloadParams:
    """Baseline L3 shell parameters (docs/amr-validation-2026-08.md)."""

    nx: int = 192
    ny: int = 128
    nz: int = 128
    radius: float = 8.0
    reynolds: float = 100.0
    lattice_speed: float = 0.06
    steps: int = 8000
    warmup_steps: int = 5000
    ramp_steps: int = 500
    shell_margin: int = 16
    wake_cells: int = 45
    l2_margin: int = 8
    wall_margin: int = 2
    cv_margin: int = 5
    sponge_width: int = 16
    sponge_strength: float = 0.2
    ghost_interpolation: str = "trilinear"
    collision: str | None = "cumulant"
    lattice: str = "D3Q19"
    ratio: int = 2
    ghost: int = 1
    population_dtype: str = "float32"
    reflux_rounding: str = "nearest"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class ShellWorkload:
    """Assembled 3-interface nested shell hierarchy plus its step loop."""

    def __init__(self, params: ShellWorkloadParams, device: torch.device) -> None:
        p = params
        self.params = p
        self.device = device
        shape = (p.nz, p.ny, p.nx)
        cx, cy, cz = p.nx * 0.5, p.ny / 2.0, p.nz / 2.0

        solid_coarse, solid_coarse_q = build_sphere_geometry(
            p.nx, p.ny, p.nz, cx, cy, cz, p.radius, device, lattice=p.lattice
        )
        self.solid_coarse = solid_coarse
        self.solid_coarse_q = solid_coarse_q

        plan = plan_body_shell_box(solid_coarse, p.shell_margin, p.wake_cells, pad=p.wall_margin)
        box1 = plan.box

        nu_coarse = p.lattice_speed * (2.0 * p.radius) / p.reynolds
        tau_coarse = 0.5 + 3.0 * nu_coarse
        self.tau_coarse = tau_coarse

        rho = torch.ones(shape, device=device, dtype=_population_dtype(p.population_dtype))
        ux = torch.full_like(rho, p.lattice_speed)
        zero = torch.zeros_like(rho)
        if p.lattice == "D3Q27":
            coarse_f = equilibrium27(rho, ux, zero, zero, device=device)
        else:
            coarse_f = equilibrium3d(rho, ux, zero, zero, device=device)

        s1, fc1, radius1, l1 = build_fine_block_geometry(
            box1,
            (cx, cy, cz),
            p.radius,
            p.ratio,
            p.ghost,
            device,
            lattice=p.lattice,
        )
        c1_w = tuple(value + p.ghost for value in fc1)
        s1g = l1.solid_g.shape
        box2, s2, fc2, l2 = build_l2_shell_geometry(
            c1_w,
            s1g,
            radius1,
            p.l2_margin,
            p.ratio,
            p.ghost,
            device,
            lattice=p.lattice,
        )
        radius2 = p.radius * p.ratio * p.ratio
        c2_w = tuple(value + p.ghost for value in fc2)
        s2g = l2.solid_g.shape
        box3, s3, fc3, l3 = build_l2_shell_geometry(
            c2_w,
            s2g,
            radius2,
            p.l2_margin,
            p.ratio,
            p.ghost,
            device,
            lattice=p.lattice,
        )
        radius3 = p.radius * p.ratio * p.ratio * p.ratio
        self.radius3 = radius3

        config1 = StaticBlockAMRConfig(
            box1,
            tau_coarse=tau_coarse,
            reflux=True,
            ghost_interpolation=p.ghost_interpolation,
            reflux_rounding=p.reflux_rounding,
        )
        config2 = StaticBlockAMRConfig(
            box2,
            tau_coarse=config1.tau_fine,
            reflux=True,
            ghost_interpolation=p.ghost_interpolation,
            reflux_rounding=p.reflux_rounding,
        )
        config3 = StaticBlockAMRConfig(
            box3,
            tau_coarse=config2.tau_fine,
            reflux=True,
            ghost_interpolation=p.ghost_interpolation,
            reflux_rounding=p.reflux_rounding,
        )
        self.tau_chain = [tau_coarse, config1.tau_fine, config2.tau_fine, config3.tau_fine]

        self.amr = NestedStaticBlockAMR3D(
            coarse_f,
            (config1, config2, config3),
            fine_solids=(l1.solid, l2.solid, l3.solid),
        )
        self.level_shapes = distinct_level_shapes(self.amr.level_populations, 4)
        self._fine = [None, l1, l2, l3]
        self.boxes = (box1, box2, box3)
        self.fine_shapes = (s1, s2, s3)
        self.fine_centres = (fc1, fc2, fc3)
        self.level_radii = (p.radius, radius1, radius2, radius3)

        self.cv = build_control_volume(l3.solid_g.shape, fc3, radius3, p.cv_margin, device)
        self.sigma = build_sponge_sigma_3d(
            shape,
            width=p.sponge_width,
            max_strength=p.sponge_strength,
            device=device,
            faces=_SPONGE_FACES,
        )
        self.dynamic_area = 0.5 * p.lattice_speed**2 * math.pi * radius3**2

        self.force_samples: list[float] = []
        self.current_step = 0
        self.max_reflux_residual = 0.0
        self.reflux_residual_by_level = [0.0, 0.0, 0.0]

    # ------------------------------------------------------------------
    # checkpoint identity
    # ------------------------------------------------------------------
    def checkpoint_signature(self) -> dict[str, Any]:
        p = self.params
        signature = build_checkpoint_signature(
            shape=(p.nz, p.ny, p.nx),
            radius=p.radius,
            reynolds=p.reynolds,
            lattice_speed=p.lattice_speed,
            steps=p.steps,
            warmup_steps=p.warmup_steps,
            ramp_steps=p.ramp_steps,
            shell_margin=p.shell_margin,
            wake_cells=p.wake_cells,
            l2_margin=p.l2_margin,
            ghost_interpolation=p.ghost_interpolation,
            collision=p.collision,
            lattice=p.lattice,
            les_model=None,
            cs_smag=0.05,
            cw_wale=0.5,
            tau_chain=self.tau_chain,
            ratio=p.ratio,
            ghost=p.ghost,
        )
        # Version the numerical scheme and bind the population precision:
        # old checkpoints must not silently resume with changed arithmetic.
        signature["reflux_arithmetic"] = (
            "fp64_actual_stored_delta_v1"
            if p.reflux_rounding == "nearest"
            else (
                "fp64_actual_stored_delta_balanced_fp32_v1"
                if p.reflux_rounding == "balanced"
                else "fp64_actual_stored_delta_joint_fp32_v1"
            )
        )
        signature["population_dtype"] = p.population_dtype
        return signature

    def resume(self, checkpoint_path: str | Any) -> int:
        """Restore populations + force history from a checkpoint file."""
        start_step, force_samples = resume_amr_checkpoint(
            self.amr,
            configuration=self.checkpoint_signature(),
            path=checkpoint_path,
        )
        self.force_samples = force_samples
        self.current_step = start_step
        return start_step

    # ------------------------------------------------------------------
    # stepping
    # ------------------------------------------------------------------
    def advance(self, f: torch.Tensor, tau: float, level: int, substep: int):
        p = self.params
        level_index = level_index_of(f, self.level_shapes)
        if level != level_index:
            raise ValueError(
                f"runtime level {level} disagrees with shape-derived level {level_index}",
            )
        if level_index == 0:
            out, post_collision, _collided = root_advance(
                f,
                tau,
                self.solid_coarse_q,
                self.sigma,
                p.lattice_speed,
                collision=p.collision,
                lattice=p.lattice,
            )
            return AMRAdvanceResult(out, post_collision)
        fs = self._fine[level_index]
        out, post_collision, cv_force = fine_sphere_advance(
            f,
            tau,
            solid_q=fs.solid_q,
            bfl_mask=fs.bfl_mask,
            bfl_q=fs.bfl_q,
            step=self.current_step,
            ramp_steps=p.ramp_steps,
            sample_cv=(level_index == 3 and substep == 0),
            cv=self.cv,
            solid_g=fs.solid_g,
            collision=p.collision,
            lattice=p.lattice,
        )
        if level_index == 3 and substep == 0:
            assert cv_force is not None
            if not math.isfinite(cv_force):
                raise FloatingPointError(
                    f"non-finite control-volume force at step {self.current_step}",
                )
            self.force_samples.append(cv_force)
        return AMRAdvanceResult(out, post_collision)

    def step_once(self, conservation: ShellAMRConservationLedger | None = None) -> tuple:
        """One root step; optionally record one conservation check per interface."""
        self.current_step += 1
        ledgers = self.amr.step(self.advance)
        for index, ledger in enumerate(ledgers):
            residual = float(ledger.residual.abs().max().item())
            self.reflux_residual_by_level[index] = max(
                self.reflux_residual_by_level[index], residual
            )
            if conservation is not None:
                conservation.record_from_reflux_ledger(index, self.current_step, ledger)
        self.max_reflux_residual = max(self.max_reflux_residual, *self.reflux_residual_by_level)
        return ledgers

    def run(
        self,
        start_step: int,
        end_step: int,
        *,
        conservation: ShellAMRConservationLedger | None = None,
        checkpoint_path: str | None = None,
        checkpoint_interval: int = 0,
        report_interval: int = 0,
    ) -> dict[str, Any]:
        import time

        started = time.time()
        for _ in range(start_step + 1, end_step + 1):
            self.step_once(conservation)
            if (
                checkpoint_path is not None
                and checkpoint_interval > 0
                and self.current_step % checkpoint_interval == 0
            ):
                save_amr_checkpoint(
                    self.amr,
                    step=self.current_step,
                    force_samples=self.force_samples,
                    configuration=self.checkpoint_signature(),
                    path=checkpoint_path,
                )
            if report_interval and self.current_step % report_interval == 0:
                recent = self.force_samples[-report_interval:]
                recent_cd = sum(recent) / len(recent) / self.dynamic_area if recent else math.nan
                elapsed = time.time() - started
                print(
                    f"step={self.current_step}/{end_step} "
                    f"recent_Cd={recent_cd:.6f} "
                    f"steps/s={self.current_step / elapsed:.2f} "
                    f"max_ref_res={self.max_reflux_residual:.2e}",
                    flush=True,
                )
        if not all(bool(torch.isfinite(level).all()) for level in self.amr.level_populations):
            raise FloatingPointError("non-finite populations at end of run")
        return self.summary()

    # ------------------------------------------------------------------
    # observables
    # ------------------------------------------------------------------
    def state_hash(self) -> str:
        """sha256 over the four level populations (bit-exact identity)."""
        digest = hashlib.sha256()
        for level in self.amr.level_populations:
            digest.update(level.detach().contiguous().cpu().numpy().tobytes())
        return digest.hexdigest()

    def summary(self) -> dict[str, Any]:
        s = summarize_force_history(self.force_samples, self.dynamic_area, self.params.reynolds, 0)
        return {
            "cd": s["cd"],
            "reference_cd": s["reference_cd"],
            "reference_error_pct": s["reference_error_pct"],
            "mean_force_lu": s["mean_force_lu"],
            "stationarity": s["stationarity"],
            "n_force_samples": len(self.force_samples),
            "max_reflux_residual": self.max_reflux_residual,
            "reflux_residual_by_level": self.reflux_residual_by_level,
            "state_hash": self.state_hash(),
            "cell_saving_fraction": self.amr.cell_saving_fraction,
        }


@dataclass(frozen=True)
class UniformSphereParams:
    """Uniform R16 reference grid (320x224x224, radius 16, Re=100)."""

    nx: int = 320
    ny: int = 224
    nz: int = 224
    radius: float = 16.0
    reynolds: float = 100.0
    lattice_speed: float = 0.06
    steps: int = 300
    sponge_width: int = 16
    sponge_strength: float = 0.2
    lattice: str = "D3Q19"
    population_dtype: str = "float32"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _population_dtype(name: str) -> torch.dtype:
    if name not in ("float32", "float64"):
        raise ValueError("population_dtype must be float32 or float64")
    return {"float32": torch.float32, "float64": torch.float64}[name]


def run_uniform_sphere(
    params: UniformSphereParams,
    device: torch.device,
    *,
    report_interval: int = 50,
    mid_run_sample_step: int | None = None,
) -> dict[str, Any]:
    """Single-level uniform-grid sphere run (memory reference for the ratio).

    Same physics as the shell workload (D3Q19 cumulant, BFL interpolated
    smooth wall, far-field + sponge); the sphere sits at full resolution.
    Peak process memory is allocation-dominated, so a few hundred steps
    reach the steady-state peak; ``mid_run_sample_step`` lets the caller
    sample the high-water mark mid-run to verify the plateau.
    """
    import resource
    import time

    from .bfl_d3q19 import bouzidi_bounce_back_d3q19
    from .boundaries3d import far_field_bc_3d  # noqa: F401  (allocation parity)
    from .cumulant import collide_cumulant_d3q19
    from .external_open_boundary import non_equilibrium_far_field_bc_3d
    from .interpolated_bc import compute_q_sphere
    from .solver3d import stream3d
    from .sponge_layer import apply_equilibrium_difference_sponge

    p = params
    shape = (p.nz, p.ny, p.nx)
    cx, cy, cz = p.nx * 0.5, p.ny / 2.0, p.nz / 2.0
    solid, solid_q = build_sphere_geometry(
        p.nx, p.ny, p.nz, cx, cy, cz, p.radius, device, lattice=p.lattice
    )
    bfl_mask, bfl_q = compute_q_sphere(p.nx, p.ny, p.nz, cx, cy, cz, p.radius, device)
    nu = p.lattice_speed * (2.0 * p.radius) / p.reynolds
    tau = 0.5 + 3.0 * nu

    rho = torch.ones(shape, device=device, dtype=_population_dtype(p.population_dtype))
    ux = torch.full_like(rho, p.lattice_speed)
    zero = torch.zeros_like(rho)
    f = equilibrium3d(rho, ux, zero, zero, device=device)
    sigma = build_sponge_sigma_3d(
        shape,
        width=p.sponge_width,
        max_strength=p.sponge_strength,
        device=device,
        faces=_SPONGE_FACES,
    )
    sm = solid.unsqueeze(0).expand_as(f)

    def _peak_kib() -> int:
        return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)

    mid_peak_kib: int | None = None
    started = time.time()
    for step in range(1, p.steps + 1):
        collided = collide_cumulant_d3q19(f, tau=tau)
        post = torch.where(sm, f, collided)
        out = stream3d(post)
        out = non_equilibrium_far_field_bc_3d(out, u_in=p.lattice_speed)
        out = apply_equilibrium_difference_sponge(
            out, sigma, velocity_target=(p.lattice_speed, 0.0, 0.0)
        )
        out = non_equilibrium_far_field_bc_3d(out, u_in=p.lattice_speed)
        out, _force = bouzidi_bounce_back_d3q19(out, post, bfl_mask, bfl_q, return_force=True)
        f = out
        if mid_run_sample_step is not None and step == mid_run_sample_step:
            mid_peak_kib = _peak_kib()
        if report_interval and step % report_interval == 0:
            elapsed = time.time() - started
            print(
                f"uniform step={step}/{p.steps} "
                f"steps/s={step / elapsed:.2f} peak_kib={_peak_kib()}",
                flush=True,
            )
    peak_kib = _peak_kib()
    return {
        "steps": p.steps,
        "tau": tau,
        "peak_memory_kib": peak_kib,
        "mid_run_peak_memory_kib": mid_peak_kib,
        "wall_time_s": time.time() - started,
    }


__all__ = [
    "ShellWorkload",
    "ShellWorkloadParams",
    "UniformSphereParams",
    "run_uniform_sphere",
]
