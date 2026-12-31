"""Canonical unconfined cylinder drag using BFL and control-volume force."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from pathlib import Path

import torch

from .bfl_common import bfl_boundary_link_indices, bfl_bounce_back_sparse, bfl_force_ledger_sparse
from .bfl_d3q19 import bouzidi_bounce_back_d3q19, compute_q_cylinder_d3q19
from .boundaries3d import far_field_bc_3d
from .checkpoint_io import atomic_torch_save
from .chunked_collision import (
    NaturalKBCCollisionExecutor,
    collide_in_z_chunks,
)
from .cylinder_contract import BFL_MOVING_WALL_CORRECTION
from .control_volume_force import (
    PreparedControlVolumeObserver, box_control_volume, observe_control_volume_force,
)
from .cuda_memory_budget import require_cuda_memory_budget
from .cumulant import collide_cumulant_d3q19
from .d3q19 import equilibrium3d, macroscopic3d
from .external_open_boundary import non_equilibrium_far_field_bc_3d
from .force_convergence import assess_force_stationarity
from .planar_d3q19 import (
    collide_planar_cumulant_d3q19,
    maximum_planar_plane_spread,
)
from .solver3d import stream3d
from .sponge_layer import (apply_equilibrium_difference_sponge, build_sponge_sigma_3d, PreparedEquilibriumDifferenceSponge)

# Henderson (1995), DOI 10.1063/1.868459, Table I unsteady-wake fits
# evaluated at Re=100.  The two terms are independently reproducible from
# Eq. (3)/(4): C_Df=2.5818/Re^0.4369 and
# C_Dp=1.4114-0.2668*Re^0.1648*exp(-3.375e-3*Re).
CYLINDER_RE100_VISCOUS_CD_REFERENCE = 0.3452411832993384
CYLINDER_RE100_PRESSURE_CD_REFERENCE = 1.0047587444752417
CYLINDER_RE100_CD_REFERENCE = (
    CYLINDER_RE100_VISCOUS_CD_REFERENCE + CYLINDER_RE100_PRESSURE_CD_REFERENCE
)
CYLINDER_RE100_ST_REFERENCE = 0.164


@dataclass(frozen=True)
class CylinderBFLControlVolumeConfig:
    nx: int = 320
    ny: int = 200
    nz: int = 3
    radius: float = 12.0
    center_x_fraction: float = 0.30
    reynolds: float = 100.0
    lattice_speed: float = 0.06
    steps: int = 8000
    warmup_steps: int = 4000
    ramp_steps: int = 500
    sponge_width: int = 24
    sponge_strength: float = 0.2
    sponge_inlet: bool = False
    cv_margin: int = 8
    far_field_mode: str = "non_equilibrium_extrapolation"
    report_interval: int = 1000
    checkpoint_interval: int = 0
    checkpoint_path: str | None = None
    resume: bool = False
    statistics_window_steps: int = 0
    minimum_shedding_cycles: float = 8.0
    collision_model: str = "cumulant_d3q19_cs0"
    collision_chunk_cells: int = 0
    compile_natural_kbc: bool = False
    device: str = "cpu"
    bfl_backend: str = "dense"
    cv_observer_backend: str = "dense"
    sponge_backend: str = "dense"

    @property
    def nu(self) -> float:
        return self.lattice_speed * 2.0 * self.radius / self.reynolds

    @property
    def tau(self) -> float:
        return 0.5 + 3.0 * self.nu

    @property
    def domain_clearance_diameters(self) -> dict[str, float]:
        """Far-field centre distances in cylinder diameters."""
        diameter = 2.0 * self.radius
        cx = self.nx * self.center_x_fraction
        return {
            "upstream_center_distance": cx / diameter,
            "downstream_center_distance": (self.nx - cx) / diameter,
            "lateral_center_distance": (self.ny / 2.0) / diameter,
        }

    @property
    def domain_reference_adequate(self) -> bool:
        clearance = self.domain_clearance_diameters
        return (
            clearance["upstream_center_distance"] >= 5.0
            and clearance["downstream_center_distance"] >= 10.0
            and clearance["lateral_center_distance"] >= 10.0
        )

    def validate(self) -> None:
        if min(self.nx, self.ny) < 16 or self.nz < 1:
            raise ValueError("cylinder domain is too small")
        if self.radius < 3.0 or not 0 <= self.warmup_steps < self.steps:
            raise ValueError("invalid radius or time window")
        if not 0.0 < self.center_x_fraction < 1.0:
            raise ValueError("center_x_fraction must lie in (0,1)")
        cx = self.nx * self.center_x_fraction
        if min(cx, self.nx - cx, self.ny / 2) <= self.radius + self.cv_margin + 2:
            raise ValueError("cylinder/control volume does not fit")
        if self.far_field_mode not in {
            "non_equilibrium_extrapolation",
            "legacy_hard_equilibrium",
        }:
            raise ValueError("unknown far_field_mode")
        if self.collision_model not in {
            "cumulant_d3q19_cs0",
            "natural_kbc_d3q19",
            "planar_cumulant_d2q9",
        }:
            raise ValueError("unknown collision_model")
        if self.bfl_backend not in {"dense", "sparse_stationary"}:
            raise ValueError("unknown bfl_backend")
        if self.cv_observer_backend not in {"dense", "prepared_sparse"}:
            raise ValueError("unknown cv_observer_backend")
        if self.sponge_backend not in {"dense", "prepared_sparse"}:
            raise ValueError("unknown sponge_backend")
        if self.collision_chunk_cells < 0:
            raise ValueError("collision_chunk_cells must be non-negative")
        if self.compile_natural_kbc and self.collision_model != "natural_kbc_d3q19":
            raise ValueError("compiled natural KBC requires natural_kbc_d3q19")
        if self.report_interval < 0 or self.checkpoint_interval < 0:
            raise ValueError("report/checkpoint intervals must be non-negative")
        if not 0 <= self.statistics_window_steps <= self.steps - self.warmup_steps:
            raise ValueError(
                "statistics_window_steps must be zero or fit after warmup",
            )
        if self.minimum_shedding_cycles < 0.0:
            raise ValueError("minimum_shedding_cycles must be non-negative")
        if self.ramp_steps < 0 or self.sponge_width < 0:
            raise ValueError("ramp_steps and sponge_width must be non-negative")
        if not 0.0 <= self.sponge_strength <= 1.0:
            raise ValueError("sponge_strength must lie in [0,1]")
        if self.resume and not self.checkpoint_path:
            raise ValueError("resume requires checkpoint_path")


def _ramp(step: int, steps: int) -> float:
    if steps <= 0 or step >= steps:
        return 1.0
    return 0.5 * (1.0 - math.cos(math.pi * step / steps))


def estimate_strouhal_from_lift(
    lift_coefficients: list[float],
    *,
    lattice_speed: float,
    diameter: float,
) -> tuple[float, float]:
    """Estimate shedding Strouhal number and observed cycle count by FFT."""
    count = len(lift_coefficients)
    if count < 16 or lattice_speed <= 0.0 or diameter <= 0.0:
        return math.nan, 0.0
    signal = torch.tensor(lift_coefficients, dtype=torch.float64)
    index = torch.arange(count, dtype=torch.float64)
    centered_index = index - index.mean()
    slope = (
        centered_index * (signal - signal.mean())
    ).sum() / centered_index.square().sum().clamp_min(1e-30)
    detrended = signal - signal.mean() - slope * centered_index
    window = torch.hann_window(count, periodic=True, dtype=torch.float64)
    spectrum = torch.fft.rfft(detrended * window).abs().square()
    spectrum[0] = 0.0
    peak = int(spectrum.argmax().item())
    peak_bin = float(peak)
    if 0 < peak < spectrum.numel() - 1:
        left, center, right = (
            float(spectrum[peak - 1]),
            float(spectrum[peak]),
            float(spectrum[peak + 1]),
        )
        denominator = left - 2.0 * center + right
        if abs(denominator) > 1e-30:
            peak_bin += 0.5 * (left - right) / denominator
    frequency = peak_bin / count
    strouhal = frequency * diameter / lattice_speed
    return strouhal, frequency * count


def assess_cylinder_wake_stationarity(
    lift_coefficients: list[float],
    *,
    lattice_speed: float,
    diameter: float,
    minimum_shedding_cycles: float = 8.0,
) -> dict[str, object]:
    """Require stable lift envelope and frequency in independent half windows.

    This supplemental engineering gate rejects developing wakes even when
    time-averaged drag and a full-window FFT happen to match references.
    The 10% amplitude / 5% frequency tolerances are explicit, conservative
    screening criteria; they do not replace the existing drag/St gates.
    """
    values = torch.tensor(lift_coefficients, dtype=torch.float64)
    finite = bool(values.numel()) and bool(torch.isfinite(values).all())
    minimum_half_cycles = max(2.0, minimum_shedding_cycles / 2.0 - 0.5)
    report = {
        "sample_count": len(lift_coefficients),
        "half_windows": [],
        "amplitude_drift_target_pct": 10.0,
        "frequency_drift_target_pct": 5.0,
        "minimum_half_cycles": minimum_half_cycles,
        "amplitude_drift_pct": None,
        "frequency_drift_pct": None,
        "finite": finite,
        "sufficiently_sampled": False,
        "admitted": False,
    }
    if not finite or len(lift_coefficients) < 32:
        return report
    windows = []
    for half in (values[:len(values)//2], values[len(values)//2:]):
        centered = half - half.mean()
        rms = float(centered.square().mean().sqrt())
        st, cycles = estimate_strouhal_from_lift(
            half.tolist(), lattice_speed=lattice_speed, diameter=diameter,
        )
        windows.append({
            "samples": len(half), "lift_rms": rms,
            "strouhal": st if math.isfinite(st) else None,
            "cycles": cycles,
        })
    report["half_windows"] = windows
    if any(w["strouhal"] is None or w["lift_rms"] <= 1e-12 for w in windows):
        return report
    a, b = windows
    amp_drift = 200.0 * abs(a["lift_rms"] - b["lift_rms"]) / (a["lift_rms"] + b["lift_rms"])
    st_sum = a["strouhal"] + b["strouhal"]
    if st_sum <= 0.0:
        return report
    freq_drift = 200.0 * abs(a["strouhal"] - b["strouhal"]) / st_sum
    sampled = min(a["cycles"], b["cycles"]) >= minimum_half_cycles
    report.update(
        amplitude_drift_pct=amp_drift,
        frequency_drift_pct=freq_drift,
        sufficiently_sampled=sampled,
        admitted=sampled and amp_drift <= 10.0 and freq_drift <= 5.0,
    )
    return report


def run_cylinder_bfl_control_volume(
    config: CylinderBFLControlVolumeConfig,
    *, initial_state_path: str | Path | None = None,
) -> dict[str, object]:
    invocation_started = time.perf_counter()
    config.validate()
    device = torch.device(config.device)
    if device.type == "cuda":
        torch.cuda.set_device(device)
        torch.cuda.reset_peak_memory_stats(device)
    shape = (config.nz, config.ny, config.nx)
    estimated_peak_gib = math.prod(shape) * 1000.0 / 2**30
    memory_budget = require_cuda_memory_budget(
        device,
        estimated_peak_gib=estimated_peak_gib,
        reserve_gib=1.0,
        label="cylinder benchmark",
    )
    cx, cy = config.nx * config.center_x_fraction, config.ny / 2.0
    yy, xx = torch.meshgrid(
        torch.arange(config.ny, device=device, dtype=torch.float32),
        torch.arange(config.nx, device=device, dtype=torch.float32),
        indexing="ij",
    )
    cross_section = (xx - cx).square() + (yy - cy).square() <= config.radius**2
    solid = cross_section.unsqueeze(0).expand(shape)
    bfl_mask, bfl_q = compute_q_cylinder_d3q19(
        config.nx,
        config.ny,
        config.nz,
        cx,
        cy,
        config.radius,
        device,
    )
    # The cylinder is interior in x/y and periodic in z; only z may wrap.
    sparse_links = (
        bfl_boundary_link_indices(bfl_mask, bfl_q, lattice="D3Q19", allow_wrap=True)
        if config.bfl_backend == "sparse_stationary" else None
    )
    rho = torch.ones(shape, device=device)
    ux = torch.full_like(rho, config.lattice_speed)
    zero = torch.zeros_like(rho)
    f = equilibrium3d(rho, ux, zero, zero, device=device)
    solid_q = solid.unsqueeze(0).expand_as(f)
    cv = box_control_volume(
        shape,
        x0=int(math.floor(cx - config.radius)) - config.cv_margin,
        x1=int(math.ceil(cx + config.radius)) + config.cv_margin + 1,
        y0=int(math.floor(cy - config.radius)) - config.cv_margin,
        y1=int(math.ceil(cy + config.radius)) + config.cv_margin + 1,
        z0=0,
        z1=config.nz,
        periodic_axes=("z",),
        device=device,
    )
    sponge_faces = ("x+", "y-", "y+")
    if config.sponge_inlet:
        sponge_faces = ("x-",) + sponge_faces
    sigma = build_sponge_sigma_3d(
        shape,
        width=config.sponge_width,
        max_strength=config.sponge_strength,
        device=device,
        faces=sponge_faces,
    )
    forces: list[float] = []
    bfl_forces: list[float] = []
    lift_forces: list[float] = []
    start_step = 0
    checkpoint = Path(config.checkpoint_path) if config.checkpoint_path else None
    checkpoint_signature = {
        "schema_version": 4,
        "bfl_link_fraction_convention": "ray_parameter_q_equals_t_v2",
        "bfl_population_reconstruction": ("post_collision_outgoing_and_upstream_v2"),
        "bfl_moving_wall_correction": BFL_MOVING_WALL_CORRECTION,
        "bfl_backend": config.bfl_backend,
        "shape_zyx": list(shape),
        "radius": config.radius,
        "center_x_fraction": config.center_x_fraction,
        "reynolds": config.reynolds,
        "lattice_speed": config.lattice_speed,
        "collision_model": config.collision_model,
        "collision_chunk_cells": config.collision_chunk_cells,
        "compile_natural_kbc": config.compile_natural_kbc,
        "warmup_steps": config.warmup_steps,
        "ramp_steps": config.ramp_steps,
        "sponge_width": config.sponge_width,
        "sponge_strength": config.sponge_strength,
        "sponge_inlet": config.sponge_inlet,
        "cv_margin": config.cv_margin,
        "far_field_mode": config.far_field_mode,
        "periodic_axes": ["z"],
        "link_force_frame": "laboratory_after_wall_activation",
    }
    # Preserve existing checkpoint signatures for the unchanged dense observer.
    if config.cv_observer_backend != "dense":
        checkpoint_signature["cv_observer_backend"] = config.cv_observer_backend
    if config.sponge_backend != "dense":
        checkpoint_signature["sponge_backend"] = config.sponge_backend
    if initial_state_path is not None:
        from .cylinder_regrid import load_planar_cylinder_regrid
        f, checkpoint_signature["initial_state"] = load_planar_cylinder_regrid(
            initial_state_path, config
        )
    if config.resume:
        assert checkpoint is not None
        state = torch.load(checkpoint, map_location=device, weights_only=True)
        source_configuration = state.get("configuration")
        if isinstance(source_configuration, dict):
            source_configuration = dict(source_configuration)
            source_configuration.setdefault("collision_chunk_cells", 0)
            source_configuration.setdefault("compile_natural_kbc", False)
        if source_configuration != checkpoint_signature:
            raise ValueError("checkpoint configuration does not match cylinder run")
        if state.get("schema") != "tensorlbm-cylinder-checkpoint-v4":
            raise ValueError("checkpoint schema does not match cylinder run")
        start_step = state.get("step")
        if type(start_step) is not int or not 0 < start_step < config.steps:
            raise ValueError("checkpoint step must be positive and below requested steps")
        saved = state.get("populations")
        if (
            not isinstance(saved, torch.Tensor)
            or saved.shape != f.shape
            or saved.dtype != f.dtype
            or not bool(torch.isfinite(saved).all())
        ):
            raise ValueError("checkpoint populations must match shape/dtype and be finite")
        expected_samples = max(0, start_step - config.warmup_steps)
        histories = []
        for name in ("drag_force_history", "bfl_drag_history", "lift_force_history"):
            history = state.get(name)
            if (
                not isinstance(history, torch.Tensor)
                or history.shape != (expected_samples,)
                or history.dtype != torch.float64
                or not bool(torch.isfinite(history).all())
            ):
                raise ValueError(f"checkpoint {name} must contain {expected_samples} finite FP64 samples")
            histories.append(history.tolist())
        f = saved.to(device=device)
        forces, bfl_forces, lift_forces = histories

    def save_checkpoint(step: int) -> None:
        if checkpoint is None:
            return
        checkpoint.parent.mkdir(parents=True, exist_ok=True)
        atomic_torch_save(
            {
                "schema": "tensorlbm-cylinder-checkpoint-v4",
                "configuration": checkpoint_signature,
                "step": step,
                "populations": f.detach().cpu(),
                "drag_force_history": torch.tensor(forces, dtype=torch.float64),
                "bfl_drag_history": torch.tensor(bfl_forces, dtype=torch.float64),
                "lift_force_history": torch.tensor(lift_forces, dtype=torch.float64),
            },
            checkpoint,
        )

    def apply_outer(state: torch.Tensor) -> torch.Tensor:
        if config.far_field_mode == "non_equilibrium_extrapolation":
            return non_equilibrium_far_field_bc_3d(
                state,
                u_in=config.lattice_speed,
                faces=("x-", "x+", "y-", "y+"),
            )
        return far_field_bc_3d(
            state,
            u_in=config.lattice_speed,
            bc_config={
                "far_field_faces": ["y-", "y+"],
                "periodic_faces": ["z-", "z+"],
            },
        )

    prepared_cv = (
        PreparedControlVolumeObserver(f, cv, solid=solid, periodic_axes=("z",))
        if config.cv_observer_backend == "prepared_sparse" else None
    )
    prepared_sponge = (PreparedEquilibriumDifferenceSponge(
        sigma, velocity_target=(config.lattice_speed, 0., 0.))
        if config.sponge_backend == "prepared_sparse" else None)
    natural_kbc_executor = NaturalKBCCollisionExecutor(
        compile_enabled=config.compile_natural_kbc,
    )
    for step in range(start_step + 1, config.steps + 1):
        old = f
        if config.collision_model == "natural_kbc_d3q19":
            if config.collision_chunk_cells:
                collided = collide_in_z_chunks(
                    f,
                    lambda slab: natural_kbc_executor(slab, config.tau),
                    chunk_cells=config.collision_chunk_cells,
                )
            else:
                collided = natural_kbc_executor(f, config.tau)
        else:
            collided = (
                collide_planar_cumulant_d3q19(f, config.tau)
                if config.collision_model == "planar_cumulant_d2q9"
                else collide_cumulant_d3q19(f, config.tau, C_s=0.0)
            )
        post = torch.where(solid_q, old, collided)
        f = apply_outer(stream3d(post))
        activation = _ramp(step, config.ramp_steps)
        if sparse_links is not None and activation == 1.0:
            # The moving-wall correction is exactly zero after activation.
            # Reuse the existing sparse kernels, including the independent
            # original momentum-exchange ledger and summation order.
            f, post = f.contiguous(), post.contiguous()
            bfl_force, _ = bfl_force_ledger_sparse(f, post, sparse_links)
            f = bfl_bounce_back_sparse(f, post, sparse_links)
        else:
            rho_post, ux_post, uy_post, uz_post = macroscopic3d(post)
            f, bfl_force = bouzidi_bounce_back_d3q19(
                f,
                post,
                bfl_mask,
                bfl_q,
                wall_velocity=(
                    (1.0 - activation) * ux_post,
                    (1.0 - activation) * uy_post,
                    (1.0 - activation) * uz_post,
                ),
                wall_density=rho_post,
                return_force=True,
            )
        f = prepared_sponge(f) if prepared_sponge is not None else apply_equilibrium_difference_sponge(
            f,
            sigma,
            velocity_target=(config.lattice_speed, 0.0, 0.0),
        )
        f = apply_outer(f)
        cv_vector = (
            prepared_cv(old, f, post)
            if prepared_cv is not None else observe_control_volume_force(
                old, f, post, cv, solid=solid, periodic_axes=("z",),
            )
        ).force_on_body
        cv_force = float(cv_vector[0].item())
        if step > config.warmup_steps:
            forces.append(cv_force)
            bfl_forces.append(float(bfl_force[0].item()))
            lift_forces.append(float(cv_vector[1].item()))
        if not bool(torch.isfinite(f).all()):
            raise FloatingPointError(f"cylinder benchmark diverged at step {step}")
        if config.report_interval and step % config.report_interval == 0:
            recent = forces[-min(len(forces), config.report_interval) :]
            recent_cd = (
                sum(recent)
                / len(recent)
                / (0.5 * config.lattice_speed**2 * (2.0 * config.radius) * config.nz)
                if recent
                else math.nan
            )
            print(f"cylinder step={step}/{config.steps} recent_Cd={recent_cd:.6f}", flush=True)
        if (
            checkpoint is not None
            and config.checkpoint_interval
            and step % config.checkpoint_interval == 0
        ):
            save_checkpoint(step)

    if checkpoint is not None:
        save_checkpoint(config.steps)

    statistics_window = config.statistics_window_steps or len(forces)
    selected_forces = forces[-statistics_window:]
    selected_bfl_forces = bfl_forces[-statistics_window:]
    selected_lift_forces = lift_forces[-statistics_window:]
    mean_force = math.fsum(selected_forces) / len(selected_forces)
    mean_bfl = math.fsum(selected_bfl_forces) / len(selected_bfl_forces)
    denominator = 0.5 * config.lattice_speed**2 * (2.0 * config.radius) * config.nz
    cd, cd_bfl = mean_force / denominator, mean_bfl / denominator
    cd_history = [force / denominator for force in selected_forces]
    cy_history = [force / denominator for force in selected_lift_forces]
    stationarity = assess_force_stationarity(
        cd_history,
        block_size=max(1, len(cd_history) // 8),
    )
    strouhal, shedding_cycles = estimate_strouhal_from_lift(
        cy_history,
        lattice_speed=config.lattice_speed,
        diameter=2.0 * config.radius,
    )
    wake_stationarity = assess_cylinder_wake_stationarity(
        cy_history, lattice_speed=config.lattice_speed, diameter=2.0 * config.radius,
        minimum_shedding_cycles=config.minimum_shedding_cycles,
    )
    reference_error = abs(cd - CYLINDER_RE100_CD_REFERENCE) / CYLINDER_RE100_CD_REFERENCE * 100.0
    strouhal_error = (
        abs(strouhal - CYLINDER_RE100_ST_REFERENCE) / CYLINDER_RE100_ST_REFERENCE * 100.0
        if math.isfinite(strouhal)
        else math.inf
    )
    observer_difference = abs(cd - cd_bfl) / max(abs(cd), 1e-30) * 100.0
    numerical_quality_admitted = (
        math.isfinite(cd)
        and stationarity.meets(1.0)
        and observer_difference <= 1.0
        and shedding_cycles >= config.minimum_shedding_cycles
        and wake_stationarity["admitted"]
    )
    domain_clearance_diameters = config.domain_clearance_diameters
    domain_reference_adequate = config.domain_reference_adequate
    numerical_quality_admitted = numerical_quality_admitted and domain_reference_adequate
    final_rho, final_ux, final_uy, final_uz = macroscopic3d(f)
    final_speed = torch.sqrt(final_ux.square() + final_uy.square() + final_uz.square())
    maximum_plane_spread = maximum_planar_plane_spread(f)
    planar_mode = config.collision_model == "planar_cumulant_d2q9"
    planar_extrusion_target_met = not planar_mode or maximum_plane_spread <= 1.0e-6
    numerical_quality_admitted = numerical_quality_admitted and planar_extrusion_target_met
    steps_advanced = config.steps - start_step
    collision_execution = natural_kbc_executor.diagnostics()
    if planar_mode:
        collision_execution = {
            "mode": "d2q9_cumulant_embedded_in_d3q19_storage",
            "collision_calls": steps_advanced,
            "maximum_final_d2q9_marginal_plane_spread": maximum_plane_spread,
        }
    invocation_elapsed_seconds = time.perf_counter() - invocation_started
    return {
        "schema": "tensorlbm-cylinder-bfl-control-volume-v4",
        "configuration": checkpoint_signature
        | {
            "tau": config.tau,
            "steps": config.steps,
            "warmup_steps": config.warmup_steps,
            "device": config.device,
            "resumed_from_step": start_step,
            "checkpoint_path": str(checkpoint) if checkpoint else None,
            "report_interval": config.report_interval,
            "checkpoint_interval": config.checkpoint_interval,
            "statistics_window_steps_resolved": statistics_window,
            "statistics_window_steps_requested": (config.statistics_window_steps),
            "minimum_shedding_cycles": config.minimum_shedding_cycles,
            "domain_clearance_diameters": domain_clearance_diameters,
        },
        "result": {
            "cd_control_volume": cd,
            "cd_bfl_link": float(cd_bfl),
            "observer_difference_pct": float(observer_difference),
            "cd_reference": CYLINDER_RE100_CD_REFERENCE,
            "cd_reference_components": {
                "viscous": CYLINDER_RE100_VISCOUS_CD_REFERENCE,
                "pressure": CYLINDER_RE100_PRESSURE_CD_REFERENCE,
                "source": "Henderson (1995), DOI 10.1063/1.868459, Table I",
            },
            "reference_error_pct": reference_error,
            "mean_lift_coefficient": sum(cy_history) / len(cy_history),
            "strouhal": strouhal,
            "strouhal_reference": CYLINDER_RE100_ST_REFERENCE,
            "strouhal_reference_error_pct": strouhal_error,
            "shedding_cycles_observed": shedding_cycles,
            "drag_stationarity": stationarity.to_dict(),
            "wake_stationarity": wake_stationarity,
            "density_mean": float(final_rho.mean().item()),
            "density_min_max": [
                float(final_rho.min().item()),
                float(final_rho.max().item()),
            ],
            "relative_mass_drift": float(final_rho.mean().item() - 1.0),
            "maximum_speed": float(final_speed.max().item()),
            "maximum_final_d2q9_marginal_plane_spread": (maximum_plane_spread),
            "finite": math.isfinite(cd),
            "collision_execution": collision_execution,
        },
        "runtime": {
            "invocation_elapsed_seconds": invocation_elapsed_seconds,
            "steps_advanced": steps_advanced,
            "seconds_per_step": invocation_elapsed_seconds / steps_advanced,
        },
        "acceptance": {
            "drag_error_target_pct": 5.0,
            "strouhal_error_target_pct": 5.0,
            "stationarity_target_pct": 1.0,
            "force_observer_target_pct": 1.0,
            "minimum_shedding_cycles": config.minimum_shedding_cycles,
            "drag_target_met": reference_error <= 5.0,
            "strouhal_target_met": strouhal_error <= 5.0,
            "stationarity_target_met": stationarity.meets(1.0),
            "wake_stationarity_target_met": wake_stationarity["admitted"],
            "force_observer_target_met": bool(observer_difference <= 1.0),
            "cycle_target_met": (shedding_cycles >= config.minimum_shedding_cycles),
            "domain_reference_target_met": domain_reference_adequate,
            "planar_extrusion_target": 1.0e-6,
            "planar_extrusion_target_met": (planar_extrusion_target_met),
            "numerical_quality_admitted": bool(numerical_quality_admitted),
            "admitted": bool(
                reference_error <= 5.0 and strouhal_error <= 5.0 and numerical_quality_admitted
            ),
        },
        "cuda_memory_preflight": (memory_budget.to_dict() if memory_budget is not None else None),
    }


__all__ = [
    "CYLINDER_RE100_CD_REFERENCE",
    "CYLINDER_RE100_PRESSURE_CD_REFERENCE",
    "CYLINDER_RE100_ST_REFERENCE",
    "CYLINDER_RE100_VISCOUS_CD_REFERENCE",
    "CylinderBFLControlVolumeConfig",
    "estimate_strouhal_from_lift",
    "assess_cylinder_wake_stationarity",
    "run_cylinder_bfl_control_volume",
]
