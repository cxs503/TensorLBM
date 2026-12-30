"""Differentiable SUBOFF bare-hull drag on the production grid: rest initial field, GEMM-form step.

Bridges :mod:`tensorlbm.diff_voxelize` (SUBOFF hull SDF from the CAD parameters) and the
autograd-clean steps — :mod:`tensorlbm.gemm_step` by default, :mod:`tensorlbm.autograd_path` for
the eager production chain — so that ``d(Cd)/d(shape parameter)`` is the exact derivative of the
*simulated* drag.

Chain::

    DiffParams (7 zero-dim leaf tensors)
        -> suboff_component_sdfs()["hull"] (ft, negative inside) -> / ft_per_lu
        -> sigmoid(phi / epsilon), saturated beyond |phi / epsilon| = 30      -> w (nz, ny, nx)
        -> f0 = w feq(u_in) + (1 - w) feq(0)                                   ("rest" initial field)
        -> rollout(step_fn=differentiable_step_gemm, step_kwargs={"weight": w})
        -> obstacle_force(probe, 1 - w) per step -> window mean
        -> Cd = fx / (0.5 rho0 u_in^2 pi D L),  D = 2 r_over_l L

The grid is the production one (:class:`tensorlbm.suboff_fast_cpu.SuboffGrid.big`: ``nx = 6 L``,
``ny = nz = 2.1 L``, hull centred at ``cx = 2 L``) and ``tau = 0.5 + 3 u_in L / Re``.  The rest
initial field removes the period-2 interior transient of the uniform one, which keeps the drag of
long thin hulls from converging at production resolutions.

With ``solver="gemm"`` the fluid weight is evaluated once per rollout and shared by every step
(the eager chain re-evaluates the SDF on every step).  The weight stays graph-connected, so the
shape gradient is exact, while the SDF graph is built once instead of once per step.

Float32 weight map (the production dtype).  At the stern tip the tail-profile argument
``1 - (3.2 x_ft - 44.733333)^2`` rounds to exactly 0 in float32 (float64: -2.8e-6); ``clamp(min=0)``
lets the gradient through at exactly 0 and the softened square root has derivative 5e5 there, so
the cells of the tip plane carry a spurious float32 derivative, the float32 reverse pass builds up
intermediate gradients of ~1e6 and the length-parameter gradients deviate from the float64 ones by
up to 24 % (float32 autodiff of ``l_over_d_mult`` returned exact binary fractions such as -11.75
where the float64 value is -12.5713).  ``SuboffAdGeometry`` therefore
evaluates the SDF -> sigmoid map and its backward in float64 by default
(``weight_dtype="float64"``) and hands a float32 weight of *bit-identical forward value* to the
solver: the float32 map is still what the forward pass sees, the float64 map is what the backward
pass differentiates (``w = w32 + (w64 - w64.detach()).float()``).  ``weight_dtype=None`` restores
the single-precision map (legacy behaviour, wrong length gradients in float32).
``weight_mode="field"`` detaches the weight into a leaf instead: the backward then yields the
sensitivity field ``d(loss)/d(w)``, which an outer loop can push through the SDF in chunks.

Usage::

    from tensorlbm.suboff_ad import (
        SuboffAdConfig, SuboffAdGeometry, suboff_bare_hull_rollout, suboff_drag_loss)

    cfg = SuboffAdConfig(L=60, n_steps=500, device="cuda")
    geom = SuboffAdGeometry(cfg.grid, cfg.mults, device=cfg.device, dtype=cfg.dt)
    run = suboff_bare_hull_rollout(geom, cfg)
    suboff_drag_loss(run, cfg).backward()  # gradients reach geom.params
"""

from __future__ import annotations

import math
import numbers
from dataclasses import dataclass, field
from typing import Any

import torch

from .autograd_path import (
    InletSpec,
    OutletSpec,
    WallSpec,
    obstacle_force,
    rollout,
)
from .diff_voxelize import _SUBOFF_L_FT, DIFF_PARAM_NAMES, DiffParams, suboff_component_sdfs
from .gemm_step import band_plan, differentiable_step_gemm, equilibrium_plane
from .suboff_cad import SuboffConfig
from .suboff_fast_cpu import SuboffGrid

__all__ = [
    "SuboffAdConfig",
    "SuboffAdGeometry",
    "SuboffAdResult",
    "WeightField",
    "initial_field",
    "suboff_bare_hull_rollout",
    "suboff_drag_loss",
    "suboff_fluid_weight",
]


def suboff_fluid_weight(
    grid: Any,
    params: DiffParams,
    epsilon: float | torch.Tensor,
    *,
    device: str | torch.device = "cpu",
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Production SDF -> weight mapping of the bare hull: ``sigmoid(phi / epsilon)`` in lattice units,
    saturated to exactly 0 / 1 beyond ``|phi / epsilon| = 30`` (the same mapping as
    :func:`tensorlbm.suboff_fast_cpu.fluid_weight_slab`).  ``epsilon`` must be a finite
    positive real scalar; validation reads detached values only and preserves a valid
    tensor's autograd graph."""
    _validate_positive_scalar("epsilon", epsilon, allow_tensor=True)
    sdf_ft = suboff_component_sdfs(
        grid=grid, params=params, smooth_k=0.01, device=device, dtype=dtype
    )["hull"]
    eps = epsilon.to(dtype=dtype, device=device) if isinstance(epsilon, torch.Tensor) else epsilon
    ratio = sdf_ft / (float(_SUBOFF_L_FT) / float(grid.length)) / eps
    w = torch.sigmoid(ratio)
    return torch.where(
        ratio > 30.0, torch.ones_like(w), torch.where(ratio < -30.0, torch.zeros_like(w), w)
    )


def _resolve_weight_dtype(value: torch.dtype | str | None) -> torch.dtype | None:
    """Weight-map dtype of :class:`SuboffAdGeometry` (``None`` = follow the requested dtype)."""
    if value is None:
        return None
    if isinstance(value, torch.dtype):
        return value
    resolved = getattr(torch, str(value), None)
    if not isinstance(resolved, torch.dtype):
        raise ValueError(f"invalid weight_dtype {value!r}")
    return resolved


class SuboffAdGeometry:
    """SUBOFF bare hull as the soft solid of the differentiable steps (the ``SoftGeometry`` interface).

    Args:
        grid: Grid with ``nz / ny / nx / length`` (a :class:`SuboffGrid`).
        mults: Overrides of the mother geometry keyed by
            :data:`tensorlbm.diff_voxelize.DIFF_PARAM_NAMES` (e.g. ``{"l_over_d_mult": 1.05}``);
            every entry becomes a zero-dim leaf tensor with ``requires_grad=True``.
        epsilon: SDF temperature in lattice units.
        device, dtype: Evaluation device and dtype of the weight handed to the solver.
        weight_dtype: Dtype of the SDF -> sigmoid map *and of its backward* (default
            ``"float64"``).  When it differs from the requested ``dtype`` the forward value is the
            requested-dtype map (bit-identical to ``weight_dtype=None``) and the gradient is the
            one of the ``weight_dtype`` map, so the parameter-side reduction runs in double
            precision.  ``None`` evaluates and differentiates the map in the requested dtype
            (legacy behaviour).
    """

    def __init__(
        self,
        grid: Any,
        mults: dict | None = None,
        *,
        epsilon: float | torch.Tensor = 0.5,
        device: str | torch.device = "cpu",
        dtype: torch.dtype | None = None,
        weight_dtype: torch.dtype | str | None = "float64",
    ) -> None:
        _validate_positive_scalar("epsilon", epsilon, allow_tensor=True)
        mults = _validate_suboff_mults(mults)
        self.grid = grid
        self.device = torch.device(device)
        self.dtype = dtype or (torch.float32 if self.device.type != "cpu" else torch.float64)
        self.weight_dtype = _resolve_weight_dtype(weight_dtype)
        self.epsilon = epsilon
        self.params = DiffParams.from_values(
            mults, requires_grad=True, device=self.device, dtype=self.dtype
        )
        self.ft_per_lu = float(_SUBOFF_L_FT) / float(grid.length)

    def __repr__(self) -> str:
        p = self.params
        return (
            f"SuboffAdGeometry(grid={self.grid.nz}x{self.grid.ny}x{self.grid.nx}, "
            f"eps={self.epsilon}, ft/lu={self.ft_per_lu:.4f}, "
            f"l/d={p.l_over_d_mult.item():.3f}, nose={p.nose_len_mult.item():.3f}, "
            f"stern={p.stern_len_mult.item():.3f})"
        )

    def fluid_weight(
        self,
        nz: int | None = None,
        ny: int | None = None,
        nx: int | None = None,
        *,
        dtype: torch.dtype | None = None,
        device: torch.device | None = None,
    ) -> torch.Tensor:
        """Fluid weight ``w = sigmoid(phi_lu / epsilon)`` of the hull, ``(nz, ny, nx)``, graph-connected
        to :attr:`params` (evaluated on every call, as :meth:`SoftGeometry.fluid_weight` is).

        With ``weight_dtype`` different from the requested *dtype* the returned tensor carries the
        requested-dtype forward value and the ``weight_dtype`` backward (straight-through): the
        surrogate term ``w_hi - w_hi.detach()`` is exactly zero in the forward pass, so the weight
        the solver sees is bit-identical to the single-precision map, while ``d(loss)/d(w)`` is
        up-cast at the ``.to(dtype)`` node and the whole map backward -- sigmoid derivative and
        reduction onto the parameters -- runs in ``weight_dtype``.
        """
        dt = dtype if dtype is not None else self.dtype
        dev = device if device is not None else self.device
        hi = self.weight_dtype
        if hi is None or hi == dt:
            return suboff_fluid_weight(self.grid, self.params, self.epsilon, device=dev, dtype=dt)
        with torch.no_grad():
            w_lo = suboff_fluid_weight(self.grid, self.params, self.epsilon, device=dev, dtype=dt)
        params_hi = DiffParams.from_values(
            {name: getattr(self.params, name) for name in DIFF_PARAM_NAMES}, device=dev, dtype=hi
        )
        w_hi = suboff_fluid_weight(self.grid, params_hi, self.epsilon, device=dev, dtype=hi)
        return w_lo + (w_hi - w_hi.detach()).to(dt)

    def solid_weight(
        self,
        nz: int | None = None,
        ny: int | None = None,
        nx: int | None = None,
        *,
        dtype: torch.dtype | None = None,
        device: torch.device | None = None,
    ) -> torch.Tensor:
        """Solid weight ``1 - w`` — the mask argument of :func:`tensorlbm.autograd_path.obstacle_force`."""
        return 1.0 - self.fluid_weight(nz, ny, nx, dtype=dtype, device=device)

    def hard_mask(self) -> torch.Tensor:
        """Boolean inside test of the hull SDF (diagnostics)."""
        return (
            suboff_component_sdfs(
                grid=self.grid,
                params=self.params,
                smooth_k=0.01,
                device=self.device,
                dtype=self.dtype,
            )["hull"]
            <= 0.0
        )


class WeightField:
    """A given fluid weight as the ``soft`` argument of the eager chain (``soft=`` route, no SDF)."""

    def __init__(self, weight: torch.Tensor) -> None:
        self.weight = weight

    def fluid_weight(
        self,
        nz: int | None = None,
        ny: int | None = None,
        nx: int | None = None,
        *,
        dtype: torch.dtype | None = None,
        device: torch.device | None = None,
    ) -> torch.Tensor:
        return self.weight.to(dtype=dtype, device=device)


def _validate_positive_scalar(name: str, value: Any, *, allow_tensor: bool) -> None:
    """Validate a finite positive physical scalar without detaching valid tensors."""
    if isinstance(value, torch.Tensor):
        if not allow_tensor:
            raise ValueError(f"{name} must be a real scalar, not a tensor")
        if value.ndim != 0 or value.dtype == torch.bool or value.is_complex():
            raise ValueError(f"{name} must be a real scalar or 0-dim tensor")
        detached = value.detach()
        if not bool(torch.isfinite(detached)) or not bool(detached > 0):
            raise ValueError(f"{name} must be finite and positive")
        return
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise ValueError(f"{name} must be a real scalar or 0-dim tensor")
    numeric = float(value)
    if not math.isfinite(numeric) or numeric <= 0.0:
        raise ValueError(f"{name} must be finite and positive")


def _validate_drag_scalar(name: str, value: Any, *, positive: bool) -> None:
    """Validate one drag-normalisation scalar without detaching valid tensors."""
    if isinstance(value, torch.Tensor):
        if value.ndim != 0 or value.dtype == torch.bool or value.is_complex():
            raise ValueError(f"{name} must be a real scalar or 0-dim tensor")
        detached = value.detach()
        if not bool(torch.isfinite(detached)) or (positive and not bool(detached > 0)):
            qualifier = "finite and positive" if positive else "finite"
            raise ValueError(f"{name} must be {qualifier}")
        return
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise ValueError(f"{name} must be a real scalar or 0-dim tensor")
    numeric = float(value)
    if not math.isfinite(numeric) or (positive and numeric <= 0.0):
        qualifier = "finite and positive" if positive else "finite"
        raise ValueError(f"{name} must be {qualifier}")


def _validate_suboff_mults(mults: dict | None) -> dict:
    """Return a validated copy of the differentiable SUBOFF geometry overrides.

    The CAD layer already rejects non-positive multipliers, collapsed hull
    segments and sail positions that leave the supported deck window.  The AD
    entry points must enforce the same physical contract before a grid or SDF
    is built; otherwise a typo is silently ignored and invalid values can
    propagate NaN or nonphysical weights into the drag gradient.
    """
    if mults is None:
        return {}
    if not isinstance(mults, dict):
        raise ValueError("mults must be a dict")
    unknown = sorted(repr(name) for name in mults if name not in DIFF_PARAM_NAMES)
    if unknown:
        raise ValueError(f"unknown SUBOFF geometry multiplier(s): {', '.join(unknown)}")

    validated: dict[str, Any] = {}
    for name, value in mults.items():
        _validate_positive_scalar(f"mults.{name}", value, allow_tensor=True)
        validated[name] = value

    # Reuse the CAD physical-domain checks for combined values.  Validation
    # reads detached scalars only; the returned mapping keeps the original
    # tensors so valid autograd graphs are unchanged.
    mother = SuboffConfig()
    physical = {name: float(getattr(mother, name)) for name in DIFF_PARAM_NAMES}
    for name, value in validated.items():
        physical[name] = float(value.detach()) if isinstance(value, torch.Tensor) else float(value)
    try:
        SuboffConfig(**physical)
    except ValueError as exc:
        raise ValueError(f"invalid SUBOFF geometry multipliers: {exc}") from exc
    return validated


def _validate_integer(name: str, value: Any, *, minimum: int) -> None:
    if isinstance(value, bool) or not isinstance(value, numbers.Integral) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")


@dataclass
class SuboffAdConfig:
    """One differentiable SUBOFF bare-hull run.

    ``solver``: ``"gemm"`` (:func:`tensorlbm.gemm_step.differentiable_step_gemm`, collision form
    ``form``) or ``"eager"`` (the production :func:`tensorlbm.autograd_path.differentiable_step`).
    ``init``: ``"rest"`` or the uniform production field ``"uniform"``.  ``weight_mode``:
    ``"sdf"`` keeps the weight graph-connected to the parameters; ``"field"`` makes it a detached
    leaf (the backward returns ``d(loss)/d(w)`` as a field).
    """

    L: float = 60.0
    n_steps: int = 1000
    re: float = 1000.0
    u_in: float = 0.06
    rho0: float = 1.0
    epsilon: float = 0.5
    probe_start: int = 0
    init: str = "rest"
    solver: str = "gemm"
    form: str = "split"
    weight_mode: str = "sdf"
    checkpoint: bool = True
    wall_method: str = "free-slip"
    device: str = "cuda"
    dtype: str = "float32"
    mults: dict = field(default_factory=dict)
    backward_precision: str = "float64"

    def __post_init__(self) -> None:
        # Fail before grid allocation or the first solver step.  Tensor-valued physical
        # parameters are accepted where the downstream chain preserves their graph; the
        # validation reads a detached value only.
        _validate_positive_scalar("L", self.L, allow_tensor=False)
        for name in ("re", "u_in", "rho0", "epsilon"):
            _validate_positive_scalar(name, getattr(self, name), allow_tensor=True)
        _validate_integer("n_steps", self.n_steps, minimum=1)
        _validate_integer("probe_start", self.probe_start, minimum=0)
        if self.probe_start >= self.n_steps:
            raise ValueError("probe_start must be smaller than n_steps")

        dtype = getattr(torch, self.dtype, None) if isinstance(self.dtype, str) else None
        if not isinstance(dtype, torch.dtype) or not dtype.is_floating_point:
            raise ValueError("dtype must name a floating-point torch dtype")
        try:
            torch.device(self.device)
        except (TypeError, ValueError, RuntimeError) as exc:
            raise ValueError(f"invalid device {self.device!r}") from exc
        if not isinstance(self.checkpoint, bool):
            raise ValueError("checkpoint must be a bool")
        self.mults = _validate_suboff_mults(self.mults)

        if self.init not in ("rest", "uniform"):
            raise ValueError(f"init must be 'rest' or 'uniform', got {self.init!r}")
        if self.solver not in ("gemm", "eager"):
            raise ValueError(f"solver must be 'gemm' or 'eager', got {self.solver!r}")
        if self.form not in ("split", "packed"):
            raise ValueError(f"form must be 'split' or 'packed', got {self.form!r}")
        if self.weight_mode not in ("sdf", "field"):
            raise ValueError(f"weight_mode must be 'sdf' or 'field', got {self.weight_mode!r}")
        if self.wall_method not in ("periodic", "free-slip", "freestream"):
            raise ValueError(
                "wall_method must be 'periodic', 'free-slip' or 'freestream', "
                f"got {self.wall_method!r}"
            )
        if self.backward_precision not in ("float64", "float32", "bfloat16"):
            raise ValueError("invalid backward_precision")
        if self.backward_precision != "float64" and (
            self.dtype != "float64" or self.solver != "gemm"
        ):
            raise ValueError("mixed backward requires FP64 GEMM forward")
        self.grid = SuboffGrid.big(float(self.L))

    @property
    def dt(self) -> torch.dtype:
        return getattr(torch, self.dtype)

    @property
    def tau(self) -> float:
        return 0.5 + 3.0 * self.u_in * float(self.L) / self.re

    @property
    def r_over_l(self) -> float:
        return float(self.mults.get("r_over_l", SuboffConfig().r_over_l))

    @property
    def specs(self) -> tuple[InletSpec, OutletSpec, WallSpec]:
        """The production SUBOFF closures: equilibrium inlet, copy outlet, free-slip walls."""
        return (
            InletSpec(ux=self.u_in, rho0=self.rho0, method="equilibrium"),
            OutletSpec(method="copy"),
            WallSpec(method=self.wall_method),
        )

    def drag_coefficient(
        self, fx: torch.Tensor | float, *, r_over_l: torch.Tensor | float | None = None
    ) -> torch.Tensor | float:
        """``Cd = fx / (0.5 rho0 u_in^2 pi D L)`` with ``D = 2 r_over_l L`` (bare hull).

        Pass the geometry's tensor ``r_over_l`` when differentiating with respect to that
        parameter; otherwise the normalisation is a detached Python float.  The force and every
        normalisation scalar must be finite real scalars; ratio, length, speed and density must
        additionally be positive.  Validation reads detached values only and preserves the graph.
        """
        r = self.r_over_l if r_over_l is None else r_over_l
        _validate_drag_scalar("fx", fx, positive=False)
        _validate_drag_scalar("r_over_l", r, positive=True)
        _validate_drag_scalar("L", self.L, positive=True)
        _validate_drag_scalar("u_in", self.u_in, positive=True)
        _validate_drag_scalar("rho0", self.rho0, positive=True)
        return fx / (0.5 * self.rho0 * self.u_in**2 * math.pi * 2.0 * r * self.L * self.L)


@dataclass
class SuboffAdResult:
    """Final state, probe states, fluid weight and graph-connected drag normalisation of a rollout."""

    f: torch.Tensor
    probes: list[torch.Tensor]
    weight: torch.Tensor
    r_over_l: torch.Tensor | None = None


def initial_field(weight: torch.Tensor, config: SuboffAdConfig | None = None) -> torch.Tensor:
    """Initial populations ``(19, nz, ny, nx)``: ``w feq(u_in) + (1 - w) feq(0)`` for ``init="rest"``
    (the solid interior starts at rest; outside the soft band ``w`` is exactly 1), or the uniform
    production field for ``init="uniform"``.  Graph-connected to *weight*."""
    cfg = config or SuboffAdConfig()
    dev, dt = weight.device, weight.dtype
    feq_in = equilibrium_plane(cfg.rho0, cfg.u_in, 0.0, 0.0, dt, dev)
    nz, ny, nx = weight.shape
    f0 = feq_in.expand(19, nz, ny, nx).contiguous()
    if cfg.init == "rest":
        plan = band_plan(1.0 - weight)
        if not plan.empty:
            assert plan.bb4 is not None
            feq_rest = equilibrium_plane(cfg.rho0, 0.0, 0.0, 0.0, dt, dev)
            w4 = weight.unsqueeze(0)[plan.bb4]
            f0[plan.bb4] = w4 * feq_in + (1.0 - w4) * feq_rest
    return f0


def suboff_bare_hull_rollout(
    geom: SuboffAdGeometry,
    config: SuboffAdConfig | None = None,
    *,
    n_steps: int | None = None,
    return_probes: bool = True,
    f0: torch.Tensor | None = None,
) -> SuboffAdResult:
    """Roll the hull from :func:`initial_field` (or *f0*) for ``n_steps`` (default ``config.n_steps``).

    The fluid weight is evaluated once (per the config's ``weight_mode``) and shared by every step;
    with ``solver="eager"`` and ``weight_mode="sdf"`` the chain re-evaluates it per step as
    production does."""
    cfg = config or SuboffAdConfig()
    steps = cfg.n_steps if n_steps is None else n_steps
    dev, dt = torch.device(cfg.device), cfg.dt
    w = geom.fluid_weight(cfg.grid.nz, cfg.grid.ny, cfg.grid.nx, dtype=dt, device=dev)
    if cfg.weight_mode == "field":
        w = w.detach().requires_grad_(True)
    if f0 is None:
        f0 = initial_field(w, cfg)
    inlet, outlet, walls = cfg.specs
    common = dict(
        checkpoint=cfg.checkpoint,
        return_probes=return_probes,
        inlet=inlet,
        outlet=outlet,
        walls=walls,
        probe_start=cfg.probe_start if return_probes else 0,
    )
    if cfg.solver == "gemm":
        result = rollout(
            f0,
            steps,
            cfg.tau,
            None,
            step_fn=differentiable_step_gemm,
            step_kwargs={
                "weight": w,
                "form": cfg.form,
                "backward_precision": cfg.backward_precision,
            },
            **common,
        )
    else:
        soft = geom if cfg.weight_mode == "sdf" else WeightField(w)
        result = rollout(f0, steps, cfg.tau, None, soft=soft, **common)
    if return_probes:
        f, probes = result
    else:
        f, probes = result, []
    return SuboffAdResult(f, probes, w, geom.params.r_over_l)


def suboff_drag_loss(run: SuboffAdResult, config: SuboffAdConfig | None = None) -> torch.Tensor:
    """Window-mean drag coefficient of a rollout: the Ladd momentum-exchange force of every probe on
    the solid weight ``1 - w``, averaged, normalised by :meth:`SuboffAdConfig.drag_coefficient`."""
    cfg = config or SuboffAdConfig()
    solid = 1.0 - run.weight
    fx = torch.stack([obstacle_force(p, solid)[0] for p in run.probes]).mean()
    return cfg.drag_coefficient(fx, r_over_l=run.r_over_l)
