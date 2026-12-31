#!/usr/bin/env python3
"""Independent reference kernel for the D3Q19 second-order Hermite ("cumulant") collision.

Task key: theme-adapp-1231-1750-57 (AD_APP T03 follow-up; verification debt of the cumulant
arm of the GEMM-versus-eager gradient-equivalence evidence).

Why this file exists
--------------------
The cumulant arm of the merged gradient-equivalence evidence compares two chains that resolve
the *same* collision-kernel object, so the comparison is an identity for defects of that kernel
(finding F1 of the independent audit in ``docs/evidence/adapp_1231_1521_12/``).  A
finite-difference check of the vector-Jacobian product only shows that the backward is
consistent with the *same* forward code; it cannot show that the forward operator is the
intended one.  This module therefore builds a second implementation from the defining
equations, with a different computational structure (two dense 19x19 GEMMs applied to the
non-equilibrium part), and its reference core imports nothing from the package.

Reference operator (all quantities in the reference direction ordering)
----------------------------------------------------------------------
    rho = sum_i f_i,   j = sum_i c_i f_i,   u = j / rho
    feq_i = w_i rho (1 + 3 (c_i.u) + 4.5 (c_i.u)^2 - 1.5 |u|^2)
    fneq  = f - feq
    Pi_ab = sum_j c_ja c_jb fneq_j                              (second moments)
    f_out = feq + (1 - omega_even) fneq
                 + (omega_even - omega) B fneq
                 - ((omega_b - omega) / 3) T fneq
    B_ij  = 4.5 w_i sum_ab h_ab(c_i) c_ja c_jb
    T_ij  = 4.5 w_i (|c_i|^2 - 1) |c_j|^2
    h_ab  = c_a c_b - cs^2 delta_ab,   cs^2 = 1/3
    omega = 1 / tau,  or 1 / tau_eff with
    tau_eff = 0.5 (tau + sqrt(tau^2 + 18 C_s^2 |Pi| / rho))     for C_s > 0
    |Pi|^2 = Pi_xx^2 + Pi_yy^2 + Pi_zz^2 + 2 (Pi_xy^2 + Pi_xz^2 + Pi_yz^2)

The lattice is built from its definition: the 19 integer vectors with |c|^2 <= 2 and the
weights 1/3, 1/18, 1/36 for |c|^2 = 0, 1, 2.  The direction ordering is the module's own
(lexicographic); the harness maps it onto the package ordering with an explicit permutation,
so neither the ordering convention nor any helper is shared.

Scope limits (stated, not hidden)
---------------------------------
* ``omega_odd`` is not part of the reference: the production kernel accepts it and does not
  use it, and the reference implements only what the operator does.
* The WALE (``C_w``) and Vreman (``C_v``) closures are not reimplemented; they call
  grid-stencil helpers outside the collision algebra.  Only the default arm and the
  Smagorinsky arm (``C_s``) are covered.
* The Smagorinsky arm uses a plain square root.  At an exactly vanishing stress norm the
  production kernel substitutes a zero subgradient where a plain square root has none; test
  states are non-equilibrium, and the difference is reported separately.
* The reference divides by ``rho`` without a density floor (the production helper clamps at
  1e-12); every test state has ``rho`` near one.

Run ``python tools/theme_adapp_1231_1750_57_cumulant_reference.py --out <path.json>`` to
regenerate the evidence file.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
from contextlib import contextmanager
from pathlib import Path

import torch

CS2 = 1.0 / 3.0
REPO_ROOT = Path(__file__).resolve().parents[1]

# --------------------------------------------------------------------------- #
# Reference core: no package imports below this line until the harness section.
# --------------------------------------------------------------------------- #

DIRECTIONS: list[tuple[int, int, int]] = [
    (cx, cy, cz)
    for cz in (-1, 0, 1)
    for cy in (-1, 0, 1)
    for cx in (-1, 0, 1)
    if cx * cx + cy * cy + cz * cz <= 2
]
_WEIGHT_BY_NORM = {0: 1.0 / 3.0, 1: 1.0 / 18.0, 2: 1.0 / 36.0}
SYMMETRIC_COMPONENTS = ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))
COMPONENT_NAMES = ("xx", "yy", "zz", "xy", "xz", "yz")


def _hermite(c: torch.Tensor, a: int, b: int) -> torch.Tensor:
    """Second-order Hermite basis h_ab(c) = c_a c_b - cs^2 delta_ab."""
    value = c[:, a] * c[:, b]
    if a == b:
        value = value - CS2
    return value


class CumulantReference:
    """Dense-matrix reference for the D3Q19 second-order Hermite collision."""

    def __init__(self, dtype: torch.dtype = torch.float64, device: str = "cpu") -> None:
        if len(DIRECTIONS) != 19:
            raise RuntimeError("D3Q19 direction set must have 19 members")
        self.dtype = dtype
        self.device = torch.device(device)
        self.c = torch.tensor(DIRECTIONS, dtype=dtype, device=self.device)
        norms = (self.c * self.c).sum(1)
        self.w = torch.tensor(
            [_WEIGHT_BY_NORM[int(n)] for n in norms.tolist()], dtype=dtype, device=self.device
        )
        # B_ij = 4.5 w_i sum_ab h_ab(c_i) c_ja c_jb  (off-diagonals counted twice)
        b_matrix = torch.zeros((19, 19), dtype=dtype, device=self.device)
        for a, b in SYMMETRIC_COMPONENTS:
            factor = 1.0 if a == b else 2.0
            h = _hermite(self.c, a, b)
            b_matrix = b_matrix + factor * 4.5 * self.w[:, None] * h[:, None] * (
                self.c[:, a][None, :] * self.c[:, b][None, :]
            )
        self.B = b_matrix
        self.T = 4.5 * self.w[:, None] * (norms - 1.0)[:, None] * norms[None, :]

    # -- moments ---------------------------------------------------------- #
    def density(self, f: torch.Tensor) -> torch.Tensor:
        return f.sum(0)

    def velocity(self, f: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        rho = self.density(f)
        return tuple((self._axis(a) * f).sum(0) / rho for a in range(3))

    def _axis(self, a: int) -> torch.Tensor:
        return self.c[:, a].view(19, *([1] * 3))

    def equilibrium_from_moments(self, rho, ux, uy, uz) -> torch.Tensor:
        cu = self._axis(0) * ux + self._axis(1) * uy + self._axis(2) * uz
        u2 = ux * ux + uy * uy + uz * uz
        return self.w.view(19, 1, 1, 1) * rho * (1.0 + 3.0 * cu + 4.5 * cu * cu - 1.5 * u2)

    def equilibrium(self, f: torch.Tensor) -> torch.Tensor:
        rho = self.density(f)
        u = self.velocity(f)
        return self.equilibrium_from_moments(rho, *u)

    def stress(self, fneq: torch.Tensor) -> dict[str, torch.Tensor]:
        """Unweighted second moments Pi_ab = sum_j c_ja c_jb fneq_j."""
        return {
            name: (self._axis(a) * self._axis(b) * fneq).sum(0)
            for name, (a, b) in zip(COMPONENT_NAMES, SYMMETRIC_COMPONENTS, strict=True)
        }

    # -- collision -------------------------------------------------------- #
    def collide(
        self,
        f: torch.Tensor,
        tau,
        omega_b=1.0,
        omega_even=1.0,
        C_s=0.0,
    ) -> torch.Tensor:
        if f.shape[0] != 19 or f.ndim != 4:
            raise ValueError("expected direction-first (19, nz, ny, nx) populations")
        feq = self.equilibrium(f)
        fneq = f - feq
        flat = fneq.reshape(19, -1)
        projected = torch.matmul(self.B, flat).reshape_as(fneq)
        trace_mode = torch.matmul(self.T, flat).reshape_as(fneq)
        if float(C_s) > 0.0:
            pi = self.stress(fneq)
            norm = torch.sqrt(
                pi["xx"] ** 2
                + pi["yy"] ** 2
                + pi["zz"] ** 2
                + 2.0 * (pi["xy"] ** 2 + pi["xz"] ** 2 + pi["yz"] ** 2)
            )
            rho = self.density(f)
            tau_eff = 0.5 * (tau + torch.sqrt(tau * tau + 18.0 * C_s * C_s * norm / rho))
            omega = 1.0 / tau_eff
        else:
            omega = 1.0 / tau
        return (
            feq
            + (1.0 - omega_even) * fneq
            + (omega_even - omega) * projected
            - ((omega_b - omega) / 3.0) * trace_mode
        )

    # -- streaming -------------------------------------------------------- #
    def stream(self, f: torch.Tensor) -> torch.Tensor:
        """Periodic pull streaming in the reference ordering."""
        return torch.stack(
            [
                torch.roll(f[k], shifts=(cz, cy, cx), dims=(0, 1, 2))
                for k, (cx, cy, cz) in enumerate(DIRECTIONS)
            ]
        )


# --------------------------------------------------------------------------- #
# Harness: package-facing comparison code (imports the package on purpose).
# --------------------------------------------------------------------------- #


def package_permutation() -> tuple[list[int], list[int]]:
    """Return (perm, inv_perm) mapping reference index -> package index and back."""
    from tensorlbm.d3q19 import C

    rows = [tuple(int(v) for v in row) for row in C.tolist()]
    if len(set(rows)) != 19:
        raise RuntimeError("package direction table is not a bijection")
    perm = [rows.index(d) for d in DIRECTIONS]
    inv = [0] * 19
    for k, p in enumerate(perm):
        inv[p] = k
    return perm, inv


def make_state(
    seed: int,
    shape: tuple[int, int, int] = (8, 8, 8),
    amp: float = 0.01,
    ref: CumulantReference | None = None,
) -> torch.Tensor:
    """Non-equilibrium state built with the reference equilibrium only (reference ordering)."""
    ref = ref or CumulantReference()
    gen = torch.Generator().manual_seed(seed)
    nz, ny, nx = shape
    rho = 1.0 + 0.02 * torch.randn((nz, ny, nx), generator=gen, dtype=ref.dtype)
    ux = 0.05 + 0.01 * torch.randn((nz, ny, nx), generator=gen, dtype=ref.dtype)
    uy = 0.02 + 0.01 * torch.randn((nz, ny, nx), generator=gen, dtype=ref.dtype)
    uz = -0.01 + 0.01 * torch.randn((nz, ny, nx), generator=gen, dtype=ref.dtype)
    feq = ref.equilibrium_from_moments(rho, ux, uy, uz)
    return feq + amp * torch.randn((19, nz, ny, nx), generator=gen, dtype=ref.dtype)


def make_objective_weight(seed: int, shape: tuple[int, int, int] = (8, 8, 8)) -> torch.Tensor:
    gen = torch.Generator().manual_seed(seed + 7919)
    return torch.randn((19, *shape), generator=gen, dtype=torch.float64)


def _rel_l2(a: torch.Tensor, b: torch.Tensor) -> float:
    denom = float(b.norm())
    return float((a - b).norm()) / denom if denom > 0.0 else float("inf")


def _rel_scalar(a: float, b: float) -> float:
    return abs(a - b) / max(abs(b), 1e-30)


def objective(f: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    return (weight * f).sum() + 0.5 * (f * f).sum()


# -- chains ------------------------------------------------------------------ #


def chain_reference(f0_pkg, tau, steps, ref, perm, inv, record=False, **rates):
    f = f0_pkg[perm]
    states = []
    for _ in range(steps):
        f = ref.stream(ref.collide(f, tau, **rates))
        if record:
            states.append(f[inv])
    return (f[inv], states) if record else f[inv]


def chain_production_step(f0_pkg, tau, steps, record=False, **rates):
    from tensorlbm.gemm_step import differentiable_step_gemm

    sgs = rates.pop("C_s", 0.0)
    f = f0_pkg
    states = []
    for _ in range(steps):
        f = differentiable_step_gemm(
            f, tau, collision="cumulant", collision_rates=dict(rates), C_s=sgs
        )
        if record:
            states.append(f)
    return (f, states) if record else f


def chain_production_kernel(f0_pkg, tau, steps, ref, perm, inv, record=False, **rates):
    """Production collision kernel with the reference streamer (isolates the kernel).

    The state is permuted into the reference ordering only for the streaming step, so the
    collision kernel object is the shared production one while the streamer is independent.
    """
    from tensorlbm.cumulant import collide_cumulant_d3q19

    f = f0_pkg
    states = []
    for _ in range(steps):
        f = ref.stream(collide_cumulant_d3q19(f, tau, **rates)[perm])[inv]
        if record:
            states.append(f)
    return (f, states) if record else f


def _run_arm(chain, f0_pkg, tau_value, steps, weight, record, **rates):
    f0 = f0_pkg.clone().detach().requires_grad_(True)
    tau = torch.tensor(tau_value, dtype=torch.float64, requires_grad=True)
    out = chain(f0, tau, steps, record=record, **rates)
    final, states = out if record else (out, None)
    loss = objective(final, weight)
    grad_f0, grad_tau = torch.autograd.grad(loss, (f0, tau))
    return {
        "final": final.detach(),
        "states": [s.detach() for s in states] if states is not None else None,
        "grad_f0": grad_f0.detach(),
        "grad_tau": float(grad_tau),
        "loss": float(loss.detach()),
    }


def compare_chains(chain_a, chain_b, f0_pkg, tau_value, steps, weight, **rates):
    """Forward and VJP comparison of two chains (a = candidate, b = reference side)."""
    a = _run_arm(chain_a, f0_pkg, tau_value, steps, weight, True, **rates)
    b = _run_arm(chain_b, f0_pkg, tau_value, steps, weight, True, **rates)
    forward_steps = [_rel_l2(x, y) for x, y in zip(a["states"], b["states"], strict=True)]
    return {
        "forward_rel_l2_final": _rel_l2(a["final"], b["final"]),
        "forward_rel_l2_max": max(forward_steps),
        "grad_f0_rel_l2": _rel_l2(a["grad_f0"], b["grad_f0"]),
        "grad_tau_rel": _rel_scalar(a["grad_tau"], b["grad_tau"]),
        "loss_a": a["loss"],
        "loss_b": b["loss"],
        "grad_tau_a": a["grad_tau"],
        "grad_tau_b": b["grad_tau"],
    }


def _bind_reference(ref, perm, inv):
    def chain(f0_pkg, tau, steps, record=False, **rates):
        return chain_reference(f0_pkg, tau, steps, ref, perm, inv, record=record, **rates)

    return chain


def _bind_production_step():
    def chain(f0_pkg, tau, steps, record=False, **rates):
        return chain_production_step(f0_pkg, tau, steps, record=record, **rates)

    return chain


def _bind_production_kernel(ref, perm, inv):
    def chain(f0_pkg, tau, steps, record=False, **rates):
        return chain_production_kernel(
            f0_pkg, tau, steps, ref, perm, inv, record=record, **rates
        )

    return chain


@contextmanager
def injected_equilibrium_defect(eps: float):
    """Inject a relative defect into the equilibrium helper the production kernel calls."""
    import tensorlbm.cumulant as production

    original = production.equilibrium3d

    def patched(*args, **kwargs):
        return original(*args, **kwargs) * (1.0 + eps)

    production.equilibrium3d = patched
    try:
        yield
    finally:
        production.equilibrium3d = original


# -- adjudication of the second operator pair -------------------------------- #


def stress_property_deviation(kernel, tau, seed, ref, perm, inv, shape=(4, 4, 4), omega_b=None):
    """Deviation from the defining second-order stress relaxation on a pure second-order state.

    The state is ``f = feq + 4.5 w_i sum_ab h_ab(c_i) Pi_target,ab`` built with the reference
    projection, so its non-equilibrium second moments are exactly ``Pi_target``.  After a
    collision at rate ``omega`` the second moments must be ``Pi_eq + (1 - omega) Pi_target``
    (minus ``(omega_b - omega) tr(Pi_target) / 3`` on the diagonal when a bulk rate applies).
    Returns, per component, the maximum absolute deviation relative to the relaxation
    increment ``(1 - omega) max|Pi_target|``.
    """
    gen = torch.Generator().manual_seed(seed)
    nz, ny, nx = shape
    rho = torch.full((nz, ny, nx), 1.0, dtype=ref.dtype)
    ux = torch.full((nz, ny, nx), 0.05, dtype=ref.dtype)
    uy = torch.full((nz, ny, nx), 0.02, dtype=ref.dtype)
    uz = torch.full((nz, ny, nx), -0.01, dtype=ref.dtype)
    feq = ref.equilibrium_from_moments(rho, ux, uy, uz)
    target = {
        name: 1e-3 * torch.randn((nz, ny, nx), generator=gen, dtype=ref.dtype)
        for name in COMPONENT_NAMES
    }
    fneq = torch.zeros_like(feq)
    for name, (a, b) in zip(COMPONENT_NAMES, SYMMETRIC_COMPONENTS, strict=True):
        factor = 1.0 if a == b else 2.0
        h = _hermite(ref.c, a, b).view(19, 1, 1, 1)
        fneq = fneq + factor * 4.5 * ref.w.view(19, 1, 1, 1) * h * target[name]
    f = feq + fneq
    omega = 1.0 / tau
    trace = target["xx"] + target["yy"] + target["zz"]
    expected = {}
    for name in COMPONENT_NAMES:
        value = (1.0 - omega) * target[name]
        if omega_b is not None and name in ("xx", "yy", "zz"):
            value = value - (omega_b - omega) * trace / 3.0
        expected[name] = value
    out_pkg = kernel(f[inv], tau)
    out = out_pkg[perm]
    pi_eq = ref.stress(feq)
    pi_out = ref.stress(out)
    increment = abs(1.0 - omega) * max(float(target[n].abs().max()) for n in COMPONENT_NAMES)
    rows = {}
    for name in COMPONENT_NAMES:
        deviation = float((pi_out[name] - pi_eq[name] - expected[name]).abs().max())
        rows[name] = deviation / increment
    return {
        "max_rel_deviation": max(rows.values()),
        "per_component": rows,
        "increment_scale": increment,
    }


def single_step_vjp(kernel, f0_pkg, tau_value, weight, ref, perm, inv, rates=None):
    """VJP of a single collision step: kernel (package ordering) versus the reference.

    ``rates`` are the keyword arguments of the production kernel; they are handed to the
    reference collision unchanged so that both sides run the same rate configuration.
    """
    rates = dict(rates or {})
    f0 = f0_pkg.clone().detach().requires_grad_(True)
    tau = torch.tensor(tau_value, dtype=torch.float64, requires_grad=True)
    loss = objective(kernel(f0, tau), weight)
    g_f0, g_tau = torch.autograd.grad(loss, (f0, tau))
    f0r = f0_pkg.clone().detach().requires_grad_(True)
    taur = torch.tensor(tau_value, dtype=torch.float64, requires_grad=True)
    loss_r = objective(ref.collide(f0r[perm], taur, **rates)[inv], weight)
    r_f0, r_tau = torch.autograd.grad(loss_r, (f0r, taur))
    with torch.no_grad():
        forward = _rel_l2(
            kernel(f0_pkg, tau_value), ref.collide(f0_pkg[perm], tau_value, **rates)[inv]
        )
    return {
        "forward_rel_l2": forward,
        "grad_f0_rel_l2": _rel_l2(g_f0, r_f0),
        "grad_tau_rel": _rel_scalar(float(g_tau), float(r_tau)),
    }



# -- physical consequence: mode-wise stress relaxation matrix ---------------- #


def relaxation_matrix(kernel, tau, ref, perm, inv, omega_b=None, amplitude=1e-3):
    """Exact mode-wise stress relaxation of a collision kernel on pure second-order states.

    For each of the six independent second-moment components a pure second-order state
    ``f = feq + 4.5 w_i sum_ab h_ab(c_i) Pi_ab`` with a uniform unit component is collided
    once, and the post-collision non-equilibrium second moments are measured.  The resulting
    6x6 matrix ``R`` maps the incoming stress to the outgoing stress; an operator that
    relaxes the second-order stress at rate ``omega`` has ``R = (1 - omega) I`` (minus
    ``(omega_b - omega) / 3`` on the trace when a bulk rate applies).

    Effective viscosities are read off the diagonal: ``nu_eff = cs^2 (1/omega_s - 1/2)`` from
    the shear entry and ``zeta_eff = cs^2 (1/omega_b,eff - 1/2)`` from the trace response.
    This is an algebraic measurement: no time stepping, no fitting and no discretisation
    correction is involved.
    """
    shape = (2, 2, 2)
    rho = torch.full(shape, 1.0, dtype=ref.dtype)
    zeros = torch.zeros(shape, dtype=ref.dtype)
    feq = ref.equilibrium_from_moments(rho, zeros, zeros, zeros)
    pi_eq = ref.stress(feq)
    matrix = []
    for name in COMPONENT_NAMES:
        target = {n: torch.zeros(shape, dtype=ref.dtype) for n in COMPONENT_NAMES}
        target[name] = torch.full(shape, amplitude, dtype=ref.dtype)
        fneq = torch.zeros_like(feq)
        for comp, (a, b) in zip(COMPONENT_NAMES, SYMMETRIC_COMPONENTS, strict=True):
            factor = 1.0 if a == b else 2.0
            h = _hermite(ref.c, a, b).view(19, 1, 1, 1)
            fneq = fneq + factor * 4.5 * ref.w.view(19, 1, 1, 1) * h * target[comp]
        out = kernel((feq + fneq)[inv], tau)[perm]
        pi_out = ref.stress(out)
        matrix.append([float((pi_out[row] - pi_eq[row]).mean()) / amplitude for row in COMPONENT_NAMES])
    # rows of the returned matrix are outgoing components, columns incoming ones
    rows = [[matrix[col][row] for col in range(6)] for row in range(6)]
    omega = 1.0 / tau
    ideal = [[(1.0 - omega) if r == c else 0.0 for c in range(6)] for r in range(6)]
    if omega_b is not None:
        for r in range(3):
            for c in range(3):
                ideal[r][c] -= (omega_b - omega) / 3.0
    deviation = max(abs(rows[r][c] - ideal[r][c]) for r in range(6) for c in range(6))
    trace_response = sum(rows[r][c] for r in range(3) for c in range(3)) / 3.0
    omega_shear = 1.0 - rows[3][3]
    omega_trace = 1.0 - trace_response
    return {
        "matrix": rows,
        "ideal": ideal,
        "max_abs_deviation_from_ideal": deviation,
        "omega_shear_effective": omega_shear,
        "omega_trace_effective": omega_trace,
        "nu_effective": CS2 * (1.0 / omega_shear - 0.5),
        "zeta_effective": CS2 * (1.0 / omega_trace - 0.5),
        "nu_target": CS2 * (tau - 0.5),
        "zeta_target": CS2 * ((1.0 / omega_b if omega_b is not None else tau) - 0.5),
    }



# -- physical consequence: linear amplification and time-domain growth ----- #


def linear_amplification(kernel, tau, ref, perm, inv, n=8, **rates):
    """Largest amplification factor of the linearised collide-then-stream map about rest.

    The collision is local, so its Jacobian at the rest state is one 19x19 matrix ``J``
    (obtained by automatic differentiation of the kernel).  Pull streaming multiplies each
    population by ``exp(-i k.c_q)``; the amplification matrix of a Fourier mode is therefore
    ``diag(exp(-i k.c)) J`` and its spectral radius is the growth factor per step.  The
    maximum is taken over every wavevector of an ``n^3`` periodic box.  A scheme is linearly
    stable when the maximum is at most one.
    """
    rho = torch.ones((1, 1, 1), dtype=ref.dtype)
    zeros = torch.zeros_like(rho)
    rest = ref.equilibrium_from_moments(rho, zeros, zeros, zeros)[inv].reshape(19)

    def local(x):
        return kernel(x.reshape(19, 1, 1, 1), tau, **rates).reshape(19)

    jac = torch.autograd.functional.jacobian(local, rest).to(torch.complex128)
    c_pkg = ref.c[inv]
    grid = torch.arange(n, dtype=ref.dtype)
    best = 0.0
    best_k = (0, 0, 0)
    for mz in range(n):
        for my in range(n):
            for mx in range(n):
                kvec = 2.0 * math.pi * torch.tensor([mx, my, mz], dtype=ref.dtype) / n
                phase = torch.exp(-1j * (c_pkg.to(torch.complex128) @ kvec.to(torch.complex128)))
                amp = torch.diag(phase) @ jac
                radius = _spectral_radius(amp)
                if radius > best:
                    best = radius
                    best_k = (mx, my, mz)
    return {"max_amplification": best, "argmax_mode": list(best_k), "tau": float(tau), "n": n}


def _spectral_radius(matrix: torch.Tensor, iterations: int = 60) -> float:
    """Largest eigenvalue magnitude; power iteration when an eigen-solver is unavailable."""
    try:
        return float(torch.linalg.eigvals(matrix).abs().max())
    except Exception:  # pragma: no cover - fallback for builds without an eigen-solver
        vector = torch.ones(matrix.shape[1], dtype=matrix.dtype)
        for _ in range(iterations):
            vector = matrix @ vector
            norm = vector.abs().max()
            if float(norm) == 0.0:
                return 0.0
            vector = vector / norm
        return float((matrix @ vector).abs().max() / vector.abs().max())


def perturbation_history(kernel, tau, ref, perm, inv, steps=300, every=60, n=8, seed=5,
                         amplitude=1e-3, streamer="reference", **rates):
    """L2 norm of the density fluctuation of a random perturbation about rest, over time.

    The conserved box mean of the perturbation is removed from the norm, so a stable scheme
    shows a decaying fluctuation while an unstable one grows (and eventually overflows).
    """
    gen = torch.Generator().manual_seed(seed)
    rho = 1.0 + amplitude * torch.randn((n, n, n), generator=gen, dtype=ref.dtype)
    zeros = torch.zeros_like(rho)
    f = ref.equilibrium_from_moments(rho, zeros, zeros, zeros)[inv]
    history = []
    for step in range(steps):
        if streamer == "package":
            from tensorlbm.gemm_step import stream_

            f = stream_(kernel(f, tau, **rates))
        else:
            f = ref.stream(kernel(f, tau, **rates)[perm])[inv]
        if (step + 1) % every == 0:
            delta = f.sum(0) - 1.0
            delta = delta - delta.mean()
            history.append(float(delta.norm()))
    return {
        "history": history,
        "finite": all(math.isfinite(h) for h in history),
        "steps": steps,
        "every": every,
        "tau": float(tau),
        "streamer": streamer,
    }


# -- evidence ---------------------------------------------------------------- #


def _sha256(path: Path) -> str:
    if not path.exists():
        return "missing"
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _git_commit() -> str:
    try:
        return subprocess.run(
            ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
    except Exception:  # pragma: no cover - evidence metadata only
        return "unknown"


def build_evidence(
    seeds=(11, 23, 37),
    shape=(8, 8, 8),
    tau=0.9,
    steps=20,
    injection_grid=(1e-9, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2),
) -> dict:
    """Run every comparison and return a JSON-serialisable evidence dictionary."""
    from tensorlbm.collision_d3q19_advanced import (
        collide_cumulant_d3q19 as advanced_cumulant,
    )
    from tensorlbm.cumulant import collide_cumulant_d3q19 as production_cumulant
    from tensorlbm.gemm_collision import collide_cumulant_gemm

    ref = CumulantReference()
    perm, inv = package_permutation()
    weight = make_objective_weight(seeds[0], shape)

    arm_configs = {
        "default": {"omega_b": 1.0, "omega_even": 1.0},
        "rates": {"omega_b": 0.8, "omega_even": 0.7},
        "smagorinsky": {"omega_b": 1.0, "omega_even": 1.0, "C_s": 0.1},
    }

    # 1. reference versus production (single step and rollout)
    reference_chain = _bind_reference(ref, perm, inv)
    step_chain = _bind_production_step()
    kernel_chain = _bind_production_kernel(ref, perm, inv)
    equivalence = {}
    for seed in seeds:
        f0_pkg = make_state(seed, shape, ref=ref)[inv]
        for arm, rates in arm_configs.items():
            key = f"seed{seed}:{arm}"
            equivalence[key] = {
                "single_step": single_step_vjp(
                    lambda f, t, _r=rates: production_cumulant(f, t, **_r),
                    f0_pkg,
                    tau,
                    weight,
                    ref,
                    perm,
                    inv,
                    rates=rates,
                ),
                "rollout": compare_chains(
                    step_chain, reference_chain, f0_pkg, tau, steps, weight, **rates
                ),
            }

    # 2. detection power: defect in the helper the production kernel calls
    f0_pkg = make_state(seeds[0], shape, ref=ref)[inv]
    injection = []
    for eps in injection_grid:
        # Both pairs are measured while the defect is live.  The reference chain never calls
        # the patched helper, so it is unaffected by construction.
        with injected_equilibrium_defect(eps):
            identity = compare_chains(step_chain, kernel_chain, f0_pkg, tau, steps, weight)
            independent = compare_chains(step_chain, reference_chain, f0_pkg, tau, steps, weight)
        injection.append({"eps": eps, "identity_pair": identity, "independent_pair": independent})

    # 3. adjudication of the second operator pair
    twins = {}
    for name, kernel in (
        ("gemm_collision.collide_cumulant_gemm", collide_cumulant_gemm),
        ("collision_d3q19_advanced.collide_cumulant_d3q19", advanced_cumulant),
    ):
        twins[name] = {
            "single_step": single_step_vjp(kernel, f0_pkg, tau, weight, ref, perm, inv),
            "stress_property": stress_property_deviation(
                lambda f, t, _k=kernel: _k(f, t),
                tau,
                seeds[0],
                ref,
                perm,
                inv,
            ),
        }
    with torch.no_grad():
        a = collide_cumulant_gemm(f0_pkg, tau)
        b = advanced_cumulant(f0_pkg, tau)
    twins["twin_pair_bitwise_equal"] = bool(torch.equal(a, b))
    production_property = stress_property_deviation(
        lambda f, t: production_cumulant(f, t),
        tau,
        seeds[0],
        ref,
        perm,
        inv,
        omega_b=1.0,
    )

    # 4. physical consequence: mode-wise stress relaxation matrix
    relaxation = {
        "production": relaxation_matrix(
            lambda f, t: production_cumulant(f, t), tau, ref, perm, inv, omega_b=1.0
        ),
        "reference": relaxation_matrix(
            lambda f, t: ref.collide(f[perm], t)[inv], tau, ref, perm, inv, omega_b=1.0
        ),
        # The twin has no bulk parameter; the comparison target is the BGK-like zeta = nu.
        "twin": relaxation_matrix(
            lambda f, t: collide_cumulant_gemm(f, t), tau, ref, perm, inv, omega_b=1.0 / tau
        ),
    }

    # 4b. tau dependence of the twin deviation (normalised by the ideal entry 1 - omega)
    sweep = []
    for t in (0.55, 0.6, 0.8, 0.9, 1.2):
        matrix = relaxation_matrix(
            lambda f, tt: collide_cumulant_gemm(f, tt), t, ref, perm, inv, omega_b=1.0 / t
        )["matrix"]
        ideal = 1.0 - 1.0 / t
        sweep.append(
            {
                "tau": t,
                "xx_xx_over_ideal": matrix[0][0] / ideal,
                "xx_yy_over_ideal": matrix[0][1] / ideal,
                "trace_over_ideal": sum(matrix[a][b] for a in range(3) for b in range(3)) / 3.0 / ideal,
                "deviatoric_over_ideal": (matrix[0][0] - matrix[0][1]) / ideal,
                "shear_over_ideal": matrix[3][3] / ideal,
            }
        )

    # 5. linear amplification and time-domain growth
    tau_grid = (0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.9, 1.0, 1.2, 1.5)
    stability = {
        "production": [
            linear_amplification(lambda f, t, **r: production_cumulant(f, t, **r), t, ref, perm, inv)
            for t in tau_grid
        ],
        "twin": [
            linear_amplification(lambda f, t, **r: collide_cumulant_gemm(f, t), t, ref, perm, inv)
            for t in tau_grid
        ],
    }
    growth = {
        "production": perturbation_history(
            lambda f, t, **r: production_cumulant(f, t, **r), 0.7, ref, perm, inv
        ),
        "twin_reference_streamer": perturbation_history(
            lambda f, t, **r: collide_cumulant_gemm(f, t), 0.7, ref, perm, inv
        ),
        "twin_package_streamer": perturbation_history(
            lambda f, t, **r: collide_cumulant_gemm(f, t),
            0.7,
            ref,
            perm,
            inv,
            streamer="package",
        ),
    }

    return {
        "task_key": "theme-adapp-1231-1750-57",
        "source": {
            "commit": _git_commit(),
            "tool_sha256": _sha256(Path(__file__).resolve()),
            "test_sha256": _sha256(
                REPO_ROOT / "tests/test_theme_adapp_1231_1750_57_cumulant_reference.py"
            ),
        },
        "config": {
            "seeds": list(seeds),
            "shape": list(shape),
            "tau": tau,
            "steps": steps,
            "dtype": "float64",
            "injection_grid": list(injection_grid),
            "arm_configs": {k: {kk: float(vv) for kk, vv in v.items()} for k, v in arm_configs.items()},
            "objective": "L = sum(W * f_T) + 0.5 * sum(f_T^2)",
        },
        "equivalence": equivalence,
        "injection": injection,
        "twins": twins,
        "production_stress_property": production_property,
        "relaxation": relaxation,
        "relaxation_tau_sweep": sweep,
        "stability": stability,
        "growth": growth,
        "tau_grid": list(tau_grid),
    }



def write_readme(evidence: dict, path: Path) -> None:
    """Render the evidence README from the evidence dictionary (no hand-copied numbers)."""
    eq = evidence["equivalence"]
    single_fwd = max(v["single_step"]["forward_rel_l2"] for v in eq.values())
    single_gf = max(v["single_step"]["grad_f0_rel_l2"] for v in eq.values())
    single_gt = max(v["single_step"]["grad_tau_rel"] for v in eq.values())
    roll_fwd = max(v["rollout"]["forward_rel_l2_max"] for v in eq.values())
    roll_gf = max(v["rollout"]["grad_f0_rel_l2"] for v in eq.values())
    roll_gt = max(v["rollout"]["grad_tau_rel"] for v in eq.values())
    cfg = evidence["config"]
    twin = evidence["twins"]["gemm_collision.collide_cumulant_gemm"]
    relax = evidence["relaxation"]
    lines = []
    add = lines.append
    add("# Independent reference for the D3Q19 second-order Hermite (cumulant) collision")
    add("")
    add(f"Task key: `{evidence['task_key']}`.  Generated by "
        f"`tools/theme_adapp_1231_1750_57_cumulant_reference.py` from "
        f"`reference_adjudication.json` (source commit `{evidence['source']['commit'][:12]}`); "
        "every number below is read from that file.")
    add("")
    add("## 1. What this replaces")
    add("")
    add("The cumulant arm of the merged GEMM-versus-eager gradient evidence compares two chains "
        "that resolve the same collision-kernel object, so it is an identity for defects of that "
        "kernel (finding F1 of the audit in `docs/evidence/adapp_1231_1521_12/`).  The reference "
        "here is a second implementation built from the defining equations, with its own "
        "direction set, weights, equilibrium and dense 19x19 matrices; it imports nothing from "
        "the package.  A finite-difference check cannot play this role: it only shows that the "
        "backward is consistent with the same forward code.")
    add("")
    add("## 2. Production kernel versus the reference")
    add("")
    add(f"Grid {cfg['shape'][0]}x{cfg['shape'][1]}x{cfg['shape'][2]}, float64, tau = {cfg['tau']}, "
        f"{cfg['steps']} rollout steps, seeds {cfg['seeds']}, arms "
        f"{sorted(cfg['arm_configs'])}; objective {cfg['objective']}.")
    add("")
    add("| quantity | maximum over seeds and arms | predeclared gate |")
    add("|---|---|---|")
    add(f"| single-step forward relative L2 | {single_fwd:.3e} | <= 1e-12 |")
    add(f"| single-step dL/df0 relative L2 | {single_gf:.3e} | <= 1e-6 |")
    add(f"| single-step dL/dtau relative | {single_gt:.3e} | <= 1e-6 |")
    add(f"| rollout forward relative L2 (max over steps) | {roll_fwd:.3e} | <= 1e-12 |")
    add(f"| rollout dL/df0 relative L2 | {roll_gf:.3e} | <= 1e-6 |")
    add(f"| rollout dL/dtau relative | {roll_gt:.3e} | <= 1e-6 |")
    add("")
    add(f"Defining second-order stress relaxation (Pi_out = Pi_eq + (1 - omega) Pi_neq on a pure "
        f"second-order state, deviation relative to the relaxation increment): production kernel "
        f"{evidence['production_stress_property']['max_rel_deviation']:.3e}, reference "
        f"{relax['reference']['max_abs_deviation_from_ideal']:.3e}; gate <= 1e-9.")
    add("")
    add("## 3. Detection power")
    add("")
    add("A relative defect `eps` is injected into the equilibrium helper the production kernel "
        "calls.  The identity pair (production step chain versus production kernel with the "
        "reference streamer) and the independent pair (production step chain versus reference "
        "chain) are both measured while the defect is live.")
    add("")
    add("| eps | identity: forward | identity: dL/df0 | identity: dL/dtau | independent: forward | "
        "independent: dL/df0 | independent: dL/dtau |")
    add("|---|---|---|---|---|---|---|")
    for row in evidence["injection"]:
        i, d = row["identity_pair"], row["independent_pair"]
        add(f"| {row['eps']:.0e} | {i['forward_rel_l2_max']:.2e} | {i['grad_f0_rel_l2']:.2e} | "
            f"{i['grad_tau_rel']:.2e} | {d['forward_rel_l2_max']:.2e} | {d['grad_f0_rel_l2']:.2e} | "
            f"{d['grad_tau_rel']:.2e} |")
    add("")
    add("The identity pair stays at zero for every rung: both of its chains call the patched "
        "helper.  The independent pair turns red from the smallest rung on.")
    add("")
    add("## 4. The second pair of operators")
    add("")
    add("`gemm_collision.collide_cumulant_gemm` and `collision_d3q19_advanced."
        "collide_cumulant_d3q19` are bitwise equal to each other "
        f"(`twin_pair_bitwise_equal = {evidence['twins']['twin_pair_bitwise_equal']}`), which is "
        "why every existing test that compares them detects nothing.  They are not the "
        "production cumulant operator:")
    add("")
    add("| quantity | value |")
    add("|---|---|")
    add(f"| forward relative L2 versus the reference | {twin['single_step']['forward_rel_l2']:.3e} |")
    add(f"| dL/df0 relative L2 versus the reference | {twin['single_step']['grad_f0_rel_l2']:.3e} |")
    add(f"| dL/dtau relative versus the reference | {twin['single_step']['grad_tau_rel']:.3e} |")
    comp = twin["stress_property"]["per_component"]
    add(f"| normal-stress relaxation deviation (xx / yy / zz) | {comp['xx']:.3f} / {comp['yy']:.3f} / "
        f"{comp['zz']:.3f} |")
    add(f"| shear relaxation deviation (xy / xz / yz) | {comp['xy']:.2e} / {comp['xz']:.2e} / "
        f"{comp['yz']:.2e} |")
    add("")
    add("Deviations are relative to the relaxation increment |1 - omega| max|Pi_neq|.  The "
        "mode-wise relaxation matrix (exact, no time stepping) at tau = "
        f"{cfg['tau']} reads:")
    add("")
    add("| outgoing \\ incoming | xx | yy | zz | xy | xz | yz |")
    add("|---|---|---|---|---|---|---|")
    for name, row in zip(COMPONENT_NAMES, relax["twin"]["matrix"], strict=True):
        add(f"| {name} | " + " | ".join(f"{v:+.4f}" for v in row) + " |")
    add("")
    add(f"Ideal entries are {1.0 - 1.0 / cfg['tau']:+.4f} on the diagonal and zero elsewhere.  "
        f"Effective shear viscosity {relax['twin']['nu_effective']:.6f} (target "
        f"{relax['twin']['nu_target']:.6f}); effective bulk viscosity "
        f"{relax['twin']['zeta_effective']:.6f} (BGK-like target "
        f"{relax['twin']['zeta_target']:.6f}).  Normalised by the ideal entry (1 - omega), the "
        "twin entries do not depend on tau:")
    add("")
    add("| tau | xx<-xx | xx<-yy | trace | deviatoric | shear |")
    add("|---|---|---|---|---|---|")
    for row in evidence["relaxation_tau_sweep"]:
        add(f"| {row['tau']:.2f} | {row['xx_xx_over_ideal']:+.4f} | {row['xx_yy_over_ideal']:+.4f} | "
            f"{row['trace_over_ideal']:+.4f} | {row['deviatoric_over_ideal']:+.4f} | "
            f"{row['shear_over_ideal']:+.4f} |")
    add("")
    add("## 5. Linear stability")
    add("")
    add("Largest amplification factor of the linearised collide-then-stream map about rest, over "
        "all wavevectors of an 8x8x8 periodic box:")
    add("")
    add("| tau | production kernel | GEMM-form cumulant | most amplified mode (twin) |")
    add("|---|---|---|---|")
    for a, b in zip(evidence["stability"]["production"], evidence["stability"]["twin"], strict=True):
        add(f"| {a['tau']:.2f} | {a['max_amplification']:.9f} | {b['max_amplification']:.6f} | "
            f"{b['argmax_mode']} |")
    add("")
    add("A scheme is linearly stable when the factor is at most one.  The unit value of the "
        "production kernel is the conserved zero-wavevector mode.  The twin amplifies the "
        "zone-corner (checkerboard) mode for tau below about 0.72.")
    add("")
    add("Time domain, tau = 0.70, L2 norm of the density fluctuation of a random perturbation "
        "(box mean removed) every 60 steps:")
    add("")
    add("| chain | finite | history |")
    add("|---|---|---|")
    for name, row in evidence["growth"].items():
        add(f"| {name} | {row['finite']} | " + " ".join(f"{h:.2e}" for h in row["history"]) + " |")
    add("")
    add("## 6. Scope and limits")
    add("")
    add("* `omega_odd` is not part of the reference: the production kernel accepts it and does "
        "not use it (documented as inert by the step function).")
    add("* The WALE (`C_w`) and Vreman (`C_v`) closures are not reimplemented.")
    add("* The Smagorinsky arm uses a plain square root; at an exactly vanishing stress norm the "
        "production kernel substitutes a zero subgradient.")
    add("* The reference divides by the density without a floor; test states have density near "
        "one.")
    add("* The adjudication of the second operator pair states deviations; whether they are a "
        "defect or an intended variant is left to an independent verification task.  No solver "
        "code was changed.")
    add("")
    add("## 7. Reproduction")
    add("")
    add("```")
    add("PYTHONPATH=$PWD/src python3 tools/theme_adapp_1231_1750_57_cumulant_reference.py \\")
    add("    --out docs/evidence/adapp_1231_1750_57/reference_adjudication.json \\")
    add("    --readme docs/evidence/adapp_1231_1750_57/README.md")
    add("PYTHONPATH=$PWD/src python3 -m pytest \\")
    add("    tests/test_theme_adapp_1231_1750_57_cumulant_reference.py -q")
    add("```")
    add("")
    path.write_text("\n".join(lines), encoding="utf-8")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--readme", type=Path, default=None)
    parser.add_argument("--steps", type=int, default=20)
    args = parser.parse_args(argv)
    evidence = build_evidence(steps=args.steps)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(evidence, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"wrote {args.out}")
    if args.readme is not None:
        write_readme(evidence, args.readme)
        print(f"wrote {args.readme}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
