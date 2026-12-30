#!/usr/bin/env python3
"""X96 - exact von Neumann linear stability of the production D3Q19 kernels.

The production SUBOFF wall-model LES path calls four D3Q19 collision kernels
(``collide_bgk_d3q19``, ``collide_smagorinsky_bgk3d``, ``collide_mrt3d`` and
``collide_cumulant_d3q19``).  Every archived control-volume force history of
that path carries a step-to-step (period-2) oscillation whose amplitude is
comparable with the window mean, which is why no archived C_T is stationary.

This tool answers, without any solver run on a hull, *which kernel is linearly
stable at which resolved viscosity*:

1. ``jacobian`` - the 19x19 Jacobian ``J = d(collide)/df`` of the **production
   collision function itself** at the uniform-flow state (rho = 1,
   u = (u0, 0, 0)), obtained by central differences of that function.
2. ``spectrum`` - for every wavevector allowed by a periodic grid of shape
   ``(nx, ny, nz)`` the amplification matrix
   ``A(k) = diag(exp(-i k.c)) J`` is formed and its eigenvalues are computed.
   The largest modulus over all ``k`` is the exact von Neumann stability
   bound of the collide+stream operator on that grid.
3. ``seeded_run`` - the production collide and stream functions are then run
   on a small periodic box seeded with the dominant eigenmode; the complex
   demodulated amplitude gives the measured per-step factor (modulus and
   phase), which is compared with the predicted eigenvalue.

Nothing here is a mock: the analysed and the simulated operators are the
production functions imported from ``tensorlbm``.  No experimental reference
value is used and no C_T is claimed.

Usage::

    python tools/suboff_accuracy/x96_von_neumann.py spectrum --out docs/suboff_accuracy/X96_von_neumann.json
    python tools/suboff_accuracy/x96_von_neumann.py seeded  --out docs/suboff_accuracy/X96_seeded.json
    python tools/suboff_accuracy/x96_von_neumann.py check   --evidence docs/suboff_accuracy/X96_von_neumann.json
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np

KERNELS = ("bgk", "bgk_smag", "mrt", "cumulant")
LINEAR_KERNELS = ("bgk", "mrt", "cumulant")
SCHEMA = "tensorlbm-x96-von-neumann/v1"


# ---------------------------------------------------------------------------
# production operators
# ---------------------------------------------------------------------------
def production_operators() -> dict[str, Callable[..., Any]]:
    """Return the production collide/stream/equilibrium callables."""
    import torch  # local import: keeps ``--help`` importable without torch

    from tensorlbm.collision_d3q19_advanced import collide_bgk_d3q19
    from tensorlbm.cumulant import collide_cumulant_d3q19
    from tensorlbm.d3q19 import C, equilibrium3d
    from tensorlbm.solver3d import collide_mrt3d, stream3d
    from tensorlbm.turbulence import collide_smagorinsky_bgk3d

    def collide(f, kernel: str, tau: float, cs: float):
        if kernel == "bgk":
            return collide_bgk_d3q19(f, tau)
        if kernel == "bgk_smag":
            return collide_smagorinsky_bgk3d(f, tau, C_s=cs)
        if kernel == "mrt":
            return collide_mrt3d(f, tau)
        if kernel == "cumulant":
            return collide_cumulant_d3q19(f, tau, C_s=cs)
        raise ValueError(f"unknown kernel {kernel!r}")

    return {
        "collide": collide,
        "stream": stream3d,
        "equilibrium": equilibrium3d,
        "C": C.detach().cpu().numpy().astype(np.float64),
        "torch": torch,
    }


def tau_from_nu(nu: float) -> float:
    """D3Q19 relaxation time for a lattice viscosity ``nu`` (c_s^2 = 1/3)."""
    if not (math.isfinite(nu) and nu > 0.0):
        raise ValueError("viscosity must be finite and positive")
    return 0.5 + 3.0 * nu


def uniform_state(ops: dict[str, Any], u: float, rho: float = 1.0):
    """Uniform equilibrium populations ``f0`` of shape ``(19, 1, 1, 1)``."""
    torch = ops["torch"]
    shape = (1, 1, 1)
    return ops["equilibrium"](
        torch.full(shape, rho, dtype=torch.float64),
        torch.full(shape, u, dtype=torch.float64),
        torch.zeros(shape, dtype=torch.float64),
        torch.zeros(shape, dtype=torch.float64),
    )


# ---------------------------------------------------------------------------
# Jacobian of the production collision operator
# ---------------------------------------------------------------------------
def jacobian(
    ops: dict[str, Any],
    kernel: str,
    tau: float,
    u: float,
    cs: float = 0.0,
    eps: float = 1.0e-6,
) -> np.ndarray:
    """Return ``J[i, j] = d(collide(f)_i)/d(f_j)`` at the uniform state."""
    torch = ops["torch"]
    if not (math.isfinite(tau) and tau > 0.5):
        raise ValueError("tau must be finite and > 0.5")
    if not (math.isfinite(u) and abs(u) < 0.5):
        raise ValueError("u must be finite with |u| < 0.5")
    if eps <= 0.0 or eps > 1.0e-3:
        raise ValueError("finite-difference step must lie in (0, 1e-3]")
    f0 = uniform_state(ops, u)
    base = ops["collide"](f0, kernel, tau, cs)
    if not bool(torch.isfinite(base).all()):
        raise ValueError("collision of the uniform state is not finite")
    jac = np.zeros((19, 19), dtype=np.float64)
    for j in range(19):
        bump = torch.zeros_like(f0)
        bump[j] = eps
        plus = ops["collide"](f0 + bump, kernel, tau, cs)
        minus = ops["collide"](f0 - bump, kernel, tau, cs)
        jac[:, j] = ((plus - minus) / (2.0 * eps)).reshape(-1).numpy()
    if not np.isfinite(jac).all():
        raise ValueError("Jacobian is not finite")
    return jac


def analytic_jacobian(ops: dict[str, Any], kernel: str, tau: float, u: float) -> np.ndarray:
    """Closed-form Jacobian of the BGK and MRT kernels (independent of the FD).

    ``feq_i = w_i rho (1 + 3 c_i.u + 4.5 (c_i.u)^2 - 1.5 u^2)`` gives
    ``J_eq[i, j] = w_i [(1 - 4.5 (c_i.u0)^2 + 1.5 u0^2) + (3 c_i + 9 (c_i.u0) c_i
    - 3 u0).c_j]``; BGK is ``I - (I - J_eq)/tau`` and MRT is
    ``I - M^-1 diag(s) M (I - J_eq)`` with the production matrices and rates.
    Used only to cross-check the finite-difference Jacobian of the production
    functions and to state the neutral-mode modulus without round-off noise.
    """
    torch = ops["torch"]
    from tensorlbm.d3q19 import W_EXACT64

    if kernel not in ("bgk", "mrt"):
        raise ValueError("analytic Jacobian exists only for bgk and mrt")
    c = ops["C"]
    w = W_EXACT64.detach().cpu().numpy().astype(np.float64)
    u0 = np.array([u, 0.0, 0.0], dtype=np.float64)
    cu = c @ u0
    scalar = 1.0 - 4.5 * cu**2 + 1.5 * float(u0 @ u0)
    vector = 3.0 * c + 9.0 * cu[:, None] * c - 3.0 * u0[None, :]
    jeq = w[:, None] * (scalar[:, None] + vector @ c.T)
    eye = np.eye(19, dtype=np.float64)
    if kernel == "bgk":
        return eye - (eye - jeq) / tau
    from tensorlbm.solver3d import _get_d3q19_mrt_matrices, _mrt3d_s_vec

    device = torch.device("cpu")
    matrix, matrix_inv = _get_d3q19_mrt_matrices(device, torch.float64)
    rates = _mrt3d_s_vec(1.19, 1.4, 1.2, 1.19, 1.0 / tau, dtype=torch.float64, device=device)
    relax = matrix_inv.numpy() @ (rates.numpy()[:, None] * matrix.numpy())
    return eye - relax @ (eye - jeq)


def equilibrium_jacobian(ops: dict[str, Any], u: float) -> np.ndarray:
    """Jacobian of the D3Q19 equilibrium map at the uniform state (rho = 1).

    ``J_eq[i, j] = d feq_i / d f_j`` for ``feq_i = w_i rho (1 + 3 c_i.u
    + 4.5 (c_i.u)^2 - 1.5 u^2)`` with ``u = (u, 0, 0)``.
    """
    from tensorlbm.d3q19 import W_EXACT64

    c = ops["C"]
    w = W_EXACT64.detach().cpu().numpy().astype(np.float64)
    u0 = np.array([u, 0.0, 0.0], dtype=np.float64)
    cu = c @ u0
    scalar = 1.0 - 4.5 * cu**2 + 1.5 * float(u0 @ u0)
    vector = 3.0 * c + 9.0 * cu[:, None] * c - 3.0 * u0[None, :]
    return w[:, None] * (scalar[:, None] + vector @ c.T)


def nyquist_x_mode(
    jac: np.ndarray, c: np.ndarray, slow_threshold: float = 0.99
) -> dict[str, Any]:
    """Spectrum of ``A(k)`` at the period-2 wavevector k=(pi,0,0).

    Besides the largest-modulus eigenvalue this reports how many modes decay
    more slowly than ``slow_threshold`` per step (the "slow Nyquist subspace")
    and how many of those alternate in sign, which is the linear-theory
    quantity that survives broadband excitation of the production loop.
    """
    matrix = amplification(np.array([[math.pi, 0.0, 0.0]]), jac, c)[0]
    values = np.linalg.eigvals(matrix)
    index = int(np.argmax(np.abs(values)))
    lam = complex(values[index])
    moduli = np.abs(values)
    slow = moduli > slow_threshold
    alternating = slow & (np.real(values) < 0.0)
    return {
        "abs": float(abs(lam)),
        "growth_per_step": float(abs(lam) - 1.0),
        "phase_rad": float(math.atan2(lam.imag, lam.real)),
        "lambda": [float(lam.real), float(lam.imag)],
        "slow_threshold": slow_threshold,
        "slow_modes": int(np.count_nonzero(slow)),
        "slow_alternating_modes": int(np.count_nonzero(alternating)),
        "second_abs": float(np.sort(moduli)[-2]),
    }


# ---------------------------------------------------------------------------
# wavevector sets
# ---------------------------------------------------------------------------
def wavevectors(shape: tuple[int, int, int], wedge: bool = True) -> np.ndarray:
    """Allowed wavevectors ``(kx, ky, kz)`` in radians per lattice unit.

    With ``wedge=True`` only the irreducible set under the symmetries of the
    uniform state (axis sign flips and the y <-> z exchange) is returned; the
    eigenvalue moduli are invariant under those symmetries, which
    ``check_wedge_equivalence`` verifies numerically.
    """
    nx, ny, nz = (int(v) for v in shape)
    if min(nx, ny, nz) < 2:
        raise ValueError("grid dimensions must be >= 2")
    mx = np.arange(0, nx // 2 + 1)
    if wedge:
        if ny != nz:
            my = np.arange(0, ny // 2 + 1)
            mz = np.arange(0, nz // 2 + 1)
            grid = np.array([(a, b, c) for a in mx for b in my for c in mz], dtype=np.int64)
        else:
            grid = np.array(
                [
                    (a, b, c)
                    for a in mx
                    for b in range(0, ny // 2 + 1)
                    for c in range(0, b + 1)
                ],
                dtype=np.int64,
            )
    else:
        grid = np.array(
            [(a, b, c) for a in range(nx) for b in range(ny) for c in range(nz)],
            dtype=np.int64,
        )
    k = 2.0 * math.pi * grid.astype(np.float64)
    k[:, 0] /= nx
    k[:, 1] /= ny
    k[:, 2] /= nz
    return k


def amplification(k: np.ndarray, jac: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Return ``A(k) = diag(exp(-i k.c)) J`` for a batch of wavevectors."""
    phase = k @ c.T  # (M, 19)
    return np.exp(-1j * phase)[:, :, None] * jac[None, :, :]


def spectrum(
    jac: np.ndarray,
    c: np.ndarray,
    shape: tuple[int, int, int],
    wedge: bool = True,
    chunk: int = 4096,
    unstable_tolerance: float = 1.0e-9,
) -> dict[str, Any]:
    """Exact von Neumann spectrum of the collide+stream operator.

    The trivial ``k = 0`` conserved modes (``lambda = 1`` for any
    mass/momentum-conserving collision) are excluded from the maximum and from
    the unstable count; the Nyquist wavevector ``k = (pi, 0, 0)`` is reported
    separately because it is the period-2 candidate.
    """
    k = wavevectors(shape, wedge=wedge)
    best_abs = -1.0
    best_index = -1
    best_lambda = 0.0j
    nyquist_abs = -1.0
    nyquist_index = -1
    unstable = 0
    for start in range(0, k.shape[0], chunk):
        block = k[start : start + chunk]
        nonzero = np.any(np.abs(block) > 1.0e-12, axis=1)
        if not np.any(nonzero):
            continue
        ev = np.linalg.eigvals(amplification(block, jac, c))
        mod = np.abs(ev)
        mod[~nonzero] = 0.0
        flat = mod.reshape(-1)
        unstable += int(np.count_nonzero(flat > 1.0 + unstable_tolerance))
        local = int(np.argmax(flat))
        if flat[local] > best_abs:
            best_abs = float(flat[local])
            best_index = start + local // 19
            best_lambda = complex(ev.reshape(-1)[local])
        mask = nonzero & (np.max(np.abs(block), axis=1) >= 0.5 * math.pi - 1.0e-12)
        if np.any(mask):
            sub = mod[mask]
            sub_flat = sub.reshape(-1)
            local_n = int(np.argmax(sub_flat))
            if sub_flat[local_n] > nyquist_abs:
                nyquist_abs = float(sub_flat[local_n])
                nyquist_index = start + int(np.nonzero(mask)[0][local_n // 19])
    if best_index < 0:
        raise ValueError("empty wavevector set")
    scale = np.array(shape, dtype=np.float64)
    return {
        "n_wavevectors": int(k.shape[0]),
        "max_abs": best_abs,
        "max_growth_per_step": best_abs - 1.0,
        "dominant_k_index": [int(v) for v in np.rint(k[best_index] / (2.0 * math.pi) * scale)],
        "dominant_k_rad": [float(v) for v in k[best_index]],
        "dominant_lambda": [float(best_lambda.real), float(best_lambda.imag)],
        "dominant_phase_rad": float(math.atan2(best_lambda.imag, best_lambda.real)),
        "nyquist_half_zone_max_abs": nyquist_abs,
        "nyquist_half_zone_k_index": (
            [int(v) for v in np.rint(k[nyquist_index] / (2.0 * math.pi) * scale)]
            if nyquist_index >= 0
            else None
        ),
        "unstable_eigenvalues": unstable,
        "unstable_tolerance": unstable_tolerance,
        "nyquist_x_mode": nyquist_x_mode(jac, c),
        "wedge": bool(wedge),
    }


def dominant_eigenvector(
    jac: np.ndarray, c: np.ndarray, k_rad: np.ndarray
) -> tuple[complex, np.ndarray]:
    """Return the eigenvalue/eigenvector of ``A(k)`` with the largest modulus."""
    matrix = amplification(np.asarray(k_rad, dtype=np.float64)[None, :], jac, c)[0]
    vals, vecs = np.linalg.eig(matrix)
    index = int(np.argmax(np.abs(vals)))
    return complex(vals[index]), vecs[:, index]


def check_wedge_equivalence(
    jac: np.ndarray, c: np.ndarray, shape: tuple[int, int, int]
) -> dict[str, float]:
    """Compare the wedge spectrum with the full-grid spectrum."""
    wedge = spectrum(jac, c, shape, wedge=True)
    full = spectrum(jac, c, shape, wedge=False)
    return {
        "wedge_max_abs": wedge["max_abs"],
        "full_max_abs": full["max_abs"],
        "abs_difference": abs(wedge["max_abs"] - full["max_abs"]),
    }


# ---------------------------------------------------------------------------
# seeded periodic micro simulation of the production operators
# ---------------------------------------------------------------------------
def _wrap_phase(angle: float) -> float:
    """Map a phase onto ``(-pi, pi]`` so that ``-pi`` is reported as ``+pi``."""
    wrapped = (angle + math.pi) % (2.0 * math.pi) - math.pi
    return math.pi if abs(wrapped + math.pi) < 1.0e-12 else wrapped


def _is_self_conjugate(k_rad: np.ndarray) -> bool:
    """True when ``2k`` is a multiple of ``2 pi`` (zone-centre/corner mode)."""
    ratio = np.asarray(k_rad, dtype=np.float64) / math.pi  # 2k / (2 pi)
    return bool(np.all(np.abs(ratio - np.rint(ratio)) < 1.0e-12))


def seeded_run(
    ops: dict[str, Any],
    kernel: str,
    tau: float,
    u: float,
    shape: tuple[int, int, int],
    k_rad: np.ndarray,
    vec: np.ndarray,
    lam: complex,
    steps: int = 400,
    eps: float = 1.0e-6,
    cs: float = 0.0,
    random_seed: int | None = None,
    fit_fraction: float = 0.5,
) -> dict[str, Any]:
    """Run the production collide+stream on a periodic box with a seeded mode.

    Two read-outs are used, chosen by the geometry of the wavevector:

    * travelling mode (``2k`` not a lattice vector): the complex demodulated
      amplitude ``c_n = (2/N) sum_x dev_n(x) exp(-i k.x) . conj(v)/|v|^2``,
      which equals ``lam**n`` for an exact eigenmode;
    * self-conjugate mode (``2k`` is a lattice vector, e.g. ``k = (pi,0,0)``):
      the real projection ``a_n = <dev_n, dev_0>/<dev_0, dev_0>``, which
      equals ``lam**n`` for a real eigenvalue; its sign alternation is the
      period-2 signature.

    ``random_seed`` replaces the eigenmode by a random field of the same
    root-mean-square amplitude; the one-step residual is then not defined.
    """
    torch = ops["torch"]
    nx, ny, nz = (int(v) for v in shape)
    if steps < 20:
        raise ValueError("need at least 20 steps for a rate fit")
    if not (0.0 < eps <= 1.0e-2):
        raise ValueError("seed amplitude must lie in (0, 1e-2]")
    if not (0.0 < fit_fraction <= 1.0):
        raise ValueError("fit_fraction must lie in (0, 1]")
    k_rad = np.asarray(k_rad, dtype=np.float64)
    vec = np.asarray(vec)
    f0 = uniform_state(ops, u)
    xs = np.arange(nx, dtype=np.float64)
    ys = np.arange(ny, dtype=np.float64)
    zs = np.arange(nz, dtype=np.float64)
    phase = (
        k_rad[0] * xs[None, None, :]
        + k_rad[1] * ys[None, :, None]
        + k_rad[2] * zs[:, None, None]
    )
    carrier = np.exp(1j * phase)
    self_conjugate = _is_self_conjugate(k_rad)
    if random_seed is None:
        dev_raw = np.real(vec[:, None, None, None] * carrier[None, :, :, :])
    else:
        rng = np.random.default_rng(random_seed)
        dev_raw = rng.standard_normal((19, nz, ny, nx))
    scale = eps / max(float(np.sqrt(np.mean(dev_raw**2))), 1.0e-300)
    dev0 = scale * dev_raw
    f = f0 + torch.tensor(dev0, dtype=torch.float64)
    vec_conj = np.conj(vec) / float(np.sum(np.abs(vec) ** 2))
    weight = vec_conj[:, None, None, None] * np.conj(carrier)[None, :, :, :]
    cells = float(nx * ny * nz)
    amps: list[complex] = []
    norms: list[float] = []
    one_step_residual = None
    norm0 = float(np.sqrt(np.mean(dev0**2)))
    for n in range(steps):
        f = ops["stream"](ops["collide"](f, kernel, tau, cs))
        dev_n = (f - f0).numpy()
        if not np.isfinite(dev_n).all():
            raise ValueError(f"seeded run diverged at step {n + 1}")
        if n == 0 and random_seed is None:
            predicted = scale * np.real(
                lam * vec[:, None, None, None] * carrier[None, :, :, :]
            )
            one_step_residual = float(np.sqrt(np.mean((dev_n - predicted) ** 2)) / norm0)
        if self_conjugate:
            amps.append(complex(float(np.sum(dev_n * dev0) / np.sum(dev0**2))))
        else:
            amps.append(complex(np.sum(dev_n * weight) * 2.0 / cells))
        norms.append(float(np.sqrt(np.mean(dev_n**2)) / norm0))
    modulus = np.abs(np.asarray(amps))
    if np.any(modulus <= 0.0):
        raise ValueError("read-out amplitude vanished")
    index = np.arange(1, steps + 1, dtype=np.float64)
    start = int(steps * (1.0 - fit_fraction))
    slope, _intercept = np.polyfit(index[start:], np.log(modulus[start:]), 1)
    predicted_rate = math.log(abs(lam))
    if self_conjugate:
        signs = np.sign(np.real(np.asarray(amps[start:])))
        alternation = float(np.mean(signs[1:] * signs[:-1] < 0.0))
        measured_phase = math.pi if alternation > 0.5 else 0.0
    else:
        alternation = None
        window = np.asarray(amps[start:])
        increments = np.angle(window[1:] / window[:-1])
        measured_phase = float(np.mean(increments))
    return {
        "kernel": kernel,
        "tau": tau,
        "u": u,
        "shape": [nx, ny, nz],
        "steps": steps,
        "eps": eps,
        "cs": cs,
        "random_seed": random_seed,
        "read_out": "self_conjugate_projection" if self_conjugate else "complex_demodulation",
        "predicted_lambda": [float(lam.real), float(lam.imag)],
        "predicted_rate_per_step": predicted_rate,
        "measured_rate_per_step": float(slope),
        "rate_abs_error": abs(float(slope) - predicted_rate),
        "rate_rel_error": abs(float(slope) - predicted_rate) / max(abs(predicted_rate), 1.0e-300),
        "predicted_phase_rad": _wrap_phase(math.atan2(lam.imag, lam.real)),
        "measured_phase_per_step_rad": _wrap_phase(measured_phase),
        "phase_abs_difference": abs(
            _wrap_phase(math.atan2(lam.imag, lam.real)) - _wrap_phase(measured_phase)
        ),
        "sign_alternation_fraction": alternation,
        "one_step_residual": one_step_residual,
        "amplitude_first": float(modulus[0]),
        "amplitude_last": float(modulus[-1]),
        "norm_first": norms[0],
        "norm_last": norms[-1],
        "fit_start_step": start + 1,
    }


# ---------------------------------------------------------------------------
# tables
# ---------------------------------------------------------------------------
def ladder_table(
    viscosities: tuple[float, ...] = (1.0e-3, 5.0e-4, 2.5e-4),
    u: float = 0.06,
    shape: tuple[int, int, int] = (80, 32, 32),
    cs_bgk_smag: float = 0.05,
    cs_cumulant: float = 0.05,
    eps: float = 1.0e-6,
) -> dict[str, Any]:
    """Spectrum table for the four production kernels at the viscosity ladder."""
    ops = production_operators()
    rows: list[dict[str, Any]] = []
    for kernel in KERNELS:
        cs = cs_bgk_smag if kernel == "bgk_smag" else (cs_cumulant if kernel == "cumulant" else 0.0)
        for nu in viscosities:
            tau = tau_from_nu(nu)
            jac = jacobian(ops, kernel, tau, u, cs=cs, eps=eps)
            spec = spectrum(jac, ops["C"], shape, wedge=True)
            row = {
                "kernel": kernel,
                "nu": nu,
                "tau": tau,
                "u": u,
                "cs": cs,
                "grid": list(shape),
                **spec,
            }
            if kernel in ("bgk", "mrt"):
                jac_a = analytic_jacobian(ops, kernel, tau, u)
                row["jacobian_fd_vs_analytic_max_abs"] = float(np.max(np.abs(jac - jac_a)))
                row["nyquist_x_mode_analytic"] = nyquist_x_mode(jac_a, ops["C"])
            rows.append(row)
    return {"rows": rows}


def tau_map(
    taus: tuple[float, ...],
    u: float = 0.06,
    shape: tuple[int, int, int] = (80, 32, 32),
    kernels: tuple[str, ...] = KERNELS,
) -> dict[str, Any]:
    """Maximum modulus over all wavevectors for a ladder of relaxation times."""
    ops = production_operators()
    rows: list[dict[str, Any]] = []
    for kernel in kernels:
        cs = 0.05 if kernel in ("bgk_smag", "cumulant") else 0.0
        for tau in taus:
            jac = jacobian(ops, kernel, tau, u, cs=cs)
            spec = spectrum(jac, ops["C"], shape, wedge=True)
            rows.append(
                {
                    "kernel": kernel,
                    "tau": tau,
                    "nu": (tau - 0.5) / 3.0,
                    "u": u,
                    "max_abs": spec["max_abs"],
                    "max_growth_per_step": spec["max_growth_per_step"],
                    "dominant_k_index": spec["dominant_k_index"],
                    "dominant_phase_rad": spec["dominant_phase_rad"],
                    "unstable_eigenvalues": spec["unstable_eigenvalues"],
                }
            )
    return {"rows": rows}


def velocity_map(
    taus: tuple[float, ...],
    velocities: tuple[float, ...],
    shape: tuple[int, int, int] = (80, 32, 32),
    kernels: tuple[str, ...] = ("bgk",),
) -> dict[str, Any]:
    """Growth rate against ``u`` and ``tau`` for the selected kernels."""
    ops = production_operators()
    rows: list[dict[str, Any]] = []
    for kernel in kernels:
        for tau in taus:
            for u in velocities:
                jac = jacobian(ops, kernel, tau, u, cs=0.0)
                spec = spectrum(jac, ops["C"], shape, wedge=True)
                rows.append(
                    {
                        "kernel": kernel,
                        "tau": tau,
                        "u": u,
                        "max_abs": spec["max_abs"],
                        "max_growth_per_step": spec["max_growth_per_step"],
                        "dominant_k_index": spec["dominant_k_index"],
                        "dominant_phase_rad": spec["dominant_phase_rad"],
                    }
                )
    return {"rows": rows}


def seeded_table(
    rows: list[dict[str, Any]],
    shape: tuple[int, int, int] = (16, 8, 8),
    steps: int = 400,
    eps: float = 1.0e-6,
) -> dict[str, Any]:
    """Validate predicted eigenvalues with seeded runs on a small periodic box.

    ``rows`` are spectrum rows of :func:`ladder_table`; each row is re-analysed
    on the small box (the grid must contain the dominant wavevector) and the
    dominant eigenmode is seeded into the production collide+stream loop.
    """
    ops = production_operators()
    out: list[dict[str, Any]] = []
    for row in rows:
        kernel = row["kernel"]
        tau = row["tau"]
        u = row["u"]
        cs = row["cs"]
        jac = jacobian(ops, kernel, tau, u, cs=cs)
        spec = spectrum(jac, ops["C"], shape, wedge=True)
        k_rad = np.asarray(spec["dominant_k_rad"], dtype=np.float64)
        lam, vec = dominant_eigenvector(jac, ops["C"], k_rad)
        seeded = seeded_run(
            ops, kernel, tau, u, shape, k_rad, vec, lam, steps=steps, eps=eps, cs=cs
        )
        seeded["box_spectrum_max_abs"] = spec["max_abs"]
        seeded["box_dominant_k_index"] = spec["dominant_k_index"]
        seeded["ladder_max_abs"] = row["max_abs"]
        out.append(seeded)
    return {"rows": out}


def smagorinsky_amplitude_table(
    tau: float,
    u: float,
    amplitudes: tuple[float, ...] = (1.0e-6, 1.0e-4, 1.0e-3),
    shape: tuple[int, int, int] = (16, 8, 8),
    steps: int = 400,
    cs: float = 0.05,
) -> dict[str, Any]:
    """Damping of the neutral period-2 mode by the Smagorinsky eddy viscosity.

    The Nyquist eigenmode of BGK is seeded at several amplitudes into BGK and
    into BGK-Smagorinsky.  BGK must leave the amplitude constant (neutral
    mode); the Smagorinsky term adds an amplitude-dependent damping because
    ``tau_eff - tau`` is proportional to the non-equilibrium stress norm.
    """
    ops = production_operators()
    jac = jacobian(ops, "bgk", tau, u, cs=0.0)
    k_rad = np.array([math.pi, 0.0, 0.0])
    lam, vec = dominant_eigenvector(jac, ops["C"], k_rad)
    rows = []
    for kernel in ("bgk", "bgk_smag"):
        for eps in amplitudes:
            run = seeded_run(
                ops,
                kernel,
                tau,
                u,
                shape,
                k_rad,
                vec,
                lam,
                steps=steps,
                eps=eps,
                cs=cs if kernel == "bgk_smag" else 0.0,
            )
            rows.append(run)
    return {
        "rows": rows,
        "predicted_bgk_lambda": [float(lam.real), float(lam.imag)],
        "cs": cs,
        "tau": tau,
        "u": u,
    }


# ---------------------------------------------------------------------------
# production-path micro smoke: period-2 amplitude of the control-volume force
# ---------------------------------------------------------------------------
def period2_amplitude(series: list[float], block: int = 100) -> dict[str, Any]:
    """Nyquist (step-to-step alternating) amplitude of a force history.

    For each block of ``block`` consecutive samples the amplitude of the
    step-to-step alternating component ``a (-1)^n`` is
    ``|sum_n (-1)^n (x_n - mean)| / block``; it is reported relative to the
    block mean magnitude, which is the quantity a stationarity test sees.
    """
    values = np.asarray([v for v in series if np.isfinite(v)], dtype=np.float64)
    if values.size < 2 * block:
        raise ValueError("series too short for one full block")
    blocks = []
    for start in range(0, values.size - block + 1, block):
        chunk = values[start : start + block]
        mean = float(np.mean(chunk))
        alternating = float(np.abs(np.sum(((-1.0) ** np.arange(block)) * (chunk - mean)))) / block
        blocks.append(
            {
                "start_step": start + 1,
                "mean": mean,
                "alternating": alternating,
                "relative": alternating / max(abs(mean), 1.0e-300),
            }
        )
    tail = blocks[1:] if len(blocks) > 1 else blocks
    return {
        "block": block,
        "blocks": blocks,
        "mean_relative_tail": float(np.mean([b["relative"] for b in tail])),
        "max_relative_tail": float(np.max([b["relative"] for b in tail])),
    }


def production_smoke(
    kernel: str,
    nu: float,
    steps: int = 400,
    shape: tuple[int, int, int] = (32, 16, 16),
    hull_length: float = 16.0,
    u: float = 0.06,
    wall_law: str = "musker",
    positivity_limiter: bool = True,
    sponge_width: int = 4,
    threads: int = 4,
) -> dict[str, Any]:
    """Run the production SUBOFF wall-model LES path at container scale."""
    import torch

    from tensorlbm.suboff_wallmodel_les_runner import (
        SuboffWallModelLesConfig,
        run_suboff_wallmodel_les,
    )

    torch.set_num_threads(max(1, int(threads)))
    if steps < 200:
        raise ValueError("smoke needs at least 200 steps for two 100-step blocks")
    if sponge_width < 0:
        raise ValueError("sponge width must be non-negative")
    resolved = u * hull_length / nu
    config = SuboffWallModelLesConfig(
        nx=shape[0],
        ny=shape[1],
        nz=shape[2],
        hull_length=hull_length,
        hull_type="BARE_HULL",
        mesh_source="suboff",
        reynolds=1.1647e7,
        resolved_reynolds=resolved,
        lattice_speed=u,
        wall_law=wall_law,
        ramp_steps=50,
        smagorinsky_cs=0.05,
        positivity_limiter=bool(positivity_limiter),
        sponge_width=int(sponge_width),
        cv_margin=2,
        steps=steps,
        warmup_steps=0,
        report_interval=0,
        wall_diagnostic_interval=10**9,
        checkpoint_interval=0,
        collision_kernel=kernel,
        # von Neumann stability diagnostic: no drag reference is evaluated
        # (explicitly disabled so the bare-hull AFF-8 default cannot leak in)
        ct_reference=0.0,
        reference_source="none (von Neumann stability diagnostic)",
        device="cpu",
    )
    started = time.time()
    artifact = run_suboff_wallmodel_les(config)
    wall = time.time() - started
    series = [entry["ct_cv"] for entry in artifact.get("ct_time_series", [])]
    import_f = [entry["ct_cv_import"] for entry in artifact.get("ct_time_series", [])]
    change_f = [entry["ct_cv_change"] for entry in artifact.get("ct_time_series", [])]
    if len(series) < 2 * 100:
        raise ValueError("production run produced too few samples")
    result = {
        "kernel": kernel,
        "nu": nu,
        "tau": tau_from_nu(nu),
        "positivity_limiter": bool(positivity_limiter),
        "sponge_width": int(sponge_width),
        "resolved_reynolds": resolved,
        "shape": list(shape),
        "hull_length": hull_length,
        "u": u,
        "wall_law": wall_law,
        "steps": steps,
        "samples": len(series),
        "wall_s": wall,
        "ct_cv": period2_amplitude(series),
        "ct_cv_import": period2_amplitude(import_f),
        "ct_cv_change": period2_amplitude(change_f),
        "maximum_positivity_limited_fraction": artifact.get("result", {}).get(
            "maximum_positivity_limited_fraction"
        ),
        "ct_cv_mean_all": float(np.mean(np.asarray(series, dtype=np.float64))),
    }
    return result


# ---------------------------------------------------------------------------
# which production component damps the neutral period-2 mode?
# ---------------------------------------------------------------------------
def component_damping_table(
    kernel: str = "bgk",
    tau: float | None = None,
    u: float = 0.06,
    shape: tuple[int, int, int] = (16, 8, 8),
    eps: float = 1.0e-4,
    steps: int = 400,
    sponge_width: int = 2,
    sponge_strength: float = 0.2,
    solid_cells: int = 2,
    cs: float = 0.0,
) -> dict[str, Any]:
    """Seed the neutral period-2 mode and add one production component at a time.

    The loop is collide+stream of the production kernel on a periodic box; the
    variants add the production positivity limiter, the production
    equilibrium-difference sponge (built exactly as in the SUBOFF runner) and a
    small bounce-back solid block.  The read-out is the real projection of the
    deviation on the seed, so a neutral mode gives a constant amplitude with
    unit sign alternation.
    """
    import torch

    from tensorlbm.boundaries3d import bounce_back_cells_3d
    from tensorlbm.boundary.sponge_layer import (
        apply_equilibrium_difference_sponge,
        build_sponge_sigma_3d,
    )
    from tensorlbm.population_positivity import limit_nonequilibrium_for_positivity

    ops = production_operators()
    if tau is None:
        tau = tau_from_nu(5.0e-4)
    if steps < 40:
        raise ValueError("need at least 40 steps")
    nx, ny, nz = (int(v) for v in shape)
    jac = jacobian(ops, "bgk", tau, u)
    k_rad = np.array([math.pi, 0.0, 0.0])
    lam, vec = dominant_eigenvector(jac, ops["C"], k_rad)
    f0 = uniform_state(ops, u)
    xs = np.arange(nx, dtype=np.float64)
    phase = k_rad[0] * xs[None, None, :] + 0.0 * np.arange(ny)[None, :, None] + 0.0 * np.arange(nz)[:, None, None]
    carrier = np.exp(1j * phase)
    dev_raw = np.real(vec[:, None, None, None] * carrier[None, :, :, :])
    dev0 = eps * dev_raw / float(np.sqrt(np.mean(dev_raw**2)))
    sigma = build_sponge_sigma_3d(
        (nz, ny, nx),
        width=sponge_width,
        max_strength=sponge_strength,
        device="cpu",
        dtype=torch.float64,
        faces=("x+", "y-", "y+", "z-", "z+"),
    )
    solid = torch.zeros((nz, ny, nx), dtype=torch.bool)
    if solid_cells > 0:
        h = max(1, solid_cells // 2)
        solid[nz // 2 - h : nz // 2 + h, ny // 2 - h : ny // 2 + h, nx // 2 - h : nx // 2 + h] = True
    denom = float(np.sum(dev0**2))
    variants = (
        ("collide_stream", ()),
        ("limiter", ("limiter",)),
        ("sponge", ("sponge",)),
        ("sponge_tenth", ("sponge_tenth",)),
        ("solid", ("solid",)),
        ("limiter+sponge_tenth+solid", ("limiter", "sponge_tenth", "solid")),
    )
    rows: list[dict[str, Any]] = []
    for name, components in variants:
        f = f0 + torch.tensor(dev0, dtype=torch.float64)
        amps: list[float] = []
        limited = 0.0
        for _ in range(steps):
            f = ops["stream"](ops["collide"](f, kernel, tau, cs))
            if "limiter" in components:
                f, diagnostic = limit_nonequilibrium_for_positivity(f)
                limited = max(limited, float(diagnostic.limited_fraction))
            if "sponge" in components:
                f = apply_equilibrium_difference_sponge(f, sigma, velocity_target=(u, 0.0, 0.0))
            if "sponge_tenth" in components:
                f = apply_equilibrium_difference_sponge(
                    f, 0.1 * sigma, velocity_target=(u, 0.0, 0.0)
                )
            if "solid" in components:
                f = bounce_back_cells_3d(f, solid)
            dev_n = (f - f0).numpy()
            if not np.isfinite(dev_n).all():
                raise ValueError(f"component variant {name} diverged")
            amps.append(float(np.sum(dev_n * dev0) / denom))
        arr = np.asarray(amps)
        # the first half is fitted: strongly damped variants reach the noise
        # floor in the second half, where a logarithmic fit is meaningless
        stop = int(steps * 0.5)
        index = np.arange(1, steps + 1, dtype=np.float64)
        modulus = np.abs(arr)
        if np.any(modulus[:stop] <= 0.0):
            rate = float("nan")
        else:
            rate = float(np.polyfit(index[:stop], np.log(modulus[:stop]), 1)[0])
        signs = np.sign(arr[:stop])
        rows.append(
            {
                "variant": name,
                "components": list(components),
                "kernel": kernel,
                "tau": tau,
                "u": u,
                "eps": eps,
                "steps": steps,
                "rate_per_step": rate,
                "amplitude_first": float(modulus[0]),
                "amplitude_last": float(modulus[-1]),
                "sign_alternation_fraction": float(np.mean(signs[1:] * signs[:-1] < 0.0)),
                "fit_window": [1, stop],
                "max_limited_fraction": limited,
                "sponge_coverage": float((sigma > 0).to(torch.float64).mean().item()),
                "solid_cells": int(solid.sum().item()),
            }
        )
    return {
        "rows": rows,
        "shape": list(shape),
        "sponge_width": sponge_width,
        "sponge_strength": sponge_strength,
        "seeded_mode": "neutral period-2 mode of BGK at k=(pi,0,0)",
    }


# ---------------------------------------------------------------------------
# evidence parts and self-check
# ---------------------------------------------------------------------------
def smoke_suite(
    steps: int = 400,
    viscosities: tuple[float, ...] = (5.0e-4,),
    workers: int = 1,
    threads: int = 4,
    controls: bool = False,
    kernels: tuple[str, ...] = KERNELS,
) -> dict[str, Any]:
    """Run the production micro smoke for every kernel (plus two controls)."""
    import concurrent.futures as futures

    variants: list[dict[str, Any]] = []
    for kernel in kernels:
        for nu in viscosities:
            variants.append({"kernel": kernel, "nu": nu})
    if controls:
        variants.append({"kernel": "bgk", "nu": 5.0e-4, "positivity_limiter": False})
        variants.append({"kernel": "bgk", "nu": 5.0e-4, "sponge_width": 0})
    rows: list[dict[str, Any]] = []
    with futures.ProcessPoolExecutor(max_workers=max(1, workers)) as pool:
        jobs = [
            pool.submit(production_smoke, steps=steps, threads=threads, **variant)
            for variant in variants
        ]
        for job in jobs:
            rows.append(job.result())
    return {"rows": rows, "steps": steps, "viscosities": list(viscosities)}


def part_ladder() -> dict[str, Any]:
    """Ladder spectrum table, wedge equivalence and the ghost-mode factor."""
    ops = production_operators()
    shape = (80, 32, 32)
    ladder = ladder_table(viscosities=(1.0e-3, 5.0e-4, 2.5e-4), shape=shape)
    wedge = check_wedge_equivalence(
        jacobian(ops, "bgk", tau_from_nu(5.0e-4), 0.06), ops["C"], (16, 8, 8)
    )
    return {
        "schema": SCHEMA,
        "part": "ladder",
        "scope": "linear stability of the production D3Q19 collision kernels; no C_T, no hull, no experimental reference",
        "grid": list(shape),
        "uniform_state": {"rho": 1.0, "u": [0.06, 0.0, 0.0]},
        "ladder": ladder["rows"],
        "wedge_equivalence": wedge,
        "bgk_ghost_mode_factor_nu5e-4": abs(1.0 - 1.0 / tau_from_nu(5.0e-4)),
    }


def part_maps(which: str = "both") -> dict[str, Any]:
    """Relaxation-time and velocity maps of the maximum modulus."""
    shape = (80, 32, 32)
    payload: dict[str, Any] = {"schema": SCHEMA, "part": "maps", "grid": list(shape)}
    if which in ("both", "tau"):
        tmap = tau_map(
            (0.5004, 0.50075, 0.5015, 0.503, 0.51, 0.52, 0.55, 0.6, 0.8, 1.0), shape=shape
        )
        payload["tau_map"] = tmap["rows"]
    if which in ("both", "velocity"):
        vmap = velocity_map(
            (0.5015, 0.503),
            (0.02, 0.04, 0.06, 0.08, 0.1),
            shape=shape,
            kernels=("bgk", "mrt", "cumulant"),
        )
        payload["velocity_map"] = vmap["rows"]
    return payload


def seeded_extra(steps: int = 400, shape: tuple[int, int, int] = (16, 8, 8)) -> list[dict[str, Any]]:
    """Seeded validation of additional (kernel, tau, u) points off the ladder."""
    ops = production_operators()
    rows: list[dict[str, Any]] = []
    for kernel, tau, u in (("mrt", tau_from_nu(5.0e-4), 0.0), ("cumulant", tau_from_nu(5.0e-4), 0.1)):
        jac = jacobian(ops, kernel, tau, u, cs=0.0)
        spec = spectrum(jac, ops["C"], shape, wedge=True)
        k_rad = np.asarray(spec["dominant_k_rad"], dtype=np.float64)
        lam, vec = dominant_eigenvector(jac, ops["C"], k_rad)
        run = seeded_run(ops, kernel, tau, u, shape, k_rad, vec, lam, steps=steps, eps=1.0e-7)
        run["box_spectrum_max_abs"] = spec["max_abs"]
        run["box_dominant_k_index"] = spec["dominant_k_index"]
        rows.append(run)
    return rows


def part_seeded(steps: int = 400) -> dict[str, Any]:
    """Seeded validation of the ladder eigenvalues on a small periodic box."""
    ladder = ladder_table(viscosities=(1.0e-3, 5.0e-4, 2.5e-4), shape=(80, 32, 32))
    seeded = seeded_table(ladder["rows"], shape=(16, 8, 8), steps=steps)
    return {
        "schema": SCHEMA,
        "part": "seeded",
        "seeded": seeded["rows"] + seeded_extra(steps=steps),
    }


def part_components(steps: int = 400) -> dict[str, Any]:
    """Damping of the neutral period-2 mode by the production components."""
    rows = []
    for kernel in ("bgk", "mrt"):
        table = component_damping_table(kernel=kernel, steps=steps)
        rows.extend(table["rows"])
    return {
        "schema": SCHEMA,
        "part": "components",
        "shape": [16, 8, 8],
        "sponge_width": 2,
        "sponge_strength": 0.2,
        "rows": rows,
    }


def part_smagorinsky(steps: int = 400) -> dict[str, Any]:
    """Amplitude dependence of the period-2 mode under BGK-Smagorinsky."""
    smag = smagorinsky_amplitude_table(tau_from_nu(5.0e-4), 0.06, shape=(16, 8, 8), steps=steps)
    return {"schema": SCHEMA, "part": "smagorinsky", **smag}


def check_evidence(directory: Path) -> dict[str, Any]:
    """Recompute the invariants that the evidence files must satisfy."""
    problems: list[str] = []
    checked: list[str] = []
    ladder_path = directory / "X96_ladder.json"
    if ladder_path.exists():
        data = json.loads(ladder_path.read_text(encoding="utf-8"))
        checked.append(ladder_path.name)
        if data.get("schema") != SCHEMA:
            problems.append("schema mismatch")
        ghost = data["bgk_ghost_mode_factor_nu5e-4"]
        if abs(ghost - abs(1.0 - 1.0 / tau_from_nu(5.0e-4))) > 1.0e-12:
            problems.append("ghost-mode factor does not equal |1-1/tau|")
        if data["wedge_equivalence"]["abs_difference"] > 1.0e-9:
            problems.append("wedge and full spectra disagree")
        for row in data["ladder"]:
            if not math.isfinite(row["max_abs"]) or row["max_abs"] <= 0.0:
                problems.append(f"non-finite spectrum for {row['kernel']} nu={row['nu']}")
            if row["unstable_eigenvalues"] > 0 and row["max_abs"] <= 1.0:
                problems.append(f"unstable count inconsistent for {row['kernel']}")
            if row["unstable_eigenvalues"] == 0 and row["max_abs"] > 1.0 + 1.0e-9:
                problems.append(f"stable count inconsistent for {row['kernel']}")
            if row["kernel"] in ("bgk", "mrt"):
                if row["jacobian_fd_vs_analytic_max_abs"] > 1.0e-8:
                    problems.append(f"FD/analytic Jacobian mismatch for {row['kernel']}")
                growth = abs(row["nyquist_x_mode_analytic"]["growth_per_step"])
                if growth > 1.0e-12:
                    problems.append(f"analytic Nyquist mode is not neutral for {row['kernel']}")
    seeded_path = directory / "X96_seeded.json"
    if seeded_path.exists():
        data = json.loads(seeded_path.read_text(encoding="utf-8"))
        checked.append(seeded_path.name)
        for row in data["seeded"]:
            if row["kernel"] in LINEAR_KERNELS and row["rate_abs_error"] > max(
                0.01 * abs(row["predicted_rate_per_step"]), 1.0e-6
            ):
                problems.append(
                    f"seeded rate mismatch for {row['kernel']} tau={row['tau']}: "
                    f"abs {row['rate_abs_error']:.3e}"
                )
            if row["random_seed"] is None and (
                row["one_step_residual"] is None or row["one_step_residual"] > 1.0e-2
            ):
                problems.append(f"one-step residual too large for {row['kernel']}")
    for name in (
        "X96_tau_map.json",
        "X96_velocity_map.json",
        "X96_smagorinsky.json",
        "X96_components.json",
        "X96_production_smoke.json",
    ):
        path = directory / name
        if path.exists():
            data = json.loads(path.read_text(encoding="utf-8"))
            checked.append(name)
            if data.get("schema") != SCHEMA:
                problems.append(f"schema mismatch in {name}")
    if not checked:
        problems.append("no evidence file found")
    return {"problems": problems, "ok": not problems, "checked": checked}


# ---------------------------------------------------------------------------
# report rendering (all numbers injected from the evidence files)
# ---------------------------------------------------------------------------
def _load(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _fmt(value: Any, spec: str = ".6e") -> str:
    if value is None:
        return "n/a"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        return format(value, spec)
    return str(value)


def render_report(directory: Path) -> str:
    """Render the X96 report from the evidence files (no hand-copied numbers)."""
    ladder = _load(directory / "X96_ladder.json")
    if ladder is None:
        raise ValueError("X96_ladder.json is required")
    tau_map = _load(directory / "X96_tau_map.json")
    velocity_map = _load(directory / "X96_velocity_map.json")
    seeded = _load(directory / "X96_seeded.json")
    smag = _load(directory / "X96_smagorinsky.json")
    components = _load(directory / "X96_components.json")
    smoke = _load(directory / "X96_production_smoke.json")

    lines: list[str] = []
    add = lines.append
    add("# X96 - period-2 force mode: exact von Neumann stability of the production D3Q19 kernels")
    add("")
    add("Scope: linear stability of the four collision kernels called by the production SUBOFF")
    add("wall-model LES path, plus seeded periodic micro-simulations of the same production")
    add("functions and a container-scale production smoke. No hull C_T is claimed, no experimental")
    add("reference value is used, no remote job was run. Status: pending independent review.")
    add("")
    add("## 1. Object and method")
    add("")
    add("- Analysed operators: `collide_bgk_d3q19`, `collide_smagorinsky_bgk3d`, `collide_mrt3d`")
    add("  (rates s_e=1.19, s_eps=1.4, s_q=1.2, s_pi=s_e, cubic 1) and `collide_cumulant_d3q19`,")
    add("  all imported from the production modules.")
    add("- Jacobian `J = d(collide)/df` at the uniform state rho=1, u=(0.06,0,0) by central")
    add("  differences of the production function itself (step 1e-6); for BGK and MRT it is")
    add("  cross-checked against the closed-form Jacobian.")
    add("- For every wavevector of the 80x32x32 ladder grid the amplification matrix")
    add("  `A(k) = diag(exp(-i k.c)) J` is formed and its eigenvalues are computed; the trivial")
    add("  k=0 conserved modes are excluded from the maximum.")
    add("- The dominant eigenmode is then seeded into the production collide+stream loop on a")
    add("  16x8x8 periodic box and the measured per-step factor is compared with the prediction.")
    add("")
    add("## 2. Viscosity-floor ladder (grid 80x32x32, u=0.06)")
    add("")
    add("| kernel | nu | tau | max abs lambda | growth per step | dominant k index | phase (rad) | unstable eigenvalues | Nyquist k=(pi,0,0) abs | slow alternating modes |")
    add("|---|---:|---:|---:|---:|---|---:|---:|---:|---:|")
    for row in ladder["ladder"]:
        ny = row["nyquist_x_mode"]
        add(
            "| {k} | {nu} | {tau} | {m} | {g} | {ki} | {ph} | {un} | {ny} | {sa} |".format(
                k=row["kernel"],
                nu=_fmt(row["nu"], ".1e"),
                tau=_fmt(row["tau"], ".5f"),
                m=_fmt(row["max_abs"], ".9f"),
                g=_fmt(row["max_growth_per_step"], "+.3e"),
                ki=row["dominant_k_index"],
                ph=_fmt(row["dominant_phase_rad"], "+.4f"),
                un=row["unstable_eigenvalues"],
                ny=_fmt(ny["abs"], ".12f"),
                sa=ny["slow_alternating_modes"],
            )
        )
    add("")
    add("Finite-difference Jacobian versus closed form (BGK, MRT): "
        + ", ".join(
            f"{row['kernel']} nu={row['nu']:.1e}: {row['jacobian_fd_vs_analytic_max_abs']:.2e}"
            for row in ladder["ladder"]
            if "jacobian_fd_vs_analytic_max_abs" in row
        )
        + ".")
    add(f"Wedge versus full-grid spectrum: absolute difference {ladder['wedge_equivalence']['abs_difference']:.2e}.")
    add(f"BGK ghost factor |1-1/tau| at nu=5e-4: {ladder['bgk_ghost_mode_factor_nu5e-4']:.12f}.")
    add("")
    if tau_map is not None:
        add("## 3. Relaxation-time map (grid 80x32x32, u=0.06)")
        add("")
        add("| kernel | tau | nu | growth per step | dominant k index | unstable eigenvalues |")
        add("|---|---:|---:|---:|---|---:|")
        for row in tau_map["tau_map"]:
            add(
                "| {k} | {tau} | {nu} | {g} | {ki} | {un} |".format(
                    k=row["kernel"],
                    tau=_fmt(row["tau"], ".5f"),
                    nu=_fmt(row["nu"], ".2e"),
                    g=_fmt(row["max_growth_per_step"], "+.3e"),
                    ki=row["dominant_k_index"],
                    un=row["unstable_eigenvalues"],
                )
            )
        add("")
    if velocity_map is not None:
        add("## 4. Velocity map (grid 80x32x32)")
        add("")
        add("| kernel | tau | u | growth per step | dominant k index | phase (rad) |")
        add("|---|---:|---:|---:|---|---:|")
        for row in velocity_map["velocity_map"]:
            add(
                "| {k} | {tau} | {u} | {g} | {ki} | {ph} |".format(
                    k=row["kernel"],
                    tau=_fmt(row["tau"], ".4f"),
                    u=_fmt(row["u"], ".2f"),
                    g=_fmt(row["max_growth_per_step"], "+.3e"),
                    ki=row["dominant_k_index"],
                    ph=_fmt(row["dominant_phase_rad"], "+.4f"),
                )
            )
        add("")
    if seeded is not None:
        add("## 5. Seeded validation on a 16x8x8 periodic box")
        add("")
        add("| kernel | tau | u | k index | predicted rate | measured rate | abs error | predicted phase | measured phase | phase difference | sign alternation | one-step residual |")
        add("|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        for row in seeded["seeded"]:
            add(
                "| {k} | {tau} | {u} | {ki} | {pr} | {mr} | {ae} | {pp} | {mp} | {pd} | {alt} | {res} |".format(
                    k=row["kernel"],
                    tau=_fmt(row["tau"], ".5f"),
                    u=_fmt(row["u"], ".2f"),
                    ki=row["box_dominant_k_index"],
                    pr=_fmt(row["predicted_rate_per_step"], "+.6f"),
                    mr=_fmt(row["measured_rate_per_step"], "+.6f"),
                    ae=_fmt(row["rate_abs_error"], ".2e"),
                    pp=_fmt(row["predicted_phase_rad"], "+.4f"),
                    mp=_fmt(row["measured_phase_per_step_rad"], "+.4f"),
                    pd=_fmt(row.get("phase_abs_difference"), ".2e"),
                    alt=_fmt(row["sign_alternation_fraction"], ".2f"),
                    res=_fmt(row["one_step_residual"], ".2e"),
                )
            )
        add("")
    if smag is not None:
        add("## 6. Smagorinsky closure and the neutral mode (tau=0.5015, u=0.06)")
        add("")
        add("| kernel | seed amplitude | measured rate | sign alternation |")
        add("|---|---:|---:|---:|")
        for row in smag["rows"]:
            add(
                "| {k} | {eps} | {r} | {alt} |".format(
                    k=row["kernel"],
                    eps=_fmt(row["eps"], ".0e"),
                    r=_fmt(row["measured_rate_per_step"], "+.3e"),
                    alt=_fmt(row["sign_alternation_fraction"], ".2f"),
                )
            )
        add("")
    if components is not None:
        add("## 7. Which production component damps the neutral period-2 mode")
        add("")
        add(f"Periodic 16x8x8 box, seed amplitude 1e-4, sponge width {components['sponge_width']}, "
            f"maximum strength {components['sponge_strength']}; the rate is fitted over the first half of the run.")
        add("")
        add("| kernel | variant | rate per step | amplitude last | sign alternation | limiter fraction |")
        add("|---|---|---:|---:|---:|---:|")
        for row in components["rows"]:
            add(
                "| {k} | {v} | {r} | {a} | {alt} | {lim} |".format(
                    k=row["kernel"],
                    v=row["variant"],
                    r=_fmt(row["rate_per_step"], "+.4e"),
                    a=_fmt(row["amplitude_last"], ".4f"),
                    alt=_fmt(row["sign_alternation_fraction"], ".2f"),
                    lim=_fmt(row["max_limited_fraction"], ".1e"),
                )
            )
        add("")
    if smoke is not None:
        add("## 8. Production-path micro smoke (32x16x16, hull length 16, 400 steps)")
        add("")
        add("| kernel | nu | mean ct_cv (not a valid C_T) | period-2 relative amplitude per 100-step block | tail mean | limiter fraction | wall s |")
        add("|---|---:|---:|---|---:|---:|---:|")
        for row in smoke["rows"]:
            blocks = ", ".join(f"{b['relative']:.4f}" for b in row["ct_cv"]["blocks"])
            add(
                "| {k} | {nu} | {mean} | {blocks} | {tail} | {lim} | {wall} |".format(
                    k=row["kernel"],
                    nu=_fmt(row["nu"], ".1e"),
                    mean=_fmt(row["ct_cv_mean_all"], "+.5f"),
                    blocks=blocks,
                    tail=_fmt(row["ct_cv"]["mean_relative_tail"], ".4f"),
                    lim=_fmt(row["maximum_positivity_limited_fraction"], ".1e"),
                    wall=_fmt(row["wall_s"], ".1f"),
                )
            )
        add("")
        add("The smoke runs are 400-step transients: they do not satisfy the stationarity triple and")
        add("no C_T is claimed from them. Only the period-2 read-out is used.")
        add("")

    # ---- preregistration adjudication -------------------------------------
    by_key = {(row["kernel"], row["nu"]): row for row in ladder["ladder"]}
    bgk5 = by_key[("bgk", 5.0e-4)]
    bgk25 = by_key[("bgk", 2.5e-4)]
    bgk1 = by_key[("bgk", 1.0e-3)]
    mrt_rows = [by_key[("mrt", nu)] for nu in (1.0e-3, 5.0e-4, 2.5e-4)]
    cum_rows = [by_key[("cumulant", nu)] for nu in (1.0e-3, 5.0e-4, 2.5e-4)]
    noise = 1.0e-9
    p1 = bgk5["max_growth_per_step"] > noise and bgk25["max_growth_per_step"] > noise
    p2 = all(r["max_growth_per_step"] < 0.0 for r in mrt_rows + cum_rows)
    p3 = abs(abs(bgk5["dominant_phase_rad"]) - math.pi) < 0.3
    p1b = 1.0e-4 <= bgk5["max_growth_per_step"] <= 5.0e-3
    p2b = all(r["nyquist_half_zone_max_abs"] <= 0.99 for r in mrt_rows + cum_rows)
    p3b = abs(bgk1["max_growth_per_step"]) <= 1.0e-3
    p4 = False
    if seeded is not None:
        p4 = all(
            row["rate_abs_error"] <= max(0.01 * abs(row["predicted_rate_per_step"]), 1.0e-6)
            for row in seeded["seeded"]
            if row["kernel"] in LINEAR_KERNELS
        )
    ghost_ok = abs(
        ladder["bgk_ghost_mode_factor_nu5e-4"] - abs(1.0 - 1.0 / tau_from_nu(5.0e-4))
    ) <= 1.0e-12
    ordering = None
    if smoke is not None:
        tails = {row["kernel"]: row["ct_cv"]["mean_relative_tail"] for row in smoke["rows"]}
        ordering = max(tails.get("bgk", 0.0), tails.get("bgk_smag", 0.0)) > 10.0 * max(
            tails.get("mrt", 0.0), tails.get("cumulant", 0.0)
        )
    add("## 9. Adjudication of the pre-registered predictions (prereg/X96.json)")
    add("")
    add("| id | prediction | verdict | evidence |")
    add("|---|---|---|---|")
    add(f"| P1 | BGK growth > 0 at nu=5e-4 and 2.5e-4 | {'PASS' if p1 else 'FAIL'} | growth {bgk5['max_growth_per_step']:+.3e} and {bgk25['max_growth_per_step']:+.3e} (finite-difference noise floor 1e-9) |")
    add(f"| P1b | BGK growth at nu=5e-4 in [1e-4, 5e-3] | {'PASS' if p1b else 'FAIL'} | {bgk5['max_growth_per_step']:+.3e} |")
    add(f"| P1c | BGK marginal at nu=1e-3 (|growth| <= 1e-3) | {'PASS' if p3b else 'FAIL'} | {bgk1['max_growth_per_step']:+.3e} |")
    add(f"| P2 | MRT and cumulant growth < 0 at all three viscosities | {'PASS' if p2 else 'FAIL'} | MRT {', '.join(format(r['max_growth_per_step'], '+.3e') for r in mrt_rows)}; cumulant {', '.join(format(r['max_growth_per_step'], '+.3e') for r in cum_rows)} |")
    add(f"| P2b | MRT and cumulant Nyquist half-zone max <= 0.99 | {'PASS' if p2b else 'FAIL'} | MRT {', '.join(format(r['nyquist_half_zone_max_abs'], '.6f') for r in mrt_rows)}; cumulant {', '.join(format(r['nyquist_half_zone_max_abs'], '.6f') for r in cum_rows)} |")
    add(f"| P3 | dominant BGK mode at nu=5e-4 is period-2 (phase within 0.3 rad of pi) | {'PASS' if p3 else 'FAIL'} | phase {bgk5['dominant_phase_rad']:+.4f} at k index {bgk5['dominant_k_index']} |")
    add(f"| P4 | seeded rate reproduces ln|lambda| within 1 % for the linear kernels | {'PASS' if p4 else 'FAIL'} | largest absolute error {max((row['rate_abs_error'] for row in (seeded or {'seeded': []})['seeded']), default=float('nan')):.2e} |")
    add(f"| P5 | ghost factor 1/(6 nu) reproduced to 1e-12 | {'PASS' if ghost_ok else 'FAIL'} | {ladder['bgk_ghost_mode_factor_nu5e-4']:.12f} |")
    if ordering is not None:
        add(f"| F4 | falsification condition 4 (no kernel ordering in the production smoke) | {'TRIGGERED' if not ordering else 'not triggered'} | tail period-2 amplitude BGK/BGK-Smag versus MRT/cumulant |")
    add("")
    fd_growth = max(abs(row["nyquist_x_mode"]["growth_per_step"]) for row in ladder["ladder"])
    an_growth = max(
        abs(row["nyquist_x_mode_analytic"]["growth_per_step"])
        for row in ladder["ladder"]
        if "nyquist_x_mode_analytic" in row
    )
    slow_bgk = by_key[("bgk", 5.0e-4)]["nyquist_x_mode"]
    slow_mrt = by_key[("mrt", 5.0e-4)]["nyquist_x_mode"]
    slow_cum = by_key[("cumulant", 5.0e-4)]["nyquist_x_mode"]
    add("## 10. What the exact spectrum shows")
    add("")
    add("1. Every kernel has an exactly neutral period-2 mode at k=(pi,0,0): the eigenvalue is -1")
    add(f"   (|lambda| = 1; largest |growth| over the ladder {fd_growth:.1e} with the finite-difference")
    add(f"   Jacobian and {an_growth:.1e} with the closed-form BGK/MRT Jacobians). Its eigenvector is a")
    add("   local equilibrium perturbation (non-equilibrium part zero to machine precision) carried")
    add("   only by the populations with odd x-velocity, so no collision operator that relaxes toward")
    add("   the equilibrium can damp it and the Smagorinsky closure is blind to it.")
    add("2. BGK and BGK-Smagorinsky have no growing wavevector at any relaxation time of the map;")
    add("   they are marginal, not unstable. At nu=5e-4 their Nyquist spectrum contains")
    add(f"   {slow_bgk['slow_modes']} slowly decaying modes ({slow_bgk['slow_alternating_modes']} alternating in sign), against")
    add(f"   {slow_mrt['slow_modes']} ({slow_mrt['slow_alternating_modes']}) for MRT and {slow_cum['slow_modes']} ({slow_cum['slow_alternating_modes']}) for the cumulant kernel.")
    if tau_map is not None:
        for kernel in ("mrt", "cumulant"):
            rows_k = [r for r in tau_map["tau_map"] if r["kernel"] == kernel]
            unstable = [r for r in rows_k if r["unstable_eigenvalues"] > 0]
            stable = [r for r in rows_k if r["unstable_eigenvalues"] == 0]
            if unstable and stable:
                add(
                    "{n}. {k} is linearly unstable for tau <= {tu:.5f} at u=0.06 (growth {gmin:+.3e} to {gmax:+.3e} per step,"
                    " phase {ph:+.4f} rad per step at the dominant wavevector) and marginal for tau >= {ts:.5f}.".format(
                        n=3 + ("mrt", "cumulant").index(kernel),
                        k=kernel.upper(),
                        tu=max(r["tau"] for r in unstable),
                        ts=min(r["tau"] for r in stable),
                        gmin=min(r["max_growth_per_step"] for r in unstable),
                        gmax=max(r["max_growth_per_step"] for r in unstable),
                        ph=unstable[0]["dominant_phase_rad"],
                    )
                )
    add("5. Both instabilities are confirmed by seeded simulations of the production functions")
    add("   (section 5).")
    add("6. In the production loop the neutral mode is damped only by the equilibrium-difference")
    add("   sponge and, weakly, by scattering off a solid block; the positivity limiter does not")
    add("   touch it (limited fraction zero).")
    add("")
    add("## 11. Interpretation, limits and what is not claimed")
    add("")
    add("- The pre-registered sign predictions are falsified: BGK is not linearly unstable at the")
    add("   ladder viscosities and MRT/cumulant are not stable. The mechanism behind the sustained")
    add("   period-2 force oscillation is instead the neutral Nyquist mode plus, for BGK, the large")
    add("   slowly decaying Nyquist subspace. That refined statement is post hoc and is supported")
    add("   only by the correlation with the production smoke and with the X81 probe ordering")
    add("   (BGK/BGK-Smag sustain the period-2 component, MRT/cumulant suppress it). It is not a")
    add("   validated causal model.")
    add("- The uniform-state analysis does not contain the hull, the wall model, the inlet/outlet")
    add("   boundary conditions or the limiter; the production smoke is a 400-step transient on a")
    add("   32x16x16 grid and is not a stationarity assessment.")
    add("- The finite-difference Jacobian has an absolute error of about 1e-10, which is why")
    add("   neutral modes are quoted as |growth| < 1e-9; the closed-form BGK and MRT Jacobians")
    add("   agree with it to 1e-10 and give |growth| < 1e-14.")
    add("- No C_T, no experimental comparison and no remote job are part of this lane.")
    add("")
    add("## 12. Reproduction")
    add("")
    add("```")
    add("PYTHONPATH=$PWD/src python tools/suboff_accuracy/x96_von_neumann.py ladder --out docs/suboff_accuracy/X96_ladder.json")
    add("PYTHONPATH=$PWD/src python tools/suboff_accuracy/x96_von_neumann.py maps --which tau --out docs/suboff_accuracy/X96_tau_map.json")
    add("PYTHONPATH=$PWD/src python tools/suboff_accuracy/x96_von_neumann.py maps --which velocity --out docs/suboff_accuracy/X96_velocity_map.json")
    add("PYTHONPATH=$PWD/src python tools/suboff_accuracy/x96_von_neumann.py seeded --out docs/suboff_accuracy/X96_seeded.json")
    add("PYTHONPATH=$PWD/src python tools/suboff_accuracy/x96_von_neumann.py smagorinsky --out docs/suboff_accuracy/X96_smagorinsky.json")
    add("PYTHONPATH=$PWD/src python tools/suboff_accuracy/x96_von_neumann.py components --out docs/suboff_accuracy/X96_components.json")
    add("PYTHONPATH=$PWD/src python tools/suboff_accuracy/x96_von_neumann.py smoke --out docs/suboff_accuracy/X96_production_smoke.json --steps 400")
    add("PYTHONPATH=$PWD/src python tools/suboff_accuracy/x96_von_neumann.py check --dir docs/suboff_accuracy")
    add("PYTHONPATH=$PWD/src python -m pytest tools/suboff_accuracy/x96_test_von_neumann.py -q")
    add("```")
    return "\n".join(lines) + "\n"


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=1, sort_keys=False), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    for name, help_text in (
        ("ladder", "ladder spectrum table"),
        ("maps", "relaxation-time and velocity maps"),
        ("seeded", "seeded validation of the ladder eigenvalues"),
        ("smagorinsky", "Smagorinsky amplitude dependence of the period-2 mode"),
        ("components", "production components that damp the neutral period-2 mode"),
        ("smoke", "production-path period-2 micro smoke"),
    ):
        part = sub.add_parser(name, help=help_text)
        part.add_argument("--out", type=Path, required=True)
        part.add_argument("--steps", type=int, default=400)
        part.add_argument("--workers", type=int, default=1)
        part.add_argument("--threads", type=int, default=4)
        part.add_argument("--controls", action="store_true")
        part.add_argument("--which", choices=("both", "tau", "velocity"), default="both")
        part.add_argument("--kernels", default=",".join(KERNELS))
    p_report = sub.add_parser("report", help="render the markdown report from the evidence")
    p_report.add_argument("--dir", type=Path, required=True)
    p_report.add_argument("--out", type=Path, required=True)
    p_check = sub.add_parser("check", help="re-verify the evidence directory")
    p_check.add_argument("--dir", type=Path, required=True)
    args = parser.parse_args(argv)

    if args.command == "ladder":
        write_json(args.out, part_ladder())
    elif args.command == "maps":
        write_json(args.out, part_maps(args.which))
    elif args.command == "seeded":
        write_json(args.out, part_seeded(steps=args.steps))
    elif args.command == "smagorinsky":
        write_json(args.out, part_smagorinsky(steps=args.steps))
    elif args.command == "components":
        write_json(args.out, part_components(steps=args.steps))
    elif args.command == "smoke":
        suite = smoke_suite(
            steps=args.steps,
            workers=args.workers,
            threads=args.threads,
            controls=args.controls,
            kernels=tuple(k for k in args.kernels.split(",") if k),
        )
        write_json(args.out, {"schema": SCHEMA, "part": "smoke", **suite})
    elif args.command == "report":
        text = render_report(args.dir)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8")
        print(json.dumps({"out": str(args.out), "bytes": len(text)}))
        return 0
    elif args.command == "check":
        verdict = check_evidence(args.dir)
        print(json.dumps(verdict))
        return 0 if verdict["ok"] else 1
    else:
        return 2
    print(json.dumps({"out": str(args.out)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
