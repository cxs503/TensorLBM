"""Independent numpy reference for the SCMP (single-component multiphase)
pseudopotential model with a *pluggable* forcing axis (Guo / EDM / velocity
shift), using the corrected-sign Carnahan-Starling EOS.

Scope
-----
This module is **Arm A** of the cross validation ``XVAL-LBM-PLUGGABLE-
SCMP-FORCING-GUO-EDM-SHIFT``.  It is a clean numpy (float64) transcription of
the published discrete equations:

* D2Q9 equilibrium ``f_i^eq = w_i rho [1 + c_i.u/cs^2 + (c_i.u)^2/(2 cs^4)
  - u^2/(2 cs^2)]`` -- Qian, d'Humieres & Lallemand (1992).
* Shan-Chen pseudopotential interaction force, lattice-sum form
  ``F(x) = -G psi(x) sum_i w_i c_i psi(x - c_i)`` -- Shan & Chen (1993)
  Phys. Rev. E 47, 1815, eq. (5); with the library's backward-gather
  convention ``G_lib > 0`` attractive (``G_eff = -G_lib``).
* Carnahan-Starling EOS pseudopotential (corrected sign),
  ``psi = sqrt(2 (rho cs^2 - p_EOS)/cs^2)`` with
  ``p_EOS = rho R T (1+eta+eta^2-eta^3)/(1-eta)^3 - a rho^2``,
  ``eta = b rho / 4`` -- Yuan & Schaefer (2006) Phys. Fluids 18, 042101
  (Table 1: ``a = 1.0, b = 4.0, R = 1.0``, ``T_c = 0.09433``).
  With ``G_lib = +1.0`` the mechanical pressure ``p_mech = rho cs^2 -
  (G/2) cs^2 psi^2`` reproduces ``p_EOS`` exactly on the physical branch.
* Guo, Zheng & Shi (2002) Phys. Rev. E 65, 046308, eq. (20) forcing:
  ``S_i = (1 - 1/(2 tau)) w_i [(c_i - u).F / cs^2 + (c_i.u)(c_i.F)/cs^4]``
  with the half-force corrected velocity ``u = v + F/(2 rho)`` in ``f^eq``.
* Exact difference method (EDM), Kupershtokh (2004); Kupershtokh, Medvedev &
  Karpov (2009) Comput. Math. Appl. 58, 965:
  ``f_out = f - (f - f^eq(v))/tau + [f^eq(v + F/rho) - f^eq(v)]``.
* Velocity-shift forcing (historical Shan-Chen / Qian form):
  ``f_out = f - (f - f^eq(v + tau F/rho))/tau``.

Independence disclosure
-----------------------
The *equations* above are the external anchors.  The repo's own SC engine
(``tensorlbm.multiphase.collide_sc_single_component``) was read before writing
this file to pin the same lattice stencil/ordering and the same EOS sign
convention, so this module is a **clean re-derivation with disclosed
contamination**, not a blind reimplementation.  The checks that are genuinely
independent of any lattice code are the analytic ones: the Maxwell (equal-area)
construction of the CS EOS (:func:`maxwell_phase_cs`) and the per-step
momentum-injection identity ``sum_i c_i (f_i^out - f_i^BGK) = F``, which every
consistent forcing scheme must saturate exactly and which is asserted at
machine precision.

Conventions
-----------
``(9, ny, nx)`` population array, ``(ny, nx)`` fields, float64, periodic box.
"""

from __future__ import annotations

import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq

# --------------------------------------------------------------------------
# lattice
# --------------------------------------------------------------------------

CX = np.array([0, 1, 0, -1, 0, 1, -1, -1, 1])
CY = np.array([0, 0, 1, 0, -1, 1, 1, -1, -1])
W = np.array([4 / 9, 1 / 9, 1 / 9, 1 / 9, 1 / 9, 1 / 36, 1 / 36, 1 / 36, 1 / 36])
CS2 = 1.0 / 3.0

SCHEMES = ("guo", "edm", "velocity_shift")

# --------------------------------------------------------------------------
# Carnahan-Starling EOS (Yuan & Schaefer 2006 parameters)
# --------------------------------------------------------------------------

CS_A = 1.0
CS_B = 4.0
CS_R = 1.0
CS_TC = 0.09433  # critical temperature (documented in tensorlbm.multiphase)


def psi_cs(rho: np.ndarray, T: float, a: float = CS_A, b: float = CS_B, R: float = CS_R) -> np.ndarray:
    """Corrected-sign Carnahan-Starling pseudopotential (same as the repo).

    ``psi = sqrt(2 (rho cs^2 - p_EOS)/cs^2)``, clamped at zero on the dense
    branch where ``p_EOS > rho cs^2``.
    """
    rho_s = np.maximum(np.asarray(rho, dtype=np.float64), 1e-12)
    eta = b * rho_s / 4.0
    eta_1 = np.maximum(1.0 - eta, 1e-8)
    p = rho_s * R * T * (1.0 + eta + eta * eta - eta**3) / (eta_1**3) - a * rho_s * rho_s
    arg = np.maximum(2.0 * (rho_s * CS2 - p) / CS2, 0.0)
    return np.sqrt(arg)


def eos_pressure_cs(rho: np.ndarray, T: float, a: float = CS_A, b: float = CS_B, R: float = CS_R) -> np.ndarray:
    """Carnahan-Starling EOS pressure (equals the SC mechanical pressure at
    ``G_lib = +1.0`` on the physical branch)."""
    rho_s = np.maximum(np.asarray(rho, dtype=np.float64), 1e-12)
    eta = b * rho_s / 4.0
    eta_1 = np.maximum(1.0 - eta, 1e-8)
    return rho_s * R * T * (1.0 + eta + eta * eta - eta**3) / (eta_1**3) - a * rho_s * rho_s


# --------------------------------------------------------------------------
# D2Q9 primitives
# --------------------------------------------------------------------------


def equilibrium(rho: np.ndarray, ux: np.ndarray, uy: np.ndarray) -> np.ndarray:
    """D2Q9 equilibrium truncated at second order in ``u``."""
    cx = CX[:, None, None]
    cy = CY[:, None, None]
    cu = cx * ux + cy * uy
    usq = ux * ux + uy * uy
    return W[:, None, None] * rho * (1.0 + cu / CS2 + 0.5 * (cu / CS2) ** 2 - 0.5 * usq / CS2)


def macroscopic(f: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rho = f.sum(axis=0)
    rho_s = np.maximum(rho, 1e-12)
    return rho, (f * CX[:, None, None]).sum(axis=0) / rho_s, (f * CY[:, None, None]).sum(axis=0) / rho_s


def stream(f: np.ndarray) -> np.ndarray:
    """Backward (gather) streaming, periodic: ``f_i(x) <- f_i^post(x - c_i)``."""
    out = np.empty_like(f)
    for i in range(9):
        out[i] = np.roll(f[i], (int(CY[i]), int(CX[i])), axis=(0, 1))
    return out


def sc_force(rho: np.ndarray, G_lib: float, psi_fn) -> tuple[np.ndarray, np.ndarray]:
    """Shan-Chen lattice-sum interaction force (library sign: ``G_lib > 0``
    attractive).  ``F = -G_lib psi(x) sum_i w_i c_i psi(x - c_i)``."""
    psi = psi_fn(rho)
    sx = np.zeros_like(rho)
    sy = np.zeros_like(rho)
    for i in range(9):
        sh = np.roll(psi, (int(CY[i]), int(CX[i])), axis=(0, 1))
        sx += W[i] * CX[i] * sh
        sy += W[i] * CY[i] * sh
    return -G_lib * psi * sx, -G_lib * psi * sy


def collide(
    f: np.ndarray,
    G_lib: float = 1.0,
    tau: float = 1.0,
    psi_fn=psi_cs,
    scheme: str = "guo",
    T: float = 0.08,
) -> np.ndarray:
    """BGK collision with one of the three pluggable forcing schemes."""
    if scheme not in SCHEMES:
        raise ValueError(f"unknown scheme {scheme!r}; expected one of {SCHEMES}")
    rho, ux, uy = macroscopic(f)
    fx, fy = sc_force(rho, G_lib, lambda r: psi_fn(r, T))
    rho_s = np.maximum(rho, 1e-12)

    if scheme == "guo":
        uxp = ux + 0.5 * fx / rho_s
        uyp = uy + 0.5 * fy / rho_s
        feq = equilibrium(rho, uxp, uyp)
        cf = CX[:, None, None] * fx + CY[:, None, None] * fy
        cu = CX[:, None, None] * uxp + CY[:, None, None] * uyp
        uf = uxp * fx + uyp * fy
        src = W[:, None, None] * (1.0 - 0.5 / tau) * (
            (cf - uf[None]) / CS2 + cu * cf / CS2**2
        )
        return f - (f - feq) / tau + src
    if scheme == "edm":
        feq_u = equilibrium(rho, ux, uy)
        feq_d = equilibrium(rho, ux + fx / rho_s, uy + fy / rho_s)
        return f - (f - feq_u) / tau + (feq_d - feq_u)
    # velocity shift
    feq = equilibrium(rho, ux + tau * fx / rho_s, uy + tau * fy / rho_s)
    return f - (f - feq) / tau


def step(f: np.ndarray, G_lib: float = 1.0, tau: float = 1.0, scheme: str = "guo", T: float = 0.08) -> np.ndarray:
    return stream(collide(f, G_lib, tau, psi_cs, scheme, T))


# --------------------------------------------------------------------------
# analytic anchor: Maxwell (equal-area) construction of the CS EOS
# --------------------------------------------------------------------------


def _dp_drho(rho: float, T: float) -> float:
    drho = 1e-6
    return (eos_pressure_cs(rho + drho, T) - eos_pressure_cs(rho - drho, T)) / (2 * drho)


def spinodal_cs(T: float) -> tuple[float, float]:
    """Densities where ``dp/drho = 0`` (brackets of the unstable branch)."""
    grid = np.linspace(1e-4, 0.95, 20000)
    d = np.array([_dp_drho(r, T) for r in grid])
    idx = np.where(np.diff(np.sign(d)) != 0)[0]
    if len(idx) < 2:
        raise ValueError(f"no liquid/vapour spinodal at T={T}: single-phase EOS")
    return float(grid[idx[0]]), float(grid[idx[-1]])


def maxwell_phase_cs(T: float, a: float = CS_A, b: float = CS_B, R: float = CS_R) -> dict:
    """Maxwell (equal-area) coexistence densities of the CS EOS.

    Solves ``p(rho_l) = p(rho_v) = p*`` together with the equal-area rule

        integral_{rho_v}^{rho_l} (p(rho) - p*) / rho^2 drho = 0,

    which is the thermodynamic (``mu_l = mu_v``) coexistence condition.  This
    is a **pure one-dimensional root find** on the analytic EOS: it shares no
    code and no discretisation with the lattice solver, so it is a genuine
    external anchor for the simulated bulk densities.
    """
    lo, hi = spinodal_cs(T)
    if hi - lo < 1e-3:
        raise ValueError(f"T={T} is at/below the critical temperature: no two-phase coexistence")

    def branches(pstar):
        rv_ = brentq(lambda r: eos_pressure_cs(r, T) - pstar, 1e-12, lo * (1 - 1e-12), xtol=1e-15)
        rl_ = brentq(lambda r: eos_pressure_cs(r, T) - pstar, hi * (1 + 1e-12), 0.95, xtol=1e-15)
        return rv_, rl_

    def area_of(pstar):
        rv_, rl_ = branches(pstar)
        a, _ = quad(
            lambda r: (eos_pressure_cs(r, T) - pstar) / r**2,
            rv_,
            rl_,
            limit=400,
            epsabs=1e-14,
            epsrel=1e-12,
        )
        return a

    p_lo = eos_pressure_cs(lo, T)
    p_star = brentq(area_of, 1e-9 * p_lo, p_lo * (1 - 1e-9), xtol=1e-15)
    rv, rl = branches(p_star)
    if not (rv < lo < hi < rl):
        raise RuntimeError(f"Maxwell solve left the coexistence bracket: {rv=} {lo=} {hi=} {rl=}")
    return {
        "T": T,
        "T_r": T / CS_TC,
        "rho_l": rl,
        "rho_v": rv,
        "p_star": float(p_star),
        "spinodal": (lo, hi),
        "residual": [float(area_of(p_star))],
    }


def density_ratio_cs(T: float) -> float:
    m = maxwell_phase_cs(T)
    return m["rho_l"] / m["rho_v"]
