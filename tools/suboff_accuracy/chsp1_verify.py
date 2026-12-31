#!/usr/bin/env python3
"""CH-SP1 independent recomputation of the SP1 synthesis claims.

Reads only committed artefacts (``docs/suboff_accuracy/SP1_data/*.json``,
``SP1_error_budget.json``, ``SP1_prereg.json``, the H3-r2 throughput records
and the runner source) and recomputes every number from scratch.  No
``sp1_*`` fitting or statistics helper is imported: the log-linear fits, the
odd/even amplitudes and the D3Q19 BGK dispersion operator are implemented
here.

Usage::

    python3 tools/suboff_accuracy/chsp1_verify.py            # writes the JSON
    python3 tools/suboff_accuracy/chsp1_verify.py --print    # also prints
"""
from __future__ import annotations

import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DOCS = ROOT / "docs" / "suboff_accuracy"
DATA = DOCS / "SP1_data"
OUT = DOCS / "CHSP1_recompute.json"

#: Main-anchor experimental reference transcribed by CH-H2 (bare hull AFF-1).
CT_REF = 0.0031420662705313055
#: SP1 synthesis values under adjudication.
SP1_RATE_E1 = 0.01125
SP1_RATE_E7 = -0.00225
SP1_CT_ALT = 0.003142


def load(name: str) -> dict[str, Any]:
    return json.loads((DATA / f"{name}.json").read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# small independent statistics helpers
# ---------------------------------------------------------------------------
def loglin_fit(rms: list[float], block: int) -> dict[str, float]:
    """Least-squares slope of ln(rms) versus block index, converted to /step."""
    y = np.log(np.asarray(rms, dtype=float))
    x = np.arange(len(y), dtype=float)
    slope, intercept = np.polyfit(x, y, 1)
    pred = intercept + slope * x
    ss_res = float(((y - pred) ** 2).sum())
    ss_tot = float(((y - y.mean()) ** 2).sum())
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    return {
        "n_blocks_fit": int(len(y)),
        "n_samples_steps": int(len(y) * block),
        "slope_per_block": float(slope),
        "rate_per_step": float(slope / block),
        "r2": r2,
        "intercept": float(intercept),
    }


def odd_even(x: list[float] | np.ndarray, offset: int = 0) -> float:
    """mean(x at odd global steps) - mean(x at even global steps).

    ``offset`` is the global index of the first sample, so that a segment
    slice keeps the parity convention of the full series.
    """
    a = np.asarray(x, dtype=float)
    idx = np.arange(len(a)) + offset
    return float(a[idx % 2 == 1].mean() - a[idx % 2 == 0].mean())


def alt_amp(x: list[float] | np.ndarray) -> float:
    """Amplitude of the (-1)^t component (2 x the mean signed projection)."""
    a = np.asarray(x, dtype=float)
    t = np.arange(len(a), dtype=float)
    return float(2.0 * np.mean(a * ((-1.0) ** t)))


def highpass(x: list[float] | np.ndarray) -> np.ndarray:
    a = np.asarray(x, dtype=float)
    return a[1:-1] - 0.5 * (a[:-2] + a[2:])


def pearson(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.corrcoef(a, b)[0, 1])


# ---------------------------------------------------------------------------
# K1  E1 channel Nyquist growth (no hull needed)
# ---------------------------------------------------------------------------
def k1() -> dict[str, Any]:
    d = load("E1_L30_channel")
    out: dict[str, Any] = {
        "sp1_number": SP1_RATE_E1,
        "tolerance": "relative 25%; REFUTED if sign flip or |rate| < 0.002",
        "block_steps": None,
        "fields": {},
    }
    for q in ("rho", "ux"):
        blocks = d["analysis"]["roi_field"][q]["blocks"]
        b = int(blocks["block"])
        out["block_steps"] = b
        rms = blocks["mode_rms_per_block"]
        row = {
            "n_blocks_total": len(rms),
            "rms_per_block": rms,
            "window_last4": loglin_fit(rms[-4:], b),
            "window_last5": loglin_fit(rms[-5:], b),
            "window_all11": loglin_fit(rms, b),
            "coherence_last_two_blocks": blocks["last_two_block_coherence"],
            "share_first_two_x_planes": blocks["last_block_amplitude_share"].get("first_two_x_planes"),
            "share_far_field": blocks["last_block_amplitude_share"].get("far_field"),
        }
        out["fields"][q] = row
    # SP1's quoted 0.01125 is the ux last-4-block value; use the same window.
    mine = out["fields"]["ux"]["window_last4"]["rate_per_step"]
    out["my_number"] = mine
    out["rel_diff_vs_sp1"] = (mine - SP1_RATE_E1) / SP1_RATE_E1
    out["rel_diff_rho_last4"] = (out["fields"]["rho"]["window_last4"]["rate_per_step"] - SP1_RATE_E1) / SP1_RATE_E1
    out["coherence_ux"] = out["fields"]["ux"]["coherence_last_two_blocks"]
    out["coherence_rho"] = out["fields"]["rho"]["coherence_last_two_blocks"]
    return out


# ---------------------------------------------------------------------------
# K2  E0b argmax at the inlet plane; boundary-cell-artefact exclusion
# ---------------------------------------------------------------------------
def k2() -> dict[str, Any]:
    e0b = load("E0b_L30_base")
    e1 = load("E1_L30_channel")
    out: dict[str, Any] = {"sp1_number": None, "fields": {}}
    for q in ("rho", "ux"):
        fd = e0b["analysis"]["full_domain_nyquist"][q]
        out["fields"][q] = {
            "argmax_zyx": fd["argmax_zyx"],
            "argmax_x": int(fd["argmax_zyx"][2]),
            "max_nyquist_amplitude_fluid": fd["max_nyquist_amplitude_fluid"],
            "mean_nyquist_amplitude_fluid": fd["mean_nyquist_amplitude_fluid"],
            "near_wall_rms": fd["near_wall"]["rms_nyquist_amplitude"],
            "near_wall_n_cells": fd["near_wall"]["n_cells"],
            "far_field_rms": fd["far_field"]["rms_nyquist_amplitude"],
            "far_field_n_cells": fd["far_field"]["n_cells"],
            "far_field_max": fd["far_field"]["max_nyquist_amplitude"],
            "n_even_steps": fd["n_even_steps"],
            "grid": e0b["configuration"]["grid"],
        }
    out["argmax_x_rho"] = out["fields"]["rho"]["argmax_x"]
    out["argmax_x_ux"] = out["fields"]["ux"]["argmax_x"]
    # plane index that the far-field BC overwrites on face x- (source reading)
    src = (ROOT / "src" / "tensorlbm" / "external_open_boundary.py").read_text(encoding="utf-8")
    line = [ln.strip() for ln in src.splitlines() if ln.strip().startswith('"x-":')]
    out["far_field_xminus_spec"] = line[0] if line else None
    out["far_field_boundary_plane_index"] = 0
    out["far_field_interior_source_plane_index"] = 1
    # axial profile of the E1 channel block map: is the mode an inlet-plane artefact?
    prof: dict[str, Any] = {}
    for q in ("rho", "ux"):
        blocks = e1["analysis"]["roi_field"][q]["blocks"]
        ap = np.asarray(blocks["last_block_axial_rms_profile"], dtype=float)
        tot = float(ap.sum())
        prof[q] = {
            "n_x_planes": int(len(ap)),
            "argmax_x": int(ap.argmax()),
            "profile_head8": [float(v) for v in ap[:8]],
            "profile_tail4": [float(v) for v in ap[-4:]],
            "max_over_min": float(ap.max() / ap.min()),
            "share_x_ge_3": float(ap[3:].sum() / tot),
            "share_x_0_1": float(ap[:2].sum() / tot),
            "share_first_two_x_planes_reported": blocks["last_block_amplitude_share"]["first_two_x_planes"],
        }
    out["e1_axial_profile"] = prof
    out["artifact_exclusion"] = {
        "status": "not computable from the committed artefacts",
        "what_is_missing": (
            "E0b stores only the full-domain argmax and the near-wall/far-field aggregates; "
            "there is no per-plane (or interior-only) temporal Nyquist series for E0b, "
            "so growth of interior cells (>=3 from the boundary) cannot be recomputed"
        ),
    }
    return out


# ---------------------------------------------------------------------------
# K3  E7 inlet sponge: field-mode growth and force alternation level
# ---------------------------------------------------------------------------
def k3() -> dict[str, Any]:
    e7 = load("E7_L30_inlet_sponge")
    e0b = load("E0b_L30_base")
    out: dict[str, Any] = {"sp1_number": SP1_RATE_E7, "fields": {}}
    block = int(e7["analysis"]["roi_field"]["ux"]["blocks"]["block"])
    out["block_steps"] = block
    for q in ("rho", "ux"):
        rms = e7["analysis"]["roi_field"][q]["blocks"]["mode_rms_per_block"]
        out["fields"][q] = {
            "window_last4": loglin_fit(rms[-4:], block),
            "window_last5": loglin_fit(rms[-5:], block),
            "window_last8": loglin_fit(rms[-8:], block),
            "window_all11": loglin_fit(rms, block),
            "rms_per_block": rms,
            "coherence_last_two_blocks": e7["analysis"]["roi_field"][q]["blocks"]["last_two_block_coherence"],
        }
    # the quoted -0.00225 is the ux last-4-block value
    mine = out["fields"]["ux"]["window_last4"]["rate_per_step"]
    out["my_number"] = mine
    out["rel_diff_vs_sp1"] = (mine - SP1_RATE_E7) / SP1_RATE_E7
    out["rho_last4_rate"] = out["fields"]["rho"]["window_last4"]["rate_per_step"]
    out["rho_last4_r2"] = out["fields"]["rho"]["window_last4"]["r2"]
    out["ux_last4_r2"] = out["fields"]["ux"]["window_last4"]["r2"]
    # force alternation level: E7 vs E0b, several window conventions
    c7 = np.asarray(e7["series"]["ct_cv"], dtype=float)
    c0 = np.asarray(e0b["series"]["ct_cv"], dtype=float)
    m7 = np.asarray(e7["series"]["ct_me"], dtype=float)
    m0 = np.asarray(e0b["series"]["ct_me"], dtype=float)
    windows = {"last20": 20, "last40": 40, "last60": 60, "full": None}
    alt: dict[str, Any] = {}
    for label, w in windows.items():
        a7 = alt_amp(c7[-w:]) if w else alt_amp(c7)
        a0 = alt_amp(c0[-w:]) if w else alt_amp(c0)
        b7 = alt_amp(m7[-w:]) if w else alt_amp(m7)
        b0 = alt_amp(m0[-w:]) if w else alt_amp(m0)
        alt[label] = {
            "E7_ct_cv_alt_amplitude": a7,
            "E0b_ct_cv_alt_amplitude": a0,
            "cv_ratio_baseline_over_sponge": abs(a0 / a7) if a7 else None,
            "E7_ct_me_alt_amplitude": b7,
            "E0b_ct_me_alt_amplitude": b0,
            "me_ratio_baseline_over_sponge": abs(b0 / b7) if b7 else None,
        }
    out["force_alternation"] = alt
    out["force_alternation_ratio_last40_cv"] = alt["last40"]["cv_ratio_baseline_over_sponge"]
    out["sp1_force_ratio"] = 3.5
    return out


# ---------------------------------------------------------------------------
# K4  force sampling is not the source: CV vs momentum-exchange estimators
# ---------------------------------------------------------------------------
def k4() -> dict[str, Any]:
    d = load("E0b_L30_base")
    cv = np.asarray(d["series"]["ct_cv"], dtype=float)
    me = np.asarray(d["series"]["ct_me"], dtype=float)
    n = min(len(cv), len(me))
    cv, me = cv[:n], me[:n]
    out: dict[str, Any] = {"n_samples": n, "n_cv": len(d["series"]["ct_cv"]), "n_me": len(d["series"]["ct_me"])}
    segs = {
        "full": (0, n),
        "seg1_third": (0, n // 3),
        "seg2_third": (n // 3, 2 * n // 3),
        "seg3_third": (2 * n // 3, n),
        "last155": (n - 155, n),
        "last40": (n - 40, n),
        "last20": (n - 20, n),
    }
    rows: dict[str, Any] = {}
    for label, (a, b) in segs.items():
        c, m = cv[a:b], me[a:b]
        oe_c, oe_m = odd_even(c, a), odd_even(m, a)
        rows[label] = {
            "n": int(b - a),
            "oe_ct_cv": oe_c,
            "oe_ct_me": oe_m,
            "same_sign": bool(oe_c * oe_m > 0),
            "amplitude_ratio_cv_over_me": float(oe_c / oe_m) if oe_m != 0 else None,
            "highpass_corr": pearson(highpass(c), highpass(m)),
            "raw_corr": pearson(c, m),
        }
    out["segments"] = rows
    out["full_window_same_sign"] = rows["full"]["same_sign"]
    out["full_window_ratio"] = rows["full"]["amplitude_ratio_cv_over_me"]
    out["me_over_cv_means"] = {
        "mean_ct_cv": float(cv.mean()),
        "mean_ct_me": float(me.mean()),
    }
    return out


# ---------------------------------------------------------------------------
# K5  viscous damping of the Nyquist mode vs measured growth
# ---------------------------------------------------------------------------
def d3q19() -> tuple[np.ndarray, np.ndarray]:
    c = [[0, 0, 0]]
    w = [1.0 / 3.0]
    for d in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)):
        c.append(list(d))
        w.append(1.0 / 18.0)
    for d in (
        (1, 1, 0), (-1, 1, 0), (1, -1, 0), (-1, -1, 0),
        (1, 0, 1), (-1, 0, 1), (1, 0, -1), (-1, 0, -1),
        (0, 1, 1), (0, -1, 1), (0, 1, -1), (0, -1, -1),
    ):
        c.append(list(d))
        w.append(1.0 / 36.0)
    return np.asarray(c, dtype=float), np.asarray(w, dtype=float)


def bgk_nyquist_decay(tau: float, ux: float = 0.0) -> dict[str, Any]:
    """Linearised D3Q19 BGK decay rates at k = (pi, 0, 0).

    Evolution of a plane wave perturbation: A = D B, D = diag(exp(-i k.c)),
    B = (1 - 1/tau) I + (1/tau) P with P the linearised equilibrium map
    (delta f_eq = w [delta rho + 3 (c.delta u)]).  Decay rate per step =
    -ln|lambda|.
    """
    c, w = d3q19()
    k = np.asarray([math.pi, 0.0, 0.0])
    phase = np.exp(-1j * (c @ k))
    P = np.zeros((19, 19))
    for j in range(19):
        e = np.zeros(19)
        e[j] = 1.0
        drho = e.sum()
        du = c.T @ e
        P[:, j] = w * (drho + 3.0 * (c @ du))
    B = (1.0 - 1.0 / tau) * np.eye(19) + (1.0 / tau) * P
    A = phase[:, None] * B
    ev = np.linalg.eigvals(A)
    mags = np.abs(ev)
    rates = sorted(-np.log(mags))
    return {
        "n_modes": 19,
        "smallest_decay_rates": [float(r) for r in rates[:5]],
        "largest_decay_rate": float(rates[-1]),
        "max_abs_eigenvalue": float(mags.max()),
    }


def k5() -> dict[str, Any]:
    d = load("E0b_L30_base")
    cfg = d["configuration"]
    tau = float(cfg["tau"])
    nu = float(cfg["collision_nu"])
    k = math.pi
    out: dict[str, Any] = {
        "tau": tau,
        "tau_minus_half": float(cfg["tau_minus_half"]),
        "collision_nu": nu,
        "nu_from_tau": float((tau - 0.5) / 3.0),
        "k_nyquist": k,
        "nu_k2": float(nu * k * k),
        "nu_k2_x3": float(3.0 * nu * k * k),
        "sp1_range": [3.42e-05, 1.03e-04],
        "sp1_number": [3.42e-05, 1.03e-04],
    }
    out["rel_diff_lower"] = (out["nu_k2"] - 3.42e-05) / 3.42e-05
    out["rel_diff_upper"] = (out["nu_k2_x3"] - 1.03e-04) / 1.03e-04
    out["bgk_rest"] = bgk_nyquist_decay(tau, 0.0)
    out["bgk_flow"] = bgk_nyquist_decay(tau, float(cfg["lattice_speed"]))
    measured = k1()["my_number"]
    out["measured_growth_e1"] = measured
    out["ratio_growth_over_nu_k2"] = measured / out["nu_k2"]
    out["ratio_growth_over_nu_k2_x3"] = measured / out["nu_k2_x3"]
    out["orders_of_magnitude_lower"] = math.log10(measured / out["nu_k2"])
    out["orders_of_magnitude_upper"] = math.log10(measured / out["nu_k2_x3"])
    out["sp1_synthesis_statement"] = "3.4e-05 to 0.0001 per step, 100 to 300 times below the measured growth"
    return out


# ---------------------------------------------------------------------------
# K6  boundary-block code claim + minimal synthetic Nyquist demonstration
# ---------------------------------------------------------------------------
def k6() -> dict[str, Any]:
    src_path = ROOT / "src" / "tensorlbm" / "suboff_wallmodel_les_runner.py"
    lines = src_path.read_text(encoding="utf-8").splitlines()

    def find(needle: str, start: int = 0) -> int:
        for i in range(start, len(lines)):
            if needle in lines[i]:
                return i + 1
        return -1

    sponge_faces_line = find('faces=("x+", "y-", "y+", "z-", "z+")')
    sponge_call_line = find("f = apply_equilibrium_difference_sponge(")
    outer_after_sponge_line = find("f = outer(f)", sponge_call_line)
    first_outer_line = find("f = outer(stream3d(post))")
    outer_faces_line = find('faces=("x-", "x+", "y-", "y+", "z-", "z+")')
    out: dict[str, Any] = {
        "file": "src/tensorlbm/suboff_wallmodel_les_runner.py",
        "sponge_faces_line": sponge_faces_line,
        "sponge_faces_text": lines[sponge_faces_line - 1].strip() if sponge_faces_line > 0 else None,
        "sponge_call_line": sponge_call_line,
        "outer_after_sponge_line": outer_after_sponge_line,
        "first_outer_line": first_outer_line,
        "outer_faces_line": outer_faces_line,
        "outer_faces_text": lines[outer_faces_line - 1].strip() if outer_faces_line > 0 else None,
        "sponge_excludes_inlet": ('"x-"' not in lines[sponge_faces_line - 1]) if sponge_faces_line > 0 else None,
        "far_field_applied_twice": bool(first_outer_line > 0 and outer_after_sponge_line > first_outer_line),
    }
    out["synthetic"] = boundary_block_demo()
    out["synthetic_with_stress_component"] = boundary_block_demo(stress_amp=1.0e-3)
    return out


def boundary_block_demo(nx: int = 16, ny: int = 12, nz: int = 12, width: int = 4,
                        strength: float = 0.2, amp: float = 1.0e-3,
                        stress_amp: float = 0.0) -> dict[str, Any]:
    """Run the runner's boundary-block sequence on a pure Nyquist velocity wave.

    The initial field carries a transverse velocity deviation
    ``u_y = amp * (-1)^x`` (a Nyquist mode with a non-zero momentum moment, so
    that the equilibrium-difference sponge can act on it).  The sequence is
    the runner's: sponge with the five-face sigma, then ``f = outer(f)`` with
    all six far-field faces.
    """
    import torch

    sys.path.insert(0, str(ROOT / "src"))
    from tensorlbm.d3q19 import C, W, equilibrium3d, macroscopic3d  # noqa: PLC0415
    from tensorlbm.external_open_boundary import non_equilibrium_far_field_bc_3d  # noqa: PLC0415
    from tensorlbm.sponge_layer import (  # noqa: PLC0415
        apply_equilibrium_difference_sponge,
        build_sponge_sigma_3d,
    )

    dtype = torch.float64
    shape = (nz, ny, nx)
    u0 = 0.06
    rho = torch.ones(shape, dtype=dtype)
    ux = torch.full(shape, u0, dtype=dtype)
    uz = torch.zeros(shape, dtype=dtype)
    x = torch.arange(nx, dtype=dtype).view(1, 1, nx)
    nyq = ((-1.0) ** x).expand(nz, ny, nx)
    f0 = equilibrium3d(rho, ux, amp * nyq, uz)
    if stress_amp:
        c_lib = C.to(dtype=dtype)
        w_lib = W.to(dtype=dtype)
        cx_l = c_lib[:, 0].view(19, 1, 1, 1)
        cy_l = c_lib[:, 1].view(19, 1, 1, 1)
        wt_l = w_lib.view(19, 1, 1, 1)
        f0 = f0 + stress_amp * nyq.unsqueeze(0) * wt_l * (3.0 * cx_l * cy_l)

    sigma = build_sponge_sigma_3d(
        shape, width=width, max_strength=strength, device="cpu", dtype=dtype,
        faces=("x+", "y-", "y+", "z-", "z+"),
    )
    f_sponge = apply_equilibrium_difference_sponge(
        f0, sigma, velocity_target=(u0, 0.0, 0.0),
    )
    f_outer = non_equilibrium_far_field_bc_3d(
        f_sponge, u_in=u0, faces=("x-", "x+", "y-", "y+", "z-", "z+"),
    )

    c_t = C.to(dtype=dtype)
    cy = c_t[:, 1].view(19, 1, 1, 1)

    def plane_uy_amp(f: torch.Tensor) -> list[float]:
        """Nyquist amplitude of the transverse velocity per x plane."""
        rho_l, _, uy_l, _ = macroscopic3d(f)
        return [float(abs((uy_l[:, :, i]).mean())) for i in range(nx)]

    def plane_neq_rms(f: torch.Tensor) -> list[float]:
        rho_l, ux_l, uy_l, uz_l = macroscopic3d(f)
        feq_l = equilibrium3d(rho_l, ux_l, uy_l, uz_l)
        dev = f - feq_l
        norm = (dev ** 2).sum(dim=0)
        return [float(torch.sqrt(norm[:, :, i].mean())) for i in range(nx)]

    a0, a1, a2 = plane_uy_amp(f0), plane_uy_amp(f_sponge), plane_uy_amp(f_outer)
    n0, n1, n2 = plane_neq_rms(f0), plane_neq_rms(f_sponge), plane_neq_rms(f_outer)
    sigma_centre = [float(sigma[nz // 2, ny // 2, i]) for i in range(nx)]

    def band_mean(seq: list[float], lo: int, hi: int) -> float:
        return float(np.mean(seq[lo:hi]))

    return {
        "grid_z_y_x": list(shape),
        "sponge_width": width,
        "sponge_strength": strength,
        "perturbation_amp_uy": amp,
        "perturbation_stress_amp": stress_amp,
        "sigma_centre_line_per_x_plane": sigma_centre,
        "sigma_centre_x0": sigma_centre[0],
        "sigma_centre_xlast": sigma_centre[-1],
        "sigma_nonzero_on_inlet_plane_centre": bool(sigma_centre[0] > 0.0),
        "plane_uy_amp_initial": a0,
        "plane_uy_amp_after_sponge": a1,
        "plane_uy_amp_after_second_outer": a2,
        "plane_neq_rms_initial": n0,
        "plane_neq_rms_after_sponge": n1,
        "plane_neq_rms_after_second_outer": n2,
        "uy_amp_interior_before_outer": band_mean(a1, 2, nx - 2),
        "uy_amp_interior_after_outer": band_mean(a2, 2, nx - 2),
        "inlet_plane_uy_amp_after_sponge": a1[0],
        "inlet_plane_uy_amp_after_outer": a2[0],
        "outlet_plane_uy_amp_after_sponge": a1[-1],
        "outlet_plane_uy_amp_after_outer": a2[-1],
        "inlet_plane_recovery_ratio": a2[0] / a1[0] if a1[0] else None,
        "outlet_plane_recovery_ratio": a2[-1] / a1[-1] if a1[-1] else None,
        "neumann_neq_rms_outlet_after_sponge": n1[-1],
        "neq_rms_outlet_after_outer": n2[-1],
        "neq_rms_outlet_recovery_ratio": n2[-1] / n1[-1] if n1[-1] else None,
        "neq_rms_inlet_after_sponge": n1[0],
        "neq_rms_inlet_after_outer": n2[0],
        "neq_rms_inlet_recovery_ratio": n2[0] / n1[0] if n1[0] else None,
        "neq_rms_interior_after_sponge": band_mean(n1, 2, nx - 2),
        "neq_rms_interior_after_outer": band_mean(n2, 2, nx - 2),
    }


# ---------------------------------------------------------------------------
# K7  fp32 viscosity recovery: what the "3e-3" threshold actually is
# ---------------------------------------------------------------------------
def k7() -> dict[str, Any]:
    x17 = json.loads((DOCS / "X17_fp32_viscosity_recovery.json").read_text(encoding="utf-8"))
    ulp_half = float(np.spacing(np.float32(0.5)))
    out: dict[str, Any] = {
        "f32_ulp_at_0p5": ulp_half,
        "f32_rel_spacing_in_0p5_1": ulp_half / 0.5,
        "x17_ulp_of_equilibrium_population": x17["operator"]["ulp_of_equilibrium_population"],
        "x17_law": x17["verdict"]["floor_law_check"]["law"],
        "marginal_representation_error_of_tau_minus_half_at_3e_3": ulp_half / 2.0 / 3.0e-3,
        "configs": [],
    }
    for row in x17["config_table"]:
        tau = float(row["tau"])
        delta = float(row["delta"])
        c = 1.0 - 1.0 / tau
        c32 = float(np.float32(c))
        tau_eff = 1.0 / (1.0 - c32)
        e_recomputed = (tau_eff - 0.5) / delta - 1.0
        eps_floor = row["amplitude_floor"]["eps_floor"]
        out["configs"].append({
            "config": row["config"],
            "delta_tau_minus_half": delta,
            "e_param_reported_pct": row["param_rounding"].get("e_param") if isinstance(row.get("param_rounding"), dict) else None,
            "e_param_recomputed_pct": 100.0 * e_recomputed,
            "eps_floor": eps_floor,
            "eps_floor_times_4delta_maxh_over_ulp": row["amplitude_floor"].get(
                "eps_floor_times_4delta_times_hmax_over_ulp"
            ),
        })
    # ladder of the anchor_L60 config
    lad = x17["amplitude_ladder"]["anchor_L60"]["ladder"]
    out["anchor_L60_ladder"] = {
        "tau_minus_half": x17["amplitude_ladder"]["anchor_L60"]["delta"],
        "entries": [
            {"eps": e["eps"], "e_fp32": e["e_fp32"], "decision_fp32": e["decision_fp32"]}
            for e in lad
        ],
    }
    out["anchor_L60_stall_onset_eps"] = max(
        e["eps"] for e in lad if e["decision_fp32"] == "FAIL_STALL"
    )
    out["anchor_L60_first_fail_eps"] = max(
        e["eps"] for e in lad if e["decision_fp32"].startswith("FAIL") and e["decision_fp32"] != "FAIL_STALL"
    )
    # floor law regression over the 12 configs
    deltas = np.array([c["delta_tau_minus_half"] for c in out["configs"]])
    floors = np.array([c["eps_floor"] for c in out["configs"]])
    lx, ly = np.log10(deltas), np.log10(floors)
    slope, intercept = np.polyfit(lx, ly, 1)
    pred = intercept + slope * lx
    out["floor_law_fit"] = {
        "slope": float(slope),
        "intercept": float(intercept),
        "r2": float(1.0 - ((ly - pred) ** 2).sum() / ((ly - ly.mean()) ** 2).sum()),
        "x17_reported_slope": -1.061,
        "x17_reported_intercept": -8.529,
        "n": int(len(deltas)),
    }
    # what tau-0.5 would be required for the anchor physical deviation amplitude
    phys = 5.223e-03  # X17 section 4: stress-mode amplitude at the anchor, nx=8
    lo, hi = 1e-8, 1e-1
    for _ in range(200):
        mid = math.sqrt(lo * hi)
        val = 10.0 ** (slope * math.log10(mid) + intercept)
        if val > phys:
            lo = mid
        else:
            hi = mid
    out["tau_minus_half_for_eps_floor_equal_physical_amplitude"] = float(mid)
    out["physical_deviation_amplitude_at_anchor"] = phys
    out["sp1_statement"] = "fp32 cannot recover the collision viscosity for tau-0.5 <= 3e-3"
    out["x17_actual_threshold_kind"] = "deviation-stress amplitude eps, not tau-0.5"
    return out


# ---------------------------------------------------------------------------
# K8  SP1 unit tests on the current tree
# ---------------------------------------------------------------------------
def k8() -> dict[str, Any]:
    script = ROOT / "tools" / "suboff_accuracy" / "sp1_run_tests.py"
    proc = subprocess.run(
        [sys.executable, str(script)], capture_output=True, text=True, timeout=900, cwd=str(ROOT),
    )
    lines = proc.stdout.strip().splitlines()
    total = [ln for ln in lines if ln.startswith("TOTAL:")]
    per_mod = [ln for ln in lines if ln.startswith("-- ")]
    passed = failed = None
    if total:
        parts = total[-1].replace("TOTAL:", "").split(",")
        passed = int(parts[0].strip().split()[0])
        failed = int(parts[1].strip().split()[0])
    return {
        "rc": proc.returncode,
        "total_line": total[-1] if total else None,
        "per_module": per_mod,
        "passed": passed,
        "failed": failed,
        "sp1_number": 35,
        "failures": [ln for ln in lines if ln.startswith("FAIL")],
    }


# ---------------------------------------------------------------------------
# K9  error budget: row count, blocked rows, traceability, generator match
# ---------------------------------------------------------------------------
def _resolve_json_path(obj: Any, path: str) -> tuple[bool, Any]:
    """Best-effort resolver for dotted/indexed source paths."""
    cur = obj
    token = ""
    tokens: list[str] = []
    for ch in path:
        if ch == ".":
            if token:
                tokens.append(token)
            token = ""
        elif ch == "[":
            if token:
                tokens.append(token)
            token = "["
        elif ch == "]":
            tokens.append(token + "]")
            token = ""
        else:
            token += ch
    if token:
        tokens.append(token)
    for tok in tokens:
        try:
            if tok.startswith("["):
                idx = tok.strip("[]")
                if idx.isdigit():
                    cur = cur[int(idx)]
                else:
                    cur = cur[idx.strip("'\"")]
            elif tok.isdigit() and isinstance(cur, list):
                cur = cur[int(tok)]
            else:
                cur = cur[tok]
        except Exception:  # noqa: BLE001
            return False, None
    return True, cur


def k9() -> dict[str, Any]:
    budget_path = DOCS / "SP1_error_budget.json"
    budget = json.loads(budget_path.read_text(encoding="utf-8"))
    rows = budget["rows"]
    ids = [r["id"] for r in rows]
    blocked = [r["id"] for r in rows if r["status"] == "blocked"]
    statuses: dict[str, int] = {}
    for r in rows:
        statuses[r["status"]] = statuses.get(r["status"], 0) + 1
    out: dict[str, Any] = {
        "n_rows": len(rows),
        "n_blocked": len(blocked),
        "blocked_ids": blocked,
        "status_counts": statuses,
        "sp1_number": [16, 4],
        "row_file_checks": {},
        "metrics_resolution": {
            "json_resolved": 0,
            "json_unresolved": 0,
            "md_or_text_sources": 0,
            "missing_source_file": [],
            "unresolved_examples": [],
        },
        "spot_checks": {},
    }
    # per-row: do the cited files exist and do the cited sections exist?
    for r in rows:
        checks = []
        for entry in r.get("files", []):
            fpart, _, sec = entry.partition(" §")
            fpart = fpart.split(" (")[0].strip()
            exists = bool(list(ROOT.glob(fpart))) if "*" in fpart else (ROOT / fpart).exists()
            sec_ok = None
            if sec and exists and fpart.endswith(".md") and "*" not in fpart:
                text = (ROOT / fpart).read_text(encoding="utf-8")
                sec_ok = any(sec.split()[0] in ln for ln in text.splitlines() if ln.startswith("#"))
            checks.append({"entry": entry, "file_exists": exists, "section_found": sec_ok})
        out["row_file_checks"][r["id"]] = checks
    # per-metric: does the source file exist and does the value resolve?
    cache: dict[str, Any] = {}
    for r in rows:
        for m in r["metrics"]:
            sf = m["source_file"]
            path = ROOT / sf
            if not path.exists():
                out["metrics_resolution"]["missing_source_file"].append(
                    {"row": r["id"], "metric": m["name"], "source_file": sf}
                )
                continue
            if sf.endswith(".md") or sf.endswith(".py"):
                out["metrics_resolution"]["md_or_text_sources"] += 1
                continue
            if sf not in cache:
                try:
                    cache[sf] = json.loads(path.read_text(encoding="utf-8"))
                except Exception:  # noqa: BLE001
                    cache[sf] = None
            doc = cache[sf]
            if doc is None:
                out["metrics_resolution"]["json_unresolved"] += 1
                continue
            ok, val = _resolve_json_path(doc, m["source_path"].split()[0])
            if ok and isinstance(val, (int, float)) and abs(float(val) - float(m["value"])) <= 1e-9 * max(1.0, abs(float(m["value"]))):
                out["metrics_resolution"]["json_resolved"] += 1
            else:
                out["metrics_resolution"]["json_unresolved"] += 1
                if len(out["metrics_resolution"]["unresolved_examples"]) < 12:
                    out["metrics_resolution"]["unresolved_examples"].append(
                        {"row": r["id"], "metric": m["name"], "source_file": sf, "source_path": m["source_path"]}
                    )
    # spot-check the four blocked rows plus two quantified ones
    for rid in blocked + ["R05", "R16"]:
        r = next(x for x in rows if x["id"] == rid)
        out["spot_checks"][rid] = {
            "source": r["source"],
            "status": r["status"],
            "evidence_grade": r["evidence_grade"],
            "ch_verdict": r["ch_verdict"],
            "files": r["files"],
            "files_all_exist": all(c["file_exists"] for c in out["row_file_checks"][rid]),
            "quantified": r["quantified"],
            "n_metrics": len(r["metrics"]),
        }
    # regenerate the budget into a temporary directory and compare
    tmp = Path(tempfile.mkdtemp(prefix="chsp1_budget_"))
    launcher = (
        "import sys\n"
        "from pathlib import Path\n"
        "sys.path.insert(0, sys.argv[1])\n"
        "import sp1_build_budget as b\n"
        "real = str(b.DOCS)\n"
        "tmp = Path(sys.argv[2])\n"
        "class P:\n"
        "    def __init__(self, real_rel, tmp_rel): self.real_rel = str(real_rel); self.tmp_rel = str(tmp_rel)\n"
        "    def _r(self): return Path(self.real_rel)\n"
        "    def _t(self): return Path(self.tmp_rel)\n"
        "    def read_text(self, *a, **k): return self._r().read_text(*a, **k)\n"
        "    def read_bytes(self, *a, **k): return self._r().read_bytes(*a, **k)\n"
        "    def write_text(self, text, *a, **k): return self._t().write_text(text, *a, **k)\n"
        "    def exists(self): return self._r().exists()\n"
        "    def is_file(self): return self._r().is_file()\n"
        "class D:\n"
        "    def __init__(self, r, t): self.r = str(r); self.t = str(t)\n"
        "    def __truediv__(self, other): return P(Path(self.r) / other, Path(self.t) / other)\n"
        "    def __str__(self): return self.r\n"
        "b.DOCS = D(real, tmp)\n"
        "b.main()\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", launcher, str(ROOT / "tools" / "suboff_accuracy"), str(tmp)],
        capture_output=True, text=True, timeout=600, cwd=str(ROOT),
    )
    gen_json = tmp / "SP1_error_budget.json"
    gen_md = tmp / "SP1_error_budget.md"
    out["generator"] = {
        "rc": proc.returncode,
        "stdout": proc.stdout.strip()[:200],
        "stderr_tail": proc.stderr.strip().splitlines()[-1] if proc.stderr.strip() else "",
        "json_generated": gen_json.exists(),
        "md_generated": gen_md.exists(),
    }
    if gen_json.exists():
        a = json.loads(gen_json.read_text(encoding="utf-8"))
        b = json.loads(budget_path.read_text(encoding="utf-8"))
        # ignore the timestamp field if it is present and volatile
        diffs = []
        for key in sorted(set(a) | set(b)):
            if key == "generated_utc":
                continue
            if a.get(key) != b.get(key):
                diffs.append(key)
        out["generator"]["json_equal_ignoring_generated_utc"] = not diffs
        out["generator"]["json_diff_keys"] = diffs
    if gen_md.exists():
        a = gen_md.read_text(encoding="utf-8")
        b = (DOCS / "SP1_error_budget.md").read_text(encoding="utf-8")
        al, bl = a.splitlines(), b.splitlines()
        mask = lambda ln: "" if ln.startswith("Generated ") else ln  # noqa: E731
        out["generator"]["md_equal"] = a == b
        out["generator"]["md_equal_excluding_timestamp"] = (
            [mask(x) for x in al] == [mask(x) for x in bl]
        )
        out["generator"]["md_line_counts"] = [len(al), len(bl)]
        out["generator"]["md_differing_lines_excluding_timestamp"] = sum(
            1 for x, y in zip(al, bl) if mask(x) != mask(y)
        )
    # clean the temp outputs by moving them out of the way (no deletion needed)
    return out


# ---------------------------------------------------------------------------
# K10  prereg blind interval and falsification condition
# ---------------------------------------------------------------------------
def k10() -> dict[str, Any]:
    pre = json.loads((DOCS / "SP1_prereg.json").read_text(encoding="utf-8"))
    blind = pre["confirmation_run"]["blind_prediction"]
    interval = blind["interval"]
    beta = 0.1167
    factor = 1.0 / (1.0 - beta) ** 2
    lo = 0.0030 / factor
    hi = 0.0032
    beta2 = 0.02
    factor2 = 1.0 / (1.0 - beta2) ** 2
    enl_lo = 0.0030 / factor2
    enl_hi = 0.0032 * 1.03
    out: dict[str, Any] = {
        "beta": beta,
        "blockage_factor": factor,
        "recomputed_interval": [lo, hi],
        "reported_interval": interval,
        "rel_diff_lo": (lo - interval[0]) / interval[0],
        "rel_diff_hi": (hi - interval[1]) / interval[1],
        "rel_pct_vs_ct_ref": [
            100.0 * (lo - CT_REF) / CT_REF,
            100.0 * (hi - CT_REF) / CT_REF,
        ],
        "reported_rel_pct": blind["interval_rel_pct"],
        "rel_pct_vs_sp1_ct_alt": [
            100.0 * (lo - SP1_CT_ALT) / SP1_CT_ALT,
            100.0 * (hi - SP1_CT_ALT) / SP1_CT_ALT,
        ],
        "enlarged_recomputed": [enl_lo, enl_hi],
        "enlarged_reported": blind["enlarged_domain_interval"],
        "enlarged_rel_diff": [
            (enl_lo - blind["enlarged_domain_interval"][0]) / blind["enlarged_domain_interval"][0],
            (enl_hi - blind["enlarged_domain_interval"][1]) / blind["enlarged_domain_interval"][1],
        ],
        "falsification_condition": pre["falsification_condition"],
        "predicted_magnitude": pre["predicted_magnitude"],
    }
    # gate constants from the predeclared module (textual read, no import)
    src = (ROOT / "tools" / "suboff_accuracy" / "sp1_period2.py").read_text(encoding="utf-8")
    consts = {}
    for ln in src.splitlines():
        if ln.startswith("GATE_"):
            name, _, val = ln.partition("=")
            consts[name.strip()] = val.strip()
    out["gate_constants"] = consts
    out["falsification_thresholds_in_gate_constants"] = {
        "dk_e_odd_even_1e-3": consts.get("GATE_ODD_EVEN_REL") == "1.0e-3",
        "growth_0.002_is_in_gate_constants": any("2.0e-3" in v for v in consts.values()),
    }
    return out


# ---------------------------------------------------------------------------
# K11  compute budget: throughput point conditions and D1 job split
# ---------------------------------------------------------------------------
def k11() -> dict[str, Any]:
    h3 = DOCS / "H3R2_results"
    recs = {}
    for name in ("sah3r2_L60_tau1e-5", "sah3r2_re1e6_ma01", "sah3r2_re1e6_ma01_fp64"):
        d = json.loads((h3 / f"{name}.json").read_text(encoding="utf-8"))
        recs[name] = {
            "L": d["configuration"]["L"],
            "grid": d["configuration"]["grid"],
            "precision": d["configuration"]["precision"],
            "tau": d["configuration"]["tau"],
            "collision_kernel": d["configuration"]["collision_kernel"],
            "steps_completed": d["result"]["steps_completed"],
            "wall_s": d["result"]["wall_s"],
            "s_per_step": d["result"]["s_per_step"],
            "threads_recorded": d["configuration"].get("threads"),
            "cores_recorded": d["configuration"].get("cores"),
            "configuration_keys": sorted(d["configuration"].keys()),
        }
    l60_fp32 = recs["sah3r2_L60_tau1e-5"]["s_per_step"]
    fp64_over_fp32 = recs["sah3r2_re1e6_ma01_fp64"]["s_per_step"] / recs["sah3r2_re1e6_ma01"]["s_per_step"]
    l60_fp64_est = l60_fp32 * fp64_over_fp32
    out: dict[str, Any] = {
        "records": recs,
        "sp1_used_l60_s_per_step": 0.2137,
        "sp1_used_l60_s_per_step_precise": l60_fp32,
        "sp1_l60_precision": recs["sah3r2_L60_tau1e-5"]["precision"],
        "fp64_over_fp32_measured_at_L90": fp64_over_fp32,
        "l60_fp64_estimated_s_per_step": l60_fp64_est,
        "sp1_container_l30_7thread_fp32_s_per_step": load("E0b_L30_base")["run"]["s_per_step"],
        "sp1_container_l60_7thread_fp32_s_per_step": load("E0_L60_base")["run"]["s_per_step"],
    }
    cells_l60 = 120 * 60 * 60
    cells_l30 = 60 * 30 * 30
    out["per_cell_s_per_step"] = {
        "h3r2_L60_fp32": l60_fp32 / cells_l60,
        "h3r2_L90_fp32": recs["sah3r2_re1e6_ma01"]["s_per_step"] / (180 * 90 * 90),
        "sp1_L30_fp32_7thread": out["sp1_container_l30_7thread_fp32_s_per_step"] / cells_l30,
        "ratio_sp1_L30_over_h3r2_L60": (out["sp1_container_l30_7thread_fp32_s_per_step"] / cells_l30)
        / (l60_fp32 / cells_l60),
    }
    # D1 job split
    d1 = {}
    for arm, rate in (("fp64_arms", l60_fp64_est), ("fp32_arm", l60_fp32)):
        for steps in (2000, 4000):
            d1[f"{arm}_{steps}steps_s"] = steps * rate
        d1[f"{arm}_jobs_at_900s"] = math.ceil(4000 * rate / 900.0)
        d1[f"{arm}_steps_per_900s_job"] = int(900.0 / rate)
    out["d1_split"] = d1
    out["sp1_d1_claim"] = "2 jobs of ~420 s per arm at L=60, 16 cores, 4000 steps"
    # D3 (confirmation arm A, L=90 fp64, 21000 steps)
    out["d3"] = {
        "steps": 21000,
        "sp1_claimed_wall_s": 3073,
        "sp1_claimed_jobs": 4,
        "fp64_measured_l90_s_per_step": recs["sah3r2_re1e6_ma01_fp64"]["s_per_step"],
        "wall_s_at_fp64_rate": 21000 * recs["sah3r2_re1e6_ma01_fp64"]["s_per_step"],
        "jobs_at_900s_at_fp64_rate": math.ceil(21000 * recs["sah3r2_re1e6_ma01_fp64"]["s_per_step"] / 900.0),
    }
    # D2 (L=30 fp64, 8 cores, 1000 steps)
    est_l30_fp64 = out["sp1_container_l30_7thread_fp32_s_per_step"] * fp64_over_fp32
    out["d2"] = {
        "steps": 1000,
        "sp1_claimed_wall_s": 200,
        "estimated_l30_fp64_s_per_step": est_l30_fp64,
        "estimated_wall_s": 1000 * est_l30_fp64,
    }
    # D4 (L=120, 28000 steps)
    out["d4"] = {
        "steps": 28000,
        "sp1_claimed_wall_s": 9711,
        "sp1_claimed_jobs": 11,
        "note": "scaled from the fp32 L=90 point; fp64 has no L=120 measurement",
    }
    return out


# ---------------------------------------------------------------------------
# K12  completion-level labelling and over-claim check
# ---------------------------------------------------------------------------
def k12() -> dict[str, Any]:
    text = (DOCS / "SP1_synthesis.md").read_text(encoding="utf-8")
    lines = text.splitlines()
    honest_fail_lines = [ln.strip() for ln in lines if "HONEST-FAIL" in ln]
    # section 6 table
    sec6 = []
    inside = False
    for ln in lines:
        if ln.startswith("## 6."):
            inside = True
            continue
        if inside and ln.startswith("## "):
            break
        if inside and ln.strip().startswith("|") and not ln.strip().startswith("|---"):
            sec6.append(ln.strip())
    levels = {}
    for row in sec6[1:]:
        cells = [c.strip() for c in row.strip("|").split("|")]
        if len(cells) >= 3:
            levels[cells[0]] = {"level": cells[1], "evidence": cells[2]}
    # "eliminat*" words used around the instability / E7
    elim_lines = [
        {"line": i + 1, "text": ln.strip()}
        for i, ln in enumerate(lines)
        if ("eliminat" in ln.lower() or "removes the period-2" in ln.lower())
    ]
    e7_lines = [{"line": i + 1, "text": ln.strip()} for i, ln in enumerate(lines) if "E7" in ln]
    out: dict[str, Any] = {
        "honest_fail_present": bool(honest_fail_lines),
        "honest_fail_lines": honest_fail_lines,
        "section6_rows": levels,
        "section6_row_count": len(levels),
        "elimination_word_lines": elim_lines,
        "e7_lines": e7_lines,
        "reports_elimination_achieved": any(
            "not achieved" in v["level"] for v in levels.values()
        ),
        "pending_independent_review_stated": "Pending independent review" in text,
    }
    return out


# ---------------------------------------------------------------------------
# K13  SP1 self-limitations: E2a validity, E0 length, E4/E6/E2b not run
# ---------------------------------------------------------------------------
def k13() -> dict[str, Any]:
    e2a = load("E2a_L30_nu3")
    e0b = load("E0b_L30_base")
    e0 = load("E0_L60_base")
    cfg = e2a["configuration"]
    block = int(e2a["analysis"]["roi_field"]["ux"]["blocks"]["block"])
    rms = e2a["analysis"]["roi_field"]["ux"]["blocks"]["mode_rms_per_block"]
    fit = loglin_fit(rms[-4:], block)
    out: dict[str, Any] = {
        "E2a": {
            "nu_scale": cfg.get("nu_scale"),
            "collision_nu": cfg["collision_nu"],
            "tau_minus_half": cfg["tau_minus_half"],
            "tau": cfg["tau"],
            "precision": cfg["precision"],
            "nu_over_baseline": cfg["collision_nu"] / e0b["configuration"]["collision_nu"],
            "ux_last4_growth_rate": fit["rate_per_step"],
            "ux_last4_r2": fit["r2"],
            "steps_completed": e2a["run"]["steps_completed"],
            "stored_ux_late_rate": e2a["analysis"]["roi_field"]["ux"]["blocks"]["late_growth_rate_per_step"],
            "stored_rho_late_rate": e2a["analysis"]["roi_field"]["rho"]["blocks"]["late_growth_rate_per_step"],
        },
        "E0": {
            "steps_completed": e0["run"]["steps_completed"],
            "L": e0["configuration"]["L"],
            "grid": e0["configuration"]["grid"],
            "flow_through_steps": e0["analysis"]["gate"]["flow_through_steps"],
            "flow_throughs_completed": e0["analysis"]["gate"]["flow_throughs_completed"],
            "sustained_two_flow_throughs": e0["analysis"]["gate"]["sustained_two_flow_throughs"],
            "dke_odd_even_rel": e0["analysis"]["gate"]["full_window"]["dke_odd_even_rel"],
            "s_per_step": e0["run"]["s_per_step"],
        },
        "E0b_reference": {
            "steps_completed": e0b["run"]["steps_completed"],
            "flow_throughs_completed": e0b["analysis"]["gate"]["flow_throughs_completed"],
            "sustained_two_flow_throughs": e0b["analysis"]["gate"]["sustained_two_flow_throughs"],
        },
    }
    # X17 fp32 floor at the E2a viscosity (delta = 3 * baseline tau-0.5)
    x17 = json.loads((DOCS / "X17_fp32_viscosity_recovery.json").read_text(encoding="utf-8"))
    ulp = float(x17["operator"]["ulp_of_equilibrium_population"])
    delta_e2a = float(cfg["tau_minus_half"])
    floor_analytic = ulp / (4.0 * delta_e2a * 0.25)
    rows = x17["config_table"]
    deltas = np.array([float(r["delta"]) for r in rows])
    floors = np.array([float(r["amplitude_floor"]["eps_floor"]) for r in rows])
    slope, intercept = np.polyfit(np.log10(deltas), np.log10(floors), 1)
    floor_fit = float(10.0 ** (slope * math.log10(delta_e2a) + intercept))
    physical = 5.223e-03  # X17 section 4 anchor shear-wave stress-mode amplitude
    out["E2a"]["fp32_floor_at_e2a_tau_analytic"] = floor_analytic
    out["E2a"]["fp32_floor_at_e2a_tau_fit"] = floor_fit
    out["E2a"]["x17_physical_shear_amplitude"] = physical
    out["E2a"]["physical_over_floor_analytic"] = physical / floor_analytic
    out["E2a"]["physical_over_floor_fit"] = physical / floor_fit
    out["E2a"]["fp32_stall_expected_at_e2a_tau"] = bool(physical < floor_analytic)
    out["E2a"]["anchor_delta"] = 9.272774105228976e-07
    out["E2a"]["e2a_delta_over_anchor_delta"] = delta_e2a / 9.272774105228976e-07

    synth = (DOCS / "SP1_synthesis.md").read_text(encoding="utf-8")
    out["synthesis_mentions"] = {
        "E4_not_run": "E4" in synth and "not run" in synth,
        "E6_not_run": "E6" in synth and "budget exhausted" in synth,
        "E2b_not_run": "E2b" in synth,
        "E2a_invalid_stated": "invalid as a viscosity test" in synth,
    }
    return out


SECTIONS = {
    "K1": k1,
    "K2": k2,
    "K3": k3,
    "K4": k4,
    "K5": k5,
    "K6": k6,
    "K7": k7,
    "K8": k8,
    "K9": k9,
    "K10": k10,
    "K11": k11,
    "K12": k12,
    "K13": k13,
}


def run(selected: list[str] | None = None) -> dict[str, Any]:
    out: dict[str, Any] = {
        "schema": "suboff-accuracy/CHSP1_recompute/v1",
        "lane": "CH-SP1",
        "target": "SP1 (PR #4665) synthesis claims K1-K13",
        "method": (
            "independent recomputation from docs/suboff_accuracy/SP1_data/*.json, "
            "SP1_error_budget.json, SP1_prereg.json, H3R2_results/*.json and src/; "
            "no sp1_period2 / sp1_micro statistics helper imported"
        ),
        "ct_exp_reference_used": CT_REF,
        "sections": {},
    }
    for key, fn in SECTIONS.items():
        if selected and key not in selected:
            continue
        try:
            out["sections"][key] = fn()
        except Exception as exc:  # noqa: BLE001 - record and continue
            out["sections"][key] = {"error": exc.__class__.__name__, "detail": str(exc)[:300]}
    return out


def main() -> int:
    selected = [a for a in sys.argv[1:] if a.startswith("K")] or None
    result = run(selected)
    if selected is None:
        OUT.write_text(json.dumps(result, indent=1, sort_keys=False) + "\n", encoding="utf-8")
        print(f"wrote {OUT.relative_to(ROOT)} ({OUT.stat().st_size} bytes)")
    else:
        print(json.dumps(result, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
