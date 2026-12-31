"""Unit tests for the SP1 micro-run driver (no LBM time stepping)."""
from __future__ import annotations

import math
import os
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))

import sp1_micro as sm  # noqa: E402
import sp1_period2 as p2  # noqa: E402


def test_channel_mask_has_two_flat_walls():
    solid, stats = sm._channel_mask(nx=16, ny=12, nz=8)
    assert solid.shape == (8, 12, 16)
    assert solid.dtype == torch.bool
    assert bool(solid[:, 2:4, :].all())
    assert bool(solid[:, 8:10, :].all())
    assert not bool(solid[:, 4:8, :].any())
    assert stats["geometry"] == "channel"


def _recorder_with_synthetic_history(steps=200, period2=True, grid=(6, 8, 12)):
    rec = sm.Recorder(
        u_lu=0.05,
        denominator=1.0,
        budget_s=1e9,
        roi_margin=2,
        max_roi_cells=10**6,
        steps_planned=steps,
    )
    solid = torch.zeros(grid, dtype=torch.bool)
    solid[2:4, 3:5, 4:8] = True
    rec._prepare(solid)
    t = np.arange(steps)
    alt = (-1.0) ** t if period2 else np.zeros(steps)
    rec.ke_roi = list(10.0 + (0.2 if period2 else 0.0) * alt)
    rec.ke_total = list(100.0 + 0.0 * t)
    rec.rho_roi_mean = list(1.0 + (1e-3 if period2 else 0.0) * alt)
    rec.rho_far_mean = list(1.0 + 0.0 * t)
    rec.ux_roi_mean = list(0.05 + (1e-4 if period2 else 0.0) * alt)
    rec.ct_cv = list(0.1 + (2.0 if period2 else 0.0) * alt)
    rec.ct_me = list(0.1 + 0.0 * t)
    rec.ct_fric = list(0.01 + 0.0 * t)
    rec.ct_bfl = list(0.01 + 0.0 * t)
    nz, ny, nx = grid
    ii, jj, kk = np.meshgrid(np.arange(nz), np.arange(ny), np.arange(nx), indexing="ij")
    par = np.where(((ii + jj + kk) % 2) == 0, 1.0, -1.0)
    if period2:
        rho = 1.0 + 1e-3 * par[None, ...] * alt[:, None, None, None]
        ux = 0.05 + 1e-4 * par[None, ...] * alt[:, None, None, None]
    else:
        rho = 1.0 + 0.01 * np.sin(2.0 * math.pi * kk / nx)[None, ...] * np.ones(
            (steps, 1, 1, 1)
        )
        ux = 0.05 + 0.0 * rho
    rec.rho_field = [rho[i].astype(np.float32) for i in range(steps)]
    rec.ux_field = [ux[i].astype(np.float32) for i in range(steps)]
    for i in range(steps):
        rec._acc["rho_par"] += (1.0 if i % 2 == 0 else -1.0) * torch.tensor(
            rho[i], dtype=torch.float64
        )
        rec._acc["rho_s1"] += torch.tensor(rho[i], dtype=torch.float64)
        rec._acc["rho_s2"] += torch.tensor(rho[i], dtype=torch.float64) ** 2
        rec._acc["ux_par"] += (1.0 if i % 2 == 0 else -1.0) * torch.tensor(
            ux[i], dtype=torch.float64
        )
        rec._acc["ux_s1"] += torch.tensor(ux[i], dtype=torch.float64)
        rec._acc["ux_s2"] += torch.tensor(ux[i], dtype=torch.float64) ** 2
    par_last = 1.0 if ((steps - 1) % 2 == 0) else -1.0
    rec._acc_last["rho_par"] = par_last * torch.tensor(rho[-1], dtype=torch.float64)
    rec._acc_last["ux_par"] = par_last * torch.tensor(ux[-1], dtype=torch.float64)
    rec.steps = steps
    return rec, solid


def test_prepare_roi_and_links():
    rec, solid = _recorder_with_synthetic_history(steps=20)
    z, y, x = rec.roi
    assert 0 <= z.start < z.stop <= solid.shape[0]
    assert 0 <= y.start < y.stop <= solid.shape[1]
    assert 0 <= x.start < x.stop <= solid.shape[2]
    # links exist only where a solid cell has a fluid neighbour
    for link in rec.links:
        assert bool((link & ~solid).sum() == 0)
    assert sum(int(link.sum()) for link in rec.links) > 0
    assert int(rec.near.sum()) > 0


def test_analyse_flags_period2_history():
    rec, _ = _recorder_with_synthetic_history(period2=True)
    out = sm.analyse(rec, flow_through_steps=50.0)
    assert out["series"]["ke_roi"]["full_window"]["label"] == "period2"
    assert out["series"]["ct_cv"]["full_window"]["label"] == "period2"
    assert out["series"]["ct_me"]["full_window"]["label"] != "period2"
    assert out["gate"]["full_window"]["pass"] is False
    assert out["gate"]["pass"] is False
    assert out["gate"]["sustained_two_flow_throughs"] is True
    assert out["roi_field"]["rho"]["sign_flip"]["active_flip_rate"] > 0.99
    assert out["roi_field"]["rho"]["parity"]["parity_fraction"] > 0.99
    assert out["roi_field"]["rho"]["blocks"]["last_block_parity"]["parity_fraction"] > 0.99
    assert out["roi_field"]["rho"]["blocks"]["last_two_block_coherence"] > 0.99
    assert out["full_domain_nyquist"]["rho"]["parity"]["parity_fraction"] > 0.99


def test_analyse_passes_gate_on_smooth_history():
    rec, _ = _recorder_with_synthetic_history(period2=False)
    out = sm.analyse(rec, flow_through_steps=50.0)
    assert out["series"]["ke_roi"]["full_window"]["label"] != "period2"
    assert out["gate"]["full_window"]["pass"] is True
    assert out["gate"]["late_half"]["pass"] is True
    assert out["gate"]["pass"] is True
    assert out["roi_field"]["rho"]["sign_flip"]["active_flip_rate"] is None
    assert out["roi_field"]["rho"]["blocks"]["n_blocks"] >= 2


def test_full_domain_map_is_unbiased_for_odd_step_counts():
    # a pure period-2 field with an odd number of recorded steps: the
    # full-domain accumulator map must equal the stored-field map
    rec, _ = _recorder_with_synthetic_history(steps=201, period2=True)
    out = sm.analyse(rec, flow_through_steps=50.0)
    roi = out["roi_field"]["rho"]["rms_nyquist_amplitude_fluid"]
    full = out["full_domain_nyquist"]["rho"]["far_field"]["rms_nyquist_amplitude"]
    # stored fields are float32, the accumulator is float64
    assert full == pytest.approx(roi, rel=1e-4)
    assert out["full_domain_nyquist"]["rho"]["parity"]["parity_fraction"] > 0.99


def test_gate_requires_two_flow_throughs():
    rec, _ = _recorder_with_synthetic_history(steps=200, period2=False)
    out = sm.analyse(rec, flow_through_steps=500.0)
    assert out["gate"]["full_window"]["pass"] is True
    assert out["gate"]["sustained_two_flow_throughs"] is False
    assert out["gate"]["pass"] is False


def test_time_budget_raises_before_calling_observer():
    rec = sm.Recorder(u_lu=0.05, denominator=1.0, budget_s=-1.0, roi_margin=2, max_roi_cells=10)
    with pytest.raises(sm._TimeBudget):
        rec._observer(None, None, None, None, solid=torch.zeros((4, 4, 4), dtype=torch.bool))


def test_region_stats_active_fraction():
    amp = np.array([1.0, 0.0, 0.5, 0.1])
    resid = np.array([0.1, 0.1, 0.1, 0.1])
    mask = np.array([True, True, True, False])
    out = sm._region_stats(amp, resid, mask)
    assert out["n_cells"] == 3
    assert out["active_cell_fraction"] == pytest.approx(2.0 / 3.0)
    assert sm._region_stats(amp, resid, np.zeros(4, dtype=bool))["n_cells"] == 0


def test_gate_thresholds_are_predeclared_constants():
    assert p2.GATE_ODD_EVEN_REL == 1e-3
    assert p2.GATE_NYQUIST_AMP_REL == 1e-3
    assert p2.GATE_NYQUIST_TO_NEXT == 3.0
