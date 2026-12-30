"""Tests for the SUBOFF AD drag-gradient window-stationarity study.

The study script is imported by path so the tests exercise its real functions (window
slice of the drag loss, AD window gradients, Richardson FD, summary metrics) on a tiny
container-scale configuration, plus the synthetic-metric logic directly.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest
import torch

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "examples" / "theme-adapp-1230-1842-72_grad_window_stationarity.py"
SPEC = importlib.util.spec_from_file_location("adapp_grad_window", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)

from tensorlbm.diff_voxelize import DIFF_PARAM_NAMES  # noqa: E402
from tensorlbm.suboff_ad import suboff_bare_hull_rollout, suboff_drag_loss  # noqa: E402


@pytest.fixture(scope="module")
def tiny():
    """L=12 production chain, 6 steps, probes from step 0."""
    cfg = MODULE.make_config(12.0, 6)
    geom = MODULE.build_geometry(cfg)
    run = suboff_bare_hull_rollout(geom, cfg)
    return cfg, geom, run


# --------------------------------------------------------------------------- windows


def test_window_starts_grid() -> None:
    assert MODULE.window_starts(24, 6, 3) == [0, 3, 6, 9, 12, 15, 18]
    assert MODULE.window_starts(24, 8, 8) == [0, 8, 16]
    assert MODULE.window_starts(24, 24, 1) == [0]
    with pytest.raises(ValueError):
        MODULE.window_starts(8, 9, 1)
    with pytest.raises(ValueError):
        MODULE.window_starts(8, 4, 0)


def test_window_drag_loss_full_window_matches_production(tiny) -> None:
    cfg, _geom, run = tiny
    assert len(run.probes) == cfg.n_steps
    full = MODULE.window_drag_loss(run, cfg, 0, len(run.probes))
    production = suboff_drag_loss(run, cfg)
    assert torch.equal(full, production)


def test_window_drag_loss_window_slices_are_contiguous_means(tiny) -> None:
    cfg, _geom, run = tiny
    first = MODULE.window_drag_loss(run, cfg, 0, 2)
    last = MODULE.window_drag_loss(run, cfg, 2, 2)
    both = MODULE.window_drag_loss(run, cfg, 0, 4)
    # the 4-step window mean is the mean of its two 2-step window means
    assert float(both) == pytest.approx(0.5 * (float(first) + float(last)), rel=1e-14)


def test_window_drag_loss_rejects_bad_window(tiny) -> None:
    cfg, _geom, run = tiny
    with pytest.raises(ValueError):
        MODULE.window_drag_loss(run, cfg, -1, 2)
    with pytest.raises(ValueError):
        MODULE.window_drag_loss(run, cfg, 0, 0)
    with pytest.raises(ValueError):
        MODULE.window_drag_loss(run, cfg, cfg.n_steps - 1, 2)


# ------------------------------------------------------------------- AD vs FD, tiny case


def test_ad_window_gradients_match_fd_on_tiny_case(tiny) -> None:
    cfg, _geom, _run = tiny
    starts = [0, 2]
    length = 3
    ad, losses = MODULE.ad_window_gradients(cfg, starts, length)
    assert set(ad) == set(starts) and set(losses) == set(starts)
    fd = MODULE.fd_window_gradients(cfg, starts, length, h=5e-3, params=["r_over_l"])
    for start in starts:
        a = ad[start]["r_over_l"]
        f = fd[start]["r_over_l"]
        assert abs(f["plain_half"] - a) <= 10.0 * abs(f["plain_h"] - a)
        rel = abs(a - f["richardson"]) / abs(f["richardson"])
        assert rel <= 1e-6, f"window {start}: AD {a!r} vs FD {f['richardson']!r} rel={rel:.3e}"


def test_ad_window_gradients_are_deterministic(tiny) -> None:
    cfg, _geom, _run = tiny
    first, losses_a = MODULE.ad_window_gradients(cfg, [0, 3], 3)
    second, losses_b = MODULE.ad_window_gradients(cfg, [0, 3], 3)
    assert losses_a == losses_b
    for start in (0, 3):
        for name in DIFF_PARAM_NAMES:
            assert first[start][name] == second[start][name]


def test_zero_gradient_parameters_stay_zero(tiny) -> None:
    """Sail/fin multipliers do not enter the bare-hull weight: AD and FD are both exactly 0."""
    cfg, _geom, _run = tiny
    starts = [0]
    ad, _losses = MODULE.ad_window_gradients(cfg, starts, 3)
    fd = MODULE.fd_window_gradients(cfg, starts, 3, h=5e-3, params=["sail_scale", "fin_scale"])
    for name in ("sail_scale", "fin_scale", "sail_x_mult"):
        assert ad[0][name] == 0.0
    for name in ("sail_scale", "fin_scale"):
        assert fd[0][name]["richardson"] == 0.0
        assert fd[0][name]["plain_h"] == 0.0
        assert fd[0][name]["plain_half"] == 0.0


def test_fd_unknown_parameter_rejected(tiny) -> None:
    cfg, _geom, _run = tiny
    with pytest.raises(ValueError):
        MODULE.fd_window_gradients(cfg, [0], 3, params=["not_a_param"])


# ------------------------------------------------------------------------ synthetic metrics


def _fake(name: str, value: float) -> dict[str, float]:
    return {n: (value if n == name else 0.0) for n in DIFF_PARAM_NAMES}


def test_kendall_tau_extremes() -> None:
    assert MODULE.kendall_tau([1.0, 2.0, 3.0], [1.0, 2.0, 3.0]) == 1.0
    assert MODULE.kendall_tau([1.0, 2.0, 3.0], [3.0, 2.0, 1.0]) == -1.0
    assert MODULE.kendall_tau([1.0], [2.0]) == 1.0
    assert MODULE.kendall_tau([1.0, 1.0], [2.0, 3.0]) == 0.0


def test_summarize_reports_drift_and_no_stabilisation() -> None:
    starts = [0, 4, 8]
    params = ["r_over_l"]
    ad = {"0": _fake("r_over_l", -100.0), "4": _fake("r_over_l", -50.0),
          "8": _fake("r_over_l", -40.0)}
    fd = {k: {n: v for n, v in row.items() if n == "r_over_l"} for k, row in ad.items()}
    losses = {"0": 1.0, "4": 2.0, "8": 3.0}
    out = MODULE.summarize(starts, 4, ad, fd, losses, params=params)
    drift = out["drift"]["r_over_l"]["by_start"]
    assert drift["0"] == pytest.approx(1.5)
    assert drift["4"] == pytest.approx(0.25)
    assert drift["8"] == pytest.approx(0.0)
    assert out["first_within_band_start"]["r_over_l"] == 8  # only the reference itself
    # the window before the reference (-50 vs -40) is 25% away: not stabilised
    assert out["stabilized_within_span"]["r_over_l"] is False
    assert out["earliest_all_stable_start"] is None
    assert out["adjacent_window_change"]["r_over_l"]["0->4"] == pytest.approx(0.5)
    assert out["ad_fd_max_rel_err"] == 0.0
    assert out["considered_params"] == ["r_over_l"]


def test_summarize_marks_stabilised_when_previous_window_inside_band() -> None:
    starts = [0, 4, 8]
    params = ["r_over_l"]
    ad = {"0": _fake("r_over_l", -100.0), "4": _fake("r_over_l", -41.0),
          "8": _fake("r_over_l", -40.0)}
    fd = ad
    out = MODULE.summarize(starts, 4, ad, fd, {"0": 1, "4": 2, "8": 3}, params=params)
    assert out["stabilized_within_span"]["r_over_l"] is True
    assert out["first_within_band_start"]["r_over_l"] == 4
    assert out["earliest_all_stable_start"] == 4


def test_summarize_flags_ad_fd_mismatch_and_ignores_zero_gradient() -> None:
    starts = [0]
    params = ["r_over_l", "fin_scale"]
    ad = {"0": {"r_over_l": -10.0, "fin_scale": 0.0}}
    fd = {"0": {"r_over_l": -10.0 * (1.0 + 2e-6), "fin_scale": 0.0}}
    out = MODULE.summarize(starts, 4, ad, fd, {"0": 1.0}, params=params)
    row = out["rows"][0]
    assert row["pass_rtol"]["r_over_l"] is False
    assert row["rel_err"]["r_over_l"] == pytest.approx(2e-6, rel=1e-4)
    assert row["rel_err"]["fin_scale"] is None and row["pass_rtol"]["fin_scale"] is None
    assert out["ad_fd_max_rel_err"] == pytest.approx(2e-6, rel=1e-4)
    assert out["considered_params"] == ["r_over_l"]
    assert out["drift"]["fin_scale"]["by_start"]["0"] is None


def test_summarize_ranking_tau_on_synthetic_swap() -> None:
    starts = [0, 4]
    params = ["r_over_l", "nose_len_mult"]
    ad = {"0": {"r_over_l": -10.0, "nose_len_mult": -1.0},
          "4": {"r_over_l": -1.0, "nose_len_mult": -10.0}}
    fd = ad
    out = MODULE.summarize(starts, 4, ad, fd, {"0": 1.0, "4": 2.0}, params=params)
    assert out["kendall_tau_vs_last"]["4"] == 1.0
    assert out["kendall_tau_vs_last"]["0"] == -1.0


# ------------------------------------------------------------------------- CLI stages


def test_summary_stage_cli_roundtrip(tmp_path: Path) -> None:
    ad = {
        "schema": MODULE.SCHEMA,
        "stage": "ad",
        "config": {"window_length": 4, "n_steps": 8, "L": 12.0},
        "starts": [0, 4],
        "ad": {"0": _fake("r_over_l", -9.0), "4": _fake("r_over_l", -8.0)},
        "losses": {"0": 1.0, "4": 2.0},
        "timing": {"ad_s": 0.0},
    }
    fd_row = {"0": {"r_over_l": {"plain_h": -9.0, "plain_half": -9.0, "richardson": -9.0}},
              "4": {"r_over_l": {"plain_h": -8.0, "plain_half": -8.0, "richardson": -8.0}}}
    fd = {
        "schema": MODULE.SCHEMA,
        "stage": "fd",
        "config": {"window_length": 4, "n_steps": 8, "L": 12.0},
        "starts": [0, 4],
        "params": ["r_over_l"],
        "fd": fd_row,
        "timing": {"fd_s": 0.0},
    }
    ad_path, fd_path, out_path = tmp_path / "ad.json", tmp_path / "fd.json", tmp_path / "out.json"
    ad_path.write_text(json.dumps(ad), encoding="utf-8")
    fd_path.write_text(json.dumps(fd), encoding="utf-8")
    rc = MODULE.main(["--stage", "summary", "--ad", str(ad_path), "--fd", str(fd_path),
                      "--out", str(out_path)])
    assert rc == 0
    payload = json.loads(out_path.read_text(encoding="utf-8"))
    assert payload["schema"] == MODULE.SCHEMA
    assert payload["stage"] == "summary"
    assert payload["fd_params"] == ["r_over_l"]
    assert payload["ad_fd_max_rel_err"] == 0.0
    assert payload["rows"][0]["fd_plain_h"]["r_over_l"] == -9.0
    assert payload["earliest_all_stable_start"] is None

    # a mismatched AD/FD pair must exit nonzero and say so in the payload
    fd["fd"]["4"]["r_over_l"]["richardson"] = -8.0 * 2.0
    fd_path.write_text(json.dumps(fd), encoding="utf-8")
    rc = MODULE.main(["--stage", "summary", "--ad", str(ad_path), "--fd", str(fd_path),
                      "--out", str(out_path)])
    assert rc == 1
    payload = json.loads(out_path.read_text(encoding="utf-8"))
    assert payload["rows"][1]["pass_rtol"]["r_over_l"] is False


def test_fd_stage_merges_parameter_subsets(tmp_path: Path) -> None:
    out = tmp_path / "fd.json"
    common = ["--stage", "fd", "--L", "12", "--steps", "4", "--window", "2", "--step", "2",
              "--out", str(out)]
    assert MODULE.main(common + ["--params", "r_over_l"]) == 0
    assert MODULE.main(common + ["--params", "nose_len_mult"]) == 0
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert payload["params"] == ["nose_len_mult", "r_over_l"]
    assert set(payload["fd"]["0"]) == {"r_over_l", "nose_len_mult"}
    assert set(payload["fd"]["0"]["r_over_l"]) == {"plain_h", "plain_half", "richardson"}
