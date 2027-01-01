"""Tests for the T11 verification-debt re-derivation
(``tools/suboff_accuracy/theme-siteadapt-0101-1708-58_t11_osc_aware_ratio.py``).

The archived results JSON
(``docs/suboff_accuracy/theme-siteadapt-0101-1708-58_t11_osc_aware_ratio.json``)
stores the raw force histories; every window statistic and every pre-registered
verdict label is recomputed here from the raw histories by an independent
re-implementation, so the tests assert invariants rather than merely executing
code.

Container-runnable (CPU).  The live smoke test runs a small L=20 case.
"""

from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent
TOOL = (
    ROOT.parent
    / "tools"
    / "suboff_accuracy"
    / "theme-siteadapt-0101-1708-58_t11_osc_aware_ratio.py"
)
RESULTS = (
    ROOT.parent
    / "docs"
    / "suboff_accuracy"
    / "theme-siteadapt-0101-1708-58_t11_osc_aware_ratio.json"
)

ARCHIVED_NAIVE_RATIO = 1.988892
REPRO_TOL = 0.02
CONFOUND_THRESHOLD = 0.01
DECAY_FACTOR = 0.5
CONSIST_TOL = 1e-12

_spec = importlib.util.spec_from_file_location("t11_osc_aware_ratio", TOOL)
tool = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(tool)


@pytest.fixture(scope="module")
def results() -> dict:
    assert RESULTS.exists(), f"missing results JSON: {RESULTS}"
    with open(RESULTS) as fh:
        return json.load(fh)


def _cd(fx: float) -> float:
    cfg = {"rho": 1.0, "u_in": 0.01, "area": math.pi * 25.0}
    return 2.0 * fx / (cfg["rho"] * cfg["u_in"] ** 2 * cfg["area"])


def _recompute_window(fx: list[float], lo: int, hi: int, probe_start: int) -> dict:
    """Independent re-implementation of the period-2 window statistics."""
    seg = fx[lo:hi]
    even = [v for i, v in enumerate(seg) if (probe_start + i) % 2 == 0]
    odd = [v for i, v in enumerate(seg) if (probe_start + i) % 2 == 1]
    even_mean = sum(even) / len(even)
    odd_mean = sum(odd) / len(odd)
    naive_mean = sum(seg) / len(seg)
    amp = abs(even_mean - odd_mean) / 2.0
    amp_over_mean = amp / abs(naive_mean) if abs(naive_mean) > 1e-300 else None
    return {
        "n": len(seg),
        "n_even": len(even),
        "n_odd": len(odd),
        "naive_mean_fx": naive_mean,
        "even_mean_fx": even_mean,
        "odd_mean_fx": odd_mean,
        "amp": amp,
        "amp_over_mean": amp_over_mean,
        "cd_naive": _cd(naive_mean),
        "cd_even": _cd(even_mean),
        "cd_odd": _cd(odd_mean),
    }


def _close(a: float, b: float, rel: float = 1e-12) -> bool:
    if a is None or b is None:
        return a is b
    return abs(a - b) <= rel * max(abs(a), abs(b), 1e-300)


def test_results_json_schema(results: dict) -> None:
    for key in (
        "task_key",
        "purpose",
        "config",
        "windows",
        "ratios",
        "verdict",
        "force_histories",
        "consistency_200_vs_400",
    ):
        assert key in results, f"missing key: {key}"
    assert results["task_key"] == "theme-siteadapt-0101-1708-58"
    assert results["config"]["L"] == 60
    for arm in ("soft", "hard"):
        for steps in (200, 400):
            fh = results["force_histories"][f"{arm}_{steps}"]
            assert fh["probe_start"] == 100
            assert len(fh["fx"]) == steps - 100
    for key in (
        "soft_steps100_200_run200",
        "hard_steps100_200_run200",
        "soft_steps100_200_run400",
        "hard_steps100_200_run400",
        "soft_steps300_400_run400",
        "hard_steps300_400_run400",
    ):
        assert key in results["windows"], f"missing window: {key}"


def test_reproduction_gate(results: dict) -> None:
    """Pre-registered rule 1: |naive_ratio_200 - 1.988892| <= 0.02."""
    ratio = results["ratios"]["naive_ratio_200"]
    assert abs(ratio - ARCHIVED_NAIVE_RATIO) <= REPRO_TOL
    assert results["verdict"]["reproduction_gate"]["pass"] is True
    assert results["verdict"]["reproduction_gate"]["value"] <= REPRO_TOL


def test_window_stats_recomputed_from_raw(results: dict) -> None:
    """Every stored window statistic equals an independent recomputation
    from the raw force histories (relative tolerance 1e-12)."""
    mapping = {
        "soft_steps100_200_run200": ("soft_200", 0, 100),
        "hard_steps100_200_run200": ("hard_200", 0, 100),
        "soft_steps100_200_run400": ("soft_400", 0, 100),
        "hard_steps100_200_run400": ("hard_400", 0, 100),
        "soft_steps300_400_run400": ("soft_400", 200, 300),
        "hard_steps300_400_run400": ("hard_400", 200, 300),
    }
    for key, (hist_key, lo, hi) in mapping.items():
        stored = results["windows"][key]
        fx = results["force_histories"][hist_key]["fx"]
        ps = results["force_histories"][hist_key]["probe_start"]
        recomputed = _recompute_window(fx, lo, hi, ps)
        for field, val in recomputed.items():
            assert _close(stored[field], val), (
                f"{key}.{field}: stored={stored[field]} recomputed={val}"
            )


def test_amp_identity_invariants(results: dict) -> None:
    """amp == |even - odd| / 2 and amp_over_mean == amp / |naive_mean|."""
    for key, w in results["windows"].items():
        assert _close(w["amp"], abs(w["even_mean_fx"] - w["odd_mean_fx"]) / 2.0)
        if w["amp_over_mean"] is not None:
            assert _close(w["amp_over_mean"], w["amp"] / abs(w["naive_mean_fx"]))
        assert w["n_even"] + w["n_odd"] == w["n"]


def test_consistency_200_vs_400(results: dict) -> None:
    """The 200-step run and the 400-step run must be bit-identical on the
    shared window [100:200] (deterministic fp64 rollout)."""
    cons = results["consistency_200_vs_400"]
    assert cons["pass"] is True
    assert cons["max_rel_diff"] <= CONSIST_TOL
    # independent check from raw histories
    for arm in ("soft", "hard"):
        a = results["force_histories"][f"{arm}_200"]["fx"]
        b = results["force_histories"][f"{arm}_400"]["fx"][:100]
        assert len(a) == len(b) == 100
        for x, y in zip(a, b):
            assert abs(x - y) <= CONSIST_TOL * max(abs(x), abs(y), 1e-300)


def test_verdict_rules_recomputed(results: dict) -> None:
    """Pre-registered rules 2-4: recompute the labels from stored numbers."""
    v = results["verdict"]
    h200 = results["windows"]["hard_steps100_200_run200"]
    s200 = results["windows"]["soft_steps100_200_run200"]
    # rule 2: confounding
    expected = (
        "confounded"
        if (h200["amp_over_mean"] is not None and h200["amp_over_mean"] > CONFOUND_THRESHOLD)
        else "robust"
    )
    assert v["confounding"]["label"] == expected
    assert v["confounding"]["hard_amp_over_mean"] == h200["amp_over_mean"]
    assert v["confounding"]["soft_amp_over_mean"] == s200["amp_over_mean"]
    # rule 3: clean convention
    assert v["clean_convention"]["even_ratio_200"] == results["ratios"]["even_ratio_200"]
    # rule 4: decay
    for arm in ("soft", "hard"):
        a1 = results["windows"][f"{arm}_steps100_200_run400"]["amp"]
        a2 = results["windows"][f"{arm}_steps300_400_run400"]["amp"]
        expected = "decayed" if a2 <= DECAY_FACTOR * a1 else "persistent"
        assert v["decay"][arm]["label"] == expected
        assert v["decay"][arm]["amp_100_200"] == a1
        assert v["decay"][arm]["amp_300_400"] == a2


def test_live_smoke_period2(tmp_path: Path) -> None:
    """Live container smoke: L=20, 200 steps, both arms.  The force
    histories must be finite and the period-2 decomposition must be
    computable with the correct even/odd partition."""
    for arm in ("soft", "hard"):
        out = tool.run_arm(arm, 200, tmp_path, l=20)
        with open(out) as fh:
            payload = json.load(fh)
        fx = payload["fx"]
        assert len(fx) == 100
        assert all(math.isfinite(v) for v in fx)
        w = tool._window_stats(fx, 0, 100)
        assert w["n_even"] == 50 and w["n_odd"] == 50
        assert w["amp"] == abs(w["even_mean_fx"] - w["odd_mean_fx"]) / 2.0
        assert math.isfinite(w["cd_naive"]) and math.isfinite(w["cd_even"])
