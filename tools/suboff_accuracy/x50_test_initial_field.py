from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

TOOL = Path(__file__).with_name("x50_initial_field.py")
SPEC = importlib.util.spec_from_file_location("x50_initial_field", TOOL)
assert SPEC and SPEC.loader
x50 = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(x50)


def fx_text(values: list[float]) -> str:
    lines = ["# step fx fy fz"]
    lines.extend(f"{step} {value:.17g} 0 0" for step, value in enumerate(values, start=1))
    return "\n".join(lines) + "\n"


def array(values: list[float]) -> np.ndarray:
    steps = np.arange(1, len(values) + 1, dtype=np.float64)
    return np.column_stack((steps, np.asarray(values, dtype=np.float64), np.zeros(len(values)), np.zeros(len(values))))


def synthetic_evidence() -> dict:
    steps = np.arange(1, 81, dtype=np.float64)
    uniform = 1.0 + 0.001 * steps + 0.5 * ((-1.0) ** steps)
    rest = 1.0 + 0.001 * steps + 0.05 * ((-1.0) ** steps)
    u_text, r_text = fx_text(uniform.tolist()), fx_text(rest.tolist())
    metrics = x50.metrics_numpy(array(uniform.tolist()), array(rest.tolist()))
    case = {
        "L": 12,
        "config": {
            "Re": 1000.0,
            "u_in": 0.06,
            "eps": 0.5,
            "steps": 80,
            "warmup_steps": 0,
            "collision": "BGK D3Q19",
            "stream": "slice",
        },
        "runs": {
            "uniform": {
                "fx_text": u_text,
                "fx_sha256": hashlib.sha256(u_text.encode()).hexdigest(),
                "sres": {"L": 12.0, "init": "uniform", "re": 1000.0, "u_in": 0.06, "eps": 0.5, "steps": 80, "warm": 0, "finite": True},
            },
            "rest": {
                "fx_text": r_text,
                "fx_sha256": hashlib.sha256(r_text.encode()).hexdigest(),
                "sres": {"L": 12.0, "init": "rest", "re": 1000.0, "u_in": 0.06, "eps": 0.5, "steps": 80, "warm": 0, "finite": True},
            },
        },
        "metrics": metrics,
        "independent_recompute_max_rel_diff": 0.0,
        "flow_through": 0.4,
        "stationary": "未定常",
        "C_T": None,
    }
    case2 = copy.deepcopy(case)
    case2["L"] = 20
    case2["flow_through"] = 0.24
    for run in case2["runs"].values():
        run["sres"]["L"] = 20.0
    cases = [case, case2]
    return {"schema": x50.SCHEMA, "cases": cases, "summary": x50._summarize(cases)}


def test_parse_valid_history() -> None:
    parsed = x50.parse_fx_text(fx_text([float(index) for index in range(1, 11)]))
    assert parsed.shape == (10, 4)
    assert parsed[0, 0] == 1
    assert parsed[-1, 1] == 10


def test_parse_rejects_bad_header() -> None:
    with pytest.raises(ValueError, match="header"):
        x50.parse_fx_text("step fx fy fz\n" + "\n".join(f"{i} 1 0 0" for i in range(1, 9)))


def test_parse_rejects_nonsequential_steps() -> None:
    text = fx_text([1.0] * 8).replace("4 1 0 0", "5 1 0 0")
    with pytest.raises(ValueError, match="dense"):
        x50.parse_fx_text(text)


def test_parse_rejects_nonfinite_history() -> None:
    with pytest.raises(ValueError, match="non-finite"):
        x50.parse_fx_text(fx_text([1.0] * 7 + [float("nan")]))


def test_parse_rejects_short_history() -> None:
    with pytest.raises(ValueError, match="eight"):
        x50.parse_fx_text(fx_text([1.0] * 7))


def test_metrics_support_strong_transient_removal() -> None:
    steps = np.arange(1, 81, dtype=np.float64)
    uniform = 1.0 + 0.001 * steps + 0.5 * ((-1.0) ** steps)
    rest = 1.0 + 0.001 * steps + 0.05 * ((-1.0) ** steps)
    result = x50.metrics_numpy(array(uniform.tolist()), array(rest.tolist()))
    assert result["transient_removal_supported"] is True
    assert result["ratios"]["startup_l1_rest_over_uniform"] < 0.2
    assert result["ratios"]["period2_alt_rest_over_uniform"] < 0.2


def test_metrics_falsify_weak_transient_removal() -> None:
    steps = np.arange(1, 81, dtype=np.float64)
    uniform = 1.0 + 0.001 * steps + 0.5 * ((-1.0) ** steps)
    rest = 1.0 + 0.001 * steps + 0.45 * ((-1.0) ** steps)
    result = x50.metrics_numpy(array(uniform.tolist()), array(rest.tolist()))
    assert result["transient_removal_supported"] is False
    assert result["hypothesis_checks"]["period2_alt_ratio_pass"] is False


def test_detrended_amplitude_recovers_exact_period2_amplitude() -> None:
    steps = np.arange(1, 81, dtype=np.float64)
    uniform = 3.0 + 0.02 * steps + 0.4 * ((-1.0) ** steps)
    rest = 3.0 + 0.02 * steps + 0.1 * ((-1.0) ** steps)
    result = x50.metrics_numpy(array(uniform.tolist()), array(rest.tolist()))
    assert result["uniform"]["period2_detrended_amplitude"] == pytest.approx(0.4, rel=1e-14)
    assert result["rest"]["period2_detrended_amplitude"] == pytest.approx(0.1, rel=1e-14)
    assert result["ratios"]["period2_detrended_rest_over_uniform"] == pytest.approx(0.25, rel=1e-14)


def test_first_inside_band_can_be_null() -> None:
    values = [10.0] * 64 + [1.0, 3.0] * 8
    result = x50.metrics_numpy(array(values), array(values))
    assert result["uniform"]["first_inside_band_step"] is None
    assert result["hypothesis_checks"]["first_entry_pass"] is None


def test_independent_implementations_match() -> None:
    rng = np.random.default_rng(50)
    uniform = 1.0 + rng.normal(0.0, 0.1, 80)
    rest = 1.0 + rng.normal(0.0, 0.1, 80)
    primary = x50.metrics_numpy(array(uniform.tolist()), array(rest.tolist()))
    independent = x50.metrics_python(fx_text(uniform.tolist()), fx_text(rest.tolist()))
    assert x50._close(primary, independent) == []


def test_check_detects_metric_tampering() -> None:
    evidence = synthetic_evidence()
    assert x50.check_evidence(evidence) == []
    evidence["cases"][0]["metrics"]["common_tail_mean"] += 1.0
    assert "/cases/0/metrics/common_tail_mean" in x50.check_evidence(evidence)


def test_check_detects_force_text_tampering() -> None:
    evidence = synthetic_evidence()
    lines = evidence["cases"][0]["runs"]["uniform"]["fx_text"].splitlines()
    fields = lines[1].split()
    fields[1] = "9.5"
    lines[1] = " ".join(fields)
    evidence["cases"][0]["runs"]["uniform"]["fx_text"] = "\n".join(lines) + "\n"
    assert "/cases/0/runs/uniform/fx_sha256" in x50.check_evidence(evidence)


def test_check_rejects_stationary_micro_claim() -> None:
    evidence = synthetic_evidence()
    evidence["cases"][0]["stationary"] = "定常"
    assert "/cases/0/stationarity" in x50.check_evidence(evidence)


def test_check_detects_summary_tampering() -> None:
    evidence = synthetic_evidence()
    assert x50.check_evidence(evidence) == []
    evidence["summary"]["n_force_histories"] = 99
    assert "/summary/n_force_histories" in x50.check_evidence(evidence)


def test_check_detects_config_tampering() -> None:
    evidence = synthetic_evidence()
    evidence["cases"][0]["config"]["u_in"] = 0.07
    assert "/cases/0/config/u_in" in x50.check_evidence(evidence)


def test_render_markdown_contains_computed_numbers() -> None:
    evidence = synthetic_evidence()
    evidence["generated_utc"] = "2026-01-01T00:00:00+00:00"
    evidence["summary"] = {
        "max_startup_l1_ratio": 0.123,
        "max_period2_alt_ratio": 0.456,
        "max_period2_detrended_ratio": 0.789,
        "max_independent_recompute_rel_diff": 1e-16,
        "n_transient_removal_supported": 0,
        "n_cases": 2,
        "all_transient_removal_supported": False,
    }
    markdown = x50.render_markdown(evidence)
    assert "0.123" in markdown
    assert "0.456" in markdown
    assert "未定常" in markdown


def test_selftest_cli_passes(capsys: pytest.CaptureFixture[str]) -> None:
    assert x50.main(["selftest"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["selftest"] == "PASS"


def test_evidence_copy_is_independent() -> None:
    evidence = synthetic_evidence()
    clone = copy.deepcopy(evidence)
    clone["cases"][0]["metrics"]["uniform"]["startup_l1"] += 1.0
    assert evidence["cases"][0]["metrics"]["uniform"]["startup_l1"] != clone["cases"][0]["metrics"]["uniform"]["startup_l1"]
