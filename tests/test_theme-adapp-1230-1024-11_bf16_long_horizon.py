"""Strict evidence and mutation tests for the T10 long-horizon envelope."""

from __future__ import annotations

import copy
import importlib.util
import json
import math
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
MODULE_NAME = "theme_adapp_1230_1024_11_bf16_long_horizon"
MODULE_PATH = ROOT / "tools" / "theme-adapp-1230-1024-11_bf16_long_horizon.py"
SPEC = importlib.util.spec_from_file_location(MODULE_NAME, MODULE_PATH)
assert SPEC is not None and SPEC.loader is not None
GATE = importlib.util.module_from_spec(SPEC)
sys.modules[MODULE_NAME] = GATE
SPEC.loader.exec_module(GATE)

EVIDENCE = ROOT / "docs" / "theme-adapp-1230-1024-11" / "results.json"


@pytest.fixture(scope="module")
def payload() -> dict:
    if not EVIDENCE.exists():
        pytest.fail(f"missing real evidence bundle: {EVIDENCE}")
    return json.loads(EVIDENCE.read_text(encoding="utf-8"))


def test_original_bundle_is_accepted(payload):
    summary = GATE.validate_payload(payload)
    assert summary["pass"] is True
    assert all(summary["gates"].values())


def test_predeclared_gates_pass(payload):
    assert payload["pass"] is True
    assert all(payload["gates"].values())
    assert payload["metrics"]["max_rel_fp32"] <= GATE.GATE_FP32
    assert payload["metrics"]["max_rel_bf16"] <= GATE.GATE_BF16
    assert payload["metrics"]["max_rel_fd"] <= GATE.GATE_FD
    assert payload["metrics"]["max_forward_rel_diff"] <= GATE.GATE_FORWARD
    assert payload["metrics"]["repeat_max_abs_diff"] == 0.0


def test_all_raw_values_are_finite(payload):
    for row in payload["rows"]:
        for key in ("loss_fp64", "loss_fp32", "loss_bf16", "rel_fp32", "rel_bf16", "rel_fd"):
            assert math.isfinite(row[key])
        for key in ("grad_fp64", "grad_fp32", "grad_bf16", "grad_fd", "param_rel_bf16"):
            assert all(math.isfinite(row[key][name]) for name in GATE.PARAMS)
    for item in payload["fd_raw"]:
        assert all(math.isfinite(item[key]) for key in ("value", "h", "loss"))


def test_metrics_are_recomputed_from_raw_gradients(payload):
    for row in payload["rows"]:
        ref = [row["grad_fp64"][name] for name in GATE.PARAMS]
        assert row["rel_fp32"] == pytest.approx(
            GATE._rel_l2([row["grad_fp32"][name] for name in GATE.PARAMS], ref),
            rel=1e-12,
            abs=1e-15,
        )
        assert row["rel_bf16"] == pytest.approx(
            GATE._rel_l2([row["grad_bf16"][name] for name in GATE.PARAMS], ref),
            rel=1e-12,
            abs=1e-15,
        )


def test_fd_gradients_are_recomputed_from_raw_losses(payload):
    fd = {(x["steps"], x["param"], x["sign"]): x for x in payload["fd_raw"]}
    for row in payload["rows"]:
        if row["steps"] not in GATE.FD_STEPS:
            continue
        for name in GATE.PARAMS:
            lo = fd[(row["steps"], name, -1)]
            hi = fd[(row["steps"], name, 1)]
            expected = (hi["loss"] - lo["loss"]) / (2.0 * hi["h"])
            assert row["grad_fd"][name] == pytest.approx(expected, rel=1e-12, abs=1e-15)


def test_non_fd_horizons_have_zero_fd_metric(payload):
    for row in payload["rows"]:
        if row["steps"] not in GATE.FD_STEPS:
            assert row["rel_fd"] == 0.0
            assert all(row["grad_fd"][name] == 0.0 for name in GATE.PARAMS)


def test_adjacent_doubling_rule(payload):
    rows = {row["steps"]: row for row in payload["rows"]}
    for steps in GATE.STEPS[:-1]:
        for key in ("rel_fp32", "rel_bf16"):
            assert rows[steps * 2][key] <= (
                GATE.STABILITY_FACTOR * rows[steps][key] + GATE.STABILITY_FLOOR
            )


def _mutate_rel_bf16(data):
    data["rows"][0]["rel_bf16"] += 1e-3


def _mutate_grad_bf16(data):
    data["rows"][0]["grad_bf16"]["r_over_l"] += 1.0


def _mutate_forward_loss(data):
    data["rows"][0]["loss_fp32"] += 1e-6


def _mutate_nonfinite(data):
    data["rows"][0]["grad_fp64"]["r_over_l"] = float("nan")


def _mutate_missing_row(data):
    data["rows"].pop()


def _mutate_duplicate_row(data):
    data["rows"][1] = copy.deepcopy(data["rows"][0])


def _mutate_relaxed_threshold(data):
    data["thresholds"]["bf16_max"] = 0.5


def _mutate_pass_flag(data):
    data["pass"] = not data["pass"]


def _mutate_gate_flag(data):
    key = next(iter(data["gates"]))
    data["gates"][key] = not data["gates"][key]


def _mutate_fd_loss(data):
    data["fd_raw"][0]["loss"] += 1e-6


def _mutate_repeat_gradient(data):
    data["repeat"]["grads"]["r_over_l"] += 1e-12


def _mutate_source_hash(data):
    data["source_sha256"] = "0" * 64


def _mutate_extra_root_key(data):
    data["extra_gate_flag"] = True


def _mutate_param_value(data):
    data["scheme"]["param_values"]["r_over_l"] += 1e-6


def _mutate_thread_count(data):
    data["rows"][0]["threads"] += 1


def _mutate_fd_gradient(data):
    data["rows"][0]["grad_fd"]["r_over_l"] += 1e-6


def _mutate_metric(data):
    data["metrics"]["max_rel_bf16"] += 1e-6


MUTATIONS = [
    _mutate_rel_bf16,
    _mutate_grad_bf16,
    _mutate_forward_loss,
    _mutate_nonfinite,
    _mutate_missing_row,
    _mutate_duplicate_row,
    _mutate_relaxed_threshold,
    _mutate_pass_flag,
    _mutate_gate_flag,
    _mutate_fd_loss,
    _mutate_repeat_gradient,
    _mutate_source_hash,
    _mutate_extra_root_key,
    _mutate_param_value,
    _mutate_thread_count,
    _mutate_fd_gradient,
    _mutate_metric,
]


@pytest.mark.parametrize("mutate", MUTATIONS, ids=lambda fn: fn.__name__)
def test_predeclared_mutations_are_rejected(payload, mutate):
    tampered = copy.deepcopy(payload)
    mutate(tampered)
    with pytest.raises(GATE.EvidenceError):
        GATE.validate_payload(tampered)


def test_sorted_json_roundtrip_is_a_legal_control(payload):
    control = json.loads(json.dumps(payload, sort_keys=True))
    assert GATE.validate_payload(control)["pass"] is True


def test_reordered_fd_records_are_a_legal_control(payload):
    control = copy.deepcopy(payload)
    control["fd_raw"].reverse()
    assert GATE.validate_payload(control)["pass"] is True


def test_reordered_gradient_dicts_are_a_legal_control(payload):
    control = copy.deepcopy(payload)
    for row in control["rows"]:
        for key in ("grad_fp64", "grad_fp32", "grad_bf16", "grad_fd", "param_rel_bf16"):
            row[key] = dict(reversed(list(row[key].items())))
    assert GATE.validate_payload(control)["pass"] is True
