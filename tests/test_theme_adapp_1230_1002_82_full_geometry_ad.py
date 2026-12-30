"""Regression tests for the full SUBOFF geometry AD adapter and evidence gate."""

from __future__ import annotations

import copy
import importlib.util
import json
from pathlib import Path

import pytest
import torch

from tensorlbm.diff_voxelize import DIFF_PARAM_NAMES, DiffParams
from tensorlbm.suboff_ad import SuboffAdConfig, SuboffAdGeometry, suboff_bare_hull_rollout
from tensorlbm.theme_adapp_1230_1002_82_full_geometry_ad import (
    FullSuboffAdGeometry,
    full_suboff_fluid_weight,
    full_suboff_rollout,
)

ROOT = Path(__file__).resolve().parents[1]
PROBE_PATH = ROOT / "tools/theme-adapp-1230-1002-82_full_geometry_ad_probe.py"
SPEC = importlib.util.spec_from_file_location("full_geometry_ad_probe", PROBE_PATH)
assert SPEC is not None and SPEC.loader is not None
PROBE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(PROBE)


@pytest.fixture(scope="module")
def tiny_results() -> dict:
    return PROBE.run_probe(L=8.0, steps=2, fd_steps=(3.0e-5,))


def _geometry(L: float = 8.0, *, dtype: torch.dtype = torch.float64, weight_dtype: str = "float64"):
    cfg = SuboffAdConfig(L=L, n_steps=2, device="cpu", dtype=str(dtype).split(".")[-1], checkpoint=False)
    geom = FullSuboffAdGeometry(
        cfg.grid,
        {},
        epsilon=cfg.epsilon,
        device="cpu",
        dtype=dtype,
        weight_dtype=weight_dtype,
    )
    return cfg, geom


def test_full_weight_contains_appendage_volume() -> None:
    cfg, full = _geometry()
    bare = SuboffAdGeometry(
        cfg.grid,
        {},
        epsilon=cfg.epsilon,
        device="cpu",
        dtype=torch.float64,
        weight_dtype="float64",
    )
    full_solid = float((1.0 - full.fluid_weight(dtype=torch.float64).detach()).sum())
    bare_solid = float((1.0 - bare.fluid_weight(dtype=torch.float64).detach()).sum())
    assert full_solid > bare_solid


def test_full_weight_is_finite_bounded_and_nontrivial() -> None:
    cfg, geom = _geometry()
    weight = geom.fluid_weight(dtype=torch.float64).detach()
    assert torch.isfinite(weight).all()
    assert float(weight.min()) >= 0.0
    assert float(weight.max()) <= 1.0
    assert float(weight.min()) < float(weight.max())


@pytest.mark.parametrize("epsilon", [0.0, -0.5, float("nan"), float("inf"), True, torch.ones(2)])
def test_full_weight_rejects_invalid_epsilon(epsilon) -> None:
    cfg, geom = _geometry()
    with pytest.raises(ValueError, match="epsilon"):
        full_suboff_fluid_weight(cfg.grid, geom.params, epsilon, device="cpu", dtype=torch.float64)


def test_high_precision_ste_preserves_forward_and_graph() -> None:
    cfg, geom = _geometry(dtype=torch.float32, weight_dtype="float64")
    weight = geom.fluid_weight(dtype=torch.float32)
    reference = full_suboff_fluid_weight(
        cfg.grid,
        geom.params,
        cfg.epsilon,
        device="cpu",
        dtype=torch.float32,
    )
    assert torch.equal(weight.detach(), reference.detach())
    assert weight.requires_grad and weight.grad_fn is not None
    weight.sum().backward()
    assert all(getattr(geom.params, name).grad is not None for name in DIFF_PARAM_NAMES)
    assert all(torch.isfinite(getattr(geom.params, name).grad).all() for name in DIFF_PARAM_NAMES)


def test_all_seven_full_gradients_are_nonzero(tiny_results) -> None:
    gradients = tiny_results["full_ad_gemm"]["gradients"]
    assert set(gradients) == set(DIFF_PARAM_NAMES)
    assert all(abs(value) > PROBE.THRESHOLDS["nonzero_abs"] for value in gradients.values())


def test_bare_hull_appendage_zero_control_and_full_positive_control(tiny_results) -> None:
    bare = tiny_results["bare_ad_negative_control"]["gradients"]
    full = tiny_results["full_ad_gemm"]["gradients"]
    for name in PROBE.APPENDAGE_PARAMS:
        assert abs(bare[name]) <= PROBE.THRESHOLDS["structural_zero_abs"]
        assert abs(full[name]) > PROBE.THRESHOLDS["nonzero_abs"]


def test_gemm_eager_force_and_gradient_equivalence(tiny_results) -> None:
    assert tiny_results["cross_solver"]["force_history_max_relative_error"] <= 1.0e-9
    assert tiny_results["cross_solver"]["gradient_max_relative_error"] <= 1.0e-9


def test_repeat_is_bitwise(tiny_results) -> None:
    first = tiny_results["full_ad_gemm"]
    repeat = tiny_results["full_ad_gemm_repeat"]
    assert first["loss"] == repeat["loss"]
    assert first["gradients"] == repeat["gradients"]
    assert first["force_history"] == repeat["force_history"]


def test_ad_fd_contract_passes(tiny_results) -> None:
    assert tiny_results["overall_pass"] is True
    assert tiny_results["checks"]["all_ad_fd_steps_pass"] is True
    assert max(
        row["max_parameter_relative_error"] for row in tiny_results["fd_metrics"].values()
    ) <= PROBE.THRESHOLDS["ad_fd_rtol"]


def test_validation_accepts_genuine_evidence(tiny_results) -> None:
    assert PROBE.validation_problems(tiny_results, check_hashes=True) == []


def _mutate(results: dict, name: str) -> dict:
    mutated = copy.deepcopy(results)
    if name == "schema":
        mutated["schema"] = "wrong"
    elif name == "thresholds":
        mutated["thresholds"]["ad_fd_rtol"] = 1.0
    elif name == "zero_gradient":
        mutated["full_ad_gemm"]["gradients"]["sail_scale"] = 0.0
    elif name == "fd_gradient":
        mutated["fd"]["3e-05"]["sail_scale"]["gradient"] *= 2.0
    elif name == "fd_summary":
        mutated["fd_metrics"]["3e-05"]["max_parameter_relative_error"] = 0.0
    elif name == "force_history":
        mutated["full_ad_eager"]["force_history"][0] += 1.0
    elif name == "cross_summary":
        mutated["cross_solver"]["force_history_max_relative_error"] = 0.0
    elif name == "bare_control":
        mutated["bare_ad_negative_control"]["gradients"]["fin_scale"] = 1.0
    elif name == "checks":
        mutated["checks"]["all_seven_full_gradients_nonzero"] = False
    elif name == "overall":
        mutated["overall_pass"] = False
    elif name == "volume":
        mutated["full_ad_gemm"]["solid_volume_lu3"] = mutated["bare_ad_negative_control"]["solid_volume_lu3"]
    elif name == "repeat":
        mutated["full_ad_gemm_repeat"]["loss"] += 1.0
    elif name == "adapter_hash":
        mutated["source"]["adapter_sha256"] = "0" * 64
    elif name == "script_hash":
        mutated["source"]["script_sha256"] = "0" * 64
    else:
        raise AssertionError(name)
    return mutated


@pytest.mark.parametrize(
    "mutation",
    [
        "schema",
        "thresholds",
        "zero_gradient",
        "fd_gradient",
        "fd_summary",
        "force_history",
        "cross_summary",
        "bare_control",
        "checks",
        "overall",
        "volume",
        "repeat",
        "adapter_hash",
        "script_hash",
    ],
)
def test_evidence_gate_rejects_mutations(tiny_results, mutation) -> None:
    problems = PROBE.validation_problems(_mutate(tiny_results, mutation), check_hashes=True)
    assert problems, mutation


def test_report_renders_json_numbers_and_explicit_error_judgment(tiny_results) -> None:
    report = PROBE.render_report(tiny_results)
    max_error = max(row["max_parameter_relative_error"] for row in tiny_results["fd_metrics"].values())
    assert f"{max_error:.12g}" in report
    assert "Experimental/reference C_T error: **not assessed**" in report
    assert "pending independent review" in report


def test_cli_check_accepts_and_rejects(tmp_path, tiny_results, capsys) -> None:
    path = tmp_path / "results.json"
    path.write_text(json.dumps(tiny_results), encoding="utf-8")
    assert PROBE.main(["--check", "--output", str(path)]) == 0
    assert '"ok": true' in capsys.readouterr().out
    mutated = _mutate(tiny_results, "fd_gradient")
    path.write_text(json.dumps(mutated), encoding="utf-8")
    assert PROBE.main(["--check", "--output", str(path)]) == 1
    assert '"ok": false' in capsys.readouterr().out


def test_checkpointed_full_rollout_is_bitwise() -> None:
    cfg_plain, geom_plain = _geometry()
    cfg_ckpt = SuboffAdConfig(
        L=8.0,
        n_steps=2,
        device="cpu",
        dtype="float64",
        checkpoint=True,
    )
    geom_ckpt = FullSuboffAdGeometry(
        cfg_ckpt.grid,
        {},
        epsilon=cfg_ckpt.epsilon,
        device="cpu",
        dtype=torch.float64,
        weight_dtype="float64",
    )
    run_plain = full_suboff_rollout(geom_plain, cfg_plain)
    run_ckpt = full_suboff_rollout(geom_ckpt, cfg_ckpt)
    assert torch.equal(run_plain.weight.detach(), run_ckpt.weight.detach())
    assert torch.equal(run_plain.f.detach(), run_ckpt.f.detach())


@pytest.mark.parametrize("solver", ["gemm", "eager"])
def test_full_rollout_interface_accepts_explicit_initial_field(solver) -> None:
    cfg = SuboffAdConfig(
        L=8.0, n_steps=2, device="cpu", dtype="float64", checkpoint=False, solver=solver
    )
    geom = FullSuboffAdGeometry(
        cfg.grid,
        {},
        epsilon=cfg.epsilon,
        device="cpu",
        dtype=torch.float64,
        weight_dtype="float64",
    )
    weight = geom.fluid_weight(dtype=torch.float64)
    from tensorlbm.suboff_ad import initial_field

    f0 = initial_field(weight, cfg)
    run = full_suboff_rollout(geom, cfg, f0=f0, return_probes=False)
    assert run.f.shape == f0.shape
    assert run.probes == []


def test_parameter_values_match_mother_geometry(tiny_results) -> None:
    expected = DiffParams.from_values(device="cpu", dtype=torch.float64).values()
    assert tiny_results["baseline"] == expected
    assert tiny_results["full_ad_gemm"]["parameter_values"] == expected


def test_bare_hull_rollout_still_has_zero_appendage_gradients() -> None:
    cfg = SuboffAdConfig(L=8.0, n_steps=2, device="cpu", dtype="float64", checkpoint=False)
    geom = SuboffAdGeometry(
        cfg.grid,
        {},
        epsilon=cfg.epsilon,
        device="cpu",
        dtype=torch.float64,
        weight_dtype="float64",
    )
    from tensorlbm.suboff_ad import suboff_drag_loss

    loss = suboff_drag_loss(suboff_bare_hull_rollout(geom, cfg), cfg)
    grads = torch.autograd.grad(
        loss,
        [getattr(geom.params, name) for name in PROBE.APPENDAGE_PARAMS],
        allow_unused=True,
    )
    assert all(grad is None or float(grad.detach()) == 0.0 for grad in grads)
