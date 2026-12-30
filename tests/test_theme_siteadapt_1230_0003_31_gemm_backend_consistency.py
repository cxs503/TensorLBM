"""Contract tests for multi-step GEMM dispatcher-backend evidence."""

from __future__ import annotations

import copy
import json
import math

import pytest

from benchmarks.theme_siteadapt_1230_0003_31_gemm_backend_consistency import (
    BACKENDS,
    FORMS,
    PATHS,
    THRESHOLD,
    EvidenceError,
    main,
    run_case,
    verify_evidence,
)


@pytest.fixture(scope="module")
def evidence():
    return run_case(threads=1)


def test_complete_evidence_bundle_passes(evidence):
    summary = verify_evidence(evidence)
    assert summary["check"] == "PASS"
    assert summary["backend_form_pairs"] == 4
    assert summary["cross_backend_pairs"] == 2
    assert summary["smallk_probe_calls"] == 4
    assert summary["max_rel_vs_eager"] <= THRESHOLD
    assert summary["max_rel_cross_backend"] <= THRESHOLD


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("form", FORMS)
def test_each_backend_form_matches_eager(evidence, backend, form):
    row = evidence["backends"][backend]
    assert row["requested_backend"] == backend
    assert row["resolved_backend"] == backend
    comparison = row["comparisons_vs_eager"][form]
    assert comparison["pass"] is True
    for metric in ("cd", "kinetic_energy", "final_state"):
        assert comparison[metric]["max_rel"] <= THRESHOLD


@pytest.mark.parametrize("form", FORMS)
def test_cross_backend_histories_and_final_states_match(evidence, form):
    comparison = evidence["comparisons_cross_backend"][form]
    assert comparison["pass"] is True
    for metric in ("cd", "kinetic_energy", "final_state"):
        assert comparison[metric]["max_rel"] <= THRESHOLD


def test_smallk_probe_requires_real_kernel_calls(evidence):
    probe = evidence["smallk_probe"]
    assert probe["available"] is True
    assert len(probe["calls"]) == 4
    for call in probe["calls"]:
        assert call["returned_tensor"] is True
        assert call["max_abs"] <= THRESHOLD
        assert call["max_rel"] <= THRESHOLD


def test_dispatch_counters_prove_the_requested_path_ran(evidence):
    torch_dispatch = evidence["backends"]["torch"]["smallk_dispatch"]
    smallk_dispatch = evidence["backends"]["smallk"]["smallk_dispatch"]
    assert torch_dispatch == {"attempted": 0, "kernel_returned": 0, "fallback": 0}
    assert smallk_dispatch["attempted"] > 0
    assert smallk_dispatch["kernel_returned"] == smallk_dispatch["attempted"]
    assert smallk_dispatch["fallback"] == 0


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("form", PATHS)
def test_histories_are_complete_finite_and_nonzero(evidence, backend, form):
    row = evidence["backends"][backend]["paths"][form]
    steps = evidence["case"]["steps"]
    assert len(row["cd"]) == len(row["kinetic_energy"]) == steps
    assert all(math.isfinite(value) and value != 0.0 for value in row["cd"])
    assert all(math.isfinite(value) and value > 0.0 for value in row["kinetic_energy"])


def test_source_hashes_bind_the_evidence_to_implementation(evidence):
    sources = evidence["source_sha256"]
    assert set(sources) == {
        "benchmarks/theme_siteadapt_1230_0003_31_gemm_backend_consistency.py",
        "benchmarks/theme_siteadapt_1229_1559_62_gemm_consistency.py",
        "src/tensorlbm/gemm_step.py",
        "src/tensorlbm/kernels/small_k_gemm.py",
    }
    assert all(len(digest) == 64 for digest in sources.values())


_DELETE = object()


def _set_path(data: dict, path: list, value: object) -> None:
    cursor = data
    for key in path[:-1]:
        cursor = cursor[key]
    if value is _DELETE:
        del cursor[path[-1]]
    else:
        cursor[path[-1]] = value


_MUTATIONS = [
    ("schema_version", ["schema_version"], 2),
    ("schema_version_float", ["schema_version"], 1.0),
    ("threshold_changed", ["threshold_max_rel"], 1.0e-6),
    ("threshold_bool", ["threshold_max_rel"], True),
    ("case_steps", ["case", "steps"], 19),
    ("threads_zero", ["threads"], 0),
    ("physical_claim", ["physical_validation"], True),
    ("all_pass_false", ["all_pass"], False),
    ("requested_backend", ["backends", "torch", "requested_backend"], "smallk"),
    ("resolved_backend", ["backends", "smallk", "resolved_backend"], "torch"),
    ("nan_history", ["backends", "torch", "paths", "split", "cd", 0], float("nan")),
    ("zero_cd", ["backends", "torch", "paths", "split", "cd", 0], 0.0),
    ("negative_energy", ["backends", "torch", "paths", "split", "kinetic_energy", 0], -1.0),
    ("bad_state_hash", ["backends", "torch", "paths", "split", "final_state_sha256"], "bad"),
    ("metric_over_threshold", ["backends", "torch", "comparisons_vs_eager", "split", "cd", "max_rel"], 1.0e-9),
    ("metric_check_false", ["backends", "torch", "comparisons_vs_eager", "split", "checks", "cd"], False),
    ("cross_pass_false", ["comparisons_cross_backend", "packed", "pass"], False),
    ("smallk_unavailable", ["smallk_probe", "available"], False),
    ("smallk_fell_back", ["smallk_probe", "calls", 0, "returned_tensor"], False),
    ("smallk_dispatch_fallback", ["backends", "smallk", "smallk_dispatch", "fallback"], 1),
    ("smallk_dispatch_unused", ["backends", "smallk", "smallk_dispatch", "attempted"], 0),
    ("torch_dispatch_smallk", ["backends", "torch", "smallk_dispatch", "attempted"], 1),
    ("source_hash", ["source_sha256", "src/tensorlbm/gemm_step.py"], "0" * 64),
    ("missing_backend", ["backends", "smallk"], _DELETE),
]


@pytest.mark.parametrize("name,path,value", _MUTATIONS, ids=[row[0] for row in _MUTATIONS])
def test_verifier_rejects_predeclared_evidence_mutations(evidence, name, path, value):
    del name  # the parameter id documents the mutation class
    corrupted = copy.deepcopy(evidence)
    _set_path(corrupted, path, value)
    with pytest.raises(EvidenceError):
        verify_evidence(corrupted)


def test_verifier_rejects_short_history(evidence):
    corrupted = copy.deepcopy(evidence)
    corrupted["backends"]["torch"]["paths"]["split"]["cd"].pop()
    with pytest.raises(EvidenceError):
        verify_evidence(corrupted)


def test_verifier_rejects_nonfinite_metric(evidence):
    corrupted = copy.deepcopy(evidence)
    corrupted["comparisons_cross_backend"]["split"]["final_state"]["max_abs"] = float("inf")
    with pytest.raises(EvidenceError):
        verify_evidence(corrupted)


def test_verifier_rejects_invalid_argmax(evidence):
    corrupted = copy.deepcopy(evidence)
    corrupted["backends"]["smallk"]["comparisons_vs_eager"]["packed"]["cd"][
        "argmax_rel_step_1based"
    ] = evidence["case"]["steps"] + 1
    with pytest.raises(EvidenceError):
        verify_evidence(corrupted)


def test_cli_check_accepts_path(evidence, tmp_path, capsys):
    path = tmp_path / "results.json"
    path.write_text(json.dumps(evidence), encoding="utf-8")
    assert main(["--check", str(path)]) == 0
    output = json.loads(capsys.readouterr().out)
    assert output["check"] == "PASS"


def test_cli_check_rejects_corrupted_path(evidence, tmp_path, capsys):
    corrupted = copy.deepcopy(evidence)
    corrupted["all_pass"] = False
    path = tmp_path / "results.json"
    path.write_text(json.dumps(corrupted), encoding="utf-8")
    assert main(["--check", str(path)]) == 1
    output = json.loads(capsys.readouterr().out)
    assert output["check"] == "FAIL"
