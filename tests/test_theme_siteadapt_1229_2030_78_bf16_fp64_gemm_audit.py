"""Tests for the independent BF16/FP64 GEMM equivalence auditor."""

from __future__ import annotations

import copy
import importlib.util
import json
from fractions import Fraction
from pathlib import Path

import pytest
import torch

_REPO = Path(__file__).resolve().parents[1]
_TOOL = _REPO / "tools" / "theme-siteadapt-1229-2030-78_bf16_fp64_gemm_audit.py"
_STORED_AUDIT = _REPO / "docs" / "evidence" / "theme_siteadapt_1229_2030_78" / "audit.json"


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(module)
    return module


audit = _load("bf16_fp64_gemm_audit", _TOOL)
bench = audit._load_bench()
op = audit.op


@pytest.fixture(scope="module")
def local_report() -> dict:
    return audit.load_evidence(str(_REPO / audit.EVIDENCE_FILES["local"]))


@pytest.fixture(scope="module")
def remote_report() -> dict:
    return audit.load_evidence(str(_REPO / audit.EVIDENCE_FILES["remote"]))


def _worst_mutant_metric(fn) -> tuple[float, str | None]:
    worst = 0.0
    rejected_by = None
    for shape in bench.SHAPES:
        seed = audit.declared_seed(shape)
        left64, right64 = audit.declared_inputs(shape, seed)
        reference = audit.exact_reference_tensor(shape, seed)
        try:
            got = fn(left64, right64, 17)
        except Exception as exc:  # noqa: BLE001
            rejected_by = type(exc).__name__
            continue
        metric = audit.scale_metric(got, reference)
        if metric != metric:  # NaN
            rejected_by = "nonfinite_output"
            continue
        worst = max(worst, metric)
    return worst, rejected_by


def test_exact_reference_matches_fsum_reference_bitwise() -> None:
    for shape in ((1, 1, 1), (3, 7, 5), (19, 19, 19)):
        seed = audit.declared_seed(shape)
        left64, right64 = audit.declared_inputs(shape, seed)
        left, right = left64.to(torch.bfloat16), right64.to(torch.bfloat16)
        exact = torch.tensor(
            audit.rounded(
                audit.exact_mm_bf16(
                    left.contiguous().view(torch.uint16).tolist(),
                    right.contiguous().view(torch.uint16).tolist(),
                )
            ),
            dtype=torch.float64,
        )
        assert torch.equal(exact, op.fsum_reference(left, right))


def test_exact_reference_hand_computed_values() -> None:
    left = torch.tensor([[1.0, 2.0]], dtype=torch.bfloat16)
    right = torch.tensor([[3.0], [4.0]], dtype=torch.bfloat16)
    exact = audit.exact_mm_bf16(left.view(torch.uint16).tolist(), right.view(torch.uint16).tolist())
    assert exact[0][0] == Fraction(11)
    cancelling = torch.tensor([[1e16], [1.0], [-1e16], [1.0]], dtype=torch.bfloat16)
    ones = torch.ones(1, 4, dtype=torch.bfloat16)
    exact_cancel = audit.exact_mm_bf16(
        ones.view(torch.uint16).tolist(), cancelling.view(torch.uint16).tolist()
    )
    assert exact_cancel[0][0] == Fraction(2)


def test_exact_reference_detects_one_ulp_error() -> None:
    shape = (7, 19, 11)
    seed = audit.declared_seed(shape)
    reference = audit.exact_reference_tensor(shape, seed)
    perturbed = reference.clone()
    perturbed[0, 0] += torch.finfo(torch.float64).eps * abs(float(perturbed[0, 0]))
    assert audit.scale_metric(perturbed, reference) > 0.0
    assert audit.scale_metric(reference, reference) == 0.0


def test_vectorised_rne_matches_scalar_rne() -> None:
    generator = torch.Generator().manual_seed(99)
    bits = torch.randint(0, 2**62, (5000,), generator=generator, dtype=torch.int64)
    values = bits.view(torch.float64)
    values = values[torch.isfinite(values)]
    vector = audit.exact_bf16_bits(values).tolist()
    scalar = [audit.rne_bf16_bits_scalar(value) for value in values.tolist()]
    assert vector == scalar


def test_vectorised_rne_handles_ties_and_subnormals() -> None:
    cases = [
        (1.0 + 3 * 2.0**-8, 0x3F82),
        (1.0 + 2.0**-8, 0x3F80),
        (1.0 + 3 * 2.0**-8 - 2.0**-30, 0x3F81),
        (1.5 * 2.0**-133 - 2.0**-160, 0x0001),
        (1.5 * 2.0**-133, 0x0002),
        (0.0, 0x0000),
        (-1.0, 0xBF80),
    ]
    tensor = torch.tensor([value for value, _ in cases], dtype=torch.float64)
    got = audit.exact_bf16_bits(tensor).tolist()
    assert got == [expected for _, expected in cases]


def test_local_evidence_passes_audit(local_report: dict) -> None:
    result = audit.audit_evidence(local_report, bench=bench, label="local")
    assert result["verdict"] == "PASS"
    assert len(result["rows"]) == len(bench.SHAPES)
    assert result["max_forward_field_abs_diff"] <= audit.FIELD_TOL_FORWARD


def test_remote_evidence_passes_audit(remote_report: dict) -> None:
    result = audit.audit_evidence(remote_report, bench=bench, label="remote")
    assert result["verdict"] == "PASS"
    assert result["max_forward_field_abs_diff"] <= audit.FIELD_TOL_FORWARD


def test_declared_grid_accumulation_error_is_exactly_zero(local_report: dict) -> None:
    result = audit.audit_evidence(local_report, bench=bench, label="local")
    assert all(row["recomputed_relative_max_error"] == 0.0 for row in result["rows"])
    assert all(row["recomputed_elementwise_error_advisory"] == 0.0 for row in result["rows"])


@pytest.mark.parametrize("name", [name for name, _ in audit.REPORT_MUTATIONS])
def test_evidence_mutations_are_rejected(local_report: dict, name: str) -> None:
    mutate = dict(audit.REPORT_MUTATIONS)[name]
    mutated = mutate(copy.deepcopy(local_report))
    with pytest.raises(audit.AuditError):
        audit.audit_evidence(mutated, bench=bench, label=name)


@pytest.mark.parametrize(
    "name",
    [
        "neg_error_consistent",
        "neg_forward_error",
        "neg_timings",
        "zero_timings",
        "seed_tampered",
        "seed_dropped",
    ],
)
def test_production_validator_rejects_fixable_mutations(local_report: dict, name: str) -> None:
    mutate = dict(audit.REPORT_MUTATIONS)[name]
    mutated = mutate(copy.deepcopy(local_report))
    with pytest.raises(ValueError):
        bench.validate_report(mutated, expected_repeats=local_report["repeats"])


def test_production_validator_accepts_untampered_evidence(
    local_report: dict, remote_report: dict
) -> None:
    bench.validate_report(local_report, expected_repeats=local_report["repeats"])
    bench.validate_report(remote_report, expected_repeats=remote_report["repeats"])


@pytest.mark.parametrize("name", sorted(audit.MATERIAL_MUTANTS))
def test_material_mutants_are_rejected(name: str) -> None:
    worst, rejected_by = _worst_mutant_metric(audit.MATERIAL_MUTANTS[name])
    assert rejected_by is not None or worst > audit.ACCUM_TOL


@pytest.mark.parametrize("name", sorted(audit.INFORMATIONAL_PROBES))
def test_informational_probes_stay_inside_the_gate(name: str) -> None:
    worst, rejected_by = _worst_mutant_metric(audit.INFORMATIONAL_PROBES[name])
    assert rejected_by is None
    assert worst <= audit.ACCUM_TOL


def test_edge_probes() -> None:
    result = audit.audit_edge_probes()
    assert len(result["negative"]) >= 12
    assert all(entry["outcome"] == "rejected" for entry in result["negative"])
    assert result["positive"][0]["bitwise_equal"] is True
    assert result["positive"][1]["worst_scale_metric"] <= audit.ACCUM_TOL


def test_conditioning_threshold() -> None:
    result = audit.audit_conditioning()
    assert result["first_failing_bits_k_chunk_2"] == 27
    fractions = {
        entry["cancellation_bits"]: entry["failure_fraction"] for entry in result["randomized"]
    }
    assert fractions[20] == 0.0
    assert fractions[27] == 1.0
    assert fractions[26] > 0.5


def test_wide_grid_exercises_fp64_rounding() -> None:
    result = audit.audit_wide_grid()
    assert result["cells_not_correctly_rounded"] > 0
    assert result["max_ulp_error"] > 0.0
    assert result["max_scale_metric"] <= audit.ACCUM_TOL


def test_quantization_double_rounding() -> None:
    result = audit.audit_quantization()
    assert result["band_mismatch_fraction"] == 1.0
    assert result["fp32_source_mismatches"] == 0
    assert (
        0.5 * result["analytic_global_rate"]
        <= result["global_mismatch_rate"]
        <= 1.5 * result["analytic_global_rate"]
    )
    probes = {entry["name"]: entry for entry in result["probes"]}
    assert probes["below_tie_normal"]["double_rounded"] is True
    assert probes["below_tie_subnormal"]["double_rounded"] is True
    assert probes["exact_tie_odd_lower"]["double_rounded"] is False


def test_blind_spot_metrics() -> None:
    result = audit.audit_blind_spot()
    assert result["declared_gate_passes_zeroed"] is True
    assert result["advisory_metric_catches_zeroed"] is True
    assert result["elementwise_metric_zeroed"] == 1.0


def test_thread_determinism() -> None:
    result = audit.audit_threads(bench)
    assert all(entry["bitwise_identical"] for entry in result["entries"])


def test_stored_audit_is_reproducible() -> None:
    assert _STORED_AUDIT.exists()
    assert audit.main(["--check", str(_STORED_AUDIT)]) == 0


def test_stored_audit_schema() -> None:
    stored = json.loads(_STORED_AUDIT.read_text(encoding="utf-8"))
    assert stored["schema"] == audit.AUDIT_SCHEMA
    assert stored["verdict"] == "PASS"
    assert stored["mutants"]["material_count"] >= 12
    assert stored["report_mutations"]["mutation_count"] >= 12
    assert stored["report_mutations"]["auditor_rejected_all"] is True
