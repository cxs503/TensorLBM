from __future__ import annotations

import copy
import importlib.util
import json
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
TOOL_PATH = ROOT / "benchmarks" / "theme_siteadapt_1230_1233_73_wall_pressure_no_lapack.py"
SPEC = importlib.util.spec_from_file_location("wall_pressure_no_lapack_tool", TOOL_PATH)
assert SPEC is not None and SPEC.loader is not None
tool = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(tool)

from tensorlbm.boundary import wall_pressure_gradient as wpg  # noqa: E402


def _unavailable(*_args, **_kwargs):
    raise RuntimeError("LAPACK unavailable")


def _spd_matrices(count: int = 100):
    generator = torch.Generator().manual_seed(20261230)
    raw = torch.randn(count, 3, 3, generator=generator, dtype=torch.float64)
    matrix = raw @ raw.transpose(-1, -2) + 0.05 * torch.eye(3, dtype=torch.float64)
    rhs = torch.randn(count, 3, 1, generator=generator, dtype=torch.float64)
    return matrix, rhs


def test_legacy_path_reproduces_four_no_lapack_failures():
    evidence = tool._legacy_reproduction(tool._cases())
    assert evidence["cases"] == 4
    assert evidence["runtime_failures"] == 4
    assert all(item["error"] == "LAPACK unavailable" for item in evidence["details"])


def test_pure_torch_eigvalsh_matches_lapack_on_100_spd_matrices(monkeypatch):
    matrix, _ = _spd_matrices()
    reference = torch.linalg.eigvalsh(matrix)
    monkeypatch.setattr(torch.linalg, "eigvalsh", _unavailable)
    monkeypatch.setattr(torch.linalg, "solve", _unavailable)
    observed = wpg._eigvalsh3_pure_torch(matrix)
    assert torch.isfinite(observed).all()
    assert float((observed - reference).abs().max()) <= 1.0e-12
    assert float(((observed - reference).abs() / reference.abs().clamp_min(1.0e-300)).max()) <= 1.0e-12


def test_pure_torch_solve_matches_lapack_and_residual(monkeypatch):
    matrix, rhs = _spd_matrices()
    reference = torch.linalg.solve(matrix, rhs)
    monkeypatch.setattr(torch.linalg, "eigvalsh", _unavailable)
    monkeypatch.setattr(torch.linalg, "solve", _unavailable)
    observed = wpg._solve3_spd_pure_torch(matrix, rhs)
    assert torch.isfinite(observed).all()
    assert float((observed - reference).abs().max()) <= 1.0e-12
    assert float(((observed - reference).abs() / reference.abs().clamp_min(1.0e-300)).max()) <= 1.0e-12
    assert float((matrix @ observed - rhs).abs().max()) <= 1.0e-12


def test_chunked_wrappers_use_fallback_without_lapack(monkeypatch):
    matrix, rhs = _spd_matrices()
    reference_eig = torch.linalg.eigvalsh(matrix)
    reference_solve = torch.linalg.solve(matrix, rhs)
    monkeypatch.setattr(torch.linalg, "eigvalsh", _unavailable)
    monkeypatch.setattr(torch.linalg, "solve", _unavailable)
    monkeypatch.setattr(wpg, "LINALG_MAX_BATCH", 7)
    assert torch.allclose(wpg._eigvalsh_chunked(matrix), reference_eig, rtol=1.0e-12, atol=1.0e-12)
    assert torch.allclose(wpg._solve_chunked(matrix, rhs), reference_solve, rtol=1.0e-12, atol=1.0e-12)


@pytest.mark.parametrize("case", tool._cases(), ids=lambda item: item["name"])
def test_sampler_matches_reference_without_lapack(case, monkeypatch):
    reference = tool._run_case(case)
    monkeypatch.setattr(torch.linalg, "eigvalsh", _unavailable)
    monkeypatch.setattr(torch.linalg, "solve", _unavailable)
    observed = tool._run_case(case)
    assert torch.equal(observed.valid, reference.valid)
    assert observed.valid_nodes == reference.valid_nodes
    assert torch.isfinite(observed.vector).all()
    assert torch.isfinite(observed.magnitude).all()
    torch.testing.assert_close(observed.vector, reference.vector, rtol=1.0e-10, atol=1.0e-12)
    torch.testing.assert_close(observed.magnitude, reference.magnitude, rtol=1.0e-10, atol=1.0e-12)


def test_rank_deficient_and_empty_cases_remain_fail_closed(monkeypatch):
    monkeypatch.setattr(torch.linalg, "eigvalsh", _unavailable)
    monkeypatch.setattr(torch.linalg, "solve", _unavailable)
    for case in (tool._rank_deficient_case(), tool._empty_case()):
        result = tool._run_case(case)
        assert result.valid_nodes == 0
        assert not bool(result.valid.any())
        assert torch.isfinite(result.vector).all()
        assert torch.isfinite(result.magnitude).all()


def test_fallback_rejects_non_3x3_inputs():
    with pytest.raises(ValueError, match="3×3"):
        wpg._eigvalsh3_pure_torch(torch.eye(2, dtype=torch.float64))
    with pytest.raises(ValueError, match="3×3"):
        wpg._solve3_spd_pure_torch(torch.eye(2, dtype=torch.float64), torch.ones(2, 1, dtype=torch.float64))


def test_check_evidence_accepts_canonical_bundle():
    evidence = tool.build_evidence()
    assert evidence["summary"]["all_passed"] is True
    assert tool.check_evidence(evidence) == []


@pytest.mark.parametrize(
    "mutate",
    [
        lambda data: data["legacy_no_lapack"].update(runtime_failures=3),
        lambda data: data["cases"][0].update(valid_mask_equal=False),
        lambda data: data["cases"][0].update(vector_max_rel=1.0e-9),
        lambda data: data["matrices"].update(eig_max_rel=1.0e-11),
        lambda data: data["summary"].update(all_passed=False),
        lambda data: data["cases"].pop(),
    ],
)
def test_check_evidence_rejects_semantic_mutations(mutate):
    evidence = copy.deepcopy(tool.build_evidence())
    mutate(evidence)
    assert tool.check_evidence(evidence)


def test_cli_check_accepts_written_evidence(tmp_path, capsys):
    output = tmp_path / "evidence.json"
    evidence = tool.build_evidence()
    output.write_text(json.dumps(evidence), encoding="utf-8")
    assert tool.main(["--check", str(output)]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload == {"check": "PASS", "errors": []}
