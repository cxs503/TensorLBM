from __future__ import annotations

import math

import pytest
import torch

from tensorlbm import postprocess
from tensorlbm.theme_siteadapt_1230_1325_95_linalg import (
    eigvalsh3,
    lstsq_two_column,
)


def _unavailable(*_args, **_kwargs):
    raise RuntimeError("LAPACK unavailable")


def _scale_relative_error(observed: torch.Tensor, reference: torch.Tensor) -> float:
    denominator = max(float(reference.abs().max()), 1.0e-300)
    return float((observed - reference).abs().max()) / denominator


def _component_relative_error(observed, reference) -> float:
    return max(
        abs(float(got) - float(ref)) / max(abs(float(ref)), 1.0e-300)
        for got, ref in zip(observed, reference)
    )


def _lambda2_cases():
    uniform = (
        torch.full((6, 8, 10), 0.05),
        torch.zeros(6, 8, 10),
        torch.zeros(6, 8, 10),
    )
    yy = torch.arange(20, dtype=torch.float32).view(1, 20, 1).expand(6, 20, 20)
    xx = torch.arange(20, dtype=torch.float32).view(1, 1, 20).expand(6, 20, 20)
    rotation = (-0.1 * yy, 0.1 * xx, torch.zeros_like(xx))
    cases = [uniform, rotation]
    for seed in range(4):
        generator = torch.Generator().manual_seed(seed)
        cases.append(
            (
                torch.randn(6, 8, 10, generator=generator),
                torch.randn(6, 8, 10, generator=generator),
                torch.randn(6, 8, 10, generator=generator),
            )
        )
    for scale in (1.0e-6, 1.0e6):
        generator = torch.Generator().manual_seed(77)
        cases.append(
            (
                scale * torch.randn(6, 8, 10, generator=generator),
                scale * torch.randn(6, 8, 10, generator=generator),
                scale * torch.randn(6, 8, 10, generator=generator),
            )
        )
    return cases


def _added_mass_cases(count: int = 50):
    cases = []
    for index in range(count):
        generator = torch.Generator().manual_seed(1000 + index)
        length = 64 + (index % 5) * 16
        time = torch.arange(length, dtype=torch.float32)
        omega = 0.03 + 0.01 * (index % 7)
        amplitude = 0.1 + 0.05 * (index % 4)
        phase = 0.1 * index
        motion = amplitude * torch.sin(omega * time + phase)
        motion_rate = torch.gradient(motion, spacing=1.0)[0]
        added_mass = 0.5 + 0.02 * index
        damping = 0.05 + 0.001 * index
        force = (
            -(omega**2) * added_mass * motion
            - omega * damping * motion_rate
        )
        cases.append((force, motion, omega, added_mass, damping))
    return cases


def test_legacy_direct_calls_reproduce_three_runtime_failures(monkeypatch):
    monkeypatch.setattr(torch.linalg, "eigvalsh", _unavailable)
    monkeypatch.setattr(torch.linalg, "lstsq", _unavailable)
    monkeypatch.setattr(postprocess, "eigvalsh3", torch.linalg.eigvalsh)
    monkeypatch.setattr(
        postprocess,
        "lstsq_two_column",
        lambda design, target: torch.linalg.lstsq(design, target).solution,
    )
    ux, uy, uz = _lambda2_cases()[2]
    force, motion, omega, _, _ = _added_mass_cases(1)[0]
    with pytest.raises(RuntimeError, match="LAPACK unavailable"):
        postprocess.compute_lambda2_criterion(ux, uy, uz)
    with pytest.raises(RuntimeError, match="LAPACK unavailable"):
        postprocess.compute_added_mass_2d(force, force, motion, omega)
    with pytest.raises(RuntimeError, match="LAPACK unavailable"):
        postprocess.compute_added_mass_3d(force, force, force, motion, omega)


@pytest.mark.parametrize(
    "dtype,tolerance",
    [(torch.float32, 1.0e-5), (torch.float64, 1.0e-12)],
)
def test_eigvalsh3_matches_1000_symmetric_matrices(monkeypatch, dtype, tolerance):
    generator = torch.Generator().manual_seed(20261230)
    raw = torch.randn(1000, 3, 3, generator=generator, dtype=dtype)
    matrices = 0.5 * (raw + raw.transpose(-1, -2))
    reference = torch.linalg.eigvalsh(matrices)
    monkeypatch.setattr(torch.linalg, "eigvalsh", _unavailable)
    observed = eigvalsh3(matrices)
    assert torch.isfinite(observed).all()
    assert _scale_relative_error(observed, reference) <= tolerance


@pytest.mark.parametrize("scale", [1.0e-200, 1.0e200])
def test_eigvalsh3_float64_extreme_scale(monkeypatch, scale):
    generator = torch.Generator().manual_seed(19)
    raw = torch.randn(32, 3, 3, generator=generator, dtype=torch.float64)
    matrices = scale * 0.5 * (raw + raw.transpose(-1, -2))
    reference = torch.linalg.eigvalsh(matrices)
    monkeypatch.setattr(torch.linalg, "eigvalsh", _unavailable)
    observed = eigvalsh3(matrices)
    assert torch.isfinite(observed).all()
    assert _scale_relative_error(observed, reference) <= 1.0e-12


def test_eigvalsh3_zero_and_unbatched(monkeypatch):
    monkeypatch.setattr(torch.linalg, "eigvalsh", _unavailable)
    assert torch.equal(eigvalsh3(torch.zeros(3, 3)), torch.zeros(3))
    batched = eigvalsh3(torch.zeros(4, 3, 3))
    assert torch.equal(batched, torch.zeros(4, 3))


@pytest.mark.parametrize(
    "matrix",
    [
        torch.eye(2),
        torch.tensor([[float("nan"), 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]),
        torch.eye(3, dtype=torch.int64),
    ],
)
def test_eigvalsh3_rejects_invalid_input(matrix):
    with pytest.raises((TypeError, ValueError)):
        eigvalsh3(matrix)


def test_lambda2_eight_fields_match_lapack_without_lapack(monkeypatch):
    cases = _lambda2_cases()
    references = [postprocess.compute_lambda2_criterion(*case) for case in cases]
    monkeypatch.setattr(torch.linalg, "eigvalsh", _unavailable)
    observed = [postprocess.compute_lambda2_criterion(*case) for case in cases]
    assert len(observed) == 8
    for got, reference in zip(observed, references):
        assert torch.isfinite(got).all()
        assert _scale_relative_error(got, reference) <= 1.0e-5


def test_added_mass_100_cases_match_lapack_without_lapack(monkeypatch):
    cases = _added_mass_cases(50)
    references_2d = []
    references_3d = []
    for force, motion, omega, _, _ in cases:
        references_2d.append(
            postprocess.compute_added_mass_2d(force, force, motion, omega)
        )
        references_3d.append(
            postprocess.compute_added_mass_3d(force, force, force, motion, omega)
        )
    monkeypatch.setattr(torch.linalg, "lstsq", _unavailable)
    observed_2d = []
    observed_3d = []
    for force, motion, omega, _, _ in cases:
        observed_2d.append(
            postprocess.compute_added_mass_2d(force, force, motion, omega)
        )
        observed_3d.append(
            postprocess.compute_added_mass_3d(force, force, force, motion, omega)
        )
    assert len(observed_2d) == len(observed_3d) == 50
    assert max(
        _component_relative_error(got, reference)
        for got, reference in zip(observed_2d, references_2d)
    ) <= 1.0e-5
    assert max(
        _component_relative_error(got, reference)
        for got, reference in zip(observed_3d, references_3d)
    ) <= 1.0e-5


def test_added_mass_recovers_known_coefficients_without_lapack(monkeypatch):
    monkeypatch.setattr(torch.linalg, "lstsq", _unavailable)
    for force, motion, omega, added_mass, damping in _added_mass_cases(8):
        observed_2d = postprocess.compute_added_mass_2d(force, force, motion, omega)
        observed_3d = postprocess.compute_added_mass_3d(force, force, force, motion, omega)
        assert observed_2d == pytest.approx((added_mass, damping), rel=1.0e-4)
        assert observed_3d == pytest.approx((added_mass, damping), rel=1.0e-4)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_lstsq_rank_deficient_matches_minimum_norm(monkeypatch, dtype):
    generator = torch.Generator().manual_seed(31)
    design = torch.randn(64, 2, generator=generator, dtype=dtype)
    design[:, 1] = design[:, 0]
    target = torch.randn(64, 1, generator=generator, dtype=dtype)
    reference = torch.linalg.lstsq(design, target).solution
    monkeypatch.setattr(torch.linalg, "lstsq", _unavailable)
    observed = lstsq_two_column(design, target)
    assert torch.isfinite(observed).all()
    assert _component_relative_error(observed.flatten(), reference.flatten()) <= 1.0e-5


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_lstsq_100_random_cases_match_lapack(monkeypatch, dtype):
    generator = torch.Generator().manual_seed(41)
    designs = torch.randn(100, 48, 2, generator=generator, dtype=dtype)
    targets = torch.randn(100, 48, 1, generator=generator, dtype=dtype)
    references = torch.linalg.lstsq(designs, targets).solution
    monkeypatch.setattr(torch.linalg, "lstsq", _unavailable)
    observed = torch.stack(
        [lstsq_two_column(design, target) for design, target in zip(designs, targets)]
    )
    assert torch.isfinite(observed).all()
    assert _scale_relative_error(observed, references) <= 1.0e-5


def test_lstsq_zero_design_returns_zero(monkeypatch):
    monkeypatch.setattr(torch.linalg, "lstsq", _unavailable)
    design = torch.zeros(16, 2)
    target = torch.ones(16, 1)
    assert torch.equal(lstsq_two_column(design, target), torch.zeros(2, 1))


@pytest.mark.parametrize(
    "design,target",
    [
        (torch.ones(8, 3), torch.ones(8, 1)),
        (torch.ones(8, 2), torch.ones(7, 1)),
        (torch.tensor([[1.0, float("nan")], [2.0, 3.0]]), torch.ones(2, 1)),
        (torch.ones(8, 2, dtype=torch.float64), torch.ones(8, 1, dtype=torch.float32)),
    ],
)
def test_lstsq_rejects_invalid_input(design, target):
    with pytest.raises((TypeError, ValueError)):
        lstsq_two_column(design, target)


def test_public_postprocess_calls_do_not_use_lapack(monkeypatch):
    monkeypatch.setattr(torch.linalg, "eigvalsh", _unavailable)
    monkeypatch.setattr(torch.linalg, "lstsq", _unavailable)
    ux, uy, uz = _lambda2_cases()[3]
    force, motion, omega, _, _ = _added_mass_cases(1)[0]
    assert torch.isfinite(postprocess.compute_lambda2_criterion(ux, uy, uz)).all()
    assert all(
        math.isfinite(value)
        for value in postprocess.compute_added_mass_2d(force, force, motion, omega)
    )
    assert all(
        math.isfinite(value)
        for value in postprocess.compute_added_mass_3d(force, force, force, motion, omega)
    )


def test_normal_path_still_calls_lapack(monkeypatch):
    eig_calls = 0
    lstsq_calls = 0
    original_eig = torch.linalg.eigvalsh
    original_lstsq = torch.linalg.lstsq

    def counted_eig(*args, **kwargs):
        nonlocal eig_calls
        eig_calls += 1
        return original_eig(*args, **kwargs)

    def counted_lstsq(*args, **kwargs):
        nonlocal lstsq_calls
        lstsq_calls += 1
        return original_lstsq(*args, **kwargs)

    monkeypatch.setattr(torch.linalg, "eigvalsh", counted_eig)
    monkeypatch.setattr(torch.linalg, "lstsq", counted_lstsq)
    eigvalsh3(torch.eye(3))
    lstsq_two_column(torch.ones(8, 2), torch.ones(8, 1))
    assert eig_calls == lstsq_calls == 1


def test_invalid_lapack_output_triggers_fallback(monkeypatch):
    monkeypatch.setattr(
        torch.linalg, "eigvalsh", lambda *_args, **_kwargs: torch.full((3,), float("nan"))
    )

    class _InvalidLstsq:
        solution = torch.full((2, 1), float("nan"))

    monkeypatch.setattr(torch.linalg, "lstsq", lambda *_args, **_kwargs: _InvalidLstsq())
    assert torch.isfinite(eigvalsh3(torch.eye(3))).all()
    assert torch.isfinite(lstsq_two_column(torch.ones(8, 2), torch.ones(8, 1))).all()


def _evidence_tool():
    import importlib.util
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    path = root / "benchmarks" / "theme_siteadapt_1230_1325_95_postprocess_no_lapack.py"
    spec = importlib.util.spec_from_file_location("postprocess_no_lapack_evidence", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_check_evidence_accepts_canonical_bundle():
    tool = _evidence_tool()
    assert tool.check_evidence(tool.build_evidence()) == []


@pytest.mark.parametrize(
    "mutate",
    [
        lambda data: data["legacy_no_lapack"].update(runtime_failures=2),
        lambda data: data["lambda2"].update(max_rel=1.0e-4),
        lambda data: data["lambda2"]["cases"][0].update(finite=False),
        lambda data: data["added_mass"].update(count_2d=49),
        lambda data: data["added_mass"].update(max_rel_2d=1.0e-4),
        lambda data: data["matrices"]["eigenvalues"]["float32"].update(max_rel=1.0e-4),
        lambda data: data["matrices"]["least_squares"]["float64"].update(finite=False),
        lambda data: data["matrices"]["least_squares_extreme"].update(max_rel=1.0e-11),
        lambda data: data["source_sha256"].update({"src/tensorlbm/postprocess.py": "0" * 64}),
        lambda data: data["thresholds"].update(case_max_rel=1.0e-4),
        lambda data: data["summary"].update(all_passed=False),
        lambda data: data["summary"].update(lambda2_max_rel=0.0),
    ],
)
def test_check_evidence_rejects_semantic_mutations(mutate):
    import copy

    tool = _evidence_tool()
    data = copy.deepcopy(tool.build_evidence())
    mutate(data)
    assert tool.check_evidence(data)


def test_cli_check_accepts_written_evidence(tmp_path, capsys):
    import json

    tool = _evidence_tool()
    output = tmp_path / "evidence.json"
    output.write_text(json.dumps(tool.build_evidence()), encoding="utf-8")
    assert tool.main(["--check", str(output)]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload == {"check": "PASS", "errors": []}


def test_cli_bundle_writes_evidence_verdict_and_report(tmp_path):
    import json

    tool = _evidence_tool()
    assert tool.main(["--bundle", str(tmp_path)]) == 0
    evidence = json.loads((tmp_path / "evidence.json").read_text(encoding="utf-8"))
    verdict = json.loads((tmp_path / "verdict.json").read_text(encoding="utf-8"))
    report = (tmp_path / "report.md").read_text(encoding="utf-8")
    assert evidence["summary"]["all_passed"] is True
    assert verdict["status"] == "implementation-complete-pending-independent-verification"
    assert verdict["engineering_acceptance"] == "not_run"
    assert "No physical field figure is included" in report


@pytest.mark.parametrize("rows", [1, 2, 3, 10])
@pytest.mark.parametrize("scale", [1.0e-200, 1.0e200])
def test_lstsq_extreme_scale_matches_lapack(monkeypatch, rows, scale):
    generator = torch.Generator().manual_seed(500 + rows)
    design = scale * torch.randn(rows, 2, generator=generator, dtype=torch.float64)
    target = torch.randn(rows, 1, generator=generator, dtype=torch.float64)
    reference = torch.linalg.lstsq(design, target).solution
    monkeypatch.setattr(torch.linalg, "lstsq", _unavailable)
    observed = lstsq_two_column(design, target)
    assert torch.isfinite(observed).all()
    assert _component_relative_error(observed.flatten(), reference.flatten()) <= 1.0e-12
