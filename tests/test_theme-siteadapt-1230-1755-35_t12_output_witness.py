from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
PROBE_PATH = ROOT / "tools" / "theme-siteadapt-1230-1755-35_t12_output_witness_probe.py"
BENCHMARK_PATH = ROOT / "benchmarks" / "theme_siteadapt_t12_thread_scale.py"


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


PROBE = _load("t12_output_witness_probe", PROBE_PATH)
BENCHMARK = _load("t12_output_witness_benchmark", BENCHMARK_PATH)


@pytest.fixture(scope="module")
def audit() -> dict[str, object]:
    return PROBE.run_audit()


def test_predeclared_catalogue_is_complete_and_unique() -> None:
    faults = [(shape, fault) for shape in PROBE.GEMM_SHAPES for fault in PROBE.GEMM_FAULTS]
    faults += [(grid, fault) for grid in PROBE.STEP_GRIDS for fault in PROBE.STEP_FAULTS]
    assert len(faults) == PROBE.FAULT_COUNT == 12
    assert len(set(faults)) == 12
    assert PROBE.CONTROL_COUNT == 4


def test_audit_summary_matches_predeclared_acceptance(audit: dict[str, object]) -> None:
    assert audit["summary"] == {
        "before_false_accepts": 12,
        "after_rejected": 12,
        "after_crashed": 0,
        "legal_controls_accepted": 4,
        "status": "PASS",
    }


def test_pre_fix_source_reproduces_twelve_false_accepts(audit: dict[str, object]) -> None:
    before = audit["before"]
    assert before["summary"]["false_accepts"] == 12
    assert before["summary"]["rejected"] == 0
    assert before["summary"]["crashed"] == 0
    assert all(case["accepted"] is True for case in before["fault_cases"])


@pytest.mark.parametrize(
    "shape,fault",
    [(shape, fault) for shape in PROBE.GEMM_SHAPES for fault in PROBE.GEMM_FAULTS],
)
def test_post_fix_gemm_fault_is_rejected(audit: dict[str, object], shape, fault) -> None:
    case = next(
        case
        for case in audit["after"]["fault_cases"]
        if case["kind"] == "gemm" and case["shape"] == list(shape) and case["fault"] == fault
    )
    assert case["accepted"] is False
    assert case["rejected"] is True
    assert case.get("crashed", False) is False
    assert "witness" in case["error"]


@pytest.mark.parametrize(
    "grid,fault",
    [(grid, fault) for grid in PROBE.STEP_GRIDS for fault in PROBE.STEP_FAULTS],
)
def test_post_fix_step_fault_is_rejected(audit: dict[str, object], grid, fault) -> None:
    case = next(
        case
        for case in audit["after"]["fault_cases"]
        if case["kind"] == "step" and case["grid"] == grid and case["fault"] == fault
    )
    assert case["accepted"] is False
    assert case["rejected"] is True
    assert case.get("crashed", False) is False
    assert "witness" in case["error"]


@pytest.mark.parametrize("shape", PROBE.GEMM_SHAPES)
def test_post_fix_gemm_legal_control_is_accepted(audit: dict[str, object], shape) -> None:
    case = next(
        case
        for case in audit["after"]["legal_controls"]
        if case["kind"] == "gemm" and case["shape"] == list(shape)
    )
    assert case["accepted"] is True
    assert case["median_ms"] > 0


@pytest.mark.parametrize("grid", PROBE.STEP_GRIDS)
def test_post_fix_step_legal_control_is_accepted(audit: dict[str, object], grid) -> None:
    case = next(
        case
        for case in audit["after"]["legal_controls"]
        if case["kind"] == "step" and case["grid"] == grid
    )
    assert case["accepted"] is True
    assert case["median_ms"] > 0


def test_post_fix_evidence_is_bound_to_current_benchmark(audit: dict[str, object]) -> None:
    assert audit["after"]["benchmark"]["sha256"] == PROBE._sha256(BENCHMARK_PATH.read_bytes())


def test_benchmark_rows_record_witness_contract() -> None:
    gemm = BENCHMARK._run_gemm_shape((19, 19, 4096), 1, 2, 1, PROBE.SEED)
    step = BENCHMARK._run_step_grid(8, 1, 2, 1, PROBE.SEED)
    assert gemm["witness"]["calls"] == 3
    assert step["witness"]["calls"] == 3
    assert gemm["witness"]["kind"] == step["witness"]["kind"] == "scalar_output"
    assert step["witness"]["separation"] > 1e-12


def test_measure_witnessed_accepts_distinct_outputs() -> None:
    state = {"value": 0.0}

    def activate(index: int) -> None:
        state["value"] = float(index + 1)

    def restore() -> None:
        state["value"] = 0.0

    def run() -> torch.Tensor:
        return torch.tensor([state["value"]])

    samples = BENCHMARK._measure_witnessed(
        run,
        repeats=2,
        warmup=1,
        witness_index=0,
        expected=[torch.tensor(1.0), torch.tensor(2.0), torch.tensor(3.0)],
        activate=activate,
        restore=restore,
    )
    assert len(samples) == 2
    assert all(sample >= 0 for sample in samples)
    assert state["value"] == 0.0


def test_measure_witnessed_restores_input_after_failure() -> None:
    state = {"value": 0.0}

    def activate(index: int) -> None:
        state["value"] = float(index + 1)

    def restore() -> None:
        state["value"] = 0.0

    def run() -> torch.Tensor:
        return torch.tensor([99.0])

    with pytest.raises(AssertionError, match="witness mismatch"):
        BENCHMARK._measure_witnessed(
            run,
            repeats=1,
            warmup=0,
            witness_index=0,
            expected=[torch.tensor(1.0)],
            activate=activate,
            restore=restore,
        )
    assert state["value"] == 0.0


def test_check_rejects_tampered_summary(audit: dict[str, object]) -> None:
    tampered = json.loads(json.dumps(audit))
    tampered["summary"]["after_rejected"] = 11
    with pytest.raises(ValueError, match="summary"):
        PROBE.validate_report(tampered)


def test_check_rejects_tampered_source_identity(audit: dict[str, object]) -> None:
    tampered = json.loads(json.dumps(audit))
    tampered["after"]["benchmark"]["sha256"] = "0" * 64
    with pytest.raises(ValueError, match="source hash"):
        PROBE.validate_report(tampered)


def test_cli_check_accepts_real_audit(audit: dict[str, object], tmp_path: Path) -> None:
    path = tmp_path / "audit.json"
    path.write_text(json.dumps(audit, allow_nan=False), encoding="utf-8")
    proc = subprocess.run(
        [sys.executable, str(PROBE_PATH), "--check", str(path)],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    assert proc.returncode == 0, proc.stderr
    assert json.loads(proc.stdout)["ok"] is True
