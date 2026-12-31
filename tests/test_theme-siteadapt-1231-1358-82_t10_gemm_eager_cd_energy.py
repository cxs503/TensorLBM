"""T10 gate: GEMM common module vs eager path — C_D / energy consistency.

Same grid, same step count, fp64, CPU.  Predeclared gate: relative
difference of C_D and of the total energy (sum f) between every GEMM
collision form (split / packed) and the eager reference is at most 1e-10,
and the two implementations must actually differ at the bit level
(non-triviality witness) so the gate cannot pass vacuously.
"""

from __future__ import annotations

import importlib.util
import json
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "benchmarks" / "theme-siteadapt-1231-1358-82_t10_gemm_eager_cd_energy.py"
SPEC = importlib.util.spec_from_file_location("t10_gemm_eager_cd_energy", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
MOD = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MOD)

CD_REL_TOL = MOD.CD_REL_TOL
E_REL_TOL = MOD.E_REL_TOL
STEPS = MOD.STEPS
GEMM_FORMS = MOD.GEMM_FORMS


@pytest.fixture(scope="module")
def record() -> dict:
    return MOD.run_consistency()


def test_gate_cd_and_energy_within_1e_10(record: dict) -> None:
    assert len(record["arms"]) == len(GEMM_FORMS)
    for arm in record["arms"]:
        assert arm["cd_rel_diff"] <= CD_REL_TOL, (
            f"form={arm['form']}: C_D rel diff {arm['cd_rel_diff']:.3e} > {CD_REL_TOL}"
        )
        assert arm["energy_rel_diff"] <= E_REL_TOL, (
            f"form={arm['form']}: energy rel diff {arm['energy_rel_diff']:.3e} > {E_REL_TOL}"
        )
        assert arm["cd_pass"] and arm["energy_pass"]


def test_paths_are_genuinely_different(record: dict) -> None:
    """The GEMM and eager chains must not be the same code path (vacuous gate guard)."""
    assert record["non_trivial"]["paths_differ"], (
        "GEMM and eager rollouts are bit-identical: the consistency gate is vacuous"
    )
    # fp64 rounding-level divergence: positive but far below the gate.
    assert 0.0 < record["non_trivial"]["max_state_diff"] < 1e-12


def test_case_is_pinned(record: dict) -> None:
    case = record["case"]
    assert case["lattice"] == "D3Q19"
    assert case["grid"] == [8, 10, 20]
    assert case["steps"] == STEPS == 50
    assert case["tau"] == 0.5036
    assert case["u_in"] == 0.08


def test_evidence_json_roundtrip(tmp_path: Path, record: dict) -> None:
    out = tmp_path / "t10_gemm_eager_cd_energy.json"
    out.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    data = json.loads(out.read_text(encoding="utf-8"))
    assert data["all_pass"] is True
    assert data["gate"] == {"cd_rel_tol": 1e-10, "e_rel_tol": 1e-10}
    assert [a["form"] for a in data["arms"]] == list(GEMM_FORMS)


def test_container_wallclock_budget() -> None:
    """The whole gate must stay a container micro-test (< 120 s)."""
    t0 = time.time()
    MOD.run_consistency()
    assert time.time() - t0 < 120.0
