"""GAP-LBM-SPHERE ledger-closure tests (P9102W3-N01, mission 34457).

Independent re-verification of the merged curved-boundary / sphere-flow
implementation on main (TensorLBM#1784/#1797/#1916/#1943 + TensorBEM#761),
per the feature_ledger criterion:

    【基准牵引|球绕流阻力关联｜ref: Clift-Grace-Weber 球阻力标准关联
    （Schiller-Naumann 0.1<Re<1000）｜判据: C_D vs 关联值 <8%】
    曲面边界力法+球体绕流验证

These tests verify the INVARIANTS of the implementation (reference values,
BFL kernel physics, negative controls) plus the acceptance-criteria checks
(Stokes limit, Re scan, mesh refinement) against the zero-hand-copy results
JSON produced by the closure runner.

Negative controls (>= 2, per C6):
    * NC1: BFL force ledger produces zero force in a quiescent fluid
           (no spurious momentum).
    * NC2: when the curved-boundary force term is disabled (--no-force),
           the measured C_D is exactly 0 (|C_D| <= 1e-6).
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path

import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from tensorlbm.bfl_common import (  # noqa: E402
    bfl_boundary_link_indices,
    bfl_force_ledger_sparse,
)
from tensorlbm.d3q19 import equilibrium3d  # noqa: E402
from tensorlbm.interpolated_bc import compute_q_sphere  # noqa: E402

CASE_DIR = REPO_ROOT / "benchmarks" / "LBM-SPHERE-DRAG-SN-CLOSURE"
ARTIFACTS = REPO_ROOT / "artifacts" / "LBM-SPHERE-DRAG-SN-CLOSURE"


# ---------------------------------------------------------------------------
# Reference values (pre-registered, recomputed in-environment)
# ---------------------------------------------------------------------------
def cd_ref_schiller_naumann(re: float) -> float:
    return 24.0 / re * (1.0 + 0.15 * re**0.687)


def cd_ref_stokes(re: float) -> float:
    return 24.0 / re


def cd_ref_clift_gauvin(re: float) -> float:
    return 24.0 / re * (1.0 + 0.1315 * re ** (0.82 - 0.05 * math.log10(re)))


class TestReferenceValues:
    """C8: reference values must be exact (zero hand-copy)."""

    def test_schiller_naumann_re100(self) -> None:
        assert cd_ref_schiller_naumann(100.0) == pytest.approx(1.0917310910948732, rel=1e-12)

    def test_schiller_naumann_re1000(self) -> None:
        assert cd_ref_schiller_naumann(1000.0) == pytest.approx(0.438288140019997, rel=1e-12)

    def test_stokes_re1(self) -> None:
        assert cd_ref_stokes(1.0) == 24.0

    def test_clift_gauvin_re100(self) -> None:
        # Clift-Gauvin at Re=100 (repo cross-reference, verified/sphere_re100)
        assert cd_ref_clift_gauvin(100.0) == pytest.approx(1.1092345787735252, rel=1e-12)


# ---------------------------------------------------------------------------
# BFL kernel invariants (negative control NC1)
# ---------------------------------------------------------------------------
class TestBFLNoSpuriousForce:
    """NC1: BFL force ledger must produce zero force in a quiescent fluid."""

    def _quiescent_case(self, n: int = 16, r: float = 4.0) -> tuple:
        cx = cy = cz = n / 2.0
        mask, q = compute_q_sphere(n, n, n, cx, cy, cz, r, torch.device("cpu"))
        links = bfl_boundary_link_indices(mask, q, lattice="D3Q19")
        ones = torch.ones(n, n, n, dtype=torch.float32)
        f = equilibrium3d(
            ones,
            torch.zeros(n, n, n, dtype=torch.float32),
            torch.zeros(n, n, n, dtype=torch.float32),
            torch.zeros(n, n, n, dtype=torch.float32),
            device=torch.device("cpu"),
        )
        return f, f.clone(), links

    def test_zero_velocity_zero_force(self) -> None:
        f, f_prev, links = self._quiescent_case()
        force, _ = bfl_force_ledger_sparse(f, f_prev, links)
        assert abs(float(force[0].item())) < 1e-12
        assert abs(float(force[1].item())) < 1e-12
        assert abs(float(force[2].item())) < 1e-12

    def test_force_disabled_runner_reports_zero(self) -> None:
        """NC2: --no-force runner must report C_D = 0 (|C_D| <= 1e-6)."""
        result = subprocess.run(
            [
                sys.executable,
                str(CASE_DIR / "run.py"),
                "--Re",
                "100",
                "--D",
                "8",
                "--steps",
                "50",
                "--u-in",
                "0.05",
                "--lat",
                "2.0",
                "--up",
                "2.0",
                "--down",
                "3.0",
                "--sample",
                "10",
                "--window-frac",
                "0.3",
                "--no-force",
                "--threads",
                "4",
                "--out",
                str(ARTIFACTS / "nc2_no_force.json"),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert result.returncode == 0, result.stderr
        out = ARTIFACTS / "nc2_no_force.json" / "case_Re100_D8.json"
        data = json.loads(out.read_text())
        assert data["no_force"] is True
        assert abs(data["Cd"]) <= 1e-6


# ---------------------------------------------------------------------------
# Runner contract (C8: zero hand-copy, standard JSON schema)
# ---------------------------------------------------------------------------
class TestRunnerContract:
    def test_runner_output_schema(self) -> None:
        """The runner must emit the standard result schema (all keys present)."""
        result = subprocess.run(
            [
                sys.executable,
                str(CASE_DIR / "run.py"),
                "--Re",
                "100",
                "--D",
                "8",
                "--steps",
                "50",
                "--u-in",
                "0.05",
                "--lat",
                "2.0",
                "--up",
                "2.0",
                "--down",
                "3.0",
                "--sample",
                "10",
                "--window-frac",
                "0.3",
                "--threads",
                "4",
                "--out",
                str(ARTIFACTS / "contract_test.json"),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert result.returncode == 0, result.stderr
        out = ARTIFACTS / "contract_test.json" / "case_Re100_D8.json"
        data = json.loads(out.read_text())
        for key in (
            "D",
            "Re",
            "re_eff",
            "tau",
            "nu",
            "u_in",
            "ma",
            "domain",
            "Cd",
            "Cd_ref_SN",
            "Cd_ref_Stokes",
            "Cd_ref_CG",
            "rel_error_SN",
            "rel_error_Stokes",
            "within_tol_8pct",
            "within_tol_5pct_stokes",
            "blockage_pct",
            "bfl_links",
            "steps",
            "diverged",
            "n_samples",
            "n_window",
            "history",
        ):
            assert key in data, f"missing key {key}"


# ---------------------------------------------------------------------------
# Acceptance-criteria checks (against the zero-hand-copy results JSON)
# ---------------------------------------------------------------------------
def _load_results() -> dict:
    """Load the closure results.json (zero-hand-copy source for the verdict)."""
    results_path = ARTIFACTS / "results.json"
    if not results_path.exists():
        pytest.skip("closure results.json not yet produced (cluster run pending)")
    return json.loads(results_path.read_text())


class TestAcceptanceCriteria:
    """C1-C5: adjudicate the acceptance criteria against the results JSON."""

    def test_c1_stokes_limit_re1(self) -> None:
        """C1: Re=1, |C_D/C_D_Stokes - 1| <= 0.05."""
        results = _load_results()
        case = results["cases"].get("Re1_D40")
        if case is None:
            pytest.skip("Re=1 case not in results")
        assert abs(case["rel_error_Stokes"]) <= 0.05

    def test_c2_re_scan_within_8pct(self) -> None:
        """C2: Re=100/200/300/500/700/1000, C_D vs S-N <= 8%."""
        results = _load_results()
        for tag in ("Re100_D40", "Re200_D24", "Re300_D24", "Re500_D40", "Re700_D24", "Re1000_D24"):
            case = results["cases"].get(tag)
            if case is None:
                pytest.skip(f"{tag} not in results")
            assert abs(case["rel_error_SN"]) <= 0.08, f"{tag}: {case['rel_error_SN'] * 100:.2f}%"

    def test_c2_monotonic_decreasing(self) -> None:
        """C2: C_D(Re) must be monotonically decreasing (no jumps)."""
        results = _load_results()
        re_list = []
        cd_list = []
        for tag in ("Re100_D40", "Re200_D24", "Re300_D24", "Re500_D40", "Re700_D24", "Re1000_D24"):
            case = results["cases"].get(tag)
            if case is None:
                pytest.skip(f"{tag} not in results")
            re_list.append(case["re_eff"])
            cd_list.append(case["Cd"])
        assert all(cd_list[i] > cd_list[i + 1] for i in range(len(cd_list) - 1))

    def test_c4_mesh_refinement(self) -> None:
        """C4: mesh refinement 2x, C_D relative change <= 5%."""
        results = _load_results()
        d24 = results["cases"].get("Re100_D24")
        d48 = results["cases"].get("Re100_D48")
        if d24 is None or d48 is None:
            pytest.skip("mesh-refinement pair not in results")
        change = abs(d48["Cd"] - d24["Cd"]) / d24["Cd"]
        assert change <= 0.05

    def test_c5_stokes_limit_re01(self) -> None:
        """C5: Re->0, C_D*Re -> 24 (deviation <= 5%)."""
        results = _load_results()
        case = results["cases"].get("Re01_D20")
        if case is None:
            pytest.skip("Re=0.1 case not in results")
        cd_re = case["Cd"] * case["re_eff"]
        assert abs(cd_re - 24.0) / 24.0 <= 0.05

    def test_c5_negative_control_no_force(self) -> None:
        """C5: disabling the curved-boundary force gives |C_D| <= 1e-6."""
        results = _load_results()
        case = results["cases"].get("Re100_D24_no_force")
        if case is None:
            pytest.skip("no-force case not in results")
        assert abs(case["Cd"]) <= 1e-6
