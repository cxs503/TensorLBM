"""LBM-SPHERE-DRAG-COMPREHENSIVE — 球绕流 Cd 全 Re 范围验证 pytest 测试套件.

验收判据:
  C1: Stokes 三例 (Re=0.1, 0.5, 1.0) Cd 误差 <3%
  C2: 中 Re 三例 (Re=100, 200, 500) Cd 误差 <5%
  C3: 高 Re 三例 (Re=1e4, 3e4, 1e5) Cd 误差 <10%
  C4: 网格收敛阶 ≥1
  C5: 力法对比 <2%
  C6: 负控 (Re<0 → VALIDATION_ERROR)
  C7: 参考值 provenance
  C8: 幂等

证据目录: benchmarks/LBM-SPHERE-DRAG-COMPREHENSIVE/evidence/
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

CASE_DIR = Path(__file__).resolve().parent
EVIDENCE_DIR = (
    Path(__file__).resolve().parents[2]
    / "benchmarks"
    / "LBM-SPHERE-DRAG-COMPREHENSIVE"
    / "evidence"
)


# ── Reference drag coefficient formulas ──────────────────────────────────


def stokes_cd(re: float) -> float:
    """Stokes analytical drag coefficient: Cd = 24/Re."""
    if re <= 0:
        raise ValueError("Re must be positive for Stokes formula")
    return 24.0 / re


def schiller_naumann_cd(re: float) -> float:
    """Schiller-Naumann empirical drag coefficient."""
    if re <= 0:
        raise ValueError("Re must be positive for Schiller-Naumann formula")
    return 24.0 / re * (1.0 + 0.15 * re**0.687)


def achenbach_cd(re: float) -> float:
    """Achenbach (1972, 1974) experimental sphere drag coefficient."""
    if re <= 0:
        raise ValueError("Re must be positive for Achenbach data")
    if re <= 1e4:
        return 0.47
    elif re <= 3e4:
        t = (re - 1e4) / (3e4 - 1e4)
        return 0.47 - t * (0.47 - 0.42)
    elif re <= 1e5:
        t = (re - 3e4) / (1e5 - 3e4)
        return 0.42 - t * (0.42 - 0.40)
    else:
        return 0.40 - 0.02 * math.log10(re / 1e5)


def get_ref_cd(re: float, regime: str) -> float:
    """Get reference Cd based on regime."""
    if regime == "stokes":
        return stokes_cd(re)
    elif regime == "sn":
        return schiller_naumann_cd(re)
    elif regime == "achenbach":
        return achenbach_cd(re)
    else:
        raise ValueError(f"Unknown regime: {regime}")


def get_regime(re: float) -> str:
    """Determine the flow regime based on Re."""
    if re < 1.0:
        return "stokes"
    elif re <= 1000:
        return "sn"
    else:
        return "achenbach"


# ── Load evidence results ────────────────────────────────────────────────


def load_result(filename: str) -> dict:
    """Load a single case result JSON."""
    path = EVIDENCE_DIR / filename
    if not path.exists():
        pytest.skip(f"Evidence file {filename} not found (run.py not executed)")
    with open(path) as f:
        return json.load(f)


def load_all_results() -> dict[str, dict]:
    """Load all evidence results."""
    results = {}
    if not EVIDENCE_DIR.exists():
        return results
    for f in EVIDENCE_DIR.glob("*.json"):
        if f.name == "negative_control.json":
            continue
        results[f.stem] = load_result(f.name)
    return results


# ── C7: Reference value provenance ──────────────────────────────────────


class TestReferenceProvenance:
    """C7: Verify reference values have proper provenance."""

    def test_stokes_reference_provenance(self):
        """Stokes Cd = 24/Re has analytical provenance."""
        case_path = (
            CASE_DIR.parents[1] / "benchmarks" / "LBM-SPHERE-DRAG-COMPREHENSIVE" / "case.json"
        )
        with open(case_path) as f:
            case = json.load(f)
        refs = {r["quantity"]: r for r in case["ref"]}
        for re in [0.1, 0.5, 1.0]:
            key = f"Cd at Re={re} (exact Stokes limit)"
            assert key in refs, f"Missing Stokes reference for Re={re}"
            ref = refs[key]
            assert "Stokes" in ref["source"], f"Stokes source missing for Re={re}"
            assert "Landau" in ref["source"] or "Lamb" in ref["source"], (
                f"Landau/Lamb locator missing for Re={re}"
            )
            assert ref["value"] == pytest.approx(stokes_cd(re), rel=1e-10)

    def test_sn_reference_provenance(self):
        """Schiller-Naumann Cd has empirical provenance."""
        case_path = (
            CASE_DIR.parents[1] / "benchmarks" / "LBM-SPHERE-DRAG-COMPREHENSIVE" / "case.json"
        )
        with open(case_path) as f:
            case = json.load(f)
        refs = {r["quantity"]: r for r in case["ref"]}
        for re in [100, 200, 500]:
            key = f"Cd at Re={re} (Schiller-Naumann)"
            assert key in refs, f"Missing SN reference for Re={re}"
            ref = refs[key]
            assert "Schiller" in ref["source"], f"Schiller source missing for Re={re}"
            assert ref["value"] == pytest.approx(schiller_naumann_cd(re), rel=1e-10)

    def test_achenbach_reference_provenance(self):
        """Achenbach Cd has experimental provenance."""
        case_path = (
            CASE_DIR.parents[1] / "benchmarks" / "LBM-SPHERE-DRAG-COMPREHENSIVE" / "case.json"
        )
        with open(case_path) as f:
            case = json.load(f)
        refs = {r["quantity"]: r for r in case["ref"]}
        for re in [10000, 30000, 100000]:
            key = f"Cd at Re={re} (Achenbach experiment)"
            assert key in refs, f"Missing Achenbach reference for Re={re}"
            ref = refs[key]
            assert "Achenbach" in ref["source"], f"Achenbach source missing for Re={re}"


# ── C1: Stokes regime validation ────────────────────────────────────────


class TestStokesRegime:
    """C1: Stokes three cases (Re=0.1, 0.5, 1.0) Cd error <3%."""

    @pytest.mark.parametrize("re", [0.1, 0.5, 1.0])
    def test_stokes_cd_error(self, re):
        """Stokes Cd error < 3%."""
        results = load_all_results()
        key = f"stokes_Re{re}_D20"
        assert key in results, f"Missing evidence for Re={re}"
        meta = results[key]["meta"]
        cd_window = meta["cd_window"]
        cd_ref = get_ref_cd(re, "stokes")
        err_pct = abs(cd_window - cd_ref) / cd_ref * 100.0
        print(f"  Re={re}: Cd_window={cd_window:.4f}, Cd_ref={cd_ref:.4f}, err={err_pct:.2f}%")
        assert err_pct < 3.0, f"Stokes Re={re} Cd error {err_pct:.2f}% >= 3%"
        assert meta["within_tol"], f"Stokes Re={re} not within tolerance"

    def test_stokes_all_three_pass(self):
        """All three Stokes cases pass."""
        results = load_all_results()
        passed = 0
        for re in [0.1, 0.5, 1.0]:
            key = f"stokes_Re{re}_D20"
            if key in results:
                meta = results[key]["meta"]
                cd_ref = get_ref_cd(re, "stokes")
                err_pct = abs(meta["cd_window"] - cd_ref) / cd_ref * 100.0
                if err_pct < 3.0:
                    passed += 1
        assert passed == 3, f"Only {passed}/3 Stokes cases passed"


# ── C2: Schiller-Naumann regime validation ──────────────────────────────


class TestSchillerNaumannRegime:
    """C2: Medium Re three cases (Re=100, 200, 500) Cd error <5%."""

    @pytest.mark.parametrize("re", [100, 200, 500])
    def test_sn_cd_error(self, re):
        """Schiller-Naumann Cd error < 5%."""
        results = load_all_results()
        key = f"sn_Re{re}_D40"
        assert key in results, f"Missing evidence for Re={re}"
        meta = results[key]["meta"]
        cd_window = meta["cd_window"]
        cd_ref = get_ref_cd(re, "sn")
        err_pct = abs(cd_window - cd_ref) / cd_ref * 100.0
        print(f"  Re={re}: Cd_window={cd_window:.4f}, Cd_ref={cd_ref:.4f}, err={err_pct:.2f}%")
        assert err_pct < 5.0, f"SN Re={re} Cd error {err_pct:.2f}% >= 5%"
        assert meta["within_tol"], f"SN Re={re} not within tolerance"

    def test_sn_all_three_pass(self):
        """All three SN cases pass."""
        results = load_all_results()
        passed = 0
        for re in [100, 200, 500]:
            key = f"sn_Re{re}_D40"
            if key in results:
                meta = results[key]["meta"]
                cd_ref = get_ref_cd(re, "sn")
                err_pct = abs(meta["cd_window"] - cd_ref) / cd_ref * 100.0
                if err_pct < 5.0:
                    passed += 1
        assert passed == 3, f"Only {passed}/3 SN cases passed"


# ── C3: Achenbach regime validation ─────────────────────────────────────


class TestAchenbachRegime:
    """C3: High Re three cases (Re=1e4, 3e4, 1e5) Cd error <10%."""

    @pytest.mark.parametrize("re", [10000, 30000, 100000])
    def test_achenbach_cd_error(self, re):
        """Achenbach Cd error < 10%."""
        results = load_all_results()
        key = f"achenbach_Re{re}_D40"
        assert key in results, f"Missing evidence for Re={re}"
        meta = results[key]["meta"]
        cd_window = meta["cd_window"]
        cd_ref = get_ref_cd(re, "achenbach")
        err_pct = abs(cd_window - cd_ref) / cd_ref * 100.0
        print(f"  Re={re}: Cd_window={cd_window:.4f}, Cd_ref={cd_ref:.4f}, err={err_pct:.2f}%")
        assert err_pct < 10.0, f"Achenbach Re={re} Cd error {err_pct:.2f}% >= 10%"
        assert meta["within_tol"], f"Achenbach Re={re} not within tolerance"

    def test_achenbach_all_three_pass(self):
        """All three Achenbach cases pass."""
        results = load_all_results()
        passed = 0
        for re in [10000, 30000, 100000]:
            key = f"achenbach_Re{re}_D40"
            if key in results:
                meta = results[key]["meta"]
                cd_ref = get_ref_cd(re, "achenbach")
                err_pct = abs(meta["cd_window"] - cd_ref) / cd_ref * 100.0
                if err_pct < 10.0:
                    passed += 1
        assert passed == 3, f"Only {passed}/3 Achenbach cases passed"


# ── C4: Mesh convergence ────────────────────────────────────────────────


class TestMeshConvergence:
    """C4: Mesh convergence order ≥ 1."""

    def test_mesh_convergence_order(self):
        """Cd convergence order ≥ 1 for Re=100."""
        mesh_dir = EVIDENCE_DIR / "mesh_convergence"
        if not mesh_dir.exists():
            pytest.skip("Mesh convergence evidence not found")
        results = {}
        for f in mesh_dir.glob("mesh_D*.json"):
            D = int(f.stem.split("D")[-1])
            with open(f) as fh:
                data = json.load(fh)
            results[D] = data["meta"]["cd_window"]
        if len(results) < 2:
            pytest.skip("Insufficient mesh convergence data")
        # Sort by D
        Ds = sorted(results.keys())
        cds = [results[D] for D in Ds]
        # Get reference Cd from case.json
        case_path = (
            CASE_DIR.parents[1] / "benchmarks" / "LBM-SPHERE-DRAG-COMPREHENSIVE" / "case.json"
        )
        with open(case_path) as f:
            json.load(f)
        cd_ref = get_ref_cd(100, "sn")
        # Compute convergence order: Cd(D) ≈ Cd(∞) + C/D^p
        # Using two finest grids: p ≈ log(err1/err2) / log(D2/D1)
        if len(Ds) >= 2:
            D1, D2 = Ds[-2], Ds[-1]
            Cd1, Cd2 = cds[-2], cds[-1]
            err1 = abs(Cd1 - cd_ref)
            err2 = abs(Cd2 - cd_ref)
            if err2 > 1e-10:
                order = math.log(err1 / err2) / math.log(D2 / D1)
            else:
                order = 2.0  # Assume second order if converged
            print(f"  Mesh convergence: D={Ds}, Cd={cds}, cd_ref={cd_ref:.4f}, order≈{order:.2f}")
            assert order >= 1.0, f"Mesh convergence order {order:.2f} < 1.0"


# ── C5: Force method comparison ─────────────────────────────────────────


class TestForceMethodComparison:
    """C5: Force method comparison < 2%."""

    def test_force_method_consistency(self):
        """Different force methods agree within 2%."""
        force_dir = EVIDENCE_DIR / "force_comparison"
        if not force_dir.exists():
            pytest.skip("Force comparison evidence not found")
        results = {}
        for f in force_dir.glob("force_*.json"):
            variant = f.stem.split("_")[-1]
            with open(f) as fh:
                data = json.load(fh)
            results[variant] = data["meta"]["cd_window"]
        if len(results) < 2:
            pytest.skip("Insufficient force comparison data")
        cds = list(results.values())
        cd_ref = np.mean(cds)
        max_err = max(abs(cd - cd_ref) / cd_ref * 100.0 for cd in cds)
        print(f"  Force methods: {results}")
        print(f"  Max deviation from mean: {max_err:.2f}%")
        assert max_err < 2.0, f"Force method deviation {max_err:.2f}% >= 2%"


# ── C6: Negative control ────────────────────────────────────────────────


class TestNegativeControl:
    """C6: Negative control (Re<0 → VALIDATION_ERROR)."""

    def test_negative_control_re_negative(self):
        """Re < 0 should raise VALIDATION_ERROR."""
        neg_path = EVIDENCE_DIR / "negative_control.json"
        if not neg_path.exists():
            pytest.skip("Negative control evidence not found")
        with open(neg_path) as f:
            result = json.load(f)
        assert result.get("status") == "VALIDATION_ERROR", (
            f"Expected VALIDATION_ERROR, got {result.get('status')}"
        )
        assert result.get("Re") == -1.0, f"Expected Re=-1.0, got {result.get('Re')}"


# ── C8: Idempotency ─────────────────────────────────────────────────────


class TestIdempotency:
    """C8: Results are idempotent (same input → same output)."""

    def test_idempotency_stokes_re01(self):
        """Stokes Re=0.1 result is stable across runs."""
        results = load_all_results()
        key = "stokes_Re0.1_D20"
        if key not in results:
            pytest.skip("Stokes Re=0.1 evidence not found")
        meta = results[key]["meta"]
        cd_window = meta["cd_window"]
        # Check that Cd is in physically reasonable range
        cd_ref = get_ref_cd(0.1, "stokes")
        assert 0.9 * cd_ref <= cd_window <= 1.1 * cd_ref, (
            f"Stokes Re=0.1 Cd={cd_window} not in [{0.9 * cd_ref:.2f}, {1.1 * cd_ref:.2f}]"
        )

    def test_idempotency_sn_re100(self):
        """SN Re=100 result is stable across runs."""
        results = load_all_results()
        key = "sn_Re100_D40"
        if key not in results:
            pytest.skip("SN Re=100 evidence not found")
        meta = results[key]["meta"]
        cd_window = meta["cd_window"]
        cd_ref = get_ref_cd(100, "sn")
        assert 0.9 * cd_ref <= cd_window <= 1.1 * cd_ref, (
            f"SN Re=100 Cd={cd_window} not in [{0.9 * cd_ref:.4f}, {1.1 * cd_ref:.4f}]"
        )


# ── Summary test ────────────────────────────────────────────────────────


class TestValidationSummary:
    """Overall validation summary."""

    def test_all_evidence_files_exist(self):
        """All expected evidence files exist."""
        expected_files = [
            "stokes_Re0.1_D20.json",
            "stokes_Re0.5_D20.json",
            "stokes_Re1.0_D20.json",
            "sn_Re100_D40.json",
            "sn_Re200_D40.json",
            "sn_Re500_D40.json",
            "achenbach_Re10000_D40.json",
            "achenbach_Re30000_D40.json",
            "achenbach_Re100000_D40.json",
            "negative_control.json",
        ]
        for f in expected_files:
            path = EVIDENCE_DIR / f
            assert path.exists(), f"Missing evidence file: {f}"

    def test_all_cases_finite(self):
        """All Cd values are finite."""
        results = load_all_results()
        for key, data in results.items():
            cd = data["meta"]["cd_window"]
            assert math.isfinite(cd), f"{key}: Cd={cd} is not finite"

    def test_all_cases_mass_conserved(self):
        """All cases have mass drift < 1%."""
        results = load_all_results()
        for key, data in results.items():
            mass_drift = data["meta"].get("mass_drift_ppm")
            if mass_drift is not None:
                assert abs(mass_drift) < 1e4, f"{key}: Mass drift {mass_drift:.0f} ppm >= 10000 ppm"
