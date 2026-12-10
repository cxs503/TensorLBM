"""Regression test for LBM-IB3D-MDF-SPH-RE100 benchmark.

Verifies that the MDF solver at Re=100 on the spec grid (24,28,32) produces
a drag coefficient within 8% of the Schiller-Naumann correlation.
"""

import json
import subprocess
import sys
from pathlib import Path

import pytest

# Ensure src is on path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


@pytest.mark.slow
def test_ib3d_mdf_re100_cd_tolerance(tmp_path):
    """Run the physics stage and assert Cd_drive error < 8%."""
    # Run the benchmark script
    script = (
        Path(__file__).resolve().parents[1]
        / "benchmarks"
        / "xval_ib3d_diffuse_interface_mdf"
        / "run_xval.py"
    )
    artifact_path = tmp_path / "physics_regression.json"
    result = subprocess.run(
        [
            sys.executable,
            str(script),
            "--stage",
            "physics",
            "--impl",
            "mdf",
            "--kernel",
            "peskin4pt",
            "--n-iter",
            "1",
            "--accumulate",
            "--tag",
            "regression",
            "--output",
            str(artifact_path),
            "--max-steps",
            "4000",
            "--report-interval",
            "100",
            "--gain",
            "0.1",
        ],
        capture_output=True,
        text=True,
        cwd=str(script.parent),
    )
    assert result.returncode == 0, f"run_xval.py failed: {result.stderr}"

    # Load artifact
    assert artifact_path.exists(), "Artifact not generated"
    with open(artifact_path) as f:
        data = json.load(f)

    cd_drive = data["results"]["cd_drive_mean"]
    re_measured = data["results"]["re_measured"]
    ref_cd = 24.0 / re_measured * (1.0 + 0.15 * re_measured**0.687)
    error = abs(cd_drive - ref_cd) / ref_cd

    # Tolerance: 8%
    assert error < 0.08, (
        f"Cd_drive={cd_drive:.4f}, ref={ref_cd:.4f}, error={error * 100:.2f}% exceeds 8% tolerance"
    )
    print(f"PASS: Cd_drive={cd_drive:.4f}, ref={ref_cd:.4f}, error={error * 100:.2f}%")


@pytest.mark.parametrize(
    "published_dir",
    [
        "benchmarks/xval_ib3d_diffuse_interface_mdf/artifacts",
        "benchmarks/LBM-IB3D-MDF-SPH-RE100/evidence/m31214",
    ],
)
def test_case_runner_rejects_published_output(published_dir):
    root = Path(__file__).resolve().parents[1]
    runner = root / "benchmarks/LBM-IB3D-MDF-SPH-RE100/run.py"
    evidence_dir = root / published_dir
    receipt = evidence_dir / "physics_LBM-IB3D-MDF-SPH-RE100.json"
    original = receipt.read_bytes()
    result = subprocess.run(
        [sys.executable, str(runner), "--out-dir", str(evidence_dir)],
        capture_output=True,
        text=True,
        timeout=5,
    )
    assert result.returncode == 2
    assert "would overwrite the published physics result" in result.stderr
    assert receipt.read_bytes() == original
