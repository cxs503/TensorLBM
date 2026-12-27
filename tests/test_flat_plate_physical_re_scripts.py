from __future__ import annotations

import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).parents[1]
LAUNCHERS = ROOT / "benchmarks" / "flat_plate_wall_model_history" / "tools"


def test_physical_re_flat_plate_scripts_are_valid_shell() -> None:
    for name in (
        "run_flat_plate_physical_re_level.sh",
        "run_flat_plate_physical_re_chain.sh",
        "assess_flat_plate_physical_re_when_ready.sh",
        "run_flat_plate_physical_re_after_pid.sh",
    ):
        subprocess.run(
            ["bash", "-n", str(LAUNCHERS / name)],
            check=True,
        )

    chain = (LAUNCHERS / "run_flat_plate_physical_re_chain.sh").read_text(encoding="utf-8")
    assert "flat_plate_convergence_assess.py" in chain
    assert "flat-plate-v6-physical-re13p213m-convergence.json" in chain


def test_physical_re_level_preflight_uses_project_source(tmp_path: Path) -> None:
    environment = os.environ | {
        "TENSORLBM_PREFLIGHT_ONLY": "1",
        "TENSORLBM_PYTHON": os.sys.executable,
    }
    completed = subprocess.run(
        [
            str(LAUNCHERS / "run_flat_plate_physical_re_level.sh"),
            "L256",
            "GPU-test-uuid",
            str(tmp_path),
        ],
        check=True,
        text=True,
        capture_output=True,
        env=environment,
    )
    assert str(ROOT / "src" / "tensorlbm") in completed.stdout


def test_physical_re_level_only_reuses_validated_complete_result() -> None:
    source = (LAUNCHERS / "run_flat_plate_physical_re_level.sh").read_text(encoding="utf-8")
    assert 'result.get("schema") == "tensorlbm-flat-plate-wall-model-v4"' in source
    assert 'configuration.get("plate_length"' in source
    assert 'configuration.get("reynolds"' in source
    assert 'observations.get("finite") is True' in source
    assert 'exec 9>"$stem.lock"' in source
    assert "flock 9" in source
    assert source.index("flock 9") < source.index('if [[ -f "$stem.json" ]]')


def test_physical_re_chain_reaches_assessor_outside_checkout(tmp_path: Path) -> None:
    environment = os.environ | {
        "TENSORLBM_PREFLIGHT_ONLY": "1",
        "TENSORLBM_PYTHON": os.sys.executable,
    }
    completed = subprocess.run(
        [
            str(LAUNCHERS / "run_flat_plate_physical_re_chain.sh"),
            "GPU-test-uuid",
            "",
            str(tmp_path),
        ],
        cwd=tmp_path,
        env=environment,
        capture_output=True,
        text=True,
        timeout=30,
    )
    expected = str(ROOT / "src" / "tensorlbm" / "__init__.py")
    assert completed.stdout.splitlines() == [expected] * 3
    assert completed.returncode == 1
    assert "FileNotFoundError" in completed.stderr
    assert "flat-plate-v6-physical-re13p213m-l256-32000.json" in completed.stderr
    assert not list(tmp_path.iterdir())
