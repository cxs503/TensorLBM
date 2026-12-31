"""Exercise the archive audit with the tracked stationarity inputs."""

import shutil
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
AUDIT = Path("tools/suboff_accuracy/x59_archive_audit.py")
INPUTS = (
    Path("benchmarks/LBM-SUBOFF-BENCH/results.json"),
    Path("docs/suboff_accuracy/X48_fast_force_ct.json"),
    Path("docs/suboff_accuracy/X49_stationarity_aware_results.json"),
)


def test_archive_check_rejects_incomplete_checkout(tmp_path):
    target = tmp_path / AUDIT
    target.parent.mkdir(parents=True)
    shutil.copyfile(ROOT / AUDIT, target)
    command = [sys.executable, str(target), "--check"]

    empty = subprocess.run(command, capture_output=True, text=True, check=False)
    assert empty.returncode == 1
    for path in INPUTS:
        assert path.as_posix() in empty.stderr

    for path in INPUTS[:-1]:
        target_input = tmp_path / path
        target_input.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / path, target_input)

    partial = subprocess.run(command, capture_output=True, text=True, check=False)
    assert partial.returncode == 1
    assert partial.stderr.strip().endswith(INPUTS[-1].as_posix())
    assert not partial.stdout.strip()
