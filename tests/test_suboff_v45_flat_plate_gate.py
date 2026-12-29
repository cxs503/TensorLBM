from __future__ import annotations

import subprocess
from pathlib import Path

ROOT = Path(__file__).parents[1]
V45 = (
    ROOT
    / "benchmarks"
    / "suboff_highre_precision_history"
    / "tools"
    / "run_suboff_v45_after_physical_re_flat_plate.sh"
)


def test_v45_queue_and_parameterised_suboff_runner_are_valid_shell() -> None:
    launchers = sorted(V45.parent.glob("run_suboff_mixed_precision_*long.sh"))
    assert len(launchers) == 6
    queued = (
        "run_suboff_mixed_precision_re1m_pilot.sh",
        "run_suboff_v37_and_mixed_pilot_then_v40.sh",
        "run_suboff_v40_then_v41_re2m.sh",
        "run_suboff_v41_then_v42_re4m.sh",
        "run_suboff_v42_then_v43_re8m.sh",
        "run_suboff_v43_then_v44_physical_re.sh",
    )
    launchers.extend(V45.with_name(name) for name in queued)
    for launcher in (*launchers, V45):
        subprocess.run(
            ["bash", "-n", str(launcher)],
            check=True,
        )


def test_v45_is_gated_by_canonical_flat_plate_and_viscosity() -> None:
    queue = V45.read_text(encoding="utf-8")
    assert 'assessment.get("admitted") is not True' in queue
    assert "all_levels_recover_configured_viscosity" in queue
    assert "configured_reynolds_sequence_admitted" in queue
    assert "rational_binary64_cast_to_runtime_dtype_v1" in queue
    assert "TENSORLBM_STRESS_EXCHANGE_DISTANCE=8.4375" in queue
    assert "TENSORLBM_WALL_EXCHANGE_RATIO_TARGET=0.01171875" in queue
    assert "TENSORLBM_WALL_Y_PLUS_UPPER_BOUND=10000" in queue
    assert "87.4" not in queue
