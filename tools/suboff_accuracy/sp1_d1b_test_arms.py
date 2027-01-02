"""SP1-D1b arm-definition consistency tests.

Pins the R-term contract:

* ``B`` and ``F`` differ only in the two boundary switches;
* everything else (grid, Re, resolved Re, lattice speed, kernel, ramp, fp64
  dtype) is shared, so a difference between the arms cannot be attributed to a
  stray parameter;
* the duplicate arm tables in the restart checker and the run driver agree;
* the R-term job plan covers exactly the two R arms and the deferred
  attribution arms are never emitted.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "suboff_accuracy"))
sys.path.insert(0, str(ROOT / "src"))

import sp1_d1b_restart as restart  # noqa: E402
import sp1_d1b_run as run  # noqa: E402


def test_sp1_d1b_arm_tables_agree() -> None:
    """restart.ARM_FLAGS and run.ARM_CONFIGS describe the same switches."""
    for arm, flags in restart.ARM_FLAGS.items():
        assert run.arm_flags(arm) == flags, arm
    assert set(restart.ARM_FLAGS) == {"B", "F"}
    assert set(run.ARM_CONFIGS) >= {"B", "F"}


def test_sp1_d1b_arm_definitions_declared() -> None:
    """B is base, F is both switches, and both are fp64."""
    assert run.arm_flags("B") == {"far_field_once": False, "inlet_sponge": False}
    assert run.arm_flags("F") == {"far_field_once": True, "inlet_sponge": True}
    assert run.ARM_CONFIGS["B"]["dtype"] == "fp64"
    assert run.ARM_CONFIGS["F"]["dtype"] == "fp64"
    assert run.R_ARMS == ("F", "B")


def test_sp1_d1b_arm_kwargs_differ_only_in_switches() -> None:
    """build_kwargs for B and F differ only in the boundary switches."""
    kw_b = restart.build_kwargs("B", L=30.0, steps=700, checkpoint_path="ck.pt")
    kw_f = restart.build_kwargs("F", L=30.0, steps=700, checkpoint_path="ck.pt")
    diff = {k for k in kw_b if kw_b[k] != kw_f[k]}
    assert diff == {"inlet_sponge", "far_field_once"}
    assert kw_b["inlet_sponge"] is False
    assert kw_f["inlet_sponge"] is True
    assert kw_b["far_field_once"] is False
    assert kw_f["far_field_once"] is True


def test_sp1_d1b_shared_grid_and_constants() -> None:
    """Grid (2L, L, L) and the physical anchors match the SP1-D1 lane."""
    assert restart.grid_for(16.0) == (32, 16, 16)
    assert restart.grid_for(30.0) == (60, 30, 30)
    assert restart.ANCHOR_RE == 1.1647e7
    assert restart.RESOLVED_RE == 1.0e5
    assert restart.LATTICE_SPEED == 0.06
    cfg = restart.build_config("F", L=30.0, steps=700, checkpoint_path="ck.pt")
    assert cfg.resolved_reynolds == 1.0e5
    assert cfg.lattice_speed == 0.06
    assert cfg.collision_kernel == "bgk_smag"
    assert cfg.wall_mode == "wall_model_slip"
    assert cfg.solid_handling == "marine_bounce"


def test_sp1_d1b_job_plan_covers_only_r_arms() -> None:
    """Only the two R arms produce jobs; deferred arms stay declared-but-idle."""
    plan = {arm: run.job_plan(arm) for arm in run.R_ARMS}
    assert set(plan) == {"F", "B"}
    for arm in run.R_ARMS:
        parts = [j["part"] for j in plan[arm]]
        assert parts == ["main", "resume"]
        assert all(f"--arm {arm} " in j["command"] for j in plan[arm])
    for arm in run.ATTRIBUTION_ARMS:
        assert arm in run.ARM_CONFIGS
        assert arm not in run.R_ARMS
    probe_cmd = run.probe_command()
    assert "--phase probe" in probe_cmd
