"""SP1-D1b restart-equivalence regression tests.

Contract
--------
* A checkpoint written at step ``k`` and resumed in a *new process* reproduces
  the uninterrupted trajectory bit for bit from step ``k+1`` on (L=16, fp64,
  one thread).
* The same holds for a same-process resume from the same checkpoint.
* The per-step fingerprint, the scalar force channels and the field sup-norm
  relative difference all equal zero and the stitch-jump detector does not
  fire.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "suboff_accuracy"))
sys.path.insert(0, str(ROOT / "src"))

import sp1_d1b_restart as restart  # noqa: E402


def test_sp1_d1b_restart_equivalence_one_step_l16(tmp_path) -> None:
    """Save at step 1, resume one step in a new process, compare to continuous."""
    out = tmp_path / "inseat.json"
    payload = restart.run_inseat(
        arms=("F",),
        L=16.0,
        pre_steps=1,
        post_steps=1,
        threads=1,
        out=out,
    )
    arm = payload["arms"]["F"]
    assert arm.get("completed", True) is not False
    new_cmp = arm["continuous_vs_new_process"]
    same_cmp = arm["continuous_vs_same_process"]
    assert new_cmp["matched_steps"] == 1
    assert new_cmp["bitwise_identical_steps"] == 1
    assert new_cmp["first_divergence_step"] is None
    assert all(v == 0.0 for v in new_cmp["max_rel_diff"].values())
    assert arm["continuous_field_vs_new_process"]["max_rel_field_diff"] == 0.0
    assert same_cmp["first_divergence_step"] is None
    assert arm["continuous_field_vs_same_process"]["max_rel_field_diff"] == 0.0
    assert arm["stitch_jump_same_process"]["jump_detected"] is False
    # the checkpoint at step 1 is honoured: the resumed segment starts at step 2
    assert arm["records"]["new_process_window"][0]["step"] == 2


def test_sp1_d1b_resume_rejects_step_past_target(tmp_path) -> None:
    """A checkpoint already at the requested step must be rejected, not silently run."""
    ckpt = tmp_path / "ckpt.pt"
    seg = restart.run_segment(
        "B",
        L=16.0,
        steps=1,
        checkpoint_path=ckpt,
        checkpoint_interval=1,
        threads=1,
    )
    assert seg["rc"] == 0
    assert seg["steps_recorded"] == 1
    bad = restart.run_segment(
        "B",
        L=16.0,
        steps=1,
        checkpoint_path=ckpt,
        resume=True,
        threads=1,
    )
    assert bad["rc"] != 0
    assert bad["error_type"] == "ValueError"
