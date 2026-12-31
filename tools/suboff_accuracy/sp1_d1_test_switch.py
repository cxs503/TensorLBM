"""SP1-D1: regression tests of the opt-in boundary switch in the SUBOFF runner.

Covered contracts
-----------------
* switch off  -> bit-identical to the pre-change code (legacy twin loaded from
  the base commit, plus a golden checksum of this environment);
* switch on   -> sponge covers ``x-`` and the far-field BC is applied once per
  step, before the sponge (call sequence), and the result differs from as-is;
* checkpoint round trip -> resume is bit-identical to the uninterrupted run,
  and a resume with a different switch is rejected;
* D1 / D2 configuration generation and the checkpoint split plan.
"""

from __future__ import annotations

import hashlib
import json
import math
import platform
import subprocess
import time
import sys
import types
from pathlib import Path
from typing import Any

import pytest
import torch

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
for _p in (str(HERE), str(REPO_ROOT / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import sp1_d1_run as D  # noqa: E402
from tensorlbm import suboff_wallmodel_les_runner as R  # noqa: E402

#: commit the switch was written against (runner source before the change)
BASE_SHA = "2f7a0fa40034c4c144a17c85828f5a077bf003ea"
#: environment the golden checksum was taken in
GOLDEN_ENV = {"torch": torch.__version__, "machine": platform.machine()}
#: sha256 of the populations entering the control-volume observer after one
#: step of the L=16 smoke case (fp32, 1 thread, CPU, switch off), taken on
#: the base-commit code.
GOLDEN_STATE_SHA256 = "760e4b92e68dac0a3b5b483724603fb66d91be1e9a8dc458266dfe4a7c16c564"
#: sha256 of the numeric artifact (result + C_T series) of the same run.
GOLDEN_ARTIFACT_SHA256 = "fca20be91fa59edd2e07574c83a5464124655b2ac901c4e60c926d1372fae1e3"

SMOKE: dict[str, Any] = {
    "nx": 32,
    "ny": 16,
    "nz": 16,
    "hull_length": 16.0,
    "hull_type": "BARE_HULL",
    "mesh_source": "suboff",
    "reynolds": 5.0e5,
    "resolved_reynolds": 5.0e5,
    "lattice_speed": 0.06,
    "wall_law": "reichardt",
    "wall_mode": "wall_model_slip",
    "ramp_steps": 300,
    "smagorinsky_cs": 0.05,
    "positivity_limiter": True,
    "solid_handling": "marine_bounce",
    "collision_kernel": "bgk_smag",
    "sponge_width": 8,
    "sponge_strength": 0.2,
    "cv_margin": 8,
    "warmup_steps": 0,
    "report_interval": 0,
    "wall_diagnostic_interval": 10**9,
    "device": "cpu",
    "ct_reference": 0.0,
    "reference_source": "none (SP1-D1 regression smoke)",
}


def _digest(tensor: torch.Tensor) -> str:
    return hashlib.sha256(tensor.detach().cpu().numpy().tobytes()).hexdigest()


def _default(obj: Any) -> Any:
    if hasattr(obj, "tolist"):
        return obj.tolist()
    return str(obj)


def _artifact_digest(artifact: dict[str, Any]) -> str:
    payload = {"result": artifact.get("result"), "ct_time_series": artifact.get("ct_time_series")}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, default=_default).encode()).hexdigest()


def run_state(module: Any, steps: int, **over: Any) -> tuple[list[str], str, dict[str, Any]]:
    """Run ``steps`` steps and return (per-step state hashes, artifact hash, artifact)."""
    kwargs = dict(SMOKE)
    kwargs.update(over)
    kwargs["steps"] = int(steps)
    cfg = module.SuboffWallModelLesConfig(**kwargs)
    cfg.validate()
    hashes: list[str] = []
    orig = module.observe_control_volume_force

    def hook(old: Any, f: Any, post: Any, *args: Any, **kw: Any) -> Any:
        hashes.append(_digest(f))
        return orig(old, f, post, *args, **kw)

    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    module.observe_control_volume_force = hook
    try:
        artifact = module.run_suboff_wallmodel_les(cfg)
    finally:
        module.observe_control_volume_force = orig
        torch.set_num_threads(threads)
    return hashes, _artifact_digest(artifact), artifact


def _legacy_module() -> Any:
    """The runner source of the base commit, executed as a sibling module."""
    path = "src/tensorlbm/suboff_wallmodel_les_runner.py"
    try:
        src = subprocess.run(
            ["git", "-C", str(REPO_ROOT), "show", f"{BASE_SHA}:{path}"],
            capture_output=True,
            text=True,
            check=True,
            timeout=30,
        ).stdout
    except Exception as exc:  # noqa: BLE001 - report the type only
        pytest.skip(f"base-commit source unavailable: {exc.__class__.__name__}")
    mod = types.ModuleType("tensorlbm._sp1_d1_legacy_runner")
    mod.__package__ = "tensorlbm"
    mod.__file__ = str(REPO_ROOT / "src" / "tensorlbm" / "_sp1_d1_legacy_runner.py")
    # the dataclass machinery resolves annotations through sys.modules
    sys.modules[mod.__name__] = mod
    exec(compile(src, mod.__file__, "exec"), mod.__dict__)
    return mod


def test_sp1_d1_switch_off_is_bit_identical_to_legacy_twin() -> None:
    legacy = _legacy_module()
    assert not hasattr(legacy.SuboffWallModelLesConfig(), "inlet_sponge")
    old_hashes, old_artifact, _ = run_state(legacy, 2)
    new_hashes, new_artifact, _ = run_state(R, 2)
    assert new_hashes == old_hashes
    assert new_artifact == old_artifact
    assert len(new_hashes) == 2


def test_sp1_d1_switch_off_matches_golden_checksum() -> None:
    if GOLDEN_ENV != {"torch": torch.__version__, "machine": platform.machine()}:
        pytest.skip("environment differs from the one the golden was taken in")
    hashes, artifact_digest, _ = run_state(R, 1)
    assert hashes[-1] == GOLDEN_STATE_SHA256
    assert artifact_digest == GOLDEN_ARTIFACT_SHA256


def test_sp1_d1_switch_on_call_sequence() -> None:
    calls: dict[str, list[Any]] = {"faces": [], "outer": 0, "sponge": 0}
    orig_build = R.build_sponge_sigma_3d
    orig_outer = R.non_equilibrium_far_field_bc_3d
    orig_sponge = R.apply_equilibrium_difference_sponge

    def build(*args: Any, **kw: Any) -> Any:
        calls["faces"].append(tuple(kw["faces"]))
        return orig_build(*args, **kw)

    def outer(*args: Any, **kw: Any) -> Any:
        calls["outer"] += 1
        return orig_outer(*args, **kw)

    def sponge(*args: Any, **kw: Any) -> Any:
        calls["sponge"] += 1
        return orig_sponge(*args, **kw)

    R.build_sponge_sigma_3d = build
    R.non_equilibrium_far_field_bc_3d = outer
    R.apply_equilibrium_difference_sponge = sponge
    try:
        off_hashes, _, _ = run_state(R, 2)
        assert calls["faces"] == [("x+", "y-", "y+", "z-", "z+")]
        assert calls["outer"] == 4 and calls["sponge"] == 2
        calls.update({"faces": [], "outer": 0, "sponge": 0})
        on_hashes, _, _ = run_state(R, 2, inlet_sponge=True, far_field_once=True)
        assert calls["faces"] == [("x-", "x+", "y-", "y+", "z-", "z+")]
        assert calls["outer"] == 2 and calls["sponge"] == 2
        calls.update({"faces": [], "outer": 0, "sponge": 0})
        once_hashes, _, _ = run_state(R, 2, far_field_once=True)
        assert calls["faces"] == [("x+", "y-", "y+", "z-", "z+")]
        assert calls["outer"] == 2 and calls["sponge"] == 2
    finally:
        R.build_sponge_sigma_3d = orig_build
        R.non_equilibrium_far_field_bc_3d = orig_outer
        R.apply_equilibrium_difference_sponge = orig_sponge
    assert on_hashes != off_hashes
    assert once_hashes != off_hashes


def test_sp1_d1_checkpoint_round_trip(tmp_path: Path) -> None:
    ckpt = str(tmp_path / "ckpt.pt")
    first, _, _ = run_state(R, 2, checkpoint_path=ckpt, checkpoint_interval=2)
    assert len(first) == 2
    resumed, resumed_artifact, artifact = run_state(
        R, 4, checkpoint_path=ckpt, checkpoint_interval=2, resume=True
    )
    straight, _, straight_artifact = run_state(R, 4)
    # the resumed job runs steps 3 and 4 only; the checkpoint does not carry
    # the per-step C_T dictionary list, so the artifact holds the two new
    # entries and the result block is job-local (state is what must match)
    assert len(resumed) == 2
    assert resumed == straight[2:]
    assert artifact["ct_time_series"] == straight_artifact["ct_time_series"][2:]
    assert artifact["configuration"]["resumed_from_step"] == 2
    assert artifact["result"]["finite"] is True
    assert len(resumed_artifact) == 64
    with pytest.raises(ValueError):
        run_state(R, 4, checkpoint_path=ckpt, checkpoint_interval=2, resume=True, inlet_sponge=True)


def test_sp1_d1_arm_and_d2_configuration() -> None:
    assert D.ARMS["B0"]["dtype"] == "torch.float64" and not D.ARMS["B0"]["inlet_sponge"]
    assert D.ARMS["B2"]["dtype"] == "torch.float32" and not D.ARMS["B2"]["far_field_once"]
    assert D.ARMS["A1"]["dtype"] == "torch.float64"
    assert D.ARMS["A1"]["inlet_sponge"] and D.ARMS["A1"]["far_field_once"]
    kw = D.d1_micro_kwargs(
        "A1", steps=4000, threads=16, budget_s=780.0, out="x.json", name="n", purpose="p"
    )
    assert kw["L"] == 60.0 and kw["steps"] == 4000 and kw["threads"] == 16
    assert kw["inlet_sponge"] is False  # the runner flag is used, not the micro hook
    assert abs(kw["ma"] / math.sqrt(3.0) - 0.06) < 1e-15
    assert abs(kw["re"] / kw["nu_scale"] - 1.0e5) < 1e-6
    assert abs(2 * 60.0 / 0.06 - 2000.0) < 1e-9  # 4000 steps = 2 flow-throughs
    assert set(D.D2_CASES) == {"channel", "nu10", "ramp0", "solid_flatplate", "farfield_once"}
    base = D.d2_micro_kwargs("channel", budget_s=780.0, out="x.json", name="n", purpose="p")
    assert base["L"] == 30.0 and base["steps"] == 1000 and base["threads"] == 8
    assert base["geometry"] == "channel" and base["re"] == 5.0e5 and base["nu_scale"] == 1.0
    assert D.d2_micro_kwargs("nu10", budget_s=780.0, out="x.json", name="n", purpose="p")["nu_scale"] == 0.1
    assert D.d2_micro_kwargs("ramp0", budget_s=780.0, out="x.json", name="n", purpose="p")["ramp_steps"] == 0
    assert (
        D.d2_micro_kwargs("solid_flatplate", budget_s=780.0, out="x.json", name="n", purpose="p")[
            "solid_handling"
        ]
        == "flatplate_where"
    )
    assert D.D2_CASES["farfield_once"] == {"far_field_once": True}
    assert D.D2_BASE["dtype"] == "torch.float64"
    with pytest.raises(ValueError):
        D.d2_micro_kwargs("nope", budget_s=780.0, out="x.json", name="n", purpose="p")


def test_sp1_d1_split_plan() -> None:
    plan = D.split_plan(1.1)
    assert plan["chunk"] % 2 == 0
    assert plan["chunk"] * 1.1 <= 0.9 * D.JOB_BUDGET_S + 1e-9
    assert plan["segments"][0]["start"] == 0
    assert plan["segments"][-1]["target"] == D.D1_STEPS
    for a, b in zip(plan["segments"], plan["segments"][1:]):
        assert a["target"] == b["start"]
    assert sum(s["steps"] for s in plan["segments"]) == D.D1_STEPS
    assert D.chunk_size(0.01) * 0.01 <= 0.9 * D.JOB_BUDGET_S
    assert D.chunk_size(100.0) == 6 and D.chunk_size(1000.0) == 2
    with pytest.raises(ValueError):
        D.chunk_size(0.0)


def test_sp1_d1_run_job_end_to_end(tmp_path: Path) -> None:
    """The node-side job path (frozen config, dtype switch, checkpoint, resume)."""
    small = {"L": 16.0, "ramp_steps": 2}
    ckpt = str(tmp_path / "B0.pt")
    out = str(tmp_path / "job.json")
    res = D.run_job(
        arm="B0",
        case=None,
        job_index=1,
        start=0,
        target=4,
        chunk=2,
        threads=1,
        budget_s=120.0,
        out=out,
        ckpt=ckpt,
        probe=False,
        overrides=dict(small),
    )
    drv = res["driver"]
    assert res["run"]["rc"] == 0 and res["run"]["steps_completed"] == 4
    assert drv["dtype_observed"] == "torch.float64" and drv["checkpoint_step"] == 4
    assert drv["inlet_sponge"] is False and drv["far_field_once"] is False
    assert len(res["series"]["ke_roi"]) == 4
    saved = json.loads(Path(out).read_text(encoding="utf-8"))
    assert saved["driver"]["schema"] == "suboff-accuracy/sp1-d1-driver/v1"
    # sp1_micro.py writes this constant; the driver block carries the truth
    assert saved["configuration"]["precision"] == "fp32"
    res2 = D.run_job(
        arm="B0",
        case=None,
        job_index=2,
        start=4,
        target=6,
        chunk=2,
        threads=1,
        budget_s=120.0,
        out=str(tmp_path / "job2.json"),
        ckpt=ckpt,
        probe=False,
        overrides=dict(small),
    )
    assert res2["driver"]["start_step"] == 4 and res2["run"]["steps_completed"] == 2
    assert res2["driver"]["dtype_observed"] == "torch.float64"
    res3 = D.run_job(
        arm="A1",
        case=None,
        job_index=1,
        start=0,
        target=2,
        chunk=None,
        threads=1,
        budget_s=120.0,
        out=str(tmp_path / "job3.json"),
        ckpt=None,
        probe=False,
        overrides=dict(small),
    )
    assert res3["driver"]["dtype_observed"] == "torch.float64"
    assert res3["driver"]["inlet_sponge"] and res3["driver"]["far_field_once"]
    res4 = D.run_job(
        arm="B2",
        case=None,
        job_index=1,
        start=0,
        target=2,
        chunk=None,
        threads=1,
        budget_s=120.0,
        out=str(tmp_path / "job4.json"),
        ckpt=None,
        probe=True,
        overrides=dict(small),
    )
    assert res4["driver"]["dtype_observed"] == "torch.float32"
    assert res4["driver"]["probe"] is True and res4["driver"]["checkpoint_step"] is None
    res5 = D.run_job(
        arm=None,
        case="farfield_once",
        job_index=1,
        start=0,
        target=None,
        chunk=None,
        threads=1,
        budget_s=120.0,
        out=str(tmp_path / "job5.json"),
        ckpt=None,
        probe=False,
        overrides={"L": 16.0, "steps": 2, "ramp_steps": 2},
    )
    assert res5["driver"]["dtype_observed"] == "torch.float64"
    assert res5["driver"]["far_field_once"] and not res5["driver"]["inlet_sponge"]
    assert res5["run"]["steps_completed"] == 2


def _fake_job(path: Path, start: int, done: int, rc: int, ckpt: int | None, s_per_step: float) -> None:
    path.write_text(
        json.dumps(
            {
                "run": {"steps_completed": done, "rc": rc, "s_per_step": s_per_step, "wall_s": done * s_per_step},
                "driver": {"start_step": start, "checkpoint_step": ckpt, "job_index": int(path.stem[-2:])},
                "series": {},
            }
        ),
        encoding="utf-8",
    )


def test_sp1_d1_next_segment(tmp_path: Path) -> None:
    seg = D.next_segment("B0", str(tmp_path), first_s_per_step=2.0)
    assert seg["job_index"] == 1 and seg["start"] == 0
    assert seg["chunk"] == D.chunk_size(2.0) and seg["target"] == seg["chunk"]
    assert seg["out"].endswith("D1_B0_j01.json") and seg["ckpt"] == "ckpt/B0.pt"
    assert f"--start 0 --target {seg['target']}" in seg["command"]
    # completed job: resume at its end, chunk from the measured s/step
    _fake_job(tmp_path / "D1_B0_j01.json", 0, 366, 0, 366, 1.8)
    seg = D.next_segment("B0", str(tmp_path))
    assert seg["job_index"] == 2 and seg["start"] == 366
    assert seg["chunk"] == D.chunk_size(1.8)
    # budget-stopped job with a checkpoint: resume at the checkpoint
    _fake_job(tmp_path / "D1_B0_j02.json", 366, 500, 3, 700, 1.8)
    seg = D.next_segment("B0", str(tmp_path))
    assert seg["job_index"] == 3 and seg["start"] == 700
    # job that left no checkpoint: redo the segment
    _fake_job(tmp_path / "D1_B0_j03.json", 700, 40, 4, None, 1.8)
    seg = D.next_segment("B0", str(tmp_path))
    assert seg["job_index"] == 4 and seg["start"] == 700
    # last segment is clipped to the total
    _fake_job(tmp_path / "D1_B0_j04.json", 700, 3200, 0, 3900, 1.8)
    seg = D.next_segment("B0", str(tmp_path))
    assert seg["start"] == 3900 and seg["target"] == D.D1_STEPS
    _fake_job(tmp_path / "D1_B0_j05.json", 3900, 100, 0, 4000, 1.8)
    assert D.next_segment("B0", str(tmp_path))["done"] is True


def test_sp1_d1_numpy_checkpoint_io(tmp_path: Path) -> None:
    """Checkpoint I/O that bypasses torch.save (node workaround), bit-exact."""
    import numpy as np

    payload = {
        "schema": "tensorlbm-suboff-wallmodel-checkpoint-v1",
        "configuration": {"shape_zyx": [4, 4, 4], "y_plus_bounds": [0.5, 11.0]},
        "step": 7,
        "populations": torch.arange(2 * 3 * 4, dtype=torch.float64).reshape(2, 3, 4),
        "friction_history": torch.tensor([1.0, 2.0], dtype=torch.float64),
        "wall_y_plus_min_history": torch.tensor([], dtype=torch.float64),
        "maximum_limited_fraction": 0.25,
    }
    path = tmp_path / "ck.pt"
    D._numpy_saver(payload, path)
    with np.load(path, allow_pickle=False) as data:
        assert data["populations"].dtype == np.float64
    back = D._numpy_loader(path, map_location="cpu", weights_only=True)
    assert back["schema"] == payload["schema"] and back["step"] == 7
    assert back["configuration"] == payload["configuration"]
    assert back["maximum_limited_fraction"] == 0.25
    assert torch.equal(back["populations"], payload["populations"])
    assert back["friction_history"].tolist() == [1.0, 2.0]
    assert back["wall_y_plus_min_history"].tolist() == []

    small = {"L": 16.0, "ramp_steps": 2}
    ckpt = str(tmp_path / "B0.npz")
    kw = dict(arm="B0", case=None, threads=1, budget_s=120.0, probe=False, overrides=dict(small), checkpoint_io="numpy", checkpoint_interval=2)
    res = D.run_job(job_index=1, start=0, target=4, chunk=2, out=str(tmp_path / "j1.json"), ckpt=ckpt, **kw)
    assert res["run"]["rc"] == 0 and res["driver"]["checkpoint_step"] == 4
    assert res["driver"]["checkpoint_io"] == "numpy" and res["driver"]["checkpoint_interval"] == 2
    res2 = D.run_job(job_index=2, start=4, target=6, chunk=2, out=str(tmp_path / "j2.json"), ckpt=ckpt, **kw)
    assert res2["driver"]["start_step"] == 4 and res2["run"]["steps_completed"] == 2
    res3 = D.run_job(job_index=1, start=0, target=6, chunk=6, out=str(tmp_path / "j3.json"), ckpt=None, **kw)
    assert res2["series"]["ke_roi"] == res3["series"]["ke_roi"][4:]
    assert res2["series"]["ct_cv"] == res3["series"]["ct_cv"][4:]
    seg = D.next_segment("B0", str(tmp_path), resume_from=200, job_index=5, checkpoint_io="numpy", checkpoint_interval=50)
    assert seg["start"] == 200 and seg["job_index"] == 5
    assert "--checkpoint-io numpy" in seg["command"] and "--checkpoint-interval 50" in seg["command"]


class _StubRecorder:
    def __init__(self) -> None:
        self.steps = 4
        self.t0 = time.time() - 12.0
        self.ke_roi = [1.0, 1.1, 1.2, 1.3]
        self.ct_cv = [0.1, 0.2, 0.3, 0.4]
        self.ct_me = [0.5, 0.6, 0.7, 0.8]
        self.ct_fric = [0.01] * 4
        self.ct_bfl = [0.02] * 4
        self.rho_roi_mean = [1.0] * 4


def test_sp1_d1_partial_document_and_configuration_block() -> None:
    kw = D.d1_micro_kwargs("B0", steps=4000, threads=16, budget_s=780.0, out="x.json", name="n", purpose="p")
    cfg = D._configuration_block(kw)
    assert cfg["grid"] == [120, 60, 60] and cfg["cells_total"] == 432000
    assert cfg["flow_through_steps"] == pytest.approx(2000.0)
    assert cfg["collision_nu"] == pytest.approx(0.06 * 60.0 / 1.0e5)
    assert cfg["wall_nu"] == pytest.approx(0.06 * 60.0 / 1.1647e7)
    assert cfg["tau_minus_half"] == pytest.approx(1.08e-4)
    assert D._configuration_block(D.d2_micro_kwargs("channel", budget_s=780.0, out="x.json", name="n", purpose="p"))["flow_through_steps"] == pytest.approx(60.0 / (0.1 / math.sqrt(3.0)))
    state = {
        "recorder": _StubRecorder(),
        "name": "n",
        "purpose": "p",
        "kwargs": kw,
        "arm": "B0",
        "case": None,
        "job_index": 3,
        "dtype_name": "torch.float64",
        "dtype_seen": "torch.float64",
        "inlet_sponge": False,
        "far_field_once": False,
        "ckpt": "ckpt/B0.pt",
        "checkpoint_io": "numpy",
        "resume": True,
        "start": 400,
        "target": 600,
        "chunk": 200,
        "budget_s": 780.0,
    }
    doc = D._partial_document(state, 450)
    assert doc["schema"] == "suboff-accuracy/sp1-micro/v1-partial"
    assert doc["run"]["rc"] == 3 and doc["run"]["steps_completed"] == 4
    assert doc["driver"]["checkpoint_step"] == 450 and doc["driver"]["start_step"] == 400
    assert doc["driver"]["partial"] is True and doc["driver"]["dtype_observed"] == "torch.float64"
    assert doc["series"]["ke_roi"] == [1.0, 1.1, 1.2, 1.3]
    assert doc["series"]["ct_wall_total"] == pytest.approx([0.03] * 4)
    state["recorder"] = None
    assert D._partial_document(state, 450) is None
