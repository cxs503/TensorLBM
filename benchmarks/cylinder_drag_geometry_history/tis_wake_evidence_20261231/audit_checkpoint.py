"""Replay cylinder acceptance from real checkpoint force histories, fail closed.

A partial checkpoint is never admitted; do not change the requested statistics
window after seeing results. The report distinguishes mixed-backend continuations
from fresh homogeneous solves via the supplied explicit migration manifest.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
from pathlib import Path

import torch

from tensorlbm.cylinder_bfl_control_volume import (
    CYLINDER_RE100_CD_REFERENCE,
    CYLINDER_RE100_ST_REFERENCE,
    CylinderBFLControlVolumeConfig,
    assess_cylinder_wake_stationarity,
    estimate_strouhal_from_lift,
)
from tensorlbm.force_convergence import assess_force_stationarity
from tensorlbm.planar_d3q19 import maximum_planar_plane_spread


def finite_json(value):
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {k: finite_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [finite_json(v) for v in value]
    return value


def audit_checkpoint(path: Path, expected_steps: int, window: int = 0, migration=None):
    data = path.read_bytes()
    state = torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)
    cfg = state["configuration"]
    actual = state["step"]
    if type(actual) is not int or actual <= 0 or expected_steps <= cfg["warmup_steps"]:
        raise ValueError("invalid step/window contract")
    if window < 0 or window > expected_steps - cfg["warmup_steps"]:
        raise ValueError("requested statistical window does not fit the target")
    if state["schema"] != "tensorlbm-cylinder-checkpoint-v4":
        raise ValueError("unsupported checkpoint schema")
    if cfg.get("bfl_moving_wall_correction") != "far_branch_scaled_v1":
        raise ValueError("unverified moving-wall provenance")
    if cfg.get("bfl_backend") not in {"dense", "sparse_stationary"}:
        raise ValueError("unverified BFL backend")
    if cfg.get("sponge_backend", "dense") not in {"dense", "prepared_sparse"}:
        raise ValueError("unverified sponge backend")
    n = max(0, actual-cfg["warmup_steps"])
    fields = ("drag_force_history", "bfl_drag_history", "lift_force_history")
    pop = state["populations"]
    good_pop = (
        list(pop.shape) == [19, *cfg["shape_zyx"]]
        and pop.dtype == torch.float32 and bool(torch.isfinite(pop).all())
    )
    valid_history = all(
        state[f].dtype == torch.float64 and state[f].shape == (n,)
        and bool(torch.isfinite(state[f]).all()) for f in fields
    )
    if not (good_pop and valid_history):
        raise ValueError("checkpoint tensor or force history integrity failure")
    if migration is not None:
        source_step = migration["source_step"]
        if (
            type(source_step) is not int
            or not cfg["ramp_steps"] <= source_step <= actual
            or migration["continuation_configuration"] != cfg
        ):
            raise ValueError("migration configuration or step mismatch")
        prefix = max(0, source_step-cfg["warmup_steps"])
        for field in fields:
            prefix_hash = hashlib.sha256(
                state[field][:prefix].contiguous().numpy().tobytes()
            ).hexdigest()
            if prefix_hash != migration["tensor_hashes"][field]:
                raise ValueError(f"migration force prefix hash mismatch: {field}")
    target_window = window or expected_steps-cfg["warmup_steps"]
    complete = actual == expected_steps and n >= target_window
    settings = {key:cfg[key] for key in (
        "radius", "center_x_fraction", "reynolds", "lattice_speed",
        "collision_model", "warmup_steps", "ramp_steps", "sponge_width",
        "sponge_strength", "sponge_inlet", "cv_margin", "far_field_mode",
        "bfl_backend",
    )}
    settings["sponge_backend"] = cfg.get("sponge_backend", "dense")
    nz, ny, nx = cfg["shape_zyx"]
    config = CylinderBFLControlVolumeConfig(
        **settings, nx=nx, ny=ny, nz=nz, steps=expected_steps,
    )
    config.validate()
    report = {
        "schema":"tis-cylinder-checkpoint-wake-audit-v1",
        "checkpoint_sha256": hashlib.sha256(data).hexdigest(),
        "expected_steps":expected_steps, "actual_steps":actual,
        "history_samples":n, "requested_window":target_window,
        "complete":complete, "configuration":cfg,
        "migration": migration, "admitted":False,
    }
    if not n:
        return report, {}
    den = 0.5*config.lattice_speed**2*2*config.radius*nz
    raw = {f: (state[f]/den).tolist() for f in fields}
    drag, link, lift = [raw[f][-target_window:] for f in fields]
    cd, cd_link = math.fsum(drag)/len(drag), math.fsum(link)/len(link)
    stat = assess_force_stationarity(drag, block_size=max(1,len(drag)//8))
    st, cycles = estimate_strouhal_from_lift(
        lift, lattice_speed=config.lattice_speed, diameter=2*config.radius,
    )
    wake = assess_cylinder_wake_stationarity(
        lift, lattice_speed=config.lattice_speed, diameter=2*config.radius,
    )
    spread = maximum_planar_plane_spread(pop)
    gates = {
        "completion":complete,
        "reynolds_100":config.reynolds == 100.0,
        "drag_5pct":abs(cd-CYLINDER_RE100_CD_REFERENCE)/CYLINDER_RE100_CD_REFERENCE <= .05,
        "st_5pct":math.isfinite(st) and abs(st-CYLINDER_RE100_ST_REFERENCE)/CYLINDER_RE100_ST_REFERENCE <= .05,
        "drag_stationarity_1pct":stat.meets(1.0),
        "force_observer_1pct":abs(cd-cd_link)/max(abs(cd),1e-30) <= .01,
        "eight_cycles":cycles>=8.0,
        "wake_stationarity":wake["admitted"],
        "domain_clearance":config.domain_reference_adequate,
        "planar_extrusion":config.collision_model!="planar_cumulant_d2q9" or spread<=1e-6,
    }
    report.update(
        cd=cd, cd_link=cd_link, strouhal=st, cycles=cycles,
        observer_difference_pct=100*abs(cd-cd_link)/max(abs(cd),1e-30),
        drag_stationarity=stat.to_dict(), wake_stationarity=wake,
        maximum_plane_spread=spread, gates=gates, admitted=all(gates.values()),
    )
    return finite_json(report), raw


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--expected-steps", type=int, required=True)
    parser.add_argument("--window",type=int,default=0)
    parser.add_argument("--migration",type=Path)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--require-admission",action="store_true")
    args=parser.parse_args()
    migration=json.loads(args.migration.read_text()) if args.migration else None
    result,raw=audit_checkpoint(args.checkpoint,args.expected_steps,args.window,migration)
    args.out.mkdir(parents=True,exist_ok=True)
    (args.out/"audit.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    (args.out/"history.json").write_text(json.dumps(raw,separators=(",",":"),allow_nan=False)+"\n")
    print(json.dumps(result,indent=2,allow_nan=False))
    if args.require_admission and not result["admitted"]:
        raise SystemExit(1)


if __name__=="__main__":
    main()
