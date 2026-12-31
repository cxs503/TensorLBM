"""Read actual planar cylinder checkpoints without advancing or changing them."""
import argparse
import hashlib
import io
import json
from pathlib import Path

import torch

from tensorlbm.cylinder_surface_diagnostic import reconstruct_cylinder_surface_traction
from tensorlbm.d3q19 import macroscopic3d


def audit(path):
    raw = Path(path).read_bytes()
    state = torch.load(io.BytesIO(raw),map_location="cpu",weights_only=True)
    c = state["configuration"]
    _, ny, nx = c["shape_zyx"]
    f = state["populations"]
    if (state["schema"] != "tensorlbm-cylinder-checkpoint-v4"
        or c["collision_model"] != "planar_cumulant_d2q9" or f.shape != (19,1,ny,nx)
        or state["step"] < c["ramp_steps"] or not torch.isfinite(f).all()):
        raise ValueError("expected finite activated planar cylinder checkpoint")
    rho, ux, uy, _ = macroscopic3d(f.double())
    U, R = c["lattice_speed"], c["radius"]
    expected = state["step"] - c["warmup_steps"]
    if expected <= 0 or any(state[k].shape != (expected,) or state[k].dtype != torch.float64
        or not torch.isfinite(state[k]).all() for k in ("drag_force_history","bfl_drag_history","lift_force_history")):
        raise ValueError("invalid measured force history")
    den = U**2*R
    cd = float(state["drag_force_history"][-1]/den)
    results = []
    for offsets in ((1.5,2.5),(2.,3.),(2.5,3.5)):
        rec = reconstruct_cylinder_surface_traction(
            rho[0],torch.stack((ux[0],uy[0])),center_xy=(nx*c["center_x_fraction"],ny/2),
            radius=R,kinematic_viscosity=U*2*R/c["reynolds"],lattice_speed=U,offsets=offsets)
        rec["closure_vs_kinetic_cd_pct"] = 100*abs(rec["total_coefficient_xy"][0]-cd)/abs(cd)
        results.append(rec)
    return {"checkpoint_sha256":hashlib.sha256(raw).hexdigest(),"step":state["step"],
        "configuration":c,"kinetic_cd_last_step":cd,"kinetic_cd_bfl_last_step":float(state["bfl_drag_history"][-1]/den),
        "history_samples":expected,"probe_results":results,"physical_admission":False}


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint",type=Path,action="append",required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    report={"schema":"tis-cylinder-surface-snapshot-audit-v1","snapshots":[audit(x) for x in a.checkpoint]}
    a.out.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
