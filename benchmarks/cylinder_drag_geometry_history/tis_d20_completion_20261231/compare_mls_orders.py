"""Predetermined fluid-only MLS support sensitivity on real adjacent pairs."""
import argparse, json, hashlib
from pathlib import Path
import torch
from tensorlbm.d3q19 import macroscopic3d
from tensorlbm.cylinder_contour_balance import reconstruct_near_wall_mls

FIELDS=("drag_force_history","bfl_drag_history","lift_force_history")

def compare(before,after,reference):
    a,b,r=[torch.load(x,weights_only=True,map_location="cpu") for x in (before,after,reference)]
    cfg=a["configuration"]
    if cfg!=b["configuration"] or cfg!=r["configuration"] or a["step"]+1!=b["step"] or r["step"]<b["step"]:
        raise ValueError("not adjacent replay")
    i=b["step"]-cfg["warmup_steps"]-1
    if i<0 or not all(torch.equal(a[k],b[k][:-1]) and torch.equal(b[k],r[k][:i+1]) for k in FIELDS):
        raise ValueError("replay mismatch")
    _,ny,nx=cfg["shape_zyx"]; R,U=cfg["radius"],cfg["lattice_speed"]
    cd=float(b["drag_force_history"][-1]/(R*U**2))
    rows=[]
    for degree,support in ((2,4.),(3,4.),(2,5.),(3,5.),(2,6.),(3,6.)):
        vals=[]
        for state in (a,b):
            rho,ux,uy,_=macroscopic3d(state["populations"].double())
            vals.append(reconstruct_near_wall_mls(rho[0],torch.stack((ux[0],uy[0])),
                center_xy=(nx*cfg["center_x_fraction"],ny/2),radius=R,
                tau=.5+6*R*U/cfg["reynolds"],lattice_speed=U,support=support,polynomial_degree=degree))
        mid=(vals[0]["total_coefficient_xy"][0]+vals[1]["total_coefficient_xy"][0])/2
        rows.append({"degree":degree,"support":support,"midpoint_cd":mid,"closure_pct":100*abs(mid-cd)/max(abs(cd),1e-30),"endpoints":vals})
    return {"step":b["step"],"kinetic_cd":cd,"reference_step":r["step"],"replayed_force_prefix_bitwise_equal":True,
      "checkpoint_sha256":[hashlib.sha256(x.read_bytes()).hexdigest() for x in (before,after,reference)],"supports":rows}

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pair",type=Path,nargs=2,action="append",required=True)
    p.add_argument("--reference",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    a.out.write_text(json.dumps({"schema":"tis-near-wall-mls-order-audit-v1","pairs":[compare(*pair,a.reference) for pair in a.pair],"physical_admission":False},indent=2,allow_nan=False)+"\n")
