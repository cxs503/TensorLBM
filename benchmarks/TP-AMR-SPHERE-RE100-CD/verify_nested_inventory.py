"""Closed periodic D3Q19 BGK nested AMR depth/longitudinal CPU diagnostic.

Not a ship-resistance, open-boundary or drag certification. Uses the actual
nested solver with fixed 4^3 boxes in a 10^3 allocated grid at each level.
"""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import time

import torch

from tensorlbm.amr_composite_inventory import measure_composite_inventory
from tensorlbm.amr_shell_contract import ShellAMRConservationLedger
from tensorlbm.d3q19 import equilibrium3d
from tensorlbm.collision_precision import collide_bgk3d_mixed
from tensorlbm.solver3d import collide_bgk3d, stream3d
from tensorlbm.static_block_amr import (
    AMRAdvanceResult, BoxRegion, NestedStaticBlockAMR3D, StaticBlockAMRConfig,
)


def run(depth, steps, dtype, rounding, cap=.2, collision_policy="native", *, progress=None, precision_policy="uniform"):
    if collision_policy not in ("native", "fp64_nearest", "four_moment", "four_moment_consensus","four_moment_consensus_cost"):
        raise ValueError("unknown collision policy")
    if precision_policy not in ("uniform", "fp64_parents_fp32_leaf"):
        raise ValueError("unknown precision policy")
    if precision_policy != "uniform" and (depth < 1 or dtype != torch.float64):
        raise ValueError("mixed leaf requires depth >= 1 and FP64 root")
    if collision_policy != "native" and dtype != torch.float32 and precision_policy == "uniform":
        raise ValueError("mixed collision policies require float32")
    def collision_step(state, tau):
        if collision_policy == "native" or state.dtype == torch.float64:
            return collide_bgk3d(state, tau)
        return collide_bgk3d_mixed(state, tau, policy=collision_policy)

    n=10
    z,y,x=torch.meshgrid(*(torch.arange(n,dtype=dtype) for _ in range(3)),indexing="ij")
    rho=1+.03*torch.sin(2*torch.pi*x/n)*torch.cos(2*torch.pi*y/n)
    ux=.03+.015*torch.sin(2*torch.pi*y/n)
    uy=.01*torch.cos(2*torch.pi*z/n)
    f=equilibrium3d(rho,ux,uy,torch.zeros_like(rho))
    if depth == 0:
        initial=measure_composite_inventory((f,),())
        history=[]
        started=time.perf_counter()
        previous=initial
        for step in range(1,steps+1):
            post=collision_step(f,.7)
            collision=measure_composite_inventory((post,),())
            f=stream3d(post)
            snapshot=measure_composite_inventory((f,),())
            row=asdict(snapshot)
            row["step"]=step
            row["mass_drift"]=snapshot.mass-initial.mass
            row["momentum_drift"]=[v-u for v,u in zip(snapshot.momentum,initial.momentum)]
            row["collision_mass_change"]=collision.mass-previous.mass
            row["stream_mass_change"]=snapshot.mass-collision.mass
            row["collision_momentum_change"]=[v-u for v,u in zip(collision.momentum,previous.momentum)]
            row["stream_momentum_change"]=[v-u for v,u in zip(snapshot.momentum,collision.momentum)]
            history.append(row)
            if progress is not None:
                progress(row)
            previous=snapshot
        return {"depth":0,"steps":steps,"dtype":str(dtype),"collision_policy":collision_policy,"initial":asdict(initial),
                "history":history,"max_abs_mass_drift":max(abs(s["mass_drift"]) for s in history),
                "max_abs_momentum_drift":max(abs(v) for s in history for v in s["momentum_drift"]),
                "seconds":time.perf_counter()-started,"scope":"uniform root-only periodic control"}
    configs=[]
    tau=.7
    for _ in range(depth):
        config=StaticBlockAMRConfig(BoxRegion(3,7,3,7,3,7),tau,
            ghost_interpolation="trilinear", reflux_rounding=rounding,
            maximum_reflux_correction_fraction=cap)
        configs.append(config)
        tau=config.tau_fine
    amr=NestedStaticBlockAMR3D(f,configs,precision_policy=precision_policy)
    ledger=ShellAMRConservationLedger(depth)
    initial=measure_composite_inventory(amr.level_populations,configs)
    history=[]
    started=time.perf_counter()
    def advance(f,tau,level,substep):
        post=collision_step(f,tau)
        return AMRAdvanceResult(stream3d(post),post)
    for step in range(1,steps+1):
        checks=[]
        for i,entry in enumerate(amr.step(advance)):
            check=ledger.record_from_reflux_ledger(i,step,entry)
            samples=entry.accuracy_samples
            checks.append({**check.to_dict(), "sample_count":len(samples),
                           "candidate_passed_count":sum(s.candidate_passed for s in samples),
                           "limited_sample_count":sum(s.limited_directions > 0 for s in samples),
                           "storage_infeasible_sample_count":sum(any(s.storage_infeasible) for s in samples)})
        snapshot=measure_composite_inventory(amr.level_populations,configs)
        row=asdict(snapshot)
        row["step"]=step
        row["mass_drift"]=snapshot.mass-initial.mass
        row["momentum_drift"]=[v-u for v,u in zip(snapshot.momentum,initial.momentum)]
        row["interface_checks"]=checks
        history.append(row)
        if progress is not None:
            progress(row)
        if not snapshot.finite:
            raise FloatingPointError("nonfinite owned state")
    storage = {}
    if precision_policy != "uniform":
        storage = {"precision_policy": precision_policy,
                   "level_dtypes": [str(x.dtype) for x in amr.level_populations],
                   "population_storage_bytes": sum(x.numel()*x.element_size() for x in amr.level_populations),
                   "fp64_population_storage_bytes": sum(x.numel()*8 for x in amr.level_populations)}
    return {**storage, "depth":depth,"steps":steps,"dtype":str(dtype),"collision_policy":collision_policy,"rounding":rounding,
            "correction_cap":cap,"initial":asdict(initial),"history":history,
            "max_abs_mass_drift":max(abs(s["mass_drift"]) for s in history),
            "max_abs_momentum_drift":max(abs(v) for s in history for v in s["momentum_drift"]),
            "legacy_gate":ledger.all_passed(),"legacy_max_relative_error":ledger.max_relative_error(),
            "diagnostic":ledger.accuracy_diagnostic(),"interface_checks_per_level":ledger.counts(),
            "seconds":time.perf_counter()-started,
            "allocated_cells":amr.total_allocated_cells,
            "uniform_finest_equivalent_cells":amr.uniform_finest_equivalent_cells,
            "tau_chain":[configs[0].tau_coarse,*(c.tau_fine for c in configs)]}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--depth",type=int,required=True)
    p.add_argument("--steps",type=int,required=True)
    p.add_argument("--dtype",choices=("float32","float64"),default="float32")
    p.add_argument("--rounding",choices=("nearest","balanced","joint"),default="joint")
    p.add_argument("--collision-policy",choices=("native","fp64_nearest","four_moment","four_moment_consensus","four_moment_consensus_cost"),default="native")
    p.add_argument("--precision-policy",choices=("uniform","fp64_parents_fp32_leaf"),default="uniform")
    p.add_argument("--cap",type=float,default=.2)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--progress-jsonl",type=Path,help="append each completed root step immediately")
    a=p.parse_args()
    if not 0 <= a.depth <= 8 or a.steps<1:
        p.error("depth must be 0..8 and steps positive")
    torch.set_num_threads(2)
    if a.progress_jsonl is None:
        result=run(a.depth,a.steps,getattr(torch,a.dtype),a.rounding,a.cap,a.collision_policy,precision_policy=a.precision_policy)
    else:
        with a.progress_jsonl.open("w") as trace:
            def emit(row):
                trace.write(json.dumps(row,allow_nan=False)+"\n")
                trace.flush()
                print(f"completed root step {row['step']}/{a.steps}",flush=True)
            result=run(a.depth,a.steps,getattr(torch,a.dtype),a.rounding,a.cap,a.collision_policy,progress=emit,precision_policy=a.precision_policy)
    a.out.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
