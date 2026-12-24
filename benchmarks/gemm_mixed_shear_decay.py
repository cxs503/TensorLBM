"""Periodic shear-wave decay: viscosity, conservation and mixed precision.

Uses public collision and streaming kernels. No production validation claim.
"""
import argparse
import json
import math
import time
import torch
from tensorlbm.d2q9 import equilibrium, macroscopic
from tensorlbm.solver import collide_bgk, stream
from tensorlbm.gemm_collision import collide_bgk_gemm, collide_bgk_gemm_mixed, collide_bgk_gemm_mixed_conservative


def run(n, steps, tau, device, low_dtype):
    y=torch.arange(n,device=device,dtype=torch.float32)
    wave=torch.sin(2*math.pi*y/n)[:,None].expand(n,n)
    rho=torch.ones_like(wave)
    initial=equilibrium(rho,.02*wave,torch.zeros_like(wave))
    routes={
        "direct":lambda f:collide_bgk(f,tau),
        "gemm":lambda f:collide_bgk_gemm(f,tau,lattice="D2Q9"),
        "mixed":lambda f:collide_bgk_gemm_mixed(f,tau,lattice="D2Q9",gemm_dtype=low_dtype),
        "mixed_conservative":lambda f:collide_bgk_gemm_mixed_conservative(f,tau,lattice="D2Q9",gemm_dtype=low_dtype),
    }
    def sync():
        if device.type!="cpu":
            getattr(torch,device.type).synchronize()
    def metrics(f):
        rho,ux,uy=macroscopic(f)
        return [float((ux.double()*wave.double()).sum()/wave.double().square().sum()),
                float(f.double().sum()),float((rho.double()*ux.double()).sum()),
                float((rho.double()*uy.double()).sum()),float(f.min())]
    nu=(tau-.5)/3
    expected=.02*math.exp(-nu*(2*math.pi/n)**2*steps)
    rows=[]
    with torch.no_grad():
        for name,collision in routes.items():
            f=initial.clone()
            start=metrics(f)
            for _ in range(5):
                stream(collision(f))
            sync()
            t=time.perf_counter()
            for _ in range(steps):
                f=stream(collision(f))
            sync()
            elapsed=time.perf_counter()-t
            finite=bool(torch.isfinite(f).all())
            row=dict(route=name,finite=finite,elapsed_s=elapsed,mlups=n*n*steps/elapsed/1e6)
            if finite:
                amp,mass,jx,jy,minimum=metrics(f)
                row.update(amplitude=amp,analytic_amplitude=expected,
                           relative_amplitude_error=abs(amp-expected)/expected,
                           relative_mass_drift=abs(mass-start[1])/start[1],
                           momentum_drift=[jx-start[2],jy-start[3]],min_population=minimum,
                           effective_viscosity=-math.log(amp/start[0])/((2*math.pi/n)**2*steps) if amp>0 else None)
            rows.append(row)
    return dict(n=n,steps=steps,tau=tau,viscosity=nu,device=str(device),
                low_dtype=str(low_dtype),physical_validation=False,rows=rows)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--device",default="cpu")
    ap.add_argument("--n",type=int,default=64)
    ap.add_argument("--steps",type=int,default=1000)
    ap.add_argument("--tau",type=float,default=.6)
    ap.add_argument("--low-dtype",choices=["bfloat16","float16"],default="bfloat16")
    ap.add_argument("--out",required=True)
    args=ap.parse_args()
    if args.n<8 or args.steps<1 or not .5<args.tau<2:
        ap.error("invalid grid, steps or tau")
    torch.set_num_threads(1)
    result=run(args.n,args.steps,args.tau,torch.device(args.device),getattr(torch,args.low_dtype))
    with open(args.out,"w") as fp:
        json.dump(result,fp,indent=2,allow_nan=False)
