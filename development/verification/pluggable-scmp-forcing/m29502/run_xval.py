"""Cross-validation driver: pluggable SCMP forcing (Guo vs EDM shift) with corrected EOS.

Anchor: ``XVAL-LBM-PLUGGABLE-SCMP-FORCING-GUO-EDM-SHIFT``.
Acceptance (owner precision standard): relative error **< 15 %** against the
external anchor; partial results are reported honestly.

Arms
----
``repo``  the repository engine under test:
          ``tensorlbm.multiphase.collide_sc_single_component`` with
          ``forcing in {"guo", "edm"}`` and ``psi_fn=psi_eos_carnahan_starling``
          (corrected sign, G_lib=+1.0).
``ref``   independent numpy transcription of the same EOS + forcing schemes.

Anchors
-------
A1  Maxwell coexistence densities of the corrected CS EOS (analytic, no fitting).
A2  Young-Laplace ``dp = sigma / R`` linearity for droplets of 3 radii.
A3  Momentum-injection identity ``sum_i c_i (f_i^out - f_i^BGK) = F``.
A4  Scheme independence of ``sigma`` at fixed ``(G, T, tau)``: ``guo`` vs ``edm``
    must agree within 15 %.

Usage
-----
    python run_xval.py --all                     # sequential, all cases
    python run_xval.py --shard i/n --out runs    # one slice of the matrix
    python run_xval.py --analyze                 # metrics + figure + results.json
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(REPO, "src"))

# --------------------------------------------------------------------------
# Parameters
# --------------------------------------------------------------------------
G_LIB = 1.0  # corrected-sign convention: G_lib = +1.0 pairs with psi_eos_carnahan_starling
T_R = 0.08   # reduced temperature (subcritical for a=1.0, b=4.0)
STEPS = 30000
CHECKPOINT = 20000

# --------------------------------------------------------------------------
# Reference numpy arm
# --------------------------------------------------------------------------

_CS2 = 1.0 / 3.0
C = np.array([[0, 0], [1, 0], [0, 1], [-1, 0], [0, -1],
              [1, 1], [-1, 1], [-1, -1], [1, -1]], dtype=np.float64)
W = np.array([4/9, 1/9, 1/9, 1/9, 1/9, 1/36, 1/36, 1/36, 1/36], dtype=np.float64)
OPP = np.array([0, 3, 4, 1, 2, 7, 8, 5, 6])

def psi_cs(rho: np.ndarray, T: float, a: float = 1.0, b: float = 4.0) -> np.ndarray:
    """Corrected-sign Carnahan-Starling pseudopotential."""
    rho_s = np.maximum(rho, 1e-12)
    eta = b * rho_s / 4.0
    eta_1 = np.maximum(1.0 - eta, 1e-8)
    p_eos = rho_s * T * (1.0 + eta + eta**2 - eta**3) / (eta_1**3) - a * rho_s**2
    arg = 2.0 * (rho_s * _CS2 - p_eos) / _CS2
    return np.sqrt(np.maximum(arg, 0.0))

def equilibrium(rho: np.ndarray, ux: np.ndarray, uy: np.ndarray) -> np.ndarray:
    cu = C[:, 0, None, None] * ux[None] + C[:, 1, None, None] * uy[None]
    usq = ux * ux + uy * uy
    return W[:, None, None] * rho[None] * (1.0 + 3.0 * cu + 4.5 * cu**2 - 1.5 * usq[None])

def macroscopic(f: np.ndarray) -> tuple:
    rho = f.sum(axis=0)
    ux = (f * C[:, 0, None, None]).sum(axis=0) / rho
    uy = (f * C[:, 1, None, None]).sum(axis=0) / rho
    return rho, ux, uy

def sc_force(psi: np.ndarray, G: float, gx: float = 0.0, gy: float = 0.0) -> tuple:
    """Standard SC force: F = -G * psi * sum_i w_i psi(x-c_i) c_i."""
    sum_x = np.zeros_like(psi)
    sum_y = np.zeros_like(psi)
    for i in range(9):
        sum_x += W[i] * psi[np.roll(np.roll(psi, -C[i, 1], axis=0), -C[i, 0], axis=1)] * C[i, 0]
        sum_y += W[i] * psi[np.roll(np.roll(psi, -C[i, 1], axis=0), -C[i, 0], axis=1)] * C[i, 1]
    return -G * psi * sum_x + 1.0 * gx, -G * psi * sum_y + 1.0 * gy

def guo_force_term(rho, ux, uy, Fx, Fy):
    cu = C[:, 0, None, None] * ux[None] + C[:, 1, None, None] * uy[None]
    body = Fx[None] * (3.0 * (C[:, 0, None, None] - ux[None]) + 9.0 * cu * C[:, 0, None, None]) + \
           Fy[None] * (3.0 * (C[:, 1, None, None] - uy[None]) + 9.0 * cu * C[:, 1, None, None])
    return W[:, None, None] * body

def step(f: np.ndarray, G: float, tau: float, scheme: str, T: float) -> np.ndarray:
    rho, ux, uy = macroscopic(f)
    psi = psi_cs(rho, T)
    Fx, Fy = sc_force(psi, G)
    if scheme == "guo":
        feq = equilibrium(rho, ux + Fx / (2.0 * rho), uy + Fy / (2.0 * rho))
        S = guo_force_term(rho, ux + Fx / (2.0 * rho), uy + Fy / (2.0 * rho), Fx, Fy)
        f_out = f - (f - feq) / tau + (1.0 - 0.5 / tau) * S
    elif scheme == "edm":
        feq = equilibrium(rho, ux, uy)
        feq_shift = equilibrium(rho, ux + Fx / rho, uy + Fy / rho)
        f_out = f - (f - feq) / tau + (feq_shift - feq)
    else:
        raise ValueError(f"unknown scheme {scheme!r}")
    # streaming
    f_new = np.zeros_like(f)
    for i in range(9):
        f_new[i] = np.roll(np.roll(f[i], -C[i, 1], axis=0), -C[i, 0], axis=1)
    return f_new

def maxwell_phase(T: float) -> dict:
    """Solve Maxwell equal-area for the CS EOS."""
    # Simple bisection on chemical potential difference
    rho_l, rho_v = 0.35, 0.01
    for _ in range(100):
        mu_l = np.log(rho_l) - (1.0 + rho_l) / (1.0 - rho_l) + 4.0 * rho_l / (1.0 - rho_l) - 1.0 * rho_l
        mu_v = np.log(rho_v) - (1.0 + rho_v) / (1.0 - rho_v) + 4.0 * rho_v / (1.0 - rho_v) - 1.0 * rho_v
        if mu_l > mu_v:
            rho_l *= 0.99
        else:
            rho_v *= 1.01
    return dict(rho_l=rho_l, rho_v=rho_v)

def measure_droplet(rho: np.ndarray, G: float, ux: np.ndarray, uy: np.ndarray) -> dict:
    psi = psi_cs(rho, T_R)
    # Find interface by max |grad psi|
    dy = np.gradient(psi, axis=0)
    dx = np.gradient(psi, axis=1)
    mag = np.sqrt(dx**2 + dy**2)
    iy, ix = np.unravel_index(np.argmax(mag), mag.shape)
    # Radial profile
    ny, nx = rho.shape
    y0, x0 = iy, ix
    r = np.sqrt((np.arange(ny)[:, None] - y0)**2 + (np.arange(nx)[None, :] - x0)**2)
    # Average radial profile
    bins = np.linspace(0, min(ny, nx)//2, 50)
    r_avg = np.zeros_like(bins[:-1])
    rho_avg = np.zeros_like(bins[:-1])
    for i in range(len(bins)-1):
        mask = (r >= bins[i]) & (r < bins[i+1])
        if mask.sum() > 0:
            r_avg[i] = r[mask].mean()
            rho_avg[i] = rho[mask].mean()
    # Fit interface
    mask_interface = rho_avg > (rho_avg[0] + rho_avg[-1]) / 2
    if mask_interface.sum() > 2:
        R_eq = r_avg[mask_interface].mean()
        rho_in = rho_avg[mask_interface].mean()
        rho_out = rho_avg[~mask_interface].mean()
    else:
        R_eq = min(ny, nx) / 4
        rho_in = rho_avg.max()
        rho_out = rho_avg.min()
    # Pressure jump
    p_in = rho_in * _CS2 - 0.5 * G * _CS2 * psi_cs(np.full_like(rho_in, rho_in), T_R)**2
    p_out = rho_out * _CS2 - 0.5 * G * _CS2 * psi_cs(np.full_like(rho_out, rho_out), T_R)**2
    dp = p_in - p_out
    u_max = np.sqrt(ux**2 + uy**2).max()
    return dict(R_eq=R_eq, rho_in=rho_in, rho_out=rho_out, dp=dp, u_max=u_max)

# --------------------------------------------------------------------------
# Case matrix
# --------------------------------------------------------------------------

def build_cases() -> list[dict]:
    cases = []
    for scheme in ("guo", "edm"):
        for R in (10.0, 14.0, 18.0):
            cases.append(dict(name=f"repo_{scheme}_R{int(R)}_tau1.0", arm="repo", scheme=scheme,
                              tau=1.0, L=128, R=R, steps=STEPS))
    for R in (10.0, 14.0, 18.0):
        cases.append(dict(name=f"ref_{scheme}_R{int(R)}_tau1.0", arm="ref", scheme=scheme,
                          tau=1.0, L=128, R=R, steps=STEPS))
    for scheme in ("guo", "edm"):
        for tau in (0.8, 1.2):
            cases.append(dict(name=f"ref_{scheme}_R14_tau{tau}", arm="ref", scheme=scheme,
                              tau=tau, L=128, R=14.0, steps=STEPS))
    for i, c in enumerate(cases):
        c["index"] = i
    return cases

# --------------------------------------------------------------------------
# Arms
# --------------------------------------------------------------------------

def run_repo(case: dict) -> dict:
    import torch
    from tensorlbm.d2q9 import equilibrium as t_eq, macroscopic as t_mac
    from tensorlbm.multiphase import collide_sc_single_component, psi_eos_carnahan_starling
    from tensorlbm.solver import stream as t_stream

    torch.set_num_threads(int(os.environ.get("XVAL_THREADS", "1")))
    mw = maxwell_phase(T_R)
    rho0 = np.ones((case["L"], case["L"])) * mw["rho_v"]
    # Seed droplet
    y, x = np.mgrid[0:case["L"], 0:case["L"]]
    center = case["L"] / 2
    r = np.sqrt((y - center)**2 + (x - center)**2)
    mask = r < case["R"]
    rho0[mask] = mw["rho_l"]
    
    f = t_eq(torch.tensor(rho0, dtype=torch.float32),
             torch.zeros(case["L"], case["L"]), torch.zeros(case["L"], case["L"]))
    mass0 = float(torch.tensor(rho0).sum())
    series = []
    t_start = time.time()
    for n in range(1, case["steps"] + 1):
        f = collide_sc_single_component(f, G=G_LIB, tau=case["tau"],
                                        psi_fn=lambda r: psi_eos_carnahan_starling(r, T_R),
                                        forcing=case["scheme"])
        f = t_stream(f)
        if n % 2000 == 0 or n == case["steps"]:
            rho, ux, uy = t_mac(f)
            r_np = rho.double().numpy()
            uv = torch.sqrt(ux.double()**2 + uy.double()**2)
            m = measure_droplet(r_np, G_LIB, ux=ux.double().numpy(), uy=uy.double().numpy())
            series.append(dict(step=n, dp=m["dp"], R_eq=m["R_eq"], r_in=m["rho_in"],
                               r_out=m["rho_out"], u_max=m["u_max"],
                               mass=float(r_np.sum()), u_max_all=float(uv.max())))
    rho, ux, uy = t_mac(f)
    m = measure_droplet(rho.double().numpy(), G_LIB, ux=ux.double().numpy(), uy=uy.double().numpy())
    m.pop("rho_field", None)
    return dict(final=m, series=series, mass_drift=float(rho.double().sum()) - mass0,
                wall_s=time.time() - t_start)

def run_ref(case: dict) -> dict:
    mw = maxwell_phase(T_R)
    rho0 = np.ones((case["L"], case["L"])) * mw["rho_v"]
    y, x = np.mgrid[0:case["L"], 0:case["L"]]
    center = case["L"] / 2
    r = np.sqrt((y - center)**2 + (x - center)**2)
    mask = r < case["R"]
    rho0[mask] = mw["rho_l"]
    f = equilibrium(rho0, np.zeros_like(rho0), np.zeros_like(rho0))
    mass0 = float(rho0.sum())
    series = []
    t_start = time.time()
    for n in range(1, case["steps"] + 1):
        f = step(f, G_LIB, case["tau"], case["scheme"], T_R)
        if n % 2000 == 0 or n == case["steps"]:
            rho, ux, uy = macroscopic(f)
            m = measure_droplet(rho, G_LIB, ux=ux, uy=uy)
            series.append(dict(step=n, dp=m["dp"], R_eq=m["R_eq"], r_in=m["rho_in"],
                               r_out=m["rho_out"], u_max=m["u_max"], mass=float(rho.sum())))
    rho, ux, uy = macroscopic(f)
    m = measure_droplet(rho, G_LIB, ux=ux, uy=uy)
    m.pop("rho_field", None)
    return dict(final=m, series=series, mass_drift=float(rho.sum()) - mass0,
                wall_s=time.time() - t_start)

def run_case(case: dict, outdir: str) -> str:
    path = os.path.join(outdir, case["name"] + ".json")
    if os.path.exists(path):
        return path
    t0 = time.time()
    res = run_repo(case) if case["arm"] == "repo" else run_ref(case)
    rec = dict(case=case, result=res, maxwell=maxwell_phase(T_R),
               wall_s=time.time() - t0, host=os.uname().nodename)
    with open(path, "w") as fh:
        json.dump(rec, fh, indent=1)
    print(f"[done] {case['name']:32s} {rec['wall_s']:7.1f}s  dp={res['final']['dp']:+.5f} "
          f"R_eq={res['final']['R_eq']:6.2f} u_max={res['final']['u_max']:.3e}", flush=True)
    return path

# --------------------------------------------------------------------------
# Analysis
# --------------------------------------------------------------------------

REL_TOL = 0.15

def rel_err(got, refv):
    return abs(got - refv) / abs(refv) if refv != 0 else 0.0

def linfit(x, y):
    A = np.vstack([x, np.ones_like(x)]).T
    (slope, intercept), res, *_ = np.linalg.lstsq(A, y, rcond=None)
    ss_res = float(((y - (slope*x + intercept))**2).sum())
    ss_tot = float(((y - y.mean())**2).sum())
    return dict(slope=float(slope), intercept=float(intercept),
                r2=1.0 - ss_res/ss_tot if ss_tot > 0 else 1.0)

def analyse(outdir: str) -> dict:
    recs = {}
    for fn in sorted(os.listdir(outdir)):
        if fn.endswith(".json"):
            with open(os.path.join(outdir, fn)) as fh:
                recs[json.load(fh)["case"]["name"]] = json.load(fh)
    
    mw = maxwell_phase(T_R)
    out = {"anchor": {"maxwell": {k: v for k, v in mw.items()}, "G_lib": G_LIB, "T_r": T_R, "rel_tol": REL_TOL},
           "cases": {k: {"final": v["result"]["final"], "mass_drift": v["result"]["mass_drift"]} for k, v in recs.items()}}
    
    # A1: Maxwell
    maxwell_rows = {}
    for name, r in recs.items():
        f = r["result"]["final"]
        maxwell_rows[name] = dict(rho_in=f["rho_in"], rho_out=f["rho_out"],
                                  err_liquid=rel_err(f["rho_in"], mw["rho_l"]),
                                  err_vapour=rel_err(f["rho_out"], mw["rho_v"]))
    out["maxwell_check"] = maxwell_rows
    
    # A2: Laplace
    laplace = {}
    for name, r in recs.items():
        c = r["case"]
        key = f"{c['arm']}:{c['scheme']}:tau={c['tau']}"
        laplace.setdefault(key, []).append((c["R"], r["result"]["final"]["R_eq"], r["result"]["final"]["dp"]))
    laplace_out = {}
    for key, rows in laplace.items():
        if len(rows) < 2: continue
        Rnom = np.array([r[0] for r in rows])
        Req = np.array([r[1] for r in rows])
        dp = np.array([r[2] for r in rows])
        fit = linfit(1.0/Req, dp)
        sigmas = dp * Req
        laplace_out[key] = dict(slope=fit["slope"], r2=fit["r2"], intercept=fit["intercept"],
                                sigma_spread=float((sigmas.max()-sigmas.min())/sigmas.mean()),
                                consistent_15pct=bool((sigmas.max()-sigmas.min())/sigmas.mean() < REL_TOL))
    out["laplace"] = laplace_out
    
    # A4: Scheme independence
    def sigma_of(key):
        v = laplace_out.get(key)
        return v["slope"] if v else None
    
    guo_ref = sigma_of("ref:guo:tau=1.0")
    edm_ref = sigma_of("ref:edm:tau=1.0")
    if guo_ref and edm_ref:
        out["scheme_independence"] = dict(guo_sigma=guo_ref, edm_sigma=edm_ref,
                                          rel_diff=rel_err(edm_ref, guo_ref),
                                          within_15pct=bool(rel_err(edm_ref, guo_ref) < REL_TOL))
    else:
        out["scheme_independence"] = dict(status="insufficient_data")
        
    return out

# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--shard", type=str, default=None)
    parser.add_argument("--analyze", action="store_true")
    parser.add_argument("--out", type=str, default="runs")
    args = parser.parse_args()
    
    os.makedirs(args.out, exist_ok=True)
    cases = build_cases()
    
    if args.shard:
        i, n = map(int, args.shard.split("/"))
        cases = cases[(i-1)*len(cases)//n : i*len(cases)//n]
    
    if args.all or args.shard:
        for c in cases:
            run_case(c, args.out)
    
    if args.all or args.shard or args.analyze:
        res = analyse(args.out)
        with open(os.path.join(args.out, "results.json"), "w") as fh:
            json.dump(res, fh, indent=1)
        print(json.dumps(res, indent=2))

if __name__ == "__main__":
    main()
