"""Cross-validation driver: pluggable SCMP forcing (Guo / EDM / velocity shift)
with the corrected-sign Carnahan-Starling EOS.

Anchor: ``XVAL-LBM-PLUGGABLE-SCMP-FORCING-GUO-EDM-SHIFT``.
Acceptance (owner precision standard): relative error **< 15 %** against the
external anchor; the strict scheme-independence gate is **< 3 %**.

Arms
----
``repo``  the repository engine under test:
          ``tensorlbm.multiphase.collide_sc_single_component`` with
          ``forcing in {"guo", "edm", "velocity_shift"}`` and
          ``psi_fn=psi_eos_carnahan_starling`` (corrected sign, G_lib=+1.0).
``ref``   independent numpy (float64) transcription of the same EOS + forcing
          schemes (``ref_sc_numpy.py``).

Anchors
-------
A1  Maxwell (equal-area) coexistence densities of the CS EOS (analytic, no
    fitting): ``rho_l`` / ``rho_v`` at ``T = 0.08``.
A2  Young-Laplace ``dp = sigma / R`` linearity for droplets of 3 radii.
A3  Momentum-injection identity ``sum_i c_i (f_i^out - f_i^BGK) = F`` at
    machine precision (every consistent forcing scheme must saturate it).
A4  Scheme independence of ``sigma`` at fixed ``(G, T, tau)``: ``guo`` vs
    ``edm`` must agree within 15 % (strict gate 3 %).

Usage
-----
    python run_xval.py --all                     # sequential, all cases
    python run_xval.py --shard i/n --out runs    # one slice of the matrix
    python run_xval.py --analyze                 # metrics + figure + results.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
OUTPUT = os.path.join(REPO, "outputs", "pluggable_scmp_forcing_m29856")
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(REPO, "src"))

import ref_sc_numpy as ref  # noqa: E402

# --------------------------------------------------------------------------
# Parameters (dimensionless, lattice units)
# --------------------------------------------------------------------------
G_LIB = 1.0   # corrected-sign convention: G_lib = +1.0 pairs with psi_eos_carnahan_starling
T_R = 0.08    # reduced temperature (subcritical: T_c = 0.09433)
TAU = 1.0     # relaxation time (tau != 1 is NOT degenerate for guo vs edm)
L = 64        # grid size
RADII = (10.0, 14.0, 18.0)
STEPS = 2000  # droplet equilibration steps
CHECKPOINT = 500
REL_TOL = 0.15
STRICT_TOL = 0.03

# --------------------------------------------------------------------------
# Reference numpy arm (imported from ref_sc_numpy)
# --------------------------------------------------------------------------


def p_mech(rho: np.ndarray, G: float = G_LIB) -> np.ndarray:
    """SC mechanical pressure ``p = rho cs^2 - (G/2) cs^2 psi^2`` (library
    sign, G > 0 attractive).  With the corrected-sign CS psi this equals the
    CS EOS pressure on the physical branch."""
    psi = ref.psi_cs(rho, T_R)
    return np.asarray(rho, dtype=np.float64) * ref.CS2 - (G / 2.0) * ref.CS2 * psi**2


def pressure_tensor_sigma(f: np.ndarray, rho: np.ndarray) -> dict:
    """Surface tension from the mechanical pressure-tensor integral.

    ``sigma = int (p_N - p_T) dr`` across the interface, where ``p_N`` is the
    radial and ``p_T`` the tangential component of the momentum-flux tensor
    ``p_ab = sum_i f_i c_ia c_ib + (G/2) psi^2 delta_ab`` (the SC interaction
    contributes the isotropic ``(G/2) psi^2`` term).  This is the standard
    mechanical definition (Shan & Chen 1993; Krueger et al. 2017, ch. 9) and
    does not require the bulk densities to sit at the exact Maxwell values.
    """
    ny, nx = rho.shape
    y0, x0 = ny / 2.0, nx / 2.0
    yy, xx = np.mgrid[0:ny, 0:nx]
    r = np.sqrt((yy - y0) ** 2 + (xx - x0) ** 2)
    psi = ref.psi_cs(rho, T_R)
    p_int = (G_LIB / 2.0) * ref.CS2 * psi**2  # isotropic SC interaction term

    # momentum-flux tensor (kinetic part)
    pxx = (f * ref.CX[:, None, None] ** 2).sum(axis=0) + p_int
    pyy = (f * ref.CY[:, None, None] ** 2).sum(axis=0) + p_int
    pxy = (f * ref.CX[:, None, None] * ref.CY[:, None, None]).sum(axis=0)

    # radial / tangential projection
    r2 = np.maximum(r, 1e-12) ** 2
    cos2 = (xx - x0) ** 2 / r2
    sin2 = (yy - y0) ** 2 / r2
    pN = pxx * cos2 + pyy * sin2 + 2.0 * pxy * (xx - x0) * (yy - y0) / r2
    pT = pxx * sin2 + pyy * cos2 - 2.0 * pxy * (xx - x0) * (yy - y0) / r2

    # radial average of (pN - pT)
    rmax = int(min(ny, nx) / 2) - 1
    bins = np.arange(0, rmax + 1)
    dpt = np.array([(pN - pT)[(r >= b) & (r < b + 1)].mean() for b in bins])
    # integrate across the interface (the region where dpt is non-zero)
    sigma = float(np.trapezoid(dpt, bins))
    return dict(sigma_tensor=sigma, dpt_profile=dpt.tolist())


def measure_droplet(rho: np.ndarray, ux: np.ndarray, uy: np.ndarray) -> dict:
    """Radial-profile measurement of a 2-D droplet: interface radius, bulk
    densities, pressure jump, spurious velocity.

    The interface is located where the radial density profile crosses the
    midpoint of the two *bulk* plateaus (measured well inside / well outside,
    at least 4 cells away from the interface).  The bulk densities are then
    re-measured in the plateau regions so that the mechanical pressure is
    evaluated on the true liquid / vapour branches (not inside the diffuse
    interface, where the CS EOS pressure is non-monotone).
    """
    ny, nx = rho.shape
    y0, x0 = ny / 2.0, nx / 2.0
    yy, xx = np.mgrid[0:ny, 0:nx]
    r = np.sqrt((yy - y0) ** 2 + (xx - x0) ** 2)

    # radial average in 1-cell bins
    rmax = int(min(ny, nx) / 2) - 1
    bins = np.arange(0, rmax + 1)
    rho_avg = np.array([rho[(r >= b) & (r < b + 1)].mean() for b in bins])
    r_avg = bins + 0.5

    # first locate the interface: density drops from the liquid plateau to the
    # vapour plateau; use the analytic Maxwell densities as the reference mid
    mw = ref.maxwell_phase_cs(T_R)
    mid = 0.5 * (mw["rho_l"] + mw["rho_v"])
    cross = np.where(np.diff(np.sign(rho_avg - mid)) != 0)[0]
    if len(cross) == 0:
        # no clear interface (droplet dissolved / not yet formed): fall back
        # to the steepest-gradient position
        grad = np.abs(np.diff(rho_avg))
        c = int(np.argmax(grad))
        R_eq = float(r_avg[c])
    else:
        c = int(cross[0])
        R_eq = float(r_avg[c] + (mid - rho_avg[c]) / (rho_avg[c + 1] - rho_avg[c]))

    # bulk densities in the plateaus, >= 6 cells away from the interface
    # (the SCMP interface is ~4-5 cells wide; 6+ cells gives the true bulk)
    iw = 6  # interface half-width (cells)
    r_in = float(rho_avg[max(0, int(R_eq) - iw - 3): max(1, int(R_eq) - iw)].mean())
    r_out = float(rho_avg[min(rmax, int(R_eq) + iw): min(rmax, int(R_eq) + iw + 3)].mean())
    p_in = float(p_mech(np.full(1, r_in))[0])
    p_out = float(p_mech(np.full(1, r_out))[0])
    dp = p_in - p_out
    sigma = dp * R_eq
    u_max = float(np.sqrt(ux**2 + uy**2).max())
    return dict(R_eq=R_eq, rho_in=r_in, rho_out=r_out, dp=dp, sigma=sigma, u_max=u_max)


# --------------------------------------------------------------------------
# Case matrix
# --------------------------------------------------------------------------


def build_cases() -> list[dict]:
    cases = []
    for scheme in ("guo", "edm"):
        for R in RADII:
            cases.append(dict(name=f"repo_{scheme}_R{int(R)}", arm="repo", scheme=scheme,
                              tau=TAU, L=L, R=R, steps=STEPS))
            cases.append(dict(name=f"ref_{scheme}_R{int(R)}", arm="ref", scheme=scheme,
                              tau=TAU, L=L, R=R, steps=STEPS))
    for i, c in enumerate(cases):
        c["index"] = i
    return cases


# --------------------------------------------------------------------------
# Arms
# --------------------------------------------------------------------------


def _seed_droplet(L: int, R: float) -> np.ndarray:
    mw = ref.maxwell_phase_cs(T_R)
    rho0 = np.ones((L, L)) * mw["rho_v"]
    yy, xx = np.mgrid[0:L, 0:L]
    r = np.sqrt((yy - L / 2.0) ** 2 + (xx - L / 2.0) ** 2)
    rho0[r < R] = mw["rho_l"]
    return rho0


def run_repo(case: dict) -> dict:
    import torch
    from tensorlbm.d2q9 import equilibrium as t_eq
    from tensorlbm.multiphase import collide_sc_single_component, psi_eos_carnahan_starling
    from tensorlbm.solver import stream as t_stream

    torch.set_num_threads(int(os.environ.get("XVAL_THREADS", "1")))
    rho0 = _seed_droplet(case["L"], case["R"])
    f = t_eq(torch.tensor(rho0, dtype=torch.float32),
             torch.zeros(case["L"], case["L"]), torch.zeros(case["L"], case["L"]))
    mass0 = float(torch.tensor(rho0).sum())
    series = []
    t_start = time.time()
    for n in range(1, case["steps"] + 1):
        f = collide_sc_single_component(
            f, G=G_LIB, tau=case["tau"],
            psi_fn=lambda r: psi_eos_carnahan_starling(r, T_R),
            forcing=case["scheme"])
        f = t_stream(f)
        if n % CHECKPOINT == 0 or n == case["steps"]:
            rho = f.sum(axis=0).double().numpy()
            ux = (f * torch.tensor(ref.CX, dtype=f.dtype).view(9, 1, 1)).sum(axis=0).double().numpy() / np.maximum(rho, 1e-12)
            uy = (f * torch.tensor(ref.CY, dtype=f.dtype).view(9, 1, 1)).sum(axis=0).double().numpy() / np.maximum(rho, 1e-12)
            m = measure_droplet(rho, ux, uy)
            series.append(dict(step=n, **m))
    rho = f.sum(axis=0).double().numpy()
    ux = (f * torch.tensor(ref.CX, dtype=f.dtype).view(9, 1, 1)).sum(axis=0).double().numpy() / np.maximum(rho, 1e-12)
    uy = (f * torch.tensor(ref.CY, dtype=f.dtype).view(9, 1, 1)).sum(axis=0).double().numpy() / np.maximum(rho, 1e-12)
    m = measure_droplet(rho, ux, uy)
    ts = pressure_tensor_sigma(f.double().numpy(), rho)
    m.update(ts)
    return dict(final=m, series=series, mass_drift=float(rho.sum()) - mass0,
                wall_s=time.time() - t_start)


def run_ref(case: dict) -> dict:
    rho0 = _seed_droplet(case["L"], case["R"])
    f = ref.equilibrium(rho0, np.zeros_like(rho0), np.zeros_like(rho0))
    mass0 = float(rho0.sum())
    series = []
    t_start = time.time()
    for n in range(1, case["steps"] + 1):
        f = ref.step(f, G_LIB, case["tau"], case["scheme"], T_R)
        if n % CHECKPOINT == 0 or n == case["steps"]:
            rho, ux, uy = ref.macroscopic(f)
            m = measure_droplet(rho, ux, uy)
            series.append(dict(step=n, **m))
    rho, ux, uy = ref.macroscopic(f)
    m = measure_droplet(rho, ux, uy)
    ts = pressure_tensor_sigma(f, rho)
    m.update(ts)
    return dict(final=m, series=series, mass_drift=float(rho.sum()) - mass0,
                wall_s=time.time() - t_start)


def run_case(case: dict, outdir: str) -> str:
    path = os.path.join(outdir, case["name"] + ".json")
    if os.path.exists(path):
        return path
    t0 = time.time()
    res = run_repo(case) if case["arm"] == "repo" else run_ref(case)
    rec = dict(case=case, result=res, maxwell=ref.maxwell_phase_cs(T_R),
               wall_s=time.time() - t0, host=os.uname().nodename)
    with open(path, "w") as fh:
        json.dump(rec, fh, indent=1)
    print(f"[done] {case['name']:24s} {rec['wall_s']:6.1f}s  "
          f"sigma={res['final']['sigma']:+.5f} R_eq={res['final']['R_eq']:5.2f} "
          f"u_max={res['final']['u_max']:.3e}", flush=True)
    return path


# --------------------------------------------------------------------------
# A3: momentum-injection identity (single step, machine precision)
# --------------------------------------------------------------------------


def momentum_identity_repo(scheme: str, tau: float, L: int = 16) -> dict:
    import torch
    from tensorlbm.d2q9 import equilibrium as t_eq, macroscopic as t_mac
    from tensorlbm.multiphase import collide_sc_single_component, psi_eos_carnahan_starling

    rng = np.random.default_rng(0)
    rho = 1.0 + 0.5 * rng.random((L, L))
    ux = 0.05 * rng.standard_normal((L, L))
    uy = 0.05 * rng.standard_normal((L, L))
    f = torch.tensor(ref.equilibrium(rho, ux, uy) * (1.0 + 0.01 * rng.standard_normal((9, L, L))),
                     dtype=torch.float64)
    rho_t, ux_t, uy_t = t_mac(f)
    fx, fy = collide_sc_single_component.__globals__["sc_single_component_force"](
        rho_t, G=G_LIB, psi_fn=lambda r: psi_eos_carnahan_starling(r, T_R))
    bgk = f - (f - t_eq(rho_t, ux_t, uy_t)) / tau
    out = collide_sc_single_component(f, G=G_LIB, tau=tau,
                                      psi_fn=lambda r: psi_eos_carnahan_starling(r, T_R),
                                      forcing=scheme)
    d = out - bgk
    cx = torch.tensor(ref.CX, dtype=torch.float64).view(9, 1, 1)
    cy = torch.tensor(ref.CY, dtype=torch.float64).view(9, 1, 1)
    return dict(
        scheme=scheme, tau=tau,
        mass_err=float(d.sum()),
        momx_err=float((d * cx).sum(0).sub(fx).abs().max()),
        momy_err=float((d * cy).sum(0).sub(fy).abs().max()),
        pass_machine=bool(abs(float(d.sum())) < 1e-12 and
                          float((d * cx).sum(0).sub(fx).abs().max()) < 1e-12 and
                          float((d * cy).sum(0).sub(fy).abs().max()) < 1e-12),
    )


def momentum_identity_ref(scheme: str, tau: float, L: int = 16) -> dict:
    rng = np.random.default_rng(1)
    rho = 1.0 + 0.5 * rng.random((L, L))
    ux = 0.05 * rng.standard_normal((L, L))
    uy = 0.05 * rng.standard_normal((L, L))
    f = ref.equilibrium(rho, ux, uy) * (1.0 + 0.01 * rng.standard_normal((9, L, L)))
    rho_r, ux_r, uy_r = ref.macroscopic(f)
    fx, fy = ref.sc_force(rho_r, G_LIB, lambda r: ref.psi_cs(r, T_R))
    bgk = f - (f - ref.equilibrium(rho_r, ux_r, uy_r)) / tau
    d = ref.collide(f, G_LIB, tau, ref.psi_cs, scheme, T_R) - bgk
    return dict(
        scheme=scheme, tau=tau,
        mass_err=float(d.sum()),
        momx_err=float(np.abs((d * ref.CX[:, None, None]).sum(0) - fx).max()),
        momy_err=float(np.abs((d * ref.CY[:, None, None]).sum(0) - fy).max()),
        pass_machine=bool(abs(float(d.sum())) < 1e-13 and
                          float(np.abs((d * ref.CX[:, None, None]).sum(0) - fx).max()) < 1e-13 and
                          float(np.abs((d * ref.CY[:, None, None]).sum(0) - fy).max()) < 1e-13),
    )


# --------------------------------------------------------------------------
# Analysis
# --------------------------------------------------------------------------


def rel_err(got, refv):
    return abs(got - refv) / abs(refv) if refv != 0 else 0.0


def linfit(x, y):
    A = np.vstack([x, np.ones_like(x)]).T
    (slope, intercept), res, *_ = np.linalg.lstsq(A, y, rcond=None)
    ss_res = float(((y - (slope * x + intercept)) ** 2).sum())
    ss_tot = float(((y - y.mean()) ** 2).sum())
    return dict(slope=float(slope), intercept=float(intercept),
                r2=1.0 - ss_res / ss_tot if ss_tot > 0 else 1.0)


def analyse(outdir: str) -> dict:
    recs = {}
    for fn in sorted(os.listdir(outdir)):
        if fn.endswith(".json") and not fn.startswith("results"):
            with open(os.path.join(outdir, fn)) as fh:
                rec = json.load(fh)
                recs[rec["case"]["name"]] = rec

    mw = ref.maxwell_phase_cs(T_R)
    out = {
        "anchor": "XVAL-LBM-PLUGGABLE-SCMP-FORCING-GUO-EDM-SHIFT",
        "parameters": {"G_lib": G_LIB, "T": T_R, "T_r": T_R / ref.CS_TC, "tau": TAU,
                       "L": L, "radii": list(RADII), "steps": STEPS, "rel_tol": REL_TOL,
                       "strict_tol": STRICT_TOL},
        "maxwell": {k: v for k, v in mw.items() if k != "spinodal"},
        "cases": {k: {"final": v["result"]["final"], "mass_drift": v["result"]["mass_drift"]}
                  for k, v in recs.items()},
    }

    # A1: Maxwell coexistence check (bulk densities vs analytic anchor)
    maxwell_rows = {}
    for name, r in recs.items():
        f = r["result"]["final"]
        maxwell_rows[name] = dict(
            rho_in=f["rho_in"], rho_out=f["rho_out"],
            err_liquid=rel_err(f["rho_in"], mw["rho_l"]),
            err_vapour=rel_err(f["rho_out"], mw["rho_v"]),
            pass_15=bool(rel_err(f["rho_in"], mw["rho_l"]) < REL_TOL and
                         rel_err(f["rho_out"], mw["rho_v"]) < REL_TOL))
    out["maxwell_check"] = maxwell_rows

    # A2: Young-Laplace sigma = dp * R (per-radius), then fit sigma vs 1/R.
    # Primary sigma is the pressure-tensor integral (sigma_tensor); the
    # bulk-pressure sigma (dp * R_eq) is kept as a secondary diagnostic.
    laplace = {}
    for name, r in recs.items():
        c = r["case"]
        key = f"{c['arm']}:{c['scheme']}"
        laplace.setdefault(key, []).append((c["R"], r["result"]["final"]["R_eq"],
                                            r["result"]["final"]["dp"],
                                            r["result"]["final"]["sigma"],
                                            r["result"]["final"]["sigma_tensor"]))
    laplace_out = {}
    for key, rows in laplace.items():
        Rnom = np.array([r[0] for r in rows])
        Req = np.array([r[1] for r in rows])
        dp = np.array([r[2] for r in rows])
        sigma_bulk = np.array([r[3] for r in rows])
        sigma_t = np.array([r[4] for r in rows])
        fit = linfit(1.0 / Req, dp)
        sigma_t_mean = float(sigma_t.mean())
        sigma_t_spread = float((sigma_t.max() - sigma_t.min()) / sigma_t_mean) if sigma_t_mean else 0.0
        sigma_b_mean = float(sigma_bulk.mean())
        sigma_b_spread = float((sigma_bulk.max() - sigma_bulk.min()) / sigma_b_mean) if sigma_b_mean else 0.0
        laplace_out[key] = dict(
            slope=fit["slope"], r2=fit["r2"], intercept=fit["intercept"],
            sigma_tensor_mean=sigma_t_mean, sigma_tensor_spread=sigma_t_spread,
            sigma_bulk_mean=sigma_b_mean, sigma_bulk_spread=sigma_b_spread,
            per_radius=[dict(Rnom=float(rn), Req=float(rq), dp=float(d),
                             sigma_bulk=float(sb), sigma_tensor=float(st))
                        for rn, rq, d, sb, st in rows],
            laplace_linear=bool(fit["r2"] > 0.95),
            tensor_consistent_15pct=bool(sigma_t_spread < REL_TOL))
    out["laplace"] = laplace_out

    # A4: scheme independence (guo vs edm sigma at fixed G, T, tau), using the
    # pressure-tensor sigma (the physically meaningful surface tension).
    def sigma_of(key):
        v = laplace_out.get(key)
        return v["sigma_tensor_mean"] if v else None

    guo_ref = sigma_of("ref:guo")
    edm_ref = sigma_of("ref:edm")
    guo_tl = sigma_of("repo:guo")
    edm_tl = sigma_of("repo:edm")
    out["scheme_independence"] = {}
    if guo_ref and edm_ref:
        out["scheme_independence"]["ref"] = dict(
            guo_sigma=guo_ref, edm_sigma=edm_ref,
            rel_diff=rel_err(edm_ref, guo_ref),
            within_15pct=bool(rel_err(edm_ref, guo_ref) < REL_TOL),
            within_3pct=bool(rel_err(edm_ref, guo_ref) < STRICT_TOL))
    if guo_tl and edm_tl:
        out["scheme_independence"]["repo"] = dict(
            guo_sigma=guo_tl, edm_sigma=edm_tl,
            rel_diff=rel_err(edm_tl, guo_tl),
            within_15pct=bool(rel_err(edm_tl, guo_tl) < REL_TOL),
            within_3pct=bool(rel_err(edm_tl, guo_tl) < STRICT_TOL))
    if guo_ref and guo_tl:
        out["scheme_independence"]["cross_arm_guo"] = dict(
            ref_sigma=guo_ref, repo_sigma=guo_tl,
            rel_diff=rel_err(guo_tl, guo_ref),
            within_15pct=bool(rel_err(guo_tl, guo_ref) < REL_TOL),
            within_3pct=bool(rel_err(guo_tl, guo_ref) < STRICT_TOL))
    if edm_ref and edm_tl:
        out["scheme_independence"]["cross_arm_edm"] = dict(
            ref_sigma=edm_ref, repo_sigma=edm_tl,
            rel_diff=rel_err(edm_tl, edm_ref),
            within_15pct=bool(rel_err(edm_tl, edm_ref) < REL_TOL),
            within_3pct=bool(rel_err(edm_tl, edm_ref) < STRICT_TOL))

    # A3: momentum identity (computed fresh, not stored)
    out["momentum_identity"] = {}
    for scheme in ("guo", "edm", "velocity_shift"):
        out["momentum_identity"][f"repo:{scheme}"] = momentum_identity_repo(scheme, TAU)
        out["momentum_identity"][f"ref:{scheme}"] = momentum_identity_ref(scheme, TAU)

    # verdict
    all_pass = all(v.get("pass_15", False) for v in maxwell_rows.values())
    laplace_pass = all(v["laplace_linear"] for v in laplace_out.values())
    tensor_cons = all(v["tensor_consistent_15pct"] for v in laplace_out.values())
    scheme_pass = all(v.get("within_15pct", False) for v in out["scheme_independence"].values())
    mom_pass = all(v["pass_machine"] for v in out["momentum_identity"].values())
    out["verdict"] = dict(
        maxwell_pass_15=all_pass,
        laplace_linear=laplace_pass,
        tensor_consistent_15=bool(tensor_cons),
        scheme_independence_15=scheme_pass,
        momentum_identity_machine=mom_pass,
        all_pass_15=bool(all_pass and laplace_pass and tensor_cons and scheme_pass and mom_pass),
        note="L4 benchmark: ref (numpy) vs repo (torch) at fixed (G,T,tau); "
             "A1 analytic Maxwell, A2 Young-Laplace, A3 momentum identity, "
             "A4 scheme independence.")
    return out


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--shard", type=str, default=None)
    parser.add_argument("--analyze", action="store_true")
    parser.add_argument("--out", type=str, default=OUTPUT)
    args = parser.parse_args()
    result_path = os.path.join(args.out, "results.json")
    archived = (os.path.join(HERE, "results.json"), os.path.join(HERE, "runs", "results.json"))
    if os.path.realpath(result_path) in {os.path.realpath(path) for path in archived}:
        parser.error("--out must not overwrite the archived results")

    os.makedirs(args.out, exist_ok=True)
    cases = build_cases()

    if args.shard:
        i, n = map(int, args.shard.split("/"))
        cases = cases[(i - 1) * len(cases) // n: i * len(cases) // n]

    if args.all or args.shard:
        for c in cases:
            run_case(c, args.out)

    if args.all or args.shard or args.analyze:
        res = analyse(args.out)
        with open(result_path, "w") as fh:
            json.dump(res, fh, indent=1)
        print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
