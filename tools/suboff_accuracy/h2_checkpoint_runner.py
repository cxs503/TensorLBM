"""SUBOFF bare hull with a classical wall model on the GEMM LBM path (NUMA-sharded CPU executor).

Same lattice path as ``tensorlbm.suboff_fast_cpu`` (free-stream inlet at x = 0, copy outlet,
free-slip lateral walls, hard voxel solid, full-way bounce-back, momentum-exchange drag) plus

* the classical wall model of :mod:`tensorlbm.wall_model_lbm`: Reichardt wall law inverted at the
  first fluid layer with the *physical* viscosity, mixing-length eddy viscosity from the resolved
  vorticity in a shell around the hull and in the near wake, per-cell relaxation only there (the
  bulk keeps the packed GEMM collision), and the wall stress transmitted through the slip
  (moving-wall) correction of the bounce-back;
* the wall velocity follows a moving average of the first-layer tangential velocity
  (``--uw-ema``): the instantaneous comoving wall is linearly unstable at bulk ``tau`` close to
  1/2 (flat-plate study), the averaged wall is not;
* the hard solid starts at rest (the production uniform field leaves a frozen free-stream
  equilibrium inside the hull);
* friction/pressure split of the drag per wall link and the drag normalised with the CAD wetted
  area ``0.31576 L^2``; with the moving wall the momentum-exchange tangential force is not a
  wall stress, so the wall-law friction ``cd_fric_law`` (first-layer area = number of solid
  links per first-layer cell) and ``cd_law`` = pressure + wall-law friction are reported too.

Model parameters: ``--y-off`` (effective wall location offset, calibrate with
``examples/wallmodel_channel_calibration.py``), ``--wm-every`` (wall-model update interval),
``--y-cap-frac`` (mixing-length cap ``y_cap = frac L``), ``--nu-floor`` (bulk viscosity floor,
``tau_bulk = 0.5 + 3 nu_floor``; ``1e-4`` was not sustainable on the flat plate over six
flow-through times, ``1e-3`` was), ``--no-slip`` (switch the slip correction off: plain
bounce-back with the chord viscosity only).
"""

from __future__ import annotations

import argparse
import json
import math
import multiprocessing
import os
import queue
import sys
import time
from dataclasses import dataclass, field
from multiprocessing import shared_memory

import numpy as np

BASE_MULTS = {"l_over_d_mult": 1.0, "nose_len_mult": 1.0, "stern_len_mult": 1.0}
NBINS = 8
NFPC = 19 + 19 + 3 + 3 + 3 + 2 * NBINS  # per-rank block: mom, corr mom, F_fric, F_pres, F_fric(law), bins


# --------------------------------------------------------------------------- #
# case definition
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class SuboffGrid:
    """Voxel grid of the SUBOFF case in lattice units (the production BigGrid)."""

    L: float
    nz: int
    ny: int
    nx: int
    cx: float
    cy: float
    cz: float

    @property
    def length(self) -> float:
        return float(self.L)

    @classmethod
    def big(cls, L: float) -> SuboffGrid:
        nx, ny = int(round(6.0 * L)), int(round(2.1 * L))
        return cls(L=L, nz=ny, ny=ny, nx=nx, cx=2.0 * L, cy=ny / 2.0, cz=ny / 2.0)

    def slab(self, z0: int, nzl: int) -> SuboffGrid:
        """The same grid seen by slab ``[z0, z0+nzl)``: ``cz`` shifted so every per-cell coordinate is unchanged."""
        return SuboffGrid(
            L=self.L, nz=nzl, ny=self.ny, nx=self.nx, cx=self.cx, cy=self.cy, cz=self.nz / 2.0 - z0
        )


@dataclass
class SuboffWallConfig:
    L: float
    steps: int = 100
    step_offset: int = 0
    re: float = 1.2e7
    u_in: float = 0.06
    rho0: float = 1.0
    mults: dict = field(default_factory=dict)
    P: int = 1
    threads: int = 0
    pin: str = "numa"
    stream: str = "slice"
    warm: int = 0
    log_every: int = 100
    # wall model
    y_off: float = 0.0
    wm_every: int = 10
    y_cap_frac: float = 0.0125
    nut_max: float = 0.05
    nu_floor: float = 1e-3
    shell: float = 4.0
    wake_len: float = 0.25
    wake_slope: float = 0.05
    slip: bool = True
    uw_ema: float = 50.0
    law: str = "reichardt"
    kappa: float = 0.41
    dump_final: str = ""
    init_field: str = ""
    save_state_dir: str = ""
    load_state_dir: str = ""
    fx_file: str = ""
    tag: str = ""

    def __post_init__(self) -> None:
        self.grid = SuboffGrid.big(float(self.L))
        self.shape = (self.grid.nz, self.grid.ny, self.grid.nx)
        self.nu = self.u_in * float(self.L) / self.re  # physical viscosity, lu^2 / step
        self.tau = 0.5 + 3.0 * max(self.nu, self.nu_floor)  # bulk relaxation


# --------------------------------------------------------------------------- #
# process placement (numpy only; torch enters in the workers)
# --------------------------------------------------------------------------- #
def numa_cpus(k: int) -> list[int] | None:
    """CPU ids of NUMA node ``k`` (from sysfs) intersected with the current affinity mask."""
    try:
        s = open("/sys/devices/system/node/node%d/cpulist" % k).read().strip()
    except OSError:
        return None
    cpus: set[int] = set()
    for part in s.split(","):
        if "-" in part:
            a, b = part.split("-")
            cpus.update(range(int(a), int(b) + 1))
        elif part:
            cpus.add(int(part))
    cpus &= os.sched_getaffinity(0)
    return sorted(cpus) or None


# --------------------------------------------------------------------------- #
# worker
# --------------------------------------------------------------------------- #
def _worker(rank, cfg: SuboffWallConfig, barrier, q, names: dict) -> None:
    shms: list = []
    fx_fh = None
    try:
        t_setup = time.perf_counter()
        if cfg.pin == "numa":
            cpus = numa_cpus(rank)
            if cpus:
                os.sched_setaffinity(0, cpus)
        ncpu = len(os.sched_getaffinity(0))
        import torch

        from tensorlbm import gemm_step as gs
        from tensorlbm import wall_model_lbm as wm
        from tensorlbm import wall_model_geom as wg_
        from tensorlbm.autograd_path import InletSpec, OutletSpec, WallSpec

        torch.set_num_threads(cfg.threads)
        nz, ny, nx = cfg.shape
        P = cfg.P
        base, rem = divmod(nz, P)
        nzl = base + (1 if rank < rem else 0)
        z0 = rank * base + min(rank, rem)
        Nl = nzl * ny * nx
        shm_lo = [shared_memory.SharedMemory(name=n) for n in names["lo"]]
        shm_hi = [shared_memory.SharedMemory(name=n) for n in names["hi"]]
        shm_wlo = [shared_memory.SharedMemory(name=n) for n in names["wlo"]]
        shm_whi = [shared_memory.SharedMemory(name=n) for n in names["whi"]]
        shm_fp = shared_memory.SharedMemory(name=names["fp"])
        shm_ref = shared_memory.SharedMemory(name=names["ref"]) if names["ref"] else None
        shms = shm_lo + shm_hi + shm_wlo + shm_whi + [shm_fp] + ([shm_ref] if shm_ref else [])
        lo_np = [np.ndarray((19, ny, nx), dtype=np.float32, buffer=s.buf) for s in shm_lo]
        hi_np = [np.ndarray((19, ny, nx), dtype=np.float32, buffer=s.buf) for s in shm_hi]
        wlo_np = [np.ndarray((5, ny, nx), dtype=np.float32, buffer=s.buf) for s in shm_wlo]
        whi_np = [np.ndarray((5, ny, nx), dtype=np.float32, buffer=s.buf) for s in shm_whi]
        fp_np = np.ndarray((P, NFPC), dtype=np.float32, buffer=shm_fp.buf)
        nxt, prv = (rank + 1) % P, (rank - 1) % P
        hlo_wm = torch.from_numpy(wlo_np[rank])
        hhi_wm = torch.from_numpy(whi_np[rank])

        # ---- geometry (hard solid, wall distance, first layer, links)
        rev = wg_.suboff_revolution(cfg.grid.length)
        wg = wg_.build_wall_geometry_slab(
            cfg.grid.slab(z0, nzl),
            z0,
            rev,
            y_off=cfg.y_off,
            shell_model=cfg.shell,
            wake_len_frac=cfg.wake_len,
            wake_slope=cfg.wake_slope,
        )
        s = wg.solid.to(torch.float32)
        plan = gs.band_plan(s)
        nbb = 0 if plan.empty else int(plan.s_bb.numel())
        n_first, n_mc, n_link = wg.n_first, wg.n_mc, wg.n_link

        # ---- constants (the common GEMM module), state
        ker = gs.kernels(cfg.tau)
        A_eq = torch.as_tensor(gs._equilibrium_matrix_np(), dtype=torch.float32)
        wq = torch.as_tensor(gs.W, dtype=torch.float32)
        inlet = InletSpec(ux=cfg.u_in, rho0=cfg.rho0)
        outlet, walls = OutletSpec(method="copy"), WallSpec(method="free-slip")
        feq_in = gs.equilibrium_plane(cfg.rho0, cfg.u_in, 0.0, 0.0)
        close_z = (rank == 0, rank == P - 1)
        F1 = torch.zeros(29, Nl)
        Fo = torch.zeros(29, Nl)
        fpost = torch.empty(19, nzl, ny, nx)
        F1[:19] = feq_in.reshape(19, 1)
        if not plan.empty:  # solid interior at rest
            feq_rest = gs.equilibrium_plane(cfg.rho0, 0.0, 0.0, 0.0)
            F1[:19].view(19, nzl, ny, nx)[plan.bb4] = plan.w_bb * feq_in + plan.s_bb.unsqueeze(0) * feq_rest
        if cfg.init_field:
            ref_np = np.ndarray((19,) + cfg.shape, dtype=np.float32, buffer=shm_ref.buf)
            F1[:19].view(19, nzl, ny, nx)[:] = torch.from_numpy(ref_np[:, z0 : z0 + nzl].copy())
        cur, oth = F1, Fo
        hlo = torch.from_numpy(lo_np[rank])
        hhi = torch.from_numpy(hi_np[rank])
        # wall-model state
        fluid3 = (~wg.solid).unsqueeze(0)
        a_field = torch.zeros(nzl, ny, nx)
        om_mc = torch.full((n_mc,), 1.0 / cfg.tau)
        wprm = wm.WallParams(
            nu=cfg.nu,
            nu_floor=cfg.nu_floor,
            y_cap=cfg.y_cap_frac * cfg.grid.length,
            nut_max=cfg.nut_max,
            kappa=cfg.kappa,
            slip=cfg.slip,
            u_in=cfg.u_in,
            rho0=cfg.rho0,
        )
        bin_stat = np.zeros((2, NBINS), dtype=np.float32)
        ffl_stat = np.zeros(3, dtype=np.float32)
        own = wg.link_fidx >= 0
        area_cell = torch.bincount(wg.link_fidx[own], minlength=n_first).to(torch.float32)
        x_bow = cfg.grid.cx - cfg.grid.length / 2.0
        xf = (wg.first_flat % nx).to(torch.float32) - x_bow
        fbin = torch.clamp(((xf / cfg.grid.length) * NBINS).long(), 0, NBINS - 1)
        fbin = torch.where((xf >= 0) & (xf < cfg.grid.length), fbin, torch.full_like(fbin, -1))
        q_link = ker.opp[wg.link_dir]
        c_link = ker.c[q_link]
        w_link = wq[q_link]
        m_in, m_prev, m_next = wg.link_in, wg.link_prev, wg.link_next
        wm_stat = {"yplus_mean": float("nan"), "yplus_max": float("nan"), "cf_mean": float("nan")}
        uw_ema = None
        if cfg.load_state_dir:
            state_path = os.path.join(cfg.load_state_dir, "rank%d.npz" % rank)
            with np.load(state_path) as state:
                a_field.copy_(torch.from_numpy(state["a_field"]))
                om_mc = torch.from_numpy(state["om_mc"])
                if state["uw_ema"].size:
                    uw_ema = torch.from_numpy(state["uw_ema"])
        if cfg.init_field:
            rhoJ0 = torch.mm(ker.P, F1[:19])
            rho0v = rhoJ0[0]
            u0 = (rhoJ0[1:4] / rho0v).view(3, nzl, ny, nx)
            f19 = F1[:19].view(19, nzl, ny, nx)
            for d in gs.IN_Z_POS:
                lo_np[nxt][d] = f19[d, nzl - 1].numpy()
            for d in gs.IN_Z_NEG:
                hi_np[prv][d] = f19[d, 0].numpy()
            for dst, zl in ((whi_np[prv], 0), (wlo_np[nxt], nzl - 1)):
                dst[0] = rho0v.view(nzl, ny, nx)[zl].numpy()
                dst[1:4] = u0[:, zl].numpy()
                dst[4] = a_field[zl].numpy()
            barrier.wait()

        def update_wall_model(rho: torch.Tensor, J: torch.Tensor) -> None:
            nonlocal om_mc
            u3 = (J / rho).view(3, nzl, ny, nx) * fluid3
            if P > 1:
                up = torch.cat([hlo_wm[1:4].unsqueeze(1), u3, hhi_wm[1:4].unsqueeze(1)], dim=1)
            else:
                up = torch.cat([u3[:, :1], u3, u3[:, -1:]], dim=1)
            up = torch.cat([up[:, :, :1], up, up[:, :, -1:]], dim=2)
            up = torch.cat([up[..., :1], up, up[..., -1:]], dim=3)
            om = wm.vorticity_magnitude(up)
            del up
            st = wm.wall_model_update(rho, J, om, wg, wprm)
            om_mc = st.om_mc
            a_field.view(-1)[wg.first_flat] = st.a_first
            uf = J[:, wg.first_flat] / rho[wg.first_flat]
            ut = uf - (uf * wg.nrm).sum(dim=0, keepdim=True) * wg.nrm
            tdir = ut * ut.norm(dim=0, keepdim=True).clamp_min(1e-12).reciprocal()
            ffl_stat[:] = (st.tau_w * area_cell * tdir).sum(dim=1).numpy()
            wm_stat["yplus_mean"] = float(st.yplus.mean())
            wm_stat["yplus_max"] = float(st.yplus.max())
            wm_stat["cf_mean"] = float(st.tau_w.mean() / (0.5 * cfg.rho0 * cfg.u_in**2))
            bs = torch.zeros(NBINS)
            bc = torch.zeros(NBINS)
            valid = fbin >= 0
            if bool(valid.any()):
                bs = torch.bincount(fbin[valid], weights=st.tau_w[valid], minlength=NBINS)
                bc = torch.bincount(fbin[valid], minlength=NBINS).to(torch.float32)
            bin_stat[0] = bs.numpy()
            bin_stat[1] = bc.numpy()

        def step(k: int):
            nonlocal cur, oth, uw_ema
            F = cur
            f2, rhoJ, K = F[:19], F[19:23], F[23:29]
            torch.mm(ker.P, f2, out=rhoJ)
            rho, J = rhoJ[0], rhoJ[1:4]
            for i, (a, b) in enumerate(gs.K_PAIRS):  # K_ij = J_i J_j / rho
                torch.mul(J[a], J[b], out=K[i])
                K[i].div_(rho)
            if n_mc and (k + cfg.step_offset) % cfg.wm_every == 0:
                update_wall_model(rho, J)
            fp = torch.mm(ker.M, F, out=fpost.view(19, -1)).view(19, nzl, ny, nx)
            if n_mc:  # per-cell relaxation on the model cells only (bulk GEMM result overwritten)
                fm = f2[:, wg.mc_flat]
                fpm = fp.view(19, -1)
                fpm[:, wg.mc_flat] = fm + om_mc * (torch.mm(A_eq, F[19:29, wg.mc_flat]) - fm)
            if not plan.empty:  # NoDynamics on the solid, band box only
                gs.soft_mix_into(fp, f2.view(19, nzl, ny, nx), plan)
            for d in gs.IN_Z_POS:  # halo send: the periodic wrap pieces
                lo_np[nxt][d] = fp[d, nzl - 1].numpy()
            for d in gs.IN_Z_NEG:
                hi_np[prv][d] = fp[d, 0].numpy()
            if P > 1:  # wall-model planes [rho, u, a] of the two boundary planes
                rho3 = rho.view(nzl, ny, nx)
                u3 = (J / rho).view(3, nzl, ny, nx)
                a3 = a_field
                for dst, zl in ((whi_np[prv], 0), (wlo_np[nxt], nzl - 1)):
                    dst[0] = rho3[zl].numpy()
                    dst[1:4] = u3[:, zl].numpy()
                    dst[4] = a3[zl].numpy()
            barrier.wait()
            out = oth[:19].view(19, nzl, ny, nx)
            gs.stream_into(out, fp, hlo, hhi, mode=cfg.stream)
            gs.apply_boundaries_(out, inlet=inlet, outlet=outlet, walls=walls, k=ker, close_z=close_z)
            # ---- probe force (post-stream / post-BC / pre-bounce-back), slip-corrected bounce-back
            cmom = None
            Ff = Fn = None
            if not plan.empty:
                mom = gs.band_momentum(out, plan)
                if n_link:
                    rho_l = torch.empty(n_link)
                    u_l = torch.empty(3, n_link)
                    a_l = torch.zeros(n_link)
                    fl = wg.link_fluid[m_in]
                    rho_l[m_in] = rho[fl]
                    u_l[:, m_in] = J[:, fl] / rho[fl]
                    a_l[m_in] = a_field.reshape(-1)[fl]
                    if P > 1:
                        if bool(m_prev.any()):
                            pl = wg.link_plane[m_prev]
                            rp = hlo_wm[0].reshape(-1)[pl]
                            rho_l[m_prev] = rp
                            u_l[:, m_prev] = hlo_wm[1:4].reshape(3, -1)[:, pl] / rp
                            a_l[m_prev] = hlo_wm[4].reshape(-1)[pl]
                        if bool(m_next.any()):
                            pl = wg.link_plane[m_next]
                            rp = hhi_wm[0].reshape(-1)[pl]
                            rho_l[m_next] = rp
                            u_l[:, m_next] = hhi_wm[1:4].reshape(3, -1)[:, pl] / rp
                            a_l[m_next] = hhi_wm[4].reshape(-1)[pl]
                    if cfg.slip:
                        ut_l = u_l - (u_l * wg.link_n).sum(dim=0, keepdim=True) * wg.link_n
                        if cfg.uw_ema > 0.0:
                            # the instantaneous comoving wall is linearly unstable: the wall
                            # follows a moving average of the first-layer tangential velocity
                            if uw_ema is None:
                                uw_ema = ut_l.clone()
                            else:
                                uw_ema += (ut_l - uw_ema) * (1.0 / cfg.uw_ema)
                            ut_l = uw_ema
                        uw = wm.slip_velocity(ut_l, wg.link_n, a_l)
                    else:
                        uw = torch.zeros_like(u_l)
                    corr = wm.bounce_correction(rho_l, uw, c_link, w_link)
                    p = out[plan.bb4]
                    corr_bb = torch.zeros(19, nbb)
                    corr_bb[wg.link_dir, wg.link_cell] = corr
                    cmom = (corr_bb * plan.s_bb.reshape(1, -1)).sum(dim=1)
                    p_q = p.reshape(19, -1)[q_link, wg.link_cell]
                    F_link = ((2.0 * p_q - corr)[:, None] * c_link).T  # (3, n_link) force on the body
                    Fn_link = (F_link * wg.link_n).sum(dim=0, keepdim=True) * wg.link_n
                    Ff = (F_link - Fn_link).sum(dim=1)
                    Fn = Fn_link.sum(dim=1)
                    out[plan.bb4] = (
                        plan.w_bb * p + plan.s_bb.unsqueeze(0) * (p[ker.opp] - corr_bb.view_as(p))
                    )
                else:
                    gs.soft_bounce_into(out, out, plan, ker.opp)
            else:
                mom = torch.zeros(19)
            fp_np[rank, 0:19] = mom.numpy()
            fp_np[rank, 19:38] = cmom.numpy() if cmom is not None else 0.0
            fp_np[rank, 38:41] = Ff.numpy() if Ff is not None else 0.0
            fp_np[rank, 41:44] = Fn.numpy() if Fn is not None else 0.0
            fp_np[rank, 44:47] = ffl_stat
            fp_np[rank, 47:] = bin_stat.reshape(-1)
            barrier.wait()
            tot = fp_np.sum(axis=0)
            f3 = np.asarray((2.0 * tot[0:19] + tot[19:38]) @ ker.c.numpy(), dtype=np.float64)
            cur, oth = oth, cur
            return f3, tot[38:41], tot[41:44], tot[44:47], tot[47 : 47 + NBINS], tot[47 + NBINS :]

        for k in range(cfg.warm):
            step(k)
        hist = []
        fx_fh = open(cfg.fx_file, "w") if (rank == 0 and cfg.fx_file) else None
        if fx_fh:
            fx_fh.write("# step fx fy fz ffx ffy ffz fpx fpy fpz\n")
        t0 = time.perf_counter()
        tmin = float("inf")
        for k in range(cfg.steps):
            t1 = time.perf_counter()
            f3, Ff, Fn, ffl, bs, bc = step(k + cfg.warm)
            tmin = min(tmin, time.perf_counter() - t1)
            if rank == 0 and ((k + 1) % cfg.log_every == 0 or k == 0 or k == cfg.steps - 1):
                hist.append((k + 1, f3, Ff, Fn, ffl, bs, bc))
                print(
                    "FX step=%d fx=%.6e fy=%.6e fz=%.6e ffx=%.6e fpx=%.6e fflx=%.6e yplus=%.0f/%.0f cf=%.4f"
                    % (
                        k + 1,
                        f3[0],
                        f3[1],
                        f3[2],
                        Ff[0],
                        Fn[0],
                        float(ffl[0]),
                        wm_stat["yplus_mean"],
                        wm_stat["yplus_max"],
                        wm_stat["cf_mean"],
                    ),
                    flush=True,
                )
                if fx_fh:
                    fx_fh.write(
                        ("%d " + "%.7e " * 9 + "\n") % (k + 1, *f3, *Ff, *Fn)
                    )
                    fx_fh.flush()
        ms = (time.perf_counter() - t0) / max(1, cfg.steps) * 1000.0
        finite = bool(torch.isfinite(cur[:19]).all())
        if shm_ref is not None:
            ref = np.ndarray((19,) + cfg.shape, dtype=np.float32, buffer=shm_ref.buf)
            barrier.wait()
            ref[:, z0 : z0 + nzl] = cur[:19].view(19, nzl, ny, nx).numpy()
            barrier.wait()
        if cfg.save_state_dir:
            os.makedirs(cfg.save_state_dir, exist_ok=True)
            np.savez(
                os.path.join(cfg.save_state_dir, "rank%d.npz" % rank),
                a_field=a_field.cpu().numpy(),
                om_mc=om_mc.cpu().numpy(),
                uw_ema=uw_ema.cpu().numpy() if uw_ema is not None else np.empty(0, dtype=np.float32),
            )
        q.put(
            (
                rank,
                ms,
                tmin * 1000.0,
                torch.get_num_threads(),
                ncpu,
                nzl,
                z0,
                time.perf_counter() - t_setup,
                nbb,
                finite,
                str(torch.__version__),
                rev.area,
                hist if rank == 0 else None,
                n_first,
                n_mc,
                n_link,
                dict(wm_stat),
            )
        )
    except Exception as e:  # noqa: BLE001 - the parent reports the first failure verbatim
        import traceback

        q.put(
            (
                rank,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                "%s: %s | %s" % (type(e).__name__, str(e)[-300:], traceback.format_exc()[-600:]),
            )
        )
    finally:
        if fx_fh:
            fx_fh.close()
        for s_ in shms:
            s_.close()


# --------------------------------------------------------------------------- #
# driver (never imports torch)
# --------------------------------------------------------------------------- #
def run_suboff_wallmodel(cfg: SuboffWallConfig) -> dict:
    """Run the case; returns the summary record (``error`` key set if a worker failed)."""
    assert 1 <= cfg.P <= cfg.shape[0], "P must be in 1..nz"
    if cfg.threads:
        nthreads = cfg.threads
    elif cfg.pin == "numa" and numa_cpus(0):
        nthreads = max(1, len(numa_cpus(0)) - 2)
    else:
        nthreads = max(1, len(os.sched_getaffinity(0)) // cfg.P)
    cfg.threads = nthreads
    os.environ["OMP_NUM_THREADS"] = str(nthreads)
    os.environ["OPENBLAS_NUM_THREADS"] = str(nthreads)
    os.environ["MKL_NUM_THREADS"] = str(nthreads)
    nz, ny, nx = cfg.shape
    P = cfg.P
    ncell = nz * ny * nx
    t_all = time.perf_counter()
    shm_ref = (
        shared_memory.SharedMemory(create=True, size=19 * ncell * 4)
        if (cfg.dump_final or cfg.init_field)
        else None
    )
    if shm_ref is not None and cfg.init_field:
        initial = np.load(cfg.init_field, mmap_mode="r")
        if initial.shape != (19,) + cfg.shape or initial.dtype != np.float32:
            raise ValueError("init_field must be a float32 array with shape (19, nz, ny, nx)")
        np.ndarray((19,) + cfg.shape, dtype=np.float32, buffer=shm_ref.buf)[:] = initial
    shm_lo = [shared_memory.SharedMemory(create=True, size=19 * ny * nx * 4) for _ in range(P)]
    shm_hi = [shared_memory.SharedMemory(create=True, size=19 * ny * nx * 4) for _ in range(P)]
    shm_wlo = [shared_memory.SharedMemory(create=True, size=5 * ny * nx * 4) for _ in range(P)]
    shm_whi = [shared_memory.SharedMemory(create=True, size=5 * ny * nx * 4) for _ in range(P)]
    shm_fp = shared_memory.SharedMemory(create=True, size=P * NFPC * 4)
    names = {
        "lo": [s.name for s in shm_lo],
        "hi": [s.name for s in shm_hi],
        "wlo": [s.name for s in shm_wlo],
        "whi": [s.name for s in shm_whi],
        "fp": shm_fp.name,
        "ref": shm_ref.name if shm_ref else "",
    }
    ctx = multiprocessing.get_context("spawn")
    barrier, q = ctx.Barrier(P), ctx.Queue()
    procs = [ctx.Process(target=_worker, args=(r, cfg, barrier, q, names)) for r in range(P)]
    try:
        for p in procs:
            p.start()
        res, dead = [], ""
        while len(res) < P and not dead:
            for r, p in enumerate(procs):
                if p.exitcode not in (None, 0):
                    dead = "rank %d exited with code %s" % (r, p.exitcode)
                    break
            if dead:
                break
            try:
                res.append(q.get(timeout=2.0))
            except queue.Empty:
                continue
    finally:
        for p in procs:
            if p.is_alive():
                p.terminate()
        for p in procs:
            p.join()
    dumps = {}
    if shm_ref is not None and cfg.dump_final:
        dumps["final"] = np.ndarray((19,) + cfg.shape, dtype=np.float32, buffer=shm_ref.buf).copy()
    for s_ in shm_lo + shm_hi + shm_wlo + shm_whi + [shm_fp] + ([shm_ref] if shm_ref else []):
        s_.close()
        s_.unlink()
    errs = [r for r in res if r[1] is None]
    if errs:
        return {"tag": cfg.tag, "error": errs[0][17][:600], "nerr": len(errs)}
    if dead or len(res) < P:
        return {
            "tag": cfg.tag,
            "error": dead or "only %d of %d ranks reported" % (len(res), P),
            "nerr": P - len(res),
        }
    ms = max(r[1] for r in res)
    hist = next(r[12] for r in res if r[0] == 0) or []
    tail = hist[-max(1, len(hist) // 10) :]
    area = float(res[0][11])
    qdyn = 0.5 * cfg.rho0 * cfg.u_in**2 * area

    def mean(vals, comp):
        return float(np.mean([h[comp][0] for h in tail])) if tail else None

    fxm, ffxm, fpxm = mean(tail, 1), mean(tail, 2), mean(tail, 3)
    fflm = mean(tail, 4)
    bs = np.mean([h[5] for h in tail], axis=0) if tail else np.zeros(NBINS)
    bc = np.mean([h[6] for h in tail], axis=0) if tail else np.zeros(NBINS)
    cf_bins = [float(bs[i] / bc[i] / (0.5 * cfg.rho0 * cfg.u_in**2)) if bc[i] > 0 else None for i in range(NBINS)]
    wms = [r[16] for r in res if r[16]["cf_mean"] == r[16]["cf_mean"]]
    rec = {
        "tag": cfg.tag,
        "L": cfg.L,
        "grid": [nz, ny, nx],
        "n_cells": ncell,
        "P": P,
        "pin": cfg.pin,
        "init": "rest",
        "threads": sorted({r[3] for r in res}),
        "cpus": sorted({r[4] for r in res}),
        "nzl": sorted({r[5] for r in res}),
        "re": cfg.re,
        "u_in": cfg.u_in,
        "nu": cfg.nu,
        "nu_floor": cfg.nu_floor,
        "tau_bulk": round(cfg.tau, 6),
        "y_off": cfg.y_off,
        "wm_every": cfg.wm_every,
        "y_cap": round(cfg.y_cap_frac * cfg.L, 4),
        "slip": cfg.slip,
        "uw_ema": cfg.uw_ema,
        "steps": cfg.steps,
        "step_offset": cfg.step_offset,
        "init_field": cfg.init_field,
        "save_state_dir": cfg.save_state_dir,
        "load_state_dir": cfg.load_state_dir,
        "ms_per_step": round(ms, 3),
        "ms_min": round(min(r[2] for r in res), 3),
        "mlups": round(ncell / ms / 1000.0, 3),
        "setup_s_max": round(max(r[7] for r in res), 1),
        "n_first": max(r[13] for r in res),
        "n_mc_max": max(r[14] for r in res),
        "n_link_max": max(r[15] for r in res),
        "finite": all(r[9] for r in res),
        "torch": res[0][10],
        "area": round(area, 2),
        "fx_mean_tail": fxm,
        "fx_min_tail": min(h[1][0] for h in tail) if tail else None,
        "fx_max_tail": max(h[1][0] for h in tail) if tail else None,
        "cd": (fxm / qdyn) if fxm is not None else None,
        "cd_fric": (ffxm / qdyn) if ffxm is not None else None,
        "cd_pres": (fpxm / qdyn) if fpxm is not None else None,
        "cd_fric_law": (fflm / qdyn) if fflm is not None else None,
        "cd_law": ((fpxm + fflm) / qdyn) if (fflm is not None and fpxm is not None) else None,
        "cf_bins": cf_bins,
        "yplus_mean": float(np.mean([w["yplus_mean"] for w in wms])) if wms else None,
        "yplus_max": float(np.max([w["yplus_max"] for w in wms])) if wms else None,
        "wall_s": round(time.perf_counter() - t_all, 1),
    }
    rec.update({k: v for k, v in dumps.items() if v is not None})
    return rec


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--L", type=float, required=True, help="hull length in lattice units (nx=6L, ny=nz=2.1L)")
    ap.add_argument("--re", type=float, default=1.2e7)
    ap.add_argument("--u-in", type=float, default=0.06)
    ap.add_argument("--rho0", type=float, default=1.0)
    ap.add_argument("--P", type=int, default=1, help="processes (z slabs)")
    ap.add_argument("--threads", type=int, default=0, help="torch threads per rank (0 = one NUMA node)")
    ap.add_argument("--pin", default="numa", choices=["numa", "none"])
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--step-offset", type=int, default=0, help="global step index for wall-model update cadence")
    ap.add_argument("--warm", type=int, default=0)
    ap.add_argument("--log-every", type=int, default=100)
    ap.add_argument("--stream", default="slice", choices=["slice", "roll"])
    ap.add_argument("--y-off", type=float, default=0.0, help="effective wall location offset (lu)")
    ap.add_argument("--wm-every", type=int, default=10, help="wall-model update interval (steps)")
    ap.add_argument("--y-cap-frac", type=float, default=0.0125, help="mixing-length cap y_cap = frac * L")
    ap.add_argument("--nut-max", type=float, default=0.05, help="eddy viscosity cap (lu^2/step)")
    ap.add_argument("--nu-floor", type=float, default=1e-3, help="bulk viscosity floor (tau_bulk = 0.5 + 3 nu)")
    ap.add_argument("--shell", type=float, default=4.0, help="model shell thickness around the hull (lu)")
    ap.add_argument("--wake-len", type=float, default=0.25, help="near-wake tube length (fraction of L)")
    ap.add_argument("--wake-slope", type=float, default=0.05, help="near-wake tube half-width growth")
    ap.add_argument("--no-slip", action="store_true", help="switch the slip correction off")
    ap.add_argument("--uw-ema", type=float, default=50.0, help="moving-average window of the wall velocity (steps; 0 = instantaneous)")
    ap.add_argument("--dump-final", default="", help="save the final (19, nz, ny, nx) field here (.npy)")
    ap.add_argument("--init-field", default="", help="restart from a float32 (19, nz, ny, nx) field here (.npy)")
    ap.add_argument("--save-state-dir", default="", help="save per-rank wall-model state for exact restart")
    ap.add_argument("--load-state-dir", default="", help="load per-rank wall-model state for exact restart")
    ap.add_argument("--fx-file", default="", help="write the drag history here")
    ap.add_argument("--tag", default="")
    a = ap.parse_args(argv)
    cfg = SuboffWallConfig(
        L=a.L,
        re=a.re,
        u_in=a.u_in,
        rho0=a.rho0,
        P=a.P,
        threads=a.threads,
        pin=a.pin,
        stream=a.stream,
        steps=a.steps,
        step_offset=a.step_offset,
        warm=a.warm,
        log_every=a.log_every,
        y_off=a.y_off,
        wm_every=a.wm_every,
        y_cap_frac=a.y_cap_frac,
        nut_max=a.nut_max,
        nu_floor=a.nu_floor,
        shell=a.shell,
        wake_len=a.wake_len,
        wake_slope=a.wake_slope,
        slip=not a.no_slip,
        uw_ema=a.uw_ema,
        dump_final=a.dump_final,
        init_field=a.init_field,
        save_state_dir=a.save_state_dir,
        load_state_dir=a.load_state_dir,
        fx_file=a.fx_file,
        tag=a.tag,
    )
    rec = run_suboff_wallmodel(cfg)
    if "error" in rec:
        print("SRES " + json.dumps(rec), flush=True)
        print("SDONE", flush=True)
        return 1
    if "final" in rec:
        np.save(cfg.dump_final, rec.pop("final"))
    print("SRES " + json.dumps(rec), flush=True)
    print("SDONE", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
