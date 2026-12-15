"""闭合深度/闭合时间 benchmark：python3 mh_entry_closure.py <V0> <tag> [maxsteps]
   文献基准（Fr_m = U^2/(g d) 口径）：
     深封闭闭合深度   h_p/d_e = 0.623 Fr_m^(1/2)          (arXiv:2510.27622 式 4.7)
     深封闭闭合时间   t_p = beta*sqrt(d/(2g)), beta=2.03   (Duclaux 2007 / JFM 2019)
     准静态封闭       h_p/d ≈ 1,  h_p/d = -0.253 log10 Bo + 1.15
   这里测 h_p（闭合点距静水面的深度）与 t_p（闭合时刻）。
"""
import numpy as np, os, json, time, sys
from scipy import ndimage as ndi
from mh_run import build, hydrostatic

V0 = float(sys.argv[1]); TAG = sys.argv[2]
MAXST = int(sys.argv[3]) if len(sys.argv) > 3 else 12000
NUL, SIG, RHOG = 0.004, 0.008, 0.5
OUT = os.path.join("mh_results", TAG); os.makedirs(OUT, exist_ok=True)

s = build(1, sigma=SIG, dt=0.05, rho_g=RHOG, nu_g=NUL, eta=4.0, mu_l=NUL, rows=110)
s.pen = 1.0; s.sharp_body = True; s.rho_solid = 3.0; s.fsmooth = True
D = 2 * s.R; YSUR = s.depth                      # 静水面高度
s.cy = YSUR + s.R + 4.0; s._refresh_body()
s.vy = -V0; s.p = hydrostatic(s); s.phi0 = s.liquid_volume()
s.enable_gas_eos(); s.eos_couple = True; s.gf_dirichlet = True
s.solid_bc = 1; s.no_prepcorr = True; s.gas_relax = 0.3
s.phi_fix = True; s.phi_fix_mode = "normal"
Fr = V0 * V0 / (s.g_acc * D); We = V0 * V0 * D / SIG; Bo = We / Fr
print("V0=%.2f D=%.0f nu=%.3f sigma=%.3f g=%.1e | Fr_m=%.2f We=%.1f Bo=%.1f" % (V0, D, NUL, SIG, s.g_acc, Fr, We, Bo), flush=True)
print("预测: h_p/d=0.623*sqrt(Fr)=%.2f -> h_p=%.1f 格 ; t_p=2.03*sqrt(d/2g)=%.0f" %
      (0.623 * np.sqrt(Fr), 0.623 * np.sqrt(Fr) * D, 2.03 * np.sqrt(D / (2 * s.g_acc))), flush=True)

rec = []; t0 = time.time(); closed = None; tclose = None
for k in range(1, MAXST + 1):
    s.step()
    if k % 25: continue
    fg = np.clip((1 - s.phi) * 0.5, 0, 1)
    lab, nl = ndi.label(fg > 0.5)
    det = []
    for i in range(1, nl + 1):
        m = lab == i
        if m.sum() < 12 or m[-3:, :].any(): continue
        ys = np.nonzero(m)[0]
        det.append((float(fg[m].sum()), float(ys.max()), float(s.pg[m].mean())))
    r = dict(t=round(k * s.dt, 1), cy=round(s.cy, 2), vy=round(s.vy, 4), n=len(det))
    if det:
        det.sort()
        Vg, ytop, pp = max(det, key=lambda q: q[0])
        r.update(Vp=round(Vg, 1), hp=round(YSUR - ytop, 1), pp=round(pp, 6),
                 pp0=round(pp / s.pg0, 3), Mg=round(float(s.mg.sum()), 2),
                 drift=round(s.mass_drift(), 4))
        if closed is None:
            closed = r; tclose = k
            print(">>> 闭合 t=%.1f cy=%.2f h_p=%.1f 格 (%.2f d) V=%.1f p=%.3f p0" %
                  (r['t'], r['cy'], r['hp'], r['hp'] / D, r['Vp'], r['pp0']), flush=True)
    rec.append(r)
    print("t=%6.1f cy=%7.2f vy=%+.4f n=%d %s" % (r['t'], r['cy'], r['vy'], r['n'],
          "" if 'Vp' not in r else "h_p=%.1f V=%.1f p=%.3f p0" % (r['hp'], r['Vp'], r['pp0'])), flush=True)
    if closed is not None and (k - tclose) * s.dt >= 150:
        print(">>> 闭合后 150 时间单位，停止", flush=True); break
json.dump(dict(V0=V0, Fr=Fr, We=We, Bo=Bo, D=D, rec=rec,
               hp_pred=0.623 * np.sqrt(Fr) * D, tp_pred=2.03 * np.sqrt(D / (2 * s.g_acc))),
          open(os.path.join(OUT, 'closure.json'), 'w'), indent=1)
print("done %.0fs" % (time.time() - t0))
