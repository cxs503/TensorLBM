"""独立验证：三个能用物理量对上的测试，全部打印原始数字。
   1) 静止液滴 Laplace 压差  -> 必须给出 dP/(sigma/R) ~ 1
   2) 空气中自由落体加速度    -> 必须给出 a/((1-rhog/rhos)g) ~ 1
   3) 静止液面                -> 液量漂移必须 ~0
   跑法: python3 verify_mh.py
"""
import numpy as np, sys
from mh_run import build, hydrostatic

def test_laplace(R=12, sig=0.01):
    nx = ny = 64
    s = build(1, sigma=sig, dt=0.05, rho_g=0.1); s.R = 0
    s.nx = nx; s.ny = ny
    import cylinder_entry_mh as M
    s = M.ModelH(nx=nx, ny=ny, radius=R, depth=ny/2, y_start=ny/2,
                 rho_l=1.0, rho_g=0.1, mu_l=0.1, mu_g=0.05, sigma=sig, eta=3.0,
                 mobility=0.02, rho_solid=1e6, g_acc=0.0, v0=0.0, dt=0.05,
                 pen=1.0, verbose=False)
    # 用解析 tanh 平衡剖面初始化（xi0 = eta*sqrt(2)）。
    # 上一步用 0/1 阶跃初始化时，界面不是平衡解，CH 松弛过程中压力一直在掉，
    # dP/(sigma/R) 从 24 一路衰到 15 还没停 —— 那是初始化的问题，不是模型错。
    r = np.hypot(s.X - s.cx, s.Y - s.cy)
    s.phi[:] = -np.tanh((r - R) / (3.0 * np.sqrt(2.0)))
    s.p = np.zeros((ny, nx))
    out = []
    for k in range(1, 3001):
        s.step()
        if k % 500 == 0:
            inside = s.phi > 0.9
            outside = s.phi < -0.9
            dp = s.p[inside].mean() - s.p[outside].mean()
            out.append((k, dp, dp / (sig / R)))
            print("  Laplace k=%4d  dP=%+.6e  dP/(sigma/R)=%+.4f  umax=%.1e"
                  % (k, dp, dp / (sig / R), np.abs(s.ux).max()), flush=True)
    return out

def test_freefall(rs=3.0, rhog=0.5, steps=3000):
    s = build(1, sigma=0.02, dt=0.05, rho_g=rhog, nu_g=0.02)
    s.pen = 1.0; s.sharp_body = True; s.rho_solid = rs; s.fsmooth = True
    s.cy = 82.0; s._refresh_body(); s.p = hydrostatic(s); s.phi0 = s.liquid_volume()
    g = s.g_acc; a_th = (1 - rhog / rs) * g
    print("  理论加速度 (1-rhog/rs)g = %.4e" % a_th, flush=True)
    for k in range(1, steps + 1):
        s.step()
        if k % 600 == 0:
            print("  freefall k=%4d t=%6.1f cy=%.4f vy=%+.6e  a_meas=vy/t=%+.4e  a/a_th=%+.3f  Fy=%+.4f"
                  % (k, k*0.05, s.cy, s.vy, s.vy/(k*0.05), (s.vy/(k*0.05))/a_th, s.fy), flush=True)

def test_static():
    s = build(1, sigma=0.02, dt=0.05, rho_g=0.5); s.pen = 1.0
    s.cy = 95.0; s._refresh_body(); s.p = hydrostatic(s); s.phi0 = s.liquid_volume()
    for k in range(1, 2001):
        s.step()
    print("  静止液面 2000 步: |u|max=%.2e  液量漂移=%+.5f%%"
          % (np.abs(s.ux).max(), s.mass_drift()), flush=True)

if __name__ == "__main__":
    print("=== 1) 静止液滴 Laplace ===", flush=True); test_laplace()
    print("=== 2) 空气中自由落体 ===", flush=True); test_freefall()
    print("=== 3) 静止液面 ===", flush=True); test_static()
