"""B1: Laplace 定律与收敛性（接口厚度/半径扫描）; B2: 静水平衡与寄生流"""
import sys, json, numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, '/home/user/Doubao/chats/38459917648908034')
from cylinder_entry_mh import ModelH

def laplace(R, eta, NX=None, NY=None, steps=400, sig=0.02, dt=0.02):
    NX = NX or int(6*R+40); NY = NY or NX
    s = ModelH(nx=NX, ny=NY, radius=0., depth=2*NY, y_start=1e6, rho_l=1.0, rho_g=1.0,
               mu_l=0.1, mu_g=0.1, sigma=sig, eta=eta, mobility=0.05, g_acc=0.0, dt=dt)
    cx, cy = NX/2.0, NY/2.0
    s.phi = np.tanh((np.hypot(s.X-cx, s.Y-cy)-R)/s.eta)
    s.p[:] = 0.0
    for k in range(steps):
        s.step()
    r = np.hypot(s.X-cx, s.Y-cy)
    pin = s.p[r < R-3*eta-1].mean(); pout = s.p[r > R+3*eta+2].mean()
    um = np.abs(s.ux).max()+np.abs(s.uy).max()
    return abs(pin-pout), sig/R, um

rows = []
print("R   eta  Δp/(σ/R)  |u|max", flush=True)
for R, eta in [(16,4),(16,3),(16,2),(8,3),(32,3)]:
    dp, ref, um = laplace(R, eta)
    rows.append(dict(R=R, eta=eta, ratio=dp/ref, um=float(um)))
    print("%3d %2d   %.4f   %.2e" % (R, eta, dp/ref, um), flush=True)
json.dump(rows, open("mh_results/bench_laplace.json","w"), indent=1)

fig, ax = plt.subplots(1,2, figsize=(9,3.6))
e = [r for r in rows if r["R"]==16]
ax[0].plot([r["eta"] for r in e], [r["ratio"] for r in e], 'o-')
ax[0].axhline(1.0, ls='--', c='k', lw=.8)
ax[0].set_xlabel("interface thickness η"); ax[0].set_ylabel("Δp/(σ/R)"); ax[0].grid(alpha=.3)
ax[0].set_title("fixed R=16")
rr = [r for r in rows if r["eta"]==3]
ax[1].plot([1/r["R"] for r in rr], [r["ratio"] for r in rr], 's-', label='η=3')
ax[1].axhline(1.0, ls='--', c='k', lw=.8)
ax[1].set_xlabel("1/R"); ax[1].set_ylabel("Δp/(σ/R)"); ax[1].grid(alpha=.3); ax[1].legend(fontsize=8)
ax[1].set_title("fixed η=3")
plt.tight_layout(); plt.savefig("mh_results/bench_laplace.png", dpi=140)

# B2 静水平衡
print("\n--- B2 静水平衡/寄生流 ---", flush=True)
NX, NY = 80, 160
s = ModelH(nx=NX, ny=NY, radius=0., depth=2*NY, y_start=1e6, rho_l=1.0, rho_g=0.5,
           mu_l=0.05, mu_g=0.025, sigma=0.02, eta=3.0, mobility=0.02, g_acc=1e-3, dt=0.05)
s.phi = np.full((NY,NX), 1.0); s.phi[:30,:] = -1.0
s.phi[27:33,:] = np.tanh((s.Y[27:33,:]-30.0)/s.eta)
s.enable_gas_eos()
s.p = s.pg0 + 1.0*1e-3*(NY - s.Y)
rec = []
for k in range(1, 1201):
    s.step()
    if k % 200 == 0:
        u = np.sqrt(s.ux**2 + s.uy**2)
        rec.append(dict(k=k, umax=float(u.max()), u_rms=float(np.sqrt((u**2).mean()))))
        print("k=%4d |u|max=%.2e |u|rms=%.2e Vgas=%.2f" % (k, u.max(), np.sqrt((u**2).mean()),
              float(np.clip((1-s.phi)*.5,0,1).sum())), flush=True)
json.dump(rec, open("mh_results/bench_hydro.json","w"), indent=1)
print("done")
