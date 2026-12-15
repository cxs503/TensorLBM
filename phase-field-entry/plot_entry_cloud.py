import numpy as np, json
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from scipy import ndimage as ndi
D = np.load('mh_results/entry_cloud2/fields.npz')
F, R, P, T = D['F'], D['R'], D['P'], D['T']
rec = json.load(open('mh_results/entry_cloud2/events.json'))
pg0 = 0.0833333
def pockets(fg):
    lab, n = ndi.label(fg > 0.6)
    out = []
    ny = fg.shape[0]
    for i in range(1, n + 1):
        m = lab == i
        s = int(m.sum())
        if s < 20: continue
        if m[-1, :].any() or m[-2, :].any():   # 连着顶部大气
            continue
        ys, xs = np.nonzero(m)
        out.append((s, m))
    return out
print("t     cy     vy      Fy     Vpocket  p_pocket  p/pg0  Vg_total  pM")
for k, tt in enumerate(T):
    fg = np.clip((1 - F[k]) * 0.5, 0, 1)
    pk = pockets(fg)
    rr = [r for r in rec if abs(r['t'] - tt) < 1e-6]
    r = rr[0] if rr else {}
    s = ", ".join("V=%d p=%.5f (%.3f)" % (a, P[k][m].mean(), P[k][m].mean()/pg0) for a, m in pk) or "-"
    print("%5.0f %6.2f %+.4f %+.4f  %s  Vg=%.0f pM=%.5f" % (tt, r.get('cy', np.nan), r.get('vy', np.nan),
          r.get('Fy', np.nan), s, fg.sum(), r.get('pM', np.nan)))
# ---- 云图 ----
n = len(T)
fig, axs = plt.subplots(3, n, figsize=(1.9 * n, 8.0))
rows = [(F, 'RdBu_r', 'phi', -1, 1), (R, 'viridis', 'rho_g', None, None), (P * 1e3, 'magma', 'p_g x1e3', None, None)]
for j in range(n):
    for i, (arr, cm, nm, vmn, vmx) in enumerate(rows):
        ax = axs[i, j]
        im = ax.imshow(arr[j], origin='lower', cmap=cm, vmin=vmn, vmax=vmx)
        ax.set_xticks([]); ax.set_yticks([])
        if i == 0: ax.set_title('t=%.0f' % T[j], fontsize=9)
        if j == n - 1: plt.colorbar(im, ax=ax, fraction=0.05, pad=0.02).ax.tick_params(labelsize=6)
        ax.axhline(70, color='w', lw=0.3, ls=':')
    axs[0, j].set_ylabel('phi' if j == 0 else '')
axs[0, 0].set_ylabel('phi', fontsize=9); axs[1, 0].set_ylabel('rho_g', fontsize=9); axs[2, 0].set_ylabel('p_g', fontsize=9)
plt.tight_layout(); plt.savefig('mh_results/entry_cloud2/cloud.png', dpi=150); plt.close()
# ---- 曲线 ----
tt = np.array([r['t'] for r in rec])
fig, axs = plt.subplots(1, 3, figsize=(12.5, 3.2))
axs[0].plot(tt, [r['cy'] for r in rec], 'o-', ms=3); axs[0].axhline(70, ls=':', c='k')
axs[0].set_xlabel('t'); axs[0].set_ylabel('cy'); axs[0].set_title('body centre (surface at 70)')
axs[1].plot(tt, [r['vy'] for r in rec], 'o-', ms=3, c='C0')
ax1 = axs[1].twinx(); ax1.plot(tt, [r['Fy'] for r in rec], 's--', ms=3, c='r')
axs[1].set_xlabel('t'); axs[1].set_ylabel('vy', color='C0'); ax1.set_ylabel('Fy', color='r')
axs[1].set_title('vy (left) / Fy (right)')
axs[2].plot(tt, [r['npocket'] for r in rec], 'o-', ms=3, c='m', label='n pocket')
ax2 = axs[2].twinx(); ax2.plot(tt, [r['Mg'] for r in rec], 's--', ms=3, c='g', label='Mg')
axs[2].set_xlabel('t'); axs[2].set_ylabel('n pocket', color='m'); ax2.set_ylabel('Mg', color='g')
axs[2].set_ylim(-0.2, max(2, max(r['npocket'] for r in rec) + 0.5))
axs[2].set_title('pockets / gas mass')
plt.tight_layout(); plt.savefig('mh_results/entry_cloud2/curves.png', dpi=150)
print('figs ok')
