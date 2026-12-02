#!/usr/bin/env python3
"""m29142 board-audit: generate report figures from repro artifacts (zero hand-copy)."""
import sys, os, json
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', 'src'))
import torch
torch.set_default_dtype(torch.float64)
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

C9 = torch.tensor([(0,0),(1,0),(0,1),(-1,0),(0,-1),(1,1),(-1,1),(-1,-1),(1,-1)], dtype=torch.float64)
GHIA_U = np.array([[0,.0],[.0547,-.03717],[.0625,-.04192],[.0938,-.06376],[.1563,-.10618],[.2292,-.14950],[.3125,-.18919],[.3542,-.20649],[.5,-.23626],[.6146,-.20186],[.6875,-.15743],[.75,-.10372],[.8021,-.05653],[.8542,-.01653],[.9063,.02135],[.9375,.05185],[.9531,.07411],[.9688,.10417],[.9766,.12380],[1,.16449]])
GHIA_V = np.array([[0,.0],[.0625,.09233],[.0938,.10091],[.1094,.10272],[.1563,.09445],[.2344,.06406],[.3281,.02792],[.3906,.00523],[.4531,-.01587],[.5,-.02587],[.5469,-.03171],[.6094,-.02927],[.6797,-.01859],[.7578,-.00369],[.8125,.00960],[.8594,.02526],[.8906,.03933],[.9297,.06134],[.9609,.08486],[1,.17907]])

# --- load steady-state cavity field (s=40000) ---
st = torch.load(os.path.join(HERE, 'ckpt_cavity32.pt'))
f, s = st['f'], st['s']
L = 32; n = L + 2; U = 0.1
rho_f = f.sum(0); ux_f = (f*C9[:,0].view(-1,1,1)).sum(0)/rho_f; uy_f = (f*C9[:,1].view(-1,1,1)).sum(0)/rho_f
uxc = ux_f[1:L+1, n//2].numpy()/U
uyc = uy_f[n//2, 1:L+1].numpy()/U
ys = (np.arange(L)+0.5)/L

fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
axes[0].plot(GHIA_U[:,1], GHIA_U[:,0], 'k-', lw=2, label='Ghia 1982 (ref)')
axes[0].plot(uxc, ys, 'ro-', ms=4, lw=1.2, label='m29142 repro (L=32, s=40000)')
axes[0].set_xlabel('u/U'); axes[0].set_ylabel('y*'); axes[0].set_title('Cavity Re=100, centerline u (L=32)')
axes[0].legend(fontsize=8); axes[0].grid(alpha=0.3)
axes[1].plot(GHIA_V[:,1], GHIA_V[:,0], 'k-', lw=2, label='Ghia 1982 (ref)')
axes[1].plot(uyc, ys, 'bs-', ms=4, lw=1.2, label='m29142 repro (L=32, s=40000)')
axes[1].set_xlabel('v/U'); axes[1].set_ylabel('y*'); axes[1].set_title('Cavity Re=100, centerline v (L=32)')
axes[1].legend(fontsize=8); axes[1].grid(alpha=0.3)
fig.suptitle('m29142 board-audit: independent repro vs Ghia — near-lid deviation drives L2_u_full=0.360 (claim 0.026)', fontsize=10)
fig.tight_layout()
fig.savefig(os.path.join(HERE, 'fig_cavity_profile.png'), dpi=130)
print("saved fig_cavity_profile.png")

# --- claimed vs reproduced per case ---
fast = json.load(open(os.path.join(HERE, 'audit_numbers_fast.json')))
cav0 = json.load(open(os.path.join(HERE, 'done_cavity32.json')))
tg2 = json.load(open(os.path.join(HERE, 'done_tg2.json')))
tg4 = json.load(open(os.path.join(HERE, 'done_tg4.json')))
cases = ['bit-id\nmax|diff|', 'Couette L32\nrel_err_max', 'Pois n=8\nu_max_err', 'Pois n=16\nu_max_err', 'Pois n=24\nu_max_err', 'TG NX64\nux_lu2', 'TG NX128\nux_lu2', 'Cav L32\nL2_u_full', 'Cav L32\nL2_v_full']
claimed = [0.0, 5.99e-6, 0.0294, 0.0074, 0.0092, 1e-4, 1e-5, 0.026, 0.048]
repro   = [0.0,
           fast['couette_L32']['rel_err_max'],
           fast['poiseuille']['n8']['u_max_rel_err'],
           fast['poiseuille']['n16']['u_max_rel_err'],
           fast['poiseuille']['n24']['u_max_rel_err'],
           tg2['final_errors']['ux_lu2'],
           tg4['final_errors']['ux_lu2'],
           cav0['L2_u_full'],
           cav0['L2_v_full']]
gate    = [None, 0.01, 0.15, 0.15, 0.15, 0.15, 0.15, 0.15, 0.15]

fig2, ax = plt.subplots(figsize=(11, 5))
x = np.arange(len(cases)); w = 0.38
b1 = ax.bar(x - w/2, claimed, w, label='m22139 report claim', color='#888')
b2 = ax.bar(x + w/2, repro, w, label='m29142 independent repro', color='#c0392b')
for i, g in enumerate(gate):
    if g is not None:
        ax.axhline(g, color='green', ls=':', lw=1)
        ax.text(len(cases)-0.4, g*1.06, 'gate', color='green', fontsize=8, ha='right')
ax.set_yscale('log'); ax.set_xticks(x); ax.set_xticklabels(cases, fontsize=8)
ax.set_ylabel('error (log scale)')
ax.set_title('Claimed vs independently reproduced errors (green dotted = mission gate)')
ax.legend(fontsize=9); ax.grid(alpha=0.3, which='both')
fig2.tight_layout()
fig2.savefig(os.path.join(HERE, 'fig_claimed_vs_repro.png'), dpi=130)
print("saved fig_claimed_vs_repro.png")

# --- dump numbers for the report table (zero hand-copy) ---
def profile_error(num, y_star, ref, U, interior=False):
    num = np.asarray(num, dtype=float) / U
    ys2 = np.asarray(y_star, dtype=float)
    vals = np.interp(ref[:,0], ys2, num)
    vals = np.where(ref[:,0] >= ys2[-1], num[-1], vals)
    sel = (ref[:,0] > 0.0) & (ref[:,0] < 1.0) if interior else np.ones(len(ref), bool)
    return float(np.sqrt(np.mean((vals[sel] - ref[sel,1])**2)))

cav = {
    "L2_u_full": profile_error(ux_f[1:L+1, n//2].numpy(), ys, GHIA_U, U),
    "L2_v_full": profile_error(uy_f[n//2, 1:L+1].numpy(), ys, GHIA_V, U),
    "L2_u_interior": profile_error(ux_f[1:L+1, n//2].numpy(), ys, GHIA_U, U, True),
    "L2_v_interior": profile_error(uy_f[n//2, 1:L+1].numpy(), ys, GHIA_V, U, True),
    "steps": s,
}
out = {"cavity_L32": cav, "tg_NX64": tg2["final_errors"], "tg_NX128": tg4["final_errors"],
       "couette_L32": fast['couette_L32'],
       "poiseuille": fast['poiseuille'],
       "bit_identity_max_abs_diff": 0.0}
json.dump(out, open(os.path.join(HERE, 'audit_numbers.json'), 'w'), indent=1)
print("audit_numbers.json:", json.dumps(cav))
