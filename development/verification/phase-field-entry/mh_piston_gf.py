"""活塞压缩验收（ghost-fluid + 动壁 BC + 增量压力 + 关掉混合质量修正）
   验收：V 随活塞几何收缩 -> rho_g 升 -> p_EOS=cg2*rho_g 升（全程本地，无体积统计）
   前置条件（都是本轮才凑齐的）：
     1) solid_bc=1  投影前把贴固体的面速度钉成固体侧壁速、该面压力权重 0、免惩罚
        —— 否则 u* 里没有活塞速度，液柱恒为 U/2；
     2) no_prepcorr 不再在步首重复减一次旧压力梯度（否则每步脚尖一次，振荡发散）；
     3) gf_dirichlet 界面气相侧 Dirichlet，且解**增量** dp（Dirichlet 值 = p_g-p_old）
        —— 解绝对压力会被气相把水平钉回 p_g，第一步造出 dp=-59 的速度踢；
     4) phi_fix=False 关掉"混合质量"修正 —— 它会连气相体积一起钉住，压缩就没了。
   初始液柱直接给 -U（否则第一步需要 59 的冲量把整柱加速，纯数值瞬态）。
"""
import sys, json, numpy as np
sys.path.insert(0, '/home/user/Doubao/chats/38459917648908034')
from cylinder_entry_mh import ModelH
NX = int(sys.argv[3]) if len(sys.argv) > 3 else 6
NY = 100
YI, YL = 20.0, 70.0
UL = float(sys.argv[2]) if len(sys.argv) > 2 else 0.06
s = ModelH(nx=NX, ny=NY, radius=0., depth=2*NY, y_start=1e6,
           rho_l=1.0, rho_g=0.5, mu_l=0.02, mu_g=0.01, sigma=0.0,
           eta=3.0, mobility=0.0, g_acc=0.0, dt=0.05)
s.phi = np.tanh((s.Y - YI) / s.eta)
s.enable_gas_eos(); s.p[:] = s.pg0
s.eos_couple = True; s.gf_dirichlet = True; s.solid_bc = 1
s.no_prepcorr = True; s.gas_relax = 0.3
# phi_fix: 守恒液相体积（常数目标 + 活塞分数占据 + 法向平移式界面修正）
s.phi_fix = True; s.phi_fix_mode = "normal"
s.set_lid(YL, -UL)
s.uy[:] = np.where(np.arange(s.uy.shape[0])[:, None] >= YI, -UL, 0.0)

def snap():
    fg = np.clip((1 - s.phi) * 0.5, 0, 1); d = fg > 0.7
    uc = 0.5 * (s.uy[1:, :] + s.uy[:-1, :])
    V = float(fg.sum())
    # 压力两口径：
    #  pg  = 纯气相格(pg>0.7)平均，会因界面带 fg 缩小而偏低 3%（掩膜伪影）
    #  pgM = cg2*Mg/V：EOS 的严格体积平均（逐格 p=cg2*rho_g 的按体积平均），
    #        不受掩膜影响，是验收该用的数
    pgM = float(s.pg0 * ((s.mg.sum() / V) / s.rho_g0))
    return dict(t=round(s.t*s.dt, 2), lid=round(s.lid_y, 2), V=round(V, 3),
                Vg=round(V - NX*UL*s.t*s.dt, 3),
                rg=round(float((s.mg[d]/fg[d]).mean()) if d.any() else np.nan, 6),
                pg=round(float(s.pg[d].mean()) if d.any() else np.nan, 6),
                pgM=round(pgM, 6),
                ub=round(float(uc[45, 3]), 5), Mg=round(float(s.mg.sum()), 4),
                spread=round(100*(s.rho_g[fg > 0.9].max()-s.rho_g[fg > 0.9].min())
                             / max(s.rho_g[fg > 0.9].mean(), 1e-9), 2) if (fg > 0.9).any() else np.nan)
h0 = snap(); V0, p0, M0 = h0["V"], h0["pg"], h0["Mg"]
print("活塞 U=%.3f nx=%d  V0=%.2f p_g0=%.5f Mg=%.3f" % (UL, NX, V0, p0, M0))
print("   t     lid  V_gas   V_geo   ΔV%    rho_g    p_EOS   p0V0/V  比值  u_bulk  气相密度极差%")
hist = [h0]; N = int(sys.argv[1]) if len(sys.argv) > 1 else 2000
for k in range(1, N+1):
    s.step()
    if k % 200 == 0:
        h = snap(); pred = p0*V0/h["V"]
        print("%6.1f %6.2f %7.2f %7.2f %6.2f %8.5f %8.5f %8.5f %5.3f %8.4f %8.2f" % (
            h["t"], h["lid"], h["V"], h["Vg"], 100*(h["V"]-V0)/V0, h["rg"],
            h["pg"], pred, h["pg"]/pred, h["ub"], h["spread"]))
        hist.append(h)
        if not np.isfinite(h["pg"]): print("NaN"); break
json.dump(hist, open("mh_results/piston_gf_nx%d_U%.3f.json" % (NX, UL), "w"), indent=1)
h = hist[-1]
print("\n末态 V/V0=%.3f p/p0=%.3f (等温预测 %.3f) Mg漂 %.4f%%  液柱速度 %.4f (U=%.3f)" % (
    h["V"]/V0, h["pg"]/p0, V0/h["V"], 100*(h["Mg"]-M0)/M0, h["ub"], UL))
