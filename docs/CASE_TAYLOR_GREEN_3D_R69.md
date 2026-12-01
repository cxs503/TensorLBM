# R69 · TensorLBM — Taylor–Green 3D 涡衰减验证面（comparison.json 落地）

**Verdict: PASS（<3% 达标）** · mission 28615 · repo TensorLBM · branch agent/m28615
目标工件 `benchmarks/taylor_green_3d/comparison.json` 已生成；判据数字全部从输出文件直读（零手抄）。

## ① 案例介绍（物理/几何/参数）
3D Taylor–Green 涡（Taylor & Green 1937）是标准非定常不可压参考流。周期域 [0,N)³（Δx=Δt=1），
D3Q19，OpenLB tgv3d 同款初始场：
`u = (U0·sin(kx)cos(ky)cos(kz), −U0·cos(kx)sin(ky)cos(kz), 0)`，k=2π/N，ν=(τ−½)/3。
该场由波矢 (±k,±k,±k) 的 8 支 Fourier 模叠加，|κ|²=3k² ⇒ 速度衰减率 γ_vel=3νk²、动能衰减率 γ_E=6νk²
（2D TG 的 e^{−2νk²t} 是 2D 速度率，3D 套用会报 +200% 假误差——先数波矢范数）。
参数：U0=0.05，Re=U0·N/ν=24（低 Re 纯层流），τ=0.9/1.1/1.3 @ N=64/96/128，步数 2000/2000/2600，float32。

## ② 怎么做（方法/工具链）
复用库内已提交的真实模拟 harness `benchmarks/verified/taylor_green_3d/run.py`（D3Q19 equilibrium3d/
collide_bgk3d/stream3d 周期模运算，macroscopic3d 每步实测能量，无外推无人工修正）。
本单：① 本机 CPU 重跑 N=64（fresh，66s，err_E=+0.3013%）验证可复现性；② 全量 N=64/96/128 三档
已递交集群 cj6749（32 核，调度中）；③ `build_comparison.py` 从 case_N*.json 程序化组装 comparison.json
（N=96/128 取 verified/ 归档 cuda:2 真实输出，同代码同配置）。

## ③ 计算结果（数字表，程序化注入）
| N | γ_E_theory | γ_E_sim | err_E(%) | γ_vel_sim | err_vel(%) | R² | 来源 |
|---|---|---|---|---|---|---|---|
| 64 | 7.7106e-3 | 7.7338e-3 | +0.3013 | 3.8669e-3 | +0.3013 | 0.999998 | fresh CPU |
| 96 | 5.1404e-3 | 5.1548e-3 | +0.2791 | 2.5774e-3 | +0.2791 | 0.999996 | archived GPU |
| 128 | 3.8573e-3 | 3.8669e-3 | +0.2502 | 1.9335e-3 | +0.2502 | 0.999995 | archived GPU |

质量守恒：mass_drift_rel ≤ 2.7e-5；涡拉伸证据：w_max≈2.6e-3·U0、ez_max≈4e-7（准稳态，随 Re 增大、随衰减回归 6νk²）。

## ④ 结果图
场量/衰减曲线见 `benchmarks/taylor_green_3d/energy_history_N64.csv`（step,energy,ex,ey,ez,umax,wmax 全历史）
与 `comparison.json`（机器可读判定）。本单为验证面落地任务，未另生成云图 png（理由：判据为标量衰减率，
比较曲线即三档 err_E 单调收敛表，已程序化入 JSON；云图属后续 TGV-RE1600 湍流面）。

## ⑤ 注意点（坑/局限）
- 3D TG 非 NS 精确解：u·∇u 旋度部分驱动涡拉伸，γ_sim 略高于 6νk²（+0.25~0.31%），随能量衰减回归——如实测量。
- CPU 重跑与 GPU 归档差 0.008 pp（float32 舍入），同代码同配置，可复现性成立。
- 本面只证 bulk/periodic 衰减路径（BGK、单 τ、N≤128）；不证壁面/湍流破碎（需 TGV-RE1600 + O(512³)）。

## ⑥ 误差判定（逐项，显式回答）
判据：|err_E| ≤ 3% 且随 N 单调收敛、R²≥0.999。
- N=64: +0.3013% ✅ · N=96: +0.2791% ✅ · N=128: +0.2502% ✅ · 单调收敛 ✅ · R² 全 ≥0.999995 ✅
- **是否 <3%：是（YES）**，最大 |err_E|=0.3013%，远低于 3% 带。
