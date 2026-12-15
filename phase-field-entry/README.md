# tensorlbm — 相场两相求解器与二维入水气囊

二维 Model H（Cahn–Hilliard / 相场）两相求解器，核心目标是**气相也真实参与计算**：气体有独立质量、
密度由本地状态方程逐格给出 \(p = c_s^2 \rho_g\)，压力不依赖任何全局体积统计。

用 numpy 写的，只依赖 numpy / scipy / matplotlib，单文件可读可改。

## 目录

| 文件 | 内容 |
|---|---|
| `cylinder_entry_mh.py` | 主求解器（Model H，含动壁、气相 EOS、ghost-fluid 压力、自由体受力） |
| `mh_run.py` | 入水算例的构建与工具（`build` / `hydrostatic` / `pockets`） |
| `mh_piston_gf.py`, `mh_piston_plot.py` | 活塞压缩验收算例与云图 |
| `mh_entry_closure.py` | 闭合深度/闭合时间 benchmark（Fr 扫描） |
| `mh_entry_case.py`, `mh_entry_cloud.py`, `mh_entry_gas2.py` | 入水算例驱动（无量纲数、云图、长跑） |
| `mh_bubble.py`, `mh_bubble_cloud.py` | 上浮气泡算例 |
| `bench_laplace.py`, `bench_hydro.py`, `bench_dambreak.py`, `bench_droplet.py` | 基准算例 |
| `plot_entry_case.py`, `plot_entry_cloud.py` | 出图 |
| `make_paper_jcp.py` | 生成 JCP 体例论文 `paper/*.docx` |
| `cylinder_lbm.py` | 早期的单相 D2Q9 圆柱绕流（Re=100，Cd=1.678，St=0.184） |
| `gas_lbm.py` | 早期的局部压力气相 LBM 原型 |
| `results/` | 各算例的原始日志、摘要与图 |
| `paper/` | 论文稿（中英各一版） |


## 重构：并入 `tensorlbm` 包结构（torch）

本目录的 numpy 单文件实现保留为**参考实现**与历史日志；可维护版本已按
`tensorlbm` 的包约定重构为 `src/tensorlbm/modelh_entry/`（torch、dataclass 配置、
`run_*` 形式的 benchmark、pytest 用例），设计说明与证据记录见 `docs/modelh_entry.md`。

| numpy 脚本 | 重构后 |
|---|---|
| `cylinder_entry_mh.py`（`ModelH`） | `modelh_entry/solver.py`（`ModelH2D`）、`config.py`（`CaseConfig` 等）、`poisson.py`、`operators.py` |
| `mh_piston_gf.py` | `modelh_entry/benchmarks.py::piston_case`（`cli piston`） |
| `mh_entry_closure.py` | `modelh_entry/benchmarks.py::closure_case`（`cli closure`） |
| `bench_laplace.py`（B1/B2） | `laplace_case` / `hydrostatic_case`（`cli laplace` / `cli hydrostatic`） |
| `mh_run.py::hydrostatic` | `benchmarks.py::hydrostatic_pressure` |

重测口径：同一算例、同一参数、同一初始条件，比较重构前后的输出量。

```bash
python -m pytest -q tests/test_modelh_entry.py
python -m tensorlbm.modelh_entry.cli laplace
python -m tensorlbm.modelh_entry.cli piston --rows 6 --speed 0.06 --steps 4000
python -m tensorlbm.modelh_entry.cli closure --v0 0.20 --steps 11500
```

Laplace 三个工况比值与 numpy 版逐位相同（1.066394 / 1.034020 / 1.015090，相对差 < 1e-11）；
活塞 `V=121.218/119.418/115.818`、`M_g=61.500`（漂移 0.0000%）、`u_bulk=-0.060` 同样逐位相同；
闭合基准（Fr=4）`t_p=397.5`、`h_p=48.0 格（2.40 d）`、闭合时 `V=92.3 / p=1.124 p0`、+150 后 `V=65.1 / p=1.515 p0`、
`M_g=1327.50`（漂移 -0.0025%）也逐位相同。

## 物理与算法要点

- 相场 \(\phi\)：\(+1\) 液、\(-1\) 气；自由能给出 \(\beta = 3\sigma/4\eta\)、\(\kappa = 3\sigma\eta/2\)，化学势
  \(\mu = 4\beta\phi(\phi^2-1) - \kappa\nabla^2\phi\)。
- 界面力用**平衡式** \(F = \mu\nabla\phi\)：与 \(-\phi\nabla\mu\) 只差一个梯度项，投影法把梯度整块吸进压力，
  两者在 Model H 里严格等价，但 \(\mu\nabla\phi\) 与离散能量相容，界面附近没有残余环流。
- 变粘性应力按 \(\nabla\cdot[\mu(\nabla u + \nabla u^T)]\) 中心离散后取散度，**不能**写成 \(\nu\nabla^2 u\)：
  \(\mu\) 在界面跨 75 倍，漏掉的 \(\nabla\mu\cdot\nabla u\) 就是个自激力。
- 气相：保守型 MacCormack 输运 \(m_g\)，再由 \(\rho_g = m_g/\phi_g\) 得本地密度与压力；
  \(\phi\) 必须用**随体型** \(\partial_t\phi + u\cdot\nabla\phi\)，守恒型会多出 \(\phi\nabla\cdot u\) 被裁剪掉。
- 气相准静态松弛**按连通气团分别做**，每个气团内部严格归还它自己的气量——全域松弛会把封闭气囊
  的压力钉在开放大气的压力上。
- 动壁：投影前把贴固体的面速度钉成壁速、该面压力权重置 0（`solid_bc=1`），投影后再兜一次。
- `no_prepcorr`（跳过减旧压力梯度）**只在无重力时合法**；代码里已加护栏 `abs(g) < 1e-14`。

## 基准算例状态

| 编号 | 算例 | 检验量 | 结果 |
|---|---|---|---|
| B1 | Laplace 定律 | \(\Delta p/(\sigma/R)\) 随 \(\eta/R\) | 6.6% → 0.76%，二阶收敛 |
| B2 | 静水平衡 | 寄生流 | \(1\text{–}3\times10^{-2}\)，未做 well-balanced，是已知缺陷 |
| B3 | 气量守恒 | \(10^4\) 步漂移 | 0.0000% |
| B4 | 气囊压缩（活塞） | \(V\) 对几何、\(pV\) | 差 0.02 格；\(pV = 1.0000\) |
| B5 | 网格无关 | nx=6 对 nx=12 | 逐位相同 |
| B6 | 上浮气泡 | \(V_g\)、\(C_D\)、上升速度 | \(V\) 恒定到 \(10^{-5}\) |
| B11 | 入水 + 气囊 | 气囊压力史 | 闭合 t=544，\(p\) 1.05→1.20 \(p_0\) |
| B12 | 溃坝 | \(X^*(T^*)\)、气量 | \(X^*=2.15 @ T^*=3.55\)，漂移 0.0000% |
| B13 | 液滴入水 | 坑深 | 负结果：2:1 密度比下不形成坑 |
| B14 | 闭合深度/时间 | \(h_p(Fr)\)、\(t_p(Fr)\) | \(h_p/D = 1.62\,Fr^{0.25}\)；\(t_p\) 344–422 |

## 三维无量纲数的定位

入水算例按无量纲数设定，\(\mathrm{Fr} = U^2/(gD)\)、\(\mathrm{Re} = UD/\nu\)、\(\mathrm{We} = \rho U^2D/\sigma\)、
\(\mathrm{Bo} = \rho g D^2/\sigma\)，且恒有 \(\mathrm{Bo} = \mathrm{We}/\mathrm{Fr}^2\)，四个数只有三个独立。

- 早期一版用 \(\nu=0.1\) 得到 \(\mathrm{Re}=19\)、\(\mathrm{Fr}=0.95\)、\(\mathrm{We}=9\)、\(\mathrm{Bo}=10\)，
  液体合拢速度和物体前进一样快，看到的是"坑"而不是空腔。
- 现版本 \(\nu=0.004\)、\(U=0.2\)、\(\sigma=0.008\) 得 \(\mathrm{Re}=1000\)、\(\mathrm{Fr}=2\)、\(\mathrm{We}=100\)、\(\mathrm{Bo}=25\)，
  才出现窄管状空腔、闭合与气囊压缩。
- 仍到不了实验区间（\(\mathrm{Re}\sim5\times10^4\)、\(\mathrm{Fr}\sim30\text{–}90\)）：显式低马赫投影的 \(c_s=0.577\)
  把冲击速度压在 0.3 以下，密度比受 2:1 上限限制。

## 复现

```bash
python3 mh_piston_gf.py 4000 0.06 6      # 活塞压缩
python3 mh_piston_plot.py 4000
python3 mh_entry_case.py 14000 entry_bench2 0.2 0.004 0.008 0.5     # 入水（Fr=2, Re=1000）
python3 mh_entry_closure.py 0.20 fr02    # 闭合深度（Fr=4）
python3 bench_laplace.py
python3 bench_dambreak.py 120 8000
python3 make_paper_jcp.py                # 生成论文 docx
```

## 已知缺陷

1. 静水/分层位形下的寄生流 1–3×10⁻²（占毛细速度 4–8%），根因是重力体力与压力梯度在界面带没有
   well-balanced 分裂。
2. 密度比上限 2:1，3:1 在 8–10 步内溢出。
3. 气相均压用准静态模型而非真实声波；声学时间远小于流动时间时成立，强冲击下不成立。

## 论文

`paper/JCP_manuscript_air-pocket_solver.docx`，JCP 体例（Highlights、编号章节、Table 1 基准矩阵、
Table 3 活塞 pV、Table 4 闭合深度、附录参数表、参考文献）。
