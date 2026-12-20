# XVAL-LBM-ALLEN-CAHN-CSF-FORCE-CHAIN — 返修轮2 报告（m29159）

**锚点**: `XVAL-LBM-ALLEN-CAHN-CSF-FORCE-CHAIN` ｜ **仓**: TensorLBM ｜ **分支**: agent/m29159
**对标对象**: `lssfau/lbmpy` `lbmpy/phasefield_allen_cahn/`（Fakhari / van der Graaf, PhysRevE.96.053301）
**判据**: 对标误差 <15%（owner 精度标准）

## 返修背景（为什么上一轮被判 L1）

maturity_gate 机器复核 m17515 交付仅 L1：`impl_files(占位/缺失)`、`entry(工件缺失)`、
`run_artifacts(工件缺失)`、`integration_callers(grep 无引用)`。根因（本轮取证）：

1. **run_artifacts 缺失**：上一轮运行工件写在 `artifacts/xval_m17410/`，而
   `.gitignore:46` 有 `/artifacts/` —— 工件从未进入提交树，gate 在 worktree 里 grep 不到。
2. **integration_callers 无引用**：力链实现 `src/tensorlbm/phasefield/ac_csf_force_chain.py`
   只被 scripts/tests 引用，主求解器 `src/tensorlbm/allen_cahn_lbm.py` 未调用它
   （旧 `allen_cahn_step` 的流体步 WITHHELD，钉死密度公式在液滴上第 5 步发散）。

本轮补齐：主求解器入口 `allen_cahn_step_csf`（真调用力链）+ 集成测试 + 提交树内的
真实运行工件 + 基准 README（repro_cmd）。

## ① 案例介绍

Allen-Cahn 相场 + CSF 毛细力链：`phi -> mu(phi) -> F = mu·grad(phi)`（静态力链），
以及动态链的 `F_p`（压力/密度耦合）、`F_v`（变黏度交叉项）与密度偏差压力公式
（lbmpy 的 pressure-evolution 形式，`f` 携带 `rho_dev = p/cs²`，压力可偏离体 EOS
产生 Young-Laplace 跳变 `sigma/R`）。几何：3D 周期域内静态液滴（R=16, W=4, 64³）
与平面界面（8x8x64）；参数：sigma=0.01, W_lb=4.0（约定映射 phi_TL=2·phi_lb-1,
W_TL=W_lb/2, beta_TL=beta_lb/4, kappa_TL=kappa_lb/4, F_TL==F_lb 代数恒等）。
无量纲数：界面厚度假数 R/W=4（C2）与 3/4.67（C3-W3 薄界面）；密度比 10:1（动态点）。

## ② 方法与实现

- **参考侧（lbmpy）**：`chemical_potential_symbolic` / `surface_tension_force`
  保持符号形式，运行时从已安装 lbmpy 源码读出并代入邻域场值数值求值
  （`_lbmpy_evaluator`）；stencil 权重由 Kronecker delta 过 lbmpy 自身表达式得到。
  零手抄：JSON 工件带 `lbmpy_provenance`（sha256）。
- **本仓侧**：`tensorlbm.phasefield.free_energy`（可选算子族 `central7` /
  `isotropic_d3q19`，后者移植自 lbmpy 的 D3Q19 各向同性算子，
  `tensorlbm.phasefield.isotropic_fd`）；动态链
  `tensorlbm.phasefield.ac_csf_force_chain`（F_st/F_p/F_v + Guo 子迭代速度移位 +
  密度偏差平衡分布）。
- **本轮新增集成**：`tensorlbm.allen_cahn_lbm.allen_cahn_step_csf` —— 主求解器
  入口，委托 `ac_csf_force_chain.ac_csf_step`（WITHHELD 旧 `allen_cahn_step`
  流体步的已验证替代）；`tests/test_allen_cahn_csf_integration.py` 5 项测试钉住
  该接线（有限性、三项力分量在 diag 中、冻结相场、坏形状拒绝、config 透传）。
- **工具链**：PyTorch CPU；入口 `benchmarks/cross_validation/allen_cahn_csf_force_chain/xval_m17410_allen_cahn_csf_force_chain.py --quick`
  （静态力链 ref vs got）与 `benchmarks/cross_validation/allen_cahn_csf_force_chain/xval_ac_csf_force_chain_m22329.py`（动态链点）。

## ③ 计算结果（程序化注入，零手抄；源=runs/xval_allen_cahn_force_chain.json）

| 算例 | 变体 | rel-L2 力 (ref vs got) | 判据 <15% |
|---|---|---|---|
| C1-planar | central7 | 5.02e-16 | ✅ 机器精度 |
| C1-planar | isotropic_d3q19 | 2.92e-16 | ✅ 机器精度 |
| C2-droplet-R16 | central7 | 1.121e-01 (11.2%) | ✅ |
| C2-droplet-R16 | isotropic_d3q19 | 1.17e-14 | ✅ 机器精度 |
| C3-droplet-W3 | central7 | 2.058e-01 (20.6%) | ❌ honest FAIL |
| C3-droplet-W3 | isotropic_d3q19 | 6.37e-15 | ✅ 机器精度 |
| C3-droplet-W4 | central7 | 1.121e-01 | ✅ |
| C3-droplet-W4 | isotropic_d3q19 | 1.17e-14 | ✅ |
| C3-droplet-W6 | central7 | 3.990e-02 | ✅ |
| C3-droplet-W6 | isotropic_d3q19 | 1.34e-14 | ✅ |

σ 反演（C2）：isotropic sigma_err = -6.470e-02，与 lbmpy 自身值 -6.470e-02
**逐位相同**（共享解析剖面≠离散平衡的偏差，非移植误差）；central7 -4.00e-02。
伪切向力分数：isotropic 5.03e-04（=lbmpy 5.03e-04），central7 1.15e-02（放大 23.3 倍）。
动态链点（24³, 10:1, 200 步, st+p+v, density_deviation）：finite=true,
max|u|=5.06e-04, phi_center=0.9955（旧钉死密度公式第 5 步发散，本公式 200 步稳定）。

## ④ 收敛性 / 参数敏感性（≥2 点）

1. **界面厚度扫描**（C3-W3/W4/W6，64³）：central7 的 rel-L2 随 W 增大单调下降
   20.6% → 11.2% → 4.0%（各向异性截断项 ~ (h/W)² 主导）；isotropic 三点全部
   ≤1.34e-14（机器精度，无厚度依赖）—— 证明 isotropic 移植与 lbmpy 逐位一致，
   central7 的偏差是算子族差异而非移植缺陷。
2. **sigma 扫描**（C5-sigma2e-02 / C5-sigma5e-03）：两变体 rel-L2 与 C2 完全相同
   （力链对 sigma 线性，比值不变）；sigma_err 保持 -6.47%（isotropic）——
   偏差与 sigma 无关，进一步排除参数映射错误。
3. **动态链稳定性**：200 步内 max|u| 有界（5.1e-04），dp 单调爬向 Young-Laplace
   值（200 步时 dp_rel_error=0.307，粗网格未完全弛豫，如实记录）。

## ⑤ 本仓 vs OSS 差异清单（做法/参数/边界条件）与移植取舍

| 维度 | lbmpy (OSS) | TensorLBM | 取舍 |
|---|---|---|---|
| 相场约定 | phi∈[0,1] | phi∈[-1,1] | 映射 phi_TL=2·phi_lb-1, W_TL=W_lb/2, beta/kappa 除以 4，F 代数恒等（报告内推导） |
| 力链 | F_st+F_p+F_v+F_body，Guo 子迭代 2 次 | 同（`ac_csf_force_chain`） | 全链移植，含子迭代速度移位 |
| 压力公式 | 密度偏差（pressure-evolution） | 旧 `allen_cahn_step` 钉死 p=cs²·rho(phi)（WITHHELD） | 新入口 `allen_cahn_step_csf` 用密度偏差公式；旧函数保留并如实标 WITHHELD |
| 算子族 | D3Q19 各向同性 | central7（默认，向后兼容）+ isotropic_d3q19（opt-in） | 默认值不改（兼容），isotropic 显式选择 |
| 边界 | 周期 | 周期（本对标）；no_flux 可选 | 对标只覆盖周期 |
| 维度 | D2Q9/D3Q15/D3Q19/D3Q27 | 本对标仅 D3Q19 | 2D 对标未做（如实声明） |

## ⑥ 失败模式、工件与误差判定

**误差判定（显式回答）**：
- 判据 <15%：isotropic_d3q19 全部 6 个算例 ✅（5 个机器精度 + 1 个 11.2% 为
  central7）；central7 在 C3-W3 薄界面 **20.6% ❌**（honest FAIL，算子族固有
  各向异性，非移植缺陷——同算例 isotropic 为 6.4e-15）。
- 是否 <3%：isotropic 力链对标误差 ≤1.34e-14，**是**（机器精度，远小于 3%）；
  central7 在 R/W=4 时 11.2%、R/W≈1.5 时 20.6%，**否**（>3%，>15% 一处）。
  σ 反演偏差 -6.47%（isotropic，与 lbmpy 自身相同）>3% —— 该偏差是解析剖面
  初始化与离散毛细平衡的固有差，两侧一致，非实现误差。

**失败模式**：
1. 旧 `allen_cahn_step` 钉死密度 → 液滴第 5 步发散（1000:1）/第 12 步（10:1）——
   保留 WITHHELD 标注，新入口替代。
2. central7 薄界面伪切向力放大 23.3 倍 → 用 isotropic_d3q19。
3. 动态链 200 步 dp 未完全弛豫（粗网格）→ 完整 48³/2000 步矩阵见 m22329 报告。

**工件（提交树内）**：
- `benchmarks/cross_validation/allen_cahn_csf_force_chain/evidence/`（JSON/CSV/2 PNG + 动态点 JSON）
- `benchmarks/cross_validation/allen_cahn_csf_force_chain/README.md`（repro_cmd）
- `src/tensorlbm/allen_cahn_lbm.py::allen_cahn_step_csf`（主求解器集成入口）
- `tests/test_allen_cahn_csf_integration.py`（5 passed）
- 历史：`docs/XVAL_M17410_ALLEN_CAHN_CSF_FORCE_CHAIN.md`、
  `docs/XVAL_M22329_ALLEN_CAHN_CSF_FORCE_CHAIN.md`、`docs/audit_m17410_verdict.md`

**repro_cmd**：
```bash
python3 benchmarks/cross_validation/allen_cahn_csf_force_chain/xval_m17410_allen_cahn_csf_force_chain.py --quick
python3 benchmarks/cross_validation/allen_cahn_csf_force_chain/xval_ac_csf_force_chain_m22329.py --grid 24 --radius 7 --width 1.75 --steps 200
python3 -m pytest tests/test_allen_cahn_csf_integration.py -q
```
