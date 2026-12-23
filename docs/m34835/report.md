# m34835 · TensorLBM#3659 重开（管到底第2轮）— 纯 Python D2Q9 平衡分布辅助函数

## ① 案例介绍

D2Q9 格点 Boltzmann 平衡分布函数是 LBM 求解器的核心辅助函数：给定密度
`rho` 与速度 `(ux, uy)`，返回 9 个格点方向上的平衡分布 `f_i^eq`。解析式
（标准 D2Q9，权重 4/9、1/9×4、1/36×4）：

    f_i = w_i * rho * (1 + 3 (c_i·u) + 4.5 (c_i·u)^2 - 1.5 |u|^2)

原 PR#3659（head `agent/m33772`，commit `04652d3e`）交付此辅助函数
（`solver.py` +43/-0），因仓库根级 `solver.py` 与
`docs/architecture/target_repository_layout.md` 及 `src/tensorlbm` 唯一源码
边界冲突被裁定关闭（owner 2026-11-05）。第 1 轮（m34810，PR#3731 已合入
main）将原工件原样保留为 `development/evidence/m34810/solver.py` 证据工件。
**本单（第 2 轮）交付「成熟化」版本**：纯 Python、零依赖的 D2Q9 平衡辅助
函数作为 `tensorlbm` 一级公共模块 `src/tensorlbm/d2q9_equilibrium.py`
（含 `equilibrium` 与 `macroscopic` 正/逆算子），从当前 main 切枝，功能+
测试齐备，本地测试全过。

## ② 怎么做的

1. **重开基线**：从当前 `origin/main`（`31438aa36`，含已合入的 m34810 证据
   工件）切出 `agent/m34835` 分支。
2. **落位**：`src/tensorlbm/d2q9_equilibrium.py` —— 仓库根级 `solver.py`
   违反布局策略（`repository_layout_policy.json` 的 `root_files` 白名单不含
   `solver.py`，且 `tests/test_m33627_root_solver_recovery.py` 显式断言根级
   `solver.py` 不存在），故按 PR 评审意见将成熟化工件置于 `src/tensorlbm`
   唯一源码边界内，并经 `__init__.py` 惰性导出表注册为公共 API
   `tensorlbm.equilibrium_d2q9`（命名遵循 `equilibrium27`/`equilibrium3d`
   既有约定，避免与子模块名 `d2q9_equilibrium` 冲突）。
3. **独立验证**：`tests/test_d2q9_equilibrium.py`（15 项）用
   `fractions.Fraction` **精确有理算术**独立复算（与候选浮点实现零共享常量/
   零共享代码路径），在 75 个固定状态（rho ∈ {0.5,1,2} × ux,uy ∈
   {-0.1..0.1}²）上核对三条 AgentBench T2-L1 验收判据（阈值 1e-12）：
   - C-DISTRIBUTION：`max_abs_distribution_error` ≤ 1e-12
   - C-DENSITY：`max_density_moment_error` ≤ 1e-12
   - C-MOMENTUM：`max_momentum_moment_error` ≤ 1e-12
   另加 torch 版 `tensorlbm.d2q9.equilibrium`（float64）交叉验证与
   `macroscopic(equilibrium(...))` 往返一致性。
4. **零手抄**：`runs/m34835/verify_equilibrium.py` 程序化输出
   `runs/m34835/results.json` 与 `runs/m34835/figures/*.png`，本报告数字
   全部从该 JSON 注入（`docs/m34835/report.md` 由生成脚本写出）。

## ③ 计算结果

| 判据 | 阈值 | 实测最大值 | 通过 |
|---|---|---|---|
| C-DISTRIBUTION（逐点分布误差） | 1e-12 | 1.110e-16 | ✅ |
| C-DENSITY（密度矩误差） | 1e-12 | 6.661e-16 | ✅ |
| C-MOMENTUM（动量矩误差） | 1e-12 | 6.939e-17 | ✅ |
| torch-vs-pure 交叉验证（float64） | 1e-12 | 0.000e+00 | ✅ |
| 往返一致性（equilibrium→macroscopic） | 1e-12 | 6.661e-16 | ✅ |

权重表校验：`sum(w_i) = 1.0000000000000002`（≈1），一阶矩
`(Σw·c_x, Σw·c_y) = (0.0e+00, 0.0e+00)`
（≈0，各向同性）。测试状态数：75。全部判据通过：
`all_pass = True`。

## ④ 结果图

图 1（`fig1_equilibrium_populations.png`）：代表性状态
（rho=1.0, ux=0.05, uy=-0.03）下 9 个平衡分布 `f_i^eq` 的柱状图，纯 Python
实现（蓝）与精确有理参考（红点）在图上完全重合——两者差异 < 1e-16，肉眼
不可分辨。图 2（`fig2_error_scan.png`）：75 个固定状态上三条判据与
torch 交叉验证的逐点最大误差（对数坐标），全部位于 1e-12 阈值线之下。

> 说明：本单为纯 Python 辅助函数（无物理场/无网格），故结果图为「分布
> 对比 + 误差扫描」而非场量云图；这是该功能点的自然呈现方式。

## ⑤ 注意点

- **根级 solver.py 禁令**：`tests/test_m33627_root_solver_recovery.py` 与
  `tools/check_repository_layout.py` 均将根级 `solver.py` 列为违规；本单
  工件必须置于 `src/tensorlbm/` 内，这是第 1 轮 PR 评审的核心结论。
- **导出名冲突**：`tensorlbm.d2q9_equilibrium`（子模块名）与函数导出名
  同名会触发 `__setattr__` 特殊分支（`_LAZY_ATTRS.get(name)==(name,name)`），
  故公共导出采用 `equilibrium_d2q9` 以区分 torch 版 `equilibrium`。
- **torch 版精度**：`tensorlbm.d2q9.equilibrium` 默认 float32 权重时与纯
  Python 版误差 ~3e-8（float32 舍入）；交叉验证须显式传 float64 张量
  （`_w_for` 对 float64 返回精确双精度权重表），此时两实现逐位一致
  （误差 0.0）。
- **适用范围**：本模块为标量/列表接口（非张量批量），适用于参考实现、
  验证与无 torch 环境；批量张量计算请用 `tensorlbm.d2q9`。

## ⑥ 误差判定

关键量 vs 基准（精确有理参考）逐项误差：

| 关键量 | 基准 | 实测误差 | 是否 < 3% |
|---|---|---|---|
| 逐点分布 `f_i^eq` | 精确有理（Fraction） | 1.110e-16（≈0） | ✅ 远小于 |
| 密度矩 `Σf_i` | 精确有理 | 6.661e-16（≈0） | ✅ 远小于 |
| 动量矩 `Σf_i·c_i` | 精确有理 | 6.939e-17（≈0） | ✅ 远小于 |
| torch 版 `d2q9.equilibrium` | 本模块（float64） | 0.000e+00（逐位一致） | ✅ 远小于 |

误差全部在 1e-16 量级（机器精度），远优于 3% 验收线；本单为解析公式
实现，无实验/文献基准可比（基准即精确有理算术本身），故以「与精确参考
的绝对误差」作为判定依据，显式声明无模糊。
