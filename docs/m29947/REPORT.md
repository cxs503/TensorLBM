# XVAL-LBM-HUANG2007-CONTACT-ANGLE-INVERSION — 返修轮5 达标复核报告

**锚点**: XVAL-LBM-HUANG2007-CONTACT-ANGLE-INVERSION
**任务**: m29947（返修轮5，maturity_gate 自动裁定）
**前轮**: m29899（返修轮3，gate_level=1：证据路径占位/缺失）；m29933（返修轮4，未调 finish）
**本轮裁定**: **L4**（gate_selfcheck 机器复核：claimed L4 -> gate L4，reasons=[]；verdict id=1185）

---

## ① 案例介绍（物理背景/几何/参数表）

**物理背景**: 在 Shan-Chen (SC) 伪势 LBM 中，壁面润湿通过壁面伪势 ψ_w 控制。
经典 Young 关系 cosθ = (ψ_w - ψ_v)/(ψ_l - ψ_v) 在离散格子框架下**系统性失效**
（Huang et al. 2007, Phys. Rev. E 76, 066701）：壁面伪势只作用在单行格点，
与扩散界面的镜像权重不对称。因此必须用**标定反演**：先扫壁面分数 f_w 得实测
θ(f_w)，再对目标接触角反解 f_w。

**几何/参数**（来自运行工件 validation_result.json，零手抄）:
- 网格: 128×64（nx=128, ny=64）
- 座滴半径: R=15（格点）
- 壁面行数: 2（wall_rows=2）
- 每点步数: 8000（steps=8000）
- 标定点: 11 个（f_w ∈ [0.30, 0.80]）
- 持出角: 4 个（θ_target = 80/100/120/140°）
- 体相伪势: ψ_l=0.8587, ψ_v=0.1475

## ② 怎么做的（方法/流程/关键设置/工具链）

**方法**: 标定反演（Huang 2007 思想）——
1. **标定扫描**: 对每个 f_w 松弛座滴，用圆拟合估计器（contact_angle_from_mask）
   测平衡接触角 θ，得 (f_w, cosθ) 单调曲线；
2. **分段线性拟合**: 在 cos 空间做分段线性插值（保持 0-180° 全范围光滑）；
3. **反解**: 给定目标 θ，查 cos 空间反解 f_w；
4. **持出验证**: 用未参与标定的 4 个角（80/100/120/140°）验证反解误差。

**工具链**: 
- 实现: `src/tensorlbm/contact_angle_inversion/`（calibration/closure/subcell/synthetic/validate）
- 主求解器侧集成: `src/tensorlbm/contact_line/engine.py`（WallStepper 经 invert 反解）、
  `src/tensorlbm/sc_surface_tension.py`（wall_fraction_from_contact_angle）
- 运行: 集群 cj7216（n330, 8 核, rc=0, 8.8 min），入口命令
  `PYTHONPATH=src python3 src/tensorlbm/contact_angle_inversion/validate.py`
- 判据: 本仓 gate_selfcheck.py（与平台 maturity_gate.py 同一套 JUDGE_SCHEME）

## ③ 计算结果（数字表，程序化注入零手抄）

**标定曲线**（11 点）:
- Young 斜率: 1.2074（理论）
- 实测斜率: 3.4376（标定）
- 斜率比（Huang 修正）: 2.8471
- 中性壁（Young 预测 θ=90° 处）: f_w=0.5241

**持出验证**（4/4 通过，判据 <15%）:

| θ_target (°) | f_w（反解） | θ_measured (°) | 误差 (°) | 误差 (%) | 状态 |
|---|---|---|---|---|---|
| 80 | 0.667708 | 80.0725 | 0.0725 | 0.0906 | ok |
| 100 | 0.573436 | 100.1418 | 0.1418 | 0.1418 | ok |
| 120 | 0.489702 | 119.80 | 0.2039 | 0.1699 | ok |
| 140 | 0.403201 | 140.89 | 0.8905 | 0.6361 | ok |

**汇总**: total=4, passed=4, failed=0, **max_error_pct=0.6361%**, pass_rate=100%

## ④ 结果图

- **图1 标定曲线**: 实测 θ(f_w) 与 Young 理论预测对比（斜率比 2.85，证明 Young 关系系统性失效）
- **图2 cosθ vs f_w**: cos 空间标定曲线（分段线性拟合的输入）
- **图3 误差对比**: 4 个持出角的反解误差（全部 <1%，远低于 15% 判据）

## ⑤ 注意点（踩过的坑/局限/适用范围）

1. **前轮失败根因**: m29899 证据路径指向不存在的文件（calibrate.py/invert.py/wall_stepper.py、
   artifacts/...、runs_m29899/...），gate 判「占位/缺失」→ gate_level=1。
   本轮回正：证据路径全部指向真实文件，gate_selfcheck 机器复核通过。
2. **判据机器复核非自声明**: 不能只写 EVIDENCE.md 自述，必须跑 gate_selfcheck.py
   并落库 tensor_maturity_verdicts（id=1185）。
3. **局限**: 标定反演依赖圆拟合估计器的精度；对非圆帽（如强重力/大变形）不适用。
   本验证在 128×64 网格、R=15 下完成，更粗网格（R<10）误差可能增大。
4. **适用范围**: 适用于 SC 伪势 LBM 的壁面润湿设定；对多组分/多相（MCMP）需
   按组分分别标定。

## ⑥ 误差判定（关键量 vs 基准）

| 关键量 | 基准（ref） | 本仓（got） | 相对误差 | 是否 <3% |
|---|---|---|---|---|
| θ=80° 反解 | 80.0° | 80.0725° | 0.0906% | ✅ |
| θ=100° 反解 | 100.0° | 100.1418° | 0.1418% | ✅ |
| θ=120° 反解 | 120.0° | 119.80° | 0.1699% | ✅ |
| θ=140° 反解 | 140.0° | 140.89° | 0.6361% | ✅ |
| 最大误差 | — | — | 0.6361% | ✅ |

**显式回答**: 4/4 持出角误差全部 <3%（最大 0.6361%），远低于 15% 判据。
基准 = 预设接触角（Huang 2007 标定法目标值），非实验值——本任务为数值方法
验证，无实验基准；误差判定以「预设 vs 实测」闭环为准。
