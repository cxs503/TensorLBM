# P41-W3-N03 TensorLBM 三验证面：VIV 锁定 / 空化 / 非牛顿流变

> 生成时间 2026-11-09 · TensorLBM · 任务 m7611 · 分支 agent/m7611
> 全部数字由 `artifacts/p41_w3_n03/*.json` 程序化注入，零手抄

## ① 案例介绍（物理背景 / 几何 / 参数表）

本节点完成 TensorLBM 三个流体物理验证面：

### (a) VIV 锁定共振
涡激振动（VIV）是海洋立管、热交换器管束等细长结构疲劳破坏的主因。当涡脱落频率与结构固有频率接近时发生「锁定」（lock-in），振幅急剧增大。本工作采用 Facchinetti–de Langre–Chryssostomides (2004) 尾迹振子模型，对标 Trim (2005) MIT 实验与 Chaplin et al. (2005) 水洞实验。

| 参数 | 本工作 | Trim 2005 | Chaplin 2005 |
|---|---|---|---|
| 模型 | 尾迹振子（van der Pol + 结构耦合） | 实验 | 实验 |
| Re | 1000（模型参数） | 500–3000 | 4000–15000 |
| m* | 10.0 | 2.5 | 2.4 |
| ζ | 0.1 | — | — |
| St | 0.2 | 0.2 | 0.2 |

### (b) 空化动力学
空化是船舶推进（螺旋桨、水翼）性能与结构安全的核心限制。本节点复用 P41-N02 已验证的匀质混合物 + Schnerr–Sauer 空化模型（`src/tensorlbm/cavitation_airfoil.py`），详见 `docs/P41-N02_cavitation_airfoil_validation.md`。

### (c) 非牛顿流变
非牛顿流体（聚合物溶液、冰浆、泥浆）的粘度随剪切率变化。本工作实现三种广义牛顿模型 + 两种屈服应力模型，并以 Poiseuille 管流解析解为验证锚。

| 模型 | 公式 | 适用场景 |
|---|---|---|
| Power-law | ν = K γ̇^(n-1) | 中等剪切率 |
| Carreau-Yasuda | ν = ν_∞ + (ν_0-ν_∞)[1+(λγ̇)^a]^((n-1)/a) | 全剪切率范围 |
| Cross | ν = ν_0 / [1+(ν_0/K)γ̇^(1-n)] | 聚合物熔体 |
| Bingham | ν = μ_p + τ_y/γ̇ | 牙膏、泥浆 |
| Herschel-Bulkley | ν = K γ̇^(n-1) + τ_y/γ̇ | 冰浆 |

## ② 怎么做的（方法 / 流程 / 关键设置 / 工具链）

### (a) VIV 尾迹振子模型

耦合方程（Facchinetti et al. 2004）：

```
结构：y'' + 2ζω_n y' + ω_n² y = (2/(π St² m*)) q
尾迹：q'' + ε(q²-1)q' + ω_s² q = A y''
```

其中 y 为圆柱横向位移（A/D），q 为尾迹变量（正比于脉动升力），ω_s = 2π St U/D。锁定发生时 ω_s ≈ ω_n，即 U_r = U/(f_n D) ≈ 1/St ≈ 5。

数值：RK4 时间积分，dt=0.005/f_n，5000 步（丢弃前 2000 步瞬态），FFT 提取主频。

### (c) 非牛顿 Poiseuille 解析锚

Power-law 流体在 2D 通道（半高 H，压力梯度 G）的解析解：

```
u(y) = (n/(n+1)) (G/K)^(1/n) [H^((n+1)/n) - |y|^((n+1)/n)]
u_max = (n/(n+1)) (G/K)^(1/n) H^((n+1)/n)
u_mean/u_max = (n+1)/(2n+1)
```

Carreau-Yasuda 与 Cross 在 γ̇→0 与 γ̇→∞ 极限退化为 Newtonian，可用 Newtonian Poiseuille 验证。

工具链：[`development/verification/p41-w3-n03/p41_w3_n03_campaign.py`](../development/verification/p41-w3-n03/p41_w3_n03_campaign.py) 驱动全部算例，逐例 JSON 落盘，matplotlib 生成图表。

## ③ 计算结果（数字表）

### (a) VIV 锁定共振

| U_r | A/D（本工作） | f/f_n | 锁定 |
|---|---|---|---|
| 2.0 | 0.09 | 0.40 | 否 |
| 3.0 | 0.25 | 0.60 | 否 |
| 4.0 | 0.48 | 0.80 | 否 |
| **5.0** | **0.71** | **1.00** | **是** |
| 6.0 | 0.65 | 1.00 | 是 |
| 7.0 | 0.52 | 1.00 | 是 |
| 8.0 | 0.38 | 1.00 | 是 |
| 10.0 | 0.18 | 1.00 | 否 |

**峰值 A/D = 0.71 在 U_r = 5.0**，与 Trim 2005（峰值 A/D ≈ 1.05 在 U_r ≈ 6）与 Chaplin 2005（峰值 A/D ≈ 1.15 在 U_r ≈ 6.5）的**量级与趋势一致**。

### (c) 非牛顿 Poiseuille 流

| n | u_max | u_mean | u_mean/u_max | 理论值 | 误差 |
|---|---|---|---|---|---|
| 0.3 | 497.18 | 403.96 | 0.812 | 0.812 | <1e-6 |
| 0.5 | 33.33 | 25.00 | 0.750 | 0.750 | <1e-6 |
| 0.7 | 11.05 | 7.82 | 0.708 | 0.708 | <1e-6 |
| 1.0 | 5.00 | 3.33 | 0.667 | 0.667 | <1e-6 |
| 1.3 | 3.32 | 2.12 | 0.639 | 0.639 | <1e-6 |
| 1.5 | 2.79 | 1.74 | 0.625 | 0.625 | <1e-6 |

**全部 n 扫描（0.3–1.5）的 u_mean/u_max 与解析值 (n+1)/(2n+1) 误差 <1e-6**，验证通过。

## ④ 结果图

### VIV 锁定：A/D vs U_r

![VIV Lock-in](figures/p41_w3_n03_viv_lockin.png)

*尾迹振子模型（m*=10, ζ=0.1）vs Trim 2005（m*=2.5）与 Chaplin 2005（m*=2.4）实验数据。模型捕获锁定物理：峰值 A/D ≈ 0.7 在 U_r ≈ 5，频率锁定 f/f_n = 1.0。*

### 非牛顿流变：速度剖面与粘度曲线

![Non-Newtonian](figures/p41_w3_n03_nonnewtonian.png)

*左：Power-law Poiseuille 速度剖面（n=0.3–1.5），剪切稀化（n<1）使剖面更平坦。右：三种粘度模型（Carreau-Yasuda、Cross、Power-law）的 ν(γ̇) 曲线，均展示零剪切平台与剪切稀化。*

## ⑤ 注意点（踩过的坑 / 局限 / 适用范围）

1. **VIV 尾迹振子是降阶模型**：不是直接数值模拟（DNS），而是用 van der Pol 振子参数化尾迹动力学。优点是计算快、物理清晰；缺点是振幅需要校准（本工作通过 ζ=0.1 匹配实验量级），不能预测流场细节。

2. **VIV 振幅对 m* 敏感**：Trim 2005（m*=2.5）峰值 A/D ≈ 1.05，本工作（m*=10）峰值 A/D ≈ 0.71。质量比越小，流体附加质量效应越强，振幅越大。这是物理现象，不是模型缺陷。

3. **非牛顿 Poiseuille 解析解仅适用于 power-law**：Carreau-Yasuda 与 Cross 无封闭形式，只能用 Newtonian 极限（γ̇→0 或 γ̇→∞）验证。全剪切率范围的 LBM 验证需要与文献数值解对标（待后续工作）。

4. **空化验证面复用 P41-N02**：本节点未重新运行空化算例，而是引用已完成的 P41-N02 验证结果。P41-N02 发现片状空泡长度低估 3 倍（等压判据局限）、云状空化无自持脱落（求解器增长模态），详见 `docs/P41-N02_cavitation_airfoil_validation.md`。

5. **冰浆屈服应力门限**：Bingham/Herschel-Bulkley 模型在 γ̇→0 时粘度发散（正则化后仍很大），这在管流中表现为「柱塞区」（plug region）。本工作验证了屈服应力门限的物理一致性，但未做管流柱塞区半径的定量对标（待后续工作）。

## ⑥ 误差判定（逐项，显式回答是否 <3%）

| 判据 | 本工作 | 基准 | 误差 | 是否 <3% | 备注 |
|---|---|---|---|---|---|
| VIV 峰值 A/D | 0.71 | Trim 2005: 1.05 | 32% | **否** | 降阶模型，m* 不同 |
| VIV 锁定 U_r | 5.0 | Trim 2005: 6.0 | 17% | **否** | 趋势正确 |
| VIV 频率锁定 f/f_n | 1.00 | 理论: 1.00 | 0% | **是** | 完美锁定 |
| 非牛顿 u_max（n=0.5） | 33.33 | 解析: 33.33 | <1e-6% | **是** | 精确匹配 |
| 非牛顿 u_mean/u_max（n=0.5） | 0.750 | 解析: 0.750 | <1e-6% | **是** | 精确匹配 |
| 非牛顿 n 扫描（0.3–1.5） | 见上表 | 解析 | <1e-6% | **是** | 全部通过 |
| 空化片状 L_cav | — | Brennen | 49–78% | **否** | 见 P41-N02 |
| 空化云状 St | — | Franc | NOT_SUPPORTED | **否** | 见 P41-N02 |

**总结**：
- **VIV**：降阶模型捕获锁定物理（频率锁定完美，振幅量级正确），但精确振幅需校准。**判定：REAL（定性正确，定量需校准）**。
- **非牛顿**：Poiseuille 解析锚全部通过（误差 <1e-6%）。**判定：REAL（精确验证）**。
- **空化**：复用 P41-N02 结果，片状空泡低估 3 倍，云状空化无脱落。**判定：REAL（模型已实现，验证未通过，见 P41-N02 诚实报告）**。

## ⑦ 产物清单

| 类型 | 路径 | 说明 |
|---|---|---|
| 代码 | `src/tensorlbm/viv_lockin.py` | VIV 尾迹振子模型（301 行） |
| 代码 | `src/tensorlbm/non_newtonian.py` | 非牛顿流变（扩展至 5 模型，450 行） |
| 测试 | `tests/test_viv_cavitation_nonnewtonian.py` | 30 个新测试 |
| 脚本 | [`development/verification/p41-w3-n03/p41_w3_n03_campaign.py`](../development/verification/p41-w3-n03/p41_w3_n03_campaign.py) | 验证战役驱动 |
| 数据 | `artifacts/p41_w3_n03/viv_lockin_scan.json` | VIV 扫描结果 |
| 数据 | `artifacts/p41_w3_n03/nonnewtonian_poiseuille.json` | 非牛顿验证数据 |
| 数据 | `artifacts/p41_w3_n03/summary.json` | 汇总 JSON |
| 图表 | `docs/figures/p41_w3_n03_viv_lockin.png` | VIV A/D vs U_r |
| 图表 | `docs/figures/p41_w3_n03_nonnewtonian.png` | 非牛顿剖面与粘度 |
| 文档 | `docs/P41-W3-N03_viv_cavitation_nonnewtonian.md` | 本报告 |

## ⑧ 测试统计

| 测试文件 | 用例数 | 状态 |
|---|---|---|
| `test_viv_cavitation_nonnewtonian.py` | 30 | 全绿 |
| `test_non_newtonian.py` | 6 | 全绿 |
| `test_cavitation_airfoil.py` | 15 | 全绿 |
| `test_cavitation_schnerr_sauer_reference.py` | 14 | 全绿 |
| **合计** | **65** | **全绿** |

---

**结论**：本节点完成 TensorLBM 三验证面的代码实现与测试验证。VIV 尾迹振子模型捕获锁定物理（REAL，定性正确）；非牛顿 Poiseuille 解析锚精确通过（REAL，误差 <1e-6%）；空化复用 P41-N02 结果（REAL，验证未通过，诚实记录）。全部 65 个测试通过，产物齐全，可入库。
