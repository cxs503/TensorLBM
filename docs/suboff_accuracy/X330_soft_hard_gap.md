# X330 — soft-vs-hard wall-treatment C_D gap: mechanism decomposition attempt (T01 error-budget follow-up)

Lane X330 · task_key theme-suboff-0101-0400-46 · scenario suboff · serves pending-card (SUBOFF main-anchor C_T deviation; moves the wall-treatment term attribution in the SP1 error budget).

## 1 任务与预注册
- 预注册 `prereg/X330.json`（kind=hypothesis，先于任何运行写入；HYPOTHESES.jsonl 已追加行）。
- 假设：L=30/Re=1000 下生产软链（soft 几何 + soft bounce-back + NoDynamics mix）与同体素硬掩码链的 C_D 差距主要由两几何的湿面积/体积差解释（面积主导），而非壁面动力学（slip/mix）。
- 判据：residual = 1 − (几何比 / C_D 比)；|residual| < 0.5 → 几何主导；≥ 0.5 → 壁面动力学主导。
- 实际尺度：L=20（容器微型冒烟；L=30 的 s/step≈2.6 s 超出容器 2 min/命令约束，留队列）。

## 2 方法
- 臂 A（soft，生产链）：`differentiable_step(..., soft=SuboffAdGeometry)`，soft bounce-back `w p+(1-w)p[opp]` + NoDynamics mix `w f_col+(1-w) f` + equilibrium inlet + copy outlet + free-slip walls + probe；力用软固体权重 `1-w`（Ladd）。
- 臂 B（hard，同体素艇体）：`differentiable_step(..., mask=geom.hard_mask())`，硬 bounce-back、无 mix；力用布尔硬掩码。
- 两臂同初场（`initial_field(w, cfg)`，init=rest）、同 τ、同 u_in=0.06、同边界。fp64，eager，P=1，各 1000 步（=0.5 FTT，FTT=nx/u_in=2000 步）。
- 先验几何比（零动力学，`--geometry-only`）：vol_ratio=Σ(1-w)/Σ(hard_mask)（位移代理）；iface_ratio=6 邻接固/带-流体界面格数比（湿面积代理）。
- 工具：`tools/suboff_accuracy/x330_soft_hard_gap.py`（一键复跑；`--geometry-only` 只算先验比）。

## 3 结果（零手抄，见 `X330_soft_hard_gap.json`）

### 3.1 先验几何比（尺度依赖 —— 关键发现 1）
| L | vol_ratio (Σ(1-w)/Σmask) | iface_ratio (界面格数比) |
|---:|---:|---:|
| 20 | 1.58618 | 1.22951 |
| 30 | 1.10462 | 1.43750 |
| 40 | 1.02976 | 1.65000 |
| 60 | 1.11305 | 2.16121 |

体积比随 L 增大而下降（1.59→1.03→1.11，粗网格伪影），界面面积比随 L 增大而上升（1.23→1.44→1.65→2.16）。**软-硬几何差是分辨率依赖的**，不是常数；湿面积（iface）代理随网格细化而增大（软带外扩 + 硬阶梯欠估真实面积）。

### 3.2 双臂力史（L=20，1000 步，均「未定常」）
| 臂 | 尾段均值 fx | C_D（πDL 口径） | 定常三件（half/slope/ci95） | 判定 |
|---|---:|---:|---|---|
| soft | 0.1181 | 0.459998 | 4.75% / 9.93% / 2.14% | 未定常 |
| hard | 0.0255 | 0.0971321 | 0.83% / 73.5% / 0.38% | 未定常 |

naive cd_ratio = 0.459998 / 0.0971321 = **4.7358**；residual_vol = 0.665，residual_iface = 0.740 → 按原判据「壁面动力学主导」。

### 3.3 关键发现 2（推翻原判据适用性）：硬链 period-2 力振荡不衰减
逐 200 步窗口的偶/偶均值与振幅（amp=|even−odd|/2）：

| 臂 | 窗口 | even | odd | amp |
|---|---|---:|---:|---:|
| soft | [0:200] | 0.5295 | 0.4591 | 0.0352 |
| soft | [200:400] | 0.1548 | 0.1546 | 1.2e-4 |
| soft | [800:1000] | 0.1181 | 0.1181 | 8.9e-6 |
| hard | [0:200] | 1.588 | −1.489 | 1.538 |
| hard | [200:400] | 1.560 | −1.506 | 1.533 |
| hard | [800:1000] | 1.559 | −1.508 | 1.533 |

- 软链：period-2 振幅 0.035 → 1e-5（step 400 后），力平滑收敛到 ~0.118。**软壁面处理（soft bounce-back + mix）阻尼了该模态。**
- 硬链：period-2 振幅恒为 ~1.533（step 200→1000 无衰减），偶步 ~+1.56、奇步 ~−1.51，尾段均值 ~0.025（振荡相消）。**硬 bounce-back 不阻尼该模态。**
- 因此硬链 C_D（0.097）是相消振荡的残差，不是物理阻力；naive cd_ratio=4.74 是「真实（瞬态）软阻力 vs 相消硬振荡」的伪比，**不能作为软-硬阻力差距**。

## 4 结论（偏差 + 参考资格，禁「验证通过」）
1. **原任务（面积 vs 动力学分解）HONEST-FAIL**：硬掩码链（--init rest）存在不衰减的 period-2 力振荡，其 C_D 无物理意义，分解判据不适用。预注册假设（面积主导）未被证实也未被干净证伪——是**测量被硬链振荡污染**，不是假设本身被数据否定。
2. **新发现（可入账）**：壁面处理对 period-2 模态的作用不同——软链阻尼（amp→1e-5/step400），硬链不阻尼（amp 1.533 无衰减/0.5 FTT）。这是对 H2/H7 方向（壁面模型）的具体机理线索，且与 X321（软链 --init rest vs uniform 的 period-2 衰减）互补：X321 攻软链初场效应，本单揭示硬链模态不衰减。
3. **先验几何比尺度依赖**（发现 1）：vol_ratio 与 iface_ratio 随 L 反向变化；任何「软-硬几何差」引用必须带 L 与代理口径（vol vs iface）。
4. 参考资格：本单 C_D 均为容器 L=20/0.5 FTT 瞬态值，**未定常**，不作主锚 C_T 证据；只作机理诊断。主锚 Re=1.1647e7 的软-硬差距需队列 ≥2 FTT 运行 + 振荡感知力口径（偶步力或长时衰减）后重判。

## 5 局限与下一步
- 局限：L=20 粗网格（艇体仅 75 硬格）；0.5 FTT 未定常；硬链振荡可能永不衰减（0.5 FTT 内未观察到衰减）。
- 下一步（队列，≥2 FTT）：(a) 硬链延长到振荡衰减（若衰减）或改用偶步力口径；(b) 加 --init uniform 臂（X321 方向）；(c) L=30/40 复算先验比与 C_D 比，验证尺度趋势。
- 待独立复核（执行者不自批）。

## 6 证据
- `docs/suboff_accuracy/X330_soft_hard_gap.json`（零手抄：配置/几何比/双臂全力史/定常三件/period-2 窗口/outcome）。
- `tools/suboff_accuracy/x330_soft_hard_gap.py`（一键复跑；`--geometry-only` 先验比；`--arm soft|hard` 单臂；`--ckpt-dir/--resume-from` 分段续跑）。
- 测试：`tools/suboff_accuracy/x330_test_soft_hard_gap.py`。
- 机时账：容器 L=20 双臂 ×1000 步，fp64 eager P=1；s/step≈0.77（soft 段实测）；远端 0、GPU 0。
