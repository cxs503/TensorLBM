# LBM-SQUARE-CYL-RE100-NORBERG — 方柱 Re=100 涡街基准固化入库（m31934）

**锚点**: `BENCH-LBM-SQUARE-CYL-RE100-NORBERG` · **判定**: **PASS**（Cd 1.98% / St 1.50%，均 < 5% 验收门且 < 8% 基准容差）

## ① 案例介绍

**物理背景**：二维不可压缩层流绕方柱（边长 D）流动，Re = U·D/ν = 100，产生卡门涡街。
升力系数 Cl 的周期性振荡给出 Strouhal 数 St = f·D/U；时均阻力系数 Cd 反映柱面压力+摩擦合力。
这是 LBM 涡街预测能力的经典验证基准（Norberg 1993 实验带）。

**几何与参数**（全部取自 `case.json` / `results.json`，零手抄）：

| 参数 | 值 |
|------|------|
| 方柱边长 D | 20 格点 |
| 计算域 | 800×800 格点（40D × 40D） |
| 阻塞比 D/H | 2.5%（与 Norberg 实验节块比一致） |
| 来流 u_in / ν / τ | 0.05 / 0.01 / 0.53（D2Q9 MRT） |
| Ma | 0.0866 |
| 总步数 | 60000（分析窗 30000–60000，warmup_frac=0.5） |
| 下游 sponge | 10D，τ_eff = τ(1+10σ)，σ 二次升幂 |
| 起振 | 入口横向正弦播种 2 周期（St_seed=0.16，幅值 0.1·u_in） |
| 力测量 | Ladd MEM（compute_obstacle_forces） |
| St 测量 | 升力 Hann 窗 FFT 峰值（抛物线插值）+ 滞回零交叉复核 |

**参考值**（`case.json` ref，R2 已仲裁）：

| 量 | 参考值 | 来源 |
|----|--------|------|
| Cd | 1.48 | Norberg (1993), JWEIA 49:187-196, Table 2 p.194（Re=100，Re=80/120 内插） |
| St | 0.147 | 2D 数值簇：arXiv 2411.03124v4 Table 1（'Present' 0.147 / Sohankar et al. 1998 0.147，VERIFIED_TABLE） |
| Cd（交叉核对，不计分） | 1.488 | Okajima (1982), JFM 132:209-227, Fig. 8 |

> St 参考值说明：Norberg 1993 实验 St≈0.125 为 3D 风洞值；本求解器为 2D D2Q9（深度平均），
> 按仓内 VERIFIED_TABLE 纪律须对 2D 数值参考计分（`case.json` ref_correction 已显式记录，非篡改）。

## ② 怎么做的

1. **接力**：`git merge --no-edit agent/m31822`（m31822 独立验证 PASS：Cd 1.98% / St 1.50%）。
2. **复跑**：经计算递交门（run_compute）递交全量运行（repo=TensorLBM, ref=main, 32 核,
   上限 7200s，不指定节点）：`PYTHONPATH=src python3 benchmarks/LBM-SQUARE-CYL-RE100-NORBERG/run.py --case benchmarks/LBM-SQUARE-CYL-RE100-NORBERG/case.json --out runs/LBM-SQUARE-CYL-RE100-NORBERG`。
3. **判定**：`make_verdict.py` 由 results.json + case.json 零手抄生成 verdict.json
   （含 8% 基准容差与 5% 本单验收门双重判定）。
4. **固化**：四件套 case.json + run.py + results.json + verdict.json 落库
   `benchmarks/LBM-SQUARE-CYL-RE100-NORBERG/`；`benchmark_case.json` 登记仓根索引
   （tools/benchmark_registry.py）；README 定量验证表登记。
5. **回归**：`tests/test_square_cyl_norberg.py`（5 passed）确认求解链与参考值一致性。

## ③ 计算结果

| 量 | got | ref | 相对误差 | 8% 基准容差 | 5% 验收门 |
|----|-----|-----|----------|--------------|-----------|
| Cd | 1.5093 | 1.48 | 1.98% | PASS | PASS |
| St | 0.1492 | 0.147 | 1.50% | PASS | PASS |
| St（零交叉复核） | 0.1498 | — | — | — | — |
| Cl 幅值 | 0.2868 | — | — | — | — |

运行元数据：finite=True，elapsed=4781.3 s，800×800 格点 × 60000 步。

## ④ 结果图

（见内嵌图：涡量场云图 + Cd/Cl 时程 + 升力谱 + Cd 收敛，全部由 make_figures.py 从
series.npz / field.npz 程序化生成。）

## ⑤ 注意点

- **2D/3D 参考值纪律**：St 对 3D 实验值 0.125 的偏差（19.4%）是物理性的
  （未解析展向三维效应），不计分；计分参考为 2D 数值簇 0.147。
- **集群摩擦**：历史多轮复跑遭遇 glibc 堆损坏崩溃与 staging 卡死（m30277/m31822 记录）；
  本单复跑经计算递交门走 GitHub main 检出（规避 stage_dir 直传问题）。
- **确定性**：D2Q9 MRT 在固定参数/播种下确定性，复跑与 R1（cj7482）应在舍入级一致。
- **适用范围**：本基准验证 2D 深度平均 LBM 的钝体涡街预测（Re≈100 层流带）；
  不覆盖 3D 展向效应与湍流带（Re>~200 需 3D 求解器与相应参考）。

## ⑥ 误差判定

- **Cd**: |1.5093 − 1.48| / 1.48 = **1.98%** → < 3%（< 5% 验收门 ✅，< 8% 基准容差 ✅）
- **St**: |0.1492 − 0.147| / 0.147 = **1.50%** → < 3%（< 5% 验收门 ✅，< 8% 基准容差 ✅）

**显式回答**：两个关键量相对误差均 **< 3%**（Cd 1.98%、St 1.50%），
同时满足 5% 验收门与 8% 基准容差 → **PASS**。
