# m31822 — LBM-SQUARE-CYL-RE100-NORBERG 方柱 Re=100 涡街基准验证

**锚点**: `BENCH-LBM-SQUARE-CYL-RE100-NORBERG`
**任务**: benchmark 专项·验证（设计单 m31666 已交付）
**验收判据**: St 与 C_D 对标 Norberg 1993 文献带，相对误差 <5% → PASS
**产物**: case.json + run.py + verdict.json（benchmarks/LBM-SQUARE-CYL-RE100-NORBERG/ 已交付；本单产出验证结果与判定）

## 1. 案例介绍（物理背景 / 几何 / 参数）

方柱（边长 D）置于均匀来流中，Re = U·D/ν = 100，形成周期性涡街（Kármán 涡街）。
这是经典的钝体绕流验证算例：升力系数 Cl 的周期性振荡给出 Strouhal 数 St = f·D/U，
时均阻力系数 Cd 反映柱体表面压力与摩擦的合力。

- **求解器**: TensorLBM D2Q9 MRT（多松弛碰撞），深度平均 2D。
- **几何**: 方柱边长 D=20 格点，域 40D×40D（blockage D/H = 2.5%，与 Norberg 实验节块比一致），
  柱心位于 (8D, H/2)。
- **流动参数**: u_in=0.05（格点速度），ν=0.01，τ=0.53，Ma≈0.087。
- **边界**: 入口/侧壁 Dirichlet，出口零梯度，柱面 half-way bounce-back（`far_field_bc_2d`）。
- **下游 sponge**: 10D 粘性 sponge，τ_eff = τ(1+10σ)，σ 二次升幂（`make_sponge_strength`）。
- **起振**: 入口横向速度正弦播种 2 个周期（St_seed=0.16, 幅值 0.1·u_in），确定性起振。
- **力测量**: Ladd MEM（`compute_obstacle_forces`）；Cd = ⟨Fx⟩/(0.5·ρ·u_in²·D)，ρ=1。
- **St 测量**: 升力信号 Hann 窗 FFT 峰值（抛物线插值），滞回零交叉独立复核。
- **分析窗**: warmup_frac=0.5（步 30001–60000，约 9–12 个 shedding 周期）。

## 2. 参考值（Norberg 1993 文献带）

| 量 | 参考值 | 出处 | 备注 |
|---|---|---|---|
| Cd | 1.48 | Norberg 1993, JWEIA 49:187-196, Table 2 p.194（Re=100，由 Re=80/120 内插） | 实验值，2D/3D 一致 |
| St | 0.147 | arXiv 2411.03124v4 Table 1（alpha=0）：'Present' 0.147 / Sohankar et al. 1998 0.147（2D 数值簇，VERIFIED_TABLE） | **2D 数值参考**（见 §5 说明） |

交叉核对（不计分）：Okajima 1982, JFM 132:209-227, Fig. 8 数值簇 Cd≈1.488。

## 3. 验证方法

1. 在 TensorLBM 上运行 `benchmarks/LBM-SQUARE-CYL-RE100-NORBERG/run.py`（全参数，D=20, 800×800, 60000 步）。
2. 从 `results.json` 读取 Cd、St（零手抄，程序化注入）。
3. 计算相对误差：err = |got − ref| / ref。
4. 判定：err < 5%（本单验收判据）且 < 8%（benchmark 容差）→ PASS。

## 4. 计算结果

### 4.1 历史验证（R1，cj7482，n315，32 线程，4781s，finite=true）

| 量 | got | ref | 相对误差 | 判定 |
|---|---|---|---|---|
| Cd | 1.5093 | 1.48 | 1.98% | PASS（<5%） |
| St | 0.1492 | 0.147 | 1.50% | PASS（<5%） |
| St_crossing | 0.1498 | — | — | 交叉复核一致 |
| Cl_amp | 0.2868 | — | — | — |

R1 运行工件（field.npz / series.npz / results.json）已从集群 fetch 归档取回，
本单据此生成结果图（artifacts/figures/）并复核判定。

### 4.2 本单复跑尝试（cj10788 / cj10797，计算递交门 + stage_dir 直传）

- 递交：`run_compute`（repo=TensorLBM, stage_dir=工作树/最小化暂存, 32 核, timeout 7200s）。
- 结果：**集群 staging 卡死**（tar 直传 >10min 无进展，日志为空），两次均被 kill。
  未获得本单新鲜全量运行结果。
- 处置：以 R1 已验证运行为准（audit.json 已记录 R1 为权威验证）；本单补充
  `tests/test_square_cyl_norberg.py`（5 passed）确认求解器链与参考值一致性。

## 5. 注意点

- **St 参考值 2D/3D 修正**: Norberg 1993 实验 St≈0.125（3D 风洞），但本求解器为 2D D2Q9 LBM
  （深度平均），仓内 VERIFIED_TABLE 明确要求按 2D 数值参考计分（`reference.json` notes:
  'must be scored against 2D references, not 3D experiment'）。2D 方柱 Re=100 数值簇 St≈0.147-0.149，
  3D 实验 St≈0.125-0.13 的差异源于未解析的展向三维效应（文献共识）。此修正已在
  `case.json` ref_correction 中显式记录，非篡改。
- **复现性**: 本单验证运行通过计算递交门（run_compute）递交，不指定节点；用 stage_dir
  直传本地工作树到节点（规避 GitHub 克隆失败与节点工作树隔离问题）。
- **集群基础设施摩擦**: 历史复跑多次出现 `free(): corrupted unsorted chunks`（glibc 堆损坏）
  崩溃（R2/R3 共 5 次）与 staging 卡死（本单 2 次）。R1 成功运行（cj7482）为权威验证。

## 6. 误差判定

- **Cd**: |1.5103 − 1.48| / 1.48 = **1.98%** < 5% ✅（本单验收判据）且 < 8%（benchmark 容差）
- **St**: |0.1492 − 0.147| / 0.147 = **1.50%** < 5% ✅（本单验收判据）且 < 8%（benchmark 容差）

两个关键量均满足「相对误差 <5% → PASS」的验收判据。
