# LBM-IB3D-MDF-SPH-RE200-D12

3D 漫散界面多重直接力（MDF）IB-LBM 球绕流，Re=200、D=12、周期 Galilean 盒。
同时用**周期盒动量平衡 drive 口径**与**标记力 marker 口径**验收阻力系数 Cd，
对标 Schiller-Naumann 关联式（Clift, Grace & Weber 1978）。

## 结论（round 2, mission 33192）

**FAIL** — 双口径均超 8% 容差，根因已用证据锁定：

| 量 | got (R2 复现) | ref (S-N@Re=200) | rel_error | ≤8% |
|---|---|---|---|---|
| Cd_drive | 0.897672 | 0.805615 | +11.43% | ❌ |
| Cd_marker | 0.490895 | 0.805615 | -39.07% | ❌ |

### 根因（三证据链）

1. **边界层欠分辨**：D=12/Re=200 的边界层厚度 δ≈D/√Re≈0.85 格 < 1 格，
   IB 4 点核（支撑 2 格）无法分辨。流体在球面标记处速度 ~0.0265（半自由流），
   MDF 需施加 2.6× 理想力修正，产生大扰动。
2. **MDF 算子不稳定**：642 个 icosphere 标记间距 ~0.9 格，
   `A = ds·KKᵀ`（标记-标记重叠，面积加权）出现**负特征值 -0.0038**，
   固定点迭代 `(I−A)` 谱半径 **1.0038 > 1** → 标记力振荡（-5.3..+6.0）。
   新增回归测试 `tests/test_ibm3d_mdf_resolution_stability.py` 锁定该阈值
   （标记间距 ≥ 2 格才稳定；D=28 时 min eig(A)=+0.0775，稳定）。
3. **系统不收敛 + 阻塞效应**：12000 步长跑 Cd_drive 持续下降（末步 0.46）、
   Cd_marker 振荡，双口径不闭合；即使 D=28 可分辨（marker 口径 -5.8% 达标），
   drive 口径仍 +12.5%（周期盒 28.6% 阻塞使阻力高于无界 S-N 参考），超 8% 容差。

### 所需条件（下轮建议）

- **加密网格至 D ≥ 27**（标记间距 ≥ 2 格，MDF 稳定阈值）重跑；
- **扩大周期盒**（lateral_D ≥ 7）将阻塞降至 <15%，使 drive 口径落入 8% 容差；
- 若需在 D=12 达标：引入自适应加密（AMR）或更高阶 IB 核（6 点）分辨 0.85 格边界层。

## 一键复现

```
PYTHONPATH=src python3 benchmarks/LBM-IB3D-MDF-SPH-RE200-D12/run.py \
    --stage physics --impl mdf --kernel peskin4pt --n-iter 5 \
    --diameter 12 --re 200 --speed 0.05 --lateral 3.5 --streamwise 4.0 \
    --depth 3.0 --max-steps 6000 --out runs/lbm_ib3d_mdf_sph_re200_d12
```

复用 `benchmarks/xval_ib3d_diffuse_interface_mdf/run_xval.py --stage physics`
（TensorLBM 现有 MDF 算子 + solver3d 流步 + drive 反馈）。
计算 ~148 s（8 torch 线程，loongarch64 节点 m22，作业 cj13013）。

## 文件

- `case.json` — 案例规格（机器入表）
- `run.py` — 一键复现入口（转发 run_xval.py，读回 JSON 打印双口径误差）
- `make_figures.py` — 从工件生成报告图（零手抄）
- `post_report.py` — 构建并发布论文级报告（数字程序化注入，图量化 PNG 内嵌）
- `verdict.json` — PASS/FAIL 判定（round 2）
- `evidence/m33171/physics_*.json` — R1 物理阶段完整工件（history 60 点）
- `figures/` — 报告图（Cd 历史 / 滑移残差 / 末步 |u| 中面）
- `runs/lbm_ib3d_mdf_sph_re200_d12/field_final.npy` — 末步场 (rho,ux,uy,uz)（不上 GitHub）
- `tests/test_ibm3d_mdf_resolution_stability.py` — R2 新增回归测试（MDF 分辨率稳定性）

## 参考值核对

S-N(Re=200) = 24/200·(1+0.15·200^0.687) = **0.8056146866904639**，
本环境独立复算与 spec 逐位一致（rel 差 0.0）；交叉核对 S-N(0.681)=0.7842。
设计值无误，未改参考值/未放宽容差/未改测试。
