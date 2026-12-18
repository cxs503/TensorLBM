# LBM-FRAZIL-KD-VISCOSITY-SWEEP

Frazil 悬浮液 Krieger-Dougherty 粘度律四档独立校验（benchmark 专项，锚点
BENCH-LBM-FRAZIL-KD-VISCOSITY-SWEEP，mission 33169，round 1）。

## 物理

Frazil（碎冰）悬浮液的有效粘度采用 Krieger-Dougherty (1959) 硬球悬浮液闭式：

    mu_r(phi) = (1 - phi/phi_max)^(-[eta]*phi_max),   phi_max = 0.60, [eta] = 2.5

phi 趋近 phi_max 时粘度发散（粘度跳变窗口）。本 benchmark 对
phi = 0.1 / 0.2 / 0.3 / 0.4 四档，把 TensorLBM 仓内实现
（`tensorlbm.frazil_rheology.relative_viscosity_krieger_dougherty`，float64）
与**独立转写**的闭式（来自 case.json 的 `independent_formula`，不经过仓内代码）
逐点比较，并做 Einstein (1906) 稀薄极限校验（K-D 在 phi=0 处的斜率必须等于
[eta]=2.5，相对容差 1e-3）。

纯闭式求值，无 LBM 模拟，CPU 耗时 < 1 min。

## 一键复现

    PYTHONPATH=src python3 benchmarks/LBM-FRAZIL-KD-VISCOSITY-SWEEP/run.py \
        --phi 0.1,0.2,0.3,0.4 --phi-max 0.6 --intrinsic 2.5 \
        --out runs/lbm_frazil_kd_viscosity_sweep

产物：`runs/lbm_frazil_kd_viscosity_sweep/results.json`（原始数据，零手抄）+
本目录 `verdict.json`（PASS/FAIL 判定）。退出码 0=PASS，1=FAIL。

## 判定

- 四档 mu_r 相对误差全部 ≤ 10%（rel_tol）→ 本单实测 0.0（机器精度）。
- Einstein 极限斜率校验 ≤ 1e-3 → 本单实测 2.1e-6。
- 稀薄线性律 1+[eta]*phi 在 phi=0.1 处与 K-D 偏差 5.16%：预期行为
  （稀薄律仅适用 phi ≲ 0.05），仅记录、不作门。

## 参考值核对（step 0）

四个设计参考值在环境内用闭式独立复算，全部与机器精度一致，无需修正。
出处：Krieger & Dougherty (1959), Trans. Soc. Rheol. 3:137；W9-1215 物理根
见仓内 docs 的 frazil 流变文档。
