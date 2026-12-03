# m29899 — XVAL-LBM-HUANG2007-CONTACT-ANGLE-INVERSION 证据指针（返修轮3）

本文件是审计/达标复核的证据索引。所有路径相对仓库根；数字全部来自运行工件，零手抄。

## L2 独立功能

| 键 | 路径 | 说明 |
|---|---|---|
| impl_files | `src/tensorlbm/contact_angle_inversion/calibration.py` | 标定扫描 + cos 空间分段线性拟合 + 反解（calibrate/invert/forward/inversion_branches/is_monotone） |
| impl_files | `src/tensorlbm/contact_angle_inversion/closure.py` | 闭环审计算子（round-trip 自洽性 vs 独立测量判据） |
| impl_files | `src/tensorlbm/contact_angle_inversion/subcell.py` | 亚格子相位敏感性算子 |
| impl_files | `src/tensorlbm/contact_angle_inversion/synthetic.py` | 解析圆帽合成场（测量算子误差预算用，无 LBM） |
| impl_files | `src/tensorlbm/contact_angle_inversion/validate.py` | 验收入口（标定 11 点 + hold-out 4 角 + Young 对照） |
| entry | `src/tensorlbm/contact_angle_inversion/validate.py` | `PYTHONPATH=src python3 src/tensorlbm/contact_angle_inversion/validate.py`（仓库根执行） |
| run_artifacts | `benchmarks/xval_huang2007_contact_angle_inversion/evidence/m29899/validation_result.json` | 集群 cj7216（n330, 8 核, rc=0）真实运行工件：calibration 11 点 + hold-out 4 角 ref/got/error（入口命令写出的入库副本，逐字节一致） |
| run_artifacts | `benchmarks/xval_huang2007_contact_angle_inversion/evidence/m29899/validate_stdout.txt` | 同次运行 stdout（VERDICT: PASS 行） |
| run_artifacts | `benchmarks/xval_huang2007_contact_angle_inversion/evidence/m29899/field_snapshot_fw05241.npy`（+ field_solid_fw05241.npy + field_meta_fw05241.json） | 2000 步松弛密度场快照（报告图 3 数据源；.pt 被 gitignore，故存 .npy） |

## L3 系统集成（主求解器侧真调用）

| 键 | 位置 | 说明 |
|---|---|---|
| integration_callers | `src/tensorlbm/contact_line/engine.py`（WallStepper.__init__） | 新增 `theta_target` + `calibration` 关键字：主求解器步进器内部调用 `from ..contact_angle_inversion import invert` 把目标角反解为 wall_fraction |
| integration_callers | `src/tensorlbm/sc_surface_tension.py`（wall_fraction_from_contact_angle） | SC 润湿公开 API：目标角 → 壁面分数，经 `from .contact_angle_inversion import invert` 真调用 |
| tests | `tests/test_contact_angle_inversion_integration.py` | 7 个断言把 WallStepper.wall_psi / wall_fraction_from_contact_angle 绑定到 invert（非执行即过） |

## L4 基准验证

| 键 | 内容 |
|---|---|
| benchmark | `benchmarks/xval_huang2007_contact_angle_inversion/evidence/m29899/validation_result.json` 的 `test_results`：ref=theta_target，got=theta_measured，error_pct 逐项（判据 <15%；实测 4/4，最大 0.6361%） |
| repro_cmd | `PYTHONPATH=src python3 src/tensorlbm/contact_angle_inversion/validate.py`（仓库根；128x64, R=15, 8000 步/点, 11 标定 + 4 hold-out；集群 8 核约 4-8 min） |

## L5 外部锚点

- Huang, Thorne, Schaap & Sukop, "Proposed approximation for contact angles in
  Shan-and-Chen lattice Boltzmann multicomponent simulations", Phys. Rev. E 76, 066701 (2007)。
- OSS 对标：je-santos/MPLBM-UT `huang2007-contact-angle-inversion`（oss_inventory 盘点，
  BounceBack+G_ads 标定反解，与本模块数学等价）。
- 历史轮次：m17889 独立审计（否定首轮 8/9 自洽性声明）→ m22445 hold-out/非单调性 →
  estimator-budget 误差预算（测量算子偏置 R=15 时 +1.34°@90°，最大 12.87%@R=6）。

## 本单改动清单（最小）

1. `src/tensorlbm/contact_line/engine.py`：WallStepper 新增 theta_target/calibration 关键字（惰性导入防循环）。
2. `src/tensorlbm/sc_surface_tension.py`：新增 wall_fraction_from_contact_angle（Huang-2007 标定反解 API）。
3. `src/tensorlbm/contact_angle_inversion/validate.py`：修复 REPO 路径 bug（parents[2]→parents[3]，原代码把工件写到 src/artifacts 且 sys.path 插入不存在的 src/src）。
4. `tests/test_contact_angle_inversion_integration.py`：新增 7 测试。
5. `benchmarks/xval_huang2007_contact_angle_inversion/evidence/m29899/`：真实运行工件（入库副本；入口命令本地默认写 `artifacts/`，gitignore）。

## 原始归档与报告图复现

归档文件与 #3270 原始入库副本逐字节一致，参见
[迁移台账](../architecture/migrations/m29899-m29907-concurrent-root-handoff-2026-12-04.json)。
从仓库根目录对归档输入离线生成三张图：

```sh
python3 docs/m29899/make_figures.py benchmarks/xval_huang2007_contact_angle_inversion/evidence/m29899 runs/m29899-figures
```
