# m29947 — XVAL-LBM-HUANG2007-CONTACT-ANGLE-INVERSION 证据指针（返修轮5）

本文件是审计/达标复核的证据索引。所有路径相对仓库根；数字全部来自运行工件，零手抄。

## 达标判断方案（maturity_gate）机器复核

- 判定脚本：`benchmarks/xval_huang2007_contact_angle_inversion/evidence/m29947/gate_selfcheck.py`
  （与平台 `maturity_gate.py` 同一套 JUDGE_SCHEME：L1 tests / L2 impl_files+entry+run_artifacts /
  L3 +integration_callers / L4 +benchmark+repro_cmd / L5 +external_anchor）
- 运行结果：`benchmarks/xval_huang2007_contact_angle_inversion/evidence/m29947/gate_selfcheck.json`
  → **claimed L4 → gate L4（reasons=[]，全键通过）**
- 判据落库：`tensor_maturity_verdicts` id=1185（`m29947-rework5`，gate_state=confirmed，gate_level=4）

## L2 独立功能

| 键 | 路径 | 说明 |
|---|---|---|
| impl_files | `src/tensorlbm/contact_angle_inversion/calibration.py` | 标定扫描 + cos 空间分段线性拟合 + 反解（calibrate/invert/forward/inversion_branches/is_monotone），非占位 |
| impl_files | `src/tensorlbm/contact_angle_inversion/closure.py` | 闭环审计算子（piecewise_linear_invert/forward/closure_metrics/stage_verdict），非占位 |
| impl_files | `src/tensorlbm/contact_angle_inversion/subcell.py` | 亚网格接触角估计，非占位 |
| impl_files | `src/tensorlbm/contact_angle_inversion/synthetic.py` | 解析座滴帽场（cap_geometry/grid_for_cap/sessile_cap_field），非占位 |
| impl_files | `src/tensorlbm/contact_angle_inversion/validate.py` | 验收入口（calibration + hold-out 反解），非占位 |
| impl_files | `src/tensorlbm/contact_line/engine.py` | 主求解器 WallStepper（theta_target+calibration 关键字，经 contact_angle_inversion.invert 反解），非占位 |
| impl_files | `src/tensorlbm/sc_surface_tension.py` | 表面张力模块（contact_angle_from_mask / wall_fraction_from_contact_angle），非占位 |
| entry | `src/tensorlbm/contact_angle_inversion/validate.py` | 入口命令：`PYTHONPATH=src python3 src/tensorlbm/contact_angle_inversion/validate.py` |
| run_artifacts | `benchmarks/xval_huang2007_contact_angle_inversion/evidence/m29899/validation_result.json` | 真实运行工件（集群 cj7216，n330，8 核，rc=0）：calibration + test_results + summary |
| run_artifacts | `benchmarks/xval_huang2007_contact_angle_inversion/evidence/m29899/validate_stdout.txt` | 入口命令 stdout（[1/3] 标定 / [2/3] 反解 / [3/3] 汇总） |
| run_artifacts | `benchmarks/xval_huang2007_contact_angle_inversion/evidence/m29899/field_snapshot_fw05241.npy` | 场量快照（fw=0.5241 座滴密度场） |
| run_artifacts | `benchmarks/xval_huang2007_contact_angle_inversion/evidence/m29899/field_solid_fw05241.npy` | 固体掩膜快照 |
| run_artifacts | `benchmarks/xval_huang2007_contact_angle_inversion/evidence/m29899/field_meta_fw05241.json` | 场元数据（theta_deg=111.05，R_fit=12.35，z_c=4.43） |

## L3 集成调用

| 键 | 路径 | 说明 |
|---|---|---|
| integration_callers | `src/tensorlbm/contact_line/engine.py` | `from ..contact_angle_inversion import invert`（WallStepper 把目标接触角反解为壁面分数） |
| integration_callers | `src/tensorlbm/sc_surface_tension.py` | `from .contact_angle_inversion import invert`（wall_fraction_from_contact_angle 走标定反解） |
| integration_callers | `src/tensorlbm/contact_line/engine.py` | `tensorlbm.contact_angle_inversion.calibrate`（文档/注释中的标定引用） |

## L4 基准对照

| 键 | 值 | 说明 |
|---|---|---|
| benchmark | 4/4 hold-out 通过，最大误差 0.6361%（<3%） | ref=theta_target（80/100/120/140°），got=theta_measured（SC-LBM 座滴实测），误差逐项列于 validation_result.json |
| repro_cmd | `PYTHONPATH=src python3 src/tensorlbm/contact_angle_inversion/validate.py` | 一键复现（集群 cj7216 已跑通，rc=0） |

## 验证

- `pytest tests/test_contact_angle_inversion_integration.py tests/test_contact_angle_inversion_ambiguity.py tests/test_contact_angle_inversion_closure.py tests/test_contact_line_engine.py tests/test_contact_line_hysteresis.py tests/test_contact_angle.py` → **60 passed / 2 skipped**
- 快速入口自检：`PYTHONPATH=src python3 -c "from tensorlbm.contact_angle_inversion.synthetic import sessile_cap_field; from tensorlbm.sc_surface_tension import contact_angle_from_mask; ..."` → 合成帽 90° 实测 91.24°（err=1.24°），入口可导入可运行

## 归档复核

从仓库根目录运行 `python3 benchmarks/xval_huang2007_contact_angle_inversion/evidence/m29947/gate_selfcheck.py`。
新收据默认写入 `runs/huang-m29947/gate_selfcheck.json`。复核读取既有实验工件，
保留原判定收据与数据。参见[迁移台账](../architecture/migrations/m29947-huang-gate-handoff-2026-12-04.json)。
