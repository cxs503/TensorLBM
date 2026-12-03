# 交差审计 m29695（XVAL-LBM-AVERAGE-SURROUND-INIT · TensorLBM）——verdict L4 落表 id=1149

审计单 m29756（board-audit，2026-12-03）。对象=m29695（第 2 轮，succeeded，PR #3239 已并 main b8685e9a6）。
**结论：验收三件套全部核真，判级 L4（基准验证），verdict id=1149 已落表（gate_state=pending，待 maturity_gate 机器复核）。**

## ① 案例介绍（物理背景/几何/参数）

被审交付：TensorLBM 自由面 LBM 中 INTERFACE 新生单元（born-cell）的出生态初始化，对照 OSS
`Maarten-vd-Sande/lbm @573a01c lbm/update_types.py::average_surround`（waLBerla EquilibriumRefilling /
Körner 2005 / Thürey 2007 谱系）做逐单元 float64 字面转写交叉验证。m29695 的实质工作=把 m17768
回退掉的 `init_mode` 出生态接线恢复到 main（`_init_new_2d` 统一走 `birth_population`，`init_mode`
覆盖 `refill_policy`），并在 HEAD 上重生成全部工件。

| 参数 | 值 |
|---|---|
| 格子/模板 | D2Q9（c_s²=1/3），τ=0.8（ν=0.1） |
| 算例 | 13×13 算子 patch（4 对比工况+孤立单元）+ 2D dam break 32×64×160 步 / 64×128×80 步 |
| 判据 | 对标误差 <15%（owner 精度标准）；基准=tensor_benchmark_cases id=62 |

## ② 怎么做的（审计方法/流程/工具链）

1. **取证**：tensor_dev_missions(29695) result/pr_gate、tensor_benchmark_cases(id=62)、tensor_reports(id=26970)、
   被审工作树 /root/tp-agent/work/m29695（HEAD 2cf2ae62e）、main 工作树 m29756（HEAD b8685e9a6）。
2. **独立复算（全部在 main b8685e9a6 上重跑，非信报告自述）**：
   - `PYTHONPATH=src python -m pytest tests/test_free_surface_init_modes_xval.py -q` → **14 passed**（5.26 s）；
   - 回归面 `test_free_surface_filllevel_reconstruct_refill.py + test_free_surface_dispersion.py` → **35 passed**；
     `test_lng_sloshing.py + test_wave_tank2d_tank.py` → **39 passed**；
   - `PYTHONPATH=src python development/experiments/xval_average_surround_init/run_xval.py` → **exit 0，11.9 s**。
3. **四方数值闭合**：工件 xval_results.json ↔ DB 基准 case id=62 ↔ 报告 id=26970 ↔ 审计重跑，逐项一致（见 ③⑥）。
4. **落表**：verdict id=1149（level=4，evidence 九键全真指针），maturity_gate 30 min 周期机器复核。

## ③ 计算结果（数字表，程序化注入自 xval_results.json，零手抄）

### 算子级（ref=OSS 字面转写 float64；got=TensorLBM birth_population）

| case | 活跃邻 | ref rho | got rho (avg) | rel_f (avg) | 判定 | got rho (fixed) | rel_f (fixed) | 判定 |
|---|---|---|---|---|---|---|---|---|
| C1_homogeneous | 3 | 1.000 | 1.000000 | 2.40e-08 | PASS | 1.000000 | 2.40e-08 | PASS |
| C2_pressure_gradient | 3 | 1.002 | 1.002000 | 2.40e-07 | PASS | 1.000000 | 2.00e-03 | PASS |
| C3_density_contrast | 3 | 1.300 | 1.300000 | 4.66e-08 | PASS | 1.000000 | 2.31e-01 | FAIL |
| C4_multiphase_like | 3 | 0.500 | 0.500000 | 2.43e-08 | PASS | 1.000000 | 1.00e+00 | FAIL |

### 系统级（2D dam break）

| grid | steps | mode | births | inventory | rel drift | front | iface | finite |
|---|---|---|---|---|---|---|---|---|
| 32x64 | 160 | legacy | 6 | 300.102676 | 3.42e-04 | 16 | 37 | True |
| 32x64 | 160 | fixed_rho | 6 | 300.102692 | 3.42e-04 | 16 | 37 | True |
| 32x64 | 160 | average_surround | 6 | 300.102676 | 3.42e-04 | 16 | 37 | True |
| 64x128 | 80 | legacy | 0 | 1271.284538 | 2.24e-04 | 31 | 72 | True |
| 64x128 | 80 | fixed_rho | 0 | 1271.284538 | 2.24e-04 | 31 | 72 | True |

### Verdict（审计重跑，main b8685e9a6）

- operator max rel_f（average_surround）= **2.399e-07** → PASS（<0.15）
- operator max rel_f（fixed_rho）= **1.000e+00** → FAIL（>0.15，多相类密度对比下，honest 记录）
- system front max rel diff（跨模式）= **0.00%**
- system inventory max rel drift = **3.42e-04**
- all finite = **True**；runtime 11.9 s

## ④ 结果图

被审工件 `xval_ref_vs_got.png`（born-cell 分布函数 vs OSS 参考 + dam-break 前锋演化；
审计注：该图与被审工作树 m29695 一致，但**未随 PR #3239 并入 main**——见 ⑤ 注意点）。
本单为纯审计/核验任务，无新算例，不生成新图；下图即被审交付的对照图。

![xval_ref_vs_got](fig_xval_ref_vs_got.png)

## ⑤ 注意点（踩坑/局限/适用范围）

1. **工件缺口（非阻断）**：`xval_ref_vs_got.png` 与 `xval_run.log` 存在于被审工作树 m29695
   （分支提交 2cf2ae62e），但 merge #3239 落 main 时未带上（main 仅含 xval_results.json + xval_tables.md；
   2cf2ae62e 非 b8685e9a6 祖先，系 squash 式 merge-master）。数值闭合不受影响（全部数字在 json/md 内且已重跑复现），
   但建议后续补推两工件。
2. **fixed_rho 模式 FAIL 是 honest 记录**：多相类密度对比（C4，ref rho=0.5）下 fixed_rho 出生态 rel_f=1.00，
   超出 15% 判据——被审报告如实标注，基准 case 亦如实记录；本锚点验收模式=average_surround（PASS）。
3. **conversion 出生点为死代码**（to_iface 恒全 False，被审报告 §2 自述）：系统级对比实际由 envelope 出生点承载，
   属 m17605 起沿用的诚实范围限定。
4. **64×128 窗口内无 birth 发生**（80 步内前锋未推进到出生区）：被审报告按局限而非通过处理，审计认可。
5. 审计独立性限制：未重跑 3D/MPI 重测试面（被审报告声明超本地预算）；2D 消费面（唯一 import
   free_surface_lbm_2d 的文件集）已全绿复跑。

## ⑥ 误差判定（关键量 vs 基准 id=62，逐项）

| 关键量 | 基准/判据 | 工件值 | 审计重跑值 | 误差 | <3%？ |
|---|---|---|---|---|---|
| operator max rel_f（average_surround） | <15%（owner 标准） | 2.40e-07 | 2.399e-07 | 工件↔重跑 0.00%（bit 级一致） | **是**（2.4e-07 ≈ 0.000024% ≪ 3%） |
| operator max rel_f（fixed_rho） | <15% | 1.00 | 1.000 | 0.00% | 否（100% ≫ 3%，honest FAIL，非本锚点验收模式） |
| system front max rel diff（跨模式） | 报告自洽 | 0.00% | 0.00% | 0.00% | **是** |
| system inventory max rel drift | 守恒量漂移 | 3.42e-04 | 3.42e-04 | 0.00% | **是**（0.034% < 3%） |
| 测试面 | 14 xval + 74 回归 | 报告称全绿 | 14+35+39 全绿（main 重跑） | — | 是 |

**显式回答**：本锚点验收量（average_surround 模式对标 OSS 参考）误差 2.40e-07，**<3%：是**（且 ≪ 15% 判据）；
守恒量漂移 3.42e-04（0.034%），**<3%：是**。fixed_rho 模式 1.00 为如实记录的对照失败，不属本锚点验收判据。

## 判级依据（L4）

L4=基准验证（完整算例+误差分析+可复现）：完整算例（4 对比工况+孤立单元+2 网格系统级）✓；
误差分析（ref vs got 逐项+速度幅值/密度对比/网格三组敏感性）✓；可复现（repro_cmd 在 main 重跑 exit 0，
14 测试+74 回归全绿）✓。不判 L5：被审交付自述且审计确认=恢复已验证的 init_mode API，非新科学方法。
