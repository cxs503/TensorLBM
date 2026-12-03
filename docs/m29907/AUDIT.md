# m29907 交差审计：m29898 Zou/He 通道进出口重构（XVAL-LBM-ZOU-HE-CHANNEL-INLET-OUTLET-RECONSTRUCTI）

**审计类型**：board-audit（交差核验单，非重做）
**被审对象**：m29898（XVAL-LBM-ZOU-HE-CHANNEL-INLET-OUTLET-RECONSTRUCTI·TensorLBM，已 succeeded，PR #3269 merged）
**审计日期**：2026-12-03
**裁定**：**L4**（基准验证：完整算例 + 误差分析 + 可复现）

---

## ① 取证（逐项核验）

### 三件套（run_artifacts / benchmark / repro_cmd）——全部真存在

| 交付物 | 核验结果 |
|---|---|
| **run_artifacts** | `docs/m29898/evidence/results.json` 存在，sha256=`03fac593a791109f598e6883a78b7a7340f85a4e68d57f53da9e3c84eac42339`，与 case.json/verdict.json 声明逐字节一致；`xval/.../results.json` 同内容 |
| **benchmark** | `docs/m29898/benchmark.json`：ref（解析 Poiseuille u_max=3.418079e-03）vs got（dp_max=0.040395, mass_err=4.07e-07, l2=1.37e-04）数值对照完整 |
| **repro_cmd** | `docs/m29898/repro_cmd`：`python3 docs/m29898/run.py`——**已实际执行**，退出码 0，PASS（dp_max=0.040395, mass_err=4.067e-07），数值与入库工件一致 |

### 基准裁判（tensor_benchmark_cases 唯一裁判）

```sql
SELECT case_name, metric, tolerance FROM tensor_benchmark_cases
WHERE anchor_slug='XVAL-LBM-ZOU-HE-CHANNEL-INLET-OUTLET-RECONSTRUCTI';
-- Zou/He Pressure-Driven Channel Flow
-- metric: max relative error (dp_max) vs analytic Poiseuille; mass conservation error
-- tolerance: <15% (accuracy); <1% (mass)
```

| 指标 | got | 容差 | 判定 |
|---|---|---|---|
| dp_max | 0.040395（4.04%） | <15% | **PASS** |
| mass_err | 4.0668598734700266e-07 | <1% | **PASS** |

### 报告六段（tensor_reports id=27239）

①案例介绍 / ②怎么做的 / ③计算结果 / ④结果图 / ⑤注意点 / ⑥误差判定——**六段齐全**，数字程序化注入（零手抄）。

### 实现与集成（非占位）

- `src/tensorlbm/boundary/boundaries.py`：`zou_he_inlet_pressure`（L119-158）、`zou_he_outlet_pressure`（L160-193）、`apply_zou_he_pressure_channel_boundaries`（L354-383）——真实 Zou/He 公式实现（非 placeholder，已读源码确认）。
- `pytest tests/test_zou_he_channel_reconstruction.py` → **6 passed**（已实际执行）。
- 平台侧集成：`app/backend/services/generic_run.py`（zou_he_outlet_pressure 引用）、`app/backend/schemas/solver.py`（zou_he 模式）——grep 复核存在。

## ② 判级（L0-L5，按功能实质）

| 级 | 判据 | 本单 |
|---|---|---|
| L2 独立功能 | 真代码（输入→计算→输出） | ✅ 真实 Zou/He BC 实现 |
| L3 系统集成 | 接入主求解器/平台 | ✅ app/backend + tests 真调用 |
| L4 基准验证 | 完整算例 + 误差分析 + 可复现 | ✅ case.json + benchmark.json + repro_cmd（已复现） |
| L5 科研工程 | 新方法/文献锚 | ⚠️ 本单为既有方法（Zou & He 1997）的验证，非新科研成果 |

**裁定：L4**（附百页报告不改变级别；级别=功能实质）。

## ③ 落表

```sql
INSERT INTO tensor_maturity_verdicts (repo, scope, mission_id, level, evidence, verdict_by)
VALUES ('TensorLBM', 'm29898 XVAL-LBM-ZOU-HE-CHANNEL-INLET-OUTLET-RECONSTRUCTI',
        29907, 4, '<evidence json>', 'board-audit');
-- id=1180, gate_state=pending（待本审计单 succeeded 后由 maturity_gate 自动裁定）
```

**gate 模拟**：`maturity_gate.judge(4, evidence, 'TensorLBM', 29907)` → **gate_level=4，无降级理由**（impl_files 存在+非占位、entry 存在、run_artifacts 存在、integration_callers grep 通过、benchmark 有数值、repro_cmd 可复现）。

## ④ 审计发现（注意点）

1. **平台侧 L4 独立复核缺口**：`/api/v1/tensor/bench/l4-verdict/29898` 返回 `CLAIMED_NOT_PROVEN`（tensorbench_results 无行）——平台尚未独立重算该基准。本审计按任务指令以 `tensor_benchmark_cases` 为唯一裁判（got 在容差内），且已独立重跑复现（repro_cmd 可执行、数值一致），故不构成降级；但建议平台后续补录 tensorbench_results 行以闭环 L4。
2. **integration_callers 行号微差**：m29898 声明 generic_run.py 行号 [32,199,376,426,435]，实测 [32,199,376,425]（425 行为 `zou_he_pressure_inlet`）；符号引用真实存在，不构成降级。
3. **dp_max 指标定义**：m29898 的 dp_max=max(|got-ana|)/max(|ana|)=4.04%；逐点最大相对误差 max_rel_error=12.10%。两者均 <15%，基准判据通过（无论采用哪种定义）。
4. **近壁第一格误差**（y=1, 12.10%）：半程反弹壁面格固有离散误差，属预期。

## ⑤ 验证记录

- `python3 docs/m29898/run.py` → PASS（dp_max=0.040395, mass_err=4.067e-07）——repro_cmd 可执行性实证
- `pytest tests/test_zou_he_channel_reconstruction.py` → 6 passed
- `sha256sum docs/m29898/evidence/results.json` → 03fac593a791109f…（与声明一致）
- `grep -rn "zou_he" app/backend/` → 平台侧引用存在
- `maturity_gate.judge(4, evidence)` → gate_level=4（模拟裁定）
- 报告已发布：tensor_reports id=27260（本审计单）
