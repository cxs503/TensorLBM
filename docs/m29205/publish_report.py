#!/usr/bin/env python3
"""m29205 audit: publish the paper-level audit report for m21235."""
import base64
import json
import os
import subprocess

TOKEN = open("/tmp/token.txt").read().strip() if os.path.exists("/tmp/token.txt") else os.environ.get("TOKEN", "")
BASE = os.environ.get("TENSOR_API_BASE", "http://127.0.0.1:8001/api/v1")

png_b64 = open("docs/m29205/fig_audit_m21235.b64").read()
nums = json.load(open("docs/m29205/nums_r4.json"))

def g(arm, eps, key):
    return float(nums[f"{arm}_{eps}"][key])

md = f"""# 交差审计 m21235：XVAL-LBM-PER-STEP-SETUP-HOOK-AND-MASK-BLEND（R4 运动亚格子壁）

**审计单**: m29205（board-audit）· **被审计单**: m21235（succeeded，auto-approve，fail_stage=budget_exhausted+forced_finish）
**锚点**: XVAL-LBM-PER-STEP-SETUP-HOOK-AND-MASK-BLEND · **仓**: TensorLBM · **verdict**: id=1007, level=3, verdict_by=board-audit

## ① 案例介绍（物理背景/几何/参数）

锚点主题=把 loliverhennigh/Lattice-Boltzmann-fluid-flow-in-Tensorflow 的 per-step-setup-hook + mask-blend 边界做法移植进 TensorLBM 并做解析验证。R3（m21073）已闭合**静止**亚格子壁，留下两个洞：(a) **运动**亚格子壁（partial_cell_layer 的 Noble-Torczynski 动量项 6·w_i·(c_i·u_w)，经 velocity=... 可达）从未被测量，只有"moving≠stationary"冒烟单测；(b) per-step 钩子从未与亚格子掩膜联用。m21235（R4）对两者做解析 Couette 验证，并修 R3 钉住的 solid-limit xfail。

几何（predeclared_r4_moving.json，frozen_before_measurement=true，frozen_at_utc=2026-11-15T02:40:00Z）：平面 Couette，**下壁**以 U 运动、上壁静止；row 0 全固、row 1 部分饱和（低面为固）、界面 y_b=0.5+eps_s、顶 y_t=ny-1.5、H=y_t-y_b；解析解 u(y)=U·(y_t-y)/H。参数：tau=0.8（敏感性 0.7/0.9）、eps_s∈{0.25,0.5,0.75,1.0}、ny∈{16,24}、nx=8、U=0.02、Ma=0.034641、float64；停止规则=12 个瞬态 e 折时间+200 步。四臂：naive_eps / nt_pre / nt_post（库默认）/ staircase。判据：内部目标 profile L2<3%，owner 上限 15%（feature_ledger acceptance="<15%"）。

## ② 怎么做的（审计方法/流程/工具链）

1. **DB 取证**（tensorplatform）：tensor_dev_missions id=21235 的 result JSON（含 checks/headline/fail_stage/git_status/server_quality_audit）；tensor_benchmark_cases WHERE anchor_slug='XVAL-LBM-PER-STEP-SETUP-HOOK-AND-MASK-BLEND' → **0 行**；tensor_reports WHERE mission_id=21235 → **0 行**；feature_ledger 锚点行（status=open，acceptance="<15%"）。
2. **git 取证**：m21235 工作树已被平台回收，证据从 main@389e2a863 重建——commit f5c72a87c "m21235: matured mission deliverables"（9 文件 +948/-11），经 PR #2449 与 PR #2651 合入 main。
3. **独立复算**：在 main 上重跑 tests/test_moving_subcell_wall.py（pytest，26.2s）；逐行核 table.csv（30 行）got 值对 predeclared 判据；核 predeclared deliverables 清单 6 项在 main 的在/缺。
4. **未执行**（如实标注 not_run）：run_r4_moving.py 全量扫描重跑（多小时级集群作业，cj3301/cj3304 原工件已在 main，重跑无增量证据价值）。

## ③ 计算结果（数字表，程序化注入自 main 的 table.csv，零手抄）

库默认臂 nt_post 的 profile L2 误差（%）与恢复壁速 u_wall_recovered（/U）：

| eps_s | L2 ny=16 | L2 ny=24 | u_wall ny=16 | 对 15% 上限 |
|---|---|---|---|---|
| 0.25 | {g('nt_post','0.25','l2_16'):.3f} | {g('nt_post','0.25','l2_24'):.3f} | {g('nt_post','0.25','uwall_16'):.3f} | **FAIL（3.2×）** |
| 0.5 | {g('nt_post','0.5','l2_16'):.3f} | {g('nt_post','0.5','l2_24'):.3f} | {g('nt_post','0.5','uwall_16'):.3f} | 过（但>3% 内部目标） |
| 0.75 | {g('nt_post','0.75','l2_16'):.3f} | {g('nt_post','0.75','l2_24'):.3f} | {g('nt_post','0.75','uwall_16'):.3f} | **FAIL** |
| 1.0 | {g('nt_post','1.0','l2_16'):.5f} | {g('nt_post','1.0','l2_24'):.5f} | {g('nt_post','1.0','uwall_16'):.6f} | 过（位级 solid limit） |

对照臂（eps_s=0.25，ny=16/24）：nt_pre L2={g('nt_pre','0.25','l2_16'):.2f}/{g('nt_pre','0.25','l2_24'):.2f}（最差臂）；naive_eps L2={g('naive_eps','0.25','l2_16'):.2f}/{g('naive_eps','0.25','l2_24'):.2f}。mass_rel_drift 全表 ~1e-13，finite 全 True。

**测试复跑（main@389e2a863，本审计执行）**：tests/test_moving_subcell_wall.py → **1 failed, 4 passed**。失败=test_per_step_hook_drives_a_sub_cell_wall（tests/test_moving_subcell_wall.py:82）：钩子位级等价断言，实测 max|diff|={3.824755963333093e-10:.3e}，容差 1e-12·U=2e-14（超约 1.9e4 倍）。通过项含 eps_s=1 运动/静止两路位级等于 binary 层（solid-limit 修复有效）与 eps_s<1 欠驱动 pinned-limitation 测试。

## ④ 结果图

图 1（本审计由 main 的 table.csv 程序化生成，matplotlib）：左=各臂 profile L2 误差 vs eps_s（对数轴，3% 内部目标与 15% owner 上限线）；右=恢复壁速 vs eps_s（1.0=精确）。nt_post 在 eps_s=0.25/0.75 显著越限，eps_s=1 位级归零。

## ⑤ 注意点（坑/局限/适用范围）

- **F1（blocking）基准 FAIL**：锚点主题（运动亚格子壁）在 eps_s∈{0.25,0.75} 严重失准（L2 最高 48.15%），根因=NT 动量项按 B 缩放导致小 eps_s 欠驱动（u_wall_recovered=0.519@eps_s=0.25）。被审计单 headline 对此**如实自报**（honest FAIL，未粉饰）——这是本单最有价值的产出：把一个只有冒烟单测的角落测成了量化缺陷。
- **F2（blocking）交付测试套件在 main 上是红的**：1/5 失败，且被审计单自己的 result 承认"tests/test_moving_subcell_wall.py 未跑"。
- **F3（blocking）验收三件套不全**：tensor_benchmark_cases 无该锚点裁判行；tensor_reports 无 mission_id=21235 报告行；predeclared deliverables 6 项缺 3 项（result.json、figures/*.png、R4 docs——runner 收尾崩溃：matplotlib 缺失+numpy 标量序列化）；已合入的 step_hooks.py docstring 还悬空引用了缺失的 R4 docs 文件。
- **F4（process）**：budget_exhausted+forced_finish 后 auto-approve，server_quality_audit gate_valid=false；作者自述 git commit 未做（后由平台 f5c72a87c 补提交合入）。
- 局限：本审计未重跑全量扫描（not_run，原工件已在 main）；m21235 工作树已回收，证据经 main+result JSON 重建。

## ⑥ 误差判定（逐项 vs 基准，显式回答）

基准=解析 Couette u(y)=U(y_t-y)/H（内部解析参考，与 R1-R3 同约定；该几何无需外部文献锚）。

| 关键量 | got | 判据 | 是否<3% | 是否<15% |
|---|---|---|---|---|
| nt_post L2 @eps_s=0.25 | {g('nt_post','0.25','l2_16'):.2f}%/{g('nt_post','0.25','l2_24'):.2f}% | 3% 内部 / 15% owner | **否** | **否** |
| nt_post L2 @eps_s=0.5 | {g('nt_post','0.5','l2_16'):.2f}%/{g('nt_post','0.5','l2_24'):.2f}% | 同上 | **否** | 是 |
| nt_post L2 @eps_s=0.75 | {g('nt_post','0.75','l2_16'):.2f}%/{g('nt_post','0.75','l2_24'):.2f}% | 同上 | **否** | **否** |
| nt_post L2 @eps_s=1.0 | {g('nt_post','1.0','l2_16'):.5f}%/{g('nt_post','1.0','l2_24'):.5f}% | 同上 | 是（位级） | 是 |
| 钩子位级等价（P1） | max|diff|={3.824755963333093e-10:.2e} vs 容差 2e-14 | 1e-12·U | **否（测试红）** | — |

**结论**：m21235 的交付=真实 L4 级基准工作（冻结预声明+492 行驱动+30 行实测+误差分析）+已合入库的 solid-limit 修复，但验收三件套不全（无裁判行/无报告/缺 3 项交付物）、交付测试套件在 main 上红（1/5）、基准对 owner 15% 上限 FAIL。**判级 L3**（功能实质：库内集成的修复+接入仓基准套件的驱动；未达 L4 因三件套不全+套件红）。**裁定=reopened（返修）**：①修/论证失败的位级钩子测试并全绿；②补齐 result.json/figures/R4 docs（修悬空引用）+平台报告+tensor_benchmark_cases 裁判行；③处置实测缺陷——修 NT 动量缩放（目标<15%，内部<3%）或以 xfail 钉住局限并派后续单。
"""

payload = {
    "title": "交差审计 m21235 XVAL-LBM-PER-STEP-SETUP-HOOK-AND-MASK-BLEND（R4 运动亚格子壁）：verdict L3 / reopened",
    "summary": "审计 m21235（R4 运动亚格子壁解析验证）：交付=真实 L4 级基准工作+已合入库的 solid-limit 修复（PR #2449/#2651, f5c72a87c），但验收三件套不全（tensor_benchmark_cases 0 行、tensor_reports 0 行、缺 result.json/figures/R4 docs）、交付测试套件在 main 上红（1/5，位级钩子测试 3.82e-10 vs 容差 2e-14）、基准对 owner 15% 上限 FAIL（nt_post L2=48.15%@eps_s=0.25）。判级 L3，裁定 reopened（返修三件事）。verdict id=1007 已落 tensor_maturity_verdicts。",
    "scenario_key": "xval_per_step_hook_mask_blend",
    "mission_id": 29205,
    "tags": ["audit", "TensorLBM", "m21235", "xval", "board-audit", "reopened"],
    "markdown": md,
    "figures": [
        {
            "name": "fig_audit_m21235",
            "caption": "R4 运动亚格子壁：各臂 profile L2 误差与恢复壁速 vs eps_s（数据=main 的 artifacts/xval_moving_subcell_wall/table.csv，程序化生成）；红线=15% owner 上限，点线=3% 内部目标",
            "png_base64": png_b64,
        }
    ],
}
open("/tmp/report_m29205.json", "w").write(json.dumps(payload, ensure_ascii=False))
r = subprocess.run(
    ["curl", "-s", "-X", "POST", f"{BASE}/tensor/reports",
     "-H", f"Authorization: Bearer {TOKEN}",
     "-H", "Content-Type: application/json",
     "-d", "@/tmp/report_m29205.json"],
    capture_output=True, text=True)
print("rc:", r.returncode)
print("resp:", r.stdout[:800])
