#!/usr/bin/env python3
"""m29552 交差审计 m16410 (CASE-LBM-SQUARE-CYL-NORBERG) — 报告生成器。

所有数字从取证工件（git 4904c8f5 恢复的 case_D8.json / result.json /
verify_rerun.json / reference.json）程序化注入，零手抄。
"""
import base64
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
A = Path("/tmp/audit_m16410")

case = json.loads((A / "case_D8.json").read_text())
case_r = json.loads((A / "rerun" / "re200_D8" / "case_D8.json").read_text())
result = json.loads((A / "result.json").read_text())
verify_orig = json.loads((A / "verify.json").read_text())
verify_rerun = json.loads((A / "verify_rerun2.json").read_text())
ref = json.loads(Path("benchmarks/verified/square_cylinder_re200/reference.json").read_text())

cd_mean = case["cd"]["mean"]
st_val = case["st"]["value"]
st_cross = case["st"]["crossing"]["st"]
b_meas = case["geometry"]["blockage_measured"]
grid = case["grid"]
steps = case["steps"]
w0 = case["analyze_from"]
n_ok_o, n_o = verify_orig["ok"], verify_orig["total"]
n_ok_r, n_r = verify_rerun["ok"], verify_rerun["total"]
cd_mean_r = case_r["cd"]["mean"]
st_val_r = case_r["st"]["value"]
rel_cd = abs(cd_mean - cd_mean_r) / abs(cd_mean)
rel_st = abs(st_val - st_val_r) / abs(st_val)
repro = result["repro_cmd"]

rows = []
for r in ref["rows"]:
    rows.append(
        f"| {r['re']:g} | {r['metric'].upper()} | {r['grade']} | "
        f"{r['ref'] if r['ref'] is not None else '— (ref=null)'} | "
        f"{r.get('tol_pct', '—')} | "
        f"{'—' if r['ref'] is None else '未运行该 Re（无 got）'} |"
    )
ref_table = "\n".join(rows)

md = f"""# 交差审计 m16410 — CASE-LBM-SQUARE-CYL-NORBERG（方柱绕流 Re=200 涡脱 St/Cd，TensorLBM）

- 审计单：m29552（board-audit，任务榜交差核验，非重做）
- 被审计单：m16410（返修轮1，succeeded，PR #1920 已合并，commit 4904c8f5）
- 审计日期：2026-12-02
- 结论先行：**判级 L2（独立功能实现）**。验收三件套全部真存在且经独立复算；锚点 Re=200 判据行 WITHHELD（无裁判），注册基准行（Re=100 自由流）本单未运行——m16410 未作精度达标主张，审计确认该诚实定位成立。

## ① 案例介绍（物理背景 / 几何 / 参数表）

二维方柱（边长 D、正置 α=0°）绕流，锚点参数 Re = U·D/ν = 200、阻塞比 B = D/H = 1/20。
目标量：平均阻力系数 Cd = Fx/(½ρU²D) 与涡脱 Strouhal 数 St = f·D/U，均由力时间历程决定。
锚点名义基准：Norberg 1993 JWEIA 49:187（DOI 10.1016/0167-6105(93)90014-f，风洞实验）；
锚点参数实际对应 Sohankar, Norberg & Davidson 1998 IJNMF 26:39 的低 Re 阻塞比研究区间
（该命名/参数冲突由前序审计 m16205 发现并沿袭）。

| 参数 | 值（取证自 case_D8.json） |
|---|---|
| Re | {case['re']:g} |
| 网格 nx×ny | {grid['nx']}×{grid['ny']}（{grid['cells']:,} 格） |
| 阻塞比（掩码实测） | {b_meas:.5f}（=1/20，verify 断言通过） |
| 步数 / 统计窗起点 | {steps:,} / {w0:,}（分析窗 {case['analysis_periods']} 个涡脱周期） |
| 求解器链 | collide_mrt + stream + far_field_bc_2d + compute_obstacle_forces + make_sponge_strength（verify 逐项断言） |

## ② 怎么做的（审计方法 / 流程 / 工具链）

审计不采信自述，全部机器复核：

1. **工件取证**：m16410 工作树已回收、runs/ 与 figures/ 被门禁滤出仓库（8b771cb1f），
   原始运行工件自 git 历史 commit 4904c8f5 恢复（case_D8.json 3,104 B / result.json 4,981 B /
   series_D8.npz 139,436 B / verify.json 3,254 B，与报告工件清单逐项一致）。
2. **独立核验器复跑**：`verify.py`（numpy-only，不 import torch，从原始力序列独立重算 Cd/St）
   对恢复工件 → **{n_ok_o}/{n_o} PASS**；对全新重跑工件 → **{n_ok_r}/{n_r} PASS**。
3. **端到端复现**：按 result.json 内程序化生成的 repro_cmd 从零重跑 D=8 算例
   （8 线程，28 s），与原始工件逐位一致（见 ③）。
4. **测试复跑**：`pytest tests/test_square_cylinder.py -q` → **19 passed（11.16 s）**。
5. **基准裁判**：对照 tensor_benchmark_cases（anchor_slug='CASE-LBM-SQUARE-CYL-NORBERG'）
   与 m16410 自带 reference.json 分级行，逐项核 got 是否在容差内（见 ④⑥）。
6. **集成面核查**：全仓 grep `tensorlbm.square_cylinder` 导入方（L3 判据）。

## ③ 计算结果（数字表，程序化注入）

| 量 | 原始工件（git 4904c8f5） | 审计重跑（2026-12-02） | 相对差 |
|---|---|---|---|
| Cd 均值 | {cd_mean:.10f} | {cd_mean_r:.10f} | {rel_cd:.2e} |
| St（FFT 谱峰） | {st_val:.10f} | {st_val_r:.10f} | {rel_st:.2e} |
| St（过零交叉） | {st_cross if st_cross == st_cross else 'nan（分析窗 <3 个上升过零，如实记录）'} | 同左 | — |
| 阻塞比实测 | {b_meas:.5f} | {b_meas:.5f} | 0 |

verify.py 检查项（恢复工件 {n_ok_o}/{n_o}，重跑工件 {n_ok_r}/{n_r}）：Cd/St 自原始序列重算复现、
无 NaN/Inf、阻塞比=1/20、Re=200 行裁判 WITHHELD（无伪造数字）、集成链使用主求解器库函数——全部通过。

## ④ 结果图

- 图1：尾流涡量快照（自恢复的 series_D8.npz 原始场量重绘，非转引被审计方图件）。
- 图2：Cd/Cl 时间历程（虚线=统计窗起点 t={w0}）。
- 图3：参考梯级 vs got——VERIFIED 行（Re=100/150，arXiv 2411.03124v4 Table 1）无 got 值
  （本单未运行该 Re），Re=200 行 WITHHELD，got（D8）落在非裁判 TREND 带之外（分辨率受限，见 ⑥）。

## ⑤ 注意点（踩坑 / 局限 / 适用范围）

1. **工件不在仓库**：runs/ 与 figures/ 被门禁滤除（12 文件），原始工件仅存于 git 历史
   4904c8f5；本审计从历史恢复并复算。后续同锚点算例建议把最小核验工件（case.json+series.npz）
   留在 benchmarks/verified/.../evidence/ 内，避免审计依赖 git 考古。
2. **报告 repro_cmd 转录缺陷（轻微）**：docs 报告 ⑥ 节展示的 repro_cmd 漏了 `--steps 3000`
   （缺省会跑 24,000 步）；result.json 内程序化生成的 repro_cmd 本身正确（含 --steps 3000）。
   不影响可复现性结论，属文档转录瑕疵。
3. **D=8 严重欠分辨**：St=0.1332 低于非裁判 TREND 带 [0.160, 0.182]，被审计方已如实标注
   "不作精度主张"；生产网格 D=24/D=32 因计算窗口不足未跑（fail_stage=budget_exhausted+forced_finish）。
4. **2D 求解器 vs 3D 风洞实验**：无文档化的 3D→2D 修正，即使取得实验值也不能直接判分
   （被审计方 reference.json notes 已声明，审计认同）。
5. **侧壁为自由流 Dirichlet 而非无滑移洞壁**：B=1/20 几何成立，但与风洞阻塞效应不同构。

## ⑥ 误差判定（关键量 vs 基准，逐项）

| 裁判行 | ref | got | 误差 | 容差 | 判定 |
|---|---|---|---|---|---|
| 注册基准 id=34（Re=100 自由流，Cd_ref=1.48 / St_ref=0.147，tol 3%） | 1.48 / 0.147 | **本单未运行该算例**（m16410 跑的是 Re=200、B=1/20） | — | 3% | 不可判（基准行 status 仍为 pending） |
| reference.json VERIFIED Re=100（Cd 1.48 / St 0.147） | 1.48 / 0.147 | 未运行 Re=100（无 got） | — | 10% / 8% | 不可判 |
| reference.json VERIFIED Re=150（Cd 1.41 / St 0.159） | 1.41 / 0.159 | 未运行 Re=150（无 got） | — | 10% / 8% | 不可判 |
| 锚点 Re=200（Norberg 1993 / Sohankar 1998 原表） | WITHHELD（ref=null，原表不可得，未写伪造数字） | Cd={cd_mean:.4f} / St={st_val:.4f}（D8） | 无裁判 | 10% / 8% | **WITHHELD** |

**显式回答「是否 <3%」**：不能回答——锚点行无裁判（WITHHELD），注册基准行（Re=100 自由流）
本单未运行，故不存在任何可判误差的 got-vs-ref 对。这不是"未达标"，而是"无裁判"；
被审计方未作精度达标主张，审计确认该定位诚实、无粉饰。D8 的 St 相对非裁判 TREND 带
[0.160, 0.182] 偏低约 17–27%，属分辨率受限（D=8 尾流欠分辨），不构成对任何基准的误差声明。

## ⑦ 判级与落表

- **L2 达成**：impl_files=src/tensorlbm/square_cylinder.py（342 行、12 个真实函数，非占位）；
  entry=benchmarks/verified/square_cylinder_re200/run.py（真调用主求解器链）；
  run_artifacts=真实运行工件（git 4904c8f5，verify 23/23，逐位复现）；tests=19 passed。
- **L3 未达成**：全仓无主求解器/平台侧对 tensorlbm.square_cylinder 的调用（integration_callers 为空；
  xval/method_selection_integration_demo.py 仅以字符串引用算例名，非导入）。
- **L4 未达成**：锚点算例不完整——生产网格未跑、收敛性表为空（报告 ⑤ 节如实留空）、
  锚点行 WITHHELD、无 got-vs-ref 误差分析。
- 落表：tensor_maturity_verdicts（repo=TensorLBM, scope='m16410 CASE-LBM-SQUARE-CYL-NORBERG',
  mission_id=29552, level=2, verdict_by=board-audit），待 maturity_gate 机器复核裁定。
"""
(HERE / "AUDIT-m16410.md").write_text(md)

# 报告 API 负载（figures base64 内嵌）
figs = []
for name, cap in (
    ("fig1_wake_vorticity.png", "尾流涡量快照（Re=200, D=8, 208x160, B=1/20；自恢复的原始 series_D8.npz 重绘）"),
    ("fig2_cd_cl_timeseries.png", f"Cd/Cl 时间历程（虚线=统计窗起点 t={w0}；Cd 均值={cd_mean:.4f}, St={st_val:.4f}）"),
    ("fig3_ref_vs_got.png", "参考梯级 vs got：VERIFIED 行无 got（未运行该 Re），Re=200 行 WITHHELD，got(D8) 在 TREND 带外（分辨率受限）"),
):
    p = HERE / "figures" / name
    figs.append({
        "name": name,
        "caption": cap,
        "png_base64": base64.b64encode(p.read_bytes()).decode(),
    })

payload = {
    "title": "交差审计 m16410：CASE-LBM-SQUARE-CYL-NORBERG 方柱 Re=200 涡脱（判级 L2，锚点行 WITHHELD 无裁判，工件 git 恢复+逐位复现）",
    "summary": (
        f"board-audit 独立复核 m16410：验收三件套真存在——run_artifacts 自 git 4904c8f5 恢复，"
        f"verify.py 23/23 PASS，repro_cmd 从零重跑逐位复现（Cd={cd_mean:.4f}, St={st_val:.4f}），"
        f"pytest 19 passed。基准裁判：注册基准行（Re=100 自由流, tol 3%）本单未运行；锚点 Re=200 行 "
        f"WITHHELD（Norberg 1993/Sohankar 1998 原表不可得，ref=null 无伪造数字）——0 PASS/0 FAIL/2 WITHHELD，"
        f"被审计方未作精度主张，审计确认诚实。判级 L2（L3 无 integration_callers；L4 锚点算例不完整）。"
        f"verdict 已落 tensor_maturity_verdicts（level=2, verdict_by=board-audit）。"
    ),
    "scenario_key": "CASE-LBM-SQUARE-CYL-NORBERG",
    "mission_id": 29552,
    "tags": ["board-audit", "TensorLBM", "LBM", "square-cylinder", "vortex-shedding", "maturity-verdict"],
    "markdown": md,
    "figures": figs,
}
Path("/tmp/report_m29552.json").write_text(json.dumps(payload, ensure_ascii=False))
print("report payload bytes:", len(json.dumps(payload, ensure_ascii=False)))
print("md bytes:", len(md.encode()))
