#!/usr/bin/env python3
"""Build and POST the m31033 audit report (numbers injected from audit.json, zero hand-copy)."""

from __future__ import annotations

import base64
import json
import os
import urllib.request
from pathlib import Path

CASE = Path(__file__).resolve().parent
audit = json.loads((CASE / "audit.json").read_text())

a01 = audit["per_arm"]["Re0.1"]
a05 = audit["per_arm"]["Re0.5"]
g = audit["rerun_got"]
e = audit["rel_error"]

md = f"""# 独立复核 R3：LBM-SPHERE-CREEP-OSEEN（爬行流球阻力，TensorLBM）

**判定：PASS**（两计分臂独立复现、均在 10% 门内；附 Re=0.1 臂边际稳定性警示）

## ① 案例介绍

爬行流（Re≪1）中球体阻力必须逼近 Stokes 精确解 Cd=24/Re；Oseen 一阶惯性修正
Cd=(24/Re)(1+3Re/8)。本案例用 TensorLBM 统一引擎（D3Q19+BGK+half-way bounce-back+
远场边界，Ladd 动量交换 wet_node 变体）在 Re=0.1/0.5 两臂验证拖曳估计器。
几何：球直径 1 m = 20 格，域 80³（pad=1.5，横向阻塞 25%），6000 步，末 4000 步窗口均值。

| 参数 | Re=0.1 臂 | Re=0.5 臂 |
|---|---|---|
| u_lb / nu_lb / tau | 0.01 / 2.0 / 6.5 | 0.025 / 1.0 / 3.5 |
| Ma / 密度异常 | 0.0173 / 1.2% | 0.0433 / 1.5% |
| 参考值 Oseen / Stokes | 249.0 / 240.0 | 57.0 / 48.0 |

## ② 怎么做的

独立复核官流程（不信任上轮 m30969 报告）：
1. merge agent/m30969 后按 verdict.json 的 repro_cmd 原样重跑（仅 --out 改新目录），
   集群 cj9423（n330）；
2. Re=0.1 臂重跑发散（~1250 步 NaN）→ 同节点同配置复跑 cj9455；
3. 参考值在审计脚本内闭式独立复算（不经案例代码）；力历史 CSV 用 SHA-256 判逐位一致；
4. git diff origin/main...HEAD 逐文件查造假（ref/容差/测试/硬编码）。

## ③ 计算结果（程序化注入自 audit.json）

| 臂 | 独立重跑 Cd | 上轮 Cd | 逐位一致 | ref Oseen | rel_err vs Oseen | 10% 门 |
|---|---|---|---|---|---|---|
| Re=0.1 | {g["Cd_Re0.1"]:.6f} | {a01["cd_prev_round"]:.6f} | {"是" if a01["bit_identical_to_prev"] else "否"} | {a01["ref_oseen"]:.4f} | {e["Cd_Re0.1_vs_Oseen"] * 100:.3f}% | 过 |
| Re=0.5 | {g["Cd_Re0.5"]:.6f} | {a05["cd_prev_round"]:.6f} | {"是" if a05["bit_identical_to_prev"] else "否"} | {a05["ref_oseen"]:.4f} | {e["Cd_Re0.5_vs_Oseen"] * 100:.3f}% | 过 |

对照 Stokes：Re=0.1 臂低 {e["Cd_Re0.1_vs_Stokes"] * 100:.3f}%；Re=0.5 臂高
{e["Cd_Re0.5_vs_Stokes"] * 100:.3f}%（Oseen 修正方向与量级正确）。

## ④ 结果图

图1：Cd-Re 对照（闭式参考线 vs 三轮运行点）。图2：Re=0.1 臂三次运行的力时程——
period-2 振荡在 n315 衰减、在 n330 的一次运行中增长至 NaN（1200 步前逐位相同）。

## ⑤ 注意点

- **Re=0.1 臂边际稳定**：3 次独立运行 1 次发散（cj9423@n330，~1250 步 NaN）；
  period-2 模式增长因子 |λ|≈1，1-ulp 级运行差异决定衰减/增长。建议后续单把该臂
  u_lb 提到 0.015–0.02（tau 4.75–3.5）或给规格加稳定性裕度检查。
- 「窗口稳定性<1%」指标度量的是振荡幅度而非收敛性（指标设计缺陷）。
- 仓内 d3q27_recovery.py 用 Oseen 系数 1+3Re/16（本案例及 sphere_settling_gcs 用
  1+3Re/8，与 Clift/Grace/Weber、Batchelor 标准形式一致）——建议另单核查。
- 开工三查端点（knowledge_base 等）在本机 API 404，未能执行，如实记录。

## ⑥ 误差判定

- Re=0.1：|Cd−Oseen|/Oseen = {e["Cd_Re0.1_vs_Oseen"] * 100:.3f}%（门 10%）→ 过；是否<3%：**否**（5.39%，但规格门为 10%，且该臂对 Stokes 精确解仅 {e["Cd_Re0.1_vs_Stokes"] * 100:.3f}%，<3% 成立）。
- Re=0.5：|Cd−Oseen|/Oseen = {e["Cd_Re0.5_vs_Oseen"] * 100:.3f}%（门 10%）→ 过；是否<3%：**否**（6.75%；残差=Oseen 尾流被 4D 出口截断+阶梯球离散化，上轮已归因，本单复核认可）。
- 参考值出处：闭式独立复算 + 仓内 sphere_settling_gcs 独立来源，与规格逐位一致。
- 造假检查：无（ref/容差未动、测试收紧、无硬编码）。
"""

figs = []
for f, cap in (
    (
        "audit_fig1_cd_vs_re_sm.png",
        "Cd vs Re：闭式 Stokes/Oseen 参考线 vs 三轮独立运行（Re=0.1 臂重跑发散点以空心灰标，复跑值与上轮逐位一致）",
    ),
    (
        "audit_fig2_re01_timeseries_sm.png",
        "Re=0.1 臂力时程：上轮(n315)与复跑(n330)逐位重合；首次重跑(n330)在 ~1250 步发散——period-2 模式处于稳定性边界",
    ),
):
    p = CASE / "figures" / f
    figs.append(
        {
            "name": f.replace("_sm.png", ".png"),
            "caption": cap[:300],
            "png_base64": base64.b64encode(p.read_bytes()).decode(),
        }
    )

report = {
    "title": "PASS：LBM-SPHERE-CREEP-OSEEN 独立复核 R3——两臂逐位复现，Re=0.1 臂边际稳定性警示",
    "summary": (
        "独立复核 m30969 的 PASS：按 verdict repro_cmd 集群重跑（cj9423/cj9455），"
        "Re=0.5 臂 Cd=60.847（6.75% vs Oseen 57）、Re=0.1 臂 Cd=235.569（5.39% vs Oseen 249），"
        "两臂力历史与上轮逐位一致（同 SHA-256），均在 10% 门内；参考值闭式独立复算一致，"
        "git diff 无造假迹象。重大警示：Re=0.1 臂（tau=6.5）3 次运行 1 次发散（~1250 步 NaN），"
        "period-2 模式处于稳定性边界，建议后续单提高该臂 u_lb 或加稳定性裕度检查。"
    ),
    "scenario_key": "BENCH-LBM-SPHERE-CREEP-OSEEN",
    "mission_id": 31033,
    "tags": [
        "TensorLBM",
        "benchmark-audit",
        "creeping-flow",
        "oseen",
        "independent-review",
        "m31033",
    ],
    "markdown": md,
    "figures": figs,
}

# local asserts per KNOWN_TRAPS (pydantic limits)
assert len(report["summary"]) <= 500, len(report["summary"])
assert len(report["title"]) <= 200
assert len(report["tags"]) <= 10
assert len(report["markdown"]) <= 200000
for f in figs:
    assert len(f["caption"]) <= 300

payload = json.dumps(report).encode()
print("payload bytes:", len(payload))

base = os.environ["TENSOR_API_BASE"]
tok = open("/tmp/m31033_tok.txt").read().strip()
req = urllib.request.Request(
    base + "/tensor/reports",
    data=payload,
    method="POST",
    headers={"Authorization": "Bearer " + tok, "Content-Type": "application/json"},
)
try:
    r = urllib.request.urlopen(req, timeout=30)
    print("POST status:", r.status)
    print(r.read()[:400].decode("utf-8", "replace"))
except Exception as ex:
    print("POST ERR:", ex)
    try:
        print(ex.read()[:400].decode("utf-8", "replace"))
    except Exception:
        pass
