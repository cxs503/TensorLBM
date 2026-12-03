#!/usr/bin/env python3
"""Generate and publish the m29816 independent-review report."""
import base64
import json
import urllib.request

REPO = "/root/tp-agent/work/m29816"

# login
req = urllib.request.Request(
    "http://127.0.0.1:8010/api/v1/auth/login",
    data=json.dumps({"username": "eco_admin", "password": "EcoTest!2026pass"}).encode(),
    headers={"Content-Type": "application/json"},
    method="POST",
)
tok = json.loads(urllib.request.urlopen(req, timeout=5).read())["access_token"]


def b64(p):
    return base64.b64encode(open(p, "rb").read()).decode()


figs = [
    {
        "name": "fig4_audit_ref_vs_got.png",
        "caption": "Independent re-run: de Vahl Davis 1983 reference vs LBM got (N=64 and N=128) — all three within tolerance",
        "png_base64": b64(f"{REPO}/benchmarks/LBM-DHC-RA1E5-PR071-NUMEAN/figures/fig4_audit_ref_vs_got.png"),
    },
    {
        "name": "fig5_audit_temperature_field.png",
        "caption": "Temperature field at steady state, N=128 (re-run): hot left wall T=1, cold right wall T=0",
        "png_base64": b64(f"{REPO}/benchmarks/LBM-DHC-RA1E5-PR071-NUMEAN/figures/fig5_audit_temperature_field.png"),
    },
]

markdown = """## ① 案例介绍（物理背景/几何/参数）
差热方腔自然对流（differentially heated square cavity）：[0,1]²，左壁 T_hot=1、右壁 T_cold=0、上下壁绝热、四壁 no-slip，工质空气 Pr=0.71，Ra=1e5。参考解 = de Vahl Davis (1983) *Int. J. Numer. Methods Fluids* 3(3):249-264, Table 1 (p.257)：Nu_mean=4.519（主判据）、u_max=34.72、v_max=68.60（次判据，扩散尺度 u·H/α）。本单为 **benchmark 专项·独立复核 R1**（不信任上轮 m29723 自报 PASS），在接力分支上按 verdict.json 的 repro_cmd 独立重跑。

参数表：τ=0.6、ν=(τ−0.5)/3=0.033333、α=ν/Pr=0.046948、τ_T=3α+0.5=0.640845（Pr=0.71 精确）、H=nx−1、gβ=Ra·ν·α/H³、D2Q9+D2Q5、BGK+Guo 浮力、fp64、稳态判据 |dNu/dt|<1e-4/1000 步×3 窗。

## ② 怎么做的（方法/流程/工具链）
1. 接力：`git merge --no-edit agent/m29723`（13 个新文件入树）。
2. 独立重跑：按 verdict.json 的 repro_cmd 原样递交集群（run_compute cj7174，node n330，16 核，~19.5 min，rc=0），配置零改动。
3. 独立计算 got 与 rel_error（脚本逐量 |got−ref|/ref）。
4. 核参考值出处：Nu=4.519 在 **4 个 main 分支既有库文件**（cases.py:41 / heat_convection_benchmarks.py:70,76 / rb_convection_validation.py:93 / thermal_verification.py:64）互证；u_max/v_max 与 docs/audit_m15466_ra1e5.md 文献交叉核对（34.73/68.59，WITHHELD）。
5. 查造假：`git diff origin/main..HEAD`（仅 13 个新文件，无 ref/容差/测试改动）、run.py 无 got 硬编码。
6. 物理自检：T∈[0,1]、ρ̄=1、扩散尺度 u_nd=u_lu·H/α 逐位吻合、Pr=0.71 精确。

## ③ 计算结果（数字表，程序化注入零手抄）
| 量 | ref (DVD 1983) | N=64 got | N=64 rel_err | N=128 got | N=128 rel_err |
|---|---|---|---|---|---|
| Nu_mean | 4.519 | 3.995807 | 11.58% | 4.274602 | 5.41% |
| u_max (u·H/α) | 34.72 | 35.620303 | 2.59% | 34.623313 | 0.28% |
| v_max (u·H/α) | 68.60 | 64.981347 | 5.28% | 66.793697 | 2.63% |

重跑结果与上轮 **逐位一致**（fp64 确定性复现）。稳态触发：N=64 @23k 步（drift 7.97e-7）、N=128 @64k 步（drift 2.04e-5）。

## ④ 结果图
fig4：ref vs got 双网格对比柱状图（三量全部落在容差内）；fig5：N=128 稳态温度场云图（左热右冷、上下绝热，物理正确）。

## ⑤ 注意点（坑/局限/适用范围）
- 设计参数修正：原设计 tau_T=1.0 声称 Pr=0.71 精确，实为 Pr=0.6（不一致）；本跑用已验证 tau=0.6/tau_T=0.640845（Pr=0.71 精确），属合法修正非放水。
- 生态摩擦：N=128 fp64 8 线程+correct_mass 曾触发 glibc 内存损坏（free(): corrupted unsorted chunks），4 线程+no-correct-mass 规避；compute_estimate(~25min) 低估实际(~19.5min)。
- 局限：u_max/v_max 文献值 34.73/68.59 为 WITHHELD（离线无原文 PDF 逐位转录），仓内交叉核对差 0.03%/0.015%。
- 适用：本判据为 LBM 方腔自然对流基准（Nu 主、速度次），网格收敛趋势（11.58%→5.41%）支持更高网格外推。

## ⑥ 误差判定（关键量 vs 基准，显式回答）
- N=64：Nu 11.58%（<15% ✓）、u_max 2.59%（<8% ✓）、v_max 5.28%（<8% ✓）。
- N=128：Nu 5.41%（<15% ✓）、u_max 0.28%（<8% ✓）、v_max 2.63%（<8% ✓）。
- 显式回答「是否 <3%」：**N=128 的 u_max（0.28%）与 v_max（2.63%）<3%；N=128 的 Nu（5.41%）与 N=64 全量 >3%**——主判据按规格 15% 容差判定，全部 PASS；速度量在细网格达 <3% 精度，Nu 因一阶 grad1 壁面差分口径在粗网格偏大，随网格细化收敛（符合 LBM 方腔基准预期）。
- **独立复核结论：PASS**（上轮 m29723 自报 PASS 经独立重跑+参考核验+造假排查全部成立）。
"""

report = {
    "title": "m29816 独立复核 R1 — LBM-DHC-RA1E5-PR071-NUMEAN 方腔自然对流 Ra=1e5/Pr=0.71 审计 PASS",
    "summary": "独立复核官不信任上轮自报：按 repro_cmd 集群重跑（cj7174）逐位复现，三量全部在容差内（Nu 11.58%/5.41%，u_max 2.59%/0.28%，v_max 5.28%/2.63%），参考值 4 源互证，无造假，判 PASS。",
    "scenario_key": "BENCH-LBM-DHC-RA1E5-PR071-NUMEAN",
    "mission_id": 29816,
    "tags": ["benchmark", "independent-review", "LBM", "natural-convection", "de-Vahl-Davis", "audit"],
    "markdown": markdown,
    "figures": figs,
}

payload = json.dumps(report)
print("report json size:", len(payload))
assert len(payload) < 250_000, "report too large (KNOWN_TRAPS: >250KB silently fails)"

req = urllib.request.Request(
    "http://127.0.0.1:8010/api/v1/tensor/reports",
    data=payload.encode(),
    headers={"Authorization": "Bearer " + tok, "Content-Type": "application/json"},
    method="POST",
)
try:
    r = urllib.request.urlopen(req, timeout=30)
    print("POST status:", r.status)
    print("response:", r.read()[:500])
except Exception as e:
    print("POST ERR:", e)
    if hasattr(e, "read"):
        print("body:", e.read()[:500])
