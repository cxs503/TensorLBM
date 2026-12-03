#!/usr/bin/env python3
"""Build + POST the m29664 board-audit report (six-section, zero hand-copied numbers)."""
import base64
import json
import os
import urllib.request

base = os.environ["TENSOR_API_BASE"].rstrip("/")
user = os.environ["TENSOR_AGENT_USER"]
pw = os.environ["TENSOR_AGENT_PASS"]
WT = "/root/tp-agent/work/m29664"


def b64(path):
    return base64.b64encode(open(path, "rb").read()).decode()


figures = [
    {"name": "fig1_r1_velocity_profile.png",
     "caption": "m18190 R1 算例速度剖面（SOY PyTorch）：u_max=0.016176 vs 解析 0.01587，L2=5.46%<15% 门。",
     "png_base64": b64(f"{WT}/benchmarks/phasefield_mcmp_poiseuille/evidence/m18190/figures/fig1_velocity_profile.png")},
    {"name": "fig2_wall_convergence_ladder.png",
     "caption": "m29206 审计壁面收敛阶梯（H=46）：改正壁面 0.0209%@16k（收敛），legacy 壁面 6.23%@16k（非单调）——壁面缺陷证伪的独立复现。",
     "png_base64": b64(f"{WT}/docs/m29206/figs/fig2_wall_convergence_ladder_audit.png")},
]

md = """# Board Audit m29664: m29466 (XVAL-LBM-PHASEFIELD-MCMP-POISEUILLE) 交差核验

**裁定：L2（独立功能实现）** · verdict 表 id=1133（repo=TensorLBM, scope=`m29466
XVAL-LBM-PHASEFIELD-MCMP-POISEUILLE`, mission_id=29664, verdict_by=board-audit）

## ① 案例介绍

两相分层 Poiseuille 流（D2Q9 SOY 自由能两相 LBM）：竖直通道、上下壁 no-slip、
均匀体力 G_x 驱动、上下两层不同粘度（ν_low/ν_up）、界面位于 y=H/2。
解析解=界面处速度与剪切应力连续的分段抛物线（Swift-Osborn-Yeomans 1982 /
Brimacomde et al. 2007 方法谱系）。锚点 `XVAL-LBM-PHASEFIELD-MCMP-POISEUILLE`
（feature_ledger id=430，acceptance `<15%`）。被审计 m29466 为 m29206 返修清单
（m23120→L2）的「调研结合+补断证据链」轮，PR #3192/#3193 已并入 main。

## ② 审计方法（独立取证，不采信自述）

1. 取证：main 检出 + 被审计工作树（/root/tp-agent/work/m29466 @ b725cbc16）+
   集群作业 cj6995 取回（/root/tp-agent/cluster/fetch/cj6995_n330.tar.gz）+ 平台 DB。
2. 基准裁判：`tensor_benchmark_cases WHERE anchor_slug='XVAL-LBM-PHASEFIELD-MCMP-POISEUILLE'`
   → id=217（1 行，metric=u_x(y) rel L2，tolerance=<15%，status=open，passed_at=NULL）。
3. 独立跑测试：`pytest tests/test_soy_two_phase_poiseuille.py -q` → **14 passed in 54.87s**。
4. 三件套逐项核：run_artifacts / benchmark ref vs got / repro_cmd。
5. 解析参考独立验证：`LayeredPoiseuille` import+计算通过。

## ③ 三件套核验结果

| 项 | m29466 声称 | 本席复算 | 判定 |
|---|---|---|---|
| run_artifacts | evidence/m29466/ + runs/.../results.json | **两处均不存在**（evidence/ 仅 m18190；runs/ 空；cj6995 tarball 空）；cross_validation 记录明言「numerical evidence not present in tracked checkout」 | ❌ |
| benchmark ref vs got | 报告④表（cj6995 数字） | 基准账 id=217 已注册但 **status=open、passed_at=NULL**；报告④表**全「—」**（无 got 数字） | ⚠️ 注册成、数值缺 |
| repro_cmd | `PYTHONPATH=src python3 scripts/xval_phasefield_mcmp_poiseuille_r2.py` | 脚本实存；cj6995 全臂 rc=0；m29206 cj6942 rc=0；LayeredPoiseuille 可算 | ✅ |
| 测试 | 14 条全绿 | **14 passed in 54.87s**（本席独立跑） | ✅ |
| 集成 | — | src/app/examples **无 integration_callers**（L3 不满足） | ❌ |

## ④ 数值核验（可引用的独立数字）

- m18190：`soy_pytorch.l2_error=0.05461`（5.46%）、u_max=0.016176、pass=True；
  收敛 H=32→64：L2 7.15%→3.72716%。
- m29206 审计（docs/m29206/evidence_runs/）：R1 as-shipped 5.4612%（精确复现）；
  改正壁面 0.0209%@16k（收敛）；3:1 对比 1.5328%（ny=34/4000）。
- 全部 <15% 生态线，但**均非 m29466 自身交付**（其 cj6995 输出未持久化）。

## ⑤ 注意点（判级依据）

- **L4 不成立**：三件套缺二（run_artifacts 未持久化、报告④表无数字），基准账
  passed_at=NULL——「完整算例+误差分析+可复现」三项均未满足。
- **L3 不成立**：src/app/examples 无任何 integration_callers 导入 soy_two_phase。
- **L2 成立**：SOY 内核（486 行）+ campaign（386 行）+ 解析参考实存可算，
  14 测试全绿，核心科学主张（壁面缺陷证伪+改正后 0.021%@16k）经 m29206 独立复现。
- 前序 m29517 审计自报 L4「with evidence gap noted」——本席认为该缺口是**实质性**
  （无在盘工件、无 got 数字、未过门），不采信 L4。
- 返修要求：1) 归档 cj6995 全臂 results.json+图入 evidence/m29466/（git-tracked）；
  2) 报告④表填数字并置基准账 passed；3) 补 arm E（Laplace）在盘证据；4) 澄清 9.14% 口径。

## ⑥ 误差判定

| 关键量 | 误差（独立复现） | 是否 <15% | 是否 <3% |
|---|---|---|---|
| R1 as-shipped L2 | 5.4612%（m29206 cj6942） | 是 | 否 |
| R2 改正壁面 L2 | 0.0209%@16k（m29206 cj6944） | 是 | 是 |
| 3:1 对比臂 L2 | 1.5328%（m29206 cj6948） | 是 | 是 |

判定：**L2**（独立功能实现）。m29466 自身交付的基准验证数字缺失（报告④表空、
工件未归档），故不达 L4；但内核真实、测试全绿、科学主张经独立复现，L2 成立。
"""

report = {
    "title": "Board Audit m29664: m29466 XVAL-LBM-PHASEFIELD-MCMP-POISEUILLE 交差核验（L2）",
    "summary": ("m29466 交差核验：SOY 自由能两相 LBM 内核真实（14 测试全绿），"
                "但三件套缺二——run_artifacts 未持久化（evidence/m29466/ 不存在、runs/ 空）、"
                "报告④表全「—」无 got 数字、基准账 id=217 未置 passed。"
                "独立复现数字（m18190 5.46% / m29206 0.021%@16k / 1.5328%）均 <15%。"
                "判级 L2（独立功能实现），非 L4。"),
    "scenario_key": "XVAL-LBM-PHASEFIELD-MCMP-POISEUILLE",
    "mission_id": 29664,
    "tags": ["TensorLBM", "board-audit", "cross-validation", "phasefield", "MCMP",
             "Poiseuille", "SOY", "L2", "evidence-gap"],
    "markdown": md,
    "figures": figures,
}

req = urllib.request.Request(
    base + "/auth/login",
    data=json.dumps({"username": user, "password": pw}).encode(),
    headers={"Content-Type": "application/json"},
    method="POST",
)
with urllib.request.urlopen(req, timeout=30) as r:
    d = json.load(r)
tok = d.get("access_token") or d.get("token")
if not tok:
    raise SystemExit(f"login failed: {d}")

req = urllib.request.Request(
    base + "/tensor/reports",
    data=json.dumps(report).encode(),
    headers={"Content-Type": "application/json", "Authorization": f"Bearer {tok}"},
    method="POST",
)
with urllib.request.urlopen(req, timeout=60) as r:
    out = r.read().decode()
print("HTTP", r.getcode())
print(out[:800])
