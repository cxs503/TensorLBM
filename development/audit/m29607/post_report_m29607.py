#!/usr/bin/env python3
"""Publish the m29607 cross-audit report (six elements, paper-level)."""
import base64
import json
import os
import urllib.request

base = os.environ["TENSOR_API_BASE"]
user = os.environ["TENSOR_AGENT_USER"]
pw = os.environ["TENSOR_AGENT_PASS"]

def post(path, body, tok=None):
    headers = {"Content-Type": "application/json"}
    if tok:
        headers["Authorization"] = "Bearer " + tok
    req = urllib.request.Request(base + path, data=json.dumps(body).encode(),
                                 headers=headers, method="POST")
    with urllib.request.urlopen(req) as r:
        return json.load(r)

tok = post("/auth/login", {"username": user, "password": pw}).get("access_token", "")
print("TOKEN_LEN", len(tok))

md = open("/root/tp-agent/work/m29607/docs/m29607/REPORT.md").read()

# figures from the m29563 delivery (audit cites them)
fig_dir = "/root/tp-agent/work/m29563/benchmarks/verified/fused_push_pull_aa_pattern/figures"
figs = []
for f in ["fig1_error_vs_grid.png", "fig2_fields.png", "fig4_ordering.png"]:
    p = os.path.join(fig_dir, f)
    figs.append({
        "name": f,
        "caption": {
            "fig1_error_vs_grid.png": "两个内核相对 Taylor-Green 解析解的误差随分辨率变化（15% owner 门 / 3% 自设目标）",
            "fig2_fields.png": "场量云图：最细网格下解析解、AB 参考、融合 push-pull 与二者之差",
            "fig4_ordering.png": "非退化保真与算子序审计：与上游 CUDA 内核逐位一致；平衡初值下等价性指标塌成 0，非平衡初值下为真数",
        }[f],
        "png_base64": base64.b64encode(open(p, "rb").read()).decode(),
    })

payload = {
    "title": "m29607 交差核验：XVAL-LBM-FUSED-PUSH-PULL-AA-PATTERN（m29563 交付审计，判级 L4）",
    "summary": "独立核验 m29563（返修轮1）交付：三件套全部真实（run_artifacts 存在、benchmark ref vs got 数值在容差内、repro_cmd 复跑 rc=0）；机器裁判 verify.py VERDICT PASS（6 arms/2 ladders/2 controls）；平台侧 tensorbench_results 3 行实证（cj7043 全部 passed）；报告六段齐全。判级 L4（基准验证：完整算例+误差分析+可复现），不虚标 L5。verdict 已落表（id=1115），benchmark case 已置 passed。",
    "scenario_key": "XVAL-LBM-FUSED-PUSH-PULL-AA-PATTERN",
    "mission_id": 29607,
    "tags": ["TensorLBM", "LBM", "fused-kernel", "push-pull", "cross-audit", "maturity-gate", "XVAL-LBM-FUSED-PUSH-PULL-AA-PATTERN"],
    "markdown": md,
    "figures": figs,
}

out = post("/tensor/reports", payload, tok)
print("REPORT POST:", json.dumps(out, ensure_ascii=False)[:300])
