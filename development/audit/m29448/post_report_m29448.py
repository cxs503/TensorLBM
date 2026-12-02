#!/usr/bin/env python3
"""Publish the m29448 report to the tensor platform (paper-level, six elements)."""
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

md = open("docs/m29448/REPORT.md").read()
figs = []
for f in sorted(os.listdir("artifacts/adjoint_ootc_acceptance/figures")):
    if f.endswith(".png"):
        p = os.path.join("artifacts/adjoint_ootc_acceptance/figures", f)
        figs.append({
            "name": f,
            "caption": f,
            "png_base64": base64.b64encode(open(p, "rb").read()).decode(),
        })

payload = {
    "title": "GAP-PP-3-adjoint-ootc 返修轮5：10^4 步 128² 长时域 LBM τ 反演的 out-of-core adjoint（全尺度验收 + 反演收敛）",
    "summary": "OOTC 检查点伴随在 T=10^4, N=128² 上达到验收：梯度 vs BPTT 相对差 0.0（门 1e-5，逐位一致），峰值内存 0.259 GiB（门 8 GiB），对照 BPTT 全存储 11.02 GiB（42.5×）；独立基准（τ 中心差分 3.36e-6、全场方向导数 7.7e-11）均通过。τ 反演（无偏目标）收敛到 τ*=0.8000000000000427（rel 5.3e-14 vs τ_true=0.8），闭合第一轮 UNFINISHED（rel 20%）项。",
    "scenario_key": "GAP-PP-3-adjoint-ootc",
    "mission_id": 29448,
    "tags": ["TensorLBM", "adjoint", "ootc", "checkpointing", "tau-inversion", "maturity-gate"],
    "markdown": md,
    "figures": figs,
}

out = post("/tensor/reports", payload, tok)
print("REPORT POST:", json.dumps(out, ensure_ascii=False)[:300])
