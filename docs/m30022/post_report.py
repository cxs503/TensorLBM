#!/usr/bin/env python3
"""Post the m30022 paper-grade report to the platform API.

Reads docs/m30022/report.md and up to 3 figures from docs/m30022/figures/,
keeps the payload under the 250 KB silent-failure limit (KNOWN_TRAPS), and
POSTs to /tensor/reports.  Usage::

    python docs/m30022/post_report.py
"""

from __future__ import annotations

import base64
import json
import os
import sys
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
FIGS = [
    ("adjoint_verdict_diff_lbm_cos.png",
     "各配置 cos(冻结场代理, 展开式AD) 对照，门限 0.99（带符号）：代理反平行 ⇒ 禁入优化路径"),
    ("adjoint_verdict_diff_lbm_trajectory.png",
     "一步优化探针：冻结场代理步 vs 展开式 AD 步的 C_L 轨迹（参考配置）"),
    ("adjoint_verdict_diff_lbm_field_Q_yc050.png",
     "收敛流场云图（quick 档 Q_yc050：速度幅值/压力）"),
]
PAYLOAD_LIMIT = 250 * 1024


def main() -> int:
    base = os.environ["TENSOR_API_BASE"]
    req = urllib.request.Request(
        base + "/auth/login",
        data=json.dumps({"username": os.environ["TENSOR_AGENT_USER"],
                         "password": os.environ["TENSOR_AGENT_PASS"]}).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=20) as r:
        tok = json.loads(r.read())["access_token"]

    md = open(os.path.join(HERE, "report.md")).read()
    figures = []
    for name, caption in FIGS:
        p = os.path.join(HERE, "figures", name)
        if not os.path.exists(p):
            continue
        b64 = base64.b64encode(open(p, "rb").read()).decode()
        figures.append({"name": name, "caption": caption, "png_base64": b64})

    payload = {
        "title": "GAP-DIFFLBM-ADJOINT-VERDICT 冻结场代理 vs 展开式AD 裁定（m30022 返修轮4，L2-L4 证据链补齐）",
        "summary": ("同一目标(升力C_L)同一参数(盘心y_c)：cos(展开式AD,冻结场代理)=-1.000<0.99，"
                    "代理禁入优化路径且 adjoint.py 显式声明 shape_derivative_only=True；"
                    "AD 对收敛解有限差分参考误差≤5%；一步探针轨迹反向证实。paper 档 4 配置集群实跑，"
                    "quick 档 CI 冒烟，集成调用方(优化驱动+平台端点)真调用。"),
        "scenario_key": "GAP-DIFFLBM-ADJOINT-VERDICT",
        "mission_id": 30022,
        "tags": ["TensorLBM", "adjoint", "differentiable-lbm", "shape-optimization", "verdict"],
        "markdown": md,
        "figures": figures,
    }
    body = json.dumps(payload, ensure_ascii=False).encode()
    if len(body) > PAYLOAD_LIMIT:
        # drop figures one by one until under the limit
        while figures and len(body) > PAYLOAD_LIMIT:
            figures.pop()
            payload["figures"] = figures
            body = json.dumps(payload, ensure_ascii=False).encode()
    print(f"payload {len(body)/1024:.1f} KB, {len(figures)} figures")
    req = urllib.request.Request(
        base + "/tensor/reports", data=body,
        headers={"Content-Type": "application/json", "Authorization": "Bearer " + tok},
    )
    with urllib.request.urlopen(req, timeout=60) as r:
        out = json.loads(r.read() or b"{}")
    print("report posted:", r.status, str(out)[:200])
    return 0


if __name__ == "__main__":
    sys.exit(main())
