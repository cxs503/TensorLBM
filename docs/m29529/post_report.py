#!/usr/bin/env python3
"""m29529 交差审计 m23013：发布论文级报告到 tensor_reports。"""
import base64
import json
import os
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = os.environ["TENSOR_API_BASE"]

tok = open("/root/tp-agent/work/m29529/.tok2").read().strip()
md = (HERE / "VERDICT_m23013.md").read_text(encoding="utf-8")
png = (HERE / "fig_reported_vs_reproduced.png").read_bytes()

payload = {
    "title": "交差审计 m23013（LBM-P0-DROPLET 液滴入水 GH#408）：裁定 L2——短跑位级复现，3000 步基准未执行、无注册基准裁判",
    "summary": "board-audit 核验 m23013：四项 GH408 修复为真代码（f6091fe4c 已合并），11/11 单测通过，三条短跑命令在 m23013 提交上复现 10/10 指标位级一致（偏差 0.0%）；但 3000 步完整基准 cj4531 节点日志 rc=1（Permission denied）从未执行、tensor_benchmark_cases 无该锚点注册行、PREREG 质量漂移判据（<1%）被 36.5% 实测超 36 倍且冲击峰力判据无数值 → L3/L4 不达，裁定 L2。verdict 已落表 tensor_maturity_verdicts id=1091。",
    "scenario_key": "board_audit_m23013_lbm_p0_droplet",
    "mission_id": 29529,
    "tags": ["board-audit", "TensorLBM", "LBM-P0-DROPLET", "m23013", "maturity-verdict", "L2"],
    "markdown": md,
    "figures": [
        {
            "name": "fig_reported_vs_reproduced.png",
            "caption": "报告值 vs 本单在 m23013 提交 f6091fe4c 复跑值：左=绝对值对照，右=相对偏差（10/10 指标 0.0%，位级一致）",
            "png_base64": base64.b64encode(png).decode(),
        }
    ],
}

data = json.dumps(payload, ensure_ascii=False).encode()
print("payload bytes:", len(data))
r = urllib.request.Request(BASE + "/tensor/reports", data=data, method="POST")
r.add_header("Content-Type", "application/json")
r.add_header("Authorization", "Bearer " + tok)
try:
    with urllib.request.urlopen(r) as resp:
        out = json.loads(resp.read().decode())
        print("POST", resp.status, json.dumps(out, ensure_ascii=False)[:400])
except urllib.error.HTTPError as e:
    print("POST", e.code, e.read().decode()[:400])
