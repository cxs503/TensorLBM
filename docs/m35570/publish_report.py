#!/usr/bin/env python3
"""Publish the m35570 report to the platform (POST /tensor/reports).

Figures are re-encoded (downscaled + palette-quantised) so that the JSON body
stays far below the ~250 KB limit that makes the endpoint fail silently.

    python3 docs/m35570/publish_report.py
"""
from __future__ import annotations

import base64
import io
import json
import os
import pathlib
import urllib.request

HERE = pathlib.Path(__file__).resolve().parent
RES = HERE / "results"


def _login() -> str:
    base = os.environ["TENSOR_API_BASE"].rstrip("/")
    body = json.dumps({"username": os.environ["TENSOR_AGENT_USER"],
                       "password": os.environ["TENSOR_AGENT_PASS"]}).encode()
    req = urllib.request.Request(base + "/auth/login", data=body, method="POST")
    req.add_header("Content-Type", "application/json")
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.loads(r.read())["access_token"]


def _small_png(path: pathlib.Path, width: int = 900) -> str:
    from PIL import Image

    im = Image.open(path).convert("RGB")
    if im.width > width:
        im = im.resize((width, int(im.height * width / im.width)), Image.LANCZOS)
    im = im.quantize(colors=64, method=Image.MEDIANCUT)
    buf = io.BytesIO()
    im.save(buf, format="PNG", optimize=True)
    return base64.b64encode(buf.getvalue()).decode()


def main() -> int:
    idx = json.loads((RES / "figures_index.json").read_text())
    md = (HERE / "m35570_report.md").read_text()
    figures = []
    for name, caption in idx.items():
        p = HERE / "figures" / f"{name}.png"
        if p.exists():
            figures.append({"name": name, "caption": caption, "png_base64": _small_png(p)})
    payload = {
        "title": "m35570 · DFG 2D-2 (Re=100) 圆柱绕流升力偏差根因定位与适用域闭环",
        "summary": ("复现 p9405/w1 的 35% 升力偏差：根因是交付估计器取整条记录全局极值"
                    "（启动瞬态最大值 + 另一周期最小值拼接），随网格不收敛；"
                    "改用丢弃 9 周期后的逐周期中位数后 D40 误差 +4.90%（<15% 机器判据 PASS，"
                    "未达 3% 地板）。"),
        "scenario_key": "LBM-P0-DFG",
        "mission_id": 35570,
        "tags": ["TensorLBM", "DFG-2D-2", "Re100", "root-cause", "estimator", "applicability-domain"],
        "markdown": md,
        "figures": figures,
    }
    body = json.dumps(payload, ensure_ascii=False).encode()
    base = os.environ["TENSOR_API_BASE"].rstrip("/")
    req = urllib.request.Request(base + "/tensor/reports", data=body, method="POST")
    req.add_header("Content-Type", "application/json")
    req.add_header("Authorization", "Bearer " + _login())
    with urllib.request.urlopen(req, timeout=120) as r:
        out = json.loads(r.read() or b"{}")
    print(json.dumps({"payload_bytes": len(body), "n_figures": len(figures),
                      "response": {k: out.get(k) for k in ("id", "report_id", "status", "title")}},
                     ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
