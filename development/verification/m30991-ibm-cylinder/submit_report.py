"""Publish the m30991 paper-grade progress report to the Tensor API.

Reads ``report.md`` and ``figures/*.png`` (captions from ``figures.json``),
builds the JSON payload, logs in, and POSTs to ``/tensor/reports``.

Usage::

    python submit_report.py --report report.md --figures figures \
        [--api-base $TENSOR_API_BASE]
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import re
import urllib.request
from pathlib import Path

FIGURE_CAPTIONS = {
    "vorticity_re100_d128.png": "图1 Re=100 稳态尾流涡量云图（D/Δx=128）",
    "pressure_re100_d128.png": "图2 Re=100 压力场（D/Δx=128）",
    "streamlines_re100_d128.png": "图3 Re=100 速度流线（D/Δx=128）",
    "centerline_re100_d128.png": "图4 Re=100 中心线速度分布（D/Δx=128）",
    "vorticity_re1000_d128.png": "图5 Re=1000 涡脱落涡量云图（D/Δx=128，最大|Cl|相位）",
    "timeseries_re1000_d128.png": "图6 Re=1000 Cd/Cl 时间序列（D/Δx=128）",
    "grid_convergence.png": "图7 Cd 网格收敛（两 Re，含实验参考线）",
}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--report", default="report.md")
    ap.add_argument("--figures", default="figures")
    ap.add_argument("--api-base", default=os.environ.get("TENSOR_API_BASE", ""))
    args = ap.parse_args()

    api = args.api_base.rstrip("/")
    user = os.environ.get("TENSOR_AGENT_USER", "")
    pw = os.environ.get("TENSOR_AGENT_PASS", "")
    if not api or not user:
        raise SystemExit("TENSOR_API_BASE / TENSOR_AGENT_USER not set")

    # login
    req = urllib.request.Request(
        api + "/tensor/login",
        data=json.dumps({"username": user, "password": pw}).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=30) as r:
        token = json.loads(r.read())["access_token"]

    md = Path(args.report).read_text()
    fdir = Path(args.figures)
    # API payload budget: <250KB total, ~60KB per figure (KNOWN_TRAPS 2026-11-03)
    api_names = ["vorticity_re100_d128.png", "vorticity_re1000_d128.png",
                 "timeseries_re1000_d128.png"]
    figures = []
    for name in api_names:
        p = fdir / name
        if not p.exists():
            continue
        data = p.read_bytes()
        if len(data) > 55 * 1024:
            try:
                from PIL import Image
                import io

                im = Image.open(io.BytesIO(data))
                w, h = im.size
                scale = min(1.0, (700.0 / w))
                if scale < 1.0:
                    im = im.resize((int(w * scale), int(h * scale)), Image.LANCZOS)
                buf = io.BytesIO()
                im.save(buf, format="PNG", optimize=True)
                data = buf.getvalue()
            except Exception as e:  # noqa: BLE001
                print(f"downscale failed for {name}: {e}", flush=True)
        b64 = base64.b64encode(data).decode()
        figures.append({"name": name, "caption": FIGURE_CAPTIONS[name],
                        "png_base64": b64})

    payload = {
        "title": "m30991 LBM 浸没边界法圆柱绕流验证：Re=100 稳态 / Re=1000 涡脱落（D/Δx=32/64/128）",
        "summary": (
            "在 TensorLBM D2Q9+直接forcing IBM 上完成圆柱绕流零验证：Re=100 对标 "
            "Dennis & Chang（Cd、Lr/D），Re=1000 对标 Roshko（Cd_mean、St），"
            "20D×10D 域、D/Δx=32/64/128 网格收敛、max|∇·u|<1e-8 质量守恒、"
            "pytest 10 例。数字全部由 results/*.json 程序化注入。"
        ),
        "scenario_key": "lbm-ibm-cylinder-validation",
        "mission_id": 30991,
        "tags": ["TensorLBM", "IBM", "cylinder", "Re100", "Re1000", "validation", "m30991"],
        "markdown": md,
        "figures": figures,
    }
    with open("/tmp/m30991_report.json", "w") as fh:
        json.dump(payload, fh)
    size_kb = os.path.getsize("/tmp/m30991_report.json") / 1024
    print(f"payload {size_kb:.0f} KB, {len(figures)} figures", flush=True)
    if size_kb > 240:  # KNOWN_TRAPS: >250KB silent 500
        raise SystemExit("payload too large (>240KB); downscale figures first")

    req = urllib.request.Request(
        api + "/tensor/reports",
        data=json.dumps(payload).encode(),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {token}",
        },
    )
    with urllib.request.urlopen(req, timeout=120) as r:
        out = json.loads(r.read())
    print("REPORT_SUBMITTED", json.dumps(out)[:400], flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
