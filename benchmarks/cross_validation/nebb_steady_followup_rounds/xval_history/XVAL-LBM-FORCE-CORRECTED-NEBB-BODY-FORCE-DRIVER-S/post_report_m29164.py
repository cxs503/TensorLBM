#!/usr/bin/env python3
"""Publish the round-8 paper-grade report of anchor XVAL-LBM-FORCE-CORRECTED-NEBB-BODY-FORCE-DRIVER-S.

The markdown is the generated ``REPORT_R8.md`` (every number injected from the
committed artifacts), the figures are the PNGs produced by the same run.  The
payload is size-capped: the platform silently drops report payloads above
~250 KB, so the PNGs are downscaled and the total base64 budget is checked
before the POST.

    PYTHONPATH=src python benchmarks/cross_validation/nebb_steady_followup_rounds/xval_history/XVAL-LBM-FORCE-CORRECTED-NEBB-BODY-FORCE-DRIVER-S/post_report_m29164.py
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import os
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
NODE = "XVAL-LBM-FORCE-CORRECTED-NEBB-BODY-FORCE-DRIVER-S"
ART = REPO / "xval" / NODE / "artifacts"
AGENT_ENV = Path("/root/tp-agent/agent.env")
MAX_PAYLOAD_BYTES = 240_000  # platform drops payloads above ~250 KB


def env() -> dict:
    out = {}
    for line in AGENT_ENV.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            out[k] = v
    return out


def login(base: str, user: str, password: str) -> str:
    req = urllib.request.Request(base.rstrip("/") + "/auth/login", method="POST",
                                 data=json.dumps({"username": user, "password": password}).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.loads(r.read())["access_token"]


def shrink(png: Path, max_w: int = 900) -> bytes:
    """Downscale a PNG and re-encode it (keeps the report payload small).

    Tall multi-panel figures stay heavy even after resizing, so the image is
    additionally quantised to an adaptive palette -- the figures are line art,
    the palette version is visually equivalent at report size.
    """
    from PIL import Image

    img = Image.open(png).convert("RGB")
    if img.width > max_w:
        h = int(img.height * max_w / img.width)
        img = img.resize((max_w, h), Image.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=True)
    data = buf.getvalue()
    if len(data) > 60_000:
        for colors in (256, 128, 64):
            q = img.convert("P", palette=Image.ADAPTIVE, colors=colors)
            buf = io.BytesIO()
            q.save(buf, format="PNG", optimize=True)
            if len(buf.getvalue()) < len(data):
                data = buf.getvalue()
            if len(data) <= 60_000:
                break
    return data


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--markdown", default=f"benchmarks/cross_validation/nebb_steady_followup_rounds/xval_history/{NODE}/REPORT_R8.md")
    ap.add_argument("--mission-id", type=int, default=29164)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)

    e = env()
    base = e["TENSOR_API_BASE"]
    md = (REPO / args.markdown).read_text(encoding="utf-8")

    wanted = [
        (ART / "fig_profile.png", "Steady ux(y): simulation vs closed-form Poiseuille parabola (with wall-model controls)"),
        (ART / "fig_convergence.png", "Grid convergence of the profile error (log-log, ~2nd order)"),
        (ART / "startup" / "fig_startup_profiles.png", "Impulsive start-up: profiles vs the closed-form start-up series"),
    ]
    figures = []
    budget = MAX_PAYLOAD_BYTES - len(md.encode()) - 4000
    for png, caption in wanted:
        if not png.is_file():
            print(f"skip (missing): {png}")
            continue
        data = b""
        for width in (900, 760, 640, 520):
            data = shrink(png, width)
            if len(data) <= budget:
                break
        if len(data) > budget:
            print(f"skip (too big even at 520 px): {png} {len(data)}B > {budget}B")
            continue
        budget -= len(data)
        figures.append({
            "name": png.stem.replace("-", "_") + ".png",
            "caption": caption[:300],
            "png_base64": base64.b64encode(data).decode(),
        })
    payload = {
        "title": f"{NODE} round 8: force-corrected NEBB + body-force driver, machine-gated evidence",
        "summary": (
            "返修轮2（m17759）：L1 判决的根因是瞬态战役工件写在 gitignore 目录，裁判解析不到 6 条声明路径中的 2 条，"
            "整包塌级。修法：工件移入被跟踪目录并整体重跑（集群 cj6901/cj6904），再用平台裁判自身回放证据包"
            "（gate_check.py → L5, why=[]）。稳态抛物线误差与跨臂差为舍入级；D3Q19 主路径与第 7 轮 11 % 点误差"
            "作为未闭合项如实保留。"
        ),
        "scenario_key": NODE,
        "mission_id": args.mission_id,
        "tags": ["TensorLBM", "XVAL", "NEBB", "body-force", "maturity-gate", "rework-round-2"],
        "markdown": md,
        "figures": figures,
    }
    blob = json.dumps(payload, ensure_ascii=False).encode()
    print(f"payload bytes: {len(blob)} (budget {MAX_PAYLOAD_BYTES})")
    if len(blob) > MAX_PAYLOAD_BYTES:
        print("payload too large -- shrink figures and retry")
        return 1
    if args.dry_run:
        print("dry run: not posted")
        return 0

    token = login(base, e["TENSOR_AGENT_USER"], e["TENSOR_AGENT_PASS"])
    req = urllib.request.Request(base.rstrip("/") + "/tensor/reports", method="POST",
                                 data=blob, headers={
                                     "Content-Type": "application/json",
                                     "Authorization": "Bearer " + token})
    try:
        with urllib.request.urlopen(req, timeout=180) as r:
            out = json.loads(r.read() or b"{}")
    except urllib.error.HTTPError as e:
        body = e.read().decode(errors="replace")[:1500]
        print(f"HTTP {e.code}: {body}")
        raise
    print(json.dumps(out, ensure_ascii=False)[:600])
    rid = out.get("id") or (out.get("data") or {}).get("id")
    print(f"report id = {rid}")
    return 0 if rid else 1


if __name__ == "__main__":
    raise SystemExit(main())
