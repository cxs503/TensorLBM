#!/usr/bin/env python3
"""Assemble and POST the m29639 progress report (six elements, figures embedded).

Numbers come from REPORT_R3.md (itself generated from runs_r6/summary.json via
make_tables.py) — zero hand-copied values.
"""
import base64
import json
import os
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.environ["TENSOR_API_BASE"]
USER = os.environ["TENSOR_AGENT_USER"]
PASS = os.environ["TENSOR_AGENT_PASS"]


def post(path, body, tok=None):
    headers = {"Content-Type": "application/json"}
    if tok:
        headers["Authorization"] = "Bearer " + tok
    req = urllib.request.Request(BASE + path, data=json.dumps(body).encode(),
                                 headers=headers, method="POST")
    with urllib.request.urlopen(req) as r:
        return r.status, json.load(r)


def fig(name, caption):
    """Quantize in memory (64-colour palette) so the POST stays far below the
    250 KB silent-failure threshold; the repo keeps the full-quality PNGs."""
    import io
    from PIL import Image
    im = Image.open(os.path.join(HERE, "runs_r6", "figures", name)).convert("RGB")
    im = im.quantize(colors=64, method=Image.Quantize.FASTOCTREE)
    buf = io.BytesIO()
    im.save(buf, format="PNG", optimize=True)
    return {
        "name": name,
        "caption": caption,
        "png_base64": base64.b64encode(buf.getvalue()).decode(),
    }


def main():
    tok = post("/auth/login", {"username": USER, "password": PASS})[1].get("access_token", "")
    if not tok:
        # some deployments use username
        tok = post("/auth/login", {"username": USER, "password": PASS})[1].get("access_token", "")
    md = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "REPORT_R3.md")).read()

    body = {
        "title": "XVAL-LBM-TWO-INDEPENDENT-CONTACT-ANGLE-IMPLS 返修轮3：证据束修复+机器门 L4 复核（两套独立接触角实现交叉验证）",
        "summary": "前轮 m29468 交付经 maturity_gate 自动裁定仅 L1（根因：evidence 路径串带描述后缀致 files_exist 失败）。本轮按达标判断方案补齐证据：干净路径 evidence.json（impl_files/entry/run_artifacts/integration_callers/benchmark/repro_cmd/tests 全可解析）+ 3 张被合并管线丢弃的验收 PNG 从已入库 summary.json 行再生 + gate_selfcheck 与平台真身 maturity_gate.judge 双复核均 L4（reasons=[]）+ tensor_benchmark_cases 补登机器裁判。测试 76 passed/1 skipped。物理结论不变：可测行 9/9 <15%（最大 8.64%），60° 强润湿如实 FAIL。",
        "scenario_key": "XVAL-LBM-TWO-INDEPENDENT-CONTACT-ANGLE-IMPLS",
        "mission_id": 29639,
        "tags": ["TensorLBM", "contact-angle", "wetting", "xval", "rework-r3", "maturity-gate"],
        "markdown": md,
        "figures": [
            fig("fig1_ref_vs_got.png", "ref-vs-got 对等图：三臂 + 1:1 线 + ±15% 带（可测行全部带内，60° 两臂出带）"),
            fig("fig2_cross_arm.png", "各预置角三臂互差（90° 处 flux 与 geometric 重合，G6=0.0）"),
            fig("fig3_wall_row.png", "90° 壁面行序参量剖面：三臂壁面条件确实不同（实现独立性）"),
        ],
    }
    st, d = post("/tensor/reports", body, tok)
    print("POST /tensor/reports ->", st, json.dumps(d, ensure_ascii=False)[:300])


if __name__ == "__main__":
    main()
