#!/usr/bin/env python3
"""Publish m29988 board-audit report (CASE-MCMP-LAPLACE L4 verification)."""
import base64, json, os, subprocess, urllib.request

API = os.environ.get("TENSOR_API_BASE", "http://127.0.0.1:8010/api/v1")
USER = "eco_admin"
PASS = "EcoTest!2026pass"
MD = "/root/tp-agent/work/m29988/audit_m29970/report_m29988.md"
FIG = "/root/tp-agent/work/m29988/audit_m29970/figures/audit_m29970_findings.png"

def api(method, path, payload=None, token=None):
    req = urllib.request.Request(API + path, method=method)
    req.add_header("Content-Type", "application/json")
    if token:
        req.add_header("Authorization", "Bearer " + token)
    data = json.dumps(payload).encode() if payload is not None else None
    try:
        with urllib.request.urlopen(req, data=data, timeout=60) as r:
            return r.status, json.loads(r.read() or b"{}")
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read() or b"{}")

c, d = api("POST", "/auth/login", {"username": USER, "password": PASS})
tok = d.get("access_token") if c == 200 else None
print("login:", c, "token:", bool(tok))

markdown = open(MD).read()
fig_b64 = base64.b64encode(open(FIG, "rb").read()).decode()
payload = {
    "title": "m29988 交差审计：m29970 CASE-MCMP-LAPLACE 裁定 L4（基准验证成立，报告「逐半径」表列映射缺陷）",
    "summary": "独立核验 m29970（CASE-MCMP-LAPLACE·TensorLBM·succeeded）：run_artifacts 4 工件 git-tracked 非空、"
               "benchmark 27 行（主判据 Laplace 半径无关性全部 <5%，max 2.54%；绝对 σ 锚 honest FAIL 0/12）、"
               "repro_cmd 可执行（--quick 冒烟 tol_family_pass=true）；报告六段齐全但 ③ 段「逐半径」表列映射错误"
               "（-2054% 为 Route-B 数据误标）。裁定 L4，verdict id=1189 落表（board-audit）。",
    "scenario_key": "CASE-MCMP-LAPLACE",
    "mission_id": 29988,
    "tags": ["board-audit", "maturity", "TensorLBM", "Laplace", "MCMP"],
    "markdown": markdown,
    "figures": [{"name": "audit_m29970_findings.png",
                 "caption": "Panel A: Laplace 半径无关性验证（全部 <5%）；Panel B: 报告「逐半径」表 rel_err 列缺陷（-2054% 为 Route-B 误标，真实 1.7%）",
                 "png_base64": fig_b64}],
}
c, d = api("POST", "/tensor/reports", payload, tok)
print("publish:", c, str(d)[:200])
