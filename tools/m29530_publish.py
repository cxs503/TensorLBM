#!/usr/bin/env python3
"""m29530: 发布交差审计报告（六要素，数字全部来自已核验文件/SQL，零手抄）"""
import json, os, urllib.request, urllib.error

BASE = os.environ["TENSOR_API_BASE"]
tok = open("/tmp/m29530_token").read().strip()

md = open("/root/tp-agent/work/m29530/docs/m29530/AUDIT_m23039_LBM-P0-COLLISION.md").read()

payload = {
    "title": "交差审计 m23039（LBM-P0-COLLISION 碰撞算子适用域实证）：裁定 L2，L4 基准声明未证（CLAIMED_NOT_PROVEN）",
    "summary": "基准裁判：锚点 LBM-P0-COLLISION 无注册基准行（0/219）、tensorbench_results 0 行、平台 L4 端点判 CLAIMED_NOT_PROVEN；真实交付=RLBM 1 行缺陷修复（并入 main）+TG2D N32 初值（BGK -0.0225%/TRT -0.2332%/RLBM -40.3041%→-0.0472%）；圆柱/通道流未跑、报告含 6 个无支撑 N64/N128 估计值、tensor_reports 20772 为一行 stub。verdict id=1085 level=2 已落表。",
    "scenario_key": "board_audit_m23039_lbm_p0_collision",
    "mission_id": 29530,
    "tags": ["board-audit", "LBM-P0-COLLISION", "m23039", "maturity-verdict"],
    "markdown": md,
    "figures": [],
}

data = json.dumps(payload, ensure_ascii=False).encode()
r = urllib.request.Request(BASE + "/tensor/reports", data=data, method="POST")
r.add_header("Content-Type", "application/json")
r.add_header("Authorization", "Bearer " + tok)
try:
    with urllib.request.urlopen(r, timeout=60) as resp:
        out = json.loads(resp.read().decode())
        print("POST status", resp.status)
        print(json.dumps(out, ensure_ascii=False)[:800])
except urllib.error.HTTPError as e:
    print("POST failed", e.code)
    print(e.read().decode()[:800])
