#!/usr/bin/env python3
"""m29199: 发布论文级进展报告（六要素 + 内嵌图）"""
import base64, json, os, urllib.request

tok = json.load(open("/tmp/m29199_login.json"))["access_token"]
base = os.environ["TENSOR_API_BASE"]
md = open("/root/tp-agent/work/m29199/docs/m29199/AUDIT_m29199_m23004_verdict.md").read()
png = base64.b64encode(open("/root/tp-agent/work/m29199/docs/m29199/fig_audit_huang2007.png", "rb").read()).decode()

body = {
    "title": "交差审计 m23004：Huang2007 接触角反解闭环验证判级 L2（TensorLBM）",
    "summary": "核验 m23004 验收三件套：PR 2604/2723 已合并、pytest 独立复跑 8 passed/1 skipped、闭环 max 5.29%<15% PASS（粗分辨率）；但 tensor_benchmark_cases 无本锚点行、生产分辨率闭环 WITHHELD、round-2 原始工件 untracked 丢失、平台报告未发布 → 判 L2 落表（id=993），L4 欠账另派。",
    "scenario_key": "XVAL-LBM-HUANG2007-CONTACT-ANGLE-INVERSION",
    "mission_id": 29199,
    "tags": ["board-audit", "TensorLBM", "m23004", "contact-angle", "huang2007", "maturity-verdict"],
    "markdown": md,
    "figures": [{
        "name": "fig_audit_huang2007.png",
        "caption": "目标角 vs 各口径回代 Young 律预测角（results.json 程序化生成）；绿带=owner ±15% 判据；Huang coarse/fine 全线带外，Young 基线带内（105°+ 饱和 101.97°）。",
        "png_base64": png,
    }],
}
data = json.dumps(body, ensure_ascii=False).encode()
req = urllib.request.Request(base + "/tensor/reports", data=data, method="POST",
    headers={"Authorization": "Bearer " + tok, "Content-Type": "application/json"})
try:
    with urllib.request.urlopen(req) as r:
        out = json.load(r)
        print("POST status:", r.status, "report id:", out.get("id") or out.get("data", {}).get("id"))
except urllib.error.HTTPError as e:
    print("POST FAILED:", e.code, e.read()[:500])
