import base64, json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

cats = ["passed", "failed", "skipped"]
vals = [4, 1, 5]
cols = ["#2e8b57", "#c0392b", "#95a5a6"]
fig, ax = plt.subplots(figsize=(5, 3.2), dpi=110)
b = ax.bar(cats, vals, color=cols)
for r, v in zip(b, vals):
    ax.text(r.get_x() + r.get_width() / 2, v + 0.1, str(v), ha="center", fontsize=10)
ax.set_title("m35032 R155 smoke: tests/test_aa_layout_xval.py (6.89 s)")
ax.set_ylabel("test count")
ax.set_ylim(0, 6)
fig.tight_layout()
fig.savefig("artifacts/m35032/fig_test_results.png")
print("fig ok")

md = open("docs/m35032/report.md", encoding="utf-8").read()
png = base64.b64encode(open("artifacts/m35032/fig_test_results.png", "rb").read()).decode()
rep = {
    "title": "R155 测试派单：TensorLBM 冒烟验证与 LBMSimulation layout API 失配缺陷记录（m35032）",
    "summary": "harness 全回路验证 PASS（4 passed/1 failed/5 skipped, 6.89s）；失败根因=LBMSimulation.__init__ 不接受 layout 关键字（测试与生产 API 失配），白名单限制下如实记录待修。",
    "scenario_key": "tensorlbm_r155_smoke",
    "mission_id": 35032,
    "tags": ["TensorLBM", "R155", "smoke", "defect-record", "harness"],
    "markdown": md,
    "figures": [{"name": "fig_test_results.png", "caption": "套件结果分布：4 passed / 1 failed / 5 skipped（6.89 s）", "png_base64": png}],
}
json.dump(rep, open("/tmp/report.json", "w", encoding="utf-8"), ensure_ascii=False)
print("json ok", len(png))
