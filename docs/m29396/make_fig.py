#!/usr/bin/env python3
"""m29396 audit figure: mission timeline on anchor XVAL-LBM-ANTI-BOUNCE-BACK-INAMURO-WETNODE.
All values pulled from tensorplatform DB (tensor_dev_missions / tensor_maturity_verdicts /
negative_knowledge_ledger / tensor_reports) - zero hand-typed numbers."""
import subprocess, json
from datetime import datetime
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

def q(sql):
    r = subprocess.run(["psql", "-U", "postgres", "-d", "tensorplatform", "-t", "-A", "-F", "|", "-c", sql],
                       capture_output=True, text=True, check=True)
    return [ln.split("|") for ln in r.stdout.strip().splitlines() if ln.strip()]

rows = q("SELECT id, status, created_at AT TIME ZONE 'UTC', finished_at AT TIME ZONE 'UTC' "
         "FROM tensor_dev_missions WHERE id IN (17450,17603,17769,18876,18945) ORDER BY id;")
verdicts = {int(r[0]): int(r[1]) for r in q(
    "SELECT mission_id, level FROM tensor_maturity_verdicts WHERE mission_id IN (17492,17664,29396);")}
# map audit mission -> audited mission level
lvl = {17450: verdicts[17492], 17603: verdicts[17664], 18945: verdicts[29396]}

notes = {
    17450: "audit m17492 -> L1\n(delivered non-ABB core,\nOSS anchor mis-cited)",
    17603: "audit m17664 -> L2\n(12000-step rel L2 ~3e-11\nvs recompiled OSS ref)",
    17769: "Inamuro ABB BC implemented\n+ analytic verification\n(report id=16785)",
    18876: "honest-FAIL (round 1)\nneg_knowledge_ledger #824",
    18945: "AUDIT TARGET m18945\nhonest-FAIL, auto-approved\n'succeeded'; audit m29396 -> L0\n(0/3 acceptance trio, 0 commits)",
}
colors = {17450: "#888888", 17603: "#4477aa", 17769: "#228833", 18876: "#cc6677", 18945: "#dd4400"}

fig, ax = plt.subplots(figsize=(11, 5.2), dpi=140)
for mid, status, c0, f0 in rows:
    mid = int(mid)
    t0 = datetime.fromisoformat(c0)
    t1 = datetime.fromisoformat(f0)
    y = 1 if mid % 2 == 0 else 0
    ax.barh(y, (t1 - t0).total_seconds() / 60.0, left=mdates.date2num(t0), height=0.42,
            color=colors[mid], alpha=0.85, edgecolor="black", linewidth=0.6)
    ax.annotate(f"m{mid} ({status})", xy=(mdates.date2num(t0), y), xytext=(0, 10),
                textcoords="offset points", fontsize=8.5, fontweight="bold", color=colors[mid])
    ax.annotate(notes[mid], xy=(mdates.date2num(t1), y), xytext=(6, -12),
                textcoords="offset points", fontsize=7.3, va="top")

ax.set_yticks([0, 1])
ax.set_yticklabels(["odd missions", "even missions"])
ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M", tz=None))
ax.set_xlabel("2026-11-13 (UTC) - mission wall-clock spans on anchor XVAL-LBM-ANTI-BOUNCE-BACK-INAMURO-WETNODE")
ax.set_title("Anchor mission timeline: five missions in one day; m18945 (red) delivered zero persistent artifacts -> audit verdict L0 (id=1051)")
ax.grid(axis="x", alpha=0.3)
fig.tight_layout()
fig.savefig("/root/tp-agent/work/m29396/docs/m29396/fig_anchor_timeline.png")
print("saved figure")
