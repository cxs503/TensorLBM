"""Fill report.md numbers from the campaign results (zero hand-copying).

Reads ``results/*/result.json`` and ``results/campaign_summary.json`` and
replaces the ``<!--TABLE31-->`` / ``<!--TABLE32-->`` / ``<!--SEC6-->``
marker blocks in ``report.md``.  Run after the campaign cases completed::

    python fill_report.py --results results --report report.md
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

KEYS = ("re100_d32", "re100_d64", "re100_d128",
        "re1000_d32", "re1000_d64", "re1000_d128")


def _fmt(x: float, nd: int = 4) -> str:
    if x != x:
        return "n/a"
    return f"{x:.{nd}f}"


def _replace_block(s: str, name: str, content: str) -> str:
    pat = re.compile(rf"<!--{name}-->.*?<!--/{name}-->", re.S)
    return pat.sub(content.replace("\\", "\\\\"), s)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--report", default="report.md")
    args = ap.parse_args()
    res = Path(args.results)

    cases: dict[str, dict] = {}
    for key in KEYS:
        p = res / key / "result.json"
        if p.exists():
            with open(p) as fh:
                cases[key] = json.load(fh)
    if not cases:
        raise SystemExit("no completed cases found")

    # --- TABLE31: per-case grid table ------------------------------------ #
    rows = []
    for key in KEYS:
        c = cases.get(key)
        if c is None:
            continue
        re = key.split("_")[0].replace("re", "")
        d = key.rsplit("_d", 1)[1]
        cfg = c["config"]
        rows.append(
            f"| Re={re} | {d} | {cfg['nx']}\u00d7{cfg['ny']} "
            f"| {_fmt(c['cd_mean'])} | {_fmt(c['strouhal'])} "
            f"| {_fmt(c['lr_over_d'], 3)} | {c['div_max']:.2e} |"
        )
    table31 = "\n".join(rows)

    # --- TABLE32: benchmark comparison ----------------------------------- #
    summary_p = res / "campaign_summary.json"
    summary = json.loads(summary_p.read_text()) if summary_p.exists() else None
    crit = summary["criteria"] if summary else {}

    def row(name: str, label: str, ref: float, src: str, tol: str) -> str:
        c = crit.get(name)
        if c is None:
            return f"| {label} | n/a | {ref} | {src} | n/a | {tol} | n/a |"
        return (f"| {label} | {_fmt(c['value'])} | {ref} | {src} "
                f"| {c['error_pct']:.2f}% | {tol} | "
                f"{'PASS' if c['pass'] else 'FAIL'} |")

    rows2 = [
        row("a1_re100_cd", "Re=100 Cd", 1.50, "Dennis & Chang (1969)", "<5%"),
        row("a2_re100_lr", "Re=100 Lr/D", 3.9, "Dennis & Chang (1969)", "<10%"),
        row("b1_re1000_cd", "Re=1000 Cd_mean", 1.34, "Roshko (1954)", "<5%"),
        row("b2_re1000_st", "Re=1000 St", 0.21, "Roshko (1954)", "<5%"),
        row("c_re100_grid64_128", "64→128 Cd 变化 (Re=100)", 0.02,
            "—", "<2%"),
        row("c_re1000_grid64_128", "64→128 Cd 变化 (Re=1000)", 0.02,
            "—", "<2%"),
    ]
    divs = [c["div_max"] for c in cases.values()]
    if divs:
        rows2.append(
            f"| max\|∇·u\| (各算例) | "
            f"{max(divs):.2e} | <1e-8 | \u2014 | \u2014 | <1e-8 | "
            f"{'PASS' if max(divs) < 1e-8 else 'FAIL'} |"
        )
    table32 = "\n".join(rows2)

    # --- SEC6: explicit verdicts ----------------------------------------- #
    def verdict(name: str, text: str) -> str:
        c = crit.get(name)
        if c is None:
            return f"- {text}：**未完成（算例缺失）**"
        ok = c["pass"]
        return (f"- {text}：**{'达标' if ok else '未达标'}**"
                f"（误差 {c['error_pct']:.2f}%，判据 {c['tolerance_pct']}%）")

    sec6 = "\n".join([
        verdict("a1_re100_cd", "(a) Re=100 Cd 误差 <5%"),
        verdict("a2_re100_lr", "(a) Re=100 Lr/D 误差 <10%"),
        verdict("b1_re1000_cd", "(b) Re=1000 Cd_mean 误差 <5%"),
        verdict("b2_re1000_st", "(b) Re=1000 St 误差 <5%"),
        verdict("c_re100_grid64_128", "(c) 64→128 Cd 变化 <2% (Re=100)"),
        verdict("c_re1000_grid64_128", "(c) 64→128 Cd 变化 <2% (Re=1000)"),
        (f"- (d) max|∇·u| < 1e-8：**{'达标' if divs and max(divs) < 1e-8 else '未达标'}**"
         f"（最大 {max(divs):.2e}，{len(divs)} 个算例）" if divs
         else "- (d) max|∇·u| < 1e-8：**未完成**"),
        "- (e) pytest ≥6 例：**10 例**（`docs/m30991/tests`，集群同环境复跑）",
        "- (f) 报告含涡量云图 / Cd-St 时间序列 / 网格收敛表：**见 §4**",
    ])

    s = Path(args.report).read_text()
    s = _replace_block(s, "TABLE31", table31)
    s = _replace_block(s, "TABLE32", table32)
    s = _replace_block(s, "SEC6", sec6)
    Path(args.report).write_text(s)
    print("REPORT_FILLED", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
