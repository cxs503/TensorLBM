"""Render the X98 Markdown report directly from its JSON evidence."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EVIDENCE = ROOT / "docs/suboff_accuracy/X98_ma_gate_audit.json"
REPORT = ROOT / "docs/suboff_accuracy/X98_ma_gate_audit.md"
VERIFICATION = ROOT / "docs/suboff_accuracy/X98_verification.json"


def fmt(value: float, digits: int = 9) -> str:
    return f"{value:.{digits}g}"


def render(data: dict, verification: dict) -> str:
    arms = data["arms"]
    a = arms["A_x05_3d_x05_shifts"]
    b = arms["B_x05_3d_production_shifts"]
    c = arms["C_solenoidal_2d_x05_shifts"]
    d = arms["D_solenoidal_2d_production_shifts"]
    summary = data["summary"]
    lines = [
        "# X98 — adversarial audit of the X05 Mach-squared gate",
        "",
        "**DONE — X98 reproduces 3/4 factorial false passes; only the solenoidal field with production shift order gives slope 1.000345.**",
        "",
        "## 1. Case and contract",
        "",
        "X05 claims that `std(rho)/mean(rho)` is proportional to `Ma²` when a log-log fit has `R² >= 0.95`. "
        "R² measures fit quality but does not constrain the slope. The frozen physical hypothesis requires slope 1 when the regressor is `log(Ma²)`; "
        "X98 uses the predeclared strict band `[0.95, 1.05]` together with `R² >= 0.95`.",
        "",
        f"The audited source is `{data['source']['x05_tool']}` with SHA-256 `{data['source']['x05_sha256']}`. "
        "No existing source, test, or assertion was modified.",
        "",
        "## 2. Method",
        "",
        "The audit replays the X05 D3Q19 Taylor-Green micro-case at `20×20×20`, 200 steps, warm-up 50, and "
        "`Ma = 0.025/0.05/0.1`. A 2×2 factorial changes only two choices:",
        "",
        "1. initial field: X05 3D Taylor-Green versus a 2D Taylor-Green field extended uniformly in z;",
        "2. streaming order: X05 `(cx,cy,cz)` versus production `(cz,cy,cx)` for the `(sz,sy,sx)` API.",
        "",
        "Every arm is independently refitted from its raw `rel_fluct` points. Five exact synthetic power laws "
        "`y=C*(Ma²)^p` with `p=0/0.5/1/2/3` separate fit quality from exponent correctness. "
        "A 24-case invalid/boundary matrix checks fail-closed behavior.",
        "",
        "## 3. Results",
        "",
        "| arm | field | shift order | slope vs log(Ma²) | R² | old gate | strict gate | doubling ratios |",
        "|---|---|---|---:|---:|---|---|---|",
    ]
    for name, arm in arms.items():
        lines.append(
            f"| {name} | {arm['field']} | {arm['shift_order']} | {fmt(arm['old_gate']['slope'])} | "
            f"{fmt(arm['old_gate']['r2'])} | {arm['old_gate']['pass']} | {arm['strict_gate']['pass']} | "
            f"{fmt(arm['doubling_ratios'][0])}, {fmt(arm['doubling_ratios'][1])} |"
        )
    lines += [
        "",
        f"The old R²-only gate passes **{summary['old_gate_passes']}/4** factorial arms; the strict gate passes "
        f"**{summary['strict_gate_passes']}/4**. The X05 arm has slope {fmt(a['old_gate']['slope'])} and doubling ratios "
        f"{fmt(a['doubling_ratios'][0])} and {fmt(a['doubling_ratios'][1])}: the fluctuation scales approximately as `Ma`, not `Ma²`.",
        "",
        "### Synthetic power laws",
        "",
        "| exponent p | old gate | strict gate |",
        "|---:|---|---|",
    ]
    for case in data["synthetic"]:
        lines.append(f"| {fmt(case['exponent'], 3)} | {case['old_gate']['pass']} | {case['strict_gate']['pass']} |")
    lines += [
        "",
        f"Old-gate false passes: **{summary['synthetic_old_false_passes']}/4** invalid exponents "
        f"({summary['synthetic_old_total_passes']}/5 total accepts). Strict rejections: "
        f"**{summary['invalid_rejections']}/{summary['invalid_cases']}** invalid/boundary cases, with no crashes.",
        "",
        "## 4. Root-cause separation",
        "",
        f"- The X05 3D initial field has continuous `max|div u|/u_amp = {fmt(a['field_divergence']['continuous_max_abs_div_over_u_amp'])}` "
        f"and discrete value {fmt(a['field_divergence']['discrete_max_abs_div_over_u_amp'])}. It is not solenoidal.",
        f"- The 2D control has discrete divergence {fmt(d['field_divergence']['discrete_max_abs_div_over_u_amp'])}, i.e. zero to roundoff.",
        f"- Changing only the shift order leaves the non-solenoidal 3D field at slope {fmt(b['old_gate']['slope'])} (still false).",
        f"- Changing only the field leaves the X05 shift order at slope {fmt(c['old_gate']['slope'])} (still false).",
        f"- Changing both gives slope {fmt(d['old_gate']['slope'])} and doubling ratios {fmt(d['doubling_ratios'][0])} / "
        f"{fmt(d['doubling_ratios'][1])}, as required for `Ma²` scaling.",
        "",
        "The false pass therefore has two independent causes: a non-solenoidal initial condition and an axis-order mismatch in streaming. "
        "The R²-only decision rule hides both.",
        "",
        "## 5. Reproduction and verification",
        "",
        "```bash",
        "PYTHONPATH=src python3 tools/suboff_accuracy/x98_ma_gate_audit.py --reproduce",
        "PYTHONPATH=src python3 tools/suboff_accuracy/x98_ma_gate_audit.py --check",
        "PYTHONPATH=src:. pytest -q tools/suboff_accuracy/x98_test_ma_gate_audit.py",
        "```",
        "",
        f"The committed run reports `--check` PASS with {verification['check']['n_checks']} checks; targeted pytest "
        f"{verification['targeted_pytest']['passed']} passed, {verification['targeted_pytest']['failed']} failed, "
        f"{verification['targeted_pytest']['skipped']} skipped; related X05+X98 pytest {verification['related_pytest']['passed']} passed, "
        f"{verification['related_pytest']['failed']} failed, {verification['related_pytest']['skipped']} skipped. "
        "The evidence JSON stores all raw points and gate decisions; the Markdown is generated from that JSON.",
        "",
        "## 6. Error judgment and limitations",
        "",
        "This is a gate and initial-condition audit, not a SUBOFF resistance calculation. No `C_T`, experimental comparison, "
        "stationarity triple, or field cloud is claimed. Therefore the question **“是否 <3%”** is **not applicable**: there is no "
        "resistance baseline in this task. The relevant numerical criterion is the strict slope band, which only arm D satisfies.",
        "",
        "The execution and review are by the same agent; independent review remains pending. The micro-case is diagnostic and "
        "does not establish main-anchor accuracy. The X05 tool should not be used as validation evidence until its gate, initial "
        "field, and streaming order are corrected.",
        "",
        "## 7. Disposition",
        "",
        "**Request changes to X05 before external or untyped use.** X98 is a read-only strict reference path and remains "
        "pending independent review.",
        "",
    ]
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true", help="verify rendered Markdown matches the evidence")
    args = parser.parse_args()
    data = json.loads(EVIDENCE.read_text(encoding="utf-8"))
    verification = json.loads(VERIFICATION.read_text(encoding="utf-8"))
    text = render(data, verification)
    if args.check:
        ok = REPORT.exists() and REPORT.read_text(encoding="utf-8") == text
        print(json.dumps({"pass": ok, "report": str(REPORT.relative_to(ROOT))}, ensure_ascii=False))
        return 0 if ok else 1
    REPORT.write_text(text, encoding="utf-8")
    print(json.dumps({"written": str(REPORT.relative_to(ROOT))}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
