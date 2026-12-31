"""Render the T10 verification-debt report from the collected evidence JSON.

Reads ``docs/theme-siteadapt-1231-1057-30_gemm_vs_eager_regimes.json`` (written
by ``tests/test_theme-siteadapt-1231-1057-30_gemm_vs_eager_regimes.py``) and
writes ``docs/theme-siteadapt-1231-1057-30_gemm_vs_eager_regimes.md``.  Every
number in the report is injected from the JSON; nothing is transcribed by hand.

Usage::

    python3 tools/theme-siteadapt-1231-1057-30_render_report.py
"""

from __future__ import annotations

import json
from pathlib import Path

TASK_KEY = "theme-siteadapt-1231-1057-30"
REPO = Path(__file__).resolve().parents[1]
EVIDENCE = REPO / "docs" / f"{TASK_KEY}_gemm_vs_eager_regimes.json"
REPORT = REPO / "docs" / f"{TASK_KEY}_gemm_vs_eager_regimes.md"


def _fmt(value) -> str:
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, float):
        return f"{value:.3e}"
    return str(value)


def render(ev: dict) -> str:
    tol = ev["thresholds"]
    rerun = ev["published_module_rerun"]
    stale = ev["stale_evidence_probe"]
    repro = ev["protocol_reproduction"]
    regimes = ev["regimes"]
    arms = ev["arm_separation_probe"]

    lines: list[str] = []
    add = lines.append
    add(f"# T10 verification debt and regime extension for the GEMM-vs-eager guard")
    add("")
    add(f"Task key: `{TASK_KEY}`")
    add("")
    add("## Scope")
    add("")
    add(
        "The published guard bounds the D2Q9 BGK GEMM collision against the eager "
        "reference path on fp64, contiguous, grad-free inputs. This report records "
        "(a) a re-run of the published module on current main, (b) an independent "
        "re-derivation of its headline numbers, (c) the same comparison in four "
        "regimes the published claim leaves unbounded plus a spatially varying "
        "relaxation time, and (d) structural probes of the two arms and of the "
        "published evidence flow."
    )
    add("")
    add("## Thresholds (declared before measurement)")
    add("")
    add("| quantity | tolerance |")
    add("| --- | --- |")
    add(f"| fp64 GEMM-vs-eager max relative difference | {_fmt(tol['rel_tol_fp64'])} (inherited, not relaxed) |")
    add(f"| fp32 GEMM-vs-eager max relative difference | {_fmt(tol['rel_tol_fp32'])} (predeclared) |")
    add(f"| reproduction agreement, absolute quantities | {_fmt(tol['repro_rel_tol'])} (relative) |")
    add(f"| reproduction agreement, difference metrics | {_fmt(tol['repro_diff_tol'])} (absolute) |")
    add("")
    add("## Published module re-run (isolated temporary tree)")
    add("")
    add(f"- exit code: {rerun['rc']}")
    counts = rerun["counts"]
    add(
        "- counts: "
        + ", ".join(f"{k}={v}" for k, v in sorted(counts.items()))
    )
    add(f"- green on current main: {_fmt(ev['published_module_green'])}")
    add("")
    add("## Stale-evidence probe")
    add("")
    add(
        "The published module regenerates its evidence file only in its first test; "
        "the other two tests read that file. The probe re-runs the module with the "
        "GEMM collision operator sabotaged and the regenerating test deselected."
    )
    add("")
    add(f"- deselected run exit code: {stale['deselected_run']['rc']}")
    add(
        "- deselected run counts: "
        + ", ".join(f"{k}={v}" for k, v in sorted(stale["deselected_run"]["counts"].items()))
    )
    add(f"- evidence bytes unchanged by the deselected run: {_fmt(stale['evidence_bytes_unchanged'])}")
    add(f"- downstream tests pass under sabotage (hazard confirmed): {_fmt(stale['hazard_confirmed'])}")
    add("")
    add("## Independent reproduction of the published protocol")
    add("")
    for label, key in (
        ("against published evidence", "agreement_vs_published"),
        ("against fresh re-run evidence", "agreement_vs_fresh_rerun"),
    ):
        block = repro[key]
        add(f"### Agreement {label}")
        add("")
        add("| metric | reproduced | reference | delta | kind | float32-limited | pass |")
        add("| --- | --- | --- | --- | --- | --- | --- |")
        for row in block["checks"]:
            add(
                f"| {row['metric']} | {_fmt(row['mine'])} | {_fmt(row['published'])} "
                f"| {_fmt(row['delta'])} | {row['kind']} | {_fmt(row['float32_limited'])} "
                f"| {_fmt(row['pass'])} |"
            )
        add("")
        add(f"- all checks pass: {_fmt(block['all_pass'])}")
        add(
            f"- violations of the predeclared tolerance: {len(block['violations'])} "
            f"(all on float32-limited metrics: {_fmt(block['violations_all_float32_limited'])})"
        )
        add(f"- max absolute delta: {_fmt(block['max_abs_delta'])}")
        add(f"- max relative delta: {_fmt(block['max_rel_delta'])}")
        add("")
    for label, key in (
        ("against published evidence", "agreement_like_for_like"),
        ("against fresh re-run evidence", "agreement_like_for_like_vs_fresh"),
    ):
        block = repro[key]
        add(f"### Like-for-like reproduction {label}")
        add("")
        add("| metric | reproduced with the published construction | reference | pass |")
        add("| --- | --- | --- | --- |")
        for row in block["rows"]:
            add(
                f"| {row['metric']} | {_fmt(row['mine_same_construction'])} "
                f"| {_fmt(row['published'])} | {_fmt(row['pass'])} |"
            )
        add("")
        add(f"- all checks pass: {_fmt(block['all_pass'])}")
        add("")
    mine = repro["mine"]
    add("### Reproduced headline numbers")
    add("")
    add(f"- single-step max relative difference: {_fmt(mine['single_step']['max_rel_diff'])}")
    add(f"- periodic-flow max relative difference: {_fmt(mine['periodic_flow']['max_rel_diff'])}")
    add(f"- cylinder C_D absolute difference: {_fmt(mine['cylinder']['cd_abs_diff'])}")
    add(f"- cylinder C_D (eager arm): {_fmt(mine['cylinder']['cd_eager'])}")
    add(f"- cylinder C_D (GEMM arm): {_fmt(mine['cylinder']['cd_gemm'])}")
    add("")
    add("## Extension regimes")
    add("")
    add("| regime | max relative difference | tolerance | pass |")
    add("| --- | --- | --- | --- |")
    for name, block in regimes.items():
        value = block.get("max_rel_diff", block.get("forward_max_rel_diff"))
        add(f"| {name} | {_fmt(value)} | {_fmt(block['tolerance'])} | {_fmt(block['pass'])} |")
    add("")
    d3 = regimes["d3q19_fp64"]
    add(f"- D3Q19 grid {d3['grid']}, {d3['steps']} periodic steps; single-step rows:")
    for row in d3["single_step"]:
        add(f"  - tau={row['tau']}: {_fmt(row['max_rel_diff'])}")
    add("- D3Q19 periodic conserved-quantity relative differences:")
    for key, value in d3["periodic_metrics_rel_diff"].items():
        add(f"  - {key}: {_fmt(value)}")
    add("- fp32 rows:")
    for row in regimes["fp32"]["rows"]:
        add(f"  - {row['lattice']} tau={row['tau']}: {_fmt(row['max_rel_diff'])}")
    add("- non-contiguous rows:")
    for row in regimes["noncontiguous"]["rows"]:
        add(
            f"  - {row['variant']} (contiguous={_fmt(row['is_contiguous'])}): "
            f"{_fmt(row['max_rel_diff'])}; vs contiguous GEMM "
            f"{_fmt(row['max_rel_diff_vs_contiguous_gemm'])}"
        )
    grad = regimes["grad_enabled"]
    add(
        f"- grad-enabled: forward {_fmt(grad['forward_max_rel_diff'])}, "
        f"output requires grad {_fmt(grad['gemm_output_requires_grad'])}, "
        f"gradients finite {_fmt(grad['grad_finite'])}, "
        f"gradient difference (informational, not gated) "
        f"{_fmt(grad['grad_max_rel_diff_informational'])}"
    )
    tau = regimes["spatial_tau"]
    add(
        f"- spatial tau field in [{_fmt(tau['tau_field_range'][0])}, "
        f"{_fmt(tau['tau_field_range'][1])}]: {_fmt(tau['max_rel_diff'])}"
    )
    add("")
    add("## Metric resolution of the published scalar metrics")
    add("")
    res = ev["published_metric_resolution"]
    add("| metric | published value | float64 recomputation |")
    add("| --- | --- | --- |")
    for row in res["rows"]:
        add(
            f"| {row['metric']} | {_fmt(row['published_reported'])} "
            f"| {_fmt(row['float64_recomputed'])} |"
        )
    add("")
    probe = res["sensitivity_probe"]
    add(
        f"- injected relative perturbation {_fmt(probe['injected_relative_perturbation'])}: "
        f"float32-tensor metric {_fmt(probe['float32_tensor_metric'])}, "
        f"float64 metric {_fmt(probe['float64_tensor_metric'])}"
    )
    add(f"- dtype of `torch.tensor(python_float)`: {probe['default_dtype_for_python_float']}")
    add(f"- float32 spacing: {_fmt(probe['float32_tensor_eps'])}")
    add(f"- all published scalar metrics report exactly zero: {_fmt(res['all_published_reports_are_zero'])}")
    add("")
    add("## Arm-separation probe")
    add("")
    add(f"- outputs bitwise identical: {_fmt(arms['bitwise_identical_outputs'])}")
    add(f"- max relative difference: {_fmt(arms['max_rel_diff'])}")
    add(f"- GEMM arm depends on the matmul helper: {_fmt(arms['gemm_arm_uses_matmul_helper'])}")
    add(f"- eager arm depends on the matmul helper: {_fmt(arms['eager_arm_uses_matmul_helper'])}")
    add(f"- probe pass: {_fmt(arms['pass'])}")
    add("")
    add("## Findings")
    add("")
    add(
        "1. *Field construction of the published protocol.* Its helper is documented "
        "as the standard D2Q9 equilibrium but omits the density factor on the "
        "velocity terms. Both arms start from the same field, so the published "
        "comparison is unaffected; the construction was reproduced verbatim only to "
        "keep the numbers comparable."
    )
    add(
        "2. *Evidence freshness.* The published module's two downstream tests assert "
        "on an evidence file that only its first test regenerates, so a partially "
        "selected run cannot detect a broken collision operator. The probe result "
        "above is the measured consequence."
    )
    worst = max(res["rows"], key=lambda row: row["float64_recomputed"])
    add(
        "3. *Metric resolution.* The published module compares its scalar "
        "conserved quantities and the cylinder force through "
        "`torch.tensor(python_float)`, which yields float32 tensors. Those metrics "
        "therefore cannot resolve relative differences below the float32 spacing, "
        "so their reported zeros are rounding artifacts and the declared "
        f"{_fmt(tol['rel_tol_fp64'])} tolerance is not enforced for the periodic-flow "
        "gate or for the cylinder force metric. The float64 recomputation above "
        f"gives at most {_fmt(worst['float64_recomputed'])} ({worst['metric']}), which "
        f"is still inside {_fmt(tol['rel_tol_fp64'])}: the published conclusion holds, "
        "but the gate as written could not have detected a regression between that "
        "level and the float32 spacing. The single-step and cylinder C_D gates are "
        "evaluated in float64 and are unaffected. Because the published values of "
        "those metrics are float32 artifacts, the predeclared absolute-agreement "
        "tolerance of this reproduction is violated on exactly those metrics; the "
        "like-for-like comparison above shows the same construction reproduces the "
        "published values exactly."
    )
    add(
        "4. *Regime coverage.* The published claim covers D2Q9 fp64 contiguous "
        "grad-free inputs only. The extension regimes above bound D3Q19, fp32, "
        "non-contiguous views, grad-enabled inputs and spatially varying relaxation "
        "times against the same reference path."
    )
    add("")
    add("## Status")
    add("")
    add(f"- all predeclared gates pass: {_fmt(ev['all_pass'])}")
    add(
        "- this report is a development-side verification; engineering acceptance "
        "requires an independent verification task."
    )
    add("")
    return "\n".join(lines)


def main() -> None:
    ev = json.loads(EVIDENCE.read_text(encoding="utf-8"))
    REPORT.write_text(render(ev), encoding="utf-8")
    print(f"wrote {REPORT.name} ({REPORT.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
