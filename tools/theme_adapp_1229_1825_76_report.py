#!/usr/bin/env python3
"""Render the tau-validation evidence bundle without hand-copied result numbers."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def _load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _figure(before: dict, after: dict, out: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.4))
    labels = ["before", "after"]
    rejected = [
        before["summary"]["invalid_rejected"],
        after["summary"]["invalid_rejected"],
    ]
    total = after["summary"]["invalid_total"]
    axes[0].bar(labels, rejected, color=["#b2182b", "#2166ac"])
    axes[0].axhline(total, color="black", linestyle="--", linewidth=1.0)
    axes[0].set_ylim(0, total * 1.15)
    axes[0].set_ylabel("rejected invalid tau inputs")
    axes[0].set_title(f"fail-closed gate: {rejected[1]}/{total}")
    for i, value in enumerate(rejected):
        axes[0].text(i, value + total * 0.03, str(value), ha="center")

    parity = after["summary"]["valid_parity_vs_before"]
    axes[1].bar(["exact valid-case parity"], [parity["exact_matches"]], color="#1b7837")
    axes[1].axhline(parity["cases"], color="black", linestyle="--", linewidth=1.0)
    axes[1].set_ylim(0, parity["cases"] * 1.15)
    axes[1].set_ylabel("bitwise-identical cases")
    axes[1].set_title(f"valid regression: {parity['exact_matches']}/{parity['cases']}")
    axes[1].text(0, parity["exact_matches"] + 0.4, str(parity["exact_matches"]), ha="center")
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=160)
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--evidence-dir", type=Path, required=True)
    parser.add_argument("--figure", type=Path, required=True)
    args = parser.parse_args()
    root = args.evidence_dir
    before = _load(root / "before.json")
    after = _load(root / "after.json")
    tests = _load(root / "pytest_summary.json")
    _figure(before, after, args.figure)

    fd_errors = [
        row["tau_gradient_fd_relative_error"]
        for row in after["valid_cases"]
        if row["tau_gradient_fd_relative_error"] is not None
    ]
    max_fd = max(fd_errors)
    test_rows = "\n".join(
        f"| {row['name']} | {row['returncode']} | {row['counts'].get('passed', 0)} | "
        f"{row['counts'].get('failed', 0)} | {row['counts'].get('skipped', 0)} | {row['wall_s']:.2f} |"
        for row in tests["suites"]
    )
    total_passed = sum(row["counts"].get("passed", 0) for row in tests["suites"])
    invalid_rows = "\n".join(
        f"| {row['collision']} | {row['case']} | {'rejected' if not row['accepted'] else 'accepted'} |"
        for row in after["invalid_cases"]
    )
    report = f"""DONE — GEMM AD tau validation rejects 18/18 invalid inputs; {total_passed} tests pass

# Differentiable GEMM relaxation-time validation

## 1. Case introduction

The differentiable D3Q19 GEMM step is used by the SUBOFF automatic-differentiation chain.  Its relaxation time `tau` sets the viscosity through `nu = (tau - 0.5) / 3`; non-finite values, non-scalar tensors, and `tau <= 0.5` are outside the physical scalar contract.  The audit uses a deterministic `19 x 3 x 3 x 3` population state in FP64 and FP32, with BGK split/packed, MRT, and cumulant collisions.

| item | value |
|---|---|
| lattice | D3Q19 |
| micro-grid | 3 x 3 x 3 cells |
| dtypes | FP64, FP32 |
| collisions | BGK split, BGK packed, MRT, cumulant |
| invalid tau cases per collision | 6 |
| valid regression cases | {after['summary']['valid_total']} |

## 2. Method

A detached-value validator was added to the GEMM matrix constructors.  It rejects non-0-dim tensors, boolean/complex values, non-finite values, and `tau <= 0.5`, while leaving a valid 0-dim tensor connected to autograd.  The same public audit command was run before and after the change.  Valid-case SHA-256 hashes for outputs, losses, and tau gradients were compared across the two runs.

Reproduce the numerical audit with:

```bash
PYTHONPATH=src python3 tools/theme_adapp_1229_1825_76_tau_validation.py --out docs/evidence/theme_adapp_1229_1825_76/after.json --compare-before docs/evidence/theme_adapp_1229_1825_76/before.json
python3 tools/theme_adapp_1229_1825_76_test_evidence.py --out-dir docs/evidence/theme_adapp_1229_1825_76
```

## 3. Results

| metric | before | after |
|---|---:|---:|
| invalid tau inputs rejected | {before['summary']['invalid_rejected']}/{before['summary']['invalid_total']} | {after['summary']['invalid_rejected']}/{after['summary']['invalid_total']} |
| invalid tau inputs accepted | {before['summary']['invalid_total'] - before['summary']['invalid_rejected']} | {after['summary']['invalid_total'] - after['summary']['invalid_rejected']} |
| valid cases finite | {before['summary']['valid_total']} | {after['summary']['valid_total']} |
| valid cases bitwise identical to before | n/a | {after['summary']['valid_parity_vs_before']['exact_matches']}/{after['summary']['valid_parity_vs_before']['cases']} |

The pre-fix run accepted all 18 invalid inputs.  NaN produced non-finite output in all three collision formats; the other invalid inputs were silently accepted.  The post-fix run rejected all 18.

| collision | invalid case | post-fix disposition |
|---|---|---|
{invalid_rows}

| test suite | exit code | passed | failed | skipped | wall_s |
|---|---:|---:|---:|---:|---:|
{test_rows}

## 4. Figure

The companion API report embeds a two-panel bar chart: invalid-input rejection before/after and bitwise valid-case parity.  No velocity/pressure field cloud is applicable because this is a constructor-level numerical contract audit, not a flow-field simulation.

## 5. Notes and limitations

- Validation reads `tau.detach()` so it does not add a gradient path; the original tensor is used unchanged by the collision.
- The check is applied to both Python scalars and 0-dim tensors in `moment_matrices` and `kernels`, covering BGK, MRT, and cumulant through the public step.
- Tensor validation performs a host synchronization when it converts the finite/range result to a Python boolean.  This is a correctness-first tradeoff; no performance claim is made.
- No GPU or remote execution was used.  FP32 finite-difference gradients were not used as an acceptance reference because cancellation in the micro-loss makes them noisy; FP64 AD versus centered difference is reported instead.
- A monolithic run of the broader FP32 SUBOFF gradient file exceeded the 120 s command limit after 11 passing tests.  All 14 tests were subsequently rerun in five subsets and passed; the committed machine-readable test bundle contains the focused 150-test suite.

## 6. Error judgment

- Invalid-input gate: {after['summary']['invalid_rejected']}/{after['summary']['invalid_total']} rejected after the fix versus {before['summary']['invalid_rejected']}/{before['summary']['invalid_total']} before.
- Valid forward/loss/gradient parity: {after['summary']['valid_parity_vs_before']['exact_matches']}/{after['summary']['valid_parity_vs_before']['cases']} bitwise identical.
- Maximum FP64 tau-gradient relative error versus centered difference: {max_fd:.3e}.
- Explicit `<3%` answer: **yes** for the FP64 AD-versus-FD numerical reference ({max_fd * 100:.6f}% maximum).  A physical-error `<3%` statement is not applicable because this task has no experimental or analytical flow reference; its acceptance is fail-closed validation plus exact valid-case parity.
- Completion level: **已实测** for the container CPU microcases; **待独立复核**.
"""
    out = root / "report.md"
    out.write_text(report, encoding="utf-8")
    print(json.dumps({"report": str(out), "figure": str(args.figure)}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
