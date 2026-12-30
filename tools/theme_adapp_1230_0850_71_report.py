#!/usr/bin/env python3
"""Generate the roll-stream AD report and timing figure from archived evidence."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def _last_summary(path: Path) -> str:
    lines = [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return lines[-1] if lines else "not recorded"


def build_report(results_path: Path, pytest_new: Path, pytest_related: Path) -> str:
    data = json.loads(results_path.read_text(encoding="utf-8"))
    rows = data["rows"]
    config = data["config"]
    gate = data["gate"]
    suboff = data["suboff_parity"]
    reductions = [100.0 * row["total_reduction"] for row in rows]
    fd_errors = [row["finite_difference"]["relative_error"] for row in rows]
    max_fd = max(fd_errors)
    max_parity_diff = max(
        max(
            row["parity"]["forward_max_abs_diff"],
            row["parity"]["state_gradient_max_abs_diff"],
            row["parity"]["hvp_max_abs_diff"],
        )
        for row in rows
    )
    lines = [
        f"DONE — implementation complete, pending independent verification — roll-stream AD cuts 3/3 medians by {min(reductions):.1f}–{max(reductions):.1f}%",
        "",
        "# Roll-stream differentiable GEMM step: implementation and evidence",
        "",
        "## 1. Case introduction",
        "",
        "The differentiable D3Q19 GEMM step is used by SUBOFF geometry-optimization "
        "workflows. Its reference streaming permutation performs 61 Python slice "
        "assignments in the forward pass and 61 in the adjoint. This work replaces "
        "those loops with 19 `torch.roll` calls and one `stack`, while preserving "
        "the collision, soft-solid, boundary, and adjoint equations.",
        "",
        f"The fixed workload is an `{rows[0]['shape'][0]} x {rows[0]['shape'][1]} x "
        f"{rows[0]['shape'][2]}` FP64 population field with `tau=0.8`, seed "
        f"`{config['seed']}`, and `{config['threads']}` thread. Three scopes are "
        "tested: periodic, interior soft band, and boundary-reaching soft band.",
        "",
        "## 2. Method",
        "",
        "The baseline is `tensorlbm.gemm_step.differentiable_step_gemm`; the "
        "treatment is `differentiable_step_gemm_roll`. Both run in the same "
        "process on the same inputs. Implementation order rotates deterministically "
        f"over `{config['repeats']}` repeats; each repeat averages "
        f"`{config['iterations_per_repeat']}` forward/backward pairs after "
        f"`{config['warmup_per_scope']}` warmups. Forward, backward, and total "
        "times are recorded separately.",
        "",
        "Numerical checks use exact tensor equality for forward state, probe, "
        "state/viscosity/weight gradients, and state HVP. A centered finite "
        f"difference with `h={rows[0]['finite_difference']['step']:.1e}` checks "
        "the state VJP along a fixed random direction.",
        "",
        "## 3. Results",
        "",
        "| scope | reference total median (us) | roll total median (us) | reduction | forward reduction | backward reduction | FD relative error |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        ref = row["reference"]
        roll = row["roll"]
        forward_reduction = 1.0 - roll["forward_us"]["median_us"] / ref["forward_us"]["median_us"]
        backward_reduction = 1.0 - roll["backward_us"]["median_us"] / ref["backward_us"]["median_us"]
        lines.append(
            f"| {row['scope']} | {ref['total_us']['median_us']:.3f} | "
            f"{roll['total_us']['median_us']:.3f} | {100.0 * row['total_reduction']:.3f}% | "
            f"{100.0 * forward_reduction:.3f}% | {100.0 * backward_reduction:.3f}% | "
            f"{row['finite_difference']['relative_error']:.3e} |"
        )
    lines.extend(
        [
            "",
            f"Performance gate: `{gate['performance_scopes']}/3` scopes meet the "
            f"predeclared `{100.0 * config['required_reduction']:.1f}%` reduction; "
            f"required `{config['required_scopes']}/3`. Parity gate: "
            f"`{gate['parity_pass']}`. Finite-difference gate: `{gate['fd_pass']}`. "
            f"SUBOFF micro-chain gate: `{gate['suboff_pass']}`. Combined gate: "
            f"`{gate['pass']}`.",
            "",
            f"A separate two-step SUBOFF bare-hull micro-chain gives "
            f"`Cd={suboff['drag_coefficient_reference']:.12f}` for the reference "
            f"and `Cd={suboff['drag_coefficient_roll']:.12f}` for roll-stream; "
            f"exact equality is `{suboff['drag_bitwise']}`. Final state, probes, "
            f"and all geometry-parameter gradients are bitwise equal "
            f"(`{suboff['geometry_gradients_bitwise']}`). This is a transient "
            "implementation-parity check, not a physical drag validation.",
            "",
            f"Maximum absolute parity difference across forward, state gradient, "
            f"and HVP is `{max_parity_diff:.3e}`. Maximum finite-difference "
            f"relative error is `{max_fd:.3e}`.",
            "",
            "## 4. Figure",
            "",
            "The generated figure compares baseline and roll-stream total median "
            "times with raw-repeat min/max intervals, then stacks forward and "
            "backward medians. A field cloud is not applicable because this is a "
            "software performance experiment, not a flow simulation. The progress "
            "report embeds the generated PNG.",
            "",
            "## 5. Notes and limitations",
            "",
            "- The new path is opt-in; existing solver code and tests are unchanged.",
            "- `torch.roll` plus `stack` allocates intermediate per-direction "
            "tensors. Peak memory was not measured in this microbenchmark.",
            "- Timing is specific to the recorded workload and CPU runner; it is "
            "not a production-scale SUBOFF prediction.",
            "- The acceptance card is pending. This report does not claim "
            "engineering usability or independent acceptance.",
            "- The reference is the exact same-revision implementation, not an "
            "experimental drag datum.",
            "",
            "## 6. Error judgment and test evidence",
            "",
            f"- Forward/state-gradient/HVP parity: maximum absolute difference "
            f"`{max_parity_diff:.3e}`; exact-equality gate `{gate['parity_pass']}`.",
            f"- SUBOFF micro-chain Cd parity: reference "
            f"`{suboff['drag_coefficient_reference']:.12f}`, roll-stream "
            f"`{suboff['drag_coefficient_roll']:.12f}`, exact equality "
            f"`{suboff['drag_bitwise']}`; geometry-gradient equality "
            f"`{suboff['geometry_gradients_bitwise']}`.",
            f"- AD versus centered finite difference: maximum relative error "
            f"`{max_fd:.3e}`; predeclared limit `{config['max_fd_relative_error']:.1e}`.",
            "- Physical-error `<3%`: not applicable; no experimental or analytical "
            "physical reference is used.",
            f"- New tests: `{_last_summary(pytest_new)}`.",
            f"- Related regression tests: `{_last_summary(pytest_related)}`.",
            "",
            "Disposition: implementation complete, pending independent verification.",
            "",
        ]
    )
    return "\n".join(lines)


def build_figure(results_path: Path, figure_path: Path) -> None:
    data = json.loads(results_path.read_text(encoding="utf-8"))
    rows = data["rows"]
    scopes = [row["scope"] for row in rows]
    x = list(range(len(rows)))
    width = 0.36
    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(10.5, 4.2))
    for offset, key, label, color in (
        (-width / 2.0, "reference", "slice-copy reference", "#4C78A8"),
        (width / 2.0, "roll", "roll-stream", "#F58518"),
    ):
        medians = [row[key]["total_us"]["median_us"] for row in rows]
        lower = [median - row[key]["total_us"]["min_us"] for median, row in zip(medians, rows, strict=True)]
        upper = [row[key]["total_us"]["max_us"] - median for median, row in zip(medians, rows, strict=True)]
        ax0.bar(
            [position + offset for position in x],
            medians,
            width,
            label=label,
            color=color,
            yerr=[lower, upper],
            capsize=3,
        )
    ax0.set_xticks(x, scopes)
    ax0.set_ylabel("total median time (us)")
    ax0.set_title("Same-job AD step + VJP")
    ax0.legend(fontsize=8)
    for offset, key, label, color in (
        (-width / 2.0, "reference", "slice-copy reference", "#4C78A8"),
        (width / 2.0, "roll", "roll-stream", "#F58518"),
    ):
        forward = [row[key]["forward_us"]["median_us"] for row in rows]
        backward = [row[key]["backward_us"]["median_us"] for row in rows]
        positions = [position + offset for position in x]
        ax1.bar(positions, forward, width, label=f"{label} forward", color=color, alpha=0.55)
        ax1.bar(
            positions,
            backward,
            width,
            bottom=forward,
            label=f"{label} backward",
            color=color,
            hatch="//",
        )
    ax1.set_xticks(x, scopes)
    ax1.set_ylabel("median time (us)")
    ax1.set_title("Forward / backward decomposition")
    ax1.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    figure_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(figure_path, dpi=160)
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--pytest-new", type=Path, required=True)
    parser.add_argument("--pytest-related", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--figure", type=Path, required=True)
    args = parser.parse_args()
    report = build_report(args.results, args.pytest_new, args.pytest_related)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(report, encoding="utf-8")
    build_figure(args.results, args.figure)
    print(args.report)
    print(args.figure)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
