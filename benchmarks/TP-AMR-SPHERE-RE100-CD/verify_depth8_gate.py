"""Fail-closed comparison of actual eight-interface, 64-root-step CPU runs."""
import argparse
import json
import math
from pathlib import Path

STEPS = 64
DEPTH = 8
PREFIXES = (8, 16, 32, 64)
CASES = {
    "fp64-native": ("torch.float64", "native", "nearest", 1e-10),
    "fp32-native": ("torch.float32", "native", "joint", 1e-6),
    "fp32-nearest": ("torch.float32", "fp64_nearest", "joint", 1e-6),
    "fp32-four-moment": ("torch.float32", "four_moment", "joint", 1e-6),
    "fp32-consensus": ("torch.float32", "four_moment_consensus", "joint", 1e-6),
}


def evaluate(directory):
    report = {"scope": "periodic enclosed fluid; 8 interfaces; 64 root steps",
              "cases": {}, "checks": {}, "errors": {}}
    commits = {}
    fp32_initial = {}
    for case, (dtype, policy, rounding, budget) in CASES.items():
        try:
            paths = list(directory.rglob(case + ".json"))
            traces = list(directory.rglob(case + ".jsonl"))
            if len(paths) != 1 or len(traces) != 1:
                raise ValueError("requires exactly one final report and progress trace")
            commit = (paths[0].parent / "commit.txt").read_text().strip()
            if len(commit) != 40 or any(ch not in "0123456789abcdef" for ch in commit):
                raise ValueError("missing or invalid execution commit")
            commits[case] = commit
            result = json.loads(paths[0].read_text())
            history = result["history"]
            trace = [json.loads(line) for line in traces[0].read_text().splitlines()]
            initial = result["initial"]
            if dtype == "torch.float32":
                fp32_initial[case] = initial
            mass_scale = initial["mass"]
            expected_counts = [STEPS * 2**i for i in range(DEPTH)]
            if not math.isfinite(mass_scale) or mass_scale <= 0:
                raise ValueError("invalid initial mass")
            if not (result["depth"] == DEPTH and result["steps"] == STEPS
                    and result["dtype"] == dtype and result["collision_policy"] == policy
                    and result["rounding"] == rounding and result["correction_cap"] == 0.2):
                raise ValueError("run configuration mismatch")
            if not (len(history) == STEPS and trace == history
                    and [row["step"] for row in history] == list(range(1, STEPS + 1))):
                raise ValueError("incomplete or inconsistent trajectory")
            counts = [0] * DEPTH
            candidate_counts = [0] * DEPTH
            limited = [0] * DEPTH
            legacy = True
            stable = bool(initial["finite"]) and initial["minimum_population"] >= 0
            for row in history:
                stable &= (
                    row["finite"] is True and row["minimum_population"] >= 0
                    and row["volume"] == initial["volume"] == 1000
                    and row["owned_cells"] == initial["owned_cells"]
                    and math.isfinite(row["mass"])
                    and all(math.isfinite(v) for v in row["momentum"])
                )
                entries = row["interface_checks"]
                if len(entries) != DEPTH:
                    raise ValueError("missing interface check")
                for i, entry in enumerate(entries):
                    if (entry["interface"] != i or entry["step"] != row["step"]
                            or entry["sample_count"] != 2**i
                            or not 0 <= entry["candidate_passed_count"] <= 2**i
                            or not 0 <= entry["limited_sample_count"] <= 2**i):
                        raise ValueError("missing or invalid subcycle evidence")
                    counts[i] += entry["sample_count"]
                    candidate_counts[i] += entry["candidate_passed_count"]
                    limited[i] += entry["limited_sample_count"]
                    legacy &= (
                        entry["passed"] is True
                        and 0 <= entry["relative_mass_error"] <= 1e-6
                        and 0 <= entry["relative_momentum_error"] <= 1e-6
                    )
            diag = result["diagnostic"]["interfaces"]
            if not (counts == expected_counts
                    and result["interface_checks_per_level"] == [STEPS] * DEPTH
                    and len(diag) == DEPTH
                    and all(d["interface"] == i and d["sample_count"] == counts[i]
                            and d["candidate_passed_count"] == candidate_counts[i]
                            and d["limited_sample_count"] == limited[i]
                            and d["missing_root_steps"] == 0
                            for i, d in enumerate(diag))):
                raise ValueError("incomplete or inconsistent aggregate evidence")
            # Recompute global trajectory drift directly from measured snapshots,
            # normalizing momentum by initial mass in lattice units, not a
            # potentially vanishing component of the initial momentum.
            prefixes = {}
            per_axis = {}
            for n in PREFIXES:
                prefixes[str(n)] = {
                    "relative_mass": max(abs(r["mass"] - mass_scale) for r in history[:n]) / mass_scale,
                    "momentum_over_initial_mass": max(
                        abs(v - u) for r in history[:n]
                        for v, u in zip(r["momentum"], initial["momentum"], strict=True)
                    ) / mass_scale,
                }
                per_axis[str(n)] = [
                    max(abs(row["momentum"][i] - initial["momentum"][i]) for row in history[:n]) / mass_scale
                    for i in range(3)
                ]
            metrics = prefixes[str(STEPS)]
            if not all(math.isfinite(v) for v in metrics.values()):
                raise ValueError("nonfinite trajectory drift")
            report["cases"][case] = {
                "prefixes": prefixes, "momentum_by_axis": per_axis, "budget": budget, "commit": commit,
                "substep_counts": counts, "candidate_passed_counts": candidate_counts,
                "limited_counts": limited, "legacy_checks_pass": bool(legacy),
                "candidate_checks_pass": candidate_counts == counts and all(d["valid"] for d in diag),
                "minimum_population": min(r["minimum_population"] for r in history),
                "seconds": result["seconds"],
            }
            report["checks"][case + "_complete_finite_positive"] = bool(stable)
            # Native FP32 and FP64-nearest are controls, not promotion candidates.
            if case in ("fp64-native", "fp32-four-moment", "fp32-consensus"):
                report["checks"][case + "_drift_budget"] = all(v <= budget for v in metrics.values())
                report["checks"][case + "_legacy_gate"] = bool(legacy) and result["legacy_gate"] is True
                report["checks"][case + "_substep_gate"] = (
                    candidate_counts == counts and not any(limited)
                    and result["diagnostic"]["candidate_all_passed"] is True
                )
        except (OSError, ValueError, KeyError, TypeError, IndexError) as exc:
            report["errors"][case] = str(exc)
            report["checks"][case + "_complete"] = False
    if len(report["cases"]) == len(CASES):
        for candidate_name in ("fp32-four-moment", "fp32-consensus"):
            candidate = report["cases"][candidate_name]["prefixes"][str(STEPS)]
            for control in ("fp32-native", "fp32-nearest"):
                baseline = report["cases"][control]["prefixes"][str(STEPS)]
                for metric in candidate:
                    report["checks"][candidate_name + "_vs_" + control + "_no_regression_" + metric] = candidate[metric] <= baseline[metric]
        # Unlike the periodic root symmetry test, fixed nested boxes can have
        # nonzero transverse drift. Still require the consensus candidate not
        # to worsen either transverse component relative to the nearest control.
        candidate_axes = report["cases"]["fp32-consensus"]["momentum_by_axis"][str(STEPS)]
        baseline_axes = report["cases"]["fp32-nearest"]["momentum_by_axis"][str(STEPS)]
        report["checks"]["consensus_no_transverse_regression"] = all(
            candidate_axes[i] <= baseline_axes[i] for i in (1, 2)
        )
    report["checks"]["all_cases_same_execution_commit"] = (
        len(commits) == len(CASES) and len(set(commits.values())) == 1
    )
    report["checks"]["identical_fp32_initial_inventory"] = (
        len(fp32_initial) == 4 and all(v == fp32_initial["fp32-native"] for v in fp32_initial.values())
    )
    report["passed"] = not report["errors"] and bool(report["checks"]) and all(report["checks"].values())
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = evaluate(args.input)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(report, indent=2, allow_nan=False))
    if not report["passed"]:
        raise SystemExit("Eight-interface experimental gate withheld")


if __name__ == "__main__":
    main()
