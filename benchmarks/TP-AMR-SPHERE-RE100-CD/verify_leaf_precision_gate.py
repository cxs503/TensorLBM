"""Fixed, fail-closed FP64-budget gate for an FP32 leaf, not a resistance gate."""
import argparse
import json
import math
from pathlib import Path

CASES = {"fp64": ("uniform", "native"),
         "leaf-native": ("fp64_parents_fp32_leaf", "native"),
         "leaf-nearest": ("fp64_parents_fp32_leaf", "fp64_nearest"),
         "leaf-cost": ("fp64_parents_fp32_leaf", "four_moment_consensus_cost")}
DEPTH, STEPS = 8, 64
BUDGET = 1e-10
EXPECTED = [STEPS * 2**i for i in range(DEPTH)]


def evaluate(directory):
    result = {"scope": "fixed periodic BGK D3Q19 depth8/64; no drag certification",
              "budget": BUDGET, "cases": {}, "checks": {}, "errors": {}}
    initials, identities = {}, {}
    for case, (precision, collision) in CASES.items():
        try:
            d = directory / case
            source = json.loads((d / "source.json").read_text())
            if not isinstance(source.get("base_commit"), str) or len(source["base_commit"]) != 40:
                raise ValueError("missing source identity")
            if not source.get("runtime_blob") or not source.get("driver_blob"):
                raise ValueError("missing runtime/driver blobs")
            identities[case] = source
            r = json.loads((d / "report.json").read_text())
            h = r["history"]
            trace = [json.loads(line) for line in (d / "history.jsonl").read_text().splitlines()]
            if not (int((d / "exit_code.txt").read_text()) == 0 and
                    r["depth"] == DEPTH and r["steps"] == STEPS and
                    r["dtype"] == "torch.float64" and r["rounding"] == "nearest" and
                    r["correction_cap"] == .2 and r["collision_policy"] == collision and
                    r.get("precision_policy", "uniform") == precision and
                    len(h) == STEPS and h == trace and
                    [x["step"] for x in h] == list(range(1, STEPS+1))):
                raise ValueError("invalid configuration, exit, or trajectory")
            initial = r["initial"]
            mass = initial["mass"]
            if not (initial["finite"] is True and initial["minimum_population"] >= 0
                    and math.isfinite(mass) and mass > 0
                    and len(initial["momentum"]) == 3 and
                    all(math.isfinite(v) for v in initial["momentum"])):
                raise ValueError("invalid initial inventory")
            initials[case] = initial
            counts, passed, limited = [0]*DEPTH, [0]*DEPTH, [0]*DEPTH
            finite, legacy = True, True
            max_local_mass, max_local_momentum = 0., 0.
            for row in h:
                finite &= (row["finite"] is True and row["minimum_population"] >= 0
                           and row["volume"] == initial["volume"] == 1000
                           and row["owned_cells"] == initial["owned_cells"]
                           and math.isfinite(row["mass"]) and len(row["momentum"]) == 3
                           and all(math.isfinite(v) for v in row["momentum"]))
                if len(row["interface_checks"]) != DEPTH:
                    raise ValueError("missing interface")
                for i,e in enumerate(row["interface_checks"]):
                    if not (e["interface"] == i and e["step"] == row["step"]
                            and e["sample_count"] == 2**i
                            and 0 <= e["candidate_passed_count"] <= 2**i
                            and 0 <= e["limited_sample_count"] <= 2**i):
                        raise ValueError("invalid substep accounting")
                    counts[i] += e["sample_count"]
                    passed[i] += e["candidate_passed_count"]
                    limited[i] += e["limited_sample_count"]
                    legacy &= (e["passed"] is True and
                               0 <= e["relative_mass_error"] <= 1e-6 and
                               0 <= e["relative_momentum_error"] <= 1e-6)
                    max_local_mass = max(max_local_mass, e["relative_mass_error"])
                    max_local_momentum = max(max_local_momentum, e["relative_momentum_error"])
            diag = r["diagnostic"]["interfaces"]
            if not (counts == EXPECTED and r["interface_checks_per_level"] == [STEPS]*DEPTH
                    and len(diag) == DEPTH and all(
                        a["interface"] == i and a["sample_count"] == counts[i]
                        and a["candidate_passed_count"] == passed[i]
                        and a["limited_sample_count"] == limited[i]
                        and a["missing_root_steps"] == 0 for i,a in enumerate(diag))):
                raise ValueError("inconsistent aggregate evidence")
            mass_drift = max(abs(row["mass"]-mass) for row in h)
            axes = [max(abs(row["momentum"][i]-initial["momentum"][i]) for row in h)
                    for i in range(3)]
            fp64_bytes = r["allocated_cells"]*19*8
            storage = fp64_bytes
            if precision != "uniform":
                storage = r["population_storage_bytes"]
                if not (r["level_dtypes"] == ["torch.float64"]*DEPTH+["torch.float32"]
                        and r["fp64_population_storage_bytes"] == fp64_bytes
                        and r["allocated_cells"] == 9000 and storage == 19*(8000*8+1000*4)):
                    raise ValueError("incorrect storage accounting")
            result["cases"][case] = {
                "max_abs_mass_drift": mass_drift, "max_abs_momentum_drift": max(axes),
                "normalized_mass_drift": mass_drift/mass,
                "normalized_momentum_drift": max(axes)/mass,
                "momentum_axes": axes, "substeps": sum(counts), "passed_substeps": sum(passed),
                "limited": sum(limited), "max_legacy_relative_mass": max_local_mass,
                "max_legacy_relative_momentum": max_local_momentum,
                "population_storage_bytes": storage, "fp64_population_storage_bytes": fp64_bytes,
                "seconds": r["seconds"]}
            result["checks"].update({
                case+"_finite_positive": bool(finite),
                case+"_strict_fp64_budget": mass_drift/mass <= BUDGET and max(axes)/mass <= BUDGET,
                case+"_legacy": bool(legacy) and r["legacy_gate"] is True,
                case+"_substeps": passed == counts and not any(limited)
                    and r["diagnostic"]["candidate_all_passed"] is True
                    and all(a["valid"] for a in diag),
            })
        except (OSError, ValueError, KeyError, TypeError, IndexError) as exc:
            result["errors"][case] = str(exc)
            result["checks"][case+"_complete"] = False
    result["checks"]["same_source"] = len(identities) == len(CASES) and all(
        v == identities["fp64"] for v in identities.values())
    result["checks"]["identical_leaf_initials"] = len(initials) == len(CASES) and all(
        initials[c] == initials["leaf-native"] for c in ("leaf-nearest","leaf-cost"))
    if len(initials) == len(CASES):
        a,b = initials["fp64"],initials["leaf-native"]
        result["checks"]["initial_cast_within_fp64_budget"] = (
            abs(a["mass"]-b["mass"])/a["mass"] <= BUDGET and
            max(abs(x-y) for x,y in zip(a["momentum"],b["momentum"]))/a["mass"] <= BUDGET)
    else:
        result["checks"]["initial_cast_within_fp64_budget"] = False
    # Separate cost-policy promotion check: do not silently conflate storage
    # closure with preference for a particular collision rounding algorithm.
    if "leaf-cost" in result["cases"] and "leaf-nearest" in result["cases"]:
        a,b=result["cases"]["leaf-cost"],result["cases"]["leaf-nearest"]
        result["cost_vs_nearest"] = {
            "mass_no_regression": a["normalized_mass_drift"] <= b["normalized_mass_drift"],
            "momentum_no_regression": a["normalized_momentum_drift"] <= b["normalized_momentum_drift"],
            "transverse_no_regression": all(a["momentum_axes"][i] <= b["momentum_axes"][i] for i in (1,2))}
    result["passed"] = not result["errors"] and all(result["checks"].values())
    result["cost_promotion_passed"] = result["passed"] and all(result.get("cost_vs_nearest",{}).values()) and "cost_vs_nearest" in result
    return result


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    result=evaluate(a.input)
    a.out.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    if not result["passed"]:
        raise SystemExit("Mixed leaf precision storage gate withheld")
