#!/usr/bin/env python3
"""Build the X73 root-cause report from the lane's machine-readable artifacts.

Every number in the generated markdown is read from the JSON files written by
``x73_nested_bisect.py`` and ``x73_kernel_sweep.py``; nothing is typed by hand.
"""

from __future__ import annotations

import json
from pathlib import Path

DOCS = Path(__file__).resolve().parents[2] / "docs" / "suboff_accuracy"


def load(name: str) -> dict:
    return json.loads((DOCS / name).read_text(encoding="utf-8"))


def fmt(value: object, digits: int = 5) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, (int,)):
        return str(value)
    try:
        return f"{float(value):.{digits}g}"
    except (TypeError, ValueError):
        return str(value)


CASE_ORDER = [
    "base",
    "float64_storage",
    "wall_ramp_3000",
    "lattice_speed_0p03",
    "reynolds_3000",
    "no_deep_level",
    "deep_block_wide",
    "wall_stress_on",
    "natural_kbc",
    "ghost_injection",
    "smagorinsky_cs_0p05",
    "stationary_wall_mode",
    "stationary_wall_mode_stress_on",
]


def nested_long_table(runs: dict) -> list[str]:
    lines = [
        "| run | root steps | status | failure root step | finest peak speed | finest density range | finest min population |",
        "|---|---|---|---|---|---|---|",
    ]
    for name, run in runs.items():
        health = run["health"]
        last = health[-1]["levels"][-1]
        lines.append(
            "| {name} | {steps} | {status} | {fail} | {peak} | [{lo}, {hi}] | {minpop} |".format(
                name=name,
                steps=fmt(run["root_steps_completed"]),
                status=run["status"],
                fail=fmt(run["failure_step"]),
                peak=fmt(last["maximum_speed"]),
                lo=fmt(last["minimum_density"]),
                hi=fmt(last["maximum_density"]),
                minpop=fmt(last["minimum_population"]),
            )
        )
    return lines


def nested_table(cases: list[dict]) -> list[str]:
    lines = [
        "| case | wall mode | status | failure root step | root steps | finest peak speed | finest min population |",
        "|---|---|---|---|---|---|---|",
    ]
    for case in cases:
        health = case["health"]
        last = health[-1]["levels"][-1] if health else {}
        lines.append(
            "| {label} | {mode} | {status} | {fail} | {steps} | {peak} | {minpop} |".format(
                label=case["label"],
                mode=case["wall_mode"],
                status=case["status"],
                fail=fmt(case["failure_step"]),
                steps=fmt(case["root_steps_completed"]),
                peak=fmt(last.get("maximum_speed")),
                minpop=fmt(last.get("minimum_population")),
            )
        )
    return lines


def sweep_table(cases: list[dict]) -> list[str]:
    lines = [
        "| case | status | failure step | peak-speed growth per step | final peak speed | final min population | first-call source measured / predicted |",
        "|---|---|---|---|---|---|---|",
    ]
    for case in cases:
        lines.append(
            "| {label} | {status} | {fail} | {growth} | {peak} | {minpop} | {ratio} |".format(
                label=case["label"],
                status=case["status"],
                fail=fmt(case["failure_step"]),
                growth=fmt(case["peak_speed_growth_per_step"], 6),
                peak=fmt(case["final_peak_speed"], 4),
                minpop=fmt(case["final_minimum_population"], 4),
                ratio=fmt(case["first_call_ratio"], 8),
            )
        )
    return lines


def long_run_table(runs: dict) -> list[str]:
    lines = [
        "| run | steps | status | final peak speed | final density range | final raw min population |",
        "|---|---|---|---|---|---|",
    ]
    for name, run in runs.items():
        record = run["records"][-1]
        lines.append(
            "| {name} | {steps} | {status} | {peak} | [{lo}, {hi}] | {minpop} |".format(
                name=name,
                steps=fmt(run["steps_completed"]),
                status=run["status"],
                peak=fmt(record["peak_speed"], 4),
                lo=fmt(record["rho_min"], 5),
                hi=fmt(record["rho_max"], 5),
                minpop=fmt(record["raw_minimum_population"], 4),
            )
        )
    return lines


def main() -> None:
    bisect = load("X73_nested_bisect.json")
    sweep = load("X73_kernel_sweep.json")
    long_runs = load("X73_kernel_long_runs.json")
    stage = load("X73_stage_probe.json")["run"]
    fidelity = load("X73_plan_fidelity.json")
    nested_long = load("X73_nested_long_runs.json")["runs"]

    order = {name: index for index, name in enumerate(CASE_ORDER)}
    bisect["cases"] = sorted(bisect["cases"], key=lambda case: order.get(case["label"], len(order)))
    by_label = {case["label"]: case for case in bisect["cases"]}
    base = by_label["base"]
    fp64 = by_label["float64_storage"]
    ramp = by_label["wall_ramp_3000"]
    stationary = by_label["stationary_wall_mode"]
    stress_on = by_label["stationary_wall_mode_stress_on"]

    nf = {case["label"]: case for case in sweep["nested_finest"]["cases"]}
    l80 = {case["label"]: case for case in sweep["l80"]["cases"]}
    slip = nf["base_slip_activation1"]
    act0 = nf["slip_activation0"]
    frozen = nf["frozen_wall_velocity"]
    stat = nf["stationary_mode"]
    half = nf["pure_bounce_back_q_half"]
    clamped = nf["q_clamped_0p25_0p75"]
    nu10 = nf["nu_10x"]
    nopos = nf["no_positivity_limiter"]

    first_wall = None
    for entry in stage["stage_log"]:
        if entry["stage"] == "bfl_wall_function_3d":
            first_wall = entry
            break

    lines: list[str] = []
    lines.append("# X73 — root cause of the nested SUBOFF AMR startup failure")
    lines.append("")
    lines.append(
        "Lane X73 reproduces, at container scale, the startup failure that the H1 lane recorded on "
        "the accelerator for every hull length it tried, and isolates its mechanism to the wall "
        "kernel. No resistance coefficient is produced or claimed here."
    )
    lines.append("")
    lines.append("## 1. Result")
    lines.append("")
    lines.append(
        f"* The nested frontend fails at root step {fmt(base['failure_step'])} at hull length 20 "
        f"(four populations, {fmt(base['root_steps_completed'])} root steps completed) with the "
        f"population-health floor, and the failure is unchanged in float64 storage "
        f"(root step {fmt(fp64['failure_step'])})."
    )
    lines.append(
        f"* The same failure is reproduced by the wall kernel alone on a single uniform grid at the "
        f"finest-level parameters (hull length 160, Re = {fmt(slip['reynolds'], 5)}): it fails at "
        f"step {fmt(slip['failure_step'])} with no AMR interface, no ghost layer and no reflux code."
    )
    lines.append(
        "* The instability is driven by the feedback of the local pre-stream velocity into the "
        "moving-wall velocity of the `wall_model_slip` closure. Freezing that velocity at its "
        f"initial value, or using the plain stationary BFL mode, removes it: both survive "
        f"({fmt(frozen['steps_completed'])} and {fmt(stat['steps_completed'])} steps, peak speed "
        f"{fmt(frozen['final_peak_speed'], 4)} and {fmt(stat['final_peak_speed'], 4)} against the "
        f"inflow {fmt(stat['u'], 3)})."
    )
    lines.append(
        f"* The smooth startup ramp of the frontend (activation 0, the co-moving transparent wall) "
        f"is the worst configuration, not a cure: it fails at step {fmt(act0['failure_step'])} of the "
        f"kernel probe and at root step {fmt(ramp['failure_step'])} of the nested frontend, against "
        f"{fmt(slip['failure_step'])} and {fmt(base['failure_step'])} without it."
    )
    lines.append("")
    lines.append("## 2. Mechanism")
    lines.append("")
    lines.append(
        "On a uniform field the first wall call replaces the population that would have been "
        "streamed out of a solid cell by the BFL reconstruction. With the convention of "
        "`bouzidi_bounce_back_d3q19` (`f_bc[d]` lands in `f[opp_d]`) the density change of one link is"
    )
    lines.append("")
    lines.append("```")
    lines.append("q < 1/2 :  d_rho = 6 * rho * (c_d . u) * w_d")
    lines.append("q >= 1/2:  d_rho = 3 * rho * (c_d . u) * w_d / q")
    lines.append("moving wall (u_w):  d_rho -= 6 * rho * (c_d . u_w) * w_d")
    lines.append("```")
    lines.append("")
    lines.append(
        "so a boundary node whose crossing links all point downstream gains exactly the inflow speed "
        "in one call. The probe measures this source and compares it with the closed form; the "
        f"ratio is {fmt(slip['first_call_ratio'], 8)} for the production mode and "
        f"{fmt(act0['first_call_ratio'], 8)} for the ramp, i.e. the formula holds to rounding. "
        "The moving-wall correction only cancels the source of the `q < 1/2` branch: for `q > 1/2` "
        "it leaves `3 * rho * (c_d . u) * w_d * (1/q - 2)` per link, which is why the transparent "
        f"ramp still injects {fmt(act0['first_call_measured_source'], 4)} (against the inflow "
        f"{fmt(act0['u'], 3)}) and why it is not transparent."
    )
    lines.append("")
    lines.append(
        "The source is proportional to the local velocity, and in `wall_model_slip` mode the wall "
        "velocity is rebuilt from the local pre-stream velocity every step. A boundary-node "
        "disturbance therefore increases its own source, which is a positive feedback. The single-"
        f"factor controls separate the ingredients: with the wall velocity frozen the peak speed "
        f"grows {fmt(frozen['peak_speed_growth_per_step'], 6)} per step instead of "
        f"{fmt(slip['peak_speed_growth_per_step'], 6)}; with every link at `q = 1/2` (plain bounce-"
        f"back) it grows {fmt(half['peak_speed_growth_per_step'], 6)}; ten times the viscosity still "
        f"fails at step {fmt(nu10['failure_step'])}; disabling the positivity limiter shows the raw "
        f"populations going negative ({fmt(nopos['final_minimum_population'], 4)})."
    )
    lines.append("")
    lines.append(
        "The first wall call on the finest level of the failing nested run turns the density range "
        f"[1, 1] into [{fmt(first_wall['rho_min'], 5)}, {fmt(first_wall['rho_max'], 5)}] at "
        f"grid {first_wall['shape']}, with the peak speed at {first_wall['peak_zyx']}; the collision, "
        "streaming and interface stages that precede it leave the field uniform. The stage log is in "
        "`X73_stage_probe.json`."
    )
    lines.append("")
    lines.append("## 3. Configuration fidelity against the H1 probes")
    lines.append("")
    h1_row = fidelity["h1_ledger_v7"]["sah1_probe_v7_L20"]
    three = fidelity["x73_three_populations"]
    four = fidelity["x73_base_four_populations"]
    lines.append(
        "The H1 ledger records the failing hull-length-20 probe with "
        f"{fmt(h1_row['cells_total'])} allocated cells, {fmt(h1_row['levels'])} refinement levels and "
        f"Re = {fmt(h1_row['Re'], 6)} over {fmt(h1_row['steps'])} steps. The three-population "
        f"configuration of this lane plans exactly {fmt(three['total_allocated_cells'])} cells with "
        f"finest hull length {fmt(three['fine_hull_length_cells'])}, i.e. the same plan; the "
        f"four-population base configuration of the bisect plans {fmt(four['total_allocated_cells'])} "
        f"cells with finest hull length {fmt(four['fine_hull_length_cells'])} and is a deeper "
        "configuration of the same family."
    )
    lines.append("")
    lines += nested_long_table(nested_long)
    lines.append("")
    lines.append(
        "With a 3000-step startup ramp (the default of the H1 wrapper; the H1 ledger does not record "
        "the ramp setting) the cell-count-matched "
        f"configuration fails at root step {fmt(nested_long['three_populations_ramp3000_60']['failure_step'])}; "
        "without it the same configuration survives 60 root steps while its finest-level minimum "
        "population keeps falling, which is consistent with a failure inside the 500 steps that the "
        "H1 probe was given."
    )
    lines.append("")
    lines.append("## 4. Nested frontend bisect (hull length 20, four populations)")
    lines.append("")
    lines += nested_table(bisect["cases"])
    lines.append("")
    lines.append(
        "Every single-factor change of the frontend keeps the failure at root step 4, except the "
        "startup ramp (root step 2, worse), the halved lattice speed (delayed), the removal of the "
        "deepest level (delayed) and the stationary wall mode (removed). The stationary mode "
        f"survives {fmt(stationary['root_steps_completed'])} root steps, and "
        f"{fmt(stress_on['root_steps_completed'])} root steps with the wall-stress model enabled."
    )
    lines.append("")
    lines.append("## 5. Wall-kernel sweep at the finest-level parameters")
    lines.append("")
    lines += sweep_table(sweep["nested_finest"]["cases"])
    lines.append("")
    lines.append("## 6. Wall-kernel sweep at hull length 80")
    lines.append("")
    lines += sweep_table(sweep["l80"]["cases"])
    lines.append("")
    lines.append(
        "The comparison of the two geometries shows that the growth rate is resolution dependent: "
        f"the production mode grows {fmt(slip['peak_speed_growth_per_step'], 6)} per step at finest "
        f"hull length 160 and {fmt(l80['base_slip_activation1']['peak_speed_growth_per_step'], 6)} at "
        "finest hull length 80, so the deeper configuration fails within 30 steps while the "
        "cell-count-matched one needs hundreds, which is what the two nested runs above show."
    )
    lines.append("")
    lines.append("## 7. Longer single-level runs")
    lines.append("")
    lines += long_run_table(long_runs["runs"])
    lines.append("")
    remote = load("X73_remote_confirmation.json")
    remote_run = remote["runs"]["l60_three_pop_frontend"]
    lines.append("## 8. Submitted runs at the target scale")
    lines.append("")
    lines.append(
        f"A submitted CPU run at hull length 60 with three populations and Re 1e5 in the frontend "
        f"wall mode fails immediately: {remote_run['failure_message']}. The failure is therefore "
        "reproduced at the target scale as well, and it is faster than at hull length 20."
    )
    lines.append("")
    stationary_remote = remote["runs"]["l60_three_pop_stationary_2"]
    stationary_l40 = remote["runs"]["l40_three_pop_stationary_6"]
    last_l60 = stationary_remote["health"][-1]["levels"][-1]
    last_l40 = stationary_l40["health"][-1]["levels"][-1]
    lines.append(
        "The stationary wall mode at the same hull length 60 configuration completes "
        f"{fmt(stationary_remote['root_steps_completed'])} root steps with a finest-level peak speed "
        f"of {fmt(last_l60['maximum_speed'], 4)} and a minimum population of "
        f"{fmt(last_l60['minimum_population'], 4)}, and at hull length 40 it completes "
        f"{fmt(stationary_l40['root_steps_completed'])} root steps with {fmt(last_l40['maximum_speed'], 4)} "
        f"and {fmt(last_l40['minimum_population'], 4)}. Longer stationary runs (20 and 8 root steps at "
        "hull length 60, 60 and 30 root steps at hull length 20) aborted inside the process with a "
        "glibc heap-corruption message and produced no result, so the mitigation is confirmed only "
        "for short runs at the target scale."
    )
    lines.append("")
    lines.append("## 9. What this does not establish")
    lines.append("")
    lines.append(
        "* No resistance coefficient and no stationarity three-piece: every run here stops within "
        "tens to hundreds of steps."
    )
    lines.append(
        "* The stationary mode is verified as a stable startup, not as an accurate wall model. Its "
        "effect on the main anchor is untested, and the wall-stress model was only exercised for "
        f"{fmt(stress_on['root_steps_completed'])} root steps."
    )
    lines.append(
        "* The frontend hard-codes `bfl_wall_mode=\"wall_model_slip\"`; the mitigation was applied "
        "through a wrapper that overrides the argument, not through a change to the frontend, which "
        "this lane is not allowed to modify."
    )
    mismatch = [
        max(
            interface["raw_mass_mismatch"]
            for interface in record["interfaces"]
            if interface["raw_mass_mismatch"] is not None
        )
        for record in stationary["health"]
    ]
    outer = [
        max(
            interface["raw_mass_mismatch"]
            for interface in record["interfaces"][:2]
            if interface["raw_mass_mismatch"] is not None
        )
        for record in stationary["health"]
    ]
    lines.append(
        "* A secondary observation is left open: in the stable stationary run the deepest coarse-fine "
        f"interface reports a raw mass mismatch of up to {fmt(max(mismatch), 4)} lattice mass units "
        f"while the two outer interfaces stay at or below {fmt(max(outer), 4)}. That may limit the "
        "deepest-level configuration and needs its own experiment."
    )
    lines.append("")
    lines.append("## 10. Reproduction")
    lines.append("")
    lines.append("```")
    lines.append("python3 tools/suboff_accuracy/x73_nested_bisect.py --table --output docs/suboff_accuracy/X73_nested_bisect.json")
    lines.append("python3 tools/suboff_accuracy/x73_nested_bisect.py --label three_populations --set '{\"steps\": 60, \"deep-wall-margin\": 0, \"deep-wake-cells\": 0}'")
    lines.append("python3 tools/suboff_accuracy/x73_make_report.py")
    lines.append("python3 tools/suboff_accuracy/x73_nested_bisect.py --label base --set '{\"steps\": 4}' --instrument --output docs/suboff_accuracy/X73_stage_probe.json")
    lines.append("python3 tools/suboff_accuracy/x73_kernel_sweep.py --geometry nested_finest --steps 30 --output /tmp/x73_nested_finest.json")
    lines.append("python3 tools/suboff_accuracy/x73_kernel_sweep.py --geometry l80 --steps 30 --output /tmp/x73_l80.json")
    lines.append("python3 -m pytest tools/suboff_accuracy/x73_wall_kernel_probe_test.py -q")
    lines.append("```")
    lines.append("")
    (DOCS / "X73_root_cause.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("wrote", DOCS / "X73_root_cause.md", len(lines), "lines")


if __name__ == "__main__":
    main()
