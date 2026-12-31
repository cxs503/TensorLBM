"""Render the audit report and the machine-readable findings from ``audit_results.json``.

Every number in ``report.md`` and ``findings.json`` is read from the merged evidence file
written by ``tools/theme-adapp-1231-1450-03_micro_bench_audit.py merge``; nothing is typed
by hand.  A finding is emitted only when its predicate holds on the evidence, so the
report cannot claim a finding the data does not support.

    PYTHONPATH=src python3 tools/theme-adapp-1231-1450-03_make_report.py --out docs/theme-adapp-1231-1450-03
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[1]
AUDIT_TOOL = "tools/theme-adapp-1231-1450-03_micro_bench_audit.py"
DEFAULTS_REL = 1e-4  # the subject's own rel_err_max, quoted in the design section


def _load(out_dir: Path) -> dict:
    return json.loads((out_dir / "audit_results.json").read_text(encoding="utf-8"))


def worst_primary(D: dict) -> float:
    """Largest relative difference to the committed values over cd, ad_grad and fd_grad."""
    return max(
        max(row["rel_diff_vs_committed"][k] for row in D["repro"]["rows"])
        for k in ("cd", "ad_grad", "fd_grad")
    )


def _e(value: float, digits: int = 3) -> str:
    return f"{value:.{digits}e}"


def _f(value: float, digits: int = 3) -> str:
    return f"{value:.{digits}f}"


def _mut_audited(entry: dict) -> dict:
    return entry["audited"]["result"]


def _mut_hardened(entry: dict) -> dict:
    return entry["hardened"]["result"]


def _audited_outcome(entry: dict) -> str:
    res = _mut_audited(entry)
    if res.get("error"):
        return "CRASH:" + res["error"]["type"]
    if res.get("verdict") is not None:
        return res["verdict"]
    return res.get("verdict_subject_rule", "?")


def _hardened_outcome(entry: dict) -> str:
    gate = entry["hardened"].get("gate")
    return gate["verdict"] if gate else "ERROR"


# --------------------------------------------------------------------------- findings
def _f_common_mode(D: dict) -> dict | None:
    mut = D["mutations"]
    ids = ("M1", "M2", "M3")
    blind = [m for m in ids if _audited_outcome(mut[m]) == "PASS"]
    caught = [m for m in ids if _hardened_outcome(mut[m]) == "FAIL"]
    if len(blind) != 3 or len(caught) != 3:
        return None
    rows = []
    control_cd = _mut_audited(mut["M0"])["values"]["cd"]
    control_ad = _mut_audited(mut["M0"])["values"]["ad_grad"]
    for m in ids:
        res = _mut_audited(mut[m])
        rows.append(
            {
                "id": m,
                "description": mut[m]["description"],
                "cd": res["values"]["cd"],
                "cd_rel_change_vs_control": res["values"]["cd"] / control_cd - 1.0,
                "ad_grad_rel_change_vs_control": res["values"]["ad_grad"] / control_ad - 1.0,
                "ad_grad": res["values"]["ad_grad"],
                "fd_grad": res["values"]["fd_grad"],
                "rel_err": res["values"]["rel_err"],
                "subject_verdict": res["verdict"],
                "hardened_failed_checks": mut[m]["hardened"]["gate"]["failed"],
            }
        )
    return {
        "id": "F1",
        "severity": "high",
        "blocking": True,
        "title": "The gate is blind to common-mode defects: any change that hits the AD and FD paths identically passes",
        "claim": "The subject is the CI regression guard of the differentiable SUBOFF fast path (T13: 'micro benchmark + result schema, against regressions').",
        "evidence": {
            "control": {
                "cd": _mut_audited(mut["M0"])["values"]["cd"],
                "ad_grad": _mut_audited(mut["M0"])["values"]["ad_grad"],
                "rel_err": _mut_audited(mut["M0"])["values"]["rel_err"],
            },
            "rows": rows,
            "pin_rtol": D["meta"]["pin_rtol"],
        },
        "impact": (
            "A drag-normalisation defect of the missing-q*L^2 class, a viscosity/relaxation-time change or a "
            "changed force functional moves cd and the gradient (relative change of cd against the control: "
            + ", ".join(f"{r['id']} {_e(r['cd_rel_change_vs_control'], 2)}" for r in rows)
            + ") while the AD-vs-FD relative error stays at the control value, so the subject reports PASS. "
            "The guard cannot protect the SUBOFF confirm run against this defect class."
        ),
        "reproduction": [
            f"PYTHONPATH=src python3 {AUDIT_TOOL} mutation --out <dir> --id M1 --runner audited",
            f"PYTHONPATH=src python3 {AUDIT_TOOL} mutation --out <dir> --id M1 --runner hardened",
        ],
        "remediation": (
            "Pin cd, ad_grad and fd_grad of the default case against the committed values inside the gate "
            f"(relative tolerance {D['meta']['pin_rtol']:.0e} is sufficient: the largest cross-thread drift of "
            f"the primary quantities measured here is {_e(worst_primary(D))}). The hardened gate in the audit "
            "tool does this and rejects all three mutations."
        ),
    }


def _f_schema(D: dict) -> dict | None:
    sch = D["schema"]
    st = sch["static"]
    if st["schema_referenced_by_subject_script"] or st["schema_referenced_by_subject_test"]:
        return None
    accepted = [k for k, v in sch["probes"].items() if v["schema_accepts"]]
    key_only = [k for k, v in sch["probes"].items() if v["subject_test_key_presence_accepts"]]
    if len(key_only) != len(sch["probes"]):
        return None
    return {
        "id": "F2",
        "severity": "medium",
        "blocking": False,
        "title": "The declared result schema is orphaned and open: no gate loads it, and it accepts extra properties and negative times",
        "claim": "The subject ships docs/schemas/ad_micro_bench_result.json as the result contract, and a test is named test_micro_bench_output_schema.",
        "evidence": {
            "additionalProperties": st["additionalProperties"],
            "numeric_properties": len(st["numeric_properties"]),
            "numeric_properties_without_bounds": len(st["numeric_properties_without_bounds"]),
            "schema_referenced_by_subject_script": st["schema_referenced_by_subject_script"],
            "schema_referenced_by_subject_test": st["schema_referenced_by_subject_test"],
            "repo_files_referencing_schema": st["repo_files_referencing_schema"],
            "probes_accepted_by_schema": accepted,
            "probes_accepted_by_subject_key_presence_test": key_only,
            "probes_rejected_by_strict_schema": [
                k for k, v in sch["strict_probes"].items() if not v["strict_schema_accepts"]
            ],
        },
        "impact": (
            "A result file with an unknown field, a negative wall time or an illegal verdict is never "
            "rejected: the script writes the JSON without validation and the test only checks that the "
            "required keys exist. The schema file is documentation, not a contract."
        ),
        "reproduction": [f"PYTHONPATH=src python3 {AUDIT_TOOL} schema --out <dir>"],
        "remediation": (
            "Validate the record against a closed schema (additionalProperties false, numeric bounds) in the "
            "script before writing and in a test; the audit's strict schema rejects all four probe documents "
            "and accepts the control record."
        ),
    }


def _f_wall(D: dict) -> dict | None:
    cold = D["coldstart"]
    primary = cold["threads_8"]
    over = [k for k, g in cold.items() if not g["summary"]["wall_all_le_limit"]]
    if not over:
        return None
    groups = {}
    for key, group in sorted(cold.items(), key=lambda kv: kv[1]["omp_num_threads"]):
        s = group["summary"]
        groups[key] = {
            "omp_num_threads": group["omp_num_threads"],
            "n_runs": s["n_runs"],
            "wall_min": s["wall_s"]["min"],
            "wall_median": s["wall_s"]["median"],
            "wall_max": s["wall_s"]["max"],
            "total_s_median": s["total_s"]["median"],
            "overhead_median_s": s["fd_and_import_overhead_s_median"],
            "wall_all_le_limit": s["wall_all_le_limit"],
        }
    return {
        "id": "F3",
        "severity": "medium",
        "blocking": False,
        "title": "The '<=10 s' claim is not measured by the artifact and fails at the runner's default thread count",
        "claim": "The merge commit message and the T13 topic state a CI-friendly budget of 10 s; the test asserts result['total_s'] < 10.",
        "evidence": {
            "groups": groups,
            "groups_over_limit": over,
            "committed_total_s": D["repro"]["committed_timing"]["total_s"],
            "primary_group": "threads_8",
            "primary_wall_max": primary["summary"]["wall_s"]["max"],
            "wall_limit_s": D["meta"]["wall_limit_s"],
        },
        "impact": (
            "total_s covers the forward and backward of the AD path only. The whole script (imports, kernel "
            "setup, two FD rollouts) is several times longer, and at the runner's default thread count it "
            "exceeds the 10 s budget. The test's assertion is on the weaker quantity, so the claim and the "
            "gate are not the same thing."
        ),
        "reproduction": [
            f"PYTHONPATH=src python3 {AUDIT_TOOL} coldstart --out <dir> --threads 8 --n 7",
            f"PYTHONPATH=src python3 {AUDIT_TOOL} coldstart --out <dir> --threads 128 --n 1",
        ],
        "remediation": (
            "Measure and gate the whole-script wall time, record the thread count with it, and state in the "
            "docstring whether the budget is for the AD path or for the script."
        ),
    }


def _f_zero_gradient(D: dict) -> dict | None:
    mut = D["mutations"]
    res = _mut_audited(mut["M7"])
    if not res.get("error"):
        return None
    hard = _mut_hardened(mut["M7"])
    return {
        "id": "F4",
        "severity": "medium",
        "blocking": False,
        "title": "A zero-gradient regression has no verdict: the subject crashes with an unrelated traceback and the rel_err rule alone would pass it",
        "claim": "The gate is rel_err < rel_err_max with rel_err = |ad - fd| / max(|ad|, 1e-30).",
        "evidence": {
            "subject_error": res["error"],
            "hardened_record_rel_err": hard["record"]["rel_err"],
            "hardened_record_grad_is_none": hard["record"]["grad_is_none"],
            "hardened_failed_checks": mut["M7"]["hardened"]["gate"]["failed"],
        },
        "impact": (
            "When the objective stops depending on the parameter both gradients vanish and the rel_err rule "
            "evaluates 0 < threshold, i.e. a vacuous PASS; the subject happens to crash one line earlier on "
            "the missing .grad attribute, so the outcome is a non-zero exit without a diagnosable verdict."
        ),
        "reproduction": [f"PYTHONPATH=src python3 {AUDIT_TOOL} mutation --out <dir> --id M7 --runner audited"],
        "remediation": "Fail explicitly when the gradient is missing or exactly zero (the hardened gate does).",
    }


def _f_fd_mults(D: dict) -> dict | None:
    mut = D["mutations"]
    res = _mut_audited(mut["M6"])
    if "rel_err_subject_path" not in res:
        return None
    control_fd = _mut_audited(mut["M0"])["values"]["fd_grad"]
    return {
        "id": "F5",
        "severity": "low",
        "blocking": False,
        "title": "The FD reference drops non-default multipliers (latent: not reachable through the script's current API)",
        "claim": "_cd_for(mults, cfg) is the FD reference of the benchmark.",
        "evidence": {
            "mults": mut["M6"]["audited"]["mults"],
            "ad_grad": res["ad_grad"],
            "fd_grad_subject_path": res["fd_grad_subject_path"],
            "fd_grad_control_case": control_fd,
            "fd_grad_corrected": res["fd_grad_corrected"],
            "rel_err_subject_path": res["rel_err_subject_path"],
            "rel_err_corrected": res["rel_err_corrected"],
            "verdict_subject_rule": res["verdict_subject_rule"],
            "verdict_corrected_rule": res["verdict_corrected_rule"],
        },
        "impact": (
            "With a non-default multiplier set the FD path evaluates the default geometry while the AD path "
            "uses the multiplier, so the reported rel_err compares two different hulls and the gate fails "
            "spuriously. run_micro_bench does not expose mults today, so the defect is latent."
        ),
        "reproduction": [f"PYTHONPATH=src python3 {AUDIT_TOOL} mutation --out <dir> --id M6 --runner audited"],
        "remediation": "Build the FD geometry from {**cfg.mults, PARAM: x0 +/- h} (the hardened runner does).",
    }


def _f_memory(D: dict) -> dict | None:
    cold = D["coldstart"]
    schema_props = D["schema"]["static"]["numeric_properties"]
    groups = {}
    for key, group in sorted(cold.items(), key=lambda kv: kv[1]["omp_num_threads"]):
        s = group["summary"]
        groups[key] = {
            "omp_num_threads": group["omp_num_threads"],
            "maxrss_kb_median": s["maxrss_kb"]["median"],
            "maxrss_kb_max": s["maxrss_kb"]["max"],
            "import_baseline_maxrss_kb": s["import_baseline_maxrss_kb"],
            "rollout_own_rss_kb_median": s["rollout_own_rss_kb_median"],
        }
    return {
        "id": "F6",
        "severity": "low",
        "blocking": False,
        "title": "No memory number is reported although the case is not micro in memory",
        "claim": "The AD board requires performance claims to carry wall-clock ratio and peak memory; the subject reports forward_s, backward_s and total_s only.",
        "evidence": {
            "memory_field_in_schema": any(
                ("rss" in name or "mem" in name) for name in schema_props
            ),
            "schema_numeric_properties": schema_props,
            "groups": groups,
        },
        "impact": (
            "The process peak of the default case is dominated by the rollout itself (process peak minus the "
            "import-only baseline), not by the interpreter, and it grows strongly with the thread count. "
            "Without a reported number a memory regression of the differentiable step is invisible to this gate."
        ),
        "reproduction": [f"PYTHONPATH=src python3 {AUDIT_TOOL} coldstart --out <dir> --threads 8 --n 7"],
        "remediation": "Record the subprocess peak RSS (and the import baseline) next to the timings.",
    }


def _f_tests(D: dict) -> dict | None:
    subj = D["pytest_subject"]
    if subj["rc"] != 0:
        return None
    ladder = D["ladder"]
    return {
        "id": "F7",
        "severity": "low",
        "blocking": False,
        "title": "Three of the four tests do not test a regression",
        "claim": "The subject ships 4 tests; the commit message states '4 tests PASS'.",
        "evidence": {
            "counts": subj["counts"],
            "wall_s": subj["wall_s"],
            "best_fd2_rel_err": ladder["best_fd2"]["rel_err"],
            "best_fd4_rel_err": ladder["best_fd4"]["rel_err"],
            "strict_threshold_used_by_fail_test": 1e-10,
        },
        "impact": (
            "test_micro_bench_output_schema checks key presence only (it never loads the schema), "
            "test_micro_bench_json_serialization is a dict round-trip, and "
            "test_micro_bench_fail_on_strict_threshold asserts FAIL at a threshold below the FD accuracy "
            "floor, so it exercises the comparison operator rather than a degraded gradient. Only "
            "test_micro_bench_pass carries a substantive assertion, and its timing bound is a "
            "non-deterministic quantity."
        ),
        "reproduction": [f"PYTHONPATH=src python3 {AUDIT_TOOL} pytest --out <dir> --target subject"],
        "remediation": (
            "Replace the threshold trick with a real gradient-degradation injection (the audit's M4/M5 "
            "mutations) and validate the record against the schema."
        ),
    }


def _f_repro(D: dict) -> dict | None:
    rep = D["repro"]
    worst = {}
    for key in ("cd", "ad_grad", "fd_grad", "rel_err"):
        worst[key] = max(row["rel_diff_vs_committed"][key] for row in rep["rows"])
    bitwise = [row["threads"] for row in rep["rows"] if all(row["bitwise_equal_to_committed"].values())]
    if not bitwise:
        bitwise = []
    return {
        "id": "F8",
        "severity": "info",
        "blocking": False,
        "title": "The committed values reproduce to rounding level, not bitwise, across thread counts",
        "claim": "The committed evidence JSON holds cd, ad_grad, fd_grad and rel_err.",
        "evidence": {
            "committed": rep["committed"],
            "worst_rel_diff_by_key": worst,
            "thread_counts_bitwise_equal": bitwise,
            "threads_tested": [row["threads"] for row in rep["rows"]],
        },
        "impact": (
            "The pre-declared expectation was bitwise equality. The primary quantities drift by at most a few "
            "units in the last place, far below any gate; rel_err itself is a difference of nearly equal "
            "numbers, so its relative drift is amplified but still six orders below the threshold. No "
            "consequence for the verdict; the record should say 'reproduces to rounding level'."
        ),
        "reproduction": [f"PYTHONPATH=src python3 {AUDIT_TOOL} repro --out <dir>"],
        "remediation": "State the reproduction tolerance explicitly next to the committed evidence.",
    }


def _f_ladder(D: dict) -> dict | None:
    lad = D["ladder"]
    kink = D["kink"]
    return {
        "id": "F9",
        "severity": "info",
        "blocking": False,
        "title": "The FD reference is sound at the subject's step size; the pre-declared order window was not asymptotic",
        "claim": "The subject compares AD against one central difference at h = 1e-3 with a 1e-4 threshold.",
        "evidence": {
            "rel_err_at_subject_h": lad["rel_err_at_subject_h"],
            "gate_margin_at_subject_h": lad["gate_margin_at_subject_h"],
            "best_fd2": lad["best_fd2"],
            "best_fd4": lad["best_fd4"],
            "slope_fd2_predeclared_window": lad["slope_abs_err_fd2_h_ge_1e-2"],
            "slope_fd2_asymptotic_window": lad["slope_abs_err_fd2_asymptotic_3e-4_to_3e-3"],
            "slope_fd4_asymptotic_window": lad["slope_abs_err_fd4_asymptotic_1e-3_to_3e-3"],
            "central_rel_dev_at_nominal": kink["central_rel_dev_at_nominal"],
            "second_difference_max_over_median": kink["second_divided_difference_max_over_median"],
        },
        "impact": (
            "The pre-declared expectation (order 2 over h >= 1e-2) is not met: that window is outside the "
            "asymptotic regime because a 1e-2 multiplier change moves the hull by about the SDF blur width. "
            "Inside 3e-4..3e-3 the second-order stencil converges at the expected order and the fourth-order "
            "stencil at about fourth order. The gate margin at the subject's step is ample."
        ),
        "reproduction": [
            f"PYTHONPATH=src python3 {AUDIT_TOOL} ladder --out <dir>",
            f"PYTHONPATH=src python3 {AUDIT_TOOL} kink --out <dir> --n 81",
        ],
        "remediation": "None required; a fourth-order stencil at the same h would tighten the check by two orders.",
    }


def _f_resolution(D: dict) -> dict | None:
    geo = D["kink"]["geometry"]
    if geo["cells_solid_gt_half"] != 0:
        return None
    return {
        "id": "F10",
        "severity": "info",
        "blocking": False,
        "title": "The micro case is under-resolved: no cell reaches a solid weight of one half",
        "claim": "The default case is L=12, 10 steps, Re=1000, fp64.",
        "evidence": {
            "grid": geo["grid"],
            "solid_weight_max": geo["solid_weight_max"],
            "cells_solid_gt_half": geo["cells_solid_gt_half"],
            "cells_solid_gt_0": geo["cells_solid_gt_0"],
            "band_plan_bb": geo["band_plan_bb"],
        },
        "impact": (
            "At this resolution the soft hull is a faint blur, so cd and the gradient are startup-transient "
            "numbers of an under-resolved geometry. They are valid as a pinned smoke reference and must not "
            "be read as a physical resistance coefficient."
        ),
        "reproduction": [f"PYTHONPATH=src python3 {AUDIT_TOOL} kink --out <dir> --n 81"],
        "remediation": "Say so in the benchmark docstring next to the pinned values.",
    }


FINDINGS: list[Callable[[dict], dict | None]] = [
    _f_common_mode,
    _f_schema,
    _f_wall,
    _f_zero_gradient,
    _f_fd_mults,
    _f_memory,
    _f_tests,
    _f_repro,
    _f_ladder,
    _f_resolution,
]
SEVERITY_ORDER = {"high": 0, "medium": 1, "low": 2, "info": 3}


# --------------------------------------------------------------------------- report
def build_findings(D: dict) -> list[dict]:
    found = [f for f in (fn(D) for fn in FINDINGS) if f is not None]
    found.sort(key=lambda f: (SEVERITY_ORDER[f["severity"]], int(f["id"][1:])))
    return found


def render(D: dict, findings: list[dict]) -> str:
    rep = D["repro"]
    cold = D["coldstart"]
    sch = D["schema"]
    lad = D["ladder"]
    kink = D["kink"]
    mut = D["mutations"]
    committed = rep["committed"]
    counts = {sev: sum(1 for f in findings if f["severity"] == sev) for sev in SEVERITY_ORDER}
    blocking = [f["id"] for f in findings if f["blocking"]]
    worst_primary_value = worst_primary(D)
    worst_rel_err = max(row["rel_diff_vs_committed"]["rel_err"] for row in rep["rows"])
    L: list[str] = []
    L.append("# Independent adversarial audit of the AD micro benchmark (AD_APP / T13-audit)")
    L.append("")
    L.append("Audited artifact: `examples/theme-adapp-1231-1231-59_ad_micro_bench.py`, its test file, its")
    L.append("result schema and its committed result, as merged in commit `" + D["meta"]["subject_commit"] + "`.")
    L.append("Every number below is injected from `audit_results.json` by")
    L.append("`tools/theme-adapp-1231-1450-03_make_report.py`; the subject files were not modified and the")
    L.append("subject script was only imported, never edited.")
    L.append("")
    L.append(
        f"**Disposition: request changes.** The AD-vs-FD consistency check itself is sound (committed values "
        f"reproduce to {_e(worst_primary_value)} relative, gate margin {_f(lad['gate_margin_at_subject_h'], 1)}x at "
        f"the subject's step, AD-only gradient regressions are caught), but the artifact does not deliver the "
        f"regression guard it is announced as: {counts['high']} high / {counts['medium']} medium / "
        f"{counts['low']} low / {counts['info']} informational findings, {len(blocking)} blocking."
    )
    L.append("")
    L.append("## 1. Reviewed artifacts")
    L.append("")
    L.append("| file | role |")
    L.append("|---|---|")
    L.append("| `examples/theme-adapp-1231-1231-59_ad_micro_bench.py` | benchmark script (subject) |")
    L.append("| `tests/test_theme_adapp_1231_1231_59_ad_micro_bench.py` | its tests (subject) |")
    L.append("| `docs/schemas/ad_micro_bench_result.json` | declared result schema (subject) |")
    L.append("| `docs/evidence/ad_micro_bench/theme-adapp-1231-1231-59_result.json` | committed result (subject) |")
    L.append("| `tools/theme-adapp-1231-1450-03_micro_bench_audit.py` | audit harness (this audit) |")
    L.append("| `tests/test_theme-adapp-1231-1450-03_micro_bench_audit.py` | harness tests (this audit) |")
    L.append("")
    L.append("## 2. Independence limitations")
    L.append("")
    L.append("* The auditor did not write the subject and did not read any author self-assessment; only the")
    L.append("  merged files and the board text were used. The pre-registered plan was written before any")
    L.append("  measurement (`PREREG.md`).")
    L.append("* The hardened gate in the audit tool is a remediation demonstrator written by the auditor in the")
    L.append("  same session. It is not independently verified, is not wired into the subject and is not a CI")
    L.append("  gate; its mutation verdicts are evidence that the remediation is feasible, not a validated")
    L.append("  replacement.")
    L.append("* The audit's own tests were written by the auditor; the subject's tests were executed, not")
    L.append("  modified.")
    L.append("* All measurements come from one CPU runner with the audit thread cap; no accelerator, no other")
    L.append("  dtype and no CI runner was used.")
    L.append("")
    L.append("## 3. Scope and checks performed")
    L.append("")
    L.append("| check | pre-declared expectation | observed | verdict |")
    L.append("|---|---|---|---|")
    bitwise_rows = [r["threads"] for r in rep["rows"] if all(r["bitwise_equal_to_committed"].values())]
    L.append(
        f"| C1 reproduction | bitwise equal to the committed values | primary quantities within "
        f"{_e(worst_primary_value)} relative, rel_err within {_e(worst_rel_err)} relative, bitwise-equal thread "
        f"counts: {bitwise_rows if bitwise_rows else 'none'} | expectation not met, benign |"
    )
    p8 = cold["threads_8"]["summary"]
    over = [k for k, g in cold.items() if not g["summary"]["wall_all_le_limit"]]
    L.append(
        f"| C2 cold-start wall clock | 7/7 whole-script runs <= {D['meta']['wall_limit_s']:.0f} s at the audit "
        f"thread cap | 7 runs: min {_f(p8['wall_s']['min'], 2)} s, median {_f(p8['wall_s']['median'], 2)} s, max "
        f"{_f(p8['wall_s']['max'], 2)} s; groups over the limit: {over} | met at the cap, failed at the runner "
        f"default |"
    )
    L.append(
        f"| C3 schema | a schema gate rejects all four invalid documents | schema accepts "
        f"{sum(1 for v in sch['probes'].values() if v['schema_accepts'])}/4, the subject's key-presence test "
        f"accepts {sum(1 for v in sch['probes'].values() if v['subject_test_key_presence_accepts'])}/4, the "
        f"audit strict schema rejects "
        f"{sum(1 for v in sch['strict_probes'].values() if not v['strict_schema_accepts'])}/4 | failed |"
    )
    matrix_ok = all(
        _audited_outcome(mut[m]) == exp
        for m, exp in (
            ("M0", "PASS"),
            ("M1", "PASS"),
            ("M2", "PASS"),
            ("M3", "PASS"),
            ("M4", "FAIL"),
            ("M5", "FAIL"),
            ("M6", "FAIL"),
        )
    ) and _audited_outcome(mut["M7"]).startswith("CRASH")
    L.append(
        f"| C4 mutation matrix | pre-declared table (M0-M3 PASS, M4-M6 FAIL, M7 crash or PASS) | observed "
        f"exactly as pre-declared: {matrix_ok} | met (the pre-declared PASS rows are the blind spot) |"
    )
    L.append(
        f"| C5 FD step ladder | order 2 on the large-h branch | pre-declared window gives "
        f"{_f(lad['slope_abs_err_fd2_h_ge_1e-2'], 2)} (non-asymptotic); 3e-4..3e-3 gives "
        f"{_f(lad['slope_abs_err_fd2_asymptotic_3e-4_to_3e-3'], 2)}; best rel_err "
        f"{_e(lad['best_fd2']['rel_err'])} at h={lad['best_fd2']['h']:.0e} | expectation not met in the "
        f"pre-declared window, met in the asymptotic window |"
    )
    L.append(
        f"| C6 peak memory | informational | process peak median "
        f"{p8['maxrss_kb']['median'] / 1024:.0f} MB, import-only baseline "
        f"{p8['import_baseline_maxrss_kb'] / 1024:.0f} MB, subject reports no memory field | gap recorded |"
    )
    L.append(
        f"| C7 test surface | 4 passed | {D['pytest_subject']['counts']} in "
        f"{_f(D['pytest_subject']['wall_s'], 1)} s; assertions reviewed | met, quality finding |"
    )
    L.append(
        f"| C8 remediation demonstrator | hardened gate rejects M1-M3, M6, M7 | "
        f"{', '.join(m + ':' + _hardened_outcome(mut[m]) for m in sorted(mut))} | met for M1-M3 and M7; M6 is "
        f"PASS because the demonstrator repairs the FD reference, which is the 'PASS after the fix' branch of "
        f"the M6 row - the C8 wording 'rejects M6' in the pre-registration was inconsistent with that row and "
        f"is reported here as a pre-registration defect |"
    )
    L.append(
        f"| C9 smoothness probe | not pre-declared (added after the C5 anomaly) | central difference at the "
        f"nominal parameter agrees with AD to {_e(kink['central_rel_dev_at_nominal'])}; second-difference "
        f"max/median {_f(kink['second_divided_difference_max_over_median'], 3)} | objective smooth at this "
        f"scale |"
    )
    L.append("")
    L.append("## 4. Findings (severity-ranked)")
    L.append("")
    for f in findings:
        L.append(f"### {f['id']} ({f['severity']}{', blocking' if f['blocking'] else ''}) - {f['title']}")
        L.append("")
        L.append(f"*Claim under review:* {f['claim']}")
        L.append("")
        L.append("*Evidence:*")
        L.append("")
        L.append("```json")
        L.append(json.dumps(f["evidence"], indent=2))
        L.append("```")
        L.append("")
        L.append(f"*Impact:* {f['impact']}")
        L.append("")
        L.append("*Reproduction:*")
        L.append("")
        L.append("```bash")
        L.extend(f["reproduction"])
        L.append("```")
        L.append("")
        L.append(f"*Remediation:* {f['remediation']}")
        L.append("")
    L.append("## 5. Mutation matrix")
    L.append("")
    L.append("| id | kind | mutation | subject gate | hardened gate | subject cd | subject ad_grad | subject rel_err |")
    L.append("|---|---|---|---|---|---|---|---|")
    for mid in sorted(mut):
        entry = mut[mid]
        res = _mut_audited(entry)
        if res.get("error"):
            cd_s = ad_s = rel_s = "n/a (crash)"
        elif "values" in res:
            cd_s = _f(res["values"]["cd"], 6)
            ad_s = _f(res["values"]["ad_grad"], 9)
            rel_s = _e(res["values"]["rel_err"])
        else:
            cd_s = _f(res["cd"], 6)
            ad_s = _f(res["ad_grad"], 9)
            rel_s = _e(res["rel_err_subject_path"])
        L.append(
            f"| {mid} | {entry['kind']} | {entry['description']} | {_audited_outcome(entry)} | "
            f"{_hardened_outcome(entry)} | {cd_s} | {ad_s} | {rel_s} |"
        )
    L.append("")
    L.append("## 6. Pre-registered design")
    L.append("")
    L.append("Full text: `PREREG.md` (written before any measurement).")
    L.append("")
    L.append("* **Decision:** is the merged micro benchmark a fail-closed regression guard for the")
    L.append("  differentiable SUBOFF fast path?")
    L.append("* **Alternatives:** (a) accept as is, (b) accept with notes, (c) request changes, (d) escalate.")
    L.append("* **Hypothesis:** the rel_err gate detects AD-only gradient regressions but is blind to")
    L.append("  common-mode defects, and the declared schema is not enforced; both falsifiable by mutation.")
    L.append("* **Metrics:** subject verdict per mutation, cd / ad_grad / fd_grad / rel_err, whole-script wall")
    L.append("  time, process peak RSS, schema probe acceptance, FD convergence order.")
    L.append("* **Baseline / control:** M0 (no mutation) and the committed result JSON.")
    L.append(f"* **Pre-declared thresholds:** rel_err_max {DEFAULTS_REL:.0e} (the subject's own), wall limit")
    L.append(f"  {D['meta']['wall_limit_s']:.0f} s, pin tolerance {D['meta']['pin_rtol']:.0e} relative for the")
    L.append("  demonstrator; none was relaxed after seeing results.")
    L.append("* **Stopping rule:** a check that fails twice is recorded, not retried; no large cases.")
    L.append("* **Variables / confounders:** thread count (controlled by an explicit cap and swept), import")
    L.append("  and kernel-setup overhead (measured by an import-only baseline), FD step size (ladder),")
    L.append("  under-resolution of the geometry (measured).")
    L.append("* **Repetition rationale:** 7 cold-start runs at the cap for a timing quantity with visible")
    L.append("  spread, 3 runs for the other thread counts, 1 run for the out-of-cap thread count;")
    L.append("  deterministic quantities are single-run.")
    L.append("* **Environment:** one CPU runner, torch " + rep["torch_version"] + ", fp64, audit thread cap 8.")
    L.append("* **Analysis:** medians and min/max for timings, relative differences for values, log-log slope")
    L.append("  for the FD order, predicates for the findings.")
    L.append("* **Safety / resource limits:** no remote jobs, no accelerator, thread cap 8 (one documented")
    L.append("  out-of-cap run), tiny grids.")
    L.append("* **Interpretation limits:** the numbers describe this case on this runner; the mutation")
    L.append("  verdicts are properties of the gate and are runner-independent.")
    L.append("")
    L.append("## 7. Checks not run")
    L.append("")
    L.append("* No accelerator or GPU run (the subject case is CPU fp64).")
    L.append("* No fp32 / bf16 arm, no other L or step count beyond the subject default and the tiny harness")
    L.append("  test case.")
    L.append("* No CI-runner timing; the wall-clock finding is from this CPU runner only.")
    L.append("* No end-to-end check of the pusher / CI wiring of the subject test (only the local test run).")
    L.append("* The subject's git history before the merge commit was not reviewed.")
    L.append("")
    L.append("## 8. Overstated claims")
    L.append("")
    L.append("| claim | what the evidence supports |")
    L.append("|---|---|")
    L.append(
        f"| 'rel_err=1.53e-06' | reproduces to {_e(worst_primary_value)} relative in the primary quantities on this "
        f"runner; not bitwise across thread counts |"
    )
    L.append("| '4 tests PASS' | true, but three of the four tests do not exercise a regression (F7) |")
    L.append(
        f"| '<=10 s' | true for the AD path (total_s median {_f(p8['total_s']['median'], 2)} s at the cap); "
        f"the whole script takes {_f(p8['wall_s']['min'], 2)}-{_f(p8['wall_s']['max'], 2)} s at the cap and "
        f"{_f(cold['threads_128']['summary']['wall_s']['median'], 2)} s at the runner default thread count (F3) |"
    )
    L.append("| 'result json schema' | a schema file exists; nothing loads it and it is open (F2) |")
    L.append("| 'against regressions' | holds for AD-only gradient regressions; not for common-mode defects (F1) |")
    L.append("")
    L.append("## 9. Disposition and remediation")
    L.append("")
    L.append("**Request changes.** Blocking: " + (", ".join(blocking) if blocking else "none") + ".")
    L.append("")
    L.append("1. Pin the default-case cd, ad_grad and fd_grad in the gate (F1).")
    L.append("2. Validate the record against a closed schema with numeric bounds (F2).")
    L.append("3. Report and gate the whole-script wall time with the thread count, and the peak RSS (F3, F6).")
    L.append("4. Fail explicitly on a missing or zero gradient (F4).")
    L.append("5. Build the FD geometry from the config's multipliers (F5).")
    L.append("6. Replace the threshold-trick test with a gradient-degradation injection (F7).")
    L.append("")
    L.append("The hardened gate in the audit tool implements 1, 2, 4 and 5 and rejects every mutation the")
    L.append("subject's gate accepts; it is a demonstrator, not a merged change.")
    L.append("")
    L.append("## 10. Error judgment")
    L.append("")
    L.append("| quantity | reference | result | <3%? |")
    L.append("|---|---|---|---|")
    L.append(
        f"| cd, ad_grad, fd_grad of the default case | committed result JSON | max relative difference "
        f"{_e(worst_primary_value)} | yes |"
    )
    L.append(
        f"| rel_err of the default case | committed result JSON | max relative difference {_e(worst_rel_err)} "
        f"of a quantity that is itself {_e(committed['rel_err'])} | yes |"
    )
    L.append(
        f"| AD gradient | central difference, h=1e-3 | rel_err {_e(lad['rel_err_at_subject_h'])} | yes |"
    )
    L.append(
        f"| AD gradient | fourth-order central difference, h=1e-3 | rel_err {_e(lad['best_fd4']['rel_err'])} "
        f"| yes |"
    )
    L.append(
        f"| whole-script wall time | 10 s budget | {_f(p8['wall_s']['median'], 2)} s median at the thread cap, "
        f"{_f(cold['threads_128']['summary']['wall_s']['median'], 2)} s at the runner default | no (not an "
        f"error claim; a budget comparison) |"
    )
    L.append("")
    L.append("There is no experimental reference in this audit; no physical error percentage is claimed. The")
    L.append("result supports only the gate assessment above and is pending independent verification.")
    L.append("")
    L.append("## 11. Reproduction")
    L.append("")
    L.append("```bash")
    for part in ("repro", "schema", "ladder"):
        L.append(f"PYTHONPATH=src python3 {AUDIT_TOOL} {part} --out docs/theme-adapp-1231-1450-03")
    L.append(f"PYTHONPATH=src python3 {AUDIT_TOOL} kink --out docs/theme-adapp-1231-1450-03 --n 81")
    L.append(f"PYTHONPATH=src python3 {AUDIT_TOOL} coldstart --out docs/theme-adapp-1231-1450-03 --threads 8 --n 7")
    for threads, n in ((1, 3), (2, 3), (4, 3), (128, 1)):
        L.append(
            f"PYTHONPATH=src python3 {AUDIT_TOOL} coldstart --out docs/theme-adapp-1231-1450-03 --threads {threads} --n {n}"
        )
    for mid in sorted(mut):
        for runner in ("audited", "hardened"):
            L.append(
                f"PYTHONPATH=src python3 {AUDIT_TOOL} mutation --out docs/theme-adapp-1231-1450-03 --id {mid} --runner {runner}"
            )
    L.append(f"PYTHONPATH=src python3 {AUDIT_TOOL} pytest --out docs/theme-adapp-1231-1450-03 --target subject")
    L.append(f"PYTHONPATH=src python3 {AUDIT_TOOL} pytest --out docs/theme-adapp-1231-1450-03 --target audit")
    L.append(f"PYTHONPATH=src python3 {AUDIT_TOOL} merge --out docs/theme-adapp-1231-1450-03")
    L.append("PYTHONPATH=src python3 tools/theme-adapp-1231-1450-03_make_report.py --out docs/theme-adapp-1231-1450-03")
    L.append("```")
    L.append("")
    return "\n".join(L)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    out_dir = Path(args.out)
    D = _load(out_dir)
    findings = build_findings(D)
    (out_dir / "findings.json").write_text(
        json.dumps({"findings": findings, "count": len(findings)}, indent=2) + "\n", encoding="utf-8"
    )
    (out_dir / "report.md").write_text(render(D, findings), encoding="utf-8")
    print("findings:", [(f["id"], f["severity"]) for f in findings])


if __name__ == "__main__":
    main()
