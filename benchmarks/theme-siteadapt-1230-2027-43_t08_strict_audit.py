"""One-click residual audit for the T08 witnessed-GEMM evidence contract."""

from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
import json
import subprocess
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
BENCHMARKS = ROOT / "benchmarks"
TASK_KEY = "theme-siteadapt-1230-2027-43"
DEFAULT_OUT = Path("docs") / TASK_KEY / "evidence.json"
DEFAULT_REPORT = Path("docs") / TASK_KEY / "REPORT.md"
MUTATION_NAMES = (
    "empty_results",
    "omit_6_of_7",
    "duplicate_label",
    "witness_false",
    "missing_metadata",
    "nan_tolerance",
    "inconsistent_throughput",
)


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _baseline(rows: list[dict]) -> dict[str, float]:
    return {row["label"]: row["throughput_gflops"] for row in rows}


def _mutate(name: str, rows: list[dict]) -> tuple[list[dict], float]:
    if name == "empty_results":
        return [], 40.0
    if name == "omit_6_of_7":
        return copy.deepcopy(rows[:1]), 40.0
    if name == "duplicate_label":
        return copy.deepcopy(rows + [rows[0]]), 40.0
    if name == "witness_false":
        changed = copy.deepcopy(rows)
        changed[0]["witness_ok"] = False
        return changed, 40.0
    if name == "missing_metadata":
        changed = copy.deepcopy(rows)
        del changed[0]["witnessed_iterations"]
        return changed, 40.0
    if name == "nan_tolerance":
        return copy.deepcopy(rows), float("nan")
    if name == "inconsistent_throughput":
        changed = copy.deepcopy(rows)
        changed[0]["throughput_gflops"] *= 100.0
        return changed, 40.0
    raise AssertionError(name)


def _run_stateful_probe(old_witness, strict_witness) -> dict:
    real_matmul = torch.matmul
    calls = 0

    def stateful_matmul(A, B):
        nonlocal calls
        calls += 1
        if calls == 11:  # probe plus ten timed calls; only the final timed call is real
            return real_matmul(A, B)
        return torch.zeros((A.shape[0], B.shape[1]), dtype=A.dtype)

    torch.matmul = stateful_matmul
    try:
        old_row = old_witness.witnessed_gemm(
            8,
            8,
            8,
            torch.float64,
            "stateful",
            target_s=0.01,
            min_iterations=10,
            max_iterations=10,
            warmup=0,
        )
        calls = 0
        strict_row = strict_witness.strict_witnessed_gemm(
            8,
            8,
            8,
            torch.float64,
            "stateful",
            target_s=0.01,
            min_iterations=10,
            max_iterations=10,
            warmup=0,
        )
    finally:
        torch.matmul = real_matmul
    return {
        "fault": "only_final_timed_iteration_computes_real_product",
        "old_last_iteration_witness_ok": old_row["witness_ok"],
        "old_throughput_gflops": old_row["throughput_gflops"],
        "strict_probe_witness_ok": strict_row["probe_witness_ok"],
        "strict_witnessed_iterations": strict_row["witnessed_iterations"],
        "strict_failed_iteration_count": strict_row["failed_iteration_count"],
        "strict_all_iterations_witness_ok": strict_row["all_iterations_witness_ok"],
        "strict_witness_ok": strict_row["witness_ok"],
        "strict_throughput_gflops": strict_row["throughput_gflops"],
    }


def run_audit() -> dict:
    old_gate_test = _load(
        "t08_old_witness_gate",
        ROOT / "tests" / "test_theme-siteadapt-1230-1858-78_t08_witness_gate.py",
    )
    strict_witness = _load(
        "t08_strict_witness",
        BENCHMARKS / f"{TASK_KEY}_t08_strict_witness.py",
    )
    strict_gate = _load(
        "t08_strict_gate",
        BENCHMARKS / f"{TASK_KEY}_t08_strict_gate.py",
    )

    control_rows: list[dict] = []
    for seed in (strict_witness.DEFAULT_SEED, strict_witness.DEFAULT_SEED + 1):
        control_rows.extend(
            strict_witness.run_benchmarks(
                seed=seed,
                target_s=0.005,
                runs=1,
                min_iterations=3,
                max_iterations=3,
                warmup=0,
            )
        )
    baseline = _baseline(control_rows[:7])

    mutations: list[dict] = []
    for name in MUTATION_NAMES:
        results, tolerance = _mutate(name, control_rows[:7])
        old_verdict = old_gate_test.gate(results, baseline, tolerance_pct=tolerance)
        try:
            strict_gate.strict_gate(results, baseline, tolerance_pct=tolerance)
        except ValueError as exc:
            strict_rejected = True
            strict_error = str(exc)
        else:
            strict_rejected = False
            strict_error = ""
        mutations.append(
            {
                "name": name,
                "old_gate_ok": old_verdict["ok"],
                "strict_gate_rejected": strict_rejected,
                "strict_error": strict_error,
            }
        )

    stateful = _run_stateful_probe(old_gate_test.witness_bench, strict_witness)
    slowed = copy.deepcopy(control_rows[:7])
    for row in slowed:
        row["elapsed_s"] *= 2.0
        row["throughput_gflops"] /= 2.0
    regression = strict_gate.strict_gate(slowed, baseline)

    max_error = max(row["max_relative_l2_error"] for row in control_rows)
    source_paths = {
        "old_gate": ROOT / "tests" / "test_theme-siteadapt-1230-1858-78_t08_witness_gate.py",
        "old_witness": BENCHMARKS / "theme-siteadapt-1230-1858-78_t08_witness_micro.py",
        "strict_witness": BENCHMARKS / f"{TASK_KEY}_t08_strict_witness.py",
        "strict_gate": BENCHMARKS / f"{TASK_KEY}_t08_strict_gate.py",
        "audit": Path(__file__).resolve(),
    }
    git_sha = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    evidence = {
        "schema_version": "tensorlbm.siteadapt.t08.strict_witness_audit.v1",
        "kind": "t08_residual_witness_audit",
        "task_key": TASK_KEY,
        "git_sha": git_sha,
        "source_sha256": {name: _sha256(path) for name, path in source_paths.items()},
        "environment": strict_witness._environment(),
        "predeclared": {
            "mutation_names": list(MUTATION_NAMES),
            "expected_old_gate_false_accepts": 7,
            "expected_strict_gate_rejections": 7,
            "expected_stateful_old_accepts": 1,
            "expected_stateful_strict_rejects": 1,
            "expected_real_control_rows": 14,
            "expected_real_control_witness_ok": 14,
            "expected_50pct_regressions": 7,
        },
        "results": {
            "old_gate_false_accepts": sum(item["old_gate_ok"] for item in mutations),
            "strict_gate_rejections": sum(item["strict_gate_rejected"] for item in mutations),
            "stateful_old_accepts": int(stateful["old_last_iteration_witness_ok"]),
            "stateful_strict_rejects": int(not stateful["strict_witness_ok"]),
            "real_control_rows": len(control_rows),
            "real_control_witness_ok": sum(row["witness_ok"] for row in control_rows),
            "regressions_at_50pct_drop": len(regression["regressions"]),
            "max_relative_l2_error": max_error,
            "max_relative_l2_error_below_3_percent": max_error < 0.03,
        },
        "mutations": mutations,
        "stateful_kernel": stateful,
        "control_rows": control_rows,
        "regression_50pct": regression,
        "reference_qualification": {
            "numerical_reference": "independent torch.einsum with float64 inputs and accumulation",
            "physical_reference": "not applicable; this is an infrastructure evidence-integrity audit",
            "engineering_acceptance": "pending independent verification",
        },
        "limitations": [
            "Throughput is hardware-specific and is not an engineering performance claim.",
            "The audit proves evidence-contract behavior, not SUBOFF physical accuracy.",
            "The stateful fault is an authorized counterexample injected only in this audit process.",
        ],
    }
    return evidence


def expected_ok(evidence: dict) -> bool:
    results = evidence["results"]
    return (
        results["old_gate_false_accepts"] == 7
        and results["strict_gate_rejections"] == 7
        and results["stateful_old_accepts"] == 1
        and results["stateful_strict_rejects"] == 1
        and results["real_control_rows"] == 14
        and results["real_control_witness_ok"] == 14
        and results["regressions_at_50pct_drop"] == 7
        and results["max_relative_l2_error_below_3_percent"] is True
    )


def _render_report(evidence: dict) -> str:
    results = evidence["results"]
    mutation_rows = "\n".join(
        f"| {item['name']} | {item['old_gate_ok']} | {item['strict_gate_rejected']} |"
        for item in evidence["mutations"]
    )
    control_rows = "\n".join(
        "| {label} | {seed} | {iterations} | {witnessed_iterations} | {max_relative_l2_error:.3e} | "
        "{witness_tolerance:.3e} | {throughput_gflops:.6f} |".format(**row)
        for row in evidence["control_rows"]
    )
    stateful = evidence["stateful_kernel"]
    return f"""# T08 residual witness audit — implementation complete, pending independent verification

## 1. Case and contract

The T08 GEMM microbenchmark protects the throughput evidence used by the SUBOFF production fast path. The audited parent gate compared throughput but did not require the full baseline label set, did not enforce witness metadata, and accepted a non-finite tolerance. The parent benchmark witnessed only the final timed iteration. A state-dependent kernel could therefore skip earlier timed products and still pass.

The seven labels are FP64 at 64/128/256 cubic shapes, BF16 at 64/128, and FP16 at 64/128. The strict contract requires exact label coverage, unique rows, a successful probe, a successful independent reference check for every timed iteration, and throughput recomputed from shape, iteration count, and elapsed time.

## 2. Method

Each timed iteration draws fresh seeded inputs, times only `torch.matmul`, and then compares the output with an independent float64 `torch.einsum` reference using relative L2 error. Input generation and reference evaluation are outside the timed region. The strict gate validates schema, types, finite values, label completeness, witness completeness, and workload/throughput consistency before applying the predeclared 40% regression tolerance.

The audit injects seven predeclared gate mutations and one state-dependent kernel fault. It also runs the real kernel on seven labels with two seeds and injects a consistent 50% slowdown by doubling recorded elapsed time and halving throughput.

## 3. Results

| Predeclared mutation | Old gate ok | Strict gate rejected |
|---|---:|---:|
{mutation_rows}

Summary: old gate false accepts **{results['old_gate_false_accepts']}/7**; strict gate rejects **{results['strict_gate_rejections']}/7**. The state-dependent kernel is accepted by the old last-iteration witness (**{results['stateful_old_accepts']}/1**) and rejected by the strict per-iteration witness (**{results['stateful_strict_rejects']}/1**). In that fault, the strict runner records {stateful['strict_witnessed_iterations']} witnessed timed iteration and {stateful['strict_failed_iteration_count']} failed timed iterations.

Real-kernel controls: **{results['real_control_witness_ok']}/{results['real_control_rows']}** rows pass every-iteration witness. A consistent 50% slowdown produces **{results['regressions_at_50pct_drop']}/7** regressions.

| Label | Seed | Iterations | Witnessed | Max rel L2 | Tolerance | GFLOPS |
|---|---:|---:|---:|---:|---:|---:|
{control_rows}

## 4. Figure

The platform report embeds a bar chart generated from `evidence.json`: old-gate false accepts versus strict-gate rejections for the seven mutations, plus the stateful-kernel old/new witness outcome. The chart is a visualization of the JSON counts, not an independent data source.

## 5. Notes and limitations

- Throughput is hardware-specific; no cross-hardware speedup is claimed.
- The independent numerical reference is float64 einsum. No physical experiment is used, so SUBOFF drag error is not evaluated here.
- The audit demonstrates evidence-integrity behavior only. It does not establish engineering availability or replace professional review.
- The stateful fault is an authorized in-process counterexample and is never enabled in production code.

## 6. Error judgment

The maximum real-control relative L2 error against the independent float64 reference is **{results['max_relative_l2_error']:.3e}**, which is **<3%: {results['max_relative_l2_error_below_3_percent']}**. This is a numerical witness error, not a SUBOFF physical-error bound. Physical error versus experiment is not applicable because this task audits infrastructure evidence rather than a flow solution.

Disposition: **implementation complete, pending independent verification**. No predeclared threshold was relaxed.
"""


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Audit T08 witness completeness and per-iteration binding")
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    parser.add_argument("--report", default=str(DEFAULT_REPORT))
    parser.add_argument("--check", action="store_true", help="validate an existing evidence JSON only")
    args = parser.parse_args(argv)

    out_path = Path(args.out)
    if args.check:
        evidence = json.loads(out_path.read_text(encoding="utf-8"))
    else:
        evidence = run_audit()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(evidence, indent=2), encoding="utf-8")
        report_path = Path(args.report)
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(_render_report(evidence), encoding="utf-8")

    ok = expected_ok(evidence)
    results = evidence["results"]
    print(
        "T08 strict witness audit: "
        f"old_false_accepts={results['old_gate_false_accepts']}/7, "
        f"strict_rejects={results['strict_gate_rejections']}/7, "
        f"stateful_old={results['stateful_old_accepts']}/1, "
        f"stateful_strict_reject={results['stateful_strict_rejects']}/1, "
        f"controls={results['real_control_witness_ok']}/{results['real_control_rows']}, "
        f"50pct_regressions={results['regressions_at_50pct_drop']}/7, "
        f"max_rel_l2={results['max_relative_l2_error']:.3e}"
    )
    return 0 if ok else 2


if __name__ == "__main__":
    raise SystemExit(main())
