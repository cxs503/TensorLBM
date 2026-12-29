# T14 non-pinned retest execution and evidence gate

## 1. Case and scope

This task adds a generic execution/evidence gate for the existing hybrid CPU retest workflow. The physical workload remains the repository's real SUBOFF forward, AD and GEMM items; this change does not alter the solver, the work list, the historical measurements or the benchmark acceptance criteria.

The gate has two sides:

1. `run` executes an injected in-job command without node-selection flags and records generic node class, affinity, timestamps, wall time, return code and output hashes.
2. `check` validates retest metrics and recomputes the three-column ledger from stored primitives. `audit-mutations` proves rejection of predeclared semantic mutations, and `template` emits the contract without result data.

The full-node retest itself is intentionally not run here; it remains a coordinator-owned measurement.

## 2. Method

### 2.1 Execution receipt

`run` uses `subprocess.Popen` directly, captures stdout/stderr to files, hashes both streams and writes `receipt.json` even when the command fails. It rejects node-selection flags before launch. Node class is obtained from the existing generic total-memory classifier; no node name, vendor, account or path is recorded.

### 2.2 Three-column ledger

For every counted round the gate recomputes:

```text
allocated_domain_s      = n_domains * wall_s
busy_domain_s           = sum(item_cpu_s) / cores_per_domain
utilisation             = busy_domain_s / allocated_domain_s
speedup_vs_single_domain= t_serial_list_s / wall_s
effective_efficiency     = speedup_vs_single_domain / n_domains
waste_domain_s          = allocated_domain_s - t_serial_list_s
waste_pct_of_allocated  = 100 * waste_domain_s / allocated_domain_s
waste_domain_s          = idle + interference - baseline_slack
```

Only complete, non-truncated rounds with `n_done == n_items` and `n_not_run == 0` count. The `n_ok` field is reported separately: an executed item that failed its internal check produces a warning, not a silent pass of physics acceptance.

### 2.3 Experimental controls

- Baseline/control: the four archived fast-batch retest metrics files.
- Changed variable: none in the historical data; the gate only reads and recomputes.
- Predeclared tolerances: ratio `1e-3`, domain-seconds `0.15`, waste percent `1e-2`.
- Mutation audit: 20 predeclared single-field or missing-field mutations applied to a deep copy of the real full-scale metrics file.
- Stopping rule: all historical files must pass and every mutation must be rejected; otherwise the command exits non-zero.
- Confounders: node class is a memory-based proxy; the gate does not claim that class alone causes performance differences.

## 3. Results

### 3.1 Historical evidence re-computation

| evidence | counted rounds | max utilisation abs error | max effective-efficiency abs error | max waste-closure abs error (domain-s) | warnings |
|---|---:|---:|---:|---:|---:|
| `docs/evidence/hyb_scale_fastbatch/full_metrics.json` | 2 | 3.617e-05 | 2.720e-05 | 1.000e-01 | 0 |
| `docs/evidence/hyb_scale_fastbatch/medium_metrics.json` | 2 | 4.895e-05 | 3.192e-05 | 1.000e-01 | 0 |
| `docs/evidence/hyb_scale_fastbatch/over_metrics.json` | 1 | 3.902e-05 | 1.929e-05 | 0.000e+00 | 0 |
| `docs/evidence/hyb_scale_fastbatch/small_metrics.json` | 2 | 5.140e-05 | 4.448e-05 | 9.095e-13 | 1 |

All 4 historical files passed with 0 error findings. One warning is retained: the small-scale historical round has one executed item whose internal check failed. This is visible in `historical_check.json` and is not relabelled as a physics pass.

The worst ratio re-computation errors are 5.140e-05 for utilisation and 4.448e-05 for effective efficiency. The worst waste-closure residual is 1.000e-01 domain-s.

### 3.2 Mutation audit

- Baseline passed: `true`
- Mutations detected: 20/20
- All detected: `true`

The audit covers non-zero return code, negative/zero timing, unknown or inconsistent node class, low affinity, empty/truncated/incomplete rounds, invalid item counts, aggregate-count mismatch, tampered utilisation/effective efficiency/waste, broken waste closure, missing required fields and aggregate-mean tampering.

### 3.3 Real LBM container smoke

| quantity | value |
|---|---:|
| grid | `[25, 25, 72]` |
| cells | 45000 |
| steps | 3 |
| finite | `true` |
| final drag `fx_last` | 1.53334140777588 |
| command return code | 0 |
| measured wall time (s) | 4.624050 |
| receipt check passed | `true` |

The smoke executes the real `tensorlbm.suboff_fast_cpu` module at `L=12`, `P=1`, one thread, three steps and one warm-up step. It is an execution smoke, not a accuracy benchmark.

### 3.4 Tests

```text
PYTHONPATH=$PWD/src python3 -m pytest tests/test_theme-siteadapt-1229-1820-70_retest_gate.py -q
rc=0
37 passed, 1 warning in 0.94s

Related existing checks: `29 passed, 1 warning in 0.60s` (exit code 0).
```

## 4. Reproduction

```bash
PYTHONPATH=$PWD/src python3 -m pytest tests/test_theme-siteadapt-1229-1820-70_retest_gate.py -q

python3 tools/theme-siteadapt-1229-1820-70_retest_gate.py check \
  --metrics docs/evidence/hyb_scale_fastbatch/full_metrics.json \
  --metrics docs/evidence/hyb_scale_fastbatch/medium_metrics.json \
  --metrics docs/evidence/hyb_scale_fastbatch/over_metrics.json \
  --metrics docs/evidence/hyb_scale_fastbatch/small_metrics.json \
  --out docs/evidence/theme-siteadapt-1229-1820-70/historical_check.json \
  --md docs/evidence/theme-siteadapt-1229-1820-70/historical_check.md

python3 tools/theme-siteadapt-1229-1820-70_retest_gate.py audit-mutations \
  --metrics docs/evidence/hyb_scale_fastbatch/full_metrics.json \
  --out docs/evidence/theme-siteadapt-1229-1820-70/mutation_audit.json \
  --md docs/evidence/theme-siteadapt-1229-1820-70/mutation_audit.md

PYTHONPATH=$PWD/src python3 tools/theme-siteadapt-1229-1820-70_retest_gate.py run \
  --out-dir docs/evidence/theme-siteadapt-1229-1820-70/lbm_smoke \
  --timeout 90 -- python3 -m tensorlbm.suboff_fast_cpu \
  --L 12 --P 1 --threads 1 --pin none --steps 3 --warm 1 \
  --log-every 1 --init rest --tag t14_smoke
```

## 5. Error judgment and limitations

- Physical accuracy against an experimental or analytical reference: **not applicable**. This is a tooling/evidence task and introduces no new physical result.
- Ledger consistency below 3%: **yes**. The worst ratio error is 5.140e-05, and the worst closure residual is 1.000e-01 domain-s, both inside the predeclared tolerances.
- The gate validates execution completeness and ledger arithmetic; it does not replace physics acceptance. The historical small-scale warning is preserved.
- No remote job was submitted. Queue wait, full-node throughput, multi-node scaling and fast-batch performance were not measured in this task.
- Node class is a total-memory proxy, not a direct bandwidth measurement.
- The author is not an independent reviewer. All reproduction here is author-run; independent review remains pending.

## 6. Disposition

**Pending independent review; not self-approved.** The proposed change is limited to new files, leaves existing tests and historical evidence untouched, and provides machine-checkable evidence for the T14 execution/evidence contract.
