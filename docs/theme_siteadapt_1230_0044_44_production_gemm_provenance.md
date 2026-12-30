# Production GEMM actual-backend provenance audit

**Task key:** `theme-siteadapt-1230-0044-44`
**Verdict:** `PASS` — pending independent review.

## 1. Problem and acceptance contract

The SUBOFF production fast paths now route their collision products through the common GEMM dispatcher. The existing summary field `gemm_backend` records the requested `TENSORLBM_GEMM_MM` value, not the backend that actually executed. Because the optional small-K kernel is allowed to fall back to torch, a run can report `smallk` while making zero native kernel calls.

This audit instruments fresh spawned workers at two boundaries: the Python dispatcher and the native small-K entry point. It covers the single-node CPU path and the two-worker distributed driver at `L=20.0`, `3` measured steps plus `1` warm-up step. The predeclared acceptance threshold is `1.0e-12` for final-state and force-history relative differences.

## 2. Method

1. Run `cpu/dist × torch/smallk` with identical geometry, initial field, thread count, and step count.
2. Wrap the worker without changing solver code; capture the final population field and force history immediately before the result is queued.
3. Count dispatcher calls, native kernel calls, native returns, per-worker coverage, and native GEMM shapes.
4. Compare each `smallk` arm with its matching `torch` arm.
5. Run a negative control with the optional kernel disabled and test whether the strict evidence gate rejects the resulting false `smallk` provenance.
6. Apply 19 predeclared evidence mutations and require every one to fail closed.

The relative-error definition is `max(abs(actual-reference))/max(1e-30,max(abs(reference)))`.

## 3. Configuration

| Item | Value |
|---|---:|
| `L` | 20.0 |
| measured steps | 3 |
| warm-up steps | 1 |
| threads per worker | 2 |
| CPU workers | 1 |
| distributed workers | 2 |
| initial field | uniform |
| relative tolerance | 1.0e-12 |
| Python | 3.11.6 |
| NumPy | 2.4.6 |
| PyTorch | 2.7.1 |

## 4. Results

| Arm | Requested | Actual | Workers | Dispatcher calls | Native calls | Fallback calls | Final max rel | Force max rel |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| cpu_torch | torch | torch | 1 | 0 | 0 | 0 | 0.000e+00 | 0.000e+00 |
| cpu_smallk | smallk | smallk+torch | 1 | 8 | 4 | 4 | 0.000e+00 | 0.000e+00 |
| dist_torch | torch | torch | 2 | 0 | 0 | 0 | 0.000e+00 | 0.000e+00 |
| dist_smallk | smallk | smallk+torch | 2 | 16 | 8 | 8 | 0.000e+00 | 0.000e+00 |

### 4.1 Native dispatch is mixed, not pure small-K

In both production solvers, the `P @ f` product falls back to torch while the packed `M @ [f; rho; J; K]` product enters the native kernel. The reason is the kernel's storage-alias guard: `rhoJ` and `f2` are views of the same population buffer, whereas `fpost` is separate. The raw events show the `(4, 19)` dispatch returning `False` and the `(19, 29)` dispatch returning `True` on every measured step.

### 4.2 Disabled-kernel negative control reproduces false provenance

The negative control requests `smallk` and the production summary reports `gemm_backend='smallk'`. The dispatcher is entered 8 times, but the native entry point is called 0 times. The strict gate therefore records `torch_fallback` and rejects the backend claim with:

> requested smallk but no native kernel launch was observed

### 4.3 Force history used for the comparison

| Arm | Step | fx | fy | fz |
|---|---:|---:|---:|---:|
| cpu_torch | 1 | 4.3435292243957520e+00 | -4.7683715820312500e-07 | 0.0000000000000000e+00 |
| cpu_torch | 2 | 4.2099256515502930e+00 | -9.5367431640625000e-07 | 0.0000000000000000e+00 |
| cpu_torch | 3 | 2.5758247375488281e+00 | 9.5367431640625000e-07 | 0.0000000000000000e+00 |
| dist_torch | 1 | 4.3435273170471191e+00 | -1.4305114746093750e-06 | 0.0000000000000000e+00 |
| dist_torch | 2 | 4.2099256515502930e+00 | 4.7683715820312500e-07 | 0.0000000000000000e+00 |
| dist_torch | 3 | 2.5758247375488281e+00 | 4.7683715820312500e-07 | -1.9073486328125000e-06 |

## 5. Verification

- Experiment command exited 0 and wrote `theme_siteadapt_1230_0044_44_production_gemm_provenance_evidence.json`.
- Strict check: `PYTHONPATH=src python3 tools/theme_siteadapt_1230_0044_44_production_gemm_provenance.py --check` → `PASS`, 19/19 mutations rejected.
- Pytest: `28/28` passed, 0 failures, 0 errors, 0 skipped, 1 warning; exit code 0.
- Regression with the existing T16 production-path suite: `36/36` passed, 0 failures, 0 errors, 0 skipped; exit code 0.
- Every added file passed the strict site-content scan with `[]`.
- Evidence provenance binds source commit, tool hash, four subject-file hashes, and run id `74046238c3fa9b4b`.

## 6. Error judgment and limitations

- Final-state relative error: CPU `0.000e+00`, distributed `0.000e+00`.
- Force-history relative error: CPU `0.000e+00`, distributed `0.000e+00`.
- Both are below `1.0e-12` and therefore below 3%.
- The matching backend arms are bitwise identical in this micro case.
- This is a short provenance and numerical audit, not a performance claim or a long-run stability result.
- The optional kernel must be available for the positive `smallk` arms; the disabled arm is the explicit negative control.
- No field-cloud figure is included because the deliverable is a dispatch/evidence audit rather than a flow-field validation; the force-history table is the relevant comparison curve in tabular form.

## 7. Reproduction

```bash
PYTHONPATH=src python3 tools/theme_siteadapt_1230_0044_44_production_gemm_provenance.py --out docs/theme_siteadapt_1230_0044_44_production_gemm_provenance_evidence.json
PYTHONPATH=src python3 tools/theme_siteadapt_1230_0044_44_production_gemm_provenance.py --check
PYTHONPATH=src python3 -m pytest tests/test_theme_siteadapt_1230_0044_44_production_gemm_provenance.py -q
```
