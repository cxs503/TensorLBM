# SUBOFF production fast-path common-GEMM route

## 1. Case and contract

This change connects the two collision matrix products in the production SUBOFF fast path to the shared `gemm_step` dispatcher.  The default `torch` arm must remain bitwise identical to the pre-change baseline; the opt-in `smallk` arm must use the common route without changing the 20-step drag history beyond `1e-10` relative error.

| Parameter | Value |
|---|---:|
| L | 20.0 |
| Grid | [42, 42, 120] |
| Cells | 211680 |
| Processes | 1 |
| Threads | 2 |
| Warm steps | 2 |
| Measured steps | 20 |
| Re | 1000.0 |
| Inlet velocity | 0.06 |
| Tau | 0.5036 |

## 2. Method

`gemm_step._mm_out` resolves the existing `TENSORLBM_GEMM_MM` switch, validates the preallocated output shape, and uses the small-K direct-output entry point when requested and supported.  The default arm calls `torch.mm(..., out=...)` exactly as before.  `suboff_fast_cpu._worker` now sends both `P @ f` and `M @ [f; rho; J; K]` through this helper.  The reproduction script runs both arms in fresh subprocesses and records only derived JSON evidence.

## 3. Results

| Arm | Return code | Backend recorded | ms/step | MLUPS | Finite | Field SHA-256 prefix | C_T SHA-256 prefix |
|---|---:|---|---:|---:|---|---|---|
| torch | 0 | torch | 42.749 | 4.952 | True | `f7cb445e14d7768a` | `c94b4f8392e7eb5a` |
| smallk | 0 | smallk | 24.737 | 8.557 | True | `f7cb445e14d7768a` | `c94b4f8392e7eb5a` |

The post-change default arm matches the pre-change baseline: field SHA-256 equal = `True`, C_T SHA-256 equal = `True`, maximum relative C_T difference = `0.0`.  The smallk arm matches the default arm: field SHA-256 equal = `True`, C_T SHA-256 equal = `True`, maximum relative C_T difference = `0.0`.

Timings are descriptive single-process observations only.  No utilization, effective-efficiency, or waste claim is made because this was not an exclusive-allocation performance experiment.

## 4. Figures

The committed evidence is JSON-only to keep the repository artifact policy.  The API report embeds a C_T comparison curve generated directly from `result.json`.  A physical field cloud is not applicable to this dispatcher-plumbing change; the machine-checkable field digest is the relevant state comparison.

## 5. Verification

- Combined new and existing regression suites: `229 passed`, `0 failed`, `0 skipped`.
- The combined run contains `14` new dispatcher/route tests and `215` existing GEMM, small-K, and SUBOFF fast-path tests.
- Illegal backend probe: production CLI returned `1` and reported `unknown TENSORLBM_GEMM_MM backend`.
- All added or modified repository files passed the strict site-information scan with `[]`.

Reproduce the numerical evidence:

```bash
PYTHONPATH=$PWD/src python3 tools/theme_siteadapt_1229_1722_25_suboff_gemm_route.py \
  --out docs/theme_siteadapt_1229_1722_25/result.json \
  --baseline docs/theme_siteadapt_1229_1722_25/baseline.json \
  --L 20 --steps 20 --warm 2 --threads 2
```

## 6. Error judgment and limitations

| Quantity | Reference | Relative difference | Below 3%? |
|---|---|---:|---|
| Default final field digest | Pre-change baseline | exact SHA-256 match | yes |
| Default C_T history | Pre-change baseline | 0.0 | yes |
| smallk C_T history | Default torch arm | 0.0 | yes |

No experimental drag reference is used, so this report makes no physical-accuracy claim against measurements.  The full production comparison is limited to `L=20`, one process, FP32, and 20 measured steps.  Multi-process scaling and exclusive-allocation performance were not run.  Executor verification is not independent; the result is pending independent review.
