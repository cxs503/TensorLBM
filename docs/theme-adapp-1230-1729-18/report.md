# Hard-mask layout contract repair — implementation complete, pending independent verification

## 1. Case and contract

The differentiable GEMM step is used by the SUBOFF shape-optimization AD chain. A hard solid is geometry metadata and must be a dense, strided boolean tensor with exactly the population spatial shape on the same device. Invalid metadata must fail closed with `ValueError` before collision; a low-level `RuntimeError` breaks callers that classify input-contract failures.

| item | value |
|---|---|
| population shape | `19×4×4×4` |
| population dtype | `float64` |
| `tau` | `0.8` |
| invalid controls | sparse COO bool, sparse CSR bool, nested bool |
| valid control | strided bool mask with interior and boundary solids |
| numerical control | equivalent fluid-weight tensor |

## 2. Method

A deterministic probe recorded the natural exception and repeated each invalid call with `_collide_step` replaced by a sentinel. The baseline was captured before editing the validator. The repair adds one guard requiring `mask.layout == torch.strided` and `not mask.is_nested` before shape inspection. A valid mask was evaluated before and after the repair; SHA256 trees cover forward, probe, VJP with respect to populations and `tau`, and HVP. The mask path was also compared bitwise with the equivalent fluid-weight path.

The predeclared plan is `plan.md`. Baseline source blob: `49d1fb475f4aac76fb869839539fa3ae651ee7f0`. Repaired source SHA256: `5a5b8f3c0b042e13463e955096861f13ee8580057d1b07f096f40375f777bde5`.

## 3. Results

| invalid mask | baseline natural exception | repaired natural exception | repaired collision-guard exception |
|---|---|---|---|
| nested | RuntimeError | ValueError | ValueError |
| sparse_coo | RuntimeError | ValueError | ValueError |
| sparse_csr | RuntimeError | ValueError | ValueError |

- baseline natural `RuntimeError` leaks: **3/3**;
- repaired natural `ValueError` rejections: **3/3**;
- repaired pre-collision `ValueError` rejections: **3/3**;
- repaired natural `RuntimeError` leaks: **0/3**;
- valid-mask hash tree equals baseline: **true**;
- valid mask equals fluid weight bitwise: **true**.

Raw observations are in `baseline.json` and `results.json`; no number in this report is hand-entered from a terminal.

## 4. Figures

No field cloud map or physical-response curve is included. This is an input-contract repair with no physical field result; the decisive evidence is the exception table and bitwise hash equality. A plot would not add evidence about the contract.

## 5. Tests and notes

- final new suite: **27 tests collected**; all 27 are included in the reduced regression run below;
- queued reduced regression suite: **152 passed**, 0 failed, 0 skipped, exit code 0; it covered the new layout tests, the roll-stream mask-contract tests, the existing hard-mask tests, and the GEMM-step suite;
- full post-rebase regression: **183 passed, 1 failed**, exit code 1; the sole failure is an existing roll-stream test that cannot import the optional `einops` dependency on that runner. The failure log is retained in `pytest_full_post_rebase.txt`; all 27 new layout tests passed in that run;
- pre-rebase combined regression: **157 passed**, 0 failed, 0 skipped, exit code 0;
- one-click audit with `--require-fixed`: exit code 0;
- `git diff --check`: exit code 0;
- all new/modified text files: `site_gate=[]`.

A nested tensor reports `layout=torch.strided` in the observed runtime, so the guard must check `is_nested` as well as `layout`. Sparse CSR and nested-tensor constructors emit prototype warnings; these do not affect the observed contract. No existing test assertion or numerical tolerance was changed.

## 6. Error judgment and limits

For the valid control, forward/probe/VJP/HVP differences are exactly zero by bitwise comparison and SHA256 equality, so no percentage error is applicable. The reference qualification is the existing in-repo GEMM implementation and its equivalent fluid-weight path; no experimental SUBOFF reference is used. Therefore no “<3%” engineering-accuracy claim is made. This repair is implementation complete and awaits independent review; it does not establish SUBOFF engineering acceptance.

## 7. Reproduction

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=$PWD/src python3 tools/theme_adapp_1230_1729_18_mask_layout_contract.py --baseline docs/theme-adapp-1230-1729-18/baseline.json --output docs/theme-adapp-1230-1729-18/results.json --require-fixed
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=$PWD/src python3 -m pytest -q tests/test_theme_adapp_1230_1729_18_mask_layout_contract.py tests/test_theme_adapp_1230_1711_05_roll_mask_contract.py tests/test_theme_adapp_1229_2020_70_hard_mask_contract.py tests/test_gemm_step.py
```

The regression commands and logs are recorded in `commands.txt`, `pytest_reduced.txt`, and `pytest_full_post_rebase.txt`; machine-specific path prefixes in warning traces are redacted without changing test counts or outcomes.

## 8. Resource ledger

| job | cores | waited s | wall s | rc | outcome |
|---|---:|---:|---:|---:|---|
| cj17928 | 25 | not reported | not reported | 0 | pre-rebase combined regression, 157 passed |
| cj17932 | 25 | not reported | not reported | 1 | full post-rebase regression, 183 passed / 1 missing-dependency failure |
| cj17933 | 25 | not reported | not reported | 0 | reduced regression, 152 passed |

The compute receipt did not expose queue or job wall fields; pytest-reported wall times are retained in the logs. No remote physical simulation was run.
