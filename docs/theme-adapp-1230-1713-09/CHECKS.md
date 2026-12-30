# X218 checks and review record

## Scope and independence

Reviewed commit: `4fba527f5` (audit implementation and tests). Evidence source commit is recorded in `evidence.json` and is bound to Git blobs for the probe, numerical primitives, preceding gate, and this audit module. The executor implemented and ran the audit; no separate reviewer or cross-model reproduction was available. The per-rank tau check is separately written but shares the repository collision/streaming primitives, so it is not a clean-room solver.

## Commands and results

| command | exit code | result |
|---|---:|---|
| `PYTHONPATH=$PWD/src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python3 -m tensorlbm.theme_adapp_1230_1713_09_periodic_ad_residual_audit --check --output docs/theme-adapp-1230-1713-09/evidence.json --report docs/theme-adapp-1230-1713-09/REPORT.md --work-dir <work>` | 0 | 4/4 controls accepted; 16/16 preceding-gate false accepts; 16/16 cumulative rejections; max recomputation error 0.0 |
| `PYTHONPATH=$PWD/src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python3 -m pytest -q tests/test_theme_adapp_1230_1713_09_periodic_ad_residual_audit.py` | 0 | 63 passed, 1 warning in 57.92 s |
| `PYTHONPATH=$PWD/src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python3 -m pytest -q tests/test_theme_adapp_1230_0009_37_periodic_distributed.py` | 0 | 10 passed, 1 warning in 10.10 s |
| `PYTHONPATH=$PWD/src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python3 -m pytest -q tests/test_theme_adapp_1230_1249_79_periodic_ad_evidence.py` | 1 | 45 passed, 6 failed; all six failures are `subject_source_changed` / `bundle_subject_manifest_mismatch` from the pre-existing archived fixture whose source hashes are stale on current main. No preceding-gate source or test file was modified. |

Raw logs: `pytest.txt`, `pytest_probe.txt`, and `pytest_legacy.txt`.

## Severity-ranked findings

1. **High, confirmed:** compensated per-rank tau-gradient changes pass the preceding gate because only the rank sum is checked. The cumulative gate recomputes every rank contribution with a per-cell-tau adjoint; the largest canonical error is `4.062722380737682e-15`.
2. **High, confirmed:** rank halo counters, boolean/integer identifiers, extra rank keys, runtime environment, command, and recomputation metadata are not fully bound by the preceding case gate.
3. **High, confirmed:** duplicated/swapped legal controls and forged legal results/findings pass the preceding bundle gate.
4. **Medium, confirmed:** a nonexistent 40-hex source commit passes the preceding bundle gate unless commit blobs are checked.

## Checks not run

Multi-node rendezvous, large grids, long rollouts, performance scaling, nonperiodic boundaries, and physical drag accuracy are `not_run`, not passed.

## Overstated claims and disposition

No engineering-availability or physical drag-accuracy claim is made. The physical `<3%` judgement is not applicable to this evidence-contract audit. Disposition: **implementation complete, pending independent verification**.
