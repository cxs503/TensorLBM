DONE — implementation complete, pending independent verification — SRES gate rejects 12/12 malformed records

# SRES evidence contract for the single-node SUBOFF benchmark

## 1. Case and contract
The single-node benchmark harness wraps the production SUBOFF fast solver and turns its final `SRES` record into throughput, CPU-accounting and repeat-summary evidence. A malformed, stale or non-finite record must not be counted as a successful benchmark repeat. The real smoke case uses `L=20`, `P=1`, `steps=2`, `warm=0`, `log_every=1`, `init=rest`; the solver reports grid `42 x 42 x 120` and `211680` cells. This is an infrastructure contract case, not a resistance-accuracy calculation.

## 2. Method
A real solver stdout record is captured once. Twelve predeclared mutations are applied to that raw record: duplicate `SRES`, missing `SDONE`, non-object payload, duplicate JSON key, missing required field, non-finite metric, `finite=false`, step-count mismatch, rank-count mismatch, trailing output after `SDONE`, solver-error record and tag mismatch. The repaired parser requires exactly one JSON object, a final `SDONE`, unique keys, finite typed fields, a consistent grid, `finite=true`, no solver error and equality with the requested configuration. The harness exit code is now zero only when every repeat succeeds and all repeats are finite.

## 3. Results
| Mutation class | Before | After |
|---|---:|---:|
| `duplicate_sres` | accepted | rejected |
| `missing_sdone` | accepted | rejected |
| `non_object_payload` | accepted | rejected |
| `duplicate_json_key` | accepted | rejected |
| `missing_required_field` | accepted | rejected |
| `nonfinite_metric` | accepted | rejected |
| `finite_false` | accepted | rejected |
| `config_mismatch_steps` | accepted | rejected |
| `config_mismatch_rank_count` | accepted | rejected |
| `trailing_after_sdone` | accepted | rejected |
| `solver_error_record` | accepted | rejected |
| `config_mismatch_tag` | accepted | rejected |

Summary: before `12/12` accepted; after `0/12` accepted and `12/12` rejected. The unmodified real harness smoke remained successful with all nine checks true.

| Test group | Tests | Failures | Errors | Skipped | Wall time (s) |
|---|---:|---:|---:|---:|---:|
| `new` | 31 | 0 | 0 | 0 | 0.408 |
| `node_smoke` | 5 | 0 | 0 | 0 | 23.079 |
| `solver` | 6 | 0 | 0 | 0 | 51.901 |

Total: `42` tests, `0` failures, `0` errors, `0` skipped.

## 4. Figures
No field plot is included: this task changes a backend evidence gate and does not compute a physical field. The relevant artifacts are the raw before/after JSON records and the mutation table above.

## 5. Commands and reproducibility
```text
python3 tools/theme-siteadapt-1230-0222-98_sres_contract.py --phase before --out docs/evidence/siteadapt/theme-siteadapt-1230-0222-98_sres_contract_before.json --check
# exit 0; accepted=12, rejected=0
python3 tools/theme-siteadapt-1230-0222-98_sres_contract.py --phase after --out docs/evidence/siteadapt/theme-siteadapt-1230-0222-98_sres_contract_after.json --check
# exit 0; accepted=0, rejected=12
PYTHONPATH=$PWD/src pytest -q tests/test_theme_siteadapt_1230_0222_98_sres_contract.py --junitxml=docs/theme-siteadapt-1230-0222-98/pytest_new.xml
# exit 0; 31 passed
PYTHONPATH=$PWD/src pytest -q tests/test_suboff_fast_cpu_node_smoke.py --junitxml=docs/theme-siteadapt-1230-0222-98/pytest_node_smoke.xml
# exit 0; 5 passed
PYTHONPATH=$PWD/src pytest -q tests/test_suboff_fast_cpu.py --junitxml=docs/theme-siteadapt-1230-0222-98/pytest_solver.xml
# exit 0; 6 passed
```
The JUnit records were parsed programmatically into `pytest_summary.json`; the intermediate XML files are not retained.

## 6. Notes, limits and error judgment
- The gate is intentionally strict about the solver protocol: progress lines may precede `SRES`, but exactly one `SRES` object and a final `SDONE` are required.
- Negative force tails remain valid; only non-finite force values are rejected.
- No remote performance measurement was made. This change does not claim a throughput improvement and does not alter the physical `C_T` result.
- Reference qualification: the acceptance reference is the predeclared malformed-output contract plus a real solver baseline, not experimental resistance data. Therefore a `<3%` physical-error answer is not applicable; the relevant result is `12/12` mutation rejection with the real baseline still accepted.
- Engineering availability is not self-certified. Independent verification remains pending.

## Source identities
- solver SHA-256: `c79f7579b185927f975511ab0d21b2545e9b505e143cb5a020c79b9bcc171dd5`
- harness SHA-256: `0504f2823557f2d8737adfefc0e72073c4da96a6f1150384c66fccc14870611c`
