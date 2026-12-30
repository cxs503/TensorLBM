# DONE — AD microbenchmark audit: 16/16 false accepts, strict gate rejects 16/16

## 1. Case introduction

The reviewed artifact is an eight-arm differentiable D3Q19 single-step microbenchmark crossing eager/GEMM, MRT/cumulant collision, and periodic/soft-solid geometry. The fixed case uses an 8×8×8 grid, FP64, `tau=0.9`, MRT `s_e=1.19`, cumulant `omega_even=1.1`, one warmup, five measured repeats, and one thread. The audit asks whether the report validator can accept internally contradictory derivative or timing evidence.

## 2. Method

- Reviewed commit: `24b395fa37eb078a362605ab1b52ab53610d4334`; audit commit: `8a1b45d7c2b04c8e92cf902db5e0a2de0f702b4a`.
- Re-executed the unchanged benchmark and compared deterministic correctness fields with the archived report.
- Added a strict reference gate that recomputes every directional relative error from AD/FD, applies a `1e-12` derivative sensitivity floor, enforces every raw `total = forward + backward` identity, checks the duration lower bound, and parses timezone-aware timestamps.
- Applied 16 predeclared mutations spanning derivative signs/scales, unbound relative errors, zero tau/rate/weight directions, forward/backward/total sample drift, impossible duration, and invalid timestamps.
- Recorded raw outcomes and rejection reasons in JSON; no existing test assertion or benchmark source file was modified.

## 3. Results

| quantity | archived | fresh |
|---|---:|---:|
| directional rows checked | 20 | 20 |
| raw timing identities checked | 40 | 40 |
| raw total sample sum (s) | 0.561453980 | 0.547084860 |
| reported duration (s) | 1.132052977 | 1.087619338 |
| strict gate passed | True | True |

- Archived/fresh correctness mismatches: **0** across 20 directional rows.
- Maximum AD absolute difference: `0.000e+00`.
- Maximum FD absolute difference: `0.000e+00`.
- Current validator false accepts: **16/16**.
- Strict reference-gate rejections: **16/16**.

Severity-ranked findings:

1. **High:** `relative_error` is not recomputed from `ad` and `fd`; six derivative/error mutations retain `all_gates_passed=true`.
2. **High:** zero-sensitivity tau, rate, weight, or all-direction payloads pass the current gate.
3. **Medium:** raw total samples are not bound to forward plus backward, and duration has no lower bound from recorded samples.
4. **Low:** `created_utc` is checked only for non-emptiness, not ISO format or timezone presence.

Disposition: **request changes to the original evidence gate**. The delivered strict reference gate accepts both real reports and rejects all 16 counterexamples.

## 4. Figures

No field cloud or physical comparison curve is supplied. This is an evidence-validator audit, not a spatial flow simulation; the relevant figures are the numeric recomputation and mutation tables in `theme_adapp_1230_0126_68_results.md`. A flow-field image would not test the identified evidence defects.

## 5. Notes and limitations

- The auditor did not author the reviewed benchmark, but shares the same model family and repository context. The fresh control runs the same benchmark code; this is not a third-party implementation.
- A cross-process pilot exposed finite-difference roundoff up to `3.4e-8` in relative-error units. The plan records an explicit amendment: AD/FD values use `rtol=1e-6`, `atol=1e-9`, and relative-error values use `atol=1e-6`; per-report derived-field checks remain at `1e-12`.
- The audit establishes internal evidence consistency for the fixed microbenchmark only. It does not establish physical accuracy, production throughput, accelerator behavior, or large-grid scaling.
- Checks not run: full repository suite, accelerator execution, production-size grids, and third-party reproduction.

## 6. Error judgment

| quantity | reference | measured | gate | explicitly `<3%`? |
|---|---|---:|---:|---|
| GEMM forward field | eager step | 1.124e-16 relative | `<=1e-12` | yes |
| directional derivative | central FD | 5.283e-08 relative | `<=1e-6` | yes |
| archived/fresh correctness | deterministic rerun | 0 mismatches | zero mismatches | yes, internal only |
| physical accuracy | experiment | not used | not applicable | no claim |

The internal AD/FD and forward-parity evidence is below 3%. No experimental or analytical physical reference is used, so no physical `<3%` claim is made.

## Commands and evidence

```bash
PYTHONPATH=src python3 tools/theme_adapp_1230_0126_68_micro_audit.py --check
# exit 0; 16/16 current false accepts; 16/16 strict rejections

PYTHONPATH=src python3 -m pytest -q \
  tests/test_theme_adapp_1229_2322_05_mrt_cumulant_micro.py \
  tests/test_theme_adapp_1230_0126_68_micro_audit.py
# exit 0; 99 passed, 0 failed, 0 skipped
```

The exact test log is `theme_adapp_1230_0126_68_pytest.txt`. Every added or modified file passed the strict site-information scan with output `[]`.

## De-duplication and incremental contribution

The audit checked the theme claim ledger, the current 30-commit history, all local microbenchmark commits, and the open pull-request list. The closest prior work is the MRT/cumulant microbenchmark at commit `24b395fa37eb078a362605ab1b52ab53610d4334`; this task adds an independent evidence-gate audit and strict reference implementation rather than duplicating the benchmark.

## Resource account and completion

- Wall clock at report generation: approximately 400 seconds.
- Tool invocations: approximately 36, including parallel batches.
- Remote jobs: none. GPU jobs: none.
- Completion: **已实测** for the CPU microbenchmark and audit; **待独立复核**.
