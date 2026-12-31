# Pre-registered audit plan — AD micro benchmark (theme-adapp-1231-1450-03)

This file is the in-repo copy of the plan that was registered **before any measurement**.
Nothing in it was changed after seeing results; deviations are reported in `report.md`
(two pre-declared expectations were not met and are reported as such).

## 1. Subject

Independent adversarial audit (verification debt) of the merged AD micro benchmark:

* `examples/theme-adapp-1231-1231-59_ad_micro_bench.py`
* `tests/test_theme_adapp_1231_1231_59_ad_micro_bench.py`
* `docs/schemas/ad_micro_bench_result.json`
* `docs/evidence/ad_micro_bench/theme-adapp-1231-1231-59_result.json`

Claims under review: `rel_err=1.53e-06, 4 tests PASS, <=10s` and the board text
"CI-friendly micro benchmark (<= 10 s) + result json schema, against regressions".

The audit adds files only; the subject is never modified. Conclusions are stated as
deviation plus reference qualification; the audit does not self-approve.

## 2. Why

* The benchmark is announced as the regression guard of the differentiable SUBOFF fast
  path. If its gate is not fail-closed, later kernel or contract changes can drift
  silently.
* The SUBOFF production chain has already produced a drag-normalisation defect of the
  missing-`q*L^2` class. The AD and FD paths of the benchmark share the normalisation,
  the relaxation time and the boundary conditions, so a relative-error gate is
  structurally blind to that class. This has to be shown by mutation, not by argument.

## 3. Pre-declared checks

The object of judgement is the subject's gate. "Expected" means what a real regression
guard should output.

| check | method | pre-declared expectation |
|---|---|---|
| C1 reproduction | in-process `run_micro_bench()` with defaults, compared with the committed JSON | bitwise equal in the same environment (any drift is reported with its magnitude); thread counts 1/2/4/8 are informational |
| C2 cold-start wall clock | 7 subprocess runs of the documented command, timed from outside | 7/7 whole-script runs <= 10 s; the difference between whole script and `total_s` is reported |
| C3 schema | machine check: does the script or the test load the schema; is it closed and bounded; are four invalid documents (extra property, wrong type, negative `total_s`, illegal verdict) rejected by any gate | a schema gate rejects all four |
| C4 mutation matrix | runtime monkeypatch, no file change, then run the subject gate | table below |
| C5 FD step ladder | h in {1e-1, 3e-2, 1e-2, 3e-3, 1e-3, 3e-4, 1e-4, 3e-5, 1e-6} plus a fourth-order stencil | log-log slope about 2 on the large-h branch; minimum error and gate margin reported |
| C6 peak memory | subprocess `ru_maxrss` | informational; the absence of a memory field is recorded as a gap |
| C7 test surface | run the subject test file | 4 passed; judge whether the assertions test invariants or only execute code |
| C8 remediation demonstrator | hardened gate inside the audit tool (pinned values, whole-script wall, peak RSS, strict schema, FD path keeps multipliers, explicit zero-gradient failure) on the same matrix | rejects M1-M3, M6, M7 |

## 4. Pre-declared mutation matrix

| id | mutation | kind | expected subject-gate output | a real guard should |
|---|---|---|---|---|
| M0 | none (control) | — | PASS | PASS |
| M1 | drag normalisation x2 (missing-`q*L^2` class) | common-mode | PASS (blind spot) | FAIL |
| M2 | Reynolds number 5 % off | common-mode | PASS (blind spot) | FAIL |
| M3 | force functional uses the squared solid weight | common-mode | PASS (blind spot) | FAIL |
| M4 | AD path detaches the solid weight of the loss | AD-only | FAIL | FAIL |
| M5 | AD path relaxation time offset by 1e-3 | AD-only | FAIL | FAIL |
| M6 | non-default multiplier set; subject FD path drops the multiplier | FD reference | reports a meaningless rel_err | FAIL, or PASS after the fix |
| M7 | weight field decoupled from the shape parameters | zero gradient | crash or PASS (record what happens) | clean FAIL |

Stopping rule: a check that fails twice is recorded, not retried. No large cases; the
container CPU at micro scale is sufficient. The audit caps itself at 8 intra-op threads.

## 5. Acceptance of the audit itself

`docs/theme-adapp-1231-1450-03/` holds `PREREG.md`, `audit_results.json` (all numbers,
machine-written), `findings.json`, `report.md`, the raw part files, and the site scan
output; the audit tool and its tests live in `tools/` and `tests/`. Findings are ranked by
severity with evidence and reproduction commands; the disposition is one of approve /
approve with notes / request changes / escalate.
