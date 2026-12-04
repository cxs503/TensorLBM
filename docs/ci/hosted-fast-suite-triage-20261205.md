# Hosted fast-suite triage, 2026-12-05

The [hosted CI run](https://github.com/cxs503/TensorLBM/actions/runs/47353373402)
tested PR head `f29efcb2` as merge commit `94b6196e` on base `d4a86453`.
The runner installed CPU PyTorch, Triton and the development extras. The
coverage step finished with 18,848 passed, 202 failed and 12 errors.
The separately executed machine-asserted fast cross-validation gate passed
all five cases. The coverage job remained failed.

## Corrections that preserve the existing gates

| Hosted failure | Correction |
| --- | --- |
| The two CI diagnostic tests intercepted the bare `pytest` command. Both production steps invoke `python -m pytest`. | Execute the actual shell pipelines with the real pytest CLI and an isolated, deliberately failing assertion. Require pytest's test-failure exit status, the failure in the log, and an emitted JUnit report. |
| A valid adjoint import on GitHub was rejected because the checkout path itself ended in `TensorLBM/src/`. | Compare the imported file against its exact checkout-relative canonical path and retire the test's obsolete source-authority exception. A nested checkout or another installed distribution cannot satisfy the check. |
| The four R2 TGV exports named different source modules at runtime and during static analysis. | Point the static imports at the same canonical submodules used by the existing runtime aliases. |

## Outstanding failures

The [coverage job log](https://github.com/cxs503/TensorLBM/actions/runs/47353373402/job/145111367359)
retains every failing node ID. The focused checks in this batch cover the
listed corrections. Other failures require their own evidence and review.

| Category | Concrete blockers |
| --- | --- |
| Repository lint baseline | The all-path ratchet also fails on the current main tree for E402, F401, F601, F821, F822, F841 and I001. The baseline and gating rules are retained. |
| Original evidence and reference environments | The m19475 audit receipt and its subject worktree are unavailable in this checkout. The inspected `agent/m19475` head `69ebf98b` lacks the required receipt and verifier. Other failures include untracked MCMP and R2 campaign outputs, external reference caches under `/root/oss-cache`, and loongarch64 bitwise fixtures tested on x86_64. |
| Public imports and scientific assertions | The separate `fixed_point_adjoint` module and public function share a name. Their import-order contract needs separate review. Numerical failures include multiphase thermodynamics, moving-wall invariants and benchmark comparisons. |

This triage uses main `9d776fd2` as the current integration base. It retains the
same 12 top-level directories and makes no new scientific acceptance claim.

## Platform dependency regression

The [platform job on #3298](https://github.com/cxs503/TensorLBM/actions/runs/47375202709/job/145188340226)
installed FastAPI 0.165.1 and OpenTelemetry API 1.46.0. The app's request
middleware raised a `TypeError` before dispatch because the logger API made
its version and provider parameters keyword-only. The job reported 438 failed
and 10 errors. The [platform job on #3299](https://github.com/cxs503/TensorLBM/actions/runs/47380419439/job/145206708079)
reproduced the same failure. The earlier [platform job on #3295](https://github.com/cxs503/TensorLBM/actions/runs/47353373402/job/145111367198)
installed the same FastAPI with OpenTelemetry API 1.45.3 and passed.

The current app requirements cap OpenTelemetry API below 1.46. A local request
to the actual app's `GET /api/health` reproduced the middleware error with
1.46.0 and returned HTTP 200 with 1.45.3. The cap can be revisited when FastAPI
supports the new logger call signature. This change applies to app dependency
resolution and leaves the platform test job enabled.
