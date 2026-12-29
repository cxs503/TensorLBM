# Forward/reverse AD duality for the differentiable GEMM step

## Purpose and scope

This task adds a reproducible validation gate for
`tensorlbm.gemm_step.differentiable_step_gemm`.  Existing checks establish
reverse-mode gradients against finite differences, eager/GEMM equivalence,
second-order Hessian-vector products, and distributed consistency.  This gate
adds the complementary forward-mode identity

\[
\langle g, Jv\rangle = \langle J^{T}g, v\rangle ,
\]

where `J` is the Jacobian of a vector-valued step or rollout, `v` is a fixed
input tangent, and `g` is a fixed output cotangent.  A central finite difference
of the scalar objective `x -> <g, f(x)>` provides a third, implementation-independent
witness.

The cases are deterministic FP64 micro-cases on the CPU runner.  They validate a
software derivative identity; they are not a physical-flow, continuum-accuracy,
or performance validation.

## Predeclared experiment plan

| Item | Definition |
|---|---|
| Decision | Determine whether forward-mode JVP and reverse-mode VJP agree on the public differentiable GEMM step across its main graph branches. |
| Alternatives | Forward-mode JVP, reverse-mode VJP contraction, and central finite difference of the same scalar objective. |
| Hypothesis | All three evaluate the same directional derivative within the predeclared tolerances. |
| Primary metrics | Relative JVP–VJP duality error; relative JVP–FD error; maximum absolute JVP and VJP norms. |
| Baseline/control | Reverse-mode VJP is the control for the duality identity; central FD is the independent witness. |
| Predeclared gates | JVP–VJP relative error ≤ `1e-10`; JVP–FD relative error ≤ `1e-6`; both AD norms > `1e-12`. |
| Fixed variables | Grid `(5, 6, 7)`, FP64, one thread, seed `20261229`, FD step `1e-5`, fixed input tangents and output cotangents. |
| Coverage | Periodic BGK split/packed, MRT and cumulant rates, interior soft band with two outputs, boundary-touching full-field soft mix, simple SUBOFF closures, convective outlet history, and three-step plain/checkpoint rollouts. |
| Confounders controlled | Deterministic fields and directions; no timing comparison; fixed topology for soft-weight perturbations; no random sampling. |
| Repetition rationale | The computation is deterministic.  The test suite reruns every numerical case and binds the archived input/tangent/cotangent hashes to fresh evaluations. |
| Analysis | Raw scalar contractions and FD losses are stored in JSON.  The verifier recomputes every metric and the summary; it does not trust stored pass flags. |
| Safety/resource limit | Ten small CPU-runner cases; no remote job, accelerator, download, or production service is used. |
| Stopping rule | Any missing case, non-finite metric, inactive AD norm, tolerance miss, or evidence inconsistency fails closed. |

## Method

For each case the tool:

1. builds a positive non-uniform D3Q19 population field and fixed tangents;
2. calls `torch.autograd.functional.jvp` to obtain the output tangent `Jv`;
3. computes a reverse-mode VJP with the fixed cotangent `g`;
4. evaluates both contractions and their relative difference;
5. evaluates the scalar objective at `x ± h v` and forms the central difference;
6. records raw scalars, tensor hashes, configuration, metrics, and a pass flag.

The soft-weight tangents are nonzero only inside the declared solid band.  This
is essential: the band plan is selected from the detached sign pattern of
`1 - weight`, so perturbing nominally fluid cells below `weight = 1` would change
the discrete operator and invalidate a local finite-difference comparison.

## Evidence

The one-command reproduction is:

```bash
PYTHONPATH=src python tools/theme_adapp_1229_2004_61_forward_reverse_duality.py \
  --output docs/theme-adapp-1229-2004-61/theme_adapp_1229_2004_61_results.json \
  --markdown-out docs/theme-adapp-1229-2004-61/theme_adapp_1229_2004_61_results.table.md
```

Independent arithmetic and schema verification is:

```bash
PYTHONPATH=src python tools/theme_adapp_1229_2004_61_forward_reverse_duality.py \
  --check docs/theme-adapp-1229-2004-61/theme_adapp_1229_2004_61_results.json
```

The contract tests are:

```bash
PYTHONPATH=src:$PWD python -m pytest -q \
  tests/test_theme_adapp_1229_2004_61_forward_reverse_duality.py
```

`theme_adapp_1229_2004_61_results.json` is the raw evidence.
`theme_adapp_1229_2004_61_results.table.md` is rendered directly from that JSON.
The tests cover numerical gates, zero-tangent behavior, topology-preserving
soft-weight directions, archived-hash binding, and rejection of tampered
metrics, losses, configurations, input/output specs, summaries, verdicts, schemas,
thresholds, row coverage, task keys, and hash formats.

## Limitations

- The gate exercises first-order directional derivatives.  It does not replace
  the existing second-order HVP tests.
- `torch.autograd.functional.jvp` is used because it is available across the
  supported PyTorch versions.  Native `torch.func.jvp` transform compatibility is
  not claimed.
- Mixed-precision VJP is intentionally first-order in the current implementation
  and is outside this FP64 gate.
- Agreement validates the implemented discrete operator only.  It does not
  establish boundary-condition physics, mesh convergence, experimental accuracy,
  or production performance.
- Independent review is pending.
