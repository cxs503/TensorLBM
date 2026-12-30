# DONE — implementation complete, pending independent verification — 28/28 invalid SUBOFF loop controls rejected before evaluation

## 1. Case introduction

`tensorlbm.suboff_shape_opt.run_loop` drives the differentiable bare-hull SUBOFF shape optimisation.  Its objective is

`J = C_S + lam * ((V - V0) / V0)^2`,

where `C_S` is the window-mean drag coefficient normalised by the baseline wetted area, `V` is the discrete displaced volume, and `V0` is the baseline volume.  Scaled shape variables `x = theta / theta0` are constrained by a box and a linearised volume band before each real solver evaluation.

The engineering risk is control-plane contamination: an invalid step size, penalty sign, active set, or resume point can produce an empty history, a non-finite objective, a reversed volume penalty, or an out-of-box geometry while still returning a plausible optimisation record.  This task hardens that public control entry point; it does not claim SUBOFF drag accuracy or engineering acceptance.

Micro-case settings: `L=12`, one solver step per evaluation, `init="rest"`, checkpointing enabled, FP32 and FP64, seven differentiable geometry parameters, and four active bare-hull parameters.

## 2. Method

1. Predeclared 28 invalid controls covering integer/type errors, non-finite values, invalid Armijo/projection ranges, negative penalties, invalid active sets, and invalid resume/geometry/reference inputs.
2. Ran the historical implementation from the base commit and recorded the raw outcome of every case using the real `Evaluator`; no synthetic solver fields were used.
3. Added construction-time and public-entry validation.  Mutable `LoopOptions` fields are revalidated at `run_loop` entry, and `theta0`, `ref0`, and resume-key identity are checked before the first evaluator call.
4. Ran 12 valid numerical controls against both implementations: FP32/FP64, default and geometry-only loops, active subsets/lists, resume points, fixed penalties, projection margin, and Armijo constant.  Timing/RSS fields were removed; all remaining numerical fields were canonicalised and compared by SHA-256.
5. Ran a real perturbed-geometry probe with `lam=+1` and `lam=-1` to test the penalty sign directly.
6. Ran the new contract tests, the existing shape-optimisation tests, the existing volume-projection contract tests, and the evidence checker under normal and optimised Python.

Reproduction commands:

```bash
PYTHONPATH=src python3 tools/theme-adapp-1230-1903-81_loop_control_audit.py --phase before --out docs/theme-adapp-1230-1903-81/before.json
PYTHONPATH=src python3 tools/theme-adapp-1230-1903-81_loop_control_audit.py --phase after --out docs/theme-adapp-1230-1903-81/after.json
PYTHONPATH=src python3 tools/theme-adapp-1230-1903-81_loop_control_audit.py --before docs/theme-adapp-1230-1903-81/before.json --after docs/theme-adapp-1230-1903-81/after.json --out docs/theme-adapp-1230-1903-81/check.json
PYTHONPATH=src pytest -q tests/test_theme-adapp-1230-1903-81_loop_control_contract.py
PYTHONPATH=src pytest -q tests/test_suboff_shape_opt.py tests/test_theme-adapp-1230-0156-82_volume_projection.py tests/test_theme-adapp-1230-0248-04_project_volume_contract.py
```

## 3. Calculation results

| Metric | Historical implementation | Repaired implementation |
|---|---:|---:|
| Invalid inputs rejected by contract before evaluation | 0/28 | 28/28 |
| Invalid inputs returning a record | 22/28 | 0/28 |
| Invalid inputs raising after evaluation | 5/28 | 0/28 |
| Invalid inputs raising a non-contract `KeyError` before evaluation | 1/28 | 0/28 |
| Valid numerical controls unchanged | — | 12/12 |
| Negative-penalty probe accepted | yes | no, 0 evaluator calls |

Selected raw historical outcomes:

| Invalid case | Historical observation | Evidence |
|---|---|---|
| `iters=-1` | returned an empty history | `before.json` |
| `lam=NaN` | returned a record with non-finite `J` | `before.json` |
| `active=()` | returned a zero-gradient stop record | `before.json` |
| `active=("unknown",)` | raised `KeyError` after one evaluation | `before.json` |
| resume point `x=1.2` with `bound=0.1` | returned a record outside the declared box | `before.json` |
| missing resume key | raised `KeyError` before evaluation | `before.json` |

Real penalty-sign probe at the same perturbed geometry:

| Quantity | Value |
|---|---:|
| `C_S` | 42.24657165830699 |
| `V/V0 - 1` | -0.004948031315893517 |
| `J` with `lam=+1` | 42.24659614132089 |
| `J` with `lam=-1` | 42.24654717529309 |
| `J - C_S - lam*dv^2`, `lam=+1` | -6.086033369975818e-16 |
| `J - C_S - lam*dv^2`, `lam=-1` | 6.086033369975818e-16 |

The historical negative penalty therefore rewarded volume deviation.  The repaired constructor rejects it with `ValueError("lam must be >= 0.0")` before evaluation.

Implementation identity:

- base commit: `b827dec925cc23a922a25af88eb24608c01a4a82`
- historical source SHA-256: `560e86f67ca508d315e69259eac3560eb92e213cc57d19c32b3c98ea02efabd5`
- repaired source SHA-256: `b9c2d9a3003a4872deafa93df78f58905624fbab0790af67081daf74a57316ec`

## 4. Figures

No velocity, pressure, or geometry field cloud is included.  This is a control-flow and derivative-evidence contract task on a micro-case; a cloud map would not demonstrate pre-evaluation rejection or numerical parity and could imply a physical-flow validation that was not performed.  The raw before/after tables and hashes are the relevant evidence.

## 5. Notes and limitations

- The real solver probe is a micro-case only.  It establishes contract behaviour, not grid convergence, steady drag accuracy, or engineering usability.
- The valid-control comparison excludes timing and RSS by design; it checks `J`, `C_S`, volume deviation, geometry, gradients, trial records, and all other non-timing numerical fields.
- The full repository test suite was not run.  Remote or large-scale optimisation was not run.
- Concurrency, persistence, checkpoint resume across processes, and permission behaviour are outside this change.
- The author performed this adversarial self-review; no different-model independent verification has run.  The disposition is therefore **escalate to independent verification**, not self-approval.

## 6. Error judgment and reference qualification

There is no experimental or analytical physical reference in this task, so the engineering question “is the drag error <3%?” is **not applicable**.  No physical accuracy claim is made.

The applicable contract comparisons are exact:

- invalid-control rejection: 28/28 after repair versus 0/28 before;
- evaluator calls on rejected invalid inputs: 0/28;
- valid numerical controls changed: 0/12 (0%);
- penalty identity residual magnitude: 6.086033369975818e-16 in both sign probes.

These results are implementation evidence only and remain **pending independent verification**.

## 7. Adversarial review record

### Scope and checks performed

Reviewed the base and repaired source paths, the 28 predeclared invalid cases, 12 valid controls, the real penalty-sign probe, new pytest invariants, existing shape/projection tests, raw JSON hashes, optimised-Python evidence checking, and `git diff --check`.

### Severity-ranked findings

1. **High — reversed volume penalty accepted.**  A negative `lam` changed the sign of the volume-deviation term and reduced `J` for the same geometry.  Reproduced with the real evaluator; fixed by finite non-negative validation.
2. **High — empty optimisation history accepted.**  `iters=-1` returned successfully with zero history rows.  Fixed by integer/range validation.
3. **Medium — non-finite objective returned.**  `lam=NaN` produced a returned record with non-finite `J`.  Fixed by finite-real validation.
4. **Medium — backend exceptions leaked after evaluation.**  Unknown/string active sets reached the evaluator and raised `KeyError`.  Fixed by active-set validation before evaluation.
5. **Medium — out-of-box resume point accepted.**  `x=1.2` with `bound=0.1` returned a record.  Fixed by resume range and key-identity validation.
6. **Low — non-contract pre-evaluation exception.**  A missing resume key raised `KeyError`.  Fixed by exact resume-key validation with `ValueError`.

### Checks not run

Full test suite; large/remote SUBOFF runs; independent-model review; multi-process resume; concurrency and persistence fault injection.

### Overstated claims avoided

No claim of SUBOFF accuracy, convergence, maturity-level upgrade, independent PASS, or engineering acceptance is made.

### Disposition

**Escalate to independent verification.**  The code contract is implemented and locally tested; engineering acceptance remains unassessed.
