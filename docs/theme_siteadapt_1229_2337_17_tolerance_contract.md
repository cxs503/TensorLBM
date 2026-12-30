# Strict tolerance contract for `linalg_safe`

## 1. Case and contract
`inverse_f64` and `rank_f64` use `tol` as a numerical acceptance gate. The previous implementation called `float(tol)` directly, so booleans, numeric strings, zero-dimensional arrays, tensor scalars, and arbitrary `__float__` objects could silently become thresholds. The repaired contract accepts only non-boolean finite real scalars; `rank_f64` additionally accepts `None`.

## 2. Method
- Predeclared 48 API/case observations: 23 common invalid values for both APIs plus two inverse-only invalid values.
- Captured raw before/after observations with `benchmarks/theme_siteadapt_1229_2337_17_tolerance_contract.py`.
- Added two high-impact counterexamples: a broken backend returning `0.5 I` under `tol=True`, and a rank false pass under `tol=True`.
- Checked six valid inverse tolerances and eight valid rank tolerances, including NumPy scalars and `Fraction`.
- Repeated valid inverse/rank calls with LAPACK entry points disabled.

## 3. Results

| metric | before | after |
|---|---:|---:|
| invalid cases rejected with `ValueError` | 13/48 | 48/48 |
| invalid cases rejected without warnings | 13/48 | 48/48 |
| valid inverse controls bitwise equal | True (6 cases) | True (6 cases) |
| valid rank controls passed | True (8 cases) | True (8 cases) |
| no-LAPACK controls passed | True | True |
| counterexamples blocked | False | True |

Before repair, the garbage inverse was accepted with residual `0.5`; after repair it raises `ValueError`. Before repair, the rank counterexample returned `0` instead of `2`; after repair it raises `ValueError`.

## 4. Test evidence

| group | passed | failed | skipped |
|---|---:|---:|---:|
| new | 76 | 0 | 0 |
| core | 63 | 0 | 0 |
| rank | 27 | 0 | 0 |
| inverse | 23 | 0 | 0 |
| no_lapack | 35 | 0 | 0 |
| **total** | **224** | **0** | **0** |

Commands and return codes are recorded in `docs/theme_siteadapt_1229_2337_17_pytest.json`; every group returned `0`.

## 5. Notes and limits
- This is an API/evidence contract task, not a field-simulation benchmark; no cloud plot is applicable. The raw observation tables and before/after counters are the relevant evidence figures.
- The fix intentionally rejects `Decimal`, strings, arrays, tensor scalars, and custom float-like objects even when `float()` would succeed. Callers should pass a Python/NumPy real scalar.
- No remote compute or GPU was used.

## 6. Error judgment
- Invalid-input rejection improved from 13/48 to 48/48 (100%).
- Valid controls remained unchanged: 6/6 inverse and 8/8 rank.
- Physical-reference error and the `<3%` criterion are not applicable because this task has no physical reference value; no physical accuracy claim is made.
- Independent review: pending.

Container wall time at evidence generation: approximately 563 seconds; remote node-hours: 0.
