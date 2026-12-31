# X268 — X21 archived Re-basis repair proposal

## 1. Case and frozen criterion

The X21 audit established that the three real LBM-SUBOFF-BENCH anchors
(S0-A1 / S0-A3 / S0-A5) declare three distinct `re_anchor` values yet all
share one `resolved_reynolds` = 1e5.  The archived `benchmark_meta` records
the two Reynolds numbers but not their ratio.  This repair is isolated in a
new module; `solver_run.py` and its tests are unchanged.

## 2. Method

- Recompute the ladder factor for the 3 real archived records and compare
  against the X21 transcribed values (relative gate 1e-9).
- Run the cross-anchor consistency check on the defect arm (3 real anchors)
  and two control arms (single-anchor, distinct-collision-Re multi-anchor).
- Verify `FIX_DIFF` applies cleanly (`git apply --check` rc=0) and the
  patched file compiles (`py_compile` rc=0).
- Probe 24 legal and 18 illegal inputs to the ladder-factor pure function.

## 3. Results

- Ladder-factor check vs X21: **3/3** passed (gate 1e-9).
- Defect arm (3 real anchors): **1** flagged group(s), defect_present=**True**.
- Control single-anchor: defect_present=**False** (ok=True).
- Control distinct-collision-Re: defect_present=**False** (ok=True).
- `git apply --check`: rc=**0** (pass=True).
- Temp apply + `py_compile`: apply_rc=**0**, compile_rc=**0** (pass=True).
- Legal API matrix: **24** cases, max rel err **0.000e+00** (pass=True).
- Illegal inputs: **18/18** rejected (pass=True).

### Per-record ladder factors

| run_id | re_anchor | resolved_reynolds | re_ladder_factor | X21 ref | rel err |
|---|---:|---:|---:|---:|---:|
| S0-A1 | 1.164727e+07 | 1.000000e+05 | 8.585707e-03 | 8.5860e-03 | 3.418e-05 |
| S0-A3 | 2.329453e+07 | 1.000000e+05 | 4.292853e-03 | 4.2930e-03 | 3.418e-05 |
| S0-A5 | 3.147909e+07 | 1.000000e+05 | 3.176711e-03 | 3.1770e-03 | 9.083e-05 |

## 4. Error judgment

The ladder-factor identity and the cross-anchor consistency check satisfy the
predeclared gates.  No solver step, remote job, or physical accuracy claim is
made.  The answer to whether C_T is within 3% of the benchmark is **not
evaluated**, not passed.

## 5. Limitations and remediation

- This is a repair proposal and evidence bundle, not a modification of
  `solver_run.py`.
- Integration should apply `FIX_DIFF` (see `x268_x21_re_basis_fix.py::FIX_DIFF`)
  and record the ladder factor in the meta.
- Independent review is pending; the executor does not self-approve.

## 6. Reproduction

```bash
PYTHONPATH=. python3 tools/suboff_accuracy/x268_x21_re_basis_fix.py --run
PYTHONPATH=. python3 tools/suboff_accuracy/x268_x21_re_basis_fix.py --check
PYTHONPATH=. python3 -m pytest -q tools/suboff_accuracy/x268_test_x21_re_basis_fix.py
```
