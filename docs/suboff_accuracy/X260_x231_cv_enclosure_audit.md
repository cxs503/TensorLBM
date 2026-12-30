# X260 — X231 control-volume enclosure audit

## 1. Case and contract

The reviewed X231 probe (commit `6f812c74d`) compares the production band-momentum force with a fixed Cartesian control volume. A valid comparison requires the control volume to enclose the complete soft band. This audit reconstructs the X231 box, derives a corrected box from the actual band bounding box plus four cells, and observes both boxes on the same transient trajectory.

## 2. Method

Configuration: L=40, Re=1000, u_in=0.06, eps=0.5, 100 sampled steps after 20 warm-up steps. The sampled duration is 0.15 flow-through and the run is explicitly not stationary. The band force is computed once per step and shared by both control-volume arms. A separate NumPy observer independently recomputes the corrected force for one step.

## 3. Geometry results

| quantity | X231 original CV | corrected CV |
|---|---:|---:|
| band cells | 17145 | 17145 |
| band cells outside CV | 6416 | 0 |
| band coverage fraction | 0.625780110819 | 1 |
| minimum margin (cells) | -4 | 4 |
| encloses all band | False | True |

Original per-axis outside-band counts: z=2404, y=2404, x=1768.

Band bounding box (half-open z/y/x): `{'z0': 32, 'z1': 53, 'y0': 32, 'y1': 53, 'x0': 52, 'x1': 109}`. Corrected box: `{'z0': 28, 'z1': 57, 'y0': 28, 'y1': 57, 'x0': 48, 'x1': 113}`.

## 4. Force results

| quantity | value |
|---|---:|
| band tail mean | 0.5286691665649415 |
| original CV tail mean | 0.06488260170444846 |
| corrected CV tail mean | 0.03990385690703988 |
| original tail relative difference | 7.148088280632171 |
| corrected tail relative difference | 12.24857313408402 |
| max abs original/corrected CV delta | 0.5917825512588024 |
| independent scalar max abs residual | 0 |

The fresh original arm reproduces the X231 band tail mean to absolute difference 0, the original CV tail mean to 0, and the original tail relative difference to 0.

## 5. Findings and limitations

- **HIGH — invalid X231 control-volume contract.** The original box excludes soft-band cells on every axis. Its observer difference cannot be attributed solely to transient momentum storage because the control volume does not enclose the body.
- The corrected box encloses all band cells with a four-cell margin. The band force is bitwise unchanged in the two-step CV-independence control, while the CV histories differ.
- The independent scalar observer closes the corrected one-step force to the reported residual. This checks implementation arithmetic, not physical accuracy.
- All force histories remain transient and **未定常**. No experimental C_T comparison, grid-convergence claim, or engineering-acceptance claim is made.

## 6. Error judgment and disposition

The percentages above are observer-difference diagnostics, not errors against an experimental resistance reference. The question whether SUBOFF C_T is below 3% is therefore **not evaluated**. Disposition: **request changes to the X231 control-volume construction before its observer-systematics conclusion is reused**. X260 is implementation complete, pending independent verification.

## 7. Reproduction

```bash
PYTHONPATH=src python3 tools/suboff_accuracy/x260_x231_cv_enclosure_audit.py --arm original --partial docs/suboff_accuracy/X260_original_arm.json
PYTHONPATH=src python3 tools/suboff_accuracy/x260_x231_cv_enclosure_audit.py --arm corrected --partial docs/suboff_accuracy/X260_corrected_arm.json
PYTHONPATH=src python3 tools/suboff_accuracy/x260_x231_cv_enclosure_audit.py --merge docs/suboff_accuracy/X260_original_arm.json docs/suboff_accuracy/X260_corrected_arm.json
PYTHONPATH=src python3 tools/suboff_accuracy/x260_x231_cv_enclosure_audit.py --check
PYTHONPATH=src python3 -m pytest -q tools/suboff_accuracy/x260_test_x231_cv_enclosure_audit.py
```
