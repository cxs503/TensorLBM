# X98 — adversarial audit of the X05 Mach-squared gate

**DONE — X98 reproduces 3/4 factorial false passes; only the solenoidal field with production shift order gives slope 1.000345.**

## 1. Case and contract

X05 claims that `std(rho)/mean(rho)` is proportional to `Ma²` when a log-log fit has `R² >= 0.95`. R² measures fit quality but does not constrain the slope. The frozen physical hypothesis requires slope 1 when the regressor is `log(Ma²)`; X98 uses the predeclared strict band `[0.95, 1.05]` together with `R² >= 0.95`.

The audited source is `tools/suboff_accuracy/x05_ma_sweep.py` with SHA-256 `9b3d8543e984f1f6c102d3145e477697a6253ba5a453b881373ec1209fd2ac66`. No existing source, test, or assertion was modified.

## 2. Method

The audit replays the X05 D3Q19 Taylor-Green micro-case at `20×20×20`, 200 steps, warm-up 50, and `Ma = 0.025/0.05/0.1`. A 2×2 factorial changes only two choices:

1. initial field: X05 3D Taylor-Green versus a 2D Taylor-Green field extended uniformly in z;
2. streaming order: X05 `(cx,cy,cz)` versus production `(cz,cy,cx)` for the `(sz,sy,sx)` API.

Every arm is independently refitted from its raw `rel_fluct` points. Five exact synthetic power laws `y=C*(Ma²)^p` with `p=0/0.5/1/2/3` separate fit quality from exponent correctness. A 24-case invalid/boundary matrix checks fail-closed behavior.

## 3. Results

| arm | field | shift order | slope vs log(Ma²) | R² | old gate | strict gate | doubling ratios |
|---|---|---|---:|---:|---|---|---|
| A_x05_3d_x05_shifts | x05_3d | x05 | 0.501019425 | 0.99999981 | True | False | 2.00177944, 2.003878 |
| B_x05_3d_production_shifts | x05_3d | production | 0.503074734 | 0.999997627 | True | False | 2.00480903, 2.01228426 |
| C_solenoidal_2d_x05_shifts | solenoidal_2d | x05 | 0.498340322 | 0.999998536 | True | False | 1.99829465, 1.9925169 |
| D_solenoidal_2d_production_shifts | solenoidal_2d | production | 1.00034512 | 0.999999987 | True | True | 4.00079809, 4.00303061 |

The old R²-only gate passes **4/4** factorial arms; the strict gate passes **1/4**. The X05 arm has slope 0.501019425 and doubling ratios 2.00177944 and 2.003878: the fluctuation scales approximately as `Ma`, not `Ma²`.

### Synthetic power laws

| exponent p | old gate | strict gate |
|---:|---|---|
| 0 | True | False |
| 0.5 | True | False |
| 1 | True | True |
| 2 | True | False |
| 3 | True | False |

Old-gate false passes: **4/4** invalid exponents (5/5 total accepts). Strict rejections: **24/24** invalid/boundary cases, with no crashes.

## 4. Root-cause separation

- The X05 3D initial field has continuous `max|div u|/u_amp = 1` and discrete value 0.309016994. It is not solenoidal.
- The 2D control has discrete divergence 1.66533454e-16, i.e. zero to roundoff.
- Changing only the shift order leaves the non-solenoidal 3D field at slope 0.503074734 (still false).
- Changing only the field leaves the X05 shift order at slope 0.498340322 (still false).
- Changing both gives slope 1.00034512 and doubling ratios 4.00079809 / 4.00303061, as required for `Ma²` scaling.

The false pass therefore has two independent causes: a non-solenoidal initial condition and an axis-order mismatch in streaming. The R²-only decision rule hides both.

## 5. Reproduction and verification

```bash
PYTHONPATH=src python3 tools/suboff_accuracy/x98_ma_gate_audit.py --reproduce
PYTHONPATH=src python3 tools/suboff_accuracy/x98_ma_gate_audit.py --check
PYTHONPATH=src:. pytest -q tools/suboff_accuracy/x98_test_ma_gate_audit.py
```

The committed run reports `--check` PASS with 39 checks; targeted pytest 36 passed, 0 failed, 0 skipped; related X05+X98 pytest 45 passed, 0 failed, 0 skipped. The evidence JSON stores all raw points and gate decisions; the Markdown is generated from that JSON.

## 6. Error judgment and limitations

This is a gate and initial-condition audit, not a SUBOFF resistance calculation. No `C_T`, experimental comparison, stationarity triple, or field cloud is claimed. Therefore the question **“是否 <3%”** is **not applicable**: there is no resistance baseline in this task. The relevant numerical criterion is the strict slope band, which only arm D satisfies.

The execution and review are by the same agent; independent review remains pending. The micro-case is diagnostic and does not establish main-anchor accuracy. The X05 tool should not be used as validation evidence until its gate, initial field, and streaming order are corrected.

## 7. Disposition

**Request changes to X05 before external or untyped use.** X98 is a read-only strict reference path and remains pending independent review.
