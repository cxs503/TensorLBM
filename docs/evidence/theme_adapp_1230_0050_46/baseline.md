# Convective outlet history contract (baseline)

## 1. Case and contract

The case is a real-valued D3Q19 population state of shape `(19, 3, 4, 5)` with `tau=0.8` and a convective outlet speed of `0.05`. The previous outlet face must be a finite, dense, real floating-point tensor on the state device with shape `(19, 3, 4, 1)`. The standalone boundary phase, the eager differentiable step, and the GEMM differentiable step are checked independently.

## 2. Method

Baseline mode emulates the former shape-only check. Fixed mode calls the three public entry points. Valid outputs are compared bitwise with references assembled independently from collision, streaming, and the explicit outlet recursion. Six FP64 directional derivatives use autograd and a centered finite difference with `h=1e-5`; the predeclared limit is `1e-6` relative error.

## 3. Results

- invalid rejected: 30/60
- contract errors: 6/60
- invalid accepted: 30
- low-level errors: 24
- valid bitwise equal: 18/18
- AD/FD pass: 6/6
- maximum gradient relative error: 3.021805e-12

| Invalid case | Accepted | Contract error | Low-level error |
|---|---:|---:|---:|
| complex | 6 | 0 | 0 |
| bool | 0 | 0 | 6 |
| integer | 6 | 0 | 0 |
| nan | 6 | 0 | 0 |
| positive_infinity | 6 | 0 | 0 |
| negative_infinity | 6 | 0 | 0 |
| meta | 0 | 0 | 6 |
| list | 0 | 0 | 6 |
| wrong_shape | 0 | 6 | 0 |
| sparse | 0 | 0 | 6 |

| Path | Dtype | Bitwise equal | Maximum absolute difference |
|---|---|---:|---:|
| apply | torch.float64 | 3/3 | 0.000000e+00 |
| apply | torch.float32 | 3/3 | 0.000000e+00 |
| eager | torch.float64 | 3/3 | 0.000000e+00 |
| eager | torch.float32 | 3/3 | 0.000000e+00 |
| gemm | torch.float64 | 3/3 | 0.000000e+00 |
| gemm | torch.float32 | 3/3 | 0.000000e+00 |

| Path | Direction | AD | FD | Relative error |
|---|---|---:|---:|---:|
| apply | uniform | -7.048021042749e-03 | -7.048021042741e-03 | 1.204556e-12 |
| apply | wave | 3.222391069612e-03 | 3.222391069606e-03 | 1.927910e-12 |
| eager | uniform | -7.048021042749e-03 | -7.048021042737e-03 | 1.802035e-12 |
| eager | wave | 3.222391069612e-03 | 3.222391069604e-03 | 2.363826e-12 |
| gemm | uniform | -7.048021042749e-03 | -7.048021042740e-03 | 1.352726e-12 |
| gemm | wave | 3.222391069612e-03 | 3.222391069602e-03 | 3.021805e-12 |

## 4. Figures

No field map is applicable: this is a tensor-contract and discrete-adjoint audit, not a physical-field validation case. The quantitative evidence is the tabulated raw JSON rows and hashes.

## 5. Notes and limits

The former check accepted complex, integer, and non-finite histories, while boolean, meta-device, list, and sparse inputs leaked low-level exceptions. Validation reads a detached value only and therefore preserves a legal history tensor's autograd connection. Real floating-point dtypes may be promoted by the existing arithmetic; the device must match. This audit does not claim physical validation of a new flow regime.

## 6. Error judgment

All 18 valid forward comparisons have zero absolute difference, and the maximum AD/FD relative error is 3.021805e-12, below both the `1e-6` contract limit and 3%. There is no experimental or literature baseline for this input-contract audit, so no physical-error percentage is claimed.
