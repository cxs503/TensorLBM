# SME benchmark timed-output witness

- Source commit: `bd1fc369fe53f46d15aca0d8d57002ace55cd5f6`
- Failure injections rejected: 18/18
- Legal controls passed: 6/6
- Canonical benchmarks passed: 2/2

## Failure injections

| Benchmark | Route | Position | Rejected | Calls | Writes |
|---|---|---|---:|---:|---:|
| fp64 | portable | after_probe | True | 2 | 1 |
| fp64 | portable | warmup | True | 1 | 0 |
| fp64 | portable | timed | True | 2 | 1 |
| fp64 | torch | after_probe | True | 2 | 1 |
| fp64 | torch | warmup | True | 1 | 0 |
| fp64 | torch | timed | True | 2 | 1 |
| fp64 | sme | after_probe | True | 2 | 1 |
| fp64 | sme | warmup | True | 1 | 0 |
| fp64 | sme | timed | True | 2 | 1 |
| bf16 | sme | after_probe | True | 2 | 1 |
| bf16 | sme | warmup | True | 1 | 0 |
| bf16 | sme | timed | True | 2 | 1 |
| bf16 | torch_fp32 | after_probe | True | 2 | 1 |
| bf16 | torch_fp32 | warmup | True | 1 | 0 |
| bf16 | torch_fp32 | timed | True | 2 | 1 |
| bf16 | torch_bf16 | after_probe | True | 2 | 1 |
| bf16 | torch_bf16 | warmup | True | 1 | 0 |
| bf16 | torch_bf16 | timed | True | 2 | 1 |

## Canonical smoke

- fp64: available=9/12, max_relative_error=2.303e-17, passed=True
- bf16: available=9/12, max_relative_error=1.672e-06, passed=True
