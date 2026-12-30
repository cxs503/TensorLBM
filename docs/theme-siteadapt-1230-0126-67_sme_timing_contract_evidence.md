# SME GEMM timing-availability contract evidence

These are scripted control-flow probes, not performance measurements.

| Benchmark | Phase | Position | Rejected | Calls | Message |
|---|---|---|---:|---:|---|
| fp64 | warmup | first | True | 1 | route became unavailable during warmup |
| fp64 | warmup | later | True | 2 | route became unavailable during warmup |
| fp64 | timing | first | True | 2 | route became unavailable during timing |
| fp64 | timing | later | True | 3 | route became unavailable during timing |
| bf16 | warmup | first | True | 1 | route became unavailable during warmup |
| bf16 | warmup | later | True | 2 | route became unavailable during warmup |
| bf16 | timing | first | True | 2 | route became unavailable during timing |
| bf16 | timing | later | True | 3 | route became unavailable during timing |

| Benchmark | Route return | Passed | Samples |
|---|---|---:|---:|
| fp64 | None | True | 3 |
| fp64 | True | True | 3 |
| bf16 | None | True | 3 |
| bf16 | True | True | 3 |

Summary: 8/8 failure cases rejected; 4/4 legal controls passed.
