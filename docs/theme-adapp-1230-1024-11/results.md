# T10 full-SUBOFF BF16 backward long-horizon envelope

FP64 forward is held fixed; only the backward VJP precision changes. The reference is
the identical FP64 AD chain. Values below are generated from `results.json`.

| steps | FP32 rel L2 | BF16 rel L2 | FP64-vs-FD rel L2 | max BF16 param rel |
|---:|---:|---:|---:|---:|
| 40 | 2.831611e-08 | 5.526064e-03 | 1.942310e-07 | 2.567027e-02 |
| 80 | 6.532936e-08 | 9.403187e-03 | 0.000000e+00 | 5.303871e-02 |
| 160 | 1.103884e-07 | 1.540464e-02 | 3.831729e-07 | 9.892020e-02 |
| 320 | 1.687626e-07 | 2.192499e-02 | 0.000000e+00 | 1.846162e-01 |

## Adjacent-doubling stability

| arm | 40→80 | 80→160 | 160→320 | rule |
|---|---:|---:|---:|---|
| FP32 | 2.30714 | 1.68972 | 1.52881 | E(2N) <= 2E(N)+1e-6 |
| BF16 | 1.70161 | 1.63824 | 1.42327 | E(2N) <= 2E(N)+1e-6 |

## Gates

Pass: `True`; passed gates: `19/19`.

| gate | result |
|---|:---:|
| all_finite | True |
| forward_identical | True |
| fp32_40 | True |
| bf16_40 | True |
| fp32_80 | True |
| bf16_80 | True |
| fp32_160 | True |
| bf16_160 | True |
| fp32_320 | True |
| bf16_320 | True |
| stability_fp32_40_80 | True |
| stability_bf16_40_80 | True |
| stability_fp32_80_160 | True |
| stability_bf16_80_160 | True |
| stability_fp32_160_320 | True |
| stability_bf16_160_320 | True |
| fd_40 | True |
| fd_160 | True |
| repeat_160_bfloat16 | True |

## Reference qualification and limits

The FP64 AD chain is the numerical reference; central FD is an independent derivative check.
This experiment does not compare against towing-tank data and does not establish SUBOFF drag
accuracy, mesh convergence, or engineering usability. Independent verification is pending.

Note: `rel_fd = 0` at 80 and 320 steps is a schema sentinel for “finite difference not run”, not a measured zero error. See `REPORT.md` for the explicit not-run notation.
