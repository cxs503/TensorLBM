# Independent audit of the archived SUBOFF AD sensitivity evidence

## 1. Case and configuration

The case is the bare-hull SUBOFF drag coefficient from rest on the small structured grid. Seven geometry axes are differentiated. The audit uses the real solver, not a surrogate.

| field | value |
|---|---:|
| L | 12.0 |
| steps | 50 |
| dtype | float64 |
| solver | gemm |
| Re | 1000.0 |
| inlet speed | 0.06 |
| FD absolute step | 0.0001 |

## 2. Method

A baseline rollout supplies the drag normalisation and two independent AD backward passes. For every axis, fresh positive and negative geometries are rolled out under `no_grad`; the central difference is recomputed from those raw losses. The strict gate checks finite values, exact repeated AD, FD recomputation, drag normalisation, rankings, configuration, hashes and the frozen archived result.

## 3. Results

| parameter | AD pass 1 | AD pass 2 | FD from raw losses | relative error |
|---|---:|---:|---:|---:|
| r_over_l | -92.188223966879605 | -92.188223966879605 | -92.188513598405734 | 3.1417311639419417e-06 |
| sail_scale | 0 | 0 | 0 | 0 |
| fin_scale | 0 | 0 | 0 | 0 |
| l_over_d_mult | -3.1919901110719642 | -3.1919901110719642 | -3.1919908818700549 | 2.4147878838436408e-07 |
| nose_len_mult | -0.091762798365896361 | -0.091762798365896361 | -0.091762797551631081 | 8.8735882288700824e-09 |
| stern_len_mult | -0.23189510722569501 | -0.23189510722569501 | -0.23189512107890664 | 5.9739125036062249e-08 |
| sail_x_mult | 0 | 0 | 0 | 0 |

Baseline Cd: `7.3630957250792619`. Maximum AD/FD relative error: `3.1417311639419417e-06` against the predeclared `1e-3` limit. The independent rerun differs from the frozen archive by at most `1.7763568394002505e-11` in absolute value; the separate legacy-script reproduction is required to be bit-exact.

## 4. Adversarial evidence check

The historical raw-value 5% rule accepted `16/16` predeclared corruptions. The historical stored-summary rule accepted `16/16`. The strict gate rejected `16/16`.

The separate legacy-script reproduction is bit-exact against the frozen archive: `True`, maximum absolute difference `0`.

## 5. Limits

This is a small-grid startup-transient gradient audit. It does not establish steady SUBOFF resistance accuracy or an engineering optimisation priority. Hashes detect accidental or single-artifact tampering; authenticity still requires an externally trusted run anchor. The result is pending independent review and does not replace professional engineering review.

## 6. Reproduction

```bash
PYTHONPATH=src python tools/theme_adapp_1230_0339_27_m36124_audit.py run --L 12.0 --steps 50 --threads 1 --out-dir docs/theme-adapp-1230-0339-27
PYTHONPATH=src python tools/theme_adapp_1230_0339_27_m36124_audit.py check --raw docs/theme-adapp-1230-0339-27/raw_audit.json --results docs/theme-adapp-1230-0339-27/results.json
```
