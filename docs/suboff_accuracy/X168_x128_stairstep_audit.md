# X168 — independent audit of the X128 stair-step experiment

## 1. Case and reference qualification

This audit reruns the X128 production SUBOFF micro-cases at Re=1000, u_in=0.06, L=20/30/40 lattice units, eps=1e-6/0.5, 500 steps, and 200 warm-up steps. These are diagnostic micro-runs, not AFF-1 main-anchor calculations. No experimental drag reference is used; the frozen main-anchor value is therefore not compared and no `<3%` accuracy claim is made.

## 2. Method

Every force sample is retained. The X128-style coefficient is independently recomputed from the final logged sample, while a second coefficient uses the mean of the last 50 samples. Stationarity is recomputed from the streamwise domain length with the frozen protocol: at least 2 flow-through warm-up, at least 20% sampling, two-half mean difference at most 2%, trend at most 1%, and at least 8 complete flow-through blocks for CI95. A period-2 diagnostic compares odd/even tail means. Power-law exponents are fitted under hard, soft, and symmetric relative-difference denominators with leave-one-out slopes.

## 3. Results

| L | eps | C_T X128-style | C_T dense tail | relative change | FTT total | warm-up FTT | complete FTT blocks | stationary | period-2 amplitude (%) |
|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|
| 20 | 1e-06 | 18.99371129 | 0.09781066958 | 99.485% | 0.35 | 0.1 | 0 | 未定常 | 19522.8 |
| 20 | 0.5 | 0.4648795057 | 0.4642217545 | 0.141489% | 0.35 | 0.1 | 0 | 未定常 | 0.0144925 |
| 30 | 1e-06 | 41.41349769 | 0.0812252407 | 99.8039% | 0.233333 | 0.0666667 | 0 | 未定常 | 51081.8 |
| 30 | 0.5 | 0.280497752 | 0.2771677691 | 1.18717% | 0.233333 | 0.0666667 | 0 | 未定常 | 0.0231292 |
| 40 | 1e-06 | 57.6663488 | 0.07496545496 | 99.87% | 0.175 | 0.05 | 0 | 未定常 | 77023.3 |
| 40 | 0.5 | 0.2076645757 | 0.2082046085 | 0.260051% | 0.175 | 0.05 | 0 | 未定常 | 0.0678556 |

All 6/6 cases are 未定常. The largest dense-tail relative change from the X128-style value is 99.87%. The hard-geometry period-2 amplitude exceeds 100% of the tail mean in 3/3 hard cases.

| relative-difference denominator | p | R² | L for 2% | leave-one-out p |
|---|---:|---:|---:|---|
| hard_denominator | -0.031451489 | 0.92057886 | null | -0.0110834, -0.0305452, -0.0443535 |
| soft_denominator | -2.8227564 | 0.99030422 | null | -2.20694, -2.79535, -3.21284 |
| symmetric_denominator | -0.062023125 | 0.92129001 | null | -0.0220525, -0.0602446, -0.0873423 |

The p range across denominators is 2.7913049; signs are [-1, -1, -1].

### Reproduction of the prior X128 table

| case | prior X128 C_T | X168 final-sample C_T | relative difference |
|---|---:|---:|---:|
| L20_eps1e-06 | 18.993708 | 18.99371129 | 1.73307e-05% |
| L20_eps0.5 | 0.693105 | 0.4648795057 | 32.928% |
| L30_eps1e-06 | 41.410301 | 41.41349769 | 0.00771955% |
| L30_eps0.5 | 0.448583 | 0.280497752 | 37.4703% |
| L40_eps1e-06 | 57.683338 | 57.6663488 | 0.0294525% |
| L40_eps0.5 | 0.35812 | 0.2076645757 | 42.0126% |

The three hard-case values reproduce the prior table within 0.0294525%, but the three soft-case long-run values differ by 32.928–42.0126%.

### Preregistered default-setting reproduction

A predeclared follow-up ran the unchanged X128 helper at its actual defaults (70 steps, 20 warm-up). The prediction that these defaults would reproduce the prior soft-case table was falsified 3/3.

| case | default C_T | prior X128 C_T | relative difference |
|---|---:|---:|---:|
| L20_eps0.5 | 1.091500932 | 0.693105 | 57.4799% |
| L30_eps0.5 | 0.7240897643 | 0.448583 | 61.4171% |
| L40_eps0.5 | 0.4779865889 | 0.35812 | 33.4711% |

Default-setting differences span 33.4711–61.4171%; the prior soft-case table is therefore not reproduced at either the documented 500/200 setting or the tool defaults.

## 4. Figure

The published report embeds a two-panel figure: X128-style versus dense-tail C_T, and the hard-case period-2 amplitude. No field cloud is produced because this audit retains force histories only, not population fields.

## 5. Limitations and failure modes

The audit uses the same production solver kernel as X128; independence is in the evidence reconstruction and acceptance logic, not in the numerical kernel. The runs are short transients at Re=1000 and cannot establish main-anchor accuracy or a production geometry-error exponent. The prior X128 table is used only as a reproducibility target, not as an experimental reference.

## 6. Error judgment and disposition

There is no qualified experimental baseline for these micro-runs, so the `<3%` question is not applicable. The relevant errors are internal: independent C_T recomputation from raw force is exact to the declared 1e-12 relative tolerance, while the X128 final-sample coefficient differs from the dense-tail coefficient by up to the percentage reported above. Request changes to the X128 H5 conclusion: the six runs are 未定常, three hard runs contain a dominant period-2 force mode, the prior soft-case table is not reproduced, and the geometry-error extrapolation is not supported. Status: 待独立复核。
