# theme-adapp-1230-1627-78 — checkpointed first-order AD/FD evidence audit

## 1. Case and contract

The audited case is the default checkpointed SUBOFF bare-hull gradient path at L=12, 20 steps, FP64, Re=1000, with four shape parameters and two solver routes. The engineering contract is numerical gradient evidence for later geometry optimization; it is not an experimental drag validation.

| item | value |
|---|---|
| grid / steps | L=12 / 20 |
| precision / Re | FP64 / 1000 |
| solvers | gemm, eager |
| checkpoint arms | true, false |
| parameters | r_over_l, l_over_d_mult, nose_len_mult, stern_len_mult |
| central-difference step | 1e-4 |

## 2. Method

The auditor reran four AD cases and sixteen raw loss samples forming eight central-difference derivatives through the target probe, recomputed every archived derived field, bound the source and archived JSON by SHA-256, and applied 24 predeclared single-concept mutations plus four legal controls. The old gate and the strict gate were evaluated on identical in-memory payloads.

## 3. Results

| metric | result |
|---|---:|
| independently rerun AD rows | 4/4 |
| independently rerun FD raw loss samples | 16/16 |
| archived FD derivatives matched | 8/8 |
| reproduction max relative difference | 0.000e+00 |
| old-gate false accepts | 24/24 |
| strict-gate mutation rejections | 24/24 |
| strict-gate legal controls accepted | 4/4 |
| worst archived AD/FD relative error | 3.025e-06 |

The old gate accepts mutations to configuration, AD raw values, hashes, bitwise summaries, case flags, and source binding because it recomputes only a subset of AD/FD row errors. The strict gate rejects all 24 by binding the summary to independently reproduced raw rows and recomputing all derived fields.

### Severity-ranked findings

| severity | finding | evidence |
|---|---|---|
| high | old gate accepts semantically corrupted gradient evidence | M01-M24: 24/24 old-gate accepts, 24/24 strict rejections |
| high | target archive omits raw FD loss-plus/loss-minus samples | 8 derived FD values are archived; 16 raw samples exist only after rerun |
| medium | old gate ignores loss bitwise, hashes, source binding, and case flags | M09-M21 and M24 |
| low | platform/library metadata are non-gating | legal controls C03-C04 accepted by both gates |

## 4. Figure

No flow-field cloud is produced because this task audits scalar gradient evidence rather than running a new flow-field production case. The published progress report embeds a bar chart comparing old-gate and strict-gate acceptance over the 24 mutations and four controls.

## 5. Limitations

The reproduction is L=12/20 steps and does not establish grid convergence, experimental drag accuracy, or engineering usability. The archived target JSON omits FD loss-plus/loss-minus rows; the strict gate therefore requires the separately archived raw reproduction file. Platform and library metadata are non-gating and may be generalized without changing the numerical verdict.

Independence limitations: the auditor reran the same solver and used its central finite difference as the numerical reference; this is an independent evidence-chain audit, not an independent physics implementation or experimental validation. Not run: the full repository test suite, production-scale SUBOFF, grid/time-step convergence, and experimental drag comparison.

## 6. Error judgment and disposition

Whether the AD/FD numerical error is <3%: **yes**; the worst relative error is 3.025e-06. The reference is a central finite difference of the same solver, not an experiment, so this is numerical consistency evidence only.

Overstated claim to avoid: the target `all_pass` flag establishes only partial internal consistency; it must not be read as independent gradient validation or engineering acceptance.

Disposition: **request changes** to the target evidence gate. The strict auditor is implementation-complete and pending independent verification; it does not certify SUBOFF engineering acceptance.
