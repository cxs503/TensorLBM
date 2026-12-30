# X202 — adversarial audit of the X195 H4 boundary harness

## Scope and reference qualification

- Target commit: `8bff68eac83683b174d4386232c6029381a9c400`.
- Target tool SHA-256: `0ef9cc33f2fa7625d6fed9dce84a483dade613c6963c8fb707c3c0e3720f6e3d`.
- Target result SHA-256: `13a712f2c29c17307a5f4dfae9e10a13578ca4bb3f111216caf2dca306c62603`.
- This is a harness/evidence audit, not a stationary physical C_T or engineering acceptance result.
- The experimental SUBOFF anchor is not used because every micro arm is unstationary and the reduced X195 replay has no per-step force history.

## Method

1. Parse `run_variant` and enumerate every load of `variant`.
2. Replay the real X195 harness at L=20, 40 steps, 10 warm-up steps for all three named variants.
3. Replay baseline plus two real X120 boundary operators at L=20, 80 steps, 20 warm-up steps through the production wall-model runner.
4. Bind target/prereg hashes and reject semantic evidence mutations with a fail-closed gate.

## Results

| Evidence | Value |
|---|---:|
| X195 `variant` load count | 1 |
| X195 `variant` only in `tag` | True |
| X195 archived max abs C_T delta | 0 |
| X195 reduced max abs C_T delta | 0 |
| X120 real max abs C_T delta | 0.014946102615833845 |
| H4 confirmed by X195 | False |

### Real X120 boundary replay

| Variant | C_T mean | Stationary | Max abs delta vs baseline |
|---|---:|---|---:|
| baseline | 0.2707864514277431 | 未定常 | 0 |
| equilibrium_inlet | 0.27898670621645461 | 未定常 | 0.014946102615833845 |
| full_zero_gradient_outlet | 0.27037724478749425 | 未定常 | 0.0040631184097746353 |

## Findings

- **HIGH X202-F1 — X195 variant is inert**: variant has one load and it is only the tag keyword; no config or solver argument carries it.
- **HIGH X202-F2 — X195 zero difference is reproduced without boundary changes**: Three real reduced X195 arms have identical C_T; archived full-scale arms are also identical except tag/timing.
- **HIGH X202-F3 — Real boundary variants change production C_T**: X120 production replay has nonzero baseline-to-variant C_T series deltas.
- **INFO X202-F4 — No stationary physical C_T is claimed**: All real X120 arms fail the protocol stationarity preconditions; reduced X195 has no per-step history.

## Limitations

- Same executor and repository; different-model independent review remains required.
- Reduced X195 replay diagnoses harness behavior only and is not a grid-convergence or experimental-accuracy result.
- X120 uses the production wall-model runner, not the X195 fast CPU runner; the distinguishing fact is that real boundary operators are active.
- No remote or accelerator job was used.

## Disposition

**REQUEST_CHANGES_TO_X195**. Do not use its zero-difference result as H4 evidence or as an SP1 error-budget input. The real boundary-operator replay falsifies the claimed confirmation; independent review remains required.
