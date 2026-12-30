# Predeclared experiment plan — theme-adapp-1230-1729-18

## Decision and alternatives

The hard-mask input contract must fail closed with `ValueError` before collision for every invalid geometry tensor. Two alternatives were compared:

1. keep the existing dtype/shape/device-only validator;
2. add an explicit dense-strided/non-nested guard before shape inspection.

## Hypothesis

Sparse COO, sparse CSR, and nested boolean masks currently leak `RuntimeError` from the public GEMM AD step. Adding a layout/`is_nested` guard will convert all three to `ValueError` before `_collide_step`, while a valid strided mask will remain bitwise identical in forward, probe, VJP, and HVP results.

## Metrics and predeclared thresholds

- invalid cases: 3/3 natural calls raise `ValueError`;
- invalid cases: 3/3 raise `ValueError` when `_collide_step` is replaced by a sentinel;
- valid-mask SHA256 tree: identical to the pre-fix baseline;
- valid mask vs equivalent fluid weight: bitwise identical forward/probe/VJP/HVP;
- regression tests: at least 12 passed;
- one-click audit: `--require-fixed` exit code 0.

No tolerance is adjusted after observing results.

## Baseline and control

The baseline is the validator at the starting commit. The valid-mask control is the same deterministic `4×4×4` boolean mask evaluated before and after the change; the equivalent fluid-weight path is an independent in-repo numerical control.

## Variables and confounders

Changed variable: the mask-layout guard only. Controlled variables: source revision except for the guard, deterministic population seed, `float64`, `tau=0.8`, single-thread execution, mask values, loss, VJP upstream, and HVP direction. Exception type and tensor hashes are exact observations, not timing measurements.

## Repetition rationale

The contract is deterministic. One baseline and one fixed audit are sufficient for exception identity and bitwise hashes. The invalid cases are additionally exercised through BGK, MRT, and cumulant collisions to cover dispatch branches; no statistical inference is intended.

## Environment and resource limits

Container CPU only; `19×4×4×4` populations; one thread; no remote physical simulation. The combined regression suite is queued because it exceeds the local short-test policy. Remote usage is limited to one short test job.

## Analysis and interpretation limits

Analysis uses exact exception classes, pre-collision sentinel results, and SHA256 equality. The reference is the existing in-repo GEMM/weight implementation, not experimental SUBOFF data. This task repairs an input contract; it does not claim engineering accuracy or independent verification.
