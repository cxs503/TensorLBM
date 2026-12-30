# X169 — Independent adversarial audit of X155 epsilon C_T normalization

- Disposition: **REQUEST_CHANGES** to X155 absolute C_T and evidence gate. Status **待独立复核**.
- Target: X155 commit `fc767a850`; five production micro-arms independently rerun.
- Scenario: SUBOFF bare-hull soft-geometry epsilon sensitivity; no main-anchor accuracy claim.

## 1. Case and acceptance contract

The frozen X155 case is L=20, Re=1000, u_in=0.06, rho0=1, 100 steps, 20 warmup steps, and eps=0.3/0.5/0.7/1.0 plus one eps=0.5 repeat. The analytic wetted-area ratio is S/L^2=0.315764851302. The canonical coefficient is `C_T = fx / (0.5*rho0*u_in^2*(S/L^2)*L^2)`.

Acceptance requires raw-force reproduction within 1e-6 relative, exact normalization-scale identification, scale-invariant epsilon metrics, rejection of all 12 predeclared mutations by the strict gate, and explicit non-stationary status for every arm.

## 2. Method

The audit calls the production solver directly, writes per-step force files, hashes final/weight fields, independently recomputes C_T, and runs the X155 check against 12 single-defect evidence mutations. The strict gate binds schema, configuration, source hashes, raw histories, stationarity labels, analysis, and payload hash.

## 3. Results

| eps | archived fx | rerun fx | fx rel diff | X155 C_T | canonical C_T | X155/canonical | stationary |
|---:|---:|---:|---:|---:|---:|---:|:---|
| 0.3 | 0.104964733124 | 0.10496473 | 2.976e-08 | 0.332414240188 | 0.461686444706 | 0.72 | 未定常 |
| 0.5 | 0.239271640778 | 0.23927164 | 3.250e-09 | 0.757752611765 | 1.05243418301 | 0.72 | 未定常 |
| 0.7 | 0.481965065002 | 0.48196507 | 1.037e-08 | 1.52634171604 | 2.11991905006 | 0.72 | 未定常 |
| 1.0 | 1.14842128754 | 1.1484213 | 1.085e-08 | 3.63695098679 | 5.05132081499 | 0.72 | 未定常 |
| 0.5 | 0.239271640778 | 0.23927164 | 3.250e-09 | 0.757752611765 | 1.05243418301 | 0.72 | 未定常 |

- Maximum force reproduction difference: **2.976e-08**.
- X155/canonical ratio range: **0.72 … 0.72**; expected qL^2=**0.72**.
- Absolute normalization bias: **-28%**.
- Relative epsilon metrics unchanged: **True**; p=1.97678540389.
- Tail samples per arm: **[1]**; all **5/5** arms are未定常.
- Mutation campaign: X155 false accepts **11/12**; strict rejections **12/12**; canonical positive controls accepted **1/1**.

## 4. Severity-ranked findings

### X169-F1 — HIGH — Absolute C_T omits dynamic pressure and lattice length squared

X155 C_T / canonical C_T = 0.72 for all five arms; absolute bias is -28%.

### X169-F2 — MEDIUM — X155 check is fail-open for configuration, stationarity, hashing, and formula mutations

11/12 predeclared mutations accepted by X155; strict gate rejects 12/12.

### X169-F3 — MEDIUM — The reported tail mean is one sample and every arm is transient

Each 11-point logged history contributes one tail sample; warmup=0.06 FTT and sampling=0.24 FTT.

### X169-F4 — LOW — The target evidence does not bind raw histories or source identities

The original X155 JSON has summary forces only and no source hashes; X169 retains raw histories and SHA256 bindings.

## 5. Claim boundary and checks not run

The common erroneous positive scale cancels from relative epsilon comparisons, so the +994.10% ladder and p≈1.9768 remain arithmetically unchanged. The absolute C_T values must not be reused. Because every arm is transient and the tail statistic has one sample, the result does not establish a steady effective-hull displacement law.

Physical error against the frozen AFF-1 anchor is **not evaluated**; the answer to “within 3%?” is **not evaluated**, not passed. Remote computation, grid refinement, long-run stationarity, and different-model verification were not run.

## 6. Reproduction

```bash
PYTHONPATH=$PWD/src python3 tools/suboff_accuracy/x169_x155_normalization_audit.py --run
PYTHONPATH=$PWD/src python3 tools/suboff_accuracy/x169_x155_normalization_audit.py --check
PYTHONPATH=$PWD/src python3 tools/suboff_accuracy/x169_x155_normalization_audit.py --gate
PYTHONPATH=$PWD/src python3 -m pytest -q tools/suboff_accuracy/x169_test_x155_normalization_audit.py
```
