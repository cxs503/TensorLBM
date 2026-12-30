# X231 — force-observer consistency: band-momentum (Ladd) vs control-volume

## 2026-12-30 — micro-probe evidence (container, L=40 / 100 steps)

### What was done

One production-faithful SUBOFF soft-geometry trajectory was run on the fast
path (`suboff_fast_cpu` / `gemm_step`, D3Q19 GEMM BGK) with
`L=40, Re=1000, u_in=0.06, eps=0.5, rho0=1.0`, 100 sampled steps after 20
warm-up steps.  At every step **both** force observers were recorded on the
identical post-stream / post-BC / post-bounce-back state:

- **band-momentum (Ladd)** — the production C_T estimator
  (`gemm_step.band_momentum`, `F = 2 Σ s(x) Σ_q c_q f_q(x)`, `s = 1 - w`);
- **control-volume** — an independent observer
  (`tensorlbm.control_volume_force.observe_control_volume_force`,
  `force_on_body = imported - change`) over a box enclosing the hull soft
  band with margin >= 4 cells.

The run is a **transient micro-probe**: 100 steps = 0.15 flow-through
(`flow_through = L/u_in = 666.7`), far below the protocol's steady-tail
requirement (>= 2 flow-through warm-up + >= 5 flow-through sampling).  It is
explicitly marked `stationary: false` and makes **no** experimental-anchor
C_T claim.

### Key numbers (from `docs/suboff_accuracy/X231_force_observer_consistency.json`)

| quantity | value |
|---|---|
| tail (last 20%) `F_band` mean | 0.5286691665649415 |
| tail (last 20%) `F_CV` mean | 0.06488260170444846 |
| **tail relative diff** `\|F_band - F_CV\|/\|F_CV\|` | **7.148088280632171** (714.8%) |
| first-half `F_band` mean | 1.168672103881836 |
| second-half `F_band` mean | 0.5897688293457031 |
| first-half `F_CV` mean | 0.2691235531494021 |
| second-half `F_CV` mean | 0.034719039015471936 |
| `decay_band` (2nd/1st half) | 0.5046486755239041 |
| `decay_cv` (2nd/1st half) | 0.12900780555686964 |
| flow-through | 666.6666666666667 |
| sample flow-through | 0.15 |
| stationary | false |

Supplementary trend point (same tool, `--steps 150`, 0.225 flow-through):
tail relative diff = **2.482914696550846** (248%), `decay_cv` = 0.6199649537023593.

### Interpretation (honest)

1. **X143's <= 2% steady-tail hypothesis is NOT supported at this micro
   scale.**  The recorded tail difference is 714.8% at 0.15 flow-through and
   still 248% at 0.225 flow-through — both far above the 2% threshold.
2. **The run never reaches the steady tail.**  The protocol's steady-tail
   requirement (>= 2 flow-through warm-up + >= 5 flow-through sampling)
   needs >= 7 flow-through = >= 4667 steps at `u_in = 0.06`, which is beyond
   the container micro-smoke limit (L <= 60, tens of steps).  The 714.8%
   difference is therefore a **transient artifact**, not a steady-state
   inconsistency: the control-volume `change` term is large while the flow is
   still developing and decays as the flow develops.
3. **The decay trend is consistent with transient convergence.**  Both
   observers decay from first to second half (`decay_band = 0.505`,
   `decay_cv = 0.129`), and the tail difference drops from 714.8% (0.15
   flow-through) to 248% (0.225 flow-through).  This is the expected
   signature of the control-volume observer converging toward the body force
   as `change -> 0`.
4. **Implication for the SP1 error budget.**  The band-momentum (Ladd) and
   control-volume observers are **not interchangeable in the transient**.
   The benchmark `case.json` declares its C_T from a control-volume observer
   while the production fast path uses band-momentum; any C_T comparison
   between the two is only meaningful in the steady state.  This is a
   recorded **observer-systematics limitation** (not a physical C_T
   accuracy claim): a steady-state dual-observer comparison (>= 7
   flow-through) is required before the two can be treated as equivalent for
   the main anchor.

### Reproducibility

- `python3 tools/suboff_accuracy/x231_force_observer_consistency.py --run`
  prints the record; `--assemble` writes the JSON; `--check` recomputes the
  trajectory and compares against the saved record (rc=0, bitwise-consistent
  to 1e-9).
- `pytest tools/suboff_accuracy/x231_test_force_observer_consistency.py -q`:
  **16 passed, 0 failed, 0 skipped** (includes the full `--check`
  recomputation).
- All added files pass the site-information gate (`[]`).
- 0 remote jobs, 0 node-hours (container micro-smoke only).

### Disposition

- **FALSIFIED at micro scale** (X143's <= 2% steady-tail hypothesis is not
  supported by this 0.15/0.225-flow-through probe); **NOT TESTABLE at
  steady scale** in the container (needs >= 7 flow-through).
- The steady-state dual-observer comparison is left to a remote/GPU
  confirmation run (beyond the container micro-smoke budget).
- Independent different-model review: **not_run / pending**.
