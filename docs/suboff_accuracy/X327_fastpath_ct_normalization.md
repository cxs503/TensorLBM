# X327 — independent audit of the fast-path C_T normalisation family

## 2027-01-01T04:25:00Z — preregistered audit complete (pending independent review)

- Prereg `prereg/X327.json` written 2027-01-01T04:22:30Z (before any run); HYPOTHESES.jsonl row appended.
- Scope: static AST scan + independent numeric recomputation of the four production
  fast-path modules; **0 solver steps, 0 remote jobs, 0 GPU, 0 node-hours**.
- Tool: `tools/suboff_accuracy/x327_fastpath_ct_normalization.py` (+ test, 7 cases pass).
- Evidence: `docs/suboff_accuracy/X327_fastpath_ct_normalization.json`.

## Headline

**The entire fast-path C_T normalisation family uses the cylinder area `S = pi*D*L = 2*pi*r_over_l*L^2`**
(0.3665802396254134·L²), **NOT** the SP0-frozen analytic bare-hull wetted area
`S = 0.31576485088492634·L²` (= 5.991554683620843 m² at L=4.356 m).  The resulting
C_T is **systematically 13.862% lower** than the analytic-basis C_T; the correction
ratio is **1.160927945583803**.

## Module-by-module verdict

| module | defines `drag_coefficient` | normalisation | route |
|---|---|---|---|---|
| `suboff_fast_cpu` | yes (function) | `S = pi*D*L = 2*pi*r_over_l*L^2` | own |
| `suboff_fast_dist` | no | — | imports `drag_coefficient` from `tensorlbm.suboff_fast_cpu` |
| `suboff_ad` | yes (method on `SuboffAdConfig`) | `S = pi*D*L = 2*pi*r_over_l*L^2` | own |
| `suboff_ad_shard` | no | — | calls `cfg.drag_coefficient(...)` (cfg = `SuboffAdConfig` from `suboff_ad`) |

All four modules therefore normalise on the cylinder area.  The two defining modules
carry the `2*pi` constant in the denominator (`pidl_constant = 6.283185307179586`).

## Key numbers (independent recomputation, no module import)

- `S_analytic/L^2 = 0.31576485088492634` (SP0-frozen; = 5.991554683620843 m² / 4.356²)
- `S_pidl/L^2 = 0.3665802396254134` (= 2·π·r_over_l, r_over_l = 1/(2·8.57))
- `S_pidl / S_analytic = 1.160927945583803` (πDL is 16.093% larger)
- `C_T_pidl / C_T_analytic = 0.8613799020034133` (C_T is 13.862% lower)
- `rel_err_pct = -13.862009799658672` (fast-path C_T vs analytic-basis C_T)
- `correction_ratio_closed = 1.1609279455838029`; `ratio_rel_diff = 0.0` (≤1e-12)

## Fail-closed correction tool

`correct_ct(ct_pidl, r_over_l, L, u_in, rho0)` maps a πDL-basis C_T to the analytic
basis: `C_T_analytic = C_T_pidl * (2*pi*r_over_l / S_ANALYTIC_L2)`.  The ratio is
independent of `L` (both areas scale as `L^2`).  Fail-closed contract:
- `ct_pidl` may be any finite real (the production `drag_coefficient` accepts either
  sign of the force; a negative/zero C_T is a legal input to the linear correction);
- `r_over_l`, `L`, `u_in`, `rho0` must be finite positive reals — non-finite,
  non-positive, boolean or non-numeric values raise `ValueError`.

All 12 geometry fail-closed probes (nan/inf/-1/0/True/"x" × r_over_l/L) are rejected;
`ct_pidl=-1.0` is accepted and corrected to `-1.1609279455838029`.

## Interpretation for the confirmation run

The confirmation run (SP1) will use the fast-path family.  Any C_T reported by
`suboff_fast_cpu` / `suboff_fast_dist` / `suboff_ad` / `suboff_ad_shard` must be
multiplied by **1.160927945583803** before comparison with the experimental
`C_T_exp = 0.003142` (AFF-1, Re_L = 1.1647e7).  Without this correction the fast-path
C_T is biased low by 13.862% — well outside the 5% main gate.

## Verification

- `python3 -m pytest tools/suboff_accuracy/x327_test_fastpath_ct_normalization.py -v`
  → **7 passed, 0 failed, 0 skipped** (1 third-party deprecation warning).
- `python3 tools/suboff_accuracy/x327_fastpath_ct_normalization.py` → rc=0, writes
  `docs/suboff_accuracy/X327_fastpath_ct_normalization.json`.
- Strict site scans: **3/3 files `[]`**; `py_compile` rc=0; `git diff --check` rc=0.

## Independence limitations

- Same executor and working-tree context as the audited modules; no second model
  independently reproduced the numbers.  Status: **待独立复核**.
- No solver step, no physical C_T validation, no stationarity claim — this is a
  normalisation-contract audit only.
