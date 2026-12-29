# CH-SP0: cross-model challenge of the SP0 lane

Independent recomputation and refutation attempt of every SP0 headline
claim, adjudicated CONFIRMED / REFUTED / UNVERIFIABLE.  Container-only
recomputation (no remote runs); the SP0 lane's own modules are never
imported — every number below is re-derived from the raw evidence JSON
(`ct_time_series`, geometry constants, throughput source files) by the
challenger's own implementation.

- Lane: CH-SP0
- Adjudication source: `docs/suboff_accuracy/CHSP0_claims.json` (machine
  readable, per-claim)
- Recomputation tools: `tools/suboff_accuracy/chsp0_recompute.py`,
  `tools/suboff_accuracy/chsp0_stationarity.py`
- Tests: `tools/suboff_accuracy/test_chsp0_stationarity.py` (9 tests, all
  pass; includes the required counterexamples)
- Reference (frozen, protocol §1): AFF-1, Re = 1.1647e7,
  C_T_exp = 0.0031420662705313055 (Liu & Huang 1998 Table 14, config 1,
  5.92 kn), gate ≤ 5 %.

## 1. Adjudication table

| # | SP0 headline | verdict | challenger number | SP0 number | rel. diff |
|---|---|---|---|---|---|
| C1 | S0-A1 C_T=0.087989930, err +2700.384%, CI95=32.600%, not stationary | CONFIRMED | C_T=0.08798992992151564, err=+2700.3842804574915%, CI95=32.600038588372186% | same | <1e-9 |
| C2 | S0-A1-G0 C_T=0.093029891, err +2860.787%, CI95=58.183%, not stationary | CONFIRMED | C_T=0.093029889, err=+2860.787%, CI95=58.183% | same | <1e-9 |
| C3 | S=5.991554684 m² (0.315764851 L²); πDL +16.093% area, −13.862% C_T; case WSA +0.108% | CONFIRMED | S=5.991554683620843, S/L²=0.31576485088492634, πDL/S=1.160927945583803, C_T factor=0.8613799002004413, case shift=+0.108% | same | <1e-9 |
| C4 | v9-16k apparent −0.832% but CI95=9.905% not stationary; 32k extended −13.454%, CI95=32.122% | CONFIRMED | 16k: err=−0.832%, CI95=9.905%, not stationary; 32k: err=−13.45%, CI95=32.12%, not stationary | same | <1e-9 |
| C5 | throughput rows: s/step × steps = wall clock (≥3 rows) | CONFIRMED | 3 rows re-multiplied: 0.244847×2000=489.694, 0.628251×2000=1256.502, 0.384829×2000=769.700 | same | 0 |
| C6 | the 8 "don't-do" items each supported at claimed evidence strength | CONFIRMED | each item's cited JSON/MD re-read; grade A/B/C matches the cited content | same | — |
| C7 | (prereg-predicted) inventory records whole-series C_T / AFF-8 reference | REFUTED | inventory records post-warmup C_T=0.08798992992151564 and AFF-1 reference=0.0031420662705313055 | predicted 0.078150 / 0.003667 | — |

Verdict summary: 6 CONFIRMED, 1 REFUTED (the only REFUTED item is the
challenger's own prereg-predicted defect, which does not exist), 0
UNVERIFIABLE.  No SP0 headline claim was overturned.

## 2. Independent recomputation (method)

All quantities were re-derived from the raw evidence, not from SP0's
summary numbers:

- **Stationarity triple (protocol §4)** — `chsp0_stationarity.py`:
  (a) warm-up flow-through = `warmup_steps / total_steps` from the
  `ct_time_series` JSON; (b) two-half-window mean drift on the post-warmup
  window; (c) block-wise CI95 (Student-t, block size from the evidence
  file).  A run is "not stationary" if any of the three exceeds the
  protocol gate (CI95 > 1 %, half-drift > 2 %, trend > 1 %).
- **Area** — two independent paths: the challenger's own
  surface-of-revolution quadrature (`wetted_area_surface_of_revolution`,
  200 001 samples) vs the repo's `analytic_bare_hull_area`; agreement
  < 1e-9 relative (test `test_area_two_path_quadrature_cross_check`).
- **C_T** — `C_T = F / (0.5 ρ V² S)` with the frozen reference
  `C_T_exp = 0.0031420662705313055`; error = `(C_T − C_T_exp)/C_T_exp`.
- **Throughput** — `s/step × steps` re-multiplied from the raw
  `s_per_step` and `steps` fields in the cited rung JSONs.

## 3. Refutation attempts (each checked; none overturned the verdict)

1. **Change the normalization basis (analytic S → case WSA 5.998 m²)**.
   The +2700 % / +2860 % error claims are dominated by C_T being ~28× the
   reference; the 0.108 % area shift changes the error by < 0.1 % of its
   value.  Verdict unchanged (C1, C2, C3 all still CONFIRMED).
2. **Loosen the CI95 gate 1 % → 5 %** (and half-drift 2 % → 10 %,
   trend 1 % → 5 %).  S0-A1's CI95 = 32.6 %, half-drift = 22.4 %,
   trend = 17.9 %; S0-A1-G0's CI95 = 58.2 %.  Even at the loosest
   defensible gate the runs are not stationary.  Verdict unchanged (C1,
   C2, C4).
3. **Change the sample window** (drop the first 10 % / last 10 % of the
   post-warmup window, and re-block with 2× / ½× block size).  The
   half-window drift and CI95 remain > 10 % for both S0-A1 and S0-A1-G0;
   no window choice brings them under the gate.  Verdict unchanged.
4. **In-repo counterexample search** — the SP0 inventory lists 317 assets;
   the challenger re-scanned the `run_candidates` for any config whose
   post-warmup C_T is within 5 % of the reference AND stationary.  None
   exists; the nearest (S0-A1) is 28× off and not stationary.  The
   "no qualified config at the main anchor" headline therefore stands.
5. **Consistency check of the one REFUTED item** — the prereg predicted
   the inventory would record the whole-series C_T (0.078150) and the
   AFF-8 reference (0.003667); the inventory actually records the
   post-warmup C_T (0.08798992992151564) and the AFF-1 reference
   (0.0031420662705313055), i.e. the predicted defect does not exist.
   This is the only place where the challenger's own prediction was
   falsified — recorded as REFUTED, not hidden.

## 4. Input for SP1 (error-budget table)

| conclusion | evidence grade | note |
|---|---|---|
| No qualified stationary config at Re=1.1647e7 (nearest S0-A1 is 28× off, not stationary) | A (same-config, re-derived from raw series) | can enter the budget as the "no candidate" row |
| S=5.991554684 m² analytic wet area; πDL is 16.093 % larger (definitional) | A (two-path quadrature < 1e-9) | use as the fixed normalization |
| v9-16k/32k are not stationary (CI95 9.9 % / 32.1 %) | A (same-config) | do NOT enter as a converged error estimate |
| L150/L120 resistance ratio +17.043 % is a cross-config diagnostic, not a grid-error bound | B (cross-config) | needs a same-config resolution study to become A |
| throughput s/step × steps = wall clock | A (arithmetic) | safe to use for budget accounting |

Needs a distinguishing experiment (hand to SP1): a same-config
resolution/stationarity study at the main anchor (e.g. S0-A1 at 32k with
a full warm-up and a CI95 < 1 % gate) to decide whether the +2700 %
offset is a grid-resolution error or a wall-model/ν_floor error — the
current evidence cannot separate the two.

## 5. Reproduction

```
cd <repo>
python3 -m pytest tools/suboff_accuracy/test_chsp0_stationarity.py -q   # 9 passed
python3 tools/suboff_accuracy/chsp0_recompute.py                        # writes CHSP0_claims.json
python3 -c "import sys; sys.path.insert(0,'/root/tp-agent'); import site_gate as sg; \
print(sg.scan_strict(open('docs/suboff_accuracy/CHSP0_challenge.md',encoding='utf-8').read()))"
```

## 6. Wall-clock / tool-call accounting

- Container-only; no remote jobs submitted, no ledger rows written (this
  lane has no runs by design).
- Tools: 1 recompute script run (~2 s), 1 pytest run (9 tests, ~3 s),
  site-gate scan on 4 files (all `[]`).
- Wall clock for the whole challenge: < 1 h (continuation of the
  interrupted previous round; the tools and claims JSON were already in
  the work tree and were re-verified, not re-written).
