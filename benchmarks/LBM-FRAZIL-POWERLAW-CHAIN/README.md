# LBM-FRAZIL-POWERLAW-CHAIN

Frazil/grease-ice suspension power-law rheology, full chain, c_v: 0 -> 0.4
(campaign node `p54w30-n08-lbm-frazil-grease`, mission 34372).

Answers the physical question quantitatively: as the ice volume fraction c_v
rises from 0 to 0.4, the effective viscosity grows from mu_w to
5.196 x mu_w (Krieger-Dougherty, phi_max = 0.6) while the hindered settling
velocity decays from v_s0 to 0.0202 x v_s0 (Richardson-Zaki, m = 3.554 at
Re_p = 8.46); the flow capacity of a uniform slurry channel at fixed pressure
gradient collapses to 0.94 % of clear water.

## Files

* `case.json` - predeclared parameters and criteria (a)-(e)
* `run.py` - one-click reproduction; writes `runs/lbm_frazil_powerlaw_chain/results.json`
  and `verdict.json` (zero hand-typed numbers)
* `make_figures.py` - figures from the artifact -> `docs/m34372/figures/`
* `make_report.py` - paper-level report from the artifact -> `docs/m34372/report.md`
* `verdict.json` - PASS/FAIL per criterion (committed)

## Reproduce

```bash
PYTHONPATH=src python3 benchmarks/LBM-FRAZIL-POWERLAW-CHAIN/run.py --out runs/lbm_frazil_powerlaw_chain
python3 benchmarks/LBM-FRAZIL-POWERLAW-CHAIN/make_figures.py
python3 benchmarks/LBM-FRAZIL-POWERLAW-CHAIN/make_report.py
```

Wall time ~70 s (three D2Q9 power-law Poiseuille runs, H = 24, n_x = 8).

## Criteria (predeclared in case.json)

| id | quantity | tolerance |
|---|---|---|
| (a) | mu_eff(c_v=0)/mu_w - 1 over 5 shear rates | 1 % |
| (b) | LBM power-law Poiseuille **flow rate** vs analytic, n = 0.5/0.7/1.0 | 5 % |
| (c) | hindered settling (closure + LBM column) vs Richardson-Zaki | 10 % |
| (d) | Krieger-Dougherty viscosity vs independent closed form | 5 % |
| (e) | full chain incl. n = 1 degradation (closure + n = 1.0 LBM run) | 1 % |

Test face: `tests/test_frazil_campaign_p54w30_n08.py` (36 tests).

## Notes

* The predeclared quantity of (b) is the flow rate; the n = 0.5 profile peak
  carries a documented 10 % band (nu clipping in the plug core, gamma_dot -> 0).
* mu_r(c_v) and n(c_v) are prescribed closures, not particle-resolved
  measurements (that route was audited and falsified earlier).
