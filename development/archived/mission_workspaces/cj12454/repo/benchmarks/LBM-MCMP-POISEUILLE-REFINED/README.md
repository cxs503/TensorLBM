# LBM-MCMP-POISEUILLE-REFINED (anchor `BENCH-LBM-MCMP-POISEUILLE-REFINED`)

MCMP layered Poiseuille flow in a D2Q9 Shan-Chen two-component channel: interface
position, interface advection rate and spurious transverse current against the
closed-form two-layer Poiseuille solution.

## One-click reproduction

```bash
PYTHONPATH=src python benchmarks/LBM-MCMP-POISEUILLE-REFINED/run.py \
    --ny 33 --nx 4 --Gx 5e-5 --G12 -2.5 --steps 30000 \
    --out runs/mcmp_poiseuille_refined.json
```

Full sweep (primary + time-convergence + coupling-sensitivity + free-energy
model-swap diagnostic, ~20 min single-core CPU -> submit to the cluster queue):

```bash
PYTHONPATH=src python benchmarks/LBM-MCMP-POISEUILLE-REFINED/run.py \
    --arms primary,sens,fe --steps 30000 \
    --out runs/mcmp_poiseuille_refined_sweep.json
```

Reference audit (four independent paths for the closed-form reference + the
bibliographic audit of the cited source):

```bash
PYTHONPATH=src python benchmarks/LBM-MCMP-POISEUILLE-REFINED/ref_audit.py \
    --out runs/mcmp_poiseuille_refined_ref_audit.json
```

Figures / verdict / report:

```bash
PYTHONPATH=src python benchmarks/LBM-MCMP-POISEUILLE-REFINED/make_figures.py
PYTHONPATH=src python benchmarks/LBM-MCMP-POISEUILLE-REFINED/make_verdict.py
PYTHONPATH=src python benchmarks/LBM-MCMP-POISEUILLE-REFINED/publish_report.py --post
```

Regression guard: `PYTHONPATH=src pytest tests/test_mcmp_poiseuille_refined.py -q`.

## Files

| file | role |
|---|---|
| `case.json` | machine-readable spec: params, refs (+ provenance corrections), predeclared gates |
| `run.py` | runner (primary / sensitivity / free-energy arms); writes every number to JSON |
| `ref_audit.py` | 4-way independent re-derivation of the closed-form reference + bibliography audit |
| `make_figures.py` | the four report figures |
| `make_verdict.py` | assembles `verdict.json` from the run JSONs (numbers injected, never hand copied) |
| `publish_report.py` | builds and posts the paper-level report (payload kept under the 250 KB limit) |
| `ANALYSIS.md` | narrative: failure mode, evidence, next steps |
| `results/`, `figures/` | machine-written artifacts |

## Predeclared gates

| gate | criterion |
|---|---|
| interface_position | `\|f_measured - f\| / f <= 0.05` (f = 0.5) |
| flow_rate (interface advection) | `\|f_final - f_initial\| <= 0.05 * f = 0.025` (ref = 0 -> absolute bound) |
| spurious_current | `max\|u_y,mix\| / max\|u_x,mix\| < 0.005` |
| flow_rate_Q (secondary) | `\|Q_mix - Q_analytic\| / Q_analytic <= 0.10` |

PASS requires **all** gates; otherwise the verdict is an honest FAIL with
`fail_stage` + `failure_reason`. Reference values and tolerances are fixed in
`case.json` before the run and are never relaxed afterwards.

## Reference provenance (audited)

The design spec cited *"Huang, Krafcyk, Luo (2011), J. Comput. Phys. 230:2429-2444,
Eq. 15-18"* for the closed-form solution and for the 0.005 spurious-current
threshold. Verified online (Crossref + APS abstract page, 2026-12-11): the cited
work is **Huang, H.; Krafczyk, M.; Lu, X. (2011), Phys. Rev. E 84, 046710,
DOI 10.1103/PhysRevE.84.046710** — a forcing-scheme comparison paper with
neither a layered-Poiseuille solution nor a 0.005 threshold.

* `interface_position = 0.5` and `flow_rate = 0.0` are re-derived from the
  closed-form two-layer solution (four independent paths, spread <= 1e-7).
* `spurious_current = 0.005` is re-attributed to the in-repo GAP ledger
  criterion 3 (`docs/MCMP_STRATIFIED_POISEUILLE_SPEC.md`, line 87).

No value was changed or relaxed.
