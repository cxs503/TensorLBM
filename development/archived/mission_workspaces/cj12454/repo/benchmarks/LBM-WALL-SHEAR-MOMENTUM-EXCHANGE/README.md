# Wall shear from momentum exchange

The [case specification](case.json) defines a stationary halfway-wall channel
with uniform streamwise forcing. The analytic comparison uses
`tau_w = Gx * H / 2`. Both the [original verdict](verdict.json) and [cluster
review](audit.json) report the two rungs H=8 and H=16. The published limit is 5%.
The code and source records keep their original paths and bytes.

```sh
PYTHONPATH=src python benchmarks/LBM-WALL-SHEAR-MOMENTUM-EXCHANGE/run.py --H 8 --H2 16 --Gx 0.001 --tau 0.8 --steps 50000 --out runs/wall_shear_momentum_exchange
```

The [migration ledger](../../docs/architecture/migrations/m30182-wall-shear-intake-2026-12-10.json) records the publisher's relocation and
the recomputation of the reference and errors from the preserved summaries.
The raw cluster result and its two figures are unavailable. No new simulation
was run for this migration.
