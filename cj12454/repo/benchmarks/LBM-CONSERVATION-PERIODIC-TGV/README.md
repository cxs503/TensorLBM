# Periodic Taylor–Green vortex conservation

The D2Q9 BGK case measures total mass and momentum drift over 1,000 steps in a
periodic 64 × 64 box at Re = 100. The [case definition](case.json) documents the
reference values and the [driver](run.py) evaluates both drifts against
`1e-10`.

```sh
PYTHONPATH=src python benchmarks/LBM-CONSERVATION-PERIODIC-TGV/run.py --N 64 --Re 100 --steps 1000 --out runs/conservation_tgv.json
```

The [R2 verdict](verdict.json) and [independent audit](audit.json) record
relative mass drift of `8.02e-14` and absolute momentum drift of `6.71e-14`.
The [audit figure](../../docs/m32343/conservation_tgv_audit.png) remains at its
published path. The original run JSON under `runs/` is absent from the
inspected main tree.
