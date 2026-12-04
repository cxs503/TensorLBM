# Historical BGK cavity comparison, Re=100

Mission m29800 ran the D2Q9 BGK cavity example at 128 × 128 for 10,000
steps with a lattice lid speed of 0.1 and the `legacy_w0` wall convention.
The historical 17-point centreline RMSEs normalized by lid speed were
0.031963 for u and 0.014405 for v. Under the recorded strict 3% threshold,
u failed and v passed. This campaign has no current acceptance result.

- [Original report](../../../docs/m29800/report.md) and [report payload](../../../docs/m29800/report.json)
- [Independent historical audit](../../../docs/m29973/report.md) and [audit receipt](../../../docs/m29973/audit_evidence.json)
- Audit figures for [centreline profiles](../../../docs/m29973/fig_centerline_re100.png), [grid comparison](../../../docs/m29973/fig_convergence.png), [pointwise deviations](../../../docs/m29973/fig_pointwise_dev.png) and [velocity magnitude](../../../docs/m29973/fig_velocity_field.png)
- Ghia 1982 Re=100 reference tables [I](../../anchors/data/ghia1982_re100_tableI.csv) and [II](../../anchors/data/ghia1982_re100_tableII.csv) and their [provenance](../../anchors/ghia1982_provenance.json)

The original nx=128 metadata, comparison CSV and field NPZ, plus the nx=32
metadata cited by the auditor, were absent from the inspected Git trees.
The [evidence ledger](../../../docs/architecture/migrations/cavity-re100-bgk-evidence-2026-12-04.json)
records the original paths, fingerprints of the retained assets and the
prerequisites for recovering the missing runs.

From the repository root, the command below writes a fresh run to a separate
output directory. The original report records cluster job cj7173.

```sh
PYTHONPATH=src python examples/lid_driven_cavity.py --nx 128 --re 100 \
  --n-steps 10000 --output-root outputs/cavity_re100_bgk \
  --run-name cavity_re100_nx128
```

The [MRT Re=100 case](../../verified/cavity/re100/README.md) and
[three-way comparison](../cavity_three_way/README.md) document separate configurations
and keep their own verdicts.
