# Two-component stratified Poiseuille flow

The [case definition](case.json) compares the mixture flow rate and interface
position on grids with 25 and 33 wall-normal nodes against a
[two-layer analytic solution](../verified/mcmp_stratified_poiseuille/analytic.py).
The [reference check](independent_ref_check.json) records a separate derivation.

```sh
PYTHONPATH=src python benchmarks/LBM-MCMP-POISEUILLE-QREF/run.py --out runs/mcmp_poiseuille_qref.json
```

The [R1 verdict](verdict.json) and [independent audit](audit.json) record
flow-rate errors of 6.45% and 2.25%, within the declared 10% tolerance. The
runner uses `u_eq="self"` where the specification names the viscous
equilibrium. The transverse spurious velocity ratios of 31.57% and 15.93%
exceed the 0.5% diagnostic target. The two original run JSON files under
`runs/` and report figure bundles are absent from the inspected main tree.
