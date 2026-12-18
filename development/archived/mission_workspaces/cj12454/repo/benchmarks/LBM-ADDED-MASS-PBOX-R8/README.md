# Periodic-box cylinder added mass

The [case protocol](case.json) specifies `C_a = 1.0` and a 15% relative
tolerance. The [runner](run.py) uses that criterion for the E2 estimator with
halfway diameter. Its process exit code indicates that computation completed.
The JSON field `ca_extraction.pass_E2_halfway` records the numerical verdict.

```sh
PYTHONPATH=src OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 python benchmarks/LBM-ADDED-MASS-PBOX-R8/run.py --R 8 --L 128 --steps 5000 --threads 4 --out runs/added_mass_r8.json
```

The [m32339 verdict](verdict.json) and [m32379 audit](audit.json) record a
failure against the specification. The audit measured `C_a = 1.2779743452`,
27.80% above the reference. Its [published report](../../docs/m32379/AUDIT-LBM-ADDED-MASS-PBOX-R8-R2.md)
and [figure](../../docs/m32379/fig_audit_ca.png) retain their URLs.

The [m32365 protocol](evidence/m32365/case.json) and
[m32365 verdict](evidence/m32365/verdict.json) retain the claim based on the
alternate reference `1.1908`. The audit rejected that substitution for the
declared gate. The viscous, finite-box reference question remains open.
