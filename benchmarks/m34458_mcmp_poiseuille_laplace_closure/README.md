# M34458 MCMP Poiseuille and Laplace campaign

This directory contains the maintained case declaration and runners introduced
by PR #3716. It is an executable campaign intake, **not a closed or accepted
Benchmark**.

The merge did not include the cited `artifacts/` directory, raw current-run
outputs, figures, environment capture, or a machine-verifiable verdict. The
report itself states that the `ny=128`, `M=0.1` and `M=10` cells were still
queued and that their outcomes were extrapolated. Consequently C1-C8 and the
feature ledger remain pending. The original closure report and SQL mutation are
preserved byte-for-byte under `development/evidence/m34458/` for audit only.

Required before closure:

1. run all declared grid/viscosity cells and the Young-Laplace arm on the
   candidate implementation;
2. retain inputs, environment, logs, raw outputs, figures, verdict JSON and
   checksums for that exact run;
3. evaluate every declared criterion without substituting symmetry or
   extrapolation for a required cell;
4. pass the exact candidate's applicable CI and independent scientific review;
5. only then update the feature ledger and publish a maintained report.

The recovery that added this notice changed no numerical formula, threshold or
assertion predicate and did not perform a scientific rerun.
