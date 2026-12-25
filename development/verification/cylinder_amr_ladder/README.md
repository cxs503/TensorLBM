# Cylinder and airfoil AMR ladder

The [historical bundle](original/) contains the two-level cylinder reports,
the multilevel cylinder and airfoil experiments, their Python drivers, and
the committed figures, logs and summaries. See the
[cylinder report](original/README.md), [multilevel cylinder report](original/ML_README.md),
and [airfoil report](original/ML_AIRFOIL_README.md).

From the repository root, set `PYTHONPATH=src` for the two-level runner, and
replace the `cyl_amr/` prefix in historical CLI examples with
`development/verification/cylinder_amr_ladder/original/`. The multilevel
drivers use their sibling modules and require NumPy and SciPy. Figure
builders require Matplotlib. Some commands expect raw run directories that
are absent from this archive. Use a separate working directory for regenerated
outputs. See the [original paths pinned to the source revision](https://github.com/cxs503/TensorLBM/tree/c95b3c48fd95a6005ebcae638cf08162b94f0682/cyl_amr).
