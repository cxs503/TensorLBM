# P49-N02 added-mass campaign tools

The [published report](../../../docs/FSI_ADDED_MASS_INSTABILITY.md) describes the historical partitioned fluid–structure campaign. The driver imports the canonical `tensorlbm.fsi_added_mass` module.

From the checkout root, run the commands with their existing data paths.

```bash
python development/verification/p49-n02-fsi-added-mass/fsi_added_mass_campaign.py --out artifacts/fsi_added_mass
python development/verification/p49-n02-fsi-added-mass/fsi_added_mass_invariance.py --artifacts artifacts/fsi_added_mass --out artifacts/fsi_added_mass
python development/verification/p49-n02-fsi-added-mass/fsi_added_mass_figures.py --artifacts artifacts/fsi_added_mass
python development/verification/p49-n02-fsi-added-mass/fsi_added_mass_report.py --artifacts artifacts/fsi_added_mass --doc outputs/p49-n02/FSI_ADDED_MASS_INSTABILITY.md
```

The report command above writes locally. It needs the campaign verdict and invariance JSON files. Original campaign data and figure files are absent from the tracked tree. See the [migration ledger](../../../docs/architecture/migrations/p49-n02-fsi-added-mass-toolchain-2026-12-09.json) for provenance and compatibility checks.
