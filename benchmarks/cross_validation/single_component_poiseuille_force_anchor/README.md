# Historical single-component Poiseuille force comparison

The [published report](../../../benchmarks/cross_validation/single_component_poiseuille_force_anchor/xval_history/XVAL-LBM-SINGLE-COMPONENT-POISEUILLE-FORCE-ANCHOR/REPORT.md) and [FluidX3D citations](../../../benchmarks/cross_validation/single_component_poiseuille_force_anchor/xval_history/XVAL-LBM-SINGLE-COMPONENT-POISEUILLE-FORCE-ANCHOR/CITATIONS.md) retain their original URLs. The preregistration, three result shards, merged result and embedded figures are preserved together with their driver in this directory.

The archived analysis records a failed stored-velocity-bias gate. The [preregistration](predeclared.json) and [stored analysis](results.json) describe that run. The relocation verifies the Python entry points and offline rendering. Current scientific acceptance is pending.

Run the driver's help from the repository root:

```sh
python benchmarks/cross_validation/single_component_poiseuille_force_anchor/run_xval.py --help
```

Use a separate checkout or a copy of this case for replay. The driver and renderer write their outputs beside the scripts, including files whose names match the tracked historical results. The [migration ledger](../../../docs/architecture/migrations/poiseuille-force-anchor-placement-2026-12-02.json) records the original paths, checksums and compatibility checks.
