# Historical SCMP planar-interface cross-validation

Missions m18322 and m18431 studied the two-component Shan–Chen planar interface.
The [audit verdict](../../audit/m18322/verdict_m18322.sql) and
[preregistered protocol](predeclared.json) document the original campaign. The
[benchmark index](../../../benchmarks/cross_validation/scmp_two_component_planar_interface_history/README.md)
records its missing original outputs and the incomplete primary arm.

For a path-compatibility check from the checkout root, use an environment with
PyTorch, NumPy and g++:

```bash
python development/verification/scmp-two-component-planar-interface/run_all.py oss_n32 tl_n32
```

The TensorLBM arm uses the [frozen checkout](../../legacy/README.md). The OSS
arm compiles the retained [reference source](ref/shanchen.cpp). Both write to
`artifacts/xval_scmp_two_component_planar_interface/`. The original analysis
CLI needs primary-arm data to render its plots. The
[migration receipt](../../../docs/architecture/migrations/scmp-planar-interface-archive-2026-12-02.json)
tracks compatibility independently of the historical verdict.
