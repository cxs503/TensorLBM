# T10 D3Q19 GEMM versus eager drag and mass parity

The 50-step FP64 CPU soft-sphere rollout compares eager, split GEMM and packed GEMM. The runner's historical `energy` key contains the sum of all populations, which is total lattice mass. The case checks cross-path agreement of drag and mass on this open-boundary grid. Physical energy, conservation, and SUBOFF resistance require separate validation.

[Original results.json](../../docs/evidence/theme-siteadapt-1231-1358-82/results.json) · [Native CPU replay](replays/2026-12-31-native-cpu.json) · [Case manifest](benchmark_case.json)
