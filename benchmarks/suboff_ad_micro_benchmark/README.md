# T13 SUBOFF ten-step AD micro benchmark

The L=12, Re=1000, ten-step FP64 CPU run checks the drag derivative for the length-to-diameter multiplier against a central difference, with threshold `1e-4`. The timing fields describe the recorded host and run. The test scope is derivative agreement on the pinned case.

[Original theme-adapp-1231-1231-59_result.json](../../docs/evidence/ad_micro_bench/theme-adapp-1231-1231-59_result.json) · [Native CPU replay](replays/2026-12-31-native-cpu.json) · [Case manifest](benchmark_case.json)

## Regression acceptance

[Independent audit](../../docs/theme-adapp-1231-1450-03/report.md) recorded three
common-mode changes that satisfy the AD-versus-FD threshold while shifting both
derivatives and the drag. A fresh, unmodified control still agrees with the
original drag and derivatives. The three linked counterexamples exceed the
audit's absolute-value tolerance. Production regression acceptance is withheld
until the default gate checks pinned absolute outputs. The declared schema
accepted the control, and the audit records that it also accepts unknown fields
and negative timing values.
