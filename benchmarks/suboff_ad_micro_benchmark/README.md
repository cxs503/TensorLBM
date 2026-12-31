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

## Standalone result gate

[#4692's gate report](../../docs/theme_adapp_1231_1659_39/report.md) describes the
closed field set and pinned outputs. The [native gate replay](replays/2027-01-01-pinned-case-gate.json)
records a default Re=1000 result and a real Re=1050 result from the same example.
The gate binds the result to the default case and recomputes derivative agreement.
The default result passes and the changed Reynolds number fails. The 10-second
gate applies to the reported forward and backward time. Production CI and
physical acceptance remain open.
