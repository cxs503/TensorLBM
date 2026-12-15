# Finite-wing Trefftz study (P218-N08)

The [historical report](../../../docs/finite_wing_trefftz_ledger_r1.md) records the study configuration, criteria and limitations. The [runner](finite_wing_trefftz_study.py) uses the checked-out TensorLBM model, NumPy and Matplotlib. It writes JSON and figures to `--out` and regenerates the report under the checkout's `docs/` directory. Use an isolated checkout to keep the published report intact during a replay.

The [migration ledger](../../../docs/architecture/migrations/finite-wing-trefftz-tool-2026-12-15.json) records the old command and its source checksum.
