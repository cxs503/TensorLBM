# Periodic-box oscillating cylinder added mass

The case compares the E2 momentum-budget estimate of `C_a` with the unbounded
potential-flow value of 1.0. The [case specification](case.json) defines a
256 × 256 box. That run timed out in the original environment. The [recorded
verdict](verdict.json) reports `C_a = 1.0395` with the halfway diameter for the
128 × 128, 2,000-step proxy. Its 3.95% error exceeds the 3% case limit. The
original raw output is absent from Git.

A fresh CPU replay of the existing 5% proxy regression passed at 3.95% (E2)
and 4.01% (E1). The [publication payload](../../docs/report_31935.json) retains
its original text. The [migration ledger](../../docs/architecture/migrations/m31935-added-mass-pbox-intake-2026-12-14.json)
records the archival scope, publishing entry and missing evidence.
