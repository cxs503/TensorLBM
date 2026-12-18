# Porter layered Stokes benchmark

The [case contract](case.json) lists the reference and reproducible command.
The [round-two verdict](evidence/m30899-r2-verdict.json) records m30899's
half-way flux comparison. The [round-three verdict](verdict.json) records the
reported m31125 pass for the Guo + Shan–Chen half-way flux comparison.

The [independent m31158 review](audit.json) records a failure for the stated
Porter capability. Its recorded Guo + Shan–Chen fluxes exceed the 10% error
limit at all three viscosity ratios against the official cell-centre reference.
They meet the half-way flux limit. The review also identifies a mismatch
between the sampled-row velocity and the actual half-way interface reference.
The [evidence ledger](../../docs/architecture/migrations/m31158-porter-r3-review-intake-2026-12-10.json)
records both conventions, the original files and the missing raw R3 outputs.

The [development probe archive](../../development/verification/m30899-porter-layered-stokes/README.md)
has the eleven original scripts.
