# TIS cylinder: full D10 rejected, developing wake and independent audit

Actual CPU D10 reached 12000/12000 steps, 8000 force samples. Dense corrected
prefix (11000 steps) from #4590, explicit source-verified sparse continuation
(1000 steps) under #4595. Migration manifest records original hash, copied hash
and all tensor hashes; source files remain untouched. Independent audit
rechecks the three raw force prefix hashes. This is a mixed-backend trajectory,
not a fresh sparse-only validation. D12 at archive time is a partial run.

D10 Cd 1.31210582 (2.807% error), St 0.150772 (8.066% error), 9.649 cycles,
drag half-mean drift 8.332%, linear trend 14.156%, 95% half-width 4.521%.
Observer agreement is excellent but the original physical gate rejects.
New independent half-window wake diagnostic: lift RMS 0.0062295 / 0.1209359,
amplitude drift 180.405%, half-window St 0.126975 / 0.158531 (22.105% drift).
It rejects this developing wake even if the aggregate Cd happens to pass.
The additional 10% relative lift-RMS and 5% split-frequency drift screening
thresholds are explicit engineering choices, not experimental reference
tolerances. At least 3.5 cycles per half for the original eight-cycle gate.
Original criteria are unchanged. Grid/domain admission also now requires
the new wake gate, not just an older numerical-quality Boolean.

Independent FP64 force-history reduction revealed the original solver
used a FP32 scalar sum for BFL after restart; original report link Cd
1.3121058941 vs reconstructed 1.3121056806. Now store each BFL force as
Python float and use math.fsum on both histories. No physical conclusion
changes. Original report preserved alongside audit. All 8000 samples per
channel archived losslessly as 8 gzip/base64 chunks; verification checks
chunk digests and exact FP64 tensor bytes.

106 CPU regression tests pass, including actual restart and BFL force
history equality, plus controlled mathematical signal tests for the
supplemental diagnostic. D12 prior evolved trajectory equivalence test
also completed from step4000 to5001: all four state/history fields
bitwise equal, 173.24s dense vs 134.74s sparse under concurrent CPU.
The D10 full result motivated a **predeclared** extension to step20000,
statistics window exactly the last 8000 steps (12001-20000), no changes
to force, frequency, stationarity or geometric acceptance thresholds.
D12 original target remains 15000 and 10000 samples. No SUBOFF admission.

Reproduce:
```bash
PYTHONPATH=src OMP_NUM_THREADS=1 python benchmarks/cylinder_drag_geometry_history/tis_wake_evidence_20261231/archive_force_history.py --out benchmarks/cylinder_drag_geometry_history/tis_wake_evidence_20261231/D10-raw
PYTHONPATH=src OMP_NUM_THREADS=1 python benchmarks/cylinder_drag_geometry_history/tis_wake_evidence_20261231/audit_checkpoint.py --checkpoint /path/to/known/cylinder/checkpoint.pt --expected-steps 12000 --migration /path/to/continuation/migration.json --out outputs/cylinder-audit
```
