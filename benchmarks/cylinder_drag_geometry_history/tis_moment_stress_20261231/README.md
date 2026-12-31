# TIS collision-aware stress and synchronized discrete wall impulse — 2026-12-31
Owner: TensorLBM local verification. No solver trajectory, benchmark gate or
cross-repository contract change. In planar cumulant D2Q9 the deviatoric
stress relaxes at 1/tau and the trace at omega_b=1. The CE stress estimate
uses the corresponding distinct half-step factors, then extrapolates from
fluid-only radial donors. This is not an exact continuum wall stress.

Five actual snapshots (D10, D12 and D20) and three D20 replays of one real
step (5501,6001,10001) are measured. Each replay's three full FP64 force
history prefixes exactly match the independent original long-run checkpoint
at 10500. The midpoint gradient stress closes to 5.60–7.38%, and the
collision-aware stress to 8.15–9.05% across the three D20 replay steps and
three radial probe pairs. Neither meets the 1% target. Time-level
synchronization does not resolve these discrepancies.

A second, discrete diagnostic uses the actual postcollision outgoing
population and the actual reflected population in the successor checkpoint
without re-evaluating the BFL reflection formula. At the analytic q
intersection it projects each impulse along normal and tangent. No external
forcing is permitted at the body. All 368 links are included; max
intersection error 3.11e-8 cells. The three discrete totals match the
independent CV at maximum 0.000655% and BFL at maximum 0.000406% (FP64
postprocessing). The discrete link impulse closes; its normal/tangential
projection is **not** the continuum pressure/viscous split. The failed
continuum stress reconstruction remains a research/validation blocker.
No empirical force correction or gate relaxation.

D20 partial audit at 10500 steps: 6500 force samples, Cd=1.438097273,
St=.1750274, 4.55 cycles, completion/drag/St/wake/eight-cycle gates fail.
Full raw histories and SHA-256 are included. Long solver continues in
the original dense-CV configuration; warm-started uniform D20 is not
local AMR. 35 related CPU tests pass. No industrial cylinder, eight-layer
AMR cylinder, or SUBOFF acceptance.

Reproduction: use the saved checkpoints by recorded hash, and run
audit_moment.py with repeated --checkpoint and --out; reproduce adjacent
checkpoint pairs via examples/cylinder_bfl_cv_validate.py using the
original configuration, --resume, and --steps equal to original step+1
on a COPY of the source checkpoint. Then run audit_synchronized.py with
one --pair BEFORE AFTER argument per pair, --reference the later unmodified
trajectory checkpoint, and --out. Set PYTHONPATH=src and OMP_NUM_THREADS=2
MKL_NUM_THREADS=2 for the paired replay. Binary checkpoints retained locally;
lossless FP64 force archives independently verify using the prior raw verifier.
