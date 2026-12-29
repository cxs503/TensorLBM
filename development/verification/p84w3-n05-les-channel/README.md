# P84W3-N05 LES comparison case replay

The [maintained runner](../../../benchmarks/p84w3_n05_les_channel/run_campaign.py)
completed the documented undamped forward-gradient comparison at Reτ = 180 and
Cs = 0.16, with 12,000 steps and a 3,000-step warmup. It used eight CPU threads
on [`51385be4`](https://github.com/cxs503/TensorLBM/commit/51385be4b55df8d8db52204a683a35c7b44d7b10) and collected
450 samples across 9.0 eddy turnovers.

| Criterion | New run status |
| --- | --- |
| 1_mean_profile_log_region | FAIL |
| 2_reynolds_stress_peak | FAIL |
| 3_energy_spectrum_slope | FAIL |
| 4_friction_velocity | FAIL |

The three existing artifact-integrity tests use this dated replay. Their
criteria and requirements remain unchanged. Integrity verification does not
change the case's scientific verdict.

[Measured result](replays/2026-12-17-51385be4/case_re180_h10_forward_gradient_cs0.16.json) ·
[command and checksums](replays/2026-12-17-51385be4/receipt.json) ·
[stdout](replays/2026-12-17-51385be4/stdout.log)

The [published report](../../../docs/p84w3_n05_les_channel.md) keeps its
historical measurements. The original JSON referenced by that report is still
absent from the tracked tree. This is a separate run.
