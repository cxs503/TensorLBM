# Historical acoustic-pulse diagnostic

[pulse_metrics_probe.py](pulse_metrics_probe.py) preserves the original script
byte-for-byte. The maintained [pending acoustic-pulse case](../../../benchmarks/pending/acoustic_pulse_2d/README.md)
has its own runner and criteria; this archived probe does not change its status.
To inspect the legacy diagnostic, use the checkout's `src` in PYTHONPATH,
run the script by its absolute path from a fresh output directory containing
`runs/`. It writes `runs/pulse_metrics.json`. The migration replay
compared all three tiers after excluding measured wall time only.
