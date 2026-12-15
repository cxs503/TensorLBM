# m23013 droplet-impact analysis

The historical two-dimensional droplet campaign and its independent audit are available in the [original report](../../../docs/m23013/REPORT.md) and the [m29529 audit](../../../docs/m29529/VERDICT_m23013.md). The [pending 2D benchmark](../../../benchmarks/pending/droplet_impact_2d_pool/README.md) records the status of external validation.

[analyze_droplet_impact.py](analyze_droplet_impact.py) accepts run directories containing `history.csv` and `run_metadata.json`. It reads the historical m23013 metadata keys and the later entry-audit keys. Run it from a scratch directory using an absolute script path and absolute run directories. It writes `docs/m23013/comparison_curves.png` and `docs/m23013/analysis_summary.json` relative to the working directory.

The [migration ledger](../../../docs/architecture/migrations/m23013-droplet-analysis-tool-2026-12-15.json) pins the old executable and records the analysis of the tracked driven and quiescent histories.
