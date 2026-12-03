# Oscillatory cylinder inertia

Run from the repository root with the package dependencies installed:

```sh
python benchmarks/case_pool/oscillatory_cylinder_inertia/run.py --case quick
```

Configuration and execution are provided by the
[library runner](../../../src/tensorlbm/oscillatory_cylinder_inertia.py).
See the [reference and convention survey](../../../docs/XVAL_LBM_HORIZONTAL_SURVEY_EMPTY.md)
and [independent audit](../../../docs/board_audit/m18089/AUDIT_m17981.md) for
the historical scope and acceptance evidence. The layout migration did not
re-evaluate that evidence.

The original [protocol](historical_survey/predeclared.json), [inventory evidence](historical_survey/data/PROVENANCE.json) and [historical comparison](historical_survey/summary.json) are indexed with the case. The archived headline did not meet the 15% criterion. Use an explicit output directory to replay the survey.

```sh
mkdir -p outputs/oscillatory-inertia-survey
python benchmarks/case_pool/oscillatory_cylinder_inertia/historical_survey/survey.py --out-dir outputs/oscillatory-inertia-survey
python tools/benchmark_registry.py --case benchmarks/case_pool/oscillatory_cylinder_inertia
```

The [earlier independent m17888 audit](../../../development/audit/m17888/README.md) records the original m17844 delivery limits and historical failed comparison. It does not change the current acceptance.

## Morison inertia follow-up

The [m29724 ladder setup](../../LBM-OSC-CYL-INERTIA-CM2/case.json) used
three cylinder resolutions with the same 15% threshold. The [archived
verdict](../../LBM-OSC-CYL-INERTIA-CM2/verdict.json) records 0/3 passes and
23.8% error at the finest resolution. The [m29809 diagnosis](../../../docs/m29809/diagnosis.md)
describes the open reference-convention and numerical-bias hypotheses.
The diagnosis reused the m29724 results. The raw per-resolution outputs and
figure listed in the verdict are currently untracked.

The original checkout command remains available with an explicit output path:

```sh
PYTHONPATH=src python benchmarks/LBM-OSC-CYL-INERTIA-CM2/run.py --out outputs/oscillatory-inertia-cm2
```
