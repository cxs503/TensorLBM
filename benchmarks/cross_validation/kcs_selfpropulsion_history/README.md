# KCS/KP505 self-propulsion study

The [published study](../../../docs/SELFPROPULSION_KCS_2026-11-07.md) records
its model-scale calculations and labelled historical criteria. The
[migration ledger](../../../docs/architecture/migrations/in23-n02-kcs-selfpropulsion-tools-2026-12-10.json)
identifies the original script versions, new paths and missing run files.

The [campaign driver](../../../development/verification/in23_n02_kcs_selfpropulsion/selfpropulsion_kcs.py),
[figure renderer](../../../development/verification/in23_n02_kcs_selfpropulsion/selfpropulsion_figures.py),
[table renderer](../../../development/verification/in23_n02_kcs_selfpropulsion/selfpropulsion_docs.py)
and [report builder](../../../development/verification/in23_n02_kcs_selfpropulsion/selfpropulsion_report.py)
retain their original arguments. The study keeps its public document URL.
The [original scripts](https://github.com/cxs503/TensorLBM/tree/a51376c4fcc4d923150908354d5ad9cf29de0707/scripts)
remain available at the delivery revision.

The report names two main JSON files and five plots that are missing from
both the delivery and the current main tree. The analysis driver can build
the reduced model result with the tunnel and hull inputs absent. Such a
run does not verify the historical tunnel or hull CFD results.
