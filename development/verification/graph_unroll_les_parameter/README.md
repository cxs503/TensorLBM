# Graph-unroll LES BPTT calibration cross-validation

- [Original thresholds](predeclared.json)
- [Archived results](artifacts/results.json)
- [Mission 18115 report](../../audit/m18115/REPORT.md)
- [Mission 18115 manifest](../../audit/m18115/manifest.json)

The linked evidence records the historical campaign and its verdict. For the
separate m17843 study, see the [published report](../../../docs/XVAL-LBM-GRAPH-UNROLL-BPTT-LES-PARAMETER.md).

From the repository root, `python development/verification/graph_unroll_les_parameter/run_xval.py --help`
shows the available arguments. Fresh results and figures default to the ignored
`outputs/graph_unroll_les_parameter/m18115/` directory. The historical result
under `artifacts/` is preserved. The four original figures listed in the
historical manifest were absent from the tracked source revision.

The historical command and paths are available from the
[pinned checkout](https://github.com/cxs503/TensorLBM/tree/9b5b0e9cc93cb305e36f97a2a1c689359cdb7309/xval/XVAL-LBM-GRAPH-UNROLL-BPTT-LES-PARAMETER).
The historical OSS comparison used a NumPy port and a TensorFlow table-loading
shim. Current scientific acceptance has not been evaluated.
