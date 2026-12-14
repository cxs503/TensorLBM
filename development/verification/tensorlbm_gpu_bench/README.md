# Historical GPU core-path evidence tools

Run these commands from the repository root. Both renderers can run offline
against the [archived case evidence](../../../benchmarks/t2_gpu_core_path/README.md).

```sh
python development/verification/tensorlbm_gpu_bench/gen_evidence_pack.py
python development/verification/tensorlbm_gpu_bench/make_evidence_pack.py
```

Reports go to separate files under `outputs/tensorlbm-gpu-bench/`.
[pareto_sweep.py](pareto_sweep.py) writes new sweep results there. Its
`--case merge` mode reads the local points file when present and otherwise
reads the archived m32092 points.
