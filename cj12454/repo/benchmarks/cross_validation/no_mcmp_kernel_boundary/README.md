# No-MCMP kernel-boundary study (archived gate evidence)

The [published report](../../../docs/XVAL-LBM-NO-MCMP-TWO-PHASE-ONLY-KERNEL-BOUNDARY.md)
describes six gate groups and nine subgates. The [archived result](evidence/results.json)
records 9/9 historical passes. The [case manifest](benchmark_case.json) lists the
six original gate chunks, the [staged driver](run_kernel_boundary.py) and the
[canonical gate source](../../../src/tensorlbm/xval/no_mcmp_two_phase.py).

From a disposable checkout, aggregate the six archived JSON chunks with
Python's standard library. The command writes over the aggregate in that checkout.

~~~bash
python benchmarks/cross_validation/no_mcmp_kernel_boundary/run_kernel_boundary.py --stages "" --merge
~~~

The aggregate is byte-identical to the original. Solver stages and figure
generation require PyTorch. The original figures are absent from the tracked
baseline. The [migration ledger](../../../docs/architecture/migrations/no-mcmp-kernel-boundary-handoff-2026-12-02.json)
links the original paths, checksums and this replay's scope. For the separate
layered-flow campaign, see the [round-one case](../no_mcmp_layered_poiseuille/README.md).
