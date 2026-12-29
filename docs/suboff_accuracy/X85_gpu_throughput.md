# X85 — single-GPU SUBOFF throughput ledger (L=120/240)

## What this is

A throughput-accounting tool for the SUBOFF bare-hull LBM solver on a single
GPU.  It runs the production single-GPU D3Q19 MRT solver
(`examples/dg_suboff_mrt_d3q19_cuda`) at two hull resolutions, records peak
GPU memory and per-step throughput, and writes a ledger-schema JSON (shared
protocol §5).  It is a *throughput* diagnostic feeding the H8 throughput
table; it does **not** claim main-anchor C_T accuracy (flow_through << 5 in
these short runs, so every C_T is marked "未定常 / diagnostic only").

## Files

- `tools/suboff_accuracy/x85_gpu_throughput.py` — the runnable tool
  (CLI: `--L 120 240 --steps 200 --warmup 50 --device cuda:0 --out ...`).
- `tools/suboff_accuracy/x85_test_gpu_throughput.py` — 4 pytest checks
  (grid aspect, ledger keys, tiny CPU smoke, main() ledger write).
- `prereg/X85.json` (shared blackboard) — blind prediction written before
  any remote run.

## Measured (CPU fallback, one cluster job, rc=0)

| L | grid | cells | s/step | MLUPS | wall_s | Ct_total | finite |
|---|------|-------|--------|-------|--------|----------|--------|
| 60 | 120×45×45 | 243,000 | 0.4831 | 0.5 | 97.2 | 0.0887 | true |
| 120 | 240×90×90 | 1,944,000 | 2.5818 | 0.8 | 517.4 | 0.0994 | true |

- Re=1000, u_in=0.06, steps=200, warmup=50, D3Q19 MRT, CPU device.
- flow_through = 2000 / 4000 steps → **未定常**; C_T is diagnostic only.
- r_s = s/step(L=120)/s/step(L=60) = **5.34** for an 8× cell count — inside
  the prereg [4,16] band, below the 8× point estimate (memory-bandwidth-bound
  streaming, sub-linear in cells; not falsified by this CPU data).

## GPU status

The single-GPU job (`--gpus 1`) was submitted and **remained queued** for the
whole session: the only GPU-capable node was overloaded (load/cores ≈ 1.1 >
0.85 capacity line, three long-running python processes).  No GPU L=120/240
memory or s/step numbers were obtained; the GPU leg is **not measured** and
marked "待独立复核".  The job was left queued (not killed, no interference).

## Verification

- `python -m pytest tools/suboff_accuracy/x85_test_gpu_throughput.py`
  → **4 passed, 1 third-party warning** (container CPU).
- CPU cluster job `cj17080`: rc=0, evidence in `work/x85_cpu_L60_L120.json`
  + per-L solver JSONs (fetched to /tmp/cj17080).
- All new files pass the site-gate scan (`[]`).
