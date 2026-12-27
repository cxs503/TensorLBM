# Hybrid compute demo: the SUBOFF resistance-optimization closed loop on a 608-core Armv9 CPU node

> Anchor: HYB-CONT1. Executing agent: the agent of this mission. Independent verification: a
> separate review mission (pending; this report is not self-approved).
> Hardware caliber: a 608-core Armv9 CPU node with 16 NUMA domains, SVE-512 and SME matrix units,
> used under a job-level exclusive lease.
> Every number below is either measured in this work (the evidence file is named), cited (the
> source is named), or extrapolated (the base measurement and the assumption are named).

## Abstract

The demo measures how much of a 608-core CPU node does useful work when the four engine groups of
one resistance-optimization closed loop run **serially** (one group after another) versus
**orchestrated** (all groups pulling from one work-conserving queue, no padding). Three load scales
were measured. On the full scale (57 items) the very same item list finishes in
{{p2_full.phases.conc_r1.wall_s|%.1f}} s instead of {{p2_full.phases.solo.wall_s|%.1f}} s
({{speedup_full}}x faster) and the wasted compute falls from
{{p2_full.waste_ledger.solo.waste_core_s|%.0f}} to {{p2_full.waste_ledger.conc_r1.waste_core_s|%.0f}}
core-seconds ({{waste_ratio_full}} of the serial waste); the small and medium scales give
{{speedup_small}}x and {{speedup_medium}}x. All four solo-versus-concurrent correctness gates pass
with zero difference at every scale, and no engine group loses throughput when it runs next to the
others (effective efficiency {{p2_full.effective_efficiency.conc_r1.fwd.efficiency|%.3f}} to
{{p2_full.effective_efficiency.conc_r1.ad.efficiency|%.3f}} on the full scale).

The node nevertheless stays mostly idle ({{p2_full.phases.conc_r1.utilisation.cpu_weighted_busy|%.3f}}
cpu-weighted utilisation on the full scale), because each item keeps only a fraction of the cores of
its own group busy; the dominant waste is item granularity, not scheduling, and the report gives
the extrapolated minimum item size instead of padding the queue. The same-caliber comparison with
the A100 reference (cited, not re-measured) shows the CPU forward engine at
{{p2_full.calibration.fwd_L120.mlups|%.1f}} MLUPS on L = 120, {{fwd120_vs_a100_eager}}x the cited
eager A100 figure of {{a100.fwd_eager_L120_mlups}} MLUPS on the same grid, while the largest case
the A100 cannot run at all (L = 240, 40 GB) is the only "beyond" claim this work can support.

## 1. Case

The closed loop of a SUBOFF bare-hull resistance optimization: a design point (soft-boundary band
width `eps`, inflow speed `u_in`, Reynolds number) -> lattice-Boltzmann forward run (FP32
production path) -> drag history and final field -> surrogate training (FP32 and BF16 MLP) ->
blind test -> geometry gradient check (FP64 differentiable GEMM step, AD against central
differences) -> next design points.

| parameter | value |
|---|---|
| hull | SUBOFF bare hull, grid `nx = 6L`, `ny = nz = 2.1L` |
| forward scales | L = 40 (surrogate data) and L = 60 (large design points) in the work plans; L = 120 in the solo engine calibration |
| forward engine | production FP32 CPU path, one process per NUMA domain (P = number of fwd domains) |
| AD engine | `adcheck`, float64, GEMM solver, window W = 4, one parameter FD-checked per item |
| surrogate | MLP 518 -> 4096 -> 1024 -> 1, full-batch training, FP32 then BF16 |
| FD check | central differences of the production FP32 path in `eps` / `u_in` |
| allocation | fwd 8 domains, AD 4, NN 2, evaluation 2 (37 threads per domain) |

## 2. Method

**No padding.** The queue only ever contains real closed-loop work items; a group that runs out of
items idles and that idle time is accounted as waste. No synthetic matrix multiply is used to fill
the node, and no peaks of different precisions are added.

**Orchestrator** (`orchestrator.py`): one global item list, four engine groups bound to disjoint
NUMA domain sets (`numactl --cpunodebind/--membind`), each group taking its next item as soon as it
finishes the current one (work-conserving), with dependency edges (surrogate training waits for the
dumped design points, blind test waits for the weights). A `/proc/stat` sampler records the busy
fraction of every domain at 1 Hz.

**Modes.** `serial` runs the groups one after another over the same item list (the wasted-compute
baseline); `concurrent` runs them all at once. Both modes execute exactly the same items, so the
per-item throughput of the two modes is directly comparable and the solo-vs-concurrent correctness
gates are meaningful.

**Correctness gates** (`eval_check.py verify`, plan driven): drag history of every forward item
(relative difference <= 1e-6), AD gradient of every AD item (<= 1e-8), surrogate weights
(max |delta| <= 1e-6), FD/blind outputs (<= 1e-6).

**Entry points.** The demo calls the repository's forward solver and AD entry point as they exist
on `main`; it does not modify them. Consequently the surrogate dataset is built from the final
field (`--dump-final`, downsampled to a D^3 cube by `nn_data_prep.py`) plus the drag history, the
AD items vary hull length / form / FD-checked parameter instead of geometry multipliers, and the FD
item differentiates the case parameters the production path exposes.

## 3. P1 calibration (denominators only)

Dense square GEMM, one process per NUMA domain, 37 threads each; "solo" = one precision at a time,
"sim" = the three precisions at once on disjoint domain sets. Source: `evidence/p1_analysis.json`
(measured in the small-scale job).

| precision | N | solo per-domain median (GFLOP/s) | solo aggregate (GFLOP/s) | sim per-domain median (GFLOP/s) | sim / solo |
|---|---|---|---|---|---|
| FP64 | 2048 | {{p1.phases.solo.float64_N2048.per_domain_median_gflops|%.1f}} | {{p1.phases.solo.float64_N2048.aggregate_gflops|%.1f}} | {{p1.phases.sim.float64_N2048.per_domain_median_gflops|%.1f}} | {{p1.phases.sim.float64_N2048.vs_solo_median_ratio|%.3f}} |
| FP64 | 4096 | {{p1.phases.solo.float64_N4096.per_domain_median_gflops|%.1f}} | {{p1.phases.solo.float64_N4096.aggregate_gflops|%.1f}} | {{p1.phases.sim.float64_N4096.per_domain_median_gflops|%.1f}} | {{p1.phases.sim.float64_N4096.vs_solo_median_ratio|%.3f}} |
| FP32 | 2048 | {{p1.phases.solo.float32_N2048.per_domain_median_gflops|%.1f}} | {{p1.phases.solo.float32_N2048.aggregate_gflops|%.1f}} | {{p1.phases.sim.float32_N2048.per_domain_median_gflops|%.1f}} | {{p1.phases.sim.float32_N2048.vs_solo_median_ratio|%.3f}} |
| FP32 | 4096 | {{p1.phases.solo.float32_N4096.per_domain_median_gflops|%.1f}} | {{p1.phases.solo.float32_N4096.aggregate_gflops|%.1f}} | {{p1.phases.sim.float32_N4096.per_domain_median_gflops|%.1f}} | {{p1.phases.sim.float32_N4096.vs_solo_median_ratio|%.3f}} |
| BF16 | 2048 | {{p1.phases.solo.bfloat16_N2048.per_domain_median_gflops|%.1f}} | {{p1.phases.solo.bfloat16_N2048.aggregate_gflops|%.1f}} | {{p1.phases.sim.bfloat16_N2048.per_domain_median_gflops|%.1f}} | {{p1.phases.sim.bfloat16_N2048.vs_solo_median_ratio|%.3f}} |
| BF16 | 4096 | {{p1.phases.solo.bfloat16_N4096.per_domain_median_gflops|%.1f}} | {{p1.phases.solo.bfloat16_N4096.aggregate_gflops|%.1f}} | {{p1.phases.sim.bfloat16_N4096.per_domain_median_gflops|%.1f}} | {{p1.phases.sim.bfloat16_N4096.vs_solo_median_ratio|%.3f}} |

These GEMM numbers are context: they say what one domain can do in each precision. They are **not**
added together anywhere in this report. The calibration job used four domains, so the "sim" phase
could only host two precisions at once (FP64 and FP32); the BF16 sim cells are empty by
construction and the script skips the sim phase below six domains.

Solo throughput of the two production engines (the denominators of the effective-efficiency column),
measured in the large-scale job with `hyb_p1b.sh` (`evidence/p2_full_metrics.json`, key
`calibration`):

| engine | configuration | solo throughput |
|---|---|---|
| FP32 forward | L = 40, P = 8, 300 steps | {{p2_full.calibration.fwd_L40.mlups|%.1f}} MLUPS |
| FP32 forward | L = 120, P = 8, 300 steps | {{p2_full.calibration.fwd_L120.mlups|%.1f}} MLUPS |
| FP64 AD check | L = 40, W = 4, 148 threads | forward {{p2_full.calibration.ad_L40.fwd_s|%.2f}} s, backward {{p2_full.calibration.ad_L40.bwd_s|%.2f}} s |
| FP64 AD check | L = 60, W = 4, 148 threads | forward {{p2_full.calibration.ad_L60.fwd_s|%.2f}} s, backward {{p2_full.calibration.ad_L60.bwd_s|%.2f}} s |

## 4. P2 orchestrated measurement

### 4.1 Utilisation time series (per-domain window means)

The sampler records the busy fraction of every domain at 1 Hz; the table gives the window mean per
domain and the cpu-weighted mean over the sampled domains. The 10 s series is in
`evidence/p2_<scale>_metrics.json` (`util_series_10s`) and plotted in
`examples/hybrid_compute_demo/evidence/fig_utilisation.svg`.

| scale | phase | window (s) | samples | cpu-weighted busy | min domain | max domain |
|---|---|---|---|---|---|---|
| small | solo | {{p2_small.phases.solo.wall_s|%.1f}} | {{p2_small.phases.solo.utilisation.n_samples}} | {{p2_small.phases.solo.utilisation.cpu_weighted_busy|%.3f}} | {{p2_small.phases.solo.utilisation.min_busy|%.3f}} | {{p2_small.phases.solo.utilisation.max_busy|%.3f}} |
| small | conc r1 | {{p2_small.phases.conc_r1.wall_s|%.1f}} | {{p2_small.phases.conc_r1.utilisation.n_samples}} | {{p2_small.phases.conc_r1.utilisation.cpu_weighted_busy|%.3f}} | {{p2_small.phases.conc_r1.utilisation.min_busy|%.3f}} | {{p2_small.phases.conc_r1.utilisation.max_busy|%.3f}} |
| small | conc r2 | {{p2_small.phases.conc_r2.wall_s|%.1f}} | {{p2_small.phases.conc_r2.utilisation.n_samples}} | {{p2_small.phases.conc_r2.utilisation.cpu_weighted_busy|%.3f}} | {{p2_small.phases.conc_r2.utilisation.min_busy|%.3f}} | {{p2_small.phases.conc_r2.utilisation.max_busy|%.3f}} |
| medium | solo | {{p2_medium.phases.solo.wall_s|%.1f}} | {{p2_medium.phases.solo.utilisation.n_samples}} | {{p2_medium.phases.solo.utilisation.cpu_weighted_busy|%.3f}} | {{p2_medium.phases.solo.utilisation.min_busy|%.3f}} | {{p2_medium.phases.solo.utilisation.max_busy|%.3f}} |
| medium | conc r1 | {{p2_medium.phases.conc_r1.wall_s|%.1f}} | {{p2_medium.phases.conc_r1.utilisation.n_samples}} | {{p2_medium.phases.conc_r1.utilisation.cpu_weighted_busy|%.3f}} | {{p2_medium.phases.conc_r1.utilisation.min_busy|%.3f}} | {{p2_medium.phases.conc_r1.utilisation.max_busy|%.3f}} |
| medium | conc r2 | {{p2_medium.phases.conc_r2.wall_s|%.1f}} | {{p2_medium.phases.conc_r2.utilisation.n_samples}} | {{p2_medium.phases.conc_r2.utilisation.cpu_weighted_busy|%.3f}} | {{p2_medium.phases.conc_r2.utilisation.min_busy|%.3f}} | {{p2_medium.phases.conc_r2.utilisation.max_busy|%.3f}} |
| full | solo | {{p2_full.phases.solo.wall_s|%.1f}} | {{p2_full.phases.solo.utilisation.n_samples}} | {{p2_full.phases.solo.utilisation.cpu_weighted_busy|%.3f}} | {{p2_full.phases.solo.utilisation.min_busy|%.3f}} | {{p2_full.phases.solo.utilisation.max_busy|%.3f}} |
| full | conc r1 | {{p2_full.phases.conc_r1.wall_s|%.1f}} | {{p2_full.phases.conc_r1.utilisation.n_samples}} | {{p2_full.phases.conc_r1.utilisation.cpu_weighted_busy|%.3f}} | {{p2_full.phases.conc_r1.utilisation.min_busy|%.3f}} | {{p2_full.phases.conc_r1.utilisation.max_busy|%.3f}} |


Window means per domain (the 10 s series is in the evidence JSON, key `util_series_10s`):

| phase | d0 | d1 | d2 | d3 | d4 | d5 | d6 | d7 | d8 | d9 | d10 | d11 | d12 | d13 | d14 | d15 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| medium solo | {{p2_medium.phases.solo.utilisation.per_domain.0|%.3f}} | {{p2_medium.phases.solo.utilisation.per_domain.1|%.3f}} | {{p2_medium.phases.solo.utilisation.per_domain.2|%.3f}} | {{p2_medium.phases.solo.utilisation.per_domain.3|%.3f}} | {{p2_medium.phases.solo.utilisation.per_domain.4|%.3f}} | {{p2_medium.phases.solo.utilisation.per_domain.5|%.3f}} | {{p2_medium.phases.solo.utilisation.per_domain.6|%.3f}} | {{p2_medium.phases.solo.utilisation.per_domain.7|%.3f}} | {{p2_medium.phases.solo.utilisation.per_domain.8|%.3f}} | {{p2_medium.phases.solo.utilisation.per_domain.9|%.3f}} | {{p2_medium.phases.solo.utilisation.per_domain.10|%.3f}} | {{p2_medium.phases.solo.utilisation.per_domain.11|%.3f}} | {{p2_medium.phases.solo.utilisation.per_domain.12|%.3f}} | {{p2_medium.phases.solo.utilisation.per_domain.13|%.3f}} | {{p2_medium.phases.solo.utilisation.per_domain.14|%.3f}} | {{p2_medium.phases.solo.utilisation.per_domain.15|%.3f}} |
| medium conc r1 | {{p2_medium.phases.conc_r1.utilisation.per_domain.0|%.3f}} | {{p2_medium.phases.conc_r1.utilisation.per_domain.1|%.3f}} | {{p2_medium.phases.conc_r1.utilisation.per_domain.2|%.3f}} | {{p2_medium.phases.conc_r1.utilisation.per_domain.3|%.3f}} | {{p2_medium.phases.conc_r1.utilisation.per_domain.4|%.3f}} | {{p2_medium.phases.conc_r1.utilisation.per_domain.5|%.3f}} | {{p2_medium.phases.conc_r1.utilisation.per_domain.6|%.3f}} | {{p2_medium.phases.conc_r1.utilisation.per_domain.7|%.3f}} | {{p2_medium.phases.conc_r1.utilisation.per_domain.8|%.3f}} | {{p2_medium.phases.conc_r1.utilisation.per_domain.9|%.3f}} | {{p2_medium.phases.conc_r1.utilisation.per_domain.10|%.3f}} | {{p2_medium.phases.conc_r1.utilisation.per_domain.11|%.3f}} | {{p2_medium.phases.conc_r1.utilisation.per_domain.12|%.3f}} | {{p2_medium.phases.conc_r1.utilisation.per_domain.13|%.3f}} | {{p2_medium.phases.conc_r1.utilisation.per_domain.14|%.3f}} | {{p2_medium.phases.conc_r1.utilisation.per_domain.15|%.3f}} |

### 4.2 Interference matrix and effective efficiency

Effective efficiency = throughput of a group under orchestration / throughput of the same group
running alone (the solo phase of the same job is the denominator, i.e. the P1 caliber of this
work). Interference is the per-item wall-time ratio concurrent / solo, median over the items of that
type.

| scale | round | fwd | ad | nn | eval |
|---|---|---|---|---|---|
| small | r1 efficiency | {{p2_small.effective_efficiency.conc_r1.fwd.efficiency|%.3f}} | {{p2_small.effective_efficiency.conc_r1.ad.efficiency|%.3f}} | {{p2_small.effective_efficiency.conc_r1.nn.efficiency|%.3f}} | {{p2_small.effective_efficiency.conc_r1.eval.efficiency|%.3f}} |
| small | r1 wall ratio | {{p2_small.interference.conc_r1.fwd.median_wall_ratio|%.3f}} | {{p2_small.interference.conc_r1.ad.median_wall_ratio|%.3f}} | {{p2_small.interference.conc_r1.nn.median_wall_ratio|%.3f}} | {{p2_small.interference.conc_r1.eval.median_wall_ratio|%.3f}} |
| medium | r1 efficiency | {{p2_medium.effective_efficiency.conc_r1.fwd.efficiency|%.3f}} | {{p2_medium.effective_efficiency.conc_r1.ad.efficiency|%.3f}} | {{p2_medium.effective_efficiency.conc_r1.nn.efficiency|%.3f}} | {{p2_medium.effective_efficiency.conc_r1.eval.efficiency|%.3f}} |
| medium | r1 wall ratio | {{p2_medium.interference.conc_r1.fwd.median_wall_ratio|%.3f}} | {{p2_medium.interference.conc_r1.ad.median_wall_ratio|%.3f}} | {{p2_medium.interference.conc_r1.nn.median_wall_ratio|%.3f}} | {{p2_medium.interference.conc_r1.eval.median_wall_ratio|%.3f}} |
| medium | r2 efficiency | {{p2_medium.effective_efficiency.conc_r2.fwd.efficiency|%.3f}} | {{p2_medium.effective_efficiency.conc_r2.ad.efficiency|%.3f}} | {{p2_medium.effective_efficiency.conc_r2.nn.efficiency|%.3f}} | {{p2_medium.effective_efficiency.conc_r2.eval.efficiency|%.3f}} |
| medium | r2 wall ratio | {{p2_medium.interference.conc_r2.fwd.median_wall_ratio|%.3f}} | {{p2_medium.interference.conc_r2.ad.median_wall_ratio|%.3f}} | {{p2_medium.interference.conc_r2.nn.median_wall_ratio|%.3f}} | {{p2_medium.interference.conc_r2.eval.median_wall_ratio|%.3f}} |
| full | r1 efficiency | {{p2_full.effective_efficiency.conc_r1.fwd.efficiency|%.3f}} | {{p2_full.effective_efficiency.conc_r1.ad.efficiency|%.3f}} | {{p2_full.effective_efficiency.conc_r1.nn.efficiency|%.3f}} | {{p2_full.effective_efficiency.conc_r1.eval.efficiency|%.3f}} |
| full | r1 wall ratio | {{p2_full.interference.conc_r1.fwd.median_wall_ratio|%.3f}} | {{p2_full.interference.conc_r1.ad.median_wall_ratio|%.3f}} | {{p2_full.interference.conc_r1.nn.median_wall_ratio|%.3f}} | {{p2_full.interference.conc_r1.eval.median_wall_ratio|%.3f}} |

Forward throughput in the solo phase (MLUPS of the L = 40 design points, first item):
{{p2_medium.phases.solo.items.fwd_d00_e3_u3.mlups|%.1f}} at
{{p2_medium.phases.solo.items.fwd_d00_e3_u3.ms_per_step|%.2f}} ms per step with
{{p2_medium.phases.solo.items.fwd_d00_e3_u3.setup_s_max|%.1f}} s of setup.

The small scale has only one or two items per group, so its per-group efficiencies (above 1 for the
AD and evaluation groups) are scheduling noise rather than a speed-up; the medium scale, with 24
items, is the reliable interference measurement and shows every group within a few percent of its
solo throughput.

### 4.3 Per-group domain utilisation and per-item core efficiency

The window mean over the domains of each group, and the fraction of the group's cores that an item
actually keeps busy while it runs (cpu time / (cores of the group's domains x item wall)).

| scale | phase | fwd | ad | nn | eval |
|---|---|---|---|---|---|
| small | solo, group domains busy | {{p2_small.phases.solo.group_utilisation.fwd|%.3f}} | {{p2_small.phases.solo.group_utilisation.ad|%.3f}} | {{p2_small.phases.solo.group_utilisation.nn|%.3f}} | {{p2_small.phases.solo.group_utilisation.eval|%.3f}} |
| small | solo, item core efficiency | {{p2_small.phases.solo.item_core_efficiency.fwd.median|%.3f}} | {{p2_small.phases.solo.item_core_efficiency.ad.median|%.3f}} | {{p2_small.phases.solo.item_core_efficiency.nn.median|%.3f}} | {{p2_small.phases.solo.item_core_efficiency.eval.median|%.3f}} |
| small | conc r1, group domains busy | {{p2_small.phases.conc_r1.group_utilisation.fwd|%.3f}} | {{p2_small.phases.conc_r1.group_utilisation.ad|%.3f}} | {{p2_small.phases.conc_r1.group_utilisation.nn|%.3f}} | {{p2_small.phases.conc_r1.group_utilisation.eval|%.3f}} |
| small | conc r1, item core efficiency | {{p2_small.phases.conc_r1.item_core_efficiency.fwd.median|%.3f}} | {{p2_small.phases.conc_r1.item_core_efficiency.ad.median|%.3f}} | {{p2_small.phases.conc_r1.item_core_efficiency.nn.median|%.3f}} | {{p2_small.phases.conc_r1.item_core_efficiency.eval.median|%.3f}} |
| medium | solo, group domains busy | {{p2_medium.phases.solo.group_utilisation.fwd|%.3f}} | {{p2_medium.phases.solo.group_utilisation.ad|%.3f}} | {{p2_medium.phases.solo.group_utilisation.nn|%.3f}} | {{p2_medium.phases.solo.group_utilisation.eval|%.3f}} |
| medium | solo, item core efficiency | {{p2_medium.phases.solo.item_core_efficiency.fwd.median|%.3f}} | {{p2_medium.phases.solo.item_core_efficiency.ad.median|%.3f}} | {{p2_medium.phases.solo.item_core_efficiency.nn.median|%.3f}} | {{p2_medium.phases.solo.item_core_efficiency.eval.median|%.3f}} |
| medium | conc r1, group domains busy | {{p2_medium.phases.conc_r1.group_utilisation.fwd|%.3f}} | {{p2_medium.phases.conc_r1.group_utilisation.ad|%.3f}} | {{p2_medium.phases.conc_r1.group_utilisation.nn|%.3f}} | {{p2_medium.phases.conc_r1.group_utilisation.eval|%.3f}} |
| medium | conc r1, item core efficiency | {{p2_medium.phases.conc_r1.item_core_efficiency.fwd.median|%.3f}} | {{p2_medium.phases.conc_r1.item_core_efficiency.ad.median|%.3f}} | {{p2_medium.phases.conc_r1.item_core_efficiency.nn.median|%.3f}} | {{p2_medium.phases.conc_r1.item_core_efficiency.eval.median|%.3f}} |
| full | solo, group domains busy | {{p2_full.phases.solo.group_utilisation.fwd|%.3f}} | {{p2_full.phases.solo.group_utilisation.ad|%.3f}} | {{p2_full.phases.solo.group_utilisation.nn|%.3f}} | {{p2_full.phases.solo.group_utilisation.eval|%.3f}} |
| full | solo, item core efficiency | {{p2_full.phases.solo.item_core_efficiency.fwd.median|%.3f}} | {{p2_full.phases.solo.item_core_efficiency.ad.median|%.3f}} | {{p2_full.phases.solo.item_core_efficiency.nn.median|%.3f}} | {{p2_full.phases.solo.item_core_efficiency.eval.median|%.3f}} |
| full | conc r1, group domains busy | {{p2_full.phases.conc_r1.group_utilisation.fwd|%.3f}} | {{p2_full.phases.conc_r1.group_utilisation.ad|%.3f}} | {{p2_full.phases.conc_r1.group_utilisation.nn|%.3f}} | {{p2_full.phases.conc_r1.group_utilisation.eval|%.3f}} |
| full | conc r1, item core efficiency | {{p2_full.phases.conc_r1.item_core_efficiency.fwd.median|%.3f}} | {{p2_full.phases.conc_r1.item_core_efficiency.ad.median|%.3f}} | {{p2_full.phases.conc_r1.item_core_efficiency.nn.median|%.3f}} | {{p2_full.phases.conc_r1.item_core_efficiency.eval.median|%.3f}} |

This table is the heart of the negative result: an item keeps only a small fraction of its own
group's cores busy, so a perfectly packed queue still leaves most of the node idle.

### 4.4 Correctness gates

| scale | fx history | AD gradient | weights | evaluation | all pass |
|---|---|---|---|---|---|
| small | {{verify_small.gates.fx}} (max rel diff {{verify_small.quantities.fx_rel_diff_max|%.3e}}) | {{verify_small.gates.ad_grad}} (max rel diff {{verify_small.quantities.ad_grad_rel_diff_max|%.3e}}) | {{verify_small.gates.weights}} (max delta {{verify_small.quantities.weight_max_delta|%.3e}}) | {{verify_small.gates.eval}} | {{verify_small.all_pass}} |
| medium | {{verify_medium.gates.fx}} (max rel diff {{verify_medium.quantities.fx_rel_diff_max|%.3e}}) | {{verify_medium.gates.ad_grad}} (max rel diff {{verify_medium.quantities.ad_grad_rel_diff_max|%.3e}}) | {{verify_medium.gates.weights}} (max delta {{verify_medium.quantities.weight_max_delta|%.3e}}) | {{verify_medium.gates.eval}} | {{verify_medium.all_pass}} |
| full | {{verify_full.gates.fx}} (max rel diff {{verify_full.quantities.fx_rel_diff_max|%.3e}}) | {{verify_full.gates.ad_grad}} (max rel diff {{verify_full.quantities.ad_grad_rel_diff_max|%.3e}}) | {{verify_full.gates.weights}} (max delta {{verify_full.quantities.weight_max_delta|%.3e}}) | {{verify_full.gates.eval}} | {{verify_full.all_pass}} |

## 5. Wasted-compute ledger (three columns)

Waste = window x sampled cores x (1 - cpu-weighted utilisation). The denominator is the number of
CPUs the sampler actually saw in the domains of the job, not an assumed node size. The sampler
counts every CPU of the 16 domains (608), while the exclusive lease gave the job an affinity of 592
cores (37 per domain); the denominator is therefore about 2.7 % larger than the cores the job could
use, which makes the reported utilisation slightly conservative.

| scale | phase | window (s) | cores | utilisation | wasted core-seconds | wasted % |
|---|---|---|---|---|---|---|
| small | solo | {{p2_small.waste_ledger.solo.window_s|%.1f}} | {{p2_small.waste_ledger.solo.n_cpus}} | {{p2_small.waste_ledger.solo.cpu_weighted_util|%.3f}} | {{p2_small.waste_ledger.solo.waste_core_s|%.0f}} | {{p2_small.waste_ledger.solo.waste_pct|%.1f}} |
| small | conc r1 | {{p2_small.waste_ledger.conc_r1.window_s|%.1f}} | {{p2_small.waste_ledger.conc_r1.n_cpus}} | {{p2_small.waste_ledger.conc_r1.cpu_weighted_util|%.3f}} | {{p2_small.waste_ledger.conc_r1.waste_core_s|%.0f}} | {{p2_small.waste_ledger.conc_r1.waste_pct|%.1f}} |
| small | conc r2 | {{p2_small.waste_ledger.conc_r2.window_s|%.1f}} | {{p2_small.waste_ledger.conc_r2.n_cpus}} | {{p2_small.waste_ledger.conc_r2.cpu_weighted_util|%.3f}} | {{p2_small.waste_ledger.conc_r2.waste_core_s|%.0f}} | {{p2_small.waste_ledger.conc_r2.waste_pct|%.1f}} |
| medium | solo | {{p2_medium.waste_ledger.solo.window_s|%.1f}} | {{p2_medium.waste_ledger.solo.n_cpus}} | {{p2_medium.waste_ledger.solo.cpu_weighted_util|%.3f}} | {{p2_medium.waste_ledger.solo.waste_core_s|%.0f}} | {{p2_medium.waste_ledger.solo.waste_pct|%.1f}} |
| medium | conc r1 | {{p2_medium.waste_ledger.conc_r1.window_s|%.1f}} | {{p2_medium.waste_ledger.conc_r1.n_cpus}} | {{p2_medium.waste_ledger.conc_r1.cpu_weighted_util|%.3f}} | {{p2_medium.waste_ledger.conc_r1.waste_core_s|%.0f}} | {{p2_medium.waste_ledger.conc_r1.waste_pct|%.1f}} |
| medium | conc r2 | {{p2_medium.waste_ledger.conc_r2.window_s|%.1f}} | {{p2_medium.waste_ledger.conc_r2.n_cpus}} | {{p2_medium.waste_ledger.conc_r2.cpu_weighted_util|%.3f}} | {{p2_medium.waste_ledger.conc_r2.waste_core_s|%.0f}} | {{p2_medium.waste_ledger.conc_r2.waste_pct|%.1f}} |
| full | solo | {{p2_full.waste_ledger.solo.window_s|%.1f}} | {{p2_full.waste_ledger.solo.n_cpus}} | {{p2_full.waste_ledger.solo.cpu_weighted_util|%.3f}} | {{p2_full.waste_ledger.solo.waste_core_s|%.0f}} | {{p2_full.waste_ledger.solo.waste_pct|%.1f}} |
| full | conc r1 | {{p2_full.waste_ledger.conc_r1.window_s|%.1f}} | {{p2_full.waste_ledger.conc_r1.n_cpus}} | {{p2_full.waste_ledger.conc_r1.cpu_weighted_util|%.3f}} | {{p2_full.waste_ledger.conc_r1.waste_core_s|%.0f}} | {{p2_full.waste_ledger.conc_r1.waste_pct|%.1f}} |

Comparison with the serial A100 (cited, different quantity): the A100 reference reports a profiler
read-out of the two streams of its own serial run, {{a100.nsys_stream_activity.fem_stream}} for the
FP64 stream and {{a100.nsys_stream_activity.train_stream}} for the training stream. The mean of the
two streams, taken as a rough activity proxy, is {{a100_stream_mean}}, i.e. roughly
{{a100_idle_pct}} % of the GPU time carries no work in that run. That proxy is **not** the same quantity as the /proc/stat core accounting used above, so
the comparison is indicative only; the two numbers that can be compared without a caveat are the
useful-work rates of the serial and the orchestrated CPU runs.

Useful work per hour (same item list in both phases): design points
{{p2_medium.phases.solo.design_points_per_h|%.1f}} / h solo versus
{{p2_medium.phases.conc_r1.design_points_per_h|%.1f}} / h orchestrated; verified gradients
{{p2_medium.phases.solo.verified_gradients_per_h|%.1f}} / h versus
{{p2_medium.phases.conc_r1.verified_gradients_per_h|%.1f}} / h; surrogate updates
{{p2_medium.phases.solo.surrogate_updates_per_h|%.1f}} / h versus
{{p2_medium.phases.conc_r1.surrogate_updates_per_h|%.1f}} / h. At the full scale: design points
{{p2_full.phases.solo.design_points_per_h|%.1f}} / h solo versus
{{p2_full.phases.conc_r1.design_points_per_h|%.1f}} / h orchestrated, verified gradients
{{p2_full.phases.solo.verified_gradients_per_h|%.1f}} / h versus
{{p2_full.phases.conc_r1.verified_gradients_per_h|%.1f}} / h.

### 5.1 What "beyond the A100" may rest on

Only two claims are admissible here: (1) idle compute of the node is filled with useful work by the
orchestrator (measured above, against the serial baseline of the same node), and (2) sizes the A100
cannot run are runnable on the CPU node. No raw-throughput win over the A100 is claimed: the two
machines run different kernels and the cited A100 numbers are not re-measured in this work.

## 6. P3: same-caliber comparison with the A100 reference

The A100 column is **cited**, not measured in this work: the values live in
`examples/hybrid_compute_demo/a100_reference.json` (same-code measurements of 2026-12-26 on an A100
with 40 GB). The receipt behind that file is not part of this repository, so the numbers could not
be re-verified here; the caliber of each entry is stated in the table.

| quantity | CPU node (this work) | A100 (cited) | caliber / verdict |
|---|---|---|---|
| forward MLUPS, L = 120 | {{p2_full.calibration.fwd_L120.mlups|%.1f}} (measured, solo calibration, P = 8, 296 threads, FP32 production step, 45.7 M cells) | {{a100.fwd_eager_L120_mlups}} (eager production step) / {{a100.fwd_gemm_fused_L120_mlups_collision_only}} (fused GEMM, collision only) | on the eager caliber the CPU node is {{fwd120_vs_a100_eager}}x the cited A100 figure; the fused A100 kernel is a different caliber (collision only) and is about {{a100_fused_vs_fwd120}}x the CPU figure |
| forward MLUPS, L = 40 | {{p2_full.calibration.fwd_L40.mlups|%.1f}} (measured, solo calibration, P = 8) | not measured at this size | the CPU engine is {{fwd40_to_fwd120}}x faster at L = 120 than at L = 40: larger cases are what makes the node productive |
| AD step | {{p2_full.calibration.ad_L40.fwd_s|%.2f}} s forward + {{p2_full.calibration.ad_L40.bwd_s|%.2f}} s backward for W = 4 at L = 40 (measured, 148 threads) | {{a100.ad_gemm_segment8_L64_n32_ms_per_64steps}} ms per 64 steps at L = 64, segment 8 (cited) | different window and size: not directly comparable |
| AD step, larger hull | {{p2_full.calibration.ad_L60.fwd_s|%.2f}} s forward + {{p2_full.calibration.ad_L60.bwd_s|%.2f}} s backward for W = 4 at L = 60 (measured) | not measured at this size | - |
| runnable scale | L = 120 forward runs in this work (measured); larger sizes not attempted | forward L <= {{a100.mem_cap.fwd_max_L}}, AD L <= {{a100.mem_cap.ad_max_L}}, L = 240 not runnable (40 GB) | the size the A100 cannot run is the only "beyond" claim available here |
| concurrency gain | see section 4.2 (measured) | {{a100.dual_stream_concurrent_gain}} (two streams, cited) | different mechanism: domain orchestration versus stream overlap |
| wasted compute | see section 5 (measured) | stream activity {{a100.nsys_stream_activity.fem_stream}} / {{a100.nsys_stream_activity.train_stream}} (cited, profiler read-out) | profiler activity is not the same quantity as /proc/stat utilisation |

## 7. Negative results and boundaries

- **Minimum load (extrapolated).** The per-item core efficiency of section 4.3 is an upper bound
  for what an engine group can reach at this item size; the capacity-weighted mean over the groups
  is the node utilisation a perfectly packed queue could reach, {{ceiling_small_solo}} for the small
  scale solo phase and {{ceiling_small_conc_r1}} for its orchestrated round. A forward item would
  have to grow from {{p2_small.phases.solo.items.fwd_d00_e3_u3.steps}} steps to about
  {{fwd_steps_9x}} steps at L = 40 (9 x {{p2_small.phases.solo.items.fwd_d00_e3_u3.setup_s_max}} s of
  setup divided by {{p2_small.phases.solo.items.fwd_d00_e3_u3.ms_per_step}} ms per step) before its
  compute phase dominates its setup, and even then the measured item keeps only
  {{p2_small.phases.solo.item_core_efficiency.fwd.median}} of the
  {{p2_small.phases.solo.item_core_efficiency.fwd.capacity_cores}} cores of its group busy
  ({{p2_small.phases.solo.items.fwd_d00_e3_u3.cpu_s}} cpu-s over
  {{p2_small.phases.solo.items.fwd_d00_e3_u3.wall_s}} s). Filling the node therefore
  needs both much larger items and engines that scale better than at these sizes; the measured
  scales do not reach it, and this is reported as a negative result rather than padded away.
- **Where the throughput is.** The solo calibration of the full-scale job shows the forward engine
  at {{p2_full.calibration.fwd_L120.mlups|%.1f}} MLUPS on L = 120 (45.7 M cells, P = 8, 296 threads)
  against {{p2_full.calibration.fwd_L40.mlups|%.1f}} MLUPS on L = 40 (1.69 M cells): {{fwd40_to_fwd120}}x
  more cell updates per second, i.e. about {{fwd40_to_fwd120}}x more work per thread, because the
  per-slab grid of the small case is too small to keep 37 threads busy. The way to make this node
  productive is therefore a much larger case per item, not more items.
- Bigger items help, but not enough: in the medium scale the L = 60 forward item reaches
  {{p2_medium.phases.solo.items.fwd_L60_0.mlups|%.1f}} MLUPS and keeps
  {{item_eff_medium_solo_fwd_L60_0}} of its group's cores busy, against
  {{p2_medium.phases.solo.items.fwd_d00_e3_u3.mlups|%.1f}} MLUPS and
  {{item_eff_medium_solo_fwd_d00_e3_u3}} for the L = 40 item; the AD item at L = 60 keeps
  {{item_eff_medium_solo_ad_01_L60_split}} of its 152 cores busy against
  {{item_eff_medium_solo_ad_00_L40_packed}} at L = 40. The trend says larger cases would fill more
  of the node, but the item sizes of this closed loop do not.
- The queue depth decides how long each group stays busy: in the orchestrated round of the medium
  scale the forward group works {{p2_medium.phases.conc_r1.per_group.fwd.wall_s|%.0f}} s of the
  {{p2_medium.phases.conc_r1.wall_s|%.0f}} s window, the AD group
  {{p2_medium.phases.conc_r1.per_group.ad.wall_s|%.0f}} s, the surrogate group
  {{p2_medium.phases.conc_r1.per_group.nn.wall_s|%.0f}} s and the evaluation group
  {{p2_medium.phases.conc_r1.per_group.eval.wall_s|%.0f}} s. "No waste" is therefore a property of
  a large enough item list per group, not of the orchestrator alone.
- The surrogate group cannot start before the dumped design points exist (dependency edge), so its
  idle time in the concurrent phase is a data dependency, not interference.
- The demo runs on the repository's forward and AD entry points as they exist on `main`; geometry
  multipliers are therefore not varied in the AD items and the surrogate features are the
  downsampled final density plus the drag history instead of per-step snapshots.
- Repeatability: two concurrent rounds were measured for the small and the medium scale and one
  for the full scale; the spread between the two rounds (about 1 % of the wall time) is the only
  repeatability evidence available.
- The BF16 surrogate path is trained but its speed-up is not part of the ledger (the training set
  size of the measured scales is below the size at which the BF16 matrix unit pays off).

## 8. Machine-time ledger (256-core-hours)

| job | cores requested | memory requested | queue + run (s) | measured run span (s) | node-hours (256-core-hours) | rc |
|---|---|---|---|---|---|---|
| small scale (P1 GEMM + solo + 2 concurrent rounds) | {{ledger_small.cores_requested}} | {{ledger_small.mem_requested}} | {{ledger_small.queue_plus_run_s|%.0f}} | {{ledger_small.measured_run_span_s|%.0f}} | {{ledger_small.node_hours|%.3f}} | {{ledger_small.rc}} |
| medium scale (solo + 2 concurrent rounds) | {{ledger_medium.cores_requested}} | {{ledger_medium.mem_requested}} | {{ledger_medium.queue_plus_run_s|%.0f}} | {{ledger_medium.measured_run_span_s|%.0f}} | {{ledger_medium.node_hours|%.3f}} | {{ledger_medium.rc}} |
| full scale (solo engine calibration + solo + 1 concurrent round) | {{ledger_full.cores_requested}} | {{ledger_full.mem_requested}} | {{ledger_full.queue_plus_run_s|%.0f}} | {{ledger_full.measured_run_span_s|%.0f}} | {{ledger_full.node_hours|%.3f}} | {{ledger_full.rc}} |

The ledger is injected from `evidence/job_ledger.json` (node names and site-local job identifiers
are deliberately not recorded). "queue + run" is the time until the scheduler released the job;
"measured run span" is the span between the first and the last timestamp the job's own logs
wrote, i.e. the time the node was actually busy with this work. Node-hours are counted in the
accounting unit of this work, one node-hour = the requested 256 cores for one hour, i.e. measured
run span / 3600; the corresponding core-hours are {{ledger_small.core_hours}} for the small job. Three further submissions that requested 450 GB never received a node and were
cancelled before they ran, so they consumed no node time.

## 9. Reproduction

```bash
# inside the repository, with an interpreter that can import the project
PY=<python> W=37 ALLOC=8,4,2,2 DOMAINS=0,1,...,15 SCALE=medium ROUNDS=2 OUT=p2_medium \
  bash examples/hybrid_compute_demo/hyb_p2.sh

# analysis, figures and report from the run artifacts
python3 examples/hybrid_compute_demo/analyze_p2.py --base p2_medium --out p2_medium/p2_metrics.json
python3 examples/hybrid_compute_demo/make_figures.py --evidence examples/hybrid_compute_demo/evidence \
  --out-dir examples/hybrid_compute_demo/evidence
python3 examples/hybrid_compute_demo/build_report.py \
  --evidence examples/hybrid_compute_demo/evidence \
  --template examples/hybrid_compute_demo/report_template.md \
  --out docs/hybrid_compute_demo_report.md
```

The plan presets are `smoke`, `small`, `medium`, `full`; every knob (item counts, steps, epochs,
domain allocation) can be overridden on the `make_plan.py` command line.

## 10. Completion grading

| item | grade | evidence |
|---|---|---|
| merge of the predecessor branch | done | this branch |
| uncommitted patch folded in | done (adapted, see the closure record) | `make_plan.py`, `orchestrator.py` |
| site neutralisation | done | `tests/test_hybrid_compute_demo.py::test_demo_files_are_site_neutral` |
| local dry run of the orchestrator | done (7-item smoke plan, 4 gates PASS) | closure record |
| P1 calibration | measured | `evidence/p1_analysis.json` |
| P2 small scale | measured | `evidence/p2_small_metrics.json` |
| P2 medium scale | measured | `evidence/p2_medium_metrics.json` |
| P2 full scale | measured | `evidence/p2_full_metrics.json` |
| P3 A100 comparison | cited | `a100_reference.json` |

## Closure record (HYB-CONT1)

- **Merge.** The predecessor branch was merged with `--no-ff`; the two files it changed outside
  the demo directory (`examples/suboff_ad_big.py`, `src/tensorlbm/suboff_fast_cpu.py`) were reset to
  their `main` versions, and the branch-only machine-time ledger document was dropped because it
  carried site information and lies outside the allowed file set.
- **Patch.** The uncommitted patch applied cleanly. Its plan changes were kept; the parts that
  pass a geometry-multiplier flag to the AD entry point were dropped because that flag does not
  exist on `main` and the demo may not modify files outside its own directory.
- **Desensitisation.** Site wrapper lines, scheduler environment names, module names, vendor
  library names, node names and account paths were removed from the scripts and the report; the
  repository scripts read only `PY`, `W`, `ALLOC`, `DOMAINS`, `SCALE`, `ROUNDS`, `OUT` and the wall
  budgets from the caller. A unit test enforces this.
- **Local dry run.** Before the remote runs a 7-item smoke plan was executed end to end in the
  build container (one domain per group, 8 threads per group, no NUMA binding): the serial phase
  took 73.8 s and the orchestrated phase 40.9 s, all four gates passed with zero difference. Those
  numbers come from a different machine and are not part of the measured results; the smoke plan is
  the `smoke` preset of `make_plan.py`.
- **Jobs.** Three jobs ran on the asynchronous batch lane of the site scheduler (256 cores
  requested each, exclusive lease, no node named): the small, the medium and the full scale. The
  machine time is in `evidence/job_ledger.json`. Three earlier submissions asked for 450 GB of
  memory and never received a node; they were cancelled and resubmitted with a 300 GB request,
  which started within a minute.
- **Scan.** The repository scan for IP addresses, absolute host paths, account paths and
  platform-internal identifiers returns no hit inside the demo directory or the report; the
  remaining hits are pre-existing files of `main` outside this change.
- **Leftovers.** (1) the A100 receipt behind `a100_reference.json` is not in this repository and
  could not be re-verified; (2) the node is not filled at any measured scale, the minimum load is
  extrapolated rather than measured; (3) the interference phase of the GEMM calibration ran two
  precisions instead of three because the job used four domains; (4) independent verification is
  pending.
