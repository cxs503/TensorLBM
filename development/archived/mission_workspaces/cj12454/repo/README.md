# TensorLBM

[English](README.md) | [简体中文](README.zh-CN.md)

TensorLBM is a PyTorch lattice Boltzmann solver for fluid dynamics.

| I want to… | Start here |
| --- | --- |
| Run a simulation | [Quick start](#installation) · [Examples](examples/) · [Droplet impact case manual](docs/benchmarks/droplet_impact.md) |
| Find a benchmark case manual | [Tutorial index and PDF/Word downloads](docs/benchmarks/tutorials/README.md) |
| Check a numerical claim | [Validation matrix](benchmarks/validation_matrix/README.md) · [Benchmark status](benchmarks/STATUS.md) |
| Change the solver | [Python package](src/tensorlbm/) · [Tests](tests/) · [Contributing](CONTRIBUTING.md) |
| Find a report or a moved file | [Documentation](docs/README.md) · [Directory guide](docs/architecture/repository_layout.md) · [Old → new paths](docs/architecture/migration_manifest.csv) |

**Tensor ecosystem vision and boundary contract:** [AI-era ecosystem vision](https://github.com/cxs503/TensorPlatform/blob/main/docs/architecture/TENSOR_ECOSYSTEM_AI_ERA_VISION.md). Read this before adding cross-project features.
**Project charter:** [TensorLBM — lattice Boltzmann solver charter](docs/PROJECT_CHARTER.md) — ownership, non-goals, integration contract, and quality gates.

**System-wide overview:** [Tensor Ecosystem System Overview](https://github.com/cxs503/TensorPhysics/blob/main/docs/SYSTEM_OVERVIEW.md) — architecture, repository boundaries, shared contracts, end-to-end workflow and icebreaker application roadmap.


[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/cxs503/TensorLBM/blob/main/examples/notebooks/quickstart.ipynb)
[![Quick Start](https://img.shields.io/badge/Quick%20Start-Get%20Started-blue)](#installation)
[![AI4S Apps](https://img.shields.io/badge/AI4S%20Apps-Industry%20Workflows-6f42c1)](docs/AI4S_APPS.md)
[![Browser Platform](https://img.shields.io/badge/Browser%20Platform-FastAPI%20%2B%20WebUI-0ea5e9)](docs/PLATFORM.md)
[![HPC Benchmarks](https://img.shields.io/badge/HPC%20Benchmarks-Validated%20Cases-16a34a)](#quantitative-validation-summary)

> D2Q9 · D3Q19 · D3Q27 · BGK · MRT · TRT · RLBM · Cumulant · LES · RANS · AMR · DG-LBM · AI turbulence closure · Multi-GPU

```bash
# Quick-start: cylinder flow at Re=200
pip install -e .
PYTHONPATH=src python examples/cylinder_flow.py --nx 128 --ny 48 --re 200 --n-steps 500
```

```python
# Minimal Python API — copy-paste and run
import torch
from tensorlbm import equilibrium, macroscopic, collide_bgk, stream

ny, nx = 64, 128
f = equilibrium(torch.ones(ny, nx), torch.zeros(ny, nx), torch.zeros(ny, nx))
for _ in range(200):
    f = collide_bgk(f, tau=0.6)
    f = stream(f)
```

---

## Role as a programmable scientific instrument

In the Agent-first science factory, TensorLBM is a **specialist numerical instrument** that an authorized Agent can use through explicit, testable solver interfaces. It owns LBM fluid numerics and solver-specific verification; it does not own global research planning, cross-repository orchestration, or the acceptance of its own results.

The long-term contract is to make experiments parameterized, observable, reproducible, and verifiable: declare supported physics and limits, expose diagnostics and artifacts, and link results to benchmark evidence. External and Tensor solvers can coexist in one research campaign; use the method that fits the physics and evidence requirements.

**Architecture:** [Science Factory Architecture](https://github.com/cxs503/TensorPhysics/blob/main/docs/SCIENCE_FACTORY_ARCHITECTURE.md) · [System Overview](https://github.com/cxs503/TensorPhysics/blob/main/docs/SYSTEM_OVERVIEW.md)

## Role in the Tensor ecosystem

TensorLBM is the specialist **lattice Boltzmann fluid solver** in the Tensor engineering ecosystem. It provides fluid-flow and related multiphysics capabilities; TensorPhysics is responsible for cross-solver workflow orchestration and field exchange, while TensorPlatform owns shared data, experiment, and model-lifecycle services.

For the icebreaker application, TensorLBM may provide fluid loads and flow-field data to a coordinated FEM/DEM workflow after interface mapping, time synchronization, conservation, and sensitivity are verified. DG-LBM is a capability within this repository, not a separate TensorDG project.

AI turbulence closures and flow-model pipelines are useful foundations for AI-assisted CFD. They should not be described as a validated icebreaking-resistance surrogate: that requires a separately curated dataset, held-out validation, uncertainty assessment, and comparison with trusted high-fidelity simulations or experiments.

## What's new in v0.3

- **Solver reference application**: `app/backend/` provides an optional FastAPI interface for launching and inspecting TensorLBM jobs; it is not the general-purpose TensorPlatform.
- **AI pipeline 三件套**：SUBOFF、AI-LES、Flow-Transformer 三条 AI4Science 流水线已接入平台骨架。
- **Local agent integration example**: `app/backend/agent_core.py` demonstrates task entry points for this solver; cross-project agent runtime and orchestration belong to TensorPlatform.
- **库 + 平台双形态**：保留 `src/tensorlbm/` 研究库能力，同时面向浏览器与后端场景提供工程入口。

## 3 个差异化

1. **真实工业 case**：以 SUBOFF 等工业流体场景为核心，覆盖工程导向数据与验证路径。  
2. **Solver workflow example**：展示几何/数据准备、仿真求解、AI 训练与推理的可组合流程；通用跨领域编排由 TensorPlatform 负责。  
3. **Browser + Agent demo**：提供面向 TensorLBM 的示范界面与 Agent 接入样例，不替代通用 TensorPlatform。

## What TensorLBM provides

- A curated stable API in `tensorlbm.api`, with legacy lazy root exports in `tensorlbm`
- **D2Q9**, **D3Q19**, and **D3Q27** lattice primitives (lattice constants + `equilibrium`/`macroscopic`):
  D2Q9 `C`/`W`/`OPPOSITE` → `equilibrium`/`macroscopic`, D3Q19 `C3D`/`W3D`/`OPPOSITE3D` →
  `equilibrium3d`/`macroscopic3d` (both in the curated `tensorlbm.api`);
  D3Q27 `C`/`W`/`OPPOSITE`/`W_EXACT64` → `equilibrium27`/`macroscopic27` in
  `tensorlbm.d3q27` (the 27-velocity primitives are not re-exported by `tensorlbm.api`)
- **BGK**, **MRT**, **TRT**, **RLBM** (Regularized), and **Cumulant** collision operators for 2D and 3D
- **Adaptive Mesh Refinement (AMR)**: dynamic patch management for D2Q9 and D3Q19, up to 5 refinement levels with Filippova–Hänel interface exchange, and multiple refinement indicators (non-equilibrium, vorticity, gradient, boundary-layer).  Conservative **reflux correction** for structured 2:1 AMR is *audited stable* for the audited scope (registry `lbm.amr.reflux_restrict`: `developing` — mechanics/conservation evidence, no error band against an external reference yet) — 1-D scalar ladder with machine-precision mass conservation and a D2Q9 cavity interface-flux ledger; see `docs/amr-reflux-maturation.md`
- **DG-LBM hybrid solver**: nodal Discontinuous-Galerkin LBM with P1-Lobatto DG advection, SSP-RK3 time stepping, DG↔LBM P0 interface coupling, and support for 2D cylinder / 3D sphere / SUBOFF hull flows
- **LES turbulence models**: Smagorinsky, Dynamic Smagorinsky (Germano identity), WALE, Vreman — for D2Q9, D3Q19, and D3Q27
- **RANS turbulence models**: k-ε (`KESolver`) and k-ω SST (`KOmegaSSTSolver`)
- Non-Newtonian **power-law BGK** rheology utilities (shear-rate, apparent viscosity, variable-τ collision)
- **Multiphase flow** (D2Q9 & D3Q19): Shan-Chen single/two-component, Color-Gradient, Free-Energy phase-field
- **Immersed Boundary Method (IBM)**: direct-forcing IBM in 2D and 3D with 2-point hat and 4-point cosine delta kernels
- **Thermal LBM**: double-distribution-function model (D2Q9+D2Q5 / D3Q19+D3Q7) with Boussinesq buoyancy
- **Conjugate heat transfer (CHT)**: coupled fluid–solid heat conduction with interface boundary conditions
- **Aeroacoustics**: Ffowcs Williams–Hawkings (FWH) far-field solver, SPL spectrum, and OASPL computation
- **AI turbulence models**: MLP eddy-viscosity, FNO2d neural operator, Transformer-based self-supervised flow model, DNS-to-LES data pipeline, AI-embedded LBM collision
- Boundary conditions: bounce-back, **Zou/He** inlet-velocity and outlet-pressure BCs, Bouzidi interpolated bounce-back, **moving-wall** (Ladd 1994), **far-field**, **sponge/absorbing-layer** outlet BC, **rough-wall** (equivalent sand-grain), JONSWAP irregular-wave inlet
- **Turbulent inlet profiles**: log-law, power-law, parabolic, Blasius, Womersley, synthetic turbulence 2D, DFSEM, Digital Filter Method
- **Turbulence statistics**: `TurbulenceStatsAccumulator`, Reynolds stresses, turbulence intensity, turbulence length scale
- **Streamline / pathline tracing**: 2D and 3D integration, uniform/line seed points, residence-time computation
- **Surface & volume integrals**: mass flow rate, area average, surface force/moment, force/moment coefficients, pressure drop
- Momentum-exchange force diagnostics (drag/lift) for 2D and 3D obstacles
- **Multi-GPU domain decomposition**: `MultiGPUSolver2D/3D`, halo exchange, auto-decompose
- **Multi-backend dispatch**: `torch` (default), `paddle`, `mindspore` via `get_backend` / `set_backend`
- **Marine engineering**: Wigley / Series60 / KCS hull CAD, SUBOFF submarine CAD, propeller (KP-505), Airy and JONSWAP wave BCs
- **Benchmark runners**: cylinder flow, sphere flow (D3Q19/D3Q27), ship hull flow, SUBOFF resistance, ellipsoid, airfoil (NACA 4-digit), propeller, IBM propeller, actuator disk, backward-facing step, lid-driven cavity, rotating cylinder, turbulent channel, sloshing tank, pipeline flow, dam break, porous media (2D/3D), multiphase water entry
- **Post-processing**: Strouhal FFT, Q-criterion, λ₂-criterion, vorticity, VTK/HDF5/XDMF export, streamlines, force coefficients, wake profiles
- Batch Reynolds-number parameter scan (`examples/param_scan.py`)
- Automated tests and CI

## Engineering principles

1. **Stable API first**: keep public exports intentional and backward-compatible.
2. **Composable solver core**: isolate lattice math, solver stepping, and boundary logic.
3. **Reproducible runs**: parameterized CLI + deterministic run folder layout + metadata snapshot.
4. **Fast feedback loops**: smoke tests and CI on push/PR.
5. **CPU-first defaults, GPU-ready shape**: default to CPU, but keep interfaces ready for device scaling.
6. **Multi-backend**: PyTorch is the default; Paddle and MindSpore backends are selectable at runtime.

## Documentation / 文档

- **[AI4S 应用目录 / AI4S Apps](docs/AI4S_APPS.md)** – 面向工业流体问题的 AI4Science 应用列表、输入输出约定与示例入口。
- **[Browser Platform 说明](docs/PLATFORM.md)** – 平台架构、用户旅程、部署形态与与库边界说明。
- **[Pre-trained Models](docs/PRETRAINED_MODELS.md)** – 可直接下载的 checkpoint 列表与使用说明。
- **[Cahn–Hilliard 核心修正与实算验收](docs/audits/ch_core_20261117/README.md)** – D2Q9/D3Q19 phase moments, analytic growth/decay, grid refinement, evolved planar interfaces, and explicit failed strong-capillarity runs. Impact remains exploratory.
- **[液滴入水基准教程 / Droplet-Impact Benchmark](docs/benchmarks/droplet_impact.md)** – 2D Free-Energy case, phase-field contours, diagnostic curves, CSV history, and validation plan.
- **[Couette–Poiseuille 混合驱动通道流教程 / Couette–Poiseuille Channel Flow](docs/benchmarks/tutorials/couette_poiseuille.md)** – 上壁滑动 + 体积力叠加的解析验证：可运行片段带断言，剖面 L2 误差 7.40e-04，关键量逐项误差均 <3%。
- **[软件说明书 / Software Manual](docs/software_manual.md)** – 完整的船舶与海洋工程算例说明、定量 benchmark 对比和 API 参考。
  Full ship & ocean engineering benchmark documentation, quantitative comparisons, and API reference.
- **[SUBOFF Platform Manual](docs/suboff_platform_manual.md)** – 完整 SUBOFF 全附件案例的 CLI / Platform 运行步骤、精度判据与结果解读。
- **[HPC + AI: AI Turbulence Models](docs/ai_turbulence.md)** – Agent-driven 数据生成 → SQLite 入库 → AI 湍流模型训练 → AI 模型嵌入 LBM 的端到端示范 (`tensorlbm.ai`).
- **[Accuracy-recommendation evidence gate](docs/accuracy_recommendation_evidence_gate.md)** – fail-closed physical-evidence admission before an accuracy recommendation.
- **[Development Workflow](docs/development_workflow.md)** – single entrypoint for setup, checks, platform startup, and output naming conventions.
- **[Observability Notes](docs/observability.md)** – job lifecycle, output schema, and failure-triage checklist.

## Model Checkpoints

- **SUBOFF v0.3 checkpoint**: [`models/suboff_v0.3.pt`](models/suboff_v0.3.pt)
- 完整模型说明、输入约定与加载示例见 [`docs/PRETRAINED_MODELS.md`](docs/PRETRAINED_MODELS.md)

## Installation

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

Optional extras for the deployable web platform:

```bash
cd app && pip install -r requirements.txt
```

## Run the cylinder-flow example

Default run:

```bash
PYTHONPATH=src python examples/cylinder_flow.py
```

Small smoke run:

```bash
PYTHONPATH=src python examples/cylinder_flow.py \
  --nx 64 --ny 24 --radius 4 --n-steps 20 --output-interval 10 \
  --run-name smoke --overwrite
```

Useful options:

- `--nx`, `--ny`: grid size
- `--u-in`, `--re`, `--radius`: flow and geometry parameters
- `--n-steps`, `--output-interval`: runtime and output cadence
- `--output-root`, `--run-name`, `--overwrite`: output organization
- `--backend`: `torch` (default), `paddle`, or `mindspore`
- `--resume-checkpoint`: resume from an existing checkpoint directory
- `--device`: `cpu` (default), `sdaa`, or `cuda` — these are the choices the example
  CLI accepts; the library-level `tensorlbm.api.resolve_device` additionally supports
  `mps` and other torch-plugin accelerators, but the example scripts do not expose them
- `--num-threads`: PyTorch CPU thread count for multicore runs on `cpu`

## Run the sphere-flow example (3D)

```bash
PYTHONPATH=src python examples/sphere_flow_3d.py \
  --nx 60 --ny 30 --nz 30 --radius 4 --n-steps 50 --output-interval 25 \
  --run-name smoke --overwrite
```

## Generate a lid-driven cavity demo GIF

```bash
PYTHONPATH=src python examples/make_demo_gif.py --overwrite
```

This runs a 2000-step cavity simulation, saves one frame every 50 steps, and
writes a GIF to:

```text
outputs/lid_driven_cavity/demo_gif/lid_driven_cavity_demo.gif
```

The GIF is generated locally by the command above; it is not included in a clean checkout.


## Run the ship CAD-to-flow workflow

```bash
PYTHONPATH=src python examples/ship_hull_flow.py \
  --hull-type wigley \
  --nx 80 --ny 40 --nz 30 \
  --hull-length 40 --hull-beam 6 --hull-draft 8 \
  --re 200 --n-steps 2000 --output-interval 200 \
  --export-stl --run-name ship_workflow --overwrite
```

This workflow writes CAD artefacts (`cad_preview.png`, optional `hull.stl`),
solver outputs (`run_metadata.json`, `forces.csv`, `flow_step_*.png`), and
post-processing files (`postprocess_summary.json`, `wake_profile.csv`).

## Run the DG-LBM hybrid solver

```bash
# 2D cylinder with DG advection bands
PYTHONPATH=src python examples/dg_lbm_cylinder_hybrid.py

# 3D sphere with DG-LBM hybrid
PYTHONPATH=src python examples/dg_lbm_sphere_hybrid.py

# SUBOFF with real DG solver (use_real_dg=True)
PYTHONPATH=src python examples/dg_suboff_highre_mrt.py
```

## Run the AI turbulence pipeline

```bash
# DNS data generation → SQLite → AI model training → AI-embedded LBM
PYTHONPATH=src python examples/ai_dns_case.py
PYTHONPATH=src python examples/ai_turbulence_pipeline.py
```

## FNO2d surrogate benchmark

Train a Fourier Neural Operator to replace per-query LBM simulation and
benchmark inference speed against direct simulation (default: 64 × 64 grid,
100 training cases, 25 epochs — runs in ~5 minutes on CPU):

```bash
PYTHONPATH=src python examples/ai_fno2d_demo.py
```

Pre-generated benchmark artifacts are in
[`docs/benchmarks/ai_fno2d/`](docs/benchmarks/ai_fno2d/):

| Metric | Value |
|---|---|
| FNO2d final val MSE | ~2 × 10⁻⁴ |
| LBM avg / case (64² grid, 60 steps) | 0.41 s |
| FNO2d inference avg / case | 0.0021 s |
| **Speedup** | **~195×** |

![FNO2d loss curve](docs/benchmarks/ai_fno2d/loss_curve.png)

> The surrogate trades a small accuracy loss for roughly 200× faster evaluation
> — useful for parameter sweeps and real-time design-space exploration.

## Batch parameter scan

```bash
PYTHONPATH=src python examples/param_scan.py \
  --re 20 40 80 100 --nx 160 --ny 60 --n-steps 2000 --output-interval 100
```

## Output organization

Each run writes into:

```text
outputs/
  cylinder_flow/
    <run-name>/
      run_metadata.json
      forces.csv
      flow_step_000200.png
      ...
  sphere_flow/
    <run-name>/
      run_metadata.json
      flow_step_000100.png
      ...
```

`run_metadata.json` includes configuration, derived physical parameters (`nu`, `tau`), runtime info, and diagnostics history.

### Restart / resume runs

- CLI: pass `--resume-checkpoint <run_dir>` (directory containing `checkpoint_f.pt` and `checkpoint_meta.json`).
- Platform API (`/api/solve/cylinder-flow` and `/api/solve/sphere-flow`):
  - `resume_checkpoint`: explicit checkpoint directory path, or
  - `resume_from_job_id`: resume from the latest checkpoint of an existing job.

## Tests and checks

Run tests:

```bash
PYTHONPATH=src pytest -q
```

GitHub Actions runs the same test suite (`PYTHONPATH=src pytest` scope plus `app/tests`) on
every push and pull request, adding coverage, coverage-report upload, per-test timeout and
JUnit reporting on top of the command above.

## API layering

- Stable compatibility-oriented API: `tensorlbm.api`
- Fast-evolving API surface: `tensorlbm.experimental`
- Grouped domain namespaces for new code: `tensorlbm.lattice_models`, `tensorlbm.physics`, `tensorlbm.cad`
- AI turbulence sub-package: `tensorlbm.ai`
- Backend dispatch: `tensorlbm.backends` — `torch` (default), `paddle`, `mindspore`

## Quantitative validation summary

| Benchmark | Parameter | TensorLBM | Reference | Error |
|-----------|-----------|-----------|-----------|-------|
| 2D cylinder flow (D=16, 20D×14D, 9000 steps, Re=100) | St and Cd | St 0.1705, Cd 1.5445 | St 0.16300, Cd 1.3300 (`docs/CASE-KARMAN-RE100.md`, literature table of arXiv:1504.03949v2) | St +4.60% (pass), Cd +16.13% (honest FAIL against the 8% gate) |
| Square cylinder Re=100 (D=20, 40D×40D, 60000 steps, D2Q9 MRT) | Cd and St | Cd 1.5093, St 0.1492 | Cd 1.48 (Norberg 1993, JWEIA 49:187-196), St 0.147 (2D numerical cluster, arXiv:2411.03124v4 Table 1) | Cd +1.98%, St +1.50% (both pass the 5% mission gate and the 8% benchmark tolerance; case `benchmarks/LBM-SQUARE-CYL-RE100-NORBERG`) |
| Sloshing tank | Natural frequency ω₁ | Faltinsen formula | Faltinsen (1978) | < 2% |
| Near-bed pipeline | Strouhal St (Re=200, e/D=0.5) | measured | Bearman & Zdravkovich (1978) | — |
| Turbulent channel | Log-law slope κ (Re_τ=100) | ≈ 0.41 | 0.41 (von Kármán) | < 5% |
| Wigley ship workflow | Cb error + symmetry checks (Re=200) | Cb error < 25%, \|Cd\| > 0, \|Cs\|/\|Cd\| < 0.1, \|Cl\|/\|Cd\| < 0.25 | analytical Cb + symmetry | pass |
| Marine geometry library | Multi-hull CAD consistency (Wigley/Series60/KCS + SUBOFF variants) | ship Cb checks + SUBOFF volume monotonicity | analytical coefficients + topology expectation | pass |
| Lid-driven cavity | u-centreline (Re=100,400,1000) | matched | Ghia et al. (1982) | < 1% |
| DG-LBM convergence | MMS spatial order (P1 elements) | O(Δx²)–O(Δx³) | manufactured solution | pass |
| Airfoil (NACA 4-digit) | C_L and C_D | within reference band | XFOIL / panel method | — |

Run the full benchmark suite:

```bash
PYTHONPATH=src python benchmarks/bench_marine.py
PYTHONPATH=src python benchmarks/bench_multiphase.py
PYTHONPATH=src python benchmarks/bench_dam_break.py --fast
PYTHONPATH=src python benchmarks/bench_mlups.py --collisions all --device cpu
```

`bench_multiphase.py` includes 2D + 3D multiphase benchmarks: static droplet, SCMP spinodal decomposition, Free-Energy phase-field droplet relaxation, and D3Q19 3D static droplet / 3D spinodal decomposition.

`bench_mlups.py` compares throughput of BGK / MRT / TRT / RLBM collision operators on D2Q9 and D3Q19 grids.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for the development workflow, coding conventions, and how to add a new solver or benchmark.

## Tensor ecosystem integration

This repository's role, interface boundaries, data-exchange requirements and recommended integration path are documented in [Ecosystem Integration](docs/ecosystem-integration.md).
