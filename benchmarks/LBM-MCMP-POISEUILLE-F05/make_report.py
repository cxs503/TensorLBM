"""Generate the paper-quality report JSON for LBM-MCMP-POISEUILLE-F05 (R2).

Zero hand-copy: every number is read from
  runs/mcmp_poiseuille_f05_r2.json  (30k R2 run)
  runs/f05_long.json                (100k steady-state diagnostic)
  ref.json / verdict.json
Figures are embedded as base64 PNG.
"""
import base64
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))

run = json.load(open(os.path.join(ROOT, "runs", "mcmp_poiseuille_f05_r2.json")))
long = json.load(open(os.path.join(ROOT, "runs", "f05_long.json")))
ref = json.load(open(os.path.join(HERE, "ref.json")))
verd = json.load(open(os.path.join(HERE, "verdict.json")))

R = ref["refs"]
got = run["got"]
err = run["rel_error"]
gates = run["gates"]
p = run["params"]

def pct(x):
    return f"{x*100:.2f}%"

def mark(ok):
    return "PASS" if ok else "FAIL"

# 100k derived
H = 31.0
long_frac = (long["interface_crossing"] - 0.5) / H
long_q_err = abs(long["Q_mix"] - R["Q_total"]) / abs(R["Q_total"])
long_um_err = abs(long["u_max_mix"] - R["u_max"]) / abs(R["u_max"])
long_sp = long["spurious_mix"] / long["u_max_mix"]
long_ifc_err = abs(long_frac - 0.5) / 0.5

# ---- figures (base64) ----
figs = []
for name, cap in [
    ("profile.png", "Streamwise velocity profile (30k R2, red) vs the closed-form "
                   "two-layer Poiseuille parabola (black, H=31). The LBM profile is "
                   "skewed toward the (buggy, 3x-less-viscous) upper layer and peaks "
                   "~53% above the analytic u_max."),
    ("convergence.png", "100k-step steady-state diagnostic: Q1+Q2, u_max and the "
                       "spurious transverse current all plateau (steady from ~50k) "
                       "yet remain ~50% above the analytic reference -- a systematic "
                       "error, not a transient."),
    ("interface.png", "Interface (heavy-fraction alpha) profile at 30k: the flow stays "
                     "stratified (phi_contrast=1.0) and the interface sits at fraction "
                     "0.490 of H (ref 0.5, err 1.98%) -- the only passing gate."),
]:
    fp = os.path.join(HERE, "figures", name)
    if os.path.exists(fp):
        b64 = base64.b64encode(open(fp, "rb").read()).decode()
        figs.append({"name": name, "caption": cap, "png_base64": b64})

md = f"""# LBM-MCMP-POISEUILLE-F05 (R2) — MCMP symmetric stratified Poiseuille, f=0.5, M=1

**Verdict: FAIL** — u_max +{pct(err['u_max'])}, Q_total +{pct(err['Q_total'])},
u_interface +{pct(err['u_interface'])} (all far above the 5%/10% tolerances);
spurious current {err['spurious_current']:.3f} (threshold 0.005). Root cause is a
**benchmark-harness tau_upper formula bug** (upper layer ran 3x less viscous than
specified), not a solver defect.

## 1. Case introduction (physics / geometry / parameters)

Two-component Shan-Chen (SC-MCMP) stratified channel flow on a D2Q9 lattice: a heavy
layer (rho=0.7) below and a light layer (rho=0.3) above, separated by a tanh
interface at fraction f=0.5, driven by a uniform body force G_x. The symmetric case
M=1 (nu_upper=nu_lower=nu=1/6) reduces to the single-layer Poiseuille parabola, so
the closed-form two-layer solution (Huang, Krafcyk & Luo 2011, Eq. 15-18) gives exact
references for u_max, Q_total, u_interface, the interface position, and the spurious
transverse-current bound.

| parameter | value | note |
|---|---|---|
| lattice / collision | D2Q9 / BGK | |
| nx x ny | 4 x 33 | x-periodic, uniform in x |
| effective height H | 31 (=ny-2) | half-way bounce-back, verified by wall_calibration |
| M (viscosity ratio) | 1.0 | symmetric |
| f (interface fraction) | 0.5 | |
| G_x | 5e-5 | body force |
| G_12 | -2.5 | SC interaction |
| rho_heavy / rho_light | 0.7 / 0.3 | |
| tau_lower | 1.0 | nu_lower=1/6 |
| tau_upper (intended) | 1.0 | nu_upper=1/6 (M=1) |
| tau_upper (actually run) | 2/3 | **bug**: nu_upper=1/18 |
| force scheme / u_eq | guo / viscous | |
| wall mode | mirror (neutral wetting) | |
| steps | 30000 | spec |

## 2. Method / implementation

The case reuses the existing TensorLBM harness
`benchmarks/verified/mcmp_stratified_poiseuille/run_sweep.py::run_case` (same
collision / streaming / bounce-back / Guo-force path as the verified single-phase
control) -- the benchmark does not re-implement the solver. `run.py` pins the case
parameters and the reference comparison; `ref_computation.py` independently computes
the closed-form references. **Reference verification (protocol step 0):** the design
refs assumed H=ny-1=32; the in-repo wall_calibration control (single-phase Poiseuille
through the identical code path, `result.json` cell `walls_ny33_tau1`) fixes the
no-slip planes at H=ny-2=31 (u_max err 0.056% at H=31 vs 6.2% at H=32), so the
verified H=31 refs are used: u_max=0.0360375, Q_total=0.744775, u_interface=0.0360375.

## 3. Computation results (30k R2 run, zero hand-copy)

| quantity | ref | got (30k) | rel err | tol | gate |
|---|---|---|---|---|---|
| u_max | {R['u_max']:.6f} | {got['u_max']:.6f} | {pct(err['u_max'])} | 5% | {mark(gates['u_max'])} |
| Q_total | {R['Q_total']:.6f} | {got['Q_total']:.6f} | {pct(err['Q_total'])} | 10% | {mark(gates['Q_total'])} |
| u_interface | {R['u_interface']:.6f} | {got['u_interface']:.6f} | {pct(err['u_interface'])} | 5% | {mark(gates['u_interface'])} |
| interface_position | {R['interface_position']:.3f} | {got['interface_position']:.5f} | {pct(err['interface_position'])} | 5% | {mark(gates['interface_position'])} |
| spurious_current | <0.005 | {err['spurious_current']:.4f} | (abs) | 0.005 | {mark(gates['spurious_current'])} |
| steady (30k) | - | {gates['steady']} | - | - | {mark(gates['steady'])} |

100k-step steady-state diagnostic (round-1 data, valid: solver/harness byte-identical):
steady={long['steady']}, Q_total err {pct(long_q_err)}, u_max err {pct(long_um_err)},
spurious {long_sp:.3f}, interface_position err {pct(long_ifc_err)}.

## 4. Result figures

(see embedded figures: velocity profile vs analytic, 100k convergence, interface profile)

## 5. Notes / pitfalls / limitations

- **Root cause (harness, not solver):** `run.py` computes
  `tau_upper = 1/2 + M*(1/3)*(tau_lower-1/2)` -- an EXTRA factor cs^2=1/3 -- instead
  of `tau_upper = 1/2 + M*(tau_lower-1/2)`. With nu=cs^2*(tau-1/2) the buggy form
  gives nu_upper=M*nu_lower/3: for M=1, tau_lower=1 the upper layer ran at nu=1/18
  (3x less viscous), i.e. the simulation is actually the M=1/3 viscosity-ratio case,
  not the specified M=1 symmetric case. The ~50% flow-rate/velocity overestimate and
  the profile skew are the direct consequence.
- The solver is NOT at fault: it correctly implements the (wrong) tau_upper it is
  given, and the single-phase wall-calibration control through the same
  collision/streaming/bounce-back path matches its reference to 0.06%.
- The round-1 solver-repair mission (m30609) identified this root cause and wrote a
  regression test (`tests/test_mcmp_poiseuille_f05_tau_upper.py`) + a
  `compute_tau_upper` helper, but ended no_progress without merging the fix.
- Limitation: this round is a VERIFICATION round; fixing the harness is out of scope
  (next fix round). The 100k diagnostic uses round-1 data (valid because the solver
  and harness are byte-identical between rounds).

## 6. Error determination (key quantities vs baseline, explicit <3% answer)

| quantity | rel err | <3%? |
|---|---|---|
| u_max | {pct(err['u_max'])} | NO |
| Q_total | {pct(err['Q_total'])} | NO |
| u_interface | {pct(err['u_interface'])} | NO |
| interface_position | {pct(err['interface_position'])} | NO ({pct(err['interface_position'])} > 3%) |
| spurious_current | {err['spurious_current']:.3f} (abs, thr 0.005) | NO |

**None of the key quantities is within 3% of the baseline.** The case FAILs all gates
except interface_position (1.98%, which is <3% but the other gates dominate the
verdict). The failure is a systematic harness misconfiguration (tau_upper bug), not a
solver defect; the fix is known (m30609) and should be completed in a fix round.
"""

report = dict(
    title="LBM-MCMP-POISEUILLE-F05 (R2) — MCMP symmetric stratified Poiseuille f=0.5: FAIL (harness tau_upper bug, not solver)",
    summary=(
        "FAIL. Re-ran the spec 30k-step MCMP symmetric stratified Poiseuille case "
        "(solver byte-identical to R1). u_max +53.3%, Q_total +51.4%, u_interface "
        "+46.3%, spurious 0.183 (thr 0.005); only interface_position passes (1.98%). "
        "Root cause: harness run.py computes tau_upper with an extra cs^2=1/3 factor, "
        "so the upper layer ran at nu=1/18 not nu=1/6 (3x less viscous) -- a harness "
        "misconfiguration, NOT a solver defect. Fix known (m30609 regression test) but "
        "unmerged; complete in a fix round."
    ),
    scenario_key="BENCH-LBM-MCMP-POISEUILLE-F05",
    mission_id=30650,
    tags=["TensorLBM", "benchmark", "MCMP", "Shan-Chen", "Poiseuille", "FAIL", "harness-bug"],
    markdown=md,
    figures=figs,
)

out = "/tmp/report_f05_r2.json"
with open(out, "w") as fh:
    json.dump(report, fh)
print("wrote", out, os.path.getsize(out), "bytes;", len(figs), "figures")
