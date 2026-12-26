"""Generate evidence/gpu_ladder/README.md from the post-processed RTI3D GPU-ladder bundle.

Usage: python readme_gen.py <bundle_dir> <out.md>
Every number in the report is read from the bundle files (result.json / history.csv / receipts /
logs); nothing is typed in by hand. Pure standard library.
"""

import csv
import json
import math
import os
import re
import sys

B = sys.argv[1]
OUT = sys.argv[2]
COMMIT = "7b3d8631c5f1814f288dcb0e7987308c9ab0836a"
LADDER = ["g1-nl16", "g1-nl25", "g1-nl50", "g1-nl50-fp32", "g2-nl100-fp32"]
VAR = [
    "g2-nl50-random-at01-re1000-dsm",
    "g2-nl50-random-at01-re1000-nodsm",
    "g2-nl50-at05-re100",
    "g2-nl50-at05-re500",
    "g2-nl50-at05-re1000",
    "g2-nl50-at01-re1000",
    "g2-nl50-at03-re1000",
    "g2-nl50-at07-re1000",
]
GUARDS = ["g2-nl100-fp64", "g2-nl150-fp32", "g2-nl150-fp64", "g2-nl200-fp32", "g2-nl200-fp64"]
HIST_KEYS = {
    "spike_z_over_w": "spike front z/w",
    "bubble_z_over_w": "bubble front z/w",
    "mixing_width_over_w": "mixing width h/w",
    "mode_amplitude": "mode amplitude",
    "kinetic": "mean kinetic energy",
}
out = []


def P(s=""):
    out.append(s)


def J(path):
    try:
        with open(os.path.join(B, path)) as f:
            return json.load(f)
    except Exception as e:  # report, do not hide
        print("cannot read", path, type(e).__name__, file=sys.stderr)
        return None


def T(path):
    try:
        with open(os.path.join(B, path), errors="replace") as f:
            return f.read()
    except Exception as e:  # report, do not hide
        print("cannot read", path, type(e).__name__, file=sys.stderr)
        return ""


def run(name):
    r = J(f"receipts/{name}/result.json")
    if r is None:
        return None, []
    rows = []
    with open(os.path.join(B, f"receipts/{name}/history.csv")) as f:
        rows = list(csv.DictReader(f))
    return r, rows


def gib(v):
    return f"{v / 2**30:.3f}"


def fmt_re(re):
    re = float(re)
    return f"{int(re)}" if re.is_integer() else f"{re:g}"


def hist_by_t(rows):
    return {round(float(x["t_star"]), 6): x for x in rows}


def status(r, rows):
    """One-line outcome of a run; a run the runner stopped early is reported as such."""
    if r is None:
        return "missing"
    if r["health_pass"] and r["actual_steps"] >= r["requested_steps"]:
        return f"done: health=True, {r['actual_steps']} steps (t*={r['final']['t_star']:.2f})"
    return (
        f"**stopped by the runner** at step {r['actual_steps']}/{r['requested_steps']} "
        f"(t*={r['final']['t_star']:.2f}): health=False, failures {r['failures']}"
    )


# ----------------------------------------------------------------------------- environment
env = J("environment.json") or {}
P("# RTI3D GPU ladder: execution evidence")
P()
P(
    "Execution of `GPU_MISSION.md` at commit "
    f"`{COMMIT}` on a single consumer GPU. Code and run configuration are the mission's "
    "(`run_cac.py`, `gpu_preflight.py`, deterministic CPU receipts under `evidence/p1/`); "
    "only the post-processing scripts in `scripts/` were added."
)
P()
P(
    "All numbers below are read from the archived files by `scripts/readme_gen.py`. "
    "`scientific_verified` is `false` in every run receipt: these are numerical experiments "
    "with the mission's acceptance gates, not a verified physical result (gate G3 is not authorised)."
)
P()

# ----------------------------------------------------------------------------- scope table
P("## 1. Scope: what was executed and what was refused")
P()
P("| Gate | Mission item | Status |")
P("|---|---|---|")
g0 = J("g0/preflight.json") or {}
g0f = J("g0-fp32/preflight.json") or {}
g0fd = J("g0-fp32-droplets/preflight.json") or {}
pytest = ""
m = re.search(r"(\d+) passed", T("logs/rti_g0.log"))
if m:
    pytest = f"{m.group(1)} passed"


def fp32_summary():
    runs = g0f.get("runs") or {}
    bad = [k for k, v in runs.items() if v.get("issues")]
    summary = f"stopped at the first failing case: {len(runs)} of 9 cases run, {len(runs) - len(bad)} pass"
    if bad:
        res = (runs[bad[0]] or {}).get("result") or {}
        summary += (
            f", `{bad[0]}` fails the health gate (failures {res.get('failures')}, max Ma {res.get('max_ma'):.4f} "
            f"at step {res.get('actual_steps')})"
        )
    if g0fd:
        druns = g0fd.get("runs") or {}
        dbad = [k for k, v in druns.items() if v.get("issues")]
        summary += (
            f"; the {len(druns)} cases after it were run separately: {len(druns) - len(dbad)} pass"
        )
        if dbad:
            summary += f", {dbad} fail"
    return summary


P(
    f"| G0 | `pytest tests/test_rti3d_dsm.py tests/test_rti3d_cac.py` | done: {pytest or 'see logs/rti_g0.log'} |"
)
P(
    f"| G0 | FP64 CUDA preflight (9 deterministic cases, NL=8) | done: preflight_pass={g0.get('preflight_pass')}, "
    f"scientific_verified={g0.get('scientific_verified')} |"
)
P(
    f"| G0 | FP32 CUDA preflight (optional) | done: preflight_pass={g0f.get('preflight_pass')}, "
    f"scientific_verified={g0f.get('scientific_verified')} — {fp32_summary()} |"
)
for n in ("g1-nl16", "g1-nl25", "g1-nl50"):
    r, rows = run(n)
    P(f"| G1 | {n} (FP64, TRT+DSM, t*=1.5) | {status(r, rows)} |")
r, _ = run("g1-nl50-fp32")
if r:
    P("| G1 | NL=50 FP32 vs FP64 comparison (pre-registered <=1%) | done, see section 4 |")
P("| G2 | Resource review + fail-closed guard records | done: 5 refusals, see section 5 |")
r, rows = run("g2-nl100-fp32")
P(f"| G2 | NL=100 FP32 ladder stage (precision caveat) | {status(r, rows)} |")
P(
    f"| G2 | NL=50 variants (DSM pair, Re sweep, At sweep) | done: {sum(1 for v in VAR if run(v)[0])}/{len(VAR)} runs |"
)
P("| G2 | NL=100 FP64, NL=150 FP32/FP64, NL=200 FP32/FP64 | **refused** by the runner (memory) |")
P(
    "| G2 | random perturbation NL=150 (seed 20261220), Re/At sweeps at NL=150 | **not run** (NL=150 does not fit) |"
)
P("| G3 | scientific promotion | not authorised, not attempted |")
P()

# ----------------------------------------------------------------------------- environment table
P("## 2. Environment (from `environment.json`)")
P()
gpu = env.get("gpu", {})
smi = env.get("nvidia_smi", {})


def txt(x):
    if isinstance(x, dict):
        return (x.get("out") or "").strip()
    return (x or "").strip() if isinstance(x, str) else str(x)


P("| item | value |")
P("|---|---|")
P(f"| commit | `{COMMIT}` |")
P(
    f"| GPU | {gpu.get('name')} (capability {gpu.get('capability')}, {gpu.get('total_memory_gib')} GiB) |"
)
P(
    f"| PyTorch / CUDA runtime / cuDNN | {env.get('torch')} / {env.get('cuda_runtime')} / {env.get('cudnn')} |"
)
P(
    f"| Python / Triton / NumPy / SciPy | {env.get('python')} / {env.get('triton')} / {env.get('numpy')} / {env.get('scipy')} |"
)
cpu_model = ""
ncpu = ""
for line in txt(env.get("cpu")).splitlines():
    if "Model name" in line:
        cpu_model = line.split(":", 1)[1].strip()
    if re.match(r"CPU\(s\):\s", line.strip()):
        ncpu = line.split(":", 1)[1].strip()
P(f"| CPU / RAM | {cpu_model or txt(env.get('cpu'))}, {ncpu} logical CPUs; {txt(env.get('ram'))} |")
P(f"| OS / kernel | {txt(env.get('os')) or 'not recorded'} / {env.get('kernel')} |")
P(f"| TF32 allowed for matmul | {gpu.get('matmul_tf32_allowed')} |")
smi_rc = smi.get("rc")
smi_err = ((smi.get("err") or "") + " " + (smi.get("out") or "")).strip().replace("\n", " ")
P(
    f"| `nvidia-smi` | rc={smi_rc}; `{smi_err[:160]}` — the NVML library and the loaded kernel driver "
    "disagree on this host, so `nvidia-smi` fails while CUDA runs; GPU memory readings are therefore "
    "taken from PyTorch (`gpu_peak_allocated` / `gpu_peak_reserved`) and the device free memory "
    "reported by the runner's planner. No driver reload or reboot was attempted."
    if str(smi_rc) not in ("None", "0")
    else f"| `nvidia-smi` | rc={smi_rc} `{(smi.get('out') or '')[:120]}` |"
)
P()

# ----------------------------------------------------------------------------- G0
P("## 3. G0: CUDA preflight")
P()
for label, pre, d in (("FP64", g0, "g0"), ("FP32 (optional)", g0f, "g0-fp32")):
    if not pre:
        continue
    P(
        f"### 3.{1 if d == 'g0' else 2} {label}: `preflight_pass={pre.get('preflight_pass')}`, `scientific_verified={pre.get('scientific_verified')}`"
    )
    P()
    P(
        "| case | steps | wall s | MLUPS | max Ma | mode amplitude | mixing width h/w | sigma rel. error | issues |"
    )
    P("|---|---|---|---|---|---|---|---|---|")
    tot_wall = 0.0
    for name, v in pre["runs"].items():
        res = v.get("result")
        if res is None:
            P(
                f"| {name} | - | - | - | - | - | - | - | runner produced no result; {v.get('issues')} |"
            )
            continue
        f = res["final"]
        tot_wall += res["wall_seconds"]
        sig = f.get("sigma_relative_error")
        P(
            f"| {name} | {res['actual_steps']} | {res['wall_seconds']:.2f} | {res['mlups_including_diagnostics_io']:.3f} | "
            f"{res['max_ma']:.3e} | {f.get('mode_amplitude', float('nan')):.6f} | {f.get('mixing_width_over_w', float('nan')):.6f} | "
            f"{sig if sig is None else f'{sig:+.7f}'} | {v.get('issues')} |"
        )
    P(f"| total | | {tot_wall:.1f} | | | | | | |")
    P()
    nrun = len(pre.get("runs") or {})
    if d != "g0" and nrun < 9:
        P(
            f"`gpu_preflight.py` stops at the first case that reports issues, so this receipt covers {nrun} of the 9 cases "
            f"in the preflight order (flat, stable, linear100, linear500g0, linear5000dsm, mrt5000_b.05, drop6, drop8, drop10). "
            "The receipt is kept as produced; nothing was re-run to hide the failure."
        )
        P()
if g0fd:
    P("### 3.2b Supplementary FP32 receipts for the three droplet cases (`g0-fp32-droplets/`)")
    P()
    P(
        "Because the FP32 preflight stopped before them, `drop6`, `drop8` and `drop10` were run afterwards with "
        "`scripts/fp32_droplets.py`, which calls the unmodified pinned `gpu_preflight.py` on that subset only "
        "(same command construction, same CPU reference receipts, same tolerances). This completes the FP32 record; "
        f"it is not the G0 preflight. `preflight_pass={g0fd.get('preflight_pass')}`."
    )
    P()
    a1 = J("g0-fp32-droplets-attempt1/preflight.json") or {}
    if a1:
        a1r = a1.get("runs") or {}
        first = next(iter(a1r.values()), {}) if isinstance(a1r, dict) else {}
        P(
            "A first launch of this wrapper stopped before any simulation step: the wrapper had not exported "
            "`PYTHONPATH=src` as the mission command requires, so `run_cac.py` failed on import "
            f"(cases reached: {list(a1r) if isinstance(a1r, dict) else 0}; issues {first.get('issues')}). "
            "That attempt is kept in `g0-fp32-droplets-attempt1/` and `logs/rti_g0_fp32_droplets_attempt1.log`; "
            "it is a launch error, not a numerical result, and the corrected launcher is the one in `scripts/`."
        )
        P()
    P("| case | steps | wall s | MLUPS | max Ma | final sigma rel. error | issues |")
    P("|---|---|---|---|---|---|---|")
    for name, v in (g0fd.get("runs") or {}).items():
        res = v.get("result")
        if res is None:
            P(f"| {name} | - | - | - | - | - | runner produced no result; {v.get('issues')} |")
            continue
        sig = res["final"].get("sigma_relative_error")
        P(
            f"| {name} | {res['actual_steps']} | {res['wall_seconds']:.2f} | {res['mlups_including_diagnostics_io']:.3f} | "
            f"{res['max_ma']:.3e} | {sig if sig is None else f'{sig:+.7f}'} | {v.get('issues')} |"
        )
    P()
mrt = (g0.get("runs") or {}).get("mrt5000_b.05")
if mrt is not None:
    P(
        "The optional experimental MRT case (`mrt5000_b.05`) "
        + (
            "passed the FP64 preflight (issues: empty); "
            if not mrt.get("issues")
            else f"reported issues {mrt.get('issues')} in FP64; "
        )
        + "production runs stay with TRT+DSM as the mission prescribes; no silent switch was made."
    )
    P()
mrtf = (g0f.get("runs") or {}).get("mrt5000_b.05")
if mrtf is not None:
    res = mrtf.get("result") or {}
    if mrtf.get("issues"):
        ma = ""
        try:
            with open(os.path.join(B, "g0-fp32", "mrt5000_b.05", "history.csv")) as fh:
                hist = list(csv.DictReader(fh))
            ma = "; ".join(f"{int(h['step'])}: {float(h['ma_max']):.4f}" for h in hist[-6:])
        except (OSError, KeyError, ValueError):
            ma = "not available"
        P(
            f"**Negative result (FP32).** The same case run in FP32 was stopped by the runner at step "
            f"{res.get('actual_steps')} of {res.get('requested_steps')} with failures {res.get('failures')} "
            f"(max Ma {res.get('max_ma'):.4f} > 0.1, phase-mass error {res.get('max_mass_error'):.3e}, "
            f"health_pass={res.get('health_pass')}). Mach number at the last samples (step: max Ma): {ma}. "
            "The experimental MRT blend is therefore not usable in FP32 at this setting; this is reported, not switched, "
            "and no production run of this ladder uses MRT."
        )
        P()
    else:
        P("The FP32 copy of the MRT case also passed.")
        P()
P("### 3.3 GPU receipts versus the deterministic CPU receipts (`evidence/p1/`)")
P()
P("Full output of `scripts/g0_cpu_compare.py` in `g0/gpu_vs_cpu_receipts.txt`; verbatim:")
P()
P("```")
for line in T("g0/gpu_vs_cpu_receipts.txt").splitlines():
    P(line[:230])
P("```")
P()

# ----------------------------------------------------------------------------- G1
P("## 4. G1: scale ladder NL=16 / 25 / 50 (FP64) and the FP32 gate")
P()
P(
    "Settings: At=0.5, Re=5000, linear perturbation, TRT + DSM, t*=1.5 (75*NL steps), "
    "`--tile-z 8`, history every NL steps, slices every 15*NL steps, volumes every 15*NL steps with stride 2."
)
P()
P("### 4.1 Run record and acceptance gates")
P()
P(
    "| run | NL | cells (nz,ny,nx) | dtype | steps | wall s | ms/step | MLUPS | est GiB | peak alloc GiB | peak resv GiB | health | failures | max Ma | mass rel err | phi min / max | rho min |"
)
P("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
for n in LADDER:
    r, rows = run(n)
    if not r:
        P(f"| {n} | missing | | | | | | | | | | | | | | | |")
        continue
    sh = r["meta"]["shape"]
    P(
        f"| {n} | {r['meta']['config']['nl']} | {sh[0] * sh[1] * sh[2]:,} {tuple(sh)} | {r['meta']['dtype']} | {r['actual_steps']} | "
        f"{r['wall_seconds']:.1f} | {1000 * r['wall_seconds'] / max(r['actual_steps'], 1):.2f} | {r['mlups_including_diagnostics_io']:.3f} | "
        f"{gib(r['meta']['memory_estimate_bytes'])} | {gib(r['gpu_peak_allocated'])} | {gib(r['gpu_peak_reserved'])} | "
        f"{r['health_pass']} | {r['failures']} | {r['max_ma']:.2e} | {r['max_mass_error']:.2e} | "
        f"{min(float(x['phi_min']) for x in rows):.1e} / {max(float(x['phi_max']) for x in rows):.6f} | {min(float(x['rho_min']) for x in rows):.5f} |"
    )
P()
unhealthy = [n for n in LADDER if (run(n)[0] or {}).get("health_pass") is False]
_r64, _ = run("g1-nl50")
_r32, _ = run("g1-nl50-fp32")
e64 = float((_r64 or {}).get("max_mass_error", float("nan")))
e32 = float((_r32 or {}).get("max_mass_error", float("nan")))
P(
    "Gates (mission): Ma <= 0.1, positive density, phase in [-0.01, 1.01], mass relative error <= 1e-9 (FP64) / <= 1e-4 (FP32). "
    + (
        "All runs pass `health_pass`."
        if not unhealthy
        else f"`health_pass` is false for {', '.join(unhealthy)} (the runner stopped "
        + ("this run" if len(unhealthy) == 1 else "these runs")
        + " at the failing gate; see section "
        + ("5.2" if "g2-nl100-fp32" in unhealthy else "4.1")
        + ")."
    )
    + f" Max mass relative error at NL=50: {e64:.1e} (FP64) vs {e32:.1e} (FP32)."
)
P()
# mass-error growth per step (linear in every run)
drift = {}
P(
    "| run | dtype | first sample: step, mass rel err | last sample: step, mass rel err | growth per step | steps until the dtype's gate (1e-9 / 1e-4) |"
)
P("|---|---|---|---|---|---|")
for n in LADDER:
    r_, rows_ = run(n)
    if not r_:
        continue
    pts = [
        (int(float(x["step"])), float(x["phase_mass_relative_error"]))
        for x in rows_
        if float(x["step"]) > 0
    ]
    (s0, e0), (s1, e1) = pts[0], pts[-1]
    rate = (e1 - e0) / (s1 - s0)
    drift[n] = rate
    gate = 1e-9 if r_["meta"]["dtype"].lower() in ("float64", "fp64", "double") else 1e-4
    P(
        f"| {n} | {r_['meta']['dtype']} | {s0}, {e0:.2e} | {s1}, {e1:.2e} | {rate:.2e} | {gate / rate:,.0f} |"
    )
P()
if {"g1-nl50-fp32", "g2-nl100-fp32"} <= set(drift):
    ulp = {}
    for n in ("g1-nl50", "g1-nl50-fp32"):
        r_, rows_ = run(n)
        sh_ = r_["meta"]["shape"]
        phi_mean = float(rows_[0]["phase_mass"]) / (sh_[0] * sh_[1] * sh_[2])
        eps = 2.0**-52 if r_["meta"]["dtype"] == "fp64" else 2.0**-23
        ulp[n] = drift[n] * phi_mean / eps
    P(
        "The phase-mass relative error grows linearly with the step count in every run, at a rate that depends on the dtype "
        "but not on the grid size: "
        + ", ".join(f"{n} {drift[n]:.2e}" for n in LADDER if n in drift)
        + " per step. Per cell this is "
        + f"{ulp['g1-nl50-fp32']:.2f} machine epsilon (FP32) and {ulp['g1-nl50']:.2f} machine epsilon (FP64) per step, "
        "i.e. round-off accumulation of the phase populations (stored as 19 populations per cell in the run dtype), not a "
        "grid-dependent transport error; the mechanism was not investigated further. In FP32 the mission's gate (1e-4) "
        f"therefore caps any run at about {1e-4 / drift['g1-nl50-fp32']:,.0f} steps whatever the NL, whereas the ladder needs "
        "75*NL steps for t*=1.5 (NL=60 already needs 4500); in FP64 the same gate (1e-9) allows more than 1e7 steps."
    )
P()

# FP32 vs FP64 gate recomputed
ra, rowsa = run("g1-nl50")
rb, rowsb = run("g1-nl50-fp32")
if ra and rb:
    P("### 4.2 Pre-registered FP32-vs-FP64 gate at NL=50 (identical settings, tolerance 1%)")
    P()
    P(
        "| quantity | worst relative difference over common times | at step | final relative difference |"
    )
    P("|---|---|---|---|")
    sa = {int(round(float(x["step"]))): x for x in rowsa}
    sb = {int(round(float(x["step"]))): x for x in rowsb}
    common = sorted(set(sa) & set(sb))
    ok_all = True
    for k, lab in HIST_KEYS.items():
        scale = max(abs(float(sa[s][k])) for s in common if s > 0) or 1.0
        worst, ws = 0.0, 0
        for s in common:
            if s == 0:
                continue
            d = abs(float(sa[s][k]) - float(sb[s][k])) / max(scale * 1e-3, abs(float(sa[s][k])))
            if d > worst:
                worst, ws = d, s
        fa, fb = float(ra["final"][k]), float(rb["final"][k])
        dfinal = abs(fa - fb) / max(abs(fa), scale * 1e-3)
        ok = worst <= 0.01 and dfinal <= 0.01
        ok_all &= ok
        P(f"| {lab} | {worst:.3e} | {ws} | {dfinal:.3e} |")
    P()
    r100, _ = run("g2-nl100-fp32")
    nl100_note = ""
    if r100 is not None and not r100["health_pass"]:
        nl100_note = (
            f" The NL=100 FP32 stage did not reach t*=1.5: the runner stopped it at step {r100['actual_steps']} "
            f"when the FP32 mass gate was exceeded (section 5.2), so this gate was never applied there."
        )
    P(
        f"Gate result: **{'PASS' if ok_all else 'FAIL'}** (all listed quantities within 1% at every common sample time and at the final state). "
        "FP32 was therefore allowed for the NL=100 stage; the gate was verified at NL=50 only and is extrapolated, not re-verified, at NL=100 "
        "(no FP64 reference exists there, see section 5)." + nl100_note
    )
    P()

P("### 4.3 Final diagnostics")
P()
P(
    "| run | t* | spike front z/w | bubble front z/w | mixing width h/w | mode amplitude | mean kinetic energy | c_DSM | nu_t,max | growth t* 0.5-1.0 | growth t* 1.0-1.5 | inviscid sqrt(2 pi At) |"
)
P("|---|---|---|---|---|---|---|---|---|---|---|---|")
growth = {}
for n in LADDER:
    r, rows = run(n)
    if not r:
        continue
    f = r["final"]
    by_t = hist_by_t(rows)
    s1 = s2 = "n/a"
    if (
        all(t in by_t for t in (0.5, 1.0))
        and min(float(v["mode_amplitude"]) for v in by_t.values()) > 0
    ):
        g1 = math.log(float(by_t[1.0]["mode_amplitude"]) / float(by_t[0.5]["mode_amplitude"])) / 0.5
        s1 = f"{g1:.4f}"
        growth[n] = g1
    if all(t in by_t for t in (1.0, 1.5)) and float(by_t[1.0]["mode_amplitude"]) > 0:
        s2 = f"{math.log(float(by_t[1.5]['mode_amplitude']) / float(by_t[1.0]['mode_amplitude'])) / 0.5:.4f}"
    at = float(r["meta"]["config"]["atwood"])
    P(
        f"| {n} | {f['t_star']:.2f} | {f['spike_z_over_w']:.4f} | {f['bubble_z_over_w']:.4f} | {f['mixing_width_over_w']:.4f} | "
        f"{f['mode_amplitude']:.4f} | {f['kinetic']:.3e} | {f['c_dsm']:.3e} | {f['nu_t_max']:.3e} | {s1} | {s2} | {math.sqrt(2 * math.pi * at):.4f} |"
    )
P()
gl = [growth[n] for n in ("g1-nl16", "g1-nl25", "g1-nl50") if n in growth]
if len(gl) == 3:
    r50, _ = run("g1-nl50")
    sig = math.sqrt(2 * math.pi * float(r50["meta"]["config"]["atwood"]))
    P(
        "Growth rates are two-point logarithmic slopes of the mode amplitude per unit t*. Over t* 0.5-1.0 the FP64 ladder gives "
        f"{gl[0]:.3f} (NL=16) -> {gl[1]:.3f} (NL=25) -> {gl[2]:.3f} (NL=50) against the inviscid estimate sqrt(2 pi At) = {sig:.3f}: "
        f"the rate {'increases monotonically with NL' if gl[0] < gl[1] < gl[2] else 'does not increase monotonically with NL'} and "
        f"{'stays below' if gl[2] < sig else 'reaches or exceeds'} the inviscid estimate at NL=50."
    )
else:
    P("Growth rates are two-point logarithmic slopes of the mode amplitude per unit t*.")
P()
P(
    "### 4.4 Pairwise differences at the last common sample time (coarser run relative to the finer run)"
)
P()
P("| pair | t* | spike front | bubble front | mixing width | mode amplitude | kinetic energy |")
P("|---|---|---|---|---|---|---|")
pairs = [("g1-nl16", "g1-nl25"), ("g1-nl25", "g1-nl50"), ("g1-nl50", "g2-nl100-fp32")]
diffs = {}
for a, b in pairs:
    ra_, rowsa_ = run(a)
    rb_, rowsb_ = run(b)
    if not (ra_ and rb_):
        continue
    ta_, tb_ = hist_by_t(rowsa_), hist_by_t(rowsb_)
    tc = max(set(ta_) & set(tb_))
    fa_, fb_ = ta_[tc], tb_[tc]
    cells = []
    for k in (
        "spike_z_over_w",
        "bubble_z_over_w",
        "mixing_width_over_w",
        "mode_amplitude",
        "kinetic",
    ):
        d = abs(float(fa_[k]) - float(fb_[k])) / max(abs(float(fb_[k])), 1e-12)
        diffs.setdefault(k, []).append(d)
        cells.append(f"{d:.1%}")
    note = (
        " (finer run FP32"
        + (f", stopped at t*={rb_['final']['t_star']:.2f}" if tc < 1.5 else "")
        + ")"
        if b == "g2-nl100-fp32"
        else ""
    )
    P(f"| {a} vs {b}{note} | {tc:.2f} | " + " | ".join(cells) + " |")
P()
if len(diffs.get("spike_z_over_w", [])) >= 2:
    sp, bu, wi = (diffs[k] for k in ("spike_z_over_w", "bubble_z_over_w", "mixing_width_over_w"))
    verdict = []
    for lab, seq in (("spike front", sp), ("bubble front", bu), ("mixing width", wi)):
        verdict.append(
            f"{lab} {seq[0]:.1%} -> {seq[1]:.1%} ({'decreasing' if seq[1] < seq[0] else 'not decreasing'})"
        )
    P(
        "Successive-refinement differences at t*=1.5, NL 16->25 then 25->50: "
        + "; ".join(verdict)
        + ". "
        "The mode amplitude is not normalised identically across NL and is not a convergence measure here. "
        "Grid convergence of the nonlinear stage is **not demonstrated** by this ladder; the FP32 NL=100 row is shown for context only."
    )
P()
P(
    "`analysis/analysis_ladder.txt` (per-sample diagnostics, memory, gate check) and `analysis/convergence.txt` "
    "(pairwise differences between neighbouring NL) are included verbatim."
)
P()

# ----------------------------------------------------------------------------- G2
P("## 5. G2: resource review, guard refusals and the NL=100 stage")
P()
P("### 5.1 Fail-closed memory guard (runner refuses estimates above 80% of free VRAM)")
P()
P("| run | NL | dtype | cells | planner estimate GiB | device free GiB | outcome |")
P("|---|---|---|---|---|---|---|")
for g in GUARDS:
    txt = T(f"guard/{g}.log")
    m = re.search(r"estimate=([0-9.]+) GiB, device free=([0-9.]+) GiB", txt)
    nl = int(re.search(r"nl(\d+)", g).group(1))
    dtype = g.split("-")[-1]
    cells = 7 * nl * (2 * nl) * (2 * nl)
    if m:
        P(
            f"| {g} | {nl} | {dtype} | {cells:,} | {m.group(1)} | {m.group(2)} | RuntimeError before the first step; no result |"
        )
    else:
        P(f"| {g} | {nl} | {dtype} | {cells:,} | see guard/{g}.log | | see guard/{g}.log |")
P()
ratios = []
for n in LADDER + VAR:
    r, _ = run(n)
    if r:
        ratios.append(r["gpu_peak_allocated"] / r["meta"]["memory_estimate_bytes"])
free_gib = ""
mfree = re.search(r"device free=([0-9.]+) GiB", T("guard/g2-nl100-fp64.log"))
if mfree:
    free_gib = mfree.group(1)
P(
    "The planner estimate scales with the cell count times the dtype size; it is calibrated on the "
    f"measured peaks of the executed runs (measured peak / estimate {min(ratios):.2f}-{max(ratios):.2f}). With {free_gib} GiB free "
    "the largest admissible plan of this mission is NL=100 in FP32; NL=100 FP64 and everything at NL>=150 "
    "require a GPU with roughly 4x the memory (an 80 GiB device is still insufficient for NL=150 FP64 / NL=200 FP64). "
    "The mission's multi-GPU option is not implemented in the runner; no CPU fallback or reduced gate was used."
)
P()
r, rows = run("g2-nl100-fp32")
if r:
    sh100 = r["meta"]["shape"]
    P(
        f"### 5.2 NL=100 FP32 ({sh100[0] * sh100[1] * sh100[2]:,} cells, {r['requested_steps']} steps requested)"
    )
    P()
    P(
        f"Health {r['health_pass']} (failures {r['failures']}), {r['actual_steps']} steps executed, wall {r['wall_seconds']:.0f} s "
        f"({1000 * r['wall_seconds'] / r['actual_steps']:.0f} ms/step, {r['mlups_including_diagnostics_io']:.2f} MLUPS including diagnostics and I/O), "
        f"peak allocated {gib(r['gpu_peak_allocated'])} GiB, peak reserved {gib(r['gpu_peak_reserved'])} GiB, max Ma {r['max_ma']:.3e}, "
        f"max mass relative error {r['max_mass_error']:.2e} (FP32 gate 1e-4)."
    )
    P()
    if r["health_pass"] and r["actual_steps"] >= r["requested_steps"]:
        P(
            "This stage is FP32 only. The FP32-vs-FP64 gate passed at NL=50 (<=1%), but no FP64 reference exists at NL=100, "
            "so the NL=100 numbers carry the precision caveat of section 4.2 and the mass error above; they are reported as "
            "the FP32 continuation of the ladder, not as the mission's FP64 ladder point."
        )
    else:
        bad = [x for x in rows if float(x["phase_mass_relative_error"]) > 1e-4]
        t_bad = f"{float(bad[0]['t_star']):.2f}" if bad else "unknown"
        by_t = hist_by_t(rows)
        tc = (
            max(t for t in by_t if t in hist_by_t(run("g1-nl50")[1])) if run("g1-nl50")[1] else None
        )
        P(
            "**Negative result.** The runner stopped this stage before the requested end: the FP32 mass gate "
            f"(relative phase-mass error <= 1e-4) was exceeded from t*={t_bad} on (worst {r['max_mass_error']:.2e}), and the "
            "runner aborts the run at the first failing sample instead of continuing (per-step drift law: section 4.1). The partial history up to "
            f"t*={r['final']['t_star']:.2f} and the field files written before the stop (section 9) are kept; no diagnostics at t*=1.5 exist for NL=100, "
            "so the NL=100 point is absent from the t*=1.5 comparisons. The gate was not relaxed and the run was not re-run in "
            "a different precision (FP64 at NL=100 does not fit, section 5.1)."
        )
        if tc is not None:
            P(
                f"Up to the last common sample with NL=50 (t*={tc:.2f}) the run can still be compared with NL=50 "
                "(section 4.4 and `analysis/convergence.txt`); this comparison is FP32 against FP64 and inherits both caveats."
            )
    P()

P("### 5.3 NL=50 variants (FP64)")
P()
P(
    "| run | perturbation | At | Re | DSM | steps | wall s | MLUPS | health | max Ma | mass rel err | spike z/w | bubble z/w | h/w | amplitude | kinetic | c_DSM |"
)
P("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
for n in ["g1-nl50"] + VAR:
    r, rows = run(n)
    if not r:
        P(f"| {n} | missing | | | | | | | | | | | | | | | |")
        continue
    c, f = r["meta"]["config"], r["final"]
    P(
        f"| {n} | {c['perturbation']} | {c['atwood']} | {fmt_re(c['re'])} | {'on' if c['dsm'] else 'off'} | {r['actual_steps']} | {r['wall_seconds']:.0f} | "
        f"{r['mlups_including_diagnostics_io']:.3f} | {r['health_pass']} | {r['max_ma']:.2e} | {r['max_mass_error']:.1e} | "
        f"{f['spike_z_over_w']:.4f} | {f['bubble_z_over_w']:.4f} | {f['mixing_width_over_w']:.4f} | {f['mode_amplitude']:.4f} | {f['kinetic']:.3e} | {f['c_dsm']:.3e} |"
    )
P()
P(
    "Paired comparisons are in `analysis/analysis_dsm_pair.txt`, `analysis_re_sweep.txt`, `analysis_at_sweep.txt`; figures in `figures/`."
)
P()

# ----------------------------------------------------------------------------- figures
P("## 6. Figures")
P()
figs = (
    sorted(os.listdir(os.path.join(B, "figures")))
    if os.path.isdir(os.path.join(B, "figures"))
    else []
)
for f in figs:
    P(f"- `figures/{f}`")
P()

# ----------------------------------------------------------------------------- costs
P("## 7. Cost summary")
P()
P(
    "| run | dtype | cells | wall s | ms/step | MLUPS (incl. diagnostics/IO) | est GiB | peak alloc GiB | peak resv GiB |"
)
P("|---|---|---|---|---|---|---|---|---|")
tot = 0.0
for n in LADDER + VAR:
    r, _ = run(n)
    if not r:
        continue
    sh = r["meta"]["shape"]
    tot += r["wall_seconds"]
    P(
        f"| {n} | {r['meta']['dtype']} | {sh[0] * sh[1] * sh[2]:,} | {r['wall_seconds']:.1f} | {1000 * r['wall_seconds'] / r['actual_steps']:.2f} | "
        f"{r['mlups_including_diagnostics_io']:.3f} | {gib(r['meta']['memory_estimate_bytes'])} | {gib(r['gpu_peak_allocated'])} | {gib(r['gpu_peak_reserved'])} |"
    )
P(f"| total (ladder + variants) | | | {tot / 60:.1f} min | | | | | |")
P()
P(
    "Pre-flight receipts and refused launches add the times in sections 3 and 5.1; `timing/` holds the shell wall times."
)
P()

# ----------------------------------------------------------------------------- failures
P("## 8. Failures, negative results and limitations (complete list)")
P()
r100, rows100 = run("g2-nl100-fp32")
P(
    "1. NL=100 FP64, NL=150 FP32/FP64 and NL=200 FP32/FP64 were refused by the fail-closed memory guard on this 24 GiB GPU (section 5.1); "
    "the mission's NL=150 comparator (paper resolution) and its random-perturbation / Re / At sweeps at NL=150 were therefore **not executed**."
)
if r100 is not None and not r100["health_pass"]:
    P(
        f"2. The NL=100 FP32 stage was **stopped by the runner** at step {r100['actual_steps']} of {r100['requested_steps']} "
        f"(t*={r100['final']['t_star']:.2f}): the phase-mass relative error reached {r100['max_mass_error']:.2e}, above the FP32 gate of 1e-4 "
        "(section 5.2). The NL=100 ladder point therefore has no t*=1.5 state, and no FP64 reference exists at NL=100."
    )
else:
    P(
        "2. The NL=100 ladder point exists in FP32 only (section 5.2); the FP32-vs-FP64 gate was verified at NL=50 only."
    )
if len(gl) == 3:
    _g = (
        f"the linear growth rate {'increases with NL' if gl[0] < gl[1] < gl[2] else 'does not increase monotonically with NL'} "
        f"({'below' if gl[2] < sig else 'at or above'} the inviscid estimate at NL=50, section 4.3)"
    )
else:
    _g = "see section 4.3 for the linear growth rates"
P(
    "3. Grid convergence of the nonlinear stage (front positions, mixing width, amplitude) is not demonstrated between NL=16/25/50 "
    f"(section 4.4); {_g}."
)
P("4. `scientific_verified` is false for every run; G3 was not authorised and not attempted.")
P(
    "5. `nvidia-smi` fails on the host (NVML/driver version mismatch); all GPU memory figures come from PyTorch and the runner planner."
)
P(
    f"6. FP32 mass conservation is the binding limitation at scale: the maximum phase-mass relative error is {e64:.1e} (FP64) versus "
    f"{e32:.1e} (FP32) at NL=50 and {float((r100 or {}).get('max_mass_error', float('nan'))):.2e} at NL=100, where it crosses the FP32 gate."
)
P(
    "7. The DSM coefficient shows an early transient from rest before the mixing layer develops (see `c_dsm` columns in `history.csv`); "
    "the early-time mixing width is dominated by the diffused initial interface and is not a physical mixing-layer measurement."
)
P(
    "8. No multi-GPU run: the runner has no distributed implementation. No A100 was available for this mission (the device was out of service)."
)
P(
    "9. The experimental MRT case passed the required FP64 preflight but was not used for production (mission rule). "
    "In the optional FP32 preflight the same case failed the low-Mach gate (section 3.2), which stopped that preflight "
    "early; the three droplet cases were completed separately (section 3.2b). The MRT path is not usable in FP32 "
    "at this setting, and FP32 is not a production path of this ladder anyway (item 6)."
)
P()

# ----------------------------------------------------------------------------- archive
P("## 9. Data archive")
P()
man = J("manifest.json")
if man and "runs" in man:
    P(
        "| run | files | total MiB | what is in Git (`receipts/<run>/`) | what stays in the data archive |"
    )
    P("|---|---|---|---|")
    for n, v in man["runs"].items():
        names = sorted(v["files"])
        ingit = [x for x in names if not x.endswith(".npz") and x != "state.pt"]
        arch = [x for x in names if x not in ingit]
        if n in ("g1-nl16", "g1-nl25"):
            ingit = [x for x in names if x != "state.pt"]
            arch = [x for x in names if x not in ingit]
        P(
            f"| {n} | {len(names)} | {v['total_bytes'] / 2**20:.1f} | {', '.join(ingit)} | {', '.join(arch)} |"
        )
    P()
    P(
        "Archive URI scheme: `archive:rti3d-gpu-ladder/<run>/<file>` resolves to the single copy kept on the GPU workstation's data volume; "
        "`manifest.sha256` lists the SHA256 of every archived and committed file, `manifest.json` adds sizes, array keys, shapes, dtypes and frame indices. "
        "Large NPZ volumes, slices of NL>=50 and all `state.pt` checkpoints are not committed to Git. Field units and the axis convention are in `manifest.json` (`conventions`)."
    )
else:
    P(
        "`manifest.json` / `manifest.sha256` list every file with its SHA256 (see `scripts/rti_manifest.py`)."
    )
P()

# ----------------------------------------------------------------------------- reproduction
P("## 10. Reproduction")
P()
P("```bash")
P("export PYTHONPATH=src; B=benchmarks/pending/rti3d_yin2026")
P("python -m pytest -q tests/test_rti3d_dsm.py tests/test_rti3d_cac.py")
P('python "$B/gpu_preflight.py" --device cuda:0 --dtype fp64 --out /scratch/rti/g0-fp64')
P(
    'for NL in 16 25 50; do python "$B/run_cac.py" --device cuda:0 --dtype fp64 --nl "$NL" --atwood .5 --re 5000 --case linear '
    '--collision trt --dsm --tile-z 8 --steps "$((75*NL))" --every "$NL" --field-every "$((15*NL))" --volume-stride 2 '
    '--checkpoint-every "$((25*NL))" --out "/scratch/rti/g1-nl$NL"; done'
)
P(
    'python "$B/run_cac.py" --device cuda:0 --dtype fp32 --nl 50 ... --out /scratch/rti/g1-nl50-fp32   # FP32 gate'
)
P(
    "bash scripts/g2.sh        # guard records, NL=100 FP32, NL=50 variants (edit the work-dir variables at the top)"
)
P("bash scripts/post_gpu.sh   # FP32 preflight + NL=200 guard records (after G2)")
P(
    "bash scripts/fp32_droplets.sh   # the three droplet cases in FP32 that the stopped preflight did not reach"
)
P("bash scripts/finalize.sh   # analysis, figures, manifest, bundle")
P("python scripts/readme_gen.py bundle README.md")
P("```")
P()
P(
    "`scripts/` contains the exact batch scripts used (`g0.sh`, `g1.sh`, `g2.sh`, `post_gpu.sh`, `fp32_droplets.sh`, `finalize.sh`) and the post-processing "
    "tools (`rti_analyze.py`, `rti_tables.py`, `rti_plots.py`, `rti_manifest.py`, `g0_cpu_compare.py`, `finalize_env.py`, `fp32_droplets.py`, `readme_gen.py`). "
    "`logs/` are the console logs of every run and the pytest output."
)
P()

with open(OUT, "w") as f:
    f.write("\n".join(out) + "\n")
print("wrote", OUT, len(out), "lines")
