#!/usr/bin/env python3
"""Mutation-survival audit of the GEMM collision consistency test surface.

The repository bounds the numerical agreement between the GEMM collision
operators in ``tensorlbm.gemm_collision`` and their eager / cross-backend
references with a family of consistency tests.  Those tests are the only
guard that the accelerated collision route does not silently change the
physics of a production run.  This tool measures how strong that guard
actually is: it injects *semantic* source-level mutations into
``src/tensorlbm/gemm_collision.py`` (wrong relaxation rate, wrong lattice
weight, transposed algebra, precision leak, dropped conservation
correction, mis-routed backend, ...) and re-runs an unchanged detector set
of existing test modules against every mutant.

A mutant that leaves the detector set green **survived**: the existing
assertions do not observe the property the mutation destroyed.  Surviving
mutants are reported, never hidden; the intended follow-up is to close them
with new assertions (or to prove the mutation is exactly equivalent).

Nothing here is a claim that the operators are correct.  The audit only
quantifies the detection strength of the existing test surface, and the
verdict is written as killed/survived counts plus evidence paths.

Usage
-----
    python3 tools/theme-siteadapt-1231-1021-16_gemm_mutation_audit.py --check
    python3 tools/theme-siteadapt-1231-1021-16_gemm_mutation_audit.py \
        --baseline --out /tmp/audit.jsonl
    python3 tools/theme-siteadapt-1231-1021-16_gemm_mutation_audit.py \
        --only bgk_tau_scale,eq_cross_coeff --jobs 4 --out /tmp/audit.jsonl
    python3 tools/theme-siteadapt-1231-1021-16_gemm_mutation_audit.py \
        --summarize /tmp/audit.jsonl --json docs/<file>.json --md docs/<file>.md
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TARGET = os.path.join("src", "tensorlbm", "gemm_collision.py")
# Import the package under audit from this checkout: an editable install of a
# sibling checkout would otherwise win import resolution in this process.
if os.path.join(ROOT, "src") not in sys.path:
    sys.path.insert(0, os.path.join(ROOT, "src"))

# Detector set: existing test modules that exercise the GEMM collision
# operators against an eager / cross-backend / analytic reference.
DETECTORS = [
    "tests/test_common_bgk_gemm.py",
    "tests/test_common_fused_bgk_gemm.py",
    "tests/test_common_trt_gemm.py",
    "tests/test_common_split_gemm.py",
    "tests/test_common_mixed_gemm.py",
    "tests/test_conservative_mixed_gemm.py",
    "tests/test_common_rlbm_gemm.py",
    "tests/test_theme-siteadapt-1231-0512-21_gemm_vs_eager_consistency.py",
    "tests/test_theme_siteadapt_1231_0721_63_mrt_gemm_consistency.py",
    "tests/test_theme-siteadapt-1230-1842-71_gemm_path_consistency.py",
    "tests/test_theme_siteadapt_1229_1559_62_gemm_consistency.py",
    "tests/test_theme_siteadapt_1230_0003_31_gemm_backend_consistency.py",
]

# id, kind, function, old snippet, new snippet, note
# kind: semantic | control | equivalent-expected
MUTANTS = [
    # ---------------- BGK (two GEMMs) ----------------
    dict(
        id="bgk_tau_scale",
        kind="semantic",
        func="collide_bgk_gemm",
        old="return f - (f - feq) / tau",
        new="return f - (f - feq) / (tau * 1.001)",
        note="relaxation rate off by 0.1 %",
    ),
    dict(
        id="bgk_relax_sign",
        kind="semantic",
        func="collide_bgk_gemm",
        old="return f - (f - feq) / tau",
        new="return f + (f - feq) / tau",
        note="sign error in the relaxation increment",
    ),
    dict(
        id="bgk_rho_floor",
        kind="semantic",
        func="collide_bgk_gemm",
        old="u = j / rho.clamp_min(1e-12)",
        new="u = j / rho.clamp_min(1.0)",
        note="density floor raised to 1.0: velocity wrong wherever rho < 1",
    ),
    dict(
        id="bgk_quadratic_features_zero",
        kind="semantic",
        func="collide_bgk_gemm",
        old="features = [rho, *j, *[j[i] * u[i] for i in range(d)]]",
        new="features = [rho, *j, *[torch.zeros_like(j[i]) for i in range(d)]]",
        note="second-order equilibrium terms dropped",
    ),
    # ---------------- equilibrium matrices ----------------
    dict(
        id="eq_cross_coeff",
        kind="semantic",
        func="_matrices",
        old="cols += [9 * c[:, i] * c[:, j] for i in range(d) for j in range(i + 1, d)]",
        new="cols += [4.5 * c[:, i] * c[:, j] for i in range(d) for j in range(i + 1, d)]",
        note="off-diagonal equilibrium coefficient missing the factor 2",
    ),
    dict(
        id="eq_linear_coeff",
        kind="semantic",
        func="_matrices",
        old="cols = [torch.ones_like(w)] + [3 * c[:, i] for i in range(d)]",
        new="cols = [torch.ones_like(w)] + [3.5 * c[:, i] for i in range(d)]",
        note="first-order equilibrium coefficient 3 -> 3.5",
    ),
    dict(
        id="d2q9_diag_weight",
        kind="semantic",
        func="_matrices",
        old="[4 / 9 if n == 0 else 1 / 9 if n == 1 else 1 / 36 for n in norm.tolist()]",
        new="[4 / 9 if n == 0 else 1 / 9 if n == 1 else 1 / 18 for n in norm.tolist()]",
        note="D2Q9 diagonal weight 1/36 -> 1/18 (mass not conserved)",
    ),
    # ---------------- fused backend ----------------
    dict(
        id="fused_missing_eye_scale",
        kind="semantic",
        func="_fused_matrix",
        old="matrix = torch.cat(((1 - omega) * torch.eye(q, dtype=torch.float64), omega * a), dim=1)",
        new="matrix = torch.cat((torch.eye(q, dtype=torch.float64), omega * a), dim=1)",
        note="fused matrix forgets the (1 - omega) population block",
    ),
    dict(
        id="fused_tau_cache_key",
        kind="semantic",
        func="collide_bgk_gemm_fused",
        old="matrix = _fused_matrix(lattice, str(f.device), f.dtype, float(tau))",
        new="matrix = _fused_matrix(lattice, str(f.device), f.dtype, float(tau) * 1.001)",
        note="fused relaxation uses a 0.1 % wrong tau",
    ),
    # ---------------- regularized (RLBM) ----------------
    dict(
        id="hermite_weight_drop",
        kind="semantic",
        func="_hermite_matrices",
        old="b = 4.5 * w[:, None] * b",
        new="b = 4.5 * b",
        note="Hermite reconstruction loses the lattice weights",
    ),
    dict(
        id="rlbm_relax_factor",
        kind="semantic",
        func="regularized_relax_gemm",
        old="return feq + (1 - 1 / tau) * projected",
        new="return feq + (1 - tau) * projected",
        note="non-equilibrium relaxation factor (1 - 1/tau) -> (1 - tau)",
    ),
    # ---------------- TRT ----------------
    dict(
        id="trt_sm_formula",
        kind="semantic",
        func="trt_relax_gemm",
        old="sm = 1 / (0.5 + lambda_trt / (tau_plus - 0.5))",
        new="sm = 1 / (0.5 + lambda_trt / tau_plus)",
        note="magic-parameter relation uses tau_plus instead of tau_plus - 0.5",
    ),
    dict(
        id="trt_opposite_identity",
        kind="semantic",
        func="_opposite_matrix",
        old="opposite = (c[:, None, :] == -c[None, :, :]).all(-1)",
        new="opposite = (c[:, None, :] == c[None, :, :]).all(-1)",
        note="opposite-direction matrix degenerates to the identity",
    ),
    dict(
        id="trt_rate_swap",
        kind="semantic",
        func="trt_relax_gemm",
        old="r = 0.5 * (sp + sm) * eye + 0.5 * (sp - sm) * opp",
        new="r = 0.5 * (sp + sm) * eye + 0.5 * (sm - sp) * opp",
        note="symmetric/antisymmetric rate pair swapped",
    ),
    # ---------------- mixed precision ----------------
    dict(
        id="mixed_moments_lowp",
        kind="semantic",
        func="collide_bgk_gemm_mixed",
        old="p, _ = _matrices(lattice, str(f.device), torch.float32)",
        new="p, _ = _matrices(lattice, str(f.device), gemm_dtype)",
        note="macroscopic moments leak into the low-precision operand dtype",
    ),
    dict(
        id="mixed_no_promote",
        kind="equivalent-expected",
        func="collide_bgk_gemm_mixed",
        old="feq = _matmul(a, torch.stack(features).to(gemm_dtype)).float().reshape_as(f)",
        new="feq = _matmul(a, torch.stack(features).to(gemm_dtype)).reshape_as(f)",
        note="promotion to FP32 removed; FP32 state minus BF16 equilibrium promotes back",
    ),
    # ---------------- conservative mixed ----------------
    dict(
        id="conservative_sign",
        kind="semantic",
        func="restore_collision_moments",
        old="return candidate + _matmul(k, residual).reshape_as(f)",
        new="return candidate - _matmul(k, residual).reshape_as(f)",
        note="moment restoration applied with the wrong sign",
    ),
    dict(
        id="conservative_skip",
        kind="semantic",
        func="collide_bgk_gemm_mixed_conservative",
        old="return restore_collision_moments(f, candidate, lattice=lattice)",
        new="return candidate",
        note="conservation correction silently skipped",
    ),
    # ---------------- split backend ----------------
    dict(
        id="split_drop_quadratic",
        kind="semantic",
        func="collide_bgk_gemm_split",
        old="eq = _matmul(a[:, : d + 1], linear) + _matmul(a[:, d + 1 :], quadratic)",
        new="eq = _matmul(a[:, : d + 1], linear)",
        note="split backend drops the quadratic equilibrium GEMM",
    ),
    dict(
        id="split_tau_invert",
        kind="semantic",
        func="collide_bgk_gemm_split",
        old="return (flat + (eq - flat) / tau).reshape_as(f)",
        new="return (flat + (eq - flat) * tau).reshape_as(f)",
        note="relaxation divides by tau -> multiplies by tau",
    ),
    # ---------------- backend dispatch ----------------
    dict(
        id="backend_split_route",
        kind="semantic",
        func="collide_bgk_backend",
        old='"split": collide_bgk_gemm_split,',
        new='"split": collide_bgk_gemm,',
        note="dispatch table routes the split backend to the packed GEMM operator",
    ),
    dict(
        id="backend_packed_route",
        kind="semantic",
        func="collide_bgk_backend",
        old='"packed": collide_bgk_gemm_fused,',
        new='"packed": collide_bgk_gemm,',
        note="dispatch table routes the packed backend to the unfused GEMM operator",
    ),
    # ---------------- MRT / cumulant ----------------
    dict(
        id="mrt_rate_swap",
        kind="semantic",
        func="collide_mrt_gemm",
        old="s_vec = _mrt3d_s_vec(\n        s_e,\n        s_eps,\n        s_q,\n        s_pi,\n        1.0 / tau,",
        new="s_vec = _mrt3d_s_vec(\n        s_e,\n        s_eps,\n        s_q,\n        1.0 / tau,\n        s_pi,",
        note="shear and third-order relaxation rates swapped (historical defect shape)",
    ),
    dict(
        id="mrt_no_equilibrium",
        kind="semantic",
        func="collide_mrt_gemm",
        old="m_star = m - s_vec.unsqueeze(1) * (m - m_eq)",
        new="m_star = m - s_vec.unsqueeze(1) * m",
        note="relaxation towards zero instead of towards the equilibrium moments",
    ),
    dict(
        id="cumulant_one_stress",
        kind="semantic",
        func="collide_cumulant_gemm",
        old="pi_xy_s = (1.0 - omega) * pi_xy",
        new="pi_xy_s = pi_xy",
        note="one off-diagonal stress component never relaxed",
    ),
    dict(
        id="cumulant_omega_inverted",
        kind="semantic",
        func="collide_cumulant_gemm",
        old="pi_xx_s = (1.0 - omega) * pi_xx",
        new="pi_xx_s = omega * pi_xx",
        note="stress relaxation factor (1 - omega) -> omega",
    ),
    # ---------------- plumbing controls ----------------
    dict(
        id="control_bgk_identity",
        kind="control",
        func="collide_bgk_gemm",
        old="return f - (f - feq) / tau",
        new="return f",
        note="control: collision removed entirely; must be detected",
    ),
    dict(
        id="control_mrt_no_relax",
        kind="control",
        func="collide_mrt_gemm",
        old="f_col = _matmul(M_inv, m_star).reshape_as(f)",
        new="f_col = _matmul(M_inv, m).reshape_as(f)",
        note="control: MRT relaxation removed entirely; must be detected",
    ),
]

PLUGIN_SRC = '''"""Pytest plugin: install a mutated copy of the GEMM collision module."""
import importlib
import sys
import types

_MUT_PATH = __MUT_PATH__


def pytest_configure(config):
    import tensorlbm

    orig = importlib.import_module("tensorlbm.gemm_collision")
    orig_attrs = {k: v for k, v in vars(orig).items() if not k.startswith("__")}
    id_to_name = {id(v): k for k, v in orig_attrs.items()}
    with open(_MUT_PATH, encoding="utf-8") as fh:
        src = fh.read()
    mod = types.ModuleType("tensorlbm.gemm_collision")
    mod.__file__ = orig.__file__
    mod.__package__ = "tensorlbm"
    exec(compile(src, orig.__file__, "exec"), mod.__dict__)
    sys.modules["tensorlbm.gemm_collision"] = mod
    setattr(tensorlbm, "gemm_collision", mod)
    new_attrs = vars(mod)
    for other in list(sys.modules.values()):
        d = getattr(other, "__dict__", None)
        if not isinstance(d, dict):
            continue
        for key, value in list(d.items()):
            if value is orig:
                d[key] = mod
            elif id(value) in id_to_name:
                replacement = new_attrs.get(id_to_name[id(value)])
                if replacement is not None:
                    d[key] = replacement
'''

_COUNT_RE = re.compile(r"(\d+)\s+(passed|failed|error|errors|skipped|xfailed|xpassed|deselected)")


def function_region(src: str, func: str) -> tuple[int, int]:
    """Byte range of a top-level function (def line to the next column-0 statement).

    Bracket depth is tracked so that multi-line signatures closing with a
    column-0 ``)`` are not mistaken for the end of the definition.
    """
    m = re.search(r"^def %s\(" % re.escape(func), src, re.M)
    if not m:
        raise ValueError(f"function {func!r} not found")
    start = m.start()
    depth = 0
    offset = start
    for idx, line in enumerate(src[start:].splitlines(keepends=True)):
        if idx > 0 and depth == 0 and line[:1] not in ("", " ", "\t", "\n"):
            return start, offset
        depth += line.count("(") + line.count("[") + line.count("{")
        depth -= line.count(")") + line.count("]") + line.count("}")
        offset += len(line)
    return start, len(src)


def apply_mutation(src: str, mut: dict) -> str:
    start, end = function_region(src, mut["func"])
    region = src[start:end]
    count = region.count(mut["old"])
    if count != 1:
        raise ValueError(
            f"{mut['id']}: pattern occurs {count} times inside {mut['func']} (expected exactly 1)"
        )
    return src[:start] + region.replace(mut["old"], mut["new"]) + src[end:]


def parse_counts(text: str) -> dict:
    counts: dict[str, int] = {}
    for num, word in _COUNT_RE.findall(text):
        key = "errors" if word.startswith("error") else word
        counts[key] = counts.get(key, 0) + int(num)
    return counts


def run_pytest(args: list[str], extra_pythonpath: str | None, env_threads: str) -> dict:
    env = dict(os.environ)
    parts = [p for p in [extra_pythonpath, os.path.join(ROOT, "src")] if p]
    env["PYTHONPATH"] = os.pathsep.join(parts)
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        env[var] = env_threads
    t0 = time.time()
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", *args],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=1800,
    )
    tail = (proc.stdout or "")[-4000:] + "\n" + (proc.stderr or "")[-2000:]
    counts = parse_counts(tail)
    summary = ""
    for line in tail.splitlines():
        if "passed" in line or "failed" in line or "error" in line:
            summary = line.strip()
    return {
        "rc": proc.returncode,
        "counts": counts,
        "duration_s": round(time.time() - t0, 2),
        "summary": summary[-300:],
    }


def run_mutant(mut: dict, src: str, detectors: list[str], tmp_root: str, env_threads: str) -> dict:
    work = os.path.join(tmp_root, mut["id"])
    os.makedirs(work, exist_ok=True)
    mut_path = os.path.join(work, "mutated_gemm_collision.py")
    with open(mut_path, "w", encoding="utf-8") as fh:
        fh.write(apply_mutation(src, mut))
    with open(os.path.join(work, "mutplugin.py"), "w", encoding="utf-8") as fh:
        fh.write(PLUGIN_SRC.replace("__MUT_PATH__", repr(mut_path)))
    result = run_pytest(["-p", "mutplugin", *detectors], work, env_threads)
    failed = result["counts"].get("failed", 0) + result["counts"].get("errors", 0)
    killed = result["rc"] != 0 or failed > 0
    return {
        "id": mut["id"],
        "kind": mut["kind"],
        "func": mut["func"],
        "note": mut["note"],
        "old": mut["old"],
        "new": mut["new"],
        "detectors": detectors,
        **result,
        "killed": killed,
    }



def measure_reference_agreement() -> dict:
    """Deviation of the GEMM operators from independently rebuilt references.

    These are the quantities the guard module pins; they are recorded here so
    that the audit evidence carries measured numbers instead of tolerances.
    """
    import torch

    import tensorlbm.gemm_collision as gc
    from tensorlbm.collision_d3q19_advanced import collide_cumulant_d3q19
    from tensorlbm.d2q9 import C as C_D2Q9
    from tensorlbm.d3q19 import C as C_D3Q19
    from tensorlbm.d3q27 import C as C_D3Q27

    cumulant = []
    for dtype, tag in ((torch.float32, "float32"), (torch.float64, "float64")):
        for tau in (0.6, 0.8, 1.5):
            torch.manual_seed(3)
            f = torch.abs(torch.randn(19, 4, 4, 4, dtype=dtype)) + 0.1
            got = gc.collide_cumulant_gemm(f, tau)
            ref = collide_cumulant_d3q19(f, tau)
            diff = (got - ref).abs()
            cumulant.append(
                {
                    "dtype": tag,
                    "tau": tau,
                    "max_abs_diff": float(diff.max()),
                    "max_rel_diff": float((diff / (ref.abs() + 1e-30)).max()),
                }
            )

    trt = []
    for lattice, C in (("D2Q9", C_D2Q9), ("D3Q19", C_D3Q19), ("D3Q27", C_D3Q27)):
        q, d = int(C.shape[0]), int(C.shape[1])
        perm = []
        for i in range(q):
            matches = [j for j in range(q) if bool((C[j] == -C[i]).all())]
            perm.append(matches[0])
        torch.manual_seed(11)
        f = torch.rand(q, *([4] * d), dtype=torch.float64) + 0.1
        feq = torch.rand_like(f)
        tau_plus, lam = 0.8, 3 / 16
        sp = 1.0 / tau_plus
        sm = 1.0 / (0.5 + lam / (tau_plus - 0.5))
        ref = torch.empty_like(f)
        for i in range(q):
            ref[i] = (
                f[i]
                - 0.5 * (sp + sm) * (f[i] - feq[i])
                - 0.5 * (sp - sm) * (f[perm[i]] - feq[perm[i]])
            )
        got = gc.trt_relax_gemm(f, feq, tau_plus, lam, lattice=lattice)
        trt.append(
            {
                "lattice": lattice,
                "max_abs_diff": float((got - ref).abs().max()),
                "max_abs_diff_vs_single_rate_bgk": float((got - (f - (f - feq) * sp)).abs().max()),
                "opposite_matrix_is_identity": bool(
                    torch.equal(gc._opposite_matrix(lattice, "cpu", torch.float64), torch.eye(q, dtype=torch.float64))
                ),
            }
        )
    return {
        "module_under_audit": os.path.relpath(gc.__file__, ROOT),
        "cumulant_gemm_vs_eager": cumulant,
        "trt_gemm_vs_independent_reference": trt,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="validate that every mutation applies")
    ap.add_argument("--baseline", action="store_true", help="run the unmutated detector set")
    ap.add_argument("--only", default="", help="comma separated mutant ids")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--threads", default="2", help="threads per pytest process")
    ap.add_argument("--out", default="", help="append one JSON record per run to this file")
    ap.add_argument("--extra-detector", action="append", default=[])
    ap.add_argument(
        "--detector",
        action="append",
        default=[],
        help="replace the default detector set entirely (repeatable)",
    )
    ap.add_argument("--summarize", default="")
    ap.add_argument(
        "--measure",
        default="",
        help="write reference-agreement measurements to this JSON path and exit",
    )
    ap.add_argument("--json", default="")
    ap.add_argument("--md", default="")
    args = ap.parse_args()

    src_path = os.path.join(ROOT, TARGET)
    with open(src_path, encoding="utf-8") as fh:
        src = fh.read()

    if args.check:
        bad = 0
        for mut in MUTANTS:
            try:
                apply_mutation(src, mut)
                print(f"OK   {mut['id']:26s} {mut['func']}")
            except Exception as exc:  # noqa: BLE001
                bad += 1
                print(f"BAD  {mut['id']:26s} {exc}")
        print(f"{len(MUTANTS) - bad}/{len(MUTANTS)} mutations apply cleanly")
        return 1 if bad else 0

    if args.measure:
        payload = measure_reference_agreement()
        with open(args.measure, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2, ensure_ascii=False)
        print(json.dumps(payload, indent=2)[:1500])
        return 0

    if args.summarize:
        return summarize(args)

    detectors = list(args.detector) if args.detector else DETECTORS + list(args.extra_detector)
    selected = [m for m in MUTANTS if not args.only or m["id"] in set(args.only.split(","))]
    records = []
    if args.baseline:
        result = run_pytest(list(detectors), None, args.threads)
        records.append({"id": "__baseline__", "kind": "baseline", "detectors": detectors, **result})
    tmp_root = tempfile.mkdtemp(prefix="gemm_mut_")
    with ThreadPoolExecutor(max_workers=max(1, args.jobs)) as pool:
        futures = [pool.submit(run_mutant, m, src, detectors, tmp_root, args.threads) for m in selected]
        for fut in futures:
            records.append(fut.result())

    for rec in records:
        if args.out:
            with open(args.out, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(
            f"{rec['id']:26s} rc={rec['rc']} killed={rec.get('killed')} "
            f"{rec['counts']} {rec['duration_s']}s"
        )
    return 0


def summarize(args) -> int:
    rows = []
    with open(args.summarize, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    latest: dict[str, dict] = {}
    for row in rows:
        latest[row["id"]] = row
    baseline = latest.get("__baseline__")
    mutants = [r for k, r in latest.items() if k != "__baseline__"]
    semantic = [r for r in mutants if r["kind"] == "semantic"]
    control = [r for r in mutants if r["kind"] == "control"]
    equiv = [r for r in mutants if r["kind"] == "equivalent-expected"]
    survivors = [r for r in semantic if not r["killed"]]
    payload = {
        "target": TARGET,
        "detectors": (mutants[0]["detectors"] if mutants else DETECTORS),
        "baseline": baseline,
        "counts": {
            "semantic_total": len(semantic),
            "semantic_killed": sum(1 for r in semantic if r["killed"]),
            "semantic_survived": len(survivors),
            "control_total": len(control),
            "control_killed": sum(1 for r in control if r["killed"]),
            "equivalent_expected_total": len(equiv),
            "equivalent_expected_survived": sum(1 for r in equiv if not r["killed"]),
        },
        "survivors": [r["id"] for r in survivors],
        "records": sorted(mutants, key=lambda r: (r["kind"], r["id"])),
    }
    if args.json:
        with open(args.json, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2, ensure_ascii=False)
    if args.md:
        lines = [
            "# GEMM collision mutation-survival audit",
            "",
            f"target: `{TARGET}`",
            "",
            "| mutant | kind | function | killed | rc | counts | note |",
            "|---|---|---|---|---|---|---|",
        ]
        for rec in payload["records"]:
            lines.append(
                f"| {rec['id']} | {rec['kind']} | {rec['func']} | {rec['killed']} | {rec['rc']} "
                f"| {rec['counts']} | {rec['note']} |"
            )
        lines += [
            "",
            f"semantic killed {payload['counts']['semantic_killed']}/"
            f"{payload['counts']['semantic_total']}; "
            f"controls killed {payload['counts']['control_killed']}/"
            f"{payload['counts']['control_total']}",
        ]
        with open(args.md, "w", encoding="utf-8") as fh:
            fh.write("\n".join(lines) + "\n")
    print(json.dumps(payload["counts"], indent=2))
    print("survivors:", payload["survivors"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
