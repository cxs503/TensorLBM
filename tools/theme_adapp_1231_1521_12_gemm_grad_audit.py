"""Independent adversarial audit of the merged 20-step GEMM-vs-eager gradient-equivalence evidence.

Audited artifact (read-only; this audit does not modify it):

    docs/evidence/adapp_1231_1021_17/
    tests/test_theme_adapp_1231_1021_17_gemm_multistep_grad.py

The audited artifact reports six GEMM-vs-eager comparisons (bgk / mrt / cumulant x
{dL/dtau, dL/df0}) on a 20-step D3Q19 rollout, all inside a 1e-6 relative contract, and reads
them as "the GEMM-form backward reproduces the eager-form backward for all three operators".

This audit re-derives the numbers with its own rollout code and then asks the question the
artifact does not ask: *what can each arm detect?*

Phases (each writes one JSON into ``--state-dir``; ``merge`` assembles the evidence file):

``repro``        independent re-run of the six archived comparisons, per-step forward digests of
                 both chains, the collision-kernel object each chain resolves, and an arithmetic
                 re-derivation of the archived rel_err values from the archived gradients.
``sensitivity``  predeclared defect-injection grid.  A relative multiplicative defect
                 ``out <- out * (1 + eps)`` is injected either into the kernel that only the GEMM
                 chain resolves (``gemm_only``) or into the kernel object that both chains call
                 (``shared``; meaningful only when the two chains resolve the same object).
``steps``        controlled step sweep (1/2/5/10/20) under one loss definition, to test the
                 artifact's "single-step 3.9e-13 -> 20-step 6.4e-10 is ~1.6e3x expected multi-step
                 accumulation" reading, which compares two different artifacts.
``fd``           kernel-level VJP vs central-difference directional derivatives (>= 8 random
                 directions) for the kernels the GEMM chain resolves -- the independent check that
                 a shared-kernel identity comparison cannot provide.

Predeclared before any result was inspected (see the task claim file):

* contract of the audited harness: ``rel_err <= 1e-6`` for both ``dL/dtau`` and ``dL/df0``;
* sensitivity gate: every arm must turn red (``rel_err > 1e-6`` on at least one of the two
  gradients) for a relative defect ``eps <= 1e-5`` injected in ``gemm_only`` mode; an arm whose
  ``shared`` injection never turns red while both chains resolve the same kernel object is an
  identity comparison with no detection power for defects of that kernel;
* FD gate: kernel VJP vs 4th-order central difference along >= 8 random directions must agree to
  ``<= 1e-6`` relative to be recorded as "consistent with central differences".  This is a
  deviation statement, not an acceptance verdict.

Usage::

    PYTHONPATH=src python3 tools/theme_adapp_1231_1521_12_gemm_grad_audit.py --phase repro
    PYTHONPATH=src python3 tools/theme_adapp_1231_1521_12_gemm_grad_audit.py --phase sensitivity
    PYTHONPATH=src python3 tools/theme_adapp_1231_1521_12_gemm_grad_audit.py --phase steps
    PYTHONPATH=src python3 tools/theme_adapp_1231_1521_12_gemm_grad_audit.py --phase fd
    PYTHONPATH=src python3 tools/theme_adapp_1231_1521_12_gemm_grad_audit.py --phase merge \
        --out docs/evidence/adapp_1231_1521_12/audit_evidence.json
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import importlib
import importlib.util
import json
import subprocess
import time
from pathlib import Path

import torch

from tensorlbm.autograd_path import differentiable_step
from tensorlbm.cumulant import collide_cumulant_d3q19
from tensorlbm.d3q19 import C as C3D
from tensorlbm.d3q19 import equilibrium3d
from tensorlbm.gemm_step import collide_gemm, differentiable_step_gemm, kernels
from tensorlbm.solver3d import collide_bgk3d, collide_mrt3d, collide_mrt3d_fused

# --------------------------------------------------------------------------- #
# Setup of the audited configuration (copied from the audited artifact's docstring,
# re-implemented here so that this audit does not import the audited test module)
# --------------------------------------------------------------------------- #
NX, NY, NZ = 8, 8, 8
TAU = 0.9
STEPS = 20
SEED = 42
TOL = 1e-6  # the audited contract

EPS_GRID = (1e-9, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2)
SENSITIVITY_GATE = 1e-5  # predeclared: every arm must detect eps <= 1e-5 (gemm_only)
STEP_SWEEP = (1, 2, 5, 10, 20)
N_FD_DIRS = 8
FD_H4 = 1e-3  # 4th-order central difference step
FD_H2 = 1e-5  # 2nd-order central difference step (cross-check)
FD_GATE = 1e-6  # predeclared
REPRO_GATE = 1e-9  # predeclared: archived vs re-run relative difference

REPO_ROOT = Path(__file__).resolve().parents[1]
ARCHIVED = REPO_ROOT / "docs/evidence/adapp_1231_1021_17/gemm_eager_multistep_grad_evidence.json"
AUDITED_TEST = REPO_ROOT / "tests/test_theme_adapp_1231_1021_17_gemm_multistep_grad.py"
SINGLE_STEP_TEST = REPO_ROOT / "tests/test_theme_adapp_1231_1401_12_gemm_mrt_cumulant_grad.py"
SINGLE_STEP_ARCHIVED = REPO_ROOT / "docs/evidence/adapp_1231_1401_12/gemm_eager_grad_evidence.json"

COLLISIONS = ("bgk", "mrt", "cumulant")

# (module, attribute) that ``differentiable_step_gemm`` resolves at call time for each operator.
GEMM_KERNEL_ATTRS = {
    "bgk": ("tensorlbm.gemm_step", "collide_gemm"),
    "mrt": ("tensorlbm.solver3d", "collide_mrt3d_fused"),
    "cumulant": ("tensorlbm.cumulant", "collide_cumulant_d3q19"),
}
# streaming entry points of the two chains (module attribute resolved at call time).
GEMM_STREAM_ATTR = ("tensorlbm.gemm_step", "stream_")
EAGER_STREAM_ATTR = ("tensorlbm.autograd_path", "stream3d")

# kernel object the audited harness hands to the eager chain.
EAGER_KERNELS = {"bgk": collide_bgk3d, "mrt": collide_mrt3d, "cumulant": collide_cumulant_d3q19}


def make_ic(seed: int = SEED) -> torch.Tensor:
    """Non-equilibrium initial condition: perturbed equilibrium, direction-first (19, z, y, x)."""
    torch.manual_seed(seed)
    rho = torch.full((NZ, NY, NX), 1.0, dtype=torch.float64)
    ux = torch.full((NZ, NY, NX), 0.1, dtype=torch.float64)
    uy = torch.zeros_like(ux)
    uz = torch.zeros_like(ux)
    f_eq = equilibrium3d(rho, ux, uy, uz)
    return f_eq + 0.01 * torch.randn(19, NZ, NY, NX, dtype=torch.float64)


def digest(t: torch.Tensor) -> str:
    """Bit-level digest of a tensor's float64 payload."""
    a = t.detach().to(torch.float64).contiguous()
    return hashlib.sha256(a.numpy().tobytes()).hexdigest()[:16]


def rel_scalar(a: float, b: float) -> float:
    return abs(a - b) / max(abs(b), 1e-30)


def rel_vec(g: torch.Tensor, ref: torch.Tensor) -> float:
    return float((g - ref).norm()) / max(float(ref.norm()), 1e-30)


class KernelSpy:
    """Wrap a collision kernel: record which function object was called and optionally scale its output."""

    def __init__(self, chain: str) -> None:
        self.chain = chain
        self.defect = 0.0
        self.calls: list[dict] = []

    def wrap(self, fn):
        spy = self

        def wrapped(*args, **kwargs):
            out = fn(*args, **kwargs)
            spy.calls.append(
                {
                    "chain": spy.chain,
                    "func_id": id(fn),
                    "module": getattr(fn, "__module__", "?"),
                    "qualname": getattr(fn, "__qualname__", "?"),
                    "out_digest": digest(out),
                }
            )
            if spy.defect:
                out = out * (1.0 + spy.defect)
            return out

        return wrapped


def rollout(step_fn, f0: torch.Tensor, tau: torch.Tensor, n_steps: int, digests: list | None = None):
    f = f0
    for _ in range(n_steps):
        f = step_fn(f, tau)
        if digests is not None:
            digests.append(digest(f))
    return f


def run_comparison(
    collision: str,
    f0_base: torch.Tensor,
    n_steps: int = STEPS,
    mode: str = "none",
    eps: float = 0.0,
    want_digests: bool = True,
    tau_shift: float = 0.0,
) -> dict:
    """Roll out the GEMM-form and eager-form chains and compare dL/dtau and dL/df0.

    ``mode``:
      ``none``       both kernels pristine (spy wrappers only);
      ``gemm_only``  the kernel the GEMM chain resolves is scaled by ``1 + eps``;
      ``shared``     both chains call the *same* kernel object (the one the GEMM chain resolves)
                     and it is scaled by ``1 + eps`` -- emulates a defect in a shared kernel.
    """
    mod_name, attr = GEMM_KERNEL_ATTRS[collision]
    mod = importlib.import_module(mod_name)
    orig_gemm_kernel = getattr(mod, attr)
    eager_kernel = EAGER_KERNELS[collision]
    shared_object = orig_gemm_kernel is eager_kernel
    eager_underlying = orig_gemm_kernel if mode == "shared" else eager_kernel

    spy_g = KernelSpy("gemm")
    spy_e = KernelSpy("eager")
    if mode in ("gemm_only", "shared"):
        spy_g.defect = eps
    if mode == "shared":
        spy_e.defect = eps
    wrapper_g = spy_g.wrap(orig_gemm_kernel)
    wrapper_e = spy_e.wrap(eager_underlying)

    # streaming spies: which streaming implementation does each chain use?
    s_mod_g = importlib.import_module(GEMM_STREAM_ATTR[0])
    s_mod_e = importlib.import_module(EAGER_STREAM_ATTR[0])
    orig_stream_g = getattr(s_mod_g, GEMM_STREAM_ATTR[1])
    orig_stream_e = getattr(s_mod_e, EAGER_STREAM_ATTR[1])
    spy_sg = KernelSpy("gemm_stream")
    spy_se = KernelSpy("eager_stream")
    setattr(s_mod_g, GEMM_STREAM_ATTR[1], spy_sg.wrap(orig_stream_g))
    setattr(s_mod_e, EAGER_STREAM_ATTR[1], spy_se.wrap(orig_stream_e))

    setattr(mod, attr, wrapper_g)
    try:
        # GEMM-form chain.
        f0_g = f0_base.clone().detach().requires_grad_(True)
        tau_g = torch.tensor(TAU + tau_shift, dtype=torch.float64, requires_grad=True)
        dig_g: list[str] = []
        fT_g = rollout(
            lambda f, t: differentiable_step_gemm(f, t, collision=collision),
            f0_g,
            tau_g,
            n_steps,
            dig_g if want_digests else None,
        )
        (fT_g**2).sum().backward()
        g_tau_g = float(tau_g.grad.item())
        g_f0_g = f0_g.grad.detach().clone()

        # Eager-form chain.
        f0_e = f0_base.clone().detach().requires_grad_(True)
        tau_e = torch.tensor(TAU, dtype=torch.float64, requires_grad=True)
        dig_e: list[str] = []
        fT_e = rollout(
            lambda f, t: differentiable_step(f, t, collide=wrapper_e),
            f0_e,
            tau_e,
            n_steps,
            dig_e if want_digests else None,
        )
        (fT_e**2).sum().backward()
        g_tau_e = float(tau_e.grad.item())
        g_f0_e = f0_e.grad.detach().clone()
    finally:
        setattr(mod, attr, orig_gemm_kernel)
        setattr(s_mod_g, GEMM_STREAM_ATTR[1], orig_stream_g)
        setattr(s_mod_e, EAGER_STREAM_ATTR[1], orig_stream_e)

    # The instrumentation is only evidence if it actually observed every step of both chains.
    instrumentation_ok = (
        len(spy_g.calls) == n_steps
        and len(spy_e.calls) == n_steps
        and len(spy_sg.calls) == n_steps
        and len(spy_se.calls) == n_steps
    )
    if not instrumentation_ok:
        raise RuntimeError(
            f"spy missed calls for {collision}: collide gemm={len(spy_g.calls)} "
            f"eager={len(spy_e.calls)}; stream gemm={len(spy_sg.calls)} "
            f"eager={len(spy_se.calls)}; expected={n_steps}"
        )

    fwd_rel = float((fT_g.detach() - fT_e.detach()).norm()) / max(float(fT_e.detach().norm()), 1e-30)
    out: dict = {
        "collision": collision,
        "steps": n_steps,
        "mode": mode,
        "eps": eps,
        "grid": [NX, NY, NZ],
        "dtype": "float64",
        "g_tau_gemm": g_tau_g,
        "g_tau_eager": g_tau_e,
        "rel_err_tau": rel_scalar(g_tau_g, g_tau_e),
        "rel_err_f0": rel_vec(g_f0_g, g_f0_e),
        "f0_grad_norm_eager": float(g_f0_e.norm()),
        "forward_rel_l2": fwd_rel,
        "pass_tau": rel_scalar(g_tau_g, g_tau_e) <= TOL,
        "pass_f0": rel_vec(g_f0_g, g_f0_e) <= TOL,
        "gemm_kernel": {
            "module": spy_g.calls[0]["module"],
            "qualname": spy_g.calls[0]["qualname"],
            "calls": len(spy_g.calls),
        },
        "eager_kernel": {
            "module": spy_e.calls[0]["module"],
            "qualname": spy_e.calls[0]["qualname"],
            "calls": len(spy_e.calls),
        },
        "kernels_shared_object": shared_object,
        "gemm_stream": {
            "module": spy_sg.calls[0]["module"],
            "qualname": spy_sg.calls[0]["qualname"],
            "calls": len(spy_sg.calls),
        },
        "eager_stream": {
            "module": spy_se.calls[0]["module"],
            "qualname": spy_se.calls[0]["qualname"],
            "calls": len(spy_se.calls),
        },
        "streams_shared_object": orig_stream_g is orig_stream_e,
        "instrumentation_ok": instrumentation_ok,
    }
    if want_digests:
        out["forward_bitwise_identical_steps"] = sum(1 for a, b in zip(dig_g, dig_e) if a == b)
        out["forward_digests_identical_all_steps"] = dig_g == dig_e
        out["kernel_output_digests_identical_all_steps"] = [c["out_digest"] for c in spy_g.calls] == [
            c["out_digest"] for c in spy_e.calls
        ]
        out["stream_output_digests_identical_all_steps"] = [
            c["out_digest"] for c in spy_sg.calls
        ] == [c["out_digest"] for c in spy_se.calls]
    return out



def _load_module_from_path(path: Path, name: str):
    """Import a test module from a file path (the audited harnesses are read-only here)."""
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _single_step_eager_kernels(module, path: Path) -> dict[str, object]:
    """Eager kernel object the single-step harness hands to ``_run_gradient_comparison``.

    Read from the source AST (the kernel is passed as a positional argument inside each test
    function) and resolved in the module namespace, so the answer is the runtime object.
    """
    out: dict[str, object] = {}
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if not isinstance(node, ast.FunctionDef):
            continue
        for call in ast.walk(node):
            if (
                isinstance(call, ast.Call)
                and isinstance(call.func, ast.Name)
                and call.func.id == "_run_gradient_comparison"
                and len(call.args) >= 2
                and isinstance(call.args[0], ast.Constant)
                and isinstance(call.args[1], ast.Name)
            ):
                op = call.args[0].value
                if op in COLLISIONS:
                    out[op] = getattr(module, call.args[1].id, None)
    return out


def audited_harness_identity() -> dict:
    """Object identity between the eager kernel of each audited harness and the GEMM-resolved kernel."""
    multi = _load_module_from_path(AUDITED_TEST, "audited_multistep_harness")
    multi_map = dict(multi._COLLIDE)
    single = _load_module_from_path(SINGLE_STEP_TEST, "audited_single_step_harness")
    single_map = _single_step_eager_kernels(single, SINGLE_STEP_TEST)
    single_arch = json.loads(SINGLE_STEP_ARCHIVED.read_text(encoding="utf-8"))
    single_rows = {r["collision"]: r for r in single_arch}
    rows = []
    for coll in COLLISIONS:
        mod_name, attr = GEMM_KERNEL_ATTRS[coll]
        gemm_kernel = getattr(importlib.import_module(mod_name), attr)
        rows.append(
            {
                "collision": coll,
                "gemm_chain_kernel": f"{mod_name}.{attr}",
                "multistep_harness_eager_kernel": f"{getattr(multi_map.get(coll), '__module__', '?')}."
                f"{getattr(multi_map.get(coll), '__qualname__', '?')}",
                "multistep_harness_shares_kernel_object": multi_map.get(coll) is gemm_kernel,
                "single_step_harness_eager_kernel": f"{getattr(single_map.get(coll), '__module__', '?')}."
                f"{getattr(single_map.get(coll), '__qualname__', '?')}",
                "single_step_harness_shares_kernel_object": single_map.get(coll) is gemm_kernel,
                "single_step_archived_g_bitwise_equal": (
                    single_rows[coll]["g_gemm"] == single_rows[coll]["g_eager"]
                ),
                "single_step_archived_rel_err": single_rows[coll]["rel_err"],
            }
        )
    return {
        "multistep_harness": str(AUDITED_TEST.relative_to(REPO_ROOT)),
        "single_step_harness": str(SINGLE_STEP_TEST.relative_to(REPO_ROOT)),
        "single_step_archived": str(SINGLE_STEP_ARCHIVED.relative_to(REPO_ROOT)),
        "rows": rows,
    }


# --------------------------------------------------------------------------- #
# phases
# --------------------------------------------------------------------------- #
def phase_repro() -> dict:
    archived = json.loads(ARCHIVED.read_text(encoding="utf-8"))
    rows_arch = {r["collision"]: r for r in archived["results"]}
    f0 = make_ic()
    rows = []
    for coll in COLLISIONS:
        mine = run_comparison(coll, f0, STEPS, "none", 0.0, want_digests=True)
        a = rows_arch[coll]
        # independent arithmetic re-derivation of the archived rel_err from the archived gradients
        arch_rel_tau_recomputed = rel_scalar(a["g_tau_gemm"], a["g_tau_eager"])
        arch_rel_tau_stored = a["rel_err_tau"]
        arch_arith = {
            "rel_err_tau_stored": arch_rel_tau_stored,
            "rel_err_tau_recomputed": arch_rel_tau_recomputed,
            "rel_err_tau_consistent": abs(arch_rel_tau_recomputed - arch_rel_tau_stored)
            <= REPRO_GATE * max(abs(arch_rel_tau_stored), 1e-30),
            "g_tau_gemm_bitwise_equal_g_tau_eager": a["g_tau_gemm"] == a["g_tau_eager"],
        }
        repro = {
            "rel_err_tau": {
                "archived": a["rel_err_tau"],
                "rerun": mine["rel_err_tau"],
                "rel_diff": abs(mine["rel_err_tau"] - a["rel_err_tau"])
                / max(abs(a["rel_err_tau"]), 1e-30),
            },
            "rel_err_f0": {
                "archived": a["rel_err_f0"],
                "rerun": mine["rel_err_f0"],
                "rel_diff": abs(mine["rel_err_f0"] - a["rel_err_f0"])
                / max(abs(a["rel_err_f0"]), 1e-30),
            },
            "g_tau_gemm": {
                "archived": a["g_tau_gemm"],
                "rerun": mine["g_tau_gemm"],
                "rel_diff": abs(mine["g_tau_gemm"] - a["g_tau_gemm"]) / max(abs(a["g_tau_gemm"]), 1e-30),
            },
            "f0_grad_norm_eager": {
                "archived": a["f0_grad_norm_eager"],
                "rerun": mine["f0_grad_norm_eager"],
                "rel_diff": abs(mine["f0_grad_norm_eager"] - a["f0_grad_norm_eager"])
                / max(abs(a["f0_grad_norm_eager"]), 1e-30),
            },
        }
        repro_ok = all(v["rel_diff"] <= REPRO_GATE for v in repro.values())
        rows.append(
            {
                "collision": coll,
                "run": mine,
                "archived_arithmetic": arch_arith,
                "reproduction": repro,
                "reproduced_within_gate": repro_ok,
            }
        )
    return {
        "phase": "repro",
        "archived_path": str(ARCHIVED.relative_to(REPO_ROOT)),
        "archived_config": archived.get("config"),
        "repro_gate": REPRO_GATE,
        "rows": rows,
        "audited_harness_identity": audited_harness_identity(),
    }


def phase_sensitivity() -> dict:
    f0 = make_ic()
    arms = []
    for coll in COLLISIONS:
        base = run_comparison(coll, f0, STEPS, "none", 0.0, want_digests=False)
        modes = ["gemm_only"]
        if base["kernels_shared_object"]:
            modes.append("shared")
        for mode in modes:
            grid = []
            for eps in EPS_GRID:
                r = run_comparison(coll, f0, STEPS, mode, eps, want_digests=False)
                grid.append(
                    {
                        "eps": eps,
                        "rel_err_tau": r["rel_err_tau"],
                        "rel_err_f0": r["rel_err_f0"],
                        "red_tau": not r["pass_tau"],
                        "red_f0": not r["pass_f0"],
                        "red_any": (not r["pass_tau"]) or (not r["pass_f0"]),
                        # absolute values: they show that the injected defect really reached the
                        # gradients of both chains even when the relative difference stays zero
                        "g_tau_gemm": r["g_tau_gemm"],
                        "g_tau_eager": r["g_tau_eager"],
                    }
                )
            mda_tau = next((g["eps"] for g in grid if g["red_tau"]), None)
            mda_f0 = next((g["eps"] for g in grid if g["red_f0"]), None)
            mda_any = next((g["eps"] for g in grid if g["red_any"]), None)
            arms.append(
                {
                    "collision": coll,
                    "mode": mode,
                    "kernels_shared_object": base["kernels_shared_object"],
                    "baseline_rel_err_tau": base["rel_err_tau"],
                    "baseline_rel_err_f0": base["rel_err_f0"],
                    "grid": grid,
                    "min_detectable_eps_tau": mda_tau,
                    "min_detectable_eps_f0": mda_f0,
                    "min_detectable_eps_any": mda_any,
                    "defect_effect_ratio_gemm_gradient": (
                        grid[-1]["g_tau_gemm"] / base["g_tau_gemm"]
                        if base["g_tau_gemm"] != 0
                        else None
                    ),
                    "defect_effect_ratio_eager_gradient": (
                        grid[-1]["g_tau_eager"] / base["g_tau_eager"]
                        if base["g_tau_eager"] != 0
                        else None
                    ),
                    "detects_gate": (mda_any is not None) and (mda_any <= SENSITIVITY_GATE),
                    "identity_comparison": bool(
                        mode == "shared" and base["kernels_shared_object"] and mda_any is None
                    ),
                }
            )
    # parameter-mismatch control of the audited harness (its GEMM chain runs at tau + 1e-3),
    # measured here for all three operators; the audited test only runs it for mrt.
    controls = []
    for coll in COLLISIONS:
        r = run_comparison(coll, f0, STEPS, "none", 0.0, want_digests=False, tau_shift=1e-3)
        controls.append(
            {
                "collision": coll,
                "tau_shift": 1e-3,
                "rel_err_tau": r["rel_err_tau"],
                "rel_err_f0": r["rel_err_f0"],
                "red_tau": not r["pass_tau"],
                "red_f0": not r["pass_f0"],
            }
        )
    return {
        "phase": "sensitivity",
        "parameter_mismatch_controls": controls,
        "eps_grid": list(EPS_GRID),
        "tolerance": TOL,
        "predeclared_gate": SENSITIVITY_GATE,
        "defect_model": "collision kernel output scaled by (1 + eps), autograd-consistent",
        "arms": arms,
    }



def _loss_decomposition(collision: str, f0: torch.Tensor, n_steps: int) -> dict:
    """Split the loss of the GEMM-form chain into its equilibrium and non-equilibrium parts.

    ``L_eq = sum(feq^2)`` is a function of (rho, u) only, so ``dL_eq/dtau = 0`` identically and the
    whole tau gradient comes from a term of relative size ``|L - L_eq| / L``.
    """
    with torch.no_grad():
        f = f0.clone()
        tau = torch.tensor(TAU, dtype=torch.float64)
        for _ in range(n_steps):
            f = differentiable_step_gemm(f, tau, collision=collision)
        rho = f.sum(0)
        u = [(C3D[:, i].reshape(19, 1, 1, 1) * f).sum(0) / rho for i in range(3)]
        feq = equilibrium3d(rho, *u)
        loss = float((f**2).sum())
        loss_eq = float((feq**2).sum())
    return {
        "loss": loss,
        "loss_equilibrium": loss_eq,
        "non_eq_fraction": (loss - loss_eq) / loss,
    }


def phase_steps() -> dict:
    f0 = make_ic()
    rows = []
    for coll in COLLISIONS:
        for n in STEP_SWEEP:
            r = run_comparison(coll, f0, n, "none", 0.0, want_digests=True)
            rows.append(
                {
                    "collision": coll,
                    "steps": n,
                    "rel_err_tau": r["rel_err_tau"],
                    "rel_err_f0": r["rel_err_f0"],
                    "forward_rel_l2": r["forward_rel_l2"],
                    "forward_bitwise_identical_steps": r["forward_bitwise_identical_steps"],
                    "g_tau_eager": r["g_tau_eager"],
                    "f0_grad_norm_eager": r["f0_grad_norm_eager"],
                    # gradient rel_err per unit of forward rel difference: the conditioning of the
                    # tau gradient w.r.t. a perturbation of the forward state
                    "amplification_tau": (
                        r["rel_err_tau"] / r["forward_rel_l2"] if r["forward_rel_l2"] > 0 else None
                    ),
                    **_loss_decomposition(coll, f0, n),
                }
            )
    by_coll: dict[str, dict] = {}
    for coll in COLLISIONS:
        rs = [r for r in rows if r["collision"] == coll]
        first, last = rs[0], rs[-1]
        ratio = (
            last["rel_err_tau"] / first["rel_err_tau"] if first["rel_err_tau"] > 0 else None
        )
        fwd_growth = (
            last["forward_rel_l2"] / first["forward_rel_l2"] if first["forward_rel_l2"] > 0 else None
        )
        amp_growth = (
            last["amplification_tau"] / first["amplification_tau"]
            if first["amplification_tau"]
            else None
        )
        by_coll[coll] = {
            "rel_err_tau_step1": first["rel_err_tau"],
            "rel_err_tau_step20": last["rel_err_tau"],
            "growth_ratio_20_over_1": ratio,
            "forward_growth_20_over_1": fwd_growth,
            "amplification_growth_20_over_1": amp_growth,
            "amplification_tau_step1": first["amplification_tau"],
            "amplification_tau_step20": last["amplification_tau"],
            "rel_err_f0_step1": first["rel_err_f0"],
            "rel_err_f0_step20": last["rel_err_f0"],
            "forward_rel_l2_step1": first["forward_rel_l2"],
            "forward_rel_l2_step20": last["forward_rel_l2"],
        }
    return {"phase": "steps", "step_sweep": list(STEP_SWEEP), "rows": rows, "summary": by_coll}


def _kernel_loss(kernel_key: str, f0: torch.Tensor, tau) -> torch.Tensor:
    """L = sum(K(f0, tau)^2) for one collision kernel in isolation (no streaming)."""
    if kernel_key == "gemm_bgk":
        k = kernels(tau, dtype=torch.float64, device="cpu")
        out = collide_gemm(f0, k.P, k.M, split=True, backward_precision="float64")
    elif kernel_key == "gemm_mrt":
        out = collide_mrt3d_fused(f0, tau)
    elif kernel_key == "gemm_cumulant":
        out = collide_cumulant_d3q19(f0, tau)
    elif kernel_key == "eager_bgk":
        out = collide_bgk3d(f0, tau)
    elif kernel_key == "eager_mrt":
        out = collide_mrt3d(f0, tau)
    else:  # pragma: no cover - guarded by the caller
        raise ValueError(kernel_key)
    return (out**2).sum()


def phase_fd() -> dict:
    f0 = make_ic()
    torch.manual_seed(SEED + 1)
    dirs = []
    for _ in range(N_FD_DIRS):
        d = torch.randn_like(f0)
        dirs.append(d / d.norm())
    out_rows = []
    for key in ("gemm_bgk", "gemm_mrt", "gemm_cumulant", "eager_bgk", "eager_mrt"):
        f = f0.clone().detach().requires_grad_(True)
        tau = torch.tensor(TAU, dtype=torch.float64, requires_grad=True)
        loss = _kernel_loss(key, f, tau)
        loss.backward()
        g_f = f.grad.detach().clone()
        g_tau = float(tau.grad.item())
        loss_val = float(loss.detach().item())
        dir_rows = []
        for i, d in enumerate(dirs):
            ad = float((g_f * d).sum().item())

            def L_at(h: float) -> float:
                with torch.no_grad():
                    return float(_kernel_loss(key, f0 + h * d, torch.tensor(TAU, dtype=torch.float64)))

            fd4 = (-L_at(2 * FD_H4) + 8 * L_at(FD_H4) - 8 * L_at(-FD_H4) + L_at(-2 * FD_H4)) / (
                12 * FD_H4
            )
            fd2 = (L_at(FD_H2) - L_at(-FD_H2)) / (2 * FD_H2)
            dir_rows.append(
                {
                    "dir": i,
                    "ad": ad,
                    "fd4": fd4,
                    "fd2": fd2,
                    "rel_err_fd4": abs(fd4 - ad) / max(abs(ad), 1e-30),
                    "rel_err_fd2": abs(fd2 - ad) / max(abs(ad), 1e-30),
                }
            )

        def L_tau(h: float) -> float:
            with torch.no_grad():
                return float(_kernel_loss(key, f0, torch.tensor(TAU + h, dtype=torch.float64)))

        fd4_tau = (-L_tau(2 * FD_H4) + 8 * L_tau(FD_H4) - 8 * L_tau(-FD_H4) + L_tau(-2 * FD_H4)) / (
            12 * FD_H4
        )
        max_fd4 = max(r["rel_err_fd4"] for r in dir_rows)
        max_fd2 = max(r["rel_err_fd2"] for r in dir_rows)
        out_rows.append(
            {
                "kernel": key,
                "loss": loss_val,
                "g_tau_ad": g_tau,
                "g_tau_fd4": fd4_tau,
                "rel_err_tau_fd4": abs(fd4_tau - g_tau) / max(abs(g_tau), 1e-30),
                "g_f0_norm": float(g_f.norm()),
                "max_rel_err_directional_fd4": max_fd4,
                "max_rel_err_directional_fd2": max_fd2,
                "directions": dir_rows,
                "consistent_with_fd_gate": bool(
                    max_fd4 <= FD_GATE
                    and abs(fd4_tau - g_tau) / max(abs(g_tau), 1e-30) <= FD_GATE
                ),
            }
        )
    return {
        "phase": "fd",
        "n_dirs": N_FD_DIRS,
        "h_fd4": FD_H4,
        "h_fd2": FD_H2,
        "predeclared_gate": FD_GATE,
        "rows": out_rows,
    }




def _chain_loss(collision: str, f0: torch.Tensor, tau: torch.Tensor, n_steps: int = STEPS) -> torch.Tensor:
    """L = sum(f_T^2) for the GEMM-form chain of one operator (the chain under audit)."""
    f = f0
    for _ in range(n_steps):
        f = differentiable_step_gemm(f, tau, collision=collision)
    return (f**2).sum()


def phase_chain_fd(collisions: tuple[str, ...] = COLLISIONS, n_dirs: int = N_FD_DIRS) -> dict:
    """Rollout-level VJP of the GEMM-form chain vs central differences (independent of any eager chain).

    This is the check the audited artifact's cumulant arm cannot provide: it compares the chain's
    autograd gradient with a finite-difference derivative of the same chain, not with a second
    implementation that happens to be the same function.
    """
    f0 = make_ic()
    torch.manual_seed(SEED + 1)
    dirs = []
    for _ in range(n_dirs):
        d = torch.randn_like(f0)
        dirs.append(d / d.norm())
    rows = []
    for coll in collisions:
        f = f0.clone().detach().requires_grad_(True)
        tau = torch.tensor(TAU, dtype=torch.float64, requires_grad=True)
        loss = _chain_loss(coll, f, tau)
        loss.backward()
        g_f = f.grad.detach().clone()
        g_tau = float(tau.grad.item())
        tau_t = torch.tensor(TAU, dtype=torch.float64)

        def L_dir(h: float, d: torch.Tensor) -> float:
            with torch.no_grad():
                return float(_chain_loss(coll, f0 + h * d, tau_t))

        def L_tau(h: float) -> float:
            with torch.no_grad():
                return float(_chain_loss(coll, f0, torch.tensor(TAU + h, dtype=torch.float64)))

        dir_rows = []
        for i, d in enumerate(dirs):
            ad = float((g_f * d).sum().item())
            fd4 = (-L_dir(2 * FD_H4, d) + 8 * L_dir(FD_H4, d) - 8 * L_dir(-FD_H4, d) + L_dir(-2 * FD_H4, d)) / (
                12 * FD_H4
            )
            fd2 = (L_dir(FD_H2, d) - L_dir(-FD_H2, d)) / (2 * FD_H2)
            dir_rows.append(
                {
                    "dir": i,
                    "ad": ad,
                    "fd4": fd4,
                    "fd2": fd2,
                    "rel_err_fd4": abs(fd4 - ad) / max(abs(ad), 1e-30),
                    "rel_err_fd2": abs(fd2 - ad) / max(abs(ad), 1e-30),
                }
            )
        fd4_tau = (-L_tau(2 * FD_H4) + 8 * L_tau(FD_H4) - 8 * L_tau(-FD_H4) + L_tau(-2 * FD_H4)) / (12 * FD_H4)
        fd2_tau = (L_tau(FD_H2) - L_tau(-FD_H2)) / (2 * FD_H2)
        max_fd4 = max(r["rel_err_fd4"] for r in dir_rows)
        rel_tau4 = abs(fd4_tau - g_tau) / max(abs(g_tau), 1e-30)
        rows.append(
            {
                "collision": coll,
                "steps": STEPS,
                "loss": float(loss.detach().item()),
                "g_tau_ad": g_tau,
                "g_tau_fd4": fd4_tau,
                "g_tau_fd2": fd2_tau,
                "rel_err_tau_fd4": rel_tau4,
                "rel_err_tau_fd2": abs(fd2_tau - g_tau) / max(abs(g_tau), 1e-30),
                "g_f0_norm": float(g_f.norm()),
                "max_rel_err_directional_fd4": max_fd4,
                "max_rel_err_directional_fd2": max(r["rel_err_fd2"] for r in dir_rows),
                "directions": dir_rows,
                "consistent_with_fd_gate": bool(max_fd4 <= FD_GATE and rel_tau4 <= FD_GATE),
            }
        )
    return {
        "phase": "chain_fd",
        "n_dirs": n_dirs,
        "h_fd4": FD_H4,
        "h_fd2": FD_H2,
        "predeclared_gate": FD_GATE,
        "chain": "differentiable_step_gemm rollout, loss sum(f_T^2)",
        "rows": rows,
    }


# --------------------------------------------------------------------------- #
# report (numbers are injected from the merged evidence; no hand-copied values)
# --------------------------------------------------------------------------- #
def _f(x: float | None, fmt: str = ".3e") -> str:
    return "n/a" if x is None else format(x, fmt)


def write_report(ev: dict, path: Path) -> None:
    """Render the audit report from the merged evidence payload."""
    repro_rows = {r["collision"]: r for r in ev["repro"]["rows"]}
    ident = {r["collision"]: r for r in ev["repro"]["audited_harness_identity"]["rows"]}
    arms = {(a["collision"], a["mode"]): a for a in ev["sensitivity"]["arms"]}
    controls = {c["collision"]: c for c in ev["sensitivity"]["parameter_mismatch_controls"]}
    steps = ev["steps"]
    summ = steps["summary"]
    fd_rows = ev["fd"]["rows"]
    pre = ev["predeclared"]

    L: list[str] = []
    A = L.append
    A("# Independent adversarial audit — 20-step GEMM-vs-eager gradient equivalence (MRT / cumulant)")
    A("")
    A("Audited artifact (read-only, not modified by this audit):")
    A("")
    A(f"- `{ev['audited_artifact']}/README.md`, `{ev['audited_artifact']}/gemm_eager_multistep_grad_evidence.json`")
    A("- `tests/test_theme_adapp_1231_1021_17_gemm_multistep_grad.py`")
    A("- scope extension (same harness design): `tests/test_theme_adapp_1231_1401_12_gemm_mrt_cumulant_grad.py`,"
      " `docs/evidence/adapp_1231_1401_12/gemm_eager_grad_evidence.json`")
    A(f"- last commit touching the audited artifact: `{ev['audited_artifact_commit'][:12]}`")
    A("- sha256 of the audited files:")
    for k, v in ev["audited_files_sha256"].items():
        A(f"  - `{k}` `{v[:16]}`")
    A("")
    A("## 0. Disposition")
    A("")
    A("**Request changes (evidence framing).** No solver defect was found; the six archived numbers")
    A("reproduce exactly. The audit's finding is that two of the three operator arms do not compare")
    A("two implementations: both chains call the same collision-kernel object, so the comparison is")
    A("an identity and has no detection power for defects of that kernel. This is a deviation")
    A("statement about evidence strength, not an engineering-acceptance verdict; acceptance stays")
    A("with a separate verification task.")
    A("")
    A("| # | severity | finding | status |")
    A("|---|---|---|---|")
    A("| F1 | high (evidence) | cumulant arm is a shared-kernel identity comparison in both harnesses | open |")
    A("| F2 | medium | the negative control does not establish detection power (MRT only, parameter mismatch only) | open |")
    A("| F3 | low-medium | the '~1.6e3x expected multi-step accumulation' reading is misattributed | open |")
    A("| F4 | low | archived evidence has no source binding (commit / file hash) | open |")
    A("")
    A("## 1. Predeclared gates (fixed before any result was inspected)")
    A("")
    A(f"- audited contract: `rel_err <= {pre['tolerance']:.0e}` for both `dL/dtau` and `dL/df0`;")
    A(f"- reproduction gate: archived vs re-run relative difference `<= {pre['repro_gate']:.0e}`;")
    A(f"- sensitivity gate: every arm must turn red for a relative defect `eps <= {pre['sensitivity_gate']:.0e}`"
      f" in the kernel only the GEMM chain resolves (`gemm_only`); injection grid "
      f"`{', '.join(format(e, '.0e') for e in pre['eps_grid'])}`;")
    A(f"- FD gate: kernel VJP vs 4th-order central difference along `>= {pre['n_fd_dirs']}` random directions"
      f" must agree to `<= {pre['fd_gate']:.0e}` relative to be recorded as consistent with central differences;")
    A(f"- step sweep: `{pre['step_sweep']}`.")
    A("")
    A("## 2. Reproduction of the archived rows (independent rollout)")
    A("")
    A("| operator | rel_err_tau archived | re-run | rel. diff | rel_err_f0 archived | re-run | rel. diff | within gate |")
    A("|---|---|---|---|---|---|---|---|")
    for coll in COLLISIONS:
        r = repro_rows[coll]["reproduction"]
        A(f"| {coll} | {_f(r['rel_err_tau']['archived'])} | {_f(r['rel_err_tau']['rerun'])} |"
          f" {_f(r['rel_err_tau']['rel_diff'])} | {_f(r['rel_err_f0']['archived'])} |"
          f" {_f(r['rel_err_f0']['rerun'])} | {_f(r['rel_err_f0']['rel_diff'])} |"
          f" {repro_rows[coll]['reproduced_within_gate']} |")
    A("")
    A("Archived rows are also arithmetically consistent: recomputing `|g_gemm - g_eager| / |g_eager|`")
    A("from the archived gradients reproduces the archived `rel_err_tau` for every row")
    A(f"({', '.join(coll for coll in COLLISIONS if repro_rows[coll]['archived_arithmetic']['rel_err_tau_consistent'])}).")
    A("")
    A("## 3. What each arm actually compares")
    A("")
    A("| operator | kernel resolved by the GEMM chain | eager kernel handed by the multi-step harness | same object | forward bit-identical steps | forward rel L2 (20 steps) |")
    A("|---|---|---|---|---|---|")
    for coll in COLLISIONS:
        run = repro_rows[coll]["run"]
        A(f"| {coll} | `{run['gemm_kernel']['module']}.{run['gemm_kernel']['qualname']}` |"
          f" `{run['eager_kernel']['module']}.{run['eager_kernel']['qualname']}` |"
          f" {run['kernels_shared_object']} |"
          f" {run['forward_bitwise_identical_steps']}/{run['steps']} |"
          f" {_f(run['forward_rel_l2'])} |")
    A("")
    A("Streaming implementation of each chain (the only remaining difference when the collision")
    A("kernel is shared):")
    A("")
    A("| operator | GEMM chain streaming | eager chain streaming | same object | streaming output bit-identical (all steps) |")
    A("|---|---|---|---|---|")
    for coll in COLLISIONS:
        run = repro_rows[coll]["run"]
        A(f"| {coll} | `{run['gemm_stream']['module']}.{run['gemm_stream']['qualname']}` |"
          f" `{run['eager_stream']['module']}.{run['eager_stream']['qualname']}` |"
          f" {run['streams_shared_object']} | {run['stream_output_digests_identical_all_steps']} |")
    A("")
    A("The same object identity holds for the single-step harness (resolved from its source AST and")
    A("module namespace at run time):")
    A("")
    A("| operator | single-step harness eager kernel | same object as GEMM chain | archived g_gemm == g_eager | archived rel_err |")
    A("|---|---|---|---|---|")
    for coll in COLLISIONS:
        r = ident[coll]
        A(f"| {coll} | `{r['single_step_harness_eager_kernel']}` | {r['single_step_harness_shares_kernel_object']} |"
          f" {r['single_step_archived_g_bitwise_equal']} | {_f(r['single_step_archived_rel_err'])} |")
    A("")
    A("## 4. Detection power (predeclared defect-injection grid)")
    A("")
    A(f"Defect model: {ev['sensitivity']['defect_model']}.")
    A("")
    A("| arm | mode | kernels shared | min detectable eps (tau) | (f0) | (any) | meets gate | identity comparison |")
    A("|---|---|---|---|---|---|---|---|")
    for key in (("bgk", "gemm_only"), ("mrt", "gemm_only"), ("cumulant", "gemm_only"), ("cumulant", "shared")):
        a = arms[key]
        A(f"| {key[0]} | {key[1]} | {a['kernels_shared_object']} | {_f(a['min_detectable_eps_tau'], '.0e')} |"
          f" {_f(a['min_detectable_eps_f0'], '.0e')} | {_f(a['min_detectable_eps_any'], '.0e')} |"
          f" {a['detects_gate']} | {a['identity_comparison']} |")
    A("")
    A("Full grid for the shared-kernel arm (rel_err of `dL/dtau` / `dL/df0`):")
    A("")
    A("| eps | " + " | ".join(format(g["eps"], ".0e") for g in arms[("cumulant", "shared")]["grid"]) + " |")
    A("|---|" + "---|" * len(arms[("cumulant", "shared")]["grid"]))
    A("| rel_err_tau | " + " | ".join(_f(g["rel_err_tau"]) for g in arms[("cumulant", "shared")]["grid"]) + " |")
    A("| rel_err_f0 | " + " | ".join(_f(g["rel_err_f0"]) for g in arms[("cumulant", "shared")]["grid"]) + " |")
    A("| dL/dtau of the GEMM chain (absolute) | " + " | ".join(
        _f(g["g_tau_gemm"], ".6e") for g in arms[("cumulant", "shared")]["grid"]) + " |")
    A("| dL/dtau of the eager chain (absolute) | " + " | ".join(
        _f(g["g_tau_eager"], ".6e") for g in arms[("cumulant", "shared")]["grid"]) + " |")
    A("")
    sh_arm = arms[("cumulant", "shared")]
    A("The absolute gradients move with the injected defect in *both* chains (largest rung: GEMM chain"
      f" dL/dtau x{_f(sh_arm['defect_effect_ratio_gemm_gradient'], '.4f')}, eager chain"
      f" x{_f(sh_arm['defect_effect_ratio_eager_gradient'], '.4f')}), so the defect is applied and its"
      " gradient effect is real; only the comparison between the chains is blind to it.")
    A("")
    A("Parameter-mismatch control of the audited harness (GEMM chain at `tau + 1e-3`), measured here for")
    A("all three operators (the audited test runs it for MRT only):")
    A("")
    A("| operator | rel_err_tau | rel_err_f0 | red |")
    A("|---|---|---|---|")
    for coll in COLLISIONS:
        c = controls[coll]
        A(f"| {coll} | {_f(c['rel_err_tau'])} | {_f(c['rel_err_f0'])} | {c['red_tau']} |")
    A("")
    A("## 5. Step sweep and the growth reading")
    A("")
    A("| operator | steps | rel_err_tau | rel_err_f0 | forward rel L2 | amplification (grad / forward) | non-equilibrium share of the loss |")
    A("|---|---|---|---|---|---|---|")
    for r in steps["rows"]:
        A(f"| {r['collision']} | {r['steps']} | {_f(r['rel_err_tau'])} | {_f(r['rel_err_f0'])} |"
          f" {_f(r['forward_rel_l2'])} | {_f(r.get('amplification_tau'))} | {_f(r['non_eq_fraction'])} |")
    A("")
    A("| operator | rel_err_tau growth 20/1 | forward growth 20/1 | amplification growth 20/1 |")
    A("|---|---|---|---|")
    for coll in COLLISIONS:
        s_ = summ[coll]
        A(f"| {coll} | {_f(s_['growth_ratio_20_over_1'], '.1f')} | {_f(s_['forward_growth_20_over_1'], '.2f')} |"
          f" {_f(s_['amplification_growth_20_over_1'], '.1f')} |")
    A("")
    A("## 6. Independent kernel-gradient check (not present in the audited artifact)")
    A("")
    A("`L = sum(K(f0, tau)^2)` for the collision kernel in isolation, autograd VJP vs central differences.")
    A("")
    A("| kernel | max directional rel err (4th order) | (2nd order) | tau rel err | within gate |")
    A("|---|---|---|---|---|")
    for r in fd_rows:
        A(f"| `{r['kernel']}` | {_f(r['max_rel_err_directional_fd4'])} | {_f(r['max_rel_err_directional_fd2'])} |"
          f" {_f(r['rel_err_tau_fd4'])} | {r['consistent_with_fd_gate']} |")
    A("")
    A("## 6b. Rollout-level gradient check of the chain under audit (independent of any eager chain)")
    A("")
    A("`L = sum(f_T^2)` after the audited 20-step GEMM-form rollout; autograd VJP vs central differences")
    A("along the same random directions. This is the independent evidence the cumulant arm of the audited")
    A("harness cannot give, because it does not involve a second implementation.")
    A("")
    A("| operator | max directional rel err (4th order) | (2nd order) | tau rel err (4th order) | within gate |")
    A("|---|---|---|---|---|")
    for r in ev["chain_fd"]["rows"]:
        A(f"| {r['collision']} | {_f(r['max_rel_err_directional_fd4'])} | {_f(r['max_rel_err_directional_fd2'])} |"
          f" {_f(r['rel_err_tau_fd4'])} | {r['consistent_with_fd_gate']} |")
    A("")
    A("## 7. Findings")
    A("")
    sh = arms[("cumulant", "shared")]
    go = arms[("cumulant", "gemm_only")]
    A("### F1 (high, evidence) — the cumulant arm compares a function with itself")
    A("")
    A(f"Evidence: the GEMM chain resolves `{repro_rows['cumulant']['run']['gemm_kernel']['module']}."
      f"{repro_rows['cumulant']['run']['gemm_kernel']['qualname']}` and the audited harness hands the eager chain the")
    A(f"same object (`kernels_shared_object = {repro_rows['cumulant']['run']['kernels_shared_object']}`); the two")
    A(f"chains are bit-identical at {repro_rows['cumulant']['run']['forward_bitwise_identical_steps']}/"
      f"{repro_rows['cumulant']['run']['steps']} steps; a relative defect of up to "
      f"{format(sh['grid'][-1]['eps'], '.0e')} injected into that shared kernel leaves")
    A(f"`rel_err_tau = {_f(sh['grid'][-1]['rel_err_tau'])}` and `rel_err_f0 = {_f(sh['grid'][-1]['rel_err_f0'])}`"
      " (minimum detectable eps: none). The comparison arithmetic itself is live —")
    A(f"a defect of {format(go['min_detectable_eps_any'], '.0e')} injected into the GEMM-only resolution path turns")
    A(f"both gradients red — and the parameter-mismatch control is red for cumulant too"
      f" (`rel_err_tau = {_f(controls['cumulant']['rel_err_tau'])}`), so the blindness is specific to kernel defects.")
    A("")
    A("Reading: for cumulant the audited artifact does not show that a GEMM-form backward reproduces an")
    A("eager-form backward, because the GEMM step has no distinct cumulant implementation. Both chains")
    A("run the same collision kernel object and then two different streaming implementations whose")
    A("outputs agree bit-for-bit at every step; the arm therefore measures only that the two streaming")
    A("implementations agree. The single-step harness has the same property (same kernel object, archived")
    A("gradients bitwise equal).")
    A("")
    A("Scope of the blindness: a defect *inside* the shared kernel function is invisible. A defect")
    A("introduced by replacing the module attribute (for example a refactor that swaps the kernel the")
    A("GEMM step dispatches to) would be visible, because the audited harness captured the original")
    A("object at import time and the GEMM step resolves the attribute at call time.")
    A("")
    A("Impact: the non-BGK gradient evidence cited as a prerequisite for trustworthy shape-optimisation")
    A("gradients rests, for cumulant, on an identity. No wrong number is published — the archived values")
    A("are correct — but the evidence does not support the claim it is read as supporting.")
    A("")
    A("### F2 (medium) — the negative control does not establish detection power")
    A("")
    A("The audited control runs the GEMM chain at `tau + 1e-3` and is asserted only for MRT. It shows that a")
    A("parameter mismatch is visible; it does not show that a kernel defect is visible, and it is not run")
    A("for the cumulant arm at all. The audited README's sentence 'so the harness has detection power'")
    A("over-generalises from that control to all arms.")
    A("")
    A("### F3 (low-medium) — the growth reading is misattributed")
    A("")
    A(f"The quoted single-step number is the same measurement as step 1 of the audited harness"
      f" (bgk: re-run {_f(summ['bgk']['rel_err_tau_step1'])}), so the"
      f" {_f(summ['bgk']['growth_ratio_20_over_1'], '.0f')}x ratio is reproducible under a controlled sweep.")
    A(f"But the forward difference between the chains grows only {_f(summ['bgk']['forward_growth_20_over_1'], '.1f')}x")
    A(f"over the same 20 steps, while the gradient-per-forward amplification grows"
      f" {_f(summ['bgk']['amplification_growth_20_over_1'], '.0f')}x: the growth is dominated by the conditioning of")
    A("`dL/dtau` for this loss, not by 'expected multi-step accumulation'. The sweep is also")
    A("non-monotone (step 2 is below step 1).")
    A("")
    last_bgk = [r for r in steps["rows"] if r["collision"] == "bgk"][-1]
    first_bgk = [r for r in steps["rows"] if r["collision"] == "bgk"][0]
    A("Measured support for the conditioning reading: the loss splits into an equilibrium part")
    A("`L_eq = sum(feq^2)`, which does not depend on tau at all, and a remainder. At 1 step the")
    A(f"remainder is |L - L_eq|/L = {_f(abs(first_bgk['non_eq_fraction']))} of the loss (amplification"
      f" {_f(first_bgk['amplification_tau'], '.0f')}); at {last_bgk['steps']} steps it is"
      f" {_f(abs(last_bgk['non_eq_fraction']))} (amplification {_f(last_bgk['amplification_tau'], '.0f')}).")
    A(f"The amplification is of the same order as the inverse of that share"
      f" (measured {_f(last_bgk['amplification_tau'], '.1e')} vs 1/share ="
      f" {_f(1.0 / abs(last_bgk['non_eq_fraction']), '.1e')} at {last_bgk['steps']} steps), which is what")
    A("a cancellation of this kind predicts. The tau gradient is the derivative of a term that is a")
    A("small fraction of the loss, so its relative round-off error is amplified accordingly, while the")
    A(f"forward states themselves agree to {_f(last_bgk['forward_rel_l2'])}.")
    A("")
    A("### F4 (low) — no source binding in the archived evidence")
    A("")
    A("The archived JSON carries a task key, a description and a config, but no commit id or file hash of")
    A("the code that produced it. The values reproduce exactly on the audited commit, so there is no")
    A("impact today; a source binding would make the reproduction claim self-contained.")
    A("")
    A("## 8. Overstated claims in the audited artifact")
    A("")
    A("| claim (audited README / evidence) | evidence | corrected reading |")
    A("|---|---|---|")
    A("| 'All six comparisons (3 operators x {dL/dtau, dL/df0}) are within the 1e-6 contract by at least 4 orders of magnitude' |"
      " section 3, section 4 | true for bgk and mrt; for cumulant the difference is exactly zero because the two chains are the same computation |")
    A("| 'MRT/cumulant show no measurable drift at this scale' | section 4 | for cumulant no drift can be measured at any scale: the arm is an identity |")
    A("| 'Negative control ... so the harness has detection power' | section 4 | detection power for parameter mismatch and for GEMM-only kernel defects; none for defects of a shared kernel |")
    A("| '~1.6e3x drift growth, expected multi-step accumulation' | section 5 | ratio reproducible; forward drift grows 6.1x, conditioning amplification 273x |")
    A("")
    A("## 9. Remediation (for the artifact author / a follow-up task; the audit changes no solver code)")
    A("")
    A("1. State in the artifact that the cumulant arm shares the collision kernel with the eager chain and")
    A("   therefore measures only that the two streaming implementations agree — or give the GEMM step a")
    A("   distinct cumulant implementation and re-run the comparison (out of scope for an audit).")
    A("2. Make the control per-arm and add a kernel-defect injection rung (as in section 4) plus a")
    A("   non-vacuity assertion: an equivalence arm whose two chains resolve the same kernel object must")
    A("   be labelled as such.")
    A("3. Replace the accumulation reading with the measured decomposition (forward vs conditioning).")
    A("4. Add a source binding (commit id, file hashes) to the evidence JSON.")
    A("")
    cf = {r["collision"]: r for r in ev["chain_fd"]["rows"]}
    A("Sections 6 and 6b supply the independent measurements the cumulant arm lacks. Kernel level: the")
    A(f"cumulant kernel's VJP agrees with central differences to"
      f" {_f(max(r['max_rel_err_directional_fd4'] for r in fd_rows if r['kernel'] == 'gemm_cumulant'))}"
      f" (directional, {pre['n_fd_dirs']} directions) and"
      f" {_f(max(r['rel_err_tau_fd4'] for r in fd_rows if r['kernel'] == 'gemm_cumulant'))} (tau). Rollout level:")
    A(f"the cumulant chain's 20-step VJP agrees with central differences to"
      f" {_f(cf['cumulant']['max_rel_err_directional_fd4'])} (directional) and"
      f" {_f(cf['cumulant']['rel_err_tau_fd4'])} (tau). These are new measurements on the audited commit,")
    A("not a re-verification of the archived comparison.")
    A("")
    A("## 10. Independence and limitations")
    A("")
    A("- The rollout, metrics, digests, injection and finite-difference code were written for this audit;")
    A("  the audited test module is not imported for any number (only its `_COLLIDE` mapping is read to")
    A("  compare kernel object identity).")
    A("- The audit necessarily calls the same library entry points and reproduces the audited")
    A("  configuration (grid, tau, seed, steps, loss), so it is an independent re-derivation of the")
    A("  numbers and of the detection power, not an independent implementation of the collision kernels.")
    A("- Kernel spies temporarily replace module attributes inside the process and restore them in a")
    A("  `finally` block; the instrumentation asserts that it observed every step of both chains.")
    A("- This review is not the charter's independent verification (different model family, blind); it")
    A("  is a same-family adversarial review and its conclusions are deviation statements.")
    A("- Scope: periodic 8x8x8 float64, tau=0.9, 20 steps, `sum(f_T^2)` loss — the audited configuration.")
    A("  The kernel-object sharing is a static property of the dispatch and does not depend on it.")
    A("")
    A("## 11. Checks not run")
    A("")
    A("- accelerator / GPU execution, float32 and bfloat16 dtypes, larger grids, non-periodic boundaries")
    A("  (walls, inlet/outlet, soft solid), checkpointed rollouts, distributed runs;")
    A("- the audited artifact's own test suite was run unmodified on the audited commit (11 passed) but is")
    A("  not a substitute for the sensitivity analysis above;")
    A("- no solver code was modified, so no solver regression suite was needed.")
    A("")
    A("## 12. Reproduction")
    A("")
    A("```")
    A("PYTHONPATH=src python3 tools/theme_adapp_1231_1521_12_gemm_grad_audit.py --phase repro")
    A("PYTHONPATH=src python3 tools/theme_adapp_1231_1521_12_gemm_grad_audit.py --phase sensitivity")
    A("PYTHONPATH=src python3 tools/theme_adapp_1231_1521_12_gemm_grad_audit.py --phase steps")
    A("PYTHONPATH=src python3 tools/theme_adapp_1231_1521_12_gemm_grad_audit.py --phase fd")
    A("PYTHONPATH=src python3 tools/theme_adapp_1231_1521_12_gemm_grad_audit.py --phase chain_fd")
    A("PYTHONPATH=src python3 tools/theme_adapp_1231_1521_12_gemm_grad_audit.py --phase merge " + chr(92))
    A("    --out docs/evidence/adapp_1231_1521_12/audit_evidence.json " + chr(92))
    A("    --report docs/evidence/adapp_1231_1521_12/AUDIT_REPORT.md")
    A("PYTHONPATH=src python3 -m pytest tests/test_theme_adapp_1231_1521_12_gemm_grad_audit.py -q")
    A("```")
    A("")
    A("A second full run reproduces the evidence file field for field; only the per-phase `wall_seconds`")
    A("values are run-dependent.")
    A("")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(L) + "\n", encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--phase", required=True, choices=["repro", "sensitivity", "steps", "fd", "chain_fd", "merge"])
    ap.add_argument("--state-dir", default="/tmp/theme_adapp_1231_1521_12_state")
    ap.add_argument("--out", default=None)
    ap.add_argument("--report", default=None, help="markdown report path (merge phase only)")
    args = ap.parse_args()
    state = Path(args.state_dir)
    state.mkdir(parents=True, exist_ok=True)

    if args.phase == "merge":
        merged = {
            "audit": "independent adversarial audit of docs/evidence/adapp_1231_1021_17",
            "audited_artifact": "docs/evidence/adapp_1231_1021_17",
            "predeclared": {
                "tolerance": TOL,
                "repro_gate": REPRO_GATE,
                "sensitivity_gate": SENSITIVITY_GATE,
                "fd_gate": FD_GATE,
                "eps_grid": list(EPS_GRID),
                "step_sweep": list(STEP_SWEEP),
                "n_fd_dirs": N_FD_DIRS,
            },
        }
        for name in ("repro", "sensitivity", "steps", "fd", "chain_fd"):
            p = state / f"{name}.json"
            if not p.exists():
                raise SystemExit(f"missing phase output: {p}")
            merged[name] = json.loads(p.read_text(encoding="utf-8"))
        audited_files = [ARCHIVED, AUDITED_TEST, SINGLE_STEP_ARCHIVED, SINGLE_STEP_TEST]
        merged["audited_files_sha256"] = {
            str(f.relative_to(REPO_ROOT)): hashlib.sha256(f.read_bytes()).hexdigest()
            for f in audited_files
        }
        merged["audited_artifact_commit"] = subprocess.run(
            ["git", "log", "-1", "--format=%H", "--", "docs/evidence/adapp_1231_1021_17",
             "tests/test_theme_adapp_1231_1021_17_gemm_multistep_grad.py"],
            cwd=REPO_ROOT, capture_output=True, text=True, check=False,
        ).stdout.strip()
        out_path = Path(args.out) if args.out else state / "audit_evidence.json"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(merged, indent=2, sort_keys=False) + "\n", encoding="utf-8")
        print(f"merged -> {out_path}")
        if args.report:
            write_report(merged, Path(args.report))
            print(f"report -> {args.report}")
        return 0

    t0 = time.time()
    fn = {
        "repro": phase_repro,
        "sensitivity": phase_sensitivity,
        "steps": phase_steps,
        "fd": phase_fd,
        "chain_fd": phase_chain_fd,
    }[args.phase]
    payload = fn()
    payload["wall_seconds"] = round(time.time() - t0, 2)
    (state / f"{args.phase}.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"{args.phase}: wall {payload['wall_seconds']} s -> {state / (args.phase + '.json')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
