"""Self-contained T07 mixed-precision stability evidence generator.

The bundle records raw per-step histories for four routes on two small
periodic shear-wave cases.  It deliberately reports energy increases and
worst-per-step errors instead of claiming monotonic decay or using a final
error as a worst-case bound.  ``--check`` validates evidence integrity and
run binding; it does not grant engineering acceptance.
"""

from __future__ import annotations

import argparse
import copy
import datetime as _dt
import hashlib
import json
import math
import sys
from pathlib import Path
from typing import Any

import torch

TASK_KEY = "theme-siteadapt-1230-1438-31"
SCHEMA_VERSION = 1
ROUTES = (
    "reference_fp64",
    "gemm_fp32",
    "mixed_bf16",
    "mixed_bf16_conservative",
)
CASES = (
    {"lattice": "D2Q9", "n": 32, "steps": 500, "tau": 0.8, "u0": 0.02},
    {"lattice": "D3Q19", "n": 16, "steps": 300, "tau": 0.8, "u0": 0.02},
)
BOUNDS = {
    "bf16_unit_roundoff": 2.0**-9,
    "single_step_op_rel_err": 2.0e-2,
    "conservative_amplitude_rel_diff_vs_fp32": 1.0e-2,
    "conservative_mass_drift_rel": 1.0e-6,
    "effective_viscosity_rel_tol": 0.10,
}
ENGINEERING_ACCEPTANCE = "not_evaluated_pending_independent_verification"
EXPECTED_COMMAND = (
    "PYTHONPATH=src python3 benchmarks/theme-siteadapt-1230-1438-31_"
    "t07_stability_evidence.py --out docs/evidence/theme-siteadapt-1230-1438-31/results.json"
)
SOURCE_FILES = (
    "src/tensorlbm/gemm_collision.py",
    "src/tensorlbm/d2q9.py",
    "src/tensorlbm/d3q19.py",
    "src/tensorlbm/solver.py",
    "src/tensorlbm/solver3d.py",
)


class EvidenceError(ValueError):
    """Raised when an evidence bundle is malformed or internally inconsistent."""


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fp:
        for block in iter(lambda: fp.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _sha256_tensor(t: torch.Tensor) -> str:
    raw = t.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()
    return hashlib.sha256(raw).hexdigest()


def _kernels(lattice: str):
    if lattice == "D2Q9":
        from tensorlbm.d2q9 import C, equilibrium, macroscopic
        from tensorlbm.solver import stream

        return C, equilibrium, macroscopic, stream, 2
    if lattice == "D3Q19":
        from tensorlbm.d3q19 import C, equilibrium3d, macroscopic3d
        from tensorlbm.solver3d import stream3d

        return C, equilibrium3d, macroscopic3d, stream3d, 3
    raise ValueError("unsupported lattice: %s" % lattice)


def _initial_state(lattice: str, n: int, u0: float) -> tuple[torch.Tensor, torch.Tensor]:
    _, equilibrium, _, _, d = _kernels(lattice)
    y = torch.arange(n, dtype=torch.float64)
    wave = torch.sin(2.0 * math.pi * y / n)[:, None].expand(n, n)
    if d == 3:
        wave = wave.unsqueeze(0).expand(n, n, n)
    rho = torch.ones_like(wave)
    zero = torch.zeros_like(wave)
    if d == 2:
        f0 = equilibrium(rho, u0 * wave, zero)
    else:
        f0 = equilibrium(rho, u0 * wave, zero, zero)
    return f0, wave


def _route_collision(route: str, f: torch.Tensor, tau: float, lattice: str) -> torch.Tensor:
    from tensorlbm.gemm_collision import (
        collide_bgk_gemm,
        collide_bgk_gemm_mixed,
        collide_bgk_gemm_mixed_conservative,
    )

    if route == "reference_fp64":
        return collide_bgk_gemm(f, tau, lattice=lattice)
    if route == "gemm_fp32":
        return collide_bgk_gemm(f, tau, lattice=lattice)
    if route == "mixed_bf16":
        return collide_bgk_gemm_mixed(f, tau, lattice=lattice)
    if route == "mixed_bf16_conservative":
        return collide_bgk_gemm_mixed_conservative(f, tau, lattice=lattice)
    raise ValueError("unknown route: %s" % route)


def _max_rel_error(got: torch.Tensor, ref: torch.Tensor) -> float:
    g = got.to(torch.float64)
    r = ref.to(torch.float64)
    denom = r.abs().max().clamp_min(1.0e-300)
    return float((g - r).abs().max() / denom)


def _metrics(
    f: torch.Tensor,
    c: torch.Tensor,
    macroscopic,
    wave: torch.Tensor,
) -> tuple[float, list[float], float, float, bool]:
    fd = f.to(torch.float64)
    cd = c.to(torch.float64)
    mass = float(fd.sum())
    momentum = [float(v) for v in (cd.T @ fd.reshape(fd.shape[0], -1)).sum(dim=1)]
    macro = macroscopic(fd)
    rho, ux = macro[0], macro[1]
    energy = float(0.5 * (rho * ux.square()).sum())
    amplitude = float((ux * wave.to(torch.float64)).sum() / wave.to(torch.float64).square().sum())
    finite = bool(torch.isfinite(fd).all())
    return mass, momentum, energy, amplitude, finite


def _summarize(history: list[dict[str, Any]], case: dict[str, Any], d: int) -> dict[str, Any]:
    first = history[0]
    last = history[-1]
    mass0 = first["mass"]
    mass_last = last["mass"]
    p0 = first["momentum"]
    p_last = last["momentum"]
    momentum_abs = [abs(p_last[i] - p0[i]) for i in range(d)]
    momentum_l2 = math.sqrt(sum((p_last[i] - p0[i]) ** 2 for i in range(d)))
    p0_l2 = math.sqrt(sum(v * v for v in p0))
    energies = [row["kinetic_energy"] for row in history]
    increases = [energies[i] - energies[i - 1] for i in range(1, len(energies))]
    positive = [v for v in increases if v > 1.0e-12]
    op_errors = [row["op_rel_err"] for row in history]
    state_errors = [row["state_rel_err"] for row in history]
    amp = last["amplitude"]
    u0 = case["u0"]
    steps = case["steps"]
    k = 2.0 * math.pi / case["n"]
    nu = (case["tau"] - 0.5) / 3.0
    analytic = u0 * math.exp(-nu * k * k * steps)
    nu_eff = -math.log(amp / u0) / (k * k * steps) if amp > 0.0 else None
    return {
        "finite_all": all(row["finite"] for row in history),
        "mass_drift_abs": abs(mass_last - mass0),
        "mass_drift_rel": abs(mass_last - mass0) / max(abs(mass0), 1.0e-300),
        "momentum_drift_abs_max": max(momentum_abs),
        "momentum_drift_rel_l2": momentum_l2 / max(p0_l2, 1.0e-300),
        "energy_increase_count": len(positive),
        "energy_max_increase": max(positive, default=0.0),
        "energy_max_ratio": max(energies) / max(abs(energies[0]), 1.0e-300),
        "op_rel_err_max": max(op_errors),
        "op_rel_err_final": op_errors[-1],
        "state_rel_err_max": max(state_errors),
        "state_rel_err_final": state_errors[-1],
        "amplitude_final": amp,
        "analytic_amplitude": analytic,
        "relative_amplitude_error": abs(amp - analytic) / max(abs(analytic), 1.0e-300),
        "effective_viscosity": nu_eff,
    }


def measure_case(case: dict[str, Any]) -> dict[str, Any]:
    lattice = case["lattice"]
    n = case["n"]
    steps = case["steps"]
    tau = case["tau"]
    c, _, macroscopic, stream, d = _kernels(lattice)
    f0, wave = _initial_state(lattice, n, case["u0"])
    states = {
        "reference_fp64": f0.clone(),
        "gemm_fp32": f0.to(torch.float32).clone(),
        "mixed_bf16": f0.to(torch.float32).clone(),
        "mixed_bf16_conservative": f0.to(torch.float32).clone(),
    }
    histories: dict[str, list[dict[str, Any]]] = {route: [] for route in ROUTES}
    for step in range(1, steps + 1):
        collided: dict[str, torch.Tensor] = {}
        op_errors: dict[str, float] = {}
        for route in ROUTES:
            f = states[route]
            collided[route] = _route_collision(route, f, tau, lattice)
            from tensorlbm.gemm_collision import collide_bgk_gemm

            ref_same_input = collide_bgk_gemm(f.to(torch.float64), tau, lattice=lattice)
            op_errors[route] = _max_rel_error(collided[route], ref_same_input)
        for route in ROUTES:
            states[route] = stream(collided[route])
        ref_state = states["reference_fp64"].to(torch.float64)
        for route in ROUTES:
            mass, momentum, energy, amplitude, finite = _metrics(
                states[route], c, macroscopic, wave
            )
            state_err = _max_rel_error(states[route], ref_state)
            histories[route].append(
                {
                    "step": step,
                    "mass": mass,
                    "momentum": momentum,
                    "kinetic_energy": energy,
                    "amplitude": amplitude,
                    "finite": finite,
                    "op_rel_err": op_errors[route],
                    "state_rel_err": state_err,
                }
            )
    routes_payload = {}
    for route in ROUTES:
        routes_payload[route] = {
            "dtype": "float64" if route == "reference_fp64" else "float32",
            "history": histories[route],
            "summary": _summarize(histories[route], case, d),
        }
    shape = list(f0.shape)
    return {
        "lattice": lattice,
        "n": n,
        "steps": steps,
        "tau": tau,
        "u0": case["u0"],
        "shape": shape,
        "initial_state_sha256": _sha256_tensor(f0),
        "routes": routes_payload,
    }


def _observations(cases: list[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {
        "energy_increase_count": {route: {} for route in ROUTES},
        "energy_max_increase": {route: {} for route in ROUTES},
        "conservative_momentum_drift_abs_max": {},
        "conservative_op_rel_err_max": {},
        "plain_amplitude_ratio": {},
    }
    for case in cases:
        lattice = case["lattice"]
        routes = case["routes"]
        for route in ROUTES:
            summary = routes[route]["summary"]
            out["energy_increase_count"][route][lattice] = summary["energy_increase_count"]
            out["energy_max_increase"][route][lattice] = summary["energy_max_increase"]
        out["conservative_momentum_drift_abs_max"][lattice] = routes[
            "mixed_bf16_conservative"
        ]["summary"]["momentum_drift_abs_max"]
        out["conservative_op_rel_err_max"][lattice] = routes["mixed_bf16_conservative"][
            "summary"
        ]["op_rel_err_max"]
        plain_amp = routes["mixed_bf16"]["summary"]["amplitude_final"]
        analytic = routes["mixed_bf16"]["summary"]["analytic_amplitude"]
        out["plain_amplitude_ratio"][lattice] = plain_amp / max(abs(analytic), 1.0e-300)
    return out


def build_payload() -> dict[str, Any]:
    torch.set_num_threads(1)
    cases = [measure_case(case) for case in CASES]
    root = _repo_root()
    source_hashes = {rel: _sha256_file(root / rel) for rel in SOURCE_FILES}
    return {
        "schema_version": SCHEMA_VERSION,
        "task_key": TASK_KEY,
        "measurement": "periodic_shear_wave_collision_streaming",
        "predeclared_bounds": dict(BOUNDS),
        "run_identity": {
            "command": EXPECTED_COMMAND,
            "python_version": sys.version.split()[0],
            "torch_version": torch.__version__,
            "threads": torch.get_num_threads(),
            "device": "cpu",
            "script_sha256": _sha256_file(Path(__file__).resolve()),
            "source_sha256": source_hashes,
        },
        "cases": cases,
        "observations": _observations(cases),
        "engineering_acceptance": ENGINEERING_ACCEPTANCE,
    }


def _exact_keys(obj: dict[str, Any], expected: set[str], where: str) -> None:
    actual = set(obj)
    if actual != expected:
        raise EvidenceError("%s keys mismatch: missing=%s extra=%s" % (
            where, sorted(expected - actual), sorted(actual - expected)
        ))


def _number(value: Any, where: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise EvidenceError("%s must be a number" % where)
    out = float(value)
    if not math.isfinite(out):
        raise EvidenceError("%s must be finite" % where)
    return out


def _close(actual: Any, expected: Any, where: str) -> None:
    a = _number(actual, where)
    e = _number(expected, where)
    if not math.isclose(a, e, rel_tol=1.0e-12, abs_tol=1.0e-15):
        raise EvidenceError("%s mismatch: got %.17g expected %.17g" % (where, a, e))


def _sha(value: Any, where: str) -> str:
    if not isinstance(value, str) or len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
        raise EvidenceError("%s must be a lowercase SHA-256 hex digest" % where)
    return value


def _validate_history(route: str, payload: dict[str, Any], case: dict[str, Any], d: int) -> None:
    where = "%s.%s" % (case["lattice"], route)
    _exact_keys(payload, {"dtype", "history", "summary"}, where)
    expected_dtype = "float64" if route == "reference_fp64" else "float32"
    if payload["dtype"] != expected_dtype:
        raise EvidenceError("%s dtype mismatch" % where)
    history = payload["history"]
    if not isinstance(history, list) or len(history) != case["steps"]:
        raise EvidenceError("%s history length mismatch" % where)
    for i, row in enumerate(history, 1):
        _exact_keys(row, {
            "step", "mass", "momentum", "kinetic_energy", "amplitude", "finite",
            "op_rel_err", "state_rel_err",
        }, "%s.history[%d]" % (where, i - 1))
        if row["step"] != i:
            raise EvidenceError("%s history step sequence mismatch at %d" % (where, i))
        if not isinstance(row["finite"], bool):
            raise EvidenceError("%s history finite flag must be boolean" % where)
        for key in ("mass", "kinetic_energy", "amplitude", "op_rel_err", "state_rel_err"):
            _number(row[key], "%s.history[%d].%s" % (where, i - 1, key))
        if not isinstance(row["momentum"], list) or len(row["momentum"]) != d:
            raise EvidenceError("%s history momentum dimension mismatch" % where)
        for j, value in enumerate(row["momentum"]):
            _number(value, "%s.history[%d].momentum[%d]" % (where, i - 1, j))
    expected = _summarize(history, case, d)
    summary = payload["summary"]
    _exact_keys(summary, set(expected), where + ".summary")
    for key, value in expected.items():
        if isinstance(value, bool):
            if summary[key] is not value:
                raise EvidenceError("%s.summary.%s mismatch" % (where, key))
        elif value is None:
            if summary[key] is not None:
                raise EvidenceError("%s.summary.%s mismatch" % (where, key))
        else:
            _close(summary[key], value, "%s.summary.%s" % (where, key))


def validate_payload(payload: Any, *, check_sources: bool = True) -> None:
    if not isinstance(payload, dict):
        raise EvidenceError("top-level payload must be an object")
    _exact_keys(payload, {
        "schema_version", "task_key", "measurement", "predeclared_bounds",
        "run_identity", "cases", "observations", "engineering_acceptance",
    }, "$")
    if payload["schema_version"] != SCHEMA_VERSION:
        raise EvidenceError("schema_version mismatch")
    if payload["task_key"] != TASK_KEY:
        raise EvidenceError("task_key mismatch")
    if payload["measurement"] != "periodic_shear_wave_collision_streaming":
        raise EvidenceError("measurement mismatch")
    if payload["engineering_acceptance"] != ENGINEERING_ACCEPTANCE:
        raise EvidenceError("engineering acceptance must remain not_evaluated")
    _exact_keys(payload["predeclared_bounds"], set(BOUNDS), "$.predeclared_bounds")
    for key, value in BOUNDS.items():
        _close(payload["predeclared_bounds"][key], value, "$.predeclared_bounds.%s" % key)

    run = payload["run_identity"]
    _exact_keys(run, {
        "command", "python_version", "torch_version", "threads", "device",
        "script_sha256", "source_sha256",
    }, "$.run_identity")
    if run["command"] != EXPECTED_COMMAND:
        raise EvidenceError("run command mismatch")
    if not isinstance(run["python_version"], str) or not run["python_version"]:
        raise EvidenceError("python_version missing")
    if not isinstance(run["torch_version"], str) or not run["torch_version"]:
        raise EvidenceError("torch_version missing")
    if isinstance(run["threads"], bool) or not isinstance(run["threads"], int) or run["threads"] < 1:
        raise EvidenceError("threads must be a positive integer")
    if run["device"] != "cpu":
        raise EvidenceError("device mismatch")
    script_hash = _sha(run["script_sha256"], "$.run_identity.script_sha256")
    if check_sources and script_hash != _sha256_file(Path(__file__).resolve()):
        raise EvidenceError("script source hash mismatch")
    source_hashes = run["source_sha256"]
    _exact_keys(source_hashes, set(SOURCE_FILES), "$.run_identity.source_sha256")
    root = _repo_root()
    for rel in SOURCE_FILES:
        digest = _sha(source_hashes[rel], "$.run_identity.source_sha256.%s" % rel)
        if check_sources and digest != _sha256_file(root / rel):
            raise EvidenceError("source hash mismatch: %s" % rel)

    cases = payload["cases"]
    if not isinstance(cases, list) or len(cases) != len(CASES):
        raise EvidenceError("case count mismatch")
    for got, expected in zip(cases, CASES):
        if not isinstance(got, dict):
            raise EvidenceError("case must be an object")
        _exact_keys(got, {
            "lattice", "n", "steps", "tau", "u0", "shape", "initial_state_sha256", "routes",
        }, "$.cases[%s]" % expected["lattice"])
        for key in ("lattice", "n", "steps"):
            if got[key] != expected[key]:
                raise EvidenceError("case %s mismatch" % key)
        _close(got["tau"], expected["tau"], "case tau")
        _close(got["u0"], expected["u0"], "case u0")
        d = 2 if got["lattice"] == "D2Q9" else 3
        q = 9 if d == 2 else 19
        expected_shape = [q] + ([got["n"]] * d)
        if got["shape"] != expected_shape:
            raise EvidenceError("case shape mismatch")
        initial_hash = _sha(got["initial_state_sha256"], "case initial_state_sha256")
        f0, _ = _initial_state(got["lattice"], got["n"], got["u0"])
        if initial_hash != _sha256_tensor(f0):
            raise EvidenceError("initial state hash mismatch")
        _exact_keys(got["routes"], set(ROUTES), "case routes")
        for route in ROUTES:
            _validate_history(route, got["routes"][route], got, d)

    expected_obs = _observations(cases)
    _exact_keys(payload["observations"], set(expected_obs), "$.observations")
    for key, values in expected_obs.items():
        actual_values = payload["observations"][key]
        _exact_keys(actual_values, set(values), "$.observations.%s" % key)
        if key in ("energy_increase_count", "energy_max_increase"):
            for route, by_lattice in values.items():
                _exact_keys(actual_values[route], set(by_lattice), "$.observations.%s.%s" % (key, route))
                for lattice, value in by_lattice.items():
                    _close(
                        actual_values[route][lattice], value,
                        "$.observations.%s.%s.%s" % (key, route, lattice),
                    )
        else:
            for lattice, value in values.items():
                _close(actual_values[lattice], value, "$.observations.%s.%s" % (key, lattice))


def _drop_run_identity(p: dict[str, Any]) -> None:
    p.pop("run_identity")


def _alter_source_hash(p: dict[str, Any]) -> None:
    key = SOURCE_FILES[0]
    p["run_identity"]["source_sha256"][key] = "0" * 64


def _alter_initial_hash(p: dict[str, Any]) -> None:
    p["cases"][0]["initial_state_sha256"] = "0" * 64


def _truncate_history(p: dict[str, Any]) -> None:
    p["cases"][0]["routes"]["reference_fp64"]["history"].pop()


def _reorder_steps(p: dict[str, Any]) -> None:
    h = p["cases"][0]["routes"]["reference_fp64"]["history"]
    h[0], h[1] = h[1], h[0]


def _alter_mass_summary(p: dict[str, Any]) -> None:
    p["cases"][0]["routes"]["reference_fp64"]["summary"]["mass_drift_rel"] += 1.0e-3


def _alter_energy_count(p: dict[str, Any]) -> None:
    p["observations"]["energy_increase_count"]["mixed_bf16"]["D2Q9"] += 1


def _hide_worst_error(p: dict[str, Any]) -> None:
    s = p["cases"][0]["routes"]["mixed_bf16_conservative"]["summary"]
    s["op_rel_err_max"] = s["op_rel_err_final"]


def _rename_route(p: dict[str, Any]) -> None:
    routes = p["cases"][0]["routes"]
    routes["mixed_bf16_typo"] = routes.pop("mixed_bf16")


def _alter_case_steps(p: dict[str, Any]) -> None:
    p["cases"][0]["steps"] += 1


def _claim_engineering_pass(p: dict[str, Any]) -> None:
    p["engineering_acceptance"] = "passed"


def _alter_bound(p: dict[str, Any]) -> None:
    p["predeclared_bounds"]["single_step_op_rel_err"] = 1.0


MUTATIONS = (
    ("drop_run_identity", _drop_run_identity),
    ("alter_source_hash", _alter_source_hash),
    ("alter_initial_state_hash", _alter_initial_hash),
    ("truncate_history", _truncate_history),
    ("reorder_steps", _reorder_steps),
    ("alter_mass_summary", _alter_mass_summary),
    ("alter_energy_increase_count", _alter_energy_count),
    ("hide_worst_per_step_error", _hide_worst_error),
    ("rename_route", _rename_route),
    ("alter_case_steps", _alter_case_steps),
    ("claim_engineering_pass", _claim_engineering_pass),
    ("widen_predeclared_bound", _alter_bound),
)


def run_mutations(payload: dict[str, Any]) -> dict[str, Any]:
    rows = []
    for name, mutator in MUTATIONS:
        broken = copy.deepcopy(payload)
        try:
            mutator(broken)
            validate_payload(broken, check_sources=True)
        except EvidenceError as exc:
            rows.append({"name": name, "caught": True, "error": str(exc)})
        except Exception as exc:  # a crash is not a clean rejection
            rows.append({"name": name, "caught": False, "crash": type(exc).__name__})
        else:
            rows.append({"name": name, "caught": False, "error": "mutation survived"})
    caught = sum(row["caught"] for row in rows)
    return {
        "total": len(rows),
        "caught": caught,
        "survived": len(rows) - caught,
        "crashes": sum("crash" in row for row in rows),
        "rows": rows,
    }


def _reject_constant(value: str) -> None:
    raise EvidenceError("non-finite JSON constant: %s" % value)


def _no_duplicate_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in pairs:
        if key in out:
            raise EvidenceError("duplicate JSON key: %s" % key)
        out[key] = value
    return out


def load_evidence(path: Path) -> dict[str, Any]:
    try:
        with path.open(encoding="utf-8") as fp:
            return json.load(fp, parse_constant=_reject_constant, object_pairs_hook=_no_duplicate_pairs)
    except EvidenceError:
        raise
    except Exception as exc:
        raise EvidenceError("cannot load evidence: %s" % type(exc).__name__) from exc


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--mutation-report", type=Path)
    parser.add_argument("--check", type=Path)
    args = parser.parse_args(argv)
    if args.check is not None:
        try:
            payload = load_evidence(args.check)
            validate_payload(payload, check_sources=True)
        except EvidenceError as exc:
            print(json.dumps({"status": "error", "error": str(exc)}, ensure_ascii=False))
            return 1
        print(json.dumps({"status": "ok", "engineering_acceptance": ENGINEERING_ACCEPTANCE}))
        return 0
    if args.out is None:
        parser.error("--out is required unless --check is used")
    payload = build_payload()
    validate_payload(payload, check_sources=True)
    write_json(args.out, payload)
    if args.mutation_report is not None:
        report = run_mutations(payload)
        write_json(args.mutation_report, report)
        if report["caught"] != report["total"] or report["crashes"]:
            print(json.dumps({"status": "error", "mutation_report": report}, ensure_ascii=False))
            return 1
    print(json.dumps({
        "status": "ok",
        "out": str(args.out),
        "cases": len(payload["cases"]),
        "routes": len(ROUTES),
        "engineering_acceptance": ENGINEERING_ACCEPTANCE,
    }, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
