#!/usr/bin/env python3
"""Fail-closed configuration-contract probe for the SUBOFF CPU/distributed fast paths.

The production fast paths (:class:`tensorlbm.suboff_fast_cpu.SuboffFastConfig` and
:class:`tensorlbm.suboff_fast_dist.SuboffFastDistConfig`) take the physical scalars that
define the run (``L``, ``re``, ``u_in``, ``eps``, ``rho0``), the step counts and the
placement/initialisation enums.  This probe feeds a predeclared matrix of invalid
configurations and records, for each one, whether construction raised a ``ValueError`` or
silently accepted the value.  It also checks that a configuration mutated after
construction is rejected by the driver before any shared memory is created, and it records
exact numerical fingerprints (``float.hex``) of valid configurations plus one tiny real
solver run so that a contract-only change can be shown to leave the numerics untouched.

Usage::

    PYTHONPATH=$PWD/src python3 tools/theme-siteadapt-1230-0303-09_config_contract_check.py \
        --out docs/theme-siteadapt-1230-0303-09_after.json
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


def _nan():
    return float("nan")


def _inf():
    return float("inf")


# (arm, name, kwargs-overrides, rationale) — the predeclared invalid matrix.
INVALID_CASES: list[tuple[str, str, dict, str]] = [
    ("cpu", "L_zero", {"L": 0.0}, "zero length divides the grid scale"),
    ("cpu", "L_negative", {"L": -20.0}, "negative length yields negative grid sizes"),
    ("cpu", "L_nan", {"L": _nan()}, "non-finite length"),
    ("cpu", "L_inf", {"L": _inf()}, "non-finite length"),
    ("cpu", "L_string", {"L": "20"}, "wrong type reaches float()/round()"),
    ("cpu", "L_bool", {"L": True}, "bool passes as an int without a type check"),
    ("cpu", "L_complex", {"L": 20 + 0j}, "complex is not a real scalar"),
    ("cpu", "L_subcell", {"L": 0.1}, "positive but rounds to a zero-cell axis"),
    ("cpu", "re_zero", {"re": 0.0}, "division by zero in tau"),
    ("cpu", "re_negative", {"re": -1000.0}, "negative viscosity tau < 0.5"),
    ("cpu", "re_nan", {"re": _nan()}, "non-finite tau"),
    ("cpu", "re_inf", {"re": _inf()}, "tau collapses to 0.5"),
    ("cpu", "u_in_zero", {"u_in": 0.0}, "degenerate zero-speed flow"),
    ("cpu", "u_in_negative", {"u_in": -0.06}, "reversed inflow and tau < 0.5"),
    ("cpu", "u_in_nan", {"u_in": _nan()}, "non-finite inflow"),
    ("cpu", "u_in_inf", {"u_in": _inf()}, "non-finite inflow"),
    ("cpu", "eps_zero", {"eps": 0.0}, "zero soft bandwidth divides the SDF ratio"),
    ("cpu", "eps_negative", {"eps": -0.5}, "negative bandwidth inverts the hull mask"),
    ("cpu", "eps_nan", {"eps": _nan()}, "non-finite soft weight"),
    ("cpu", "eps_inf", {"eps": _inf()}, "weight collapses to the constant 0.5"),
    ("cpu", "rho0_zero", {"rho0": 0.0}, "zero equilibrium density"),
    ("cpu", "rho0_negative", {"rho0": -1.0}, "negative equilibrium density"),
    ("cpu", "rho0_nan", {"rho0": _nan()}, "non-finite density"),
    ("cpu", "steps_negative", {"steps": -1}, "silent success with zero force rows"),
    ("cpu", "steps_float", {"steps": 1.5}, "non-integral step count reaches range()"),
    ("cpu", "steps_bool", {"steps": True}, "bool step count accepted as 1"),
    ("cpu", "warm_negative", {"warm": -1}, "negative warm-up silently skipped"),
    ("cpu", "warm_float", {"warm": 1.5}, "non-integral warm-up"),
    ("cpu", "log_every_zero", {"log_every": 0}, "deferred ZeroDivisionError in the worker"),
    ("cpu", "log_every_negative", {"log_every": -5}, "negative sampling period"),
    ("cpu", "P_zero", {"P": 0}, "no slabs allocated"),
    ("cpu", "P_bool", {"P": False}, "bool slab count"),
    ("cpu", "P_above_nz", {"P": 10_000}, "more slabs than z-planes"),
    ("cpu", "init_wrong_case", {"init": "Rest"}, "typo silently degrades to uniform"),
    ("cpu", "init_unknown", {"init": "typo"}, "unknown mode silently degrades to uniform"),
    ("cpu", "init_int", {"init": 1}, "wrong type for an enum field"),
    ("cpu", "stream_unknown", {"stream": "copy"}, "unknown stream mode fails only in the worker"),
    ("cpu", "pin_unknown", {"pin": "core"}, "unknown pin silently disables placement"),
    ("cpu", "threads_negative", {"threads": -1}, "deferred torch.set_num_threads failure"),
    ("cpu", "threads_bool", {"threads": True}, "bool thread count"),
    ("cpu", "mults_list", {"mults": []}, "non-dict geometry multipliers"),
    ("cpu", "mults_string", {"mults": "r_over_l"}, "non-dict geometry multipliers"),
    ("cpu", "tag_int", {"tag": 123}, "non-string tag in the result record"),
    ("cpu", "fx_file_path", {"fx_file": 5}, "non-string output path"),
    ("dist", "L_negative", {"L": -20.0}, "negative length in the distributed config"),
    ("dist", "eps_negative", {"eps": -0.5}, "inverted hull mask in the distributed config"),
    ("dist", "re_zero", {"re": 0.0}, "division by zero in the distributed tau"),
    ("dist", "u_in_nan", {"u_in": _nan()}, "non-finite inflow in the distributed config"),
    ("dist", "rho0_negative", {"rho0": -1.0}, "negative density in the distributed config"),
    ("dist", "warm_negative", {"warm": -2}, "negative warm-up in the distributed config"),
    ("dist", "log_every_zero", {"log_every": 0}, "zero log period in the distributed config"),
    ("dist", "init_unknown", {"init": "bogus"}, "unknown init in the distributed config"),
    ("dist", "pin_unknown", {"pin": "core"}, "unknown pin in the distributed config"),
    ("dist", "stream_unknown", {"stream": "roll2"}, "unknown stream in the distributed config"),
    ("dist", "threads_negative", {"threads": -3}, "negative thread count"),
    ("dist", "mults_tuple", {"mults": ()}, "non-dict multipliers"),
    ("dist", "n_nodes_zero", {"n_nodes": 0}, "zero nodes"),
    ("dist", "n_nodes_negative", {"n_nodes": -1}, "negative nodes"),
    ("dist", "p_local_zero", {"p_local": 0}, "zero workers per node"),
    ("dist", "p_local_negative", {"p_local": -2}, "negative workers per node"),
    ("dist", "node_negative", {"node": -1}, "negative node index"),
    ("dist", "node_out_of_range", {"node": 3}, "node index >= n_nodes"),
    ("dist", "nstrip_zero", {"nstrip": 0}, "zero communication strips"),
    ("dist", "nstrip_negative", {"nstrip": -4}, "negative communication strips"),
    ("dist", "halo_groups_zero", {"halo_groups": 0}, "zero halo groups"),
    ("dist", "mode_unknown", {"mode": "full"}, "unknown distributed mode"),
    ("dist", "overlap_string", {"overlap": "yes"}, "non-bool overlap flag"),
    ("dist", "local_rank_negative", {"local_rank": -1}, "negative local rank"),
    ("dist", "local_rank_out_of_range", {"local_rank": 2, "p_local": 2}, "local rank >= p_local"),
    ("dist", "master_port_negative", {"master_port": -1}, "negative port"),
    ("dist", "master_port_too_large", {"master_port": 70000}, "port above 65535"),
    ("dist", "balance_file_int", {"balance_file": 7}, "non-string balance file path"),
    ("dist", "master_addr_int", {"master_addr": 7}, "non-string master address"),
    ("dist", "P_above_nz", {"n_nodes": 1, "p_local": 10_000}, "more slabs than z-planes"),
]

VALID_CPU = [
    dict(L=4.0, steps=1, P=1, threads=1, pin="none", init="uniform", log_every=1, tag="v1"),
    dict(L=20.0, steps=2, P=2, threads=0, pin="numa", init="rest", warm=1, stream="roll", log_every=2),
    dict(L=60.0, steps=10, re=1000.0, u_in=0.06, eps=0.5, rho0=1.0, P=8, threads=7, pin="numa",
         init="rest", warm=4, log_every=100, max_wall=0.0, tag="v3"),
    dict(L=20.0, steps=3, warm=0, P=1, threads=1, pin="none", init="uniform",
         mults={"r_over_l": 0.0519}, max_wall=30.0, fx_file="", dump_final="", dump_w="", tag=""),
]

VALID_DIST = [
    dict(L=20.0, steps=2, n_nodes=1, p_local=2, node=0, threads=1, pin="none",
         init="uniform", nstrip=2, log_every=1),
    dict(L=20.0, steps=2, n_nodes=2, p_local=2, node=1, threads=2, pin="numa",
         init="rest", warm=1, nstrip=4, halo_groups=2, overlap=True, log_every=2),
    dict(L=20.0, steps=1, n_nodes=1, p_local=2, node=0, mode="fullnode", local_rank=1,
         threads=1, pin="none", init="uniform", nstrip=1, max_wall=0.0),
]

# Configurations mutated after construction: the driver must reject before shared memory.
MUTATIONS = [
    ("L", 0.0), ("re", 0.0), ("re", -1000.0), ("u_in", -0.06), ("eps", -0.5),
    ("rho0", -1.0), ("steps", -1), ("warm", -1), ("log_every", 0),
    ("P", 0), ("init", "typo"), ("stream", "copy"), ("pin", "core"), ("threads", -1),
    ("mults", []), ("max_wall", float("nan")), ("max_wall", -1.0), ("max_wall", True),
    ("tag", 5),
]


def _fingerprint(cfg) -> dict:
    grid = cfg.grid
    tau = getattr(cfg, "tau", None)
    return {
        "class": type(cfg).__name__,
        "tau_hex": None if tau is None else float(tau).hex(),
        "shape": list(cfg.shape),
        "grid": {"L_hex": float(grid.L).hex(), "nz": grid.nz, "ny": grid.ny, "nx": grid.nx,
                 "cx_hex": float(grid.cx).hex(), "cy_hex": float(grid.cy).hex(),
                 "cz_hex": float(grid.cz).hex()},
        "mults": sorted((str(k), float(v).hex()) for k, v in cfg.mults.items()),
        "max_wall_hex": float(cfg.max_wall).hex(),
        "P": int(getattr(cfg, "P", 0)),
    }


def _probe_invalid() -> dict:
    import tensorlbm.suboff_fast_cpu as cpu
    import tensorlbm.suboff_fast_dist as dist

    bases = {
        "cpu": dict(L=4.0, steps=1, P=1, threads=1, pin="none", init="uniform", log_every=1),
        "dist": dict(L=4.0, steps=1, n_nodes=1, p_local=1, node=0, threads=1, pin="none",
                     init="uniform", nstrip=2, log_every=1),
    }
    classes = {"cpu": cpu.SuboffFastConfig, "dist": dist.SuboffFastDistConfig}
    rows = []
    for arm, name, overrides, rationale in INVALID_CASES:
        kwargs = dict(bases[arm])
        kwargs.update(overrides)
        try:
            cfg = classes[arm](**kwargs)
        except BaseException as exc:  # noqa: BLE001 - the probe records every outcome
            rows.append({
                "arm": arm, "name": name, "rationale": rationale,
                "outcome": "raised", "raise_type": type(exc).__name__,
                "value_error": isinstance(exc, ValueError),
                "message": str(exc)[:180],
            })
        else:  # accepted
            rows.append({
                "arm": arm, "name": name, "rationale": rationale,
                "outcome": "accepted", "raise_type": None, "value_error": False,
                "message": "", "tau_hex": float(getattr(cfg, "tau", float("nan"))).hex(),
            })
    return rows


def _probe_mutations() -> dict:
    import tensorlbm.suboff_fast_cpu as cpu
    import tensorlbm.suboff_fast_dist as dist

    real_shm = cpu.shared_memory.SharedMemory
    real_ctx = cpu.multiprocessing.get_context
    rows = []

    def forbidden(*args, **kwargs):
        raise AssertionError("side effect before config validation")

    def run_cpu_check(label: str, mutate) -> dict:
        cfg = cpu.SuboffFastConfig(L=4.0, steps=1, P=1, threads=1, pin="none",
                                   init="uniform", log_every=1)
        mutate(cfg)
        cpu.shared_memory.SharedMemory = forbidden
        cpu.multiprocessing.get_context = forbidden
        try:
            cpu.run_suboff_fast(cfg)
        except BaseException as exc:  # noqa: BLE001
            return {"arm": "cpu", "name": label, "outcome": "raised",
                    "value_error": isinstance(exc, ValueError), "raise_type": type(exc).__name__,
                    "message": str(exc)[:160]}
        else:
            return {"arm": "cpu", "name": label, "outcome": "accepted", "value_error": False,
                    "raise_type": None, "message": ""}
        finally:
            cpu.shared_memory.SharedMemory = real_shm
            cpu.multiprocessing.get_context = real_ctx

    for field, value in MUTATIONS:
        rows.append(run_cpu_check(f"{field}={value!r}", lambda c, f=field, v=value: setattr(c, f, v)))

    # The distributed driver must reject a mutated config before creating shared memory too.
    import torch.distributed as torch_dist

    real_init_pg = torch_dist.init_process_group
    real_dist_ctx = dist.multiprocessing.get_context

    def forbidden_pg(*args, **kwargs):
        raise AssertionError("process group init before config validation")

    def run_dist_check(label: str, mutate) -> dict:
        cfg = dist.SuboffFastDistConfig(L=4.0, steps=1, n_nodes=1, p_local=1, node=0,
                                        threads=1, pin="none", init="uniform", nstrip=2,
                                        log_every=1)
        mutate(cfg)
        dist.shared_memory.SharedMemory = forbidden
        dist.multiprocessing.get_context = forbidden
        torch_dist.init_process_group = forbidden_pg
        try:
            dist.run_suboff_fast_dist(cfg, out_dir="/tmp/theme-siteadapt-1230-0303-09-probe")
        except BaseException as exc:  # noqa: BLE001
            return {"arm": "dist", "name": label, "outcome": "raised",
                    "value_error": isinstance(exc, ValueError), "raise_type": type(exc).__name__,
                    "message": str(exc)[:160]}
        else:
            return {"arm": "dist", "name": label, "outcome": "accepted", "value_error": False,
                    "raise_type": None, "message": ""}
        finally:
            dist.shared_memory.SharedMemory = real_shm
            dist.multiprocessing.get_context = real_dist_ctx
            torch_dist.init_process_group = real_init_pg

    for field, value in (("L", -20.0), ("eps", -0.5), ("steps", -1), ("init", "typo"),
                         ("n_nodes", 0), ("mode", "full"), ("max_wall", float("nan")),
                         ("max_wall", True)):
        rows.append(run_dist_check(f"dist.{field}={value!r}",
                                   lambda c, f=field, v=value: setattr(c, f, v)))
    return {"rows": rows}


def _probe_valid() -> dict:
    import tensorlbm.suboff_fast_cpu as cpu
    import tensorlbm.suboff_fast_dist as dist

    out = {"cpu": [], "dist": []}
    for idx, kwargs in enumerate(VALID_CPU):
        cfg = cpu.SuboffFastConfig(**kwargs)
        out["cpu"].append({"index": idx, "fingerprint": _fingerprint(cfg)})
    for idx, kwargs in enumerate(VALID_DIST):
        cfg = dist.SuboffFastDistConfig(**kwargs)
        out["dist"].append({"index": idx, "fingerprint": _fingerprint(cfg)})
    return out


def _probe_smoke() -> dict:
    """One tiny real CPU run and one rest-init run to pin the solver numerics."""
    import tensorlbm.suboff_fast_cpu as cpu

    records = {}
    for init in ("uniform", "rest"):
        cfg = cpu.SuboffFastConfig(L=4.0, steps=2, warm=0, P=1, threads=1, pin="none",
                                   init=init, log_every=1, tag=f"contract_{init}")
        rec = cpu.run_suboff_fast(cfg)
        records[init] = {
            "has_error": "error" in rec,
            "finite": rec.get("finite"),
            "fx_last": None if rec.get("fx_last") is None else float(rec["fx_last"]).hex(),
            "fx_mean_tail": None if rec.get("fx_mean_tail") is None else float(rec["fx_mean_tail"]).hex(),
            "steps": rec.get("steps"),
            "L": rec.get("L"),
            "grid": rec.get("grid"),
            "tau_hex": None if rec.get("tau") is None else float(rec["tau"]).hex(),
        }
    return records


def _summary(invalid: list[dict], mutations: list[dict], valid: dict, smoke: dict | None) -> dict:
    invalid_rejected_value = sum(1 for row in invalid if row["outcome"] == "raised" and row["value_error"])
    invalid_accepted = sum(1 for row in invalid if row["outcome"] == "accepted")
    mutation_rejected_value = sum(
        1 for row in mutations if row["outcome"] == "raised" and row["value_error"]
    )
    mutation_accepted = sum(1 for row in mutations if row["outcome"] == "accepted")
    valid_ok = all("fingerprint" in row for arm in valid.values() for row in arm)
    smoke_ok = True
    if smoke is not None:
        smoke_ok = all(
            (not rec["has_error"]) and rec["finite"] is True and rec["fx_mean_tail"] is not None
            for rec in smoke.values()
        )
    verdict_pass = (
        len(invalid) >= 30
        and invalid_accepted == 0
        and invalid_rejected_value == len(invalid)
        and mutation_accepted == 0
        and mutation_rejected_value == len(mutations)
        and valid_ok
        and (smoke is None or smoke_ok)
    )
    return {
        "invalid_total": len(invalid),
        "invalid_accepted": invalid_accepted,
        "invalid_rejected_value_error": invalid_rejected_value,
        "invalid_raised_other": len(invalid) - invalid_accepted - invalid_rejected_value,
        "mutation_total": len(mutations),
        "mutation_accepted": mutation_accepted,
        "mutation_rejected_value_error": mutation_rejected_value,
        "valid_ok": valid_ok,
        "smoke_ok": smoke_ok,
        "verdict_pass": verdict_pass,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default="")
    ap.add_argument("--smoke", action="store_true", help="also run the tiny L=4 CPU solver")
    ap.add_argument(
        "--check",
        action="store_true",
        help="one-shot gate: run all probes including the tiny solver and write the JSON",
    )
    a = ap.parse_args(argv)
    out_path = a.out
    if a.check:
        if not out_path:
            out_path = str(ROOT / "docs" / "theme-siteadapt-1230-0303-09-after.json")
        a.smoke = True

    invalid = _probe_invalid()
    mutations = _probe_mutations()["rows"]
    valid = _probe_valid()
    smoke = _probe_smoke() if a.smoke else None
    doc = {
        "schema": "tensorlbm.siteadapt.config-contract/1",
        "invalid": invalid,
        "mutations": {"rows": mutations},
        "valid": valid,
        "smoke": smoke,
        "summary": _summary(invalid, mutations, valid, smoke),
    }
    if out_path:
        Path(out_path).write_text(json.dumps(doc, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(doc["summary"], indent=2, sort_keys=True))
    print("VERDICT", "PASS" if doc["summary"]["verdict_pass"] else "FAIL")
    return 0 if doc["summary"]["verdict_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
