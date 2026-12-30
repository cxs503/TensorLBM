"""X238 — fail-closed contract of the SUBOFF fast-path drag normalisation.

The production fast path (``tensorlbm.suboff_fast_cpu``, shared with the distributed
``tensorlbm.suboff_fast_dist``) turns the raw probe force ``fx`` into a drag coefficient with
``drag_coefficient(fx, r_over_l, L, u_in, rho0)`` and reads ``r_over_l`` from the optional weight
sidecar ``<wfile>.json``.  Before this lane both entries were fail-open:

* ``drag_coefficient`` accepted non-finite / zero / negative / boolean / string arguments and
  returned ``nan``/``inf``, a *finite* coefficient with the wrong sign (``u_in = -0.06`` or
  ``r_over_l = -0.0583`` both give ``|Cd| = 79.93``), or leaked ``ZeroDivisionError`` /
  ``TypeError``;
* the sidecar loader ``float(json.load(...).get("r_over_l", "nan"))`` accepted a missing key
  (silently ``nan``), string ``"nan"``/``"inf"``, ``null``, booleans, zero/negative values and a
  non-object JSON root, and the SRES record carried no trace of where ``r_over_l`` came from.

This module holds (a) the legacy replicas used to produce the before-evidence, (b) the
predeclared invalid/valid case tables, (c) a one-shot ``--check`` harness that classifies both
implementations and writes a JSON record, and (d) helpers reused by the pytest module.

Run:  PYTHONPATH=$PWD/src python3 tools/suboff_accuracy/x238_drag_normalization_contract.py \
          --check --cli-smoke --out docs/suboff_accuracy/X238_drag_normalization_contract.json
"""

from __future__ import annotations

import argparse
import datetime
import json
import math
import os
import subprocess
import sys
import tempfile

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SRC = os.path.join(REPO, "src")

NAN = float("nan")
INF = float("inf")

# --------------------------------------------------------------------------- #
# legacy replicas (the pre-fix behaviour, kept verbatim for before-evidence)
# --------------------------------------------------------------------------- #
def legacy_drag_coefficient(fx, r_over_l, L, u_in, rho0=1.0):
    """Pre-fix body: no validation at all."""
    return fx / (0.5 * rho0 * u_in * u_in * math.pi * 2.0 * r_over_l * L * L)


def legacy_sidecar_r_over_l(path):
    """Pre-fix sidecar read: ``float(json.load(open(meta)).get("r_over_l", "nan"))``."""
    return float(json.load(open(path)).get("r_over_l", "nan"))


# --------------------------------------------------------------------------- #
# predeclared case tables
# --------------------------------------------------------------------------- #
#: 16 predeclared invalid normalisation inputs (name, args tuple for drag_coefficient).
INVALID_DRAG_CASES: list[tuple[str, tuple]] = [
    ("fx_nan", (NAN, 0.0583, 4.356, 0.06)),
    ("fx_pos_inf", (INF, 0.0583, 4.356, 0.06)),
    ("fx_neg_inf", (-INF, 0.0583, 4.356, 0.06)),
    ("fx_string", ("1.0", 0.0583, 4.356, 0.06)),
    ("fx_bool", (True, 0.0583, 4.356, 0.06)),
    ("r_over_l_nan", (1.0, NAN, 4.356, 0.06)),
    ("r_over_l_inf", (1.0, INF, 4.356, 0.06)),
    ("r_over_l_zero", (1.0, 0.0, 4.356, 0.06)),
    ("r_over_l_negative", (1.0, -0.0583, 4.356, 0.06)),
    ("r_over_l_bool", (1.0, True, 4.356, 0.06)),
    ("r_over_l_string", (1.0, "0.0583", 4.356, 0.06)),
    ("L_zero", (1.0, 0.0583, 0.0, 0.06)),
    ("L_negative", (1.0, 0.0583, -4.356, 0.06)),
    ("L_nan", (1.0, 0.0583, NAN, 0.06)),
    ("u_in_zero", (1.0, 0.0583, 4.356, 0.0)),
    ("u_in_negative", (1.0, 0.0583, 4.356, -0.06)),
]

#: 12 legal controls (mix of ints/floats, with and without rho0 override).
VALID_DRAG_CASES: list[tuple[str, tuple]] = [
    ("canonical", (1.0, 0.0583, 4.356, 0.06)),
    ("canonical_rho2", (1.0, 0.0583, 4.356, 0.06, 2.0)),
    ("negative_fx", (-1.0, 0.0583, 4.356, 0.06)),
    ("zero_fx", (0.0, 0.0583, 4.356, 0.06)),
    ("large_fx", (1.0e6, 0.0583, 4.356, 0.06)),
    ("small_fx", (1.0e-9, 0.0583, 4.356, 0.06)),
    ("integer_inputs", (1, 1, 1, 1)),
    ("lattice_units", (0.001, 0.0583, 20.0, 0.06)),
    ("rho_0p5", (3.0, 0.0583, 4.356, 0.06, 0.5)),
    ("numpy_like_float", (float(2.5), float(0.06), float(12.0), float(0.06))),
    ("tiny_u", (1.0, 0.0583, 4.356, 1.0e-3)),
    ("big_L", (7.5, 0.0583, 240.0, 0.06)),
]

#: 10 predeclared malformed sidecars: (name, writer) where writer(tmp_dir) -> path or raw text.
SIDECAR_MALFORMED = [
    "missing_key",
    "invalid_json",
    "list_root",
    "string_root",
    "nan_string",
    "null_value",
    "bool_value",
    "zero_value",
    "negative_value",
    "nonexistent_file",
]
SIDECAR_VALID = ["bare_r_over_l", "full_sidecar"]


def classify_legacy(fn, *args) -> tuple[str, object]:
    """Return ('returned', value) or ('raised', exception class name) for the legacy call."""
    try:
        return "returned", fn(*args)
    except BaseException as exc:  # noqa: BLE001 - the classification is the point
        return "raised", type(exc).__name__


def classify_new(fn, *args) -> tuple[str, object]:
    try:
        return "returned", fn(*args)
    except ValueError as exc:
        return "rejected", str(exc)
    except BaseException as exc:  # noqa: BLE001
        return "other_exception", type(exc).__name__


def _write_sidecar(directory: str, name: str) -> str:
    path = os.path.join(directory, name + ".json")
    if name == "nonexistent_file":
        return os.path.join(directory, "absent_sidecar.json")
    if name == "invalid_json":
        with open(path, "w", encoding="utf-8") as fh:
            fh.write("{r_over_l: 0.0583")
        return path
    docs = {
        "missing_key": {"L": 4.356, "eps": 0.5},
        "list_root": [0.0583],
        "string_root": "0.0583",
        "nan_string": {"r_over_l": "nan"},
        "null_value": {"r_over_l": None},
        "bool_value": {"r_over_l": True},
        "zero_value": {"r_over_l": 0.0},
        "negative_value": {"r_over_l": -0.0583},
    }
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(docs[name], fh)
    return path


def build_sidecar(path: str, name: str) -> str:
    path = os.path.join(path, name + ".json")
    doc = (
        {"r_over_l": 0.0583}
        if name == "bare_r_over_l"
        else {"r_over_l": 0.0583, "L": 4.356, "eps": 0.5}
    )
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(doc, fh)
    return path


def run_contract_checks() -> dict:
    """Classify the 16 invalid + 12 valid drag cases and the 10+2 sidecar cases on both impls."""
    if SRC not in sys.path:
        sys.path.insert(0, SRC)
    from tensorlbm.suboff_fast_cpu import _load_weight_sidecar, drag_coefficient

    drag_rows = []
    for name, args in INVALID_DRAG_CASES:
        status, value = classify_legacy(legacy_drag_coefficient, *args)
        legacy_accept = status == "returned"
        legacy_finite = legacy_accept and isinstance(value, (int, float)) and math.isfinite(value)
        new_status, new_value = classify_new(drag_coefficient, *args)
        drag_rows.append(
            {
                "name": name,
                "args": [repr(a) for a in args],
                "legacy_outcome": (
                    "returned_nonfinite"
                    if legacy_accept and not legacy_finite
                    else ("returned_finite" if legacy_accept else "raised_" + str(value))
                ),
                "legacy_returned": legacy_accept,
                "legacy_value": (repr(value) if legacy_accept else None),
                "new_status": new_status,
                "new_message": (new_value if new_status == "rejected" else None),
            }
        )

    valid_rows = []
    for name, args in VALID_DRAG_CASES:
        ref = legacy_drag_coefficient(*args)
        new_status, new_value = classify_new(drag_coefficient, *args)
        exact = new_status == "returned" and new_value == ref
        formula = args[0] / (
            0.5
            * (args[4] if len(args) > 4 else 1.0)
            * args[3]
            * args[3]
            * math.pi
            * 2.0
            * args[1]
            * args[2]
            * args[2]
        )
        valid_rows.append(
            {
                "name": name,
                "new_status": new_status,
                "legacy_value": repr(ref),
                "new_value": repr(new_value),
                "bitwise_equal_legacy": exact,
                "bitwise_equal_formula": new_status == "returned" and new_value == formula,
            }
        )

    sidecar_rows = []
    with tempfile.TemporaryDirectory() as tmp:
        for name in SIDECAR_MALFORMED:
            path = _write_sidecar(tmp, name)
            status, value = classify_legacy(legacy_sidecar_r_over_l, path)
            legacy_accept = status == "returned"
            new_status, new_value = classify_new(_load_weight_sidecar, path)
            sidecar_rows.append(
                {
                    "name": name,
                    "kind": "malformed",
                    "legacy_outcome": (
                        "returned_" + ("nan" if isinstance(value, float) and math.isnan(value)
                                       else repr(value))
                        if legacy_accept
                        else "raised_" + str(value)
                    ),
                    "legacy_returned": legacy_accept,
                    "new_status": new_status,
                    "new_value": repr(new_value) if new_status == "returned" else None,
                }
            )
        for name in SIDECAR_VALID:
            path = build_sidecar(tmp, name)
            status, value = classify_legacy(legacy_sidecar_r_over_l, path)
            new_status, new_value = classify_new(_load_weight_sidecar, path)
            sidecar_rows.append(
                {
                    "name": name,
                    "kind": "valid",
                    "legacy_outcome": "returned_" + repr(value) if status == "returned" else status,
                    "legacy_returned": status == "returned",
                    "new_status": new_status,
                    "new_value": repr(new_value) if new_status == "returned" else None,
                    "equal_to_legacy": new_status == "returned" and new_value == value,
                }
            )

    invalid = [r for r in drag_rows]
    n_invalid = len(invalid)
    n_legacy_accepted = sum(1 for r in invalid if r["legacy_returned"])
    n_new_rejected = sum(1 for r in invalid if r["new_status"] == "rejected")
    mal = [r for r in sidecar_rows if r["kind"] == "malformed"]
    val = [r for r in sidecar_rows if r["kind"] == "valid"]
    checks = {
        "drag_invalid_total": n_invalid,
        "drag_legacy_accepted": n_legacy_accepted,
        "drag_new_rejected": n_new_rejected,
        "drag_valid_total": len(valid_rows),
        "drag_valid_bitwise_equal": sum(1 for r in valid_rows if r["bitwise_equal_legacy"]),
        "drag_valid_formula_equal": sum(1 for r in valid_rows if r["bitwise_equal_formula"]),
        "sidecar_malformed_total": len(mal),
        "sidecar_legacy_accepted": sum(1 for r in mal if r["legacy_returned"]),
        "sidecar_new_rejected": sum(1 for r in mal if r["new_status"] == "rejected"),
        "sidecar_valid_total": len(val),
        "sidecar_valid_equal": sum(1 for r in val if r.get("equal_to_legacy")),
    }
    ok = (
        checks["drag_invalid_total"] == 16
        and checks["drag_new_rejected"] == 16
        and checks["drag_valid_bitwise_equal"] == 12
        and checks["drag_valid_formula_equal"] == 12
        and checks["sidecar_malformed_total"] == 10
        and checks["sidecar_new_rejected"] == 10
        and checks["sidecar_valid_equal"] == 2
        and checks["sidecar_legacy_accepted"] >= 1
        and checks["drag_legacy_accepted"] >= 1
    )
    return {
        "lane": "X238",
        "checks": checks,
        "contract_ok": ok,
        "drag_cases": drag_rows,
        "valid_drag_cases": valid_rows,
        "sidecar_cases": sidecar_rows,
        "created_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    }


def _make_ones_weight(L: float, path: str) -> tuple[int, int, int]:
    import numpy as np

    nz = ny = int(round(2.1 * L))
    nx = int(round(6.0 * L))
    np.save(path, np.ones((nz, ny, nx), dtype=np.float32))
    return nz, ny, nx


def run_cli_smoke(L: float = 12.0, steps: int = 1) -> dict:
    """End-to-end sidecar provenance through the production CLI (body-free ``w = 1`` weight)."""
    with tempfile.TemporaryDirectory() as tmp:
        wfile = os.path.join(tmp, "w_ones.npy")
        _make_ones_weight(L, wfile)
        env = dict(os.environ)
        env["PYTHONPATH"] = SRC + os.pathsep + env.get("PYTHONPATH", "")

        def run(extra: list[str]) -> dict:
            cmd = [
                sys.executable,
                "-m",
                "tensorlbm.suboff_fast_cpu",
                "--L",
                str(L),
                "--steps",
                str(steps),
                "--P",
                "1",
                "--threads",
                "1",
                "--pin",
                "none",
                "--wfile",
                wfile,
                "--tag",
                "x238",
            ] + extra
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=300, env=env)
            rec, sres = None, None
            for line in proc.stdout.splitlines():
                if line.startswith("SRES "):
                    sres = line[5:]
                    rec = json.loads(sres)
            return {"rc": proc.returncode, "sres": rec, "stderr_tail": proc.stderr[-300:]}

        sidecar = os.path.join(tmp, "w_ones.json")
        out = {}
        with open(sidecar, "w", encoding="utf-8") as fh:
            json.dump({"r_over_l": 0.0583}, fh)
        r_side = run([])
        out["sidecar"] = {
            "rc": r_side["rc"],
            "r_over_l": (r_side["sres"] or {}).get("r_over_l"),
            "r_over_l_source": (r_side["sres"] or {}).get("r_over_l_source"),
            "drag_normalization_ready": (r_side["sres"] or {}).get("drag_normalization_ready"),
            "finite": (r_side["sres"] or {}).get("finite"),
        }
        os.remove(sidecar)
        r_none = run([])
        out["no_sidecar"] = {
            "rc": r_none["rc"],
            "r_over_l": repr((r_none["sres"] or {}).get("r_over_l")),
            "r_over_l_source": (r_none["sres"] or {}).get("r_over_l_source"),
            "drag_normalization_ready": (r_none["sres"] or {}).get("drag_normalization_ready"),
        }
        with open(sidecar, "w", encoding="utf-8") as fh:
            json.dump({"r_over_l": "nan"}, fh)
        r_bad = run([])
        out["bad_sidecar"] = {
            "rc": r_bad["rc"],
            "sres_seen": r_bad["sres"] is not None,
            "rejected_sidecar": "weight sidecar" in r_bad["stderr_tail"]
            or "r_over_l" in r_bad["stderr_tail"],
        }
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--check", action="store_true", help="run the full contract check")
    ap.add_argument("--cli-smoke", action="store_true", help="also run the CLI sidecar provenance")
    ap.add_argument("--out", default="", help="write the JSON record here")
    a = ap.parse_args(argv)
    doc = run_contract_checks()
    if a.cli_smoke:
        doc["cli_smoke"] = run_cli_smoke()
        doc["L"] = 12.0
    if a.out:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        with open(a.out, "w", encoding="utf-8") as fh:
            json.dump(doc, fh, indent=1, ensure_ascii=False)
    print(json.dumps(doc["checks"], ensure_ascii=False))
    ok = doc["contract_ok"]
    if "cli_smoke" in doc:
        cs = doc["cli_smoke"]
        cli_ok = (
            cs["sidecar"]["rc"] == 0
            and cs["sidecar"]["r_over_l_source"] == "sidecar"
            and cs["sidecar"]["drag_normalization_ready"] is True
            and abs(cs["sidecar"]["r_over_l"] - 0.0583) < 1e-12
            and cs["no_sidecar"]["rc"] == 0
            and cs["no_sidecar"]["r_over_l_source"] == "none"
            and cs["no_sidecar"]["drag_normalization_ready"] is False
            and cs["bad_sidecar"]["rc"] != 0
            and cs["bad_sidecar"]["rejected_sidecar"] is True
        )
        print(json.dumps({"cli_ok": cli_ok, "cli_smoke": cs}, ensure_ascii=False))
        ok = ok and cli_ok
    if not a.check:
        return 0
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
