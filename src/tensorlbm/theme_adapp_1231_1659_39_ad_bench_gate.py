"""Fail-closed CI regression gate for the T13 AD micro-benchmark result document.

Closes the two findings of the independent audit ``docs/theme-adapp-1231-1450-03``:

* F1 (blocking): the original gate (AD-vs-FD relative error only) is structurally
  blind to common-mode defects that hit the AD and FD paths identically (e.g. a
  drag-normalisation x2, the missing-``q*L^2`` defect class already seen in the
  SUBOFF production chain): ``rel_err`` is unchanged, the old gate says PASS.
* C3: the declared schema accepted unknown fields and negative timing values.

The gate is standalone: it judges a result *document* (the JSON written by
``examples/theme-adapp-1231-1231-59_ad_micro_bench.py``) without re-running the
benchmark and without importing it.  It never modifies the subject.

Checks (the verdict is PASS only if **all** pass):

* ``schema``        strict document validation: closed field set (unknown fields
                    rejected), exact types, finite values, non-negative timings,
                    ``verdict`` in {PASS, FAIL}, ``total_s == forward_s + backward_s``;
* ``case``          input metadata matches the pinned reference case;
* ``pinned_cd``     ``|cd - cd_ref| / |cd_ref| <= 1e-3``;
* ``pinned_ad_grad``/``pinned_fd_grad``  same relative tolerance on the gradients;
* ``ad_vs_fd``      recompute the error from both gradients, compare it with
                    the reported error, and require a passing verdict below ``1e-4``;
* ``wall_budget``   ``total_s <= 10.0`` s (the T13 spec).

Pinned reference = the committed result document
``docs/evidence/ad_micro_bench/theme-adapp-1231-1231-59_result.json``
(``cd=17.40521167298014``, ``ad_grad=-8.018154459817154``,
``fd_grad=-8.018166766342816``).  The tolerances were pre-declared before any
measurement of this gate; the audit's cross-run drift was 2.215e-13 relative, so
the 1e-3 tolerance carries a ~1e9 margin.  If a legitimate solver change moves the
pinned values, the reference must be re-pinned by an explicit, reviewed update of
:data:`PINNED` -- the gate must not be loosened to pass.

CLI::

    PYTHONPATH=src python -m tensorlbm.theme_adapp_1231_1659_39_ad_bench_gate RESULT.json [--out VERDICT.json]

Exit codes: 0 = PASS, 1 = FAIL, 2 = usage/IO error.
"""

from __future__ import annotations

import json
import math
import sys

GATE_ID = "theme_adapp_1231_1659_39_ad_bench_gate"
SCHEMA_VERSION = 1

#: Pinned absolute outputs of the committed T13 result (see module docstring).
PINNED = {
    "cd": 17.40521167298014,
    "ad_grad": -8.018154459817154,
    "fd_grad": -8.018166766342816,
}

#: Input contract for the committed T13 reference outputs.
PINNED_CASE = {
    "case": "ad_micro_bench",
    "L": 12.0,
    "n_steps": 10,
    "re": 1000.0,
    "u_in": 0.06,
    "rho0": 1.0,
    "dtype": "float64",
    "device": "cpu",
    "fd_h": 1e-3,
    "rel_err_max": 1e-4,
}

#: Pre-declared relative tolerance for the pinned checks.
PINNED_REL_TOL = 1e-3

#: Pre-declared AD-vs-FD threshold (the original gate's threshold, unchanged).
AD_VS_FD_MAX = 1e-4

#: Pre-declared wall-clock budget for the reported forward+backward time.
WALL_BUDGET_S = 10.0

#: The exact field set of a valid result document (closed: anything else is an error).
REQUIRED_FIELDS = frozenset(
    {
        "case",
        "L",
        "n_steps",
        "re",
        "u_in",
        "rho0",
        "dtype",
        "device",
        "fd_h",
        "rel_err_max",
        "forward_s",
        "backward_s",
        "total_s",
        "cd",
        "ad_grad",
        "fd_grad",
        "rel_err",
        "verdict",
    }
)

_NUMERIC_FIELDS = (
    "L",
    "re",
    "u_in",
    "rho0",
    "fd_h",
    "rel_err_max",
    "forward_s",
    "backward_s",
    "total_s",
    "cd",
    "ad_grad",
    "fd_grad",
    "rel_err",
)
_STRING_FIELDS = ("case", "dtype", "device", "verdict")


def _is_real_number(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def validate_result(doc) -> list:
    """Strict validation of a result document.  Returns a list of error strings
    (empty list = valid).  The field set is closed: unknown fields are errors."""
    errors: list = []
    if not isinstance(doc, dict):
        return ["document is not a JSON object"]
    for field in sorted(REQUIRED_FIELDS):
        if field not in doc:
            errors.append(f"missing required field: {field}")
    for field in sorted(set(doc) - REQUIRED_FIELDS):
        errors.append(f"unknown field: {field}")
    for field in _NUMERIC_FIELDS:
        if field in doc and not _is_real_number(doc[field]):
            errors.append(f"field {field} is not a finite real number")
    for field in _STRING_FIELDS:
        if field in doc and not isinstance(doc[field], str):
            errors.append(f"field {field} is not a string")
    if "n_steps" in doc and (
        not isinstance(doc["n_steps"], int) or isinstance(doc["n_steps"], bool)
    ):
        errors.append("field n_steps is not an integer")
    if isinstance(doc.get("n_steps"), int) and not isinstance(doc.get("n_steps"), bool):
        if doc["n_steps"] <= 0:
            errors.append("n_steps must be > 0")
    for field in ("forward_s", "backward_s", "total_s"):
        if _is_real_number(doc.get(field)) and doc[field] < 0.0:
            errors.append(f"{field} must be >= 0")
    for field in ("fd_h", "rel_err_max"):
        if _is_real_number(doc.get(field)) and doc[field] <= 0.0:
            errors.append(f"{field} must be > 0")
    if _is_real_number(doc.get("rel_err")) and doc["rel_err"] < 0.0:
        errors.append("rel_err must be >= 0")
    if isinstance(doc.get("verdict"), str) and doc["verdict"] not in ("PASS", "FAIL"):
        errors.append("verdict must be 'PASS' or 'FAIL'")
    if all(_is_real_number(doc.get(f)) for f in ("forward_s", "backward_s", "total_s")):
        total = doc["total_s"]
        parts = doc["forward_s"] + doc["backward_s"]
        if abs(total - parts) > 1e-9 * max(1.0, abs(total)):
            errors.append("total_s != forward_s + backward_s")
    return errors


def _pinned_check(name: str, value, ref: float) -> dict:
    if not _is_real_number(value):
        return {"ok": False, "value": value, "ref": ref, "rel_dev": None,
                "note": "value not a finite real number"}
    rel_dev = abs(value - ref) / abs(ref)
    return {"ok": rel_dev <= PINNED_REL_TOL, "value": value, "ref": ref,
            "rel_dev": rel_dev, "tol": PINNED_REL_TOL}


def gate(doc) -> dict:
    """Run all checks on a result document.  Fail-closed: any schema error or any
    failed check makes the verdict FAIL; numeric checks are not evaluated when the
    schema is invalid (their inputs are untrusted)."""
    schema_errors = validate_result(doc)
    checks = {"schema": {"ok": not schema_errors, "errors": schema_errors}}
    if schema_errors:
        for name in ("case", "pinned_cd", "pinned_ad_grad", "pinned_fd_grad", "ad_vs_fd", "wall_budget"):
            checks[name] = {"ok": False, "note": "not_evaluated: schema invalid"}
        return {"gate": GATE_ID, "schema_version": SCHEMA_VERSION, "checks": checks,
                "verdict": "FAIL"}
    mismatches = {
        key: {"observed": doc[key], "expected": ref}
        for key, ref in PINNED_CASE.items()
        if doc[key] != ref
    }
    checks["case"] = {"ok": not mismatches, "mismatches": mismatches}
    checks["pinned_cd"] = _pinned_check("cd", doc["cd"], PINNED["cd"])
    checks["pinned_ad_grad"] = _pinned_check("ad_grad", doc["ad_grad"], PINNED["ad_grad"])
    checks["pinned_fd_grad"] = _pinned_check("fd_grad", doc["fd_grad"], PINNED["fd_grad"])
    computed_error = abs(doc["ad_grad"] - doc["fd_grad"]) / max(abs(doc["ad_grad"]), 1e-30)
    consistent = math.isclose(doc["rel_err"], computed_error, rel_tol=1e-9, abs_tol=1e-12)
    checks["ad_vs_fd"] = {
        "ok": computed_error < AD_VS_FD_MAX and consistent and doc["verdict"] == "PASS",
        "rel_err": doc["rel_err"],
        "computed_rel_err": computed_error if math.isfinite(computed_error) else None,
        "reported_error_matches": consistent,
        "reported_verdict": doc["verdict"],
        "threshold": AD_VS_FD_MAX,
    }
    checks["wall_budget"] = {
        "ok": doc["total_s"] <= WALL_BUDGET_S,
        "total_s": doc["total_s"],
        "budget_s": WALL_BUDGET_S,
    }
    verdict = "PASS" if all(c["ok"] for c in checks.values()) else "FAIL"
    return {"gate": GATE_ID, "schema_version": SCHEMA_VERSION, "checks": checks,
            "verdict": verdict}


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] in ("-h", "--help"):
        print(f"usage: python -m {GATE_ID} RESULT.json [--out VERDICT.json]")
        return 0 if argv else 2
    path = argv[0]
    out = None
    if "--out" in argv:
        out = argv[argv.index("--out") + 1]
    try:
        with open(path, "r", encoding="utf-8") as fh:
            doc = json.load(fh)
    except (OSError, json.JSONDecodeError) as exc:
        print(f"error: cannot read result document: {type(exc).__name__}")
        return 2
    verdict = gate(doc)
    payload = json.dumps(verdict, indent=2)
    if out:
        with open(out, "w", encoding="utf-8") as fh:
            fh.write(payload + "\n")
    print(payload)
    return 0 if verdict["verdict"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
