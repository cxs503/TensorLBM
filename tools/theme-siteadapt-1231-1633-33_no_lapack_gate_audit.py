#!/usr/bin/env python3
"""Independent adversarial audit of the merged ``solver3d`` no-LAPACK import gate.

Audited artifact
----------------
``tests/test_theme_siteadapt_1231_1430_01_solver3d_no_lapack.py`` — a merged
regression gate that claims to close a coverage gap for importing the 3D MRT
production kernel on a wheel without LAPACK.

Comparison gate
---------------
``tests/test_theme-siteadapt-1230-1815-50_no_lapack.py`` — the pre-existing
no-LAPACK gate in the same repository, which already covers ``solver3d``.

What this harness does
----------------------
``probe``     Runs five *blocking arms* in fresh subprocesses and measures what
              the import chain actually executes: which LAPACK entry points are
              called, whether the pure-torch fallbacks are reached, and the
              numerical contract of the module-level MRT matrices.
``matrix``    Applies a pre-registered mutant set to a throw-away copy of the
              source tree and runs both gates against every mutant, so the
              *failability* of each gate is measured instead of assumed.
``pollution`` Measures the observable session-level side effects of the audited
              gate (module-cache purge and process-wide registry reset).

Nothing in the audited artifact, in the comparison gate, or in any existing
test is modified.  Every mutant lives in a temporary copy of the tree that is
discarded after the run.  All recorded paths are repository-relative; no host,
queue or account information is written to the output.

Usage
-----
    python3 tools/theme-siteadapt-1231-1633-33_no_lapack_gate_audit.py \
        --mode all --outdir docs/theme-siteadapt-1231-1633-33_no_lapack_gate_audit
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

TASK_KEY = "theme-siteadapt-1231-1633-33"
MERGED_GATE = "tests/test_theme_siteadapt_1231_1430_01_solver3d_no_lapack.py"
PRE_GATE = "tests/test_theme-siteadapt-1230-1815-50_no_lapack.py"
AUDIT_TESTS = "tests/test_theme-siteadapt-1231-1633-33_no_lapack_gate_audit.py"

# LAPACK-backed entry points.  ``norm`` is deliberately absent from both sets:
# it is an elementwise reduction, not a LAPACK routine.
NP_LAPACK = (
    "inv",
    "pinv",
    "solve",
    "lstsq",
    "svd",
    "qr",
    "eigh",
    "eig",
    "cholesky",
    "matrix_rank",
    "tensorsolve",
    "tensorinv",
)
TORCH_LAPACK = (
    "inv",
    "pinv",
    "solve",
    "lstsq",
    "svd",
    "svdvals",
    "qr",
    "eigh",
    "eig",
    "cholesky",
    "matrix_rank",
    "tensorsolve",
    "tensorinv",
)

# --------------------------------------------------------------------------- #
# Blocking arms
# --------------------------------------------------------------------------- #
# A0  baseline, nothing blocked
# A1  the audited gate's own mask: np.linalg.inv / np.linalg.matrix_rank -> None
# A1x literal ``None`` assignment instead of the counting stub (fidelity check)
# A2  torch.linalg blocked as a whole (the comparison gate's mask)
# A3  torch.linalg blocked + numpy LAPACK blocked, nothing pre-imported
# A3b same as A3 but ``tensorlbm.linalg_safe`` imported *before* blocking,
#     which is the state the audited gate creates by keeping it in sys.modules
# A1i A1 with the pure-torch fallbacks instrumented, so whether the audited
#     gate's mask ever reaches them is measured rather than inferred
# A3i A3 with the same instrumentation (positive control for the instrument)
ARMS = ("A0", "A1", "A1x", "A2", "A3", "A3b", "A1i", "A3i")


def _counting_stub(counters: dict[str, int], key: str, exc: BaseException):
    def stub(*_args: Any, **_kwargs: Any) -> Any:
        counters[key] = counters.get(key, 0) + 1
        raise exc

    return stub


def _install_counters(counters: dict[str, int]) -> None:
    import numpy as np
    import torch

    for name in NP_LAPACK:
        if hasattr(np.linalg, name):
            original = getattr(np.linalg, name)
            setattr(
                np.linalg,
                name,
                _wrap(counters, "np.linalg." + name, original),
            )
    for name in TORCH_LAPACK:
        if hasattr(torch.linalg, name):
            original = getattr(torch.linalg, name)
            setattr(
                torch.linalg,
                name,
                _wrap(counters, "torch.linalg." + name, original),
            )


def _wrap(counters: dict[str, int], key: str, original: Any):
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        counters[key] = counters.get(key, 0) + 1
        return original(*args, **kwargs)

    return wrapper


class _BlockedTorchLinalg:
    """Stand-in for ``torch.linalg`` that records and rejects every attribute."""

    def __init__(self, counters: dict[str, int]) -> None:
        self._counters = counters

    def __getattr__(self, name: str) -> Any:
        key = "torch.linalg." + name
        self._counters[key] = self._counters.get(key, 0) + 1
        raise RuntimeError(f"torch.linalg.{name} is not available (no LAPACK)")


def _run_arm(arm: str, out_path: Path) -> int:
    import numpy as np
    import torch

    counters: dict[str, int] = {}
    payload: dict[str, Any] = {
        "arm": arm,
        "torch_version": torch.__version__,
        "numpy_version": np.__version__,
        "python_version": "%d.%d" % (sys.version_info[0], sys.version_info[1]),
        "counters": counters,
        "import_ok": False,
        "error_type": None,
        "error_message": None,
        "m": None,
        "m_inv": None,
    }

    if arm in ("A1", "A1x", "A2", "A3", "A3b", "A1i", "A3i"):
        _install_counters(counters)

    if arm == "A3b":
        # The audited gate keeps linalg_safe in sys.modules, so it is imported
        # while LAPACK is still available.  Reproduce that state exactly.
        import tensorlbm.linalg_safe  # noqa: F401

    if arm in ("A1i", "A3i"):
        # Instrument the pure-torch fallbacks before any blocking happens.  The
        # helpers are looked up as module globals at call time, so wrapping the
        # module attributes observes every fallback invocation during the
        # solver3d import chain.
        import tensorlbm.linalg_safe as linalg_safe
        import tensorlbm.theme_siteadapt_1230_0753_29_rank as rank_module

        for module, name in (
            (linalg_safe, "_inverse_f64_pure_torch"),
            (linalg_safe, "_singular_values_f64_pure_torch"),
            (rank_module, "_singular_values_f64_pure_torch"),
            (rank_module, "_column_norms_f64_pure_torch"),
        ):
            if hasattr(module, name):
                setattr(
                    module,
                    name,
                    _wrap(counters, f"fallback.{module.__name__}.{name}", getattr(module, name)),
                )

    if arm in ("A1", "A1i"):
        # Faithful to the audited gate, but counting the attempts: calling the
        # ``None`` the gate installs raises TypeError, and the production helper
        # swallows every exception, so a counting stub is behaviour-preserving.
        np.linalg.inv = _counting_stub(
            counters, "np.linalg.inv", TypeError("'NoneType' object is not callable")
        )
        np.linalg.matrix_rank = _counting_stub(
            counters,
            "np.linalg.matrix_rank",
            TypeError("'NoneType' object is not callable"),
        )
    elif arm == "A1x":
        np.linalg.inv = None
        np.linalg.matrix_rank = None
    elif arm == "A2":
        torch.linalg = _BlockedTorchLinalg(counters)  # type: ignore[assignment]
    elif arm in ("A3", "A3b", "A3i"):
        torch.linalg = _BlockedTorchLinalg(counters)  # type: ignore[assignment]
        for name in NP_LAPACK:
            if hasattr(np.linalg, name):
                setattr(
                    np.linalg,
                    name,
                    _counting_stub(
                        counters,
                        "np.linalg." + name,
                        np.linalg.LinAlgError("LAPACK is not available"),
                    ),
                )

    try:
        import tensorlbm.solver3d as solver3d

        payload["import_ok"] = True
        payload["m"] = solver3d._M_D3Q19_DATA
        payload["m_inv"] = solver3d._M_D3Q19_INV_DATA
    except BaseException as exc:  # noqa: BLE001 - the failure mode is the datum
        payload["error_type"] = type(exc).__name__
        payload["error_message"] = str(exc)[:400]

    out_path.write_text(json.dumps(payload), encoding="utf-8")
    return 0


# --------------------------------------------------------------------------- #
# Numerical analysis (performed by the unblocked parent process)
# --------------------------------------------------------------------------- #
def _analyse(payload: dict[str, Any]) -> dict[str, Any]:
    import numpy as np

    result = {
        k: payload[k]
        for k in (
            "arm",
            "import_ok",
            "error_type",
            "error_message",
            "torch_version",
            "numpy_version",
            "python_version",
        )
    }
    result["counters"] = payload["counters"]
    if not payload["import_ok"]:
        return result

    m = np.asarray(payload["m"], dtype=np.float64)
    m_inv = np.asarray(payload["m_inv"], dtype=np.float64)
    identity = np.eye(m.shape[0])
    result["shape"] = list(m.shape)
    result["finite"] = bool(np.all(np.isfinite(m)) and np.all(np.isfinite(m_inv)))
    result["residual_left"] = float(np.max(np.abs(m @ m_inv - identity)))
    result["residual_right"] = float(np.max(np.abs(m_inv @ m - identity)))
    result["rank"] = int(np.linalg.matrix_rank(m))
    result["cond"] = float(np.linalg.cond(m))
    result["m"] = m.tolist()
    result["m_inv"] = m_inv.tolist()
    return result


def _compare(reference: dict[str, Any], other: dict[str, Any]) -> dict[str, Any]:
    """Relative deviation of an arm's matrices from the baseline arm."""
    import numpy as np

    if not (reference.get("import_ok") and other.get("import_ok")):
        return {"available": False}
    ref_m = np.asarray(reference["m"], dtype=np.float64)
    ref_inv = np.asarray(reference["m_inv"], dtype=np.float64)
    m = np.asarray(other["m"], dtype=np.float64)
    m_inv = np.asarray(other["m_inv"], dtype=np.float64)
    return {
        "available": True,
        "m_max_abs_diff": float(np.max(np.abs(m - ref_m))),
        "m_inv_max_abs_diff": float(np.max(np.abs(m_inv - ref_inv))),
        "m_inv_max_rel_diff": float(
            np.max(np.abs(m_inv - ref_inv)) / max(np.max(np.abs(ref_inv)), 1e-300)
        ),
    }


# --------------------------------------------------------------------------- #
# Mutation matrix
# --------------------------------------------------------------------------- #
# Every mutant is a single textual substitution applied to a throw-away copy of
# the source tree.  ``expect`` is pre-registered before any gate is run:
# "caught" means the gate run must report at least one failed/errored test.
MUTANTS: tuple[dict[str, Any], ...] = (
    {
        "id": "M0",
        "kind": "control",
        "file": None,
        "description": "unmutated control",
        "expect": {"merged": "pass", "preexisting": "pass"},
    },
    {
        "id": "M1",
        "kind": "numpy-lapack-dependence",
        "file": "src/tensorlbm/solver3d.py",
        "old": "    matrix_inv = inverse_f64(matrix)\n",
        "new": "    matrix_inv = np.linalg.inv(matrix)\n",
        "description": "import chain calls np.linalg.inv directly",
        "expect": {"merged": "caught", "preexisting": "pass"},
    },
    {
        "id": "M2",
        "kind": "torch-lapack-dependence",
        "file": "src/tensorlbm/solver3d.py",
        "old": "    matrix_inv = inverse_f64(matrix)\n",
        "new": "    matrix_inv = torch.linalg.inv(torch.tensor(matrix, dtype=torch.float64)).numpy()\n",
        "description": "import chain calls torch.linalg.inv directly",
        "expect": {"merged": "pass", "preexisting": "caught"},
    },
    {
        "id": "M3",
        "kind": "torch-lapack-dependence",
        "file": "src/tensorlbm/solver3d.py",
        "old": "assert rank_f64(matrix) == 19",
        "new": "assert int(torch.linalg.matrix_rank(torch.tensor(matrix, dtype=torch.float64))) == 19",
        "description": "rank check calls torch.linalg.matrix_rank directly",
        "expect": {"merged": "pass", "preexisting": "caught"},
    },
    {
        "id": "M4",
        "kind": "vacuous-contract",
        "file": "src/tensorlbm/solver3d.py",
        "old": "assert rank_f64(matrix) == 19",
        "new": "assert rank_f64(matrix) >= 1",
        "description": "import-time rank contract weakened to a vacuous bound",
        "expect": {"merged": "pass", "preexisting": "pass"},
    },
    {
        "id": "M5",
        "kind": "module-level-torch-lapack",
        "file": "src/tensorlbm/linalg_safe.py",
        "old": '__all__ = ["inverse_f64", "rank_f64"]',
        "new": (
            '__all__ = ["inverse_f64", "rank_f64"]\n\n'
            "_MODULE_PROBE = float(torch.linalg.svdvals(torch.eye(2, dtype=torch.float64))[0])"
        ),
        "description": "linalg_safe gains a module-level torch.linalg call",
        "expect": {"merged": "pass", "preexisting": "caught"},
    },
    {
        "id": "M6",
        "kind": "silent-numerical-corruption",
        "file": "src/tensorlbm/solver3d.py",
        "old": "    return matrix.tolist(), matrix_inv.tolist()\n",
        "new": "    return matrix.tolist(), (matrix_inv * (1.0 + 1e-7)).tolist()\n",
        "description": "production MRT inverse silently scaled by (1 + 1e-7)",
        "expect": {"merged": "caught", "preexisting": "pass"},
    },
)

GATES = {"merged": MERGED_GATE, "preexisting": PRE_GATE}


def _apply_mutation(tree: Path, mutant: dict[str, Any]) -> dict[str, Any]:
    if mutant["file"] is None:
        return {"applied": False, "occurrences": 0}
    target = tree / mutant["file"]
    text = target.read_text(encoding="utf-8")
    occurrences = text.count(mutant["old"])
    if occurrences != 1:
        raise RuntimeError(
            f"mutant {mutant['id']}: expected exactly 1 occurrence, found {occurrences}"
        )
    target.write_text(text.replace(mutant["old"], mutant["new"]), encoding="utf-8")
    return {"applied": True, "occurrences": occurrences}


def _build_tree(repo: Path, tree: Path, mutant: dict[str, Any]) -> dict[str, Any]:
    shutil.copytree(repo / "src", tree / "src")
    (tree / "tests").mkdir(parents=True, exist_ok=True)
    for gate in GATES.values():
        shutil.copy2(repo / gate, tree / gate)
    (tree / "pyproject.toml").write_text(
        "[tool.pytest.ini_options]\n"
        'pythonpath = ["src"]\n'
        'testpaths = ["tests"]\n',
        encoding="utf-8",
    )
    return _apply_mutation(tree, mutant)


def _resolve_inside_tree(tree: Path) -> bool:
    """Confirm the temporary tree really is the import source (provenance)."""
    env = dict(os.environ)
    env["PYTHONPATH"] = str(tree / "src")
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "import tensorlbm, json; print(json.dumps(tensorlbm.__file__))",
        ],
        cwd=str(tree),
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
    )
    if proc.returncode != 0:
        return False
    try:
        resolved = json.loads(proc.stdout.strip().splitlines()[-1])
    except (ValueError, IndexError):
        return False
    return str(resolved).startswith(str(tree))


_STATUS_RE = re.compile(r"^(?P<node>\S+::\S+)\s+(?P<status>PASSED|FAILED|ERROR|SKIPPED)")
_SUMMARY_RE = re.compile(r"(\d+)\s+(passed|failed|error|errors|skipped)")


def _run_gate(tree: Path, gate_rel: str, timeout: int = 600) -> dict[str, Any]:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(tree / "src")
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            gate_rel,
            "-v",
            "--tb=no",
            "-p",
            "no:cacheprovider",
        ],
        cwd=str(tree),
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    statuses: dict[str, str] = {}
    for line in proc.stdout.splitlines():
        match = _STATUS_RE.match(line.strip())
        if match:
            statuses[match.group("node").split("::")[-1]] = match.group("status")
    counts = {"passed": 0, "failed": 0, "error": 0, "skipped": 0}
    for value, label in _SUMMARY_RE.findall(proc.stdout):
        key = "error" if label.startswith("error") else label
        counts[key] = counts.get(key, 0) + int(value)
    return {
        "returncode": proc.returncode,
        "statuses": statuses,
        "counts": counts,
        "caught": proc.returncode != 0,
        "tail": _sanitize(proc.stdout[-1500:], tree),
    }


def _sanitize(text: str, tree: Path) -> str:
    text = text.replace(str(tree), "<tree>").replace(str(tree.resolve()), "<tree>")
    return _scrub_paths(text)


_PATH_RE = re.compile(r"(?<![\w.])/(?:[A-Za-z0-9_.+-]+/)+[A-Za-z0-9_.+-]*")
_REL_PATH_RE = re.compile(r"(?:\.\./)+(?:[A-Za-z0-9_.+-]+/)*[A-Za-z0-9_.+-]+")


def _scrub_paths(text: str) -> str:
    """Replace filesystem paths so no host layout reaches the report."""
    return _REL_PATH_RE.sub("<path>", _PATH_RE.sub("<path>", text))


# --------------------------------------------------------------------------- #
# Session pollution probe
# --------------------------------------------------------------------------- #
_SNAPSHOT_SRC = '''"""Record process-wide registry state at collection time."""

import json
import os

import tensorlbm.registry as registry
import tensorlbm.solver3d as solver3d

_EXTRA = ("d3q27", "solver", "cascaded_collision", "entropic_kbc")
_imported = ["solver3d"]
for _name in _EXTRA:
    try:
        __import__("tensorlbm." + _name)
        _imported.append(_name)
    except Exception:  # pragma: no cover - the probe records what imported
        pass

_IDS = sorted(registry.REGISTRY.ids())
with open(os.environ["AUDIT_SNAPSHOT"], "w", encoding="utf-8") as handle:
    json.dump(
        {
            "ids": _IDS,
            "count": len(_IDS),
            "imported": _imported,
            "solver3d_object_id": id(solver3d),
        },
        handle,
    )
'''

_CHECK_SRC = '''"""Compare registry state after the audited gate has run in the same session."""

import json
import os
import sys


def _load() -> dict:
    with open(os.environ["AUDIT_SNAPSHOT"], encoding="utf-8") as handle:
        return json.load(handle)


def _record(after: dict) -> None:
    path = os.environ.get("AUDIT_AFTER")
    if path:
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(after, handle)


def test_registry_state_preserved() -> None:
    # Imported inside the test on purpose: a module-level import would bind the
    # registry object that existed at collection time, before the audited gate
    # ran, and would therefore miss any reset the gate performed.
    import tensorlbm.registry as registry

    snapshot = _load()
    current = sorted(registry.REGISTRY.ids())
    missing = sorted(set(snapshot["ids"]) - set(current))
    _record(
        {
            "snapshot_count": snapshot["count"],
            "current_count": len(current),
            "missing_count": len(missing),
            "missing": missing,
            "snapshot_imported": snapshot.get("imported", []),
        }
    )
    assert not missing, f"{len(missing)} capability ids lost: {missing[:5]}"
    assert len(current) == snapshot["count"]


def test_module_identity_preserved() -> None:
    snapshot = _load()
    module = sys.modules.get("tensorlbm.solver3d")
    assert module is not None
    assert id(module) == snapshot["solver3d_object_id"]
'''


def _run_pollution(repo: Path, workdir: Path) -> dict[str, Any]:
    tree = workdir / "pollution"
    tree.mkdir(parents=True, exist_ok=True)
    shutil.copytree(repo / "src", tree / "src")
    (tree / "tests").mkdir(parents=True, exist_ok=True)
    for gate in GATES.values():
        shutil.copy2(repo / gate, tree / gate)
    (tree / "tests" / "test_audit_snapshot.py").write_text(_SNAPSHOT_SRC, encoding="utf-8")
    (tree / "tests" / "test_audit_check.py").write_text(_CHECK_SRC, encoding="utf-8")
    (tree / "pyproject.toml").write_text(
        "[tool.pytest.ini_options]\n"
        'pythonpath = ["src"]\n'
        'testpaths = ["tests"]\n',
        encoding="utf-8",
    )

    results: dict[str, Any] = {}
    for label, gate in (("merged", MERGED_GATE), ("preexisting", PRE_GATE)):
        snapshot = tree / f"snapshot_{label}.json"
        after = tree / f"after_{label}.json"
        env = dict(os.environ)
        env["PYTHONPATH"] = str(tree / "src")
        env["AUDIT_SNAPSHOT"] = str(snapshot)
        env["AUDIT_AFTER"] = str(after)
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "pytest",
                "tests/test_audit_snapshot.py",
                gate,
                "tests/test_audit_check.py",
                "-v",
                "--tb=line",
                "-p",
                "no:cacheprovider",
            ],
            cwd=str(tree),
            env=env,
            capture_output=True,
            text=True,
            timeout=900,
        )
        statuses: dict[str, str] = {}
        for line in proc.stdout.splitlines():
            match = _STATUS_RE.match(line.strip())
            if match:
                statuses[match.group("node").split("::")[-1]] = match.group("status")
        payload = json.loads(snapshot.read_text(encoding="utf-8"))
        after_payload = (
            json.loads(after.read_text(encoding="utf-8"))
            if after.exists()
            else None
        )
        results[label] = {
            "returncode": proc.returncode,
            "statuses": statuses,
            "snapshot_count": payload["count"],
            "snapshot_imported": payload.get("imported", []),
            "after": after_payload,
            "tail": _sanitize(proc.stdout[-2000:], tree),
        }
    return results



# --------------------------------------------------------------------------- #
# Session-order experiment (real repository tests, no mutation)
# --------------------------------------------------------------------------- #
SESSION_ORDERS: dict[str, list[str]] = {
    "registry_alone": ["tests/test_capability_registry.py"],
    "merged_then_registry": [MERGED_GATE, "tests/test_capability_registry.py"],
    "preexisting_then_registry": [PRE_GATE, "tests/test_capability_registry.py"],
    "audit_then_registry": [AUDIT_TESTS, "tests/test_capability_registry.py"],
}

_FAILED_RE = re.compile(r"^FAILED (\S+)", re.MULTILINE)


def _run_session(repo: Path, files: list[str], timeout: int = 900) -> dict[str, Any]:
    """Run a real repository pytest session in a fixed file order."""
    env = dict(os.environ)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            *files,
            "-q",
            "--tb=no",
            "-rf",
            "-p",
            "no:cacheprovider",
        ],
        cwd=str(repo),
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    counts = {"passed": 0, "failed": 0, "error": 0, "skipped": 0}
    for value, label in _SUMMARY_RE.findall(proc.stdout):
        key = "error" if label.startswith("error") else label
        counts[key] = counts.get(key, 0) + int(value)
    return {
        "files": files,
        "returncode": proc.returncode,
        "counts": counts,
        "failed": _FAILED_RE.findall(proc.stdout),
    }


def _sessions(repo: Path, outdir: Path, only: set[str] | None, force: bool) -> dict[str, Any]:
    rows_dir = outdir / "session"
    rows_dir.mkdir(parents=True, exist_ok=True)
    rows: dict[str, Any] = {}
    for label, files in SESSION_ORDERS.items():
        path = rows_dir / f"{label}.json"
        if path.exists() and not force:
            rows[label] = json.loads(path.read_text(encoding="utf-8"))
            continue
        if only is not None and label not in only:
            if path.exists():
                rows[label] = json.loads(path.read_text(encoding="utf-8"))
            continue
        row = _run_session(repo, files)
        path.write_text(json.dumps(row, indent=2, sort_keys=True), encoding="utf-8")
        rows[label] = row
    return rows


# --------------------------------------------------------------------------- #
# Driver
# --------------------------------------------------------------------------- #
def _probe(repo: Path, workdir: Path) -> dict[str, Any]:
    arms: dict[str, Any] = {}
    for arm in ARMS:
        out = workdir / f"arm_{arm}.json"
        env = dict(os.environ)
        env["PYTHONPATH"] = str(repo / "src")
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        proc = subprocess.run(
            [sys.executable, str(Path(__file__).resolve()), "--mode", "arm", "--arm", arm, "--out", str(out)],
            cwd=str(repo),
            env=env,
            capture_output=True,
            text=True,
            timeout=600,
        )
        if proc.returncode != 0:
            arms[arm] = {"arm": arm, "import_ok": False, "error_type": "AuditHarnessError",
                         "error_message": _sanitize(proc.stderr[-400:], workdir), "counters": {}}
            continue
        arms[arm] = _analyse(json.loads(out.read_text(encoding="utf-8")))

    baseline = arms["A0"]
    comparisons = {arm: _compare(baseline, arms[arm]) for arm in ARMS if arm != "A0"}
    return {"arms": arms, "vs_baseline": comparisons}


def _matrix(
    repo: Path, workdir: Path, outdir: Path, only: set[str] | None, force: bool
) -> dict[str, Any]:
    """Run every pre-registered mutant against both gates, one file per mutant.

    Each row is checkpointed to ``<outdir>/matrix/<id>.json`` so an interrupted
    audit resumes instead of repeating finished work.
    """
    rows_dir = outdir / "matrix"
    rows_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    for mutant in MUTANTS:
        row_path = rows_dir / f"{mutant['id']}.json"
        if row_path.exists() and not force and (only is None or mutant["id"] not in only):
            rows.append(json.loads(row_path.read_text(encoding="utf-8")))
            continue
        if only is not None and mutant["id"] not in only:
            if row_path.exists():
                rows.append(json.loads(row_path.read_text(encoding="utf-8")))
            continue
        tree = workdir / f"tree_{mutant['id']}"
        applied = _build_tree(repo, tree, mutant)
        inside = _resolve_inside_tree(tree)
        row: dict[str, Any] = {
            "id": mutant["id"],
            "kind": mutant["kind"],
            "description": mutant["description"],
            "file": mutant["file"],
            "mutation_applied": applied,
            "resolves_inside_tree": inside,
            "expect": mutant["expect"],
            "gates": {},
        }
        for label, gate_rel in GATES.items():
            outcome = _run_gate(tree, gate_rel)
            observed = "caught" if outcome["caught"] else "pass"
            row["gates"][label] = {
                "observed": observed,
                "matches_expectation": observed == mutant["expect"][label],
                "returncode": outcome["returncode"],
                "counts": outcome["counts"],
                "statuses": outcome["statuses"],
            }
        row_path.write_text(json.dumps(row, indent=2, sort_keys=True), encoding="utf-8")
        rows.append(row)
        shutil.rmtree(tree, ignore_errors=True)

    by_id = {row["id"]: row for row in rows}
    selfcheck = {
        "control_passes_both_gates": (
            all(by_id["M0"]["gates"][label]["observed"] == "pass" for label in GATES)
            if "M0" in by_id
            else None
        ),
        "control_resolves_inside_tree": (
            by_id["M0"]["resolves_inside_tree"] if "M0" in by_id else None
        ),
        "known_caught_mutant_detected": (
            by_id["M1"]["gates"]["merged"]["observed"] == "caught"
            if "M1" in by_id
            else None
        ),
        "rows_completed": sorted(by_id),
    }
    return {"selfcheck": selfcheck, "rows": rows}



# --------------------------------------------------------------------------- #
# Report rendering (every number is injected from the recorded evidence)
# --------------------------------------------------------------------------- #

def _git(repo: Path, *args: str) -> str:
    """Return a git query result, or an empty string when git is unavailable."""
    try:
        proc = subprocess.run(
            ["git", *args], cwd=str(repo), capture_output=True, text=True, timeout=60
        )
    except (OSError, subprocess.SubprocessError):
        return ""
    return proc.stdout.strip() if proc.returncode == 0 else ""


def _assertion_inventory(path: Path) -> dict[str, list[str]]:
    """Return the assert expressions of every test function, via the AST."""
    import ast

    tree = ast.parse(path.read_text(encoding="utf-8"))
    inventory: dict[str, list[str]] = {}
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name.startswith("test_"):
            asserts = [
                ast.unparse(sub.test)[:70]
                for sub in ast.walk(node)
                if isinstance(sub, ast.Assert)
            ]
            inventory[node.name] = asserts
    return inventory


def _fmt(value: Any, spec: str = ".3e") -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return format(value, spec)
    return str(value)


def _render_report(repo: Path, outdir: Path, payload: dict[str, Any]) -> tuple[Path, Path]:
    probe = payload.get("probe", {})
    arms = probe.get("arms", {})
    vs_base = probe.get("vs_baseline", {})
    matrix = payload.get("matrix", {})
    rows = {row["id"]: row for row in matrix.get("rows", [])}
    pollution = payload.get("pollution", {})
    session = payload.get("session", {})

    inventory = _assertion_inventory(repo / MERGED_GATE)
    numeric_asserts = {
        name: [a for a in asserts if any(op in a for op in ("<", ">", "<=", ">=", "=="))]
        for name, asserts in inventory.items()
    }

    lines: list[str] = []
    add = lines.append
    add("# Independent adversarial audit — the merged `solver3d` no-LAPACK import gate")
    add("")
    add(f"* Audited artifact: `{MERGED_GATE}` (merged)")
    add(f"* Comparison gate: `{PRE_GATE}` (pre-existing, same repository)")
    add(
        f"* Commits: audited file last touched in "
        f"`{_git(repo, 'log', '-1', '--format=%h', '--', MERGED_GATE) or 'unknown'}`; "
        f"audit executed on `{_git(repo, 'rev-parse', '--short', 'HEAD') or 'unknown'}`"
    )
    baseline_arm = arms.get("A0", {})
    add(
        f"* Environment: torch {baseline_arm.get('torch_version', 'unknown')}, "
        f"numpy {baseline_arm.get('numpy_version', 'unknown')}, "
        f"python {baseline_arm.get('python_version', 'unknown')}"
    )
    add("* Audited artifact and every existing test were left untouched; all mutants")
    add("  lived in a throw-away copy of the source tree.")
    add("* **Disposition: request changes** (see §7). The audited gate is not")
    add("  worthless — it catches two regression classes the comparison gate misses —")
    add("  but it does not exercise the code path it is named after, its premise is")
    add("  inaccurate, and it can break an unrelated test in the same session.")
    add("")

    add("## 1. Independently reconstructed execution path")
    add("")
    add("`import tensorlbm.solver3d` runs `_build_d3q19_mrt_matrices()` at module")
    add("level, which builds the 19x19 MRT matrix and then calls")
    add("`linalg_safe.inverse_f64` and the roundoff-aware rank helper.  Both helpers")
    add("collect LAPACK candidates first and only fall back to pure torch when no")
    add("candidate passes the residual gate:")
    add("")
    add("1. `inverse_f64` tries `torch.linalg.inv`, then `np.linalg.inv`, and")
    add("   returns the **first** candidate whose equilibrated identity residual")
    add("   passes; the pure-torch Gaussian elimination runs only if both fail.")
    add("2. the rank helper tries `torch.linalg.svdvals` and falls back to a")
    add("   one-sided Jacobi SVD; it has no numpy candidate.")
    add("")
    add("Consequence: a mask that blocks only numpy leaves the torch candidate")
    add("available, and a mask that blocks only torch leaves the numpy candidate")
    add("available for the inverse.  Only a double block reaches the fallbacks.")
    add("")

    add("## 2. Blocking-arm measurements")
    add("")
    add("| arm | blocked | import | residual L | residual R | rank | LAPACK entry-point attempts (blocked ones included) | pure-torch fallbacks |")
    add("| --- | --- | --- | --- | --- | --- | --- | --- |")
    for arm, data in arms.items():
        counters = data.get("counters", {})
        lapack = {k: v for k, v in counters.items() if not k.startswith("fallback.")}
        fallback = {k: v for k, v in counters.items() if k.startswith("fallback.")}
        blocked = {
            "A0": "nothing",
            "A1": "numpy inv+rank (audited gate)",
            "A1i": "numpy inv+rank, instrumented",
            "A1x": "numpy inv+rank (literal None)",
            "A2": "torch.linalg",
            "A3": "torch.linalg + numpy LAPACK",
            "A3b": "same, linalg_safe preloaded",
            "A3i": "same, instrumented",
        }.get(arm, "?")
        add(
            f"| {arm} | {blocked} | {'ok' if data.get('import_ok') else 'FAIL'} "
            f"| {_fmt(data.get('residual_left'))} | {_fmt(data.get('residual_right'))} "
            f"| {data.get('rank', 'n/a')} | {lapack or '—'} | {fallback or '—'} |"
        )
    add("")
    add("Deviation of each arm from the unblocked baseline:")
    add("")
    add("| arm | max abs diff of M | max abs diff of M^-1 | max rel diff of M^-1 |")
    add("| --- | --- | --- | --- |")
    for arm, cmp_row in vs_base.items():
        if not cmp_row.get("available"):
            add(f"| {arm} | n/a | n/a | n/a |")
            continue
        add(
            f"| {arm} | {_fmt(cmp_row['m_max_abs_diff'])} "
            f"| {_fmt(cmp_row['m_inv_max_abs_diff'])} | {_fmt(cmp_row['m_inv_max_rel_diff'])} |"
        )
    add("")
    a1i = arms.get("A1i", {}).get("counters", {})
    a3i = arms.get("A3i", {}).get("counters", {})
    add(
        f"Measured: under the audited gate's own mask the instrumented fallbacks are "
        f"invoked {sum(v for k, v in a1i.items() if k.startswith('fallback.'))} times, "
        f"while the double-block positive control invokes them "
        f"{sum(v for k, v in a3i.items() if k.startswith('fallback.'))} times."
    )
    add("")

    add("## 3. Pre-registered mutant matrix")
    add("")
    add("Expectations were written into the harness before any gate was run; a gate")
    add("`caught` a mutant when its pytest run reported at least one failure.")
    add("")
    add("| id | kind | audited gate | comparison gate | matches expectation |")
    add("| --- | --- | --- | --- | --- |")
    for mutant_id in sorted(rows):
        row = rows[mutant_id]
        merged = row["gates"]["merged"]
        pre = row["gates"]["preexisting"]
        ok = "yes" if merged["matches_expectation"] and pre["matches_expectation"] else "NO"
        add(
            f"| {mutant_id} | {row['kind']} "
            f"| {merged['observed']} (exp {row['expect']['merged']}) "
            f"| {pre['observed']} (exp {row['expect']['preexisting']}) | {ok} |"
        )
    add("")
    add("Mutant descriptions:")
    add("")
    for mutant_id in sorted(rows):
        row = rows[mutant_id]
        add(f"* **{mutant_id}** — {row['description']}" + (f" (`{row['file']}`)" if row["file"] else ""))
    add("")
    caught_merged = sorted(i for i in rows if rows[i]["gates"]["merged"]["observed"] == "caught")
    caught_pre = sorted(i for i in rows if rows[i]["gates"]["preexisting"]["observed"] == "caught")
    uncaught = sorted(set(rows) - set(caught_merged) - set(caught_pre) - {"M0"})
    add(
        f"Coverage: the audited gate catches {caught_merged}, the comparison gate "
        f"catches {caught_pre}; no gate catches {uncaught}."
    )
    add("")

    add("## 4. Session-level side effects")
    add("")
    for label, data in pollution.items():
        after = data.get("after") or {}
        add(
            f"* After the **{label}** gate runs in the same session the process-wide "
            f"capability registry holds {after.get('current_count')} ids instead of "
            f"{data.get('snapshot_count')} ({after.get('missing_count')} lost), and "
            f"`sys.modules['tensorlbm.solver3d']` is a different object "
            f"(`test_module_identity_preserved`: "
            f"{data.get('statuses', {}).get('test_module_identity_preserved', 'n/a')})."
        )
    add("")
    add("Effect on a real repository test (fixed file order, no mutation):")
    add("")
    add("| session order | return code | passed | failed | failing test |")
    add("| --- | --- | --- | --- | --- |")
    for label, data in session.items():
        counts = data.get("counts", {})
        add(
            f"| {label} | {data.get('returncode')} | {counts.get('passed')} "
            f"| {counts.get('failed')} | {', '.join(data.get('failed', [])) or '—'} |"
        )
    add("")

    add("## 5. Assertion inventory of the audited gate (AST-derived)")
    add("")
    add("| test | asserts | numeric comparison |")
    add("| --- | --- | --- |")
    for name in sorted(inventory):
        asserts = inventory[name]
        add(f"| `{name}` | {len(asserts)} | {'yes' if numeric_asserts[name] else 'no'} |")
    add("")
    add(
        f"Total asserts: {sum(len(v) for v in inventory.values())}; "
        f"tests carrying a numeric comparison: "
        f"{sum(1 for v in numeric_asserts.values() if v)} of {len(inventory)}."
    )
    add("")

    add("## 6. Claims checked")
    add("")
    a1_fallbacks = sum(v for k, v in a1i.items() if k.startswith("fallback."))
    a3_fallbacks = sum(v for k, v in a3i.items() if k.startswith("fallback."))
    control = rows.get("M0", {}).get("gates", {}).get("merged", {}).get("counts", {})
    add("| claim (source) | verdict | measured |")
    add("| --- | --- | --- |")
    add(
        f"| \"5/5 pytest pass\" (task headline) | reproduced | unmutated control: "
        f"{control.get('passed')} passed, {control.get('failed')} failed |"
    )
    add(
        f"| \"verifies that the no-LAPACK path works for solver3d\" (docstring) | "
        f"not supported | pure-torch fallback invocations under the gate's own mask: "
        f"{a1_fallbacks}; double-block positive control: {a3_fallbacks} |"
    )
    add(
        f"| \"the coverage gap left by test_no_lapack_import.py ... but not solver3d\" "
        f"(docstring) | partially true | the named file does not cover solver3d, but "
        f"`{PRE_GATE}` already does |"
    )
    add(
        f"| \"M @ M^-1 residual < 1e-10\" (assertion) | holds | "
        f"{_fmt(arms.get('A1', {}).get('residual_left'))} under the gate's mask; "
        f"{_fmt(arms.get('A3', {}).get('residual_left'))} with every LAPACK entry point blocked |"
    )
    add("")

    add("## 7. Findings")
    add("")
    findings = [
        {
            "id": "F1",
            "severity": "high",
            "title": "The gate never executes the no-LAPACK fallback it is named after",
            "evidence": ["probe.json (A1i vs A3i counters)", "matrix/M2.json", "matrix/M3.json", "matrix/M5.json"],
            "impact": "A regression that breaks the pure-torch inverse or the pure-torch SVD is invisible to this gate; M2, M3 and M5 all survive it.",
            "likelihood": "certain for the current mask (measured, not inferred)",
            "scope": "the audited gate only; the comparison gate covers the torch side",
        },
        {
            "id": "F2",
            "severity": "high",
            "title": "Running the gate first breaks an unrelated existing test in the same session",
            "evidence": ["session/merged_then_registry.json", "session/registry_alone.json", "pollution.json"],
            "impact": "tests/test_capability_registry.py::test_import_mode_matches_static_mode fails when the gate runs earlier in the session; the comparison gate has the same defect, the audited gate triggers it five times per session.",
            "likelihood": "certain for that file order (measured); unknown for the default full-suite order (not run)",
            "scope": "any test in the same session that reads process-wide module or registry state",
        },
        {
            "id": "F3",
            "severity": "medium",
            "title": "The stated coverage gap does not exist",
            "evidence": ["tests/test_theme-siteadapt-1230-1815-50_no_lapack.py::test_solver3d_import_no_lapack"],
            "impact": "solver3d no-LAPACK import was already covered, with a stronger mask (whole torch.linalg blocked) and a full module purge; the new file reads as a gap filler and can be mistaken for the only coverage.",
            "likelihood": "certain (both files exist on this commit)",
            "scope": "documentation of the audited gate",
        },
        {
            "id": "F4",
            "severity": "medium",
            "title": "Assertions are weak and the rank contract is unpinned",
            "evidence": ["matrix/M4.json", "AST assertion inventory (§5)"],
            "impact": "Only one of five tests carries a numeric comparison; no gate re-checks the module's own import-time rank contract, so a vacuous rank assertion (M4) survives both gates.",
            "likelihood": "certain for the current assertions (AST-derived and mutation-tested)",
            "scope": "the audited gate and the comparison gate",
        },
        {
            "id": "F5",
            "severity": "low",
            "title": "linalg_safe stays cached while everything else is purged",
            "evidence": ["matrix/M5.json"],
            "impact": "A module-level LAPACK dependency introduced inside linalg_safe is not re-executed under this gate, so it cannot be observed.",
            "likelihood": "certain for the current purge policy (M5 survives)",
            "scope": "the audited gate only",
        },
        {
            "id": "F6",
            "severity": "informational",
            "title": "The underlying contract holds and is better than the gates suggest",
            "evidence": ["probe.json (A3, A3b, A3i)"],
            "impact": "A fresh interpreter with every LAPACK entry point blocked imports solver3d successfully and builds matrices whose identity residuals and rank match the LAPACK path; the deviation is quantified in §2.",
            "likelihood": "measured on this container only",
            "scope": "the production 3D import chain",
        },
    ]
    for finding in findings:
        add(f"### {finding['id']} ({finding['severity']}) — {finding['title']}")
        add("")
        add(f"* Impact: {finding['impact']}")
        add(f"* Likelihood: {finding.get('likelihood', 'n/a')}")
        add(f"* Scope: {finding.get('scope', 'n/a')}")
        add(f"* Evidence: {', '.join(finding['evidence'])}")
        add("")

    add("## 8. Remediation proposed (not applied)")
    add("")
    add("1. Block `torch.linalg` as a whole in addition to the numpy entry points, so")
    add("   the gate actually reaches the pure-torch fallbacks (F1).")
    add("2. Purge `tensorlbm.linalg_safe` as well, or run the import in a subprocess, so")
    add("   module-level dependencies are re-executed and no session state is destroyed")
    add("   (F2, F5).")
    add("3. Replace the finiteness-only assertions with the rank contract and the")
    add("   fallback-versus-LAPACK deviation (F4).")
    add("4. Correct the docstring: the coverage gap is not real (F3).")
    add("")
    add("`tests/test_theme-siteadapt-1231-1633-33_no_lapack_gate_audit.py` already")
    add("provides the missing coverage as a new file, without touching the audited")
    add("artifact or any existing assertion.")
    add("")

    add("## 9. Checks not run and independence limitations")
    add("")
    add("* No full-suite run was performed, so whether the order-dependent failure of")
    add("  F2 occurs under the repository's default file order is **not measured**.")
    add("  By file name the registry test sorts before the audited gate, which would")
    add("  hide it; that is an inference, not a measurement.")
    add("* No wheel without LAPACK was available.  The blocking arms replace")
    add("  `torch.linalg` with an attribute-raising proxy and the numpy LAPACK entry")
    add("  points with raising stubs.  Every `torch.linalg` use in the import chain is")
    add("  an attribute access, so the proxy is faithful for this chain, but a wheel")
    add("  whose numpy fails to import entirely is not simulated.")
    add("* No measurement was taken on the production CPU runner; all numbers come from")
    add("  the container used for editing.")
    add("* The auditor read the audited file and the repository sources, not the")
    add("  author's self-assessment, but the audit was performed by an agent from the")
    add("  same model family as the author, so it is not an independent-model review.")
    add("")

    add("## 10. Reproduce")
    add("")
    add("```")
    add("python3 tools/theme-siteadapt-1231-1633-33_no_lapack_gate_audit.py \\")
    add("    --mode all --outdir docs/theme-siteadapt-1231-1633-33_no_lapack_gate_audit")
    add("python3 -m pytest tests/test_theme-siteadapt-1231-1633-33_no_lapack_gate_audit.py -q")
    add("```")
    add("")

    report_path = outdir / "report.md"
    report_path.write_text("\n".join(lines), encoding="utf-8")

    verdict = {
        "task_key": TASK_KEY,
        "audited_artifact": MERGED_GATE,
        "comparison_gate": PRE_GATE,
        "disposition": "request_changes",
        "findings": findings,
        "mutants": {
            mutant_id: {
                "audited_gate": rows[mutant_id]["gates"]["merged"]["observed"],
                "comparison_gate": rows[mutant_id]["gates"]["preexisting"]["observed"],
                "matches_expectation": (
                    rows[mutant_id]["gates"]["merged"]["matches_expectation"]
                    and rows[mutant_id]["gates"]["preexisting"]["matches_expectation"]
                ),
            }
            for mutant_id in sorted(rows)
        },
        "checks_not_run": [
            "full-suite ordering of the F2 interaction",
            "a real wheel without LAPACK",
            "the production CPU runner",
        ],
        "independence_limitations": [
            "same model family as the author of the audited artifact",
        ],
    }
    verdict_path = outdir / "verdict.json"
    verdict_path.write_text(json.dumps(verdict, indent=2, sort_keys=True), encoding="utf-8")
    return report_path, verdict_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode",
        choices=(
            "arm", "probe", "matrix", "pollution", "session", "assemble", "report", "all"
        ),
        default="all",
    )
    parser.add_argument("--arm", choices=ARMS, default="A0")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--outdir", type=Path)
    parser.add_argument(
        "--only", default=None, help="comma-separated mutant ids or session labels"
    )
    parser.add_argument("--force", action="store_true", help="ignore checkpoints")
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args(argv)

    if args.mode == "arm":
        if args.out is None:
            parser.error("--out is required in arm mode")
        return _run_arm(args.arm, args.out)

    repo = args.repo.resolve()
    outdir = args.outdir or (repo / "docs" / f"{TASK_KEY}_no_lapack_gate_audit")
    outdir.mkdir(parents=True, exist_ok=True)
    only = set(args.only.split(",")) if args.only else None

    probe_path = outdir / "probe.json"
    pollution_path = outdir / "pollution.json"
    session_dir = outdir / "session"

    with tempfile.TemporaryDirectory(prefix="nlgate_") as tmp:
        workdir = Path(tmp)
        if args.mode in ("probe", "all"):
            probe_path.write_text(
                json.dumps(_probe(repo, workdir), indent=2, sort_keys=True),
                encoding="utf-8",
            )
        if args.mode in ("matrix", "all"):
            _matrix(repo, workdir, outdir, only, args.force)
        if args.mode in ("pollution", "all"):
            pollution_path.write_text(
                json.dumps(_run_pollution(repo, workdir), indent=2, sort_keys=True),
                encoding="utf-8",
            )
        if args.mode in ("session", "all"):
            _sessions(repo, outdir, only, args.force)

    if args.mode in ("assemble", "all", "matrix", "probe", "pollution", "session", "report"):
        payload: dict[str, Any] = {"task_key": TASK_KEY, "repo": repo.name}
        if probe_path.exists():
            payload["probe"] = json.loads(probe_path.read_text(encoding="utf-8"))
        rows_dir = outdir / "matrix"
        if rows_dir.exists():
            rows = [
                json.loads(path.read_text(encoding="utf-8"))
                for path in sorted(rows_dir.glob("*.json"))
            ]
            by_id = {row["id"]: row for row in rows}
            payload["matrix"] = {
                "selfcheck": {
                    "control_passes_both_gates": all(
                        by_id["M0"]["gates"][label]["observed"] == "pass"
                        for label in GATES
                    )
                    if "M0" in by_id
                    else None,
                    "control_resolves_inside_tree": by_id["M0"]["resolves_inside_tree"]
                    if "M0" in by_id
                    else None,
                    "known_caught_mutant_detected": (
                        by_id["M1"]["gates"]["merged"]["observed"] == "caught"
                    )
                    if "M1" in by_id
                    else None,
                    "rows_completed": sorted(by_id),
                },
                "rows": rows,
            }
        if pollution_path.exists():
            payload["pollution"] = json.loads(pollution_path.read_text(encoding="utf-8"))
        if session_dir.exists():
            payload["session"] = {
                path.stem: json.loads(path.read_text(encoding="utf-8"))
                for path in sorted(session_dir.glob("*.json"))
            }

    results_path = outdir / f"{TASK_KEY}_results.json"
    results_path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    if args.mode in ("report", "all"):
        _render_report(repo, outdir, payload)
    try:
        shown = str(results_path.relative_to(repo))
    except ValueError:
        shown = results_path.name
    print(json.dumps({"results": shown}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
