"""Strict index-payload contract gate for the T15 tracked-artifact ratchet.

Residual audit of the T15 gate chain.  The legacy gates bind the *staged blob*
inventory to a frozen allowlist (``theme-siteadapt-1230-0947-98``) and freeze
the singular ``snapshot/`` inventory (``theme-siteadapt-1230-1632-81``).  Three
contract holes remain:

* **intent-to-add empty blob** -- ``git add -N payload.json`` records a stage-0
  index entry whose blob is the *empty blob* (size 0) carrying the
  ``CE_INTENT_TO_ADD`` flag.  The legacy gate reads sizes and hashes from the
  index only, so an oversized non-heavy file is reported clean; a following
  ``git commit -a`` then commits the full payload.  The gate's own contract
  ("bind the content that Git will commit") is therefore violated.
* **case-variant snapshot directories** -- the legacy heavy-path predicate is
  case sensitive for directory names while the singular snapshot gate lowercases
  the component.  ``Snapshots/``, ``RESTART/``, ``Checkpoints/`` and friends are
  neither heavy-tracked nor checked against the singular snapshot digest, so a
  payload below the hard size cap enters the index silently.  A regular file
  named exactly like a snapshot directory (e.g. ``snapshots``) evades the
  directory rule and the ``snapshots/`` ignore pattern alike.
* **non-canonical index modes** -- every mode except ``160000`` is treated as a
  blob; modes outside the Git index whitelist (for example ``100664`` or a
  sparse tree entry ``040000``) are never rejected.

The strict gate fails closed on all three classes while keeping the live
repository clean.  Only the Python standard library is used; the live
repository is audited read-only and synthetic failure controls are created in
temporary Git repositories.

Usage:
    python3 tools/theme-siteadapt-1230-1929-06_index_payload_contract.py --report out.json
    python3 tools/theme-siteadapt-1230-1929-06_index_payload_contract.py --emit-audit evidence.json
    python3 tools/theme-siteadapt-1230-1929-06_index_payload_contract.py --check evidence.json
"""

from __future__ import annotations

import argparse
import functools
import hashlib
import importlib.util
import json
import os
import re
import subprocess
import sys
import tempfile
import types
from pathlib import Path
from typing import Any, Callable, Sequence

TASK_KEY = "theme-siteadapt-1230-1929-06"
SCHEMA_VERSION = 1

LEGACY_RATCHET_REL = "tools/theme-siteadapt-1230-0947-98_repo_hygiene_ratchet.py"
LEGACY_POLICY_REL = "tools/theme-siteadapt-1230-0947-98_repo_hygiene_ratchet_policy.json"
SNAPSHOT_RATCHET_REL = "tools/theme-siteadapt-1230-1632-81_snapshot_ratchet.py"
SNAPSHOT_POLICY_REL = "tools/theme-siteadapt-1230-1632-81_snapshot_policy.json"

SINGULAR_SNAPSHOT_NAME = "snapshot"
ITA_FLAG = 0x20000000
ALLOWED_INDEX_MODES = frozenset({"100644", "100755", "120000", "160000"})

MAX_BYTES_DEFAULT = 20 * 1024 * 1024

FINDING_KINDS = (
    "intent_to_add_unbound",
    "unsupported_index_mode",
    "heavy_gitlink_tracked",
    "new_heavy_tracked",
    "allowlist_drift",
    "allowlist_stale",
    "oversize_tracked",
    "snapshot_named_file",
    "snapshot_inventory_drift",
    "oversize_snapshot_tracked",
    "snapshot_gate_error",
)

FINDING_EXTRA_KEYS: dict[str, set[str]] = {
    "intent_to_add_unbound": {"worktree_size_bytes"},
    "unsupported_index_mode": {"mode"},
    "heavy_gitlink_tracked": set(),
    "new_heavy_tracked": {"size_bytes", "match"},
    "allowlist_drift": {
        "expected_size_bytes",
        "actual_size_bytes",
        "expected_sha256",
        "actual_sha256",
    },
    "allowlist_stale": set(),
    "oversize_tracked": {"size_bytes", "threshold_bytes"},
    "snapshot_named_file": {"size_bytes"},
    "snapshot_inventory_drift": {
        "expected_entry_count",
        "actual_entry_count",
        "expected_inventory_sha256",
        "actual_inventory_sha256",
    },
    "oversize_snapshot_tracked": {"size_bytes", "threshold_bytes"},
    "snapshot_gate_error": {"error_type"},
}

COUNT_KEYS = (
    "tracked_entries",
    "heavy_tracked",
    "allowlist_entries",
    "intent_to_add",
    "unsupported_mode",
    "heavy_gitlink_tracked",
    "new_heavy_tracked",
    "allowlist_drift",
    "allowlist_stale",
    "oversize_tracked",
    "snapshot_named_file",
    "snapshot_inventory_drift",
    "oversize_snapshot_tracked",
    "total_findings",
)

TOP_LEVEL_KEYS = {
    "schema_version",
    "task_key",
    "policy",
    "counts",
    "findings",
    "all_pass",
}

POLICY_SUMMARY_KEYS = {
    "max_bytes",
    "snapshot_max_bytes",
    "allowlist_entries",
    "snapshot_entry_count",
}

FLAGS_RE = re.compile(rb"flags: (\d+)\n")


class ContractError(ValueError):
    """Raised when an index, policy, or evidence document is invalid."""


# ---------------------------------------------------------------------------
# module loading helpers
# ---------------------------------------------------------------------------


def _load_module(name: str, path: Path) -> types.ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ContractError(f"cannot load module: {path.name}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


@functools.lru_cache(maxsize=1)
def _legacy_ratchet() -> types.ModuleType:
    repo_root = Path(__file__).resolve().parents[1]
    return _load_module(
        "theme_siteadapt_1230_1929_06_legacy", repo_root / LEGACY_RATCHET_REL
    )


@functools.lru_cache(maxsize=1)
def _snapshot_ratchet() -> types.ModuleType:
    repo_root = Path(__file__).resolve().parents[1]
    return _load_module(
        "theme_siteadapt_1230_1929_06_snapshot", repo_root / SNAPSHOT_RATCHET_REL
    )


def _reject_duplicate_keys(pairs: Sequence[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ContractError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _reject_nonfinite(token: str) -> None:
    raise ContractError(f"non-finite JSON constant: {token}")


def load_json_strict(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(
            handle,
            object_pairs_hook=_reject_duplicate_keys,
            parse_constant=_reject_nonfinite,
        )


# ---------------------------------------------------------------------------
# git helpers
# ---------------------------------------------------------------------------


def _git(root: Path, args: Sequence[str]) -> bytes:
    completed = subprocess.run(
        ["git", *args],
        cwd=root,
        capture_output=True,
        check=False,
    )
    if completed.returncode != 0:
        raise ContractError(
            f"git {' '.join(args)} failed with code {completed.returncode}"
        )
    return completed.stdout


def parse_index_flags(root: Path) -> dict[str, int]:
    """Return ``{path: flags}`` parsed from ``git ls-files --debug -z``.

    The NUL-delimited debug stream is ``path0\\0debug0\\npath1\\0debug1\\n...``;
    each debug block ends with ``flags: <int>\\n``.  Any structural mismatch
    fails closed.
    """

    raw = _git(root, ["ls-files", "--debug", "-z"])
    if raw == b"":
        return {}
    segments = raw.split(b"\0")
    count = len(segments) - 1
    if count <= 0:
        raise ContractError("git ls-files --debug returned no record")
    paths: list[bytes] = [segments[0]]
    flags: dict[str, int] = {}
    for index in range(count):
        block = segments[index + 1]
        matches = FLAGS_RE.findall(block)
        if len(matches) != 1:
            raise ContractError(
                "git ls-files --debug block does not carry exactly one flags field"
            )
        flag_value = int(matches[0], 16)
        try:
            path_text = paths[index].decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ContractError("index path is not valid UTF-8") from exc
        if path_text in flags:
            raise ContractError(f"duplicate debug path: {path_text}")
        flags[path_text] = flag_value
        if index + 1 < count:
            tail = block.rsplit(b"\n", 1)[-1]
            if not tail:
                raise ContractError("empty path in debug stream")
            paths.append(tail)
    return flags


# ---------------------------------------------------------------------------
# strict path classification
# ---------------------------------------------------------------------------


def _snapshot_names(policy: dict[str, Any]) -> frozenset[str]:
    names = {str(name).lower() for name in policy["snapshot_dir_names"]}
    names.add(SINGULAR_SNAPSHOT_NAME)
    return frozenset(names)


def _heavy_suffixes(policy: dict[str, Any]) -> tuple[str, ...]:
    return tuple(policy["heavy_suffixes"])


def classify_heavy_path(
    path: str, policy: dict[str, Any]
) -> tuple[bool, str | None, bool]:
    """Strict heavy-path classification.

    Returns ``(is_heavy, match, singular_snapshot)`` where ``match`` is
    ``"suffix"``, ``"snapshot_dir"`` or ``None``.  Snapshot directory names are
    compared case-insensitively, and the singular ``snapshot`` spelling is
    reported separately because it is governed by the frozen snapshot policy.
    """

    lowered = path.lower()
    for suffix in _heavy_suffixes(policy):
        if lowered.endswith(suffix):
            return True, "suffix", False
    parents = path.split("/")[:-1]
    names = _snapshot_names(policy)
    if any(part.lower() == SINGULAR_SNAPSHOT_NAME for part in parents):
        return True, "snapshot_dir", True
    if any(part.lower() in names for part in parents):
        return True, "snapshot_dir", False
    return False, None, False


def _is_snapshot_named_file(path: str, policy: dict[str, Any]) -> bool:
    parts = path.split("/")
    if not parts:
        return False
    return parts[-1].lower() in _snapshot_names(policy) and len(parts) >= 1


def _worktree_size(root: Path, path: str) -> int | None:
    candidate = root / path
    try:
        info = candidate.lstat()
    except OSError:
        return None
    if not os.path.isfile(candidate) or os.path.islink(candidate):
        return None
    return int(info.st_size)


# ---------------------------------------------------------------------------
# strict audit
# ---------------------------------------------------------------------------


def _finding(kind: str, path: str | None, reason: str, **extra: Any) -> dict[str, Any]:
    item: dict[str, Any] = {"kind": kind, "reason": reason}
    if path is not None:
        item["path"] = path
    item.update(extra)
    return item


def audit_repository(
    root: Path,
    policy: dict[str, Any],
    snapshot_policy: dict[str, Any],
) -> dict[str, Any]:
    """Run the strict index-payload contract gate (read-only)."""

    legacy = _legacy_ratchet()
    snapshot = _snapshot_ratchet()

    entries = legacy.index_entries(root)
    flags = parse_index_flags(root)
    entry_paths = [entry["path"] for entry in entries]
    if set(entry_paths) != set(flags):
        raise ContractError("stage entries and debug flags disagree on the path set")
    if len(entry_paths) != len(flags):
        raise ContractError("duplicate paths between stage and debug listings")

    allowlist = {entry["path"]: entry for entry in policy["allowlist"]}
    max_bytes = policy["max_bytes"]
    snapshot_max_bytes = snapshot_policy["max_bytes"]

    sizes = legacy._blob_sizes(root, entries)
    strict_heavy = [
        entry
        for entry in entries
        if entry["mode"] != "160000"
        and classify_heavy_path(entry["path"], policy)[0]
        and not classify_heavy_path(entry["path"], policy)[2]
    ]
    hashes = legacy._blob_hashes(
        root,
        [
            entry["object_id"]
            for entry in strict_heavy
            if entry["path"] in allowlist
        ],
    )

    findings: list[dict[str, Any]] = []
    heavy_tracked = 0
    intent_to_add = 0
    unsupported_mode = 0

    for entry in entries:
        path = entry["path"]
        mode = entry["mode"]
        flag_value = flags[path]
        if mode not in ALLOWED_INDEX_MODES:
            unsupported_mode += 1
            findings.append(
                _finding(
                    "unsupported_index_mode",
                    path,
                    "index entry uses a mode outside the canonical Git whitelist",
                    mode=mode,
                )
            )
        if flag_value & ITA_FLAG:
            intent_to_add += 1
            findings.append(
                _finding(
                    "intent_to_add_unbound",
                    path,
                    "intent-to-add index entry binds the empty blob, not the worktree payload",
                    worktree_size_bytes=_worktree_size(root, path),
                )
            )
        if mode == "160000":
            is_heavy, _, _ = classify_heavy_path(path, policy)
            if is_heavy or path in allowlist:
                findings.append(
                    _finding(
                        "heavy_gitlink_tracked",
                        path,
                        "heavy path is a gitlink, not a bound blob",
                    )
                )
            continue

        object_id = entry["object_id"]
        size = sizes[object_id]
        if size > max_bytes:
            findings.append(
                _finding(
                    "oversize_tracked",
                    path,
                    "tracked file exceeds the hard size cap",
                    size_bytes=size,
                    threshold_bytes=max_bytes,
                )
            )

        is_heavy, match, singular = classify_heavy_path(path, policy)
        if singular:
            # Governed by the frozen singular-snapshot policy below.
            continue
        if is_heavy:
            heavy_tracked += 1
            allow_entry = allowlist.get(path)
            if allow_entry is None:
                findings.append(
                    _finding(
                        "new_heavy_tracked",
                        path,
                        "tracked heavy file is not in the frozen allowlist",
                        size_bytes=size,
                        match=str(match),
                    )
                )
                continue
            digest = hashes[object_id]
            if (
                allow_entry["size_bytes"] != size
                or allow_entry["sha256"] != digest
            ):
                findings.append(
                    _finding(
                        "allowlist_drift",
                        path,
                        "tracked heavy file differs from the frozen allowlist entry",
                        expected_size_bytes=allow_entry["size_bytes"],
                        actual_size_bytes=size,
                        expected_sha256=allow_entry["sha256"],
                        actual_sha256=digest,
                    )
                )
        elif _is_snapshot_named_file(path, policy) and "/" not in path:
            findings.append(
                _finding(
                    "snapshot_named_file",
                    path,
                    "regular file is named like a snapshot directory and evades both gates",
                    size_bytes=size,
                )
            )

    inventory_set = set(entry_paths)
    for path in sorted(allowlist):
        if path not in inventory_set:
            findings.append(
                _finding(
                    "allowlist_stale",
                    path,
                    "allowlist entry is no longer tracked",
                )
            )

    try:
        snapshot_report = snapshot.audit_repository(root, snapshot_policy)
    except Exception as exc:  # fail closed on any snapshot gate exception
        findings.append(
            _finding(
                "snapshot_gate_error",
                None,
                "singular snapshot gate raised during audit",
                error_type=type(exc).__name__,
            )
        )
        snapshot_report = None
    if snapshot_report is not None:
        for item in snapshot_report["findings"]:
            kind = item["kind"]
            if kind == "snapshot_inventory_drift":
                findings.append(
                    _finding(
                        "snapshot_inventory_drift",
                        None,
                        "singular snapshot inventory differs from the frozen baseline",
                        expected_entry_count=item["expected_entry_count"],
                        actual_entry_count=item["actual_entry_count"],
                        expected_inventory_sha256=item["expected_inventory_sha256"],
                        actual_inventory_sha256=item["actual_inventory_sha256"],
                    )
                )
            elif kind == "oversize_snapshot_tracked":
                findings.append(
                    _finding(
                        "oversize_snapshot_tracked",
                        item["path"],
                        "singular snapshot file exceeds the hard size cap",
                        size_bytes=item["size_bytes"],
                        threshold_bytes=item["threshold_bytes"],
                    )
                )

    findings.sort(key=lambda item: (item["kind"], item.get("path", "") or ""))

    counts: dict[str, int] = {key: 0 for key in COUNT_KEYS}
    per_kind: dict[str, int] = {kind: 0 for kind in FINDING_KINDS}
    for item in findings:
        per_kind[item["kind"]] += 1
    counts["tracked_entries"] = len(entry_paths)
    counts["heavy_tracked"] = heavy_tracked
    counts["allowlist_entries"] = len(allowlist)
    counts["intent_to_add"] = per_kind["intent_to_add_unbound"]
    counts["unsupported_mode"] = per_kind["unsupported_index_mode"]
    for kind in (
        "heavy_gitlink_tracked",
        "new_heavy_tracked",
        "allowlist_drift",
        "allowlist_stale",
        "oversize_tracked",
        "snapshot_named_file",
        "snapshot_inventory_drift",
        "oversize_snapshot_tracked",
    ):
        counts[kind] = per_kind[kind]
    counts["total_findings"] = len(findings)

    return {
        "schema_version": SCHEMA_VERSION,
        "task_key": TASK_KEY,
        "policy": {
            "max_bytes": max_bytes,
            "snapshot_max_bytes": snapshot_max_bytes,
            "allowlist_entries": len(allowlist),
            "snapshot_entry_count": snapshot_policy["entry_count"],
        },
        "counts": counts,
        "findings": findings,
        "all_pass": not findings,
    }


# ---------------------------------------------------------------------------
# strict report validation
# ---------------------------------------------------------------------------


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _valid_sha256(value: Any) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(char in "0123456789abcdef" for char in value)
    )


def validate_report(report: Any) -> bool:
    if not isinstance(report, dict) or set(report) != TOP_LEVEL_KEYS:
        return False
    if not _is_int(report["schema_version"]) or report["schema_version"] != SCHEMA_VERSION:
        return False
    if not isinstance(report["task_key"], str) or report["task_key"] != TASK_KEY:
        return False
    policy = report["policy"]
    if not isinstance(policy, dict) or set(policy) != POLICY_SUMMARY_KEYS:
        return False
    if not _is_int(policy["max_bytes"]) or policy["max_bytes"] <= 0:
        return False
    if not _is_int(policy["snapshot_max_bytes"]) or policy["snapshot_max_bytes"] <= 0:
        return False
    if not _is_int(policy["allowlist_entries"]) or policy["allowlist_entries"] < 0:
        return False
    if not _is_int(policy["snapshot_entry_count"]) or policy["snapshot_entry_count"] < 0:
        return False
    counts = report["counts"]
    if not isinstance(counts, dict) or set(counts) != set(COUNT_KEYS):
        return False
    for key in COUNT_KEYS:
        if not _is_int(counts[key]) or counts[key] < 0:
            return False
    findings = report["findings"]
    if not isinstance(findings, list):
        return False
    per_kind: dict[str, int] = {kind: 0 for kind in FINDING_KINDS}
    for item in findings:
        if not isinstance(item, dict):
            return False
        kind = item.get("kind")
        if kind not in FINDING_KINDS:
            return False
        per_kind[kind] += 1
        if not isinstance(item.get("reason"), str) or not item["reason"]:
            return False
        if kind != "snapshot_inventory_drift":
            if not isinstance(item.get("path"), str) or not item["path"]:
                return False
        elif "path" in item:
            return False
        extra = set(item) - {"kind", "path", "reason"}
        if extra != FINDING_EXTRA_KEYS[kind]:
            return False
        if kind in ("allowlist_drift",):
            if not (
                _is_int(item["expected_size_bytes"])
                and _is_int(item["actual_size_bytes"])
                and _valid_sha256(item["expected_sha256"])
                and _valid_sha256(item["actual_sha256"])
            ):
                return False
        elif kind in ("oversize_tracked", "oversize_snapshot_tracked"):
            if not (_is_int(item["size_bytes"]) and _is_int(item["threshold_bytes"])):
                return False
        elif kind in ("new_heavy_tracked", "snapshot_named_file"):
            if not _is_int(item["size_bytes"]):
                return False
            if kind == "new_heavy_tracked" and item["match"] not in (
                "suffix",
                "snapshot_dir",
            ):
                return False
        elif kind == "intent_to_add_unbound":
            value = item["worktree_size_bytes"]
            if value is not None and not _is_int(value):
                return False
        elif kind == "unsupported_index_mode":
            if not isinstance(item["mode"], str) or not item["mode"]:
                return False
        elif kind == "snapshot_gate_error":
            if not isinstance(item["error_type"], str) or not item["error_type"]:
                return False
        elif kind == "snapshot_inventory_drift":
            if not (
                _is_int(item["expected_entry_count"])
                and _is_int(item["actual_entry_count"])
                and _valid_sha256(item["expected_inventory_sha256"])
                and _valid_sha256(item["actual_inventory_sha256"])
            ):
                return False
    if counts["intent_to_add"] != per_kind["intent_to_add_unbound"]:
        return False
    if counts["unsupported_mode"] != per_kind["unsupported_index_mode"]:
        return False
    for kind in (
        "heavy_gitlink_tracked",
        "new_heavy_tracked",
        "allowlist_drift",
        "allowlist_stale",
        "oversize_tracked",
        "snapshot_named_file",
        "snapshot_inventory_drift",
        "oversize_snapshot_tracked",
    ):
        if counts[kind] != per_kind[kind]:
            return False
    if counts["total_findings"] != len(findings):
        return False
    if report["all_pass"] is not (not findings):
        return False
    return True


# ---------------------------------------------------------------------------
# adversarial audit in temporary repositories
# ---------------------------------------------------------------------------

BASELINE_FILES: tuple[tuple[str, bytes], ...] = (
    ("src/mod.py", b"x = 1\n"),
    ("docs/readme.md", b"# baseline\n"),
    ("models/tiny.pt", b"PT" * 4096),
    ("checkpoints/keep.json", b'{"keep": true}\n'),
)

PAYLOAD_21MB = b"P" * (21 * 1024 * 1024)
PAYLOAD_1MB = b"Q" * (1024 * 1024)


def _write(root: Path, relative: str, data: bytes) -> Path:
    target = root / relative
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(data)
    return target


def _init_repo(root: Path) -> None:
    root.mkdir(parents=True, exist_ok=True)
    _git(root, ["init", "-q"])
    _git(root, ["config", "user.email", "audit@example.invalid"])
    _git(root, ["config", "user.name", "Payload Audit"])
    for relative, data in BASELINE_FILES:
        _write(root, relative, data)
    _git(root, ["add", "-A"])
    _git(root, ["commit", "-q", "-m", "baseline"])


def _setup_baseline(root: Path) -> None:
    _init_repo(root)


def _intent_to_add(root: Path, relative: str, data: bytes) -> None:
    _write(root, relative, data)
    _git(root, ["add", "-N", relative])


def _mutate_ita_oversize_json(root: Path) -> None:
    _intent_to_add(root, "field_dump.json", PAYLOAD_21MB)


def _mutate_ita_oversize_csv(root: Path) -> None:
    _intent_to_add(root, "probes.csv", PAYLOAD_21MB)


def _mutate_ita_oversize_md(root: Path) -> None:
    _intent_to_add(root, "report_large.md", PAYLOAD_21MB)


def _mutate_ita_oversize_nested(root: Path) -> None:
    _intent_to_add(root, "suboff/field_dump.txt", PAYLOAD_21MB)


def _mutate_ita_in_case_snapshot_dir(root: Path) -> None:
    _intent_to_add(root, "Snapshots/field.json", PAYLOAD_1MB)


def _mutate_case_snapshots(root: Path) -> None:
    _write(root, "Snapshots/field.json", PAYLOAD_1MB)
    _git(root, ["add", "Snapshots/field.json"])


def _mutate_case_restart(root: Path) -> None:
    _write(root, "RESTART/state.json", PAYLOAD_1MB)
    _git(root, ["add", "RESTART/state.json"])


def _mutate_case_checkpoints(root: Path) -> None:
    _write(root, "Checkpoints/meta.json", PAYLOAD_1MB)
    _git(root, ["add", "Checkpoints/meta.json"])


def _mutate_case_state_snapshots(root: Path) -> None:
    _write(root, "State_Snapshots/round.json", PAYLOAD_1MB)
    _git(root, ["add", "State_Snapshots/round.json"])


def _mutate_case_field_snapshots(root: Path) -> None:
    _write(root, "Field_Snapshots/wave.json", PAYLOAD_1MB)
    _git(root, ["add", "Field_Snapshots/wave.json"])


def _mutate_case_state_dumps(root: Path) -> None:
    _write(root, "State_Dumps/dump.json", PAYLOAD_1MB)
    _git(root, ["add", "State_Dumps/dump.json"])


def _mutate_snapshot_named_file(root: Path) -> None:
    _write(root, "snapshots", b'{"payload": "' + PAYLOAD_1MB + b'"}\n')
    _git(root, ["add", "snapshots"])


def _mutate_snapshot_named_file_singular(root: Path) -> None:
    _write(root, "snapshot", b'{"payload": "' + PAYLOAD_1MB + b'"}\n')
    _git(root, ["add", "snapshot"])


def _mutate_case_nested_checkpoints(root: Path) -> None:
    _write(root, "development/Checkpoints/field.json", PAYLOAD_1MB)
    _git(root, ["add", "development/Checkpoints/field.json"])


def _mutate_clean(root: Path) -> None:
    return None


def _mutate_staged_small_source(root: Path) -> None:
    _write(root, "config.json", b'{"ok": true}\n')
    _git(root, ["add", "config.json"])


def _mutate_untracked_worktree_oversize(root: Path) -> None:
    _write(root, "scratch_field.json", PAYLOAD_21MB)


def _mutate_allowlisted_unchanged(root: Path) -> None:
    return None


def _mutate_staged_empty_file(root: Path) -> None:
    _write(root, "empty.txt", b"")
    _git(root, ["add", "empty.txt"])


def _mutate_staged_small_docs(root: Path) -> None:
    _write(root, "docs/notes.md", b"notes\n")
    _git(root, ["add", "docs/notes.md"])


def _mutate_ita_heavy_suffix(root: Path) -> None:
    _intent_to_add(root, "field_dump.npy", PAYLOAD_1MB)


ILLEGAL_CASES: tuple[tuple[str, Callable[[Path], None], str], ...] = (
    ("ita_oversize_json_21mb", _mutate_ita_oversize_json, "intent_to_add_unbound"),
    ("ita_oversize_csv_21mb", _mutate_ita_oversize_csv, "intent_to_add_unbound"),
    ("ita_oversize_md_21mb", _mutate_ita_oversize_md, "intent_to_add_unbound"),
    (
        "ita_oversize_nested_txt_21mb",
        _mutate_ita_oversize_nested,
        "intent_to_add_unbound",
    ),
    (
        "ita_in_case_snapshot_dir_1mb",
        _mutate_ita_in_case_snapshot_dir,
        "intent_to_add_unbound",
    ),
    ("case_Snapshots_dir_1mb", _mutate_case_snapshots, "new_heavy_tracked"),
    ("case_RESTART_dir_1mb", _mutate_case_restart, "new_heavy_tracked"),
    ("case_Checkpoints_dir_1mb", _mutate_case_checkpoints, "new_heavy_tracked"),
    (
        "case_State_Snapshots_dir_1mb",
        _mutate_case_state_snapshots,
        "new_heavy_tracked",
    ),
    (
        "case_Field_Snapshots_dir_1mb",
        _mutate_case_field_snapshots,
        "new_heavy_tracked",
    ),
    ("case_State_Dumps_dir_1mb", _mutate_case_state_dumps, "new_heavy_tracked"),
    ("snapshot_named_file_1mb", _mutate_snapshot_named_file, "snapshot_named_file"),
    (
        "snapshot_named_file_singular_1mb",
        _mutate_snapshot_named_file_singular,
        "snapshot_named_file",
    ),
    (
        "case_nested_Checkpoints_dir_1mb",
        _mutate_case_nested_checkpoints,
        "new_heavy_tracked",
    ),
)

CONTROL_CASES: tuple[tuple[str, Callable[[Path], None]], ...] = (
    ("clean_index", _mutate_clean),
    ("staged_small_source_json", _mutate_staged_small_source),
    ("untracked_worktree_oversize", _mutate_untracked_worktree_oversize),
    ("allowlisted_heavy_unchanged", _mutate_allowlisted_unchanged),
    ("staged_empty_file", _mutate_staged_empty_file),
    ("staged_small_docs", _mutate_staged_small_docs),
)

SUPPLEMENTARY_CASES: tuple[tuple[str, Callable[[Path], None], str], ...] = (
    ("ita_heavy_suffix_1mb", _mutate_ita_heavy_suffix, "intent_to_add_unbound"),
)


def _legacy_combined_audit(
    root: Path,
    hygiene_policy: dict[str, Any],
    snapshot_policy: dict[str, Any],
) -> dict[str, Any]:
    """Run the two legacy T15 gates and combine their pass state."""

    legacy = _legacy_ratchet()
    snapshot = _snapshot_ratchet()
    kinds: list[str] = []
    errors: list[str] = []
    for module, policy in (
        (legacy, hygiene_policy),
        (snapshot, snapshot_policy),
    ):
        try:
            report = module.audit_repository(root, policy)
        except Exception as exc:  # legacy failure is a rejection
            errors.append(type(exc).__name__)
            continue
        kinds.extend(item["kind"] for item in report["findings"])
    return {
        "all_pass": not kinds and not errors,
        "finding_kinds": sorted(kinds),
        "error_types": sorted(errors),
    }


def _strict_audit(
    root: Path,
    hygiene_policy: dict[str, Any],
    snapshot_policy: dict[str, Any],
) -> dict[str, Any]:
    try:
        report = audit_repository(root, hygiene_policy, snapshot_policy)
    except Exception as exc:
        return {
            "all_pass": False,
            "finding_kinds": [],
            "error_types": [type(exc).__name__],
            "valid_report": False,
        }
    return {
        "all_pass": report["all_pass"],
        "finding_kinds": sorted(item["kind"] for item in report["findings"]),
        "error_types": [],
        "valid_report": validate_report(report),
    }


def _materialized_payload_bytes(root: Path, relative: str) -> int | None:
    """Commit with ``-a`` and report the committed blob size for *relative*."""

    completed = subprocess.run(
        ["git", "commit", "-qa", "-m", "payload"],
        cwd=root,
        capture_output=True,
        check=False,
    )
    if completed.returncode != 0:
        return None
    listed = subprocess.run(
        ["git", "cat-file", "-s", f"HEAD:{relative}"],
        cwd=root,
        capture_output=True,
        check=False,
    )
    if listed.returncode != 0:
        return None
    return int(listed.stdout.decode("ascii").strip())


def _run_case(
    name: str,
    mutation: Callable[[Path], None],
    commit_probe: tuple[str, bytes] | None = None,
) -> dict[str, Any]:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "repo"
        _init_repo(root)
        legacy = _legacy_ratchet()
        snapshot = _snapshot_ratchet()
        hygiene_policy = legacy.build_policy(root)
        snapshot_policy = snapshot.build_policy(root)
        mutation(root)
        legacy_result = _legacy_combined_audit(root, hygiene_policy, snapshot_policy)
        strict_result = _strict_audit(root, hygiene_policy, snapshot_policy)
        committed_size: int | None = None
        if commit_probe is not None:
            relative, expected = commit_probe
            committed_size = _materialized_payload_bytes(root, relative)
            if committed_size != len(expected):
                raise ContractError(
                    f"commit probe for {name} did not materialize the payload"
                )
        return {
            "name": name,
            "legacy": legacy_result,
            "strict": strict_result,
            "committed_payload_bytes": committed_size,
        }


def run_audit() -> dict[str, Any]:
    """Run the predeclared illegal/control matrix in temporary repositories."""

    illegal_rows: list[dict[str, Any]] = []
    legacy_false_accepts = 0
    strict_rejects = 0
    materialized: list[dict[str, Any]] = []
    for name, mutation, expected_kind in ILLEGAL_CASES:
        commit_probe: tuple[str, bytes] | None = None
        if "ita_oversize" in name:
            relative = {
                "ita_oversize_json_21mb": "field_dump.json",
                "ita_oversize_csv_21mb": "probes.csv",
                "ita_oversize_md_21mb": "report_large.md",
                "ita_oversize_nested_txt_21mb": "suboff/field_dump.txt",
            }[name]
            commit_probe = (relative, PAYLOAD_21MB)
        elif name == "ita_in_case_snapshot_dir_1mb":
            commit_probe = ("Snapshots/field.json", PAYLOAD_1MB)
        row = _run_case(name, mutation, commit_probe)
        row["expected_strict_kind"] = expected_kind
        row["legacy_false_accept"] = bool(row["legacy"]["all_pass"])
        row["strict_rejected"] = bool(
            (not row["strict"]["all_pass"])
            and expected_kind in row["strict"]["finding_kinds"]
        )
        legacy_false_accepts += int(row["legacy_false_accept"])
        strict_rejects += int(row["strict_rejected"])
        if row["committed_payload_bytes"] is not None:
            materialized.append(
                {
                    "case": name,
                    "committed_payload_bytes": row["committed_payload_bytes"],
                }
            )
        illegal_rows.append(row)

    control_rows: list[dict[str, Any]] = []
    legacy_accept_controls = 0
    strict_accept_controls = 0
    for name, mutation in CONTROL_CASES:
        row = _run_case(name, mutation)
        row["legacy_accepted"] = bool(row["legacy"]["all_pass"])
        row["strict_accepted"] = bool(
            row["strict"]["all_pass"] and row["strict"]["valid_report"]
        )
        legacy_accept_controls += int(row["legacy_accepted"])
        strict_accept_controls += int(row["strict_accepted"])
        control_rows.append(row)

    supplementary_rows: list[dict[str, Any]] = []
    for name, mutation, expected_kind in SUPPLEMENTARY_CASES:
        row = _run_case(name, mutation)
        row["expected_strict_kind"] = expected_kind
        row["legacy_rejected"] = not bool(row["legacy"]["all_pass"])
        row["strict_rejected"] = bool(
            (not row["strict"]["all_pass"])
            and expected_kind in row["strict"]["finding_kinds"]
        )
        supplementary_rows.append(row)

    return {
        "schema_version": SCHEMA_VERSION,
        "task_key": TASK_KEY,
        "illegal_cases": illegal_rows,
        "control_cases": control_rows,
        "supplementary_cases": supplementary_rows,
        "summary": {
            "illegal_total": len(illegal_rows),
            "legacy_false_accepts": legacy_false_accepts,
            "strict_rejects": strict_rejects,
            "control_total": len(control_rows),
            "legacy_accept_controls": legacy_accept_controls,
            "strict_accept_controls": strict_accept_controls,
            "payloads_materialized": len(materialized),
            "materialized": materialized,
        },
    }


def validate_audit(evidence: Any) -> list[str]:
    """Validate the audit evidence document against the predeclared budget."""

    errors: list[str] = []
    if not isinstance(evidence, dict):
        return ["evidence root must be an object"]
    if evidence.get("schema_version") != SCHEMA_VERSION:
        errors.append("schema_version mismatch")
    if evidence.get("task_key") != TASK_KEY:
        errors.append("task_key mismatch")
    summary = evidence.get("summary")
    if not isinstance(summary, dict):
        return errors + ["summary missing"]
    illegal_total = summary.get("illegal_total")
    if illegal_total != len(ILLEGAL_CASES):
        errors.append("illegal_total mismatch")
    if summary.get("legacy_false_accepts") != illegal_total:
        errors.append("legacy_false_accepts != illegal_total")
    if summary.get("strict_rejects") != illegal_total:
        errors.append("strict_rejects != illegal_total")
    if summary.get("control_total") != len(CONTROL_CASES):
        errors.append("control_total mismatch")
    if summary.get("strict_accept_controls") != len(CONTROL_CASES):
        errors.append("strict_accept_controls != control_total")
    if summary.get("legacy_accept_controls") != len(CONTROL_CASES):
        errors.append("legacy_accept_controls != control_total")
    if summary.get("payloads_materialized") != len(summary.get("materialized", [])):
        errors.append("payloads_materialized mismatch")
    for row in evidence.get("illegal_cases", []):
        if not isinstance(row, dict):
            errors.append("illegal row is not an object")
            continue
        if not row.get("legacy_false_accept"):
            errors.append(f"{row.get('name')}: legacy did not false-accept")
        if not row.get("strict_rejected"):
            errors.append(f"{row.get('name')}: strict did not reject")
        if row.get("committed_payload_bytes") is not None:
            expected = 21 * 1024 * 1024 if "21mb" in str(row.get("name")) else 1024 * 1024
            if row["committed_payload_bytes"] != expected:
                errors.append(f"{row.get('name')}: committed payload size mismatch")
    for row in evidence.get("control_cases", []):
        if not isinstance(row, dict):
            errors.append("control row is not an object")
            continue
        if not row.get("legacy_accepted") or not row.get("strict_accepted"):
            errors.append(f"{row.get('name')}: control not accepted")
    return errors


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _default_paths() -> tuple[Path, Path]:
    repo_root = Path(__file__).resolve().parents[1]
    return repo_root / LEGACY_POLICY_REL, repo_root / SNAPSHOT_POLICY_REL


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--policy", type=Path)
    parser.add_argument("--snapshot-policy", type=Path)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--emit-audit", type=Path)
    parser.add_argument("--check", type=Path)
    args = parser.parse_args(argv)

    if args.emit_audit is not None:
        evidence = run_audit()
        errors = validate_audit(evidence)
        if errors:
            for line in errors:
                print(f"audit error: {line}", file=sys.stderr)
            return 1
        args.emit_audit.parent.mkdir(parents=True, exist_ok=True)
        args.emit_audit.write_text(
            json.dumps(evidence, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        print(json.dumps(evidence["summary"], sort_keys=True))
        return 0

    if args.check is not None:
        evidence = load_json_strict(args.check)
        errors = validate_audit(evidence)
        if errors:
            for line in errors:
                print(f"audit error: {line}", file=sys.stderr)
            return 1
        print("audit evidence check passed")
        return 0

    default_policy, default_snapshot = _default_paths()
    policy_path = args.policy if args.policy is not None else default_policy
    snapshot_policy_path = (
        args.snapshot_policy if args.snapshot_policy is not None else default_snapshot
    )
    legacy = _legacy_ratchet()
    snapshot = _snapshot_ratchet()
    policy = legacy.load_policy(policy_path)
    snapshot_policy = snapshot.load_policy(snapshot_policy_path)
    report = audit_repository(args.root, policy, snapshot_policy)
    if not validate_report(report):
        print("strict contract report failed its own validator", file=sys.stderr)
        return 1
    if args.report is not None:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(
            json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
    print(json.dumps(report["counts"], sort_keys=True))
    return 0 if report["all_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
