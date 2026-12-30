"""Adversarial audit of distributed fast-path failure and dump evidence.

The audit runs the real distributed fast-path CLI on small cases, records strict
JSON observations, and provides a fail-closed reference gate for run evidence.
It does not modify the production solver or claim physical accuracy.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import re
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

TASK_KEY = "theme-adapp-1230-0640-94"
SCHEMA = "tensorlbm.distributed-failure-audit/1"
REPO = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT = REPO / "docs" / TASK_KEY.replace("-", "_") / "evidence.json"
DEFAULT_REPORT = REPO / "docs" / TASK_KEY.replace("-", "_") / "REPORT.md"
WORKER_TUPLE_LEN = 17
MTIME_TOLERANCE_NS = 1_000_000_000


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _safe_text(value: str, root: Path | None = None) -> str:
    """Remove workspace and quoted absolute paths from evidence strings."""

    text = str(value)
    if root is not None:
        text = text.replace(str(root), "<work>")
    text = text.replace(str(REPO), "<repo>")
    text = re.sub(r"([\"'])(/[^\"']+)\1", r"\1<path>\1", text)
    return text[-1200:]


def _sanitize(value: Any, root: Path | None = None) -> Any:
    if isinstance(value, float):
        if math.isfinite(value):
            return value
        return "<nonfinite:%s>" % value
    if isinstance(value, str):
        return _safe_text(value, root)
    if isinstance(value, list):
        return [_sanitize(item, root) for item in value]
    if isinstance(value, tuple):
        return [_sanitize(item, root) for item in value]
    if isinstance(value, dict):
        return {str(key): _sanitize(item, root) for key, item in value.items()}
    return value


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("", 0))
        return int(sock.getsockname()[1])


def _environment() -> dict[str, str]:
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([str(REPO / "src"), str(REPO)])
    env["OMP_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    return env


def _artifact_record(
    path: Path,
    role: str,
    *,
    started_ns: int,
    finished_ns: int,
    expected_sha256: str | None = None,
) -> dict[str, Any]:
    if not path.exists():
        return {
            "role": role,
            "name": path.name,
            "exists": False,
            "size_bytes": 0,
            "sha256": None,
            "expected_sha256": expected_sha256,
            "mtime_ns": None,
            "fresh": False,
        }
    stat = path.stat()
    actual = _sha256_file(path)
    return {
        "role": role,
        "name": path.name,
        "exists": True,
        "size_bytes": int(stat.st_size),
        "sha256": actual,
        "expected_sha256": expected_sha256 or actual,
        "mtime_ns": int(stat.st_mtime_ns),
        "fresh": started_ns - MTIME_TOLERANCE_NS <= int(stat.st_mtime_ns) <= finished_ns + MTIME_TOLERANCE_NS,
    }


def _run_case(
    root: Path,
    name: str,
    *,
    steps: int,
    dump_final: Path | None = None,
    dump_w: Path | None = None,
    wfile: Path | None = None,
    u_in: str | None = None,
    n_nodes: int = 1,
    master_addr: str | None = None,
    master_port: int | None = None,
    timeout_s: float = 25.0,
    preexisting: dict[str, str] | None = None,
) -> dict[str, Any]:
    case_dir = root / name
    case_dir.mkdir(parents=True, exist_ok=True)
    tag = "adapp94_%s_%d_%d" % (name, os.getpid(), time.time_ns() % 1_000_000_000)
    cmd = [
        sys.executable,
        "-m",
        "tensorlbm.suboff_fast_dist",
        "--L",
        "4",
        "--p-local",
        "1",
        "--n-nodes",
        str(n_nodes),
        "--node",
        "0",
        "--threads",
        "1",
        "--pin",
        "none",
        "--steps",
        str(steps),
        "--warm",
        "0",
        "--init",
        "uniform",
        "--tag",
        tag,
        "--out-dir",
        str(case_dir),
    ]
    if u_in is not None:
        cmd += ["--u-in", u_in]
    if wfile is not None:
        cmd += ["--wfile", str(wfile)]
    if dump_final is not None:
        cmd += ["--dump-final", str(dump_final)]
    if dump_w is not None:
        cmd += ["--dump-w", str(dump_w)]
    if master_addr is not None:
        cmd += ["--master-addr", master_addr]
    if master_port is not None:
        cmd += ["--master-port", str(master_port)]

    requested: list[str] = []
    if dump_final is not None:
        requested.append("final")
    if dump_w is not None:
        requested.append("w")
    preexisting = preexisting or {}
    before: dict[str, str | None] = {}
    for role, path in (("final", dump_final), ("w", dump_w)):
        if path is None:
            continue
        before[role] = preexisting.get(role)
        if path.exists() and role not in preexisting:
            before[role] = _sha256_file(path)

    started_ns = time.time_ns()
    timed_out = False
    try:
        proc = subprocess.run(
            cmd,
            cwd=REPO,
            env=_environment(),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=timeout_s,
        )
        returncode: int | None = int(proc.returncode)
        stdout = proc.stdout
        stderr = proc.stderr
    except subprocess.TimeoutExpired as exc:
        timed_out = True
        returncode = None
        stdout = exc.stdout.decode("utf-8", "replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
        stderr = exc.stderr.decode("utf-8", "replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "")
    finished_ns = time.time_ns()

    sres_records = []
    for line in stdout.splitlines():
        if line.startswith("SRES "):
            try:
                sres_records.append(json.loads(line[5:]))
            except json.JSONDecodeError:
                sres_records.append({"invalid_sres": _safe_text(line[5:], root)})
    sres = sres_records[-1] if sres_records else None

    artifacts = []
    for role, path in (("final", dump_final), ("w", dump_w)):
        if path is None:
            continue
        artifacts.append(
            _artifact_record(
                path,
                role,
                started_ns=started_ns,
                finished_ns=finished_ns,
                expected_sha256=before.get(role),
            )
        )

    display_cmd = ["python3" if item == sys.executable else item for item in cmd]
    display_cmd = [item.replace(str(case_dir), "<work>").replace(str(root), "<work>").replace(str(REPO), "<repo>") for item in display_cmd]
    return {
        "case": name,
        "command": display_cmd,
        "returncode": returncode,
        "timed_out": timed_out,
        "elapsed_s": round((finished_ns - started_ns) / 1.0e9, 6),
        "started_ns": started_ns,
        "finished_ns": finished_ns,
        "sres_count": len(sres_records),
        "sres": _sanitize(sres, root),
        "requested_artifacts": requested,
        "preexisting_artifact_sha256": before,
        "artifacts": artifacts,
        "stderr_tail": _safe_text(stderr.splitlines()[-1] if stderr else "", root),
    }


def _all_finite(value: Any) -> bool:
    if isinstance(value, float):
        return math.isfinite(value)
    if isinstance(value, list):
        return all(_all_finite(item) for item in value)
    if isinstance(value, dict):
        return all(_all_finite(item) for item in value.values())
    return True


def _is_sha256(value: Any) -> bool:
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def strict_gate(observation: dict[str, Any]) -> tuple[bool, list[str]]:
    """Return a fail-closed decision for one collected run observation."""

    reasons: list[str] = []
    if observation.get("schema") != SCHEMA:
        reasons.append("schema_mismatch")
    source_commit = observation.get("source_commit")
    if not isinstance(source_commit, str) or re.fullmatch(r"[0-9a-f]{40}", source_commit) is None:
        reasons.append("bad_source_commit")
    subject = observation.get("subject_sha256")
    if not isinstance(subject, dict) or set(subject) != {"suboff_fast_cpu.py", "suboff_fast_dist.py"}:
        reasons.append("bad_subject_manifest")
    elif not all(_is_sha256(value) for value in subject.values()):
        reasons.append("bad_subject_hash")
    if observation.get("timed_out") is not False:
        reasons.append("timeout")
    if observation.get("returncode") != 0:
        reasons.append("nonzero_returncode")
    started = observation.get("started_ns")
    finished = observation.get("finished_ns")
    if not isinstance(started, int) or not isinstance(finished, int) or finished < started:
        reasons.append("bad_time_window")
    if observation.get("sres_count") != 1:
        reasons.append("sres_count_not_one")
    sres = observation.get("sres")
    if not isinstance(sres, dict):
        reasons.append("missing_or_invalid_sres")
    else:
        if "error" in sres:
            reasons.append("error_key_present")
        if sres.get("dead", "") != "":
            reasons.append("dead_nonempty")
        p_local = observation.get("p_local")
        workers = sres.get("workers")
        if not isinstance(p_local, int) or p_local < 1:
            reasons.append("bad_p_local")
        if not isinstance(workers, list) or len(workers) != p_local:
            reasons.append("worker_count_mismatch")
        else:
            for index, worker in enumerate(workers):
                if not isinstance(worker, list) or len(worker) != WORKER_TUPLE_LEN:
                    reasons.append("worker_%d_bad_tuple" % index)
                    continue
                if worker[9] is not True:
                    reasons.append("worker_%d_nonfinite_state" % index)
                for field in (1, 2):
                    value = worker[field]
                    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
                        reasons.append("worker_%d_bad_timing_%d" % (index, field))
                if not isinstance(worker[10], str):
                    reasons.append("worker_%d_bad_version" % index)
        try:
            json.dumps(sres, allow_nan=False)
        except (TypeError, ValueError):
            reasons.append("nonfinite_or_nonserializable_sres")
        if not _all_finite(sres):
            reasons.append("nonfinite_sres_value")

    requested = observation.get("requested_artifacts")
    artifacts = observation.get("artifacts")
    if not isinstance(requested, list) or not isinstance(artifacts, list):
        reasons.append("bad_artifact_manifest")
    else:
        by_role: dict[str, list[dict[str, Any]]] = {}
        for artifact in artifacts:
            if isinstance(artifact, dict):
                by_role.setdefault(str(artifact.get("role")), []).append(artifact)
        if set(by_role) != set(requested) or any(len(by_role[role]) != 1 for role in requested):
            reasons.append("artifact_role_mismatch")
        for role in requested:
            records = by_role.get(role, [])
            if len(records) != 1:
                continue
            artifact = records[0]
            if artifact.get("exists") is not True:
                reasons.append("artifact_%s_missing" % role)
                continue
            if not isinstance(artifact.get("size_bytes"), int) or artifact["size_bytes"] <= 0:
                reasons.append("artifact_%s_empty" % role)
            if not _is_sha256(artifact.get("sha256")):
                reasons.append("artifact_%s_bad_hash" % role)
            if not _is_sha256(artifact.get("expected_sha256")):
                reasons.append("artifact_%s_bad_expected_hash" % role)
            elif artifact.get("sha256") != artifact.get("expected_sha256"):
                reasons.append("artifact_%s_hash_mismatch" % role)
            mtime = artifact.get("mtime_ns")
            if not isinstance(mtime, int) or not isinstance(started, int) or not isinstance(finished, int):
                reasons.append("artifact_%s_bad_mtime" % role)
            elif not (started - MTIME_TOLERANCE_NS <= mtime <= finished + MTIME_TOLERANCE_NS):
                reasons.append("artifact_%s_stale" % role)
            if artifact.get("fresh") is not True:
                reasons.append("artifact_%s_not_fresh" % role)
    return not reasons, reasons


def baseline_gates(observation: dict[str, Any]) -> dict[str, bool]:
    """Deliberately weak predicates that can fail open on real observations."""

    sres = observation.get("sres")
    artifacts = observation.get("artifacts", [])
    requested = observation.get("requested_artifacts", [])
    by_role = {str(item.get("role")): item for item in artifacts if isinstance(item, dict)}
    return {
        "returncode_only": observation.get("returncode") == 0,
        "sres_present_only": observation.get("sres_count") == 1,
        "error_key_absent": not isinstance(sres, dict) or "error" not in sres,
        "final_artifact_exists": bool(by_role.get("final", {}).get("exists")),
        "all_artifacts_exist": bool(requested) and all(by_role.get(role, {}).get("exists") for role in requested),
    }


def _invalid_variants(base: dict[str, Any]) -> dict[str, dict[str, Any]]:
    variants: dict[str, dict[str, Any]] = {}

    def add(name: str, mutate) -> None:
        item = copy.deepcopy(base)
        mutate(item)
        item["case"] = "variant_" + name
        variants[name] = item

    add("missing_sres", lambda item: item.update(sres_count=0, sres=None))
    add("nonzero_returncode", lambda item: item.update(returncode=1))
    add("timeout", lambda item: item.update(timed_out=True))
    add("error_key_present", lambda item: item["sres"].update(error="injected failure"))
    add("dead_nonempty", lambda item: item["sres"].update(dead="rank exited"))
    add("worker_count_mismatch", lambda item: item["sres"].update(workers=[]))

    def nonfinite_worker(item: dict[str, Any]) -> None:
        item["sres"]["workers"][0][9] = False

    def short_worker(item: dict[str, Any]) -> None:
        item["sres"]["workers"][0] = item["sres"]["workers"][0][:10]

    def missing_artifact(item: dict[str, Any]) -> None:
        item["artifacts"][0].update(exists=False, fresh=False)

    def stale_artifact(item: dict[str, Any]) -> None:
        item["artifacts"][0]["mtime_ns"] = item["started_ns"] - 5_000_000_000
        item["artifacts"][0]["fresh"] = False

    def hash_mismatch(item: dict[str, Any]) -> None:
        item["artifacts"][0]["sha256"] = "0" * 64

    add("worker_nonfinite_state", nonfinite_worker)
    add("worker_short_tuple", short_worker)
    add("artifact_missing", missing_artifact)
    add("artifact_stale_mtime", stale_artifact)
    add("artifact_hash_mismatch", hash_mismatch)
    add("bad_source_commit", lambda item: item.update(source_commit="0" * 39))
    return variants


def _git_commit() -> str:
    explicit = os.environ.get("AUDIT_SOURCE_COMMIT", "").strip()
    if re.fullmatch(r"[0-9a-f]{40}", explicit):
        return explicit
    proc = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=REPO,
        check=True,
        capture_output=True,
        text=True,
    )
    return proc.stdout.strip()


def collect(work_dir: Path) -> dict[str, Any]:
    work_dir.mkdir(parents=True, exist_ok=True)
    source_commit = _git_commit()
    subject_sha256 = {
        name: _sha256_file(REPO / "src" / "tensorlbm" / name)
        for name in ("suboff_fast_cpu.py", "suboff_fast_dist.py")
    }
    common = {
        "schema": SCHEMA,
        "task_key": TASK_KEY,
        "source_commit": source_commit,
        "subject_sha256": subject_sha256,
        "p_local": 1,
    }

    controls: dict[str, dict[str, Any]] = {}
    for name, steps, dumps in (
        ("legal_zero_no_dump", 0, False),
        ("legal_zero_dump", 0, True),
        ("legal_one_no_dump", 1, False),
        ("legal_one_dump", 1, True),
    ):
        case_dir = work_dir / name
        case_dir.mkdir(parents=True, exist_ok=True)
        final = case_dir / "final.npy" if dumps else None
        weight = case_dir / "w.npy" if dumps else None
        observation = _run_case(work_dir, name, steps=steps, dump_final=final, dump_w=weight)
        observation.update(common)
        controls[name] = observation

    findings: dict[str, dict[str, Any]] = {}

    stale_dir = work_dir / "stale_dump"
    stale_dir.mkdir(parents=True, exist_ok=True)
    stale_final = stale_dir / "final.npy"
    stale_w = stale_dir / "w.npy"
    _run_case(work_dir, "stale_dump_seed", steps=0, dump_final=stale_final, dump_w=stale_w)
    stale = _run_case(
        work_dir,
        "stale_dump",
        steps=1,
        dump_final=stale_final,
        dump_w=stale_w,
        wfile=stale_dir / "missing.npy",
        preexisting={"final": _sha256_file(stale_final), "w": _sha256_file(stale_w)},
    )
    stale.update(common)
    findings["stale_dump_survives_failure"] = stale

    partial_dir = work_dir / "partial_dump"
    partial_dir.mkdir(parents=True, exist_ok=True)
    partial = _run_case(
        work_dir,
        "partial_dump",
        steps=0,
        dump_final=partial_dir / "final.npy",
        dump_w=partial_dir / "missing_parent" / "w.npy",
    )
    partial.update(common)
    findings["partial_dump_without_sres"] = partial

    nonfinite = _run_case(work_dir, "nonfinite_success", steps=0, u_in="1e30")
    nonfinite.update(common)
    findings["nonfinite_state_returns_zero"] = nonfinite

    rendezvous = _run_case(
        work_dir,
        "rendezvous_timeout",
        steps=0,
        n_nodes=2,
        master_addr="localhost",
        master_port=_free_port(),
        timeout_s=12.0,
    )
    rendezvous.update(common)
    findings["rendezvous_timeout_without_sres"] = rendezvous

    variant_base = controls["legal_zero_dump"]
    variants = _invalid_variants(variant_base)
    control_results = {}
    for name, observation in controls.items():
        accepted, reasons = strict_gate(observation)
        control_results[name] = {"accepted": accepted, "reasons": reasons}
    variant_results = {}
    for name, observation in variants.items():
        accepted, reasons = strict_gate(observation)
        variant_results[name] = {"accepted": accepted, "reasons": reasons}
    finding_results = {}
    for name, observation in findings.items():
        accepted, reasons = strict_gate(observation)
        weak = baseline_gates(observation)
        finding_results[name] = {
            "strict_accepted": accepted,
            "strict_reasons": reasons,
            "baseline_gates": weak,
            "baseline_false_accepts": [key for key, value in weak.items() if value],
        }

    controls_ok = all(item["accepted"] for item in control_results.values())
    variants_ok = all(not item["accepted"] for item in variant_results.values())
    findings_ok = all(not item["strict_accepted"] and item["baseline_false_accepts"] for item in finding_results.values())
    summary = {
        "controls_total": len(controls),
        "controls_accepted": sum(item["accepted"] for item in control_results.values()),
        "invalid_variants_total": len(variants),
        "invalid_variants_rejected": sum(not item["accepted"] for item in variant_results.values()),
        "runtime_findings_total": len(findings),
        "runtime_findings_strictly_rejected": sum(not item["strict_accepted"] for item in finding_results.values()),
        "runtime_findings_with_naive_false_accept": sum(bool(item["baseline_false_accepts"]) for item in finding_results.values()),
    }
    audit_ok = controls_ok and variants_ok and findings_ok
    return {
        "schema": SCHEMA,
        "task_key": TASK_KEY,
        "audited_commit": source_commit,
        "subject_sha256": subject_sha256,
        "config": {
            "L": 4,
            "shape": [8, 8, 24],
            "p_local": 1,
            "n_nodes_controls": 1,
            "threads": 1,
            "init": "uniform",
            "control_steps": [0, 1],
            "rendezvous_timeout_s": 12.0,
        },
        "controls": controls,
        "control_results": control_results,
        "findings": findings,
        "finding_results": finding_results,
        "invalid_variants": variants,
        "invalid_variant_results": variant_results,
        "summary": summary,
        "strict_gate_verdict": "PASS" if controls_ok and variants_ok else "FAIL",
        "audit_verdict": "FINDINGS_CONFIRMED" if audit_ok else "INCONCLUSIVE",
    }


def render_report(result: dict[str, Any]) -> str:
    summary = result["summary"]
    lines = [
        "# Distributed fast-path failure/dump evidence audit",
        "",
        "## 1. Case and decision",
        "",
        "The audited path is the driver-mode distributed SUBOFF fast path. The engineering decision is whether process return code, an SRES record, or dump-file existence is sufficient evidence that a run is usable. Legal controls are real distributed CLI runs; no experimental or analytic drag reference is used, so this audit makes no physical C_T accuracy claim.",
        "",
        "## 2. Predeclared experiment",
        "",
        "- Alternatives: weak evidence predicates versus a strict fail-closed gate.",
        "- Hypothesis: at least four real failure modes are accepted by one or more weak predicates.",
        "- Metrics: naive false accepts, strict rejections, legal-control acceptances.",
        "- Thresholds: 12/12 invalid variants rejected, 4/4 legal controls accepted, 4/4 runtime findings strictly rejected and naively accepted by at least one weak predicate.",
        "- Controls: L=4, shape [8, 8, 24], one local worker, one node, one thread, uniform initialization, zero or one step.",
        "- Confounders: no timing or performance claim is made; spawn/import time is recorded only as diagnostic evidence.",
        "- Repetitions: one deterministic real run per case; negative variants mutate an actual legal observation rather than synthetic solver output.",
        "- Stopping rule: if the strict gate does not meet the predeclared counts, report INCONCLUSIVE rather than relaxing thresholds.",
        "",
        "## 3. Method",
        "",
        "1. Run the real CLI for four legal controls and four failure probes.",
        "2. Bind each observation to the audited commit and SHA-256 hashes of the two production source files.",
        "3. Parse SRES records, sanitize paths, record artifact hashes and modification times, and reject non-finite values in the strict gate.",
        "4. Apply weak predicates to show fail-open behavior.",
        "5. Apply the strict reference gate to legal controls, runtime findings, and twelve predeclared invalid variants.",
        "",
        "## 4. Results",
        "",
        "| quantity | measured | gate |",
        "|---|---:|---:|",
        "| legal controls accepted | %d/%d | 4/4 |" % (summary["controls_accepted"], summary["controls_total"]),
        "| invalid variants rejected | %d/%d | 12/12 |" % (summary["invalid_variants_rejected"], summary["invalid_variants_total"]),
        "| runtime findings strictly rejected | %d/%d | 4/4 |" % (summary["runtime_findings_strictly_rejected"], summary["runtime_findings_total"]),
        "| runtime findings with naive false accept | %d/%d | 4/4 |" % (summary["runtime_findings_with_naive_false_accept"], summary["runtime_findings_total"]),
        "",
        "### Runtime findings",
        "",
        "| finding | rc | SRES count | naive false accepts | strict reasons |",
        "|---|---:|---:|---|---|",
    ]
    for name, item in result["finding_results"].items():
        observation = result["findings"][name]
        lines.append(
            "| %s | %s | %d | %s | %s |"
            % (
                name,
                observation["returncode"],
                observation["sres_count"],
                ", ".join(item["baseline_false_accepts"]),
                ", ".join(item["strict_reasons"]),
            )
        )
    lines += [
        "",
        "### Invalid evidence variants",
        "",
        "| variant | strict accepted | reasons |",
        "|---|---:|---|",
    ]
    for name, item in result["invalid_variant_results"].items():
        lines.append("| %s | %s | %s |" % (name, item["accepted"], ", ".join(item["reasons"])))
    lines += [
        "",
        "### Result figure",
        "",
        "No field cloud map or comparison curve is generated because this is a backend evidence-contract audit, not a physical field computation. The tables and strict JSON are the relevant evidence; a PNG would not add a validity check.",
        "",
        "## 5. Severity-ranked findings and disposition",
        "",
        "1. **High — non-finite state returns zero.** The real `u_in=1e30` zero-step probe returns rc=0 with `workers[0][9]=false`; return-code-only and error-key-only predicates accept it.",
        "2. **High — stale dumps survive a failed run.** A failed run using a missing weight file leaves previously written final and weight arrays byte-identical; file-existence predicates accept them.",
        "3. **High — partial dump without SRES.** When the final array saves but the weight path has no parent, the CLI exits nonzero without SRES while the final array exists; a final-file predicate accepts it.",
        "4. **Medium — rendezvous timeout without SRES.** An unavailable peer causes a 12 s external timeout and no SRES; a missing-error-key predicate fails open.",
        "",
        "Disposition: **request changes to the production evidence contract**. The strict reference gate rejects all observed failures and accepts all legal controls, but the production CLI was not modified in this audit. Independent review remains required.",
        "",
        "## 6. Checks not run and limitations",
        "",
        "- Real multi-node halo exchange, fullnode mode, SIGKILL/node loss, large grids, long rollouts, checkpointing and performance scaling were not run.",
        "- The rendezvous probe uses an external timeout as a safety leash; it is not a latency benchmark.",
        "- The audit executor implemented and ran the checks; no separate reviewer or cross-model reproduction was available.",
        "- No claim of engineering usability or physical drag accuracy is made.",
        "",
        "## 7. Error judgement",
        "",
        "No experimental or analytic drag baseline is in scope, so the `<3%` physical-accuracy question is **not applicable**. The legal controls are checked for evidence-contract consistency only. Engineering acceptance remains pending independent verification.",
        "",
        "## 8. Reproduction",
        "",
        "```bash",
        "PYTHONPATH=$PWD/src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \\",
        "  python3 -m tensorlbm.theme_adapp_1230_0640_94_dist_audit --check \\",
        "  --output docs/theme_adapp_1230_0640_94/evidence.json \\",
        "  --report docs/theme_adapp_1230_0640_94/REPORT.md \\",
        "  --work-dir work/theme_adapp_1230_0640_94_run",
        "PYTHONPATH=$PWD/src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \\",
        "  python3 -m pytest -q tests/test_theme_adapp_1230_0640_94_dist_audit.py",
        "```",
        "",
        "Audited commit: `%s`." % result["audited_commit"],
        "",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--work-dir", type=Path, default=None)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args(argv)
    work_dir = args.work_dir or Path(tempfile.mkdtemp(prefix="dist-failure-audit-"))
    result = collect(work_dir)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    args.report.write_text(render_report(result), encoding="utf-8")
    print(
        json.dumps(
            {
                "audit_verdict": result["audit_verdict"],
                "strict_gate_verdict": result["strict_gate_verdict"],
                "summary": result["summary"],
                "output": str(args.output),
                "report": str(args.report),
            },
            ensure_ascii=False,
        )
    )
    return 0 if result["audit_verdict"] == "FINDINGS_CONFIRMED" or not args.check else 1


if __name__ == "__main__":
    raise SystemExit(main())
