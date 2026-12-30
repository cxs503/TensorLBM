"""Adversarial audit of the X160 X158-evidence gate and protocol diagnostics.

The audit is static: it mutates provenance, preregistration, JSON types, and
synthetic force histories, but does not run a solver or claim physical C_T
acceptance.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Sequence

REPO_ROOT = Path(__file__).resolve().parents[2]
TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import x160_x158_strict_gate_audit as x160  # noqa: E402

SCHEMA = "suboff-accuracy/x164-x160-evidence-gate-audit/v1"
TARGET_REL = Path("tools/suboff_accuracy/x160_x158_strict_gate_audit.py")
PREREG_REL = Path("docs/suboff_accuracy/X164_prereg.json")
EVIDENCE_REL = Path("docs/suboff_accuracy/X164_x160_evidence_gate_audit.json")
MARKDOWN_REL = Path("docs/suboff_accuracy/X164_x160_evidence_gate_audit.md")
REL_TOL = 1.0e-12
COMMIT_RE = re.compile(r"^[0-9a-f]{40}$")
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")

TARGET_CODE_SHA256 = "0aafb3d97b93827e7b4c9908dbcca64529e44e3b9373e824bfcae67f7f720f39"
TARGET_EVIDENCE_JSON_SHA256 = "e367f6e98d65c35d1e56712b7a8471d1adcbc0ef77367e4beea2ef009e09c3c5"
TARGET_EVIDENCE_MARKDOWN_SHA256 = "9d42e25f9d98aab481d8c4a023821ba49dfade1d6fbbc872a7cf8b1f9990b19c"
REGISTERED_PREREG_SHA256 = "f60b1a32db010abbac070feb5051cba66550db3da0793d449579e2642ac7ebba"
REPOSITORY_PREREG_SHA256 = "0fada597035a334d47535a94c261d44a63f0e92924ec1f720a9f5e3f1f2915bd"
PINNED_INPUT_SHA256 = {
    "benchmarks/LBM-SUBOFF-BENCH/solver_runs/S0-A5.json": "7606f6d151bff591551e8685b29eb7fb02da970e588cb0eff0ff6c02351f9a63",
    "benchmarks/LBM-SUBOFF-BENCH/results.json": "6bcd7fd92acb95ef2b4a6d16644295fe78611460fad31160aa06889ca74089f3",
    "benchmarks/LBM-SUBOFF-BENCH/case.json": "2ce4473a47e6df99020ab32c343fb1174de71eaa2327c6b724eaee4ef3579414",
    "tools/suboff_accuracy/x158_x156_repair_audit.py": "b2ab34075484701352e0c157018618be755c189f26aad507a0423b7246a7d7b3",
    "tools/suboff_accuracy/x156_chunk_merge_audit.py": "4daaacfc2484fbfaa1b9f36f5778e286e682b263860dc485e84357bc0baff651",
}

CORRECT_X160_PREREG = {
    "lane": "X160",
    "kind": "audit",
    "target": "X158 strict artifact and evidence gate",
    "hypothesis": "X158 的严格工件门仍 fail-open：不校验 window_start_steps 的类型/范围/存在性、不校验 warmup_steps 与 window_start_steps 一致性、不要求 total_steps/n_series_samples、不绑定 results 锚点与 case 锚点、不绑定 meta/configuration 的锚点雷诺数、接受 effective_sample_count 的 int/float coercion；其证据复现门还接受无 Git 归档中的 null source_commit。预声明 13/13 非法变异被 X158 假接受，而独立严格门 13/13 拒绝并接受 4/4 合法控件。",
    "predicted_sign": "X158 false_accept for all 13 illegal mutations; X160 strict reject for all 13; X160 accept for all 4 legal controls.",
    "predicted_magnitude": "13/13 X158 false accepts; 13/13 X160 strict rejections; 4/4 legal controls accepted; 0 solver steps; 0 remote jobs.",
    "distinguishing_experiment": "在 X158 reference-qualified control 上每次只改一个字段，分别调用 X158.validate_artifact；对 results 锚点错绑使用临时仓根副本；对无 Git 来源提交使用无 .git 的临时源码归档并运行 X158.build_evidence/check_evidence。X160 严格门独立重算热身、身份、参考与来源合同，不调用 X158 的判定。",
    "falsification_condition": "任一预声明非法变异被 X158 拒绝、被 X160 接受，或任一合法控件被 X160 拒绝；或证据不能确定性复现。",
    "planned_runs": [
        {
            "run_id": "x160_static_mutation_audit_v1",
            "scale": "13 single-field mutations + 4 legal controls",
            "solver_steps": 0,
            "remote_jobs": 0,
        },
        {
            "run_id": "x160_regression_v1",
            "scale": "targeted pytest and related X158 regression",
            "solver_steps": 0,
            "remote_jobs": 0,
        },
    ],
    "created_at": "2026-12-30T07:55:50.277672+00:00",
    "updates": [
        {
            "at": "2026-12-30T08:05:22.570240+00:00",
            "observation": "13/13 predeclared illegal mutations false-accepted by X158; X160 strict rejections 13/13; legal controls accepted 4/4; no falsification condition met; 0 solver steps and 0 remote jobs.",
        }
    ],
}

EVIDENCE_PROBES = (
    "wrong_prereg_target_x157",
    "missing_prereg",
    "no_git_source_commit",
    "uncommitted_target_drift",
    "prereg_wrong_lane",
    "prereg_empty_hypothesis",
    "prereg_missing_predicted_magnitude",
)
INVALID_PROBES = (
    "committed_prereg_hash_stale",
    *EVIDENCE_PROBES,
    "grid_shape_int_to_float",
    "anchor_speed_float_to_int",
    "ftt_ci_false_eligible",
    "transposed_grid_flow_through",
)
LEGAL_CONTROLS = (
    "correct_prereg_git_bundle",
    "strict_artifact_original",
    "harmless_artifact_metadata",
    "constant_stationary_protocol",
)
FLOAT_META_FIELDS = (
    "L_max_m",
    "anchor_speed_kn",
    "anchor_speed_mps",
    "nu_m2_s",
    "re_anchor",
    "resolved_reynolds",
    "rho_kg_m3",
    "wsa_m2",
)
FLOAT_CONFIG_FIELDS = ("reynolds", "resolved_reynolds")
FLOAT_RESULT_FIELDS = (
    "Ct_cv",
    "Ct_fric",
    "Ct_wall_total",
    "ct_reference",
    "reference_error_pct",
    "observer_difference_pct",
)


def _reject_constant(token: str) -> None:
    raise ValueError(f"non-standard JSON constant: {token}")


def _finite_float(token: str) -> float:
    value = float(token)
    if not math.isfinite(value):
        raise ValueError(f"non-finite JSON number: {token}")
    return value


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def load_json_strict(path: Path) -> Any:
    return json.loads(
        path.read_text(encoding="utf-8"),
        parse_constant=_reject_constant,
        parse_float=_finite_float,
        object_pairs_hook=_unique_object,
    )


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _json_safe(value: Any) -> Any:
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {key: _json_safe(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_json_safe(item) for item in value]
    return value


def _correct_prereg_text() -> str:
    return json.dumps(CORRECT_X160_PREREG, ensure_ascii=False, indent=2) + "\n"


def _target_code_matches() -> bool:
    try:
        return sha256_file(Path(x160.__file__)) == TARGET_CODE_SHA256
    except OSError:
        return False


def _git_blob_sha256(root: Path, rel: Path, commit: str) -> str | None:
    if not COMMIT_RE.fullmatch(commit):
        return None
    try:
        proc = subprocess.run(
            ["git", "show", f"{commit}:{rel.as_posix()}"],
            cwd=root,
            check=True,
            capture_output=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return hashlib.sha256(proc.stdout).hexdigest()


def _make_root(source: Path, prereg_text: str | None, git: bool) -> Path:
    root = Path(tempfile.mkdtemp(prefix="x164_audit_"))
    x160._copy_reference_inputs(source, root)
    if prereg_text is not None:
        path = root / x160.PREREG_REL
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(prereg_text, encoding="utf-8")
    if git:
        env = dict(os.environ)
        env.update(
            {
                "GIT_AUTHOR_DATE": "2026-12-30T00:00:00Z",
                "GIT_COMMITTER_DATE": "2026-12-30T00:00:00Z",
            }
        )
        subprocess.run(["git", "init", "-q"], cwd=root, check=True)
        subprocess.run(["git", "config", "user.email", "audit@example.invalid"], cwd=root, check=True)
        subprocess.run(["git", "config", "user.name", "audit"], cwd=root, check=True)
        subprocess.run(["git", "add", "."], cwd=root, check=True)
        subprocess.run(["git", "commit", "-q", "-m", "base"], cwd=root, check=True, env=env)
    return root


def _prereg_variant(name: str) -> str:
    value = copy.deepcopy(CORRECT_X160_PREREG)
    if name == "wrong_prereg_target_x157":
        return (REPO_ROOT / x160.PREREG_REL).read_text(encoding="utf-8")
    if name == "prereg_wrong_lane":
        value["lane"] = "X999"
    elif name == "prereg_empty_hypothesis":
        value["hypothesis"] = ""
    elif name == "prereg_missing_predicted_magnitude":
        del value["predicted_magnitude"]
    else:
        raise ValueError(name)
    return json.dumps(value, ensure_ascii=False, indent=2) + "\n"


def strict_check_evidence(
    evidence_path: Path, markdown_path: Path, repo_root: Path | None = None
) -> bool:
    """Fail-closed X164 gate for the X160 X158-audit evidence bundle."""
    root = Path(repo_root) if repo_root is not None else REPO_ROOT
    try:
        if not _target_code_matches():
            return False
        saved = load_json_strict(evidence_path)
        if not isinstance(saved, dict):
            return False
        target = saved.get("target")
        prereg = saved.get("prereg")
        source_input = saved.get("input")
        if not isinstance(target, dict) or not isinstance(prereg, dict) or not isinstance(source_input, dict):
            return False
        if target.get("path") != x160.TARGET_REL.as_posix():
            return False
        if target.get("sha256") != PINNED_INPUT_SHA256[x160.TARGET_REL.as_posix()]:
            return False
        commit = target.get("commit")
        if not isinstance(commit, str) or not COMMIT_RE.fullmatch(commit):
            return False
        if _git_blob_sha256(root, x160.TARGET_REL, commit) != target["sha256"]:
            return False
        if prereg.get("path") != x160.PREREG_REL.as_posix():
            return False
        if prereg.get("sha256") != REGISTERED_PREREG_SHA256:
            return False
        if sha256_file(root / x160.PREREG_REL) != REGISTERED_PREREG_SHA256:
            return False
        for rel, wanted in PINNED_INPUT_SHA256.items():
            if rel == x160.TARGET_REL.as_posix():
                continue
            if sha256_file(root / rel) != wanted:
                return False
        for key, rel in (
            ("artifact_sha256", x160.ARTIFACT_REL),
            ("results_sha256", x160.RESULTS_REL),
            ("case_sha256", x160.CASE_REL),
        ):
            if source_input.get(key) != PINNED_INPUT_SHA256[rel.as_posix()]:
                return False
        fresh = x160.build_payload(root)
        return x160.strict_equal(saved, fresh) and markdown_path.read_text(
            encoding="utf-8"
        ) == x160.render_markdown(fresh)
    except (OSError, ValueError, KeyError, TypeError, OverflowError):
        return False


def strict_validate_artifact(
    artifact: dict[str, Any], repo_root: Path | None = None
) -> list[str]:
    """Add strict grid/float type contracts to the X160 artifact gate."""
    root = Path(repo_root) if repo_root is not None else REPO_ROOT
    errors = x160.strict_validate_artifact(artifact, root)
    if errors:
        return errors
    meta = artifact["benchmark_meta"]
    config = artifact["configuration"]
    result = artifact["result"]
    results = load_json_strict(root / x160.RESULTS_REL)
    result_row = x160._results_row(results)
    grid_shape = meta.get("grid_shape")
    if (
        not isinstance(grid_shape, list)
        or not grid_shape
        or any(type(value) is not int or value <= 0 for value in grid_shape)
    ):
        errors.append("benchmark_meta.grid_shape must contain strict positive integers")
    elif grid_shape != [80, 40, 40]:
        errors.append("benchmark_meta.grid_shape is not the registered S0-A5 grid")
    elif not x160.strict_equal(grid_shape, result_row.get("grid_shape")):
        errors.append("benchmark_meta.grid_shape has a coerced type mismatch")
    if meta.get("grid") != "G1":
        errors.append("benchmark_meta.grid is not the registered S0-A5 grid id")
    for key in FLOAT_META_FIELDS:
        value = meta.get(key)
        if type(value) is not float or not math.isfinite(value):
            errors.append(f"benchmark_meta.{key} must be a strict finite float")
    for key in FLOAT_CONFIG_FIELDS:
        value = config.get(key)
        if type(value) is not float or not math.isfinite(value):
            errors.append(f"configuration.{key} must be a strict finite float")
    for key in FLOAT_RESULT_FIELDS:
        value = result.get(key)
        if type(value) is not float or not math.isfinite(value):
            errors.append(f"result.{key} must be a strict finite float")
    return errors


def _synthetic_protocol_artifact(kind: str, grid_shape: list[int] | None = None) -> dict[str, Any]:
    total_steps = 1842
    warmup = 300
    post_count = total_steps - warmup
    values: list[float] = []
    for index in range(total_steps):
        if index < warmup or kind == "constant":
            value = 1.0
        else:
            value = 1.0 + 0.05 * math.sin(2.0 * math.pi * (index - warmup) / 240.0)
        values.append(value)
    rows = [
        {"step": index + 1, "ct_cv": value, "ct_fric": 0.0, "ct_wall_total": value}
        for index, value in enumerate(values)
    ]
    return {
        "ct_time_series": rows,
        "benchmark_meta": {
            "grid_shape": grid_shape or [80, 40, 40],
            "window_start_steps": warmup,
            "warmup_steps": warmup,
        },
        "configuration": {"lattice_speed": 0.6},
    }


def strict_protocol_eligibility(
    artifact: dict[str, Any], repo_root: Path | None = None
) -> dict[str, Any]:
    """Protocol diagnostics using streamwise x and FTT-blocked CI95."""
    root = Path(repo_root) if repo_root is not None else REPO_ROOT
    try:
        rows = x160._validate_series(artifact)
        meta = artifact["benchmark_meta"]
        config = artifact["configuration"]
        grid_shape = meta.get("grid_shape")
        if (
            not isinstance(grid_shape, list)
            or not grid_shape
            or any(type(value) is not int or value <= 0 for value in grid_shape)
        ):
            return {"eligible": False, "reason": "invalid_grid_shape"}
        window_start = meta.get("window_start_steps")
        warmup = meta.get("warmup_steps")
        if (
            type(window_start) is not int
            or type(warmup) is not int
            or window_start < 0
            or warmup < 0
            or window_start > rows[-1]["step"]
        ):
            return {"eligible": False, "reason": "invalid_warmup_metadata"}
        lattice_speed = x160._number(config.get("lattice_speed"), "configuration.lattice_speed")
        if lattice_speed <= 0.0:
            return {"eligible": False, "reason": "invalid_lattice_speed"}
        domain_lu = float(grid_shape[0])
        flow_through_steps = domain_lu / lattice_speed
        effective_warmup = max(window_start, warmup)
        post = rows[effective_warmup:]
        if not post:
            return {"eligible": False, "reason": "empty_post_warmup_window"}
        from tensorlbm.force_convergence import assess_force_stationarity

        equal = assess_force_stationarity(
            [row["ct_cv"] for row in post],
            block_size=max(1, len(post) // 8),
            minimum_blocks=8,
        ).to_dict()
        ftt_block_size = max(1, int(flow_through_steps))
        ftt = assess_force_stationarity(
            [row["ct_cv"] for row in post],
            block_size=ftt_block_size,
            minimum_blocks=8,
        ).to_dict()
        case = load_json_strict(root / x160.CASE_REL)
        identity = x160._case_identity(case)
        results = load_json_strict(root / x160.RESULTS_REL)
        result_row = x160._results_row(results)
        drift = ftt["half_mean_drift_pct"]
        trend = ftt["linear_trend_pct"]
        ci95 = ftt["confidence95_half_width_pct"]
        eligible = bool(
            identity["anchor"] == result_row.get("anchor")
            and effective_warmup / flow_through_steps >= 2.0
            and len(post) / len(rows) >= 0.2
            and ftt["block_count"] >= 8
            and drift is not None and drift <= 2.0
            and trend is not None and trend <= 1.0
            and ci95 is not None and ci95 <= 1.0
            and rows[-1]["step"] / flow_through_steps >= 5.0
        )
        return {
            "eligible": eligible,
            "reason": "protocol_preconditions_and_stationarity" if eligible else "protocol_preconditions_or_stationarity_failed",
            "domain_dimension": "x",
            "flow_through_steps": flow_through_steps,
            "effective_warmup_steps": effective_warmup,
            "warmup_ftt": effective_warmup / flow_through_steps,
            "window_fraction": len(post) / len(rows),
            "n_ftt_blocks": ftt["block_count"],
            "half_mean_drift_pct": drift,
            "linear_trend_pct": trend,
            "confidence95_half_width_pct": ci95,
            "equal_block_ci95_pct": equal["confidence95_half_width_pct"],
            "ftt_block_ci95_pct": ci95,
            "total_flow_through": rows[-1]["step"] / flow_through_steps,
            "ct_normalization": "C_T = R_T / (0.5 rho V^2 S_wetted); total force only",
        }
    except (OSError, ValueError, KeyError, TypeError, OverflowError):
        return {"eligible": False, "reason": "invalid_protocol_inputs"}


def _committed_bundle_probe() -> dict[str, Any]:
    evidence_path = REPO_ROOT / x160.EVIDENCE_REL
    markdown_path = REPO_ROOT / x160.MARKDOWN_REL
    accepted = x160.check_evidence(REPO_ROOT)
    proc = subprocess.run(
        [sys.executable, str(Path(x160.__file__)), "--check-evidence"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    saved = load_json_strict(evidence_path)
    return {
        "probe": "committed_prereg_hash_stale",
        "category": "broken_reproduction",
        "x160_accepted": accepted,
        "x160_cli_rc": proc.returncode,
        "recorded_prereg_sha256": saved["prereg"]["sha256"],
        "repository_prereg_sha256": sha256_file(REPO_ROOT / x160.PREREG_REL),
        "registered_prereg_sha256": REGISTERED_PREREG_SHA256,
        "x164_rejected": not strict_check_evidence(evidence_path, markdown_path, REPO_ROOT),
    }


def _evidence_probe(name: str) -> dict[str, Any]:
    if name == "missing_prereg":
        prereg_text = None
    elif name in {"no_git_source_commit", "uncommitted_target_drift"}:
        prereg_text = _correct_prereg_text()
    else:
        prereg_text = _prereg_variant(name)
    root = _make_root(REPO_ROOT, prereg_text, git=name != "no_git_source_commit")
    try:
        if name == "uncommitted_target_drift":
            target_path = root / x160.TARGET_REL
            target_path.write_text(
                target_path.read_text(encoding="utf-8") + "\n# uncommitted audit drift\n",
                encoding="utf-8",
            )
        x160.write_evidence(root)
        evidence_path = root / x160.EVIDENCE_REL
        markdown_path = root / x160.MARKDOWN_REL
        accepted = x160.check_evidence(root)
        saved = load_json_strict(evidence_path)
        strict_ok = strict_check_evidence(evidence_path, markdown_path, root)
        return {
            "probe": name,
            "category": "evidence_provenance",
            "x160_accepted": accepted,
            "target_commit_is_null": saved["target"]["commit"] is None,
            "prereg_sha256_is_null": saved["prereg"]["sha256"] is None,
            "recorded_target_sha256": saved["target"]["sha256"],
            "recorded_prereg_sha256": saved["prereg"]["sha256"],
            "git_blob_matches_recorded_sha": _git_blob_sha256(
                root, x160.TARGET_REL, saved["target"]["commit"] or ""
            )
            == saved["target"]["sha256"],
            "x164_rejected": not strict_ok,
        }
    finally:
        shutil.rmtree(root)


def _artifact_type_probe(name: str, base: dict[str, Any]) -> dict[str, Any]:
    mutated = copy.deepcopy(base)
    if name == "grid_shape_int_to_float":
        mutated["benchmark_meta"]["grid_shape"] = [
            float(value) for value in mutated["benchmark_meta"]["grid_shape"]
        ]
    elif name == "anchor_speed_float_to_int":
        mutated["benchmark_meta"]["anchor_speed_kn"] = int(
            mutated["benchmark_meta"]["anchor_speed_kn"]
        )
    else:
        raise ValueError(name)
    target_errors = x160.strict_validate_artifact(mutated, REPO_ROOT)
    strict_errors = strict_validate_artifact(mutated, REPO_ROOT)
    return {
        "probe": name,
        "category": "artifact_type",
        "x160_accepted": not target_errors,
        "x160_errors": target_errors,
        "x164_rejected": bool(strict_errors),
        "x164_errors": strict_errors,
    }


def _protocol_probe(name: str) -> dict[str, Any]:
    if name == "ftt_ci_false_eligible":
        artifact = _synthetic_protocol_artifact("sine")
    elif name == "transposed_grid_flow_through":
        artifact = _synthetic_protocol_artifact("constant", [40, 80, 40])
    else:
        raise ValueError(name)
    target = x160.protocol_eligibility(artifact, REPO_ROOT)
    strict = strict_protocol_eligibility(artifact, REPO_ROOT)
    if name == "ftt_ci_false_eligible":
        return {
            "probe": name,
            "category": "protocol_ci",
            "x160_accepted": target["eligible"],
            "x160_equal_block_ci95_pct": target["confidence95_half_width_pct"],
            "x164_ftt_block_ci95_pct": strict["ftt_block_ci95_pct"],
            "x164_rejected": not strict["eligible"],
        }
    defect = not math.isclose(
        target["flow_through_steps"],
        strict["flow_through_steps"],
        rel_tol=REL_TOL,
        abs_tol=0.0,
    )
    return {
        "probe": name,
        "category": "protocol_dimension",
        "x160_accepted": None,
        "x160_flow_through_steps": target["flow_through_steps"],
        "x164_flow_through_steps": strict["flow_through_steps"],
        "x160_defect_observed": defect,
        "x164_rejected": defect,
    }


def _correct_bundle_control() -> dict[str, Any]:
    root = _make_root(REPO_ROOT, _correct_prereg_text(), git=True)
    try:
        x160.write_evidence(root)
        evidence_path = root / x160.EVIDENCE_REL
        markdown_path = root / x160.MARKDOWN_REL
        return {
            "control": "correct_prereg_git_bundle",
            "x160_accepted": x160.check_evidence(root),
            "x164_accepted": strict_check_evidence(evidence_path, markdown_path, root),
        }
    finally:
        shutil.rmtree(root)


def _artifact_control(name: str, base: dict[str, Any]) -> dict[str, Any]:
    artifact = copy.deepcopy(base)
    if name == "harmless_artifact_metadata":
        artifact["audit_note"] = "harmless top-level metadata"
    elif name != "strict_artifact_original":
        raise ValueError(name)
    return {
        "control": name,
        "x160_accepted": not x160.strict_validate_artifact(artifact, REPO_ROOT),
        "x164_accepted": not strict_validate_artifact(artifact, REPO_ROOT),
    }


def _protocol_control() -> dict[str, Any]:
    artifact = _synthetic_protocol_artifact("constant")
    return {
        "control": "constant_stationary_protocol",
        "x160_accepted": x160.protocol_eligibility(artifact, REPO_ROOT)["eligible"],
        "x164_accepted": strict_protocol_eligibility(artifact, REPO_ROOT)["eligible"],
    }


def build_payload(repo_root: Path | None = None) -> dict[str, Any]:
    root = Path(repo_root) if repo_root is not None else REPO_ROOT
    original = load_json_strict(root / x160.ARTIFACT_REL)
    base = x160.normalized_control(original, root)
    mutations = [_committed_bundle_probe()]
    mutations.extend(_evidence_probe(name) for name in EVIDENCE_PROBES)
    mutations.extend(
        [
            _artifact_type_probe("grid_shape_int_to_float", base),
            _artifact_type_probe("anchor_speed_float_to_int", base),
            _protocol_probe("ftt_ci_false_eligible"),
            _protocol_probe("transposed_grid_flow_through"),
        ]
    )
    controls = [
        _correct_bundle_control(),
        _artifact_control("strict_artifact_original", base),
        _artifact_control("harmless_artifact_metadata", base),
        _protocol_control(),
    ]
    false_accepts = sum(
        bool(row["x160_accepted"])
        for row in mutations
        if row["category"] in {"evidence_provenance", "artifact_type", "protocol_ci"}
    )
    ftt_false = sum(
        row["probe"] == "ftt_ci_false_eligible" and bool(row["x160_accepted"])
        for row in mutations
    )
    dimension_defects = sum(
        row["probe"] == "transposed_grid_flow_through" and bool(row["x160_defect_observed"])
        for row in mutations
    )
    strict_rejections = sum(bool(row["x164_rejected"]) for row in mutations)
    controls_accepted = sum(bool(row["x164_accepted"]) for row in controls)
    current_rc = mutations[0]["x160_cli_rc"]
    payload = {
        "schema": SCHEMA,
        "target": {
            "path": TARGET_REL.as_posix(),
            "commit": "46d2f32645798bdf5c74dde930e81534798ea7bc",
            "sha256": sha256_file(root / TARGET_REL),
            "matches_prereg": sha256_file(root / TARGET_REL) == TARGET_CODE_SHA256,
        },
        "prereg": {
            "path": PREREG_REL.as_posix(),
            "sha256": sha256_file(root / PREREG_REL),
        },
        "scope": {
            "solver_steps": 0,
            "remote_jobs": 0,
            "gpu_jobs": 0,
            "physical_validation": False,
            "ct_normalization": "not_applicable_static_evidence_audit",
            "threat_model": "Pinned code/input replay plus one-variable provenance, type, and protocol probes.",
        },
        "input": {
            "artifact": x160.ARTIFACT_REL.as_posix(),
            "artifact_sha256": sha256_file(root / x160.ARTIFACT_REL),
            "results_sha256": sha256_file(root / x160.RESULTS_REL),
            "case_sha256": sha256_file(root / x160.CASE_REL),
            "x160_evidence_json_sha256": sha256_file(root / x160.EVIDENCE_REL),
            "x160_evidence_markdown_sha256": sha256_file(root / x160.MARKDOWN_REL),
        },
        "mutations": mutations,
        "controls": controls,
        "summary": {
            "n_invalid_probes": len(mutations),
            "current_x160_check_evidence_rc": current_rc,
            "n_x160_false_accept": false_accepts,
            "n_x160_ftt_ci_false_eligible": ftt_false,
            "n_x160_dimension_diagnostic_defect": dimension_defects,
            "n_x164_strict_rejection": strict_rejections,
            "n_controls": len(controls),
            "n_x164_control_accept": controls_accepted,
            "defect_reproduced": current_rc == 1
            and false_accepts == 10
            and ftt_false == 1
            and dimension_defects == 1
            and strict_rejections == 12
            and controls_accepted == 4,
        },
        "findings": [
            {
                "id": "X164-F1",
                "severity": "high",
                "finding": "The committed X158-audit bundle is stale: its recorded preregistration hash matches neither the repository file nor the registered X158 preregistration, and X160 --check-evidence exits 1.",
                "remediation": "Version the registered X158 preregistration with the evidence and require its pinned SHA-256 before reproduction.",
            },
            {
                "id": "X164-F2",
                "severity": "high",
                "finding": "After evidence regeneration, X160 accepts wrong or missing preregistration, null Git provenance, uncommitted target drift, and preregistration semantic drift.",
                "remediation": "Require pinned preregistration/input/target hashes, a 40-hex commit, and a Git blob whose SHA-256 equals the recorded target hash.",
            },
            {
                "id": "X164-F3",
                "severity": "medium",
                "finding": "The X160 artifact gate accepts grid-shape int-to-float and anchor-speed float-to-int coercion through ordinary Python equality and numeric comparison.",
                "remediation": "Require strict integer grid dimensions and strict finite floats for registered numeric metadata.",
            },
            {
                "id": "X164-F4",
                "severity": "high",
                "finding": "X160 protocol diagnostics use equal-sized blocks for CI95 and the maximum grid dimension for flow-through time; a synthetic history is falsely eligible with equal-block CI95 below 1% but FTT-block CI95 above 1%.",
                "remediation": "Use the streamwise x dimension and complete flow-through-time blocks with at least eight blocks for CI95.",
            },
        ],
        "checks_not_run": [
            "No solver step, new force history, remote job, GPU job, concurrency, permission, rollback, or resource-exhaustion test was performed.",
            "No physical C_T accuracy or engineering acceptance is claimed; synthetic histories test protocol semantics only.",
            "No different-model or human independent review was performed.",
        ],
        "overstated_claims": [
            "The 12 invalid probes are a predeclared adversarial sample, not a proof that all possible evidence attacks are covered.",
            "A strict evidence gate does not establish physical accuracy or engineering acceptance.",
        ],
        "disposition": "request_changes_to_x160_preregistration_provenance_type_and_protocol_contracts",
    }
    return _json_safe(payload)


def render_markdown(payload: dict[str, Any]) -> str:
    summary = payload["summary"]
    lines = [
        "# X164 — adversarial audit of the X160 X158-evidence gate",
        "",
        "## Scope and independence",
        "",
        f"Target: `{payload['target']['path']}` at `{payload['target']['commit']}`.",
        "The review reconstructs evidence reproduction, strict artifact typing, and protocol eligibility from source, then replays pinned inputs and synthetic histories. The executor shares the author's model family; independence is limited to separate implementation and raw-artifact replay.",
        "",
        "No solver or remote job is used. This is a static evidence-contract audit, not a physical-accuracy result.",
        "",
        "## Predeclared probes",
        "",
        f"- Current X160 `--check-evidence` rc: `{summary['current_x160_check_evidence_rc']}`.",
        f"- X160 false accepts: `{summary['n_x160_false_accept']}/10`.",
        f"- X160 FTT-CI false eligible: `{summary['n_x160_ftt_ci_false_eligible']}/1`.",
        f"- X160 dimension diagnostic defects: `{summary['n_x160_dimension_diagnostic_defect']}/1`.",
        f"- X164 strict rejections: `{summary['n_x164_strict_rejection']}/{summary['n_invalid_probes']}`.",
        f"- Legal controls accepted: `{summary['n_x164_control_accept']}/{summary['n_controls']}`.",
        "",
        "| probe | X160 accepted/observed | X164 rejected | detail |",
        "|---|---:|---:|---|",
    ]
    for row in payload["mutations"]:
        if row["probe"] == "committed_prereg_hash_stale":
            detail = f"rc={row['x160_cli_rc']}; recorded={row['recorded_prereg_sha256'][:12]}; repo={row['repository_prereg_sha256'][:12]}; registered={row['registered_prereg_sha256'][:12]}"
            observed = row["x160_cli_rc"]
        elif row["probe"] == "ftt_ci_false_eligible":
            detail = f"equal CI95={row['x160_equal_block_ci95_pct']:.6f}%; FTT CI95={row['x164_ftt_block_ci95_pct']:.6f}%"
            observed = str(row["x160_accepted"]).lower()
        elif row["probe"] == "transposed_grid_flow_through":
            detail = f"X160 FTT={row['x160_flow_through_steps']:.6f}; X164 FTT={row['x164_flow_through_steps']:.6f}"
            observed = str(row["x160_defect_observed"]).lower()
        elif row["category"] == "artifact_type":
            detail = "; ".join(row["x164_errors"][:2])
            observed = str(row["x160_accepted"]).lower()
        else:
            detail = f"commit_null={row['target_commit_is_null']}; prereg_null={row['prereg_sha256_is_null']}; blob_match={row['git_blob_matches_recorded_sha']}"
            observed = str(row["x160_accepted"]).lower()
        lines.append(f"| `{row['probe']}` | {observed} | {str(row['x164_rejected']).lower()} | {detail} |")
    lines.extend(["", "## Legal controls", "", "| control | X160 accepted | X164 accepted |", "|---|---:|---:|"])
    for row in payload["controls"]:
        lines.append(f"| `{row['control']}` | {str(row['x160_accepted']).lower()} | {str(row['x164_accepted']).lower()} |")
    lines.extend(["", "## Severity-ranked findings", ""])
    for finding in payload["findings"]:
        lines.extend([f"### {finding['id']} — {finding['severity']}", "", finding["finding"], "", f"Remediation: {finding['remediation']}", ""])
    lines.extend(["## Error judgment", ""])
    lines.append("No experimental C_T baseline is used, so the question 'is the error <3%' is not applicable. The audit criteria are predeclared probe rejection, legal-control acceptance, and strict evidence provenance.")
    lines.extend(["", "## Limitations and checks not run", ""])
    lines.extend(f"- {item}" for item in payload["checks_not_run"])
    lines.extend(["", "## Overstated claims", ""])
    lines.extend(f"- {item}" for item in payload["overstated_claims"])
    lines.extend(["", "## Disposition", "", "**Request changes** to X160 preregistration, provenance, type, and protocol contracts. Status: **待独立复核**.", ""])
    return "\n".join(lines)


def write_evidence(repo_root: Path | None = None) -> dict[str, Any]:
    root = Path(repo_root) if repo_root is not None else REPO_ROOT
    payload = build_payload(root)
    _write_json(root / EVIDENCE_REL, payload)
    (root / MARKDOWN_REL).write_text(render_markdown(payload), encoding="utf-8")
    return payload


def check_evidence(repo_root: Path | None = None) -> bool:
    root = Path(repo_root) if repo_root is not None else REPO_ROOT
    try:
        saved = load_json_strict(root / EVIDENCE_REL)
        fresh = build_payload(root)
        return x160.strict_equal(saved, fresh) and (root / MARKDOWN_REL).read_text(
            encoding="utf-8"
        ) == render_markdown(fresh)
    except (OSError, ValueError, KeyError, TypeError, OverflowError):
        return False


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--write", action="store_true", help="write JSON and Markdown evidence")
    mode.add_argument("--check-evidence", action="store_true", help="verify committed evidence reproduces")
    args = parser.parse_args(argv)
    if args.write:
        payload = write_evidence()
        print(json.dumps({"written": [str(EVIDENCE_REL), str(MARKDOWN_REL)], "summary": payload["summary"]}, ensure_ascii=False))
        return 0
    if args.check_evidence:
        ok = check_evidence()
        print(json.dumps({"evidence_reproduces": ok}, ensure_ascii=False))
        return 0 if ok else 1
    payload = build_payload()
    print(json.dumps({"defect_reproduced": payload["summary"]["defect_reproduced"], "summary": payload["summary"]}, ensure_ascii=False))
    return 0 if payload["summary"]["defect_reproduced"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
