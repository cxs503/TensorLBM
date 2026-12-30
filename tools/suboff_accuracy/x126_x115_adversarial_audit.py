#!/usr/bin/env python3
"""X126 - adversarial audit of the X115 sensitivity-admissibility gate.

The audit independently reconstructs the frozen X56 snapshot, then challenges
whether X115 binds its stationarity decision to physical and schema provenance.
It runs no flow solver and makes no physical-accuracy claim.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
import json
import math
import re
import subprocess
import sys
import time
from decimal import Decimal, ROUND_CEILING, ROUND_FLOOR
from pathlib import Path
from typing import Any, Sequence

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
for _path in (SRC, ROOT):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from tensorlbm.suboff_cad import SuboffConfig  # noqa: E402
from tensorlbm.suboff_fast_cpu import BASE_MULTS  # noqa: E402
from tools.suboff_accuracy.x19_variant_sensitivity import variant_geometry  # noqa: E402

TARGET_PATH = Path(__file__).with_name("x115_sensitivity_admissibility.py")
DEFAULT_SOURCE = ROOT / "docs/suboff_accuracy/X56_sensitivity_robustness.json"
DEFAULT_OUT = ROOT / "docs/suboff_accuracy/X126_x115_adversarial_audit.json"
DEFAULT_MD = ROOT / "docs/suboff_accuracy/X126_x115_adversarial_audit.md"

SCHEMA = "suboff-accuracy/x126-x115-adversarial-audit/v1"
SOURCE_SCHEMA = "suboff-acc/x56-sensitivity-robustness/v1"
LENGTHS = (12, 20)
H_VALUES = (0.01, 0.05, 0.1)
WINDOWS = ("last1", "tail20", "tail50")
PARAMS = ("u_in", "re", "eps", "r_over_l", "l_over_d_mult", "nose_len_mult", "stern_len_mult")
REPEAT_SPECS = (
    ("u_in", 0.01, 1),
    ("eps", 0.10, -1),
    ("r_over_l", 0.05, 1),
    ("re", 0.05, 1),
    ("l_over_d_mult", 0.10, -1),
    ("nose_len_mult", 0.05, 1),
)
BASE_U = 0.06
BASE_RE = 1000.0
BASE_EPS = 0.5
RHO0 = 1.0
STEPS = 60
THREADS = 2
PROCS = 1
DOMAIN_LF = 6.0
REL_TOL = 1.0e-12
CT_NORMALIZATION = "fx/(0.5*rho0*u_in^2*variant_wetted_area)"
MUTATIONS = (
    "forge_physical_ftt_coherently",
    "change_tagged_re_metadata",
    "change_tagged_geometry_metadata",
    "duplicate_repeat_identity",
    "replace_base_end_with_forged_run",
    "numeric_string_elasticity_metric",
    "fractional_length_truncated_to_12",
    "boolean_eps_rank_promoted_to_one",
    "false_finite_flag",
    "wrong_ct_normalization_declaration",
    "contradictory_stationarity_verdict",
    "design_run_count_mismatch",
    "coherent_area_forgery_on_repeat",
    "change_inner_run_tag",
)


class GateError(ValueError):
    """Raised when frozen X56 evidence violates the strict contract."""


def _load_target() -> Any:
    spec = importlib.util.spec_from_file_location("_x126_x115_target", TARGET_PATH)
    if spec is None or spec.loader is None:
        raise ImportError("cannot load X115 target")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


TARGET = _load_target()


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _display(path: Path) -> str:
    try:
        return path.resolve().relative_to(ROOT.resolve()).as_posix()
    except ValueError:
        return path.name


def _mean(values: Sequence[float]) -> float:
    return math.fsum(values) / len(values) if values else math.nan


def _scale(values: Sequence[float]) -> float:
    value = abs(_mean(values))
    return value if value > 1.0e-30 else 1.0e-30


def _rel(value: float, reference: float) -> float:
    return abs(value - reference) / max(abs(reference), 1.0e-300)


def _real(value: Any, name: str) -> float:
    if type(value) not in (int, float):
        raise GateError(f"{name} must be a JSON real number")
    out = float(value)
    if not math.isfinite(out):
        raise GateError(f"{name} must be finite")
    return out


def _integer(value: Any, name: str) -> int:
    if type(value) is not int:
        raise GateError(f"{name} must be a JSON integer")
    return value


def _boolean(value: Any, name: str) -> bool:
    if type(value) is not bool:
        raise GateError(f"{name} must be a JSON boolean")
    return value


def _close(value: Any, reference: float, name: str, tol: float = REL_TOL) -> float:
    number = _real(value, name)
    difference = _rel(number, reference)
    if difference > tol:
        raise GateError(f"{name} differs from reconstruction by {difference:.3e}")
    return difference


def _no_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in pairs:
        if key in out:
            raise GateError(f"duplicate JSON key: {key}")
        out[key] = value
    return out


def load_source(path: Path = DEFAULT_SOURCE) -> dict[str, Any]:
    try:
        source = json.loads(
            path.read_text(encoding="utf-8"), object_pairs_hook=_no_duplicate_keys
        )
    except (OSError, json.JSONDecodeError) as exc:
        raise GateError("cannot read X56 source JSON") from exc
    if not isinstance(source, dict) or source.get("schema") != SOURCE_SCHEMA:
        raise GateError("unexpected source schema")
    return source


def _expected_tags() -> set[str]:
    tags: set[str] = set()
    for length in LENGTHS:
        tags.add(f"L{length}_base_start")
        tags.add(f"L{length}_base_end")
        for param in PARAMS:
            for h_rel in H_VALUES:
                for sign in (1, -1):
                    tags.add(f"L{length}_{param}_h{h_rel:g}_s{sign:+d}_r0")
        for param, h_rel, sign in REPEAT_SPECS:
            tags.add(f"L{length}_{param}_h{h_rel:g}_s{sign:+d}_r1")
    return tags


def _parse_tag(tag: str) -> tuple[int, str | None, float | None, int | None, int]:
    if tag in {f"L{length}_base_{edge}" for length in LENGTHS for edge in ("start", "end")}:
        length = int(tag.split("_")[0][1:])
        return length, None, None, None, 0
    match = re.fullmatch(r"L(\d+)_(.+)_h([0-9.]+)_s([+-]1)_r([01])", tag)
    if match is None:
        raise GateError(f"invalid run tag: {tag}")
    length = int(match.group(1))
    param = match.group(2)
    h_rel = float(match.group(3))
    sign = 1 if match.group(4) == "+1" else -1
    repeat = int(match.group(5))
    if length not in LENGTHS or param not in PARAMS or h_rel not in H_VALUES:
        raise GateError(f"run tag outside frozen design: {tag}")
    return length, param, h_rel, sign, repeat


def _expected_parameter_values(
    length: int, param: str | None, h_rel: float | None, sign: int | None
) -> tuple[float, float, float, dict[str, float]]:
    mults = {key: float(value) for key, value in BASE_MULTS.items()}
    u_in, re_value, eps = BASE_U, BASE_RE, BASE_EPS
    if param is not None:
        assert h_rel is not None and sign in (-1, 1)
        factor = 1.0 + sign * h_rel
        if param == "u_in":
            u_in *= factor
        elif param == "re":
            re_value *= factor
        elif param == "eps":
            eps *= factor
        elif param == "r_over_l":
            mults["r_over_l"] = float(SuboffConfig().r_over_l) * factor
        else:
            mults[param] *= factor
    return u_in, re_value, eps, mults


def _betacf(a: float, b: float, x: float) -> float:
    """Continued fraction for the regularized incomplete beta function."""
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < 1.0e-300:
        d = 1.0e-300
    d = 1.0 / d
    h = d
    for m in range(1, 301):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < 1.0e-300:
            d = 1.0e-300
        c = 1.0 + aa / c
        if abs(c) < 1.0e-300:
            c = 1.0e-300
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < 1.0e-300:
            d = 1.0e-300
        c = 1.0 + aa / c
        if abs(c) < 1.0e-300:
            c = 1.0e-300
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 3.0e-14:
            break
    return h


def _regularized_beta(x: float, a: float, b: float) -> float:
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    factor = math.exp(
        math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
        + a * math.log(x) + b * math.log1p(-x)
    )
    if x < (a + 1.0) / (a + b + 2.0):
        return factor * _betacf(a, b, x) / a
    return 1.0 - factor * _betacf(b, a, 1.0 - x) / b


def _student_t_cdf(value: float, df: int) -> float:
    x = df / (df + value * value)
    tail = 0.5 * _regularized_beta(x, 0.5 * df, 0.5)
    return 1.0 - tail if value >= 0.0 else tail


def _student_t_ppf975(df: int) -> float:
    low, high = 0.0, 100.0
    for _ in range(100):
        mid = 0.5 * (low + high)
        if _student_t_cdf(mid, df) < 0.975:
            low = mid
        else:
            high = mid
    return 0.5 * (low + high)


def _trend_pct(values: Sequence[float], *, full_window: bool) -> float:
    n = len(values)
    if n < 2:
        return math.inf
    half = values[n // 2 :]
    m = len(half)
    if m < 2:
        return math.inf
    x_mean = (m - 1) / 2.0
    denominator = math.fsum((index - x_mean) ** 2 for index in range(m))
    if denominator <= 0.0:
        return math.inf
    y_mean = _mean(half)
    slope = math.fsum(
        (index - x_mean) * (value - y_mean) for index, value in enumerate(half)
    ) / denominator
    length = n if full_window else m
    return abs(slope) * length / _scale(values) * 100.0


def assess_stationarity(
    values: Sequence[float], *, total_steps: int, warmup_steps: int, flow_through_steps: float
) -> dict[str, Any]:
    """Independent implementation of the frozen stationarity contract."""
    total_steps = _integer(total_steps, "total_steps")
    warmup_steps = _integer(warmup_steps, "warmup_steps")
    flow_through_steps = _real(flow_through_steps, "flow_through_steps")
    if total_steps <= 0 or not 0 <= warmup_steps < total_steps:
        raise GateError("invalid total_steps or warmup_steps")
    if flow_through_steps < 1.0 or len(values) != total_steps:
        raise GateError("invalid flow_through_steps or history length")
    array = [_real(value, "C_T sample") for value in values]
    if any(value <= 0.0 for value in array):
        raise GateError("C_T samples must be positive")
    post = array[warmup_steps:]
    n_post = len(post)
    ftt_decimal = Decimal(str(flow_through_steps))
    n_complete = int(
        (Decimal(n_post) / ftt_decimal).to_integral_value(rounding=ROUND_FLOOR)
    )
    block_bounds: list[list[int]] = []
    block_means: list[float] = []
    if n_complete >= 8:
        for index in range(n_complete):
            start = int(
                (Decimal(index) * ftt_decimal).to_integral_value(rounding=ROUND_CEILING)
            )
            end = int(
                (Decimal(index + 1) * ftt_decimal).to_integral_value(
                    rounding=ROUND_CEILING
                )
            )
            if end <= start or end > n_post:
                raise GateError("invalid discrete flow-through block")
            block_bounds.append([start, end])
            block_means.append(_mean(post[start:end]))
    ci95 = None
    if block_means:
        block_mean = _mean(block_means)
        block_scale = abs(block_mean) if abs(block_mean) > 1.0e-30 else 1.0e-30
        variance = math.fsum((value - block_mean) ** 2 for value in block_means) / (
            len(block_means) - 1
        )
        standard_error_pct = math.sqrt(variance / len(block_means)) / block_scale * 100.0
        ci95 = _student_t_ppf975(len(block_means) - 1) * standard_error_pct
    if n_post < 2:
        drift = math.inf
    else:
        split = n_post // 2
        drift = abs(_mean(post[split:]) - _mean(post[:split])) / _scale(post) * 100.0
    trend_half = _trend_pct(post, full_window=False)
    trend_full = _trend_pct(post, full_window=True)
    warmup_ftt = warmup_steps / flow_through_steps
    window_fraction = n_post / total_steps
    warmup_ok = warmup_ftt >= 2.0
    window_ok = window_fraction >= 0.20
    split_trend_ok = drift <= 2.0 and trend_full <= 1.0
    ci_ok = ci95 is not None and ci95 <= 1.0
    finite_metrics = math.isfinite(drift) and math.isfinite(trend_full)
    stationary = bool(
        n_post >= 2
        and warmup_ok
        and window_ok
        and split_trend_ok
        and ci_ok
        and finite_metrics
    )
    reasons: list[str] = []
    if not warmup_ok:
        reasons.append("warmup_lt_2_ftt")
    if not window_ok:
        reasons.append("window_lt_20pct")
    if not split_trend_ok:
        reasons.append("split_or_trend_exceeds_threshold")
    if n_complete < 8:
        reasons.append("fewer_than_8_ftt_blocks")
    elif not ci_ok:
        reasons.append("ci95_exceeds_threshold")
    if not finite_metrics:
        reasons.append("nonfinite_metric")
    return {
        "stationary": stationary,
        "stationarity_verdict": "stationary" if stationary else "not_stationary",
        "flow_through_steps": flow_through_steps,
        "warmup_steps": warmup_steps,
        "warmup_ftt": warmup_ftt,
        "window_fraction": window_fraction,
        "n_post_warmup_samples": n_post,
        "n_complete_ftt_blocks": n_complete,
        "ftt_block_bounds": block_bounds,
        "ftt_block_means": block_means,
        "half_mean_drift_pct": drift,
        "trend_pct_half_window": trend_half,
        "trend_pct_full_window": trend_full,
        "ci95_pct_ftt_blocks": ci95,
        "post_warmup_mean": _mean(post) if post else None,
        "precondition_warmup_ge_2ftt": warmup_ok,
        "precondition_window_ge_20pct": window_ok,
        "item2_split_half_le_2pct_and_trend_le_1pct": split_trend_ok,
        "item3_ci95_ftt_le_1pct": ci_ok,
        "reasons": reasons,
    }


def _window_mean(values: Sequence[float], window: str) -> float:
    if window == "last1":
        count = 1
    elif window == "tail20":
        count = max(1, len(values) // 5)
    elif window == "tail50":
        count = max(1, len(values) // 2)
    else:
        raise GateError(f"unknown window: {window}")
    return sum(values[-count:]) / count


def _ct_history(run: dict[str, Any]) -> list[float]:
    u_in = _real(run["u_in"], "u_in")
    area = _real(run["area_lu2"], "area_lu2")
    scale = 0.5 * RHO0 * u_in * u_in * area
    return [_real(row[1], "fx") / scale for row in run["fx_history"]]


def _validate_stationarity_metadata(
    archived: Any, assessed: dict[str, Any], tag: str
) -> None:
    expected_keys = {
        "stationary",
        "stationarity_verdict",
        "flow_through_steps",
        "warmup_steps",
        "warmup_ftt",
        "window_fraction",
        "n_post_warmup_samples",
        "ftt_block_size_steps",
        "n_ftt_blocks",
        "half_mean_drift_pct",
        "trend_pct",
        "ci95_pct_ftt_blocks",
        "post_warmup_mean",
        "precondition_warmup_ge_2ftt",
        "precondition_window_ge_20pct",
        "item2_split_half_le_2pct_and_trend_le_1pct",
        "item3_ci95_ftt_le_1pct",
        "reasons",
    }
    if not isinstance(archived, dict) or set(archived) != expected_keys:
        raise GateError(f"{tag}: stationarity metadata keys differ from frozen schema")
    for key in (
        "stationary",
        "precondition_warmup_ge_2ftt",
        "precondition_window_ge_20pct",
        "item2_split_half_le_2pct_and_trend_le_1pct",
        "item3_ci95_ftt_le_1pct",
    ):
        if _boolean(archived[key], f"{tag}.{key}") != assessed[key]:
            raise GateError(f"{tag}: archived {key} differs from recomputation")
    if archived["stationarity_verdict"] != assessed["stationarity_verdict"]:
        raise GateError(f"{tag}: stationarity_verdict contradicts recomputation")
    for archived_key, assessed_key in (
        ("warmup_steps", "warmup_steps"),
        ("n_post_warmup_samples", "n_post_warmup_samples"),
        ("n_ftt_blocks", "n_complete_ftt_blocks"),
    ):
        if _integer(archived[archived_key], f"{tag}.{archived_key}") != assessed[assessed_key]:
            raise GateError(f"{tag}: archived {archived_key} differs from recomputation")
    ftt_size = archived["ftt_block_size_steps"]
    if type(ftt_size) is not int or ftt_size != int(assessed["flow_through_steps"]):
        raise GateError(f"{tag}: ftt_block_size_steps differs from physical FTT")
    for key in (
        "flow_through_steps",
        "warmup_ftt",
        "window_fraction",
        "half_mean_drift_pct",
        "post_warmup_mean",
    ):
        _close(archived[key], float(assessed[key]), f"{tag}.{key}")
    _close(
        archived["trend_pct"],
        assessed["trend_pct_half_window"],
        f"{tag}.trend_pct",
    )
    if assessed["ci95_pct_ftt_blocks"] is None:
        if archived["ci95_pct_ftt_blocks"] is not None:
            raise GateError(f"{tag}: ci95_pct_ftt_blocks must be null")
    else:
        _close(
            archived["ci95_pct_ftt_blocks"],
            assessed["ci95_pct_ftt_blocks"],
            f"{tag}.ci95_pct_ftt_blocks",
        )
    if archived["reasons"] != assessed["reasons"]:
        raise GateError(f"{tag}: archived reasons differ from recomputation")


def _validate_run(tag: str, run: Any) -> dict[str, Any]:
    run_keys = {
        "tag",
        "length_lu",
        "steps",
        "threads",
        "procs",
        "mults",
        "u_in",
        "re",
        "eps",
        "area_lu2",
        "ct_normalization",
        "fx_history",
        "fx_window_means",
        "ct_window_means",
        "stationarity",
        "finite",
        "s_per_step",
        "wall_s",
    }
    length, param, h_rel, sign, repeat = _parse_tag(tag)
    if param is not None:
        run_keys |= {"h_rel", "sign", "param", "repeat_index"}
    if not isinstance(run, dict) or set(run) != run_keys:
        raise GateError(f"{tag}: run keys differ from frozen schema")
    if run["tag"] != tag:
        raise GateError(f"{tag}: inner tag {run['tag']!r} does not match dictionary key")
    if param is not None:
        if run["param"] != param or _integer(run["sign"], f"{tag}.sign") != sign:
            raise GateError(f"{tag}: param/sign metadata differs from tag")
        _close(run["h_rel"], float(h_rel), f"{tag}.h_rel")
        if _integer(run["repeat_index"], f"{tag}.repeat_index") != repeat:
            raise GateError(f"{tag}: repeat_index differs from tag")
    if _integer(run["length_lu"], f"{tag}.length_lu") != length:
        raise GateError(f"{tag}: length_lu differs from tag")
    if _integer(run["steps"], f"{tag}.steps") != STEPS:
        raise GateError(f"{tag}: steps must equal {STEPS}")
    if _integer(run["threads"], f"{tag}.threads") != THREADS:
        raise GateError(f"{tag}: threads must equal {THREADS}")
    if _integer(run["procs"], f"{tag}.procs") != PROCS:
        raise GateError(f"{tag}: procs must equal {PROCS}")
    if _boolean(run["finite"], f"{tag}.finite") is not True:
        raise GateError(f"{tag}: finite flag must be true")
    if run["ct_normalization"] != CT_NORMALIZATION:
        raise GateError(f"{tag}: ct_normalization declaration is not the frozen definition")
    expected_u, expected_re, expected_eps, expected_mults = _expected_parameter_values(
        length, param, h_rel, sign
    )
    _close(run["u_in"], expected_u, f"{tag}.u_in")
    _close(run["re"], expected_re, f"{tag}.re")
    _close(run["eps"], expected_eps, f"{tag}.eps")
    if not isinstance(run["mults"], dict) or set(run["mults"]) != set(expected_mults):
        raise GateError(f"{tag}: mults keys differ from tagged perturbation")
    for key, expected in expected_mults.items():
        _close(run["mults"][key], expected, f"{tag}.mults.{key}")
    expected_area = float(
        variant_geometry(float(length), SuboffConfig(**run["mults"]), panels=8000)[
            "area_lu2"
        ]
    )
    _close(run["area_lu2"], expected_area, f"{tag}.area_lu2")
    history = run["fx_history"]
    if not isinstance(history, list) or len(history) != STEPS:
        raise GateError(f"{tag}: fx_history must contain {STEPS} dense rows")
    fx_values: list[float] = []
    for expected_step, row in enumerate(history, start=1):
        if not isinstance(row, list) or len(row) != 2:
            raise GateError(f"{tag}: fx_history rows must be [step, fx]")
        if _integer(row[0], f"{tag}.step") != expected_step:
            raise GateError(f"{tag}: force steps must be dense and one-based")
        fx = _real(row[1], f"{tag}.fx")
        if fx <= 0.0:
            raise GateError(f"{tag}: fx must be positive")
        fx_values.append(fx)
    scale = 0.5 * RHO0 * expected_u * expected_u * expected_area
    ct_values = [value / scale for value in fx_values]
    if not isinstance(run["fx_window_means"], dict) or set(run["fx_window_means"]) != set(
        WINDOWS
    ):
        raise GateError(f"{tag}: fx_window_means keys differ from frozen schema")
    if not isinstance(run["ct_window_means"], dict) or set(run["ct_window_means"]) != set(
        WINDOWS
    ):
        raise GateError(f"{tag}: ct_window_means keys differ from frozen schema")
    max_fx_rel = 0.0
    max_ct_rel = 0.0
    for window in WINDOWS:
        max_fx_rel = max(
            max_fx_rel,
            _close(
                run["fx_window_means"][window],
                _window_mean(fx_values, window),
                f"{tag}.fx_window_means.{window}",
            ),
        )
        max_ct_rel = max(
            max_ct_rel,
            _close(
                run["ct_window_means"][window],
                _window_mean(ct_values, window),
                f"{tag}.ct_window_means.{window}",
            ),
        )
    physical_ftt = DOMAIN_LF * length / expected_u
    assessed = assess_stationarity(
        ct_values,
        total_steps=STEPS,
        warmup_steps=_integer(run["stationarity"]["warmup_steps"], f"{tag}.warmup_steps")
        if isinstance(run["stationarity"], dict)
        else 0,
        flow_through_steps=physical_ftt,
    )
    _close(
        run["stationarity"]["flow_through_steps"],
        physical_ftt,
        f"{tag}.flow_through_steps",
    )
    _validate_stationarity_metadata(run["stationarity"], assessed, tag)
    if _real(run["s_per_step"], f"{tag}.s_per_step") < 0.0:
        raise GateError(f"{tag}: s_per_step must be nonnegative")
    if _real(run["wall_s"], f"{tag}.wall_s") < 0.0:
        raise GateError(f"{tag}: wall_s must be nonnegative")
    return {
        "tag": tag,
        "length_lu": length,
        "param": param,
        "h_rel": h_rel,
        "sign": sign,
        "repeat": repeat,
        "ct_history": ct_values,
        "ct_window_means": {
            window: _window_mean(ct_values, window) for window in WINDOWS
        },
        "physical_ftt": physical_ftt,
        "stationarity": assessed,
        "max_fx_relative_difference": max_fx_rel,
        "max_ct_relative_difference": max_ct_rel,
    }


def _elasticity_values(
    ct_plus: float, ct_minus: float, ct_base: float, h_rel: float
) -> dict[str, float]:
    return {
        "log_central": (math.log(ct_plus) - math.log(ct_minus)) / (2.0 * h_rel),
        "linear_central": (ct_plus - ct_minus) / (2.0 * h_rel * ct_base),
        "one_sided_plus": (ct_plus / ct_base - 1.0) / h_rel,
        "one_sided_minus": (ct_minus / ct_base - 1.0) / (-h_rel),
    }


def _validate_elasticities(
    source: dict[str, Any], runs: dict[str, dict[str, Any]]
) -> list[dict[str, Any]]:
    published = source.get("elasticities")
    if not isinstance(published, list):
        raise GateError("source elasticities must be a list")
    expected_keys = {
        (length, param, h_rel, window)
        for length in LENGTHS
        for param in PARAMS
        for h_rel in H_VALUES
        for window in WINDOWS
    }
    row_keys = {
        "length_lu",
        "param",
        "h_rel",
        "window",
        "ct_base",
        "ct_plus",
        "ct_minus",
        "log_central",
        "linear_central",
        "one_sided_plus",
        "one_sided_minus",
    }
    seen: set[tuple[int, str, float, str]] = set()
    rows: list[dict[str, Any]] = []
    max_relative_difference = 0.0
    for raw in published:
        if not isinstance(raw, dict) or set(raw) != row_keys:
            raise GateError("elasticity row keys differ from frozen schema")
        length = _integer(raw["length_lu"], "elasticity.length_lu")
        h_rel = _real(raw["h_rel"], "elasticity.h_rel")
        param, window = raw["param"], raw["window"]
        if type(param) is not str or type(window) is not str:
            raise GateError("elasticity param and window must be strings")
        key = (length, param, h_rel, window)
        if key not in expected_keys or key in seen:
            raise GateError(f"unexpected or duplicate elasticity key: {key}")
        seen.add(key)
        base_tag = f"L{length}_base_start"
        plus_tag = f"L{length}_{param}_h{h_rel:g}_s+1_r0"
        minus_tag = f"L{length}_{param}_h{h_rel:g}_s-1_r0"
        reconstructed = {
            "ct_base": runs[base_tag]["ct_window_means"][window],
            "ct_plus": runs[plus_tag]["ct_window_means"][window],
            "ct_minus": runs[minus_tag]["ct_window_means"][window],
        }
        validated: dict[str, float] = {}
        for name, value in reconstructed.items():
            max_relative_difference = max(
                max_relative_difference, _close(raw[name], value, f"elasticity.{key}.{name}")
            )
            validated[name] = _real(raw[name], f"elasticity.{key}.{name}")
        values = _elasticity_values(
            validated["ct_plus"], validated["ct_minus"], validated["ct_base"], h_rel
        )
        for metric, value in values.items():
            max_relative_difference = max(
                max_relative_difference,
                _close(raw[metric], value, f"elasticity.{key}.{metric}"),
            )
        component_tags = [base_tag, plus_tag, minus_tag]
        component_stationarity = {
            tag: runs[tag]["stationarity"]["stationary"] for tag in component_tags
        }
        admissible = all(component_stationarity.values())
        rows.append(
            {
                "length_lu": length,
                "param": param,
                "h_rel": h_rel,
                "window": window,
                "component_tags": component_tags,
                "component_stationarity": component_stationarity,
                "status": "ADMISSIBLE" if admissible else "WITHHELD",
                "reasons": []
                if admissible
                else [f"nonstationary:{tag}" for tag, ok in component_stationarity.items() if not ok],
                "log_central": values["log_central"],
            }
        )
    if seen != expected_keys:
        raise GateError(f"missing elasticity rows: {sorted(expected_keys - seen)}")
    return rows


def _validate_rankings(
    source: dict[str, Any], elasticities: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    summary = source.get("ranking_summary")
    if not isinstance(summary, dict) or set(summary) != {
        "combinations",
        "eps_first_count",
        "rows",
    }:
        raise GateError("ranking_summary keys differ from frozen schema")
    published = summary.get("rows")
    if not isinstance(published, list):
        raise GateError("ranking rows must be a list")
    expected_keys = {
        (length, window, h_rel)
        for length in LENGTHS
        for window in WINDOWS
        for h_rel in H_VALUES
    }
    row_keys = {
        "length_lu",
        "window",
        "h_rel",
        "ranking",
        "eps_rank",
        "eps_abs_elasticity",
    }
    elasticity_by_key = {
        (row["length_lu"], row["param"], row["h_rel"], row["window"]): row
        for row in elasticities
    }
    seen: set[tuple[int, str, float]] = set()
    rows: list[dict[str, Any]] = []
    for raw in published:
        if not isinstance(raw, dict) or set(raw) != row_keys:
            raise GateError("ranking row keys differ from frozen schema")
        length = _integer(raw["length_lu"], "ranking.length_lu")
        h_rel = _real(raw["h_rel"], "ranking.h_rel")
        window = raw["window"]
        if type(window) is not str:
            raise GateError("ranking.window must be a string")
        key = (length, window, h_rel)
        if key not in expected_keys or key in seen:
            raise GateError(f"unexpected or duplicate ranking key: {key}")
        seen.add(key)
        components = [
            elasticity_by_key[(length, param, h_rel, window)] for param in PARAMS
        ]
        order = [
            row["param"]
            for row in sorted(
                components, key=lambda item: (-abs(item["log_central"]), item["param"])
            )
        ]
        if raw["ranking"] != order:
            raise GateError(f"published ranking order differs for {key}")
        eps_rank = order.index("eps") + 1
        if _integer(raw["eps_rank"], "ranking.eps_rank") != eps_rank:
            raise GateError(f"published eps rank differs for {key}")
        eps_abs = abs(elasticity_by_key[(length, "eps", h_rel, window)]["log_central"])
        _close(raw["eps_abs_elasticity"], eps_abs, "ranking.eps_abs_elasticity")
        admissible = all(row["status"] == "ADMISSIBLE" for row in components)
        rows.append(
            {
                "length_lu": length,
                "window": window,
                "h_rel": h_rel,
                "ranking": order,
                "eps_rank": eps_rank,
                "status": "ADMISSIBLE" if admissible else "WITHHELD",
                "reasons": []
                if admissible
                else ["one_or_more_component_sensitivities_withheld"],
            }
        )
    if seen != expected_keys:
        raise GateError(f"missing ranking rows: {sorted(expected_keys - seen)}")
    if _integer(summary["combinations"], "ranking.combinations") != len(rows):
        raise GateError("ranking combination count differs from recomputation")
    eps_first = sum(row["eps_rank"] == 1 for row in rows)
    if _integer(summary["eps_first_count"], "ranking.eps_first_count") != eps_first:
        raise GateError("ranking eps-first count differs from recomputation")
    return rows


def strict_assess(source: dict[str, Any]) -> dict[str, Any]:
    """Validate physical, schema, and numerical provenance without X115."""
    if not isinstance(source, dict) or source.get("schema") != SOURCE_SCHEMA:
        raise GateError("unexpected source schema")
    design = source.get("design")
    expected_design = {
        "lengths_lu": list(LENGTHS),
        "steps": STEPS,
        "threads": THREADS,
        "procs": PROCS,
        "h_rel": list(H_VALUES),
        "windows": list(WINDOWS),
        "params": list(PARAMS),
        "seed": 20261229,
        "run_count": 100,
        "remote_jobs": 0,
        "physical_accuracy_claim": False,
    }
    if not isinstance(design, dict) or design != expected_design:
        raise GateError("source design differs from the frozen X56 contract")
    runs_raw = source.get("runs")
    if not isinstance(runs_raw, dict) or set(runs_raw) != _expected_tags():
        missing = sorted(_expected_tags() - set(runs_raw)) if isinstance(runs_raw, dict) else []
        extra = sorted(set(runs_raw) - _expected_tags()) if isinstance(runs_raw, dict) else []
        raise GateError(f"run set differs from frozen contract; missing={missing}, extra={extra}")
    runs = {tag: _validate_run(tag, runs_raw[tag]) for tag in sorted(runs_raw)}
    elasticities = _validate_elasticities(source, runs)
    rankings = _validate_rankings(source, elasticities)
    return {"runs": runs, "elasticities": elasticities, "rankings": rankings}


def _target_stationarity_metadata(
    ct_values: Sequence[float], *, flow_through_steps: float, warmup_steps: int = 0
) -> dict[str, Any]:
    """Build X56-shaped metadata that X115 itself considers coherent."""
    result = TARGET.X92.assess_stationarity_x92(
        list(ct_values),
        total_steps=len(ct_values),
        warmup_steps=warmup_steps,
        flow_through_steps=flow_through_steps,
    )
    reasons = [
        "fewer_than_8_ftt_blocks"
        if reason == "fewer_than_required_complete_ftt_blocks"
        else reason
        for reason in result["reasons"]
    ]
    ftt_size = (
        int(flow_through_steps)
        if float(flow_through_steps).is_integer()
        else float(flow_through_steps)
    )
    return {
        "stationary": result["stationary"],
        "stationarity_verdict": result["stationarity_verdict"],
        "flow_through_steps": float(flow_through_steps),
        "warmup_steps": int(warmup_steps),
        "warmup_ftt": result["warmup_ftt"],
        "window_fraction": result["window_fraction"],
        "n_post_warmup_samples": result["n_post_warmup_samples"],
        "ftt_block_size_steps": ftt_size,
        "n_ftt_blocks": result["n_complete_ftt_blocks"],
        "half_mean_drift_pct": result["half_mean_drift_pct"],
        "trend_pct": result["trend_pct_x86_half_window"],
        "ci95_pct_ftt_blocks": result["ci95_pct_ftt_blocks"],
        "post_warmup_mean": result["post_warmup_mean"],
        "precondition_warmup_ge_2ftt": result["precondition_warmup_ge_2ftt"],
        "precondition_window_ge_20pct": result["precondition_window_ge_20pct"],
        "item2_split_half_le_2pct_and_trend_le_1pct": result[
            "item2_split_half_le_2pct_and_trend_le_1pct"
        ],
        "item3_ci95_ftt_le_1pct": result["item3_ci95_ftt_le_1pct"],
        "reasons": reasons,
    }


def mutate_source(source: dict[str, Any], name: str) -> dict[str, Any]:
    if name not in MUTATIONS:
        raise GateError(f"unknown mutation: {name}")
    mutated = copy.deepcopy(source)
    runs = mutated["runs"]
    repeat_tag = "L12_eps_h0.1_s-1_r1"
    if name == "forge_physical_ftt_coherently":
        run = runs[repeat_tag]
        run["stationarity"] = _target_stationarity_metadata(
            _ct_history(run), flow_through_steps=1.0, warmup_steps=0
        )
    elif name == "change_tagged_re_metadata":
        runs["L12_re_h0.05_s+1_r0"]["re"] = BASE_RE
    elif name == "change_tagged_geometry_metadata":
        runs["L12_l_over_d_mult_h0.05_s+1_r0"]["mults"]["l_over_d_mult"] = 1.0
    elif name == "duplicate_repeat_identity":
        runs[repeat_tag] = copy.deepcopy(runs["L12_eps_h0.1_s-1_r0"])
    elif name == "replace_base_end_with_forged_run":
        forged = copy.deepcopy(runs[repeat_tag])
        forged["tag"] = "forged_extra"
        runs.pop("L12_base_end")
        runs["forged_extra"] = forged
    elif name == "numeric_string_elasticity_metric":
        row = mutated["elasticities"][0]
        row["log_central"] = str(row["log_central"])
    elif name == "fractional_length_truncated_to_12":
        mutated["elasticities"][0]["length_lu"] = 12.9
    elif name == "boolean_eps_rank_promoted_to_one":
        mutated["ranking_summary"]["rows"][0]["eps_rank"] = True
    elif name == "false_finite_flag":
        runs[repeat_tag]["finite"] = False
    elif name == "wrong_ct_normalization_declaration":
        runs[repeat_tag]["ct_normalization"] = "fx/(0.5*u_in^2*area)"
    elif name == "contradictory_stationarity_verdict":
        runs[repeat_tag]["stationarity"]["stationarity_verdict"] = "stationary"
    elif name == "design_run_count_mismatch":
        mutated["design"]["run_count"] = 99
    elif name == "coherent_area_forgery_on_repeat":
        run = runs[repeat_tag]
        run["area_lu2"] *= 1.01
        for window in WINDOWS:
            run["ct_window_means"][window] /= 1.01
        run["stationarity"]["post_warmup_mean"] /= 1.01
    elif name == "change_inner_run_tag":
        runs[repeat_tag]["tag"] = "forged_inner_tag"
    return mutated


def _run_target(source: dict[str, Any]) -> tuple[bool, dict[str, Any] | None, str | None]:
    try:
        result = TARGET.assess_source(copy.deepcopy(source))
    except Exception as exc:  # target failures are evidence, not hidden
        return False, None, f"{type(exc).__name__}: {exc}"
    return True, result, None


def _run_strict(source: dict[str, Any]) -> tuple[bool, dict[str, Any] | None, str | None]:
    try:
        result = strict_assess(copy.deepcopy(source))
    except Exception as exc:
        return False, None, f"{type(exc).__name__}: {exc}"
    return True, result, None


def audit_mutations(source: dict[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for name in MUTATIONS:
        mutated = mutate_source(source, name)
        target_accepted, _, target_error = _run_target(mutated)
        strict_accepted, _, strict_error = _run_strict(mutated)
        rows.append(
            {
                "mutation": name,
                "target_accepted": target_accepted,
                "target_error": target_error,
                "strict_accepted": strict_accepted,
                "strict_error": strict_error,
                "target_false_accept": target_accepted and not strict_accepted,
            }
        )
    return rows


def _compare_real_source(
    strict: dict[str, Any], target: dict[str, Any]
) -> tuple[dict[str, Any], bool]:
    max_run_relative_difference = 0.0
    max_elasticity_relative_difference = 0.0
    if set(strict["runs"]) != set(target["runs"]):
        raise GateError("X115 and X126 run sets differ")
    run_rows: list[dict[str, Any]] = []
    for tag in sorted(strict["runs"]):
        left = strict["runs"][tag]
        right = target["runs"][tag]
        if left["stationarity"]["stationary"] != right["stationary"]:
            raise GateError(f"{tag}: stationarity verdict differs")
        pairs = (
            (
                left["stationarity"]["half_mean_drift_pct"],
                right["half_mean_drift_pct"],
            ),
            (
                left["stationarity"]["trend_pct_full_window"],
                right["trend_pct_full_window"],
            ),
            (
                left["stationarity"]["trend_pct_half_window"],
                right["trend_pct_archived_half_window"],
            ),
        )
        for independent_value, target_value in pairs:
            max_run_relative_difference = max(
                max_run_relative_difference, _rel(independent_value, target_value)
            )
        run_rows.append(
            {
                "tag": tag,
                "stationary": left["stationarity"]["stationary"],
                "physical_ftt": left["physical_ftt"],
                "half_mean_drift_pct": left["stationarity"]["half_mean_drift_pct"],
                "trend_pct_full_window": left["stationarity"]["trend_pct_full_window"],
                "trend_pct_archived_half_window": left["stationarity"][
                    "trend_pct_half_window"
                ],
                "ci95_pct_ftt_blocks": left["stationarity"]["ci95_pct_ftt_blocks"],
            }
        )
    if len(strict["elasticities"]) != len(target["elasticities"]):
        raise GateError("X115 and X126 elasticity counts differ")
    elasticity_rows: list[dict[str, Any]] = []
    for left, right in zip(strict["elasticities"], target["elasticities"]):
        key_fields = ("length_lu", "param", "h_rel", "window", "status")
        if any(left[field] != right[field] for field in key_fields):
            raise GateError("X115 and X126 elasticity keys or status differ")
        max_elasticity_relative_difference = max(
            max_elasticity_relative_difference,
            _rel(left["log_central"], right["log_central"]),
        )
        elasticity_rows.append(
            {
                "length_lu": left["length_lu"],
                "param": left["param"],
                "h_rel": left["h_rel"],
                "window": left["window"],
                "status": left["status"],
                "log_central": left["log_central"],
            }
        )
    if len(strict["rankings"]) != len(target["rankings"]):
        raise GateError("X115 and X126 ranking counts differ")
    ranking_rows: list[dict[str, Any]] = []
    for left, right in zip(strict["rankings"], target["rankings"]):
        if any(
            left[field] != right[field]
            for field in ("length_lu", "window", "h_rel", "ranking", "eps_rank", "status")
        ):
            raise GateError("X115 and X126 ranking rows differ")
        ranking_rows.append(copy.deepcopy(left))
    replay_ok = (
        max_run_relative_difference <= REL_TOL
        and max_elasticity_relative_difference <= REL_TOL
    )
    return (
        {
            "run_count": len(run_rows),
            "nonstationary_run_count": sum(not row["stationary"] for row in run_rows),
            "elasticity_count": len(elasticity_rows),
            "withheld_elasticity_count": sum(
                row["status"] == "WITHHELD" for row in elasticity_rows
            ),
            "ranking_count": len(ranking_rows),
            "withheld_ranking_count": sum(
                row["status"] == "WITHHELD" for row in ranking_rows
            ),
            "max_run_relative_difference": max_run_relative_difference,
            "max_elasticity_relative_difference": max_elasticity_relative_difference,
            "runs": run_rows,
            "elasticities": elasticity_rows,
            "rankings": ranking_rows,
        },
        replay_ok,
    )


def _findings(mutation_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    accepted = {row["mutation"] for row in mutation_rows if row["target_false_accept"]}
    definitions = (
        (
            "F1",
            "high",
            "Physical flow-through time is trusted rather than derived",
            "forge_physical_ftt_coherently",
            "Derive FTT as domain_Lf * length_lu / u_in and reject metadata that disagrees before assessing stationarity.",
        ),
        (
            "F2",
            "high",
            "Tagged perturbation metadata is not bound to the run identity",
            "change_tagged_re_metadata",
            "Validate u_in, re, eps, and mults against the frozen tag grammar and baseline factors.",
        ),
        (
            "F3",
            "high",
            "Exact run-set and inner-tag identity are not enforced",
            "duplicate_repeat_identity",
            "Require the exact 100-tag set and require each inner tag to equal its dictionary key.",
        ),
        (
            "F4",
            "high",
            "Wetted-area provenance is not recomputed from geometry",
            "coherent_area_forgery_on_repeat",
            "Recompute variant wetted area from length and mults before using it in the C_T denominator.",
        ),
        (
            "F5",
            "medium",
            "JSON numeric strings and fractional integers are coerced",
            "numeric_string_elasticity_metric",
            "Require JSON real/integer types without bool, string, or truncating conversion.",
        ),
        (
            "F6",
            "medium",
            "Boolean eps_rank is accepted as integer one",
            "boolean_eps_rank_promoted_to_one",
            "Type-check eps_rank as a non-boolean JSON integer.",
        ),
        (
            "F7",
            "medium",
            "Ignored metadata can contradict the computed verdict",
            "contradictory_stationarity_verdict",
            "Validate stationarity_verdict, reasons, finite, normalization declaration, and design run_count against the frozen schema.",
        ),
    )
    rows: list[dict[str, Any]] = []
    for finding_id, severity, title, mutation, remediation in definitions:
        rows.append(
            {
                "finding_id": finding_id,
                "severity": severity,
                "title": title,
                "confirmed": mutation in accepted,
                "evidence_mutation": mutation,
                "remediation": remediation,
            }
        )
    return rows


def build_evidence(source_path: Path = DEFAULT_SOURCE) -> dict[str, Any]:
    started = time.perf_counter()
    source = load_source(source_path)
    strict = strict_assess(source)
    target_accepted, target, target_error = _run_target(source)
    if not target_accepted or target is None:
        raise GateError(f"X115 rejected the real positive control: {target_error}")
    replay, replay_ok = _compare_real_source(strict, target)
    mutation_rows = audit_mutations(source)
    false_accepts = sum(row["target_false_accept"] for row in mutation_rows)
    strict_rejects = sum(not row["strict_accepted"] for row in mutation_rows)
    target_gate_pass = false_accepts == 0
    claim_acceptance_met = bool(
        replay_ok
        and replay["run_count"] == 100
        and replay["nonstationary_run_count"] == 100
        and replay["elasticity_count"] == 126
        and replay["withheld_elasticity_count"] == 126
        and replay["ranking_count"] == 18
        and replay["withheld_ranking_count"] == 18
        and false_accepts >= 6
        and strict_rejects == len(MUTATIONS)
    )
    def last_commit(path: Path) -> str | None:
        try:
            return subprocess.run(
                ["git", "log", "-1", "--format=%H", "--", _display(path)],
                cwd=ROOT,
                check=True,
                capture_output=True,
                text=True,
            ).stdout.strip() or None
        except (OSError, subprocess.CalledProcessError):
            return None

    return {
        "schema": SCHEMA,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "reviewed_commit": last_commit(TARGET_PATH),
        "source": {
            "path": _display(source_path),
            "sha256": _sha256(source_path),
            "last_commit": last_commit(source_path),
        },
        "target": {
            "path": _display(TARGET_PATH),
            "sha256": _sha256(TARGET_PATH),
            "real_source_accepted": target_accepted,
        },
        "method": {
            "decision": "Can X115 be used as a fail-closed stationarity-aware sensitivity gate?",
            "alternatives": [
                "accept X115 as sufficient for the archived snapshot",
                "require a stricter provenance-bound reference gate before production use",
            ],
            "baseline_control": "The unmodified X56 source must reproduce 100/100 nonstationary, 126/126 WITHHELD, and 18/18 WITHHELD.",
            "thresholds": {
                "max_replay_relative_difference": REL_TOL,
                "minimum_target_false_accepts": 6,
                "required_strict_rejections": len(MUTATIONS),
            },
            "unit_of_analysis": "One isolated evidence mutation presented to both X115 and X126.",
            "repetition_rationale": "All 14 predeclared mutation classes are tested once because each is deterministic; the full 100-run and 126-elasticity population is replayed.",
            "confounders": [
                "same executor/model and working-tree context",
                "X115 and X126 share the archived X56 input by design",
                "no solver rerun, so force-history authenticity beyond internal provenance is not independently established",
            ],
            "analysis": "Exact count comparison plus maximum relative difference; no threshold was changed after inspection.",
            "solver_steps": 0,
            "remote_jobs": 0,
            "gpu_jobs": 0,
        },
        "summary": {
            "run_count": replay["run_count"],
            "nonstationary_run_count": replay["nonstationary_run_count"],
            "elasticity_count": replay["elasticity_count"],
            "withheld_elasticity_count": replay["withheld_elasticity_count"],
            "ranking_count": replay["ranking_count"],
            "withheld_ranking_count": replay["withheld_ranking_count"],
            "max_run_relative_difference": replay["max_run_relative_difference"],
            "max_elasticity_relative_difference": replay[
                "max_elasticity_relative_difference"
            ],
            "mutation_count": len(mutation_rows),
            "target_false_accept_count": false_accepts,
            "strict_reject_count": strict_rejects,
            "target_gate_pass": target_gate_pass,
            "claim_acceptance_met": claim_acceptance_met,
        },
        "hypothesis_checks": {
            "H1_real_100_run_snapshot_reproduced": replay["nonstationary_run_count"]
            == 100,
            "H2_real_126_elasticities_reproduced": replay["withheld_elasticity_count"]
            == 126,
            "H3_real_18_rankings_reproduced": replay["withheld_ranking_count"] == 18,
            "H4_at_least_6_target_false_accepts": false_accepts >= 6,
            "H5_strict_reference_rejects_all_14": strict_rejects == len(MUTATIONS),
        },
        "independent_replay": replay,
        "mutations": mutation_rows,
        "findings": _findings(mutation_rows),
        "scope": {
            "physical_C_T_claim": False,
            "experimental_anchor_comparison": False,
            "solver_rerun": False,
            "note": "Static adversarial audit of evidence admissibility; no physical accuracy or future stationarity claim.",
        },
        "limitations": [
            "Same executor/model and working-tree context; no second-model or human review.",
            "No solver step, remote job, grid-convergence study, or experimental comparison was run.",
            "The audit establishes internal provenance defects, not that the archived force histories were fabricated.",
            "Future stationary candidates remain not_run; the strict gate is validated only against this frozen snapshot and the predeclared mutations.",
        ],
        "wall_s": time.perf_counter() - started,
    }


def _stable_payload(evidence: dict[str, Any]) -> dict[str, Any]:
    return {
        key: value
        for key, value in evidence.items()
        if key not in {"generated_at", "wall_s"}
    }


def check_evidence(
    evidence_path: Path = DEFAULT_OUT, source_path: Path = DEFAULT_SOURCE
) -> dict[str, Any]:
    saved = json.loads(evidence_path.read_text(encoding="utf-8"))
    recomputed = build_evidence(source_path)
    problems: list[str] = []
    if saved.get("schema") != SCHEMA:
        problems.append("schema")
    saved_stable = _stable_payload(saved)
    recomputed_stable = _stable_payload(recomputed)
    if saved_stable != recomputed_stable:
        for key in sorted(set(saved_stable) | set(recomputed_stable)):
            if saved_stable.get(key) != recomputed_stable.get(key):
                problems.append(key)
    return {
        "reproduction_pass": not problems,
        "problems": problems,
        "target_gate_pass": recomputed["summary"]["target_gate_pass"],
        "claim_acceptance_met": recomputed["summary"]["claim_acceptance_met"],
        "summary": recomputed["summary"],
    }


def render_markdown(evidence: dict[str, Any]) -> str:
    summary = evidence["summary"]
    lines = [
        "# X126 - X115 sensitivity-admissibility adversarial audit",
        "",
        "## Scope and decision",
        "",
        "The decision is whether X115 is sufficient as a fail-closed stationarity-aware gate for SUBOFF drag sensitivities. The unmodified X56 snapshot is the positive control; fourteen predeclared isolated mutations challenge physical flow-through provenance, perturbation tags, exact run identity, geometric area, and JSON types.",
        "",
        "## Method",
        "",
        "- Independently reconstructed all 100 C_T histories from raw force, inflow, and recomputed variant wetted area.",
        "- Independently implemented the frozen stationarity metrics, including decimal flow-through blocks and full-window trend.",
        "- Reconstructed all 126 elasticities and 18 rankings without calling X115's numerical helpers.",
        "- Presented the real source and each mutation to both X115 and the strict X126 reference.",
        "- No solver step, remote job, GPU job, or experimental-anchor comparison was used.",
        "",
        "## Results",
        "",
        "| Quantity | Result |",
        "|---|---:|",
        f"| Real runs independently replayed | {summary['run_count']}/100 |",
        f"| Real nonstationary runs | {summary['nonstationary_run_count']}/100 |",
        f"| Real elasticities reproduced as WITHHELD | {summary['withheld_elasticity_count']}/126 |",
        f"| Real rankings reproduced as WITHHELD | {summary['withheld_ranking_count']}/18 |",
        f"| Maximum run-metric relative difference | {summary['max_run_relative_difference']:.3e} |",
        f"| Maximum elasticity relative difference | {summary['max_elasticity_relative_difference']:.3e} |",
        f"| X115 false accepts | {summary['target_false_accept_count']}/{summary['mutation_count']} |",
        f"| X126 strict rejections | {summary['strict_reject_count']}/{summary['mutation_count']} |",
        "",
        "## Severity-ranked findings",
        "",
    ]
    for finding in evidence["findings"]:
        lines.append(
            f"- **{finding['severity'].upper()} {finding['finding_id']} - {finding['title']}.** "
            f"Confirmed={finding['confirmed']}; evidence=`{finding['evidence_mutation']}`. "
            f"Remediation: {finding['remediation']}"
        )
    lines.extend(
        [
            "",
            "## Mutation evidence",
            "",
            "| Mutation | X115 accepted | X126 accepted | X115 error | X126 rejection |",
            "|---|---:|---:|---|---|",
        ]
    )
    for row in evidence["mutations"]:
        lines.append(
            f"| {row['mutation']} | {row['target_accepted']} | {row['strict_accepted']} | "
            f"{row['target_error'] or '-'} | {row['strict_error'] or '-'} |"
        )
    lines.extend(
        [
            "",
            "## Interpretation and limitations",
            "",
            "- The archived numerical conclusion is reproduced: every run is nonstationary, so every sensitivity and ranking remains WITHHELD.",
            "- X115's current zero-admissible snapshot is not changed by these latent defects.",
            "- The defects block production use for future candidates because coherent provenance mutations can pass the gate.",
            "- This audit does not establish that archived forces were fabricated; it establishes that the gate does not bind them to physical and schema provenance.",
            "- Same executor/model and working-tree context; independent second-model or human review remains not_run.",
            "",
            "## Checks not run",
            "",
            "- Flow-solver rerun and force-history regeneration: not_run.",
            "- Remote or GPU computation: not_run.",
            "- Future stationary candidate promotion: not_run.",
            "- Full repository test suite: not_run; only targeted X126 and X115 regressions were executed.",
            "- Independent second-model or human review: not_run.",
            "",
            "## Overstated claims avoided",
            "",
            "- No archived C_T is claimed physically accurate or stationary.",
            "- No claim is made that the archived forces were fabricated.",
            "- No claim is made that the current WITHHELD snapshot changes; the defects are latent for future candidates.",
            "",
            "## Reproduction",
            "",
            "```bash",
            "PYTHONPATH=$PWD/src python3 tools/suboff_accuracy/x126_x115_adversarial_audit.py --run",
            "PYTHONPATH=$PWD/src python3 tools/suboff_accuracy/x126_x115_adversarial_audit.py --check",
            "PYTHONPATH=$PWD/src pytest -q tools/suboff_accuracy/x126_test_x115_adversarial_audit.py",
            "```",
            "",
            "`--check` intentionally returns exit code 1 when the reproduced target gate has real defects, even when evidence reproduction itself passes.",
            "",
            "## Disposition",
            "",
            "**REQUEST_CHANGES** to X115 before production use as a confirmation-sensitivity gate. Preserve the current 100/100 nonstationary and 126/126 WITHHELD result. Status: pending independent review.",
            "",
        ]
    )
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--md", type=Path, default=DEFAULT_MD)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--run", action="store_true", help="write evidence (default)")
    args = parser.parse_args(argv)
    if args.check:
        result = check_evidence(args.out, args.source)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0 if result["reproduction_pass"] and result["target_gate_pass"] else 1
    evidence = build_evidence(args.source)
    args.out.write_text(
        json.dumps(evidence, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    args.md.write_text(render_markdown(evidence), encoding="utf-8")
    print(
        json.dumps(
            {
                "out": _display(args.out),
                "md": _display(args.md),
                "summary": evidence["summary"],
                "hypothesis_checks": evidence["hypothesis_checks"],
                "wall_s": evidence["wall_s"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0 if evidence["summary"]["claim_acceptance_met"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
