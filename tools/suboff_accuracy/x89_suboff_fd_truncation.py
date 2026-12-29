"""X89: finite-difference truncation audit of archived SUBOFF sensitivities.

The tool replays the 100 deterministic micro-runs archived by X56.  It does not
run a solver and makes no stationary or experimental-accuracy claim.  For each
fixed length, force window, and parameter it fits the central log elasticity as
``E(h) = E0 + a*h**2`` and compares adjacent-step Richardson extrapolations.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path
from typing import Any, Sequence

SCHEMA = "suboff-acc/x89-fd-truncation/v1"
SOURCE_SCHEMA = "suboff-acc/x56-sensitivity-robustness/v1"
LENGTHS = (12, 20)
H_VALUES = (0.01, 0.05, 0.10)
WINDOWS = ("last1", "tail20", "tail50")
PARAMS = (
    "u_in",
    "re",
    "eps",
    "r_over_l",
    "l_over_d_mult",
    "nose_len_mult",
    "stern_len_mult",
)
DEFAULT_SOURCE = Path("docs/suboff_accuracy/X56_sensitivity_robustness.json")
DEFAULT_OUT = Path("docs/suboff_accuracy/X89_suboff_fd_truncation.json")
DEFAULT_MD = Path("docs/suboff_accuracy/X89_suboff_fd_truncation.md")
REL_TOL = 1.0e-12


def _finite_float(value: Any, name: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a finite number, not bool")
    try:
        out = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite number") from exc
    if not math.isfinite(out):
        raise ValueError(f"{name} must be finite")
    return out


def _positive_float(value: Any, name: str) -> float:
    out = _finite_float(value, name)
    if out <= 0.0:
        raise ValueError(f"{name} must be positive")
    return out


def _relative_difference(value: float, reference: float) -> float:
    return abs(value - reference) / max(abs(reference), 1.0e-300)


def _percentile(values: Sequence[float], fraction: float) -> float:
    if not values:
        raise ValueError("cannot percentile an empty sequence")
    if not 0.0 <= fraction <= 1.0:
        raise ValueError("percentile fraction must lie in [0, 1]")
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    position = fraction * (len(ordered) - 1)
    lower = int(math.floor(position))
    upper = int(math.ceil(position))
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def _median(values: Sequence[float]) -> float:
    return _percentile(values, 0.5)


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _display_path(path: Path) -> str:
    try:
        return path.resolve().relative_to(Path.cwd().resolve()).as_posix()
    except ValueError:
        return path.name


def window_indices(n_samples: int, window: str) -> slice:
    """Return the X56 tail-window convention for a dense history."""
    if n_samples <= 0:
        raise ValueError("n_samples must be positive")
    if window == "last1":
        count = 1
    elif window == "tail20":
        count = max(1, n_samples // 5)
    elif window == "tail50":
        count = max(1, n_samples // 2)
    else:
        raise ValueError(f"unknown window: {window}")
    return slice(n_samples - count, n_samples)


def _window_mean(values: Sequence[float], window: str) -> float:
    selected = values[window_indices(len(values), window)]
    if not selected:
        raise ValueError("window selected no samples")
    return float(sum(selected) / len(selected))


def _validate_history(run: dict[str, Any], expected_steps: int) -> list[float]:
    history = run.get("fx_history")
    if not isinstance(history, list) or len(history) != expected_steps:
        raise ValueError("fx_history length differs from declared steps")
    values: list[float] = []
    for expected_step, row in enumerate(history, start=1):
        if not isinstance(row, list) or len(row) != 2:
            raise ValueError("fx_history rows must be [step, fx]")
        step = _finite_float(row[0], "fx step")
        if step != expected_step:
            raise ValueError("fx_history steps must be dense and one-based")
        values.append(_finite_float(row[1], "fx value"))
    return values


def validate_raw_lineage(source: dict[str, Any]) -> dict[str, Any]:
    """Recompute every archived force window and check C_T scale consistency."""
    runs = source.get("runs")
    if not isinstance(runs, dict) or len(runs) != 100:
        raise ValueError("source must contain exactly 100 archived runs")
    max_fx_rel = 0.0
    max_ct_rel = 0.0
    max_scale_rel = 0.0
    for tag, run in runs.items():
        if not isinstance(run, dict):
            raise ValueError(f"run {tag} must be an object")
        steps = int(run["steps"])
        fx_values = _validate_history(run, steps)
        fx_means = run.get("fx_window_means")
        ct_means = run.get("ct_window_means")
        if not isinstance(fx_means, dict) or not isinstance(ct_means, dict):
            raise ValueError(f"run {tag} is missing archived window means")
        scales: list[float] = []
        computed_fx: dict[str, float] = {}
        for window in WINDOWS:
            fx_value = _window_mean(fx_values, window)
            computed_fx[window] = fx_value
            archived_fx = _positive_float(fx_means.get(window), f"{tag}.fx.{window}")
            archived_ct = _positive_float(ct_means.get(window), f"{tag}.ct.{window}")
            max_fx_rel = max(max_fx_rel, _relative_difference(fx_value, archived_fx))
            scales.append(archived_fx / archived_ct)
        reference_scale = scales[-1]
        max_scale_rel = max(max_scale_rel, max(_relative_difference(value, reference_scale) for value in scales))
        if max_scale_rel > REL_TOL:
            raise ValueError(f"inconsistent fx/C_T window scales in {tag}: {max_scale_rel:.3e}")
        for window in WINDOWS:
            reconstructed_ct = computed_fx[window] / reference_scale
            archived_ct = _positive_float(ct_means.get(window), f"{tag}.ct.{window}")
            max_ct_rel = max(max_ct_rel, _relative_difference(reconstructed_ct, archived_ct))
    if max_fx_rel > REL_TOL or max_ct_rel > REL_TOL:
        raise ValueError(f"raw force lineage mismatch: fx={max_fx_rel:.3e}, ct={max_ct_rel:.3e}")
    return {
        "run_count": len(runs),
        "max_fx_window_relative_difference": max_fx_rel,
        "max_ct_window_relative_difference": max_ct_rel,
        "max_scale_relative_difference": max_scale_rel,
        "pass": True,
    }


def load_source(path: Path = DEFAULT_SOURCE) -> dict[str, Any]:
    """Load and validate the archived X56 source contract."""
    source = json.loads(path.read_text(encoding="utf-8"))
    if source.get("schema") != SOURCE_SCHEMA:
        raise ValueError("unexpected source schema")
    if source.get("design", {}).get("params") != list(PARAMS):
        raise ValueError("source parameter order differs from X89 contract")
    if tuple(source.get("design", {}).get("h_rel", ())) != H_VALUES:
        raise ValueError("source step sizes differ from X89 contract")
    if tuple(source.get("design", {}).get("windows", ())) != WINDOWS:
        raise ValueError("source windows differ from X89 contract")
    if tuple(source.get("design", {}).get("lengths_lu", ())) != LENGTHS:
        raise ValueError("source lengths differ from X89 contract")
    return source


def _run_tag(length: int, param: str, h_rel: float, sign: int) -> str:
    return f"L{length}_{param}_h{h_rel:g}_s{sign:+d}_r0"


def recompute_point_elasticities(source: dict[str, Any]) -> dict[str, Any]:
    """Independently recompute all 126 central log elasticities."""
    published = source.get("elasticities")
    if not isinstance(published, list):
        raise ValueError("source elasticities must be a list")
    expected = {
        (length, param, h_rel, window)
        for length in LENGTHS
        for param in PARAMS
        for h_rel in H_VALUES
        for window in WINDOWS
    }
    seen: set[tuple[int, str, float, str]] = set()
    rows: dict[tuple[int, str, float, str], dict[str, Any]] = {}
    max_published_rel = 0.0
    max_lineage_rel = 0.0
    for raw in published:
        length = int(raw["length_lu"])
        param = str(raw["param"])
        h_rel = _finite_float(raw["h_rel"], "h_rel")
        window = str(raw["window"])
        key = (length, param, h_rel, window)
        if key not in expected or key in seen:
            raise ValueError(f"unexpected or duplicate elasticity key: {key}")
        seen.add(key)
        base_tag = f"L{length}_base_start"
        plus_tag = _run_tag(length, param, h_rel, 1)
        minus_tag = _run_tag(length, param, h_rel, -1)
        for tag in (base_tag, plus_tag, minus_tag):
            if tag not in source["runs"]:
                raise ValueError(f"missing archived run: {tag}")
        ct_base = _positive_float(source["runs"][base_tag]["ct_window_means"].get(window), "ct_base")
        ct_plus = _positive_float(source["runs"][plus_tag]["ct_window_means"].get(window), "ct_plus")
        ct_minus = _positive_float(source["runs"][minus_tag]["ct_window_means"].get(window), "ct_minus")
        for name, value in (("ct_base", ct_base), ("ct_plus", ct_plus), ("ct_minus", ct_minus)):
            archived = _positive_float(raw.get(name), name)
            max_lineage_rel = max(max_lineage_rel, _relative_difference(archived, value))
        if max_lineage_rel > REL_TOL:
            raise ValueError(f"point-estimate C_T lineage mismatch: {max_lineage_rel:.3e}")
        elasticity = (math.log(ct_plus) - math.log(ct_minus)) / (2.0 * h_rel)
        published_value = _finite_float(raw.get("log_central"), "log_central")
        max_published_rel = max(max_published_rel, _relative_difference(published_value, elasticity))
        rows[key] = {
            "length_lu": length,
            "param": param,
            "h_rel": h_rel,
            "window": window,
            "ct_base": ct_base,
            "ct_plus": ct_plus,
            "ct_minus": ct_minus,
            "log_central": elasticity,
        }
    if seen != expected:
        raise ValueError(f"missing elasticity rows: {sorted(expected - seen)}")
    return {
        "rows": rows,
        "row_count": len(rows),
        "max_published_relative_difference": max_published_rel,
        "max_point_lineage_relative_difference": max_lineage_rel,
        "pass": max_published_rel <= REL_TOL,
    }


def fit_quadratic_h2(h_values: Sequence[float], elasticities: Sequence[float]) -> dict[str, Any]:
    """Fit ``E(h) = E0 + a*h**2`` by ordinary least squares."""
    if len(h_values) != 3 or len(elasticities) != 3:
        raise ValueError("quadratic h^2 fit requires exactly three levels")
    h = [_positive_float(value, "h") for value in h_values]
    e = [_finite_float(value, "elasticity") for value in elasticities]
    if not h[0] < h[1] < h[2]:
        raise ValueError("h values must be strictly increasing")
    x = [value * value for value in h]
    x_mean = sum(x) / 3.0
    e_mean = sum(e) / 3.0
    sxx = sum((value - x_mean) ** 2 for value in x)
    if sxx <= 0.0:
        raise ValueError("h^2 values are degenerate")
    coefficient = sum((x[index] - x_mean) * (e[index] - e_mean) for index in range(3)) / sxx
    intercept = e_mean - coefficient * x_mean
    fitted = [intercept + coefficient * value for value in x]
    residuals = [e[index] - fitted[index] for index in range(3)]
    ss_res = sum(value * value for value in residuals)
    ss_tot = sum((value - e_mean) ** 2 for value in e)
    r_squared = 1.0 if ss_res <= 1.0e-30 else (1.0 - ss_res / ss_tot if ss_tot > 0.0 else 0.0)
    return {
        "assumed_order": 2.0,
        "e0_fit": intercept,
        "quadratic_coefficient": coefficient,
        "fitted_values": fitted,
        "residuals": residuals,
        "max_abs_residual": max(abs(value) for value in residuals),
        "r_squared": r_squared,
    }


def richardson_extrapolate(e_coarse: float, e_fine: float, ratio: float) -> float:
    """Richardson limit for an O(h**2) estimator with ``h_coarse/h_fine``."""
    e_coarse = _finite_float(e_coarse, "e_coarse")
    e_fine = _finite_float(e_fine, "e_fine")
    ratio = _positive_float(ratio, "ratio")
    if ratio <= 1.0:
        raise ValueError("Richardson ratio must be greater than one")
    factor = ratio * ratio
    return (factor * e_fine - e_coarse) / (factor - 1.0)


def observed_order(h_values: Sequence[float], elasticities: Sequence[float]) -> float | None:
    """Recover the non-negative power in ``E(h)=E0+a*h**p`` from three levels.

    ``None`` means the three values do not identify a non-negative order (zero
    or sign-inconsistent differences, or a difference ratio above the p=0
    limit).  The returned root is the conventional non-negative branch.
    """
    if len(h_values) != 3 or len(elasticities) != 3:
        raise ValueError("observed order requires exactly three levels")
    h = [_positive_float(value, "h") for value in h_values]
    e = [_finite_float(value, "elasticity") for value in elasticities]
    if not h[0] < h[1] < h[2]:
        raise ValueError("h values must be strictly increasing")
    d12 = e[0] - e[1]
    d23 = e[1] - e[2]
    if d12 == 0.0 or d23 == 0.0 or d12 * d23 < 0.0:
        return None
    target = abs(d12 / d23)
    limit = math.log(h[1] / h[0]) / math.log(h[2] / h[1])
    tolerance = 1.0e-14
    if target >= limit * (1.0 - tolerance):
        return 0.0 if target <= limit * (1.0 + tolerance) else None

    log_fine_ratio = math.log(h[0] / h[1])
    log_coarse_ratio = math.log(h[2] / h[1])

    def ratio_at(order: float) -> float:
        numerator = math.exp(order * log_fine_ratio) - 1.0
        exponent = order * log_coarse_ratio
        if exponent > 700.0:
            return 0.0
        denominator = 1.0 - math.exp(exponent)
        return numerator / denominator

    low = 0.0
    high = 1.0
    for _ in range(80):
        if ratio_at(high) <= target:
            break
        high *= 2.0
    else:
        return None
    for _ in range(100):
        middle = 0.5 * (low + high)
        if ratio_at(middle) > target:
            low = middle
        else:
            high = middle
    return 0.5 * (low + high)


def analyze_group(
    length: int,
    window: str,
    param: str,
    point_rows: dict[tuple[int, str, float, str], dict[str, Any]],
) -> dict[str, Any]:
    """Analyze one fixed length/window/parameter step-size sequence."""
    selected = [point_rows[(length, param, h_rel, window)] for h_rel in H_VALUES]
    h_values = [row["h_rel"] for row in selected]
    e_values = [row["log_central"] for row in selected]
    fit = fit_quadratic_h2(h_values, e_values)
    e0 = fit["e0_fit"]
    richardson_15 = richardson_extrapolate(e_values[1], e_values[0], H_VALUES[1] / H_VALUES[0])
    richardson_5_10 = richardson_extrapolate(e_values[2], e_values[1], H_VALUES[2] / H_VALUES[1])
    richardson_rel = _relative_difference(richardson_15, richardson_5_10)
    h10_shift_rel = _relative_difference(e_values[2], e0)
    order = observed_order(h_values, e_values)
    coefficient = fit["quadratic_coefficient"]
    sign_consistent = all((e_values[index] - e0) * coefficient >= -1.0e-15 for index in range(3))
    return {
        "length_lu": length,
        "window": window,
        "param": param,
        "h_values": h_values,
        "elasticities": e_values,
        **fit,
        "observed_order": order,
        "observed_order_in_1p5_to_2p5": order is not None and 1.5 <= order <= 2.5,
        "quadratic_sign_consistent": sign_consistent,
        "richardson_1pct_5pct": richardson_15,
        "richardson_5pct_10pct": richardson_5_10,
        "richardson_relative_disagreement": richardson_rel,
        "richardson_disagreement_le_2pct": richardson_rel <= 0.02,
        "fit_vs_richardson_1pct_5pct_rel": _relative_difference(e0, richardson_15),
        "h10pct_shift_relative": h10_shift_rel,
    }


def _ranking_for_estimator(groups: Sequence[dict[str, Any]], estimator: str) -> dict[str, Any]:
    def value(group: dict[str, Any]) -> float:
        if estimator == "h2_fit":
            return float(group["e0_fit"])
        h_rel = float(estimator.removeprefix("h"))
        return float(group["elasticities"][H_VALUES.index(h_rel)])

    ordered = sorted(groups, key=lambda group: (-abs(value(group)), group["param"]))
    ranks = {group["param"]: index for index, group in enumerate(ordered, start=1)}
    return {
        "order": [group["param"] for group in ordered],
        "ranks": ranks,
        "eps_rank": ranks["eps"],
    }


def build_rankings(groups: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Build exact rankings for every step size and the h->0 fit."""
    estimators = [f"h{h:g}" for h in H_VALUES] + ["h2_fit"]
    output: list[dict[str, Any]] = []
    for length in LENGTHS:
        for window in WINDOWS:
            selected = [group for group in groups if group["length_lu"] == length and group["window"] == window]
            if len(selected) != len(PARAMS):
                raise ValueError("ranking group is incomplete")
            rankings = {estimator: _ranking_for_estimator(selected, estimator) for estimator in estimators}
            baseline = rankings["h0.01"]["ranks"]
            output.append(
                {
                    "length_lu": length,
                    "window": window,
                    "estimators": rankings,
                    "rank_displacement_count_vs_h1pct": {
                        estimator: sum(rankings[estimator]["ranks"][param] != baseline[param] for param in PARAMS)
                        for estimator in estimators
                    },
                    "rank_displacement_l1_vs_h1pct": {
                        estimator: sum(abs(rankings[estimator]["ranks"][param] - baseline[param]) for param in PARAMS)
                        for estimator in estimators
                    },
                }
            )
    return output


def summarize(
    groups: Sequence[dict[str, Any]], rankings: Sequence[dict[str, Any]], reproduction: dict[str, Any]
) -> dict[str, Any]:
    """Summarize truncation, Richardson consistency, and ranking stability."""
    h10_shifts = [group["h10pct_shift_relative"] for group in groups]
    richardson_rel = [group["richardson_relative_disagreement"] for group in groups]
    orders = [group["observed_order"] for group in groups if group["observed_order"] is not None]
    order_in_range = sum(bool(group["observed_order_in_1p5_to_2p5"]) for group in groups)
    richardson_pass = sum(bool(group["richardson_disagreement_le_2pct"]) for group in groups)
    estimators = [f"h{h:g}" for h in H_VALUES] + ["h2_fit"]
    eps_top1 = {
        estimator: sum(row["estimators"][estimator]["eps_rank"] == 1 for row in rankings)
        for estimator in estimators
    }
    eps_worst = {
        estimator: max(row["estimators"][estimator]["eps_rank"] for row in rankings)
        for estimator in estimators
    }
    order_changes = {
        estimator: sum(row["rank_displacement_count_vs_h1pct"][estimator] for row in rankings)
        for estimator in estimators
    }
    parameter_rows: list[dict[str, Any]] = []
    for param in PARAMS:
        selected = [group for group in groups if group["param"] == param]
        ranks = [
            row["estimators"]["h2_fit"]["ranks"][param]
            for row in rankings
        ]
        parameter_rows.append(
            {
                "param": param,
                "median_abs_e0_fit": _median([abs(group["e0_fit"]) for group in selected]),
                "median_e0_fit": _median([group["e0_fit"] for group in selected]),
                "median_h10pct_shift_relative": _median([group["h10pct_shift_relative"] for group in selected]),
                "median_richardson_relative_disagreement": _median(
                    [group["richardson_relative_disagreement"] for group in selected]
                ),
                "median_observed_order": _median([group["observed_order"] for group in selected if group["observed_order"] is not None]),
                "min_extrapolated_rank": min(ranks),
                "max_extrapolated_rank": max(ranks),
            }
        )
    parameter_rows.sort(key=lambda row: (-row["median_abs_e0_fit"], row["param"]))
    h1_ok = order_in_range >= 30 and _median(h10_shifts) <= 0.01 and _percentile(h10_shifts, 0.9) <= 0.05
    h2_ok = richardson_pass >= 38
    h3_ok = eps_top1["h2_fit"] == 6
    return {
        "group_count": len(groups),
        "h10pct_shift_relative": {
            "median": _median(h10_shifts),
            "p90": _percentile(h10_shifts, 0.9),
            "max": max(h10_shifts),
        },
        "observed_order": {
            "numeric_count": len(orders),
            "in_1p5_to_2p5_count": order_in_range,
            "median": _median(orders) if orders else None,
            "min": min(orders) if orders else None,
            "max": max(orders) if orders else None,
        },
        "quadratic_sign_consistent_count": sum(bool(group["quadratic_sign_consistent"]) for group in groups),
        "richardson_relative_disagreement": {
            "median": _median(richardson_rel),
            "p90": _percentile(richardson_rel, 0.9),
            "max": max(richardson_rel),
            "count_le_2pct": richardson_pass,
        },
        "eps_top1_count_by_estimator": eps_top1,
        "eps_worst_rank_by_estimator": eps_worst,
        "ranking_order_change_count_vs_h1pct": order_changes,
        "parameter_table": parameter_rows,
        "thresholds": {
            "observed_order_range": [1.5, 2.5],
            "observed_order_min_groups": 30,
            "h10pct_shift_median_max": 0.01,
            "h10pct_shift_p90_max": 0.05,
            "richardson_relative_disagreement_max": 0.02,
            "richardson_min_groups": 38,
            "eps_rank1_groups": 6,
        },
        "hypothesis_checks": {
            "H0_reproduction": bool(reproduction["pass"]),
            "H1_quadratic_step_response": h1_ok,
            "H2_richardson_consistency": h2_ok,
            "H3_eps_rank_after_extrapolation": h3_ok,
        },
    }


def build_evidence(source_path: Path = DEFAULT_SOURCE) -> dict[str, Any]:
    """Build the complete deterministic X89 evidence payload."""
    started = time.perf_counter()
    source = load_source(source_path)
    lineage = validate_raw_lineage(source)
    point = recompute_point_elasticities(source)
    groups = [
        analyze_group(length, window, param, point["rows"])
        for length in LENGTHS
        for window in WINDOWS
        for param in PARAMS
    ]
    rankings = build_rankings(groups)
    reproduction = {
        "row_count": point["row_count"],
        "max_published_relative_difference": point["max_published_relative_difference"],
        "max_point_lineage_relative_difference": point["max_point_lineage_relative_difference"],
        "raw_lineage": lineage,
        "pass": bool(point["pass"] and lineage["pass"]),
    }
    summary = summarize(groups, rankings, reproduction)
    confirmed = [name for name, passed in summary["hypothesis_checks"].items() if passed]
    falsified = [name for name, passed in summary["hypothesis_checks"].items() if not passed]
    return {
        "schema": SCHEMA,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "source": {
            "path": _display_path(source_path),
            "sha256": hashlib.sha256(source_path.read_bytes()).hexdigest(),
            "run_count": len(source["runs"]),
        },
        "method": {
            "point_estimator": "(ln(ct_plus)-ln(ct_minus))/(2*h)",
            "h_values": list(H_VALUES),
            "fit_model": "E(h)=E0+a*h^2",
            "richardson": "(ratio^2*E_fine-E_coarse)/(ratio^2-1)",
            "richardson_pairs": [[0.01, 0.05], [0.05, 0.10]],
            "percentile": "linear interpolation at (n-1)*q",
            "ranking": "descending absolute elasticity; parameter name breaks ties",
        },
        "reproduction": reproduction,
        "groups": groups,
        "rankings": rankings,
        "summary": summary,
        "hypothesis_confirmed": confirmed,
        "hypothesis_falsified": falsified,
        "scope": {
            "solver_steps": 0,
            "remote_jobs": 0,
            "source_runs_replayed": len(source["runs"]),
            "all_source_runs_not_stationary": all(
                run.get("stationarity", {}).get("stationary") is False for run in source["runs"].values()
            ),
            "physical_accuracy_claim": False,
            "experimental_C_T_comparison": False,
        },
        "generator_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "wall_s": time.perf_counter() - started,
    }


def _fmt(value: Any) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, int):
        return str(value)
    return f"{float(value):.6g}"


def render_markdown(evidence: dict[str, Any]) -> str:
    """Render a compact, numeric evidence report."""
    summary = evidence["summary"]
    reproduction = evidence["reproduction"]
    lines = [
        "# X89 - finite-difference truncation audit",
        "",
        "## Scope and method",
        "",
        f"- Replayed **{evidence['source']['run_count']}** archived X56 micro-runs; no solver step or remote job was used.",
        f"- Recomputed **{reproduction['row_count']}/126** central log elasticities and validated every dense force window.",
        "- Fit `E(h)=E0+a*h^2` separately for 2 lengths x 3 windows x 7 parameters (42 groups).",
        "- Compared Richardson limits from 1%/5% and 5%/10% step pairs.",
        "- All source runs are non-stationary; every elasticity is diagnostic, not a valid physical C_T sensitivity.",
        "",
        "## Reproduction",
        "",
        f"- Maximum published-elasticity relative difference: **{reproduction['max_published_relative_difference']:.3e}**.",
        f"- Maximum point-lineage relative difference: **{reproduction['max_point_lineage_relative_difference']:.3e}**.",
        f"- Maximum raw-force-window relative difference: **{reproduction['raw_lineage']['max_fx_window_relative_difference']:.3e}**.",
        "",
        "## Predeclared hypothesis checks",
        "",
        "| Check | Result | Key number |",
        "|---|---|---:|",
        f"| H0 exact reproduction | {_fmt(summary['hypothesis_checks']['H0_reproduction'])} | {reproduction['max_published_relative_difference']:.3e} |",
        f"| H1 quadratic step response | {_fmt(summary['hypothesis_checks']['H1_quadratic_step_response'])} | {summary['observed_order']['in_1p5_to_2p5_count']}/42 orders in [1.5,2.5] |",
        f"| H2 Richardson consistency | {_fmt(summary['hypothesis_checks']['H2_richardson_consistency'])} | {summary['richardson_relative_disagreement']['count_le_2pct']}/42 <=2% |",
        f"| H3 eps rank after extrapolation | {_fmt(summary['hypothesis_checks']['H3_eps_rank_after_extrapolation'])} | {summary['eps_top1_count_by_estimator']['h2_fit']}/6 rank 1 |",
        "",
        f"H1 is falsified by the observed-order count gate ({summary['observed_order']['in_1p5_to_2p5_count']}/42, required >=30/42); its predeclared magnitude gates pass (median {_fmt(summary['h10pct_shift_relative']['median'])}, P90 {_fmt(summary['h10pct_shift_relative']['p90'])}).",
        "",
        "## Truncation and extrapolation summary",
        "",
        "| Metric | Median | P90 | Max |",
        "|---|---:|---:|---:|",
        f"| Relative shift from h=10% to fitted h->0 | {_fmt(summary['h10pct_shift_relative']['median'])} | {_fmt(summary['h10pct_shift_relative']['p90'])} | {_fmt(summary['h10pct_shift_relative']['max'])} |",
        f"| Adjacent Richardson relative disagreement | {_fmt(summary['richardson_relative_disagreement']['median'])} | {_fmt(summary['richardson_relative_disagreement']['p90'])} | {_fmt(summary['richardson_relative_disagreement']['max'])} |",
        "",
        f"- Observed order: numeric in {summary['observed_order']['numeric_count']}/42 groups; median {_fmt(summary['observed_order']['median'])}, range [{_fmt(summary['observed_order']['min'])}, {_fmt(summary['observed_order']['max'])}].",
        f"- Quadratic-sign consistency: {summary['quadratic_sign_consistent_count']}/42 groups.",
        "",
        "## Parameter decision table",
        "",
        "| Parameter | Median abs E0 | Median h=10% shift | Median Richardson disagreement | Extrapolated rank range |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in summary["parameter_table"]:
        lines.append(
            f"| {row['param']} | {_fmt(row['median_abs_e0_fit'])} | {_fmt(row['median_h10pct_shift_relative'])} | "
            f"{_fmt(row['median_richardson_relative_disagreement'])} | {row['min_extrapolated_rank']}..{row['max_extrapolated_rank']} |"
        )
    lines.extend(
        [
            "",
            "## Ranking stability",
            "",
            "| Estimator | eps rank-1 groups | eps worst rank | Changed order entries vs h=1% |",
            "|---|---:|---:|---:|",
        ]
    )
    for estimator in [f"h{h:g}" for h in H_VALUES] + ["h2_fit"]:
        lines.append(
            f"| {estimator} | {summary['eps_top1_count_by_estimator'][estimator]}/6 | "
            f"{summary['eps_worst_rank_by_estimator'][estimator]} | "
            f"{summary['ranking_order_change_count_vs_h1pct'][estimator]} |"
        )
    lines.extend(
        [
            "",
            "## Interpretation limits",
            "",
            "- The audit separates step-size truncation only within the archived 60-step transients; it does not remove transient, window, voxel-geometry, or model-form uncertainty.",
            "- A three-level observed order is identifiable only when successive differences have the same sign and lie below the p=0 difference-ratio limit.",
            "- Richardson agreement supports an O(h^2) diagnostic; it does not establish stationarity or agreement with the experimental anchor.",
            "",
            "## Reproduction commands",
            "",
            "```bash",
            "PYTHONPATH=$PWD/src python3 tools/suboff_accuracy/x89_suboff_fd_truncation.py --out docs/suboff_accuracy/X89_suboff_fd_truncation.json --md docs/suboff_accuracy/X89_suboff_fd_truncation.md",
            "PYTHONPATH=$PWD/src python3 tools/suboff_accuracy/x89_suboff_fd_truncation.py --check",
            "PYTHONPATH=$PWD/src pytest -q tools/suboff_accuracy/x89_suboff_test_fd_truncation.py",
            "```",
            "",
            "Status: pending independent review.",
            "",
        ]
    )
    return "\n".join(lines)


def _stable_payload(evidence: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in evidence.items() if key not in {"generated_at", "wall_s"}}


def check_evidence(evidence_path: Path = DEFAULT_OUT, source_path: Path = DEFAULT_SOURCE) -> dict[str, Any]:
    """Recompute and require exact agreement on every stable evidence field."""
    saved = json.loads(evidence_path.read_text(encoding="utf-8"))
    recomputed = build_evidence(source_path)
    problems: list[str] = []
    if saved.get("schema") != SCHEMA:
        problems.append("schema mismatch")
    saved_stable = _stable_payload(saved)
    recomputed_stable = _stable_payload(recomputed)
    if saved_stable != recomputed_stable:
        for key in sorted(set(saved_stable) | set(recomputed_stable)):
            if saved_stable.get(key) != recomputed_stable.get(key):
                problems.append(key)
    return {
        "pass": not problems,
        "problems": problems,
        "saved_source_sha256": saved.get("source", {}).get("sha256"),
        "recomputed_source_sha256": recomputed["source"]["sha256"],
        "reproduction_pass": recomputed["reproduction"]["pass"],
        "hypothesis_checks": recomputed["summary"]["hypothesis_checks"],
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--md", type=Path, default=DEFAULT_MD)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args(argv)
    if args.check:
        result = check_evidence(args.out, args.source)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0 if result["pass"] else 1
    evidence = build_evidence(args.source)
    args.out.write_text(json.dumps(evidence, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    args.md.write_text(render_markdown(evidence), encoding="utf-8")
    print(
        json.dumps(
            {
                "out": _display_path(args.out),
                "md": _display_path(args.md),
                "reproduction_rows": evidence["reproduction"]["row_count"],
                "reproduction_max_rel": evidence["reproduction"]["max_published_relative_difference"],
                "groups": len(evidence["groups"]),
                "hypothesis_checks": evidence["summary"]["hypothesis_checks"],
                "wall_s": evidence["wall_s"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0 if evidence["reproduction"]["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
