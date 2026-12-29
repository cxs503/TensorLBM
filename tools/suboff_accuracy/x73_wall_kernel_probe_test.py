"""Invariant tests for the X73 wall-kernel startup probe.

The tests pin the two quantitative claims of the lane:

1. the mass source of one wall call on a uniform field equals the closed form
   of the two BFL branches (and the moving-wall correction), and
2. the startup instability of the ``wall_model_slip`` closure disappears when
   the wall velocity stops tracking the local fluid velocity.

They are deliberately short (tens of steps on a 192x32x32 grid) and never
assert a resistance coefficient.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))

import x73_nested_bisect as x73_nested  # noqa: E402
import x73_wall_kernel_probe as x73  # noqa: E402

NESTED_FINEST = [
    "--nx", "192",
    "--ny", "32",
    "--nz", "32",
    "--hull-length", "160",
    "--cx", "96",
    "--cy", "16",
    "--cz", "16",
    "--nu", "2.88e-4",
]


def run(**overrides: object) -> dict:
    argv = ["--label", "test", "--steps", "1"] + NESTED_FINEST
    for key, value in overrides.items():
        flag = "--" + key.replace("_", "-")
        if isinstance(value, bool):
            argv.append(flag if value else "--no-" + key.replace("_", "-"))
        else:
            argv += [flag, str(value)]
    return x73.run_case(x73.parser().parse_args(argv))


def test_first_call_source_matches_closed_form() -> None:
    for mode, activation in (
        ("stationary", 1.0),
        ("wall_model_slip", 1.0),
        ("wall_model_slip", 0.0),
    ):
        payload = run(mode=mode, activation=activation)
        predicted = payload["first_call_predicted_source"]
        measured = payload["first_call_measured_source"]
        assert predicted > 0.0
        assert abs(measured - predicted) / predicted < 1.0e-5, (mode, activation)


def test_stationary_source_is_exactly_the_inflow_speed() -> None:
    payload = run(mode="stationary")
    assert abs(payload["first_call_measured_source"] - payload["u"]) < 1.0e-6


def test_activation_zero_is_transparent_only_for_half_way_links() -> None:
    transparent = run(mode="wall_model_slip", activation=0.0, q_mode="half")
    assert transparent["first_call_measured_source"] < 1.0e-6
    residual = run(mode="wall_model_slip", activation=0.0)
    # the q > 1/2 branch keeps 3*rho*(c.u)*w*(1/q - 2) per link
    assert residual["first_call_measured_source"] > 0.1 * residual["u"]


def test_local_wall_velocity_feedback_drives_the_instability() -> None:
    slip = run(mode="wall_model_slip", steps=20)
    frozen = run(mode="wall_model_slip", steps=20, wall_velocity_feedback="frozen")
    stationary = run(mode="stationary", steps=20)
    assert slip["final_peak_speed"] > 2.0 * stationary["final_peak_speed"]
    assert frozen["status"] == "completed"
    assert stationary["status"] == "completed"
    assert frozen["final_peak_speed"] < 0.1
    assert stationary["final_peak_speed"] < 0.1
    assert frozen["final_minimum_population"] > 0.01
    assert stationary["final_minimum_population"] > 0.01


def test_pure_bounce_back_is_stable() -> None:
    payload = run(mode="wall_model_slip", steps=20, q_mode="half")
    assert payload["status"] == "completed"
    assert payload["final_peak_speed"] < 0.1
    assert payload["final_minimum_population"] > 0.01


def test_nested_override_helper_semantics() -> None:
    argv = ["--steps", "6", "--disable-wall-stress", "--cs-smag", "0.0"]
    assert x73_nested.apply_overrides(argv, {"steps": 10}) == [
        "--steps", "10", "--disable-wall-stress", "--cs-smag", "0.0",
    ]
    assert x73_nested.apply_overrides(argv, {"disable_wall_stress": None}) == [
        "--steps", "6", "--cs-smag", "0.0",
    ]
    assert x73_nested.apply_overrides(argv, {"ramp_steps": 3000})[-2:] == [
        "--ramp-steps", "3000",
    ]
    assert x73_nested.apply_overrides(argv, {"deep_wall_margin": 0})[-2:] == [
        "--deep-wall-margin", "0",
    ]


def test_nested_base_argv_is_the_h1_probe_family() -> None:
    argv = x73_nested.BASE_ARGV
    assert argv[argv.index("--nx") + 1] == "100"
    assert argv[argv.index("--hull-length") + 1] == "20"
    assert argv[argv.index("--deep-wall-margin") + 1] == "3"
    assert argv[argv.index("--health-interval") + 1] == "1"
    assert "--disable-wall-stress" in argv


@pytest.mark.parametrize("mode", ["stationary", "wall_model_slip"])
def test_probe_records_raw_population_before_limiting(mode: str) -> None:
    payload = run(mode=mode, steps=2)
    records = payload["records"]
    assert len(records) == 2
    for record in records:
        assert record["raw_minimum_population"] <= record["minimum_population"] + 1.0e-12
        assert 0.0 <= record["positivity_limited_fraction"] <= 1.0
