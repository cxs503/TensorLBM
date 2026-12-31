"""Spatial geometry input contract for the differentiable GEMM step.

The capture mode is run against the pre-fix implementation.  The verify mode
requires malformed geometry to fail before collision or band planning and
requires valid geometry to remain bitwise identical to the capture.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import math
import warnings
from pathlib import Path

import torch

from tensorlbm import gemm_step
from tensorlbm.d3q19 import equilibrium3d
from tensorlbm.gemm_step import differentiable_step_gemm

_BASELINE_JSON = (
    '{"schema":"theme-adapp-1229-2255-83/spatial-geometry-contract/v1","phase":"pre_fix","source_sha256":'
    '"4605c14d0e1fd25cee63c12341fee3b84d6221acc9e2eee4e066a06c60f9d9bb","grid":[2,3,4],"tau":0.8,"periodi'
    'c_sha256":"ff3b51e830c891144fb03436d413ab29f8ecf154b7438463bcd140ca8e761b96","invalid":[{"name":"wei'
    'ght_scalar_0d","channel":"weight","shape":[],"dtype":"float64","fill":0.5,"error":"not enough values'
    ' to unpack (expected 3, got 0)","message":"shape","raised":"ValueError","accepted":false},{"name":"w'
    'eight_111","channel":"weight","shape":[1,1,1],"dtype":"float64","fill":0.5,"error":"ValueError","mes'
    'sage":"shape","raised":null,"accepted":true,"output_shape":[19,2,3,4],"output_dtype":"torch.float64"'
    ',"output_finite":true,"max_abs_diff_vs_periodic":0.008333333333333331,"warnings":[]},{"name":"weight'
    '_131","channel":"weight","shape":[1,3,1],"dtype":"float64","fill":0.5,"error":"ValueError","message"'
    ':"shape","raised":null,"accepted":true,"output_shape":[19,2,3,4],"output_dtype":"torch.float64","out'
    'put_finite":true,"max_abs_diff_vs_periodic":0.008333333333333331,"warnings":[]},{"name":"weight_1y4"'
    ',"channel":"weight","shape":[1,3,4],"dtype":"float64","fill":0.5,"error":"ValueError","message":"sha'
    'pe","raised":null,"accepted":true,"output_shape":[19,2,3,4],"output_dtype":"torch.float64","output_f'
    'inite":true,"max_abs_diff_vs_periodic":0.008333333333333331,"warnings":[]},{"name":"weight_2y4","cha'
    'nnel":"weight","shape":[2,1,4],"dtype":"float64","fill":0.5,"error":"ValueError","message":"shape","'
    'raised":null,"accepted":true,"output_shape":[19,2,3,4],"output_dtype":"torch.float64","output_finite'
    '":true,"max_abs_diff_vs_periodic":0.008333333333333331,"warnings":[]},{"name":"weight_2x1","channel"'
    ':"weight","shape":[2,3,1],"dtype":"float64","fill":0.5,"error":"ValueError","message":"shape","raise'
    'd":null,"accepted":true,"output_shape":[19,2,3,4],"output_dtype":"torch.float64","output_finite":tru'
    'e,"max_abs_diff_vs_periodic":0.008333333333333331,"warnings":[]},{"name":"weight_4d","channel":"weig'
    'ht","shape":[1,2,3,4],"dtype":"float64","fill":0.5,"error":"too many values to unpack (expected 3)",'
    '"message":"shape","raised":"ValueError","accepted":false},{"name":"weight_complex","channel":"weight'
    '","shape":[2,3,4],"dtype":"complex128","fill":"(0.5+1j)","error":"ValueError","message":"real","rais'
    'ed":null,"accepted":true,"output_shape":[19,2,3,4],"output_dtype":"torch.float64","output_finite":tr'
    'ue,"max_abs_diff_vs_periodic":0.008333333333333331,"warnings":["UserWarning"]},{"name":"weight_list"'
    ',"channel":"weight","shape":null,"dtype":null,"fill":null,"error":"\'list\' object has no attribute \'t'
    'o\'","message":"torch.Tensor","raised":"AttributeError","accepted":false},{"name":"mask_111_false","c'
    'hannel":"mask","shape":[1,1,1],"dtype":"bool","fill":false,"error":"ValueError","message":"shape","r'
    'aised":null,"accepted":true,"output_shape":[19,2,3,4],"output_dtype":"torch.float64","output_finite"'
    ':true,"max_abs_diff_vs_periodic":0.0,"warnings":[]},{"name":"mask_111_true","channel":"mask","shape"'
    ':[1,1,1],"dtype":"bool","fill":true,"error":"ValueError","message":"shape","raised":null,"accepted":'
    'true,"output_shape":[19,2,3,4],"output_dtype":"torch.float64","output_finite":true,"max_abs_diff_vs_'
    'periodic":0.016666666666666677,"warnings":[]},{"name":"mask_1y4_false","channel":"mask","shape":[1,3'
    ',4],"dtype":"bool","fill":false,"error":"ValueError","message":"shape","raised":null,"accepted":true'
    ',"output_shape":[19,2,3,4],"output_dtype":"torch.float64","output_finite":true,"max_abs_diff_vs_peri'
    'odic":0.0,"warnings":[]},{"name":"mask_2y4_false","channel":"mask","shape":[2,1,4],"dtype":"bool","f'
    'ill":false,"error":"ValueError","message":"shape","raised":null,"accepted":true,"output_shape":[19,2'
    ',3,4],"output_dtype":"torch.float64","output_finite":true,"max_abs_diff_vs_periodic":0.0,"warnings":'
    '[]},{"name":"mask_2x1_false","channel":"mask","shape":[2,3,1],"dtype":"bool","fill":false,"error":"V'
    'alueError","message":"shape","raised":null,"accepted":true,"output_shape":[19,2,3,4],"output_dtype":'
    '"torch.float64","output_finite":true,"max_abs_diff_vs_periodic":0.0,"warnings":[]},{"name":"mask_flo'
    'at","channel":"mask","shape":[2,3,4],"dtype":"float64","fill":0.0,"error":"ValueError","message":"bo'
    'olean","raised":null,"accepted":true,"output_shape":[19,2,3,4],"output_dtype":"torch.float64","outpu'
    't_finite":true,"max_abs_diff_vs_periodic":0.0,"warnings":[]},{"name":"mask_complex","channel":"mask"'
    ',"shape":[2,3,4],"dtype":"complex128","fill":"(1+1j)","error":"ValueError","message":"boolean","rais'
    'ed":null,"accepted":true,"output_shape":[19,2,3,4],"output_dtype":"torch.float64","output_finite":tr'
    'ue,"max_abs_diff_vs_periodic":0.016666666666666677,"warnings":[]},{"name":"mask_list","channel":"mas'
    'k","shape":null,"dtype":null,"fill":null,"error":"\'list\' object has no attribute \'to\'","message":"to'
    'rch.Tensor","raised":"AttributeError","accepted":false},{"name":"soft_111","channel":"soft","shape":'
    '[1,1,1],"dtype":"float64","fill":0.5,"error":"ValueError","message":"shape","raised":null,"accepted"'
    ':true,"output_shape":[19,2,3,4],"output_dtype":"torch.float64","output_finite":true,"max_abs_diff_vs'
    '_periodic":0.008333333333333331,"warnings":[]},{"name":"soft_complex","channel":"soft","shape":[2,3,'
    '4],"dtype":"complex128","fill":"(0.5+1j)","error":"\\"ge_cpu\\" not implemented for \'ComplexDouble\'","'
    'message":"real","raised":"RuntimeError","accepted":false},{"name":"soft_list","channel":"soft","shap'
    'e":null,"dtype":null,"fill":null,"error":"\'list\' object has no attribute \'detach\'","message":"torch.'
    'Tensor","raised":"AttributeError","accepted":false}],"valid":[{"name":"periodic","channel":"none","o'
    'utput_sha256":"ff3b51e830c891144fb03436d413ab29f8ecf154b7438463bcd140ca8e761b96","output_finite":tru'
    'e},{"name":"mask_false","channel":"mask","dtype":"bool","fill":false,"output_sha256":"ff3b51e830c891'
    '144fb03436d413ab29f8ecf154b7438463bcd140ca8e761b96","output_finite":true},{"name":"mask_pattern","ch'
    'annel":"mask","dtype":"bool","fill":null,"output_sha256":"fc8aff97edd5771a20155a3fa1a336e0715467079b'
    '4042884090cfaf2a31f423","output_finite":true},{"name":"weight_ones","channel":"weight","dtype":"floa'
    't64","fill":1.0,"output_sha256":"ff3b51e830c891144fb03436d413ab29f8ecf154b7438463bcd140ca8e761b96","'
    'output_finite":true},{"name":"weight_pattern","channel":"weight","dtype":"float64","fill":null,"outp'
    'ut_sha256":"429b02a58e38ea72eedc875a51c65b299d6249051d4602d0ba7977f515fa165e","output_finite":true},'
    '{"name":"soft_pattern","channel":"soft","dtype":"float64","fill":null,"output_sha256":"429b02a58e38e'
    'a72eedc875a51c65b299d6249051d4602d0ba7977f515fa165e","output_finite":true},{"name":"weight_pattern_f'
    'loat16","channel":"weight","dtype":"float16","fill":null,"output_sha256":"67a1534e2acca73d362180d345'
    'a3fa24387c313f2b37887c18bcc31b669b9ea8","output_finite":true},{"name":"weight_pattern_bfloat16","cha'
    'nnel":"weight","dtype":"bfloat16","fill":null,"output_sha256":"c4ea127305e275514f89d053d5d5905b50a6b'
    '02834fdcddf6fa66f03a86b3960","output_finite":true},{"name":"weight_pattern_float32","channel":"weigh'
    't","dtype":"float32","fill":null,"output_sha256":"ab694d1522b02724f10858ea293943ab1f0cf8cea378f340fd'
    '4a7d95269cf4c7","output_finite":true},{"name":"weight_pattern_float64","channel":"weight","dtype":"f'
    'loat64","fill":null,"output_sha256":"429b02a58e38ea72eedc875a51c65b299d6249051d4602d0ba7977f515fa165'
    'e","output_finite":true}],"gradient":{"gradient_sha256":"44b9694f73933f646b8ad8eb736c0ee40a8f124cc9d'
    '2b4e73f6d3ffdef596637","gradient_finite":true,"gradient_nonzero":true},"finite_difference":{"ad_dire'
    'ctional":0.012677020454048255,"fd":0.01267702121054981,"relative_error":5.96750248562729e-08,"limit"'
    ':1e-06,"pass":true},"summary":{"invalid_total":20,"pre_fix_accepted":14,"valid_total":10}}'
)

BASELINE = json.loads(_BASELINE_JSON)

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "src" / "tensorlbm" / "gemm_step.py"
GRID = (2, 3, 4)
TAU = 0.8
FD_EPS = 1.0e-6
FD_LIMIT = 1.0e-6
SCHEMA = "theme-adapp-1229-2255-83/spatial-geometry-contract/v1"


def _state(dtype: torch.dtype = torch.float64) -> torch.Tensor:
    rho = torch.ones(GRID, dtype=dtype)
    zero = torch.zeros_like(rho)
    return equilibrium3d(rho, 0.05 * rho, zero, zero)


def _pattern(dtype: torch.dtype = torch.float64) -> torch.Tensor:
    values = torch.linspace(0.2, 0.8, math.prod(GRID), dtype=torch.float64).reshape(GRID)
    return values.to(dtype)


def _tensor_hash(tensor: torch.Tensor) -> str:
    value = tensor.detach().cpu().contiguous()
    raw = value.view(torch.uint8).numpy().tobytes()
    header = f"{value.dtype}:{tuple(value.shape)}:".encode()
    return hashlib.sha256(header + raw).hexdigest()


def _source_hash() -> str:
    return hashlib.sha256(SOURCE.read_bytes()).hexdigest()


def _warning_names(warnings_: list[warnings.WarningMessage]) -> list[str]:
    return [type(item.message).__name__ for item in warnings_]


@contextlib.contextmanager
def _legacy_geometry_validation():
    """Bypass only the new geometry guard to reproduce pre-fix valid semantics."""
    original = gemm_step._validate_geometry_tensor
    gemm_step._validate_geometry_tensor = lambda *args, **kwargs: None
    try:
        yield
    finally:
        gemm_step._validate_geometry_tensor = original


def _invalid_specs() -> list[dict]:
    return [
        {"name": "weight_scalar_0d", "channel": "weight", "shape": (), "dtype": "float64", "fill": 0.5, "error": "ValueError", "message": "shape"},
        {"name": "weight_111", "channel": "weight", "shape": (1, 1, 1), "dtype": "float64", "fill": 0.5, "error": "ValueError", "message": "shape"},
        {"name": "weight_131", "channel": "weight", "shape": (1, 3, 1), "dtype": "float64", "fill": 0.5, "error": "ValueError", "message": "shape"},
        {"name": "weight_1y4", "channel": "weight", "shape": (1, 3, 4), "dtype": "float64", "fill": 0.5, "error": "ValueError", "message": "shape"},
        {"name": "weight_2y4", "channel": "weight", "shape": (2, 1, 4), "dtype": "float64", "fill": 0.5, "error": "ValueError", "message": "shape"},
        {"name": "weight_2x1", "channel": "weight", "shape": (2, 3, 1), "dtype": "float64", "fill": 0.5, "error": "ValueError", "message": "shape"},
        {"name": "weight_4d", "channel": "weight", "shape": (1, 2, 3, 4), "dtype": "float64", "fill": 0.5, "error": "ValueError", "message": "shape"},
        {"name": "weight_complex", "channel": "weight", "shape": GRID, "dtype": "complex128", "fill": 0.5 + 1.0j, "error": "ValueError", "message": "real"},
        {"name": "weight_list", "channel": "weight", "shape": None, "dtype": None, "fill": None, "error": "TypeError", "message": "torch.Tensor"},
        {"name": "mask_111_false", "channel": "mask", "shape": (1, 1, 1), "dtype": "bool", "fill": False, "error": "ValueError", "message": "shape"},
        {"name": "mask_111_true", "channel": "mask", "shape": (1, 1, 1), "dtype": "bool", "fill": True, "error": "ValueError", "message": "shape"},
        {"name": "mask_1y4_false", "channel": "mask", "shape": (1, 3, 4), "dtype": "bool", "fill": False, "error": "ValueError", "message": "shape"},
        {"name": "mask_2y4_false", "channel": "mask", "shape": (2, 1, 4), "dtype": "bool", "fill": False, "error": "ValueError", "message": "shape"},
        {"name": "mask_2x1_false", "channel": "mask", "shape": (2, 3, 1), "dtype": "bool", "fill": False, "error": "ValueError", "message": "shape"},
        {"name": "mask_float", "channel": "mask", "shape": GRID, "dtype": "float64", "fill": 0.0, "error": "ValueError", "message": "boolean"},
        {"name": "mask_complex", "channel": "mask", "shape": GRID, "dtype": "complex128", "fill": 1.0 + 1.0j, "error": "ValueError", "message": "boolean"},
        {"name": "mask_list", "channel": "mask", "shape": None, "dtype": None, "fill": None, "error": "TypeError", "message": "torch.Tensor"},
        {"name": "soft_111", "channel": "soft", "shape": (1, 1, 1), "dtype": "float64", "fill": 0.5, "error": "ValueError", "message": "shape"},
        {"name": "soft_complex", "channel": "soft", "shape": GRID, "dtype": "complex128", "fill": 0.5 + 1.0j, "error": "ValueError", "message": "real"},
        {"name": "soft_list", "channel": "soft", "shape": None, "dtype": None, "fill": None, "error": "TypeError", "message": "torch.Tensor"},
    ]


def _dtype(name: str) -> torch.dtype:
    return getattr(torch, name)


def _make_value(spec: dict):
    if spec["shape"] is None:
        return [[0.0] * GRID[2]] * GRID[1]
    return torch.full(spec["shape"], spec["fill"], dtype=_dtype(spec["dtype"]))


class _SoftValue:
    def __init__(self, value):
        self.value = value

    def fluid_weight(self, nz, ny, nx, dtype, device):
        del nz, ny, nx, dtype, device
        return self.value


def _kwargs_for(spec: dict) -> dict:
    value = _make_value(spec)
    if spec["channel"] == "soft":
        return {"soft": _SoftValue(value)}
    return {spec["channel"]: value}


def _valid_specs() -> list[dict]:
    specs = [
        {"name": "periodic", "channel": "none"},
        {"name": "mask_false", "channel": "mask", "dtype": "bool", "fill": False},
        {"name": "mask_pattern", "channel": "mask", "dtype": "bool", "fill": None},
        {"name": "weight_ones", "channel": "weight", "dtype": "float64", "fill": 1.0},
        {"name": "weight_pattern", "channel": "weight", "dtype": "float64", "fill": None},
        {"name": "soft_pattern", "channel": "soft", "dtype": "float64", "fill": None},
    ]
    for dtype in ("float16", "bfloat16", "float32", "float64"):
        specs.append({"name": f"weight_pattern_{dtype}", "channel": "weight", "dtype": dtype, "fill": None})
    return specs


def _valid_kwargs(spec: dict, dtype: torch.dtype | None = None) -> dict:
    channel = spec["channel"]
    if channel == "none":
        return {}
    if channel == "mask":
        if spec["fill"] is None:
            value = _pattern(torch.float64).to(torch.bool)
        else:
            value = torch.full(GRID, spec["fill"], dtype=torch.bool)
        return {"mask": value}
    value = _pattern(_dtype(spec["dtype"]) if dtype is None else dtype)
    if spec["fill"] is not None:
        value = torch.full(GRID, spec["fill"], dtype=value.dtype)
    if channel == "soft":
        return {"soft": _SoftValue(value)}
    return {"weight": value}


def _gradient_probe() -> tuple[dict, dict]:
    f = _state()
    weight = _pattern().requires_grad_(True)
    probe = torch.linspace(-1.0, 1.0, f.numel(), dtype=torch.float64).reshape_as(f)
    out = differentiable_step_gemm(f, TAU, weight=weight)
    (grad,) = torch.autograd.grad((out * probe).sum(), weight)

    def loss(value: torch.Tensor) -> torch.Tensor:
        return (differentiable_step_gemm(f, TAU, weight=value) * probe).sum()

    generator = torch.Generator().manual_seed(225583)
    direction = torch.randn(GRID, generator=generator, dtype=torch.float64)
    direction /= direction.abs().max()
    plus = loss(weight.detach() + FD_EPS * direction)
    minus = loss(weight.detach() - FD_EPS * direction)
    fd = (plus - minus) / (2.0 * FD_EPS)
    ad_directional = float((grad.detach() * direction).sum())
    rel = abs(ad_directional - float(fd.detach())) / max(abs(ad_directional), abs(float(fd.detach())), 1.0e-300)
    legacy_leaf = weight.detach().clone().requires_grad_(True)
    with _legacy_geometry_validation():
        legacy_out = differentiable_step_gemm(f, TAU, weight=legacy_leaf)
        (legacy_grad,) = torch.autograd.grad((legacy_out * probe).sum(), legacy_leaf)
    return (
        {
            "gradient_sha256": _tensor_hash(grad),
            "legacy_emulated_sha256": _tensor_hash(legacy_grad),
            "legacy_bitwise_equal": torch.equal(grad, legacy_grad),
            "gradient_finite": bool(torch.isfinite(grad).all()),
            "gradient_nonzero": bool(grad.abs().sum() > 0),
        },
        {"ad_directional": ad_directional, "fd": float(fd.detach()), "relative_error": rel, "limit": FD_LIMIT, "pass": rel <= FD_LIMIT},
    )


def run_capture(output: Path) -> dict:
    periodic = differentiable_step_gemm(_state(), TAU)
    periodic_hash = _tensor_hash(periodic)
    invalid = []
    for spec in _invalid_specs():
        record = dict(spec)
        try:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                out = differentiable_step_gemm(_state(), TAU, **_kwargs_for(spec))
            record.update(
                raised=None,
                accepted=True,
                output_shape=list(out.shape),
                output_dtype=str(out.dtype),
                output_finite=bool(torch.isfinite(out).all()),
                max_abs_diff_vs_periodic=float((out - periodic).abs().max()),
                warnings=_warning_names(caught),
            )
        except Exception as exc:  # capture records the pre-fix failure mode verbatim
            record.update(raised=type(exc).__name__, accepted=False, error=str(exc)[:300])
        invalid.append(record)

    valid = []
    for spec in _valid_specs():
        out = differentiable_step_gemm(_state(), TAU, **_valid_kwargs(spec))
        valid.append({**spec, "output_sha256": _tensor_hash(out), "output_finite": bool(torch.isfinite(out).all())})

    gradient, finite_difference = _gradient_probe()
    accepted = sum(row["accepted"] for row in invalid)
    payload = {
        "schema": SCHEMA,
        "phase": "pre_fix",
        "source_sha256": _source_hash(),
        "grid": list(GRID),
        "tau": TAU,
        "periodic_sha256": periodic_hash,
        "invalid": invalid,
        "valid": valid,
        "gradient": gradient,
        "finite_difference": finite_difference,
        "summary": {"invalid_total": len(invalid), "pre_fix_accepted": accepted, "valid_total": len(valid)},
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2, ensure_ascii=False, default=str) + "\n", encoding="utf-8")
    return payload


def run_verify(baseline: dict | Path, output: Path) -> dict:
    if isinstance(baseline, Path):
        baseline = json.loads(baseline.read_text(encoding="utf-8"))
    if baseline.get("phase") != "pre_fix":
        raise ValueError("baseline must be a pre_fix capture")
    invalid = []
    for spec in _invalid_specs():
        record = dict(spec)
        original_collide = gemm_step._collide_step
        original_band = gemm_step.band_plan

        def forbidden_collision(*args, **kwargs):
            del args, kwargs
            raise AssertionError("collision ran before geometry validation")

        def forbidden_band(*args, **kwargs):
            del args, kwargs
            raise AssertionError("band planning ran before geometry validation")

        gemm_step._collide_step = forbidden_collision
        gemm_step.band_plan = forbidden_band
        try:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                differentiable_step_gemm(_state(), TAU, **_kwargs_for(spec))
            record.update(raised=None, pass_=False, warnings=_warning_names(caught))
        except Exception as exc:
            expected = getattr(__import__("builtins"), spec["error"])
            record.update(
                raised=type(exc).__name__,
                pass_=isinstance(exc, expected) and spec["message"] in str(exc) and not isinstance(exc, AssertionError),
                error=str(exc)[:300],
                warnings=_warning_names(caught),
            )
        finally:
            gemm_step._collide_step = original_collide
            gemm_step.band_plan = original_band
        invalid.append(record)

    baseline_valid = {row["name"]: row for row in baseline["valid"]}
    valid = []
    for spec in _valid_specs():
        out = differentiable_step_gemm(_state(), TAU, **_valid_kwargs(spec))
        with _legacy_geometry_validation():
            legacy = differentiable_step_gemm(_state(), TAU, **_valid_kwargs(spec))
        digest = _tensor_hash(out)
        valid.append(
            {
                **spec,
                "output_sha256": digest,
                "legacy_emulated_sha256": _tensor_hash(legacy),
                "baseline_sha256": baseline_valid[spec["name"]]["output_sha256"],
                "baseline_hash_equal": digest == baseline_valid[spec["name"]]["output_sha256"],
                "bitwise_equal": torch.equal(out, legacy),
                "output_finite": bool(torch.isfinite(out).all()),
            }
        )

    gradient, finite_difference = _gradient_probe()
    gradient["baseline_sha256"] = baseline["gradient"]["gradient_sha256"]
    gradient["baseline_hash_equal"] = gradient["gradient_sha256"] == baseline["gradient"]["gradient_sha256"]
    gradient["bitwise_equal"] = gradient["legacy_bitwise_equal"]
    rejected = sum(row["pass_"] for row in invalid)
    valid_equal = sum(row["bitwise_equal"] for row in valid)
    passed = (
        baseline["summary"]["pre_fix_accepted"] >= 10
        and rejected == len(invalid)
        and valid_equal == len(valid)
        and all(row["output_finite"] for row in valid)
        and gradient["bitwise_equal"]
        and gradient["gradient_finite"]
        and gradient["gradient_nonzero"]
        and finite_difference["pass"]
    )
    payload = {
        "schema": SCHEMA,
        "phase": "post_fix",
        "source_sha256": _source_hash(),
        "baseline_source_sha256": baseline["source_sha256"],
        "grid": list(GRID),
        "tau": TAU,
        "invalid": invalid,
        "valid": valid,
        "gradient": gradient,
        "finite_difference": finite_difference,
        "summary": {
            "pre_fix_accepted": baseline["summary"]["pre_fix_accepted"],
            "invalid_total": len(invalid),
            "rejected_before_collision_and_band": rejected,
            "valid_total": len(valid),
            "valid_bitwise_equal": valid_equal,
            "pass": passed,
        },
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2, ensure_ascii=False, default=str) + "\n", encoding="utf-8")
    return payload


def verify_payload(payload: dict) -> list[str]:
    problems = []
    summary = payload.get("summary", {})
    if payload.get("schema") != SCHEMA:
        problems.append("schema mismatch")
    if summary.get("pre_fix_accepted", 0) < 10:
        problems.append("pre-fix capture did not reproduce at least 10 silent acceptances")
    invalid = payload.get("invalid", [])
    valid = payload.get("valid", [])
    if summary.get("invalid_total", 0) < 14:
        problems.append("fewer than 14 invalid cases")
    if len(invalid) != summary.get("invalid_total"):
        problems.append("invalid row count does not match summary")
    if not all(row.get("pass_") is True for row in invalid):
        problems.append("not every invalid case failed before collision and band planning")
    if any(row.get("warnings") for row in invalid):
        problems.append("invalid inputs emitted warnings")
    if summary.get("rejected_before_collision_and_band") != summary.get("invalid_total"):
        problems.append("rejection count does not match summary")
    if len(valid) != summary.get("valid_total"):
        problems.append("valid row count does not match summary")
    if not all(row.get("bitwise_equal") is True and row.get("output_finite") is True for row in valid):
        problems.append("valid forward parity failed")
    if summary.get("valid_bitwise_equal") != summary.get("valid_total"):
        problems.append("valid parity count does not match summary")
    gradient = payload.get("gradient", {})
    if not gradient.get("bitwise_equal"):
        problems.append("valid gradient changed")
    if not gradient.get("gradient_finite") or not gradient.get("gradient_nonzero"):
        problems.append("valid gradient is not finite and nonzero")
    if payload.get("source_sha256") == payload.get("baseline_source_sha256"):
        problems.append("post-fix source hash matches the pre-fix baseline")
    if not payload.get("finite_difference", {}).get("pass"):
        problems.append("finite-difference gate failed")
    if summary.get("pass") is not True:
        problems.append("summary pass is not true")
    return problems


def render_markdown(payload: dict) -> str:
    s = payload["summary"]
    lines = [
        "# Spatial geometry contract evidence",
        "",
        f"- Pre-fix silent acceptances: {s['pre_fix_accepted']}",
        f"- Post-fix rejected before collision/band planning: {s['rejected_before_collision_and_band']}/{s['invalid_total']}",
        f"- Valid bitwise-equal forwards: {s['valid_bitwise_equal']}/{s['valid_total']}",
        f"- FP64 weight-gradient AD/FD relative error: {payload['finite_difference']['relative_error']:.3e}",
        "",
        "| invalid case | pre-fix | post-fix |",
        "|---|---:|---:|",
    ]
    pre = {row["name"]: row for row in BASELINE["invalid"]}
    for row in payload["invalid"]:
        lines.append(f"| {row['name']} | {'accepted' if pre[row['name']]['accepted'] else pre[row['name']]['raised']} | {row['raised']} |")
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", type=Path)
    sub = parser.add_subparsers(dest="command")
    capture = sub.add_parser("capture")
    capture.add_argument("--output", type=Path, required=True)
    verify = sub.add_parser("verify")
    verify.add_argument("--baseline", type=Path, required=True)
    verify.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.check is not None:
        payload = json.loads(args.check.read_text(encoding="utf-8"))
        problems = verify_payload(payload)
        print(json.dumps({"problems": problems, "summary": payload.get("summary", {})}, sort_keys=True))
        return 0 if not problems else 1
    if args.command == "capture":
        payload = run_capture(args.output)
        print(json.dumps(payload["summary"], sort_keys=True))
        return 0
    if args.command == "verify":
        payload = run_verify(args.baseline, args.output)
        print(json.dumps(payload["summary"], sort_keys=True))
        return 0 if payload["summary"]["pass"] else 1
    parser.error("choose capture, verify, or --check PAYLOAD")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
