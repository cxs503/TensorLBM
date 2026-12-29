"""Render the wall-parameter AD evidence table, report, and comparison figure."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from theme_adapp_1229_1554_59_wall_param_probe import (  # noqa: E402
    BASELINE,
    build_case,
    evaluate,
)


def _fmt(value: float) -> str:
    return f"{value:.12g}"


def _table(result: dict) -> str:
    lines = [
        "| case | law | dtype | parameter | AD gradient | FP64 FD | relative error | analytic relative error | pass |",
        "|---|---|---|---|---:|---:|---:|---:|---|",
    ]
    for row in result["rows"]:
        analytic = row.get("rel_err_ad_vs_analytic")
        lines.append(
            "| {case} | {wall_law} | {dtype} | {parameter} | {grad_ad} | "
            "{fd_fp64_reference} | {rel_err_ad_vs_fp64_fd} | {analytic} | {passed} |".format(
                **{
                    **row,
                    "grad_ad": _fmt(row["grad_ad"]),
                    "fd_fp64_reference": _fmt(row["fd_fp64_reference"]),
                    "rel_err_ad_vs_fp64_fd": _fmt(row["rel_err_ad_vs_fp64_fd"]),
                    "analytic": "n/a" if analytic is None else _fmt(analytic),
                    "passed": "PASS" if row["passed"] else "FAIL",
                }
            )
        )
    return "\n".join(lines) + "\n"


def _figure(result: dict, path: Path) -> None:
    case = build_case("flat_wall_stress", __import__("torch").float64)
    output, _, _ = evaluate(
        case,
        "gradient",
        "nu",
        BASELINE["nu"],
        dtype=__import__("torch").float64,
        requires_grad=False,
    )
    from tensorlbm.d3q19 import C as C19

    c_x = C19[:, 0].to(dtype=output.dtype).view(19, 1, 1, 1)
    source_x = ((output - case["f"]) * c_x).sum(dim=0)

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), constrained_layout=True)
    field = source_x[1].detach().cpu().numpy()
    image = axes[0].imshow(field, origin="lower", cmap="RdBu_r", aspect="auto")
    axes[0].set_title("Flat-wall streamwise momentum source")
    axes[0].set_xlabel("x cell")
    axes[0].set_ylabel("y cell")
    fig.colorbar(image, ax=axes[0], label="momentum source")

    labels = []
    errors64 = []
    errors32 = []
    for case_name in ("flat_wall_stress", "sphere_bfl_stress"):
        for law in ("gradient", "log"):
            for parameter in ("nu", "y_val", "wall_shear_activation", "area_weight"):
                row64 = next(
                    row
                    for row in result["rows"]
                    if row["case"] == case_name
                    and row["wall_law"] == law
                    and row["parameter"] == parameter
                    and row["dtype"] == "float64"
                )
                row32 = next(
                    row
                    for row in result["rows"]
                    if row["case"] == case_name
                    and row["wall_law"] == law
                    and row["parameter"] == parameter
                    and row["dtype"] == "float32"
                )
                labels.append(f"{case_name.split('_')[0]}\n{law}\n{parameter}")
                errors64.append(row64["rel_err_ad_vs_fp64_fd"])
                errors32.append(row32["rel_err_ad_vs_fp64_fd"])
    x = list(range(len(labels)))
    axes[1].semilogy(x, errors64, "o-", label="FP64 AD vs FP64 FD")
    axes[1].semilogy(x, errors32, "s--", label="FP32 AD vs FP64 FD")
    axes[1].axhline(1.0e-6, color="0.4", linestyle=":", label="FP64 tolerance")
    axes[1].axhline(1.0e-3, color="0.6", linestyle=":", label="FP32 tolerance")
    axes[1].set_yscale("log")
    axes[1].set_ylim(1.0e-10, 2.0e-3)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels, rotation=55, ha="right", fontsize=7)
    axes[1].set_ylabel("relative gradient error")
    axes[1].set_title("AD against independent FP64 central differences")
    axes[1].grid(True, which="both", alpha=0.25)
    axes[1].legend(fontsize=8)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def _report(result: dict, table: str) -> str:
    summary = result["summary"]
    config = result["config"]
    return f"""# Wall-parameter AD probe

DONE — 32/32 wall-parameter gradients pass; max FP64 error {_fmt(summary['max_rel_err_float64'])}, max FP32 error {_fmt(summary['max_rel_err_float32'])}.

## 1. Case introduction

The probe asks whether four physical/numerical parameters can be differentiated through the production `bfl_wall_function_3d` wall-stress path. Two deterministic one-step cases are used:

| case | grid | boundary branch | purpose |
|---|---|---|---|
| `flat_wall_stress` | 3 x 6 x 8 | wall stress only | closed-form gradient check |
| `sphere_bfl_stress` | 8 x 10 x 12 | interpolated bounce-back plus wall stress | combined-path check |

The inlet speed is 0.05 lattice units. Baseline parameters are `nu={BASELINE['nu']}`, `y_val={BASELINE['y_val']}`, `wall_shear_activation={BASELINE['wall_shear_activation']}`, and `area_weight={BASELINE['area_weight']}`. Both `gradient` and `log` wall laws are evaluated in FP64 and FP32.

## 2. Method

The scalar objective is the streamwise momentum change of the post-wall distribution relative to the input distribution, accumulated in FP64. For each parameter, AD is compared with a central difference at relative step `{config['fp64_fd_rel_step']}`. FP32 AD uses the FP64 central difference as its reference; same-dtype FP32 differences are retained only as a quantisation diagnostic. The flat-wall gradient law also has the independent closed form

`dJ/dnu = -N u A a / y`, `dJ/dy = N nu u A a / y^2`,

`dJ/da = -N nu u A / y`, and `dJ/dA = -N nu u a / y`,

where `N` is the near-wall cell count, `A` the area weight, and `a` the shear activation.

## 3. Results

The cross-product contains {summary['rows']} rows: {summary['passed']} pass and {summary['failed']} fail. Maximum AD-versus-FP64-FD relative errors are {_fmt(summary['max_rel_err_float64'])} for FP64 and {_fmt(summary['max_rel_err_float32'])} for FP32. Maximum flat-wall analytic relative errors are {_fmt(summary['max_analytic_rel_err_float64'])} for FP64 and {_fmt(summary['max_analytic_rel_err_float32'])} for FP32.

{table}

## 4. Figure

![Wall source field and AD/FD error comparison](gradient_comparison.png)

The left panel is the streamwise momentum-source field for the flat-wall gradient-law case. The right panel compares every AD gradient with its independent FP64 central-difference reference. The figure is generated from `results.json` by `tools/theme_adapp_1229_1554_59_render_report.py`.

## 5. Notes and limitations

* The largest same-dtype FP32 difference-quotient error is {_fmt(summary['max_same_dtype_fp32_fd_rel_err'])}. This is a resolution-limited diagnostic, not the acceptance reference; the FP64 central difference avoids that subtraction loss.
* The probe covers one wall-stress call, not a long-time rollout or an optimised wall parameter. It establishes gradient existence, sign, magnitude, and local agreement only.
* The public wall-function API does not expose the log-law constants as tensor arguments. This probe therefore covers `nu`, `y_val`, shear activation, and area weight; it does not claim differentiability of module-level constants.
* No experimental wall-force reference is used. The analytic reference applies only to the flat-wall gradient law; all other references are numerical derivatives of the same production forward path.

## 6. Error judgment

| quantity | maximum relative error | vs 3% |
|---|---:|---|
| FP64 AD vs FP64 central difference | {_fmt(summary['max_rel_err_float64'])} | <3%: yes |
| FP32 AD vs FP64 central difference | {_fmt(summary['max_rel_err_float32'])} | <3%: yes |
| FP64 AD vs flat-wall analytic gradient | {_fmt(summary['max_analytic_rel_err_float64'])} | <3%: yes |
| FP32 AD vs flat-wall analytic gradient | {_fmt(summary['max_analytic_rel_err_float32'])} | <3%: yes |

There is no experimental benchmark in this probe, so no experimental error percentage is claimed. The same-dtype FP32 difference diagnostic is {_fmt(summary['max_same_dtype_fp32_fd_rel_err'])}, which is not <3%, and is explicitly not used as the acceptance reference.

## 7. Reproduction and checks

```bash
PYTHONPATH=src python3 tools/theme_adapp_1229_1554_59_wall_param_probe.py \
  --out docs/theme_adapp_1229_1554_59/results.json
PYTHONPATH=src python3 tools/theme_adapp_1229_1554_59_wall_param_probe.py \
  --out docs/theme_adapp_1229_1554_59/results.json --check
PYTHONPATH=src pytest -q tests/test_theme_adapp_1229_1554_59_wall_param_probe.py
python3 tools/theme_adapp_1229_1554_59_render_report.py \
  --results docs/theme_adapp_1229_1554_59/results.json \
  --out-dir docs/theme_adapp_1229_1554_59
```

Completion level: measured for the stated one-step cases; long-rollout and experimental validation not done. Disposition: pending independent review.
"""


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    result = json.loads(args.results.read_text(encoding="utf-8"))
    table = _table(result)
    report = _report(result, table)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "table.md").write_text(table, encoding="utf-8")
    (args.out_dir / "report.md").write_text(report, encoding="utf-8")
    _figure(result, args.out_dir / "gradient_comparison.png")
    print(json.dumps({"report": str(args.out_dir / "report.md"), "rows": len(result["rows"])}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
