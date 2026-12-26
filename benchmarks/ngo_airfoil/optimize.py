"""Constrained discrete drag search and independent trajectory checks."""

import argparse
import ctypes as ct
import hashlib
import json
import os
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import torch
from analytic import analytic
from cases import BASE, EPS, Z_VALUES, controls
from reference import reference
from study import advance, prepare, read, report


def compile_cpu(tmp):
    src = Path(__file__).with_name("advance.cpp")
    lib = Path(tmp) / "advance.so"
    subprocess.run(
        [
            os.environ.get("CXX", "g++"),
            "-std=c++17",
            "-O3",
            "-fopenmp-simd",
            "-march=native",
            "-shared",
            "-fPIC",
            str(src),
            "-o",
            str(lib),
        ],
        check=True,
    )
    return ct.CDLL(str(lib))


def check_parity(lib, base):
    checks = []
    for n, steps, ramp in [(16, 40, 0), (12, 70, 20)]:
        field, history, gradient = reference(base, n, steps, 0.075, 40, 0.37, ramp)
        for j, axis in enumerate(("z", "t")):
            h, f = advance(
                lib, prepare(base, n, 0.37, axis), steps, 0.075, 40, True, ramp * 0.075 / n
            )
            errors = dict(
                max_pop=abs(f - field).max(),
                max_load=abs(h[:, :2] - history).max(),
                grad_error=abs(h[:, 2].mean() - gradient[j]),
            )
            if not all(v < 1e-9 for v in errors.values()):
                raise ArithmeticError(f"native/Torch discrepancy {errors}")
            checks.append(dict(n=n, steps=steps, axis=axis, **errors))
    return checks


def inputs(folder):
    data = {}
    provenance = {}
    for label, t, z in controls():
        path = folder / (label + ".csv")
        meta = json.loads(path.with_suffix(".csv.json").read_text())
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if (
            meta["schema"] != "tensorcad.symmetric_section.v1"
            or meta["csv_sha256"] != digest
            or not abs(meta["t"] - t) < 1e-14
            or not abs(meta["z"] - z) < 1e-14
            or meta["dtype"] != "float64"
            or meta["n"] != 1025
        ):
            raise ValueError(f"wrong input or provenance for {label}")
        data[label] = read(path)
        provenance[label] = meta
    if len({m["weights_sha256"] for m in provenance.values()}) != 1:
        raise ValueError("all geometries must use the same checkpoint")
    for z in Z_VALUES:
        data[f"analytic_{z:.3f}"] = analytic(data[BASE], z)
    x0, y0, *_ = data[BASE]
    target = 2 * torch.trapezoid(y0, x0)
    for name, (x, y, dz, dt) in data.items():
        if not (
            x.shape == (1025,)
            and torch.equal(x, x0)
            and abs(2 * torch.trapezoid(y, x) - target) < 1.0e-12
            and 0.1 <= 2 * y.max() <= 0.16
            and (torch.stack((dz, dt))[:, [0, -1]] == 0).all()
            and torch.trapezoid(torch.stack((dz, dt)), x).abs().max() < 1.0e-11
        ):
            raise ValueError(f"section constraints violated for {name}")
    return data, provenance


def gradient_check(rows, data, n):
    ref = prepare(data[BASE], n, 0.37, None)
    checks = {}
    for axis in ("t", "z"):
        pm = ["d" + axis + sign for sign in "pm"]
        for name in pm:
            test = prepare(data[name], n, 0.37, None)
            if not (torch.equal(ref[0].solid, test[0].solid) and np.array_equal(ref[1], test[1])):
                raise ArithmeticError("FD changed a cut-link mask or BFL branch")
        tangent = next(r for r in rows if r["name"] == BASE and r["n"] == n and r["axis"] == axis)
        p, m = [next(r["cd"] for r in rows if r["n"] == n and r["name"] == name) for name in pm]
        baseline = next(
            r
            for r in rows
            if r["n"] == n
            and r["name"] == BASE
            and r["axis"] is None
            and r["shift"] == 0.37
            and r["u"] == 0.075
        )
        fd = (p - m) / (2 * EPS)
        err = abs(fd - tangent["gradient"])
        if not (err < 5e-7 and abs(baseline["cd"] - tangent["cd"]) < 1e-9):
            raise ArithmeticError(f"end-to-end derivative mismatch: {axis} {n} {err}")
        checks[axis] = dict(forward=tangent["gradient"], fd=fd, abs_error=err)
    return checks


def coordinate_descent(evaluate):
    """One bounded z then t sweep. Accept only after a fresh primal solve.

    Endpoints are available on both sides for the first step. The t grid is
    available at z=.65, so a different first step ends the sweep there.
    """
    current = BASE
    trace = []
    for axis in ("z", "t"):
        if axis == "t" and current != "0.12_0.650":
            break
        row = evaluate(current, axis)
        g = row["gradient"]
        if not np.isfinite(g):
            raise ArithmeticError("nonfinite gradient")
        trials = [-0.65] if g > 0 else [0.65, 0.325]
        if axis == "t":
            trials = [-0.02, -0.01] if g > 0 else [0.02, 0.01]
        for delta in trials:
            candidate = f"0.12_{delta:.3f}" if axis == "z" else f"{0.12 + delta:.2f}_0.650"
            loss = evaluate(candidate, None)["cd"]
            accept = loss < row["cd"] and loss <= row["cd"] + 1.0e-4 * g * delta
            trace.append(
                dict(
                    axis=axis,
                    start=current,
                    gradient=g,
                    step=delta,
                    trial=candidate,
                    cd=loss,
                    accepted=bool(accept),
                )
            )
            if accept:
                current = candidate
                break
    return current, trace


def summarize(rows, data, full):
    for r in rows:
        if not (
            r["cd"] > 0
            and abs(r["cl"]) < 1e-8
            and abs(r["flux_error"]) < 0.005
            and abs(r["cd"] - r["prev"]) < 1e-4
            and r["std"] < 2.0e-4
            and 0.95 < r["rho"][0] <= r["rho"][1] < 1.05
        ):
            raise ArithmeticError(f"failed trajectory guard {r}")
    coarse = {r["name"]: r["cd"] for r in rows if r["n"] == 24 and r["axis"] is None}
    # Only unperturbed grid points take part in selection.
    pool = [name for name, _, _ in controls() if not name.startswith("d")]
    best = min(pool, key=coarse.__getitem__)
    control = min((f"analytic_{z:.3f}" for z in Z_VALUES), key=coarse.__getitem__)
    if not coarse[best] < coarse[BASE]:
        raise ArithmeticError("no improvement")
    checks = {n: gradient_check(rows, data, n) for n in ([24, 40] if full else [24])}

    def lookup(name, axis):
        return next(r for r in rows if r["n"] == 24 and r["name"] == name and r["axis"] == axis)

    optimum, trace = coordinate_descent(lookup)
    changes = []
    for n, shift, u in [(24, 0.37, 0.075)] + (holds() if full else []):
        drags = {
            r["name"]: r["cd"]
            for r in rows
            if (r["n"], r["shift"], r["u"], r["axis"]) == (n, shift, u, None)
        }
        reduction = 100 * (1 - drags[best] / drags[BASE])
        if reduction <= 0:
            raise ArithmeticError("candidate does not transfer")
        changes.append(
            dict(
                n=n,
                shift=shift,
                u=u,
                drop_percent=reduction,
                base=drags[BASE],
                candidate=drags[best],
            )
        )
    return dict(
        selected=best,
        descent=optimum,
        trace=trace,
        analytic_selected=control,
        gradients=checks,
        comparisons=changes,
    )


def holds():
    return [
        (40, 0.37, 0.075),
        (64, 0.37, 0.075),
        (40, 0.73, 0.075),
        (40, 0.37, 0.05),
        (64, 0.37, 0.05),
    ]


def run(folder, out, full):
    data, meta = inputs(folder)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    with tempfile.TemporaryDirectory() as tmp, (out / "runs.jsonl").open("w") as log:
        lib = compile_cpu(tmp)
        parity = check_parity(lib, data[BASE])

        def record(name, n=24, shift=0.37, u=0.075, axis=None):
            row = dict(name=name, **report(lib, data[name], n, shift, axis, u))
            rows.append(row)
            print(json.dumps(row, allow_nan=False), file=log, flush=True)
            return row

        def evaluate(name, axis):
            for r in rows:
                if r["name"] == name and r["axis"] == axis:
                    return r
            return record(name, axis=axis)

        coordinate_descent(evaluate)
        evaluate(BASE, "t")
        for name in data:
            evaluate(name, None)
        initial = summarize(rows, data, False)
        if full:
            for n, shift, u in holds():
                names = [BASE, initial["selected"]]
                if n == 40 or u == 0.075:
                    names.append("0.12_0.650")
                if (n, shift, u) == (40, 0.37, 0.075):
                    names.extend(
                        ["analytic_0.000", initial["analytic_selected"], "dtp", "dtm", "dzp", "dzm"]
                    )
                    for axis in ("z", "t"):
                        record(BASE, n, axis=axis)
                for name in dict.fromkeys(names):
                    record(name, n, shift, u)
        summary = summarize(rows, data, full)
    result = dict(
        scope="full" if full else "coarse",
        torch=torch.__version__,
        numpy=np.__version__,
        inputs=meta,
        parity=parity,
        summary=summary,
        runs=rows,
    )
    (out / "result.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(summary, indent=2, allow_nan=False))


if __name__ == "__main__":
    torch.set_num_threads(1)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--inputs", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--full", action="store_true")
    args = p.parse_args()
    run(args.inputs, args.out, args.full)
