"""DFG periodic diagnostics with strict intervals and separate fixed-plan tangents."""

import json
from pathlib import Path

import numpy as np

BANDS = ((3.22, 3.24), (0.99, 1.01), (0.295, 0.305))


def window(samples):
    """Use last 40 convective units sampled every 0.025 D/U."""
    y = samples[:, 2]
    crossings = np.flatnonzero((y[:-1] <= 0) & (y[1:] > 0))
    if len(crossings) < 6:
        raise ValueError("too few periods")
    ts = (crossings - y[crossings] / (y[crossings + 1] - y[crossings])) * 0.025
    gaps = np.diff(ts)
    signal = (y - y.mean()) * np.hanning(len(y))
    amp = np.abs(np.fft.rfft(signal, n=32768))
    peak = int(np.argmax(amp[1:])) + 1
    fft = peak / (32768 * 0.025)
    st = 1 / float(gaps.mean())
    return dict(
        cd=float(samples[:, 1].max()),
        cl=float(y.max()),
        st=st,
        fft=fft,
        periods=len(gaps),
        period_cv=float(gaps.std() / gaps.mean()),
        mean_drag=float(samples[:, 1].mean()),
    )


def read(path):
    r = json.loads(path.with_suffix(".json").read_text())
    data = np.loadtxt(path, delimiter=",", skiprows=1, ndmin=2)
    n = int(r["args"][0])
    if r["args"][1:5] != [".05", "100", "110", str(n // 2)] or not np.isfinite(data).all():
        raise ValueError("run definition")
    if not np.array_equal(data[:, 0], np.arange(1, len(data) + 1) * (n // 2)):
        raise ValueError("missing force samples")
    result = dict(diameter=n, samples=len(data), exit=r["exit"], complete=r["exit"] == 0)
    if r["exit"] == 3 and len(data) < 4400:
        return dict(**result, status="STATE_GUARD")
    if r["exit"] or len(data) != 4400:
        raise ValueError("incomplete input")
    a, b = window(data[-3200:-1600]), window(data[-1600:])
    passed = [low <= b[key] <= high for key, (low, high) in zip(("cd", "cl", "st"), BANDS)]
    return dict(
        **result, earlier=a, final=b, band_pass=passed, status="IN_BANDS" if all(passed) else "MISS"
    )


def objectives(a):
    return np.array([a[:, 1].mean(), np.sqrt(np.mean(a[:, 2] ** 2))])


def derivatives(folder):
    rows = []
    for name, re in (("dual", 100.0), ("minus", 99.99), ("plus", 100.01)):
        r = json.loads((folder / (name + ".json")).read_text())
        a = np.loadtxt(folder / (name + ".csv"), delimiter=",", skiprows=1)
        if (
            r["exit"] != 0
            or list(map(float, r["args"])) != [20.0, 0.05, re, 110.0, 50.0, 30.0]
            or not np.isfinite(a).all()
            or not np.array_equal(a[:, 0], 50 * np.arange(1, 881))
        ):
            raise ValueError("incomplete tangent")
        rows.append(a[-320:])
    dual, minus, plus = rows
    fd = (objectives(plus) - objectives(minus)) / 0.02
    base = objectives(dual)
    ad = np.array([dual[:, 4].mean(), np.mean(dual[:, 2] * dual[:, 5]) / base[1]])
    rel = np.abs(ad - fd) / np.maximum(1.0e-12, np.abs(fd))
    return dict(
        base=base.tolist(),
        ad=ad.tolist(),
        fd=fd.tolist(),
        relative=rel.tolist(),
        within_one_percent=(rel < 0.01).tolist(),
    )


def report(root):
    return dict(
        primary=[read(root / "cylinder" / f"d{d}.csv") for d in (10, 20, 30)],
        longer_ramp=[read(root / "ramp" / f"d{d}.csv") for d in (10, 20)],
        derivatives=derivatives(root / "tangent"),
    )


if __name__ == "__main__":
    import sys

    print(json.dumps(report(Path(sys.argv[1])), indent=2, allow_nan=False))
