"""Recompute Cp(x/c) from a saved state, with switchable probe definitions.

Usage:  python3 reprobe.py <run-dir> [--smooth 0|1|2] [--offs 0.06 0.12]
Writes cp.npz (fields x, upper, lower, upper_mean, ...) and prints summary.
"""
import argparse, json, os
import numpy as np
from scipy import ndimage
from ml_airfoil import make_airfoil

CS2 = 1.0 / 3.0


class Probe:
    def __init__(self, path, ref="mean"):
        d = np.load(os.path.join(path, "state.npz"))
        self.d = d
        self.chord = float(d["chord"])
        self.u_ref = float(d["u_ref"]); self.p_ref = float(d["p_ref"])
        self.nu = float(d["nu"])
        self.levels = []
        k = 0
        while f"rho_{k}" in d.files:
            self.levels.append(dict(rho=d[f"rho_{k}"], solid=d[f"solid_{k}"],
                                    dx=float(d[f"dx_{k}"]),
                                    origin=d[f"origin_{k}"]))
            k += 1
        for L in self.levels:                       # fill solid by nearest fluid
            if L["solid"].any():
                idx = ndimage.distance_transform_edt(L["solid"], return_indices=True)[1]
                L["rho"] = L["rho"][idx[0], idx[1]]
        self.p_strip = float(self.p_ref)
        if ref == "mean":
            # pressure is defined up to a constant in a closed domain; using the
            # domain mean makes Cp comparable across resolutions (at Ma ~ 0.2 a
            # 0.4% density offset alone moves Cp by 0.2)
            L0 = self.levels[0]
            self.p_ref = CS2 * float(L0["rho"][~L0["solid"]].mean())
        self.surface = make_airfoil(self.chord, float(d["alpha"]),
                                    float(d["x_le"]), float(d["y_c"]))[1]

    def rho(self, xs, ys):
        xs = np.atleast_1d(np.asarray(xs, float)); ys = np.atleast_1d(np.asarray(ys, float))
        out = np.zeros(xs.shape)
        for L in self.levels:
            n = L["solid"].shape[0] - 2
            if L["dx"] != 1.0 or L["origin"][0] or L["origin"][1]:
                lo_x, lo_y = L["origin"][0] + L["dx"], L["origin"][1] + L["dx"]
                m = ((xs >= lo_x) & (xs <= lo_x + n * L["dx"])
                     & (ys >= lo_y) & (ys <= lo_y + n * L["dx"]))
                if not m.any():
                    continue
            else:
                m = np.ones(xs.shape, bool)
            i = np.clip((ys[m] - L["origin"][1]) / L["dx"] - 0.5, 0, L["rho"].shape[0] - 1.001)
            j = np.clip((xs[m] - L["origin"][0]) / L["dx"] - 0.5, 0, L["rho"].shape[1] - 1.001)
            out[m] = ndimage.map_coordinates(L["rho"], [i, j], order=1, mode="nearest")
        return out

    def cp(self, ns=160, d1=0.06, d2=0.12):
        xc = 0.9 * (1.0 - np.cos(np.pi * np.linspace(0, 1, ns))) / 2.0
        q = 0.5 * 1.0 * self.u_ref ** 2
        out = {"x": xc}
        h1, h2 = d1 * self.chord, d2 * self.chord
        for side in ("upper", "lower"):
            wx, wy, nx_, ny_ = self.surface(xc)[side]
            c1 = (CS2 * self.rho(wx + h1 * nx_, wy + h1 * ny_) - self.p_ref) / q
            c2 = (CS2 * self.rho(wx + h2 * nx_, wy + h2 * ny_) - self.p_ref) / q
            out[side] = (h2 * c1 - h1 * c2) / (h2 - h1)
        return out


def smooth(y, k):
    if k <= 1:
        return y
    ker = np.ones(k) / k
    pad = k // 2
    return np.convolve(np.pad(y, pad, mode="edge"), ker, mode="valid")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--smooth", type=int, default=1)
    ap.add_argument("--ref", choices=("mean", "strip"), default="mean")
    ap.add_argument("--offs", nargs=2, type=float, default=(0.06, 0.12))
    a = ap.parse_args()
    P = Probe(a.run, ref=a.ref)
    cp = P.cp(d1=a.offs[0], d2=a.offs[1])
    for side in ("upper", "lower"):
        cp[side] = smooth(cp[side], a.smooth)
    np.savez(os.path.join(a.run, "cp.npz"), **cp)
    k = (cp["x"] > 0.05) & (cp["x"] < 0.80)
    print(json.dumps({"run": a.run, "mean_upper": float(np.nanmean(cp["upper"][k])),
                      "mean_lower": float(np.nanmean(cp["lower"][k])),
                      "p_ref_used": P.p_ref, "p_ref_strip": P.p_strip,
                      "min_upper": float(np.nanmin(cp["upper"][(cp["x"] > 0.02)
                                                            & (cp["x"] < 0.5)]))},
                     indent=1))
