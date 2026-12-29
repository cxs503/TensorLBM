"""G-NN: train a GEMM-bound MLP surrogate "case params + downsampled density -> drag".

Input data (produced by the production forward path of the work plan):
  <data_dir>/feat_<tag>.npy    D^3 float32 downsampled final density (nn_data_prep.py)
  <fx_dir>/fx_<tag>.txt        "step fx fy fz" drag history (one row per logged step)
  <data_dir>/design.json       {tag: {eps, u_in, re, rho0, L, steps}}

Each (design point, logged step) is one sample:
  x = [eps, u_in, re, rho0, L, t/T, density flattened (D^3)]
  y = fx (drag at that step)
Train/validation/blind sets are isolated BY DESIGN POINT.  The MLP is
deliberately GEMM-bound: a 4096-wide hidden layer and full-batch training
steps.  Both FP32 and BF16 are trained; BF16 counts as effective utilisation
only if it is faster AND its holdout error is <= 1.1x the FP32 error.

Writes <out_dir>/nn_result.json and the FP32/BF16 weights (for the concurrent
run + blind test).  An opt-in bf16sme arm routes Linear products through the
SME BF16 micro-kernel while retaining bf16 parameters and activations.
"""

from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import torch


def load_dataset(data_dir: str, only_tags: set | None = None, fx_dir: str = ""):
    """Build (X, Y, tags, design) from the dumped design points.

    ``feat_<tag>.npy`` (one downsampled final density per design point) is the
    supported input; a legacy ``snaps_<tag>.npy`` (per-step snapshots) is still
    accepted so older artifacts keep working."""
    design = json.load(open(os.path.join(data_dir, "design.json")))
    fx_dir = fx_dir or data_dir
    xs, ys, tags = [], [], []
    for tag, meta in design.items():
        if only_tags is not None and tag not in only_tags:
            continue
        fxp = os.path.join(fx_dir, "fx_%s.txt" % tag)
        fp = os.path.join(data_dir, "feat_%s.npy" % tag)
        sp = os.path.join(data_dir, "snaps_%s.npy" % tag)
        if not os.path.exists(fxp):
            continue
        fx = {}
        for line in open(fxp):
            if line.startswith("#"):
                continue
            p = line.split()
            fx[int(p[0])] = float(p[1])
        T = max(1, int(meta.get("steps", 1)))
        head = [meta["eps"], meta["u_in"], meta["re"], meta["rho0"], meta["L"]]
        if os.path.exists(fp):
            feat = np.load(fp).astype(np.float32).reshape(-1).tolist()
            for step in sorted(fx):
                xs.append(head + [(step - 1) / max(1, T - 1)] + feat)
                ys.append(fx[step])
                tags.append(tag)
        elif os.path.exists(sp):
            snaps = np.load(sp)  # (n_steps, D, D, D)
            for i in range(snaps.shape[0]):
                step = i + 1
                if step not in fx:
                    continue
                xs.append(head + [i / max(1, T - 1)] + snaps[i].reshape(-1).tolist())
                ys.append(fx[step])
                tags.append(tag)
    X = np.asarray(xs, dtype=np.float32)
    Y = np.asarray(ys, dtype=np.float32)
    return X, Y, np.asarray(tags), design


def split_by_tag(tags: np.ndarray, design: dict):
    """train/val/blind isolated by design point (geometry)."""
    all_tags = list(design.keys())
    n = len(all_tags)
    n_blind = max(1, n // 5)
    n_val = max(1, n // 5)
    blind = set(all_tags[-n_blind:])
    val = (
        set(all_tags[-n_blind - n_val : -n_blind])
        if n > n_blind + n_val
        else set(all_tags[-n_blind - 1 : -n_blind])
    )
    train = [t for t in all_tags if t not in blind and t not in val]
    idx = {k: [] for k in ("train", "val", "blind")}
    for i, t in enumerate(tags):
        if t in blind:
            idx["blind"].append(i)
        elif t in val:
            idx["val"].append(i)
        else:
            idx["train"].append(i)
    return idx


class _SmeBf16Linear(torch.nn.Linear):
    """bf16 Linear whose matrix product uses the optional SME BF16 kernel."""

    def __init__(self, in_features: int, out_features: int) -> None:
        super().__init__(in_features, out_features)
        self.to(torch.bfloat16)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        from tensorlbm.kernels import sme_bf16_gemm

        out = sme_bf16_gemm.sme_bf16_mm(inputs, self.weight.t())
        if self.bias is not None:
            out = out + self.bias.to(torch.float32)
        return out.to(torch.bfloat16)


def make_mlp(in_dim: int, *, sme: bool = False) -> torch.nn.Module:
    linear = _SmeBf16Linear if sme else torch.nn.Linear
    return torch.nn.Sequential(
        linear(in_dim, 4096),
        torch.nn.ReLU(),
        linear(4096, 1024),
        torch.nn.ReLU(),
        linear(1024, 1),
    )


def train_one(
    dtype: torch.dtype,
    Xtr,
    Ytr,
    Xval,
    Yval,
    Xbl,
    Ybl,
    epochs: int,
    seed: int,
    init_weights: str = "",
    sme: bool = False,
    return_history: bool = False,
) -> dict:
    torch.manual_seed(seed)
    model = make_mlp(Xtr.shape[1], sme=sme).to(dtype=dtype)
    if init_weights:
        w = np.load(init_weights)
        model.load_state_dict({k: torch.as_tensor(w[k]) for k in w.files})
        print("NN init from %s" % os.path.basename(init_weights), flush=True)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    lossf = torch.nn.MSELoss()
    Xtr_t = torch.as_tensor(Xtr, dtype=dtype)
    Ytr_t = torch.as_tensor(Ytr, dtype=dtype).reshape(-1, 1)
    Xval_t = torch.as_tensor(Xval, dtype=dtype)
    Yval_t = torch.as_tensor(Yval, dtype=dtype).reshape(-1, 1)
    Xbl_t = torch.as_tensor(Xbl, dtype=dtype)
    Ybl_t = torch.as_tensor(Ybl, dtype=dtype).reshape(-1, 1)
    n = Xtr_t.shape[0]
    t0 = time.perf_counter()
    hist = []
    for ep in range(epochs):
        model.train()
        opt.zero_grad()
        pred = model(Xtr_t).reshape(-1)
        loss = lossf(pred, Ytr_t.reshape(-1))
        loss.backward()
        opt.step()
        with torch.no_grad():
            vloss = float(lossf(model(Xval_t).reshape(-1), Yval_t.reshape(-1)))
        hist.append((ep, float(loss), vloss))
    dt = time.perf_counter() - t0
    with torch.no_grad():
        val_err = float(torch.sqrt(lossf(model(Xval_t).reshape(-1), Yval_t.reshape(-1))))
        blind_err = float(torch.sqrt(lossf(model(Xbl_t).reshape(-1), Ybl_t.reshape(-1))))
    # save weights (fp32 copy for portability)
    result = {
        "dtype": str(dtype),
        "epochs": epochs,
        "train_s": round(dt, 3),
        "s_per_epoch": round(dt / max(1, epochs), 4),
        "val_rmse": val_err,
        "blind_rmse": blind_err,
        "final_train_loss": hist[-1][1],
        "final_val_loss": hist[-1][2],
        "n_train": int(n),
        "weights": {k: v.detach().float().cpu().numpy() for k, v in model.state_dict().items()},
    }
    if return_history:
        result["history"] = hist
    if sme:
        from tensorlbm.kernels import sme_bf16_gemm

        result["sme_kernel"] = sme_bf16_gemm.build_info()
    return result


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--threads", type=int, default=37)
    ap.add_argument("--dtype", default="both", choices=["fp32", "bf16", "bf16sme", "both"])
    ap.add_argument("--history", action="store_true", help="include per-epoch loss curves")
    ap.add_argument("--init-weights", default="", help="npz state_dict to continue training from")
    ap.add_argument(
        "--data-tags", default="", help="comma separated design-point tags (default: all)"
    )
    ap.add_argument("--fx-dir", default="", help="dir holding fx_<tag>.txt (default: data dir)")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    os.makedirs(a.out_dir, exist_ok=True)

    only = set(t for t in a.data_tags.split(",") if t) or None
    X, Y, tags, design = load_dataset(a.data_dir, only, a.fx_dir)
    idx = split_by_tag(tags, design)
    Xtr, Ytr = X[idx["train"]], Y[idx["train"]]
    Xval, Yval = X[idx["val"]], Y[idx["val"]]
    Xbl, Ybl = X[idx["blind"]], Y[idx["blind"]]
    print(
        "dataset X=%s Y=%s train=%d val=%d blind=%d in_dim=%d"
        % (X.shape, Y.shape, len(idx["train"]), len(idx["val"]), len(idx["blind"]), X.shape[1]),
        flush=True,
    )
    if len(idx["train"]) < 4096:
        print("WARN: train set < 4096 (batch will be the full train set)", flush=True)

    out = {
        "in_dim": int(X.shape[1]),
        "n_train": int(len(idx["train"])),
        "n_val": int(len(idx["val"])),
        "n_blind": int(len(idx["blind"])),
        "train_tags": sorted(set(tags[idx["train"]])),
        "val_tags": sorted(set(tags[idx["val"]])),
        "blind_tags": sorted(set(tags[idx["blind"]])),
        "threads": a.threads,
        "epochs": a.epochs,
    }
    dtypes = {
        "fp32": (torch.float32, "fp32"),
        "bf16": (torch.bfloat16, "bf16"),
        "bf16sme": (torch.bfloat16, "bf16sme"),
        "both": ((torch.float32, "fp32"), (torch.bfloat16, "bf16")),
    }[a.dtype]
    if a.dtype != "both":
        dtypes = (dtypes,)
    for dtype, name in dtypes:
        r = train_one(
            dtype,
            Xtr,
            Ytr,
            Xval,
            Yval,
            Xbl,
            Ybl,
            a.epochs,
            a.seed,
            a.init_weights,
            sme=(name == "bf16sme"),
            return_history=a.history,
        )
        w = r.pop("weights")
        np.savez(os.path.join(a.out_dir, "weights_%s.npz" % name), **w)
        out[name] = {k: v for k, v in r.items()}
        print(
            "NN %s: train_s=%.3f val_rmse=%.4e blind_rmse=%.4e"
            % (name, r["train_s"], r["val_rmse"], r["blind_rmse"]),
            flush=True,
        )

    # BF16 validity gate: faster AND holdout error <= 1.1x FP32 (only when both trained)
    if "fp32" in out and "bf16" in out:
        fp32, bf16 = out["fp32"], out["bf16"]
        faster = bf16["train_s"] < fp32["train_s"]
        err_ok = bf16["blind_rmse"] <= 1.1 * fp32["blind_rmse"]
        out["bf16_effective"] = bool(faster and err_ok)
        out["bf16_faster"] = bool(faster)
        out["bf16_err_ok"] = bool(err_ok)
        out["bf16_speedup"] = round(fp32["train_s"] / max(1e-9, bf16["train_s"]), 3)
        out["bf16_err_ratio"] = round(bf16["blind_rmse"] / max(1e-30, fp32["blind_rmse"]), 4)
    with open(os.path.join(a.out_dir, "nn_result.json"), "w") as fh:
        json.dump(out, fh, indent=1)
    if "bf16_effective" in out:
        print(
            "NN result: bf16_effective=%s faster=%s err_ok=%s speedup=%.3f err_ratio=%.4f"
            % (out["bf16_effective"], faster, err_ok, out["bf16_speedup"], out["bf16_err_ratio"]),
            flush=True,
        )
    else:
        print("NN result: single-dtype run (%s)" % a.dtype, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
