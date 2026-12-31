"""Lossless raw FP64 force-history export and verification."""
import argparse
import base64
import gzip
import hashlib
import io
import json
from pathlib import Path

import torch

FIELDS = ("drag_force_history", "bfl_drag_history", "lift_force_history")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def export(checkpoint, output):
    raw = checkpoint.read_bytes()
    state = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
    count = state["step"] - state["configuration"]["warmup_steps"]
    tensors = {name:state[name] for name in FIELDS}
    if count < 0 or any(t.dtype != torch.float64 or t.shape != (count,)
                         or not bool(torch.isfinite(t).all()) for t in tensors.values()):
        raise ValueError("invalid checkpoint force history")
    output.mkdir(parents=True, exist_ok=True)
    manifest = {
        "source_checkpoint_sha256": digest(raw),
        "step": state["step"],
        "sample_count": count,
        "configuration": state["configuration"],
        "tensor_sha256": {name:digest(t.contiguous().numpy().tobytes()) for name,t in tensors.items()},
        "chunks": [],
    }
    # Each chunk has the original double values, not rounded coefficients.
    for start in range(0, count, 1000):
        stop=min(start+1000,count)
        blob=json.dumps({name:t[start:stop].tolist() for name,t in tensors.items()},
                        separators=(",",":"),allow_nan=False).encode()
        enc=base64.encodebytes(gzip.compress(blob,mtime=0))
        path=f"force-{start:05d}-{stop:05d}.json.gz.b64"
        (output/path).write_bytes(enc)
        manifest["chunks"].append({"path":path,"start":start,"stop":stop,
                                   "json_sha256":digest(blob),"base64_sha256":digest(enc)})
    (output/"manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")
    verify(output)


def verify(output):
    manifest=json.loads((output/"manifest.json").read_text())
    result={name:[] for name in FIELDS}
    cursor=0
    for part in manifest["chunks"]:
        enc=(output/part["path"]).read_bytes()
        assert digest(enc)==part["base64_sha256"]
        raw=gzip.decompress(base64.decodebytes(enc))
        assert digest(raw)==part["json_sha256"]
        rows=json.loads(raw)
        assert cursor==part["start"]
        for name in FIELDS:
            assert len(rows[name])==part["stop"]-part["start"]
            result[name].extend(rows[name])
        cursor=part["stop"]
    assert cursor==manifest["sample_count"]
    for name in FIELDS:
        tensor=torch.tensor(result[name],dtype=torch.float64)
        assert digest(tensor.numpy().tobytes())==manifest["tensor_sha256"][name]
    print(f"verified {cursor} samples per force channel")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint",type=Path)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    if a.checkpoint:
        export(a.checkpoint,a.out)
    else:
        verify(a.out)
