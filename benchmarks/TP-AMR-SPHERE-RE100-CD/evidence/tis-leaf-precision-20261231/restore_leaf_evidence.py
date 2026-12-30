"""Recover the exact actual CPU reports/JSONL and gate inputs from the archive."""
import argparse
import base64
import gzip
import hashlib
import json
from pathlib import Path


def restore(source, destination):
    manifest=json.loads((source/"long-manifest.json").read_text())
    for case, item in manifest["cases"].items():
        raw=gzip.decompress(base64.b64decode((source/(case+".json.gz.b64")).read_text()))
        trace="".join(json.dumps(row,allow_nan=False)+"\n" for row in json.loads(raw)["history"]).encode()
        if hashlib.sha256(raw).hexdigest()!=item["report_sha256"] or hashlib.sha256(trace).hexdigest()!=item["trace_sha256"]:
            raise ValueError(f"{case} evidence hash mismatch")
        d=destination/case
        d.mkdir(parents=True,exist_ok=True)
        (d/"report.json").write_bytes(raw)
        (d/"history.jsonl").write_bytes(trace)
        (d/"source.json").write_text(json.dumps(manifest["source"],indent=2)+"\n")
        (d/"exit_code.txt").write_text(str(item["exit_code"])+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    restore(Path(__file__).parent,a.out)
