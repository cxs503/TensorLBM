"""Restore archived, byte-identical local CPU reports and traces for gate evaluation."""
import argparse
import base64
import gzip
import hashlib
import json
from pathlib import Path


def restore(source, destination):
    manifest = json.loads((source / "depth8-raw-manifest.json").read_text())
    for case, identity in manifest["cases"].items():
        report = gzip.decompress(base64.b64decode((source / (case + ".json.gz.b64")).read_text()))
        history = json.loads(report)["history"]
        trace = "".join(json.dumps(row, allow_nan=False) + "\n" for row in history).encode()
        if hashlib.sha256(report).hexdigest() != identity["report_sha256"]:
            raise ValueError(f"{case}: report hash mismatch")
        if hashlib.sha256(trace).hexdigest() != identity["trace_sha256"]:
            raise ValueError(f"{case}: trace hash mismatch")
        folder = destination / case
        folder.mkdir(parents=True, exist_ok=True)
        (folder / (case + ".json")).write_bytes(report)
        (folder / (case + ".jsonl")).write_bytes(trace)
        (folder / "commit.txt").write_text(manifest["execution_commit"] + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    restore(Path(__file__).parent, args.out)
