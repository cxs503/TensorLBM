"""Build an exploratory 2:1 planar initial state from a verified checkpoint."""
import argparse
import json
from pathlib import Path

import torch

from tensorlbm.cylinder_regrid import build_planar_cylinder_regrid


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--manifest", type=Path, required=True)
    args = p.parse_args()
    state = build_planar_cylinder_regrid(args.source)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(state, args.output)
    manifest = {key: val for key, val in state.items() if not torch.is_tensor(val)}
    args.manifest.write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
