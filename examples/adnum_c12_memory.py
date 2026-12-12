"""Independent-process CPU RSS probe (small warmup, one target call)."""

from __future__ import annotations

import json
import resource
import subprocess
import sys
from pathlib import Path


def probe(n, mode):
    import torch

    from tensorlbm.stability import von_neumann as vn
    from tensorlbm.stability.collision_linearization import collision_jacobian_batch

    torch.set_num_threads(1)
    op = torch.tensor(vn.Collision("bgk", 0.8).operator_matrix(), dtype=torch.float64)
    f = torch.tensor(vn.W, dtype=op.dtype).repeat(n, 1)
    for _ in range(3):
        collision_jacobian_batch(f[:32], op, backend=mode)
    before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    out = collision_jacobian_batch(f, op, backend=mode)
    after = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return dict(
        cells=n,
        mode=mode,
        baseline_kib=before,
        peak_kib=after,
        delta_kib=after - before,
        output_bytes=out.numel() * out.element_size(),
    )


if __name__ == "__main__":
    if len(sys.argv) == 3:
        print(json.dumps(probe(int(sys.argv[1]), sys.argv[2])))
    else:
        rows = []
        for n in (4096, 32768):
            for mode in ("analytic", "finite_difference", "ad"):
                row = json.loads(
                    subprocess.check_output([sys.executable, __file__, str(n), mode], text=True)
                )
                rows.append(row)
                print(row, flush=True)
        Path("c12_memory.json").write_text(json.dumps(rows, indent=2) + "\n")
