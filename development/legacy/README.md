# Historical TensorLBM checkout

The [frozen snapshot](TensorLBM/) is the complete former root `TensorLBM/`
directory. Its 631 files, modes and layout match the original Git tree
`f482f80c56e861d7a5c038d1b6647394edaa1ba2`. The [migration ledger](../../docs/architecture/migrations/legacy-checkout-relocation-2026-11-21.json)
and [SHA-256 manifest](TensorLBM.sha256) preserve provenance.
Run `sha256sum -c TensorLBM.sha256` from this directory to verify the contents.

The [installable solver](../../src/tensorlbm/) supplies the supported library.
Historical replay entry points below use their archived paths and load this
frozen version when their old interfaces are required.

| Replay | Existing entry point |
| --- | --- |
| Collision matrix | [local](../audit/m23039/run_all.py), [cluster](../audit/m23039/run_cluster.py) |
| Model matrix | [run_matrix.py](../verification/model-units/coverage/run_matrix.py) |
| Shan–Chen forcing | [run_xval.py](../verification/pluggable-scmp-forcing/run_xval.py) |
| Planar interface | [tl_arm.py](../verification/scmp-two-component-planar-interface/tl_arm.py) |

Run campaign commands from the project checkout root. Some original scripts
inside the snapshot contain their historical workspace paths. To reproduce
those exactly, use a Git worktree at the [pre-move revision](https://github.com/cxs503/TensorLBM/tree/8f61b90530e635888fccb56a4cd655b15fde7863)
and the recorded runtime. Historical results retain their original scope.
Future P482-N05 runs write under `outputs/p482_n05/`.
