# m33589 preserved source backup

PR #3637 added `src/tensorlbm/multiphase.py.bak` beside the maintained
package module. The backup is byte-identical to the `multiphase.py` committed
by that PR, so it is not a second supported source entry point.

The original object is preserved without modification as
`original_multiphase.py.bak.txt`. The `.txt` suffix prevents accidental Python
collection or import. Maintained code continues to use
`src/tensorlbm/multiphase.py` only.

This placement does not change a numerical algorithm, acceptance threshold or
scientific verdict, and it does not claim a scientific replay.
