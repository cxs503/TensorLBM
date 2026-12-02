# Historical Körner free-surface CPU probe

[Runnable archived probe](verify_koerner2d_cpu.py) and [exact original script](verify_koerner2d_cpu.py.txt).
The only executable edit is checkout-relative source discovery. Use
`python development/verification/free-surface-koerner-history/verify_koerner2d_cpu.py --which dam --a 20 --steps 100`
from the checkout root with an installed numerical runtime.

This is a short path replay, not a new dam-break qualification. Its legacy
time convention and reference values are unchanged; see
[free-surface architecture gaps](../../../docs/free_surface_architecture_gaps.md)
for the corrected convention and the current case's retained pending status.
