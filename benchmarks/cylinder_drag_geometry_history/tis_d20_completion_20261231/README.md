# D20 completed, physical gate rejected (2026-12-31)

Real CPU continuation of original sparse-stationary cylinder trajectory: 400x400x1, diameter 20, Re=100, U=.08, tau=.548; 20000 total steps, 4000 warmup, 16000 samples. A grid-transfer initial state is explicitly recorded; no claim of independent cold-start reproduction. Original force observer retained. Checkpoint audit and archival replay independently recompute metrics, not independent numerical solver. Three FP64 force channels archived losslessly, all 10 previously published chunks byte-identical.

Cd=1.4387264012930245 (6.57233% reference error), St=.17290582098203117 (5.43038% error), 11.06597 cycles, drag block spread .20943%, dual observer discrepancy .00000539%. 8/10 audit gates passed; drag and St gates false. No AMR or SUBOFF promotion.

## Local wall traction sensitivity
Same four original adjacent replay pairs, force prefixes bitwise identical to final checkpoint. Predetermined degree 2/3 x support 4/5/6; report all combinations. Degree 2 at support six closes total integrated drag within .520–.574%, degree 3 same support worsens to 5.364–5.424%. The wide fit integrates away local errors; it is not pointwise wall traction accuracy or a solver correction. Degree 3 remains diagnostic, not default. No fitting to benchmark Cd.

## Same-D lateral sensitivity
New warm start preserves 128000 old interior cells bit-for-bit, blends old lateral sponge only, doubles lateral width 400 to 800 at constant diameter, tau, streamwise length and all other configuration. Fresh statistics. Source final checkpoint hash in manifest. CPU run started; no domain-convergence result or physical gate claimed until all 20000 steps and independent audit. The CPU checkpoint remains in execution workspace, not embedded in git.
