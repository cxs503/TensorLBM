# X81 - period-2 force mode probe (exploratory)

Probe length 600 steps, warm-up 0, block 200 steps, resolved Reynolds number 2400, musker wall law, wall-model slip mode.
Rule: a variant is a candidate fix if it stays finite and its final 200-step period-2 amplitude is below 5% of the baseline final amplitude.

| variant | overrides | status | p2 first | p2 final | p2 max | final / baseline | mean first | mean last | candidate |
|---|---|---|---|---|---|---|---|---|---|
| baseline | {} | completed | 0.6028 | 0.1361 | 0.6787 | 1 | 0.05714 | 0.07364 | no |
| kernel_bgk | {"collision_kernel": "bgk"} | completed | 0.6438 | 0.3067 | 0.8904 | 2.25 | 0.05641 | 0.05841 | no |
| kernel_cumulant | {"collision_kernel": "cumulant"} | completed | 0.07211 | 0.001601 | 0.07211 | 0.0118 | 0.03575 | 0.03633 | yes |
| kernel_mrt | {"collision_kernel": "mrt"} | completed | 0.08125 | 0.002505 | 0.08125 | 0.0184 | 0.04298 | 0.04407 | yes |
| guo_off | {"guo_forcing": false} | crashed | n/a | n/a | n/a | n/a | n/a | n/a | no |
| solid_flatplate | {"solid_handling": "flatplate_where"} | completed | 0.7798 | 0.2531 | 0.9636 | 1.86 | -0.00905 | 0.01585 | no |

Candidates: kernel_cumulant, kernel_mrt.

This probe is exploratory: it was declared after the first ladder results were seen and cannot upgrade the ladder verdict.
