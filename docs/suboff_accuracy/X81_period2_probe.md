# X81 - period-2 force mode probe (exploratory)

Probe length 2000 steps, warm-up 0, block 200 steps, resolved Reynolds number 2400, musker wall law, wall-model slip mode.
Rule: a variant is a candidate fix if it stays finite and its final 200-step period-2 amplitude is below 5% of the baseline final amplitude.

| variant | overrides | status | p2 first | p2 final | p2 max | final / baseline | mean first | mean last | candidate |
|---|---|---|---|---|---|---|---|---|---|
| baseline | {} | crashed | n/a | n/a | n/a | n/a | n/a | n/a | no |
| sponge16 | {"sponge_width": 16} | completed | 0.589 | 1.627 | 5.674 | n/a | 0.08505 | 0.08636 | no |
| kernel_bgk | {"collision_kernel": "bgk"} | crashed | n/a | n/a | n/a | n/a | n/a | n/a | no |
| kernel_cumulant | {"collision_kernel": "cumulant"} | crashed | n/a | n/a | n/a | n/a | n/a | n/a | no |
| kernel_mrt | {"collision_kernel": "mrt"} | crashed | n/a | n/a | n/a | n/a | n/a | n/a | no |
| guo_off | {"guo_forcing": false} | crashed | n/a | n/a | n/a | n/a | n/a | n/a | no |
| positivity_off | {"positivity_limiter": false} | diverged at step 835 | 0.6028 | 0.4174 | 0.6787 | n/a | 0.05714 | 0.2707 | no |
| solid_flatplate | {"solid_handling": "flatplate_where"} | crashed | n/a | n/a | n/a | n/a | n/a | n/a | no |

Candidates: none.

This probe is exploratory: it was declared after the first ladder results were seen and cannot upgrade the ladder verdict.
