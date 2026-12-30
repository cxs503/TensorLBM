# TIS reflection-aware collision rounding experiment

## Observed independent CPU evidence (not production CI)

Reproduces the earlier independent periodic D3Q19 10^3, tau=0.7, 64-step
CPU diagnostic in #4322, using binary64 BGK evaluation, binary32 stored
populations and real periodic streaming. The lexicographic four-moment
candidate exactly reproduced the previous accepted-cell count and drift.
Four policy variants were executed, with direction reflection tests at
steps 1, 12, 32 and 64 (three axes, 1000 cells: 12,000 comparisons per
policy). Reflection permutes the same original and same computed ideal,
isolating the rounding operator rather than BGK reduction order.

| Policy | Maximum mass drift | Maximum momentum drift | Mirror mismatch | Transverse drift maxima (y,z) |
|---|---:|---:|---:|---|
| nearest | 3.345310688e-6 | 2.376735210e-6 | 0/12000 | 0,0 |
| first optimal pair | 2.240762115e-6 | 1.788139343e-7 | 357/12000 | 1.434236765e-7,1.061707735e-7 |
| unique optimum only | 6.549060345e-6 | 7.823109627e-7 | 0/12000 | 0,0 |
| consensus | 2.380460501e-6 | 5.252659321e-7 | 0/12000 | 0,0 |

The consensus result is a tradeoff: relative to nearest, 28.84% less
mass drift and 77.90% less max momentum drift. It is less effective than
the non-equivariant first-optimal policy on those aggregate metrics,
but eliminates sampled reflection mismatch and transverse global drift.
Unique-only is rejected as a proposed candidate because mass trajectory
drift is worse than nearest. This is independent JavaScript diagnostic
evidence, not TensorLBM/PyTorch evidence or AMR certification.

The policy computes the same feasible set and minimum L1 score as the
prior experimental kernel. Intersect the directions in all equally optimal
pairs, ignoring the dummy direction. Apply the intersection only if the
real stored result passes the original no-worsening and strict-decrease
criteria; otherwise retain nearest. A common singleton may be used.
Do not choose a direction by its enumeration index when tied.
The native and original experimental policies are unchanged. The exact
same-input transformation property correlates to, but does not prove,
whole-trajectory symmetry, because collision evaluation and AMR may
introduce other sources of asymmetry.

The actual CPU workflow tests real BGK inputs, direction reflections and
axis swaps on the computed ideal, compares 64-step uniform and four-step
four-interface periodic trajectories, reports each Cartesian component,
and withholds the consensus gate on regression or missing evidence.
Higher-level geometry validation is still withheld. No local PyTorch
execution was available, and no production result is claimed.

Raw independent measured data:

```json
[
  {
    "policy": "nearest",
    "steps": 64,
    "initial": [
      1000.0000008493662,
      29.999999806284904,
      0,
      0
    ],
    "maxDrift": [
      0.000003345310688018799,
      0.000002376735210418701,
      0,
      0
    ],
    "prefixes": {
      "12": [
        0.000003345310688018799,
        5.811452865600586e-7,
        0,
        0
      ],
      "32": [
        0.000003345310688018799,
        0.000002127140760421753,
        0,
        0
      ],
      "64": [
        0.000003345310688018799,
        0.000002376735210418701,
        0,
        0
      ]
    },
    "accepted": 0,
    "tied": 0,
    "localL1Nearest": 0,
    "localL1Stored": 0,
    "minimumPopulation": 0.022829538211226463,
    "reflectedCases": 12000,
    "reflectedMismatch": 0,
    "reflectedByAxis": [
      0,
      0,
      0
    ],
    "seconds": 1.5
  },
  {
    "policy": "lex",
    "steps": 64,
    "initial": [
      1000.0000008493662,
      29.999999806284904,
      0,
      0
    ],
    "maxDrift": [
      0.0000022407621145248413,
      1.7881393432617188e-7,
      1.434236764907837e-7,
      1.0617077350616455e-7
    ],
    "prefixes": {
      "12": [
        0.0000012498348951339722,
        1.7881393432617188e-7,
        2.0489096641540527e-8,
        7.450580596923828e-8
      ],
      "32": [
        0.0000014994293451309204,
        1.7881393432617188e-7,
        1.1175870895385742e-7,
        7.450580596923828e-8
      ],
      "64": [
        0.0000022407621145248413,
        1.7881393432617188e-7,
        1.434236764907837e-7,
        1.0617077350616455e-7
      ]
    },
    "accepted": 62421,
    "tied": 27012,
    "localL1Nearest": 0.0008140001446008682,
    "localL1Stored": 0.00025417283177375793,
    "minimumPopulation": 0.022829536348581314,
    "reflectedCases": 12000,
    "reflectedMismatch": 357,
    "reflectedByAxis": [
      210,
      98,
      49
    ],
    "seconds": 7.897
  },
  {
    "policy": "unique",
    "steps": 64,
    "initial": [
      1000.0000008493662,
      29.999999806284904,
      0,
      0
    ],
    "maxDrift": [
      0.000006549060344696045,
      7.82310962677002e-7,
      0,
      0
    ],
    "prefixes": {
      "12": [
        0.0000038370490074157715,
        5.997717380523682e-7,
        0,
        0
      ],
      "32": [
        0.000004250556230545044,
        5.997717380523682e-7,
        0,
        0
      ],
      "64": [
        0.000006549060344696045,
        7.82310962677002e-7,
        0,
        0
      ]
    },
    "accepted": 33828,
    "tied": 28386,
    "localL1Nearest": 0.0008042044937610626,
    "localL1Stored": 0.00046790391206741333,
    "minimumPopulation": 0.022829538211226463,
    "reflectedCases": 12000,
    "reflectedMismatch": 0,
    "reflectedByAxis": [
      0,
      0,
      0
    ],
    "seconds": 7.987
  },
  {
    "policy": "consensus",
    "steps": 64,
    "initial": [
      1000.0000008493662,
      29.999999806284904,
      0,
      0
    ],
    "maxDrift": [
      0.000002380460500717163,
      5.252659320831299e-7,
      0,
      0
    ],
    "prefixes": {
      "12": [
        0.0000017993152141571045,
        3.8743019104003906e-7,
        0,
        0
      ],
      "32": [
        0.0000020563602447509766,
        4.880130290985107e-7,
        0,
        0
      ],
      "64": [
        0.000002380460500717163,
        5.252659320831299e-7,
        0,
        0
      ]
    },
    "accepted": 36154,
    "tied": 28388,
    "localL1Nearest": 0.0007990226149559021,
    "localL1Stored": 0.000447787344455719,
    "minimumPopulation": 0.022829538211226463,
    "reflectedCases": 12000,
    "reflectedMismatch": 0,
    "reflectedByAxis": [
      0,
      0,
      0
    ],
    "seconds": 7.934
  }
]
```
