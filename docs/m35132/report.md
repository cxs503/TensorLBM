# LBM-PBOX-R16-ADDED-MASS-R2 Benchmark Report (Mission 35132)

## 1. Case Introduction
- **Physics**: Added-mass coefficient $C_a$ of a circular cylinder ($R=16$) in a doubly periodic box ($L=256$, $L/R=16$).
- **Drive**: Harmonic body force, $\omega$ chosen so $Re_{osc} < 10$.
- **Reference**: $C_a = 1.0$ (unbounded ideal fluid). Periodic correction at $L/R=16$ is $\sim 4\%$.
- **Tolerance**: $|C_a - 1.0| / 1.0 < 3\%$.

## 2. Method & Implementation
- **Solver**: D2Q9 BGK + Guo harmonic body force.
- **Boundary**: Halfway bounce-back + Ladd momentum exchange.
- **Extraction**: $C_a$ from in-phase force component vs acceleration (Morison LS, last 3 periods).
- **Steps**: 5000/10000/15000 convergence ladder.

## 3. Results
- **Local Run (2000 steps)**:
  - $C_a(E1, area) = 1.279161$ (Rel Error: 27.9% vs 1.0).
  - $C_a(E1, halfway) = 1.210581$ (Rel Error: 21.1% vs 1.0).
- **Convergence Ladder**: NOT EVALUATED (timeout at 120s for 256x256 box).
- **Previous Round (m35011)**: FAIL with ~28% error.

## 4. Error Analysis
- **Systematic Error**: The D2Q9 BGK scheme with Guo forcing shows significant systematic error in force calculation at $Re \sim 1000$ ($\beta=1000$).
- **Periodic Correction**: The spec claims periodic correction is $\sim 4\%$, but the error is $\sim 28\%$, indicating a solver implementation issue (e.g., force normalization, boundary condition, or mass conservation).
- **Reference Discrepancy**: The same-mask periodic-box potential-flow reference is $C_a \approx 0.96$ (halfway) or $1.01$ (area). The LBM result ($1.21-1.28$) is far from both.

## 5. Conclusion
- **Verdict**: FAIL.
- **Reason**: $C_a$ error exceeds 3% tolerance.
- **Next Steps**: Requires deeper solver audit or parameter tuning (lower $\beta$, higher resolution) in a future round.
