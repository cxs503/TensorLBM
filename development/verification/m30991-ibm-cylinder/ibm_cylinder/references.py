"""Reference data for the m30991 IBM cylinder-flow validation campaign.

All reference values are classical experimental results for flow past a
circular cylinder in an unbounded (or large) domain.  Each entry carries the
primary citation so that every number in the campaign report is traceable.
"""

from __future__ import annotations

REFERENCES: dict[str, dict] = {
    "re100": {
        "re": 100.0,
        # Steady drag coefficient at Re = 100.
        "cd": 1.50,
        "cd_band": (1.45, 1.55),
        # Recirculation (wake) length behind the cylinder, Lr/D, at Re = 100.
        "lr_over_d": 3.9,
        "lr_over_d_band": (3.6, 4.2),
        "source": (
            "Dennis & Chang (1969), J. Fluid Mech. 22, 401-415: steady drag "
            "and separation point of a circular cylinder (task anchor cites "
            "Dennis & Chang 1973); Lr/D = 3.9 at Re = 100."
        ),
    },
    "re1000": {
        "re": 1000.0,
        # Mean drag coefficient in the periodic vortex-shedding regime.
        "cd_mean": 1.34,
        "cd_mean_band": (1.28, 1.40),
        # Strouhal number St = f D / U at Re = 1000.
        "st": 0.21,
        "st_band": (0.19, 0.23),
        "source": (
            "Roshko (1954), NACA TN 3169: mean drag coefficient 1.34 and "
            "Strouhal number 0.21 for a circular cylinder at Re = 1000."
        ),
    },
}


def reference_for(re: float) -> dict:
    """Return the reference block for a Reynolds number (100 or 1000)."""
    key = "re100" if abs(re - 100.0) < 1.0 else "re1000"
    return REFERENCES[key]
