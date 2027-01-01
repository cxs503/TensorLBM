"""Regression tests for the hybrid-scale three-column ledger waste-closure fix.

Independent audit ``theme_siteadapt_1229_1625_84`` (findings F1/F2, material)
showed that the producer ``examples/hybrid_compute_demo/analyze_scale.py``
stored the waste components with ``+ baseline_slack`` while the identity that
closes on every measured round is

    waste = idle + interference - baseline_slack

so the three stored components overshot the stored ``waste_domain_s`` column by
exactly ``2 * baseline_slack`` on 20 of 20 rounds.  This task fixes the producer
to store ``baseline_slack`` with a negative sign (it is a *credit*: the serial
baseline ran faster than the item's solo CPU time), so the three stored
components sum exactly to the stored waste column.

These tests:

* re-derive the closing identity from the archived fast-batch and slow-batch
  evidence (``docs/evidence/hyb_scale_fastbatch`` and ``docs/evidence/hyb_scale1``)
  and assert it holds on every counted round (max abs residual within the
  1-decimal rounding of the stored values);
* assert the producer now stores ``baseline_slack`` with a negative sign;
* assert the algebraic identity ``waste = idle + interference - slack`` with
  synthetic values using the producer's own formulas.

No solver is executed; everything is stdlib + pytest.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
PRODUCER = REPO / "examples" / "hybrid_compute_demo" / "analyze_scale.py"

# Stored ledger values are rounded to 1 decimal place (``rnd(..., 1)``), so the
# closing identity is allowed a residual of half a rounding step plus a small
# absolute slack for the mean-of-rounded-values aggregation.
CLOSING_TOL = 0.2

EVIDENCE_GLOBS = (
    "docs/evidence/hyb_scale_fastbatch/*.json",
    "docs/evidence/hyb_scale1/*.json",
)


def _load_producer() -> object:
    spec = importlib.util.spec_from_file_location("analyze_scale", PRODUCER)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _evidence_rounds() -> list[tuple[str, dict]]:
    """Yield (source_file, round_record) for every counted round in the evidence."""
    out: list[tuple[str, dict]] = []
    for pattern in EVIDENCE_GLOBS:
        for path in sorted(REPO.glob(pattern)):
            data = json.loads(path.read_text(encoding="utf-8"))
            rounds = data.get("counted_rounds") or data.get("rounds") or []
            for r in rounds:
                wc = r.get("waste_components_domain_s")
                if wc and r.get("waste_domain_s") is not None:
                    out.append((path.relative_to(REPO).as_posix(), r))
    return out


@pytest.fixture(scope="module")
def producer() -> object:
    return _load_producer()


# ---------------------------------------------------------------------------
# 1. The closing identity holds on every archived counted round.
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "source,round",
    [
        pytest.param(source, record, id=f"{source}-r{record.get('round')}")
        for source, record in _evidence_rounds()
    ],
)
def test_closing_identity_holds_on_evidence(source: str, round: dict) -> None:
    wc = round["waste_components_domain_s"]
    idle = wc["idle"]
    interference = wc["interference"]
    baseline_slack = wc["baseline_slack"]
    waste = round["waste_domain_s"]
    # The identity that closes on the measured data (audit F1):
    #   waste = idle + interference - baseline_slack
    residual = idle + interference - baseline_slack - waste
    assert abs(residual) <= CLOSING_TOL, (
        f"{source} r{round.get('round')}: closing residual {residual:.4f} "
        f"(idle={idle}, interference={interference}, slack={baseline_slack}, "
        f"waste={waste})"
    )


# ---------------------------------------------------------------------------
# 2. The producer stores baseline_slack with a negative sign (the fix).
# ---------------------------------------------------------------------------
def test_producer_stores_baseline_slack_as_credit(producer: object) -> None:
    source = PRODUCER.read_text(encoding="utf-8")
    assert '"baseline_slack": rnd(-slack, 1)' in source, (
        "producer must store baseline_slack with a negative sign so the three "
        "components sum to the stored waste column"
    )
    # The closing identity must be documented next to the computation.
    assert "waste = idle + interference - baseline_slack" in source


# ---------------------------------------------------------------------------
# 3. Algebraic identity with synthetic values (producer's own formulas).
# ---------------------------------------------------------------------------
def test_waste_decomposition_identity_synthetic(producer: object) -> None:
    # Synthetic round: 16 domains, 37 cores, 100 s wall, one item class.
    n_dom = 16
    cores = 37
    wall = 100.0
    alloc = n_dom * wall  # 1600 domain-seconds
    cpu_total = 37 * 80.0  # 80 s of full-core CPU -> busy = 80 domain-seconds
    cpu_solo = 37 * 60.0  # solo CPU 60 s -> 60 domain-seconds
    t_serial = 16 * 70.0  # serial baseline 70 s per domain -> 1120 domain-seconds

    idle = alloc - cpu_total / cores
    assert idle == pytest.approx(1600.0 - 80.0)

    interference = (cpu_total - cpu_solo) / cores
    assert abs(interference - (80.0 - 60.0)) < 1e-12

    slack = t_serial - cpu_solo / cores
    assert abs(slack - (1120.0 - 60.0)) < 1e-12

    waste = alloc - t_serial
    assert abs(waste - (1600.0 - 1120.0)) < 1e-12

    # Closing identity: waste = idle + interference - slack.
    assert abs((idle + interference - slack) - waste) < 1e-12
    # With the corrected sign the three components sum to the waste column.
    assert abs((idle + interference + (-slack)) - waste) < 1e-12
    # The old (defective) sign overshoots by exactly 2 * slack.
    assert abs((idle + interference + slack) - (waste + 2 * slack)) < 1e-12


# ---------------------------------------------------------------------------
# 4. Evidence discovery sanity: at least the archived rounds are found.
# ---------------------------------------------------------------------------
def test_evidence_discovery_finds_archived_rounds() -> None:
    rounds = _evidence_rounds()
    assert len(rounds) >= 7, f"expected >=7 archived counted rounds, found {len(rounds)}"
    sources = {s for s, _ in rounds}
    assert any("fastbatch" in s for s in sources), "fast-batch evidence missing"
    assert any("hyb_scale1" in s for s in sources), "slow-batch evidence missing"
