"""AG-04 nested shell AMR contract tests (TP-AMR-SPHERE-RE100-CD).

Covers the three contract-class criteria of the spec: (1) the fail-closed
contract refuses to certify a frontend whose coupling metadata is withheld;
(2) every refinement interface carries at least one conservation check;
(3) on a small case the segmented checkpoint/resume twin is bit-identical to
the uninterrupted run.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import pytest
import torch

from tensorlbm.amr_capability_contract import (
    require_nested_shell_capability,
)
from tensorlbm.amr_shell_contract import (
    WITHHELD_SHELL_METADATA_NOT_EMITTED,
    WITHHELD_SHELL_NO_INTERFACE_CONSERVATION_EVIDENCE,
    ShellAMRConservationLedger,
    ShellAMRRunEvidence,
    ShellAMRWithheldError,
    certify_shell_amr,
    emit_shell_amr_metadata,
)
from tensorlbm.amr_shell_workload import (
    ShellWorkload,
    ShellWorkloadParams,
)


def _full_metadata() -> dict[str, object]:
    return emit_shell_amr_metadata(
        subcycling="ratio-2 finest substeps",
        ratio=2,
        exchange_scheme="reflux-corrected 2:1 nested block exchange",
        geometry_remesh_provenance="static body-fitted shell plan",
        flux_inventory_ledger="per-interface PopulationRefluxLedger",
        refinement_decision_evidence="L1/L2/L3 shell margins",
    )


def _probe_ledger() -> ShellAMRConservationLedger:
    """Positive-control ledger: one passing check per interface (all zeros)."""
    ledger = ShellAMRConservationLedger(3)
    for i in range(3):
        ledger.record_from_reflux_ledger(
            i,
            1,
            type(
                "Ledger",
                (),
                {
                    "replacement_mismatch": torch.zeros(19, dtype=torch.float64),
                    "residual": torch.zeros(19, dtype=torch.float64),
                },
            )(),
        )
    return ledger


def _bundle(
    meta: dict[str, object],
    cons: ShellAMRConservationLedger,
    bit: bool | None,
) -> ShellAMRRunEvidence:
    return ShellAMRRunEvidence(
        metadata=meta,
        conservation=cons,
        checkpoint_bit_identical=bit,
        cd=1.0917310910948732,
        state_hash="probe",
    )


def test_withheld_metadata_is_refused_fail_closed() -> None:
    """Withholding any coupling-metadata field must refuse certification."""
    metadata = _full_metadata()
    ledger = _probe_ledger()

    for key in (
        "subcycling",
        "ratio",
        "exchange_scheme",
        "geometry_remesh_provenance",
        "flux_inventory_ledger",
        "refinement_decision_evidence",
    ):
        withheld = dict(metadata)
        withheld[key] = None
        with pytest.raises(
            ShellAMRWithheldError,
            match=WITHHELD_SHELL_METADATA_NOT_EMITTED,
        ):
            certify_shell_amr(_bundle(withheld, ledger, True))

    # The capability-contract delegation is equally fail-closed.
    withheld = dict(metadata)
    withheld["flux_inventory_ledger"] = None
    with pytest.raises(ShellAMRWithheldError):
        require_nested_shell_capability(_bundle(withheld, ledger, True))


def test_interface_without_conservation_check_is_refused() -> None:
    """An interface with zero conservation checks must refuse certification."""
    metadata = _full_metadata()
    empty_ledger = ShellAMRConservationLedger(3)
    with pytest.raises(
        ShellAMRWithheldError,
        match=WITHHELD_SHELL_NO_INTERFACE_CONSERVATION_EVIDENCE,
    ):
        certify_shell_amr(_bundle(metadata, empty_ledger, True))


def test_positive_control_certifies_full_evidence() -> None:
    """Full runtime evidence (metadata + checks + bit-identity) certifies."""
    metadata = _full_metadata()
    ledger = _probe_ledger()
    cert = certify_shell_amr(_bundle(metadata, ledger, True))
    assert cert.status == "CERTIFIED"
    assert cert.min_checks_per_interface >= 1
    assert cert.checks_per_interface == (1, 1, 1)


def _small_params() -> ShellWorkloadParams:
    return ShellWorkloadParams(
        nx=32,
        ny=24,
        nz=24,
        radius=2.0,
        steps=20,
        warmup_steps=5,
        ramp_steps=3,
        shell_margin=4,
        wake_cells=10,
        l2_margin=2,
        wall_margin=1,
        cv_margin=2,
        sponge_width=4,
        sponge_strength=0.2,
    )


def test_every_interface_records_conservation_check() -> None:
    """A real (small) run records >= 1 check on each of the 3 interfaces."""
    params = _small_params()
    w = ShellWorkload(params, torch.device("cpu"))
    ledger = ShellAMRConservationLedger(3)
    w.run(0, params.steps, conservation=ledger)
    assert ledger.counts() == [params.steps, params.steps, params.steps]
    assert ledger.min_checks_per_interface() >= 1


def test_checkpoint_resume_bit_identical_small() -> None:
    """Small-case segmented twin is bit-identical to the uninterrupted run."""
    params = _small_params()
    device = torch.device("cpu")
    split = params.steps // 2

    # Uninterrupted reference.
    ref = ShellWorkload(params, device)
    ref.run(0, params.steps)
    ref_hash = ref.state_hash()
    ref_force = [float(v) for v in ref.force_samples]

    # Segmented twin.
    with tempfile.TemporaryDirectory(prefix="tp_amr_twin_") as tmp:
        ckpt = Path(tmp) / "twin.ckpt"
        seg1 = ShellWorkload(params, device)
        seg1.run(
            0,
            split,
            checkpoint_path=str(ckpt),
            checkpoint_interval=split,
        )
        seg2 = ShellWorkload(params, device)
        start = seg2.resume(str(ckpt))
        assert start == split
        seg2.run(split, params.steps)

    assert seg2.state_hash() == ref_hash
    assert [float(v) for v in seg2.force_samples] == ref_force
    assert seg2.summary()["cd"] == ref.summary()["cd"]
