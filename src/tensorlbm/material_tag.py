"""Source tagging for nonnegative phase PDFs with conservative local collision.

Tags follow the actual post-collision directional mass. Local mixing is a
closure, not an exact material interface reconstruction. Signed populations
are unsupported and rejected rather than silently clipped.
"""

import torch


def redistribute_tag(phase, tagged, post_phase, *, rtol=1e-6, atol=1e-12):
    """Return tagged post-collision PDF using local donor mass fraction."""
    if phase.shape != tagged.shape or phase.shape != post_phase.shape:
        raise ValueError("phase and tag shapes must match")
    if phase.ndim < 2:
        raise ValueError("expected direction-first populations")
    for x in (phase, tagged, post_phase):
        if not bool(torch.isfinite(x).all()) or bool((x < 0).any()):
            raise ValueError("tag transport requires finite nonnegative PDFs")
    if bool((tagged > phase).any()):
        raise ValueError("tagged populations exceed carrier")
    mass = phase.sum(0)
    tag_mass = tagged.sum(0)
    if not torch.allclose(post_phase.sum(0), mass, rtol=rtol, atol=atol):
        raise ValueError("carrier collision does not conserve local mass")
    fraction = tag_mass / torch.where(mass > 0, mass, torch.ones_like(mass))
    return post_phase * fraction.unsqueeze(0)


def advance_tagged_phase(phase, tagged, post_phase, *, streaming, boundary):
    """Apply the same linear, mass-preserving transport to carrier and tag.

    Caller must supply identical streaming and boundary operators that
    preserve positivity and do not inject mass. Open boundaries need an
    explicit source-tag policy and are not covered by this contract.
    """
    post_tag = redistribute_tag(phase, tagged, post_phase)
    carrier = boundary(streaming(post_phase))
    tag = boundary(streaming(post_tag))
    if not bool(torch.isfinite(carrier).all() and torch.isfinite(tag).all()):
        raise ValueError("nonfinite transported populations")
    if bool((tag < 0).any() or (carrier < tag).any()):
        raise ValueError("transport violates tag bounds")
    if not torch.allclose(tag.sum(), tagged.sum(), rtol=1e-6, atol=1e-12):
        raise ValueError("transport does not conserve tagged mass")
    if not torch.allclose(carrier.sum(), phase.sum(), rtol=1e-6, atol=1e-12):
        raise ValueError("transport does not conserve carrier mass")
    return carrier, tag
