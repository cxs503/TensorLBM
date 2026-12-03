"""Surgical patch: restore init_mode wiring in free_surface_lbm_2d.py (m29695)."""
import re

path = "src/tensorlbm/free_surface_lbm_2d.py"
src = open(path).read()

# ---------------------------------------------------------------------------
# 1. Add the free_surface_init_modes import (after the d2q9 import).
# ---------------------------------------------------------------------------
old_import = "from .d2q9 import OPPOSITE, C, W, equilibrium, macroscopic\nfrom .solver import stream as _stream2d"
new_import = (
    "from .d2q9 import OPPOSITE, C, W, equilibrium, macroscopic\n"
    "from .free_surface_init_modes import (\n"
    "    D2Q9_SHIFTS,\n"
    "    INIT_MODE_AVERAGE_SURROUND,\n"
    "    INIT_MODE_FIXED_RHO,\n"
    "    INIT_MODE_LEGACY,\n"
    "    birth_population,\n"
    "    normalize_init_mode,\n"
    "    resolve_birth_mode,\n"
    ")\n"
    "from .solver import stream as _stream2d"
)
assert old_import in src, "import block not found"
src = src.replace(old_import, new_import, 1)

# ---------------------------------------------------------------------------
# 2. Extend REFILL_POLICIES with the average_surround policy.
# ---------------------------------------------------------------------------
old_refill = 'REFILL_POLICIES = ("repo_average", "walberla_equilibrium", "fixed_rho")'
new_refill = (
    'REFILL_POLICIES = (\n'
    '    "repo_average",\n'
    '    "walberla_equilibrium",\n'
    '    "fixed_rho",\n'
    '    "average_surround",\n'
    ')'
)
assert old_refill in src, "REFILL_POLICIES not found"
src = src.replace(old_refill, new_refill, 1)

# ---------------------------------------------------------------------------
# 3. Replace _init_new_2d (lines 218..~285) with the unified birth_population
#    implementation that accepts both refill_policy and init_mode.
# ---------------------------------------------------------------------------
start = src.index("def _init_new_2d(")
end = src.index("def _conservative_clamp(")
old_fn = src[start:end]

new_fn = '''def _init_new_2d(
    f,
    flags,
    mask,
    rho_init,
    ux=None,
    uy=None,
    refill_policy=None,
    newly_converted=None,
    init_mode=None,
):
    """Reinitialize newly converted cells with a neighbour-averaged-velocity
    equilibrium (vectorized, no boolean sync).

    ``refill_policy`` (legacy) selects how the *density* of a refilled cell is
    chosen (the velocity is neighbour-averaged in every policy):

    ``repo_average`` (default, historical behaviour)
        Average the LBM density of every LIQUID/INTERFACE neighbour (newly
        converted ones included); if there is no such neighbour the density is
        left at 0.
    ``walberla_equilibrium``
        waLBerla ``EquilibriumRefilling``
        (``src/lbm/free_surface/dynamics/PdfRefillingSweep.impl.h``,
        ``getAverageDensityAndVelocity``): the neighbour average **excludes**
        cells that were themselves converted GAS->INTERFACE in this timestep
        (``!flagInfo.hasConvertedFromGasToInterface``), and when no valid
        neighbour remains the fallback is ``rho = 1, u = 0``.
    ``fixed_rho``
        Use ``rho_init`` for every refilled cell (the pre-2026 behaviour and
        waLBerla's fallback value).
    ``average_surround``
        OSS ``Maarten-vd-Sande/lbm::average_surround`` semantics: the
        neighbour-averaged density *and* velocity, with ``rho_init`` (or 0
        when ``rho_init`` is ``None``) as the isolated-cell fallback.

    ``newly_converted`` is the boolean mask of cells converted GAS->INTERFACE
    during the current step; it is only consumed by ``walberla_equilibrium``.

    ``init_mode`` (XVAL-LBM-AVERAGE-SURROUND-INIT) is the higher-level
    birth-mode selector; when given it overrides ``refill_policy``:

    ``"legacy"``
        Historical per-call-site behaviour — ``rho_init=None`` ⇒
        ``repo_average`` (neighbour-averaged density, zero fallback); a
        scalar/tensor ``rho_init`` ⇒ ``fixed_rho`` (equilibrium at
        ``rho_init``).
    ``"fixed_rho"``
        Equilibrium at ``rho_init`` for every refilled cell.
    ``"average_surround"``
        OSS ``average_surround``: neighbour-averaged density *and* velocity,
        with the caller's reference density as the isolated-cell fallback.
    """
    if ux is None or uy is None:
        _, ux, uy = macroscopic(f)

    # ``init_mode`` (higher level) overrides ``refill_policy`` when given.
    if init_mode is not None:
        mode = normalize_init_mode(init_mode, allow_legacy=True)
        if mode == INIT_MODE_LEGACY:
            refill_policy = "repo_average" if rho_init is None else "fixed_rho"
        elif mode == INIT_MODE_FIXED_RHO:
            refill_policy = "fixed_rho"
        else:  # INIT_MODE_AVERAGE_SURROUND
            refill_policy = "average_surround"

    # Default: respect ``rho_init`` (the historical ``_init_new_2d`` contract).
    if refill_policy is None:
        refill_policy = "repo_average" if rho_init is None else "fixed_rho"

    if refill_policy not in REFILL_POLICIES:
        raise ValueError(
            f"refill_policy must be one of {REFILL_POLICIES}, got {refill_policy!r}"
        )

    active = (flags == LIQUID) | (flags == INTERFACE)
    if refill_policy == "walberla_equilibrium" and newly_converted is not None:
        active = active & ~newly_converted

    if refill_policy == "fixed_rho":
        rho_ref = 1.0 if rho_init is None else rho_init
        mode = INIT_MODE_FIXED_RHO
    elif refill_policy == "walberla_equilibrium":
        rho_ref = 1.0
        mode = INIT_MODE_AVERAGE_SURROUND
    elif refill_policy == "average_surround":
        rho_ref = 0.0 if rho_init is None else rho_init
        mode = INIT_MODE_AVERAGE_SURROUND
    else:  # repo_average
        rho_ref = 0.0
        mode = INIT_MODE_AVERAGE_SURROUND

    return birth_population(
        f,
        mask,
        rho_ref,
        ux,
        uy,
        None,
        mode=mode,
        equilibrium_fn=equilibrium,
        active=active,
        liquid_flag=LIQUID,
        interface_flag=INTERFACE,
        shifts=D2Q9_SHIFTS,
    )


'''
src = src[:start] + new_fn + src[end:]

# ---------------------------------------------------------------------------
# 4. Replace _address_interface_layer (add init_mode parameter + birth-site
#    selection).
# ---------------------------------------------------------------------------
start = src.index("def _address_interface_layer(")
end = src.index("def koerner_step_2d(")
old_fn = src[start:end]

new_fn = '''def _address_interface_layer(
    flags,
    mass,
    f,
    solid_mask,
    rho_liquid,
    ux,
    uy,
    recv_new=None,
    to_gas=None,
    rho=None,
    refill_policy="repo_average",
    init_mode=None,
):
    """Conversion-driven envelope + LIQUID demotion (no halo sweep, no isolation).

    Mirrors the 3D ``build_topology_transaction`` envelope stage:
      * only gas cells that received conversion excess (``recv_new``) are
        promoted to INTERFACE, keeping their credited mass;
      * a LIQUID cell adjacent to freshly converted GAS is demoted to
        INTERFACE, keeping its PDFs and tracked mass;
      * new cells are refilled with neighbour-averaged density/velocity
        (waLBerla ``EquilibriumRefilling``) and their fill is normalised by
        the refilled density.

    ``init_mode`` (XVAL-LBM-AVERAGE-SURROUND-INIT) re-selects the envelope
    birth state: ``"legacy"`` (default) keeps the historical waLBerla
    ``EquilibriumRefilling`` (neighbour-averaged density, zero isolated-cell
    fallback); an explicit mode refills an isolated shell at the liquid scale
    so ``fill = mass / rho`` cannot blow up through the density clamp.
    """
    if recv_new is None:
        recv_new = torch.zeros_like(solid_mask)
    if to_gas is None:
        to_gas = torch.zeros_like(solid_mask)
    if rho is None:
        rho = torch.full_like(mass, float(rho_liquid))
    rho_reset = rho.to(mass.dtype)
    to_i = recv_new & (flags == GAS) & ~solid_mask
    if init_mode is not None:
        # ``init_mode`` (higher level) re-selects the envelope birth state.
        # ``legacy`` keeps the historical waLBerla EquilibriumRefilling
        # (neighbour-averaged density, zero isolated-cell fallback); an
        # explicit mode refills an isolated shell at the liquid scale.
        site_mode = resolve_birth_mode(init_mode, site="envelope")
        rho_ref = None if init_mode == INIT_MODE_LEGACY else rho_liquid
        f = _init_new_2d(f, flags, to_i, rho_ref, ux=ux, uy=uy, init_mode=site_mode)
    else:
        f = _init_new_2d(
            f,
            flags,
            to_i,
            None,
            ux=ux,
            uy=uy,
            refill_policy=refill_policy,
            newly_converted=to_i,
        )
    flags = torch.where(to_i, torch.full_like(flags, INTERFACE), flags)
    rho_fill = torch.where(to_i, f.sum(dim=0).clamp(min=1e-6), rho_reset)
    _liq_adj_new_gas = torch.stack(_neighbor_masks(to_gas)).any(dim=0)
    demote = (flags == LIQUID) & _liq_adj_new_gas & ~solid_mask
    flags = torch.where(demote, torch.full_like(flags, INTERFACE), flags)
    return flags, mass, f, rho_fill


'''
src = src[:start] + new_fn + src[end:]

# ---------------------------------------------------------------------------
# 5. koerner_step_2d: add init_mode parameter, thread into the conversion
#    birth site and the envelope layer.
# ---------------------------------------------------------------------------
# 5a. signature: add init_mode after refill_policy
old_sig = '    refill_policy="repo_average",\n    interface_exchange_rule="repo",\n):'
new_sig = (
    '    refill_policy="repo_average",\n'
    '    init_mode=None,\n'
    '    interface_exchange_rule="repo",\n'
    '):'
)
assert old_sig in src, "koerner_step_2d signature not found"
src = src.replace(old_sig, new_sig, 1)

# 5b. conversion birth site
old_conv = "    # A newly born GAS->INTERFACE cell needs a valid population set.\n    f = _init_new_2d(f, flags, to_iface, rho_liquid, ux=ux, uy=uy)"
new_conv = (
    "    # A newly born GAS->INTERFACE cell needs a valid population set.\n"
    "    f = _init_new_2d(\n"
    "        f,\n"
    "        flags,\n"
    "        to_iface,\n"
    "        rho_liquid,\n"
    "        ux=ux,\n"
    "        uy=uy,\n"
    "        init_mode=(\n"
    "            resolve_birth_mode(init_mode, site=\"conversion\")\n"
    "            if init_mode is not None\n"
    "            else None\n"
    "        ),\n"
    "    )"
)
assert old_conv in src, "conversion birth site not found"
src = src.replace(old_conv, new_conv, 1)

# 5c. envelope layer call: add init_mode=init_mode
old_env = "        rho=rho_new,\n        refill_policy=refill_policy,\n    )"
new_env = "        rho=rho_new,\n        refill_policy=refill_policy,\n        init_mode=init_mode,\n    )"
assert old_env in src, "envelope layer call not found"
src = src.replace(old_env, new_env, 1)

# ---------------------------------------------------------------------------
# 6. free_surface_step_2d: add init_mode parameter, forward to koerner_step_2d.
# ---------------------------------------------------------------------------
old_sig2 = '    refill_policy="repo_average",\n    interface_exchange_rule="repo",\n):'
new_sig2 = (
    '    refill_policy="repo_average",\n'
    '    init_mode=None,\n'
    '    interface_exchange_rule="repo",\n'
    '):'
)
assert old_sig2 in src, "free_surface_step_2d signature not found"
src = src.replace(old_sig2, new_sig2, 1)

old_fwd = "        refill_policy=refill_policy,\n        interface_exchange_rule=interface_exchange_rule,\n    )"
new_fwd = (
    "        refill_policy=refill_policy,\n"
    "        init_mode=init_mode,\n"
    "        interface_exchange_rule=interface_exchange_rule,\n"
    "    )"
)
assert old_fwd in src, "free_surface_step_2d forward not found"
src = src.replace(old_fwd, new_fwd, 1)

open(path, "w").write(src)
print("PATCH OK")
