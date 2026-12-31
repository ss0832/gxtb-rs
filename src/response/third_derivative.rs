// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! ANALYTIC third-derivative kernel `g[D,D] = ∂²F/∂P²[D,D] = ∂²λ G[P+λD]` —
//! the closed-form replacement for the density-direction second difference of
//! the production nonlinear Fock in the excited-state gradient (`Q` assembly
//! and `W` build; THEORY.md §5).
//!
//! Channel map (the third `P`-derivative of every SCC energy term):
//!
//! - **zero**: γ2 + its reference branch (kernel constant in `q`), repulsion
//!   (`zeff` LINEAR in `q` ⇒ quadratic energy), AES (moments linear in `P`,
//!   energy quadratic), spin-W (linear magnetization kernel), external field
//!   (constant Fock), ACP/H0 (density-independent);
//! - **γ3 onsite** (`E = Σ γ3 q³/3`): `d²v_s = 2 γ3_s dq_s²`;
//! - **τ3 two-body** (`E = ⅓ Σ γ3_i q_i² (τq)_i`):
//!   `d²v_i = ⅔ [ 2 γ3_i dq_i (τ·dq)_i + (τ·(γ3∘dq∘dq))_i ]`;
//! - **γ4** (`H_ss = γ4 q²/2`): `d²v_s = γ4_s q_s dq_s²`;
//! - **first-order onsite switch** (`E = Σ μ_s S(q_A) q_s`): per atom with
//!   `Σdq = Σ_{u∈A} dq_u`, `Σμdq = Σ_{u∈A} μ_u dq_u`, `mq = Σ_{s∈A} μ_s q_s`:
//!   `d²v_t = μ_t S'' Σdq²` (+ switch-derivative branch:
//!   `2 S'' Σμdq Σdq + mq S''' Σdq²`, [`d3switch_first_order_dq`]);
//! - **D4 SCF charge** (pairwise weights `W = G(CN)·ζ(q)`, CN frozen under a
//!   density perturbation): `d²v_A = Σ_j Σ_refs dispmat·c6 · [ d³w_A dq_A² w_j
//!   + 2 d²w_A dq_A dw_j dq_j + dw_A d²w_j dq_j² ]` with `d³w = G·ζ'''`
//!   ([`crate::formula::d4srev::d4srev_pairwise_reference_weight_thirds`]);
//! - **unified exchange** (`E = ½⟨P, K_{λ(q(P))}[P]⟩ + vsh`): by the affine-λ
//!   and pure-quadratic-vsh identities (both EXACT, no differencing):
//!   `g_x[D,D] = 2·[direct(D; q+dq) − direct(D; q)] + 2·vsh(D)`.
//!
//! Each of those code paths carries a machine-readable `GCHANNEL` marker
//! comment naming its `crate::integrals::registry` id (in
//! [`charge_d2v_vectors`] for the charge family and D4, in
//! [`restricted_g_matrix`] for the unified exchange build). The registry test
//! `source_g_channels` SCRAPES those markers out of this file's source text and
//! asserts they equal both `third_order_kernel_channels` and the registry set
//! `{density_polynomial_degree ≥ 3} ∪ {None}` (design §5.2), so a channel added
//! here without a marker — or a marker without a registry row — fails
//! `cargo test` instead of a code review. Keep every marker on its own line
//! INSIDE a function body: markers in this header are not counted and trip the
//! scraper's placement assertion.
//!
//! # The bilinear arm (second-order response)
//!
//! [`restricted_g_bilinear`] is the same kernel with two INDEPENDENT density
//! directions, `g[X,Y] = ∂_s∂_t G[P + sX + tY]` — what the second-order
//! response `𝔉^{(ab)}_known` needs for `a ≠ b` (theory §3.3/§4). Every channel
//! is the unique SYMMETRIC bilinear form that reduces to the diagonal one
//! above at `X = Y`, obtained by polarizing the quadratic form (never by
//! differencing). The diagonal [`restricted_g_matrix`] is left EXACTLY as it
//! was — it is the production path and the reference the polarization gate
//! `g[X,Y] = ¼(g[X+Y,X+Y] − g[X−Y,X−Y])` measures the bilinear arm against,
//! per channel, at `1e-12`. Both arms carry the same marker ids, so the
//! registry scrape covers both.
//!
//! Every shell/atom potential is mapped to the AO Fock with the SAME
//! production map + population-sign flag its parent term uses. The retired
//! second-difference evaluation lives on as this module's test reference. The
//! per-channel `d²v` VECTORS are exposed ([`charge_d2v_vectors`]) because the
//! kernel-geometry gradient (`kernel_geometry.rs`) reuses them: by total
//! symmetry of `∂³E/∂q³`, its contraction with a geometry charge response is
//! `Σ_u d²v_u[dq,dq]·qdot_u`.

use crate::calculator::ElectronicState;
use crate::error::{GxtbError, Result};
use crate::formula::{
    D4SRevBundle, DispersionThirdDerivatives, d2switch_first_order_dq, d3switch_first_order_dq,
};
use crate::hessian::cpscf_kernel_exchange::{
    polarization_scale, restore_response_scale, unit_direction,
};
use crate::integrals::{GeneratedSccPotential, GeneratedScfOptions};
use crate::matrix::Matrix;
use crate::molecule::Molecule;
use crate::parameters::ParameterStore;
use crate::scf::{
    add_shell_population_potential_to_ao, add_shell_potential_to_ao, mulliken_atomic_charges,
    mulliken_shell_charges,
};

/// Registry ids (`crate::integrals::registry`) of the energy terms whose third
/// density derivative [`restricted_g_matrix`] realizes — the channel map of
/// the module docs, as data. Still a LITERAL list, but no longer the only
/// hand-written side: the registry sync test asserts it equals BOTH the
/// `GCHANNEL` markers SCRAPED from this file's source (`source_g_channels`,
/// i.e. the code that actually implements the channels) AND the registry set
/// `{density_polynomial_degree ≥ 3} ∪ {non-polynomial}` (design §5.2). Adding a
/// channel branch to the kernel, or raising a term's degree in the registry,
/// therefore fails the test unless all three agree — editing this literal
/// alone is not enough. The four exchange ids share one code path (the unified
/// `kfock` build folds MFX, BOCORR and OFX), so their four markers sit
/// together on that path; VSH is pure-quadratic and cancels in the affine-λ
/// difference, hence absent.
#[cfg(test)]
pub(crate) fn third_order_kernel_channels() -> &'static [&'static str] {
    &[
        "charge.third_onsite",
        "charge.third_twobody",
        "charge.fourth",
        "charge.first_onsite",
        "dispersion.d4_scf",
        "exchange.unified",
        "exchange.mfx",
        "exchange.bocorr",
        "exchange.ofx",
    ]
}

/// The charge-channel second-response shell vectors `d²v[dq,dq]`, grouped by
/// their production AO-map sign flag.
pub(crate) struct ChargeSecondResponseVectors {
    /// γ3 onsite + τ3 two-body + γ4 (plain q-sign map).
    pub charge_orders: Option<Vec<f64>>,
    /// First-order onsite switch (its own population-sign flag).
    pub first_order: Option<Vec<f64>>,
    /// D4 SCF charge (common population-sign flag), broadcast to shells.
    pub d4: Option<Vec<f64>>,
}

/// Insert the fixed-geometry CPCM-X restoring derivative into the AO Fock.
/// Its atomic charge argument is the total charge in both spin layouts.
pub(super) fn add_cpcmx_restoring_density_response(
    state: &ElectronicState,
    potential: &GeneratedSccPotential,
    shell_directions: &[&[f64]],
    fock: &mut Matrix,
) -> Result<()> {
    let Some(crate::solvation::SolvationState::Cpcmx { restoring, .. }) =
        potential.solvation_state()
    else {
        return Ok(());
    };
    let charges = state.atomic_charges.as_ref().ok_or_else(|| {
        GxtbError::InvalidInput(
            "CPCM-X restoring density response requires the converged atomic charges".into(),
        )
    })?;
    let directions = shell_directions
        .iter()
        .map(|direction| {
            mulliken_atomic_charges(direction, &potential.shell_atoms, potential.molecule.len())
        })
        .collect::<Result<Vec<_>>>()?;
    let atomic_potential = match directions.as_slice() {
        [x, y] => restoring.charge_bilinear(charges, x, y)?,
        [x, y, z] => restoring.charge_trilinear(charges, x, y, z)?,
        _ => unreachable!("the molecular field kernels resolve two or three density directions"),
    };
    let shell_potential: Vec<_> = potential.shell_atoms.iter().map(|&atom| atomic_potential[atom]).collect();
    if potential.use_population_sign_for_charge_potential_ao_mapping {
        add_shell_population_potential_to_ao(fock, &potential.overlap, &potential.ao_shell, &shell_potential)
    } else {
        add_shell_potential_to_ao(fock, &potential.overlap, &potential.ao_shell, &shell_potential)
    }
}

/// The density head of an NN model along two to four spin-free density
/// directions, on a restricted Fock matrix.
///
/// # Errors
/// An open-shell state, whose directions carry a spin density
/// ([`add_density_head_spin_response`]).
pub(super) fn add_density_head_response(
    state: &ElectronicState,
    potential: &GeneratedSccPotential,
    directions: &[&Matrix],
    fock: &mut Matrix,
) -> Result<()> {
    if state.alpha_density.is_some() {
        potential.refuse_density_head("a spin-free density response of an open shell")?;
    }
    let Some(base) = state.density.as_ref() else {
        return potential.refuse_density_head("a density response without a density");
    };
    let directions: Vec<_> = directions.iter().map(|&d| (d, None)).collect();
    if let Some((common, _)) = crate::hessian::cpscf_kernel_misc::density_head_multilinear(
        potential,
        base,
        None,
        &directions,
    )? {
        fock.add_assign(&common)?;
    }
    Ok(())
}

/// [`add_density_head_response`] with both spins resolved.
pub(super) fn add_density_head_spin_response(
    potential: &GeneratedSccPotential,
    base: SpinDensities<'_>,
    directions: &[SpinDensities<'_>],
    alpha: &mut Matrix,
    beta: &mut Matrix,
) -> Result<()> {
    if potential.density_head.is_none() {
        return Ok(());
    }
    let split = |d: &SpinDensities<'_>| -> Result<(Matrix, Matrix)> {
        let mut difference = d.alpha.clone();
        difference.add_scaled_assign(d.beta, -1.0)?;
        Ok((d.total()?, difference))
    };
    let (base_total, base_spin) = split(&base)?;
    let directions = directions.iter().map(split).collect::<Result<Vec<_>>>()?;
    let directions: Vec<_> = directions.iter().map(|(t, s)| (t, Some(s))).collect();
    if let Some((common, spin)) = crate::hessian::cpscf_kernel_misc::density_head_multilinear(
        potential,
        &base_total,
        Some(&base_spin),
        &directions,
    )? {
        for (fock, sign) in [(alpha, 1.0), (beta, -1.0)] {
            fock.add_assign(&common)?;
            fock.add_scaled_assign(&spin, sign)?;
        }
    }
    Ok(())
}

/// The grouped `d²v[dq,dq]` shell vectors for a transition-charge response
/// `dq` (module docs). Shared by the AO `g[D,D]` build and the kernel-geometry
/// gradient.
pub(crate) fn charge_d2v_vectors(
    state: &ElectronicState,
    potential: &GeneratedSccPotential,
    options: &GeneratedScfOptions,
    dq: &[f64],
) -> Result<ChargeSecondResponseVectors> {
    let nshell = potential.reference_shell_populations.len();

    let mut d2v = vec![0.0; nshell];
    let mut any_charge = false;
    // GCHANNEL: charge.third_onsite
    if options.include_third_order_onsite_charge
        && let Some(gamma3) = state.charge_gamma3_shell.as_ref()
    {
        for s in 0..nshell {
            d2v[s] += 2.0 * gamma3[s] * dq[s] * dq[s];
        }
        any_charge = true;
    }
    // GCHANNEL: charge.third_twobody
    if options.include_third_order_charge
        && let (Some(gamma3), Some(tau3)) = (
            state.charge_gamma3_shell.as_ref(),
            state.charge_tau3.as_ref(),
        )
    {
        let tau_dq = tau3.mul_vec(dq)?;
        let gdq2: Vec<f64> = (0..nshell).map(|s| gamma3[s] * dq[s] * dq[s]).collect();
        let tau_gdq2 = tau3.mul_vec(&gdq2)?;
        for i in 0..nshell {
            d2v[i] += (2.0 / 3.0) * (2.0 * gamma3[i] * dq[i] * tau_dq[i] + tau_gdq2[i]);
        }
        any_charge = true;
    }
    // GCHANNEL: charge.fourth
    if options.include_fourth_order_charge
        && let (Some(gamma4), Some(q_shell)) = (
            state.charge_gamma4_shells.as_ref(),
            state.charge_shell_charges.as_ref(),
        )
    {
        for s in 0..nshell {
            d2v[s] += gamma4[s] * q_shell[s] * dq[s] * dq[s];
        }
        any_charge = true;
    }

    // GCHANNEL: charge.first_onsite
    let first_order = if options.include_first_order_onsite_charge
        && let (Some(mu), Some(kdis), Some(kx), Some(ks), Some(shell_atoms), Some(q_atom), Some(q)) = (
            state.charge_first_order_mu.as_ref(),
            state.charge_first_order_kdis,
            state.charge_first_order_kx,
            state.charge_first_order_ks,
            state.charge_shell_atoms.as_ref(),
            state.atomic_charges.as_ref(),
            state.charge_shell_charges.as_ref(),
        ) {
        let nat = q_atom.len();
        let mut sum_dq = vec![0.0; nat];
        let mut sum_mu_dq = vec![0.0; nat];
        let mut mu_q_sum = vec![0.0; nat];
        for s in 0..nshell {
            let atom = shell_atoms[s];
            sum_dq[atom] += dq[s];
            sum_mu_dq[atom] += mu[s] * dq[s];
            mu_q_sum[atom] += mu[s] * q[s];
        }
        let mut d2v_first = vec![0.0; nshell];
        for t in 0..nshell {
            let atom = shell_atoms[t];
            let s2 = d2switch_first_order_dq(q_atom[atom], kdis, kx, ks);
            let mut acc = mu[t] * s2 * sum_dq[atom] * sum_dq[atom];
            if options.include_first_order_onsite_switch_derivative {
                let s3 = d3switch_first_order_dq(q_atom[atom], kdis, kx, ks);
                acc += 2.0 * s2 * sum_mu_dq[atom] * sum_dq[atom]
                    + mu_q_sum[atom] * s3 * sum_dq[atom] * sum_dq[atom];
            }
            d2v_first[t] += acc;
        }
        Some(d2v_first)
    } else {
        None
    };

    // GCHANNEL: dispersion.d4_scf
    let d4 = if options.include_d4 {
        d4_d2v_shell(potential, state, dq)?
    } else {
        None
    };

    Ok(ChargeSecondResponseVectors {
        charge_orders: if any_charge { Some(d2v) } else { None },
        first_order,
        d4,
    })
}

// ---------------------------------------------------------------------------
// The unified-exchange presence guard
// ---------------------------------------------------------------------------
//
// All four `g` builders — restricted/unrestricted × diagonal/bilinear — take
// the SAME `include_ofx` branch and would otherwise all fail the same way: an
// `Option` that came back `None` (the unified path disabled by
// `DIAG_SPLIT_KFOCK`, or the MFX/OFX parameter tables absent) silently drops
// the entire exchange arm and the function still returns `Ok` with a kernel
// that looks complete. There is no tolerance that catches that downstream: the
// missing arm is a smooth O(1) contribution, not a spike.
//
// The two helpers below are shared so the four sites cannot disagree about it,
// which is exactly what happened when only `unrestricted_g_matrix` was fixed.

/// Refuse when `include_ofx` is on but the staged-exchange kernel inputs are
/// absent. The presence question is answered by the INPUTS, never by a full
/// `kfock` build that is then dropped on the floor.
fn require_unified_exchange_inputs(
    potential: &GeneratedSccPotential,
    q_base: &[f64],
    what: &str,
) -> Result<()> {
    if potential.unified_exchange_kernel_inputs(q_base).is_some() {
        return Ok(());
    }
    Err(GxtbError::InvalidInput(format!(
        "{what}: `include_ofx` is on but the unified exchange kernel inputs are absent \
         (DIAG_SPLIT_KFOCK, or missing MFX/OFX parameter tables). Continuing would drop the \
         whole exchange arm of the third-order kernel and return a `g` that looks complete"
    )))
}

/// [`GeneratedSccPotential::unified_exchange_components`] with the `None` arm
/// turned into the same refusal, so no caller can `if let Some(..)` past it.
fn unified_exchange_components_or_refuse(
    potential: &GeneratedSccPotential,
    density: &Matrix,
    charges: &[f64],
    what: &str,
) -> Result<crate::integrals::GeneratedUnifiedExchangeComponents> {
    potential
        .unified_exchange_components(density, charges)?
        .ok_or_else(|| {
            GxtbError::InvalidInput(format!(
                "{what}: the unified exchange components vanished on the OFX-on path"
            ))
        })
}

/// `g[D,D]` for the closed-shell (restricted) production Fock — the exact
/// second density-direction derivative `∂²λ G[P+λD]` at `λ=0` for a SYMMETRIC
/// direction `D`. Drop-in analytic replacement for the second central
/// difference of `nonlinear_energy_and_fock`.
pub(crate) fn restricted_g_matrix(
    state: &ElectronicState,
    potential: &GeneratedSccPotential,
    options: &GeneratedScfOptions,
    d_sym: &Matrix,
) -> Result<Matrix> {
    let overlap = &potential.overlap;
    let ao_shell = &potential.ao_shell;
    let nshell = potential.reference_shell_populations.len();
    let nao = d_sym.nrows();
    let zero_reference = vec![0.0; nshell];
    let dq = mulliken_shell_charges(&zero_reference, d_sym, overlap, ao_shell)?;

    let vectors = charge_d2v_vectors(state, potential, options, &dq)?;
    let mut g = Matrix::zeros(nao, nao);
    add_cpcmx_restoring_density_response(state, potential, &[&dq, &dq], &mut g)?;
    add_density_head_response(state, potential, &[d_sym, d_sym], &mut g)?;

    if let Some(d2v) = vectors.charge_orders.as_ref() {
        let mut fock = Matrix::zeros(nao, nao);
        add_shell_potential_to_ao(&mut fock, overlap, ao_shell, d2v)?;
        g.add_assign(&fock)?;
    }
    if let Some(d2v_first) = vectors.first_order.as_ref() {
        let mut fock = Matrix::zeros(nao, nao);
        if options.use_population_sign_for_first_order_onsite_potential_ao_mapping {
            add_shell_population_potential_to_ao(&mut fock, overlap, ao_shell, d2v_first)?;
        } else {
            add_shell_potential_to_ao(&mut fock, overlap, ao_shell, d2v_first)?;
        }
        g.add_assign(&fock)?;
    }
    if let Some(d2v_d4) = vectors.d4.as_ref() {
        let mut fock = Matrix::zeros(nao, nao);
        if potential.use_population_sign_for_charge_potential_ao_mapping {
            add_shell_population_potential_to_ao(&mut fock, overlap, ao_shell, d2v_d4)?;
        } else {
            add_shell_potential_to_ao(&mut fock, overlap, ao_shell, d2v_d4)?;
        }
        g.add_assign(&fock)?;
    }

    // --- Unified exchange (affine-λ + pure-quadratic-vsh identities). --------
    // FOUR registry ids, ONE code path: `unified_exchange_components` builds
    // the MFX, BOCORR and OFX contributions in a single `kfock` pass under the
    // shared charge-dependent λ, so the third derivative of all four rows is
    // realized by the difference below and cannot be attributed to separate
    // branches. (`exchange.vsh` is pure quadratic and cancels here, hence no
    // marker for it.)
    // GCHANNEL: exchange.unified
    // GCHANNEL: exchange.mfx
    // GCHANNEL: exchange.bocorr
    // GCHANNEL: exchange.ofx
    if options.include_ofx
        && let Some(base_density) = state.density.as_ref()
    {
        let q_base = mulliken_shell_charges(
            &potential.reference_shell_populations,
            base_density,
            overlap,
            ao_shell,
        )?;
        // A TYPED REFUSAL, never a silent skip (an audit, extended to every
        // sibling in a compliance review): with `include_ofx` on, absent
        // exchange kernel inputs would drop the WHOLE exchange arm and still
        // return a kernel that looks complete. The presence question is
        // answered by the kernel INPUTS, not by a `kfock` build that is then
        // thrown away.
        require_unified_exchange_inputs(potential, &q_base, "restricted g[D,D]")?;
        let q_plus: Vec<f64> = q_base.iter().zip(dq.iter()).map(|(q, d)| q + d).collect();
        let components = |density: &Matrix, charges: &[f64]| -> Result<_> {
            unified_exchange_components_or_refuse(potential, density, charges, "restricted g[D,D]")
        };
        let base = components(d_sym, &q_base)?;
        let plus = components(d_sym, &q_plus)?;
        let mut exchange = plus.direct_fock;
        exchange.add_scaled_assign(&base.direct_fock, -1.0)?;
        exchange = exchange.scaled(2.0);
        exchange.add_scaled_assign(&base.lambda_response_fock, 2.0)?;
        g.add_assign(&exchange)?;
    }

    g.symmetrize();
    Ok(g)
}

/// The TRIPLET third-derivative matrix `g^T[D,D]`, defined (like the singlet
/// [`restricted_g_matrix`]) by the base-density dependence of the coupling
/// term of `ω`:
///
/// ```text
///   c^T = ⟨D, 𝒦^T_P[D]⟩ = 2⟨D, W_spin[D] + direct(D; λ(q(P)))⟩,
///   ∂c^T/∂P[δP] =: 2⟨δP, g^T[D,D]⟩.
/// ```
///
/// Channel map (the TRIPLET sector of `∂³E/∂P³`, contrast the singlet list in
/// the module docs):
///
/// - **every charge-family channel is ABSENT**: `𝒦^T` carries no charge leg at
///   all (they cancel between the spin channels), so there is no `q` to take a
///   third derivative of — this is the structural difference from
///   [`restricted_g_matrix`], not an option-dependent skip;
/// - **spin-W is ZERO**: `K_spin[·] = A_pop[W·m(·)]` is `P`-INDEPENDENT (`W` is
///   a parameter table and the kernel is linear in the magnetization), so it
///   drops out of `∂/∂P` identically — the W leg contributes to `𝒦^T` and to
///   the kernel GEOMETRY, but not here;
/// - **unified exchange**: the ONLY surviving channel. `direct(D; λ(q))` is
///   LINEAR in its density slot and AFFINE in `q`, so with
///   `Φ(D;Λ) = ½⟨D, direct(D;Λ)⟩` (linear in the λ block),
///
///   ```text
///     ∂c^T/∂P[δP] = 2⟨D, direct(D; q+δq) − direct(D; q)⟩ = 4·Φ(D; δΛ(δq))
///                 = 4⟨δP, vsh(D; q)⟩          ⇒   g^T[D,D] = 2·vsh(D; q),
///   ```
///
///   because the λ-response (VSH) Fock IS the `q`-adjoint of `Φ`,
///   `vsh(D;q) = ∂Φ(D;Λ(q))/∂P|_chain = −A_pop[∂Φ/∂q]` (the same identity the
///   singlet build's `+2·vsh(D)` arm uses; the singlet additionally carries
///   `2·[direct(D;q+dq) − direct(D;q)]` from its δλ CHARGE-response leg, which
///   is exactly the leg the triplet kernel does not have).
///
/// The cross-check against the spin-resolved builder is exact: at
/// `P^σ = P/2`, `D^α = −D^β = D`, [`unrestricted_g_matrix`] gives
/// `g_σ = 4[vsh(D) + vsh(−D)] = 8·vsh(D)` (the total direction vanishes, so
/// every charge and `direct` arm drops), and the `Q`/`W` factors of the two
/// conventions (`8[CᵀG2C]` at occupation 2 versus `2[CᵀgC]` at occupation 1)
/// turn that into the same number — asserted by the gradient tests.
pub(crate) fn triplet_g_matrix(
    state: &ElectronicState,
    potential: &GeneratedSccPotential,
    options: &GeneratedScfOptions,
    d_sym: &Matrix,
) -> Result<Matrix> {
    potential.refuse_density_head("the triplet second-order kernel")?;
    let nao = d_sym.nrows();
    let mut g = Matrix::zeros(nao, nao);
    // FOUR registry ids, ONE code path (the unified `kfock` build), exactly as
    // in the restricted sibling. `exchange.vsh` is pure quadratic and carries
    // no marker here either — it is the λ-response BLOCK of the same build.
    // GCHANNEL: exchange.unified
    // GCHANNEL: exchange.mfx
    // GCHANNEL: exchange.bocorr
    // GCHANNEL: exchange.ofx
    if options.include_ofx
        && let Some(base_density) = state.density.as_ref()
    {
        let q_base = mulliken_shell_charges(
            &potential.reference_shell_populations,
            base_density,
            &potential.overlap,
            &potential.ao_shell,
        )?;
        // A TYPED REFUSAL, never a silent skip — the same contract the other
        // three `g` builders sign: absent exchange inputs with `include_ofx`
        // on would drop the WHOLE triplet third-order kernel (which has no
        // other channel) and still return a matrix that looks complete.
        require_unified_exchange_inputs(potential, &q_base, "triplet g[D,D]")?;
        let components =
            unified_exchange_components_or_refuse(potential, d_sym, &q_base, "triplet g[D,D]")?;
        g.add_scaled_assign(&components.lambda_response_fock, 2.0)?;
    }
    g.symmetrize();
    Ok(g)
}

/// The TRIPLET-TRIPLET native bilinear `g^T[X, Y]` — the polarization of
/// [`triplet_g_matrix`] for two MAGNETIZATION directions (theory §20.3
/// triplet arm; gradient module header: the triplet `g` is the VSH
/// λ-response block alone; both `X`, `Y` are triplet transition densities
/// with vanishing total, e.g. `D_s` and `δD_s` in `dG2`'s `2g[D,δD]`).
///
/// With `v(D) = vsh(D; q)` the λ-response Fock (a pure-quadratic form in its
/// density slot, like the singlet build's shared block),
/// `g^T[D, D] = 2·v(D)` and the unique symmetric bilinear with that
/// diagonal is `g^T[X, Y] = v(X+Y) − v(X) − v(Y)` (so `g^T[X, X] =
/// triplet_g_matrix(X)` exactly; the tests assert the polarization identity
/// `g^T[X,Y] = ¼(g^T[X+Y] − g^T[X−Y])` at 1e-12 and `X ↔ Y` symmetry).
/// For MIXED triplet-charge pairs (`g^T[D_s, P^b]` in `dK̂` and `𝒜^{T,b}`),
/// use [`triplet_g_mixed`] (the direct arm) instead — the VSH shared block
/// is `O(P^b²)` there and drops out of the bilinear.
pub(crate) fn triplet_g_bilinear(
    state: &ElectronicState,
    potential: &GeneratedSccPotential,
    options: &GeneratedScfOptions,
    x_sym: &Matrix,
    y_sym: &Matrix,
) -> Result<Matrix> {
    let x_scale = polarization_scale(x_sym.max_abs());
    let y_scale = polarization_scale(y_sym.max_abs());
    let x_unit = unit_direction(x_sym, x_scale);
    let y_unit = unit_direction(y_sym, y_scale);
    let (x_sym, y_sym) = (x_unit.as_ref(), y_unit.as_ref());
    let nao = x_sym.nrows();
    if y_sym.nrows() != nao || y_sym.ncols() != nao || x_sym.ncols() != nao {
        return Err(GxtbError::DimensionMismatch {
            context: "triplet_g_bilinear: density directions".to_string(),
            expected: format!("two {nao}x{nao} matrices"),
            actual: format!(
                "{}x{} and {}x{}",
                x_sym.nrows(),
                x_sym.ncols(),
                y_sym.nrows(),
                y_sym.ncols()
            ),
        });
    }
    potential.refuse_density_head("the triplet second-order kernel")?;
    let mut g = Matrix::zeros(nao, nao);
    // FOUR registry ids, ONE code path, as in the diagonal sibling.
    // GCHANNEL: exchange.unified
    // GCHANNEL: exchange.mfx
    // GCHANNEL: exchange.bocorr
    // GCHANNEL: exchange.ofx
    if options.include_ofx
        && let Some(base_density) = state.density.as_ref()
    {
        let q_base = mulliken_shell_charges(
            &potential.reference_shell_populations,
            base_density,
            &potential.overlap,
            &potential.ao_shell,
        )?;
        require_unified_exchange_inputs(potential, &q_base, "triplet g[X,Y]")?;
        let components = |density: &Matrix| -> Result<_> {
            unified_exchange_components_or_refuse(potential, density, &q_base, "triplet g[X,Y]")
        };
        let mut sum = x_sym.clone();
        sum.add_assign(y_sym)?;
        let v_sum = components(&sum)?.lambda_response_fock;
        let v_x = components(x_sym)?.lambda_response_fock;
        let v_y = components(y_sym)?.lambda_response_fock;
        g.add_assign(&v_sum)?;
        g.add_scaled_assign(&v_x, -1.0)?;
        g.add_scaled_assign(&v_y, -1.0)?;
    }
    g.symmetrize();
    Ok(restore_response_scale(g, x_scale, y_scale))
}

/// The TRIPLET-CHARGE mixed kernel `g^T[D, P]` — the `P`-derivative of the
/// triplet kernel `𝒦^T[D] = 2·[W[D] + direct(D; q(P))]` at fixed `D` in a
/// charge direction `P` (theory §20.3 triplet arm; `dK̂^T`'s `g[D_s,P^b]` and
/// `𝒜^{T,b}`'s `g[D_c,P^b]`).
///
/// `W` is `P`-independent, `direct(D; q)` is linear in `D` and affine in `q`,
/// so with `dq[P]` the zero-reference Mulliken response of `P` and `q` the
/// base total charges,
///
/// ```text
///   g^T[D, P] = 2·[direct(D; q+dq[P]) − direct(D; q)].
/// ```
///
/// No mirror term (`dq[D] = 0` for a magnetization direction whose total
/// vanishes) and no VSH shared block (it is `O(P²)` for mixed pairs, as the
/// spin-embedding `vsh(D±P/2)` expansion shows — the linear terms cancel
/// between the spins).
pub(crate) fn triplet_g_mixed(
    state: &ElectronicState,
    potential: &GeneratedSccPotential,
    options: &GeneratedScfOptions,
    d_triplet: &Matrix,
    p_charge: &Matrix,
) -> Result<Matrix> {
    let x_scale = polarization_scale(d_triplet.max_abs());
    let y_scale = polarization_scale(p_charge.max_abs());
    let x_unit = unit_direction(d_triplet, x_scale);
    let y_unit = unit_direction(p_charge, y_scale);
    let (d_triplet, p_charge) = (x_unit.as_ref(), y_unit.as_ref());
    let nao = d_triplet.nrows();
    if p_charge.nrows() != nao || p_charge.ncols() != nao || d_triplet.ncols() != nao {
        return Err(GxtbError::DimensionMismatch {
            context: "triplet_g_mixed: density directions".to_string(),
            expected: format!("two {nao}x{nao} matrices"),
            actual: format!(
                "{}x{} and {}x{}",
                d_triplet.nrows(),
                d_triplet.ncols(),
                p_charge.nrows(),
                p_charge.ncols()
            ),
        });
    }
    potential.refuse_density_head("the triplet second-order kernel")?;
    let mut g = Matrix::zeros(nao, nao);
    // FOUR registry ids, ONE code path, as in the diagonal sibling.
    // GCHANNEL: exchange.unified
    // GCHANNEL: exchange.mfx
    // GCHANNEL: exchange.bocorr
    // GCHANNEL: exchange.ofx
    if options.include_ofx
        && let Some(base_density) = state.density.as_ref()
    {
        let nshell = potential.reference_shell_populations.len();
        let zero_reference = vec![0.0; nshell];
        let q_base = mulliken_shell_charges(
            &potential.reference_shell_populations,
            base_density,
            &potential.overlap,
            &potential.ao_shell,
        )?;
        require_unified_exchange_inputs(potential, &q_base, "triplet g[D,P]")?;
        let dq = mulliken_shell_charges(
            &zero_reference,
            p_charge,
            &potential.overlap,
            &potential.ao_shell,
        )?;
        let q_plus: Vec<f64> = q_base.iter().zip(dq.iter()).map(|(q, d)| q + d).collect();
        let base =
            unified_exchange_components_or_refuse(potential, d_triplet, &q_base, "triplet g[D,P]")?
                .direct_fock;
        let shifted =
            unified_exchange_components_or_refuse(potential, d_triplet, &q_plus, "triplet g[D,P]")?
                .direct_fock;
        g.add_assign(&shifted)?;
        g.add_scaled_assign(&base, -1.0)?;
        g = g.scaled(2.0);
    }
    g.symmetrize();
    Ok(restore_response_scale(g, x_scale, y_scale))
}

// ---------------------------------------------------------------------------
// The NATIVE BILINEAR arm `g[X, Y]` (second-order response, theory §4)
// ---------------------------------------------------------------------------

/// The charge-channel BILINEAR second-response shell vectors `d²v[dq_x, dq_y]`
/// — the polarization of every quadratic form of [`charge_d2v_vectors`] in two
/// INDEPENDENT density directions (theory §4; the second-order response
/// `𝔉^{(ab)}_known` needs `g[P^a, P^b]` with `a ≠ b`).
///
/// Each channel is the unique SYMMETRIC bilinear form `B` with `B(d,d) = Q(d)`
/// for the diagonal form `Q` of [`charge_d2v_vectors`] — obtained by writing
/// every `dq·dq` product as the symmetrized `½(dq_x·dq_y + dq_y·dq_x)` of the
/// same factors:
///
/// - γ3 onsite: `2 γ3_s dq^x_s dq^y_s`;
/// - τ3 two-body: `⅔ [ γ3_i (dq^x_i (τ dq^y)_i + dq^y_i (τ dq^x)_i)
///   + (τ (γ3 ∘ dq^x ∘ dq^y))_i ]`;
/// - γ4: `γ4_s q_s dq^x_s dq^y_s`;
/// - first-order onsite switch: `μ_t S'' Σdq^x Σdq^y`
///   (+ `S''(Σμdq^x Σdq^y + Σμdq^y Σdq^x) + mq S''' Σdq^x Σdq^y`);
/// - D4 SCF charge: [`d4_d2v_shell_bilinear`].
///
/// Setting `dq_x = dq_y = dq` reproduces [`charge_d2v_vectors`] term by term
/// (the polarization gate of the tests checks this against the production
/// `restricted_g_matrix`, so the two never drift apart).
pub(crate) fn charge_d2v_bilinear(
    state: &ElectronicState,
    potential: &GeneratedSccPotential,
    options: &GeneratedScfOptions,
    dq_x: &[f64],
    dq_y: &[f64],
) -> Result<ChargeSecondResponseVectors> {
    let nshell = potential.reference_shell_populations.len();
    if dq_x.len() != nshell || dq_y.len() != nshell {
        return Err(GxtbError::DimensionMismatch {
            context: "charge_d2v_bilinear: shell charge responses".to_string(),
            expected: format!("{nshell} shells"),
            actual: format!("{} and {}", dq_x.len(), dq_y.len()),
        });
    }

    let mut d2v = vec![0.0; nshell];
    let mut any_charge = false;
    // GCHANNEL: charge.third_onsite
    if options.include_third_order_onsite_charge
        && let Some(gamma3) = state.charge_gamma3_shell.as_ref()
    {
        for s in 0..nshell {
            d2v[s] += 2.0 * gamma3[s] * dq_x[s] * dq_y[s];
        }
        any_charge = true;
    }
    // GCHANNEL: charge.third_twobody
    if options.include_third_order_charge
        && let (Some(gamma3), Some(tau3)) = (
            state.charge_gamma3_shell.as_ref(),
            state.charge_tau3.as_ref(),
        )
    {
        let tau_x = tau3.mul_vec(dq_x)?;
        let tau_y = tau3.mul_vec(dq_y)?;
        let gxy: Vec<f64> = (0..nshell).map(|s| gamma3[s] * dq_x[s] * dq_y[s]).collect();
        let tau_gxy = tau3.mul_vec(&gxy)?;
        for i in 0..nshell {
            d2v[i] +=
                (2.0 / 3.0) * (gamma3[i] * (dq_x[i] * tau_y[i] + dq_y[i] * tau_x[i]) + tau_gxy[i]);
        }
        any_charge = true;
    }
    // GCHANNEL: charge.fourth
    if options.include_fourth_order_charge
        && let (Some(gamma4), Some(q_shell)) = (
            state.charge_gamma4_shells.as_ref(),
            state.charge_shell_charges.as_ref(),
        )
    {
        for s in 0..nshell {
            d2v[s] += gamma4[s] * q_shell[s] * dq_x[s] * dq_y[s];
        }
        any_charge = true;
    }

    // GCHANNEL: charge.first_onsite
    let first_order = if options.include_first_order_onsite_charge
        && let (Some(mu), Some(kdis), Some(kx), Some(ks), Some(shell_atoms), Some(q_atom), Some(q)) = (
            state.charge_first_order_mu.as_ref(),
            state.charge_first_order_kdis,
            state.charge_first_order_kx,
            state.charge_first_order_ks,
            state.charge_shell_atoms.as_ref(),
            state.atomic_charges.as_ref(),
            state.charge_shell_charges.as_ref(),
        ) {
        let nat = q_atom.len();
        let mut sum_x = vec![0.0; nat];
        let mut sum_y = vec![0.0; nat];
        let mut sum_mu_x = vec![0.0; nat];
        let mut sum_mu_y = vec![0.0; nat];
        let mut mu_q_sum = vec![0.0; nat];
        for s in 0..nshell {
            let atom = shell_atoms[s];
            sum_x[atom] += dq_x[s];
            sum_y[atom] += dq_y[s];
            sum_mu_x[atom] += mu[s] * dq_x[s];
            sum_mu_y[atom] += mu[s] * dq_y[s];
            mu_q_sum[atom] += mu[s] * q[s];
        }
        let mut d2v_first = vec![0.0; nshell];
        for t in 0..nshell {
            let atom = shell_atoms[t];
            let s2 = d2switch_first_order_dq(q_atom[atom], kdis, kx, ks);
            let mut acc = mu[t] * s2 * sum_x[atom] * sum_y[atom];
            if options.include_first_order_onsite_switch_derivative {
                let s3 = d3switch_first_order_dq(q_atom[atom], kdis, kx, ks);
                acc += s2 * (sum_mu_x[atom] * sum_y[atom] + sum_mu_y[atom] * sum_x[atom])
                    + mu_q_sum[atom] * s3 * sum_x[atom] * sum_y[atom];
            }
            d2v_first[t] += acc;
        }
        Some(d2v_first)
    } else {
        None
    };

    // GCHANNEL: dispersion.d4_scf
    let d4 = if options.include_d4 {
        d4_d2v_shell_bilinear(potential, state, dq_x, dq_y)?
    } else {
        None
    };

    Ok(ChargeSecondResponseVectors {
        charge_orders: if any_charge { Some(d2v) } else { None },
        first_order,
        d4,
    })
}

/// The NATIVE BILINEAR third-derivative kernel
/// `g[X, Y] = ∂²F/∂P²[X, Y] = ∂_s∂_t G[P + sX + tY]` at `s = t = 0` for two
/// SYMMETRIC density directions (theory §4; design §5 calls this the
/// NATIVELY BILINEAR version of `restricted_g_matrix`).
///
/// `restricted_g_bilinear(·, X, X)` is [`restricted_g_matrix`]`(·, X)` — the
/// diagonal arm is left bit-identical and is NOT routed through this function.
/// The two are tied together by the polarization identity
/// `g[X,Y] = ¼(g[X+Y,X+Y] − g[X−Y,X−Y])`, which the tests assert per channel
/// at `1e-12`; the `X ↔ Y` symmetry is likewise ASSERTED, never imposed (the
/// build below is written non-symmetrically, one term per direction).
///
/// The unified exchange arm follows from the same two exact identities as the
/// diagonal build, polarized:
///
/// ```text
///   G_exch[P] = direct(P; q(P)) + vsh(P),   direct affine in q, vsh pure quadratic
///   g_x[X,Y]  = [direct(X; q+dq_y) − direct(X; q)]      (X in the density slot, Y through q)
///             + [direct(Y; q+dq_x) − direct(Y; q)]      (the mirror term)
///             + [vsh(X+Y) − vsh(X) − vsh(Y)]            (= 2·vsh_bilinear(X,Y))
/// ```
///
/// at `X = Y` this is `2[direct(X;q+dq) − direct(X;q)] + 2 vsh(X)`, exactly the
/// diagonal build.
pub(crate) fn restricted_g_bilinear(
    state: &ElectronicState,
    potential: &GeneratedSccPotential,
    options: &GeneratedScfOptions,
    x_sym: &Matrix,
    y_sym: &Matrix,
) -> Result<Matrix> {
    restricted_g_bilinear_sectors(
        state,
        potential,
        options,
        x_sym,
        y_sym,
        crate::hessian::cpscf::KernelSectors::All,
    )
}

/// [`restricted_g_bilinear`] restricted to a family sector. `PairLocalOnly`
/// leaves the unified-exchange arm out entirely — the `g_pl` of theory §33.2,
/// which the magnetic fourth order needs where a `B`-derivative acts through
/// the Mulliken PHASE: the pair-local families see `B` that way, the exchange
/// sees it through the metric slots, and one `g` cannot serve both. The
/// diagonal arm is untouched, so `All` is bit-identical to the plain entry.
pub(crate) fn restricted_g_bilinear_sectors(
    state: &ElectronicState,
    potential: &GeneratedSccPotential,
    options: &GeneratedScfOptions,
    x_sym: &Matrix,
    y_sym: &Matrix,
    sectors: crate::hessian::cpscf::KernelSectors,
) -> Result<Matrix> {
    let x_scale = polarization_scale(x_sym.max_abs());
    let y_scale = polarization_scale(y_sym.max_abs());
    let x_unit = unit_direction(x_sym, x_scale);
    let y_unit = unit_direction(y_sym, y_scale);
    let (x_sym, y_sym) = (x_unit.as_ref(), y_unit.as_ref());
    let overlap = &potential.overlap;
    let ao_shell = &potential.ao_shell;
    let nshell = potential.reference_shell_populations.len();
    let nao = x_sym.nrows();
    if y_sym.nrows() != nao || y_sym.ncols() != nao || x_sym.ncols() != nao {
        return Err(GxtbError::DimensionMismatch {
            context: "restricted_g_bilinear: density directions".to_string(),
            expected: format!("two {nao}x{nao} matrices"),
            actual: format!(
                "{}x{} and {}x{}",
                x_sym.nrows(),
                x_sym.ncols(),
                y_sym.nrows(),
                y_sym.ncols()
            ),
        });
    }
    let zero_reference = vec![0.0; nshell];
    let dq_x = mulliken_shell_charges(&zero_reference, x_sym, overlap, ao_shell)?;
    let dq_y = mulliken_shell_charges(&zero_reference, y_sym, overlap, ao_shell)?;

    let vectors = charge_d2v_bilinear(state, potential, options, &dq_x, &dq_y)?;
    let mut g = Matrix::zeros(nao, nao);
    add_cpcmx_restoring_density_response(state, potential, &[&dq_x, &dq_y], &mut g)?;
    add_density_head_response(state, potential, &[x_sym, y_sym], &mut g)?;

    if let Some(d2v) = vectors.charge_orders.as_ref() {
        let mut fock = Matrix::zeros(nao, nao);
        add_shell_potential_to_ao(&mut fock, overlap, ao_shell, d2v)?;
        g.add_assign(&fock)?;
    }
    if let Some(d2v_first) = vectors.first_order.as_ref() {
        let mut fock = Matrix::zeros(nao, nao);
        if options.use_population_sign_for_first_order_onsite_potential_ao_mapping {
            add_shell_population_potential_to_ao(&mut fock, overlap, ao_shell, d2v_first)?;
        } else {
            add_shell_potential_to_ao(&mut fock, overlap, ao_shell, d2v_first)?;
        }
        g.add_assign(&fock)?;
    }
    if let Some(d2v_d4) = vectors.d4.as_ref() {
        let mut fock = Matrix::zeros(nao, nao);
        if potential.use_population_sign_for_charge_potential_ao_mapping {
            add_shell_population_potential_to_ao(&mut fock, overlap, ao_shell, d2v_d4)?;
        } else {
            add_shell_potential_to_ao(&mut fock, overlap, ao_shell, d2v_d4)?;
        }
        g.add_assign(&fock)?;
    }

    // --- Unified exchange, polarized (module docs above). --------------------
    // The SAME four registry ids and the SAME single `kfock` code path as the
    // diagonal build; the markers are repeated here because the scraper reads
    // the branches that implement a channel, and this branch implements them.
    // GCHANNEL: exchange.unified
    // GCHANNEL: exchange.mfx
    // GCHANNEL: exchange.bocorr
    // GCHANNEL: exchange.ofx
    if sectors.includes_exchange()
        && options.include_ofx
        && let Some(base_density) = state.density.as_ref()
    {
        let q_base = mulliken_shell_charges(
            &potential.reference_shell_populations,
            base_density,
            overlap,
            ao_shell,
        )?;
        // Same typed refusal as the diagonal build: an absent
        // kernel would otherwise drop the whole polarized exchange arm and
        // still return `Ok`.
        require_unified_exchange_inputs(potential, &q_base, "restricted g[X,Y]")?;
        let q_plus_x: Vec<f64> = q_base.iter().zip(dq_x.iter()).map(|(q, d)| q + d).collect();
        let q_plus_y: Vec<f64> = q_base.iter().zip(dq_y.iter()).map(|(q, d)| q + d).collect();
        let mut sum = x_sym.clone();
        sum.add_assign(y_sym)?;
        let components = |density: &Matrix, charges: &[f64]| -> Result<_> {
            unified_exchange_components_or_refuse(potential, density, charges, "restricted g[X,Y]")
        };
        let x_base = components(x_sym, &q_base)?;
        let x_shift = components(x_sym, &q_plus_y)?;
        let y_base = components(y_sym, &q_base)?;
        let y_shift = components(y_sym, &q_plus_x)?;
        let sum_base = components(&sum, &q_base)?;
        let mut exchange = x_shift.direct_fock;
        exchange.add_scaled_assign(&x_base.direct_fock, -1.0)?;
        exchange.add_assign(&y_shift.direct_fock)?;
        exchange.add_scaled_assign(&y_base.direct_fock, -1.0)?;
        // 2·vsh_bilinear(X,Y) = vsh(X+Y) − vsh(X) − vsh(Y) (vsh(0) = 0).
        exchange.add_assign(&sum_base.lambda_response_fock)?;
        exchange.add_scaled_assign(&x_base.lambda_response_fock, -1.0)?;
        exchange.add_scaled_assign(&y_base.lambda_response_fock, -1.0)?;
        g.add_assign(&exchange)?;
    }

    g.symmetrize();
    Ok(restore_response_scale(g, x_scale, y_scale))
}

/// The D4 pairwise second-response shell vector `d²v[dq,dq]` (module map);
/// `None` when the potential carries no D4 model.
pub(crate) fn d4_d2v_shell(
    potential: &GeneratedSccPotential,
    state: &ElectronicState,
    dq_shell: &[f64],
) -> Result<Option<Vec<f64>>> {
    // D4-specific bundle access; a DFT-D5 model adds its own arm via
    // `crate::formula::DispersionSpec` and its own
    // `DispersionThirdDerivatives` impl (below for D4-S-rev).
    let Some(d4_bundle) = potential.d4srev() else {
        return Ok(None);
    };
    if d4_bundle.frequencies.is_none() || d4_bundle.reference_tables.is_none() {
        return Ok(None);
    }
    let Some(base_q_atom) = state.atomic_charges.as_ref() else {
        return Ok(None);
    };
    let molecule = &potential.molecule;
    let nat = molecule.len();
    let nshell = potential.shell_atoms.len();
    let dq_atom = mulliken_atomic_charges(dq_shell, &potential.shell_atoms, nat)?;
    let d2v_atom = d4_bundle.scf_charge_second_response(
        molecule,
        &potential.parameters,
        base_q_atom,
        &dq_atom,
    )?;
    let mut d2v_shell = vec![0.0; nshell];
    for (shell, &atom) in potential.shell_atoms.iter().enumerate() {
        d2v_shell[shell] = d2v_atom[atom];
    }
    Ok(Some(d2v_shell))
}

/// [`d4_d2v_shell`] with two INDEPENDENT charge directions — the D4 arm of
/// [`charge_d2v_bilinear`]. `None` when the potential carries no D4 model.
pub(crate) fn d4_d2v_shell_bilinear(
    potential: &GeneratedSccPotential,
    state: &ElectronicState,
    dq_shell_x: &[f64],
    dq_shell_y: &[f64],
) -> Result<Option<Vec<f64>>> {
    let Some(d4_bundle) = potential.d4srev() else {
        return Ok(None);
    };
    if d4_bundle.frequencies.is_none() || d4_bundle.reference_tables.is_none() {
        return Ok(None);
    }
    let Some(base_q_atom) = state.atomic_charges.as_ref() else {
        return Ok(None);
    };
    let molecule = &potential.molecule;
    let nat = molecule.len();
    let nshell = potential.shell_atoms.len();
    let dq_atom_x = mulliken_atomic_charges(dq_shell_x, &potential.shell_atoms, nat)?;
    let dq_atom_y = mulliken_atomic_charges(dq_shell_y, &potential.shell_atoms, nat)?;
    let d2v_atom = d4srev_scf_charge_bilinear_response(
        d4_bundle,
        molecule,
        &potential.parameters,
        base_q_atom,
        &dq_atom_x,
        &dq_atom_y,
    )?;
    let mut d2v_shell = vec![0.0; nshell];
    for (shell, &atom) in potential.shell_atoms.iter().enumerate() {
        d2v_shell[shell] = d2v_atom[atom];
    }
    Ok(Some(d2v_shell))
}

/// The image set and pair cutoff of the D4 SCF charge channel on
/// `molecule`: under PBC the lattice translations of the periodic
/// SCF potential (`d4srev_pairwise_scf_energy_potential_images`) and of its
/// second-order kernel (`hessian::cpscf_kernel_misc`), so the third (here)
/// and fourth (`response::fourth_kernel`) charge derivatives differentiate
/// the SAME lattice sum; for a molecule the
/// single home image with no cutoff, which reproduces the former `iat != jat`
/// pair loop operation for operation (bit-identical).
pub(crate) fn d4_charge_channel_images(
    molecule: &Molecule,
) -> Result<(Vec<crate::periodic::LatticeImage>, f64)> {
    Ok(match molecule.cell() {
        Some(cell) => (
            crate::periodic::lattice_translations_within(
                cell,
                crate::formula::D4_SCF_PAIR_CUTOFF,
                crate::periodic::pair_margin(cell, molecule.atoms()),
            )?,
            crate::formula::D4_SCF_PAIR_CUTOFF,
        ),
        None => (
            vec![crate::periodic::LatticeImage {
                n: [0, 0, 0],
                translation: [0.0; 3],
            }],
            f64::INFINITY,
        ),
    })
}

/// The in-range distances `|r_i − r_j + T|` of the ordered pair `(iat, jat)`
/// over `images`: the home self-pair is skipped (an atom does not disperse
/// with itself), a SELF-IMAGE (`iat == jat`, `T ≠ 0`) is kept — the periodic
/// energy `½ Σ_T dispmat(|T|) Σ c6 w_A w_A` is the same generic pair formula
/// with `j = A`, and its third charge derivative `w‴w + 3w″w′` is what the
/// generic bracket gives at `j = A`.
pub(crate) fn d4_pair_image_distances(
    positions: &[[f64; 3]],
    iat: usize,
    jat: usize,
    images: &[crate::periodic::LatticeImage],
    cutoff: f64,
) -> Vec<f64> {
    let rij = [
        positions[iat][0] - positions[jat][0],
        positions[iat][1] - positions[jat][1],
        positions[iat][2] - positions[jat][2],
    ];
    images
        .iter()
        .filter(|image| !(iat == jat && image.is_home()))
        .filter_map(|image| {
            let t = image.translation;
            let shifted = [rij[0] + t[0], rij[1] + t[1], rij[2] + t[2]];
            let r = (shifted[0] * shifted[0] + shifted[1] * shifted[1] + shifted[2] * shifted[2])
                .sqrt();
            (r > 1.0e-14 && r <= cutoff).then_some(r)
        })
        .collect()
}

/// The BILINEAR polarization of
/// [`DispersionThirdDerivatives::scf_charge_second_response`] for D4-S-rev:
/// the pairwise reference weights `W = G(CN)·ζ(q)` (CN frozen under a density
/// perturbation) contracted with TWO independent atomic charge responses,
///
/// ```text
///   d²v_A[x,y] = Σ_j Σ_refs dispmat·c6 ·
///                [ d³w_A x_A y_A w_j
///                + d²w_A (x_A y_j + y_A x_j) dw_j
///                + dw_A d²w_j x_j y_j ]
/// ```
///
/// which collapses to the diagonal form at `x = y`. Written as a FREE function
/// rather than a second trait method because `crate::formula` (where
/// `DispersionThirdDerivatives` lives) is outside this stage's edit surface,
/// and as a SEPARATE body rather than a shared one because the diagonal
/// `scf_charge_second_response` must stay bit-identical (`2·a·b` and
/// `a·(b + b)` are not the same `f64` expression).
fn d4srev_scf_charge_bilinear_response(
    bundle: &D4SRevBundle,
    molecule: &Molecule,
    parameter_store: &ParameterStore,
    base_charges: &[f64],
    dq_atom_x: &[f64],
    dq_atom_y: &[f64],
) -> Result<Vec<f64>> {
    let frequencies = bundle
        .frequencies
        .as_ref()
        .ok_or_else(|| GxtbError::MissingParameter("d4 frequencies".to_string()))?;
    let reference_tables = bundle
        .reference_tables
        .as_ref()
        .ok_or_else(|| GxtbError::MissingParameter("d4 reference tables".to_string()))?;
    let params = &bundle.parameters;
    let base_q_atom = base_charges;
    let nat = molecule.len();
    let coordination =
        crate::coordination::d4_erf_coordination_numbers(parameter_store, molecule, 7.5, 40.0)?;
    let positions: Vec<[f64; 3]> = molecule.atoms().iter().map(|atom| atom.position).collect();
    let numbers = molecule.atomic_numbers();
    let tables: Vec<&crate::formula::D4ElementReferenceTable> = numbers
        .iter()
        .map(|&z| {
            reference_tables
                .iter()
                .find(|table| table.atomic_number == z)
                .ok_or_else(|| GxtbError::MissingParameter(format!("D4 reference table for Z={z}")))
        })
        .collect::<Result<_>>()?;

    const GWCUT: f64 = 1.0e-7;
    // PBC: the lattice sum of the SCF potential (see `d4_charge_channel_images`).
    let (images, cutoff) = d4_charge_channel_images(molecule)?;
    let mut d2v_atom = vec![0.0; nat];
    for iat in 0..nat {
        for jat in 0..nat {
            let distances = d4_pair_image_distances(&positions, iat, jat, &images, cutoff);
            if distances.is_empty() {
                continue;
            }
            let r4r2_i = tables[iat]
                .states
                .first()
                .map(|state| state.r4r2)
                .unwrap_or(0.0);
            let r4r2_j = tables[jat]
                .states
                .first()
                .map(|state| state.r4r2)
                .unwrap_or(0.0);
            let rdamp = (3.0 * r4r2_i * r4r2_j).sqrt();
            let weights_i =
                crate::formula::d4srev::d4srev_pairwise_reference_weights_second_derivatives(
                    coordination.values[iat],
                    base_q_atom[iat],
                    tables[iat],
                    numbers[jat],
                );
            let weights_j =
                crate::formula::d4srev::d4srev_pairwise_reference_weights_second_derivatives(
                    coordination.values[jat],
                    base_q_atom[jat],
                    tables[jat],
                    numbers[iat],
                );
            let thirds_i = crate::formula::d4srev::d4srev_pairwise_reference_weight_thirds(
                coordination.values[iat],
                base_q_atom[iat],
                tables[iat],
                numbers[jat],
            );
            // The r-independent reference integrals, once per ordered pair
            // rather than once per image.
            let mut references = Vec::new();
            for (iref, state_i) in tables[iat].states.iter().enumerate() {
                for (jref, state_j) in tables[jat].states.iter().enumerate() {
                    let wi = &weights_i[iref];
                    let wj = &weights_j[jref];
                    if wi.weight.abs() * wj.weight.abs() < GWCUT {
                        continue;
                    }
                    let ref_c6 = crate::formula::d4_dynamic_polarizability_integral(
                        frequencies,
                        &state_i.polarizability,
                        &state_j.polarizability,
                    )?;
                    references.push((iref, jref, ref_c6));
                }
            }
            for &r in &distances {
                let damp = crate::formula::d4srev::d4_screened_damping(r, rdamp, *params);
                let dispmat_scale =
                    -(params.base.s6 * damp.inv_reff6 + params.base.s8 * damp.inv_reff8);
                for &(iref, jref, ref_c6) in &references {
                    let wi = &weights_i[iref];
                    let wj = &weights_j[jref];
                    let dispmat = dispmat_scale * ref_c6;
                    d2v_atom[iat] += dispmat
                        * (thirds_i[iref].d_q3 * dq_atom_x[iat] * dq_atom_y[iat] * wj.weight
                            + wi.d_q2
                                * (dq_atom_x[iat] * dq_atom_y[jat]
                                    + dq_atom_y[iat] * dq_atom_x[jat])
                                * wj.d_q
                            + wi.d_q * wj.d_q2 * dq_atom_x[jat] * dq_atom_y[jat]);
                }
            }
        }
    }
    Ok(d2v_atom)
}

/// The D4-S-rev third-derivative hook (module docs, D4 SCF charge channel):
/// the pairwise weights `W = G(CN)·ζ(q)` with the CN frozen under a density
/// perturbation, contracted twice with the atomic charge response.
impl DispersionThirdDerivatives for D4SRevBundle {
    fn scf_charge_second_response(
        &self,
        molecule: &Molecule,
        parameter_store: &ParameterStore,
        base_charges: &[f64],
        dq_atom: &[f64],
    ) -> Result<Vec<f64>> {
        let frequencies = self
            .frequencies
            .as_ref()
            .ok_or_else(|| GxtbError::MissingParameter("d4 frequencies".to_string()))?;
        let reference_tables = self
            .reference_tables
            .as_ref()
            .ok_or_else(|| GxtbError::MissingParameter("d4 reference tables".to_string()))?;
        let params = &self.parameters;
        let base_q_atom = base_charges;
        let nat = molecule.len();
        let coordination =
            crate::coordination::d4_erf_coordination_numbers(parameter_store, molecule, 7.5, 40.0)?;
        let positions: Vec<[f64; 3]> = molecule.atoms().iter().map(|atom| atom.position).collect();
        let numbers = molecule.atomic_numbers();
        let tables: Vec<&crate::formula::D4ElementReferenceTable> = numbers
            .iter()
            .map(|&z| {
                reference_tables
                    .iter()
                    .find(|table| table.atomic_number == z)
                    .ok_or_else(|| {
                        GxtbError::MissingParameter(format!("D4 reference table for Z={z}"))
                    })
            })
            .collect::<Result<_>>()?;

        const GWCUT: f64 = 1.0e-7;
        // PBC: the lattice sum of the SCF potential (see
        // `d4_charge_channel_images`).
        let (images, cutoff) = d4_charge_channel_images(molecule)?;
        let mut d2v_atom = vec![0.0; nat];
        for iat in 0..nat {
            for jat in 0..nat {
                let distances = d4_pair_image_distances(&positions, iat, jat, &images, cutoff);
                if distances.is_empty() {
                    continue;
                }
                let r4r2_i = tables[iat]
                    .states
                    .first()
                    .map(|state| state.r4r2)
                    .unwrap_or(0.0);
                let r4r2_j = tables[jat]
                    .states
                    .first()
                    .map(|state| state.r4r2)
                    .unwrap_or(0.0);
                let rdamp = (3.0 * r4r2_i * r4r2_j).sqrt();
                let weights_i =
                    crate::formula::d4srev::d4srev_pairwise_reference_weights_second_derivatives(
                        coordination.values[iat],
                        base_q_atom[iat],
                        tables[iat],
                        numbers[jat],
                    );
                let weights_j =
                    crate::formula::d4srev::d4srev_pairwise_reference_weights_second_derivatives(
                        coordination.values[jat],
                        base_q_atom[jat],
                        tables[jat],
                        numbers[iat],
                    );
                let thirds_i = crate::formula::d4srev::d4srev_pairwise_reference_weight_thirds(
                    coordination.values[iat],
                    base_q_atom[iat],
                    tables[iat],
                    numbers[jat],
                );
                let mut references = Vec::new();
                for (iref, state_i) in tables[iat].states.iter().enumerate() {
                    for (jref, state_j) in tables[jat].states.iter().enumerate() {
                        let wi = &weights_i[iref];
                        let wj = &weights_j[jref];
                        if wi.weight.abs() * wj.weight.abs() < GWCUT {
                            continue;
                        }
                        let ref_c6 = crate::formula::d4_dynamic_polarizability_integral(
                            frequencies,
                            &state_i.polarizability,
                            &state_j.polarizability,
                        )?;
                        references.push((iref, jref, ref_c6));
                    }
                }
                for &r in &distances {
                    let damp = crate::formula::d4srev::d4_screened_damping(r, rdamp, *params);
                    let dispmat_scale =
                        -(params.base.s6 * damp.inv_reff6 + params.base.s8 * damp.inv_reff8);
                    for &(iref, jref, ref_c6) in &references {
                        let wi = &weights_i[iref];
                        let wj = &weights_j[jref];
                        let dispmat = dispmat_scale * ref_c6;
                        d2v_atom[iat] += dispmat
                            * (thirds_i[iref].d_q3 * dq_atom[iat] * dq_atom[iat] * wj.weight
                                + 2.0 * wi.d_q2 * dq_atom[iat] * wj.d_q * dq_atom[jat]
                                + wi.d_q * wj.d_q2 * dq_atom[jat] * dq_atom[jat]);
                    }
                }
            }
        }
        Ok(d2v_atom)
    }
}

// ---------------------------------------------------------------------------
// The UNRESTRICTED (spin-resolved) arms `g_σ[X, Y]` (the 2n+1/2n+2 assembly)
// ---------------------------------------------------------------------------

/// One direction of the UNRESTRICTED density space: a symmetric AO matrix per
/// spin channel. Borrowed — every caller already owns the two blocks.
#[derive(Clone, Copy, Debug)]
pub(crate) struct SpinDensities<'a> {
    /// The `α` block.
    pub alpha: &'a Matrix,
    /// The `β` block.
    pub beta: &'a Matrix,
}

impl SpinDensities<'_> {
    /// `X^α + X^β` — the TOTAL direction every charge-family channel sees.
    pub(super) fn total(&self) -> Result<Matrix> {
        let mut total = self.alpha.clone();
        total.add_assign(self.beta)?;
        Ok(total)
    }

    fn check_square(&self, nao: usize, what: &str) -> Result<()> {
        for (block, spin) in [(self.alpha, "α"), (self.beta, "β")] {
            if block.nrows() != nao || block.ncols() != nao {
                return Err(GxtbError::DimensionMismatch {
                    context: format!("unrestricted g: {what} ({spin})"),
                    expected: format!("{nao}x{nao}"),
                    actual: format!("{}x{}", block.nrows(), block.ncols()),
                });
            }
        }
        Ok(())
    }
}

/// Map the grouped charge/D4 `d²v` shell vectors onto an AO Fock with the
/// production per-group sign flags.
///
/// The restricted builds ([`restricted_g_matrix`], [`restricted_g_bilinear`])
/// deliberately do NOT route through this helper: they are the production
/// closed-shell path and must stay bit-identical, and `f64` addition into a
/// separately-zeroed accumulator is a different expression from addition into
/// the running one. The unrestricted arms below, which are new, share it.
fn charge_d2v_to_ao(
    potential: &GeneratedSccPotential,
    options: &GeneratedScfOptions,
    vectors: &ChargeSecondResponseVectors,
    nao: usize,
) -> Result<Matrix> {
    let overlap = &potential.overlap;
    let ao_shell = &potential.ao_shell;
    let mut out = Matrix::zeros(nao, nao);
    if let Some(d2v) = vectors.charge_orders.as_ref() {
        let mut fock = Matrix::zeros(nao, nao);
        add_shell_potential_to_ao(&mut fock, overlap, ao_shell, d2v)?;
        out.add_assign(&fock)?;
    }
    if let Some(d2v_first) = vectors.first_order.as_ref() {
        let mut fock = Matrix::zeros(nao, nao);
        if options.use_population_sign_for_first_order_onsite_potential_ao_mapping {
            add_shell_population_potential_to_ao(&mut fock, overlap, ao_shell, d2v_first)?;
        } else {
            add_shell_potential_to_ao(&mut fock, overlap, ao_shell, d2v_first)?;
        }
        out.add_assign(&fock)?;
    }
    if let Some(d2v_d4) = vectors.d4.as_ref() {
        let mut fock = Matrix::zeros(nao, nao);
        if potential.use_population_sign_for_charge_potential_ao_mapping {
            add_shell_population_potential_to_ao(&mut fock, overlap, ao_shell, d2v_d4)?;
        } else {
            add_shell_potential_to_ao(&mut fock, overlap, ao_shell, d2v_d4)?;
        }
        out.add_assign(&fock)?;
    }
    Ok(out)
}

/// The base TOTAL shell charges `q(P^α + P^β)` the exchange arms shift around.
fn unrestricted_base_shell_charges(
    potential: &GeneratedSccPotential,
    base: SpinDensities<'_>,
) -> Result<Vec<f64>> {
    let base_total = base.total()?;
    mulliken_shell_charges(
        &potential.reference_shell_populations,
        &base_total,
        &potential.overlap,
        &potential.ao_shell,
    )
}

/// The UNRESTRICTED third-derivative kernel, DIAGONAL arm:
///
/// ```text
///   g_σ[D, D] = Σ_{τ,υ} ∂²F_σ/∂P_τ∂P_υ [D^τ, D^υ],   σ, τ, υ ∈ {α, β}
/// ```
///
/// for one spin-resolved direction `D = (D^α, D^β)` at the converged
/// `base = (P^α, P^β)`. The closed-form replacement for a density-direction
/// second difference of [`crate::hessian::cpscf_uhf::unrestricted_spin_g_focks`]
/// — the UHF sibling of [`restricted_g_matrix`], derived channel by channel:
///
/// - **charge family + D4 SCF charge** — every one of these terms depends on
///   `P` ONLY through the TOTAL Mulliken charges `q(P^α + P^β)`, and
///   `∂q/∂P^α = ∂q/∂P^β = M` (the same map). So
///   `F^charge_σ = A[v(q)]` with `v = ∂E/∂q` and `A` the (spin-free) shell →
///   AO map, hence
///   `∂²F^charge_σ/∂P_τ∂P_υ[D^τ, D^υ] = A[ (∂³E/∂q³)[M D^tot, M D^tot] ]`,
///   IDENTICAL for both spins. Fold the two blocks into `D^tot` and reuse
///   [`charge_d2v_vectors`] unchanged.
/// - **spin polarization** — `E_spin = ½ mᵀ W m` is EXACTLY quadratic in the
///   shell magnetization `m` and `m` is linear in `(P^α, P^β)`, so
///   `F_spin,σ = ±A_pop[W m]` is LINEAR in the densities and
///   `∂²F_spin/∂P² = 0` identically. There is no branch below, and no
///   `GCHANNEL` marker, because there is no term.
/// - **unified exchange** — production couples the spins as
///   `F^x_σ = 2·direct(P^σ; q(P^tot)) + 2·[vsh(P^α) + vsh(P^β)]`
///   ([`crate::hessian::cpscf_uhf::unrestricted_spin_g_focks`], after the
///   total-density breakdown piece cancels against the `−K_uni[P^tot]` swap).
///   `direct` is LINEAR in its density slot and AFFINE in `q`, and `vsh` is a
///   pure QUADRATIC form in its density slot (the two exact identities the
///   restricted build already uses), so the whole per-spin exchange Fock is a
///   quadratic polynomial in `(P^α, P^β)` and
///
///   ```text
///     g^x_σ[D,D] = 4·[direct(D^σ; q + dq^tot) − direct(D^σ; q)]
///                + 4·[vsh(D^α) + vsh(D^β)]          (the SAME block in both spins)
///   ```
///
/// At `P^α = P^β = P/2`, `D^α = D^β = D/2` this reduces term for term to
/// [`restricted_g_matrix`] (`4·½ = 2` on the direct arm, `4·2·¼ = 2` on the
/// `vsh` arm) — asserted by the tests, not assumed.
///
/// Production `β` contracts two INDEPENDENT legs and therefore calls
/// [`unrestricted_g_bilinear`]; this diagonal arm is the reduction that
/// bilinear must collapse onto at `X = Y`, the form the spin-Fock
/// finite-difference gate measures, AND the `Q`/`W` third-order term of the
/// open-shell (UHF-TDA) excited-state gradient
/// ([`crate::response::gradient`], which contracts a SINGLE direction
/// `(D^α, D^β)` and therefore wants this diagonal arm, not the bilinear one).
pub(crate) fn unrestricted_g_matrix(
    state: &ElectronicState,
    potential: &GeneratedSccPotential,
    options: &GeneratedScfOptions,
    base: SpinDensities<'_>,
    direction: SpinDensities<'_>,
) -> Result<(Matrix, Matrix)> {
    let overlap = &potential.overlap;
    let ao_shell = &potential.ao_shell;
    let nshell = potential.reference_shell_populations.len();
    let nao = overlap.nrows();
    base.check_square(nao, "base densities")?;
    direction.check_square(nao, "density direction")?;

    let d_total = direction.total()?;
    let zero_reference = vec![0.0; nshell];
    let dq = mulliken_shell_charges(&zero_reference, &d_total, overlap, ao_shell)?;

    // (1) The charge family and D4, on the TOTAL direction — spin-free, so
    //     the SAME matrix enters both spin blocks.
    // GCHANNEL: charge.third_onsite
    // GCHANNEL: charge.third_twobody
    // GCHANNEL: charge.fourth
    // GCHANNEL: charge.first_onsite
    // GCHANNEL: dispersion.d4_scf
    let vectors = charge_d2v_vectors(state, potential, options, &dq)?;
    let mut common = charge_d2v_to_ao(potential, options, &vectors, nao)?;
    add_cpcmx_restoring_density_response(state, potential, &[&dq, &dq], &mut common)?;
    let mut alpha = common.clone();
    let mut beta = common;
    add_density_head_spin_response(
        potential,
        base,
        &[direction, direction],
        &mut alpha,
        &mut beta,
    )?;

    // (2) The per-spin unified exchange swap (docs above). Four registry ids,
    //     one `kfock` code path, exactly as in the restricted build.
    // GCHANNEL: exchange.unified
    // GCHANNEL: exchange.mfx
    // GCHANNEL: exchange.bocorr
    // GCHANNEL: exchange.ofx
    if options.include_ofx {
        let q_base = unrestricted_base_shell_charges(potential, base)?;
        let q_plus: Vec<f64> = q_base.iter().zip(dq.iter()).map(|(q, d)| q + d).collect();
        // A typed refusal, never a silent skip: with `include_ofx` on, absent
        // exchange components would drop the WHOLE per-spin exchange arm and
        // still return a kernel that looks complete. All FOUR `g` builders now
        // route through the same two helpers, so they cannot
        // disagree about it — before that, three of the four skipped silently
        // while this comment claimed its sibling refused.
        require_unified_exchange_inputs(potential, &q_base, "unrestricted g[D,D]")?;
        let components = |density: &Matrix, charges: &[f64]| -> Result<_> {
            unified_exchange_components_or_refuse(
                potential,
                density,
                charges,
                "unrestricted g[D,D]",
            )
        };
        {
            let alpha_base = components(direction.alpha, &q_base)?;
            let alpha_plus = components(direction.alpha, &q_plus)?;
            let beta_base = components(direction.beta, &q_base)?;
            let beta_plus = components(direction.beta, &q_plus)?;
            // The λ-response (VSH) block is SHARED: production adds
            // `2 (vsh(P^α) + vsh(P^β))` to BOTH spin Focks.
            let mut shared = alpha_base.lambda_response_fock;
            shared.add_assign(&beta_base.lambda_response_fock)?;
            let mut direct_alpha = alpha_plus.direct_fock;
            direct_alpha.add_scaled_assign(&alpha_base.direct_fock, -1.0)?;
            let mut direct_beta = beta_plus.direct_fock;
            direct_beta.add_scaled_assign(&beta_base.direct_fock, -1.0)?;
            alpha.add_scaled_assign(&direct_alpha, 4.0)?;
            beta.add_scaled_assign(&direct_beta, 4.0)?;
            alpha.add_scaled_assign(&shared, 4.0)?;
            beta.add_scaled_assign(&shared, 4.0)?;
        }
    }

    // (3) The spin polarization channel contributes NOTHING (docs above).
    alpha.symmetrize();
    beta.symmetrize();
    Ok((alpha, beta))
}

/// The UNRESTRICTED third-derivative kernel, NATIVE BILINEAR arm
/// `g_σ[X, Y] = Σ_{τ,υ} ∂²F_σ/∂P_τ∂P_υ [X^τ, Y^υ]` for two INDEPENDENT
/// spin-resolved directions — what the `2n+1` `β` assembly needs, which
/// contracts `g[P^b, P^c]` with `b ≠ c`.
///
/// Every channel is the polarization of the corresponding quadratic form of
/// [`unrestricted_g_matrix`] (never a difference):
///
/// ```text
///   charge/D4 : (∂³E/∂q³)[M X^tot, M Y^tot]              (charge_d2v_bilinear)
///   exchange  : 2·{ direct(X^σ; q+dq_Y) − direct(X^σ; q)
///                 + direct(Y^σ; q+dq_X) − direct(Y^σ; q) }
///             + 2·Σ_τ [ vsh(X^τ + Y^τ) − vsh(X^τ) − vsh(Y^τ) ]   (shared)
///   spin      : 0
/// ```
///
/// Setting `X = Y` reproduces [`unrestricted_g_matrix`] term for term, and the
/// `X ↔ Y` symmetry is ASSERTED by the tests rather than imposed (the build is
/// written non-symmetrically, one term per direction).
pub(crate) fn unrestricted_g_bilinear(
    state: &ElectronicState,
    potential: &GeneratedSccPotential,
    options: &GeneratedScfOptions,
    base: SpinDensities<'_>,
    x: SpinDensities<'_>,
    y: SpinDensities<'_>,
) -> Result<(Matrix, Matrix)> {
    unrestricted_g_bilinear_sectors(
        state,
        potential,
        options,
        base,
        x,
        y,
        crate::hessian::cpscf::KernelSectors::All,
    )
}

/// [`unrestricted_g_bilinear`] restricted to a family sector — the
/// open-shell twin of [`restricted_g_bilinear_sectors`]. `PairLocalOnly`
/// leaves the per-spin unified-exchange arm out entirely (the `g^{pl,σ}` of
/// theory §33.5.4: the pair-local families reach `B` through the Mulliken
/// phase, the exchange through the metric slots, and one `g` cannot serve
/// both); the charge/D4 arm on the total directions is untouched, so `All`
/// is bit-identical to the plain entry.
pub(crate) fn unrestricted_g_bilinear_sectors(
    state: &ElectronicState,
    potential: &GeneratedSccPotential,
    options: &GeneratedScfOptions,
    base: SpinDensities<'_>,
    x: SpinDensities<'_>,
    y: SpinDensities<'_>,
    sectors: crate::hessian::cpscf::KernelSectors,
) -> Result<(Matrix, Matrix)> {
    let overlap = &potential.overlap;
    let ao_shell = &potential.ao_shell;
    let nshell = potential.reference_shell_populations.len();
    let nao = overlap.nrows();
    base.check_square(nao, "base densities")?;
    x.check_square(nao, "first density direction")?;
    y.check_square(nao, "second density direction")?;

    let x_scale = polarization_scale(x.alpha.max_abs().max(x.beta.max_abs()));
    let y_scale = polarization_scale(y.alpha.max_abs().max(y.beta.max_abs()));
    let xa = unit_direction(x.alpha, x_scale);
    let xb = unit_direction(x.beta, x_scale);
    let ya = unit_direction(y.alpha, y_scale);
    let yb = unit_direction(y.beta, y_scale);
    let x = SpinDensities {
        alpha: &xa,
        beta: &xb,
    };
    let y = SpinDensities {
        alpha: &ya,
        beta: &yb,
    };
    let x_total = x.total()?;
    let y_total = y.total()?;
    let zero_reference = vec![0.0; nshell];
    let dq_x = mulliken_shell_charges(&zero_reference, &x_total, overlap, ao_shell)?;
    let dq_y = mulliken_shell_charges(&zero_reference, &y_total, overlap, ao_shell)?;

    // (1) Charge family and D4 on the TOTAL directions — spin-free.
    // GCHANNEL: charge.third_onsite
    // GCHANNEL: charge.third_twobody
    // GCHANNEL: charge.fourth
    // GCHANNEL: charge.first_onsite
    // GCHANNEL: dispersion.d4_scf
    let vectors = charge_d2v_bilinear(state, potential, options, &dq_x, &dq_y)?;
    let mut common = charge_d2v_to_ao(potential, options, &vectors, nao)?;
    add_cpcmx_restoring_density_response(state, potential, &[&dq_x, &dq_y], &mut common)?;
    let mut alpha = common.clone();
    let mut beta = common;
    add_density_head_spin_response(potential, base, &[x, y], &mut alpha, &mut beta)?;

    // (2) The per-spin unified exchange swap, polarized.
    // GCHANNEL: exchange.unified
    // GCHANNEL: exchange.mfx
    // GCHANNEL: exchange.bocorr
    // GCHANNEL: exchange.ofx
    let q_base = unrestricted_base_shell_charges(potential, base)?;
    // The presence question is answered by the kernel INPUTS, not by a full
    // `kfock` build that is then dropped on the floor: the previous form paid
    // one extra exchange build out of every eleven this function performs
    // (measured: 99 builds per closed-shell-equivalent β tensor, 9 of them
    // discarded probes). Absent inputs under `include_ofx` are a REFUSAL, not
    // a skipped arm — this site used to fold the probe into the `if` condition
    // and drop the whole polarized exchange arm on `None`.
    if options.include_ofx && sectors.includes_exchange() {
        require_unified_exchange_inputs(potential, &q_base, "unrestricted g[X,Y]")?;
        let q_plus_x: Vec<f64> = q_base.iter().zip(dq_x.iter()).map(|(q, d)| q + d).collect();
        let q_plus_y: Vec<f64> = q_base.iter().zip(dq_y.iter()).map(|(q, d)| q + d).collect();
        let components = |density: &Matrix, charges: &[f64]| -> Result<_> {
            unified_exchange_components_or_refuse(
                potential,
                density,
                charges,
                "unrestricted g[X,Y]",
            )
        };
        // The λ-response (VSH) block is SHARED between the spins, so it must
        // be complete before either spin block takes it: accumulate both
        // per-spin pieces first, then add. Five `kfock` builds per spin —
        // `(X^σ, q)`, `(Y^σ, q)`, `(X^σ+Y^σ, q)`, `(X^σ, q+dq_Y)`,
        // `(Y^σ, q+dq_X)` — each used for every arm that needs it.
        let mut shared = Matrix::zeros(nao, nao);
        let mut direct_blocks = [Matrix::zeros(nao, nao), Matrix::zeros(nao, nao)];
        for (index, (x_spin, y_spin)) in [(x.alpha, y.alpha), (x.beta, y.beta)]
            .into_iter()
            .enumerate()
        {
            let x_base = components(x_spin, &q_base)?;
            let y_base = components(y_spin, &q_base)?;
            let mut sum = x_spin.clone();
            sum.add_assign(y_spin)?;
            let pair = components(&sum, &q_base)?;
            // 2 V(X^σ, Y^σ) = vsh(X^σ + Y^σ) − vsh(X^σ) − vsh(Y^σ).
            shared.add_assign(&pair.lambda_response_fock)?;
            shared.add_scaled_assign(&x_base.lambda_response_fock, -1.0)?;
            shared.add_scaled_assign(&y_base.lambda_response_fock, -1.0)?;
            // D₁(X^σ)[dq_Y] + D₁(Y^σ)[dq_X].
            let mut direct = components(x_spin, &q_plus_y)?.direct_fock;
            direct.add_scaled_assign(&x_base.direct_fock, -1.0)?;
            direct.add_assign(&components(y_spin, &q_plus_x)?.direct_fock)?;
            direct.add_scaled_assign(&y_base.direct_fock, -1.0)?;
            direct_blocks[index] = direct;
        }
        alpha.add_scaled_assign(&direct_blocks[0], 2.0)?;
        beta.add_scaled_assign(&direct_blocks[1], 2.0)?;
        alpha.add_scaled_assign(&shared, 2.0)?;
        beta.add_scaled_assign(&shared, 2.0)?;
    }

    // (3) The spin polarization channel contributes NOTHING.
    alpha.symmetrize();
    beta.symmetrize();
    Ok((
        restore_response_scale(alpha, x_scale, y_scale),
        restore_response_scale(beta, x_scale, y_scale),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::calculator::GxtbCalculator;
    use crate::molecule::{Atom, Molecule};
    use crate::parameters::ParameterStore;
    use crate::response::kernel::split_symmetric_antisymmetric;

    fn water() -> Molecule {
        Molecule::new(
            vec![
                Atom {
                    atomic_number: 8,
                    position: [0.0, 0.0, -0.143225],
                },
                Atom {
                    atomic_number: 1,
                    position: [0.0, 1.489554, 1.136548],
                },
                Atom {
                    atomic_number: 1,
                    position: [0.0, -1.489554, 1.136548],
                },
            ],
            0,
        )
        .expect("water molecule")
    }

    fn random_symmetric(n: usize, seed: u64) -> Matrix {
        let mut state = seed.max(1);
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state as f64 / u64::MAX as f64) - 0.5
        };
        let mut m = Matrix::zeros(n, n);
        for r in 0..n {
            for c in 0..n {
                m[(r, c)] = 0.1 * next();
            }
        }
        let (sym, _) = split_symmetric_antisymmetric(&m);
        sym
    }

    /// The analytic `g[D,D]` equals the second central density-direction
    /// difference of the PRODUCTION nonlinear Fock (the construction it
    /// replaced). The difference is exact for the polynomial charge orders,
    /// so with the switch/D4/exchange channels present a small-step sweep
    /// must converge onto the analytic value.
    #[test]
    fn analytic_g_matches_second_difference_of_production_fock() {
        let calculator =
            GxtbCalculator::new(ParameterStore::from_path("data/parameters").expect("parameters"));
        let mut options = GeneratedScfOptions::default();
        options.include_derivative_buffers = false;
        let mut generated = calculator
            .generate_scf_state(&water(), options.clone())
            .expect("water SCF");
        let density = generated.electronic_state.density.clone().expect("density");
        let n = density.nrows();
        let d_sym = random_symmetric(n, 91);
        let analytic = {
            let state = &generated.electronic_state;
            restricted_g_matrix(state, &generated.scc_potential, &options, &d_sym)
                .expect("analytic g")
        };
        let mut best = f64::INFINITY;
        for eps in [1.0e-3, 3.0e-4, 1.0e-4] {
            let mut plus = density.clone();
            plus.add_scaled_assign(&d_sym, eps).expect("plus");
            let mut minus = density.clone();
            minus.add_scaled_assign(&d_sym, -eps).expect("minus");
            let (_, f_plus) = generated
                .scc_potential
                .nonlinear_energy_and_fock(&plus)
                .expect("F(+)");
            let (_, f_zero) = generated
                .scc_potential
                .nonlinear_energy_and_fock(&density)
                .expect("F(0)");
            let (_, f_minus) = generated
                .scc_potential
                .nonlinear_energy_and_fock(&minus)
                .expect("F(−)");
            let mut fd = f_plus;
            fd.add_scaled_assign(&f_zero, -2.0).expect("acc");
            fd.add_assign(&f_minus).expect("acc");
            let fd = fd.scaled(1.0 / (eps * eps));
            let mut worst = 0.0_f64;
            for r in 0..n {
                for c in 0..n {
                    worst = worst.max((analytic[(r, c)] - fd[(r, c)]).abs());
                }
            }
            eprintln!("g[D,D] eps={eps:.1e} max|analytic-fd|={worst:.3e}");
            best = best.min(worst);
        }
        assert!(
            best < 1.0e-7,
            "analytic g[D,D] != production second difference: best {best:.3e}"
        );
        assert!(analytic.rms() > 1.0e-10, "g ~zero (vacuous test)");
    }

    /// Options with EVERY third-order channel off except `channel`
    /// (`"all"` = the production set). Only the `include_*` switches move —
    /// the converged state (γ3, τ3, γ4, μ, the D4 bundle) is the production
    /// one, so a channel can be isolated without a second SCF.
    fn channel_options(base: &GeneratedScfOptions, channel: &str) -> GeneratedScfOptions {
        let mut options = base.clone();
        if channel == "all" {
            // The production set PLUS the γ3-onsite branch, which is off by
            // default — otherwise that channel is never exercised at all.
            options.include_third_order_onsite_charge = true;
            return options;
        }
        options.include_third_order_onsite_charge = false;
        options.include_third_order_charge = false;
        options.include_fourth_order_charge = false;
        options.include_first_order_onsite_charge = false;
        options.include_d4 = false;
        options.include_ofx = false;
        match channel {
            "charge.third_onsite" => options.include_third_order_onsite_charge = true,
            "charge.third_twobody" => options.include_third_order_charge = true,
            "charge.fourth" => options.include_fourth_order_charge = true,
            "charge.first_onsite" => options.include_first_order_onsite_charge = true,
            "dispersion.d4_scf" => options.include_d4 = true,
            "exchange.unified" => options.include_ofx = true,
            other => panic!("unknown third-order channel {other}"),
        }
        options
    }

    /// design §4 / theory §4 gate (d): PER CHANNEL, the native bilinear
    /// `g[X,Y]` satisfies the polarization identity
    /// `g[X,Y] = ¼(g[X+Y,X+Y] − g[X−Y,X−Y])` against the PRODUCTION diagonal
    /// `restricted_g_matrix`, and is symmetric under `X ↔ Y` — asserted, not
    /// imposed (the build adds one direction-specific term per leg).
    #[test]
    fn bilinear_g_matches_the_polarization_identity_per_channel() {
        let calculator =
            GxtbCalculator::new(ParameterStore::from_path("data/parameters").expect("parameters"));
        let mut base = GeneratedScfOptions::default();
        base.include_derivative_buffers = false;
        let generated = calculator
            .generate_scf_state(&water(), base.clone())
            .expect("water SCF");
        let density = generated.electronic_state.density.clone().expect("density");
        let n = density.nrows();
        let x = random_symmetric(n, 91);
        let y = random_symmetric(n, 7717);
        let mut sum = x.clone();
        sum.add_assign(&y).expect("X+Y");
        let mut difference = x.clone();
        difference.add_scaled_assign(&y, -1.0).expect("X−Y");

        let state = &generated.electronic_state;
        let potential = &generated.scc_potential;
        for channel in [
            "charge.third_onsite",
            "charge.third_twobody",
            "charge.fourth",
            "charge.first_onsite",
            "dispersion.d4_scf",
            "exchange.unified",
            "all",
        ] {
            let options = channel_options(&base, channel);
            let bilinear =
                restricted_g_bilinear(state, potential, &options, &x, &y).expect("g[X,Y]");
            let weak =
                restricted_g_bilinear(state, potential, &options, &x, &y.scaled(1e-25)).unwrap();
            let weak_error = weak.scaled(1e25).sub(&bilinear).unwrap().max_abs();
            assert!(
                weak_error <= 2e-12 * bilinear.max_abs().max(1e-14),
                "weak bilinear direction: {channel} error {weak_error:e}, scale {:e}",
                bilinear.max_abs()
            );
            let mirrored =
                restricted_g_bilinear(state, potential, &options, &y, &x).expect("g[Y,X]");
            let plus = restricted_g_matrix(state, potential, &options, &sum).expect("g[X+Y]");
            let minus =
                restricted_g_matrix(state, potential, &options, &difference).expect("g[X−Y]");
            let mut reference = plus;
            reference
                .add_scaled_assign(&minus, -1.0)
                .expect("difference");
            let reference = reference.scaled(0.25);

            let mut worst = 0.0_f64;
            let mut worst_symmetry = 0.0_f64;
            for r in 0..n {
                for c in 0..n {
                    worst = worst.max((bilinear[(r, c)] - reference[(r, c)]).abs());
                    worst_symmetry =
                        worst_symmetry.max((bilinear[(r, c)] - mirrored[(r, c)]).abs());
                }
            }
            let scale = bilinear.max_abs();
            eprintln!(
                "second-order response g[X,Y] {channel}: |g − ¼(g[X+Y]−g[X−Y])| = {worst:.3e}, \
                 |g[X,Y] − g[Y,X]| = {worst_symmetry:.3e}, ‖g‖∞ = {scale:.3e}"
            );
            // Non-vacuity: the isolated channel must actually produce a kernel.
            assert!(
                scale > 1.0e-9,
                "{channel}: g[X,Y] is ~zero ({scale:.3e}) — vacuous polarization gate"
            );
            assert!(
                worst <= 1.0e-12,
                "{channel}: polarization identity violated by {worst:.3e}"
            );
            assert!(
                worst_symmetry <= 1.0e-12,
                "{channel}: g[X,Y] != g[Y,X] by {worst_symmetry:.3e}"
            );
        }
    }

    /// The diagonal arm is untouched: `g[X,X]` from the bilinear build agrees
    /// with the production `restricted_g_matrix(X)` (which stays the
    /// bit-identical production path) to round-off.
    #[test]
    fn bilinear_g_reduces_to_the_diagonal_build() {
        let calculator =
            GxtbCalculator::new(ParameterStore::from_path("data/parameters").expect("parameters"));
        let mut options = GeneratedScfOptions::default();
        options.include_derivative_buffers = false;
        options.include_third_order_onsite_charge = true;
        let generated = calculator
            .generate_scf_state(&water(), options.clone())
            .expect("water SCF");
        let density = generated.electronic_state.density.clone().expect("density");
        let n = density.nrows();
        let x = random_symmetric(n, 4242);
        let state = &generated.electronic_state;
        let potential = &generated.scc_potential;
        let bilinear = restricted_g_bilinear(state, potential, &options, &x, &x).expect("g[X,X]");
        let diagonal = restricted_g_matrix(state, potential, &options, &x).expect("g[X]");
        let mut worst = 0.0_f64;
        for r in 0..n {
            for c in 0..n {
                worst = worst.max((bilinear[(r, c)] - diagonal[(r, c)]).abs());
            }
        }
        eprintln!("second-order response g[X,X] vs restricted_g_matrix: {worst:.3e}");
        assert!(diagonal.max_abs() > 1.0e-9, "vacuous");
        assert!(worst <= 1.0e-13, "g[X,X] != g[X]: {worst:.3e}");
    }

    /// The excited-state Hessian triplet spike (a): the native triplet bilinear `g^T[X,Y]` against
    /// the polarization identity of `triplet_g_matrix` and `X ↔ Y` symmetry.
    #[test]
    fn triplet_g_bilinear_matches_the_polarization_identity() {
        let calculator =
            GxtbCalculator::new(ParameterStore::from_path("data/parameters").expect("parameters"));
        let mut options = GeneratedScfOptions::default();
        options.include_derivative_buffers = false;
        let generated = calculator
            .generate_scf_state(&water(), options.clone())
            .expect("water SCF");
        let density = generated.electronic_state.density.clone().expect("density");
        let n = density.nrows();
        let x = random_symmetric(n, 91);
        let y = random_symmetric(n, 7717);
        let mut sum = x.clone();
        sum.add_assign(&y).expect("X+Y");
        let mut difference = x.clone();
        difference.add_scaled_assign(&y, -1.0).expect("X-Y");
        let state = &generated.electronic_state;
        let potential = &generated.scc_potential;
        let bilinear = triplet_g_bilinear(state, potential, &options, &x, &y).expect("g^T[X,Y]");
        let mirrored = triplet_g_bilinear(state, potential, &options, &y, &x).expect("g^T[Y,X]");
        let plus = triplet_g_matrix(state, potential, &options, &sum).expect("g^T[X+Y]");
        let minus = triplet_g_matrix(state, potential, &options, &difference).expect("g^T[X-Y]");
        let mut reference = plus;
        reference.add_scaled_assign(&minus, -1.0).expect("diff");
        let reference = reference.scaled(0.25);
        let mut worst = 0.0_f64;
        let mut worst_sym = 0.0_f64;
        let mut worst_diag = 0.0_f64;
        for r in 0..n {
            for c in 0..n {
                worst = worst.max((bilinear[(r, c)] - reference[(r, c)]).abs());
                worst_sym = worst_sym.max((bilinear[(r, c)] - mirrored[(r, c)]).abs());
            }
        }
        let diag = triplet_g_bilinear(state, potential, &options, &x, &x).expect("g^T[X,X]");
        let diag_ref = triplet_g_matrix(state, potential, &options, &x).expect("g^T[X]");
        for r in 0..n {
            for c in 0..n {
                worst_diag = worst_diag.max((diag[(r, c)] - diag_ref[(r, c)]).abs());
            }
        }
        let scale = bilinear.max_abs().max(1.0e-300);
        eprintln!(
            "the excited-state Hessian triplet g-bilinear: |g-1/4(g[X+Y]-g[X-Y])| {worst:.3e}, |g[X,Y]-g[Y,X]| \
             {worst_sym:.3e}, |g[X,X]-g[X]| {worst_diag:.3e} on scale {scale:.3e}"
        );
        assert!(scale > 1.0e-9, "vacuous triplet g-bilinear {scale:.3e}");
        assert!(worst <= 1.0e-12, "polarization violated {worst:.3e}");
        assert!(worst_sym <= 1.0e-12, "asymmetry {worst_sym:.3e}");
        assert!(worst_diag <= 1.0e-13, "diagonal {worst_diag:.3e}");
    }

    // -----------------------------------------------------------------------
    // The UNRESTRICTED arms (the 2n+1/2n+2 assembly)
    // -----------------------------------------------------------------------

    /// Slightly distorted planar CH3 radical (bohr), doublet — the open-shell
    /// fixture the UCPHF gates use, so the spin channel, the per-spin exchange
    /// swap and the total-density charge channels are all live.
    fn ch3() -> Molecule {
        Molecule::with_charge_and_multiplicity(
            vec![
                Atom {
                    atomic_number: 6,
                    position: [0.02, -0.01, 0.06],
                },
                Atom {
                    atomic_number: 1,
                    position: [2.05, 0.11, -0.04],
                },
                Atom {
                    atomic_number: 1,
                    position: [-1.00, 1.76, 0.02],
                },
                Atom {
                    atomic_number: 1,
                    position: [-1.06, -1.73, -0.01],
                },
            ],
            0,
            2,
        )
        .expect("CH3 radical")
    }

    fn max_abs_difference(a: &Matrix, b: &Matrix) -> f64 {
        let mut worst = 0.0_f64;
        for r in 0..a.nrows() {
            for c in 0..a.ncols() {
                worst = worst.max((a[(r, c)] - b[(r, c)]).abs());
            }
        }
        worst
    }

    /// **The 2n+1/2n+2 assembly GATE (i).** The analytic `unrestricted_g_matrix` against a
    /// SECOND CENTRAL DIFFERENCE of the PRODUCTION per-spin Fock functional
    /// `unrestricted_spin_g_focks` along the same spin-resolved direction:
    ///
    /// ```text
    ///   g_σ[D,D] ≈ [ G^σ(P + hD) − 2 G^σ(P) + G^σ(P − hD) ] / h²
    /// ```
    ///
    /// The two directions differ between the spins, so the total-density
    /// charge channels, the per-spin exchange swap AND the spin channel's
    /// claimed ZERO are all exercised: if `F_spin` were not linear in `P`, the
    /// difference would see it and this would fail.
    ///
    /// The step is SWEPT and halved. The residual GROWS as the step shrinks
    /// — measured 1.11e-11, 1.51e-11, 2.73e-10, 4.62e-10 over
    /// `8e-3 → 1e-3` — because the analytic kernel already sits below the
    /// `ε/h²` ROUNDOFF floor of the second-difference stencil: the polynomial
    /// charge orders are differenced exactly and the switch / D4 / exchange
    /// truncation never becomes visible above the noise.
    ///
    /// The individual halving ratios are round-off scatter (0.73, 0.06, 0.59
    /// as measured) and are only REPORTED; an audit removed the doc
    /// claim that they grow "by roughly ×4 per halving", which the numbers
    /// do not support. What IS asserted is the SIGN of the trend, which is
    /// the discriminating fact: on a round-off floor the best agreement is at
    /// the LARGEST step, whereas a wrong or missing channel leaves a
    /// step-independent plateau whose best value is not at either end.
    #[test]
    fn unrestricted_g_matches_a_spin_fock_second_difference() {
        let calculator =
            GxtbCalculator::new(ParameterStore::from_path("data/parameters").expect("parameters"));
        let mut options = GeneratedScfOptions::default();
        options.include_derivative_buffers = false;
        options.include_third_order_onsite_charge = true;
        let mut generated = calculator
            .generate_scf_state(&ch3(), options.clone())
            .expect("CH3 SCF");
        let base_alpha = generated
            .electronic_state
            .alpha_density
            .clone()
            .expect("α density");
        let base_beta = generated
            .electronic_state
            .beta_density
            .clone()
            .expect("β density");
        let n = base_alpha.nrows();
        // DIFFERENT α and β directions: a spin-symmetric direction would hide
        // every spin-resolved mistake.
        let d_alpha = random_symmetric(n, 314);
        let d_beta = random_symmetric(n, 2718);
        let base = SpinDensities {
            alpha: &base_alpha,
            beta: &base_beta,
        };
        let direction = SpinDensities {
            alpha: &d_alpha,
            beta: &d_beta,
        };
        let (analytic_alpha, analytic_beta) = unrestricted_g_matrix(
            &generated.electronic_state,
            &generated.scc_potential,
            &options,
            base,
            direction,
        )
        .expect("analytic unrestricted g");
        let scale = analytic_alpha.max_abs().max(analytic_beta.max_abs());
        assert!(scale > 1.0e-9, "g_σ[D,D] ~ zero ({scale:.3e}) — vacuous");

        let mut worst_at = Vec::new();
        for eps in [8.0e-3, 4.0e-3, 2.0e-3, 1.0e-3] {
            let displaced = |sign: f64| -> (Matrix, Matrix) {
                let mut pa = base_alpha.clone();
                pa.add_scaled_assign(&d_alpha, sign * eps).expect("α step");
                let mut pb = base_beta.clone();
                pb.add_scaled_assign(&d_beta, sign * eps).expect("β step");
                (pa, pb)
            };
            let (pa_plus, pb_plus) = displaced(1.0);
            let (pa_minus, pb_minus) = displaced(-1.0);
            let (ga_plus, gb_plus) = crate::hessian::cpscf_uhf::unrestricted_spin_g_focks(
                &mut generated.scc_potential,
                &pa_plus,
                &pb_plus,
            )
            .expect("G(+)");
            let (ga_zero, gb_zero) = crate::hessian::cpscf_uhf::unrestricted_spin_g_focks(
                &mut generated.scc_potential,
                &base_alpha,
                &base_beta,
            )
            .expect("G(0)");
            let (ga_minus, gb_minus) = crate::hessian::cpscf_uhf::unrestricted_spin_g_focks(
                &mut generated.scc_potential,
                &pa_minus,
                &pb_minus,
            )
            .expect("G(−)");
            let second = |plus: Matrix, zero: &Matrix, minus: &Matrix| -> Matrix {
                let mut fd = plus;
                fd.add_scaled_assign(zero, -2.0).expect("acc");
                fd.add_assign(minus).expect("acc");
                fd.scaled(1.0 / (eps * eps))
            };
            let fd_alpha = second(ga_plus, &ga_zero, &ga_minus);
            let fd_beta = second(gb_plus, &gb_zero, &gb_minus);
            let worst = max_abs_difference(&analytic_alpha, &fd_alpha)
                .max(max_abs_difference(&analytic_beta, &fd_beta));
            eprintln!(
                "the 2n+1/2n+2 assembly g_σ[D,D] vs spin-Fock 2nd difference: h={eps:.1e} \
                 max|analytic−fd| = {worst:.3e} (rel {:.3e}, ‖g‖∞ = {scale:.3e})",
                worst / scale
            );
            worst_at.push(worst);
        }
        for window in worst_at.windows(2) {
            eprintln!(
                "the 2n+1/2n+2 assembly g_σ[D,D] step-halving ratio {:.2} (O(h²) truncation ⇒ ≈4; \
                 ε/h² roundoff floor ⇒ ≈0.25)",
                window[0] / window[1].max(f64::MIN_POSITIVE)
            );
        }
        let best = worst_at.iter().copied().fold(f64::INFINITY, f64::min);
        assert!(
            best / scale <= 1.0e-6,
            "analytic g_σ[D,D] != production spin-Fock second difference: best relative \
             {:.3e}",
            best / scale
        );
        // The round-off-floor signature, asserted rather than described: the
        // best agreement must be at one of the two LARGEST steps, and the
        // smallest step must be the worst. A kernel with a wrong channel
        // would be truncation-limited (best at the SMALLEST step) or flat.
        let best_index = worst_at
            .iter()
            .enumerate()
            .fold((0usize, f64::INFINITY), |acc, (i, &v)| {
                if v < acc.1 { (i, v) } else { acc }
            })
            .0;
        assert!(
            best_index <= 1,
            "the best agreement is at step index {best_index} (h = {:.1e}), not at one of the \
             two largest steps: the residual is NOT on the second-difference round-off floor \
             the way this gate reads it",
            [8.0e-3, 4.0e-3, 2.0e-3, 1.0e-3][best_index]
        );
        let (first, last) = (worst_at[0], worst_at[worst_at.len() - 1]);
        assert!(
            last >= first,
            "the residual IMPROVED as the step shrank ({first:.3e} → {last:.3e}), so it is \
             truncation-limited rather than round-off-limited and the analytic kernel is not \
             below the reference's noise after all"
        );
    }

    /// **The 2n+1/2n+2 assembly GATE.** The native bilinear `g_σ[X,Y]` satisfies the
    /// polarization identity `g[X,Y] = ¼(g[X+Y,X+Y] − g[X−Y,X−Y])` against the
    /// DIAGONAL `unrestricted_g_matrix`, per channel, and is symmetric under
    /// `X ↔ Y` — both ASSERTED, never imposed (the build writes one term per
    /// direction).
    #[test]
    fn unrestricted_bilinear_g_matches_the_polarization_identity_per_channel() {
        let calculator =
            GxtbCalculator::new(ParameterStore::from_path("data/parameters").expect("parameters"));
        let mut base_options = GeneratedScfOptions::default();
        base_options.include_derivative_buffers = false;
        let generated = calculator
            .generate_scf_state(&ch3(), base_options.clone())
            .expect("CH3 SCF");
        let base_alpha = generated
            .electronic_state
            .alpha_density
            .clone()
            .expect("α density");
        let base_beta = generated
            .electronic_state
            .beta_density
            .clone()
            .expect("β density");
        let n = base_alpha.nrows();
        let x_alpha = random_symmetric(n, 91);
        let x_beta = random_symmetric(n, 7717);
        let y_alpha = random_symmetric(n, 5051);
        let y_beta = random_symmetric(n, 1301);
        let combine = |a: &Matrix, b: &Matrix, sign: f64| -> Matrix {
            let mut out = a.clone();
            out.add_scaled_assign(b, sign).expect("combination");
            out
        };
        let sum_alpha = combine(&x_alpha, &y_alpha, 1.0);
        let sum_beta = combine(&x_beta, &y_beta, 1.0);
        let diff_alpha = combine(&x_alpha, &y_alpha, -1.0);
        let diff_beta = combine(&x_beta, &y_beta, -1.0);
        let base = SpinDensities {
            alpha: &base_alpha,
            beta: &base_beta,
        };
        let x = SpinDensities {
            alpha: &x_alpha,
            beta: &x_beta,
        };
        let y = SpinDensities {
            alpha: &y_alpha,
            beta: &y_beta,
        };
        let sum = SpinDensities {
            alpha: &sum_alpha,
            beta: &sum_beta,
        };
        let difference = SpinDensities {
            alpha: &diff_alpha,
            beta: &diff_beta,
        };

        let state = &generated.electronic_state;
        let potential = &generated.scc_potential;
        for channel in [
            "charge.third_onsite",
            "charge.third_twobody",
            "charge.fourth",
            "charge.first_onsite",
            "dispersion.d4_scf",
            "exchange.unified",
            "all",
        ] {
            let options = channel_options(&base_options, channel);
            let bilinear =
                unrestricted_g_bilinear(state, potential, &options, base, x, y).expect("g[X,Y]");
            let mirrored =
                unrestricted_g_bilinear(state, potential, &options, base, y, x).expect("g[Y,X]");
            let plus =
                unrestricted_g_matrix(state, potential, &options, base, sum).expect("g[X+Y,X+Y]");
            let minus = unrestricted_g_matrix(state, potential, &options, base, difference)
                .expect("g[X−Y,X−Y]");
            let mut worst = 0.0_f64;
            let mut worst_symmetry = 0.0_f64;
            let mut scale = 0.0_f64;
            for spin in 0..2 {
                let (b, m) = if spin == 0 {
                    (&bilinear.0, &mirrored.0)
                } else {
                    (&bilinear.1, &mirrored.1)
                };
                let (p, q) = if spin == 0 {
                    (&plus.0, &minus.0)
                } else {
                    (&plus.1, &minus.1)
                };
                let mut reference = p.clone();
                reference.add_scaled_assign(q, -1.0).expect("difference");
                let reference = reference.scaled(0.25);
                worst = worst.max(max_abs_difference(b, &reference));
                worst_symmetry = worst_symmetry.max(max_abs_difference(b, m));
                scale = scale.max(b.max_abs());
            }
            eprintln!(
                "the 2n+1/2n+2 assembly unrestricted g[X,Y] {channel}: |g − ¼(g[X+Y]−g[X−Y])| = {worst:.3e}, \
                 |g[X,Y] − g[Y,X]| = {worst_symmetry:.3e}, ‖g‖∞ = {scale:.3e}"
            );
            assert!(
                scale > 1.0e-9,
                "{channel}: unrestricted g[X,Y] is ~zero ({scale:.3e}) — vacuous gate"
            );
            assert!(
                worst <= 1.0e-12,
                "{channel}: polarization identity violated by {worst:.3e}"
            );
            assert!(
                worst_symmetry <= 1.0e-12,
                "{channel}: g[X,Y] != g[Y,X] by {worst_symmetry:.3e}"
            );
        }
    }

    /// **The 2n+1/2n+2 assembly GATE (iv), kernel half.** The RESTRICTED LIMIT: fed
    /// `P^α = P^β = P/2` and `D^α = D^β = D/2` on a CLOSED-SHELL state, the
    /// unrestricted kernel reproduces the production `restricted_g_matrix`
    /// (and `restricted_g_bilinear`) to `1e-12` relative, in BOTH spin blocks.
    ///
    /// This is the reduction the plan's channel decomposition claims, checked
    /// as an identity rather than taken on trust: the `4·½` on the exchange
    /// direct arm, the `4·2·¼` on the shared `vsh` arm and the "fold into the
    /// TOTAL direction" of the charge family all have to be right
    /// SIMULTANEOUSLY for this to hold.
    #[test]
    fn unrestricted_g_reduces_to_the_restricted_build_at_half_densities() {
        let calculator =
            GxtbCalculator::new(ParameterStore::from_path("data/parameters").expect("parameters"));
        let mut options = GeneratedScfOptions::default();
        options.include_derivative_buffers = false;
        options.include_third_order_onsite_charge = true;
        let generated = calculator
            .generate_scf_state(&water(), options.clone())
            .expect("water SCF");
        let density = generated.electronic_state.density.clone().expect("density");
        let n = density.nrows();
        let half = density.scaled(0.5);
        let d_sym = random_symmetric(n, 4242);
        let e_sym = random_symmetric(n, 9091);
        let half_d = d_sym.scaled(0.5);
        let half_e = e_sym.scaled(0.5);
        let state = &generated.electronic_state;
        let potential = &generated.scc_potential;
        let base = SpinDensities {
            alpha: &half,
            beta: &half,
        };

        let restricted = restricted_g_matrix(state, potential, &options, &d_sym).expect("g[D]");
        let (alpha, beta) = unrestricted_g_matrix(
            state,
            potential,
            &options,
            base,
            SpinDensities {
                alpha: &half_d,
                beta: &half_d,
            },
        )
        .expect("g_σ[D/2]");
        let scale = restricted.max_abs();
        let worst =
            max_abs_difference(&restricted, &alpha).max(max_abs_difference(&restricted, &beta));
        eprintln!(
            "the 2n+1/2n+2 assembly restricted limit (diagonal): max|g_σ − g| = {worst:.3e} (rel {:.3e}, \
             ‖g‖∞ = {scale:.3e})",
            worst / scale
        );
        assert!(scale > 1.0e-9, "vacuous");
        assert!(
            worst / scale <= 1.0e-12,
            "the unrestricted diagonal kernel does not reduce to the restricted one: \
             {:.3e} relative",
            worst / scale
        );

        let restricted_bilinear =
            restricted_g_bilinear(state, potential, &options, &d_sym, &e_sym).expect("g[D,E]");
        let (alpha, beta) = unrestricted_g_bilinear(
            state,
            potential,
            &options,
            base,
            SpinDensities {
                alpha: &half_d,
                beta: &half_d,
            },
            SpinDensities {
                alpha: &half_e,
                beta: &half_e,
            },
        )
        .expect("g_σ[D/2, E/2]");
        let scale = restricted_bilinear.max_abs();
        let worst = max_abs_difference(&restricted_bilinear, &alpha)
            .max(max_abs_difference(&restricted_bilinear, &beta));
        eprintln!(
            "the 2n+1/2n+2 assembly restricted limit (bilinear): max|g_σ[X,Y] − g[X,Y]| = {worst:.3e} \
             (rel {:.3e}, ‖g‖∞ = {scale:.3e})",
            worst / scale
        );
        assert!(scale > 1.0e-9, "vacuous");
        assert!(
            worst / scale <= 1.0e-12,
            "the unrestricted bilinear kernel does not reduce to the restricted one: \
             {:.3e} relative",
            worst / scale
        );
    }

    /// NEGATIVE CONTROL for the an audit refusal, on ALL FOUR `g` builders
    ///.
    ///
    /// The refusal landed only in `unrestricted_g_matrix`, whose comment
    /// claimed its bilinear sibling already refused; in fact the other three
    /// sites dropped the entire exchange arm and returned `Ok`. The probe here
    /// is the same one production hits: strip the OFX parameter table off a
    /// converged potential so `unified_exchange_kernel_inputs` returns `None`,
    /// leave `include_ofx` ON, and require every builder to refuse.
    ///
    /// Non-vacuity is the other half: on the UNTOUCHED potential each builder
    /// must succeed AND the exchange arm must be a large part of what it
    /// returns, otherwise "the arm was dropped" would be an invisible change.
    #[test]
    fn every_g_builder_refuses_absent_exchange_inputs() {
        let calculator =
            GxtbCalculator::new(ParameterStore::from_path("data/parameters").expect("parameters"));
        let mut options = GeneratedScfOptions::default();
        options.include_derivative_buffers = false;
        let generated = calculator
            .generate_scf_state(&water(), options.clone())
            .expect("water SCF");
        assert!(options.include_ofx, "the fixture needs the OFX path on");
        let state = &generated.electronic_state;
        let density = state.density.clone().expect("density");
        let n = density.nrows();
        let d_sym = random_symmetric(n, 91);
        let e_sym = random_symmetric(n, 137);
        let half = density.scaled(0.5);
        let half_d = d_sym.scaled(0.5);
        let half_e = e_sym.scaled(0.5);

        // The FOUR builders, as one closure, so no site can be forgotten here
        // the way one was forgotten in the source.
        let run_all = |potential: &GeneratedSccPotential,
                       options: &GeneratedScfOptions|
         -> Vec<(&'static str, Result<f64>)> {
            let base = SpinDensities {
                alpha: &half,
                beta: &half,
            };
            let dir = SpinDensities {
                alpha: &half_d,
                beta: &half_d,
            };
            let other = SpinDensities {
                alpha: &half_e,
                beta: &half_e,
            };
            vec![
                (
                    "restricted_g_matrix",
                    restricted_g_matrix(state, potential, options, &d_sym).map(|m| m.max_abs()),
                ),
                (
                    "restricted_g_bilinear",
                    restricted_g_bilinear(state, potential, options, &d_sym, &e_sym)
                        .map(|m| m.max_abs()),
                ),
                (
                    "unrestricted_g_matrix",
                    unrestricted_g_matrix(state, potential, options, base, dir)
                        .map(|(a, b)| a.max_abs().max(b.max_abs())),
                ),
                (
                    "unrestricted_g_bilinear",
                    unrestricted_g_bilinear(state, potential, options, base, dir, other)
                        .map(|(a, b)| a.max_abs().max(b.max_abs())),
                ),
            ]
        };

        let mut exchange_free = generated.scc_potential.clone();
        exchange_free.ofx_lambda = None;
        exchange_free.ofx_kq = None;
        exchange_free.mfx_gamma = None;
        exchange_free.mfx_bocorr = None;
        assert!(
            exchange_free
                .unified_exchange_kernel_inputs(&vec![0.0; exchange_free.shells.len()])
                .is_none(),
            "the stripped potential still has exchange inputs — the probe is vacuous"
        );

        // (a) NON-VACUITY: every builder works on the production potential,
        //     and the exchange arm is a large part of what it produces. The
        //     reference is the SAME builder with `include_ofx` OFF — a
        //     legitimate exchange-free kernel — so the distance between the
        //     two IS the arm the silent skip used to drop.
        let mut options_off = options.clone();
        options_off.include_ofx = false;
        let live = run_all(&generated.scc_potential, &options);
        let reference = run_all(&generated.scc_potential, &options_off);
        for ((label, live), (_, reference)) in live.into_iter().zip(reference) {
            let live = live.expect("the production potential must build");
            let reference = reference.expect("the OFX-off kernel must build");
            eprintln!(
                "H4 non-vacuity [{label}]: ‖g‖∞ with exchange {live:.3e}, without \
                 {reference:.3e}"
            );
            assert!(
                (live - reference).abs() > 1.0e-6 * live.max(reference),
                "{label}: the exchange arm changes nothing, so 'the arm was silently dropped' \
                 would be invisible"
            );
        }

        // (b) THE REFUSAL: `include_ofx` on, inputs absent — every builder
        //     must return a typed error rather than an exchange-free kernel.
        for (label, outcome) in run_all(&exchange_free, &options) {
            let error = match outcome {
                Ok(value) => panic!(
                    "{label} returned Ok(‖g‖∞ = {value:.3e}) with `include_ofx` on and no \
                     exchange kernel — the whole exchange arm was silently dropped"
                ),
                Err(error) => error,
            };
            eprintln!("H4 refusal [{label}]: {error}");
            assert!(
                error.to_string().contains("unified exchange"),
                "{label}: unexpected message {error}"
            );
        }
    }
}
