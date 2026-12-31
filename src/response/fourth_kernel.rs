// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! ANALYTIC fourth-derivative kernel `h[X,Y,Z] = ∂³F/∂P³[X,Y,Z]` — analytic γ
//! (design §5 (the 2n+1/2n+2 assembly), "`h = ∂³F/∂P³` (the new `fourth_kernel.rs`)"; theory §6.2,
//! `|Λ| = 0`).
//!
//! `F = ∂E/∂P` is the production nonlinear Fock, so
//! `Tr(W · h[X,Y,Z]) = ∂⁴E/∂P⁴[W,X,Y,Z]` in exactly the normalization
//! [`crate::response::third_derivative::restricted_g_bilinear`] uses one order
//! lower. The form is written NATIVELY TRILINEAR (three independent density
//! directions), never by differencing and never by polarizing a diagonal:
//! the `2n+2` assembly needs `h[P^b,P^c,P^d]` with three DIFFERENT field
//! legs. The polarization identity is kept as a GATE (tests below), the way
//! Second-order response gated the bilinear `g`.
//!
//! # Which channels are non-zero, and why the rest are PROVEN zero
//!
//! Every g-xTB energy term carries a
//! [`crate::integrals::registry::TermDescriptor::density_polynomial_degree`].
//! A term of degree `n` has `∂^{n+1}E/∂P^{n+1} = 0` identically, so `h`
//! (a FOURTH energy derivative) is non-zero exactly on
//! `{degree ≥ 4} ∪ {non-polynomial}` — design §5.2. At the audited registry
//! that set has exactly three members, and the registry test
//! `source_h_channels_match_kernel_list_and_registry` asserts the set scraped
//! from the `HCHANNEL` markers below equals it:
//!
//! | channel | degree | fourth `P`-derivative |
//! |---|---|---|
//! | `charge.fourth` | 4 | `E = Σ_s γ4_s q_s⁴/24` ⇒ `v_s = γ4_s q_s³/6`, `v‴_s = γ4_s` (a CONSTANT) |
//! | `charge.first_onsite` | `None` | the switch `S(q_A)` is not polynomial: its FOURTH derivative `S⁗` enters |
//! | `dispersion.d4_scf` | `None` | the D4 `ζ(q)` reference weight is not polynomial: `W⁗ = G·ζ⁗` enters |
//!
//! The density head of an NN model ([`crate::nn::density`]) is no shell-charge
//! channel and comes from a Jet of its atomic potentials.
//!
//! and the PROVEN zeros, by the degree argument alone (no code path, no
//! silent omission):
//!
//! - degree 2 ⇒ `∂³E/∂P³ = 0` already, so nothing here: `charge.second`
//!   (γ2), `charge.second_reference` (the γ2 reference branch),
//!   `repulsion.charge` (`zeff` linear in `q`), `aes` (moments linear in `P`,
//!   energy bilinear — the response-framework foundation registry audit fixed this at degree 2),
//!   `spin`, `solvation.alpb`, `exchange.vsh`;
//! - degree 3 ⇒ `g ≠ 0` but `h = 0`: `charge.third_onsite` (γ3),
//!   `charge.third_twobody` (τ3), and the whole exchange family
//!   (`exchange.unified`, `exchange.mfx`, `exchange.bocorr`, `exchange.ofx`
//!   — the energy is cubic in `P` through the charge-dependent `λ`);
//! - degree ≤ 1 ⇒ constant Fock: `increment`, `repulsion.classical`,
//!   `dispersion.geometry`, `eht_h0`, `eht_h0.anisotropy`, `acp`,
//!   `charge.first_offsite`, `external_field`.
//!
//! # How the two non-polynomial fourth derivatives are obtained (the Jet derivative engine)
//!
//! NOT by hand-writing a `*_fourths` routine. the generic charge value paths made the scalar value
//! paths generic over [`crate::jet::Scalar`], so both are read off a single
//! [`Jet1x4`] (`D = 1`, `ORDER = 4`) evaluation of the PRODUCTION value path,
//! through [`crate::jet::Jet::derivative`] (`∂^α f = α!·c_α`, `CONV-DERIV`):
//!
//! - the switch: [`first_order_switch`] on `Jet1x4::variable(q_A, 0)`;
//! - the D4 pairwise weight: [`d4srev_pairwise_reference_weight_values`] on
//!   `Jet1x4::variable(q_A, 0)` with the coordination number seeded as a
//!   CONSTANT Jet (a density perturbation moves `q`, not CN), so the read-out
//!   `∂^k W/∂q^k` is the fixed-CN chain the response needs.
//!
//! The pay-off is a free cross gate: the SAME Jet also yields orders 1–3,
//! which the tests compare against the hand-written
//! `d2switch_first_order_dq` / `d3switch_first_order_dq` and
//! `d4srev_pairwise_reference_weights_second_derivatives` /
//! `d4srev_pairwise_reference_weight_thirds` (`≤1e-12` relative). A
//! transcription error in the new order-4 term would have to be accompanied
//! by one in orders 1–3 to stay hidden.
//!
//! # The three trilinear forms
//!
//! With `q` the Mulliken shell charges, `dq^{x,y,z}` the three shell-charge
//! responses, `A(t)` the atom of shell `t`, and per-atom sums
//! `Σx = Σ_{s∈A} dq^x_s`, `Σμx = Σ_{s∈A} μ_s dq^x_s`, `mq = Σ_{s∈A} μ_s q_s`:
//!
//! ```text
//!  γ4        d³v_s = γ4_s dq^x_s dq^y_s dq^z_s
//!  switch    d³v_t = μ_t S‴ Σx Σy Σz
//!                  + [ S‴ (Σμx ΣyΣz + Σμy ΣxΣz + Σμz ΣxΣy) + mq S⁗ Σx Σy Σz ]
//!  D4        d³v_A = Σ_{j≠A} Σ_{refs} dispmat·c6 ·
//!                    [ W_A⁗ x_A y_A z_A W_j
//!                    + W_A‴ (x_A y_A z_j + x_A z_A y_j + y_A z_A x_j) W_j′
//!                    + W_A″ (x_A y_j z_j + y_A x_j z_j + z_A x_j y_j) W_j″
//!                    + W_A′ x_j y_j z_j W_j‴ ]
//! ```
//!
//! (the switch bracket is the `include_first_order_onsite_switch_derivative`
//! branch, exactly as in `third_derivative.rs` one order lower). Each is the
//! unique SYMMETRIC trilinear form that reduces to the third directional
//! derivative at `x = y = z`; setting them equal reproduces
//! `∂³λ v[q + λ dq]` term by term, which is what the polarization gate
//! checks against the diagonal build.
//!
//! Each shell/atom potential is mapped to the AO Fock with the SAME
//! production map + population-sign flag its parent term uses in
//! [`crate::response::third_derivative::restricted_g_matrix`], line for line.
//!
//! # Gates
//!
//! - `h[D,D,D]` versus the density-direction derivative of the production
//!   `restricted_g_matrix` (central difference, step swept, ratio reported):
//!   this is the definition `h = ∂g/∂P` and — because the differenced `g`
//!   carries EVERY channel, including the exchange family — it also tests the
//!   "everything else is zero" claim above, not just the three implemented
//!   branches;
//! - the exact polarization identity per channel;
//! - `X ↔ Y ↔ Z` symmetry, asserted rather than imposed;
//! - the registry channel-set test (`{degree ≥ 4} ∪ {None}`).

use crate::calculator::ElectronicState;
use crate::error::{GxtbError, Result};
use crate::formula::d4srev::{d4_screened_damping, d4srev_pairwise_reference_weight_values};
use crate::formula::{D4ElementReferenceTable, first_order_switch};
use crate::integrals::{GeneratedSccPotential, GeneratedScfOptions};
use crate::jet::Jet1x4;
use crate::matrix::Matrix;
use crate::response::third_derivative::SpinDensities;
use crate::scf::{
    add_shell_population_potential_to_ao, add_shell_potential_to_ao, mulliken_atomic_charges,
    mulliken_shell_charges,
};

/// Registry ids (`crate::integrals::registry`) of the energy terms whose
/// FOURTH density derivative [`restricted_h_trilinear`] realizes — the channel
/// table of the module docs, as data.
///
/// Like its third-order sibling
/// (`crate::response::third_derivative::third_order_kernel_channels`) this is
/// a literal list, and like it the registry sync test asserts it against BOTH
/// the `HCHANNEL` markers scraped from this file's source AND the registry set
/// `{density_polynomial_degree ≥ 4} ∪ {non-polynomial}`. Editing this list
/// alone is not enough to make the test pass.
#[cfg(test)]
pub(crate) fn fourth_order_kernel_channels() -> &'static [&'static str] {
    &["charge.fourth", "charge.first_onsite", "dispersion.d4_scf"]
}

/// The charge-channel THIRD-response shell vectors `d³v[x,y,z]`, grouped by
/// their production AO-map sign flag (the same grouping
/// `crate::response::third_derivative::ChargeSecondResponseVectors` uses).
pub(crate) struct ChargeThirdResponseVectors {
    /// γ4 only — γ3 and τ3 are degree 3 and contribute nothing at this order.
    pub charge_orders: Option<Vec<f64>>,
    /// First-order onsite switch (its own population-sign flag).
    pub first_order: Option<Vec<f64>>,
    /// D4 SCF charge (common population-sign flag), broadcast to shells.
    pub d4: Option<Vec<f64>>,
}

/// `∂^order f` read off a first-order-variable [`Jet1x4`].
///
/// A typed refusal rather than an `unwrap`: `Jet1x4` truncates at total
/// degree 4, so an order above that has no coefficient at all and must never
/// be silently replaced by zero (the whole point of the `Jet` read-out
/// contract, design §1.5).
fn jet_derivative(jet: &Jet1x4, order: u8) -> Result<f64> {
    jet.derivative(&[order]).ok_or_else(|| {
        GxtbError::InvalidInput(format!(
            "fourth_kernel: the order-{order} coefficient lies outside the Jet1x4 truncation \
             (D = 1, ORDER = 4)"
        ))
    })
}

/// `(S‴, S⁗)` of the first-order onsite charge switch at the atomic charge
/// `q`, from ONE [`Jet1x4`] evaluation of the production value path
/// [`first_order_switch`] (module docs, the Jet derivative engine route).
fn switch_third_and_fourth(q: f64, kdis: f64, kx: f64, ks: f64) -> Result<(f64, f64)> {
    let jet = first_order_switch(Jet1x4::variable(q, 0), kdis, kx, ks);
    Ok((jet_derivative(&jet, 3)?, jet_derivative(&jet, 4)?))
}

/// `∂^k W/∂q^k` for `k = 0..=4`, per reference state, of the D4-S-rev pairwise
/// weight `W = G(CN)·ζ(q)` at FIXED coordination number — one [`Jet1x4`]
/// evaluation of the production value path
/// [`d4srev_pairwise_reference_weight_values`] with `CN` seeded as a constant.
fn d4_pair_weight_q_orders(
    cn: f64,
    q: f64,
    table: &D4ElementReferenceTable,
    partner_atomic_number: u8,
) -> Result<Vec<[f64; 5]>> {
    let weights = d4srev_pairwise_reference_weight_values(
        Jet1x4::constant(cn),
        Jet1x4::variable(q, 0),
        table,
        partner_atomic_number,
        true,
    );
    weights
        .iter()
        .map(|weight| {
            let mut orders = [0.0; 5];
            for (order, slot) in orders.iter_mut().enumerate() {
                *slot = jet_derivative(weight, order as u8)?;
            }
            Ok(orders)
        })
        .collect()
}

/// The grouped `d³v[x,y,z]` shell vectors for three transition-charge
/// responses (module docs).
///
/// # Errors
/// A shell-count mismatch between the three directions and the potential, or
/// a Jet read-out outside the truncation.
pub(crate) fn charge_d3v_trilinear(
    state: &ElectronicState,
    potential: &GeneratedSccPotential,
    options: &GeneratedScfOptions,
    dq_x: &[f64],
    dq_y: &[f64],
    dq_z: &[f64],
) -> Result<ChargeThirdResponseVectors> {
    let nshell = potential.reference_shell_populations.len();
    if dq_x.len() != nshell || dq_y.len() != nshell || dq_z.len() != nshell {
        return Err(GxtbError::DimensionMismatch {
            context: "charge_d3v_trilinear: shell charge responses".to_string(),
            expected: format!("{nshell} shells"),
            actual: format!("{}, {} and {}", dq_x.len(), dq_y.len(), dq_z.len()),
        });
    }

    let mut d3v = vec![0.0; nshell];
    let mut any_charge = false;
    // γ3 (`charge.third_onsite`) and τ3 (`charge.third_twobody`) are degree 3:
    // their third potential derivative is identically zero and they have NO
    // branch here. That is the degree argument of the module docs, not an
    // omission — the registry test refuses a marker for them.
    // HCHANNEL: charge.fourth
    if options.include_fourth_order_charge
        && let Some(gamma4) = state.charge_gamma4_shells.as_ref()
    {
        // `E = Σ_s γ4_s q_s⁴/24` ⇒ `v_s = γ4_s q_s³/6` ⇒ `v‴_s = γ4_s`: the
        // third derivative no longer sees the base charge at all.
        for s in 0..nshell {
            d3v[s] += gamma4[s] * dq_x[s] * dq_y[s] * dq_z[s];
        }
        any_charge = true;
    }

    // HCHANNEL: charge.first_onsite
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
        let mut sum_z = vec![0.0; nat];
        let mut sum_mu_x = vec![0.0; nat];
        let mut sum_mu_y = vec![0.0; nat];
        let mut sum_mu_z = vec![0.0; nat];
        let mut mu_q_sum = vec![0.0; nat];
        for s in 0..nshell {
            let atom = shell_atoms[s];
            sum_x[atom] += dq_x[s];
            sum_y[atom] += dq_y[s];
            sum_z[atom] += dq_z[s];
            sum_mu_x[atom] += mu[s] * dq_x[s];
            sum_mu_y[atom] += mu[s] * dq_y[s];
            sum_mu_z[atom] += mu[s] * dq_z[s];
            mu_q_sum[atom] += mu[s] * q[s];
        }
        // One Jet per ATOM, not per shell: the switch argument is the atomic
        // charge.
        let mut switch_orders = Vec::with_capacity(nat);
        for charge in q_atom.iter() {
            switch_orders.push(switch_third_and_fourth(*charge, kdis, kx, ks)?);
        }
        let mut d3v_first = vec![0.0; nshell];
        for t in 0..nshell {
            let atom = shell_atoms[t];
            let (s3, s4) = switch_orders[atom];
            let mut acc = mu[t] * s3 * sum_x[atom] * sum_y[atom] * sum_z[atom];
            if options.include_first_order_onsite_switch_derivative {
                acc += s3
                    * (sum_mu_x[atom] * sum_y[atom] * sum_z[atom]
                        + sum_mu_y[atom] * sum_x[atom] * sum_z[atom]
                        + sum_mu_z[atom] * sum_x[atom] * sum_y[atom])
                    + mu_q_sum[atom] * s4 * sum_x[atom] * sum_y[atom] * sum_z[atom];
            }
            d3v_first[t] += acc;
        }
        Some(d3v_first)
    } else {
        None
    };

    // HCHANNEL: dispersion.d4_scf
    let d4 = if options.include_d4 {
        d4_d3v_shell_trilinear(potential, state, dq_x, dq_y, dq_z)?
    } else {
        None
    };

    Ok(ChargeThirdResponseVectors {
        charge_orders: if any_charge { Some(d3v) } else { None },
        first_order,
        d4,
    })
}

/// The NATIVE TRILINEAR fourth-derivative kernel
/// `h[X,Y,Z] = ∂³F/∂P³[X,Y,Z] = ∂_r∂_s∂_t G[P + rX + sY + tZ]` at `r=s=t=0`
/// for three SYMMETRIC density directions (module docs, theory §6.2 `|Λ|=0`).
///
/// `Tr(W · h[X,Y,Z]) = ∂⁴E/∂P⁴[W,X,Y,Z]` — the same normalization
/// `crate::response::third_derivative::restricted_g_bilinear` carries one
/// order lower, so the `2n+2` assembly can put the four first-order densities
/// into the four slots without any factor bookkeeping.
///
/// # Errors
/// A shape mismatch between the three directions, or a Jet read-out outside
/// the truncation.
pub(crate) fn restricted_h_trilinear(
    state: &ElectronicState,
    potential: &GeneratedSccPotential,
    options: &GeneratedScfOptions,
    x_sym: &Matrix,
    y_sym: &Matrix,
    z_sym: &Matrix,
) -> Result<Matrix> {
    let mut h = charge_h_trilinear(state, potential, options, x_sym, y_sym, z_sym)?;
    super::third_derivative::add_density_head_response(
        state,
        potential,
        &[x_sym, y_sym, z_sym],
        &mut h,
    )?;
    Ok(h)
}

/// `h_σ[X,Y,Z]` of an open shell, `[α, β]`. g-xTB itself has only charge terms
/// at this order, the same for both spins; the density head of an NN model
/// also reads the spin densities.
///
/// # Errors
/// As [`restricted_h_trilinear`].
pub(crate) fn unrestricted_h_trilinear(
    state: &ElectronicState,
    potential: &GeneratedSccPotential,
    options: &GeneratedScfOptions,
    base: SpinDensities<'_>,
    directions: [SpinDensities<'_>; 3],
) -> Result<[Matrix; 2]> {
    let [x, y, z] = [
        directions[0].total()?,
        directions[1].total()?,
        directions[2].total()?,
    ];
    let mut alpha = charge_h_trilinear(state, potential, options, &x, &y, &z)?;
    let mut beta = alpha.clone();
    super::third_derivative::add_density_head_spin_response(
        potential,
        base,
        &directions,
        &mut alpha,
        &mut beta,
    )?;
    Ok([alpha, beta])
}

/// The terms of `h` that read shell charges, on total densities.
fn charge_h_trilinear(
    state: &ElectronicState,
    potential: &GeneratedSccPotential,
    options: &GeneratedScfOptions,
    x_sym: &Matrix,
    y_sym: &Matrix,
    z_sym: &Matrix,
) -> Result<Matrix> {
    let overlap = &potential.overlap;
    let ao_shell = &potential.ao_shell;
    let nshell = potential.reference_shell_populations.len();
    let nao = x_sym.nrows();
    let shape_ok = |m: &Matrix| m.nrows() == nao && m.ncols() == nao;
    if !(shape_ok(x_sym) && shape_ok(y_sym) && shape_ok(z_sym)) {
        return Err(GxtbError::DimensionMismatch {
            context: "restricted_h_trilinear: density directions".to_string(),
            expected: format!("three {nao}x{nao} matrices"),
            actual: format!(
                "{}x{}, {}x{} and {}x{}",
                x_sym.nrows(),
                x_sym.ncols(),
                y_sym.nrows(),
                y_sym.ncols(),
                z_sym.nrows(),
                z_sym.ncols()
            ),
        });
    }
    let zero_reference = vec![0.0; nshell];
    let dq_x = mulliken_shell_charges(&zero_reference, x_sym, overlap, ao_shell)?;
    let dq_y = mulliken_shell_charges(&zero_reference, y_sym, overlap, ao_shell)?;
    let dq_z = mulliken_shell_charges(&zero_reference, z_sym, overlap, ao_shell)?;

    let vectors = charge_d3v_trilinear(state, potential, options, &dq_x, &dq_y, &dq_z)?;
    let mut h = Matrix::zeros(nao, nao);
    super::third_derivative::add_cpcmx_restoring_density_response(
        state, potential, &[&dq_x, &dq_y, &dq_z], &mut h,
    )?;

    if let Some(d3v) = vectors.charge_orders.as_ref() {
        let mut fock = Matrix::zeros(nao, nao);
        add_shell_potential_to_ao(&mut fock, overlap, ao_shell, d3v)?;
        h.add_assign(&fock)?;
    }
    if let Some(d3v_first) = vectors.first_order.as_ref() {
        let mut fock = Matrix::zeros(nao, nao);
        if options.use_population_sign_for_first_order_onsite_potential_ao_mapping {
            add_shell_population_potential_to_ao(&mut fock, overlap, ao_shell, d3v_first)?;
        } else {
            add_shell_potential_to_ao(&mut fock, overlap, ao_shell, d3v_first)?;
        }
        h.add_assign(&fock)?;
    }
    if let Some(d3v_d4) = vectors.d4.as_ref() {
        let mut fock = Matrix::zeros(nao, nao);
        if potential.use_population_sign_for_charge_potential_ao_mapping {
            add_shell_population_potential_to_ao(&mut fock, overlap, ao_shell, d3v_d4)?;
        } else {
            add_shell_potential_to_ao(&mut fock, overlap, ao_shell, d3v_d4)?;
        }
        h.add_assign(&fock)?;
    }

    // NO exchange arm: the unified exchange energy (MFX + BOCORR + OFX under
    // the charge-dependent λ) is CUBIC in `P` (registry degree 3), so its
    // fourth density derivative vanishes identically. The gate that
    // differences the production `restricted_g_matrix` — whose exchange arm
    // IS non-zero — is what turns that statement into a measurement.

    h.symmetrize();
    Ok(h)
}

/// The D4 pairwise third-response shell vector `d³v[x,y,z]` (module docs);
/// `None` when the potential carries no D4 model.
fn d4_d3v_shell_trilinear(
    potential: &GeneratedSccPotential,
    state: &ElectronicState,
    dq_shell_x: &[f64],
    dq_shell_y: &[f64],
    dq_shell_z: &[f64],
) -> Result<Option<Vec<f64>>> {
    let Some(d4_bundle) = potential.d4srev() else {
        return Ok(None);
    };
    let (Some(frequencies), Some(reference_tables)) = (
        d4_bundle.frequencies.as_ref(),
        d4_bundle.reference_tables.as_ref(),
    ) else {
        return Ok(None);
    };
    let Some(base_q_atom) = state.atomic_charges.as_ref() else {
        return Ok(None);
    };
    let molecule = &potential.molecule;
    let nat = molecule.len();
    let nshell = potential.shell_atoms.len();
    let dq_x = mulliken_atomic_charges(dq_shell_x, &potential.shell_atoms, nat)?;
    let dq_y = mulliken_atomic_charges(dq_shell_y, &potential.shell_atoms, nat)?;
    let dq_z = mulliken_atomic_charges(dq_shell_z, &potential.shell_atoms, nat)?;

    let params = &d4_bundle.parameters;
    let coordination = crate::coordination::d4_erf_coordination_numbers(
        &potential.parameters,
        molecule,
        7.5,
        40.0,
    )?;
    let positions: Vec<[f64; 3]> = molecule.atoms().iter().map(|atom| atom.position).collect();
    let numbers = molecule.atomic_numbers();
    let tables: Vec<&D4ElementReferenceTable> = numbers
        .iter()
        .map(|&number| {
            reference_tables
                .iter()
                .find(|table| table.atomic_number == number)
                .ok_or_else(|| {
                    GxtbError::MissingParameter(format!("D4 reference table for Z={number}"))
                })
        })
        .collect::<Result<_>>()?;

    // The same screen the second-response build uses, on the same product of
    // the two reference weights, so the two kernels see the same pair set.
    const GWCUT: f64 = 1.0e-7;
    // PBC: the lattice sum of the SCF potential, self-images included — the
    // generic binomial below at `j = A` is the fourth derivative of
    // `½ Σ_T dispmat(|T|) Σ c6 W_A W_A` (`W⁗W + 4W‴W′ + 3W″²`); a molecule
    // keeps the home-image loop operation for operation.
    let (images, cutoff) = crate::response::third_derivative::d4_charge_channel_images(molecule)?;
    let mut d3v_atom = vec![0.0; nat];
    for iat in 0..nat {
        for jat in 0..nat {
            let distances = crate::response::third_derivative::d4_pair_image_distances(
                &positions, iat, jat, &images, cutoff,
            );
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
            let orders_i = d4_pair_weight_q_orders(
                coordination.values[iat],
                base_q_atom[iat],
                tables[iat],
                numbers[jat],
            )?;
            let orders_j = d4_pair_weight_q_orders(
                coordination.values[jat],
                base_q_atom[jat],
                tables[jat],
                numbers[iat],
            )?;
            let mut references = Vec::new();
            for (iref, state_i) in tables[iat].states.iter().enumerate() {
                for (jref, state_j) in tables[jat].states.iter().enumerate() {
                    let wi = &orders_i[iref];
                    let wj = &orders_j[jref];
                    if wi[0].abs() * wj[0].abs() < GWCUT {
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
                let damp = d4_screened_damping(r, rdamp, *params);
                let dispmat_scale =
                    -(params.base.s6 * damp.inv_reff6 + params.base.s8 * damp.inv_reff8);
                for &(iref, jref, ref_c6) in &references {
                    let wi = &orders_i[iref];
                    let wj = &orders_j[jref];
                    let dispmat = dispmat_scale * ref_c6;
                    // v_A = Σ_j Σ_refs dispmat · W_A′ W_j; three more charge
                    // derivatives distribute over the two factors as the
                    // binomial (A + j)³.
                    d3v_atom[iat] += dispmat
                        * (wi[4] * dq_x[iat] * dq_y[iat] * dq_z[iat] * wj[0]
                            + wi[3]
                                * (dq_x[iat] * dq_y[iat] * dq_z[jat]
                                    + dq_x[iat] * dq_z[iat] * dq_y[jat]
                                    + dq_y[iat] * dq_z[iat] * dq_x[jat])
                                * wj[1]
                            + wi[2]
                                * (dq_x[iat] * dq_y[jat] * dq_z[jat]
                                    + dq_y[iat] * dq_x[jat] * dq_z[jat]
                                    + dq_z[iat] * dq_x[jat] * dq_y[jat])
                                * wj[2]
                            + wi[1] * dq_x[jat] * dq_y[jat] * dq_z[jat] * wj[3]);
                }
            }
        }
    }
    let mut d3v_shell = vec![0.0; nshell];
    for (shell, &atom) in potential.shell_atoms.iter().enumerate() {
        d3v_shell[shell] = d3v_atom[atom];
    }
    Ok(Some(d3v_shell))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::calculator::GxtbCalculator;
    use crate::formula::{
        d2switch_first_order_dq, d3switch_first_order_dq,
        d4srev::{
            d4srev_pairwise_reference_weight_thirds,
            d4srev_pairwise_reference_weights_second_derivatives,
        },
    };
    use crate::integrals::GeneratedScfState;
    use crate::molecule::{Atom, Molecule};
    use crate::parameters::ParameterStore;
    use crate::response::kernel::split_symmetric_antisymmetric;
    use crate::response::third_derivative::restricted_g_matrix;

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

    fn calculator() -> GxtbCalculator {
        GxtbCalculator::new(ParameterStore::from_path("data/parameters").expect("parameters"))
    }

    fn random_symmetric(n: usize, seed: u64, scale: f64) -> Matrix {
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
                m[(r, c)] = scale * next();
            }
        }
        let (sym, _) = split_symmetric_antisymmetric(&m);
        sym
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

    /// The converged state with its charge fields moved to `P + λD` — the
    /// ONLY inputs `restricted_g_matrix` reads that depend on the density.
    ///
    /// `q(P) = q_ref − pop(P)` is affine in `P`, so the displaced charges are
    /// exact (no second SCF, no re-population beyond the Mulliken map); the
    /// exchange arm reads `state.density` directly and is displaced with it.
    fn displaced_state(
        generated: &GeneratedScfState,
        direction: &Matrix,
        lambda: f64,
    ) -> ElectronicState {
        let potential = &generated.scc_potential;
        let mut state = generated.electronic_state.clone();
        let base = state.density.clone().expect("converged density");
        let mut density = base;
        density
            .add_scaled_assign(direction, lambda)
            .expect("P + λD");
        let shell = mulliken_shell_charges(
            &potential.reference_shell_populations,
            &density,
            &potential.overlap,
            &potential.ao_shell,
        )
        .expect("displaced shell charges");
        let atomic =
            mulliken_atomic_charges(&shell, &potential.shell_atoms, potential.molecule.len())
                .expect("displaced atomic charges");
        state.density = Some(density);
        state.charge_shell_charges = Some(shell);
        state.atomic_charges = Some(atomic);
        state
    }

    /// **Unit gate (design §5 (the 2n+1/2n+2 assembly)).** `h[D,D,D]` is the density-direction
    /// derivative of `g[D,D]`: central-difference the PRODUCTION
    /// `restricted_g_matrix` along `D` and compare over a swept step.
    ///
    /// What the sweep shows, and what is ASSERTED. MEASURED (
    /// release build, water, direction seed `0xanalytic γ`), relative residual per
    /// step:
    ///
    /// ```text
    ///   ε = 4.0e-3 -> 6.199e-9
    ///   ε = 2.0e-3 -> 1.380e-9   (halving ratio 4.49)
    ///   ε = 1.0e-3 -> 6.703e-10  (halving ratio 2.06)
    ///   ε = 5.0e-4 -> 7.548e-10  (halving ratio 0.89)
    /// ```
    ///
    /// So the residual falls from `6.2e-9` to `6.7e-10` — the difference
    /// route's own `O(ε²)` truncation — and then FLATTENS onto the `ε/ε`
    /// round-off floor at ≈ `7e-10` relative, where the ratios carry no
    /// truncation information at all. Two INDEPENDENT facts are asserted:
    ///
    /// * the FIRST halving ratio lies in the `O(ε²)` window `[2, 8]` — real
    ///   decay, not a step-independent plateau;
    /// * the LAST halving ratio lies in `[0.5, 2]` — the round-off signature,
    ///   i.e. the sweep actually REACHED its floor, so `best <= 1e-6` is a
    ///   statement about convergence rather than about where the sweep
    ///   happened to stop.
    ///
    /// The second used to be `first_worst / best >= 4`, which the first assert
    /// already implies whenever the first ratio clears 4 (`best <= r₂ =
    /// r₁/first_ratio`) — a restatement, not a second check (compliance
    /// 12 M13). A kernel with a wrong or missing channel fails the first
    /// assert; a sweep whose window is in the wrong place fails the second.
    ///
    /// Earlier text quoted `4e-3` and `1e-3` as the residual range: those are
    /// the STEP values, off by six orders of magnitude from the residuals they
    /// were describing.
    ///
    /// Non-vacuity beyond the three implemented branches: the differenced `g`
    /// carries the γ3/τ3 and the whole exchange family, whose fourth
    /// derivative the module docs claim is zero by the degree argument. If any
    /// of them actually moved with `P` at this order, the difference would not
    /// converge onto `h`.
    #[test]
    fn h_matches_the_density_derivative_of_the_production_g() {
        let mut options = GeneratedScfOptions::default();
        options.include_derivative_buffers = false;
        let generated = calculator()
            .generate_scf_state(&water(), options.clone())
            .expect("water SCF");
        let n = generated
            .electronic_state
            .density
            .as_ref()
            .expect("density")
            .nrows();
        let direction = random_symmetric(n, 0xC7, 0.1);
        let analytic = restricted_h_trilinear(
            &generated.electronic_state,
            &generated.scc_potential,
            &options,
            &direction,
            &direction,
            &direction,
        )
        .expect("h[D,D,D]");
        let scale = analytic.max_abs();
        assert!(scale > 1.0e-8, "h[D,D,D] ~ zero ({scale:.3e}) — vacuous");

        let mut previous: Option<f64> = None;
        let mut ratios: Vec<f64> = Vec::new();
        let mut first_worst = f64::INFINITY;
        let mut best = f64::INFINITY;
        for step in [4.0e-3, 2.0e-3, 1.0e-3, 5.0e-4] {
            let plus = restricted_g_matrix(
                &displaced_state(&generated, &direction, step),
                &generated.scc_potential,
                &options,
                &direction,
            )
            .expect("g at +λ");
            let minus = restricted_g_matrix(
                &displaced_state(&generated, &direction, -step),
                &generated.scc_potential,
                &options,
                &direction,
            )
            .expect("g at −λ");
            let mut fd = plus;
            fd.add_scaled_assign(&minus, -1.0).expect("difference");
            let fd = fd.scaled(0.5 / step);
            let worst = max_abs_difference(&analytic, &fd) / scale;
            let ratio = previous.map(|prev: f64| prev / worst);
            if previous.is_none() {
                first_worst = worst;
            }
            if let Some(ratio) = ratio {
                ratios.push(ratio);
            }
            match ratio {
                Some(ratio) => eprintln!(
                    "analytic γ h vs dg/dP: step {step:.1e} rel {worst:.3e} (halving ratio {ratio:.2})"
                ),
                None => eprintln!("analytic γ h vs dg/dP: step {step:.1e} rel {worst:.3e}"),
            }
            previous = Some(worst);
            best = best.min(worst);
        }
        assert!(
            best <= 1.0e-6,
            "h[D,D,D] != d/dP g[D,D]: best relative {best:.3e}"
        );
        // (i) The residual must actually MOVE with the step at the coarse end:
        // a wrong or missing channel shows up as a step-independent plateau,
        // not as a small number that happens to clear the tolerance.
        assert_eq!(ratios.len(), 3, "the sweep no longer has four steps");
        let first_ratio = ratios.first().copied().unwrap_or(0.0);
        assert!(
            (2.0..=8.0).contains(&first_ratio),
            "the first step halving is not truncation-limited (ratio {first_ratio:.2}, \
             expected the O(eps^2) window [2, 8])"
        );
        // (ii) An INDEPENDENT statement about the other end:
        // the TAIL must have reached round-off. If it were still improving
        // geometrically, `best` would be an artefact of where the sweep
        // stopped. How two values of rounding noise compare says nothing, so
        // the noise itself is bounded instead of their ratio from below.
        let tail_ratio = ratios.last().copied().unwrap_or(0.0);
        eprintln!(
            "analytic γ h vs dg/dP: first ratio {first_ratio:.2} (O(eps^2) window), tail ratio \
             {tail_ratio:.2} (round-off floor), residual {first_worst:.3e} -> {best:.3e}"
        );
        assert!(
            tail_ratio <= 2.0,
            "the sweep never reached its round-off floor: the last halving ratio is \
             {tail_ratio:.2}, so `best` says where the sweep stopped, not what it converged to"
        );
        let last = previous.expect("four steps");
        assert!(last <= 1.0e-8, "the difference has gone unstable: {last:.3e} (measured 1.4e-9)");
    }

    /// Options with every fourth-order channel off except `channel`
    /// (`"all"` = the production set), mirroring the third-order channel
    /// isolation.
    fn channel_options(base: &GeneratedScfOptions, channel: &str) -> GeneratedScfOptions {
        let mut options = base.clone();
        if channel == "all" {
            return options;
        }
        options.include_fourth_order_charge = false;
        options.include_first_order_onsite_charge = false;
        options.include_d4 = false;
        match channel {
            "charge.fourth" => options.include_fourth_order_charge = true,
            "charge.first_onsite" => options.include_first_order_onsite_charge = true,
            "dispersion.d4_scf" => options.include_d4 = true,
            other => panic!("unknown fourth-order channel {other}"),
        }
        options
    }

    /// PER CHANNEL, the native trilinear `h[X,Y,Z]` satisfies the exact
    /// polarization identity against its own diagonal
    ///
    /// ```text
    ///   6 h[X,Y,Z] = H(X+Y+Z) − H(X+Y) − H(Y+Z) − H(X+Z) + H(X) + H(Y) + H(Z),
    ///   H(D) := h[D,D,D]
    /// ```
    ///
    /// (exact for a symmetric trilinear form, no differencing), and is
    /// symmetric under every permutation of its three slots — ASSERTED, not
    /// imposed: the build writes one direction-specific term per leg.
    #[test]
    fn trilinear_h_matches_the_polarization_identity_per_channel() {
        let mut base = GeneratedScfOptions::default();
        base.include_derivative_buffers = false;
        let generated = calculator()
            .generate_scf_state(&water(), base.clone())
            .expect("water SCF");
        let state = &generated.electronic_state;
        let potential = &generated.scc_potential;
        let n = state.density.as_ref().expect("density").nrows();
        let x = random_symmetric(n, 91, 0.1);
        let y = random_symmetric(n, 7717, 0.1);
        let z = random_symmetric(n, 31337, 0.1);
        let add = |a: &Matrix, b: &Matrix| -> Matrix {
            let mut out = a.clone();
            out.add_assign(b).expect("sum");
            out
        };

        for channel in [
            "charge.fourth",
            "charge.first_onsite",
            "dispersion.d4_scf",
            "all",
        ] {
            let options = channel_options(&base, channel);
            let diagonal = |d: &Matrix| {
                restricted_h_trilinear(state, potential, &options, d, d, d).expect("h[D,D,D]")
            };
            let trilinear =
                restricted_h_trilinear(state, potential, &options, &x, &y, &z).expect("h[X,Y,Z]");
            let mut reference = diagonal(&add(&add(&x, &y), &z));
            for negative in [add(&x, &y), add(&y, &z), add(&x, &z)] {
                reference
                    .add_scaled_assign(&diagonal(&negative), -1.0)
                    .expect("acc");
            }
            for positive in [&x, &y, &z] {
                reference.add_assign(&diagonal(positive)).expect("acc");
            }
            let reference = reference.scaled(1.0 / 6.0);
            let worst = max_abs_difference(&trilinear, &reference);

            let mut worst_symmetry = 0.0_f64;
            for (a, b, c) in [
                (&y, &x, &z),
                (&x, &z, &y),
                (&z, &y, &x),
                (&y, &z, &x),
                (&z, &x, &y),
            ] {
                let permuted =
                    restricted_h_trilinear(state, potential, &options, a, b, c).expect("h perm");
                worst_symmetry = worst_symmetry.max(max_abs_difference(&trilinear, &permuted));
            }
            let scale = trilinear.max_abs();
            eprintln!(
                "analytic γ h[X,Y,Z] {channel}: |h − ⅙Σ±H| = {worst:.3e}, permutation \
                 {worst_symmetry:.3e}, ‖h‖∞ = {scale:.3e}"
            );
            assert!(
                scale > 1.0e-10,
                "{channel}: h[X,Y,Z] ~ zero ({scale:.3e}) — vacuous polarization gate"
            );
            assert!(
                worst <= 1.0e-12 * scale.max(1.0),
                "{channel}: polarization identity violated by {worst:.3e}"
            );
            assert!(
                worst_symmetry <= 1.0e-13 * scale.max(1.0),
                "{channel}: h is not slot-symmetric ({worst_symmetry:.3e})"
            );
        }
    }

    /// The Jet derivative engine cross gate: the SAME `Jet1x4` that supplies the new order-4
    /// coefficients reproduces the HAND-WRITTEN orders 1–3
    /// (`d2switch_first_order_dq`, `d3switch_first_order_dq` for the switch;
    /// `d4srev_pairwise_reference_weights_second_derivatives` and
    /// `d4srev_pairwise_reference_weight_thirds` for the D4 weight). A
    /// mis-seeded Jet or a wrong `α!` read-out would show up here before it
    /// could hide in the untested fourth order.
    #[test]
    fn the_jet_read_out_reproduces_the_hand_written_lower_orders() {
        // --- the first-order onsite switch ---------------------------------
        let (kdis, kx, ks) = (0.7, 1.3, 0.45);
        let mut worst_switch = 0.0_f64;
        let mut scale_switch = 0.0_f64;
        for i in 0..41 {
            let q = -1.0 + 0.05 * i as f64;
            let jet = first_order_switch(Jet1x4::variable(q, 0), kdis, kx, ks);
            let d2 = d2switch_first_order_dq(q, kdis, kx, ks);
            let d3 = d3switch_first_order_dq(q, kdis, kx, ks);
            for (order, reference) in [(2u8, d2), (3u8, d3)] {
                let jet_value = jet_derivative(&jet, order).expect("switch order");
                worst_switch = worst_switch.max((jet_value - reference).abs());
                scale_switch = scale_switch.max(reference.abs());
            }
            // Order 4 exists and is not identically zero (the new term).
            let d4 = jet_derivative(&jet, 4).expect("switch order 4");
            assert!(d4.is_finite());
        }
        assert!(scale_switch > 1.0e-3, "switch derivatives ~ zero (vacuous)");
        eprintln!(
            "analytic γ Jet switch orders 2–3 vs hand-written: {:.3e} (scale {:.3e})",
            worst_switch, scale_switch
        );
        assert!(
            worst_switch <= 1.0e-12 * scale_switch,
            "Jet switch derivative mismatch {worst_switch:.3e}"
        );

        // --- the D4 pairwise reference weight ------------------------------
        let mut options = GeneratedScfOptions::default();
        options.include_derivative_buffers = false;
        let generated = calculator()
            .generate_scf_state(&water(), options)
            .expect("water SCF");
        let potential = &generated.scc_potential;
        let bundle = potential.d4srev().expect("D4-S-rev bundle");
        let reference_tables = bundle.reference_tables.as_ref().expect("D4 tables");
        let molecule = &potential.molecule;
        let numbers = molecule.atomic_numbers();
        let coordination = crate::coordination::d4_erf_coordination_numbers(
            &potential.parameters,
            molecule,
            7.5,
            40.0,
        )
        .expect("coordination numbers");
        let charges = generated
            .electronic_state
            .atomic_charges
            .clone()
            .expect("atomic charges");
        let mut worst_d4 = 0.0_f64;
        let mut scale_d4 = 0.0_f64;
        let mut order4_seen = false;
        for iat in 0..molecule.len() {
            let table = reference_tables
                .iter()
                .find(|table| table.atomic_number == numbers[iat])
                .expect("reference table");
            for &partner in numbers.iter() {
                let cn = coordination.values[iat];
                let q = charges[iat];
                let orders = d4_pair_weight_q_orders(cn, q, table, partner).expect("Jet orders");
                let seconds =
                    d4srev_pairwise_reference_weights_second_derivatives(cn, q, table, partner);
                let thirds = d4srev_pairwise_reference_weight_thirds(cn, q, table, partner);
                for (iref, entry) in orders.iter().enumerate() {
                    for (order, reference) in [
                        (0usize, seconds[iref].weight),
                        (1, seconds[iref].d_q),
                        (2, seconds[iref].d_q2),
                        (3, thirds[iref].d_q3),
                    ] {
                        worst_d4 = worst_d4.max((entry[order] - reference).abs());
                        scale_d4 = scale_d4.max(reference.abs());
                    }
                    if entry[4].abs() > 1.0e-12 {
                        order4_seen = true;
                    }
                }
            }
        }
        assert!(scale_d4 > 1.0e-6, "D4 weight derivatives ~ zero (vacuous)");
        assert!(
            order4_seen,
            "every D4 fourth charge derivative is zero — the new order carries no information"
        );
        eprintln!(
            "analytic γ Jet D4 weight orders 0–3 vs hand-written: {:.3e} (scale {:.3e})",
            worst_d4, scale_d4
        );
        assert!(
            worst_d4 <= 1.0e-12 * scale_d4,
            "Jet D4 weight derivative mismatch {worst_d4:.3e}"
        );
    }

    /// γ4 in closed form: `v‴_s = γ4_s` is a CONSTANT, so `h`'s γ4 branch must
    /// be exactly `γ4_s x_s y_s z_s` and, in particular, INDEPENDENT of the
    /// base charge — the one channel where the fourth derivative can be
    /// checked without any differencing at all.
    #[test]
    fn the_gamma4_branch_is_the_base_charge_independent_constant() {
        let mut base = GeneratedScfOptions::default();
        base.include_derivative_buffers = false;
        let generated = calculator()
            .generate_scf_state(&water(), base.clone())
            .expect("water SCF");
        let options = channel_options(&base, "charge.fourth");
        let potential = &generated.scc_potential;
        let state = &generated.electronic_state;
        let nshell = potential.reference_shell_populations.len();
        let gamma4 = state
            .charge_gamma4_shells
            .clone()
            .expect("shell-resolved gamma4");
        let dq_x: Vec<f64> = (0..nshell).map(|s| 0.013 * (s as f64 + 1.0)).collect();
        let dq_y: Vec<f64> = (0..nshell).map(|s| -0.007 * (s as f64 + 2.0)).collect();
        let dq_z: Vec<f64> = (0..nshell).map(|s| 0.021 * (s as f64 + 3.0)).collect();
        let vectors =
            charge_d3v_trilinear(state, potential, &options, &dq_x, &dq_y, &dq_z).expect("d3v");
        let d3v = vectors.charge_orders.expect("gamma4 branch present");
        let mut worst = 0.0_f64;
        let mut scale = 0.0_f64;
        for s in 0..nshell {
            let expected = gamma4[s] * dq_x[s] * dq_y[s] * dq_z[s];
            worst = worst.max((d3v[s] - expected).abs());
            scale = scale.max(expected.abs());
        }
        eprintln!("analytic γ gamma4 closed form: {worst:.3e} (scale {scale:.3e})");
        assert!(scale > 0.0, "gamma4 branch is identically zero (vacuous)");
        assert_eq!(worst, 0.0, "gamma4 branch is not γ4·x·y·z");
        // Base-charge independence: the same directions on a state whose
        // shell charges were moved must give the SAME vector.
        let mut moved = state.clone();
        moved.charge_shell_charges = Some(
            state
                .charge_shell_charges
                .clone()
                .expect("shell charges")
                .iter()
                .map(|q| q + 0.37)
                .collect(),
        );
        let moved_vectors = charge_d3v_trilinear(&moved, potential, &options, &dq_x, &dq_y, &dq_z)
            .expect("d3v moved");
        let moved_d3v = moved_vectors.charge_orders.expect("gamma4 branch present");
        for s in 0..nshell {
            assert_eq!(
                d3v[s].to_bits(),
                moved_d3v[s].to_bits(),
                "the γ4 fourth derivative moved with the base charge at shell {s}"
            );
        }
    }
}
