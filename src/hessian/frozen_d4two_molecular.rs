// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Molecular frozen-density Cartesian Hessian (3N x 3N) of the **production**
//! g-xTB D4 two-body dispersion.
//!
//! ## Why a dedicated assembler (pairwise vs per-atom)
//!
//! Production g-xTB evaluates the charge-dependent D4 two-body energy through
//! [`crate::formula::d4srev_pairwise_scf_energy_potential`] (called from
//! `calculator/assembly.rs` and `integrals/potential.rs`). That routine is
//! *PAIRWISE*: each atom's reference weights are rebuilt for every partner via
//! [`crate::formula::d4srev_pairwise_reference_weights`]`(cn, q, table,
//! partner_Z)`, whose Gaussian width factor depends on the PARTNER's Z. Hence
//!
//! ```text
//! C6_ij = I( alpha_i(from partner Z_j), alpha_j(from partner Z_i) )
//! ```
//!
//! does NOT factor through a single per-atom polarizability, so the existing
//! per-atom-model assembler
//! [`crate::hessian::d4_two_body_frozen_density_hessian_from_model`] (which
//! consumes one [`crate::formula::D4PolarizabilityDerivatives`] per atom) does
//! not reproduce it. This module rebuilds the pairwise `C6_ij` and its
//! `(q_i, q_j, CN_i, CN_j)` gradient/Hessian per pair via the FD-validated
//! [`crate::formula::d4srev::d4_pairwise_c6_second_derivatives`], then feeds the
//! result through the SAME geometry chain-rule scatter
//! ([`crate::hessian::accumulate_pair_rqcn_hessian`]) the other classical
//! two-body Hessians use.
//!
//! ## Radial form: production uses the SCREENED (erf) damping, not rational BJ
//!
//! The production pairwise energy loop uses the erf-screened effective distance
//! ([`crate::formula`]'s `d4_screened_damping`), NOT the Becke-Johnson rational
//! damping that the generic
//! [`crate::formula::d4_two_body_pair_energy_second_derivatives`] assumes. Its
//! per-pair energy is
//!
//! ```text
//! E_ij = - C6_ij * G(r),   G(r) = s6 * reff^-6 + s8 * reff^-8,
//! reff = r + r0 * screen,  r0 = a1*rdamp + a2,
//! screen = 1/2 (1 + erf(-a3 (r - a4*rdamp))),  rdamp = sqrt(3 r4r2_i r4r2_j).
//! ```
//!
//! Note there is NO `c8 = kappa*c6` split here: both the `s6` and `s8` powers of
//! `reff` multiply the SAME `C6`. Because `E` is LINEAR in `C6` and `r0`/`rdamp`
//! are element-constant (no charge/CN response), the pair second derivatives in
//! `v = (r, q_i, q_j, CN_i, CN_j)` are exactly the linear-in-C6 composition
//!
//! ```text
//! dE/dr        = -C6 * G'(r)
//! dE/dv_k      = -G(r) * dC6/dv_k                 (k = q_i, q_j, CN_i, CN_j)
//! d2E/dr2      = -C6 * G''(r)
//! d2E/dr dv_k  = -G'(r) * dC6/dv_k                (r-C6 cross)
//! d2E/dv_k dv_l= -G(r) * d2C6/dv_k dv_l           (NO C6_a*C6_b term)
//! ```
//!
//! i.e. structurally identical to
//! [`crate::formula::d4_two_body_pair_energy_second_derivatives`] but with the
//! SCREENED `(G, G', G'')` computed here by
//! [`screened_radial_second_derivatives`].
//!
//! ## CPSCF note
//!
//! Whether the D4 two-body charge response belongs in the SCF Fock kernel `K`
//! depends on whether a self-consistent D4 Fock is active. In production the D4
//! two-body charge potential IS folded into the SCF (see
//! `integrals/potential.rs`, `charge.d4`), so the `dq_dr`/`d2q_dr` passed here
//! are the fully self-consistent Mulliken-charge geometry derivatives and this
//! frozen-density Hessian is the explicit second derivative at that converged
//! density. If instead D4 were relaxed post-solve, the same `dq_dr` (the
//! response of the converged charges to geometry, `g_aP : P_b`) would be
//! supplied. Either way this assembler only consumes the descriptor geometry
//! derivatives, so it is agnostic to that choice.
//!
//! The top-level wiring into `frozen_total.rs` (the integrator that gathers the
//! shared `dq/dCN` derivatives and the D4 tables) HAS landed: it calls
//! [`d4_two_body_pairwise_molecular_frozen_density_hessian`] and
//! [`d4_two_body_pairwise_periodic_frozen_density_hessian`] from the D4 block of
//! `frozen_density_hessian`. Nothing in this module is `dead_code` in a non-test
//! lib build, so it carries no module-wide exemption; the `#[cfg(test)]`
//! finite-difference test exercises the same entry points end to end.

use crate::error::{GxtbError, Result};
use crate::formula::d4srev::fade::PAIR_FADE;
use crate::formula::special::erf;
use crate::formula::{D4ElementReferenceTable, D4SRevParameters};
use crate::hessian::terms::{SiteChain, SiteCurvature};
use crate::matrix::Matrix;

/// Screened radial factor `G(r) = s6 reff^-6 + s8 reff^-8` (so `E = -C6 * G`)
/// and its first/second derivatives in `r`, for the production erf-screened D4
/// two-body damping. `reff = r + r0 * screen`, `r0 = a1*rdamp + a2`,
/// `screen = 1/2 (1 + erf(-a3 (r - a4*rdamp)))`. `rdamp` is element-constant, so
/// only `r` varies here.
///
/// This mirrors the value/first-derivative already computed inside
/// `d4_screened_damping` + the production energy loop
/// ([`crate::formula::d4srev_pairwise_scf_energy_potential`]); the value equals
/// `-dispmat_scale` and `dg_dr` equals `-d_dispmat_scale_dr` there. The second
/// derivative `d2g_dr2` is the new piece the Hessian needs.
#[derive(Clone, Copy, Debug, PartialEq)]
struct ScreenedRadial {
    /// `G(r)` such that `E = -C6 * G` (`= -dE/dC6`).
    g: f64,
    dg_dr: f64,
    d2g_dr2: f64,
}

fn screened_radial_second_derivatives(
    r: f64,
    rdamp: f64,
    params: D4SRevParameters,
) -> ScreenedRadial {
    let s6 = params.base.s6;
    let s8 = params.base.s8;
    let a1 = params.base.a1;
    let a2 = params.base.a2;
    let a3 = params.a3;
    let a4 = params.a4;

    let r0 = a1 * rdamp + a2;
    // screen(r) = 1/2 (1 + erf(arg)), arg = -a3 (r - a4 rdamp); rdamp constant.
    let arg = -a3 * (r - a4 * rdamp);
    let darg_dr = -a3;
    let inv_sqrt_pi = 1.0 / std::f64::consts::PI.sqrt();
    let gauss = (-arg * arg).exp() * inv_sqrt_pi; // d(erf)/d(arg)
    let screen = 0.5 * (1.0 + erf(arg));
    // dscreen/dr = gauss * darg/dr.
    let dscreen_dr = gauss * darg_dr;
    // d2screen/dr2 = d(gauss)/dr * darg/dr, d(gauss)/dr = -2 arg gauss darg/dr.
    let d2screen_dr2 = (-2.0 * arg * gauss * darg_dr) * darg_dr;

    let reff = r + r0 * screen;
    let dreff_dr = 1.0 + r0 * dscreen_dr;
    let d2reff_dr2 = r0 * d2screen_dr2;

    if reff.abs() <= 1.0e-30 {
        return ScreenedRadial {
            g: 0.0,
            dg_dr: 0.0,
            d2g_dr2: 0.0,
        };
    }
    if PAIR_FADE.acts(r, params) {
        // u = w/reff, G = s6 u⁶ + s8 u⁸.
        let [w, dw, d2w] = PAIR_FADE.derivatives(r);
        let u = w / reff;
        let du = (dw - u * dreff_dr) / reff;
        let d2u = (d2w - 2.0 * du * dreff_dr - u * d2reff_dr2) / reff;
        let by_u = 6.0 * s6 * u.powi(5) + 8.0 * s8 * u.powi(7);
        return ScreenedRadial {
            g: s6 * u.powi(6) + s8 * u.powi(8),
            dg_dr: by_u * du,
            d2g_dr2: (30.0 * s6 * u.powi(4) + 56.0 * s8 * u.powi(6)) * du * du + by_u * d2u,
        };
    }
    let inv = 1.0 / reff;
    let inv6 = inv.powi(6);
    let inv8 = inv.powi(8);
    let inv7 = inv6 * inv;
    let inv9 = inv8 * inv;
    let inv10 = inv9 * inv;

    // G = s6 reff^-6 + s8 reff^-8.
    let g = s6 * inv6 + s8 * inv8;
    // G' = -(6 s6 reff^-7 + 8 s8 reff^-9) reff'.
    let dg_dr = -(6.0 * s6 * inv7 + 8.0 * s8 * inv9) * dreff_dr;
    // G'' via product/chain rule on each power:
    //   d/dr[reff^-n] = -n reff^-(n+1) reff'
    //   d2/dr2[reff^-n] = n(n+1) reff^-(n+2) (reff')^2 - n reff^-(n+1) reff''
    let d2g_dr2 = s6 * (42.0 * inv8 * dreff_dr * dreff_dr - 6.0 * inv7 * d2reff_dr2)
        + s8 * (72.0 * inv10 * dreff_dr * dreff_dr - 8.0 * inv9 * d2reff_dr2);

    ScreenedRadial { g, dg_dr, d2g_dr2 }
}

/// Per-pair energy Hessian in `v = (r, q_i, q_j, CN_i, CN_j)` for the screened
/// D4 two-body pair `E = -C6 * G(r)` (linear in `C6`). `c6`/`dc6`/`d2c6` are the
/// pairwise `C6_ij` value and its `(q_i, q_j, CN_i, CN_j)` gradient/Hessian.
fn screened_pair_energy_second_derivatives(
    r: f64,
    rdamp: f64,
    c6: f64,
    dc6: [f64; 4],
    d2c6: [[f64; 4]; 4],
    params: D4SRevParameters,
) -> ([f64; 5], [[f64; 5]; 5]) {
    let rad = screened_radial_second_derivatives(r, rdamp, params);
    let (g, gp, gpp) = (rad.g, rad.dg_dr, rad.d2g_dr2);
    let mut gradient = [0.0f64; 5];
    gradient[0] = -c6 * gp;
    for k in 0..4 {
        gradient[1 + k] = -g * dc6[k];
    }
    let mut hessian = [[0.0f64; 5]; 5];
    hessian[0][0] = -c6 * gpp;
    for k in 0..4 {
        hessian[0][1 + k] = -gp * dc6[k];
        hessian[1 + k][0] = hessian[0][1 + k];
    }
    for k in 0..4 {
        for l in 0..4 {
            hessian[1 + k][1 + l] = -g * d2c6[k][l];
        }
    }
    (gradient, hessian)
}

/// `r4r2` expectation value of an element's first (ground) reference state, used
/// for the element-constant screened-damping radius `rdamp = sqrt(3 r4r2_i r4r2_j)`.
/// Matches the production pairwise energy loop exactly (`states.first().r4r2`).
fn table_r4r2(table: &D4ElementReferenceTable) -> f64 {
    table.states.first().map(|state| state.r4r2).unwrap_or(0.0)
}

/// Molecular frozen-density Cartesian Hessian (`3N x 3N`) of the **production**
/// pairwise (partner-Z, `d4srev`) D4 two-body dispersion at a fixed density.
///
/// The energy is `E = -Sum_{i<j} C6_ij * G(r_ij)` with the pairwise `C6_ij` (both
/// atoms' reference weights rebuilt with the partner's Z) and the erf-screened
/// radial `G` above; this returns the exact frozen-density second derivative
/// (the explicit `d2E/dR dR'` at fixed charges/CN response). Density relaxation
/// (CPSCF `dP/dR`) is handled elsewhere; see the module docs on the CPSCF note.
///
/// # Arguments and their production sources
/// - `atomic_numbers` (`nat`): element Z per atom (`molecule.atomic_numbers()`).
///   Used both to select each atom's reference table and as the PARTNER Z that
///   drives the pairwise reference-weight width factor.
/// - `positions` (`nat`): Cartesian coordinates in bohr
///   (`molecule.atoms()[a].position`). The distance descriptor `r_ij` and its
///   geometry derivatives are formed internally from these.
/// - `charges` (`nat`): frozen-density **Mulliken atomic charges** at the
///   converged density (the same `charges` production passes to
///   [`crate::formula::d4srev_pairwise_scf_energy_potential`]).
/// - `coordination_numbers` (`nat`): the **D4 erf CN** (steepness 7.5, cutoff 40
///   bohr) from `crate::coordination::d4_erf_coordination_numbers(params,
///   molecule, 7.5, 40.0)` -- NOT the g-xTB erf CN used by the repulsion/H0
///   channels. This is the CN production feeds the D4 SCF energy.
/// - `frequencies`: the Casimir-Polder imaginary-frequency grid
///   (`bundle.frequencies` on the state's dispersion bundle, i.e. parameter `freq`).
/// - `reference_tables`: the per-element `d4srev` reference tables
///   (`bundle.reference_tables`, built by
///   `crate::integrals::build_d4_reference_tables`).
/// - `params`: the `d4srev` damping/scaling parameters (`bundle.parameters`);
///   `s6`, `s8`, `a1`, `a2` from `params.base`, plus the screening `a3`, `a4`.
/// - `dq_dr` / `d2q_dr` (`nat` each): `dq_a/dR` (length `3N`) and `d2q_a/dR2`
///   (`3N x 3N`) of the atomic Mulliken charges -- the SAME arrays the repulsion
///   / D4 blocks in `frozen_total.rs` gather (`derivatives.dq_dr` /
///   `derivatives.d2q_dr`, from the frozen-density overlap Hessian
///   `crate::hessian::overlap`).
/// - `dcn_dr` / `d2cn_dr` (`nat` each): `dCN_a/dR` (length `3N`) and `d2CN_a/dR2`
///   (`3N x 3N`) of the **D4 erf CN** (consistent with `coordination_numbers`).
///   NOTE: these must be the D4 erf-CN (7.5/40) derivatives; do not reuse the
///   g-xTB erf-CN derivatives that `frozen_total.rs` builds for repulsion.
/// - `cutoff`: real-space distance cutoff (bohr). Production
///   [`crate::formula::d4srev_pairwise_scf_energy_potential`] applies NO upper
///   cutoff (only skips `r <= 1e-14`); pass `f64::INFINITY` for bit-faithful
///   behavior, or a finite value (e.g. 60-72 bohr) for large-system speed.
///
/// Returns a zero `3N x 3N` matrix when D4 is inactive (empty tables or
/// frequencies), matching the "D4 off" energy contribution of zero.
#[allow(clippy::too_many_arguments)]
pub(crate) fn d4_two_body_pairwise_molecular_frozen_density_hessian(
    atomic_numbers: &[u8],
    positions: &[[f64; 3]],
    charges: &[f64],
    coordination_numbers: &[f64],
    frequencies: &[f64],
    reference_tables: &[D4ElementReferenceTable],
    params: D4SRevParameters,
    dq_dr: &[Vec<f64>],
    mut charge: SiteCurvature<'_>,
    dcn_dr: &[Vec<f64>],
    d2cn_dr: &[Matrix],
    cutoff: f64,
) -> Result<Matrix> {
    use rayon::prelude::*;

    let nat = positions.len();
    let ndof = 3 * nat;

    // Guard: D4 inactive -> zero contribution.
    if frequencies.is_empty() || reference_tables.is_empty() || nat == 0 {
        return Ok(Matrix::zeros(ndof, ndof));
    }

    for (name, len) in [
        ("atomic_numbers", atomic_numbers.len()),
        ("charges", charges.len()),
        ("coordination_numbers", coordination_numbers.len()),
        ("dq_dr", dq_dr.len()),
        ("d2q_dr", charge.sites()),
        ("dcn_dr", dcn_dr.len()),
        ("d2cn_dr", d2cn_dr.len()),
    ] {
        if len != nat {
            return Err(GxtbError::DimensionMismatch {
                context: format!("D4 two-body pairwise molecular Hessian {name}"),
                expected: format!("{nat} atom entries"),
                actual: format!("{len} entries"),
            });
        }
    }

    // Resolve each atom's reference table once (by Z).
    let tables: Vec<&D4ElementReferenceTable> = atomic_numbers
        .iter()
        .map(|&z| {
            reference_tables
                .iter()
                .find(|table| table.atomic_number == z)
                .ok_or_else(|| GxtbError::MissingParameter(format!("D4 reference table for Z={z}")))
        })
        .collect::<Result<_>>()?;
    for table in &tables {
        for state in &table.states {
            if state.polarizability.len() != frequencies.len() {
                return Err(GxtbError::DimensionMismatch {
                    context: "D4 two-body pairwise molecular Hessian polarizability grid"
                        .to_string(),
                    expected: format!("{} frequency-grid values", frequencies.len()),
                    actual: format!("{} polarizability values", state.polarizability.len()),
                });
            }
        }
    }

    // Enumerate the unordered pairs within cutoff.
    let pair_list: Vec<(usize, usize, f64)> = (0..nat)
        .flat_map(|i| ((i + 1)..nat).map(move |j| (i, j)))
        .filter_map(|(i, j)| {
            let rvec = [
                positions[i][0] - positions[j][0],
                positions[i][1] - positions[j][1],
                positions[i][2] - positions[j][2],
            ];
            let r = (rvec[0] * rvec[0] + rvec[1] * rvec[1] + rvec[2] * rvec[2]).sqrt();
            if r <= 1.0e-14 || r > cutoff {
                None
            } else {
                Some((i, j, r))
            }
        })
        .collect();

    // Per-pair (r, q_i, q_j, CN_i, CN_j) gradient + Hessian. The intrinsically
    // expensive part is the partner-Z pairwise C6 rebuild (reference weights +
    // Casimir-Polder integrals) -- parallelize it; the geometry scatter into the
    // shared Matrix runs serially afterwards to stay allocation-free per thread.
    let pair_terms: Vec<(usize, usize, [f64; 5], [[f64; 5]; 5])> = pair_list
        .par_iter()
        .map(|&(i, j, r)| {
            // Pairwise C6_ij value + (q_i,q_j,CN_i,CN_j) grad/Hessian (partner-Z).
            let c6 = crate::formula::d4srev::d4_pairwise_c6_second_derivatives(
                frequencies,
                coordination_numbers[i],
                charges[i],
                tables[i],
                coordination_numbers[j],
                charges[j],
                tables[j],
            )?;
            let rdamp = (3.0 * table_r4r2(tables[i]) * table_r4r2(tables[j])).sqrt();
            let (grad5, hess5) = screened_pair_energy_second_derivatives(
                r,
                rdamp,
                c6.value,
                c6.gradient,
                c6.hessian,
                params,
            );
            Ok((i, j, grad5, hess5))
        })
        .collect::<Result<Vec<_>>>()?;

    let mut chain = SiteChain::new(nat, 2 * nat);
    for (i, j, grad5, hess5) in &pair_terms {
        let vector = std::array::from_fn(|axis| positions[*i][axis] - positions[*j][axis]);
        chain.add_pair([*i, *j], vector, 1.0, grad5, hess5);
    }
    chain.finish_pairs(dq_dr, &mut charge, dcn_dr, d2cn_dr)
}

/// PERIODIC sibling of [`d4_two_body_pairwise_molecular_frozen_density_hessian`]
/// (the periodic Γ Hessian work) — the SAME partner-Z pairwise `C6` model the production periodic
/// D4 energy uses, with the home pair loop replaced by an image sum.
///
/// ★ Walk convention taken from THIS term's value builder
/// (`d4srev_pairwise_scf_energy_potential_images`): the FULL ordered `(i, j)`
/// double loop with a `½` prefactor, skipping only a self-pair's HOME image.
/// Mirrored here as `i ≤ j` with weight `1` off-diagonal (the `(j, i)` order
/// supplies the other half) and `½` for `i == j` self-images. ★ The `C6` model
/// is IMAGE-INDEPENDENT — it is a function of the two atoms' charges and
/// coordination numbers — so the expensive partner-Z rebuild runs ONCE per
/// pair and only the distance is image-summed. ★ A self-image bond carries no
/// distance channel (`r = |T|` is position-independent) but its `q`/`CN` legs
/// stay live.
#[allow(clippy::too_many_arguments)]
pub(crate) fn d4_two_body_pairwise_periodic_frozen_density_hessian(
    molecule: &crate::molecule::Molecule,
    cell: &crate::periodic::Lattice,
    atomic_numbers: &[u8],
    charges: &[f64],
    coordination_numbers: &[f64],
    frequencies: &[f64],
    reference_tables: &[D4ElementReferenceTable],
    params: D4SRevParameters,
    dq_dr: &[Vec<f64>],
    mut charge: SiteCurvature<'_>,
    dcn_dr: &[Vec<f64>],
    d2cn_dr: &[Matrix],
    cutoff: f64,
) -> Result<Matrix> {
    use rayon::prelude::*;

    let positions: Vec<[f64; 3]> = molecule.atoms().iter().map(|atom| atom.position).collect();
    let nat = positions.len();
    let ndof = 3 * nat;
    if frequencies.is_empty() || reference_tables.is_empty() || nat == 0 {
        return Ok(Matrix::zeros(ndof, ndof));
    }

    let tables: Vec<&D4ElementReferenceTable> = atomic_numbers
        .iter()
        .map(|&z| {
            reference_tables
                .iter()
                .find(|table| table.atomic_number == z)
                .ok_or_else(|| GxtbError::MissingParameter(format!("D4 reference table for Z={z}")))
        })
        .collect::<Result<_>>()?;

    let images = crate::periodic::lattice_translations_within(
        cell,
        cutoff,
        crate::periodic::pair_margin(cell, molecule.atoms()),
    )?;

    // Image-INDEPENDENT per-pair model data: one partner-Z rebuild per (i ≤ j).
    let pairs: Vec<(usize, usize)> = (0..nat)
        .flat_map(|i| (i..nat).map(move |j| (i, j)))
        .collect();
    let pair_models: Vec<(usize, usize, crate::formula::D4C6SecondDerivatives, f64)> = pairs
        .par_iter()
        .map(|&(i, j)| {
            let c6 = crate::formula::d4srev::d4_pairwise_c6_second_derivatives(
                frequencies,
                coordination_numbers[i],
                charges[i],
                tables[i],
                coordination_numbers[j],
                charges[j],
                tables[j],
            )?;
            let rdamp = (3.0 * table_r4r2(tables[i]) * table_r4r2(tables[j])).sqrt();
            Ok((i, j, c6, rdamp))
        })
        .collect::<Result<Vec<_>>>()?;

    // The images of a pair share one coefficient and one set of descriptors.
    let mut chain = SiteChain::new(nat, 2 * nat);
    for (i, j, c6, rdamp) in &pair_models {
        let (i, j) = (*i, *j);
        let weight = if i == j { 0.5 } else { 1.0 };
        for image in &images {
            if i == j && image.is_home() {
                continue;
            }
            let t = image.translation;
            let rvec = [
                positions[i][0] - positions[j][0] + t[0],
                positions[i][1] - positions[j][1] + t[1],
                positions[i][2] - positions[j][2] + t[2],
            ];
            let r = (rvec[0] * rvec[0] + rvec[1] * rvec[1] + rvec[2] * rvec[2]).sqrt();
            if r <= 1.0e-14 || r > cutoff {
                continue;
            }
            let (gradient, second) = screened_pair_energy_second_derivatives(
                r,
                *rdamp,
                c6.value,
                c6.gradient,
                c6.hessian,
                params,
            );
            chain.add_pair([i, j], rvec, weight, &gradient, &second);
        }
    }
    chain.finish_pairs(dq_dr, &mut charge, dcn_dr, d2cn_dr)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::formula::{
        D4ReferenceState, D4TanhParameters, d4srev_pairwise_scf_energy_potential,
    };

    /// Synthetic but structurally faithful `d4srev` reference table: two
    /// reference states, a partner-Z-dependent pair weight factor, and a tanh
    /// charge-scaling parameter block -- exactly the shape the production
    /// pairwise weights consume. `partner_wf[z-1]` is the width factor used when
    /// this element is paired with element `z`.
    fn make_table(
        atomic_number: u8,
        r4r2: f64,
        effective_charge: f64,
        hardness: f64,
        partner_wf: &[(u8, f64)],
    ) -> D4ElementReferenceTable {
        let mut pair_weight_factors = [0.0f64; 118];
        for &(z, wf) in partner_wf {
            pair_weight_factors[(z - 1) as usize] = wf;
        }
        let mk = |cn: f64, charge: f64, pol: Vec<f64>, gc: usize| D4ReferenceState {
            cn,
            charge,
            polarizability: pol,
            r4r2,
            weight: D4TanhParameters {
                cn_width: 3.0,
                a0: 1.0,
                a1: 0.55,
                x0: -0.1,
                k: 1.7,
            },
            gaussian_count: gc,
        };
        D4ElementReferenceTable {
            atomic_number,
            effective_charge,
            hardness,
            pair_weight_factors,
            states: vec![
                mk(0.60, 0.10, vec![1.30, 0.80, 0.35, 0.12], 3),
                mk(2.40, -0.20, vec![1.00, 0.60, 0.25, 0.08], 2),
            ],
        }
    }

    /// A tiny O/H "molecule" (Z=8, Z=1) with tables carrying each other's pair
    /// weight factors, so `d4srev_pairwise_scf_energy_potential` exercises the
    /// full partner-Z pairwise path.
    fn oh_setup() -> (
        Vec<u8>,
        Vec<f64>,
        Vec<D4ElementReferenceTable>,
        D4SRevParameters,
    ) {
        let atomic_numbers = vec![8u8, 1u8];
        let frequencies = vec![0.0f64, 0.4, 1.1, 2.3];
        let table_o = make_table(8, 3.10, 8.0, 0.50, &[(1, 4.0), (8, 5.0)]);
        let table_h = make_table(1, 1.55, 1.0, 0.90, &[(1, 2.5), (8, 3.5)]);
        // Non-trivial damping so both the s6 and s8 screened powers are active
        // and the erf screen has a real gradient at the test geometry.
        let params = D4SRevParameters {
            selector: 2,
            base: crate::formula::D4RevParameters {
                s6: 1.0,
                s8: 0.9,
                s9: 0.0,
                a1: 0.4,
                a2: 4.5,
            },
            a3: 0.53,
            a4: 0.65,
            kcn: 16.0,
            ncoord_cutoff: 7.5,
            periodic: false,
        };
        (atomic_numbers, frequencies, vec![table_o, table_h], params)
    }

    /// Production D4 two-body energy at an arbitrary geometry, with charges/CN
    /// supplied by the SMOOTH analytic descriptor model the Hessian is validated
    /// against. This is the FD oracle: it calls the REAL production routine
    /// [`d4srev_pairwise_scf_energy_potential`].
    #[allow(clippy::too_many_arguments)]
    fn production_energy(
        atomic_numbers: &[u8],
        positions: &[[f64; 3]],
        charges: &[f64],
        coordination_numbers: &[f64],
        frequencies: &[f64],
        tables: &[D4ElementReferenceTable],
        params: D4SRevParameters,
    ) -> f64 {
        d4srev_pairwise_scf_energy_potential(
            atomic_numbers,
            positions,
            charges,
            coordination_numbers,
            frequencies,
            tables,
            params,
        )
        .unwrap()
        .energy
    }

    // Smooth analytic descriptor model q_a(R), CN_a(R) with closed-form 1st/2nd
    // geometry derivatives, so the frozen-density Hessian (descriptor-agnostic)
    // can be validated against a finite difference of the production energy in
    // which the SAME model recomputes q/CN at each displaced geometry. The exact
    // functional form is immaterial -- only that value and derivatives are
    // mutually consistent (that consistency is precisely what the FD checks).
    //
    // q_a = qa0[a] + Sum_{b!=a} c_q * exp(-beta_q * r_ab^2)
    // CN_a = cn0[a] + Sum_{b!=a} c_c * exp(-beta_c * r_ab^2)
    struct Descriptors {
        qa0: Vec<f64>,
        cn0: Vec<f64>,
        c_q: f64,
        beta_q: f64,
        c_c: f64,
        beta_c: f64,
    }

    impl Descriptors {
        fn scalar(&self, positions: &[[f64; 3]], base: &[f64], coeff: f64, beta: f64) -> Vec<f64> {
            let nat = positions.len();
            let mut v = base.to_vec();
            for a in 0..nat {
                for b in 0..nat {
                    if a == b {
                        continue;
                    }
                    let d = [
                        positions[a][0] - positions[b][0],
                        positions[a][1] - positions[b][1],
                        positions[a][2] - positions[b][2],
                    ];
                    let r2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
                    v[a] += coeff * (-beta * r2).exp();
                }
            }
            v
        }
        fn charges(&self, positions: &[[f64; 3]]) -> Vec<f64> {
            self.scalar(positions, &self.qa0, self.c_q, self.beta_q)
        }
        fn coordination(&self, positions: &[[f64; 3]]) -> Vec<f64> {
            self.scalar(positions, &self.cn0, self.c_c, self.beta_c)
        }

        // First derivative d(value_a)/dR (length 3N) for one scalar field with the
        // given (coeff, beta). f_a = base + Sum_{b!=a} coeff exp(-beta r_ab^2);
        // d f_a/dR_c = Sum_{b!=a} coeff exp(-beta r_ab^2) (-2 beta)(r_ac - r_bc)
        //              [ (c==a) - (c==b) ].
        fn scalar_first(
            &self,
            positions: &[[f64; 3]],
            coeff: f64,
            beta: f64,
            a: usize,
        ) -> Vec<f64> {
            let nat = positions.len();
            let mut g = vec![0.0f64; 3 * nat];
            for b in 0..nat {
                if b == a {
                    continue;
                }
                let d = [
                    positions[a][0] - positions[b][0],
                    positions[a][1] - positions[b][1],
                    positions[a][2] - positions[b][2],
                ];
                let r2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
                let w = coeff * (-beta * r2).exp();
                for k in 0..3 {
                    let dv = -2.0 * beta * d[k] * w;
                    g[3 * a + k] += dv;
                    g[3 * b + k] -= dv;
                }
            }
            g
        }

        // Second derivative d2(value_a)/dR2 (3N x 3N) for one scalar field. Only
        // the a/b Cartesian blocks are nonzero. For term b:
        // g_ab(w) = w with w = coeff exp(-beta r_ab^2); let u = r_a - r_b.
        // d g/dR = w (-2 beta) u_k s, s = (dR on a)-(dR on b).
        // d2 g/dR dR' = w (-2 beta)[ delta_kl - 2 beta u_k u_l ] s s'.
        fn scalar_second(&self, positions: &[[f64; 3]], coeff: f64, beta: f64, a: usize) -> Matrix {
            let nat = positions.len();
            let ndof = 3 * nat;
            let mut h = Matrix::zeros(ndof, ndof);
            for b in 0..nat {
                if b == a {
                    continue;
                }
                let u = [
                    positions[a][0] - positions[b][0],
                    positions[a][1] - positions[b][1],
                    positions[a][2] - positions[b][2],
                ];
                let r2 = u[0] * u[0] + u[1] * u[1] + u[2] * u[2];
                let w = coeff * (-beta * r2).exp();
                // sign of dr_k/dR for atom index m and cartesian k: +1 if m==a, -1 if m==b.
                let atoms = [a, b];
                for &m in &atoms {
                    for &n in &atoms {
                        let sm = if m == a { 1.0 } else { -1.0 };
                        let sn = if n == a { 1.0 } else { -1.0 };
                        for k in 0..3 {
                            for l in 0..3 {
                                let delta = if k == l { 1.0 } else { 0.0 };
                                let val = w
                                    * (-2.0 * beta)
                                    * (delta - 2.0 * beta * u[k] * u[l])
                                    * sm
                                    * sn;
                                h[(3 * m + k, 3 * n + l)] += val;
                            }
                        }
                    }
                }
            }
            h
        }

        fn charge_first(&self, positions: &[[f64; 3]], a: usize) -> Vec<f64> {
            self.scalar_first(positions, self.c_q, self.beta_q, a)
        }
        fn charge_second(&self, positions: &[[f64; 3]], a: usize) -> Matrix {
            self.scalar_second(positions, self.c_q, self.beta_q, a)
        }
        fn cn_first(&self, positions: &[[f64; 3]], a: usize) -> Vec<f64> {
            self.scalar_first(positions, self.c_c, self.beta_c, a)
        }
        fn cn_second(&self, positions: &[[f64; 3]], a: usize) -> Matrix {
            self.scalar_second(positions, self.c_c, self.beta_c, a)
        }
    }

    /// Confirm the analytic descriptor derivatives are self-consistent with the
    /// closed-form fields (guards the FD oracle itself).
    /// The hand-written radial factor and its two derivatives are those of the
    /// damping that the energy and the higher derivatives use, before, inside
    /// and at the end of the window of a cell.
    #[test]
    fn the_radial_factor_is_that_of_the_shared_damping() {
        use crate::formula::d4srev::d4_screened_inverse_radius;
        use crate::jet::Jet;
        for periodic in [false, true] {
            let mut params = D4SRevParameters {
                periodic,
                ..Default::default()
            };
            params.base.s8 = 0.9;
            params.base.a1 = 0.4;
            for rdamp in [2.5, 9.0] {
                for r in [4.0, 9.0, 59.9, 60.5, 63.0, 66.0, 69.0, 69.9, 70.0] {
                    let u = d4_screened_inverse_radius(Jet::<1, 2, 3>::variable(r, 0), rdamp, params);
                    let g = params.base.s6 * u.powi(6) + params.base.s8 * u.powi(8);
                    let hand = screened_radial_second_derivatives(r, rdamp, params);
                    let scale = (1.0_f64 / r).powi(6);
                    for (order, value) in [hand.g, hand.dg_dr, hand.d2g_dr2].iter().enumerate() {
                        let reference = g.derivative(&[order as u8]).unwrap();
                        assert!(
                            (value - reference).abs() <= 1.0e-12 * scale,
                            "periodic {periodic}, order {order} at {r}: {value:e} against {reference:e}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn descriptor_derivatives_are_self_consistent() {
        let positions = vec![[0.0, 0.0, 0.0], [1.82, 0.10, -0.05], [-0.40, 1.50, 0.20]];
        let desc = Descriptors {
            qa0: vec![-0.30, 0.10, 0.20],
            cn0: vec![1.60, 0.90, 1.10],
            c_q: 0.07,
            beta_q: 0.11,
            c_c: 0.25,
            beta_c: 0.05,
        };
        let h = 1.0e-6;
        for a in 0..positions.len() {
            let gq = desc.charge_first(&positions, a);
            let gc = desc.cn_first(&positions, a);
            for dof in 0..3 * positions.len() {
                let mut pp = positions.clone();
                pp[dof / 3][dof % 3] += h;
                let mut pm = positions.clone();
                pm[dof / 3][dof % 3] -= h;
                let fq = (desc.charges(&pp)[a] - desc.charges(&pm)[a]) / (2.0 * h);
                let fc = (desc.coordination(&pp)[a] - desc.coordination(&pm)[a]) / (2.0 * h);
                assert!((gq[dof] - fq).abs() < 1.0e-6, "dq[{a}][{dof}]");
                assert!((gc[dof] - fc).abs() < 1.0e-6, "dcn[{a}][{dof}]");
            }
        }
    }

    /// DECISIVE: the assembled molecular frozen-density Hessian matches a finite
    /// difference of the PRODUCTION D4 two-body energy
    /// ([`d4srev_pairwise_scf_energy_potential`]) with the descriptor charges/CN
    /// recomputed at each displaced geometry -- a diagonal 3-point second
    /// derivative and a mixed 4-corner cross derivative.
    #[test]
    fn matches_production_two_body_finite_difference() {
        let (mut atomic_numbers, frequencies, tables, params) = oh_setup();
        // Three atoms (O, H, H) so charge/CN couple across more than one partner.
        // The two tables (Z=8, Z=1) cover all three atoms -- production matches
        // the per-atom table by Z, so the second H reuses the H table.
        atomic_numbers.push(1u8);
        let positions = vec![[0.0, 0.0, 0.0], [1.78, 0.05, -0.02], [-0.35, 1.62, 0.15]];
        let desc = Descriptors {
            qa0: vec![-0.32, 0.16, 0.16],
            cn0: vec![1.70, 0.95, 0.95],
            c_q: 0.06,
            beta_q: 0.10,
            c_c: 0.22,
            beta_c: 0.05,
        };

        let charges = desc.charges(&positions);
        let coordination = desc.coordination(&positions);
        let nat = positions.len();
        let mut dq_dr = Vec::with_capacity(nat);
        let mut d2q_dr = Vec::with_capacity(nat);
        let mut dcn_dr = Vec::with_capacity(nat);
        let mut d2cn_dr = Vec::with_capacity(nat);
        for a in 0..nat {
            dq_dr.push(desc.charge_first(&positions, a));
            d2q_dr.push(desc.charge_second(&positions, a));
            dcn_dr.push(desc.cn_first(&positions, a));
            d2cn_dr.push(desc.cn_second(&positions, a));
        }

        let hessian = d4_two_body_pairwise_molecular_frozen_density_hessian(
            &atomic_numbers,
            &positions,
            &charges,
            &coordination,
            &frequencies,
            &tables,
            params,
            &dq_dr,
            SiteCurvature::Dense(&d2q_dr),
            &dcn_dr,
            &d2cn_dr,
            f64::INFINITY,
        )
        .unwrap();

        let energy_at = |pos: &[[f64; 3]]| -> f64 {
            let q = desc.charges(pos);
            let cn = desc.coordination(pos);
            production_energy(&atomic_numbers, pos, &q, &cn, &frequencies, &tables, params)
        };

        let h = 2.0e-4;
        let e0 = energy_at(&positions);

        // Diagonal 3-point second derivatives.
        let mut max_diag_res = 0.0f64;
        for dof in 0..3 * nat {
            let mut pp = positions.clone();
            pp[dof / 3][dof % 3] += h;
            let mut pm = positions.clone();
            pm[dof / 3][dof % 3] -= h;
            let fd = (energy_at(&pp) - 2.0 * e0 + energy_at(&pm)) / (h * h);
            let res = (hessian[(dof, dof)] - fd).abs();
            max_diag_res = max_diag_res.max(res);
            assert!(
                res < 5.0e-4 * (1.0 + hessian[(dof, dof)].abs()),
                "diag[{dof}] analytic {} vs fd {fd}",
                hessian[(dof, dof)]
            );
        }

        // Mixed 4-corner cross derivatives across several off-diagonal DOF pairs
        // (including cross-atom pairs, which carry the C6_A-C6_B couplings).
        let corner = |a: usize, b: usize, sa: f64, sb: f64| -> f64 {
            let mut pos = positions.clone();
            pos[a / 3][a % 3] += sa * h;
            pos[b / 3][b % 3] += sb * h;
            energy_at(&pos)
        };
        let mixed_pairs = [(0usize, 3usize), (1, 4), (2, 8), (0, 8), (3, 7), (5, 6)];
        let mut max_mixed_res = 0.0f64;
        for &(a, b) in &mixed_pairs {
            let fd = (corner(a, b, 1.0, 1.0) - corner(a, b, 1.0, -1.0) - corner(a, b, -1.0, 1.0)
                + corner(a, b, -1.0, -1.0))
                / (4.0 * h * h);
            let res = (hessian[(a, b)] - fd).abs();
            max_mixed_res = max_mixed_res.max(res);
            assert!(
                res < 5.0e-4 * (1.0 + hessian[(a, b)].abs()),
                "mixed[{a}][{b}] analytic {} vs fd {fd}",
                hessian[(a, b)]
            );
            // Symmetry of the assembled Hessian.
            assert!((hessian[(a, b)] - hessian[(b, a)]).abs() < 1.0e-10);
        }

        eprintln!(
            "D4 two-body pairwise molecular Hessian FD: max diag residual {max_diag_res:.3e}, max mixed residual {max_mixed_res:.3e}"
        );
    }

    /// Guard: inactive D4 (no frequencies) yields a zero Hessian.
    #[test]
    fn inactive_d4_returns_zero() {
        let positions = vec![[0.0, 0.0, 0.0], [1.8, 0.0, 0.0]];
        let nat = positions.len();
        let empty_first: Vec<Vec<f64>> = (0..nat).map(|_| vec![0.0; 3 * nat]).collect();
        let empty_second: Vec<Matrix> = (0..nat).map(|_| Matrix::zeros(3 * nat, 3 * nat)).collect();
        let hessian = d4_two_body_pairwise_molecular_frozen_density_hessian(
            &[8u8, 1u8],
            &positions,
            &[0.0, 0.0],
            &[1.0, 1.0],
            &[],
            &[],
            D4SRevParameters::default(),
            &empty_first,
            SiteCurvature::Dense(&empty_second),
            &empty_first,
            &empty_second,
            f64::INFINITY,
        )
        .unwrap();
        for a in 0..3 * nat {
            for b in 0..3 * nat {
                assert_eq!(hessian[(a, b)], 0.0);
            }
        }
    }

    /// ★the periodic Γ Hessian work gate: the PERIODIC partner-Z two-body frozen Hessian vs a
    /// 4-corner FD of the PRODUCTION periodic D4 pairwise energy
    /// (`d4srev_pairwise_scf_energy_potential_images` — the exact routine the
    /// SCF Fock and the assembly energy use), with the SAME image set and the
    /// smooth analytic descriptor model supplying q/CN at every displaced
    /// geometry. A compact cell so images and self-images genuinely
    /// contribute.
    #[test]
    fn periodic_matches_production_two_body_finite_difference() {
        use crate::formula::d4srev_pairwise_scf_energy_potential_images;
        use crate::molecule::Atom;
        use crate::periodic::Lattice;

        let (mut atomic_numbers, frequencies, tables, params) = oh_setup();
        atomic_numbers.push(1u8);
        let base_positions = [[0.0f64, 0.0, 0.0], [1.78, 0.05, -0.02], [-0.35, 1.62, 0.15]];
        let nat = base_positions.len();
        let ndof = 3 * nat;
        let cell = Lattice::new([[7.0, 0.0, 0.0], [0.3, 7.1, 0.0], [-0.2, 0.25, 6.9]]).unwrap();
        let cutoff = 25.0;
        let desc = Descriptors {
            qa0: vec![-0.32, 0.16, 0.16],
            cn0: vec![1.70, 0.95, 0.95],
            c_q: 0.06,
            beta_q: 0.10,
            c_c: 0.22,
            beta_c: 0.05,
        };

        let molecule_at = |pos: &[[f64; 3]]| -> crate::molecule::Molecule {
            let atoms: Vec<Atom> = (0..nat)
                .map(|a| Atom {
                    atomic_number: atomic_numbers[a],
                    position: pos[a],
                })
                .collect();
            crate::molecule::Molecule::new(atoms, 0)
                .expect("molecule")
                .with_cell(cell.clone())
        };

        let positions: Vec<[f64; 3]> = base_positions.to_vec();
        let charges = desc.charges(&positions);
        let coordination = desc.coordination(&positions);
        let mut dq_dr = Vec::with_capacity(nat);
        let mut d2q_dr = Vec::with_capacity(nat);
        let mut dcn_dr = Vec::with_capacity(nat);
        let mut d2cn_dr = Vec::with_capacity(nat);
        for a in 0..nat {
            dq_dr.push(desc.charge_first(&positions, a));
            d2q_dr.push(desc.charge_second(&positions, a));
            dcn_dr.push(desc.cn_first(&positions, a));
            d2cn_dr.push(desc.cn_second(&positions, a));
        }

        let hessian = d4_two_body_pairwise_periodic_frozen_density_hessian(
            &molecule_at(&positions),
            &cell,
            &atomic_numbers,
            &charges,
            &coordination,
            &frequencies,
            &tables,
            params,
            &dq_dr,
            SiteCurvature::Dense(&d2q_dr),
            &dcn_dr,
            &d2cn_dr,
            cutoff,
        )
        .expect("periodic D4 two-body frozen Hessian");

        let energy_at = |pos: &[[f64; 3]]| -> f64 {
            let molecule = molecule_at(pos);
            let q = desc.charges(pos);
            let cn = desc.coordination(pos);
            let images = crate::periodic::lattice_translations_within(
                &cell,
                cutoff,
                crate::periodic::pair_margin(&cell, molecule.atoms()),
            )
            .unwrap();
            d4srev_pairwise_scf_energy_potential_images(
                &atomic_numbers,
                pos,
                &q,
                &cn,
                &frequencies,
                &tables,
                params,
                &images,
                cutoff,
            )
            .unwrap()
            .energy
        };

        let h = 2.0e-4;
        let mut max_dev = 0.0f64;
        let mut max_ref = 0.0f64;
        for a in 0..ndof {
            for b in a..ndof {
                let corner = |sa: f64, sb: f64| -> f64 {
                    let mut pos = positions.clone();
                    pos[a / 3][a % 3] += sa * h;
                    pos[b / 3][b % 3] += sb * h;
                    energy_at(&pos)
                };
                let fd = (corner(1.0, 1.0) - corner(1.0, -1.0) - corner(-1.0, 1.0)
                    + corner(-1.0, -1.0))
                    / (4.0 * h * h);
                max_dev = max_dev.max((hessian[(a, b)] - fd).abs());
                max_ref = max_ref.max(fd.abs());
            }
        }
        eprintln!("PERIODIC_D4TWO_PARTNERZ_D2 max dev = {max_dev:.3e}, max |ref| = {max_ref:.3e}");
        assert!(
            max_ref > 1.0e-5,
            "periodic partner-Z D4 two-body gate vacuous: {max_ref:.3e}"
        );
        assert!(
            max_dev < 5.0e-5,
            "periodic partner-Z D4 two-body frozen Hessian vs FD: max dev = {max_dev:.3e}"
        );
    }
}
