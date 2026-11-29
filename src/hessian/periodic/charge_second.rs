// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Periodic second-order charge (γ₂) KERNEL second derivatives (the periodic Γ Hessian work).
//!
//! The periodic γ₂ value is (see `charge_kernels::build_charge_gamma2`'s
//! periodic branch and `periodic/THEORY.md` §4)
//!
//! ```text
//!   γ_ij^per = Γ_per(R_i − R_j)                      (Ewald, long range 1/r)
//!            + [ γ(0, η_i, η_j) ]_{atom_i = atom_j}  (onsite, the T=0 term)
//!            + Σ_T' [ γ(r_T, η_i, η_j) − 1/r_T ]     (short-range difference)
//! ```
//!
//! with `T'` skipping the home image when the two shells sit on the SAME atom.
//! Its Cartesian second derivative therefore has three structurally different
//! channels, and this module folds each one image by image so the result is
//! the second derivative of the energy the SCF actually evaluated:
//!
//! 1. **Ewald long range** — `Γ_per` depends on the atom pair only through the
//!    displacement, so `∂²Γ_per/∂R∂R` IS the pair block `∇∇Γ_per`
//!    ([`crate::periodic::EwaldSummation::field_gradient_kernel`]) scattered
//!    through the [`ForceConstantAccumulator`]. Same-ATOM pairs take the
//!    lattice-constant self term, which carries NO position derivative.
//! 2. **Short-range image sum** — each image contributes the radial pair block
//!    of `[γ − 1/r]`; ★ a same-atom image (`r_T = |T|`) is position-
//!    independent and contributes NO distance channel (its `η` legs stay
//!    live), exactly as in the classical pair terms.
//! 3. **`η(CN)` chain** — `η_s` moves with the owning atom's coordination
//!    number, so every image's `∂γ/∂η` and `∂²γ/∂η∂η` legs ride the (periodic)
//!    `dCN/dR` and `d²CN/dR²` drivers. The onsite `γ(0, η_i, η_j)` term of a
//!    same-atom pair enters here and NOWHERE else.
//!
//! # Why the image sum collapses before the `3N × 3N` loop
//!
//! A naive implementation would run the `O(ndof²)` chain-rule loop inside the
//! image loop. It does not have to: every image-dependent factor contracts
//! into one of a handful of per-pair objects — ONE `3 × 3` block (the r–r
//! channel), TWO 3-vectors (the r–η crosses, since `∂r_T/∂R_a = ±û_T`), and
//! SIX scalars (the `η` legs). The `ndof²` loop then runs once per shell pair,
//! making the periodic cost `O(nshell² · (n_images + ndof²))` instead of
//! `O(nshell² · n_images · ndof²)`.

use crate::error::Result;
use crate::formula::{
    gxtb_effective_coulomb_eta, gxtb_effective_coulomb_eta_deriv_cn,
    gxtb_effective_coulomb_eta_deriv2_cn, gxtb_effective_coulomb_gamma_deriv_eta_i,
    gxtb_effective_coulomb_gamma_deriv_r, gxtb_effective_coulomb_gamma_second_derivatives,
};
use crate::hessian::analytic::pair_hessian_block;
use crate::hessian::periodic::accumulator::{ForceConstantAccumulator, GammaForceConstants};
use crate::integrals::{
    ShellBasis, charge_second_order_hardness_inputs, charge_shell_active,
    gxtb_periodic_ewald_tolerance, gxtb_periodic_gamma_sr_cutoff,
};
use crate::matrix::Matrix;
use crate::molecule::Molecule;
use crate::parameters::GxtbParameterView;
use crate::periodic::Lattice;

/// Per-pair image-folded descriptor data (see the module doc's collapse note).
#[derive(Clone, Copy, Default)]
struct FoldedPairChannels {
    /// r–r channel: the summed radial pair block (Ewald `∇∇Γ_per` + Σ_T SR).
    block: [[f64; 3]; 3],
    /// r–η_i and r–η_j crosses: `Σ_T (∂²γ/∂r∂η)(r_T) · û_T`.
    cross_eta_i: [f64; 3],
    cross_eta_j: [f64; 3],
    /// First-order η legs `Σ_T ∂γ/∂η` (onsite term included for same-atom).
    d_eta_i: f64,
    d_eta_j: f64,
    /// Second-order η legs `Σ_T ∂²γ/∂η∂η`.
    d2_eta_i2: f64,
    d2_eta_j2: f64,
    d2_eta_i_eta_j: f64,
}

/// Periodic γ₂ kernel second derivatives, contracted with shell-pair adjoints
/// — the image-summed sibling of
/// [`crate::integrals::charge_gamma2_second_derivative_contractions`] and a
/// drop-in for its `kernel_d2_contracted` consumer.
///
/// `adjoints[k]` is an `nshell × nshell` weight matrix; the result is
/// `out[k][(a, b)] = Σ_{i,j} adjoints[k][(i, j)] · ∂²γ_ij/∂R_a∂R_b`, matching
/// the molecular contraction's convention (an unordered pair is weighted by
/// `A_ij + A_ji`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn periodic_charge_gamma2_second_derivative_contractions(
    view: &GxtbParameterView<'_>,
    molecule: &Molecule,
    cell: &Lattice,
    shells: &[ShellBasis],
    coordination: &[f64],
    dcn_dr: &[Vec<f64>],
    d2cn_dr: &[Matrix],
    include_hubbard_cn_scaling: bool,
    adjoints: &[Matrix],
) -> Result<Vec<Matrix>> {
    let nat = molecule.len();
    let ndof = 3 * nat;
    let nshell = shells.len();
    let positions: Vec<[f64; 3]> = molecule.atoms().iter().map(|atom| atom.position).collect();

    // (η, gexp) from the ONE shared resolver (the single-convention ownership work) so the kernel Hessian and
    // the SCF value kernel cannot drift.
    let (_hardness, _d_eta_dcn, gexp) = charge_second_order_hardness_inputs(
        view,
        shells,
        coordination,
        include_hubbard_cn_scaling,
    )?;
    // Per-shell effective hardness and its CN first/second derivatives —
    // mirrors the molecular core's own build (the shared resolver returns the
    // first CN derivative only).
    let mut eta = vec![0.0; nshell];
    let mut deta = vec![0.0; nshell];
    let mut d2eta = vec![0.0; nshell];
    for (s, shell) in shells.iter().enumerate() {
        if !charge_shell_active(shell) {
            continue;
        }
        let cn = coordination[shell.atom_index];
        let hardness = crate::integrals::required_shell_hardness(view, shell, cn, false)?;
        let hubbard_cn_scale = view.element_f64("pa_tb2_hubbard_cn", shell.atomic_number)?;
        eta[s] = gxtb_effective_coulomb_eta(hardness, hubbard_cn_scale, cn);
        deta[s] = gxtb_effective_coulomb_eta_deriv_cn(hardness, hubbard_cn_scale, cn);
        d2eta[s] = gxtb_effective_coulomb_eta_deriv2_cn(hardness, hubbard_cn_scale, cn);
    }

    let ewald = crate::periodic::EwaldSummation::new(cell, nat, gxtb_periodic_ewald_tolerance())?;
    let images = crate::periodic::lattice_translations_within(
        cell,
        gxtb_periodic_gamma_sr_cutoff(),
        crate::periodic::pair_margin(cell, molecule.atoms()),
    )?;

    let mut out = vec![Matrix::zeros(ndof, ndof); adjoints.len()];
    // The r–r channel of every (pair, image) goes through the q-ready
    // accumulator, weighted per adjoint.
    let mut geometric: Vec<GammaForceConstants> = (0..adjoints.len())
        .map(|_| GammaForceConstants::new(nat))
        .collect();

    for i in 0..nshell {
        if !charge_shell_active(&shells[i]) {
            continue;
        }
        let atom_i = shells[i].atom_index;
        for j in i..nshell {
            if !charge_shell_active(&shells[j]) {
                continue;
            }
            let atom_j = shells[j].atom_index;
            let same_atom = atom_i == atom_j;
            let weights: Vec<f64> = adjoints
                .iter()
                .map(|adjoint| {
                    if i == j {
                        adjoint[(i, i)]
                    } else {
                        adjoint[(i, j)] + adjoint[(j, i)]
                    }
                })
                .collect();
            if weights.iter().all(|w| *w == 0.0) {
                continue;
            }

            let folded = fold_pair_channels(
                &ewald, &images, &positions, atom_i, atom_j, same_atom, eta[i], eta[j], gexp,
            );

            // r–r channel → accumulator (per adjoint), only when the pair
            // spans two atoms (a same-atom pair has no distance channel at
            // ANY image: the home term is onsite and every T ≠ 0 image is a
            // rigid self-image).
            if !same_atom {
                for (k, weight) in weights.iter().enumerate() {
                    if *weight == 0.0 {
                        continue;
                    }
                    let mut scaled = folded.block;
                    for row in scaled.iter_mut() {
                        for value in row.iter_mut() {
                            *value *= weight;
                        }
                    }
                    geometric[k].add_pair_image(atom_i, atom_j, [0.0; 3], scaled);
                }
            }

            // Descriptor (η) channels + r–η crosses: one ndof² pass per pair.
            let sign_of = |dof: usize| -> f64 {
                if same_atom {
                    return 0.0;
                }
                let atom = dof / 3;
                if atom == atom_i {
                    1.0
                } else if atom == atom_j {
                    -1.0
                } else {
                    0.0
                }
            };
            for a in 0..ndof {
                let sa = sign_of(a);
                let cross_a_i = sa * folded.cross_eta_i[a % 3];
                let cross_a_j = sa * folded.cross_eta_j[a % 3];
                let eia = deta[i] * dcn_dr[atom_i][a];
                let eja = deta[j] * dcn_dr[atom_j][a];
                for b in 0..ndof {
                    let sb = sign_of(b);
                    let cross_b_i = sb * folded.cross_eta_i[b % 3];
                    let cross_b_j = sb * folded.cross_eta_j[b % 3];
                    let eib = deta[i] * dcn_dr[atom_i][b];
                    let ejb = deta[j] * dcn_dr[atom_j][b];
                    let ei_ab = deta[i] * d2cn_dr[atom_i][(a, b)]
                        + d2eta[i] * dcn_dr[atom_i][a] * dcn_dr[atom_i][b];
                    let ej_ab = deta[j] * d2cn_dr[atom_j][(a, b)]
                        + d2eta[j] * dcn_dr[atom_j][a] * dcn_dr[atom_j][b];
                    let value = folded.d_eta_i * ei_ab
                        + folded.d_eta_j * ej_ab
                        + folded.d2_eta_i2 * eia * eib
                        + folded.d2_eta_j2 * eja * ejb
                        + folded.d2_eta_i_eta_j * (eia * ejb + eib * eja)
                        + cross_a_i * eib
                        + cross_b_i * eia
                        + cross_a_j * ejb
                        + cross_b_j * eja;
                    if value == 0.0 {
                        continue;
                    }
                    for (k, weight) in weights.iter().enumerate() {
                        if *weight != 0.0 {
                            out[k][(a, b)] += weight * value;
                        }
                    }
                }
            }
        }
    }

    for (k, accumulator) in geometric.into_iter().enumerate() {
        out[k].add_assign(&accumulator.into_matrix())?;
    }
    Ok(out)
}

/// Fold one shell pair's image sum into the handful of descriptor objects the
/// `ndof²` chain rule needs (see the module doc).
#[allow(clippy::too_many_arguments)]
fn fold_pair_channels(
    ewald: &crate::periodic::EwaldSummation,
    images: &[crate::periodic::LatticeImage],
    positions: &[[f64; 3]],
    atom_i: usize,
    atom_j: usize,
    same_atom: bool,
    eta_i: f64,
    eta_j: f64,
    gexp: f64,
) -> FoldedPairChannels {
    let mut folded = FoldedPairChannels::default();

    // (1) Ewald long range. The same-ATOM diagonal is the lattice self term:
    // position-independent, hence no derivative at all.
    if !same_atom {
        let displacement = [
            positions[atom_i][0] - positions[atom_j][0],
            positions[atom_i][1] - positions[atom_j][1],
            positions[atom_i][2] - positions[atom_j][2],
        ];
        let ewald_block = ewald.field_gradient_kernel(displacement, false);
        for (a, row) in ewald_block.iter().enumerate() {
            for (b, value) in row.iter().enumerate() {
                folded.block[a][b] += *value;
            }
        }
    }

    // (2) Onsite T = 0 kernel for a same-atom pair: η legs only.
    if same_atom {
        folded.d_eta_i += gxtb_effective_coulomb_gamma_deriv_eta_i(0.0, eta_i, eta_j, gexp);
        folded.d_eta_j += gxtb_effective_coulomb_gamma_deriv_eta_i(0.0, eta_j, eta_i, gexp);
        let onsite = gxtb_effective_coulomb_gamma_second_derivatives(0.0, eta_i, eta_j, gexp);
        folded.d2_eta_i2 += onsite.d2_deta_i2;
        folded.d2_eta_j2 += onsite.d2_deta_j2;
        folded.d2_eta_i_eta_j += onsite.d2_deta_i_deta_j;
    }

    // (3) Short-range image sum of [γ − 1/r].
    let base = [
        positions[atom_i][0] - positions[atom_j][0],
        positions[atom_i][1] - positions[atom_j][1],
        positions[atom_i][2] - positions[atom_j][2],
    ];
    for image in images {
        if same_atom && image.is_home() {
            continue;
        }
        let t = image.translation;
        let shifted = [base[0] + t[0], base[1] + t[1], base[2] + t[2]];
        let r =
            (shifted[0] * shifted[0] + shifted[1] * shifted[1] + shifted[2] * shifted[2]).sqrt();
        if r <= 1.0e-12 || r > gxtb_periodic_gamma_sr_cutoff() {
            continue;
        }
        let hh = gxtb_effective_coulomb_gamma_second_derivatives(r, eta_i, eta_j, gexp);
        folded.d_eta_i += gxtb_effective_coulomb_gamma_deriv_eta_i(r, eta_i, eta_j, gexp);
        folded.d_eta_j += gxtb_effective_coulomb_gamma_deriv_eta_i(r, eta_j, eta_i, gexp);
        folded.d2_eta_i2 += hh.d2_deta_i2;
        folded.d2_eta_j2 += hh.d2_deta_j2;
        folded.d2_eta_i_eta_j += hh.d2_deta_i_deta_j;
        if same_atom {
            // Rigid self-image: `r = |T|` does not move, so neither the
            // distance block nor the r–η crosses exist.
            continue;
        }
        // [γ − 1/r] radial derivatives.
        let phi_r = gxtb_effective_coulomb_gamma_deriv_r(r, eta_i, eta_j, gexp) + 1.0 / (r * r);
        let phi_rr = hh.d2_dr2 - 2.0 / (r * r * r);
        let block = pair_hessian_block(shifted, phi_r, phi_rr);
        for (a, row) in block.iter().enumerate() {
            for (b, value) in row.iter().enumerate() {
                folded.block[a][b] += *value;
            }
        }
        for axis in 0..3 {
            let unit = shifted[axis] / r;
            folded.cross_eta_i[axis] += hh.d2_dr_deta_i * unit;
            folded.cross_eta_j[axis] += hh.d2_dr_deta_j * unit;
        }
    }
    folded
}

/// Per-pair image-folded τ₃ channels. The offsite kernel is `τ(r, h)` with
/// `h = 2η_iη_j/(η_i+η_j)` the harmonic-average hardness, so — exactly as for
/// γ₂ — every image-dependent factor collapses into ONE `3 × 3` block (r–r),
/// ONE 3-vector (the r–h cross, since `∂r_T/∂R_a = ±û_T`) and TWO scalars
/// (the h legs) before the `ndof²` chain rule runs.
#[derive(Clone, Copy, Default)]
struct FoldedTau3Channels {
    block: [[f64; 3]; 3],
    cross_h: [f64; 3],
    d_h: f64,
    d2_h2: f64,
}

/// Periodic τ₃ (two-body third-order) kernel second derivatives, contracted
/// with shell-pair adjoints — the image-summed sibling of
/// [`crate::integrals::charge_tau3_second_derivative_contractions`].
///
/// Mirrors `build_charge_tau3`'s periodic branch: the onsite `−COEFF·h²` term
/// for a SAME-ATOM pair (h channel only, no distance dependence at all) plus
/// the image sum of the offsite `PREF·g(r_T/h)`, with the home image skipped
/// for same-atom pairs. ★ Same-atom self-images (`T ≠ 0`) are rigid, so they
/// contribute their h legs but no distance channel — the same rule the value
/// and gradient builders encode.
#[allow(clippy::too_many_arguments)]
pub(crate) fn periodic_charge_tau3_second_derivative_contractions(
    view: &GxtbParameterView<'_>,
    molecule: &Molecule,
    cell: &Lattice,
    shells: &[ShellBasis],
    coordination: &[f64],
    dcn_dr: &[Vec<f64>],
    d2cn_dr: &[Matrix],
    adjoints: &[Matrix],
) -> Result<Vec<Matrix>> {
    use crate::formula::thirdorder as t3;
    let nat = molecule.len();
    let ndof = 3 * nat;
    let nshell = shells.len();

    // η and its CN chain — the SAME base hardness `build_charge_tau3` uses
    // (`required_shell_hardness(..., false)`).
    let mut eta = vec![0.0; nshell];
    let mut deta = vec![0.0; nshell];
    let mut d2eta = vec![0.0; nshell];
    for (s, shell) in shells.iter().enumerate() {
        if !charge_shell_active(shell) {
            continue;
        }
        let cn = coordination[shell.atom_index];
        let hardness = crate::integrals::required_shell_hardness(view, shell, cn, false)?;
        let hubbard_cn_scale = view.element_f64("pa_tb2_hubbard_cn", shell.atomic_number)?;
        eta[s] = gxtb_effective_coulomb_eta(hardness, hubbard_cn_scale, cn);
        deta[s] = gxtb_effective_coulomb_eta_deriv_cn(hardness, hubbard_cn_scale, cn);
        d2eta[s] = gxtb_effective_coulomb_eta_deriv2_cn(hardness, hubbard_cn_scale, cn);
    }

    let images = crate::periodic::lattice_translations_within(
        cell,
        gxtb_periodic_gamma_sr_cutoff(),
        crate::periodic::pair_margin(cell, molecule.atoms()),
    )?;

    let mut out = vec![Matrix::zeros(ndof, ndof); adjoints.len()];
    let mut geometric: Vec<GammaForceConstants> = (0..adjoints.len())
        .map(|_| GammaForceConstants::new(nat))
        .collect();

    for i in 0..nshell {
        if !charge_shell_active(&shells[i]) {
            continue;
        }
        let atom_i = shells[i].atom_index;
        for j in i..nshell {
            if !charge_shell_active(&shells[j]) {
                continue;
            }
            let atom_j = shells[j].atom_index;
            let same_atom = atom_i == atom_j;
            let (ei, ej) = (eta[i], eta[j]);
            let sum = ei + ej;
            if sum <= 1.0e-12 {
                continue;
            }
            let weights: Vec<f64> = adjoints
                .iter()
                .map(|adjoint| {
                    if i == j {
                        adjoint[(i, i)]
                    } else {
                        adjoint[(i, j)] + adjoint[(j, i)]
                    }
                })
                .collect();
            if weights.iter().all(|w| *w == 0.0) {
                continue;
            }

            // Harmonic-average hardness and its (η_i, η_j) derivatives.
            let s2 = sum * sum;
            let s3 = s2 * sum;
            let h = 2.0 * ei * ej / sum;
            let dh_dei = 2.0 * ej * ej / s2;
            let dh_dej = 2.0 * ei * ei / s2;
            let d2h_dei2 = -4.0 * ej * ej / s3;
            let d2h_dej2 = -4.0 * ei * ei / s3;
            let d2h_deiej = 4.0 * ei * ej / s3;

            // Fold the image sum into the per-pair channels.
            let mut folded = FoldedTau3Channels::default();
            if same_atom {
                folded.d_h += t3::tau3_onsite_deriv_h(h);
                folded.d2_h2 += t3::tau3_onsite_deriv2_h(h);
            }
            let base = [
                shells[i].center[0] - shells[j].center[0],
                shells[i].center[1] - shells[j].center[1],
                shells[i].center[2] - shells[j].center[2],
            ];
            for image in &images {
                if same_atom && image.is_home() {
                    continue;
                }
                let t = image.translation;
                let shifted = [base[0] + t[0], base[1] + t[1], base[2] + t[2]];
                let r =
                    (shifted[0] * shifted[0] + shifted[1] * shifted[1] + shifted[2] * shifted[2])
                        .sqrt();
                if !(1.0e-12..=gxtb_periodic_gamma_sr_cutoff()).contains(&r) {
                    continue;
                }
                folded.d_h += t3::tau3_offsite_deriv_h(r, h);
                folded.d2_h2 += t3::tau3_offsite_deriv2_h(r, h);
                if same_atom {
                    // Rigid self-image: no distance channel, no r–h cross.
                    continue;
                }
                let tau_r = t3::tau3_offsite_deriv_r_h(r, h);
                let tau_rr = t3::tau3_offsite_deriv2_r_h(r, h);
                let block = pair_hessian_block(shifted, tau_r, tau_rr);
                for (a, row) in block.iter().enumerate() {
                    for (b, value) in row.iter().enumerate() {
                        folded.block[a][b] += *value;
                    }
                }
                let tau_rh = t3::tau3_offsite_deriv_r_deriv_h(r, h);
                for axis in 0..3 {
                    folded.cross_h[axis] += tau_rh * shifted[axis] / r;
                }
            }

            if !same_atom {
                for (k, weight) in weights.iter().enumerate() {
                    if *weight == 0.0 {
                        continue;
                    }
                    let mut scaled = folded.block;
                    for row in scaled.iter_mut() {
                        for value in row.iter_mut() {
                            *value *= weight;
                        }
                    }
                    geometric[k].add_pair_image(atom_i, atom_j, [0.0; 3], scaled);
                }
            }

            let sign_of = |dof: usize| -> f64 {
                if same_atom {
                    return 0.0;
                }
                let atom = dof / 3;
                if atom == atom_i {
                    1.0
                } else if atom == atom_j {
                    -1.0
                } else {
                    0.0
                }
            };
            for a in 0..ndof {
                let cross_a = sign_of(a) * folded.cross_h[a % 3];
                let ei_a = deta[i] * dcn_dr[atom_i][a];
                let ej_a = deta[j] * dcn_dr[atom_j][a];
                let h_a = dh_dei * ei_a + dh_dej * ej_a;
                for b in 0..ndof {
                    let cross_b = sign_of(b) * folded.cross_h[b % 3];
                    let ei_b = deta[i] * dcn_dr[atom_i][b];
                    let ej_b = deta[j] * dcn_dr[atom_j][b];
                    let h_b = dh_dei * ei_b + dh_dej * ej_b;
                    let ei_ab = deta[i] * d2cn_dr[atom_i][(a, b)]
                        + d2eta[i] * dcn_dr[atom_i][a] * dcn_dr[atom_i][b];
                    let ej_ab = deta[j] * d2cn_dr[atom_j][(a, b)]
                        + d2eta[j] * dcn_dr[atom_j][a] * dcn_dr[atom_j][b];
                    let h_ab = dh_dei * ei_ab
                        + dh_dej * ej_ab
                        + d2h_dei2 * ei_a * ei_b
                        + d2h_dej2 * ej_a * ej_b
                        + d2h_deiej * (ei_a * ej_b + ei_b * ej_a);
                    let value = folded.d2_h2 * h_a * h_b
                        + folded.d_h * h_ab
                        + cross_a * h_b
                        + cross_b * h_a;
                    if value == 0.0 {
                        continue;
                    }
                    for (k, weight) in weights.iter().enumerate() {
                        if *weight != 0.0 {
                            out[k][(a, b)] += weight * value;
                        }
                    }
                }
            }
        }
    }

    for (k, accumulator) in geometric.into_iter().enumerate() {
        out[k].add_assign(&accumulator.into_matrix())?;
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::integrals::{
        GeneratedScfOptions, build_charge_gamma2, build_shell_basis, eeqbc2025_basis_charges,
        qvszp_mctc_erf_coordination_numbers,
    };
    use crate::molecule::Atom;
    use crate::parameters::ParameterStore;

    /// periodic Γ Hessian gate: the PERIODIC γ₂ kernel second derivatives (Ewald `∇∇Γ_per`
    /// pair block + short-range image sum + the `η(CN)` chain) contracted with
    /// a fixed adjoint, vs a 4-corner FD of the PRODUCTION periodic γ₂ VALUE
    /// builder (`build_charge_gamma2`'s periodic branch) contracted with the
    /// same adjoint. Cell preserved on every probe; the basis / CN / EEQ
    /// drivers are re-derived per displacement, so the gate covers the η(CN)
    /// chain end to end.
    #[test]
    fn periodic_gamma2_kernel_second_derivatives_match_finite_differences() {
        let parameters = ParameterStore::from_path("data/parameters").expect("parameters");
        let view = parameters.gxtb();
        let cell = Lattice::new([[7.0, 0.0, 0.0], [0.3, 7.1, 0.0], [-0.2, 0.25, 6.9]]).unwrap();
        let base = [[0.0f64, 0.0, 0.0], [1.43, 0.0, 1.11], [-1.43, 0.0, 1.11]];
        let znum = [8u8, 1, 1];
        let nat = base.len();
        let ndof = 3 * nat;
        let mut options = GeneratedScfOptions::default();
        options.include_derivative_buffers = false;

        let molecule_at = |disp: &[f64]| -> Molecule {
            let atoms: Vec<Atom> = (0..nat)
                .map(|a| Atom {
                    atomic_number: znum[a],
                    position: [
                        base[a][0] + disp[3 * a],
                        base[a][1] + disp[3 * a + 1],
                        base[a][2] + disp[3 * a + 2],
                    ],
                })
                .collect();
            Molecule::new(atoms, 0)
                .expect("molecule")
                .with_cell(cell.clone())
        };
        let shells_at = |mol: &Molecule| {
            let bcn = qvszp_mctc_erf_coordination_numbers(&parameters, mol)
                .unwrap()
                .values;
            let h0 = crate::coordination::gxtb_erf_coordination_numbers(&parameters, mol)
                .unwrap()
                .values;
            let ch = eeqbc2025_basis_charges(&parameters, mol).unwrap();
            build_shell_basis(&parameters, mol, &bcn, &h0, &ch, &options).unwrap()
        };

        let zero = vec![0.0; ndof];
        let molecule = molecule_at(&zero);
        let shells = shells_at(&molecule);
        let nshell = shells.len();
        let cn =
            crate::coordination::gxtb_erf_coordination_numbers(&parameters, &molecule).unwrap();
        let dcn_dr: Vec<Vec<f64>> = (0..nat)
            .map(|i| (0..ndof).map(|a| cn.derivatives[i][a / 3][a % 3]).collect())
            .collect();
        let d2cn_dr: Vec<Matrix> = (0..nat)
            .map(|atom| {
                let mut m = Matrix::zeros(ndof, ndof);
                crate::hessian::analytic::coordination_number_atom_hessian(
                    &molecule,
                    &parameters,
                    atom,
                    &mut m,
                )
                .unwrap();
                m
            })
            .collect();

        // A fixed asymmetric adjoint so the (i,j)/(j,i) convention is exercised.
        let mut adjoint = Matrix::zeros(nshell, nshell);
        for i in 0..nshell {
            for j in 0..nshell {
                adjoint[(i, j)] = 0.13 * (i as f64 + 1.0) - 0.07 * (j as f64 + 1.0);
            }
        }

        let analytic = periodic_charge_gamma2_second_derivative_contractions(
            &view,
            &molecule,
            &cell,
            &shells,
            &cn.values,
            &dcn_dr,
            &d2cn_dr,
            false,
            std::slice::from_ref(&adjoint),
        )
        .expect("periodic gamma2 kernel Hessian")
        .remove(0);

        // FD reference: contract the PRODUCTION periodic γ₂ value with the
        // same adjoint at each displaced geometry.
        let contracted_value = |disp: &[f64]| -> f64 {
            let mol = molecule_at(disp);
            let sh = shells_at(&mol);
            let cn_local =
                crate::coordination::gxtb_erf_coordination_numbers(&parameters, &mol).unwrap();
            let (gamma, _) =
                build_charge_gamma2(&view, &mol, &sh, &cn_local.values, &[], false, false).unwrap();
            let mut sum = 0.0;
            for i in 0..nshell {
                for j in 0..nshell {
                    sum += adjoint[(i, j)] * gamma[(i, j)];
                }
            }
            sum
        };

        let h = 1.0e-4;
        let mut max_dev = 0.0_f64;
        let mut max_ref = 0.0_f64;
        for a in 0..ndof {
            for b in a..ndof {
                let corner = |sa: f64, sb: f64| {
                    let mut disp = vec![0.0; ndof];
                    disp[a] += sa * h;
                    disp[b] += sb * h;
                    contracted_value(&disp)
                };
                let fd = (corner(1.0, 1.0) - corner(1.0, -1.0) - corner(-1.0, 1.0)
                    + corner(-1.0, -1.0))
                    / (4.0 * h * h);
                max_dev = max_dev.max((analytic[(a, b)] - fd).abs());
                max_ref = max_ref.max(fd.abs());
            }
        }
        eprintln!("PERIODIC_GAMMA2_D2 max dev = {max_dev:.3e}, max |ref| = {max_ref:.3e}");
        assert!(
            max_ref > 1.0e-3,
            "periodic γ₂ kernel Hessian gate vacuous: {max_ref:.3e}"
        );
        assert!(
            max_dev < 5.0e-5,
            "periodic γ₂ kernel second derivatives vs FD: max dev = {max_dev:.3e}"
        );
    }

    /// periodic Γ Hessian gate: the PERIODIC τ₃ kernel second derivatives (onsite `−COEFF·h²`
    /// for same-atom pairs + the offsite image sum, both through the
    /// `h(η(CN))` chain) vs a 4-corner FD of the PRODUCTION periodic τ₃ VALUE
    /// builder contracted with the same asymmetric adjoint.
    #[test]
    fn periodic_tau3_kernel_second_derivatives_match_finite_differences() {
        let parameters = ParameterStore::from_path("data/parameters").expect("parameters");
        let view = parameters.gxtb();
        let cell = Lattice::new([[7.0, 0.0, 0.0], [0.3, 7.1, 0.0], [-0.2, 0.25, 6.9]]).unwrap();
        let base = [[0.0f64, 0.0, 0.0], [1.43, 0.0, 1.11], [-1.43, 0.0, 1.11]];
        let znum = [8u8, 1, 1];
        let nat = base.len();
        let ndof = 3 * nat;
        let mut options = GeneratedScfOptions::default();
        options.include_derivative_buffers = false;

        let molecule_at = |disp: &[f64]| -> Molecule {
            let atoms: Vec<Atom> = (0..nat)
                .map(|a| Atom {
                    atomic_number: znum[a],
                    position: [
                        base[a][0] + disp[3 * a],
                        base[a][1] + disp[3 * a + 1],
                        base[a][2] + disp[3 * a + 2],
                    ],
                })
                .collect();
            Molecule::new(atoms, 0)
                .expect("molecule")
                .with_cell(cell.clone())
        };
        let shells_at = |mol: &Molecule| {
            let bcn = qvszp_mctc_erf_coordination_numbers(&parameters, mol)
                .unwrap()
                .values;
            let h0 = crate::coordination::gxtb_erf_coordination_numbers(&parameters, mol)
                .unwrap()
                .values;
            let ch = eeqbc2025_basis_charges(&parameters, mol).unwrap();
            build_shell_basis(&parameters, mol, &bcn, &h0, &ch, &options).unwrap()
        };

        let zero = vec![0.0; ndof];
        let molecule = molecule_at(&zero);
        let shells = shells_at(&molecule);
        let nshell = shells.len();
        let cn =
            crate::coordination::gxtb_erf_coordination_numbers(&parameters, &molecule).unwrap();
        let dcn_dr: Vec<Vec<f64>> = (0..nat)
            .map(|i| (0..ndof).map(|a| cn.derivatives[i][a / 3][a % 3]).collect())
            .collect();
        let d2cn_dr: Vec<Matrix> = (0..nat)
            .map(|atom| {
                let mut m = Matrix::zeros(ndof, ndof);
                crate::hessian::analytic::coordination_number_atom_hessian(
                    &molecule,
                    &parameters,
                    atom,
                    &mut m,
                )
                .unwrap();
                m
            })
            .collect();

        let mut adjoint = Matrix::zeros(nshell, nshell);
        for i in 0..nshell {
            for j in 0..nshell {
                adjoint[(i, j)] = 0.11 * (i as f64 + 1.0) - 0.05 * (j as f64 + 2.0);
            }
        }

        let analytic = periodic_charge_tau3_second_derivative_contractions(
            &view,
            &molecule,
            &cell,
            &shells,
            &cn.values,
            &dcn_dr,
            &d2cn_dr,
            std::slice::from_ref(&adjoint),
        )
        .expect("periodic tau3 kernel Hessian")
        .remove(0);

        let contracted_value = |disp: &[f64]| -> f64 {
            let mol = molecule_at(disp);
            let sh = shells_at(&mol);
            let cn_local =
                crate::coordination::gxtb_erf_coordination_numbers(&parameters, &mol).unwrap();
            let (tau, _) = crate::integrals::build_charge_tau3(
                &view,
                &mol,
                &sh,
                &cn_local.values,
                &[],
                false,
                false,
            )
            .unwrap();
            let mut sum = 0.0;
            for i in 0..nshell {
                for j in 0..nshell {
                    sum += adjoint[(i, j)] * tau[(i, j)];
                }
            }
            sum
        };

        let h = 1.0e-4;
        let mut max_dev = 0.0_f64;
        let mut max_ref = 0.0_f64;
        for a in 0..ndof {
            for b in a..ndof {
                let corner = |sa: f64, sb: f64| {
                    let mut disp = vec![0.0; ndof];
                    disp[a] += sa * h;
                    disp[b] += sb * h;
                    contracted_value(&disp)
                };
                let fd = (corner(1.0, 1.0) - corner(1.0, -1.0) - corner(-1.0, 1.0)
                    + corner(-1.0, -1.0))
                    / (4.0 * h * h);
                max_dev = max_dev.max((analytic[(a, b)] - fd).abs());
                max_ref = max_ref.max(fd.abs());
            }
        }
        eprintln!("PERIODIC_TAU3_D2 max dev = {max_dev:.3e}, max |ref| = {max_ref:.3e}");
        assert!(
            max_ref > 1.0e-4,
            "periodic τ₃ kernel Hessian gate vacuous: {max_ref:.3e}"
        );
        assert!(
            max_dev < 5.0e-5,
            "periodic τ₃ kernel second derivatives vs FD: max dev = {max_dev:.3e}"
        );
    }
}
