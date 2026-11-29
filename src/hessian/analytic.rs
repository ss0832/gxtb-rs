// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Analytic pair and coordination-number Hessian helpers.
//!
//! # Status
//! These helpers supply classical radial and coordination derivatives. The
//! production relaxed Hessian is assembled in `relaxed_total` through
//! [`super::analytic_hessian_report`]; [`super::numerical`] is its independent
//! finite-difference reference. The legacy response-interface sketches below
//! do not implement that production driver. Their optional charge/density
//! response flags remain unsupported on this helper API.
//!
//! # The decomposition
//! Write the total energy as `E(R, q(R), P(R))`, where `R` are the nuclear
//! coordinates, `q` the self-consistent atomic charges (and shell charges /
//! atomic multipoles) and `P` the density matrix. Both `q` and `P` are implicit
//! functions of `R` fixed by the SCF stationarity condition. The exact
//! Cartesian Hessian is
//!
//! ```text
//! d^2E/dR_a dR_b = ∂^2E/∂R_a∂R_b                    (I,  "explicit"/frozen)
//!               + ∂^2E/∂R_a∂q · dq/dR_b + (a<->b)   (II, charge response)
//!               + (density-response terms in dP/dR)  (III, orbital response)
//! ```
//!
//! - **Part I (explicit / frozen)** is the second derivative at *frozen*
//!   charges and density. For the two-body classical terms it is a sum of
//!   radial pair Hessians — see [`pair_hessian_block`] / [`weighted_pair_hessian`]
//!   — and the coordination number enters here through
//!   [`add_weighted_coordination_hessian`] (the exact `d^2CN/dR dR` contracted
//!   with `∂E/∂CN`). Part I is fully analytic and available now.
//! - **Part II (charge response)** needs `dq/dR`, the solution of the
//!   coupled-perturbed charge equations. The response *kernel* is exactly the
//!   one already used and validated in the analytic gradient
//!   (`add_atom_charge_response_gradient` and friends in
//!   [`crate::calculator`]): the second-order Coulomb / effective-hardness
//!   matrix plus the on-site first/third/fourth-order curvature. Solving
//!   `K · (dq/dR) = -∂(gradient RHS)/∂R` for the perturbed charges is the CPSCF
//!   step. The [`ChargeResponseSystem`] type below sketches this seam.
//! - **Part III (orbital/density response)** couples through the density-matrix
//!   dependence of `H0`, the exchange kernels and the AES multipoles. It
//!   requires the coupled-perturbed self-consistent-field (CPSCF) solution for
//!   `dC/dR` (or equivalently the relaxed one-particle density derivative). Its
//!   seam is [`DensityResponseSystem`].
//!
//! Parts II and III reuse the *same* response operators the gradient already
//! builds; the analytic Hessian is therefore an incremental assembly on top of
//! validated machinery, not a fresh derivation. The exact pieces here (pair
//! Hessian, CN Hessian) are Part I and are what the response parts contract
//! against.

use crate::coordination::{
    GXTB_ERF_CN_CUTOFF, GXTB_ERF_CN_KCN, d4_erf_count_radial_derivative,
    d4_erf_count_radial_second_derivative,
};
use crate::error::{GxtbError, Result};
use crate::matrix::Matrix;
use crate::molecule::Molecule;
use crate::parameters::ParameterStore;

/// Options controlling which parts of the analytic Hessian are assembled.
///
/// The response flags gate Parts II/III above. With both `false` the result is
/// the frozen-density ("core") analytic Hessian — exact for the explicit
/// nuclear second derivatives, and a useful approximation / optimizer
/// preconditioner on its own.
#[derive(Clone, Debug)]
pub struct AnalyticHessianOptions {
    /// Include the explicit (frozen charge/density) two-body second derivatives.
    pub include_explicit: bool,
    /// Include the charge-response contribution (Part II). Requires the CPSCF
    /// charge solve; not yet implemented (see [`ChargeResponseSystem`]).
    pub include_charge_response: bool,
    /// Include the orbital/density-response contribution (Part III). Requires
    /// the CPSCF density solve; not yet implemented
    /// (see [`DensityResponseSystem`]).
    pub include_density_response: bool,
}

impl Default for AnalyticHessianOptions {
    fn default() -> Self {
        Self {
            include_explicit: true,
            include_charge_response: false,
            include_density_response: false,
        }
    }
}

/// The exact Cartesian second-derivative block `B = ∂^2 e / ∂R_i ∂R_i` of a
/// radial pair term `e = phi(r)`, `r = |R_i - R_j|`, given the separation
/// vector `r_vec = R_i - R_j`, the first derivative `de_dr = phi'(r)` and the
/// second derivative `d2e_dr2 = phi''(r)`.
///
/// With the unit vector `u = r_vec / r`,
/// `B = phi''(r) u⊗u + (phi'(r)/r) (I - u⊗u)`.
/// The other blocks follow by translational invariance: the `(j,j)` block
/// equals `B`, and the `(i,j)` / `(j,i)` blocks equal `-B` (see
/// [`add_pair_hessian`]).
pub fn pair_hessian_block(r_vec: [f64; 3], de_dr: f64, d2e_dr2: f64) -> [[f64; 3]; 3] {
    let r2 = r_vec[0] * r_vec[0] + r_vec[1] * r_vec[1] + r_vec[2] * r_vec[2];
    let r = r2.sqrt();
    let mut block = [[0.0; 3]; 3];
    if r <= 1.0e-12 {
        // Degenerate separation: no well-defined direction; contribute nothing.
        return block;
    }
    let inv_r = 1.0 / r;
    let u = [r_vec[0] * inv_r, r_vec[1] * inv_r, r_vec[2] * inv_r];
    let radial = de_dr * inv_r; // phi'(r)/r
    for a in 0..3 {
        for b in 0..3 {
            let delta = if a == b { 1.0 } else { 0.0 };
            block[a][b] = d2e_dr2 * u[a] * u[b] + radial * (delta - u[a] * u[b]);
        }
    }
    block
}

/// Scatter the pair second-derivative `block` (from [`pair_hessian_block`]) for
/// atoms `i`, `j` into the full `3N x 3N` Cartesian Hessian: the `(i,i)` and
/// `(j,j)` diagonal blocks receive `+block`, the `(i,j)` and `(j,i)` off-diagonal
/// blocks receive `-block`.
pub fn add_pair_hessian(hessian: &mut Matrix, i: usize, j: usize, block: [[f64; 3]; 3]) {
    for a in 0..3 {
        for b in 0..3 {
            let value = block[a][b];
            hessian[(3 * i + a, 3 * i + b)] += value;
            hessian[(3 * j + a, 3 * j + b)] += value;
            hessian[(3 * i + a, 3 * j + b)] -= value;
            hessian[(3 * j + a, 3 * i + b)] -= value;
        }
    }
}

/// One radial two-body contribution: atoms `(i, j)` with the pair energy's
/// first and second radial derivatives already evaluated. This is the term-
/// agnostic interface a classical two-body term exposes to the assembler; the
/// term supplies `de_dr`/`d2e_dr2` (at frozen charges/CN) and the assembler
/// turns them into Cartesian Hessian blocks.
#[derive(Clone, Copy, Debug)]
pub struct PairHessianTerm {
    pub i: usize,
    pub j: usize,
    /// Separation vector `R_i - R_j`.
    pub r_vec: [f64; 3],
    /// phi'(r).
    pub de_dr: f64,
    /// phi''(r).
    pub d2e_dr2: f64,
}

/// Assemble the `3N x 3N` Cartesian Hessian of a sum of radial pair terms
/// `E = sum_pairs phi_pair(r)`. This is the reusable engine for the explicit
/// (Part I) second derivatives of any classical two-body term (repulsion,
/// two-body dispersion, ...) once the term provides its per-pair radial
/// derivatives.
pub fn weighted_pair_hessian(nat: usize, terms: &[PairHessianTerm]) -> Matrix {
    let mut hessian = Matrix::zeros(3 * nat, 3 * nat);
    for term in terms {
        let block = pair_hessian_block(term.r_vec, term.de_dr, term.d2e_dr2);
        add_pair_hessian(&mut hessian, term.i, term.j, block);
    }
    hessian
}

/// Exact contribution of the coordination number to the analytic Hessian,
/// contracted with a per-atom weight: adds `sum_A w_A * d^2 CN_A / dR dR` to
/// `hessian`, where `CN_A` is the g-xTB erf coordination number.
///
/// Because the erf CN adds each pair `(i,j)` symmetrically to both `CN_i` and
/// `CN_j` (`crate::coordination::gxtb_erf_coordination_numbers`), the weighted
/// sum is `W(R) = sum_{i<j} (w_i + w_j) * count(r_ij)`, whose Hessian is an
/// exact sum of radial pair Hessians. `cn_weights[A] = ∂E/∂CN_A` is exactly the
/// quantity the term already forms for its analytic gradient, so this is the
/// drop-in CN part of Part I / II.
pub fn add_weighted_coordination_hessian(
    hessian: &mut Matrix,
    molecule: &Molecule,
    parameters: &ParameterStore,
    cn_weights: &[f64],
) -> Result<()> {
    let nat = molecule.len();
    let view = parameters.gxtb();
    for i in 0..nat {
        for j in (i + 1)..nat {
            let zi = molecule.atoms()[i].atomic_number;
            let zj = molecule.atoms()[j].atomic_number;
            let rcov_i = view.cn_rcov(zi)?;
            let rcov_j = view.cn_rcov(zj)?;
            if !(rcov_i > 0.0 && rcov_j > 0.0) {
                continue;
            }
            let rcov_sum = rcov_i + rcov_j;
            let delta = molecule.displacement(i, j);
            let r = (delta[0] * delta[0] + delta[1] * delta[1] + delta[2] * delta[2]).sqrt();
            if r <= 1.0e-12 || r > GXTB_ERF_CN_CUTOFF {
                continue;
            }
            let weight = cn_weights[i] + cn_weights[j];
            if weight == 0.0 {
                continue;
            }
            let de_dr = weight * d4_erf_count_radial_derivative(r, rcov_sum, GXTB_ERF_CN_KCN, 1.0);
            let d2e_dr2 =
                weight * d4_erf_count_radial_second_derivative(r, rcov_sum, GXTB_ERF_CN_KCN, 1.0);
            let block = pair_hessian_block(delta, de_dr, d2e_dr2);
            add_pair_hessian(hessian, i, j, block);
        }
    }
    Ok(())
}

/// Cartesian Hessian of the **single scalar** g-xTB erf coordination number
/// `CN_I = sum_{J != I} count(r_IJ)` for one atom `I`, added to `hessian`
/// (`3N x 3N`). Each pair `(I, J)` contributes `pair_hessian_block(count'(r_IJ),
/// count''(r_IJ))` on the `I, J` blocks — this is the exact `d²CN_I/dR dR` the
/// dynamic-basis coefficient composition needs (the shell's atom-`I` CN channel).
///
/// This targets one atom's CN only and must NOT be confused with the weighted
/// sum [`add_weighted_coordination_hessian`]: pair `(I, J)` contributes to
/// `CN_I`'s tensor here, never to `CN_J`'s (that is a separate call with
/// `atom = J`).
pub fn coordination_number_atom_hessian(
    molecule: &Molecule,
    parameters: &ParameterStore,
    atom: usize,
    hessian: &mut Matrix,
) -> Result<()> {
    coordination_number_atom_hessian_with_shifts(
        molecule,
        parameters,
        crate::nn::ShiftView::none(),
        atom,
        hessian,
    )
}

/// [`coordination_number_atom_hessian`] with NN-xTB per-atom covalent-radius
/// shifts (class `cn_covalent_radius`) — the second derivative of the CN that
/// `coordination::gxtb_erf_coordination_numbers_with_shifts` counts. A state
/// converged with a shift table must be differentiated with the same radii;
/// with no model installed this is the unshifted function bit for bit.
pub fn coordination_number_atom_hessian_with_shifts(
    molecule: &Molecule,
    parameters: &ParameterStore,
    shifts: crate::nn::ShiftView<'_>,
    atom: usize,
    hessian: &mut Matrix,
) -> Result<()> {
    let view = parameters.gxtb_with_shifts(shifts);
    let z_i = molecule.atoms()[atom].atomic_number;
    let rcov_i = view.cn_rcov_for_atom(z_i, atom)?;
    if rcov_i <= 0.0 {
        return Ok(());
    }
    // Periodic branch (the periodic Γ Hessian cn_second): image-summed pair blocks with the SAME
    // counting kernel + cutoff as `gxtb_erf_coordination_numbers`' periodic
    // value walker (self-images are derivative-null — see the walker's doc).
    if let Some(cell) = molecule.cell() {
        let rcov: Vec<f64> = molecule
            .atoms()
            .iter()
            .enumerate()
            .map(|(index, a)| view.cn_rcov_for_atom(a.atomic_number, index))
            .collect::<Result<_>>()?;
        return crate::coordination::periodic_coordination_atom_hessian_sum(
            cell,
            molecule,
            GXTB_ERF_CN_CUTOFF,
            atom,
            |j, r| {
                if rcov[j] <= 0.0 {
                    return (0.0, 0.0);
                }
                let rcov_sum = rcov_i + rcov[j];
                (
                    d4_erf_count_radial_derivative(r, rcov_sum, GXTB_ERF_CN_KCN, 1.0),
                    d4_erf_count_radial_second_derivative(r, rcov_sum, GXTB_ERF_CN_KCN, 1.0),
                )
            },
            hessian,
        );
    }
    for j in 0..molecule.len() {
        if j == atom {
            continue;
        }
        let z_j = molecule.atoms()[j].atomic_number;
        let rcov_j = view.cn_rcov_for_atom(z_j, j)?;
        if rcov_j <= 0.0 {
            continue;
        }
        let rcov_sum = rcov_i + rcov_j;
        let delta = molecule.displacement(atom, j);
        let r = (delta[0] * delta[0] + delta[1] * delta[1] + delta[2] * delta[2]).sqrt();
        if r <= 1.0e-12 || r > GXTB_ERF_CN_CUTOFF {
            continue;
        }
        let de_dr = d4_erf_count_radial_derivative(r, rcov_sum, GXTB_ERF_CN_KCN, 1.0);
        let d2e_dr2 = d4_erf_count_radial_second_derivative(r, rcov_sum, GXTB_ERF_CN_KCN, 1.0);
        let block = pair_hessian_block(delta, de_dr, d2e_dr2);
        add_pair_hessian(hessian, atom, j, block);
    }
    Ok(())
}

/// Cartesian Hessian of the single scalar **q-vSZP basis** coordination number
/// `CN_I = Σ_J logistic_count(r_IJ)` for atom `I`, added to `hessian`. Same
/// structure as [`coordination_number_atom_hessian`] but with the logistic count,
/// the `4/3·(rcov_i+rcov_j)` threshold, and the given `steepness`/`cutoff` — this
/// is the CN driver the analytic *overlap* Hessian needs for the q-vSZP
/// coefficient response (that basis is driven by this CN, not the g-xTB erf CN).
pub fn qvszp_basis_coordination_atom_hessian(
    molecule: &Molecule,
    parameters: &ParameterStore,
    steepness: f64,
    pair_contribution_cutoff: f64,
    atom: usize,
    hessian: &mut Matrix,
) -> Result<()> {
    if molecule.cell().is_some() {
        // Mirror `qvszp_basis_coordination_numbers`: the filtered (logistic)
        // basis-CN variant rejects cells; the production periodic basis CN is
        // the MCTC-erf variant (`qvszp_mctc_erf_coordination_atom_hessian`).
        return Err(GxtbError::InvalidInput(
            "the filtered q-vSZP basis CN Hessian does not support periodic cells".to_string(),
        ));
    }
    let view = parameters.gxtb();
    let z_i = molecule.atoms()[atom].atomic_number;
    let rcov_i = view.cn_rcov(z_i)?;
    if rcov_i <= 0.0 {
        return Ok(());
    }
    for j in 0..molecule.len() {
        if j == atom {
            continue;
        }
        let z_j = molecule.atoms()[j].atomic_number;
        let rcov_j = view.cn_rcov(z_j)?;
        if rcov_j <= 0.0 {
            continue;
        }
        let threshold = crate::coordination::coordination_threshold(rcov_i, rcov_j);
        let delta = molecule.displacement(atom, j);
        let r = (delta[0] * delta[0] + delta[1] * delta[1] + delta[2] * delta[2]).sqrt();
        if r <= 1.0e-12 {
            continue;
        }
        // Match the value function: skip pairs whose logistic contribution is
        // below the cutoff (a CONTRIBUTION cutoff, not a distance cutoff).
        let contribution = crate::coordination::logistic_coordination(r, threshold, steepness);
        if contribution <= pair_contribution_cutoff {
            continue;
        }
        let de_dr =
            crate::coordination::logistic_coordination_radial_derivative(r, threshold, steepness);
        let d2e_dr2 = crate::coordination::logistic_coordination_radial_second_derivative(
            r, threshold, steepness,
        );
        let block = pair_hessian_block(delta, de_dr, d2e_dr2);
        add_pair_hessian(hessian, atom, j, block);
    }
    Ok(())
}

/// Cartesian Hessian `d²CN_atom/dR dR` for the q-vSZP **MCTC-erf** basis
/// coordination number of a single `atom` (the production default when
/// `use_mctc_erf_coordination_for_qvszp_basis_cn` is set). Uses the erf-count
/// covalent radii (`qvszp_cov_radius`) and the erf-count radial derivatives; no
/// contribution cutoff (matching `qvszp_mctc_erf_coordination_numbers`).
pub fn qvszp_mctc_erf_coordination_atom_hessian(
    molecule: &Molecule,
    parameters: &ParameterStore,
    atom: usize,
    hessian: &mut Matrix,
) -> Result<()> {
    let view = parameters.gxtb();
    let z_i = molecule.atoms()[atom].atomic_number;
    let rcov_i = view.qvszp_cov_radius(z_i)?;
    if rcov_i <= 0.0 {
        return Ok(());
    }
    // Periodic branch (the periodic Γ Hessian cn_second): same kernel + cutoff as the production
    // periodic basis-CN value walker in `qvszp_mctc_erf_coordination_numbers`.
    if let Some(cell) = molecule.cell() {
        let rcov: Vec<f64> = molecule
            .atoms()
            .iter()
            .map(|a| view.qvszp_cov_radius(a.atomic_number))
            .collect::<Result<_>>()?;
        return crate::coordination::periodic_coordination_atom_hessian_sum(
            cell,
            molecule,
            crate::integrals::QVSZP_BASIS_CN_PERIODIC_CUTOFF,
            atom,
            |j, r| {
                if rcov[j] <= 0.0 {
                    return (0.0, 0.0);
                }
                let rc = rcov_i + rcov[j];
                (
                    crate::integrals::qvszp_mctc_erf_coordination_radial_derivative(r, rc),
                    crate::integrals::qvszp_mctc_erf_coordination_radial_second_derivative(r, rc),
                )
            },
            hessian,
        );
    }
    for j in 0..molecule.len() {
        if j == atom {
            continue;
        }
        let z_j = molecule.atoms()[j].atomic_number;
        let rcov_j = view.qvszp_cov_radius(z_j)?;
        if rcov_j <= 0.0 {
            continue;
        }
        let delta = molecule.displacement(atom, j);
        let r = (delta[0] * delta[0] + delta[1] * delta[1] + delta[2] * delta[2]).sqrt();
        if r <= 1.0e-12 {
            continue;
        }
        let rc = rcov_i + rcov_j;
        let de_dr = crate::integrals::qvszp_mctc_erf_coordination_radial_derivative(r, rc);
        let d2e_dr2 = crate::integrals::qvszp_mctc_erf_coordination_radial_second_derivative(r, rc);
        let block = pair_hessian_block(delta, de_dr, d2e_dr2);
        add_pair_hessian(hessian, atom, j, block);
    }
    Ok(())
}

/// Cartesian Hessian `d2CN_atom/dR dR` for the **D4 dispersion** erf coordination
/// number of a single `atom`, added to `hessian`. The D4 CN uses its OWN erf
/// counting function: D4 covalent radii (`d4_erf_cov_radius`, distinct from the
/// g-xTB CN `cn_rcov` and the q-vSZP `qvszp_cov_radius`), the parameter-file
/// denominator exponent (`d4_erf_denominator_exponent`), the caller-supplied
/// `steepness`, and a `cutoff` that is a DISTANCE cutoff (pairs with `r > cutoff`
/// are skipped), matching
/// [`crate::coordination::d4_erf_coordination_numbers`] (the non
/// electronegativity-scaled variant, `en_factor = 1`). Each surviving pair
/// `(atom, j)` contributes `pair_hessian_block(count'(r), count''(r))` on the
/// `atom, j` blocks.
///
/// Pass the same `steepness`/`cutoff` the value function is called with (the
/// SCF-D4 CN path uses `steepness = 7.5`, `cutoff = 40.0`).
pub fn d4_erf_coordination_atom_hessian(
    molecule: &Molecule,
    parameters: &ParameterStore,
    steepness: f64,
    cutoff: f64,
    atom: usize,
    hessian: &mut Matrix,
) -> Result<()> {
    let view = parameters.gxtb();
    // Same denominator exponent the value function reads from the parameters.
    let denominator_exponent = view.d4_erf_denominator_exponent()?;
    let z_i = molecule.atoms()[atom].atomic_number;
    let rcov_i = view.d4_erf_cov_radius(z_i)?;
    if !(rcov_i.is_finite() && rcov_i > 0.0) {
        return Ok(());
    }
    // Periodic branch (the periodic Γ Hessian cn_second): same kernel + DISTANCE cutoff as the
    // periodic value walker of `d4_erf_coordination_numbers` (`en_factor = 1`
    // — the non-EN-scaled variant this molecular Hessian already mirrors).
    if let Some(cell) = molecule.cell() {
        let rcov: Vec<f64> = molecule
            .atoms()
            .iter()
            .map(|a| view.d4_erf_cov_radius(a.atomic_number))
            .collect::<Result<_>>()?;
        return crate::coordination::periodic_coordination_atom_hessian_sum(
            cell,
            molecule,
            cutoff,
            atom,
            |j, r| {
                if !(rcov[j].is_finite() && rcov[j] > 0.0) {
                    return (0.0, 0.0);
                }
                let rcov_sum = rcov_i + rcov[j];
                (
                    d4_erf_count_radial_derivative(r, rcov_sum, steepness, denominator_exponent),
                    d4_erf_count_radial_second_derivative(
                        r,
                        rcov_sum,
                        steepness,
                        denominator_exponent,
                    ),
                )
            },
            hessian,
        );
    }
    for j in 0..molecule.len() {
        if j == atom {
            continue;
        }
        let z_j = molecule.atoms()[j].atomic_number;
        let rcov_j = view.d4_erf_cov_radius(z_j)?;
        if !(rcov_j.is_finite() && rcov_j > 0.0) {
            continue;
        }
        let rcov_sum = rcov_i + rcov_j;
        let delta = molecule.displacement(atom, j);
        let r = (delta[0] * delta[0] + delta[1] * delta[1] + delta[2] * delta[2]).sqrt();
        if r <= 1.0e-12 {
            continue;
        }
        // Match the value function's DISTANCE cutoff exactly.
        if cutoff.is_finite() && r > cutoff {
            continue;
        }
        let de_dr = d4_erf_count_radial_derivative(r, rcov_sum, steepness, denominator_exponent);
        let d2e_dr2 =
            d4_erf_count_radial_second_derivative(r, rcov_sum, steepness, denominator_exponent);
        let block = pair_hessian_block(delta, de_dr, d2e_dr2);
        add_pair_hessian(hessian, atom, j, block);
    }
    Ok(())
}

/// Seam for the coupled-perturbed charge equations (Part II above).
///
/// Solving `kernel * (dq/dR_c) = rhs_c` for each Cartesian perturbation `c`
/// yields the perturbed atomic/shell charges. `kernel` is the same
/// second-order Coulomb + on-site curvature operator the gradient's charge
/// response already assembles; `rhs` is minus the explicit derivative of the
/// charge stationarity condition. This type marks the interface; the solver is
/// not yet implemented.
#[derive(Clone, Debug, Default)]
pub struct ChargeResponseSystem {
    /// Symmetric response kernel `K` (n_charge x n_charge).
    pub kernel: Option<Matrix>,
    /// Per-Cartesian right-hand sides `rhs[c]` (length n_charge).
    pub rhs: Vec<Vec<f64>>,
}

/// Seam for the coupled-perturbed SCF density equations (Part III above).
///
/// This carries the orbital-response data (`dC/dR` or the relaxed density
/// derivative) needed by the density-dependent terms (H0, exchange, AES). Not
/// yet implemented; documented here so the density-response terms have a stable
/// place to hang once the CPSCF solve lands.
#[derive(Clone, Debug, Default)]
pub struct DensityResponseSystem {
    /// Per-Cartesian relaxed density-matrix derivatives, AO basis.
    pub density_derivatives: Vec<Matrix>,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::molecule::{Atom, Molecule};

    fn atom(atomic_number: u8, position: [f64; 3]) -> Atom {
        Atom {
            atomic_number,
            position,
        }
    }

    #[test]
    fn pair_hessian_block_matches_finite_difference() {
        // Model radial term phi(r) = exp(-0.7 r) + 1.3 / r, first and second
        // derivatives supplied directly.
        let dphi = |r: f64| -0.7 * (-0.7 * r).exp() - 1.3 / (r * r);
        let d2phi = |r: f64| 0.49 * (-0.7 * r).exp() + 2.6 / (r * r * r);

        let r_vec: [f64; 3] = [1.1, -0.6, 0.35];
        let r = (r_vec[0] * r_vec[0] + r_vec[1] * r_vec[1] + r_vec[2] * r_vec[2]).sqrt();
        let block = pair_hessian_block(r_vec, dphi(r), d2phi(r));

        // The (i,i) block is d/dR_i of the gradient g_a = phi'(r) u_a.
        // Finite-difference that gradient wrt R_i (== moving r_vec).
        for a in 0..3 {
            let grad_component = |rv: [f64; 3]| -> f64 {
                let rr = (rv[0] * rv[0] + rv[1] * rv[1] + rv[2] * rv[2]).sqrt();
                dphi(rr) * rv[a] / rr
            };
            for b in 0..3 {
                let h = 1.0e-6;
                let mut plus = r_vec;
                let mut minus = r_vec;
                plus[b] += h;
                minus[b] -= h;
                let fd = (grad_component(plus) - grad_component(minus)) / (2.0 * h);
                assert!(
                    (block[a][b] - fd).abs() < 1.0e-6,
                    "block[{a}][{b}] = {} vs fd {}",
                    block[a][b],
                    fd
                );
            }
        }
    }

    #[test]
    fn pair_hessian_reconstructs_two_body_energy_hessian() {
        // A two-atom system with a known pair energy: verify the assembled
        // 6x6 Hessian equals the finite-difference Hessian of the energy.
        let phi = |r: f64| (-0.9 * r).exp();
        let dphi = |r: f64| -0.9 * (-0.9 * r).exp();
        let d2phi = |r: f64| 0.81 * (-0.9 * r).exp();

        let pos_i: [f64; 3] = [0.0, 0.0, 0.0];
        let pos_j: [f64; 3] = [1.4, 0.3, -0.5];
        let r_vec = [
            pos_i[0] - pos_j[0],
            pos_i[1] - pos_j[1],
            pos_i[2] - pos_j[2],
        ];
        let r = (r_vec[0] * r_vec[0] + r_vec[1] * r_vec[1] + r_vec[2] * r_vec[2]).sqrt();

        let mut hessian = Matrix::zeros(6, 6);
        let block = pair_hessian_block(r_vec, dphi(r), d2phi(r));
        add_pair_hessian(&mut hessian, 0, 1, block);

        // Finite-difference Hessian of E = phi(|R0 - R1|).
        let energy = |p0: [f64; 3], p1: [f64; 3]| {
            let d = [p0[0] - p1[0], p0[1] - p1[1], p0[2] - p1[2]];
            phi((d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt())
        };
        let coords = [pos_i, pos_j];
        let h = 1.0e-4;
        for r_idx in 0..6 {
            for c_idx in 0..6 {
                let displace = |coords: &mut [[f64; 3]; 2], idx: usize, s: f64| {
                    coords[idx / 3][idx % 3] += s;
                };
                let mut pp = coords;
                displace(&mut pp, r_idx, h);
                displace(&mut pp, c_idx, h);
                let mut pm = coords;
                displace(&mut pm, r_idx, h);
                displace(&mut pm, c_idx, -h);
                let mut mp = coords;
                displace(&mut mp, r_idx, -h);
                displace(&mut mp, c_idx, h);
                let mut mm = coords;
                displace(&mut mm, r_idx, -h);
                displace(&mut mm, c_idx, -h);
                let fd = (energy(pp[0], pp[1]) - energy(pm[0], pm[1]) - energy(mp[0], mp[1])
                    + energy(mm[0], mm[1]))
                    / (4.0 * h * h);
                assert!(
                    (hessian[(r_idx, c_idx)] - fd).abs() < 1.0e-5,
                    "H[{r_idx}][{c_idx}] = {} vs fd {}",
                    hessian[(r_idx, c_idx)],
                    fd
                );
            }
        }
    }

    #[test]
    fn coordination_number_second_radial_derivative_matches_fd() {
        let rcov_sum = 2.35;
        let r = 3.1;
        let h = 1.0e-6;
        let d1 = |x: f64| d4_erf_count_radial_derivative(x, rcov_sum, GXTB_ERF_CN_KCN, 1.0);
        let fd = (d1(r + h) - d1(r - h)) / (2.0 * h);
        let analytic = d4_erf_count_radial_second_derivative(r, rcov_sum, GXTB_ERF_CN_KCN, 1.0);
        assert!((analytic - fd).abs() < 1.0e-7, "{analytic} vs {fd}");
    }

    #[test]
    fn weighted_coordination_hessian_matches_finite_difference() {
        // W(R) = sum_A w_A CN_A ; verify its assembled Hessian against a
        // finite-difference Hessian of the weighted coordination sum.
        let parameters = ParameterStore::from_path("data/parameters").expect("parameters");
        let atoms = vec![
            atom(8, [0.0, 0.0, 0.0]),
            atom(1, [0.0, 1.43, 1.11]),
            atom(1, [0.0, -1.43, 1.11]),
            atom(6, [0.0, 0.0, -2.6]),
        ];
        let molecule = Molecule::new(atoms, 0).expect("molecule");
        let nat = molecule.len();
        let weights = [0.37, -0.11, 0.52, -0.78];

        let weighted_cn = |mol: &Molecule| -> f64 {
            let cn =
                crate::coordination::gxtb_erf_coordination_numbers(&parameters, mol).expect("cn");
            cn.values
                .iter()
                .zip(weights.iter())
                .map(|(v, w)| v * w)
                .sum::<f64>()
        };

        let mut hessian = Matrix::zeros(3 * nat, 3 * nat);
        add_weighted_coordination_hessian(&mut hessian, &molecule, &parameters, &weights)
            .expect("cn hessian");

        let h = 1.0e-4;
        for r_idx in 0..3 * nat {
            for c_idx in r_idx..3 * nat {
                let (ra, rax) = (r_idx / 3, r_idx % 3);
                let (ca, cax) = (c_idx / 3, c_idx % 3);
                // Second mixed difference of the weighted CN sum.
                let mut pp = molecule.atoms().to_vec();
                pp[ra].position[rax] += h;
                pp[ca].position[cax] += h;
                let mut pm = molecule.atoms().to_vec();
                pm[ra].position[rax] += h;
                pm[ca].position[cax] -= h;
                let mut mp = molecule.atoms().to_vec();
                mp[ra].position[rax] -= h;
                mp[ca].position[cax] += h;
                let mut mm = molecule.atoms().to_vec();
                mm[ra].position[rax] -= h;
                mm[ca].position[cax] -= h;
                let fd = (weighted_cn(&Molecule::new(pp, 0).unwrap())
                    - weighted_cn(&Molecule::new(pm, 0).unwrap())
                    - weighted_cn(&Molecule::new(mp, 0).unwrap())
                    + weighted_cn(&Molecule::new(mm, 0).unwrap()))
                    / (4.0 * h * h);
                assert!(
                    (hessian[(r_idx, c_idx)] - fd).abs() < 5.0e-6,
                    "H[{r_idx}][{c_idx}] = {} vs fd {}",
                    hessian[(r_idx, c_idx)],
                    fd
                );
            }
        }
    }

    #[test]
    fn coordination_number_atom_hessian_matches_finite_difference() {
        // d²CN_I/dR dR for a single atom I vs a 4-corner finite difference of
        // the scalar CN_I(R).
        let parameters = ParameterStore::from_path("data/parameters").expect("parameters");
        let atoms = vec![
            atom(8, [0.0, 0.0, 0.0]),
            atom(1, [0.0, 1.43, 1.11]),
            atom(1, [0.0, -1.43, 1.11]),
            atom(6, [0.0, 0.0, -2.6]),
        ];
        let molecule = Molecule::new(atoms, 0).expect("molecule");
        let nat = molecule.len();
        let target = 0usize; // oxygen

        let mut hessian = Matrix::zeros(3 * nat, 3 * nat);
        coordination_number_atom_hessian(&molecule, &parameters, target, &mut hessian)
            .expect("cn atom hessian");

        let cn_value = |mol: &Molecule| -> f64 {
            crate::coordination::gxtb_erf_coordination_numbers(&parameters, mol)
                .expect("cn")
                .values[target]
        };
        let h = 1.0e-4;
        for r_idx in 0..3 * nat {
            for c_idx in r_idx..3 * nat {
                let (ra, rax) = (r_idx / 3, r_idx % 3);
                let (ca, cax) = (c_idx / 3, c_idx % 3);
                let mut pp = molecule.atoms().to_vec();
                pp[ra].position[rax] += h;
                pp[ca].position[cax] += h;
                let mut pm = molecule.atoms().to_vec();
                pm[ra].position[rax] += h;
                pm[ca].position[cax] -= h;
                let mut mp = molecule.atoms().to_vec();
                mp[ra].position[rax] -= h;
                mp[ca].position[cax] += h;
                let mut mm = molecule.atoms().to_vec();
                mm[ra].position[rax] -= h;
                mm[ca].position[cax] -= h;
                let fd = (cn_value(&Molecule::new(pp, 0).unwrap())
                    - cn_value(&Molecule::new(pm, 0).unwrap())
                    - cn_value(&Molecule::new(mp, 0).unwrap())
                    + cn_value(&Molecule::new(mm, 0).unwrap()))
                    / (4.0 * h * h);
                assert!(
                    (hessian[(r_idx, c_idx)] - fd).abs() < 5.0e-6,
                    "CN H[{r_idx}][{c_idx}] = {} vs fd {}",
                    hessian[(r_idx, c_idx)],
                    fd
                );
            }
        }
    }

    #[test]
    fn qvszp_basis_coordination_atom_hessian_matches_finite_difference() {
        // d²CN_I/dR dR for the q-vSZP basis (logistic) coordination number.
        let parameters = ParameterStore::from_path("data/parameters").expect("parameters");
        let atoms = vec![
            atom(8, [0.0, 0.0, 0.0]),
            atom(1, [0.05, 1.41, 1.08]),
            atom(1, [-0.1, -1.4, 1.05]),
            atom(6, [0.1, 0.02, -2.55]),
        ];
        let molecule = Molecule::new(atoms, 0).expect("molecule");
        let nat = molecule.len();
        let target = 0usize;
        let steepness = 3.75;
        let cutoff = 1.0e-6; // contribution cutoff (matches the value function)

        let mut hessian = Matrix::zeros(3 * nat, 3 * nat);
        qvszp_basis_coordination_atom_hessian(
            &molecule,
            &parameters,
            steepness,
            cutoff,
            target,
            &mut hessian,
        )
        .expect("qvszp basis cn atom hessian");

        let cn_value = |mol: &Molecule| -> f64 {
            crate::integrals::qvszp_basis_coordination_numbers(&parameters, mol, steepness, cutoff)
                .expect("qvszp cn")
                .values[target]
        };
        let h = 1.0e-4;
        for r_idx in 0..3 * nat {
            for c_idx in r_idx..3 * nat {
                let (ra, rax) = (r_idx / 3, r_idx % 3);
                let (ca, cax) = (c_idx / 3, c_idx % 3);
                let mut pp = molecule.atoms().to_vec();
                pp[ra].position[rax] += h;
                pp[ca].position[cax] += h;
                let mut pm = molecule.atoms().to_vec();
                pm[ra].position[rax] += h;
                pm[ca].position[cax] -= h;
                let mut mp = molecule.atoms().to_vec();
                mp[ra].position[rax] -= h;
                mp[ca].position[cax] += h;
                let mut mm = molecule.atoms().to_vec();
                mm[ra].position[rax] -= h;
                mm[ca].position[cax] -= h;
                let fd = (cn_value(&Molecule::new(pp, 0).unwrap())
                    - cn_value(&Molecule::new(pm, 0).unwrap())
                    - cn_value(&Molecule::new(mp, 0).unwrap())
                    + cn_value(&Molecule::new(mm, 0).unwrap()))
                    / (4.0 * h * h);
                assert!(
                    (hessian[(r_idx, c_idx)] - fd).abs() < 5.0e-6,
                    "qvszp CN H[{r_idx}][{c_idx}] = {} vs fd {}",
                    hessian[(r_idx, c_idx)],
                    fd
                );
            }
        }
    }

    #[test]
    fn qvszp_mctc_erf_coordination_atom_hessian_matches_finite_difference() {
        // d²CN_I/dR dR for the q-vSZP MCTC-erf basis coordination number (the
        // production default), FD-validated over every Cartesian pair.
        let parameters = ParameterStore::from_path("data/parameters").expect("parameters");
        let atoms = vec![
            atom(8, [0.0, 0.0, 0.0]),
            atom(1, [0.05, 1.41, 1.08]),
            atom(1, [-0.1, -1.4, 1.05]),
            atom(6, [0.1, 0.02, -2.55]),
        ];
        let molecule = Molecule::new(atoms, 0).expect("molecule");
        let nat = molecule.len();
        let target = 0usize;

        let mut hessian = Matrix::zeros(3 * nat, 3 * nat);
        qvszp_mctc_erf_coordination_atom_hessian(&molecule, &parameters, target, &mut hessian)
            .expect("qvszp mctc erf cn atom hessian");

        let cn_value = |mol: &Molecule| -> f64 {
            crate::integrals::qvszp_mctc_erf_coordination_numbers(&parameters, mol)
                .expect("qvszp mctc cn")
                .values[target]
        };
        let h = 1.0e-4;
        for r_idx in 0..3 * nat {
            for c_idx in r_idx..3 * nat {
                let (ra, rax) = (r_idx / 3, r_idx % 3);
                let (ca, cax) = (c_idx / 3, c_idx % 3);
                let mut pp = molecule.atoms().to_vec();
                pp[ra].position[rax] += h;
                pp[ca].position[cax] += h;
                let mut pm = molecule.atoms().to_vec();
                pm[ra].position[rax] += h;
                pm[ca].position[cax] -= h;
                let mut mp = molecule.atoms().to_vec();
                mp[ra].position[rax] -= h;
                mp[ca].position[cax] += h;
                let mut mm = molecule.atoms().to_vec();
                mm[ra].position[rax] -= h;
                mm[ca].position[cax] -= h;
                let fd = (cn_value(&Molecule::new(pp, 0).unwrap())
                    - cn_value(&Molecule::new(pm, 0).unwrap())
                    - cn_value(&Molecule::new(mp, 0).unwrap())
                    + cn_value(&Molecule::new(mm, 0).unwrap()))
                    / (4.0 * h * h);
                assert!(
                    (hessian[(r_idx, c_idx)] - fd).abs() < 5.0e-6,
                    "qvszp mctc CN H[{r_idx}][{c_idx}] = {} vs fd {}",
                    hessian[(r_idx, c_idx)],
                    fd
                );
            }
        }
    }

    #[test]
    fn d4_erf_coordination_atom_hessian_matches_finite_difference() {
        // d2CN_I/dR dR for the D4 dispersion erf coordination number, validated
        // over every Cartesian pair against a 4-corner finite difference of the
        // scalar D4 CN_I(R) value function. Uses the SCF-D4 CN parameters
        // (steepness = 7.5, cutoff = 40.0) so the analytic block mirrors exactly
        // what the value function computes.
        let parameters = ParameterStore::from_path("data/parameters").expect("parameters");
        let atoms = vec![
            atom(8, [0.0, 0.0, 0.0]),
            atom(1, [0.05, 1.41, 1.08]),
            atom(1, [-0.1, -1.4, 1.05]),
            atom(6, [0.1, 0.02, -2.55]),
        ];
        let molecule = Molecule::new(atoms, 0).expect("molecule");
        let nat = molecule.len();
        let target = 0usize; // oxygen
        let steepness = 7.5;
        let cutoff = 40.0;

        let mut hessian = Matrix::zeros(3 * nat, 3 * nat);
        d4_erf_coordination_atom_hessian(
            &molecule,
            &parameters,
            steepness,
            cutoff,
            target,
            &mut hessian,
        )
        .expect("d4 erf cn atom hessian");

        let cn_value = |mol: &Molecule| -> f64 {
            crate::coordination::d4_erf_coordination_numbers(&parameters, mol, steepness, cutoff)
                .expect("d4 cn")
                .values[target]
        };
        let h = 1.0e-4;
        for r_idx in 0..3 * nat {
            for c_idx in r_idx..3 * nat {
                let (ra, rax) = (r_idx / 3, r_idx % 3);
                let (ca, cax) = (c_idx / 3, c_idx % 3);
                let mut pp = molecule.atoms().to_vec();
                pp[ra].position[rax] += h;
                pp[ca].position[cax] += h;
                let mut pm = molecule.atoms().to_vec();
                pm[ra].position[rax] += h;
                pm[ca].position[cax] -= h;
                let mut mp = molecule.atoms().to_vec();
                mp[ra].position[rax] -= h;
                mp[ca].position[cax] += h;
                let mut mm = molecule.atoms().to_vec();
                mm[ra].position[rax] -= h;
                mm[ca].position[cax] -= h;
                let fd = (cn_value(&Molecule::new(pp, 0).unwrap())
                    - cn_value(&Molecule::new(pm, 0).unwrap())
                    - cn_value(&Molecule::new(mp, 0).unwrap())
                    + cn_value(&Molecule::new(mm, 0).unwrap()))
                    / (4.0 * h * h);
                assert!(
                    (hessian[(r_idx, c_idx)] - fd).abs() < 5.0e-6,
                    "d4 CN H[{r_idx}][{c_idx}] = {} vs fd {}",
                    hessian[(r_idx, c_idx)],
                    fd
                );
            }
        }
    }

    /// the periodic Γ Hessian cn_second gates: the PERIODIC branches of the three production CN
    /// atom Hessians (g-xTB erf, q-vSZP MCTC-erf, D4 erf) against a 4-corner
    /// finite difference of each periodic CN value on a compact sheared cell
    /// (cell preserved on every displaced probe). Also pins the logistic
    /// basis-CN variant's typed cell rejection.
    #[test]
    fn periodic_coordination_atom_hessians_match_finite_differences() {
        let parameters = ParameterStore::from_path("data/parameters").expect("parameters");
        let cell =
            crate::periodic::Lattice::new([[7.0, 0.0, 0.0], [0.3, 7.1, 0.0], [-0.2, 0.25, 6.9]])
                .expect("cell");
        let atoms = vec![
            atom(8, [0.0, 0.0, 0.0]),
            atom(1, [1.43, 0.0, 1.11]),
            atom(1, [-1.43, 0.0, 1.11]),
        ];
        let molecule = Molecule::new(atoms, 0)
            .expect("molecule")
            .with_cell(cell.clone());
        let nat = molecule.len();
        let target = 0usize;
        let h = 1.0e-4;

        let displaced = |base: &Molecule, moves: &[(usize, usize, f64)]| -> Molecule {
            let mut atoms = base.atoms().to_vec();
            for &(a, ax, d) in moves {
                atoms[a].position[ax] += d;
            }
            Molecule::new(atoms, 0)
                .expect("molecule")
                .with_cell(base.cell().expect("cell").clone())
        };

        let check =
            |label: &str, hessian: &Matrix, cn_value: &dyn Fn(&Molecule) -> f64, tolerance: f64| {
                for r_idx in 0..3 * nat {
                    for c_idx in r_idx..3 * nat {
                        let (ra, rax) = (r_idx / 3, r_idx % 3);
                        let (ca, cax) = (c_idx / 3, c_idx % 3);
                        let fd = (cn_value(&displaced(&molecule, &[(ra, rax, h), (ca, cax, h)]))
                            - cn_value(&displaced(&molecule, &[(ra, rax, h), (ca, cax, -h)]))
                            - cn_value(&displaced(&molecule, &[(ra, rax, -h), (ca, cax, h)]))
                            + cn_value(&displaced(&molecule, &[(ra, rax, -h), (ca, cax, -h)])))
                            / (4.0 * h * h);
                        assert!(
                            (hessian[(r_idx, c_idx)] - fd).abs() < tolerance,
                            "{label} periodic CN H[{r_idx}][{c_idx}] = {} vs fd {}",
                            hessian[(r_idx, c_idx)],
                            fd
                        );
                    }
                }
            };

        // g-xTB erf CN.
        let mut hessian = Matrix::zeros(3 * nat, 3 * nat);
        coordination_number_atom_hessian(&molecule, &parameters, target, &mut hessian)
            .expect("periodic gxtb-erf cn hessian");
        check(
            "gxtb-erf",
            &hessian,
            &|mol| {
                crate::coordination::gxtb_erf_coordination_numbers(&parameters, mol)
                    .expect("cn")
                    .values[target]
            },
            5.0e-6,
        );

        // q-vSZP MCTC-erf basis CN (the production periodic basis CN).
        let mut hessian = Matrix::zeros(3 * nat, 3 * nat);
        qvszp_mctc_erf_coordination_atom_hessian(&molecule, &parameters, target, &mut hessian)
            .expect("periodic mctc-erf cn hessian");
        check(
            "mctc-erf",
            &hessian,
            &|mol| {
                crate::integrals::qvszp_mctc_erf_coordination_numbers(&parameters, mol)
                    .expect("cn")
                    .values[target]
            },
            5.0e-6,
        );

        // D4 erf CN (SCF-D4 parameters 7.5/40).
        let mut hessian = Matrix::zeros(3 * nat, 3 * nat);
        d4_erf_coordination_atom_hessian(&molecule, &parameters, 7.5, 40.0, target, &mut hessian)
            .expect("periodic d4-erf cn hessian");
        check(
            "d4-erf",
            &hessian,
            &|mol| {
                crate::coordination::d4_erf_coordination_numbers(&parameters, mol, 7.5, 40.0)
                    .expect("cn")
                    .values[target]
            },
            5.0e-6,
        );

        // The filtered logistic basis-CN Hessian must reject cells, mirroring
        // its value function.
        let mut hessian = Matrix::zeros(3 * nat, 3 * nat);
        let err = qvszp_basis_coordination_atom_hessian(
            &molecule,
            &parameters,
            8.0,
            1.0e-6,
            target,
            &mut hessian,
        )
        .expect_err("logistic basis-CN Hessian must reject cells");
        assert!(
            err.to_string().contains("does not support periodic cells"),
            "unexpected rejection message: {err}"
        );
    }
}
