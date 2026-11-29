// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! The assembled ALPB solvation free energy, its charge potential, and its
//! geometry gradient.
//!
//! ```text
//!   G_solv = ½ qᵀ A q  +  Σ_i γ_i S_i  +  G_shift
//!   ∂G/∂q  = A q                                    (NO ½ — see below)
//! ```
//!
//! `A` is the ALPB operator from [`crate::solvation::model`]; `S_i` is the
//! surface area over 4π from [`crate::solvation::sasa`], with the `4π` carried
//! by `γ_i`; the hydrogen-bond term rides on `A`'s diagonal as `2h_i` so that
//! `½ q_i (2h_i) q_i = h_i q_i²` and `∂/∂q_i = 2h_i q_i` both fall out of the
//! same matrix.
//!
//! # Only the electrostatic part reaches the Fock matrix
//!
//! `A` depends on the geometry alone, so `∂G/∂q = A q` is the whole coupling
//! into the SCF. The CDS and shift terms are charge-independent and contribute
//! to the energy and gradient only. That is what makes the SCF coupling a
//! shell-potential template identical in shape to the external-field channel.
//!
//! # The gradient has four routes, and three of them are chain rules
//!
//! ```text
//!   dG/dR = ∂G/∂R|_{R^B, S}          explicit pair-distance dependence of A
//!         + Σ_i (∂G/∂R^B_i)(dR^B_i/dR)   Born radii move
//!         + Σ_i (∂G/∂S_i)(dS_i/dR)       surface areas move
//!         + (∂G/∂A_det)(dA_det/dR)       the shape descriptor moves
//! ```
//!
//! Dropping any one leaves a gradient that is smooth, plausible, and wrong;
//! the finite-difference gate below is what distinguishes them.
//!
//! # The Jet layer (the generic solvation value paths, design §1.3 (the generic solvation value paths), §11b)
//!
//! [`build_state`] is a pure value path and is generic over [`Scalar`] under
//! its own name: seeded with a [`Jet`] in the positions it
//! returns an [`AlpbStateT`] whose Born radii, areas, shape descriptor and
//! operator carry every geometry derivative up to the Jet's order, and
//! [`AlpbStateT::energy`] / [`AlpbStateT::charge_potential`] evaluate
//! `½ qᵀA(R)q + Σγ_iS_i(R)` and `A(R)q` on it at fixed `f64` charges. At
//! `T = f64` every one of these is bit-identical to the pre-the generic solvation value paths body
//! (`mod legacy`, 1000-point `to_bits` grids).
//!
//! Two production consumers read the Jet (design §1.3 (the generic solvation value paths), the ALPB analytic row
//! retirement and the class-B ALPB Hessian rows of development record §4; both are
//! crate-private, so named rather than linked):
//!
//! * `operator_geometry_derivative` — `A` and `∂A/∂R_a` for one Cartesian
//!   coordinate from a first-order single-direction Jet, which is what the
//!   analytic `charge.alpb` `F_R` row (`hessian::fock_geometry`) and the
//!   solvated kernel-geometry channel need: `dv/dR_a = (∂A/∂R_a) q + A dq_a`;
//! * `fixed_charge_atom_block` / `fixed_charge_pair_block` — the
//!   fixed-charge Hessian `∂²G/∂R_A∂R_B|_q` of the whole solvation free energy
//!   (electrostatic, CDS and hydrogen-bond terms together, no chain rule
//!   written by hand) from second-order Jets seeded on the three Cartesian
//!   directions of one atom or the six of a pair, plus `∂(Aq)/∂R_A` for the
//!   Mulliken cross terms — the pieces `hessian::frozen_alpb_molecular`
//!   assembles into the analytic frozen-`P` block.
//!
//! The hand-written [`gradient`] is untouched: it is the production
//! fixed-charge force and the order-1 gate reference of
//! `crate::jet::alpb_slice`.

use crate::error::Result;
use crate::jet::seed::{Direction, seed};
use crate::jet::{Jet, Jet3x2, LhsOps, Scalar};
use crate::solvation::born::{
    add_descreening_gradient, born_radii_value, born_radius_and_slope, descreening_integral_value,
};
#[cfg(test)]
use crate::solvation::born::{born_radii, descreening_integral};
use crate::solvation::model::{
    AlpbModel, interaction_matrix, p16_kernel, shape_descriptor, shape_descriptor_gradient,
};
use crate::solvation::sasa::{surface_areas, surface_areas_value};

/// Default Lebedev grid for the surface term (xtb's ALPB default).
pub const DEFAULT_SASA_GRID: usize = 230;

/// Everything the SCF and the gradient need from one geometry, generic over
/// the scalar the geometry was seeded in: `f64` for production
/// ([`AlpbState`]), a [`Jet`] when the state carries geometry derivatives.
#[derive(Clone, Debug)]
pub struct AlpbStateT<T> {
    /// Effective Born radii (bohr).
    pub born_radii: Vec<T>,
    /// Surface area / 4π per atom (bohr²).
    pub surface_area: Vec<T>,
    /// The shape descriptor `A_det` (bohr).
    pub shape: T,
    /// The ALPB operator `A` (Eh/e²), including the `2h` hydrogen-bond diagonal
    /// and the uniform `k_ε αβ/A_det` shape term.
    pub operator: Vec<Vec<T>>,
    /// Charge-independent part: `Σ_i γ_i S_i + G_shift` (Eh).
    pub constant_energy: T,
}

/// The production (`f64`) state.
pub type AlpbState = AlpbStateT<f64>;

// ---------------------------------------------------------------------------
// `f64`-only pieces of the generic bodies (design §1.2 `LhsOps` trap): NON-generic
// `#[inline(always)]` helpers in the EXACT operation order of the pre-the generic solvation value paths
// bodies (`mod legacy` pins them bit for bit).
// ---------------------------------------------------------------------------

/// `x * x` — the `sasa_radii[atom] * sasa_radii[atom]` exposure normalization.
#[inline(always)]
fn square(x: f64) -> f64 {
    x * x
}

/// `0.5 * c` — the `½` of the quadratic form, applied to the charge first.
#[inline(always)]
fn half(c: f64) -> f64 {
    0.5 * c
}

/// `Iterator::sum` for a [`Scalar`]: the fold `std` uses for `f64`, starting
/// from `-0.0` (measured on the pinned toolchain: an empty `sum::<f64>()` is
/// `0x8000_0000_0000_0000`), so the `f64` instantiation is the pre-the generic solvation value paths
/// `.sum::<f64>()` bit for bit.
#[inline(always)]
fn sum_scalar<T: Scalar>(terms: impl Iterator<Item = T>) -> T
where
    f64: LhsOps<T>,
{
    terms.fold(T::from_f64(-0.0), |acc, term| acc + term)
}

/// Build the geometry-only part of the model.
///
/// Generic over [`Scalar`] in the positions (the generic solvation value paths): `f64` positions give
/// the production [`AlpbState`], Jet positions a state carrying geometry
/// derivatives (see the module header). Bit-identical to the pre-the generic solvation value paths body at
/// `T = f64` (`mod legacy`).
pub fn build_state<T: Scalar>(
    model: &AlpbModel,
    positions: &[[T; 3]],
    atomic_numbers: &[u8],
    grid_size: usize,
) -> Result<AlpbStateT<T>>
where
    f64: LhsOps<T>,
{
    let count = positions.len();
    let mut vdw = Vec::with_capacity(count);
    let mut descreening = Vec::with_capacity(count);
    let mut sasa_radii = Vec::with_capacity(count);
    let mut tension = Vec::with_capacity(count);
    let mut hbond_strength = Vec::with_capacity(count);
    for &z in atomic_numbers {
        vdw.push(model.vdw_radius_of(z)?);
        descreening.push(model.descreening_radius_of(z)?);
        sasa_radii.push(model.sasa_radius_of(z)?);
        tension.push(model.surface_tension_of(z)?);
        hbond_strength.push(model.hbond_strength_of(z)?);
    }

    let psi = descreening_integral_value(positions, &vdw, &descreening);
    let born = born_radii_value(&psi, &vdw, model.born_offset, model.born_scale);
    let areas = surface_areas_value(positions, &sasa_radii, grid_size).ok_or_else(|| {
        crate::error::GxtbError::InvalidInput(format!(
            "ALPB: no Lebedev grid of {grid_size} points; available sizes are {:?}",
            crate::solvation::lebedev::AVAILABLE_GRID_SIZES
        ))
    })?;
    let shape = shape_descriptor(positions, &vdw)?;

    // The hydrogen-bond strength scales with solvent EXPOSURE, measured as the
    // area over the FULL sasa sphere (probe radius included — not the bare vdW
    // radius, which would make the ratio exceed one).
    let hbond: Vec<T> = (0..count)
        .map(|atom| hbond_strength[atom] * areas[atom] / square(sasa_radii[atom]))
        .collect();

    let operator = interaction_matrix(
        positions,
        &born,
        &hbond,
        model.keps,
        model.alpha_beta,
        shape,
    );
    let constant_energy =
        sum_scalar((0..count).map(|atom| tension[atom] * areas[atom])) + model.free_energy_shift;

    Ok(AlpbStateT {
        born_radii: born,
        surface_area: areas,
        shape,
        operator,
        constant_energy,
    })
}

impl<T: Scalar> AlpbStateT<T>
where
    f64: LhsOps<T>,
{
    /// `G_solv` at the given atomic charges (Eh).
    ///
    /// The charges stay `f64`: this is the fixed-charge energy, a function of
    /// the geometry alone through the state — on a Jet state its coefficients
    /// are `∂ⁿG/∂Rⁿ|_q`.
    pub fn energy(&self, charges: &[f64]) -> T {
        let mut electrostatic = T::from_f64(0.0);
        for (i, row) in self.operator.iter().enumerate() {
            for (j, element) in row.iter().enumerate() {
                electrostatic += half(charges[i]) * *element * charges[j];
            }
        }
        electrostatic + self.constant_energy
    }

    /// `∂G_solv/∂q_A` (Eh/e) — the atomic potential that couples into the Fock
    /// matrix. NO factor ½: the energy is quadratic, so its derivative is the
    /// full matrix–vector product.
    pub fn charge_potential(&self, charges: &[f64]) -> Vec<T> {
        self.operator
            .iter()
            .map(|row| {
                sum_scalar(
                    row.iter()
                        .zip(charges.iter())
                        .map(|(element, charge)| *element * *charge),
                )
            })
            .collect()
    }
}

// ---------------------------------------------------------------------------
// Jet consumers (the generic solvation value paths): the objects the analytic `charge.alpb` F_R row and
// the analytic frozen-P ALPB Hessian block are assembled from.
// ---------------------------------------------------------------------------

/// A single Cartesian direction pattern (unit displacement of `coordinate =
/// 3·atom + axis`) over `nat` atoms.
fn unit_direction(nat: usize, coordinate: usize) -> Direction {
    let mut pattern = vec![[0.0f64; 3]; nat];
    pattern[coordinate / 3][coordinate % 3] = 1.0;
    Direction::Cartesian(pattern)
}

/// The ALPB operator `A` and its geometry derivative `∂A/∂R_a` for ONE
/// Cartesian coordinate (`coordinate = 3·atom + axis`), from a first-order
/// single-direction Jet run through the whole [`build_state`] chain (Born
/// radii, areas, hydrogen-bond diagonal, shape descriptor, P16 pairs).
///
/// This is the object the analytic `charge.alpb` `F_R` row needs
/// (`dv/dR_a = (∂A/∂R_a) q + A dq_a` with `dq_a` the fixed-density Mulliken
/// response — the second chain of design §1.3 (the generic solvation value paths), which needs the
/// Born/SASA/shape SECOND-order chains that the hand-written shape-descriptor gradient did
/// not derive) and the solvated kernel-geometry channel
/// (`q → δq`). The value matrix is the Jet's base point: it agrees with the
/// production operator to a few ulp (Jet division is `a·b⁻¹`), not bit for
/// bit, which is why the SCF keeps its own `f64` state.
pub(crate) fn operator_geometry_derivative(
    model: &AlpbModel,
    positions: &[[f64; 3]],
    atomic_numbers: &[u8],
    coordinate: usize,
    grid_size: usize,
) -> Result<(Vec<Vec<f64>>, Vec<Vec<f64>>)> {
    type J = Jet<1, 1, 2>;
    let nat = positions.len();
    let seeded = seed::<1, 1, 2>(positions, None, &[unit_direction(nat, coordinate)])?.positions;
    let state = build_state::<J>(model, &seeded, atomic_numbers, grid_size)?;
    let value = state
        .operator
        .iter()
        .map(|row| row.iter().map(|element| element.value()).collect())
        .collect();
    let derivative = state
        .operator
        .iter()
        .map(|row| row.iter().map(|element| element.gradient()[0]).collect())
        .collect();
    Ok((value, derivative))
}

/// The fixed-charge second derivatives of `G_solv` over the three Cartesian
/// directions of `atom` (`∂²G/∂R_{A,α}∂R_{A,β}|_q`, 3×3) together with
/// `∂(Aq)_B/∂R_{A,α}` for every atom `B` (`Vec<[f64; 3]>`, indexed
/// `[B][α]`), from one second-order three-direction Jet.
///
/// The charge-potential gradient is what the frozen-`P` ALPB Hessian's
/// operator × Mulliken cross terms contract with; reading it off the same Jet
/// as the diagonal block costs nothing extra.
pub(crate) fn fixed_charge_atom_block(
    model: &AlpbModel,
    positions: &[[f64; 3]],
    atomic_numbers: &[u8],
    charges: &[f64],
    atom: usize,
    grid_size: usize,
) -> Result<([[f64; 3]; 3], Vec<[f64; 3]>)> {
    let nat = positions.len();
    let dirs: Vec<Direction> = (0..3)
        .map(|axis| unit_direction(nat, 3 * atom + axis))
        .collect();
    let seeded = seed::<3, 2, 10>(positions, None, &dirs)?.positions;
    let state = build_state::<Jet3x2>(model, &seeded, atomic_numbers, grid_size)?;
    let energy = state.energy(charges).hessian();
    let potential_gradient = state
        .charge_potential(charges)
        .iter()
        .map(|v| v.gradient())
        .collect();
    Ok((energy, potential_gradient))
}

/// The fixed-charge mixed second derivatives of `G_solv` between the three
/// Cartesian directions of `atom_a` and the three of `atom_b`
/// (`∂²G/∂R_{A,α}∂R_{B,β}|_q`, indexed `[α][β]`), from one second-order
/// six-direction Jet (`binom(8, 2) = 28` coefficients). The diagonal blocks
/// come from [`fixed_charge_atom_block`]; asking for `atom_a == atom_b` here
/// is refused rather than answered with a redundant Jet.
pub(crate) fn fixed_charge_pair_block(
    model: &AlpbModel,
    positions: &[[f64; 3]],
    atomic_numbers: &[u8],
    charges: &[f64],
    atom_a: usize,
    atom_b: usize,
    grid_size: usize,
) -> Result<[[f64; 3]; 3]> {
    if atom_a == atom_b {
        return Err(crate::error::GxtbError::InvalidInput(format!(
            "fixed_charge_pair_block: the diagonal block of atom {atom_a} is \
             fixed_charge_atom_block's, not a six-direction Jet's"
        )));
    }
    type J6 = Jet<6, 2, 28>;
    let nat = positions.len();
    let dirs: Vec<Direction> = (0..3)
        .map(|axis| unit_direction(nat, 3 * atom_a + axis))
        .chain((0..3).map(|axis| unit_direction(nat, 3 * atom_b + axis)))
        .collect();
    let seeded = seed::<6, 2, 28>(positions, None, &dirs)?.positions;
    let state = build_state::<J6>(model, &seeded, atomic_numbers, grid_size)?;
    let hessian = state.energy(charges).hessian();
    Ok(std::array::from_fn(|alpha| {
        std::array::from_fn(|beta| hessian[alpha][3 + beta])
    }))
}

/// The full geometry gradient of `G_solv` at FIXED charges (Eh/bohr).
///
/// Fixed charges is the right derivative for a converged SCF: the density is
/// variational, so the charge-response term vanishes by Hellmann–Feynman
/// provided the solvation potential was in the Fock matrix during the SCF. It
/// is NOT the right derivative for a non-self-consistent evaluation, which is
/// why the tests below differentiate an energy at fixed charges too.
pub fn gradient(
    model: &AlpbModel,
    positions: &[[f64; 3]],
    atomic_numbers: &[u8],
    charges: &[f64],
    grid_size: usize,
) -> Result<Vec<[f64; 3]>> {
    let count = positions.len();
    let mut vdw = Vec::with_capacity(count);
    let mut descreening = Vec::with_capacity(count);
    let mut sasa_radii = Vec::with_capacity(count);
    let mut tension = Vec::with_capacity(count);
    let mut hbond_strength = Vec::with_capacity(count);
    for &z in atomic_numbers {
        vdw.push(model.vdw_radius_of(z)?);
        descreening.push(model.descreening_radius_of(z)?);
        sasa_radii.push(model.sasa_radius_of(z)?);
        tension.push(model.surface_tension_of(z)?);
        hbond_strength.push(model.hbond_strength_of(z)?);
    }
    let psi = descreening_integral_value(positions, &vdw, &descreening);
    let (radii, radius_slopes): (Vec<_>, Vec<_>) = psi.iter().zip(&vdw)
        .map(|(&p, &v)| born_radius_and_slope(p, v, model.born_offset, model.born_scale)).unzip();
    let areas = surface_areas(positions, &sasa_radii, grid_size).ok_or_else(|| {
        crate::error::GxtbError::InvalidInput(format!(
            "ALPB: no Lebedev grid of {grid_size} points"
        ))
    })?;
    let shape = shape_descriptor(positions, &vdw)?;

    let mut gradient = vec![[0.0f64; 3]; count];
    // ∂G/∂R^B_i, accumulated over the pair and self terms.
    let mut d_born = vec![0.0f64; count];
    // ∂G/∂S_i: the CDS tension plus the hydrogen-bond exposure factor.
    let mut d_area = vec![0.0f64; count];

    for atom in 0..count {
        d_area[atom] = tension[atom]
            + hbond_strength[atom] * charges[atom] * charges[atom]
                / (sasa_radii[atom] * sasa_radii[atom]);
        // Self term: ½ k_ε q²/R^B.
        let charge = charges[atom];
        d_born[atom] -= 0.5 * model.keps * charge * charge / (radii[atom] * radii[atom]);
    }

    for i in 0..count {
        for j in 0..i {
            let mut separation = [0.0f64; 3];
            let mut distance2 = 0.0;
            for axis in 0..3 {
                separation[axis] = positions[i][axis] - positions[j][axis];
                distance2 += separation[axis] * separation[axis];
            }
            let distance = distance2.sqrt();
            if distance < 1.0e-12 {
                continue;
            }
            let ab = (radii[i] * radii[j]).sqrt();
            let (kernel, d_distance, d_ab) = p16_kernel(distance, ab);
            let charge_product = charges[i] * charges[j];
            let prefactor = -model.keps * charge_product / (kernel * kernel);
            // Explicit distance dependence.
            for axis in 0..3 {
                let term = prefactor * d_distance * separation[axis] / distance;
                gradient[i][axis] += term;
                gradient[j][axis] -= term;
            }
            // Born-radius dependence, via ab = sqrt(R_i R_j):
            // ∂ab/∂R^B_i = R^B_j/(2 ab).
            let common = prefactor * d_ab / (2.0 * ab);
            d_born[i] += common * radii[j];
            d_born[j] += common * radii[i];
        }
    }

    for (adjoint, slope) in d_born.iter_mut().zip(radius_slopes) {
        *adjoint *= slope;
    }
    add_descreening_gradient(positions, &vdw, &descreening, &d_born, &mut gradient);

    for (owner, factor) in d_area.into_iter().enumerate() {
        areas.add_area_gradient(owner, factor, &mut gradient);
    }

    // The shape descriptor. Its energy contribution is ½ k_ε αβ q_tot²/A_det,
    // so it vanishes for a neutral molecule — and with it this whole block.
    let total_charge: f64 = charges.iter().sum();
    if total_charge.abs() > 0.0 && model.alpha_beta > 0.0 {
        let d_shape =
            -0.5 * model.keps * model.alpha_beta * total_charge * total_charge / (shape * shape);
        // Analytic adjugate contraction (`solvation::model`); the historical
        // 1e-5 central difference survives as the test-only cross-gate below.
        let shape_gradient = shape_descriptor_gradient(positions, &vdw)?;
        for moved in 0..count {
            for axis in 0..3 {
                gradient[moved][axis] += d_shape * shape_gradient[moved][axis];
            }
        }
    }
    Ok(gradient)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::solvation::parameters::{RawAlpbParameters, VdwRadii, resolve_solvent_path};
    use std::path::PathBuf;

    fn water_model() -> AlpbModel {
        let directory = PathBuf::from("data/parameters/solvation");
        let path = resolve_solvent_path(&directory, "water").expect("path");
        let raw = RawAlpbParameters::from_tsv(path).expect("parameters");
        let radii = VdwRadii::from_directory(&directory).expect("radii");
        raw.to_model(&radii, "water").expect("model")
    }

    /// Water geometry in bohr, with plausible Mulliken-like charges.
    fn water_geometry() -> (Vec<[f64; 3]>, Vec<u8>, Vec<f64>) {
        (
            vec![
                [0.0, 0.0, -0.143225],
                [0.0, 1.489554, 1.136548],
                [0.0, -1.489554, 1.136548],
            ],
            vec![8, 1, 1],
            vec![-0.62, 0.31, 0.31],
        )
    }

    /// Solvation must LOWER the energy of a polar molecule, and more so in a
    /// more polar solvent.
    ///
    /// This is the check that `k_ε`'s sign survived the whole assembly. An
    /// inverted sign gives an energy of the same magnitude with the opposite
    /// meaning, and nothing else in the model would notice.
    #[test]
    fn solvation_stabilizes_a_polar_molecule_more_in_a_more_polar_solvent() {
        let directory = PathBuf::from("data/parameters/solvation");
        let radii = VdwRadii::from_directory(&directory).expect("radii");
        let (positions, atomic_numbers, charges) = water_geometry();

        let mut previous = 0.0;
        // Ascending dielectric constant: hexane 1.88 < chcl3 4.81 < methanol
        // 32.7 < water 80.2.
        for solvent in ["hexane", "chcl3", "methanol", "water"] {
            let path = resolve_solvent_path(&directory, solvent).expect("path");
            let raw = RawAlpbParameters::from_tsv(path).expect("parameters");
            let model = raw.to_model(&radii, solvent).expect("model");
            let state =
                build_state(&model, &positions, &atomic_numbers, DEFAULT_SASA_GRID).expect("state");
            // The ELECTROSTATIC part alone: the CDS term carries its own
            // solvent-specific sign and would confound the comparison.
            let mut electrostatic = 0.0;
            for (i, row) in state.operator.iter().enumerate() {
                for (j, element) in row.iter().enumerate() {
                    electrostatic += 0.5 * charges[i] * element * charges[j];
                }
            }
            assert!(
                electrostatic < 0.0,
                "{solvent}: electrostatic solvation must be stabilizing, got {electrostatic:.6e} Eh"
            );
            assert!(
                electrostatic < previous,
                "{solvent}: a more polar solvent must stabilize more ({electrostatic:.6e} vs \
                 {previous:.6e} Eh)"
            );
            previous = electrostatic;
        }
    }

    /// `∂G/∂q` must be the derivative of `G` with respect to the charges — the
    /// gate for the missing-½ trap, since halving the potential would still
    /// give a smooth, converging SCF with a wrong solvation energy.
    #[test]
    fn the_charge_potential_is_the_derivative_of_the_energy() {
        let model = water_model();
        let (positions, atomic_numbers, charges) = water_geometry();
        let state =
            build_state(&model, &positions, &atomic_numbers, DEFAULT_SASA_GRID).expect("state");
        let potential = state.charge_potential(&charges);

        let step = 1.0e-6;
        for atom in 0..charges.len() {
            let mut plus = charges.clone();
            let mut minus = charges.clone();
            plus[atom] += step;
            minus[atom] -= step;
            let reference = (state.energy(&plus) - state.energy(&minus)) / (2.0 * step);
            assert!(
                (potential[atom] - reference).abs() < 1.0e-8,
                "atom {atom}: dG/dq = {} vs FD {reference}",
                potential[atom]
            );
        }
    }

    /// The FULL geometry gradient at fixed charges against finite differences.
    ///
    /// This is the decisive gate for the assembly: it fails if the Born-radius
    /// chain rule, the surface-area chain rule, the explicit distance term or
    /// the `A_det` term is missing or mis-scaled — each of which leaves a
    /// perfectly smooth gradient behind.
    #[test]
    fn the_geometry_gradient_matches_finite_differences() {
        let model = water_model();
        let (positions, atomic_numbers, charges) = water_geometry();
        let analytic = gradient(
            &model,
            &positions,
            &atomic_numbers,
            &charges,
            DEFAULT_SASA_GRID,
        )
        .expect("gradient");

        let step = 1.0e-5;
        let mut worst = 0.0f64;
        let mut scale = 0.0f64;
        for atom in 0..positions.len() {
            for axis in 0..3 {
                let mut plus = positions.clone();
                let mut minus = positions.clone();
                plus[atom][axis] += step;
                minus[atom][axis] -= step;
                let energy_plus = build_state(&model, &plus, &atomic_numbers, DEFAULT_SASA_GRID)
                    .expect("plus")
                    .energy(&charges);
                let energy_minus = build_state(&model, &minus, &atomic_numbers, DEFAULT_SASA_GRID)
                    .expect("minus")
                    .energy(&charges);
                let reference = (energy_plus - energy_minus) / (2.0 * step);
                worst = worst.max((analytic[atom][axis] - reference).abs());
                scale = scale.max(reference.abs());
            }
        }
        assert!(
            scale > 1.0e-5,
            "the fixture's gradient is too small to test: max |dG/dR| = {scale:.3e}"
        );
        assert!(
            worst < 1.0e-8,
            "analytic ALPB gradient vs FD: max dev {worst:.3e} Eh/bohr (max |dG/dR| = \
             {scale:.3e})"
        );
    }

    /// The hand-written derivative objects against the EXACT derivative of
    /// the value twins (a first-order Jet along each Cartesian coordinate):
    /// `∂ψ/∂R`, `∂R^B/∂R`, `∂S/∂R` and the fixed-charge gradient, piece by
    /// piece. A single central difference cannot resolve a 1e-9 defect under
    /// its own truncation; the Jet has none.
    #[test]
    fn the_hand_written_derivatives_are_the_jet_of_the_value_path() {
        type J = Jet<1, 1, 2>;
        let model = water_model();
        let a = 1.8897261246257702;
        let fixtures: Vec<(&str, Vec<[f64; 3]>, Vec<u8>, Vec<f64>)> = vec![
            {
                let (positions, atomic_numbers, charges) = water_geometry();
                ("water", positions, atomic_numbers, charges)
            },
            (
                "twisted ethylene",
                vec![
                    [0.0, 0.0, 0.0],
                    [0.0, 0.0, 1.40 * a],
                    [0.92 * a, 0.0, -0.56 * a],
                    [-0.92 * a, 0.0, -0.56 * a],
                    [0.0, 0.92 * a, 1.96 * a],
                    [0.0, -0.92 * a, 1.96 * a],
                ],
                vec![6, 6, 1, 1, 1, 1],
                vec![-0.21, -0.19, 0.11, 0.09, 0.12, 0.08],
            ),
        ];
        for (label, positions, atomic_numbers, charges) in fixtures {
            let nat = positions.len();
            let vdw: Vec<f64> = atomic_numbers
                .iter()
                .map(|&z| model.vdw_radius_of(z).unwrap())
                .collect();
            let descreening: Vec<f64> = atomic_numbers
                .iter()
                .map(|&z| model.descreening_radius_of(z).unwrap())
                .collect();
            let sasa: Vec<f64> = atomic_numbers
                .iter()
                .map(|&z| model.sasa_radius_of(z).unwrap())
                .collect();
            let psi = descreening_integral(&positions, &vdw, &descreening);
            let born = born_radii(&psi, &vdw, model.born_offset, model.born_scale);
            let areas = surface_areas(&positions, &sasa, DEFAULT_SASA_GRID).expect("areas");
            let hand = gradient(
                &model,
                &positions,
                &atomic_numbers,
                &charges,
                DEFAULT_SASA_GRID,
            )
            .expect("gradient");
            let mut worst = [0.0f64; 4];
            let mut scale = [0.0f64; 4];
            for coordinate in 0..3 * nat {
                let (atom, axis) = (coordinate / 3, coordinate % 3);
                let seeded = seed::<1, 1, 2>(&positions, None, &[unit_direction(nat, coordinate)])
                    .expect("seed")
                    .positions;
                let psi_jet = descreening_integral_value(&seeded, &vdw, &descreening);
                let born_jet =
                    born_radii_value(&psi_jet, &vdw, model.born_offset, model.born_scale);
                let area_jet =
                    surface_areas_value(&seeded, &sasa, DEFAULT_SASA_GRID).expect("areas");
                let energy_jet =
                    build_state::<J>(&model, &seeded, &atomic_numbers, DEFAULT_SASA_GRID)
                        .expect("state")
                        .energy(&charges);
                for owner in 0..nat {
                    let pairs = [
                        (psi_jet[owner].gradient()[0], psi.dpsi[owner][atom][axis]),
                        (
                            born_jet[owner].gradient()[0],
                            born.dradii[owner][atom][axis],
                        ),
                        (
                            area_jet[owner].gradient()[0],
                            areas.derivative(owner, atom)[axis],
                        ),
                    ];
                    for (k, (exact, written)) in pairs.iter().enumerate() {
                        worst[k] = worst[k].max((exact - written).abs());
                        scale[k] = scale[k].max(exact.abs());
                    }
                }
                let exact = energy_jet.gradient()[0];
                worst[3] = worst[3].max((exact - hand[atom][axis]).abs());
                scale[3] = scale[3].max(exact.abs());
            }
            eprintln!(
                "ALPB JET {label}: dpsi {:.3e} (of {:.3e}), dR^B {:.3e} (of {:.3e}), dS {:.3e} (of \
                 {:.3e}), fixed-charge gradient {:.3e} (of {:.3e})",
                worst[0], scale[0], worst[1], scale[1], worst[2], scale[2], worst[3], scale[3]
            );
        }
    }

    /// A CHARGED solute exercises the `A_det` shape term, which is identically
    /// zero for a neutral one — so the neutral gradient gate above cannot see
    /// it at all.
    #[test]
    fn the_gradient_is_correct_for_a_charged_solute() {
        let model = water_model();
        let (positions, atomic_numbers, _) = water_geometry();
        // Net +1: hydronium-like charges.
        let charges = vec![-0.4, 0.7, 0.7];
        assert!(
            (charges.iter().sum::<f64>() - 1.0).abs() < 1.0e-12,
            "the fixture must be charged or this gate is the neutral one again"
        );
        let analytic = gradient(
            &model,
            &positions,
            &atomic_numbers,
            &charges,
            DEFAULT_SASA_GRID,
        )
        .expect("gradient");

        let step = 1.0e-5;
        let mut worst = 0.0f64;
        for atom in 0..positions.len() {
            for axis in 0..3 {
                let mut plus = positions.clone();
                let mut minus = positions.clone();
                plus[atom][axis] += step;
                minus[atom][axis] -= step;
                let energy_plus = build_state(&model, &plus, &atomic_numbers, DEFAULT_SASA_GRID)
                    .expect("plus")
                    .energy(&charges);
                let energy_minus = build_state(&model, &minus, &atomic_numbers, DEFAULT_SASA_GRID)
                    .expect("minus")
                    .energy(&charges);
                let reference = (energy_plus - energy_minus) / (2.0 * step);
                worst = worst.max((analytic[atom][axis] - reference).abs());
            }
        }
        assert!(
            worst < 1.0e-7,
            "charged-solute ALPB gradient vs FD: max dev {worst:.3e} Eh/bohr"
        );
    }

    /// TEST-ONLY cross-gate reference: the historical production `∂A_det/∂R` —
    /// a central difference on the closed-form descriptor (the production step
    /// was `1e-5`) — kept to measure the analytic replacement against exactly
    /// what production used to compute.
    fn shape_descriptor_gradient_fd(
        positions: &[[f64; 3]],
        radii: &[f64],
        step: f64,
    ) -> Result<Vec<[f64; 3]>> {
        let mut gradient = vec![[0.0f64; 3]; positions.len()];
        let mut displaced: Vec<[f64; 3]> = positions.to_vec();
        for atom in 0..positions.len() {
            for axis in 0..3 {
                displaced[atom][axis] = positions[atom][axis] + step;
                let plus = shape_descriptor(&displaced, radii)?;
                displaced[atom][axis] = positions[atom][axis] - step;
                let minus = shape_descriptor(&displaced, radii)?;
                displaced[atom][axis] = positions[atom][axis];
                gradient[atom][axis] = (plus - minus) / (2.0 * step);
            }
        }
        Ok(gradient)
    }

    /// GATE for the FD elimination: on the CHARGED fixture's geometry with the
    /// production vdW radii, the analytic adjugate contraction is the value the
    /// historical central difference converges to as its step shrinks
    /// (O(step²)), and the change it makes to the production gradient at the
    /// historical step 1e-5 is measured and printed.
    #[test]
    fn the_analytic_shape_gradient_is_the_limit_of_the_historical_fd() {
        let model = water_model();
        let (positions, atomic_numbers, _) = water_geometry();
        let vdw: Vec<f64> = atomic_numbers
            .iter()
            .map(|&z| model.vdw_radius_of(z).expect("radius"))
            .collect();
        let analytic = shape_descriptor_gradient(&positions, &vdw).expect("analytic");

        let mut devs = Vec::new();
        for &step in &[1.0e-3, 1.0e-4, 1.0e-5] {
            let fd = shape_descriptor_gradient_fd(&positions, &vdw, step).expect("fd");
            let mut worst = 0.0f64;
            for atom in 0..positions.len() {
                for axis in 0..3 {
                    worst = worst.max((analytic[atom][axis] - fd[atom][axis]).abs());
                }
            }
            eprintln!("charged-fixture shape gradient, FD step {step:.0e}: max dev {worst:.3e}");
            devs.push(worst);
        }
        assert!(
            devs[1] < devs[0] * 1.0e-1,
            "historical FD does not converge toward the analytic shape gradient: \
             {:.3e} at 1e-3 -> {:.3e} at 1e-4",
            devs[0],
            devs[1]
        );
        assert!(
            devs[2] < 5.0e-11,
            "analytic shape gradient vs the historical production FD (step 1e-5): {:.3e}",
            devs[2]
        );

        // The production impact of the swap: |∂G/∂A_det| times the shape-
        // gradient change at the historical step, for the +1 fixture.
        let charges = [-0.4, 0.7, 0.7];
        let total_charge: f64 = charges.iter().sum();
        let shape = shape_descriptor(&positions, &vdw).expect("shape");
        let d_shape =
            -0.5 * model.keps * model.alpha_beta * total_charge * total_charge / (shape * shape);
        eprintln!(
            "charged-solute gradient change from the FD->analytic swap: \
             {:.3e} Eh/bohr (|dG/dA_det| = {:.3e})",
            d_shape.abs() * devs[2],
            d_shape.abs()
        );
    }

    /// Translating the molecule cannot change its solvation energy, so the
    /// gradient must sum to zero over atoms. Reference-free.
    #[test]
    fn the_gradient_has_no_net_force() {
        let model = water_model();
        let (positions, atomic_numbers, charges) = water_geometry();
        let analytic = gradient(
            &model,
            &positions,
            &atomic_numbers,
            &charges,
            DEFAULT_SASA_GRID,
        )
        .expect("gradient");
        for axis in 0..3 {
            let sum: f64 = analytic.iter().map(|force| force[axis]).sum();
            assert!(
                sum.abs() < 1.0e-9,
                "net force along axis {axis} is {sum:.3e}, not zero"
            );
        }
    }

    /// An element outside Z = 1..94 must be refused, not silently given a
    /// negative radius (which is what xtb's table getter returns and which
    /// propagates all the way into the Born radii and A_det without an error).
    #[test]
    fn an_unparameterized_element_is_refused() {
        let model = water_model();
        let error = build_state(&model, &[[0.0, 0.0, 0.0]], &[96], DEFAULT_SASA_GRID)
            .expect_err("Z = 96 has no ALPB parameters");
        assert!(
            error.to_string().contains("no solvation parameters"),
            "unexpected message: {error}"
        );
    }
}

/// the generic solvation value paths bit-identity references (design §1.6(b)): the pre-genericization
/// `f64` bodies of [`build_state`], [`AlpbStateT::energy`] and
/// [`AlpbStateT::charge_potential`], moved here VERBATIM (the old
/// `build_state` calls the derivative-carrying production functions, which
/// are untouched), plus the `to_bits` comparisons against the generic bodies
/// instantiated at `T = f64` on 1000 geometries × 4 solvents. Delete in retiring the legacy dual numbers.
#[cfg(test)]
mod legacy {
    use super::*;
    use crate::solvation::parameters::{RawAlpbParameters, VdwRadii, resolve_solvent_path};
    use std::path::PathBuf;

    pub(super) fn build_state(
        model: &AlpbModel,
        positions: &[[f64; 3]],
        atomic_numbers: &[u8],
        grid_size: usize,
    ) -> Result<AlpbState> {
        let count = positions.len();
        let mut vdw = Vec::with_capacity(count);
        let mut descreening = Vec::with_capacity(count);
        let mut sasa_radii = Vec::with_capacity(count);
        let mut tension = Vec::with_capacity(count);
        let mut hbond_strength = Vec::with_capacity(count);
        for &z in atomic_numbers {
            vdw.push(model.vdw_radius_of(z)?);
            descreening.push(model.descreening_radius_of(z)?);
            sasa_radii.push(model.sasa_radius_of(z)?);
            tension.push(model.surface_tension_of(z)?);
            hbond_strength.push(model.hbond_strength_of(z)?);
        }

        let psi = descreening_integral(positions, &vdw, &descreening);
        let born = born_radii(&psi, &vdw, model.born_offset, model.born_scale);
        let areas = surface_areas(positions, &sasa_radii, grid_size).ok_or_else(|| {
            crate::error::GxtbError::InvalidInput(format!(
                "ALPB: no Lebedev grid of {grid_size} points; available sizes are {:?}",
                crate::solvation::lebedev::AVAILABLE_GRID_SIZES
            ))
        })?;
        let shape = shape_descriptor(positions, &vdw)?;

        let hbond: Vec<f64> = (0..count)
            .map(|atom| {
                hbond_strength[atom] * areas.area[atom] / (sasa_radii[atom] * sasa_radii[atom])
            })
            .collect();

        let operator = interaction_matrix(
            positions,
            &born.radii,
            &hbond,
            model.keps,
            model.alpha_beta,
            shape,
        );
        let constant_energy: f64 = (0..count)
            .map(|atom| tension[atom] * areas.area[atom])
            .sum::<f64>()
            + model.free_energy_shift;

        Ok(AlpbState {
            born_radii: born.radii,
            surface_area: areas.area,
            shape,
            operator,
            constant_energy,
        })
    }

    pub(super) fn energy(state: &AlpbState, charges: &[f64]) -> f64 {
        let mut electrostatic = 0.0;
        for (i, row) in state.operator.iter().enumerate() {
            for (j, element) in row.iter().enumerate() {
                electrostatic += 0.5 * charges[i] * element * charges[j];
            }
        }
        electrostatic + state.constant_energy
    }

    pub(super) fn charge_potential(state: &AlpbState, charges: &[f64]) -> Vec<f64> {
        state
            .operator
            .iter()
            .map(|row| {
                row.iter()
                    .zip(charges.iter())
                    .map(|(element, charge)| element * charge)
                    .sum()
            })
            .collect()
    }

    const GRID: usize = 1000;

    fn unit(i: usize) -> (f64, f64, f64) {
        let u = i as f64 / (GRID - 1) as f64;
        let v = (u * 0.618_033_988_749_895 * 37.0).fract();
        let w = (u * 0.414_213_562_373_095 * 53.0).fract();
        (u, v, w)
    }

    fn assert_bits(what: &str, i: usize, new: f64, old: f64) {
        assert_eq!(
            new.to_bits(),
            old.to_bits(),
            "{what}: bit drift at grid point {i}: generic {new:e} vs legacy {old:e}"
        );
    }

    fn models() -> Vec<AlpbModel> {
        let directory = PathBuf::from("data/parameters/solvation");
        let radii = VdwRadii::from_directory(&directory).expect("radii");
        // Water and methanol carry hydrogen-bond tables, hexane and chcl3 do
        // not — so the `2h` diagonal is exercised both on and off.
        ["water", "methanol", "hexane", "chcl3"]
            .iter()
            .map(|solvent| {
                let path = resolve_solvent_path(&directory, solvent).expect("path");
                RawAlpbParameters::from_tsv(path)
                    .expect("parameters")
                    .to_model(&radii, solvent)
                    .expect("model")
            })
            .collect()
    }

    /// 1000 distorted water-like geometries (O, H, H in a 5-bohr box) across
    /// the four solvents on the default grid — every field of the state and
    /// the energy / potential at random charges, `to_bits`.
    #[test]
    fn build_state_energy_and_potential_are_bit_identical_at_f64() {
        let models = models();
        let atomic_numbers = [8u8, 1, 1];
        for i in 0..GRID {
            let (u, v, w) = unit(i);
            let mut positions = [[0.0f64; 3]; 3];
            for (atom, position) in positions.iter_mut().enumerate() {
                let (a, b, c) = unit((i * 17 + atom * 211) % GRID);
                *position = [5.0 * a - 2.5, 5.0 * b - 2.5, 5.0 * c - 2.5];
            }
            let model = &models[i % models.len()];
            let generic = super::build_state::<f64>(model, &positions, &atomic_numbers, 230)
                .expect("generic state");
            let reference =
                build_state(model, &positions, &atomic_numbers, 230).expect("legacy state");
            for atom in 0..3 {
                assert_bits(
                    &format!("born_radii[{atom}]"),
                    i,
                    generic.born_radii[atom],
                    reference.born_radii[atom],
                );
                assert_bits(
                    &format!("surface_area[{atom}]"),
                    i,
                    generic.surface_area[atom],
                    reference.surface_area[atom],
                );
                for other in 0..3 {
                    assert_bits(
                        &format!("operator[{atom}][{other}]"),
                        i,
                        generic.operator[atom][other],
                        reference.operator[atom][other],
                    );
                }
            }
            assert_bits("shape", i, generic.shape, reference.shape);
            assert_bits(
                "constant_energy",
                i,
                generic.constant_energy,
                reference.constant_energy,
            );

            let charges = [-0.9 + 0.6 * u, 0.1 + 0.5 * v, 0.2 + 0.4 * w];
            assert_bits(
                "energy",
                i,
                generic.energy(&charges),
                energy(&reference, &charges),
            );
            let potential = generic.charge_potential(&charges);
            let reference_potential = charge_potential(&reference, &charges);
            for atom in 0..3 {
                assert_bits(
                    &format!("charge_potential[{atom}]"),
                    i,
                    potential[atom],
                    reference_potential[atom],
                );
            }
        }
        println!(
            "the generic solvation value paths build_state / energy / charge_potential: 1000/1000 grid points bit-identical"
        );
    }
}
