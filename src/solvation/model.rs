// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! The ALPB runtime model: unit conversions, the shape descriptor `A_det`, and
//! the P16 interaction operator.
//!
//! # The operator
//!
//! ```text
//!   A_ij = k_ε ( 1/f_ij + αβ/A_det )              i ≠ j
//!   A_ii = k_ε ( 1/R^B_i + αβ/A_det ) + 2 h_i
//!   f_ij = r_ij + ab / (1 + ζ r_ij/(16 ab))^16,   ab = √(R^B_i R^B_j)
//!   αβ   = 0.571412 / ε
//!   k_ε  = (1/ε − 1) / (1 + αβ)
//! ```
//!
//! Three things here are load-bearing and easy to invert:
//!
//! - **`k_ε` is NEGATIVE.** It is `(1/ε − 1)`, not `(1 − 1/ε)`. Every Born term
//!   inherits that sign, so flipping it turns solvation from stabilizing into
//!   destabilizing while leaving every magnitude plausible.
//! - **`ab` is the GEOMETRIC MEAN of the Born radii for P16**, where the older
//!   Still kernel uses their PRODUCT. The two kernels are otherwise similar
//!   enough to invite sharing code that must not be shared.
//! - **The `(1+αβ)⁻¹` ALPB prefactor lives inside `k_ε` and nowhere else.**
//!   Applying it again at the operator is a silent double count.
//!
//! # Energy versus potential
//!
//! `E = ½ qᵀ A q` but `∂E/∂q = A q` — no ½. The hydrogen-bond diagonal is
//! stored as `2h_i` precisely so that both come out right from the same matrix:
//! `½ q_i (2h_i) q_i = h_i q_i²` and `∂/∂q_i = 2 h_i q_i`. Storing `h_i` and
//! remembering a factor 2 at one of the two call sites is the same arithmetic
//! with an extra chance to get it wrong.
//!
//! # Generic value path (the generic solvation value paths, design §1.3)
//! [`shape_descriptor`] and the crate-private `interaction_matrix` are pure
//! value paths and are generic over [`Scalar`] under their own names
//! (`positions: &[[T; 3]]`; an `f64` caller infers `T = f64`), bit-identical
//! to the pre-the generic solvation value paths bodies kept verbatim in `mod legacy` (1000-point `to_bits`
//! grids). The crate-private `p16_kernel` returns the value with its two
//! hand-written derivatives, so its generic form is the value-path twin
//! `p16_kernel_value`, gated against the LIVE
//! `p16_kernel(..).0`. The hand-written `shape_descriptor_gradient`
//! stays the production first derivative and the order-1 gate reference of
//! `crate::jet::alpb_slice`. No kinks: the
//! only value decision is `shape_descriptor`'s typed refusal of a
//! non-positive inertia determinant, taken on the base point.

use crate::error::{GxtbError, Result};
use crate::jet::{LhsOps, Scalar};
use crate::solvation::parameters::{ALPB_MAX_ELEMENT, RawAlpbParameters, VdwRadii};

/// Ångström → bohr (the CODATA-consistent value xtb uses).
pub const ANGSTROM_TO_BOHR: f64 = 1.0 / 0.52917726;
/// kcal/mol → Hartree.
pub const KCAL_TO_HARTREE: f64 = 1.0 / 627.50947428;
/// The ALPB α, a MODEL constant — not the per-solvent `alpha` field, which is
/// read from the records but is zero in all of them and unused by xtb.
pub const ALPB_ALPHA: f64 = 0.571412;
/// P16 kernel exponent parameter and its `/16`.
const ZETA_P16: f64 = 1.028;
const ZETA_P16_OVER_16: f64 = ZETA_P16 / 16.0;
/// The `2/5` of the shape descriptor's sphere inertia, as a `const` so the
/// generic body can form `(2/5)·R²` without an `f64 * f64` product inside the
/// `LhsOps` scope (design §1.2); the pre-the generic solvation value paths body wrote `let two_fifths = 2.0 /
/// 5.0;`, and const evaluation is the same correctly-rounded IEEE division.
const TWO_FIFTHS: f64 = 2.0 / 5.0;

// ---------------------------------------------------------------------------
// `f64`-only pieces of the generic bodies (design §1.2 `LhsOps` trap): NON-generic
// `#[inline(always)]` helpers in the EXACT operation order of the pre-the generic solvation value paths
// bodies (`mod legacy` pins them bit for bit).
// ---------------------------------------------------------------------------

/// `two_fifths * radius * radius` — the sphere's own inertia contribution.
#[inline(always)]
fn sphere_inertia(radius: f64) -> f64 {
    TWO_FIFTHS * radius * radius
}

/// `two_fifths * total` — the normalization under the cube root.
#[inline(always)]
fn two_fifths_total(total: f64) -> f64 {
    TWO_FIFTHS * total
}

/// `keps * alpha_beta` — the numerator of the uniform shape term.
#[inline(always)]
fn keps_alpha_beta(keps: f64, alpha_beta: f64) -> f64 {
    keps * alpha_beta
}

/// The runtime model: parameters converted to atomic units, indexed by element.
#[derive(Clone, Debug)]
pub struct AlpbModel {
    pub dielectric_constant: f64,
    /// `k_ε = (1/ε − 1)/(1 + αβ)` — NEGATIVE for any real solvent.
    pub keps: f64,
    /// `αβ = 0.571412/ε`.
    pub alpha_beta: f64,
    pub born_scale: f64,
    /// `soset · 0.1 · aatoau` (bohr). The `0.1` is real: `soset` is stored in
    /// TENTHS of an Ångström. Zero for every shipped ALPB set, but wrong for
    /// GBSA if dropped.
    pub born_offset: f64,
    pub probe_radius: f64,
    /// Constant free-energy shift (Hartree).
    pub free_energy_shift: f64,
    /// D3 vdW radius per element (bohr).
    pub vdw_radius: Vec<f64>,
    /// Descreening factor per element (dimensionless).
    pub descreening: Vec<f64>,
    /// `gamscale · 4π · 1e-5` per element — the CDS surface tension. The `4π`
    /// belongs HERE because the Lebedev weights sum to 1, so the quadrature
    /// returns area/4π. Putting the `4π` in both places is a very plausible bug.
    pub surface_tension: Vec<f64>,
    /// `−tmp² · kcal→Eh` per element, or all-zero when the solvent has no
    /// hydrogen-bond parameterization. Always ≤ 0, i.e. always stabilizing.
    pub hbond_strength: Vec<f64>,
}

impl RawAlpbParameters {
    /// Convert a raw record into the runtime model — the ONE unit boundary,
    /// mirroring xtb's `paramToModel`.
    pub fn to_model(&self, radii: &VdwRadii, source: &str) -> Result<AlpbModel> {
        self.validate(source)?;
        let alpha_beta = ALPB_ALPHA / self.epsv;
        let keps = (1.0 / self.epsv - 1.0) / (1.0 + alpha_beta);
        // The hydrogen-bond table is all-or-nothing: xtb zeroes it entirely
        // unless some element carries a meaningful strength, so a solvent
        // without HB parameters gets no HB term rather than a tiny spurious one.
        let has_hbond = self.hbond.iter().any(|value| value.abs() > 1.0e-3);
        let hbond_strength = self
            .hbond
            .iter()
            .map(|value| {
                if has_hbond {
                    -(value * value) * KCAL_TO_HARTREE
                } else {
                    0.0
                }
            })
            .collect();
        Ok(AlpbModel {
            dielectric_constant: self.epsv,
            keps,
            alpha_beta,
            born_scale: self.born_scale,
            born_offset: self.born_offset * 0.1 * ANGSTROM_TO_BOHR,
            probe_radius: self.probe_radius * ANGSTROM_TO_BOHR,
            free_energy_shift: self.gshift * KCAL_TO_HARTREE,
            vdw_radius: radii
                .angstrom
                .iter()
                .map(|value| value * ANGSTROM_TO_BOHR)
                .collect(),
            descreening: self.descreening.clone(),
            surface_tension: self
                .gamscale
                .iter()
                .map(|value| value * 4.0 * std::f64::consts::PI * 1.0e-5)
                .collect(),
            hbond_strength,
        })
    }
}

impl AlpbModel {
    /// Per-element lookup with a typed refusal outside the parameterized range.
    ///
    /// xtb's radius getter returns `−1.0` for `Z > 94`, which then propagates a
    /// NEGATIVE radius through the Born radii, the SASA spheres and `A_det`
    /// without ever raising an error. Refusing is the only way the user learns
    /// their element is unparameterized.
    fn element_index(&self, atomic_number: u8) -> Result<usize> {
        let index = atomic_number as usize;
        if index == 0 || index > ALPB_MAX_ELEMENT {
            return Err(GxtbError::InvalidInput(format!(
                "ALPB is parameterized for Z = 1..{ALPB_MAX_ELEMENT}; element Z = {atomic_number} \
                 has no solvation parameters"
            )));
        }
        Ok(index - 1)
    }

    /// vdW radius (bohr) used for the Born spheres.
    pub fn vdw_radius_of(&self, atomic_number: u8) -> Result<f64> {
        Ok(self.vdw_radius[self.element_index(atomic_number)?])
    }

    /// Descreening radius `ρ = R_vdw · s` (bohr).
    pub fn descreening_radius_of(&self, atomic_number: u8) -> Result<f64> {
        let index = self.element_index(atomic_number)?;
        Ok(self.vdw_radius[index] * self.descreening[index])
    }

    /// SASA sphere radius `R_vdw + R_probe` (bohr).
    pub fn sasa_radius_of(&self, atomic_number: u8) -> Result<f64> {
        Ok(self.vdw_radius[self.element_index(atomic_number)?] + self.probe_radius)
    }

    pub fn surface_tension_of(&self, atomic_number: u8) -> Result<f64> {
        Ok(self.surface_tension[self.element_index(atomic_number)?])
    }

    pub fn hbond_strength_of(&self, atomic_number: u8) -> Result<f64> {
        Ok(self.hbond_strength[self.element_index(atomic_number)?])
    }
}

/// The ALPB shape descriptor `A_det` (bohr).
///
/// An effective radius built from the molecule's `R³`-weighted inertia tensor:
///
/// ```text
///   M     = Σ_a R_a³                      (the "mass" is a volume, not a mass)
///   c     = Σ_a r_a R_a³ / M
///   I     = Σ_a R_a³ [ (|r_a−c|² + (2/5)R_a²) 1 − (r_a−c)⊗(r_a−c) ]
///   A_det = √( det(I)^{1/3} / ((2/5) M) )
/// ```
///
/// `I` is positive definite even for a single atom or a linear molecule,
/// because every sphere adds `+(2/5)R²` to the diagonal — so the cube root is
/// always taken of a positive number. For ONE atom the whole expression
/// collapses to `A_det = R`, which is the cheapest correctness check available
/// and is gated below.
///
/// Generic over [`Scalar`] in the positions (the generic solvation value paths, design §1.3): a Jet
/// seeded in the geometry carries `A_det` to any order. Bit-identical to the
/// pre-the generic solvation value paths body at `T = f64` (`mod legacy`). The determinant test is a typed
/// refusal on the base-point value — a Jet takes the same branch as its value,
/// and nothing downstream differentiates the test.
pub fn shape_descriptor<T: Scalar>(positions: &[[T; 3]], radii: &[f64]) -> Result<T>
where
    f64: LhsOps<T>,
{
    if positions.is_empty() {
        return Err(GxtbError::InvalidInput(
            "ALPB shape descriptor: no atoms".to_string(),
        ));
    }
    let cubes: Vec<f64> = radii.iter().map(|radius| radius.powi(3)).collect();
    let total: f64 = cubes.iter().sum();
    if !(total > 0.0) {
        return Err(GxtbError::InvalidInput(
            "ALPB shape descriptor: total R^3 is not positive".to_string(),
        ));
    }
    let mut center = [T::from_f64(0.0); 3];
    for (position, cube) in positions.iter().zip(cubes.iter()) {
        for axis in 0..3 {
            center[axis] += position[axis] * *cube;
        }
    }
    for value in center.iter_mut() {
        *value /= total;
    }

    let mut inertia = [[T::from_f64(0.0); 3]; 3];
    for ((position, cube), radius) in positions.iter().zip(cubes.iter()).zip(radii.iter()) {
        let mut offset = [T::from_f64(0.0); 3];
        let mut offset2 = T::from_f64(0.0);
        for axis in 0..3 {
            offset[axis] = position[axis] - center[axis];
            offset2 += offset[axis] * offset[axis];
        }
        let diagonal = *cube * (offset2 + sphere_inertia(*radius));
        for row in 0..3 {
            inertia[row][row] += diagonal;
            for column in 0..3 {
                inertia[row][column] -= *cube * offset[row] * offset[column];
            }
        }
    }
    let determinant = inertia[0][0]
        * (inertia[1][1] * inertia[2][2] - inertia[1][2] * inertia[2][1])
        - inertia[0][1] * (inertia[1][0] * inertia[2][2] - inertia[1][2] * inertia[2][0])
        + inertia[0][2] * (inertia[1][0] * inertia[2][1] - inertia[1][1] * inertia[2][0]);
    if !(determinant.value() > 0.0) {
        return Err(GxtbError::InvalidInput(format!(
            "ALPB shape descriptor: inertia determinant {} is not positive",
            determinant.value()
        )));
    }
    Ok((determinant.cbrt() / two_fifths_total(total)).sqrt())
}

/// Analytic `∂A_det/∂R` — the adjugate (cofactor) contraction of the inertia
/// derivative; the closed form that replaces the historical central difference
/// in the charged-solute ALPB gradient.
///
/// With `w_b = R_b³`, `M = Σ_a w_a` and `d_b = r_b − c` the offsets from the
/// `R³`-weighted center of [`shape_descriptor`]:
///
/// ```text
///   ∂I_ij/∂r_bγ  = w_b (2 δ_ij d_bγ − δ_iγ d_bj − δ_jγ d_bi)
///   ∂det/∂r_bγ   = tr(adj(I) ∂I/∂r_bγ) = 2 w_b [ tr(adj I) d_bγ − (adj(I) d_b)_γ ]
///   ∂A_det/∂r_bγ = A_det/(6 det) · ∂det/∂r_bγ
/// ```
///
/// The center's own motion drops out of `∂I` EXACTLY because `Σ_a w_a d_a = 0`,
/// and the radii do not move with the geometry, so the three lines above are
/// the whole derivative. The adjugate form needs no inverse: `I` is positive
/// definite by construction (every sphere adds `+(2/5)R²` to the diagonal), and
/// a non-positive determinant is refused with the same typed error as the
/// value.
pub(crate) fn shape_descriptor_gradient(
    positions: &[[f64; 3]],
    radii: &[f64],
) -> Result<Vec<[f64; 3]>> {
    if positions.is_empty() {
        return Err(GxtbError::InvalidInput(
            "ALPB shape descriptor gradient: no atoms".to_string(),
        ));
    }
    // The assembly mirrors `shape_descriptor` (kept separate so the VALUE
    // path's floating-point sequence — which every neutral solute also runs —
    // stays byte-identical).
    let cubes: Vec<f64> = radii.iter().map(|radius| radius.powi(3)).collect();
    let total: f64 = cubes.iter().sum();
    if !(total > 0.0) {
        return Err(GxtbError::InvalidInput(
            "ALPB shape descriptor gradient: total R^3 is not positive".to_string(),
        ));
    }
    let mut center = [0.0f64; 3];
    for (position, cube) in positions.iter().zip(cubes.iter()) {
        for axis in 0..3 {
            center[axis] += position[axis] * cube;
        }
    }
    for value in center.iter_mut() {
        *value /= total;
    }

    let two_fifths = 2.0 / 5.0;
    let mut inertia = [[0.0f64; 3]; 3];
    for ((position, cube), radius) in positions.iter().zip(cubes.iter()).zip(radii.iter()) {
        let mut offset = [0.0f64; 3];
        let mut offset2 = 0.0;
        for axis in 0..3 {
            offset[axis] = position[axis] - center[axis];
            offset2 += offset[axis] * offset[axis];
        }
        let diagonal = cube * (offset2 + two_fifths * radius * radius);
        for row in 0..3 {
            inertia[row][row] += diagonal;
            for column in 0..3 {
                inertia[row][column] -= cube * offset[row] * offset[column];
            }
        }
    }

    // Adjugate (transposed cofactors; `I` is symmetric, so adj is symmetric
    // too) and the determinant expanded along the first row of cofactors.
    let mut adjugate = [[0.0f64; 3]; 3];
    for row in 0..3 {
        let (r1, r2) = ((row + 1) % 3, (row + 2) % 3);
        for column in 0..3 {
            let (c1, c2) = ((column + 1) % 3, (column + 2) % 3);
            // adj_ij = cofactor_ji; the (r1/r2, c1/c2) cyclic choice folds the
            // (−1)^{i+j} sign into the 2x2 determinant's row/column order.
            adjugate[column][row] =
                inertia[r1][c1] * inertia[r2][c2] - inertia[r1][c2] * inertia[r2][c1];
        }
    }
    let determinant = inertia[0][0] * adjugate[0][0]
        + inertia[0][1] * adjugate[1][0]
        + inertia[0][2] * adjugate[2][0];
    if !(determinant > 0.0) {
        return Err(GxtbError::InvalidInput(format!(
            "ALPB shape descriptor gradient: inertia determinant {determinant} is not positive"
        )));
    }
    let value = (determinant.cbrt() / (two_fifths * total)).sqrt();
    let trace_adjugate = adjugate[0][0] + adjugate[1][1] + adjugate[2][2];

    let mut gradient = vec![[0.0f64; 3]; positions.len()];
    for ((position, cube), out) in positions.iter().zip(cubes.iter()).zip(gradient.iter_mut()) {
        let offset: [f64; 3] = std::array::from_fn(|axis| position[axis] - center[axis]);
        // A_det/(6 det) · 2 w_b [ tr(adj) d_b − adj d_b ].
        let prefactor = value * cube / (3.0 * determinant);
        for gamma in 0..3 {
            let adjugate_dot = adjugate[gamma][0] * offset[0]
                + adjugate[gamma][1] * offset[1]
                + adjugate[gamma][2] * offset[2];
            out[gamma] = prefactor * (trace_adjugate * offset[gamma] - adjugate_dot);
        }
    }
    Ok(gradient)
}

/// The P16 pair kernel `f_ij` and its derivatives.
///
/// Returns `(f, ∂f/∂r, ∂f/∂ab)` where `ab = √(R^B_i R^B_j)`.
pub(crate) fn p16_kernel(distance: f64, ab: f64) -> (f64, f64, f64) {
    let ratio = ab / (ab + ZETA_P16_OVER_16 * distance);
    let mut power = ratio * ratio;
    power *= power;
    power *= power;
    power *= power; // ratio^16
    let value = distance + ab * power;
    let d_distance = 1.0 - ZETA_P16 * ratio * power;
    let d_ab = power * (1.0 + ZETA_P16 * distance * ratio / ab);
    (value, d_distance, d_ab)
}

/// VALUE-PATH TWIN of [`p16_kernel`]: `f_ij` alone,
/// generic over [`Scalar`] in both arguments, in the production operation
/// order (the three squarings of `ratio²`) — bit-identical to
/// `p16_kernel(..).0` at `T = f64` (`twin_gates`). No guards, no kinks.
pub(crate) fn p16_kernel_value<T: Scalar>(distance: T, ab: T) -> T
where
    f64: LhsOps<T>,
{
    let ratio = ab / (ab + ZETA_P16_OVER_16 * distance);
    let mut power = ratio * ratio;
    power *= power;
    power *= power;
    power *= power; // ratio^16
    distance + ab * power
}

/// Assemble the ALPB interaction matrix `A` (Eh/e²).
///
/// `hbond` holds `h_i`; the diagonal receives `2 h_i` (see the module docs).
///
/// Generic over [`Scalar`] in the positions, the Born radii, the hydrogen-bond
/// strengths and the shape descriptor (the generic solvation value paths, design §1.3) — the four
/// geometry-dependent inputs — with the model constants `k_ε`, `αβ` as `f64`.
/// Bit-identical to the pre-the generic solvation value paths body at `T = f64` (`mod legacy`); the pair
/// kernel is [`p16_kernel_value`], itself bit-gated against [`p16_kernel`].
pub(crate) fn interaction_matrix<T: Scalar>(
    positions: &[[T; 3]],
    born_radii: &[T],
    hbond: &[T],
    keps: f64,
    alpha_beta: f64,
    shape: T,
) -> Vec<Vec<T>>
where
    f64: LhsOps<T>,
{
    let count = positions.len();
    let mut matrix = vec![vec![T::from_f64(0.0); count]; count];
    for i in 0..count {
        for j in 0..i {
            let mut distance2 = T::from_f64(0.0);
            for axis in 0..3 {
                let delta = positions[i][axis] - positions[j][axis];
                distance2 += delta * delta;
            }
            let distance = distance2.sqrt();
            let ab = (born_radii[i] * born_radii[j]).sqrt();
            let kernel = p16_kernel_value(distance, ab);
            let element = keps / kernel;
            matrix[i][j] += element;
            matrix[j][i] += element;
        }
        matrix[i][i] += keps / born_radii[i] + 2.0 * hbond[i];
    }
    // The ALPB shape term is added to EVERY element, diagonal included: it is
    // the `αβ/A_det` piece of the operator, so it contracts with the TOTAL
    // charge and vanishes for a neutral molecule.
    let shape_term = keps_alpha_beta(keps, alpha_beta) / shape;
    for row in matrix.iter_mut() {
        for element in row.iter_mut() {
            *element += shape_term;
        }
    }
    matrix
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A SINGLE atom's shape descriptor is exactly its radius — the closed form
    /// falls out of `det(I) = ((2/5)R⁵)³` — so this pins the whole `A_det`
    /// expression (the `2/5`, the cube root, the `R³` weighting) against
    /// arithmetic rather than against reference data.
    #[test]
    fn a_single_atom_shape_descriptor_is_its_radius() {
        for radius in [1.0, 2.5, 3.75] {
            let value = shape_descriptor(&[[0.3, -1.2, 4.0]], &[radius]).expect("descriptor");
            assert!(
                (value - radius).abs() < 1.0e-12,
                "single atom of radius {radius} gave A_det = {value}"
            );
        }
    }

    /// `A_det` is a shape descriptor, so it must be invariant under rigid
    /// translation and rotation. Reference-free, and it catches a missing
    /// centre-of-volume subtraction (translation) or a transposed outer product
    /// (rotation) — neither of which changes the single-atom limit above.
    #[test]
    fn the_shape_descriptor_is_translation_and_rotation_invariant() {
        let positions = [
            [0.0, 0.0, 0.0],
            [2.7, 0.0, 0.0],
            [-0.9, 2.5, 0.4],
            [1.1, -1.3, 3.2],
        ];
        let radii = [3.0, 2.4, 2.9, 2.2];
        let reference = shape_descriptor(&positions, &radii).expect("reference");

        let translated: Vec<[f64; 3]> = positions
            .iter()
            .map(|p| [p[0] + 17.0, p[1] - 4.5, p[2] + 900.0])
            .collect();
        let moved = shape_descriptor(&translated, &radii).expect("translated");
        assert!(
            (moved - reference).abs() < 1.0e-10,
            "translation changed A_det: {reference} -> {moved}"
        );

        // Rotate by 30 degrees about z, then 45 about x.
        let (c1, s1) = (30.0f64.to_radians().cos(), 30.0f64.to_radians().sin());
        let (c2, s2) = (45.0f64.to_radians().cos(), 45.0f64.to_radians().sin());
        let rotated: Vec<[f64; 3]> = positions
            .iter()
            .map(|p| {
                let x = c1 * p[0] - s1 * p[1];
                let y = s1 * p[0] + c1 * p[1];
                let z = p[2];
                [x, c2 * y - s2 * z, s2 * y + c2 * z]
            })
            .collect();
        let turned = shape_descriptor(&rotated, &radii).expect("rotated");
        assert!(
            (turned - reference).abs() < 1.0e-10,
            "rotation changed A_det: {reference} -> {turned}"
        );
    }

    /// `∂f/∂r` and `∂f/∂ab` against finite differences of `f` itself.
    #[test]
    fn p16_kernel_derivatives_match_finite_differences() {
        let step = 1.0e-6;
        for &(distance, ab) in &[(1.5, 2.0), (4.0, 3.1), (0.2, 2.5), (12.0, 1.8)] {
            let (_, d_distance, d_ab) = p16_kernel(distance, ab);
            let fd_distance = (p16_kernel(distance + step, ab).0
                - p16_kernel(distance - step, ab).0)
                / (2.0 * step);
            let fd_ab = (p16_kernel(distance, ab + step).0 - p16_kernel(distance, ab - step).0)
                / (2.0 * step);
            assert!(
                (d_distance - fd_distance).abs() < 1.0e-7,
                "df/dr at (r={distance}, ab={ab}): {d_distance} vs {fd_distance}"
            );
            assert!(
                (d_ab - fd_ab).abs() < 1.0e-7,
                "df/dab at (r={distance}, ab={ab}): {d_ab} vs {fd_ab}"
            );
        }
    }

    /// The kernel's two limits, which pin the functional form:
    /// at large separation `f → r` (plain Coulomb), and at coincidence
    /// `f → ab` (the Born self-term).
    #[test]
    fn the_p16_kernel_interpolates_between_coulomb_and_the_born_radius() {
        let ab = 2.7;
        assert!(
            (p16_kernel(0.0, ab).0 - ab).abs() < 1.0e-14,
            "r=0 must give ab"
        );
        let far = 400.0;
        let (value, _, _) = p16_kernel(far, ab);
        assert!(
            (value - far) / far < 1.0e-6,
            "at r = {far} the kernel must approach r, got {value}"
        );
        // Monotone in r, as a Coulomb-like denominator must be.
        let mut previous = p16_kernel(0.0, ab).0;
        for r in [0.5, 1.0, 2.0, 5.0, 10.0, 50.0] {
            let value = p16_kernel(r, ab).0;
            assert!(value > previous, "kernel not increasing at r = {r}");
            previous = value;
        }
    }

    /// `k_ε` must be NEGATIVE, and the shape term must vanish for a neutral
    /// molecule. Both are sign/structure facts that leave every magnitude
    /// plausible when inverted.
    #[test]
    fn the_dielectric_prefactor_is_negative_and_the_shape_term_is_charge_only() {
        for epsilon in [2.0, 7.6, 80.2] {
            let alpha_beta = ALPB_ALPHA / epsilon;
            let keps = (1.0 / epsilon - 1.0) / (1.0 + alpha_beta);
            assert!(
                keps < 0.0,
                "keps must be negative for eps = {epsilon}: {keps}"
            );
        }

        let positions = [[0.0, 0.0, 0.0], [3.0, 0.0, 0.0]];
        let born = [2.5, 2.2];
        let hbond = [0.0, 0.0];
        let keps = (1.0 / 80.2 - 1.0) / (1.0 + ALPB_ALPHA / 80.2);
        let shape = 3.5;
        let with_shape =
            interaction_matrix(&positions, &born, &hbond, keps, ALPB_ALPHA / 80.2, shape);
        let without_shape = interaction_matrix(&positions, &born, &hbond, keps, 0.0, shape);

        // Neutral charges: the uniform shape term contracts with (Σq)² = 0.
        let neutral = [0.4, -0.4];
        let energy = |matrix: &Vec<Vec<f64>>| -> f64 {
            let mut total = 0.0;
            for i in 0..2 {
                for j in 0..2 {
                    total += 0.5 * neutral[i] * matrix[i][j] * neutral[j];
                }
            }
            total
        };
        assert!(
            (energy(&with_shape) - energy(&without_shape)).abs() < 1.0e-14,
            "the A_det term must not affect a NEUTRAL molecule"
        );

        // Charged: it must.
        let charged = [0.6, 0.4];
        let charged_energy = |matrix: &Vec<Vec<f64>>| -> f64 {
            let mut total = 0.0;
            for i in 0..2 {
                for j in 0..2 {
                    total += 0.5 * charged[i] * matrix[i][j] * charged[j];
                }
            }
            total
        };
        let difference = charged_energy(&with_shape) - charged_energy(&without_shape);
        let expected = 0.5 * keps * (ALPB_ALPHA / 80.2) / shape * 1.0;
        assert!(
            (difference - expected).abs() < 1.0e-14,
            "the A_det term must contribute 0.5*keps*alphabeta*qtot^2/A_det: {difference} vs \
             {expected}"
        );
    }

    /// The asymmetric 4-atom fixture the invariance test uses — asymmetric on
    /// purpose, so no gradient component vanishes by symmetry.
    fn shape_fixture() -> (Vec<[f64; 3]>, Vec<f64>) {
        (
            vec![
                [0.0, 0.0, 0.0],
                [2.7, 0.0, 0.0],
                [-0.9, 2.5, 0.4],
                [1.1, -1.3, 3.2],
            ],
            vec![3.0, 2.4, 2.9, 2.2],
        )
    }

    /// GATE: the analytic adjugate contraction is the limit of the central
    /// difference of `shape_descriptor` itself — each decade of step buys two
    /// digits (O(step²)) until roundoff.
    ///
    /// Measured: devs 3.8e-9 (step 1e-3) → 3.5e-11 (1e-4) →
    /// 2.3e-11 (1e-5: the FD roundoff floor `eps·A_det/(2·step)` ≈ 2e-11 for
    /// this ~4-bohr descriptor); the asserted bounds leave a factor-2 slack
    /// over the floor.
    #[test]
    fn the_shape_gradient_is_the_fd_limit_with_step_convergence() {
        let (positions, radii) = shape_fixture();
        let analytic = shape_descriptor_gradient(&positions, &radii).expect("gradient");

        let mut devs = Vec::new();
        for &step in &[1.0e-3, 1.0e-4, 1.0e-5] {
            let mut worst = 0.0f64;
            let mut displaced = positions.clone();
            for atom in 0..positions.len() {
                for axis in 0..3 {
                    displaced[atom][axis] = positions[atom][axis] + step;
                    let plus = shape_descriptor(&displaced, &radii).expect("plus");
                    displaced[atom][axis] = positions[atom][axis] - step;
                    let minus = shape_descriptor(&displaced, &radii).expect("minus");
                    displaced[atom][axis] = positions[atom][axis];
                    worst = worst.max((analytic[atom][axis] - (plus - minus) / (2.0 * step)).abs());
                }
            }
            eprintln!("shape gradient vs FD, step {step:.0e}: max dev {worst:.3e}");
            devs.push(worst);
        }
        // NaN-safe: a NaN comparison is false and fails the gate.
        assert!(
            devs[1] < devs[0] * 1.0e-1,
            "no O(step²) convergence: {:.3e} at 1e-3 -> {:.3e} at 1e-4",
            devs[0],
            devs[1]
        );
        assert!(
            devs[2] < 5.0e-11,
            "analytic shape gradient vs FD at 1e-5: {:.3e}",
            devs[2]
        );
    }

    /// Translating the molecule cannot change a shape descriptor, so the
    /// gradient must sum to zero; rotating it must rotate the gradient.
    /// Reference-free, and FD-free.
    #[test]
    fn the_shape_gradient_is_translation_free_and_rotation_covariant() {
        let (positions, radii) = shape_fixture();
        let gradient = shape_descriptor_gradient(&positions, &radii).expect("gradient");

        let scale: f64 = gradient
            .iter()
            .flatten()
            .fold(0.0f64, |acc, g| acc.max(g.abs()));
        assert!(
            scale > 1.0e-4,
            "fixture gradient too small to test: {scale:.3e}"
        );
        for axis in 0..3 {
            let sum: f64 = gradient.iter().map(|g| g[axis]).sum();
            assert!(
                sum.abs() < 1.0e-14 * positions.len() as f64 * scale.max(1.0),
                "net shape-gradient force along {axis}: {sum:.3e}"
            );
        }

        // Rotate by 30 deg about z, then 45 about x (the invariance test's
        // rotation), and demand g(Rx) = R g(x).
        let (c1, s1) = (30.0f64.to_radians().cos(), 30.0f64.to_radians().sin());
        let (c2, s2) = (45.0f64.to_radians().cos(), 45.0f64.to_radians().sin());
        let rotate = |p: &[f64; 3]| -> [f64; 3] {
            let x = c1 * p[0] - s1 * p[1];
            let y = s1 * p[0] + c1 * p[1];
            let z = p[2];
            [x, c2 * y - s2 * z, s2 * y + c2 * z]
        };
        let rotated: Vec<[f64; 3]> = positions.iter().map(&rotate).collect();
        let turned = shape_descriptor_gradient(&rotated, &radii).expect("rotated gradient");
        for (atom, gradient_row) in gradient.iter().enumerate() {
            let expected = rotate(gradient_row);
            for axis in 0..3 {
                assert!(
                    (turned[atom][axis] - expected[axis]).abs() < 1.0e-13,
                    "shape gradient not rotation-covariant at atom {atom}, axis {axis}: \
                     {} vs {}",
                    turned[atom][axis],
                    expected[axis]
                );
            }
        }
    }

    /// A single atom's descriptor is its radius, a constant — the analytic
    /// gradient must be exactly zero (the offsets vanish identically).
    #[test]
    fn a_single_atom_shape_gradient_is_zero() {
        let gradient = shape_descriptor_gradient(&[[0.3, -1.2, 4.0]], &[2.5]).expect("gradient");
        assert_eq!(gradient.len(), 1);
        for axis in 0..3 {
            assert!(
                gradient[0][axis] == 0.0,
                "single-atom shape gradient must vanish exactly, got {:?}",
                gradient[0]
            );
        }
    }
}

/// the generic solvation value paths bit-identity references (design §1.6(b)): the pre-genericization
/// `f64` bodies of [`shape_descriptor`] and [`interaction_matrix`], moved here
/// VERBATIM, plus the 1000-point `to_bits` comparisons against the generic
/// bodies instantiated at `T = f64`, and the [`p16_kernel_value`] twin gate
/// against the LIVE [`p16_kernel`]. Delete in retiring the legacy dual numbers.
#[cfg(test)]
mod legacy {
    use super::{Result, p16_kernel};
    use crate::error::GxtbError;

    pub(super) fn shape_descriptor(positions: &[[f64; 3]], radii: &[f64]) -> Result<f64> {
        if positions.is_empty() {
            return Err(GxtbError::InvalidInput(
                "ALPB shape descriptor: no atoms".to_string(),
            ));
        }
        let cubes: Vec<f64> = radii.iter().map(|radius| radius.powi(3)).collect();
        let total: f64 = cubes.iter().sum();
        if !(total > 0.0) {
            return Err(GxtbError::InvalidInput(
                "ALPB shape descriptor: total R^3 is not positive".to_string(),
            ));
        }
        let mut center = [0.0f64; 3];
        for (position, cube) in positions.iter().zip(cubes.iter()) {
            for axis in 0..3 {
                center[axis] += position[axis] * cube;
            }
        }
        for value in center.iter_mut() {
            *value /= total;
        }

        let two_fifths = 2.0 / 5.0;
        let mut inertia = [[0.0f64; 3]; 3];
        for ((position, cube), radius) in positions.iter().zip(cubes.iter()).zip(radii.iter()) {
            let mut offset = [0.0f64; 3];
            let mut offset2 = 0.0;
            for axis in 0..3 {
                offset[axis] = position[axis] - center[axis];
                offset2 += offset[axis] * offset[axis];
            }
            let diagonal = cube * (offset2 + two_fifths * radius * radius);
            for row in 0..3 {
                inertia[row][row] += diagonal;
                for column in 0..3 {
                    inertia[row][column] -= cube * offset[row] * offset[column];
                }
            }
        }
        let determinant = inertia[0][0]
            * (inertia[1][1] * inertia[2][2] - inertia[1][2] * inertia[2][1])
            - inertia[0][1] * (inertia[1][0] * inertia[2][2] - inertia[1][2] * inertia[2][0])
            + inertia[0][2] * (inertia[1][0] * inertia[2][1] - inertia[1][1] * inertia[2][0]);
        if !(determinant > 0.0) {
            return Err(GxtbError::InvalidInput(format!(
                "ALPB shape descriptor: inertia determinant {determinant} is not positive"
            )));
        }
        Ok((determinant.cbrt() / (two_fifths * total)).sqrt())
    }

    pub(super) fn interaction_matrix(
        positions: &[[f64; 3]],
        born_radii: &[f64],
        hbond: &[f64],
        keps: f64,
        alpha_beta: f64,
        shape: f64,
    ) -> Vec<Vec<f64>> {
        let count = positions.len();
        let mut matrix = vec![vec![0.0f64; count]; count];
        for i in 0..count {
            for j in 0..i {
                let mut distance2 = 0.0;
                for axis in 0..3 {
                    let delta = positions[i][axis] - positions[j][axis];
                    distance2 += delta * delta;
                }
                let distance = distance2.sqrt();
                let ab = (born_radii[i] * born_radii[j]).sqrt();
                let (kernel, _, _) = p16_kernel(distance, ab);
                let element = keps / kernel;
                matrix[i][j] += element;
                matrix[j][i] += element;
            }
            matrix[i][i] += keps / born_radii[i] + 2.0 * hbond[i];
        }
        let shape_term = keps * alpha_beta / shape;
        for row in matrix.iter_mut() {
            for element in row.iter_mut() {
                *element += shape_term;
            }
        }
        matrix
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

    /// 1000 four-atom geometries in a 10-bohr box with radii in `[1.5, 5]`
    /// bohr for `A_det`, and the same geometries with Born radii in
    /// `[1.5, 6]`, hydrogen-bond strengths in `[−2e-3, 0]` and three
    /// dielectric settings for the operator, `to_bits` on every element.
    #[test]
    fn shape_descriptor_and_interaction_matrix_are_bit_identical_at_f64() {
        for i in 0..GRID {
            let (u, v, w) = unit(i);
            let mut positions = [[0.0f64; 3]; 4];
            for (atom, position) in positions.iter_mut().enumerate() {
                let (a, b, c) = unit((i * 13 + atom * 197) % GRID);
                *position = [10.0 * a - 5.0, 10.0 * b - 5.0, 10.0 * c - 5.0];
            }
            let radii = [1.5 + 3.5 * u, 2.0 + 2.0 * v, 1.8 + 3.0 * w, 2.5 + 1.5 * u];
            assert_bits(
                "shape_descriptor",
                i,
                super::shape_descriptor::<f64>(&positions, &radii).expect("generic"),
                shape_descriptor(&positions, &radii).expect("legacy"),
            );

            let born = [1.5 + 4.5 * v, 2.0 + 3.0 * w, 1.6 + 4.0 * u, 3.0 + 1.5 * v];
            let hbond = [-2.0e-3 * u, 0.0, -1.5e-3 * w, -0.5e-3 * v];
            let epsilon = [1.88, 7.6, 80.2][i % 3];
            let alpha_beta = super::ALPB_ALPHA / epsilon;
            let keps = (1.0 / epsilon - 1.0) / (1.0 + alpha_beta);
            let shape = 2.5 + 3.0 * w;
            let generic = super::interaction_matrix::<f64>(
                &positions, &born, &hbond, keps, alpha_beta, shape,
            );
            let reference = interaction_matrix(&positions, &born, &hbond, keps, alpha_beta, shape);
            for row in 0..4 {
                for column in 0..4 {
                    assert_bits(
                        &format!("interaction_matrix[{row}][{column}]"),
                        i,
                        generic[row][column],
                        reference[row][column],
                    );
                }
            }
        }
        println!(
            "the generic solvation value paths shape_descriptor / interaction_matrix: 1000/1000 grid points bit-identical"
        );
    }

    /// The P16 twin against the LIVE `p16_kernel` on 1000 `(r, ab)` points
    /// spanning `r ∈ [0, 20]` (the `r = 0` Born limit included) and
    /// `ab ∈ [0.8, 8]` bohr.
    #[test]
    fn p16_kernel_value_is_bit_identical_to_the_live_body() {
        for i in 0..GRID {
            let (u, v, _) = unit(i);
            let distance = if i % 125 == 0 { 0.0 } else { 20.0 * u };
            let ab = 0.8 + 7.2 * v;
            assert_bits(
                "p16_kernel_value",
                i,
                super::p16_kernel_value::<f64>(distance, ab),
                p16_kernel(distance, ab).0,
            );
        }
        println!("the generic solvation value paths p16_kernel twin: 1000/1000 bit-identical");
    }
}
