// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Franck–Condon factors and the Duschinsky rotation (design §11f): the
//! vibrational structure of an electronic band, from the two normal-mode
//! sets the crate can now produce analytically — the ground-state Hessian
//! and the EXCITED-state Hessian of
//! [`crate::response::excited_hessian`].
//!
//! # The Duschinsky relation, and the two things that are asserted
//!
//! The ground- and excited-state normal coordinates describe the same
//! nuclei, so they are related by a rotation and a shift:
//!
//! ```text
//!   Q_g = J Q_e + K,      J = L_gᵀ L_e,      K = L_gᵀ M^{1/2} (R_e − R_g).
//! ```
//!
//! Two conditions have to hold for that to mean anything, and both are
//! MEASURED rather than imposed:
//!
//! * the two geometries must be in the same frame. The excited geometry is
//!   ECKART-aligned onto the ground one — the mass-weighted rotation and
//!   translation that minimise `Σ_a m_a |R_e,a − R_g,a|²` — before the
//!   difference is taken, because an arbitrary orientation would put rigid
//!   ROTATION into `K` and produce displacements along modes that do not
//!   move;
//! * `J` must be ORTHOGONAL. Both mode sets are orthonormal in the
//!   mass-weighted metric and span the same `3N−6` vibrational subspace, so
//!   `JᵀJ = 1` exactly. [`DuschinskyTransform::orthogonality_residual`] is
//!   `max |(JᵀJ − 1)_kl|`; it is REPORTED and gated, never symmetrized away.
//!   It is also the sharpest available check on the whole construction: a
//!   mismatched mode ordering, a dropped soft mode or a failed alignment all
//!   show up there.
//!
//! # The Franck–Condon factors
//!
//! In DIMENSIONLESS normal coordinates (`x = Γ_g Q_g`, `q = Γ_e Q_e`, with
//! `Γ = diag(√ω)` in atomic units) the relation becomes `x = J' q + δ` with
//!
//! ```text
//!   J'_ij = s(ω_g,i) J_ij / s(ω_e,j),   δ_i = s(ω_g,i) K_i,
//!   s(ω) = √(ω_au · amu/mₑ).
//! ```
//!
//! The one-sided overlaps `f_v = ⟨0_g | v_e⟩` then have a closed generating
//! function. With
//!
//! ```text
//!   A = 1 + J'ᵀJ',   b = J'ᵀδ,   C = 2A⁻¹ − 1,   g = −√2 A⁻¹ b,
//! ```
//!
//! one gets `Σ_v f_v ∏ s_i^{v_i}/√(v_i!) = f_0 · exp(½ sᵀCs + gᵀs)`, and
//! differentiating in `s_k` gives the RECURSION this module implements
//! (the Doktorov / Sharp–Rosenstock relation, derived here from that
//! generating function rather than transcribed):
//!
//! ```text
//!   f_{v+1_k} = (1/√(v_k+1)) [ g_k f_v + Σ_l C_kl √(v_l) f_{v−1_l} ],
//!   f_0 = ∏(ω_g,i/ω_e,i)^{1/4} · 2^{n/2} |A|^{−1/2} · exp(−½δᵀδ + ½ bᵀA⁻¹b).
//! ```
//!
//! Two limits check the whole chain against closed forms, and both are gates
//! (`tests/vibronic.rs`): with `J' = 1` the factors are the displaced
//! oscillator's POISSON distribution `|f_v|² = ∏ e^{−S_i} S_i^{v_i}/v_i!`
//! with `S_i = δ_i²/2`, and with `δ = 0` in one dimension
//! `|f_0|² = 2√(ω_gω_e)/(ω_g+ω_e)` with every odd overtone exactly zero.
//!
//! # Truncation, and the sum rule that measures it
//!
//! The excited manifold is truncated by
//! [`FranckCondonOptions::max_quanta_per_mode`] and
//! [`FranckCondonOptions::max_total_quanta`], BOTH stated in the spectrum
//! file's header. Completeness gives `Σ_v |f_v|² = 1`, so the achieved
//! fraction is a direct measurement of what the truncation left out — it is
//! computed, reported as [`FranckCondonSpectrum::sum_rule_fraction`], and
//! warned about when it falls below
//! [`FranckCondonOptions::sum_rule_tolerance`]. A spectrum whose intensity
//! is 60 % of the band is not a wrong spectrum; a spectrum that does not say
//! so is.
//!
//! # Electronic absorption
//!
//! The Franck–Condon stick spectrum reports `|⟨0|v⟩|²` from the
//! vibrational ground state, optionally scaled by one oscillator strength.
//! [`vibronic_absorption_spectrum`] instead evaluates signed transition
//! amplitudes between thermally populated levels. Its oscillator strengths
//! include the photon frequency of each line. A linear Herzberg–Teller
//! transition moment is optional. The molecular entry point
//! [`molecular_vibronic_absorption`] constructs the normal modes and the
//! electronic transition moment from the two molecular geometries.

mod absorption;
pub use absorption::{
    MolecularVibronicAbsorption, VibronicAbsorptionLine, VibronicAbsorptionOptions,
    VibronicAbsorptionSpectrum, VibronicDipoleSurface, molecular_transition_dipole_surface,
    molecular_vibronic_absorption, vibronic_absorption_spectrum,
};

use crate::anharmonic::harmonic_reference_in_electric_field;
use crate::error::{GxtbError, Result};
use crate::hessian::atomic_mass;
use crate::matrix::Matrix;
use crate::molecule::Molecule;

/// One unified atomic mass in electron masses (the constant
/// [`crate::anharmonic::vpt2`] uses; repeated through it rather than
/// redefined).
use crate::anharmonic::vpt2::{AMU_TO_ELECTRON_MASS, omega_atomic};

/// `s(ω) = √(ω_au · amu/mₑ)`: the factor that turns a MASS-WEIGHTED normal
/// coordinate (`amu^½·bohr`) into the DIMENSIONLESS one the Franck–Condon
/// algebra is written in.
///
/// Public because every quantity this module reports in dimensionless units
/// — the Duschinsky `δ`, the Huang–Rhys factors — is built from it, and a
/// caller comparing with a literature number needs the same conversion
/// rather than a re-derived one.
#[must_use]
pub fn dimensionless_scale(frequency_cm: f64) -> f64 {
    (omega_atomic(frequency_cm) * AMU_TO_ELECTRON_MASS).sqrt()
}

/// The Duschinsky rotation and displacement between two electronic states.
#[derive(Clone, Debug)]
pub struct DuschinskyTransform {
    /// `J = L_gᵀ L_e`, `n_g × n_e` over the RETAINED vibrational modes.
    pub rotation: Matrix,
    /// `K = L_gᵀ M^{1/2}(R_e − R_g)` in `amu^½·bohr`, one entry per retained
    /// GROUND mode.
    pub displacement: Vec<f64>,
    /// Ground-state harmonic frequencies (cm⁻¹), ascending.
    pub ground_frequencies_cm: Vec<f64>,
    /// Excited-state harmonic frequencies (cm⁻¹), ascending.
    pub excited_frequencies_cm: Vec<f64>,
    /// `max |(JᵀJ − 1)_kl|` — an IDENTITY of the exact transform, measured.
    pub orthogonality_residual: f64,
    /// Mass-weighted RMSD (`amu^½·bohr`) between the two geometries AFTER
    /// the Eckart alignment: the size of the displacement the spectrum is
    /// built on.
    pub alignment_rmsd: f64,
}

impl DuschinskyTransform {
    /// The dimensionless Huang–Rhys factors `S_i = δ_i²/2` with
    /// `δ_i = s(ω_g,i) K_i` — the per-mode measure of how far the band is
    /// displaced along each ground mode, and (for an undistorted,
    /// unrotated band) the mean number of quanta excited in it.
    ///
    /// A METHOD rather than a stored field, so a hand-built transform cannot
    /// carry Huang–Rhys factors that disagree with its own displacement.
    #[must_use]
    pub fn huang_rhys(&self) -> Vec<f64> {
        self.displacement
            .iter()
            .zip(&self.ground_frequencies_cm)
            .map(|(k, &frequency)| {
                let d = dimensionless_scale(frequency) * k;
                0.5 * d * d
            })
            .collect()
    }
}

/// Options of the Franck–Condon evaluation.
#[derive(Clone, Debug, PartialEq)]
pub struct FranckCondonOptions {
    /// Largest number of quanta in ANY single excited mode.
    pub max_quanta_per_mode: usize,
    /// Largest TOTAL number of quanta summed over modes.
    pub max_total_quanta: usize,
    /// The `0–0` transition wavenumber (cm⁻¹): the adiabatic excitation
    /// energy plus the zero-point difference. Sticks are placed at
    /// `origin_cm + Σ_i v_i ω_e,i`.
    pub origin_cm: f64,
    /// Gaussian broadening of the written spectrum (cm⁻¹).
    pub broadening_cm: f64,
    /// Warn when the sum rule falls below this fraction.
    pub sum_rule_tolerance: f64,
    /// Drop sticks whose Franck–Condon factor is below this (they are still
    /// counted in the sum rule).
    pub intensity_threshold: f64,
    /// Electronic oscillator strength the factors are scaled by; `1.0`
    /// reports the bare Franck–Condon factors.
    pub oscillator_strength: f64,
}

impl Default for FranckCondonOptions {
    fn default() -> Self {
        Self {
            max_quanta_per_mode: 4,
            max_total_quanta: 6,
            origin_cm: 0.0,
            broadening_cm: 100.0,
            sum_rule_tolerance: 0.9,
            intensity_threshold: 1.0e-6,
            oscillator_strength: 1.0,
        }
    }
}

/// One vibronic line.
#[derive(Clone, Debug)]
pub struct VibronicLine {
    /// Excited-state quanta, one per retained excited mode.
    pub quanta: Vec<u8>,
    /// Stick position (cm⁻¹).
    pub wavenumber_cm: f64,
    /// `⟨0_g|v_e⟩`.
    pub amplitude: f64,
    /// `|⟨0_g|v_e⟩|²` — the Franck–Condon FACTOR.
    pub franck_condon: f64,
    /// `franck_condon × oscillator_strength`.
    pub intensity: f64,
}

/// A vibronic stick spectrum.
#[derive(Clone, Debug)]
pub struct FranckCondonSpectrum {
    /// Calculation settings associated with the sticks.
    options: FranckCondonOptions,
    /// The transform the factors were built from.
    pub duschinsky: DuschinskyTransform,
    /// Lines above [`FranckCondonOptions::intensity_threshold`], strongest
    /// first.
    pub lines: Vec<VibronicLine>,
    /// `Σ_v |⟨0|v⟩|²` over the TRUNCATED manifold — `1` in the complete
    /// limit, so this is the fraction of the band the truncation captured.
    pub sum_rule_fraction: f64,
    /// `|⟨0_g|0_e⟩|²`.
    pub origin_franck_condon: f64,
    /// States enumerated under the truncation.
    pub states_enumerated: usize,
    /// Every line a report printer emits, in order.
    pub messages: Vec<String>,
    /// The subset of `messages` that is a warning.
    pub warnings: Vec<String>,
}

// ---------------------------------------------------------------------------
// Eckart alignment
// ---------------------------------------------------------------------------

/// The mass-weighted rotation + translation that minimises
/// `Σ_a m_a |U R_e,a + t − R_g,a|²` — the Eckart conditions, solved as a
/// mass-weighted Kabsch problem through the quaternion (Horn) form.
///
/// The quaternion route is used rather than an SVD of the `3×3` correlation
/// matrix because it cannot return an improper rotation: a reflection is not
/// a molecular orientation, and an SVD-based Kabsch has to detect and repair
/// that case by hand.
fn eckart_align(
    ground: &Molecule,
    excited: &Molecule,
    field_axis: Option<[f64; 3]>,
) -> Result<(Vec<[f64; 3]>, [[f64; 3]; 3])> {
    let nat = ground.len();
    if excited.len() != nat {
        return Err(GxtbError::DimensionMismatch {
            context: "Eckart alignment".to_string(),
            expected: format!("{nat} atoms"),
            actual: format!("{} atoms", excited.len()),
        });
    }
    let mut masses = Vec::with_capacity(nat);
    for (a, b) in ground.atoms().iter().zip(excited.atoms()) {
        if a.atomic_number != b.atomic_number {
            return Err(GxtbError::InvalidInput(format!(
                "Eckart alignment: the two geometries have different elements at the same \
                 index (Z = {} and {}); the Duschinsky relation is between two states of ONE \
                 molecule",
                a.atomic_number, b.atomic_number
            )));
        }
        masses.push(atomic_mass(a.atomic_number)?);
    }
    let total: f64 = masses.iter().sum();
    let centre = |molecule: &Molecule| -> [f64; 3] {
        let mut out = [0.0; 3];
        for (atom, mass) in molecule.atoms().iter().zip(&masses) {
            for axis in 0..3 {
                out[axis] += mass * atom.position[axis];
            }
        }
        [out[0] / total, out[1] / total, out[2] / total]
    };
    let centre_g = centre(ground);
    let centre_e = centre(excited);
    let shifted = |molecule: &Molecule, centre: [f64; 3]| -> Vec<[f64; 3]> {
        molecule
            .atoms()
            .iter()
            .map(|atom| {
                [
                    atom.position[0] - centre[0],
                    atom.position[1] - centre[1],
                    atom.position[2] - centre[2],
                ]
            })
            .collect()
    };
    let p = shifted(excited, centre_e);
    let q = shifted(ground, centre_g);

    // The 4×4 Horn matrix of the mass-weighted correlation.
    let mut correlation = [[0.0_f64; 3]; 3];
    for ((pi, qi), mass) in p.iter().zip(&q).zip(&masses) {
        for row in 0..3 {
            for col in 0..3 {
                correlation[row][col] += mass * pi[row] * qi[col];
            }
        }
    }
    let r = &correlation;
    let trace = r[0][0] + r[1][1] + r[2][2];
    let horn = [
        [
            trace,
            r[1][2] - r[2][1],
            r[2][0] - r[0][2],
            r[0][1] - r[1][0],
        ],
        [
            r[1][2] - r[2][1],
            r[0][0] - r[1][1] - r[2][2],
            r[0][1] + r[1][0],
            r[2][0] + r[0][2],
        ],
        [
            r[2][0] - r[0][2],
            r[0][1] + r[1][0],
            -r[0][0] + r[1][1] - r[2][2],
            r[1][2] + r[2][1],
        ],
        [
            r[0][1] - r[1][0],
            r[2][0] + r[0][2],
            r[1][2] + r[2][1],
            -r[0][0] - r[1][1] + r[2][2],
        ],
    ];
    let quaternion = if let Some(axis) = field_axis {
        // Restrict the Horn quadratic form to quaternions (w, s * axis).
        // Its maximal eigenvector has half the physical rotation angle.
        let off_diagonal: f64 = axis.iter().zip(&horn[0][1..]).map(|(n, h)| n * h).sum();
        let diagonal: f64 = axis
            .iter()
            .zip(&horn[1..])
            .map(|(n, row)| n * axis.iter().zip(&row[1..]).map(|(m, h)| m * h).sum::<f64>())
            .sum();
        let sine = 2.0 * off_diagonal;
        let cosine = horn[0][0] - diagonal;
        let scale = horn
            .iter()
            .flatten()
            .map(|entry| entry.abs())
            .fold(0.0_f64, f64::max);
        let half_angle = if sine.hypot(cosine) <= 16.0 * f64::EPSILON * scale {
            // A molecule parallel to the field can have no azimuthal orientation.
            0.0
        } else {
            0.5 * sine.atan2(cosine)
        };
        let (sine, cosine) = half_angle.sin_cos();
        [cosine, sine * axis[0], sine * axis[1], sine * axis[2]]
    } else {
        let mut matrix = Matrix::zeros(4, 4);
        for row in 0..4 {
            for col in 0..4 {
                matrix[(row, col)] = horn[row][col];
            }
        }
        let eigen = crate::scf::generalized_symmetric_eigen(&matrix, &Matrix::identity(4))?;
        // The LARGEST eigenvalue's eigenvector is the optimal rotation; the
        // eigenvalues come out ascending.
        let last = eigen.values.len() - 1;
        std::array::from_fn(|row| eigen.vectors[(row, last)])
    };
    let norm = quaternion.iter().map(|v| v * v).sum::<f64>().sqrt();
    if norm <= 0.0 {
        return Err(GxtbError::InvalidInput(
            "Eckart alignment: the Horn quaternion vanished".to_string(),
        ));
    }
    let (w, x, y, z) = (
        quaternion[0] / norm,
        quaternion[1] / norm,
        quaternion[2] / norm,
        quaternion[3] / norm,
    );
    let rotation = [
        [
            w * w + x * x - y * y - z * z,
            2.0 * (x * y - w * z),
            2.0 * (x * z + w * y),
        ],
        [
            2.0 * (x * y + w * z),
            w * w - x * x + y * y - z * z,
            2.0 * (y * z - w * x),
        ],
        [
            2.0 * (x * z - w * y),
            2.0 * (y * z + w * x),
            w * w - x * x - y * y + z * z,
        ],
    ];
    // The aligned EXCITED geometry, in the ground state's frame (its own
    // centre of mass moved onto the ground one).
    let positions = p
        .iter()
        .map(|point| {
            let mut out = [0.0; 3];
            for row in 0..3 {
                for col in 0..3 {
                    out[row] += rotation[row][col] * point[col];
                }
            }
            [
                out[0] + centre_g[0],
                out[1] + centre_g[1],
                out[2] + centre_g[2],
            ]
        })
        .collect();
    Ok((positions, rotation))
}

// ---------------------------------------------------------------------------
// The transform
// ---------------------------------------------------------------------------

/// Check the principal angles between the two retained mode spaces.
fn check_mode_overlap(rotation: &Matrix) -> Result<f64> {
    let n = rotation.ncols();
    let gram = rotation.transpose().mul(rotation)?;
    let spectrum = crate::scf::generalized_symmetric_eigen(&gram, &Matrix::identity(n))?;
    for value in spectrum.values {
        if !value.is_finite() || (value - 1.0).abs() > 1.0e-6 {
            return Err(GxtbError::InvalidInput(format!(
                "incompatible Duschinsky mode spaces: squared singular value {value:e}, expected unity"
            )));
        }
    }
    let mut residual = 0.0_f64;
    for i in 0..n {
        for j in 0..n {
            residual = residual.max((gram[(i, j)] - f64::from(i == j)).abs());
        }
    }
    Ok(residual)
}

/// The Duschinsky rotation and displacement between two states of one
/// molecule (module docs).
///
/// `minimum_frequency_cm` drops modes too soft to place in a vibronic
/// progression; it must drop the SAME count on both states, and the function
/// refuses rather than pairing mismatched sets.
///
/// # Errors
/// Different atom counts or elements; an imaginary frequency in either state
/// (neither geometry is a minimum, so there is no progression to build);
/// different retained-mode counts.
pub fn duschinsky_transform(
    ground: &Molecule,
    ground_hessian: &Matrix,
    excited: &Molecule,
    excited_hessian: &Matrix,
    minimum_frequency_cm: f64,
) -> Result<DuschinskyTransform> {
    Ok(duschinsky_transform_with_zpe(
        ground,
        ground_hessian,
        excited,
        excited_hessian,
        minimum_frequency_cm,
    )?
    .0)
}

/// The progression transform and the full excited-minus-ground harmonic
/// zero-point difference in cm⁻¹. Positive modes below the progression
/// cutoff still shift the origin. Rigid translations and rotations are
/// removed by the molecular harmonic reference on each surface.
///
/// # Errors
/// The same errors as [`duschinsky_transform`].
pub fn duschinsky_transform_with_zpe(
    ground: &Molecule,
    ground_hessian: &Matrix,
    excited: &Molecule,
    excited_hessian: &Matrix,
    minimum_frequency_cm: f64,
) -> Result<(DuschinskyTransform, f64)> {
    let (transform, zpe, _) = duschinsky_transform_with_reference(
        ground,
        ground_hessian,
        excited,
        excited_hessian,
        minimum_frequency_cm,
    )?;
    Ok((transform, zpe))
}

/// Retain the exact ground normal-mode basis used in the transform for projecting dipole gradients.
pub fn duschinsky_transform_with_reference(
    ground: &Molecule,
    ground_hessian: &Matrix,
    excited: &Molecule,
    excited_hessian: &Matrix,
    minimum_frequency_cm: f64,
) -> Result<(
    DuschinskyTransform,
    f64,
    crate::anharmonic::HarmonicReference,
)> {
    duschinsky_transform_with_reference_in_field(
        ground,
        ground_hessian,
        excited,
        excited_hessian,
        minimum_frequency_cm,
        None,
    )
}

/// Duschinsky transform with both potential surfaces in the same fixed field.
/// Eckart alignment is restricted to rotations about the field axis and the
/// corresponding harmonic projections retain the two possible librations.
pub fn duschinsky_transform_with_reference_in_field(
    ground: &Molecule,
    ground_hessian: &Matrix,
    excited: &Molecule,
    excited_hessian: &Matrix,
    minimum_frequency_cm: f64,
    electric_field: Option<[f64; 3]>,
) -> Result<(
    DuschinskyTransform,
    f64,
    crate::anharmonic::HarmonicReference,
)> {
    let field_axis = crate::hessian::rigid_body::electric_field_axis(electric_field)?;
    let g = harmonic_reference_in_electric_field(
        ground_hessian,
        ground,
        minimum_frequency_cm,
        electric_field,
    )?;
    let mut e = harmonic_reference_in_electric_field(
        excited_hessian,
        excited,
        minimum_frequency_cm,
        electric_field,
    )?;
    let full_zpe = |reference: &crate::anharmonic::HarmonicReference| {
        0.5 * reference
            .frequencies_cm
            .iter()
            .chain(&reference.excluded_frequencies_cm)
            .filter(|&&w| w > 0.0)
            .sum::<f64>()
    };
    let zpe_difference_cm = full_zpe(&e) - full_zpe(&g);
    if g.frequencies_cm.len() != e.frequencies_cm.len() {
        return Err(GxtbError::InvalidInput(format!(
            "Duschinsky: the two states retained different mode counts ({} and {}); the \
             rotation is between two bases of the SAME vibrational subspace, and pairing \
             mismatched sets would produce a non-orthogonal J rather than an error",
            g.frequencies_cm.len(),
            e.frequencies_cm.len()
        )));
    }
    if g.frequencies_cm.is_empty() {
        return Err(GxtbError::InvalidInput(format!(
            "Duschinsky: no vibrational mode above {minimum_frequency_cm} cm^-1 in either state"
        )));
    }
    let nmodes = g.frequencies_cm.len();
    let nat = ground.len();

    let (aligned, frame_rotation) = eckart_align(ground, excited, field_axis)?;
    let mut sqrt_mass = Vec::with_capacity(3 * nat);
    for atom in ground.atoms() {
        let mass = atomic_mass(atom.atomic_number)?.sqrt();
        for _ in 0..3 {
            sqrt_mass.push(mass);
        }
    }
    // The mass-weighted displacement, in `amu^½·bohr`.
    let mut delta = vec![0.0_f64; 3 * nat];
    for (atom, position) in aligned.iter().enumerate() {
        for axis in 0..3 {
            let component = 3 * atom + axis;
            delta[component] =
                sqrt_mass[component] * (position[axis] - ground.atoms()[atom].position[axis]);
        }
    }
    let alignment_rmsd = (delta.iter().map(|v| v * v).sum::<f64>() / (3.0 * nat as f64)).sqrt();

    for mode in &mut e.modes {
        for vector in mode.chunks_exact_mut(3) {
            let local = [vector[0], vector[1], vector[2]];
            for (component, row) in vector.iter_mut().zip(frame_rotation) {
                *component = row.iter().zip(local).map(|(a, b)| a * b).sum();
            }
        }
    }
    let mut rotation = Matrix::zeros(nmodes, nmodes);
    for (i, left) in g.modes.iter().enumerate() {
        for (j, right) in e.modes.iter().enumerate() {
            rotation[(i, j)] = left.iter().zip(right).map(|(a, b)| a * b).sum();
        }
    }
    let displacement: Vec<f64> = g
        .modes
        .iter()
        .map(|vector| vector.iter().zip(&delta).map(|(a, b)| a * b).sum())
        .collect();

    let orthogonality_residual = check_mode_overlap(&rotation)?;

    Ok((
        DuschinskyTransform {
            rotation,
            displacement,
            ground_frequencies_cm: g.frequencies_cm.clone(),
            excited_frequencies_cm: e.frequencies_cm,
            orthogonality_residual,
            alignment_rmsd,
        },
        zpe_difference_cm,
        g,
    ))
}

// ---------------------------------------------------------------------------
// Dense symmetric-positive-definite algebra (small: n_modes × n_modes)
// ---------------------------------------------------------------------------

/// `A = L Lᵀ` for a symmetric positive-definite `A`, as the lower triangle.
fn cholesky(a: &[Vec<f64>]) -> Result<Vec<Vec<f64>>> {
    let n = a.len();
    let mut l = vec![vec![0.0_f64; n]; n];
    for i in 0..n {
        for j in 0..=i {
            let mut sum = a[i][j];
            for k in 0..j {
                sum -= l[i][k] * l[j][k];
            }
            if i == j {
                if !(sum > 0.0) {
                    return Err(GxtbError::InvalidInput(format!(
                        "Franck-Condon: the matrix A = 1 + J'^T J' is not positive definite \
                         (pivot {sum:e} at {i}); it is 1 + a Gram matrix and cannot be, so \
                         the Duschinsky transform handed in is not a valid one"
                    )));
                }
                l[i][j] = sum.sqrt();
            } else {
                l[i][j] = sum / l[j][j];
            }
        }
    }
    Ok(l)
}

/// `A⁻¹ y` from the Cholesky factor.
fn cholesky_solve(l: &[Vec<f64>], y: &[f64]) -> Vec<f64> {
    let n = l.len();
    let mut z = vec![0.0_f64; n];
    for i in 0..n {
        let mut sum = y[i];
        for k in 0..i {
            sum -= l[i][k] * z[k];
        }
        z[i] = sum / l[i][i];
    }
    let mut x = vec![0.0_f64; n];
    for i in (0..n).rev() {
        let mut sum = z[i];
        for k in (i + 1)..n {
            sum -= l[k][i] * x[k];
        }
        x[i] = sum / l[i][i];
    }
    x
}

/// `A⁻¹` from the Cholesky factor, column by column.
fn cholesky_inverse(l: &[Vec<f64>]) -> Vec<Vec<f64>> {
    let n = l.len();
    let mut inverse = vec![vec![0.0_f64; n]; n];
    for column in 0..n {
        let mut unit = vec![0.0_f64; n];
        unit[column] = 1.0;
        let solved = cholesky_solve(l, &unit);
        for row in 0..n {
            inverse[row][column] = solved[row];
        }
    }
    inverse
}

/// `ln |A|` from the Cholesky factor.
fn cholesky_log_determinant(l: &[Vec<f64>]) -> f64 {
    2.0 * l
        .iter()
        .enumerate()
        .map(|(i, row)| row[i].ln())
        .sum::<f64>()
}

// ---------------------------------------------------------------------------
// The Franck-Condon recursion
// ---------------------------------------------------------------------------

/// Gaussian common to the vacuum and finite-temperature overlap recursions.
struct OscillatorGaussian {
    ground_scale: Vec<f64>,
    rotation: Vec<Vec<f64>>,
    displacement: Vec<f64>,
    linear: Vec<f64>,
    quadratic: Vec<Vec<f64>>,
    vacuum: f64,
}

fn validate_transform_components(transform: &DuschinskyTransform) -> Result<()> {
    let nmodes = transform.ground_frequencies_cm.len();
    if nmodes == 0 {
        return Err(GxtbError::InvalidInput(
            "Franck-Condon: the transform carries no vibrational mode".into(),
        ));
    }
    if transform.excited_frequencies_cm.len() != nmodes
        || transform.displacement.len() != nmodes
        || transform.rotation.nrows() != nmodes
        || transform.rotation.ncols() != nmodes
    {
        return Err(GxtbError::DimensionMismatch {
            context: "Franck-Condon transform".into(),
            expected: format!(
                "{nmodes} frequencies and displacements, {nmodes} by {nmodes} rotation"
            ),
            actual: format!(
                "{} excited frequencies, {} displacements, {} by {} rotation",
                transform.excited_frequencies_cm.len(),
                transform.displacement.len(),
                transform.rotation.nrows(),
                transform.rotation.ncols()
            ),
        });
    }
    if transform
        .ground_frequencies_cm
        .iter()
        .chain(&transform.excited_frequencies_cm)
        .any(|&f| !f.is_finite() || f <= 0.0)
        || transform
            .displacement
            .iter()
            .chain(transform.rotation.data())
            .any(|x| !x.is_finite())
    {
        return Err(GxtbError::InvalidInput(
            "Franck-Condon requires positive finite frequencies and finite transform components"
                .into(),
        ));
    }
    if !transform.alignment_rmsd.is_finite() || transform.alignment_rmsd < 0.0 {
        return Err(GxtbError::InvalidInput(
            "Franck-Condon requires a finite nonnegative alignment RMSD".into(),
        ));
    }
    Ok(())
}

fn oscillator_gaussian(transform: &DuschinskyTransform) -> Result<OscillatorGaussian> {
    let nmodes = transform.ground_frequencies_cm.len();
    // The DIMENSIONLESS transform: x = J' q + delta.
    let sg: Vec<f64> = transform
        .ground_frequencies_cm
        .iter()
        .map(|&f| dimensionless_scale(f))
        .collect();
    let se: Vec<f64> = transform
        .excited_frequencies_cm
        .iter()
        .map(|&f| dimensionless_scale(f))
        .collect();
    let mut jp = vec![vec![0.0_f64; nmodes]; nmodes];
    for i in 0..nmodes {
        for j in 0..nmodes {
            jp[i][j] = sg[i] * transform.rotation[(i, j)] / se[j];
        }
    }
    let delta: Vec<f64> = transform
        .displacement
        .iter()
        .zip(&sg)
        .map(|(k, s)| s * k)
        .collect();

    // A = 1 + J'^T J',  b = J'^T delta.
    let mut a = vec![vec![0.0_f64; nmodes]; nmodes];
    for i in 0..nmodes {
        for j in 0..nmodes {
            let mut value = 0.0;
            for k in 0..nmodes {
                value += jp[k][i] * jp[k][j];
            }
            a[i][j] = value + if i == j { 1.0 } else { 0.0 };
        }
    }
    let b: Vec<f64> = (0..nmodes)
        .map(|i| (0..nmodes).map(|k| jp[k][i] * delta[k]).sum())
        .collect();
    let l = cholesky(&a)?;
    let a_inverse = cholesky_inverse(&l);
    let a_inverse_b = cholesky_solve(&l, &b);
    let log_determinant = cholesky_log_determinant(&l);

    // C = 2A^-1 - 1,  g = -sqrt(2) A^-1 b.
    let mut c = vec![vec![0.0_f64; nmodes]; nmodes];
    for i in 0..nmodes {
        for j in 0..nmodes {
            c[i][j] = 2.0 * a_inverse[i][j] - if i == j { 1.0 } else { 0.0 };
        }
    }
    let g: Vec<f64> = a_inverse_b
        .iter()
        .map(|value| -std::f64::consts::SQRT_2 * value)
        .collect();

    // f_0 = prod (w_g/w_e)^{1/4} * 2^{n/2} |A|^{-1/2} exp(-delta^2/2 + b^T A^-1 b / 2).
    let mut log_f0 = 0.25
        * transform
            .ground_frequencies_cm
            .iter()
            .zip(&transform.excited_frequencies_cm)
            .map(|(a, b)| (a / b).ln())
            .sum::<f64>();
    log_f0 += 0.5 * nmodes as f64 * std::f64::consts::LN_2;
    log_f0 -= 0.5 * log_determinant;
    let quadratic: f64 = 0.5 * b.iter().zip(&a_inverse_b).map(|(x, y)| x * y).sum::<f64>()
        - 0.5 * delta.iter().map(|d| d * d).sum::<f64>();
    let f0 = (log_f0 + quadratic).exp();

    Ok(OscillatorGaussian {
        ground_scale: sg,
        rotation: jp,
        displacement: delta,
        linear: g,
        quadratic: c,
        vacuum: f0,
    })
}

struct OccupationSpace {
    nmodes: usize,
    per_mode: usize,
    total: usize,
    count: usize,
}

impl OccupationSpace {
    /// Count the truncated space by multiplying its occupation generating
    /// polynomials. The count is monotone as modes are added.
    fn new(nmodes: usize, per_mode: usize, total: usize) -> Result<Self> {
        const MAX_EXPLICIT_STATES: usize = 1_000_000;
        let limit = || GxtbError::InvalidInput(format!(
            "the vibrational occupation space exceeds {MAX_EXPLICIT_STATES} explicit states; \
             reduce the per-mode or total quantum cutoff"
        ));
        let per_mode = per_mode.min(total);
        let total = total.min(nmodes.saturating_mul(per_mode));
        if total >= MAX_EXPLICIT_STATES {
            // Each excitation order through total contributes at least one state.
            return Err(limit());
        }
        let mut counts = vec![0usize; total + 1];
        let mut next = vec![0usize; total + 1];
        counts[0] = 1;
        let mut count = 1;
        for _ in 0..nmodes {
            let mut window = 0;
            count = 0;
            for order in 0..=total {
                window += counts[order];
                if order > per_mode {
                    window -= counts[order - per_mode - 1];
                }
                next[order] = window;
                count += window;
                if count > MAX_EXPLICIT_STATES {
                    return Err(limit());
                }
            }
            std::mem::swap(&mut counts, &mut next);
        }
        Ok(Self { nmodes, per_mode, total, count })
    }

    /// Enumerate by total quanta and then lexicographically. A state's only
    /// predecessor is obtained by lowering its first occupied mode.
    fn enumerate(&self) -> Vec<Vec<u8>> {
        let mut out = Vec::with_capacity(self.count);
        out.push(vec![0u8; self.nmodes]);
        let mut first = 0;
        for _ in 0..self.total {
            let last = out.len();
            let mut next = Vec::new();
            for state in &out[first..last] {
                let available = state.iter().position(|q| *q != 0).map_or(self.nmodes, |i| i + 1);
                for mode in 0..available {
                    if usize::from(state[mode]) < self.per_mode {
                        let mut raised = state.clone();
                        raised[mode] += 1;
                        next.push(raised);
                    }
                }
            }
            next.sort_unstable();
            out.extend(next);
            first = last;
        }
        debug_assert_eq!(out.len(), self.count);
        out
    }
}

/// The Franck–Condon spectrum of one electronic transition (module docs).
///
/// # Errors
/// Invalid truncation, broadening, or intensity options; incompatible
/// dimensions; nonpositive frequencies or nonfinite transform components;
/// or a mode map whose squared singular values differ from unity by more
/// than 1e-6. The harmonic normalization requires an isometric mode map.
/// A truncation with more than one million explicit occupations is refused
/// before listing any states.
pub fn franck_condon_spectrum(
    transform: &DuschinskyTransform,
    options: &FranckCondonOptions,
) -> Result<FranckCondonSpectrum> {
    let nmodes = transform.ground_frequencies_cm.len();
    if nmodes == 0 {
        return Err(GxtbError::InvalidInput(
            "Franck-Condon: the transform carries no vibrational mode".to_string(),
        ));
    }
    if options.max_quanta_per_mode == 0 || options.max_total_quanta == 0 {
        return Err(GxtbError::InvalidInput(
            "Franck-Condon: the truncation must allow at least one quantum (both \
             max_quanta_per_mode and max_total_quanta must be positive); a zero truncation \
             would report the 0-0 line as the whole band"
                .to_string(),
        ));
    }
    if !(options.broadening_cm > 0.0) || !options.broadening_cm.is_finite() {
        return Err(GxtbError::InvalidInput(format!(
            "Franck-Condon: the broadening must be positive and finite, got {}",
            options.broadening_cm
        )));
    }
    if options.max_quanta_per_mode.min(options.max_total_quanta) > usize::from(u8::MAX) {
        return Err(GxtbError::InvalidInput(
            "Franck-Condon occupations support at most 255 quanta in one mode".into(),
        ));
    }
    validate_transform_components(transform)?;
    if !options.origin_cm.is_finite()
        || !options.oscillator_strength.is_finite()
        || options.oscillator_strength < 0.0
        || !options.intensity_threshold.is_finite()
        || options.intensity_threshold < 0.0
        || !(0.0..=1.0).contains(&options.sum_rule_tolerance)
    {
        return Err(GxtbError::InvalidInput("Franck-Condon requires a finite origin, nonnegative finite strength and reporting threshold, and a sum rule tolerance in [0, 1]".into()));
    }
    let space = OccupationSpace::new(
        nmodes,
        options.max_quanta_per_mode,
        options.max_total_quanta,
    )?;
    let orthogonality_residual = check_mode_overlap(&transform.rotation)?;
    let mut log = crate::features::ReportLog::new();

    let OscillatorGaussian {
        linear: g,
        quadratic: c,
        vacuum: f0,
        ..
    } = oscillator_gaussian(transform)?;
    let states = space.enumerate();

    let mut amplitudes: std::collections::BTreeMap<Vec<u8>, f64> =
        std::collections::BTreeMap::new();
    amplitudes.insert(vec![0u8; nmodes], f0);
    // The states are ordered by total quanta, so `v` is complete before
    // `v + 1_k` is asked for.
    for state in &states {
        let total: usize = state.iter().map(|q| usize::from(*q)).sum();
        if total == 0 {
            continue;
        }
        // Raise along the LOWEST mode with a quantum: any choice gives the
        // same amplitude, and fixing one keeps the walk deterministic.
        let k = state
            .iter()
            .position(|q| *q > 0)
            .expect("a non-zero state has an occupied mode");
        let mut lowered = state.clone();
        lowered[k] -= 1;
        let v_k = f64::from(lowered[k]);
        let mut value = g[k] * amplitudes.get(&lowered).copied().unwrap_or(0.0);
        for (index, coefficient) in c[k].iter().enumerate() {
            if lowered[index] == 0 || *coefficient == 0.0 {
                continue;
            }
            let mut twice_lowered = lowered.clone();
            twice_lowered[index] -= 1;
            let quanta = f64::from(lowered[index]);
            value += coefficient
                * quanta.sqrt()
                * amplitudes.get(&twice_lowered).copied().unwrap_or(0.0);
        }
        amplitudes.insert(state.clone(), value / (v_k + 1.0).sqrt());
    }

    let mut sum_rule_fraction = 0.0_f64;
    let mut lines: Vec<VibronicLine> = Vec::new();
    for state in &states {
        let amplitude = amplitudes.get(state).copied().unwrap_or(0.0);
        let factor = amplitude * amplitude;
        sum_rule_fraction += factor;
        if factor < options.intensity_threshold {
            continue;
        }
        let wavenumber_cm = options.origin_cm
            + state
                .iter()
                .zip(&transform.excited_frequencies_cm)
                .map(|(&quanta, &frequency)| f64::from(quanta) * frequency)
                .sum::<f64>();
        lines.push(VibronicLine {
            quanta: state.clone(),
            wavenumber_cm,
            amplitude,
            franck_condon: factor,
            intensity: factor * options.oscillator_strength,
        });
    }
    lines.sort_by(|a, b| {
        b.franck_condon
            .partial_cmp(&a.franck_condon)
            .unwrap_or(std::cmp::Ordering::Equal)
    });

    log.say(String::new());
    log.say(format!(
        "Franck-Condon: {nmodes} mode(s), truncation v_i <= {} and sum v_i <= {} \
         ({} state(s) enumerated)",
        options.max_quanta_per_mode,
        options.max_total_quanta,
        states.len()
    ));
    log.say(format!(
        "  Duschinsky orthogonality residual = {:.3e} (max |(J^T J - 1)|, an IDENTITY of the \
         transform, MEASURED)",
        orthogonality_residual
    ));
    log.say(format!(
        "  Eckart-aligned mass-weighted RMSD = {:.6} amu^0.5 bohr",
        transform.alignment_rmsd
    ));
    log.say(format!(
        "  |<0|0>|^2 = {:.6e}; sum rule = {:.6} of the band captured by this truncation",
        f0 * f0,
        sum_rule_fraction
    ));
    let huang_rhys = transform.huang_rhys();
    let strongest: Vec<String> = huang_rhys
        .iter()
        .enumerate()
        .filter(|(_, s)| **s > 1.0e-3)
        .map(|(mode, s)| format!("{mode}:{s:.3}"))
        .collect();
    log.say(format!(
        "  Huang-Rhys factors (mode:S, > 1e-3) = [{}]",
        strongest.join(", ")
    ));
    if sum_rule_fraction < options.sum_rule_tolerance {
        log.warn(format!(
            "  WARNING: the truncation captured only {:.4} of the total Franck-Condon \
             intensity (sum rule = 1 in the complete limit), below the requested {:.4}. The \
             spectrum is not wrong, it is INCOMPLETE: raise max_quanta_per_mode / \
             max_total_quanta, and read every intensity as a fraction of the band rather \
             than of unity.",
            sum_rule_fraction, options.sum_rule_tolerance
        ));
    }
    if sum_rule_fraction > 1.0 + 1.0e-6 {
        log.warn(format!(
            "  WARNING: the sum rule came out at {sum_rule_fraction:.8}, ABOVE unity. That is \
             impossible for a set of overlaps with one normalized state, so it is a defect of \
             the recursion or of the transform handed in, not a truncation effect."
        ));
    }
    let (messages, warnings) = log.into_parts();
    Ok(FranckCondonSpectrum {
        options: options.clone(),
        duschinsky: DuschinskyTransform {
            orthogonality_residual,
            ..transform.clone()
        },
        lines,
        sum_rule_fraction,
        origin_franck_condon: f0 * f0,
        states_enumerated: states.len(),
        messages,
        warnings,
    })
}

impl FranckCondonSpectrum {
    /// The broadened vibronic spectrum as a self-describing text file, in the
    /// house style of `--ir-spectrum` / `--nmr-spectrum`: a header that says
    /// what the axis is, what the transform's truncation was, and what the
    /// intensity IS and is NOT, then the sticks, then the grid.
    ///
    /// # Errors
    /// A non-positive broadening (checked at construction, re-checked here so
    /// the writer is safe on a hand-built spectrum).
    pub fn export_text(&self, broadening_cm: f64, options: &FranckCondonOptions) -> Result<String> {
        if !(broadening_cm > 0.0) || !broadening_cm.is_finite() {
            return Err(GxtbError::InvalidInput(format!(
                "Franck-Condon export: the broadening must be positive and finite, got \
                 {broadening_cm}"
            )));
        }
        let mut metadata = options.clone();
        metadata.broadening_cm = self.options.broadening_cm;
        if metadata != self.options {
            return Err(GxtbError::InvalidInput(
                "export options differ from the settings used for these sticks".into(),
            ));
        }
        let mut out = String::new();
        out.push_str("# g-xTB Franck-Condon vibronic spectrum\n");
        out.push_str(&format!(
            "# axis: wavenumber / cm^-1 (0-0 origin placed at {:.4}); Gaussian broadening \
             sigma = {broadening_cm} cm^-1\n",
            options.origin_cm
        ));
        out.push_str(&format!(
            "# intensity IS the Franck-Condon factor |<0_g|v_e>|^2 scaled by the electronic \
             oscillator strength {:.6}\n",
            options.oscillator_strength
        ));
        out.push_str(
            "# intensity is NOT a cross-section: no nu or nu^3 frequency factor, no \
             Herzberg-Teller term (the electronic transition moment is taken constant over \
             the band), and no temperature - the initial state is the vibrationless ground \
             state\n",
        );
        out.push_str(&format!(
            "# truncation: max quanta per mode {}, max total quanta {}, {} state(s) \
             enumerated\n",
            options.max_quanta_per_mode, options.max_total_quanta, self.states_enumerated
        ));
        out.push_str(&format!(
            "# sum rule: {:.8} of the band captured (1 in the complete limit); |<0|0>|^2 = \
             {:.8e}\n",
            self.sum_rule_fraction, self.origin_franck_condon
        ));
        out.push_str(&format!(
            "# Duschinsky: orthogonality residual {:.3e}; Eckart-aligned mass-weighted RMSD \
             {:.6} amu^0.5 bohr\n",
            self.duschinsky.orthogonality_residual, self.duschinsky.alignment_rmsd
        ));
        out.push_str(&format!(
            "# sticks: {} above the reporting threshold {:.1e}\n",
            self.lines.len(),
            options.intensity_threshold
        ));
        out.push_str("# stick columns: index  wavenumber/cm^-1  FC_factor  intensity  quanta\n");
        for (index, line) in self.lines.iter().enumerate() {
            let quanta: Vec<String> = line
                .quanta
                .iter()
                .enumerate()
                .filter(|(_, q)| **q > 0)
                .map(|(mode, q)| format!("{q}_{mode}"))
                .collect();
            out.push_str(&format!(
                "# stick {} {:.4} {:.8e} {:.8e} [{}]\n",
                index + 1,
                line.wavenumber_cm,
                line.franck_condon,
                line.intensity,
                if quanta.is_empty() {
                    "0-0".to_string()
                } else {
                    quanta.join(" ")
                }
            ));
        }
        if self.lines.is_empty() {
            out.push_str("# grid: no stick above the threshold; nothing to broaden\n");
            return Ok(out);
        }
        let lowest = self
            .lines
            .iter()
            .map(|line| line.wavenumber_cm)
            .fold(f64::INFINITY, f64::min);
        let highest = self
            .lines
            .iter()
            .map(|line| line.wavenumber_cm)
            .fold(f64::NEG_INFINITY, f64::max);
        let start = lowest - 5.0 * broadening_cm;
        let stop = highest + 5.0 * broadening_cm;
        out.push_str(
            "# grid: wavenumber/cm^-1  intensity (sum_k I_k exp(-(x-x_k)^2 / (2 sigma^2)))\n",
        );
        // Eight intervals per standard deviation keep a narrow peak resolved.
        let intervals = ((stop - start) / broadening_cm * 8.0).ceil();
        if !intervals.is_finite() || intervals > 1_000_000.0 || stop <= start {
            return Err(GxtbError::InvalidInput(format!(
                "Franck-Condon grid requires {intervals} intervals for width {broadening_cm} cm^-1 (maximum 1000000); check the axis and width"
            )));
        }
        let points = (intervals as usize).max(1000);
        for point in 0..=points {
            let x = start + (stop - start) * point as f64 / points as f64;
            let value: f64 = self
                .lines
                .iter()
                .map(|line| {
                    let d = (x - line.wavenumber_cm) / broadening_cm;
                    line.intensity * (-0.5 * d * d).exp()
                })
                .sum();
            out.push_str(&format!("{x:.16e} {value:.10e}\n"));
        }
        Ok(out)
    }
}
