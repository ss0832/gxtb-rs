// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Direction-resolved acoustic changes: the Christoffel matrix, its three
//! branches with their polarizations, the solid-angle averages and the
//! Debye temperature that follows from them (design §18.2, route derived elastic quantities).
//!
//! ```text
//!   Γ_ik(n̂) = C_ijkl n̂_j n̂_l          (Eh/bohr³, the ACOUSTIC STIFFNESS)
//!   ρ v² = eigenvalue of Γ,  polarization p = its eigenvector
//! ```
//!
//! Closed-form algebra on a `C` that someone else produced — no SCF and no
//! response solve of its own. What the module owes the reader is therefore
//! not accuracy but PROVENANCE and HONESTY about three things that are easy
//! to get wrong.
//!
//! # 1. Which `C` each velocity was built from — always stated
//!
//! [`ChristoffelSource`] travels on every result and is printed by every
//! surface: which route produced the tensor (the analytic `2n+1` second
//! derivative or the finite-difference cross gate), clamped or relaxed ion,
//! and how far the reference is from `σ = 0`. A velocity is a property of a
//! tensor, and two tensors of the same crystal that differ by their ion
//! treatment give different velocities; saying "the sound velocity of NaCl"
//! without saying which is how a number becomes untraceable.
//!
//! # 2. Acoustics in the current configuration
//!
//! The wave vector, mass density and Cauchy stress refer to the same cell.
//! For a rank-one perturbation of its deformation gradient the acoustic
//! stiffness is the Hessian of the energy per current reference volume.
//! With Green strain E = (FᵀF − I)/2 and H = p ⊗ n, its quadratic form is
//! Cᴳ[sym H, sym H] + σ : HᵀH. A positive stress denotes tension.
//! The analytic backend differentiates energy along symmetric F − I. The
//! stress-difference backend differentiates Cauchy stress. Their geometric
//! terms are removed before forming the rank-one Hessian. A supplied finite
//! engineering strain deforms the crystal before recalculating both tensors.
//!
//! See Shams, Destrade and Ogden, Wave Motion 48 (2011) 552–567,
//! <https://www.sciencedirect.com/science/article/pii/S0165212511000436>.
//!
//! # 3. Quasi-longitudinal is MEASURED, not assumed
//!
//! Only in an isotropic medium (or along a symmetry axis) is the fastest
//! branch the longitudinal one. Off-axis the three branches are quasi-modes
//! and the label belongs to the polarization, so each branch carries
//! `|p̂·n̂|` ([`ChristoffelBranch::longitudinal_projection`]) and the branch
//! with the LARGEST projection is the quasi-longitudinal one — by measurement,
//! not by taking the largest eigenvalue. The two numbers usually agree; where
//! they do not, the result says so
//! ([`ChristoffelDirection::fastest_is_quasi_longitudinal`]).
//!
//! Degeneracy is measured too: inside a degenerate multiplet the eigenvectors
//! are defined only up to a rotation, so `|p̂·n̂|` for its members is an
//! artefact of the eigensolver. [`ChristoffelDirection::degeneracy_gap`] is
//! the smallest relative gap, and the report says when a labelling falls
//! inside one.
//!
//! # 4. An unstable direction is REPORTED, never clamped
//!
//! A non-positive Christoffel eigenvalue means the crystal lowers its energy
//! under that acoustic wave: there is no real velocity to print. The branch's
//! `velocity_m_per_s` is then `None` (its `stiffness` keeps the negative
//! number so the size of the instability is readable), and the solid-angle
//! averages are WITHHELD for the whole sphere — an average over the directions
//! that happened to be stable would be a number about a subset nobody chose.
//! This mirrors [`super::moduli::ElasticModuli::moduli`], which withholds the
//! bulk modulus of a Born-unstable cell for the same reason.

use crate::elastic::moduli::AU_VELOCITY_M_PER_S;
use crate::elastic::{EH_PER_BOHR3_TO_GPA, ElasticConstants};
use crate::error::{GxtbError, Result};

/// Default polar sample count of the solid-angle average; the azimuthal count
/// is twice this. `24 × 48 = 1152` directions, which the convergence measure
/// on the gate fixtures puts below `1e-4` relative against half that.
pub const DEFAULT_POLAR_SAMPLES: usize = 24;

/// Relative gap below which two Christoffel eigenvalues are called degenerate,
/// so the polarization labelling inside the pair is an eigensolver artefact
/// rather than physics.
pub const DEGENERACY_TOLERANCE: f64 = 1.0e-6;

/// Relative stress threshold for reporting the domain of unstressed bulk moduli.
pub const BASE_STRESS_WARN_FRACTION: f64 = 1.0e-3;

/// Which branch a polarization says this is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BranchCharacter {
    /// `|p̂·n̂|` is the largest of the three — the quasi-longitudinal branch.
    QuasiLongitudinal,
    /// The other two.
    QuasiTransverse,
}

impl BranchCharacter {
    /// A short label for reports.
    pub fn label(self) -> &'static str {
        match self {
            Self::QuasiLongitudinal => "quasi-L",
            Self::QuasiTransverse => "quasi-T",
        }
    }
}

/// One acoustic branch along one propagation direction.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ChristoffelBranch {
    /// The Christoffel eigenvalue `ρv²` (Eh/bohr³). KEPT even when negative:
    /// its magnitude is how unstable the direction is.
    pub stiffness: f64,
    /// `√(stiffness/ρ)` in m/s, or `None` when `stiffness ≤ 0` — an unstable
    /// direction has no real velocity and none is invented.
    pub velocity_m_per_s: Option<f64>,
    /// The polarization eigenvector, unit length. Its overall sign is the
    /// eigensolver's deterministic convention and carries no physics.
    pub polarization: [f64; 3],
    /// `|p̂·n̂| ∈ [0, 1]`: 1 is purely longitudinal, 0 purely transverse.
    pub longitudinal_projection: f64,
    /// Which branch this is, decided by [`Self::longitudinal_projection`].
    pub character: BranchCharacter,
}

/// The three branches along one direction, plus what the labelling is worth.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ChristoffelDirection {
    /// The propagation direction, normalized.
    pub direction: [f64; 3],
    /// The branches, DESCENDING in `stiffness` (so `[0]` is the fastest).
    pub branches: [ChristoffelBranch; 3],
    /// Every branch has a positive stiffness.
    pub stable: bool,
    /// Smallest `|λ_i − λ_j| / max|λ|` over the three pairs. Below
    /// [`DEGENERACY_TOLERANCE`] the polarizations of the close pair span a
    /// plane and their individual `|p̂·n̂|` values are arbitrary.
    pub degeneracy_gap: f64,
    /// Whether the FASTEST branch is also the quasi-longitudinal one. False is
    /// not an error — it is the statement that the usual shortcut (take the
    /// largest eigenvalue as longitudinal) would have mislabelled this
    /// direction.
    pub fastest_is_quasi_longitudinal: bool,
}

impl ChristoffelDirection {
    /// The quasi-longitudinal branch.
    pub fn quasi_longitudinal(&self) -> &ChristoffelBranch {
        self.branches
            .iter()
            .find(|branch| branch.character == BranchCharacter::QuasiLongitudinal)
            .expect("exactly one branch is labelled quasi-longitudinal")
    }

    /// The two quasi-transverse branches, in the order they appear.
    pub fn quasi_transverse(&self) -> Vec<&ChristoffelBranch> {
        self.branches
            .iter()
            .filter(|branch| branch.character == BranchCharacter::QuasiTransverse)
            .collect()
    }
}

/// The solid-angle averages over a fixed direction grid.
#[derive(Debug, Clone)]
pub struct ChristoffelAverages {
    /// Polar sample count.
    pub polar_samples: usize,
    /// Azimuthal sample count (`2 × polar`).
    pub azimuthal_samples: usize,
    /// `⟨v_quasi-L⟩` over the sphere, m/s.
    pub mean_longitudinal: f64,
    /// `⟨v⟩` over BOTH quasi-transverse branches and the sphere, m/s.
    pub mean_transverse: f64,
    /// `v_m = [⅓⟨Σ_i v_i⁻³⟩]^{−1/3}`, m/s — the anisotropic Debye velocity,
    /// of which `moduli::AcousticProperties::average` is the isotropic special
    /// case. The two agreeing on an isotropic tensor is a real two-route gate.
    pub debye_velocity: f64,
    /// `Θ_D = (ħ/k_B)(6π²n)^{1/3} v_m`, K.
    pub debye_temperature: f64,
    /// `|v_m(grid) − v_m(half grid)| / v_m` — a quadrature convergence diagnostic,
    /// MEASURED rather than asserted, so a caller can see whether the grid was
    /// enough.
    pub grid_convergence: f64,
}

/// Everything a surface needs, including where the tensor came from.
#[derive(Debug, Clone)]
pub struct ChristoffelReport {
    /// The provenance of `C` — printed by every surface.
    pub source: ChristoffelSource,
    /// Convergence of the source tensor. An independently supplied tensor has no solver verdict.
    pub converged: Option<bool>,
    /// Numerical provenance of the source solves, when known.
    pub provenance: Option<crate::response::perturbation::Provenance>,
    /// Cauchy stress used by the wave operator, in Eh/bohr³.
    pub base_stress: [[f64; 3]; 3],
    /// Engineering strain applied before evaluating this report, when requested.
    pub applied_strain: Option<[f64; 6]>,
    /// The named high-symmetry directions, in the order requested.
    pub directions: Vec<ChristoffelDirection>,
    /// The labels of `directions`, same length.
    pub direction_labels: Vec<String>,
    /// The solid-angle averages; `None` when any sampled direction is
    /// unstable (module docs, point 4).
    pub averages: Option<ChristoffelAverages>,
    /// Directions of the sphere grid whose Christoffel matrix was not positive
    /// definite, with the offending eigenvalue (Eh/bohr³). Empty when stable.
    pub unstable_directions: Vec<([f64; 3], f64)>,
    /// Every line a surface prints, in order.
    pub messages: Vec<String>,
    /// The subset that crossed a threshold.
    pub warnings: Vec<String>,
}

/// Where the `C` behind a set of velocities came from.
///
/// This is a VALUE on the result, not a sentence in a doc comment, because the
/// same crystal gives different velocities under the clamped-ion and
/// relaxed-ion tensors and under a pre-stressed and a relaxed reference.
#[derive(Debug, Clone, PartialEq)]
pub struct ChristoffelSource {
    /// How `C` was obtained, e.g. `"analytic 2n+1 (strain response)"` or
    /// `"central differences of the analytic stress, step 1.0e-3"`.
    pub route: String,
    /// Clamped-ion or relaxed-ion.
    pub relaxed_ions: bool,
    /// `max |σ⁰|` of the reference (Eh/bohr³).
    pub base_stress_max: f64,
    /// `max |C_IJ|` (Eh/bohr³), the scale the base stress is judged against.
    pub stiffness_max: f64,
    /// Elastic order and the configuration used for the wave operator.
    pub order: &'static str,
}

impl ChristoffelSource {
    /// Maximum absolute reference stress divided by the maximum stiffness.
    pub fn base_stress_fraction(&self) -> f64 {
        if self.stiffness_max > 0.0 {
            self.base_stress_max / self.stiffness_max
        } else {
            f64::INFINITY
        }
    }

    /// One line naming the tensor, for every surface to print verbatim.
    pub fn label(&self) -> String {
        format!(
            "C = {} ({}-ion, {}); base stress max {:.3e} Eh/bohr^3 = {:.2e} of max |C|",
            self.route,
            if self.relaxed_ions {
                "relaxed"
            } else {
                "clamped"
            },
            self.order,
            self.base_stress_max,
            self.base_stress_fraction()
        )
    }
}

/// `C_ijkl` from the Voigt matrix in the ENGINEERING shear convention.
///
/// The Voigt map sends `(i,i) → i` and the off-diagonal pairs to `3,4,5`; in
/// the engineering convention the shear COLUMNS already carry the factor of
/// two that `γ = 2ε` introduces, so the full tensor is read off with NO extra
/// factor — this crate's `C_44` is `C_2323`. Getting it wrong moves every
/// transverse velocity by `√2`.
fn full_tensor(voigt: &[[f64; 6]; 6]) -> [[[[f64; 3]; 3]; 3]; 3] {
    const VOIGT: [[usize; 3]; 3] = [[0, 5, 4], [5, 1, 3], [4, 3, 2]];
    let mut out = [[[[0.0f64; 3]; 3]; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            for k in 0..3 {
                for l in 0..3 {
                    let a = VOIGT[i][j];
                    let b = VOIGT[k][l];
                    out[i][j][k][l] = 0.5 * (voigt[a][b] + voigt[b][a]);
                }
            }
        }
    }
    out
}

/// Eigenvalues and eigenvectors of a symmetric 3×3, ascending.
fn symmetric_eigen_3(g: &[[f64; 3]; 3]) -> Result<(Vec<f64>, Vec<[f64; 3]>)> {
    let mut m = crate::matrix::Matrix::zeros(3, 3);
    let mut identity = crate::matrix::Matrix::zeros(3, 3);
    for i in 0..3 {
        identity[(i, i)] = 1.0;
        for j in 0..3 {
            m[(i, j)] = 0.5 * (g[i][j] + g[j][i]);
        }
    }
    let eigen = crate::scf::generalized_symmetric_eigen(&m, &identity)?;
    let vectors = (0..3)
        .map(|mode| {
            [
                eigen.vectors[(0, mode)],
                eigen.vectors[(1, mode)],
                eigen.vectors[(2, mode)],
            ]
        })
        .collect();
    Ok((eigen.values.to_vec(), vectors))
}

/// The Christoffel matrix `Γ_ik = C_ijkl n̂_j n̂_l` (Eh/bohr³) along `n̂`.
fn christoffel_matrix(full: &[[[[f64; 3]; 3]; 3]; 3], n: [f64; 3]) -> [[f64; 3]; 3] {
    let mut gamma = [[0.0f64; 3]; 3];
    for (i, row) in gamma.iter_mut().enumerate() {
        for (k, entry) in row.iter_mut().enumerate() {
            let mut sum = 0.0;
            for j in 0..3 {
                for l in 0..3 {
                    sum += full[i][j][k][l] * n[j] * n[l];
                }
            }
            *entry = sum;
        }
    }
    gamma
}

/// Normalize a direction, refusing the zero vector and any non-finite entry.
fn unit(direction: [f64; 3]) -> Result<[f64; 3]> {
    if direction.iter().any(|value| !value.is_finite()) {
        return Err(GxtbError::InvalidInput(
            "the propagation direction has a non-finite component".to_string(),
        ));
    }
    let scale = direction.iter().fold(0.0_f64, |largest, x| largest.max(x.abs()));
    if scale == 0.0 {
        return Err(GxtbError::InvalidInput(
            "the propagation direction must be a non-zero vector".to_string(),
        ));
    }
    let scaled = direction.map(|x| x / scale);
    let norm = scaled[0].hypot(scaled[1]).hypot(scaled[2]);
    Ok(scaled.map(|x| x / norm))
}

/// The three branches along one direction, with their polarizations and the
/// quasi-L / quasi-T labelling MEASURED from `|p̂·n̂|`.
///
/// `density_amu_per_bohr3` is the cell's mass density
/// ([`super::moduli::cell_densities`]).
///
/// # Errors
/// A non-finite `C`, a zero or non-finite direction, a non-positive density,
/// or an eigensolver failure. A NEGATIVE eigenvalue is NOT an error here: it
/// is reported on the branch (module docs, point 4).
pub fn christoffel_direction(
    constants: &ElasticConstants,
    density_amu_per_bohr3: f64,
    direction: [f64; 3],
) -> Result<ChristoffelDirection> {
    for (i, row) in constants.voigt.iter().enumerate() {
        for (j, value) in row.iter().enumerate() {
            if !value.is_finite() {
                return Err(GxtbError::InvalidInput(format!(
                    "the elastic tensor entry C[{i}][{j}] is not finite"
                )));
            }
        }
    }
    if !density_amu_per_bohr3.is_finite() || density_amu_per_bohr3 <= 0.0 {
        return Err(GxtbError::InvalidInput(
            "the mass density must be positive".to_string(),
        ));
    }
    let n = unit(direction)?;
    let density_au = density_amu_per_bohr3 * crate::anharmonic::vpt2::AMU_TO_ELECTRON_MASS;
    let full = full_tensor(&constants.voigt);
    let mut gamma = christoffel_matrix(&full, n);
    if !constants.strain_step.is_finite() || constants.strain_step < 0.0 {
        return Err(GxtbError::InvalidInput(
            "the elastic strain step must be finite and non-negative".into(),
        ));
    }
    let stress = &constants.base_stress;
    if !stress.iter().flatten().all(|x| x.is_finite()) {
        return Err(GxtbError::InvalidInput(
            "the reference Cauchy stress must be finite".into(),
        ));
    }
    let sigma = |i: usize, j: usize| 0.5 * (stress[i][j] + stress[j][i]);
    let traction: [f64; 3] = std::array::from_fn(|i| (0..3).map(|j| sigma(i, j) * n[j]).sum());
    let normal: f64 = (0..3).map(|i| traction[i] * n[i]).sum();
    for i in 0..3 {
        for k in 0..3 {
            let diagonal = if i == k { normal } else { 0.0 };
            gamma[i][k] += if constants.strain_step == 0.0 {
                // Along symmetric F-I the supplied Hessian already includes
                // σ : (sym H)². Replace it by σ : HᵀH for H = p ⊗ n.
                (3.0 * diagonal - sigma(i, k) - n[i] * traction[k] - traction[i] * n[k]) / 4.0
            } else {
                // The symmetrized Cauchy tangent also includes changes in
                // current area and volume. Under hydrostatic stress these
                // terms give the acoustic stiffness directly.
                (diagonal - sigma(i, k)) / 2.0
            };
        }
    }
    let (values, vectors) = symmetric_eigen_3(&gamma)?;

    // Descending in stiffness, with a stable tie-break so a degenerate pair
    // does not depend on the eigensolver's output order.
    let mut order: Vec<usize> = (0..3).collect();
    order.sort_by(|a, b| {
        values[*b]
            .partial_cmp(&values[*a])
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(a.cmp(b))
    });

    let mut stiffness = [0.0f64; 3];
    let mut polarization = [[0.0f64; 3]; 3];
    let mut projection = [0.0f64; 3];
    for (slot, &index) in order.iter().enumerate() {
        stiffness[slot] = values[index];
        polarization[slot] = vectors[index];
        let dot = polarization[slot][0] * n[0]
            + polarization[slot][1] * n[1]
            + polarization[slot][2] * n[2];
        projection[slot] = dot.abs();
    }

    // The label follows the POLARIZATION, not the eigenvalue order.
    let mut longitudinal_slot = 0usize;
    for slot in 1..3 {
        if projection[slot] > projection[longitudinal_slot] {
            longitudinal_slot = slot;
        }
    }

    let scale = stiffness
        .iter()
        .fold(0.0f64, |acc, value| acc.max(value.abs()));
    let mut degeneracy_gap = f64::INFINITY;
    for a in 0..3 {
        for b in (a + 1)..3 {
            let gap = (stiffness[a] - stiffness[b]).abs();
            let relative = if scale > 0.0 { gap / scale } else { gap };
            if relative < degeneracy_gap {
                degeneracy_gap = relative;
            }
        }
    }

    let branches = std::array::from_fn(|slot| {
        let velocity = if stiffness[slot] > 0.0 {
            Some((stiffness[slot] / density_au).sqrt() * AU_VELOCITY_M_PER_S)
        } else {
            None
        };
        ChristoffelBranch {
            stiffness: stiffness[slot],
            velocity_m_per_s: velocity,
            polarization: polarization[slot],
            longitudinal_projection: projection[slot],
            character: if slot == longitudinal_slot {
                BranchCharacter::QuasiLongitudinal
            } else {
                BranchCharacter::QuasiTransverse
            },
        }
    });
    let stable = stiffness.iter().all(|value| *value > 0.0);
    Ok(ChristoffelDirection {
        direction: n,
        branches,
        stable,
        degeneracy_gap,
        fastest_is_quasi_longitudinal: longitudinal_slot == 0,
    })
}

/// The fixed solid-angle grid: `polar × 2·polar` midpoints, uniform in
/// `cos θ` and `φ`, so every point carries the SAME weight and the average is
/// a plain ordered mean.
///
/// Uniform in `cos θ` (not in `θ`) is what makes the weights equal; a grid
/// uniform in `θ` would over-sample the poles and the "average" would be an
/// average over a different measure than the solid angle it claims.
fn sphere_grid(polar: usize) -> Vec<[f64; 3]> {
    let azimuthal = 2 * polar;
    let mut out = Vec::with_capacity(polar * azimuthal);
    for i in 0..polar {
        let cos_theta = -1.0 + 2.0 * (i as f64 + 0.5) / polar as f64;
        let sin_theta = (1.0 - cos_theta * cos_theta).max(0.0).sqrt();
        for j in 0..azimuthal {
            let phi = 2.0 * std::f64::consts::PI * (j as f64 + 0.5) / azimuthal as f64;
            out.push([sin_theta * phi.cos(), sin_theta * phi.sin(), cos_theta]);
        }
    }
    out
}

/// The solid-angle averages on one grid, or the unstable directions it found.
///
/// `Ok(Err(unstable))` is not a shape this crate uses, so the two outcomes are
/// returned together: `averages` is `None` exactly when `unstable` is
/// non-empty.
fn averages_on_grid(
    constants: &ElasticConstants,
    density_amu_per_bohr3: f64,
    number_density: f64,
    polar: usize,
) -> Result<(Option<(f64, f64, f64, f64)>, Vec<([f64; 3], f64)>)> {
    let grid = sphere_grid(polar);
    let mut unstable = Vec::new();
    // Ordered accumulation over a FIXED grid: the mean is bit-identical at any
    // thread count because there is no reduction to reorder.
    let mut sum_longitudinal = 0.0f64;
    let mut sum_transverse = 0.0f64;
    let mut sum_inverse_cube = 0.0f64;
    for &n in &grid {
        let resolved = christoffel_direction(constants, density_amu_per_bohr3, n)?;
        if !resolved.stable {
            let worst = resolved
                .branches
                .iter()
                .map(|branch| branch.stiffness)
                .fold(f64::INFINITY, f64::min);
            unstable.push((n, worst));
            continue;
        }
        for branch in &resolved.branches {
            let velocity = branch
                .velocity_m_per_s
                .expect("a stable direction has three real velocities");
            match branch.character {
                BranchCharacter::QuasiLongitudinal => sum_longitudinal += velocity,
                BranchCharacter::QuasiTransverse => sum_transverse += velocity,
            }
            sum_inverse_cube += 1.0 / velocity.powi(3);
        }
    }
    if !unstable.is_empty() {
        return Ok((None, unstable));
    }
    let points = grid.len() as f64;
    let mean_longitudinal = sum_longitudinal / points;
    // Two quasi-transverse branches per direction.
    let mean_transverse = sum_transverse / (2.0 * points);
    let debye_velocity = (sum_inverse_cube / (3.0 * points)).powf(-1.0 / 3.0);
    // ħ = 1 in atomic units, so (6π²n)^{1/3} v is already an energy in Eh.
    let debye_temperature = (6.0 * std::f64::consts::PI.powi(2)).cbrt()
        * number_density.cbrt()
        * (debye_velocity / AU_VELOCITY_M_PER_S)
        / crate::scf::KT_PER_KELVIN;
    Ok((
        Some((
            mean_longitudinal,
            mean_transverse,
            debye_velocity,
            debye_temperature,
        )),
        Vec::new(),
    ))
}

/// The solid-angle averages and the Debye temperature they imply.
///
/// The same average is computed on a half-resolution grid and the relative
/// change is reported as [`ChristoffelAverages::grid_convergence`]. This is a
/// convergence diagnostic. Bounds on integration error require an independent
/// reference or control of the unresolved angular variation.
///
/// # Errors
/// Everything [`christoffel_direction`] refuses; a non-positive number
/// density; a polar count below 4 (a grid too coarse to mean anything).
pub fn christoffel_averages(
    constants: &ElasticConstants,
    density_amu_per_bohr3: f64,
    number_density: f64,
    polar_samples: usize,
) -> Result<(Option<ChristoffelAverages>, Vec<([f64; 3], f64)>)> {
    if !(number_density.is_finite() && number_density > 0.0) {
        return Err(GxtbError::InvalidInput(
            "the number density must be positive and finite".to_string(),
        ));
    }
    if polar_samples < 4 {
        return Err(GxtbError::InvalidInput(format!(
            "the Christoffel solid-angle average needs at least 4 polar samples, got \
             {polar_samples}"
        )));
    }
    let (fine, unstable) = averages_on_grid(
        constants,
        density_amu_per_bohr3,
        number_density,
        polar_samples,
    )?;
    let Some((mean_longitudinal, mean_transverse, debye_velocity, debye_temperature)) = fine else {
        return Ok((None, unstable));
    };
    let (coarse, _) = averages_on_grid(
        constants,
        density_amu_per_bohr3,
        number_density,
        polar_samples / 2,
    )?;
    let grid_convergence = match coarse {
        Some((_, _, coarse_debye, _)) if debye_velocity != 0.0 => {
            (debye_velocity - coarse_debye).abs() / debye_velocity
        }
        // A coarse grid that found an instability the fine one did not is
        // itself information, but it is not a convergence measure.
        _ => f64::NAN,
    };
    Ok((
        Some(ChristoffelAverages {
            polar_samples,
            azimuthal_samples: 2 * polar_samples,
            mean_longitudinal,
            mean_transverse,
            debye_velocity,
            debye_temperature,
            grid_convergence,
        }),
        Vec::new(),
    ))
}

/// The high-symmetry directions every report resolves, with their labels.
pub const NAMED_DIRECTIONS: [(&str, [f64; 3]); 4] = [
    ("[100]", [1.0, 0.0, 0.0]),
    ("[010]", [0.0, 1.0, 0.0]),
    ("[110]", [1.0, 1.0, 0.0]),
    ("[111]", [1.0, 1.0, 1.0]),
];

/// Assemble the report from a `C` the caller already has.
///
/// Kept separate from the driver below so a caller who already computed `C`
/// (the `--elastic-moduli` route does) pays for it once, and so the tests can
/// feed a constructed tensor.
///
/// # Errors
/// Everything [`christoffel_direction`] and [`christoffel_averages`] refuse.
pub fn christoffel_report_from_constants(
    constants: &ElasticConstants,
    source: ChristoffelSource,
    density_amu_per_bohr3: f64,
    number_density: f64,
    polar_samples: usize,
    extra_directions: &[([f64; 3], String)],
) -> Result<ChristoffelReport> {
    let mut log = crate::features::ReportLog::new();
    log.say(String::new());
    log.say("Christoffel acoustic changes (direction-resolved)".to_string());
    log.say(format!("  source: {}", source.label()));
    log.say(format!(
        "  reference Cauchy stress (Eh/bohr^3): {:?}",
        constants.base_stress
    ));
    log.say("  Birch initial-stress correction applied in the current cell; tensile stress is positive.".to_string());

    let mut directions = Vec::new();
    let mut direction_labels = Vec::new();
    for (label, axis) in NAMED_DIRECTIONS {
        directions.push(christoffel_direction(
            constants,
            density_amu_per_bohr3,
            axis,
        )?);
        direction_labels.push(label.to_string());
    }
    for (axis, label) in extra_directions {
        directions.push(christoffel_direction(
            constants,
            density_amu_per_bohr3,
            *axis,
        )?);
        direction_labels.push(label.clone());
    }

    for (resolved, label) in directions.iter().zip(direction_labels.iter()) {
        let mut cells = Vec::new();
        for branch in &resolved.branches {
            let velocity = match branch.velocity_m_per_s {
                Some(value) => format!("{value:8.1}"),
                None => "UNSTABLE".to_string(),
            };
            cells.push(format!(
                "{} {} (|p.n| {:.3})",
                branch.character.label(),
                velocity,
                branch.longitudinal_projection
            ));
        }
        log.say(format!("  {label:6}: {}", cells.join(" | ")));
        if !resolved.stable {
            let worst = resolved
                .branches
                .iter()
                .map(|branch| branch.stiffness)
                .fold(f64::INFINITY, f64::min);
            log.warn(format!(
                "WARNING [christoffel] {label}: the Christoffel matrix has a non-positive \
                 eigenvalue {:.6e} Eh/bohr^3 ({:.3} GPa). The crystal lowers its energy under \
                 that acoustic wave, so no velocity exists along it and none is printed",
                worst,
                worst * EH_PER_BOHR3_TO_GPA
            ));
        }
        if resolved.degeneracy_gap < DEGENERACY_TOLERANCE {
            log.say(format!(
                "  {label:6}: two branches are degenerate to {:.2e} relative — their \
                 polarizations span a plane, so the |p.n| split BETWEEN them is an \
                 eigensolver artefact, not physics",
                resolved.degeneracy_gap
            ));
        } else if !resolved.fastest_is_quasi_longitudinal {
            log.say(format!(
                "  {label:6}: the FASTEST branch is not the quasi-longitudinal one — the \
                 usual shortcut of calling the largest eigenvalue longitudinal would have \
                 mislabelled this direction"
            ));
        }
    }

    let (averages, unstable_directions) = christoffel_averages(
        constants,
        density_amu_per_bohr3,
        number_density,
        polar_samples,
    )?;
    match &averages {
        Some(averages) => {
            log.say(format!(
                "  solid-angle averages over {}x{} directions: <v_quasi-L> {:.1}, \
                 <v_quasi-T> {:.1} m/s",
                averages.polar_samples,
                averages.azimuthal_samples,
                averages.mean_longitudinal,
                averages.mean_transverse
            ));
            log.say(format!(
                "  Debye velocity v_m = {:.1} m/s (anisotropic average of 1/v^3), \
                 Theta_D = {:.1} K",
                averages.debye_velocity, averages.debye_temperature
            ));
            log.say(format!(
                "  grid convergence: |v_m(fine) - v_m(half)| / v_m = {:.3e}",
                averages.grid_convergence
            ));
        }
        None => {
            log.warn(format!(
                "WARNING [christoffel] the solid-angle averages are WITHHELD: {} of the \
                 sampled directions have a non-positive Christoffel eigenvalue (worst {:.6e} \
                 Eh/bohr^3). An average over the stable subset would be a number about a set \
                 nobody chose",
                unstable_directions.len(),
                unstable_directions
                    .iter()
                    .map(|(_, value)| *value)
                    .fold(f64::INFINITY, f64::min)
            ));
        }
    }

    let (messages, warnings) = log.into_parts();
    Ok(ChristoffelReport {
        source,
        converged: None,
        provenance: None,
        base_stress: constants.base_stress,
        applied_strain: None,
        directions,
        direction_labels,
        averages,
        unstable_directions,
        messages,
        warnings,
    })
}

/// Options of the driver below.
#[derive(Debug, Clone)]
pub struct ChristoffelOptions {
    /// Polar sample count of the solid-angle grid (azimuthal is twice it).
    pub polar_samples: usize,
    /// Take the finite-difference cross-gate tensor instead of the analytic
    /// `2n+1` one. The analytic route is the default and falls back with the
    /// reason PRINTED when it refuses a configuration — never silently.
    pub finite_difference: bool,
    /// Extra propagation directions beyond [`NAMED_DIRECTIONS`], with labels.
    pub directions: Vec<([f64; 3], String)>,
    /// Engineering strain (xx, yy, zz, yz, xz, xy) applied to the input cell
    /// and positions before evaluating the current tangent and mass density.
    pub strain: Option<[f64; 6]>,
}

impl Default for ChristoffelOptions {
    fn default() -> Self {
        Self {
            polar_samples: DEFAULT_POLAR_SAMPLES,
            finite_difference: false,
            directions: Vec::new(),
            strain: None,
        }
    }
}

/// Compute `C`, then everything that follows from it — the ONE entry point
/// behind the CLI, Python and ASE surfaces (design §11c).
///
/// The route decision is the SAME screen `--elastic` uses
/// ([`crate::elastic::analytic_route_blocker`]), so the two cannot disagree
/// about which cells take the analytic tensor, and the reason for any fallback
/// travels into [`ChristoffelSource::route`] rather than being dropped.
///
/// # Errors
/// A molecule, an invalid deformation or an error from the elastic or angular solve.
pub fn christoffel_report(
    calculator: &crate::calculator::GxtbCalculator,
    molecule: &crate::Molecule,
    scf_options: &crate::integrals::GeneratedScfOptions,
    elastic_options: &crate::elastic::ElasticOptions,
    options: &ChristoffelOptions,
) -> Result<ChristoffelReport> {
    let cell = molecule.cell().ok_or_else(|| {
        GxtbError::InvalidInput(
            "Christoffel velocities need a periodic input (a cell): the wave equation is \
             solved against a mass DENSITY, and the volume of a molecule is a convention \
             rather than a quantity"
                .to_string(),
        )
    })?;
    crate::periodic::reduced::require_bulk(cell, "Christoffel velocities")?;
    let deformed;
    let molecule = if let Some(strain) = options.strain {
        if !strain.iter().all(|x| x.is_finite()) {
            return Err(GxtbError::InvalidInput(
                "applied engineering strain must be finite".into(),
            ));
        }
        let tensor =
            crate::response::strain_frame::StrainBasis::Engineering.tensor_from_voigt(&strain);
        let mut gradient = tensor;
        for (i, row) in gradient.iter_mut().enumerate() {
            row[i] += 1.0;
        }
        let determinant = crate::molecule::dot(
            gradient[0],
            crate::periodic::lattice::cross(gradient[1], gradient[2]),
        );
        if !determinant.is_finite() || determinant <= 0.0 {
            return Err(GxtbError::InvalidInput(
                "applied strain must preserve a positive volume ratio".into(),
            ));
        }
        deformed = crate::elastic::strained_molecule(molecule, &tensor)?;
        &deformed
    } else {
        molecule
    };
    let blocker = if options.finite_difference {
        Some("--christoffel-fd was requested".to_string())
    } else {
        crate::elastic::analytic_route_blocker(molecule, scf_options)
    };
    let evaluated = crate::elastic::evaluate_elastic_tensor(
        calculator,
        molecule,
        scf_options,
        elastic_options,
        blocker.is_some(),
    )?;
    let route = match &blocker {
        None => "the analytic 2n+1 second derivative (strain response)".to_string(),
        Some(reason) => format!(
            "central differences of the analytic stress, step {:.2e} ({reason})",
            elastic_options.strain_step
        ),
    };
    let constants = evaluated.constants;
    let base_stress_max = constants
        .base_stress
        .iter()
        .flatten()
        .fold(0.0f64, |acc, value| acc.max(value.abs()));
    let stiffness_max = constants
        .voigt
        .iter()
        .flatten()
        .fold(0.0f64, |acc, value| acc.max(value.abs()));
    let source = ChristoffelSource {
        route,
        relaxed_ions: constants.relaxed_ions,
        base_stress_max,
        stiffness_max,
        order: "second-order incremental acoustic stiffness in the current configuration",
    };
    let (density, number_density) = crate::elastic::moduli::cell_densities(molecule)?;
    let mut report = christoffel_report_from_constants(
        &constants,
        source,
        density,
        number_density,
        options.polar_samples,
        &options.directions,
    )?;
    report.converged = Some(evaluated.converged);
    report.provenance = Some(evaluated.provenance);
    let mut warnings = evaluated.warnings;
    if !evaluated.converged {
        warnings.push("WARNING [christoffel] the source strain response did not converge; the acoustic branches and Debye average are provisional.".into());
    }
    report.messages.splice(0..0, warnings.iter().cloned());
    report.messages.insert(
        0,
        format!(
            "  elastic tensor convergence: {}; provenance: {:?}",
            evaluated.converged, evaluated.provenance
        ),
    );
    report.warnings.splice(0..0, warnings);
    report.applied_strain = options.strain;
    if let Some(strain) = options.strain {
        report
            .messages
            .insert(2, format!("  applied engineering strain: {strain:?}"));
    }
    Ok(report)
}
