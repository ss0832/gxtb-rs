// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! The rigid-body (Eckart) subspace of the mass-weighted Hessian, and the
//! projection that removes it **by construction**.
//!
//! # Why a frequency threshold cannot do this job
//!
//! A `3N` Cartesian Hessian carries directions along which the energy cannot
//! change: the rigid translations and — for an isolated molecule — the rigid
//! rotations. Diagonalising the mass-weighted Hessian and then declaring "the
//! six smallest `|ω|` are the translations and rotations" is a guess, and it
//! is wrong in four separate ways:
//!
//! - the rigid-body eigenvalues come out near zero only to the accuracy of
//!   the Hessian, so the cut has to be re-tuned per system;
//! - at any geometry that is not exactly stationary the ROTATIONAL directions
//!   carry real curvature (`H r ≠ 0` at first order in the gradient), so a
//!   genuinely soft vibration can and does sort BELOW a rotation — the
//!   misclassification this module exists to abolish;
//! - an imaginary mode sorts below every near-zero entry, so a "smallest six"
//!   rule silently eats it;
//! - the count is not six. It is `3 + rank(I)` with `I` the inertia tensor:
//!   six for a nonlinear molecule, five for a linear one, three for a single
//!   atom, and three for a periodic cell at Γ (see below).
//!
//! The fix is to remove the subspace BEFORE diagonalising, so the rigid-body
//! eigenvalues are exact zeros by construction rather than small numbers one
//! agrees to call zero, and every remaining eigenvalue — imaginary ones
//! included — is a genuine vibration that is REPORTED, never filtered.
//!
//! # The subspace
//!
//! In mass-weighted coordinates `x_{iα} = √m_i (R_{iα} − R⁰_{iα})` the
//! generators are
//!
//! ```text
//!   t_α :  (t_α)_{iβ} = √m_i δ_{αβ}                        (3 translations)
//!   r_α :  (r_α)_{iβ} = √m_i (ê_α × (R_i − R_cm))_β        (3 rotations)
//! ```
//!
//! Their Gram matrix is known in closed form and is BLOCK DIAGONAL:
//!
//! ```text
//!   ⟨t_α, t_β⟩ = M δ_{αβ}                        M = Σ_i m_i
//!   ⟨t_α, r_β⟩ = (ê_β × Σ_i m_i (R_i − R_cm))_α = 0        (exactly, by R_cm)
//!   ⟨r_α, r_β⟩ = Σ_i m_i (|d_i|² δ_{αβ} − d_{iα} d_{iβ}) = I_{αβ}
//! ```
//!
//! so the six generators' Gram matrix is `diag(M·1₃, I)` with `I` the
//! moment-of-inertia tensor about the centre of mass.
//!
//! # The rank decision, and why it is not one SVD of all six
//!
//! The translational generators carry units `√amu`, the rotational ones
//! `√amu·bohr`. A single SVD of the `3N × 6` generator matrix would compare
//! them against each other, which makes the "numerical rank" depend on the
//! LENGTH UNIT — rescale the coordinates and a molecule changes rank. The
//! block structure above removes that problem exactly: `⟨t, r⟩ = 0` holds
//! identically (it is the definition of the centre of mass), so
//!
//! - the translational block contributes 3 whenever `M > 0`, which is every
//!   molecule with at least one atom (checked, not assumed);
//! - the rotational rank is `rank(I)`, decided among the three PRINCIPAL
//!   MOMENTS, which are mutually commensurate.
//!
//! The principal moments are the squared singular values of the rotational
//! generators, so this IS the singular-value rank test — restricted to the
//! block in which it is dimensionally meaningful. The criterion is
//!
//! ```text
//!   keep principal axis k  ⟺  I_k > I_max · (N + 8) · ε
//! ```
//!
//! `(N + 8)·ε` is the accumulated rounding floor of the inertia sum itself
//! (`N` cancelling terms of size `I_max`) plus the symmetric eigensolver's
//! backward error — it is a floating-point resolution limit, not a tuned
//! knob. The decision is auditable: [`RigidBodySubspace::rank_gap`] reports
//! `σ(last kept) / σ(first dropped)`, and the physical separation is either
//! `O(1)` (nonlinear: nothing dropped) or `O(1/√ε) ≈ 10⁸` (linear molecule,
//! single atom), so ANY cut spanning `[10⁻¹⁴, 10⁻²]·I_max` returns the same
//! rank. A rank decision whose gap is small is a degenerate fixture, and
//! [`harmonic_modes`] says so in its warnings instead of claiming otherwise.
//!
//! # Periodic cells have no rotational subspace
//!
//! Under Born–von Kármán boundary conditions the lattice vectors are fixed in
//! space. Rotating the atomic basis rigidly while the cell stays put is NOT a
//! symmetry — it rotates the contents relative to every periodic image and
//! changes the energy — so at Γ there are exactly three exact zero modes, the
//! acoustic ones, and they are the translations. (A molecule in a large box
//! has nearly-free rotations, but "nearly" is precisely the thing this module
//! refuses to build on.) The translational subspace is the same one the
//! acoustic sum rule expresses in real space: `Σ_j Φ(iα, jβ) = 0` is
//! equivalent to `A t_β = 0` for the mass-weighted `A`, which is why
//! [`RigidBodyProjection::translation_sum_rule_residual`] is reported here
//! and why the phonon route
//! ([`crate::phonon::dynmat::apply_acoustic_sum_rule_reported`]) reports the
//! same quantity — the two treatments are then comparable rather than merely
//! coexisting.
//!
//! # The projection
//!
//! With `U` the `3N × r` orthonormal basis and `P = U Uᵀ`,
//!
//! ```text
//!   H' = (1 − P) A (1 − P) = A − U(UᵀA) − (AU)Uᵀ + U(UᵀAU)Uᵀ
//! ```
//!
//! (the right-hand form is what is computed: `O(n²r)` instead of two `n³`
//! products, and algebraically identical). `H'` annihilates the rigid-body
//! directions, so its spectrum is `r` zeros on `span(U)` plus the spectrum of
//! `Qᵀ H' Q` for any orthonormal basis `Q` of the complement:
//!
//! ```text
//!   H' = Q (Qᵀ H' Q) Qᵀ           (exact identity, since (1−P) = Q Qᵀ)
//! ```
//!
//! [`harmonic_modes`] therefore diagonalises the `(n−r)` reduced matrix and
//! reports the `r` rigid-body directions with eigenvalue exactly `0.0`. That
//! is the same eigendecomposition as diagonalising the full `H'`, with the
//! degenerate zero block resolved analytically rather than left to the
//! eigensolver — and because "exactly zero" would otherwise be a tautology,
//! [`RigidBodyProjection::residual_on_subspace`] reports the MEASURED
//! `max_k ‖H' u_k‖_∞`, which is the honest number.
//!
//! `Q` comes from a Householder QR of `U`: the reflectors are exactly
//! orthogonal in floating point, so `Qᵀ U = 0` holds to rounding regardless
//! of how ill-conditioned the generators were.
//!
//! # `‖P A P‖` is a diagnostic, not a failure
//!
//! [`RigidBodyProjection::projected_frobenius`] is the part that was removed.
//! Its two blocks say different things and are reported separately:
//!
//! - `translation_block_frobenius` is PURE numerical error. Translational
//!   invariance is exact at every geometry, stationary or not, so anything
//!   here is the Hessian's own noise.
//! - `rotation_block_frobenius` is dominated by real physics away from a
//!   stationary point: it grows linearly with the residual gradient. A large
//!   value means "this geometry is not a minimum", not "the projection is
//!   wrong".
//!
//! # What bounds the shift of a GENUINE frequency
//!
//! `P A P` is the part that was removed; the part that decides whether
//! removing it can MOVE a real vibration is the off-diagonal block
//! [`RigidBodyProjection::vibrational_coupling_frobenius`],
//! `‖(1 − P) A P‖_F`. Projecting replaces `A` by its Eckart block diagonal
//! `P A P ⊕ (1−P)A(1−P)`, and Weyl's inequality bounds every index-matched
//! eigenvalue shift by the 2-norm of what that discards:
//!
//! ```text
//!   |λ_k(A) − λ_k(P A P ⊕ H')| ≤ ‖A − (P A P ⊕ H')‖₂
//!                              = ‖(1−P) A P‖₂  ≤  ‖(1−P) A P‖_F
//! ```
//!
//! For an EXACT Hessian at a stationary geometry this block is zero: the
//! rigid-body directions are then exact null vectors of `A`, so `A U = 0` and
//! nothing couples. What is measured is therefore the Hessian's own numerical
//! noise plus the `O(gradient)` Eckart term — which is exactly the quantity a
//! "did the projection move a real frequency?" gate has to be read against,
//! and the reason this crate measures that noise instead of assuming it.

use crate::error::{GxtbError, Result};
use crate::matrix::Matrix;
use crate::molecule::Molecule;
use crate::scf::generalized_symmetric_eigen;

use super::{FREQUENCY_AU_TO_CM, atomic_mass};

/// Translational-sum-rule residual (Eh/bohr²) above which [`harmonic_modes`]
/// records a warning.
///
/// Calibrated against what this crate already treats as structural elsewhere,
/// not against a gate: the analytic Hessian is validated at ~1e-5 Eh/bohr²
/// absolute against the FD reference, `phonon::cubic` warns on the
/// differentiated acoustic sum rule at 1e-4 Eh/bohr³, and `tests/phonon.rs`
/// gates supercell translation invariance at 1e-3 Eh/bohr². A residual above
/// 1e-4 Eh/bohr² is therefore larger than the Hessian's own accuracy and is
/// worth saying out loud. Nothing FAILS on it — it flags the Hessian, and the
/// projection is applied either way.
pub const TRANSLATION_SUM_RULE_WARNING: f64 = 1.0e-4;

/// Below this ratio the rotational rank decision is flagged as not decisive.
///
/// The gap is `σ(last kept) / σ(first dropped)` in singular values. A real
/// linear molecule or single atom separates by `~1/√ε ≈ 10⁸` (the dropped
/// principal moment is zero to rounding); anything under `10³` means the
/// geometry sits between two ranks — a quasi-linear structure — and the
/// caller is told rather than handed a silent coin flip.
pub const RANK_GAP_WARNING: f64 = 1.0e3;

/// What [`harmonic_modes`] does with the rigid-body subspace.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum RigidBodyTreatment {
    /// Remove it before diagonalising (the PRODUCTION route): the rigid-body
    /// eigenvalues are exact zeros and every other mode is a vibration.
    #[default]
    Project,
    /// Diagonalise the raw mass-weighted Hessian.
    ///
    /// DIAGNOSTIC ONLY. It exists because
    /// [`RigidBodyProjection::projected_frobenius`] is only interpretable
    /// against the spectrum it was removed from; the resulting mode set makes
    /// NO claim about which modes are rigid-body — that is exactly what this
    /// route cannot know — so [`HarmonicModes::rigid_body`] is all `false`.
    Keep,
}

/// The orthonormal rigid-body basis of one geometry, with the rank decision
/// that produced it.
#[derive(Clone, Debug)]
pub struct RigidBodySubspace {
    /// Orthonormal mass-weighted basis vectors, `rank` of them, each `3N`
    /// long. The translations come first. Field-free rotations follow
    /// in order of decreasing principal moment.
    pub vectors: Vec<Vec<f64>>,
    /// `vectors.len()` = `3 + rotations`.
    pub rank: usize,
    /// Retained rotational directions: up to three in a field-free molecule,
    /// up to one in an electric field, and none in a periodic cell.
    pub rotations: usize,
    /// Total mass (amu). The translational block's singular values are `√M`.
    pub total_mass: f64,
    /// Principal moments of inertia about the centre of mass (amu·bohr²),
    /// DESCENDING. Informational for a periodic cell, where the rotational
    /// block is excluded on symmetry grounds rather than by rank.
    pub principal_moments: [f64; 3],
    /// Singular values of the raw generators, translations first
    /// (`√M`, `√amu`) then rotations (`√I_k`, `√amu·bohr`), each block
    /// descending. For an applied field the rotational entries are the
    /// norm about its axis followed by zeros. The blocks have different units.
    pub singular_values: [f64; 6],
    /// Absolute cut applied to the principal moments (amu·bohr²).
    pub rotational_rank_cut: f64,
    /// `σ(last kept) / σ(first dropped)` in the rotational block;
    /// `f64::INFINITY` when nothing was dropped or the dropped moment is
    /// exactly zero. Small values mean the rank decision was a close call.
    pub rank_gap: f64,
    /// `false` for a periodic cell: rotations are not a symmetry there.
    pub rotations_available: bool,
    /// `max_{ij} |⟨u_i, u_j⟩ − δ_ij|` over the returned basis, measured AFTER
    /// construction so orthonormality is a number rather than a claim.
    pub orthonormality_residual: f64,
}

/// Diagnostics of one rigid-body projection (no matrices).
#[derive(Clone, Debug)]
pub struct RigidBodyProjection {
    /// The basis that was projected out.
    pub subspace: RigidBodySubspace,
    /// `‖P A P‖_F` in mass-weighted units, Eh/(amu·bohr²). Computed as
    /// `‖UᵀAU‖_F`, which equals it exactly for orthonormal `U`.
    pub projected_frobenius: f64,
    /// `max_{ij} |(P A P)_{ij}|`, same units.
    pub projected_max_abs: f64,
    /// Translational block `‖U_tᵀ A U_t‖_F`: PURE numerical error, since
    /// translational invariance holds at every geometry.
    pub translation_block_frobenius: f64,
    /// Rotational block `‖U_rᵀ A U_r‖_F`: dominated by the residual gradient
    /// away from a stationary point, i.e. mostly physics.
    pub rotation_block_frobenius: f64,
    /// `‖(1 − P) A P‖_F` — the block COUPLING the rigid-body subspace to the
    /// vibrations, Eh/(amu·bohr²).
    ///
    /// This, not [`Self::projected_frobenius`], is what bounds the damage:
    /// projecting replaces `A` by its Eckart block diagonal, and by Weyl's
    /// inequality every index-matched eigenvalue moves by at most
    /// `‖(1−P) A P‖₂ ≤ ‖(1−P) A P‖_F`. An exact Hessian at a stationary
    /// geometry has it at zero (`A U = 0` there), so the measured value IS the
    /// Hessian's own noise plus the `O(gradient)` Eckart term — the number a
    /// caller should compare a projected/unprojected frequency change against
    /// instead of picking a tolerance. See the module docs.
    pub vibrational_coupling_frobenius: f64,
    /// `‖A‖_F`, the scale the two above are only meaningful against.
    pub hessian_frobenius: f64,
    /// `max_k ‖H' u_k‖_∞` — the MEASURED "the rigid-body directions are
    /// annihilated", rather than the tautology that their eigenvalue was set
    /// to zero.
    pub residual_on_subspace: f64,
    /// `max_{i,α,β} |Σ_j H(3i+α, 3j+β)|` of the RAW Cartesian Hessian
    /// (Eh/bohr²): the translational (acoustic) sum rule. Zero for an exact
    /// Hessian at any geometry; the same quantity
    /// [`crate::phonon::dynmat::acoustic_sum_rule_residual`] reports for the
    /// force constants.
    pub translation_sum_rule_residual: f64,
}

/// `H' = (1 − P) A (1 − P)` with its diagnostics.
#[derive(Clone, Debug)]
pub struct ProjectedHessian {
    /// The mass-weighted Hessian `A`, symmetrized (Eh/(amu·bohr²)).
    pub mass_weighted: Matrix,
    /// `H'`, symmetrized.
    pub projected: Matrix,
    /// `1/√m` per Cartesian component (amu^-1/2).
    pub inverse_sqrt_mass: Vec<f64>,
    /// What was removed, and how well.
    pub report: RigidBodyProjection,
}

/// One harmonic spectrum with its rigid-body verdict.
#[derive(Clone, Debug)]
pub struct HarmonicModes {
    /// All `3N` frequencies (cm⁻¹, imaginary reported NEGATIVE), ascending.
    pub frequencies_cm: Vec<f64>,
    /// The eigenvalues behind them, Eh/(amu·bohr²), same order. Exactly `0.0`
    /// for the rigid-body directions on the [`RigidBodyTreatment::Project`]
    /// route.
    pub eigenvalues: Vec<f64>,
    /// Mass-weighted orthonormal eigenvectors, same order.
    pub eigenvectors: Vec<Vec<f64>>,
    /// `true` for the rigid-body directions. Always all-`false` on the
    /// [`RigidBodyTreatment::Keep`] route, which makes no such claim.
    pub rigid_body: Vec<bool>,
    /// Which route produced this.
    pub treatment: RigidBodyTreatment,
    /// The projection diagnostics — computed on BOTH routes, because the
    /// projected-away norm is only interpretable against the unprojected
    /// spectrum.
    pub projection: RigidBodyProjection,
    /// Diagnostic lines (design §2.2: returned, not recovered from a log).
    /// These flag the HESSIAN, never the projection, and never affect a
    /// caller's `converged` verdict.
    pub warnings: Vec<String>,
}

impl HarmonicModes {
    /// The genuine vibrations: every mode not in the rigid-body subspace,
    /// imaginary ones INCLUDED. Ascending.
    ///
    /// This is the replacement for "skip the first six": on the
    /// [`RigidBodyTreatment::Project`] route it is exact, and on the
    /// [`RigidBodyTreatment::Keep`] route it returns everything, because that
    /// route cannot tell.
    pub fn vibrational_frequencies_cm(&self) -> Vec<f64> {
        self.frequencies_cm
            .iter()
            .zip(self.rigid_body.iter())
            .filter(|(_, rigid)| !**rigid)
            .map(|(frequency, _)| *frequency)
            .collect()
    }
}

/// `max_{i,α,β} |Σ_j H(3i+α, 3j+β)|` (Eh/bohr²): the translational sum rule
/// of a Cartesian Hessian.
///
/// Rigid translation leaves the energy invariant at EVERY geometry, so this
/// vanishes for an exact Hessian whether or not the structure is stationary.
/// It is therefore a pure quality measure — the molecular twin of the phonon
/// route's acoustic sum rule.
pub fn translation_sum_rule_residual(hessian: &Matrix, atoms: usize) -> f64 {
    let n = 3 * atoms;
    if hessian.nrows() != n || hessian.ncols() != n {
        return f64::NAN;
    }
    let mut worst = 0.0f64;
    for atom in 0..atoms {
        for alpha in 0..3 {
            let row = 3 * atom + alpha;
            for beta in 0..3 {
                let mut sum = 0.0;
                for other in 0..atoms {
                    sum += hessian[(row, 3 * other + beta)];
                }
                // total_cmp, not f64::max: a NaN entry must carry through to the
                // measurement instead of being swallowed.
                if sum.abs().total_cmp(&worst).is_gt() {
                    worst = sum.abs();
                }
            }
        }
    }
    worst
}

/// The orthonormal rigid-body (Eckart) basis of `molecule`, with the rank
/// decision that produced it. See the module docs for the algebra and the
/// criterion.
pub fn rigid_body_subspace(molecule: &Molecule) -> Result<RigidBodySubspace> {
    rigid_body_subspace_for_masses(molecule, &nuclear_masses(molecule, None)?, None)
}

pub(crate) fn rigid_body_subspace_in_electric_field(
    molecule: &Molecule,
    electric_field: [f64; 3],
) -> Result<RigidBodySubspace> {
    rigid_body_subspace_for_masses(
        molecule,
        &nuclear_masses(molecule, None)?,
        electric_field_axis(Some(electric_field))?,
    )
}

/// Resolve masses in atomic mass units before constructing any mass-weighted quantity.
pub fn nuclear_masses<'a>(
    molecule: &Molecule,
    supplied: Option<&'a [f64]>,
) -> Result<std::borrow::Cow<'a, [f64]>> {
    if let Some(masses) = supplied {
        if masses.len() != molecule.len() {
            return Err(GxtbError::DimensionMismatch {
                context: "vibrational masses".into(),
                expected: format!("{} atomic masses", molecule.len()),
                actual: format!("{} atomic masses", masses.len()),
            });
        }
        if masses.iter().any(|mass| !mass.is_finite() || *mass <= 0.0) {
            return Err(GxtbError::InvalidInput(
                "atomic masses must be finite and positive in amu".into(),
            ));
        }
        return Ok(std::borrow::Cow::Borrowed(masses));
    }
    let masses = molecule
        .atoms()
        .iter()
        .map(|atom| atomic_mass(atom.atomic_number))
        .collect::<Result<Vec<_>>>()?;
    Ok(std::borrow::Cow::Owned(masses))
}

fn rigid_body_subspace_for_masses(
    molecule: &Molecule,
    masses: &[f64],
    field_axis: Option<[f64; 3]>,
) -> Result<RigidBodySubspace> {
    let nat = molecule.len();
    if nat == 0 {
        return Err(GxtbError::InvalidInput(
            "the rigid-body subspace of an empty molecule is undefined".to_string(),
        ));
    }
    let n = 3 * nat;
    let total_mass: f64 = masses.iter().sum();
    // Negated form: a NaN total mass must land in the refusal.
    if !(total_mass > 0.0 && total_mass.is_finite()) {
        return Err(GxtbError::InvalidInput(format!(
            "the rigid-body subspace needs a positive finite total mass, got {total_mass}"
        )));
    }
    let mut centre = [0.0f64; 3];
    for (atom, mass) in molecule.atoms().iter().zip(masses.iter()) {
        for axis in 0..3 {
            centre[axis] += mass * atom.position[axis];
        }
    }
    for value in centre.iter_mut() {
        *value /= total_mass;
    }

    // Inertia tensor about the centre of mass: the rotational block's Gram
    // matrix, exactly (see the module docs).
    let mut inertia = Matrix::zeros(3, 3);
    for (atom, mass) in molecule.atoms().iter().zip(masses.iter()) {
        let offset = [
            atom.position[0] - centre[0],
            atom.position[1] - centre[1],
            atom.position[2] - centre[2],
        ];
        let square = offset[0] * offset[0] + offset[1] * offset[1] + offset[2] * offset[2];
        for a in 0..3 {
            for b in 0..3 {
                let delta = if a == b { square } else { 0.0 };
                inertia[(a, b)] += mass * (delta - offset[a] * offset[b]);
            }
        }
    }
    inertia.symmetrize();
    let solved = generalized_symmetric_eigen(&inertia, &Matrix::identity(3))?;
    // Finiteness FIRST: `f64::max` below would swallow a NaN moment into 0.0
    // and the rank test would then silently drop that rotation.
    if solved.values.iter().any(|value| !value.is_finite())
        || solved.vectors.data().iter().any(|value| !value.is_finite())
    {
        return Err(GxtbError::InvalidInput(
            "the inertia tensor produced a non-finite principal moment or axis; the geometry \
             is corrupt"
                .to_string(),
        ));
    }
    let mut principal: Vec<(f64, [f64; 3])> = (0..3)
        .map(|k| {
            (
                // A physically nonnegative quantity can come back at -1e-18
                // from the eigensolver; clamping keeps `sqrt` real.
                solved.values[k].max(0.0),
                [
                    solved.vectors[(0, k)],
                    solved.vectors[(1, k)],
                    solved.vectors[(2, k)],
                ],
            )
        })
        .collect();
    // Descending, `total_cmp` so the order is a total one.
    principal.sort_by(|a, b| b.0.total_cmp(&a.0));
    let principal_moments = [principal[0].0, principal[1].0, principal[2].0];

    let rotations_available = molecule.cell().is_none();
    // The rank criterion: a floating-point resolution limit on the inertia
    // sum, NOT a physical tolerance. See the module docs.
    let rotational_rank_cut = principal_moments[0] * (nat as f64 + 8.0) * f64::EPSILON;
    let free_rotations = if rotations_available && field_axis.is_none() {
        principal_moments
            .iter()
            .take_while(|moment| **moment > rotational_rank_cut)
            .count()
    } else {
        0
    };

    // The gap that makes the decision auditable: singular values, so √I.
    let rank_gap = if !rotations_available || field_axis.is_some() || free_rotations == 3 {
        f64::INFINITY
    } else {
        let dropped = principal_moments[free_rotations];
        if !(dropped > 0.0) {
            f64::INFINITY
        } else if free_rotations == 0 {
            // Nothing kept to compare against (a single atom): the dropped
            // moments are the whole story and they are at the cut.
            f64::INFINITY
        } else {
            (principal_moments[free_rotations - 1] / dropped).sqrt()
        }
    };

    let mut singular_values = [
        total_mass.sqrt(),
        total_mass.sqrt(),
        total_mass.sqrt(),
        principal_moments[0].sqrt(),
        principal_moments[1].sqrt(),
        principal_moments[2].sqrt(),
    ];

    // Translations: √(m_i/M) on each atom's α component. Orthonormal to
    // rounding by construction (Σ_i m_i / M = 1).
    let rotational_capacity =
        free_rotations + usize::from(field_axis.is_some() && rotations_available);
    let mut vectors: Vec<Vec<f64>> = Vec::with_capacity(3 + rotational_capacity);
    let inverse_root_mass = 1.0 / total_mass.sqrt();
    for axis in 0..3 {
        let mut vector = vec![0.0f64; n];
        for atom in 0..nat {
            vector[3 * atom + axis] = masses[atom].sqrt() * inverse_root_mass;
        }
        vectors.push(vector);
    }
    // For free rotations, the principal axes are mutually orthogonal under
    // the inertia metric. A fixed field instead permits only its own axis.
    let rotations = principal
        .iter()
        .take(free_rotations)
        .map(|&(_, axis)| axis)
        .chain(field_axis.filter(|_| rotations_available));
    for (index, axis) in rotations.enumerate() {
        let mut vector = vec![0.0f64; n];
        for (atom, position) in molecule.atoms().iter().enumerate() {
            let offset = [
                position.position[0] - centre[0],
                position.position[1] - centre[1],
                position.position[2] - centre[2],
            ];
            let cross = [
                axis[1] * offset[2] - axis[2] * offset[1],
                axis[2] * offset[0] - axis[0] * offset[2],
                axis[0] * offset[1] - axis[1] * offset[0],
            ];
            for component in 0..3 {
                vector[3 * atom + component] = masses[atom].sqrt() * cross[component];
            }
        }
        let norm = vector.iter().map(|value| value * value).sum::<f64>().sqrt();
        if field_axis.is_some() {
            singular_values[3..].copy_from_slice(&[norm, 0.0, 0.0]);
            // A molecule on the field axis has no axial displacement.
            // Measure this by the generator, avoiding cancellation in aᵀ I a.
            if norm * norm <= rotational_rank_cut {
                continue;
            }
        }
        if !(norm > 0.0 && norm.is_finite()) {
            return Err(GxtbError::InvalidInput(format!(
                "rotational generator {index} has vanishing norm ({norm:.3e}) although its \
                 principal moment {:.3e} amu*bohr^2 passed the rank cut {rotational_rank_cut:.3e}",
                principal_moments[index]
            )));
        }
        for slot in vector.iter_mut() {
            *slot /= norm;
        }
        vectors.push(vector);
    }

    // One modified-Gram-Schmidt sweep. Analytically a no-op (the blocks are
    // orthogonal by the centre-of-mass condition and the principal axes), so
    // it only cleans rounding — and `orthonormality_residual` below is
    // measured AFTERWARDS, which is what turns the claim into a number.
    let rank = vectors.len();
    for index in 0..rank {
        for previous in 0..index {
            let overlap: f64 = vectors[index]
                .iter()
                .zip(vectors[previous].iter())
                .map(|(a, b)| a * b)
                .sum();
            for slot in 0..n {
                vectors[index][slot] -= overlap * vectors[previous][slot];
            }
        }
        let norm = vectors[index]
            .iter()
            .map(|value| value * value)
            .sum::<f64>()
            .sqrt();
        if !(norm > 0.5) {
            return Err(GxtbError::InvalidInput(format!(
                "rigid-body generator {index} collapsed to norm {norm:.3e} under \
                 re-orthogonalisation; the generators are not independent, which the rank \
                 test should already have caught"
            )));
        }
        for slot in vectors[index].iter_mut() {
            *slot /= norm;
        }
    }
    let mut orthonormality_residual = 0.0f64;
    for i in 0..rank {
        for j in 0..rank {
            let overlap: f64 = vectors[i]
                .iter()
                .zip(vectors[j].iter())
                .map(|(a, b)| a * b)
                .sum();
            let target = if i == j { 1.0 } else { 0.0 };
            let deviation = (overlap - target).abs();
            if deviation.total_cmp(&orthonormality_residual).is_gt() {
                orthonormality_residual = deviation;
            }
        }
    }

    Ok(RigidBodySubspace {
        vectors,
        rank,
        rotations: rank - 3,
        total_mass,
        principal_moments,
        singular_values,
        rotational_rank_cut,
        rank_gap,
        rotations_available,
        orthonormality_residual,
    })
}

/// Mass-weight `hessian`, build `H' = (1 − P) A (1 − P)` and measure what was
/// removed. See the module docs for the `O(n²r)` form actually evaluated.
pub fn project_rigid_body(
    hessian: &Matrix,
    molecule: &Molecule,
    subspace: &RigidBodySubspace,
) -> Result<ProjectedHessian> {
    project_rigid_body_for_masses(
        hessian,
        molecule,
        subspace,
        &nuclear_masses(molecule, None)?,
    )
}

fn project_rigid_body_for_masses(
    hessian: &Matrix,
    molecule: &Molecule,
    subspace: &RigidBodySubspace,
    masses: &[f64],
) -> Result<ProjectedHessian> {
    let nat = molecule.len();
    let n = 3 * nat;
    if hessian.nrows() != n || hessian.ncols() != n {
        return Err(GxtbError::DimensionMismatch {
            context: "rigid-body projection Hessian".to_string(),
            expected: format!("{n}x{n}"),
            actual: format!("{}x{}", hessian.nrows(), hessian.ncols()),
        });
    }
    let mut inverse_sqrt_mass = Vec::with_capacity(n);
    for &mass in masses {
        for _ in 0..3 {
            inverse_sqrt_mass.push(1.0 / mass.sqrt());
        }
    }
    let mut weighted = Matrix::zeros(n, n);
    for row in 0..n {
        for col in 0..n {
            weighted[(row, col)] =
                hessian[(row, col)] * inverse_sqrt_mass[row] * inverse_sqrt_mass[col];
        }
    }
    weighted.symmetrize();

    let rank = subspace.rank;
    let vectors = &subspace.vectors;
    // au[k] = A u_k (A symmetric, so this is also the k-th row of UᵀA).
    let mut au: Vec<Vec<f64>> = Vec::with_capacity(rank);
    for vector in vectors {
        let mut product = vec![0.0f64; n];
        for row in 0..n {
            let mut sum = 0.0;
            for col in 0..n {
                sum += weighted[(row, col)] * vector[col];
            }
            product[row] = sum;
        }
        au.push(product);
    }
    // core[k][l] = u_kᵀ A u_l — the r x r matrix P A P is built from.
    let mut core = vec![vec![0.0f64; rank]; rank];
    for k in 0..rank {
        for l in 0..rank {
            core[k][l] = vectors[k]
                .iter()
                .zip(au[l].iter())
                .map(|(a, b)| a * b)
                .sum();
        }
    }

    // H' = A - U(UᵀA) - (AU)Uᵀ + U core Uᵀ.
    let mut projected = weighted.clone();
    for k in 0..rank {
        for row in 0..n {
            let uk_row = vectors[k][row];
            let au_row = au[k][row];
            for col in 0..n {
                projected[(row, col)] -= uk_row * au[k][col] + au_row * vectors[k][col];
            }
        }
    }
    // cu[k][j] = Σ_l core[k][l] u_l[j]; then (U core Uᵀ)_{ij} = Σ_k u_k[i] cu[k][j].
    let mut cu = vec![vec![0.0f64; n]; rank];
    for k in 0..rank {
        for l in 0..rank {
            let scale = core[k][l];
            if scale == 0.0 {
                continue;
            }
            for j in 0..n {
                cu[k][j] += scale * vectors[l][j];
            }
        }
    }
    let mut projected_max_abs = 0.0f64;
    for row in 0..n {
        for col in 0..n {
            let mut pap = 0.0;
            for k in 0..rank {
                pap += vectors[k][row] * cu[k][col];
            }
            projected[(row, col)] += pap;
            if pap.abs().total_cmp(&projected_max_abs).is_gt() {
                projected_max_abs = pap.abs();
            }
        }
    }
    projected.symmetrize();

    // ‖P A P‖_F = ‖UᵀAU‖_F exactly, for orthonormal U.
    let block_norm = |rows: std::ops::Range<usize>| -> f64 {
        let mut sum = 0.0f64;
        for k in rows.clone() {
            for l in rows.clone() {
                sum += core[k][l] * core[k][l];
            }
        }
        sum.sqrt()
    };
    let projected_frobenius = block_norm(0..rank);
    let translations = rank.min(3);
    let translation_block_frobenius = block_norm(0..translations);
    let rotation_block_frobenius = block_norm(translations..rank);

    // ‖(1−P) A P‖_F = ‖(1−P) A U‖_F (orthonormal U), column k of which is
    // `A u_k − Σ_l u_l (u_lᵀ A u_k)` = `au[k] − Σ_l u_l core[l][k]`. This is
    // the block Weyl's inequality bounds the projection-induced eigenvalue
    // shift by — see the module docs.
    let mut coupling_square = 0.0f64;
    for k in 0..rank {
        for row in 0..n {
            let mut value = au[k][row];
            for l in 0..rank {
                value -= vectors[l][row] * core[l][k];
            }
            coupling_square += value * value;
        }
    }
    let vibrational_coupling_frobenius = coupling_square.sqrt();

    // The measured "the rigid-body directions are annihilated".
    let mut residual_on_subspace = 0.0f64;
    for vector in vectors {
        for row in 0..n {
            let mut sum = 0.0;
            for col in 0..n {
                sum += projected[(row, col)] * vector[col];
            }
            if sum.abs().total_cmp(&residual_on_subspace).is_gt() {
                residual_on_subspace = sum.abs();
            }
        }
    }

    let report = RigidBodyProjection {
        subspace: subspace.clone(),
        projected_frobenius,
        projected_max_abs,
        translation_block_frobenius,
        rotation_block_frobenius,
        vibrational_coupling_frobenius,
        hessian_frobenius: weighted.frobenius_norm(),
        residual_on_subspace,
        translation_sum_rule_residual: translation_sum_rule_residual(hessian, nat),
    };
    Ok(ProjectedHessian {
        mass_weighted: weighted,
        projected,
        inverse_sqrt_mass,
        report,
    })
}

/// An orthonormal basis of the ORTHOGONAL COMPLEMENT of `vectors` in `R^n`,
/// via Householder QR.
///
/// `Q = H_0 … H_{r−1}` satisfies `U = Q R` with `R` upper triangular and
/// nonsingular (the input columns are orthonormal), so the trailing `n − r`
/// columns of `Q` are exactly the complement. Reflectors are orthogonal in
/// floating point by construction, which is why this is used instead of
/// Gram–Schmidt against `1 − P`.
fn complement_basis(vectors: &[Vec<f64>], n: usize) -> Result<Vec<Vec<f64>>> {
    let rank = vectors.len();
    if rank > n {
        return Err(GxtbError::InvalidInput(format!(
            "cannot complete {rank} vectors to an orthonormal basis of R^{n}"
        )));
    }
    let mut work: Vec<Vec<f64>> = vectors.to_vec();
    let mut reflectors: Vec<Vec<f64>> = Vec::with_capacity(rank);
    for k in 0..rank {
        let mut norm = 0.0f64;
        for i in k..n {
            norm += work[k][i] * work[k][i];
        }
        norm = norm.sqrt();
        if !(norm > 0.0) {
            return Err(GxtbError::InvalidInput(format!(
                "rigid-body column {k} is linearly dependent on its predecessors \
                 (Householder pivot {norm:.3e}); the rank test should have caught this"
            )));
        }
        let alpha = if work[k][k] >= 0.0 { -norm } else { norm };
        let mut reflector = vec![0.0f64; n];
        reflector[k..n].copy_from_slice(&work[k][k..n]);
        reflector[k] -= alpha;
        let reflector_norm = reflector
            .iter()
            .map(|value| value * value)
            .sum::<f64>()
            .sqrt();
        if reflector_norm > 0.0 {
            for slot in reflector.iter_mut() {
                *slot /= reflector_norm;
            }
            for j in k..rank {
                let mut dot = 0.0f64;
                for i in k..n {
                    dot += reflector[i] * work[j][i];
                }
                dot *= 2.0;
                for i in k..n {
                    work[j][i] -= dot * reflector[i];
                }
            }
        }
        // A zero reflector is the identity reflection (the column already sat
        // on -‖x‖ e_k); storing it keeps the index alignment below.
        reflectors.push(reflector);
    }

    let mut basis = Vec::with_capacity(n - rank);
    for column in rank..n {
        let mut vector = vec![0.0f64; n];
        vector[column] = 1.0;
        for k in (0..rank).rev() {
            let reflector = &reflectors[k];
            let mut dot = 0.0f64;
            for i in 0..n {
                dot += reflector[i] * vector[i];
            }
            dot *= 2.0;
            if dot != 0.0 {
                for i in 0..n {
                    vector[i] -= dot * reflector[i];
                }
            }
        }
        basis.push(vector);
    }
    Ok(basis)
}

/// Harmonic modes of a Cartesian Hessian, with the rigid-body subspace
/// PROJECTED OUT (or kept, for diagnostics).
///
/// On [`RigidBodyTreatment::Project`] the returned set is `r` rigid-body
/// directions at exactly zero plus `3N − r` genuine vibrations — imaginary
/// ones among them, reported with a negative frequency, never dropped. No
/// frequency threshold is consulted anywhere in this function.
pub fn harmonic_modes(
    hessian: &Matrix,
    molecule: &Molecule,
    treatment: RigidBodyTreatment,
) -> Result<HarmonicModes> {
    harmonic_modes_with_masses(hessian, molecule, treatment, None)
}

/// Calculate modes with atom-specific isotope masses (amu) in the Eckart
/// basis and the mass-weighted Cartesian Hessian.
pub fn harmonic_modes_with_masses(
    hessian: &Matrix,
    molecule: &Molecule,
    treatment: RigidBodyTreatment,
    masses: Option<&[f64]>,
) -> Result<HarmonicModes> {
    harmonic_modes_in_electric_field(hessian, molecule, treatment, masses, None)
}

/// Calculate harmonic modes in a uniform, fixed laboratory electric field (a.u.).
///
/// Translations have zero curvature in a uniform field. A finite field
/// preserves only rotations about its own axis; the other rotational
/// motions can produce physical librations and remain in the spectrum.
/// An axial linear molecule has no axial rotation displacement. Periodic
/// cells retain the ordinary translation-only projection.
///
/// See [Friedrich and Herschbach](https://doi.org/10.1038/353412a0) for
/// molecular libration in a static electric field.
pub fn harmonic_modes_in_electric_field(
    hessian: &Matrix,
    molecule: &Molecule,
    treatment: RigidBodyTreatment,
    masses: Option<&[f64]>,
    electric_field: Option<[f64; 3]>,
) -> Result<HarmonicModes> {
    let field_axis = electric_field_axis(electric_field)?;
    let masses = nuclear_masses(molecule, masses)?;
    let nat = molecule.len();
    let n = 3 * nat;
    if hessian.nrows() != n || hessian.ncols() != n {
        return Err(GxtbError::DimensionMismatch {
            context: "harmonic mode analysis Hessian".to_string(),
            expected: format!("{n}x{n}"),
            actual: format!("{}x{}", hessian.nrows(), hessian.ncols()),
        });
    }
    let subspace = rigid_body_subspace_for_masses(molecule, &masses, field_axis)?;
    let projection = project_rigid_body_for_masses(hessian, molecule, &subspace, &masses)?;
    let report = projection.report.clone();

    let mut warnings = Vec::new();
    if report.translation_sum_rule_residual.abs() > TRANSLATION_SUM_RULE_WARNING
        || !report.translation_sum_rule_residual.is_finite()
    {
        warnings.push(format!(
            "frequencies: WARNING translational sum rule of the Cartesian Hessian is \
             {:.3e} Eh/bohr^2 (> {TRANSLATION_SUM_RULE_WARNING:.1e}); the rigid-body \
             projection is applied regardless, but this measures the HESSIAN, not the \
             projection",
            report.translation_sum_rule_residual
        ));
    }
    if report.subspace.rank_gap < RANK_GAP_WARNING {
        warnings.push(format!(
            "frequencies: WARNING the rigid-body rank decision is not decisive — kept/dropped \
             singular-value gap {:.3e} (< {RANK_GAP_WARNING:.1e}) at rank {} with principal \
             moments {:.3e}/{:.3e}/{:.3e} amu*bohr^2; the geometry sits between a linear and a \
             nonlinear structure",
            report.subspace.rank_gap,
            report.subspace.rank,
            report.subspace.principal_moments[0],
            report.subspace.principal_moments[1],
            report.subspace.principal_moments[2],
        ));
    }

    let mut eigenvalues: Vec<f64> = Vec::with_capacity(n);
    let mut eigenvectors: Vec<Vec<f64>> = Vec::with_capacity(n);
    let mut rigid_body: Vec<bool> = Vec::with_capacity(n);
    match treatment {
        RigidBodyTreatment::Keep => {
            let solved =
                generalized_symmetric_eigen(&projection.mass_weighted, &Matrix::identity(n))?;
            for index in 0..n {
                eigenvalues.push(solved.values[index]);
                eigenvectors.push((0..n).map(|row| solved.vectors[(row, index)]).collect());
                rigid_body.push(false);
            }
        }
        RigidBodyTreatment::Project => {
            for vector in &subspace.vectors {
                // Exactly 0.0: the direction was removed, not measured small.
                // `report.residual_on_subspace` is the measured statement.
                eigenvalues.push(0.0);
                eigenvectors.push(vector.clone());
                rigid_body.push(true);
            }
            let complement = complement_basis(&subspace.vectors, n)?;
            let reduced_dimension = complement.len();
            if reduced_dimension > 0 {
                let mut reduced = Matrix::zeros(reduced_dimension, reduced_dimension);
                // reduced = Qᵀ H' Q, built through H'Q so the cost is
                // O(n² m) rather than O(n m²) + O(n² m) twice over.
                let mut hq: Vec<Vec<f64>> = Vec::with_capacity(reduced_dimension);
                for vector in &complement {
                    let mut product = vec![0.0f64; n];
                    for row in 0..n {
                        let mut sum = 0.0;
                        for col in 0..n {
                            sum += projection.projected[(row, col)] * vector[col];
                        }
                        product[row] = sum;
                    }
                    hq.push(product);
                }
                for a in 0..reduced_dimension {
                    for b in 0..reduced_dimension {
                        reduced[(a, b)] = complement[a]
                            .iter()
                            .zip(hq[b].iter())
                            .map(|(x, y)| x * y)
                            .sum();
                    }
                }
                reduced.symmetrize();
                let solved =
                    generalized_symmetric_eigen(&reduced, &Matrix::identity(reduced_dimension))?;
                for index in 0..reduced_dimension {
                    eigenvalues.push(solved.values[index]);
                    let mut lifted = vec![0.0f64; n];
                    for (a, basis) in complement.iter().enumerate() {
                        let coefficient = solved.vectors[(a, index)];
                        if coefficient == 0.0 {
                            continue;
                        }
                        for row in 0..n {
                            lifted[row] += coefficient * basis[row];
                        }
                    }
                    eigenvectors.push(lifted);
                    rigid_body.push(false);
                }
            }
        }
    }
    if eigenvalues.iter().any(|value| !value.is_finite()) {
        return Err(GxtbError::InvalidInput(
            "the mass-weighted Hessian eigenproblem returned non-finite eigenvalues".to_string(),
        ));
    }

    // Ascending frequency, stable so the rigid-body block keeps its
    // translations-then-rotations order among the exact zeros.
    let mut order: Vec<usize> = (0..eigenvalues.len()).collect();
    order.sort_by(|&a, &b| eigenvalues[a].total_cmp(&eigenvalues[b]));
    let frequencies_cm: Vec<f64> = order
        .iter()
        .map(|&index| {
            let lambda = eigenvalues[index];
            if lambda == 0.0 {
                0.0
            } else {
                lambda.signum() * lambda.abs().sqrt() * FREQUENCY_AU_TO_CM
            }
        })
        .collect();
    let sorted_eigenvalues: Vec<f64> = order.iter().map(|&index| eigenvalues[index]).collect();
    let sorted_vectors: Vec<Vec<f64>> = order
        .iter()
        .map(|&index| eigenvectors[index].clone())
        .collect();
    let sorted_rigid: Vec<bool> = order.iter().map(|&index| rigid_body[index]).collect();

    Ok(HarmonicModes {
        frequencies_cm,
        eigenvalues: sorted_eigenvalues,
        eigenvectors: sorted_vectors,
        rigid_body: sorted_rigid,
        treatment,
        projection: report,
        warnings,
    })
}

pub(crate) fn electric_field_axis(electric_field: Option<[f64; 3]>) -> Result<Option<[f64; 3]>> {
    let Some(field) = electric_field else {
        return Ok(None);
    };
    if field.iter().any(|component| !component.is_finite()) {
        return Err(GxtbError::InvalidInput(
            "normal modes require a finite electric field".into(),
        ));
    }
    let scale = field.iter().map(|value| value.abs()).fold(0.0, f64::max);
    if scale == 0.0 {
        return Ok(None);
    }
    let scaled = field.map(|value| value / scale);
    let norm = scaled.iter().map(|value| value * value).sum::<f64>().sqrt();
    Ok(Some(scaled.map(|value| value / norm)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::molecule::Atom;
    use crate::periodic::Lattice;

    #[test]
    fn axial_stark_librations_are_retained_as_harmonic_modes() {
        let masses = [1.0, 4.0];
        let reduced_mass = masses[0] * masses[1] / (masses[0] + masses[1]);
        let bond = 2.0;
        let molecule = Molecule::new(
            vec![
                Atom {
                    atomic_number: 1,
                    position: [0.0; 3],
                },
                Atom {
                    atomic_number: 9,
                    position: [0.0, 0.0, bond],
                },
            ],
            0,
        )
        .unwrap();
        // Analytic Hessian of k(r-r0)^2/2 − μF cos(theta) at r=r0, theta=0.
        let strength = 0.016;
        let radial_force = 0.5;
        let cartesian = |strength: f64| {
            let force = [
                strength / (bond * bond),
                strength / (bond * bond),
                radial_force,
            ];
            let mut hessian = Matrix::zeros(6, 6);
            for (axis, curvature) in force.into_iter().enumerate() {
                hessian[(axis, axis)] = curvature;
                hessian[(axis + 3, axis + 3)] = curvature;
                hessian[(axis, axis + 3)] = -curvature;
                hessian[(axis + 3, axis)] = -curvature;
            }
            hessian
        };
        for (field, torque, rotations) in [
            (None, 0.0, 2),
            (Some([0.0; 3]), 0.0, 2),
            (Some([0.0, 0.0, 0.01]), strength, 0),
            (Some([0.0, 0.0, -0.01]), -strength, 0),
        ] {
            let modes = harmonic_modes_in_electric_field(
                &cartesian(torque),
                &molecule,
                RigidBodyTreatment::Project,
                Some(&masses),
                field,
            )
            .unwrap();
            assert_eq!(modes.projection.subspace.rotations, rotations);
            let retained: Vec<_> = modes
                .eigenvalues
                .iter()
                .zip(&modes.rigid_body)
                .filter_map(|(&lambda, &rigid)| (!rigid).then_some(lambda))
                .collect();
            let angular = torque / (reduced_mass * bond * bond);
            let stretch = radial_force / reduced_mass;
            let expected = if rotations == 0 {
                vec![angular, angular, stretch]
            } else {
                vec![stretch]
            };
            assert_eq!(retained.len(), expected.len());
            for (actual, reference) in retained.iter().zip(expected) {
                assert!(
                    (actual - reference).abs() < 1e-14,
                    "{actual} vs {reference}"
                );
            }
        }
        let nonlinear = harmonic_modes_in_electric_field(
            &Matrix::zeros(9, 9),
            &water(),
            RigidBodyTreatment::Project,
            None,
            Some([0.8, -0.3, 0.2]),
        )
        .unwrap();
        assert_eq!(nonlinear.projection.subspace.rank, 4);
        assert_eq!(
            nonlinear.rigid_body.iter().filter(|&&rigid| !rigid).count(),
            5
        );
    }

    #[test]
    fn isotopic_stretches_follow_reduced_mass_and_the_eckart_metric() {
        let axis = [1.0 / 3.0, 2.0 / 3.0, -2.0 / 3.0];
        let molecule = Molecule::new(
            vec![
                Atom {
                    atomic_number: 1,
                    position: [0.; 3],
                },
                Atom {
                    atomic_number: 1,
                    position: axis,
                },
            ],
            0,
        )
        .unwrap();
        let k = 0.35;
        let direction = [-axis[0], -axis[1], -axis[2], axis[0], axis[1], axis[2]];
        let mut hessian = Matrix::zeros(6, 6);
        for i in 0..6 {
            for j in 0..6 {
                hessian[(i, j)] = k * direction[i] * direction[j];
            }
        }
        for masses in [
            [1.008, 1.008],
            [2.016, 2.016],
            [1.008, 2.016],
            [2.016, 1.008],
        ] {
            let result = harmonic_modes_with_masses(
                &hessian,
                &molecule,
                RigidBodyTreatment::Project,
                Some(&masses),
            )
            .unwrap();
            let mu = masses[0] * masses[1] / (masses[0] + masses[1]);
            assert_eq!(&result.frequencies_cm[..5], [0.0; 5]);
            assert!(
                (result.frequencies_cm[5] / (FREQUENCY_AU_TO_CM * (k / mu).sqrt()) - 1.0).abs()
                    < 1e-12
            );
            let mode = &result.eigenvectors[5];
            for i in 0..3 {
                assert!(
                    (masses[0].sqrt() * mode[i] + masses[1].sqrt() * mode[i + 3]).abs() < 1e-12
                );
            }
            let contraction: f64 = direction
                .iter()
                .enumerate()
                .map(|(i, d)| d * mode[i] / masses[i / 3].sqrt())
                .sum();
            assert!((mu * contraction * contraction - 1.0).abs() < 1e-12);
        }
        for invalid in [
            &[1.0][..],
            &[1.0, 0.0],
            &[1.0, -1.0],
            &[1.0, f64::NAN],
            &[1.0, f64::INFINITY],
        ] {
            assert!(
                harmonic_modes_with_masses(
                    &hessian,
                    &molecule,
                    RigidBodyTreatment::Project,
                    Some(invalid)
                )
                .is_err()
            );
        }
    }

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
        .expect("water")
    }

    fn carbon_dioxide() -> Molecule {
        Molecule::new(
            vec![
                Atom {
                    atomic_number: 6,
                    position: [0.0, 0.0, 0.0],
                },
                Atom {
                    atomic_number: 8,
                    position: [0.0, 0.0, 2.196],
                },
                Atom {
                    atomic_number: 8,
                    position: [0.0, 0.0, -2.196],
                },
            ],
            0,
        )
        .expect("CO2")
    }

    fn argon() -> Molecule {
        Molecule::new(
            vec![Atom {
                atomic_number: 18,
                position: [0.31, -0.72, 1.04],
            }],
            0,
        )
        .expect("Ar")
    }

    /// Build a Cartesian Hessian with a KNOWN mass-weighted spectrum:
    /// `vibrational[k]` on the complement directions and `rigid[j]` on the
    /// rigid-body directions (the contamination a non-stationary geometry
    /// produces). `H = M^{1/2} A M^{1/2}`.
    fn synthetic_hessian(
        molecule: &Molecule,
        vibrational: &[f64],
        rigid: &[f64],
    ) -> (Matrix, RigidBodySubspace) {
        let nat = molecule.len();
        let n = 3 * nat;
        let subspace = rigid_body_subspace(molecule).expect("subspace");
        let complement = complement_basis(&subspace.vectors, n).expect("complement");
        assert_eq!(complement.len(), vibrational.len());
        assert_eq!(subspace.vectors.len(), rigid.len());
        let mut weighted = Matrix::zeros(n, n);
        for (value, vector) in vibrational.iter().zip(complement.iter()) {
            for row in 0..n {
                for col in 0..n {
                    weighted[(row, col)] += value * vector[row] * vector[col];
                }
            }
        }
        for (value, vector) in rigid.iter().zip(subspace.vectors.iter()) {
            for row in 0..n {
                for col in 0..n {
                    weighted[(row, col)] += value * vector[row] * vector[col];
                }
            }
        }
        (cartesian_from_mass_weighted(molecule, &weighted), subspace)
    }

    /// `H = M^{1/2} A M^{1/2}`: undo the mass weighting so a fixture with a
    /// designed mass-weighted spectrum can be fed through the public entries,
    /// which take a CARTESIAN Hessian.
    fn cartesian_from_mass_weighted(molecule: &Molecule, weighted: &Matrix) -> Matrix {
        let n = 3 * molecule.len();
        let mut sqrt_mass = Vec::with_capacity(n);
        for atom in molecule.atoms() {
            let mass = atomic_mass(atom.atomic_number).expect("mass");
            for _ in 0..3 {
                sqrt_mass.push(mass.sqrt());
            }
        }
        let mut cartesian = Matrix::zeros(n, n);
        for row in 0..n {
            for col in 0..n {
                cartesian[(row, col)] = weighted[(row, col)] * sqrt_mass[row] * sqrt_mass[col];
            }
        }
        cartesian.symmetrize();
        cartesian
    }

    /// `λ` (Eh/(amu·bohr²)) reproducing a target frequency in cm⁻¹.
    fn eigenvalue_for(frequency_cm: f64) -> f64 {
        let scaled = frequency_cm / FREQUENCY_AU_TO_CM;
        scaled.signum() * scaled * scaled
    }

    /// The floating-point floor for "`H'` annihilates the rigid-body space",
    /// derived rather than picked: forming `H'` costs `2r + 1` roundings of
    /// size `ε‖A‖` per entry and the matrix–vector product adds `√n` more, so
    /// `64·n·ε·‖A‖` sits comfortably above that and still far below anything
    /// physical. Not a knob — halving it must not change any verdict here.
    fn machine_floor(dimension: usize, scale: f64) -> f64 {
        64.0 * dimension as f64 * f64::EPSILON * scale.max(f64::MIN_POSITIVE)
    }

    /// The RANK question, on the three structures where the answer differs:
    /// six for a nonlinear molecule, FIVE for a linear one, THREE for a single
    /// atom — decided from the principal moments, with the gap that makes the
    /// decision auditable.
    #[test]
    fn the_rigid_body_rank_is_read_off_the_inertia_spectrum() {
        for (label, molecule, expected_rank, expected_rotations) in [
            ("water (nonlinear)", water(), 6usize, 3usize),
            ("CO2 (linear)", carbon_dioxide(), 5, 2),
            ("Ar (single atom)", argon(), 3, 0),
        ] {
            let subspace = rigid_body_subspace(&molecule).expect("subspace");
            eprintln!(
                "RIGID-BODY {label}: rank {} (rotations {}), moments {:.6e}/{:.6e}/{:.6e} \
                 amu*bohr^2, cut {:.3e}, singular-value gap {:.3e}, orthonormality {:.3e}",
                subspace.rank,
                subspace.rotations,
                subspace.principal_moments[0],
                subspace.principal_moments[1],
                subspace.principal_moments[2],
                subspace.rotational_rank_cut,
                subspace.rank_gap,
                subspace.orthonormality_residual
            );
            assert_eq!(subspace.rank, expected_rank, "{label}");
            assert_eq!(subspace.rotations, expected_rotations, "{label}");
            assert_eq!(subspace.vectors.len(), expected_rank, "{label}");
            assert!(
                subspace.orthonormality_residual < 1.0e-12,
                "{label}: basis is not orthonormal ({:.3e})",
                subspace.orthonormality_residual
            );
            // NON-VACUITY: a decision with no gap is a fixture problem.
            assert!(
                subspace.rank_gap > RANK_GAP_WARNING,
                "{label}: rank decision has no gap ({:.3e})",
                subspace.rank_gap
            );
            // NON-VACUITY: the generators must not be a zero basis.
            for vector in &subspace.vectors {
                let norm = vector.iter().map(|v| v * v).sum::<f64>().sqrt();
                assert!((norm - 1.0).abs() < 1.0e-12, "{label}: norm {norm}");
            }
        }
    }

    /// A periodic cell has NO rotational subspace: three acoustic modes, and
    /// the reason is symmetry (the lattice is fixed in space), not rank — the
    /// same molecule in a box still reports its inertia spectrum.
    #[test]
    fn a_periodic_cell_keeps_only_the_three_translations() {
        let crystal = water().with_cell(
            Lattice::new([[20.0, 0.0, 0.0], [0.0, 20.0, 0.0], [0.0, 0.0, 20.0]]).expect("cell"),
        );
        let subspace = rigid_body_subspace(&crystal).expect("subspace");
        assert_eq!(subspace.rank, 3);
        assert_eq!(subspace.rotations, 0);
        assert!(!subspace.rotations_available);
        // NON-VACUITY: the SAME geometry without a cell has six.
        assert_eq!(rigid_body_subspace(&water()).expect("molecular").rank, 6);
        // The inertia spectrum is still reported, and is non-degenerate here,
        // so the rank-3 answer really is the PBC rule and not a rank collapse.
        assert!(
            subspace.principal_moments[2] > 1.0,
            "{:?}",
            subspace.principal_moments
        );
    }

    /// THE decisive fixture. A Hessian whose exact mass-weighted spectrum is
    /// known: three vibrations at 1600/3600/3700 cm⁻¹, ONE GENUINE SOFT MODE
    /// at 12 cm⁻¹, one IMAGINARY mode at −240 cm⁻¹, and rigid-body directions
    /// contaminated the way a NON-STATIONARY geometry contaminates them —
    /// translations at 0 (translational invariance is exact everywhere) and
    /// rotations at 900 cm⁻¹.
    ///
    /// The probe is a 4-atom nonlinear molecule, so `3N = 12` splits into 6
    /// rigid-body directions and 6 vibrations, and the raw spectrum sorted by
    /// frequency is
    /// `[−240, 0, 0, 0, 12, 830, 900, 910, 920, 1600, 3600, 3700]`.
    ///
    /// Any "the six smallest `|ω|` are translation/rotation" rule then picks
    /// `{0, 0, 0, 12, −240, 830}` as rigid-body: it throws away the 12 cm⁻¹
    /// vibration AND the imaginary mode, and promotes a rotation to a
    /// vibration. The projection gets all six vibrations exactly right,
    /// because it never looks at a frequency. THAT is what this change buys,
    /// and the fixture is built so the two answers cannot coincide.
    #[test]
    fn a_soft_real_mode_survives_where_a_threshold_rule_misclassifies_it() {
        let probe = Molecule::new(
            vec![
                Atom {
                    atomic_number: 6,
                    position: [0.0, 0.0, 0.0],
                },
                Atom {
                    atomic_number: 1,
                    position: [1.19, 1.19, 1.19],
                },
                Atom {
                    atomic_number: 1,
                    position: [-1.19, -1.19, 1.19],
                },
                Atom {
                    atomic_number: 8,
                    position: [1.19, -1.19, -1.19],
                },
            ],
            0,
        )
        .expect("probe");
        let vibrations_cm = [-240.0, 12.0, 830.0, 1600.0, 3600.0, 3700.0];
        let rotations_cm = [900.0, 910.0, 920.0];
        let vibrational: Vec<f64> = vibrations_cm.iter().map(|f| eigenvalue_for(*f)).collect();
        // Translations carry EXACTLY zero curvature at any geometry
        // (translational invariance); the rotations carry the contamination a
        // non-stationary structure produces.
        let mut rigid_cm = vec![0.0f64; 3];
        rigid_cm.extend_from_slice(&rotations_cm);
        let rigid: Vec<f64> = rigid_cm.iter().map(|f| eigenvalue_for(*f)).collect();
        let (cartesian, subspace) = synthetic_hessian(&probe, &vibrational, &rigid);
        assert_eq!(subspace.rank, 6);

        let projected = harmonic_modes(&cartesian, &probe, RigidBodyTreatment::Project)
            .expect("projected modes");
        let raw = harmonic_modes(&cartesian, &probe, RigidBodyTreatment::Keep).expect("raw modes");

        eprintln!(
            "SOFT-MODE FIXTURE: raw spectrum {:?}",
            raw.frequencies_cm
                .iter()
                .map(|f| format!("{f:.3}"))
                .collect::<Vec<_>>()
        );
        eprintln!(
            "SOFT-MODE FIXTURE: projected vibrations {:?}",
            projected
                .vibrational_frequencies_cm()
                .iter()
                .map(|f| format!("{f:.3}"))
                .collect::<Vec<_>>()
        );

        // What the projection returns: exactly the six planted vibrations.
        let mut expected = vibrations_cm.to_vec();
        expected.sort_by(|a, b| a.total_cmp(b));
        let have = projected.vibrational_frequencies_cm();
        assert_eq!(have.len(), 6, "{have:?}");
        let mut worst = 0.0f64;
        for (h, e) in have.iter().zip(expected.iter()) {
            worst = worst.max((h - e).abs());
        }
        assert!(
            worst < 1.0e-6,
            "planted vibrations moved by {worst:.3e} cm^-1"
        );

        // NON-VACUITY of the fixture: the raw spectrum really does contain the
        // rotational contamination, so a threshold rule really is forced to
        // choose. Without this the comparison below could pass on a spectrum
        // that never had the trap in it.
        let above_500 = raw
            .frequencies_cm
            .iter()
            .filter(|f| f.abs() > 500.0 && f.abs() < 1000.0)
            .count();
        assert!(
            above_500 >= 3,
            "the fixture has no rotational contamination: {:?}",
            raw.frequencies_cm
        );

        // What the abolished rule would have returned: order by |ω| and call
        // the first six rigid-body.
        let mut by_magnitude: Vec<f64> = raw.frequencies_cm.clone();
        by_magnitude.sort_by(|a, b| a.abs().total_cmp(&b.abs()));
        let threshold_rule_vibrations: Vec<f64> = {
            let mut kept = by_magnitude[6..].to_vec();
            kept.sort_by(|a, b| a.total_cmp(b));
            kept
        };
        eprintln!(
            "SOFT-MODE FIXTURE: the abolished 'smallest six are T/R' rule keeps {:?}",
            threshold_rule_vibrations
                .iter()
                .map(|f| format!("{f:.3}"))
                .collect::<Vec<_>>()
        );
        // It loses the soft mode ...
        assert!(
            !threshold_rule_vibrations
                .iter()
                .any(|f| (f - 12.0).abs() < 1.0),
            "the threshold rule was supposed to swallow the 12 cm^-1 mode"
        );
        // ... and the imaginary one ...
        assert!(
            !threshold_rule_vibrations.iter().any(|f| *f < -100.0),
            "the threshold rule was supposed to swallow the imaginary mode"
        );
        // ... while the projection keeps both.
        assert!(have.iter().any(|f| (f - 12.0).abs() < 1.0e-3));
        assert!(have.iter().any(|f| (f + 240.0).abs() < 1.0e-3));
        // ... and it promoted a rotation to a "vibration".
        assert!(
            threshold_rule_vibrations
                .iter()
                .any(|f| (*f - 900.0).abs() < 30.0),
            "the threshold rule was supposed to promote a rotation"
        );
    }

    /// The projection annihilates the rigid-body directions to MACHINE
    /// PRECISION — the measured statement, not the tautology that their
    /// eigenvalue was assigned zero. Checked on all three ranks.
    #[test]
    fn the_projected_hessian_annihilates_the_rigid_body_directions() {
        for (label, molecule, rank) in [
            ("water", water(), 6usize),
            ("CO2", carbon_dioxide(), 5),
            ("Ar", argon(), 3),
        ] {
            let n = 3 * molecule.len();
            assert_eq!(
                rigid_body_subspace(&molecule).expect("subspace").rank,
                rank,
                "{label}: the fixture's rank changed"
            );
            let vibrations = n - rank;
            // A generic, deliberately CONTAMINATED Hessian: nonzero on the
            // rigid-body block too.
            let vibrational: Vec<f64> = (0..vibrations)
                .map(|k| eigenvalue_for(300.0 + 250.0 * k as f64))
                .collect();
            let rigid: Vec<f64> = (0..rank)
                .map(|k| eigenvalue_for(140.0 + 37.0 * k as f64))
                .collect();
            let (cartesian, _) = synthetic_hessian(&molecule, &vibrational, &rigid);
            let modes =
                harmonic_modes(&cartesian, &molecule, RigidBodyTreatment::Project).expect("modes");
            let report = &modes.projection;
            eprintln!(
                "PROJECTION {label}: ||A||_F {:.6e}, ||PAP||_F {:.6e} (translation block \
                 {:.3e}, rotation block {:.3e}), ||H'u||_inf {:.3e}, ASR {:.3e} Eh/bohr^2",
                report.hessian_frobenius,
                report.projected_frobenius,
                report.translation_block_frobenius,
                report.rotation_block_frobenius,
                report.residual_on_subspace,
                report.translation_sum_rule_residual
            );
            assert_eq!(modes.rigid_body.iter().filter(|r| **r).count(), rank);
            assert_eq!(modes.frequencies_cm.len(), n);
            // NON-VACUITY: an all-zero Hessian would satisfy every bound below.
            assert!(
                report.hessian_frobenius > 1.0e-6,
                "{label}: vacuous, ||A||_F = {:.3e}",
                report.hessian_frobenius
            );
            assert!(
                report.projected_frobenius > 1.0e-8,
                "{label}: vacuous, nothing was projected away ({:.3e})",
                report.projected_frobenius
            );
            // The measured annihilation, against the derived floor.
            let floor = machine_floor(n, report.hessian_frobenius);
            assert!(
                report.residual_on_subspace <= floor,
                "{label}: H' does not annihilate the rigid-body space ({:.3e} vs floor \
                 {floor:.3e}, ||A|| {:.3e})",
                report.residual_on_subspace,
                report.hessian_frobenius
            );
            // Every rigid-body mode carries EXACTLY zero.
            for (frequency, rigid) in modes.frequencies_cm.iter().zip(modes.rigid_body.iter()) {
                if *rigid {
                    assert_eq!(frequency.to_bits(), 0.0f64.to_bits());
                }
            }
            // The vibrations are exactly the planted ones.
            let mut expected: Vec<f64> =
                (0..vibrations).map(|k| 300.0 + 250.0 * k as f64).collect();
            expected.sort_by(|a, b| a.total_cmp(b));
            let have = modes.vibrational_frequencies_cm();
            assert_eq!(have.len(), vibrations, "{label}");
            for (h, e) in have.iter().zip(expected.iter()) {
                assert!(
                    (h - e).abs() < 1.0e-6,
                    "{label}: {h:.6} vs planted {e:.6} cm^-1"
                );
            }
        }
    }

    /// The reduced-space route IS the eigendecomposition of
    /// `H' = (1−P) A (1−P)`: diagonalising the full `H'` must reproduce the
    /// same nonzero spectrum, with `rank` eigenvalues at machine zero.
    ///
    /// This is what keeps "exactly zero by construction" from being a
    /// tautology — the full-space route measures the zeros rather than
    /// assigning them.
    #[test]
    fn the_reduced_route_matches_diagonalising_the_full_projected_hessian() {
        let molecule = water();
        let n = 3 * molecule.len();
        let vibrational: Vec<f64> = [1500.0, 3400.0, 3550.0]
            .iter()
            .map(|f| eigenvalue_for(*f))
            .collect();
        let rigid: Vec<f64> = [0.0, 0.0, 0.0, 700.0, 750.0, 800.0]
            .iter()
            .map(|f| eigenvalue_for(*f))
            .collect();
        let (cartesian, subspace) = synthetic_hessian(&molecule, &vibrational, &rigid);
        let projection = project_rigid_body(&cartesian, &molecule, &subspace).expect("projection");
        let full = generalized_symmetric_eigen(&projection.projected, &Matrix::identity(n))
            .expect("full H' eigen");
        let mut full_values = full.values.clone();
        full_values.sort_by(|a, b| a.total_cmp(b));

        let modes =
            harmonic_modes(&cartesian, &molecule, RigidBodyTreatment::Project).expect("modes");
        let scale = projection.report.hessian_frobenius;
        let mut worst = 0.0f64;
        for (a, b) in full_values.iter().zip(modes.eigenvalues.iter()) {
            worst = worst.max((a - b).abs());
        }
        let floor = machine_floor(n, scale);
        let zeros = full_values
            .iter()
            .filter(|value| value.abs() <= floor)
            .count();
        eprintln!(
            "REDUCED vs FULL H': worst eigenvalue difference {worst:.3e}, full-space zeros \
             {zeros} (floor {floor:.3e}, ||A||_F = {scale:.3e})"
        );
        assert!(scale > 1.0e-6, "vacuous fixture");
        assert_eq!(zeros, subspace.rank, "{full_values:?}");
        assert!(
            worst <= floor,
            "the reduced route is not the H' eigendecomposition: {worst:.3e} > {floor:.3e}"
        );
    }

    /// `‖(1−P) A P‖_F` is MEASURED, and it is the quantity that bounds how far
    /// projecting can move a genuine frequency.
    ///
    /// The fixture plants a known mass-weighted spectrum and then a rank-one
    /// coupling `c(u rᵀ + r uᵀ)` between ONE rotation `r` and ONE vibration
    /// `u` — exactly the contamination a non-stationary geometry produces.
    /// Two things follow analytically and are both checked:
    ///
    /// - `‖(1−P) A P‖_F = |c|` exactly, so the reported number is verifiable
    ///   rather than merely plausible (and it is ~0 on the uncoupled fixture,
    ///   which is the non-vacuity contrast);
    /// - `Qᵀ A Q` is untouched by the coupling (`Qᵀu = 0`), so the PROJECTED
    ///   route returns the planted vibrations exactly while the UNPROJECTED
    ///   one moves them — by no more than `|c|`, which is Weyl's inequality
    ///   for the discarded off-diagonal block, checked here entry by entry.
    ///
    /// That is what makes "the projection did not move a real frequency" a
    /// measurement against the Hessian's own noise instead of a chosen
    /// tolerance.
    #[test]
    fn the_coupling_block_is_measured_and_bounds_the_shift_of_a_genuine_frequency() {
        let molecule = water();
        let n = 3 * molecule.len();
        let subspace = rigid_body_subspace(&molecule).expect("subspace");
        let complement = complement_basis(&subspace.vectors, n).expect("complement");
        let vibrations_cm = [1600.0f64, 3600.0, 3750.0];
        // Translations carry exactly zero curvature at every geometry; the
        // rotations carry the O(gradient) contamination.
        let rigid_cm = [0.0f64, 0.0, 0.0, 400.0, 450.0, 500.0];
        let mut weighted = Matrix::zeros(n, n);
        for (frequency, vector) in vibrations_cm.iter().zip(complement.iter()) {
            let value = eigenvalue_for(*frequency);
            for row in 0..n {
                for col in 0..n {
                    weighted[(row, col)] += value * vector[row] * vector[col];
                }
            }
        }
        for (frequency, vector) in rigid_cm.iter().zip(subspace.vectors.iter()) {
            let value = eigenvalue_for(*frequency);
            for row in 0..n {
                for col in 0..n {
                    weighted[(row, col)] += value * vector[row] * vector[col];
                }
            }
        }
        let mut block_diagonal_spectrum: Vec<f64> = vibrations_cm
            .iter()
            .chain(rigid_cm.iter())
            .map(|f| eigenvalue_for(*f))
            .collect();
        block_diagonal_spectrum.sort_by(|a, b| a.total_cmp(b));

        // (a) uncoupled: the coupling block must vanish.
        let clean = cartesian_from_mass_weighted(&molecule, &weighted);
        let clean_report = project_rigid_body(&clean, &molecule, &subspace)
            .expect("clean projection")
            .report;
        let clean_floor = machine_floor(n, clean_report.hessian_frobenius);
        eprintln!(
            "COUPLING BLOCK: uncoupled ||(1-P)AP||_F {:.3e} (floor {clean_floor:.3e}, \
             ||A||_F {:.3e})",
            clean_report.vibrational_coupling_frobenius, clean_report.hessian_frobenius
        );
        assert!(clean_report.hessian_frobenius > 1.0e-6, "vacuous fixture");
        assert!(
            clean_report.vibrational_coupling_frobenius <= clean_floor,
            "a block-diagonal Hessian must have no coupling block: {:.3e}",
            clean_report.vibrational_coupling_frobenius
        );

        // (b) plant a KNOWN coupling between rotation 3 and vibration 0.
        // Deliberately LARGE (comparable to the eigenvalue gap it bridges):
        // Weyl's bound is first order while the actual shift of a
        // well-separated pair is second order, so at a physically-sized
        // coupling the inequality would hold with nothing to measure. At this
        // size the exact 2x2 shift is ~20% of the bound, which is what makes
        // the check a test of the bound rather than of its slack.
        let planted = 2.0e-2f64;
        let rotation = &subspace.vectors[3];
        let vibration = &complement[0];
        for row in 0..n {
            for col in 0..n {
                weighted[(row, col)] +=
                    planted * (rotation[row] * vibration[col] + vibration[row] * rotation[col]);
            }
        }
        let coupled = cartesian_from_mass_weighted(&molecule, &weighted);
        let projected =
            harmonic_modes(&coupled, &molecule, RigidBodyTreatment::Project).expect("projected");
        let raw = harmonic_modes(&coupled, &molecule, RigidBodyTreatment::Keep).expect("raw");
        let measured = projected.projection.vibrational_coupling_frobenius;
        let floor = machine_floor(n, projected.projection.hessian_frobenius);
        eprintln!(
            "COUPLING BLOCK: planted |c| {planted:.6e}, measured ||(1-P)AP||_F {measured:.6e} \
             (floor {floor:.3e})"
        );
        assert!(
            (measured - planted).abs() <= floor,
            "the reported coupling block is not ||(1-P)AP||_F: {measured:.6e} vs {planted:.6e}"
        );

        // The projected route is BLIND to the coupling: Qᵀ A Q is unchanged.
        let mut expected = vibrations_cm.to_vec();
        expected.sort_by(|a, b| a.total_cmp(b));
        let have = projected.vibrational_frequencies_cm();
        assert_eq!(have.len(), 3, "{have:?}");
        let mut projected_shift = 0.0f64;
        for (h, e) in have.iter().zip(expected.iter()) {
            projected_shift = projected_shift.max((h - e).abs());
        }

        // The unprojected route is NOT: Weyl bounds every index-matched
        // eigenvalue shift by the coupling block's norm.
        let mut raw_shift = 0.0f64;
        for (a, b) in raw.eigenvalues.iter().zip(block_diagonal_spectrum.iter()) {
            raw_shift = raw_shift.max((a - b).abs());
        }
        eprintln!(
            "COUPLING BLOCK: projected vibrations move {projected_shift:.3e} cm^-1; the raw \
             spectrum's worst eigenvalue shift is {raw_shift:.3e} Eh/(amu*bohr^2) against the \
             Weyl bound {measured:.3e}"
        );
        assert!(
            projected_shift < 1.0e-6,
            "the projection moved a planted vibration by {projected_shift:.3e} cm^-1"
        );
        // NON-VACUITY: the coupling really does perturb the raw spectrum, so
        // the bound below is being tested rather than trivially satisfied.
        assert!(
            raw_shift > 1.0e-2 * measured,
            "the fixture's coupling does not perturb the raw spectrum ({raw_shift:.3e})"
        );
        assert!(
            raw_shift <= measured,
            "Weyl violated: the raw spectrum moved {raw_shift:.3e} against a coupling block of \
             {measured:.3e}"
        );
    }

    /// A single atom: three rigid-body directions and NO vibrations, with the
    /// complement empty. The eigenproblem must not be entered at dimension 0.
    #[test]
    fn a_single_atom_has_three_rigid_body_modes_and_no_vibrations() {
        let molecule = argon();
        let cartesian = Matrix::zeros(3, 3);
        let modes =
            harmonic_modes(&cartesian, &molecule, RigidBodyTreatment::Project).expect("modes");
        assert_eq!(modes.frequencies_cm.len(), 3);
        assert!(modes.rigid_body.iter().all(|rigid| *rigid));
        assert!(modes.vibrational_frequencies_cm().is_empty());
        assert!(modes.frequencies_cm.iter().all(|f| *f == 0.0));
    }

    /// The translational sum rule is measured, and a Hessian that breaks it
    /// is FLAGGED rather than quietly projected. Non-vacuity: a clean Hessian
    /// on the same geometry produces no warning.
    #[test]
    fn a_broken_translational_sum_rule_is_reported() {
        let molecule = water();
        let vibrational: Vec<f64> = [1500.0, 3400.0, 3550.0]
            .iter()
            .map(|f| eigenvalue_for(*f))
            .collect();
        let rigid = vec![0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        let (clean, _) = synthetic_hessian(&molecule, &vibrational, &rigid);
        let clean_modes =
            harmonic_modes(&clean, &molecule, RigidBodyTreatment::Project).expect("clean");
        eprintln!(
            "ASR: clean fixture residual {:.3e} Eh/bohr^2",
            clean_modes.projection.translation_sum_rule_residual
        );
        assert!(
            clean_modes.warnings.is_empty(),
            "{:?}",
            clean_modes.warnings
        );
        assert!(
            clean_modes.projection.translation_sum_rule_residual < TRANSLATION_SUM_RULE_WARNING
        );

        let mut broken = clean.clone();
        broken[(0, 0)] += 1.0e-2;
        broken[(3, 0)] += 1.0e-2;
        broken.symmetrize();
        let broken_modes =
            harmonic_modes(&broken, &molecule, RigidBodyTreatment::Project).expect("broken");
        eprintln!(
            "ASR: broken fixture residual {:.3e} Eh/bohr^2, warnings {:?}",
            broken_modes.projection.translation_sum_rule_residual, broken_modes.warnings
        );
        assert!(
            broken_modes.projection.translation_sum_rule_residual > TRANSLATION_SUM_RULE_WARNING
        );
        assert!(
            broken_modes
                .warnings
                .iter()
                .any(|line| line.contains("translational sum rule")),
            "{:?}",
            broken_modes.warnings
        );
        // The projection still runs and still annihilates the subspace.
        assert!(
            broken_modes.projection.residual_on_subspace
                <= machine_floor(9, broken_modes.projection.hessian_frobenius)
        );
    }
}
