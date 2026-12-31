// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Symmetry zero modes of the response operator of a LINEAR (or single-atom)
//! open-shell reference.
//!
//! The electronic energy of a molecule whose nuclei all lie on one line is
//! invariant under a rotation of the electrons about that line. For a state
//! with a partly filled degenerate shell (a ²Π radical such as OH or NO, the
//! ³Σ⁻ of O2 is cylindrical and has none) the rotation moves the state:
//! turning the π hole about the axis is a direction of ZERO curvature of the
//! orbital Hessian `D + K̃`. The SCF lands on one orientation of the hole,
//! which one depending on where it started, and the response solve then
//! carries a zero mode. A nuclear, field or strain perturbation that keeps
//! the symmetry does not see it, so the derivative is well defined; but CG
//! picks the mode up from rounding and either takes a huge step along it or
//! meets a negative curvature of −1e-26 and refuses the state as "not a
//! minimum". That is the orientation-dependent failure of the linear-radical
//! Hessian (2026-12-29).
//!
//! The mode is built here from the orbital angular momentum about the axis:
//! rotating every orbital by `δθ` about the unit axis `n` through a point on
//! it changes `φ_i` by `−δθ n·(r×∇)φ_i`, and because every atom is on the
//! axis each shell's rotation stays inside the shell, so in the converged
//! orbitals the virtual–occupied amplitude of the rotation is exactly
//!
//! ```text
//!   Z_σ,ai = −C_σ,aᵀ (n·M) C_σ,i ,   M_α = Σ ε_αβγ ⟨μ|(r−O)_β ∂_γ|ν⟩
//! ```
//!
//! ([`crate::magnetic::giao::angular_momentum_matrices`]). A single atom has
//! three such modes (any axis). [`crate::response::solver::solve`] verifies
//! every mode before using it: zero curvature (else it is dropped and the
//! solve runs as before) and a right-hand side blind to it (else the
//! derivative is undefined and refused by name).

use crate::error::Result;
use crate::hessian::cpscf_uhf::UcphfSystem;
use crate::integrals::GeneratedScfState;
use crate::matrix::Matrix;
use crate::molecule::Molecule;

use super::solver::{Amplitude, ResponseSystem};

/// Largest distance (bohr) of an atom from the line through the two atoms
/// farthest apart at which the molecule CAN count as linear: a prefilter.
/// The decision itself is the vibrational analysis's rotational rank
/// ([`crate::hessian::rigid_body::rigid_body_subspace`]), so the zero mode is
/// projected exactly when the frequencies treat the molecule as linear.
pub const LINEARITY_TOLERANCE: f64 = 1.0e-6;

/// The axis of a NEARLY linear molecule: the line through its two farthest
/// atoms when every atom lies within `tolerance` (bohr) of it, for a
/// molecule that [`invariant_axes`] does not count as linear. The rotation
/// about it is then not a symmetry but a SOFT direction, whose curvature
/// [`crate::response::soft_reference`] measures.
pub fn near_axis(molecule: &Molecule, tolerance: f64) -> Option<[f64; 3]> {
    if molecule.cell().is_some() || molecule.len() < 3 || !invariant_axes(molecule).is_empty() {
        return None;
    }
    let atoms = molecule.atoms();
    let mut best = (0usize, 0usize, 0.0f64);
    for i in 0..atoms.len() {
        for j in i + 1..atoms.len() {
            let d: f64 = (0..3)
                .map(|k| (atoms[i].position[k] - atoms[j].position[k]).powi(2))
                .sum::<f64>()
                .sqrt();
            if d > best.2 {
                best = (i, j, d);
            }
        }
    }
    let origin = atoms[best.0].position;
    let axis: [f64; 3] = std::array::from_fn(|k| (atoms[best.1].position[k] - origin[k]) / best.2);
    atoms
        .iter()
        .all(|atom| {
            let r: [f64; 3] = std::array::from_fn(|k| atom.position[k] - origin[k]);
            let along: f64 = (0..3).map(|k| r[k] * axis[k]).sum();
            (0..3).map(|k| (r[k] - along * axis[k]).powi(2)).sum::<f64>().sqrt() <= tolerance
        })
        .then_some(axis)
}

/// The rotation about `axis` (through the first atom) as an amplitude in
/// the layout of `response_system`, one propagator per spin channel.
pub(crate) fn rotation_mode_about(
    molecule: &Molecule,
    generated: &GeneratedScfState,
    propagators: &[&crate::hessian::cpscf::OccVirtResponsePropagator],
    response_system: &ResponseSystem<f64>,
    axis: [f64; 3],
) -> Result<Amplitude<f64>> {
    let moments = crate::magnetic::giao::angular_momentum_matrices(
        &generated.scc_potential,
        crate::magnetic::giao::MomentOrigin::Global(molecule.atoms()[0].position),
    )?;
    let n = moments[0].nrows();
    let mut generator = Matrix::zeros(n, n);
    for (k, moment) in moments.iter().enumerate() {
        generator.add_scaled_assign(moment, -axis[k])?;
    }
    let per_spin: Vec<Matrix> = propagators
        .iter()
        .map(|propagator| {
            let c = &propagator.orbital_coefficients;
            c.transpose().mul(&generator)?.mul(c)
        })
        .collect::<Result<_>>()?;
    let refs: Vec<&Matrix> = per_spin.iter().collect();
    Amplitude::from_ov_matrices(response_system, &refs)
}

/// Smallest virtual–occupied element of a rotation about the axis that counts
/// as a turn of the state. A cylindrical state leaves the rounding and the SCF
/// residual; a partly filled degenerate shell leaves an element of order one.
const ORBITAL_MOMENT_TOLERANCE: f64 = 1.0e-4;

/// Refuse a state that a rotation of the electrons about the line of the
/// nuclei (about any axis for an atom) turns into another state of the same
/// energy. Such a state belongs to a degenerate set with orbital angular
/// momentum, whose energy is LINEAR in a magnetic field (the orbital Zeeman
/// effect), so no second derivative with respect to the field exists.
///
/// The response operator of the imaginary sector does not show this: the
/// charge terms of the model depend on shell charges, which are the same for
/// `π_x` and `π_x + iπ_y`, while the exchange is not, so the direction that
/// reaches the orbital moment has a curvature of the order of `(xy|xy)`.
pub(crate) fn refuse_orbital_moment(
    generated: &GeneratedScfState,
    propagators: &[&crate::hessian::cpscf::OccVirtResponsePropagator],
    system: &ResponseSystem<f64>,
) -> Result<()> {
    let molecule = &generated.scc_potential.molecule;
    for axis in invariant_axes(molecule) {
        let mode = rotation_mode_about(molecule, generated, propagators, system, axis)?;
        let turn = mode
            .to_ov_matrices(system)?
            .iter()
            .map(Matrix::max_abs)
            .fold(0.0, f64::max);
        if turn > ORBITAL_MOMENT_TOLERANCE {
            return Err(crate::error::GxtbError::InvalidInput(format!(
                "magnetic response: the reference state is orbitally degenerate. Turning its \
                 electrons about the axis ({:.4}, {:.4}, {:.4}) through the nuclei gives another \
                 state of the same energy (rotation amplitude {turn:.2e}), so its energy is \
                 linear in a magnetic field and the static second derivative does not exist",
                axis[0], axis[1], axis[2]
            )));
        }
    }
    Ok(())
}

/// The rotation axes of `molecule` that leave every nucleus in place: the
/// molecular axis of a linear molecule, the three Cartesian axes of a single
/// atom, none otherwise (or for a periodic input).
pub fn invariant_axes(molecule: &Molecule) -> Vec<[f64; 3]> {
    if molecule.cell().is_some() {
        return Vec::new();
    }
    let atoms = molecule.atoms();
    match atoms.len() {
        0 => Vec::new(),
        1 => vec![[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        _ => {
            let mut best = (0usize, 0usize, 0.0f64);
            for i in 0..atoms.len() {
                for j in i + 1..atoms.len() {
                    let d: f64 = (0..3)
                        .map(|k| (atoms[i].position[k] - atoms[j].position[k]).powi(2))
                        .sum::<f64>()
                        .sqrt();
                    if d > best.2 {
                        best = (i, j, d);
                    }
                }
            }
            if best.2 <= 0.0 {
                return Vec::new();
            }
            let origin = atoms[best.0].position;
            let axis: [f64; 3] =
                std::array::from_fn(|k| (atoms[best.1].position[k] - origin[k]) / best.2);
            // Linear exactly when the vibrational analysis counts two
            // rotations (`hessian::rigid_body`, a floating-point resolution
            // cut on the moments of inertia), so the response and the
            // projection of the frequencies agree on which molecules have
            // the axial zero mode. A geometric tolerance of its own let a
            // bend of 1e-6 Å be linear here and bent there, and the bending
            // frequency of a partly filled π shell then depended on its
            // orientation.
            let near = atoms.iter().all(|atom| {
                let r: [f64; 3] = std::array::from_fn(|k| atom.position[k] - origin[k]);
                let along: f64 = (0..3).map(|k| r[k] * axis[k]).sum();
                let off: f64 = (0..3).map(|k| (r[k] - along * axis[k]).powi(2)).sum::<f64>().sqrt();
                off <= LINEARITY_TOLERANCE
            });
            let linear = near
                && crate::hessian::rigid_body::rigid_body_subspace(molecule)
                    .is_ok_and(|subspace| subspace.rotations == 2);
            if linear { vec![axis] } else { Vec::new() }
        }
    }
}

/// The per-spin virtual–occupied amplitudes of the rotations about every
/// [`invariant_axes`] axis, in the layout of `response_system` (built from
/// `ucphf`). Empty for a nonlinear or periodic input. A mode whose amplitude
/// vanishes (a cylindrical state) is still returned; the solver drops it by
/// its norm.
pub(crate) fn axial_rotation_modes(
    molecule: &Molecule,
    generated: &GeneratedScfState,
    ucphf: &UcphfSystem,
    response_system: &ResponseSystem<f64>,
) -> Result<Vec<Amplitude<f64>>> {
    axial_rotation_modes_for(molecule, generated, &[&ucphf.alpha, &ucphf.beta], response_system)
}

/// [`axial_rotation_modes`] for any spin layout: one propagator per spin
/// channel of `response_system` (one for a restricted closed shell, whose
/// doubly filled π orbital breaks the axial symmetry the same way a hole
/// does).
pub(crate) fn axial_rotation_modes_for(
    molecule: &Molecule,
    generated: &GeneratedScfState,
    propagators: &[&crate::hessian::cpscf::OccVirtResponsePropagator],
    response_system: &ResponseSystem<f64>,
) -> Result<Vec<Amplitude<f64>>> {
    let axes = invariant_axes(molecule);
    if axes.is_empty() {
        return Ok(Vec::new());
    }
    let origin = molecule.atoms()[0].position;
    let moments = crate::magnetic::giao::angular_momentum_matrices(
        &generated.scc_potential,
        crate::magnetic::giao::MomentOrigin::Global(origin),
    )?;
    let mut modes = Vec::with_capacity(axes.len());
    for axis in axes {
        let n = moments[0].nrows();
        let mut generator = Matrix::zeros(n, n);
        for (k, moment) in moments.iter().enumerate() {
            generator.add_scaled_assign(moment, -axis[k])?;
        }
        let per_spin: Vec<Matrix> = propagators
            .iter()
            .map(|propagator| {
                let c = &propagator.orbital_coefficients;
                c.transpose().mul(&generator)?.mul(c)
            })
            .collect::<Result<_>>()?;
        let refs: Vec<&Matrix> = per_spin.iter().collect();
        modes.push(Amplitude::from_ov_matrices(response_system, &refs)?);
    }
    Ok(modes)
}

/// [`ResponseSystem::molecular_unrestricted`] with the axial zero modes of
/// `molecule` attached (none for a nonlinear or periodic input, so the system
/// is then the plain one).
pub(crate) fn molecular_unrestricted_with_axial_modes(
    molecule: &Molecule,
    generated: &GeneratedScfState,
    ucphf: &UcphfSystem,
) -> Result<ResponseSystem<f64>> {
    let system = ResponseSystem::molecular_unrestricted(ucphf)?;
    let modes = axial_rotation_modes(molecule, generated, ucphf, &system)?;
    system.with_null_space(modes)
}

/// [`ResponseSystem::molecular_restricted`] with the axial zero modes of
/// `molecule` attached.
pub(crate) fn molecular_restricted_with_axial_modes(
    molecule: &Molecule,
    generated: &GeneratedScfState,
    propagator: &crate::hessian::cpscf::OccVirtResponsePropagator,
) -> Result<ResponseSystem<f64>> {
    let system = ResponseSystem::molecular_restricted(propagator)?;
    let modes = axial_rotation_modes_for(molecule, generated, &[propagator], &system)?;
    system.with_null_space(modes)
}
