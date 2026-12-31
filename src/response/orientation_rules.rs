// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.

//! The decision rules of the π-orientation step
//! ([`super::pi_orientation`]) and of the soft-rotation flag of the Hessian,
//! as plain functions of numbers and flags.
//!
//! The file uses nothing from the crate, so the Kani harnesses in
//! `validation/kani/orientation` prove properties of THIS file (they include
//! it by path). What they prove, and what they do not, is listed in that
//! directory's README.

/// Which of two energies is lower, by more than a resolution.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EnergyOrder {
    /// The first state is lower by more than the resolution.
    FirstLower,
    /// The second state is lower by more than the resolution.
    SecondLower,
    /// Within the resolution, or not decidable (a non-finite energy or
    /// resolution, or a negative resolution).
    Unresolved,
}

/// Compare two energies. A NaN or infinite input never decides.
pub fn order_by_energy(energies: [f64; 2], resolution: f64) -> EnergyOrder {
    if !(energies[0].is_finite() && energies[1].is_finite() && resolution.is_finite() && resolution >= 0.0)
    {
        return EnergyOrder::Unresolved;
    }
    let difference = energies[1] - energies[0];
    if difference > resolution {
        EnergyOrder::FirstLower
    } else if difference < -resolution {
        EnergyOrder::SecondLower
    } else {
        EnergyOrder::Unresolved
    }
}

/// The state to keep from the two symmetric seeds at the molecule's own
/// geometry: `Some(0)` in-plane, `Some(1)` perpendicular, `None` when the
/// probe geometry has to decide. A seed whose SCF left its orientation is
/// not a candidate when the other one stayed on its own.
pub fn choose_at_geometry(landed: [bool; 2], energies: [f64; 2], resolution: f64) -> Option<usize> {
    if landed[0] != landed[1] {
        return Some(usize::from(landed[1]));
    }
    match order_by_energy(energies, resolution) {
        EnergyOrder::FirstLower => Some(0),
        EnergyOrder::SecondLower => Some(1),
        EnergyOrder::Unresolved => None,
    }
}

/// The state to keep from the probe geometry's energies, and whether the
/// two stayed unresolved there too (`degenerate`; the in-plane state is then
/// kept, and the result must be flagged).
pub fn choose_on_probe(probe_energies: [f64; 2], resolution: f64) -> (usize, bool) {
    match order_by_energy(probe_energies, resolution) {
        EnergyOrder::FirstLower => (0, false),
        EnergyOrder::SecondLower => (1, false),
        EnergyOrder::Unresolved => (0, true),
    }
}

/// Whether the kept state sits on a symmetric orientation: decided, and its
/// measured asymmetry below `bound`. A NaN asymmetry is never oriented.
pub fn is_oriented(degenerate: bool, final_asymmetry: f64, bound: f64) -> bool {
    !degenerate && final_asymmetry < bound
}

/// The warnings a Hessian reference gets, from the orientation step's
/// outcome (`None` where the step did not run) and the soft-rotation check.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ReferenceFlags {
    /// The orientation step ran and did not settle the orientation.
    pub undetermined_orientation: bool,
    /// The soft-rotation check's own warning stands.
    pub soft_rotation: bool,
}

impl ReferenceFlags {
    /// Whether any warning stands (the result is then not converged).
    pub fn any(self) -> bool {
        self.undetermined_orientation || self.soft_rotation
    }
}

/// `orientation` is `(degenerate, final_asymmetry)` of the step's report.
/// An oriented reference drops the soft-rotation warning (its turn is a
/// symmetric stationary point), unless the Newton check found a suspect.
pub fn reference_flags(
    orientation: Option<(bool, f64)>,
    bound: f64,
    soft_suspect: bool,
    soft_warning: bool,
) -> ReferenceFlags {
    let oriented = orientation.is_some_and(|(degenerate, asymmetry)| is_oriented(degenerate, asymmetry, bound));
    ReferenceFlags {
        undetermined_orientation: orientation.is_some() && !oriented,
        soft_rotation: soft_warning && (!oriented || soft_suspect),
    }
}

/// The convergence flag after the reference flags: never set back to true.
pub fn converged_after(converged: bool, flags: ReferenceFlags) -> bool {
    converged && !flags.any()
}

/// The refinement after `refinement`, or `None` once `max` is reached.
pub fn next_refinement(refinement: usize, max: usize) -> Option<usize> {
    if refinement < max { refinement.checked_add(1) } else { None }
}

/// Whether a soft mode's curvature with every other rotation relaxed (the
/// Schur complement of its block elimination) is resolved: finite and at
/// least `floor`.
pub fn soft_mode_is_resolved(schur: f64, floor: f64) -> bool {
    schur.is_finite() && floor.is_finite() && schur >= floor
}

/// The warnings of the soft π-shell turn in a response.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SoftModeFlags {
    /// What the turn contributes is larger than the bound and was not
    /// solved for.
    pub contribution: bool,
    /// The turn was solved around on a reference whose orientation is not
    /// known to be symmetric.
    pub unresolved_orientation: bool,
}

/// `unresolved`: the turn was projected out (solved around) instead of
/// solved for. `oriented`: the reference is on a symmetric orientation.
/// `large`: what the turn contributes exceeds the bound. A turn that was
/// solved for on a symmetric reference needs no warning; one solved around
/// is flagged when what it drops is large, and always on a reference whose
/// orientation is not known; on a reference whose orientation is not known
/// a large contribution is flagged even when the turn was solved for (the
/// value then depends on where the SCF stopped).
pub fn soft_mode_flags(unresolved: bool, oriented: bool, large: bool) -> SoftModeFlags {
    SoftModeFlags {
        contribution: large && (unresolved || !oriented),
        unresolved_orientation: unresolved && !oriented,
    }
}

/// The spin-density asymmetry (electrons, or e·bohr² for the second moment)
/// below which a state counts as symmetric whatever its geometry: above the
/// SCF noise, below the asymmetry of a filled shell component.
pub const ASYMMETRY_FLOOR: f64 = 1.0e-3;

/// The asymmetry (per bohr of geometric displacement) a non-degenerate
/// state takes on from a distorted geometry, with a margin: CH₃ and NH₃⁺
/// distorted at random from C₃ᵥ take on 0.3 to 0.85 per bohr, a filled
/// component of a degenerate shell 0.7 to 4 at any displacement.
pub const ASYMMETRY_SLOPE: f64 = 4.0;

/// The asymmetry a geometry `displacement` bohr from a symmetry explains.
pub fn explained_asymmetry(displacement: f64) -> f64 {
    ASYMMETRY_FLOOR + ASYMMETRY_SLOPE * displacement
}

/// Whether a state of spin-density asymmetry `asymmetry` breaks a symmetry
/// its geometry has to within `displacement` bohr. Non-finite input never
/// breaks (the cheap test then asks for no further work).
pub fn breaks_symmetry(asymmetry: f64, displacement: f64) -> bool {
    asymmetry.is_finite()
        && displacement.is_finite()
        && displacement >= 0.0
        && asymmetry > explained_asymmetry(displacement)
}
