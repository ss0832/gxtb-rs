// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Anharmonic force constants and VPT2 (the anharmonic track, EXPERIMENTAL).
//!
//! Cubic (and semi-diagonal quartic) force constants in the NORMAL-MODE basis.
//!
//! # Which derivative VPT2 consumes
//!
//! VPT2's `x_ij` needs `Φ_ijk` and the semi-diagonal `Φ_iijj`
//! ([`vpt2::vpt2_fundamentals`] refuses without the latter). On
//! [`AnharmonicRoute::Analytic`] the `Φ_iijj` handed to it are the analytic
//! fourth nuclear derivative
//! ([`crate::response::quartic_force::analytic_quartic_force_constants_along`]
//! on the mode patterns) — not a difference of anything. On
//! [`AnharmonicRoute::ModeDifferenced`] they are a second difference of the
//! analytic Hessian, which is what serves the cases the analytic route
//! refuses. Which one ran is [`CubicForceConstants::route`] on the result and
//! a named line in [`anharmonic_report`]'s messages, on every surface.
//! The production report also extracts the selected non-diagonal quartics
//! and diagonalizes a second-order Van Vleck Hamiltonian in each connected
//! Fermi or Darling–Dennison polyad. See
//! [Rosnik and Polik](https://doi.org/10.1080/00268976.2013.808386).
//!
//! # The analytic route (production, [`analytic_force_field`])
//!
//! The cubic constants are the analytic Cartesian cubic tensor of
//! [`crate::response::cubic_force`] (theory §4, `2n+1` on three nuclear
//! legs) projected onto the mass-weighted normal modes,
//! `Φ_ijk = Σ_abc v_ia v_jb v_kc Φ_abc` with `v_i = L_i/√m`; the
//! semi-diagonal quartic constants `Φ_iijj = ∂⁴E/∂q_i²∂q_j²` are the
//! `2n+2` quartic engine of [`crate::response::quartic_force`] seeded on the
//! mode PATTERNS `v_i` (one Jet seed per pattern quadruple, one second-order
//! pair solve per unordered mode pair — never the full Cartesian quartic
//! tensor). Nothing is displaced and nothing is differenced: the truncation
//! of the former route is gone, and what remains is the assembly's own
//! permutation residual and the response solver's tolerance.
//! Molecular self-consistent CPCM-X uses nuclear Taylor polarization for
//! integer-occupied closed and collinear open shells.
//!
//! # The mode-differenced route (cross gate, announced fallback,
//! [`mode_differenced_force_field`])
//!
//! Displace along each mode and re-evaluate the ANALYTIC Hessian:
//!
//! ```text
//!   Φ_ijk  = ∂³E/∂q_i∂q_j∂q_k  ≈ [ H_jk(+δ q_i) − H_jk(−δ q_i) ] / 2δ
//!   Φ_iijj = ∂⁴E/∂q_i²∂q_j²    ≈ [ H_jj(+δ) − 2 H_jj(0) + H_jj(−δ) ] / δ²
//! ```
//!
//! The Hessian is analytic, so this is a FIRST difference of an exact second
//! derivative — `O(δ²)` truncation on a quantity computed to machine
//! precision, not the cancellation of triple energy differencing.
//! It is the reference the analytic route is gated against
//! (`tests/analytic_anharmonic.rs`), and the production route where the
//! analytic one does not apply (see [`analytic_force_field_applies`]) —
//! chosen out loud by [`anharmonic_report`], never silently.
//!
//! Displacements are along MASS-WEIGHTED normal modes in units of
//! `amu^½·bohr`, which is what makes one step size appropriate for every mode:
//! a Cartesian step that is small for a C–H stretch is enormous for a torsion.
//!
//! # Combination restrictions
//!
//! Refused with a typed error, because each would make this a finite difference
//! OF a finite difference (implicit solvation is NOT among them any more:
//! ALPB since the generic solvation value paths, and CPCM / CPCM-X since the Jet-valued CPCM-X charges follow-up, carry
//! fully analytic Hessians):
//!
//! - **periodic cells** — the normal-mode picture is a molecular one (the
//!   periodic route is `--cubic-fc`);
//! - **NN-injected parameters** — the required complete high-order shift
//!   derivatives are not available on this route.

pub mod coriolis;
mod gvpt2_polyad;
pub mod intensities;
mod polyad;
mod resonance_transfer;
pub mod tensor3;
pub mod vpt2;

use crate::calculator::GxtbCalculator;
use crate::error::{GxtbError, Result};
use crate::hessian::{analytic_hessian, atomic_mass};
use crate::integrals::GeneratedScfOptions;
use crate::matrix::Matrix;
use crate::molecule::{Atom, Molecule};
use crate::response::cubic_force::{AnalyticCubicOptions, analytic_cubic_force_constants_along};
use crate::response::perturbation::Provenance;
use crate::response::quartic_force::{
    AnalyticQuarticOptions, analytic_quartic_force_constants_along,
};
use std::collections::BTreeMap;

pub use coriolis::{CoriolisCorrection, coriolis_correction};
pub use tensor3::CubicForceConstants;
pub use vpt2::{Vpt2Result, vpt2_fundamentals};

/// One additional normal-coordinate derivative used in a resonance polyad.
#[derive(Clone, Debug)]
pub struct ResonantQuarticComponent {
    /// Sorted, zero-based indices in the retained mode basis.
    pub modes: [usize; 4],
    /// Fourth energy derivative in Eh/(amu²·bohr⁴).
    pub value: f64,
}

struct PreparedForceField {
    field: CubicForceConstants,
    reference: HarmonicReference,
    resonant_quartic: Vec<ResonantQuarticComponent>,
}

fn resonance_quartets(
    reference: &HarmonicReference,
    options: &AnharmonicOptions,
    include_resonances: bool,
) -> Vec<[usize; 4]> {
    if options.include_quartic && include_resonances {
        resonance_transfer::extra_quartic_indices(
            &resonance_transfer::quartic_transfers(&reference.frequencies_cm),
            reference.modes.len(),
        )
    } else {
        Vec::new()
    }
}

/// Default normal-mode displacement, `amu^½·bohr`.
///
/// Large enough that the `O(δ²)` truncation of the Hessian difference dominates
/// round-off, small enough to stay in the cubic regime. The tests sweep it.
pub const DEFAULT_MODE_STEP: f64 = 0.01;

/// Which route builds the anharmonic force field VPT2 then consumes.
///
/// The crate's routing convention ([`crate::phonon::cubic::CubicRoute`]): a
/// named enum with a [`label`](Self::label), a request field on the options
/// and the route ACTUALLY TAKEN on the result
/// ([`CubicForceConstants::route`]), so no surface has to infer it from a
/// message.
///
/// The distinction is not decorative. It is the difference between VPT2
/// reading an ANALYTIC fourth nuclear derivative and VPT2 reading a second
/// difference of Hessians.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AnharmonicRoute {
    /// The ANALYTIC force field: the `2n+1` cubic tensor of
    /// [`crate::response::cubic_force`] projected onto the normal modes, and
    /// `Φ_iijj` from the ANALYTIC `2n+2` FOURTH nuclear derivative of
    /// [`crate::response::quartic_force`] seeded on the mode patterns.
    /// Nothing is displaced and nothing is differenced.
    ///
    /// As a REQUEST this is a preference: it is resolved against
    /// [`analytic_force_field_applies`], and the mode-differenced route runs
    /// (named in the report, and in the result's own `route`) where the
    /// analytic one does not apply. As a RESULT it means the analytic route
    /// ran.
    Analytic,
    /// Central differences of the ANALYTIC Hessian along each normal mode:
    /// `Φ_ijk` from the first difference, `Φ_iijj` from the second. A first
    /// or second difference of an exact second derivative — not an analytic
    /// fourth derivative.
    ModeDifferenced,
}

impl AnharmonicRoute {
    /// A one-line description for reports.
    #[must_use]
    pub fn label(self) -> &'static str {
        match self {
            Self::Analytic => {
                "analytic (the 2n+1 cubic tensor on the normal modes and the ANALYTIC 2n+2 \
                 fourth nuclear derivative for Phi_iijj; nothing displaced, nothing differenced)"
            }
            Self::ModeDifferenced => {
                "mode-differenced (central differences of the ANALYTIC Hessian along each \
                 normal mode; Phi_iijj is a SECOND difference, not an analytic fourth \
                 derivative)"
            }
        }
    }

    pub(crate) fn label_for(self, scf_options: &GeneratedScfOptions) -> &'static str {
        if self == Self::Analytic
            && scf_options.solvation.as_ref().is_some_and(|request| request.cpcmx.is_some())
        {
            "analytic (CPCM-X nuclear Taylor polarization on the normal modes)"
        } else {
            self.label()
        }
    }

    /// The tag used in labels and on the command line.
    #[must_use]
    pub fn tag(self) -> &'static str {
        match self {
            Self::Analytic => "analytic",
            Self::ModeDifferenced => "mode-differenced",
        }
    }

    /// The route named by a surface string (`analytic`, `mode-differenced`).
    ///
    /// # Errors
    /// [`GxtbError::InvalidInput`] for any other spelling.
    pub fn parse(text: &str) -> Result<Self> {
        match text {
            "analytic" => Ok(Self::Analytic),
            "mode-differenced" | "mode-differences" | "hessian-differences" => {
                Ok(Self::ModeDifferenced)
            }
            other => Err(GxtbError::InvalidInput(format!(
                "unknown anharmonic route '{other}' (expected analytic or mode-differenced)"
            ))),
        }
    }
}

/// Options for the anharmonic evaluation.
#[derive(Clone, Debug)]
pub struct AnharmonicOptions {
    /// Normal-mode displacement (`amu^½·bohr`).
    pub mode_step: f64,
    /// Only GENUINE modes above this harmonic frequency (cm⁻¹) enter the
    /// tensor.
    ///
    /// This is not how translations and rotations are removed — those are
    /// projected out exactly ([`crate::hessian::rigid_body`]) before this
    /// filter is consulted. It exists because VPT2 divides by the frequency,
    /// so a genuinely soft vibration is differentiated at a step that is
    /// large compared with its own curvature and contributes noise; the mode
    /// it drops is a real one, and dropping it is a numerical decision, not a
    /// classification.
    pub minimum_frequency_cm: f64,
    /// Also compute the semi-diagonal quartic constants `Φ_iijj` from the same
    /// displaced Hessians (they cost nothing extra — the `±δ` pair is already
    /// evaluated).
    pub include_quartic: bool,
    /// Richardson-extrapolate the cubic constants from `δ` and `δ/2`
    /// (mode-differenced route only).
    ///
    /// Doubles the cost and removes the leading `O(δ²)` truncation. Off by
    /// default: the plan's acceptance threshold is `1e-3` relative, which the
    /// single-step form already reaches.
    pub richardson: bool,
    /// The requested route ([`AnharmonicRoute`]).
    ///
    /// [`AnharmonicRoute::Analytic`] (the default) takes the analytic force
    /// field — and with it the ANALYTIC fourth nuclear derivative behind
    /// `Φ_iijj` — wherever [`analytic_force_field_applies`];
    /// [`AnharmonicRoute::ModeDifferenced`] requests the differenced route
    /// unconditionally (the cross gate, or a step-size study). The route that
    /// actually ran is [`CubicForceConstants::route`].
    pub route: AnharmonicRoute,
}

impl Default for AnharmonicOptions {
    fn default() -> Self {
        Self {
            mode_step: DEFAULT_MODE_STEP,
            minimum_frequency_cm: 100.0,
            include_quartic: true,
            richardson: false,
            route: AnharmonicRoute::Analytic,
        }
    }
}

/// A converged harmonic reference: frequencies, mass-weighted normal modes and
/// the Cartesian Hessian they came from.
#[derive(Clone, Debug)]
pub struct HarmonicReference {
    /// Harmonic frequencies (cm⁻¹) of the retained modes, ascending.
    pub frequencies_cm: Vec<f64>,
    /// Mass-weighted normal-mode vectors, `modes[mode][3*nat]`, orthonormal.
    pub modes: Vec<Vec<f64>>,
    /// Inverse square roots of the atomic masses, one per Cartesian component.
    pub inverse_sqrt_mass: Vec<f64>,
    /// Genuine modes excluded by the requested frequency floor (cm^-1).
    pub excluded_frequencies_cm: Vec<f64>,
}

/// Refuse the combinations that would make this an FD of an FD.
///
/// Only the geometry decides now: every solvated Hessian is analytic, so the
/// SCF options no longer carry a refusable configuration.
fn check_supported(molecule: &Molecule) -> Result<()> {
    if molecule.cell().is_some() {
        return Err(GxtbError::InvalidInput(
            "anharmonic analysis is molecular-only: it differentiates the analytic Hessian \
             along normal modes, and the normal-mode picture is not available for a periodic \
             cell"
                .to_string(),
        ));
    }
    // ALPB: LIFTED by the generic solvation value paths (design §1.3 / §11b (ii)). Both rows
    // that used to be finite differences — the `charge.alpb` `F_R` row (the ALPB analytic row)
    // and the frozen-P solvation block (`hessian::frozen_alpb_molecular`) —
    // are analytic Jet chains now, so the solvated Hessian is exact at every
    // displaced geometry and differencing it along a mode is a FIRST
    // difference of an exact second derivative, the same error budget as the
    // gas phase. What remains is the model's own `C¹` floor (the SASA
    // smoothing edges and the Born region edge), which the solvated cubic
    // gate in `tests/anharmonic.rs` measures rather than hides.
    //
    // CPCM: LIFTED with the Jet-valued CPCM-X charges follow-up. The `charge.alpb` F_R row is
    // analytic since the surface charge became a Jet (`solvation::cpcm`,
    // `jet::cpcm_slice` gate 5), and the frozen-P solvation block now
    // dispatches to `solvation::cpcm::{fixed_charge_atom_block,
    // fixed_charge_pair_block}` (`jet::cpcm_slice` gate 6) for the plain core
    // and to `solvation::cpcmx::frozen_hessian` for the self-consistent
    // CPCM-X state; the post-SCF CPCM-X mode adds an analytic pair-response
    // block. No finite-difference row remains in any solvated Hessian, so a
    // mode difference of it is a first difference of an exact second
    // derivative, the same error budget as the gas phase.
    Ok(())
}

/// Diagonalize the analytic Hessian and keep the genuine vibrations.
pub fn harmonic_reference(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    scf_options: &GeneratedScfOptions,
    minimum_frequency_cm: f64,
) -> Result<HarmonicReference> {
    check_supported(molecule)?;
    let hessian = analytic_hessian(calculator, molecule, scf_options)?;
    harmonic_reference_in_electric_field(
        &hessian,
        molecule,
        minimum_frequency_cm,
        scf_options.electric_field,
    )
}

/// [`harmonic_reference`] from an already-computed Cartesian Hessian.
///
/// Translations and rotations are removed by ECKART PROJECTION
/// ([`crate::hessian::rigid_body`]), not by a frequency cut, and which modes
/// they are is the projection's own `rigid_body` flag rather than an overlap
/// test or a position in the list. The difference matters at any geometry
/// that is not exactly stationary: there the rotational modes acquire
/// NON-ZERO frequencies — measured at 800–970 cm⁻¹ for water at a geometry
/// near, but not at, its g-xTB minimum — so a cut low enough to drop them
/// would also drop real low-frequency vibrations, and a cut high enough to
/// keep those would admit three spurious modes into the cubic tensor.
///
/// `minimum_frequency_cm` survives as what it always should have been: a
/// filter on GENUINE modes too soft to differentiate reliably (VPT2 divides
/// by the frequency), applied only after the rigid-body directions are
/// already gone. It never decides whether a mode is a rotation.
pub fn harmonic_reference_from_hessian(
    hessian: &Matrix,
    molecule: &Molecule,
    minimum_frequency_cm: f64,
) -> Result<HarmonicReference> {
    harmonic_reference_in_electric_field(hessian, molecule, minimum_frequency_cm, None)
}

pub(crate) fn harmonic_reference_in_electric_field(
    hessian: &Matrix,
    molecule: &Molecule,
    minimum_frequency_cm: f64,
    electric_field: Option<[f64; 3]>,
) -> Result<HarmonicReference> {
    let nat = molecule.len();
    let n = 3 * nat;
    let mut inverse_sqrt_mass = Vec::with_capacity(n);
    for atom in molecule.atoms() {
        let mass = atomic_mass(atom.atomic_number)?;
        for _ in 0..3 {
            inverse_sqrt_mass.push(1.0 / mass.sqrt());
        }
    }
    let harmonic = crate::hessian::harmonic_modes_in_electric_field(
        hessian,
        molecule,
        crate::hessian::RigidBodyTreatment::Project,
        None,
        electric_field,
    )?;
    if !minimum_frequency_cm.is_finite() || minimum_frequency_cm < 0.0 {
        return Err(GxtbError::InvalidInput(
            "the vibrational frequency cutoff must be finite and nonnegative".into(),
        ));
    }
    let max_curvature = harmonic
        .eigenvalues
        .iter()
        .copied()
        .map(f64::abs)
        .fold(0.0, f64::max);
    let roundoff = 64.0 * n as f64 * f64::EPSILON * max_curvature;
    let mut frequencies_cm = Vec::new();
    let mut excluded_frequencies_cm = Vec::new();
    let mut modes = Vec::new();
    for index in 0..harmonic.frequencies_cm.len() {
        if harmonic.rigid_body[index] {
            continue;
        }
        let frequency = harmonic.frequencies_cm[index];
        if !frequency.is_finite() || harmonic.eigenvalues[index] < -roundoff {
            return Err(GxtbError::InvalidInput(format!(
                "the reference geometry is not a vibrational minimum: projected mode {} has frequency {frequency} cm^-1",
                index + 1
            )));
        }
        if frequency <= minimum_frequency_cm {
            excluded_frequencies_cm.push(frequency);
            continue;
        }
        frequencies_cm.push(frequency);
        modes.push(harmonic.eigenvectors[index].clone());
    }
    Ok(HarmonicReference {
        frequencies_cm,
        modes,
        inverse_sqrt_mass,
        excluded_frequencies_cm,
    })
}

/// Displace the geometry along a mass-weighted normal mode.
///
/// `amount` is in `amu^½·bohr`; the Cartesian shift is
/// `Δx_α = amount · L_α / √m_α`, which is what makes the step comparable
/// across modes of very different reduced mass.
fn displaced_along_modes(
    molecule: &Molecule,
    reference: &HarmonicReference,
    displacements: &[(usize, f64)],
) -> Result<Molecule> {
    let mut atoms: Vec<Atom> = molecule.atoms().to_vec();
    for &(mode, amount) in displacements {
        for (component, &value) in reference.modes[mode].iter().enumerate() {
            let (atom, axis) = (component / 3, component % 3);
            atoms[atom].position[axis] += amount * value * reference.inverse_sqrt_mass[component];
        }
    }
    Molecule::with_charge_and_multiplicity(
        atoms,
        molecule.total_charge(),
        molecule.spin_multiplicity(),
    )
}

/// Project a Cartesian Hessian onto the retained normal-mode basis.
fn hessian_in_mode_basis(hessian: &Matrix, reference: &HarmonicReference) -> Vec<Vec<f64>> {
    let nmodes = reference.modes.len();
    let n = reference.inverse_sqrt_mass.len();
    // Mass-weight first, then project: the modes are orthonormal in the
    // MASS-WEIGHTED metric, so projecting the bare Cartesian Hessian would
    // silently mix in the mass factors twice.
    let mut weighted = vec![0.0f64; n * n];
    for row in 0..n {
        for col in 0..n {
            weighted[row * n + col] = hessian[(row, col)]
                * reference.inverse_sqrt_mass[row]
                * reference.inverse_sqrt_mass[col];
        }
    }
    let mut projected = vec![vec![0.0f64; nmodes]; nmodes];
    for (i, mode_i) in reference.modes.iter().enumerate() {
        // (H_w · L_i) once, then dot with each L_j.
        let mut temporary = vec![0.0f64; n];
        for row in 0..n {
            let mut accumulator = 0.0;
            for col in 0..n {
                accumulator += weighted[row * n + col] * mode_i[col];
            }
            temporary[row] = accumulator;
        }
        for (j, mode_j) in reference.modes.iter().enumerate() {
            projected[i][j] = temporary
                .iter()
                .zip(mode_j.iter())
                .map(|(a, b)| a * b)
                .sum();
        }
    }
    projected
}

fn active_electric_field(options: &GeneratedScfOptions) -> Option<[f64; 3]> {
    options
        .electric_field
        .filter(|field| field.iter().any(|&c| c != 0.0))
}

fn check_field_aligned_reference(molecule: &Molecule, field: [f64; 3]) -> Result<()> {
    let subspace =
        crate::hessian::rigid_body::rigid_body_subspace_in_electric_field(molecule, field)?;
    if molecule.len() < 2 || subspace.rotations != 0 {
        return Err(GxtbError::InvalidInput(
            "finite-field anharmonic energies require a linear molecule aligned with the field. \
             A nonzero axial rotation requires a coupled rotational-librational kinetic operator"
                .into(),
        ));
    }
    Ok(())
}

fn check_field_equilibrium(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    options: &GeneratedScfOptions,
) -> Result<()> {
    let mut options = tightened(options);
    options.include_derivative_buffers = true;
    let (point, state) = calculator.calculate_with_generated_state(molecule, options)?;
    if !state.scc_converged {
        return Err(GxtbError::InvalidInput(
            "the SCF must converge before establishing finite-field nuclear equilibrium".into(),
        ));
    }
    let gradient = point.cartesian_gradient().ok_or_else(|| {
        GxtbError::InvalidInput("finite-field nuclear equilibrium requires the gradient".into())
    })?;
    if gradient.iter().flatten().any(|value| !value.is_finite()) {
        return Err(GxtbError::InvalidInput(
            "the finite-field nuclear gradient must be finite".into(),
        ));
    }
    let masses = crate::hessian::rigid_body::nuclear_masses(molecule, None)?;
    let total_mass: f64 = masses.iter().sum();
    let net: [f64; 3] = std::array::from_fn(|axis| gradient.iter().map(|g| g[axis]).sum());
    let residual = gradient
        .iter()
        .zip(masses.iter())
        .flat_map(|(g, mass)| (0..3).map(move |a| (g[a] - mass / total_mass * net[a]).abs()))
        .fold(0.0, f64::max);
    // The center of mass separates even when a charged molecule is accelerated.
    const MAX_INTERNAL_GRADIENT: f64 = 2.0e-5;
    if !residual.is_finite() || residual > MAX_INTERNAL_GRADIENT {
        return Err(GxtbError::InvalidInput(format!(
            "the finite-field anharmonic reference must be an internal stationary point. \
             The maximum internal gradient {residual:.3e} Eh/bohr exceeds {MAX_INTERNAL_GRADIENT:.1e}"
        )));
    }
    Ok(())
}

fn reference_coriolis(
    molecule: &Molecule,
    reference: &HarmonicReference,
    options: &GeneratedScfOptions,
) -> Result<Option<CoriolisCorrection>> {
    if active_electric_field(options).is_some() {
        // After removing the center of mass, the field-aligned reference
        // uses Cartesian internal coordinates, including both librations.
        return Ok(None);
    }
    coriolis_correction(molecule, reference).map(Some)
}

/// Where the analytic force field applies: a molecule without NN parameter
/// shifts, closed or open shell. A finite field supports linear molecules
/// aligned with its axis. Open-shell self-consistent CPCM-X uses the coupled
/// spin Taylor expansion of the solvent functional.
///
/// # Errors
/// `InvalidInput` with the reason (this is a routing predicate, not an
/// unimplemented feature of the crate — design §15 (h2)).
pub fn analytic_force_field_applies(
    molecule: &Molecule,
    scf_options: &GeneratedScfOptions,
) -> Result<()> {
    if molecule.cell().is_some() {
        return Err(GxtbError::InvalidInput(
            "the analytic anharmonic force field is molecular-only (the periodic Φ⁽³⁾/Φ⁽⁴⁾ are \
             design §13's (R q ×3)/(R q ×4) rows, the periodic Jet seed)"
                .to_string(),
        ));
    }
    // Open shells ARE served analytically: the open-shell frozen-kernel engine cubic engine (per-spin
    // legs + unrestricted 2n+1 assembly) and the fourth-increment quartic
    // pattern engine route open shells internally, so no refusal here.
    if let Some(field) = active_electric_field(scf_options) {
        check_field_aligned_reference(molecule, field)?;
    }
    if scf_options.nn_shifts.is_some() && scf_options.nn_path().is_none() {
        return Err(GxtbError::InvalidInput(
            "NN shifts held as constants have no force field of their own: the analytic and the \
             mode-differenced routes would both omit d(shift)/dR; use shifts that follow the \
             geometry (NnParameterShifts::following)"
                .to_string(),
        ));
    }
    let odd_electrons = (molecule
        .atoms()
        .iter()
        .map(|a| i64::from(a.atomic_number))
        .sum::<i64>()
        - i64::from(molecule.total_charge()))
        % 2
        != 0;
    let class = scf_options.reference_class_for(molecule);
    if scf_options
        .solvation
        .as_ref()
        .and_then(|request| request.cpcmx.as_ref())
        .is_some()
        && (scf_options.resolved_electronic_kt() > 0.0 || (class.is_restricted() && odd_electrons))
    {
        return Err(GxtbError::InvalidInput(
            "analytic CPCM-X force constants require integer occupations in each spin channel".into(),
        ));
    }
    Ok(())
}

/// The mass-weighted normal mode as a Cartesian displacement PATTERN,
/// `v_α = L_α/√m_α` (bohr per `amu^½·bohr` of the normal coordinate) — the
/// direction [`displaced_along_modes`] moves along per unit step.
pub(crate) fn mode_pattern(reference: &HarmonicReference, mode: usize) -> Vec<[f64; 3]> {
    let nat = reference.inverse_sqrt_mass.len() / 3;
    let mut pattern = vec![[0.0; 3]; nat];
    for (component, &value) in reference.modes[mode].iter().enumerate() {
        pattern[component / 3][component % 3] = value * reference.inverse_sqrt_mass[component];
    }
    pattern
}

/// The SCF tolerances every route runs at: a loose SCF puts a smooth bias
/// into the Hessian the harmonic reference diagonalizes and into every
/// response the analytic tensors are built from.
pub(crate) fn tightened(scf_options: &GeneratedScfOptions) -> GeneratedScfOptions {
    let mut tight = scf_options.clone();
    tight.scf.energy_tolerance = tight.scf.energy_tolerance.min(1.0e-10);
    tight.scf.density_tolerance = tight.scf.density_tolerance.min(1.0e-9);
    tight.scf.residual_tolerance = tight.scf.residual_tolerance.min(1.0e-9);
    tight
}

/// The ANALYTIC cubic (and optionally semi-diagonal quartic) force field
/// (module docs): the projected `2n+1` cubic tensor and the `2n+2` quartic
/// constants on the normal-mode patterns.
///
/// Costs one analytic Hessian (the harmonic reference), the `3N`
/// first-order legs of the cubic tensor, and — for the quartic constants —
/// the `3N` legs again plus `N_modes(N_modes+1)/2` second-order pair solves
/// with their Jet seeds (the leg cache is shared between the two engines
/// only in the response caching and streaming ledger, not yet in the code).
///
/// # Errors
/// [`analytic_force_field_applies`]'s refusals; no vibrational mode above
/// the frequency floor; any solver, assembly or frozen-functional error
/// (an unconverged response refuses by the assembly's default policy).
pub fn analytic_force_field(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    scf_options: &GeneratedScfOptions,
    options: &AnharmonicOptions,
) -> Result<CubicForceConstants> {
    analytic_force_field_with_reference(calculator, molecule, scf_options, options, false)
        .map(|prepared| prepared.field)
}

fn analytic_force_field_with_reference(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    scf_options: &GeneratedScfOptions,
    options: &AnharmonicOptions,
    include_resonances: bool,
) -> Result<PreparedForceField> {
    analytic_force_field_applies(molecule, scf_options)?;
    let tight = tightened(scf_options);
    let hessian = crate::hessian::analytic_hessian_report(calculator, molecule, &tight)?;
    hessian
        .provenance
        .require_analytic("the harmonic basis of the analytic force field")?;
    let base_hessian = hessian.cartesian;
    let mut warnings = hessian.warnings;
    let mut max_residual = hessian.max_cg_residual;
    let reference = harmonic_reference_in_electric_field(
        &base_hessian,
        molecule,
        options.minimum_frequency_cm,
        tight.electric_field,
    )?;
    let nmodes = reference.modes.len();
    if nmodes == 0 {
        return Err(GxtbError::InvalidInput(format!(
            "no vibrational mode above {} cm^-1 — nothing to expand",
            options.minimum_frequency_cm
        )));
    }
    let patterns: Vec<Vec<[f64; 3]>> = (0..nmodes)
        .map(|mode| mode_pattern(&reference, mode))
        .collect();

    // Evaluate only unique triples in the requested vibrational subspace.
    // This avoids building the full (3N)^3 Cartesian tensor and projecting
    // away translations/rotations afterwards.
    let triples: Vec<[usize; 3]> = (0..nmodes)
        .flat_map(|i| (i..nmodes).flat_map(move |j| (j..nmodes).map(move |k| [i, j, k])))
        .collect();
    let constants = analytic_cubic_force_constants_along(
        calculator,
        molecule,
        &tight,
        &AnalyticCubicOptions::default(),
        &patterns,
        &triples,
    )?;
    constants
        .provenance
        .require_analytic("the analytic anharmonic force field (cubic)")?;
    max_residual = max_residual.max(constants.max_residual);
    warnings.extend(constants.warnings);
    let mut cubic = vec![vec![vec![0.0; nmodes]; nmodes]; nmodes];
    for ([i, j, k], value) in triples.iter().zip(constants.values) {
        for [a, b, c] in [
            [*i, *j, *k],
            [*i, *k, *j],
            [*j, *i, *k],
            [*j, *k, *i],
            [*k, *i, *j],
            [*k, *j, *i],
        ] {
            cubic[a][b][c] = value;
        }
    }

    let mut resonant_quartic = Vec::new();
    let quartic = if options.include_quartic {
        let mut quadruples: Vec<[usize; 4]> = Vec::with_capacity(nmodes * (nmodes + 1) / 2);
        for i in 0..nmodes {
            for j in i..nmodes {
                quadruples.push([i, i, j, j]);
            }
        }
        let semi_diagonal_count = quadruples.len();
        quadruples.extend(resonance_quartets(&reference, options, include_resonances));
        let constants = analytic_quartic_force_constants_along(
            calculator,
            molecule,
            &tight,
            &AnalyticQuarticOptions::default(),
            &patterns,
            &quadruples,
        )?;
        constants
            .provenance
            .require_analytic("the analytic anharmonic force field (quartic)")?;
        max_residual = max_residual.max(constants.max_residual);
        warnings.extend(constants.warnings);
        let mut table = vec![vec![0.0f64; nmodes]; nmodes];
        for (index, [i, _, j, _]) in quadruples[..semi_diagonal_count].iter().enumerate() {
            table[*i][*j] = constants.values[index];
            table[*j][*i] = constants.values[index];
        }
        resonant_quartic = quadruples[semi_diagonal_count..]
            .iter()
            .copied()
            .zip(constants.values[semi_diagonal_count..].iter().copied())
            .map(|(modes, value)| ResonantQuarticComponent { modes, value })
            .collect();
        Some(table)
    } else {
        None
    };
    Ok(PreparedForceField {
        field: CubicForceConstants {
            frequencies_cm: reference.frequencies_cm.clone(),
            cubic,
            quartic,
            mode_step: 0.0,
            route: AnharmonicRoute::Analytic,
            provenance: Provenance::Analytic,
            max_residual,
            warnings,
        },
        reference,
        resonant_quartic,
    })
}

/// Cubic (and optionally semi-diagonal quartic) force constants — the
/// production entry: the analytic force field where
/// [`analytic_force_field_applies`] and `options.analytic` allow it, the
/// mode-differenced one otherwise. [`anharmonic_report`] says which.
pub fn cubic_force_constants(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    scf_options: &GeneratedScfOptions,
    options: &AnharmonicOptions,
) -> Result<CubicForceConstants> {
    cubic_force_constants_with_reference(calculator, molecule, scf_options, options)
        .map(|(field, _)| field)
}

fn cubic_force_constants_with_reference(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    scf_options: &GeneratedScfOptions,
    options: &AnharmonicOptions,
) -> Result<(CubicForceConstants, HarmonicReference)> {
    prepare_force_field(calculator, molecule, scf_options, options, false)
        .map(|prepared| (prepared.field, prepared.reference))
}

fn prepare_force_field(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    scf_options: &GeneratedScfOptions,
    options: &AnharmonicOptions,
    include_resonances: bool,
) -> Result<PreparedForceField> {
    // The options are validated whatever the route: a step the analytic route
    // never uses is still an invalid request when it is not a positive
    // finite displacement.
    check_mode_step(options)?;
    if include_resonances && let Some(field) = active_electric_field(scf_options) {
        check_field_aligned_reference(molecule, field)?;
        check_field_equilibrium(calculator, molecule, scf_options)?;
    }
    if options.route == AnharmonicRoute::Analytic
        && analytic_force_field_applies(molecule, scf_options).is_ok()
    {
        return analytic_force_field_with_reference(
            calculator,
            molecule,
            scf_options,
            options,
            include_resonances,
        );
    }
    mode_differenced_with_solver(
        calculator,
        molecule,
        scf_options,
        options,
        &Default::default(),
        include_resonances,
    )
}

/// A positive, finite normal-mode displacement.
fn check_mode_step(options: &AnharmonicOptions) -> Result<()> {
    if !(options.mode_step > 0.0) || !options.mode_step.is_finite() {
        return Err(GxtbError::InvalidInput(format!(
            "anharmonic mode step must be positive, got {}",
            options.mode_step
        )));
    }
    Ok(())
}

/// Cubic (and optionally semi-diagonal quartic) force constants by
/// displacing along each normal mode and re-evaluating the analytic Hessian
/// (module docs, "the mode-differenced route").
///
/// Costs `2·N_modes` analytic Hessians (`4·N_modes` with Richardson).
pub fn mode_differenced_force_field(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    scf_options: &GeneratedScfOptions,
    options: &AnharmonicOptions,
) -> Result<CubicForceConstants> {
    mode_differenced_with_solver(
        calculator,
        molecule,
        scf_options,
        options,
        &Default::default(),
        false,
    )
    .map(|prepared| prepared.field)
}

fn mode_differenced_with_solver(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    scf_options: &GeneratedScfOptions,
    options: &AnharmonicOptions,
    solver: &crate::response::solver_config::ResponseSolverConfig,
    include_resonances: bool,
) -> Result<PreparedForceField> {
    crate::response::solvent_smoothness::warn_higher_derivatives(
        scf_options,
        crate::response::solvent_smoothness::NuclearOrder::Third,
    );
    if options.include_quartic {
        crate::response::solvent_smoothness::warn_higher_derivatives(
            scf_options,
            crate::response::solvent_smoothness::NuclearOrder::Fourth,
        );
    }
    check_supported(molecule)?;
    check_mode_step(options)?;
    // A tighter SCF than the default: the third derivative differences two
    // Hessians whose difference is small, so the SCF's own convergence noise
    // must sit well below the physical signal.
    let tight = tightened(scf_options);

    let mut warnings = Vec::new();
    let mut max_residual = 0.0_f64;
    let mut worst: Option<(f64, usize)> = None;
    let mut hessian = |geometry: &Molecule| -> Result<Matrix> {
        let report = crate::hessian::analytic_hessian_report_with_solver(
            calculator, geometry, &tight, solver,
        )?;
        max_residual = max_residual.max(report.max_cg_residual);
        for warning in report.warnings {
            if !warnings.contains(&warning) {
                warnings.push(warning);
            }
        }
        if !report.converged {
            let (residual, iterations) = match report.provenance {
                Provenance::Unconverged {
                    residual,
                    iterations,
                } => (residual, iterations),
                _ => (report.max_cg_residual, 0),
            };
            max_residual = max_residual.max(residual);
            if worst.is_none_or(|(r, n)| residual > r || (residual == r && iterations > n)) {
                worst = Some((residual, iterations));
            }
        }
        Ok(report.cartesian)
    };
    let base_hessian = hessian(molecule)?;
    let reference = harmonic_reference_in_electric_field(
        &base_hessian,
        molecule,
        options.minimum_frequency_cm,
        tight.electric_field,
    )?;
    let nmodes = reference.modes.len();
    if nmodes == 0 {
        return Err(GxtbError::InvalidInput(format!(
            "no vibrational mode above {} cm^-1 — nothing to expand",
            options.minimum_frequency_cm
        )));
    }
    let resonance_indices = resonance_quartets(&reference, options, include_resonances);
    let (cubic, quartic, resonant_quartic) = mode_difference_tensors(
        molecule,
        &reference,
        &base_hessian,
        &resonance_indices,
        options,
        &mut hessian,
    )?;

    Ok(PreparedForceField {
        field: CubicForceConstants {
            frequencies_cm: reference.frequencies_cm.clone(),
            cubic,
            quartic: options.include_quartic.then_some(quartic),
            mode_step: options.mode_step,
            route: AnharmonicRoute::ModeDifferenced,
            max_residual,
            provenance: match worst {
                Some((residual, iterations)) => Provenance::Unconverged {
                    residual,
                    iterations,
                },
                None => Provenance::FiniteDifference {
                    step: options.mode_step,
                },
            },
            warnings,
        },
        reference,
        resonant_quartic: resonance_indices
            .into_iter()
            .zip(resonant_quartic)
            .map(|(modes, value)| ResonantQuarticComponent { modes, value })
            .collect(),
    })
}

type ModeDifferenceTensors = (Vec<Vec<Vec<f64>>>, Vec<Vec<f64>>, Vec<f64>);

fn mode_difference_tensors(
    molecule: &Molecule,
    reference: &HarmonicReference,
    base_hessian: &Matrix,
    resonance_indices: &[[usize; 4]],
    options: &AnharmonicOptions,
    hessian: &mut impl FnMut(&Molecule) -> Result<Matrix>,
) -> Result<ModeDifferenceTensors> {
    let nmodes = reference.modes.len();
    let base_projected = hessian_in_mode_basis(base_hessian, reference);
    let mut stencil: BTreeMap<[usize; 2], Vec<(usize, [usize; 2])>> = BTreeMap::new();
    for (index, &[a, b, c, d]) in resonance_indices.iter().enumerate() {
        // The same-mode stencils reuse the displaced Hessians from FC3.
        let (displacement, hessian_element) = if b == c {
            ([b, c], [a, d])
        } else if c == d {
            ([c, d], [a, b])
        } else {
            ([a, b], [c, d])
        };
        stencil
            .entry(displacement)
            .or_default()
            .push((index, hessian_element));
    }

    let mut differences = |step: f64| -> Result<_> {
        let mut cubic = vec![vec![vec![0.0f64; nmodes]; nmodes]; nmodes];
        let mut quartic = vec![vec![0.0f64; nmodes]; nmodes];
        let mut resonant_quartic = vec![0.0; resonance_indices.len()];
        for mode in 0..nmodes {
            let plus = displaced_along_modes(molecule, reference, &[(mode, step)])?;
            let minus = displaced_along_modes(molecule, reference, &[(mode, -step)])?;
            // The mode basis is the one of the REFERENCE geometry throughout —
            // re-diagonalizing at each displaced point would mix modes and make
            // the difference meaningless.
            let hessian_plus = hessian_in_mode_basis(&hessian(&plus)?, reference);
            let hessian_minus = hessian_in_mode_basis(&hessian(&minus)?, reference);
            for j in 0..nmodes {
                for k in 0..nmodes {
                    cubic[mode][j][k] = (hessian_plus[j][k] - hessian_minus[j][k]) / (2.0 * step);
                }
                quartic[mode][j] = (hessian_plus[j][j] - 2.0 * base_projected[j][j]
                    + hessian_minus[j][j])
                    / (step * step);
            }
            if let Some(components) = stencil.get(&[mode, mode]) {
                for &(index, [j, k]) in components {
                    resonant_quartic[index] = (hessian_plus[j][k] - 2.0 * base_projected[j][k]
                        + hessian_minus[j][k])
                        / (step * step);
                }
            }
        }
        for (&[i, j], components) in stencil.iter().filter(|(pair, _)| pair[0] != pair[1]) {
            for (first, second) in [(1.0, 1.0), (1.0, -1.0), (-1.0, 1.0), (-1.0, -1.0)] {
                let displaced = displaced_along_modes(
                    molecule,
                    &reference,
                    &[(i, first * step), (j, second * step)],
                )?;
                let projected = hessian_in_mode_basis(&hessian(&displaced)?, reference);
                for &(index, [a, b]) in components {
                    resonant_quartic[index] += first * second * projected[a][b];
                }
            }
            for &(index, _) in components {
                resonant_quartic[index] /= 4.0 * step * step;
            }
        }
        Ok((cubic, quartic, resonant_quartic))
    };

    let (mut cubic, mut quartic, mut resonant_quartic) = differences(options.mode_step)?;
    if options.richardson {
        let (fine_cubic, fine_quartic, fine_resonant) = differences(0.5 * options.mode_step)?;
        for (coarse, fine) in cubic
            .iter_mut()
            .flatten()
            .flatten()
            .zip(fine_cubic.into_iter().flatten().flatten())
        {
            // Central differences are O(h²): (4·F(h/2) − F(h))/3.
            *coarse = (4.0 * fine - *coarse) / 3.0;
        }
        for (coarse, fine) in quartic
            .iter_mut()
            .flatten()
            .zip(fine_quartic.into_iter().flatten())
        {
            *coarse = (4.0 * fine - *coarse) / 3.0;
        }
        for (coarse, fine) in resonant_quartic.iter_mut().zip(fine_resonant) {
            *coarse = (4.0 * fine - *coarse) / 3.0;
        }
    }

    Ok((cubic, quartic, resonant_quartic))
}

// ---------------------------------------------------------------------------
// Report (design §11c (the surface-wiring backlog)): cubic force field + VPT2 fundamentals with the
// resonance verdict, so Python and ASE see the same "VPT2 is INVALID here"
// statement the CLI prints.
// ---------------------------------------------------------------------------

/// An `--anharm` run: the cubic force field, the VPT2 fundamentals, and the
/// resonance verdict.
///
/// Retains the force-field route, permutation residual, resonance diagnostics,
/// omitted soft frequencies and the leading J=0 Coriolis contribution.
/// The report includes eigenvalues and mixing amplitudes for Fermi polyads.
#[derive(Clone, Debug)]
pub struct AnharmonicReport {
    /// The cubic (and optionally semi-diagonal quartic) force field.
    pub force_field: CubicForceConstants,
    /// The route that ran — the same value as
    /// [`CubicForceConstants::route`], repeated here because it is the first
    /// thing a surface reports and the field VPT2's fourth-derivative
    /// provenance hangs on.
    pub route: AnharmonicRoute,
    /// Fundamentals, the x-matrix, the anharmonic ZPE and the resonances.
    pub vpt2: Vpt2Result,
    /// Equilibrium J=0 Coriolis and Watson contributions.
    pub coriolis: CoriolisCorrection,
    /// Whether the calculation used the free-molecule equilibrium terms.
    pub coriolis_applied: bool,
    /// Additional normal-coordinate quartic derivatives in the polyad.
    /// Their provenance and convergence follow the rest of the force field.
    pub resonant_quartic: Vec<ResonantQuarticComponent>,
    /// Genuine vibrations excluded by the frequency floor.
    pub excluded_frequencies_cm: Vec<f64>,
    /// Every line the CLI prints for this report, in order.
    pub messages: Vec<String>,
    /// The subset of `messages` that crossed a threshold — the resonance
    /// verdict, when there is one.
    pub warnings: Vec<String>,
}

/// Cubic force constants + VPT2 fundamentals with the resonance verdict
/// (EXPERIMENTAL).
///
/// The analytic route uses one harmonic reference, first- and second-order
/// response legs, and one quartic assembly for each semi-diagonal mode pair
/// or additional derivative used by the resonance treatment.
/// The mode-differenced route additionally evaluates `2*N_modes` displaced
/// Hessians (`4*N_modes` with Richardson). Both routes reuse the reference
/// modes for the rotational correction; cost also depends on basis size.
pub fn anharmonic_report(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    scf_options: &GeneratedScfOptions,
    options: &AnharmonicOptions,
) -> Result<AnharmonicReport> {
    let mut log = crate::features::ReportLog::new();
    log.say(String::new());
    let route = if options.route == AnharmonicRoute::Analytic {
        analytic_force_field_applies(molecule, scf_options)
    } else {
        Err(GxtbError::InvalidInput(format!(
            "the mode-differenced route was requested (AnharmonicOptions::route = {})",
            AnharmonicRoute::ModeDifferenced.tag()
        )))
    };
    let taken = if route.is_ok() {
        AnharmonicRoute::Analytic
    } else {
        AnharmonicRoute::ModeDifferenced
    };
    let taylor = scf_options.solvation.as_ref().is_some_and(|request| request.cpcmx.is_some());
    log.say(format!("anharmonic: route = {}", taken.label_for(scf_options)));
    // The fourth-derivative provenance, said out loud: VPT2's x_ij reads
    // Phi_iijj, and whether that number is an ANALYTIC fourth nuclear
    // derivative or a second difference of Hessians is the whole question a
    // reader of the fundamentals has to be able to answer.
    if options.include_quartic {
        log.say(match taken {
            AnharmonicRoute::Analytic if taylor =>
                "  VPT2 quartic input  = analytic CPCM-X fourth Taylor derivative on the mode patterns".to_string(),
            AnharmonicRoute::Analytic => "  VPT2 quartic input  = the ANALYTIC 2n+2 FOURTH \
                                          nuclear derivative (response::quartic_force) on the \
                                          mode patterns"
                .to_string(),
            AnharmonicRoute::ModeDifferenced => format!(
                "  VPT2 quartic input  = a SECOND difference of the analytic Hessian along \
                 each mode (step {} amu^0.5 bohr), not an analytic fourth derivative",
                options.mode_step
            ),
        });
    }
    match &route {
        Ok(()) => {
            log.say(if taylor {
                "anharmonic: ANALYTIC cubic and quartic force constants from CPCM-X nuclear Taylor polarization"
                    .to_string()
            } else {
                "anharmonic: ANALYTIC cubic and quartic force constants (the \
                 2n+1 cubic tensor projected onto the normal modes, the 2n+2 quartic engine \
                 on the mode patterns; nothing displaced, nothing differenced)"
                    .to_string()
            });
            // A flag that configures the mode-differenced route is INERT here,
            // and a flag with no effect and no message is the pattern this
            // crate refuses elsewhere. Refusing outright would be worse: the
            // route is chosen inside the library from the molecule and the SCF
            // options, so a user cannot always predict which one they will get.
            // So: warn, name the flag, and say what the route does instead.
            //
            // "Passed" is detected as "differs from the default", which is the
            // only signal the options struct carries; an explicit
            // `--anharm-step 0.01` is therefore silent, and warning on the
            // default would fire on every analytic run.
            if options.mode_step != DEFAULT_MODE_STEP {
                log.warn(format!(
                    "  WARNING: --anharm-step {} is IGNORED on the analytic route, which \
                     displaces nothing and differences nothing. It configures the \
                     mode-differenced route",
                    options.mode_step
                ));
            }
            if options.richardson {
                log.warn(
                    "  WARNING: --anharm-richardson is IGNORED on the analytic route, which \
                     takes no step to extrapolate in. It configures the mode-differenced route"
                        .to_string(),
                );
            }
        }
        Err(reason) => log.say(format!(
            "anharmonic: cubic force constants by displacing along each normal mode and \
             re-evaluating the ANALYTIC Hessian (step {} amu^0.5 bohr{}) — the analytic force \
             field is not used here: {reason}",
            options.mode_step,
            if options.richardson {
                ", Richardson-extrapolated"
            } else {
                ""
            }
        )),
    }
    let PreparedForceField {
        field: force_field,
        reference,
        resonant_quartic,
    } = prepare_force_field(calculator, molecule, scf_options, options, true)?;
    for warning in &force_field.warnings {
        log.warn(warning.clone());
    }
    if !reference.excluded_frequencies_cm.is_empty() {
        log.warn(format!("  {} genuine vibrational mode(s) excluded at the {} cm^-1 floor: {:?}; the retained-mode VPT2 expansion omits their couplings", reference.excluded_frequencies_cm.len(), options.minimum_frequency_cm, reference.excluded_frequencies_cm));
    }

    // The permutation asymmetry is the honest error bar on the tensor: Phi is
    // exactly index-symmetric for any smooth potential, and neither the
    // finite-difference construction nor the unsymmetrized analytic assembly
    // enforces that, so what is printed here is a measurement of this run's
    // accuracy rather than a property of the code.
    log.say(format!(
        "  {} modes, max |Phi| = {:.4e} Eh amu^-1.5 bohr^-3, permutation asymmetry = {:.3e} \
         (relative; this IS the tensor's error bar)",
        force_field.modes(),
        force_field.max_abs_cubic(),
        force_field.permutation_asymmetry()
    ));

    let coriolis = reference_coriolis(molecule, &reference, scf_options)?;
    let vpt2 = vpt2::vpt2_with_resonances(&force_field, coriolis.as_ref(), &resonant_quartic)?;
    let coriolis_applied = coriolis.is_some();
    if let Some(terms) = &coriolis {
        log.say("  equilibrium J=0 Coriolis correction included");
        match terms.watson_zero_point_cm {
            Some(value) => log.say(format!("  Watson ZPE contribution = {value:.10} cm^-1")),
            None => log.say("  nonlinear Watson term is outside the linear rotor convention"),
        };
    } else {
        log.say("  nuclear kinetic model = field-fixed Cartesian motion with librations");
    }
    let coriolis = coriolis.unwrap_or_else(|| CoriolisCorrection {
        x_matrix: vec![vec![0.0; force_field.modes()]; force_field.modes()],
        zero_point_cm: 0.0,
        watson_zero_point_cm: None,
        rotational_cm: [[0.0; 3]; 3],
        angular_momenta: Vec::new(),
    });
    log.say(format!(
        "  non-diagonal quartic force constants for resonances = {} (Eh/amu^2/bohr^4)",
        resonant_quartic.len(),
    ));
    for component in &resonant_quartic {
        log.say(format!(
            "    Phi {:?} = {:.12e}",
            component.modes, component.value
        ));
    }
    log.say(String::new());
    log.say("  mode   harmonic/cm^-1   fundamental/cm^-1   shift/cm^-1");
    for (index, (&harmonic, &fundamental)) in vpt2
        .harmonic_cm
        .iter()
        .zip(vpt2.fundamental_cm.iter())
        .enumerate()
    {
        log.say(format!(
            "  {index:>4}   {harmonic:>14.2}   {fundamental:>17.2}   {:>11.2}",
            fundamental - harmonic
        ));
    }
    log.say(format!(
        "  anharmonic ZPE = {:.2} cm^-1",
        vpt2.zero_point_cm
    ));

    if vpt2.resonances.is_empty() {
        log.say("  no resonances detected");
    } else {
        log.say(format!(
            "  {} resonance condition(s), {} variational polyad(s)",
            vpt2.resonances.len(),
            vpt2.polyads.len()
        ));
        for polyad in &vpt2.polyads {
            log.say(format!(
                "    occupation basis {:?}, levels in cm^-1 {:?}",
                polyad.occupations, polyad.energies_cm
            ));
        }
        for resonance in &vpt2.resonances {
            log.say(format!(
                "    modes {:?}: {} = {:.2} cm^-1",
                resonance.modes, resonance.combination, resonance.gap_cm
            ));
        }
    }
    let (messages, warnings) = log.into_parts();
    Ok(AnharmonicReport {
        route: force_field.route,
        force_field,
        vpt2,
        coriolis,
        coriolis_applied,
        resonant_quartic,
        excluded_frequencies_cm: reference.excluded_frequencies_cm,
        messages,
        warnings,
    })
}

#[cfg(test)]
pub(crate) fn test_harmonic_fixture(
    molecule: &Molecule,
    masses: &[f64],
    frequencies: &[f64],
) -> (Matrix, Vec<Vec<f64>>) {
    let n = 3 * masses.len();
    let mut basis: Vec<Vec<f64>> = Vec::new();
    let mut add = |mut vector: Vec<f64>| {
        for _ in 0..2 {
            for u in &basis {
                let p = u.iter().zip(&vector).map(|(&a, &b)| a * b).sum::<f64>();
                for (x, u) in vector.iter_mut().zip(u) {
                    *x -= p * u;
                }
            }
        }
        let norm = vector.iter().fold(0.0_f64, |n, &x| n.hypot(x));
        if norm > 1.0e-12 {
            vector.iter_mut().for_each(|v| *v /= norm);
            basis.push(vector);
        }
    };
    for axis in 0..3 {
        add((0..n).map(|i| f64::from(i % 3 == axis) * masses[i / 3].sqrt()).collect());
    }
    for axis in 0..3 {
        add(molecule.atoms().iter().zip(masses).flat_map(|(atom, mass)| {
            let mut vector = [0.0; 3];
            vector[(axis + 1) % 3] = -mass.sqrt() * atom.position[(axis + 2) % 3];
            vector[(axis + 2) % 3] = mass.sqrt() * atom.position[(axis + 1) % 3];
            vector
        }).collect());
    }
    for axis in 0..n {
        add((0..n).map(|i| f64::from(i == axis)).collect());
    }
    assert_eq!(basis.len(), n);
    for (i, u) in basis.iter().enumerate() {
        for (j, v) in basis.iter().enumerate() {
            let dot = u.iter().zip(v).map(|(&a, &b)| a * b).sum::<f64>();
            assert!((dot - f64::from(i == j)).abs() < 1.0e-12);
        }
    }
    let modes = basis[6..].to_vec();
    assert_eq!(modes.len(), frequencies.len());
    let eigenvalue = |k: usize| (frequencies[k] / crate::hessian::FREQUENCY_AU_TO_CM).powi(2);
    let mut hessian = Matrix::zeros(n, n);
    for i in 0..n {
        for j in 0..n {
            hessian[(i, j)] = (masses[i / 3] * masses[j / 3]).sqrt() *
                (0..modes.len()).map(|k| eigenvalue(k) * modes[k][i] * modes[k][j]).sum::<f64>();
        }
    }
    (hessian, modes)
}

#[cfg(test)]
mod differenced_provenance_tests {

    #[test]
    fn mode_differences_use_the_fixed_mass_weighted_chart_and_mixed_factors() {
        let molecule = Molecule::new(vec![
            Atom { atomic_number: 8, position: [0.0; 3] },
            Atom { atomic_number: 1, position: [1.7, 0.1, 0.0] },
            Atom { atomic_number: 1, position: [-0.3, 1.6, 0.2] },
        ], 0).unwrap();
        let masses = [15.999_f64, 1.008, 1.008];
        let base_modes = [0.7_f64, 1.1, 1.7];
        let frequencies = base_modes.map(|k| crate::hessian::FREQUENCY_AU_TO_CM * k.sqrt());
        let (base_hessian, physical_modes) = test_harmonic_fixture(&molecule, &masses, &frequencies);
        let harmonic = crate::hessian::harmonic_modes_with_masses(
            &base_hessian, &molecule, crate::hessian::RigidBodyTreatment::Project, Some(&masses),
        ).unwrap();
        let active: Vec<_> = (0..9).filter(|&k| !harmonic.rigid_body[k]).collect();
        let reference = HarmonicReference {
            frequencies_cm: active.iter().map(|&k| harmonic.frequencies_cm[k]).collect(),
            modes: active.iter().map(|&k| harmonic.eigenvectors[k].clone()).collect(),
            inverse_sqrt_mass: (0..9).map(|i| masses[i / 3].sqrt().recip()).collect(),
            excluded_frequencies_cm: Vec::new(),
        };
        let signs: Vec<_> = reference.modes.iter().zip(&physical_modes).map(|(computed, planted)| {
            let overlap = computed.iter().zip(planted).map(|(&a, &b)| a * b).sum::<f64>();
            assert!((overlap.abs() - 1.0).abs() < 1.0e-12);
            overlap.signum()
        }).collect();
        let mut hessian = |displaced: &Molecule| {
            let q: [f64; 3] = std::array::from_fn(|mode| {
                (0..9).map(|i| {
                    let atom = i / 3;
                    let dr = displaced.atoms()[atom].position[i % 3] - molecule.atoms()[atom].position[i % 3];
                    physical_modes[mode][i] * masses[atom].sqrt() * dr
                }).sum()
            });
            let [x, y, _] = q;
            let mixed = 0.18 * y + 0.36 * x * y;
            let h_q = [
                [0.7 + 0.12 * x + 0.12 * x * x + 0.18 * y * y + 0.3 * x.powi(4), mixed, 0.0],
                [mixed, 1.1 + 0.18 * x + 0.18 * x * x, 0.0],
                [0.0, 0.0, 1.7],
            ];
            let mut cartesian = Matrix::zeros(9, 9);
            for i in 0..9 {
                for j in 0..9 {
                    cartesian[(i, j)] = (masses[i / 3] * masses[j / 3]).sqrt()
                        * (0..3).flat_map(|a| (0..3).map(move |b| (a, b)))
                            .map(|(a, b)| physical_modes[a][i] * h_q[a][b] * physical_modes[b][j]).sum::<f64>();
                }
            }
            Ok(cartesian)
        };
        let indices = [[0, 1, 0, 1], [0, 1, 1, 0], [0, 1, 1, 2]];
        let mut maximum_error = 0.0_f64;
        for step in [0.1_f64, 0.05, 0.025] {
            for richardson in [false, true] {
                let opts = AnharmonicOptions {
                    mode_step: step, richardson, include_quartic: true,
                    ..Default::default()
                };
                let (cubic, quartic, pairs) = mode_difference_tensors(
                    &molecule, &reference, &base_hessian, &indices, &opts, &mut hessian,
                ).unwrap();
                for i in 0..3 {
                    for j in 0..3 {
                        for k in 0..3 {
                            let mut axes = [i, j, k];
                            axes.sort_unstable();
                            let expected = match axes {
                                [0, 0, 0] => 0.12 * signs[0],
                                [0, 1, 1] => 0.18 * signs[0],
                                _ => 0.0,
                            };
                            maximum_error = maximum_error.max((cubic[i][j][k] - expected).abs());
                        }
                        let expected = match (i, j) {
                            (0, 0) => 0.24 + if richardson { 0.0 } else { 0.6 * step * step },
                            (0, 1) | (1, 0) => 0.36,
                            _ => 0.0,
                        };
                        maximum_error = maximum_error.max((quartic[i][j] - expected).abs());
                    }
                }
                for (&value, expected) in pairs.iter().zip([0.36, 0.36, 0.0]) {
                    maximum_error = maximum_error.max((value - expected).abs());
                }
                println!("step {step:.3}, Richardson {richardson}, quartic {:.10}, worst error {maximum_error:.3e}", quartic[0][0]);
            }
        }
        assert!(maximum_error < 1.0e-9);
    }

    #[test]
    fn isotropic_inertia_gives_basis_independent_coriolis_corrections() {
        use crate::anharmonic::vpt2::{AMU_TO_ELECTRON_MASS, HARTREE_TO_CM};
        let positions = [
            [1.0, 1.0, 1.0], [1.0, -1.0, -1.0],
            [-1.0, 1.0, -1.0], [-1.0, -1.0, 1.0],
        ];
        let build = |p: [[f64; 3]; 4]| Molecule::new(p.into_iter().map(|position| Atom {
            atomic_number: 1, position,
        }).collect(), 0).unwrap();
        let molecule = build(positions);
        let mass = crate::hessian::atomic_mass(1).unwrap();
        let frequencies = [700.0, 700.0, 1100.0, 1300.0, 1700.0, 2100.0];
        let (_, mut modes) = test_harmonic_fixture(&molecule, &[mass; 4], &frequencies);
        let coupling_squared = |modes: &[Vec<f64>], i: usize, j: usize| {
            (0..3).map(|a| {
                let p = (a + 1) % 3;
                let q = (a + 2) % 3;
                (0..4).map(|n| {
                    modes[i][3*n+p] * modes[j][3*n+q] - modes[j][3*n+p] * modes[i][3*n+q]
                }).sum::<f64>().powi(2)
            }).sum::<f64>()
        };
        let (i, j) = (0..6).flat_map(|i| (i+1..6).map(move |j| (i,j)))
            .find(|&(i, j)| coupling_squared(&modes, i, j) > 0.01).unwrap();
        modes.swap(0, i);
        modes.swap(1, j);
        let equal_strength = coupling_squared(&modes, 0, 1);
        assert!(equal_strength > 0.01);
        let reference = HarmonicReference {
            frequencies_cm: frequencies.to_vec(),
            modes,
            inverse_sqrt_mass: vec![1.0 / mass.sqrt(); 12],
            excluded_frequencies_cm: Vec::new(),
        };
        let result = coriolis::coriolis_correction(&molecule, &reference).unwrap();
        let rotational = HARTREE_TO_CM / (16.0 * AMU_TO_ELECTRON_MASS * mass);
        let expectation = |wi: f64, wj: f64, ni: i32, nj: i32| {
            let mut norm = 0.0;
            for si in [-1, 1] {
                for sj in [-1, 1] {
                    let ai = f64::from(ni + i32::from(si > 0)).sqrt();
                    let aj = f64::from(nj + i32::from(sj > 0)).sqrt();
                    let amplitude = 0.5 * ai * aj
                        * (f64::from(sj) * (wj / wi).sqrt() - f64::from(si) * (wi / wj).sqrt());
                    norm += amplitude * amplitude;
                }
            }
            norm
        };
        let mut zero_point = 0.0;
        let mut maximum_error = 0.0_f64;
        for i in 0..6 {
            for j in i+1..6 {
                let (wi, wj) = (frequencies[i], frequencies[j]);
                let ground = expectation(wi, wj, 0, 0);
                if (i, j) == (0, 1) {
                    assert_eq!(ground, 0.0);
                }
                let cross = expectation(wi, wj, 1, 1) - expectation(wi, wj, 1, 0)
                    - expectation(wi, wj, 0, 1) + ground;
                let strength = rotational * coupling_squared(&reference.modes, i, j);
                zero_point += strength * ground;
                maximum_error = maximum_error.max((result.x_matrix[i][j] - strength * cross).abs());
            }
        }
        assert!(zero_point > 0.01);
        assert!(maximum_error < 1.0e-9);
        assert!((result.zero_point_cm - zero_point).abs() < 1.0e-9);
        let axis = [1.0, -2.0, 3.0].map(|v| v / 14.0_f64.sqrt());
        let (sin, cos) = 0.71_f64.sin_cos();
        let rotate = |v: [f64; 3]| {
            let dot = axis.iter().zip(v).map(|(&a, b)| a * b).sum::<f64>();
            std::array::from_fn::<_, 3, _>(|i| {
                let j = (i + 1) % 3;
                let k = (i + 2) % 3;
                cos * v[i] + sin * (axis[j] * v[k] - axis[k] * v[j]) + (1.0 - cos) * dot * axis[i]
            })
        };
        let rotated = build(positions.map(|p| {
            let r = rotate(p);
            std::array::from_fn(|i| r[i] + [0.6, -1.3, 2.0][i])
        }));
        let order = [2, 1, 5, 0, 4, 3];
        let transformed = HarmonicReference {
            frequencies_cm: order.iter().map(|&i| frequencies[i]).collect(),
            modes: order.iter().enumerate().map(|(new, &old)| {
                let sign = if new % 2 == 0 { 1.0 } else { -1.0 };
                reference.modes[old].chunks_exact(3).flat_map(|v| rotate([v[0], v[1], v[2]]).map(|x| sign*x)).collect()
            }).collect(),
            ..reference.clone()
        };
        let other = coriolis::coriolis_correction(&rotated, &transformed).unwrap();
        let mut rotation_error = (result.zero_point_cm - other.zero_point_cm).abs();
        for i in 0..6 {
            for j in 0..6 {
                rotation_error = rotation_error.max((other.x_matrix[i][j] - result.x_matrix[order[i]][order[j]]).abs());
            }
        }
        assert!(rotation_error < 1.0e-9);
        println!("isotropic inertia Coriolis: oscillator zero point {zero_point:.9}, x error {maximum_error:.3e}, rotation error {rotation_error:.3e} cm^-1");
    }

    use super::*;
    #[test]
    fn the_mode_stencil_inherits_unconverged_hessian_solves() {
        let calculator = GxtbCalculator::new(
            crate::parameters::ParameterStore::from_path("data/parameters").unwrap(),
        );
        let water = Molecule::new(
            vec![
                crate::molecule::Atom {
                    atomic_number: 8,
                    position: [0.0, 0.0, -0.14],
                },
                crate::molecule::Atom {
                    atomic_number: 1,
                    position: [0.0, 1.64, 1.14],
                },
                crate::molecule::Atom {
                    atomic_number: 1,
                    position: [0.0, -1.64, 1.14],
                },
            ],
            0,
        )
        .unwrap();
        let scf = GeneratedScfOptions::default();
        let options = AnharmonicOptions {
            richardson: true,
            ..Default::default()
        };
        let limited = crate::response::solver_config::ResponseSolverConfig {
            max_iterations: 1,
            ..Default::default()
        };
        let field =
            mode_differenced_with_solver(&calculator, &water, &scf, &options, &limited, false)
                .unwrap()
                .field;
        let Provenance::Unconverged { residual, .. } = field.provenance else {
            panic!("missing Hessian failure")
        };
        assert_eq!(residual, field.max_residual);
        assert!(residual > limited.tolerance);
        assert!(field.warnings.iter().any(|w| w.contains("[cpscf]")));
        println!(
            "mode differences: worst Hessian residual {residual:.6e}, {} warnings",
            field.warnings.len()
        );
        let clean = mode_differenced_with_solver(
            &calculator,
            &water,
            &scf,
            &options,
            &Default::default(),
            false,
        )
        .unwrap()
        .field;
        assert!(clean.max_residual > 0.0 && clean.max_residual <= limited.tolerance);
        println!(
            "converged stencil worst Hessian residual {:.6e}",
            clean.max_residual
        );
        assert!(
            matches!(clean.provenance,Provenance::FiniteDifference{step} if step==options.mode_step)
        );
    }
}
