// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Second-derivative (Hessian) framework.
//!
//! The shared downstream analysis ([`mass_weighted_frequencies`],
//! [`harmonic_modes`], [`HessianResult`]) removes the rigid-body subspace by
//! ECKART PROJECTION before diagonalizing ([`rigid_body`]), so translations
//! and rotations are exact zeros by construction and no frequency threshold
//! is ever consulted to identify them.
//!
//! Two providers fill the same (3N x 3N) Cartesian Hessian and feed it:
//!
//! - [`numerical`] — the FD REFERENCE route (central differences of the
//!   analytic gradient, 6N displaced evaluations in parallel; complete for
//!   every energy term). The production DEFAULT is [`HessianMethod::Analytic`].
//! - [`analytic`] — the PRODUCTION analytic (no finite difference) Hessian
//!   route and its reusable building blocks (Cartesian pair-term second
//!   derivatives, the coordination-number Hessian, the frozen-density and
//!   relaxed-density assemblies with the CPHF/UCPHF response). Closed-shell
//!   and open-shell input, molecular and periodic (Γ point) alike; the
//!   remaining production FD rows under PBC (the periodic AES / ACP /
//!   H0-anisotropy frozen `FdRow` blocks, the periodic finite-difference rows) are ledgered in
//!   `frozen_total`, shared by both spin cases, and retired by the design Jet
//!   layer (design §1 (retiring the periodic finite-difference rows)). The periodic AES `F_R` row (the periodic AES F_R) closed on
//!  .

pub(crate) mod acp_second;
pub mod analytic;
pub(crate) mod cpscf;
pub(crate) mod cpscf_kernel_aes;
pub(crate) mod cpscf_kernel_charge;
pub(crate) mod cpscf_kernel_exchange;
pub(crate) mod cpscf_kernel_misc;
pub(crate) mod cpscf_uhf;
pub mod dynamic_basis;
pub mod energy_response;
pub(crate) mod fock_geometry;
pub mod frozen;
pub(crate) mod frozen_acp_molecular;
pub(crate) mod frozen_aes_row;
pub(crate) mod frozen_alpb_molecular;
pub(crate) mod frozen_bocorr_molecular;
pub(crate) mod frozen_d4atm_molecular;
pub(crate) mod frozen_d4two_molecular;
pub(crate) mod frozen_h0aniso_analytic;
pub(crate) mod frozen_h0aniso_molecular;
pub(crate) mod frozen_ofx_molecular;
pub(crate) mod frozen_row;
pub(crate) mod frozen_thirdoff_molecular;
pub mod frozen_total;
pub mod metallic;
pub mod moment;
pub mod numerical;
pub mod overlap;
pub(crate) mod periodic;
pub(crate) mod relaxed_total;
pub mod rigid_body;
pub(crate) mod scaled_overlap_analytic;
pub(crate) mod shared_fd;
pub mod terms;

pub use analytic::{
    AnalyticHessianOptions, PairHessianTerm, add_pair_hessian, add_weighted_coordination_hessian,
    coordination_number_atom_hessian, coordination_number_atom_hessian_with_shifts,
    pair_hessian_block, weighted_pair_hessian,
};
pub use dynamic_basis::{
    shell_coefficient_second_derivative_component, shell_coefficient_second_derivatives_full,
};
pub use energy_response::{
    add_descriptor_kernel_hessian, add_geometry_kernel_hessian, add_spin_polarization_hessian,
    hessian_energy_weighted_density,
};
pub use frozen::{
    AtmTripleHessianInput, D4TwoBodyPairHessianInput, accumulate_pair_rqcn_hessian,
    acp_frozen_density_hessian, aes_frozen_density_hessian, d4_atm_frozen_density_hessian,
    d4_two_body_frozen_density_hessian, d4_two_body_frozen_density_hessian_from_model,
    distance_descriptor_derivatives, external_field_charge_frozen_density_hessian,
    external_field_dipole_frozen_density_hessian, first_order_onsite_frozen_density_hessian,
    fourth_order_charge_frozen_density_hessian, h0_frozen_density_hessian,
    mfx_frozen_density_hessian, mfx_frozen_density_hessian_unrestricted,
    ofx_frozen_density_hessian, ofx_frozen_density_hessian_unrestricted,
    onsite_scalar_charge_frozen_density_hessian, onsite_vsh_frozen_density_hessian,
    repulsion_frozen_density_hessian, second_order_charge_frozen_density_hessian,
    spin_polarization_frozen_density_hessian, third_order_onsite_charge_frozen_density_hessian,
};
pub use frozen_total::{
    FrozenDensityHessian, FrozenTermState, FrozenTermStatus, frozen_density_hessian,
};
pub use numerical::{numerical_hessian, numerical_hessian_report};
pub use rigid_body::{
    HarmonicModes, ProjectedHessian, RigidBodyProjection, RigidBodySubspace, RigidBodyTreatment,
    harmonic_modes, harmonic_modes_in_electric_field, harmonic_modes_with_masses,
    project_rigid_body, rigid_body_subspace, translation_sum_rule_residual,
};
pub use terms::add_scalar_chain_rule_hessian;
pub(crate) use terms::SiteChain;

use crate::error::{GxtbError, Result};
use crate::matrix::Matrix;
use crate::molecule::Molecule;
use crate::response::ResponseSolverConfig;
use crate::response::perturbation::Provenance;

/// Which second-derivative engine [`harmonic_analysis`] runs.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum HessianMethod {
    /// Fully-analytic relaxed Hessian (the DEFAULT): the frozen-(P,W) Tier-1
    /// part plus the CPHF (closed-shell) / coupled UCPHF (open-shell) density
    /// relaxation, with the analytic `F_R` columns. ONE SCF; validated against
    /// the numerical Hessian at ~1e-5 absolute (Richardson references ~2e-7).
    #[default]
    Analytic,
    /// Central finite difference of the fully-relaxed analytic gradient
    /// (`2 * 3N` SCF + gradient evaluations). The FD reference engine.
    Numerical,
}

#[derive(Clone, Debug)]
pub struct HessianOptions {
    /// Cartesian displacement (bohr) for the central differences (numerical
    /// method; the analytic method uses it only for the few semi-analytic
    /// frozen row blocks).
    pub step_bohr: f64,
    /// Second-derivative engine (fully-analytic by default).
    pub method: HessianMethod,
}

impl Default for HessianOptions {
    fn default() -> Self {
        Self {
            step_bohr: 5.0e-3,
            method: HessianMethod::Analytic,
        }
    }
}

#[derive(Clone, Debug)]
pub struct HessianResult {
    /// Symmetrized Cartesian Hessian (3N x 3N, Eh/bohr^2), row/column order
    /// (atom0_x, atom0_y, atom0_z, atom1_x, ...).
    pub cartesian: Matrix,
    /// Harmonic frequencies in cm^-1 (negative = imaginary mode), ascending,
    /// with the rigid-body subspace PROJECTED OUT ([`mass_weighted_frequencies`]):
    /// the translations and rotations (translations only under PBC) are exact
    /// zeros by construction, and every other entry is a genuine vibration --
    /// imaginary ones included, reported negative rather than dropped.
    pub frequencies_cm: Vec<f64>,
}

/// A Cartesian Hessian TOGETHER WITH its design §2.2 "convergence-reporting policy"
/// convergence verdict: a response solver that did not converge must never
/// be silently reported as a result.
///
/// This is the REAL production entry point for the analytic engine
/// ([`analytic_hessian_report`]) and, where the numerical engine has a
/// meaningful verdict of its own, for it too
/// ([`numerical::numerical_hessian_report`]). [`analytic_hessian`] and
/// [`numerical::numerical_hessian`] are thin wrappers kept ONLY so existing
/// callers that ask for a bare `Matrix` (the CLI, the Python bindings,
/// `response::raman`, `phonon::dynmat`/`phonon::cubic`, `anharmonic`) keep
/// compiling unchanged; every one of them DROPS this verdict at the call
/// site, and a caller that does that cannot honour the convergence-report
/// policy. New production code should call the `_report` entry and carry
/// `converged`/`warnings`/`provenance` onward (see [`crate::vibrational`]).
#[derive(Clone, Debug)]
pub struct HessianReport {
    /// Symmetrized Cartesian Hessian (3N x 3N, Eh/bohr^2).
    pub cartesian: Matrix,
    /// `true` when every solve behind this Hessian is known to have
    /// converged: the analytic engine's reference SCF and CPHF/UCPHF
    /// coordinate solves, or the numerical engine's `6N` displaced SCFs
    /// ([`numerical::numerical_hessian_report`]).
    pub converged: bool,
    /// `WARNING [...]` lines of the solves behind this Hessian, verbatim.
    /// The analytic engine forwards these to
    /// [`crate::diagnostics::warning_sink`] at assembly time (inside the
    /// crate-internal `relaxed_total::relaxed_density_hessian_fd_fr` /
    /// `..._unrestricted`); nothing is swallowed by this type.
    pub warnings: Vec<String>,
    /// Largest relative CG residual over the CPHF/UCPHF coordinate solves
    /// (analytic engine). The numerical engine runs no CPHF solve at all;
    /// there [`numerical::numerical_hessian_report`] reports the worst FINAL
    /// SCF density/Fock residual of the `6N` displaced evaluations instead —
    /// a different quantity than a CG residual, documented at that entry
    /// point rather than invented here as `0.0`.
    pub max_cg_residual: f64,
    /// `max |H_ab − H_ba|` (Eh/bohr²) of the assembled matrix **BEFORE**
    /// [`Matrix::symmetrize`] — the defect the symmetrization then removes.
    ///
    /// `cartesian` is symmetric by construction, so it cannot be used to test
    /// the assembly; this number is the only place the pre-symmetrization
    /// evidence survives. The crate's standing rule is "assert, do not
    /// symmetrize"; where symmetrizing IS right (the second derivative of a
    /// variational functional is symmetric, so `½(H + Hᵀ)` is the better
    /// estimator of the same quantity), the rule becomes "symmetrize, but
    /// REPORT what was removed" — otherwise a defect in a new assembly is
    /// destroyed before anything can see it.
    ///
    /// Both engines fill it from their own raw matrix:
    /// * analytic — the Scheme-A assembly (integer filling) or the theory
    ///   (17.16) assembly (the Fermi-smeared / metallic branch, which is a
    ///   DIFFERENT assembly and therefore carries its own evidence);
    /// * numerical — the raw central-difference Jacobian, whose asymmetry is
    ///   the `O(h²)` truncation of `6N` independent displaced gradients and is
    ///   correspondingly much larger than the analytic one.
    ///
    /// Interpret it against the scale of `cartesian`: a bound on it is
    /// vacuous unless the matrix itself is resolvably non-zero.
    pub antisymmetry: f64,
    /// Where this Hessian came from, via the single design §2.2 mapping site
    /// ([`Provenance::from_convergence`] / `..._with`): [`Provenance::Analytic`]
    /// for the analytic engine when the reference SCF and every CPHF/UCPHF solve converged,
    /// [`Provenance::FiniteDifference`] for the numerical engine when every
    /// underlying SCF converged, and [`Provenance::Unconverged`] (worst
    /// residual and iteration count) when `converged` is `false`.
    /// An analytic Hessian can carry the final reference SCF RMS residual
    /// here when the SCF failed. The CPHF/UCPHF residual remains available
    /// separately in `max_cg_residual`.
    pub provenance: Provenance,
}

/// sqrt(Eh / (amu * bohr^2)) expressed in cm^-1 (harmonic frequency factor).
pub const FREQUENCY_AU_TO_CM: f64 = 5140.4871;

/// Standard atomic weights (amu) for Z = 1..=103 (most abundant/standard).
const ATOMIC_MASSES: [f64; 103] = [
    1.008, 4.0026, 6.94, 9.0122, 10.81, 12.011, 14.007, 15.999, 18.998, 20.180, 22.990, 24.305,
    26.982, 28.085, 30.974, 32.06, 35.45, 39.948, 39.098, 40.078, 44.956, 47.867, 50.942, 51.996,
    54.938, 55.845, 58.933, 58.693, 63.546, 65.38, 69.723, 72.630, 74.922, 78.971, 79.904, 83.798,
    85.468, 87.62, 88.906, 91.224, 92.906, 95.95, 97.0, 101.07, 102.91, 106.42, 107.87, 112.41,
    114.82, 118.71, 121.76, 127.60, 126.90, 131.29, 132.91, 137.33, 138.91, 140.12, 140.91, 144.24,
    145.0, 150.36, 151.96, 157.25, 158.93, 162.50, 164.93, 167.26, 168.93, 173.05, 174.97, 178.49,
    180.95, 183.84, 186.21, 190.23, 192.22, 195.08, 196.97, 200.59, 204.38, 207.2, 208.98, 209.0,
    210.0, 222.0, 223.0, 226.0, 227.0, 232.04, 231.04, 238.03, 237.0, 244.0, 243.0, 247.0, 247.0,
    251.0, 252.0, 257.0, 258.0, 259.0, 262.0,
];

pub fn atomic_mass(atomic_number: u8) -> Result<f64> {
    usize::from(atomic_number)
        .checked_sub(1)
        .and_then(|index| ATOMIC_MASSES.get(index).copied())
        .ok_or_else(|| GxtbError::InvalidInput(format!("no atomic mass for Z={atomic_number}")))
}

/// Harmonic frequencies (cm^-1, ascending; negative = imaginary) from a
/// Cartesian Hessian by mass-weighted diagonalization, with the RIGID-BODY
/// SUBSPACE PROJECTED OUT ([`rigid_body`]).
///
/// The translations and rotations (translations only for a periodic cell)
/// come back as EXACT zeros because the subspace was removed before the
/// diagonalization -- not because their frequencies fell under a cut. Which
/// entries those are is [`harmonic_modes`]'s `rigid_body` flag; this
/// convenience entry returns frequencies only, so a caller that needs the
/// classification must use [`harmonic_modes`] rather than counting near-zero
/// entries (the practice this projection abolishes).
///
/// Use [`mass_weighted_frequencies_with`] with [`RigidBodyTreatment::Keep`]
/// for the UNPROJECTED spectrum -- a diagnostic, because
/// [`RigidBodyProjection::projected_frobenius`] is only interpretable against
/// the spectrum it was removed from.
pub fn mass_weighted_frequencies(hessian: &Matrix, molecule: &Molecule) -> Result<Vec<f64>> {
    mass_weighted_frequencies_with(hessian, molecule, RigidBodyTreatment::Project)
}

/// [`mass_weighted_frequencies`] with an explicit rigid-body treatment.
///
/// [`RigidBodyTreatment::Keep`] is the raw mass-weighted diagonalization and
/// exists for diagnostics only: it cannot say which modes are rigid-body, and
/// any caller that then guesses from the frequencies has reintroduced exactly
/// the bug the projection removes.
pub fn mass_weighted_frequencies_with(
    hessian: &Matrix,
    molecule: &Molecule,
    treatment: RigidBodyTreatment,
) -> Result<Vec<f64>> {
    Ok(harmonic_modes(hessian, molecule, treatment)?.frequencies_cm)
}

/// The internal frozen-block row step (bohr) the analytic Hessian entry uses
/// (the value every acceptance test runs at). The CPHF solve controls come
/// from the single [`ResponseSolverConfig`] (design §2.2), not from a local
/// constant pair.
const ANALYTIC_HESSIAN_FROZEN_STEP: f64 = 1.0e-3;

/// Select the mixer for the unrestricted periodic analytic Hessian reference.
pub(crate) fn apply_periodic_hessian_reference_mixer(
    molecule: &Molecule,
    options: &mut crate::integrals::GeneratedScfOptions,
) {
    if molecule.cell().is_some()
        && (molecule.spin_multiplicity() > 1 || options.force_unrestricted)
    {
        options.scf.mixer.get_or_insert(crate::accel::MixerKind::Cdiis);
    }
}

/// [`analytic_hessian_report`] with explicit design §2.2 solver controls instead
/// of [`ResponseSolverConfig::default()`].
///
/// The whole config travels (it used to be the two scalars `(cap, tolerance)`,
/// with the other four controls re-defaulted inside `relaxed_total` — a silent
/// drop), and the NUMERICAL engine ignores it entirely because that route runs
/// no response solve at all.
///
/// Two callers: the design §2.2 convergence-propagation gates, which drive an
/// artificially capped solve (the same recipe as `relaxed_total`'s
/// `artificial_non_convergence_reaches_the_hessian_result_and_the_sink`), and
/// the Python surface, where the six `response_*` keywords and the
/// `GxTB(response_…=…)` constructor options reach the Hessian through here.
/// That is why it is `pub`: without it `GxTB(response_max_iterations=1)`
/// could not make `get_hessian()`'s verdict `False`, and the regression gate
/// for a stale `calc.converged` would have nothing to drive.
pub fn analytic_hessian_report_with_solver(
    calculator: &crate::calculator::GxtbCalculator,
    molecule: &Molecule,
    scf_options: &crate::integrals::GeneratedScfOptions,
    solver: &ResponseSolverConfig,
) -> Result<HessianReport> {
    analytic_hessian_report_with_solver_caching(calculator, molecule, scf_options, solver, None)
}

/// [`analytic_hessian_report`] with explicit CPHF/UCPHF solver controls, that
/// also hands back the shared `U^{(R)}` cache its CPHF loop filled
/// (design §12 (response caching and streaming (ii))).
///
/// Caching is OPT-IN: `cache_out = None` (what [`analytic_hessian_report`]
/// passes) allocates nothing, because a filled cache holds `3N` `nao × nao`
/// density responses plus their amplitudes — exactly the `O(3N·nao²)`
/// residency design §12 (response caching and streaming (iv)) spent its increments REMOVING (192 MiB at 126
/// atoms / nao 252). A caller pays for it only when a second consumer is
/// about to read those columns, which is what makes the trade a win: the
/// `--ir` path's APT was materializing the same `3N` matrices for itself
/// anyway, so sharing them costs only the amplitudes (`3N·n_occ·n_virt`,
/// ~48 MiB at that size) and saves `3N` solves.
///
/// With `cache_out = Some(slot)`, `*slot` is set to `Some(..)` exactly when
/// the closed-shell integer-filling branch ran — the only branch whose
/// unknown is the `U^{(R)}` the APT and the `dP/dR` consumers want. On the
/// open-shell (molecular or periodic) or Fermi-smeared branches it is left
/// `None` and every later consumer solves for itself, exactly as before.
///
/// The Hessian itself is BIT-IDENTICAL either way: filling the cache adds an
/// assembly of `dP(U^a) + P_a^S` (which the Hessian's own metric leg already
/// computes both halves of) and changes nothing that enters the matrix.
pub(crate) fn analytic_hessian_report_with_solver_caching(
    calculator: &crate::calculator::GxtbCalculator,
    molecule: &Molecule,
    scf_options: &crate::integrals::GeneratedScfOptions,
    solver: &ResponseSolverConfig,
    cache_out: Option<&mut Option<crate::response::geometry_density::GeometryResponseCache>>,
) -> Result<HessianReport> {
    if scf_options.nn_path().is_some() {
        // The Hessian of the NN-xTB energy, the network's share included.
        return crate::nn::path_hessian::following_hessian(
            calculator, molecule, scf_options, solver,
        );
    }
    let mut scf = scf_options.clone();
    scf.include_derivative_buffers = true;
    apply_periodic_hessian_reference_mixer(molecule, &mut scf);
    let generated = calculator.generate_scf_state(molecule, scf.clone())?;
    // A nearly degenerate state can report SCF convergence far from its
    // stationary point along a soft rotation; converge it there first
    // (`response::soft_reference`, a no-op for every ordinary state).
    // A nearly linear radical: the SCF entry has put the π shell on its
    // ground symmetric orientation (`response::pi_orientation`; nothing for
    // every other state), and reports how that went.
    let orientation = generated.pi_orientation.clone();
    let oriented = crate::response::soft_reference::is_oriented(orientation.as_ref());
    // An oriented reference is stationary along the turn by symmetry: the
    // Newton refinement would only chase the SCF's noise along it.
    let (mut generated, soft) = if oriented {
        (generated, crate::response::soft_reference::SETTLED)
    } else {
        crate::response::soft_reference::converge_soft_rotations(
            calculator, molecule, &scf, generated, solver,
        )?
    };
    let open_shell = generated.electronic_state.alpha_density.is_some();
    // the periodic Γ Hessian work: the Γ-point analytic Hessian is wired and gated for BOTH spin
    // cases. Closed shell: `hessian::periodic::coverage_probe::
    // periodic_relaxed_hessian_matches_richardson_finite_difference` (2.9e-6
    // Eh/bohr² on full default physics against a Richardson FD reference).
    // Open shell: `hessian::periodic::open_shell` measures each UCPHF
    // ingredient on a compact radical cell against its own cell-preserving FD
    // reference (per-spin `F_R`, the coupled kernel, the spin-specific frozen
    // blocks) and gates the public entry against the Richardson-extrapolated
    // numerical Hessian, the big-box molecular limit and the acoustic sum rule.
    // Both spin cases share the analytic periodic ACP/H0/AES frozen blocks.
    // Ingredient provenance still propagates if a diagnostic fallback is used.
    //
    // Still refused upstream, for either spin, by the SCF that has to run
    // first: implicit solvation under a cell.
    let mut relaxed = if open_shell {
        relaxed_total::relaxed_density_hessian_fd_fr_unrestricted(
            calculator,
            molecule,
            &scf,
            &mut generated,
            ANALYTIC_HESSIAN_FROZEN_STEP,
            ANALYTIC_HESSIAN_FROZEN_STEP,
            solver,
        )
        .map_err(|error| soft.explain(error))?
    } else if let Some(slot) = cache_out {
        // design §12 (response caching and streaming (ii)): a fresh cache bound to THIS converged state and
        // these solver controls. The Hessian fills it; the caller (the
        // vibrational analysis of an `--ir` run) passes it on to the APT.
        // `kT > 0` takes the metallic branch inside, which leaves the cache
        // empty — hence the `is_empty()` test below rather than an assumption.
        let mut fresh = crate::response::geometry_density::GeometryResponseCache::new(
            molecule, &generated, solver,
        )
        .map_err(|error| soft.explain(error))?;
        let relaxed = relaxed_total::relaxed_density_hessian_fd_fr_caching(
            calculator,
            molecule,
            &scf,
            &mut generated,
            ANALYTIC_HESSIAN_FROZEN_STEP,
            ANALYTIC_HESSIAN_FROZEN_STEP,
            solver,
            &mut fresh,
        )
        .map_err(|error| soft.explain(error))?;
        *slot = if fresh.cached_coordinates().is_empty() {
            None
        } else {
            Some(fresh)
        };
        relaxed
    } else {
        relaxed_total::relaxed_density_hessian_fd_fr(
            calculator,
            molecule,
            &scf,
            &mut generated,
            ANALYTIC_HESSIAN_FROZEN_STEP,
            ANALYTIC_HESSIAN_FROZEN_STEP,
            solver,
        )
        .map_err(|error| soft.explain(error))?
    };
    if crate::solvation::cpcmx_post::requested(&scf) {
        let correction = crate::solvation::cpcmx_post::correction(
            calculator,
            molecule,
            &scf,
            &mut generated,
            true,
            solver,
        )?;
        relaxed.matrix.add_assign(&correction.hessian)?;
        if let Some(report) = correction.thermal_report {
            relaxed.converged &= report.converged;
            relaxed.max_cg_residual = relaxed.max_cg_residual.max(report.max_residual);
            for warning in &report.warnings {
                crate::diagnostics::warning_sink::emit(warning);
            }
            relaxed.warnings.extend(report.warnings);
        }
    }
    let soft_warning = soft.warning();
    let flags = crate::response::orientation_rules::reference_flags(
        orientation.as_ref().map(|o| (o.degenerate, o.final_asymmetry)),
        crate::response::pi_orientation::SYMMETRIC_ORIENTATION,
        soft.suspect.is_some(),
        soft_warning.is_some(),
    );
    if let Some(warning) = crate::response::degenerate_shell::warn_derivatives(&generated, "analytic Hessian") {
        relaxed.warnings.push(warning);
    }
    if flags.undetermined_orientation {
        let o = orientation.as_ref().expect("flagged only with a report");
        let warning = crate::response::soft_reference::undetermined_orientation_warning(o);
        crate::diagnostics::warning_sink::emit(&warning);
        relaxed.warnings.push(warning);
    }
    if flags.soft_rotation
        && let Some(warning) = soft_warning
    {
        crate::diagnostics::warning_sink::emit(&warning);
        relaxed.warnings.push(warning);
    }
    let converged = crate::response::orientation_rules::converged_after(relaxed.converged, flags);
    if converged != relaxed.converged {
        relaxed.converged = converged;
        // The label the CLI prints and saves goes by the provenance.
        relaxed.provenance =
            Provenance::from_convergence(false, relaxed.max_cg_residual, relaxed.iterations);
    }
    let reference_converged = generated.scc_converged && generated.scf.converged;
    if !reference_converged {
        let residual = generated
            .scf
            .history
            .last()
            .map_or(0.0, |cycle| cycle.residual_rms);
        let warning = format!(
            "WARNING [scf] analytic Hessian reference did not converge (SCF converged={}, {} cycles, final RMS residual {:.6e}; outer SCC converged={}, {} cycles)",
            generated.scf.converged,
            generated.scf.cycles,
            residual,
            generated.scc_converged,
            generated.scc_cycles,
        );
        crate::diagnostics::warning_sink::emit(&warning);
        relaxed.warnings.push(warning);
        let mut worst = (residual, generated.scf.cycles);
        if let Provenance::Unconverged {
            residual,
            iterations,
        } = relaxed.provenance
        {
            if residual > worst.0 || (residual == worst.0 && iterations > worst.1) {
                worst = (residual, iterations);
            }
        }
        relaxed.provenance = Provenance::from_convergence(false, worst.0, worst.1);
    }
    Ok(HessianReport {
        cartesian: relaxed.matrix,
        converged: reference_converged && relaxed.converged,
        warnings: relaxed.warnings,
        max_cg_residual: relaxed.max_cg_residual,
        // The pre-symmetrization defect of whichever assembly ran (Scheme A at
        // integer filling, theory (17.16) on the Fermi-smeared branch). Kept
        // out to the API rather than dropped at this boundary: the matrix
        // above has already been symmetrized, so this is the only surviving
        // evidence about the assembly that produced it.
        antisymmetry: relaxed.antisymmetry,
        provenance: relaxed.provenance,
    })
}

/// The **fully-analytic relaxed Cartesian Hessian** (`3N x 3N`, Eh/bohr^2,
/// symmetrized) TOGETHER WITH its design §2.2 convergence verdict: the Tier-1
/// frozen-(P,W) Hessian plus the CPHF (closed-shell) or coupled UCPHF
/// (open-shell, routed automatically from the converged state) density
/// relaxation, with fully-analytic `F_R` columns. Runs ONE SCF (the numerical
/// Hessian runs `2 * 3N`); validated against the numerical Hessian at ~1e-5
/// absolute (vs Richardson references ~2e-7) on the acceptance suite. ATOMIC
/// UNITS.
///
/// This is the REAL production entry point (see [`HessianReport`]);
/// [`analytic_hessian`] is a thin wrapper for callers that still want a bare
/// `Matrix`.
pub fn analytic_hessian_report(
    calculator: &crate::calculator::GxtbCalculator,
    molecule: &Molecule,
    scf_options: &crate::integrals::GeneratedScfOptions,
) -> Result<HessianReport> {
    analytic_hessian_report_with_solver_caching(
        calculator,
        molecule,
        scf_options,
        &ResponseSolverConfig::default(),
        None,
    )
}

/// [`analytic_hessian_report`] that also hands back the `U^{(R)}` cache its
/// CPHF loop filled, for a caller that is about to ask for another geometry
/// response around the same state (design §12 (response caching and streaming (ii)); the `--ir` path is the
/// one production caller today). See
/// [`analytic_hessian_report_with_solver_caching`] for when `cache` is
/// populated.
pub(crate) fn analytic_hessian_report_caching(
    calculator: &crate::calculator::GxtbCalculator,
    molecule: &Molecule,
    scf_options: &crate::integrals::GeneratedScfOptions,
    cache: &mut Option<crate::response::geometry_density::GeometryResponseCache>,
) -> Result<HessianReport> {
    analytic_hessian_report_with_solver_caching(
        calculator,
        molecule,
        scf_options,
        &ResponseSolverConfig::default(),
        Some(cache),
    )
}

/// [`analytic_hessian_report`] with the convergence verdict DROPPED, keeping
/// the historical bare-`Matrix` signature for callers this task's file
/// ownership did not extend to (the CLI, the Python bindings,
/// `response::raman`, `phonon::dynmat`/`phonon::cubic`, `anharmonic`; see
/// each entry point's own docs for the design §2.2 caveat). A production caller
/// that drops this verdict cannot honour the convergence-report policy (the design notes
/// §2.2, "convergence-reporting policy": a response solver that did not converge must
/// never be silently reported as a result) -- prefer
/// [`analytic_hessian_report`].
pub fn analytic_hessian(
    calculator: &crate::calculator::GxtbCalculator,
    molecule: &Molecule,
    scf_options: &crate::integrals::GeneratedScfOptions,
) -> Result<Matrix> {
    Ok(analytic_hessian_report(calculator, molecule, scf_options)?.cartesian)
}

/// A [`HessianResult`] (matrix + harmonic frequencies) TOGETHER WITH the
/// design §2.2 convergence verdict of the engine that produced the matrix.
///
/// The frequencies add no solve of their own — they are an Eckart projection
/// and a symmetric diagonalization of `hessian.cartesian` — so there is
/// nothing to report about them beyond the Hessian's own verdict, which is why
/// this type carries [`HessianReport`] whole instead of re-flattening its
/// fields. A caller that wants `converged` / `warnings` / `max_cg_residual` /
/// `antisymmetry` reads them off [`Self::hessian`]; [`Self::provenance`] is
/// the same forwarding, spelled out because "where did this spectrum come
/// from" is the question a frequency consumer actually asks.
#[derive(Clone, Debug)]
pub struct HarmonicAnalysisReport {
    /// The Cartesian Hessian and its convergence verdict.
    pub hessian: HessianReport,
    /// Harmonic frequencies in cm^-1 (ascending; negative = imaginary), with
    /// the rigid-body subspace projected out — see
    /// [`mass_weighted_frequencies`]. These are EXACT zeros for the
    /// translations/rotations by construction, not small numbers.
    pub frequencies_cm: Vec<f64>,
}

impl HarmonicAnalysisReport {
    /// Where the spectrum came from: the Hessian's own provenance, because a
    /// projection and a diagonalization introduce no further approximation and
    /// no further solve. [`Provenance::Unconverged`] therefore reaches the
    /// frequencies exactly as it reaches the matrix.
    pub fn provenance(&self) -> Provenance {
        self.hessian.provenance
    }

    /// `true` when every solve behind the Hessian converged
    /// ([`HessianReport::converged`]); the frequencies carry no separate
    /// verdict.
    pub fn converged(&self) -> bool {
        self.hessian.converged
    }
}

/// Full second-derivative analysis TOGETHER WITH its design §2.2 convergence
/// verdict: Cartesian Hessian (numerical FD or the fully-analytic relaxed
/// Hessian, per `options.method`) + harmonic frequencies + the report of the
/// engine behind them.
///
/// This is the REAL production entry point; [`harmonic_analysis`] is a thin
/// wrapper that drops the verdict for callers that still want the historical
/// [`HessianResult`]. The arithmetic is IDENTICAL either way — the wrapper
/// discards a struct, it does not take a different route — so a bit-parity
/// snapshot cannot tell the two apart.
/// `solver` carries the design §2.2 response controls for the ANALYTIC engine's
/// CPHF/UCPHF solves. The NUMERICAL engine runs no response solve, so it
/// ignores them — which is a statement about that route, not a silent drop:
/// [`HessianReport::provenance`] says which engine ran and
/// [`HessianReport::max_cg_residual`] then reports a displaced-SCF residual
/// rather than a CG one.
pub fn harmonic_analysis_report(
    calculator: &crate::calculator::GxtbCalculator,
    molecule: &Molecule,
    scf_options: &crate::integrals::GeneratedScfOptions,
    options: &HessianOptions,
    solver: &ResponseSolverConfig,
) -> Result<HarmonicAnalysisReport> {
    harmonic_analysis_report_with_masses(calculator, molecule, scf_options, options, solver, None)
}

/// Harmonic analysis with optional atom-specific masses in amu. The Cartesian
/// force constants are electronic and independent of isotope substitution.
pub fn harmonic_analysis_report_with_masses(
    calculator: &crate::calculator::GxtbCalculator,
    molecule: &Molecule,
    scf_options: &crate::integrals::GeneratedScfOptions,
    options: &HessianOptions,
    solver: &ResponseSolverConfig,
    masses: Option<&[f64]>,
) -> Result<HarmonicAnalysisReport> {
    let masses = rigid_body::nuclear_masses(molecule, masses)?;
    let hessian = match options.method {
        HessianMethod::Numerical => {
            numerical::numerical_hessian_report(calculator, molecule, scf_options, options)?
        }
        HessianMethod::Analytic => {
            analytic_hessian_report_with_solver(calculator, molecule, scf_options, solver)?
        }
    };
    let frequencies_cm = harmonic_modes_in_electric_field(
        &hessian.cartesian,
        molecule,
        RigidBodyTreatment::Project,
        Some(&masses),
        scf_options.electric_field,
    )?
    .frequencies_cm;
    Ok(HarmonicAnalysisReport {
        hessian,
        frequencies_cm,
    })
}

/// [`harmonic_analysis_report`] with the convergence verdict DROPPED, keeping
/// the historical [`HessianResult`] signature for callers that never carried
/// it (the CLI's `--hessian`, `vibrational`'s numerical branch). A production
/// caller that drops the verdict cannot honour the convergence-report policy
/// (design §2.2) — prefer [`harmonic_analysis_report`].
pub fn harmonic_analysis(
    calculator: &crate::calculator::GxtbCalculator,
    molecule: &Molecule,
    scf_options: &crate::integrals::GeneratedScfOptions,
    options: &HessianOptions,
) -> Result<HessianResult> {
    let report = harmonic_analysis_report(
        calculator,
        molecule,
        scf_options,
        options,
        &ResponseSolverConfig::default(),
    )?;
    Ok(HessianResult {
        cartesian: report.hessian.cartesian,
        frequencies_cm: report.frequencies_cm,
    })
}

#[cfg(test)]
mod api_tests {
    use super::*;
    use crate::calculator::GxtbCalculator;
    use crate::integrals::GeneratedScfOptions;
    use crate::molecule::Atom;
    use crate::parameters::ParameterStore;

    /// The PUBLIC analytic-Hessian entry (`method: Analytic`) must agree with
    /// the FD reference route (`method: Numerical`) on water (matrix +
    /// frequencies) -- the API-level gate for the harmonic_analysis dispatch
    /// and the CLI / Python wiring.
    ///
    /// ★ The reference leg MUST spell out `HessianMethod::Numerical`.
    /// `HessianOptions::default()` carries `method: Analytic` (the production
    /// default), so a reference built from the bare default compares the
    /// analytic engine to ITSELF and reports an identically-zero deviation --
    /// a green, entirely vacuous gate. The `worst > 1e-14` assert below is the
    /// tripwire that makes that mistake fail loudly instead of passing.
    ///
    /// Measured with the Numerical reference leg (step 5e-3 bohr,
    /// SCF tolerances 1e-11 / 1e-9 / 1e-9): matrix 7.2e-6 Eh/bohr^2,
    /// frequencies 0.14 cm^-1. The 2e-5 matrix gate sits ~3x above that
    /// FD-truncation-level residual and is the binding check; the 5 cm^-1
    /// frequency gate is a secondary sanity bound (35x headroom) left as-is.
    #[test]
    fn analytic_hessian_public_entry_matches_numerical() {
        let parameters = ParameterStore::from_path("data/parameters").expect("parameters");
        let calculator = GxtbCalculator::new(parameters);
        let molecule = Molecule::new(
            vec![
                Atom {
                    atomic_number: 8,
                    position: [0.0, 0.0, 0.0],
                },
                Atom {
                    atomic_number: 1,
                    position: [0.13, 1.43, 1.06],
                },
                Atom {
                    atomic_number: 1,
                    position: [-0.17, -1.40, 1.05],
                },
            ],
            0,
        )
        .expect("water");
        let mut scf_options = GeneratedScfOptions::default();
        scf_options.scf.energy_tolerance = 1.0e-11;
        scf_options.scf.density_tolerance = 1.0e-9;
        scf_options.scf.residual_tolerance = 1.0e-9;
        let numerical = harmonic_analysis(
            &calculator,
            &molecule,
            &scf_options,
            &HessianOptions {
                method: HessianMethod::Numerical,
                ..Default::default()
            },
        )
        .expect("numerical analysis");
        let analytic = harmonic_analysis(
            &calculator,
            &molecule,
            &scf_options,
            &HessianOptions {
                method: HessianMethod::Analytic,
                ..Default::default()
            },
        )
        .expect("analytic analysis");
        let n = numerical.cartesian.nrows();
        let mut worst = 0.0_f64;
        for i in 0..n {
            for j in 0..n {
                worst = worst.max((numerical.cartesian[(i, j)] - analytic.cartesian[(i, j)]).abs());
            }
        }
        let mut worst_freq = 0.0_f64;
        for (a, b) in numerical
            .frequencies_cm
            .iter()
            .zip(&analytic.frequencies_cm)
        {
            worst_freq = worst_freq.max((a - b).abs());
        }
        eprintln!(
            "public analytic vs numerical Hessian: matrix {worst:.3e} Eh/bohr^2, frequencies \
             {worst_freq:.3e} cm^-1"
        );
        // NON-VACUITY: two genuinely different engines (one SCF + CPHF vs 6N
        // displaced SCF+gradient evaluations) can never agree to the last bit.
        // An exactly-zero deviation therefore means the reference leg was NOT
        // the numerical route -- fail rather than report a free pass.
        assert!(
            worst > 1.0e-14,
            "vacuous comparison: the reference Hessian is bit-identical to the analytic one \
             ({worst:.3e} Eh/bohr^2) -- the reference leg is not running the numerical route"
        );
        assert!(worst <= 2.0e-5, "matrix mismatch {worst:.3e}");
        assert!(
            worst_freq <= 5.0,
            "frequency mismatch {worst_freq:.3e} cm^-1"
        );
    }

    fn water_molecule() -> Molecule {
        Molecule::new(
            vec![
                Atom {
                    atomic_number: 8,
                    position: [0.0, 0.0, 0.0],
                },
                Atom {
                    atomic_number: 1,
                    position: [0.13, 1.43, 1.06],
                },
                Atom {
                    atomic_number: 1,
                    position: [-0.17, -1.40, 1.05],
                },
            ],
            0,
        )
        .expect("water")
    }

    /// design §2.2 convergence-report policy, at the `HessianReport` boundary:
    /// an artificially capped CPHF (one iteration, the same recipe as
    /// `relaxed_total`'s `artificial_non_convergence_reaches_the_hessian_result_and_the_sink`)
    /// must reach `analytic_hessian_report` as `converged = false` /
    /// `Provenance::Unconverged`, NOT vanish the way it used to at the old
    /// bare-`Matrix` `analytic_hessian` boundary. The converse (production
    /// defaults) must show `converged = true` / `Provenance::Analytic`, so
    /// the gate cannot pass by always reporting the unconverged branch.
    #[test]
    fn analytic_hessian_report_carries_the_convergence_verdict() {
        let parameters = ParameterStore::from_path("data/parameters").expect("parameters");
        let calculator = GxtbCalculator::new(parameters);
        let molecule = water_molecule();
        let scf_options = GeneratedScfOptions::default();

        let capped = analytic_hessian_report_with_solver(
            &calculator,
            &molecule,
            &scf_options,
            &ResponseSolverConfig {
                max_iterations: 1,
                ..ResponseSolverConfig::default()
            },
        )
        .expect("an unconverged-but-finite Hessian is returned, not an error");
        assert!(!capped.converged, "expected an unconverged report");
        assert!(
            !capped.warnings.is_empty(),
            "an unconverged report must carry at least one WARNING [cpscf] line"
        );
        assert!(
            capped.warnings.iter().all(|line| line.contains("[cpscf]")),
            "{:?}",
            capped.warnings
        );
        assert!(
            matches!(capped.provenance, Provenance::Unconverged { .. }),
            "{:?}",
            capped.provenance
        );
        assert!(capped.cartesian.data().iter().all(|v| v.is_finite()));

        // NON-VACUITY: the production defaults on the SAME molecule/options
        // must converge cleanly, so this gate cannot pass by reporting
        // `Unconverged` unconditionally.
        let clean = analytic_hessian_report(&calculator, &molecule, &scf_options)
            .expect("production-default Hessian report");
        assert!(clean.converged, "expected a converged report");
        assert!(clean.warnings.is_empty(), "{:?}", clean.warnings);
        assert!(
            matches!(clean.provenance, Provenance::Analytic),
            "{:?}",
            clean.provenance
        );

        // `analytic_hessian` (the bare-Matrix wrapper) must still agree with
        // the report's matrix bit for bit -- it is a thin delegate, not a
        // second computation.
        let bare = analytic_hessian(&calculator, &molecule, &scf_options).expect("bare matrix");
        for (a, b) in bare.data().iter().zip(clean.cartesian.data().iter()) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
    }

    /// [`harmonic_analysis_report`] carries the SAME verdict to the FREQUENCIES.
    ///
    /// The Rust half of the three-surface gate behind `gxtb_rs.
    /// frequencies_report` / `GxTB.get_frequencies_report()`: a spectrum
    /// diagonalized out of an unconverged Hessian must not read as converged
    /// just because the diagonalization itself succeeded. The eigenproblem adds
    /// no solve, so the verdict is the Hessian's and this asserts exactly that
    /// forwarding.
    ///
    /// [`harmonic_analysis`] (the verdict-dropping wrapper) must produce the
    /// BIT-IDENTICAL matrix and spectrum, because it is a thin delegate rather
    /// than a second route — which is also what keeps the CLI's `--freq` and
    /// the bit-parity snapshots unmoved by this entry point's existence.
    #[test]
    fn harmonic_analysis_report_carries_the_convergence_verdict() {
        let parameters = ParameterStore::from_path("data/parameters").expect("parameters");
        let calculator = GxtbCalculator::new(parameters);
        let molecule = water_molecule();
        let scf_options = GeneratedScfOptions::default();
        let options = HessianOptions::default();

        let capped = harmonic_analysis_report(
            &calculator,
            &molecule,
            &scf_options,
            &options,
            &ResponseSolverConfig {
                max_iterations: 1,
                ..ResponseSolverConfig::default()
            },
        )
        .expect("an unconverged-but-finite analysis is returned, not an error");
        assert!(!capped.converged(), "expected an unconverged report");
        assert!(
            matches!(capped.provenance(), Provenance::Unconverged { .. }),
            "{:?}",
            capped.provenance()
        );
        assert!(!capped.hessian.warnings.is_empty());
        assert!(capped.frequencies_cm.iter().all(|v| v.is_finite()));

        // NON-VACUITY: the same call at the production defaults converges, so
        // the assertions above cannot pass by always reporting `Unconverged`.
        let clean = harmonic_analysis_report(
            &calculator,
            &molecule,
            &scf_options,
            &options,
            &ResponseSolverConfig::default(),
        )
        .expect("production-default analysis");
        assert!(clean.converged());
        assert!(matches!(clean.provenance(), Provenance::Analytic));
        assert!(
            clean.hessian.warnings.is_empty(),
            "{:?}",
            clean.hessian.warnings
        );
        // ... and the capped spectrum really is a different one, so the flag is
        // reporting on something that moved.
        let moved = clean
            .frequencies_cm
            .iter()
            .zip(capped.frequencies_cm.iter())
            .any(|(a, b)| (a - b).abs() > 1.0);
        assert!(moved, "one CG iteration reproduced the converged spectrum");

        // The verdict-dropping wrapper is a thin delegate: bit-identical.
        let dropped = harmonic_analysis(&calculator, &molecule, &scf_options, &options)
            .expect("harmonic_analysis");
        for (a, b) in dropped
            .cartesian
            .data()
            .iter()
            .zip(clean.hessian.cartesian.data().iter())
        {
            assert_eq!(a.to_bits(), b.to_bits());
        }
        for (a, b) in dropped
            .frequencies_cm
            .iter()
            .zip(clean.frequencies_cm.iter())
        {
            assert_eq!(a.to_bits(), b.to_bits());
        }
    }

    /// Both spin cases at a VISIBLY fractional filling, and the fact that
    /// neither is the cold answer.
    ///
    /// The closed-shell metal goes through
    /// [`metallic::MolecularSmearedState`] and the open-shell one through
    /// [`metallic::UnrestrictedSmearedState`], which carries ONE chemical
    /// potential PER SPIN — the crate's unrestricted SCF fills each channel
    /// against its own electron count, so `N_α` and `N_β` are separately
    /// conserved and there are two constraints, not one shared reservoir.
    ///
    /// The non-vacuity leg is the point: "it ran" says nothing about which
    /// physics it ran, so each result is required to DIFFER from the
    /// integer-filling Hessian of the same molecule by more than the solver
    /// floor. Without that, an implementation that silently fell back to the
    /// aufbau filling — the exact defect this route was written to remove —
    /// would pass.
    ///
    /// # The permutational-symmetry leg
    ///
    /// [`HessianReport::antisymmetry`] is asserted HERE and not only on the
    /// integer path (`tests/edge_cases.rs`'s CO₂ gate), because the metallic
    /// branch is a DIFFERENT ASSEMBLY: it writes theory (17.16) —
    /// `Tr(F^{(a)}_frozen P^b) − Tr(S^{(a)} W^b)` with the full first
    /// derivatives, including the `δf` legs — while the integer branch writes
    /// the Scheme-A reorganisation `⟨R^a, U^b⟩ + metric`. `H_ab = H_ba` is an
    /// identity of neither assembly's arithmetic; it holds because both are
    /// the second derivative of one variational functional, and it therefore
    /// FAILS if a leg of (17.16) is asymmetrically wired — a `δf` term folded
    /// into the column but not the row, an `F^{(a)}` and `S^{(a)}` taken at
    /// different coordinates, a projector applied on one side only. The
    /// symmetrization in `relaxed_total` then hides every one of those, which
    /// is exactly why the pre-symmetrization number has to be carried out and
    /// checked rather than merely computed.
    #[test]
    fn a_smeared_analytic_hessian_runs_closed_and_open_shell() {
        let parameters = ParameterStore::from_path("data/parameters").expect("parameters");
        let calculator = GxtbCalculator::new(parameters);
        let smeared = |kelvin: f64| {
            let mut options = GeneratedScfOptions::default();
            // The SCF's own conversion, so this is the temperature the driver
            // fills at rather than a number that merely looks like one.
            options.scf.electronic_kt = Some(kelvin * crate::scf::KT_PER_KELVIN);
            options
        };

        let water = crate::molecule::Molecule::from_xyz_file(
            "data/water.xyz",
            crate::molecule::CoordinateUnit::Angstrom,
        )
        .expect("water geometry");
        let radical = crate::molecule::Molecule::with_charge_and_multiplicity(
            vec![
                Atom {
                    atomic_number: 8,
                    position: [0.0, 0.0, 0.0],
                },
                Atom {
                    atomic_number: 1,
                    position: [0.0, 0.0, 1.8],
                },
            ],
            0,
            2,
        )
        .expect("OH radical");

        for (label, molecule) in [("closed shell", &water), ("open shell", &radical)] {
            let hot = analytic_hessian_report(&calculator, molecule, &smeared(20000.0))
                .unwrap_or_else(|error| {
                    panic!("{label}: the metallic route refused a smeared filling: {error}")
                });
            assert!(
                hot.converged,
                "{label}: the metallic solve did not converge: {:?}",
                hot.warnings
            );
            let cold =
                analytic_hessian_report(&calculator, molecule, &GeneratedScfOptions::default())
                    .expect("integer Hessian");
            let mut spread = 0.0f64;
            for (a, b) in hot
                .cartesian
                .data()
                .iter()
                .zip(cold.cartesian.data().iter())
            {
                spread = spread.max((a - b).abs());
            }
            eprintln!("metallic DFPT {label}: |H(20000 K) − H(integer)| = {spread:.3e} Eh/bohr²");
            assert!(
                spread > 1.0e-4,
                "{label}: the 20000 K Hessian is within {spread:.3e} Eh/bohr² of the cold one, \
                 so this run did not exercise the occupation response at all"
            );

            // --- Permutational symmetry of the (17.16) assembly -------------
            // NON-VACUITY FIRST: `|H_ab − H_ba| ≤ tol` is satisfied by the
            // zero matrix, so the scale the bound is read against is asserted
            // before the bound is.
            let scale = hot
                .cartesian
                .data()
                .iter()
                .fold(0.0f64, |worst, value| worst.max(value.abs()));
            eprintln!(
                "metallic DFPT {label}: raw d²A/dR² antisymmetry {:.3e} Eh/bohr² against |H|_max \
                 {scale:.3e} Eh/bohr² (relative {:.3e})",
                hot.antisymmetry,
                hot.antisymmetry / scale
            );
            assert!(
                scale > 1.0e-2,
                "{label}: |H|_max is {scale:.3e} Eh/bohr², too small for an antisymmetry bound \
                 to mean anything"
            );
            // The bound is RELATIVE to the matrix scale because that is what
            // the defects it hunts are proportional to: an asymmetrically
            // wired leg of (17.16) contributes a fraction of its own term,
            // not an absolute number. Its FLOOR is the solver, not round-off:
            // the closed-shell fixture measures 5.858e-10 relative (4.877e-10
            // Eh/bohr² against |H|_max 8.324e-1), which is
            // `ResponseSolverConfig::tolerance = 1e-10` — the CG's relative
            // residual — propagating into the assembly at its own order, six
            // decades above the ~1e-16 a round-off argument would give. (The
            // open-shell OH leg measures 1.380e-14, i.e. round-off: a
            // diatomic is symmetric enough that the defect has nowhere to
            // show, which is why `tests/electronic_temperature.rs` runs the
            // open-shell leg on Li₃ instead.) Its CEILING is the smallest
            // structural defect: dropping the `δf` leg moves the Hessian by
            // `spread`, which the assert above holds at >1e-4 Eh/bohr²
            // (>1e-4 relative here). 1e-8 sits between them with 17x of
            // margin below and four decades above. The same bound is carried
            // by `tests/electronic_temperature.rs`, which adds the FD engine
            // as its non-vacuity contrast.
            assert!(
                hot.antisymmetry <= 1.0e-8 * scale,
                "{label}: the raw metallic Hessian is not symmetric before the symmetrization: \
                 max |H_ab − H_ba| = {:.3e} Eh/bohr² against |H|_max {scale:.3e}. d²A/dR² of the \
                 Mermin free energy IS symmetric, so a defect here is an asymmetrically wired \
                 leg of the theory (17.16) assembly that `Matrix::symmetrize` would otherwise \
                 have averaged away",
                hot.antisymmetry
            );
        }
    }
}
