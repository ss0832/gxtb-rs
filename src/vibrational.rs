// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Vibrational spectroscopy: harmonic normal modes with IR intensities and
//! Raman activities.
//!
//! - **Normal modes**: mass-weighted diagonalization of the Cartesian Hessian
//!   (analytic or numerical engine, [`crate::hessian`]) with the RIGID-BODY
//!   SUBSPACE PROJECTED OUT first ([`crate::hessian::rigid_body`]). The
//!   translations and rotations — translations only for a periodic cell, five
//!   directions for a linear molecule, three for an atom — are exact zeros by
//!   construction, so nothing here ever decides "this is a translation"
//!   by testing whether a frequency is small. Every remaining mode is a
//!   genuine vibration and is REPORTED, imaginary ones included
//!   ([`VibrationalMode::rigid_body`] is the flag to filter on; counting the
//!   first six is the bug this replaces).
//! - **APT** (atomic polar tensor) `dμ/dR` (3N × 3, atomic units `e`):
//!   uses the analytic geometry-response route when its applicability
//!   checks pass, reusing Hessian response columns when available. Other
//!   supported references use `−d(gradient)/dF` from six field-displaced
//!   analytic gradients. The result records the selected route and solver
//!   warnings. Raw tensor derivatives include rigid rotations; projected
//!   rigid-body modes receive zero harmonic IR/Raman intensity.
//! - **`dα/dR`** (3N × 3 × 3, atomic units `bohr²`): FULLY ANALYTIC on the
//!   zero-field non-NN path ([`crate::response::raman`]) — closed shell,
//!   gas phase or ALPB: the Hellmann–Feynman `2n+1` route, 9 response solves
//!   for any atom count; open shell, gas phase: the symmetric `2n+1` route
//!   on the per-spin legs, `3N + 3` solves; otherwise central geometry
//!   differences of the ANALYTIC CPHF/UCPHF static polarizability
//!   (2·3N displaced SCF+CPHF runs, in parallel), with the reason printed.
//!
//! Per mode `k` (mass-weighted eigenvector `l_k`, masses in amu):
//!
//! ```text
//!   ∂μ/∂Q_k  = Σ_i (∂μ/∂R_i) l_ik / √m_i            [e / √amu]
//!   A_k      = 974.8802 · |∂μ/∂Q_k|²                 [km/mol]
//!   ∂α/∂Q_k  = Σ_i (∂α/∂R_i) l_ik / √m_i            [bohr² / √amu]
//!   a'       = Tr(∂α/∂Q_k)/3
//!   γ'²      = ½[(αxx−αyy)² + (αyy−αzz)² + (αzz−αxx)²] + 3[αxy²+αyz²+αzx²]
//!   S_k      = (45 a'² + 7 γ'²) · bohr⁴→Å⁴           [Å⁴/amu]
//!   ρ_k      = 3γ'² / (45 a'² + 4 γ'²)               (depolarization ratio)
//! ```
//!
//! The IR conversion constant 974.8802 km/mol per (e·amu^(−1/2))² is the
//! standard `N_A π / (3 c²)` factor (equivalently 42.2561 km/mol per
//! (D Å⁻¹ amu^(−1/2))² with 1 e = 4.8032046 D/Å).

use crate::calculator::GxtbCalculator;
use crate::error::{GxtbError, Result};
use crate::hessian::rigid_body::{RigidBodyProjection, RigidBodyTreatment, harmonic_modes};
use crate::hessian::{HessianMethod, HessianOptions, HessianReport, atomic_mass};
use crate::integrals::GeneratedScfOptions;
use crate::matrix::Matrix;
use crate::molecule::Molecule;
use crate::response::perturbation::Provenance;
use crate::response::ResponseSolverConfig;

/// km/mol per (e·amu^(−1/2))².
pub const IR_INTENSITY_KM_MOL: f64 = 974.8802;
/// bohr⁴ → Å⁴ (Raman activity unit conversion).
const BOHR4_TO_ANG4: f64 = {
    let bohr = 1.0 / crate::molecule::BOHR_PER_ANGSTROM;
    bohr * bohr * bohr * bohr
};

/// What to compute on top of the harmonic analysis.
#[derive(Clone, Debug)]
pub struct VibrationalOptions {
    /// Compute the APT `dμ/dR` and per-mode IR intensities.
    pub ir: bool,
    /// Compute `dα/dR` and per-mode Raman activities (3 CPHF solves per
    /// displaced geometry on top of the SCF).
    pub raman: bool,
    /// Geometry displacement (bohr) for the finite-difference Raman fallback.
    pub step_bohr: f64,
    /// Central-difference FIELD step (atomic units) for the APT
    /// (`dμ/dR = −d(gradient)/dF`).
    pub field_step: f64,
    /// Optional atom-specific isotope masses (amu) for the normal modes and spectroscopic contractions.
    pub masses_amu: Option<Vec<f64>>,
    /// Hessian engine (analytic by default; numerical = FD of the gradient).
    pub hessian: HessianOptions,
    /// Take `dα/dR` from the response with diffuse functions
    /// ([`crate::response::diffuse`]) instead of the g-xTB response. The
    /// solver of the analysis replaces the one of these options.
    pub diffuse: Option<crate::response::diffuse::DiffuseOptions>,
}

impl Default for VibrationalOptions {
    fn default() -> Self {
        Self {
            ir: true,
            raman: false,
            step_bohr: 5.0e-3,
            field_step: 2.0e-3,
            hessian: HessianOptions::default(),
            masses_amu: None,
            diffuse: None,
        }
    }
}

/// One harmonic mode, in ascending frequency order in
/// [`VibrationalAnalysis::modes`].
///
/// Whether a mode is a rigid-body one is the [`VibrationalMode::rigid_body`]
/// FLAG, set by the Eckart projection — never its position in the list and
/// never its frequency. An imaginary vibration sorts below the rigid-body
/// zeros and a soft vibration can sort above or below them; both are still
/// vibrations, and both are reported.
#[derive(Clone, Debug)]
pub struct VibrationalMode {
    /// Harmonic frequency, cm⁻¹ (negative = imaginary).
    pub frequency_cm: f64,
    /// `true` for a rigid translation/rotation of the projected subspace,
    /// where `frequency_cm` is exactly `0.0` by construction.
    ///
    /// Always `false` on the diagnostic unprojected route
    /// ([`vibrational_analysis_with_hessian_treated`] with
    /// [`RigidBodyTreatment::Keep`]), which makes no such claim.
    pub rigid_body: bool,
    /// Mass-weighted orthonormal eigenvector, per atom (dimensionless).
    pub displacement: Vec<[f64; 3]>,
    /// IR intensity, km/mol (None unless `ir` was requested).
    /// Projected rigid-body modes have zero vibrational intensity.
    pub ir_intensity_km_mol: Option<f64>,
    /// Raman activity, Å⁴/amu (None unless `raman` was requested).
    /// Projected rigid-body modes have zero vibrational activity.
    pub raman_activity_a4_amu: Option<f64>,
    /// Raman depolarization ratio ρ (0 … 0.75).
    pub raman_depolarization: Option<f64>,
}

/// Harmonic analysis + spectroscopic derivative tensors (all atomic units
/// except the stated spectroscopic conventions).
#[derive(Clone, Debug)]
pub struct VibrationalAnalysis {
    /// All 3N modes, ascending frequency. The rigid-body ones carry
    /// [`VibrationalMode::rigid_body`]; do not re-derive them from position
    /// or magnitude.
    pub modes: Vec<VibrationalMode>,
    /// What the Eckart projection removed and how well — the rank decision
    /// with its singular-value gap, `‖P H P‖` split into its translational
    /// (pure numerical error) and rotational (mostly gradient) blocks, the
    /// COUPLING block `‖(1−P) H P‖` that bounds how far the projection can
    /// move a genuine frequency
    /// ([`RigidBodyProjection::vibrational_coupling_frobenius`]), the measured
    /// annihilation residual, and the translational sum rule of the Cartesian
    /// Hessian. Reported on BOTH the projected and unprojected routes, because
    /// the projected-away norm is only interpretable against the spectrum it
    /// came out of.
    pub rigid_body: RigidBodyProjection,
    /// APT `dμ/dR`: row = Cartesian coordinate (atom-major x,y,z), column =
    /// dipole component; atomic units (e). None unless `ir`.
    pub apt: Option<Vec<[f64; 3]>>,
    /// Derivative provenance of the atomic polar tensor.
    pub apt_provenance: Option<Provenance>,
    /// `dα/dR`: entry per Cartesian coordinate, each a 3×3 tensor in bohr².
    /// None unless `raman`.
    pub dalpha_dr: Option<Vec<[[f64; 3]; 3]>>,
    /// Derivative provenance of the Cartesian polarizability gradient.
    pub dalpha_dr_provenance: Option<Provenance>,
    /// The Cartesian Hessian the modes came from (Eh/bohr²).
    pub hessian: Matrix,
    /// `max |H_ab − H_ba|` before mode construction. A HessianReport supplies
    /// the engine's value before symmetrization; a bare matrix supplies its
    /// current asymmetry, which cannot recover any earlier symmetrization.
    pub hessian_antisymmetry: Option<f64>,
    /// Whether EVERY response solve behind these tensors converged (design §2.2
    /// convergence-reporting policy). `false` means the numbers are still
    /// returned — the policy forbids a silent wrong answer, not a flagged
    /// one — and `warnings` says which solve and with what residual.
    pub converged: bool,
    /// Largest relative residual of the underlying response solves.
    pub max_residual: f64,
    /// The diagnostic lines this analysis produced, in order: the
    /// `WARNING [cpscf]` lines of every response solve behind the Hessian,
    /// the APT and `dα/dR`, plus the notice naming the reason whenever a
    /// tensor fell back to its geometry- or field-difference route. Callers
    /// on every surface must surface these (design §11c); they are also
    /// printed to stdout as they happen.
    pub warnings: Vec<String>,
}

/// Run the harmonic + IR/Raman analysis: one Hessian (engine per
/// `options.hessian.method`), plus the spectroscopic derivative tensors.
///
/// Both tensors are analytic on the closed-shell zero-field non-NN path —
/// the APT through `response::apt` and `dα/dR` through `response::raman`
/// (the 2n+1 assembly: nine response solves, NO displaced polarizabilities) — and
/// fall back to displaced evaluations (`2·3N` each, in parallel, sharing one
/// SCF per displaced geometry) only where the analytic route is refused,
/// always with the reason emitted. The result carries `converged` and
/// `warnings` for every solve behind it.
pub fn vibrational_analysis(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    scf_options: &GeneratedScfOptions,
    options: &VibrationalOptions,
) -> Result<VibrationalAnalysis> {
    vibrational_analysis_with_solver(
        calculator,
        molecule,
        scf_options,
        options,
        &ResponseSolverConfig::default(),
    )
}

/// Refuse a diffuse response that nothing would use or that does not cover the
/// molecule.
fn require_diffuse_response(
    molecule: &Molecule,
    scf_options: &GeneratedScfOptions,
    options: &VibrationalOptions,
) -> Result<()> {
    let Some(diffuse) = &options.diffuse else {
        return Ok(());
    };
    if !options.raman {
        return Err(GxtbError::InvalidInput(
            "the response with diffuse functions changes the Raman activities only; request them"
                .to_string(),
        ));
    }
    crate::response::diffuse::derivative_applies(molecule, scf_options, &diffuse.parameters)
}

/// Compute the Hessian, IR and Raman response with one set of solver controls.
pub fn vibrational_analysis_with_solver(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    scf_options: &GeneratedScfOptions,
    options: &VibrationalOptions,
    solver: &ResponseSolverConfig,
) -> Result<VibrationalAnalysis> {
    solver.validate()?;
    // Before the Hessian, which takes most of the time.
    require_diffuse_response(molecule, scf_options, options)?;
    if let Some(masses) = options.masses_amu.as_deref() {
        let _ = crate::hessian::rigid_body::nuclear_masses(molecule, Some(masses))?;
    }
    if !(options.step_bohr.is_finite() && options.step_bohr > 0.0) {
        return Err(GxtbError::InvalidInput(format!(
            "vibrational displacement step must be positive and finite, got {}",
            options.step_bohr
        )));
    }
    // IR/Raman here need the molecular dipole and polarizability, both of which
    // are built on the position operator and are ill-defined under PBC. The
    // periodic Raman activities are a different object — `∂α^cell/∂u` on a
    // BvK `k` grid projected on the Γ modes of the folded supercell Hessian
    // (periodic Raman) — with a replication this entry has no field for, so a
    // cell is pointed there rather than silently sampled at Γ.
    if options.ir || options.raman {
        require_molecular_intensities(molecule)?;
    }
    // The Hessian's design §2.2 verdict comes from its typed report --
    // `HessianReport::converged` / `::warnings` / `::provenance` -- RETURNED
    // by the engine, not recovered by grepping the warning sink for
    // "[cpscf]" after the fact. The analytic engine's `report.emit()` (inside
    // `relaxed_total::relaxed_density_hessian_fd_fr[_unrestricted]`) already
    // prints each line exactly once at assembly time, so no capture/re-emit
    // dance is needed here to keep stdout unchanged; the numerical engine's
    // report does the same for its own (SCF, not CPSCF) warning lines.
    //
    // design §12 (response caching and streaming (ii)): the ANALYTIC engine hands back the `U^{(R)}` cache its
    // CPHF loop filled, and it is threaded straight into the APT below, so an
    // `--ir` run solves each geometry-response column ONCE instead of twice
    // (`3N` solves saved: measured 9 → 0 on water and 63 → 0 on a 21-atom
    // molecule, `response::apt`'s
    // `the_shared_cache_removes_the_apt_solves_of_an_ir_run`). The numerical
    // engine has no such columns and leaves the cache `None`.
    let mut cache = None;
    let report = match options.hessian.method {
        HessianMethod::Analytic => crate::hessian::analytic_hessian_report_with_solver_caching(
            calculator,
            molecule,
            scf_options,
            solver,
            Some(&mut cache),
        )?,
        HessianMethod::Numerical => crate::hessian::numerical_hessian_report(
            calculator,
            molecule,
            scf_options,
            &options.hessian,
        )?,
    };
    vibrational_analysis_from_hessian_report_with_cache(
        calculator,
        molecule,
        scf_options,
        options,
        report,
        cache.as_mut(),
        solver,
    )
}

/// [`vibrational_analysis`] with an already-computed
/// [`crate::hessian::HessianReport`] instead of recomputing it from
/// `options.hessian.method` -- the seam that merges the Hessian's design §2.2
/// verdict into the analysis without recomputing the Hessian (useful to a
/// caller, like the CLI, that already has a report -- e.g. from
/// `--hessian-save` -- and wants `--ir`/`--raman` to carry its verdict
/// forward instead of dropping it the way `vibrational_analysis_with_hessian`
/// necessarily does with a bare `Matrix`). [`vibrational_analysis`] calls this
/// directly; it is also the seam the convergence-propagation test drives with
/// a report built from a REAL artificially-capped CPHF solve
/// ([`crate::hessian::analytic_hessian_report`]'s test-only
/// `analytic_hessian_report_with_solver` sibling), rather than a hand-built
/// report standing in for one.
pub fn vibrational_analysis_from_hessian_report(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    scf_options: &GeneratedScfOptions,
    options: &VibrationalOptions,
    report: HessianReport,
) -> Result<VibrationalAnalysis> {
    vibrational_analysis_from_hessian_report_with_cache(
        calculator,
        molecule,
        scf_options,
        options,
        report,
        None,
        &ResponseSolverConfig::default(),
    )
}

/// [`vibrational_analysis_from_hessian_report`] carrying the shared `U^{(R)}`
/// cache of design §12 (response caching and streaming (ii)) from the Hessian engine into the APT.
///
/// Kept separate from the public entry above because that one is called by
/// the CLI and the Python bindings with a bare report and no cache; this is
/// the seam [`vibrational_analysis`] uses when it produced both itself.
pub(crate) fn vibrational_analysis_from_hessian_report_with_cache(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    scf_options: &GeneratedScfOptions,
    options: &VibrationalOptions,
    report: HessianReport,
    cache: Option<&mut crate::response::geometry_density::GeometryResponseCache>,
    solver: &ResponseSolverConfig,
) -> Result<VibrationalAnalysis> {
    let mut analysis = vibrational_analysis_with_hessian_treated_with_cache(
        calculator,
        molecule,
        scf_options,
        options,
        report.cartesian,
        RigidBodyTreatment::Project,
        cache,
        solver,
    )?;
    // The measured antisymmetry, carried from the report the engine returned.
    // This is the only entry point that HAS one, which is why the field is an
    // Option rather than a number defaulted to zero.
    analysis.hessian_antisymmetry = Some(report.antisymmetry);
    let mut warnings = report.warnings;
    warnings.append(&mut analysis.warnings);
    // The Hessian's OWN typed verdict -- not a "[cpscf]" grep over the merged
    // lines, which is exactly the recovery-by-string-match design §2.2 forbids
    // (`HessianReport` exists so this crate never has to do that again for
    // the Hessian specifically).
    analysis.converged &= report.converged;
    analysis.max_residual = worst_residual(analysis.max_residual, report.max_cg_residual);
    analysis.warnings = warnings;
    Ok(analysis)
}

/// [`vibrational_analysis`] with a caller-supplied Cartesian Hessian
/// (Eh/bohr²) — avoids recomputing it when one is already available.
///
/// The rigid-body subspace is PROJECTED OUT; see
/// [`vibrational_analysis_with_hessian_treated`] for the unprojected
/// diagnostic route.
pub fn vibrational_analysis_with_hessian(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    scf_options: &GeneratedScfOptions,
    options: &VibrationalOptions,
    hessian: Matrix,
) -> Result<VibrationalAnalysis> {
    vibrational_analysis_with_hessian_treated(
        calculator,
        molecule,
        scf_options,
        options,
        hessian,
        RigidBodyTreatment::Project,
    )
}

/// [`vibrational_analysis_with_hessian`] with an explicit rigid-body
/// treatment.
///
/// [`RigidBodyTreatment::Keep`] returns the UNPROJECTED spectrum. It is a
/// diagnostic, not an alternative production route: it is the only thing
/// [`RigidBodyProjection::projected_frobenius`] can be read against, and the
/// modes it returns carry `rigid_body: false` throughout because that route
/// genuinely cannot tell which is which. The IR/Raman intensities are
/// contracted from whichever eigenvectors this produced, so they always
/// follow the mode set rather than a separately-derived one.
///
/// This is a separate entry rather than a field on [`VibrationalOptions`]:
/// that struct is built with an exhaustive literal by the Python bindings
/// (`src/python.rs`), which this change's file ownership does not cover, so
/// adding a field there would break them.
pub fn vibrational_analysis_with_hessian_treated(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    scf_options: &GeneratedScfOptions,
    options: &VibrationalOptions,
    hessian: Matrix,
    treatment: RigidBodyTreatment,
) -> Result<VibrationalAnalysis> {
    vibrational_analysis_with_hessian_treated_with_cache(
        calculator,
        molecule,
        scf_options,
        options,
        hessian,
        treatment,
        None,
        &ResponseSolverConfig::default(),
    )
}

/// [`vibrational_analysis_with_hessian_treated`] with the shared `U^{(R)}`
/// cache of design §12 (response caching and streaming (ii)). `cache = None` is the historical behaviour
/// (the APT solves its own `3N` columns).
#[allow(clippy::too_many_arguments)]
pub(crate) fn vibrational_analysis_with_hessian_treated_with_cache(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    scf_options: &GeneratedScfOptions,
    options: &VibrationalOptions,
    hessian: Matrix,
    treatment: RigidBodyTreatment,
    mut cache: Option<&mut crate::response::geometry_density::GeometryResponseCache>,
    solver: &ResponseSolverConfig,
) -> Result<VibrationalAnalysis> {
    require_diffuse_response(molecule, scf_options, options)?;
    let masses =
        crate::hessian::rigid_body::nuclear_masses(molecule, options.masses_amu.as_deref())?;
    let nat = molecule.len();
    let n = 3 * nat;
    if hessian.nrows() != n || hessian.ncols() != n {
        return Err(GxtbError::DimensionMismatch {
            context: "vibrational analysis Hessian".to_string(),
            expected: format!("{n}x{n}"),
            actual: format!("{}x{}", hessian.nrows(), hessian.ncols()),
        });
    }

    // The molecular APT uses the same relaxed density columns as the
    // Hessian, including the coupled spin response and the finite-field
    // Fock geometry derivative in the biased reference.
    let mut warnings: Vec<String> = Vec::new();
    let mut input_antisymmetry = 0.0f64;
    for row in 0..n {
        for col in 0..n {
            if !hessian[(row, col)].is_finite() {
                return Err(GxtbError::InvalidInput(
                    "vibrational Hessian contains a non-finite entry".into(),
                ));
            }
            input_antisymmetry =
                input_antisymmetry.max((hessian[(row, col)] - hessian[(col, row)]).abs());
        }
    }
    if input_antisymmetry > 1.0e-7 {
        let warning = format!(
            "WARNING [vibrations] input Hessian antisymmetry {input_antisymmetry:.3e} Eh/bohr^2; modes use the symmetric part"
        );
        crate::diagnostics::warning_sink::emit(&warning);
        warnings.push(warning);
    }
    // Declared here (not after the APT block) so the APT branch below can
    // fold its own verdict in at the point it is known, rather than through a
    // blanket "[cpscf]" grep over every warning collected by this function.
    let mut converged = true;
    let mut max_residual = 0.0;
    let (apt, apt_provenance) = if options.ir {
        if crate::response::apt::analytic_apt_applies(molecule, scf_options).is_ok() {
            // Track reuse separately from the solver's typed acceptance verdict.
            let before = cache
                .as_deref()
                .map(|entry| (entry.solved(), entry.reused()));
            let (apt, lines) = crate::diagnostics::warning_sink::capture(|| {
                crate::response::apt::analytic_apt_report(
                    calculator,
                    molecule,
                    scf_options,
                    cache.as_deref_mut(),
                    solver,
                )
            });
            match (before, cache.as_deref()) {
                (Some((solved_before, reused_before)), Some(entry)) => {
                    crate::diagnostics::warning_sink::emit(&format!(
                        "ir: APT U^(R) columns — {} reused from the Hessian's cache, {} solved \
                         here (design §12 (response caching and streaming (ii)); {} columns are in the cache)",
                        entry.reused() - reused_before,
                        entry.solved() - solved_before,
                        entry.cached_coordinates().len()
                    ));
                }
                _ => {
                    crate::diagnostics::warning_sink::emit(
                        "ir: APT had NO U^(R) cache to read, so it solved all 3N columns here. \
                         Three things leave it empty and they are not the same: a NUMERICAL \
                         Hessian solves no CPHF column to cache, the analytic Hessian's \
                         METALLIC branch fills nothing, and a cache bound to another state or \
                         solver configuration is REFUSED rather than reused. design §12 \
                         Response caching and streaming(ii)'s 6N -> 3N reduction does not apply to this run",
                    );
                }
            }
            for line in &lines {
                crate::diagnostics::warning_sink::emit(line);
            }
            let (apt, report) = apt?;
            let provenance = report.provenance();
            converged &= report.converged;
            max_residual = worst_residual(max_residual, report.max_residual);
            warnings.extend(lines);
            for warning in report.warnings {
                if !warnings.contains(&warning) {
                    warnings.push(warning);
                }
            }
            (Some(apt), Some(provenance))
        } else {
            crate::diagnostics::warning_sink::emit(
                "ir: APT via field differences because the analytic density-response route does not cover this model",
            );
            warnings.push(
                "ir: APT via field differences because the analytic density-response route does not cover this model"
                    .into(),
            );
            let apt =
                apt_from_field_gradients(calculator, molecule, scf_options, options.field_step)?;
            (
                Some(apt),
                Some(Provenance::FiniteDifference {
                    step: options.field_step,
                }),
            )
        }
    } else {
        (None, None)
    };
    // The analytic routes carry the static field in both the reference
    // and the mixed Fock geometry term. The thermal route uses the
    // isothermal field derivatives of the free energy.
    let (dalpha_dr, dalpha_dr_provenance) = if let (true, Some(diffuse)) =
        (options.raman, &options.diffuse)
    {
        let mut diffuse = diffuse.clone();
        diffuse.solver = *solver;
        let raman = crate::response::diffuse::diffuse_raman(
            calculator,
            molecule,
            scf_options,
            &diffuse,
        )?;
        max_residual = worst_residual(max_residual, raman.max_residual);
        converged &= raman.converged;
        let provenance = raman.provenance();
        (Some(raman.dalpha_dr), Some(provenance))
    } else if options.raman {
        match crate::response::raman::analytic_raman_applies(molecule, scf_options) {
            Ok(()) => {
                // The analytic route reports its own convergence, so take the
                // whole `RamanDerivatives` rather than one field of it: the
                // policy is that a caller must be able to see that
                // a tensor came out of a solve that did not converge.
                let raman = crate::response::raman::analytic_raman_tensor_with_options(
                    calculator,
                    molecule,
                    scf_options,
                    &crate::response::raman::RamanOptions {
                        solver: *solver,
                        ..Default::default()
                    },
                )?;
                max_residual = worst_residual(max_residual, raman.max_cg_residual);
                converged &= raman.converged;
                warnings.extend(raman.warnings.iter().cloned());
                (Some(raman.dalpha_dr), Some(raman.provenance))
            }
            Err(reason) => {
                // The sink, not `println!`: library code emits diagnostics
                // where every surface can collect them (design §11c). The line
                // text is unchanged, so stdout is byte-identical.
                let line = format!("raman: dα/dR via geometry differences ({reason})");
                crate::diagnostics::warning_sink::emit(&line);
                warnings.push(line);
                // The fallback is 2·3N CPHF solves; take their verdict with the
                // tensor rather than the tensor alone (design §2.2, compliance
                // a review finding). Their warning lines cannot be captured from
                // here — they are emitted on rayon workers and the sink's
                // capture is thread-local — so the report carries them.
                let fallback = displaced_polarizabilities_with_solver(
                    calculator,
                    molecule,
                    scf_options,
                    options.step_bohr,
                    solver,
                )?;
                max_residual = worst_residual(max_residual, fallback.max_cg_residual);
                converged &= fallback.converged;
                warnings.extend(fallback.warnings.iter().cloned());
                (
                    Some(fallback.dalpha_dr),
                    Some(Provenance::FiniteDifference {
                        step: options.step_bohr,
                    }),
                )
            }
        }
    } else {
        (None, None)
    };

    // Normal modes and intensities share the same projected eigenvectors.
    // A fixed electric field leaves only axial rotations as a symmetry.
    let harmonic = crate::hessian::harmonic_modes_in_electric_field(
        &hessian,
        molecule,
        treatment,
        Some(&masses),
        scf_options.electric_field,
    )?;
    // design §2.2: the projection's diagnostics are RETURNED, and its warnings
    // are merged into this analysis's list (they flag the HESSIAN's quality,
    // never a solver, so they deliberately do NOT touch `converged`).
    for line in &harmonic.warnings {
        crate::diagnostics::warning_sink::emit(line);
    }
    warnings.extend(harmonic.warnings.iter().cloned());

    let modes = modes_with_intensities(&harmonic, &masses, apt.as_deref(), dalpha_dr.as_deref());

    // `converged` is already the conjunction of every typed verdict behind
    // these tensors (APT's own capture-scoped check above; `raman.converged`
    // / `fallback.converged`, both real returned fields) -- no blanket
    // "[cpscf]" grep over `warnings` follows here anymore (design §2.2 is about
    // not dropping a typed verdict, not about recovering one by string
    // match).
    Ok(VibrationalAnalysis {
        modes,
        rigid_body: harmonic.projection,
        apt,
        apt_provenance,
        dalpha_dr,
        dalpha_dr_provenance,
        hessian,
        hessian_antisymmetry: Some(input_antisymmetry),
        max_residual,
        converged,
        warnings,
    })
}

/// Cartesian property derivatives of a surface whose response has a route of
/// its own, for [`vibrational_analysis_from_tensors`].
#[derive(Clone, Debug, Default)]
pub struct PropertyDerivatives {
    /// `dμ/dR` per Cartesian coordinate (e), with its provenance.
    pub dipole: Option<(Vec<[f64; 3]>, Provenance)>,
    /// `dα/dR` per Cartesian coordinate (bohr²), with its provenance.
    pub polarizability: Option<(Vec<[[f64; 3]; 3]>, Provenance)>,
    /// Whether every solve behind them converged.
    pub converged: bool,
    /// Largest relative residual of those solves.
    pub max_residual: f64,
    /// Their warnings.
    pub warnings: Vec<String>,
}

/// The harmonic analysis of a field-free molecule from a Hessian and property
/// derivatives the caller already has.
///
/// # Errors
/// A cell, mis-shaped tensors, or a failed diagonalization.
pub fn vibrational_analysis_from_tensors(
    molecule: &Molecule,
    report: HessianReport,
    properties: PropertyDerivatives,
    masses_amu: Option<&[f64]>,
) -> Result<VibrationalAnalysis> {
    require_molecular_intensities(molecule)?;
    let n = 3 * molecule.len();
    let shaped = |length: Option<usize>| length.is_none_or(|length| length == n);
    if report.cartesian.nrows() != n
        || report.cartesian.ncols() != n
        || !shaped(properties.dipole.as_ref().map(|d| d.0.len()))
        || !shaped(properties.polarizability.as_ref().map(|d| d.0.len()))
    {
        return Err(GxtbError::DimensionMismatch {
            context: "vibrational analysis from tensors".to_string(),
            expected: format!("{n} coordinates"),
            actual: format!(
                "{}x{} Hessian",
                report.cartesian.nrows(),
                report.cartesian.ncols()
            ),
        });
    }
    let masses = crate::hessian::rigid_body::nuclear_masses(molecule, masses_amu)?;
    let harmonic = crate::hessian::harmonic_modes_in_electric_field(
        &report.cartesian,
        molecule,
        RigidBodyTreatment::Project,
        Some(&masses),
        None,
    )?;
    let (apt, apt_provenance) = properties.dipole.unzip();
    let (dalpha_dr, dalpha_dr_provenance) = properties.polarizability.unzip();
    let modes = modes_with_intensities(&harmonic, &masses, apt.as_deref(), dalpha_dr.as_deref());
    let mut warnings = report.warnings;
    warnings.extend(properties.warnings);
    for line in &harmonic.warnings {
        crate::diagnostics::warning_sink::emit(line);
    }
    warnings.extend(harmonic.warnings);
    Ok(VibrationalAnalysis {
        modes,
        rigid_body: harmonic.projection,
        apt,
        apt_provenance,
        dalpha_dr,
        dalpha_dr_provenance,
        hessian: report.cartesian,
        hessian_antisymmetry: Some(report.antisymmetry),
        converged: report.converged && properties.converged,
        max_residual: worst_residual(report.max_cg_residual, properties.max_residual),
        warnings,
    })
}

/// The projected normal modes of an analytic molecular Hessian and, from the
/// atomic polar tensor `dμ/dR` of the same reference, their IR intensities:
/// the harmonic analysis of a surface whose Hessian has a solver of its own
/// (ROKS, noncollinear GKS). The symmetric part of `hessian` is used;
/// `masses_amu` replaces the standard atomic weights.
///
/// # Errors
/// A cell, mis-shaped tensors, or a failed diagonalization.
pub fn harmonic_modes_with_polar_tensor(
    molecule: &Molecule,
    hessian: &Matrix,
    polar_tensor: &[[f64; 3]],
    electric_field: Option<[f64; 3]>,
    masses_amu: Option<&[f64]>,
) -> Result<Vec<VibrationalMode>> {
    require_molecular_intensities(molecule)?;
    let n = 3 * molecule.len();
    if hessian.nrows() != n || hessian.ncols() != n || polar_tensor.len() != n {
        return Err(GxtbError::DimensionMismatch {
            context: "harmonic analysis from a Hessian and a polar tensor".to_string(),
            expected: format!("{n} coordinates"),
            actual: format!(
                "{}x{} Hessian, {} polar-tensor rows",
                hessian.nrows(),
                hessian.ncols(),
                polar_tensor.len()
            ),
        });
    }
    let masses = crate::hessian::rigid_body::nuclear_masses(molecule, masses_amu)?;
    let mut symmetric = hessian.clone();
    symmetric.symmetrize();
    let harmonic = crate::hessian::harmonic_modes_in_electric_field(
        &symmetric,
        molecule,
        crate::hessian::RigidBodyTreatment::Project,
        Some(&masses),
        electric_field,
    )?;
    for line in &harmonic.warnings {
        crate::diagnostics::warning_sink::emit(line);
    }
    Ok(modes_with_intensities(
        &harmonic,
        &masses,
        Some(polar_tensor),
        None,
    ))
}

/// Contract Cartesian property derivatives with the mass-weighted modes.
fn modes_with_intensities(
    harmonic: &crate::hessian::HarmonicModes,
    masses: &[f64],
    apt: Option<&[[f64; 3]]>,
    polarizability_derivatives: Option<&[[[f64; 3]; 3]]>,
) -> Vec<VibrationalMode> {
    let nat = masses.len();
    let n = 3 * nat;
    let mut inverse_sqrt_mass = Vec::with_capacity(n);
    for &mass in masses {
        for _ in 0..3 {
            inverse_sqrt_mass.push(1.0 / mass.sqrt());
        }
    }
    let mut modes = Vec::with_capacity(n);
    for index in 0..harmonic.frequencies_cm.len() {
        let frequency_cm = harmonic.frequencies_cm[index];
        let vector = &harmonic.eigenvectors[index];
        // Mode contraction weights l_ik / sqrt(m_i).
        let mut displacement = vec![[0.0; 3]; nat];
        let mut ir = None;
        let mut raman_activity = None;
        let mut raman_depol = None;
        let mut mu_q = [0.0; 3];
        let mut alpha_q = [[0.0; 3]; 3];
        for i in 0..n {
            let l = vector[i];
            displacement[i / 3][i % 3] = l;
            // Rigid rotations change laboratory-frame tensor components but
            // are not harmonic vibrational transitions. Keep the raw tensor
            // derivatives and suppress only their spectroscopic contraction.
            let weight = if harmonic.rigid_body[index] {
                0.0
            } else {
                l * inverse_sqrt_mass[i]
            };
            if let Some(apt) = apt {
                for axis in 0..3 {
                    mu_q[axis] += apt[i][axis] * weight;
                }
            }
            if let Some(dalpha) = polarizability_derivatives {
                for row in 0..3 {
                    for col in 0..3 {
                        alpha_q[row][col] += dalpha[i][row][col] * weight;
                    }
                }
            }
        }
        if apt.is_some() {
            let norm2 = mu_q[0] * mu_q[0] + mu_q[1] * mu_q[1] + mu_q[2] * mu_q[2];
            ir = Some(IR_INTENSITY_KM_MOL * norm2);
        }
        if polarizability_derivatives.is_some() {
            let (activity, depolarization) = raman_activity_of(&alpha_q);
            raman_activity = Some(activity);
            raman_depol = Some(depolarization);
        }
        modes.push(VibrationalMode {
            frequency_cm,
            rigid_body: harmonic.rigid_body[index],
            displacement,
            ir_intensity_km_mol: ir,
            raman_activity_a4_amu: raman_activity,
            raman_depolarization: raman_depol,
        });
    }
    modes
}

fn avg_offdiag(tensor: &[[f64; 3]; 3], row: usize, col: usize) -> f64 {
    0.5 * (tensor[row][col] + tensor[col][row])
}

fn require_molecular_intensities(molecule: &Molecule) -> Result<()> {
    if molecule.cell().is_some() {
        return Err(GxtbError::InvalidInput(
            "IR/Raman analysis is molecular-only: intensities need the molecular \
             dipole / polarizability, which are ill-defined under PBC. The periodic \
             Raman activities are dfpt::field_raman::periodic_raman_report (the \
             d/dk tensor dalpha^cell/du on a BvK k grid, periodic Raman)"
                .to_string(),
        ));
    }
    Ok(())
}

/// `(S_k, ρ_k)` of one mode from its `∂α/∂Q_k` (module docs): the activity in
/// Å⁴/amu and the depolarization ratio. Shared by the molecular and the
/// periodic (per primitive cell) routes, so the two cannot drift.
pub(crate) fn raman_activity_of(alpha_q: &[[f64; 3]; 3]) -> (f64, f64) {
    // The dimensionless polarization ratio is invariant to a common scale.
    // Form the invariants at unit scale, including for tiny resolved tensors.
    let scale = alpha_q
        .iter()
        .flatten()
        .map(|v| v.abs())
        .fold(0.0, f64::max);
    if scale == 0.0 {
        return (0.0, 0.0);
    }
    let scaled = alpha_q.map(|row| row.map(|value| value / scale));
    let alpha_q = &scaled;
    let a_iso = (alpha_q[0][0] + alpha_q[1][1] + alpha_q[2][2]) / 3.0;
    let gamma2 = 0.5
        * ((alpha_q[0][0] - alpha_q[1][1]).powi(2)
            + (alpha_q[1][1] - alpha_q[2][2]).powi(2)
            + (alpha_q[2][2] - alpha_q[0][0]).powi(2))
        + 3.0
            * (avg_offdiag(alpha_q, 0, 1).powi(2)
                + avg_offdiag(alpha_q, 1, 2).powi(2)
                + avg_offdiag(alpha_q, 2, 0).powi(2));
    let activity = (45.0 * a_iso * a_iso + 7.0 * gamma2) * BOHR4_TO_ANG4;
    let denominator = 45.0 * a_iso * a_iso + 4.0 * gamma2;
    let depolarization = if denominator > 0.0 {
        3.0 * gamma2 / denominator
    } else {
        0.0
    };
    (activity * scale * scale, depolarization)
}

/// The Γ-point modes of a PERIODIC cell with the Raman activities of the
/// periodic tensor `∂α^cell/∂u` (periodic Raman, theory §30.9), PER PRIMITIVE
/// CELL.
///
/// `dynamical_matrix` is the `q = 0` force-constant matrix of the primitive
/// cell (Eh/bohr², `3N_prim × 3N_prim`) — the supercell Hessian folded over
/// the images of the column atom, consistent with the BvK sampling the
/// tensor was solved on — and `dalpha_du[3κ + γ]` the tensor. The
/// translations are projected out (a cell has no rotations); every other
/// mode is reported with its activity and depolarization ratio exactly as
/// the molecular route computes them. The activities inherit the Hessian's
/// provenance, which the CALLER carries (this function sees a bare matrix).
/// Default EEQ periodic frozen blocks are analytic; fallback provenance must
/// still propagate. The harmonic projection's diagnostics are returned.
///
/// # Errors
/// A molecule without a cell, a matrix or tensor of the wrong size, an atom
/// without a mass.
pub fn periodic_raman_modes(
    primitive: &Molecule,
    dynamical_matrix: &Matrix,
    dalpha_du: &[[[f64; 3]; 3]],
) -> Result<(Vec<VibrationalMode>, RigidBodyProjection, Vec<String>)> {
    if primitive.cell().is_none() {
        return Err(GxtbError::InvalidInput(
            "periodic Raman modes need the primitive cell (its Γ modes are the translations' \
             complement)"
                .to_string(),
        ));
    }
    let nat = primitive.len();
    let n = 3 * nat;
    if dynamical_matrix.nrows() != n || dynamical_matrix.ncols() != n || dalpha_du.len() != n {
        return Err(GxtbError::DimensionMismatch {
            context: "periodic Raman modes".to_string(),
            expected: format!("{n}x{n} dynamical matrix and {n} tensor rows"),
            actual: format!(
                "{}x{} and {}",
                dynamical_matrix.nrows(),
                dynamical_matrix.ncols(),
                dalpha_du.len()
            ),
        });
    }
    let mut inverse_sqrt_mass = Vec::with_capacity(n);
    for atom in primitive.atoms() {
        let mass = atomic_mass(atom.atomic_number)?;
        for _ in 0..3 {
            inverse_sqrt_mass.push(1.0 / mass.sqrt());
        }
    }
    let harmonic = harmonic_modes(dynamical_matrix, primitive, RigidBodyTreatment::Project)?;
    let mut modes = Vec::with_capacity(n);
    for index in 0..harmonic.frequencies_cm.len() {
        let vector = &harmonic.eigenvectors[index];
        let mut displacement = vec![[0.0; 3]; nat];
        let mut alpha_q = [[0.0; 3]; 3];
        for i in 0..n {
            let l = vector[i];
            displacement[i / 3][i % 3] = l;
            let weight = if harmonic.rigid_body[index] {
                0.0
            } else {
                l * inverse_sqrt_mass[i]
            };
            for row in 0..3 {
                for col in 0..3 {
                    alpha_q[row][col] += dalpha_du[i][row][col] * weight;
                }
            }
        }
        let (activity, depolarization) = raman_activity_of(&alpha_q);
        modes.push(VibrationalMode {
            frequency_cm: harmonic.frequencies_cm[index],
            rigid_body: harmonic.rigid_body[index],
            displacement,
            ir_intensity_km_mol: None,
            raman_activity_a4_amu: Some(activity),
            raman_depolarization: Some(depolarization),
        });
    }
    let mut warnings = harmonic.warnings;
    // A NUCLEAR saddle is not a reason to refuse:
    // the electronic response is well-posed there, so the tensor and the
    // activity are computed on it and the mode is named, never dropped.
    for (index, mode) in modes.iter().enumerate() {
        if !mode.rigid_body && mode.frequency_cm < 0.0 {
            warnings.push(format!(
                "WARNING [raman] Gamma mode {index} is IMAGINARY ({:.2}i cm^-1): the geometry is \
                 a saddle of the nuclear PES along it; its Raman activity {:.6e} A^4/amu is \
                 computed on that saddle (the electronic response is well-posed there), not \
                 dropped",
                -mode.frequency_cm,
                mode.raman_activity_a4_amu.unwrap_or(f64::NAN)
            ));
        }
    }
    Ok((modes, harmonic.projection, warnings))
}

/// APT `dμ/dR = −d²E/dR dF = −d(analytic gradient)/dF` by central FIELD
/// differences: 6 field-displaced SCF+gradient runs total (independent of
/// system size), run in parallel. Row = Cartesian coordinate, column = dipole
/// component.
pub fn apt_from_field_gradients(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    scf_options: &GeneratedScfOptions,
    field_step: f64,
) -> Result<Vec<[f64; 3]>> {
    use rayon::prelude::*;
    if !(field_step.is_finite() && field_step > 0.0) {
        return Err(GxtbError::InvalidInput(format!(
            "APT field step must be positive and finite, got {field_step}"
        )));
    }
    let nat = molecule.len();
    let runs: Vec<(usize, f64)> = (0..3)
        .flat_map(|axis| [(axis, 1.0), (axis, -1.0)])
        .collect();
    let gradients = runs
        .par_iter()
        .map(|&(axis, sign)| -> Result<Vec<[f64; 3]>> {
            let mut opts = scf_options.clone();
            let mut field = opts.electric_field.unwrap_or([0.0; 3]);
            field[axis] += sign * field_step;
            opts.electric_field = Some(field);
            opts.include_derivative_buffers = true;
            Ok(calculator
                .calculate_with_generated_scf(molecule, opts)?
                .gradient)
        })
        .collect::<Result<Vec<_>>>()?;
    let mut apt = vec![[0.0; 3]; 3 * nat];
    for axis in 0..3 {
        let plus = &gradients[2 * axis];
        let minus = &gradients[2 * axis + 1];
        for atom in 0..nat {
            for r_axis in 0..3 {
                apt[3 * atom + r_axis][axis] =
                    -(plus[atom][r_axis] - minus[atom][r_axis]) / (2.0 * field_step);
            }
        }
    }
    Ok(apt)
}

/// `dα/dR` from the geometry-difference route, WITH the convergence verdict of
/// every displaced solve behind it.
///
/// Each of the `2·3N` displaced polarizabilities is its own CPHF/UCPHF solve,
/// so the route can only be as converged as its worst one. Collecting that is
/// not optional: design §2.2 forbids an observable from reporting a number whose
/// solve did not converge without saying so.
///
/// The verdict is taken from the returned [`crate::response::Polarizability`]
/// values, NOT from [`crate::diagnostics::warning_sink::capture`]: the solves
/// run under `par_iter`, the sink's capture is thread-local, and each solve
/// emits on its own rayon worker — so a capture around this call would collect
/// nothing while the lines still went to stdout. A compliance review (H2)
/// found exactly that hole here.
#[derive(Clone, Debug)]
pub struct DisplacedPolarizabilityDerivatives {
    /// `dα/dR`: entry per Cartesian coordinate, each a 3×3 tensor in bohr².
    pub dalpha_dr: Vec<[[f64; 3]; 3]>,
    /// Every one of the `2·3N` displaced solves met its tolerance.
    pub converged: bool,
    /// The `WARNING [cpscf]` lines of those solves, in coordinate order.
    pub warnings: Vec<String>,
    /// Worst CG residual over the displaced solves.
    pub max_cg_residual: f64,
}

/// `dα/dR` by parallel central geometry differences of the analytic
/// CPHF/UCPHF static polarizability (2·3N displaced SCF+CPHF runs), reporting
/// the convergence of every solve — see [`DisplacedPolarizabilityDerivatives`].
pub fn dalpha_from_displaced_polarizabilities_reported(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    scf_options: &GeneratedScfOptions,
    step: f64,
) -> Result<DisplacedPolarizabilityDerivatives> {
    displaced_polarizabilities_with_solver(
        calculator,
        molecule,
        scf_options,
        step,
        &ResponseSolverConfig::default(),
    )
}

fn worst_residual(first: f64, second: f64) -> f64 {
    if first.is_nan() || second.is_nan() {
        f64::NAN
    } else {
        first.max(second)
    }
}

fn displaced_polarizabilities_with_solver(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    scf_options: &GeneratedScfOptions,
    step: f64,
    solver: &ResponseSolverConfig,
) -> Result<DisplacedPolarizabilityDerivatives> {
    use rayon::prelude::*;
    require_molecular_intensities(molecule)?;
    // The guard belongs HERE, at the division, not only in
    // [`vibrational_analysis`]: the CLI's `--vib-step` is parsed with a bare
    // `str::parse::<f64>()` and handed to `vibrational_analysis_with_hessian`,
    // which validates nothing, so `--vib-step 0` (and `-1`, and `nan`, which
    // `parse` accepts) reached `/(2.0 * step)` and printed infinite or NaN
    // `dalpha/dR` and Raman activities as numbers.
    //
    // Negated form on purpose (the crate's `neg_cmp_op_on_partial_ord` allow):
    // `!(step > 0.0)` is TRUE for NaN, where the lint's "clearer" `step <= 0.0`
    // would let a NaN step straight through.
    if !(step.is_finite() && step > 0.0) {
        return Err(GxtbError::InvalidInput(format!(
            "dalpha/dR geometry displacement step must be positive and finite, got {step}"
        )));
    }
    let nat = molecule.len();
    let n = 3 * nat;
    let displaced = |coordinate: usize, sign: f64| -> Result<crate::response::Polarizability> {
        let atom = coordinate / 3;
        let axis = coordinate % 3;
        let mut atoms = molecule.atoms().to_vec();
        atoms[atom].position[axis] += sign * step;
        let shifted = Molecule::with_charge_and_multiplicity(
            atoms,
            molecule.total_charge(),
            molecule.spin_multiplicity(),
        )?;
        let mut opts = scf_options.clone();
        opts.include_derivative_buffers = false;
        let mut generated = calculator.generate_scf_state(&shifted, opts.clone())?;
        crate::response::polarizability::static_polarizability_with_config(
            &mut generated,
            &opts,
            solver,
        )
    };
    // Per coordinate: the derivative, whether BOTH of its solves converged,
    // their warning lines, and the worse residual.
    type CoordinateReport = ([[f64; 3]; 3], bool, Vec<String>, f64);
    let per_coordinate = (0..n)
        .collect::<Vec<_>>()
        .par_iter()
        .map(|&coordinate| -> Result<CoordinateReport> {
            let plus = displaced(coordinate, 1.0)?;
            let minus = displaced(coordinate, -1.0)?;
            let mut dalpha = [[0.0; 3]; 3];
            for row in 0..3 {
                for col in 0..3 {
                    dalpha[row][col] =
                        (plus.tensor[row][col] - minus.tensor[row][col]) / (2.0 * step);
                }
            }
            let converged = plus.converged && minus.converged;
            let mut warnings = plus.warnings.clone();
            warnings.extend(minus.warnings.iter().cloned());
            // `total_cmp`, not `f64::max`: `f64::max` returns the OTHER
            // argument when one side is NaN, so a diverged displaced solve's
            // NaN residual would be reported as the largest FINITE one.
            let residual = if plus
                .max_cg_residual
                .total_cmp(&minus.max_cg_residual)
                .is_gt()
            {
                plus.max_cg_residual
            } else {
                minus.max_cg_residual
            };
            Ok((dalpha, converged, warnings, residual))
        })
        .collect::<Result<Vec<_>>>()?;

    let mut dalpha_dr = Vec::with_capacity(n);
    let mut converged = true;
    let mut warnings = Vec::new();
    let mut max_cg_residual = 0.0f64;
    for (dalpha, ok, lines, residual) in per_coordinate {
        dalpha_dr.push(dalpha);
        converged &= ok;
        warnings.extend(lines);
        // Same reason: the reported worst residual must carry through on a NaN
        // rather than latch the largest finite value over it.
        if residual.total_cmp(&max_cg_residual).is_gt() {
            max_cg_residual = residual;
        }
    }
    Ok(DisplacedPolarizabilityDerivatives {
        dalpha_dr,
        converged,
        warnings,
        max_cg_residual,
    })
}

/// [`dalpha_from_displaced_polarizabilities_reported`] with the report
/// discarded.
///
/// Kept for the cross-gate call sites that compare tensors only. Production
/// must use the reported form — a caller that drops the verdict cannot honour
/// design §2.2 — so this is not a convenience to reach for.
pub fn dalpha_from_displaced_polarizabilities(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    scf_options: &GeneratedScfOptions,
    step: f64,
) -> Result<Vec<[[f64; 3]; 3]>> {
    Ok(
        dalpha_from_displaced_polarizabilities_reported(calculator, molecule, scf_options, step)?
            .dalpha_dr,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::molecule::Atom;
    use crate::parameters::ParameterStore;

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
        .expect("water molecule")
    }

    #[test]
    fn rotating_degenerate_vibrations_redistributes_but_preserves_band_strength() {
        let molecule = Molecule::new(vec![
            Atom { atomic_number: 8, position: [0.0; 3] },
            Atom { atomic_number: 1, position: [1.7, 0.1, 0.0] },
            Atom { atomic_number: 1, position: [-0.3, 1.6, 0.2] },
        ], 0).unwrap();
        let masses = [15.999, 1.008, 1.008];
        let (hessian, basis) = crate::anharmonic::test_harmonic_fixture(&molecule, &masses, &[800.0, 800.0, 1200.0]);
        let mut harmonic = crate::hessian::harmonic_modes_with_masses(
            &hessian, &molecule, RigidBodyTreatment::Project, Some(&masses),
        ).unwrap();
        assert_eq!(harmonic.rigid_body.iter().filter(|&&x| x).count(), 6);
        let active: Vec<_> = (0..9).filter(|&i| !harmonic.rigid_body[i]).collect();
        for (&i, target) in active.iter().zip([800.0, 800.0, 1200.0]) {
            assert!((harmonic.frequencies_cm[i] - target).abs() < 1.0e-9);
        }
        let dipoles = [[1.0, 2.0, 0.0], [0.0, 1.0, 3.0]];
        let polarizabilities = [
            [[1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, -1.0]],
            [[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0; 3]],
        ];
        let dipole: [[f64; 3]; 9] = std::array::from_fn(|i| {
            std::array::from_fn(|a| masses[i / 3].sqrt() *
                (basis[0][i] * dipoles[0][a] + basis[1][i] * dipoles[1][a]))
        });
        let polarizability: [[[f64; 3]; 3]; 9] = std::array::from_fn(|i| {
            std::array::from_fn(|a| std::array::from_fn(|b| masses[i / 3].sqrt() *
                (basis[0][i] * polarizabilities[0][a][b] + basis[1][i] * polarizabilities[1][a][b])))
        });

        let mut first_intensity = Vec::new();
        for theta in [0.0_f64, 17.0, 61.0] {
            let (sin, cos) = theta.to_radians().sin_cos();
            for (column, pair) in [[cos, sin], [-sin, cos], [0.0, 0.0]].into_iter().enumerate() {
                for i in 0..9 {
                    harmonic.eigenvectors[active[column]][i] = if column == 2 {
                        basis[column][i]
                    } else {
                        pair[0] * basis[0][i] + pair[1] * basis[1][i]
                    };
                }
            }
            let modes = modes_with_intensities(&harmonic, &masses, Some(&dipole), Some(&polarizability));
            let ir = |i: usize| modes[i].ir_intensity_km_mol.unwrap();
            let raman = |i: usize| modes[i].raman_activity_a4_amu.unwrap();
            let total_ir = ir(active[0]) + ir(active[1]);
            let total_raman = raman(active[0]) + raman(active[1]);
            assert!((total_ir - 15.0 * IR_INTENSITY_KM_MOL).abs() < 1.0e-8);
            assert!((total_raman - 42.0 * BOHR4_TO_ANG4).abs() < 1.0e-12);
            assert!(ir(active[2]).abs() < 1.0e-24 && raman(active[2]).abs() < 1.0e-25);
            assert!((0..9).filter(|&i| harmonic.rigid_body[i]).all(|i| ir(i) == 0.0 && raman(i) == 0.0));
            first_intensity.push(ir(active[0]));
            println!("degenerate-band rotation {theta:.0} degrees: IR {total_ir:.10}, Raman {total_raman:.10}");
        }
        assert!((first_intensity[1] - first_intensity[0]).abs() > 10.0);
    }

    #[test]
    fn charged_apt_retains_its_translation_sum_without_rigid_mode_intensity() {
        let atoms = vec![
            Atom { atomic_number: 1, position: [0.0; 3] },
            Atom { atomic_number: 1, position: [1.6, 0.1, 0.0] },
            Atom { atomic_number: 1, position: [-0.2, 1.7, 0.3] },
        ];
        let calc = GxtbCalculator::new(ParameterStore::from_path("data/parameters").unwrap());
        let mut scf = GeneratedScfOptions::default();
        scf.scf.electronic_kt = Some(0.0);
        scf.scf.energy_tolerance = 1.0e-13;
        scf.scf.density_tolerance = 1.0e-11;
        scf.scf.residual_tolerance = 1.0e-11;
        let masses = [1.008; 3];
        let options = VibrationalOptions { ir: true, masses_amu: Some(masses.to_vec()), ..Default::default() };
        let rotation = [[0.6, 0.0, 0.8], [0.0, 1.0, 0.0], [-0.8, 0.0, 0.6]];
        let mut originals: Option<Vec<[f64; 3]>> = None;
        for moved in [false, true] {
            let source = atoms.iter().map(|atom| {
                let position = if moved {
                    std::array::from_fn(|i| rotation[i].iter().zip(atom.position)
                        .map(|(&a, b)| a * b).sum::<f64>() + [2.0, -3.0, 1.0][i])
                } else {
                    atom.position
                };
                Atom { position, ..*atom }
            }).collect();
            let molecule = Molecule::new(source, 1).unwrap();
            let (hessian, _) = crate::anharmonic::test_harmonic_fixture(&molecule, &masses, &[700.0, 1100.0, 1500.0]);
            let state = calc.generate_scf_state(&molecule, scf.clone()).unwrap();
            assert!(state.scc_converged && state.scf.converged);
            let density = state.electronic_state.density.as_ref().unwrap();
            let overlap = state.electronic_state.overlap.as_ref().unwrap();
            let mut trace = 0.0;
            for i in 0..density.nrows() {
                for j in 0..density.ncols() {
                    trace += density[(i, j)] * overlap[(j, i)];
                }
            }
            let q = state.reference_shell_populations.iter().sum::<f64>() - trace;
            let q_sum = state.electronic_state.atomic_charges.as_ref().unwrap().iter().sum::<f64>();
            assert!((q - q_sum).abs() < 1.0e-10 && q.abs() > 0.5);
            let report = vibrational_analysis_with_hessian(&calc, &molecule, &scf, &options, hessian).unwrap();
            assert!(report.converged);
            let dipole = report.apt.as_ref().unwrap();
            let mut error = 0.0_f64;
            for axis in 0..3 {
                for component in 0..3 {
                    let ward = (0..3).map(|atom| dipole[atom * 3 + axis][component]).sum::<f64>();
                    error = error.max((ward - q * f64::from(axis == component)).abs());
                }
            }
            assert!(error < 1.0e-8, "{error:.3e}");
            let rigid: Vec<_> = report.modes.iter().filter(|mode| mode.rigid_body).collect();
            assert_eq!(rigid.len(), 6);
            assert!(rigid.iter().all(|mode| mode.ir_intensity_km_mol == Some(0.0)));
            assert!(report.modes.iter().any(|mode| !mode.rigid_body && mode.ir_intensity_km_mol.unwrap() > 1.0));
            if let Some(base) = originals.as_ref() {
                for atom in 0..3 {
                    for i in 0..3 {
                        for j in 0..3 {
                            let mut expected = 0.0;
                            for k in 0..3 {
                                for l in 0..3 {
                                    expected += rotation[i][k] * base[atom * 3 + k][l] * rotation[j][l];
                                }
                            }
                            assert!((dipole[atom * 3 + i][j] - expected).abs() < 1.0e-8);
                        }
                    }
                }
            } else {
                originals = Some(dipole.clone());
            }
            println!("H3+ charge {q:.12e}, departure from +1 {:.3e}, occupation trace {trace:.12e}, APT translation error {error:.3e}", q - 1.0);
        }
    }

    #[test]
    fn raman_depolarization_preserves_the_scale_free_powder_average() {
        for a in [1.0, 1e-8, 1e-18, 2f64.powi(-60), 1e-100, 1e-200] {
            let tensor = [[a, 0.0, 0.0], [0.0, -a, 0.0], [0.0, 0.0, 0.0]];
            let (activity, ratio) = raman_activity_of(&tensor);
            assert!((ratio - 0.75).abs() < 1e-15);
            if a >= 1e-100 {
                assert!((activity / (21.0 * BOHR4_TO_ANG4 * a * a) - 1.0).abs() < 2e-15);
            }
        }
        // A proper rotation about (1,2,2)/3 populates every off-diagonal.
        let axis = [1.0 / 3.0, 2.0 / 3.0, 2.0 / 3.0];
        let (sin, cos) = 0.67_f64.sin_cos();
        let cross = [
            [0.0, -axis[2], axis[1]],
            [axis[2], 0.0, -axis[0]],
            [-axis[1], axis[0], 0.0],
        ];
        let rotation: [[f64; 3]; 3] = std::array::from_fn(|i| {
            std::array::from_fn(|j| {
                cos * f64::from(i == j) + sin * cross[i][j] + (1.0 - cos) * axis[i] * axis[j]
            })
        });
        let mut max_ratio_error = 0.0_f64;
        let mut max_activity_error = 0.0_f64;
        for (diagonal, expected_activity, expected_ratio) in [
            ([1.0, -1.0, 0.0], 21.0, 0.75),
            ([2.0, 1.0, 0.0], 66.0, 3.0 / 19.0),
        ] {
            for a in [2.0_f64.powi(-100), 2.0_f64.powi(-60), 1.0, 2.0_f64.powi(100)] {
                let tensor = std::array::from_fn(|i| {
                    std::array::from_fn(|j| {
                        a * (0..3).map(|k| rotation[i][k] * diagonal[k] * rotation[j][k]).sum::<f64>()
                    })
                });
                let (activity, ratio) = raman_activity_of(&tensor);
                max_ratio_error = max_ratio_error.max((ratio - expected_ratio).abs());
                max_activity_error = max_activity_error.max(
                    (activity / (expected_activity * BOHR4_TO_ANG4 * a * a) - 1.0).abs(),
                );
            }
        }
        assert!(max_ratio_error < 1.0e-12 && max_activity_error < 1.0e-12);
        assert_eq!(raman_activity_of(&[[0.0; 3]; 3]), (0.0, 0.0));
        println!(
            "rotated Raman invariants: maximum ratio error {max_ratio_error:.3e}, scaled activity error {max_activity_error:.3e}"
        );
    }

    #[test]
    fn displaced_molecular_raman_refuses_a_periodic_cell_before_displacing() {
        let calculator = GxtbCalculator::new(ParameterStore::from_path("data/parameters").unwrap());
        let mut molecule = water();
        let lattice =
            crate::periodic::Lattice::new([[10.0, 0.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 10.0]])
                .unwrap();
        molecule.set_cell(Some(lattice));
        let error = dalpha_from_displaced_polarizabilities_reported(
            &calculator,
            &molecule,
            &GeneratedScfOptions::default(),
            0.005,
        )
        .unwrap_err();
        assert!(error.to_string().contains("molecular-only"));
    }

    /// A displacement step of zero (or NaN, or negative) is REFUSED at the
    /// division rather than dividing by it.
    ///
    /// The route matters: `--vib-step` is parsed straight into
    /// `VibrationalOptions::step_bohr` and handed to
    /// `vibrational_analysis_with_hessian`, which -- unlike
    /// `vibrational_analysis` -- validates nothing, so this leaf is the only
    /// place the check can catch every caller. Non-vacuity partner:
    /// `analytic_raman_routing_leaves_the_water_spectrum_unchanged` drives the
    /// same function with a legal step and gets numbers out of it.
    #[test]
    fn a_nonpositive_displacement_step_is_refused_by_the_fd_raman_route() {
        let calculator =
            GxtbCalculator::new(ParameterStore::from_path("data/parameters").expect("parameters"));
        let options = GeneratedScfOptions::default();
        let molecule = water();
        for bad in [0.0, -5.0e-3, f64::NAN, f64::INFINITY] {
            let refused = dalpha_from_displaced_polarizabilities_reported(
                &calculator,
                &molecule,
                &options,
                bad,
            );
            match refused {
                Err(GxtbError::InvalidInput(message)) => {
                    assert!(
                        message.contains("displacement step"),
                        "step {bad}: unexpected message {message:?}"
                    );
                }
                Err(other) => panic!("step {bad} was refused with the wrong error: {other}"),
                Ok(_) => panic!("step {bad} was accepted; it divides by 2*step"),
            }
        }
    }

    #[test]
    fn water_ir_raman_analysis() {
        let calculator =
            GxtbCalculator::new(ParameterStore::from_path("data/parameters").expect("parameters"));
        let options = GeneratedScfOptions::default();
        let molecule = water();
        let vib = VibrationalOptions {
            ir: true,
            raman: true,
            ..Default::default()
        };
        let analysis = vibrational_analysis(&calculator, &molecule, &options, &vib)
            .expect("vibrational analysis");
        assert_eq!(analysis.modes.len(), 9);

        // Translation sum rules: for a NEUTRAL molecule a rigid translation
        // changes neither μ nor α, so the per-axis atom sums of both
        // derivative tensors vanish (at FD accuracy).
        let apt = analysis.apt.as_ref().expect("APT");
        let dalpha = analysis.dalpha_dr.as_ref().expect("dalpha");
        for axis in 0..3 {
            for component in 0..3 {
                let mut sum_mu = 0.0;
                for atom in 0..3 {
                    sum_mu += apt[3 * atom + axis][component];
                }
                assert!(
                    sum_mu.abs() < 5.0e-6,
                    "APT translation sum rule violated: axis {axis} component {component}: {sum_mu:.3e}"
                );
                for other in 0..3 {
                    let mut sum_alpha = 0.0;
                    for atom in 0..3 {
                        sum_alpha += dalpha[3 * atom + axis][component][other];
                    }
                    assert!(
                        sum_alpha.abs() < 5.0e-5,
                        "dα/dR translation sum rule violated: axis {axis} ({component},{other}): {sum_alpha:.3e}"
                    );
                }
            }
        }

        let freqs: Vec<f64> = analysis.modes.iter().map(|m| m.frequency_cm).collect();
        eprintln!("water frequencies (cm^-1): {freqs:?}");
        eprintln!(
            "water rigid-body projection: rank {} (rotations {}), gap {:.3e}, ||PAP||_F {:.3e} \
             (translation block {:.3e}, rotation block {:.3e}) vs ||A||_F {:.3e}; \
             ||H'u||_inf {:.3e}; Hessian ASR {:.3e} Eh/bohr^2",
            analysis.rigid_body.subspace.rank,
            analysis.rigid_body.subspace.rotations,
            analysis.rigid_body.subspace.rank_gap,
            analysis.rigid_body.projected_frobenius,
            analysis.rigid_body.translation_block_frobenius,
            analysis.rigid_body.rotation_block_frobenius,
            analysis.rigid_body.hessian_frobenius,
            analysis.rigid_body.residual_on_subspace,
            analysis.rigid_body.translation_sum_rule_residual
        );
        // SIX rigid-body modes, at EXACTLY zero, identified by the projection
        // rather than by being small: water is nonlinear, so the inertia
        // tensor has rank 3 and the subspace has rank 6.
        assert_eq!(analysis.rigid_body.subspace.rank, 6);
        let rigid: Vec<&VibrationalMode> = analysis
            .modes
            .iter()
            .filter(|mode| mode.rigid_body)
            .collect();
        assert_eq!(rigid.len(), 6, "{freqs:?}");
        for mode in &rigid {
            assert_eq!(mode.frequency_cm.to_bits(), 0.0f64.to_bits());
            assert_eq!(mode.ir_intensity_km_mol, Some(0.0));
            assert_eq!(mode.raman_activity_a4_amu, Some(0.0));
            assert_eq!(mode.raman_depolarization, Some(0.0));
        }

        // The 3 genuine vibrations are exactly the non-rigid modes: positive
        // frequencies, finite nonnegative intensities, depolarization within
        // [0, 0.75]. No "top three", no threshold.
        let vibrations: Vec<_> = analysis
            .modes
            .iter()
            .filter(|mode| !mode.rigid_body)
            .collect();
        assert_eq!(vibrations.len(), 3, "{freqs:?}");
        assert!(
            vibrations.iter().all(|mode| mode.frequency_cm > 1000.0),
            "the three genuine water modes are the bend + stretches: {freqs:?}"
        );
        for mode in &vibrations {
            let ir = mode.ir_intensity_km_mol.expect("IR");
            let raman = mode.raman_activity_a4_amu.expect("Raman");
            let depol = mode.raman_depolarization.expect("depol");
            assert!(ir.is_finite() && ir >= 0.0);
            assert!(raman.is_finite() && raman >= 0.0);
            assert!((-1.0e-9..=0.7500001).contains(&depol), "depol {depol}");
        }
        // Water's bend + stretches are all IR active.
        assert!(
            vibrations
                .iter()
                .all(|mode| mode.ir_intensity_km_mol.unwrap_or(0.0) > 1.0),
            "all three water vibrations should be IR active"
        );

        // INTENSITIES FOLLOW THE MODES. Every reported IR intensity must be
        // the APT contracted with THAT mode's own displacement — the check
        // that the projection cannot leave the spectroscopy attached to a
        // stale eigenvector set. Recomputed here from the returned tensors,
        // independently of the loop that produced them.
        let mut inverse_sqrt_mass = Vec::with_capacity(9);
        for atom in molecule.atoms() {
            let mass = atomic_mass(atom.atomic_number).expect("mass");
            for _ in 0..3 {
                inverse_sqrt_mass.push(1.0 / mass.sqrt());
            }
        }
        let mut worst_ir = 0.0f64;
        let mut scale_ir = 0.0f64;
        for mode in &analysis.modes {
            let mut mu_q = [0.0f64; 3];
            for i in 0..9 {
                let weight = if mode.rigid_body {
                    0.0
                } else {
                    mode.displacement[i / 3][i % 3] * inverse_sqrt_mass[i]
                };
                for axis in 0..3 {
                    mu_q[axis] += apt[i][axis] * weight;
                }
            }
            let recomputed =
                IR_INTENSITY_KM_MOL * (mu_q[0] * mu_q[0] + mu_q[1] * mu_q[1] + mu_q[2] * mu_q[2]);
            let reported = mode.ir_intensity_km_mol.expect("IR");
            scale_ir = scale_ir.max(reported);
            worst_ir = worst_ir.max((reported - recomputed).abs());
        }
        eprintln!(
            "water IR/mode consistency: worst |reported - recomputed| {worst_ir:.3e} km/mol \
             (largest intensity {scale_ir:.3} km/mol)"
        );
        assert!(scale_ir > 1.0, "vacuous: no IR intensity to check");
        assert!(
            worst_ir <= 1.0e-9 * scale_ir.max(1.0),
            "the reported IR intensities are not the APT contracted with the reported modes: \
             {worst_ir:.3e} km/mol"
        );

        // The same for RAMAN: activities and depolarization ratios are per
        // mode, so if the projection changed the mode set they have to follow
        // it. Recomputed here from the returned `dalpha_dr` and each mode's own
        // reported displacement.
        let mut worst_raman = 0.0f64;
        let mut scale_raman = 0.0f64;
        for mode in &analysis.modes {
            let mut alpha_q = [[0.0f64; 3]; 3];
            for i in 0..9 {
                let weight = if mode.rigid_body {
                    0.0
                } else {
                    mode.displacement[i / 3][i % 3] * inverse_sqrt_mass[i]
                };
                for row in 0..3 {
                    for col in 0..3 {
                        alpha_q[row][col] += dalpha[i][row][col] * weight;
                    }
                }
            }
            let a_iso = (alpha_q[0][0] + alpha_q[1][1] + alpha_q[2][2]) / 3.0;
            let gamma2 = 0.5
                * ((alpha_q[0][0] - alpha_q[1][1]).powi(2)
                    + (alpha_q[1][1] - alpha_q[2][2]).powi(2)
                    + (alpha_q[2][2] - alpha_q[0][0]).powi(2))
                + 3.0
                    * (avg_offdiag(&alpha_q, 0, 1).powi(2)
                        + avg_offdiag(&alpha_q, 1, 2).powi(2)
                        + avg_offdiag(&alpha_q, 2, 0).powi(2));
            let recomputed = (45.0 * a_iso * a_iso + 7.0 * gamma2) * BOHR4_TO_ANG4;
            let reported = mode.raman_activity_a4_amu.expect("Raman");
            scale_raman = scale_raman.max(reported);
            worst_raman = worst_raman.max((reported - recomputed).abs());
        }
        eprintln!(
            "water Raman/mode consistency: worst |reported - recomputed| {worst_raman:.3e} \
             A^4/amu (largest activity {scale_raman:.4} A^4/amu)"
        );
        assert!(scale_raman > 1.0e-3, "vacuous: no Raman activity to check");
        assert!(
            worst_raman <= 1.0e-9 * scale_raman.max(1.0),
            "the reported Raman activities are not dalpha/dR contracted with the reported \
             modes: {worst_raman:.3e} A^4/amu"
        );
    }

    /// The floating-point floor for "the projected Hessian annihilates the
    /// rigid-body space": `2r + 1` roundings of size `ε‖A‖` per entry when
    /// `H'` is formed, plus `√n` more from the matrix–vector product. Derived,
    /// not chosen — halving it must not change a verdict here.
    fn machine_floor(dimension: usize, scale: f64) -> f64 {
        64.0 * dimension as f64 * f64::EPSILON * scale.max(f64::MIN_POSITIVE)
    }

    /// The RANK question carried all the way through the vibrational layer, on
    /// the three structures whose answer differs — with REAL analytic
    /// Hessians, so the count comes out of the geometry rather than out of a
    /// hand-built fixture:
    ///
    /// | structure | rigid-body directions | genuine vibrations |
    /// |---|---|---|
    /// | water, nonlinear | 6 | 3 |
    /// | CO, LINEAR | **5**, not six | 1 |
    /// | Ne, single atom | 3 | 0 |
    ///
    /// The same loop also drives the UNPROJECTED diagnostic route on each
    /// system and checks the two things that make it a diagnostic: it claims
    /// no mode is rigid-body, and its near-zero entries are near-zero rather
    /// than zero. That contrast is the non-vacuity of "exact zeros by
    /// construction" — the zeros are a property of the projection, not of the
    /// Hessian, and it is MEASURED here (the raw entries are printed) instead
    /// of asserted.
    #[test]
    fn the_rigid_body_rank_reaches_the_vibrational_analysis_on_every_structure() {
        use crate::hessian::analytic_hessian;
        use crate::hessian::rigid_body::RANK_GAP_WARNING;

        let calculator =
            GxtbCalculator::new(ParameterStore::from_path("data/parameters").expect("parameters"));
        let mut scf = GeneratedScfOptions::default();
        scf.include_derivative_buffers = true;
        scf.scf.energy_tolerance = 1.0e-11;
        scf.scf.density_tolerance = 1.0e-9;
        scf.scf.residual_tolerance = 1.0e-9;
        let vib = VibrationalOptions {
            ir: false,
            raman: false,
            ..Default::default()
        };

        let carbon_monoxide = Molecule::new(
            vec![
                Atom {
                    atomic_number: 6,
                    position: [0.0, 0.0, 0.0],
                },
                Atom {
                    atomic_number: 8,
                    position: [0.0, 0.0, 2.1322],
                },
            ],
            0,
        )
        .expect("carbon monoxide");
        let neon = Molecule::new(
            vec![Atom {
                atomic_number: 10,
                position: [0.41, -0.72, 1.13],
            }],
            0,
        )
        .expect("neon atom");

        for (label, molecule, rank, rotations, vibrations) in [
            ("water (nonlinear)", water(), 6usize, 3usize, 3usize),
            ("CO (LINEAR)", carbon_monoxide, 5, 2, 1),
            ("Ne (single atom)", neon, 3, 0, 0),
        ] {
            let nat = molecule.len();
            let n = 3 * nat;
            let hessian = analytic_hessian(&calculator, &molecule, &scf).expect("analytic Hessian");
            let analysis = vibrational_analysis_with_hessian(
                &calculator,
                &molecule,
                &scf,
                &vib,
                hessian.clone(),
            )
            .expect("projected analysis");
            let report = &analysis.rigid_body;
            eprintln!(
                "RANK {label}: rank {} (rotations {}), principal moments \
                 {:.4e}/{:.4e}/{:.4e} amu*bohr^2, cut {:.3e}, singular-value gap {:.3e}, \
                 orthonormality {:.3e}",
                report.subspace.rank,
                report.subspace.rotations,
                report.subspace.principal_moments[0],
                report.subspace.principal_moments[1],
                report.subspace.principal_moments[2],
                report.subspace.rotational_rank_cut,
                report.subspace.rank_gap,
                report.subspace.orthonormality_residual
            );
            eprintln!(
                "RANK {label}: ||A||_F {:.4e}, ||PAP||_F {:.3e} (translation {:.3e} / rotation \
                 {:.3e}), coupling ||(1-P)AP||_F {:.3e}, ||H'u||_inf {:.3e}, Hessian ASR \
                 {:.3e} Eh/bohr^2",
                report.hessian_frobenius,
                report.projected_frobenius,
                report.translation_block_frobenius,
                report.rotation_block_frobenius,
                report.vibrational_coupling_frobenius,
                report.residual_on_subspace,
                report.translation_sum_rule_residual
            );

            assert_eq!(analysis.modes.len(), n, "{label}");
            assert_eq!(report.subspace.rank, rank, "{label}");
            assert_eq!(report.subspace.rotations, rotations, "{label}");
            let rigid: Vec<&VibrationalMode> = analysis
                .modes
                .iter()
                .filter(|mode| mode.rigid_body)
                .collect();
            assert_eq!(rigid.len(), rank, "{label}");
            for mode in &rigid {
                // EXACTLY zero — removed, not measured small.
                assert_eq!(mode.frequency_cm.to_bits(), 0.0f64.to_bits(), "{label}");
            }
            let genuine: Vec<&VibrationalMode> = analysis
                .modes
                .iter()
                .filter(|mode| !mode.rigid_body)
                .collect();
            assert_eq!(genuine.len(), vibrations, "{label}");
            // NON-VACUITY of the counts: an all-zero Hessian would also give
            // `rank` exact zeros AND `vibrations` more of them, so a system
            // that HAS vibrations must show a real spectrum. (A single atom is
            // the exception on purpose: its exact Hessian IS zero, which is
            // why ||A||_F is printed above rather than gated.)
            if vibrations > 0 {
                assert!(
                    report.hessian_frobenius > 1.0e-3,
                    "{label}: vacuous Hessian, ||A||_F = {:.3e}",
                    report.hessian_frobenius
                );
                assert!(
                    genuine.iter().any(|mode| mode.frequency_cm.abs() > 500.0),
                    "{label}: vacuous spectrum {:?}",
                    genuine
                        .iter()
                        .map(|mode| mode.frequency_cm)
                        .collect::<Vec<_>>()
                );
            }
            // NON-VACUITY of the rank decision itself: it must not be a close
            // call, and the basis it produced must really be orthonormal.
            assert!(
                report.subspace.rank_gap > RANK_GAP_WARNING,
                "{label}: the rank decision has no gap ({:.3e})",
                report.subspace.rank_gap
            );
            assert!(
                report.subspace.orthonormality_residual < 1.0e-12,
                "{label}: the rigid-body basis is not orthonormal ({:.3e})",
                report.subspace.orthonormality_residual
            );
            assert!(
                analysis
                    .warnings
                    .iter()
                    .all(|line| !line.contains("not decisive")),
                "{label}: {:?}",
                analysis.warnings
            );
            // The MEASURED annihilation, against the derived floor.
            let floor = machine_floor(n, report.hessian_frobenius);
            assert!(
                report.residual_on_subspace <= floor,
                "{label}: H' does not annihilate the rigid-body space ({:.3e} > {floor:.3e})",
                report.residual_on_subspace
            );

            // The UNPROJECTED diagnostic route on the same Hessian.
            let raw = vibrational_analysis_with_hessian_treated(
                &calculator,
                &molecule,
                &scf,
                &vib,
                hessian,
                RigidBodyTreatment::Keep,
            )
            .expect("unprojected analysis");
            assert_eq!(raw.modes.len(), n, "{label}");
            // It claims nothing about which mode is which — that is exactly
            // what it cannot know.
            assert!(
                raw.modes.iter().all(|mode| !mode.rigid_body),
                "{label}: the unprojected route must not classify modes"
            );
            // ... and it still carries the projection report, because
            // ||P A P|| is only interpretable against this spectrum.
            assert_eq!(raw.rigid_body.subspace.rank, rank, "{label}");
            let mut by_magnitude: Vec<f64> = raw.modes.iter().map(|m| m.frequency_cm).collect();
            by_magnitude.sort_by(|a, b| a.abs().total_cmp(&b.abs()));
            eprintln!(
                "RANK {label}: the unprojected route's {rank} smallest |omega| are {:?} cm^-1 \
                 (the projected route's are all exactly 0)",
                by_magnitude[..rank]
                    .iter()
                    .map(|f| format!("{f:.6}"))
                    .collect::<Vec<_>>()
            );
            // NON-VACUITY of "exact zeros by construction": on a Hessian with
            // real content the raw route's near-zeros are NOT zero. (A single
            // atom is excluded: its exact Hessian IS zero, which is why its
            // ||A||_F is printed above as the engine's own noise floor.)
            if report.hessian_frobenius > 1.0e-6 {
                assert!(
                    by_magnitude[..rank]
                        .iter()
                        .any(|f| f.to_bits() != 0.0f64.to_bits()),
                    "{label}: the raw route returned exact zeros, so this fixture cannot show \
                     that the projected zeros come from the projection"
                );
            }
        }
    }

    /// Under PBC there are THREE acoustic modes and no rotational subspace,
    /// and the vibrational layer has to carry that through unchanged: three
    /// exact zeros, the acoustic (translational) sum-rule residual REPORTED,
    /// and a warning when that residual is larger than the Hessian's own
    /// accuracy — returned in `warnings`, not recovered from a log
    /// (design §2.2).
    ///
    /// The non-vacuity is a rank contrast on the SAME geometry: with the cell
    /// it is 3 acoustic + 3 vibrations, without it 5 rigid-body + 1 vibration
    /// (two atoms are a linear molecule). Nothing about the frequencies
    /// changed between the two runs — only whether rigid rotation is a
    /// symmetry.
    ///
    /// The real-physics Γ gate — that this projection and the force-constant
    /// acoustic sum rule agree on a real Hessian — lives next to the force
    /// constants, in
    /// `phonon::dynmat`'s `the_gamma_hessian_projection_agrees_with_the_force_constant_asr`.
    #[test]
    fn a_periodic_cell_reports_three_exact_acoustic_modes_and_its_asr_residual() {
        use crate::hessian::rigid_body::TRANSLATION_SUM_RULE_WARNING;
        use crate::periodic::Lattice;

        let calculator =
            GxtbCalculator::new(ParameterStore::from_path("data/parameters").expect("parameters"));
        let scf = GeneratedScfOptions::default();
        let vib = VibrationalOptions {
            ir: false,
            raman: false,
            ..Default::default()
        };

        let molecular = Molecule::new(
            vec![
                Atom {
                    atomic_number: 1,
                    position: [0.0, 0.0, 0.0],
                },
                Atom {
                    atomic_number: 9,
                    position: [1.6, 0.2, -0.1],
                },
            ],
            0,
        )
        .expect("HF");
        let crystal = molecular.clone().with_cell(
            Lattice::new([[9.0, 0.0, 0.0], [0.0, 9.2, 0.0], [0.0, 0.0, 8.8]]).expect("cell"),
        );

        // A two-atom spring block `H = [[C, -C], [-C, C]]` satisfies the
        // acoustic sum rule EXACTLY; `violation` then breaks it by a known
        // amount, so the reported residual can be checked against a number
        // rather than against itself.
        let block = [[0.50, 0.05, 0.02], [0.05, 0.45, 0.03], [0.02, 0.03, 0.40]];
        let spring = |violation: f64| -> Matrix {
            let mut hessian = Matrix::zeros(6, 6);
            for a in 0..3 {
                for b in 0..3 {
                    hessian[(a, b)] = block[a][b];
                    hessian[(3 + a, 3 + b)] = block[a][b];
                    hessian[(a, 3 + b)] = -block[a][b];
                    hessian[(3 + a, b)] = -block[a][b];
                }
            }
            hessian[(0, 0)] += violation;
            hessian.symmetrize();
            hessian
        };

        // The analytic Hessian's own accuracy scale, below the warning.
        let clean_violation = 1.0e-5;
        let analysis = vibrational_analysis_with_hessian(
            &calculator,
            &crystal,
            &scf,
            &vib,
            spring(clean_violation),
        )
        .expect("periodic analysis");
        let report = &analysis.rigid_body;
        let frequencies: Vec<f64> = analysis.modes.iter().map(|m| m.frequency_cm).collect();
        eprintln!(
            "GAMMA: rank {} (rotations {}, rotations available {}), spectrum {:?} cm^-1, ASR \
             residual {:.3e} Eh/bohr^2, ||PAP||_F {:.3e} (translation block {:.3e}), \
             ||H'u||_inf {:.3e}",
            report.subspace.rank,
            report.subspace.rotations,
            report.subspace.rotations_available,
            frequencies
                .iter()
                .map(|f| format!("{f:.2}"))
                .collect::<Vec<_>>(),
            report.translation_sum_rule_residual,
            report.projected_frobenius,
            report.translation_block_frobenius,
            report.residual_on_subspace
        );
        assert_eq!(report.subspace.rank, 3);
        assert_eq!(report.subspace.rotations, 0);
        assert!(!report.subspace.rotations_available);
        assert_eq!(analysis.modes.iter().filter(|m| m.rigid_body).count(), 3);
        for mode in analysis.modes.iter().filter(|m| m.rigid_body) {
            assert_eq!(mode.frequency_cm.to_bits(), 0.0f64.to_bits());
        }
        assert_eq!(analysis.modes.iter().filter(|m| !m.rigid_body).count(), 3);
        // NON-VACUITY: a real spectrum, not an all-zero one.
        assert!(
            frequencies.iter().any(|f| f.abs() > 500.0),
            "vacuous spectrum: {frequencies:?}"
        );
        // The ASR residual is a MEASUREMENT and it matches what was planted:
        // Sum_j H(3i+a, 3j+b) is `violation` on exactly one (i,a,b). The floor
        // is the row sum's own rounding — `2·nat` accumulations of entries of
        // size `max|H|` — so it is derived from the fixture, not chosen.
        let asr_floor = 8.0 * (2 * molecular.len()) as f64 * f64::EPSILON * 0.5;
        assert!(
            (report.translation_sum_rule_residual - clean_violation).abs() <= asr_floor,
            "the reported ASR residual {:.6e} is not the planted {clean_violation:.6e} \
             (floor {asr_floor:.3e})",
            report.translation_sum_rule_residual
        );
        assert!(report.residual_on_subspace <= machine_floor(6, report.hessian_frobenius));
        assert!(
            analysis
                .warnings
                .iter()
                .all(|line| !line.contains("translational sum rule")),
            "a residual inside the Hessian's accuracy must not warn: {:?}",
            analysis.warnings
        );

        // NON-VACUITY of "three, because rotations are not a symmetry here":
        // the SAME geometry without a cell is a linear molecule and gets five.
        let molecular_analysis = vibrational_analysis_with_hessian(
            &calculator,
            &molecular,
            &scf,
            &vib,
            spring(clean_violation),
        )
        .expect("molecular analysis");
        assert_eq!(molecular_analysis.rigid_body.subspace.rank, 5);
        assert_eq!(molecular_analysis.rigid_body.subspace.rotations, 2);
        assert_eq!(
            molecular_analysis
                .modes
                .iter()
                .filter(|m| !m.rigid_body)
                .count(),
            1
        );

        // A residual ABOVE the Hessian's own accuracy is flagged, in the
        // RETURNED warnings.
        let broken = vibrational_analysis_with_hessian(
            &calculator,
            &crystal,
            &scf,
            &vib,
            spring(10.0 * TRANSLATION_SUM_RULE_WARNING),
        )
        .expect("broken analysis");
        eprintln!(
            "GAMMA: broken ASR residual {:.3e} Eh/bohr^2, warnings {:?}",
            broken.rigid_body.translation_sum_rule_residual, broken.warnings
        );
        assert!(
            broken.rigid_body.translation_sum_rule_residual > TRANSLATION_SUM_RULE_WARNING,
            "the broken fixture does not break the sum rule"
        );
        assert!(
            broken
                .warnings
                .iter()
                .any(|line| line.contains("translational sum rule")),
            "{:?}",
            broken.warnings
        );
        // The acoustic modes are STILL exact zeros — the warning flags the
        // Hessian, it does not disable the projection.
        assert_eq!(broken.modes.iter().filter(|m| m.rigid_body).count(), 3);
        for mode in broken.modes.iter().filter(|m| m.rigid_body) {
            assert_eq!(mode.frequency_cm.to_bits(), 0.0f64.to_bits());
        }
    }

    /// The two constraints the projection has to satisfy on REAL data, in one
    /// run (one relaxation + one analytic Hessian):
    ///
    /// 1. **A genuine frequency must not move by more than the Hessian's own
    ///    noise — and that noise is MEASURED here, not assumed.** Two
    ///    independent measurements of it are taken on this very geometry and
    ///    the projection-induced change is gated against both:
    ///
    ///    - the **engine spread**: the same projected spectrum from the
    ///      crate's other Hessian engine (finite differences of the analytic
    ///      gradient). `max_k |ω_k(analytic) − ω_k(numerical)|` is what "the
    ///      Hessian's numerical noise" means in cm⁻¹, and it is computed
    ///      rather than quoted;
    ///    - the **Weyl bound** from the measured coupling block
    ///      `‖(1−P) A P‖_F` ([`RigidBodyProjection::vibrational_coupling_frobenius`]):
    ///      projecting replaces `A` by its Eckart block diagonal, so no
    ///      index-matched eigenvalue can move by more than that norm, which
    ///      converts to `δω ≤ F²·‖(1−P)AP‖ / (2ω_min)`. This one is derived
    ///      from the returned diagnostics, so it needs no second Hessian.
    ///
    ///    The legacy 1 cm⁻¹ ceiling is kept as well — five times inside the
    ///    5 cm⁻¹ this crate accepts between its two Hessian engines — so the
    ///    gate cannot be loosened by a noisy measurement. The same change is
    ///    also PRINTED at the unrelaxed geometry, where it is `O(gradient)`
    ///    and therefore genuinely larger — that contrast is the point.
    /// 2. **A soft REAL mode and an imaginary one must survive, be reported,
    ///    and be modes a threshold rule gets WRONG.** A rank-2 update on two
    ///    of the projected eigenvectors plants a −350 cm⁻¹ and an 8 cm⁻¹
    ///    mode. Because those eigenvectors are orthogonal to the rigid-body
    ///    subspace the update cannot touch it, so the planted modes are
    ///    unambiguously vibrations.
    ///
    ///    The planting happens at the UNRELAXED geometry, and that choice is
    ///    the argument. A threshold rule can only be wrong where there is
    ///    rotational contamination to trip over, and contamination is
    ///    `O(gradient)`: at the relaxed geometry the raw rotations come out at
    ///    0.7–1.3 cm⁻¹ and "the six smallest `|ω|`" is accidentally right,
    ///    while at the parity single-point geometry the same three rotations
    ///    are at 798/869/970 cm⁻¹ — ordinary numbers for any Hessian taken at
    ///    a supplied structure. There the abolished rule swallows BOTH planted
    ///    modes and promotes two rotations in their place, which is checked
    ///    against the unprojected spectrum (running it on the projected one
    ///    would be circular). The projection gets all three vibrations right
    ///    because it never consults a frequency.
    #[test]
    fn the_projection_moves_no_genuine_frequency_and_keeps_imaginary_and_soft_modes() {
        use crate::hessian::rigid_body::{RigidBodyTreatment, harmonic_modes};
        use crate::hessian::{FREQUENCY_AU_TO_CM, analytic_hessian};
        use crate::optimizer::{LbfgsOptions, optimize_molecule};

        let calculator =
            GxtbCalculator::new(ParameterStore::from_path("data/parameters").expect("parameters"));
        let mut scf = GeneratedScfOptions::default();
        scf.include_derivative_buffers = true;
        scf.scf.energy_tolerance = 1.0e-11;
        scf.scf.density_tolerance = 1.0e-9;
        scf.scf.residual_tolerance = 1.0e-9;

        // The three genuine frequencies of a mode set, projected or not: on
        // the projected route by the FLAG, on the raw route by taking the
        // three stiffest (the only thing that route can do, and the reason it
        // is diagnostic-only).
        let genuine = |modes: &crate::hessian::HarmonicModes| -> Vec<f64> {
            match modes.treatment {
                RigidBodyTreatment::Project => modes.vibrational_frequencies_cm(),
                RigidBodyTreatment::Keep => {
                    let mut all = modes.frequencies_cm.clone();
                    all.sort_by(|a, b| a.total_cmp(b));
                    all[all.len() - 3..].to_vec()
                }
            }
        };
        let compare = |label: &str, molecule: &Molecule, hessian: &Matrix| -> f64 {
            let projected = harmonic_modes(hessian, molecule, RigidBodyTreatment::Project)
                .expect("projected modes");
            let raw =
                harmonic_modes(hessian, molecule, RigidBodyTreatment::Keep).expect("raw modes");
            let a = genuine(&projected);
            let b = genuine(&raw);
            let mut worst = 0.0f64;
            for (x, y) in a.iter().zip(b.iter()) {
                worst = worst.max((x - y).abs());
            }
            eprintln!(
                "PROJECTION {label}: genuine projected {:?} vs unprojected {:?}; worst change \
                 {worst:.4} cm^-1; raw spectrum {:?}",
                a.iter().map(|f| format!("{f:.2}")).collect::<Vec<_>>(),
                b.iter().map(|f| format!("{f:.2}")).collect::<Vec<_>>(),
                raw.frequencies_cm
                    .iter()
                    .map(|f| format!("{f:.2}"))
                    .collect::<Vec<_>>()
            );
            eprintln!(
                "PROJECTION {label}: ||PAP||_F {:.3e} (translation block {:.3e}, rotation block \
                 {:.3e}) vs ||A||_F {:.3e}; ||H'u||_inf {:.3e}; Hessian ASR {:.3e} Eh/bohr^2",
                projected.projection.projected_frobenius,
                projected.projection.translation_block_frobenius,
                projected.projection.rotation_block_frobenius,
                projected.projection.hessian_frobenius,
                projected.projection.residual_on_subspace,
                projected.projection.translation_sum_rule_residual
            );
            // NON-VACUITY: an all-zero spectrum would satisfy any bound.
            assert!(
                a.iter().any(|f| *f > 500.0),
                "{label}: vacuous spectrum {a:?}"
            );
            worst
        };

        // The parity single-point geometry is NOT stationary: printed, not
        // gated, because the change there is the Eckart correction (O(g)),
        // not noise.
        let unrelaxed = water();
        let unrelaxed_hessian =
            analytic_hessian(&calculator, &unrelaxed, &scf).expect("unrelaxed Hessian");
        let unrelaxed_change = compare("water (unrelaxed)", &unrelaxed, &unrelaxed_hessian);

        let lbfgs = LbfgsOptions {
            gradient_rms_tolerance: 1.0e-6,
            max_iterations: 200,
            ..Default::default()
        };
        let relaxation = optimize_molecule(&water(), &lbfgs, |trial| {
            let result = calculator.calculate_with_generated_scf(trial, scf.clone())?;
            Ok((result.energy.total(), result.gradient))
        })
        .expect("relaxation");
        let gradient_rms = (relaxation
            .gradient
            .iter()
            .flatten()
            .map(|g| g * g)
            .sum::<f64>()
            / (3 * relaxation.molecule.len()) as f64)
            .sqrt();
        eprintln!(
            "PROJECTION water (relaxed): L-BFGS converged {} in {} steps, gradient RMS \
             {gradient_rms:.3e} Eh/bohr (unrelaxed change was {unrelaxed_change:.4} cm^-1)",
            relaxation.converged, relaxation.iterations
        );
        assert!(relaxation.converged, "the relaxation did not converge");
        // NON-VACUITY of the "stationary" claim.
        assert!(
            gradient_rms < 1.0e-5,
            "the relaxed geometry is not stationary enough to test on: {gradient_rms:.3e}"
        );

        let relaxed = relaxation.molecule.clone();
        let hessian = analytic_hessian(&calculator, &relaxed, &scf).expect("relaxed Hessian");
        let change = compare("water (relaxed)", &relaxed, &hessian);

        let projected = harmonic_modes(&hessian, &relaxed, RigidBodyTreatment::Project)
            .expect("projected modes");
        let n = 3 * relaxed.len();

        // ---- the Hessian's OWN noise, measured two independent ways ----
        //
        // (a) the spread between this crate's two Hessian engines, on THIS
        //     geometry: the analytic Hessian against finite differences of the
        //     analytic gradient, both projected the same way.
        let numerical = crate::hessian::numerical_hessian(
            &calculator,
            &relaxed,
            &scf,
            &HessianOptions {
                method: HessianMethod::Numerical,
                ..Default::default()
            },
        )
        .expect("numerical Hessian");
        let numerical_modes = harmonic_modes(&numerical, &relaxed, RigidBodyTreatment::Project)
            .expect("numerical projected modes")
            .vibrational_frequencies_cm();
        let analytic_modes = projected.vibrational_frequencies_cm();
        assert_eq!(numerical_modes.len(), analytic_modes.len());
        let mut engine_spread_cm = 0.0f64;
        for (a, b) in analytic_modes.iter().zip(numerical_modes.iter()) {
            engine_spread_cm = engine_spread_cm.max((a - b).abs());
        }
        // (b) the Weyl bound from the coupling block the projection reports.
        //     `δλ ≤ ‖(1−P)AP‖₂ ≤ ‖(1−P)AP‖_F` and `ω = F√λ`, so
        //     `δω ≤ F²·δλ/(2ω_min)`.
        let coupling = projected.projection.vibrational_coupling_frobenius;
        let omega_min = analytic_modes
            .iter()
            .map(|f| f.abs())
            .fold(f64::INFINITY, f64::min);
        let weyl_cm = FREQUENCY_AU_TO_CM.powi(2) * coupling / (2.0 * omega_min);
        eprintln!(
            "PROJECTION water (relaxed): analytic {:?} vs numerical-engine {:?} cm^-1 -> the \
             HESSIAN's own noise is {engine_spread_cm:.4} cm^-1; the coupling block \
             ||(1-P)AP||_F is {coupling:.3e} Eh/(amu*bohr^2), i.e. a Weyl bound of \
             {weyl_cm:.4} cm^-1 at omega_min {omega_min:.1} cm^-1; the projection moved a \
             genuine frequency by {change:.6} cm^-1",
            analytic_modes
                .iter()
                .map(|f| format!("{f:.2}"))
                .collect::<Vec<_>>(),
            numerical_modes
                .iter()
                .map(|f| format!("{f:.2}"))
                .collect::<Vec<_>>()
        );
        // NON-VACUITY of the measurement: two genuinely different engines were
        // compared (a bit-identical answer would mean one of them was not run),
        // and the measured noise is itself inside the crate's own 5 cm^-1
        // analytic-vs-numerical acceptance, so gating against it has teeth.
        assert!(
            engine_spread_cm > 0.0,
            "the two Hessian engines returned identical spectra; no noise was measured"
        );
        assert!(
            engine_spread_cm < 5.0,
            "the Hessian engines disagree by {engine_spread_cm:.4} cm^-1, above this crate's \
             own 5 cm^-1 acceptance -- the noise measurement itself is unusable"
        );
        assert!(
            omega_min.is_finite() && omega_min > 100.0,
            "vacuous: no genuine mode to convert the coupling bound at ({omega_min})"
        );
        assert!(
            change <= engine_spread_cm,
            "the projection moved a genuine frequency by {change:.6} cm^-1, MORE than the \
             {engine_spread_cm:.6} cm^-1 the Hessian's own two engines disagree by at this \
             geometry -- something other than the projection is wrong"
        );
        assert!(
            change <= weyl_cm,
            "the projection moved a genuine frequency by {change:.6} cm^-1, above the \
             {weyl_cm:.6} cm^-1 its own measured coupling block {coupling:.3e} can explain"
        );
        assert!(
            change < 1.0,
            "a genuine frequency moved by {change:.4} cm^-1 at a stationary geometry, which is \
             more than the Hessian's own numerical noise (the crate's own analytic-vs-numerical \
             engine gate is 5 cm^-1) -- something other than the projection is wrong"
        );

        // ---- the decisive fixture, on REAL g-xTB numbers: a soft REAL mode
        // and an imaginary one, planted at a NON-STATIONARY geometry ----
        //
        // Which geometry this is planted on is the whole argument, so it is
        // worth stating. At the RELAXED geometry the raw rotations sit at
        // 0.7-1.3 cm^-1 (printed above) and "the six smallest |omega| are
        // translation/rotation" happens to be RIGHT — a threshold rule is
        // only ever wrong when there is contamination for it to trip over.
        // Contamination is O(gradient), so it appears the moment the geometry
        // is not a tight minimum, which is the ordinary situation for any
        // Hessian computed at a supplied structure: at the UNRELAXED parity
        // geometry the same three rotations sit at 798/869/970 cm^-1. Planting
        // a 8 cm^-1 vibration and a -350 cm^-1 imaginary mode THERE puts four
        // real modes and three rotations in one band, and the two rules give
        // different answers. The projection is right because it never looks at
        // a frequency; the threshold rule loses BOTH planted modes and
        // promotes two rotations to vibrations.
        let unrelaxed_projected =
            harmonic_modes(&unrelaxed_hessian, &unrelaxed, RigidBodyTreatment::Project)
                .expect("unrelaxed projected modes");
        let mut sqrt_mass = Vec::with_capacity(n);
        for atom in unrelaxed.atoms() {
            let mass = atomic_mass(atom.atomic_number).expect("mass");
            for _ in 0..3 {
                sqrt_mass.push(mass.sqrt());
            }
        }
        let target = |frequency_cm: f64| -> f64 {
            let scaled = frequency_cm / FREQUENCY_AU_TO_CM;
            scaled.signum() * scaled * scaled
        };
        // The stiffest and the softest GENUINE modes (by flag, not position).
        // The update is built from eigenvectors that are orthogonal to the
        // rigid-body subspace, so it cannot touch that subspace: the planted
        // modes are unambiguously vibrations.
        let vibrational: Vec<usize> = (0..n)
            .filter(|k| !unrelaxed_projected.rigid_body[*k])
            .collect();
        let soft_index = *vibrational.first().expect("a genuine mode");
        let stiff_index = *vibrational.last().expect("a genuine mode");
        let mut planted = unrelaxed_hessian.clone();
        for (index, wanted) in [(stiff_index, -350.0f64), (soft_index, 8.0f64)] {
            let shift = target(wanted) - unrelaxed_projected.eigenvalues[index];
            let vector = &unrelaxed_projected.eigenvectors[index];
            for row in 0..n {
                for col in 0..n {
                    planted[(row, col)] +=
                        shift * sqrt_mass[row] * vector[row] * sqrt_mass[col] * vector[col];
                }
            }
        }
        planted.symmetrize();

        let vib_options = VibrationalOptions {
            ir: false,
            raman: false,
            ..Default::default()
        };
        let analysis = vibrational_analysis_with_hessian(
            &calculator,
            &unrelaxed,
            &scf,
            &vib_options,
            planted.clone(),
        )
        .expect("planted analysis");
        let frequencies: Vec<f64> = analysis.modes.iter().map(|m| m.frequency_cm).collect();
        eprintln!(
            "PLANTED water spectrum (projected, cm^-1): {:?}",
            frequencies
                .iter()
                .map(|f| format!("{f:.2}"))
                .collect::<Vec<_>>()
        );
        assert_eq!(analysis.rigid_body.subspace.rank, 6);
        assert_eq!(analysis.modes.iter().filter(|m| m.rigid_body).count(), 6);
        for mode in analysis.modes.iter().filter(|m| m.rigid_body) {
            assert_eq!(mode.frequency_cm.to_bits(), 0.0f64.to_bits());
        }
        let genuine_modes: Vec<&VibrationalMode> =
            analysis.modes.iter().filter(|m| !m.rigid_body).collect();
        assert_eq!(genuine_modes.len(), 3);
        // The imaginary mode is REPORTED, not dropped.
        let imaginary = genuine_modes
            .iter()
            .find(|m| m.frequency_cm < 0.0)
            .expect("the imaginary mode must be reported");
        assert!(
            (imaginary.frequency_cm + 350.0).abs() < 1.0,
            "planted -350 cm^-1, got {:.3}",
            imaginary.frequency_cm
        );
        let soft = genuine_modes
            .iter()
            .find(|m| (m.frequency_cm - 8.0).abs() < 1.0)
            .expect("the 8 cm^-1 soft mode must be reported");
        assert!(!soft.rigid_body);

        // What the abolished rule would have returned. It has to be applied to
        // the spectrum it was ever applied to — the UNPROJECTED one; running
        // it on the projected spectrum would be circular, since that one
        // already has its six exact zeros.
        let raw_planted = harmonic_modes(&planted, &unrelaxed, RigidBodyTreatment::Keep)
            .expect("raw planted modes");
        let mut by_magnitude = raw_planted.frequencies_cm.clone();
        by_magnitude.sort_by(|a, b| a.abs().total_cmp(&b.abs()));
        let threshold_rule_vibrations: Vec<f64> = {
            let mut kept = by_magnitude[6..].to_vec();
            kept.sort_by(|a, b| a.total_cmp(b));
            kept
        };
        eprintln!(
            "PLANTED water spectrum (unprojected, cm^-1): {:?}; the abolished 'smallest six \
             are T/R' rule keeps {:?}",
            raw_planted
                .frequencies_cm
                .iter()
                .map(|f| format!("{f:.2}"))
                .collect::<Vec<_>>(),
            threshold_rule_vibrations
                .iter()
                .map(|f| format!("{f:.2}"))
                .collect::<Vec<_>>()
        );
        // NON-VACUITY of the fixture: the raw spectrum must really carry the
        // rotational contamination, or the rule below has nothing to trip on.
        let contaminated = raw_planted
            .frequencies_cm
            .iter()
            .filter(|f| f.abs() > 500.0 && f.abs() < 1200.0)
            .count();
        assert!(
            contaminated >= 3,
            "the fixture has no rotational contamination to trap the threshold rule: {:?}",
            raw_planted.frequencies_cm
        );
        // It loses the soft REAL mode ...
        assert!(
            !threshold_rule_vibrations
                .iter()
                .any(|f| (f - 8.0).abs() < 1.0),
            "the threshold rule was supposed to swallow the 8 cm^-1 vibration: \
             {threshold_rule_vibrations:?}"
        );
        // ... and the imaginary one ...
        assert!(
            !threshold_rule_vibrations.iter().any(|f| *f < -100.0),
            "the threshold rule was supposed to swallow the imaginary mode: \
             {threshold_rule_vibrations:?}"
        );
        // ... and it promotes a ROTATION to a vibration in their place.
        assert!(
            threshold_rule_vibrations
                .iter()
                .any(|f| *f > 500.0 && *f < 1200.0),
            "the threshold rule was supposed to promote a rotation: \
             {threshold_rule_vibrations:?}"
        );
    }

    /// The 2n+1 routing gate: with Raman now analytic on the water path, the
    /// `dα/dR` tensor and the per-mode Raman activities / depolarization
    /// ratios must be unchanged against the retired geometry-difference
    /// route to ≤ 1e-4 relative (the measured change is printed).
    #[test]
    fn analytic_raman_routing_leaves_the_water_spectrum_unchanged() {
        let calculator =
            GxtbCalculator::new(ParameterStore::from_path("data/parameters").expect("parameters"));
        let options = GeneratedScfOptions::default();
        let molecule = water();
        let vib = VibrationalOptions {
            ir: false,
            raman: true,
            ..Default::default()
        };
        let analysis = vibrational_analysis(&calculator, &molecule, &options, &vib)
            .expect("vibrational analysis (analytic Raman)");
        let analytic = analysis.dalpha_dr.as_ref().expect("analytic dα/dR");
        let fd =
            dalpha_from_displaced_polarizabilities(&calculator, &molecule, &options, vib.step_bohr)
                .expect("FD dα/dR");
        let n = 3 * molecule.len();

        // Tensor change.
        let mut worst_rel = 0.0_f64;
        let mut scale = 0.0_f64;
        for i in 0..n {
            for a in 0..3 {
                for b in 0..3 {
                    let reference = analytic[i][a][b];
                    scale = scale.max(reference.abs());
                    if reference.abs() > 1.0e-3 {
                        worst_rel =
                            worst_rel.max((reference - fd[i][a][b]).abs() / reference.abs());
                    }
                }
            }
        }

        // Spectrum change: the SAME mode contraction on both tensors.
        let mut inverse_sqrt_mass = Vec::with_capacity(n);
        for atom in molecule.atoms() {
            let mass = atomic_mass(atom.atomic_number).expect("mass");
            for _ in 0..3 {
                inverse_sqrt_mass.push(1.0 / mass.sqrt());
            }
        }
        let activity = |dalpha: &[[[f64; 3]; 3]], mode: &VibrationalMode| -> (f64, f64) {
            let mut alpha_q = [[0.0; 3]; 3];
            for i in 0..n {
                let weight = if mode.rigid_body {
                    0.0
                } else {
                    mode.displacement[i / 3][i % 3] * inverse_sqrt_mass[i]
                };
                for row in 0..3 {
                    for col in 0..3 {
                        alpha_q[row][col] += dalpha[i][row][col] * weight;
                    }
                }
            }
            let a_iso = (alpha_q[0][0] + alpha_q[1][1] + alpha_q[2][2]) / 3.0;
            let gamma2 = 0.5
                * ((alpha_q[0][0] - alpha_q[1][1]).powi(2)
                    + (alpha_q[1][1] - alpha_q[2][2]).powi(2)
                    + (alpha_q[2][2] - alpha_q[0][0]).powi(2))
                + 3.0
                    * (avg_offdiag(&alpha_q, 0, 1).powi(2)
                        + avg_offdiag(&alpha_q, 1, 2).powi(2)
                        + avg_offdiag(&alpha_q, 2, 0).powi(2));
            let activity = (45.0 * a_iso * a_iso + 7.0 * gamma2) * BOHR4_TO_ANG4;
            let denominator = 45.0 * a_iso * a_iso + 4.0 * gamma2;
            let depol = if denominator > 1.0e-30 {
                3.0 * gamma2 / denominator
            } else {
                0.0
            };
            (activity, depol)
        };
        let mut worst_activity = 0.0_f64;
        let mut worst_depol = 0.0_f64;
        for mode in analysis.modes.iter().filter(|mode| !mode.rigid_body) {
            let (act_analytic, depol_analytic) = activity(analytic, mode);
            let (act_fd, depol_fd) = activity(&fd, mode);
            let reported = mode.raman_activity_a4_amu.expect("Raman activity");
            assert!(
                (reported - act_analytic).abs() <= 1.0e-10 * reported.abs().max(1.0),
                "the reported activity is not the analytic-tensor contraction"
            );
            eprintln!(
                "vibrational Raman routing: {:.1} cm^-1 activity analytic {act_analytic:.6} vs \
                 FD {act_fd:.6}; depol {depol_analytic:.6} vs {depol_fd:.6}",
                mode.frequency_cm
            );
            worst_activity =
                worst_activity.max((act_analytic - act_fd).abs() / act_fd.abs().max(1.0e-3));
            worst_depol = worst_depol.max((depol_analytic - depol_fd).abs());
        }
        eprintln!(
            "vibrational Raman routing: dα/dR max {scale:.4e}, worst rel change {worst_rel:.3e}; \
             activity rel change {worst_activity:.3e}; depolarization change {worst_depol:.3e}"
        );
        assert!(scale > 1.0e-2, "vacuous");
        assert!(worst_rel <= 1.0e-4, "dα/dR changed by {worst_rel:.3e}");
        assert!(
            worst_activity <= 1.0e-4,
            "Raman activity changed by {worst_activity:.3e}"
        );
        assert!(
            worst_depol <= 1.0e-4,
            "depolarization changed by {worst_depol:.3e}"
        );
    }

    /// Cross-check the production APT (field-differenced analytic gradient)
    /// against the OTHER mixed second derivative: the geometry-differenced
    /// dipole `dμ/dR`. Independent code paths; the agreement is limited by
    /// the dipole route's LINEAR sensitivity to SCF convergence error
    /// (measured ~3e-5..7e-5 at the default thresholds — the reason the
    /// field route IS the production one).
    #[test]
    fn apt_field_route_matches_geometry_dipole_route() {
        let calculator =
            GxtbCalculator::new(ParameterStore::from_path("data/parameters").expect("parameters"));
        let options = GeneratedScfOptions::default();
        let molecule = water();
        let apt = apt_from_field_gradients(&calculator, &molecule, &options, 2.0e-3)
            .expect("field-route APT");

        let step = 1.0e-3;
        for coordinate in 0..3 * molecule.len() {
            let dipole_at = |sign: f64| -> [f64; 3] {
                let atom = coordinate / 3;
                let axis = coordinate % 3;
                let mut atoms = molecule.atoms().to_vec();
                atoms[atom].position[axis] += sign * step;
                let shifted = Molecule::new(atoms, 0).expect("geometry");
                let mut opts = options.clone();
                opts.include_derivative_buffers = false;
                calculator
                    .calculate_with_generated_scf(&shifted, opts)
                    .expect("dipole")
                    .dipole
                    .expect("water is molecular, so it has a length-gauge dipole")
            };
            let plus = dipole_at(1.0);
            let minus = dipole_at(-1.0);
            for component in 0..3 {
                let geometry_route = (plus[component] - minus[component]) / (2.0 * step);
                let delta = (apt[coordinate][component] - geometry_route).abs();
                assert!(
                    delta < 2.0e-4,
                    "APT route mismatch at coordinate {coordinate} component {component}: \
                     {delta:.3e}"
                );
            }
        }
    }

    #[test]
    fn spectral_response_uses_the_requested_residual_acceptance() {
        let calculator = GxtbCalculator::new(ParameterStore::from_path("data/parameters").unwrap());
        let molecule = water();
        let scf = GeneratedScfOptions::default();
        let options = VibrationalOptions {
            ir: true,
            raman: false,
            ..Default::default()
        };
        let strict = ResponseSolverConfig {
            max_iterations: 1,
            ..Default::default()
        };
        let capped =
            vibrational_analysis_with_solver(&calculator, &molecule, &scf, &options, &strict)
                .unwrap();
        assert!(!capped.converged && capped.max_residual > strict.accept_residual);

        let relaxed = ResponseSolverConfig {
            accept_residual: 10.0,
            ..strict
        };
        let accepted =
            vibrational_analysis_with_solver(&calculator, &molecule, &scf, &options, &relaxed)
                .unwrap();
        assert!(accepted.converged, "{:?}", accepted.warnings);
        assert!(
            accepted.max_residual > relaxed.tolerance
                && accepted.max_residual <= relaxed.accept_residual
        );
        assert!(
            accepted
                .warnings
                .iter()
                .any(|line| line.contains("[cpscf]"))
        );
        assert_eq!(accepted.apt, capped.apt);
    }

    /// design §2.2 convergence-report policy, end to end through
    /// `VibrationalAnalysis`: an artificially capped CPHF solve (one
    /// iteration -- the same recipe `hessian::api_tests` and
    /// `relaxed_total`'s own convergence-policy test use) must reach
    /// `VibrationalAnalysis.converged = false`, taken from
    /// `HessianReport.converged` via `vibrational_analysis_from_hessian_report`
    /// -- NOT recovered by grepping the merged warning lines for "[cpscf]",
    /// which is the string-match this change replaces. The converse (a real
    /// `analytic_hessian_report` on the SAME molecule/options, through the
    /// full public `vibrational_analysis` entry) must show `converged = true`
    /// with no warnings, so this gate cannot pass by reporting `false`
    /// unconditionally.
    #[test]
    fn hessian_report_convergence_verdict_propagates_to_vibrational_analysis() {
        use crate::response::perturbation::Provenance;
        let calculator =
            GxtbCalculator::new(ParameterStore::from_path("data/parameters").expect("parameters"));
        let molecule = water();
        let scf_options = GeneratedScfOptions::default();
        // IR/Raman off: isolate the Hessian-level verdict from the (still
        // untyped, out-of-this-task's-ownership) `response::apt` capture path.
        let vib_options = VibrationalOptions {
            ir: false,
            raman: false,
            ..Default::default()
        };

        let capped_report = crate::hessian::analytic_hessian_report_with_solver(
            &calculator,
            &molecule,
            &scf_options,
            &crate::response::ResponseSolverConfig {
                max_iterations: 1,
                ..crate::response::ResponseSolverConfig::default()
            },
        )
        .expect("an unconverged-but-finite Hessian report is returned, not an error");
        assert!(!capped_report.converged, "expected an unconverged report");
        assert!(
            matches!(capped_report.provenance, Provenance::Unconverged { .. }),
            "{:?}",
            capped_report.provenance
        );
        let capped_analysis = vibrational_analysis_from_hessian_report(
            &calculator,
            &molecule,
            &scf_options,
            &vib_options,
            capped_report,
        )
        .expect("vibrational analysis from an unconverged Hessian report");
        assert!(
            !capped_analysis.converged,
            "the Hessian's non-convergence must propagate to VibrationalAnalysis.converged"
        );
        assert!(
            capped_analysis
                .warnings
                .iter()
                .any(|line| line.contains("[cpscf]")),
            "{:?}",
            capped_analysis.warnings
        );

        // NON-VACUITY: the production defaults on the SAME molecule/options,
        // through the full PUBLIC `vibrational_analysis` entry, must converge
        // cleanly.
        let clean_analysis =
            vibrational_analysis(&calculator, &molecule, &scf_options, &vib_options)
                .expect("vibrational analysis");
        assert!(clean_analysis.converged, "expected a converged analysis");
        assert!(
            clean_analysis.warnings.is_empty(),
            "{:?}",
            clean_analysis.warnings
        );
    }
}
