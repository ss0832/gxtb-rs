// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Report-level drivers for the periodic electric-field response observables
//! (design §6): `ε∞`, the first-principles Born charges `Z*` and the
//! Berry-phase macroscopic polarization.
//!
//! # Why this module exists
//!
//! [`super::field`] and [`super::berry`] take a **converged BvK supercell
//! state** plus its replication factors, not a primitive [`Molecule`]. That is
//! the right library shape — the representative-independence gate reuses one
//! state for several calls — but it is not a shape a CLI flag, a
//! `#[pyfunction]` or an ASE property can wrap in one line: each surface would
//! have to build the supercell, choose the SCF options, run the SCF, and then
//! decide for itself which diagnostics cross a threshold. That is exactly the
//! drift design §11c forbids, so the driver lives here and the three surfaces
//! are thin wrappers over ONE function each:
//!
//! | observable | driver | registry row |
//! | --- | --- | --- |
//! | `ε∞` | [`dielectric_tensor_report`] | `dielectric-tensor` |
//! | `Z*` (d/dk-DFPT) | [`born_charges_dfpt_report`] | `born-charges-dfpt` |
//! | `P` (Wilson loop) | [`berry_polarization_report`] | `berry-polarization` |
//!
//! Every report carries `converged`, `provenance`, `messages` and `warnings`
//! built through [`ReportLog`], so the CLI prints the same lines Python and
//! ASE read as structured fields.
//!
//! # The convergence contract (design §2.2)
//!
//! `converged` is the AND of the **SCC** fixed point and every linear-response
//! solve behind the number. `provenance` is propagated, never laundered: the
//! `F_R` displacement columns and the AES field-channel derivative are
//! analytic under PBC since the periodic AES F_R ledger item closed, so
//! [`BornChargesDfptReport::provenance`] reads [`Provenance::Analytic`] for a
//! converged run; under the `DIAG_PERIODIC_AES_FR_FD` A/B switch the retired
//! FD rows return, it reads [`Provenance::FiniteDifference`], and the
//! surfaces say so.
//!
//! # `ε∞` here is NOT `--nac-epsilon`
//!
//! [`dielectric_tensor_report`] is the FIRST-PRINCIPLES `ε∞` of the `d/dk`
//! response. The phonon band path's non-analytic correction
//! (`--nac`/`--nac-epsilon`, [`crate::phonon::band`]) still takes `ε∞` as an
//! INPUT from the caller and does **not** consume this tensor. The two are
//! unrelated today; feeding one into the other is a separate decision that has
//! not been taken.

use crate::calculator::GxtbCalculator;
use crate::error::{GxtbError, Result};
use crate::features::ReportLog;
use crate::integrals::{GeneratedScfOptions, GeneratedScfState};
use crate::molecule::Molecule;
use crate::response::ResponseSolverConfig;
use crate::response::perturbation::Provenance;

use super::berry::BerryPolarization;
use super::field::{BornCharges, DielectricResponse};
use super::field_beta::PeriodicHyperpolarizability;
use super::field_q::DielectricAtQ;

// ---------------------------------------------------------------------------
// WARNING thresholds
//
// These are REPORTING thresholds, not gates: nothing here refuses a result,
// and none of them replaces a physics gate. The physics is gated where it
// always was — `tests/phonon_structures_polar.rs` asserts the acoustic sum
// rule, the `ε∞` symmetry and positive definiteness on wurtzite ZnO, and
// `tests/phonon_structures.rs` the Berry-vs-`d/dk` cross-check — and each
// constant below sits ORDERS above what those fixtures and the cheap H2 cell
// measure, so a warning means something changed rather than that a tolerance
// was tuned. The calibration measurement is quoted with each one.
// ---------------------------------------------------------------------------

/// Largest `|ε_αβ − ε_βα|` (dimensionless) reported without a warning. `ε∞`
/// is a second energy derivative and is symmetric by construction; anything
/// above this is a solver or assembly fault, not a physical anisotropy.
///
/// Calibration: `1.27e-18` on H2 in a 3.2 Å cubic box `[1,1,1]`,
/// `0` on the 7 Å cell — twelve orders of margin.
pub const EPSILON_ASYMMETRY_WARN: f64 = 1.0e-6;

/// Largest `|Ω − Ωᴴ|` reported without a warning. The field operator is
/// Hermitian by the `∂_kS = i(Xᴴ − X)` identity (design §6), so this measures
/// the `d/dk` construction rather than the physics.
///
/// Calibration: `2.22e-16` on H2 / 3.2 Å `[1,1,1]`, `1.11e-16`
/// on the 7 Å cell — machine precision, eight orders below the threshold.
pub const OPERATOR_HERMITICITY_WARN: f64 = 1.0e-8;

/// Largest acoustic-sum-rule residual `|Σ_κ Z*_κ|` (electrons) reported
/// without a warning. The ASR is exact for an exact response; the residual is
/// the k grid's and the solver's, and `tests/phonon_structures_polar.rs`
/// gates the physics at `1e-5` on wurtzite ZnO. This is the SURFACE
/// threshold — deliberately looser, because a user's own torus may be much
/// coarser than the gated fixture's, and a WARNING on every coarse run would
/// be noise rather than information.
///
/// Calibration: `5.3e-14 e` on H2 / 3.2 Å `[1,1,1]`, `1.4e-8 e`
/// on water in a 6.0×6.1×6.2 Å cell — the polar case is the one that sets the
/// scale, and it is five orders below.
pub const SUM_RULE_WARN: f64 = 1.0e-3;

/// Largest `|Σ_k w_k Im Tr_occ Ω^{(u)}|` reported without a warning: the grid
/// residue of `∮ ∂_k(·) dk = 0`, exact only in the dense-k limit.
///
/// Calibration: exactly `0` on both H2 / 3.2 Å and the water
/// cell at `[1,1,1]`. That is a WEAK calibration — neither fixture produces a
/// nonzero residue, so this threshold is bounded from below by nothing
/// measured and is set at the crate's usual "a converged identity" scale. It
/// is a report, not a gate.
pub const GRID_RESIDUE_WARN: f64 = 1.0e-6;

/// Largest `|1 − |det M_j||` over the Wilson-loop links reported without a
/// warning. The REFUSAL is [`super::berry::MINIMUM_LINK_MODULUS`] (`0.1`,
/// i.e. a deficit of `0.9`); this says the string is coarse long before it
/// becomes meaningless.
///
/// Calibration: `8.2e-2` on H2 / 3.2 Å with a three-point string
/// — a genuinely coarse loop that is still followed, and the threshold sits a
/// factor of three above it and a factor of 3.6 below the refusal.
pub const LINK_DEFICIT_WARN: f64 = 0.25;

/// Which `Z*` a Born-charge result came from.
///
/// The two routes are DIFFERENT OBJECTS, not two estimates of one number, and
/// the surfaces let a caller pick — so every result says which one it is
/// rather than leaving the caller to remember what they asked for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BornChargeSource {
    /// [`crate::phonon::nac::model_born_charges`] — the MODEL `Z_model`
    /// (static Mulliken + the supercell-CPHF charge-flow term). The default
    /// everywhere, and the object `--nac` consumes.
    Model,
    /// [`super::field::born_effective_charges`] — the FIRST-PRINCIPLES `d/dk`
    /// DFPT `Z*` of design §6.
    Dfpt,
}

impl BornChargeSource {
    /// The surface spelling (`"model"` / `"dfpt"`), as the CLI flag value,
    /// the Python `source=` keyword and the `source` field of every result.
    pub fn as_str(&self) -> &'static str {
        match self {
            BornChargeSource::Model => "model",
            BornChargeSource::Dfpt => "dfpt",
        }
    }

    /// Parse a surface spelling, with a typed refusal naming both options.
    pub fn parse(value: &str) -> Result<Self> {
        match value {
            "model" => Ok(BornChargeSource::Model),
            "dfpt" => Ok(BornChargeSource::Dfpt),
            other => Err(GxtbError::InvalidInput(format!(
                "unknown Born-charge source {other:?}: use 'model' (the default \
                 Z_model of phonon::nac, which --nac consumes) or 'dfpt' (the \
                 first-principles d/dk response of design §6)"
            ))),
        }
    }
}

/// The first-principles `ε∞` of one primitive cell, with its diagnostics.
#[derive(Clone, Debug)]
pub struct DielectricReport {
    /// The library result, verbatim (`polarizability`, `epsilon_infinity`,
    /// `volume`, `boundary`, `operator_hermiticity`, …).
    pub response: DielectricResponse,
    /// The BvK replication the response was solved on. `ε∞` converges to its
    /// dense-`k` limit IN THIS NUMBER (measured on NaCl: `95` on `[1,1,1]`,
    /// `12` on `[3,1,1]`), so it is part of the result rather than a call
    /// detail.
    pub replication: [usize; 3],
    /// Largest `|ε_αβ − ε_βα|`.
    pub asymmetry: f64,
    /// Smallest eigenvalue of the symmetrized `ε∞`.
    pub minimum_eigenvalue: f64,
    /// The SCC fixed point AND every field solve converged (design §2.2).
    pub converged: bool,
    /// The response's provenance, ANDed with the SCC's convergence.
    pub provenance: Provenance,
    /// Every line the CLI prints, in order.
    pub messages: Vec<String>,
    /// The subset that crossed a threshold (includes the `WARNING [cpscf]`
    /// lines verbatim).
    pub warnings: Vec<String>,
}

/// The first-principles `Z*` of one primitive cell, with its diagnostics.
#[derive(Clone, Debug)]
pub struct BornChargesDfptReport {
    /// The library result, verbatim (`tensors`, `frozen`, `ionic`,
    /// `sum_rule_residual`, `grid_residue`, …).
    pub charges: BornCharges,
    /// Which route produced it — always [`BornChargeSource::Dfpt`] here; the
    /// field exists so a caller that selected the route by string can read
    /// back what it got.
    pub source: BornChargeSource,
    /// The BvK replication the response was solved on.
    pub replication: [usize; 3],
    /// Largest `|Z* − Z*_frozen|` over the atoms: the size of the SOLVED
    /// orbital response, i.e. what an implementation without a response would
    /// silently omit.
    pub response_size: f64,
    /// The SCC fixed point AND every displacement solve converged.
    pub converged: bool,
    /// The charges' provenance: [`Provenance::Analytic`] for a converged run,
    /// [`Provenance::FiniteDifference`] only under the
    /// `DIAG_PERIODIC_AES_FR_FD` switch — propagated, never laundered.
    pub provenance: Provenance,
    /// Every line the CLI prints, in order.
    pub messages: Vec<String>,
    /// The subset that crossed a threshold.
    pub warnings: Vec<String>,
}

/// The Berry-phase (Wilson-loop) macroscopic polarization of one primitive
/// cell — **defined only modulo the polarization quantum `a_α/V`**.
///
/// The absolute value is meaningful only as a DIFFERENCE along an adiabatic
/// path, reduced to the nearest quantum
/// ([`BerryPolarization::difference`]). [`Self::polarization`] therefore
/// carries `quantum`, `sampled` and `determined` beside `total`, and there is
/// deliberately no "reduce to the first branch" convenience anywhere on any
/// surface: it would hide the multivaluedness behind a plausible number.
#[derive(Clone, Debug)]
pub struct BerryPolarizationReport {
    /// The library result, verbatim (`electronic`, `ionic`, `atomic_dipole`,
    /// `total`, `phase`, `quantum`, `string_length`, `sampled`,
    /// `determined`, `worst_link_deficit`).
    pub polarization: BerryPolarization,
    /// The BvK replication the strings ran on. A lattice direction with fewer
    /// than three divisions carries NO string
    /// ([`BerryPolarization::sampled`]).
    pub replication: [usize; 3],
    /// Primitive cell volume (bohr³) — the `1/V` of the quantum.
    pub volume: f64,
    /// The SCC fixed point converged. There is no linear-response solve on
    /// this route: the Wilson loop reads the converged ground state only, so
    /// this flag IS the SCF's.
    pub converged: bool,
    /// [`Provenance::Analytic`] when the SCC converged; the ground-state
    /// route has no finite-difference ingredient.
    pub provenance: Provenance,
    /// Every line the CLI prints, in order.
    pub messages: Vec<String>,
    /// The subset that crossed a threshold — including "direction α carries
    /// no string" and "component α is not determined".
    pub warnings: Vec<String>,
}

/// The column header of every 3×3 tensor this module prints: the nine
/// components in row-major order, `αβ` with `α` the polarization (or field)
/// index and `β` the displacement (or field) index.
///
/// Public because `src/cli.rs` prints the MODEL Born charges of
/// [`crate::phonon::nac`] in the same table, and two hand-aligned copies of a
/// column header drift.
pub const TENSOR_HEADER: &str = "         xx          xy          xz          yx          yy          yz    \
     \x20     zx          zy          zz";

/// All NINE components of a `[[f64; 3]; 3]`, row-major.
///
/// Nine, not the six of a symmetric tensor: `Z*` is NOT symmetric in general
/// (`∂μ_α/∂u_β ≠ ∂μ_β/∂u_α` — measured `Z*_xz = −0.351 e` against
/// `Z*_zx` on wurtzite ZnO), so folding the off-diagonals into their symmetric
/// part would DELETE the part of the answer a polar crystal is interesting
/// for. `ε∞` is symmetric by construction and prints the same way; its
/// asymmetry is reported separately as a diagnostic rather than hidden by the
/// formatter.
fn tensor_line(tensor: &[[f64; 3]; 3]) -> String {
    let mut out = String::with_capacity(9 * 12);
    for row in tensor {
        for value in row {
            out.push_str(&format!("{value:11.6} "));
        }
    }
    out.trim_end().to_string()
}

/// The converged BvK supercell state every driver here starts from.
///
/// Refuses a molecule and a reduced-periodicity cell BEFORE the SCF: all
/// three observables normalize by `1/V` over a 3D cell (`ε∞ = 1 + 4πα/V`, the
/// polarization quantum `a/V`), which a slab or a chain does not have — the
/// same argument `--gruneisen` and the elastic family are refused under.
pub(crate) fn supercell_state(
    calculator: &GxtbCalculator,
    primitive: &Molecule,
    replication: [usize; 3],
    scf_options: &GeneratedScfOptions,
    feature: &str,
) -> Result<(
    crate::phonon::supercell::Supercell,
    GeneratedScfState,
    GeneratedScfOptions,
)> {
    let cell = primitive.cell().ok_or_else(|| {
        GxtbError::InvalidInput(format!(
            "{feature} needs periodic input (a cell): it is a property of a lattice, \
             and its 1/V normalization has no molecular limit"
        ))
    })?;
    crate::periodic::reduced::require_bulk(cell, feature)?;
    if replication.contains(&0) {
        return Err(GxtbError::InvalidInput(format!(
            "{feature}: the BvK replication must be positive in every direction, got \
             {replication:?}"
        )));
    }
    let supercell = crate::phonon::supercell::build_supercell(primitive, replication)?;
    let mut options = super::ground_state::bloch_reference_options(
        &supercell.molecule,
        replication,
        crate::nn::path::fitted(scf_options, &supercell.molecule)?,
    );
    // The `d/dk` stack reads `∂S/∂R` and the `F_R` columns off the state.
    options.include_derivative_buffers = true;
    let state = calculator.generate_scf_state(&supercell.molecule, options.clone())?;
    Ok((supercell, state, options))
}

/// Fold the SCC fixed point into a report's verdict.
///
/// design §2.2: a response built on a density that never converged is not an
/// analytic derivative of anything, so the SCC flag ANDs into `converged` and
/// downgrades the provenance — a solver that converged against the WRONG
/// operator would otherwise report `Analytic`.
///
/// **This is a guard, not a live path today.**
/// [`crate::calculator::GxtbCalculator::generate_scf_state`] currently
/// REFUSES an unconverged SCC outright ("generated restricted SCF did not
/// converge in N cycles"), so `state.scc_converged` is `true` whenever a
/// driver here gets far enough to call this. It is kept because the flag is
/// public and the refusal is the SCF path's policy rather than this module's:
/// if that ever softens to "return it flagged", the three reports must not
/// start claiming an analytic derivative of an unconverged density. The
/// artificially-capped gate in `tests/dfpt_report_surface.rs` therefore drives
/// the RESPONSE solver, which is the iterative stage these observables own.
fn absorb_scc(
    state: &GeneratedScfState,
    converged: bool,
    provenance: Provenance,
    residual: f64,
    iterations: usize,
    log: &mut ReportLog,
) -> (bool, Provenance) {
    if state.scc_converged {
        return (converged, provenance);
    }
    log.warn(format!(
        "WARNING [scf] the SCC fixed point was NOT reached in {} cycles; every number \
         below is a derivative of an unconverged density",
        state.scc_cycles
    ));
    (
        false,
        // ONE mapping point (design §2.2; an audit): an unconverged
        // solve is `Unconverged` whatever its ingredients' provenance was — the
        // hand-written arm this replaces kept `FiniteDifference` and lost the
        // unconverged signal on the FD route.
        Provenance::from_convergence_with(provenance, false, residual, iterations),
    )
}

/// The FIRST-PRINCIPLES high-frequency dielectric tensor `ε∞` of one
/// primitive cell, by the `d/dk`-DFPT route of design §6.
///
/// Three field response solves on the `k`-stacked Sternheimer system give
/// `α^cell = −∂²E/∂F∂F` per primitive cell, and `ε∞ = 1 + (4π/V) α^cell`.
///
/// **This is not `--nac-epsilon`.** The phonon band path's non-analytic
/// (LO–TO) correction takes `ε∞` from the CALLER and does not consume this
/// tensor; the two are unrelated in v0.4.0. Feeding this one into the band
/// path is a separate decision that has not been taken, so nothing here does
/// it silently.
///
/// `ε∞` converges to its dense-`k` limit in `replication`, not in the SCF's
/// own k grid: on NaCl it measures `95` at `[1,1,1]` and `12` at `[3,1,1]`.
/// [`DielectricReport::replication`] therefore travels with the number.
pub fn dielectric_tensor_report(
    calculator: &GxtbCalculator,
    primitive: &Molecule,
    scf_options: &GeneratedScfOptions,
    replication: [usize; 3],
    config: &ResponseSolverConfig,
) -> Result<DielectricReport> {
    let (supercell, mut state, options) = supercell_state(
        calculator,
        primitive,
        replication,
        scf_options,
        "the first-principles dielectric tensor",
    )?;
    // The reference decides the route, not the caller: an OPEN-SHELL state
    // goes through the per-spin `KPair` stack and the coupled UCPHF kernel of
    // periodic open-shell response (`dfpt::field_unrestricted`), a closed-shell one through the
    // restricted stack. Both return the SAME `DielectricResponse`, so the
    // three surfaces are unchanged and no flag selects a reference.
    let open_shell = state.electronic_state.alpha_density.is_some();
    let response = if open_shell {
        super::field_unrestricted::unrestricted_dielectric_response(
            &mut state,
            &supercell.molecule,
            replication,
            &options,
            config,
            None,
        )?
    } else {
        super::field::dielectric_response(
            &mut state,
            &supercell.molecule,
            replication,
            &options,
            config,
            None,
        )?
    };
    let asymmetry = response.epsilon_asymmetry();
    let minimum_eigenvalue = response.epsilon_minimum_eigenvalue()?;

    let mut log = ReportLog::new();
    log.say(String::new());
    log.say(format!(
        "First-principles dielectric tensor (d/dk-DFPT, design §6) on a {}x{}x{} BvK torus, \
         {} reference",
        replication[0],
        replication[1],
        replication[2],
        if open_shell {
            "COLLINEAR OPEN-SHELL (periodic open-shell response: per-spin k stack, coupled UCPHF kernel)"
        } else {
            "closed-shell"
        }
    ));
    log.say(format!(
        "  primitive cell volume {:.6} bohr^3, boundary {:?}",
        response.volume, response.boundary
    ));
    log.say(format!("             {TENSOR_HEADER}"));
    log.say(format!(
        "  alpha^cell {}   (bohr^3)",
        tensor_line(&response.polarizability)
    ));
    log.say(format!(
        "  eps_inf    {}",
        tensor_line(&response.epsilon_infinity)
    ));
    log.say(format!(
        "  symmetry |eps - eps^T| {asymmetry:.3e}, min eig(eps) {minimum_eigenvalue:.6}, \
         |Omega - Omega^H| {:.3e}, Im b(T)/|b(T)| {:.3e}",
        response.operator_hermiticity, response.real_space_imaginary
    ));
    log.say(
        "  NOTE eps_inf here is NOT --nac-epsilon: the phonon band path takes eps_inf as \
         an INPUT and does not consume this tensor."
            .to_string(),
    );
    for line in &response.warnings {
        log.warn(line.clone());
    }
    if !(asymmetry <= EPSILON_ASYMMETRY_WARN) {
        log.warn(format!(
            "WARNING [dielectric] eps_inf is asymmetric by {asymmetry:.3e} (threshold \
             {EPSILON_ASYMMETRY_WARN:.0e}); a second energy derivative is symmetric by \
             construction, so this is an assembly or solver fault, not anisotropy"
        ));
    }
    if !(minimum_eigenvalue > 0.0) {
        log.warn(format!(
            "WARNING [dielectric] the symmetrized eps_inf is NOT positive definite \
             (smallest eigenvalue {minimum_eigenvalue:.6}); the response is unphysical \
             on this torus"
        ));
    }
    if !(response.operator_hermiticity <= OPERATOR_HERMITICITY_WARN) {
        log.warn(format!(
            "WARNING [dielectric] the field operator Omega is non-Hermitian by {:.3e} \
             (threshold {OPERATOR_HERMITICITY_WARN:.0e}); the d/dk identity \
             dS/dk = i(X^H - X) is not holding on this grid",
            response.operator_hermiticity
        ));
    }
    let (converged, provenance) = absorb_scc(
        &state,
        response.converged,
        response.provenance,
        response.residual,
        response.iterations,
        &mut log,
    );
    log.say(format!(
        "  converged {converged}, worst relative CG residual {:.3e}, {} operator \
         applications, provenance {provenance:?}",
        response.residual, response.iterations
    ));
    let (messages, warnings) = log.into_parts();
    Ok(DielectricReport {
        response,
        replication,
        asymmetry,
        minimum_eigenvalue,
        converged,
        provenance,
        messages,
        warnings,
    })
}

/// The periodic first hyperpolarizability `β^cell` of one primitive cell with
/// its grid diagnostics, the CLI lines it prints and the design §2.2 report
/// ([`periodic_beta_report`]).
#[derive(Clone, Debug)]
pub struct PeriodicBetaReport {
    /// The library result, verbatim (`tensor`, `covariant`, `polarizability`,
    /// `interchange_residue`, …).
    pub beta: PeriodicHyperpolarizability,
    /// The BvK replication the legs were solved on. `β^cell` converges to its
    /// dense-`k` limit IN THIS NUMBER, and the interchange residue (theory
    /// (23.15)) is the number that says how far it is from that limit.
    pub replication: [usize; 3],
    /// The SCC fixed point AND every field solve converged (design §2.2).
    pub converged: bool,
    /// The response's provenance, ANDed with the SCC's convergence.
    pub provenance: Provenance,
    /// Every line the CLI prints, in order.
    pub messages: Vec<String>,
    /// The subset that crossed a threshold (includes the `WARNING [cpscf]`
    /// lines verbatim).
    pub warnings: Vec<String>,
}

/// The interchange residue above which `β^cell` is reported as NOT converged
/// in its replication (theory §23.8): the symmetric and Hellmann–Feynman
/// discretizations then differ by more than this fraction of the tensor.
pub const BETA_INTERCHANGE_RESIDUE_WARN: f64 = 1.0e-2;

/// The periodic first hyperpolarizability `β^cell = −∂³E/∂F∂F∂F` per
/// PRIMITIVE cell by the symmetric 2n+1 route on the Bloch `k` stack
/// (theory §23, periodic β): three field legs (shared with `ε∞`), the
/// covariant `i∂_k` leg in closed form, six third-kernel evaluations on the
/// supercell. No second-order solve.
///
/// `β^cell` converges to its dense-`k` limit in `replication`, and the
/// interchange residue of theory (23.15) — the exact difference between this
/// tensor and its Hellmann–Feynman partner on the same grid, a quadrature
/// residue of the BvK grid that vanishes on every diagonal component and in
/// the dense-`k` limit — travels with the number and raises a WARNING above
/// [`BETA_INTERCHANGE_RESIDUE_WARN`] of `max |β|`.
///
/// The reference decides the route: a collinear OPEN-SHELL cell goes through
/// the per-spin assembly on the periodic open-shell response `k` stack
/// (`dfpt::field_beta_unrestricted`, open-shell periodic β), a closed-shell one
/// through the restricted assembly; both return the same tensor type and the
/// report's first line says which ran.
///
/// # Errors
/// A molecule or a reduced-dimensional cell (the `1/V` normalization has no
/// molecular limit), a smeared filling, a reduced `k` grid, a metallic `k`
/// point, any solver or kernel failure. An unconverged solve is NOT an error:
/// the result carries `converged = false` and the `Unconverged` provenance
/// (design §2.2).
pub fn periodic_beta_report(
    calculator: &GxtbCalculator,
    primitive: &Molecule,
    scf_options: &GeneratedScfOptions,
    replication: [usize; 3],
    config: &ResponseSolverConfig,
) -> Result<PeriodicBetaReport> {
    let (supercell, mut state, options) = supercell_state(
        calculator,
        primitive,
        replication,
        scf_options,
        "the periodic first hyperpolarizability",
    )?;
    // The reference decides the route, not the caller: a collinear OPEN-SHELL
    // state goes through the per-spin assembly on the periodic open-shell response k stack
    // (`dfpt::field_beta_unrestricted`), a closed-shell one through the
    // restricted one. Both return the SAME `PeriodicHyperpolarizability`.
    let open_shell = state.electronic_state.alpha_density.is_some();
    let beta = if open_shell {
        super::field_beta_unrestricted::periodic_hyperpolarizability_unrestricted(
            &mut state,
            &supercell.molecule,
            replication,
            &options,
            config,
            None,
        )?
    } else {
        super::field_beta::periodic_hyperpolarizability(
            &mut state,
            &supercell.molecule,
            replication,
            &options,
            config,
            None,
        )?
    };
    let scale = beta.max_abs();
    let mut log = ReportLog::new();
    log.say(String::new());
    log.say(format!(
        "Periodic first hyperpolarizability beta^cell = -d^3E/dF_a dF_b dF_c per PRIMITIVE cell \
         (a.u.; symmetric 2n+1 on the Bloch k stack with the covariant i d/dk leg, theory 23) \
         on a {}x{}x{} BvK torus, {} reference",
        replication[0],
        replication[1],
        replication[2],
        if open_shell {
            "COLLINEAR OPEN-SHELL (open-shell periodic β: per-spin k stack, coupled UCPHF kernels, \
             the 2n+1 form per channel with f = 1)"
        } else {
            "closed-shell"
        }
    ));
    log.say(format!(
        "  primitive cell volume {:.6} bohr^3, boundary {:?}",
        beta.volume, beta.boundary
    ));
    let axes = ["x", "y", "z"];
    for a in 0..3 {
        log.say(format!("  beta[F_{}] (rows F_b, columns F_c):", axes[a]));
        for b in 0..3 {
            log.say(format!(
                "    {} {:+.10e} {:+.10e} {:+.10e}",
                axes[b], beta.tensor[a][b][0], beta.tensor[a][b][1], beta.tensor[a][b][2]
            ));
        }
    }
    log.say(format!(
        "  max |beta| = {scale:.6e}; the crystal-only covariant leg max {:.6e} (zero in the \
         big-box limit); alpha^cell of the same legs {}",
        beta.covariant_max_abs(),
        tensor_line(&beta.polarizability)
    ));
    log.say(format!(
        "  permutation asymmetry {:.3e} (relative {:.3e}; the symmetric form is index-symmetric \
         by construction, so this is the g-term slot only)",
        beta.kleinman_asymmetry,
        if scale > 0.0 {
            beta.kleinman_asymmetry / scale
        } else {
            0.0
        }
    ));
    let residue_relative = if scale > 0.0 {
        beta.interchange_residue / scale
    } else {
        0.0
    };
    log.say(format!(
        "  interchange residue (theory 23.15) {:.3e} (relative {residue_relative:.3e}): the exact \
         difference between this tensor and its Hellmann-Feynman partner on THIS grid, a \
         quadrature residue of the BvK torus that vanishes in the dense-k limit; beta^cell is \
         converged in N1 N2 N3 only when it is small",
        beta.interchange_residue
    ));
    log.say(format!(
        "  interpolant defect {:.3e}, |Omega - Omega^H| {:.3e}, Im b(T)/|b(T)| {:.3e}, Im of the \
         covariant leg {:.3e}",
        beta.interpolant_defect,
        beta.operator_hermiticity,
        beta.real_space_imaginary,
        beta.covariant_imaginary
    ));
    for line in &beta.warnings {
        log.warn(line.clone());
    }
    if !(residue_relative <= BETA_INTERCHANGE_RESIDUE_WARN) {
        log.warn(format!(
            "WARNING [periodic-beta] the interchange residue is {residue_relative:.3e} of \
             max |beta| (threshold {BETA_INTERCHANGE_RESIDUE_WARN:.0e}): beta^cell is NOT \
             converged in the {}x{}x{} replication; enlarge it until this number is small",
            replication[0], replication[1], replication[2]
        ));
    }
    let (converged, provenance) = absorb_scc(
        &state,
        beta.converged,
        beta.provenance,
        beta.residual,
        beta.iterations,
        &mut log,
    );
    log.say(format!(
        "  converged {converged}, worst relative CG residual {:.3e}, {} operator applications, \
         provenance {provenance:?}",
        beta.residual, beta.iterations
    ));
    let (messages, warnings) = log.into_parts();
    Ok(PeriodicBetaReport {
        beta,
        replication,
        converged,
        provenance,
        messages,
        warnings,
    })
}

/// The finite-`q` dielectric function of one primitive cell with the CLI
/// lines it prints and the design §2.2 report ([`dielectric_at_q_report`]).
#[derive(Clone, Debug)]
pub struct DielectricAtQReport {
    /// The library result, verbatim.
    pub response: DielectricAtQ,
    /// The BvK replication the `(k+q, k)` solve ran on; `q` must be
    /// commensurate with it.
    pub replication: [usize; 3],
    /// The SCC fixed point AND the solve converged (design §2.2).
    pub converged: bool,
    /// The response's provenance, ANDed with the SCC's convergence.
    pub provenance: Provenance,
    /// Every line the CLI prints, in order.
    pub messages: Vec<String>,
    /// The subset that crossed a threshold (includes the `WARNING [cpscf]`
    /// lines verbatim).
    pub warnings: Vec<String>,
}

/// The longitudinal dielectric function `ε(q)` of one primitive cell at a
/// finite commensurate `q` (theory §25, the finite-q dielectric response): the plane wave as a
/// q-modulated shell potential on the `(k+q, k)` layout, one solve with the
/// q-phased kernel of Route B, `ε⁻¹(q) = 1 + (4π/|q|²) χ(q)` from the induced
/// Mulliken charges. Collinear states use the coupled supercell response in
/// the same Fourier sector. The homogeneous-field calculation is available
/// in [`dielectric_tensor_report`].
///
/// # Errors
/// A molecule or a reduced-dimensional cell, `q` on the Γ lattice (that is
/// the `d/dk` route), an incommensurate `q` (Route A, incommensurate q), an
/// fractionally occupied open-shell state, a reduced `k` grid, or a solver or kernel failure. An
/// unconverged solve is NOT an error (design §2.2).
pub fn dielectric_at_q_report(
    calculator: &GxtbCalculator,
    primitive: &Molecule,
    scf_options: &GeneratedScfOptions,
    replication: [usize; 3],
    q_fractional: [f64; 3],
    config: &ResponseSolverConfig,
) -> Result<DielectricAtQReport> {
    let (supercell, mut state, options) = supercell_state(
        calculator,
        primitive,
        replication,
        scf_options,
        "the finite-q dielectric function",
    )?;
    let response = super::field_q::dielectric_response_at_q(
        &mut state,
        &supercell.molecule,
        replication,
        &options,
        q_fractional,
        config,
    )?;
    let mut log = ReportLog::new();
    log.say(String::new());
    let reference = if state.unrestricted_scf.is_some() {
        "collinear open-shell reference, coupled cosine/sine supercell response"
    } else {
        "closed-shell reference"
    };
    log.say(format!(
        "Finite-q macroscopic test-charge dielectric function eps_L(q) = 1/(1 + 4 pi chi(q)/|q|^2) on a {}x{}x{} BvK torus, {reference}",
        replication[0], replication[1], replication[2]
    ));
    log.say(format!(
        "  q = {:?} (fractional, primitive reciprocal units) = ({:.6}, {:.6}, {:.6}) bohr^-1, \
         |q| = {:.6}; primitive cell volume {:.6} bohr^3",
        response.q_fractional,
        response.q_cartesian[0],
        response.q_cartesian[1],
        response.q_cartesian[2],
        response.q_norm,
        response.volume
    ));
    log.say(format!(
        "  eps_L(q)   = {:+.10e} {:+.3e} i   (|Im|/|eps| {:.3e}; a structural zero on a \
         centrosymmetric cell)",
        response.epsilon.re, response.epsilon.im, response.imaginary_fraction
    ));
    log.say(format!(
        "  chi(q)     = {:+.6e} {:+.3e} i bohr^-3: the plane-wave component of the induced charge \
         density per unit external potential, with the model's induced field inside the solve",
        response.chi.re, response.chi.im
    ));
    log.say(format!(
        "  inverse dielectric head = 1 + (4 pi/|q|^2) chi = {:+.6e} {:+.3e} i; \
         projected shell kernel head {:+.6e}, bare head {:+.6e} (ratio {:.4})",
        response.test_charge_epsilon_inverse.re,
        response.test_charge_epsilon_inverse.im,
        response.kernel_head.re,
        response.coulomb_head,
        response.kernel_head.re / response.coulomb_head
    ));
    log.say(format!("  longitudinal charge response per total test-charge potential = {:+.6e} {:+.3e} i; projected induced shell potential per external wave = {:+.6e} {:+.3e} i",
        response.polarizability_total.re, response.polarizability_total.im,
        response.model_induced_potential.re,response.model_induced_potential.im));
    let charges: Vec<String> = response
        .induced_charges
        .iter()
        .enumerate()
        .map(|(atom, q)| format!("atom {atom}: {:+.6e} {:+.3e} i", q.re, q.im))
        .collect();
    log.say(format!(
        "  induced charges per primitive atom (unit external potential): {}",
        charges.join("; ")
    ));
    for line in &response.warnings {
        log.warn(line.clone());
    }
    if response.epsilon_inverse.re <= 0.0 {
        log.warn(format!("WARNING [dielectric-q] the inverse test-charge head is {:+.6e}; the induced model charge overscreens the bare driving wave at this q (model/bare kernel head {:.3})",response.epsilon_inverse.re,response.kernel_head.re / response.coulomb_head));
    }
    let (converged, provenance) = absorb_scc(
        &state,
        response.converged,
        response.provenance,
        response.residual,
        response.iterations,
        &mut log,
    );
    log.say(format!(
        "  converged {converged}, worst relative CG residual {:.3e}, {} operator applications, \
         provenance {provenance:?}",
        response.residual, response.iterations
    ));
    let (messages, warnings) = log.into_parts();
    Ok(DielectricAtQReport {
        response,
        replication,
        converged,
        provenance,
        messages,
        warnings,
    })
}

/// The FIRST-PRINCIPLES Born effective charges `Z*` of one primitive cell,
/// by the `3N` displacement route of design §6.
///
/// **This is a different object from `Z_model`.**
/// [`crate::phonon::nac::model_born_charges`] returns the MODEL charges (a
/// charge-partitioning estimate driven by the SCF Mulliken charges), and that
/// is what `--nac`, `gxtb_rs.born_charges` (default `source="model"`) and
/// ASE's `born_effective_charges` property return. Nothing here changes those.
/// This driver is reached by asking for it: `--born-charges-source dfpt`,
/// `gxtb_rs.born_charges(..., source="dfpt")`,
/// `GxTB.get_born_charges(..., source="dfpt")`.
///
/// One response solve per primitive degree of freedom, contracted with the
/// field operator `Ω`. Every ingredient is analytic since the periodic AES F_R ledger item closed;
/// [`BornChargesDfptReport::provenance`] reads
/// [`Provenance::FiniteDifference`] only under the `DIAG_PERIODIC_AES_FR_FD`
/// switch, and no surface launders it.
pub fn born_charges_dfpt_report(
    calculator: &GxtbCalculator,
    primitive: &Molecule,
    scf_options: &GeneratedScfOptions,
    replication: [usize; 3],
    config: &ResponseSolverConfig,
) -> Result<BornChargesDfptReport> {
    let (supercell, mut state, options) = supercell_state(
        calculator,
        primitive,
        replication,
        scf_options,
        "the first-principles (d/dk-DFPT) Born effective charges",
    )?;
    // Same routing rule as the dielectric driver: the REFERENCE selects the
    // stack, not a flag.
    let open_shell = state.electronic_state.alpha_density.is_some();
    let charges = if open_shell {
        super::field_unrestricted::unrestricted_born_effective_charges(
            calculator,
            &mut state,
            &supercell.molecule,
            replication,
            &options,
            config,
            None,
        )?
    } else {
        super::field::born_effective_charges(
            calculator,
            &mut state,
            &supercell.molecule,
            replication,
            &options,
            config,
            None,
        )?
    };
    let mut response_size = 0.0f64;
    for (atom, tensor) in charges.tensors.iter().enumerate() {
        let frozen = &charges.frozen[atom];
        for alpha in 0..3 {
            for beta in 0..3 {
                response_size =
                    response_size.max((tensor[alpha][beta] - frozen[alpha][beta]).abs());
            }
        }
    }

    let mut log = ReportLog::new();
    log.say(String::new());
    log.say(format!(
        "First-principles Born effective charges Z* (d/dk-DFPT, design §6, source 'dfpt') \
         on a {}x{}x{} BvK torus, {} reference",
        replication[0],
        replication[1],
        replication[2],
        if open_shell {
            "COLLINEAR OPEN-SHELL (periodic open-shell response)"
        } else {
            "closed-shell"
        }
    ));
    log.say(
        "  NOTE this is NOT Z_model: --nac and the default source 'model' consume \
         phonon::nac::model_born_charges, a different object."
            .to_string(),
    );
    log.say(format!("  atom   Z_val  {TENSOR_HEADER}"));
    for (atom, tensor) in charges.tensors.iter().enumerate() {
        log.say(format!(
            "  {atom:>4}  {:6.2}  {}",
            charges.ionic[atom],
            tensor_line(tensor)
        ));
    }
    log.say(format!(
        "  acoustic sum rule |sum_kappa Z*| {:.3e} e, grid residue {:.3e}, \
         |Z* - Z*_frozen| {response_size:.3e} e",
        charges.sum_rule_residual, charges.grid_residue
    ));
    for line in &charges.warnings {
        log.warn(line.clone());
    }
    if !(charges.sum_rule_residual <= SUM_RULE_WARN) {
        log.warn(format!(
            "WARNING [born] the acoustic sum rule on Z* is violated by {:.3e} e \
             (threshold {SUM_RULE_WARN:.0e}); a rigid translation of the whole crystal \
             cannot polarize it, so this bounds the k-grid and solver error",
            charges.sum_rule_residual
        ));
    }
    if !(charges.grid_residue <= GRID_RESIDUE_WARN) {
        log.warn(format!(
            "WARNING [born] the k-grid residue of the Berry connection is {:.3e} \
             (threshold {GRID_RESIDUE_WARN:.0e}); the contour identity \
             int d_k(.) dk = 0 is exact only in the dense-k limit, so this torus is \
             coarse for Z*",
            charges.grid_residue
        ));
    }
    let (converged, provenance) = absorb_scc(
        &state,
        charges.converged,
        charges.provenance,
        charges.residual,
        charges.iterations,
        &mut log,
    );
    if let Provenance::FiniteDifference { step } = provenance {
        log.say(format!(
            "  provenance FiniteDifference (step {step:.3e} bohr): DIAG_PERIODIC_AES_FR_FD \
             put the retired cell-preserving finite-difference AES rows (the periodic AES F_R ledger item) into \
             the F_R columns. Reported, not laundered into 'analytic'."
        ));
    }
    log.say(format!(
        "  converged {converged}, worst relative CG residual {:.3e}, {} operator \
         applications, provenance {provenance:?}",
        charges.residual, charges.iterations
    ));
    let (messages, warnings) = log.into_parts();
    Ok(BornChargesDfptReport {
        charges,
        source: BornChargeSource::Dfpt,
        replication,
        response_size,
        converged,
        provenance,
        messages,
        warnings,
    })
}

/// The Berry-phase (Wilson-loop) macroscopic polarization `P` of one
/// primitive cell — **meaningful only as a DIFFERENCE along an adiabatic
/// path, reduced to the nearest polarization quantum `a_α/V`.**
///
/// A single `P` is one branch of a multivalued quantity: adding any lattice
/// vector over the volume gives an equally valid answer, so the absolute
/// number has no meaning on its own. What is physical is `ΔP` between two
/// geometries connected by a path, taken with
/// [`BerryPolarization::difference`], which reduces onto the branch nearest
/// zero. Every surface therefore returns `quantum`, `sampled` and
/// `determined` beside `total`, and none of them offers a "reduce to the
/// first branch" convenience.
///
/// A lattice direction with fewer than three BvK divisions carries NO string
/// (the loop would need k points between the SCF's own, where the folded
/// `S(k)` is an interpolation and not even positive definite), and
/// [`BerryPolarization::determined`] says which CARTESIAN components survive
/// that: on an orthorhombic cell periodic along `x`, `P_x` is determined by
/// the `x` string alone.
///
/// Electronic (Wilson loop) + valence-ion term + the AES atomic-dipole
/// channel. No linear-response solve is involved — this is the REFERENCE the
/// `d/dk` Born charges are cross-gated against — so `converged` is the SCC's.
pub fn berry_polarization_report(
    calculator: &GxtbCalculator,
    primitive: &Molecule,
    scf_options: &GeneratedScfOptions,
    replication: [usize; 3],
) -> Result<BerryPolarizationReport> {
    berry_polarization_with_phases(calculator, primitive, scf_options, replication)
        .map(|(report, _)| report)
}

pub(crate) fn berry_polarization_with_phases(
    calculator: &GxtbCalculator,
    primitive: &Molecule,
    scf_options: &GeneratedScfOptions,
    replication: [usize; 3],
) -> Result<(BerryPolarizationReport, Vec<super::berry::BerryChannelPhase>)> {
    use super::berry::berry_polarization_over_channels;
    use super::dk_sternheimer::BlochImages;
    use super::field::{aes_field_channel, primitive_ao_positions};
    use super::ground_state::BlochGroundState;

    let (supercell, mut state, _options) = supercell_state(
        calculator,
        primitive,
        replication,
        scf_options,
        "the Berry-phase polarization",
    )?;
    use super::ground_state::ReferenceChannel;

    // The reference decides the route (see `dielectric_tensor_report`): an
    // open shell contributes ONE Berry phase per spin channel with `f = 1`
    // each, plus the single ionic and AES terms.
    let open_shell = state.electronic_state.alpha_density.is_some();
    let (ground, alternate) = if open_shell {
        (
            BlochGroundState::from_supercell_state_for_spin(
                &state,
                &supercell.molecule,
                replication,
                ReferenceChannel::Alpha,
            )?,
            Some(BlochGroundState::from_supercell_state_for_spin(
                &state,
                &supercell.molecule,
                replication,
                ReferenceChannel::Beta,
            )?),
        )
    } else {
        (
            BlochGroundState::from_supercell_state(&state, &supercell.molecule, replication)?,
            None,
        )
    };
    let ao_position = primitive_ao_positions(&state, &supercell.molecule, ground.nao_primitive)?;
    let images = BlochImages::of(&ground, &ao_position)?;
    let beta_images = match alternate.as_ref() {
        None => None,
        Some(beta) => Some(BlochImages::of(beta, &ao_position)?),
    };
    let aes = aes_field_channel(&mut state, &supercell.molecule)?;
    let mut channels = vec![(&images, &ground)];
    if let (Some(beta), Some(beta_images)) = (alternate.as_ref(), beta_images.as_ref()) {
        channels.push((beta_images, beta));
    }
    let (polarization, phases) = berry_polarization_over_channels(
        &channels, &state, &supercell.molecule, &ao_position, &aes,
    )?;
    let cells: usize = replication.iter().product();
    let volume = supercell
        .molecule
        .cell()
        .ok_or_else(|| GxtbError::InvalidInput("the supercell lost its cell".to_string()))?
        .volume()
        / cells as f64;

    let mut log = ReportLog::new();
    log.say(String::new());
    log.say(format!(
        "Berry-phase macroscopic polarization (Wilson loop, design §6) on a {}x{}x{} BvK \
         torus, {} reference",
        replication[0],
        replication[1],
        replication[2],
        if open_shell {
            "COLLINEAR OPEN-SHELL (one Wilson loop per spin channel, f = 1 each)"
        } else {
            "closed-shell"
        }
    ));
    log.say(
        "  P is defined MODULO the polarization quantum a_alpha/V: only a DIFFERENCE \
         along an adiabatic path, reduced to the nearest quantum, is physical."
            .to_string(),
    );
    log.say(format!(
        "  primitive cell volume {volume:.6} bohr^3, string lengths {:?}, sampled {:?}, \
         determined {:?}",
        polarization.string_length, polarization.sampled, polarization.determined
    ));
    log.say("                       x            y            z   (e/bohr^2, a.u.)".to_string());
    for (name, vector) in [
        ("electronic  ", polarization.electronic),
        ("ionic       ", polarization.ionic),
        ("atomic dip. ", polarization.atomic_dipole),
        ("TOTAL       ", polarization.total),
    ] {
        log.say(format!(
            "  {name}{:12.6} {:12.6} {:12.6}",
            vector[0], vector[1], vector[2]
        ));
    }
    for axis in 0..3 {
        log.say(format!(
            "  quantum a_{}/V  {:12.6} {:12.6} {:12.6}   (phase {:+.6} rad)",
            axis + 1,
            polarization.quantum[axis][0],
            polarization.quantum[axis][1],
            polarization.quantum[axis][2],
            polarization.phase[axis]
        ));
    }
    log.say(format!(
        "  worst link deficit |1 - |det M|| {:.3e}",
        polarization.worst_link_deficit
    ));
    for axis in 0..3 {
        if !polarization.sampled[axis] {
            log.warn(format!(
                "WARNING [berry] lattice direction {} carries NO string ({} BvK divisions, \
                 three are the minimum): its phase, and its contribution to the \
                 electronic term, are zero by omission and not by physics",
                axis + 1,
                replication[axis]
            ));
        }
    }
    for axis in 0..3 {
        if !polarization.determined[axis] {
            log.warn(format!(
                "WARNING [berry] the Cartesian component P_{} is NOT determined: an \
                 unsampled lattice vector has a component along it, so the number \
                 reported for it is incomplete rather than one branch of a complete one",
                ["x", "y", "z"][axis]
            ));
        }
    }
    if !(polarization.worst_link_deficit <= LINK_DEFICIT_WARN) {
        log.warn(format!(
            "WARNING [berry] the worst Wilson-loop link deficit is {:.3e} (threshold \
             {LINK_DEFICIT_WARN:.2}); the occupied manifold is barely followed between \
             neighbouring k points, so the phase is discretization-limited (refusal is \
             at |det M| < {:.2})",
            polarization.worst_link_deficit,
            super::berry::MINIMUM_LINK_MODULUS
        ));
    }
    let (converged, provenance) = absorb_scc(&state, true, Provenance::Analytic, 0.0, 0, &mut log);
    log.say(format!(
        "  converged {converged} (the SCC fixed point; this route has no response \
         solve), provenance {provenance:?}"
    ));
    let (messages, warnings) = log.into_parts();
    let report = BerryPolarizationReport {
        polarization,
        replication,
        volume,
        converged,
        provenance,
        messages,
        warnings,
    };
    Ok((report, phases))
}

// ---------------------------------------------------------------------------
// The quantum Hall effect (design §8.8 + §8.9)
// ---------------------------------------------------------------------------

fn magnetic_filling_plateaus(
    magnetic: &crate::magnetic::commensurate::MagneticSupercell<'_>,
    plane: (usize, usize), mesh: (usize, usize), open_shell: bool, log: &mut ReportLog,
) -> Result<Vec<HallPlateau>> {
    use super::hall::{CONDUCTANCE_QUANTUM_E2_OVER_H, chern_number};
    use crate::magnetic::commensurate::{MagneticManifold, magnetic_bands};
    let dimension = magnetic.dimension();
    let mut gap_mesh = [1; 3];
    gap_mesh[plane.0] = mesh.0;
    gap_mesh[plane.1] = mesh.1;
    let bands = magnetic_bands(magnetic, gap_mesh)?;
    let spin_weight = if open_shell { 1 } else { 2 };
    log.say(format!("  spin multiplicity per spatial band = {spin_weight}"));
    log.say("  filling   indirect gap (Eh)    spatial C    sigma_xy (e^2/h)   sigma_xy (S)".to_string());

    let mut plateaus = Vec::with_capacity(dimension);
    for filling in 1..dimension {
        let indirect_gap = bands.indirect_gap(filling - 1).unwrap_or(f64::NAN);
        let manifold = MagneticManifold::new(magnetic, filling)?;
        let plateau = match chern_number(&manifold, plane, 0.0, mesh) {
            Ok(value) => {
                let plateau_chern = (indirect_gap > 0.0).then_some(spin_weight * value.integer);
                let sheet_conductance_si = plateau_chern.map(|c| c as f64 * CONDUCTANCE_QUANTUM_E2_OVER_H);
                let refusal = if let Some(conductance) = sheet_conductance_si {
                    log.say(format!("  {filling:>4}/{dimension:<4} {indirect_gap:>14.6}   {:+3}   {:+14}   {conductance:+.6e}",
                        value.integer, spin_weight * value.integer));
                    None
                } else {
                    let reason = format!("no insulating filling at indirect gap {indirect_gap:.6} Eh");
                    log.say(format!("  {filling:>4}/{dimension:<4} {indirect_gap:>14.6}   spatial C={:+}   {reason}", value.integer));
                    Some(reason)
                };
                for line in &value.warnings {
                    log.warn(line.clone());
                }
                HallPlateau {
                    filling, indirect_gap, manifold_chern: Some(value.integer), chern: plateau_chern,
                    sheet_conductance_si, deviation: value.deviation,
                    worst_plaquette_phase_over_pi: value.worst_plaquette_phase_over_pi,
                    worst_link_deficit: value.worst_link_deficit, refusal,
                }
            }
            Err(error) => {
                let reason = error.to_string();
                log.say(format!(
                    "  {filling:>4}/{dimension:<4} {indirect_gap:>14.6}     -   (no isolated \
                     manifold)"
                ));
                if indirect_gap > 0.0 {
                    log.warn(format!(
                        "WARNING [hall] the Chern number at filling {filling} was refused \
                         although the manifold is GAPPED by {indirect_gap:.6} Eh: {reason}"
                    ));
                }
                HallPlateau {
                    filling,
                    indirect_gap,
                    manifold_chern: None,
                    chern: None,
                    sheet_conductance_si: None,
                    deviation: f64::NAN,
                    worst_plaquette_phase_over_pi: f64::NAN,
                    worst_link_deficit: f64::NAN,
                    refusal: Some(reason),
                }
            }
        };
        plateaus.push(plateau);
    }
    Ok(plateaus)
}

/// One filling of the magnetic supercell: the quantized plateau, or why there
/// is none there.
#[derive(Clone, Debug)]
pub struct HallPlateau {
    /// Bands filled, out of the magnetic supercell's total.
    pub filling: usize,
    /// The INDIRECT gap above the filled manifold (Hartree). A non-positive
    /// value means the manifold is not isolated and no integer is defined
    /// there, whatever the plaquette sum returns.
    pub indirect_gap: f64,
    /// Spatial Chern integer of the sampled band bundle when directly isolated.
    pub manifold_chern: Option<i64>,
    /// Occupied-spin TKNN integer for an insulating filling.
    pub chern: Option<i64>,
    /// Conductance in siemens per layer at an insulating filling.
    pub sheet_conductance_si: Option<f64>,
    /// `|C − round(C)|` — arithmetic, not discretization.
    pub deviation: f64,
    /// The largest plaquette phase in units of `π` (the branch-cut warning).
    pub worst_plaquette_phase_over_pi: f64,
    /// The worst link deficit `1 − |det M|`.
    pub worst_link_deficit: f64,
    /// The refusal, verbatim, when there is one.
    pub refusal: Option<String>,
}

/// The quantum Hall report of a crystal at a commensurate flux.
#[derive(Clone, Debug)]
pub struct QuantumHallReport {
    /// The accepted flux — the fraction, the field it fixes, and the field
    /// that was asked for.
    pub flux: crate::magnetic::commensurate::CommensurateFlux,
    /// BvK replication the zero-field state was converged on.
    pub replication: [usize; 3],
    /// The two lattice axes the flux threads.
    pub plane: (usize, usize),
    /// Bands in the magnetic supercell (`q ×` the primitive basis).
    pub dimension: usize,
    /// `k` mesh used for the plaquette sum.
    pub mesh: (usize, usize),
    /// The rigid spin-Zeeman shift of each channel (Hartree); `None` for a
    /// closed-shell reference.
    pub zeeman_shift: Option<(f64, f64)>,
    /// One entry per filling, in order.
    pub plateaus: Vec<HallPlateau>,
    /// The Chern number of the FULL manifold — the TKNN sum rule
    /// `Σ_n C_n = 0`, measured.
    pub full_manifold_chern: i64,
    /// Whether the reference was a collinear open shell.
    pub open_shell: bool,
    /// Which spin channel the bands came from: `"restricted"`, `"alpha"` or
    /// `"beta"`. The two channels of an open shell have DIFFERENT Fock blocks
    /// and therefore different magnetic spectra and different Chern numbers,
    /// so a report that did not say which one it is would be half an answer
    /// under a whole name.
    pub channel: &'static str,
    /// The narration, verbatim.
    pub messages: Vec<String>,
    /// The threshold lines.
    pub warnings: Vec<String>,
}

/// The QUANTUM HALL EFFECT of a crystal: the magnetic supercell of design §8.8
/// at a commensurate flux, handed band by band to the TKNN integer of the design notes
/// §8.9.
///
/// `request` names the field either as a number
/// ([`crate::magnetic::commensurate::FluxRequest::FieldAu`], the component of
/// `B` normal to the `plane`, in atomic units) or as the FRACTION itself
/// ([`crate::magnetic::commensurate::FluxRequest::Fraction`], which cannot be
/// incommensurate by construction). `plane` is a pair of lattice-axis
/// indices; `max_denominator` is the magnetic-supercell budget, and an
/// incommensurate FIELD is REFUSED by name with the nearest admissible fields
/// and the `q` each would cost.
///
/// The output is the staircase: for every filling of the magnetic supercell,
/// the indirect gap, the TKNN integer and `σ_xy = C e²/h`.
///
/// # What is and is not self-consistent
///
/// The magnetic bands are the PEIERLS spectrum of the converged ZERO-FIELD
/// Hamiltonian; the density is not re-converged in the field
/// ([`crate::magnetic::commensurate::periodic_magnetic_scf`] does that). For an open-shell reference the orbital coupling is applied per
/// channel and the spin-Zeeman term is the exact rigid shift the collinear
/// basis makes it.
///
/// # Errors
/// [`GxtbError::InvalidInput`] for an incommensurate flux, a degenerate plane,
/// a mesh below `3 × 3`, or a non-bulk cell; whatever the SCF and the magnetic
/// builder refuse.
#[allow(clippy::too_many_arguments)]
pub fn quantum_hall_report(
    calculator: &GxtbCalculator,
    primitive: &Molecule,
    scf_options: &GeneratedScfOptions,
    replication: [usize; 3],
    request: crate::magnetic::commensurate::FluxRequest,
    plane: (usize, usize),
    max_denominator: usize,
    mesh: (usize, usize),
    spin: Option<super::ground_state::ReferenceChannel>,
) -> Result<QuantumHallReport> {
    use super::field::primitive_ao_positions;
    use super::ground_state::{BlochGroundState, ReferenceChannel};
    use crate::dfpt::hall::chern_number;
    use crate::magnetic::commensurate::{
        DEFAULT_FLUX_TOLERANCE, MagneticManifold, MagneticSupercell, crystal_magnetic_cell,
    };

    let (supercell, state, _options) = supercell_state(
        calculator,
        primitive,
        replication,
        scf_options,
        "the quantum Hall conductance",
    )?;
    let open_shell = state.electronic_state.alpha_density.is_some();
    // The CHANNEL is the caller's choice on an open shell and is meaningless
    // on a closed one, so a spin request on a closed-shell state is a typed
    // refusal rather than a silently ignored argument.
    let channel = match (open_shell, spin) {
        (false, None) => ReferenceChannel::Restricted,
        (false, Some(requested)) => {
            return Err(GxtbError::InvalidInput(format!(
                "the quantum Hall driver was asked for the {} spin channel of a \
                 CLOSED-SHELL reference, which has only one. Either drop the spin request \
                 or converge an open-shell state",
                requested.label()
            )));
        }
        (true, None) => ReferenceChannel::Alpha,
        (true, Some(ReferenceChannel::Restricted)) => {
            return Err(GxtbError::InvalidInput(
                "the quantum Hall driver was asked for the 'restricted' channel of an \
                 OPEN-SHELL reference, which has two: ask for alpha or beta"
                    .to_string(),
            ));
        }
        (true, Some(requested)) => requested,
    };
    let ground = if open_shell {
        BlochGroundState::from_supercell_state_for_spin(
            &state,
            &supercell.molecule,
            replication,
            channel,
        )?
    } else {
        BlochGroundState::from_supercell_state(&state, &supercell.molecule, replication)?
    };
    let ao_position = primitive_ao_positions(&state, &supercell.molecule, ground.nao_primitive)?;
    // The MINIMUM-IMAGE family, not the raw torus blocks: the Peierls phase
    // is a function of the displacement, and a block labelled by its torus
    // representative would give the folded bond the wrong area
    // (`crystal_magnetic_cell`'s own docs carry the argument).
    // Finite-flux Peierls phases act on matched real-space blocks. The
    // k-dependent matched orthogonal interpolant has no such block family.
    let images = super::dk_sternheimer::BlochImages::of(&ground, &ao_position)?;
    let cell = crystal_magnetic_cell(&images, replication, &ao_position, plane)?;
    let flux = request.resolve(cell.cell_area(), max_denominator, DEFAULT_FLUX_TOLERANCE)?;
    let magnetic = if open_shell {
        MagneticSupercell::for_spin(&cell, flux, channel == ReferenceChannel::Alpha)
    } else {
        MagneticSupercell::new(&cell, flux)
    };
    let dimension = magnetic.dimension();


    let mut log = ReportLog::new();
    log.say(String::new());
    log.say(format!(
        "Quantum Hall conductance (commensurate flux, design §8.8 (the commensurate-flux magnetic supercell) + §8.9 \
         the Hall conductance) on a {}x{}x{} BvK torus, {} reference",
        replication[0],
        replication[1],
        replication[2],
        if open_shell {
            match channel {
                ReferenceChannel::Beta => {
                    "COLLINEAR OPEN-SHELL, BETA channel (the two channels have different \
                     Fock blocks and therefore different magnetic spectra; the spin-Zeeman \
                     term is an exact rigid shift)"
                }
                _ => {
                    "COLLINEAR OPEN-SHELL, ALPHA channel (the two channels have different \
                     Fock blocks and therefore different magnetic spectra; the spin-Zeeman \
                     term is an exact rigid shift)"
                }
            }
        } else {
            "closed-shell"
        }
    ));
    log.say(format!(
        "  flux p/q = {}/{} = {:.12} Phi_0 through the (a{}, a{}) plane of area {:.6} bohr^2",
        flux.numerator,
        flux.denominator,
        flux.flux_quanta,
        plane.0 + 1,
        plane.1 + 1,
        flux.cell_area_bohr2
    ));
    log.say(format!(
        "  B = {:.6e} a.u. = {:.6e} T (requested {:.6e} a.u.); magnetic supercell {} cells \
         x {} orbitals = {dimension} bands; k mesh {}x{}",
        flux.field_au,
        flux.field_tesla,
        flux.requested_field_au,
        flux.denominator,
        cell.orbitals(),
        mesh.0,
        mesh.1
    ));
    log.say(
        "  NOTE the bands are the PEIERLS spectrum of the converged ZERO-FIELD Hamiltonian: \
         the density is not re-converged in the field (the self-consistent periodic magnetic SCF)."
            .to_string(),
    );
    let plateaus = magnetic_filling_plateaus(&magnetic, plane, mesh, open_shell, &mut log)?;
    // The TKNN sum rule, measured on the full manifold.
    let full = MagneticManifold::new(&magnetic, dimension)?;
    let total = chern_number(&full, plane, 0.0, mesh)?;
    log.say(format!(
        "  TKNN sum rule: the FULL {dimension}-band manifold has C = {} (raw {:.3e}, \
         |C - round| {:.3e})",
        total.integer, total.value, total.deviation
    ));
    if total.integer != 0 {
        log.warn(format!(
            "WARNING [hall] the full band manifold has C = {}, not 0: a complete set of \
             bands is topologically trivial, so a non-zero value here is an assembly fault \
             rather than a discovery",
            total.integer
        ));
    }
    let zeeman_shift = open_shell.then(|| {
        let alpha = MagneticSupercell::for_spin(&cell, flux, true).zeeman_shift();
        let beta = MagneticSupercell::for_spin(&cell, flux, false).zeeman_shift();
        (alpha, beta)
    });
    if open_shell {
        log.say(format!(
            "  NOTE this is the {} channel only. The other channel has its own Fock \
             blocks, its own magnetic spectrum and its own Chern numbers; ask for it \
             explicitly.",
            channel.label()
        ));
    }
    if let Some((alpha, beta)) = zeeman_shift {
        log.say(format!(
            "  spin-Zeeman rigid shift: alpha {alpha:+.6e} Eh, beta {beta:+.6e} Eh (exact: \
             the operator is proportional to the metric, so it moves every eigenvalue of a \
             channel by one constant and no eigenvector at all)"
        ));
    }
    let (messages, warnings) = log.into_parts();
    Ok(QuantumHallReport {
        flux,
        replication,
        plane,
        dimension,
        mesh,
        zeeman_shift,
        plateaus,
        full_manifold_chern: total.integer,
        open_shell,
        channel: channel.label(),
        messages,
        warnings,
    })
}

// ---------------------------------------------------------------------------
// Effective mass tensor (design §18.2 (band-derived quantities))
// ---------------------------------------------------------------------------

/// One band or degenerate multiplet, flattened for a surface.
#[derive(Clone, Debug)]
pub struct BandMassRow {
    /// `[first, last]` band indices, INCLUSIVE.
    pub bands: (usize, usize),
    /// `|D|`.
    pub degeneracy: usize,
    /// Multiplet mean energy (Eh).
    pub energy: f64,
    /// Multiplet energy spread (Eh) — the grouping, made auditable.
    pub energy_spread: f64,
    /// Whether every member of the multiplet is occupied. A multiplet that
    /// STRADDLES the Fermi level is neither, and is reported as `false` with a
    /// warning, because a straddling multiplet means the cell is metallic at
    /// this `k` and the band edge is not where the caller thinks it is.
    pub occupied: bool,
    /// `∂ε/∂k_α` per member (Eh·bohr).
    pub velocity: Vec<[f64; 3]>,
    /// First-order splitting inside the multiplet, per axis (Eh·bohr).
    pub linear_splitting: [f64; 3],
    /// `∂²ε/∂k_α∂k_β` (inverse electron masses), simple bands only.
    pub curvature: Option<[[f64; 3]; 3]>,
    /// Principal inverse masses (ascending), simple bands only.
    pub principal_curvature: Option<[f64; 3]>,
    /// Their Cartesian axes, simple bands only.
    pub principal_axes: Option<[[f64; 3]; 3]>,
    /// Per Cartesian axis, the `|D|` eigenvalues of `M^{αα}` — the mass
    /// tensor diagonalized WITHIN the multiplet. `None` where the multiplet
    /// splits at first order.
    pub axial_curvature: [Option<Vec<f64>>; 3],
    /// Their reciprocals, in electron masses.
    pub axial_mass: [Option<Vec<f64>>; 3],
    /// Largest Frobenius norm among commutators of the axial curvature operators (m_e⁻²).
    pub commutator_defect: f64,
    /// Everything withheld for this multiplet, and why.
    pub warnings: Vec<String>,
}

/// The report-level effective-mass result (design §11c surface object).
#[derive(Clone, Debug)]
pub struct BandMassReport {
    /// Fractional `k`.
    pub k_fractional: [f64; 3],
    /// Cartesian `k` (bohr⁻¹).
    pub k_cartesian: [f64; 3],
    /// The BvK replication the bands came from.
    pub replication: [usize; 3],
    /// Occupied bands per cell in the reported channel.
    pub occupied_bands: usize,
    /// The degeneracy grouping tolerance (Eh).
    pub degeneracy_tolerance: f64,
    /// Whether the reference is open shell.
    pub open_shell: bool,
    /// Which channel the bands are (`restricted` / `alpha` / `beta`).
    pub channel: &'static str,
    /// Worst `Im(∂ε/∂k)` — identically zero for a Hermitian pencil.
    pub worst_gradient_imaginary: f64,
    /// Worst `|M^{αβ} − (M^{αβ})ᴴ|`, MEASURED.
    pub worst_hermiticity_defect: f64,
    /// Multiplets in ascending energy.
    pub rows: Vec<BandMassRow>,
    /// Printable lines.
    pub messages: Vec<String>,
    /// The subset that crossed a threshold.
    pub warnings: Vec<String>,
}

/// Band group velocities and effective masses at one `k` of a primitive cell
/// (design §18.2 (band-derived quantities)).
///
/// The driver builds the BvK supercell itself, so the CLI, `src/python.rs` and
/// the ASE calculator are thin wrappers (design §11c). On an OPEN-SHELL
/// reference the two channels have different Fock blocks and therefore
/// different bands, so the channel is the caller's choice and a spin request
/// against a closed-shell state is a typed refusal rather than a silently
/// ignored argument — the same rule `quantum_hall_report` applies.
///
/// # Errors
/// [`GxtbError::InvalidInput`] for a molecular input, a spin request that does
/// not match the reference, or a non-positive tolerance; anything the SCF or
/// the `d/dk` construction raises.
pub fn effective_mass_report(
    calculator: &GxtbCalculator,
    primitive: &Molecule,
    scf_options: &GeneratedScfOptions,
    replication: [usize; 3],
    k_fractional: [f64; 3],
    tolerance: f64,
    spin: Option<super::ground_state::ReferenceChannel>,
) -> Result<BandMassReport> {
    use super::effective_mass::effective_mass_at;
    use super::field::primitive_ao_positions;
    use super::ground_state::{BlochGroundState, ReferenceChannel};

    let (supercell, state, _options) = supercell_state(
        calculator,
        primitive,
        replication,
        scf_options,
        "the effective mass tensor",
    )?;
    let open_shell = state.electronic_state.alpha_density.is_some();
    let channel = match (open_shell, spin) {
        (false, None) => ReferenceChannel::Restricted,
        (false, Some(requested)) => {
            return Err(GxtbError::InvalidInput(format!(
                "the effective mass driver was asked for the {} spin channel of a \
                 CLOSED-SHELL reference, which has only one. Either drop the spin request \
                 or converge an open-shell state",
                requested.label()
            )));
        }
        (true, None) => ReferenceChannel::Alpha,
        (true, Some(ReferenceChannel::Restricted)) => {
            return Err(GxtbError::InvalidInput(
                "the effective mass driver was asked for the 'restricted' channel of an \
                 OPEN-SHELL reference, which has two: ask for alpha or beta"
                    .to_string(),
            ));
        }
        (true, Some(requested)) => requested,
    };
    let ground = if open_shell {
        BlochGroundState::from_supercell_state_for_spin(
            &state,
            &supercell.molecule,
            replication,
            channel,
        )?
    } else {
        BlochGroundState::from_supercell_state(&state, &supercell.molecule, replication)?
    };
    let ao_position = primitive_ao_positions(&state, &supercell.molecule, ground.nao_primitive)?;
    let occupied_bands = ground.occupied_bands()?;
    let images = super::dk_sternheimer::BlochImages::of_unaliased_metric(
        &ground,
        &ao_position,
        &state,
        &supercell.molecule,
    )?;
    let report = effective_mass_at(&images, k_fractional, tolerance)?;

    let mut log = ReportLog::new();
    log.say(format!(
        "effective mass tensor (design §18.2 (band-derived quantities)) at k = [{:.6}, {:.6}, {:.6}] (fractional) \
         = [{:.6}, {:.6}, {:.6}] 1/bohr, BvK {replication:?}, {} channel, \
         {occupied_bands} occupied bands per cell",
        k_fractional[0],
        k_fractional[1],
        k_fractional[2],
        report.k_cartesian[0],
        report.k_cartesian[1],
        report.k_cartesian[2],
        channel.label()
    ));
    log.say(format!(
        "  degeneracy grouping tolerance {:.3e} Eh; worst Im(dE/dk) {:.3e}; worst mass-matrix \
         Hermiticity defect {:.3e} (MEASURED, not imposed)",
        report.degeneracy_tolerance,
        report.worst_gradient_imaginary,
        report.worst_hermiticity_defect
    ));
    log.say(
        "  units: atomic (hbar = m_e = 1). d2E/dk2 IS an inverse mass, so m* = 1/curvature \
         in electron masses."
            .to_string(),
    );

    let mut rows = Vec::with_capacity(report.multiplets.len());
    for multiplet in &report.multiplets {
        let all_occupied = multiplet.bands.1 < occupied_bands;
        let straddles = multiplet.bands.0 < occupied_bands && multiplet.bands.1 >= occupied_bands;
        if straddles {
            log.warn(format!(
                "WARNING [mass] the multiplet [{}, {}] STRADDLES the Fermi level ({} occupied \
                 bands per cell): the cell is metallic at this k, and neither a valence nor a \
                 conduction mass can be read off it",
                multiplet.bands.0, multiplet.bands.1, occupied_bands
            ));
        }
        let axial_mass = [
            multiplet.axial_mass(0),
            multiplet.axial_mass(1),
            multiplet.axial_mass(2),
        ];
        let (principal_curvature, principal_axes) = match multiplet.principal {
            Some((values, axes)) => (Some(values), Some(axes)),
            None => (None, None),
        };
        let label = if all_occupied {
            "valence"
        } else if straddles {
            "STRADDLING"
        } else {
            "conduction"
        };
        match (multiplet.degeneracy, multiplet.curvature) {
            (1, Some(tensor)) => {
                let values = principal_curvature.unwrap_or([f64::NAN; 3]);
                log.say(format!(
                    "  band {} ({label}) E = {:+.9} Eh  v = [{:+.6e}, {:+.6e}, {:+.6e}]  \
                     d2E/dk2 diag = [{:+.6e}, {:+.6e}, {:+.6e}]  principal m* = \
                     [{:.6e}, {:.6e}, {:.6e}] m_e",
                    multiplet.bands.0,
                    multiplet.energy,
                    multiplet.velocity[0][0],
                    multiplet.velocity[0][1],
                    multiplet.velocity[0][2],
                    tensor[0][0],
                    tensor[1][1],
                    tensor[2][2],
                    1.0 / values[0],
                    1.0 / values[1],
                    1.0 / values[2],
                ));
            }
            _ => {
                log.say(format!(
                    "  bands [{}, {}] ({label}) {}-fold at E = {:+.9} Eh (spread {:.3e})  \
                     first-order splitting [{:.3e}, {:.3e}, {:.3e}]  commutator defect {:.3e}",
                    multiplet.bands.0,
                    multiplet.bands.1,
                    multiplet.degeneracy,
                    multiplet.energy,
                    multiplet.energy_spread,
                    multiplet.linear_splitting[0],
                    multiplet.linear_splitting[1],
                    multiplet.linear_splitting[2],
                    multiplet.commutator_defect,
                ));
                for (axis, name) in ["x", "y", "z"].iter().enumerate() {
                    match &axial_mass[axis] {
                        Some(values) => log.say(format!(
                            "    m*({name}) = {}",
                            values
                                .iter()
                                .map(|v| format!("{v:.6e}"))
                                .collect::<Vec<_>>()
                                .join(", ")
                        )),
                        None => log.say(format!(
                            "    m*({name}) withheld: the multiplet splits at first order \
                             along {name}"
                        )),
                    }
                }
            }
        }
        for line in &multiplet.warnings {
            log.warn(line.clone());
        }
        rows.push(BandMassRow {
            bands: multiplet.bands,
            degeneracy: multiplet.degeneracy,
            energy: multiplet.energy,
            energy_spread: multiplet.energy_spread,
            occupied: all_occupied,
            velocity: multiplet.velocity.clone(),
            linear_splitting: multiplet.linear_splitting,
            curvature: multiplet.curvature,
            principal_curvature,
            principal_axes,
            axial_curvature: multiplet.axial_curvature.clone(),
            axial_mass,
            commutator_defect: multiplet.commutator_defect,
            warnings: multiplet.warnings.clone(),
        });
    }
    if open_shell {
        log.say(format!(
            "  NOTE this is the {} channel only. The other channel has its own Fock blocks \
             and therefore its own bands, velocities and masses; ask for it explicitly.",
            channel.label()
        ));
    }
    log.say(
        "  NOTE the bands use the matched orthogonal Hamiltonian interpolant and unfolded AO metric. \
         Its resolution is set by the supercell, not by k: a denser k does not add \
         information a larger --kpoints grid would."
            .to_string(),
    );

    let (messages, warnings) = log.into_parts();
    Ok(BandMassReport {
        k_fractional,
        k_cartesian: report.k_cartesian,
        replication,
        occupied_bands,
        degeneracy_tolerance: report.degeneracy_tolerance,
        open_shell,
        channel: channel.label(),
        worst_gradient_imaginary: report.worst_gradient_imaginary,
        worst_hermiticity_defect: report.worst_hermiticity_defect,
        rows,
        messages,
        warnings,
    })
}

// ---------------------------------------------------------------------------
// Electronic Boltzmann transport in CRTA (electronic Boltzmann transport)
// ---------------------------------------------------------------------------

/// One temperature of the transport ladder.
#[derive(Clone, Debug)]
pub struct TransportRow {
    /// Temperature (K).
    pub temperature_kelvin: f64,
    /// `kT` (Eh).
    pub kt: f64,
    /// The chemical potential used (Eh).
    pub chemical_potential: f64,
    /// Electrons per cell it reproduces.
    pub carriers_per_cell: f64,
    /// `|N(μ) − N_target|`.
    pub carrier_residual: f64,
    /// `σ/τ` in atomic units.
    pub sigma_over_tau: [[f64; 3]; 3],
    /// Componentwise arithmetic error estimate, excluding SCF and mesh error.
    pub sigma_roundoff_bound: [[f64; 3]; 3],
    /// `κ_e/τ` on the resolved subspace, in atomic units per kelvin.
    /// NaN when no conductivity direction is resolved.
    pub kappa_over_tau: [[f64; 3]; 3],
    /// Seebeck tensor in μV/K; NaN when no ratio direction is resolved.
    pub seebeck_microvolt_per_kelvin: [[f64; 3]; 3],
    /// Lorenz tensor in units of `(k_B/e)²`.
    pub lorenz: [[f64; 3]; 3],
    /// Isotropic Lorenz average over the CONDUCTING directions, `None` when
    /// no conductivity direction is resolved above arithmetic error.
    pub lorenz_average: Option<f64>,
    /// Principal `σ/τ`, ascending.
    pub sigma_principal: [f64; 3],
    /// How many conductivity directions are resolved above arithmetic error.
    pub conducting_directions: usize,
    /// `max |σ_{αβ} − σ_{βα}|`, MEASURED.
    pub onsager_defect: f64,
    /// `‖M¹ − P M¹ P‖`, MEASURED.
    pub range_defect: f64,
    /// Fermi-window-weighted DOS at `μ`.
    pub dos_at_mu: f64,
    /// Fraction of `tr σ` from the off-diagonal block of the multiplet
    /// velocity trace.
    pub degenerate_fraction: f64,
    /// Warnings raised at this temperature.
    pub warnings: Vec<String>,
}

/// The report-level CRTA transport result (design §11c surface object).
#[derive(Clone, Debug)]
pub struct TransportReport {
    /// The BvK replication the bands came from.
    pub replication: [usize; 3],
    /// The Γ-centered transport mesh.
    pub mesh: [usize; 3],
    /// Primitive-cell volume (bohr³).
    pub volume: f64,
    /// Whether the reference is open shell (both channels are summed under
    /// ONE chemical potential; there is no channel to choose).
    pub open_shell: bool,
    /// Electrons per cell the neutral crystal carries, before doping.
    pub electrons_per_cell: f64,
    /// Extra electrons per cell requested.
    pub doping_per_cell: f64,
    /// One row per temperature.
    pub rows: Vec<TransportRow>,
    pub messages: Vec<String>,
    pub warnings: Vec<String>,
}

/// Electronic Boltzmann transport in CRTA over a temperature ladder
/// (electronic Boltzmann transport).
///
/// **This is not the PHONON Boltzmann solver**, which design §18.1 (quasi-harmonic expansion and thermal transport) puts
/// out of scope by name. It is the closed-form electronic transport integral
/// over the analytic band velocities of band-derived quantities.
///
/// `σ` and `κ_e` come back DIVIDED BY the relaxation time, because CRTA makes
/// `τ` an input and nothing in a ground-state calculation determines one. The
/// Seebeck coefficient and the Lorenz number are `τ`-free and come back
/// outright.
///
/// On an OPEN-SHELL reference both spin channels are summed under ONE
/// chemical potential — which is the physical statement, and why there is no
/// channel to select here as there is for the magnetic and field drivers.
///
/// # Errors
/// [`GxtbError::InvalidInput`] for a molecular input, an empty temperature
/// list, or anything the transport integral itself refuses.
pub fn transport_report(
    calculator: &GxtbCalculator,
    primitive: &Molecule,
    scf_options: &GeneratedScfOptions,
    replication: [usize; 3],
    mesh: [usize; 3],
    temperatures: &[f64],
    doping_per_cell: f64,
    chemical_potential: Option<f64>,
) -> Result<TransportReport> {
    use super::boltzmann::{
        SOMMERFELD_LORENZ, TransportChannel, TransportRequest, boltzmann_transport,
    };
    use super::field::primitive_ao_positions;
    use super::ground_state::{BlochGroundState, ReferenceChannel};

    if temperatures.is_empty() {
        return Err(GxtbError::InvalidInput(
            "Boltzmann transport: give at least one temperature. There is no default: the \
             transport tensors are functions OF temperature, and picking one silently would \
             be choosing the answer"
                .to_string(),
        ));
    }
    let (supercell, state, _options) = supercell_state(
        calculator,
        primitive,
        replication,
        scf_options,
        "electronic Boltzmann transport",
    )?;
    let open_shell = state.electronic_state.alpha_density.is_some();
    let mut grounds = Vec::new();
    if open_shell {
        for channel in [ReferenceChannel::Alpha, ReferenceChannel::Beta] {
            grounds.push(BlochGroundState::from_supercell_state_for_spin(
                &state,
                &supercell.molecule,
                replication,
                channel,
            )?);
        }
    } else {
        grounds.push(BlochGroundState::from_supercell_state(
            &state,
            &supercell.molecule,
            replication,
        )?);
    }
    let mut images = Vec::with_capacity(grounds.len());
    for ground in &grounds {
        let ao_position =
            primitive_ao_positions(&state, &supercell.molecule, ground.nao_primitive)?;
        images.push(super::dk_sternheimer::BlochImages::of_unaliased_metric(
            ground,
            &ao_position,
            &state,
            &supercell.molecule,
        )?);
    }
    let channels: Vec<TransportChannel<'_>> = grounds
        .iter()
        .zip(images.iter())
        .map(|(ground, family)| TransportChannel {
            images: family,
            degeneracy: ground.f_max(),
            electrons_per_cell: ground.electrons_per_cell as f64,
        })
        .collect();
    let electrons_per_cell: f64 = channels.iter().map(|c| c.electrons_per_cell).sum();

    let mut log = ReportLog::new();
    log.say(format!(
        "electronic Boltzmann transport, CRTA (electronic Boltzmann transport): BvK {replication:?}, \
         transport mesh {mesh:?}, {} reference, {electrons_per_cell} electrons per cell, \
         doping {doping_per_cell:+}",
        if open_shell {
            "OPEN-SHELL (both channels summed under ONE chemical potential)"
        } else {
            "closed-shell"
        }
    ));
    log.say(
        "  NOTE this is the ELECTRONIC Boltzmann equation. The PHONON solver -- scattering \
         rates, the linearized phonon BTE, kappa_L -- is out of scope by name in the design notes \
         section 18.1 quasi-harmonic expansion and thermal transport and is NOT what this reports."
            .to_string(),
    );
    log.say(
        "  sigma and kappa_e are reported DIVIDED BY the relaxation time: CRTA makes tau an \
         input and no ground-state calculation determines one. The Seebeck coefficient and \
         the Lorenz number are tau-FREE and are reported outright."
            .to_string(),
    );

    let mut rows = Vec::with_capacity(temperatures.len());
    let mut volume = 0.0f64;
    for &kelvin in temperatures {
        let request = TransportRequest {
            mesh,
            temperature_kelvin: kelvin,
            chemical_potential,
            doping_per_cell,
            degeneracy_tolerance: None,
        };
        let result = boltzmann_transport(&channels, &request)?;
        volume = result.volume;
        let seebeck = result.seebeck_microvolt_per_kelvin();
        let lorenz_average = result.lorenz_average();
        log.say(format!(
            "  T = {kelvin:9.2} K  mu = {:+.9} Eh  N = {:.9}/cell  sigma/tau diag = \
             [{:.6e}, {:.6e}, {:.6e}]  S = {}  L = {}",
            result.chemical_potential,
            result.carriers_per_cell,
            result.sigma_over_tau[0][0],
            result.sigma_over_tau[1][1],
            result.sigma_over_tau[2][2],
            if result.conducting_directions > 0 {
                format!(
                    "diag [{:+.4}, {:+.4}, {:+.4}] uV/K",
                    seebeck[0][0], seebeck[1][1], seebeck[2][2]
                )
            } else {
                "n/a (conductivity unresolved)".into()
            },
            match lorenz_average {
                Some(value) => format!(
                    "{value:.6} (k_B/e)^2, Sommerfeld pi^2/3 = {SOMMERFELD_LORENZ:.6}, \
                     |L - pi^2/3| = {:.3e}",
                    (value - SOMMERFELD_LORENZ).abs()
                ),
                None => "n/a (conductivity unresolved)".to_string(),
            }
        ));
        if result.carrier_residual > 1.0e-10 {
            log.warn(format!(
                "WARNING [transport] at {kelvin} K the chemical potential reproduces \
                 {:.12} electrons per cell against a target that differs by {:.3e}; the \
                 bisection did not close",
                result.carriers_per_cell, result.carrier_residual
            ));
        }
        if result.onsager_defect != 0.0 {
            log.warn(format!(
                "WARNING [transport] at {kelvin} K the conductivity tensor is not symmetric \
                 by {:.3e}. tr_D(V_a V_b) = tr_D(V_b V_a) for Hermitian V, so this is an \
                 assembly fault, not a tolerance",
                result.onsager_defect
            ));
        }
        for line in &result.warnings {
            log.warn(line.clone());
        }
        rows.push(TransportRow {
            temperature_kelvin: kelvin,
            kt: result.kt,
            chemical_potential: result.chemical_potential,
            carriers_per_cell: result.carriers_per_cell,
            carrier_residual: result.carrier_residual,
            sigma_over_tau: result.sigma_over_tau,
            sigma_roundoff_bound: result.sigma_roundoff_bound,
            kappa_over_tau: result.kappa_over_tau,
            seebeck_microvolt_per_kelvin: seebeck,
            lorenz: result.lorenz,
            lorenz_average,
            sigma_principal: result.sigma_principal,
            conducting_directions: result.conducting_directions,
            onsager_defect: result.onsager_defect,
            range_defect: result.range_defect,
            dos_at_mu: result.dos_at_mu,
            degenerate_fraction: result.degenerate_fraction,
            warnings: result.warnings.clone(),
        });
    }
    if chemical_potential.is_some() {
        log.say(
            "  NOTE the chemical potential was SUPPLIED, so the carrier count is whatever \
             that mu implies rather than the crystal's own."
                .to_string(),
        );
    }
    log.say(
        "  NOTE the bands use the matched orthogonal Hamiltonian interpolant and unfolded AO metric. \
         A transport mesh finer than the BvK grid resolves the INTERPOLANT, not the crystal."
            .to_string(),
    );

    let (messages, warnings) = log.into_parts();
    Ok(TransportReport {
        replication,
        mesh,
        volume,
        open_shell,
        electrons_per_cell,
        doping_per_cell,
        rows,
        messages,
        warnings,
    })
}

// ---------------------------------------------------------------------------
// Wannier charge centre flow (Wannier charge centres)
// ---------------------------------------------------------------------------

/// The report-level Wannier charge centre flow (design §11c surface object).
#[derive(Clone, Debug)]
pub struct WannierFlowReport {
    /// The BvK replication the bands came from.
    pub replication: [usize; 3],
    /// The reciprocal axis the Wilson loop runs along.
    pub loop_axis: usize,
    /// The reciprocal axis the flow is parameterized by.
    pub flow_axis: usize,
    /// Fixed fractional coordinate on the third axis.
    pub offset: f64,
    /// Divisions of the Wilson loop.
    pub loop_divisions: usize,
    /// Flow points across the zone.
    pub flow_divisions: usize,
    /// Occupied bands the flow follows.
    pub bands: usize,
    /// `centres[j][p]` in `[0, 1)`, ascending within each flow point.
    pub centres: Vec<Vec<f64>>,
    /// `arg det W / 2π` at each flow point.
    pub total_phase: Vec<f64>,
    /// The Chern number from the WCC winding, in `dfpt::hall`'s sign
    /// convention.
    pub chern_winding: i64,
    /// The RAW forward winding, before that sign.
    pub total_phase_winding: f64,
    /// The SAME integer through the Fukui–Hatsugai–Suzuki plaquette sum — a
    /// genuinely different algorithm. `None` when the plaquette route refuses
    /// (no isolated manifold on its mesh), with the reason in `messages`.
    pub plaquette_chern: Option<i64>,
    /// Largest branch-corrected step of the total phase, in quanta.
    pub worst_phase_step: f64,
    /// `max ‖WᴴW − I‖`, MEASURED.
    pub worst_unitarity_defect: f64,
    /// `max |Σ_p x̄_p − arg det W/2π|`, MEASURED.
    pub worst_sum_defect: f64,
    /// Whether the reference is open shell.
    pub open_shell: bool,
    /// Which channel the bands are.
    pub channel: &'static str,
    pub messages: Vec<String>,
    pub warnings: Vec<String>,
}

/// The hybrid Wannier charge centre flow of a primitive cell (Wannier charge centres).
///
/// Runs BOTH routes to the Chern number — the winding of this flow and the
/// Fukui–Hatsugai–Suzuki plaquette sum of [`super::hall::chern_number`] — and
/// reports both, because two genuinely different algorithms agreeing is worth
/// more than either one alone. The plaquette algebra is not touched.
///
/// # Errors
/// [`GxtbError::InvalidInput`] for a molecular input, a spin request that does
/// not match the reference, or anything the flow itself refuses.
#[allow(clippy::too_many_arguments)]
pub fn wannier_flow_report(
    calculator: &GxtbCalculator,
    primitive: &Molecule,
    scf_options: &GeneratedScfOptions,
    replication: [usize; 3],
    loop_axis: usize,
    flow_axis: usize,
    offset: f64,
    loop_divisions: usize,
    flow_divisions: usize,
    spin: Option<super::ground_state::ReferenceChannel>,
) -> Result<WannierFlowReport> {
    use super::field::primitive_ao_positions;
    use super::ground_state::{BlochGroundState, ReferenceChannel};
    use super::hall::{CrystalManifold, chern_number};
    use super::wannier::wannier_charge_centres;

    let (supercell, state, _options) = supercell_state(
        calculator,
        primitive,
        replication,
        scf_options,
        "the Wannier charge centre flow",
    )?;
    let open_shell = state.electronic_state.alpha_density.is_some();
    let channel = match (open_shell, spin) {
        (false, None) => ReferenceChannel::Restricted,
        (false, Some(requested)) => {
            return Err(GxtbError::InvalidInput(format!(
                "the Wannier flow driver was asked for the {} spin channel of a CLOSED-SHELL \
                 reference, which has only one. Either drop the spin request or converge an \
                 open-shell state",
                requested.label()
            )));
        }
        (true, None) => ReferenceChannel::Alpha,
        (true, Some(ReferenceChannel::Restricted)) => {
            return Err(GxtbError::InvalidInput(
                "the Wannier flow driver was asked for the 'restricted' channel of an \
                 OPEN-SHELL reference, which has two: ask for alpha or beta"
                    .to_string(),
            ));
        }
        (true, Some(requested)) => requested,
    };
    let ground = if open_shell {
        BlochGroundState::from_supercell_state_for_spin(
            &state,
            &supercell.molecule,
            replication,
            channel,
        )?
    } else {
        BlochGroundState::from_supercell_state(&state, &supercell.molecule, replication)?
    };
    let ao_position = primitive_ao_positions(&state, &supercell.molecule, ground.nao_primitive)?;
    let occupied = ground.occupied_bands()?;
    let images = super::dk_sternheimer::BlochImages::of_unaliased_metric(
        &ground,
        &ao_position,
        &state,
        &supercell.molecule,
    )?;
    let manifold = CrystalManifold::new(&images, &ao_position, occupied)?;
    let flow = wannier_charge_centres(
        &manifold,
        loop_axis,
        flow_axis,
        offset,
        loop_divisions,
        flow_divisions,
    )?;

    let mut log = ReportLog::new();
    log.say(format!(
        "Wannier charge centre flow (Wannier charge centres): BvK {replication:?}, loop along \
         reciprocal axis {loop_axis}, flow along {flow_axis}, third axis at {offset}, \
         {loop_divisions} loop divisions x {flow_divisions} flow points, {occupied} occupied \
         bands, {} channel",
        channel.label()
    ));
    log.say(format!(
        "  Chern number from the WCC winding: C = {:+} (the winding before rounding was \
         {:+.9}; unlike the plaquette sum this construction is NOT exact on a finite mesh)",
        flow.chern_winding, flow.total_phase_winding
    ));
    // The SECOND route, on the same manifold and the same link overlaps.
    let plaquette_mesh = (loop_divisions.max(3), flow_divisions.max(3));
    let plaquette = match chern_number(&manifold, (loop_axis, flow_axis), offset, plaquette_mesh) {
        Ok(value) => {
            log.say(format!(
                "  Chern number from the Fukui-Hatsugai-Suzuki plaquette sum on a {}x{} mesh: \
                 C = {:+} (raw {:.12}, |C - round| {:.3e})",
                plaquette_mesh.0, plaquette_mesh.1, value.integer, value.value, value.deviation
            ));
            if value.integer != flow.chern_winding {
                return Err(GxtbError::InvalidInput(format!(
                    "Wannier topology is unresolved: winding {:+} and plaquette {:+} \
                     disagree on this mesh. Check the occupied/virtual gap and refine \
                     both meshes before assigning an integer",
                    flow.chern_winding, value.integer
                )));
            }
            Some(value.integer)
        }
        Err(error) => {
            return Err(GxtbError::InvalidInput(format!(
                "Wannier topology lacks a resolved independent plaquette check: {error}"
            )));
        }
    };
    log.say(format!(
        "  worst branch-corrected phase step {:.4} of a quantum; worst |W^H W - I| {:.3e} \
         (MEASURED, the finite-mesh Wilson loop is not exactly unitary); worst |sum of \
         eigenphases - arg det W|/2pi {:.3e}",
        flow.worst_phase_step, flow.worst_unitarity_defect, flow.worst_sum_defect
    ));
    for (index, row) in flow.centres.iter().enumerate() {
        log.say(format!(
            "  k_flow = {:.6}: x = {}",
            index as f64 / flow_divisions as f64,
            row.iter()
                .map(|v| format!("{v:.6}"))
                .collect::<Vec<_>>()
                .join(", ")
        ));
    }
    for line in &flow.warnings {
        log.warn(line.clone());
    }
    if open_shell {
        log.say(format!(
            "  NOTE this is the {} channel only. The other channel has its own Fock blocks \
             and therefore its own occupied subspace, centres and winding.",
            channel.label()
        ));
    }

    let (messages, warnings) = log.into_parts();
    Ok(WannierFlowReport {
        replication,
        loop_axis,
        flow_axis,
        offset,
        loop_divisions,
        flow_divisions,
        bands: flow.bands,
        centres: flow.centres,
        total_phase: flow.total_phase,
        chern_winding: flow.chern_winding,
        total_phase_winding: flow.total_phase_winding,
        plaquette_chern: plaquette,
        worst_phase_step: flow.worst_phase_step,
        worst_unitarity_defect: flow.worst_unitarity_defect,
        worst_sum_defect: flow.worst_sum_defect,
        open_shell,
        channel: channel.label(),
        messages,
        warnings,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn born_charge_source_round_trips_and_refuses() {
        assert_eq!(
            BornChargeSource::parse("model").expect("model"),
            BornChargeSource::Model
        );
        assert_eq!(
            BornChargeSource::parse("dfpt").expect("dfpt"),
            BornChargeSource::Dfpt
        );
        assert_eq!(BornChargeSource::Model.as_str(), "model");
        assert_eq!(BornChargeSource::Dfpt.as_str(), "dfpt");
        let err = BornChargeSource::parse("berry").expect_err("unknown source accepted");
        let text = err.to_string();
        assert!(text.contains("model") && text.contains("dfpt"), "{text}");
    }

    /// A molecule and a slab are refused BEFORE any SCF: all three
    /// observables normalize by `1/V` over a 3D cell.
    ///
    /// The refusals are pure input checks, so this test never runs an SCF —
    /// it is the cheap half of the surface contract, and the CLI/Python
    /// suites carry the expensive half.
    #[test]
    fn the_drivers_refuse_a_molecule_and_a_slab() {
        use crate::molecule::{Atom, Molecule};
        use crate::parameters::ParameterStore;
        let atoms = vec![
            Atom {
                atomic_number: 1,
                position: [0.0, 0.0, 0.0],
            },
            Atom {
                atomic_number: 1,
                position: [0.0, 0.0, 1.4],
            },
        ];
        let molecule = Molecule::new(atoms.clone(), 0).expect("molecule");
        let Ok(store) = ParameterStore::from_path("data/parameters") else {
            // No parameter tree relative to this CWD; the assertions below are
            // input checks that never reach the store, but the calculator
            // still has to be built.
            return;
        };
        let calculator = GxtbCalculator::new(store);
        let options = GeneratedScfOptions::default();
        let config = ResponseSolverConfig::default();
        let err = dielectric_tensor_report(&calculator, &molecule, &options, [1, 1, 1], &config)
            .expect_err("a molecule was accepted");
        assert!(err.to_string().contains("periodic input"), "{err}");
        let err = berry_polarization_report(&calculator, &molecule, &options, [1, 1, 1])
            .expect_err("a molecule was accepted");
        assert!(err.to_string().contains("periodic input"), "{err}");

        let slab = Molecule::new(atoms, 0).expect("molecule").with_cell(
            crate::periodic::Lattice::with_periodicity(
                [[6.0, 0.0, 0.0], [0.0, 6.0, 0.0], [0.0, 0.0, 20.0]],
                crate::periodic::Periodicity::new([true, true, false]).expect("slab mask"),
            )
            .expect("slab lattice"),
        );
        let err = born_charges_dfpt_report(&calculator, &slab, &options, [1, 1, 1], &config)
            .expect_err("a slab was accepted");
        assert!(
            matches!(err, GxtbError::NotImplemented { .. }),
            "a slab must be a typed NotImplemented refusal, got {err}"
        );
        // A zero replication is refused before the supercell is built.
        let bulk = Molecule::new(
            vec![Atom {
                atomic_number: 1,
                position: [0.0, 0.0, 0.0],
            }],
            0,
        )
        .expect("molecule")
        .with_cell(
            crate::periodic::Lattice::new([[6.0, 0.0, 0.0], [0.0, 6.0, 0.0], [0.0, 0.0, 6.0]])
                .expect("bulk lattice"),
        );
        let err = dielectric_tensor_report(&calculator, &bulk, &options, [1, 0, 1], &config)
            .expect_err("a zero replication was accepted");
        assert!(
            err.to_string().contains("positive in every direction"),
            "{err}"
        );
    }
}

#[cfg(test)]
mod hall_filling_tests {
    use super::{magnetic_filling_plateaus, ReportLog};
    use crate::magnetic::commensurate::{FluxRequest, MagneticCell, MagneticSupercell};
    use crate::periodic::Lattice;
    use faer::{c64, Mat};

    #[test]
    fn hall_plateaus_require_an_indirect_gap_in_the_requested_plane_and_count_spin() {
        for plane in [(0,1),(1,2)] {
            for shift in [0.0,4.0] {
                let lattice=Lattice::new([[1.,0.,0.],[0.,1.,0.],[0.,0.,1.]]).unwrap();
                let mut translations = vec![[0;3]];
                let mut amplitudes = vec![0.0];
                for (axis, distance, hopping) in [(plane.0,1,1.0),(plane.1,1,1.0),(plane.1,3,shift)] {
                    for sign in [-1,1] {
                        let mut t=[0;3]; t[axis] = sign*distance;
                        translations.push(t); amplitudes.push(hopping);
                    }
                }
                let block = |x| Mat::from_fn(1,1,|_,_|c64::new(x,0.0));
                let h = amplitudes.into_iter().map(block).collect();
                let s = (0..translations.len()).map(|i| block(if i==0 {1.0} else {0.0})).collect();
                let cell=MagneticCell::new(lattice,vec![[0.;3]],translations,h,s,plane).unwrap();
                let flux=FluxRequest::Fraction {numerator:1,denominator:3}.resolve(1.0,3,1e-10).unwrap();
                let magnetic=MagneticSupercell::new(&cell,flux);
                for single_spin in [true,false] {
                    let rows=magnetic_filling_plateaus(&magnetic,plane,(12,12),single_spin,&mut ReportLog::new()).unwrap();
                    let first=&rows[0];
                    assert_eq!(first.manifold_chern.unwrap().abs(),1);
                    if shift==0.0 {
                        assert!((first.indirect_gap - (3.0-3.0_f64.sqrt())).abs() < 1e-12);
                        let c=first.manifold_chern.unwrap()*if single_spin {1} else {2};
                        assert_eq!(first.chern,Some(c));
                        assert_eq!(first.sheet_conductance_si,Some(c as f64*crate::dfpt::hall::CONDUCTANCE_QUANTUM_E2_OVER_H));
                    } else {
                        assert!(first.indirect_gap < -13.0);
                        assert!(first.chern.is_none() && first.sheet_conductance_si.is_none());
                        assert!(first.refusal.is_some());
                    }
                }
            }
        }
    }
}
