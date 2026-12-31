// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Elastic constants: the 6x6 Voigt tensor `C_ij`, two routes.
//!
//! # The two routes, and which one is production
//!
//! * [`analytic_elastic_constants`] (design §7 (strain response)) is the PRODUCTION route and
//!   the `--elastic` default: the `2n+1` second derivative
//!   `V₀C_IJ = E^{(εε)}_frozen + Tr[F^{(ε_I)}P^{(ε_J)}] − Tr[S^{(ε_I)}W^{(ε_J)}]`
//!   over the six Voigt strain CPHF solves, with NO finite difference anywhere
//!   in the value. It serves closed-shell and unrestricted open-shell cells
//!   under the default physics, clamped-ion and relaxed-ion; every other
//!   configuration is a typed refusal naming its stage
//!   ([`analytic_route_blocker`]).
//! * [`elastic_constants`] is the CROSS GATE (design §15(a), `--elastic-fd`):
//!   central finite differences of the ANALYTIC periodic stress under the six
//!   Voigt strain probes (v0.4.0). It covers the configurations the
//!   analytic route refuses, and it is what the
//!   analytic tensor is measured against. Note that it differences the RAW
//!   stress `σ = W/V(ε)`, which at a cell carrying stress is NOT `∂²E/∂ε²`;
//!   the gate in `tests/internal_strain.rs` therefore transforms it per probe
//!   (`G(ε) = V(ε)·σ(ε)·(1+ε)⁻¹`, the same construction
//!   [`third_order`] uses) before comparing.
//!
//! # The two routes return DIFFERENT tensors at a stressed cell — in closed form
//!
//! The analytic route is `C_IJ = (1/V₀)∂²E/∂v_I∂v_J`, symmetric. The FD route
//! is the stress–strain coefficient `B_IJ = ∂σ_I/∂v_J` of the raw stress,
//! and differentiating `σ(ε) = G·(1+ε)ᵀ/V(ε)` gives
//!
//! ```text
//!   B_IJ = C_IJ + [σ·ε^J]_I − σ_I · tr ε^J
//! ```
//!
//! (`ε^J` the unit Voigt probe, `[·]_I` the Voigt read-out with the
//! off-diagonal pair averaged as [`stress_to_voigt`] does). At a cell at its
//! equilibrium volume and shape (`σ = 0`) the two are the same tensor; away
//! from it they differ at the size of the stress, and `B` is not symmetric.
//! `tests/elastic.rs::the_fd_route_is_the_analytic_tensor_plus_the_closed_form_stress_terms`
//! asserts the identity on both production entry points. For elastic
//! constants meant as material properties, relax the cell first
//! (`--cell-opt`); the report's `base_stress` says how far from `σ = 0` the
//! input was.
//!
//! # Strain convention (must match the stress being differentiated)
//! The probes use the SAME symmetric-strain convention as the periodic
//! stress machinery (periodic/THEORY.md §10, [`crate::periodic::Lattice::apply_strain`]):
//! row-vector form `r → (1+ε)r`, `A → A(1+ε)ᵀ`, atoms deforming AFFINELY
//! (fixed fractional coordinates). The differentiated stress is
//! `σ_αβ = (1/V) ∂E/∂ε_αβ` for exactly that parametrization
//! ([`crate::periodic_stress`]), so the FD quotient `Δσ/Δε` is the elastic
//! tensor with no hidden convention mismatch. The strain-application helper
//! here mirrors the (crate-private) FD-stress helper in
//! `calculator::periodic_fd` and delegates the cell transform to the shared
//! [`crate::periodic::Lattice::apply_strain`].
//!
//! # Voigt convention
//! Order `1..6 = xx, yy, zz, yz, xz, xy`. Shear probes are ENGINEERING
//! strains: a Voigt shear amplitude `γ` sets the tensor components
//! `ε_αβ = ε_βα = γ/2`. Since strain response §7 that placement is NOT written out
//! here: [`voigt_strain`] delegates to
//! [`crate::response::strain_frame::StrainBasis::Engineering`], the single
//! `CONV-VOIGT` amplitude map, which `--toec`/`--foec` ([`third_order`]),
//! the internal-strain and relaxed-ion routes ([`internal_strain`]) and the
//! Jet strain seeds
//! ([`crate::response::strain_response::voigt_strain_direction`]) all share.
//! Before that unification each path carried its own copy of the ½ and
//! `StrainBasis` had no production caller at all — the factor that moves
//! `C_44` by 2 to 4 and passes every symmetry check. So the columns are
//! `C_ij = ∂σ_i/∂ε_j^(eng)` — the
//! convention in which `B_Voigt = (C11+C22+C33+2(C12+C13+C23))/9` and cubic
//! `C44` is the yz-shear resistance. (The convention is gated, not assumed:
//! the integration tests verify `(E(+h)−E(−h))/(2h) = V·σ_voigt` per
//! component, which a tensor-vs-engineering shear mix-up fails by a factor
//! of 2.)
//!
//! # Clamped-ion vs relaxed-ion
//! `ElasticOptions::relax_ions = false` (clamped) freezes the affinely
//! deformed positions; `true` (relaxed) additionally relaxes the atomic
//! positions at FIXED strained cell before each stress evaluation (and
//! relaxes the reference once, so every probe measures the same internal
//! minimum). Crystals whose atoms all sit on inversion centers (rocksalt)
//! have zero internal strain — relaxed must equal clamped there, which the
//! gates use to validate the relaxation plumbing.
//!
//! # Units and scope
//! `C` in Eh/bohr³ ([`EH_PER_BOHR3_TO_GPA`] converts). Γ-point SCF only —
//! the same sampling as the underlying stress path; the small-cell BZ error
//! goes into the VALUES, not the tensor symmetries the gates check. Both
//! spin sectors are supported: [`crate::periodic_stress`] is analytic for
//! closed AND open shell (the standalone-OFX diagnostic config transparently
//! uses its internal FD fallback). Molecular input (no cell) is refused with
//! a typed error — there is no cell to strain.

pub mod christoffel;
pub mod eos;
pub mod internal_strain;
pub mod moduli;
pub mod piezo;
pub mod piezo_higher;
pub mod third_order;

use crate::calculator::{GxtbCalculator, periodic_stress};
use crate::error::{GxtbError, Result};
use crate::integrals::GeneratedScfOptions;
use crate::molecule::Molecule;
use crate::optimizer::{LbfgsOptions, optimize_molecule};
use crate::response::ResponseSolverConfig;
use crate::response::perturbation::Provenance;
use crate::response::strain_frame::StrainBasis;

use self::internal_strain::{InternalStrain, InternalStrainOptions};

/// Eh/bohr³ → GPa (the atomic unit of pressure, `Eh/a0³ = 2.9421026486e13
/// Pa`). The SAME numeric constant as the CLI `--stress` pressure report —
/// two conversion constants in one binary would eventually disagree.
pub const EH_PER_BOHR3_TO_GPA: f64 = 29_421.026_486;

/// Strain step handed to [`crate::periodic_stress`] for its internal FD
/// fallback (standalone-OFX only). Matches the CLI `--stress`/`--cell-opt`
/// value so an `--elastic` stress evaluation is the same evaluation those
/// paths perform.
pub(crate) const FALLBACK_FD_STRESS_STEP: f64 = 1.0e-4;

/// Options for [`elastic_constants`].
#[derive(Clone, Debug)]
pub struct ElasticOptions {
    /// Central-difference strain amplitude (dimensionless; engineering for
    /// shear components). Default `1e-3`: the analytic stress carries only
    /// the SCF plateau noise (~1e-8 Eh/bohr³ observed on the NaCl gate
    /// fixture), so the FD noise floor is ~5e-6 Eh/bohr³ at this step while
    /// the O(h²) truncation stays below that for |C| ~ 1e-3..1e-2 — smaller
    /// steps amplify noise, larger ones leave the linear-response regime.
    pub strain_step: f64,
    /// `false`: clamped-ion (positions deform affinely and stay). `true`:
    /// relaxed-ion (positions relaxed at fixed cell for the reference and
    /// for every strained probe).
    pub relax_ions: bool,
    /// Relaxed-ion only: L-BFGS iteration cap per relaxation. Exceeding it
    /// is a typed error, never a silent half-relaxed tensor.
    pub relax_max_iterations: usize,
    /// Relaxed-ion only: gradient RMS convergence threshold (Eh/bohr).
    /// Default 1e-6 — internal-strain forces at a 1e-3 strain are of order
    /// 1e-4 Eh/bohr, so the relaxation must resolve well below that for the
    /// internal-strain contribution to survive the FD quotient.
    pub relax_gradient_rms_tolerance: f64,
    /// Select the finite-difference cross gate (`B_IJ = ∂σ_I/∂ε_J`, 12 stress
    /// SCFs) instead of the analytic `2n+1` second derivative
    /// `C_IJ = (1/V) ∂²E/∂ε_I∂ε_J`. Default `false`: the analytic route,
    /// which is what `--elastic` has used since design §7 (strain response).
    ///
    /// Routes that build their own tensor from these options
    /// ([`moduli::elastic_moduli_report`], [`christoffel::christoffel_report`])
    /// read this flag and NAME the route they took; the two tensors are
    /// different objects away from a stress-free reference (see
    /// [`analytic_route_blocker`]), so a route that is not stated is a route
    /// that will be misquoted.
    pub finite_difference: bool,
    /// Solver for the analytic strain response, including its iteration limit.
    pub solver: ResponseSolverConfig,
}

impl Default for ElasticOptions {
    fn default() -> Self {
        Self {
            strain_step: 1.0e-3,
            relax_ions: false,
            relax_max_iterations: 100,
            relax_gradient_rms_tolerance: 1.0e-6,
            finite_difference: false,
            solver: ResponseSolverConfig::default(),
        }
    }
}

/// Result of [`elastic_constants`]. All tensors in Eh/bohr³.
#[derive(Clone, Debug)]
pub struct ElasticConstants {
    /// Engineering Voigt tangent in Eh/bohr³. The analytic route (`strain_step = 0`)
    /// returns the energy Hessian for symmetric increments of F around the current
    /// state, divided by its volume. The finite-difference route (`strain_step > 0`)
    /// returns the derivative of current Cauchy stress with respect to that strain.
    pub voigt: [[f64; 6]; 6],
    /// Voigt-average bulk modulus `(C11+C22+C33+2(C12+C13+C23))/9`
    /// (= `(C11+2C12)/3` for cubic symmetry), Eh/bohr³.
    pub bulk_modulus: f64,
    /// Analytic stress of the (relaxed, if `relax_ions`) reference
    /// geometry, Eh/bohr³. Non-zero when the input is not at its
    /// equilibrium cell; the E–V bulk-modulus cross-check needs its trace.
    pub base_stress: [[f64; 3]; 3],
    /// Which specification produced `voigt`.
    pub relaxed_ions: bool,
    /// Positive strain step for the Cauchy stress difference, or zero for the analytic Hessian.
    pub strain_step: f64,
}

impl ElasticConstants {
    /// The Voigt tensor converted to GPa.
    pub fn voigt_gpa(&self) -> [[f64; 6]; 6] {
        let mut out = self.voigt;
        for row in out.iter_mut() {
            for value in row.iter_mut() {
                *value *= EH_PER_BOHR3_TO_GPA;
            }
        }
        out
    }

    /// Voigt-average bulk modulus in GPa.
    pub fn bulk_modulus_gpa(&self) -> f64 {
        self.bulk_modulus * EH_PER_BOHR3_TO_GPA
    }

    /// `max_ij |C_ij − C_ji|` (Eh/bohr³) — the energy-Hessian symmetry the
    /// exact tensor obeys; for the FD tensor it measures the noise floor.
    pub fn symmetry_deviation(&self) -> f64 {
        let mut worst = 0.0_f64;
        for i in 0..6 {
            for j in (i + 1)..6 {
                worst = worst.max((self.voigt[i][j] - self.voigt[j][i]).abs());
            }
        }
        worst
    }

    /// Cauchy-relation violation `C12 − C44` (Eh/bohr³). DIAGNOSTIC only:
    /// the relation holds for central two-body force fields at zero
    /// pressure, which g-xTB is not — a large violation is physics, not a
    /// bug, so this must never become a hard gate.
    pub fn cauchy_violation(&self) -> f64 {
        self.voigt[0][1] - self.voigt[3][3]
    }

    /// Zener anisotropy `A = 2·C44/(C11 − C12)`. DIAGNOSTIC only (cubic
    /// crystals are NOT elastically isotropic — NaCl has A ≈ 0.7); `None`
    /// when `C11 ≈ C12` leaves the ratio meaningless.
    pub fn zener_ratio(&self) -> Option<f64> {
        let denominator = self.voigt[0][0] - self.voigt[0][1];
        if denominator.abs() < 1.0e-12 {
            None
        } else {
            Some(2.0 * self.voigt[3][3] / denominator)
        }
    }
}

/// The strain tensor of one Voigt probe: `component` 0..2 sets
/// `ε_kk = amplitude`; 3..5 (yz, xz, xy) set BOTH tensor components to
/// `amplitude/2`, so `amplitude` is the ENGINEERING shear (module docs).
///
/// The placement is NOT written out here any more: it is
/// [`StrainBasis::Engineering`] from the single convention registry
/// (`CONV-VOIGT`, [`crate::response::strain_frame`]), so `--elastic`,
/// `--toec`/`--foec` ([`third_order`]), the internal-strain routes
/// ([`internal_strain`]) and the strain response strain seeds
/// ([`crate::response::strain_response::voigt_strain_direction`]) cannot
/// drift apart by the factor of 2 (one shear index) or 4 (`C_44`) a second
/// hand-written copy of the amplitude map would introduce.
pub fn voigt_strain(component: usize, amplitude: f64) -> Result<[[f64; 3]; 3]> {
    voigt_strain_in(StrainBasis::Engineering, component, amplitude)
}

/// [`voigt_strain`] in an explicit [`StrainBasis`] (`CONV-VOIGT`): the
/// amplitude sets `ε_ij = ε_ji = w_I·v_I` for a shear
/// ([`StrainBasis::shear_weight`], ½ engineering / 1 tensor) and
/// `ε_ii = v_I` for a normal component.
pub fn voigt_strain_in(
    basis: StrainBasis,
    component: usize,
    amplitude: f64,
) -> Result<[[f64; 3]; 3]> {
    if !amplitude.is_finite() {
        return Err(GxtbError::InvalidInput(format!(
            "Voigt strain amplitude must be finite, got {amplitude}"
        )));
    }
    // Range check through the registry so ONE table owns the index order and
    // its error wording.
    basis.shear_weight(component)?;
    let mut voigt = [0.0; 6];
    voigt[component] = amplitude;
    Ok(basis.tensor_from_voigt(&voigt))
}

/// A symmetric 3x3 stress tensor as the Voigt 6-vector
/// `(σxx, σyy, σzz, σyz, σxz, σxy)`; the off-diagonal pairs are averaged so
/// FD asymmetry noise cannot leak into one shear component twice.
pub fn stress_to_voigt(stress: &[[f64; 3]; 3]) -> [f64; 6] {
    [
        stress[0][0],
        stress[1][1],
        stress[2][2],
        0.5 * (stress[1][2] + stress[2][1]),
        0.5 * (stress[0][2] + stress[2][0]),
        0.5 * (stress[0][1] + stress[1][0]),
    ]
}

/// Apply a (not necessarily symmetric) strain/deformation `1+ε` to cell AND
/// positions: `A → A(1+ε)ᵀ` via [`crate::periodic::Lattice::apply_strain`],
/// `r → (1+ε)r` — the affine deformation with fixed fractional coordinates
/// that the periodic stress differentiates (module docs). Charge, spin
/// multiplicity ride along unchanged.
pub fn strained_molecule(molecule: &Molecule, strain: &[[f64; 3]; 3]) -> Result<Molecule> {
    let cell = molecule.cell().ok_or_else(|| {
        GxtbError::InvalidInput("cannot strain a molecule without a periodic cell".to_string())
    })?;
    let strained_cell = cell.apply_strain(strain)?;
    let mut atoms = molecule.atoms().to_vec();
    for atom in atoms.iter_mut() {
        let r = atom.position;
        for (alpha, row) in strain.iter().enumerate() {
            atom.position[alpha] = r[alpha] + row[0] * r[0] + row[1] * r[1] + row[2] * r[2];
        }
    }
    Ok(Molecule::with_charge_and_multiplicity(
        atoms,
        molecule.total_charge(),
        molecule.spin_multiplicity(),
    )?
    .with_cell(strained_cell))
}

/// Elastic constants `C_ij = ∂σ_i/∂ε_j` by central differences of the
/// analytic periodic stress over `±strain_step` for each of the 6 Voigt
/// strains (12 stress evaluations, i.e. 12 SCF solves clamped-ion; plus one
/// position relaxation per probe when `relax_ions`).
///
/// Errors (typed, never a wrong tensor): molecular input (no cell), a
/// non-finite / non-positive / out-of-regime strain step, any SCF failure,
/// and — relaxed-ion only — a position relaxation that does not converge
/// within the configured thresholds.
pub fn elastic_constants(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    scf_options: &GeneratedScfOptions,
    options: &ElasticOptions,
) -> Result<ElasticConstants> {
    if molecule.cell().is_none() {
        return Err(GxtbError::InvalidInput(
            "elastic constants require a periodic input (a cell): C_ij is the strain \
             derivative of the crystal stress, and a molecule has no cell to strain"
                .to_string(),
        ));
    }
    let h = options.strain_step;
    if !(h.is_finite() && h > 0.0 && h < 0.1) {
        return Err(GxtbError::InvalidInput(format!(
            "elastic strain step must satisfy 0 < h < 0.1 (linear-response FD regime), \
             got {h}"
        )));
    }

    // Stress probes need no Cartesian derivative buffers; the relaxed-ion
    // position relaxations do (analytic forces).
    let mut stress_scf = scf_options.clone();
    stress_scf.include_derivative_buffers = false;

    // Relaxed-ion: relax the REFERENCE once so all 12 probes deform the
    // same internal minimum — otherwise the ± probes would relax toward
    // (possibly different) minima from a non-stationary start and the
    // central difference would mix internal relaxation with elasticity.
    let reference = if options.relax_ions {
        relax_positions(
            calculator,
            molecule,
            scf_options,
            options,
            "the reference cell",
        )?
    } else {
        molecule.clone()
    };

    let base_stress = periodic_stress(calculator, &reference, &stress_scf, FALLBACK_FD_STRESS_STEP)
        .map_err(|error| crate::calculator::probe_error(error, "elastic reference stress"))?;

    let mut voigt = [[0.0; 6]; 6];
    for component in 0..6 {
        let mut probes = [[0.0; 6]; 2];
        for (slot, sign) in [1.0_f64, -1.0_f64].into_iter().enumerate() {
            let strain = voigt_strain(component, sign * h)?;
            let mut probe = strained_molecule(&reference, &strain)?;
            if options.relax_ions {
                probe = relax_positions(
                    calculator,
                    &probe,
                    scf_options,
                    options,
                    &format!("Voigt strain probe {} ({:+e})", component + 1, sign * h),
                )?;
            }
            let stress = periodic_stress(calculator, &probe, &stress_scf, FALLBACK_FD_STRESS_STEP)
                .map_err(|error| {
                    crate::calculator::probe_error(
                        error,
                        &format!(
                            "elastic stress probe axis {component} strain {:+e}",
                            sign * h
                        ),
                    )
                })?;
            probes[slot] = stress_to_voigt(&stress);
        }
        for (row, column_value) in voigt.iter_mut().zip(
            probes[0]
                .iter()
                .zip(probes[1].iter())
                .map(|(plus, minus)| (plus - minus) / (2.0 * h)),
        ) {
            row[component] = column_value;
        }
    }

    // Voigt-average bulk modulus over the raw tensor; the i<->j average is
    // implicit in the double sum, so FD asymmetry cancels here.
    let mut bulk = 0.0;
    for row in voigt.iter().take(3) {
        for value in row.iter().take(3) {
            bulk += value;
        }
    }
    bulk /= 9.0;

    Ok(ElasticConstants {
        voigt,
        bulk_modulus: bulk,
        base_stress,
        relaxed_ions: options.relax_ions,
        strain_step: h,
    })
}

// ---------------------------------------------------------------------------
// The ANALYTIC route (design §7 (strain response)) — the production default
// ---------------------------------------------------------------------------

/// Relaxed-ion pieces of an [`AnalyticElasticConstants`] — present only when
/// the ions were relaxed.
#[derive(Clone, Debug)]
pub struct AnalyticIonRelaxation {
    /// The analytic internal-strain tensor `Λ_{κβ,I} = ∂²E/∂v_I∂R_κβ`
    /// (Eh/bohr) in [`crate::response::strain_frame::MixedDerivativeFrame::PreStrainAffine`],
    /// the frame `C^rel` is an identity in (theory §9).
    pub internal_strain: InternalStrain,
    /// The subtracted `(1/V) ΛᵀΦ⁺Λ` (Eh/bohr³), engineering Voigt.
    pub correction: [[f64; 6]; 6],
    /// `max |Φ·t|` over the three normalized rigid translations (Eh/bohr²):
    /// how well the Γ Hessian obeys the acoustic sum rule the pseudo-inverse
    /// projects on. Reported, never imposed.
    pub acoustic_residual: f64,
    /// Hessian modes kept in the pseudo-inverse (`3N − 3` when the acoustic
    /// space is exactly the three translations).
    pub modes_kept: usize,
}

/// The ANALYTIC elastic constants and everything a caller needs to judge them
/// (design §2.2: the verdict travels with the numbers).
#[derive(Clone, Debug)]
pub struct AnalyticElasticConstants {
    /// The tensor that was asked for — clamped-ion, or relaxed-ion when
    /// [`ElasticOptions::relax_ions`]. `strain_step` is `0.0`: nothing in
    /// this route is differenced.
    pub constants: ElasticConstants,
    /// The clamped-ion tensor (Eh/bohr³). Equal to `constants.voigt` unless
    /// the ions were relaxed.
    pub clamped: [[f64; 6]; 6],
    /// `E^{(εε)}_frozen` (Eh), engineering Voigt — the first of the two
    /// `2n+1` blocks, before the `1/V₀` normalization.
    pub frozen: [[f64; 6]; 6],
    /// `Tr[F^{(I)}P^{(J)}] − Tr[S^{(I)}W^{(J)}]` (Eh) — the response block.
    pub response: [[f64; 6]; 6],
    /// `max |C_IJ − C_JI|` (Eh/bohr³) on the NON-symmetrised clamped-ion
    /// assembly: the interchange identity of the six strain solves, MEASURED
    /// (design §15(c)), never imposed.
    pub interchange_asymmetry: f64,
    /// Relaxed-ion only.
    pub relaxation: Option<AnalyticIonRelaxation>,
    /// Every strain CPHF solve (and, for the relaxed-ion tensor, the Γ
    /// Hessian's own CPHF) converged. Read from the solvers, never assumed.
    pub converged: bool,
    /// The solvers' `WARNING [cpscf]` lines, verbatim; empty when
    /// `converged`.
    pub warnings: Vec<String>,
    /// [`Provenance::Analytic`] when every solve converged, else
    /// [`Provenance::Unconverged`] with the worst residual and its iterations.
    pub provenance: Provenance,
}

impl AnalyticElasticConstants {
    /// Acoustic-sum-rule residual of the analytic `Λ`
    /// (`max_{β,I} |Σ_κ Λ_{κβ,I}|`, Eh/bohr), or `None` for a clamped-ion
    /// tensor. A rigid translation changes no energy, so the exact value is
    /// zero — this is a measurement of how close the assembly gets.
    pub fn internal_strain_acoustic_residual(&self) -> Option<f64> {
        self.relaxation
            .as_ref()
            .map(|relaxation| relaxation.internal_strain.acoustic_residual())
    }
}

/// Why the ANALYTIC route cannot serve this configuration, as one clause fit
/// to print after "the analytic elastic route is unavailable: " — or `None`
/// when it can.
///
/// ONE screen, shared by [`analytic_elastic_constants`] and by the CLI, so the
/// two cannot disagree about which cells take the analytic route; and it reads
/// only the options, so the refusal costs no SCF (a refusal that costs an hour
/// is a bug report, not a guard).
///
/// The clauses are exactly the configurations
/// [`crate::response::strain_response::strain_fock_derivatives`] and the
/// frozen functional refuse by name — a partial `F^{(ε)}` would produce a
/// plausible, wrong `U^ε` that every symmetry gate passes.
pub fn analytic_route_blocker(
    molecule: &Molecule,
    scf_options: &GeneratedScfOptions,
) -> Option<String> {
    // The restricted and the unrestricted reference both carry the clamped-ion
    // and the relaxed-ion tensor. The match is exhaustive on purpose: a
    // reference class added later has to state its route here to compile.
    match scf_options.reference_class_for(molecule) {
        crate::integrals::ReferenceClass::Restricted
        | crate::integrals::ReferenceClass::Unrestricted { .. } => {
            strain_configuration_blocker(scf_options)
        }
    }
}

/// The clauses of [`analytic_route_blocker`] that do NOT depend on the
/// reference class: the configurations whose strain carriers (`F^{(ε)}`,
/// the frozen functional's strain tangent) are not derived, for either the
/// restricted or the unrestricted reference. The analytic third and fourth
/// derivatives with STRAIN slots read this screen after their own
/// reference-class allow-list.
pub(crate) fn strain_configuration_blocker(scf_options: &GeneratedScfOptions) -> Option<String> {
    if scf_options.electric_field.is_some() {
        return Some(
            "an external field under PBC is a d/dk perturbation whose strain response is not \
             defined through the molecular -F.R channel — the periodic electric-field response (design §6)"
                .to_string(),
        );
    }
    if scf_options.solvation.is_some() {
        return Some(
            "the solvation operator's strain response (Born radii, SASA, shape descriptor) is \
             not derived — the generic solvation value paths (design §1.3)"
                .to_string(),
        );
    }
    if scf_options.iterate_qvszp_basis_charges {
        return Some(
            "the ITERATED q-vSZP basis makes the shells depend on the converged density, and \
             the strain carriers are built on the cold EEQ-BC basis (the same guard \
             periodic_analytic_stress carries)"
                .to_string(),
        );
    }
    let kt = scf_options.resolved_electronic_kt();
    if kt > 0.0 && kt.is_finite() {
        return Some(format!(
            "a finite electronic temperature (kt = {kt:.6e} Eh): the strain CPHF builds its \
             reference from the aufbau propagator, so the occupation response and the \
             Fermi-level shift would be missing under an analytic label — metallic DFPT (design §3)"
        ));
    }
    None
}

/// The ANALYTIC elastic constants of design §7 (strain response) — the `2n+1` second
/// derivative, NOT a finite difference:
///
/// ```text
///   V₀ · C_IJ = E^{(εε)}_frozen + Tr[F^{(ε_I)} P^{(ε_J)}] − Tr[S^{(ε_I)} W^{(ε_J)}]
/// ```
///
/// over the six Voigt strain CPHF solves `U^ε`, in the ENGINEERING Voigt
/// convention of [`voigt_strain`] (`CONV-VOIGT`). `relax_ions = true` adds the
/// internal-strain relaxation `C^rel = C − (1/V) ΛᵀΦ⁺Λ` with the analytic `Λ`
/// and the analytic Γ Hessian (acoustic modes projected out) — ONE Hessian
/// instead of the 13 L-BFGS relaxations the finite-difference route needs.
///
/// Cost: one SCF, one order-2 six-direction Jet pass over the frozen
/// functional, six strain solves (plus, under `relax_ions`, the `3N × 6` mixed
/// Jet block, the production `F^{(R)}` columns and one Γ Hessian) — against
/// the 12 (or 13) full SCFs of [`elastic_constants`].
///
/// # The cross gate, which design §15(a) forbids deleting
/// [`elastic_constants`] stays the finite-difference reference. It differences
/// the RAW stress `σ = W/V(ε)`, which at a cell that carries stress is not
/// `∂²E/∂ε²`; the comparison in `tests/internal_strain.rs` therefore builds the
/// reference through the per-probe `G(ε) = V(ε)·σ(ε)·(1+ε)⁻¹` transform
/// (`frame_corrected_elastic_reference`) and meets this route at `9.456e-8`
/// (distorted NaCl) / `1.510e-7` (ideal NaCl) Eh/bohr³ against the design §7
/// bound of `1e-5`. `docs/development.md` §strain response carries the diagnosis.
///
/// # Relaxed-ion: the reference is relaxed first, exactly as on the FD route
/// `C^rel` is an identity at the internal minimum. Under `relax_ions` the
/// positions are relaxed at fixed cell with the SAME L-BFGS
/// [`elastic_constants`] uses for its reference (analytic forces,
/// [`ElasticOptions::relax_gradient_rms_tolerance`] /
/// [`ElasticOptions::relax_max_iterations`]), and the analytic tensor is
/// assembled at that minimum — one relaxation and one Hessian where the FD
/// route needs 13 relaxations. `strain_step` is inert on this route.
///
/// # Errors
/// Molecular input (no cell) is [`GxtbError::InvalidInput`]; a configuration
/// outside the analytic route's scope — [`analytic_route_blocker`] — is a
/// typed [`GxtbError::NotImplemented`] naming the stage that owns it, never a
/// silently different tensor; a reference relaxation that does not converge
/// is the same typed error the FD route raises.
pub fn analytic_elastic_constants(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    scf_options: &GeneratedScfOptions,
    options: &ElasticOptions,
) -> Result<AnalyticElasticConstants> {
    // design §12 PERF instrumentation: one scope per CALL, so each
    // periodic property has a total to attribute its children against.
    let _profile = crate::profiler::profile_scope("elastic.analytic_constants");
    if molecule.cell().is_none() {
        return Err(GxtbError::InvalidInput(
            "analytic elastic constants require a periodic input (a cell): C_IJ is the second \
             strain derivative of the crystal energy, and a molecule has no cell to strain"
                .to_string(),
        ));
    }
    if let Some(reason) = analytic_route_blocker(molecule, scf_options) {
        return Err(GxtbError::NotImplemented {
            feature: format!(
                "the analytic (2n+1) elastic constants for this configuration: {reason}. The \
                 finite-difference route elastic::elastic_constants (--elastic-fd) covers it"
            ),
            stage: "strain response (design §7)".to_string(),
        });
    }
    let solver = &options.solver;
    if matches!(
        scf_options.reference_class_for(molecule),
        crate::integrals::ReferenceClass::Unrestricted { .. }
    ) {
        return if options.relax_ions {
            analytic_relaxed_ion_open_shell(calculator, molecule, scf_options, options, solver)
        } else {
            analytic_clamped_ion_open_shell(calculator, molecule, scf_options, solver)
        };
    }
    if !options.relax_ions {
        let report = crate::response::strain_frozen::analytic_clamped_ion_elastic_report(
            calculator,
            molecule,
            scf_options,
            StrainBasis::Engineering,
            solver,
        )?;
        return Ok(AnalyticElasticConstants {
            clamped: report.constants.voigt,
            constants: report.constants,
            frozen: report.frozen,
            response: report.response,
            interchange_asymmetry: report.asymmetry,
            relaxation: None,
            converged: report.converged,
            warnings: report.warnings,
            provenance: report.provenance,
        });
    }
    let strain_options = InternalStrainOptions {
        basis: StrainBasis::Engineering,
        ..InternalStrainOptions::default()
    };
    // `C^rel = C − (1/V)ΛᵀΦ⁺Λ` is an identity AT the internal minimum
    // (theory §9), and the finite-difference route answers the relaxed-ion
    // question by relaxing the reference first. So does this one — with the
    // SAME relaxation (`relax_positions`, analytic forces, the same thresholds
    // and the same typed error when it does not converge), so the two routes
    // differentiate the same geometry instead of this one refusing an input
    // the other accepts. A geometry already at its minimum (every rocksalt
    // atom sits on an inversion centre) leaves the L-BFGS at iteration 0 and
    // the positions untouched.
    let reference = relax_positions(
        calculator,
        molecule,
        scf_options,
        options,
        "the reference cell of the analytic relaxed-ion tensor",
    )?;
    let (clamped, relaxed) = crate::response::strain_frozen::analytic_relaxed_ion_elastic_report(
        calculator,
        &reference,
        scf_options,
        &strain_options,
        solver,
    )?;
    // `relaxed.relaxed` is the clamped tensor minus the internal-strain
    // correction; everything else on the report (the base stress, the Voigt
    // bulk modulus) is rebuilt from it rather than carried over, so the
    // returned `ElasticConstants` describes the tensor it holds.
    let voigt = relaxed.relaxed;
    let bulk_modulus =
        (voigt[0][0] + voigt[1][1] + voigt[2][2] + 2.0 * (voigt[0][1] + voigt[0][2] + voigt[1][2]))
            / 9.0;
    Ok(AnalyticElasticConstants {
        constants: ElasticConstants {
            voigt,
            bulk_modulus,
            base_stress: clamped.constants.base_stress,
            relaxed_ions: true,
            strain_step: 0.0,
        },
        clamped: relaxed.clamped,
        frozen: clamped.frozen,
        response: clamped.response,
        interchange_asymmetry: clamped.asymmetry,
        relaxation: Some(AnalyticIonRelaxation {
            internal_strain: relaxed.internal_strain,
            correction: relaxed.internal_strain_correction,
            acoustic_residual: relaxed.acoustic_residual,
            modes_kept: relaxed.modes_kept,
        }),
        converged: relaxed.converged,
        warnings: relaxed.warnings,
        provenance: relaxed.provenance,
    })
}

/// The source tensor and the verdict of the SCF or strain-response evaluations behind it.
pub(crate) struct ElasticTensorEvaluation {
    pub constants: ElasticConstants,
    pub converged: bool,
    pub provenance: Provenance,
    pub warnings: Vec<String>,
}

/// The clamped-ion analytic tensor of an UNRESTRICTED cell (v0.6.0 plan A2),
/// in the same report shape as the restricted one.
fn analytic_clamped_ion_open_shell(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    scf_options: &GeneratedScfOptions,
    solver: &crate::response::solver_config::ResponseSolverConfig,
) -> Result<AnalyticElasticConstants> {
    let blocks = crate::response::strain_response_uhf::clamped_ion_elastic_blocks_unrestricted(
        calculator,
        molecule,
        scf_options,
        solver,
    )?;
    let clamped = analytic_clamped_from_blocks(&blocks);
    let voigt = clamped.voigt;
    let bulk_modulus = (voigt[0][0]
        + voigt[1][1]
        + voigt[2][2]
        + 2.0 * (voigt[0][1] + voigt[0][2] + voigt[1][2]))
        / 9.0;
    Ok(AnalyticElasticConstants {
        clamped: voigt,
        constants: ElasticConstants {
            voigt,
            bulk_modulus,
            base_stress: clamped.base_stress,
            relaxed_ions: false,
            strain_step: 0.0,
        },
        frozen: blocks.frozen,
        response: blocks.response,
        interchange_asymmetry: clamped.asymmetry,
        relaxation: None,
        converged: blocks.status.converged,
        warnings: clamped.warnings,
        provenance: blocks.status.provenance(),
    })
}

/// The open-shell RELAXED-ion tensor (v0.6.0 plan A2): the reference cell is
/// relaxed as on the closed-shell route, then ONE open-shell state gives the
/// clamped blocks and the open-shell `Λ`
/// (`strain_response_uhf::relaxed_ion_elastic_blocks_unrestricted`), the
/// open-shell analytic Γ Hessian gives `Φ`, and
/// `C^rel = C − (1/V) ΛᵀΦ⁺Λ` in the pre-strain affine frame (theory §9).
fn analytic_relaxed_ion_open_shell(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    scf_options: &GeneratedScfOptions,
    options: &ElasticOptions,
    solver: &crate::response::solver_config::ResponseSolverConfig,
) -> Result<AnalyticElasticConstants> {
    let reference = relax_positions(
        calculator,
        molecule,
        scf_options,
        options,
        "the reference cell of the analytic open-shell relaxed-ion tensor",
    )?;
    let blocks = crate::response::strain_response_uhf::relaxed_ion_elastic_blocks_unrestricted(
        calculator,
        &reference,
        scf_options,
        solver,
    )?;
    let internal = blocks.internal_strain(
        crate::response::strain_frame::MixedDerivativeFrame::PreStrainAffine,
    )?;
    let residual_force = blocks
        .forces
        .iter()
        .flatten()
        .fold(0.0_f64, |worst, value| worst.max(value.abs()));
    if residual_force > 1.0e-4 {
        return Err(GxtbError::InvalidInput(format!(
            "relaxed-ion elastic constants need a geometry at INTERNAL equilibrium; the largest \
             residual force after the relaxation is {residual_force:.3e} Eh/bohr"
        )));
    }
    let clamped = analytic_clamped_from_blocks(&blocks);
    let hessian = crate::hessian::analytic_hessian_report(calculator, &reference, scf_options)?;
    let internal_strain::StrainRelaxation { correction, acoustic_residual, modes_kept } =
        internal_strain::strain_relaxation(
            &hessian.cartesian,
            reference.len(),
            &internal.lambda,
            blocks.volume,
            crate::response::strain_frame::StrainBasis::Engineering,
        )?;
    let voigt: [[f64; 6]; 6] =
        std::array::from_fn(|i| std::array::from_fn(|j| clamped.voigt[i][j] - correction[i][j]));
    let bulk_modulus =
        (voigt[0][0] + voigt[1][1] + voigt[2][2] + 2.0 * (voigt[0][1] + voigt[0][2] + voigt[1][2]))
            / 9.0;
    let converged = blocks.status.converged && hessian.converged;
    let mut warnings = clamped.warnings;
    warnings.extend(hessian.warnings.iter().cloned());
    let provenance = match (blocks.status.provenance(), hessian.provenance) {
        (Provenance::Analytic, other) => other,
        (other, _) => other,
    };
    Ok(AnalyticElasticConstants {
        clamped: clamped.voigt,
        constants: ElasticConstants {
            voigt,
            bulk_modulus,
            base_stress: clamped.base_stress,
            relaxed_ions: true,
            strain_step: 0.0,
        },
        frozen: blocks.frozen,
        response: blocks.response,
        interchange_asymmetry: clamped.asymmetry,
        relaxation: Some(AnalyticIonRelaxation {
            internal_strain: internal,
            correction,
            acoustic_residual,
            modes_kept,
        }),
        converged,
        warnings,
        provenance,
    })
}

struct ClampedFromBlocks {
    voigt: [[f64; 6]; 6],
    base_stress: [[f64; 3]; 3],
    asymmetry: f64,
    warnings: Vec<String>,
}

fn analytic_clamped_from_blocks(
    blocks: &crate::response::strain_response_uhf::UnrestrictedElasticBlocks,
) -> ClampedFromBlocks {
    let volume = blocks.volume;
    let voigt: [[f64; 6]; 6] = std::array::from_fn(|i| {
        std::array::from_fn(|j| (blocks.frozen[i][j] + blocks.response[i][j]) / volume)
    });
    let mut asymmetry = 0.0_f64;
    for i in 0..6 {
        for j in 0..6 {
            asymmetry = asymmetry.max((voigt[i][j] - voigt[j][i]).abs());
        }
    }
    let mut base_stress = [[0.0; 3]; 3];
    for (index, &(a, b)) in crate::response::strain_frame::VOIGT_PAIRS.iter().enumerate() {
        base_stress[a][b] = blocks.first[index] / volume;
        base_stress[b][a] = blocks.first[index] / volume;
    }
    let mut warnings = Vec::new();
    if !blocks.status.converged {
        warnings.push(format!(
            "WARNING [cpscf] open-shell strain response: a leg solve did not converge (max \
             relative residual {:.3e})",
            blocks.status.max_residual
        ));
    }
    ClampedFromBlocks { voigt, base_stress, asymmetry, warnings }
}

pub(crate) fn evaluate_elastic_tensor(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    scf_options: &GeneratedScfOptions,
    options: &ElasticOptions,
    finite_difference: bool,
) -> Result<ElasticTensorEvaluation> {
    if finite_difference {
        let constants = elastic_constants(calculator, molecule, scf_options, options)?;
        return Ok(ElasticTensorEvaluation {
            constants,
            converged: true, // Each SCF was checked before differencing.
            provenance: Provenance::FiniteDifference {
                step: options.strain_step,
            },
            warnings: Vec::new(),
        });
    }
    let analytic = analytic_elastic_constants(calculator, molecule, scf_options, options)?;
    Ok(ElasticTensorEvaluation {
        constants: analytic.constants,
        converged: analytic.converged,
        provenance: analytic.provenance,
        warnings: analytic.warnings,
    })
}

/// Relax atomic positions at FIXED cell (the cell rides along unchanged on
/// every trial inside [`crate::optimize_molecule`]) with analytic periodic
/// forces. Non-convergence is a typed error: a half-relaxed probe would
/// yield a plausible wrong `C`, which is worse than no answer.
///
/// `pub(crate)` because [`piezo_higher`] needs the SAME relaxation at every
/// strained corner of its outer stencil: `∂u/∂v = −Φ⁺Λ` is an equilibrium
/// identity, so a relaxed-ion derivative taken at an unrelaxed corner is not
/// the relaxed-ion derivative. One policy, one code path.
pub(crate) fn relax_positions(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    scf_options: &GeneratedScfOptions,
    options: &ElasticOptions,
    label: &str,
) -> Result<Molecule> {
    let mut relax_scf = scf_options.clone();
    relax_scf.include_derivative_buffers = true;
    let lbfgs = LbfgsOptions {
        max_iterations: options.relax_max_iterations,
        gradient_rms_tolerance: options.relax_gradient_rms_tolerance,
        initial_step: 0.05,
        max_line_search: 32,
        ..LbfgsOptions::default()
    };
    let result = optimize_molecule(molecule, &lbfgs, |trial| {
        let (point, state) = calculator.calculate_with_generated_state(trial, relax_scf.clone())?;
        crate::calculator::require_converged_probe(
            &state,
            &format!("elastic position relaxation at {label}"),
        )?;
        Ok((point.energy.free_energy(), point.gradient.clone()))
    })?;
    if !result.converged {
        return Err(GxtbError::InvalidInput(format!(
            "relaxed-ion elastic constants: position relaxation at {label} did not reach \
             gradient rms {:.1e} Eh/bohr within {} iterations — tighten the SCF or loosen \
             the relaxation thresholds",
            options.relax_gradient_rms_tolerance, options.relax_max_iterations
        )));
    }
    Ok(result.molecule)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::molecule::Atom;
    use crate::parameters::ParameterStore;
    use crate::periodic::Lattice;

    fn triclinic_fixture() -> Molecule {
        let atoms = vec![
            Atom {
                atomic_number: 8,
                position: [0.0, 0.0, 0.0],
            },
            Atom {
                atomic_number: 1,
                position: [1.43, 0.0, 1.11],
            },
            Atom {
                atomic_number: 1,
                position: [-1.43, 0.25, 1.11],
            },
        ];
        let cell =
            Lattice::new([[7.0, 0.0, 0.0], [0.3, 7.1, 0.0], [-0.2, 0.25, 6.9]]).expect("cell");
        Molecule::new(atoms, 0).expect("molecule").with_cell(cell)
    }

    /// Invert `1+ε` exactly (3x3 adjugate) so the round-trip test below can
    /// demand bit-closeness instead of the O(ε²) slack of applying `−ε`.
    fn inverse_deformation(strain: &[[f64; 3]; 3]) -> [[f64; 3]; 3] {
        let mut f = [[0.0; 3]; 3];
        for (alpha, row) in strain.iter().enumerate() {
            for (beta, value) in row.iter().enumerate() {
                f[alpha][beta] = value + if alpha == beta { 1.0 } else { 0.0 };
            }
        }
        let det = f[0][0] * (f[1][1] * f[2][2] - f[1][2] * f[2][1])
            - f[0][1] * (f[1][0] * f[2][2] - f[1][2] * f[2][0])
            + f[0][2] * (f[1][0] * f[2][1] - f[1][1] * f[2][0]);
        assert!(det.abs() > 1.0e-12, "deformation not invertible");
        let mut inv = [[0.0; 3]; 3];
        for alpha in 0..3 {
            for beta in 0..3 {
                // Adjugate: cofactor of the TRANSPOSED position.
                let r0 = (beta + 1) % 3;
                let r1 = (beta + 2) % 3;
                let c0 = (alpha + 1) % 3;
                let c1 = (alpha + 2) % 3;
                inv[alpha][beta] = (f[r0][c0] * f[r1][c1] - f[r0][c1] * f[r1][c0]) / det;
            }
        }
        // Return ε' with 1+ε' = (1+ε)⁻¹.
        for (alpha, row) in inv.iter_mut().enumerate() {
            row[alpha] -= 1.0;
        }
        inv
    }

    /// Part gate: the Voigt probe builder puts the amplitude where the
    /// convention says — diagonal components verbatim, shear components as
    /// γ/2 on BOTH tensor slots (engineering shear). A γ-vs-γ/2 mistake
    /// here would scale every C_i4..C_i6 column by 2 (~100% error on C44).
    #[test]
    fn voigt_strain_places_components_per_convention() {
        for component in 0..3 {
            let strain = voigt_strain(component, 2.5e-3).expect("diagonal probe");
            for alpha in 0..3 {
                for beta in 0..3 {
                    let expected = if alpha == beta && alpha == component {
                        2.5e-3
                    } else {
                        0.0
                    };
                    assert_eq!(strain[alpha][beta], expected);
                }
            }
        }
        let pairs = [(3, 1, 2), (4, 0, 2), (5, 0, 1)];
        for (component, alpha, beta) in pairs {
            let strain = voigt_strain(component, 2.5e-3).expect("shear probe");
            assert_eq!(strain[alpha][beta], 1.25e-3);
            assert_eq!(strain[beta][alpha], 1.25e-3);
            let off_mass: f64 = strain.iter().flatten().map(|value| value.abs()).sum();
            assert_eq!(off_mass, 2.5e-3, "probe {component} leaks off its slots");
        }
        assert!(voigt_strain(6, 1.0e-3).is_err());
        assert!(voigt_strain(0, f64::NAN).is_err());
    }

    /// Part gate: straining by ε and then by the EXACT inverse deformation
    /// returns cell vectors and positions bit-close (≤1e-12 bohr on a
    /// ~7 bohr cell — pure round-off; a wrong transform order, a
    /// transposed ε, or a cell/position inconsistency shows up at the ~1e-3
    /// level of the strain itself).
    #[test]
    fn strain_followed_by_exact_inverse_is_identity() {
        let base = triclinic_fixture();
        let strain = [
            [1.3e-3, 0.4e-3, -0.2e-3],
            [0.4e-3, -0.8e-3, 0.6e-3],
            [-0.2e-3, 0.6e-3, 0.5e-3],
        ];
        let forward = strained_molecule(&base, &strain).expect("forward strain");
        let back =
            strained_molecule(&forward, &inverse_deformation(&strain)).expect("inverse strain");
        let base_cell = base.cell().expect("cell").vectors();
        let back_cell = back.cell().expect("cell").vectors();
        for alpha in 0..3 {
            for beta in 0..3 {
                assert!(
                    (base_cell[alpha][beta] - back_cell[alpha][beta]).abs() < 1.0e-12,
                    "cell round-trip off at ({alpha},{beta})"
                );
            }
        }
        for (before, after) in base.atoms().iter().zip(back.atoms().iter()) {
            for axis in 0..3 {
                assert!(
                    (before.position[axis] - after.position[axis]).abs() < 1.0e-12,
                    "position round-trip off"
                );
            }
        }
    }

    /// Part gate: an isotropic probe scales the volume by exactly (1+e)³ —
    /// the affine transform must move cell and positions consistently, and
    /// the volume factor in σ = (1/V)∂E/∂ε hangs off this.
    #[test]
    fn isotropic_strain_scales_volume_cubically() {
        let base = triclinic_fixture();
        let e = 3.0e-3;
        let strain = [[e, 0.0, 0.0], [0.0, e, 0.0], [0.0, 0.0, e]];
        let strained = strained_molecule(&base, &strain).expect("strained");
        let expected = base.cell().expect("cell").volume() * (1.0 + e).powi(3);
        let actual = strained.cell().expect("cell").volume();
        assert!(
            ((actual - expected) / expected).abs() < 1.0e-12,
            "volume scaling: got {actual}, expected {expected}"
        );
    }

    /// Part gate: the stress→Voigt map reads the right slots and averages
    /// the off-diagonal pairs.
    #[test]
    fn stress_to_voigt_reads_and_symmetrizes() {
        let stress = [[1.0, 6.0, 5.0], [6.2, 2.0, 4.0], [5.4, 4.6, 3.0]];
        let voigt = stress_to_voigt(&stress);
        assert_eq!(voigt[0], 1.0);
        assert_eq!(voigt[1], 2.0);
        assert_eq!(voigt[2], 3.0);
        assert!((voigt[3] - 4.3).abs() < 1.0e-15);
        assert!((voigt[4] - 5.2).abs() < 1.0e-15);
        assert!((voigt[5] - 6.1).abs() < 1.0e-15);
    }

    /// Typed refusals fire BEFORE any SCF: molecular input and a step
    /// outside the FD regime (an empty parameter store proves no SCF ran —
    /// it could not succeed).
    #[test]
    fn refuses_molecular_input_and_bad_steps_before_any_scf() {
        let calculator = GxtbCalculator::new(ParameterStore::new());
        let gasphase = Molecule::new(
            vec![Atom {
                atomic_number: 10,
                position: [0.0, 0.0, 0.0],
            }],
            0,
        )
        .expect("atom");
        let err = elastic_constants(
            &calculator,
            &gasphase,
            &GeneratedScfOptions::default(),
            &ElasticOptions::default(),
        )
        .expect_err("molecular input must be refused");
        assert!(
            err.to_string().contains("periodic input"),
            "unexpected message: {err}"
        );

        let crystal = triclinic_fixture();
        for bad_step in [0.0, -1.0e-3, 0.5, f64::NAN] {
            let options = ElasticOptions {
                strain_step: bad_step,
                ..ElasticOptions::default()
            };
            let err = elastic_constants(
                &calculator,
                &crystal,
                &GeneratedScfOptions::default(),
                &options,
            )
            .expect_err("out-of-regime strain step must be refused");
            assert!(
                err.to_string().contains("strain step"),
                "unexpected message: {err}"
            );
        }
    }

    /// The ANALYTIC route's scope screen and its typed refusals fire BEFORE
    /// any SCF (an empty parameter store proves none ran — it could not
    /// succeed): molecular input is an input statement (`InvalidInput`);
    /// every configuration outside the analytic route's scope is a
    /// `NotImplemented` naming a stage and pointing at the FD route; and the
    /// default closed-shell cell passes the screen, so the production
    /// `--elastic` default is the analytic route rather than a silent
    /// fallback.
    #[test]
    fn analytic_route_screen_and_refusals_fire_before_any_scf() {
        let calculator = GxtbCalculator::new(ParameterStore::new());
        let gasphase = Molecule::new(
            vec![Atom {
                atomic_number: 10,
                position: [0.0, 0.0, 0.0],
            }],
            0,
        )
        .expect("atom");
        let err = analytic_elastic_constants(
            &calculator,
            &gasphase,
            &GeneratedScfOptions::default(),
            &ElasticOptions::default(),
        )
        .expect_err("molecular input must be refused");
        assert!(
            matches!(err, GxtbError::InvalidInput(ref message) if message.contains("periodic input")),
            "molecular input must be an InvalidInput statement, got {err}"
        );

        let crystal = triclinic_fixture();
        let open_shell = Molecule::with_charge_and_multiplicity(crystal.atoms().to_vec(), 0, 3)
            .expect("triplet")
            .with_cell(crystal.cell().expect("cell").clone());
        for cell in [&crystal, &open_shell] {
            assert_eq!(
                analytic_route_blocker(cell, &GeneratedScfOptions::default()),
                None,
                "the default closed-shell and open-shell cells take the analytic route"
            );
        }
        let field = GeneratedScfOptions {
            electric_field: Some([0.0, 0.0, 1.0e-3]),
            ..GeneratedScfOptions::default()
        };
        let iterated = GeneratedScfOptions {
            iterate_qvszp_basis_charges: true,
            ..GeneratedScfOptions::default()
        };
        let mut smeared = GeneratedScfOptions::default();
        smeared.scf.electronic_kt = Some(1.0e-3);
        let cases: [(&str, &Molecule, &GeneratedScfOptions, &str); 4] = [
            ("open shell, finite etemp", &open_shell, &smeared, "metallic DFPT"),
            (
                "external field",
                &crystal,
                &field,
                "periodic electric-field response",
            ),
            ("iterated basis", &crystal, &iterated, "shells depend"),
            ("finite etemp", &crystal, &smeared, "metallic DFPT"),
        ];
        for (label, molecule, options, marker) in cases {
            let reason = analytic_route_blocker(molecule, options)
                .unwrap_or_else(|| panic!("{label}: the screen must name a blocker"));
            assert!(
                reason.contains(marker),
                "{label}: the blocker must name its stage/cause ({marker}): {reason}"
            );
            let err = analytic_elastic_constants(
                &calculator,
                molecule,
                options,
                &ElasticOptions::default(),
            )
            .expect_err("an out-of-scope configuration must be refused");
            match err {
                GxtbError::NotImplemented { feature, stage } => {
                    assert!(
                        feature.contains(marker) && feature.contains("--elastic-fd"),
                        "{label}: the refusal must carry the reason and point at the FD \
                         route: {feature}"
                    );
                    assert!(stage.contains("strain response"), "{label}: stage {stage}");
                }
                other => panic!("{label}: expected NotImplemented, got {other}"),
            }
        }
    }

    /// The GPa conversion and the derived diagnostics are pure arithmetic on
    /// the stored tensor — pin them on a synthetic C so a unit slip cannot
    /// hide behind SCF tolerances.
    #[test]
    fn derived_quantities_from_synthetic_tensor() {
        let mut voigt = [[0.0; 6]; 6];
        voigt[0][0] = 2.0e-3;
        voigt[1][1] = 2.0e-3;
        voigt[2][2] = 2.0e-3;
        voigt[0][1] = 1.0e-3;
        voigt[1][0] = 1.0e-3;
        voigt[0][2] = 1.0e-3;
        voigt[2][0] = 1.0e-3;
        voigt[1][2] = 1.0e-3;
        voigt[2][1] = 1.0e-3;
        voigt[3][3] = 0.4e-3;
        voigt[4][4] = 0.4e-3;
        voigt[5][5] = 0.4e-3;
        let constants = ElasticConstants {
            voigt,
            bulk_modulus: (2.0e-3 + 2.0 * 1.0e-3) / 3.0,
            base_stress: [[0.0; 3]; 3],
            relaxed_ions: false,
            strain_step: 1.0e-3,
        };
        assert!(
            (constants.bulk_modulus_gpa() - constants.bulk_modulus * EH_PER_BOHR3_TO_GPA).abs()
                < 1.0e-12
        );
        assert!((constants.voigt_gpa()[0][0] - 2.0e-3 * EH_PER_BOHR3_TO_GPA).abs() < 1.0e-9);
        assert_eq!(constants.symmetry_deviation(), 0.0);
        assert!((constants.cauchy_violation() - 0.6e-3).abs() < 1.0e-15);
        let zener = constants.zener_ratio().expect("C11 != C12");
        assert!((zener - 0.8).abs() < 1.0e-12);
    }
}
