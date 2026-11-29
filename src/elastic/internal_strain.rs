// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Internal strain `Λ_{κβ,I} = ∂²E/∂v_I ∂R_κβ` and the relaxed-ion elastic
//! constants `C^rel = C − (1/V) ΛᵀΦ⁺Λ` (design §7 (strain response), theory §9).
//!
//! # The two routes, and why the FRAME is a parameter and not a comment
//!
//! The Maxwell relation of theory §9 says the same second derivative is
//! reachable two ways,
//!
//! ```text
//!   ∂(V σ_I)/∂R_κβ |_{cell fixed}  =  ∂²E/∂v_I ∂R_κβ  =  −∂F̃_κβ/∂v_I ,
//!   F̃_κβ(ε) = Σ_γ (1+ε)_γβ F_κγ(ε)          (the AFFINE-frame force)
//! ```
//!
//! and both sides are only equal in ONE displacement parametrization: the
//! pre-strain affine frame `r_κ = (1+ε)(r⁰_κ + u_κ)`
//! ([`MixedDerivativeFrame::PreStrainAffine`]). Differentiating the ORDINARY
//! Cartesian force `F_κβ(ε)` of the strained cell instead answers the
//! post-strain question `r_κ = (1+ε)r⁰_κ + u_κ`, and the two differ by
//! `−δ_jβ F_κi` — symmetrized over the Voigt pair with the
//! [`StrainBasis`] weight ([`MixedDerivativeFrame::affine_force_correction`]).
//! That term VANISHES at equilibrium, which is exactly why a gate run on a
//! relaxed fixture cannot see a frame mistake: every fixture in this module's
//! tests is deliberately pre-stressed.
//!
//! Neither route picks its frame implicitly here. [`ForceStrainRoutes`]
//! computes BOTH force differentiations and stores the analytic correction
//! beside them, so `pre − post == correction` is a measurable identity rather
//! than an assumption, and [`InternalStrain::frame`] records which frame the
//! returned `Λ` is in.
//!
//! # Which route is the reference (measured)
//!
//! They are not equally good, and the difference is a step-scan result, not a
//! preference. On the distorted-NaCl gate fixture
//! (`tests/internal_strain.rs`, `max |Λ| = 7.56e-2` Eh/bohr):
//!
//! ```text
//!   stress route   |L(h) − L(h/2)| = 3.501e-4 → 8.784e-5   ratio 3.986  (O(h²))
//!   force route    |R(s) − R(s/2)| = 1.355e-3 → 7.426e-4 → 3.793e-4 → 6.688e-4
//!                                                            (falls, then RISES: 1/s noise)
//!   SCF-energy arbiter, Richardson limit, probe entry: 1.65827e-2
//!   stress route,       Richardson limit, same entry:  1.66619e-2  (dev 7.9e-5)
//!   force route at s = 1e-3,              same entry:  1.70127e-2  (dev 3.5e-4)
//! ```
//!
//! So [`internal_strain_from_stress`] is the route to CONSUME (and the one
//! [`relaxed_ion_elastic_constants`] uses), and [`force_strain_routes`] is an
//! independent cross check whose ~`3e-4` Eh/bohr floor is its own SCF force
//! noise, NOT a term missing from theory §9. An earlier reading of that floor
//! as a stress-versus-force inconsistency is withdrawn: it came from scanning
//! only the stress route's step. What the force route IS good for is the
//! frame, because `−δ_jβ F_κi` is `3.45e-3` here — an order of magnitude
//! above its noise.
//!
//! # Provenance and status (cross-gate providers, not the strain response production route)
//!
//! Both routes are FINITE DIFFERENCES of an ANALYTIC first derivative (the
//! analytic periodic stress; the analytic periodic forces). They therefore
//! carry [`Provenance::FiniteDifference`] and are the CROSS GATES of the
//! analytic `Λ` of design §7, not the production route: the analytic tensor is
//! [`crate::response::strain_response::analytic_internal_strain`] (and the
//! clamped-ion / relaxed-ion tensors
//! [`crate::elastic::analytic_elastic_constants`]), whose `2n+1` form is
//! `E^{(Rε)}_frozen + Tr[F^{(R)}P^{(ε)}] − Tr[S^{(R)}W^{(ε)}]` over the six
//! `U^ε` solves. The module docs of
//! [`crate::response::strain_response`] carry the carrier-by-carrier ledger.
//! design §15(a) forbids deleting these routes: the Maxwell two-route
//! measurement in `tests/internal_strain.rs` is what the analytic `Λ` is held
//! to (`≤ 1e-5` Eh/bohr after Richardson), exactly as
//! `elastic::elastic_constants` — differenced in the ANALYTIC ROUTE'S FRAME,
//! `tests/internal_strain.rs::frame_corrected_elastic_reference` — is the
//! cross gate of the `2n+1` clamped-ion tensor.
//!
//! # Convergence reporting (design §2.2, "authoritative or absent")
//!
//! Every SCF behind a differenced tensor either converged or is REPORTED as
//! not having converged; nothing is assumed. The force route holds each
//! generated state and reads its inner SCF verdict (`converged`, final
//! residual, cycles — the same fields `hessian::numerical` reads), so under
//! `permit_unconverged_scf = true` an unconverged probe comes back as
//! `converged = false` with a `WARNING [internal-strain]` line naming the
//! probe, and the provenance becomes [`Provenance::Unconverged`] through the
//! single mapping site [`Provenance::from_convergence_with`]. The stress
//! route differences [`periodic_stress`], which checks each generated state
//! before returning its tensor. A finite unfinished probe is a typed error.
//!
//! # Units and scope
//!
//! `Λ` in Eh/bohr (per unit Voigt amplitude), `C` in Eh/bohr³. Γ-point,
//! closed shell, periodic input only — every entry refuses a molecule with a
//! typed error, because there is no cell to strain.

use crate::calculator::{GxtbCalculator, periodic_stress};
use crate::elastic::{
    ElasticConstants, ElasticOptions, FALLBACK_FD_STRESS_STEP, elastic_constants,
    strained_molecule, stress_to_voigt, voigt_strain_in,
};
use crate::error::{GxtbError, Result};
use crate::integrals::GeneratedScfOptions;
use crate::matrix::Matrix;
use crate::molecule::Molecule;
use crate::response::perturbation::Provenance;
use crate::response::strain_frame::{MixedDerivativeFrame, StrainBasis, VOIGT_PAIRS};
use crate::scf::{EigenDecomposition, generalized_symmetric_eigen};

/// Options for the internal-strain routes.
#[derive(Clone, Debug)]
pub struct InternalStrainOptions {
    /// Central-difference Voigt strain amplitude (dimensionless, ENGINEERING
    /// for shears when `basis` is [`StrainBasis::Engineering`]) of the FORCE
    /// route. Default `1e-3`, the value [`ElasticOptions`] uses, so `Λ` and
    /// `C` are differenced on the same stencil width.
    ///
    /// This route is the NOISIER of the two, and no step choice fixes that.
    /// Measured on the distorted-NaCl gate fixture (`tests/internal_strain.rs`,
    ///), whole-tensor max norm of `|R(s) − R(s/2)|`:
    /// `1.355e-3` (4e-3→2e-3), `7.426e-4`, `3.793e-4`, then back UP to
    /// `6.688e-4` at `s = 2.5e-4` — O(s²) truncation while `s` is large,
    /// `1/s` amplification of ~`3e-7` Eh/bohr of SCF plateau noise in the
    /// analytic periodic forces once it is small. The best achievable
    /// accuracy on that decade is ~`2.5e-4` Eh/bohr against `max |Λ| ≈ 7.6e-2`,
    /// i.e. ~0.3 %. Prefer [`internal_strain_from_stress`] for a number that
    /// is consumed; this route exists to be an INDEPENDENT check of it and of
    /// the frame (`CONV-FRAME`), which is a job it does well because the
    /// frame term is an order of magnitude above its noise.
    pub strain_step: f64,
    /// Central-difference Cartesian displacement (bohr) of the stress route.
    /// Default `5e-3` — the analytic stress carries ~1e-8 Eh/bohr³ of SCF
    /// plateau noise, so `V·Δσ/2h` has a ~1e-5 Eh/bohr floor at this step
    /// while `Λ` itself is O(1e-2..1e-1) on a pre-stressed fixture.
    ///
    /// This route IS a textbook O(h²) central difference: on the same
    /// fixture the successive increments are `3.501e-4` (1e-2→5e-3) and
    /// `8.784e-5` (5e-3→2.5e-3), ratio `3.986`, and the `h → 0` Richardson
    /// limit agrees with the SCF-ENERGY reference (four energies per entry,
    /// no analytic derivative on either leg) to `7.9e-5` Eh/bohr. The gate
    /// asserts that ratio, because everything the module claims about the
    /// force route rests on this one being the converging reference.
    pub displacement_step: f64,
    /// Which Voigt amplitude the derivative is taken with respect to
    /// (`CONV-VOIGT`). The crate default is [`StrainBasis::Engineering`],
    /// the convention of [`crate::elastic::voigt_strain`] and of
    /// [`elastic_constants`].
    pub basis: StrainBasis,
    /// Which displacement parametrization the returned `Λ` is expressed in
    /// (`CONV-FRAME`). Default [`MixedDerivativeFrame::PreStrainAffine`] —
    /// the frame of the Maxwell relation and of `C^rel`.
    pub frame: MixedDerivativeFrame,
}

impl Default for InternalStrainOptions {
    fn default() -> Self {
        Self {
            strain_step: 1.0e-3,
            displacement_step: 5.0e-3,
            basis: StrainBasis::Engineering,
            frame: MixedDerivativeFrame::PreStrainAffine,
        }
    }
}

/// Which first derivative was differenced to produce a `Λ`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InternalStrainRoute {
    /// `∂(V σ_I)/∂R_κβ` at FIXED cell — a Cartesian central difference of the
    /// analytic periodic stress. Natively [`MixedDerivativeFrame::PreStrainAffine`]:
    /// the stress differentiates `E` with the atoms carried affinely, and the
    /// displaced reference position is then carried affinely too.
    StressCoordinate,
    /// `−∂F̃_κβ/∂v_I` — a strain central difference of the analytic periodic
    /// forces, in whichever frame the force was taken in.
    ForceStrain,
    /// The ANALYTIC `2n+1` form of design §7 (strain response), `R` as the
    /// Hellmann–Feynman index over the six strain solves:
    /// `E^{(Rε)}_frozen + Tr[F^{(R)}P^{(ε)}] − Tr[S^{(R)}W^{(ε)}]`
    /// ([`crate::response::strain_frozen::analytic_internal_strain_report`]).
    /// Natively [`MixedDerivativeFrame::PostStrainCartesian`] (the Jet seed's
    /// frame) and converted through the registry rule.
    Analytic,
}

/// An internal-strain tensor with the conventions it was measured in.
#[derive(Clone, Debug)]
pub struct InternalStrain {
    /// `Λ[3κ+β][I] = ∂²E/∂v_I ∂R_κβ` (Eh/bohr per unit Voigt amplitude), in
    /// [`Self::frame`] and [`Self::basis`]. Deliberately NOT symmetrized or
    /// projected — the acoustic sum rule `Σ_κ Λ_{κβ,I} = 0` stays a
    /// measurable gate.
    pub lambda: Vec<[f64; 6]>,
    /// Which first derivative was differenced.
    pub route: InternalStrainRoute,
    /// The displacement parametrization `lambda` is expressed in.
    pub frame: MixedDerivativeFrame,
    /// The Voigt amplitude convention `lambda` is expressed in.
    pub basis: StrainBasis,
    /// Cartesian forces `F_κ = −∂E/∂R_κ` (Eh/bohr) of the reference geometry.
    /// The frame correction is built from these and vanishes with them.
    pub base_forces: Vec<[f64; 3]>,
    /// `[3κ+β][I]` = the term ADDED to a post-strain mixed derivative to reach
    /// the pre-strain one ([`MixedDerivativeFrame::affine_force_correction`]).
    /// Reported so a caller can see whether the frame mattered at all.
    pub frame_correction: Vec<[f64; 6]>,
    /// Each force evaluation reports its SCF verdict. Stress probes return an
    /// error if their SCF has not converged.
    pub converged: bool,
    /// `WARNING [internal-strain]` lines naming every probe whose SCF did
    /// not converge, verbatim; empty when `converged`.
    pub warnings: Vec<String>,
    /// [`Provenance::FiniteDifference`] when `converged`, else
    /// [`Provenance::Unconverged`] with the worst final SCF residual and the
    /// cycles spent on it — through [`Provenance::from_convergence_with`].
    pub provenance: Provenance,
}

impl InternalStrain {
    /// Largest `|Λ|` — the non-vacuity measure a gate must clear.
    pub fn max_abs(&self) -> f64 {
        self.lambda
            .iter()
            .flatten()
            .fold(0.0_f64, |worst, value| worst.max(value.abs()))
    }

    /// Largest `|frame_correction|` (Eh/bohr). Identically zero at internal
    /// equilibrium; a gate that wants to prove the frame term does work must
    /// assert this is LARGE, not small.
    pub fn max_frame_correction(&self) -> f64 {
        self.frame_correction
            .iter()
            .flatten()
            .fold(0.0_f64, |worst, value| worst.max(value.abs()))
    }

    /// Acoustic-sum-rule residual `max_{β,I} |Σ_κ Λ_{κβ,I}|` (Eh/bohr): a
    /// rigid translation of every atom changes no energy, so the column sums
    /// of `Λ` must vanish.
    pub fn acoustic_residual(&self) -> f64 {
        let atoms = self.lambda.len() / 3;
        let mut worst = 0.0_f64;
        for beta in 0..3 {
            for voigt in 0..6 {
                let mut sum = 0.0;
                for atom in 0..atoms {
                    sum += self.lambda[3 * atom + beta][voigt];
                }
                worst = worst.max(sum.abs());
            }
        }
        worst
    }

    /// Re-express this tensor in `target` using the stored reference forces.
    /// Identity when the frames already agree.
    pub fn in_frame(&self, target: MixedDerivativeFrame) -> Result<Self> {
        if target == self.frame {
            return Ok(self.clone());
        }
        let mut lambda = self.lambda.clone();
        for (coordinate, row) in lambda.iter_mut().enumerate() {
            let (atom, beta) = (coordinate / 3, coordinate % 3);
            let force =
                *self
                    .base_forces
                    .get(atom)
                    .ok_or_else(|| GxtbError::DimensionMismatch {
                        context: "internal-strain reference forces".to_string(),
                        expected: format!("at least {} atoms", atom + 1),
                        actual: format!("{} atoms", self.base_forces.len()),
                    })?;
            for (voigt, value) in row.iter_mut().enumerate() {
                *value = self
                    .frame
                    .convert(target, self.basis, voigt, beta, force, *value)?;
            }
        }
        Ok(Self {
            lambda,
            frame: target,
            ..self.clone()
        })
    }
}

/// Both force differentiations of one fixture, with the analytic frame term
/// beside them — the object the `CONV-FRAME` gate reads.
#[derive(Clone, Debug)]
pub struct ForceStrainRoutes {
    /// `−∂F_κβ/∂v_I`, the ORDINARY Cartesian force of the strained cell
    /// ([`MixedDerivativeFrame::PostStrainCartesian`]).
    pub post_strain_cartesian: Vec<[f64; 6]>,
    /// `−∂F̃_κβ/∂v_I` with `F̃_κβ = Σ_γ (1+ε)_γβ F_κγ`
    /// ([`MixedDerivativeFrame::PreStrainAffine`]).
    pub pre_strain_affine: Vec<[f64; 6]>,
    /// [`MixedDerivativeFrame::affine_force_correction`] on the REFERENCE
    /// forces: what `pre − post` must equal.
    pub analytic_correction: Vec<[f64; 6]>,
    /// Reference forces (Eh/bohr).
    pub base_forces: Vec<[f64; 3]>,
    /// The Voigt convention both rows are expressed in.
    pub basis: StrainBasis,
    /// Every SCF behind these rows (the reference and the 12 strained
    /// probes) converged — read from each generated state's own verdict,
    /// never assumed (module docs).
    pub converged: bool,
    /// `WARNING [internal-strain]` lines naming every probe whose SCF did
    /// not converge, verbatim; empty when `converged`.
    pub warnings: Vec<String>,
    /// [`Provenance::FiniteDifference`] when `converged`, else
    /// [`Provenance::Unconverged`] (worst final SCF residual, its cycles).
    pub provenance: Provenance,
}

impl ForceStrainRoutes {
    /// `max |(pre − post) − correction|` (Eh/bohr): zero up to the finite
    /// difference truncation IF the frame rule and its Voigt weight are
    /// right. A factor-2 weight slip or a transposed `(i,j)` shows here at
    /// the size of the correction itself.
    pub fn frame_identity_residual(&self) -> f64 {
        let mut worst = 0.0_f64;
        for ((pre, post), correction) in self
            .pre_strain_affine
            .iter()
            .zip(self.post_strain_cartesian.iter())
            .zip(self.analytic_correction.iter())
        {
            for voigt in 0..6 {
                worst = worst.max((pre[voigt] - post[voigt] - correction[voigt]).abs());
            }
        }
        worst
    }

    /// `max |correction|` — the NON-VACUITY of the frame term on this
    /// fixture. Identically zero at internal equilibrium.
    pub fn max_correction(&self) -> f64 {
        self.analytic_correction
            .iter()
            .flatten()
            .fold(0.0_f64, |worst, value| worst.max(value.abs()))
    }

    /// The requested frame as an [`InternalStrain`].
    pub fn as_internal_strain(&self, frame: MixedDerivativeFrame) -> InternalStrain {
        let lambda = match frame {
            MixedDerivativeFrame::PreStrainAffine => self.pre_strain_affine.clone(),
            MixedDerivativeFrame::PostStrainCartesian => self.post_strain_cartesian.clone(),
        };
        InternalStrain {
            lambda,
            route: InternalStrainRoute::ForceStrain,
            frame,
            basis: self.basis,
            base_forces: self.base_forces.clone(),
            frame_correction: self.analytic_correction.clone(),
            converged: self.converged,
            warnings: self.warnings.clone(),
            provenance: self.provenance,
        }
    }
}

/// Relaxed-ion elastic constants and the pieces they were built from.
#[derive(Clone, Debug)]
pub struct RelaxedIonElastic {
    /// Clamped-ion `C_IJ` (Eh/bohr³) — [`elastic_constants`] with
    /// `relax_ions = false`.
    pub clamped: [[f64; 6]; 6],
    /// `C^rel_IJ = C_IJ − (1/V) Σ_{cd} Λ_{c,I} [Φ⁺]_{cd} Λ_{d,J}`.
    pub relaxed: [[f64; 6]; 6],
    /// The subtracted internal-strain correction `(1/V) ΛᵀΦ⁺Λ` (Eh/bohr³).
    pub internal_strain_correction: [[f64; 6]; 6],
    /// The `Λ` used.
    pub internal_strain: InternalStrain,
    /// Largest `|Φ·t|` over the three normalized rigid translations
    /// (Eh/bohr²) — how well the Γ Hessian obeys the acoustic sum rule that
    /// the pseudo-inverse projects on. Reported, never imposed.
    pub acoustic_residual: f64,
    /// Number of Hessian modes kept in the pseudo-inverse (`3N − 3` when the
    /// acoustic space is exactly the three translations).
    pub modes_kept: usize,
    /// Every SCF, CPHF solve and stress evaluation behind this converged:
    /// the Γ Hessian's own verdict AND the internal-strain tensor's
    /// (`internal_strain.converged`), combined — neither is assumed.
    pub converged: bool,
    /// The Hessian's `WARNING [cpscf]` lines followed by the internal-strain
    /// route's `WARNING [internal-strain]` lines, verbatim.
    pub warnings: Vec<String>,
    /// [`Provenance::FiniteDifference`] (`C` and `Λ` are both differenced,
    /// module docs) when `converged`, else [`Provenance::Unconverged`] with
    /// the Hessian's worst CG residual.
    pub provenance: Provenance,
}

fn require_cell(molecule: &Molecule, what: &str) -> Result<f64> {
    molecule.cell().map(|cell| cell.volume()).ok_or_else(|| {
        GxtbError::InvalidInput(format!(
            "{what} requires a periodic input (a cell): it is a strain derivative of the \
                 crystal energy, and a molecule has no cell to strain"
        ))
    })
}

fn check_step(value: f64, what: &str, upper: f64) -> Result<()> {
    if value.is_finite() && value > 0.0 && value < upper {
        Ok(())
    } else {
        Err(GxtbError::InvalidInput(format!(
            "{what} must satisfy 0 < h < {upper} (central-difference regime), got {value}"
        )))
    }
}

/// One analytic-force evaluation with the SCF verdict it was built on.
struct ForceEvaluation {
    /// `F_κ = −∂E/∂R_κ` (Eh/bohr).
    forces: Vec<[f64; 3]>,
    /// The inner SCF's own verdict (restricted or unrestricted, whichever
    /// ran) — the field `hessian::numerical` reads, NOT the outer q-vSZP
    /// loop's `scc_converged`.
    converged: bool,
    /// Final SCF residual rms (0 when the history is empty).
    residual: f64,
    /// SCF cycles spent.
    cycles: usize,
}

/// Analytic periodic forces `F_κ = −∂E/∂R_κ` (Eh/bohr) of one geometry,
/// holding the generated state so the SCF verdict is READ rather than
/// assumed (`calculate_with_generated_scf` builds the same state and drops
/// it, which is how a verdict becomes unreachable).
fn analytic_forces(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    scf_options: &GeneratedScfOptions,
) -> Result<ForceEvaluation> {
    let mut options = scf_options.clone();
    options.include_derivative_buffers = true;
    let (point, generated) = calculator.calculate_with_generated_state(molecule, options)?;
    let (converged, residual, cycles) = match &generated.unrestricted_scf {
        Some(unrestricted) => (
            unrestricted.converged,
            unrestricted.history.last().map_or(0.0, |c| c.residual_rms),
            unrestricted.cycles,
        ),
        None => (
            generated.scf.converged,
            generated.scf.history.last().map_or(0.0, |c| c.residual_rms),
            generated.scf.cycles,
        ),
    };
    Ok(ForceEvaluation {
        forces: point
            .gradient
            .iter()
            .map(|g| [-g[0], -g[1], -g[2]])
            .collect(),
        converged,
        residual,
        cycles,
    })
}

/// Running aggregate of SCF verdicts over the evaluations behind one tensor.
#[derive(Default)]
struct Verdict {
    converged_all: bool,
    worst_residual: f64,
    worst_cycles: usize,
    warnings: Vec<String>,
}

impl Verdict {
    fn new() -> Self {
        Self {
            converged_all: true,
            ..Self::default()
        }
    }

    /// Fold one evaluation in; an unconverged one adds a warning naming
    /// `label` and moves the provenance to the residual-carrying branch.
    fn record(&mut self, evaluation: &ForceEvaluation, label: &str) {
        if !evaluation.converged {
            self.converged_all = false;
            self.warnings.push(format!(
                "WARNING [internal-strain] the SCF behind the analytic forces at {label} did \
                 not converge (final residual rms {:.3e}, {} cycles); the differenced tensor \
                 carries this verdict",
                evaluation.residual, evaluation.cycles
            ));
            // NaN-safe: `max` would drop a NaN residual on the floor.
            if !(evaluation.residual <= self.worst_residual) {
                self.worst_residual = evaluation.residual;
            }
            self.worst_cycles = self.worst_cycles.max(evaluation.cycles);
        }
    }

    fn provenance(&self, step: f64) -> Provenance {
        Provenance::from_convergence_with(
            Provenance::FiniteDifference { step },
            self.converged_all,
            self.worst_residual,
            self.worst_cycles,
        )
    }
}

/// The frame-correction table `[3κ+β][I]` built from reference forces.
fn frame_correction_table(basis: StrainBasis, forces: &[[f64; 3]]) -> Result<Vec<[f64; 6]>> {
    let mut table = vec![[0.0; 6]; 3 * forces.len()];
    for (atom, force) in forces.iter().enumerate() {
        for beta in 0..3 {
            for voigt in 0..6 {
                table[3 * atom + beta][voigt] =
                    MixedDerivativeFrame::affine_force_correction(basis, voigt, beta, *force)?;
            }
        }
    }
    Ok(table)
}

/// `Λ_{κβ,I} = ∂(V σ_I)/∂R_κβ |_{cell fixed}` by central differences of the
/// ANALYTIC periodic stress: `2·3N` stress evaluations.
///
/// The result is natively [`MixedDerivativeFrame::PreStrainAffine`] (module
/// docs) and is converted to `options.frame` before returning, using the
/// reference forces — so asking for the post-strain frame is an explicit,
/// recorded act rather than an accident of which quantity was differenced.
pub fn internal_strain_from_stress(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    scf_options: &GeneratedScfOptions,
    options: &InternalStrainOptions,
) -> Result<InternalStrain> {
    let volume = require_cell(molecule, "the internal-strain tensor")?;
    check_step(options.displacement_step, "the displacement step", 0.5)?;

    let mut stress_scf = scf_options.clone();
    stress_scf.include_derivative_buffers = false;

    let base = analytic_forces(calculator, molecule, scf_options)?;
    let mut verdict = Verdict::new();
    verdict.record(&base, "the reference geometry");
    let base_forces = base.forces;
    let frame_correction = frame_correction_table(options.basis, &base_forces)?;

    let h = options.displacement_step;
    let atoms = molecule.atoms().to_vec();
    let natoms = atoms.len();
    let cell = molecule.cell().cloned();
    let mut lambda = vec![[0.0; 6]; 3 * natoms];
    for atom in 0..natoms {
        for beta in 0..3 {
            let mut probes = [[0.0; 6]; 2];
            for (slot, sign) in [1.0_f64, -1.0_f64].into_iter().enumerate() {
                let mut displaced = atoms.clone();
                displaced[atom].position[beta] += sign * h;
                let mut probe = Molecule::with_charge_and_multiplicity(
                    displaced,
                    molecule.total_charge(),
                    molecule.spin_multiplicity(),
                )?;
                if let Some(cell) = cell.clone() {
                    probe = probe.with_cell(cell);
                }
                let stress =
                    periodic_stress(calculator, &probe, &stress_scf, FALLBACK_FD_STRESS_STEP)
                        .map_err(|error| {
                            crate::calculator::probe_error(
                                error,
                                &format!(
                                    "internal strain atom {atom} axis {beta} displacement {:+e}",
                                    sign * h
                                ),
                            )
                        })?;
                probes[slot] = stress_to_voigt(&stress);
            }
            for voigt in 0..6 {
                lambda[3 * atom + beta][voigt] =
                    volume * (probes[0][voigt] - probes[1][voigt]) / (2.0 * h);
            }
        }
    }

    // The Voigt amplitudes of `stress_to_voigt` are ENGINEERING: `V·σ_I`
    // is `∂E/∂γ_I` because the shear slots are the symmetrized pair mean.
    // Convert once, through the registry, when the caller asked for another
    // basis — never by editing the loop above.
    if options.basis != StrainBasis::Engineering {
        for row in lambda.iter_mut() {
            for (voigt, value) in row.iter_mut().enumerate() {
                let factor = options.basis.to_engineering_factor(voigt)?;
                if factor == 0.0 {
                    return Err(GxtbError::InvalidInput(
                        "degenerate Voigt amplitude conversion".to_string(),
                    ));
                }
                *value /= factor;
            }
        }
    }

    // All 6N stress probes returned a checked tensor. The reference force
    // evaluation supplied its own SCF verdict above.
    let tensor = InternalStrain {
        lambda,
        route: InternalStrainRoute::StressCoordinate,
        frame: MixedDerivativeFrame::PreStrainAffine,
        basis: options.basis,
        base_forces,
        frame_correction,
        converged: verdict.converged_all,
        provenance: verdict.provenance(h),
        warnings: verdict.warnings,
    };
    tensor.in_frame(options.frame)
}

/// Both force routes by central differences of the ANALYTIC periodic forces
/// over the six Voigt strain probes: `2·6` gradient evaluations, independent
/// of the atom count.
///
/// Computes the ordinary Cartesian force derivative AND the affine-frame one
/// in the same pass, so [`ForceStrainRoutes::frame_identity_residual`] is a
/// real measurement of `−δ_jβ F_κi` rather than a restatement of it.
pub fn force_strain_routes(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    scf_options: &GeneratedScfOptions,
    options: &InternalStrainOptions,
) -> Result<ForceStrainRoutes> {
    require_cell(molecule, "the internal-strain force route")?;
    check_step(options.strain_step, "the strain step", 0.1)?;

    let base = analytic_forces(calculator, molecule, scf_options)?;
    let mut verdict = Verdict::new();
    verdict.record(&base, "the reference geometry");
    let base_forces = base.forces;
    let analytic_correction = frame_correction_table(options.basis, &base_forces)?;
    let natoms = base_forces.len();
    let h = options.strain_step;

    let mut post = vec![[0.0; 6]; 3 * natoms];
    let mut pre = vec![[0.0; 6]; 3 * natoms];
    for voigt in 0..6 {
        // Signed probes of the SAME amplitude map the elastic tensor uses.
        let mut raw = [Vec::new(), Vec::new()];
        let mut affine = [Vec::new(), Vec::new()];
        for (slot, sign) in [1.0_f64, -1.0_f64].into_iter().enumerate() {
            let amplitude = sign * h;
            let strain = voigt_strain_in(options.basis, voigt, amplitude)?;
            let probe = strained_molecule(molecule, &strain)?;
            let evaluation = analytic_forces(calculator, &probe, scf_options)?;
            verdict.record(
                &evaluation,
                &format!("Voigt strain probe {} ({amplitude:+e})", voigt + 1),
            );
            let forces = evaluation.forces;
            // F̃_κβ = Σ_γ (1+ε)_γβ F_κγ — the affine-frame force of theory §9.
            let carried: Vec<[f64; 3]> = forces
                .iter()
                .map(|force| {
                    std::array::from_fn(|beta| {
                        let mut value = force[beta];
                        for gamma in 0..3 {
                            value += strain[gamma][beta] * force[gamma];
                        }
                        value
                    })
                })
                .collect();
            raw[slot] = forces;
            affine[slot] = carried;
        }
        for atom in 0..natoms {
            for beta in 0..3 {
                let plus_raw = raw[0].get(atom).map(|f| f[beta]).unwrap_or(0.0);
                let minus_raw = raw[1].get(atom).map(|f| f[beta]).unwrap_or(0.0);
                let plus_affine = affine[0].get(atom).map(|f| f[beta]).unwrap_or(0.0);
                let minus_affine = affine[1].get(atom).map(|f| f[beta]).unwrap_or(0.0);
                post[3 * atom + beta][voigt] = -(plus_raw - minus_raw) / (2.0 * h);
                pre[3 * atom + beta][voigt] = -(plus_affine - minus_affine) / (2.0 * h);
            }
        }
    }

    Ok(ForceStrainRoutes {
        post_strain_cartesian: post,
        pre_strain_affine: pre,
        analytic_correction,
        base_forces,
        basis: options.basis,
        converged: verdict.converged_all,
        provenance: verdict.provenance(h),
        warnings: verdict.warnings,
    })
}

struct TranslationProjectedHessian {
    eigen: EigenDecomposition,
    acoustic_residual: f64,
    curvature_resolution: f64,
}

fn translation_projected_hessian(
    hessian: &Matrix,
    natoms: usize,
) -> Result<TranslationProjectedHessian> {
    let n = 3 * natoms;
    if hessian.nrows() != n || hessian.ncols() != n {
        return Err(GxtbError::DimensionMismatch {
            context: "Γ Hessian for the internal-strain relaxation".to_string(),
            expected: format!("{n}x{n}"),
            actual: format!("{}x{}", hessian.nrows(), hessian.ncols()),
        });
    }
    if natoms == 0 {
        return Ok(TranslationProjectedHessian {
            eigen: EigenDecomposition { values: Vec::new(), vectors: Matrix::zeros(0, 0) },
            acoustic_residual: 0.0,
            curvature_resolution: 0.0,
        });
    }
    let scale = 1.0 / (natoms as f64).sqrt();
    let mut translations = vec![vec![0.0; n]; 3];
    for (beta, vector) in translations.iter_mut().enumerate() {
        for atom in 0..natoms {
            vector[3 * atom + beta] = scale;
        }
    }

    if hessian.data().iter().any(|value| !value.is_finite()) {
        return Err(GxtbError::InvalidInput(
            "the internal-strain Gamma Hessian must be finite".into(),
        ));
    }
    let mut symmetric = hessian.clone();
    symmetric.symmetrize();

    let mut acoustic_residual = 0.0_f64;
    for vector in &translations {
        let image = symmetric.mul_vec(vector)?;
        for value in image {
            acoustic_residual = acoustic_residual.max(value.abs());
        }
    }

    // Orthonormal Helmert columns span the relative displacements.
    // The small optical curvature is diagonalized without the three exact
    // acoustic zeros, which would otherwise contaminate its eigenvector.
    let optical_ndof = n - 3;
    let mut optical = Matrix::zeros(n, optical_ndof);
    for k in 1..natoms {
        let weight = ((k as f64) * ((k + 1) as f64)).sqrt().recip();
        for axis in 0..3 {
            let column = 3 * (k - 1) + axis;
            for atom in 0..k {
                optical[(3 * atom + axis, column)] = weight;
            }
            optical[(3 * k + axis, column)] = -(k as f64) * weight;
        }
    }
    let mut projected = optical.transpose().mul(&symmetric.mul(&optical)?)?;
    projected.symmetrize();
    let scale = projected.max_abs();
    let curvature_resolution = 32.0 * f64::EPSILON * n as f64 * scale;
    let eigen = if scale == 0.0 {
        EigenDecomposition { values: vec![0.0; optical_ndof], vectors: optical }
    } else {
        // Generalized diagonalization uses relative precision even when all
        // physical curvatures are many orders of magnitude below one.
        for i in 0..optical_ndof {
            for j in 0..optical_ndof {
                projected[(i, j)] /= scale;
            }
        }
        let spectral = generalized_symmetric_eigen(&projected, &Matrix::identity(optical_ndof))?;
        EigenDecomposition {
            values: spectral.values.into_iter().map(|value| value * scale).collect(),
            vectors: optical.mul(&spectral.vectors)?,
        }
    };
    Ok(TranslationProjectedHessian { eigen, acoustic_residual, curvature_resolution })
}

/// The translation-projected pseudo-inverse of a Γ Hessian, and the acoustic
/// residual and kept-mode count that describe it.
///
/// The three rigid translations are exact zero modes of a periodic Γ Hessian,
/// so `Φ` is singular by construction; `Φ⁺` is built by projecting them out
/// in an orthonormal optical basis and inverting
/// only the eigenvalues above `cutoff`. Modes DROPPED beyond the three
/// translations are counted, never silently pseudo-inverted.
pub(crate) fn projected_pseudo_inverse(
    hessian: &Matrix,
    natoms: usize,
    cutoff: f64,
) -> Result<(Matrix, f64, usize)> {
    let TranslationProjectedHessian { eigen, acoustic_residual, .. } =
        translation_projected_hessian(hessian, natoms)?;
    let n = 3 * natoms;
    let mut inverse = Matrix::zeros(n, n);
    let mut kept = 0usize;
    for (mode, &value) in eigen.values.iter().enumerate() {
        if value.abs() <= cutoff {
            continue;
        }
        kept += 1;
        let weight = 1.0 / value;
        for row in 0..n {
            let left = eigen.vectors[(row, mode)];
            if left == 0.0 {
                continue;
            }
            for col in 0..n {
                inverse[(row, col)] += weight * left * eigen.vectors[(col, mode)];
            }
        }
    }
    Ok((inverse, acoustic_residual, kept))
}

pub(crate) struct StrainRelaxation {
    pub correction: [[f64; 6]; 6],
    pub acoustic_residual: f64,
    pub modes_kept: usize,
}

/// Evaluate the relaxed-energy Schur complement on the optical subspace.
/// A zero mode admits a finite minimum only when strain does not drive it.
pub(crate) fn strain_relaxation(
    hessian: &Matrix,
    natoms: usize,
    lambda: &[[f64; 6]],
    volume: f64,
    basis: StrainBasis,
) -> Result<StrainRelaxation> {
    let n = 3 * natoms;
    if lambda.len() != n {
        return Err(GxtbError::DimensionMismatch {
            context: "the internal-strain response columns".into(),
            expected: format!("{n} Cartesian rows"),
            actual: format!("{} Cartesian rows", lambda.len()),
        });
    }
    if !(volume > 0.0 && volume.is_finite()) || lambda.iter().flatten().any(|x| !x.is_finite()) {
        return Err(GxtbError::InvalidInput(
            "relaxed-ion elastic constants require finite strain forces and positive finite volume"
                .into(),
        ));
    }
    let TranslationProjectedHessian {
        eigen, acoustic_residual, curvature_resolution,
    } = translation_projected_hessian(hessian, natoms)?;
    let force_resolution: [f64; 6] = std::array::from_fn(|column| {
        32.0 * f64::EPSILON * n as f64
            * lambda.iter().fold(0.0_f64, |norm, row| norm.hypot(row[column]))
    });
    let mut correction = [[0.0; 6]; 6];
    let mut null_force = [0.0_f64; 6];
    let volume_scale = volume.sqrt();
    let mut modes_kept = 0;
    for (mode, &curvature) in eigen.values.iter().enumerate() {
        if curvature < -curvature_resolution {
            return Err(GxtbError::InvalidInput(format!(
                "relaxed-ion elastic constants require an internal minimum: an optical \
                 curvature is {curvature:.6e} Eh/bohr^2"
            )));
        }
        let projection: [f64; 6] = std::array::from_fn(|column| {
            lambda.iter()
                .enumerate()
                .map(|(row, force)| eigen.vectors[(row, mode)] * force[column])
                .sum()
        });
        if curvature <= curvature_resolution {
            for (norm, value) in null_force.iter_mut().zip(projection) {
                *norm = norm.hypot(value);
            }
            continue;
        }
        let weights = projection.map(|force| force / curvature.sqrt() / volume_scale);
        for i in 0..6 {
            for j in 0..6 {
                correction[i][j] += weights[i] * weights[j];
            }
        }
        modes_kept += 1;
    }
    for (component, (&force, &resolution)) in null_force.iter().zip(&force_resolution).enumerate() {
        if force > resolution {
            return Err(GxtbError::InvalidInput(format!(
                "relaxed-ion elastic constants are undefined: Voigt strain component \
                 {component} drives an optical null mode (force {force:.6e} Eh/bohr, \
                 numerical resolution {resolution:.3e})"
            )));
        }
    }
    for (i, row) in correction.iter_mut().enumerate() {
        for (j, value) in row.iter_mut().enumerate() {
            if !value.is_finite() {
                return Err(GxtbError::InvalidInput(
                    "the relaxed-ion elastic correction is outside the finite range".into(),
                ));
            }
            *value = basis.second_derivative_to_engineering(i, j, *value)?;
        }
    }
    Ok(StrainRelaxation { correction, acoustic_residual, modes_kept })
}

/// Relaxed-ion elastic constants `C^rel = C − (1/V) ΛᵀΦ⁺Λ` from the
/// clamped-ion tensor, the internal-strain tensor and the ANALYTIC Γ Hessian
/// with the acoustic modes projected out (design §7).
///
/// This is the analytic-`Φ` route: it replaces the `13` L-BFGS position
/// relaxations of `elastic_constants(relax_ions = true)` with ONE Hessian,
/// and the two are cross gates for each other. `Λ` is still differenced
/// (module docs), so the result carries [`Provenance::FiniteDifference`].
///
/// The identity holds AT INTERNAL EQUILIBRIUM. A caller that passes a
/// pre-stressed geometry gets a typed error rather than a plausible wrong
/// tensor: the L-BFGS route would relax the reference first and answer a
/// different question. The optical Hessian must be positive semidefinite,
/// with every strain force in its range.
pub fn relaxed_ion_elastic_constants(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    scf_options: &GeneratedScfOptions,
    options: &InternalStrainOptions,
    elastic: &ElasticOptions,
) -> Result<RelaxedIonElastic> {
    let volume = require_cell(molecule, "relaxed-ion elastic constants")?;
    if elastic.relax_ions {
        return Err(GxtbError::InvalidInput(
            "relaxed_ion_elastic_constants builds the relaxed tensor from the CLAMPED one \
             plus the internal-strain correction; pass ElasticOptions { relax_ions: false } \
             (the L-BFGS route is elastic_constants(relax_ions = true), the cross gate)"
                .to_string(),
        ));
    }

    let internal = internal_strain_from_stress(calculator, molecule, scf_options, options)?;
    let residual_force = internal
        .base_forces
        .iter()
        .flatten()
        .fold(0.0_f64, |worst, value| worst.max(value.abs()));
    if residual_force > 1.0e-4 {
        return Err(GxtbError::InvalidInput(format!(
            "relaxed-ion elastic constants need a geometry at INTERNAL equilibrium \
             (C^rel = C − ΛᵀΦ⁺Λ is an equilibrium identity, theory §9); the largest \
             residual force is {residual_force:.3e} Eh/bohr — relax the positions at fixed \
             cell first"
        )));
    }

    let hessian = crate::hessian::analytic_hessian_report(calculator, molecule, scf_options)?;
    let StrainRelaxation { correction, acoustic_residual, modes_kept } =
        strain_relaxation(&hessian.cartesian, molecule.len(), &internal.lambda, volume, internal.basis)?;
    let clamped: ElasticConstants = elastic_constants(calculator, molecule, scf_options, elastic)?;

    let mut relaxed = clamped.voigt;
    for (i, row) in relaxed.iter_mut().enumerate() {
        for (j, value) in row.iter_mut().enumerate() {
            *value -= correction[i][j];
        }
    }

    // Combine the two verdicts; neither is assumed. The residual carried on
    // an unconverged provenance is the Hessian's (its CPHF residual) when the
    // Hessian is the unconverged party, else the internal-strain route's.
    let converged = hessian.converged && internal.converged;
    let mut warnings = hessian.warnings.clone();
    warnings.extend(internal.warnings.iter().cloned());
    let (residual, iterations) = match (hessian.provenance, internal.provenance) {
        (
            Provenance::Unconverged {
                residual,
                iterations,
            },
            _,
        )
        | (
            _,
            Provenance::Unconverged {
                residual,
                iterations,
            },
        ) => (residual, iterations),
        _ => (hessian.max_cg_residual, 0),
    };
    let provenance = Provenance::from_convergence_with(
        Provenance::FiniteDifference {
            step: options.displacement_step,
        },
        converged,
        residual,
        iterations,
    );

    Ok(RelaxedIonElastic {
        clamped: clamped.voigt,
        relaxed,
        internal_strain_correction: correction,
        internal_strain: internal,
        acoustic_residual,
        modes_kept,
        converged,
        warnings,
        provenance,
    })
}

/// The Voigt index pairs, re-exported so a caller reading `Λ` columns does
/// not re-spell the order (`CONV-VOIGT` owns it).
pub const VOIGT_INDEX_PAIRS: [(usize, usize); 6] = VOIGT_PAIRS;

#[cfg(test)]
mod tests {
    use super::*;

    /// Part gate: the frame-correction table IS
    /// `MixedDerivativeFrame::affine_force_correction`, index for index, and
    /// it vanishes exactly with the forces. A transposed `(β, I)` here would
    /// move the whole correction onto the wrong coordinate row.
    #[test]
    fn frame_correction_table_matches_the_registry_and_vanishes_at_equilibrium() {
        let forces = vec![[0.3, -0.2, 0.5], [-0.05, 0.11, 0.02]];
        for basis in [StrainBasis::Engineering, StrainBasis::Tensor] {
            let table = frame_correction_table(basis, &forces).expect("table");
            assert_eq!(table.len(), 6);
            for (atom, force) in forces.iter().enumerate() {
                for beta in 0..3 {
                    for voigt in 0..6 {
                        let expected = MixedDerivativeFrame::affine_force_correction(
                            basis, voigt, beta, *force,
                        )
                        .expect("registry");
                        assert_eq!(table[3 * atom + beta][voigt], expected);
                    }
                }
            }
        }
        let zero = frame_correction_table(StrainBasis::Engineering, &[[0.0; 3]])
            .expect("equilibrium table");
        assert!(zero.iter().flatten().all(|value| *value == 0.0));
    }

    /// Part gate: `in_frame` round-trips and is the identity on its own
    /// frame, and the pre/post difference is exactly the stored correction.
    #[test]
    fn frame_conversion_round_trips_on_a_synthetic_tensor() {
        let base_forces = vec![[0.02, -0.013, 0.004]];
        let frame_correction =
            frame_correction_table(StrainBasis::Engineering, &base_forces).expect("table");
        let lambda = vec![[0.11, -0.07, 0.03, 0.002, -0.004, 0.006]; 3];
        let pre = InternalStrain {
            lambda,
            route: InternalStrainRoute::StressCoordinate,
            frame: MixedDerivativeFrame::PreStrainAffine,
            basis: StrainBasis::Engineering,
            base_forces,
            frame_correction,
            converged: true,
            warnings: Vec::new(),
            provenance: Provenance::FiniteDifference { step: 5.0e-3 },
        };
        let post = pre
            .in_frame(MixedDerivativeFrame::PostStrainCartesian)
            .expect("post");
        let back = post
            .in_frame(MixedDerivativeFrame::PreStrainAffine)
            .expect("round trip");
        let mut moved = 0.0_f64;
        for (coordinate, row) in pre.lambda.iter().enumerate() {
            for voigt in 0..6 {
                assert!((back.lambda[coordinate][voigt] - row[voigt]).abs() <= 1.0e-15);
                let delta = row[voigt] - post.lambda[coordinate][voigt];
                assert!(
                    (delta - pre.frame_correction[coordinate][voigt]).abs() <= 1.0e-15,
                    "pre − post must be the stored correction"
                );
                moved = moved.max(delta.abs());
            }
        }
        // Non-vacuity: the conversion must actually move something, or the
        // round-trip above proves nothing.
        assert!(
            moved > 1.0e-3,
            "frame conversion vacuous: max |Δ| = {moved:.3e}"
        );
        assert_eq!(
            pre.in_frame(MixedDerivativeFrame::PreStrainAffine)
                .expect("identity")
                .lambda,
            pre.lambda
        );
    }

    #[test]
    fn optical_null_modes_require_compatible_strain_forces() {
        let optical = |curvature: [f64; 3]| {
            let mut matrix = Matrix::zeros(6, 6);
            for (direction, stiffness) in curvature.into_iter().enumerate() {
                let value = 0.5 * stiffness;
                matrix[(direction, direction)] = value;
                matrix[(direction + 3, direction + 3)] = value;
                matrix[(direction, direction + 3)] = -value;
                matrix[(direction + 3, direction)] = -value;
            }
            matrix
        };
        let mut forces = [[0.0; 6]; 6];
        for (axis, amplitude) in [1.0e-3, 2.0e-3, 1.0e-6].into_iter().enumerate() {
            forces[axis][axis] = amplitude * std::f64::consts::FRAC_1_SQRT_2;
            forces[axis + 3][axis] = -forces[axis][axis];
        }
        let v = 100.0;
        let singular = optical([0.02, 0.03, 0.0]);
        let error = strain_relaxation(&singular, 2, &forces, v, StrainBasis::Engineering)
            .err().expect("the strain drives a flat optical direction");
        assert!(error.to_string().contains("optical null mode"), "{error}");
        let unstable = optical([0.02, 0.03, -5.0e-9]);
        let error = strain_relaxation(&unstable, 2, &forces, v, StrainBasis::Engineering)
            .err().expect("negative optical curvature is not an internal minimum");
        assert!(error.to_string().contains("internal minimum"), "{error}");

        let inactive = forces.map(|mut row| {
            row[2] = 0.0;
            row
        });
        let bounded = strain_relaxation(&singular, 2, &inactive, v, StrainBasis::Engineering).unwrap();
        assert_eq!(bounded.modes_kept, 2);
        assert_eq!(bounded.correction[2][2], 0.0);
        assert!(bounded.acoustic_residual < 1.0e-15);

        let soft = optical([0.02, 0.03, 5.0e-9]);
        for scale in [1.0e-30_f64, 1.0, 1.0e30] {
            let scaled = soft.scaled(scale);
            let forced = forces.map(|row| row.map(|value| value * scale));
            let finite = strain_relaxation(&scaled, 2, &forced, v, StrainBasis::Engineering).unwrap();
            assert_eq!(finite.modes_kept, 3);
            let diagonal = [1.0e-6 / (0.02 * v), 4.0e-6 / (0.03 * v), 2.0e-6, 0.0, 0.0, 0.0];
            for i in 0..6 {
                for j in 0..6 {
                    let exact = diagonal[i] * f64::from(i == j);
                    assert!((finite.correction[i][j] / scale - exact).abs() < 4.0e-13);
                }
            }
            println!("scale {scale:.1e}: soft-mode zz correction {:.9e} Eh/bohr³", finite.correction[2][2] / scale);
        }
        let mut engineering = forces;
        for (row, f) in engineering.iter_mut().zip(forces) {
            row[4] = 0.4 * f[1];
        }
        let tensor = engineering.map(|mut row| {
            row[4] *= 2.0;
            row
        });
        let a = strain_relaxation(&soft, 2, &engineering, v, StrainBasis::Engineering).unwrap();
        let b = strain_relaxation(&soft, 2, &tensor, v, StrainBasis::Tensor).unwrap();
        assert!(a.correction[4][4] > 1.0e-9 && a.correction[1][4] > 1.0e-9);
        for i in 0..6 {
            for j in 0..6 {
                assert!((a.correction[i][j] - b.correction[i][j]).abs() < 1.0e-15);
            }
        }
    }

    /// Part gate: the projected pseudo-inverse annihilates the rigid
    /// translations, inverts the remaining modes exactly, and reports how
    /// many it kept — on a synthetic Hessian with three EXACT zero modes.
    #[test]
    fn projected_pseudo_inverse_drops_exactly_the_acoustic_modes() {
        // Two atoms, spring constant k between them: Φ = k(I⊗(1 −1; −1 1)).
        let natoms = 2;
        let n = 3 * natoms;
        let k = 0.37;
        let mut phi = Matrix::zeros(n, n);
        for beta in 0..3 {
            phi[(beta, beta)] = k;
            phi[(3 + beta, 3 + beta)] = k;
            phi[(beta, 3 + beta)] = -k;
            phi[(3 + beta, beta)] = -k;
        }
        let (inverse, residual, kept) =
            projected_pseudo_inverse(&phi, natoms, 1.0e-10).expect("pseudo-inverse");
        assert_eq!(kept, 3, "a two-atom spring has 3 non-acoustic modes");
        assert!(residual <= 1.0e-14, "acoustic residual {residual:.3e}");
        // Φ⁺ Φ must be the projector onto the non-acoustic subspace.
        let product = inverse.mul(&phi).expect("product");
        for beta in 0..3 {
            // Relative displacement is fully recovered; the centre of mass is
            // annihilated.
            let mut relative = vec![0.0; n];
            relative[beta] = 0.5;
            relative[3 + beta] = -0.5;
            let image = product.mul_vec(&relative).expect("image");
            for (index, value) in image.iter().enumerate() {
                assert!(
                    (value - relative[index]).abs() <= 1.0e-10,
                    "relative mode not preserved at {index}: {value}"
                );
            }
            let mut translation = vec![0.0; n];
            translation[beta] = 1.0;
            translation[3 + beta] = 1.0;
            let image = product.mul_vec(&translation).expect("image");
            for value in image {
                assert!(
                    value.abs() <= 1.0e-10,
                    "translation not annihilated: {value}"
                );
            }
        }
    }

    /// Typed refusals fire BEFORE any SCF (an empty parameter store proves
    /// no SCF could have run).
    #[test]
    fn refuses_molecular_input_and_bad_steps() {
        use crate::molecule::Atom;
        use crate::parameters::ParameterStore;
        let calculator = GxtbCalculator::new(ParameterStore::new());
        let gasphase = Molecule::new(
            vec![Atom {
                atomic_number: 10,
                position: [0.0, 0.0, 0.0],
            }],
            0,
        )
        .expect("atom");
        let error = internal_strain_from_stress(
            &calculator,
            &gasphase,
            &GeneratedScfOptions::default(),
            &InternalStrainOptions::default(),
        )
        .expect_err("molecular input must be refused");
        assert!(error.to_string().contains("periodic input"), "{error}");

        let crystal = gasphase.clone().with_cell(
            crate::periodic::Lattice::new([[7.0, 0.0, 0.0], [0.0, 7.0, 0.0], [0.0, 0.0, 7.0]])
                .expect("cell"),
        );
        for bad in [0.0, -1.0e-3, 1.0, f64::NAN] {
            let options = InternalStrainOptions {
                displacement_step: bad,
                ..InternalStrainOptions::default()
            };
            let error = internal_strain_from_stress(
                &calculator,
                &crystal,
                &GeneratedScfOptions::default(),
                &options,
            )
            .expect_err("out-of-regime displacement step must be refused");
            assert!(error.to_string().contains("displacement step"), "{error}");
        }
        for bad in [0.0, -1.0e-3, 0.5, f64::NAN] {
            let options = InternalStrainOptions {
                strain_step: bad,
                ..InternalStrainOptions::default()
            };
            let error = force_strain_routes(
                &calculator,
                &crystal,
                &GeneratedScfOptions::default(),
                &options,
            )
            .expect_err("out-of-regime strain step must be refused");
            assert!(error.to_string().contains("strain step"), "{error}");
        }
    }
}
