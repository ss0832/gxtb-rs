// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! DFPT step 5 (the periodic open-shell response, design §3; theory `docs/theory.md`
//! §5): the `D(q)` assembly with the `W(q)` metric term.
//!
//! # What is assembled
//!
//! `D_{κα,κ′β}(q)` is the mixed second derivative of the energy with respect
//! to the amplitude of the `−q` displacement pattern (`ā`, the row) and the
//! `+q` pattern (`b`, the column), per PRIMITIVE cell. With Hellmann–Feynman
//! in `a` and the response in `b` (theory §5),
//!
//! ```text
//!   D_{ab}(q) = E^{(āb)}_frozen
//!             + Σ_k tr[ F^{(a)}_q(k)ᴴ P^b_q(k) ]
//!             − Σ_k tr[ S^{(a)}_q(k)ᴴ W^b_q(k) ]
//! ```
//!
//! where `P^b` and `W^b` come from [`super::solve_q`] with the Brillouin-zone
//! weight already inside their blocks, so the theory's `Σ_k w_k tr[…]` is
//! written `Σ_k tr[…]` here. Every object of the `ā` leg is the ADJOINT of
//! the corresponding `+q` object (`X^{(−q)}(k+q) = X^{(+q)}(k)ᴴ` for the
//! q-modulated, complex-symmetric perturbation matrices), so only `+q`
//! perturbations are ever built.
//!
//! With the `u_{(T,κ)β} = A_{κβ} e^{iq·T} + c.c.` convention this is exactly
//! the Fourier transform of the real-space force constants,
//! `D_{ab}(q) = Σ_Δ Φ(0κα; Δκ′β) e^{+iq·R_Δ}` — the convention of
//! [`crate::phonon::dynmat::dynamical_matrix`], mass weights aside — which is
//! what makes the supercell-folding cross gate an IDENTITY rather than an
//! approximation.
//!
//! # The frozen leg, honestly
//!
//! `E^{(āb)}_frozen` is `L_ab` of `hessian::relaxed_total`'s Scheme A: the
//! Tier-1 frozen-`(P, W)` Hessian. Like step 2's perturbation matrices
//! (see [`super::perturbation_supercell`]), it is taken from the SUPERCELL
//! object and Fourier-transformed, not built per q. So this stage does not
//! yet deliver DFPT's headline saving; what it delivers is the RESPONSE
//! machinery at arbitrary commensurate `q` — the per-q Bloch solve, the
//! all-band-pair sum with the antiresonant block, the q-phased kernel and the
//! `W(q)` metric term — validated against the supercell identity with a
//! frozen leg that is known-good. The cross gate is therefore a gate on the
//! response legs, which is where every phase lives.
//!
//! Provenance follows the actual frozen and response ingredients. Default
//! EEQ ACP/H0/AES frozen blocks are analytic. General-basis fallbacks and the
//! `DIAG_PERIODIC_AES_FR_FD` reference switch are still named when selected.
//!
//! # What is ASSERTED, never imposed
//!
//! `D(q) = D(q)ᴴ` and `D(−q) = D(q)*` are properties of a correct assembly.
//! Symmetrizing or Hermitizing would make both vacuous — and a WRONG PHASE
//! keeps `D(q)` Hermitian and its frequencies real, so nothing weaker than
//! the supercell identity catches one. [`DynamicalMatrixQ::hermiticity`] is
//! the measured defect; the caller asserts it. The acoustic sum rule at
//! `q = 0` is applied only on request
//! ([`DynamicalMatrixQ::apply_acoustic_sum_rule`]) and reports the magnitude
//! it removed.

use faer::c64;
use faer::mat::Mat;

use crate::calculator::GxtbCalculator;
use crate::error::{GxtbError, Result};
use crate::integrals::{GeneratedScfOptions, GeneratedScfState};
use crate::matrix::Matrix;
use crate::molecule::Molecule;
use crate::phonon::dynmat::{DynamicalMatrix, ForceConstants};
use crate::phonon::supercell::Supercell;
use crate::response::ResponseSolverConfig;
use crate::response::perturbation::Provenance;
use crate::response::solver::ResponseReport;

use super::ground_state::{BlochGroundState, ReferenceChannel};
use super::kernel_q::RouteBKernel;
use super::perturbation_supercell::{PhononPerturbation, phased_perturbation};
use super::solve_q::QResponseSolver;

/// The frozen-block finite-difference step (bohr) inside the raw-overlap
/// Hessian context — the value `hessian::analytic_hessian_report` runs at, so
/// the frozen leg here is bit-for-bit the frozen leg of the supercell Hessian
/// the cross gate compares against.
const FROZEN_STEP: f64 = 1.0e-3;

/// The energy-weighted density `W = Σ_i f_i ε_i c_i c_iᵀ` of a converged
/// restricted Fock with the FERMI–DIRAC occupations `f_i = 2·σ((ε_i − μ)/kT)`
/// the SCF itself filled with — the `W` of theory (17.3) at `kT > 0`.
///
/// # Why this exists (metallic DFPT gate 5, measured)
///
/// The crate's Pulay force and frozen-`(P, W)` Hessian both read `W` through
/// `hessian::hessian_energy_weighted_density`, which UNTIL rebuilt
/// it from the converged Fock with the AUFBAU filling
/// (`scf::energy_weighted_density` fills `⌊N/2⌋` orbitals at `f = 2`) — at
/// every `kT`, while the density `P` it was paired with was the Fermi-smeared
/// one. That is fixed: the production builder now branches on the state's
/// `electronic_kt` and calls `scf::fermi_energy_weighted_density` at `kT > 0`
/// (this function stays as the reference the fix was gated against, and the
/// history below is why it exists). On the dimerized-Li metal at
/// `kT = 0.005 Eh` the gate that checks `−dA/dR` against a finite difference
/// of `A = E − T·S_el` measured a `7.0e-3 Eh/bohr` miss on a `7.4e-3 Eh/bohr`
/// force from exactly that mismatch; with THIS `W` in the Pulay term the same
/// force closes at the finite-difference floor. Theory §17.2 ("nothing in the
/// gradient changes") presupposes the fractional `W`; the crate did not have
/// one, and this is it.
///
/// The `D(q)` assembly installs it on the supercell state as
/// `ElectronicState::energy_weighted_density_override` before the frozen leg
/// is built ([`DynmatQInputs::build`]), so `Φ_frozen(q)` is the frozen leg of
/// `A` and not of a functional that was never computed. Since
/// `hessian_energy_weighted_density` builds the same `W` itself from the
/// state's `electronic_kt` (`scf::fermi_energy_weighted_density`), so the
/// production gradient is `−dA/dR` too and the override is redundant; it is
/// kept so the `D(q)` route keeps measuring the object it always measured, and
/// gate 5 asserts the two builders' forces coincide rather than trusting it.
///
/// Diagonalizes `(fock, overlap)` exactly as `scf::energy_weighted_density`
/// does, so the difference between the two `W` is the occupation vector and
/// nothing else. Restricted only (`f_max = 2`); refuses `kT ≤ 0`, where the
/// aufbau `W` is the right one and the integer path must stay untouched.
pub fn fermi_energy_weighted_density(
    fock: &Matrix,
    overlap: &Matrix,
    electrons: usize,
    kt: f64,
) -> Result<Matrix> {
    if !(kt.is_finite() && kt > 0.0) {
        return Err(GxtbError::InvalidInput(format!(
            "fermi_energy_weighted_density: kT must be finite and strictly positive, got {kt} Eh \
             (at kT = 0 the aufbau energy-weighted density is the right one)"
        )));
    }
    let eigen = crate::scf::generalized_symmetric_eigen(fock, overlap)?;
    let nao = eigen.vectors.nrows();
    let norb = eigen.vectors.ncols();
    if electrons > 2 * norb {
        return Err(GxtbError::InvalidInput(format!(
            "{electrons} electrons cannot fit into {norb} restricted orbitals"
        )));
    }
    // The SAME fill the restricted SCF driver uses (`density_from_orbitals_fermi`:
    // one spin channel to occupations in [0, 1], doubled), so `W` and the
    // state's `P` carry one and the same occupation vector.
    let occupations = crate::scf::fermi_occupations(&eigen.values, electrons as f64 / 2.0, kt);
    let mut weighted = Matrix::zeros(nao, norb);
    for orbital in 0..norb {
        let factor = 2.0 * occupations[orbital] * eigen.values[orbital];
        for mu in 0..nao {
            weighted[(mu, orbital)] = factor * eigen.vectors[(mu, orbital)];
        }
    }
    weighted.mul(&eigen.vectors.transpose())
}

/// `tr(Xᴴ Y) = Σ_ij conj(X_ij) Y_ij`.
fn trace_adjoint(x: &Mat<c64>, y: &Mat<c64>) -> Result<c64> {
    if x.nrows() != y.nrows() || x.ncols() != y.ncols() {
        return Err(GxtbError::DimensionMismatch {
            context: "D(q) trace".to_string(),
            expected: format!("{}x{}", x.nrows(), x.ncols()),
            actual: format!("{}x{}", y.nrows(), y.ncols()),
        });
    }
    let mut acc = c64::new(0.0, 0.0);
    for i in 0..x.nrows() {
        for j in 0..x.ncols() {
            acc += x[(i, j)].conj() * y[(i, j)];
        }
    }
    Ok(acc)
}

/// `Φ(q) = Σ_Δ Φ(Δ) e^{+i 2π q·c_Δ}` — the MASS-UNWEIGHTED Fourier transform
/// of real-space force constants, in the cell order and with the phase
/// convention of [`crate::phonon::dynmat::dynamical_matrix`] (which then
/// applies the mass weights). Refuses a `q` incommensurate with the torus,
/// for the same reason that entry does.
pub fn fourier_force_constants(
    fc: &ForceConstants,
    q_fractional: [f64; 3],
) -> Result<(Matrix, Matrix)> {
    let [n1, n2, n3] = fc.replication;
    for (axis, (&q, &count)) in q_fractional.iter().zip(fc.replication.iter()).enumerate() {
        let scaled = q * count as f64;
        if !((scaled - scaled.round()).abs() <= 1.0e-9) {
            return Err(GxtbError::InvalidInput(format!(
                "q = {q_fractional:?} is not commensurate with the {:?} torus along axis \
                 {axis} (q_i*N_i = {scaled:.6}); an off-grid q needs the Route A kernel",
                fc.replication
            )));
        }
    }
    let dof = 3 * fc.primitive_atoms;
    if fc.blocks.len() != n1 * n2 * n3 {
        return Err(GxtbError::DimensionMismatch {
            context: "force-constant blocks for the Fourier transform".to_string(),
            expected: format!("{}", n1 * n2 * n3),
            actual: format!("{}", fc.blocks.len()),
        });
    }
    let mut real = Matrix::zeros(dof, dof);
    let mut imag = Matrix::zeros(dof, dof);
    let two_pi = 2.0 * std::f64::consts::PI;
    let mut delta = 0usize;
    for c1 in 0..n1 {
        for c2 in 0..n2 {
            for c3 in 0..n3 {
                let phase = two_pi
                    * (q_fractional[0] * c1 as f64
                        + q_fractional[1] * c2 as f64
                        + q_fractional[2] * c3 as f64);
                let (sin, cos) = phase.sin_cos();
                let block = &fc.blocks[delta];
                for row in 0..dof {
                    for column in 0..dof {
                        real[(row, column)] += block[(row, column)] * cos;
                        imag[(row, column)] += block[(row, column)] * sin;
                    }
                }
                delta += 1;
            }
        }
    }
    Ok((real, imag))
}

// ---------------------------------------------------------------------------
// The result
// ---------------------------------------------------------------------------

/// One assembled `D(q)`: the MASS-UNWEIGHTED force-constant matrix
/// `Φ(q) = D(q)` in Eh/bohr², plus the diagnostics the gates read.
#[derive(Clone, Debug)]
pub struct DynamicalMatrixQ {
    /// Fractional `q` (primitive reciprocal units).
    pub q_fractional: [f64; 3],
    /// Real part of `D(q)` (`3·nat × 3·nat`, Eh/bohr²).
    pub real: Matrix,
    /// Imaginary part of `D(q)`.
    pub imag: Matrix,
    /// The frozen-`(P, W)` leg alone, `Φ_frozen(q)` — the response legs are
    /// `(real, imag) − (frozen_real, frozen_imag)`, which is what the
    /// supercell cross gate actually exercises.
    pub frozen_real: Matrix,
    /// Imaginary part of the frozen leg.
    pub frozen_imag: Matrix,
    /// `max |D_ab − conj(D_ba)|` — MEASURED, never imposed.
    pub hermiticity: f64,
    /// `max |Im D_ab|` — the non-vacuity number: it is zero by construction
    /// at `q = 0` and `q = ½`, and must NOT be at a complex-phase `q`.
    pub imaginary_magnitude: f64,
    /// Every per-`(κ, β)` solve converged (design §2.2).
    pub converged: bool,
    /// Worst relative CG residual over the `3·nat` solves.
    pub residual: f64,
    /// Total operator applications.
    pub iterations: usize,
    /// The `WARNING [cpscf]` lines of the solves, verbatim.
    pub warnings: Vec<String>,
    /// [`Provenance::Analytic`] only when every solve converged AND no
    /// ingredient was a finite-difference row (the frozen the periodic finite-difference rows of
    /// `Φ_frozen`; the periodic AES F_R `F_R` rows only under `DIAG_PERIODIC_AES_FR_FD`).
    pub provenance: Provenance,
}

impl DynamicalMatrixQ {
    /// Refuse to be consumed when a solve did not converge or an ingredient
    /// was a finite difference (design §2.2, §15(e)).
    pub fn require_analytic(&self) -> Result<()> {
        self.provenance
            .require_analytic("D(q) / DFPT dynamical matrix")
    }

    /// `D_ab(q)` as a complex number.
    pub fn get(&self, row: usize, column: usize) -> c64 {
        c64::new(self.real[(row, column)], self.imag[(row, column)])
    }

    /// The MASS-WEIGHTED dynamical matrix, in the layout
    /// [`crate::phonon::dynmat::frequencies_cm`] consumes.
    pub fn mass_weighted(&self, primitive: &Molecule) -> Result<DynamicalMatrix> {
        let dof = self.real.nrows();
        if primitive.len() * 3 != dof {
            return Err(GxtbError::DimensionMismatch {
                context: "D(q) mass weighting".to_string(),
                expected: format!("{} atoms", dof / 3),
                actual: format!("{} atoms", primitive.len()),
            });
        }
        let mut inverse_sqrt_mass = Vec::with_capacity(dof);
        for atom in primitive.atoms() {
            let mass = crate::hessian::atomic_mass(atom.atomic_number)?;
            for _ in 0..3 {
                inverse_sqrt_mass.push(1.0 / mass.sqrt());
            }
        }
        let mut real = Matrix::zeros(dof, dof);
        let mut imag = Matrix::zeros(dof, dof);
        for row in 0..dof {
            for column in 0..dof {
                let weight = inverse_sqrt_mass[row] * inverse_sqrt_mass[column];
                real[(row, column)] = self.real[(row, column)] * weight;
                imag[(row, column)] = self.imag[(row, column)] * weight;
            }
        }
        Ok(DynamicalMatrix { real, imag })
    }

    /// The acoustic-sum-rule residual `max_{καβ} |Σ_{κ′} D_{κα,κ′β}(0)|`
    /// (Eh/bohr²). Only defined at `q = 0`, where a rigid translation of the
    /// whole crystal is the zero mode; refused elsewhere rather than
    /// returning a meaningless number.
    pub fn acoustic_sum_rule_residual(&self) -> Result<f64> {
        let atoms = self.acoustic_atom_count()?;
        Ok(acoustic_residual(&self.real, &self.imag, atoms))
    }

    /// Enforce the acoustic sum rule at Γ by projecting out the
    /// three mass-unweighted translations on both sides of the full
    /// force-constant matrix. Return the residual before the projection
    /// and refresh the Hermiticity and imaginary-magnitude diagnostics.
    /// The frozen contribution remains available in its original form.
    #[must_use = "the returned sum-rule residual measures the matrix before projection"]
    pub fn apply_acoustic_sum_rule(&mut self) -> Result<f64> {
        let atoms = self.acoustic_atom_count()?;
        let removed = acoustic_residual(&self.real, &self.imag, atoms);
        let real = project_translations(&self.real, atoms);
        let imag = project_translations(&self.imag, atoms);
        if real.data().iter().chain(imag.data()).any(|value| !value.is_finite()) {
            return Err(GxtbError::InvalidInput(
                "the acoustic projection exceeds the finite force-constant range".into(),
            ));
        }
        (self.hermiticity, self.imaginary_magnitude) = matrix_diagnostics(&real, &imag);
        self.real = real;
        self.imag = imag;
        Ok(removed)
    }

    fn acoustic_atom_count(&self) -> Result<usize> {
        self.require_gamma("the acoustic sum rule")?;
        let dof = self.real.nrows();
        if dof == 0 || dof % 3 != 0
            || self.real.ncols() != dof || self.imag.nrows() != dof || self.imag.ncols() != dof
        {
            return Err(GxtbError::InvalidInput(
                "the acoustic projection requires matching nonempty square 3N force-constant blocks".into(),
            ));
        }
        if self.real.data().iter().chain(self.imag.data()).any(|value| !value.is_finite()) {
            return Err(GxtbError::InvalidInput(
                "the acoustic projection requires finite force constants".into(),
            ));
        }
        Ok(dof / 3)
    }

    fn require_gamma(&self, what: &str) -> Result<()> {
        if self.q_fractional.iter().any(|component| *component != 0.0) {
            return Err(GxtbError::InvalidInput(format!(
                "{what} is a q = 0 statement (rigid translation is the zero mode only there); \
                 this D(q) carries q = {:?}",
                self.q_fractional
            )));
        }
        Ok(())
    }
}

fn acoustic_residual(real: &Matrix, imag: &Matrix, atoms: usize) -> f64 {
    let mut worst = 0.0_f64;
    for row in 0..real.nrows() {
        for axis in 0..3 {
            let sum = |matrix: &Matrix| {
                (0..atoms).map(|atom| matrix[(row, 3 * atom + axis)]).sum::<f64>()
            };
            worst = worst.max(sum(real).hypot(sum(imag)));
        }
    }
    worst
}

/// With normalized Cartesian translations in T, apply P D P for
/// P = I − T Tᵀ. Row/column means avoid a cubic dense matrix product.
fn project_translations(matrix: &Matrix, atoms: usize) -> Matrix {
    let dof = 3 * atoms;
    let inverse_atoms = 1.0 / atoms as f64;
    let mut rows = vec![[0.0; 3]; dof];
    let mut columns = vec![[0.0; 3]; dof];
    for row in 0..dof {
        for column in 0..dof {
            let value = inverse_atoms * matrix[(row, column)];
            rows[row][column % 3] += value;
            columns[column][row % 3] += value;
        }
    }
    let global: [[f64; 3]; 3] = std::array::from_fn(|a| {
        std::array::from_fn(|b| {
            (0..atoms).map(|atom| {
                let right = rows[3 * atom + a][b];
                let left = columns[3 * atom + b][a];
                inverse_atoms * right.midpoint(left)
            }).sum()
        })
    });
    let mut projected = Matrix::zeros(dof, dof);
    for row in 0..dof {
        for column in 0..dof {
            let right = rows[row][column % 3];
            let left = columns[column][row % 3];
            let original = matrix[(row, column)];
            let correction = global[row % 3][column % 3] - (right + left);
            // Halved intermediates retain finite results even when the
            // correction alone exceeds the finite range.
            projected[(row, column)] = if correction.is_finite() {
                original + correction
            } else {
                2.0 * (original.midpoint(global[row % 3][column % 3]) - right.midpoint(left))
            };
        }
    }
    projected
}

// ---------------------------------------------------------------------------
// Inputs shared across every q
// ---------------------------------------------------------------------------

/// Everything a `D(q)` needs that does NOT depend on `q`: one supercell SCF,
/// the Bloch ground state, the `F_R` / `∂S/∂R` columns and the frozen-`(P,W)`
/// force constants. Built once, reused at every `q`.
pub struct DynmatQInputs {
    /// The BvK supercell the SCF ran on.
    pub supercell: Supercell,
    /// The converged supercell state (the kernel build mutates its cached
    /// potential buffers).
    pub state: GeneratedScfState,
    /// The SCF options actually used (tightened, derivative buffers on).
    pub options: GeneratedScfOptions,
    /// The Bloch ground state. For a collinear reference this is the alpha
    /// channel, which supplies the common reciprocal grid.
    pub ground: BlochGroundState,
    /// `Φ_frozen(Δ)`: the Tier-1 frozen-`(P, W)` supercell Hessian folded onto
    /// the torus.
    pub frozen: ForceConstants,
    restricted_perturbations: Option<(Vec<Matrix>, Vec<Matrix>)>,
    /// `∂F_α/∂R` and `∂F_β/∂R` per supercell coordinate, built at the first
    /// per-q solve of an open shell.
    spin_fock_columns: Option<[Vec<Matrix>; 2]>,
    pub(super) unrestricted_calculator: Option<GxtbCalculator>,
    unrestricted_frozen: Option<crate::hessian::frozen_total::FrozenDensityHessian>,
    translations: Vec<[f64; 3]>,
    reciprocal: [[f64; 3]; 3],
    nao_primitive: usize,
    primitive_atoms: usize,
    replication: [usize; 3],
    /// The retired the periodic AES F_R AES row step, `Some` only under the
    /// `DIAG_PERIODIC_AES_FR_FD` switch (`periodic_aes_fd_rows`).
    aes_fd_step: Option<f64>,
    /// The frozen-density FdRows (the periodic finite-difference rows) the folded `Φ_frozen` sums:
    /// their largest step and names, carried into every `D(q)`'s provenance.
    frozen_finite_difference: Option<(f64, Vec<&'static str>)>,
}

impl DynmatQInputs {
    /// Run the supercell SCF (at the tightened phonon tolerances every phonon
    /// route uses) and build every q-independent ingredient.
    ///
    /// Collinear spin uses the coupled unrestricted analytic Hessian of the
    /// BvK supercell with each spin population held fixed. A restricted
    /// Fermi-smeared SCF (`electronic_kt > 0`)
    /// takes the metallic path of
    /// metallic DFPT: the Bloch state is filled at that temperature and the
    /// supercell state receives the Fermi-weighted `W`
    /// ([`fermi_energy_weighted_density`]) that its frozen leg must be built
    /// from.
    pub fn build(
        calculator: &GxtbCalculator,
        primitive: &Molecule,
        replication: [usize; 3],
        scf_options: &GeneratedScfOptions,
    ) -> Result<Self> {
        scf_options
            .refuse_moving_shifts("the density-functional perturbation theory of phonons")?;
        let supercell = crate::phonon::supercell::build_supercell(primitive, replication)?;
        let mut options = super::ground_state::bloch_reference_options(
            &supercell.molecule,
            replication,
            crate::phonon::dynmat::tightened_scf(scf_options),
        );
        options.include_derivative_buffers = true;
        let mut state = calculator.generate_scf_state(&supercell.molecule, options.clone())?;
        let collinear = state.unrestricted_scf.is_some();
        if collinear {
            crate::calculator::require_converged_probe(&state, "open-shell D(q)")?;
        }
        // metallic DFPT (theory §17.3/§17.6): at `kT > 0` the frozen leg of `A`
        // contracts `−Tr(W ∂²S/∂R²)` with the FERMI-weighted `W`, and the
        // state's own `W` route rebuilds the aufbau one (see
        // `fermi_energy_weighted_density` for the measured consequence). It is
        // installed here, once, before anything reads it. At `kt = 0` nothing
        // is installed and the integer path is bit-for-bit what it was.
        if !collinear && options.resolved_electronic_kt() > 0.0 {
            if state
                .electronic_state
                .energy_weighted_density_override
                .is_some()
            {
                return Err(GxtbError::NotImplemented {
                    feature: "D(q) at kT > 0 on a state that already supplies its own \
                              energy-weighted density (a divide-and-conquer state)"
                        .to_string(),
                    stage: "metallic DFPT (design §15 metals / fractional occupation)".to_string(),
                });
            }
            let electronic = &state.electronic_state;
            let (Some(fock), Some(overlap), Some(electrons)) = (
                &electronic.fock,
                &electronic.overlap,
                electronic.electron_count,
            ) else {
                return Err(GxtbError::InvalidInput(
                    "D(q) at kT > 0 needs the converged Fock, the overlap and the electron count \
                     to build the Fermi-weighted energy-weighted density"
                        .to_string(),
                ));
            };
            let weighted = fermi_energy_weighted_density(
                fock,
                overlap,
                electrons,
                options.resolved_electronic_kt(),
            )?;
            state.electronic_state.energy_weighted_density_override = Some(weighted);
        }
        // metallic DFPT (theory §17): a supercell SCF that ran at a finite
        // electronic temperature gets its Bloch state FILLED at that
        // temperature, on the k-resolved spectrum with the BZ weights. The
        // supercell SCF's own fill conserves a plain count of states over the
        // flattened spectrum; only the weighted one conserves `Σ_k w_k Σ_n f`,
        // and on a uniform BvK grid the two conditions coincide, so this is a
        // re-derivation of the same `μ` in the representation the response
        // needs — with its electron count asserted inside
        // `with_electronic_temperature`. `kt = 0` leaves the integer path
        // untouched (the call is a no-op there), which is why it is
        // unconditional.
        let ground = if collinear {
            BlochGroundState::from_supercell_state_for_spin(
                &state,
                &supercell.molecule,
                replication,
                ReferenceChannel::Alpha,
            )?
        } else {
            BlochGroundState::from_supercell_state(&state, &supercell.molecule, replication)?
                .with_electronic_temperature(options.resolved_electronic_kt())?
        };
        let density = state
            .electronic_state
            .density
            .as_ref()
            .ok_or_else(|| GxtbError::InvalidInput("D(q) needs the converged density".to_string()))?
            .clone();
        let restricted_perturbations = if collinear {
            None
        } else {
            let overlap_columns = state
                .electronic_state
                .overlap_derivatives
                .as_ref()
                .ok_or_else(|| {
                    GxtbError::InvalidInput(
                        "D(q) needs the overlap derivative buffers (include_derivative_buffers)"
                            .to_string(),
                    )
                })?
                .clone();
            let fock_columns =
                crate::hessian::fock_geometry::analytic_fock_geometry_derivatives_all(
                    calculator,
                    &supercell.molecule,
                    &options,
                    &state,
                    &density,
                )?;
            Some((fock_columns, overlap_columns))
        };
        // The frozen-(P, W) leg `L_ab` of Scheme A, folded onto the torus.
        let frozen_super = crate::hessian::frozen_density_hessian(
            calculator,
            &supercell.molecule,
            &options,
            &state.electronic_state,
            FROZEN_STEP,
        )?;
        let frozen_finite_difference = frozen_super.finite_difference_rows();
        let frozen = crate::phonon::dynmat::force_constants_from_supercell_hessian(
            &frozen_super.matrix,
            &supercell,
        )?;
        let (_, _, translations) =
            crate::integrals::kpoint_realspace_blocks(&state, &supercell.molecule, replication)?;
        let supercell_vectors = *supercell
            .molecule
            .cell()
            .ok_or_else(|| GxtbError::InvalidInput("D(q) needs a periodic cell".to_string()))?
            .vectors();
        let mut primitive_vectors = [[0.0f64; 3]; 3];
        for axis in 0..3 {
            for component in 0..3 {
                primitive_vectors[axis][component] =
                    supercell_vectors[axis][component] / replication[axis] as f64;
            }
        }
        let reciprocal = *crate::periodic::Lattice::new(primitive_vectors)?.reciprocal();
        let aes_fd_step =
            crate::response::cubic_force::periodic_aes_fd_rows(&supercell.molecule, &state);
        Ok(Self {
            supercell,
            state,
            options,
            ground,
            frozen,
            restricted_perturbations,
            spin_fock_columns: None,
            unrestricted_calculator: collinear.then(|| calculator.clone()),
            unrestricted_frozen: collinear.then_some(frozen_super),
            translations,
            reciprocal,
            nao_primitive: ground_nao(&density, replication)?,
            primitive_atoms: primitive.len(),
            replication,
            aes_fd_step,
            frozen_finite_difference,
        })
    }

    /// The restricted `+q` phonon perturbation of one primitive `(κ, β)`.
    ///
    /// An open-shell dynamical matrix uses two spin Fock derivative
    /// columns in the supercell Hessian.
    pub fn perturbation(
        &self,
        atom: usize,
        axis: usize,
        q_fractional: [f64; 3],
    ) -> Result<PhononPerturbation> {
        let (fock, overlap) = self.restricted_perturbations.as_ref().ok_or_else(|| {
            GxtbError::InvalidInput(
                "a single Bloch phonon operator needs a restricted reference; collinear D(q) uses both spin Fock derivatives".into(),
            )
        })?;
        phased_perturbation(
            fock,
            overlap,
            &self.translations,
            &self.reciprocal,
            self.primitive_atoms,
            self.nao_primitive,
            atom,
            axis,
            q_fractional,
        )
    }

    /// The beta channel of an open shell whose D(q) the coupled per-q solve can
    /// serve: integer filling with a gap in each channel, no solvation and no
    /// density-dependent correction. `None` sends D(q) to the folded supercell
    /// Hessian.
    fn per_q_beta_ground(&self) -> Result<Option<BlochGroundState>> {
        if self.unrestricted_calculator.is_none()
            || self.options.resolved_electronic_kt() > 0.0
            || self.options.solvation.is_some()
            || self.state.scc_potential.solvation_state().is_some()
            || self.state.scc_potential.refuse_density_head("the per-q open-shell D(q)").is_err()
        {
            return Ok(None);
        }
        let beta = BlochGroundState::from_supercell_state_for_spin(
            &self.state,
            &self.supercell.molecule,
            self.replication,
            ReferenceChannel::Beta,
        )?;
        for ground in [&self.ground, &beta] {
            if !fills_whole_bands(ground)? {
                return Ok(None);
            }
        }
        Ok(Some(beta))
    }

    /// Build [`Self::spin_fock_columns`] unless they exist.
    fn prepare_spin_perturbations(&mut self) -> Result<()> {
        use rayon::prelude::*;
        if self.spin_fock_columns.is_some() {
            return Ok(());
        }
        let electronic = &self.state.electronic_state;
        let (Some(calculator), Some(alpha), Some(beta)) = (
            self.unrestricted_calculator.as_ref(),
            electronic.alpha_density.as_ref(),
            electronic.beta_density.as_ref(),
        ) else {
            return Err(GxtbError::InvalidInput(
                "the spin Fock derivatives need an open-shell reference".to_string(),
            ));
        };
        let pairs: Vec<(Matrix, Matrix)> = (0..3 * self.supercell.molecule.len())
            .into_par_iter()
            .map(|coordinate| {
                crate::hessian::fock_geometry::analytic_spin_fock_geometry_derivatives(
                    calculator, &self.supercell.molecule, &self.options, &self.state, alpha, beta,
                    coordinate,
                )
            })
            .collect::<Result<_>>()?;
        let (alpha, beta) = pairs.into_iter().unzip();
        self.spin_fock_columns = Some([alpha, beta]);
        Ok(())
    }

    /// The `+q` phonon perturbation of one primitive `(κ, β)` on an open
    /// shell, for each spin channel.
    fn spin_perturbation(
        &self,
        atom: usize,
        axis: usize,
        q_fractional: [f64; 3],
    ) -> Result<[PhononPerturbation; 2]> {
        let (Some([alpha, beta]), Some(overlap)) = (
            self.spin_fock_columns.as_ref(),
            self.state.electronic_state.overlap_derivatives.as_ref(),
        ) else {
            return Err(GxtbError::InvalidInput(
                "the open-shell phonon operators were not prepared".to_string(),
            ));
        };
        let phase = |fock: &[Matrix]| {
            phased_perturbation(
                fock,
                overlap,
                &self.translations,
                &self.reciprocal,
                self.primitive_atoms,
                self.nao_primitive,
                atom,
                axis,
                q_fractional,
            )
        };
        Ok([phase(alpha)?, phase(beta)?])
    }

    /// Atoms per primitive cell.
    pub fn primitive_atoms(&self) -> usize {
        self.primitive_atoms
    }

    /// BvK replication.
    pub fn replication(&self) -> [usize; 3] {
        self.replication
    }
}

/// Whether every k point fills the same number of bands, up to one gap of the
/// whole mesh.
fn fills_whole_bands(ground: &BlochGroundState) -> Result<bool> {
    let occupied = ground.electrons_per_cell;
    let (mut top, mut bottom) = (f64::NEG_INFINITY, f64::INFINITY);
    for index in 0..ground.kpoints().len() {
        let values = &ground.eigen_at(index)?.values;
        if let Some(&value) = occupied.checked_sub(1).and_then(|last| values.get(last)) {
            top = top.max(value);
        }
        if let Some(&value) = values.get(occupied) {
            bottom = bottom.min(value);
        }
    }
    Ok(top < bottom)
}

fn ground_nao(density: &Matrix, replication: [usize; 3]) -> Result<usize> {
    let cells: usize = replication.iter().product();
    if cells == 0 || !density.nrows().is_multiple_of(cells) {
        return Err(GxtbError::InvalidInput(format!(
            "{} supercell AOs do not divide over {cells} cells",
            density.nrows()
        )));
    }
    Ok(density.nrows() / cells)
}

// ---------------------------------------------------------------------------
// The assembly
// ---------------------------------------------------------------------------

/// Assemble `D(q)` at one commensurate `q` (theory §5).
///
/// One [`RouteBKernel`] and one [`QResponseSolver`] are built at this `q`, one
/// response solve is run per primitive degree of freedom `b = (κ′, β)`, and
/// every row `a = (κ, α)` is contracted against it through the ADJOINT of the
/// `+q` perturbation matrices (the `−q` partner rule), for a restricted
/// reference and for a collinear open shell with a gap in each channel (one
/// coupled solve for both spins). An open shell that is smeared, metallic,
/// solvated or carries a density-dependent correction takes the full
/// analytical Cartesian Hessian of the supercell, folded to the requested
/// commensurate sector ([`folded_open_shell_dynamical_matrix_q`]). In every
/// case `D(q)` is reported with its measured Hermiticity.
pub fn dynamical_matrix_q(
    inputs: &mut DynmatQInputs,
    q_fractional: [f64; 3],
    config: &ResponseSolverConfig,
) -> Result<DynamicalMatrixQ> {
    dynamical_matrix_q_inner(inputs, q_fractional, config, true)
}

/// [`dynamical_matrix_q`] with the metallic OCCUPATION RESPONSE DISABLED —
/// the falsifier of theory §17.10 gate 6.
///
/// **The result is a WRONG `D(q)` for a metal and must never be used as one.**
/// Its purpose is to be measured against [`dynamical_matrix_q`] on the same
/// fixture: dropping `δf` removes the (17.17)/(17.18) legs, and the assembly
/// becomes the second derivative of `A` restricted to the off-diagonal `δρ` —
/// still Hermitian and still translation invariant, because a restricted
/// variational minimum is still a variational minimum (theory §17.6,
/// corrected), but the WRONG value: it misses the finite-difference
/// `d²A/dR²` by the curvature the occupation channel carries. If `D(0)` does
/// not MOVE between the two calls, the fixture's `D_F` is too small for the
/// enabled one to be evidence of anything.
///
/// On an integer-filled state this is [`dynamical_matrix_q`]: there is no
/// occupation response to disable, and the two must agree bitwise.
pub fn dynamical_matrix_q_without_occupation_response(
    inputs: &mut DynmatQInputs,
    q_fractional: [f64; 3],
    config: &ResponseSolverConfig,
) -> Result<DynamicalMatrixQ> {
    dynamical_matrix_q_inner(inputs, q_fractional, config, false)
}

fn dynamical_matrix_q_inner(
    inputs: &mut DynmatQInputs,
    q_fractional: [f64; 3],
    config: &ResponseSolverConfig,
    occupation_response: bool,
) -> Result<DynamicalMatrixQ> {
    let open_shell = inputs.unrestricted_calculator.is_some();
    let beta = inputs.per_q_beta_ground()?;
    if open_shell && beta.is_none() {
        return unrestricted_dynamical_matrix_q(inputs, q_fractional, config, occupation_response);
    }
    if open_shell {
        inputs.prepare_spin_perturbations()?;
    }
    let replication = inputs.replication;
    let nat = inputs.primitive_atoms;
    let ndof = 3 * nat;
    let kernel = RouteBKernel::build(
        &mut inputs.state,
        &inputs.supercell.molecule,
        replication,
        &inputs.options,
        &inputs.ground,
        q_fractional,
    )?;
    let solver = match &beta {
        Some(beta) => QResponseSolver::new_open_shell(&inputs.ground, beta, &kernel, q_fractional)?,
        None => QResponseSolver::new(&inputs.ground, &kernel, q_fractional)?,
    };
    let solver = if occupation_response {
        solver
    } else {
        solver.without_occupation_response()
    };
    // The k list of the solver: the grid, twice for an open shell.
    let kpoints = solver.kpoints().to_vec();

    // The `+q` perturbations (one per spin channel), and their Bloch blocks for
    // the `ā` (row) leg.
    let mut perturbations: Vec<Vec<PhononPerturbation>> = Vec::with_capacity(ndof);
    let mut fock_blocks: Vec<Vec<Mat<c64>>> = Vec::with_capacity(ndof);
    let mut overlap_blocks: Vec<Vec<Mat<c64>>> = Vec::with_capacity(ndof);
    for coordinate in 0..ndof {
        let (atom, axis) = (coordinate / 3, coordinate % 3);
        let channels = if open_shell {
            Vec::from(inputs.spin_perturbation(atom, axis, q_fractional)?)
        } else {
            vec![inputs.perturbation(atom, axis, q_fractional)?]
        };
        let grid = kpoints.len() / channels.len();
        let at = |index: usize| &channels[index / grid];
        fock_blocks.push(kpoints.iter().enumerate().map(|(i, &k)| at(i).fock_at(k)).collect());
        overlap_blocks.push(
            kpoints
                .iter()
                .enumerate()
                .map(|(i, &k)| at(i).overlap_at(k))
                .collect(),
        );
        perturbations.push(channels);
    }

    let (frozen_real, frozen_imag) = fourier_force_constants(&inputs.frozen, q_fractional)?;
    let mut real = frozen_real.clone();
    let mut imag = frozen_imag.clone();
    let mut report = ResponseReport::new();
    for (column, perturbation) in perturbations.iter().enumerate() {
        let response = match perturbation.as_slice() {
            [alpha, beta] => solver.solve_open_shell(alpha, beta, config)?,
            [total] => solver.solve(total, config)?,
            _ => unreachable!("one perturbation per spin channel"),
        };
        report.absorb(&response.solution);
        for row in 0..ndof {
            let mut value = c64::new(0.0, 0.0);
            for index in 0..kpoints.len() {
                value += trace_adjoint(&fock_blocks[row][index], &response.density[index])?;
                value -= trace_adjoint(
                    &overlap_blocks[row][index],
                    &response.energy_weighted[index],
                )?;
            }
            if !value.re.is_finite() || !value.im.is_finite() {
                return Err(GxtbError::InvalidInput(format!(
                    "non-finite D(q) entry at (row {row}, column {column}) for q = \
                     {q_fractional:?}"
                )));
            }
            real[(row, column)] += value.re;
            imag[(row, column)] += value.im;
        }
    }

    let (hermiticity, imaginary_magnitude) = matrix_diagnostics(&real, &imag);

    let solved = report.provenance();
    report.emit();
    // design §15(e): the frozen FdRows (the periodic finite-difference rows) of `Φ_frozen` — and, under the
    // DIAG_PERIODIC_AES_FR_FD switch only, the retired the periodic AES F_R AES `F_R` rows —
    // are finite-difference ingredients of every `D(q)` entry.
    let mut warnings = report.warnings;
    let mut step: Option<f64> = None;
    if let Some(aes_step) = inputs.aes_fd_step {
        warnings.push(crate::response::cubic_force::periodic_aes_warning(aes_step));
        step = Some(aes_step);
    }
    if let Some((row_step, names)) = &inputs.frozen_finite_difference {
        warnings.push(format!(
            "WARNING [provenance] periodic frozen rows: Phi_frozen sums {} as cell-preserving \
             finite-difference rows (FdRow, step {row_step:.1e} bohr, FD-inventory items \
             the periodic finite-difference rows); D(q) reports Provenance::FiniteDifference",
            names.join(", ")
        ));
        step = Some(step.map_or(*row_step, |s| s.max(*row_step)));
    }
    let provenance = match (solved, step) {
        (Provenance::Analytic, Some(step)) => Provenance::FiniteDifference { step },
        (other, _) => other,
    };
    Ok(DynamicalMatrixQ {
        q_fractional,
        real,
        imag,
        frozen_real,
        frozen_imag,
        hermiticity,
        imaginary_magnitude,
        converged: report.converged,
        residual: report.max_residual,
        iterations: report.iterations,
        warnings,
        provenance,
    })
}

/// `D(q)` of an open shell from the full Cartesian Hessian of the BvK
/// supercell, folded to `q`: the route of every open-shell state that
/// [`dynamical_matrix_q`] cannot solve per `q`, and an independent reference
/// for those it can.
///
/// # Errors
/// A closed-shell reference; the supercell Hessian's own refusals.
pub fn folded_open_shell_dynamical_matrix_q(
    inputs: &mut DynmatQInputs,
    q_fractional: [f64; 3],
    config: &ResponseSolverConfig,
) -> Result<DynamicalMatrixQ> {
    unrestricted_dynamical_matrix_q(inputs, q_fractional, config, true)
}

fn unrestricted_dynamical_matrix_q(
    inputs: &mut DynmatQInputs,
    q_fractional: [f64; 3],
    config: &ResponseSolverConfig,
    occupation_response: bool,
) -> Result<DynamicalMatrixQ> {
    inputs.ground.k_plus_q_index(0, q_fractional)?;
    config.validate()?;
    let calculator = inputs.unrestricted_calculator.as_ref().ok_or_else(|| {
        GxtbError::InvalidInput("open-shell D(q) needs the calculator behind its reference".into())
    })?;
    let relaxed =
        crate::hessian::relaxed_total::relaxed_density_hessian_unrestricted_with_frozen(
            calculator,
            &inputs.supercell.molecule,
            &inputs.options,
            &mut inputs.state,
            FROZEN_STEP,
            FROZEN_STEP,
            config,
            occupation_response,
            inputs.unrestricted_frozen.as_ref(),
        )?;
    let folded = crate::phonon::dynmat::force_constants_from_supercell_hessian(
        &relaxed.matrix,
        &inputs.supercell,
    )?;
    let translation_defect = folded.translation_invariance.ok_or_else(|| {
        GxtbError::InvalidInput("open-shell D(q) needs a full supercell Hessian".into())
    })?;
    let tolerance = 1e-8 * relaxed.matrix.max_abs().max(1.0);
    if relaxed.converged
        && (!translation_defect.is_finite()
            || !relaxed.antisymmetry.is_finite()
            || translation_defect.max(relaxed.antisymmetry) > tolerance)
    {
        return Err(GxtbError::InvalidInput(format!(
            "open-shell D(q) needs a primitive-periodic variational state; force-constant translation defect {translation_defect:.6e}, Cartesian reciprocity defect {:.6e} Eh/bohr^2",
            relaxed.antisymmetry,
        )));
    }
    let (real, imag) = fourier_force_constants(&folded, q_fractional)?;
    let frozen = crate::phonon::dynmat::force_constants_from_supercell_hessian(
        &relaxed.frozen,
        &inputs.supercell,
    )?;
    let (frozen_real, frozen_imag) = fourier_force_constants(&frozen, q_fractional)?;
    let (hermiticity, imaginary_magnitude) = matrix_diagnostics(&real, &imag);
    Ok(DynamicalMatrixQ {
        q_fractional,
        real,
        imag,
        frozen_real,
        frozen_imag,
        hermiticity,
        imaginary_magnitude,
        converged: relaxed.converged,
        residual: relaxed.max_cg_residual,
        iterations: relaxed.iterations,
        warnings: relaxed.warnings,
        provenance: relaxed.provenance,
    })
}

fn matrix_diagnostics(real: &Matrix, imag: &Matrix) -> (f64, f64) {
    let mut hermiticity = 0.0_f64;
    for row in 0..real.nrows() {
        for column in 0..real.ncols() {
            let defect = (real[(row, column)] - real[(column, row)])
                .hypot(imag[(row, column)] + imag[(column, row)]);
            hermiticity = hermiticity.max(defect);
        }
    }
    (hermiticity, imag.max_abs())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A deterministic `Φ(Δ)` on a `[4,1,1]` torus with ONE primitive atom,
    /// asymmetric in `Δ` (so `Δ = 1` and `Δ = 3` are different matrices and a
    /// conjugated exponent is visible).
    fn probe() -> ForceConstants {
        let mut blocks = Vec::with_capacity(4);
        for delta in 0..4usize {
            let mut block = Matrix::zeros(3, 3);
            for row in 0..3 {
                for column in 0..3 {
                    block[(row, column)] = ((delta * 7 + row * 5 + column * 3) % 11) as f64 - 5.0;
                }
            }
            blocks.push(block);
        }
        ForceConstants {
            replication: [4, 1, 1],
            primitive_atoms: 1,
            blocks,
            translation_invariance: None,
            symmetrization_residual: None,
            converged: true,
            warnings: Vec::new(),
        }
    }

    /// The mass-unweighted transform: the `q = 0` value is the plain block
    /// sum, `q = ¼` is genuinely complex, `Φ(−q) = Φ(q)*`, and an off-grid
    /// `q` is refused rather than silently distorted.
    #[test]
    fn the_force_constant_transform_matches_its_phase_convention() {
        let fc = probe();
        let (real, imag) = fourier_force_constants(&fc, [0.0; 3]).expect("Γ");
        let mut worst = 0.0f64;
        for row in 0..3 {
            for column in 0..3 {
                let sum: f64 = fc.blocks.iter().map(|b| b[(row, column)]).sum();
                worst = worst.max((real[(row, column)] - sum).abs());
                worst = worst.max(imag[(row, column)].abs());
            }
        }
        eprintln!("Γ transform vs the plain block sum: {worst:.3e}");
        assert!(
            worst <= 1.0e-13,
            "the Γ transform is not the block sum: {worst:.3e}"
        );

        let (quarter_real, quarter_imag) =
            fourier_force_constants(&fc, [0.25, 0.0, 0.0]).expect("q = ¼");
        let magnitude = quarter_imag
            .data()
            .iter()
            .fold(0.0f64, |acc, value| acc.max(value.abs()));
        eprintln!("q = ¼ imaginary magnitude: {magnitude:.3e}");
        assert!(magnitude > 1.0, "q = ¼ is real — the phase never entered");

        // Φ(−q) = Φ(q)*, on the transform alone (real Φ(Δ)).
        let (minus_real, minus_imag) =
            fourier_force_constants(&fc, [0.75, 0.0, 0.0]).expect("q = ¾");
        let mut worst = 0.0f64;
        for row in 0..3 {
            for column in 0..3 {
                worst = worst.max((minus_real[(row, column)] - quarter_real[(row, column)]).abs());
                worst = worst.max((minus_imag[(row, column)] + quarter_imag[(row, column)]).abs());
            }
        }
        eprintln!("time reversal of the transform: {worst:.3e}");
        assert!(worst <= 1.0e-13, "Φ(−q) ≠ Φ(q)*: {worst:.3e}");

        let error = fourier_force_constants(&fc, [0.3, 0.0, 0.0]).expect_err("off-grid q");
        assert!(matches!(error, GxtbError::InvalidInput(_)), "{error}");
    }

    #[test]
    fn the_complex_gamma_projection_preserves_hermiticity_and_recomputes_diagnostics() {
        let atoms = 3;
        let dof = 3 * atoms;
        let mut real = Matrix::zeros(dof, dof);
        let mut imag = Matrix::zeros(dof, dof);
        for i in 0..dof {
            for j in i..dof {
                let real_value = ((7 * i + 11 * j) % 17) as f64 - 8.0;
                let imag_value = if i == j { 0.0 } else { (3 * i + j) as f64 / 8.0 };
                (real[(i, j)], real[(j, i)]) = (real_value, real_value);
                (imag[(i, j)], imag[(j, i)]) = (imag_value, -imag_value);
            }
        }
        let frozen_real = real.clone();
        let frozen_imag = imag.clone();
        let mut matrix = DynamicalMatrixQ {
            q_fractional: [0.0; 3],
            real,
            imag,
            frozen_real: frozen_real.clone(),
            frozen_imag: frozen_imag.clone(),
            hermiticity: 99.0,
            imaginary_magnitude: 99.0,
            converged: true,
            residual: 0.0,
            iterations: 0,
            warnings: Vec::new(),
            provenance: Provenance::Analytic,
        };
        let initial_residual = matrix.acoustic_sum_rule_residual().unwrap();
        let removed = matrix.apply_acoustic_sum_rule().unwrap();
        let residual = matrix.acoustic_sum_rule_residual().unwrap();
        assert_eq!(removed, initial_residual);
        assert!(removed > 1.0 && residual < 2.0e-14);
        assert_eq!(matrix.frozen_real, frozen_real);
        assert_eq!(matrix.frozen_imag, frozen_imag);

        let mut projector = Matrix::identity(dof);
        for i in 0..dof {
            for j in 0..dof {
                if i % 3 == j % 3 {
                    projector[(i, j)] -= 1.0 / atoms as f64;
                }
            }
        }
        let reference = |raw: &Matrix| projector.mul(raw).unwrap().mul(&projector).unwrap();
        let (expected_real, expected_imag) = (reference(&frozen_real), reference(&frozen_imag));
        let mut max_delta = 0.0_f64;
        let mut hermiticity = 0.0_f64;
        let mut imaginary = 0.0_f64;
        for i in 0..dof {
            for j in 0..dof {
                max_delta = max_delta.max(
                    (matrix.real[(i, j)] - expected_real[(i, j)])
                        .hypot(matrix.imag[(i, j)] - expected_imag[(i, j)]),
                );
                hermiticity = hermiticity.max(
                    (matrix.real[(i, j)] - matrix.real[(j, i)])
                        .hypot(matrix.imag[(i, j)] + matrix.imag[(j, i)]),
                );
                imaginary = imaginary.max(matrix.imag[(i, j)].abs());
            }
        }
        assert!(max_delta < 5.0e-15, "{max_delta:.3e}");
        assert_eq!(matrix.hermiticity, hermiticity);
        assert_eq!(matrix.imaginary_magnitude, imaginary);
        assert!(hermiticity < 5.0e-15 && imaginary > 0.1);
        eprintln!("complex Γ projection: initial residual {removed:.3e}, final {residual:.3e}, Hermiticity {hermiticity:.3e}, dense projector error {max_delta:.3e}");
    }

    /// The acoustic sum rule is a `q = 0` statement and refuses elsewhere;
    /// the projection removes exactly the row sum it reports.
    #[test]
    fn the_sum_rule_projection_reports_what_it_removes() {
        let mut real = Matrix::zeros(6, 6);
        for row in 0..6 {
            for column in 0..6 {
                real[(row, column)] = ((row * 5 + column * 3) % 7) as f64 - 3.0;
            }
        }
        let mut matrix = DynamicalMatrixQ {
            q_fractional: [0.0; 3],
            real,
            imag: Matrix::zeros(6, 6),
            frozen_real: Matrix::zeros(6, 6),
            frozen_imag: Matrix::zeros(6, 6),
            hermiticity: 0.0,
            imaginary_magnitude: 0.0,
            converged: true,
            residual: 0.0,
            iterations: 0,
            warnings: Vec::new(),
            provenance: Provenance::Analytic,
        };
        let before = matrix.acoustic_sum_rule_residual().expect("residual");
        let removed = matrix.apply_acoustic_sum_rule().expect("projection");
        let after = matrix.acoustic_sum_rule_residual().expect("residual after");
        eprintln!("ASR: before {before:.3e}, removed {removed:.3e}, after {after:.3e}");
        assert_eq!(before, removed);
        assert!(before > 1.0, "vacuous probe");
        assert!(after <= 1.0e-13, "the projection left {after:.3e}");

        assert_eq!(
            (matrix.hermiticity, matrix.imaginary_magnitude),
            matrix_diagnostics(&matrix.real, &matrix.imag)
        );

        matrix.q_fractional = [0.5, 0.0, 0.0];
        let error = matrix
            .acoustic_sum_rule_residual()
            .expect_err("off-Γ sum rule");
        assert!(matches!(error, GxtbError::InvalidInput(_)), "{error}");
    }
}
