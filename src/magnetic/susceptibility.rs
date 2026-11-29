// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Magnetizability `χ` and the anti-Hermitian (imaginary) response sector
//! (design §8.2, plan the imaginary response and magnetizability).
//!
//! # The sector, in one paragraph
//!
//! `B{α}` is the crate's only ANTI-HERMITIAN perturbation (design §2.1): with
//! the `i` factored out, `U^B = i Ũ` and `δP = i A` with `A` real
//! ANTISYMMETRIC. Every g-xTB term whose density dependence is
//! `SymmetricDualPopulation` or `SpinPopulation`, and every density-independent
//! operator term (`None`), then contributes NOTHING — `Tr(A·W) = 0` for
//! antisymmetric `A` and symmetric `W`. That is not a modelling choice, it is
//! a registry property, and it is asserted as such against
//! [`crate::integrals::registry::TermDescriptor::p_dependence`] rather than
//! against a hand-written list (design §2.1). What survives is exactly the
//! `DensityBilinear` family: the direct exchange.
//!
//! # The exchange sign — the correction this module exists to encode
//!
//! design §8.2 writes the response equation with `Φ + K₁[A]`, where
//! `K₁[D] = −⅛(stage[D]ᵀ + M[D])` is `crate::response::kernel`'s
//! pair-symmetric kernel (kernel.rs:84). **That is a sign error as literally
//! written**, and the reason is worth spelling out because it is invisible on
//! the symmetric densities every other consumer of `K₁` uses.
//!
//! `M[D] = ∇_P tr(D·stage[P])` is the FROBENIUS gradient, so
//!
//! ```text
//!   K₁[D] = (F[D])ᵀ ,        F[D] = −⅛(stage[D] + stage*[D])
//! ```
//!
//! with `F` the TRACE-PAIRING gradient — the Fock in Roothaan's sense, i.e.
//! the operator that actually acts in the response equation. On a real
//! SYMMETRIC density the transpose is invisible (`K₁ = F`), which is why
//! every existing gate passes either way. On an ANTISYMMETRIC `A` it is not:
//!
//! ```text
//!   Antisym(K₁[A]) = − Antisym(F[A]) .
//! ```
//!
//! The operator the imaginary CPSCF must apply is therefore built from
//! **`K₁[A]ᵀ`**, not `K₁[A]` — with one further step forced by the
//! measurement in the next section.
//!
//! # A the design notes gate that does not hold as written, and what replaces it
//!
//! design §8.2 also says to assert "the antisymmetry of `K₁[A]` (≤1e-12)".
//! **Measured on water, that is false** — see
//! `probe_the_antisymmetry_of_the_exchange_kernel`, which records it:
//!
//! ```text
//!   A = random antisymmetric : |K₁[A]| = 3.59e-2, Sym part 1.60e-2, Antisym part 3.55e-2
//!   A = [P, S]               : |K₁[A]| = 8.31e-2, Sym part 8.31e-2, Antisym part 1.84e-2
//! ```
//!
//! For the physically shaped probe `A = PS − SP` the SYMMETRIC part is 4.5×
//! the antisymmetric one. The reason is structural, not numerical:
//! `K₁[D] = −⅛(L[D]ᵀ + M[D])` with `L = kfock_stage` a linear map built from
//! `S·G·S`-shaped products with shell-dependent weights, and nothing makes
//! `L[A]ᵀ + M[A]` odd under transposition. What `crate::response::kernel`
//! actually documents about `K₁` is that it is PAIR-SYMMETRIC — a statement
//! about the bilinear form `⟨B, K₁[A]⟩`, not about the matrix's transpose.
//!
//! Three consequences:
//!
//! 1. A non-zero symmetric part means the raw `K₁` does **not close the
//!    anti-Hermitian sector**: applied to `δP = iA` it would drive a real,
//!    Hermitian density response as well. The sector operator must therefore
//!    be PROJECTED, and that projection is not an ad-hoc repair — it is
//!    required by HERMITICITY OF THE FOCK and it is already written into the
//!    normative theory. The perturbed exchange Fock in this sector is
//!    `F_x = i Φ_x`, and `F_x` is Hermitian exactly when `Φ_x` is real
//!    ANTISYMMETRIC (`Herm(iY) = i·Anti(Y)` for real `Y`); accordingly
//!    `docs/theory.md` §15.8 (15.52) writes it with an
//!    explicit `Anti(…)`, and design §14's own note says "the anti-Hermitian kernel core defines the
//!    kernel as the antisymmetric part of the Fock, `Antisym(F[A])`".
//!    [`antisymmetric_exchange_kernel`] returns `Antisym(K₁[A]ᵀ)` for exactly
//!    that reason, and [`antisymmetric_exchange_kernel_raw`] exposes the
//!    unprojected object so the discarded symmetric part stays measurable
//!    rather than invisible.
//! 2. AFTER the projection the transpose IS exactly a sign flip, because
//!    `Antisym(Xᵀ) = −Antisym(X)`:
//!
//!    ```text
//!      Antisym(K₁[A]ᵀ) = − Antisym(K₁[A]) .
//!    ```
//!
//!    So the §8.2 correction is a **global sign on the exchange contribution
//!    to χ** — not a subtle reshuffling. An implementation that "forgot the
//!    transpose" does not get a slightly wrong `χ`; it gets the exchange
//!    contribution with the wrong sign, which survives every symmetry and
//!    invariance gate and is caught only by design §8.2 gate (iii), the
//!    finite-`B` complex-SCF oracle.
//! 3. design §8.2's antisymmetry gate should be REPLACED by (a) the antisymmetry
//!    of the PROJECTED operator (trivial, but it pins the projection) and
//!    (b) the self-adjointness of the projected kernel in the response metric,
//!    which is the `LinearKernel` conformance property of design §2.2 and the
//!    thing the CG actually needs. That replacement gate is implemented and
//!    MEASURED here — `⟨B, K[A]⟩ = ⟨A, K[B]⟩` holds to 3.8e-16 relative on
//!    water — so the sector kernel is conformant even though the design notes gate as
//!    written is not satisfiable.
//!
//! # What the oracle SELECTED, and the gap it left behind
//!
//! design §8.2 makes the finite-`B` complex-SCF oracle the arbiter of the sign,
//! and it is now run ([`finite_field_susceptibility_oracle`], built on
//! [`crate::magnetic::field::magnetic_field_scf`] — the refusal that used to
//! stand here said the oracle "needs a test-only `scf_complex`", and that
//! module has landed). Its verdict, measured on water with a random
//! antisymmetric probe:
//!
//! ```text
//!   |Im F_x(S, iA)|              = 5.3871e-2      (the operator the SCF applies)
//!   residual vs +Antisym(K₁[A]ᵀ) = 1.455e-1       ← SELECTED
//!   residual vs −Antisym(K₁[A]ᵀ) = 1.968e0        (= design §8.2 as written)
//!   ⟨K_anti, K_x⟩ / ⟨K_anti, K_anti⟩ = +1.0573    (positive projection)
//! ```
//!
//! **The transpose correction is confirmed**: design §8.2's uncorrected
//! `Φ + K₁[A]` is refuted by the Hamiltonian the oracle converges.
//!
//! But the two do not COINCIDE: the residual of the selected sign is 14.6 % of
//! the operator, and that gap is theory's **OPEN 15.8(a)** — the real-arithmetic
//! `stage + stageᵀ` of `crate::response::kernel` against the `stage + stage⋆`
//! the `ᵀ → †` transliteration of [`crate::magnetic::scf_complex`] runs. On a
//! real symmetric density the two are bitwise identical, which is why nothing
//! before §8.2 could see it; on `δP = iA` they are 14.6 % apart. §15.8 requires
//! that number to be measured before §8.2 ships, and
//! `the_oracle_selects_the_transposed_exchange_kernel_sign` measures it.
//!
//! `χ` therefore acts with [`imaginary_sector_exchange_kernel`] — the Fock of
//! the SHIPPED finite-`B` Hamiltonian — and not with the §8.2 literal
//! `Antisym(K₁[A]ᵀ)`, because `χ` is the second derivative of the shipped
//! energy and must be the derivative of the Hamiltonian the oracle converges.
//! [`antisymmetric_exchange_kernel`] stays as the design notes's literal object and as the
//! reference the 14.6 % is measured against. Both are self-adjoint on the
//! sector (8.6e-16 and 3.8e-16 relative on water), so both are admissible CG
//! operators; only one is the derivative of the shipped energy.
//!
//! # Honesty note
//!
//! See [`crate::magnetic`]: g-xTB is not parameterized for magnetic response,
//! and `χ` additionally depends on the DECLARED model extension `T^mag`
//! ([`crate::magnetic::giao::MagneticModel`]) — under phase inheritance alone
//! an atom has `χ ≡ 0`.

use crate::error::{GxtbError, Result};
use crate::hessian::cpscf::{OccVirtResponsePropagator, refuse_smeared_reference};
use crate::hessian::cpscf_uhf::UcphfSystem;
use crate::integrals::UnifiedExchangeKernelInputs;
use crate::integrals::{GeneratedSccPotential, GeneratedScfOptions, GeneratedScfState};
use crate::magnetic::field::{
    LondonPhase, LondonPhaseModel, MagneticFieldOptions, magnetic_field_scf,
    magnetic_geometry_seeds, magnetic_unrestricted_geometry_seeds,
};
use crate::magnetic::giao::{
    MagneticModel, MomentOrigin, SPEED_OF_LIGHT_AU, angular_momentum_matrices,
    pair_midpoint_second_moments,
};
use crate::magnetic::scf_complex::{ComplexMatrix, complex_unified_exchange};
use crate::matrix::Matrix;
use crate::response::perturbation::{OperatorParity, Provenance};
use crate::response::solver::{Amplitude, Density, ResponseSystem, solve};
use crate::response::solver_config::ResponseSolverConfig;

/// Which off-manifold extension of the exchange energy acts on an
/// ANTISYMMETRIC density (design §2.2).
///
/// The g-xTB exchange is defined as an energy functional on SYMMETRIC
/// densities, and an energy functional does not determine the ERI pairing
/// that fixes its value on the antisymmetric sector. The two extensions the
/// plan names are here, and the production choice is not a default that can
/// be silently changed — it is recorded on the result type.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExchangeAntisym {
    /// The canonical trace-pairing extension `E₁ = −⅛ tr(P·stage[P])`, whose
    /// gradient on the antisymmetric sector is `K₁[A]ᵀ`
    /// ([`antisymmetric_exchange_kernel`]). **The only production choice**
    /// (design §2.2).
    ///
    /// The transpose is the whole content of the module-level correction: the
    /// `K₁` of `crate::response::kernel` is the FROBENIUS gradient
    /// `K₁[D] = (F[D])ᵀ`, and what the response equation applies is the
    /// TRACE-PAIRING gradient `F`. Because `K₁[A]` is antisymmetric on this
    /// sector, the transpose reduces to a sign flip — so the choice between
    /// `K₁[A]` and `K₁[A]ᵀ` is the choice between `+` and `−` on the entire
    /// exchange contribution to `χ`. The finite-`B` complex-SCF oracle of
    /// design §8.2 gate (iii) SELECTED the transposed sign (module docs).
    ///
    /// **Which concrete operator [`magnetizability`] applies**: this variant
    /// names the trace-pairing READING of the exchange extension; the matrix
    /// `χ` acts with is the one the SHIPPED finite-`B` Hamiltonian applies,
    /// [`imaginary_sector_exchange_kernel`], which is that reading evaluated
    /// with the `ᵀ → †` slots of [`crate::magnetic::scf_complex`] rather than
    /// with the real-arithmetic `stage`. The two agree in sign and differ by
    /// a measured 14.6 % (theory OPEN 15.8(a)); `χ` uses the Hamiltonian's
    /// own, because `χ` is that Hamiltonian's second derivative.
    TracePairing,
    /// `Ê(P) = E(Sym P)` — zero antisymmetric exchange, the TD-DFTB-consistent
    /// reading. A DIAGNOSTIC route only: design §2.2 marks it test-only and not
    /// selectable in production, because §8.1/§8.2 adopt a non-zero exchange
    /// kernel for the imaginary sector.
    Zero,
}

impl ExchangeAntisym {
    /// The production choice, named rather than defaulted.
    pub fn production() -> Self {
        Self::TracePairing
    }

    /// `Ok(())` for the production choice; a typed refusal for the diagnostic
    /// one, so a sensitivity study cannot leak into a shipped number.
    pub fn require_production(self) -> Result<()> {
        match self {
            Self::TracePairing => Ok(()),
            Self::Zero => Err(GxtbError::InvalidInput(
                "ExchangeAntisym::Zero is a diagnostic (TD-DFTB-compatible) reading of the \
                 antisymmetric exchange sector and is not selectable in production (design §2.2); \
                 the production kernel is the trace-pairing gradient K1[A]^T"
                    .to_string(),
            )),
        }
    }
}

/// `K_anti[A] = Antisym(K₁[A]ᵀ)` — the exchange operator of the
/// anti-Hermitian sector, PROJECTED onto the sector it acts in.
///
/// `A` is the REAL ANTISYMMETRIC part of the first-order density (`δP = iA`).
/// Two things happen here, and the module docs derive both:
///
/// 1. the TRANSPOSE, because `crate::response::kernel`'s `K₁` is the Frobenius
///    gradient `(F)ᵀ` while the response equation applies the trace-pairing
///    gradient `F` (design §8.2's `Φ + K₁[A]` corrected to `Φ + K₁[A]ᵀ`);
/// 2. the ANTISYMMETRIC PROJECTION, because the raw `K₁[A]` has a substantial
///    symmetric part (measured — design §8.2's antisymmetry claim does not hold)
///    and an unprojected operator would not close the sector. This is the design notes
///    §14's "define the kernel as the antisymmetric part of the Fock,
///    `Antisym(F[A])`".
///
/// Use [`antisymmetric_exchange_kernel_raw`] when the discarded symmetric part
/// is the thing being studied.
///
/// `Ok(None)` means the unified exchange is disabled or absent for this
/// potential — a structural statement about the model, not a deferral, and it
/// is distinct from returning a zero matrix.
///
/// # Errors
///
/// [`GxtbError::InvalidInput`] when `a` is not square, when it does not match
/// the potential's AO count, or when it is not antisymmetric to `1e-10` — the
/// last one is a statement about the CALLER's argument (design §15(h2)), not a
/// deferral: applying this kernel to a symmetric density would silently
/// return the wrong sign.
pub fn antisymmetric_exchange_kernel(
    potential: &GeneratedSccPotential,
    shell_charges: &[f64],
    a: &Matrix,
) -> Result<Option<Matrix>> {
    let Some(raw) = antisymmetric_exchange_kernel_raw(potential, shell_charges, a)? else {
        return Ok(None);
    };
    let n = raw.nrows();
    let mut projected = Matrix::zeros(n, n);
    for r in 0..n {
        for c in 0..n {
            projected[(r, c)] = 0.5 * (raw[(r, c)] - raw[(c, r)]);
        }
    }
    Ok(Some(projected))
}

/// `K₁[A]ᵀ` WITHOUT the antisymmetric projection — the diagnostic form.
///
/// Exposed so that the symmetric part [`antisymmetric_exchange_kernel`]
/// discards stays measurable. That part is not small (module docs), and the
/// question of what it means physically — whether the trace-pairing extension
/// of the exchange functional simply does not close the anti-Hermitian sector,
/// or whether the projection is the correct definition — is a THEORY question
/// this scaffolding records rather than settles.
///
/// # Errors
///
/// Same as [`antisymmetric_exchange_kernel`].
pub fn antisymmetric_exchange_kernel_raw(
    potential: &GeneratedSccPotential,
    shell_charges: &[f64],
    a: &Matrix,
) -> Result<Option<Matrix>> {
    if !a.is_square() {
        return Err(GxtbError::InvalidInput(format!(
            "the anti-Hermitian exchange kernel needs a square density, got {}x{}",
            a.nrows(),
            a.ncols()
        )));
    }
    let defect = antisymmetry_defect(a);
    if !(defect <= 1.0e-10) {
        return Err(GxtbError::InvalidInput(format!(
            "the anti-Hermitian exchange kernel was given a density whose antisymmetry defect is \
             {defect:e} (tolerance 1e-10); delta-P in the imaginary sector is i*A with A real \
             ANTIsymmetric, and applying K1^T to a symmetric density returns the wrong sign"
        )));
    }
    let kernel =
        crate::response::kernel::exchange_direct_kernel_general(potential, shell_charges, a)?;
    Ok(kernel.map(|matrix| matrix.transpose()))
}

/// `K_x[A] := Im F_x(S, iA)` — the exchange operator the SHIPPED finite-`B`
/// Hamiltonian actually applies in the anti-Hermitian sector.
///
/// # Why this exists next to [`antisymmetric_exchange_kernel`]
///
/// design §8.2's kernel is `K₁[A]ᵀ`, built from the REAL-arithmetic stage map
/// of `crate::response::kernel`. The finite-`B` Hamiltonian that
/// [`crate::magnetic::field::magnetic_field_scf`] converges — and therefore
/// the energy design §8.2 gate (iii)'s oracle differentiates — is
/// [`crate::magnetic::scf_complex::complex_unified_exchange`], the `ᵀ → †`
/// transliteration of the same functional (theory §15.8 (15.13)). On a REAL
/// SYMMETRIC density the two coincide bitwise, which is why nothing before
/// §8.2 could tell them apart. On `δP = iA` they do NOT: the conjugated
/// reads flip sign where the plain transposed reads do not, and the gap is
/// exactly theory's **OPEN 15.8(a)** (`stage + stageᵀ` vs `stage + stage⋆`),
/// which §15.8 requires to be MEASURED before §8.2 ships.
///
/// Measured on water with a random antisymmetric probe: the two operators
/// agree in SIGN and differ by **14.6 %** of the operator's scale — see
/// `the_oracle_selects_the_transposed_exchange_kernel_sign`, which records
/// both residuals. `χ` uses THIS operator, because `χ` is the second
/// derivative of the shipped energy and must be the derivative of the
/// Hamiltonian the oracle converges; [`antisymmetric_exchange_kernel`] stays
/// as the design notes's literal object and as the reference the gap is measured against.
///
/// The result is real ANTIsymmetric by construction:
/// `F_x(S, conj P) = conj F_x(S, P)` at real `S` makes `F_x(S, iA)` purely
/// imaginary, and Hermiticity of `F_x` then makes its imaginary channel
/// antisymmetric. Both are ASSERTED here rather than imposed.
///
/// `Ok(None)` means the unified exchange is absent from this model — a
/// structural statement, not a deferral.
///
/// # Errors
///
/// [`GxtbError::InvalidInput`] for a non-square `a`, an `a` that is not
/// antisymmetric to `1e-10`, or an evaluated Fock whose real channel or
/// antisymmetry defect exceeds `1e-10` of its own scale.
pub fn imaginary_sector_exchange_kernel(
    potential: &GeneratedSccPotential,
    shell_charges: &[f64],
    a: &Matrix,
) -> Result<Option<Matrix>> {
    if !a.is_square() {
        return Err(GxtbError::InvalidInput(format!(
            "the imaginary-sector exchange kernel needs a square density, got {}x{}",
            a.nrows(),
            a.ncols()
        )));
    }
    let defect = antisymmetry_defect(a);
    if !(defect <= 1.0e-10) {
        return Err(GxtbError::InvalidInput(format!(
            "the imaginary-sector exchange kernel was given a density whose antisymmetry defect \
             is {defect:e} (tolerance 1e-10); delta-P in this sector is i*A with A real \
             ANTIsymmetric"
        )));
    }
    let Some(inputs) = potential.unified_exchange_kernel_inputs(shell_charges) else {
        return Ok(None);
    };
    let n = a.nrows();
    let mut density = ComplexMatrix::zeros(n, n);
    density.im = a.clone();
    let metric = ComplexMatrix::from_real(potential.overlap.clone());
    let exchange = complex_unified_exchange(
        &density,
        &metric,
        &inputs.g_shell,
        &inputs.k_atom,
        &inputs.shell_lambda,
        &inputs.ri,
        &potential.ao_shell,
        &inputs.ao_atom,
    )?;
    let scale = exchange.fock.im.max_abs().max(1.0e-300);
    let real_leak = exchange.fock.re.max_abs();
    if !(real_leak <= 1.0e-10 * scale) {
        return Err(GxtbError::InvalidInput(format!(
            "the imaginary-sector exchange Fock has a REAL channel of {real_leak:e} against an \
             imaginary channel of {scale:e}; F_x(S, iA) must be purely imaginary for a real \
             metric and a real reference, so the sector is not closed"
        )));
    }
    let image_defect = antisymmetry_defect(&exchange.fock.im);
    if !(image_defect <= 1.0e-10 * scale) {
        return Err(GxtbError::InvalidInput(format!(
            "the imaginary-sector exchange kernel image has an antisymmetry defect of \
             {image_defect:e} on a scale of {scale:e}; Hermiticity of F_x forces it to vanish"
        )));
    }
    Ok(Some(exchange.fock.im))
}

/// `max_{μν} |X_{μν} + X_{νμ}|` — the antisymmetry defect of a real matrix.
pub fn antisymmetry_defect(matrix: &Matrix) -> f64 {
    let mut worst = 0.0_f64;
    for r in 0..matrix.nrows() {
        for c in 0..matrix.ncols() {
            worst = worst.max((matrix[(r, c)] + matrix[(c, r)]).abs());
        }
    }
    worst
}

/// Which reference state `χ` was assembled on (design §8.2: "UHF solves
/// independently per spin").
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MagnetizabilityReference {
    /// A closed-shell (restricted) reference: one imaginary CPSCF with
    /// `f = 2`.
    Restricted,
    /// A collinear open-shell (UHF) reference: the imaginary CPSCF is solved
    /// INDEPENDENTLY PER SPIN — the two channels share the phased metric and
    /// every spin-free operator (`T^mag`, the ACP projector), carry their own
    /// real-slot Fock `∂E/∂P_eff^σ` and their own direct exchange
    /// `2·Im F_x(S, iA^σ)`, and are coupled by NOTHING (module docs of
    /// [`magnetizability_unrestricted_channels`]) — and
    /// `χ = −Σ_σ E_σ^{(BB)}` with the spin-free frozen legs on the total
    /// density.
    Unrestricted {
        /// `N_α`.
        alpha_electrons: usize,
        /// `N_β`.
        beta_electrons: usize,
    },
}

/// One spin channel of a collinear reference, as
/// [`magnetizability_unrestricted_channels`] takes it.
///
/// A plain triple rather than a `GeneratedScfState` field set so that the
/// closed-shell LIMIT is constructible: handing the unrestricted engine
/// `(P/2, F, N/2)` twice from a restricted solve is the gate that pins it to
/// the restricted assembly (design §8.2, gate (a) of the open-shell wave).
#[derive(Clone, Copy, Debug)]
pub struct SpinChannelReference<'a> {
    /// The converged channel density `P^σ` (real symmetric).
    pub density: &'a Matrix,
    /// The converged channel Fock `F^σ`, in the metric `scc_potential.overlap`.
    pub fock: &'a Matrix,
    /// `N_σ`, the number of `f = 1` occupied spin orbitals.
    pub electrons: usize,
}

/// The static magnetizability tensor and everything a consumer needs to know
/// about how it was produced (design §2.2 reporting policy, §8.1 the magnetic model extension).
///
/// `converged`, `warnings` and `provenance` are mandatory on every response
/// result: an unconverged imaginary CPSCF returns its numbers WITH
/// `converged = false` and the solver's `WARNING [cpscf]` lines, and the
/// consumer propagates both unchanged.
#[derive(Clone, Debug, PartialEq)]
pub struct Magnetizability {
    /// `χ_αβ = −E^{(B_α B_β)}` in atomic units, Cartesian.
    pub chi: [[f64; 3]; 3],
    /// Which Hamiltonian produced it — phase inheritance alone, or phase
    /// inheritance plus the declared `T^mag` extension.
    pub model: MagneticModel,
    /// Which antisymmetric-exchange extension acted in the response.
    pub exchange_antisym: ExchangeAntisym,
    /// Which reference the response was solved on — restricted, or
    /// per-spin on a collinear open shell.
    pub reference: MagnetizabilityReference,
    /// Gauge origin the London phases were referred to (bohr). Reported
    /// because gate N1 is a statement ABOUT this choice, not independent of
    /// it.
    pub gauge_origin: [f64; 3],
    /// Whether every response solve behind the tensor converged.
    pub converged: bool,
    /// Largest relative residual of the response solves or finite-field SCFs.
    pub max_residual: f64,
    /// Solver and model warnings, propagated verbatim.
    pub warnings: Vec<String>,
    /// Where the derivative came from.
    pub provenance: Provenance,
}

impl Magnetizability {
    /// `max_{αβ} |χ_αβ − χ_βα|` — the symmetry residual of the ASYMMETRIC
    /// assembly, which design §8.2 requires to be asserted rather than
    /// symmetrized away.
    pub fn symmetry_residual(&self) -> f64 {
        let mut worst = 0.0_f64;
        for a in 0..3 {
            for b in 0..3 {
                worst = worst.max((self.chi[a][b] - self.chi[b][a]).abs());
            }
        }
        worst
    }

    /// Isotropic magnetizability `⅓ tr χ`.
    pub fn isotropic(&self) -> f64 {
        (self.chi[0][0] + self.chi[1][1] + self.chi[2][2]) / 3.0
    }
}

/// `N_A a₀³` in cm³/mol — the atomic unit of magnetizability this track uses,
/// in the molar units experiment quotes.
///
/// `a₀ = 0.529177210544e-8 cm` (CODATA 2022) and `N_A = 6.02214076e23 /mol`
/// give `N_A a₀³ = 8.92378e-2 cm³/mol`. Carried as a named constant because
/// every `[experimental]` comparison in this module goes through it, and
/// because the GAUSSIAN atomic units of [`crate::magnetic::field::BOHR_MAGNETON_AU`]
/// are what make it the right factor (with `μ_B = ½` the field unit would be
/// `c` times larger and this conversion would be wrong by `c²`).
pub const CM3_PER_MOL_PER_AU: f64 = 8.923_78e-2;

/// The closed-form Langevin susceptibility of a one-centre system,
/// `χ = −⟨r²⟩ / 6c²` (design §8.2 gate (iv)).
///
/// It is here because it is the gate that VERIFIES THE DECLARED MODEL
/// EXTENSION, not the convention: a single centre has `R_μν = 0`, so every
/// London moment of [`crate::magnetic::giao`] vanishes identically and phase
/// inheritance alone gives `χ ≡ 0`. A hydrogen atom reproducing this number
/// is therefore evidence that `T^mag` is present and correctly normalized —
/// and its FAILURE is the signature of a missing `T^mag`, not of a bad basis.
///
/// `mean_square_radius` is `⟨r²⟩` in bohr²; the result is in atomic units of
/// magnetizability (`Eh/T²` in the a.u. convention `T^mag`'s `1/c²` sets).
pub fn hydrogen_langevin_susceptibility(mean_square_radius: f64) -> f64 {
    -mean_square_radius / (6.0 * SPEED_OF_LIGHT_AU * SPEED_OF_LIGHT_AU)
}

/// `out = a + scale·b` for two complex blocks.
fn complex_axpy(a: &ComplexMatrix, b: &ComplexMatrix, scale: f64) -> ComplexMatrix {
    let mut out = a.clone();
    for r in 0..out.nrows() {
        for c in 0..out.ncols() {
            out.re[(r, c)] += scale * b.re[(r, c)];
            out.im[(r, c)] += scale * b.im[(r, c)];
        }
    }
    out
}

/// [`imaginary_sector_exchange_kernel`] with the structural `None` (no
/// unified exchange in this model) mapped to the zero operator.
///
/// The distinction is kept at the source: `None` is a statement ABOUT THE
/// MODEL — a g-xTB parameterisation without the unified exchange has no
/// anti-Hermitian kernel at all — and turning it into a zero here is the one
/// place that reading is made, in a helper whose name says so.
fn antisym_kernel_or_zero(
    potential: &GeneratedSccPotential,
    shell_charges: &[f64],
    a: &Matrix,
) -> Result<Matrix> {
    Ok(
        imaginary_sector_exchange_kernel(potential, shell_charges, a)?
            .unwrap_or_else(|| Matrix::zeros(a.nrows(), a.ncols())),
    )
}

/// The phased unified exchange as a function of its METRIC SLOT alone, with
/// the density and every shell-resolved input frozen at the converged state.
///
/// # Why one evaluation is enough to differentiate it
///
/// `E_x` and `F_x = ∂E_x/∂P` are HOMOGENEOUS QUADRATIC in `S`, exactly. Read
/// off [`crate::magnetic::scf_complex::complex_unified_exchange`]'s own chain:
/// `T1 = S·P` (one `S`), `K1 = ½S·P·S` (two), `P3 = Had(P)` (none), and
/// `kstage = Had(K1) + (Had(T1) + ½S·P3)·S` — every surviving term carries
/// EXACTLY two `S` factors, the Hadamard passes and the `symv` diagonals are
/// real-linear maps of their inputs, and `finalize` is linear. Hence, writing
/// the map as `Q(S) = 𝔅(S, S)` with `𝔅` the (real) symmetric bilinear form,
///
/// ```text
///   Q(S + λΔ) − Q(S − λΔ) = 2λ·[𝔅(S,Δ) + 𝔅(Δ,S)] = 2λ · DQ(S)[Δ]
/// ```
///
/// for EVERY `λ`. That is an algebraic identity, not a limit: the `O(λ²)`
/// pieces cancel identically because there is no cubic term to leave a
/// remainder. It is therefore NOT a finite difference — and the `λ` is chosen
/// to make `λΔ` the size of `S` rather than small, precisely so that no
/// cancellation of nearly equal numbers takes place. The λ-INDEPENDENCE is
/// measured (`the_exchange_slot_map_is_exactly_quadratic_in_the_metric`),
/// which is what turns the argument above into a gate.
///
/// The alternative — hand-writing a directional derivative of the four-slot
/// chain — would be a SECOND implementation of production's exchange, which
/// is the one thing the magnetic track does nowhere else.
pub(crate) struct ExchangeSlots<'a> {
    pub(crate) density: &'a ComplexMatrix,
    pub(crate) inputs: UnifiedExchangeKernelInputs,
    pub(crate) ao_shell: &'a [usize],
}

impl ExchangeSlots<'_> {
    /// `(E_x, F_x)` at the metric `s`.
    pub(crate) fn eval(&self, s: &ComplexMatrix) -> Result<(f64, ComplexMatrix)> {
        let kernel = &self.inputs;
        let exchange = complex_unified_exchange(
            self.density,
            s,
            &kernel.g_shell,
            &kernel.k_atom,
            &kernel.shell_lambda,
            &kernel.ri,
            self.ao_shell,
            &kernel.ao_atom,
        )?;
        Ok((exchange.energy, exchange.fock))
    }

    /// A scale that makes `λΔ` the size of `s` — the choice that removes the
    /// cancellation, not one that makes a difference quotient accurate.
    fn slot_scale(s: &ComplexMatrix, delta: &ComplexMatrix) -> f64 {
        let reference = s.max_abs();
        let size = delta.max_abs();
        if !(size > 0.0) || !(reference > 0.0) {
            return 1.0;
        }
        reference / size
    }

    /// `DF_x(s)[Δ]` — the metric-slot derivative of the exchange FOCK.
    pub(crate) fn fock_derivative(
        &self,
        s: &ComplexMatrix,
        delta: &ComplexMatrix,
    ) -> Result<ComplexMatrix> {
        let lambda = Self::slot_scale(s, delta);
        let (_, up) = self.eval(&complex_axpy(s, delta, lambda))?;
        let (_, down) = self.eval(&complex_axpy(s, delta, -lambda))?;
        Ok(complex_axpy(&up, &down, -1.0).scaled(0.5 / lambda))
    }

    /// `2𝔅(x, y)` — the symmetric bilinear form of the ENERGY, i.e. the mixed
    /// second derivative `∂²E_x(x + t y)/∂t∂(…)` coefficient that
    /// `E_x(S(B))`'s Taylor expansion needs.
    fn energy_bilinear(&self, x: &ComplexMatrix, y: &ComplexMatrix) -> Result<f64> {
        let lambda = Self::slot_scale(x, y);
        let (up, _) = self.eval(&complex_axpy(x, y, lambda))?;
        let (down, _) = self.eval(&complex_axpy(x, y, -lambda))?;
        Ok(0.5 * (up - down) / lambda)
    }
}

/// The first- and second-order magnetic operators of the PAIR-MIDPOINT
/// (Peierls) Hamiltonian at `B = 0`, plus the FROZEN second-order energy.
///
/// Everything here is an exact `B`-derivative of the Hamiltonian
/// [`crate::magnetic::field::magnetic_field_scf`] converges in — that is the
/// whole point, because the §8.2 gate (iii) oracle converges THAT Hamiltonian
/// and the two must be derivatives of one and the same energy.
pub(crate) struct MagneticOperators {
    /// `θ^{(α)}_μν = (1/2c)(R_μ × R_ν)_α` — the pair phase per unit field,
    /// real ANTISYMMETRIC (the production phase table at the unit field).
    pub(crate) theta: [Matrix; 3],
    /// `Σ^{(α)} = θ^{(α)} ∘ S` — the metric response, `S^{(α)} = iΣ^{(α)}`.
    /// Shared by every spin channel (the metric is spin-free).
    pub(crate) sigma: [Matrix; 3],
    /// `S^{(αβ)} = −(θ^{(α)} θ^{(β)}) ∘ S`, real SYMMETRIC.
    pub(crate) second_overlap: [[Matrix; 3]; 3],
    /// `Φ^{σ(α)}` — the explicit first-order Fock of each spin channel,
    /// `F^{σ(α)}|_P = iΦ^{σ(α)}`, real ANTIsymmetric. ONE entry for a
    /// restricted reference, TWO (`α`, `β`) for a collinear open shell — the
    /// spin-free operators (`T^mag`, the ACP projector) enter every entry
    /// identically, the pair-local Fock and the exchange are per channel.
    pub(crate) phi: Vec<[Matrix; 3]>,
    /// `E^{(αβ)}|_P` — the second explicit `B`-derivative of the energy at
    /// FIXED density, summed over the channels.
    pub(crate) frozen: [[f64; 3]; 3],
    /// `F^{(αβ)}_frozen = ∂E^{(αβ)}|_P/∂P`, present only when the caller asked
    /// for it ([`MagneticOperators::build_with_frozen_fock`]). `None` on the
    /// `χ` path, which needs the scalar alone and must not pay for nine
    /// kernel-sized objects it never reads.
    pub(crate) frozen_fock: Option<FrozenSecondOrderFock>,
    /// The Mulliken shell charges the exchange inputs were rebuilt at — taken
    /// from the SAME Hamiltonian evaluation, so the CPSCF kernel and the
    /// frozen second order cannot be built at two different `λ(q)` sets.
    pub(crate) shell_charges: Vec<f64>,
}

/// `F^{(B_αB_β)}_frozen = ∂E^{(αβ)}|_P/∂P` — the FIRST `P`-derivative of the
/// frozen second-order magnetic energy (theory §33.4), in the split form its
/// consumers actually want.
///
/// # Why it is split rather than summed
///
/// The pair-local half is `−(F_pl ∘ θ_αθ_β) − K_pl[P ∘ θ_αθ_β]`: differentiate
/// `E^{(αβ)}_pl|_P = −Σ_{rc}F_pl(P)_{rc}P_{rc}(θ_αθ_β)_{rc}` once, the explicit
/// `P` giving the first term and the `P` inside `F_pl` the second. Applying
/// `K_pl` here would cost NINE kernel builds, need the MUTABLE potential this
/// constructor does not hold, and be thrown away: every consumer contracts
/// `F^{(BB)}_frozen` against some density `D`, and the kernel is SYMMETRIC, so
///
/// ```text
///   Tr(K_pl[P ∘ θ_αθ_β] · D) = Tr((P ∘ θ_αθ_β) · K_pl[D])
/// ```
///
/// turns nine applications per `(α,β)` into ONE per consumer density — which
/// the consumer usually already has. So the kernel's ARGUMENT is published
/// and the application is left to [`Self::trace_against`].
///
/// # ONE identity is checkable here, and three that look like identities are
/// not
///
/// The tempting gate is homogeneity in `P`: the ACP projector and `T^mag` are
/// LINEAR in the density, so `Tr(F·P) = E`, and the pair-local explicit half
/// has the same shape. **All three of those are vacuous**, because each is
/// built by DELETING the explicit `P` from an energy written as `E = Σ F·P`.
/// A relation you obtain by removing a factor and then restoring it by
/// tracing cannot fail, and a gate that cannot fail is not one.
///
/// The unified exchange is different and is the real gate. Its `F_x` is not
/// obtained by deleting anything: it comes back from production's own
/// [`ExchangeSlots::eval`] alongside `E_x`, through a chain this module never
/// re-implements. `E_x` is homogeneous QUADRATIC in the density, so
/// `Tr(F_x·P) = 2E_x` is a statement about two independently produced objects
/// and CAN fail — it is measured as [`Self::exchange_homogeneity_residual`].
/// There is no finite difference anywhere in it: the slot map is exactly
/// quadratic in the metric, so the two-point form is an identity and the
/// `λ` is chosen to make `λΔ` the SIZE of `S` rather than small.
///
/// What no identity here reaches is the pair-local KERNEL half,
/// `−K_pl[P ∘ θ_αθ_β]`. Its argument is `P ∘ θ_αθ_β` by construction, so
/// every relation built from it is circular. That half is gated one level up,
/// by the third-order oracle `E^{(B_αB_βF_γ)} = −∂χ/∂F` against the first
/// `F`-difference of the analytic `χ` — which is the reason the Cotton-Mouton hypermagnetizability takes the
/// third derivative BEFORE the fourth, rather than burying both new objects
/// in a fourth-order sum where a failure names neither.
///
/// # Per spin channel (open-shell Cotton-Mouton)
///
/// On a collinear open shell the object is ONE per channel, `[σ][α][β]`:
/// the pair-local explicit half `−(F^σ_pl ∘ θ_αθ_β)` with that channel's own
/// pair-local Fock (the shared charge/AES potential plus the channel's spin
/// potential — `MagneticSpinSeeds`), the spin-free ACP and `T^mag` blocks
/// IDENTICAL in both channels, and the exchange block at the channel's own
/// density with the open-shell weight 2. The kernel argument is `P^σ ∘ θθ`
/// per channel, and its image is the COUPLED pair-local kernel
/// `−K^{pl,σ}[P^α ∘ θθ, P^β ∘ θθ]` (charge and AES on the total, the spin
/// sector on the difference), so [`Self::trace_against`] takes the density
/// AND the kernel image per channel and sums:
///
/// ```text
///   Σ_σ Tr(F^{(αβ),σ}_frozen D^σ) = Σ_σ [ Tr(explicit^σ D^σ) − Tr((P^σ∘θθ) K^{pl,σ}[D]) ]
/// ```
///
/// by the symmetry of the coupled bilinear form `Σ_σ Tr(K^{pl,σ}[X] D^σ) =
/// Σ_σ Tr(X^σ K^{pl,σ}[D])`. A closed shell is the one-channel case.
pub(crate) struct FrozenSecondOrderFock {
    /// `F^{(αβ),σ}_frozen` WITHOUT the pair-local kernel image, indexed
    /// `[σ][α][β]`: `−(F^σ_pl ∘ θ_αθ_β) + ACP + T^mag + exchange`, real
    /// symmetric. One entry for a closed shell.
    pub(crate) explicit: Vec<[[Matrix; 3]; 3]>,
    /// `P^σ ∘ θ_α ∘ θ_β` per channel: the densities whose coupled kernel
    /// image `−K^{pl}[·]` completes [`Self::explicit`]. Published as the
    /// ARGUMENT, never applied here.
    pub(crate) kernel_source: Vec<[[Matrix; 3]; 3]>,
    /// Worst relative residual over `(α,β)` of `Tr(F_x·P) = 2E_x` on the
    /// EXCHANGE block — the one block whose `F` and `E` are produced
    /// independently, and therefore the only one of the four whose identity
    /// can fail. See the type documentation for why the other three are not
    /// recorded.
    pub(crate) exchange_homogeneity_residual: f64,
}

/// `Σ_{μν}X_{μν}Y_{νμ}` — the plain matrix trace of a product, without
/// forming it.
pub(crate) fn trace_product(x: &Matrix, y: &Matrix) -> f64 {
    let mut total = 0.0;
    for r in 0..x.nrows() {
        for c in 0..x.ncols() {
            total += x[(r, c)] * y[(c, r)];
        }
    }
    total
}

impl FrozenSecondOrderFock {
    /// The number of spin channels the object was built for.
    pub(crate) fn channels(&self) -> usize {
        self.explicit.len()
    }

    /// `Σ_σ Tr(F^{(B_αB_β),σ}_frozen · D^σ)`, given the coupled pair-local
    /// kernel image `K^{pl,σ}[D]` per channel — the caller supplies the
    /// images because it holds the mutable potential and, on every path that
    /// reaches here, has already built them for another term. One density
    /// and one image for a closed shell.
    ///
    /// # Errors
    /// A channel count that is not the object's.
    pub(crate) fn trace_against(
        &self,
        alpha: usize,
        beta: usize,
        densities: &[&Matrix],
        pair_local_kernel_images: &[&Matrix],
    ) -> Result<f64> {
        let channels = self.channels();
        if densities.len() != channels || pair_local_kernel_images.len() != channels {
            return Err(GxtbError::InvalidInput(format!(
                "F^(BB)_frozen: trace_against was given {} density block(s) and {} kernel \
                 image(s) for {channels} spin channel(s)",
                densities.len(),
                pair_local_kernel_images.len()
            )));
        }
        let mut total = 0.0;
        for channel in 0..channels {
            total += trace_product(&self.explicit[channel][alpha][beta], densities[channel])
                - trace_product(
                    &self.kernel_source[channel][alpha][beta],
                    pair_local_kernel_images[channel],
                );
        }
        Ok(total)
    }
}

/// The densities the magnetic operators are built at, one per spin channel.
pub(crate) enum ReferenceDensities<'a> {
    /// The total density of a closed-shell reference.
    Restricted(&'a Matrix),
    /// The two channel densities of a collinear open shell.
    Unrestricted { alpha: &'a Matrix, beta: &'a Matrix },
}

/// The MAGNETIC PROPERTY GRADIENT of the London Hamiltonian — the right-hand
/// side of the imaginary CPSCF of design §8.2 before its projection onto the
/// occupied–virtual block — as AO objects (theory §22.1, (22.1)).
///
/// Per spin channel `σ` and field axis `α`: `fock[σ][α] = Φ^{σ(α)} +
/// s·K_x^{anti}[A^{S,σ}_α]` (the explicit first-order Fock plus the exchange
/// image of that channel's metric density, `s` the channel's exchange scale),
/// and the shared `sigma[α] = Σ^{(α)} = θ^{(α)} ∘ S`. A consumer forms
/// `[Cᵀ fock C − ε_i Cᵀ sigma C]_{ai}` with its own propagator — which is
/// exactly what [`solve_and_assemble`] negates into its RHS, so the ECD
/// London-orbital transition moment and `χ` differentiate ONE Hamiltonian.
///
/// `propagators` supplies the metric density per channel (`f = 2` restricted,
/// `f = 1` per spin) and must match `reference`'s channel count.
///
/// `include_metric_kernel` selects whether the exchange image of the metric
/// density, `s·K_x^{anti}[A^{S,σ}_α]`, is added. `true` is the CPSCF's own
/// right-hand side (the operator on the left is `D + K̃_anti`); `false` is
/// the property gradient a consumer needs when its OWN operator has no
/// anti-Hermitian kernel — the crate's RPA, whose `A − B` is `Δε`
/// (`response::rpa`; `include_antisym_exchange` is TDA-only). Mixing the two
/// readings breaks gauge covariance by an exchange-sized term (theory §22.1),
/// so the choice is explicit rather than defaulted.
///
/// TEST-ONLY since the London ECD leg it was built for is refused at stage
/// London-orbital ECD (`magnetic::ecd::td_ecd_giao`); the seam and its gates stay
/// executable so the refusal quotes measurements, and it returns to
/// production the day the RPA carries the anti-Hermitian kernel.
#[cfg(test)]
pub(crate) struct MagneticPropertyGradient {
    /// `Σ^{(α)}`, real antisymmetric, shared by the channels.
    pub(crate) sigma: [Matrix; 3],
    /// `Φ^{σ(α)}` (+ `s·K_x^{anti}[A^{S,σ}_α]` when requested), real
    /// antisymmetric, per channel.
    pub(crate) fock: Vec<[Matrix; 3]>,
}

/// Build [`MagneticPropertyGradient`] at the converged reference — no CPSCF
/// solve, only the operator set of [`MagneticOperators`] and (optionally) one
/// exchange kernel application per channel and axis. Test-only, see the type.
///
/// # Errors
///
/// As [`magnetizability`]'s operator construction; a channel-count mismatch
/// between `reference` and `propagators` is [`GxtbError::InvalidInput`].
#[cfg(test)]
pub(crate) fn magnetic_property_gradient(
    state: &GeneratedScfState,
    options: &GeneratedScfOptions,
    model: MagneticModel,
    reference: &ReferenceDensities<'_>,
    propagators: &[&OccVirtResponsePropagator],
    include_metric_kernel: bool,
) -> Result<MagneticPropertyGradient> {
    assert_imaginary_sector_is_exchange_only()?;
    let operators = MagneticOperators::build(state, options, model, reference)?;
    if propagators.len() != operators.phi.len() {
        return Err(GxtbError::InvalidInput(format!(
            "magnetic property gradient: {} propagator(s) for {} channel(s)",
            propagators.len(),
            operators.phi.len()
        )));
    }
    let potential = &state.scc_potential;
    let exchange_scale = reference.exchange_scale();
    let mut fock: Vec<[Matrix; 3]> = Vec::with_capacity(propagators.len());
    for (channel, propagator) in propagators.iter().enumerate() {
        let mut per_axis: [Matrix; 3] =
            std::array::from_fn(|axis| operators.phi[channel][axis].clone());
        if include_metric_kernel {
            for (axis, block) in per_axis.iter_mut().enumerate() {
                let metric_density = propagator.metric_density_response(&operators.sigma[axis])?;
                let metric_kernel =
                    antisym_kernel_or_zero(potential, &operators.shell_charges, &metric_density)?
                        .scaled(exchange_scale);
                block.add_assign(&metric_kernel)?;
            }
        }
        fock.push(per_axis);
    }
    Ok(MagneticPropertyGradient {
        sigma: operators.sigma,
        fock,
    })
}

/// The weight of one channel's direct exchange in that channel's Fock on a
/// collinear open shell: `E_x = 2(E_x[P^α] + E_x[P^β])`, the SAME 2 the
/// finite-`B` UHF Hamiltonian applies (`ReferenceDensities::exchange_scale`).
pub(crate) const OPEN_SHELL_EXCHANGE_SCALE: f64 = 2.0;

impl ReferenceDensities<'_> {
    /// The per-channel densities, in channel order.
    pub(in crate::magnetic) fn channels(&self) -> Vec<&Matrix> {
        match self {
            Self::Restricted(density) => vec![density],
            Self::Unrestricted { alpha, beta } => vec![alpha, beta],
        }
    }

    /// `P = Σ_σ P^σ` — what every spin-free operator is traced against.
    pub(crate) fn total(&self) -> Result<Matrix> {
        match self {
            Self::Restricted(density) => Ok((*density).clone()),
            Self::Unrestricted { alpha, beta } => {
                let mut total = (*alpha).clone();
                total.add_assign(beta)?;
                Ok(total)
            }
        }
    }

    /// The weight of one channel's direct exchange in that channel's Fock:
    /// `1` for the restricted functional `E_x[P]`, `2` for the open-shell
    /// combination `E_x = 2(E_x[P^α] + E_x[P^β])` — the SAME `2` the
    /// finite-`B` UHF Hamiltonian applies (`magnetic::field`'s
    /// `energy_and_focks`, `alpha_fock += 2·F_x[P^α]`), so that the CPSCF
    /// kernel and the frozen second order are derivatives of that
    /// Hamiltonian and not of a restricted one wearing two labels.
    pub(in crate::magnetic) fn exchange_scale(&self) -> f64 {
        match self {
            Self::Restricted(_) => 1.0,
            Self::Unrestricted { .. } => OPEN_SHELL_EXCHANGE_SCALE,
        }
    }
}

impl MagneticOperators {
    /// Build every first- and second-order operator at the converged density.
    pub(crate) fn build(
        state: &GeneratedScfState,
        options: &GeneratedScfOptions,
        model: MagneticModel,
        reference: &ReferenceDensities<'_>,
    ) -> Result<Self> {
        Self::build_impl(state, options, model, reference, false)
    }

    /// [`Self::build`] plus `F^{(αβ)}_frozen` ([`FrozenSecondOrderFock`]) —
    /// the Cotton-Mouton hypermagnetizability path, which needs the `P`-derivative of the frozen second
    /// order and not only its value.
    ///
    /// Built in the SAME four loops as the scalar `frozen`, addend for addend,
    /// so the energy and its derivative cannot drift apart: a term added to
    /// one without the other would not compile.
    ///
    /// # Errors
    /// As [`Self::build`]. A collinear open shell builds the object PER
    /// CHANNEL (see [`FrozenSecondOrderFock`], "Per spin channel"): the
    /// pair-local block's kernel argument is `P^σ ∘ θθ` per channel, its
    /// image the coupled pair-local kernel, and the exchange block runs at
    /// each channel's own density with the open-shell weight — open-shell Cotton-Mouton.
    pub(crate) fn build_with_frozen_fock(
        state: &GeneratedScfState,
        options: &GeneratedScfOptions,
        model: MagneticModel,
        reference: &ReferenceDensities<'_>,
    ) -> Result<Self> {
        Self::build_impl(state, options, model, reference, true)
    }

    fn build_impl(
        state: &GeneratedScfState,
        options: &GeneratedScfOptions,
        model: MagneticModel,
        reference: &ReferenceDensities<'_>,
        want_frozen_fock: bool,
    ) -> Result<Self> {
        let potential = &state.scc_potential;
        let overlap = &potential.overlap;
        let n = overlap.nrows();
        let channels = reference.channels();
        let density = reference.total()?;

        // (0) The pair phase per unit field. `θ` is LINEAR in `B`, so the
        //     production phase table at the unit field IS `θ^{(α)}`; reusing
        //     it means the derivative cannot drift from the Hamiltonian.
        let mut theta: [Matrix; 3] = std::array::from_fn(|_| Matrix::zeros(n, n));
        for axis in 0..3 {
            let mut unit = [0.0; 3];
            unit[axis] = 1.0;
            theta[axis] = LondonPhase::new(potential, unit, LondonPhaseModel::PairMidpoint)?.angle;
        }
        let mut sigma: [Matrix; 3] = std::array::from_fn(|_| Matrix::zeros(n, n));
        for axis in 0..3 {
            for r in 0..n {
                for c in 0..n {
                    sigma[axis][(r, c)] = theta[axis][(r, c)] * overlap[(r, c)];
                }
            }
        }
        let mut second_overlap: [[Matrix; 3]; 3] =
            std::array::from_fn(|_| std::array::from_fn(|_| Matrix::zeros(n, n)));
        for a in 0..3 {
            for b in 0..3 {
                for r in 0..n {
                    for c in 0..n {
                        second_overlap[a][b][(r, c)] =
                            -theta[a][(r, c)] * theta[b][(r, c)] * overlap[(r, c)];
                    }
                }
            }
        }

        // (1) The PAIR-LOCAL leg. Every g-xTB term whose only `B` dependence
        //     is through `P_eff = Re(P ∘ Θ̄)` — H0 (and its anisotropy), the
        //     whole charge stage, AES, D4, repulsion, solvation, the OFX `λ`
        //     response — is covered by ONE object, the real-slot Fock
        //     `F_pl = ∂E/∂P_eff` of `MagneticGeometrySeeds`, because
        //
        //       P_eff^{(α)}|_P = Re(P0 ∘ (−iθ^{(α)})) = 0 ,
        //       P_eff^{(αβ)}|_P = −P0 ∘ θ^{(α)}θ^{(β)} .
        //
        //     The first identity is design §8.1's "q^{(B)} = 0"; the second is
        //     its §8.1(d) counterpart, the Mulliken analogue of diamagnetism
        //     `Σ_s v_s pop_s^{(BB)}` — which is here for EVERY Mulliken
        //     -dependent term at once rather than term by term, and therefore
        //     cannot omit one.
        //
        //     OPEN SHELL (theory §14.1): there are THREE effective densities
        //     — `P_eff` for the charge stage, `P_eff^α` and `P_eff^β` for the
        //     spin-polarization potential — so the chain rule is per channel,
        //     `Σ_σ F^σ_pl ∘ (P_eff^σ)^{(αβ)}` with `F^σ_pl = ∂E/∂P_eff^σ`
        //     (`MagneticSpinSeeds`: the shared pair-local Fock plus that
        //     channel's spin potential). It collapses to the restricted form
        //     when the two channels are equal.
        let mut config = MagneticFieldOptions {
            phase_model: LondonPhaseModel::PairMidpoint,
            model,
            include_zero_field_reference: false,
            ..MagneticFieldOptions::default()
        };
        // The spin-Zeeman block is EXCLUDED from `χ` on purpose: at fixed
        // collinear `(N_α, N_β)` it is `−(g_e μ_B/2)|B|(N_α − N_β)`, a
        // permanent moment linear in `|B|` and not twice differentiable at
        // `B = 0`; the uniform SPIN susceptibility is the occupation response
        // design §9.1 defers. The oracle of gate (iii) switches it off the same
        // way, so `χ` and the oracle differentiate one Hamiltonian.
        config.include_spin_zeeman = false;
        let (pair_local_focks, shell_charges): (Vec<Matrix>, Vec<f64>) = match reference {
            ReferenceDensities::Restricted(density) => {
                let seeds = magnetic_geometry_seeds(
                    state,
                    options,
                    [0.0; 3],
                    &config,
                    &ComplexMatrix::from_real((*density).clone()),
                )?;
                (
                    vec![seeds.pair_local_fock.clone()],
                    seeds.variables.shell_charges.clone(),
                )
            }
            ReferenceDensities::Unrestricted { alpha, beta } => {
                let seeds = magnetic_unrestricted_geometry_seeds(
                    state,
                    options,
                    [0.0; 3],
                    &config,
                    &ComplexMatrix::from_real((*alpha).clone()),
                    &ComplexMatrix::from_real((*beta).clone()),
                )?;
                let spin = seeds.spin.as_ref().ok_or_else(|| {
                    GxtbError::InvalidInput(
                        "chi: the open-shell finite-B evaluation recorded no per-channel seeds; \
                         the unrestricted builder always records them, so reaching here means \
                         the restricted builder answered an open-shell request"
                            .to_string(),
                    )
                })?;
                if spin.zeeman_shift.is_some() {
                    return Err(GxtbError::InvalidInput(
                        "chi: the open-shell seeds carry a spin-Zeeman shift although the block \
                         was switched off; the per-channel Focks would then differentiate a \
                         Hamiltonian with a |B| kink at B = 0"
                            .to_string(),
                    ));
                }
                (
                    vec![
                        spin.alpha_pair_local_fock.clone(),
                        spin.beta_pair_local_fock.clone(),
                    ],
                    seeds.variables.shell_charges.clone(),
                )
            }
        };

        let mut phi: Vec<[Matrix; 3]> = channels
            .iter()
            .map(|_| std::array::from_fn(|_| Matrix::zeros(n, n)))
            .collect();
        let mut frozen = [[0.0_f64; 3]; 3];
        // The four blocks below accumulate the frozen ENERGY and, when asked,
        // its `P`-derivative side by side. `pair_local_*` are kept apart
        // because that block is the one whose identity needs `K_pl[P]`, which
        // this constructor cannot build.
        let zeros = || -> [[Matrix; 3]; 3] {
            std::array::from_fn(|_| std::array::from_fn(|_| Matrix::zeros(n, n)))
        };
        // One block per channel (open-shell Cotton-Mouton): the pair-local and exchange halves
        // are the channel's own, the spin-free ACP and `T^mag` halves are
        // added to every channel identically.
        let per_channel =
            || -> Vec<[[Matrix; 3]; 3]> { channels.iter().map(|_| zeros()).collect() };
        let mut explicit_fock = want_frozen_fock.then(per_channel);
        let mut kernel_source = want_frozen_fock.then(per_channel);
        let mut exchange_homogeneity = 0.0_f64;
        for (channel, (pair_local_fock, channel_density)) in
            pair_local_focks.iter().zip(channels.iter()).enumerate()
        {
            for axis in 0..3 {
                for r in 0..n {
                    for c in 0..n {
                        phi[channel][axis][(r, c)] = theta[axis][(r, c)] * pair_local_fock[(r, c)];
                    }
                }
            }
            for a in 0..3 {
                for b in 0..3 {
                    let mut acc = 0.0;
                    for r in 0..n {
                        for c in 0..n {
                            acc -= pair_local_fock[(r, c)]
                                * channel_density[(r, c)]
                                * theta[a][(r, c)]
                                * theta[b][(r, c)];
                        }
                    }
                    frozen[a][b] += acc;
                    // `∂/∂P` of the line above: the EXPLICIT `P` gives
                    // `−F_pl ∘ θ_αθ_β`, the `P` inside `F_pl(P)` gives
                    // `−K_pl[P ∘ θ_αθ_β]` by the symmetry of `∂²E/∂P∂P`.
                    // Only the second one's ARGUMENT is recorded here.
                    if let (Some(explicit), Some(source)) =
                        (explicit_fock.as_mut(), kernel_source.as_mut())
                    {
                        for r in 0..n {
                            for c in 0..n {
                                let phase = theta[a][(r, c)] * theta[b][(r, c)];
                                explicit[channel][a][b][(r, c)] -= pair_local_fock[(r, c)] * phase;
                                source[channel][a][b][(r, c)] += channel_density[(r, c)] * phase;
                            }
                        }
                    }
                }
            }
        }

        // (2) The ACP projector, whose phase is the THREE-centre
        //     `Θ_{μP} Θ_{Pν}` (design §8.1) and therefore does NOT collapse to
        //     the pair phase:
        //
        //       H^ACP_μν(B) = Σ_P w_P e^{i(θ_{Pν} − θ_{Pμ})} V_{Pμ} V_{Pν} .
        if let Some(rows) = potential.acp_projector_overlap.as_ref() {
            let owners =
                crate::magnetic::field::acp_projector_row_owners(potential, options, rows.nrows())?;
            let weights = potential.acp_projector_weights.clone();
            let scale = 1.0 / (2.0 * SPEED_OF_LIGHT_AU);
            // `ψ^{(α)}_{Pμ} = (1/2c)(R_P × R_μ)_α`, one row per projector.
            let ao_center =
                LondonPhase::new(potential, [0.0; 3], LondonPhaseModel::PairMidpoint)?.ao_center;
            let mut psi: [Matrix; 3] =
                std::array::from_fn(|_| Matrix::zeros(rows.nrows(), rows.ncols()));
            for (projector, (_, center)) in owners.iter().enumerate() {
                for mu in 0..rows.ncols() {
                    let ao = ao_center[mu];
                    let cross = [
                        center[1] * ao[2] - center[2] * ao[1],
                        center[2] * ao[0] - center[0] * ao[2],
                        center[0] * ao[1] - center[1] * ao[0],
                    ];
                    for axis in 0..3 {
                        psi[axis][(projector, mu)] = scale * cross[axis];
                    }
                }
            }
            for projector in 0..rows.nrows() {
                let weight = weights.as_ref().map(|w| w[projector]).unwrap_or(1.0);
                if weight == 0.0 {
                    continue;
                }
                for mu in 0..n {
                    let left = rows[(projector, mu)];
                    if left == 0.0 {
                        continue;
                    }
                    for nu in 0..n {
                        let product = weight * left * rows[(projector, nu)];
                        let mut gradient = [0.0_f64; 3];
                        for axis in 0..3 {
                            gradient[axis] =
                                psi[axis][(projector, nu)] - psi[axis][(projector, mu)];
                        }
                        // A spin-free one-electron operator: the SAME
                        // first-order block in every channel's Fock, and its
                        // frozen second order traced against the TOTAL
                        // density.
                        for channel_phi in phi.iter_mut() {
                            for axis in 0..3 {
                                channel_phi[axis][(mu, nu)] += gradient[axis] * product;
                            }
                        }
                        for a in 0..3 {
                            for b in 0..3 {
                                frozen[a][b] -=
                                    density[(mu, nu)] * gradient[a] * gradient[b] * product;
                                // LINEAR in the density, so `∂/∂P` is the
                                // same accumulation with `P` removed. No
                                // identity is recorded for this block: one
                                // built from `E = Σ F·P` by deleting the `P`
                                // satisfies `Tr(F·P) = E` by construction,
                                // and a gate that cannot fail is not one.
                                if let Some(explicit) = explicit_fock.as_mut() {
                                    for block in explicit.iter_mut() {
                                        block[a][b][(mu, nu)] -=
                                            gradient[a] * gradient[b] * product;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        // (3) The DECLARED MODEL EXTENSION `T^mag(B) = Θ ∘ (t⁽¹⁾ + t⁽²⁾)`.
        //     `t⁽¹⁾ = −i(1/2c) B·M` is linear and `t⁽²⁾` (Langevin) quadratic,
        //     so the first derivative is `t⁽¹⁾` alone and the second order is
        //     the Langevin block PLUS the `Θ × t⁽¹⁾` cross term design §8.1
        //     names ("the phase × L cross term") — the term that makes the
        //     extension N1-covariant rather than merely present. Spin-free,
        //     so it enters every channel identically and is traced against
        //     the total density (`magnetic::field`'s `energy_and_focks`,
        //     step (6): "an ORBITAL operator").
        if model == MagneticModel::LondonPhasePlusTmag {
            let angular = angular_momentum_matrices(potential, MomentOrigin::PairMidpoint)?;
            let seconds = pair_midpoint_second_moments(potential)?;
            let scale = 1.0 / (2.0 * SPEED_OF_LIGHT_AU);
            let langevin = 1.0 / (4.0 * SPEED_OF_LIGHT_AU * SPEED_OF_LIGHT_AU);
            for channel_phi in phi.iter_mut() {
                for axis in 0..3 {
                    channel_phi[axis].add_scaled_assign(&angular[axis], -scale)?;
                }
            }
            for a in 0..3 {
                for b in 0..3 {
                    let mut acc = 0.0;
                    for r in 0..n {
                        for c in 0..n {
                            // The Θ × t⁽¹⁾ cross term, symmetrized in (α, β).
                            let cross = scale
                                * (theta[a][(r, c)] * angular[b][(r, c)]
                                    + theta[b][(r, c)] * angular[a][(r, c)]);
                            // ∂²/∂B_a∂B_b of (1/8c²)[|B|²⟨r'·r'⟩ − (B·r')²].
                            let mut diamagnetic = -seconds[a][b][(r, c)];
                            if a == b {
                                for k in 0..3 {
                                    diamagnetic += seconds[k][k][(r, c)];
                                }
                            }
                            acc += density[(r, c)] * (cross + langevin * diamagnetic);
                            // LINEAR in the density, as the ACP block is.
                            if let Some(explicit) = explicit_fock.as_mut() {
                                for block in explicit.iter_mut() {
                                    block[a][b][(r, c)] += cross + langevin * diamagnetic;
                                }
                            }
                        }
                    }
                    frozen[a][b] += acc;
                }
            }
        }

        // (4) The UNIFIED EXCHANGE, whose `B` dependence is the phased metric
        //     in all four `S` slots (theory §15.8). `E_x` is homogeneous
        //     QUADRATIC in `S`, so both orders come from the exact
        //     polarization identity of `ExchangeSlots` — production's own
        //     exchange, evaluated at shifted metrics, never a second
        //     implementation of it.
        //
        //     OPEN SHELL: `E_x = 2(E_x[P^α] + E_x[P^β])` — each channel's
        //     slot map at ITS OWN density, weighted by the channel's exchange
        //     scale (`ReferenceDensities::exchange_scale`), with the OFX `λ`
        //     frozen at the TOTAL shell charges. The `λ` response
        //     `2(vsh^α + vsh^β)` is a shared PAIR-LOCAL potential and is
        //     therefore already inside `F^σ_pl` of step (1); it couples the
        //     channels only through `q(P_eff)`, whose first-order response
        //     to `iA` is zero — so the two channels' first-order exchange
        //     operators are independent (`magnetic::field`'s
        //     `energy_and_focks`, step (3), is the Hamiltonian this is the
        //     derivative of).
        let exchange_scale = reference.exchange_scale();
        let metric = ComplexMatrix::from_real(overlap.clone());
        let mut imaginary_metric: Vec<ComplexMatrix> = Vec::with_capacity(3);
        for axis in 0..3 {
            let mut block = ComplexMatrix::zeros(n, n);
            block.im = sigma[axis].clone();
            imaginary_metric.push(block);
        }
        for (channel, channel_density) in channels.iter().enumerate() {
            let Some(inputs) = potential.unified_exchange_kernel_inputs(&shell_charges) else {
                break;
            };
            let complex_density = ComplexMatrix::from_real((*channel_density).clone());
            let slots = ExchangeSlots {
                density: &complex_density,
                inputs,
                ao_shell: &potential.ao_shell,
            };
            for axis in 0..3 {
                let derivative = slots.fock_derivative(&metric, &imaginary_metric[axis])?;
                // `F_x^{(α)} = iΦ_x^{(α)}` with `Φ_x` REAL: the real channel
                // must vanish identically (theory §15.8 (15.52), and the
                // parity argument `F_x(S, P̄) = conj F_x(S, P)` at real `P`).
                // Asserted rather than discarded.
                let real_leak = derivative.re.max_abs();
                let scale = derivative.im.max_abs().max(1.0e-300);
                if !(real_leak <= 1.0e-10 * scale.max(1.0)) {
                    return Err(GxtbError::InvalidInput(format!(
                        "the exchange metric-slot derivative has a REAL channel of {real_leak:e} \
                         against an imaginary channel of {scale:e}; the first-order exchange Fock \
                         of the imaginary sector must be i times a real matrix (theory 15.8), so \
                         either the phased metric is not purely imaginary or the exchange chain \
                         is not the one this derivation assumes"
                    )));
                }
                phi[channel][axis].add_scaled_assign(&derivative.im, exchange_scale)?;
            }
            for a in 0..3 {
                for b in 0..3 {
                    // 2𝔅(S^{(α)}, S^{(β)}) + 2𝔅(S, S^{(αβ)}).
                    let mixed =
                        slots.energy_bilinear(&imaginary_metric[a], &imaginary_metric[b])?;
                    let mut second = ComplexMatrix::zeros(n, n);
                    second.re = second_overlap[a][b].clone();
                    let pulay = slots.energy_bilinear(&metric, &second)?;
                    frozen[a][b] += exchange_scale * (mixed + pulay);

                    // `∂/∂P` of the two lines above. `eval` returns `(E_x,
                    // F_x)` from ONE chain with `F_x = ∂E_x/∂P`, so the
                    // operator counterpart of `energy_bilinear` is the SAME
                    // two-point slot map reading its Fock component instead of
                    // its energy — which is exactly `fock_derivative`. Nothing
                    // is differentiated a second way here, and in particular
                    // production's exchange is not re-implemented, which is
                    // the one thing the magnetic track does nowhere.
                    if let Some(explicit) = explicit_fock.as_mut() {
                        let mixed_fock =
                            slots.fock_derivative(&imaginary_metric[a], &imaginary_metric[b])?;
                        let pulay_fock = slots.fock_derivative(&metric, &second)?;
                        // Both blocks must be REAL. `2𝔅(Σ_α, Σ_β)` pairs two
                        // imaginary metrics and `2𝔅(S, S^{(αβ)})` two real
                        // ones, so an imaginary channel here would mean the
                        // second order has picked up a phase the energy did
                        // not — asserted, never discarded, exactly as the
                        // first-order block above asserts its real channel.
                        for (label, block) in
                            [("2B(Sa,Sb)", &mixed_fock), ("2B(S,Sab)", &pulay_fock)]
                        {
                            let leak = block.im.max_abs();
                            let scale = block.re.max_abs().max(1.0);
                            if !(leak <= 1.0e-10 * scale) {
                                return Err(GxtbError::InvalidInput(format!(
                                    "the frozen second-order exchange Fock block {label} has an \
                                     IMAGINARY channel of {leak:e} against a real channel of \
                                     {:e}; F^(BB)_frozen is a real symmetric operator (theory \
                                     21.4), so either a metric slot is not the one this \
                                     derivation assumes or the pairing has picked up a phase",
                                    block.re.max_abs()
                                )));
                            }
                        }
                        for r in 0..n {
                            for c in 0..n {
                                explicit[channel][a][b][(r, c)] += exchange_scale
                                    * (mixed_fock.re[(r, c)] + pulay_fock.re[(r, c)]);
                            }
                        }
                        // `E_x` is homogeneous QUADRATIC in `P`, so
                        // `Tr(F_x·P) = 2E_x` on each block. This is the ONE
                        // identity of the four that can fail (see
                        // `FrozenSecondOrderFock`), because `F_x` and `E_x`
                        // come back from the same production chain rather
                        // than one being built from the other.
                        let energy = mixed + pulay;
                        let traced = trace_product(&mixed_fock.re, channel_density)
                            + trace_product(&pulay_fock.re, channel_density);
                        let residual = (traced - 2.0 * energy).abs()
                            / (2.0 * energy).abs().max(traced.abs()).max(1.0e-300);
                        exchange_homogeneity = exchange_homogeneity.max(residual);
                    }
                }
            }
        }

        // `explicit_fock` and `kernel_source` are `Some` together or `None`
        // together — both are `want_frozen_fock.then(zeros)` — so the pair is
        // destructured in one place rather than unwrapped twice.
        //
        // `#[cfg(test)]` for the same reason [`MagneticPropertyGradient`]
        // carries it: the object is complete and gated, but its PRODUCTION
        // consumer — the third derivative `E^(B_αB_βF_γ) = −∂χ/∂F`, whose
        // oracle is the first `F`-difference of the analytic `χ` — is the next
        // increment of the Cotton-Mouton hypermagnetizability. Until that lands, `-D warnings` is right that
        // nothing in a release build reads it, and the honest answer is to
        // gate it rather than to silence the warning with an `#[allow]`. The
        // `cfg` comes off in the same commit as the consumer.
        let frozen_fock = match (explicit_fock, kernel_source) {
            (Some(explicit), Some(kernel_source)) => Some(FrozenSecondOrderFock {
                explicit,
                kernel_source,
                exchange_homogeneity_residual: exchange_homogeneity,
            }),
            (None, None) => None,
            // Unreachable by construction; stated rather than silently
            // collapsed to `None`, because a `None` here would be a frozen
            // Fock the caller ASKED for and did not get.
            _ => {
                return Err(GxtbError::InvalidInput(
                    "F^(BB)_frozen: the explicit block and the kernel argument were built \
                     inconsistently; they are enabled by one flag and cannot differ"
                        .to_string(),
                ));
            }
        };

        Ok(Self {
            theta,
            sigma,
            second_overlap,
            phi,
            frozen,
            frozen_fock,
            shell_charges,
        })
    }
}

/// The Mulliken shell charges the imaginary sector's exchange inputs are
/// rebuilt at, WITHOUT building the field operators — for a perturbation of
/// the sector that is not the uniform field (the PSO nuclear moments).
///
/// It is the same `magnetic_geometry_seeds` evaluation at `B = 0`
/// [`MagneticOperators::build`] reads its `shell_charges` from, with the same
/// controls, so a PSO solve and a `B` solve on one state run the identical
/// kernel.
pub(crate) fn imaginary_sector_shell_charges(
    state: &GeneratedScfState,
    options: &GeneratedScfOptions,
    density: &Matrix,
) -> Result<Vec<f64>> {
    let mut config = MagneticFieldOptions {
        phase_model: LondonPhaseModel::PairMidpoint,
        model: MagneticModel::LondonPhasePlusTmag,
        include_zero_field_reference: false,
        ..MagneticFieldOptions::default()
    };
    config.include_spin_zeeman = false;
    let seeds = if let Some(scf) = &state.unrestricted_scf {
        magnetic_unrestricted_geometry_seeds(
            state,
            options,
            [0.0; 3],
            &config,
            &ComplexMatrix::from_real(scf.alpha_density.clone()),
            &ComplexMatrix::from_real(scf.beta_density.clone()),
        )?
    } else {
        magnetic_geometry_seeds(
            state,
            options,
            [0.0; 3],
            &config,
            &ComplexMatrix::from_real(density.clone()),
        )?
    };
    Ok(seeds.variables.shell_charges)
}

/// design §2.1 as an EXECUTED assertion: the imaginary sector's only
/// surviving kernel is the direct exchange, read off the term registry rather
/// than off a hand-written list.
///
/// Called on every `χ` assembly, so a term added to the registry with a new
/// `p_dependence` classification stops the magnetizability instead of
/// silently leaking (or silently missing) a kernel channel.
pub(crate) fn assert_imaginary_sector_is_exchange_only() -> Result<()> {
    use crate::integrals::registry::{PDependence, term_registry};
    let silent = crate::response::perturbation::antihermitian_silent_terms();
    let mut surviving = 0usize;
    for term in term_registry() {
        let should_be_silent = matches!(
            term.p_dependence,
            PDependence::SymmetricDualPopulation | PDependence::SpinPopulation | PDependence::None
        );
        if silent.contains(&term.id) != should_be_silent {
            return Err(GxtbError::InvalidInput(format!(
                "chi: term {:?} is classified {:?} in the registry but its membership of the \
                 anti-Hermitian SILENT set disagrees. design §2.1 makes that set a registry \
                 property, and the imaginary CPSCF kernel is built on it",
                term.id, term.p_dependence
            )));
        }
        if !should_be_silent {
            if !matches!(term.p_dependence, PDependence::DensityBilinear) {
                return Err(GxtbError::InvalidInput(format!(
                    "chi: term {:?} survives the anti-Hermitian projection with p_dependence \
                     {:?}, but only DensityBilinear (the direct exchange) may — the imaginary \
                     CPSCF has no kernel channel for it",
                    term.id, term.p_dependence
                )));
            }
            surviving += 1;
        }
    }
    if surviving == 0 {
        return Err(GxtbError::InvalidInput(
            "chi: no registry term survives the anti-Hermitian projection, so the imaginary \
             CPSCF would have an identically zero kernel; design §8.1/8.2 adopt a non-zero one"
                .to_string(),
        ));
    }
    Ok(())
}

/// One solved perturbation of the anti-Hermitian (imaginary) sector of a
/// converged RESTRICTED state, with `U = iŨ`, `δP = iA` and
/// `F^{(1)} = iΦ_tot` all REAL once the `i` is factored out.
pub(crate) struct ImaginaryResponse {
    /// The full MO amplitude `Ũ` (`norb × norb`): the solved occupied→virtual
    /// block, plus the occupied–occupied metric gauge `Ũ_ij = −½Σ̃_ij` when the
    /// perturbation moves the metric (zero otherwise).
    pub(crate) amplitude: Matrix,
    /// `A`, the first-order density in the AO basis — real ANTISYMMETRIC.
    pub(crate) density: Matrix,
    /// `Φ` in the MO basis.
    pub(crate) phi_mo: Matrix,
    /// `Σ` in the MO basis, `None` for a perturbation with no metric response.
    pub(crate) sigma_mo: Option<Matrix>,
    /// The TOTAL first-order Fock `Φ + K_anti[A]` in the MO basis.
    pub(crate) total_fock_mo: Matrix,
    /// Whether the CPSCF converged.
    pub(crate) converged: bool,
    /// Final relative residual.
    pub(crate) residual: f64,
    /// Iterations run.
    pub(crate) iterations: usize,
    /// Solver warnings, verbatim.
    pub(crate) warnings: Vec<String>,
}

/// The bare occupied→virtual outcome of [`ImaginarySector::solve_ov_rhs`] —
/// everything the caller needs to finish a response it assembled itself.
pub(crate) struct ImaginaryOvSolution {
    /// The solved `Ũ_vo` block in the `norb × norb` MO layout.
    pub(crate) ov: Matrix,
    /// Whether the CPSCF converged.
    pub(crate) converged: bool,
    /// Final relative residual.
    pub(crate) residual: f64,
    /// Iterations run.
    pub(crate) iterations: usize,
    /// Solver warnings, verbatim.
    pub(crate) warnings: Vec<String>,
}

/// The anti-Hermitian response sector of a converged RESTRICTED state: ONE
/// propagator, ONE response system and ONE exchange-input set, shared by every
/// imaginary perturbation — the uniform field `B` (χ, σ), and the nuclear
/// moments of the PSO family (σ's interchange route, the PSO channel of
/// `J_NN'`).
///
/// Every perturbation of this sector is described by a real ANTISYMMETRIC
/// explicit Fock `Φ` (`F^{(1)}|_P = iΦ`) and, when it moves the metric, a real
/// antisymmetric `Σ` (`S^{(1)} = iΣ`). The solve is the one
/// [`magnetizability`] documents, done in one place so that the shielding and
/// the couplings cannot drift from the χ the finite-`B` oracle arbitrated.
pub(crate) struct ImaginarySector<'a> {
    potential: &'a GeneratedSccPotential,
    /// The propagator of the converged Fock in the production metric.
    pub(crate) propagator: OccVirtResponsePropagator,
    system: ResponseSystem<f64>,
    shell_charges: Vec<f64>,
    config: ResponseSolverConfig,
}

impl<'a> ImaginarySector<'a> {
    /// Set the sector up on `state`, with the exchange inputs rebuilt at
    /// `shell_charges` (take them from the SAME Hamiltonian evaluation the
    /// explicit operators came from).
    ///
    /// # Errors
    ///
    /// [`GxtbError::InvalidInput`] for a state without a converged
    /// Fock/electron count, or a singly occupied orbital on the restricted
    /// path. A collinear open shell has its own spin-resolved metric.
    pub(crate) fn new(
        state: &'a GeneratedScfState,
        shell_charges: Vec<f64>,
        config: ResponseSolverConfig,
    ) -> Result<Self> {
        let potential = &state.scc_potential;
        let fock = state.electronic_state.fock.as_ref().ok_or_else(|| {
            GxtbError::InvalidInput(
                "the imaginary response sector needs the converged Fock".to_string(),
            )
        })?;
        let electrons = state.electronic_state.electron_count.ok_or_else(|| {
            GxtbError::InvalidInput(
                "the imaginary response sector needs the state electron count".to_string(),
            )
        })?;
        if !electrons.is_multiple_of(2) {
            return Err(GxtbError::InvalidInput(format!(
                "restricted magnetic response needs doubly occupied orbitals; the reference \
                 electron count is {electrons}. Use an open-shell spin multiplicity with the \
                 appropriate number of unpaired electrons"
            )));
        }
        let propagator = OccVirtResponsePropagator::from_converged_restricted(
            fock,
            &potential.overlap,
            electrons,
        )?;
        let mut system = ResponseSystem::molecular_restricted(&propagator)?;
        system.parity = OperatorParity::AntiHermitian;
        Ok(Self {
            potential,
            propagator,
            system,
            shell_charges,
            config,
        })
    }

    /// `K_anti[A]` of this sector (the Hamiltonian's own imaginary-sector
    /// exchange, zero when the model has no unified exchange).
    pub(crate) fn kernel(&self, a: &Matrix) -> Result<Matrix> {
        antisym_kernel_or_zero(self.potential, &self.shell_charges, a)
    }

    /// The sector's propagator, so a caller that builds its own right-hand
    /// side transforms with the SAME orbitals the solve inverts against.
    pub(crate) fn propagator(&self) -> &OccVirtResponsePropagator {
        &self.propagator
    }

    /// `K_pl`-free access to the sector's own anti-Hermitian exchange kernel
    /// at a CHOSEN shell-charge set — the one probe theory §33.2 asks for
    /// before the `λ`-chain terms are built rather than measured.
    pub(crate) fn kernel_at_charges(&self, charges: &[f64], a: &Matrix) -> Result<Matrix> {
        antisym_kernel_or_zero(self.potential, charges, a)
    }

    /// The shell charges this sector's exchange inputs were built at.
    pub(crate) fn shell_charges(&self) -> &[f64] {
        &self.shell_charges
    }

    /// Solve `(D + K̃_anti) Ũ_vo = rhs_vo` for a right-hand side the CALLER
    /// assembled — the seam the mixed magnetic × field pair of theory §33.3
    /// needs, where the right-hand side is the `F`-derivative of this
    /// sector's own `(Φ, Σ)` equation and cannot be written as a `(Φ, Σ)`
    /// pair (the Cotton-Mouton mixed pair).
    ///
    /// The operator on the left is UNCHANGED — that is the whole point: a
    /// mixed anti-Hermitian × Hermitian second-order pair is solved against
    /// the anti-Hermitian sector's operator, not against the Hermitian one
    /// `response::second_order` uses for `U^{(FF)}`.
    ///
    /// # Errors
    /// Whatever the solver refuses, and a right-hand side of the wrong shape.
    pub(crate) fn solve_ov_rhs(&self, rhs: &Matrix, label: &str) -> Result<ImaginaryOvSolution> {
        let norb = self.propagator.num_orbitals();
        if rhs.nrows() != norb || rhs.ncols() != norb {
            return Err(GxtbError::DimensionMismatch {
                context: format!("{label}: mixed-pair right-hand side"),
                expected: format!("{norb}x{norb}"),
                actual: format!("{}x{}", rhs.nrows(), rhs.ncols()),
            });
        }
        let amp_rhs = Amplitude::from_ov_matrices(&self.system, &[rhs])?;
        let mut kernel = |dp: &Density<f64>| -> Result<Density<f64>> {
            Ok(Density::restricted(self.kernel(dp.single()?)?))
        };
        let solution = solve(&self.system, &mut kernel, &amp_rhs, label, &self.config)?;
        let ov = solution
            .amplitudes
            .to_ov_matrices(&self.system)?
            .into_iter()
            .next()
            .ok_or_else(|| {
                GxtbError::InvalidInput(format!("{label}: the solve returned no spin block"))
            })?;
        Ok(ImaginaryOvSolution {
            ov,
            converged: solution.converged,
            residual: solution.residual,
            iterations: solution.iterations,
            warnings: solution.warnings,
        })
    }

    /// Solve one perturbation `(Φ, Σ)`.
    ///
    /// The right-hand side is `Φ_ai + K_anti[A^S]_ai − ε_i Σ_ai` with `A^S` the
    /// closed-form metric density of `Σ`, the CPSCF runs with the projected
    /// exchange kernel, and `A` is the occupied→virtual image plus `A^S`
    /// (module docs of [`magnetizability`] for the derivation).
    pub(crate) fn solve(
        &self,
        phi: &Matrix,
        sigma: Option<&Matrix>,
        label: &str,
    ) -> Result<ImaginaryResponse> {
        let propagator = &self.propagator;
        let norb = propagator.num_orbitals();
        let occupied = propagator.occupied_indices();
        let virtuals = propagator.virtual_indices();
        let coefficients = &propagator.orbital_coefficients;

        let phi_mo = propagator.fock_to_mo(phi)?;
        // The metric pieces: the closed-form metric density, its kernel image,
        // and `Σ` in the MO basis — all absent for a moment perturbation.
        let metric = match sigma {
            Some(sigma) => {
                let sigma_mo = propagator.fock_to_mo(sigma)?;
                let metric_density = propagator.metric_density_response(sigma)?;
                let metric_kernel = self.kernel(&metric_density)?;
                let metric_kernel_mo = propagator.fock_to_mo(&metric_kernel)?;
                Some((sigma_mo, metric_density, metric_kernel_mo))
            }
            None => None,
        };
        let mut rhs = Matrix::zeros(norb, norb);
        for &i in &occupied {
            let eps_i = propagator.orbital_energies[i];
            for &a in &virtuals {
                rhs[(a, i)] = match &metric {
                    Some((sigma_mo, _, metric_kernel_mo)) => {
                        phi_mo[(a, i)] + metric_kernel_mo[(a, i)] - eps_i * sigma_mo[(a, i)]
                    }
                    None => phi_mo[(a, i)],
                };
            }
        }
        let negated = rhs.scaled(-1.0);
        let amp_rhs = Amplitude::from_ov_matrices(&self.system, &[&negated])?;
        let mut kernel = |dp: &Density<f64>| -> Result<Density<f64>> {
            Ok(Density::restricted(self.kernel(dp.single()?)?))
        };
        let solution = solve(&self.system, &mut kernel, &amp_rhs, label, &self.config)?;
        let ov = solution.amplitudes.to_ov_matrices(&self.system)?;
        let ov = ov.into_iter().next().ok_or_else(|| {
            GxtbError::InvalidInput(format!(
                "{label}: the restricted imaginary solve returned no spin block"
            ))
        })?;

        // The full MO amplitude: the solved occupied→virtual block, and the
        // occ–occ metric gauge `Ũ_ij = −½Σ̃_ij`.
        let mut u = Matrix::zeros(norb, norb);
        for &i in &occupied {
            for &a in &virtuals {
                u[(a, i)] = ov[(a, i)];
            }
            if let Some((sigma_mo, _, _)) = &metric {
                for &j in &occupied {
                    u[(j, i)] = -0.5 * sigma_mo[(j, i)];
                }
            }
        }

        // `A` = the occupied→virtual image plus the metric density.
        let image = {
            let mut mo = Matrix::zeros(norb, norb);
            for &i in &occupied {
                let f_i = propagator.occupations[i];
                for &a in &virtuals {
                    mo[(a, i)] = f_i * u[(a, i)];
                    mo[(i, a)] = -f_i * u[(a, i)];
                }
            }
            coefficients.mul(&mo)?.mul(&coefficients.transpose())?
        };
        let (sigma_mo, density) = match metric {
            Some((sigma_mo, mut metric_density, _)) => {
                metric_density.add_assign(&image)?;
                (Some(sigma_mo), metric_density)
            }
            None => (None, image),
        };
        let mut total = phi.clone();
        total.add_assign(&self.kernel(&density)?)?;
        let total_fock_mo = propagator.fock_to_mo(&total)?;
        Ok(ImaginaryResponse {
            amplitude: u,
            density,
            phi_mo,
            sigma_mo,
            total_fock_mo,
            converged: solution.converged,
            residual: solution.residual,
            iterations: solution.iterations,
            warnings: solution.warnings,
        })
    }
}

/// The anti-Hermitian exchange kernel of ONE spin channel, as the mixed
/// magnetic × field pair and the exchange charge chains see it: `K_anti[A]`
/// at the sector's shell charges, the same at a chosen charge set, and those
/// charges. Implemented by [`ImaginarySector`] (a closed shell, weight 1)
/// and [`UnrestrictedImaginarySector`] (per channel, weight 2 — the
/// open-shell combination `E_x = 2(E_x[P^α] + E_x[P^β])`, the SAME 2 the
/// finite-`B` UHF Hamiltonian applies), so one mixed-pair construction
/// serves both references.
pub(crate) trait AntiHermitianKernel {
    /// `K_anti[A]` of this sector, with the channel's exchange weight.
    fn kernel(&self, a: &Matrix) -> Result<Matrix>;
    /// The same kernel with the exchange inputs rebuilt at `charges`.
    fn kernel_at_charges(&self, charges: &[f64], a: &Matrix) -> Result<Matrix>;
    /// The shell charges the sector's exchange inputs were built at.
    fn shell_charges(&self) -> &[f64];
}

impl AntiHermitianKernel for ImaginarySector<'_> {
    fn kernel(&self, a: &Matrix) -> Result<Matrix> {
        ImaginarySector::kernel(self, a)
    }
    fn kernel_at_charges(&self, charges: &[f64], a: &Matrix) -> Result<Matrix> {
        ImaginarySector::kernel_at_charges(self, charges, a)
    }
    fn shell_charges(&self) -> &[f64] {
        ImaginarySector::shell_charges(self)
    }
}

/// The two occupied→virtual blocks of one [`UnrestrictedImaginarySector::solve_ov_rhs`].
pub(crate) struct ImaginaryOvSolutionPair {
    /// The solved `Ũ^σ_vo` blocks in the `norb × norb` MO layout, `[α, β]`.
    pub(crate) ov: [Matrix; 2],
    /// Whether the CPSCF converged.
    pub(crate) converged: bool,
    /// Final relative residual.
    pub(crate) residual: f64,
    /// Iterations run.
    pub(crate) iterations: usize,
    /// Solver warnings, verbatim.
    pub(crate) warnings: Vec<String>,
}

/// The anti-Hermitian response sector of a converged COLLINEAR OPEN-SHELL
/// state (open-shell Cotton-Mouton): the two per-spin propagators of the UCPHF system, ONE
/// two-block response system with [`OperatorParity::AntiHermitian`], and the
/// exchange inputs at one shell-charge set.
///
/// The channels DECOUPLE in this sector — the charge, spin and OFX-`λ`
/// kernels are first-order silent on an antisymmetric density and the direct
/// exchange acts within a channel (`magnetizability_unrestricted_channels`)
/// — so the two blocks are solved together only so that one solve serves
/// both; each block is exactly the per-channel solve `solve_and_assemble`
/// runs for `χ`, with the per-channel exchange weight 2
/// ([`ReferenceDensities::exchange_scale`]).
pub(crate) struct UnrestrictedImaginarySector<'a> {
    potential: &'a GeneratedSccPotential,
    ucphf: &'a UcphfSystem,
    system: ResponseSystem<f64>,
    shell_charges: Vec<f64>,
    config: ResponseSolverConfig,
    exchange_scale: f64,
}

impl<'a> UnrestrictedImaginarySector<'a> {
    /// Set the sector up on `state` over the UCPHF propagators `ucphf` (the
    /// ones the field legs were solved on, so both sectors transform with
    /// ONE orbital set per channel), with the exchange inputs rebuilt at
    /// `shell_charges` (take them from the same Hamiltonian evaluation the
    /// explicit operators came from).
    ///
    /// # Errors
    /// Whatever the two-block response system refuses.
    pub(crate) fn new(
        state: &'a GeneratedScfState,
        ucphf: &'a UcphfSystem,
        shell_charges: Vec<f64>,
        config: ResponseSolverConfig,
    ) -> Result<Self> {
        let mut system = ResponseSystem::molecular_unrestricted(ucphf)?;
        system.parity = OperatorParity::AntiHermitian;
        Ok(Self {
            potential: &state.scc_potential,
            ucphf,
            system,
            shell_charges,
            config,
            exchange_scale: OPEN_SHELL_EXCHANGE_SCALE,
        })
    }

    /// The channel's propagator (`0` = α, `1` = β).
    pub(crate) fn propagator(&self, channel: usize) -> &OccVirtResponsePropagator {
        if channel == 0 {
            &self.ucphf.alpha
        } else {
            &self.ucphf.beta
        }
    }

    /// The weight of one channel's direct exchange in that channel's Fock.
    pub(crate) fn exchange_scale(&self) -> f64 {
        self.exchange_scale
    }

    /// Solve `(D^σ + K̃^σ_anti) Ũ^σ_vo = rhs^σ_vo` for two right-hand sides the
    /// CALLER assembled, one per channel, against the sector's own operator —
    /// the seam the per-channel mixed pairs of theory §33.5 need.
    ///
    /// # Errors
    /// Whatever the solver refuses, and a right-hand side of the wrong shape.
    pub(crate) fn solve_ov_rhs(
        &self,
        rhs: [&Matrix; 2],
        label: &str,
    ) -> Result<ImaginaryOvSolutionPair> {
        for (channel, block) in rhs.iter().enumerate() {
            let norb = self.propagator(channel).num_orbitals();
            if block.nrows() != norb || block.ncols() != norb {
                return Err(GxtbError::DimensionMismatch {
                    context: format!("{label}: mixed-pair right-hand side, channel {channel}"),
                    expected: format!("{norb}x{norb}"),
                    actual: format!("{}x{}", block.nrows(), block.ncols()),
                });
            }
        }
        let amp_rhs = Amplitude::from_ov_matrices(&self.system, &rhs)?;
        let mut kernel = |dp: &Density<f64>| -> Result<Density<f64>> {
            let (da, db) = dp.pair()?;
            Ok(Density::unrestricted(
                AntiHermitianKernel::kernel(self, da)?,
                AntiHermitianKernel::kernel(self, db)?,
            ))
        };
        let solution = solve(&self.system, &mut kernel, &amp_rhs, label, &self.config)?;
        let mut ov = solution.amplitudes.to_ov_matrices(&self.system)?;
        if ov.len() != 2 {
            return Err(GxtbError::InvalidInput(format!(
                "{label}: the unrestricted imaginary solve returned {} spin block(s) for 2",
                ov.len()
            )));
        }
        let beta = ov.pop().ok_or_else(|| {
            GxtbError::InvalidInput(format!("{label}: the beta block is missing"))
        })?;
        let alpha = ov.pop().ok_or_else(|| {
            GxtbError::InvalidInput(format!("{label}: the alpha block is missing"))
        })?;
        Ok(ImaginaryOvSolutionPair {
            ov: [alpha, beta],
            converged: solution.converged,
            residual: solution.residual,
            iterations: solution.iterations,
            warnings: solution.warnings,
        })
    }

    /// Solve one perturbation `(Φ^α, Φ^β, Σ)` — the per-channel form of
    /// [`ImaginarySector::solve`], operation for operation the per-channel
    /// loop of the `χ` assembly (`solve_and_assemble` with the open-shell
    /// exchange weight): the right-hand side of channel `σ` is
    /// `Φ^σ_ai + s·K_anti[A^{S,σ}]_ai − ε^σ_i Σ_ai`, the amplitude carries the
    /// `oo` gauge `−½Σ̃^σ`, and `A^σ` is the occupied→virtual image plus the
    /// channel's metric density.
    ///
    /// # Errors
    /// Whatever the solver refuses.
    pub(crate) fn solve(
        &self,
        phi: [&Matrix; 2],
        sigma: Option<&Matrix>,
        label: &str,
    ) -> Result<[ImaginaryResponse; 2]> {
        let scale = self.exchange_scale;
        let mut negated: Vec<Matrix> = Vec::with_capacity(2);
        let mut per_channel: Vec<(Matrix, Option<(Matrix, Matrix)>)> = Vec::with_capacity(2);
        for channel in 0..2 {
            let propagator = self.propagator(channel);
            let norb = propagator.num_orbitals();
            let occupied = propagator.occupied_indices();
            let virtuals = propagator.virtual_indices();
            let phi_mo = propagator.fock_to_mo(phi[channel])?;
            let metric = match sigma {
                Some(sigma) => {
                    let sigma_mo = propagator.fock_to_mo(sigma)?;
                    let metric_density = propagator.metric_density_response(sigma)?;
                    let metric_kernel = antisym_kernel_or_zero(
                        self.potential,
                        &self.shell_charges,
                        &metric_density,
                    )?
                    .scaled(scale);
                    let metric_kernel_mo = propagator.fock_to_mo(&metric_kernel)?;
                    Some((sigma_mo, metric_density, metric_kernel_mo))
                }
                None => None,
            };
            let mut rhs = Matrix::zeros(norb, norb);
            for &i in &occupied {
                let eps_i = propagator.orbital_energies[i];
                for &a in &virtuals {
                    rhs[(a, i)] = match &metric {
                        Some((sigma_mo, _, metric_kernel_mo)) => {
                            phi_mo[(a, i)] + metric_kernel_mo[(a, i)] - eps_i * sigma_mo[(a, i)]
                        }
                        None => phi_mo[(a, i)],
                    };
                }
            }
            negated.push(rhs.scaled(-1.0));
            per_channel.push((
                phi_mo,
                metric.map(|(sigma_mo, metric_density, _)| (sigma_mo, metric_density)),
            ));
        }
        let solution = self.solve_ov_rhs([&negated[0], &negated[1]], label)?;
        let [ov_alpha, ov_beta] = solution.ov;
        let mut out: Vec<ImaginaryResponse> = Vec::with_capacity(2);
        for (channel, (ov, (phi_mo, metric))) in
            [ov_alpha, ov_beta].into_iter().zip(per_channel).enumerate()
        {
            let propagator = self.propagator(channel);
            let norb = propagator.num_orbitals();
            let occupied = propagator.occupied_indices();
            let virtuals = propagator.virtual_indices();
            let coefficients = &propagator.orbital_coefficients;
            let mut u = Matrix::zeros(norb, norb);
            for &i in &occupied {
                for &a in &virtuals {
                    u[(a, i)] = ov[(a, i)];
                }
                if let Some((sigma_mo, _)) = &metric {
                    for &j in &occupied {
                        u[(j, i)] = -0.5 * sigma_mo[(j, i)];
                    }
                }
            }
            let image = {
                let mut mo = Matrix::zeros(norb, norb);
                for &i in &occupied {
                    let f_i = propagator.occupations[i];
                    for &a in &virtuals {
                        mo[(a, i)] = f_i * u[(a, i)];
                        mo[(i, a)] = -f_i * u[(a, i)];
                    }
                }
                coefficients.mul(&mo)?.mul(&coefficients.transpose())?
            };
            let (sigma_mo, density) = match metric {
                Some((sigma_mo, mut metric_density)) => {
                    metric_density.add_assign(&image)?;
                    (Some(sigma_mo), metric_density)
                }
                None => (None, image),
            };
            let mut total = phi[channel].clone();
            total.add_assign(&AntiHermitianKernel::kernel(self, &density)?)?;
            let total_fock_mo = propagator.fock_to_mo(&total)?;
            out.push(ImaginaryResponse {
                amplitude: u,
                density,
                phi_mo,
                sigma_mo,
                total_fock_mo,
                converged: solution.converged,
                residual: solution.residual,
                iterations: solution.iterations,
                warnings: solution.warnings.clone(),
            });
        }
        let beta = out.pop().ok_or_else(|| {
            GxtbError::InvalidInput(format!("{label}: the beta response is missing"))
        })?;
        let alpha = out.pop().ok_or_else(|| {
            GxtbError::InvalidInput(format!("{label}: the alpha response is missing"))
        })?;
        Ok([alpha, beta])
    }
}

impl AntiHermitianKernel for UnrestrictedImaginarySector<'_> {
    fn kernel(&self, a: &Matrix) -> Result<Matrix> {
        Ok(
            antisym_kernel_or_zero(self.potential, &self.shell_charges, a)?
                .scaled(self.exchange_scale),
        )
    }
    fn kernel_at_charges(&self, charges: &[f64], a: &Matrix) -> Result<Matrix> {
        Ok(antisym_kernel_or_zero(self.potential, charges, a)?.scaled(self.exchange_scale))
    }
    fn shell_charges(&self) -> &[f64] {
        &self.shell_charges
    }
}

/// The STATIC MAGNETIZABILITY `χ_αβ = −∂²E/∂B_α∂B_β`, analytic through the
/// imaginary (anti-Hermitian) CPSCF (design §8.2 (the imaginary response and magnetizability)).
///
/// # What is differentiated
///
/// The PAIR-MIDPOINT (Peierls) finite-`B` Hamiltonian of
/// [`crate::magnetic::field`] — the same one
/// [`crate::magnetic::field::magnetic_field_scf`] converges in, which is what
/// makes design §8.2 gate (iii) a real gate rather than two different physical
/// models being compared. `model` selects whether the DECLARED extension
/// `T^mag` is part of it; with
/// [`MagneticModel::LondonPhaseInheritance`] a one-centre system has `χ ≡ 0`
/// and the hydrogen Langevin gate fails identically, which is the non-vacuity
/// check on the extension.
///
/// # The assembly (the four terms, and where each comes from)
///
/// With `E(B) = E[P(B), B]`, `F = ∂E/∂P` the SCF Fock and `P` stationary,
///
/// ```text
///   dE/dB_α = E^{(α)}|_P + Tr(F P^{(α)}) ,
///   E^{(αβ)} = E^{(αβ)}|_P + Tr(F^{(α)}|_P P^{(β)}) + Tr(F^{(β)} P^{(α)}) + Tr(F P^{(αβ)}) ,
/// ```
///
/// where `F^{(β)} = F^{(β)}|_P + K_anti[A^{(β)}]` is the TOTAL first-order
/// Fock. The last term needs no second-order density: the orthonormality
/// constraint `Cᴴ S(B) C = 1` gives its diagonal in closed form, and with
/// `U = iŨ`, `S^{(α)} = iΣ^{(α)}` it reduces to
///
/// ```text
///   Tr(F P^{(αβ)}) = Σ_i f_i { 2 Σ_p (ε_p − ε_i) Ũ^α_{pi} Ũ^β_{pi}
///                              − 2 ε_i Σ_p (Ũ^α_{pi} Σ̃^β_{pi} + Ũ^β_{pi} Σ̃^α_{pi}) }
///                    − Tr(W S^{(αβ)}) ,
/// ```
///
/// the last piece being the PULAY term of the phased `S^{(BB)}`. The
/// assembly is deliberately NOT symmetric in `(α, β)` — `α` is the
/// Hellmann–Feynman index and `β` the response one — and
/// `χ_αβ = χ_βα` is ASSERTED on it
/// ([`Magnetizability::symmetry_residual`]), never imposed.
///
/// # The occ–occ gauge
///
/// `Ũ_oo = −½Σ̃_oo` (design §8.2), the antisymmetric-sector counterpart of
/// `OccVirtResponsePropagator::metric_density_response` (the Hermitian
/// sector's closed-form occ–occ metric density). Only the
/// ANTIsymmetric part of `Ũ_oo` is fixed by the constraint; the symmetric
/// remainder is an occupied–occupied rotation that leaves `P` — and, term by
/// term, every sum above — invariant, which is why no canonicalisation
/// condition appears anywhere here.
///
/// # The open-shell reference (design §8.2: "UHF solves independently per spin")
///
/// A collinear UHF state is routed to [`magnetizability_unrestricted_channels`]:
/// the same four-term assembly, summed over the two spin channels, each with
/// its own imaginary CPSCF. The channels DECOUPLE in this sector — see that
/// function's docs for the term-by-term argument, which is verified against
/// the finite-`B` UHF Hamiltonian rather than assumed.
///
/// # Errors
///
/// - [`GxtbError::InvalidInput`] for a periodic cell (through
///   [`crate::magnetic::field`]'s own refusal), for a state without a
///   converged density/Fock/electron count, for a FERMI-SMEARED reference
///   (the aufbau propagator would return the cold response under an analytic
///   label — `refuse_smeared_reference`), and for [`ExchangeAntisym::Zero`],
///   which design §2.2 marks test-only.
///
/// The pair-midpoint route phases the assembled `H0` and its anisotropy.
/// This susceptibility differentiates the pair-midpoint finite-field energy.
///
/// An UNCONVERGED imaginary CPSCF is not an error: its numbers come back with
/// `converged = false`, the solver's `WARNING [cpscf]` lines and an
/// [`Provenance::Unconverged`] stamp (design §2.2).
pub fn magnetizability(
    state: &GeneratedScfState,
    options: &GeneratedScfOptions,
    model: MagneticModel,
    exchange_antisym: ExchangeAntisym,
) -> Result<Magnetizability> {
    magnetizability_with_config(
        state,
        options,
        model,
        exchange_antisym,
        &ResponseSolverConfig::default(),
    )
}

/// [`magnetizability`] with explicit response-solver controls.
///
/// The default entry point uses [`ResponseSolverConfig::default`] (design §2.2);
/// this one exists for the gates — a tightened tolerance is what makes the
/// closed-shell limit of the unrestricted engine comparable to the restricted
/// assembly at `1e-10` relative rather than at the solver's stopping
/// residual, and an artificially small `max_iterations` is how the
/// non-convergence reporting is exercised.
///
/// # Errors
///
/// As [`magnetizability`], plus [`GxtbError::InvalidInput`] for a `config`
/// that fails [`ResponseSolverConfig::validate`].
pub fn magnetizability_with_config(
    state: &GeneratedScfState,
    options: &GeneratedScfOptions,
    model: MagneticModel,
    exchange_antisym: ExchangeAntisym,
    config: &ResponseSolverConfig,
) -> Result<Magnetizability> {
    exchange_antisym.require_production()?;
    assert_imaginary_sector_is_exchange_only()?;
    config.validate()?;
    // The propagators below synthesise an aufbau filling from the converged
    // Fock at EVERY electronic temperature; on a smeared state that is not the
    // filling the SCF converged, and chi would be the cold response wearing
    // an analytic label (the development record's guard lesson).
    refuse_smeared_reference(
        &state.electronic_state,
        "the magnetizability chi (design §8.2, the imaginary CPSCF)",
    )?;
    if state.unrestricted_scf.is_some() {
        let electronic = &state.electronic_state;
        let missing = |what: &str| {
            GxtbError::InvalidInput(format!(
                "chi needs the converged open-shell {what}, which this state does not carry"
            ))
        };
        let alpha = SpinChannelReference {
            density: electronic
                .alpha_density
                .as_ref()
                .ok_or_else(|| missing("alpha density"))?,
            fock: electronic
                .alpha_fock
                .as_ref()
                .ok_or_else(|| missing("alpha Fock"))?,
            electrons: electronic
                .alpha_electron_count
                .ok_or_else(|| missing("alpha electron count"))?,
        };
        let beta = SpinChannelReference {
            density: electronic
                .beta_density
                .as_ref()
                .ok_or_else(|| missing("beta density"))?,
            fock: electronic
                .beta_fock
                .as_ref()
                .ok_or_else(|| missing("beta Fock"))?,
            electrons: electronic
                .beta_electron_count
                .ok_or_else(|| missing("beta electron count"))?,
        };
        return magnetizability_unrestricted_channels(
            state,
            options,
            model,
            exchange_antisym,
            config,
            alpha,
            beta,
        );
    }
    let density = state
        .electronic_state
        .density
        .as_ref()
        .ok_or_else(|| GxtbError::InvalidInput("chi needs the converged density".to_string()))?
        .clone();

    let operators = MagneticOperators::build(
        state,
        options,
        model,
        &ReferenceDensities::Restricted(&density),
    )?;
    // The propagator diagonalises the converged Fock in the SAME metric the
    // finite-`B` Hamiltonian uses at `B = 0` (`scc_potential.overlap`), so
    // `F C = S C ε` is that Hamiltonian's own eigenproblem and the derivation
    // above applies to it word for word.
    let sector = ImaginarySector::new(
        state,
        operators.shell_charges.clone(),
        *config,
    )?;
    let propagator = &sector.propagator;
    let norb = propagator.num_orbitals();
    let occupied = propagator.occupied_indices();

    // Restricted reference: the single channel-0 entry of the per-spin operator sets.
    // Per axis: the metric density `A^S`, the right-hand side, the solve, the
    // full MO amplitude `Ũ` and the first-order density `A`.
    let mut amplitudes: Vec<Matrix> = Vec::with_capacity(3);
    let mut sigma_mo: Vec<Matrix> = Vec::with_capacity(3);
    let mut phi_mo: Vec<Matrix> = Vec::with_capacity(3);
    let mut total_mo: Vec<Matrix> = Vec::with_capacity(3);
    let mut warnings: Vec<String> = Vec::new();
    let mut converged = true;
    let mut worst_residual = 0.0_f64;
    let mut worst_iterations = 0usize;

    for axis in 0..3 {
        let response = sector.solve(
            &operators.phi[0][axis],
            Some(&operators.sigma[axis]),
            &format!("B{{{axis}}}"),
        )?;
        converged &= response.converged;
        worst_residual = worst_residual.max(response.residual);
        worst_iterations = worst_iterations.max(response.iterations);
        warnings.extend(response.warnings.iter().cloned());
        total_mo.push(response.total_fock_mo);
        amplitudes.push(response.amplitude);
        sigma_mo.push(response.sigma_mo.ok_or_else(|| {
            GxtbError::InvalidInput(
                "chi: the metric response of a B perturbation came back empty".to_string(),
            )
        })?);
        phi_mo.push(response.phi_mo);
    }

    // The unsymmetrised assembly.
    let mut chi = [[0.0_f64; 3]; 3];
    for a in 0..3 {
        for b in 0..3 {
            let mut second = operators.frozen[a][b];
            // Tr(F^{(α)}|_P P^{(β)}) and Tr(F^{(β)} P^{(α)}).
            for &i in &occupied {
                let f_i = propagator.occupations[i];
                let mut explicit = 0.0;
                let mut response = 0.0;
                for p in 0..norb {
                    explicit += phi_mo[a][(p, i)] * amplitudes[b][(p, i)];
                    response += total_mo[b][(p, i)] * amplitudes[a][(p, i)];
                }
                second += 2.0 * f_i * (explicit + response);
            }
            // Tr(F P^{(αβ)}), from the orthonormality constraint alone.
            let second_mo = propagator.fock_to_mo(&operators.second_overlap[a][b])?;
            for &i in &occupied {
                let f_i = propagator.occupations[i];
                let eps_i = propagator.orbital_energies[i];
                let mut acc = -eps_i * second_mo[(i, i)];
                for p in 0..norb {
                    let eps_p = propagator.orbital_energies[p];
                    acc += 2.0 * (eps_p - eps_i) * amplitudes[a][(p, i)] * amplitudes[b][(p, i)];
                    acc -= 2.0
                        * eps_i
                        * (amplitudes[a][(p, i)] * sigma_mo[b][(p, i)]
                            + amplitudes[b][(p, i)] * sigma_mo[a][(p, i)]);
                }
                second += f_i * acc;
            }
            chi[a][b] = -second;
        }
    }

    warnings.push(format!("MODEL [chi] {}", model.declaration()));
    warnings.push(
        "MODEL [chi] the London pair phase is the PAIR-MIDPOINT (Peierls) evaluation, i.e. the \
         same Hamiltonian magnetic::field::magnetic_field_scf converges and the design §8.2 gate \
         (iii) oracle differentiates. The anti-Hermitian exchange kernel is that Hamiltonian's \
         own operator (susceptibility::imaginary_sector_exchange_kernel): the oracle SELECTED \
         the transposed sign of design §8.2, and the residual against the real-arithmetic \
         Antisym(K1[A]^T) is theory OPEN 15.8(a), measured at 14.6% on water"
            .to_string(),
    );
    Ok(Magnetizability {
        chi,
        model,
        exchange_antisym,
        reference: MagnetizabilityReference::Restricted,
        // The London phases are referred to the COORDINATE ORIGIN: `θ` is
        // `(1/2c) B·(R_μ × R_ν)` in absolute positions. Gate N1 is a statement
        // about translating the molecule relative to this point.
        gauge_origin: [0.0; 3],
        converged,
        warnings,
        max_residual: worst_residual,
        provenance: Provenance::from_convergence(converged, worst_residual, worst_iterations),
    })
}
/// The OPEN-SHELL magnetizability at caller-supplied spin channels — the
/// engine [`magnetizability`] routes a collinear UHF state to (design §8.2,
/// the imaginary response and magnetizability, the "UHF solves independently per spin" clause).
///
/// # Why the two channels decouple — verified in the Hamiltonian, not assumed
///
/// The finite-`B` UHF Hamiltonian that
/// [`crate::magnetic::field::magnetic_field_scf`] converges builds, per
/// channel, `F^σ(B) = Θ ∘ [F_shared(P_eff) + V^σ_spin(m)] + H^ACP(B) + T^mag(B)
/// + 2F_x[P^σ, S(B)] + Θ ∘ 2(vsh^α + vsh^β)` (`magnetic::field`'s
/// `energy_and_focks`, steps (1)–(6)). In the anti-Hermitian sector
/// `δP^σ = iA^σ` with `A^σ` real antisymmetric, and:
///
/// - `P_eff^σ = Re(P^σ ∘ Θ̄)` does not move at first order (`Re(iA^σ) = 0`),
///   so the shell charges `q(P_eff)`, the magnetizations `m_s(P_eff^α −
///   P_eff^β)`, and with them the CHARGE kernel, the SPIN (`W`) kernel and
///   the OFX `λ(q)` are all first-order silent — the design §8.1 statement
///   "the imaginary CPSCF kernel is exchange only", per channel;
/// - the shared `λ`-response potential `vsh_s = (∂E_x/∂λ_s)(∂λ_s/∂q_s)` is
///   the one place the two channels' exchange meets: `∂E_x/∂λ_s` is a REAL
///   symmetric bilinear form of the channel densities, whose first variation
///   on `iA^σ` is `2 Re(i·real) = 0`, and `∂λ_s/∂q_s · δq_s = 0` by the
///   previous point. So it does not respond either;
/// - what survives is `2·Im F_x(S, iA^σ)` in channel `σ` and NOTHING in the
///   other channel: the direct exchange is a functional of ONE channel's
///   density. The per-channel exchange scale (`ReferenceDensities::exchange_scale`,
///   crate-internal) carries the `2`.
///
/// The two imaginary CPSCF equations are therefore block-diagonal; they are
/// solved on the coupled unrestricted [`ResponseSystem`] (whose kernel is
/// evaluated per channel) so that the solver's own conformance checks run on
/// the pair, and the assembly is `χ = −Σ_σ E_σ^{(BB)}` with the spin-free
/// frozen legs (`T^mag`, the ACP phase, the `S^{(BB)}` Pulay term of each
/// channel's exchange) evaluated as the Hamiltonian evaluates them.
///
/// # The spin-Zeeman block is excluded, on purpose
///
/// At fixed collinear `(N_α, N_β)` it contributes `−(g_e μ_B/2)|B|(N_α −
/// N_β)`: a permanent moment, linear in `|B|`, not twice differentiable at
/// `B = 0`. The ORBITAL magnetizability is defined without it, the oracle of
/// design §8.2 gate (iii) switches it off in the same way, and the physical
/// uniform SPIN susceptibility is the occupation response design §9.1 defers
/// (`spin::collinear::uniform_spin_magnetizability` refuses it by name).
///
/// # It does NOT require an unrestricted state
///
/// Handing it `(P/2, F, N/2)` twice from a RESTRICTED solve is the
/// closed-shell LIMIT gate (`the_unrestricted_engine_reproduces_the_restricted_chi_on_a_closed_shell`),
/// exactly as [`magnetic_unrestricted_geometry_seeds`] is gated; what the
/// caller must guarantee is that the channels are the ones the Hamiltonian
/// was converged at.
///
/// # Errors
///
/// As [`magnetizability`]; a shape mismatch between the channels and the
/// potential is [`GxtbError::InvalidInput`].
/// The imaginary CPSCF of a collinear open shell, per spin channel — the
/// solve behind [`magnetizability_unrestricted_channels`], returned raw so a
/// caller that wants the first-order DENSITIES (the g-tensor) rather than the
/// dressed `χ` takes them from the same solve.
fn solve_unrestricted_channels(
    state: &GeneratedScfState,
    options: &GeneratedScfOptions,
    model: MagneticModel,
    exchange_antisym: ExchangeAntisym,
    config: &ResponseSolverConfig,
    alpha: SpinChannelReference<'_>,
    beta: SpinChannelReference<'_>,
) -> Result<SolvedChi> {
    exchange_antisym.require_production()?;
    assert_imaginary_sector_is_exchange_only()?;
    config.validate()?;
    let potential = &state.scc_potential;
    let n = potential.overlap.nrows();
    for (label, channel) in [("alpha", &alpha), ("beta", &beta)] {
        for (what, matrix) in [("density", channel.density), ("Fock", channel.fock)] {
            if matrix.nrows() != n || matrix.ncols() != n {
                return Err(GxtbError::InvalidInput(format!(
                    "chi: the {label} {what} is {}x{} but the potential has {n} AOs",
                    matrix.nrows(),
                    matrix.ncols()
                )));
            }
        }
        if channel.electrons > n {
            return Err(GxtbError::InvalidInput(format!(
                "chi: the {label} channel occupies {} spin orbitals out of {n}",
                channel.electrons
            )));
        }
    }

    let operators = MagneticOperators::build(
        state,
        options,
        model,
        &ReferenceDensities::Unrestricted {
            alpha: alpha.density,
            beta: beta.density,
        },
    )?;
    let ucphf = UcphfSystem::from_converged(
        alpha.fock,
        beta.fock,
        &potential.overlap,
        alpha.electrons,
        beta.electrons,
    )?;
    let mut system = ResponseSystem::molecular_unrestricted(&ucphf)?;
    system.parity = OperatorParity::AntiHermitian;
    let solved = solve_and_assemble(
        potential,
        &operators,
        &[&ucphf.alpha, &ucphf.beta],
        &system,
        2.0,
        config,
        "/uhf",
    )?;
    Ok(solved)
}

pub fn magnetizability_unrestricted_channels(
    state: &GeneratedScfState,
    options: &GeneratedScfOptions,
    model: MagneticModel,
    exchange_antisym: ExchangeAntisym,
    config: &ResponseSolverConfig,
    alpha: SpinChannelReference<'_>,
    beta: SpinChannelReference<'_>,
) -> Result<Magnetizability> {
    let solved =
        solve_unrestricted_channels(state, options, model, exchange_antisym, config, alpha, beta)?;
    let mut result = solved.into_result(
        model,
        exchange_antisym,
        MagnetizabilityReference::Unrestricted {
            alpha_electrons: alpha.electrons,
            beta_electrons: beta.electrons,
        },
    );
    result.warnings.push(
        "MODEL [chi] open-shell reference: the imaginary CPSCF is solved per spin channel \
         (the channels decouple in this sector — the charge, spin and OFX-lambda kernels are \
         first-order silent and the direct exchange 2*Im F_x(S, iA^sigma) acts within a \
         channel); chi = -sum_sigma E_sigma^(BB) with T^mag and the ACP phase on the total \
         density. The spin-Zeeman block is EXCLUDED: at fixed (N_alpha, N_beta) it is a \
         permanent moment linear in |B|, and the uniform SPIN susceptibility is the \
         occupation response design §9.1 defers"
            .to_string(),
    );
    Ok(result)
}

/// The per-spin first-order London densities `A^{σ(B_α)}` of a collinear
/// open-shell reference (`P^{(B_α)}_σ = iA`, real antisymmetric AO, the
/// metric part included), with the `χ` they assemble to.
///
/// This is the object the g-tensor contracts with `H_SO`: the mixed second
/// derivative `E^{(B_α, λ)}` needs the FULL first-order density of the `B`
/// leg and nothing else (2n+1), so the solve is the magnetizability's own.
pub(crate) struct UnrestrictedMagneticFirstOrder {
    /// `A^{α(B_x)}, A^{α(B_y)}, A^{α(B_z)}`.
    pub alpha: [Matrix; 3],
    /// The same for the β channel.
    pub beta: [Matrix; 3],
    /// `χ` from the same solve.
    pub chi: [[f64; 3]; 3],
    pub converged: bool,
    pub warnings: Vec<String>,
}

/// The per-spin first-order magnetic densities of the state's collinear
/// open-shell reference (see [`UnrestrictedMagneticFirstOrder`]).
///
/// # Errors
/// [`GxtbError::InvalidInput`] when the state is not an unrestricted
/// reference or lacks a channel density, Fock or count; everything the
/// per-spin `χ` refuses.
pub(crate) fn unrestricted_magnetic_first_order(
    state: &GeneratedScfState,
    options: &GeneratedScfOptions,
    model: MagneticModel,
    config: &ResponseSolverConfig,
) -> Result<UnrestrictedMagneticFirstOrder> {
    if state.unrestricted_scf.is_none() {
        return Err(GxtbError::InvalidInput(
            "the per-spin first-order magnetic densities need a collinear OPEN-SHELL \
             reference; this state is restricted"
                .to_string(),
        ));
    }
    refuse_smeared_reference(
        &state.electronic_state,
        "the per-spin first-order magnetic densities (the imaginary CPSCF)",
    )?;
    let electronic = &state.electronic_state;
    let missing = |what: &str| {
        GxtbError::InvalidInput(format!(
            "the per-spin magnetic response needs the converged open-shell {what}, which this \
             state does not carry"
        ))
    };
    let alpha = SpinChannelReference {
        density: electronic
            .alpha_density
            .as_ref()
            .ok_or_else(|| missing("alpha density"))?,
        fock: electronic
            .alpha_fock
            .as_ref()
            .ok_or_else(|| missing("alpha Fock"))?,
        electrons: electronic
            .alpha_electron_count
            .ok_or_else(|| missing("alpha electron count"))?,
    };
    let beta = SpinChannelReference {
        density: electronic
            .beta_density
            .as_ref()
            .ok_or_else(|| missing("beta density"))?,
        fock: electronic
            .beta_fock
            .as_ref()
            .ok_or_else(|| missing("beta Fock"))?,
        electrons: electronic
            .beta_electron_count
            .ok_or_else(|| missing("beta electron count"))?,
    };
    let mut solved = solve_unrestricted_channels(
        state,
        options,
        model,
        ExchangeAntisym::TracePairing,
        config,
        alpha,
        beta,
    )?;
    if solved.first_order.len() != 2 {
        return Err(GxtbError::DimensionMismatch {
            context: "per-spin first-order magnetic densities".to_string(),
            expected: "2 channels".to_string(),
            actual: solved.first_order.len().to_string(),
        });
    }
    let beta_densities = solved.first_order.pop().ok_or_else(|| {
        GxtbError::InvalidInput("the beta channel densities are missing".to_string())
    })?;
    let alpha_densities = solved.first_order.pop().ok_or_else(|| {
        GxtbError::InvalidInput("the alpha channel densities are missing".to_string())
    })?;
    Ok(UnrestrictedMagneticFirstOrder {
        alpha: alpha_densities,
        beta: beta_densities,
        chi: solved.chi,
        converged: solved.converged,
        warnings: solved.warnings,
    })
}

/// What one pass of the imaginary CPSCF plus the assembly produces, before it
/// is dressed with the model declarations.
struct SolvedChi {
    chi: [[f64; 3]; 3],
    converged: bool,
    warnings: Vec<String>,
    worst_residual: f64,
    worst_iterations: usize,
    /// `A^{σ(B_α)}` per channel and axis: the FULL first-order magnetic
    /// density (occupied→virtual image plus the metric part), real
    /// antisymmetric, `P^{(B_α)}_σ = iA`. The g-tensor contracts these.
    first_order: Vec<[Matrix; 3]>,
}

impl SolvedChi {
    fn into_result(
        mut self,
        model: MagneticModel,
        exchange_antisym: ExchangeAntisym,
        reference: MagnetizabilityReference,
    ) -> Magnetizability {
        self.warnings
            .push(format!("MODEL [chi] {}", model.declaration()));
        self.warnings.push(
            "MODEL [chi] the London pair phase is the PAIR-MIDPOINT (Peierls) evaluation, i.e. \
             the same Hamiltonian magnetic::field::magnetic_field_scf converges and the design §8.2 \
             gate (iii) oracle differentiates. The anti-Hermitian exchange kernel is that \
             Hamiltonian's own operator (susceptibility::imaginary_sector_exchange_kernel): the \
             oracle SELECTED the transposed sign of design §8.2, and the residual against the \
             real-arithmetic Antisym(K1[A]^T) is theory OPEN 15.8(a), measured at 14.6% on \
             water"
                .to_string(),
        );
        Magnetizability {
            chi: self.chi,
            model,
            exchange_antisym,
            reference,
            // The London phases are referred to the COORDINATE ORIGIN: `θ` is
            // `(1/2c) B·(R_μ × R_ν)` in absolute positions. Gate N1 is a
            // statement about translating the molecule relative to this point.
            gauge_origin: [0.0; 3],
            converged: self.converged,
            max_residual: self.worst_residual,
            warnings: self.warnings,
            provenance: Provenance::from_convergence(
                self.converged,
                self.worst_residual,
                self.worst_iterations,
            ),
        }
    }
}

/// The imaginary CPSCF (one solve per field axis, all channels at once) and
/// the unsymmetrised four-term assembly — shared by the restricted and the
/// per-spin routes.
///
/// `propagators` carries one entry per spin channel, matching
/// `operators.phi`; `system` is the [`ResponseSystem`] built over exactly
/// those propagators with [`OperatorParity::AntiHermitian`] set;
/// `exchange_scale` is [`ReferenceDensities::exchange_scale`] — the weight of
/// `Im F_x(S, iA^σ)` in channel `σ`'s Fock. With one channel and scale `1`
/// this is the restricted assembly operation for operation.
fn solve_and_assemble(
    potential: &GeneratedSccPotential,
    operators: &MagneticOperators,
    propagators: &[&OccVirtResponsePropagator],
    system: &ResponseSystem<f64>,
    exchange_scale: f64,
    config: &ResponseSolverConfig,
    label_suffix: &str,
) -> Result<SolvedChi> {
    let channel_count = propagators.len();
    if channel_count != operators.phi.len() {
        return Err(GxtbError::InvalidInput(format!(
            "chi: {channel_count} propagator(s) but {} first-order operator set(s)",
            operators.phi.len()
        )));
    }
    let shell_charges = operators.shell_charges.clone();

    // Per channel and axis: the full MO amplitude `Ũ`, the MO metric
    // response `Σ̃`, the MO explicit Fock `Φ̃` and the MO TOTAL first-order
    // Fock (explicit plus the kernel of the first-order density).
    let mut amplitudes: Vec<Vec<Matrix>> =
        (0..channel_count).map(|_| Vec::with_capacity(3)).collect();
    let mut sigma_mo: Vec<Vec<Matrix>> =
        (0..channel_count).map(|_| Vec::with_capacity(3)).collect();
    let mut phi_mo: Vec<Vec<Matrix>> = (0..channel_count).map(|_| Vec::with_capacity(3)).collect();
    let mut total_mo: Vec<Vec<Matrix>> =
        (0..channel_count).map(|_| Vec::with_capacity(3)).collect();
    let mut first_order: Vec<Vec<Matrix>> =
        (0..channel_count).map(|_| Vec::with_capacity(3)).collect();
    let mut warnings: Vec<String> = Vec::new();
    let mut converged = true;
    let mut worst_residual = 0.0_f64;
    let mut worst_iterations = 0usize;

    for axis in 0..3 {
        // Per channel: the metric density `A^S`, the right-hand side.
        let mut negated_rhs: Vec<Matrix> = Vec::with_capacity(channel_count);
        let mut per_channel: Vec<(Matrix, Matrix, Matrix)> = Vec::with_capacity(channel_count);
        for (channel, propagator) in propagators.iter().enumerate() {
            let norb = propagator.num_orbitals();
            let occupied = propagator.occupied_indices();
            let virtuals = propagator.virtual_indices();
            let sigma_mo_axis = propagator.fock_to_mo(&operators.sigma[axis])?;
            let phi_mo_axis = propagator.fock_to_mo(&operators.phi[channel][axis])?;
            let metric_density = propagator.metric_density_response(&operators.sigma[axis])?;
            let metric_kernel = antisym_kernel_or_zero(potential, &shell_charges, &metric_density)?
                .scaled(exchange_scale);
            let metric_kernel_mo = propagator.fock_to_mo(&metric_kernel)?;
            let mut rhs = Matrix::zeros(norb, norb);
            for &i in &occupied {
                let eps_i = propagator.orbital_energies[i];
                for &a in &virtuals {
                    rhs[(a, i)] = phi_mo_axis[(a, i)] + metric_kernel_mo[(a, i)]
                        - eps_i * sigma_mo_axis[(a, i)];
                }
            }
            negated_rhs.push(rhs.scaled(-1.0));
            per_channel.push((sigma_mo_axis, phi_mo_axis, metric_density));
        }
        let rhs_refs: Vec<&Matrix> = negated_rhs.iter().collect();
        let amp_rhs = Amplitude::from_ov_matrices(system, &rhs_refs)?;
        let mut kernel = |dp: &Density<f64>| -> Result<Density<f64>> {
            let mut spin = Vec::with_capacity(dp.spin.len());
            for blocks in &dp.spin {
                let [block] = blocks.as_slice() else {
                    return Err(GxtbError::InvalidInput(format!(
                        "chi: a molecular response density must carry exactly one k block per \
                         spin, got {}",
                        blocks.len()
                    )));
                };
                spin.push(vec![
                    antisym_kernel_or_zero(potential, &shell_charges, block)?
                        .scaled(exchange_scale),
                ]);
            }
            Ok(Density { spin })
        };
        let solution = solve(
            system,
            &mut kernel,
            &amp_rhs,
            &format!("B{{{axis}}}{label_suffix}"),
            config,
        )?;
        converged &= solution.converged;
        worst_residual = worst_residual.max(solution.residual);
        worst_iterations = worst_iterations.max(solution.iterations);
        warnings.extend(solution.warnings.iter().cloned());
        let ov = solution.amplitudes.to_ov_matrices(system)?;
        if ov.len() != channel_count {
            return Err(GxtbError::InvalidInput(format!(
                "chi: the solve returned {} spin block(s) for {channel_count} channel(s)",
                ov.len()
            )));
        }

        for (channel, ((propagator, ov), (sigma_mo_axis, phi_mo_axis, metric_density))) in
            propagators.iter().zip(ov).zip(per_channel).enumerate()
        {
            let norb = propagator.num_orbitals();
            let occupied = propagator.occupied_indices();
            let virtuals = propagator.virtual_indices();
            let coefficients = &propagator.orbital_coefficients;

            // The full MO amplitude: the solved occupied→virtual block, and
            // the occ–occ metric gauge `Ũ_ij = −½Σ̃_ij`.
            let mut u = Matrix::zeros(norb, norb);
            for &i in &occupied {
                for &a in &virtuals {
                    u[(a, i)] = ov[(a, i)];
                }
                for &j in &occupied {
                    u[(j, i)] = -0.5 * sigma_mo_axis[(j, i)];
                }
            }

            // `A^{(α)}` = the occupied→virtual image plus the metric density.
            let mut ao = metric_density;
            {
                let mut mo = Matrix::zeros(norb, norb);
                for &i in &occupied {
                    let f_i = propagator.occupations[i];
                    for &a in &virtuals {
                        mo[(a, i)] = f_i * u[(a, i)];
                        mo[(i, a)] = -f_i * u[(a, i)];
                    }
                }
                let image = coefficients.mul(&mo)?.mul(&coefficients.transpose())?;
                ao.add_assign(&image)?;
            }
            first_order[channel].push(ao.clone());
            let mut total = operators.phi[channel][axis].clone();
            total.add_assign(
                &antisym_kernel_or_zero(potential, &shell_charges, &ao)?.scaled(exchange_scale),
            )?;
            total_mo[channel].push(propagator.fock_to_mo(&total)?);
            amplitudes[channel].push(u);
            sigma_mo[channel].push(sigma_mo_axis);
            phi_mo[channel].push(phi_mo_axis);
        }
    }

    // The unsymmetrised assembly, summed over the channels.
    let mut chi = [[0.0_f64; 3]; 3];
    for a in 0..3 {
        for b in 0..3 {
            let mut second = operators.frozen[a][b];
            for (channel, propagator) in propagators.iter().enumerate() {
                let norb = propagator.num_orbitals();
                let occupied = propagator.occupied_indices();
                // Tr(F^{(α)}|_P P^{(β)}) and Tr(F^{(β)} P^{(α)}).
                for &i in &occupied {
                    let f_i = propagator.occupations[i];
                    let mut explicit = 0.0;
                    let mut response = 0.0;
                    for p in 0..norb {
                        explicit += phi_mo[channel][a][(p, i)] * amplitudes[channel][b][(p, i)];
                        response += total_mo[channel][b][(p, i)] * amplitudes[channel][a][(p, i)];
                    }
                    second += 2.0 * f_i * (explicit + response);
                }
                // Tr(F P^{(αβ)}), from the orthonormality constraint alone.
                let second_mo = propagator.fock_to_mo(&operators.second_overlap[a][b])?;
                for &i in &occupied {
                    let f_i = propagator.occupations[i];
                    let eps_i = propagator.orbital_energies[i];
                    let mut acc = -eps_i * second_mo[(i, i)];
                    for p in 0..norb {
                        let eps_p = propagator.orbital_energies[p];
                        acc += 2.0
                            * (eps_p - eps_i)
                            * amplitudes[channel][a][(p, i)]
                            * amplitudes[channel][b][(p, i)];
                        acc -= 2.0
                            * eps_i
                            * (amplitudes[channel][a][(p, i)] * sigma_mo[channel][b][(p, i)]
                                + amplitudes[channel][b][(p, i)] * sigma_mo[channel][a][(p, i)]);
                    }
                    second += f_i * acc;
                }
            }
            chi[a][b] = -second;
        }
    }

    let mut per_channel_axes: Vec<[Matrix; 3]> = Vec::with_capacity(channel_count);
    for axes in first_order {
        let count = axes.len();
        per_channel_axes.push(<[Matrix; 3]>::try_from(axes).map_err(|_| {
            GxtbError::DimensionMismatch {
                context: "chi: first-order magnetic densities per channel".to_string(),
                expected: "3".to_string(),
                actual: count.to_string(),
            }
        })?);
    }
    Ok(SolvedChi {
        chi,
        converged,
        warnings,
        worst_residual,
        worst_iterations,
        first_order: per_channel_axes,
    })
}

/// `∂χ/∂R` — the geometry gradient of the magnetizability: REFUSED by name
/// (design §8.2 gate (ii), "open: the ∂χ/∂R and interchange gates").
///
/// It is a 2n+1 third derivative `(B, B, R)` on the anti-Hermitian sector
/// (`U^B` and `U^R` only, no second-order response), whose frozen third
/// order needs the GEOMETRY derivative of every phased block of
/// the crate-internal magnetic operator set (`MagneticOperators`) — the `∂θ/∂R` legs [`crate::magnetic::gradient`]
/// already carries for the finite-`B` gradient, plus the geometry derivative
/// of `T^mag`'s second-order (Langevin) block and of the exchange
/// metric-slot map. None of that is assembled for the restricted case either;
/// this function exists so that the absence is a typed statement on the
/// library surface rather than a silent gap.
///
/// # Errors
///
/// Always [`GxtbError::NotImplemented`], the imaginary response and magnetizability.
pub fn magnetizability_geometry_gradient(
    state: &GeneratedScfState,
    _options: &GeneratedScfOptions,
    _model: MagneticModel,
) -> Result<Vec<[[f64; 3]; 3]>> {
    let reference = if state.unrestricted_scf.is_some() {
        "collinear open-shell"
    } else {
        "closed-shell"
    };
    Err(GxtbError::NotImplemented {
        feature: format!(
            "the geometry gradient d(chi)/dR of the magnetizability on a {reference} reference: \
             the (B, B, R) third derivative through the 2n+1 rule with U^B and U^R, whose frozen \
             third order needs the nuclear derivative of every phased block of the pair-midpoint \
             Hamiltonian (the d(theta)/dR legs of magnetic::gradient, the geometry derivative \
             of the T^mag Langevin block and of the exchange metric-slot map). The magnetizability \
             itself (chi, restricted and per-spin unrestricted) is implemented"
        ),
        stage: "the imaginary response and magnetizability (design §8.2 imaginary-perturbation response; gate (ii) d(chi)/dR)".to_string(),
    })
}

/// The FINITE-`B` COMPLEX-SCF oracle of design §8.2 gate (iii).
///
/// `χ_αα = −[E(h) + E(−h) − 2E(0)]/h²` and the mixed elements from the
/// four-point stencil
/// `χ_αβ = −[E(h,h) − E(h,−h) − E(−h,h) + E(−h,−h)]/(4h²)`, every energy
/// converged by [`crate::magnetic::field::magnetic_field_scf`] — the
/// production finite-`B` state, in the complex Hermitian SCF, with `T^mag`.
///
/// This is the ONLY end-to-end check of the §8.1 conventions, and the only
/// one that can see the EXCHANGE SIGN of the imaginary sector: a flipped
/// `K_anti` changes `χ` by an amount every symmetry and invariance gate is
/// blind to (module docs). The refusal that used to stand here said the
/// oracle "needs a test-only `scf_complex`"; that module LANDED
/// ([`crate::magnetic::scf_complex`], reached through
/// [`crate::magnetic::field::magnetic_field_scf`]), so the oracle is real.
///
/// The caller supplies the step and arbitrates: the error of a central
/// second difference is `O(h²)`, so running this at `h` and `h/2` and
/// requiring the error ratio in `[3.5, 4.5]` is what separates "the analytic
/// χ is right" from "the step happened to suit".
///
/// # Errors
///
/// [`GxtbError::InvalidInput`] for a non-positive or non-finite step, for an
/// SCF that did not converge (a difference of unconverged numbers is not an
/// oracle), or for a `H(B)` whose Hermiticity defect exceeds `1e-10` — the
/// N3 assertion of design §8.1, made here rather than assumed.
pub fn finite_field_susceptibility_oracle(
    state: &GeneratedScfState,
    options: &GeneratedScfOptions,
    model: MagneticModel,
    field_step: f64,
) -> Result<Magnetizability> {
    if !(field_step > 0.0) || !field_step.is_finite() {
        return Err(GxtbError::InvalidInput(format!(
            "the finite-B susceptibility oracle needs a positive finite step, got {field_step}"
        )));
    }
    let mut config = MagneticFieldOptions {
        phase_model: LondonPhaseModel::PairMidpoint,
        model,
        include_zero_field_reference: false,
        ..MagneticFieldOptions::default()
    };
    config.include_spin_zeeman = false;
    // An ORACLE is differenced, so its convergence must be tighter than the
    // signal it is differenced for. `E(±h) − E(0)` is `−½χh²`, i.e. ~1e-7 Eh
    // at `h = 5e-2` and ~1e-10 Eh at `h = 1e-3` for a water-sized `χ`; the
    // production stop thresholds (1e-10 Eh / 1e-7 residual) are AT that
    // signal, which is why they are tightened here rather than inherited.
    config.scf.energy_tolerance = 1.0e-13;
    config.scf.residual_tolerance = 1.0e-9;
    config.scf.max_cycles = 500;
    let mut warnings: Vec<String> = Vec::new();
    let mut max_residual = 0.0_f64;
    let mut energy_at = |field: [f64; 3]| -> Result<f64> {
        let run = magnetic_field_scf(state, options, field, &config)?;
        max_residual = max_residual.max(run.residual);
        if !run.converged {
            return Err(GxtbError::InvalidInput(format!(
                "the finite-B oracle SCF at B = {field:?} did not converge (residual {:.3e} after \
                 {} cycles); a second difference of unconverged energies is not an oracle",
                run.residual, run.cycles
            )));
        }
        // design §8.1 N3: assert the Hermiticity of H(B) rather than
        // symmetrizing it. Threshold 1e-10 absolute on a Fock of order 1.
        if !(run.hermiticity_defect <= 1.0e-10) {
            return Err(GxtbError::InvalidInput(format!(
                "the finite-B oracle Hamiltonian at B = {field:?} has a Hermiticity defect of \
                 {:.3e} (tolerance 1e-10); the oracle energy would not be the energy of a \
                 self-adjoint H(B)",
                run.hermiticity_defect
            )));
        }
        Ok(run.breakdown.total)
    };

    let reference = energy_at([0.0; 3])?;
    let mut chi = [[0.0_f64; 3]; 3];
    for axis in 0..3 {
        let mut plus = [0.0; 3];
        let mut minus = [0.0; 3];
        plus[axis] = field_step;
        minus[axis] = -field_step;
        let second =
            (energy_at(plus)? + energy_at(minus)? - 2.0 * reference) / (field_step * field_step);
        chi[axis][axis] = -second;
    }
    for a in 0..3 {
        for b in (a + 1)..3 {
            let mut corner = |sa: f64, sb: f64| -> Result<f64> {
                let mut field = [0.0; 3];
                field[a] = sa * field_step;
                field[b] = sb * field_step;
                energy_at(field)
            };
            let second = (corner(1.0, 1.0)? - corner(1.0, -1.0)? - corner(-1.0, 1.0)?
                + corner(-1.0, -1.0)?)
                / (4.0 * field_step * field_step);
            chi[a][b] = -second;
            chi[b][a] = -second;
        }
    }
    warnings.push(format!("MODEL [chi oracle] {}", model.declaration()));
    // The oracle differentiates whichever finite-`B` SCF the state routes to
    // (`magnetic_field_scf` dispatches on `unrestricted_scf`), so its
    // reference is the state's own.
    let reference = if state.unrestricted_scf.is_some() {
        let electronic = &state.electronic_state;
        match (
            electronic.alpha_electron_count,
            electronic.beta_electron_count,
        ) {
            (Some(alpha_electrons), Some(beta_electrons)) => {
                MagnetizabilityReference::Unrestricted {
                    alpha_electrons,
                    beta_electrons,
                }
            }
            _ => {
                return Err(GxtbError::InvalidInput(
                    "the finite-B oracle ran an open-shell SCF but the state carries no \
                     per-spin electron counts"
                        .to_string(),
                ));
            }
        }
    } else {
        MagnetizabilityReference::Restricted
    };
    Ok(Magnetizability {
        chi,
        model,
        exchange_antisym: ExchangeAntisym::production(),
        reference,
        gauge_origin: [0.0; 3],
        converged: true,
        warnings,
        max_residual,
        provenance: Provenance::FiniteDifference { step: field_step },
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::calculator::GxtbCalculator;
    use crate::integrals::GeneratedScfOptions;
    use crate::molecule::{CoordinateUnit, Molecule};
    use crate::parameters::ParameterStore;
    use crate::response::perturbation::antihermitian_silent_terms;

    fn water() -> GeneratedScfState {
        let calculator =
            GxtbCalculator::new(ParameterStore::from_path("data/parameters").expect("parameters"));
        let molecule =
            Molecule::from_xyz_file("data/water.xyz", CoordinateUnit::Angstrom).expect("water");
        calculator
            .generate_scf_state(&molecule, GeneratedScfOptions::default())
            .expect("water SCF")
    }

    /// A converged state for an arbitrary molecule, with the options it was
    /// converged under (the magnetic entry points need both).
    ///
    /// The SCF thresholds are TIGHTENED beyond production's defaults for the
    /// same reason the oracle's are: `χ` is a second derivative, the reference
    /// density enters its frozen terms linearly, and a 1e-7 density residual
    /// would put a 1e-7 floor under a gate that measures 1e-4.
    fn converged(molecule: &Molecule) -> (GeneratedScfState, GeneratedScfOptions) {
        let calculator =
            GxtbCalculator::new(ParameterStore::from_path("data/parameters").expect("parameters"));
        let mut options = GeneratedScfOptions::default();
        options.scf.energy_tolerance = options.scf.energy_tolerance.min(1.0e-13);
        options.scf.density_tolerance = options.scf.density_tolerance.min(1.0e-11);
        let state = calculator
            .generate_scf_state(molecule, options.clone())
            .expect("SCF");
        (state, options)
    }

    fn water_molecule() -> Molecule {
        Molecule::from_xyz_file("data/water.xyz", CoordinateUnit::Angstrom).expect("water")
    }

    /// Hydrogen sulfide (bohr), the second §8.2 gate (ii) fixture: a heavier
    /// centre with `d`-type shells.
    fn hydrogen_sulfide() -> Molecule {
        Molecule::new(
            vec![
                crate::molecule::Atom {
                    atomic_number: 16,
                    position: [0.02, 0.0, -0.19],
                },
                crate::molecule::Atom {
                    atomic_number: 1,
                    position: [0.0, 1.83, 1.62],
                },
                crate::molecule::Atom {
                    atomic_number: 1,
                    position: [-0.05, -1.80, 1.66],
                },
            ],
            0,
        )
        .expect("H2S")
    }

    /// `F^{(B_αB_β)}_frozen` (theory §33.4, the Cotton-Mouton hypermagnetizability prerequisite): the one
    /// identity of its four blocks that CAN fail, and the one symmetry that is
    /// not imposed.
    ///
    /// # What is actually being tested, and what deliberately is not
    ///
    /// Three of the four blocks — ACP, `T^mag`, and the pair-local explicit
    /// half — are built by deleting the explicit `P` from an energy written as
    /// `E = Σ F·P`. Their homogeneity relations are therefore tautologies and
    /// are not asserted anywhere: a relation obtained by removing a factor and
    /// restoring it by tracing cannot fail.
    ///
    /// The exchange block is the exception and is what this gate is for. Its
    /// `F_x` comes back from production's own slot map beside `E_x`, through a
    /// chain this module never re-implements, so `Tr(F_x·P) = 2E_x` compares
    /// two independently produced objects.
    ///
    /// The `(α,β)` SYMMETRY is the second real check, and it is real for a
    /// reason worth stating: `ExchangeSlots::slot_scale` chooses `λ` from the
    /// sizes of its two arguments, so `fock_derivative(Σ_α, Σ_β)` and
    /// `fock_derivative(Σ_β, Σ_α)` run at DIFFERENT `λ`. They agree only
    /// because the slot map is exactly quadratic in the metric, which makes
    /// the two-point form an identity rather than a quotient. A symmetric
    /// answer here is evidence of that exactness; it is not imposed by any
    /// line of code.
    #[test]
    fn the_frozen_second_order_fock_blocks_satisfy_the_one_identity_that_can_fail() {
        for (label, molecule) in [
            ("water", water_molecule()),
            ("hydrogen sulfide", hydrogen_sulfide()),
        ] {
            let (state, options) = converged(&molecule);
            let density = state
                .electronic_state
                .density
                .as_ref()
                .expect("converged density")
                .clone();
            let reference = ReferenceDensities::Restricted(&density);
            let operators = MagneticOperators::build_with_frozen_fock(
                &state,
                &options,
                MagneticModel::LondonPhasePlusTmag,
                &reference,
            )
            .expect("F^(BB)_frozen");
            let frozen_fock = operators
                .frozen_fock
                .as_ref()
                .expect("build_with_frozen_fock must populate frozen_fock");

            // NON-VACUITY FIRST. An all-zero operator would satisfy every
            // assertion below, so the scale is established before anything is
            // compared against it.
            let scale = (0..3)
                .flat_map(|a| (0..3).map(move |b| (a, b)))
                .map(|(a, b)| frozen_fock.explicit[0][a][b].max_abs())
                .fold(0.0_f64, f64::max);
            assert!(
                scale > 1.0e-8,
                "{label}: F^(BB)_frozen is at the cancellation floor (max |F| = {scale:e}); \
                 every assertion below would pass vacuously"
            );
            let source_scale = (0..3)
                .flat_map(|a| (0..3).map(move |b| (a, b)))
                .map(|(a, b)| frozen_fock.kernel_source[0][a][b].max_abs())
                .fold(0.0_f64, f64::max);
            assert!(
                source_scale > 1.0e-8,
                "{label}: the pair-local kernel ARGUMENT P∘θ_αθ_β is at the floor \
                 ({source_scale:e}), so the half it stands for is not being exercised"
            );

            // THE IDENTITY. `E_x` is homogeneous quadratic in `P`.
            assert!(
                frozen_fock.exchange_homogeneity_residual <= 1.0e-10,
                "{label}: the exchange block violates Tr(F_x·P) = 2E_x by {:e} relative. \
                 F_x and E_x come from ONE production chain, so this is a statement about \
                 the slot map rather than about a step size — there is no finite difference \
                 in it",
                frozen_fock.exchange_homogeneity_residual
            );

            // THE SYMMETRY. See the doc comment: not imposed on the exchange
            // block, which runs at a different λ for each ordering.
            let mut worst_asymmetry = 0.0_f64;
            for a in 0..3 {
                for b in 0..3 {
                    for r in 0..frozen_fock.explicit[0][a][b].nrows() {
                        for c in 0..frozen_fock.explicit[0][a][b].ncols() {
                            worst_asymmetry = worst_asymmetry.max(
                                (frozen_fock.explicit[0][a][b][(r, c)]
                                    - frozen_fock.explicit[0][b][a][(r, c)])
                                    .abs(),
                            );
                        }
                    }
                }
            }
            assert!(
                worst_asymmetry <= 1.0e-10 * scale,
                "{label}: F^(αβ)_frozen ≠ F^(βα)_frozen by {worst_asymmetry:e} against a \
                 scale of {scale:e}. It is a second derivative in B, so it must be \
                 symmetric; on the exchange block the two orderings run at different λ, so \
                 an asymmetry here says the slot map is not exactly quadratic"
            );

            // `trace_against` combines the two published halves. Probed with a
            // DELIBERATELY non-symmetric kernel image, so a wrong sign, a
            // transposed index or a dropped term cannot cancel.
            let n = density.nrows();
            let mut probe = Matrix::zeros(n, n);
            for r in 0..n {
                for c in 0..n {
                    probe[(r, c)] = 0.5 + (r as f64) - 0.25 * (c as f64);
                }
            }
            // The LARGEST block, not a fixed one: on water the (x,y)
            // off-diagonal is a symmetry zero (MEASURED 3.4e-21), so a
            // hard-coded (0,1) failed the non-vacuity check below on a
            // component that is correctly zero rather than on a defect.
            let (pa, pb) = (0..3)
                .flat_map(|a| (0..3).map(move |b| (a, b)))
                .max_by(|&(a, b), &(c, d)| {
                    frozen_fock.explicit[0][a][b]
                        .max_abs()
                        .total_cmp(&frozen_fock.explicit[0][c][d].max_abs())
                })
                .expect("the 3x3 block index set is not empty");
            let combined = frozen_fock
                .trace_against(pa, pb, &[&density], &[&probe])
                .expect("one channel");
            let expected = trace_product(&frozen_fock.explicit[0][pa][pb], &density)
                - trace_product(&frozen_fock.kernel_source[0][pa][pb], &probe);
            assert_eq!(
                combined.to_bits(),
                expected.to_bits(),
                "{label}: trace_against is not the published combination of its two halves"
            );
            assert!(
                combined.abs() > 1.0e-10 * scale,
                "{label}: the trace_against probe on the LARGEST block ({pa},{pb}) returned \
                 {combined:e} against a scale of {scale:e}; a zero would make the bitwise \
                 comparison above pass for a method that returned a constant"
            );

            eprintln!(
                "{label}: max |F^(BB)_frozen| = {scale:.6e}, exchange Tr(F·P) = 2E residual \
                 = {:.3e}, (α,β) asymmetry = {worst_asymmetry:.3e}",
                frozen_fock.exchange_homogeneity_residual
            );
        }
    }

    /// The collinear open shell builds `F^{(BB)}_frozen` PER CHANNEL (open-shell Cotton-Mouton),
    /// and on the exact spin split `(P/2, P/2)` of a closed shell the two
    /// channel blocks are the restricted block: the channel pair-local Fock
    /// is the shared one (zero magnetization, zero spin potential), the
    /// spin-free ACP and `T^mag` enter both identically, and the exchange
    /// block is linear in its density slot so `2·X(P/2) = X(P)`. The kernel
    /// arguments are `P/2 ∘ θθ` each, and `trace_against` on `(D/2, D/2)`
    /// with one image per channel is the restricted combination — checked
    /// on a probe, algebraically (the identity does not depend on what the
    /// image is).
    #[test]
    fn the_frozen_second_order_fock_of_a_split_closed_shell_is_the_restricted_one_per_channel() {
        let molecule = water_molecule();
        let (state, options) = converged(&molecule);
        let density = state
            .electronic_state
            .density
            .as_ref()
            .expect("converged density")
            .clone();
        let half = density.scaled(0.5);
        let model = MagneticModel::LondonPhasePlusTmag;
        let restricted = MagneticOperators::build_with_frozen_fock(
            &state,
            &options,
            model,
            &ReferenceDensities::Restricted(&density),
        )
        .expect("restricted frozen Fock");
        let split = MagneticOperators::build_with_frozen_fock(
            &state,
            &options,
            model,
            &ReferenceDensities::Unrestricted {
                alpha: &half,
                beta: &half,
            },
        )
        .expect("the per-channel frozen Fock on the split closed shell");
        let closed = restricted.frozen_fock.as_ref().expect("one block");
        let open = split.frozen_fock.as_ref().expect("two blocks");
        assert_eq!(closed.channels(), 1);
        assert_eq!(open.channels(), 2);
        let n = density.nrows();
        let mut worst_block = 0.0_f64;
        let mut worst_source = 0.0_f64;
        let mut scale = 0.0_f64;
        for a in 0..3 {
            for b in 0..3 {
                scale = scale.max(closed.explicit[0][a][b].max_abs());
                for channel in 0..2 {
                    for r in 0..n {
                        for c in 0..n {
                            worst_block = worst_block.max(
                                (open.explicit[channel][a][b][(r, c)]
                                    - closed.explicit[0][a][b][(r, c)])
                                    .abs(),
                            );
                            worst_source = worst_source.max(
                                (2.0 * open.kernel_source[channel][a][b][(r, c)]
                                    - closed.kernel_source[0][a][b][(r, c)])
                                    .abs(),
                            );
                        }
                    }
                }
            }
        }
        eprintln!(
            "split closed shell: |explicit^sigma - explicit| {worst_block:.3e} on {scale:.3e}, \
             |2 P^sigma theta theta - P theta theta| {worst_source:.3e}"
        );
        assert!(
            worst_block <= 1.0e-12 * scale,
            "{worst_block:.3e} on {scale:.3e}"
        );
        assert!(
            worst_source <= 1.0e-14 * density.max_abs(),
            "{worst_source:.3e}"
        );
        // The combination on a probe: (D/2, D/2) with the same image per
        // channel is the restricted trace with D and that image.
        let mut probe = Matrix::zeros(n, n);
        let mut image = Matrix::zeros(n, n);
        for r in 0..n {
            for c in 0..n {
                probe[(r, c)] = 0.5 + (r as f64) - 0.25 * (c as f64);
                image[(r, c)] = 0.1 * (r as f64) * (c as f64) - 0.3;
            }
        }
        let half_probe = probe.scaled(0.5);
        let closed_value = closed
            .trace_against(0, 2, &[&probe], &[&image])
            .expect("one channel");
        let open_value = open
            .trace_against(0, 2, &[&half_probe, &half_probe], &[&image, &image])
            .expect("two channels");
        assert!(
            (closed_value - open_value).abs() <= 1.0e-10 * closed_value.abs().max(1.0e-300),
            "trace_against: restricted {closed_value:e} vs split {open_value:e}"
        );
        assert!(
            open.trace_against(0, 2, &[&probe], &[&image]).is_err(),
            "a one-channel call on a two-channel object must be refused"
        );
    }

    /// `max_{αβ} |χ^A_αβ − χ^B_αβ| / max|χ^A|`.
    fn relative_tensor_difference(left: &[[f64; 3]; 3], right: &[[f64; 3]; 3]) -> f64 {
        let mut scale = 0.0_f64;
        let mut worst = 0.0_f64;
        for a in 0..3 {
            for b in 0..3 {
                scale = scale.max(left[a][b].abs());
                worst = worst.max((left[a][b] - right[a][b]).abs());
            }
        }
        worst / scale.max(1.0e-300)
    }

    fn format_tensor(chi: &[[f64; 3]; 3]) -> String {
        let mut out = String::new();
        for row in chi.iter() {
            out.push_str(&format!(
                "[{:+.6e} {:+.6e} {:+.6e}] ",
                row[0], row[1], row[2]
            ));
        }
        out
    }

    /// A reproducible real ANTISYMMETRIC probe of the right size.
    fn antisymmetric_probe(n: usize, seed: u64) -> Matrix {
        let mut matrix = Matrix::zeros(n, n);
        let mut state = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
        for r in 0..n {
            for c in (r + 1)..n {
                state = state
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                let value = ((state >> 11) as f64 / (1u64 << 53) as f64) - 0.5;
                matrix[(r, c)] = value;
                matrix[(c, r)] = -value;
            }
        }
        matrix
    }

    /// THE correction, and the design notes gate that had to be replaced to state it.
    ///
    /// Three things are asserted, in the order the module docs derive them:
    ///
    /// 1. the raw `K₁[A]` is **not** antisymmetric — design §8.2's "assert the
    ///    antisymmetry of `K₁[A]` ≤1e-12" fails, and by a wide margin, so the
    ///    failure is LOCKED IN as a measurement rather than left as a comment;
    /// 2. the projected production operator `Antisym(K₁[A]ᵀ)` is antisymmetric
    ///    (that is what closes the sector);
    /// 3. after the projection the transpose is exactly a GLOBAL SIGN, so
    ///    design §8.2's uncorrected `Φ + K₁[A]` gives the exchange contribution
    ///    to χ with the wrong sign — not a small perturbation of it.
    #[test]
    fn the_projected_exchange_kernel_closes_the_sector_and_the_transpose_is_a_sign() {
        let state = water();
        let n = state.ao_count;
        let a = antisymmetric_probe(n, 20_260_907);
        let raw = antisymmetric_exchange_kernel_raw(&state.scc_potential, &state.shell_charges, &a)
            .expect("raw kernel")
            .expect("the water fixture has the unified exchange enabled");
        let scale = raw.max_abs();
        assert!(
            scale > 1.0e-6,
            "the antisymmetric exchange kernel vanished ({scale:e}) — the imaginary sector would \
             have NO kernel at all, and design §8.1/8.2 adopt a non-zero one"
        );

        // (1) The raw kernel is NOT antisymmetric. Threshold: the symmetric
        //     part must exceed 1% of the operator's scale — the measured
        //     value on water is ~44%, so this locks in the falsification
        //     without pinning a number that basis changes would move.
        let mut symmetric_part = 0.0_f64;
        for r in 0..n {
            for c in 0..n {
                symmetric_part = symmetric_part.max((0.5 * (raw[(r, c)] + raw[(c, r)])).abs());
            }
        }
        assert!(
            symmetric_part / scale > 1.0e-2,
            "design §8.2 asks for Antisym(K1[A]) <= 1e-12; the measured symmetric part is \
             {symmetric_part:e} on a scale of {scale:e}. If this ever becomes small the design notes \
             gate is recoverable and this module's projection argument should be revisited"
        );
        println!(
            "design §8.2 antisymmetry gate FALSIFIED: |K1[A]| = {scale:.3e}, symmetric part \
             {symmetric_part:.3e} ({:.1}% of scale) — the raw trace-pairing kernel does not \
             close the anti-Hermitian sector, so the production operator projects",
            100.0 * symmetric_part / scale
        );

        // (2) The PRODUCTION operator is antisymmetric — the projection is
        //     what makes the sector closed.
        let projected =
            antisymmetric_exchange_kernel(&state.scc_potential, &state.shell_charges, &a)
                .expect("projected kernel")
                .expect("unified exchange present");
        let defect = antisymmetry_defect(&projected);
        // Threshold: 1e-14 relative — exact by construction, so this only
        // guards the construction itself.
        assert!(
            defect / scale <= 1.0e-14,
            "the projected kernel must be antisymmetric, defect {defect:e}"
        );
        assert!(
            projected.max_abs() > 1.0e-8,
            "the projection must not annihilate the operator"
        );

        // (3) AFTER the projection the transpose is a global sign: the
        //     projected K1[A]^T is exactly minus the projected K1[A].
        let raw_untransposed = crate::response::kernel::exchange_direct_kernel_general(
            &state.scc_potential,
            &state.shell_charges,
            &a,
        )
        .expect("K1")
        .expect("unified exchange present");
        let mut worst = 0.0_f64;
        for r in 0..n {
            for c in 0..n {
                let uncorrected = 0.5 * (raw_untransposed[(r, c)] - raw_untransposed[(c, r)]);
                worst = worst.max((projected[(r, c)] + uncorrected).abs());
            }
        }
        assert!(
            worst / scale <= 1.0e-14,
            "Antisym(K1[A]^T) must equal -Antisym(K1[A]), off by {worst:e}"
        );
        println!(
            "after projection the design §8.2 correction is a GLOBAL SIGN on the exchange \
             contribution to chi (|Antisym| = {:.3e})",
            projected.max_abs()
        );
    }

    /// The `LinearKernel` conformance property design §2.2 actually needs, and
    /// the one that should replace design §8.2's antisymmetry gate:
    /// self-adjointness of the projected kernel on the antisymmetric sector,
    /// `⟨B, K[A]⟩_F = ⟨A, K[B]⟩_F`.
    ///
    /// This is what makes the CG's `σ∘K̃` symmetric; without it the solver
    /// converges to the wrong fixed point (design §2.2 `CONV-METRIC`).
    #[test]
    fn the_projected_exchange_kernel_is_self_adjoint_on_the_antisymmetric_sector() {
        let state = water();
        let n = state.ao_count;
        let a = antisymmetric_probe(n, 11);
        let b = antisymmetric_probe(n, 4_242);
        let ka = antisymmetric_exchange_kernel(&state.scc_potential, &state.shell_charges, &a)
            .expect("K[A]")
            .expect("unified exchange");
        let kb = antisymmetric_exchange_kernel(&state.scc_potential, &state.shell_charges, &b)
            .expect("K[B]")
            .expect("unified exchange");
        let left = b.trace_product(&ka).expect("pairing");
        let right = a.trace_product(&kb).expect("pairing");
        let scale = left.abs().max(right.abs()).max(1.0e-300);
        println!(
            "kernel self-adjointness: <B,K[A]> = {left:e}, <A,K[B]> = {right:e} \
             (rel {:.3e})",
            (left - right).abs() / scale
        );
        // Threshold: 1e-10 relative. The two contractions run over the same
        // products in different orders, so f64 rounding is the only expected
        // difference; a genuine asymmetry is O(1).
        assert!(
            (left - right).abs() / scale <= 1.0e-10,
            "the projected imaginary-sector kernel is not self-adjoint: {left:e} vs {right:e}"
        );
    }

    /// Diagnostic probe: how far from antisymmetric is `K₁[A]`, for a random
    /// antisymmetric `A` and for the physically shaped `A = PS − SP`?
    #[test]
    fn probe_the_antisymmetry_of_the_exchange_kernel() {
        let state = water();
        let n = state.ao_count;
        let p = state
            .electronic_state
            .density
            .as_ref()
            .expect("density")
            .clone();
        let s = &state.scc_potential.overlap;
        let ps = p.mul(s).expect("PS");
        let sp = s.mul(&p).expect("SP");
        let commutator = ps.sub(&sp).expect("PS - SP");
        for (label, a) in [
            ("random", antisymmetric_probe(n, 20_260_907)),
            ("[P,S]", commutator),
        ] {
            let defect_in = antisymmetry_defect(&a);
            let k = crate::response::kernel::exchange_direct_kernel_general(
                &state.scc_potential,
                &state.shell_charges,
                &a,
            )
            .expect("K1")
            .expect("unified exchange");
            let scale = k.max_abs().max(1.0e-300);
            let defect = antisymmetry_defect(&k);
            let mut sym = 0.0_f64;
            let mut anti = 0.0_f64;
            for r in 0..n {
                for c in 0..n {
                    sym = sym.max((0.5 * (k[(r, c)] + k[(c, r)])).abs());
                    anti = anti.max((0.5 * (k[(r, c)] - k[(c, r)])).abs());
                }
            }
            println!(
                "PROBE {label}: |A| in-defect {defect_in:e}; |K1[A]| {scale:e}; \
                 antisym defect {defect:e} (rel {:.3e}); sym part {sym:e}, antisym part {anti:e}",
                defect / scale
            );
        }
    }

    /// The kernel refuses a SYMMETRIC argument rather than silently returning
    /// the wrong-sign operator: applying `K₁ᵀ` where `K₁` was meant is exactly
    /// the mistake this module exists to prevent, so the guard is typed.
    #[test]
    fn the_antisymmetric_kernel_refuses_a_symmetric_density() {
        let state = water();
        let n = state.ao_count;
        let mut symmetric = Matrix::zeros(n, n);
        symmetric[(0, 0)] = 1.0;
        let error =
            antisymmetric_exchange_kernel(&state.scc_potential, &state.shell_charges, &symmetric)
                .unwrap_err();
        // A statement about the CALLER's input, so InvalidInput, not a
        // deferral (design §15(h2)).
        assert!(
            matches!(error, GxtbError::InvalidInput(_)),
            "expected InvalidInput, got {error:?}"
        );
    }

    /// The anti-Hermitian silent set is a REGISTRY property, not a list.
    ///
    /// design §2.1 (as amended in a compliance review): the terms that
    /// vanish on `δP = iA` are exactly those classified
    /// `SymmetricDualPopulation`, `SpinPopulation` or `None`, and every
    /// `DensityBilinear` term (the exchange family) survives. Asserting it
    /// through `TermDescriptor::p_dependence` means a NEW term is classified
    /// once, in the registry, and cannot leak into the imaginary sector
    /// silently.
    #[test]
    fn the_imaginary_sector_kernel_is_exchange_only_by_registry_property() {
        use crate::integrals::registry::{PDependence, term_registry};
        let silent = antihermitian_silent_terms();
        let mut surviving = Vec::new();
        for term in term_registry() {
            let should_be_silent = matches!(
                term.p_dependence,
                PDependence::SymmetricDualPopulation
                    | PDependence::SpinPopulation
                    | PDependence::None
            );
            assert_eq!(
                silent.contains(&term.id),
                should_be_silent,
                "term {:?} ({:?}): silent-set membership disagrees with its registry \
                 p_dependence",
                term.id,
                term.p_dependence
            );
            if !should_be_silent {
                surviving.push(term.id);
            }
        }
        assert!(
            !surviving.is_empty(),
            "no term survives the anti-Hermitian projection — the imaginary CPSCF would have an \
             identically zero kernel"
        );
        for id in &surviving {
            let term = term_registry()
                .iter()
                .find(|t| &t.id == id)
                .expect("registry term");
            assert!(
                matches!(term.p_dependence, PDependence::DensityBilinear),
                "only DensityBilinear (exchange) may survive, {id:?} did not"
            );
        }
        println!(
            "imaginary sector: {} surviving term(s) {surviving:?}",
            surviving.len()
        );
    }

    /// The Langevin closed form has the right sign and scale: diamagnetism is
    /// NEGATIVE, and the `1/6c²` prefactor is ≈ 8.9e-6 per bohr².
    #[test]
    fn the_langevin_closed_form_is_negative_and_scales_with_r_squared() {
        let one = hydrogen_langevin_susceptibility(1.0);
        assert!(one < 0.0, "diamagnetic susceptibility must be negative");
        assert!(
            (one + 1.0 / (6.0 * SPEED_OF_LIGHT_AU * SPEED_OF_LIGHT_AU)).abs() < 1.0e-18,
            "prefactor drift"
        );
        // Hydrogen 1s: <r^2> = 3 a0^2 exactly.
        let hydrogen = hydrogen_langevin_susceptibility(3.0);
        assert!((hydrogen - 3.0 * one).abs() < 1.0e-18);
        println!("Langevin chi(H 1s, <r^2> = 3) = {hydrogen:.6e} a.u.");
    }

    /// **THE SIGN, decided by the object the oracle differentiates.**
    ///
    /// design §8.2 makes the finite-`B` complex-SCF oracle a shipping condition
    /// for the exchange sign of the imaginary sector. The oracle converges
    /// [`crate::magnetic::scf_complex::complex_unified_exchange`]'s Hamiltonian,
    /// so the operator that ACTUALLY acts on `δP = iA` in the energy the
    /// oracle differentiates is that routine's own Fock at the density `iA`:
    ///
    /// ```text
    ///   δF_x = F_x(S, iA) = i · K_true[A] ,   K_true real ANTIsymmetric
    /// ```
    ///
    /// (the imaginary channel is forced: `F_x(S, conj P) = conj F_x(S, P)` at
    /// real `S` and `F_x` is real-linear in `P`, so `F_x(S, iA)` is purely
    /// imaginary, and Hermiticity then makes its imaginary channel
    /// antisymmetric). This test compares `K_true` with BOTH readings of the
    /// §8.2 kernel — `Antisym(K₁[A]ᵀ)` (the correction) and `Antisym(K₁[A])`
    /// (design §8.2 as literally written) — and asserts which one the oracle
    /// selects. There is no third possibility: the two differ by a global
    /// sign.
    #[test]
    fn the_oracle_selects_the_transposed_exchange_kernel_sign() {
        let state = water();
        let potential = &state.scc_potential;
        let n = state.ao_count;
        let a = antisymmetric_probe(n, 20_260_915);

        // (1) The kernel design §8.2 prescribes, with the transpose correction.
        let corrected = antisymmetric_exchange_kernel(potential, &state.shell_charges, &a)
            .expect("K_anti")
            .expect("the water fixture has the unified exchange enabled");

        // (2) The operator the finite-B complex SCF actually applies.
        let truth = imaginary_sector_exchange_kernel(potential, &state.shell_charges, &a)
            .expect("K_x")
            .expect("unified exchange present");

        let scale = truth.max_abs().max(1.0e-300);
        let plus = truth.sub(&corrected).expect("shape").max_abs() / scale;
        let minus = truth.sub(&corrected.scaled(-1.0)).expect("shape").max_abs() / scale;
        let overlap_metric = corrected.trace_product(&truth).expect("pairing")
            / corrected
                .trace_product(&corrected)
                .expect("pairing")
                .abs()
                .max(1.0e-300);
        println!(
            "EXCHANGE SIGN (oracle-selected): |Im F_x(S, iA)| = {scale:.6e}; residual vs \
             +Antisym(K1[A]^T) = {plus:.3e}, vs -Antisym(K1[A]^T) = +Antisym(K1[A]) = \
             {minus:.3e}; projection <K_anti, K_x>/<K_anti, K_anti> = {overlap_metric:+.6}"
        );
        assert!(
            scale > 1.0e-8,
            "the complex exchange has no imaginary-sector action at all ({scale:e})"
        );
        // THE DECISION. The two candidates differ by a global sign, so the
        // discriminating statement is which residual is SMALLER — and by how
        // much. Measured on water: 1.455e-1 for `+K₁[A]ᵀ` against 1.968 for
        // `−K₁[A]ᵀ`, a factor of 13.5, and the projection of the true
        // operator on `K_anti` is POSITIVE. design §8.2's uncorrected
        // `Φ + K₁[A]` is therefore refuted by the oracle's own Hamiltonian.
        assert!(
            plus < 0.5 * minus,
            "the oracle does not select the transposed kernel: residual vs +K_anti {plus:e}, vs \
             -K_anti {minus:e}"
        );
        assert!(
            overlap_metric > 0.5,
            "the oracle's exchange operator must project POSITIVELY on Antisym(K1[A]^T); got \
             {overlap_metric}"
        );
        assert!(
            minus > 1.0,
            "the two sign candidates must be distinguishable ({minus:e})"
        );

        // The REMAINING residual is theory OPEN 15.8(a) — `stage + stageᵀ`
        // (the real-arithmetic K₁) against `stage + stage⋆` (the `ᵀ → †`
        // transliteration the complex Fock runs). §15.8 requires it to be
        // MEASURED before §8.2 ships; it is measured here, and it is NOT
        // small. The ceiling only guards a blow-up: the physics question is
        // recorded by the printed number, not settled by this bound.
        assert!(
            plus > 1.0e-3,
            "the stage⋆/stageᵀ gap has become negligible ({plus:e}); if that is real, design §8.2's \
             K1[A]^T and the shipped complex Fock agree and this module's two kernels can be \
             unified"
        );
        assert!(
            plus < 1.0,
            "the stage⋆/stageᵀ gap {plus:e} is larger than the operator itself"
        );
    }

    /// The kernel `χ` actually uses is SELF-ADJOINT on the antisymmetric
    /// sector — the property the CG needs (design §2.2 `CONV-METRIC`), asserted
    /// for the Hamiltonian's own operator and not only for the design notes's.
    #[test]
    fn the_hamiltonian_exchange_kernel_is_self_adjoint_on_the_antisymmetric_sector() {
        let state = water();
        let n = state.ao_count;
        let a = antisymmetric_probe(n, 13);
        let b = antisymmetric_probe(n, 9_871);
        let ka = imaginary_sector_exchange_kernel(&state.scc_potential, &state.shell_charges, &a)
            .expect("K[A]")
            .expect("unified exchange");
        let kb = imaginary_sector_exchange_kernel(&state.scc_potential, &state.shell_charges, &b)
            .expect("K[B]")
            .expect("unified exchange");
        let left = b.trace_product(&ka).expect("pairing");
        let right = a.trace_product(&kb).expect("pairing");
        let scale = left.abs().max(right.abs()).max(1.0e-300);
        println!(
            "Hamiltonian kernel self-adjointness: <B,K[A]> = {left:e}, <A,K[B]> = {right:e} \
             (rel {:.3e})",
            (left - right).abs() / scale
        );
        // Threshold: 1e-10 relative — the two contractions run over the same
        // products in a different order.
        assert!(
            (left - right).abs() / scale <= 1.0e-10,
            "the shipped imaginary-sector kernel is not self-adjoint: {left:e} vs {right:e}"
        );
        assert!(scale > 1.0e-8, "the pairing vanished; the gate is vacuous");
    }

    /// The exchange is EXACTLY quadratic in its metric slot, which is what
    /// makes [`ExchangeSlots`]'s polarization identity a derivation rather
    /// than a finite difference.
    ///
    /// Two independent statements, both exact in exact arithmetic:
    ///
    /// 1. HOMOGENEITY: `E_x(λS) = λ² E_x(S)` and `F_x(λS) = λ² F_x(S)`;
    /// 2. λ-INDEPENDENCE of the polarization quotient
    ///    `[Q(S+λΔ) − Q(S−λΔ)]/(2λ)` — if the map had a cubic term the
    ///    quotient would move with `λ`, and it is the quotient production
    ///    uses.
    #[test]
    fn the_exchange_slot_map_is_exactly_quadratic_in_the_metric() {
        let state = water();
        let potential = &state.scc_potential;
        let n = state.ao_count;
        let inputs = potential
            .unified_exchange_kernel_inputs(&state.shell_charges)
            .expect("exchange inputs");
        let density = ComplexMatrix::from_real(
            state
                .electronic_state
                .density
                .as_ref()
                .expect("density")
                .clone(),
        );
        let slots = ExchangeSlots {
            density: &density,
            inputs,
            ao_shell: &potential.ao_shell,
        };
        let metric = ComplexMatrix::from_real(potential.overlap.clone());
        let (base_energy, base_fock) = slots.eval(&metric).expect("E_x(S)");

        for factor in [2.0_f64, 3.5] {
            let (energy, fock) = slots.eval(&metric.scaled(factor)).expect("E_x(cS)");
            let energy_residual =
                (energy - factor * factor * base_energy).abs() / base_energy.abs().max(1.0e-300);
            let fock_residual = fock
                .re
                .sub(&base_fock.re.scaled(factor * factor))
                .expect("shape")
                .max_abs()
                / base_fock.re.max_abs().max(1.0e-300);
            println!(
                "exchange homogeneity at λ = {factor}: energy residual {energy_residual:.3e}, \
                 Fock residual {fock_residual:.3e}"
            );
            // Threshold: 1e-13 relative — the two evaluations differ only in
            // the order f64 rounds the same products.
            assert!(
                energy_residual <= 1.0e-13 && fock_residual <= 1.0e-13,
                "E_x is not homogeneous quadratic in S: {energy_residual:e} / {fock_residual:e}"
            );
        }

        // λ-independence of the polarization quotient, on BOTH directions the
        // magnetic assembly uses.
        //
        // NOTE, and it is a physical one rather than a test detail: the
        // ENERGY quotient along a purely IMAGINARY metric shift is
        // identically zero — that is theory (15.51), "no first-order exchange
        // energy at fixed real P", and it is asserted below rather than
        // worked around. The non-vacuous energy probe is therefore the REAL
        // direction (the `S^{(αβ)}` Pulay slot), and the imaginary direction
        // is probed on the FOCK, where it is exactly the `Φ_x^{(α)}` the
        // CPSCF right-hand side needs.
        let mut imaginary = ComplexMatrix::zeros(n, n);
        imaginary.im = antisymmetric_probe(n, 4_711);
        let mut real_shift = ComplexMatrix::zeros(n, n);
        real_shift.re = potential.overlap.scaled(0.37);

        let (zero_e, _) = slots
            .eval(&complex_axpy(&metric, &imaginary, 1.0))
            .expect("E_x(S + iΣ)");
        let (zero_e_down, _) = slots
            .eval(&complex_axpy(&metric, &imaginary, -1.0))
            .expect("E_x(S - iΣ)");
        let first_order = 0.5 * (zero_e - zero_e_down) / base_energy.abs().max(1.0e-300);
        println!(
            "theory (15.51): the first-order exchange energy along an IMAGINARY metric shift is \
             {first_order:.3e} (relative to E_x = {base_energy:.6e})"
        );
        // Threshold: 1e-15 relative. `E_x(conj S) = E_x(S)` at real `P` makes
        // this an exact cancellation of identical f64 words.
        assert!(
            first_order.abs() <= 1.0e-15,
            "theory (15.51) is violated: the exchange energy has a first-order response to an \
             imaginary metric shift ({first_order:e})"
        );

        for (label, delta, on_fock) in [
            ("real (Pulay slot)", &real_shift, false),
            ("imaginary (Φ_x slot)", &imaginary, true),
        ] {
            let mut quotients: Vec<f64> = Vec::new();
            let mut fock_quotients: Vec<Matrix> = Vec::new();
            for lambda in [0.25_f64, 1.0, 4.0] {
                let (up_e, up_f) = slots.eval(&complex_axpy(&metric, delta, lambda)).unwrap();
                let (down_e, down_f) = slots.eval(&complex_axpy(&metric, delta, -lambda)).unwrap();
                quotients.push(0.5 * (up_e - down_e) / lambda);
                fock_quotients.push(if on_fock {
                    complex_axpy(&up_f, &down_f, -1.0).scaled(0.5 / lambda).im
                } else {
                    complex_axpy(&up_f, &down_f, -1.0).scaled(0.5 / lambda).re
                });
            }
            let probe = if on_fock {
                fock_quotients[1].max_abs()
            } else {
                quotients[1].abs()
            };
            let energy_spread = quotients
                .iter()
                .map(|value| (value - quotients[1]).abs())
                .fold(0.0_f64, f64::max)
                / quotients[1].abs().max(1.0e-300);
            let fock_spread = fock_quotients
                .iter()
                .map(|value| value.sub(&fock_quotients[1]).expect("shape").max_abs())
                .fold(0.0_f64, f64::max)
                / fock_quotients[1].max_abs().max(1.0e-300);
            println!(
                "exchange polarization λ-independence [{label}]: probe {probe:.6e}, energy \
                 spread {energy_spread:.3e}, Fock spread {fock_spread:.3e} over λ ∈ \
                 {{0.25, 1, 4}}"
            );
            assert!(
                probe > 1.0e-10,
                "[{label}] the polarization quotient vanished ({probe:e}); the gate is vacuous"
            );
            // Threshold: 1e-11 relative. A cubic term would move the quotient
            // by O(λ²), i.e. by a factor of 256 across this λ range.
            assert!(
                fock_spread <= 1.0e-11,
                "[{label}] the Fock polarization quotient depends on λ ({fock_spread:e}), so the \
                 exchange slot map is NOT quadratic and the production identity would be a \
                 finite difference after all"
            );
            if !on_fock {
                assert!(
                    energy_spread <= 1.0e-11,
                    "[{label}] the energy polarization quotient depends on λ ({energy_spread:e})"
                );
            }
        }
    }

    /// The diagnostic exchange reading cannot reach production by accident.
    #[test]
    fn the_zero_antisymmetric_exchange_reading_is_refused_in_production() {
        assert_eq!(ExchangeAntisym::production(), ExchangeAntisym::TracePairing);
        ExchangeAntisym::production()
            .require_production()
            .expect("the production choice is admissible");
        assert!(ExchangeAntisym::Zero.require_production().is_err());
    }

    /// The shared body of design §8.2 gates (ii) and (iv): the analytic `χ`
    /// against the finite-`B` complex-SCF oracle, with Richardson
    /// arbitration, and the symmetry of the UNSYMMETRISED assembly.
    ///
    /// # The two error regimes, and where each gate belongs
    ///
    /// The signal a second difference has to resolve is
    /// `E(±h) − E(0) = −½χh²`, which for a water-sized `χ ≈ 1e-4` a.u. is
    /// **7.5e-11 Eh** at the design notes's suggested `h = 1e-3` — a few hundred ulp of a
    /// total energy of order 20 Eh. The measured step scan therefore shows
    /// TWO regimes, and this test reports both instead of picking one:
    ///
    /// - `h ≲ 5e-2`: the error GROWS as `h` shrinks (`∝ h⁻²`) — f64 round-off
    ///   in the energy difference. At `h = 1e-3` it is ~5e-6 relative, which
    ///   is still inside design §8.2 gate (ii)'s 1e-4, so the gate IS taken at
    ///   the design notes's own step;
    /// - `h ≳ 2e-1`: the error grows as `h²` — the genuine truncation of the
    ///   second difference. The RICHARDSON ARBITRATION (ratio in [3.5, 4.5])
    ///   is a statement about that truncation and is therefore taken there,
    ///   at `h = 8e-1` / `4e-1`, where it is non-vacuous.
    ///
    /// Asserting the 4× ratio at `h = 1e-3` would be asserting a property of
    /// round-off, which is why the arbitration step is chosen by measurement
    /// rather than inherited.
    fn chi_against_the_oracle(label: &str, molecule: &Molecule) {
        let (state, options) = converged(molecule);
        let model = MagneticModel::LondonPhasePlusTmag;
        let analytic = magnetizability(&state, &options, model, ExchangeAntisym::production())
            .expect("analytic chi");
        assert!(
            analytic.converged,
            "[{label}] the imaginary CPSCF did not converge: {:?}",
            analytic.warnings
        );
        analytic
            .provenance
            .require_analytic("chi")
            .expect("a converged chi is analytic");
        let scale = analytic
            .chi
            .iter()
            .flat_map(|row| row.iter())
            .fold(0.0_f64, |acc, value| acc.max(value.abs()));
        println!(
            "[{label}] analytic chi (a.u.) = {} | isotropic {:+.6e} | {:+.6e} cm^3/mol",
            format_tensor(&analytic.chi),
            analytic.isotropic(),
            analytic.isotropic() * CM3_PER_MOL_PER_AU
        );

        // design §8.2 gate (iv): the assembly is built with `α` the
        // Hellmann–Feynman index and `β` the response one, so its symmetry is
        // a THEOREM about the kernel's self-adjointness, asserted here.
        let residual = analytic.symmetry_residual();
        println!(
            "[{label}] chi symmetry residual (unsymmetrised assembly) = {residual:.3e} \
             ({:.3e} relative)",
            residual / scale
        );
        // Threshold: 1e-8 relative. The two orderings share every ingredient
        // except the order of a handful of contractions, plus the CPSCF's own
        // 1e-10 residual; a broken kernel adjoint is O(1).
        assert!(
            residual / scale <= 1.0e-8,
            "[{label}] chi_ab != chi_ba on the unsymmetrised assembly: {residual:e}"
        );
        assert!(
            scale > 1.0e-8,
            "[{label}] chi collapsed to {scale:e}; the gates would be vacuous"
        );

        // The step scan, which is what tells the two error regimes apart.
        let steps = [1.0e-3_f64, 1.0e-2, 5.0e-2, 2.0e-1, 4.0e-1, 8.0e-1];
        let mut tensors: Vec<[[f64; 3]; 3]> = Vec::with_capacity(steps.len());
        let mut scan = String::new();
        for step in steps {
            let oracle =
                finite_field_susceptibility_oracle(&state, &options, model, step).expect("oracle");
            scan.push_str(&format!(
                "h = {step:.1e}: rel {:.2e}; ",
                relative_tensor_difference(&analytic.chi, &oracle.chi)
            ));
            tensors.push(oracle.chi);
        }
        println!("[{label}] oracle step scan (|analytic - oracle| / |chi|) — {scan}");

        // design §8.2 gate (ii) AT the design notes'S OWN STEP, h = 1e-3.
        let at_spec_step = relative_tensor_difference(&analytic.chi, &tensors[0]);
        println!(
            "[{label}] GATE (ii) at h = 1e-3: |analytic - oracle|/|chi| = {at_spec_step:.3e} \
             (threshold 1e-4)"
        );
        assert!(
            at_spec_step <= 1.0e-4,
            "[{label}] the analytic chi differs from the h = 1e-3 oracle by {at_spec_step:e}"
        );

        // RICHARDSON ARBITRATION — and the reason it has to be run at a LARGE
        // step. The scan above shows two regimes: below h ≈ 5e-2 the error
        // GROWS as h shrinks (it is f64 round-off in `E(±h) − E(0)`, which is
        // only 7.5e-11 Eh at h = 1e-3 on a total energy of order 20 Eh), and
        // above it the error grows as h² (the genuine truncation of the
        // second difference). A convergence-ratio test is a statement about
        // the TRUNCATION, so it is taken where the truncation dominates.
        let (coarse, fine) = (tensors[5], tensors[4]);
        let mut extrapolated = [[0.0_f64; 3]; 3];
        for a in 0..3 {
            for b in 0..3 {
                extrapolated[a][b] = (4.0 * fine[a][b] - coarse[a][b]) / 3.0;
            }
        }
        let error_coarse = relative_tensor_difference(&analytic.chi, &coarse);
        let error_fine = relative_tensor_difference(&analytic.chi, &fine);
        let error_rich = relative_tensor_difference(&analytic.chi, &extrapolated);
        let ratio = error_coarse / error_fine.max(f64::MIN_POSITIVE);
        println!(
            "[{label}] oracle chi (h = 8e-1) = {}",
            format_tensor(&coarse)
        );
        println!(
            "[{label}] GATE (ii) Richardson: error {error_coarse:.3e} at h = 8e-1, \
             {error_fine:.3e} at h/2, ratio {ratio:.4}; extrapolated residual {error_rich:.3e}"
        );
        assert!(
            (3.5..=4.5).contains(&ratio),
            "[{label}] the oracle does not converge to the analytic chi at the O(h^2) rate: \
             error ratio {ratio} outside [3.5, 4.5] (errors {error_coarse:e} / {error_fine:e}). \
             The two sides are then not the second derivative of one and the same energy"
        );
        // Non-vacuity of the arbitration: at h = 8e-1 the truncation must be
        // well above the round-off floor the small-step end of the scan sits
        // at, or the ratio would be measuring noise.
        assert!(
            error_coarse > 10.0 * relative_tensor_difference(&analytic.chi, &tensors[2]),
            "[{label}] the arbitration step is not truncation-dominated ({error_coarse:e} vs a \
             floor of {:e}); the convergence ratio would be a measurement of round-off",
            relative_tensor_difference(&analytic.chi, &tensors[2])
        );
        // design §8.2 gate (ii): 1e-4 relative, on the extrapolate too.
        assert!(
            error_rich <= 1.0e-4,
            "[{label}] the Richardson-extrapolated oracle differs from the analytic chi by \
             {error_rich:e} (threshold 1e-4)"
        );
    }

    /// design §8.2 gates (ii) + (iv) on WATER.
    #[test]
    fn the_analytic_chi_matches_the_finite_field_oracle_on_water() {
        chi_against_the_oracle("water", &water_molecule());
    }

    /// design §8.2 gates (ii) + (iv) on HYDROGEN SULFIDE — a heavier centre
    /// with `d`-type shells, so the London moments and the diatomic-frame
    /// transform are exercised at `l = 2`.
    #[test]
    fn the_analytic_chi_matches_the_finite_field_oracle_on_hydrogen_sulfide() {
        chi_against_the_oracle("H2S", &hydrogen_sulfide());
    }

    /// design §8.1's N1 net, at the level of `χ`: translating the molecule by
    /// `d` acts on every phased block as the diagonal gauge
    /// `D = diag(e^{iφ_μ})`, so `χ` must be INVARIANT.
    ///
    /// This is the gate that catches an unphased `S` in a `P S P` chain, a
    /// non-conjugate pair, or a forgotten projector phase — and, here, a
    /// `T^mag` whose two legs are referred to different points. The literal
    /// "shift the gauge origin" gate is vacuous (the origin cancels in a pair
    /// integral), which is why the design notes replaces it with the translation.
    #[test]
    fn chi_is_invariant_under_a_rigid_translation() {
        let model = MagneticModel::LondonPhasePlusTmag;
        let reference = water_molecule();
        let (state, options) = converged(&reference);
        let base =
            magnetizability(&state, &options, model, ExchangeAntisym::production()).expect("chi");
        let displacement = [0.37, -1.21, 0.83];
        let translated = Molecule::new(
            reference
                .atoms()
                .iter()
                .map(|atom| crate::molecule::Atom {
                    atomic_number: atom.atomic_number,
                    position: [
                        atom.position[0] + displacement[0],
                        atom.position[1] + displacement[1],
                        atom.position[2] + displacement[2],
                    ],
                })
                .collect(),
            0,
        )
        .expect("translated water");
        let (moved_state, moved_options) = converged(&translated);
        let moved = magnetizability(
            &moved_state,
            &moved_options,
            model,
            ExchangeAntisym::production(),
        )
        .expect("chi(translated)");
        let error = relative_tensor_difference(&base.chi, &moved.chi);
        println!(
            "GATE (i) N1: chi at the origin   = {}",
            format_tensor(&base.chi)
        );
        println!(
            "GATE (i) N1: chi translated by {displacement:?} = {} | relative change \
             {error:.3e} (threshold 1e-8)",
            format_tensor(&moved.chi)
        );
        // Non-vacuity: the phase table itself MOVES under the translation, so
        // the invariance is a cancellation and not an identity on the inputs.
        let theta_before = LondonPhase::new(
            &state.scc_potential,
            [0.0, 0.0, 1.0],
            LondonPhaseModel::PairMidpoint,
        )
        .expect("phase")
        .angle
        .max_abs();
        let theta_after = LondonPhase::new(
            &moved_state.scc_potential,
            [0.0, 0.0, 1.0],
            LondonPhaseModel::PairMidpoint,
        )
        .expect("phase")
        .angle
        .max_abs();
        println!("GATE (i) N1: max |theta| moves {theta_before:.3e} -> {theta_after:.3e}");
        assert!(
            (theta_after - theta_before).abs() > 0.1 * theta_before,
            "the translation barely moves the pair phase ({theta_before:e} -> {theta_after:e}); \
             the invariance gate would be vacuous"
        );
        // design §8.1 N1: 1e-8 relative.
        assert!(
            error <= 1.0e-8,
            "chi is not invariant under a rigid translation: {error:e}"
        );
    }

    /// design §8.2 gate (iii): the ONE-CENTRE closed form
    /// `χ_iso = −(1/6c²) Σ_i f_i ⟨r²⟩_i`, the Langevin value — and the
    /// NON-VACUITY check on the declared `T^mag` extension.
    ///
    /// A single centre has `R_μν = 0`, so the pair phase `θ` vanishes
    /// identically: the metric response, the `S^{(BB)}` Pulay term, the
    /// pair-local frozen second order, the ACP phase legs and the whole
    /// exchange slot derivative are all EXACTLY zero, and the CPSCF
    /// right-hand side reduces to `−(1/2c)⟨occ|M_α|virt⟩`, which vanishes for
    /// an s-occupied atom because `L` does not connect different `l`. What is
    /// left is the Langevin block of `T^mag` and nothing else — so the closed
    /// form is a verification OF THE ADDED TERM, and with
    /// [`MagneticModel::LondonPhaseInheritance`] the same system must give
    /// `χ ≡ 0`, which is asserted alongside.
    #[test]
    fn the_one_centre_chi_is_the_langevin_closed_form() {
        // Helium: one centre, closed shell, `1s²`.
        let atom = Molecule::new(
            vec![crate::molecule::Atom {
                atomic_number: 2,
                position: [0.0, 0.0, 0.0],
            }],
            0,
        )
        .expect("He");
        let (state, options) = converged(&atom);
        let chi = magnetizability(
            &state,
            &options,
            MagneticModel::LondonPhasePlusTmag,
            ExchangeAntisym::production(),
        )
        .expect("chi(He)");

        // `Σ_i f_i ⟨r²⟩_i = Tr(P Σ_k ⟨r_k r_k⟩)` about the (single) centre.
        let seconds = pair_midpoint_second_moments(&state.scc_potential).expect("second moments");
        let density = state
            .electronic_state
            .density
            .as_ref()
            .expect("density")
            .clone();
        let mut mean_square = 0.0;
        for k in 0..3 {
            for r in 0..density.nrows() {
                for c in 0..density.ncols() {
                    mean_square += density[(r, c)] * seconds[k][k][(r, c)];
                }
            }
        }
        let closed_form = hydrogen_langevin_susceptibility(mean_square);
        let isotropic = chi.isotropic();
        let relative = (isotropic - closed_form).abs() / closed_form.abs();
        println!(
            "GATE (iii): He chi = {} | isotropic {isotropic:+.9e} vs -<r^2>/6c^2 \
             {closed_form:+.9e} (sum f_i <r^2>_i = {mean_square:.9e} bohr^2), relative \
             {relative:.3e}",
            format_tensor(&chi.chi)
        );
        assert!(
            mean_square > 0.1,
            "an implausible one-centre <r^2> = {mean_square:e}"
        );
        // design §8.2 gate (iii): 1e-12 relative. Both sides are closed forms of
        // the same contracted moments, so only f64 rounding separates them.
        assert!(
            relative <= 1.0e-12,
            "the one-centre Langevin closed form is off by {relative:e}"
        );
        assert!(isotropic < 0.0, "a closed-shell atom must be diamagnetic");

        // WITHOUT the declared extension the same system has chi identically
        // zero — the gate fails identically, which is the point of the magnetic model extension.
        let bare = magnetizability(
            &state,
            &options,
            MagneticModel::LondonPhaseInheritance,
            ExchangeAntisym::production(),
        )
        .expect("chi(He, phase inheritance only)");
        let bare_scale = bare
            .chi
            .iter()
            .flat_map(|row| row.iter())
            .fold(0.0_f64, |acc, value| acc.max(value.abs()));
        println!(
            "GATE (iii) non-vacuity: WITHOUT T^mag the same atom gives |chi| = {bare_scale:.3e} \
             (with T^mag {:.3e})",
            isotropic.abs()
        );
        assert!(
            bare_scale <= 1.0e-18,
            "phase inheritance alone must give chi = 0 for one centre, got {bare_scale:e}"
        );
    }

    /// design §8.2 gate (vii): the `[experimental]` DIAGNOSTICS — H₂'s order of
    /// magnitude and the SIGN of benzene's anisotropy (the ring current).
    ///
    /// These are PRINTED, not gated, and the reason is the track-wide honesty
    /// note: g-xTB is not parameterized for magnetic response, `χ` here
    /// additionally depends on the DECLARED extension `T^mag`, and the
    /// valence-only q-vSZP basis has no Gaussian cusp. What IS asserted is
    /// the only thing a functional-form track can assert — that the numbers
    /// are diamagnetic and finite — with the literature values reported
    /// beside them so the reader can judge the gap rather than be told it is
    /// acceptable.
    ///
    /// Literature `[experimental]`: `χ(H₂) ≈ −4.0e-6 cm³/mol`; benzene is
    /// strongly ANISOTROPIC with `χ_⊥ (out of plane)` much more negative than
    /// `χ_∥`, i.e. `Δχ = χ_∥ − χ_⊥ > 0` — the ring-current signature.
    #[test]
    fn chi_diagnostics_for_h2_and_benzene() {
        let model = MagneticModel::LondonPhasePlusTmag;

        // H₂ at its g-xTB-ish bond length (1.4 bohr), along z.
        let h2 = Molecule::new(
            vec![
                crate::molecule::Atom {
                    atomic_number: 1,
                    position: [0.0, 0.0, -0.7],
                },
                crate::molecule::Atom {
                    atomic_number: 1,
                    position: [0.0, 0.0, 0.7],
                },
            ],
            0,
        )
        .expect("H2");
        let (state, options) = converged(&h2);
        let chi = magnetizability(&state, &options, model, ExchangeAntisym::production())
            .expect("chi(H2)");
        let molar = chi.isotropic() * CM3_PER_MOL_PER_AU;
        println!(
            "DIAGNOSTIC [experimental] H2: chi = {} | isotropic {:+.6e} a.u. = {molar:+.4e} \
             cm^3/mol (literature -4.0e-6 cm^3/mol; ratio {:.3})",
            format_tensor(&chi.chi),
            chi.isotropic(),
            molar / -4.0e-6
        );
        assert!(
            chi.isotropic() < 0.0 && chi.isotropic().is_finite(),
            "H2 must come out diamagnetic and finite"
        );

        // Benzene: the ring-current anisotropy sign.
        let benzene = crate::validation_cases::benzene();
        let (state, options) = converged(&benzene);
        let chi = magnetizability(&state, &options, model, ExchangeAntisym::production())
            .expect("chi(benzene)");
        // The ring normal is the eigenvector of the most negative eigenvalue
        // for a real ring current; the fixture's own plane is read off the
        // geometry instead of assumed, by taking the axis whose chi is most
        // negative and reporting the other two.
        let diagonal = [chi.chi[0][0], chi.chi[1][1], chi.chi[2][2]];
        let perpendicular = diagonal.iter().cloned().fold(f64::INFINITY, f64::min);
        let parallel = 0.5 * (diagonal.iter().sum::<f64>() - perpendicular);
        let anisotropy = parallel - perpendicular;
        println!(
            "DIAGNOSTIC [experimental] benzene: chi = {} | isotropic {:+.6e} a.u. = {:+.4e} \
             cm^3/mol; chi_perp {perpendicular:+.6e}, chi_par {parallel:+.6e}, anisotropy \
             chi_par - chi_perp = {anisotropy:+.6e} a.u. = {:+.4e} cm^3/mol (ring current \
             expects > 0)",
            format_tensor(&chi.chi),
            chi.isotropic(),
            chi.isotropic() * CM3_PER_MOL_PER_AU,
            anisotropy * CM3_PER_MOL_PER_AU
        );
        assert!(
            chi.isotropic() < 0.0 && chi.isotropic().is_finite(),
            "benzene must come out diamagnetic and finite"
        );
    }

    /// The diagnostic exchange reading and the OPEN-SHELL reference are both
    /// refused BY NAME rather than silently answered with the restricted
    /// trace-pairing number.
    #[test]
    fn the_refused_susceptibility_routes_are_named() {
        let state = water();
        let options = GeneratedScfOptions::default();
        let error = magnetizability(
            &state,
            &options,
            MagneticModel::LondonPhasePlusTmag,
            ExchangeAntisym::Zero,
        )
        .unwrap_err();
        assert!(
            matches!(error, GxtbError::InvalidInput(ref message) if message.contains("Zero")),
            "expected the test-only reading to be refused, got {error:?}"
        );
        let error = finite_field_susceptibility_oracle(
            &state,
            &options,
            MagneticModel::LondonPhasePlusTmag,
            -1.0,
        )
        .unwrap_err();
        assert!(matches!(error, GxtbError::InvalidInput(_)), "{error:?}");
    }

    /// CH₃ radical (bohr, doublet) — the crate's standard open-shell
    /// response fixture.
    fn methyl_radical() -> Molecule {
        Molecule::with_charge_and_multiplicity(
            vec![
                crate::molecule::Atom {
                    atomic_number: 6,
                    position: [0.02, -0.01, 0.06],
                },
                crate::molecule::Atom {
                    atomic_number: 1,
                    position: [2.05, 0.11, -0.04],
                },
                crate::molecule::Atom {
                    atomic_number: 1,
                    position: [-1.00, 1.76, 0.02],
                },
                crate::molecule::Atom {
                    atomic_number: 1,
                    position: [-1.06, -1.73, -0.01],
                },
            ],
            0,
            2,
        )
        .expect("CH3")
    }

    /// The OH radical (bohr, doublet): a two-centre open shell with a
    /// partially filled `π` shell, i.e. an occupied–virtual pair the
    /// paramagnetic `L·B` couples at a small gap — the fixture that
    /// exercises the per-spin metric gauge hardest.
    fn hydroxyl_radical() -> Molecule {
        Molecule::with_charge_and_multiplicity(
            vec![
                crate::molecule::Atom {
                    atomic_number: 8,
                    position: [0.10, -0.05, 0.02],
                },
                crate::molecule::Atom {
                    atomic_number: 1,
                    position: [0.35, 0.60, 1.78],
                },
            ],
            0,
            2,
        )
        .expect("OH")
    }

    /// Translate every atom of `molecule` by `displacement`, keeping charge
    /// and multiplicity (the development record lesson: `Molecule::new` drops both, and a
    /// translated RADICAL rebuilt through it is silently a closed shell).
    fn translated(molecule: &Molecule, displacement: [f64; 3]) -> Molecule {
        Molecule::with_charge_and_multiplicity(
            molecule
                .atoms()
                .iter()
                .map(|atom| crate::molecule::Atom {
                    atomic_number: atom.atomic_number,
                    position: [
                        atom.position[0] + displacement[0],
                        atom.position[1] + displacement[1],
                        atom.position[2] + displacement[2],
                    ],
                })
                .collect(),
            molecule.total_charge(),
            molecule.spin_multiplicity(),
        )
        .expect("translated molecule")
    }

    /// A solver configuration tight enough that two routes to the same `χ`
    /// differ by their arithmetic and not by their stopping residual.
    fn tight_solver() -> ResponseSolverConfig {
        ResponseSolverConfig {
            tolerance: 1.0e-13,
            accept_residual: 1.0e-11,
            ..ResponseSolverConfig::default()
        }
    }

    /// GATE (a) of the open-shell wave: a CLOSED-SHELL molecule run through
    /// the UNRESTRICTED engine — the RHF density split as `(P/2, P/2)`, the
    /// RHF Fock in both channels, `N/2` electrons each — reproduces the
    /// restricted `χ` to `1e-10` relative.
    ///
    /// This is the gate that pins every per-spin factor at once: the `2` on
    /// each channel's exchange (`2·Im F_x(S, iA/2) = Im F_x(S, iA)`), the
    /// `f = 1` occupations against the restricted `f = 2`, the spin-free
    /// operators entering both channels, and the frozen legs summed over the
    /// channels. A wrong factor anywhere is O(1), not 1e-10.
    #[test]
    fn the_unrestricted_engine_reproduces_the_restricted_chi_on_a_closed_shell() {
        let model = MagneticModel::LondonPhasePlusTmag;
        let config = tight_solver();
        for (label, molecule) in [("water", water_molecule()), ("H2S", hydrogen_sulfide())] {
            let (state, options) = converged(&molecule);
            assert!(
                state.unrestricted_scf.is_none(),
                "[{label}] a restricted fixture"
            );
            let restricted = magnetizability_with_config(
                &state,
                &options,
                model,
                ExchangeAntisym::production(),
                &config,
            )
            .expect("restricted chi");
            assert_eq!(restricted.reference, MagnetizabilityReference::Restricted);

            let density = state.electronic_state.density.as_ref().expect("density");
            let fock = state.electronic_state.fock.as_ref().expect("Fock");
            let electrons = state
                .electronic_state
                .electron_count
                .expect("electron count");
            assert_eq!(
                electrons % 2,
                0,
                "[{label}] a closed shell has an even electron count"
            );
            let half = density.scaled(0.5);
            let channel = SpinChannelReference {
                density: &half,
                fock,
                electrons: electrons / 2,
            };
            let doubled = magnetizability_unrestricted_channels(
                &state,
                &options,
                model,
                ExchangeAntisym::production(),
                &config,
                channel,
                channel,
            )
            .expect("chi through the unrestricted engine");
            assert!(doubled.converged, "[{label}] {:?}", doubled.warnings);
            assert_eq!(
                doubled.reference,
                MagnetizabilityReference::Unrestricted {
                    alpha_electrons: electrons / 2,
                    beta_electrons: electrons / 2,
                }
            );
            let error = relative_tensor_difference(&restricted.chi, &doubled.chi);
            let scale = restricted
                .chi
                .iter()
                .flat_map(|row| row.iter())
                .fold(0.0_f64, |acc, value| acc.max(value.abs()));
            println!(
                "[{label}] GATE (a) closed-shell limit: restricted chi = {} | unrestricted \
                 engine at (P/2, P/2) = {} | relative difference {error:.3e} (threshold 1e-10)",
                format_tensor(&restricted.chi),
                format_tensor(&doubled.chi)
            );
            assert!(scale > 1.0e-8, "[{label}] chi collapsed to {scale:e}");
            assert!(
                error <= 1.0e-10,
                "[{label}] the unrestricted engine does not reduce to the restricted chi: \
                 {error:e}"
            );
        }
    }

    /// The H₂O⁺ doublet (²B₁): a non-degenerate open shell on the water
    /// geometry — the second N1 fixture beside CH₃.
    fn water_cation() -> Molecule {
        Molecule::with_charge_and_multiplicity(water_molecule().atoms().to_vec(), 1, 2)
            .expect("H2O+ doublet")
    }

    /// The OH doublet has NO finite magnetizability, and the per-spin route
    /// says so by name rather than answering.
    ///
    /// Its ground state is ²Π: the β channel holds one of two degenerate `π`
    /// orbitals, and the imaginary rotation `π_x → π_x + it·π_y` within that
    /// shell is the orbital angular momentum of the state — a direction along
    /// which the energy is FLAT at second order (the orbital Zeeman effect of
    /// a ²Π state is FIRST order in `B`). In the anti-Hermitian sector this
    /// is a zero-curvature direction of `D + K̃`, and the solver's own
    /// indefiniteness guard (design §2.2, `IndefiniteStrategy::Refuse`) finds
    /// it and refuses, naming the β rotation and bounding `λ_min` at
    /// round-off. Measured: `λ_min ≤ −3.9e-16 Eh`, the β MO 2 → 3 rotation.
    /// That refusal IS the correct answer — a Richardson-clean `χ` for this
    /// reference would be the second derivative of a function that is not
    /// twice differentiable at `B = 0` — so this test PINS it: the radical
    /// the open-shell wave named as an N1 fixture is one on which N1 cannot
    /// be measured, and the reason is typed.
    #[test]
    fn the_hydroxyl_doublet_is_refused_as_a_non_minimum_of_the_imaginary_sector() {
        let (state, options) = converged(&hydroxyl_radical());
        assert!(
            state.unrestricted_scf.is_some(),
            "OH must converge an unrestricted SCF"
        );
        let error = magnetizability(
            &state,
            &options,
            MagneticModel::LondonPhasePlusTmag,
            ExchangeAntisym::production(),
        )
        .unwrap_err();
        let GxtbError::InvalidInput(message) = &error else {
            panic!("expected the solver's indefiniteness refusal, got {error:?}");
        };
        assert!(
            message.contains("NOT A MINIMUM") && message.contains("uhf"),
            "the refusal must name the indefinite direction of the per-spin solve: {message}"
        );
        assert!(
            message.contains("β MO band") || message.contains("beta MO band"),
            "the refusal must name the spin channel of the flat direction: {message}"
        );
        println!("OH doublet: chi refused by name — {message}");
    }

    /// GATES (b) and (c) of the open-shell wave, on the CH₃ and H₂O⁺ doublets
    /// (both non-degenerate; the OH doublet is pinned as a refusal above): N1
    /// rigid-translation covariance of the UHF `χ` to `1e-8` relative, and
    /// `χ_αβ = χ_βα` ASSERTED on the unsymmetrised per-spin assembly.
    #[test]
    fn the_open_shell_chi_is_translation_invariant_and_symmetric() {
        let model = MagneticModel::LondonPhasePlusTmag;
        let displacement = [0.37, -1.21, 0.83];
        for (label, molecule) in [("CH3", methyl_radical()), ("H2O+", water_cation())] {
            let (state, options) = converged(&molecule);
            assert!(
                state.unrestricted_scf.is_some(),
                "[{label}] the fixture must converge an unrestricted SCF or the gate is vacuous"
            );
            let base = magnetizability(&state, &options, model, ExchangeAntisym::production())
                .expect("UHF chi");
            assert!(base.converged, "[{label}] {:?}", base.warnings);
            base.provenance.require_analytic("chi").expect("analytic");
            let MagnetizabilityReference::Unrestricted {
                alpha_electrons,
                beta_electrons,
            } = base.reference
            else {
                panic!(
                    "[{label}] expected an unrestricted reference, got {:?}",
                    base.reference
                );
            };
            assert_eq!(alpha_electrons, beta_electrons + 1, "[{label}] a doublet");
            let scale = base
                .chi
                .iter()
                .flat_map(|row| row.iter())
                .fold(0.0_f64, |acc, value| acc.max(value.abs()));
            assert!(scale > 1.0e-8, "[{label}] chi collapsed to {scale:e}");

            // GATE (c): symmetry, asserted.
            let residual = base.symmetry_residual();
            println!(
                "[{label}] UHF chi (a.u.) = {} | isotropic {:+.6e} = {:+.4e} cm^3/mol | GATE (c) \
                 symmetry residual {residual:.3e} ({:.3e} relative, threshold 1e-8)",
                format_tensor(&base.chi),
                base.isotropic(),
                base.isotropic() * CM3_PER_MOL_PER_AU,
                residual / scale
            );
            assert!(
                residual / scale <= 1.0e-8,
                "[{label}] chi_ab != chi_ba on the unsymmetrised UHF assembly: {residual:e}"
            );

            // GATE (b): N1 on the radical. The multiplicity travels with the
            // translated molecule (see `translated`).
            let moved_molecule = translated(&molecule, displacement);
            let (moved_state, moved_options) = converged(&moved_molecule);
            assert!(
                moved_state.unrestricted_scf.is_some(),
                "[{label}] translated radical"
            );
            let moved = magnetizability(
                &moved_state,
                &moved_options,
                model,
                ExchangeAntisym::production(),
            )
            .expect("UHF chi (translated)");
            assert!(moved.converged, "[{label}] {:?}", moved.warnings);
            let error = relative_tensor_difference(&base.chi, &moved.chi);
            // Non-vacuity: the pair phase itself moves.
            let theta_before = LondonPhase::new(
                &state.scc_potential,
                [0.0, 0.0, 1.0],
                LondonPhaseModel::PairMidpoint,
            )
            .expect("phase")
            .angle
            .max_abs();
            let theta_after = LondonPhase::new(
                &moved_state.scc_potential,
                [0.0, 0.0, 1.0],
                LondonPhaseModel::PairMidpoint,
            )
            .expect("phase")
            .angle
            .max_abs();
            println!(
                "[{label}] GATE (b) N1: chi translated by {displacement:?} = {} | relative change \
                 {error:.3e} (threshold 1e-8); max |theta| {theta_before:.3e} -> {theta_after:.3e}",
                format_tensor(&moved.chi)
            );
            assert!(
                (theta_after - theta_before).abs() > 0.1 * theta_before,
                "[{label}] the translation barely moves the pair phase; the gate would be vacuous"
            );
            assert!(
                error <= 1.0e-8,
                "[{label}] the UHF chi is not invariant under a rigid translation: {error:e}"
            );
        }
    }

    /// GATE (d) of the open-shell wave: the analytic per-spin `χ` against the
    /// finite-`B` COMPLEX UHF SCF oracle on the CH₃ doublet, with the same
    /// step scan and Richardson arbitration as the closed-shell fixtures
    /// (`chi_against_the_oracle`). The oracle dispatches to
    /// `magnetic_field_unrestricted_scf` on its own, so this is the
    /// end-to-end check that the per-spin assembly is the second derivative
    /// of the SHIPPED open-shell finite-`B` energy — including the exchange
    /// combination `2(E_x[P^α] + E_x[P^β])` and the spin-Zeeman exclusion.
    #[test]
    fn the_analytic_open_shell_chi_matches_the_finite_field_uhf_oracle_on_methyl() {
        let molecule = methyl_radical();
        let (state, _) = converged(&molecule);
        assert!(
            state.unrestricted_scf.is_some(),
            "the CH3 fixture must converge an unrestricted SCF or this gate is the closed-shell one"
        );
        chi_against_the_oracle("CH3 (UHF)", &molecule);
    }

    /// The geometry gradient of `χ` is a TYPED, stage-named refusal on both
    /// references — never a silent zero.
    #[test]
    fn the_chi_geometry_gradient_is_a_typed_refusal() {
        let state = water();
        let options = GeneratedScfOptions::default();
        let error =
            magnetizability_geometry_gradient(&state, &options, MagneticModel::LondonPhasePlusTmag)
                .unwrap_err();
        let GxtbError::NotImplemented { stage, feature } = &error else {
            panic!("expected a typed refusal, got {error:?}");
        };
        assert!(
            stage.starts_with("the imaginary response and magnetizability "),
            "unexpected stage {stage:?}"
        );
        assert!(feature.contains("d(chi)/dR"), "{feature}");
        println!("d(chi)/dR stays refused: stage {stage}");
    }

    /// A solver configuration that cannot converge in its iteration budget
    /// reaches the public result as `converged = false`, the `WARNING
    /// [cpscf]` line and `Provenance::Unconverged` — on the per-spin route
    /// too (design §2.2, §15(h)).
    #[test]
    fn an_unconverged_open_shell_solve_reaches_the_public_result() {
        let (state, options) = converged(&methyl_radical());
        // The iteration cap alone: `accept_residual` stays at its default so
        // that the one-iteration residual is ABOVE it (a residual between
        // `tolerance` and `accept_residual` is "loose convergence", which the
        // solver reports as converged = true with a warning — a different
        // contract, and not the one this test exercises).
        let starved = ResponseSolverConfig {
            max_iterations: 1,
            ..ResponseSolverConfig::default()
        };
        let chi = magnetizability_with_config(
            &state,
            &options,
            MagneticModel::LondonPhasePlusTmag,
            ExchangeAntisym::production(),
            &starved,
        )
        .expect("a starved solve is returned, not refused");
        assert!(
            !chi.converged,
            "one CG iteration cannot converge the imaginary CPSCF"
        );
        assert!(
            chi.warnings
                .iter()
                .any(|line| line.contains("WARNING [cpscf]")),
            "{:?}",
            chi.warnings
        );
        assert!(matches!(chi.provenance, Provenance::Unconverged { .. }));
        assert!(chi.provenance.require_analytic("chi").is_err());
    }

    /// The result type carries the whole reporting contract, and its symmetry
    /// residual measures the asymmetric assembly rather than hiding it.
    #[test]
    fn the_magnetizability_result_reports_convergence_and_asymmetry() {
        let chi = Magnetizability {
            chi: [[-1.0, 0.25, 0.0], [0.20, -2.0, 0.0], [0.0, 0.0, -3.0]],
            model: MagneticModel::LondonPhasePlusTmag,
            exchange_antisym: ExchangeAntisym::TracePairing,
            reference: MagnetizabilityReference::Restricted,
            gauge_origin: [0.0; 3],
            converged: false,
            max_residual: 1.0e-7,
            warnings: vec!["WARNING [cpscf] loosely converged".to_string()],
            provenance: Provenance::Unconverged {
                residual: 1.0e-7,
                iterations: 500,
            },
        };
        assert!((chi.symmetry_residual() - 0.05).abs() < 1.0e-15);
        assert!((chi.isotropic() + 2.0).abs() < 1.0e-15);
        assert!(!chi.converged && !chi.warnings.is_empty());
        assert!(chi.provenance.require_analytic("chi").is_err());
    }
}
