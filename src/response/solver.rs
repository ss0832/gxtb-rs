// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! The unified linear-response solver (design §2.2, theory §2) — the unified response solver.
//!
//! # What the unified response solver is
//!
//! Before the unified response solver the crate had TWO conjugate-gradient loops for the coupled-
//! perturbed SCF: `hessian::cpscf::solve_cphf` (closed shell, Jacobi
//! preconditioned, in the f-weighted metric `2Σ f_i X_ai Y_ai`) and
//! `hessian::cpscf_uhf::UcphfSystem::solve` (open shell, plain CG in the
//! spin-summed f-metric), plus four hand-written `residual > 1e-6 → error`
//! checks at the call sites. This module is ONE generic solver over the
//! response field `S` ([`ResponseScalar`]: `f64` for molecular/Γ, `c64` for a
//! Bloch `(k+q, k)` pair), written in the general band-pair layout of
//! design §2.2 and instantiated today for the single-`k` molecular/Γ case. The
//! two legacy loops are kept as `#[cfg(test)]` references and the migration
//! is gated by EXACT equality (`f64::to_bits`) of the amplitudes they
//! produce against this solver — see the tests at the bottom.
//!
//! # Layout (design §2.2)
//!
//! ```text
//!   BandBlock<S>   { c (AO × band), eps, f }          f ∈ {0, f_max} exactly
//!   KPair<S>       { left = C(k+q), right = C(k), weight = w_k }
//!   AmpBlock<S>    { resonant: virt(k+q) × occ(k), antiresonant: Option<occ(k+q) × virt(k)> }
//!   Amplitude<S>   { blocks[spin][k] }                 the solver unknown (vo only)
//!   Rotation<S>    { occ_occ = −½ 𝔰_oo, amplitude }    the completed orbital rotation (§4/§5)
//!   ResponseSystem { pairs[spin][k], layout, coupling, parity, policy }
//! ```
//!
//! The antiresonant block is `Some` ONLY for `KCoupling::Bloch { q ≠ 0 }`
//! (the design notes trap 1); at `q = 0` it is `−conj(resonant)ᵀ` and is not stored, so
//! the density image is the Hermitian embedding
//! `δP = C (g∘U + h.c.) Cᴴ`. Integer-filled molecular references can evaluate
//! the same density with separate occupied and virtual coefficient blocks.
//!
//! # Metric (`CONV-METRIC`, theory §2, the signed metric/the bit-identity metric)
//!
//! `⟨X,Y⟩_g := Σ_s Σ_k w_k Σ_mn g_mn Re(conj(X_mn) Y_mn)` with the SIGNED
//! occupation difference `g_mn := f_n(k) − f_m(k+q)` ([`SignedOccupationMetric`]).
//! It is the only metric in which the kernel term is self-adjoint AND the
//! diagonal `g_mn (ε_m(k+q) − ε_n(k))` is positive on both blocks, so the
//! operator `A = D + K̃` is SPD and PCG applies. The metric also carries
//! [`SignedOccupationMetric::bilinear`] (no real part) for the `D(q)`/`E⁽³⁾`
//! contractions of later stages.
//!
//! **Bit identity at `f64`.** On the resonant block of a restricted
//! Γ system `g = f_max = 2`, while the legacy `inner_product_f` weighted each
//! element by `2·f_i = 4`; for the open shell `g = 1` versus the legacy
//! `2·f_i = 2`. Each is a UNIFORM factor of two, and IEEE-754 scaling by a
//! power of two is exact, so every CG ratio (`α_k = (r,z)/(p,Ap)`,
//! `β_k = (r,z)_new/(r,z)_old`) and therefore every iterate is bit-identical.
//! The tests assert the factor is a power of two (`old == 2·new` bitwise) and
//! then compare the amplitudes with `==`. The only quantity that is NOT a
//! ratio is the reported relative residual `‖r‖_g/‖b‖_g`: `√(2a)/√(2b)` and
//! `√a/√b` can differ in the last bits (two independent square-root
//! roundings), which is why the loop's convergence test — not the amplitudes
//! — is the one place a last-ulp difference could in principle be visible.
//! The migration tests measure that too and report it.
//!
//! # Jacobi preconditioner
//!
//! `M = D`, i.e. `z_mn = r_mn / Δε_mn` with the MAGNITUDE floored:
//! `z = r / sign(Δε)·max(|Δε|, floor)`. On the resonant block (`Δε > 0`) this
//! is exactly design §2.2's `r / max(|Δε|, floor)` and exactly the legacy
//! `apply_inverse_denominator`. On an antiresonant block (`Δε < 0`, `g < 0`,
//! The q-phased kernel) the SIGN must be kept: `⟨X, M X⟩_g = Σ g |Δε| |X|²` with an unsigned
//! `|Δε|` would be negative there, i.e. `M` would not be SPD in `⟨,⟩_g` and
//! PCG would not apply. This is a refinement of the design notes formula, not a
//! change of it, and it is invisible at `q = 0`.
//!
//! # Convergence-report policy (design §2.2, standing
//!
//! A solve NEVER silently returns a wrong result and never throws away a
//! finite one: (a) `residual ≤ tolerance` — converged, no warning;
//! (b) `tolerance < residual ≤ accept_residual` — `converged = true` with a
//! "loose convergence" warning; (c) `residual > accept_residual` or the
//! iteration cap with finite values — the amplitudes are RETURNED with
//! `converged = false` and a warning naming the residual, the iteration count
//! and the perturbation, with the fixed prefix [`WARNING_PREFIX`];
//! (d) non-finite or `!(residual ≤ divergence_factor)` — a typed error (there
//! is nothing to return). Consumers absorb the per-solve [`ResponseSolution`]
//! into a [`ResponseReport`] and carry `converged` + `warnings` in their own
//! result types.
//!
//! # Deferrals (typed refusals, design §15)
//!
//! The configurations a later stage owns refuse with
//! [`crate::error::GxtbError::NotImplemented`], which names that stage in a
//! `stage` FIELD; refusals about the STATE or the
//! caller's input stay `InvalidInput`.
//!
//! - `KCoupling::Bloch { q ≠ 0 }` / `BlochDk`: the k-stacked density image
//!   and the antiresonant block are the q-phased kernel.
//! - `IndefiniteStrategy::Minres` and the anti-Hermitian sector: the anti-Hermitian response sector.
//!   An actual indefinite curvature `⟨p, Ap⟩_g ≤ 0` under
//!   `IndefiniteStrategy::Refuse` is a different thing — a statement about
//!   the reference state, so an `InvalidInput`, not a deferral.
//! - Fractional occupations (metals, `kT > 0` filling) are NO LONGER a
//!   blanket refusal: metallic DFPT (theory §17) adds [`FermiDiracSmearing`],
//!   [`BandBlock::smeared`], the regularised occupation ratio
//!   [`FermiDiracSmearing::ratio`] and the Fermi-level shift
//!   [`occupation_response`]. [`BandBlock::new`] still refuses a fractional
//!   `f` — that constructor IS the integer-filling contract and the bit-parity
//!   fixtures ride on it — but a caller that owns the SCF's own occupations
//!   builds a [`BandBlock::smeared`] instead. Open-shell metals need one `μ`
//!   PER SPIN under two separately conserved particle numbers; the MOLECULAR
//!   half of that landed
//!   ([`crate::hessian::metallic::UnrestrictedSmearedState`], which does not
//!   route through `ResponseSystem`), and what stays a typed deferral here is
//!   the `ResponseSystem` form of it — [`occupation_response`] can express
//!   only one multiplier (open-shell metallic DFPT).

use std::fmt;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};

use faer::{Mat, c64};

use crate::error::{GxtbError, Result};
use crate::hessian::cpscf::OccVirtResponsePropagator;
use crate::hessian::cpscf_uhf::UcphfSystem;
use crate::matrix::{FAER_MATMUL_MIN_DIM, Matrix};
use crate::response::conventions::signed_occupation_metric;
use crate::response::perturbation::{KCoupling, OperatorParity, Provenance};
use crate::response::scalar::ResponseScalar;
use crate::response::solver_config::ResponseSolverConfig;

/// The fixed, searchable prefix of every convergence warning this solver and
/// its consumers emit (design §2.2, the convergence-reporting policy).
pub const WARNING_PREFIX: &str = "WARNING [cpscf]";

/// Breakdown guard of the CG loop: a curvature or a `(r, z)` below this
/// magnitude ends the iteration (the legacy `1.0e-300` guards, kept verbatim).
const BREAKDOWN: f64 = 1.0e-300;

/// Rayleigh quotient `⟨p, Ap⟩_g / ⟨p, p⟩_g` (Eh) that rounding does not tell
/// from zero: the orbital energies of the bare term are of order 1. The
/// quotient of a search direction bounds the lowest eigenvalue from above, so
/// below this the reference is flat along `p`, whatever the sign of the last
/// digit says.
pub(crate) const UNRESOLVED_CURVATURE: f64 = 1.0e-12;

/// Process-wide count of response solves that actually iterated (design §12 (response caching and streaming)).
static SOLVES_PERFORMED: AtomicU64 = AtomicU64::new(0);

/// How many response solves [`solve`] has run since the process started (or
/// since the last [`reset_solve_counter`]).
///
/// A DIAGNOSTIC, never a control input: no production path branches on it.
/// design §12 (response caching and streaming) asks for the reduction in the NUMBER of response solves to be
/// measured rather than asserted, and a pipeline-level count is the only
/// honest way to say "an `--ir` run now solves each `U^{(R)}` column once" —
/// the alternative, counting call sites by reading the code, is exactly the
/// claim-instead-of-measurement design §12 (the scaling measurement gate) forbids.
///
/// Counts every solve on every thread (relaxed ordering: the value is read
/// after the work it measures has been joined, so no happens-before is
/// needed beyond that join). A refused solve (anti-Hermitian sector, MINRES,
/// a screened denominator) is NOT counted — it never iterates.
pub fn solves_performed() -> u64 {
    SOLVES_PERFORMED.load(Ordering::Relaxed)
}

/// Zero [`solves_performed`]. For measurement scopes; concurrent solves on
/// other threads would be miscounted, so a caller that resets owns the
/// pipeline it is measuring.
pub fn reset_solve_counter() {
    SOLVES_PERFORMED.store(0, Ordering::Relaxed);
}

// ---------------------------------------------------------------------------
// Dense storage over the response field
// ---------------------------------------------------------------------------

/// [`ResponseScalar`] plus the dense matrix storage the solver needs.
///
/// The arithmetic field (`scalar.rs`, the response-framework foundation) deliberately says nothing
/// about storage. The solver, however, must run the closed-shell `f64` case
/// through the crate's [`Matrix`] — whose `mul` switches to the faer GEMM at a
/// fixed size — because that is what makes its density image and MO
/// projections bit-identical to the legacy propagator; a complex Bloch pair
/// uses [`faer::Mat`]. Hence an associated storage type per field.
///
/// The operations are exactly the ones the PCG loop performs: element access,
/// `+=` at an element, `a += scale·b` with a REAL scale, division by a REAL
/// denominator, a product, and the adjoint.
pub trait DenseField: ResponseScalar {
    /// The dense `rows × cols` storage.
    type Dense: Clone + fmt::Debug;

    /// All-zero storage.
    fn dense_zeros(rows: usize, cols: usize) -> Self::Dense;
    /// `(rows, cols)`.
    fn dense_shape(m: &Self::Dense) -> (usize, usize);
    /// `m[(i, j)]`.
    fn dense_get(m: &Self::Dense, i: usize, j: usize) -> Self;
    /// `m[(i, j)] = v`.
    fn dense_set(m: &mut Self::Dense, i: usize, j: usize, v: Self);
    /// `m[(i, j)] += v`.
    fn dense_add_at(m: &mut Self::Dense, i: usize, j: usize, v: Self);
    /// `a += scale · b` elementwise (real `scale`).
    fn dense_add_scaled_assign(a: &mut Self::Dense, b: &Self::Dense, scale: f64) -> Result<()>;
    /// `a · b`.
    fn dense_mul(a: &Self::Dense, b: &Self::Dense) -> Result<Self::Dense>;
    /// `aᴴ` (the transpose at `f64`).
    fn dense_adjoint(a: &Self::Dense) -> Self::Dense;
    /// Multiply the adjoint of the left operand by the right operand.
    fn dense_adjoint_mul(a: &Self::Dense, b: &Self::Dense) -> Result<Self::Dense> {
        Self::dense_mul(&Self::dense_adjoint(a), b)
    }
    /// Multiply the left operand by the adjoint of the right operand.
    fn dense_mul_adjoint(a: &Self::Dense, b: &Self::Dense) -> Result<Self::Dense> {
        Self::dense_mul(a, &Self::dense_adjoint(b))
    }
    /// `a *= scale` elementwise (real `scale`).
    fn dense_scale_assign(a: &mut Self::Dense, scale: f64);
    /// `self / d` for a REAL denominator (the Jacobi step).
    fn div_real(self, d: f64) -> Self;
}

impl DenseField for f64 {
    type Dense = Matrix;

    #[inline(always)]
    fn dense_zeros(rows: usize, cols: usize) -> Matrix {
        Matrix::zeros(rows, cols)
    }
    #[inline(always)]
    fn dense_shape(m: &Matrix) -> (usize, usize) {
        (m.nrows(), m.ncols())
    }
    #[inline(always)]
    fn dense_get(m: &Matrix, i: usize, j: usize) -> f64 {
        m[(i, j)]
    }
    #[inline(always)]
    fn dense_set(m: &mut Matrix, i: usize, j: usize, v: f64) {
        m[(i, j)] = v;
    }
    #[inline(always)]
    fn dense_add_at(m: &mut Matrix, i: usize, j: usize, v: f64) {
        m[(i, j)] += v;
    }
    #[inline(always)]
    fn dense_add_scaled_assign(a: &mut Matrix, b: &Matrix, scale: f64) -> Result<()> {
        a.add_scaled_assign(b, scale)
    }
    #[inline(always)]
    fn dense_mul(a: &Matrix, b: &Matrix) -> Result<Matrix> {
        a.mul(b)
    }
    #[inline(always)]
    fn dense_adjoint(a: &Matrix) -> Matrix {
        a.transpose()
    }
    fn dense_adjoint_mul(a: &Matrix, b: &Matrix) -> Result<Matrix> {
        a.transpose_mul(b)
    }
    fn dense_mul_adjoint(a: &Matrix, b: &Matrix) -> Result<Matrix> {
        a.mul_transpose(b)
    }
    #[inline(always)]
    fn dense_scale_assign(a: &mut Matrix, scale: f64) {
        for value in a.data_mut() {
            *value *= scale;
        }
    }
    #[inline(always)]
    fn div_real(self, d: f64) -> f64 {
        self / d
    }
}

impl DenseField for c64 {
    type Dense = Mat<c64>;

    fn dense_zeros(rows: usize, cols: usize) -> Mat<c64> {
        Mat::<c64>::zeros(rows, cols)
    }
    fn dense_shape(m: &Mat<c64>) -> (usize, usize) {
        (m.nrows(), m.ncols())
    }
    fn dense_get(m: &Mat<c64>, i: usize, j: usize) -> c64 {
        m[(i, j)]
    }
    fn dense_set(m: &mut Mat<c64>, i: usize, j: usize, v: c64) {
        m[(i, j)] = v;
    }
    fn dense_add_at(m: &mut Mat<c64>, i: usize, j: usize, v: c64) {
        m[(i, j)] += v;
    }
    fn dense_add_scaled_assign(a: &mut Mat<c64>, b: &Mat<c64>, scale: f64) -> Result<()> {
        if a.nrows() != b.nrows() || a.ncols() != b.ncols() {
            return Err(GxtbError::DimensionMismatch {
                context: "complex scaled matrix addition".to_string(),
                expected: format!("{}x{}", a.nrows(), a.ncols()),
                actual: format!("{}x{}", b.nrows(), b.ncols()),
            });
        }
        for i in 0..a.nrows() {
            for j in 0..a.ncols() {
                a[(i, j)] += b[(i, j)] * scale;
            }
        }
        Ok(())
    }
    fn dense_mul(a: &Mat<c64>, b: &Mat<c64>) -> Result<Mat<c64>> {
        if a.ncols() != b.nrows() {
            return Err(GxtbError::DimensionMismatch {
                context: "complex matrix multiplication".to_string(),
                expected: format!("{} rows on the right", a.ncols()),
                actual: format!("{} rows", b.nrows()),
            });
        }
        let inner = a.ncols();
        Ok(Mat::from_fn(a.nrows(), b.ncols(), |i, j| {
            let mut acc = c64::new(0.0, 0.0);
            for k in 0..inner {
                acc += a[(i, k)] * b[(k, j)];
            }
            acc
        }))
    }
    fn dense_adjoint(a: &Mat<c64>) -> Mat<c64> {
        Mat::from_fn(a.ncols(), a.nrows(), |i, j| ResponseScalar::conj(a[(j, i)]))
    }
    fn dense_scale_assign(a: &mut Mat<c64>, scale: f64) {
        for i in 0..a.nrows() {
            for j in 0..a.ncols() {
                a[(i, j)] *= scale;
            }
        }
    }
    fn div_real(self, d: f64) -> c64 {
        c64::new(self.re / d, self.im / d)
    }
}

// ---------------------------------------------------------------------------
// Fermi–Dirac smearing: the regularised occupation ratio Θ (theory §17, metallic DFPT)
// ---------------------------------------------------------------------------

/// `|Δ| = |ε_m(k+q) − ε_n(k)| / kT` below which [`FermiDiracSmearing::ratio`]
/// uses the cancellation-free `expm1` form (theory (17.19)) instead of the
/// plain difference quotient.
///
/// **This was `1.0` in the first draft, and the crossover-continuity gate
/// falsified it.** The reasoning behind `1.0` was that the quotient's
/// cancellation error is `≈ ε_mach/|Δ|`, which is bounded by `ε_mach` as soon
/// as `|Δ| ≥ 1`. That is true of the DENOMINATOR and says nothing about the
/// numerator: in the deep-occupied tail BOTH occupations are within `1e-13` of
/// `f_max`, so `f_n − f_m` is a difference of two numbers of size `f_max` and
/// loses thirteen digits no matter how large `Δ` is. The gate measured a
/// **1.2e-3 relative jump** across the crossover — three orders of magnitude
/// above the "≈ round-off" the constant was chosen to guarantee.
///
/// The correct criterion is the OVERFLOW limit of `expm1`, not a cancellation
/// estimate: (17.19) is accurate everywhere it can be evaluated, because every
/// factor in it is formed without a subtraction. `400` keeps
/// `expm1(Δ)/Δ ≤ 1.3e171`, so the leading `f_max/kT · expm1(Δ)/Δ` cannot
/// overflow for any `kT` a calculation could carry, while
/// `expm1(709)` itself would.
///
/// Beyond `400` the plain quotient is not merely acceptable but EXACT: two
/// bands `400 kT` apart cannot both sit inside the `±37 kT` transition window,
/// so at least one occupation is saturated, and `f_n − f_m` is then either
/// exactly `0` (the pair is not an unknown), exactly `±f_max`, or a difference
/// against an exact `0` — none of which cancels. It also uses the STORED
/// occupations there, so it is exactly consistent with the metric weight `g`.
pub const RATIO_EXPM1_BRANCH: f64 = 400.0;

/// Fermi–Dirac smearing at a fixed chemical potential (theory §17.1/§17.9).
///
/// This is the ONLY smearing the crate carries, deliberately: the Mermin free
/// energy `A = E − T·S_el` closes in the crate's `EnergyBreakdown::free_energy`
/// / `scf::electronic_entropy` form only for Fermi–Dirac, and a
/// Methfessel–Paxton or cold-smearing occupation would make the SCF's `A` and
/// the response's `A` two different functionals (theory §17.1).
///
/// Everything here is expressed in the occupation `f = f_max·σ((ε−μ)/kT)`
/// rather than the ratio `σ`, because `f` is what [`BandBlock`] stores and what
/// the signed occupation metric weighs with.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FermiDiracSmearing {
    kt: f64,
    origin: f64,
    mu: f64,
    f_max: f64,
}

impl FermiDiracSmearing {
    /// Validate and build. `kt` is the electronic temperature in HARTREE
    /// (`ScfOptions::resolved_electronic_kt`) and must be strictly positive —
    /// `kt = 0` is the integer path and has no smearing object.
    pub fn new(kt: f64, mu: f64, f_max: f64) -> Result<Self> {
        Self::with_origin(kt, 0.0, mu, f_max)
    }

    pub(crate) fn with_origin(kt: f64, origin: f64, mu: f64, f_max: f64) -> Result<Self> {
        if !origin.is_finite() || !mu.is_finite() {
            return Err(GxtbError::InvalidInput(format!(
                "FermiDiracSmearing: the Fermi level must be finite, got {mu} Eh (a NaN level \
                 is what `scf::fermi_occupations_with_level` returns when there is nothing to \
                 fill, and it must not enter a response)"
            )));
        }
        Self::with_scale(kt, origin, mu, f_max)
    }

    /// At fixed particle number zero the canonical channel has identically
    /// zero occupation and susceptibility. Its grand canonical limit is μ → −∞.
    pub(crate) fn empty_channel(kt: f64, f_max: f64) -> Result<Self> {
        Self::with_scale(kt, 0.0, f64::NEG_INFINITY, f_max)
    }

    fn with_scale(kt: f64, origin: f64, mu: f64, f_max: f64) -> Result<Self> {
        if !kt.is_finite() || !(kt > 0.0) {
            return Err(GxtbError::InvalidInput(format!(
                "FermiDiracSmearing: kT must be finite and strictly positive, got {kt} Eh \
                 (kT = 0 is the integer-filling path, which carries no smearing object)"
            )));
        }
        if !f_max.is_finite() || !(f_max > 0.0) {
            return Err(GxtbError::InvalidInput(format!(
                "FermiDiracSmearing: f_max must be finite and positive, got {f_max}"
            )));
        }
        Ok(Self { kt, origin, mu, f_max })
    }

    /// Electronic temperature (Hartree).
    pub fn kt(&self) -> f64 {
        self.kt
    }
    /// Fermi level `μ` (Hartree).
    pub fn fermi_level(&self) -> f64 {
        self.origin + self.mu
    }
    /// Full occupation of one band.
    pub fn f_max(&self) -> f64 {
        self.f_max
    }

    /// The logistic `σ(y) = 1/(1+e^y)`, evaluated without overflow in either
    /// tail (`e^y` for `y > 0` overflows at `y ≈ 709`; the mirrored branch
    /// never does).
    fn logistic(y: f64) -> f64 {
        crate::scf::thermal::fermi_pair(y).0
    }

    /// `(ε − μ)/kT`.
    pub(in crate::response) fn reduced(&self, eps: f64) -> f64 {
        ((eps - self.origin) - self.mu) / self.kt
    }

    /// `f(ε) = f_max σ((ε−μ)/kT)`.
    pub fn occupation(&self, eps: f64) -> f64 {
        self.f_max * Self::logistic(self.reduced(eps))
    }

    /// Number of available holes at this energy, including saturated occupied tails.
    pub fn hole_occupation(&self, eps: f64) -> f64 {
        self.f_max * crate::scf::thermal::fermi_pair(self.reduced(eps)).1
    }

    /// Per-state contribution to the Mermin free energy in Hartree.
    pub fn entropy_at_energy(&self, eps: f64) -> f64 {
        self.f_max * self.kt * crate::scf::thermal::negative_entropy(self.reduced(eps))
    }

    /// The shared kernel of [`Self::ratio`] and [`Self::diagonal_ratio`] —
    /// theory (17.19) — written once for two reasons.
    ///
    /// 1. So the degenerate limit is reached BITWISE and not merely to a
    ///    tolerance: evaluating `f_max σ(1−σ)/kT` separately associates its
    ///    multiplications differently and differs by one ulp, which a
    ///    `to_bits()` gate catches immediately.
    /// 2. So `1 − σ` is never formed by SUBTRACTION. Deep below the Fermi
    ///    level `σ = 1 − 9e-14` and `1.0 - sigma` keeps three significant
    ///    digits; the identity `1 − σ(y) = σ(−y)` keeps all of them. The
    ///    crossover-continuity gate measured a 2.2e-3 relative jump from
    ///    exactly this before the argument became `σ(−y)` — cancellation in
    ///    the OCCUPIED tail, at the same energies where a deep band pairs with
    ///    a Fermi-surface one.
    fn ratio_kernel(&self, expm1_over: f64, sigma_left: f64, sigma_right_mirror: f64) -> f64 {
        self.f_max / self.kt * expm1_over * sigma_right_mirror * sigma_left
    }

    /// `Θ_nn = −∂f/∂ε = f_max σ(y)σ(−y)/kT ≥ 0` — the smooth `Δε → 0` limit of
    /// [`Self::ratio`] (theory (17.10)) and the weight of the occupation
    /// response (17.8).
    ///
    /// Never exactly zero at finite `|ε − μ|` (it decays like `e^{−|y|}/kT`),
    /// which is why the set of DIAGONAL UNKNOWNS is [`BandBlock::partial`] —
    /// the bands that are neither fully occupied nor empty at
    /// [`OCCUPATION_RESOLUTION`] — and not "every band with a nonzero `Θ`".
    pub fn diagonal_ratio(&self, eps: f64) -> f64 {
        let y = self.reduced(eps);
        let (electron, hole) = crate::scf::thermal::fermi_pair(y);
        self.ratio_kernel(1.0, electron, hole)
    }

    /// `∂f/∂ε ≤ 0` — [`Self::diagonal_ratio`] with its physical sign.
    pub fn d_occupation(&self, eps: f64) -> f64 {
        -self.diagonal_ratio(eps)
    }

    /// The upper bound `f_max/(4 kT)` of theory (17.11), attained only at
    /// `ε = μ`. This is the number that REPLACES `min_denominator`: it is a
    /// bound on the response, not a tolerance on the input.
    pub fn ratio_bound(&self) -> f64 {
        self.f_max / (4.0 * self.kt)
    }

    /// Whether BOTH stored occupations are SATURATED — each exactly `0` or
    /// exactly `f_max` — and they DIFFER.
    ///
    /// This is a statement about the `f64` representation of the stored
    /// occupations, in the same family as [`OCCUPATION_RESOLUTION`], and not a
    /// tolerance. In that regime `f_n − f_m` is exactly `±f_max`, so the plain
    /// difference quotient carries the rounding of its DENOMINATOR alone —
    /// it is not merely acceptable but the most accurate form available, and
    /// it is bitwise `g_mn/Δε_mn` with the very `g` the metric weighs with.
    ///
    /// That matters beyond accuracy. Theory §17.8 shows a gapped state above
    /// `74.9 kT` has bitwise integer occupations; with this branch the whole
    /// SOLVE — not only the index layout — is then bitwise the integer path's
    /// (§17.7), because `1/Θ = Δε/f_max` is an exact power-of-two scaling of
    /// `Δε`. Without it a gap of `8 eV` at `0.05 eV` smearing has
    /// `|Δ| = 218 < RATIO_EXPM1_BRANCH`, so `Θ` would come from (17.19) and
    /// differ from `f_max/Δε` in the last bits — a difference that would then
    /// propagate through every CG iterate.
    ///
    /// Equal occupations are outside this saturated quotient branch. At
    /// coincident energies the smooth divided difference evaluates the
    /// derivative throughout the degenerate subspace.
    fn saturated_pair(&self, f_left: f64, f_right: f64) -> bool {
        let saturated = |f: f64| f == 0.0 || f == self.f_max;
        f_left != f_right && saturated(f_left) && saturated(f_right)
    }

    /// The regularised occupation ratio
    /// `Θ_mn = (f_n − f_m)/(ε_m − ε_n)` of theory (17.9), with the smooth
    /// degenerate limit (17.10) and the stable evaluation (17.19).
    ///
    /// `left` is band `m` at `k+q`, `right` is band `n` at `k`, matching
    /// [`SignedOccupationMetric::weight`]'s `g_mn = f_n − f_m` and the
    /// denominator `Δε_mn = ε_m(k+q) − ε_n(k)`. `f_left` / `f_right` are the
    /// STORED occupations, so the plain-quotient branches are exactly
    /// `g_mn / Δε_mn` with the same `g` the metric uses.
    ///
    /// Two branches take the plain quotient: a separation beyond
    /// [`RATIO_EXPM1_BRANCH`] (where `expm1` would overflow) and a SATURATED
    /// pair (`saturated_pair`, where the quotient is exact — named in a code
    /// span rather than linked, since rustdoc refuses a link from a public
    /// item to a private one).
    ///
    /// Always `≥ 0` and `≤ ratio_bound()`; `0` only when both occupations have
    /// underflowed to the same integer value.
    pub fn ratio(&self, eps_left: f64, f_left: f64, eps_right: f64, f_right: f64) -> f64 {
        let delta = (eps_left - eps_right) / self.kt;
        if self.saturated_pair(f_left, f_right) || delta.abs() > RATIO_EXPM1_BRANCH {
            return (f_right - f_left) / (eps_left - eps_right);
        }
        // (17.19): Θ = (f_max/kT) · [expm1(Δ)/Δ] · (1 − σ(y_n)) · σ(y_m).
        let expm1_over = if delta == 0.0 {
            1.0
        } else {
            delta.exp_m1() / delta
        };
        // `σ(−y_right)` IS `1 − σ(y_right)`, formed without subtracting.
        self.ratio_kernel(
            expm1_over,
            Self::logistic(self.reduced(eps_left)),
            Self::logistic(-self.reduced(eps_right)),
        )
    }

    /// A nonzero Fermi divided difference inside an equal-occupation block.
    ///
    /// This uses the same occupation resolution as the smeared band partitions.
    /// Equal saturated occupations have no resolvable orbital response.
    pub(crate) fn equal_fractional_ratio(
        &self,
        eps_left: f64,
        f_left: f64,
        eps_right: f64,
        f_right: f64,
    ) -> Option<f64> {
        if f_left != f_right || f_left <= self.f_max * OCCUPATION_RESOLUTION || f_left >= self.f_max {
            return None;
        }
        let ratio = self.ratio(eps_left, f_left, eps_right, f_right);
        (ratio > 0.0).then_some(ratio)
    }

    /// `1/Θ_mn` — the DIAGONAL of the response operator in the band-pair
    /// density variable `δρ = g∘U` (theory (17.12)), and the quantity the
    /// metallic CG loop divides by in its Jacobi step.
    ///
    /// It is deliberately NOT `1.0 / self.ratio(..)`. In the two plain-quotient
    /// branches the ratio is `g/Δε`, and `1/(g/Δε)` carries TWO roundings where
    /// `Δε/g` carries one. At integer filling `Δε/g = Δε/f_max` is an EXACT
    /// power-of-two scaling of `Δε`, which is what makes
    /// `(Δε/f_max)·(f_max U) = Δε·U` hold bitwise and turns theory §17.7's
    /// reduction into an identity rather than a near-equality; the reciprocal
    /// of the reciprocal would not.
    ///
    /// The reciprocal is finite for an active degenerate fractional pair.
    /// It is infinite when the smooth ratio vanishes.
    pub fn inverse_ratio(&self, eps_left: f64, f_left: f64, eps_right: f64, f_right: f64) -> f64 {
        let delta = (eps_left - eps_right) / self.kt;
        if self.saturated_pair(f_left, f_right) || delta.abs() > RATIO_EXPM1_BRANCH {
            return (eps_left - eps_right) / (f_right - f_left);
        }
        1.0 / self.ratio(eps_left, f_left, eps_right, f_right)
    }

    /// `1/Θ_nn` on the diagonal — the stiffness of the occupation unknown of
    /// theory (17.15). `+∞` on a band whose `∂f/∂ε` has underflowed, which is
    /// again the structural `δf = 0`.
    pub fn diagonal_inverse_ratio(&self, eps: f64) -> f64 {
        1.0 / self.diagonal_ratio(eps)
    }

    /// The per-band Mermin entropy contribution to `−T·S_el`, in Hartree:
    /// `kT·f_max·[x ln x + (1−x) ln(1−x)]` with `x = f/f_max` — non-positive,
    /// and exactly `f_max ×` the per-spin `scf::electronic_entropy` term, which
    /// is how `ScfResult::electronic_entropy_term` builds the restricted value.
    ///
    /// The `0 < x < 1` guard is the same one `scf::electronic_entropy`
    /// documents: at the deep levels `1 − x` rounds to exactly `1.0` and an
    /// unguarded `0·ln 0` is a NaN that enters the whole sum.
    pub fn entropy_term(&self, f: f64) -> f64 {
        self.f_max * crate::scf::electronic_entropy(&[f / self.f_max], self.kt)
    }
}

/// How a [`BandBlock`]'s occupations were produced (theory §17).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Occupancy {
    /// `f ∈ {0, f_max}` EXACTLY — aufbau / `kT = 0`. `Θ` on the diagonal is
    /// identically zero, so there is no occupation response and no `δμ`.
    Integer,
    /// Fermi–Dirac at `(kT, μ)`. Occupations may be fractional; the
    /// occupation response and the Fermi-level shift are live.
    Smeared(FermiDiracSmearing),
}

impl Occupancy {
    /// The smearing, when there is one.
    pub fn smearing(self) -> Option<FermiDiracSmearing> {
        match self {
            Self::Integer => None,
            Self::Smeared(smearing) => Some(smearing),
        }
    }
}

/// Largest allowed deviation between a [`BandBlock::smeared`] caller's stored
/// occupation and the Fermi–Dirac value at the stored `(ε, μ, kT)`.
///
/// This is a CONSISTENCY assert, not a refill: theory §17.9 needs the stored
/// `f` (which the metric weighs with) and the smearing model (which regularises
/// the near-degenerate ratio) to be the same function, and the SCF's Newton
/// solve converges the LEVEL, not each occupation, so the check belongs here.
/// The value is loose relative to the SCF's own `1e-10` particle-number
/// tolerance because a k-resolved refill and the SCF's flattened one differ in
/// their accumulation order, not in their answer.
pub const SMEARED_OCCUPATION_TOLERANCE: f64 = 1.0e-8;

/// The occupancy ratio `x = f/f_max` below which a band is EMPTY at double
/// precision — `ε_mach/4 ≈ 5.55e-17`, i.e. `(ε−μ)/kT ≳ 37.43`.
///
/// **This is a statement about `f64`, not a physical threshold, and it was
/// forced by a measurement.** The crate has TWO Fermi fillings and they round
/// differently: the molecular `scf::fermi_occupations` sets `f = 0` outright
/// for `(ε−μ)/kT ≥ 50`, while the k-resolved `weighted_fermi_occupations_with_level`
/// — the one a metallic Bloch state must use, because only it conserves
/// `Σ_k w_k Σ_n f` rather than a plain count of states — evaluates
/// `e^{−y}/(1+e^{−y})` with no cutoff at all. So the two sides of the Fermi
/// level are NOT symmetric:
///
/// - **occupied side**: `1 + e^{y}` rounds to `1` for `y ≲ −36.74`, so `f` is
///   EXACTLY `f_max` and `σ(1−σ)` is EXACTLY `0`. `f64` prunes it for us.
/// - **empty side**: nothing rounds. At `y = 40` the occupation is `4e-18` and
///   at `y = 100` it is `4e-44` — small, but not `0`, and `{f > 0}` therefore
///   contains EVERY band of a gapped system.
///
/// Without this constant, `BandBlock::smeared`'s occupied set would be all
/// `nb` bands even for an insulator at `0.05 eV`, the amplitude rectangles
/// would be `nb × nb` instead of `n_occ × n_virt`, and — worse — those pairs
/// would carry `g ~ 1e-32` with `U = δρ/g ~ 1e32`, which is exactly the
/// divergent parametrisation theory §17.5 exists to avoid.
///
/// `ε_mach/4` is the value at which the two sides MEET: `Θ_nn ≤ ε_mach ·
/// f_max/(4kT)` — i.e. the pair's weight is below the round-off of the largest
/// weight the same sum can contain (a Fermi-surface pair at the bound (17.11))
/// — is exactly `σ ≤ ε_mach/4`. Dropping such a pair changes no sum by more
/// than the rounding of one retained term, which is why this is a
/// representation rule rather than a clamp: the functions
/// [`FermiDiracSmearing::ratio`] and [`FermiDiracSmearing::diagonal_ratio`]
/// are NOT truncated anywhere, only the index LAYOUT is.
///
/// Consequence for theory §17.8: the structural bit-identity of a gapped
/// system needs `|ε_nk − μ| > 37.43 kT` for every band, i.e. a gap above
/// `≈ 75 kT` (`3.7 eV` at `kT = 0.05 eV`).
pub const OCCUPATION_RESOLUTION: f64 = f64::EPSILON / 4.0;

// ---------------------------------------------------------------------------
// Band blocks and pairs
// ---------------------------------------------------------------------------

/// One set of bands at one `k` (or the molecular orbital set): coefficients
/// `C` (AO × band), energies `ε` and occupations `f` (design §2.2).
///
/// Two constructors, two contracts:
///
/// - [`BandBlock::new`] — occupations are EXACTLY `0` or `f_max` per band and
///   anything else is refused. This is the integer-filling contract the whole
///   `kT = 0` framework and every bit-parity fixture rides on, and metallic DFPT did NOT
///   loosen it.
/// - [`BandBlock::smeared`] — Fermi–Dirac occupations at a stored `(kT, μ)`,
///   with the occupied / virtual lists generalised to `{f > 0}` / `{f < f_max}`
///   (theory §17.5). On integer input those two sets are exactly the ones
///   `new` derives, so the layouts coincide bitwise.
#[derive(Clone, Debug)]
pub struct BandBlock<S: DenseField> {
    c: Arc<S::Dense>,
    eps: Vec<f64>,
    f: Vec<f64>,
    f_max: f64,
    occupancy: Occupancy,
    occupied: Vec<usize>,
    virtuals: Vec<usize>,
    orbital_blocks: OnceLock<OrbitalBlocks<S>>,
}

#[derive(Clone, Debug)]
struct OrbitalBlocks<S: DenseField> {
    occupied: S::Dense,
    virtuals: S::Dense,
}

impl<S: DenseField> BandBlock<S> {
    /// Validate and build. `f_max` is the full occupation of one band
    /// (`2` restricted, `1` per spin).
    pub fn new(c: S::Dense, eps: Vec<f64>, f: Vec<f64>, f_max: f64) -> Result<Self> {
        if !f_max.is_finite() || !(f_max > 0.0) {
            return Err(GxtbError::InvalidInput(format!(
                "BandBlock: f_max must be finite and positive, got {f_max}"
            )));
        }
        let (nao, nband) = S::dense_shape(&c);
        if nao == 0 || nband == 0 {
            return Err(GxtbError::InvalidInput(format!(
                "BandBlock: empty coefficient block ({nao}x{nband})"
            )));
        }
        if eps.len() != nband || f.len() != nband {
            return Err(GxtbError::DimensionMismatch {
                context: "BandBlock".to_string(),
                expected: format!("{nband} energies and occupations (coefficient columns)"),
                actual: format!("{} energies, {} occupations", eps.len(), f.len()),
            });
        }
        if let Some((band, value)) = eps.iter().enumerate().find(|(_, e)| !e.is_finite()) {
            return Err(GxtbError::InvalidInput(format!(
                "BandBlock: non-finite band energy {value} at band {band}"
            )));
        }
        let mut occupied = Vec::new();
        let mut virtuals = Vec::new();
        for (band, &value) in f.iter().enumerate() {
            if value == f_max {
                occupied.push(band);
            } else if value == 0.0 {
                virtuals.push(band);
            } else {
                return Err(GxtbError::InvalidInput(format!(
                    "BandBlock: fractional occupation f = {value} at band {band} (expected exactly \
                     0 or f_max = {f_max}); the response framework assumes integer filling — \
                     metallic / kT > 0 occupation response is a typed deferral (design §15)"
                )));
            }
        }
        Ok(Self {
            c: Arc::new(c),
            eps,
            f,
            f_max,
            occupancy: Occupancy::Integer,
            occupied,
            virtuals,
            orbital_blocks: OnceLock::new(),
        })
    }

    /// The METALLIC constructor (metallic DFPT, theory §17): Fermi–Dirac
    /// occupations at the state's own `(kT, μ)`.
    ///
    /// Three things happen here that [`BandBlock::new`] does not do:
    ///
    /// 1. **Fractional `f` is accepted**, but only inside `[0, f_max]`.
    /// 2. **The stored `f` is CHECKED against the smearing model** at the
    ///    stored `(ε, μ, kT)` to [`SMEARED_OCCUPATION_TOLERANCE`], and the
    ///    worst deviation is named in the error. It is never silently
    ///    refilled: theory §17.9 needs the metric weight `g = f_n − f_m` (built
    ///    from the stored `f`) and the regularised ratio `Θ` (built from the
    ///    model) to be the same function, and a mismatch means the caller
    ///    handed in occupations from a different Fermi level.
    /// 3. **The occupied / virtual lists are `{f > 0}` and `{f < f_max}`**,
    ///    which OVERLAP on a partially occupied band. That overlap is what
    ///    theory §17.5's sign-of-`g` block ownership resolves; see
    ///    [`SignedOccupationMetric::resonant_weight`].
    ///
    /// On input that happens to be integer this returns a block whose index
    /// lists, `f` and `f_max` are bitwise those of [`BandBlock::new`] — the
    /// only difference is the recorded [`Occupancy`], which is what unlocks
    /// the occupation response.
    pub fn smeared(
        c: S::Dense,
        eps: Vec<f64>,
        f: Vec<f64>,
        smearing: FermiDiracSmearing,
    ) -> Result<Self> {
        let f_max = smearing.f_max();
        let (nao, nband) = S::dense_shape(&c);
        if nao == 0 || nband == 0 {
            return Err(GxtbError::InvalidInput(format!(
                "BandBlock::smeared: empty coefficient block ({nao}x{nband})"
            )));
        }
        if eps.len() != nband || f.len() != nband {
            return Err(GxtbError::DimensionMismatch {
                context: "BandBlock::smeared".to_string(),
                expected: format!("{nband} energies and occupations (coefficient columns)"),
                actual: format!("{} energies, {} occupations", eps.len(), f.len()),
            });
        }
        if let Some((band, value)) = eps.iter().enumerate().find(|(_, e)| !e.is_finite()) {
            return Err(GxtbError::InvalidInput(format!(
                "BandBlock::smeared: non-finite band energy {value} at band {band}"
            )));
        }
        let mut occupied = Vec::new();
        let mut virtuals = Vec::new();
        let mut worst = 0.0f64;
        let mut worst_band = 0usize;
        let empty_floor = f_max * OCCUPATION_RESOLUTION;
        for (band, &value) in f.iter().enumerate() {
            if !value.is_finite() || value < 0.0 || value > f_max {
                return Err(GxtbError::InvalidInput(format!(
                    "BandBlock::smeared: occupation f = {value} at band {band} is outside \
                     [0, f_max = {f_max}]"
                )));
            }
            let deviation = (value - smearing.occupation(eps[band])).abs();
            if deviation > worst {
                worst = deviation;
                worst_band = band;
            }
            // `> empty_floor`, not `> 0.0`: see `OCCUPATION_RESOLUTION`. The
            // mirrored condition on the virtual side needs no floor because
            // `f64` already rounds `f` up to exactly `f_max` there.
            if value > empty_floor {
                occupied.push(band);
            }
            if value < f_max {
                virtuals.push(band);
            }
        }
        if !(worst <= SMEARED_OCCUPATION_TOLERANCE) {
            return Err(GxtbError::InvalidInput(format!(
                "BandBlock::smeared: the stored occupations are not the Fermi–Dirac occupations \
                 of the stored state — worst deviation {worst:.3e} at band {worst_band} \
                 (f = {}, model = {}, ε = {} Eh, μ = {} Eh, kT = {} Eh), tolerance {:.1e}. The \
                 metric weight g = f_n − f_m and the regularised ratio Θ (theory §17.9) must be \
                 the same function; a mismatch means the occupations came from a different Fermi \
                 level, and refilling them here would silently change the reference state",
                f[worst_band],
                smearing.occupation(eps[worst_band]),
                eps[worst_band],
                smearing.fermi_level(),
                smearing.kt(),
                SMEARED_OCCUPATION_TOLERANCE
            )));
        }
        Ok(Self {
            c: Arc::new(c),
            eps,
            f,
            f_max,
            occupancy: Occupancy::Smeared(smearing),
            occupied,
            virtuals,
            orbital_blocks: OnceLock::new(),
        })
    }

    /// `C` (AO × band).
    pub fn coefficients(&self) -> &S::Dense {
        &self.c
    }
    /// Band energies.
    pub fn energies(&self) -> &[f64] {
        &self.eps
    }
    /// Occupations (each `0` or `f_max` on the integer path, in `[0, f_max]`
    /// on the smeared one).
    pub fn occupations(&self) -> &[f64] {
        &self.f
    }
    /// How the occupations were produced (theory §17).
    pub fn occupancy(&self) -> Occupancy {
        self.occupancy
    }
    /// The Fermi–Dirac smearing, when this block carries one.
    pub fn smearing(&self) -> Option<FermiDiracSmearing> {
        self.occupancy.smearing()
    }
    /// Full occupation of one band.
    pub fn f_max(&self) -> f64 {
        self.f_max
    }
    /// Occupied band indices, ascending.
    pub fn occupied(&self) -> &[usize] {
        &self.occupied
    }
    /// Virtual band indices, ascending.
    pub fn virtuals(&self) -> &[usize] {
        &self.virtuals
    }
    /// PARTIALLY occupied bands — `occupied ∩ virtuals`, ascending.
    ///
    /// These and only these are the diagonal unknowns of theory (17.15): a
    /// band that is fully occupied has `σ = 1` exactly and a band that is
    /// empty at the resolution of [`OCCUPATION_RESOLUTION`] has been pruned
    /// from `occupied`, so in both cases `∂f/∂ε` is zero and there is nothing
    /// for `δf` to be. EMPTY on the integer path, where the two sets are
    /// disjoint by construction — which is exactly the statement that an
    /// integer-filled system has no occupation response.
    pub fn partial(&self) -> Vec<usize> {
        self.occupied
            .iter()
            .copied()
            .filter(|band| self.virtuals.binary_search(band).is_ok())
            .collect()
    }
    fn orbital_blocks(&self) -> &OrbitalBlocks<S> {
        self.orbital_blocks.get_or_init(|| {
            let nao = S::dense_shape(&self.c).0;
            let gather = |indices: &[usize]| {
                let mut columns = S::dense_zeros(nao, indices.len());
                for row in 0..nao {
                    for (col, &band) in indices.iter().enumerate() {
                        S::dense_set(&mut columns, row, col, S::dense_get(&self.c, row, band));
                    }
                }
                columns
            };
            OrbitalBlocks {
                occupied: gather(&self.occupied),
                virtuals: gather(&self.virtuals),
            }
        })
    }

    /// Number of bands.
    pub fn bands(&self) -> usize {
        self.eps.len()
    }
}

impl BandBlock<f64> {
    /// The single-`k` real block of a legacy propagator (`C`, `ε`, `f`
    /// forwarded; `f_max` = `2` restricted / `1` per spin). design §2.2 keeps
    /// `OccVirtResponsePropagator` as the `BandBlock<f64>` entity for the
    /// bit-identity gate, so this is a forwarding, not a rebuild.
    pub fn from_propagator(propagator: &OccVirtResponsePropagator, f_max: f64) -> Result<Self> {
        Self::new(
            propagator.orbital_coefficients.clone(),
            propagator.orbital_energies.clone(),
            propagator.occupations.to_vec(),
            f_max,
        )
    }
}

/// A `(k+q, k)` band pair with its Brillouin-zone weight (design §2.2).
#[derive(Clone, Debug)]
pub struct KPair<S: DenseField> {
    /// Bands at `k+q` (the bra / row side of the amplitude).
    pub left: BandBlock<S>,
    /// Bands at `k` (the ket / column side).
    pub right: BandBlock<S>,
    /// `w_k`.
    pub weight: f64,
}

impl<S: DenseField> KPair<S> {
    /// The `q = 0`, single-`k` pair: `left = right = block`, `w = 1`.
    pub fn gamma(block: BandBlock<S>) -> Self {
        Self {
            left: block.clone(),
            right: block,
            weight: 1.0,
        }
    }

    fn use_orbital_blocks(&self) -> bool {
        Arc::ptr_eq(&self.left.c, &self.right.c)
            && matches!(self.left.occupancy, Occupancy::Integer)
            && S::dense_shape(&self.left.c).0 >= FAER_MATMUL_MIN_DIM
    }

    /// Shape of the resonant amplitude block: `virt(k+q) × occ(k)`.
    pub fn resonant_shape(&self) -> (usize, usize) {
        (self.left.virtuals.len(), self.right.occupied.len())
    }

    /// Shape of the antiresonant amplitude block: `occ(k+q) × virt(k)`.
    pub fn antiresonant_shape(&self) -> (usize, usize) {
        (self.left.occupied.len(), self.right.virtuals.len())
    }
}

// ---------------------------------------------------------------------------
// Amplitudes, rotations, densities
// ---------------------------------------------------------------------------

/// The amplitude blocks of one `(k+q, k)` pair (design §2.2).
#[derive(Clone, Debug)]
pub struct AmpBlock<S: DenseField> {
    /// `virt(k+q) × occ(k)`, `g = +f_max`.
    pub resonant: S::Dense,
    /// `occ(k+q) × virt(k)`, `g = −f_max`; `Some` only for `Bloch { q ≠ 0 }`.
    pub antiresonant: Option<S::Dense>,
}

/// The solver unknown: the virtual–occupied amplitudes `U`, `blocks[spin][k]`
/// (design §0.4 — distinct from [`Rotation`], whose occupied–occupied
/// part is closed-form).
#[derive(Clone, Debug)]
pub struct Amplitude<S: DenseField> {
    /// One [`AmpBlock`] per `(spin, k)` pair.
    pub blocks: Vec<Vec<AmpBlock<S>>>,
}

impl<S: DenseField> Amplitude<S> {
    /// All-zero amplitudes in the layout of `system`.
    pub fn zeros(system: &ResponseSystem<S>) -> Self {
        let antiresonant = system.stores_antiresonant();
        Self {
            blocks: system
                .pairs
                .iter()
                .map(|spin| {
                    spin.iter()
                        .map(|pair| {
                            let (nv, no) = pair.resonant_shape();
                            let (na_o, na_v) = pair.antiresonant_shape();
                            AmpBlock {
                                resonant: S::dense_zeros(nv, no),
                                antiresonant: antiresonant.then(|| S::dense_zeros(na_o, na_v)),
                            }
                        })
                        .collect()
                })
                .collect(),
        }
    }

    /// `self += scale · other` (real `scale`), block by block.
    pub fn add_scaled_assign(&mut self, other: &Self, scale: f64) -> Result<()> {
        if self.blocks.len() != other.blocks.len() {
            return Err(shape_error(
                "amplitude spin count",
                self.blocks.len(),
                other.blocks.len(),
            ));
        }
        for (mine, theirs) in self.blocks.iter_mut().zip(other.blocks.iter()) {
            if mine.len() != theirs.len() {
                return Err(shape_error("amplitude k count", mine.len(), theirs.len()));
            }
            for (a, b) in mine.iter_mut().zip(theirs.iter()) {
                S::dense_add_scaled_assign(&mut a.resonant, &b.resonant, scale)?;
                match (a.antiresonant.as_mut(), b.antiresonant.as_ref()) {
                    (None, None) => {}
                    (Some(x), Some(y)) => S::dense_add_scaled_assign(x, y, scale)?,
                    _ => {
                        return Err(GxtbError::InvalidInput(
                            "amplitude add: antiresonant block present on one side only"
                                .to_string(),
                        ));
                    }
                }
            }
        }
        Ok(())
    }

    /// Structural check against `system`: spin / k counts, block shapes, and
    /// the antiresonant presence rule (`Some` iff `Bloch { q ≠ 0 }`).
    pub fn check_layout(&self, system: &ResponseSystem<S>, what: &str) -> Result<()> {
        if self.blocks.len() != system.pairs.len() {
            return Err(shape_error(
                &format!("{what}: spin count"),
                system.pairs.len(),
                self.blocks.len(),
            ));
        }
        let wants_anti = system.stores_antiresonant();
        for (s, (spin_blocks, spin_pairs)) in
            self.blocks.iter().zip(system.pairs.iter()).enumerate()
        {
            if spin_blocks.len() != spin_pairs.len() {
                return Err(shape_error(
                    &format!("{what}: k count (spin {s})"),
                    spin_pairs.len(),
                    spin_blocks.len(),
                ));
            }
            for (k, (block, pair)) in spin_blocks.iter().zip(spin_pairs.iter()).enumerate() {
                let want = pair.resonant_shape();
                let have = S::dense_shape(&block.resonant);
                if want != have {
                    return Err(GxtbError::DimensionMismatch {
                        context: format!("{what}: resonant block (spin {s}, k {k})"),
                        expected: format!("{}x{}", want.0, want.1),
                        actual: format!("{}x{}", have.0, have.1),
                    });
                }
                match (&block.antiresonant, wants_anti) {
                    (None, false) => {}
                    (Some(anti), true) => {
                        let want = pair.antiresonant_shape();
                        let have = S::dense_shape(anti);
                        if want != have {
                            return Err(GxtbError::DimensionMismatch {
                                context: format!("{what}: antiresonant block (spin {s}, k {k})"),
                                expected: format!("{}x{}", want.0, want.1),
                                actual: format!("{}x{}", have.0, have.1),
                            });
                        }
                    }
                    (Some(_), false) => {
                        return Err(GxtbError::InvalidInput(format!(
                            "{what}: an antiresonant block is stored on a q = 0 / molecular \
                             system (spin {s}, k {k}); at q = 0 it is −conj(resonant)ᵀ and \
                             must not be stored (design §2.2 trap 1)"
                        )));
                    }
                    (None, true) => {
                        return Err(GxtbError::InvalidInput(format!(
                            "{what}: the antiresonant block is missing on a Bloch q ≠ 0 \
                             system (spin {s}, k {k})"
                        )));
                    }
                }
            }
        }
        Ok(())
    }
}

impl Amplitude<f64> {
    /// Import amplitudes from the legacy `norb × norb` layout (one matrix per
    /// spin whose `(a, i)` = (virtual, occupied) entries hold `U_ai`; the
    /// layout `solve_cphf` / `UcphfSystem::solve` used). Values are copied
    /// verbatim.
    pub fn from_ov_matrices(system: &ResponseSystem<f64>, per_spin: &[&Matrix]) -> Result<Self> {
        system.require_molecular("Amplitude::from_ov_matrices")?;
        if per_spin.len() != system.pairs.len() {
            return Err(shape_error(
                "ov matrices: spin count",
                system.pairs.len(),
                per_spin.len(),
            ));
        }
        let mut blocks = Vec::with_capacity(per_spin.len());
        for (spin_pairs, matrix) in system.pairs.iter().zip(per_spin.iter()) {
            let pair = &spin_pairs[0];
            let nb = pair.left.bands();
            if matrix.nrows() != nb || matrix.ncols() != nb {
                return Err(GxtbError::DimensionMismatch {
                    context: "ov matrix".to_string(),
                    expected: format!("{nb}x{nb}"),
                    actual: format!("{}x{}", matrix.nrows(), matrix.ncols()),
                });
            }
            let (nv, no) = pair.resonant_shape();
            let mut resonant = Matrix::zeros(nv, no);
            for (n_pos, &n) in pair.right.occupied().iter().enumerate() {
                for (m_pos, &m) in pair.left.virtuals().iter().enumerate() {
                    resonant[(m_pos, n_pos)] = matrix[(m, n)];
                }
            }
            blocks.push(vec![AmpBlock {
                resonant,
                antiresonant: None,
            }]);
        }
        Ok(Self { blocks })
    }

    /// Export to the legacy `norb × norb` layout (see
    /// [`Amplitude::from_ov_matrices`]), one matrix per spin.
    pub fn to_ov_matrices(&self, system: &ResponseSystem<f64>) -> Result<Vec<Matrix>> {
        system.require_molecular("Amplitude::to_ov_matrices")?;
        self.check_layout(system, "Amplitude::to_ov_matrices")?;
        let mut out = Vec::with_capacity(self.blocks.len());
        for (spin_blocks, spin_pairs) in self.blocks.iter().zip(system.pairs.iter()) {
            let pair = &spin_pairs[0];
            let block = &spin_blocks[0];
            let nb = pair.left.bands();
            let mut matrix = Matrix::zeros(nb, nb);
            for (n_pos, &n) in pair.right.occupied().iter().enumerate() {
                for (m_pos, &m) in pair.left.virtuals().iter().enumerate() {
                    matrix[(m, n)] = block.resonant[(m_pos, n_pos)];
                }
            }
            out.push(matrix);
        }
        Ok(out)
    }
}

/// The COMPLETED orbital rotation (design §0.4): the solved
/// virtual–occupied [`Amplitude`] together with the closed-form
/// occupied–occupied part `U_oo = −½ 𝔰_oo` of the parallel-transport gauge
/// (theory §2). Stages §4/§5 consume this type; the solver never does.
#[derive(Clone, Debug)]
pub struct Rotation<S: DenseField> {
    /// `U_oo[spin][k]`, `occ(k+q) × occ(k)`.
    pub occ_occ: Vec<Vec<S::Dense>>,
    /// The solved vo amplitudes.
    pub amplitude: Amplitude<S>,
}

impl<S: DenseField> Rotation<S> {
    /// Complete `amplitude` with `U_oo = −½ 𝔰_oo` from the occupied–occupied
    /// overlap response blocks `𝔰_oo[spin][k] = C_o(k+q)ᴴ S^{(a)} C_o(k)`
    /// (`occ(k+q) × occ(k)`).
    pub fn parallel_transport(
        system: &ResponseSystem<S>,
        amplitude: Amplitude<S>,
        overlap_oo: &[Vec<S::Dense>],
    ) -> Result<Self> {
        amplitude.check_layout(system, "Rotation::parallel_transport")?;
        if overlap_oo.len() != system.pairs.len() {
            return Err(shape_error(
                "𝔰_oo: spin count",
                system.pairs.len(),
                overlap_oo.len(),
            ));
        }
        let mut occ_occ = Vec::with_capacity(overlap_oo.len());
        for (s, (spin_blocks, spin_pairs)) in overlap_oo.iter().zip(system.pairs.iter()).enumerate()
        {
            if spin_blocks.len() != spin_pairs.len() {
                return Err(shape_error(
                    &format!("𝔰_oo: k count (spin {s})"),
                    spin_pairs.len(),
                    spin_blocks.len(),
                ));
            }
            let mut per_k = Vec::with_capacity(spin_blocks.len());
            for (k, (s_oo, pair)) in spin_blocks.iter().zip(spin_pairs.iter()).enumerate() {
                let want = (pair.left.occupied.len(), pair.right.occupied.len());
                let have = S::dense_shape(s_oo);
                if want != have {
                    return Err(GxtbError::DimensionMismatch {
                        context: format!("𝔰_oo (spin {s}, k {k})"),
                        expected: format!("{}x{}", want.0, want.1),
                        actual: format!("{}x{}", have.0, have.1),
                    });
                }
                let mut u_oo = S::dense_zeros(have.0, have.1);
                for i in 0..have.0 {
                    for j in 0..have.1 {
                        S::dense_set(
                            &mut u_oo,
                            i,
                            j,
                            S::from_f64(-0.5) * S::dense_get(s_oo, i, j),
                        );
                    }
                }
                per_k.push(u_oo);
            }
            occ_occ.push(per_k);
        }
        Ok(Self { occ_occ, amplitude })
    }
}

/// An AO density image `δP` (or a kernel image `K[δP]`), `[spin][k]`.
///
/// The molecular / Γ case (and every consumer written before the periodic electric-field response) has
/// exactly one `k` block per spin and reaches it through [`Density::single`] /
/// [`Density::pair`]. A `BlochDk` system (design §6, the PBC electric field)
/// carries ONE BLOCK PER k POINT: the response at `q = 0` still couples every
/// `k` through the kernel, and the object the kernel consumes is the whole
/// k-stack — `δP(k)`, already weighted by `w_k` — from which the caller's
/// closure forms the real-space image family
/// `b(T) = Σ_k e^{−ik·T} δP(k)` (`CONV-BLOCH`).
/// At `q ≠ 0` (the q-phased kernel) the blocks become the home-row translations of
/// `AoBlocks::HomeRow`.
#[derive(Clone, Debug)]
pub struct Density<S: DenseField> {
    /// `[spin][k]`.
    pub spin: Vec<Vec<S::Dense>>,
}

impl<S: DenseField> Density<S> {
    /// One (restricted) block.
    pub fn restricted(block: S::Dense) -> Self {
        Self {
            spin: vec![vec![block]],
        }
    }
    /// An `(α, β)` pair.
    pub fn unrestricted(alpha: S::Dense, beta: S::Dense) -> Self {
        Self {
            spin: vec![vec![alpha], vec![beta]],
        }
    }
    /// One spin channel's k-stack (design §6): `blocks[k]`.
    pub fn k_stacked(blocks: Vec<S::Dense>) -> Self {
        Self { spin: vec![blocks] }
    }
    /// The single restricted block, or a typed error.
    pub fn single(&self) -> Result<&S::Dense> {
        match self.spin.as_slice() {
            [one] => match one.as_slice() {
                [block] => Ok(block),
                other => Err(shape_error("density: k blocks", 1, other.len())),
            },
            other => Err(shape_error("density: spin blocks", 1, other.len())),
        }
    }
    /// The `(α, β)` pair, or a typed error.
    pub fn pair(&self) -> Result<(&S::Dense, &S::Dense)> {
        match self.spin.as_slice() {
            [alpha, beta] => match (alpha.as_slice(), beta.as_slice()) {
                ([a], [b]) => Ok((a, b)),
                (a, b) => Err(shape_error("density: k blocks", 1, a.len().max(b.len()))),
            },
            other => Err(shape_error("density: spin blocks", 2, other.len())),
        }
    }
    /// One spin channel's k-stack, or a typed error.
    pub fn k_blocks(&self, spin: usize) -> Result<&[S::Dense]> {
        self.spin
            .get(spin)
            .map(Vec::as_slice)
            .ok_or_else(|| shape_error("density: spin index", self.spin.len(), spin))
    }
}

// ---------------------------------------------------------------------------
// The system
// ---------------------------------------------------------------------------

/// Spin structure of the response (design §2.2).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SpinLayout {
    /// One spatial band set, `f_max = 2`.
    Restricted,
    /// Independent `α` / `β` band sets, `f_max = 1`, coupled through the
    /// kernel.
    Unrestricted,
    /// The same two band sets of a crystal held as ONE list of pairs, the `α`
    /// k grid and then the `β` one, `f_max = 1`: the first-order equations are
    /// diagonal in `(σ, k)`, and only the kernel tells the channels apart.
    SpinStacked,
}

impl SpinLayout {
    /// Number of spin channels.
    pub fn channels(self) -> usize {
        match self {
            Self::Restricted | Self::SpinStacked => 1,
            Self::Unrestricted => 2,
        }
    }
    /// Full occupation of one band.
    pub fn f_max(self) -> f64 {
        match self {
            Self::Restricted => 2.0,
            Self::Unrestricted | Self::SpinStacked => 1.0,
        }
    }
}

/// Preconditioner of the CG loop.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Preconditioner {
    /// `M = D`: `z = r / (sign(Δε) · max(|Δε|, floor))` (the module docs).
    Jacobi,
    /// `M = 1`: plain CG (`z = r`). The legacy open-shell loop ran
    /// unpreconditioned; the unrestricted system uses this so that the
    /// migration is bit-identical — switching UHF to Jacobi is a separate,
    /// deliberately non-bit-identical change.
    Identity,
}

/// What to do when the curvature `⟨p, Ap⟩_g` is not positive (design §2.2).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IndefiniteStrategy {
    /// Typed error (default): the operator is not SPD in `⟨,⟩_g` here.
    Refuse,
    /// Switch to MINRES — the anti-Hermitian response sector; selecting it is a
    /// [`crate::error::GxtbError::NotImplemented`] with `stage = "the anti-Hermitian response sector …"`
    /// today, never a silent fall back to [`IndefiniteStrategy::Refuse`].
    Minres,
}

/// The solver choices that live on the SYSTEM (they are layout decisions,
/// not tolerances — the tolerances are [`ResponseSolverConfig`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SolverPolicy {
    /// Preconditioner.
    pub preconditioner: Preconditioner,
    /// Indefinite-curvature strategy.
    pub indefinite: IndefiniteStrategy,
}

impl Default for SolverPolicy {
    fn default() -> Self {
        Self {
            preconditioner: Preconditioner::Jacobi,
            indefinite: IndefiniteStrategy::Refuse,
        }
    }
}

/// Which Krylov loop a solve ran (recorded on the solution; no silent
/// switching).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SolverKind {
    /// Jacobi-preconditioned conjugate gradients in `⟨,⟩_g`.
    PreconditionedConjugateGradient,
    /// Plain conjugate gradients in `⟨,⟩_g`.
    ConjugateGradient,
}

/// The response system: band pairs per spin and `k`, plus the layout,
/// coupling, parity and solver policy (design §2.2).
#[derive(Clone, Debug)]
pub struct ResponseSystem<S: DenseField> {
    /// `pairs[spin][k]`.
    pub pairs: Vec<Vec<KPair<S>>>,
    /// Spin structure.
    pub layout: SpinLayout,
    /// Brillouin-zone coupling of the perturbation.
    pub coupling: KCoupling,
    /// Operator parity of the perturbation.
    pub parity: OperatorParity,
    /// Preconditioner / indefinite strategy.
    pub policy: SolverPolicy,
    /// Exact ZERO MODES of `D + K̃` that the reference state carries by
    /// symmetry (the rotation of a partly filled π shell about the axis of a
    /// linear open-shell molecule, [`crate::response::axial_null`]). Empty
    /// for every other state. [`solve`] verifies each (zero curvature, a
    /// right-hand side orthogonal to it) and solves in their orthogonal
    /// complement; see [`ResponseSystem::with_null_space`].
    pub null_space: Vec<Amplitude<S>>,
    /// Soft modes whose curvature the reference does not resolve (the axial
    /// turn of a NEARLY linear molecule's π shell, see
    /// [`crate::response::soft_reference`]). Unlike [`Self::null_space`] they
    /// are projected out unconditionally and the right-hand side's component
    /// along them is DROPPED rather than refused: the caller measures what
    /// that drop costs and flags the result.
    pub soft_space: Vec<Amplitude<S>>,
    /// A soft mode of small but RESOLVED curvature, solved exactly by block
    /// elimination instead of by CG along it (see [`Deflation`] and
    /// [`ResponseSystem::with_deflated_mode`]). `None` for every other state.
    pub deflated: Option<Deflation<S>>,
    /// Set where the soft modes are a π-shell turn that a FIELD response
    /// solves around ([`crate::response::soft_reference::settle_soft_turn`]):
    /// [`solve`] then measures what each solve drops along them and flags
    /// the solution (warning, `converged = false`) when that is not small.
    pub soft_drop_check: Option<SoftDropCheck>,
}

/// How [`solve`] judges what it drops along the soft modes.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SoftDropCheck {
    /// The turn's curvature (Eh), as measured.
    pub curvature: f64,
    /// The reference is on a symmetric orientation of its π shell.
    pub oriented: bool,
}

/// Size of the dropped amplitude `|⟨q, b⟩| / |c|`, relative to the returned
/// amplitudes, above which a solve around a soft turn is flagged.
pub const SOFT_DROP_RELATIVE: f64 = 1.0e-3;

/// The block elimination of one soft mode `u` (metric-unit) out of
/// `A x = b`. With `P` the projector off `u`, `r = P A u` its coupling to the
/// rest, `z = (PAP)⁻¹ r` and the Schur complement `s = ⟨u, A u⟩ − ⟨r, z⟩`,
/// the solution is `x = y − α z + α u` with `y = (PAP)⁻¹ P b` and
/// `α = (⟨u, b⟩ − ⟨r, y⟩) / s`. The CG only ever sees `PAP`, whose spectrum
/// does not contain the soft curvature, so the condition number that a turn
/// of curvature 1e-11 Eh would bring (1e10) never reaches it.
#[derive(Clone, Debug)]
pub struct Deflation<S: DenseField> {
    /// `u`, metric-normalized.
    pub unit: Amplitude<S>,
    /// `r = P A u`.
    pub coupling: Amplitude<S>,
    /// `z = (PAP)⁻¹ r`.
    pub relaxed: Amplitude<S>,
    /// `s`, the curvature along `u` with every other rotation relaxed.
    pub schur: f64,
}

impl<S: DenseField> ResponseSystem<S> {
    /// Solve along `mode` by block elimination (see [`Deflation`]): one extra
    /// solve, for `z`, here. Returns the system and the Schur complement
    /// `s`, which the caller compares with the resolution it trusts; the
    /// system is only to be used when it does.
    pub fn with_deflated_mode(
        self,
        kernel: &mut dyn FnMut(&Density<S>) -> Result<Density<S>>,
        mode: &Amplitude<S>,
        config: &ResponseSolverConfig,
    ) -> Result<(Self, f64)> {
        mode.check_layout(&self, "ResponseSystem::with_deflated_mode")?;
        let metric = self.metric();
        let norm = metric.inner(mode, mode)?.sqrt();
        if !(norm > 1e-8) {
            return Err(GxtbError::InvalidInput(
                "with_deflated_mode: the soft mode has no length".to_string(),
            ));
        }
        let mut unit = Amplitude::zeros(&self);
        unit.add_scaled_assign(mode, 1.0 / norm)?;
        let image = operator_apply(&self, kernel, &unit)?;
        let curvature = metric.inner(&unit, &image)?;
        let mut coupling = image;
        coupling.add_scaled_assign(&unit, -curvature)?;
        let mut projected = self.clone();
        projected.soft_space.push(unit.clone());
        let relaxed = solve(&projected, kernel, &coupling, "soft-mode coupling", config)?.amplitudes;
        let schur = curvature - metric.inner(&coupling, &relaxed)?;
        let mut system = self;
        system.deflated = Some(Deflation { unit, coupling, relaxed, schur });
        Ok((system, schur))
    }

    /// Attach symmetry zero modes (see [`ResponseSystem::null_space`]). The
    /// amplitudes must be in this system's layout.
    pub fn with_null_space(mut self, modes: Vec<Amplitude<S>>) -> Result<Self> {
        for mode in &modes {
            mode.check_layout(&self, "ResponseSystem::with_null_space")?;
        }
        self.null_space = modes;
        Ok(self)
    }

    /// Attach unresolved soft modes (see [`ResponseSystem::soft_space`]).
    pub fn with_soft_space(mut self, modes: Vec<Amplitude<S>>) -> Result<Self> {
        for mode in &modes {
            mode.check_layout(&self, "ResponseSystem::with_soft_space")?;
        }
        self.soft_space = modes;
        Ok(self)
    }

    /// Validate and build.
    pub fn new(
        pairs: Vec<Vec<KPair<S>>>,
        layout: SpinLayout,
        coupling: KCoupling,
        parity: OperatorParity,
        policy: SolverPolicy,
    ) -> Result<Self> {
        if pairs.len() != layout.channels() {
            return Err(shape_error(
                &format!("ResponseSystem: spin channels for {layout:?}"),
                layout.channels(),
                pairs.len(),
            ));
        }
        for (s, spin_pairs) in pairs.iter().enumerate() {
            if spin_pairs.is_empty() {
                return Err(GxtbError::InvalidInput(format!(
                    "ResponseSystem: spin {s} has no k pairs"
                )));
            }
            for (k, pair) in spin_pairs.iter().enumerate() {
                if pair.left.f_max != layout.f_max() || pair.right.f_max != layout.f_max() {
                    return Err(GxtbError::InvalidInput(format!(
                        "ResponseSystem: pair (spin {s}, k {k}) has f_max {} / {}, but the \
                         {layout:?} layout requires {}",
                        pair.left.f_max,
                        pair.right.f_max,
                        layout.f_max()
                    )));
                }
                if !pair.weight.is_finite() || !(pair.weight > 0.0) {
                    return Err(GxtbError::InvalidInput(format!(
                        "ResponseSystem: pair (spin {s}, k {k}) has a non-positive weight {}",
                        pair.weight
                    )));
                }
                let (nao_l, _) = S::dense_shape(&pair.left.c);
                let (nao_r, _) = S::dense_shape(&pair.right.c);
                if nao_l != nao_r {
                    return Err(shape_error(
                        &format!("ResponseSystem: AO dimension of pair (spin {s}, k {k})"),
                        nao_l,
                        nao_r,
                    ));
                }
            }
            if coupling == KCoupling::Molecular && spin_pairs.len() != 1 {
                return Err(GxtbError::InvalidInput(format!(
                    "ResponseSystem: a molecular system has exactly one k pair per spin, got {}",
                    spin_pairs.len()
                )));
            }
        }
        Ok(Self {
            pairs,
            layout,
            coupling,
            parity,
            policy,
            null_space: Vec::new(),
            soft_space: Vec::new(),
            deflated: None,
            soft_drop_check: None,
        })
    }

    /// Whether the amplitude layout carries the antiresonant block
    /// (`Bloch { q ≠ 0 }` only, design §2.2 trap 1).
    pub fn stores_antiresonant(&self) -> bool {
        matches!(self.coupling, KCoupling::Bloch { q } if !is_gamma(&q))
    }

    /// The signed-occupation metric of this system.
    pub fn metric(&self) -> SignedOccupationMetric<'_, S> {
        SignedOccupationMetric { system: self }
    }

    /// Typed refusal for everything but the single-`k` molecular/Γ case
    /// (the q-phased kernel owns `Bloch { q ≠ 0 }` and `BlochDk`).
    fn require_molecular(&self, what: &str) -> Result<()> {
        match self.coupling {
            KCoupling::Molecular => Ok(()),
            KCoupling::Bloch { q } if is_gamma(&q) => Err(GxtbError::NotImplemented {
                feature: format!(
                    "{what}: the Γ-only periodic system (KCoupling::Bloch {{ q = 0 }}; a Γ cell \
                     is solved today as KCoupling::Molecular)"
                ),
                stage: "the q-phased kernel (design §3)".to_string(),
            }),
            KCoupling::Bloch { q } => Err(GxtbError::NotImplemented {
                feature: format!(
                    "{what}: the q ≠ 0 Bloch pair (q = [{}, {}, {}], k-stacked density image and \
                     antiresonant block)",
                    q[0], q[1], q[2]
                ),
                stage: "the q-phased kernel (design §3)".to_string(),
            }),
            KCoupling::BlochDk { axis } => Err(GxtbError::NotImplemented {
                feature: format!("{what}: the d/dk perturbation (axis {axis})"),
                stage: "the periodic electric-field response (design §6)".to_string(),
            }),
        }
    }

    /// The layouts [`solve`] / [`delta_density`] / [`operator_apply`] handle:
    /// the single-`k` molecular / Γ case, and the `q = 0` k-STACK of the
    /// `d/dk` (PBC electric field) perturbation of design §6 (the periodic electric-field response), whose
    /// pairs all satisfy `left = right` (same `k`) and whose density image is
    /// one block per `k`. Everything else is still the q-phased kernel's business.
    fn require_solvable(&self, what: &str) -> Result<()> {
        match self.coupling {
            KCoupling::BlochDk { .. } => Ok(()),
            _ => self.require_molecular(what),
        }
    }

    /// Whether this system is the design §6 k-stack.
    pub fn is_k_stacked(&self) -> bool {
        matches!(self.coupling, KCoupling::BlochDk { .. })
    }

    /// The system's Fermi–Dirac smearing (metallic DFPT, theory §17), or `None`
    /// for the integer-filling path.
    ///
    /// Every band block of a metallic system must carry the SAME `(kT, μ,
    /// f_max)`: `μ` is one number for the whole crystal (theory §17.4), so a
    /// per-k Fermi level is not a refinement but a bug, and a MIXED system
    /// (some blocks smeared, some integer) is refused by name rather than
    /// silently treated as one or the other.
    pub fn smearing(&self) -> Result<Option<FermiDiracSmearing>> {
        let mut found: Option<FermiDiracSmearing> = None;
        let mut integer_seen = false;
        for (s, spin_pairs) in self.pairs.iter().enumerate() {
            for (k, pair) in spin_pairs.iter().enumerate() {
                for (side, block) in [("k+q", &pair.left), ("k", &pair.right)] {
                    match block.occupancy() {
                        Occupancy::Integer => integer_seen = true,
                        Occupancy::Smeared(smearing) => match found {
                            None => found = Some(smearing),
                            Some(first) if first == smearing => {}
                            Some(first) => {
                                return Err(GxtbError::InvalidInput(format!(
                                    "ResponseSystem: block (spin {s}, k {k}, {side}) carries \
                                     kT = {} Eh / μ = {} Eh / f_max = {}, but an earlier block \
                                     carries kT = {} Eh / μ = {} Eh / f_max = {}. The chemical \
                                     potential is ONE number for the whole crystal (theory \
                                     §17.4); a per-k Fermi level is a bug, not a refinement",
                                    smearing.kt(),
                                    smearing.fermi_level(),
                                    smearing.f_max(),
                                    first.kt(),
                                    first.fermi_level(),
                                    first.f_max()
                                )));
                            }
                        },
                    }
                }
            }
        }
        if found.is_some() && integer_seen {
            return Err(GxtbError::InvalidInput(
                "ResponseSystem: some band blocks are Fermi-smeared and some carry integer \
                 occupations. A mixed system has no single reference state — the occupation \
                 response (theory §17) would be computed on part of it and skipped on the rest, \
                 which breaks the δN = 0 constraint that determines δμ"
                    .to_string(),
            ));
        }
        Ok(found)
    }
}

impl ResponseSystem<f64> {
    /// The molecular / Γ closed-shell system over a legacy propagator
    /// (`f_max = 2`, Jacobi PCG — the `solve_cphf` configuration).
    pub fn molecular_restricted(propagator: &OccVirtResponsePropagator) -> Result<Self> {
        let block = BandBlock::from_propagator(propagator, SpinLayout::Restricted.f_max())?;
        Self::new(
            vec![vec![KPair::gamma(block)]],
            SpinLayout::Restricted,
            KCoupling::Molecular,
            OperatorParity::Hermitian,
            SolverPolicy::default(),
        )
    }

    /// The molecular open-shell system over the legacy coupled UCPHF system
    /// (`f_max = 1` per spin, UNPRECONDITIONED CG — the `UcphfSystem::solve`
    /// configuration, kept so the migration is bit-identical).
    pub(crate) fn molecular_unrestricted(system: &UcphfSystem) -> Result<Self> {
        let f_max = SpinLayout::Unrestricted.f_max();
        let alpha = BandBlock::from_propagator(&system.alpha, f_max)?;
        let beta = BandBlock::from_propagator(&system.beta, f_max)?;
        Self::new(
            vec![vec![KPair::gamma(alpha)], vec![KPair::gamma(beta)]],
            SpinLayout::Unrestricted,
            KCoupling::Molecular,
            OperatorParity::Hermitian,
            SolverPolicy {
                preconditioner: Preconditioner::Identity,
                indefinite: IndefiniteStrategy::Refuse,
            },
        )
    }
}

fn is_gamma(q: &[f64; 3]) -> bool {
    q[0] == 0.0 && q[1] == 0.0 && q[2] == 0.0
}

fn shape_error(context: &str, expected: usize, actual: usize) -> GxtbError {
    GxtbError::DimensionMismatch {
        context: context.to_string(),
        expected: expected.to_string(),
        actual: actual.to_string(),
    }
}

// ---------------------------------------------------------------------------
// Metric
// ---------------------------------------------------------------------------

/// The signed occupation-difference metric `⟨X,Y⟩_g` (`CONV-METRIC`,
/// design §2.2, theory §2) of one [`ResponseSystem`] — the single owner
/// of the weights `g_mn = f_n(k) − f_m(k+q)` and of the accumulation order.
#[derive(Clone, Copy, Debug)]
pub struct SignedOccupationMetric<'a, S: DenseField> {
    system: &'a ResponseSystem<S>,
}

impl<S: DenseField> SignedOccupationMetric<'_, S> {
    /// `g_mn = f_n(right) − f_m(left)` for one pair.
    pub fn weight(pair: &KPair<S>, m: usize, n: usize) -> f64 {
        signed_occupation_metric(pair.right.f[n], pair.left.f[m])
    }

    /// The RESONANT block's owned weight: `g_mn` when `g_mn > 0`, else `0`
    /// (theory §17.5 "block layout and the double-counting trap").
    ///
    /// Under fractional filling `occ = {f > 0}` and `virt = {f < f_max}`
    /// OVERLAP, so a band pair whose two members are both partially occupied
    /// lies inside BOTH the resonant rectangle (`virt(k+q) × occ(k)`) and the
    /// antiresonant one (`occ(k+q) × virt(k)`) and would enter `δP` twice.
    /// Ownership by the SIGN of `g` partitions the pairs exactly once, and the
    /// self-pair `m = n` (possible only once the two sets overlap) has `g = 0`
    /// and is owned by neither — it is the occupation response's diagonal
    /// (theory (17.13)), not an amplitude.
    ///
    /// At integer filling every entry of the resonant rectangle already has
    /// `g = +f_max`, so this returns the same bits as [`Self::weight`] and the
    /// integer path is untouched.
    pub fn resonant_weight(pair: &KPair<S>, m: usize, n: usize) -> f64 {
        let g = Self::weight(pair, m, n);
        if g > 0.0 { g } else { 0.0 }
    }

    /// The ANTIRESONANT block's owned weight: `g_mn` when `g_mn < 0`, else `0`
    /// — the mirror of [`Self::resonant_weight`], and the same bits as
    /// [`Self::weight`] (`−f_max`) at integer filling.
    pub fn antiresonant_weight(pair: &KPair<S>, m: usize, n: usize) -> f64 {
        let g = Self::weight(pair, m, n);
        if g < 0.0 { g } else { 0.0 }
    }

    /// `⟨X,Y⟩_g = Σ_s Σ_k w_k Σ_mn g_mn Re(conj(X_mn) Y_mn)`.
    ///
    /// Accumulation order (bit-identity at `f64`): per block the occupied
    /// index is the OUTER loop and the virtual index the inner one, each term
    /// is `(g·x)·y`, the block sum starts at `0.0`, and the `(spin, k)`
    /// partial sums are added left to right — the legacy `inner_product_f`
    /// order, minus its uniform factor 2.
    pub fn inner(&self, x: &Amplitude<S>, y: &Amplitude<S>) -> Result<f64> {
        x.check_layout(self.system, "metric: left amplitude")?;
        y.check_layout(self.system, "metric: right amplitude")?;
        let mut total: Option<f64> = None;
        for (spin_pairs, (xs, ys)) in self
            .system
            .pairs
            .iter()
            .zip(x.blocks.iter().zip(y.blocks.iter()))
        {
            for (pair, (xb, yb)) in spin_pairs.iter().zip(xs.iter().zip(ys.iter())) {
                let value = pair.weight * Self::block_inner(pair, xb, yb);
                total = Some(match total {
                    None => value,
                    Some(acc) => acc + value,
                });
            }
        }
        Ok(total.unwrap_or(0.0))
    }

    /// The complex bilinear form `Σ_s Σ_k w_k Σ_mn g_mn X_mn Y_mn` — NO
    /// conjugation and NO real part (design §2.2): the pairing the
    /// `D(q)` / `E⁽³⁾` contractions of later stages use. Identical to
    /// [`Self::inner`] on a real system.
    pub fn bilinear(&self, x: &Amplitude<S>, y: &Amplitude<S>) -> Result<S> {
        x.check_layout(self.system, "bilinear: left amplitude")?;
        y.check_layout(self.system, "bilinear: right amplitude")?;
        let mut total: Option<S> = None;
        for (spin_pairs, (xs, ys)) in self
            .system
            .pairs
            .iter()
            .zip(x.blocks.iter().zip(y.blocks.iter()))
        {
            for (pair, (xb, yb)) in spin_pairs.iter().zip(xs.iter().zip(ys.iter())) {
                let value = S::from_f64(pair.weight) * Self::block_bilinear(pair, xb, yb);
                total = Some(match total {
                    None => value,
                    Some(acc) => acc + value,
                });
            }
        }
        Ok(total.unwrap_or_else(S::zero))
    }

    fn block_inner(pair: &KPair<S>, x: &AmpBlock<S>, y: &AmpBlock<S>) -> f64 {
        let mut acc = 0.0;
        for (n_pos, &n) in pair.right.occupied.iter().enumerate() {
            for (m_pos, &m) in pair.left.virtuals.iter().enumerate() {
                let gx = S::from_f64(Self::resonant_weight(pair, m, n))
                    * S::dense_get(&x.resonant, m_pos, n_pos);
                acc += gx.real_product(S::dense_get(&y.resonant, m_pos, n_pos));
            }
        }
        if let (Some(xa), Some(ya)) = (x.antiresonant.as_ref(), y.antiresonant.as_ref()) {
            for (n_pos, &n) in pair.right.virtuals.iter().enumerate() {
                for (m_pos, &m) in pair.left.occupied.iter().enumerate() {
                    let gx = S::from_f64(Self::antiresonant_weight(pair, m, n))
                        * S::dense_get(xa, m_pos, n_pos);
                    acc += gx.real_product(S::dense_get(ya, m_pos, n_pos));
                }
            }
        }
        acc
    }

    fn block_bilinear(pair: &KPair<S>, x: &AmpBlock<S>, y: &AmpBlock<S>) -> S {
        let mut acc = S::zero();
        for (n_pos, &n) in pair.right.occupied.iter().enumerate() {
            for (m_pos, &m) in pair.left.virtuals.iter().enumerate() {
                let gx = S::from_f64(Self::resonant_weight(pair, m, n))
                    * S::dense_get(&x.resonant, m_pos, n_pos);
                acc = acc + gx * S::dense_get(&y.resonant, m_pos, n_pos);
            }
        }
        if let (Some(xa), Some(ya)) = (x.antiresonant.as_ref(), y.antiresonant.as_ref()) {
            for (n_pos, &n) in pair.right.virtuals.iter().enumerate() {
                for (m_pos, &m) in pair.left.occupied.iter().enumerate() {
                    let gx = S::from_f64(Self::antiresonant_weight(pair, m, n))
                        * S::dense_get(xa, m_pos, n_pos);
                    acc = acc + gx * S::dense_get(ya, m_pos, n_pos);
                }
            }
        }
        acc
    }
}

// ---------------------------------------------------------------------------
// Degeneracy screen (design §2.2)
// ---------------------------------------------------------------------------

/// The smallest `|ε_m(k+q) − ε_n(k)|` over the pairs that are IN the
/// equations (`g_mn ≠ 0`), and where it sits.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DenominatorScreen {
    /// The gap (Eh).
    pub gap: f64,
    /// Spin channel of the pair.
    pub spin: usize,
    /// `k` index of the pair.
    pub k: usize,
    /// Band `m` at `k+q` (left).
    pub left_band: usize,
    /// Band `n` at `k` (right).
    pub right_band: usize,
}

/// The degeneracy screen of design §2.2: over every pair with a
/// NONZERO occupation difference — the resonant block and, when stored, the
/// antiresonant one, i.e. both directions — the smallest energy denominator.
/// Pairs with `g = 0` (occupied–occupied, virtual–virtual) are not in the
/// equations and are deliberately not screened, so a degenerate HOMO pair of
/// a molecule is not a refusal.
///
/// `None` when there is no pair at all (a fully occupied basis: a single
/// atom whose only function is occupied, or a spin block with no occupied
/// or no virtual function). That is NOT a refusal either: there is nothing
/// to perturb, the response is identically zero, and [`solve`] returns the
/// trivial converged solution — exactly what the legacy `solve_cphf` /
/// `UcphfSystem::solve` did (the single-atom analytic Hessians in
/// `tests/edge_cases.rs` are the gate; cycle 14 caught this
/// as a typed error where a zero matrix was expected).
pub fn minimum_denominator<S: DenseField>(system: &ResponseSystem<S>) -> Option<DenominatorScreen> {
    let anti = system.stores_antiresonant();
    let mut best: Option<DenominatorScreen> = None;
    let mut consider = |gap: f64, spin, k, left_band, right_band| {
        if best.is_none_or(|b| gap < b.gap) {
            best = Some(DenominatorScreen {
                gap,
                spin,
                k,
                left_band,
                right_band,
            });
        }
    };
    for (spin, spin_pairs) in system.pairs.iter().enumerate() {
        for (k, pair) in spin_pairs.iter().enumerate() {
            // The `!= 0.0` guards are what keep a pair with `g = 0` out of the
            // screen — the rule this function's own doc states. At integer
            // filling nothing is ever masked and they are no-ops; under a
            // Fermi filling the occ and virt sets overlap, so the rectangles
            // contain the self-pair `m = n` (`g = 0`, `Δε = 0`), which is the
            // occupation response's diagonal and not a denominator at all.
            for &n in &pair.right.occupied {
                for &m in &pair.left.virtuals {
                    if SignedOccupationMetric::<S>::resonant_weight(pair, m, n) != 0.0 {
                        consider((pair.left.eps[m] - pair.right.eps[n]).abs(), spin, k, m, n);
                    }
                }
            }
            if anti {
                for &n in &pair.right.virtuals {
                    for &m in &pair.left.occupied {
                        if SignedOccupationMetric::<S>::antiresonant_weight(pair, m, n) != 0.0 {
                            consider((pair.left.eps[m] - pair.right.eps[n]).abs(), spin, k, m, n);
                        }
                    }
                }
            }
        }
    }
    best
}

/// [`minimum_denominator`] turned into the guard: a typed refusal naming the
/// pair and the gap when it is below `min_denominator`. NaN-safe (`!(gap >= min)`).
/// `Ok(None)` is the empty pair set (see [`minimum_denominator`]): nothing to
/// screen, the solve is trivial.
pub fn screen_denominators<S: DenseField>(
    system: &ResponseSystem<S>,
    min_denominator: f64,
) -> Result<Option<DenominatorScreen>> {
    let Some(screen) = minimum_denominator(system) else {
        return Ok(None);
    };
    // metallic DFPT (theory §17.5): under Fermi–Dirac filling a small denominator
    // is NOT a refusal, because the occupation difference vanishes with it and
    // the ratio Θ = g/Δε stays bounded by f_max/(4kT). The screen becomes
    // `metallic_screen`, which reports the bound instead of refusing — and
    // still refuses non-finiteness, which is a real failure at any filling.
    if system.smearing()?.is_some() {
        metallic_screen(system)?;
        return Ok(Some(screen));
    }
    if !(screen.gap >= min_denominator) {
        return Err(GxtbError::InvalidInput(format!(
            "response solve refused (design §2.2 degeneracy screen): the smallest energy \
             denominator |ε_m − ε_n| over the occupied–virtual pairs is {:.3e} Eh at spin {}, \
             k {}, bands m = {} (k+q) / n = {} (k), below min_denominator = {:.1e} Eh; the \
             response operator is ill-conditioned here (metallic filling or an accidental \
             crossing) and the solve would be wrong rather than slow",
            screen.gap, screen.spin, screen.k, screen.left_band, screen.right_band, min_denominator
        )));
    }
    Ok(Some(screen))
}

// ---------------------------------------------------------------------------
// Metallic DFPT: the metallic screen and the occupation response (theory §17)
// ---------------------------------------------------------------------------

/// What replaces [`screen_denominators`]'s refusal under Fermi–Dirac filling
/// (theory §17.5): the largest regularised ratio `Θ` over the pairs that are
/// in the equations, the bound `f_max/(4kT)` it must respect, and where the
/// smallest denominator sits so the two can be reported side by side.
///
/// The point of the report is gate 7: the pair that USED to trip
/// `min_denominator` is named, and `max_ratio` shows the new path is finite
/// and bounded exactly there.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MetallicScreen {
    /// `max Θ_mn` over the active pairs (Eh⁻¹).
    pub max_ratio: f64,
    /// `f_max/(4 kT)` — theory (17.11). `max_ratio ≤ ratio_bound` always.
    pub ratio_bound: f64,
    /// The smallest `|Δε|` over the same pairs (Eh) — the number the integer
    /// path would have refused on.
    pub min_gap: f64,
    /// `Θ` of the pair that attains `min_gap`.
    pub ratio_at_min_gap: f64,
    /// `D_F = Σ_nk w_k Θ_nn` (Eh⁻¹): the smeared density of states at the
    /// Fermi level. `> 0` is what MAKES a system metallic here — everything
    /// about `δμ` and `δf` is proportional to it (theory §17.4).
    pub fermi_dos: f64,
    /// Number of bands with a non-vanishing `Θ_nn`, i.e. the diagonal
    /// unknowns of theory (17.15), summed over spin and `k`.
    pub partial_bands: usize,
}

/// The metallic DFPT screen (theory §17.5/§17.9): walk the pairs that are in the
/// equations and measure `Θ`.
///
/// Refuses only on NON-FINITENESS or on a violation of the analytic bound
/// (17.11) — both of which mean the smearing model and the stored occupations
/// have come apart, not that the state is hard. It never refuses on a small
/// denominator: that is the whole point of the stage.
///
/// `Ok(None)` when the system is not smeared, or when there is no active pair
/// at all (the [`minimum_denominator`] empty case).
pub fn metallic_screen<S: DenseField>(
    system: &ResponseSystem<S>,
) -> Result<Option<MetallicScreen>> {
    let Some(smearing) = system.smearing()? else {
        return Ok(None);
    };
    let anti = system.stores_antiresonant();
    let bound = smearing.ratio_bound();
    let mut max_ratio = 0.0f64;
    let mut min_gap = f64::INFINITY;
    let mut ratio_at_min_gap = 0.0f64;
    let mut any = false;
    let mut fermi_dos = 0.0f64;
    let mut partial_bands = 0usize;
    for spin_pairs in system.pairs.iter() {
        for pair in spin_pairs.iter() {
            // Diagonal weights (theory (17.8)) live on the RIGHT block, which
            // is the `k` of the pair; `left` is `k+q` and is the same set of
            // grid points over the whole stack, so counting it too would
            // double `D_F`.
            for band in pair.right.partial() {
                partial_bands += 1;
                fermi_dos += pair.weight * smearing.diagonal_ratio(pair.right.eps[band]);
            }
            let mut consider = |m: usize, n: usize| -> Result<()> {
                let gap = pair.left.eps[m] - pair.right.eps[n];
                let theta = smearing.ratio(
                    pair.left.eps[m],
                    pair.left.f[m],
                    pair.right.eps[n],
                    pair.right.f[n],
                );
                if !theta.is_finite() || theta < 0.0 {
                    return Err(GxtbError::InvalidInput(format!(
                        "metallic screen: the regularised occupation ratio Θ = {theta} at bands \
                         m = {m} (k+q, ε = {} Eh, f = {}) / n = {n} (k, ε = {} Eh, f = {}) is not \
                         a non-negative finite number. Fermi–Dirac is strictly decreasing, so \
                         g_mn and Δε_mn always share a sign and Θ ≥ 0 (theory (17.9)); this means \
                         the stored occupations and the smearing model have come apart",
                        pair.left.eps[m], pair.left.f[m], pair.right.eps[n], pair.right.f[n]
                    )));
                }
                if !(theta <= bound * (1.0 + 1.0e-9)) {
                    return Err(GxtbError::InvalidInput(format!(
                        "metallic screen: Θ = {theta:.6e} Eh⁻¹ at bands m = {m} / n = {n} exceeds \
                         the analytic bound f_max/(4kT) = {bound:.6e} Eh⁻¹ (theory (17.11)). The \
                         bound holds for every pair of a Fermi–Dirac state, so exceeding it means \
                         the occupations are not Fermi–Dirac at the stored (kT, μ)"
                    )));
                }
                any = true;
                max_ratio = max_ratio.max(theta);
                if gap.abs() < min_gap {
                    min_gap = gap.abs();
                    ratio_at_min_gap = theta;
                }
                Ok(())
            };
            for &n in &pair.right.occupied {
                for &m in &pair.left.virtuals {
                    if SignedOccupationMetric::<S>::resonant_weight(pair, m, n) != 0.0 {
                        consider(m, n)?;
                    }
                }
            }
            if anti {
                for &n in &pair.right.virtuals {
                    for &m in &pair.left.occupied {
                        if SignedOccupationMetric::<S>::antiresonant_weight(pair, m, n) != 0.0 {
                            consider(m, n)?;
                        }
                    }
                }
            }
        }
    }
    if !any {
        return Ok(None);
    }
    Ok(Some(MetallicScreen {
        max_ratio,
        ratio_bound: bound,
        min_gap,
        ratio_at_min_gap,
        fermi_dos,
        partial_bands,
    }))
}

/// The Fermi-level shift `δμ` and the occupation response `δf_nk`
/// (theory §17.4, de Gironcoli).
#[derive(Clone, Debug, PartialEq)]
pub struct OccupationResponse {
    /// `δμ` (Eh). Exactly `0` at `q ≠ 0` (theory (17.6)), on the integer path,
    /// and whenever `fermi_dos` is below [`FERMI_DOS_FLOOR`].
    pub delta_mu: f64,
    /// `D_F = Σ_nk w_k Θ_nk` (Eh⁻¹) — the denominator of (17.7).
    pub fermi_dos: f64,
    /// `δf_nk`, indexed `[spin][k][band]`, in the layout of the system's
    /// RIGHT blocks. All zero unless the system is smeared and `q = 0`.
    pub delta_f: Vec<Vec<Vec<f64>>>,
    /// The MEASURED `Σ_nk w_k δf_nk` (gate 3). Zero by construction, so any
    /// non-round-off value is a bug in this function, not in the caller.
    pub electron_defect: f64,
    /// `max |δf_nk|` — the non-vacuity number of gates 1 and 6.
    pub max_delta_f: f64,
    /// At `q ≠ 0`: the worst `|δε_nn|` the caller supplied, which theory
    /// (17.6) says must vanish. `None` at `q = 0`.
    pub finite_q_defect: Option<f64>,
}

/// `D_F` below this (Eh⁻¹ per cell) is "no states at the Fermi level": `δμ` is
/// undetermined because the `δN = 0` constraint is vacuous, and the convention
/// of theory §17.4 sets it to `0`.
///
/// It is deliberately far below any physical metallic DOS (a metal at
/// `kT = 0.01` Eh has `D_F ~ 1/kT ~ 10²`) and far above the `e^{−G/2kT}`
/// underflow debris of a gapped system, so the branch is never ambiguous. When
/// it fires, the NUMERATOR of (17.7) is asserted to vanish on the same scale.
pub const FERMI_DOS_FLOOR: f64 = 1.0e-12;

/// Build the occupation response from the first-order eigenvalue shifts
/// `δε_nk = [Cᴴ(F⁽¹⁾ − ε_nk S^{(a)})C]_nn` of theory (17.5).
///
/// `delta_eps` is indexed `[spin][k][band]` against the system's RIGHT blocks
/// (the `k` side of each pair). The caller owns (17.5) itself, because the
/// FULL first-order Fock is the caller's object; this function owns the
/// constraint (17.7)–(17.8) and nothing else.
///
/// Three regimes, all typed:
///
/// - **Integer filling** — `Θ ≡ 0`, so the response is identically zero and
///   this returns the trivial answer. Callers may therefore call it
///   unconditionally.
/// - **`q ≠ 0`** — theory (17.6): `δε_nk` must vanish band by band. It is
///   CHECKED against `tolerance` (worst value recorded in `finite_q_defect`)
///   and refused if it does not, because a non-vanishing diagonal at finite
///   `q` means the perturbation is not the `q` it claims to be.
/// - **`q = 0`, smeared** — (17.7) determines `δμ`, (17.8) gives `δf`, and
///   `Σ w δf` is measured.
///
/// The UNRESTRICTED layout is a typed deferral **at this entry**, and the
/// reason is the SHAPE of the answer rather than the physics: the physics
/// landed as [`crate::hessian::metallic::UnrestrictedSmearedState`],
/// which carries TWO separately conserved particle numbers, two constraints
/// and two multipliers `δμ_α ≠ δμ_β`. [`OccupationResponse`] holds ONE scalar
/// [`OccupationResponse::delta_mu`], and (17.7) is solved below as ONE
/// constraint summed over the spin channels — a shared reservoir, which would
/// let spin flow between the channels at first order. See the refusal itself
/// for what has to exist before the two-multiplier form can be written here.
pub fn occupation_response<S: DenseField>(
    system: &ResponseSystem<S>,
    delta_eps: &[Vec<Vec<f64>>],
    tolerance: f64,
) -> Result<OccupationResponse> {
    if delta_eps.len() != system.pairs.len() {
        return Err(shape_error(
            "occupation_response: spin channels of δε",
            system.pairs.len(),
            delta_eps.len(),
        ));
    }
    let mut delta_f: Vec<Vec<Vec<f64>>> = Vec::with_capacity(system.pairs.len());
    for (spin_pairs, spin_eps) in system.pairs.iter().zip(delta_eps.iter()) {
        if spin_eps.len() != spin_pairs.len() {
            return Err(shape_error(
                "occupation_response: k points of δε",
                spin_pairs.len(),
                spin_eps.len(),
            ));
        }
        let mut per_k = Vec::with_capacity(spin_pairs.len());
        for (pair, eps) in spin_pairs.iter().zip(spin_eps.iter()) {
            if eps.len() != pair.right.bands() {
                return Err(shape_error(
                    "occupation_response: bands of δε",
                    pair.right.bands(),
                    eps.len(),
                ));
            }
            if let Some((band, value)) = eps.iter().enumerate().find(|(_, v)| !v.is_finite()) {
                return Err(GxtbError::InvalidInput(format!(
                    "occupation_response: non-finite δε = {value} at band {band}"
                )));
            }
            per_k.push(vec![0.0; pair.right.bands()]);
        }
        delta_f.push(per_k);
    }

    let Some(smearing) = system.smearing()? else {
        // Integer filling: Θ ≡ 0 (theory §17.4, third bullet).
        return Ok(OccupationResponse {
            delta_mu: 0.0,
            fermi_dos: 0.0,
            delta_f,
            electron_defect: 0.0,
            max_delta_f: 0.0,
            finite_q_defect: None,
        });
    };
    if system.layout == SpinLayout::Unrestricted {
        return Err(GxtbError::NotImplemented {
            feature: "the occupation response of an OPEN-SHELL metal THROUGH A ResponseSystem. \
                      The physics is not the gap: it landed as \
                      hessian::metallic::UnrestrictedSmearedState, where each channel is filled \
                      against its OWN electron count, so N_α and N_β are separately conserved \
                      and there are TWO constraints with TWO multipliers δμ_α ≠ δμ_β (never a \
                      shared δμ, which would let spin flow between the channels at first \
                      order). What is missing is that shape HERE: OccupationResponse carries ONE \
                      scalar delta_mu and (17.7) is solved below as ONE constraint summed over \
                      the spin channels, so this entry could only return a shared reservoir. The \
                      consumer waiting on it is the PERIODIC open-shell metal (dfpt::solve_q, a \
                      per-spin k-stacked KPair pair), and whether ITS two channels are \
                      separately conserved is a property of a k-stacked unrestricted SCF this \
                      crate does not have yet — hessian::metallic records that a periodic pair \
                      may legitimately share one reservoir — so the two-multiplier form is \
                      derived against that state rather than transplanted from the molecular one"
                .to_string(),
            stage: "open-shell metallic DFPT (design §3 'what remains is the PERIODIC open-shell metal'; design §15 \
                    metals / fractional occupation)"
                .to_string(),
        });
    }
    if system.is_k_stacked() {
        return Err(GxtbError::NotImplemented {
            feature: "the occupation response under the d/dk (PBC uniform-field) perturbation of \
                      a METAL. Theory §17 derives δf from the first-order eigenvalue shift of a \
                      scalar perturbation (17.5); d/dk is not one, and a metal has no static ε∞ \
                      to compute in the first place — the field response there is a conductivity, \
                      a different object with a different set of gates"
                .to_string(),
            stage: "metallic DFPT (design §6 (the periodic electric-field response) / design §15 metals / fractional occupation)".to_string(),
        });
    }

    // Theory (17.6): a q ≠ 0 perturbation has no diagonal, so δε must vanish
    // band by band and δμ = δf = 0. Measured, not assumed.
    if system.stores_antiresonant() {
        let mut worst = 0.0f64;
        for spin_eps in delta_eps.iter() {
            for eps in spin_eps.iter() {
                for &value in eps.iter() {
                    worst = worst.max(value.abs());
                }
            }
        }
        if !(worst <= tolerance) {
            return Err(GxtbError::InvalidInput(format!(
                "occupation_response: the first-order eigenvalue shift at q ≠ 0 is {worst:.3e} Eh, \
                 above the tolerance {tolerance:.1e}. Theory (17.6): a perturbation of Bloch \
                 wavevector q ∉ reciprocal lattice has matrix elements only between ψ_(m,k+q) and \
                 ψ_(n,k), so its DIAGONAL element vanishes identically and there is no occupation \
                 response and no Fermi-level shift. A non-vanishing diagonal means the \
                 perturbation is not the q it claims to be"
            )));
        }
        return Ok(OccupationResponse {
            delta_mu: 0.0,
            fermi_dos: 0.0,
            delta_f,
            electron_defect: 0.0,
            max_delta_f: 0.0,
            finite_q_defect: Some(worst),
        });
    }

    // q = 0, smeared: (17.7) then (17.8).
    let mut fermi_dos = 0.0f64;
    let mut numerator = 0.0f64;
    for (spin_pairs, spin_eps) in system.pairs.iter().zip(delta_eps.iter()) {
        for (pair, eps) in spin_pairs.iter().zip(spin_eps.iter()) {
            // Only the PARTIALLY occupied bands carry a diagonal unknown
            // (theory (17.15)); see `BandBlock::partial` / `OCCUPATION_RESOLUTION`.
            for band in pair.right.partial() {
                let theta = smearing.diagonal_ratio(pair.right.eps[band]);
                fermi_dos += pair.weight * theta;
                numerator += pair.weight * theta * eps[band];
            }
        }
    }
    let delta_mu = if fermi_dos > FERMI_DOS_FLOOR {
        numerator / fermi_dos
    } else {
        // Gapped / kT → 0: the δN = 0 constraint is vacuous, so it has no
        // multiplier. Assert the numerator vanished on the same scale — if it
        // did not, a partially occupied band was missed and the state is not
        // what it claims to be (theory §17.4, second bullet).
        if !(numerator.abs() <= FERMI_DOS_FLOOR * (1.0 + numerator.abs().max(1.0))) {
            return Err(GxtbError::InvalidInput(format!(
                "occupation_response: the Fermi-level density of states is {fermi_dos:.3e} Eh⁻¹ \
                 (below the floor {FERMI_DOS_FLOOR:.1e}), so the δN = 0 constraint is vacuous and \
                 δμ has no multiplier — but the numerator Σ w Θ δε is {numerator:.3e}, which it \
                 cannot be if every Θ vanished. A partially occupied band was missed"
            )));
        }
        0.0
    };
    let mut electron_defect = 0.0f64;
    let mut max_delta_f = 0.0f64;
    for ((spin_pairs, spin_eps), out) in system
        .pairs
        .iter()
        .zip(delta_eps.iter())
        .zip(delta_f.iter_mut())
    {
        for ((pair, eps), row) in spin_pairs.iter().zip(spin_eps.iter()).zip(out.iter_mut()) {
            for band in pair.right.partial() {
                let theta = smearing.diagonal_ratio(pair.right.eps[band]);
                let df = -theta * (eps[band] - delta_mu);
                row[band] = df;
                electron_defect += pair.weight * df;
                max_delta_f = max_delta_f.max(df.abs());
            }
        }
    }
    Ok(OccupationResponse {
        delta_mu,
        fermi_dos,
        delta_f,
        electron_defect,
        max_delta_f,
        finite_q_defect: None,
    })
}

// ---------------------------------------------------------------------------
// Operator
// ---------------------------------------------------------------------------

/// The density image `δP(U) = Σ_s Σ_k w_k C_L (g ∘ U) C_Rᴴ` (design §2.2).
///
/// Molecular / Γ (single `k`, `left = right`): the antiresonant block is
/// `−conj(U)ᵀ` and is not stored, so the image is the Hermitian embedding
/// `C M Cᴴ` with `M_mn = g_mn U_mn`, `M_nm = conj(M_mn)` — at `f64` the
/// legacy square embedding on small references. Larger integer-filled
/// molecular references use the equivalent occupied and virtual blocks.
///
/// # The ANTI-HERMITIAN sector (design §2.2, §8.2)
///
/// [`OperatorParity::AntiHermitian`] changes ONE thing here: the partner
/// entry. The stored amplitude is `Ũ`, the real quantity factored out of
/// `U = iŨ` (design §8.2), so the Hermitian embedding of the TRUE amplitude
/// `iŨ` reads
///
/// ```text
///   M_mn = i g_mn Ũ_mn ,   M_nm = conj(i g_mn Ũ_mn) = −i g_mn conj(Ũ_mn) ,
/// ```
///
/// and dividing the common `i` out (`δP = iA`) leaves
///
/// ```text
///   A_mn = g_mn Ũ_mn ,   A_nm = −g_mn conj(Ũ_mn) ,
/// ```
///
/// i.e. `−value.conj()` where the Hermitian sector writes `+value.conj()`.
/// At `f64` that is a plain sign flip and `A` comes out REAL ANTISYMMETRIC,
/// which is exactly the sector the exchange kernel of
/// [`crate::magnetic::susceptibility::antisymmetric_exchange_kernel`] is
/// defined on. Nothing else in the loop changes: the amplitudes, the metric,
/// the denominators and the MO projection of [`operator_apply`] are the same
/// real objects, because the two `i`'s of `⟨iŨ, K[iA]⟩` cancel.
pub fn delta_density<S: DenseField>(
    system: &ResponseSystem<S>,
    amplitudes: &Amplitude<S>,
) -> Result<Density<S>> {
    system.require_solvable("delta_density")?;
    amplitudes.check_layout(system, "delta_density")?;
    // The partner entry of the embedding: `+conj` closes the HERMITIAN
    // sector, `−conj` the ANTI-HERMITIAN one (docs above). It is a property
    // of the system's declared parity, never of the caller. The Hermitian
    // branch is written out separately rather than as a `±1` factor so that
    // its operation sequence — and therefore its bit-parity with the legacy
    // `amplitudes_to_ao_density` — is untouched by this sector existing.
    let antihermitian = system.parity == OperatorParity::AntiHermitian;
    let mut spin = Vec::with_capacity(system.pairs.len());
    for (spin_pairs, spin_blocks) in system.pairs.iter().zip(amplitudes.blocks.iter()) {
        // The molecular / Γ layout is the single-pair case of this loop; a
        // `BlochDk` system (design §6) walks the whole k stack and keeps one
        // block per k, `w_k C M Cᴴ` — the object whose `Σ_k e^{−ik·T}` fold is
        // the real-space density image the periodic kernel consumes.
        let mut k_blocks = Vec::with_capacity(spin_pairs.len());
        for (pair, block) in spin_pairs.iter().zip(spin_blocks.iter()) {
            if !system.is_k_stacked() && pair.use_orbital_blocks() {
                let _scope =
                    crate::profiler::profile_scope("cpscf.transform.orbital_block_density");
                let orbitals = pair.left.orbital_blocks();
                // At integer occupation g is a common factor. Form
                // X = C_v U C_o^H and complete X ± X^H in place.
                let mut dp = S::dense_mul_adjoint(
                    &S::dense_mul(&orbitals.virtuals, &block.resonant)?,
                    &orbitals.occupied,
                )?;
                let (nao, _) = S::dense_shape(&dp);
                let sign = S::from_f64(if antihermitian { -1.0 } else { 1.0 });
                let weight = S::from_f64(pair.left.f_max * pair.weight);
                for i in 0..nao {
                    for j in 0..=i {
                        let lower = S::dense_get(&dp, i, j);
                        let upper = S::dense_get(&dp, j, i);
                        let value = weight * (lower + sign * upper.conj());
                        S::dense_set(&mut dp, i, j, value);
                        if i != j {
                            S::dense_set(&mut dp, j, i, sign * value.conj());
                        }
                    }
                }
                k_blocks.push(dp);
                continue;
            }
            let nb = pair.left.bands();
            let mut m = S::dense_zeros(nb, nb);
            for (n_pos, &n) in pair.right.occupied.iter().enumerate() {
                for (m_pos, &mm) in pair.left.virtuals.iter().enumerate() {
                    // `resonant_weight`, not `weight`: at fractional filling
                    // the (mm, n) and (n, mm) entries of this very rectangle
                    // are the same physical pair, and the Hermitian embedding
                    // below already places the partner (theory §17.5).
                    let value = S::from_f64(SignedOccupationMetric::resonant_weight(pair, mm, n))
                        * S::dense_get(&block.resonant, m_pos, n_pos);
                    S::dense_add_at(&mut m, mm, n, value);
                    if antihermitian {
                        S::dense_add_at(&mut m, n, mm, -value.conj());
                    } else {
                        S::dense_add_at(&mut m, n, mm, value.conj());
                    }
                }
            }
            let cm = S::dense_mul(&pair.left.c, &m)?;
            let mut dp = S::dense_mul_adjoint(&cm, &pair.right.c)?;
            if pair.weight != 1.0 {
                S::dense_scale_assign(&mut dp, pair.weight);
            }
            k_blocks.push(dp);
        }
        spin.push(k_blocks);
    }
    Ok(Density { spin })
}

/// `(AU)_mn = (ε_m(k+q) − ε_n(k)) U_mn + [C_Lᴴ K[δP(U)] C_R]_mn` — the
/// response operator, matrix-free through the kernel closure.
pub fn operator_apply<S: DenseField>(
    system: &ResponseSystem<S>,
    kernel: &mut dyn FnMut(&Density<S>) -> Result<Density<S>>,
    amplitudes: &Amplitude<S>,
) -> Result<Amplitude<S>> {
    let density = delta_density(system, amplitudes)?;
    let image = kernel(&density)?;
    if image.spin.len() != system.pairs.len() {
        return Err(shape_error(
            "kernel image: spin blocks",
            system.pairs.len(),
            image.spin.len(),
        ));
    }
    let mut blocks = Vec::with_capacity(system.pairs.len());
    for ((spin_pairs, spin_blocks), k_images) in system
        .pairs
        .iter()
        .zip(amplitudes.blocks.iter())
        .zip(image.spin.iter())
    {
        if k_images.len() != spin_pairs.len() {
            return Err(shape_error(
                "kernel image: k blocks",
                spin_pairs.len(),
                k_images.len(),
            ));
        }
        let mut spin_out = Vec::with_capacity(spin_pairs.len());
        for ((pair, block), k_ao) in spin_pairs
            .iter()
            .zip(spin_blocks.iter())
            .zip(k_images.iter())
        {
            let nao = S::dense_shape(&pair.left.c).0;
            if S::dense_shape(k_ao) != (nao, nao) {
                return Err(GxtbError::DimensionMismatch {
                    context: "kernel image block".to_string(),
                    expected: format!("{nao}x{nao}"),
                    actual: format!("{}x{}", S::dense_shape(k_ao).0, S::dense_shape(k_ao).1),
                });
            }
            let use_blocks = !system.is_k_stacked() && pair.use_orbital_blocks();
            let k_mo = if use_blocks {
                let _scope =
                    crate::profiler::profile_scope("cpscf.transform.orbital_block_projection");
                let orbitals = pair.left.orbital_blocks();
                let vc_fock = S::dense_adjoint_mul(&orbitals.virtuals, k_ao)?;
                S::dense_mul(&vc_fock, &orbitals.occupied)?
            } else {
                S::dense_mul(&S::dense_adjoint_mul(&pair.left.c, k_ao)?, &pair.right.c)?
            };
            let (nv, no) = pair.resonant_shape();
            let mut out = S::dense_zeros(nv, no);
            for (n_pos, &n) in pair.right.occupied.iter().enumerate() {
                for (m_pos, &m) in pair.left.virtuals.iter().enumerate() {
                    let gap = pair.left.eps[m] - pair.right.eps[n];
                    let (row, col) = if use_blocks { (m_pos, n_pos) } else { (m, n) };
                    let value = S::from_f64(gap) * S::dense_get(&block.resonant, m_pos, n_pos)
                        + S::dense_get(&k_mo, row, col);
                    S::dense_set(&mut out, m_pos, n_pos, value);
                }
            }
            spin_out.push(AmpBlock {
                resonant: out,
                antiresonant: None,
            });
        }
        blocks.push(spin_out);
    }
    Ok(Amplitude { blocks })
}

/// The largest-magnitude resonant amplitude of `x`, as
/// `(spin label, occupied band, virtual band, value)`.
///
/// Used by the negative-curvature refusal (design §17.5) to name the rotation
/// the indefinite direction is made of, so a refusal is a diagnosis rather
/// than an opaque number. Returns `None` for an empty amplitude.
fn dominant_component<S: DenseField>(
    system: &ResponseSystem<S>,
    x: &Amplitude<S>,
) -> Option<(&'static str, usize, usize, f64)> {
    let mut best: Option<(&'static str, usize, usize, f64)> = None;
    for (s, (spin_pairs, spin_blocks)) in system.pairs.iter().zip(x.blocks.iter()).enumerate() {
        let label = match (system.layout, s) {
            (SpinLayout::Restricted | SpinLayout::SpinStacked, _) => "MO",
            (SpinLayout::Unrestricted, 0) => "α MO",
            (SpinLayout::Unrestricted, _) => "β MO",
        };
        for (pair, block) in spin_pairs.iter().zip(spin_blocks.iter()) {
            for (n_pos, &n) in pair.right.occupied().iter().enumerate() {
                for (m_pos, &m) in pair.left.virtuals().iter().enumerate() {
                    let entry = S::dense_get(&block.resonant, m_pos, n_pos);
                    let value = entry.real_product(entry).sqrt();
                    if best.is_none_or(|(_, _, _, best_value)| value > best_value) {
                        best = Some((label, n, m, value));
                    }
                }
            }
        }
    }
    best
}

/// `sign(Δε) · max(|Δε|, floor)` — the floored Jacobi denominator (module docs).
fn floored_denominator(delta_eps: f64, floor: f64) -> f64 {
    let magnitude = delta_eps.abs().max(floor);
    if delta_eps < 0.0 {
        -magnitude
    } else {
        magnitude
    }
}

/// `z = M⁻¹ r` for the system's [`Preconditioner`].
fn precondition<S: DenseField>(
    system: &ResponseSystem<S>,
    residual: &Amplitude<S>,
    floor: f64,
) -> Result<Amplitude<S>> {
    match system.policy.preconditioner {
        Preconditioner::Identity => Ok(residual.clone()),
        Preconditioner::Jacobi => {
            let mut z = residual.clone();
            for (spin_pairs, spin_blocks) in system.pairs.iter().zip(z.blocks.iter_mut()) {
                for (pair, block) in spin_pairs.iter().zip(spin_blocks.iter_mut()) {
                    for (n_pos, &n) in pair.right.occupied.iter().enumerate() {
                        for (m_pos, &m) in pair.left.virtuals.iter().enumerate() {
                            let d =
                                floored_denominator(pair.left.eps[m] - pair.right.eps[n], floor);
                            let value = S::dense_get(&block.resonant, m_pos, n_pos).div_real(d);
                            S::dense_set(&mut block.resonant, m_pos, n_pos, value);
                        }
                    }
                    if let Some(anti) = block.antiresonant.as_mut() {
                        for (n_pos, &n) in pair.right.virtuals.iter().enumerate() {
                            for (m_pos, &m) in pair.left.occupied.iter().enumerate() {
                                let d = floored_denominator(
                                    pair.left.eps[m] - pair.right.eps[n],
                                    floor,
                                );
                                let value = S::dense_get(anti, m_pos, n_pos).div_real(d);
                                S::dense_set(anti, m_pos, n_pos, value);
                            }
                        }
                    }
                }
            }
            Ok(z)
        }
    }
}

// ---------------------------------------------------------------------------
// Solve
// ---------------------------------------------------------------------------

/// The result of one solve (design §2.2, the convergence-reporting policy).
#[derive(Clone, Debug)]
pub struct ResponseSolution<S: DenseField> {
    /// The perturbation this solve answered (the name the warnings carry).
    pub perturbation: String,
    /// The amplitudes — returned whenever they are finite, converged or not.
    pub amplitudes: Amplitude<S>,
    /// Relative residual of the returned amplitudes, `‖b − Au‖_g / ‖b‖_g`.
    pub residual: f64,
    /// CG steps taken. Residual checks do not consume a step.
    pub iterations: usize,
    /// `residual ≤ accept_residual`. `false` is a RETURNED, warned result,
    /// never a silent one.
    pub converged: bool,
    /// Which loop ran.
    pub solver_used: SolverKind,
    /// The `WARNING [cpscf]` lines this solve produced (empty when clean).
    pub warnings: Vec<String>,
}

impl<S: DenseField> ResponseSolution<S> {
    /// [`Provenance::Analytic`] when this solve converged,
    /// [`Provenance::Unconverged`] with its residual and iteration count
    /// otherwise (design §2.2 propagation rule, §15(h)).
    ///
    /// Every consumer that stamps a `Provenance` on a derived object reads it
    /// from here (or from the [`ResponseReport`] fold), so "converged" and
    /// "analytic" cannot drift apart.
    pub fn provenance(&self) -> Provenance {
        Provenance::from_convergence(self.converged, self.residual, self.iterations)
    }
}

/// Largest Rayleigh quotient `|⟨z, Az⟩_g| / ⟨z, z⟩_g` (Eh) at which a
/// symmetry mode counts as a zero mode of the converged state. The modes this
/// is for are exact symmetries, so their curvature is the SCF's residual
/// (measured 1e-13 … 3e-11 Eh on the linear radicals); the lowest TRUE
/// eigenvalues of `D + K̃` there are ~1e-2 Eh.
pub const NULL_MODE_CURVATURE: f64 = 1.0e-6;
/// Largest `|⟨z, b⟩_g| / (‖z‖_g ‖b‖_g)` at which the right-hand side counts as
/// blind to a zero mode. Symmetry makes it exactly zero at the stationary
/// point; what is left is the SCF's own residual (measured up to 4e-6 on the
/// warm-started linear radicals at the default SCF tolerances), while a
/// perturbation that really splits the degenerate shell at first order
/// overlaps at order one.
pub const NULL_MODE_RHS_OVERLAP: f64 = 1.0e-4;

/// The metric-orthonormal basis of the verified zero modes of `system`:
/// each mode must have a curvature below [`NULL_MODE_CURVATURE`] (otherwise
/// it is not a zero mode of THIS state and is dropped, leaving the solve as
/// it was), and the right-hand side must be blind to it (otherwise the
/// derivative is undefined, refused by name).
fn verified_null_basis<S: DenseField>(
    system: &ResponseSystem<S>,
    kernel: &mut dyn FnMut(&Density<S>) -> Result<Density<S>>,
    rhs: &Amplitude<S>,
    perturbation: &str,
) -> Result<Vec<Amplitude<S>>> {
    if system.null_space.is_empty() && system.soft_space.is_empty() && system.deflated.is_none() {
        return Ok(Vec::new());
    }
    let metric = system.metric();
    let b_norm = metric.inner(rhs, rhs)?.sqrt();
    let mut basis: Vec<Amplitude<S>> = Vec::new();
    for mode in &system.null_space {
        let mut q = mode.clone();
        for previous in &basis {
            let overlap = metric.inner(previous, &q)?;
            q.add_scaled_assign(previous, -overlap)?;
        }
        let norm = metric.inner(&q, &q)?.sqrt();
        if !(norm > 1e-8) {
            continue;
        }
        let mut unit = Amplitude::zeros(system);
        unit.add_scaled_assign(&q, 1.0 / norm)?;
        let q = unit;
        let image = operator_apply(system, kernel, &q)?;
        let curvature = metric.inner(&q, &image)?;
        if curvature.abs() > NULL_MODE_CURVATURE {
            continue;
        }
        // Relative to the right-hand side, with a floor: a right-hand side
        // that is itself at the rounding level (the Newton gradient of an
        // exactly converged state, 1e-15) has no meaningful direction.
        if b_norm > BREAKDOWN {
            let along = metric.inner(&q, rhs)?.abs();
            let overlap = along / b_norm;
            if along > NULL_MODE_RHS_OVERLAP * b_norm.max(1.0e-6) {
                return Err(GxtbError::InvalidInput(format!(
                    "response solve ({perturbation}): the right-hand side has a component \
                     {overlap:.3e} along a symmetry ZERO MODE of the reference (curvature \
                     {curvature:.3e} Eh; the rotation of a partly filled degenerate shell about \
                     the molecular axis). The state is degenerate along that rotation and this \
                     perturbation splits it at first order, so the derivative is not defined for \
                     this reference — refusing instead of returning one orientation's value"
                )));
            }
        }
        basis.push(q);
    }
    let deflated = system.deflated.as_ref().map(|d| &d.unit);
    for mode in system.soft_space.iter().chain(deflated) {
        let mut q = mode.clone();
        for previous in &basis {
            let overlap = metric.inner(previous, &q)?;
            q.add_scaled_assign(previous, -overlap)?;
        }
        let norm = metric.inner(&q, &q)?.sqrt();
        if !(norm > 1e-8) {
            continue;
        }
        let mut unit = Amplitude::zeros(system);
        unit.add_scaled_assign(&q, 1.0 / norm)?;
        basis.push(unit);
    }
    Ok(basis)
}

/// Solve `(D + K̃) U = rhs` by conjugate gradients in `⟨,⟩_g`.
///
/// `kernel` maps an AO density image to the kernel image `K[δP]` (the
/// analytic closed-shell / coupled open-shell kernels of `hessian::cpscf*`
/// at Γ). `perturbation` names the right-hand side in the warnings. The
/// update sequence is, operation for operation, the legacy `solve_cphf`
/// (Jacobi) / `UcphfSystem::solve` (identity preconditioner) loop:
///
/// ```text
///   u = 0, r = b, z = M⁻¹r, p = z, ρ = ⟨r,z⟩, ‖b‖ = max(√⟨b,b⟩, 1e-300), rel = √⟨r,r⟩/‖b‖
///   loop (≤ max_iterations):
///     non-finite rel → error; rel > divergence_factor → error; rel < tolerance → stop
///     Ap;  κ = ⟨p,Ap⟩;  |κ| < 1e-300 → stop;  κ < 0 → IndefiniteStrategy
///     α = ρ/κ;  u += α p;  r −= α Ap;  rel = √⟨r,r⟩/‖b‖
///     z = M⁻¹r;  ρ' = ⟨r,z⟩;  |ρ| < 1e-300 → stop;  β = ρ'/ρ;  p = z + β p;  ρ = ρ'
/// ```
///
/// The recurrence supplies search directions. Calculate the residual from the
/// returned amplitudes before accepting convergence or reporting exhaustion.
/// If the recurrence suggested stopping but the measured residual is still
/// above the strict tolerance, restart with that residual and a fresh
/// preconditioned direction within the original iteration budget.
/// See Greenbaum ([SIAM J. Matrix Anal. Appl.](https://doi.org/10.1137/S0895479895284944))
/// and van der Vorst and Ye ([SIAM J. Sci. Comput.](https://doi.org/10.1137/S1064827599353865)).
///
////// # Parity
///
/// Both sectors of [`OperatorParity`] run through THIS loop, unchanged. The
/// anti-Hermitian (imaginary) sector of design §2.2/§8.2 differs only in
/// [`delta_density`]'s partner entry (`−conj` instead of `+conj`, so the
/// density image is the real ANTISYMMETRIC `A` of `δP = iA`) and in the
/// kernel the CALLER supplies — which for `AntiHermitian` must be the
/// exchange-only `K_anti` of
/// [`crate::magnetic::susceptibility::antisymmetric_exchange_kernel`], every
/// other g-xTB sector being identically silent on an antisymmetric density
/// (a registry property, `perturbation::antihermitian_silent_terms`). The
/// metric, the denominators and the convergence policy are the same objects:
/// the two `i`'s of `⟨iŨ, K[iA]⟩` cancel, so the whole solve is real.
pub fn solve<S: DenseField>(
    system: &ResponseSystem<S>,
    kernel: &mut dyn FnMut(&Density<S>) -> Result<Density<S>>,
    rhs: &Amplitude<S>,
    perturbation: &str,
    config: &ResponseSolverConfig,
) -> Result<ResponseSolution<S>> {
    config.validate()?;
    system.require_solvable("solve")?;
    if system.policy.indefinite == IndefiniteStrategy::Minres {
        return Err(GxtbError::NotImplemented {
            feature: format!(
                "solve ({perturbation}): IndefiniteStrategy::Minres (use \
                 IndefiniteStrategy::Refuse)"
            ),
            stage: "the anti-Hermitian response sector (design §2.2)".to_string(),
        });
    }
    rhs.check_layout(system, "solve: right-hand side")?;
    screen_denominators(system, config.min_denominator)?;
    // design §12 (response caching and streaming) measurement seam: every solve that actually iterates is
    // counted here (the refusals above return before it). This is a
    // DIAGNOSTIC — nothing reads it to decide anything — and it is what lets a
    // gate state "this pipeline ran N solves" as a measured number instead of
    // a claim; see `response::geometry_density::GeometryResponseCache`.
    SOLVES_PERFORMED.fetch_add(1, Ordering::Relaxed);
    // design §12 PERF instrumentation. One scope per SOLVE, not per
    // Krylov iteration: this is the object every periodic response property is
    // built from (the field legs of `dfpt::field{,_unrestricted}`, the `3N`
    // nuclear legs, the six strain response strain legs), so `response.solve` against the
    // total tells whether a property's cost is the response or the assembly
    // around it. The kernel applies inside the loop are the caller's, and are
    // scoped where they are built.
    let _profile = crate::profiler::profile_scope("response.solve");
    let metric = system.metric();
    // Symmetry zero modes (`ResponseSystem::null_space`): verified, then
    // projected out of the right-hand side, the residual and every search
    // direction. A zero mode the right-hand side does not see adds an
    // arbitrary multiple to the amplitudes without changing any property, and
    // in finite precision CG picks it up from rounding (curvature ±1e-26, a
    // huge step, or the "not a minimum" refusal); a zero mode the right-hand
    // side DOES see makes the derivative undefined, which is refused by name.
    let null_basis = verified_null_basis(system, kernel, rhs, perturbation)?;
    let original_rhs = rhs;
    let project = |x: &mut Amplitude<S>| -> Result<()> {
        for q in &null_basis {
            let overlap = metric.inner(q, x)?;
            x.add_scaled_assign(q, -overlap)?;
        }
        Ok(())
    };
    let projected_rhs;
    let rhs: &Amplitude<S> = if null_basis.is_empty() {
        rhs
    } else {
        let mut b = rhs.clone();
        project(&mut b)?;
        projected_rhs = b;
        &projected_rhs
    };
    let solver_used = match system.policy.preconditioner {
        Preconditioner::Jacobi => SolverKind::PreconditionedConjugateGradient,
        Preconditioner::Identity => SolverKind::ConjugateGradient,
    };
    let floor = config.preconditioner_floor;

    let mut u = Amplitude::zeros(system);
    let mut r = rhs.clone();
    let mut z = precondition(system, &r, floor)?;
    project(&mut z)?;
    let mut p = z.clone();
    let mut rz_old = metric.inner(&r, &z)?;
    let b_norm = metric.inner(rhs, rhs)?.sqrt().max(BREAKDOWN);
    let mut relative = metric.inner(&r, &r)?.sqrt() / b_norm;
    let mut iterations = 0usize;
    let mut residual_is_measured = true;
    // The residual is measured in the complement of the verified zero modes:
    // `⟨q, A u⟩ = ⟨A q, u⟩` is the SCF-residual size of `A q` times `|u|`, a
    // component no search direction (all orthogonal to `q`) can remove, and
    // which would otherwise hold the residual at that floor (1.9e-8 on the
    // warm-started OH) until the iteration budget ran out.
    let measure_residual = |kernel: &mut dyn FnMut(&Density<S>) -> Result<Density<S>>,
                            u: &Amplitude<S>|
     -> Result<(Amplitude<S>, f64)> {
        let image = operator_apply(system, kernel, u)?;
        let mut measured = rhs.clone();
        measured.add_scaled_assign(&image, -1.0)?;
        project(&mut measured)?;
        let relative = metric.inner(&measured, &measured)?.sqrt() / b_norm;
        Ok((measured, relative))
    };
    for _ in 0..config.max_iterations {
        if !relative.is_finite() {
            return Err(GxtbError::InvalidInput(format!(
                "response solve ({perturbation}) produced a non-finite relative residual after \
                 {iterations} iteration(s) (b-norm {b_norm:.3e}); the response operator is \
                 broken in this configuration — refusing to return amplitudes"
            )));
        }
        if relative > config.divergence_factor {
            return Err(GxtbError::InvalidInput(format!(
                "response solve ({perturbation}) diverged: relative residual {relative:.3e} after \
                 {iterations} iteration(s) exceeds the divergence factor {:.1e}; the response \
                 operator is not SPD here (near-degenerate denominators or a kernel outside its \
                 assumptions) — refusing to return amplitudes",
                config.divergence_factor
            )));
        }
        if relative <= config.tolerance {
            break;
        }
        let ap = operator_apply(system, kernel, &p)?;
        iterations += 1;
        let denom = metric.inner(&p, &ap)?;
        let pp = metric.inner(&p, &p)?;
        if pp.abs() < BREAKDOWN {
            break;
        }
        if denom < UNRESOLVED_CURVATURE * pp.max(0.0) || denom <= 0.0 {
            // design §17.5: a negative-curvature refusal carries the DIAGNOSIS,
            // not just the number that tripped it. The refusing direction is
            // a witness of instability, so its Rayleigh quotient is a strict
            // UPPER BOUND on the lowest eigenvalue of the very operator
            // `crate::response::stability` reports —
            // `λ_min(D + K̃) ≤ ⟨p, Ap⟩_g/⟨p, p⟩_g < 0` — and its dominant
            // occupied→virtual component names the rotation that lowers the
            // energy. Both are read off what the loop already holds. A flat
            // direction (`UNRESOLVED_CURVATURE`) is refused the same way.
            let quotient = if pp > 0.0 {
                format!("{:.3e} Eh", denom / pp)
            } else {
                "unavailable (⟨p, p⟩_g is not positive)".to_string()
            };
            let dominant = dominant_component(system, &p)
                .map(|(spin, occupied, virtual_band, amplitude)| {
                    format!(
                        " The direction is dominated by the {spin} band {occupied} → \
                         {virtual_band} rotation ({amplitude:+.3e})."
                    )
                })
                .unwrap_or_default();
            return Err(GxtbError::InvalidInput(format!(
                "response solve ({perturbation}): the curvature ⟨p, Ap⟩_g = {denom:.3e} is \
                 {} at iteration {iterations} — the operator D + K̃ is not positive \
                 definite in the signed-occupation metric, i.e. the REFERENCE STATE IS NOT A \
                 MINIMUM. The refusing direction bounds the electronic Hessian's lowest \
                 eigenvalue: λ_min ≤ ⟨p, Ap⟩_g/⟨p, p⟩_g = {quotient}.{dominant} This is the \
                 INTERNAL (real, spin-free) channel — a spin instability is invisible to this \
                 solve; run `crate::response::stability` (design §17) for the eigenvalue and the \
                 channel of every one of them. The way out keeps the reference class: \
                 `--stab-follow` (Python `stabilize=True` on the single point) follows this \
                 internal instability into the lower basin and computes every property there. \
                 IndefiniteStrategy::Refuse (MINRES is the anti-Hermitian response sector)",
                if denom < 0.0 { "negative" } else { "zero to rounding" }
            )));
        }
        let alpha = rz_old / denom;
        u.add_scaled_assign(&p, alpha)?;
        r.add_scaled_assign(&ap, -alpha)?;
        project(&mut r)?;
        relative = metric.inner(&r, &r)?.sqrt() / b_norm;
        residual_is_measured = false;
        if !relative.is_finite()
            || relative > config.divergence_factor
            || relative <= config.tolerance
        {
            (r, relative) = measure_residual(kernel, &u)?;
            residual_is_measured = true;
            if !relative.is_finite()
                || relative > config.divergence_factor
                || relative <= config.tolerance
            {
                break;
            }
            // Residual replacement changes the residual direction; carrying
            // over its old conjugacy coefficient would mix two recurrences.
            project(&mut r)?;
            z = precondition(system, &r, floor)?;
            project(&mut z)?;
            p = z.clone();
            rz_old = metric.inner(&r, &z)?;
            continue;
        }
        z = precondition(system, &r, floor)?;
        project(&mut z)?;
        let rz_new = metric.inner(&r, &z)?;
        if rz_old.abs() < BREAKDOWN {
            break;
        }
        let beta = rz_new / rz_old;
        let mut p_new = z.clone();
        p_new.add_scaled_assign(&p, beta)?;
        project(&mut p_new)?;
        p = p_new;
        rz_old = rz_new;
    }
    if !residual_is_measured {
        relative = measure_residual(kernel, &u)?.1;
    }
    if !relative.is_finite() {
        return Err(GxtbError::InvalidInput(format!(
            "response solve ({perturbation}) ended with a non-finite relative residual after \
             {iterations} iteration(s); refusing to return amplitudes"
        )));
    }
    if relative > config.divergence_factor {
        return Err(GxtbError::InvalidInput(format!(
            "response solve ({perturbation}) diverged: measured relative residual {relative:.3e} after \
             {iterations} iteration(s) exceeds the divergence factor {:.1e}",
            config.divergence_factor
        )));
    }

    // Convergence report (design §2.2): (a) clean, (b) loose, (c) unconverged
    // but finite — returned with converged = false. (d) was refused above.
    let mut warnings = Vec::new();
    let converged = if relative <= config.tolerance {
        true
    } else if relative <= config.accept_residual {
        warnings.push(format!(
            "{WARNING_PREFIX} {perturbation}: loose convergence — relative residual {relative:.3e} \
             after {iterations} iteration(s) is above the tolerance {:.1e} but within \
             accept_residual {:.1e}; the result is used",
            config.tolerance, config.accept_residual
        ));
        true
    } else {
        warnings.push(format!(
            "{WARNING_PREFIX} {perturbation}: response solve did NOT converge — relative residual \
             {relative:.3e} after {iterations} iteration(s) (max_iterations {}, tolerance {:.1e}, \
             accept_residual {:.1e}); the amplitudes are returned with converged = false and \
             every quantity built from them is unconverged",
            config.max_iterations, config.tolerance, config.accept_residual
        ));
        false
    };
    // What the solve dropped along a soft turn it solved around.
    let mut converged = converged;
    let mut warnings = warnings;
    if let Some(check) = system.soft_drop_check {
        let u_norm = metric.inner(&u, &u)?.sqrt();
        let mut largest = 0.0f64;
        for mode in &system.soft_space {
            let norm = metric.inner(mode, mode)?.sqrt();
            if !(norm > 1e-8) {
                continue;
            }
            let along = metric.inner(mode, original_rhs)?.abs() / norm;
            largest = largest.max(along / check.curvature.abs().max(f64::MIN_POSITIVE));
        }
        let large = !(largest <= SOFT_DROP_RELATIVE * u_norm.max(f64::MIN_POSITIVE));
        let flags = crate::response::orientation_rules::soft_mode_flags(true, check.oriented, large);
        if flags.contribution || flags.unresolved_orientation {
            warnings.push(format!(
                "WARNING [reference] RESULT LIKELY WRONG: {perturbation}: the molecule is nearly \
                 linear and its partly filled π shell turns about the axis at a curvature of \
                 {:.2e} Eh, below what the SCF resolves; the response was solved without that \
                 turn, which would have added an amplitude of {largest:.2e} against {u_norm:.2e} \
                 for the rest{}. {}",
                check.curvature,
                if check.oriented { "" } else { ", on a reference whose orientation is not known" },
                crate::response::soft_reference::LIKELY_WRONG_ADVICE
            ));
            converged = false;
        }
    }
    // The deflated soft mode, by block elimination (`Deflation`).
    let mut u = u;
    if let Some(d) = &system.deflated {
        let along = metric.inner(&d.unit, original_rhs)?;
        let alpha = (along - metric.inner(&d.coupling, &u)?) / d.schur;
        u.add_scaled_assign(&d.relaxed, -alpha)?;
        u.add_scaled_assign(&d.unit, alpha)?;
    }
    Ok(ResponseSolution {
        perturbation: perturbation.to_string(),
        amplitudes: u,
        residual: relative,
        iterations,
        converged,
        solver_used,
        warnings,
    })
}

/// One solve's bookkeeping inside a [`ResponseReport`] (the amplitudes
/// themselves are not kept).
#[derive(Clone, Debug, PartialEq)]
pub struct SolveSummary {
    /// The perturbation name.
    pub perturbation: String,
    /// Final relative residual.
    pub residual: f64,
    /// Operator applications.
    pub iterations: usize,
    /// `residual ≤ accept_residual`.
    pub converged: bool,
}

/// The aggregate of several solves that a consumer (Hessian, polarizability,
/// `dP/dR`, Z-vector) carries into its own result type — `converged` is the
/// conjunction, `warnings` the concatenation (nothing is dropped), and
/// `solves` says per perturbation what happened.
#[derive(Clone, Debug)]
pub struct ResponseReport {
    /// Every absorbed solve converged (`true` for no solves).
    pub converged: bool,
    /// Largest relative residual over the absorbed solves.
    pub max_residual: f64,
    /// One summary per absorbed solve, in order.
    pub solves: Vec<SolveSummary>,
    /// Total operator applications.
    pub iterations: usize,
    /// Every `WARNING [cpscf]` line, in order.
    pub warnings: Vec<String>,
    /// The finite-difference step of an INGREDIENT the solve stood on, when
    /// there was one — the retired FD-inventory item the periodic AES F_R AES `F_R` rows under
    /// PBC with the `DIAG_PERIODIC_AES_FR_FD` switch set.
    ///
    /// The solve itself is analytic; what is not is the `F_R` it was handed.
    /// [`Self::provenance`] therefore reports `FiniteDifference` whenever this
    /// is `Some`, so every consumer of the report inherits the honest label
    /// instead of each call site having to remember (a review,
    /// finding 4: `density_geometry_derivatives` reported `Analytic` on a
    /// periodic supercell, and `phonon::nac::model_born_charges` reaches it
    /// there in production).
    pub inherited_fd_step: Option<f64>,
}

impl Default for ResponseReport {
    fn default() -> Self {
        Self::new()
    }
}

impl ResponseReport {
    /// The empty report (`converged = true`, no warnings).
    pub fn new() -> Self {
        Self {
            converged: true,
            max_residual: 0.0,
            solves: Vec::new(),
            iterations: 0,
            warnings: Vec::new(),
            inherited_fd_step: None,
        }
    }

    /// Record that this solve stood on a finite-difference ingredient, with
    /// the warning line that names it.
    ///
    /// Idempotent in the step (the smallest wins, so a second ingredient
    /// cannot make the report look better than its worst leg).
    pub fn inherit_finite_difference(&mut self, step: f64, what: &str) {
        self.inherited_fd_step = Some(match self.inherited_fd_step {
            Some(previous) => previous.min(step),
            None => step,
        });
        self.warnings.push(format!(
            "WARNING [provenance] {what} (step {step:.1e} bohr, FD-inventory item the periodic AES F_R); the \
             solve is analytic in every other sector and reports \
             Provenance::FiniteDifference"
        ));
    }

    /// Fold one solve in.
    pub fn absorb<S: DenseField>(&mut self, solution: &ResponseSolution<S>) {
        self.converged &= solution.converged;
        self.max_residual = self.max_residual.max(solution.residual);
        self.solves.push(SolveSummary {
            perturbation: solution.perturbation.clone(),
            residual: solution.residual,
            iterations: solution.iterations,
            converged: solution.converged,
        });
        self.iterations += solution.iterations;
        self.warnings.extend(solution.warnings.iter().cloned());
    }

    /// Fold in one solve that did NOT go through [`solve`] — the molecular
    /// metallic route (theory §17), whose unknown is `δρ` rather than an
    /// [`Amplitude`], so it has no [`ResponseSolution`] to absorb.
    ///
    /// Same bookkeeping as [`Self::absorb`], written once here so that
    /// `converged`, `max_residual`, `iterations` and `warnings` mean the same
    /// thing whichever route produced them (design §2.2).
    pub fn absorb_summary(&mut self, summary: SolveSummary, warnings: &[String]) {
        self.converged &= summary.converged;
        self.max_residual = self.max_residual.max(summary.residual);
        self.iterations += summary.iterations;
        self.solves.push(summary);
        self.warnings.extend(warnings.iter().cloned());
    }

    /// The provenance of anything built from the absorbed solves:
    /// [`Provenance::Analytic`] when they all converged,
    /// [`Provenance::Unconverged`] with the worst residual and the TOTAL
    /// operator applications otherwise (design §2.2).
    pub fn provenance(&self) -> Provenance {
        let converged =
            Provenance::from_convergence(self.converged, self.max_residual, self.iterations);
        match (converged, self.inherited_fd_step) {
            // An unconverged solve stays unconverged: the worse label wins.
            (Provenance::Analytic, Some(step)) => Provenance::FiniteDifference { step },
            (other, _) => other,
        }
    }

    /// Forward every warning line to the crate's warning sink (stdout by
    /// default, `crate::diagnostics::warning_sink`), verbatim.
    pub fn emit(&self) {
        for line in &self.warnings {
            crate::diagnostics::warning_sink::emit(line);
        }
    }
}

// ---------------------------------------------------------------------------
// Conformance (design §2.2, theory §2)
// ---------------------------------------------------------------------------

/// The self-adjointness / positivity probe of one operator in `⟨,⟩_g`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ConformanceReport {
    /// `⟨X, AY⟩_g`.
    pub x_ay: f64,
    /// `⟨AX, Y⟩_g`.
    pub ax_y: f64,
    /// `|⟨X,AY⟩ − ⟨AX,Y⟩| / max(|⟨X,AY⟩|, |⟨AX,Y⟩|, tiny)`.
    pub relative_asymmetry: f64,
    /// `⟨X, AX⟩_g` (must be `> 0` for a stable reference).
    pub curvature_x: f64,
    /// `⟨Y, AY⟩_g`.
    pub curvature_y: f64,
}

/// Evaluate `⟨X,(D+K̃)Y⟩_g`, `⟨(D+K̃)X,Y⟩_g` and both curvatures — the generic
/// conformance test every kernel (Γ real, Route A/B, anti-Hermitian, spin
/// flip) is held to.
pub fn conformance<S: DenseField>(
    system: &ResponseSystem<S>,
    kernel: &mut dyn FnMut(&Density<S>) -> Result<Density<S>>,
    x: &Amplitude<S>,
    y: &Amplitude<S>,
) -> Result<ConformanceReport> {
    let metric = system.metric();
    let ax = operator_apply(system, kernel, x)?;
    let ay = operator_apply(system, kernel, y)?;
    let x_ay = metric.inner(x, &ay)?;
    let ax_y = metric.inner(&ax, y)?;
    let scale = x_ay.abs().max(ax_y.abs()).max(f64::MIN_POSITIVE);
    Ok(ConformanceReport {
        x_ay,
        ax_y,
        relative_asymmetry: (x_ay - ax_y).abs() / scale,
        curvature_x: metric.inner(x, &ax)?,
        curvature_y: metric.inner(y, &ay)?,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::calculator::GxtbCalculator;
    use crate::hessian::cpscf::{cphf_geometry_rhs, cpscf_analytic_kernel_apply, solve_cphf};
    use crate::hessian::cpscf_uhf::{SpinPair, ucphf_analytic_kernel_apply};
    use crate::hessian::fock_geometry::{
        analytic_fock_geometry_derivatives_all, analytic_spin_fock_geometry_derivatives,
    };
    use crate::integrals::{GeneratedScfOptions, GeneratedScfState};
    use crate::molecule::{Atom, Molecule};
    use crate::parameters::ParameterStore;
    use crate::response::polarizability::field_coupling_operators;

    fn calculator() -> GxtbCalculator {
        GxtbCalculator::new(ParameterStore::from_path("data/parameters").expect("parameters"))
    }

    fn atom(z: u8, position: [f64; 3]) -> Atom {
        Atom {
            atomic_number: z,
            position,
        }
    }

    /// The cpscf / relaxed-Hessian water fixture (bohr, slightly distorted).
    fn water() -> Molecule {
        Molecule::new(
            vec![
                atom(8, [0.0, 0.0, 0.0]),
                atom(1, [0.13, 1.43, 1.06]),
                atom(1, [-0.17, -1.40, 1.05]),
            ],
            0,
        )
        .expect("water")
    }

    /// The cpscf_uhf / td_polarizability CH3 radical fixture (bohr, doublet).
    fn ch3() -> Molecule {
        Molecule::with_charge_and_multiplicity(
            vec![
                atom(6, [0.02, -0.01, 0.06]),
                atom(1, [2.05, 0.11, -0.04]),
                atom(1, [-1.00, 1.76, 0.02]),
                atom(1, [-1.06, -1.73, -0.01]),
            ],
            0,
            2,
        )
        .expect("CH3")
    }

    fn converged(molecule: &Molecule) -> (GxtbCalculator, GeneratedScfOptions, GeneratedScfState) {
        let calc = calculator();
        let mut options = GeneratedScfOptions::default();
        options.include_derivative_buffers = true;
        let generated = calc
            .generate_scf_state(molecule, options.clone())
            .expect("SCF");
        (calc, options, generated)
    }

    fn restricted_propagator(generated: &GeneratedScfState) -> OccVirtResponsePropagator {
        let state = &generated.electronic_state;
        OccVirtResponsePropagator::from_converged_restricted(
            state.fock.as_ref().expect("Fock"),
            state.overlap.as_ref().expect("overlap"),
            state.electron_count.expect("electrons"),
        )
        .expect("propagator")
    }

    fn ucphf_system(generated: &GeneratedScfState) -> UcphfSystem {
        let state = &generated.electronic_state;
        UcphfSystem::from_converged(
            state.alpha_fock.as_ref().expect("alpha Fock"),
            state.beta_fock.as_ref().expect("beta Fock"),
            state.overlap.as_ref().expect("overlap"),
            state.alpha_electron_count.expect("alpha electrons"),
            state.beta_electron_count.expect("beta electrons"),
        )
        .expect("UCPHF system")
    }

    /// `[Cᵀ H' C]` on the `(a, i)` block in the legacy `norb × norb` layout.
    fn ov_rhs(propagator: &OccVirtResponsePropagator, operator: &Matrix) -> Matrix {
        let mo = propagator.fock_to_mo(operator).expect("MO projection");
        let norb = propagator.num_orbitals();
        let mut rhs = Matrix::zeros(norb, norb);
        for &i in propagator.occupied() {
            for &a in propagator.virtuals() {
                rhs[(a, i)] = mo[(a, i)];
            }
        }
        rhs
    }

    /// Deterministic pseudo-random amplitudes in the legacy layout.
    fn synthetic_ov(propagator: &OccVirtResponsePropagator, seed: usize) -> Matrix {
        let norb = propagator.num_orbitals();
        let mut u = Matrix::zeros(norb, norb);
        for &i in propagator.occupied() {
            for &a in propagator.virtuals() {
                u[(a, i)] = (((a * 11 + i * 7 + seed * 5) % 13) as f64 - 6.0) * 1.0e-2;
            }
        }
        u
    }

    #[test]
    fn rectangular_orbital_blocks_match_dense_embedding_in_both_parities() {
        let nao = FAER_MATMUL_MIN_DIM + 3;
        let nmo = 11;
        let c = Matrix::from_vec(
            nao,
            nmo,
            (0..nao * nmo)
                .map(|i| (0.37 * i as f64).sin() * 0.2)
                .collect(),
        )
        .unwrap();
        let occupations = vec![2., 0., 2., 0., 2., 0., 0., 0., 2., 0., 0.];
        let energies = (0..nmo).map(|i| i as f64 * 0.5).collect::<Vec<_>>();
        let bands = BandBlock::<f64>::new(c.clone(), energies.clone(), occupations, 2.0).unwrap();
        let occupied = bands.occupied().to_vec();
        let virtuals = bands.virtuals().to_vec();
        let response = Matrix::from_vec(
            nao,
            nao,
            (0..nao * nao).map(|i| (0.29 * i as f64).cos()).collect(),
        )
        .unwrap();
        for parity in [OperatorParity::Hermitian, OperatorParity::AntiHermitian] {
            let system = ResponseSystem::new(
                vec![vec![KPair::gamma(bands.clone())]],
                SpinLayout::Restricted,
                KCoupling::Molecular,
                parity,
                SolverPolicy::default(),
            )
            .unwrap();
            assert!(system.pairs[0][0].use_orbital_blocks());
            let mut amplitudes = Amplitude::zeros(&system);
            let mut core = Matrix::zeros(nmo, nmo);
            for (a_pos, &a) in virtuals.iter().enumerate() {
                for (i_pos, &i) in occupied.iter().enumerate() {
                    let value = (0.3 + a_pos as f64 - i_pos as f64) * 0.01;
                    amplitudes.blocks[0][0].resonant[(a_pos, i_pos)] = value;
                    core[(a, i)] = 2.0 * value;
                    core[(i, a)] = if parity == OperatorParity::AntiHermitian {
                        -2.0 * value
                    } else {
                        2.0 * value
                    };
                }
            }
            let expected = c.mul(&core).unwrap().mul(&c.transpose()).unwrap();
            let density = delta_density(&system, &amplitudes).unwrap();
            let actual = density.single().unwrap();
            for (&x, &y) in actual.data().iter().zip(expected.data()) {
                assert!((x - y).abs() < 1.0e-13, "{x:e} vs {y:e}");
            }
            let mut kernel = |_: &Density<f64>| {
                Ok(Density {
                    spin: vec![vec![response.clone()]],
                })
            };
            let actual = operator_apply(&system, &mut kernel, &amplitudes).unwrap();
            let projected = c.transpose().mul(&response).unwrap().mul(&c).unwrap();
            for (a_pos, &a) in virtuals.iter().enumerate() {
                for (i_pos, &i) in occupied.iter().enumerate() {
                    let expected = (energies[a] - energies[i])
                        * amplitudes.blocks[0][0].resonant[(a_pos, i_pos)]
                        + projected[(a, i)];
                    assert!(
                        (expected - actual.blocks[0][0].resonant[(a_pos, i_pos)]).abs() < 1.0e-12
                    );
                }
            }
        }
    }

    /// Element-by-element `to_bits` equality; returns the first differing
    /// `(row, col)` with both values instead of panicking, so a failure
    /// names the first differing iteration's footprint.
    fn first_bit_difference(a: &Matrix, b: &Matrix) -> Option<(usize, usize, f64, f64)> {
        assert_eq!((a.nrows(), a.ncols()), (b.nrows(), b.ncols()));
        for r in 0..a.nrows() {
            for c in 0..a.ncols() {
                if a[(r, c)].to_bits() != b[(r, c)].to_bits() {
                    return Some((r, c, a[(r, c)], b[(r, c)]));
                }
            }
        }
        None
    }

    fn assert_power_of_two_ratio(legacy: f64, new: f64, label: &str) {
        assert_eq!(
            legacy.to_bits(),
            (new * 2.0).to_bits(),
            "{label}: legacy metric {legacy:e} is not exactly 2 × the signed metric {new:e}"
        );
        if new != 0.0 {
            let ratio = legacy / new;
            assert_eq!(ratio, 2.0, "{label}: ratio {ratio}");
            assert_eq!(
                ratio.log2().fract(),
                0.0,
                "{label}: ratio {ratio} is not a power of two"
            );
        }
    }

    fn independent_residual(
        system: &ResponseSystem<f64>,
        kernel: &mut dyn FnMut(&Density<f64>) -> Result<Density<f64>>,
        rhs: &Amplitude<f64>,
        solution: &ResponseSolution<f64>,
    ) -> f64 {
        let mut residual = operator_apply(system, kernel, &solution.amplitudes).unwrap();
        residual.add_scaled_assign(rhs, -1.0).unwrap();
        let metric = system.metric();
        metric.inner(&residual, &residual).unwrap().sqrt() / metric.inner(rhs, rhs).unwrap().sqrt()
    }

    #[test]
    fn cg_rejects_recurrence_convergence_when_the_returned_amplitudes_fail_the_equation() {
        let gap = 0.0625;
        let bands = BandBlock::<f64>::new(
            Matrix::identity(3),
            vec![0.0, gap, gap],
            vec![2.0, 0.0, 0.0],
            2.0,
        )
        .unwrap();
        let system = ResponseSystem::new(
            vec![vec![KPair::gamma(bands)]],
            SpinLayout::Restricted,
            KCoupling::Molecular,
            OperatorParity::Hermitian,
            SolverPolicy {
                preconditioner: Preconditioner::Identity,
                indefinite: IndefiniteStrategy::Refuse,
            },
        )
        .unwrap();
        // The SPD operator has eigenvalues 10^-12 and 1. Cancelling the
        // nearly parallel products makes recursive convergence appear better than it is.
        let v = [0.3_f64.cos(), 0.3_f64.sin()];
        let delta = |i, j| f64::from(u8::from(i == j));
        let operator: [[f64; 2]; 2] = std::array::from_fn(|i| {
            std::array::from_fn(|j| delta(i, j) - (1.0 - 1.0e-12) * v[i] * v[j])
        });
        let mut kernel = |density: &Density<f64>| -> Result<Density<f64>> {
            let d = density.single()?;
            let input = [0.5 * d[(1, 0)], 0.5 * d[(2, 0)]];
            let mut out = Matrix::zeros(3, 3);
            for i in 0..2 {
                let value = (0..2)
                    .map(|j| (operator[i][j] - delta(i, j) * gap) * input[j])
                    .sum();
                out[(i + 1, 0)] = value;
                out[(0, i + 1)] = value;
            }
            Ok(Density::restricted(out))
        };
        let mut rhs = Matrix::zeros(3, 3);
        rhs[(1, 0)] = 1.0;
        rhs[(2, 0)] = 0.2;
        let rhs = Amplitude::from_ov_matrices(&system, &[&rhs]).unwrap();
        for budget in [3, 4] {
            let config = ResponseSolverConfig {
                max_iterations: budget,
                ..ResponseSolverConfig::default()
            };
            let solution =
                solve(&system, &mut kernel, &rhs, "ill-conditioned pair", &config).unwrap();
            let independent = independent_residual(&system, &mut kernel, &rhs, &solution);
            eprintln!(
                "CG step limit {budget}: reported {:.12e}, reconstructed {independent:.12e}",
                solution.residual
            );
            assert_eq!(solution.residual, independent);
            assert_eq!(solution.iterations, budget);
            assert!(solution.residual > config.accept_residual);
            assert!(!solution.converged);
            assert!(
                solution
                    .warnings
                    .iter()
                    .any(|line| line.contains("did NOT converge"))
            );
        }
    }

    // -----------------------------------------------------------------------
    // Migration gate (a): restricted water, every geometry RHS, the field
    // RHS and a synthetic RHS — amplitudes `==` bit for bit.
    // -----------------------------------------------------------------------

    #[test]
    fn restricted_water_amplitudes_are_bit_identical_to_solve_cphf() {
        let molecule = water();
        let (calc, options, mut generated) = converged(&molecule);
        let density = generated.electronic_state.density.clone().expect("density");
        let f_r = analytic_fock_geometry_derivatives_all(
            &calc, &molecule, &options, &generated, &density,
        )
        .expect("F_R");
        let s_r = generated
            .electronic_state
            .overlap_derivatives
            .clone()
            .expect("S_R");
        let field_ops = field_coupling_operators(&mut generated.scc_potential, &density)
            .expect("field operators");
        let propagator = restricted_propagator(&generated);
        let system = ResponseSystem::molecular_restricted(&propagator).expect("system");
        let config = ResponseSolverConfig::default();
        let state = &generated.electronic_state;
        let mut kernel = |dp: &Matrix| {
            cpscf_analytic_kernel_apply(state, &mut generated.scc_potential, &options, dp)
        };

        // Right-hand sides: 9 geometry columns, 3 field axes, 1 synthetic.
        let mut cases: Vec<(String, Matrix)> = Vec::new();
        for coordinate in 0..f_r.len() {
            let rhs =
                cphf_geometry_rhs(&propagator, &mut kernel, &f_r[coordinate], &s_r[coordinate])
                    .expect("geometry RHS")
                    .scaled(-1.0);
            cases.push((format!("R coordinate {coordinate}"), rhs));
        }
        for (axis, op) in field_ops.iter().enumerate() {
            cases.push((
                format!("F axis {axis}"),
                ov_rhs(&propagator, op).scaled(-1.0),
            ));
        }
        cases.push(("synthetic".to_string(), synthetic_ov(&propagator, 3)));

        for (label, rhs) in &cases {
            // Power-of-two claim on the RHS and on a random pair.
            let amp_rhs = Amplitude::from_ov_matrices(&system, &[rhs]).expect("import");
            let x = synthetic_ov(&propagator, 1);
            let y = synthetic_ov(&propagator, 4);
            let ax = Amplitude::from_ov_matrices(&system, &[&x]).unwrap();
            let ay = Amplitude::from_ov_matrices(&system, &[&y]).unwrap();
            assert_power_of_two_ratio(
                propagator.inner_product_f(rhs, rhs),
                system.metric().inner(&amp_rhs, &amp_rhs).unwrap(),
                label,
            );
            assert_power_of_two_ratio(
                propagator.inner_product_f(&x, &y),
                system.metric().inner(&ax, &ay).unwrap(),
                "synthetic pair",
            );

            let (u_old, _) = solve_cphf(
                &propagator,
                &mut kernel,
                rhs,
                config.max_iterations,
                config.tolerance,
            )
            .expect("legacy solve");
            let solution = {
                let mut solver_kernel = |dp: &Density<f64>| -> Result<Density<f64>> {
                    Ok(Density::restricted(kernel(dp.single()?)?))
                };
                let solution = solve(&system, &mut solver_kernel, &amp_rhs, label, &config)
                    .expect("generic solve");
                assert_eq!(
                    solution.residual,
                    independent_residual(&system, &mut solver_kernel, &amp_rhs, &solution)
                );
                solution
            };
            assert!(solution.converged, "{label}: not converged");
            assert!(
                solution.warnings.is_empty(),
                "{label}: {:?}",
                solution.warnings
            );
            assert_eq!(
                solution.solver_used,
                SolverKind::PreconditionedConjugateGradient
            );
            let u_new = solution
                .amplitudes
                .to_ov_matrices(&system)
                .expect("export")
                .remove(0);
            if let Some((r, c, a, b)) = first_bit_difference(&u_new, &u_old) {
                panic!(
                    "{label}: U differs at ({r}, {c}): generic {a:e} (bits {:016x}) vs legacy \
                     {b:e} (bits {:016x}) after {} iterations",
                    a.to_bits(),
                    b.to_bits(),
                    solution.iterations
                );
            }
            eprintln!(
                "restricted water [{label}]: amplitudes equal the legacy solve bitwise, measured residual {:.3e}",
                solution.residual,
            );
        }
    }

    // -----------------------------------------------------------------------
    // Migration gate (b): unrestricted CH3 — geometry and field RHS,
    // amplitudes `==` the unpreconditioned `UcphfSystem::solve`.
    // -----------------------------------------------------------------------

    #[test]
    fn unrestricted_ch3_amplitudes_are_bit_identical_to_ucphf_solve() {
        let molecule = ch3();
        let (calc, options, mut generated) = converged(&molecule);
        let (pa, pb) = {
            let state = &generated.electronic_state;
            (
                state.alpha_density.clone().expect("alpha density"),
                state.beta_density.clone().expect("beta density"),
            )
        };
        let density_total = {
            let mut t = pa.clone();
            t.add_assign(&pb).unwrap();
            t
        };
        let field_ops = field_coupling_operators(&mut generated.scc_potential, &density_total)
            .expect("field operators");
        let s_r = generated
            .electronic_state
            .overlap_derivatives
            .clone()
            .expect("S_R");
        let legacy = ucphf_system(&generated);
        let system = ResponseSystem::molecular_unrestricted(&legacy).expect("system");
        let config = ResponseSolverConfig::default();
        let mut spin_fr = Vec::new();
        for coordinate in [2usize, 3] {
            spin_fr.push((
                coordinate,
                analytic_spin_fock_geometry_derivatives(
                    &calc, &molecule, &options, &generated, &pa, &pb, coordinate,
                )
                .expect("spin F_R"),
            ));
        }
        let state = &generated.electronic_state;
        let mut kernel = |da: &Matrix, db: &Matrix| {
            ucphf_analytic_kernel_apply(
                state,
                &mut generated.scc_potential,
                &options,
                &pa,
                &pb,
                da,
                db,
            )
        };

        let mut cases: Vec<(String, SpinPair)> = Vec::new();
        for (coordinate, (fa, fb)) in &spin_fr {
            let s_a = &s_r[*coordinate];
            let p_s_alpha = legacy.alpha.metric_density_response(s_a).unwrap();
            let p_s_beta = legacy.beta.metric_density_response(s_a).unwrap();
            let (k_alpha, k_beta) = kernel(&p_s_alpha, &p_s_beta).unwrap();
            let mut fock_known_alpha = fa.clone();
            fock_known_alpha.add_assign(&k_alpha).unwrap();
            let mut fock_known_beta = fb.clone();
            fock_known_beta.add_assign(&k_beta).unwrap();
            let rhs = legacy
                .geometry_rhs_from_fock_known(&fock_known_alpha, &fock_known_beta, s_a)
                .unwrap()
                .scaled(-1.0);
            cases.push((format!("R coordinate {coordinate}"), rhs));
        }
        for (axis, op) in field_ops.iter().enumerate() {
            let rhs = SpinPair {
                alpha: ov_rhs(&legacy.alpha, op),
                beta: ov_rhs(&legacy.beta, op),
            }
            .scaled(-1.0);
            cases.push((format!("F axis {axis}"), rhs));
        }

        for (label, rhs) in &cases {
            let amp_rhs =
                Amplitude::from_ov_matrices(&system, &[&rhs.alpha, &rhs.beta]).expect("import");
            assert_power_of_two_ratio(
                legacy.inner_product(rhs, rhs),
                system.metric().inner(&amp_rhs, &amp_rhs).unwrap(),
                label,
            );
            let (u_old, _) = legacy
                .solve(&mut kernel, rhs, config.max_iterations, config.tolerance)
                .expect("legacy UCPHF solve");
            let solution = {
                let mut solver_kernel = |dp: &Density<f64>| -> Result<Density<f64>> {
                    let (da, db) = dp.pair()?;
                    let (ka, kb) = kernel(da, db)?;
                    Ok(Density::unrestricted(ka, kb))
                };
                let solution = solve(&system, &mut solver_kernel, &amp_rhs, label, &config)
                    .expect("generic solve");
                assert_eq!(
                    solution.residual,
                    independent_residual(&system, &mut solver_kernel, &amp_rhs, &solution)
                );
                solution
            };
            assert!(solution.converged, "{label}: not converged");
            assert_eq!(solution.solver_used, SolverKind::ConjugateGradient);
            let u_new = solution.amplitudes.to_ov_matrices(&system).expect("export");
            for (spin, (mine, theirs)) in [(&u_new[0], &u_old.alpha), (&u_new[1], &u_old.beta)]
                .into_iter()
                .enumerate()
            {
                if let Some((r, c, a, b)) = first_bit_difference(mine, theirs) {
                    panic!(
                        "{label} spin {spin}: U differs at ({r}, {c}): generic {a:e} vs legacy {b:e} \
                         after {} iterations",
                        solution.iterations
                    );
                }
            }
            eprintln!(
                "unrestricted CH3 [{label}]: amplitudes equal the legacy solve bitwise, measured residual {:.3e}",
                solution.residual,
            );
        }
    }

    // -----------------------------------------------------------------------
    // Degeneracy screen
    // -----------------------------------------------------------------------

    #[test]
    fn degeneracy_screen_reports_the_fixture_gaps() {
        let (_, _, generated) = converged(&water());
        let propagator = restricted_propagator(&generated);
        let system = ResponseSystem::molecular_restricted(&propagator).unwrap();
        let screen = screen_denominators(&system, ResponseSolverConfig::default().min_denominator)
            .expect("water passes the screen")
            .expect("water has occupied–virtual pairs");
        eprintln!("the unified response solver degeneracy screen water (restricted): {screen:?}");
        assert!(screen.gap >= 1.0e-3);
        // The smallest occ–virt gap of an aufbau-filled block is HOMO–LUMO.
        let homo = *propagator.occupied_indices().last().unwrap();
        let lumo = propagator.virtual_indices()[0];
        assert_eq!((screen.left_band, screen.right_band), (lumo, homo));

        let (_, _, generated) = converged(&ch3());
        let legacy = ucphf_system(&generated);
        let system = ResponseSystem::molecular_unrestricted(&legacy).unwrap();
        let screen = screen_denominators(&system, ResponseSolverConfig::default().min_denominator)
            .expect("CH3 passes the screen")
            .expect("CH3 has occupied–virtual pairs");
        eprintln!("the unified response solver degeneracy screen CH3 (unrestricted): {screen:?}");
        assert!(screen.gap >= 1.0e-3);
    }

    fn toy_block(eps: Vec<f64>, f: Vec<f64>, f_max: f64) -> Result<BandBlock<f64>> {
        let n = eps.len();
        let mut c = Matrix::zeros(n, n);
        for i in 0..n {
            for j in 0..n {
                c[(i, j)] = if i == j {
                    1.0
                } else {
                    0.05 * (i + 2 * j) as f64
                };
            }
        }
        BandBlock::new(c, eps, f, f_max)
    }

    fn toy_system(block: BandBlock<f64>) -> ResponseSystem<f64> {
        ResponseSystem::new(
            vec![vec![KPair::gamma(block)]],
            SpinLayout::Restricted,
            KCoupling::Molecular,
            OperatorParity::Hermitian,
            SolverPolicy::default(),
        )
        .unwrap()
    }

    fn zero_kernel(dp: &Density<f64>) -> Result<Density<f64>> {
        let block = dp.single()?;
        Ok(Density::restricted(Matrix::zeros(
            block.nrows(),
            block.ncols(),
        )))
    }

    /// Block elimination of one mode gives the plain solve's amplitudes:
    /// a mode that is no eigenvector (it couples to the rest), on a system
    /// whose denominators span 0.2 to 2.5 Eh, for three right-hand sides
    /// (one with no component along the mode, one along it only, one
    /// general), and the Schur complement is the true relaxed curvature
    /// `1 / ⟨u, A⁻¹ u⟩`.
    #[test]
    fn a_deflated_mode_reproduces_the_plain_solve() {
        let block = toy_block(vec![-1.0, -0.6, -0.4, 0.3, 0.8, 1.5], vec![2.0, 2.0, 2.0, 0.0, 0.0, 0.0], 2.0)
            .unwrap();
        let system = toy_system(block);
        let shape = Amplitude::zeros(&system).to_ov_matrices(&system).unwrap()[0].clone();
        let (rows, cols) = (shape.nrows(), shape.ncols());
        let filled = |f: &dyn Fn(usize, usize) -> f64| {
            let mut m = Matrix::zeros(rows, cols);
            for i in 0..rows {
                for a in 0..cols {
                    m[(i, a)] = f(i, a);
                }
            }
            Amplitude::from_ov_matrices(&system, &[&m]).unwrap()
        };
        let mode = filled(&|i, a| 1.0 + 0.3 * i as f64 - 0.2 * a as f64);
        let config = ResponseSolverConfig { tolerance: 1e-13, accept_residual: 1e-11, ..Default::default() };
        let mut kernel = zero_kernel;
        let (deflated, schur) = system.clone().with_deflated_mode(&mut kernel, &mode, &config).unwrap();
        let metric = system.metric();
        let norm = metric.inner(&mode, &mode).unwrap().sqrt();
        let mut unit = Amplitude::zeros(&system);
        unit.add_scaled_assign(&mode, 1.0 / norm).unwrap();
        let inverse = solve(&system, &mut kernel, &unit, "u", &config).unwrap().amplitudes;
        let relaxed = 1.0 / metric.inner(&unit, &inverse).unwrap();
        assert!((schur - relaxed).abs() <= 1e-10 * relaxed.abs(), "{schur} against {relaxed}");
        let general = filled(&|i, a| (i as f64 - 1.0) * 0.7 + 0.1 * a as f64 * a as f64);
        let mut orthogonal = general.clone();
        let along = metric.inner(&unit, &general).unwrap();
        orthogonal.add_scaled_assign(&unit, -along).unwrap();
        for (name, rhs) in [("orthogonal", orthogonal), ("along", unit.clone()), ("general", general)] {
            let plain = solve(&system, &mut kernel, &rhs, name, &config).unwrap().amplitudes;
            let eliminated = solve(&deflated, &mut kernel, &rhs, name, &config).unwrap().amplitudes;
            let mut difference = eliminated.clone();
            difference.add_scaled_assign(&plain, -1.0).unwrap();
            let off = metric.inner(&difference, &difference).unwrap().sqrt();
            let size = metric.inner(&plain, &plain).unwrap().sqrt();
            assert!(off <= 1e-10 * size, "{name}: {off:.3e} against {size:.3e}");
        }
    }

    #[test]
    fn degeneracy_screen_refuses_a_near_degenerate_pair_by_name() {
        let block = toy_block(vec![-1.0, -1.0 + 5.0e-4, 1.0], vec![2.0, 0.0, 0.0], 2.0).unwrap();
        let system = toy_system(block);
        let rhs = Amplitude::zeros(&system);
        let mut kernel = zero_kernel;
        let err = solve(
            &system,
            &mut kernel,
            &rhs,
            "toy",
            &ResponseSolverConfig::default(),
        )
        .expect_err("must refuse");
        let message = err.to_string();
        assert!(message.contains("degeneracy screen"), "{message}");
        assert!(message.contains("5.000e-4"), "{message}");
        assert!(message.contains("m = 1"), "{message}");
        assert!(message.contains("n = 0"), "{message}");
        // The same system passes with a looser screen and solves.
        let mut loose = ResponseSolverConfig::default();
        loose.min_denominator = 1.0e-4;
        solve(&system, &mut kernel, &rhs, "toy", &loose).expect("passes at 1e-4");
    }

    // -----------------------------------------------------------------------
    // Typed refusals
    // -----------------------------------------------------------------------

    #[test]
    fn fractional_occupation_is_refused_at_construction() {
        let err = toy_block(vec![-1.0, 0.0, 1.0], vec![2.0, 0.5, 0.0], 2.0).expect_err("refuse");
        let message = err.to_string();
        assert!(message.contains("fractional occupation"), "{message}");
        assert!(message.contains("band 1"), "{message}");
        // An occupation of the wrong f_max is fractional too.
        assert!(toy_block(vec![-1.0, 1.0], vec![1.0, 0.0], 2.0).is_err());
        // Exact 0 / f_max passes.
        toy_block(vec![-1.0, 1.0], vec![2.0, 0.0], 2.0).unwrap();
    }

    #[test]
    fn deferred_configurations_are_typed_refusals() {
        let block = toy_block(vec![-1.0, 1.0], vec![2.0, 0.0], 2.0).unwrap();
        let config = ResponseSolverConfig::default();

        let bloch = ResponseSystem::new(
            vec![vec![KPair::gamma(block.clone())]],
            SpinLayout::Restricted,
            KCoupling::Bloch {
                q: [0.25, 0.0, 0.0],
            },
            OperatorParity::Hermitian,
            SolverPolicy::default(),
        )
        .unwrap();
        assert!(bloch.stores_antiresonant());
        let rhs = Amplitude::zeros(&bloch);
        assert!(rhs.blocks[0][0].antiresonant.is_some());
        // The refusal is a TYPED deferral, not an InvalidInput: the stage is a
        // field, and Display still spells it out (the response-solver hygiene work).
        let expect_stage = |error: GxtbError, wanted: &str| {
            let message = error.to_string();
            let GxtbError::NotImplemented { stage, .. } = &error else {
                panic!("expected NotImplemented, got {error:?}");
            };
            assert!(stage.starts_with(wanted), "{stage}");
            assert!(
                message.contains(&format!("roadmap item: {wanted}")),
                "{message}"
            );
        };
        expect_stage(
            solve(&bloch, &mut zero_kernel, &rhs, "q", &config).expect_err("the q-phased kernel"),
            "the q-phased kernel",
        );

        let mut minres = toy_system(block.clone());
        minres.policy.indefinite = IndefiniteStrategy::Minres;
        let rhs = Amplitude::zeros(&minres);
        expect_stage(
            solve(&minres, &mut zero_kernel, &rhs, "minres", &config)
                .expect_err("the anti-Hermitian response sector"),
            "the anti-Hermitian response sector",
        );

        // The anti-Hermitian sector used to be refused here (the anti-Hermitian response sector). It
        // SHIPS now (design §8.2 (the imaginary response and magnetizability)): the same loop, with
        // `delta_density`'s partner entry flipped. What is asserted instead
        // is that the sector runs and returns a converged solution.
        let mut anti = toy_system(block);
        anti.parity = OperatorParity::AntiHermitian;
        let mut rhs = Amplitude::zeros(&anti);
        rhs.blocks[0][0].resonant[(0, 0)] = 1.0;
        let solution =
            solve(&anti, &mut zero_kernel, &rhs, "B", &config).expect("the sector is implemented");
        assert!(solution.converged);
    }

    /// The ANTI-HERMITIAN density image is REAL ANTISYMMETRIC, and it is the
    /// Hermitian one with exactly one sign flipped (design §8.2: `δP = iA`).
    #[test]
    fn the_antihermitian_density_image_is_antisymmetric() {
        let block = toy_block(vec![-1.0, 1.0], vec![2.0, 0.0], 2.0).unwrap();
        let hermitian = toy_system(block.clone());
        let mut anti = toy_system(block);
        anti.parity = OperatorParity::AntiHermitian;
        let mut amplitudes = Amplitude::zeros(&hermitian);
        amplitudes.blocks[0][0].resonant[(0, 0)] = 0.37;
        let symmetric = delta_density(&hermitian, &amplitudes)
            .unwrap()
            .single()
            .unwrap()
            .clone();
        let antisymmetric = delta_density(&anti, &amplitudes)
            .unwrap()
            .single()
            .unwrap()
            .clone();
        let n = symmetric.nrows();
        let mut sym_defect = 0.0_f64;
        let mut anti_defect = 0.0_f64;
        for r in 0..n {
            for c in 0..n {
                sym_defect = sym_defect.max((symmetric[(r, c)] - symmetric[(c, r)]).abs());
                anti_defect =
                    anti_defect.max((antisymmetric[(r, c)] + antisymmetric[(c, r)]).abs());
            }
        }
        // Threshold: exact by construction (the two writes are the same f64
        // word with opposite signs), so 0.0 is the honest bound.
        assert_eq!(sym_defect, 0.0, "the Hermitian image must be symmetric");
        assert_eq!(
            anti_defect, 0.0,
            "the anti-Hermitian image must be ANTIsymmetric"
        );
        assert!(
            antisymmetric.max_abs() > 1.0e-6,
            "the anti-Hermitian image collapsed to zero"
        );
    }

    #[test]
    fn indefinite_curvature_is_refused() {
        // Occupied band ABOVE the virtual one: Δε < 0 on the resonant block,
        // so D is negative in ⟨,⟩_g and the curvature check must fire.
        let block = toy_block(vec![1.0, -0.5, 2.0], vec![2.0, 0.0, 0.0], 2.0).unwrap();
        let system = toy_system(block);
        let mut rhs = Amplitude::zeros(&system);
        rhs.blocks[0][0].resonant[(0, 0)] = 1.0;
        let message = solve(
            &system,
            &mut zero_kernel,
            &rhs,
            "toy",
            &ResponseSolverConfig::default(),
        )
        .expect_err("indefinite")
        .to_string();
        assert!(message.contains("curvature"), "{message}");
        assert!(message.contains("not positive definite"), "{message}");
    }

    /// A flat direction is refused whatever the sign its curvature rounds to,
    /// zero itself included; a curvature above the resolution is solved.
    #[test]
    fn a_flat_direction_is_refused_on_either_side_of_zero() {
        let identity = Matrix::from_vec(2, 2, vec![1.0, 0.0, 0.0, 1.0]).unwrap();
        let block = BandBlock::new(identity, vec![0.0, 1.0], vec![2.0, 0.0], 2.0).unwrap();
        let system = toy_system(block);
        let mut rhs = Amplitude::zeros(&system);
        rhs.blocks[0][0].resonant[(0, 0)] = 1.0;
        let scaled = |factor: f64| {
            move |dp: &Density<f64>| -> Result<Density<f64>> {
                Ok(Density::restricted(dp.single()?.scaled(-factor)))
            }
        };
        // The bare curvature is 1; a kernel −s dP takes `weight · s` from it.
        let image = operator_apply(&system, &mut scaled(1.0), &rhs).unwrap();
        let weight = 1.0 - image.blocks[0][0].resonant[(0, 0)];
        assert!(weight > 0.1, "{weight}");
        let solved = |curvature: f64| {
            let mut kernel = scaled((1.0 - curvature) / weight);
            solve(&system, &mut kernel, &rhs, "toy", &ResponseSolverConfig::default())
        };
        for curvature in [-1.0e-3, -1.0e-9, -4.0e-16, 0.0, 4.0e-16, 1.0e-14, 5.0e-13] {
            let message = solved(curvature).expect_err("flat").to_string();
            assert!(message.contains("NOT A MINIMUM"), "{curvature:e}: {message}");
        }
        for curvature in [1.0e-9, 1.0e-6, 1.0e-3, 0.5] {
            let solution = solved(curvature).unwrap();
            let amplitude = solution.amplitudes.blocks[0][0].resonant[(0, 0)];
            assert!(
                (amplitude * curvature - 1.0).abs() < 1.0e-6,
                "{curvature:e}: {amplitude:e}"
            );
        }
    }

    // -----------------------------------------------------------------------
    // Convergence-report policy
    // -----------------------------------------------------------------------

    #[test]
    fn artificial_non_convergence_is_returned_with_a_warning() {
        let molecule = water();
        let (calc, options, mut generated) = converged(&molecule);
        let density = generated.electronic_state.density.clone().unwrap();
        let f_r = analytic_fock_geometry_derivatives_all(
            &calc, &molecule, &options, &generated, &density,
        )
        .unwrap();
        let s_r = generated
            .electronic_state
            .overlap_derivatives
            .clone()
            .unwrap();
        let propagator = restricted_propagator(&generated);
        let system = ResponseSystem::molecular_restricted(&propagator).unwrap();
        let state = &generated.electronic_state;
        let mut kernel = |dp: &Matrix| {
            cpscf_analytic_kernel_apply(state, &mut generated.scc_potential, &options, dp)
        };
        let rhs = cphf_geometry_rhs(&propagator, &mut kernel, &f_r[0], &s_r[0])
            .unwrap()
            .scaled(-1.0);
        let amp_rhs = Amplitude::from_ov_matrices(&system, &[&rhs]).unwrap();
        let mut solver_kernel = |dp: &Density<f64>| -> Result<Density<f64>> {
            Ok(Density::restricted(kernel(dp.single()?)?))
        };

        // (c) the iteration cap with finite values: returned, converged = false.
        let mut config = ResponseSolverConfig::default();
        config.max_iterations = 1;
        let solution = solve(
            &system,
            &mut solver_kernel,
            &amp_rhs,
            "R(atom 0, x)",
            &config,
        )
        .expect("returned, not an error");
        assert!(!solution.converged);
        assert_eq!(solution.iterations, 1);
        assert!(solution.residual.is_finite() && solution.residual > config.accept_residual);
        assert_eq!(solution.warnings.len(), 1);
        let line = &solution.warnings[0];
        eprintln!("the unified response solver non-convergence warning: {line}");
        assert!(line.starts_with(WARNING_PREFIX), "{line}");
        assert!(line.contains("R(atom 0, x)"), "{line}");
        assert!(
            line.contains(&format!("{:.3e}", solution.residual)),
            "{line}"
        );
        assert!(line.contains("after 1 iteration"), "{line}");
        assert!(line.contains("converged = false"), "{line}");
        // design §15(h): the state is visible in the PROVENANCE, not only in
        // the boolean — and the report's fold agrees with the single solve.
        assert_eq!(
            solution.provenance(),
            Provenance::Unconverged {
                residual: solution.residual,
                iterations: 1,
            }
        );
        let mut report = ResponseReport::new();
        report.absorb(&solution);
        assert!(!report.converged);
        assert_eq!(report.provenance(), solution.provenance());
        assert_eq!(report.warnings, solution.warnings);
        assert_eq!(report.max_residual, solution.residual);
        assert_eq!(
            report.solves,
            [SolveSummary {
                perturbation: "R(atom 0, x)".to_string(),
                residual: solution.residual,
                iterations: 1,
                converged: false,
            }]
        );

        // (b) loose convergence: an unreachable tolerance with a permissive
        // acceptance, cut after two steps → the residual is above the
        // tolerance but within accept_residual: converged = true + a warning.
        // (Water in this basis has an 8-dimensional ov space, so an
        // uncapped CG reaches an EXACTLY zero residual — legitimately clean —
        // which is why the cap is what makes this case loose.)
        let mut loose = ResponseSolverConfig::default();
        loose.tolerance = 1.0e-30;
        loose.accept_residual = 1.0;
        loose.max_iterations = 2;
        let solution = solve(
            &system,
            &mut solver_kernel,
            &amp_rhs,
            "R(atom 0, x)",
            &loose,
        )
        .expect("returned");
        assert!(solution.converged);
        assert_eq!(solution.iterations, 2);
        assert!(solution.residual > loose.tolerance && solution.residual <= loose.accept_residual);
        assert_eq!(solution.warnings.len(), 1);
        assert!(solution.warnings[0].starts_with(WARNING_PREFIX));
        assert!(
            solution.warnings[0].contains("loose convergence"),
            "{}",
            solution.warnings[0]
        );
        eprintln!(
            "the unified response solver loose-convergence warning: {}",
            solution.warnings[0]
        );

        // (a) clean.
        let solution = solve(
            &system,
            &mut solver_kernel,
            &amp_rhs,
            "R(atom 0, x)",
            &ResponseSolverConfig::default(),
        )
        .unwrap();
        assert!(solution.converged && solution.warnings.is_empty());
        assert_eq!(solution.provenance(), Provenance::Analytic);

        // The sink captures what a consumer forwards.
        let ((), lines) = crate::diagnostics::warning_sink::capture(|| report.emit());
        assert_eq!(lines, report.warnings);
    }

    // -----------------------------------------------------------------------
    // Conformance: self-adjoint and positive in ⟨,⟩_g
    // -----------------------------------------------------------------------

    #[test]
    fn conformance_restricted_water_is_self_adjoint_and_positive() {
        let molecule = water();
        let (_, options, mut generated) = converged(&molecule);
        let propagator = restricted_propagator(&generated);
        let system = ResponseSystem::molecular_restricted(&propagator).unwrap();
        let state = &generated.electronic_state;
        let mut kernel = |dp: &Density<f64>| -> Result<Density<f64>> {
            Ok(Density::restricted(cpscf_analytic_kernel_apply(
                state,
                &mut generated.scc_potential,
                &options,
                dp.single()?,
            )?))
        };
        let x = Amplitude::from_ov_matrices(&system, &[&synthetic_ov(&propagator, 1)]).unwrap();
        let y = Amplitude::from_ov_matrices(&system, &[&synthetic_ov(&propagator, 4)]).unwrap();
        let report = conformance(&system, &mut kernel, &x, &y).unwrap();
        eprintln!("the unified response solver conformance water: {report:?}");
        assert!(report.relative_asymmetry <= 1.0e-9, "{report:?}");
        assert!(
            report.curvature_x > 0.0 && report.curvature_y > 0.0,
            "{report:?}"
        );
    }

    #[test]
    fn conformance_unrestricted_ch3_is_self_adjoint_and_positive() {
        let molecule = ch3();
        let (_, options, mut generated) = converged(&molecule);
        let (pa, pb) = {
            let state = &generated.electronic_state;
            (
                state.alpha_density.clone().unwrap(),
                state.beta_density.clone().unwrap(),
            )
        };
        let legacy = ucphf_system(&generated);
        let system = ResponseSystem::molecular_unrestricted(&legacy).unwrap();
        let state = &generated.electronic_state;
        let mut kernel = |dp: &Density<f64>| -> Result<Density<f64>> {
            let (da, db) = dp.pair()?;
            let (ka, kb) = ucphf_analytic_kernel_apply(
                state,
                &mut generated.scc_potential,
                &options,
                &pa,
                &pb,
                da,
                db,
            )?;
            Ok(Density::unrestricted(ka, kb))
        };
        let x = Amplitude::from_ov_matrices(
            &system,
            &[
                &synthetic_ov(&legacy.alpha, 1),
                &synthetic_ov(&legacy.beta, 2),
            ],
        )
        .unwrap();
        let y = Amplitude::from_ov_matrices(
            &system,
            &[
                &synthetic_ov(&legacy.alpha, 5),
                &synthetic_ov(&legacy.beta, 6),
            ],
        )
        .unwrap();
        let report = conformance(&system, &mut kernel, &x, &y).unwrap();
        eprintln!("the unified response solver conformance CH3: {report:?}");
        assert!(report.relative_asymmetry <= 1.0e-9, "{report:?}");
        assert!(
            report.curvature_x > 0.0 && report.curvature_y > 0.0,
            "{report:?}"
        );
    }

    // -----------------------------------------------------------------------
    // The general form: complex field, rotation, layouts
    // -----------------------------------------------------------------------

    fn toy_complex_system() -> ResponseSystem<c64> {
        let n = 4;
        let c = Mat::from_fn(n, n, |i, j| {
            c64::new(
                if i == j {
                    1.0
                } else {
                    0.1 * (i as f64) - 0.05 * (j as f64)
                },
                0.03 * ((i + j) as f64),
            )
        });
        let block =
            BandBlock::<c64>::new(c, vec![-1.0, -0.4, 0.3, 0.9], vec![2.0, 2.0, 0.0, 0.0], 2.0)
                .unwrap();
        ResponseSystem::new(
            vec![vec![KPair::gamma(block)]],
            SpinLayout::Restricted,
            KCoupling::Molecular,
            OperatorParity::Hermitian,
            SolverPolicy::default(),
        )
        .unwrap()
    }

    fn complex_amplitude(system: &ResponseSystem<c64>, seed: f64) -> Amplitude<c64> {
        let mut amp = Amplitude::zeros(system);
        let (nv, no) = system.pairs[0][0].resonant_shape();
        for m in 0..nv {
            for n in 0..no {
                amp.blocks[0][0].resonant[(m, n)] =
                    c64::new(0.3 * (m as f64) - seed, 0.2 * (n as f64) + 0.5 * seed);
            }
        }
        amp
    }

    #[test]
    fn complex_metric_is_symmetric_and_reduces_to_the_real_one() {
        let system = toy_complex_system();
        let metric = system.metric();
        let x = complex_amplitude(&system, 0.7);
        let y = complex_amplitude(&system, -1.3);
        // Re(conj(x) y) is symmetric; the bilinear form is symmetric without conjugation.
        assert_eq!(metric.inner(&x, &y).unwrap(), metric.inner(&y, &x).unwrap());
        assert_eq!(
            metric.bilinear(&x, &y).unwrap(),
            metric.bilinear(&y, &x).unwrap()
        );
        // ⟨x,x⟩_g > 0 on the resonant block (g = +2).
        assert!(metric.inner(&x, &x).unwrap() > 0.0);
        // Hand evaluation of one element set: Σ 2 Re(conj(x) y).
        let mut expected = 0.0;
        let (nv, no) = system.pairs[0][0].resonant_shape();
        for n in 0..no {
            for m in 0..nv {
                let (a, b) = (
                    x.blocks[0][0].resonant[(m, n)],
                    y.blocks[0][0].resonant[(m, n)],
                );
                expected += (c64::new(2.0, 0.0) * a).real_product(b);
            }
        }
        assert_eq!(metric.inner(&x, &y).unwrap(), expected);

        // A real-valued complex amplitude gives the f64 metric bit for bit.
        let real_block =
            toy_block(vec![-1.0, -0.4, 0.3, 0.9], vec![2.0, 2.0, 0.0, 0.0], 2.0).unwrap();
        let real_system = toy_system(real_block);
        let mut xr = Amplitude::zeros(&real_system);
        let mut xc = Amplitude::zeros(&system);
        let mut yr = Amplitude::zeros(&real_system);
        let mut yc = Amplitude::zeros(&system);
        for m in 0..nv {
            for n in 0..no {
                let (a, b) = (0.1 * (m as f64) - 0.7, 0.25 * (n as f64) + 0.4);
                xr.blocks[0][0].resonant[(m, n)] = a;
                yr.blocks[0][0].resonant[(m, n)] = b;
                xc.blocks[0][0].resonant[(m, n)] = c64::new(a, 0.0);
                yc.blocks[0][0].resonant[(m, n)] = c64::new(b, 0.0);
            }
        }
        assert_eq!(
            real_system.metric().inner(&xr, &yr).unwrap().to_bits(),
            system.metric().inner(&xc, &yc).unwrap().to_bits()
        );
        assert_eq!(
            real_system.metric().bilinear(&xr, &yr).unwrap(),
            system.metric().bilinear(&xc, &yc).unwrap().re
        );
    }

    #[test]
    fn complex_solve_of_a_kernel_free_system_inverts_the_denominators() {
        // K = 0: (D U)_mn = Δε_mn U_mn, so U = rhs / Δε exactly.
        let system = toy_complex_system();
        let rhs = complex_amplitude(&system, 0.2);
        let mut kernel = |dp: &Density<c64>| -> Result<Density<c64>> {
            let (r, c) = c64::dense_shape(dp.single()?);
            Ok(Density::restricted(Mat::<c64>::zeros(r, c)))
        };
        let solution = solve(
            &system,
            &mut kernel,
            &rhs,
            "toy",
            &ResponseSolverConfig::default(),
        )
        .unwrap();
        assert!(solution.converged, "{solution:?}");
        let pair = &system.pairs[0][0];
        for (n_pos, &n) in pair.right.occupied().iter().enumerate() {
            for (m_pos, &m) in pair.left.virtuals().iter().enumerate() {
                let expected = rhs.blocks[0][0].resonant[(m_pos, n_pos)]
                    .div_real(pair.left.energies()[m] - pair.right.energies()[n]);
                let got = solution.amplitudes.blocks[0][0].resonant[(m_pos, n_pos)];
                assert!((got - expected).norm() <= 1.0e-12, "{got} vs {expected}");
            }
        }
    }

    #[test]
    fn rotation_parallel_transport_fills_minus_half_overlap() {
        let block = toy_block(vec![-1.0, -0.4, 0.3, 0.9], vec![2.0, 2.0, 0.0, 0.0], 2.0).unwrap();
        let system = toy_system(block);
        let amplitude = Amplitude::zeros(&system);
        let mut s_oo = Matrix::zeros(2, 2);
        s_oo[(0, 0)] = 0.4;
        s_oo[(0, 1)] = -0.2;
        s_oo[(1, 0)] = -0.2;
        s_oo[(1, 1)] = 0.6;
        let rotation =
            Rotation::parallel_transport(&system, amplitude, &[vec![s_oo.clone()]]).unwrap();
        for i in 0..2 {
            for j in 0..2 {
                assert_eq!(rotation.occ_occ[0][0][(i, j)], -0.5 * s_oo[(i, j)]);
            }
        }
        // Wrong block shape is a typed error.
        assert!(
            Rotation::parallel_transport(&system, rotation.amplitude, &[vec![Matrix::zeros(3, 2)]])
                .is_err()
        );
    }

    #[test]
    fn legacy_layout_round_trip_and_layout_checks() {
        let (_, _, generated) = converged(&water());
        let propagator = restricted_propagator(&generated);
        let system = ResponseSystem::molecular_restricted(&propagator).unwrap();
        let u = synthetic_ov(&propagator, 9);
        let amp = Amplitude::from_ov_matrices(&system, &[&u]).unwrap();
        let back = amp.to_ov_matrices(&system).unwrap().remove(0);
        assert!(first_bit_difference(&u, &back).is_none());
        // The density image equals the legacy propagator's, bit for bit.
        let legacy = propagator.amplitudes_to_ao_density(&u).unwrap();
        let generic = delta_density(&system, &amp).unwrap();
        assert!(first_bit_difference(generic.single().unwrap(), &legacy).is_none());
        // A stored antiresonant block on a molecular system is refused.
        let mut bad = amp.clone();
        bad.blocks[0][0].antiresonant = Some(Matrix::zeros(1, 1));
        assert!(bad.check_layout(&system, "test").is_err());
        // Spin-count mismatch is refused.
        assert!(Amplitude::from_ov_matrices(&system, &[&u, &u]).is_err());
    }

    // -----------------------------------------------------------------------
    // The ANTI-HERMITIAN sector (design §2.2 / §8.2, the imaginary response and magnetizability)
    // -----------------------------------------------------------------------

    /// The generic conformance test of design §2.2, run on the
    /// ANTI-HERMITIAN sector with the REAL production kernel — the exchange
    /// operator `K_anti[A] = Antisym(K₁[A]ᵀ)` of
    /// [`crate::magnetic::susceptibility`], on water.
    ///
    /// Three properties in one place, in the order design §8.2 needs them:
    ///
    /// 1. every kernel image is ANTISYMMETRIC (the sector closes — never
    ///    symmetrized, measured);
    /// 2. the operator `D + K̃` is SELF-ADJOINT in the signed-occupation
    ///    metric (what makes the CG converge to the right fixed point);
    /// 3. its curvature is positive on both probes (the reference is a
    ///    minimum in this sector too).
    #[test]
    fn the_antihermitian_sector_is_conformant_with_the_exchange_kernel() {
        use crate::magnetic::susceptibility::{antisymmetric_exchange_kernel, antisymmetry_defect};
        let molecule = water();
        let (_calc, _options, generated) = converged(&molecule);
        let propagator = restricted_propagator(&generated);
        let mut system = ResponseSystem::molecular_restricted(&propagator).expect("system");
        system.parity = OperatorParity::AntiHermitian;

        let potential = &generated.scc_potential;
        let charges = &generated.shell_charges;
        let mut worst_defect = 0.0_f64;
        let mut kernel = |dp: &Density<f64>| -> Result<Density<f64>> {
            let a = dp.single()?;
            // The INPUT is antisymmetric — `antisymmetric_exchange_kernel`
            // refuses anything else, which is the point of its guard.
            let image = antisymmetric_exchange_kernel(potential, charges, a)?
                .unwrap_or_else(|| Matrix::zeros(a.nrows(), a.ncols()));
            worst_defect = worst_defect.max(antisymmetry_defect(&image));
            Ok(Density::restricted(image))
        };

        let x =
            Amplitude::from_ov_matrices(&system, &[&synthetic_ov(&propagator, 5)]).expect("probe");
        let y =
            Amplitude::from_ov_matrices(&system, &[&synthetic_ov(&propagator, 11)]).expect("probe");
        let report = conformance(&system, &mut kernel, &x, &y).expect("conformance");
        println!(
            "anti-Hermitian conformance: <X,AY> = {:.6e}, <AX,Y> = {:.6e}, rel asymmetry {:.3e}, \
             curvatures {:.6e} / {:.6e}, worst kernel antisymmetry defect {:.3e}",
            report.x_ay,
            report.ax_y,
            report.relative_asymmetry,
            report.curvature_x,
            report.curvature_y,
            worst_defect
        );
        // Threshold: 1e-10 relative. The two contractions run over the same
        // products in a different order, so f64 rounding is the only expected
        // difference; a wrong sector (a symmetric image leaking in) is O(1).
        assert!(
            report.relative_asymmetry <= 1.0e-10,
            "anti-Hermitian operator is not self-adjoint in the metric: {report:?}"
        );
        // Threshold: 1e-12 absolute (design §8.2's antisymmetry gate, applied
        // to the PROJECTED operator that actually acts).
        assert!(
            worst_defect <= 1.0e-12,
            "the anti-Hermitian kernel image is not antisymmetric: {worst_defect:e}"
        );
        assert!(
            report.curvature_x > 0.0 && report.curvature_y > 0.0,
            "the anti-Hermitian sector must be positive definite at a minimum: {report:?}"
        );
    }

    /// A direct [`solve`] on the ANTI-HERMITIAN sector: it converges, and the
    /// solution actually solves its own equation (residual measured against a
    /// fresh [`operator_apply`], not against the loop's own bookkeeping).
    ///
    /// The right-hand side is a synthetic amplitude rather than a magnetic
    /// one, so this test pins the SOLVER and not the §8.1 conventions;
    /// `magnetic::susceptibility` gates the physics.
    #[test]
    fn the_antihermitian_sector_solves_its_own_equation() {
        use crate::magnetic::susceptibility::antisymmetric_exchange_kernel;
        let molecule = water();
        let (_calc, _options, generated) = converged(&molecule);
        let propagator = restricted_propagator(&generated);
        let mut system = ResponseSystem::molecular_restricted(&propagator).expect("system");
        system.parity = OperatorParity::AntiHermitian;
        let potential = &generated.scc_potential;
        let charges = &generated.shell_charges;
        let mut kernel = |dp: &Density<f64>| -> Result<Density<f64>> {
            let a = dp.single()?;
            let image = antisymmetric_exchange_kernel(potential, charges, a)?
                .unwrap_or_else(|| Matrix::zeros(a.nrows(), a.ncols()));
            Ok(Density::restricted(image))
        };
        let rhs =
            Amplitude::from_ov_matrices(&system, &[&synthetic_ov(&propagator, 7)]).expect("rhs");
        let config = ResponseSolverConfig::default();
        let solution = solve(&system, &mut kernel, &rhs, "B(synthetic)", &config)
            .expect("the anti-Hermitian sector solves");
        assert!(
            solution.converged,
            "anti-Hermitian solve did not converge: residual {:.3e}",
            solution.residual
        );
        assert!(solution.warnings.is_empty(), "{:?}", solution.warnings);

        // Independent residual: |A u − b|_g / |b|_g.
        let image = operator_apply(&system, &mut kernel, &solution.amplitudes).expect("A u");
        let mut residual = image.clone();
        residual.add_scaled_assign(&rhs, -1.0).expect("A u − b");
        let metric = system.metric();
        let relative = metric.inner(&residual, &residual).expect("norm").sqrt()
            / metric.inner(&rhs, &rhs).expect("norm").sqrt();
        println!(
            "anti-Hermitian solve: {} iteration(s), loop residual {:.3e}, independent residual \
             {:.3e}",
            solution.iterations, solution.residual, relative
        );
        // Threshold: the solver's own accept_residual (1e-6). The loop
        // reports 1e-10-level residuals; this bound only guards a solution
        // that does not solve the equation it was asked about.
        assert!(
            relative <= config.accept_residual,
            "the returned amplitudes do not satisfy their own equation: {relative:e}"
        );

        // REAL LINEARITY: scaling the RHS scales the solution.
        let mut scaled_rhs = rhs.clone();
        scaled_rhs.add_scaled_assign(&rhs, 1.0).expect("2b");
        let doubled = solve(&system, &mut kernel, &scaled_rhs, "B(2x)", &config).expect("solve");
        let mut difference = doubled.amplitudes.clone();
        difference
            .add_scaled_assign(&solution.amplitudes, -2.0)
            .expect("u(2b) − 2u(b)");
        let scale = metric
            .inner(&solution.amplitudes, &solution.amplitudes)
            .expect("norm")
            .sqrt()
            .max(1.0e-300);
        let linearity = metric.inner(&difference, &difference).expect("norm").sqrt() / scale;
        println!("anti-Hermitian linearity |u(2b) − 2u(b)| / |u(b)| = {linearity:.3e}");
        // Threshold: 1e-8 relative. Two CG runs stop at slightly different
        // iterates, so this is the convergence tolerance and not machine
        // epsilon; a nonlinear operator would be O(1).
        assert!(
            linearity <= 1.0e-8,
            "the anti-Hermitian operator is not linear: {linearity:e}"
        );
    }
}

/// metallic DFPT (theory §17): the occupation response, the Fermi-level shift and
/// the regularised occupation ratio.
///
/// Every gate here reports its worst measured value, and every one of them is
/// non-vacuous by construction: the fixtures are built so that the quantity
/// under test is NOT already zero for a trivial reason, and that is asserted
/// before the identity is.
#[cfg(test)]
mod metallic {
    use super::*;
    use crate::matrix::Matrix;

    /// eV in Hartree — the user's smearing window (0.05–0.1 eV) in the crate's
    /// units.
    const EV: f64 = 0.036_749_322_175_655_2;

    fn block(eps: Vec<f64>, f: Vec<f64>, f_max: f64) -> Result<BandBlock<f64>> {
        let n = eps.len();
        let mut c = Matrix::zeros(n, n);
        for i in 0..n {
            for j in 0..n {
                c[(i, j)] = if i == j {
                    1.0
                } else {
                    0.05 * (i + 2 * j) as f64
                };
            }
        }
        BandBlock::new(c, eps, f, f_max)
    }

    fn smeared_block(eps: Vec<f64>, smearing: FermiDiracSmearing) -> Result<BandBlock<f64>> {
        let n = eps.len();
        let mut c = Matrix::zeros(n, n);
        for i in 0..n {
            for j in 0..n {
                c[(i, j)] = if i == j {
                    1.0
                } else {
                    0.05 * (i + 2 * j) as f64
                };
            }
        }
        let f: Vec<f64> = eps.iter().map(|&e| smearing.occupation(e)).collect();
        BandBlock::smeared(c, eps, f, smearing)
    }

    fn gamma_system(block: BandBlock<f64>) -> ResponseSystem<f64> {
        ResponseSystem::new(
            vec![vec![KPair::gamma(block)]],
            SpinLayout::Restricted,
            KCoupling::Molecular,
            OperatorParity::Hermitian,
            SolverPolicy::default(),
        )
        .unwrap()
    }

    /// The naive difference quotient — the thing (17.19) exists to replace.
    fn naive_ratio(smearing: &FermiDiracSmearing, eps_left: f64, eps_right: f64) -> f64 {
        (smearing.occupation(eps_right) - smearing.occupation(eps_left)) / (eps_left - eps_right)
    }

    // -----------------------------------------------------------------------
    // Gate 7 (near-degeneracy) at the primitive level: theory §17.9
    // -----------------------------------------------------------------------

    /// `Θ` is smooth through the degeneracy, agrees with the naive quotient
    /// where the naive quotient is trustworthy, respects the bound (17.11),
    /// and reduces EXACTLY to `−∂f/∂ε` at `Δ = 0`.
    ///
    /// Non-vacuity: the same sweep measures how badly the naive quotient
    /// degrades, and asserts it really does degrade — otherwise the stable
    /// form would be solving a problem that does not exist.
    #[test]
    fn the_regularised_ratio_is_smooth_bounded_and_beats_the_naive_quotient() {
        let kt = 0.01;
        let smearing = FermiDiracSmearing::new(kt, -0.2, 2.0).unwrap();
        let bound = smearing.ratio_bound();
        assert!((bound - 2.0 / (4.0 * kt)).abs() < 1.0e-15);

        // (a) exact degenerate limit.
        for step in -40..=40 {
            let eps = -0.2 + 0.01 * step as f64;
            let diagonal = smearing.diagonal_ratio(eps);
            let ratio =
                smearing.ratio(eps, smearing.occupation(eps), eps, smearing.occupation(eps));
            assert_eq!(
                ratio.to_bits(),
                diagonal.to_bits(),
                "Θ at Δ = 0 must BE −∂f/∂ε bitwise, got {ratio} vs {diagonal} at ε = {eps}"
            );
        }

        // (b) continuity across the RATIO_EXPM1_BRANCH crossover and the bound.
        let mut worst_jump = 0.0f64;
        let mut worst_bound_use = 0.0f64;
        let mut min_ratio = f64::INFINITY;
        // The sweep runs |y_n| out to 30, i.e. deep into the OCCUPIED tail
        // where σ = 1 − 1e-13. That is where both the `1 − σ` subtraction and
        // the plain difference quotient lose their digits, and it is why the
        // sweep is not confined to a few kT around μ.
        for step in -60..=60 {
            let eps_right = -0.2 + 0.005 * step as f64;
            // Just inside and just outside |Δ| = 1, where the branch switches.
            let inside = eps_right + kt * (RATIO_EXPM1_BRANCH - 1.0e-12);
            let outside = eps_right + kt * (RATIO_EXPM1_BRANCH + 1.0e-12);
            let a = smearing.ratio(
                inside,
                smearing.occupation(inside),
                eps_right,
                smearing.occupation(eps_right),
            );
            let b = smearing.ratio(
                outside,
                smearing.occupation(outside),
                eps_right,
                smearing.occupation(eps_right),
            );
            assert!(
                a > 0.0 && b > 0.0,
                "Θ must be strictly positive, got {a} / {b}"
            );
            worst_jump = worst_jump.max((a - b).abs() / a.abs().max(b.abs()));
            // The bound is measured near μ, where Θ actually approaches it.
            let near = smearing.ratio(
                eps_right,
                smearing.occupation(eps_right),
                eps_right,
                smearing.occupation(eps_right),
            );
            worst_bound_use = worst_bound_use.max(near / bound);
            min_ratio = min_ratio.min(a);
        }
        assert!(
            worst_jump <= 1.0e-12,
            "the expm1/quotient crossover of (17.19) must be continuous at round-off; \
             worst relative jump {worst_jump:.3e}"
        );
        assert!(
            worst_bound_use <= 1.0,
            "Θ must respect f_max/(4kT); worst Θ/bound = {worst_bound_use:.6}"
        );
        assert!(
            worst_bound_use > 0.5,
            "NON-VACUITY: the sweep must actually approach the bound, got {worst_bound_use:.3}"
        );
        assert!(
            min_ratio > 0.0,
            "Θ must never vanish inside the smearing window"
        );

        // (c) the naive quotient really is unusable near degeneracy.
        let eps = -0.2;
        let mut worst_naive_error = 0.0f64;
        for exponent in 6..=16 {
            let delta = 10f64.powi(-exponent);
            let stable = smearing.ratio(
                eps + delta,
                smearing.occupation(eps + delta),
                eps,
                smearing.occupation(eps),
            );
            let naive = naive_ratio(&smearing, eps + delta, eps);
            let relative = (naive - stable).abs() / stable.abs();
            worst_naive_error = worst_naive_error.max(relative);
            assert!(
                (stable - smearing.diagonal_ratio(eps)).abs() / smearing.diagonal_ratio(eps)
                    <= 1.0e-6,
                "the stable Θ must approach −∂f/∂ε as Δε → 0; at Δε = {delta:.0e} it is {stable}"
            );
        }
        // (d) and in the DEEP OCCUPIED TAIL, where both occupations are within
        // 1e-13 of f_max and the quotient cancels against f_max itself — the
        // regime that falsified the original |Δ| = 1 branch threshold. `Δ` is
        // O(1) here, so no amount of raising that threshold would have helped.
        let mut worst_tail_error = 0.0f64;
        for tail in [20.0f64, 25.0, 30.0, 34.0] {
            let eps_right = -0.2 - tail * kt;
            let eps_left = eps_right + kt;
            let stable = smearing.ratio(
                eps_left,
                smearing.occupation(eps_left),
                eps_right,
                smearing.occupation(eps_right),
            );
            let naive = naive_ratio(&smearing, eps_left, eps_right);
            worst_tail_error = worst_tail_error.max((naive - stable).abs() / stable.abs());
        }
        assert!(
            worst_naive_error.max(worst_tail_error) > 1.0e-4,
            "NON-VACUITY: the naive quotient must visibly lose precision, worst relative error \
             {worst_naive_error:.3e} near degeneracy and {worst_tail_error:.3e} in the deep tail \
             — if it does not, (17.19) is solving a problem that does not exist"
        );
        println!(
            "metallic DFPT gate 7: Θ_max/bound = {worst_bound_use:.4}, crossover jump = {worst_jump:.3e}; \
             naive-quotient worst relative error = {worst_naive_error:.3e} near degeneracy and \
             {worst_tail_error:.3e} in the deep occupied tail (stable form: round-off)"
        );
    }

    // -----------------------------------------------------------------------
    // Gate 1 (gapped continuity) as a STRUCTURAL identity: theory §17.8
    // -----------------------------------------------------------------------

    /// A gapped spectrum whose every band sits more than `37 kT` from `μ` has
    /// occupations that are bitwise `{0, f_max}`, index lists identical to the
    /// integer constructor's, and metric weights identical bit for bit — so
    /// the metallic path IS the integer path there, not merely close to it.
    #[test]
    fn a_gapped_state_at_physical_smearing_is_bitwise_the_integer_state() {
        // 0.05 eV smearing, the user's window; gap 8 eV > 74 kT = 3.7 eV.
        let kt = 0.05 * EV;
        let gap = 8.0 * EV;
        let mu = 0.0;
        let eps = vec![-1.0, -0.5, -gap / 2.0, gap / 2.0, 0.6, 1.2];
        let smearing = FermiDiracSmearing::new(kt, mu, 2.0).unwrap();
        assert!(
            gap / 2.0 > 37.0 * kt,
            "NON-VACUITY: the fixture must be in the underflow regime of §17.8"
        );

        let smeared = smeared_block(eps.clone(), smearing).unwrap();
        let integer = block(eps.clone(), vec![2.0, 2.0, 2.0, 0.0, 0.0, 0.0], 2.0).unwrap();

        // The two sides of μ round DIFFERENTLY (theory §17.8, corrected
        //): the occupied side reaches f_max bitwise, the empty side
        // only decays. Both facts are asserted, and the empty-side residue is
        // reported rather than hidden.
        let mut worst_empty = 0.0f64;
        for band in 0..eps.len() {
            if integer.occupations()[band] == 2.0 {
                assert_eq!(
                    smeared.occupations()[band].to_bits(),
                    2.0f64.to_bits(),
                    "band {band} is below μ by more than 37 kT, so f must be f_max BITWISE, \
                     got {}",
                    smeared.occupations()[band]
                );
            } else {
                worst_empty = worst_empty.max(smeared.occupations()[band]);
            }
        }
        assert!(
            worst_empty > 0.0,
            "NON-VACUITY: the empty side must NOT be exactly zero — that is the asymmetry \
             §17.8 records, and a zero here would mean the weighted filling grew a cutoff"
        );
        assert!(
            worst_empty <= 2.0 * OCCUPATION_RESOLUTION,
            "the empty-side occupation {worst_empty:.3e} must be below f_max·ε_mach/4 = {:.3e}",
            2.0 * OCCUPATION_RESOLUTION
        );

        // The INDEX LAYOUT is nevertheless bitwise the integer one, which is
        // what `OCCUPATION_RESOLUTION` buys, and there are no diagonal
        // unknowns at all — so δf is identically zero by construction.
        assert_eq!(smeared.occupied(), integer.occupied());
        assert_eq!(smeared.virtuals(), integer.virtuals());
        assert!(
            smeared.partial().is_empty(),
            "a gapped state above the §17.8 threshold must have NO partially occupied bands, \
             got {:?}",
            smeared.partial()
        );

        // The metric weights and the pair ratios are the integer ones, bitwise.
        let smeared_pair = KPair::gamma(smeared);
        let integer_pair = KPair::gamma(integer);
        let mut worst_ratio = 0.0f64;
        for &n in smeared_pair.right.occupied() {
            for &m in smeared_pair.left.virtuals() {
                let a = SignedOccupationMetric::<f64>::resonant_weight(&smeared_pair, m, n);
                let b = SignedOccupationMetric::<f64>::resonant_weight(&integer_pair, m, n);
                assert_eq!(a.to_bits(), b.to_bits(), "g at (m {m}, n {n}): {a} vs {b}");
                worst_ratio = worst_ratio.max(smearing.ratio(
                    smeared_pair.left.energies()[m],
                    smeared_pair.left.occupations()[m],
                    smeared_pair.right.energies()[n],
                    smeared_pair.right.occupations()[n],
                ));
            }
        }
        println!(
            "metallic DFPT gate 1: kT = {kt:.6} Eh ({:.3} eV), gap = {:.3} eV = {:.1} kT (threshold 74.9 kT); \
             index layout and metric weights g BITWISE identical to the integer path, partial set \
             empty; empty-side occupation residue {worst_empty:.3e} (f_max·ε_mach/4 = {:.3e}); \
             worst pair Θ = {worst_ratio:.4} Eh⁻¹ (bound {:.4})",
            kt / EV,
            gap / EV,
            gap / kt,
            2.0 * OCCUPATION_RESOLUTION,
            smearing.ratio_bound()
        );
    }

    /// Below the underflow threshold the identity degrades CONTINUOUSLY, and
    /// the measured occupation defect matches the `e^{−G/2kT}` bound of §17.8.
    #[test]
    fn below_the_underflow_threshold_the_gapped_defect_matches_the_exponential_bound() {
        let kt = 0.1 * EV;
        let mu = 0.0;
        let mut previous = f64::INFINITY;
        // Gaps chosen INSIDE the 74.9 kT threshold of §17.8, so the defect is
        // a real number rather than an underflow — that is what makes this a
        // continuity gate and not a repeat of the bit-identity one.
        for gap_ev in [2.0f64, 3.0, 4.0, 5.0] {
            let gap = gap_ev * EV;
            let smearing = FermiDiracSmearing::new(kt, mu, 2.0).unwrap();
            // Measured on the EMPTY side, where the occupation IS the defect.
            // The occupied side would need `f_max − f`, a subtraction of two
            // numbers of size `f_max` whose own round-off (`2 ε_mach ≈ 4e-16`)
            // is a 1e-7 RELATIVE perturbation of a 4e-9 defect — which is what
            // made this assertion fail at gap 4 eV before it moved side.
            let defect = smearing.occupation(gap / 2.0);
            let bound = 2.0 * (-gap / (2.0 * kt)).exp();
            assert!(
                defect <= bound * (1.0 + 1.0e-9),
                "gap {gap_ev} eV: occupation defect {defect:.3e} exceeds the e^(−G/2kT) bound \
                 {bound:.3e}"
            );
            assert!(
                defect <= previous,
                "the defect must decrease monotonically with the gap"
            );
            previous = defect;
            println!(
                "metallic DFPT gate 1 (continuity): gap {gap_ev:>4} eV = {:>5.1} kT → occupation defect \
                 {defect:.3e}, bound {bound:.3e}",
                gap / kt
            );
        }
        assert!(
            previous > 0.0,
            "NON-VACUITY: the smallest defect must still be a real number, not an underflow"
        );
    }

    // -----------------------------------------------------------------------
    // Gate 3: the δN = 0 constraint, δμ, and δf = 0 at q ≠ 0
    // -----------------------------------------------------------------------

    /// A half-filled band at `q = 0`: `δμ` is determined by (17.7),
    /// `Σ w δf = 0` is MEASURED, and `δf` is not trivially zero.
    #[test]
    fn the_occupation_response_conserves_the_electron_count_and_shifts_the_level() {
        let kt = 0.01;
        // Four bands straddling μ: two deep, two on the Fermi surface.
        let eps = vec![-0.40, -0.02, 0.005, 0.30];
        // μ chosen so that the two middle bands are genuinely partial.
        let smearing = FermiDiracSmearing::new(kt, -0.005, 2.0).unwrap();
        let band = smeared_block(eps.clone(), smearing).unwrap();
        let partial: Vec<f64> = band
            .occupations()
            .iter()
            .copied()
            .filter(|&f| f > 1.0e-6 && f < 2.0 - 1.0e-6)
            .collect();
        assert!(
            partial.len() >= 2,
            "NON-VACUITY: the fixture must have genuinely partial occupations, got {:?}",
            band.occupations()
        );
        let system = gamma_system(band);

        // A δε that is NOT uniform, so δμ is neither 0 nor the trivial mean.
        let delta_eps = vec![vec![vec![0.001, -0.004, 0.006, 0.002]]];
        let response = occupation_response(&system, &delta_eps, 1.0e-12).unwrap();

        assert!(
            response.fermi_dos > 1.0,
            "NON-VACUITY: D_F = {:.3e} Eh⁻¹ is too small for this to be a metallic fixture",
            response.fermi_dos
        );
        assert!(
            response.max_delta_f > 1.0e-3,
            "NON-VACUITY: max |δf| = {:.3e} — the occupation response must not be trivially zero",
            response.max_delta_f
        );
        assert!(
            response.delta_mu.abs() > 1.0e-6,
            "NON-VACUITY: δμ = {:.3e} Eh must be nonzero for a non-uniform δε",
            response.delta_mu
        );
        let scale = response.max_delta_f.max(1.0e-30);
        assert!(
            response.electron_defect.abs() <= 1.0e-14 * scale.max(1.0),
            "gate 3: Σ w δf = {:.3e} (max |δf| = {:.3e}) — the δN = 0 constraint must hold to \
             round-off",
            response.electron_defect,
            response.max_delta_f
        );

        // (17.7) re-derived independently from (17.8): δμ is the Θ-weighted
        // mean of δε.
        let mut numerator = 0.0;
        let mut denominator = 0.0;
        for (band_index, &value) in delta_eps[0][0].iter().enumerate() {
            let theta = smearing.diagonal_ratio(eps[band_index]);
            numerator += theta * value;
            denominator += theta;
        }
        let expected = numerator / denominator;
        assert!(
            (response.delta_mu - expected).abs() <= 1.0e-15 * expected.abs().max(1.0),
            "δμ = {} must be the Θ-weighted mean {expected} of δε",
            response.delta_mu
        );
        println!(
            "metallic DFPT gate 3: D_F = {:.4} Eh⁻¹, δμ = {:.6e} Eh, max |δf| = {:.4e}, Σ w δf = {:.3e}",
            response.fermi_dos, response.delta_mu, response.max_delta_f, response.electron_defect
        );
    }

    /// Integer filling and a gapped smeared state both give an identically
    /// zero occupation response — gates 1 and 2 at the primitive level.
    #[test]
    fn the_occupation_response_vanishes_on_the_integer_and_gapped_paths() {
        let eps = vec![-1.0, -0.5, 0.5, 1.0];
        let delta_eps = vec![vec![vec![0.01, -0.02, 0.03, -0.04]]];

        let integer = gamma_system(block(eps.clone(), vec![2.0, 2.0, 0.0, 0.0], 2.0).unwrap());
        let response = occupation_response(&integer, &delta_eps, 1.0e-12).unwrap();
        assert_eq!(response.delta_mu, 0.0);
        assert_eq!(response.fermi_dos, 0.0);
        assert_eq!(response.max_delta_f, 0.0);
        assert!(response.delta_f[0][0].iter().all(|&v| v == 0.0));

        let kt = 0.05 * EV;
        let smearing = FermiDiracSmearing::new(kt, 0.0, 2.0).unwrap();
        let gapped = gamma_system(smeared_block(eps, smearing).unwrap());
        let response = occupation_response(&gapped, &delta_eps, 1.0e-12).unwrap();
        assert_eq!(
            response.delta_mu, 0.0,
            "a gapped state has no states at the Fermi level, so δμ has no multiplier"
        );
        assert_eq!(
            response.max_delta_f, 0.0,
            "δf must be identically zero, not merely small"
        );
        println!(
            "metallic DFPT gates 1/2: integer and gapped (kT = {:.3} eV, gap = {:.2} eV) responses are \
             identically zero; D_F = {:.3e} Eh⁻¹",
            kt / EV,
            1.0 / EV,
            response.fermi_dos
        );
    }

    /// Theory (17.6): at `q ≠ 0` the diagonal must vanish, and a
    /// non-vanishing one is refused by name rather than silently used.
    #[test]
    fn a_finite_q_diagonal_is_measured_and_refused() {
        let kt = 0.01;
        let smearing = FermiDiracSmearing::new(kt, -0.005, 2.0).unwrap();
        let left = smeared_block(vec![-0.40, -0.02, 0.005, 0.30], smearing).unwrap();
        let right = smeared_block(vec![-0.39, -0.01, 0.007, 0.31], smearing).unwrap();
        let system = ResponseSystem::new(
            vec![vec![KPair {
                left,
                right,
                weight: 1.0,
            }]],
            SpinLayout::Restricted,
            KCoupling::Bloch { q: [0.5, 0.0, 0.0] },
            OperatorParity::Hermitian,
            SolverPolicy::default(),
        )
        .unwrap();
        assert!(system.stores_antiresonant());

        // A vanishing diagonal passes and yields the trivial response.
        let zero = vec![vec![vec![0.0, 0.0, 0.0, 0.0]]];
        let response = occupation_response(&system, &zero, 1.0e-12).unwrap();
        assert_eq!(response.delta_mu, 0.0);
        assert_eq!(response.max_delta_f, 0.0);
        assert_eq!(response.finite_q_defect, Some(0.0));

        // A non-vanishing one is refused, with the measured number in the text.
        let bad = vec![vec![vec![0.0, 3.0e-4, 0.0, 0.0]]];
        let error = occupation_response(&system, &bad, 1.0e-12).expect_err("must refuse");
        let message = error.to_string();
        assert!(message.contains("3.000e-4"), "{message}");
        assert!(message.contains("(17.6)"), "{message}");
        println!(
            "metallic DFPT gate 3 (q ≠ 0): δμ = 0 and δf = 0 asserted; a 3.0e-4 Eh diagonal is refused"
        );
    }

    // -----------------------------------------------------------------------
    // Gate 7 at system level: the screen the refusal is replaced by
    // -----------------------------------------------------------------------

    /// The pair that trips `min_denominator` on the integer path is finite and
    /// bounded on the smeared one — reported side by side, which is gate 7.
    #[test]
    fn the_metallic_screen_replaces_the_denominator_refusal_where_it_used_to_fire() {
        let eps = vec![-0.30, -0.0002, 0.0002, 0.30];
        let floor = ResponseSolverConfig::DEFAULT.min_denominator;
        let gap = eps[2] - eps[1];
        assert!(
            gap < floor,
            "NON-VACUITY: the fixture's smallest denominator ({gap:.1e} Eh) must be below the \
             {floor:.0e} Eh floor, or the integer path would not refuse"
        );

        // Integer path: refused, by name.
        let integer = gamma_system(block(eps.clone(), vec![2.0, 2.0, 0.0, 0.0], 2.0).unwrap());
        let error = screen_denominators(&integer, floor).expect_err("integer path must refuse");
        assert!(error.to_string().contains("degeneracy screen"), "{error}");

        // Smeared path: accepted, with a finite Θ that respects the bound.
        let kt = 0.01;
        let smearing = FermiDiracSmearing::new(kt, 0.0, 2.0).unwrap();
        let smeared = gamma_system(smeared_block(eps, smearing).unwrap());
        let screen = screen_denominators(&smeared, floor)
            .expect("the smeared path must NOT refuse a small denominator")
            .expect("a pair exists");
        let metallic = metallic_screen(&smeared).unwrap().expect("a pair exists");
        assert!(
            metallic.max_ratio.is_finite() && metallic.max_ratio <= metallic.ratio_bound,
            "Θ_max = {:.6e} must be finite and within the bound {:.6e}",
            metallic.max_ratio,
            metallic.ratio_bound
        );
        assert!(
            metallic.ratio_at_min_gap.is_finite(),
            "Θ at the smallest denominator must be finite, got {}",
            metallic.ratio_at_min_gap
        );
        assert!(
            metallic.fermi_dos > 0.0 && metallic.partial_bands >= 2,
            "NON-VACUITY: the smeared fixture must actually have partial bands, got D_F = {:.3e} \
             over {} bands",
            metallic.fermi_dos,
            metallic.partial_bands
        );
        println!(
            "metallic DFPT gate 7: min |Δε| = {:.3e} Eh (integer path REFUSES below {:.0e}); metallic path \
             gives Θ there = {:.4} Eh⁻¹, Θ_max = {:.4}, bound f_max/4kT = {:.4}, D_F = {:.4} Eh⁻¹ \
             over {} partial bands",
            screen.gap,
            floor,
            metallic.ratio_at_min_gap,
            metallic.max_ratio,
            metallic.ratio_bound,
            metallic.fermi_dos,
            metallic.partial_bands
        );
    }

    // -----------------------------------------------------------------------
    // The refusals that stay refusals
    // -----------------------------------------------------------------------

    /// Occupations from a DIFFERENT Fermi level are refused with the worst
    /// deviation named — never silently refilled (theory §17.9).
    #[test]
    fn smeared_occupations_from_another_fermi_level_are_refused() {
        let eps = vec![-0.40, -0.02, 0.005, 0.30];
        let smearing = FermiDiracSmearing::new(0.01, -0.005, 2.0).unwrap();
        let other = FermiDiracSmearing::new(0.01, 0.05, 2.0).unwrap();
        let f: Vec<f64> = eps.iter().map(|&e| other.occupation(e)).collect();
        let mut c = Matrix::zeros(4, 4);
        for i in 0..4 {
            c[(i, i)] = 1.0;
        }
        let error = BandBlock::<f64>::smeared(c, eps, f, smearing).expect_err("must refuse");
        let message = error.to_string();
        assert!(message.contains("worst deviation"), "{message}");
        assert!(message.contains("different Fermi level"), "{message}");
    }

    /// The ONE change metallic DFPT makes inside the integer path's arithmetic — the
    /// metric, the density image and the screen now ask for the block's OWNED
    /// weight instead of the raw `g` — returns the SAME BITS on every pair of
    /// an integer-filled system.
    ///
    /// This is the claim the strict bit-parity snapshot gate would otherwise
    /// have to certify indirectly, asserted here on the exact function that
    /// changed, over both the resonant and the antiresonant block, at `q = 0`
    /// and at `q ≠ 0`, restricted and per-spin `f_max`.
    #[test]
    fn the_owned_block_weights_are_bitwise_the_raw_metric_weight_at_integer_filling() {
        let mut pairs = 0usize;
        for f_max in [2.0f64, 1.0] {
            let left = block(
                vec![-1.0, -0.4, 0.3, 0.9],
                vec![f_max, f_max, 0.0, 0.0],
                f_max,
            )
            .unwrap();
            let right = block(
                vec![-1.1, -0.5, 0.2, 0.8],
                vec![f_max, f_max, 0.0, 0.0],
                f_max,
            )
            .unwrap();
            for pair in [
                KPair::gamma(left.clone()),
                KPair {
                    left,
                    right,
                    weight: 0.25,
                },
            ] {
                for &n in pair.right.occupied() {
                    for &m in pair.left.virtuals() {
                        let raw = SignedOccupationMetric::<f64>::weight(&pair, m, n);
                        let owned = SignedOccupationMetric::<f64>::resonant_weight(&pair, m, n);
                        assert_eq!(raw.to_bits(), owned.to_bits(), "resonant (m {m}, n {n})");
                        assert_eq!(raw, f_max, "the resonant block's g must be +f_max here");
                        pairs += 1;
                    }
                }
                for &n in pair.right.virtuals() {
                    for &m in pair.left.occupied() {
                        let raw = SignedOccupationMetric::<f64>::weight(&pair, m, n);
                        let owned = SignedOccupationMetric::<f64>::antiresonant_weight(&pair, m, n);
                        assert_eq!(
                            raw.to_bits(),
                            owned.to_bits(),
                            "antiresonant (m {m}, n {n})"
                        );
                        assert_eq!(
                            raw, -f_max,
                            "the antiresonant block's g must be −f_max here"
                        );
                        pairs += 1;
                    }
                }
                // The integer path has no partial bands, hence no diagonal
                // unknown and no self-pair to mask.
                assert!(pair.left.partial().is_empty());
                assert!(pair.right.partial().is_empty());
            }
        }
        assert!(
            pairs >= 32,
            "NON-VACUITY: expected to compare many pairs, compared {pairs}"
        );
        println!(
            "metallic DFPT: owned block weights bitwise identical to the raw metric weight on {pairs} \
             integer-filled band pairs (both blocks, both f_max, q = 0 and q ≠ 0)"
        );
    }

    /// `BandBlock::new` still refuses a fractional occupation: Metallic DFPT added a
    /// second constructor, it did not loosen the first.
    #[test]
    fn the_integer_constructor_still_refuses_fractional_occupations() {
        let error = block(vec![-1.0, 0.0], vec![1.3, 0.0], 2.0).expect_err("must refuse");
        assert!(
            error.to_string().contains("fractional occupation"),
            "{error}"
        );
    }

    /// A mixed system (some blocks smeared, some integer) has no single
    /// reference state and is refused rather than silently treated as one.
    #[test]
    fn a_mixed_smeared_and_integer_system_is_refused() {
        let eps = vec![-0.40, -0.02, 0.005, 0.30];
        let smearing = FermiDiracSmearing::new(0.01, -0.005, 2.0).unwrap();
        let system = ResponseSystem::new(
            vec![vec![KPair {
                left: smeared_block(eps.clone(), smearing).unwrap(),
                right: block(eps, vec![2.0, 2.0, 0.0, 0.0], 2.0).unwrap(),
                weight: 1.0,
            }]],
            SpinLayout::Restricted,
            KCoupling::Bloch { q: [0.5, 0.0, 0.0] },
            OperatorParity::Hermitian,
            SolverPolicy::default(),
        )
        .unwrap();
        let error = system.smearing().expect_err("must refuse");
        assert!(error.to_string().contains("mixed"), "{error}");
    }

    /// The open-shell metal is a typed deferral naming its stage — never a
    /// per-spin `μ` silently set to the restricted one.
    #[test]
    fn the_open_shell_metal_is_a_typed_deferral() {
        let eps = vec![-0.40, -0.02, 0.005, 0.30];
        let smearing = FermiDiracSmearing::new(0.01, -0.005, 1.0).unwrap();
        let alpha = smeared_block(eps.clone(), smearing).unwrap();
        let beta = smeared_block(eps, smearing).unwrap();
        let system = ResponseSystem::new(
            vec![vec![KPair::gamma(alpha)], vec![KPair::gamma(beta)]],
            SpinLayout::Unrestricted,
            KCoupling::Molecular,
            OperatorParity::Hermitian,
            SolverPolicy::default(),
        )
        .unwrap();
        let delta_eps = vec![
            vec![vec![0.001, -0.004, 0.006, 0.002]],
            vec![vec![0.001, -0.004, 0.006, 0.002]],
        ];
        let error = occupation_response(&system, &delta_eps, 1.0e-12).expect_err("must refuse");
        let GxtbError::NotImplemented { stage, .. } = &error else {
            panic!("expected a typed deferral, got {error}");
        };
        assert!(stage.starts_with("open-shell metallic DFPT"), "{stage}");
    }

    /// The Mermin entropy term of this module is exactly `f_max ×` the
    /// per-spin `scf::electronic_entropy` the SCF already uses, so `A` in the
    /// response and `A` in `EnergyBreakdown::free_energy` are one functional
    /// (theory §17.1).
    #[test]
    fn the_entropy_term_matches_the_scf_free_energy_convention() {
        let kt = 0.01;
        let smearing = FermiDiracSmearing::new(kt, -0.005, 2.0).unwrap();
        let eps = [-0.40, -0.02, 0.005, 0.30];
        let f: Vec<f64> = eps.iter().map(|&e| smearing.occupation(e)).collect();
        let ratios: Vec<f64> = f.iter().map(|&value| value / 2.0).collect();
        let mine: f64 = f.iter().map(|&value| smearing.entropy_term(value)).sum();
        let theirs = 2.0 * crate::scf::electronic_entropy(&ratios, kt);
        assert!(
            (mine - theirs).abs() <= 1.0e-15 * theirs.abs().max(1.0),
            "entropy term {mine} must equal the SCF's {theirs}"
        );
        assert!(
            mine < -1.0e-6,
            "NON-VACUITY: the entropy of a partially filled state must be strictly negative, \
             got {mine}"
        );
        println!("metallic DFPT: −T·S_el = {mine:.6e} Eh, matching 2 × scf::electronic_entropy");
    }
}
