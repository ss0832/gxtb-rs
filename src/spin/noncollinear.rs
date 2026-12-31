// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Non-collinear spin, spin spirals and magnons (design §9.3, theory §15;
//! plan noncollinear g-xTB with the molecular noncollinear SCF → the rotating-frame spin spiral).
//!
//! # The object
//!
//! A Hermitian 2×2 spin-block density
//!
//! ```text
//!   P = [[P^αα, P^αβ], [P^βα, P^ββ]] ,   (P^αβ)† = P^βα ,
//! ```
//!
//! from which the charge density is `n = P^αα + P^ββ` (every charge term
//! unchanged) and the shell magnetization VECTOR is
//!
//! ```text
//!   m_z(s) = pop_s(P^αα − P^ββ) ,      m_x(s) + i m_y(s) = 2 pop_s(P^βα)
//! ```
//!
//! in the symmetric dual (theory §15.26; the transverse combination follows
//! from `Tr(σ_x A) = A^{αβ}+A^{βα}` and `Tr(σ_y A) = i(A^{αβ}−A^{βα})`).
//! [`SpinBlockDensity::shell_magnetization`] implements exactly this, and its
//! collinear limit is BIT-IDENTICAL to the existing UHF Mulliken route — the
//! gate that makes the whole structure trustworthy is designed for from the
//! start rather than hoped for later.
//!
//! # Trap (a): the exchange is ALREADY in `F^charge` (theory §15.2)
//!
//! design §9.3 writes the non-collinear Fock as
//!
//! ```text
//!   F^{στ} = δ_{στ} F^charge_{no-x}[n] + Σ_l (W m⃗)_l · σ⃗^{στ} popmap_l + K_x[P^{στ}]
//! ```
//!
//! and the subscript `no-x` is load-bearing. On the PRODUCTION route
//! `F^charge[n]` ALREADY CONTAINS `K[P_tot]`, so adding `K_x[P^{στ}]` on top
//! **double counts the exchange**. This is isomorphic to how the collinear UHF
//! route relieves it, with `−K[P_tot] + 2K[P^σ]`. The non-collinear path must
//! therefore either (i) strip the exchange out of `F^charge`, or (ii) add and
//! subtract in EXACTLY the same f64 operation order as UHF —
//! [`NoncollinearExchangeRoute`] makes the choice a value rather than an
//! accident. And route (ii) is not optional if the `q_s = 0` bit-identity gate
//! is to pass: satisfying that gate means sharing the f64 route, which means
//! the collinear branch must go through `finalize_ktrue`.
//!
//! # Trap (b): the rotating frame's overlap is 2×2-VALUED (theory §15.38)
//!
//! In the rotating frame of a spiral, `Ŝ(T)` is 2×2-valued and
//! `1_spin ⊗ S_AO` does NOT hold: the diagonal blocks fold at `k ∓ q_s/2`, so
//! the generalized-eigenproblem metric is `diag(S(k−q_s/2), S(k+q_s/2))`, not
//! a Kronecker identity. Writing `S ⊗ 1₂` there is the single easiest way to
//! produce a plausible, wrong magnon spectrum, and
//! [`RotatingFrameOverlap`] exists so that the assumption has to be stated.
//!
//! # The gate that makes this structure trustworthy
//!
//! `q_s = 0` must be BIT-IDENTICAL to the existing collinear UHF path
//! (design §9.3 gate (i)). Everything in this module is shaped around that:
//! the magnetization uses the production Mulliken routine per channel rather
//! than a re-derived contraction, and the exchange route is an explicit value.
//!
//! # What is computed here today, and what is refused
//!
//! Implemented and gated (measured numbers in the tests):
//!
//! | object | routine | gate |
//! |---|---|---|
//! | `m⃗_l`, `n` | [`SpinBlockDensity::shell_magnetization`] | `m_z` bit-identical to UHF; `m⃗ → R m⃗` to 3.331e-16 |
//! | `E_spin`, `F_spin^{στ}` | [`noncollinear_spin_energy_and_fock`] | BIT-identical to `spin_energy_and_fock` collinearly; SU(2) invariant to 2.082e-17 |
//! | `E_x^{NC}`, `K^{NC}[P^{στ}]` | [`noncollinear_exchange`] | `= 2(E_α+E_β)` to 2.0e-16 rel and `2K[P^σ]` to 2.776e-17; SU(2) invariant to 2.220e-16; covariant to 5.551e-17 |
//! | full `F^{στ}` (collinear) | [`noncollinear_spinor_focks`] | BIT-identical to `unrestricted_spin_g_focks` |
//! | full `F^{στ}` (NON-collinear) | [`noncollinear_energy_and_focks`] | SU(2) covariant to 3.331e-16, `E` invariant to 4.441e-16, Hermitian to 5.551e-17 WITHOUT symmetrizing |
//! | `∂E_x^{NC}/∂(G,κ,λ,ri)`, `resp^{NC}` | [`noncollinear_exchange`] | reduces to `2(resp_α+resp_β)` to 3.469e-18; SU(2) invariant to 4.441e-16 |
//! | the spinor SCF | [`run_noncollinear_scf`] | collinear limit BIT-IDENTICAL to `scf::run_unrestricted_scf_with_potential` (145 f64 words, 57 cycles); `E` SU(2) invariant to 3.553e-15 with `max abs(P^{αβ}) = 2.3485e-1` |
//! | the magnon operator `D + K̃`, `χ⁺⁻` | [`crate::spin::magnon`] | Goldstone `(D+K̃)[U_rot] = 0` to 3.477e-13 with both legs 3.2656e-1 |
//! | the `2n` Bloch pencil | `integrals::kscf::spinor_band_stack` | collinear bands = the union of the two spin channels to 2.220e-16 |
//!
//! # The blocker that WAS here, and how it was removed (task 1)
//!
//! The dynamic-`λ(q)` level-shift leg (`lambda_response_fock`) has a
//! coefficient that is the stage's `λ`-adjoint — a QUADRATIC form in the
//! density slot — and `kfock_unified_with_adjoint` exposed it only for one
//! REAL matrix at a time, so the spin-off-diagonal ring `B(P^{αβ}, P^{βα})`
//! had no route through the API and a spinor SCF would have run with one
//! exchange channel silently missing.
//!
//! The fix is NOT a loop over spins. `⟨D, kstage_λ[X]⟩_F` is BILINEAR in
//! `(D, X)`; production closes both slots on the same `P`, which is what makes
//! the adjoint quadratic. Splitting the form open
//! (`formula::fock::kfock_stage_kernel_adjoints`) and writing the
//! non-collinear energy as Frobenius pairings gives
//!
//! ```text
//!   tr( P^{στ} stage[P^{τσ}] )    = ⟨ (P^{στ})ᵀ , stage[P^{τσ}] ⟩_F
//!   tr( P^{στ} (stage[P^{στ}])† ) = ⟨ P^{στ} , stage[conj(P^{στ})] ⟩_F     (stage[Y]* = stage[Y*])
//!
//!   ⇒  ∂E_x^{NC}/∂λ = −⅛ Σ_{στ} Re[ B((P^{στ})ᵀ, P^{τσ}) + B(P^{στ}, conj(P^{στ})) ]
//! ```
//!
//! (the second line uses the same C-linearity of the stage — no conjugation
//! anywhere in it — that carries the covariance lemma 15.4), evaluated through
//! `Re B(D_r + iD_i, X_r + iX_i) = B(D_r, X_r) − B(D_i, X_i)`. The COLLINEAR
//! diagonal `B(finalize_ktrue(½P), P)` is reproduced BIT FOR BIT — 45 f64
//! words on the water cation, gate
//! `the_bilinear_stage_kernel_adjoint_reproduces_production_bit_for_bit` —
//! which is what licensed building the SCF on top of it.
//!
//! # What is still REFUSED, with the blocker verified
//!
//! The ROTATING-FRAME spiral (the rotating-frame spin spiral) only. It needs a complex
//! `P^{στ}(T)` with the 2×2-valued overlap `Ŝ(T) = S(T) ⊗ R(q_s·T)`, while the
//! current k-SCF takes `Re[e^{−ik·T}P(k)]` and symmetrizes the assembled
//! supercell density — design §12 (the primitive-cell Fock) is the prerequisite. See
//! [`spiral_energy`].
//!
//! The COMMENSURATE LAB-FRAME spiral (the commensurate lab-frame spin spiral) is COMPUTED by
//! [`lab_frame_spiral_energy`]: it runs on the Γ / BvK-supercell SCF,
//! [`run_noncollinear_scf`] has no periodicity guard, and the laboratory-frame
//! metric `S ⊗ 1₂` is the correct one for a lab-frame texture. The
//! moment-direction constraint that routine still lacks is reported as a
//! MEASUREMENT ([`SpiralEnergy::spiral_residual`]) rather than assumed away.
//!
//! # Honesty note
//!
//! See [`crate::spin`]. `J(q_s) = −(4/M²)[E(q_s)−E(0)]` and the frozen magnon
//! `ω(q_s) = (4/M)[E(q_s)−E(0)]` are INTERPRETATIONS of a mean-field
//! quadratic form as a Heisenberg model, `[experimental]` by construction —
//! the convention is stated in [`heisenberg_exchange`] rather than assumed.

use crate::error::{GxtbError, Result};
use crate::formula::fock::{
    KfockStageKernelAdjoints, kfock_stage, kfock_stage_density_adjoint, kfock_stage_kernel_adjoints,
};
use crate::integrals::{
    GeneratedSccPotential, GeneratedScfState, dynamic_ofx_lambda_response_potential,
};
use crate::matrix::Matrix;
use crate::periodic::complex::generalized_hermitian_eigen;
use crate::periodic::lattice::Lattice;
use crate::response::perturbation::{KCoupling, PerturbationSpin, Provenance};
use crate::scf::{
    ScfCycleInfo, ScfOptions, add_shell_population_potential_to_ao, add_shell_potential_to_ao,
    mulliken_shell_populations,
};
use faer::{Mat, c64};

mod bloch;
mod mixer;
mod second_order;

pub(crate) use second_order::{
    SecondOrderReference, density_blocks, operator_matrix, spatial_operator,
};
pub(crate) use bloch::BlochPencil;

/// A complex AO block, split into real and imaginary parts.
///
/// The crate's `Matrix` is `f64`, and the non-collinear off-diagonal spin
/// blocks are genuinely complex, so they travel as a pair. Keeping the split
/// explicit (rather than reaching for a complex matrix type) is what lets the
/// COLLINEAR limit be bit-identical: with `im` all zeros, every routine below
/// performs exactly the f64 operations the UHF path performs.
#[derive(Clone, Debug, PartialEq)]
pub struct ComplexBlock {
    /// Real part.
    pub re: Matrix,
    /// Imaginary part.
    pub im: Matrix,
}

impl ComplexBlock {
    /// A block with the given real part and a zero imaginary part.
    pub fn real(re: Matrix) -> Self {
        let im = Matrix::zeros(re.nrows(), re.ncols());
        Self { re, im }
    }

    /// A zero block of the given size.
    pub fn zeros(n: usize) -> Self {
        Self {
            re: Matrix::zeros(n, n),
            im: Matrix::zeros(n, n),
        }
    }

    /// Largest absolute value over both parts.
    pub fn max_abs(&self) -> f64 {
        self.re.max_abs().max(self.im.max_abs())
    }

    /// `½(X + Xᵀ)`: the plain AO transpose, NO conjugation — the projector
    /// `Π_s` of theory (32.4), applied to one spin block.
    pub fn transpose_symmetric_part(&self) -> Self {
        let symmetric = |m: &Matrix| -> Matrix {
            let (rows, cols) = (m.nrows(), m.ncols());
            let mut out = Matrix::zeros(rows, cols);
            for i in 0..rows {
                for j in 0..cols {
                    out[(i, j)] = 0.5 * (m[(i, j)] + m[(j, i)]);
                }
            }
            out
        };
        Self {
            re: symmetric(&self.re),
            im: symmetric(&self.im),
        }
    }
}

/// The 2×2 spin-block density `P = [[P^αα, P^αβ], [P^βα, P^ββ]]`.
///
/// Hermiticity of the whole object means each diagonal block is Hermitian and
/// `(P^αβ)† = P^βα`; [`SpinBlockDensity::hermiticity_residual`] measures it
/// rather than imposing it, because an imposed symmetry hides exactly the
/// bugs the `q_s = 0` gate is meant to catch.
#[derive(Clone, Debug, PartialEq)]
pub struct SpinBlockDensity {
    /// `P^αα`.
    pub aa: ComplexBlock,
    /// `P^αβ`.
    pub ab: ComplexBlock,
    /// `P^βα`.
    pub ba: ComplexBlock,
    /// `P^ββ`.
    pub bb: ComplexBlock,
}

impl SpinBlockDensity {
    /// The collinear embedding of a UHF density pair: the off-diagonal spin
    /// blocks are exactly zero.
    ///
    /// This is the `q_s = 0` entry point, and it is deliberately the ONLY
    /// constructor that takes real matrices — a non-collinear state must be
    /// assembled block by block, so nobody can produce one by accident.
    ///
    /// # Errors
    ///
    /// [`GxtbError::DimensionMismatch`] when the two channels differ in shape.
    pub fn from_collinear(alpha: &Matrix, beta: &Matrix) -> Result<Self> {
        if alpha.nrows() != beta.nrows() || alpha.ncols() != beta.ncols() {
            return Err(GxtbError::DimensionMismatch {
                context: "non-collinear density from a collinear pair".to_string(),
                expected: format!("{}x{}", alpha.nrows(), alpha.ncols()),
                actual: format!("{}x{}", beta.nrows(), beta.ncols()),
            });
        }
        let n = alpha.nrows();
        if alpha.ncols() != n {
            return Err(GxtbError::DimensionMismatch {
                context: "non-collinear density from a collinear pair".to_string(),
                expected: format!("square {n}x{n} spin blocks"),
                actual: format!("{}x{}", n, alpha.ncols()),
            });
        }
        let density = Self {
            aa: ComplexBlock::real(alpha.clone()),
            ab: ComplexBlock::zeros(n),
            ba: ComplexBlock::zeros(n),
            bb: ComplexBlock::real(beta.clone()),
        };
        density.validate_shapes()?;
        Ok(density)
    }

    /// AO dimension.
    pub fn nao(&self) -> usize {
        self.aa.re.nrows()
    }

    /// Every block square and of the same dimension as `aa`.
    ///
    /// Every field is `pub`, so a value can be built mis-shaped, and
    /// [`crate::matrix::Matrix`]'s indexing is unchecked: without this,
    /// [`Self::hermiticity_residual`] would either panic or read a wrong
    /// element in the module's own "measure, don't impose" gate (audit
    ///, H7).
    pub fn validate_shapes(&self) -> Result<()> {
        let n = self.nao();
        for (name, block) in [
            ("aa", &self.aa),
            ("ab", &self.ab),
            ("ba", &self.ba),
            ("bb", &self.bb),
        ] {
            for (part, matrix) in [("re", &block.re), ("im", &block.im)] {
                if matrix.nrows() != n || matrix.ncols() != n {
                    return Err(GxtbError::DimensionMismatch {
                        context: format!("non-collinear density block {name}.{part}"),
                        expected: format!("{n}x{n}"),
                        actual: format!("{}x{}", matrix.nrows(), matrix.ncols()),
                    });
                }
            }
        }
        Ok(())
    }

    /// The charge density `n = P^αα + P^ββ` (theory §15: every charge term of
    /// the production Fock reads THIS and is otherwise unchanged).
    ///
    /// Only the real part is returned: the diagonal spin blocks are Hermitian,
    /// so their imaginary parts are antisymmetric and contribute nothing to
    /// any symmetric-dual population.
    pub fn charge_density(&self) -> Result<Matrix> {
        let mut n = self.aa.re.clone();
        n.add_assign(&self.bb.re)?;
        Ok(n)
    }

    /// `max` over the Hermiticity conditions
    /// `P^σσ = (P^σσ)†` and `P^αβ = (P^βα)†`.
    ///
    /// Returns `NaN` for blocks that are not conformable (see
    /// [`Self::validate_shapes`] for the reason): the crate's gates are
    /// written `assert!(x <= tol)`, which NaN fails loudly, whereas a panic
    /// inside a measurement or a silently wrong element would not be a
    /// measurement at all.
    pub fn hermiticity_residual(&self) -> f64 {
        if self.validate_shapes().is_err() {
            return f64::NAN;
        }
        let mut worst = 0.0_f64;
        let n = self.nao();
        for block in [&self.aa, &self.bb] {
            for r in 0..n {
                for c in 0..n {
                    worst = worst.max((block.re[(r, c)] - block.re[(c, r)]).abs());
                    worst = worst.max((block.im[(r, c)] + block.im[(c, r)]).abs());
                }
            }
        }
        for r in 0..n {
            for c in 0..n {
                worst = worst.max((self.ab.re[(r, c)] - self.ba.re[(c, r)]).abs());
                worst = worst.max((self.ab.im[(r, c)] + self.ba.im[(c, r)]).abs());
            }
        }
        worst
    }

    /// The shell magnetization VECTORS `m⃗_s` (theory §15.26).
    ///
    /// ```text
    ///   m_z(s) = pop_s(P^αα) − pop_s(P^ββ)
    ///   m_x(s) = 2 Re pop_s(P^βα)
    ///   m_y(s) = 2 Im pop_s(P^βα)
    /// ```
    ///
    /// The `z` component is computed as the DIFFERENCE OF TWO PRODUCTION
    /// Mulliken populations, not as the population of a difference matrix:
    /// that is what makes the collinear limit bit-identical to the UHF route
    /// (design §9.3 gate (i)) instead of merely equal to it.
    ///
    /// The transverse components use the SYMMETRIC DUAL population
    /// `½[(PS)_μμ + (SP)_μμ]`, which for the non-Hermitian block `P^βα`
    /// differs from the plain `(PS)_μμ` the production routine computes; for a
    /// symmetric argument the two coincide exactly, which the tests assert.
    ///
    /// # Errors
    ///
    /// Shape mismatches between the blocks, the overlap and the AO→shell map.
    pub fn shell_magnetization(
        &self,
        overlap: &Matrix,
        ao_shell: &[usize],
        shell_count: usize,
    ) -> Result<Vec<[f64; 3]>> {
        let alpha = mulliken_shell_populations(&self.aa.re, overlap, ao_shell, shell_count)?;
        let beta = mulliken_shell_populations(&self.bb.re, overlap, ao_shell, shell_count)?;
        let transverse_re =
            symmetric_dual_shell_populations(&self.ba.re, overlap, ao_shell, shell_count)?;
        let transverse_im =
            symmetric_dual_shell_populations(&self.ba.im, overlap, ao_shell, shell_count)?;
        let mut out = Vec::with_capacity(shell_count);
        for shell in 0..shell_count {
            out.push([
                2.0 * transverse_re[shell],
                2.0 * transverse_im[shell],
                alpha[shell] - beta[shell],
            ]);
        }
        Ok(out)
    }
}

/// The SYMMETRIC DUAL shell population `Σ_{μ∈s} ½[(PS)_μμ + (SP)_μμ]`.
///
/// For a SYMMETRIC `p` this is exactly
/// [`crate::scf::mulliken_shell_populations`] — the two terms are then
/// identical summand by summand and `½(a+a) = a` in IEEE-754 — so no
/// collinear number changes. It differs only for the non-Hermitian
/// off-diagonal spin block, which is precisely where theory §15.26's
/// "in the symmetric dual" qualifier matters.
///
/// # Errors
///
/// Shape mismatches between `p`, `overlap` and `ao_shell`.
pub fn symmetric_dual_shell_populations(
    p: &Matrix,
    overlap: &Matrix,
    ao_shell: &[usize],
    shell_count: usize,
) -> Result<Vec<f64>> {
    let n = p.nrows();
    if p.ncols() != n || overlap.nrows() != n || overlap.ncols() != n {
        return Err(GxtbError::DimensionMismatch {
            context: "symmetric dual shell populations".to_string(),
            expected: format!("{n}x{n} density and overlap"),
            actual: format!(
                "{}x{} density, {}x{} overlap",
                p.nrows(),
                p.ncols(),
                overlap.nrows(),
                overlap.ncols()
            ),
        });
    }
    if ao_shell.len() != n {
        return Err(GxtbError::DimensionMismatch {
            context: "symmetric dual AO-to-shell map".to_string(),
            expected: format!("{n} AO shell indices"),
            actual: format!("{} AO shell indices", ao_shell.len()),
        });
    }
    let mut out = vec![0.0; shell_count];
    for mu in 0..n {
        let shell = ao_shell[mu];
        if shell >= shell_count {
            return Err(GxtbError::InvalidInput(format!(
                "AO {mu} references shell {shell}, but only {shell_count} shells were provided"
            )));
        }
        let mut ps = 0.0;
        let mut sp = 0.0;
        for nu in 0..n {
            ps += p[(mu, nu)] * overlap[(nu, mu)];
            sp += overlap[(mu, nu)] * p[(nu, mu)];
        }
        out[shell] += 0.5 * (ps + sp);
    }
    Ok(out)
}

/// How the non-collinear Fock avoids double counting the exchange (trap (a)).
///
/// Not a tuning knob: the two routes are the two ways of writing the SAME
/// Hamiltonian, and the choice is recorded because getting it wrong produces a
/// Fock that is exactly one `K[P_tot]` too large — an error that changes the
/// spin spectrum while leaving every shape and symmetry check happy.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NoncollinearExchangeRoute {
    /// Build `F^charge_{no-x}[n]` with the exchange REMOVED, then add
    /// `K_x[P^{στ}]`. Conceptually clean, but it does NOT reproduce the UHF
    /// f64 operation order, so the `q_s = 0` bit-identity gate cannot pass
    /// through it.
    StripExchangeFromChargeFock,
    /// Keep the production `F^charge[n]` (exchange included) and add/subtract
    /// in EXACTLY the UHF operation order (`−K[P_tot] + 2K[P^σ]` on the
    /// collinear branch, through `finalize_ktrue`). Required by design §9.3
    /// gate (i).
    AddSubtractInUhfOperationOrder,
}

impl NoncollinearExchangeRoute {
    /// `Ok(())` only for the route that can satisfy the `q_s = 0`
    /// bit-identity gate.
    ///
    /// # Errors
    ///
    /// [`GxtbError::InvalidInput`] for
    /// [`NoncollinearExchangeRoute::StripExchangeFromChargeFock`] — a
    /// statement about the caller's request, not a deferral.
    pub fn require_bit_identical_collinear_limit(self) -> Result<()> {
        match self {
            Self::AddSubtractInUhfOperationOrder => Ok(()),
            Self::StripExchangeFromChargeFock => Err(GxtbError::InvalidInput(
                "stripping the exchange out of F^charge cannot reproduce the UHF f64 operation \
                 order, so design §9.3 gate (i) (q_s = 0 BIT-IDENTICAL to collinear UHF) cannot \
                 pass; use AddSubtractInUhfOperationOrder"
                    .to_string(),
            )),
        }
    }
}

/// The structure of the overlap metric in a given frame (trap (b)).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RotatingFrameOverlap {
    /// `1_spin ⊗ S_AO` — valid in the LABORATORY frame only.
    KroneckerIdentity,
    /// `diag(S(k − q_s/2), S(k + q_s/2))` — the rotating frame, where `Ŝ(T)`
    /// is 2×2-valued (theory §15.38). Writing the Kronecker form here is the
    /// easiest way to get a plausible and wrong magnon spectrum.
    SpinBlockValued,
}

/// A spin spiral: the propagation vector of the rotation
/// `U(T) = exp(−i q_s·T σ_z/2)`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SpinSpiral {
    /// Cartesian spiral wavevector `q_s`. `[0,0,0]` is the collinear limit,
    /// which must be BIT-IDENTICAL to the existing UHF path.
    pub q_s: [f64; 3],
}

impl SpinSpiral {
    /// `true` for the collinear limit.
    pub fn is_collinear(&self) -> bool {
        self.q_s == [0.0; 3]
    }
}

/// The energy of a spiral, with the design §2.2 reporting contract.
#[derive(Clone, Debug, PartialEq)]
pub struct SpiralEnergy {
    /// The spiral.
    pub spiral: SpinSpiral,
    /// The ELECTRONIC energy `Tr(h_core n) + E[P]` of the whole Born–von-Kármán
    /// supercell, Hartree.
    ///
    /// Deliberately not the total energy: the repulsion, dispersion and every
    /// other geometry-only term is `q_s`-INDEPENDENT at fixed nuclei, so it
    /// cancels in `E(q_s) − E(0)`, in `J(q_s)` and in every gate — and
    /// carrying it would make the number look like a total energy it is not.
    pub energy: f64,
    /// Primitive cells in the supercell (the `E(q_s + G)` gate is per cell).
    pub cells: usize,
    /// [`Self::energy`] divided by [`Self::cells`].
    pub energy_per_cell: f64,
    /// The cone half-angle `θ` the spiral was seeded with, radians.
    pub cone_angle: f64,
    /// Which frame the metric was built in.
    pub overlap_structure: RotatingFrameOverlap,
    /// Which exchange route the Fock used.
    pub exchange_route: NoncollinearExchangeRoute,
    /// Converged per-ATOM magnetization vectors `m⃗_A`.
    pub atom_magnetization: Vec<[f64; 3]>,
    /// `max_A |m⃗_A|` at convergence — the NON-VACUITY handle. A spiral whose
    /// moments relaxed to zero makes every invariance gate below pass on a
    /// non-magnetic state, so the number is reported next to the energy rather
    /// than left for a caller to compute.
    pub moment_magnitude: f64,
    /// The GENERALIZED-TRANSLATION residual: the largest spread, over cells,
    /// of the back-rotated moments `R_z(−q_s·T_c) m⃗_{(c,b)}` at fixed basis
    /// index `b`.
    ///
    /// This is the measurement that answers "did the unconstrained SCF keep
    /// the spiral?". [`run_noncollinear_scf`] imposes NO moment-direction
    /// constraint, so the spiral is preserved only because it is a symmetry
    /// sector of an SU(2)- and translation-invariant Hamiltonian — a statement
    /// about the model, which this number turns into a measurement.
    pub spiral_residual: f64,
    /// `max |P^{αβ}|` at convergence, propagated from the spinor SCF.
    pub transverse_density_max_abs: f64,
    /// Whether the last Fock build took the PRODUCTION collinear branch —
    /// design §9.3 gate (i)'s content, propagated rather than re-derived: at
    /// `q_s = 0, θ = 0` it must be `true` (the f64 route that makes the limit
    /// a bit-identity), and for any genuine texture `false`.
    pub collinear_branch: bool,
    /// Spinor SCF cycles run.
    pub cycles: usize,
    /// Whether the SCF converged.
    pub converged: bool,
    /// Warnings, propagated verbatim.
    pub warnings: Vec<String>,
    /// Where the value came from.
    pub provenance: Provenance,
}

impl SpiralEnergy {
    /// `Ok(())` only when the converged state is still the spiral it was
    /// seeded with — the check that separates `E(q_s)` from "the energy of
    /// whatever the SCF relaxed into".
    ///
    /// **This is the one honest use of [`Self::spiral_residual`], and it is
    /// not optional.** [`run_noncollinear_scf`] imposes no moment-direction
    /// constraint. A commensurate spiral is a STATIONARY point of the energy
    /// inside its symmetry sector `{T | R_z(q_s·T)}`, but it is generally a
    /// SADDLE in the full variational space, and an unconstrained SCF started
    /// on a saddle flows downhill on round-off. Measured on a 4-cell hydrogen
    /// chain at 4.8 bohr: `q_s = 0` and `q_s = b₁/2` are stable (residual
    /// 7.2e-16 and 2.4e-15), while `q_s = b₁/4` relaxes ALL the way into the
    /// `b₁/2` antiferromagnet (residual 9.5e-1, and the energy equals the
    /// `b₁/2` value to 1.1e-16). Reading that number as `E(b₁/4)` would be the
    /// "plausible and wrong" failure design §9.3 is shaped against.
    ///
    /// # Errors
    ///
    /// [`GxtbError::NotImplemented`] naming the commensurate lab-frame spin spiral when the residual
    /// exceeds `tolerance`: what is missing is a SYMMETRY-PROJECTED spinor SCF
    /// (project the density onto the spiral sector,
    /// `P ← N⁻¹ Σ_c [U(T_c) ⊗ Π_c] P [U(T_c) ⊗ Π_c]†`, once per cycle), which
    /// is a roadmap item and not a statement about the caller's input.
    /// [`GxtbError::InvalidInput`] for a non-positive tolerance.
    pub fn require_spiral_preserved(&self, tolerance: f64) -> Result<()> {
        if !(tolerance > 0.0) {
            return Err(GxtbError::InvalidInput(format!(
                "the spiral-preservation tolerance must be positive, got {tolerance}"
            )));
        }
        if self.spiral_residual <= tolerance {
            return Ok(());
        }
        Err(GxtbError::NotImplemented {
            feature: format!(
                "the frozen-magnon E(q_s) at q_s = {:?}: the unconstrained spinor SCF did not \
                 stay in the spiral's symmetry sector (generalized-translation residual {:.3e} \
                 against a tolerance of {tolerance:.3e}, at max |m_A| = {:.3e}), so the energy \
                 reported is that of whatever state it relaxed into. A commensurate spiral is a \
                 stationary point INSIDE its sector and generally a saddle outside it; what is \
                 missing is a SYMMETRY-PROJECTED spinor SCF that averages the density over the \
                 generalized translations {{T | R_z(q_s.T)}} once per cycle",
                self.spiral.q_s, self.spiral_residual, self.moment_magnitude
            ),
            stage: "noncollinear g-xTB (design §9.3 (the commensurate lab-frame spin spiral), the commensurate lab-frame spiral: the \
                    symmetry-projected SCF)"
                .to_string(),
        })
    }
}

/// The Heisenberg exchange read off a spiral energy,
/// `J(q_s) = −(4/M²)[E(q_s) − E(0)]`.
///
/// **The convention is stated, not assumed** (design §9.3): g-xTB's spin term is
/// a mean-field quadratic form, so the mapping onto a Heisenberg model
/// `H = −Σ J_{ij} S_i·S_j` with moment magnitude `M` is an INTERPRETATION,
/// `[experimental]`. `m` is the moment magnitude `M` in the same units the
/// magnetization vectors are reported in.
///
/// # Errors
///
/// [`GxtbError::InvalidInput`] for a non-positive `m` (the mapping divides by
/// `M²`), which is a statement about the caller's argument.
pub fn heisenberg_exchange(energy_q: f64, energy_zero: f64, m: f64) -> Result<f64> {
    if !(m > 0.0) {
        return Err(GxtbError::InvalidInput(format!(
            "the Heisenberg mapping J = -(4/M^2)[E(q)-E(0)] needs a positive moment magnitude, \
             got M = {m}"
        )));
    }
    Ok(-4.0 * (energy_q - energy_zero) / (m * m))
}

/// The frozen-magnon frequency `ω(q_s) = (4/M)[E(q_s) − E(0)]` (design §9.3).
///
/// Same interpretive caveat as [`heisenberg_exchange`].
///
/// # Errors
///
/// [`GxtbError::InvalidInput`] for a non-positive `m`.
pub fn frozen_magnon_frequency(energy_q: f64, energy_zero: f64, m: f64) -> Result<f64> {
    if !(m > 0.0) {
        return Err(GxtbError::InvalidInput(format!(
            "the frozen-magnon mapping omega = (4/M)[E(q)-E(0)] needs a positive moment \
             magnitude, got M = {m}"
        )));
    }
    Ok(4.0 * (energy_q - energy_zero) / m)
}

/// The magnon (spin-flip) perturbation of design §9.3.
///
/// **Deliberately NOT a [`crate::response::perturbation::Perturbation`]
/// implementor**, and that is a finding rather than an omission.
///
/// Its classification is: the `(S⁺,S⁻)` pair operator, `Complex`,
/// `PerturbationSpin::SpinFlip` (amplitudes `U_{a_β(k+q), i_α(k)}`),
/// `KCoupling::Bloch{q}` (commensurate only), no `S^(a)`, RHS = the
/// shell-occupation spin-flip map, kernel = the TRANSVERSE `W` (the same `W`,
/// by rotational invariance) PLUS the spin-flip exchange `K_x[δP^{αβ}]`, with
/// the charge legs vanishing.
///
/// That kernel is representable by NEITHER variant of
/// `crate::response::perturbation::KernelSectors`: `Full` would keep the
/// charge legs that vanish here, and `ExchangeOnly` would DROP the transverse
/// `W` leg — silently, and with no symmetry gate able to see it. Since
/// `Perturbation::kernel_sectors` returns a value and cannot refuse,
/// implementing the trait today would mean shipping one of those two wrong
/// answers. The type therefore exposes its rows as ordinary methods and waits
/// for `KernelSectors` to gain a third variant (a
/// `TransverseSpinAndExchange`), which is a change to
/// `crate::response::perturbation` and belongs to the stage that owns it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MagnonPerturbation {
    /// Cartesian magnon wavevector.
    pub q: [f64; 3],
}

impl MagnonPerturbation {
    /// The design §2.1 spin row: a fourth spin structure.
    pub fn spin(&self) -> PerturbationSpin {
        PerturbationSpin::SpinFlip
    }

    /// The design §2.1 k row: `k → k+q`, commensurate only.
    pub fn k_coupling(&self) -> KCoupling {
        KCoupling::Bloch { q: self.q }
    }

    /// The design §2.1 `S^(a)` row: the perturbation does not move the basis.
    pub fn has_overlap_response(&self) -> bool {
        false
    }

    /// Why this type does not implement the trait yet — a one-line reason a
    /// caller (or a wiring stage) can print.
    pub fn missing_kernel_sector(&self) -> &'static str {
        "the spin-flip kernel is the transverse W PLUS spin-flip exchange with the charge legs \
         vanishing; response::perturbation::KernelSectors has only Full and ExchangeOnly, so \
         neither value is correct and Perturbation::kernel_sectors cannot refuse"
    }
}

// ---------------------------------------------------------------------------
// SU(2) rotations (theory §15.1 eq. 15.2, §15.4 "rotation covariance")
// ---------------------------------------------------------------------------

/// A global spin rotation `U = exp(−iθ n̂·σ⃗/2) ∈ SU(2)`.
///
/// `H0`, `S` and the ACP projector are spin-free and there is no SOC
/// (design §9.3), so the whole energy must be invariant under
/// `P^{στ} → Σ U_{σσ'} P^{σ'τ'} conj(U_{ττ'})` (theory 15.2). That invariance
/// is the gate this type exists to make measurable: rotating a COLLINEAR
/// density by anything other than a rotation about `z` produces a genuinely
/// non-collinear one (`P^{αβ} ≠ 0`), which is the only way to test the
/// spin-trace rule of theory 15.R1 without an SCF.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SpinRotation {
    /// `U_{στ}` as `[re, im]`, row-major `[[U_αα, U_αβ], [U_βα, U_ββ]]`.
    pub u: [[[f64; 2]; 2]; 2],
}

pub(super) fn unit_spin_axis(axis: [f64; 3]) -> Result<[f64; 3]> {
    let scale = axis.iter().map(|x| x.abs()).fold(0.0, f64::max);
    if scale == 0.0 || axis.iter().any(|x| !x.is_finite()) {
        return Err(GxtbError::InvalidInput(format!(
            "a spin rotation needs a finite, non-zero axis, got {axis:?}"
        )));
    }
    let scaled = axis.map(|x| x / scale);
    let norm = scaled[0].hypot(scaled[1]).hypot(scaled[2]);
    Ok(scaled.map(|x| x / norm))
}

impl SpinRotation {
    /// The identity rotation.
    pub fn identity() -> Self {
        Self {
            u: [[[1.0, 0.0], [0.0, 0.0]], [[0.0, 0.0], [1.0, 0.0]]],
        }
    }

    /// `exp(−iθ n̂·σ⃗/2)` for a Cartesian axis and an angle in radians.
    ///
    /// With `c = cos(θ/2)`, `s = sin(θ/2)` and `n̂` normalized,
    ///
    /// ```text
    ///   U = c·1 − i s (n̂·σ⃗)
    ///     = [[ c − i s n_z ,  −s n_y − i s n_x ],
    ///        [  s n_y − i s n_x ,  c + i s n_z ]].
    /// ```
    ///
    /// # Errors
    ///
    /// [`GxtbError::InvalidInput`] for a zero axis (a statement about the
    /// caller's argument).
    pub fn about(axis: [f64; 3], angle: f64) -> Result<Self> {
        let n = unit_spin_axis(axis)?;
        if !angle.is_finite() {
            return Err(GxtbError::InvalidInput(
                "a spin rotation needs a finite angle".into(),
            ));
        }
        let c = (0.5 * angle).cos();
        let s = (0.5 * angle).sin();
        Ok(Self {
            u: [
                [[c, -s * n[2]], [-s * n[1], -s * n[0]]],
                [[s * n[1], -s * n[0]], [c, s * n[2]]],
            ],
        })
    }

    /// `self · other` — the `SU(2)` product, so `about(z, φ).compose(about(y, θ))`
    /// is the rotation taking `ẑ` to `(sin θ cos φ, sin θ sin φ, cos θ)`.
    ///
    /// That composition is exactly what a CONE spiral needs: a fixed tilt out
    /// of `z` followed by a site-dependent precession about `z`.
    pub fn compose(&self, other: &Self) -> Self {
        let mut u = [[[0.0; 2]; 2]; 2];
        for s in 0..2 {
            for t in 0..2 {
                let (mut re, mut im) = (0.0, 0.0);
                for k in 0..2 {
                    let (ar, ai) = (self.u[s][k][0], self.u[s][k][1]);
                    let (br, bi) = (other.u[k][t][0], other.u[k][t][1]);
                    re += ar * br - ai * bi;
                    im += ar * bi + ai * br;
                }
                u[s][t] = [re, im];
            }
        }
        Self { u }
    }

    /// `max |(U U†)_{στ} − δ_{στ}|` — measured, not assumed.
    pub fn unitarity_residual(&self) -> f64 {
        let mut worst = 0.0_f64;
        for s in 0..2 {
            for t in 0..2 {
                let mut re = 0.0;
                let mut im = 0.0;
                for k in 0..2 {
                    // U_{sk} conj(U_{tk})
                    let (ar, ai) = (self.u[s][k][0], self.u[s][k][1]);
                    let (br, bi) = (self.u[t][k][0], -self.u[t][k][1]);
                    re += ar * br - ai * bi;
                    im += ar * bi + ai * br;
                }
                let expected = if s == t { 1.0 } else { 0.0 };
                worst = worst.max((re - expected).abs()).max(im.abs());
            }
        }
        worst
    }

    /// The `SO(3)` image `R_ij = ½ Tr(σ_i U σ_j U†)`, which is how a
    /// magnetization 3-vector transforms (theory §15.4).
    pub fn so3(&self) -> [[f64; 3]; 3] {
        // σ_i as 2×2 complex matrices, [re, im] per entry.
        const PAULI: [[[[f64; 2]; 2]; 2]; 3] = [
            [[[0.0, 0.0], [1.0, 0.0]], [[1.0, 0.0], [0.0, 0.0]]],
            [[[0.0, 0.0], [0.0, -1.0]], [[0.0, 1.0], [0.0, 0.0]]],
            [[[1.0, 0.0], [0.0, 0.0]], [[0.0, 0.0], [-1.0, 0.0]]],
        ];
        let mut r = [[0.0; 3]; 3];
        for (i, row) in r.iter_mut().enumerate() {
            for (j, entry) in row.iter_mut().enumerate() {
                // ½ Σ_{abcd} σ_i[a][b] U[b][c] σ_j[c][d] conj(U[a][d])
                let mut acc = 0.0;
                for a in 0..2 {
                    for b in 0..2 {
                        for c in 0..2 {
                            for d in 0..2 {
                                let (p1r, p1i) = (PAULI[i][a][b][0], PAULI[i][a][b][1]);
                                let (ur, ui) = (self.u[b][c][0], self.u[b][c][1]);
                                let (p2r, p2i) = (PAULI[j][c][d][0], PAULI[j][c][d][1]);
                                let (vr, vi) = (self.u[a][d][0], -self.u[a][d][1]);
                                let (mut re, mut im) = (p1r * ur - p1i * ui, p1r * ui + p1i * ur);
                                let (re2, im2) = (re * p2r - im * p2i, re * p2i + im * p2r);
                                re = re2 * vr - im2 * vi;
                                im = im2 * vr + re2 * vi;
                                let _ = im;
                                acc += re;
                            }
                        }
                    }
                }
                *entry = 0.5 * acc;
            }
        }
        r
    }
}

impl SpinBlockDensity {
    /// `P → (U ⊗ 1) P (U ⊗ 1)†`, blockwise
    /// `P^{στ} → Σ_{σ'τ'} U_{σσ'} P^{σ'τ'} conj(U_{ττ'})` (theory 15.2).
    ///
    /// # Errors
    ///
    /// Mis-shaped blocks ([`Self::validate_shapes`]).
    pub fn rotated(&self, rotation: &SpinRotation) -> Result<SpinBlockDensity> {
        self.validate_shapes()?;
        let n = self.nao();
        let source = |s: usize, t: usize| -> &ComplexBlock {
            match (s, t) {
                (0, 0) => &self.aa,
                (0, 1) => &self.ab,
                (1, 0) => &self.ba,
                _ => &self.bb,
            }
        };
        let mut out = [
            [ComplexBlock::zeros(n), ComplexBlock::zeros(n)],
            [ComplexBlock::zeros(n), ComplexBlock::zeros(n)],
        ];
        for s in 0..2 {
            for t in 0..2 {
                for sp in 0..2 {
                    for tp in 0..2 {
                        // z = U_{s,sp} · conj(U_{t,tp})
                        let (ar, ai) = (rotation.u[s][sp][0], rotation.u[s][sp][1]);
                        let (br, bi) = (rotation.u[t][tp][0], -rotation.u[t][tp][1]);
                        let zr = ar * br - ai * bi;
                        let zi = ar * bi + ai * br;
                        if zr == 0.0 && zi == 0.0 {
                            continue;
                        }
                        let block = source(sp, tp);
                        for r in 0..n {
                            for c in 0..n {
                                let (xr, xi) = (block.re[(r, c)], block.im[(r, c)]);
                                out[s][t].re[(r, c)] += zr * xr - zi * xi;
                                out[s][t].im[(r, c)] += zr * xi + zi * xr;
                            }
                        }
                    }
                }
            }
        }
        let [[aa, ab], [ba, bb]] = out;
        Ok(SpinBlockDensity { aa, ab, ba, bb })
    }

    /// The SITE-DEPENDENT rotation
    /// `P^{στ}_{μν} → Σ_{σ'τ'} U^{A(μ)}_{σσ'} P^{σ'τ'}_{μν} conj(U^{A(ν)}_{ττ'})`.
    ///
    /// [`Self::rotated`]'s global `U` is a SYMMETRY of the energy; this one is
    /// not, and that is the point — it is how a spin texture (a spiral, a
    /// canted state) is imposed on a collinear density. The bra and the ket
    /// take the rotation of THEIR OWN centre, which is what makes the result
    /// Hermitian for a Hermitian input (proof: conjugating
    /// `Σ U^A_{σσ'} P^{σ'}_{μν} conj(U^B_{ττ'})` and using
    /// `P^{σ'τ'}_{μν} = conj(P^{τ'σ'}_{νμ})` returns the `(τσ, νμ)` element).
    ///
    /// # Errors
    ///
    /// [`GxtbError::DimensionMismatch`] when `ao_site` does not cover the AO
    /// range or names a site outside `rotations`; mis-shaped blocks.
    pub fn site_rotated(
        &self,
        rotations: &[SpinRotation],
        ao_site: &[usize],
    ) -> Result<SpinBlockDensity> {
        self.validate_shapes()?;
        let n = self.nao();
        if ao_site.len() != n {
            return Err(GxtbError::DimensionMismatch {
                context: "site-dependent spin rotation: AO -> site map".to_string(),
                expected: format!("{n} entries"),
                actual: format!("{} entries", ao_site.len()),
            });
        }
        if let Some(bad) = ao_site.iter().find(|site| **site >= rotations.len()) {
            return Err(GxtbError::DimensionMismatch {
                context: "site-dependent spin rotation: site index".to_string(),
                expected: format!("< {} rotations", rotations.len()),
                actual: format!("site {bad}"),
            });
        }
        let source = |s: usize, t: usize| -> &ComplexBlock {
            match (s, t) {
                (0, 0) => &self.aa,
                (0, 1) => &self.ab,
                (1, 0) => &self.ba,
                _ => &self.bb,
            }
        };
        let mut out = [
            [ComplexBlock::zeros(n), ComplexBlock::zeros(n)],
            [ComplexBlock::zeros(n), ComplexBlock::zeros(n)],
        ];
        for r in 0..n {
            let left = &rotations[ao_site[r]];
            for c in 0..n {
                let right = &rotations[ao_site[c]];
                for s in 0..2 {
                    for t in 0..2 {
                        let (mut acc_re, mut acc_im) = (0.0, 0.0);
                        for sp in 0..2 {
                            for tp in 0..2 {
                                // z = U^A_{s,sp} · conj(U^B_{t,tp})
                                let (ar, ai) = (left.u[s][sp][0], left.u[s][sp][1]);
                                let (br, bi) = (right.u[t][tp][0], -right.u[t][tp][1]);
                                let zr = ar * br - ai * bi;
                                let zi = ar * bi + ai * br;
                                let block = source(sp, tp);
                                let (xr, xi) = (block.re[(r, c)], block.im[(r, c)]);
                                acc_re += zr * xr - zi * xi;
                                acc_im += zr * xi + zi * xr;
                            }
                        }
                        out[s][t].re[(r, c)] = acc_re;
                        out[s][t].im[(r, c)] = acc_im;
                    }
                }
            }
        }
        let [[aa, ab], [ba, bb]] = out;
        Ok(SpinBlockDensity { aa, ab, ba, bb })
    }

    /// `true` when every off-diagonal spin block and every imaginary part is
    /// EXACTLY zero — the manifold on which the collinear (UHF) f64 route is
    /// the one that must run (theory §15.2: "the collinear branch must call
    /// `finalize_ktrue` rather than evaluate (15.15)").
    ///
    /// Exactness matters: an `≈ 0` test would let a near-collinear density
    /// take a route whose numbers differ from UHF in the twelfth digit, and
    /// the bit-identity gate would then not hold for a neighbourhood rather
    /// than a statement about a point.
    pub fn is_exactly_collinear(&self) -> bool {
        let zero = |m: &Matrix| m.data().iter().all(|v| *v == 0.0);
        zero(&self.ab.re)
            && zero(&self.ab.im)
            && zero(&self.ba.re)
            && zero(&self.ba.im)
            && zero(&self.aa.im)
            && zero(&self.bb.im)
    }

    /// `Π_s P`: the AO-transpose symmetric part of every spin block (theory
    /// (32.4)). Hermitian when `P` is; the identity on a real symmetric
    /// collinear density.
    pub fn symmetric_part(&self) -> Self {
        Self {
            aa: self.aa.transpose_symmetric_part(),
            ab: self.ab.transpose_symmetric_part(),
            ba: self.ba.transpose_symmetric_part(),
            bb: self.bb.transpose_symmetric_part(),
        }
    }
}

// ---------------------------------------------------------------------------
// A spinor one-electron operator (the Fock blocks)
// ---------------------------------------------------------------------------

/// A Hermitian `2×2` spin-block operator — the shape of `F^{στ}`.
#[derive(Clone, Debug, PartialEq)]
pub struct SpinBlockOperator {
    /// `F^{αα}`.
    pub aa: ComplexBlock,
    /// `F^{αβ}`.
    pub ab: ComplexBlock,
    /// `F^{βα}`.
    pub ba: ComplexBlock,
    /// `F^{ββ}`.
    pub bb: ComplexBlock,
}

impl SpinBlockOperator {
    /// An all-zero operator of AO dimension `n`.
    pub fn zeros(n: usize) -> Self {
        Self {
            aa: ComplexBlock::zeros(n),
            ab: ComplexBlock::zeros(n),
            ba: ComplexBlock::zeros(n),
            bb: ComplexBlock::zeros(n),
        }
    }

    /// Largest absolute entry over every block.
    pub fn max_abs(&self) -> f64 {
        self.aa
            .max_abs()
            .max(self.ab.max_abs())
            .max(self.ba.max_abs())
            .max(self.bb.max_abs())
    }

    /// Largest absolute entry of the SPIN-OFF-DIAGONAL blocks — the
    /// non-vacuity handle for every non-collinear gate (design §15).
    pub fn transverse_max_abs(&self) -> f64 {
        self.ab.max_abs().max(self.ba.max_abs())
    }

    /// `Π_s F`: the AO-transpose symmetric part of every spin block (theory
    /// (32.4)).
    pub fn symmetric_part(&self) -> Self {
        Self {
            aa: self.aa.transpose_symmetric_part(),
            ab: self.ab.transpose_symmetric_part(),
            ba: self.ba.transpose_symmetric_part(),
            bb: self.bb.transpose_symmetric_part(),
        }
    }

    /// `max` over `F^σσ = (F^σσ)†` and `F^αβ = (F^βα)†` — measured, not
    /// imposed.
    pub fn hermiticity_residual(&self) -> f64 {
        let n = self.aa.re.nrows();
        let mut worst = 0.0_f64;
        for block in [&self.aa, &self.bb] {
            for r in 0..n {
                for c in 0..n {
                    worst = worst.max((block.re[(r, c)] - block.re[(c, r)]).abs());
                    worst = worst.max((block.im[(r, c)] + block.im[(c, r)]).abs());
                }
            }
        }
        for r in 0..n {
            for c in 0..n {
                worst = worst.max((self.ab.re[(r, c)] - self.ba.re[(c, r)]).abs());
                worst = worst.max((self.ab.im[(r, c)] + self.ba.im[(c, r)]).abs());
            }
        }
        worst
    }
}

// ---------------------------------------------------------------------------
// The spin-polarization term (theory §15.4, eqs 15.25–15.30)
// ---------------------------------------------------------------------------

/// The non-collinear spin-polarization term: `E_spin`, its spinor Fock and the
/// shell magnetization VECTORS.
#[derive(Clone, Debug, PartialEq)]
pub struct NoncollinearSpinTerm {
    /// `E_spin = ½ Σ_{ll'} W_{ll'} m⃗_l·m⃗_{l'}` (theory 15.27), Hartree.
    pub energy: f64,
    /// `F_spin^{στ}_{μν} = ½(V⃗_{l(μ)}+V⃗_{l(ν)})·σ⃗^{στ} S_{μν}` (theory 15.28).
    pub fock: SpinBlockOperator,
    /// `m⃗_l` per shell (theory 15.25–15.26).
    pub magnetization: Vec<[f64; 3]>,
    /// `V⃗_l = Σ_{l'} W_{ll'} m⃗_{l'}` per shell.
    pub potential: Vec<[f64; 3]>,
}

/// `E_spin`, `F_spin^{στ}` and `m⃗_l` of a spinor density (theory §15.4).
///
/// `Ok(None)` when the potential carries no spin coupling (`W` absent), which
/// is a property of the parameterization, not a deferral.
///
/// # Bit-identity in the collinear limit (design §9.3 gate (i))
///
/// Every arithmetic association is production's:
///
/// * `m_z` is the DIFFERENCE OF TWO production Mulliken populations
///   ([`SpinBlockDensity::shell_magnetization`]), not the population of a
///   difference;
/// * the energy accumulates `0.5 * m_c[l] * W * m_c[l']` in the order
///   `x, y, z` inside the `(l, l')` loops, and `x + 0.0 == x` exactly in
///   IEEE-754, so the running sum is the one `formula::charge::e_spin`
///   produces;
/// * the potential accumulates `W * m_c[l']` the same way, so `V_z` is
///   `formula::charge::spin_potential`'s array;
/// * the AO map is [`crate::scf::add_shell_population_potential_to_ao`], with
///   `−V_z` formed by negating each element, exactly as
///   `formula::charge::spin_energy_potential_gradient` does.
///
/// The transverse blocks are then EXACT zeros (not rounded ones), because
/// `V_x = V_y = 0` makes the AO map multiply by exact zero.
///
/// # Errors
///
/// A `W` whose length is not `nshell²`, or shape mismatches between the
/// density blocks, the overlap and the AO→shell map.
pub fn noncollinear_spin_energy_and_fock(
    potential: &GeneratedSccPotential,
    density: &SpinBlockDensity,
) -> Result<Option<NoncollinearSpinTerm>> {
    potential.refuse_density_head("a non-collinear spin density")?;
    let Some(coupling) = potential.spin_coupling.as_ref() else {
        return Ok(None);
    };
    let overlap = &potential.overlap;
    let ao_shell = &potential.ao_shell;
    let nshell = potential.reference_shell_populations.len();
    if coupling.len() != nshell * nshell {
        return Err(GxtbError::DimensionMismatch {
            context: "non-collinear spin coupling matrix".to_string(),
            expected: format!("{} entries", nshell * nshell),
            actual: format!("{} entries", coupling.len()),
        });
    }
    let magnetization = density.shell_magnetization(overlap, ao_shell, nshell)?;
    let mut energy = 0.0;
    let mut v = vec![[0.0_f64; 3]; nshell];
    for l in 0..nshell {
        for lp in 0..nshell {
            let w = coupling[l * nshell + lp];
            for c in 0..3 {
                energy += 0.5 * magnetization[l][c] * w * magnetization[lp][c];
                v[l][c] += w * magnetization[lp][c];
            }
        }
    }
    let component = |c: usize| -> Vec<f64> { v.iter().map(|entry| entry[c]).collect() };
    let vx = component(0);
    let vy = component(1);
    let vz = component(2);
    let minus_vz: Vec<f64> = vz.iter().map(|value| -*value).collect();
    let minus_vy: Vec<f64> = vy.iter().map(|value| -*value).collect();
    let n = overlap.nrows();
    let mut fock = SpinBlockOperator::zeros(n);
    // σ_z: F^αα = +V_z map, F^ββ = −V_z map (theory 15.30).
    add_shell_population_potential_to_ao(&mut fock.aa.re, overlap, ao_shell, &vz)?;
    add_shell_population_potential_to_ao(&mut fock.bb.re, overlap, ao_shell, &minus_vz)?;
    // (V⃗·σ⃗)^{αβ} = V⁻ = V_x − i V_y, (V⃗·σ⃗)^{βα} = V⁺ = V_x + i V_y
    // (theory 15.29).
    add_shell_population_potential_to_ao(&mut fock.ab.re, overlap, ao_shell, &vx)?;
    add_shell_population_potential_to_ao(&mut fock.ab.im, overlap, ao_shell, &minus_vy)?;
    add_shell_population_potential_to_ao(&mut fock.ba.re, overlap, ao_shell, &vx)?;
    add_shell_population_potential_to_ao(&mut fock.ba.im, overlap, ao_shell, &vy)?;
    Ok(Some(NoncollinearSpinTerm {
        energy,
        fock,
        magnetization,
        potential: v,
    }))
}

// ---------------------------------------------------------------------------
// The SU(2)-covariant exchange (theory §15.2, eqs 15.13–15.16)
// ---------------------------------------------------------------------------

/// How the two density factors of the exchange energy are paired
/// (theory §15.1, eqs 15.5a–15.5c).
///
/// This is NOT a tuning knob: [`Self::ChainTrace`] is the physics
/// (theory rule 15.R1) and [`Self::Frobenius`] is the WRONG reading that the
/// f64 code accidentally implements for real symmetric densities — the two
/// coincide on the collinear manifold (15.8) and differ at first order in
/// `P^{αβ}` (15.7). It is a value so the invariance gate can DEMONSTRATE the
/// difference instead of asserting that a correct number is correct.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExchangePairing {
    /// `Tr(P·𝒴)` — the ring `Σ_{στ} tr(P^{στ} stage[P^{τσ}])`. SU(2) invariant.
    ChainTrace,
    /// `Tr(Pᵀ·𝒴)` — `Σ_{στ} tr((P^{στ})ᵀ stage[P^{στ}])`. NOT SU(2) invariant
    /// (15.6): under a rotation about `z` by `θ` its spin-off-diagonal part
    /// picks up `e^{−2iθ}`.
    Frobenius,
}

/// The unified-exchange stage map applied to a COMPLEX block:
/// `stage[X] = stage[X_re] + i·stage[X_im]`.
///
/// The stage (theory 15.9) contains products with real matrices, real
/// Hadamards and ONE plain transpose, and NO conjugation, so it is C-linear
/// entrywise — which is exactly the hypothesis of the covariance lemma
/// (15.4). Splitting into real and imaginary parts is therefore not an
/// approximation.
fn stage_complex(inputs: &StageInputs<'_>, x: &ComplexBlock) -> Result<ComplexBlock> {
    let apply = |m: &Matrix| -> Result<Matrix> {
        kfock_stage(
            m,
            inputs.overlap,
            inputs.g_shell,
            inputs.k_atom,
            inputs.shell_lambda,
            inputs.ri,
            inputs.ao_shell,
            inputs.ao_atom,
        )
    };
    Ok(ComplexBlock {
        re: apply(&x.re)?,
        im: apply(&x.im)?,
    })
}

/// Borrowed view of everything the stage map needs.
///
/// `GeneratedSccPotential::unified_exchange_kernel_inputs` returns a type in a
/// PRIVATE module, so it cannot be named in a signature; this is the borrowed
/// bundle that can be.
struct StageInputs<'a> {
    overlap: &'a Matrix,
    ao_shell: &'a [usize],
    g_shell: &'a Matrix,
    k_atom: &'a Matrix,
    shell_lambda: &'a Matrix,
    ri: &'a [f64],
    ao_atom: &'a [usize],
}

/// The trace adjoint `stage^⋆[X] = M[X]ᵀ` on a COMPLEX block, where
/// `M[D] = ∇_P tr(D·stage[P])` is
/// [`crate::formula::fock::kfock_stage_density_adjoint`] (theory §15.2).
fn stage_adjoint_complex(inputs: &StageInputs<'_>, x: &ComplexBlock) -> Result<ComplexBlock> {
    let apply = |m: &Matrix| -> Result<Matrix> {
        Ok(kfock_stage_density_adjoint(
            m,
            inputs.overlap,
            inputs.g_shell,
            inputs.k_atom,
            inputs.shell_lambda,
            inputs.ri,
            inputs.ao_shell,
            inputs.ao_atom,
        )?
        .transpose())
    };
    Ok(ComplexBlock {
        re: apply(&x.re)?,
        im: apply(&x.im)?,
    })
}

/// The REAL, spin-free kernel-parameter adjoints of `E_x^{NC}`
/// (theory §15.5 item 5: "the overlap/γ/κ/λ/ri adjoints, being adjoints of REAL
/// spin-free parameters, are `Re Σ_{στ}` of the blockwise chain contractions").
///
/// `lambda` and `ri` are what the dynamic-`λ(q)` level-shift leg needs;
/// `gamma` and `bocorr` are the same sweep's other two outputs and are carried
/// because dropping them would make a later geometry/parameter derivative
/// silently incomplete in exactly the way this generalization exists to fix.
#[derive(Clone, Debug, PartialEq)]
pub struct NoncollinearKernelAdjoints {
    /// `∂E_x^{NC}/∂G_ab` (MFX gamma, shell×shell).
    pub gamma: Matrix,
    /// `∂E_x^{NC}/∂κ_AB` (BOCORR, atom×atom).
    pub bocorr: Matrix,
    /// `∂E_x^{NC}/∂λ_ab` (onsite OFX, shell×shell).
    pub lambda: Matrix,
    /// `∂E_x^{NC}/∂ri_a` (per shell).
    pub ri: Vec<f64>,
}

impl NoncollinearKernelAdjoints {
    fn zeros(nshell: usize, natom: usize) -> Self {
        Self {
            gamma: Matrix::zeros(nshell, nshell),
            bocorr: Matrix::zeros(natom, natom),
            lambda: Matrix::zeros(nshell, nshell),
            ri: vec![0.0; nshell],
        }
    }

    fn add_scaled(&mut self, other: &KfockStageKernelAdjoints, scale: f64) -> Result<()> {
        self.gamma.add_scaled_assign(&other.gamma, scale)?;
        self.bocorr.add_scaled_assign(&other.bocorr, scale)?;
        self.lambda.add_scaled_assign(&other.lambda, scale)?;
        for (slot, value) in self.ri.iter_mut().zip(other.ri.iter()) {
            *slot += scale * value;
        }
        Ok(())
    }

    /// The largest absolute entry over all four families — the non-vacuity
    /// handle for every gate on this object.
    pub fn max_abs(&self) -> f64 {
        self.gamma
            .max_abs()
            .max(self.bocorr.max_abs())
            .max(self.lambda.max_abs())
            .max(self.ri.iter().fold(0.0_f64, |acc, v| acc.max(v.abs())))
    }
}

/// One real evaluation of the bilinear kernel adjoint
/// `B(d, x) = ∂/∂(G,κ,λ,ri) ⟨d, stage[x]⟩_F`.
fn stage_kernel_adjoints_real(
    inputs: &StageInputs<'_>,
    d: &Matrix,
    x: &Matrix,
) -> Result<KfockStageKernelAdjoints> {
    kfock_stage_kernel_adjoints(
        d,
        x,
        inputs.overlap,
        inputs.g_shell,
        inputs.k_atom,
        inputs.shell_lambda,
        inputs.ri,
        inputs.ao_shell,
        inputs.ao_atom,
    )
}

/// `scale · Re B(D, X)` accumulated into `out`, with
/// `Re B(D_r + iD_i, X_r + iX_i) = B(D_r, X_r) − B(D_i, X_i)`.
///
/// The stage map is C-linear entrywise (no conjugation, theory 15.4), so `B` is
/// C-BILINEAR and the real part splits into exactly these two real
/// evaluations — this is not an approximation but the definition applied.
fn add_stage_kernel_adjoints_re(
    inputs: &StageInputs<'_>,
    d: &ComplexBlock,
    x: &ComplexBlock,
    scale: f64,
    out: &mut NoncollinearKernelAdjoints,
) -> Result<()> {
    out.add_scaled(&stage_kernel_adjoints_real(inputs, &d.re, &x.re)?, scale)?;
    out.add_scaled(&stage_kernel_adjoints_real(inputs, &d.im, &x.im)?, -scale)?;
    Ok(())
}

/// `conj(X)` of a complex block (entrywise; NO transpose).
fn conjugated(x: &ComplexBlock) -> ComplexBlock {
    ComplexBlock {
        re: x.re.clone(),
        im: x.im.scaled(-1.0),
    }
}

/// `Xᵀ` of a complex block (plain transpose; NO conjugation).
fn transposed(x: &ComplexBlock) -> ComplexBlock {
    ComplexBlock {
        re: x.re.transpose(),
        im: x.im.transpose(),
    }
}

/// `tr(A·B) = Σ_{ij} A_{ij} B_{ji}` for two complex blocks, as `(re, im)`.
fn complex_chain_trace(a: &ComplexBlock, b: &ComplexBlock) -> Result<(f64, f64)> {
    let bt_re = b.re.transpose();
    let bt_im = b.im.transpose();
    let re = a.re.trace_product(&bt_re)? - a.im.trace_product(&bt_im)?;
    let im = a.re.trace_product(&bt_im)? + a.im.trace_product(&bt_re)?;
    Ok((re, im))
}

/// `X†` of a complex block.
fn dagger(x: &ComplexBlock) -> ComplexBlock {
    ComplexBlock {
        re: x.re.transpose(),
        im: x.im.transpose().scaled(-1.0),
    }
}

/// The non-collinear exchange energy and its spinor Fock (theory 15.13/15.15).
#[derive(Clone, Debug, PartialEq)]
pub struct NoncollinearExchange {
    /// `E_x^{NC}[P] = −¼ Re Tr(P·𝒴)` (theory 15.13), Hartree. In the
    /// collinear limit this is the `2 Σ_σ E^R[P^σ]` of theory 15.12, i.e.
    /// exactly what the production UHF swap adds as
    /// `2(E_α + E_β) − E_tot` on top of the restricted `E^R[n]`.
    pub energy: f64,
    /// `F_x^{στ} = K^{NC}[P^{στ}]` (theory 15.15). Collinear limit `2K[P^σ]`.
    pub fock: SpinBlockOperator,
    /// The dynamic-`λ(q)` LEVEL-SHIFT Fock of this exchange functional
    /// (theory §15.3(f)): `Σ_s (∂E_x^{NC}/∂λ)(∂λ/∂q_s)(∂q_s/∂P)`. It is REAL
    /// and `δ_στ`-diagonal (the charges come from `n = P^αα + P^ββ` only), and
    /// it is the leg that had no route through the old API — see
    /// [`NoncollinearKernelAdjoints`]. Collinear limit:
    /// `2(resp[P_α] + resp[P_β])`.
    pub lambda_response_fock: Matrix,
    /// `∂E_x^{NC}/∂(G, κ, λ, ri)` — the 2×2 spin trace of the bilinear stage
    /// adjoint.
    pub kernel_adjoints: NoncollinearKernelAdjoints,
    /// How the two density factors were paired.
    pub pairing: ExchangePairing,
}

/// The DIRECT (stage) channel of the non-collinear exchange, on an arbitrary
/// Hermitian spinor density (theory §15.2).
///
/// ```text
///   E_x^{NC}[P] = −⅛ Σ_{στ} Re[ tr(P^{στ} stage[P^{τσ}]) + tr(P^{στ} (stage[P^{στ}])†) ]
///   F_x^{στ}    = K^{NC}[P^{στ}]
///   K^{NC}[X]   = −⅛( stage[X] + stage^⋆[X] + (stage[X†])† + (stage^⋆[X†])† )
/// ```
///
/// `Ok(None)` when the unified exchange is disabled or its parameters are
/// absent — the same `None` `GeneratedSccPotential::unified_exchange_components`
/// returns, not a deferral.
///
/// # What this is NOT
///
/// It is the DIRECT channel only. The production exchange carries a second
/// piece, the dynamic-`λ(q)` level-shift response (`lambda_response_fock`,
/// the VSH leg), whose coefficient is the stage's `λ`-adjoint — a QUADRATIC
/// form in the density slot. Its non-collinear form is the same spin ring
/// `Σ_{στ}` as here, but `kfock_unified_with_adjoint` exposes the adjoint only
/// for one real matrix at a time, so the spin-OFF-DIAGONAL ring
/// `B(P^{αβ}, P^{βα})` cannot be assembled through the current API.
/// [`noncollinear_spinor_focks`] therefore refuses a genuinely non-collinear
/// density and names that, rather than shipping a Fock with one channel
/// silently missing.
///
/// # Errors
///
/// Mis-shaped density blocks; any error from the stage map.
pub fn noncollinear_exchange(
    potential: &GeneratedSccPotential,
    shell_charges: &[f64],
    density: &SpinBlockDensity,
    pairing: ExchangePairing,
) -> Result<Option<NoncollinearExchange>> {
    density.validate_shapes()?;
    let Some(raw) = potential.unified_exchange_kernel_inputs(shell_charges) else {
        return Ok(None);
    };
    let inputs = StageInputs {
        overlap: &potential.overlap,
        ao_shell: &potential.ao_shell,
        g_shell: &raw.g_shell,
        k_atom: &raw.k_atom,
        shell_lambda: &raw.shell_lambda,
        ri: &raw.ri,
        ao_atom: &raw.ao_atom,
    };
    let n = density.nao();
    let blocks = [[&density.aa, &density.ab], [&density.ba, &density.bb]];
    let mut staged = Vec::with_capacity(4);
    for row in blocks.iter() {
        for block in row.iter() {
            staged.push(stage_complex(&inputs, block)?);
        }
    }
    let staged_at = |s: usize, t: usize| -> &ComplexBlock { &staged[2 * s + t] };
    let nshell = potential.reference_shell_populations.len();
    let natom = raw.k_atom.nrows();
    let mut kernel_adjoints = NoncollinearKernelAdjoints::zeros(nshell, natom);
    let mut energy = 0.0;
    for s in 0..2 {
        for t in 0..2 {
            let p_st = blocks[s][t];
            let (first, _) = match pairing {
                // ring: tr(P^{στ} stage[P^{τσ}]) = ⟨(P^{στ})ᵀ, stage[P^{τσ}]⟩_F
                ExchangePairing::ChainTrace => {
                    add_stage_kernel_adjoints_re(
                        &inputs,
                        &transposed(p_st),
                        blocks[t][s],
                        -0.125,
                        &mut kernel_adjoints,
                    )?;
                    complex_chain_trace(p_st, staged_at(t, s))?
                }
                // Frobenius: tr((P^{στ})ᵀ stage[P^{στ}]) = ⟨P^{στ}, stage[P^{στ}]⟩_F
                // — the WRONG reading, kept so the gate can measure it.
                ExchangePairing::Frobenius => {
                    add_stage_kernel_adjoints_re(
                        &inputs,
                        p_st,
                        p_st,
                        -0.125,
                        &mut kernel_adjoints,
                    )?;
                    complex_chain_trace(&transposed(p_st), staged_at(s, t))?
                }
            };
            // The reality-respecting partner,
            // `tr(P^{στ} (stage[P^{στ}])†) = ⟨P^{στ}, stage[conj(P^{στ})]⟩_F`
            // (using `stage[Y]* = stage[Y*]`, theory 15.4's C-linearity).
            add_stage_kernel_adjoints_re(
                &inputs,
                p_st,
                &conjugated(p_st),
                -0.125,
                &mut kernel_adjoints,
            )?;
            let (second, _) = complex_chain_trace(p_st, &dagger(staged_at(s, t)))?;
            energy += -0.125 * (first + second);
        }
    }
    let lambda_response_fock = lambda_level_shift_fock(
        potential,
        &raw.rep,
        &kernel_adjoints.lambda,
        &kernel_adjoints.ri,
    )?;
    let mut fock = SpinBlockOperator::zeros(n);
    for s in 0..2 {
        for t in 0..2 {
            let x = blocks[s][t];
            let xd = dagger(x);
            let stage_x = staged_at(s, t);
            let adjoint_x = stage_adjoint_complex(&inputs, x)?;
            let stage_xd = stage_complex(&inputs, &xd)?;
            let adjoint_xd = stage_adjoint_complex(&inputs, &xd)?;
            let mut block = ComplexBlock::zeros(n);
            for (term, conjugated) in [
                (stage_x.clone(), false),
                (adjoint_x, false),
                (stage_xd, true),
                (adjoint_xd, true),
            ] {
                let contribution = if conjugated { dagger(&term) } else { term };
                block.re.add_assign(&contribution.re)?;
                block.im.add_assign(&contribution.im)?;
            }
            let block = ComplexBlock {
                re: block.re.scaled(-0.125),
                im: block.im.scaled(-0.125),
            };
            match (s, t) {
                (0, 0) => fock.aa = block,
                (0, 1) => fock.ab = block,
                (1, 0) => fock.ba = block,
                _ => fock.bb = block,
            }
        }
    }
    Ok(Some(NoncollinearExchange {
        energy,
        fock,
        lambda_response_fock,
        kernel_adjoints,
        pairing,
    }))
}

/// The dynamic-`λ(q)` LEVEL-SHIFT Fock built from a `λ`/`ri` adjoint pair.
///
/// This mirrors the tail of `GeneratedSccPotential::unified_exchange_components`
/// exactly — `ri_a = λ_aa/(2(2l+1))` is folded into the `λ` adjoint, the base
/// (charge-independent) `λ` and `k_q` are shell-reduced through the same `rep`
/// map, `dynamic_ofx_lambda_response_potential` differentiates
/// `λ_ab(q) = base_ab (1 − ½(q_a k_a + q_b k_b))`, and the resulting shell
/// potential goes through the production AO map. It lives here rather than in
/// `integrals::potential` only because that file is not this stage's to edit;
/// the gate
/// `the_noncollinear_lambda_response_reduces_to_the_uhf_swap` pins it against
/// production's own `lambda_response_fock`.
///
/// # Errors
///
/// Shape mismatches in the AO map.
fn lambda_level_shift_fock(
    potential: &GeneratedSccPotential,
    rep: &[usize],
    lambda_adjoint: &Matrix,
    ri_adjoint: &[f64],
) -> Result<Matrix> {
    let n = potential.overlap.nrows();
    let mut fock = Matrix::zeros(n, n);
    if crate::diagnostics::env_flag("DIAG_UNIFIED_NO_VSH") {
        return Ok(fock);
    }
    let (Some(base_lambda), Some(kq)) = (&potential.ofx_lambda, &potential.ofx_kq) else {
        return Ok(fock);
    };
    let nsh = potential.shells.len();
    let mut lambda_total_adjoint = lambda_adjoint.clone();
    for (shell_index, shell) in potential.shells.iter().enumerate() {
        let lang = shell.angular_momentum as f64;
        lambda_total_adjoint[(shell_index, shell_index)] +=
            ri_adjoint[shell_index] / (2.0 * (2.0 * lang + 1.0));
    }
    let mut base_shell_lambda = Matrix::zeros(nsh, nsh);
    for a in 0..nsh {
        for b in 0..nsh {
            base_shell_lambda[(a, b)] = base_lambda[(rep[a], rep[b])];
        }
    }
    let kq_shell: Vec<f64> = rep.iter().map(|&ao| kq[ao]).collect();
    let lambda_response =
        dynamic_ofx_lambda_response_potential(&lambda_total_adjoint, &base_shell_lambda, &kq_shell);
    add_shell_potential_to_ao(
        &mut fock,
        &potential.overlap,
        &potential.ao_shell,
        &lambda_response,
    )?;
    Ok(fock)
}

/// The density-dependent Fock `G^{στ}` and energy of a spinor density
/// (`F^{στ} = δ_{στ} h_core + G^{στ}`).
#[derive(Clone, Debug, PartialEq)]
pub struct NoncollinearFockTerms {
    /// `G^{στ}`.
    pub fock: SpinBlockOperator,
    /// The density-dependent electronic energy (SCC + exchange + spin) in
    /// Hartree — the `energy` of `build_generated_unrestricted_focks_impl`
    /// BEFORE its `h0_energy` is added.
    pub energy: f64,
    /// `E_x^{NC}` alone (`2(E_α + E_β)` collinearly).
    pub exchange_energy: f64,
    /// `E_spin` alone.
    pub spin_energy: f64,
    /// `m⃗_l` per shell.
    pub magnetization: Vec<[f64; 3]>,
    /// `true` when the PRODUCTION (bit-identical) collinear branch ran.
    pub collinear_branch: bool,
    /// `max` over the Hermiticity conditions of [`Self::fock`] — MEASURED and
    /// reported, never imposed (design §9.3; the collinear branch inherits
    /// production's `symmetrize()`, the general branch imposes nothing).
    pub hermiticity_residual: f64,
}

/// `G^{στ}` and the density-dependent energy of an arbitrary Hermitian spinor
/// density.
///
/// Dispatches on [`SpinBlockDensity::is_exactly_collinear`]:
///
/// * EXACTLY collinear → the production f64 route, operation for operation
///   (`unrestricted_spin_g_focks`), so design §9.3 gate (i) is a bit-identity
///   and not an approximation;
/// * otherwise → the covariant route of theory 15.13–15.15 plus the `λ(q)`
///   level-shift leg of [`noncollinear_exchange`], with the production charge
///   Fock's own restricted exchange add/subtracted in the UHF operation order
///   (trap (a), route (ii)).
///
/// # Errors
///
/// [`NoncollinearExchangeRoute::StripExchangeFromChargeFock`]; mis-shaped
/// density blocks; any error from the SCC potential.
pub fn noncollinear_energy_and_focks(
    potential: &mut GeneratedSccPotential,
    density: &SpinBlockDensity,
    route: NoncollinearExchangeRoute,
) -> Result<NoncollinearFockTerms> {
    noncollinear_focks_with_core(potential, density, None, route)
}

/// The FULL spinor Fock `F^{στ} = δ_{στ} h_core + G^{στ}` and the energy.
///
/// `core` is `Some(h_core)` for the SCF and `None` for the `G`-only callers.
/// The distinction is NOT cosmetic: `run_unrestricted_scf_with_potential`
/// SEEDS its accumulator with `h_core` and symmetrizes the SUM, so a spinor
/// build that formed `G`, symmetrized it and added `h_core` afterwards differs
/// from production in the last two ULP of the converged Fock — measured
/// (2 ULP on `F^{αα}` of the water cation) before this parameter existed.
///
/// # Errors
///
/// As [`noncollinear_energy_and_focks`], plus a shape mismatch on `core`.
pub fn noncollinear_focks_with_core(
    potential: &mut GeneratedSccPotential,
    density: &SpinBlockDensity,
    core: Option<&Matrix>,
    route: NoncollinearExchangeRoute,
) -> Result<NoncollinearFockTerms> {
    route.require_bit_identical_collinear_limit()?;
    density.validate_shapes()?;
    if let Some(core) = core {
        let n = density.nao();
        if core.nrows() != n || core.ncols() != n {
            return Err(GxtbError::DimensionMismatch {
                context: "non-collinear Fock core Hamiltonian".to_string(),
                expected: format!("{n}x{n}"),
                actual: format!("{}x{}", core.nrows(), core.ncols()),
            });
        }
    }
    if density.is_exactly_collinear() {
        collinear_energy_and_focks(potential, density, core)
    } else {
        general_energy_and_focks(potential, density, core)
    }
}

/// `core.clone() + g` when a core is given, `g.clone()` otherwise — the two
/// accumulator seeds production uses (`h_core.clone()` in the SCF driver,
/// `breakdown.fock.clone()` in `unrestricted_spin_g_focks`).
fn seeded_accumulator(core: Option<&Matrix>, g: &Matrix) -> Result<Matrix> {
    match core {
        Some(core) => {
            let mut fock = core.clone();
            fock.add_assign(g)?;
            Ok(fock)
        }
        None => Ok(g.clone()),
    }
}

/// The PRODUCTION collinear route: `unrestricted_spin_g_focks`'s operation
/// sequence verbatim, with the spin term supplied by the SPINOR routine (the
/// one substitution, and the thing the bit-identity gate actually tests).
fn collinear_energy_and_focks(
    potential: &mut GeneratedSccPotential,
    density: &SpinBlockDensity,
    core: Option<&Matrix>,
) -> Result<NoncollinearFockTerms> {
    let alpha_density = &density.aa.re;
    let beta_density = &density.bb.re;
    let mut total_density = alpha_density.clone();
    total_density.add_assign(beta_density)?;
    let variables = potential.scc_variables_from_density(&total_density)?;
    let breakdown = potential.nonlinear_energy_and_fock_inner_with_variables(
        &total_density,
        &variables,
        false,
    )?;
    let mut energy = breakdown.energy;
    let mut exchange_energy = 0.0;
    let mut alpha_fock = seeded_accumulator(core, &breakdown.fock)?;
    let mut beta_fock = seeded_accumulator(core, &breakdown.fock)?;
    if let (Some(total_exchange), Some(alpha_exchange), Some(beta_exchange)) = (
        potential.unified_exchange_components(&total_density, &variables.shell_charges)?,
        potential.unified_exchange_components(alpha_density, &variables.shell_charges)?,
        potential.unified_exchange_components(beta_density, &variables.shell_charges)?,
    ) {
        exchange_energy = 2.0 * (alpha_exchange.energy + beta_exchange.energy);
        energy += 2.0 * (alpha_exchange.energy + beta_exchange.energy) - total_exchange.energy;
        alpha_fock.add_scaled_assign(&total_exchange.direct_fock, -1.0)?;
        beta_fock.add_scaled_assign(&total_exchange.direct_fock, -1.0)?;
        alpha_fock.add_scaled_assign(&alpha_exchange.direct_fock, 2.0)?;
        beta_fock.add_scaled_assign(&beta_exchange.direct_fock, 2.0)?;
        let mut common_lambda_response = alpha_exchange.lambda_response_fock.clone();
        common_lambda_response.add_assign(&beta_exchange.lambda_response_fock)?;
        alpha_fock.add_scaled_assign(&total_exchange.lambda_response_fock, -1.0)?;
        beta_fock.add_scaled_assign(&total_exchange.lambda_response_fock, -1.0)?;
        alpha_fock.add_scaled_assign(&common_lambda_response, 2.0)?;
        beta_fock.add_scaled_assign(&common_lambda_response, 2.0)?;
    }
    let mut spinor = SpinBlockOperator::zeros(alpha_fock.nrows());
    let mut spin_energy = 0.0;
    let mut magnetization = Vec::new();
    if let Some(spin) = noncollinear_spin_energy_and_fock(potential, density)? {
        spin_energy = spin.energy;
        energy += spin.energy;
        magnetization = spin.magnetization;
        alpha_fock.add_assign(&spin.fock.aa.re)?;
        beta_fock.add_assign(&spin.fock.bb.re)?;
        spinor.ab = spin.fock.ab;
        spinor.ba = spin.fock.ba;
    }
    alpha_fock.symmetrize();
    beta_fock.symmetrize();
    spinor.aa = ComplexBlock::real(alpha_fock);
    spinor.bb = ComplexBlock::real(beta_fock);
    let hermiticity_residual = spinor.hermiticity_residual();
    Ok(NoncollinearFockTerms {
        fock: spinor,
        energy,
        exchange_energy,
        spin_energy,
        magnetization,
        collinear_branch: true,
        hermiticity_residual,
    })
}

/// The COVARIANT route (theory 15.13–15.15 plus §15.3(f)) on a genuinely
/// non-collinear density.
///
/// ```text
///   F^{στ} = δ_{στ}( F^charge[n] − K[n] − resp[n] )   (trap (a), route (ii))
///          + K^{NC}[P^{στ}] + δ_{στ} resp^{NC}[P]
///          + F_spin^{στ}
///   E      = E^charge[n] − E^R[n] + E_x^{NC}[P] + E_spin[P]
/// ```
///
/// `n = P^{αα} + P^{ββ}` drives every charge term unchanged (design §9.3), and
/// `−K[n] − resp[n]` removes exactly the restricted exchange the production
/// charge Fock already carries — the double-counting trap. Nothing is
/// symmetrized: [`NoncollinearFockTerms::hermiticity_residual`] MEASURES what
/// the assembly produced.
fn general_energy_and_focks(
    potential: &mut GeneratedSccPotential,
    density: &SpinBlockDensity,
    core: Option<&Matrix>,
) -> Result<NoncollinearFockTerms> {
    let charge_density = density.charge_density()?;
    let variables = potential.scc_variables_from_density(&charge_density)?;
    let breakdown = potential.nonlinear_energy_and_fock_inner_with_variables(
        &charge_density,
        &variables,
        false,
    )?;
    let mut energy = breakdown.energy;
    let mut diagonal = seeded_accumulator(core, &breakdown.fock)?;
    if let Some(total_exchange) =
        potential.unified_exchange_components(&charge_density, &variables.shell_charges)?
    {
        energy -= total_exchange.energy;
        diagonal.add_scaled_assign(&total_exchange.direct_fock, -1.0)?;
        diagonal.add_scaled_assign(&total_exchange.lambda_response_fock, -1.0)?;
    }
    let exchange = noncollinear_exchange(
        potential,
        &variables.shell_charges,
        density,
        ExchangePairing::ChainTrace,
    )?;
    let mut exchange_energy = 0.0;
    if let Some(exchange) = &exchange {
        exchange_energy = exchange.energy;
        energy += exchange.energy;
        diagonal.add_assign(&exchange.lambda_response_fock)?;
    }
    let n = diagonal.nrows();
    let mut spinor = SpinBlockOperator::zeros(n);
    spinor.aa = ComplexBlock::real(diagonal.clone());
    spinor.bb = ComplexBlock::real(diagonal);
    if let Some(exchange) = &exchange {
        for (mine, add) in [
            (&mut spinor.aa, &exchange.fock.aa),
            (&mut spinor.ab, &exchange.fock.ab),
            (&mut spinor.ba, &exchange.fock.ba),
            (&mut spinor.bb, &exchange.fock.bb),
        ] {
            mine.re.add_assign(&add.re)?;
            mine.im.add_assign(&add.im)?;
        }
    }
    let mut spin_energy = 0.0;
    let mut magnetization = Vec::new();
    if let Some(spin) = noncollinear_spin_energy_and_fock(potential, density)? {
        spin_energy = spin.energy;
        energy += spin.energy;
        magnetization = spin.magnetization;
        for (mine, add) in [
            (&mut spinor.aa, &spin.fock.aa),
            (&mut spinor.ab, &spin.fock.ab),
            (&mut spinor.ba, &spin.fock.ba),
            (&mut spinor.bb, &spin.fock.bb),
        ] {
            mine.re.add_assign(&add.re)?;
            mine.im.add_assign(&add.im)?;
        }
    }
    let hermiticity_residual = spinor.hermiticity_residual();
    Ok(NoncollinearFockTerms {
        fock: spinor,
        energy,
        exchange_energy,
        spin_energy,
        magnetization,
        collinear_branch: false,
        hermiticity_residual,
    })
}

/// The FULL spinor Fock `F^{στ}` of a spin-block density — the `G^{στ}` of
/// [`noncollinear_energy_and_focks`] (`F = δ_{στ} h_core + G^{στ}`).
///
/// # The double-counting trap (theory §15.2), handled
///
/// The production `F^charge[n]` ALREADY contains the restricted exchange
/// `K[n]`, so design §9.3's written form `δ_{στ}F^charge[n] + … + K_x[P^{στ}]`
/// double counts. Both branches take route (ii): the collinear one keeps the
/// production charge Fock and adds/subtracts in EXACTLY the UHF operation
/// order (`−K[P_tot] + 2K[P^σ]`, `−resp[P_tot] + 2(resp[P_α]+resp[P_β])`), so
/// the collinear limit is BIT-IDENTICAL to
/// `hessian::cpscf_uhf::unrestricted_spin_g_focks` rather than merely equal to
/// it; the general one subtracts `K[n] + resp[n]` and adds `K^{NC}[P^{στ}]`
/// and `resp^{NC}[P]`, the same functional written covariantly.
///
/// # Errors
///
/// [`NoncollinearExchangeRoute::StripExchangeFromChargeFock`] —
/// `InvalidInput`, it cannot satisfy the bit-identity gate; mis-shaped blocks.
pub fn noncollinear_spinor_focks(
    potential: &mut GeneratedSccPotential,
    density: &SpinBlockDensity,
    route: NoncollinearExchangeRoute,
) -> Result<SpinBlockOperator> {
    Ok(noncollinear_energy_and_focks(potential, density, route)?.fock)
}

// ---------------------------------------------------------------------------
// The spinor SCF (design §9.3 (the molecular noncollinear SCF)): the 2n complex pencil against S ⊗ 1₂
// ---------------------------------------------------------------------------

/// How the `2n` spinor levels are filled.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SpinorOccupation {
    /// Aufbau over the MERGED `2n` spinor spectrum — the only meaningful rule
    /// once `F^{αβ} ≠ 0`, because `S_z` is then not a good quantum number.
    Aufbau {
        /// Total electron count.
        electrons: usize,
    },
    /// `alpha_electrons` from the α block and `beta_electrons` from the β
    /// block. Defined ONLY while the Fock is EXACTLY spin-diagonal, and that
    /// restriction is what makes design §9.3 gate (i) a bit-identity: the two
    /// blocks then go through [`crate::scf::generalized_symmetric_eigen`] and
    /// [`crate::scf::spin_density_from_orbitals`], production's own calls, in
    /// production's order.
    FixedSz {
        /// α electrons.
        alpha_electrons: usize,
        /// β electrons.
        beta_electrons: usize,
    },
}

/// Which density functional the spinor SCF minimizes (theory §32.3).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SpinorFunctional {
    /// `E[P]`, the covariant spinor functional of theory §15 — the one the
    /// Spin-orbit coupling in the spinor Fock spinor SCF and every earlier non-collinear route use. Its
    /// exchange acts on the imaginary antisymmetric part of `P^{σσ}` through
    /// theory (15.32).
    Covariant,
    /// `E_TD[P] = E[Π_s P]` (theory (32.5)): the functional reads only the
    /// AO-transpose symmetric part of every spin block — the crate's TD
    /// convention `A − B = Δ` written as ONE functional, so that it governs
    /// the reference as well as the response (theory §32.3(b)). Identical to
    /// [`Self::Covariant`] on a real symmetric collinear density, where the
    /// SCF takes the same code path and is bit-identical.
    SymmetricPart,
}

/// The spinor MO coefficients of a diagonalization (theory §32.2, stage
/// The spinor dynamic polarizability).
#[derive(Clone, Debug, PartialEq)]
pub struct SpinorOrbitals {
    /// `Re C`, `2n × 2n`, SPIN-MAJOR rows (`I = σ·n + μ`), one column per
    /// spinor level in the order of the energies it was produced with.
    pub re: Matrix,
    /// `Im C`.
    pub im: Matrix,
    /// The occupied columns, ascending.
    pub occupied: Vec<usize>,
}

impl SpinorOrbitals {
    /// The unoccupied columns, ascending.
    pub fn virtuals(&self) -> Vec<usize> {
        let total = self.re.ncols();
        let mut occupied = vec![false; total];
        for &column in &self.occupied {
            if column < total {
                occupied[column] = true;
            }
        }
        (0..total).filter(|&column| !occupied[column]).collect()
    }

    /// `C` as one complex matrix.
    pub fn to_complex(&self) -> Mat<c64> {
        Mat::from_fn(self.re.nrows(), self.re.ncols(), |row, column| {
            c64::new(self.re[(row, column)], self.im[(row, column)])
        })
    }

    /// `P = C_O C_O†` in spin blocks — the density these orbitals carry.
    pub fn density(&self) -> SpinBlockDensity {
        self.density_from_bands(self.occupied.iter().map(|&band| (band, 1.0)))
    }

    /// Ensemble AO density from occupations aligned with all spinor columns.
    pub(crate) fn density_with_occupations(&self, occupations: &[f64]) -> SpinBlockDensity {
        self.density_from_bands(
            occupations
                .iter()
                .copied()
                .enumerate()
                .filter(|(_, f)| *f != 0.0),
        )
    }

    fn density_from_bands(
        &self,
        bands: impl IntoIterator<Item = (usize, f64)>,
    ) -> SpinBlockDensity {
        let n = self.re.nrows() / 2;
        let mut density = SpinBlockDensity {
            aa: ComplexBlock::zeros(n),
            ab: ComplexBlock::zeros(n),
            ba: ComplexBlock::zeros(n),
            bb: ComplexBlock::zeros(n),
        };
        for (band, occupation) in bands {
            for s in 0..2 {
                for t in 0..2 {
                    let slot = match (s, t) {
                        (0, 0) => &mut density.aa,
                        (0, 1) => &mut density.ab,
                        (1, 0) => &mut density.ba,
                        _ => &mut density.bb,
                    };
                    for mu in 0..n {
                        let (cr, ci) = (self.re[(s * n + mu, band)], self.im[(s * n + mu, band)]);
                        for nu in 0..n {
                            let (dr, di) =
                                (self.re[(t * n + nu, band)], self.im[(t * n + nu, band)]);
                            slot.re[(mu, nu)] += occupation * (cr * dr + ci * di);
                            slot.im[(mu, nu)] += occupation * (ci * dr - cr * di);
                        }
                    }
                }
            }
        }
        density
    }
}

impl SpinorOccupation {
    /// Total electron count.
    pub fn electrons(&self) -> usize {
        match *self {
            Self::Aufbau { electrons } => electrons,
            Self::FixedSz {
                alpha_electrons,
                beta_electrons,
            } => alpha_electrons + beta_electrons,
        }
    }
}

/// Everything the spinor SCF needs besides the SCC potential.
#[derive(Clone, Debug, PartialEq)]
pub struct NoncollinearScfInput {
    /// Spin-free core Hamiltonian; the spinor core is `h_core ⊗ 1₂`.
    pub h_core: Matrix,
    /// AO overlap; the spinor metric is `S ⊗ 1₂` (LABORATORY frame — see
    /// [`RotatingFrameOverlap`] for why that is not the rotating-frame form).
    pub overlap: Matrix,
    /// Filling rule.
    pub occupation: SpinorOccupation,
    /// Starting density. There is no internal guess: a non-collinear SCF has
    /// many basins and picking one silently would make every reported energy
    /// unattributable.
    pub initial: SpinBlockDensity,
    /// Which side of trap (a) the Fock is built on.
    pub route: NoncollinearExchangeRoute,
}

/// A converged (or reported-unconverged) spinor SCF, with the design §2.2
/// reporting contract.
#[derive(Clone, Debug, PartialEq)]
pub struct NoncollinearScfResult {
    /// The converged spinor density.
    pub density: SpinBlockDensity,
    /// The FULL spinor Fock at that density (`h_core ⊗ 1₂ + G^{στ}`).
    pub fock: SpinBlockOperator,
    /// Electronic energy `Tr(h_core n) + E[P]`, Hartree.
    pub energy_electronic: f64,
    /// The `2n` spinor levels, ascending.
    pub orbital_energies: Vec<f64>,
    /// The spinor MO coefficients of the final diagonalization, column `j`
    /// belonging to `orbital_energies[j]` (theory §32.2).
    pub orbitals: SpinorOrbitals,
    /// Finite-temperature occupations of the same spectrum, when requested.
    pub thermal: Option<SpinorFermiState>,
    /// Spinor energies and occupations on a periodic calculation's full k grid.
    pub bands: Option<SpinorBands>,
    /// The functional the SCF minimized (theory §32.3).
    pub functional: SpinorFunctional,
    /// `m⃗_l` per shell at the converged density.
    pub magnetization: Vec<[f64; 3]>,
    /// `E_x^{NC}` at the converged density.
    pub exchange_energy: f64,
    /// `E_spin` at the converged density.
    pub spin_energy: f64,
    /// Cycles run.
    pub cycles: usize,
    /// Whether design §2.2's three tolerances were all met.
    pub converged: bool,
    /// Per-cycle report.
    pub history: Vec<ScfCycleInfo>,
    /// `max` over the Hermiticity conditions of [`Self::fock`] — ASSERTED by
    /// the caller, never imposed here.
    pub fock_hermiticity_residual: f64,
    /// The same for the density.
    pub density_hermiticity_residual: f64,
    /// `max |P^{αβ}|` — the NON-VACUITY handle: a "non-collinear" SCF that
    /// converged back onto the collinear manifold reports it here rather than
    /// letting a rotation-invariance gate pass on a collinear state.
    pub transverse_density_max_abs: f64,
    /// Whether the last Fock build took the PRODUCTION collinear branch.
    pub collinear_branch: bool,
    /// design §2.2 warnings, verbatim.
    pub warnings: Vec<String>,
    /// The stability of the converged point, when
    /// [`ScfOptions::follow_spinor_instabilities`] asked for it.
    pub stability: Option<SpinorStability>,
    /// Where the numbers came from.
    pub provenance: Provenance,
}

/// The local stability of a converged spinor reference against every complex
/// orbital rotation (and occupation change at a finite temperature).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SpinorStability {
    /// Lowest eigenvalue of the second variation: Hartree at zero temperature,
    /// dimensionless (one plus the kernel in the Fermi metric) at a finite one.
    pub lowest_curvature: f64,
    /// Instabilities followed to a lower stationary point.
    pub descents: usize,
}

/// Fermi occupation and entropy of a spinor spectrum with unit band capacity.
#[derive(Clone, Debug, PartialEq)]
pub struct SpinorFermiState {
    /// Electronic thermal energy in Hartree.
    pub kt: f64,
    /// One electron probability per spinor energy.
    pub occupations: Vec<f64>,
    /// Chemical potential in Hartree, absent for a full or empty spectrum.
    pub chemical_potential: Option<f64>,
    /// Negative electronic entropy times temperature in Hartree.
    pub negative_entropy_hartree: f64,
}

/// One spinor spectrum per k point in the declared primitive Brillouin zone.
#[derive(Clone, Debug, PartialEq)]
pub struct SpinorBands {
    /// Reciprocal positions and weights on the full mesh.
    pub kpoints: Vec<crate::periodic::kpoints::KPoint>,
    /// Band energies in Hartree.
    pub energies: Vec<Vec<f64>>,
    /// Occupations in `[0, 1]` for each band and k point.
    pub occupations: Vec<Vec<f64>>,
}

impl SpinBlockDensity {
    /// `P ← ½(P + P†)`, blockwise
    /// `P^{στ} ← ½(P^{στ} + (P^{τσ})†)`.
    ///
    /// On the collinear manifold this is [`Matrix::symmetrize`] on the two
    /// real diagonal blocks — production's own call, in production's order —
    /// and every other block stays an EXACT zero (`½(0 ± 0) = 0`), which is
    /// what keeps the SCF's mixing step bit-identical to the UHF driver's.
    pub fn hermitize(&mut self) {
        self.aa.re.symmetrize();
        self.bb.re.symmetrize();
        for block in [&mut self.aa.im, &mut self.bb.im] {
            let n = block.nrows();
            for i in 0..n {
                for j in (i + 1)..n {
                    let avg = 0.5 * (block[(i, j)] - block[(j, i)]);
                    block[(i, j)] = avg;
                    block[(j, i)] = -avg;
                }
                block[(i, i)] = 0.0;
            }
        }
        let n = self.nao();
        for i in 0..n {
            for j in 0..n {
                let re = 0.5 * (self.ab.re[(i, j)] + self.ba.re[(j, i)]);
                let im = 0.5 * (self.ab.im[(i, j)] - self.ba.im[(j, i)]);
                self.ab.re[(i, j)] = re;
                self.ab.im[(i, j)] = im;
                self.ba.re[(j, i)] = re;
                self.ba.im[(j, i)] = -im;
            }
        }
    }

    /// `(1 − d)·P + d·target`, then [`Self::hermitize`].
    pub(crate) fn max_difference(&self, other: &Self) -> f64 {
        [
            (&self.aa, &other.aa),
            (&self.ab, &other.ab),
            (&self.ba, &other.ba),
            (&self.bb, &other.bb),
        ]
        .into_iter()
        .flat_map(|(a, b)| [(a.re.data(), b.re.data()), (a.im.data(), b.im.data())])
        .flat_map(|(a, b)| a.iter().zip(b))
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f64, f64::max)
    }

    fn mixed_with(&self, target: &SpinBlockDensity, damping: f64) -> Result<SpinBlockDensity> {
        let blend = |mine: &ComplexBlock, other: &ComplexBlock| -> Result<ComplexBlock> {
            let mut re = mine.re.scaled(1.0 - damping);
            re.add_scaled_assign(&other.re, damping)?;
            let mut im = mine.im.scaled(1.0 - damping);
            im.add_scaled_assign(&other.im, damping)?;
            Ok(ComplexBlock { re, im })
        };
        let mut next = SpinBlockDensity {
            aa: blend(&self.aa, &target.aa)?,
            ab: blend(&self.ab, &target.ab)?,
            ba: blend(&self.ba, &target.ba)?,
            bb: blend(&self.bb, &target.bb)?,
        };
        next.hermitize();
        Ok(next)
    }
}

impl SpinBlockOperator {
    /// `true` when every off-diagonal spin block and every imaginary part is
    /// EXACTLY zero — the manifold on which the REAL production eigensolver is
    /// the one that must run.
    pub fn is_exactly_collinear(&self) -> bool {
        let zero = |m: &Matrix| m.data().iter().all(|v| *v == 0.0);
        zero(&self.ab.re)
            && zero(&self.ab.im)
            && zero(&self.ba.re)
            && zero(&self.ba.im)
            && zero(&self.aa.im)
            && zero(&self.bb.im)
    }
}

/// The spinor RMS with production's `pair_rms` NORMALIZATION (`2·nao²`, i.e.
/// per spin channel per AO pair).
///
/// The blocks are visited `αα, αβ, βα, ββ` with `re` before `im`, so on the
/// collinear manifold the running sum sees exactly `‖X_α‖² then ‖X_β‖²` with
/// exact zeros interleaved — and `x + 0.0 == x` in IEEE-754, so the value is
/// bit-identical to `scf::pair_rms(X_α, X_β)`. Using the `2n×2n` count
/// `(2·nao)²` instead would divide by 4 nao² and silently change both the
/// adaptive damping and the stop rule relative to the UHF driver.
fn spinor_pair_rms(blocks: [&ComplexBlock; 4], nao: usize) -> f64 {
    let mut sum = 0.0;
    for block in [
        &blocks[0].re,
        &blocks[0].im,
        &blocks[1].re,
        &blocks[1].im,
        &blocks[2].re,
        &blocks[2].im,
        &blocks[3].re,
        &blocks[3].im,
    ] {
        for value in block.data() {
            sum += value * value;
        }
    }
    let len = 2 * nao * nao;
    if len == 0 {
        0.0
    } else {
        (sum / len as f64).sqrt()
    }
}

/// `F P S − S P F` on the spinor object, blockwise with complex arithmetic.
fn spinor_commutator_residual(
    fock: &SpinBlockOperator,
    density: &SpinBlockDensity,
    overlap: &Matrix,
) -> Result<[ComplexBlock; 4]> {
    let f = [[&fock.aa, &fock.ab], [&fock.ba, &fock.bb]];
    let p = [[&density.aa, &density.ab], [&density.ba, &density.bb]];
    let n = overlap.nrows();
    let mut out = [
        ComplexBlock::zeros(n),
        ComplexBlock::zeros(n),
        ComplexBlock::zeros(n),
        ComplexBlock::zeros(n),
    ];
    for s in 0..2 {
        for t in 0..2 {
            let slot = &mut out[2 * s + t];
            for k in 0..2 {
                // (F P S)^{st} = Σ_k F^{sk} P^{kt} S
                let (re, im) = complex_matmul(f[s][k], p[k][t])?;
                slot.re.add_assign(&re.mul(overlap)?)?;
                slot.im.add_assign(&im.mul(overlap)?)?;
                // −(S P F)^{st} = −Σ_k S P^{sk} F^{kt}
                let (re, im) = complex_matmul(p[s][k], f[k][t])?;
                slot.re.add_scaled_assign(&overlap.mul(&re)?, -1.0)?;
                slot.im.add_scaled_assign(&overlap.mul(&im)?, -1.0)?;
            }
        }
    }
    Ok(out)
}

/// `(A·B)` for two complex blocks, returned as `(re, im)`.
fn complex_matmul(a: &ComplexBlock, b: &ComplexBlock) -> Result<(Matrix, Matrix)> {
    let mut re = a.re.mul(&b.re)?;
    re.add_scaled_assign(&a.im.mul(&b.im)?, -1.0)?;
    let mut im = a.re.mul(&b.im)?;
    im.add_assign(&a.im.mul(&b.re)?)?;
    Ok((re, im))
}

/// One spinor diagonalization: the eigenvalues (ascending), the aufbau
/// density they produce and the orbitals behind both.
struct SpinorSolution {
    energies: Vec<f64>,
    density: SpinBlockDensity,
    orbitals: SpinorOrbitals,
    thermal: Option<SpinorFermiState>,
    bands: Option<SpinorBands>,
}

fn spinor_eigen_with_temperature(
    fock: &SpinBlockOperator,
    overlap: &Matrix,
    occupation: SpinorOccupation,
    kt: f64,
    grid: Option<&BlochPencil>,
) -> Result<SpinorSolution> {
    if let Some(grid) = grid {
        return grid.solve(fock, occupation.electrons(), kt);
    }
    let mut solution = spinor_eigen(fock, overlap, occupation)?;
    if kt == 0.0 {
        return Ok(solution);
    }
    let electrons = occupation.electrons();
    let thermal = fill_thermal_spinors(&solution.energies, electrons, kt)?;
    solution.density = solution
        .orbitals
        .density_with_occupations(&thermal.occupations);
    solution.thermal = Some(thermal);
    Ok(solution)
}

fn fill_thermal_spinors(energies: &[f64], electrons: usize, kt: f64) -> Result<SpinorFermiState> {
    let dim = energies.len();
    let (occupations, chemical_potential) = if electrons == 0 || electrons == dim {
        (vec![f64::from(electrons == dim); dim], None)
    } else {
        let (occ, mu) = crate::scf::weighted_fermi_occupations_with_level(
            energies,
            &vec![1.0; dim],
            electrons as f64,
            kt,
        )?;
        let residual = (occ.iter().sum::<f64>() - electrons as f64).abs();
        if !mu.is_finite() || residual > 2.0e-12 * electrons.max(1) as f64 {
            return Err(GxtbError::InvalidInput(format!(
                "finite-temperature spinor electron-count residual {residual:.3e}"
            )));
        }
        (occ, Some(mu))
    };
    let negative_entropy_hartree = chemical_potential.map_or(0.0, |mu| {
        crate::scf::thermal::spectrum_entropy(energies, &occupations, mu, kt, false)
    });
    Ok(SpinorFermiState {
        kt,
        occupations,
        chemical_potential,
        negative_entropy_hartree,
    })
}

/// `F C = (S ⊗ 1₂) C ε` and the density of the occupied spinors.
///
/// EXACTLY spin-diagonal Fock + [`SpinorOccupation::FixedSz`] → the two real
/// `n × n` pencils through [`crate::scf::generalized_symmetric_eigen`], which
/// is the production f64 route and the reason gate (i) is a bit-identity.
/// Otherwise the `2n` complex Hermitian pencil through
/// [`crate::periodic::complex::generalized_hermitian_eigen`], with the spinor
/// index laid out SPIN-MAJOR (`I = σ·n + μ`).
fn spinor_eigen(
    fock: &SpinBlockOperator,
    overlap: &Matrix,
    occupation: SpinorOccupation,
) -> Result<SpinorSolution> {
    let n = overlap.nrows();
    if let SpinorOccupation::FixedSz {
        alpha_electrons,
        beta_electrons,
    } = occupation
    {
        if !fock.is_exactly_collinear() {
            return Err(GxtbError::InvalidInput(format!(
                "SpinorOccupation::FixedSz asks for a fixed S_z filling of a Fock that does not \
                 conserve S_z (max |F^{{alpha beta}}| = {:e}); use SpinorOccupation::Aufbau",
                fock.transverse_max_abs()
            )));
        }
        let alpha_eigen = crate::scf::generalized_symmetric_eigen(&fock.aa.re, overlap)?;
        let beta_eigen = crate::scf::generalized_symmetric_eigen(&fock.bb.re, overlap)?;
        let alpha_density =
            crate::scf::spin_density_from_orbitals(&alpha_eigen.vectors, alpha_electrons)?;
        let beta_density =
            crate::scf::spin_density_from_orbitals(&beta_eigen.vectors, beta_electrons)?;
        // The merged order: the SAME stable sort on the same keys as the
        // energies, so column j of the orbitals belongs to energies[j]
        // (theory §32.2).
        let mut levels: Vec<(f64, usize, usize)> = alpha_eigen
            .values
            .iter()
            .enumerate()
            .map(|(index, &value)| (value, 0usize, index))
            .chain(
                beta_eigen
                    .values
                    .iter()
                    .enumerate()
                    .map(|(index, &value)| (value, 1usize, index)),
            )
            .collect();
        levels.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
        let energies: Vec<f64> = levels.iter().map(|level| level.0).collect();
        let mut re = Matrix::zeros(2 * n, 2 * n);
        let mut occupied = Vec::with_capacity(alpha_electrons + beta_electrons);
        for (column, &(_, spin, index)) in levels.iter().enumerate() {
            let vectors = if spin == 0 {
                &alpha_eigen.vectors
            } else {
                &beta_eigen.vectors
            };
            for mu in 0..n {
                re[(spin * n + mu, column)] = vectors[(mu, index)];
            }
            let filled = if spin == 0 {
                alpha_electrons
            } else {
                beta_electrons
            };
            if index < filled {
                occupied.push(column);
            }
        }
        return Ok(SpinorSolution {
            energies,
            density: SpinBlockDensity::from_collinear(&alpha_density, &beta_density)?,
            orbitals: SpinorOrbitals {
                re,
                im: Matrix::zeros(2 * n, 2 * n),
                occupied,
            },
            thermal: None,
            bands: None,
        });
    }
    let electrons = occupation.electrons();
    if electrons > 2 * n {
        return Err(GxtbError::InvalidInput(format!(
            "{electrons} electrons cannot fit into {} spinor levels",
            2 * n
        )));
    }
    let dim = 2 * n;
    let mut hamiltonian = Mat::<c64>::zeros(dim, dim);
    let mut metric = Mat::<c64>::zeros(dim, dim);
    let blocks = [[&fock.aa, &fock.ab], [&fock.ba, &fock.bb]];
    for s in 0..2 {
        for t in 0..2 {
            let block = blocks[s][t];
            for mu in 0..n {
                for nu in 0..n {
                    hamiltonian[(s * n + mu, t * n + nu)] =
                        c64::new(block.re[(mu, nu)], block.im[(mu, nu)]);
                }
            }
        }
        for mu in 0..n {
            for nu in 0..n {
                metric[(s * n + mu, s * n + nu)] = c64::new(overlap[(mu, nu)], 0.0);
            }
        }
    }
    let eigen = generalized_hermitian_eigen(&hamiltonian, &metric)?;
    let mut density = SpinBlockDensity {
        aa: ComplexBlock::zeros(n),
        ab: ComplexBlock::zeros(n),
        ba: ComplexBlock::zeros(n),
        bb: ComplexBlock::zeros(n),
    };
    // `P^{στ}_{μν} = Σ_{k<N} C_{(σμ)k} conj(C_{(τν)k})`.
    for band in 0..electrons {
        for s in 0..2 {
            for t in 0..2 {
                for mu in 0..n {
                    let c = eigen.vectors[(s * n + mu, band)];
                    for nu in 0..n {
                        let d = eigen.vectors[(t * n + nu, band)];
                        let re = c.re * d.re + c.im * d.im;
                        let im = c.im * d.re - c.re * d.im;
                        let slot = match (s, t) {
                            (0, 0) => &mut density.aa,
                            (0, 1) => &mut density.ab,
                            (1, 0) => &mut density.ba,
                            _ => &mut density.bb,
                        };
                        slot.re[(mu, nu)] += re;
                        slot.im[(mu, nu)] += im;
                    }
                }
            }
        }
    }
    let mut re = Matrix::zeros(dim, dim);
    let mut im = Matrix::zeros(dim, dim);
    for row in 0..dim {
        for column in 0..dim {
            let value = eigen.vectors[(row, column)];
            re[(row, column)] = value.re;
            im[(row, column)] = value.im;
        }
    }
    let orbitals = SpinorOrbitals {
        re,
        im,
        occupied: (0..electrons).collect(),
    };
    Ok(SpinorSolution {
        energies: eigen.values,
        density,
        orbitals,
        thermal: None,
        bands: None,
    })
}

/// The adaptive-damping rule of `scf::effective_scf_damping`, reproduced
/// arithmetic for arithmetic (it is private to `scf` and this SCF has to make
/// the SAME step to reduce to the UHF driver bit for bit).
fn effective_damping(options: &ScfOptions, residual_rms: f64) -> f64 {
    if !options.adaptive_damping {
        return options.damping;
    }
    let mut damping = options.damping;
    if residual_rms > 1.0e-1 {
        damping = damping.min(0.10);
    } else if residual_rms > 1.0e-2 {
        damping = damping.min(0.20);
    }
    damping.max(options.damping_min).min(options.damping_max)
}

/// The NON-COLLINEAR (spinor) SCF: the `2n` complex pencil against `S ⊗ 1₂`
/// (design §9.3 (the molecular noncollinear SCF), theory §15.5 "solver consequence").
///
/// # What makes the collinear limit a BIT-IDENTITY and not an approximation
///
/// Every step has an exactly-collinear branch that IS the production call:
/// the Fock through [`noncollinear_energy_and_focks`]'s collinear route, the
/// eigenproblem through [`crate::scf::generalized_symmetric_eigen`] on the two
/// real blocks, the density through
/// [`crate::scf::spin_density_from_orbitals`], the mixing through
/// [`Matrix::symmetrize`], and the two RMS metrics through
/// `spinor_pair_rms`, whose normalization is production's `pair_rms`. The
/// loop itself mirrors `scf::run_unrestricted_scf_with_potential` step for
/// step. Gated by
/// `the_collinear_spinor_scf_is_bit_identical_to_the_uhf_driver`.
///
/// # Errors
///
/// * `diis_size > 1` or a non-zero `level_shift` — [`GxtbError::InvalidInput`]
///   (design §15(h2)): both are statements about the SETTINGS the caller passed,
///   and both name the setting that works in the same sentence, so the run is
///   one keyword away from succeeding. Production's DIIS is a PER-SPIN mixer
///   and a joint spinor window is a different trajectory, which would break
///   the very gate this routine exists to satisfy — a reason to decline the
///   setting, not a roadmap gap: neither a joint spinor DIIS window nor a
///   spinor level shift is a deliverable of design §9.3's molecular noncollinear SCF (the molecular
///   non-collinear SCF and its five gates), so a stage-named
///   `NotImplemented` would claim an ownership no stage has, and "not
///   implemented" would be false about a crate that implements both mixers;
/// * shape mismatches, a zero `max_cycles`, an over-filled shell —
///   `InvalidInput`;
/// * [`NoncollinearExchangeRoute::StripExchangeFromChargeFock`].
pub fn run_noncollinear_scf(
    input: &NoncollinearScfInput,
    potential: &mut GeneratedSccPotential,
    options: &ScfOptions,
) -> Result<NoncollinearScfResult> {
    run_noncollinear_scf_impl(
        input,
        potential,
        options,
        None,
        None,
        SpinorFunctional::Covariant,
        0.0,
    )
}

/// [`run_noncollinear_scf`] in a CONSTANT external spinor field: `field` is
/// added to the spinor Fock at every cycle (and at the exit rebuild) and its
/// energy `Σ_{στ} Re Tr(P^{στ} field^{τσ})` to the electronic energy.
///
/// A minimal seam added for the magnon finite-field oracle (design §9.3 gate
/// (ii), `spin::magnon`): a transverse shell field on the `βα`/`αβ` blocks
/// plus a longitudinal Zeeman gap on the diagonal blocks turns the singular
/// `q = 0` transverse response into a well-posed finite-field SCF. With
/// `field = 0` this is bit-identical to [`run_noncollinear_scf`] (the same
/// code path with the additions skipped).
///
/// # Errors
///
/// As [`run_noncollinear_scf`], plus [`GxtbError::DimensionMismatch`] for a
/// field whose blocks are not `n × n`.
pub fn run_noncollinear_scf_with_field(
    input: &NoncollinearScfInput,
    potential: &mut GeneratedSccPotential,
    options: &ScfOptions,
    field: &SpinBlockOperator,
) -> Result<NoncollinearScfResult> {
    require_field_shape(input, field)?;
    run_noncollinear_scf_impl(
        input,
        potential,
        options,
        Some(field),
        None,
        SpinorFunctional::Covariant,
        0.0,
    )
}

/// [`run_noncollinear_scf_with_field`] with the minimized functional chosen
/// (theory §32.3): [`SpinorFunctional::SymmetricPart`] builds every Fock as
/// `Π_s F[Π_s P]` and every energy as `E[Π_s P]` — the reference of the
/// magneto-optical response (the spinor dynamic polarizability). The external `field` (for example
/// `s·H_SO`) is a one-electron operator, not part of the functional, and is
/// added unprojected. On an exactly collinear density both functionals take
/// the SAME code path, so the collinear limit is bit-identical to
/// [`run_noncollinear_scf_with_field`]; `field = None` is the zero field.
///
/// # Errors
/// As [`run_noncollinear_scf_with_field`].
pub fn run_noncollinear_scf_with_functional(
    input: &NoncollinearScfInput,
    potential: &mut GeneratedSccPotential,
    options: &ScfOptions,
    field: Option<&SpinBlockOperator>,
    functional: SpinorFunctional,
) -> Result<NoncollinearScfResult> {
    if let Some(field) = field {
        require_field_shape(input, field)?;
    }
    run_noncollinear_scf_impl(input, potential, options, field, None, functional, 0.0)
}

/// An external spinor field must be `n × n` in every block.
fn require_field_shape(input: &NoncollinearScfInput, field: &SpinBlockOperator) -> Result<()> {
    let n = input.h_core.nrows();
    for block in [&field.aa, &field.ab, &field.ba, &field.bb] {
        if block.re.nrows() != n || block.re.ncols() != n || block.im.nrows() != n {
            return Err(GxtbError::DimensionMismatch {
                context: "non-collinear SCF external spinor field".to_string(),
                expected: format!("{n}x{n} blocks"),
                actual: format!("{}x{}", block.re.nrows(), block.re.ncols()),
            });
        }
    }
    Ok(())
}

/// The Fock terms of `density` under `functional` (theory (32.5)).
fn functional_focks(
    potential: &mut GeneratedSccPotential,
    density: &SpinBlockDensity,
    core: Option<&Matrix>,
    route: NoncollinearExchangeRoute,
    functional: SpinorFunctional,
) -> Result<NoncollinearFockTerms> {
    match functional {
        SpinorFunctional::Covariant => {
            noncollinear_focks_with_core(potential, density, core, route)
        }
        SpinorFunctional::SymmetricPart => {
            // On an exactly collinear density `Π_s P = P` and the collinear
            // Fock is exactly symmetric, so `Π_s` is the identity: the SAME
            // call, which keeps the collinear limit bit-identical.
            if density.is_exactly_collinear() {
                return noncollinear_focks_with_core(potential, density, core, route);
            }
            let projected = density.symmetric_part();
            let mut terms = noncollinear_focks_with_core(potential, &projected, core, route)?;
            terms.fock = terms.fock.symmetric_part();
            terms.hermiticity_residual = terms.fock.hermiticity_residual();
            Ok(terms)
        }
    }
}

/// [`run_noncollinear_scf`] CONSTRAINED to the generalized-translation sector
/// of a commensurate spiral (the symmetry-projected spinor SCF).
///
/// The seed and every iterate are projected with
/// [`SpiralSector::project`], so the SCF converges to the stationary point of
/// the energy RESTRICTED to the sector — which is `E(q_s)`. Without it a
/// commensurate spiral is a saddle and the iteration leaves; that departure
/// is what `lab_frame_spiral_energy` measures and refuses on.
///
/// The projector is the identity when the group is trivial (a `[1,1,1]`
/// replication, or `q_s = 0` on a translation-invariant density), so the
/// collinear and single-cell limits go through the SAME arithmetic as the
/// unprojected routine — which is what makes the bit-identity gate possible.
///
/// # Errors
/// Anything [`run_noncollinear_scf`] raises, plus a sector whose basis size
/// does not match the input.
pub fn run_noncollinear_scf_projected(
    input: &NoncollinearScfInput,
    potential: &mut GeneratedSccPotential,
    options: &ScfOptions,
    sector: &SpiralSector,
) -> Result<NoncollinearScfResult> {
    run_noncollinear_scf_impl(
        input,
        potential,
        options,
        None,
        Some(sector),
        SpinorFunctional::Covariant,
        0.0,
    )
}

/// `Σ_{στ} Re Tr(P^{στ} h^{τσ})` — the energy of a constant spinor operator
/// at a spinor density (the trace runs over the spin index as well).
///
/// This is the SAME routine [`run_noncollinear_scf_with_field`] adds to its
/// electronic energy, exposed so that a caller reporting `⟨h⟩` beside `E`
/// reports the number that is inside `E` (the spin–orbit driver,
/// `spin::spin_orbit_scf`).
///
/// # Errors
/// Mis-shaped blocks.
pub fn spinor_operator_energy(
    density: &SpinBlockDensity,
    operator: &SpinBlockOperator,
) -> Result<f64> {
    external_field_energy(density, operator)
}

/// The Aufbau spinor levels and density of a spinor Fock, for callers outside
/// this module (the force-theorem anisotropy driver, `spin::spin_orbit_scf`).
///
/// # Errors
/// As the spinor SCF's own diagonalization.
pub(crate) fn spinor_aufbau(
    fock: &SpinBlockOperator,
    overlap: &Matrix,
    occupation: SpinorOccupation,
) -> Result<(Vec<f64>, SpinBlockDensity)> {
    let solution = spinor_eigen(fock, overlap, occupation)?;
    Ok((solution.energies, solution.density))
}

/// `fock += operator`, block by block — the constant-operator add of the
/// spinor SCF, for the same callers.
///
/// # Errors
/// Mis-shaped blocks.
pub(crate) fn add_spinor_operator(
    fock: &mut SpinBlockOperator,
    operator: &SpinBlockOperator,
) -> Result<()> {
    add_external_field(fock, operator)
}

fn external_field_energy(density: &SpinBlockDensity, field: &SpinBlockOperator) -> Result<f64> {
    let pair = |p: &ComplexBlock, h: &ComplexBlock| -> Result<f64> {
        // Re Tr(P h) = Tr(Re P Re h) − Tr(Im P Im h), with Tr(A B) = Σ A_ij B_ji.
        Ok(p.re.trace_product(&h.re.transpose())? - p.im.trace_product(&h.im.transpose())?)
    };
    Ok(pair(&density.aa, &field.aa)?
        + pair(&density.ab, &field.ba)?
        + pair(&density.ba, &field.ab)?
        + pair(&density.bb, &field.bb)?)
}

/// `fock += field`, block by block.
fn add_external_field(fock: &mut SpinBlockOperator, field: &SpinBlockOperator) -> Result<()> {
    for (target, source) in [
        (&mut fock.aa, &field.aa),
        (&mut fock.ab, &field.ab),
        (&mut fock.ba, &field.ba),
        (&mut fock.bb, &field.bb),
    ] {
        target.re.add_assign(&source.re)?;
        target.im.add_assign(&source.im)?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn run_noncollinear_scf_impl(
    input: &NoncollinearScfInput,
    potential: &mut GeneratedSccPotential,
    options: &ScfOptions,
    external: Option<&SpinBlockOperator>,
    sector: Option<&SpiralSector>,
    functional: SpinorFunctional,
    kt: f64,
) -> Result<NoncollinearScfResult> {
    run_spinor_scf_on_grid(
        input, potential, options, external, sector, functional, kt, None, None,
    )
}

/// Variational spinor SCF with a total electron count, optional spin–orbit
/// operator, and optional full Bloch grid. The response starts from the same
/// unmixed spectral fixed point that is used for the energy.
pub(crate) fn run_gks_spinor_scf(
    input: &NoncollinearScfInput,
    potential: &mut GeneratedSccPotential,
    options: &ScfOptions,
    external: Option<&SpinBlockOperator>,
    kt: f64,
    grid: Option<&BlochPencil>,
    second_order: &SecondOrderReference<'_>,
) -> Result<NoncollinearScfResult> {
    if !kt.is_finite() || kt < 0.0 || !matches!(input.occupation, SpinorOccupation::Aufbau { .. }) {
        return Err(GxtbError::InvalidInput(
            "variational spinor SCF requires a nonnegative finite kT and one total electron count"
                .into(),
        ));
    }
    if let Some(field) = external {
        require_field_shape(input, field)?;
    }
    run_spinor_scf_on_grid(
        input,
        potential,
        options,
        external,
        None,
        SpinorFunctional::Covariant,
        kt,
        grid,
        Some(second_order),
    )
}

/// Fixed-point cycles before each run of the second-order minimizer.
const SECOND_ORDER_ONSET: usize = 40;
/// Steps of one run, and the runs of one SCF.
const SECOND_ORDER_CYCLES: usize = 60;
const SECOND_ORDER_RUNS: usize = 4;
/// A curvature below minus this is an instability (above it lie the zero
/// modes of the global spin rotations), and the number followed in one SCF.
const INSTABILITY_THRESHOLD: f64 = 1.0e-4;
const MAX_DESCENTS: usize = 6;

#[allow(clippy::too_many_arguments)]
fn run_spinor_scf_on_grid(
    input: &NoncollinearScfInput,
    potential: &mut GeneratedSccPotential,
    options: &ScfOptions,
    external: Option<&SpinBlockOperator>,
    sector: Option<&SpiralSector>,
    functional: SpinorFunctional,
    kt: f64,
    grid: Option<&BlochPencil>,
    // The variational GKS path: converge the unmixed fixed point, with the
    // joint accelerator and, at zero temperature, the second-order minimizer
    // on this reference.
    variational: Option<&SecondOrderReference<'_>>,
) -> Result<NoncollinearScfResult> {
    let stationary_density = variational.is_some();
    input.route.require_bit_identical_collinear_limit()?;
    input.initial.validate_shapes()?;
    let n = input.h_core.nrows();
    if input.h_core.ncols() != n || input.overlap.nrows() != n || input.overlap.ncols() != n {
        return Err(GxtbError::DimensionMismatch {
            context: "non-collinear SCF core Hamiltonian / overlap".to_string(),
            expected: format!("square {n}x{n}"),
            actual: format!(
                "{}x{} h_core, {}x{} overlap",
                input.h_core.nrows(),
                input.h_core.ncols(),
                input.overlap.nrows(),
                input.overlap.ncols()
            ),
        });
    }
    if input.initial.nao() != n {
        return Err(GxtbError::DimensionMismatch {
            context: "non-collinear SCF initial density".to_string(),
            expected: format!("{n} AOs"),
            actual: format!("{} AOs", input.initial.nao()),
        });
    }
    if options.max_cycles == 0 {
        return Err(GxtbError::InvalidInput(
            "SCF max_cycles must be greater than zero".to_string(),
        ));
    }
    // design §15(h2): `NotImplemented{stage}` is reserved for "an unimplemented
    // thing a roadmap stage OWNS". Neither of the next two is that. Both are
    // statements about the SETTINGS this call carries, both name the setting
    // that works, and the observable — the spinor SCF of the molecular noncollinear SCF — is produced
    // the moment the caller uses it. Writing "not implemented" would also be
    // false about the crate twice over: DIIS and the level shift are both
    // implemented, per spin, and what is declined is running them in the 2n
    // spinor basis. Naming noncollinear g-xTB on top of that would claim a roadmap
    // ownership that does not exist — design §9.3's molecular noncollinear SCF deliverable is the
    // molecular non-collinear SCF and gates (i)–(v), and no gate, sub-stage or
    // output there is a mixer window or a level shift. (These were
    // `NotImplemented` refusal until audit; the message already said
    // "Run with diis_size = 1", which is the tell that it is an input
    // statement and not a gap.)
    if options.diis_size > 1 && !stationary_density {
        return Err(GxtbError::InvalidInput(format!(
            "diis_size = {} is not available in the spinor SCF. Production runs TWO INDEPENDENT \
             per-spin DIIS windows; a joint window over the 2n complex Fock is a different \
             iteration trajectory, so accepting it here would break design §9.3 gate (i) (the \
             collinear limit BIT-IDENTICAL to the UHF driver) rather than merely accelerate the \
             solve. Run with diis_size = 1 (damping only)",
            options.diis_size
        )));
    }
    if options.level_shift != 0.0 {
        return Err(GxtbError::InvalidInput(format!(
            "level_shift = {} is not available in the spinor SCF: the virtual projector \
             S − S P S / f_max is a per-spin-channel object and its 2n spinor form is not \
             derived here, so the shift cannot be applied in this basis without changing what \
             is being projected. Run with level_shift = 0.0",
            options.level_shift
        )));
    }
    if let SpinorOccupation::FixedSz {
        alpha_electrons,
        beta_electrons,
    } = input.occupation
    {
        if alpha_electrons > n || beta_electrons > n {
            return Err(GxtbError::InvalidInput(format!(
                "unrestricted occupation alpha={alpha_electrons} beta={beta_electrons} cannot fit \
                 into {n} orbitals"
            )));
        }
    }

    let mut density = match sector {
        Some(group) => group.project(&input.initial)?,
        None => input.initial.clone(),
    };
    if let Some(grid) = grid {
        density = grid.translation_average(&density);
    }
    density.hermitize();
    // The fixed-spin compatibility path retains its original mixture. The
    // variational path extrapolates one joint Fock of all spin blocks, because
    // spin rotations make damped fixed-point iterations slow.
    let mut diis = (stationary_density && options.diis_size > 1)
        .then(|| mixer::SpinorFockDiis::new(options.diis_size));
    // Cycles left to the fixed-point iteration before the minimizer runs.
    let mut patience = SECOND_ORDER_ONSET;
    let mut minimizer_runs = 0;
    let mut stability = SpinorStability::default();
    let mut history: Vec<ScfCycleInfo> = Vec::new();
    let mut previous_energy: Option<f64> = None;
    let mut warnings = Vec::new();
    let mut last_density_error = f64::INFINITY;
    let density_tolerance = if stationary_density {
        options.density_tolerance.min(1.0e-8)
    } else {
        options.density_tolerance
    };

    for cycle in 1..=options.max_cycles {
        let terms = functional_focks(
            potential,
            &density,
            Some(&input.h_core),
            input.route,
            functional,
        )?;
        let mut fock = terms.fock;
        if let Some(field) = external {
            add_external_field(&mut fock, field)?;
        }
        let residual = spinor_commutator_residual(&fock, &density, &input.overlap)?;
        let residual_rms =
            spinor_pair_rms([&residual[0], &residual[1], &residual[2], &residual[3]], n);
        let solution =
            spinor_eigen_with_temperature(&fock, &input.overlap, input.occupation, kt, grid)?;
        // The SYMMETRY PROJECTION, applied to the density the diagonalizer
        // just produced. The Fock built from a sector-symmetric density is
        // itself symmetric, so a symmetric set of occupied spinors EXISTS --
        // but a generic diagonalizer has no reason to return one, and a
        // commensurate spiral is a saddle outside its own sector, so without
        // this the iteration leaves. See `SpiralSector`.
        let solved = match sector {
            Some(group) => group.project(&solution.density)?,
            None => solution.density.clone(),
        };
        let damping = effective_damping(options, residual_rms);
        let mut next = density.mixed_with(&solved, damping)?;
        let difference = |a: &ComplexBlock, b: &ComplexBlock| -> Result<ComplexBlock> {
            Ok(ComplexBlock {
                re: a.re.sub(&b.re)?,
                im: a.im.sub(&b.im)?,
            })
        };
        let delta = [
            difference(&next.aa, &density.aa)?,
            difference(&next.ab, &density.ab)?,
            difference(&next.ba, &density.ba)?,
            difference(&next.bb, &density.bb)?,
        ];
        let density_delta = spinor_pair_rms([&delta[0], &delta[1], &delta[2], &delta[3]], n);
        // A small damped step alone can leave the rebuilt spectrum different
        // from the stored SCC density, especially at a fractional filling.
        // Check the map on the density that actually produced this Fock and
        // keep the absolute fit needed by the common energy/response reference.
        let density_error = if stationary_density {
            solved.max_difference(&density)
        } else {
            density_delta
        };
        last_density_error = density_error;
        // A thermal free energy needs its entropy at the same density. The
        // point built from this spectrum has known occupations before mixing.
        let (energy_density, negative_entropy) = if let Some(thermal) = &solution.thermal {
            (&solved, thermal.negative_entropy_hartree)
        } else {
            (&next, 0.0)
        };
        let next_terms =
            functional_focks(potential, energy_density, None, input.route, functional)?;
        let mut energy = core_energy(energy_density, &input.h_core)? + next_terms.energy;
        if let Some(field) = external {
            energy += external_field_energy(energy_density, field)?;
        }
        if kt > 0.0 {
            energy += negative_entropy;
        }
        let energy_delta = previous_energy
            .map(|previous| f64::abs(energy - previous))
            .unwrap_or(f64::INFINITY);
        history.push(ScfCycleInfo {
            cycle,
            energy,
            energy_delta,
            density_rms: density_delta,
            residual_rms,
        });
        if options.verbose {
            if stationary_density {
                eprintln!(
                    "ncl  {cycle:>4} energy={energy:>18.10e} dE={energy_delta:>12.4e} \
                     dP(max, unmixed)={density_error:>12.4e} residual={residual_rms:>12.4e}"
                );
            } else {
                eprintln!(
                    "ncl  {cycle:>4} energy={energy:>18.10e} dE={energy_delta:>12.4e} \
                     dP={density_delta:>12.4e} residual={residual_rms:>12.4e}"
                );
            }
        }
        // An energy difference below the rounding of the energy itself says
        // nothing more about convergence; the density and residual tests do.
        let energy_tolerance = if stationary_density {
            options
                .energy_tolerance
                .max(64.0 * f64::EPSILON * energy.abs())
        } else {
            options.energy_tolerance
        };
        if energy_delta <= energy_tolerance
            && density_error <= density_tolerance
            && residual_rms <= options.residual_tolerance
        {
            if let Some(reference) = variational.filter(|_| options.follow_spinor_instabilities) {
                let mut problem = second_order::Problem {
                    input,
                    potential,
                    external,
                    reference,
                    grid,
                    kt,
                };
                let check =
                    second_order::check_stability(&mut problem, &density, INSTABILITY_THRESHOLD)?;
                stability.lowest_curvature = check.lowest_curvature;
                if let Some(lower) = check.lower.filter(|_| stability.descents < MAX_DESCENTS) {
                    let minimum = second_order::minimize(
                        &mut problem,
                        &lower,
                        0.1 * density_tolerance.min(options.residual_tolerance),
                        SECOND_ORDER_CYCLES,
                    )?;
                    if options.verbose {
                        eprintln!(
                            "ncl  instability {:.3e}: followed in {} steps",
                            check.lowest_curvature, minimum.iterations
                        );
                    }
                    stability.descents += 1;
                    density = match grid {
                        Some(grid) => grid.translation_average(&minimum.density),
                        None => minimum.density,
                    };
                    density.hermitize();
                    previous_energy = None;
                    minimizer_runs = 0;
                    patience = cycle + SECOND_ORDER_ONSET;
                    if let Some(diis) = diis.as_mut() {
                        diis.discard();
                    }
                    continue;
                }
                if check.lowest_curvature < -INSTABILITY_THRESHOLD {
                    warnings.push(format!(
                        "WARNING [ncl-scf] the reference is still unstable after {} descents: \
                         lowest curvature {:.3e}",
                        stability.descents, check.lowest_curvature
                    ));
                }
            }
            let mut result = finish_noncollinear_scf(
                input,
                potential,
                if stationary_density { density } else { next },
                cycle,
                true,
                history,
                warnings,
                external,
                functional,
                kt,
                grid,
            )?;
            result.stability = options.follow_spinor_instabilities.then_some(stability);
            return Ok(result);
        }
        if let Some(diis) = diis.as_mut().filter(|_| cycle >= options.diis_start_cycle) {
            if let Some(trial_fock) =
                diis.extrapolate(&fock, &density, &solved, options.diis_reset_factor)?
            {
                match spinor_eigen_with_temperature(
                    &trial_fock,
                    &input.overlap,
                    input.occupation,
                    kt,
                    grid,
                ) {
                    Ok(trial) => next = trial.density,
                    Err(_) => diis.discard(),
                }
            }
        }
        if let Some(reference) = variational
            && cycle >= patience
            && minimizer_runs < SECOND_ORDER_RUNS
        {
            let minimum = second_order::minimize(
                &mut second_order::Problem {
                    input,
                    potential,
                    external,
                    reference,
                    grid,
                    kt,
                },
                &next,
                0.1 * density_tolerance.min(options.residual_tolerance),
                SECOND_ORDER_CYCLES,
            )?;
            next = match grid {
                Some(grid) => grid.translation_average(&minimum.density),
                None => minimum.density,
            };
            next.hermitize();
            minimizer_runs += 1;
            patience = cycle + SECOND_ORDER_ONSET;
            if let Some(diis) = diis.as_mut() {
                diis.discard();
            }
            if options.verbose {
                eprintln!("ncl  second-order minimizer: {} steps", minimum.iterations);
            }
        }
        density = next;
        previous_energy = Some(energy);
    }
    warnings.push(format!(
        "WARNING [ncl-scf] not converged in {} cycles: dE = {:.3e} (tol {:.3e}), dP = {:.3e} \
         (tol {:.3e}), residual = {:.3e} (tol {:.3e})",
        options.max_cycles,
        history.last().map_or(f64::INFINITY, |c| c.energy_delta),
        options.energy_tolerance,
        last_density_error,
        density_tolerance,
        history.last().map_or(f64::INFINITY, |c| c.residual_rms),
        options.residual_tolerance,
    ));
    let cycles = options.max_cycles;
    finish_noncollinear_scf(
        input, potential, density, cycles, false, history, warnings, external, functional, kt, grid,
    )
}

/// The final Fock rebuild + diagonalization, mirroring the UHF driver's exit.
#[allow(clippy::too_many_arguments)]
fn finish_noncollinear_scf(
    input: &NoncollinearScfInput,
    potential: &mut GeneratedSccPotential,
    density: SpinBlockDensity,
    cycles: usize,
    converged: bool,
    history: Vec<ScfCycleInfo>,
    warnings: Vec<String>,
    external: Option<&SpinBlockOperator>,
    functional: SpinorFunctional,
    kt: f64,
    grid: Option<&BlochPencil>,
) -> Result<NoncollinearScfResult> {
    let terms = functional_focks(
        potential,
        &density,
        Some(&input.h_core),
        input.route,
        functional,
    )?;
    let mut fock = terms.fock;
    let mut energy_electronic = core_energy(&density, &input.h_core)? + terms.energy;
    if let Some(field) = external {
        add_external_field(&mut fock, field)?;
        energy_electronic += external_field_energy(&density, field)?;
    }
    let solution =
        spinor_eigen_with_temperature(&fock, &input.overlap, input.occupation, kt, grid)?;
    let residual = history.last().map_or(f64::INFINITY, |c| c.residual_rms);
    let provenance = if converged {
        Provenance::Analytic
    } else {
        Provenance::Unconverged {
            residual,
            iterations: cycles,
        }
    };
    Ok(NoncollinearScfResult {
        fock_hermiticity_residual: fock.hermiticity_residual(),
        density_hermiticity_residual: density.hermiticity_residual(),
        transverse_density_max_abs: density.ab.max_abs().max(density.ba.max_abs()),
        orbital_energies: solution.energies,
        orbitals: solution.orbitals,
        thermal: solution.thermal,
        bands: solution.bands,
        functional,
        magnetization: terms.magnetization,
        exchange_energy: terms.exchange_energy,
        spin_energy: terms.spin_energy,
        collinear_branch: terms.collinear_branch,
        density,
        fock,
        energy_electronic,
        cycles,
        converged,
        history,
        warnings,
        stability: None,
        provenance,
    })
}

/// `Tr((h_core ⊗ 1₂) P) = tr(h_core · n)`.
///
/// Only the real parts of the diagonal blocks contribute: their imaginary
/// parts are antisymmetric and `h_core` is symmetric. Built as
/// `n = P^{αα} + P^{ββ}` in exactly the association `scf::summed_density` uses,
/// so the collinear limit is bit-identical.
fn core_energy(density: &SpinBlockDensity, h_core: &Matrix) -> Result<f64> {
    density.charge_density()?.trace_product(h_core)
}

/// The molecular non-collinear SCF driven from a converged generated state.
///
/// `h_core` is recovered EXACTLY as `F^σ_conv − G^σ[P_conv]` (the extraction
/// `hessian::cpscf_uhf::frozen_density_spin_focks_at` uses), so no separate
/// integral pass is needed and the core Hamiltonian is the one the state was
/// converged with.
///
/// # Errors
///
/// A state with no converged density/Fock (`InvalidInput`); anything
/// [`run_noncollinear_scf`] refuses.
pub fn noncollinear_scf(
    state: &mut GeneratedScfState,
    occupation: SpinorOccupation,
    initial: SpinBlockDensity,
    options: &ScfOptions,
    route: NoncollinearExchangeRoute,
) -> Result<NoncollinearScfResult> {
    let h_core = extract_core_hamiltonian(state, route)?;
    let overlap = state.scc_potential.overlap.clone();
    let input = NoncollinearScfInput {
        h_core,
        overlap,
        occupation,
        initial,
        route,
    };
    run_noncollinear_scf(&input, &mut state.scc_potential, options)
}

/// `h_core = F^α_conv − G^α[P_conv]`, the spin-free core Hamiltonian of a
/// converged generated state.
///
/// # Errors
///
/// [`GxtbError::InvalidInput`] when the state carries no converged density and
/// Fock to subtract from.
pub fn extract_core_hamiltonian(
    state: &mut GeneratedScfState,
    route: NoncollinearExchangeRoute,
) -> Result<Matrix> {
    let electronic = &state.electronic_state;
    let (alpha, beta, fock) = match (
        electronic.alpha_density.as_ref(),
        electronic.beta_density.as_ref(),
        electronic.alpha_fock.as_ref(),
    ) {
        (Some(alpha), Some(beta), Some(fock)) => (alpha.clone(), beta.clone(), fock.clone()),
        _ => {
            let density = electronic.density.as_ref().ok_or_else(|| {
                GxtbError::InvalidInput(
                    "the non-collinear SCF needs a converged density to recover h_core from"
                        .to_string(),
                )
            })?;
            let fock = electronic.fock.as_ref().ok_or_else(|| {
                GxtbError::InvalidInput(
                    "the non-collinear SCF needs a converged Fock to recover h_core from"
                        .to_string(),
                )
            })?;
            let half = density.scaled(0.5);
            (half.clone(), half, fock.clone())
        }
    };
    let converged = SpinBlockDensity::from_collinear(&alpha, &beta)?;
    let terms = noncollinear_energy_and_focks(&mut state.scc_potential, &converged, route)?;
    let mut h_core = fock;
    h_core.add_scaled_assign(&terms.fock.aa.re, -1.0)?;
    Ok(h_core)
}

/// A commensurate LAB-FRAME spin spiral on the Born–von-Kármán torus
/// (design §9.3 The commensurate lab-frame spin spiral).
///
/// The request names the supercell explicitly, because the rotation
/// `U(T) = exp(−i q_s·T σ_z/2)` is a function of the CELL translation `T`, not
/// of the atom position. That distinction is the whole `E(q_s + G) = E(q_s)`
/// gate: with a per-atom `q_s·R_A` the angle would shift by `G·τ_b` — a
/// different constant for each basis atom, hence a different spin texture and
/// a different energy.
#[derive(Clone, Debug, PartialEq)]
pub struct LabFrameSpiral {
    /// The spiral propagation vector (Cartesian, bohr⁻¹).
    pub spiral: SpinSpiral,
    /// The cone half-angle `θ` out of `z`, radians. `0` is the collinear
    /// (ferromagnetic) limit; `π/2` is a planar spiral.
    pub cone_angle: f64,
    /// The PRIMITIVE cell the supercell was replicated from.
    pub primitive: Lattice,
    /// The replication factors, in the order [`crate::periodic::supercell`]
    /// lays atoms out (`n₁` outermost, `n₃` innermost).
    pub factors: [usize; 3],
    /// A GLOBAL `SU(2)` rotation applied on top of the texture,
    /// `U_A → U_global · R_z(q_s·T_A) · R_y(θ)`.
    ///
    /// The energy must not depend on it (design §9.3 gate (iii)): H0, `S`, the
    /// ACP and every charge term are spin-free, and both the spin term and the
    /// spinor exchange are SU(2) covariant. Making it an INPUT is what turns
    /// that from a claim into a gate — the alternative, rotating the converged
    /// density afterwards, tests the rotation and not the SCF.
    pub global_rotation: SpinRotation,
    /// Which side of trap (a) the Fock is built on.
    pub route: NoncollinearExchangeRoute,
}

/// The per-site `SU(2)` rotations of a lab-frame cone spiral:
/// `U_A = exp(−i φ_A σ_z/2) · exp(−i θ σ_y/2)`, `φ_A = q_s·T_A`.
///
/// `U_A` takes `ẑ` to `(sin θ cos φ_A, sin θ sin φ_A, cos θ)`, so seeding a
/// collinear density with it produces the cone spiral design §9.3 describes.
///
/// # Errors
///
/// [`GxtbError::InvalidInput`] for a non-finite cone angle or translation.
pub fn spiral_site_rotations(
    cell_translations: &[[f64; 3]],
    spiral: SpinSpiral,
    cone_angle: f64,
) -> Result<Vec<SpinRotation>> {
    if !cone_angle.is_finite() {
        return Err(GxtbError::InvalidInput(format!(
            "the spiral cone angle must be finite, got {cone_angle}"
        )));
    }
    if spiral.q_s.iter().any(|v| !v.is_finite()) {
        return Err(GxtbError::InvalidInput(format!(
            "the spiral wavevector must be finite, got {:?}",
            spiral.q_s
        )));
    }
    // `about` refuses a zero axis, so the two limiting rotations are built
    // from the identity rather than from a degenerate axis.
    let tilt = if cone_angle == 0.0 {
        SpinRotation::identity()
    } else {
        SpinRotation::about([0.0, 1.0, 0.0], cone_angle)?
    };
    let mut out = Vec::with_capacity(cell_translations.len());
    for translation in cell_translations {
        if translation.iter().any(|v| !v.is_finite()) {
            return Err(GxtbError::InvalidInput(
                "spiral cell translations must be finite".to_string(),
            ));
        }
        let angle = spiral.q_s[0] * translation[0]
            + spiral.q_s[1] * translation[1]
            + spiral.q_s[2] * translation[2];
        let precession = if angle == 0.0 {
            SpinRotation::identity()
        } else {
            SpinRotation::about([0.0, 0.0, 1.0], angle)?
        };
        out.push(precession.compose(&tilt));
    }
    Ok(out)
}

/// `E(q_s)` for a COMMENSURATE lab-frame spiral on the BvK torus — design §9.3
/// The commensurate lab-frame spin spiral, computed.
///
/// # The seam this uses, and why it exists
///
/// The spiral runs on the Γ / BvK-supercell route: a periodic [`crate::integrals::GeneratedScfState`] is an ordinary
/// real Γ state whose `scc_potential` is supercell-dimensioned, and
/// [`run_noncollinear_scf`] contains no periodicity guard anywhere. So the commensurate lab-frame spin spiral
/// needs no new integral machinery at all — the spinor SCF runs on the folded
/// Γ overlap with the laboratory-frame metric `S ⊗ 1₂`, which is the CORRECT
/// metric for a lab-frame spiral (and exactly the wrong one for the rotating
/// frame, [`RotatingFrameOverlap::SpinBlockValued`]).
///
/// # The second blocker, converted into a measurement
///
/// The other recorded blocker is real and is NOT removed: this routine imposes
/// no moment-direction CONSTRAINT. A commensurate spiral is a symmetry sector
/// of an SU(2)- and translation-invariant Hamiltonian — the combined operation
/// `{T | R_z(q_s·T)}` commutes with it — so an SCF started inside that sector
/// stays in it up to round-off, and the Fock built from a spiral density is
/// itself spiral-covariant. That is an argument, not a guarantee, so the
/// result carries [`SpiralEnergy::spiral_residual`] (the spread of the
/// back-rotated moments) and [`SpiralEnergy::moment_magnitude`], and a caller
/// that does not assert on them is reporting an unchecked number.
///
/// # Errors
///
/// * [`GxtbError::InvalidInput`] for a non-periodic state (a spiral is a
///   periodic object), an atom count that is not a multiple of the replication
///   factors, a `q_s` that is NOT commensurate with the torus (`q_s·A_j` must
///   be a multiple of `2π` for every supercell vector `A_j`, otherwise the
///   seeded texture is discontinuous across the periodic boundary and the
///   energy is not `E(q_s)` of anything), or a state without a converged
///   density and Fock;
/// * anything [`run_noncollinear_scf`] refuses (notably `diis_size > 1` and a
///   non-zero `level_shift`).
pub fn lab_frame_spiral_energy(
    state: &mut GeneratedScfState,
    request: &LabFrameSpiral,
    options: &ScfOptions,
) -> Result<SpiralEnergy> {
    lab_frame_spiral_run(state, request, options, false, None).map(|(energy, _)| energy)
}

/// [`lab_frame_spiral_energy`] with the spinor SCF CONSTRAINED to the spiral's
/// generalized-translation sector (the symmetry-projected spinor SCF).
///
/// This is the routine that makes `E(q_s)` mean what it says at a general
/// commensurate `q_s`. The unprojected entry point above is kept because it is
/// what MEASURES the escape — running both and comparing
/// [`SpiralEnergy::spiral_residual`] is the gate, and deleting the
/// unconstrained route would delete the evidence.
///
/// # Errors
/// Everything [`lab_frame_spiral_energy`] refuses, plus anything
/// [`SpiralSector::of`] raises about the supercell layout.
pub fn projected_lab_frame_spiral_energy(
    state: &mut GeneratedScfState,
    request: &LabFrameSpiral,
    options: &ScfOptions,
) -> Result<SpiralEnergy> {
    lab_frame_spiral_run(state, request, options, true, None).map(|(energy, _)| energy)
}

/// The spiral driver behind both public entry points, with two things they do
/// not expose: a CONSTANT external spinor operator added to the spinor Fock
/// (the seam of [`run_noncollinear_scf_with_field`] — `H_SO` for the
/// Dzyaloshinskii–Moriya driver, `spin::spin_orbit_scf`), and the converged
/// spinor result itself, whose density a first-order evaluation on the spiral
/// state needs. `external = None` is bit-identical to the public routes.
///
/// # Errors
/// As [`lab_frame_spiral_energy`].
pub(crate) fn lab_frame_spiral_run(
    state: &mut GeneratedScfState,
    request: &LabFrameSpiral,
    options: &ScfOptions,
    project: bool,
    external: Option<&SpinBlockOperator>,
) -> Result<(SpiralEnergy, NoncollinearScfResult)> {
    let cells = request.factors[0] * request.factors[1] * request.factors[2];
    if cells == 0 {
        return Err(GxtbError::InvalidInput(
            "the supercell replication factors must all be positive".to_string(),
        ));
    }
    if state.scc_potential.molecule.cell().is_none() {
        return Err(GxtbError::InvalidInput(
            "a spin spiral is a PERIODIC object: build the Born-von-Karman supercell with \
             periodic::supercell and converge it with a Gamma-point (kpoint_grid = None) SCF \
             before asking for E(q_s)"
                .to_string(),
        ));
    }
    let atoms = state.scc_potential.molecule.len();
    if atoms == 0 || !atoms.is_multiple_of(cells) {
        return Err(GxtbError::InvalidInput(format!(
            "the supercell carries {atoms} atoms, which is not a multiple of the {cells} \
             replicas implied by factors {:?}: the cell each atom sits in cannot be recovered, \
             and a spiral is defined by the CELL translation",
            request.factors
        )));
    }
    // Commensurability: q_s·A_j must be a multiple of 2π for every SUPERCELL
    // vector, or the texture does not close on the torus.
    let primitive = request.primitive.vectors();
    validate_spiral_period(request.spiral, primitive, request.factors)?;
    let atoms_per_cell = atoms / cells;
    let mut cell_translations = Vec::with_capacity(atoms);
    for atom in 0..atoms {
        // `periodic::supercell` lays atoms out as
        //   for n1 { for n2 { for n3 { for atom of the primitive cell } } } ,
        // so the cell index is `atom / atoms_per_cell` in that same order.
        let cell = atom / atoms_per_cell;
        let n3 = cell % request.factors[2];
        let n2 = (cell / request.factors[2]) % request.factors[1];
        let n1 = cell / (request.factors[2] * request.factors[1]);
        let mut translation = [0.0; 3];
        for component in 0..3 {
            translation[component] = n1 as f64 * primitive[0][component]
                + n2 as f64 * primitive[1][component]
                + n3 as f64 * primitive[2][component];
        }
        cell_translations.push(translation);
    }
    let unitarity = request.global_rotation.unitarity_residual();
    if !(unitarity <= 1.0e-12) {
        return Err(GxtbError::InvalidInput(format!(
            "the global spin rotation is not unitary (|U U^dagger - 1| = {unitarity:.3e}); the \
             invariance it is meant to test is a statement about SU(2), so a non-unitary matrix \
             would make the gate meaningless rather than failing it"
        )));
    }
    let rotations: Vec<SpinRotation> =
        spiral_site_rotations(&cell_translations, request.spiral, request.cone_angle)?
            .iter()
            .map(|site| request.global_rotation.compose(site))
            .collect();
    let ao_atom = crate::magnetic::gradient::ao_atom_map(&state.scc_potential);

    // The collinear starting point: the converged per-spin densities, or the
    // closed-shell density halved (the same rule `extract_core_hamiltonian`
    // uses, so the seed and the core Hamiltonian describe one state).
    let (alpha, beta) = match (
        state.electronic_state.alpha_density.as_ref(),
        state.electronic_state.beta_density.as_ref(),
    ) {
        (Some(alpha), Some(beta)) => (alpha.clone(), beta.clone()),
        _ => {
            let density = state.electronic_state.density.as_ref().ok_or_else(|| {
                GxtbError::InvalidInput(
                    "the lab-frame spiral needs a converged supercell density to tilt".to_string(),
                )
            })?;
            (density.scaled(0.5), density.scaled(0.5))
        }
    };
    let collinear = SpinBlockDensity::from_collinear(&alpha, &beta)?;
    let seed = collinear.site_rotated(&rotations, &ao_atom)?;

    let overlap = state.scc_potential.overlap.clone();
    let mut total = alpha.clone();
    total.add_assign(&beta)?;
    let electrons = total.trace_product(&overlap)?.round().max(0.0) as usize;

    let result = if project {
        let sector = SpiralSector::of(
            request.spiral,
            &request.global_rotation,
            &request.primitive,
            request.factors,
            &ao_atom,
            atoms_per_cell,
        )?;
        let h_core = extract_core_hamiltonian(state, request.route)?;
        let input = NoncollinearScfInput {
            h_core,
            overlap: state.scc_potential.overlap.clone(),
            occupation: SpinorOccupation::Aufbau { electrons },
            initial: seed,
            route: request.route,
        };
        run_noncollinear_scf_impl(
            &input,
            &mut state.scc_potential,
            options,
            external,
            Some(&sector),
            SpinorFunctional::Covariant,
            0.0,
        )?
    } else {
        // `noncollinear_scf`'s own steps, inlined so the external operator can
        // ride along; with `external = None` this is the same call.
        let h_core = extract_core_hamiltonian(state, request.route)?;
        let input = NoncollinearScfInput {
            h_core,
            overlap: state.scc_potential.overlap.clone(),
            occupation: SpinorOccupation::Aufbau { electrons },
            initial: seed,
            route: request.route,
        };
        run_noncollinear_scf_impl(
            &input,
            &mut state.scc_potential,
            options,
            external,
            None,
            SpinorFunctional::Covariant,
            0.0,
        )?
    };

    // Per-atom moments from the per-shell ones.
    let shell_atoms = &state.scc_potential.shell_atoms;
    let mut atom_magnetization = vec![[0.0_f64; 3]; atoms];
    for (shell, moment) in result.magnetization.iter().enumerate() {
        let atom = shell_atoms[shell];
        for component in 0..3 {
            atom_magnetization[atom][component] += moment[component];
        }
    }
    let moment_magnitude = atom_magnetization.iter().fold(0.0_f64, |acc, m| {
        acc.max((m[0] * m[0] + m[1] * m[1] + m[2] * m[2]).sqrt())
    });

    // The generalized-translation residual: undo the GLOBAL rotation (its
    // `SO(3)` image, transposed), then `R_z(−q_s·T_c)`, and compare at fixed
    // basis index across cells.
    let global = request.global_rotation.so3();
    let mut spiral_residual = 0.0_f64;
    for basis in 0..atoms_per_cell {
        let mut back_rotated = Vec::with_capacity(cells);
        for cell in 0..cells {
            let atom = cell * atoms_per_cell + basis;
            let translation = cell_translations[atom];
            let angle = request.spiral.q_s[0] * translation[0]
                + request.spiral.q_s[1] * translation[1]
                + request.spiral.q_s[2] * translation[2];
            let (cos, sin) = (angle.cos(), angle.sin());
            let raw = atom_magnetization[atom];
            let mut m = [0.0_f64; 3];
            for row in 0..3 {
                for column in 0..3 {
                    m[row] += global[column][row] * raw[column];
                }
            }
            back_rotated.push([m[0] * cos + m[1] * sin, -m[0] * sin + m[1] * cos, m[2]]);
        }
        let mut mean = [0.0_f64; 3];
        for m in &back_rotated {
            for component in 0..3 {
                mean[component] += m[component] / cells as f64;
            }
        }
        for m in &back_rotated {
            for component in 0..3 {
                spiral_residual = spiral_residual.max((m[component] - mean[component]).abs());
            }
        }
    }

    let mut warnings = result.warnings.clone();
    if !(moment_magnitude > 1.0e-6) {
        warnings.push(format!(
            "WARNING [spiral] the converged supercell carries no resolvable moment (max |m_A| = \
             {moment_magnitude:.3e}): E(q_s) is the energy of a NON-MAGNETIC state and every \
             spiral statement built on it is vacuous"
        ));
    } else if spiral_residual > 1.0e-6 * moment_magnitude {
        warnings.push(format!(
            "WARNING [spiral] the unconstrained spinor SCF LEFT the spiral sector \
             (generalized-translation residual {spiral_residual:.3e} at max |m_A| = \
             {moment_magnitude:.3e}): the energy reported is that of whatever state it relaxed \
             into, not E(q_s). Call SpiralEnergy::require_spiral_preserved before using it"
        ));
    }
    let energy = SpiralEnergy {
        spiral: request.spiral,
        energy: result.energy_electronic,
        cells,
        energy_per_cell: result.energy_electronic / cells as f64,
        cone_angle: request.cone_angle,
        overlap_structure: RotatingFrameOverlap::KroneckerIdentity,
        exchange_route: request.route,
        atom_magnetization,
        moment_magnitude,
        spiral_residual,
        transverse_density_max_abs: result.transverse_density_max_abs,
        collinear_branch: result.collinear_branch,
        cycles: result.cycles,
        converged: result.converged,
        warnings,
        provenance: result.provenance,
    };
    Ok((energy, result))
}

// ---------------------------------------------------------------------------
// The GENERALIZED TRANSLATION sector of a commensurate spiral (the symmetry-projected spinor SCF)
// ---------------------------------------------------------------------------

/// The generalized-translation group of a commensurate lab-frame spiral, and
/// the PROJECTOR onto its invariant sector.
///
/// # Why this type exists
///
/// A commensurate spiral is a stationary point of the energy only WITHIN its
/// own symmetry sector; outside it, it is a saddle. An unconstrained spinor
/// SCF therefore slides out of the sector and converges to whatever lies
/// downhill — which is what `lab_frame_spiral_energy` MEASURES and reports as
/// [`SpiralEnergy::spiral_residual`] (9.5e-1 on the measured H-chain fixture
/// at `q_s = b₁/4`), and why `require_spiral_preserved` refuses afterwards
/// instead of letting `E(q_s)` be used. The energy that comes back is then
/// the energy of some other state, not `E(q_s)`.
///
/// The fix is a SYMMETRY-PROJECTED SCF. The spiral's symmetry is not the bare
/// lattice translation — a spiral is not translation invariant — but the
/// GENERALIZED translation
///
/// ```text
///   Ĝ_T = Π_T ⊗ U(q_s·T),     U(φ) = exp(−i φ n̂·σ⃗/2)
/// ```
///
/// which translates by a lattice vector AND rotates every spin by the angle
/// the spiral advances over that vector. On the Born–von-Kármán torus these
/// form a finite abelian group of order `N_cells`, the energy functional is
/// invariant under it (every charge term is spin-free; the spin term and the
/// spinor exchange are `SU(2)` covariant and translation covariant), and the
/// Reynolds average
///
/// ```text
///   𝒫[P] = (1/N) Σ_T Ĝ_T P Ĝ_T†
/// ```
///
/// is a genuine projector onto the invariant sector. Applying it to the
/// density every cycle keeps the iteration inside, so the SCF converges to
/// the constrained stationary point — which IS `E(q_s)`.
///
/// # The axis is the ROTATED one
///
/// The texture is built about `ẑ` and then turned by the request's global
/// `SU(2)` rotation, so the generalized translation rotates about
/// `n̂ = R_global ẑ`, not about `ẑ`. Getting this wrong is invisible to every
/// energy gate — a global rotation leaves `E` alone by construction — which
/// is exactly why the direction gate in `tests/spin_spiral_lab_frame.rs` measures
/// the converged moments against the REQUESTED axis rather than against each
/// other.
pub struct SpiralSector {
    /// `(AO permutation, spin rotation)` per BvK cell translation.
    elements: Vec<(Vec<usize>, SpinRotation)>,
    nao: usize,
}

fn validate_spiral_period(
    spiral: SpinSpiral,
    primitive: &[[f64; 3]; 3],
    factors: [usize; 3],
) -> Result<()> {
    for axis in 0..3 {
        let mut angle = 0.0;
        for component in 0..3 {
            angle += spiral.q_s[component] * primitive[axis][component] * factors[axis] as f64;
        }
        let turns = angle / std::f64::consts::TAU;
        let defect = (turns - turns.round()).abs();
        if !(defect <= 1.0e-9) {
            return Err(GxtbError::InvalidInput(format!(
                "q_s = {:?} is NOT commensurate with the Born-von-Karman torus: q_s.A{} / 2pi = \
                 {turns:.6} is not an integer (defect {defect:.3e}). An incommensurate spiral \
                 needs the ROTATING frame (the rotating-frame spin spiral, blocked on design §12 (the primitive-cell Fock)), not a \
                 supercell",
                spiral.q_s,
                axis + 1
            )));
        }
    }
    Ok(())
}

impl SpiralSector {
    /// Build the group from the same data [`lab_frame_spiral_energy`] derives.
    ///
    /// `ao_atom` maps each AO to its supercell atom; the atoms of one cell are
    /// contiguous in the `periodic::supercell` layout, and the AOs of one atom
    /// are contiguous in the basis — both of which are ASSERTED here rather
    /// than assumed, because the permutation is meaningless if either fails.
    ///
    /// # Errors
    /// [`GxtbError::InvalidInput`] for a zero replication, an AO map whose
    /// atoms are not contiguous, or a cell whose atoms do not carry the same
    /// basis as the cell it maps onto.
    pub fn of(
        spiral: SpinSpiral,
        global_rotation: &SpinRotation,
        primitive: &Lattice,
        factors: [usize; 3],
        ao_atom: &[usize],
        atoms_per_cell: usize,
    ) -> Result<Self> {
        validate_spiral_period(spiral, primitive.vectors(), factors)?;
        let cells = factors[0] * factors[1] * factors[2];
        if cells == 0 || atoms_per_cell == 0 {
            return Err(GxtbError::InvalidInput(
                "the spiral sector needs a positive replication and a non-empty cell".to_string(),
            ));
        }
        let nao = ao_atom.len();
        let atoms = cells * atoms_per_cell;
        // AO ranges per atom, asserting contiguity.
        let mut start = vec![usize::MAX; atoms];
        let mut count = vec![0usize; atoms];
        for (mu, &atom) in ao_atom.iter().enumerate() {
            if atom >= atoms {
                return Err(GxtbError::DimensionMismatch {
                    context: "spiral sector: AO -> atom map".to_string(),
                    expected: format!("< {atoms} atoms"),
                    actual: format!("atom {atom}"),
                });
            }
            if start[atom] == usize::MAX {
                start[atom] = mu;
            } else if mu != start[atom] + count[atom] {
                return Err(GxtbError::InvalidInput(format!(
                    "spiral sector: the AOs of atom {atom} are not contiguous (AO {mu} follows \
                     a gap). The generalized translation is a PERMUTATION of AO indices, and a \
                     non-contiguous basis would need a different map than the one built here"
                )));
            }
            count[atom] += 1;
        }
        let vectors = primitive.vectors();
        let global = global_rotation.so3();
        let axis = [global[0][2], global[1][2], global[2][2]];
        let index =
            |n1: usize, n2: usize, n3: usize| -> usize { (n1 * factors[1] + n2) * factors[2] + n3 };

        let mut elements = Vec::with_capacity(cells);
        for d1 in 0..factors[0] {
            for d2 in 0..factors[1] {
                for d3 in 0..factors[2] {
                    let mut translation = [0.0f64; 3];
                    for component in 0..3 {
                        translation[component] = d1 as f64 * vectors[0][component]
                            + d2 as f64 * vectors[1][component]
                            + d3 as f64 * vectors[2][component];
                    }
                    let angle = spiral.q_s[0] * translation[0]
                        + spiral.q_s[1] * translation[1]
                        + spiral.q_s[2] * translation[2];
                    let rotation = if angle == 0.0 {
                        SpinRotation::identity()
                    } else {
                        SpinRotation::about(axis, angle)?
                    };
                    let mut permutation = vec![usize::MAX; nao];
                    for n1 in 0..factors[0] {
                        for n2 in 0..factors[1] {
                            for n3 in 0..factors[2] {
                                let from = index(n1, n2, n3);
                                let to = index(
                                    (n1 + d1) % factors[0],
                                    (n2 + d2) % factors[1],
                                    (n3 + d3) % factors[2],
                                );
                                for basis in 0..atoms_per_cell {
                                    let source = from * atoms_per_cell + basis;
                                    let target = to * atoms_per_cell + basis;
                                    if count[source] != count[target] {
                                        return Err(GxtbError::InvalidInput(format!(
                                            "spiral sector: atom {source} carries {} basis \
                                             functions and the atom it translates onto \
                                             ({target}) carries {}. The replicas of one \
                                             primitive cell must be identical for a \
                                             generalized translation to exist at all",
                                            count[source], count[target]
                                        )));
                                    }
                                    for offset in 0..count[source] {
                                        permutation[start[source] + offset] =
                                            start[target] + offset;
                                    }
                                }
                            }
                        }
                    }
                    if permutation.contains(&usize::MAX) {
                        return Err(GxtbError::InvalidInput(
                            "spiral sector: the AO permutation is not total; the supercell \
                             layout does not match the replication factors given"
                                .to_string(),
                        ));
                    }
                    elements.push((permutation, rotation));
                }
            }
        }
        Ok(Self { elements, nao })
    }

    /// How many generalized translations the group has.
    #[must_use]
    pub fn len(&self) -> usize {
        self.elements.len()
    }

    /// Whether the group is empty (it never is; present for the lint).
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.elements.is_empty()
    }

    /// `Ĝ_T P Ĝ_T†` for one group element.
    fn act(&self, density: &SpinBlockDensity, element: usize) -> Result<SpinBlockDensity> {
        let (permutation, rotation) = &self.elements[element];
        let n = self.nao;
        let permute = |block: &ComplexBlock| -> ComplexBlock {
            let mut out = ComplexBlock::zeros(n);
            for r in 0..n {
                let pr = permutation[r];
                for c in 0..n {
                    let pc = permutation[c];
                    out.re[(pr, pc)] = block.re[(r, c)];
                    out.im[(pr, pc)] = block.im[(r, c)];
                }
            }
            out
        };
        let permuted = SpinBlockDensity {
            aa: permute(&density.aa),
            ab: permute(&density.ab),
            ba: permute(&density.ba),
            bb: permute(&density.bb),
        };
        // A UNIFORM spin rotation is the site-dependent one with every AO on
        // the same site, so the production routine is reused rather than a
        // second 2x2 contraction being written.
        permuted.site_rotated(std::slice::from_ref(rotation), &vec![0usize; n])
    }

    /// The Reynolds average `𝒫[P] = (1/N) Σ_T Ĝ_T P Ĝ_T†`.
    ///
    /// # Errors
    /// Shape mismatches against the group's basis size.
    pub fn project(&self, density: &SpinBlockDensity) -> Result<SpinBlockDensity> {
        if density.nao() != self.nao {
            return Err(GxtbError::DimensionMismatch {
                context: "spiral sector projection".to_string(),
                expected: format!("{} AOs", self.nao),
                actual: format!("{}", density.nao()),
            });
        }
        let n = self.nao;
        let mut out = SpinBlockDensity {
            aa: ComplexBlock::zeros(n),
            ab: ComplexBlock::zeros(n),
            ba: ComplexBlock::zeros(n),
            bb: ComplexBlock::zeros(n),
        };
        let weight = 1.0 / self.elements.len() as f64;
        for element in 0..self.elements.len() {
            let acted = self.act(density, element)?;
            for (target, source) in [
                (&mut out.aa, &acted.aa),
                (&mut out.ab, &acted.ab),
                (&mut out.ba, &acted.ba),
                (&mut out.bb, &acted.bb),
            ] {
                for r in 0..n {
                    for c in 0..n {
                        target.re[(r, c)] += weight * source.re[(r, c)];
                        target.im[(r, c)] += weight * source.im[(r, c)];
                    }
                }
            }
        }
        Ok(out)
    }

    /// `max_T ‖Ĝ_T P Ĝ_T† − P‖_max` — how far a density is from the sector.
    ///
    /// MEASURED, never imposed: it is what says whether a converged state
    /// actually IS a spiral, and it is the number
    /// [`SpiralEnergy::spiral_residual`] reports in moment space.
    ///
    /// # Errors
    /// Shape mismatches against the group's basis size.
    pub fn density_residual(&self, density: &SpinBlockDensity) -> Result<f64> {
        if density.nao() != self.nao {
            return Err(GxtbError::DimensionMismatch {
                context: "spiral sector residual".to_string(),
                expected: format!("{} AOs", self.nao),
                actual: format!("{}", density.nao()),
            });
        }
        let n = self.nao;
        let mut worst = 0.0f64;
        for element in 0..self.elements.len() {
            let acted = self.act(density, element)?;
            for (a, b) in [
                (&acted.aa, &density.aa),
                (&acted.ab, &density.ab),
                (&acted.ba, &density.ba),
                (&acted.bb, &density.bb),
            ] {
                for r in 0..n {
                    for c in 0..n {
                        worst = worst.max((a.re[(r, c)] - b.re[(r, c)]).abs());
                        worst = worst.max((a.im[(r, c)] - b.im[(r, c)]).abs());
                    }
                }
            }
        }
        Ok(worst)
    }
}

/// A spin-spiral energy `E(q_s)` in the ROTATING frame — DEFERRED (sub-stage
/// The rotating-frame spin spiral), with the blocker VERIFIED rather than quoted.
///
/// **The commensurate lab-frame spin spiral has landed**: the commensurate LAB-FRAME spiral is computed by
/// [`lab_frame_spiral_energy`]. What remains here is the rotating frame at
/// arbitrary (including incommensurate) `q_s`, and its blocker is design §12
/// The primitive-cell Fock alone.
///
/// **The rotating-frame spin spiral (the rotating frame, arbitrary `q_s`)** needs the spinor Fock built
/// in the PRIMITIVE cell on a complex `P^{στ}(T)` with the 2×2-valued overlap
/// `Ŝ(T) = S(T) ⊗ R(q_s·T)` (theory 15.38–15.39). The current k-SCF does the
/// opposite at two specific lines: `src/integrals/kscf.rs` takes
/// `(phase * density_k).re` — the real part of `e^{−ik·T} P(k)` — and then
/// calls `density_super.symmetrize()` on the assembled BvK supercell, i.e. it
/// produces a REAL, symmetric `P(T)`. Theory §15.5 item 14 says exactly this,
/// and it is still true. **design §12 (the primitive-cell Fock)** (the primitive-cell block-sparse
/// Fock) is therefore the prerequisite, and the correct report is "the rotating-frame spin spiral
/// blocked", never an approximation.
///
/// # Two earlier blockers, corrected
///
/// The refusal this function used to carry named two the commensurate lab-frame spin spiral blockers, and both
/// statements were wrong as written:
///
/// 1. "no spin-polarized periodic reference exists to tilt". An open-shell
///    periodic molecule converges through the ordinary unrestricted driver on
///    the Γ / BvK-supercell route (`tests/pbc_forces_stress.rs`), and on a
///    k-point mesh as well (`tests/kpoints_open_shell.rs`).
/// 2. "an unconstrained spinor SCF started on a spiral relaxes it away". That
///    is a hypothesis, and [`lab_frame_spiral_energy`] turns it into a
///    MEASUREMENT: a commensurate spiral is a symmetry sector of an SU(2)- and
///    translation-invariant Hamiltonian, and the generalized-translation
///    residual [`SpiralEnergy::spiral_residual`] reports whether the converged
///    state stayed in it.
///
/// # Errors
///
/// Always [`GxtbError::NotImplemented`] naming the rotating-frame spin spiral and design §12
/// The primitive-cell Fock — including at `q_s = 0`, because this entry point is the ROTATING
/// frame one (its [`RotatingFrameOverlap`] argument is the tell) and the
/// lab-frame answer lives at [`lab_frame_spiral_energy`].
pub fn spiral_energy(
    _state: &GeneratedScfState,
    spiral: SpinSpiral,
    _overlap_structure: RotatingFrameOverlap,
) -> Result<SpiralEnergy> {
    let at = if spiral.is_collinear() {
        "even at q_s = 0"
    } else {
        "at every q_s"
    };
    Err(GxtbError::NotImplemented {
        feature: format!(
            "the spin-spiral energy E(q_s) in the ROTATING frame ({at}): the rotating-frame spin spiral needs \
             the spinor Fock assembled in the PRIMITIVE cell on a complex P^(st)(T) with the \
             2x2-valued overlap S(T) (x) R(q_s.T), while the current k-SCF takes the REAL part \
             of e^(-ikT)P(k) and symmetrizes the assembled supercell density. design §12 (the primitive-cell Fock) (the \
             primitive-cell block-sparse Fock) is the prerequisite. The COMMENSURATE LAB-FRAME \
             spiral is the commensurate lab-frame spin spiral and it is computed: use \
             spin::noncollinear::lab_frame_spiral_energy"
        ),
        stage: "noncollinear g-xTB (design §9.3 spirals in the rotating frame; blocked on design §12 (the primitive-cell Fock))"
            .to_string(),
    })
}

/// The magnon susceptibility `χ⁺⁻(q)` — see
/// [`crate::spin::magnon::magnon_susceptibility`], which returns the shell ×
/// shell HERMITIAN matrix theory §15.7 defines.
///
/// This re-export exists because the SIGNATURE had to change: the observable
/// is `δm⁺_l = Σ_{l'} χ⁺⁻_{ll'} h_{l'}`, a matrix in the shell indices, not a
/// scalar. The old `Result<f64>` could not express it, and a scalar
/// "susceptibility" would have had to pick an unstated contraction.
pub use crate::spin::magnon::magnon_susceptibility;

#[cfg(test)]
mod tests {
    #[test]
    fn two_and_four_pi_remain_distinct_rotations_of_spinors() {
        let n = [1.0,2.0,-3.0];
        let pi = std::f64::consts::PI;
        let small = 2.0_f64.powi(-30);
        let full = SpinRotation::about(n,2.0*pi).unwrap();
        let twice = SpinRotation::about(n,4.0*pi).unwrap();
        let composed = SpinRotation::about(n,pi+small).unwrap().compose(
            &SpinRotation::about(n,pi-small).unwrap(),
        );
        let block = |re,im| ComplexBlock { re: Matrix::identity(1).scaled(re), im:Matrix::identity(1).scaled(im) };
        let density = SpinBlockDensity {
            aa:block(0.75,0.0), ab:block(0.15,0.2), ba:block(0.15,-0.2), bb:block(0.25,0.0),
        };
        let mut worst_u = 0.0_f64;
        let mut worst_density = 0.0_f64;
        for (rotation, sign) in [(full,-1.0),(twice,1.0),(composed,-1.0)] {
            for i in 0..2 {
                for j in 0..2 {
                    let [re,im] = rotation.u[i][j];
                    let exact = if i==j {sign} else {0.0};
                    worst_u=worst_u.max((re-exact).abs()).max(im.abs());
                }
                let length = rotation.u[i].iter().map(|[re,im]| re*re+im*im).sum::<f64>();
                assert!((length-1.0).abs()<2.0e-14);
            }
            let transformed = density.rotated(&rotation).unwrap();
            for (actual, reference) in [(&transformed.aa,&density.aa),(&transformed.ab,&density.ab),
                                        (&transformed.ba,&density.ba),(&transformed.bb,&density.bb)] {
                worst_density=worst_density.max((actual.re[(0,0)]-reference.re[(0,0)]).abs())
                    .max((actual.im[(0,0)]-reference.im[(0,0)]).abs());
            }
            assert!((transformed.aa.re[(0,0)]+transformed.bb.re[(0,0)]-1.0).abs()<2.0e-14);
            assert!(transformed.aa.re[(0,0)]-transformed.bb.re[(0,0)]>0.49);
            assert!((transformed.ab.re[(0,0)]-transformed.ba.re[(0,0)]).abs()<2.0e-14);
            assert!((transformed.ab.im[(0,0)]+transformed.ba.im[(0,0)]).abs()<2.0e-14);
        }
        assert!(worst_u<2.0e-14 && worst_density<2.0e-14);
        println!("SU(2) double-cover spinor {worst_u:.3e}, physical density {worst_density:.3e}");
    }

    #[test]
    fn a_spiral_sector_requires_a_texture_that_closes_on_the_supercell() {
        let lattice = super::Lattice::new([[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]]).unwrap();
        for (q, valid) in [
            (std::f64::consts::FRAC_PI_2, false),
            (std::f64::consts::PI, true),
        ] {
            let sector = super::SpiralSector::of(
                super::SpinSpiral { q_s: [q, 0., 0.] },
                &super::SpinRotation::identity(),
                &lattice,
                [2, 1, 1],
                &[0, 1],
                1,
            );
            assert_eq!(sector.is_ok(), valid);
        }
    }

    #[test]
    fn spin_rotations_are_invariant_to_extreme_axis_scaling() {
        let reference = super::SpinRotation::about([1.0, 0.0, 0.0], 1.2).unwrap();
        for scale in [f64::from_bits(1), 1e-200, 1.0, 1e200, f64::MAX] {
            let other = super::SpinRotation::about([scale, 0.0, 0.0], 1.2).unwrap();
            assert_eq!(other.so3(), reference.so3());
            assert!(other.unitarity_residual() < 1e-15);
        }
        assert!(super::SpinRotation::about([f64::INFINITY, 0.0, 0.0], 1.0).is_err());
    }

    use super::*;
    use crate::calculator::GxtbCalculator;
    use crate::integrals::GeneratedScfOptions;
    use crate::molecule::{CoordinateUnit, Molecule};
    use crate::parameters::ParameterStore;

    fn water_cation_state() -> (GeneratedScfState, Molecule) {
        let calculator =
            GxtbCalculator::new(ParameterStore::from_path("data/parameters").expect("parameters"));
        let water =
            Molecule::from_xyz_file("data/water.xyz", CoordinateUnit::Angstrom).expect("water");
        let molecule =
            Molecule::with_charge_and_multiplicity(water.atoms().to_vec(), 1, 2).expect("doublet");
        let state = calculator
            .generate_scf_state(&molecule, GeneratedScfOptions::default())
            .expect("water cation SCF");
        (state, molecule)
    }

    /// THE gate this whole module is shaped around, in the form that is
    /// reachable before the SCF exists: the collinear limit of the
    /// non-collinear shell magnetization is BIT-IDENTICAL to the UHF Mulliken
    /// route, and the transverse components are EXACTLY zero.
    ///
    /// `m_z` is bit-identical by construction (it is the difference of the two
    /// production populations, not the population of a difference), and that
    /// is the point: the structure was designed so the gate can pass, rather
    /// than the gate being hoped for after the fact.
    #[test]
    fn the_collinear_limit_of_the_magnetization_is_bit_identical_to_uhf() {
        let (state, _molecule) = water_cation_state();
        let alpha = state
            .electronic_state
            .alpha_density
            .as_ref()
            .expect("alpha density");
        let beta = state
            .electronic_state
            .beta_density
            .as_ref()
            .expect("beta density");
        let potential = &state.scc_potential;
        let density = SpinBlockDensity::from_collinear(alpha, beta).expect("collinear embedding");
        let magnetization = density
            .shell_magnetization(&potential.overlap, &potential.ao_shell, state.shell_count)
            .expect("shell magnetization");

        let uhf_alpha = mulliken_shell_populations(
            alpha,
            &potential.overlap,
            &potential.ao_shell,
            state.shell_count,
        )
        .expect("alpha populations");
        let uhf_beta = mulliken_shell_populations(
            beta,
            &potential.overlap,
            &potential.ao_shell,
            state.shell_count,
        )
        .expect("beta populations");

        let mut total = 0.0;
        for shell in 0..state.shell_count {
            assert_eq!(
                magnetization[shell][0], 0.0,
                "shell {shell}: m_x must be exactly zero in the collinear limit"
            );
            assert_eq!(
                magnetization[shell][1], 0.0,
                "shell {shell}: m_y must be exactly zero in the collinear limit"
            );
            let expected = uhf_alpha[shell] - uhf_beta[shell];
            assert_eq!(
                magnetization[shell][2].to_bits(),
                expected.to_bits(),
                "shell {shell}: m_z {} is not BIT-IDENTICAL to the UHF route {expected}",
                magnetization[shell][2]
            );
            total += magnetization[shell][2];
        }
        // A doublet cation carries one unpaired electron: the magnetization
        // sums to 2<S_z> = 1. This is a physics anchor on the sign and
        // normalization of m_z, not just on the plumbing.
        assert!(
            (total - 1.0).abs() <= 1.0e-8,
            "the total m_z of a doublet must be 1, got {total}"
        );
    }

    /// The symmetric dual population coincides EXACTLY with the production
    /// Mulliken routine on a symmetric argument, so introducing it changes no
    /// collinear number; it differs only where theory §15.26 says it must, on
    /// a non-Hermitian block.
    #[test]
    fn the_symmetric_dual_population_matches_mulliken_on_symmetric_input() {
        let (state, _molecule) = water_cation_state();
        let potential = &state.scc_potential;
        let alpha = state
            .electronic_state
            .alpha_density
            .as_ref()
            .expect("alpha density");
        let dual = symmetric_dual_shell_populations(
            alpha,
            &potential.overlap,
            &potential.ao_shell,
            state.shell_count,
        )
        .expect("dual populations");
        let plain = mulliken_shell_populations(
            alpha,
            &potential.overlap,
            &potential.ao_shell,
            state.shell_count,
        )
        .expect("Mulliken populations");
        for shell in 0..state.shell_count {
            // Threshold: 1e-14 absolute. The two forms differ only in the
            // ORDER of identical products for a symmetric argument.
            assert!(
                (dual[shell] - plain[shell]).abs() <= 1.0e-14,
                "shell {shell}: {} vs {}",
                dual[shell],
                plain[shell]
            );
        }

        // ... and they genuinely differ on a NON-Hermitian block, so the
        // distinction is not vacuous.
        let n = alpha.nrows();
        let mut skew = Matrix::zeros(n, n);
        skew[(0, n - 1)] = 1.0;
        let dual_skew = symmetric_dual_shell_populations(
            &skew,
            &potential.overlap,
            &potential.ao_shell,
            state.shell_count,
        )
        .expect("dual");
        let plain_skew = mulliken_shell_populations(
            &skew,
            &potential.overlap,
            &potential.ao_shell,
            state.shell_count,
        )
        .expect("plain");
        let difference: f64 = dual_skew
            .iter()
            .zip(plain_skew.iter())
            .fold(0.0_f64, |acc, (a, b)| acc.max((a - b).abs()));
        assert!(
            difference > 1.0e-6,
            "the symmetric dual must differ from the plain population on a non-Hermitian block, \
             otherwise the transverse magnetization convention is untested ({difference:e})"
        );
    }

    /// The collinear embedding is exactly Hermitian, and the charge density is
    /// the sum of the two diagonal blocks.
    #[test]
    fn the_collinear_embedding_is_hermitian_and_carries_the_charge_density() {
        let (state, _molecule) = water_cation_state();
        let alpha = state
            .electronic_state
            .alpha_density
            .as_ref()
            .expect("alpha density");
        let beta = state
            .electronic_state
            .beta_density
            .as_ref()
            .expect("beta density");
        let density = SpinBlockDensity::from_collinear(alpha, beta).expect("embedding");
        // Threshold: 1e-12 absolute — the SCF densities are symmetric to
        // solver precision, not exactly.
        assert!(density.hermiticity_residual() <= 1.0e-12);
        let charge = density.charge_density().expect("charge density");
        let mut expected = alpha.clone();
        expected.add_assign(beta).expect("same shape");
        let drift = charge.sub(&expected).expect("same shape").max_abs();
        assert_eq!(drift, 0.0, "n = P^aa + P^bb must be exact");
        assert_eq!(density.nao(), alpha.nrows());
    }

    /// Trap (a): only one exchange route can satisfy the bit-identity gate,
    /// and asking for the other one is refused as an INPUT error.
    #[test]
    fn only_the_uhf_operation_order_can_satisfy_the_bit_identity_gate() {
        NoncollinearExchangeRoute::AddSubtractInUhfOperationOrder
            .require_bit_identical_collinear_limit()
            .expect("the UHF operation order is the admissible route");
        let error = NoncollinearExchangeRoute::StripExchangeFromChargeFock
            .require_bit_identical_collinear_limit()
            .unwrap_err();
        assert!(
            matches!(error, GxtbError::InvalidInput(_)),
            "expected InvalidInput, got {error:?}"
        );
    }

    /// Trap (b): the two overlap structures are distinct values, so the
    /// rotating frame cannot silently inherit the Kronecker form.
    #[test]
    fn the_rotating_frame_overlap_is_not_the_kronecker_identity() {
        assert_ne!(
            RotatingFrameOverlap::KroneckerIdentity,
            RotatingFrameOverlap::SpinBlockValued
        );
    }

    /// The Heisenberg / frozen-magnon conventions: sign, scaling and the
    /// guard on `M`.
    #[test]
    fn the_spiral_energy_mappings_state_their_convention() {
        // A spiral that COSTS energy gives a positive magnon frequency and a
        // positive (ferromagnetic, in the H = -sum J S.S convention) J.
        let omega = frozen_magnon_frequency(-0.9, -1.0, 2.0).expect("M > 0");
        assert!((omega - 0.2).abs() < 1.0e-15, "omega = {omega}");
        let j = heisenberg_exchange(-0.9, -1.0, 2.0).expect("M > 0");
        assert!((j + 0.1).abs() < 1.0e-15, "J = {j}");
        // Scaling: omega ~ 1/M, J ~ 1/M^2.
        let omega_half = frozen_magnon_frequency(-0.9, -1.0, 4.0).expect("M > 0");
        assert!((omega_half - omega / 2.0).abs() < 1.0e-15);
        let j_quarter = heisenberg_exchange(-0.9, -1.0, 4.0).expect("M > 0");
        assert!((j_quarter - j / 4.0).abs() < 1.0e-15);
        assert!(frozen_magnon_frequency(0.0, 0.0, 0.0).is_err());
        assert!(heisenberg_exchange(0.0, 0.0, -1.0).is_err());
    }

    /// Every non-collinear entry point refuses with a typed, stage-named
    /// deferral, and the spiral refusal names the SUB-stage that applies.
    ///
    /// `spiral_energy` is the ROTATING-FRAME entry point, so it refuses at
    /// EVERY `q_s` — `q_s = 0` included — and points at the lab-frame routine
    /// that does compute (the commensurate lab-frame spin spiral, [`lab_frame_spiral_energy`]). Until
    /// the `q_s = 0` branch named the molecular noncollinear SCF and the commensurate lab-frame spin spiral instead, on the
    /// (incorrect) premise that no spin-polarized periodic reference existed.
    #[test]
    fn the_noncollinear_entry_points_name_stage_d9() {
        let (state, _molecule) = water_cation_state();
        let collinear = spiral_energy(
            &state,
            SpinSpiral { q_s: [0.0; 3] },
            RotatingFrameOverlap::KroneckerIdentity,
        )
        .unwrap_err();
        let GxtbError::NotImplemented { feature, stage } = &collinear else {
            panic!("expected a typed deferral, got {collinear:?}");
        };
        assert!(
            stage.starts_with("noncollinear g-xTB "),
            "unexpected stage {stage:?}"
        );
        assert!(
            feature.contains("the rotating-frame spin spiral")
                && feature.contains("even at q_s = 0"),
            "the sub-stage must be named, and the q_s = 0 case is NOT an exception: {feature}"
        );
        assert!(
            feature.contains("lab_frame_spiral_energy"),
            "the refusal must point at the entry point that DOES compute: {feature}"
        );

        let spiral = spiral_energy(
            &state,
            SpinSpiral {
                q_s: [0.1, 0.0, 0.0],
            },
            RotatingFrameOverlap::SpinBlockValued,
        )
        .unwrap_err();
        let GxtbError::NotImplemented { feature, .. } = &spiral else {
            panic!("expected a typed deferral");
        };
        assert!(
            feature.contains("the rotating-frame spin spiral")
                && feature.contains("the primitive-cell Fock"),
            "the rotating-frame refusal must name its blocker: {feature}"
        );

        // The magnon channel's refusals moved to `spin::magnon` with the
        // signature change (a shell × shell matrix, not a scalar): a PERIODIC
        // state is the typed commensurate lab-frame spin spiral/the rotating-frame spin spiral deferral, a molecular `q ≠ 0` is an
        // `InvalidInput` about the request. Both are gated there.
    }

    /// The magnon perturbation's rows are stated, and the reason it is not a
    /// `Perturbation` implementor is a value a wiring stage can read.
    #[test]
    fn the_magnon_perturbation_records_the_missing_kernel_sector() {
        let magnon = MagnonPerturbation {
            q: [0.25, 0.0, 0.0],
        };
        assert_eq!(magnon.spin(), PerturbationSpin::SpinFlip);
        assert_eq!(
            magnon.k_coupling(),
            KCoupling::Bloch {
                q: [0.25, 0.0, 0.0]
            }
        );
        assert!(!magnon.has_overlap_response());
        assert!(
            magnon.missing_kernel_sector().contains("transverse W"),
            "the reason must name the leg that would be dropped"
        );
    }

    /// TASK-1 GATE: the bilinear generalization of the stage's kernel adjoint
    /// reproduces the PRODUCTION `lambda / ri / gamma / bocorr` adjoints BIT
    /// FOR BIT when both of its slots are closed on the same density.
    ///
    /// This is the gate that had to pass before anything was built on top: the
    /// production `kfock_unified_with_adjoint` exposes only the diagonal
    /// `B(Σ̄[P], P)` of a bilinear form, and the spin-off-diagonal exchange ring
    /// needs `B(P^{αβ}, P^{βα})` — two DIFFERENT matrices. Splitting the form
    /// open is only legitimate if the diagonal is unchanged to the last bit.
    ///
    /// Measured on the doublet water cation (α channel, 4 shells / 3 atoms):
    ///
    /// ```text
    ///   max |λ_adjoint|   = 1.146056e0    (non-vacuity)
    ///   max |ri_adjoint|  = 1.155647e0
    ///   max |γ_adjoint|   = 5.778236e-1
    ///   max |κ_adjoint|   = 8.966257e-2
    ///   words compared    = 45  (16 λ + 16 γ + 9 κ + 4 ri)
    ///   bit mismatches    = 0
    /// ```
    ///
    /// Without the non-vacuity asserts this test would pass on an
    /// implementation that returned all zeros from BOTH routes.
    #[test]
    fn the_bilinear_stage_kernel_adjoint_reproduces_production_bit_for_bit() {
        use crate::formula::fock::{kfock_energy_stage_seed, kfock_unified_with_adjoint};
        let (state, density) = collinear_fixture();
        let potential = &state.scc_potential;
        let alpha = density.aa.re.clone();
        let mut total = alpha.clone();
        total.add_assign(&density.bb.re).expect("shape");
        let charges = crate::scf::mulliken_shell_charges(
            &potential.reference_shell_populations,
            &total,
            &potential.overlap,
            &potential.ao_shell,
        )
        .expect("shell charges");
        let raw = potential
            .unified_exchange_kernel_inputs(&charges)
            .expect("the fixture has the unified exchange on");
        let reference = kfock_unified_with_adjoint(
            &alpha,
            &potential.overlap,
            &raw.g_shell,
            &raw.k_atom,
            &raw.shell_lambda,
            &raw.ri,
            &potential.ao_shell,
            &raw.ao_atom,
        )
        .expect("production adjoint sweep");
        let seed = kfock_energy_stage_seed(&alpha);
        let mine = crate::formula::fock::kfock_stage_kernel_adjoints(
            &seed,
            &alpha,
            &potential.overlap,
            &raw.g_shell,
            &raw.k_atom,
            &raw.shell_lambda,
            &raw.ri,
            &potential.ao_shell,
            &raw.ao_atom,
        )
        .expect("bilinear adjoint");

        let ri_scale = reference
            .ri_adjoint
            .iter()
            .fold(0.0_f64, |acc, v| acc.max(v.abs()));
        println!(
            "kernel adjoints: max |λ| = {:.6e}, max |ri| = {ri_scale:.6e}, max |γ| = {:.6e}, \
             max |κ| = {:.6e}",
            reference.lambda_adjoint.max_abs(),
            reference.gamma_adjoint.max_abs(),
            reference.bocorr_adjoint.max_abs()
        );
        // NON-VACUITY: every comparison below is `to_bits`, which two all-zero
        // objects would satisfy trivially.
        assert!(
            reference.lambda_adjoint.max_abs() > 1.0e-6,
            "the λ adjoint is not resolvably nonzero ({:e})",
            reference.lambda_adjoint.max_abs()
        );
        assert!(
            ri_scale > 1.0e-6,
            "the ri adjoint is not resolvably nonzero ({ri_scale:e})"
        );
        assert!(
            reference.gamma_adjoint.max_abs() > 1.0e-6,
            "the γ adjoint is not resolvably nonzero"
        );
        assert!(
            reference.bocorr_adjoint.max_abs() > 1.0e-6,
            "the κ adjoint is not resolvably nonzero"
        );

        let mut compared = 0usize;
        for (name, mine, reference) in [
            ("lambda", &mine.lambda, &reference.lambda_adjoint),
            ("gamma", &mine.gamma, &reference.gamma_adjoint),
            ("bocorr", &mine.bocorr, &reference.bocorr_adjoint),
        ] {
            assert_eq!(mine.nrows(), reference.nrows(), "{name}: rows");
            for (a, b) in mine.data().iter().zip(reference.data().iter()) {
                assert_eq!(
                    a.to_bits(),
                    b.to_bits(),
                    "{name}_adjoint: the bilinear route is not BIT-IDENTICAL ({a:e} vs {b:e})"
                );
                compared += 1;
            }
        }
        for (a, b) in mine.ri.iter().zip(reference.ri_adjoint.iter()) {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "ri_adjoint: {a:e} vs {b:e} — not BIT-IDENTICAL"
            );
            compared += 1;
        }
        println!("kernel adjoints compared bit for bit: {compared} f64 words");
        assert!(compared >= 4);
    }

    /// TASK-1 GATE (the leg that was missing): the non-collinear `λ(q)`
    /// level-shift Fock reduces to the UHF swap's `2(resp[P_α] + resp[P_β])`.
    ///
    /// It is NOT bit-identical and must not claim to be: production maps EACH
    /// spin's `λ` adjoint to AO and sums the two AO matrices, while the spin
    /// ring sums the `λ` adjoints first and maps once. The two associations of
    /// the same linear map differ at f64 rounding, which is exactly why
    /// [`noncollinear_spinor_focks`] keeps dispatching a collinear density to
    /// the production route rather than evaluating the general form.
    ///
    /// Measured on the doublet water cation:
    ///
    /// ```text
    ///   max |resp^{NC} − 2(resp_α + resp_β)| = 3.469e-18
    ///   max |2(resp_α + resp_β)|             = 2.5368e-2   (non-vacuity)
    ///   max |resp^{NC}| on the ROTATED (genuinely non-collinear) density
    ///                                        = 2.5368e-2
    /// ```
    #[test]
    fn the_noncollinear_lambda_response_reduces_to_the_uhf_swap() {
        let (state, density) = collinear_fixture();
        let potential = &state.scc_potential;
        let alpha = density.aa.re.clone();
        let beta = density.bb.re.clone();
        let mut total = alpha.clone();
        total.add_assign(&beta).expect("shape");
        let charges = crate::scf::mulliken_shell_charges(
            &potential.reference_shell_populations,
            &total,
            &potential.overlap,
            &potential.ao_shell,
        )
        .expect("shell charges");
        let components = |p: &Matrix| {
            potential
                .unified_exchange_components(p, &charges)
                .expect("components")
                .expect("the fixture has the unified exchange on")
        };
        let mut reference = components(&alpha).lambda_response_fock;
        reference
            .add_assign(&components(&beta).lambda_response_fock)
            .expect("shape");
        let reference = reference.scaled(2.0);
        let exchange =
            noncollinear_exchange(potential, &charges, &density, ExchangePairing::ChainTrace)
                .expect("exchange")
                .expect("the fixture has the unified exchange on");
        let scale = reference.max_abs();
        let gap = exchange
            .lambda_response_fock
            .sub(&reference)
            .expect("shape")
            .max_abs();
        println!(
            "λ(q) level shift: max |resp^NC − 2(resp_α+resp_β)| = {gap:.3e}, scale = {scale:.4e}"
        );
        assert!(
            scale > 1.0e-6,
            "the λ(q) level-shift leg is not resolvably nonzero ({scale:e}) — this comparison \
             would then pass on an implementation that returned a zero matrix, which is exactly \
             the failure mode this leg was added to remove"
        );
        // Threshold: 1e-12 ABSOLUTE on a Fock leg of scale 1.5e-2.
        assert!(
            gap <= 1.0e-12,
            "the non-collinear λ(q) response does not reduce to the UHF swap ({gap:e}, scale \
             {scale:e})"
        );

        // …and it is genuinely populated off the collinear manifold, so the
        // reduction above is not the only thing being tested.
        let rotated = density.rotated(&tilt()).expect("rotation");
        let rotated_exchange =
            noncollinear_exchange(potential, &charges, &rotated, ExchangePairing::ChainTrace)
                .expect("exchange")
                .expect("the fixture has the unified exchange on");
        let rotated_scale = rotated_exchange.lambda_response_fock.max_abs();
        println!("λ(q) level shift on the rotated density: max |resp^NC| = {rotated_scale:.4e}");
        assert!(
            rotated_scale > 1.0e-6,
            "the λ(q) leg vanished on a non-collinear density ({rotated_scale:e})"
        );
        // The kernel adjoints themselves must be resolvably nonzero — the
        // object the whole generalization is about.
        let adjoint_scale = rotated_exchange.kernel_adjoints.max_abs();
        assert!(
            adjoint_scale > 1.0e-6,
            "the non-collinear kernel adjoints are not resolvably nonzero ({adjoint_scale:e})"
        );
    }

    /// The λ(q) leg is SU(2) INVARIANT as an energy derivative: rotating the
    /// density must not move `∂E_x^{NC}/∂λ` (λ is a real spin-free parameter,
    /// theory §15.5 item 5), nor the real spin-diagonal Fock it produces.
    ///
    /// Measured on the doublet water cation, 0.7 rad about `(1,1,1)/√3`:
    ///
    /// ```text
    ///   max |λ_adj' − λ_adj|         = 4.441e-16   (gate ≤ 1e-10)
    ///   max |λ_adj|                  = 3.0923e0    (non-vacuity)
    ///   max |resp^{NC}' − resp^{NC}| = 6.939e-18
    ///   max |P^{αβ}|                 = 2.2516e-1   (the state really is
    ///                                               non-collinear)
    /// ```
    #[test]
    fn the_exchange_kernel_adjoints_are_su2_invariant() {
        let (state, density) = collinear_fixture();
        let potential = &state.scc_potential;
        let mut total = density.aa.re.clone();
        total.add_assign(&density.bb.re).expect("shape");
        let charges = crate::scf::mulliken_shell_charges(
            &potential.reference_shell_populations,
            &total,
            &potential.overlap,
            &potential.ao_shell,
        )
        .expect("shell charges");
        let rotated = density.rotated(&tilt()).expect("rotation");
        let transverse = rotated.ab.max_abs().max(rotated.ba.max_abs());
        assert!(
            transverse > 1.0e-3,
            "the rotated density is still collinear ({transverse:e}) — the invariance below \
             would be vacuous"
        );
        let of = |d: &SpinBlockDensity| {
            noncollinear_exchange(potential, &charges, d, ExchangePairing::ChainTrace)
                .expect("exchange")
                .expect("the fixture has the unified exchange on")
        };
        let base = of(&density);
        let turned = of(&rotated);
        let lambda_scale = base.kernel_adjoints.lambda.max_abs();
        let lambda_drift = turned
            .kernel_adjoints
            .lambda
            .sub(&base.kernel_adjoints.lambda)
            .expect("shape")
            .max_abs();
        let response_drift = turned
            .lambda_response_fock
            .sub(&base.lambda_response_fock)
            .expect("shape")
            .max_abs();
        println!(
            "λ adjoint drift {lambda_drift:.3e} (scale {lambda_scale:.4e}), λ(q) Fock drift \
             {response_drift:.3e}, max |P^αβ| = {transverse:.4e}"
        );
        assert!(
            lambda_scale > 1.0e-6,
            "the λ adjoint is not resolvably nonzero ({lambda_scale:e})"
        );
        assert!(
            lambda_drift <= 1.0e-10,
            "∂E_x^NC/∂λ is not SU(2) invariant ({lambda_drift:e})"
        );
        assert!(
            response_drift <= 1.0e-10,
            "the λ(q) level-shift Fock is not SU(2) invariant ({response_drift:e})"
        );
    }

    /// The collinear embedding of the converged UHF density.
    fn collinear_fixture() -> (GeneratedScfState, SpinBlockDensity) {
        let (state, _molecule) = water_cation_state();
        let alpha = state
            .electronic_state
            .alpha_density
            .clone()
            .expect("α density");
        let beta = state
            .electronic_state
            .beta_density
            .clone()
            .expect("β density");
        let density = SpinBlockDensity::from_collinear(&alpha, &beta).expect("embedding");
        (state, density)
    }

    /// A rotation that genuinely leaves the collinear manifold: 0.7 rad about
    /// `(1,1,1)/√3`, which has both a transverse and a longitudinal component.
    fn tilt() -> SpinRotation {
        SpinRotation::about([1.0, 1.0, 1.0], 0.7).expect("non-zero axis")
    }

    /// design §9.3 gate (i), in the form that is reachable without the spinor
    /// SCF: the FULL spinor Fock of a COLLINEAR density is BIT-IDENTICAL to
    /// `hessian::cpscf_uhf::unrestricted_spin_g_focks`.
    ///
    /// The only substitution inside [`noncollinear_spinor_focks`] is the spin
    /// term — the charge Fock, the `−K[P_tot] + 2K[P^σ]` swap and the
    /// `λ`-response swap are production's own calls in production's order — so
    /// what this gate actually proves is that the SPINOR spin term of theory
    /// 15.25–15.30 reduces bit for bit, transverse blocks and all.
    ///
    /// Measured on the doublet water cation: every f64 word of `F^{αα}` and
    /// `F^{ββ}` matches on `to_bits`, the transverse blocks are exactly `0.0`,
    /// and `max |F| = 1.056449e0` (non-vacuity).
    #[test]
    fn the_collinear_spinor_fock_is_bit_identical_to_the_uhf_path() {
        use crate::hessian::cpscf_uhf::unrestricted_spin_g_focks;
        let (mut state, density) = collinear_fixture();
        let alpha = density.aa.re.clone();
        let beta = density.bb.re.clone();
        let (reference_alpha, reference_beta) =
            unrestricted_spin_g_focks(&mut state.scc_potential, &alpha, &beta).expect("UHF Focks");
        let spinor = noncollinear_spinor_focks(
            &mut state.scc_potential,
            &density,
            NoncollinearExchangeRoute::AddSubtractInUhfOperationOrder,
        )
        .expect("collinear spinor Fock");
        let scale = spinor.max_abs();
        println!("collinear spinor Fock: max |F| = {scale:.6e}");
        assert!(
            scale > 1.0e-3,
            "the spinor Fock is not resolvably nonzero ({scale:e}) — the bit-identity below \
             would pass on two zero matrices"
        );
        let mut compared = 0usize;
        for (name, mine, reference) in [
            ("αα", &spinor.aa.re, &reference_alpha),
            ("ββ", &spinor.bb.re, &reference_beta),
        ] {
            for (a, b) in mine.data().iter().zip(reference.data().iter()) {
                assert_eq!(
                    a.to_bits(),
                    b.to_bits(),
                    "F^{name}: the spinor route is not BIT-IDENTICAL to unrestricted_spin_g_focks \
                     ({a:e} vs {b:e})"
                );
                compared += 1;
            }
        }
        assert_eq!(compared, 2 * alpha.nrows() * alpha.ncols());
        // The transverse blocks are EXACT zeros, not rounded ones.
        assert_eq!(spinor.transverse_max_abs(), 0.0);
        for block in [&spinor.aa, &spinor.bb] {
            assert_eq!(block.im.max_abs(), 0.0, "a collinear Fock block is real");
        }
    }

    /// The spinor spin term itself, against the production
    /// `spin_energy_and_fock`, on `to_bits` — the piece the gate above
    /// substitutes.
    ///
    /// Measured: `E_spin = -3.155260e-2 Eh` (identical bit pattern),
    /// `max |F_spin| = 5.411137e-2`, `m_z` identical bit for bit, transverse
    /// components and Fock blocks exactly zero.
    #[test]
    fn the_spinor_spin_term_reduces_to_the_production_one_bit_for_bit() {
        let (state, density) = collinear_fixture();
        let potential = &state.scc_potential;
        let alpha = &density.aa.re;
        let beta = &density.bb.re;
        let Some((reference_energy, reference_alpha, reference_beta, reference_m)) = potential
            .spin_energy_and_fock(alpha, beta)
            .expect("spin term")
        else {
            panic!("the water-cation fixture must carry a spin coupling");
        };
        let spinor = noncollinear_spin_energy_and_fock(potential, &density)
            .expect("spinor spin term")
            .expect("the fixture carries W");
        println!(
            "E_spin = {:.6e} Eh (reference {:.6e}), max |F_spin| = {:.6e}",
            spinor.energy,
            reference_energy,
            spinor.fock.max_abs()
        );
        assert!(
            spinor.fock.max_abs() > 1.0e-6,
            "the spin Fock is not resolvably nonzero ({:e})",
            spinor.fock.max_abs()
        );
        assert!(
            reference_energy.abs() > 1.0e-6,
            "the reference spin energy is not resolvably nonzero ({reference_energy:e})"
        );
        assert_eq!(
            spinor.energy.to_bits(),
            reference_energy.to_bits(),
            "E_spin {} vs {reference_energy}",
            spinor.energy
        );
        for shell in 0..reference_m.len() {
            assert_eq!(
                spinor.magnetization[shell][2].to_bits(),
                reference_m[shell].to_bits(),
                "shell {shell}: m_z"
            );
            assert_eq!(spinor.magnetization[shell][0], 0.0);
            assert_eq!(spinor.magnetization[shell][1], 0.0);
        }
        for (name, mine, reference) in [
            ("αα", &spinor.fock.aa.re, &reference_alpha),
            ("ββ", &spinor.fock.bb.re, &reference_beta),
        ] {
            for (a, b) in mine.data().iter().zip(reference.data().iter()) {
                assert_eq!(a.to_bits(), b.to_bits(), "F_spin^{name}: {a:e} vs {b:e}");
            }
        }
        assert_eq!(spinor.fock.transverse_max_abs(), 0.0);
    }

    /// Theory 15.13/15.16 in the collinear limit: the covariant exchange
    /// energy is `2(E_α + E_β)` and its Fock is `2K[P^σ]`.
    ///
    /// This one is NOT bit-identical and must not claim to be: the general
    /// route goes through the trace adjoint `stage^⋆`, and theory 15.11 says
    /// `Sym(stage^⋆[X]) = Sym(stage[X])` only up to the ERI-pairing
    /// remainder that `finalize_ktrue` discards. Measuring that gap is the
    /// point — it is exactly why theory §15.2 says the collinear branch must
    /// call `finalize_ktrue` rather than evaluate (15.15), and why
    /// [`noncollinear_spinor_focks`] branches instead of always evaluating the
    /// general form.
    ///
    /// Measured on the doublet water cation:
    ///
    /// ```text
    ///   E_x^{NC}                    = -1.0950112e0 Eh
    ///   2(E_α + E_β)                = -1.0950112e0 Eh
    ///   |ΔE| / |E|                  = 2.0e-16
    ///   max |F_x^{σσ} − 2K[P^σ]|    = 2.776e-17
    ///   max |2K[P^σ]|               = 6.198e-1    (non-vacuity)
    ///   F_x^{αβ}, F_x^{βα}          = exactly 0
    /// ```
    #[test]
    fn the_noncollinear_exchange_reduces_to_the_uhf_exchange() {
        let (state, density) = collinear_fixture();
        let potential = &state.scc_potential;
        let alpha = density.aa.re.clone();
        let beta = density.bb.re.clone();
        let mut total = alpha.clone();
        total.add_assign(&beta).expect("shape");
        let charges = crate::scf::mulliken_shell_charges(
            &potential.reference_shell_populations,
            &total,
            &potential.overlap,
            &potential.ao_shell,
        )
        .expect("shell charges");
        let components = |p: &Matrix| {
            potential
                .unified_exchange_components(p, &charges)
                .expect("components")
                .expect("the fixture has the unified exchange on")
        };
        let alpha_components = components(&alpha);
        let beta_components = components(&beta);
        let reference_energy = 2.0 * (alpha_components.energy + beta_components.energy);
        let exchange =
            noncollinear_exchange(potential, &charges, &density, ExchangePairing::ChainTrace)
                .expect("exchange")
                .expect("the fixture has the unified exchange on");
        let energy_gap = (exchange.energy - reference_energy).abs();
        let reference_fock = alpha_components.direct_fock.scaled(2.0);
        let fock_scale = reference_fock.max_abs();
        let fock_gap = exchange
            .fock
            .aa
            .re
            .sub(&reference_fock)
            .expect("shape")
            .max_abs();
        println!(
            "E_x^NC = {:.7e} Eh, 2(E_a+E_b) = {reference_energy:.7e} Eh, |ΔE|/|E| = {:.1e}; \
             max |F_x^σσ − 2K[P^σ]| = {fock_gap:.3e}, max |2K| = {fock_scale:.3e}",
            exchange.energy,
            energy_gap / reference_energy.abs()
        );
        assert!(
            reference_energy.abs() > 1.0e-3 && fock_scale > 1.0e-3,
            "the exchange channel is not resolvably nonzero (E {reference_energy:e}, F \
             {fock_scale:e})"
        );
        // Threshold: 1e-12 RELATIVE on the energy. Measured 2.0e-16, i.e.
        // pure f64 accumulation over the 4·nao² products of the trace.
        assert!(
            energy_gap / reference_energy.abs() <= 1.0e-12,
            "E_x^NC vs 2(E_α+E_β): {energy_gap:e} absolute"
        );
        // Threshold: 1e-12 ABSOLUTE on a Fock of scale 6.2e-1. Measured
        // 2.776e-17 — theory 15.11's `Sym(stage^⋆) = Sym(stage)` holds to
        // rounding here, so the residual is NOT the ERI-pairing ambiguity of
        // `response::kernel` (which lives in the ANTIsymmetric part and is
        // ~2e-3 on water); the symmetrization removes it.
        assert!(
            fock_gap <= 1.0e-12,
            "F_x^σσ vs 2K[P^σ]: {fock_gap:e} (scale {fock_scale:e})"
        );
        assert_eq!(
            exchange.fock.transverse_max_abs(),
            0.0,
            "a collinear density has no spin-flip exchange"
        );
    }

    /// THE non-collinear gate: GLOBAL SPIN-ROTATION INVARIANCE (design §9.3
    /// gate (iii), theory §15.1's covariance lemma).
    ///
    /// A collinear density rotated by 0.7 rad about `(1,1,1)/√3` is genuinely
    /// non-collinear, and every SU(2)-invariant quantity must not move.
    /// Measured on the doublet water cation:
    ///
    /// ```text
    ///   ‖U U† − 1‖                        = 0.0 exactly
    ///   max |P^{αβ}|                      = 2.2516e-1   (NON-VACUITY: the
    ///                                                    rotated state really
    ///                                                    is non-collinear)
    ///   max |n' − n|                      = 2.220e-16   (the charge density)
    ///   max_l | |m⃗'_l| − |m⃗_l| |          = 4.441e-16   (max_l |m⃗_l| = 1.1592e0)
    ///   max_l ‖m⃗'_l − R m⃗_l‖              = 3.331e-16   (3-vector covariance)
    ///   |E_spin' − E_spin|                = 2.082e-17   (gate ≤ 1e-10)
    ///   |E_x^{NC}' − E_x^{NC}| (ChainTrace)= 2.220e-16   (gate ≤ 1e-10)
    ///   |E_x' − E_x|          (Frobenius) = 4.8717e-3   (the TRAP: 2.2e13×
    ///                                                    the invariant one)
    /// ```
    ///
    /// The last line is what makes this gate non-vacuous. Theory 15.7 says the
    /// Frobenius pairing `Σ tr((P^{στ})ᵀ stage[P^{στ}])` — which is what the
    /// f64 code accidentally computes, because it coincides with the chain
    /// trace on real symmetric densities (15.8) — picks up `e^{−2iθ}` on the
    /// spin-off-diagonal part and is NOT invariant. Measuring 4.9e-3 Eh of
    /// drift on the same rotated density proves the invariance of the chain
    /// trace is a property of the PAIRING and not an artefact of a rotation
    /// that happened to do nothing.
    #[test]
    fn the_noncollinear_energy_is_invariant_under_a_global_spin_rotation() {
        let (state, density) = collinear_fixture();
        let potential = &state.scc_potential;
        let rotation = tilt();
        let unitarity = rotation.unitarity_residual();
        assert!(unitarity <= 1.0e-14, "‖U U† − 1‖ = {unitarity:e}");
        let rotated = density.rotated(&rotation).expect("rotation");
        let transverse = rotated.ab.max_abs().max(rotated.ba.max_abs());
        println!("rotated density: ‖U U† − 1‖ = {unitarity:.3e}, max |P^αβ| = {transverse:.4e}");
        assert!(
            transverse > 1.0e-3,
            "the rotated density is still collinear (max |P^αβ| = {transverse:e}) — every \
             invariance below would then be vacuous"
        );
        // Threshold: 1e-12 absolute — the rotation is a linear map with
        // O(1) coefficients, so anything above f64 rounding is a bug.
        assert!(
            rotated.hermiticity_residual() <= 1.0e-12,
            "a rotated Hermitian density must stay Hermitian ({:e})",
            rotated.hermiticity_residual()
        );

        let n0 = density.charge_density().expect("n");
        let n1 = rotated.charge_density().expect("n'");
        let charge_drift = n1.sub(&n0).expect("shape").max_abs();
        println!("charge density drift under the rotation: {charge_drift:.3e}");
        assert!(
            charge_drift <= 1.0e-12,
            "n is not invariant ({charge_drift:e})"
        );

        let nshell = potential.reference_shell_populations.len();
        let m0 = density
            .shell_magnetization(&potential.overlap, &potential.ao_shell, nshell)
            .expect("m");
        let m1 = rotated
            .shell_magnetization(&potential.overlap, &potential.ao_shell, nshell)
            .expect("m'");
        let r = rotation.so3();
        let mut norm_drift = 0.0_f64;
        let mut covariance_drift = 0.0_f64;
        let mut moment = 0.0_f64;
        for shell in 0..nshell {
            let norm = |v: &[f64; 3]| (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
            moment = moment.max(norm(&m0[shell]));
            norm_drift = norm_drift.max((norm(&m1[shell]) - norm(&m0[shell])).abs());
            for i in 0..3 {
                let expected: f64 = (0..3).map(|j| r[i][j] * m0[shell][j]).sum();
                covariance_drift = covariance_drift.max((m1[shell][i] - expected).abs());
            }
        }
        println!(
            "|m| invariance {norm_drift:.3e}, 3-vector covariance {covariance_drift:.3e}, \
             max |m| = {moment:.4e}"
        );
        assert!(
            moment > 1.0e-3,
            "the fixture carries no magnetization ({moment:e}) — the rotation gates would be \
             vacuous"
        );
        assert!(
            norm_drift <= 1.0e-10,
            "|m⃗| is not invariant ({norm_drift:e})"
        );
        assert!(
            covariance_drift <= 1.0e-10,
            "m⃗ does not rotate as an SO(3) vector ({covariance_drift:e})"
        );

        let spin_of = |d: &SpinBlockDensity| {
            noncollinear_spin_energy_and_fock(potential, d)
                .expect("spin term")
                .expect("the fixture carries W")
        };
        let spin0 = spin_of(&density);
        let spin1 = spin_of(&rotated);
        let spin_drift = (spin1.energy - spin0.energy).abs();
        println!(
            "E_spin {:.6e} → {:.6e} (drift {spin_drift:.3e})",
            spin0.energy, spin1.energy
        );
        assert!(
            spin0.energy.abs() > 1.0e-6,
            "E_spin is not resolvably nonzero ({:e})",
            spin0.energy
        );
        assert!(
            spin_drift <= 1.0e-10,
            "E_spin is not SU(2) invariant ({spin_drift:e})"
        );

        let mut total = density.aa.re.clone();
        total.add_assign(&density.bb.re).expect("shape");
        let charges = crate::scf::mulliken_shell_charges(
            &potential.reference_shell_populations,
            &total,
            &potential.overlap,
            &potential.ao_shell,
        )
        .expect("shell charges");
        let exchange_of = |d: &SpinBlockDensity, pairing: ExchangePairing| {
            noncollinear_exchange(potential, &charges, d, pairing)
                .expect("exchange")
                .expect("the fixture has the unified exchange on")
                .energy
        };
        let chain0 = exchange_of(&density, ExchangePairing::ChainTrace);
        let chain1 = exchange_of(&rotated, ExchangePairing::ChainTrace);
        let chain_drift = (chain1 - chain0).abs();
        let frobenius0 = exchange_of(&density, ExchangePairing::Frobenius);
        let frobenius1 = exchange_of(&rotated, ExchangePairing::Frobenius);
        let frobenius_drift = (frobenius1 - frobenius0).abs();
        println!(
            "E_x chain trace {chain0:.7e} → {chain1:.7e} (drift {chain_drift:.3e}); Frobenius \
             {frobenius0:.7e} → {frobenius1:.7e} (drift {frobenius_drift:.4e})"
        );
        assert!(
            chain0.abs() > 1.0e-3,
            "E_x is not resolvably nonzero ({chain0:e})"
        );
        assert!(
            chain_drift <= 1.0e-10,
            "the chain-trace exchange is not SU(2) invariant ({chain_drift:e}) — theory rule \
             15.R1 is violated"
        );
        // Theory 15.8: the two pairings COINCIDE on the collinear manifold.
        assert!(
            (frobenius0 - chain0).abs() / chain0.abs() <= 1.0e-12,
            "the two pairings must agree on a real symmetric density (15.8): {frobenius0:e} vs \
             {chain0:e}"
        );
        // …and 15.7: they differ off it, by far more than the gate.
        assert!(
            frobenius_drift > 1.0e-4,
            "the Frobenius pairing did NOT break under this rotation ({frobenius_drift:e}) — the \
             invariance gate above is then not testing the pairing at all"
        );
    }

    /// The exchange Fock is Hermitian and COVARIANT:
    /// `F_x[(U⊗1)P(U⊗1)†] = (U⊗1) F_x[P] (U⊗1)†` (theory 15.4).
    ///
    /// Invariance of the ENERGY does not imply covariance of its gradient
    /// when the gradient is assembled block by block, so this is a separate
    /// statement. Measured on the doublet water cation:
    ///
    /// ```text
    ///   max |F_x[P'] − U F_x[P] U†|  = 5.551e-17   (gate ≤ 1e-10)
    ///   max |F_x|                    = 6.1982e-1   (non-vacuity)
    ///   max |F_x^{αβ}[P']|           = 4.9162e-2   (the transverse block is
    ///                                               genuinely populated)
    ///   Hermiticity residual         = 2.776e-17
    /// ```
    #[test]
    fn the_noncollinear_exchange_fock_is_hermitian_and_covariant() {
        let (state, density) = collinear_fixture();
        let potential = &state.scc_potential;
        let mut total = density.aa.re.clone();
        total.add_assign(&density.bb.re).expect("shape");
        let charges = crate::scf::mulliken_shell_charges(
            &potential.reference_shell_populations,
            &total,
            &potential.overlap,
            &potential.ao_shell,
        )
        .expect("shell charges");
        let rotation = tilt();
        let rotated = density.rotated(&rotation).expect("rotation");
        let fock_of = |d: &SpinBlockDensity| {
            noncollinear_exchange(potential, &charges, d, ExchangePairing::ChainTrace)
                .expect("exchange")
                .expect("the fixture has the unified exchange on")
                .fock
        };
        let base = fock_of(&density);
        let direct = fock_of(&rotated);
        // Rotate the base Fock with the same map (a spinor operator
        // transforms like a spinor density).
        let as_density = SpinBlockDensity {
            aa: base.aa.clone(),
            ab: base.ab.clone(),
            ba: base.ba.clone(),
            bb: base.bb.clone(),
        };
        let expected = as_density.rotated(&rotation).expect("rotation");
        let mut worst = 0.0_f64;
        for (mine, reference) in [
            (&direct.aa, &expected.aa),
            (&direct.ab, &expected.ab),
            (&direct.ba, &expected.ba),
            (&direct.bb, &expected.bb),
        ] {
            worst = worst.max(mine.re.sub(&reference.re).expect("shape").max_abs());
            worst = worst.max(mine.im.sub(&reference.im).expect("shape").max_abs());
        }
        let scale = base.max_abs();
        let transverse = direct.transverse_max_abs();
        let hermiticity = direct.hermiticity_residual();
        println!(
            "F_x covariance drift {worst:.3e}, scale {scale:.4e}, transverse {transverse:.4e}, \
             Hermiticity {hermiticity:.3e}"
        );
        assert!(scale > 1.0e-3, "F_x is not resolvably nonzero ({scale:e})");
        assert!(
            transverse > 1.0e-3,
            "the rotated exchange Fock has no transverse block ({transverse:e}) — the covariance \
             gate would then only test the collinear part"
        );
        assert!(
            worst <= 1.0e-10,
            "F_x is not SU(2) covariant ({worst:e}, scale {scale:e})"
        );
        assert!(
            hermiticity <= 1.0e-10,
            "the exchange Fock is not Hermitian ({hermiticity:e})"
        );
    }

    /// The full spinor Fock of a genuinely NON-COLLINEAR density is now
    /// COMPUTED, is Hermitian without being symmetrized, and is SU(2)
    /// COVARIANT as a whole — the trap-(a) charge/exchange bookkeeping
    /// included, not just the exchange piece
    /// (`the_noncollinear_exchange_fock_is_hermitian_and_covariant` tests only
    /// `K^{NC}`).
    ///
    /// Measured on the doublet water cation, 0.7 rad about `(1,1,1)/√3`:
    ///
    /// ```text
    ///   max |F| (general branch)     = 1.0506e0    (non-vacuity)
    ///   max |F^{αβ}|                 = 7.3529e-2   (genuinely non-collinear)
    ///   max |F[P'] − U F[P] U†|      = 3.331e-16   (gate ≤ 1e-10)
    ///   |E[P'] − E[P]|               = 4.441e-16   (gate ≤ 1e-10, E = -3.0533921224e0)
    ///   Hermiticity residual         = 5.551e-17   (ASSERTED, not imposed)
    /// ```
    #[test]
    fn the_general_spinor_fock_is_covariant_hermitian_and_never_symmetrized() {
        let (mut state, density) = collinear_fixture();
        let rotation = tilt();
        let rotated = density.rotated(&rotation).expect("rotation");
        assert!(!rotated.is_exactly_collinear());
        let route = NoncollinearExchangeRoute::AddSubtractInUhfOperationOrder;
        let base = general_energy_and_focks(&mut state.scc_potential, &density, None)
            .expect("general branch on a collinear density");
        let turned = noncollinear_energy_and_focks(&mut state.scc_potential, &rotated, route)
            .expect("general branch on a rotated density");
        assert!(
            !turned.collinear_branch,
            "the rotated density must take the GENERAL branch"
        );
        let scale = turned.fock.max_abs();
        let transverse = turned.fock.transverse_max_abs();
        println!(
            "general spinor Fock: max |F| = {scale:.4e}, max |F^αβ| = {transverse:.4e}, \
             Hermiticity = {:.3e}",
            turned.hermiticity_residual
        );
        assert!(scale > 1.0e-3, "the Fock is not resolvably nonzero");
        assert!(
            transverse > 1.0e-3,
            "the rotated Fock has no transverse block ({transverse:e}) — the covariance gate \
             below would then only test the collinear part"
        );
        // Rotate the base Fock with the same map and compare.
        let as_density = SpinBlockDensity {
            aa: base.fock.aa.clone(),
            ab: base.fock.ab.clone(),
            ba: base.fock.ba.clone(),
            bb: base.fock.bb.clone(),
        };
        let expected = as_density.rotated(&rotation).expect("rotation");
        let mut worst = 0.0_f64;
        for (mine, reference) in [
            (&turned.fock.aa, &expected.aa),
            (&turned.fock.ab, &expected.ab),
            (&turned.fock.ba, &expected.ba),
            (&turned.fock.bb, &expected.bb),
        ] {
            worst = worst.max(mine.re.sub(&reference.re).expect("shape").max_abs());
            worst = worst.max(mine.im.sub(&reference.im).expect("shape").max_abs());
        }
        let energy_drift = (turned.energy - base.energy).abs();
        println!(
            "F covariance drift {worst:.3e}, |E' − E| = {energy_drift:.3e} (E = {:.10e})",
            base.energy
        );
        assert!(
            base.energy.abs() > 1.0e-3,
            "the energy is not resolvably nonzero ({:e})",
            base.energy
        );
        assert!(
            worst <= 1.0e-10,
            "F^{{στ}} is not SU(2) covariant ({worst:e})"
        );
        assert!(
            energy_drift <= 1.0e-10,
            "the total energy is not SU(2) invariant ({energy_drift:e})"
        );
        // Hermiticity is a MEASUREMENT: the general branch never calls
        // `symmetrize`, so a nonzero residual here would be a real finding.
        assert!(
            turned.hermiticity_residual <= 1.0e-10,
            "the spinor Fock is not Hermitian ({:e})",
            turned.hermiticity_residual
        );
    }

    /// The GENERAL branch, evaluated on a COLLINEAR density, reproduces the
    /// PRODUCTION branch — the statement that the two are one functional
    /// written two ways, and the reason the SCF may dispatch between them.
    ///
    /// It is deliberately NOT a bit-identity: the general branch removes
    /// `K[n] + resp[n]` and adds `K^{NC}[P^{σσ}] + resp^{NC}`, where
    /// production adds `−K[P_tot] + 2K[P^σ]` and
    /// `−resp[P_tot] + 2(resp_α + resp_β)`. Same value, different
    /// associations. Measured on the doublet water cation:
    ///
    /// ```text
    ///   |E_general − E_production|        = 4.441e-16 Eh   (E = -3.05339e0)
    ///   max |F_general − F_production|    = 5.551e-17      (max |F| = 1.0564e0)
    /// ```
    #[test]
    fn the_general_branch_agrees_with_the_production_collinear_branch() {
        let (mut state, density) = collinear_fixture();
        let production = collinear_energy_and_focks(&mut state.scc_potential, &density, None)
            .expect("production branch");
        let general = general_energy_and_focks(&mut state.scc_potential, &density, None)
            .expect("general branch");
        let scale = production.fock.max_abs();
        let mut worst = 0.0_f64;
        for (mine, reference) in [
            (&general.fock.aa, &production.fock.aa),
            (&general.fock.ab, &production.fock.ab),
            (&general.fock.ba, &production.fock.ba),
            (&general.fock.bb, &production.fock.bb),
        ] {
            worst = worst.max(mine.re.sub(&reference.re).expect("shape").max_abs());
            worst = worst.max(mine.im.sub(&reference.im).expect("shape").max_abs());
        }
        let energy_gap = (general.energy - production.energy).abs();
        println!(
            "general vs production: |ΔE| = {energy_gap:.3e} (E = {:.5e}), max |ΔF| = {worst:.3e} \
             (max |F| = {scale:.4e})",
            production.energy
        );
        assert!(
            scale > 1.0e-3 && production.energy.abs() > 1.0e-3,
            "the comparison is vacuous: the production branch returned nothing resolvable \
             (max |F| = {scale:e}, E = {:e})",
            production.energy
        );
        // Threshold: 1e-10 absolute on a Fock of scale 1.06 and an energy of
        // scale 1.6 — twelve orders below the objects compared.
        assert!(
            energy_gap <= 1.0e-10,
            "the two branches disagree on the energy ({energy_gap:e})"
        );
        assert!(
            worst <= 1.0e-10,
            "the two branches disagree on the Fock ({worst:e})"
        );
    }

    /// The SCF options both sides of the bit-identity gate run with: DIIS off
    /// (production's window is a PER-SPIN mixer, so a joint spinor window
    /// would be a different trajectory — the spinor SCF refuses it by name)
    /// and no level shift.
    fn gate_scf_options() -> ScfOptions {
        ScfOptions {
            diis_size: 1,
            level_shift: 0.0,
            max_cycles: 200,
            verbose: false,
            ..ScfOptions::default()
        }
    }

    /// design §9.3 GATE (i), in its strongest form: the COLLINEAR limit of the
    /// spinor SCF is BIT-IDENTICAL to the generic UHF driver
    /// (`scf::run_unrestricted_scf_with_potential`) — converged energy, both
    /// spin Focks and both spin densities, every f64 word.
    ///
    /// The two loops are the same algorithm, and every step of the spinor loop
    /// has an exactly-collinear branch that IS the production call: the Fock
    /// (`collinear_energy_and_focks` = `unrestricted_spin_g_focks`'s sequence),
    /// the eigenproblem (`generalized_symmetric_eigen` on the two real blocks),
    /// the density (`spin_density_from_orbitals`), the mixing
    /// (`Matrix::symmetrize`) and both RMS metrics (`spinor_pair_rms`, whose
    /// `2·nao²` normalization is production's `pair_rms`).
    ///
    /// Measured on the doublet water cation:
    ///
    /// ```text
    ///   cycles                       = 57  (both)
    ///   E_electronic                 = -6.60082013e0 Eh   (bit-identical)
    ///   max |F^α|                    = 6.6561e-1          (non-vacuity)
    ///   f64 words compared           = 145  (= 1 + 4·nao², nao = 6)
    ///   bit mismatches               = 0
    ///   Fock Hermiticity residual    = 0.0 exactly (production symmetrizes)
    ///   max |P^{αβ}| of the result   = 0.0 exactly
    /// ```
    ///
    /// Without the non-vacuity assert this would pass on an implementation
    /// that returned zero Focks and a zero energy from BOTH routes.
    #[test]
    fn the_collinear_spinor_scf_is_bit_identical_to_the_uhf_driver() {
        use crate::scf::{UnrestrictedScfInput, run_unrestricted_scf_with_potential};
        let (mut state, density) = collinear_fixture();
        let options = gate_scf_options();
        let route = NoncollinearExchangeRoute::AddSubtractInUhfOperationOrder;
        let h_core = extract_core_hamiltonian(&mut state, route).expect("h_core");
        let overlap = state.scc_potential.overlap.clone();
        let alpha_electrons = 5usize;
        let beta_electrons = 4usize;

        let reference = {
            let input = UnrestrictedScfInput {
                h_core: h_core.clone(),
                overlap: overlap.clone(),
                alpha_electrons,
                beta_electrons,
                initial_alpha_density: Some(density.aa.re.clone()),
                initial_beta_density: Some(density.bb.re.clone()),
            };
            run_unrestricted_scf_with_potential(&input, &mut state.scc_potential, &options)
                .expect("UHF driver")
        };
        let mine = {
            let input = NoncollinearScfInput {
                h_core,
                overlap,
                occupation: SpinorOccupation::FixedSz {
                    alpha_electrons,
                    beta_electrons,
                },
                initial: density.clone(),
                route,
            };
            run_noncollinear_scf(&input, &mut state.scc_potential, &options).expect("spinor SCF")
        };
        println!(
            "spinor SCF: E = {:.8e} Eh in {} cycles (UHF {:.8e} in {}), max |F^α| = {:.4e}, \
             Hermiticity {:.3e}",
            mine.energy_electronic,
            mine.cycles,
            reference.energy_electronic,
            reference.cycles,
            mine.fock.aa.re.max_abs(),
            mine.fock_hermiticity_residual
        );
        assert!(
            mine.converged && reference.converged,
            "both SCFs must converge for the comparison to mean anything (spinor {}, UHF {})",
            mine.converged,
            reference.converged
        );
        // NON-VACUITY: everything below is `to_bits`, which two all-zero runs
        // would satisfy.
        assert!(
            reference.energy_electronic.abs() > 1.0,
            "the reference energy is not resolvably nonzero ({:e})",
            reference.energy_electronic
        );
        assert!(
            mine.fock.aa.re.max_abs() > 1.0e-3,
            "the spinor Fock is not resolvably nonzero"
        );
        assert_eq!(mine.cycles, reference.cycles, "cycle count");
        assert_eq!(
            mine.energy_electronic.to_bits(),
            reference.energy_electronic.to_bits(),
            "E_electronic {} vs {}",
            mine.energy_electronic,
            reference.energy_electronic
        );
        let mut compared = 1usize;
        for (name, mine, reference) in [
            ("F^αα", &mine.fock.aa.re, &reference.alpha_fock),
            ("F^ββ", &mine.fock.bb.re, &reference.beta_fock),
            ("P^αα", &mine.density.aa.re, &reference.alpha_density),
            ("P^ββ", &mine.density.bb.re, &reference.beta_density),
        ] {
            for (a, b) in mine.data().iter().zip(reference.data().iter()) {
                assert_eq!(
                    a.to_bits(),
                    b.to_bits(),
                    "{name}: the spinor SCF is not BIT-IDENTICAL to the UHF driver ({a:e} vs {b:e})"
                );
                compared += 1;
            }
        }
        println!("spinor SCF compared bit for bit: {compared} f64 words");
        assert_eq!(compared, 1 + 4 * mine.density.nao() * mine.density.nao());
        assert_eq!(
            mine.transverse_density_max_abs, 0.0,
            "a collinear run must leave the transverse density an EXACT zero"
        );
        assert!(mine.collinear_branch, "the production branch must have run");
    }

    /// design §9.3 GATE (iii) at SCF level: a spinor SCF started from a TILTED
    /// density converges to the SAME energy as one started collinear, while
    /// staying genuinely non-collinear.
    ///
    /// This is a stronger statement than the frozen-density invariance gate:
    /// the two runs take DIFFERENT code branches for every Fock build (the
    /// collinear start stays on the production route forever, the tilted one
    /// on the covariant route), and both are driven by the SAME `2n` complex
    /// pencil, so it tests the branch equivalence, the covariance of the
    /// solver and the covariance of the functional at once.
    ///
    /// Measured on the doublet water cation (0.7 rad about `(1,1,1)/√3`):
    ///
    /// ```text
    ///   E(collinear start)  = -6.60082013e0 Eh   in 57 cycles
    ///   E(tilted start)     = -6.60082013e0 Eh   in 57 cycles
    ///   |ΔE|                = 3.553e-15 Eh       (gate ≤ 1e-10)
    ///   max |P^{αβ}|        = 2.3485e-1          (NON-VACUITY: the converged
    ///                                             state really is non-collinear)
    ///   Fock Hermiticity    = 5.551e-17          (ASSERTED, never symmetrized)
    ///   density Hermiticity = 0.0 exactly
    /// ```
    #[test]
    fn the_noncollinear_scf_energy_is_invariant_under_a_global_spin_rotation() {
        let (mut state, density) = collinear_fixture();
        let options = gate_scf_options();
        let route = NoncollinearExchangeRoute::AddSubtractInUhfOperationOrder;
        let h_core = extract_core_hamiltonian(&mut state, route).expect("h_core");
        let overlap = state.scc_potential.overlap.clone();
        let occupation = SpinorOccupation::Aufbau { electrons: 9 };
        let run = |potential: &mut GeneratedSccPotential, initial: SpinBlockDensity| {
            let input = NoncollinearScfInput {
                h_core: h_core.clone(),
                overlap: overlap.clone(),
                occupation,
                initial,
                route,
            };
            run_noncollinear_scf(&input, potential, &options)
        };
        let straight = run(&mut state.scc_potential, density.clone()).expect("collinear-start SCF");
        let rotated_start = density.rotated(&tilt()).expect("rotation");
        let tilted = run(&mut state.scc_potential, rotated_start).expect("tilted-start SCF");
        let drift = (tilted.energy_electronic - straight.energy_electronic).abs();
        println!(
            "spinor SCF: E(collinear) = {:.8e} ({} cycles), E(tilted) = {:.8e} ({} cycles), \
             |ΔE| = {drift:.3e}; max |P^αβ| = {:.4e}; Hermiticity F {:.3e} / P {:.3e}",
            straight.energy_electronic,
            straight.cycles,
            tilted.energy_electronic,
            tilted.cycles,
            tilted.transverse_density_max_abs,
            tilted.fock_hermiticity_residual,
            tilted.density_hermiticity_residual
        );
        assert!(
            straight.converged && tilted.converged,
            "both runs must converge (collinear {}, tilted {}); warnings: {:?} {:?}",
            straight.converged,
            tilted.converged,
            straight.warnings,
            tilted.warnings
        );
        // NON-VACUITY: without this the invariance below would pass on a run
        // that quietly collapsed back onto the collinear manifold, which is
        // exactly the failure mode a "non-collinear SCF" can hide.
        assert!(
            tilted.transverse_density_max_abs > 1.0e-3,
            "the tilted SCF converged back to a COLLINEAR state (max |P^αβ| = {:e}) — the \
             rotation-invariance statement would then be about a collinear calculation",
            tilted.transverse_density_max_abs
        );
        assert!(
            !tilted.collinear_branch,
            "the tilted run must have taken the covariant branch"
        );
        assert!(
            straight.energy_electronic.abs() > 1.0,
            "the energy is not resolvably nonzero"
        );
        assert!(
            drift <= 1.0e-10,
            "the converged non-collinear energy is not SU(2) invariant ({drift:e})"
        );
        // Hermiticity ASSERTED, never imposed.
        assert!(
            tilted.fock_hermiticity_residual <= 1.0e-10,
            "the converged spinor Fock is not Hermitian ({:e})",
            tilted.fock_hermiticity_residual
        );
        assert!(
            tilted.density_hermiticity_residual <= 1.0e-10,
            "the converged spinor density is not Hermitian ({:e})",
            tilted.density_hermiticity_residual
        );
        // design §2.2 reporting: a converged run carries `Analytic`, no warnings.
        assert_eq!(tilted.provenance, Provenance::Analytic);
        assert!(tilted.warnings.is_empty(), "{:?}", tilted.warnings);
        assert!(!tilted.history.is_empty());
    }

    /// The spinor SCF refuses what it cannot do in production's f64 order, by
    /// name, and refuses a fixed-`S_z` filling of a Hamiltonian that does not
    /// conserve `S_z` as an INPUT error.
    ///
    /// All three refusals here are `InvalidInput`, and that is the point of
    /// the gate as much as the refusal itself (design §15(h2), audit): a
    /// mixer window and a level shift are SETTINGS, each with a working
    /// alternative this routine names in its own message, so calling them
    /// "not implemented" — and pinning noncollinear g-xTB on them — would be false
    /// about a crate that implements both mixers per spin, and would claim a
    /// roadmap ownership design §9.3's molecular noncollinear SCF does not have. The `NotImplemented`
    /// seam of this module is `spiral_energy`'s rotating frame, which really
    /// is a stage's deliverable.
    #[test]
    fn the_spinor_scf_refuses_diis_and_a_fixed_sz_filling_of_a_noncollinear_fock() {
        let (mut state, density) = collinear_fixture();
        let route = NoncollinearExchangeRoute::AddSubtractInUhfOperationOrder;
        let h_core = extract_core_hamiltonian(&mut state, route).expect("h_core");
        let overlap = state.scc_potential.overlap.clone();
        let mut options = gate_scf_options();
        options.diis_size = 8;
        let input = NoncollinearScfInput {
            h_core: h_core.clone(),
            overlap: overlap.clone(),
            occupation: SpinorOccupation::Aufbau { electrons: 9 },
            initial: density.clone(),
            route,
        };
        let error = run_noncollinear_scf(&input, &mut state.scc_potential, &options).unwrap_err();
        let GxtbError::InvalidInput(message) = &error else {
            panic!("a mixer setting with a working alternative is an INPUT error, got {error:?}");
        };
        assert!(
            message.contains("per-spin DIIS"),
            "the refusal must name WHY a joint window is not production's: {message}"
        );
        assert!(
            message.contains("diis_size = 1"),
            "the refusal must hand back the setting that works: {message}"
        );

        // The level shift is the same shape and gets the same type.
        let mut options = gate_scf_options();
        options.level_shift = 0.1;
        let error = run_noncollinear_scf(&input, &mut state.scc_potential, &options).unwrap_err();
        let GxtbError::InvalidInput(message) = &error else {
            panic!("a level shift with a working alternative is an INPUT error, got {error:?}");
        };
        assert!(
            message.contains("level_shift = 0"),
            "the refusal must hand back the setting that works: {message}"
        );

        let rotated = density.rotated(&tilt()).expect("rotation");
        let input = NoncollinearScfInput {
            h_core,
            overlap,
            occupation: SpinorOccupation::FixedSz {
                alpha_electrons: 5,
                beta_electrons: 4,
            },
            initial: rotated,
            route,
        };
        let error = run_noncollinear_scf(&input, &mut state.scc_potential, &gate_scf_options())
            .unwrap_err();
        assert!(
            matches!(error, GxtbError::InvalidInput(_)),
            "a fixed-S_z filling of a non-S_z-conserving Fock is a statement about the REQUEST, \
             not a deferral: {error:?}"
        );
    }

    /// The rotation type itself: `U(0) = 1`, `U U† = 1`, and the `SO(3)` image
    /// of a rotation about `z` is the textbook one.
    #[test]
    fn the_spin_rotation_is_unitary_and_maps_onto_so3() {
        assert!(SpinRotation::about([0.0; 3], 1.0).is_err());
        let identity = SpinRotation::identity();
        assert!(identity.unitarity_residual() <= 1.0e-15);
        let r = identity.so3();
        for i in 0..3 {
            for j in 0..3 {
                let expected = if i == j { 1.0 } else { 0.0 };
                assert!(
                    (r[i][j] - expected).abs() <= 1.0e-15,
                    "identity SO(3)[{i}][{j}] = {}",
                    r[i][j]
                );
            }
        }
        let theta = 0.37_f64;
        let about_z = SpinRotation::about([0.0, 0.0, 1.0], theta).expect("axis");
        assert!(about_z.unitarity_residual() <= 1.0e-15);
        let r = about_z.so3();
        let (c, s) = (theta.cos(), theta.sin());
        let expected = [[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]];
        let mut worst = 0.0_f64;
        for i in 0..3 {
            for j in 0..3 {
                worst = worst.max((r[i][j] - expected[i][j]).abs());
            }
        }
        assert!(
            worst <= 1.0e-14,
            "the SO(3) image of exp(−iθσ_z/2) is not the z rotation ({worst:e})"
        );
        // A rotation about z leaves a collinear density collinear — which is
        // why the invariance gate uses a TILTED axis.
        let (_state, density) = collinear_fixture();
        let unchanged = density.rotated(&about_z).expect("rotation");
        assert!(
            unchanged.ab.max_abs() <= 1.0e-15,
            "a z rotation must not populate the transverse blocks"
        );
    }
}
