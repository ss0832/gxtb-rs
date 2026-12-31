// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! The [`Perturbation`] abstraction and the [`FrozenJet`] contract (design §2.1).
//!
//! # What this stage (the perturbation abstraction) is, and is not
//!
//! Before the perturbation abstraction the response machinery knew exactly two perturbations and knew
//! them by inlining: the geometry response built its right-hand side from the
//! `F_R` columns of `hessian::fock_geometry` plus
//! `ElectronicState::overlap_derivatives`, and the field response built its
//! own from `GeneratedSccPotential::field_coupling_fock`. Nothing in the type
//! system said what the two had in common, so every new perturbation (strain,
//! magnetic field, spin, an NN parameter shift) would have been another
//! hand-written pipeline, and the properties the SOLVER must branch on —
//! Hermitian vs anti-Hermitian, real vs complex, singlet vs triplet, does the
//! metric move — lived in comments.
//!
//! The perturbation abstraction writes those properties down as a trait and supplies ADAPTERS over the
//! two existing first-order objects, with the acceptance condition that the
//! adapters reproduce them BIT-IDENTICALLY (the tests at the bottom compare
//! `f64::to_bits` element by element). No numerics are re-derived here: this
//! module is a contract plus two forwardings.
//!
//! Everything else is a TYPED SEAM. Strain, NN parameter shifts, magnetic
//! fields, spin fields, nuclear moments and the `q ≠ 0` phonon each get their
//! classification (which is knowledge, and is testable today) and a
//! `first_order` that refuses with the stage that owns it. That is deliberate:
//! design §15 requires deferrals to be typed refusals in a ledger, never a
//! silent wrong answer.
//!
//! # Sign and normalization conventions
//!
//! Inherited unchanged from the objects being wrapped, and stated so a reader
//! does not have to guess:
//!
//! ```text
//!   F^(a)_frozen = ∂F/∂λ_a|_P        (the "frozen" Fock derivative at fixed P)
//!   S^(a)        = ∂S/∂λ_a
//!   R^a_mn       = [Cᴴ(F^(a)_frozen + K[P^{S,a}])C]_mn − [CᴴS^(a)C]_mn ε_n
//! ```
//!
//! with `X^(ab) := ∂²X/∂λ_a∂λ_b` the plain mixed partial (`CONV-DERIV`,
//! design §0.4). Assembling `R^a` is the unified response solver's job; the perturbation abstraction delivers the
//! `F^(a)_frozen` and `S^(a)` halves and says which perturbations have the
//! second one at all.
//!
//! # A naming caution
//!
//! [`PerturbationSpin`] is the SPIN SYMMETRY OF A PERTURBATION
//! (`Singlet`/`Triplet`/`PerSpin`/`SpinFlip`, design §2.1). It was called
//! `SpinChannel` through the unified response solver, which collided by name with the unrelated
//! [`crate::response::SpinChannel`] — the spin MANIFOLD of a single
//! excitation (`Restricted`/`Alpha`/`Beta`) used by the TD module. The two
//! never denoted the same thing, so the perturbation one carries the
//! distinguishing name from the anti-Hermitian response sector on.

use std::fmt;

use faer::Mat;
use faer::c64;

use crate::calculator::GxtbCalculator;
use crate::error::{GxtbError, Result};
use crate::integrals::registry::{PDependence, term_registry};
use crate::integrals::{GeneratedScfOptions, GeneratedScfState};
use crate::matrix::Matrix;
use crate::molecule::Molecule;

// ---------------------------------------------------------------------------
// Classification (design §2.1)
// ---------------------------------------------------------------------------

/// Behaviour of the AO perturbation operator under Hermitian conjugation.
///
/// The distinction is what selects the kernel sector: an anti-Hermitian
/// perturbation drives an ANTISYMMETRIC first-order density `δP = iA`, on
/// which every symmetric-dual-population term vanishes identically
/// (`Tr(A·W) = 0` for antisymmetric `A` and symmetric `W`), leaving only the
/// direct exchange — see [`antihermitian_silent_terms`] and theory §2.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OperatorParity {
    /// `H'ᴴ = H'` — geometry, electric field, strain, parameter shifts.
    Hermitian,
    /// `H'ᴴ = −H'` — the imaginary sector (magnetic field with GIAO, PSO).
    AntiHermitian,
}

/// Arithmetic field a given perturbation's response is solved in.
///
/// Per INSTANCE, not per perturbation family (design §2.1): a set of all-`Real`
/// perturbations is monomorphized at `f64`, which is what keeps the Γ results
/// bit-identical to the pre-the perturbation abstraction solvers. See `crate::response::scalar`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScalarKind {
    /// `f64`.
    Real,
    /// [`c64`].
    Complex,
}

/// Spin symmetry of the perturbation (design §2.1).
///
/// Not to be confused with [`crate::response::SpinChannel`], which is the
/// spin MANIFOLD of a single excitation; this one was called `SpinChannel`
/// too until the response-solver hygiene work.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PerturbationSpin {
    /// Couples to the total density; the closed-shell (singlet) kernel.
    Singlet,
    /// Couples to the spin density `P^α − P^β`; the triplet kernel.
    Triplet,
    /// Independent α and β channels (open-shell reference).
    PerSpin,
    /// `Δm_s = ±1` (design §9.3, non-collinear).
    SpinFlip,
}

/// How the perturbation couples the Brillouin zone (design §2.1).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum KCoupling {
    /// One k-independent block: a molecule, or a Γ-only cell.
    Molecular,
    /// Connects `k` to `k + q`; `q` Cartesian, matching `CONV-BLOCH`.
    Bloch {
        /// Phonon/field wavevector.
        q: [f64; 3],
    },
    /// A derivative with respect to the crystal momentum itself (the PBC
    /// electric field, design §6).
    BlochDk {
        /// Cartesian axis of `d/dk`.
        axis: usize,
    },
}

/// Where a derivative object came from (design §0.4, §15(e), §15(h)).
///
/// Production assembly must refuse finite-difference provenance by TYPE; it is
/// admissible only inside a deliberate cross gate. Use
/// [`Provenance::require_analytic`] at the point of consumption.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Provenance {
    /// Closed-form derivative.
    Analytic,
    /// Finite difference with the given step (cross gates only).
    FiniteDifference {
        /// Displacement used for the difference quotient.
        step: f64,
    },
    /// Closed form in shape, but built from amplitudes an iterative solver
    /// RETURNED without converging (design §2.2 report policy case (c),
    /// §15(h)).
    ///
    /// The distinction from [`Provenance::Analytic`] is the whole point of
    /// the convergence policy: the numbers exist and are finite, so they are
    /// returned rather than thrown away, but nothing downstream may treat
    /// them as a converged derivative without saying so. Higher-order
    /// assembly refuses this provenance by default
    /// (`AssemblyOptions::allow_unconverged`), and the observables that
    /// carry it keep the solver's `WARNING [cpscf]` lines.
    Unconverged {
        /// Largest relative residual `‖r‖_g / ‖b‖_g` over the solves behind
        /// the object.
        residual: f64,
        /// Operator applications spent on them (`0` when the producing path
        /// reports convergence without an iteration count).
        iterations: usize,
    },
}

impl Provenance {
    /// `Ok(())` for [`Provenance::Analytic`]; a typed refusal naming
    /// `context` otherwise (design §15(e), §15(h)).
    pub fn require_analytic(self, context: &str) -> Result<()> {
        match self {
            Self::Analytic => Ok(()),
            Self::FiniteDifference { step } => Err(GxtbError::InvalidInput(format!(
                "{context}: refusing a finite-difference derivative (step {step:e}) in a \
                 production assembly; design §15(e) admits FD provenance only in cross gates"
            ))),
            Self::Unconverged {
                residual,
                iterations,
            } => Err(GxtbError::InvalidInput(format!(
                "{context}: refusing a derivative built from an UNCONVERGED response (relative \
                 residual {residual:.3e} after {iterations} iteration(s)); design §2.2 propagation \
                 rule"
            ))),
        }
    }

    /// The provenance of an object built from `solves` that reported
    /// `converged` with this worst residual and iteration count — the ONE
    /// place the mapping "did it converge?" → `Provenance` is written
    /// (design §2.2).
    pub fn from_convergence(converged: bool, residual: f64, iterations: usize) -> Self {
        Self::from_convergence_with(Self::Analytic, converged, residual, iterations)
    }

    /// [`Self::from_convergence`] for a producer whose CONVERGED provenance is
    /// not [`Provenance::Analytic`] — a finite-difference cross gate, say.
    ///
    /// The unconverged branch is the same one, which is the point: design §2.2
    /// and the CHANGELOG name `from_convergence` as the single mapping site,
    /// and a route that converges to `FiniteDifference { step }` used to have
    /// to open-code the whole `if converged { … } else { Unconverged { … } }`
    /// beside it — a second construction of exactly the invariant the
    /// documents claim is written once
    /// ([`crate::response::field_difference_hyperpolarizability`] was that
    /// site). Both entry points now share one body.
    ///
    /// `converged_provenance` is what an unconverged solve is NOT, so passing
    /// [`Provenance::Unconverged`] there would be a contradiction; it is
    /// mapped to the residual-carrying branch as well rather than being
    /// silently kept.
    pub fn from_convergence_with(
        converged_provenance: Self,
        converged: bool,
        residual: f64,
        iterations: usize,
    ) -> Self {
        match (converged, converged_provenance) {
            (true, Self::Unconverged { .. }) | (false, _) => Self::Unconverged {
                residual,
                iterations,
            },
            (true, provenance) => provenance,
        }
    }
}

/// Which kernel sectors act on this perturbation's response density.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KernelSectors {
    /// Every term of the SCC kernel.
    Full,
    /// Direct exchange only — the anti-Hermitian sector, where the charge,
    /// AES, solvation and spin-population channels are identically zero
    /// ([`antihermitian_silent_terms`]).
    ExchangeOnly,
}

// ---------------------------------------------------------------------------
// AO carrier
// ---------------------------------------------------------------------------

/// The AO-basis carrier of a first-order operator, in the three shapes the
/// framework needs (design §2.1).
#[derive(Clone, Debug)]
pub enum AoBlocks {
    /// One real `nao × nao` matrix: a molecule, or a Γ-only cell.
    Molecular(Matrix),
    /// Real-space home-row blocks `X(T) = X_{(0μ),(Tν)}` of a `q`-modulated
    /// quantity, split into real and imaginary parts with the matching
    /// Cartesian translations (`CONV-BLOCH`/`CONV-ROWMOD`). This is the shape
    /// `crate::dfpt::perturbation_supercell` produces.
    HomeRow {
        /// `Re X(T)`, one block per translation.
        re: Vec<Matrix>,
        /// `Im X(T)`, one block per translation.
        im: Vec<Matrix>,
        /// Cartesian translations `T`, in block order.
        translations: Vec<[f64; 3]>,
    },
    /// Already Bloch-folded: one complex block per k point of the sampling.
    Bloch(Vec<Mat<c64>>),
}

impl AoBlocks {
    /// Structural validation: non-empty, square, and (for the multi-block
    /// variants) uniform in size with a matching translation list.
    ///
    /// Checked rather than assumed because the blocks arrive from callers —
    /// `HomeRow` in particular is assembled from caller-supplied supercell
    /// columns, where a length mismatch would otherwise surface as an
    /// out-of-range index deep inside a fold.
    pub fn shape_check(&self) -> Result<()> {
        match self {
            Self::Molecular(matrix) => square("first-order AO operator", matrix).map(|_| ()),
            Self::HomeRow {
                re,
                im,
                translations,
            } => {
                if re.len() != im.len() || re.len() != translations.len() {
                    return Err(GxtbError::DimensionMismatch {
                        context: "home-row first-order blocks".to_string(),
                        expected: format!("{} real / imaginary / translation entries", re.len()),
                        actual: format!(
                            "{} real, {} imaginary, {} translations",
                            re.len(),
                            im.len(),
                            translations.len()
                        ),
                    });
                }
                if re.is_empty() {
                    return Err(GxtbError::InvalidInput(
                        "home-row first-order blocks: no blocks at all".to_string(),
                    ));
                }
                let mut expected: Option<usize> = None;
                for (index, block) in re.iter().chain(im.iter()).enumerate() {
                    let n = square("home-row first-order block", block)?;
                    match expected {
                        None => expected = Some(n),
                        Some(first) if first != n => {
                            return Err(GxtbError::DimensionMismatch {
                                context: format!("home-row first-order block {index}"),
                                expected: format!("{first}x{first}"),
                                actual: format!("{n}x{n}"),
                            });
                        }
                        Some(_) => {}
                    }
                }
                Ok(())
            }
            Self::Bloch(blocks) => {
                if blocks.is_empty() {
                    return Err(GxtbError::InvalidInput(
                        "Bloch first-order blocks: no k points".to_string(),
                    ));
                }
                let (rows, cols) = (blocks[0].nrows(), blocks[0].ncols());
                if rows == 0 || rows != cols {
                    return Err(GxtbError::DimensionMismatch {
                        context: "Bloch first-order block".to_string(),
                        expected: "a non-empty square block".to_string(),
                        actual: format!("{rows}x{cols}"),
                    });
                }
                for (index, block) in blocks.iter().enumerate().skip(1) {
                    if block.nrows() != rows || block.ncols() != cols {
                        return Err(GxtbError::DimensionMismatch {
                            context: format!("Bloch first-order block {index}"),
                            expected: format!("{rows}x{cols}"),
                            actual: format!("{}x{}", block.nrows(), block.ncols()),
                        });
                    }
                }
                Ok(())
            }
        }
    }

    /// The single molecular block, or a typed error for the periodic shapes —
    /// the accessor a molecular/Γ consumer uses instead of an unchecked
    /// pattern match.
    pub fn as_molecular(&self) -> Result<&Matrix> {
        match self {
            Self::Molecular(matrix) => Ok(matrix),
            Self::HomeRow { .. } => Err(GxtbError::InvalidInput(
                "expected a molecular first-order block, got q-modulated home-row blocks"
                    .to_string(),
            )),
            Self::Bloch(_) => Err(GxtbError::InvalidInput(
                "expected a molecular first-order block, got Bloch-folded blocks".to_string(),
            )),
        }
    }
}

fn square(context: &str, matrix: &Matrix) -> Result<usize> {
    let (rows, cols) = (matrix.nrows(), matrix.ncols());
    if rows == 0 || rows != cols {
        return Err(GxtbError::DimensionMismatch {
            context: context.to_string(),
            expected: "a non-empty square matrix".to_string(),
            actual: format!("{rows}x{cols}"),
        });
    }
    Ok(rows)
}

/// The complete first-order frozen operator of one perturbation:
/// `F^(a)|_P` and, when the perturbation moves the metric, `S^(a)`.
#[derive(Clone, Debug)]
pub struct FirstOrderOperator {
    /// `F^(a)_frozen = ∂F/∂λ_a|_P` in the AO basis.
    pub fock: AoBlocks,
    /// `S^(a) = ∂S/∂λ_a`; `None` exactly when
    /// `Perturbation::has_overlap_response` is `false`.
    pub overlap: Option<AoBlocks>,
    /// Where both came from.
    pub provenance: Provenance,
}

/// A value carrying its [`Provenance`] (design §0.4: every frozen/jet object
/// travels with it, so production assembly can refuse FD by type).
#[derive(Clone, Debug)]
pub struct Tagged<T> {
    /// The value.
    pub value: T,
    /// Where it came from.
    pub provenance: Provenance,
}

impl<T> Tagged<T> {
    /// Tag a closed-form value.
    pub fn analytic(value: T) -> Self {
        Self {
            value,
            provenance: Provenance::Analytic,
        }
    }
}

// ---------------------------------------------------------------------------
// Identity
// ---------------------------------------------------------------------------

/// The identity of one perturbation direction — the key the solver, the
/// caches and the assembly layers pass around (design §2.1).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum PerturbationId {
    /// `R{κ,β,q}`: displace atom `atom` along Cartesian `axis`, with every
    /// image phased by `e^{iq·T}`. `q = [0,0,0]` is the molecular/Γ case.
    NuclearDisplacement {
        /// Atom index (primitive cell when `q ≠ 0`).
        atom: usize,
        /// Cartesian axis, 0..3.
        axis: usize,
        /// Cartesian phonon wavevector.
        q: [f64; 3],
    },
    /// A Γ nuclear displacement PATTERN — one 3-vector per atom, a linear
    /// combination of the Cartesian displacements (a mass-weighted normal
    /// mode, a symmetry coordinate). The pattern itself lives in the table
    /// of the adapter that resolves the identity
    /// ([`AnalyticFirstOrderAdapter::with_nuclear_patterns`],
    /// [`JetFrozenAdapter::with_nuclear_patterns`]); the identity carries
    /// only its index there. Its frozen objects are the Jet engines seeded on
    /// the pattern (exactly what a unit pattern does for one coordinate), its
    /// first-order operator the same linear combination of the Cartesian
    /// columns — and its first-order LEG, being linear in the perturbation,
    /// the same combination of the Cartesian legs (`response::quartic_force`).
    NuclearPattern {
        /// Index into the resolving adapter's pattern table.
        index: usize,
    },
    /// `F{α}`: uniform electric field along Cartesian `axis`.
    ElectricField {
        /// Cartesian axis, 0..3.
        axis: usize,
    },
    /// `ε{a,b}`: a component of the homogeneous strain tensor.
    Strain {
        /// First Cartesian index.
        a: usize,
        /// Second Cartesian index.
        b: usize,
    },
    /// A shift of one NN-xTB parameter (design §11).
    NnShift {
        /// Parameter class name.
        class: &'static str,
        /// Index within the class.
        index: usize,
    },
    /// `B{α}`: uniform magnetic field along Cartesian `axis` (GIAO).
    MagneticField {
        /// Cartesian axis, 0..3.
        axis: usize,
    },
    /// A local spin field on one atom (design §9.1).
    SpinField {
        /// Atom index.
        atom: usize,
    },
    /// `λ{v}`: a FIXED potential on the atomic Mulliken charges, `λ Σ_A v_A
    /// q_A`. The potential vector lives in the caller's table (like a nuclear
    /// pattern); the identity carries only its index. Its operator
    /// `h^v = Σ_A v_A ∂q_A/∂P` is the production charge-potential AO map
    /// applied to `v`, `P`-independent, with no metric response of its own.
    ShellPotential {
        /// Index into the resolving caller's potential table.
        index: usize,
    },
    /// A nuclear magnetic moment component (design §9.2).
    NuclearMoment {
        /// Atom index.
        atom: usize,
        /// Cartesian axis, 0..3.
        axis: usize,
    },
}

impl fmt::Display for PerturbationId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NuclearDisplacement { atom, axis, q } if is_gamma(q) => {
                write!(f, "R(atom {atom}, {})", axis_label(*axis))
            }
            Self::NuclearDisplacement { atom, axis, q } => write!(
                f,
                "R(atom {atom}, {}; q = [{}, {}, {}])",
                axis_label(*axis),
                q[0],
                q[1],
                q[2]
            ),
            Self::NuclearPattern { index } => write!(f, "R-pattern({index})"),
            Self::ElectricField { axis } => write!(f, "F({})", axis_label(*axis)),
            Self::Strain { a, b } => write!(f, "Strain({}{})", axis_label(*a), axis_label(*b)),
            Self::NnShift { class, index } => write!(f, "NnShift({class}[{index}])"),
            Self::MagneticField { axis } => write!(f, "B({})", axis_label(*axis)),
            Self::SpinField { atom } => write!(f, "SpinField(atom {atom})"),
            Self::NuclearMoment { atom, axis } => {
                write!(f, "NuclearMoment(atom {atom}, {})", axis_label(*axis))
            }
            Self::ShellPotential { index } => write!(f, "ShellPotential({index})"),
        }
    }
}

/// `true` when every component of `q` is exactly zero (the Γ / molecular
/// case). A non-finite component is NOT Γ, so it routes to the Bloch branch
/// and is refused there rather than silently treated as Γ.
fn is_gamma(q: &[f64; 3]) -> bool {
    q[0] == 0.0 && q[1] == 0.0 && q[2] == 0.0
}

fn axis_label(axis: usize) -> &'static str {
    match axis {
        0 => "x",
        1 => "y",
        2 => "z",
        _ => "?",
    }
}

fn check_axis(axis: usize, what: &str) -> Result<()> {
    if axis >= 3 {
        return Err(GxtbError::InvalidInput(format!(
            "{what}: Cartesian axis must be 0, 1 or 2, got {axis}"
        )));
    }
    Ok(())
}

/// Typed refusal for a seam whose implementation belongs to a later stage.
///
/// Through the unified response solver the refusal rode on `InvalidInput` with the owning stage spelled
/// into the message, which made the deferral ledger a grep over prose. The response-solver hygiene work
/// moves it to [`GxtbError::NotImplemented`], where
/// the stage is a FIELD: the tests match the variant, and a consumer can tell
/// "the crate cannot do this yet" from "the caller asked for something
/// inadmissible" without reading English (design §15).
fn not_implemented(what: &str, stage: &str) -> GxtbError {
    GxtbError::NotImplemented {
        feature: what.to_string(),
        stage: stage.to_string(),
    }
}

// ---------------------------------------------------------------------------
// Context
// ---------------------------------------------------------------------------

/// Everything a first-order builder reads: the converged state and the
/// objects needed to differentiate it (design §2.1).
///
/// All borrows are shared. That is a deliberate constraint — a first-order
/// operator is a pure function of the converged state. Where a production
/// builder asks for `&mut` purely to fill a lazy memo (the electric field's
/// AES moment blocks), the adapter goes through that builder's shared-borrow
/// form rather than copying the state.
pub struct ResponseContext<'a> {
    /// Parameter store and integral engine.
    pub calculator: &'a GxtbCalculator,
    /// Geometry the state was converged at.
    pub molecule: &'a Molecule,
    /// The options the state was generated with (derivative buffers must be
    /// on for any perturbation with `has_overlap_response`).
    pub options: &'a GeneratedScfOptions,
    /// The converged SCF state.
    pub state: &'a GeneratedScfState,
    /// The converged AO density `P` the derivatives are frozen at.
    pub density: &'a Matrix,
}

impl ResponseContext<'_> {
    /// `S^(a) = ∂S/∂R_a` for one Cartesian coordinate `a = 3·atom + axis`,
    /// from `ElectronicState::overlap_derivatives` — the SAME buffer the
    /// CPHF geometry right-hand side reads, so an adapter cannot pick up a
    /// second, differently-built copy.
    pub fn overlap_derivative(&self, coordinate: usize) -> Result<&Matrix> {
        let derivatives = self
            .state
            .electronic_state
            .overlap_derivatives
            .as_ref()
            .ok_or_else(|| {
                GxtbError::InvalidInput(
                    "the overlap geometry derivatives are missing; generate the state with \
                     GeneratedScfOptions::include_derivative_buffers = true"
                        .to_string(),
                )
            })?;
        derivatives
            .get(coordinate)
            .ok_or_else(|| GxtbError::DimensionMismatch {
                context: "overlap geometry derivatives".to_string(),
                expected: format!("at least {} coordinates", coordinate + 1),
                actual: format!("{} coordinates", derivatives.len()),
            })
    }
}

// ---------------------------------------------------------------------------
// The trait
// ---------------------------------------------------------------------------

/// One perturbation direction: its classification, its frozen first-order
/// operator, and its density partner (design §2.1).
pub trait Perturbation {
    /// The identity this instance answers to.
    fn id(&self) -> PerturbationId;

    /// Hermitian or anti-Hermitian AO operator.
    fn parity(&self) -> OperatorParity;

    /// Field the response is solved in.
    fn scalar(&self) -> ScalarKind;

    /// Spin symmetry.
    fn spin(&self) -> PerturbationSpin;

    /// Brillouin-zone coupling.
    fn k_coupling(&self) -> KCoupling;

    /// Whether the perturbation moves the metric (`S^(a) ≠ 0`). Exactly the
    /// perturbations for which `FirstOrderOperator::overlap` is `Some`, and
    /// the ones whose right-hand side carries the `−𝔰^a ε` term and whose
    /// occupied-occupied response is the fixed `−½𝔰^a_oo`.
    fn has_overlap_response(&self) -> bool;

    /// `F^(a)|_P` and, when [`Perturbation::has_overlap_response`], `S^(a)`.
    fn first_order(&self, ctx: &ResponseContext<'_>) -> Result<FirstOrderOperator>;

    /// `∂F^(a)/∂P[dP]` — the bilinear partner of the frozen derivative, i.e.
    /// how the perturbed Fock builder responds to a density variation.
    /// `Ok(None)` means IDENTICALLY ZERO (the electric field: both of its
    /// Fock channels are linear in the field and constant in `P`), which is a
    /// different statement from "not implemented".
    fn fock_density_partner(
        &self,
        ctx: &ResponseContext<'_>,
        dp: &AoBlocks,
    ) -> Result<Option<AoBlocks>>;

    /// Which kernel sectors act. Derived from the parity, because the
    /// derivation is a property of the parity and not of the perturbation:
    /// an antisymmetric `δP` removes every `SymmetricDualPopulation` and
    /// `SpinPopulation` term (theory §2, [`antihermitian_silent_terms`]).
    fn kernel_sectors(&self) -> KernelSectors {
        match self.parity() {
            OperatorParity::Hermitian => KernelSectors::Full,
            OperatorParity::AntiHermitian => KernelSectors::ExchangeOnly,
        }
    }
}

// ---------------------------------------------------------------------------
// R: nuclear displacement
// ---------------------------------------------------------------------------

/// `R{κ,β,q}` — displacement of one atom along one Cartesian axis.
///
/// At `q = 0` this is a THIN ADAPTER over the existing analytic objects: the
/// Fock half is the `F_R` column that `hessian::fock_geometry` builds for the
/// analytic Hessian, and the overlap half is
/// `ElectronicState::overlap_derivatives`. The unit tests assert the wrapping
/// is bit-identical, element by element.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NuclearDisplacement {
    /// Atom index (primitive cell when `q ≠ 0`).
    pub atom: usize,
    /// Cartesian axis, 0..3.
    pub axis: usize,
    /// Cartesian phonon wavevector; `[0,0,0]` for a molecule or Γ.
    pub q: [f64; 3],
}

impl NuclearDisplacement {
    /// The molecular / Γ displacement (`q = 0`).
    pub fn gamma(atom: usize, axis: usize) -> Self {
        Self {
            atom,
            axis,
            q: [0.0; 3],
        }
    }

    /// The `q`-phased displacement (Cartesian `q`).
    pub fn at_q(atom: usize, axis: usize, q: [f64; 3]) -> Self {
        Self { atom, axis, q }
    }

    /// `a = 3·atom + axis`, validated against the molecule.
    fn coordinate(&self, ctx: &ResponseContext<'_>) -> Result<usize> {
        check_axis(self.axis, "nuclear displacement")?;
        let atoms = ctx.molecule.len();
        if self.atom >= atoms {
            return Err(GxtbError::InvalidInput(format!(
                "nuclear displacement: atom {} is outside the molecule ({atoms} atoms)",
                self.atom
            )));
        }
        Ok(3 * self.atom + self.axis)
    }
}

impl Perturbation for NuclearDisplacement {
    fn id(&self) -> PerturbationId {
        PerturbationId::NuclearDisplacement {
            atom: self.atom,
            axis: self.axis,
            q: self.q,
        }
    }

    fn parity(&self) -> OperatorParity {
        OperatorParity::Hermitian
    }

    /// Real at Γ. At `q ≠ 0` the phases `e^{iq·T}` are complex in general;
    /// the design §2.1 refinement "Real when every phase is ±1" (a
    /// zone-boundary `q`) is a q-phased kernel optimization, not a perturbation abstraction claim.
    fn scalar(&self) -> ScalarKind {
        if is_gamma(&self.q) {
            ScalarKind::Real
        } else {
            ScalarKind::Complex
        }
    }

    fn spin(&self) -> PerturbationSpin {
        PerturbationSpin::Singlet
    }

    fn k_coupling(&self) -> KCoupling {
        if is_gamma(&self.q) {
            KCoupling::Molecular
        } else {
            KCoupling::Bloch { q: self.q }
        }
    }

    fn has_overlap_response(&self) -> bool {
        true
    }

    fn first_order(&self, ctx: &ResponseContext<'_>) -> Result<FirstOrderOperator> {
        let coordinate = self.coordinate(ctx)?;
        if !is_gamma(&self.q) {
            // The blocks exist — `crate::dfpt::perturbation_supercell`'s
            // `phased_perturbation` phase-sums the supercell `F_R`/`S_R`
            // columns into exactly this module's `AoBlocks::HomeRow` shape —
            // but it needs the supercell replication (translations, primitive
            // atom count, primitive AO count) and the supercell columns
            // themselves, none of which a `ResponseContext` carries. Wiring
            // that through belongs with the q-phased kernel, not here.
            return Err(not_implemented(
                "the q ≠ 0 nuclear displacement (its home-row blocks come from the DFPT \
                 supercell phase sum, which needs the supercell replication and \
                 translations that ResponseContext does not carry)",
                "the q-phased kernel (design §3)",
            ));
        }
        let fock = crate::hessian::fock_geometry::analytic_fock_geometry_derivatives_for(
            ctx.calculator,
            ctx.molecule,
            ctx.options,
            ctx.state,
            ctx.density,
            &[coordinate],
        )?
        .into_iter()
        .next()
        .ok_or_else(|| {
            GxtbError::InvalidInput(format!(
                "the F_R builder returned no column for coordinate {coordinate}"
            ))
        })?;
        let overlap = ctx.overlap_derivative(coordinate)?.clone();
        let operator = FirstOrderOperator {
            fock: AoBlocks::Molecular(fock),
            overlap: Some(AoBlocks::Molecular(overlap)),
            provenance: Provenance::Analytic,
        };
        operator.fock.shape_check()?;
        if let Some(blocks) = operator.overlap.as_ref() {
            blocks.shape_check()?;
        }
        Ok(operator)
    }

    /// `∂F^{(R)}/∂P[dP] = F^{(R)}_P[dP]` — NOT zero: the geometric
    /// derivative of the SCC kernel with the descriptors following the
    /// geometry, from the frozen-kernel Jet engine
    /// ([`crate::response::kernel_jet`], the matrix form of
    /// `coupling_geometry_bilinear`, gated against it at 1e-10). Molecular
    /// (`q = 0`) and closed shell; everything else is the engine's typed
    /// refusal.
    fn fock_density_partner(
        &self,
        ctx: &ResponseContext<'_>,
        dp: &AoBlocks,
    ) -> Result<Option<AoBlocks>> {
        let coordinate = self.coordinate(ctx)?;
        if !is_gamma(&self.q) {
            return Err(not_implemented(
                "the q ≠ 0 geometry Fock density partner ∂F^(R_q)/∂P[dP] (the phased \
                 kernel-geometry object on the DFPT supercell)",
                "the q-phased kernel (design §3)",
            ));
        }
        let engine = crate::response::kernel_jet::FrozenKernelJet::from_context(ctx);
        let result = engine.fock_p_coordinates(coordinate, coordinate, dp.as_molecular()?)?;
        let block = result
            .derivative([1, 0])
            .ok_or_else(|| GxtbError::InvalidInput("the [1,0] slot is missing".to_string()))?
            .clone();
        Ok(Some(AoBlocks::Molecular(block)))
    }
}

// ---------------------------------------------------------------------------
// F: electric field
// ---------------------------------------------------------------------------

/// `F{α}` — uniform electric field along one Cartesian axis (molecular).
///
/// A thin adapter over the production field coupling: g-xTB couples a uniform
/// field through the Mulliken-charge shell potential and the AES atomic-dipole
/// channel, both LINEAR in the field and independent of `P`, so the frozen
/// first-order Fock is the per-unit-field coupling operator itself and the
/// density partner is exactly zero.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ElectricField {
    /// Cartesian axis, 0..3.
    pub axis: usize,
}

impl ElectricField {
    /// The field along `axis`.
    pub fn new(axis: usize) -> Self {
        Self { axis }
    }
}

impl Perturbation for ElectricField {
    fn id(&self) -> PerturbationId {
        PerturbationId::ElectricField { axis: self.axis }
    }

    fn parity(&self) -> OperatorParity {
        OperatorParity::Hermitian
    }

    fn scalar(&self) -> ScalarKind {
        ScalarKind::Real
    }

    fn spin(&self) -> PerturbationSpin {
        PerturbationSpin::Singlet
    }

    /// Molecular. The periodic field is a `d/dk` perturbation
    /// ([`KCoupling::BlochDk`]) built by a different machine (design §6); this
    /// type reports `Molecular` and its `first_order` refuses a periodic
    /// context rather than returning a home-cell position operator, which
    /// under PBC is ill-defined.
    fn k_coupling(&self) -> KCoupling {
        KCoupling::Molecular
    }

    fn has_overlap_response(&self) -> bool {
        false
    }

    fn first_order(&self, ctx: &ResponseContext<'_>) -> Result<FirstOrderOperator> {
        check_axis(self.axis, "electric field")?;
        if ctx.molecule.cell().is_some() {
            return Err(not_implemented(
                "the periodic electric field (the position operator is ill-defined under \
                 PBC; the perturbation is d/dk, KCoupling::BlochDk)",
                "the periodic electric-field response (design §6)",
            ));
        }
        // `field_coupling_fock` takes `&mut self` only to fill the AES
        // moment-block memo; the operator it returns is a pure function of
        // the converged state. Through the unified response solver this adapter deep-cloned the whole
        // `GeneratedSccPotential` to obtain that `&mut` — every SCC matrix
        // and parameter block, per axis, for a memo the converged state
        // already holds. The response-solver hygiene work reads it through the shared-borrow form
        // instead, which keeps `ResponseContext` immutable as
        // design §2.1 requires AND allocates nothing; the test asserts the
        // result is still bit-identical to the production
        // `field_coupling_operators` column.
        let mut direction = [0.0; 3];
        direction[self.axis] = 1.0;
        let fock = ctx
            .state
            .scc_potential
            .field_coupling_fock_shared(direction)?;
        let operator = FirstOrderOperator {
            fock: AoBlocks::Molecular(fock),
            overlap: None,
            provenance: Provenance::Analytic,
        };
        operator.fock.shape_check()?;
        Ok(operator)
    }

    fn fock_density_partner(
        &self,
        _ctx: &ResponseContext<'_>,
        _dp: &AoBlocks,
    ) -> Result<Option<AoBlocks>> {
        // Identically zero, not deferred: both field channels are constant
        // in `P`.
        Ok(None)
    }
}

// ---------------------------------------------------------------------------
// Typed seams
// ---------------------------------------------------------------------------

/// `ε{a,b}` — a homogeneous strain component (design §7 (strain response)).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Strain {
    /// First Cartesian index.
    pub a: usize,
    /// Second Cartesian index.
    pub b: usize,
}

impl Perturbation for Strain {
    fn id(&self) -> PerturbationId {
        PerturbationId::Strain {
            a: self.a,
            b: self.b,
        }
    }
    fn parity(&self) -> OperatorParity {
        OperatorParity::Hermitian
    }
    fn scalar(&self) -> ScalarKind {
        ScalarKind::Real
    }
    fn spin(&self) -> PerturbationSpin {
        PerturbationSpin::Singlet
    }
    /// `Bloch{0}`: strain preserves the cell periodicity but is a periodic
    /// perturbation, not a molecular one (design §2.1 table).
    fn k_coupling(&self) -> KCoupling {
        KCoupling::Bloch { q: [0.0; 3] }
    }
    /// Strain moves every AO centre and every image, so `S^(ε) ≠ 0`.
    fn has_overlap_response(&self) -> bool {
        true
    }
    /// The analytic `F^(ε)_ab` (the periodic Jet seed,
    /// `crate::response::strain_response::strain_fock_derivatives_for_state`)
    /// paired with the analytic `S^(ε)_ab` on the converged state — the raw
    /// tensor component `∂/∂ε_ab`, not a Voigt amplitude (the `StrainBasis`
    /// weights are the caller's, `CONV-VOIGT`). Every sector DEFAULT physics
    /// turns on is covered (the AES multipoles landed with the AES strain step and the
    /// H0-anisotropy operator at the H0-anisotropy strain step); the non-default ones the strain builder
    /// cannot cover (open-shell spin, an external field under PBC, ALPB
    /// solvation, the split MFX/BOCORR exchange) are its typed refusals, never
    /// a Fock with a silently missing sector.
    ///
    /// Cost note: the strain builder assembles all nine components at once;
    /// a caller that needs several components should use
    /// `strain_response::strain_density_response` (six Voigt solves on one
    /// build) rather than this per-component adapter.
    fn first_order(&self, ctx: &ResponseContext<'_>) -> Result<FirstOrderOperator> {
        if self.a > 2 || self.b > 2 {
            return Err(GxtbError::InvalidInput(format!(
                "strain component indices must be 0..=2, got ({}, {})",
                self.a, self.b
            )));
        }
        let fock = crate::response::strain_response::strain_fock_derivatives_for_state(
            ctx.calculator,
            ctx.molecule,
            ctx.options,
            ctx.state,
            ctx.density,
        )?;
        let overlap = crate::response::strain_response::strain_overlap_derivatives_for_state(
            ctx.calculator,
            ctx.molecule,
            ctx.options,
            ctx.state,
        )?;
        let operator = FirstOrderOperator {
            fock: AoBlocks::Molecular(fock.tensor_component(self.a, self.b)?.clone()),
            overlap: Some(AoBlocks::Molecular(
                overlap.tensor_component(self.a, self.b)?.clone(),
            )),
            provenance: Provenance::Analytic,
        };
        operator.fock.shape_check()?;
        if let Some(blocks) = operator.overlap.as_ref() {
            blocks.shape_check()?;
        }
        Ok(operator)
    }
    fn fock_density_partner(
        &self,
        _ctx: &ResponseContext<'_>,
        _dp: &AoBlocks,
    ) -> Result<Option<AoBlocks>> {
        // NOT zero: every Mulliken-charge-driven sector makes `F^(ε)` depend
        // on `P` (`∂F^(ε)/∂P[dP]` is the strain sibling of the geometry
        // partner, the bilinear extension of the charge/exchange kernels'
        // geometry derivatives). Refused rather than approximated by `None`;
        // it is the (ε, R)/(ε, ε) 2n+1 ingredient of the same stage as the
        // frozen second strain derivatives.
        Err(not_implemented(
            "the strain Fock density partner ∂F^(ε)/∂P[dP] (the bilinear extension of the \
             strain carriers of response::strain_response; F^(ε) itself and the U^ε solves \
             are available)",
            "strain response (design §7)",
        ))
    }
}

/// A shift of one NN-xTB parameter (design §11 NN-xTB).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NnShift {
    /// Parameter class name.
    pub class: &'static str,
    /// Index within the class.
    pub index: usize,
}

impl Perturbation for NnShift {
    fn id(&self) -> PerturbationId {
        PerturbationId::NnShift {
            class: self.class,
            index: self.index,
        }
    }
    fn parity(&self) -> OperatorParity {
        OperatorParity::Hermitian
    }
    fn scalar(&self) -> ScalarKind {
        ScalarKind::Real
    }
    fn spin(&self) -> PerturbationSpin {
        PerturbationSpin::Singlet
    }
    fn k_coupling(&self) -> KCoupling {
        KCoupling::Molecular
    }
    /// The generic response backend is still unconnected for NN shifts.
    /// This does not describe the dedicated nn::adjoint_analytic,
    /// nn::adjoint_jet and nn::force_adjoint routes, which already provide
    /// analytic E_p and E_Rp for all 17 registered parameter classes.
    /// The legacy `basis.*` spelling is metadata only on this refused path.
    fn has_overlap_response(&self) -> bool {
        self.class.starts_with("basis")
    }
    fn first_order(&self, _ctx: &ResponseContext<'_>) -> Result<FirstOrderOperator> {
        Err(not_implemented(
            "the NN parameter-shift first-order operator (Jet fock([Δp]))",
            "analytic NN parameter adjoints (design §11)",
        ))
    }
    fn fock_density_partner(
        &self,
        _ctx: &ResponseContext<'_>,
        _dp: &AoBlocks,
    ) -> Result<Option<AoBlocks>> {
        Err(not_implemented(
            "the NN parameter-shift Fock density partner",
            "analytic NN parameter adjoints (design §11)",
        ))
    }
}

/// `B{α}` — uniform magnetic field along one Cartesian axis, GIAO
/// (design §8 (magnetic-field response)).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MagneticField {
    /// Cartesian axis, 0..3.
    pub axis: usize,
}

impl Perturbation for MagneticField {
    fn id(&self) -> PerturbationId {
        PerturbationId::MagneticField { axis: self.axis }
    }
    /// The imaginary sector: with the factor `i` pulled out, the AO operator
    /// is real ANTISYMMETRIC, so the response density is antisymmetric and
    /// every symmetric-dual-population term is silent
    /// ([`antihermitian_silent_terms`]).
    fn parity(&self) -> OperatorParity {
        OperatorParity::AntiHermitian
    }
    /// Real once the `i` is factored out (design §2.1 table).
    fn scalar(&self) -> ScalarKind {
        ScalarKind::Real
    }
    fn spin(&self) -> PerturbationSpin {
        PerturbationSpin::Singlet
    }
    fn k_coupling(&self) -> KCoupling {
        KCoupling::Molecular
    }
    /// GIAO makes the basis field-dependent, so there IS an (imaginary)
    /// `S^(B)` (design §2.1 table).
    fn has_overlap_response(&self) -> bool {
        true
    }
    fn first_order(&self, _ctx: &ResponseContext<'_>) -> Result<FirstOrderOperator> {
        Err(not_implemented(
            "the GIAO magnetic-field first-order operator (imaginary S^B and the London \
             phase factors)",
            "molecular GIAO conventions (design §8.1)",
        ))
    }
    fn fock_density_partner(
        &self,
        _ctx: &ResponseContext<'_>,
        _dp: &AoBlocks,
    ) -> Result<Option<AoBlocks>> {
        Err(not_implemented(
            "the GIAO magnetic-field Fock density partner",
            "molecular GIAO conventions (design §8.1)",
        ))
    }
}

/// A local spin field on one atom (design §9.1).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SpinField {
    /// Atom index.
    pub atom: usize,
}

impl Perturbation for SpinField {
    fn id(&self) -> PerturbationId {
        PerturbationId::SpinField { atom: self.atom }
    }
    fn parity(&self) -> OperatorParity {
        OperatorParity::Hermitian
    }
    fn scalar(&self) -> ScalarKind {
        ScalarKind::Real
    }
    /// Couples to `P^α − P^β`: the triplet kernel.
    fn spin(&self) -> PerturbationSpin {
        PerturbationSpin::Triplet
    }
    fn k_coupling(&self) -> KCoupling {
        KCoupling::Molecular
    }
    fn has_overlap_response(&self) -> bool {
        false
    }
    fn first_order(&self, _ctx: &ResponseContext<'_>) -> Result<FirstOrderOperator> {
        Err(not_implemented(
            "the spin-field first-order operator",
            "collinear spin response (design §9.1)",
        ))
    }
    fn fock_density_partner(
        &self,
        _ctx: &ResponseContext<'_>,
        _dp: &AoBlocks,
    ) -> Result<Option<AoBlocks>> {
        Err(not_implemented(
            "the spin-field Fock density partner (triplet kernel)",
            "collinear spin response (design §9.1)",
        ))
    }
}

/// One Cartesian component of a nuclear magnetic moment (design §9.2).
///
/// The perturbation abstraction classifies the FERMI-CONTACT / SPIN-DIPOLE channel (Hermitian,
/// triplet). The PARAMAGNETIC SPIN-ORBIT channel of the same moment is
/// anti-Hermitian and singlet (design §2.1 table); separating the two needs an
/// operator-kind field that the `PerturbationId` variant does not carry yet,
/// and that split lands with the J-coupling integrals of the nuclear-moment and hyperfine stages.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NuclearMoment {
    /// Atom index.
    pub atom: usize,
    /// Cartesian axis, 0..3.
    pub axis: usize,
}

impl Perturbation for NuclearMoment {
    fn id(&self) -> PerturbationId {
        PerturbationId::NuclearMoment {
            atom: self.atom,
            axis: self.axis,
        }
    }
    fn parity(&self) -> OperatorParity {
        OperatorParity::Hermitian
    }
    fn scalar(&self) -> ScalarKind {
        ScalarKind::Real
    }
    fn spin(&self) -> PerturbationSpin {
        PerturbationSpin::Triplet
    }
    fn k_coupling(&self) -> KCoupling {
        KCoupling::Molecular
    }
    fn has_overlap_response(&self) -> bool {
        false
    }
    fn first_order(&self, _ctx: &ResponseContext<'_>) -> Result<FirstOrderOperator> {
        Err(not_implemented(
            "the nuclear-moment first-order operator (Fermi contact / spin dipole; the PSO \
             channel additionally needs an operator-kind split)",
            "nuclear-moment perturbations and J coupling (design §9.2)",
        ))
    }
    fn fock_density_partner(
        &self,
        _ctx: &ResponseContext<'_>,
        _dp: &AoBlocks,
    ) -> Result<Option<AoBlocks>> {
        Err(not_implemented(
            "the nuclear-moment Fock density partner",
            "nuclear-moment perturbations and J coupling (design §9.2)",
        ))
    }
}

/// A Γ nuclear displacement pattern ([`PerturbationId::NuclearPattern`]):
/// the classification of the family. Its operators are resolved by the
/// adapter that holds the pattern table, never here — the identity does not
/// carry the pattern.
pub struct NuclearPattern {
    /// Index into the resolving adapter's pattern table.
    pub index: usize,
}

/// The refusal of a pattern identity met without its table.
fn pattern_needs_table(index: usize) -> GxtbError {
    GxtbError::InvalidInput(format!(
        "nuclear displacement pattern {index}: the pattern lives in the table of the adapter \
         that resolves it (AnalyticFirstOrderAdapter / JetFrozenAdapter::with_nuclear_patterns); \
         its operators are linear combinations of the Cartesian ones and are built there"
    ))
}

/// The one coordinate of a UNIT pattern (exactly one entry, equal to 1), or
/// `None` for a general pattern. A unit pattern takes the Cartesian path, bit
/// for bit.
pub(crate) fn unit_pattern_coordinate(pattern: &[[f64; 3]]) -> Option<usize> {
    let mut found = None;
    for (atom, shift) in pattern.iter().enumerate() {
        for (axis, &value) in shift.iter().enumerate() {
            if value == 0.0 {
                continue;
            }
            if value != 1.0 || found.is_some() {
                return None;
            }
            found = Some(3 * atom + axis);
        }
    }
    found
}

impl Perturbation for NuclearPattern {
    fn id(&self) -> PerturbationId {
        PerturbationId::NuclearPattern { index: self.index }
    }

    fn parity(&self) -> OperatorParity {
        OperatorParity::Hermitian
    }

    fn scalar(&self) -> ScalarKind {
        ScalarKind::Real
    }

    fn spin(&self) -> PerturbationSpin {
        PerturbationSpin::Singlet
    }

    fn k_coupling(&self) -> KCoupling {
        KCoupling::Molecular
    }

    fn has_overlap_response(&self) -> bool {
        true
    }

    fn first_order(&self, _ctx: &ResponseContext<'_>) -> Result<FirstOrderOperator> {
        Err(pattern_needs_table(self.index))
    }

    fn fock_density_partner(
        &self,
        _ctx: &ResponseContext<'_>,
        _dp: &AoBlocks,
    ) -> Result<Option<AoBlocks>> {
        Err(pattern_needs_table(self.index))
    }
}

/// A fixed potential on the atomic Mulliken charges
/// ([`PerturbationId::ShellPotential`]): `λ Σ_A v_A q_A(P; R)`.
///
/// The classification of the family: Hermitian, real, singlet, molecular,
/// with NO metric response of its own and a `P`-INDEPENDENT operator
/// (`h^v = Σ_A v_A ∂q_A/∂P` is the production charge-potential AO map of `v`,
/// which reads the overlap and nothing else), so its density partner is
/// identically zero — the same statement the uniform electric field makes,
/// and for the same reason. The potential vector lives in the caller's table
/// (`solvation::cpcmx_post` builds the operator and the leg itself); an
/// identity met without its table is refused, like a nuclear pattern.
pub struct ShellPotential {
    /// Index into the resolving caller's potential table.
    pub index: usize,
}

/// The refusal of a shell-potential identity met without its table.
fn shell_potential_needs_table(index: usize) -> GxtbError {
    GxtbError::InvalidInput(format!(
        "shell potential {index}: the potential vector lives in the table of the caller that \
         resolves it (solvation::cpcmx_post builds h^v = sum_A v_A dq_A/dP from the production \
         charge-potential AO map); its operator is not available from the identity alone"
    ))
}

impl Perturbation for ShellPotential {
    fn id(&self) -> PerturbationId {
        PerturbationId::ShellPotential { index: self.index }
    }

    fn parity(&self) -> OperatorParity {
        OperatorParity::Hermitian
    }

    fn scalar(&self) -> ScalarKind {
        ScalarKind::Real
    }

    fn spin(&self) -> PerturbationSpin {
        PerturbationSpin::Singlet
    }

    fn k_coupling(&self) -> KCoupling {
        KCoupling::Molecular
    }

    fn has_overlap_response(&self) -> bool {
        false
    }

    fn first_order(&self, _ctx: &ResponseContext<'_>) -> Result<FirstOrderOperator> {
        Err(shell_potential_needs_table(self.index))
    }

    /// Identically zero: `h^v` does not depend on the density.
    fn fock_density_partner(
        &self,
        _ctx: &ResponseContext<'_>,
        _dp: &AoBlocks,
    ) -> Result<Option<AoBlocks>> {
        Ok(None)
    }
}

/// The [`Perturbation`] behind an identity — the dispatch every generic
/// consumer (the solver, the assembly layers, [`AnalyticFirstOrderAdapter`])
/// goes through, so that the classification of a variant lives in exactly one
/// place.
pub fn perturbation_for(id: PerturbationId) -> Box<dyn Perturbation> {
    match id {
        PerturbationId::NuclearDisplacement { atom, axis, q } => {
            Box::new(NuclearDisplacement { atom, axis, q })
        }
        PerturbationId::NuclearPattern { index } => Box::new(NuclearPattern { index }),
        PerturbationId::ElectricField { axis } => Box::new(ElectricField { axis }),
        PerturbationId::Strain { a, b } => Box::new(Strain { a, b }),
        PerturbationId::NnShift { class, index } => Box::new(NnShift { class, index }),
        PerturbationId::MagneticField { axis } => Box::new(MagneticField { axis }),
        PerturbationId::SpinField { atom } => Box::new(SpinField { atom }),
        PerturbationId::NuclearMoment { atom, axis } => Box::new(NuclearMoment { atom, axis }),
        PerturbationId::ShellPotential { index } => Box::new(ShellPotential { index }),
    }
}

// ---------------------------------------------------------------------------
// FrozenJet
// ---------------------------------------------------------------------------

/// The frozen (density-fixed) derivative source of arbitrary order
/// (design §2.1).
///
/// `perts` is the derivative MULTI-INDEX: `[a]` is `∂/∂λ_a`, `[a, b]` is the
/// mixed partial `∂²/∂λ_a∂λ_b` (`CONV-DERIV`, design §0.4 — no `λ²/2`
/// normalization), and so on. `fock_p` adds density arguments:
/// `(order 1, 1 density)` is `F^(a)_P[X]`, `(1, 2)` is `g^(a)[X,Y]`,
/// `(2, 1)` is `F^(ab)_P[X]`.
///
/// The trait is declared in the perturbation abstraction so that the assembly layers can be written
/// against it; the only implementation in the perturbation abstraction is
/// [`AnalyticFirstOrderAdapter`], which covers order 1 for a single `R` or
/// `F` perturbation. Everything else is a typed refusal naming its stage.
pub trait FrozenJet {
    /// `F^(perts)|_P` in the AO basis.
    fn fock(&self, perts: &[PerturbationId]) -> Result<Tagged<AoBlocks>>;

    /// `S^(perts)`; `None` when no perturbation in `perts` moves the metric.
    fn overlap(&self, perts: &[PerturbationId]) -> Result<Tagged<Option<AoBlocks>>>;

    /// `E^(perts)|_P`, the frozen energy derivative.
    fn energy(&self, perts: &[PerturbationId]) -> Result<Tagged<f64>>;

    /// The frozen derivative differentiated further with respect to `P`,
    /// contracted with the supplied density variations.
    fn fock_p(&self, perts: &[PerturbationId], dp: &[&AoBlocks]) -> Result<Tagged<AoBlocks>>;
}

/// The perturbation abstraction [`FrozenJet`]: order 1 only, delegating to the analytic first-order
/// adapters of a single `R` (Γ) or `F` (molecular) perturbation.
///
/// It exists so downstream code can be written against [`FrozenJet`] from the
/// start, and so the "the adapter equals the legacy object bit for bit" gate
/// runs through the same surface the later stages will implement.
///
/// Its `fock_p` channel — `F^{(R)}_P[X]`, the density-differentiated frozen
/// Fock of a nuclear displacement — is the frozen-kernel Jet engine of
/// [`crate::response::kernel_jet`] (built lazily, once per adapter); the
/// field's is a proven zero.
pub struct AnalyticFirstOrderAdapter<'ctx, 'data> {
    context: &'ctx ResponseContext<'data>,
    kernel: std::sync::OnceLock<crate::response::kernel_jet::FrozenKernelJet<'data>>,
    /// The table resolving [`PerturbationId::NuclearPattern`] (one 3-vector
    /// per atom per pattern); `None` until attached.
    nuclear_patterns: Option<&'ctx [Vec<[f64; 3]>]>,
    /// Lazily gathered: the density-Jet frozen functional at this context —
    /// the ENERGY channel's engine (an EEQ solve and the descriptor tables,
    /// so built at most once per adapter).
    frozen: std::sync::OnceLock<crate::response::strain_frozen::FrozenContext<'data>>,
}

impl<'ctx, 'data> AnalyticFirstOrderAdapter<'ctx, 'data> {
    /// Wrap a converged state.
    pub fn new(context: &'ctx ResponseContext<'data>) -> Self {
        Self {
            context,
            kernel: std::sync::OnceLock::new(),
            nuclear_patterns: None,
            frozen: std::sync::OnceLock::new(),
        }
    }

    /// The lazily gathered density-Jet frozen functional of this context.
    pub(crate) fn frozen(&self) -> Result<&crate::response::strain_frozen::FrozenContext<'data>> {
        if let Some(frozen) = self.frozen.get() {
            return Ok(frozen);
        }
        let ctx = self.context;
        let built = crate::response::strain_frozen::FrozenContext::gather(
            ctx.calculator,
            ctx.molecule,
            ctx.options,
            ctx.state,
            ctx.density,
        )?;
        // A benign race would build twice and keep the first.
        let _ = self.frozen.set(built);
        Ok(self
            .frozen
            .get()
            .expect("the frozen functional was just installed"))
    }

    /// The Jet direction of an identity the energy channel can seed: a Γ
    /// nuclear displacement (unit pattern), a nuclear pattern (its table
    /// entry), a uniform-field axis (unit field).
    pub(crate) fn energy_direction(
        &self,
        id: PerturbationId,
    ) -> Result<crate::jet::builder::Direction> {
        use crate::jet::builder::Direction;
        let nat = self.context.molecule.len();
        match id {
            PerturbationId::NuclearDisplacement { atom, axis, q } => {
                if !is_gamma(&q) {
                    return Err(not_implemented(
                        "the q != 0 nuclear displacement in the frozen energy channel",
                        "the q-phased kernel (design §3)",
                    ));
                }
                check_axis(axis, "nuclear displacement")?;
                if atom >= nat {
                    return Err(GxtbError::InvalidInput(format!(
                        "nuclear displacement: atom {atom} is outside the molecule ({nat} atoms)"
                    )));
                }
                let mut pattern = vec![[0.0; 3]; nat];
                pattern[atom][axis] = 1.0;
                Ok(Direction::Cartesian(pattern))
            }
            PerturbationId::NuclearPattern { index } => {
                Ok(Direction::Cartesian(self.pattern(index)?.to_vec()))
            }
            PerturbationId::ElectricField { axis } => {
                check_axis(axis, "electric field")?;
                let mut field = [0.0; 3];
                field[axis] = 1.0;
                Ok(Direction::Field(field))
            }
            other => Err(not_implemented(
                &format!(
                    "the frozen energy channel of {other} (the density-Jet frozen functional \
                     seeds nuclear displacements, nuclear patterns and uniform-field axes)"
                ),
                "strain response / analytic NN parameter adjoints / the imaginary response / collinear spin response / nuclear-moment perturbations (design §7, §11, §8, §9)",
            )),
        }
    }

    /// `E^{(α)}|_P` along one or two seeded directions — the frozen ENERGY
    /// derivative with the Pulay sector `−Tr[W S]` EXCLUDED (the constraint
    /// term is the assembly's, through `overlap` and the energy-weighted
    /// density): `E^{(a)}|_P − Tr(W S^{(a)})` is the production gradient
    /// component and `E^{(ab)}|_P − Tr(W S^{(ab)})` the frozen Hessian element.
    pub(crate) fn frozen_energy_along(
        &self,
        directions: Vec<crate::jet::builder::Direction>,
    ) -> Result<f64> {
        use crate::jet::builder::JetDirections;
        let frozen = self.frozen()?;
        let order = directions.len();
        let dirs = JetDirections::new(directions, order)?;
        let missing = |what: &str| {
            GxtbError::InvalidInput(format!(
                "the frozen energy channel: the frozen functional carries no {what}"
            ))
        };
        let pulay_name = "overlap.pulay";
        match order {
            1 => {
                let geometry = frozen.seed().seed_route_a::<1, 1, 2>(&dirs)?;
                let energy = frozen.on_seed(&geometry)?;
                let total = energy
                    .total
                    .derivative(&[1])
                    .ok_or_else(|| missing("(1)"))?;
                let pulay = energy
                    .sectors
                    .iter()
                    .find(|sector| sector.name == pulay_name)
                    .and_then(|sector| sector.energy.derivative(&[1]))
                    .ok_or_else(|| missing("Pulay (1)"))?;
                Ok(total - pulay)
            }
            2 => {
                let geometry = frozen.seed().seed_route_a::<2, 2, 6>(&dirs)?;
                let energy = frozen.on_seed(&geometry)?;
                let total = energy
                    .total
                    .derivative(&[1, 1])
                    .ok_or_else(|| missing("(1,1)"))?;
                let pulay = energy
                    .sectors
                    .iter()
                    .find(|sector| sector.name == pulay_name)
                    .and_then(|sector| sector.energy.derivative(&[1, 1]))
                    .ok_or_else(|| missing("Pulay (1,1)"))?;
                Ok(total - pulay)
            }
            n => Err(not_implemented(
                &format!(
                    "the frozen energy channel of order {n} through the adapter (the density-Jet \
                     functional carries every order; the adapter seeds orders 1 and 2, the \
                     higher-order assemblies read the functional directly)"
                ),
                "nuclear frozen-Fock derivatives (design §5)",
            )),
        }
    }

    /// Attach the table that resolves [`PerturbationId::NuclearPattern`]
    /// identities (one 3-vector per atom per pattern).
    pub fn with_nuclear_patterns(mut self, patterns: &'ctx [Vec<[f64; 3]>]) -> Self {
        self.nuclear_patterns = Some(patterns);
        self
    }

    /// The pattern behind a [`PerturbationId::NuclearPattern`], validated
    /// against the molecule.
    pub(crate) fn pattern(&self, index: usize) -> Result<&'ctx [[f64; 3]]> {
        let table = self
            .nuclear_patterns
            .ok_or_else(|| pattern_needs_table(index))?;
        let pattern = table.get(index).ok_or_else(|| {
            GxtbError::InvalidInput(format!(
                "nuclear displacement pattern {index}: the adapter's table holds {} patterns",
                table.len()
            ))
        })?;
        let atoms = self.context.molecule.len();
        if pattern.len() != atoms {
            return Err(GxtbError::DimensionMismatch {
                context: format!("nuclear displacement pattern {index}"),
                expected: format!("{atoms} atom displacements"),
                actual: format!("{} atom displacements", pattern.len()),
            });
        }
        Ok(pattern.as_slice())
    }

    /// `F^{(v)}_frozen`, `S^{(v)}` of a pattern `v`: the linear combination
    /// of the Cartesian `F_R` / `S_R` columns (both are linear in the
    /// displacement), built from ONE call of the shared `F_R` builder.
    fn pattern_first_order(&self, index: usize) -> Result<FirstOrderOperator> {
        let pattern = self.pattern(index)?;
        if let Some(coordinate) = unit_pattern_coordinate(pattern) {
            return NuclearDisplacement::gamma(coordinate / 3, coordinate % 3)
                .first_order(self.context);
        }
        let ctx = self.context;
        let mut coordinates = Vec::new();
        let mut weights = Vec::new();
        for (atom, shift) in pattern.iter().enumerate() {
            for (axis, &weight) in shift.iter().enumerate() {
                if weight != 0.0 {
                    coordinates.push(3 * atom + axis);
                    weights.push(weight);
                }
            }
        }
        let nao = ctx.density.nrows();
        let mut fock = Matrix::zeros(nao, nao);
        let mut overlap = Matrix::zeros(nao, nao);
        if !coordinates.is_empty() {
            let columns = crate::hessian::fock_geometry::analytic_fock_geometry_derivatives_for(
                ctx.calculator,
                ctx.molecule,
                ctx.options,
                ctx.state,
                ctx.density,
                &coordinates,
            )?;
            if columns.len() != coordinates.len() {
                return Err(GxtbError::DimensionMismatch {
                    context: format!("nuclear displacement pattern {index}: F_R columns"),
                    expected: format!("{}", coordinates.len()),
                    actual: format!("{}", columns.len()),
                });
            }
            for ((column, &coordinate), &weight) in columns.iter().zip(&coordinates).zip(&weights) {
                fock.add_scaled_assign(column, weight)?;
                overlap.add_scaled_assign(ctx.overlap_derivative(coordinate)?, weight)?;
            }
        }
        let operator = FirstOrderOperator {
            fock: AoBlocks::Molecular(fock),
            overlap: Some(AoBlocks::Molecular(overlap)),
            provenance: Provenance::Analytic,
        };
        operator.fock.shape_check()?;
        Ok(operator)
    }

    /// The lazily-built frozen-kernel engine (its the Jet matrix builder seed is the
    /// expensive part, so it is built at most once per adapter).
    pub(crate) fn kernel_engine(&self) -> &crate::response::kernel_jet::FrozenKernelJet<'data> {
        self.kernel.get_or_init(|| {
            crate::response::kernel_jet::FrozenKernelJet::from_context(self.context)
        })
    }

    /// `F^{(a)}_P[X]` (`second = None`) or `F^{(ab)}_P[X]` (`second = Some(b)`)
    /// of Γ nuclear coordinates through the frozen-kernel engine: the
    /// `(order, 1)` channels of [`FrozenJet::fock_p`]. More than one density
    /// argument (`g^{(a)}[X, Y]`, the `(1, 2)` channel) is a typed refusal.
    pub(crate) fn fock_p_nuclear(
        &self,
        first: usize,
        second: Option<usize>,
        dp: &[&AoBlocks],
    ) -> Result<Tagged<AoBlocks>> {
        let nat = self.context.molecule.len();
        let unit = |coordinate: usize| -> Result<Vec<[f64; 3]>> {
            if coordinate >= 3 * nat {
                return Err(GxtbError::InvalidInput(format!(
                    "frozen kernel Jet: coordinate {coordinate} is outside 0..{}",
                    3 * nat
                )));
            }
            let mut pattern = vec![[0.0; 3]; nat];
            pattern[coordinate / 3][coordinate % 3] = 1.0;
            Ok(pattern)
        };
        let first = unit(first)?;
        let second = second.map(unit).transpose()?;
        self.fock_p_patterns(&first, second.as_deref(), dp)
    }

    /// [`Self::fock_p_nuclear`] on Cartesian displacement PATTERNS (one
    /// 3-vector per atom): the frozen-kernel Jet seeded on the patterns.
    pub(crate) fn fock_p_patterns(
        &self,
        first: &[[f64; 3]],
        second: Option<&[[f64; 3]]>,
        dp: &[&AoBlocks],
    ) -> Result<Tagged<AoBlocks>> {
        let [x] = dp else {
            return Err(not_implemented(
                &format!(
                    "the FrozenJet ({}, {}) channel g^(..)[X, Y, …] (the density-differentiated \
                     frozen objects with more than one density argument; this engine delivers \
                     F^(a)_P[X] and F^(ab)_P[X])",
                    1 + usize::from(second.is_some()),
                    dp.len()
                ),
                "analytic γ (design §5 E⁽⁴⁾: g^(a)[X,Y] and h through the Jet fock_p (1,2) channel)",
            ));
        };
        let x = x.as_molecular()?;
        let engine = self.kernel_engine();
        let (b, slot) = match second {
            None => (first, [1, 0]),
            Some(b) => (b, [1, 1]),
        };
        let result = engine.fock_p_directions(first, b, x)?;
        let block = result.derivative(slot).ok_or_else(|| {
            GxtbError::InvalidInput(format!(
                "the {slot:?} slot of the frozen kernel Jet is missing"
            ))
        })?;
        Ok(Tagged {
            value: AoBlocks::Molecular(block.clone()),
            provenance: result.provenance,
        })
    }

    /// The single perturbation of an order-1 multi-index, or the order-`n`
    /// refusal — checked FIRST by every channel, so an order-2 call is
    /// reported as an order problem rather than as a missing channel.
    fn single(perts: &[PerturbationId]) -> Result<PerturbationId> {
        match perts {
            [single] => Ok(*single),
            _ => Err(not_implemented(
                &format!(
                    "the FrozenJet order-{} channel (this the perturbation abstraction analytic adapter implements \
                     order 1 only; the order-2 channels live on JetFrozenAdapter, the Jet matrix builder)",
                    perts.len()
                ),
                "second-order frozen Jet Fock (design §1, §5)",
            )),
        }
    }

    /// The order-1 operator, or the order-`n` refusal. A pattern identity is
    /// resolved through this adapter's table.
    fn first_order(&self, perts: &[PerturbationId]) -> Result<FirstOrderOperator> {
        let id = Self::single(perts)?;
        if let PerturbationId::NuclearPattern { index } = id {
            return self.pattern_first_order(index);
        }
        perturbation_for(id).first_order(self.context)
    }
}

impl FrozenJet for AnalyticFirstOrderAdapter<'_, '_> {
    fn fock(&self, perts: &[PerturbationId]) -> Result<Tagged<AoBlocks>> {
        let operator = self.first_order(perts)?;
        Ok(Tagged {
            value: operator.fock,
            provenance: operator.provenance,
        })
    }

    fn overlap(&self, perts: &[PerturbationId]) -> Result<Tagged<Option<AoBlocks>>> {
        let operator = self.first_order(perts)?;
        Ok(Tagged {
            value: operator.overlap,
            provenance: operator.provenance,
        })
    }

    /// `E^{(a)}|_P` with the Pulay sector excluded (see
    /// `AnalyticFirstOrderAdapter::frozen_energy_along`).
    fn energy(&self, perts: &[PerturbationId]) -> Result<Tagged<f64>> {
        let id = Self::single(perts)?;
        let direction = self.energy_direction(id)?;
        Ok(Tagged::analytic(self.frozen_energy_along(vec![direction])?))
    }

    /// `F^{(a)}_P[X]`: the electric field is a PROVEN zero (both field Fock
    /// channels are constant in `P`); a Γ nuclear displacement is the
    /// frozen-kernel Jet engine; every other family refuses with its stage.
    fn fock_p(&self, perts: &[PerturbationId], dp: &[&AoBlocks]) -> Result<Tagged<AoBlocks>> {
        let id = Self::single(perts)?;
        for blocks in dp {
            blocks.shape_check()?;
        }
        match id {
            PerturbationId::ElectricField { axis } => {
                check_axis(axis, "electric field")?;
                if self.context.molecule.cell().is_some() {
                    return Err(not_implemented(
                        "the periodic electric field (the position operator is ill-defined \
                         under PBC; the perturbation is d/dk)",
                        "the periodic electric-field response (design §6)",
                    ));
                }
                let nao = self.context.density.nrows();
                Ok(Tagged::analytic(AoBlocks::Molecular(Matrix::zeros(
                    nao, nao,
                ))))
            }
            PerturbationId::NuclearDisplacement { atom, axis, q } => {
                if !is_gamma(&q) {
                    return Err(not_implemented(
                        "the q ≠ 0 density-differentiated frozen Fock F^(R_q)_P[X] (the phased \
                         kernel-geometry object on the DFPT supercell)",
                        "the q-phased kernel (design §3)",
                    ));
                }
                let coordinate = NuclearDisplacement::gamma(atom, axis).coordinate(self.context)?;
                self.fock_p_nuclear(coordinate, None, dp)
            }
            PerturbationId::NuclearPattern { index } => {
                let pattern = self.pattern(index)?;
                self.fock_p_patterns(pattern, None, dp)
            }
            PerturbationId::Strain { .. } => Err(not_implemented(
                "the density-differentiated frozen Fock F^(ε)_P[X] of a strain (the Jet \
                 fock_p([ε],[X]) of the strain track)",
                "strain response (design §7)",
            )),
            PerturbationId::NnShift { .. } => Err(not_implemented(
                "the density-differentiated frozen Fock F^(Δp)_P[X] of a parameter shift",
                "analytic NN parameter adjoints (design §11)",
            )),
            PerturbationId::MagneticField { .. } => Err(not_implemented(
                "the density-differentiated frozen Fock of the GIAO magnetic field",
                "molecular GIAO conventions / the imaginary response (design §8)",
            )),
            PerturbationId::SpinField { .. } => Err(not_implemented(
                "the density-differentiated frozen Fock of a local spin field",
                "collinear spin response (design §9.1)",
            )),
            PerturbationId::NuclearMoment { .. } => Err(not_implemented(
                "the density-differentiated frozen Fock of a nuclear magnetic moment",
                "nuclear-moment perturbations and J coupling (design §9.2)",
            )),
            // A fixed shell potential is P-independent: F^(λ)_P[X] = 0
            // identically (the same proven zero as the uniform field).
            PerturbationId::ShellPotential { .. } => {
                let nao = self.context.density.nrows();
                Ok(Tagged::analytic(AoBlocks::Molecular(Matrix::zeros(
                    nao, nao,
                ))))
            }
        }
    }
}

// ---------------------------------------------------------------------------
// The Jet matrix builder order-2 FrozenJet
// ---------------------------------------------------------------------------

/// `F^{(F_α R_a)}_frozen` for every field axis and Cartesian coordinate — the
/// mixed second-order frozen Fock (design §5, the Raman `(F, F, R)` tuple).
///
/// It is a separate object because building it needs `&mut GeneratedScfState`
/// (the production route sets the potential's field tag, builds the `F_R`
/// columns and restores the tag), while a [`FrozenJet`] method has only a
/// shared borrow by the design §2.1 contract. A caller builds this once and
/// hands it to [`JetFrozenAdapter::with_mixed_field_geometry`]; without it the
/// `(R, F)` channel is a typed refusal that names this type, not a zero.
#[derive(Clone, Debug)]
pub struct MixedFieldGeometry {
    /// `columns[axis][coordinate]`.
    columns: [Vec<Matrix>; 3],
}

impl MixedFieldGeometry {
    /// Build all three axes.
    ///
    /// # Errors
    /// Anything the production `F^{(F R)}` builder refuses (a missing
    /// density, a missing `charge.efield` column).
    pub fn build(
        calculator: &GxtbCalculator,
        molecule: &Molecule,
        options: &GeneratedScfOptions,
        generated: &mut GeneratedScfState,
    ) -> Result<Self> {
        let mut columns: [Vec<Matrix>; 3] = [Vec::new(), Vec::new(), Vec::new()];
        for (axis, slot) in columns.iter_mut().enumerate() {
            *slot = crate::response::raman::field_geometry_frozen_fock(
                calculator, molecule, options, generated, axis,
            )?;
        }
        Ok(Self { columns })
    }

    /// `F^{(F_axis R_coordinate)}_frozen`.
    ///
    /// # Errors
    /// An axis outside `0..3` or a coordinate outside the table.
    pub fn column(&self, axis: usize, coordinate: usize) -> Result<&Matrix> {
        check_axis(axis, "mixed field-geometry frozen Fock")?;
        self.columns[axis]
            .get(coordinate)
            .ok_or_else(|| GxtbError::DimensionMismatch {
                context: "mixed field-geometry frozen Fock".to_string(),
                expected: format!("at least {} coordinates", coordinate + 1),
                actual: format!("{} coordinates", self.columns[axis].len()),
            })
    }

    /// Every coordinate's `F^{(F_axis R)}_frozen`, in coordinate order — the
    /// column table a displacement PATTERN is combined over.
    ///
    /// # Errors
    /// An axis outside `0..3`.
    pub fn axis_columns(&self, axis: usize) -> Result<&[Matrix]> {
        check_axis(axis, "mixed field-geometry frozen Fock")?;
        Ok(&self.columns[axis])
    }
}

/// The Jet matrix builder [`FrozenJet`]: order 1 by delegation to
/// [`AnalyticFirstOrderAdapter`], order 2 for the Cartesian and electric-field
/// directions (design §1.5, §2.1).
///
/// # What order 2 delivers, and on what authority
///
/// | tuple | `fock` | `overlap` | `fock_p` |
/// |---|---|---|---|
/// | `(F_α, F_β)` | **0**, proven | **None**, proven | **0**, proven |
/// | `(R_a, F_α)` | the mixed frozen Fock | **None**, proven | **0**, proven |
/// | `(R_a, R_b)` | refused (nuclear frozen-Fock derivatives) | the Jet builder's `∂²S/∂R_a∂R_b` | the frozen-kernel Jet `F^{(ab)}_P[X]` |
///
/// The PROVEN zeros are the whole reason this table is worth writing
/// down, and each is a statement about the model rather than a convenience:
///
/// * `∂²F/∂F_α∂F_β = 0` because both g-xTB field channels — the Mulliken
///   shell potential `v_sh = −F·R_{A(sh)}` and the AES atomic-dipole
///   potential — are LINEAR in the field and independent of `P`. That is the
///   same fact `ElectricField::fock_density_partner` reports as `Ok(None)`;
///   the second field derivative of a linear operator is zero, not small.
/// * `S^{(F…)} = 0` because the AO basis does not see the field at all: the
///   q-vSZP contraction is driven by the EEQ-BC basis charge and the
///   coordination number, both pure functions of the geometry
///   (`eeqbc2025_basis_charges(parameters, molecule)` takes no field), and the
///   Gaussian centers are the nuclei. The Jet matrix builder gate
///   `gate5_unimplemented_directions_and_kinds_are_typed_refusals`
///   materializes `∂S/∂F` and `∂²S/∂R∂F` from a mixed `(R, F)` seed and
///   asserts they are exactly zero, so this is checked and not only argued.
/// * `∂F^{(F…)}/∂P = 0` for the same linearity — and therefore also the
///   MIXED `F^{(R F)}_P[X] = ∂/∂R (∂/∂F ∂F/∂P[X]) = 0`: the kernel
///   `∂F/∂P` does not see the field at any geometry, so its field derivative
///   is identically zero before any geometric derivative is taken. The gate
///   `the_mixed_field_geometry_fock_p_is_a_proven_zero` measures it as a
///   field central difference of the production kernel action at fixed `P`
///   (exactly zero at every step, so Richardson arbitration is a `0/0` and
///   the assertion is the exact zero) next to the NON-zero field difference
///   of the frozen `F^{(R)}` itself, which shows the probe would see a field
///   dependence if there were one.
///
/// `F^{(ab)}_P[X]` for two Γ nuclear coordinates is the frozen-kernel Jet
/// engine ([`crate::response::kernel_jet`]): the SCC kernel over the seeded
/// geometry with the density direction as one more nilpotent variable, gated
/// against `kernel_geometry` at first order and against a Richardson central
/// difference of that first order at second order (`tests/fock_p_geometry.rs`).
///
/// Everything else refuses with the stage that owns it. In particular the
/// FROZEN FOCK HESSIAN `∂²F/∂R_a∂R_b|_P` is NOT available: the crate's frozen
/// Hessian is assembled term by term into a `3N × 3N` energy object and never
/// forms the AO matrix, so returning anything here would be an invention.
pub struct JetFrozenAdapter<'ctx, 'data> {
    context: &'ctx ResponseContext<'data>,
    first_order: AnalyticFirstOrderAdapter<'ctx, 'data>,
    mixed_field_geometry: Option<&'ctx MixedFieldGeometry>,
    /// Lazily built: the shells and geometry drivers the Jet overlap builder
    /// needs. Building it is an EEQ solve plus the `d²q`/`d²CN` tables, so it
    /// is built at most once per adapter and shared across every `(a, b)`.
    seed: std::sync::OnceLock<crate::jet::builder::CartesianOverlapSeed>,
}

impl<'ctx, 'data> JetFrozenAdapter<'ctx, 'data> {
    /// Wrap a converged state. The `(R, F)` channel refuses until a
    /// [`MixedFieldGeometry`] is supplied.
    pub fn new(context: &'ctx ResponseContext<'data>) -> Self {
        Self {
            context,
            first_order: AnalyticFirstOrderAdapter::new(context),
            mixed_field_geometry: None,
            seed: std::sync::OnceLock::new(),
        }
    }

    /// Attach the table that resolves [`PerturbationId::NuclearPattern`]
    /// identities on both orders (the first-order channels combine the
    /// Cartesian columns, the second-order channels seed the Jet engines on
    /// the pattern).
    pub fn with_nuclear_patterns(mut self, patterns: &'ctx [Vec<[f64; 3]>]) -> Self {
        self.first_order.nuclear_patterns = Some(patterns);
        self
    }

    /// Supply the mixed field-geometry frozen Fock table, enabling the
    /// `(R, F)` channel.
    pub fn with_mixed_field_geometry(mut self, mixed: &'ctx MixedFieldGeometry) -> Self {
        self.mixed_field_geometry = Some(mixed);
        self
    }

    /// The lazily-built Jet overlap seed.
    fn seed(&self) -> Result<&crate::jet::builder::CartesianOverlapSeed> {
        if let Some(seed) = self.seed.get() {
            return Ok(seed);
        }
        let built = crate::jet::builder::CartesianOverlapSeed::build(
            &self.context.calculator.parameters,
            self.context.molecule,
            self.context.options,
        )?;
        // A benign race would build twice and keep the first; both are the
        // same pure function of (parameters, molecule, options).
        let _ = self.seed.set(built);
        Ok(self.seed.get().expect("the seed was just installed"))
    }

    /// An `nao × nao` zero block — the carrier of a PROVEN zero.
    fn zero_block(&self) -> AoBlocks {
        let nao = self.context.density.nrows();
        AoBlocks::Molecular(Matrix::zeros(nao, nao))
    }

    /// The Γ displacement PATTERN of a nuclear identity — the unit pattern
    /// of a Cartesian coordinate, or the table entry of a pattern — or the
    /// refusal that owns it; `None` for another family.
    fn gamma_pattern(&self, id: PerturbationId) -> Result<Option<Vec<[f64; 3]>>> {
        match id {
            PerturbationId::NuclearDisplacement { atom, axis, q } => {
                if !is_gamma(&q) {
                    return Err(not_implemented(
                        "the q != 0 nuclear displacement in the order-2 FrozenJet (its home-row \
                         blocks come from the DFPT supercell phase sum)",
                        "the q-phased kernel (design §3)",
                    ));
                }
                check_axis(axis, "nuclear displacement")?;
                let atoms = self.context.molecule.len();
                if atom >= atoms {
                    return Err(GxtbError::InvalidInput(format!(
                        "nuclear displacement: atom {atom} is outside the molecule ({atoms} atoms)"
                    )));
                }
                let mut pattern = vec![[0.0; 3]; atoms];
                pattern[atom][axis] = 1.0;
                Ok(Some(pattern))
            }
            PerturbationId::NuclearPattern { index } => {
                Ok(Some(self.first_order.pattern(index)?.to_vec()))
            }
            _ => Ok(None),
        }
    }

    /// The mixed `(F_axis, v)` frozen Fock of a pattern `v`: the column
    /// itself for a unit pattern (bit for bit), the linear combination of the
    /// Cartesian columns otherwise.
    fn mixed_column_along(
        &self,
        mixed: &MixedFieldGeometry,
        axis: usize,
        pattern: &[[f64; 3]],
    ) -> Result<Matrix> {
        if let Some(coordinate) = unit_pattern_coordinate(pattern) {
            return Ok(mixed.column(axis, coordinate)?.clone());
        }
        let nao = self.context.density.nrows();
        let mut block = Matrix::zeros(nao, nao);
        for (atom, shift) in pattern.iter().enumerate() {
            for (component, &weight) in shift.iter().enumerate() {
                if weight == 0.0 {
                    continue;
                }
                block.add_scaled_assign(mixed.column(axis, 3 * atom + component)?, weight)?;
            }
        }
        Ok(block)
    }

    /// The order-2 tuple, classified.
    fn pair(perts: &[PerturbationId]) -> Result<(PerturbationId, PerturbationId)> {
        match perts {
            [a, b] => Ok((*a, *b)),
            _ => Err(not_implemented(
                &format!(
                    "the FrozenJet order-{} channel (orders 1 and 2 are the Jet matrix builder objects, \
                     order 3 the frozen triple of three nuclear directions; a fourth-order \
                     frozen AO matrix is not built — the pure-direction Taylor object of arbitrary-order response \
                     and the streamed traces of crate::jet::builder::contract carry order 4)",
                    perts.len()
                ),
                "nuclear frozen-Fock derivatives (design §1.5, §5)",
            )),
        }
    }

    /// The frozen triple `(F^{(abc)}_frozen, S^{(abc)})` of three NUCLEAR
    /// directions (Γ displacements or patterns) through the three-direction
    /// frozen-kernel engine; any other leg in a triple is refused by name.
    fn frozen_triple(
        &self,
        a: PerturbationId,
        b: PerturbationId,
        c: PerturbationId,
    ) -> Result<crate::response::kernel_jet::FrozenTriple> {
        let (Some(pa), Some(pb), Some(pc)) = (
            self.gamma_pattern(a)?,
            self.gamma_pattern(b)?,
            self.gamma_pattern(c)?,
        ) else {
            return Err(not_implemented(
                &format!(
                    "the third-order frozen object of ({a}, {b}, {c}) in the AO basis (only a \
                     triple of nuclear directions is built; a field or strain leg in a \
                     third-order frozen object is not)"
                ),
                "nuclear frozen-Fock derivatives (design §5)",
            ));
        };
        self.first_order
            .kernel_engine()
            .frozen_triple(&pa, &pb, &pc)
    }

    /// `∂²S/∂v_a∂v_b` of two displacement patterns through the Jet matrix
    /// builder (the Cartesian `∂²S/∂R_a∂R_b` for unit patterns).
    fn overlap_second_derivative(&self, a: &[[f64; 3]], b: &[[f64; 3]]) -> Result<Matrix> {
        use crate::jet::builder::{
            Direction, JetDirections, MaterializeMask, MatrixKind, materialize,
        };
        let seed = self.seed()?;
        let dirs = JetDirections::new(
            vec![
                Direction::Cartesian(a.to_vec()),
                Direction::Cartesian(b.to_vec()),
            ],
            2,
        )?;
        let geometry = seed.seed::<2, 2, 6>(&dirs)?;
        let builder = seed.builder(&geometry, MatrixKind::RawOverlap)?;
        let set = materialize(&builder, &MaterializeMask::<2>::exactly(vec![[1, 1]])?)?;
        set.derivative(&[1, 1]).cloned().ok_or_else(|| {
            GxtbError::InvalidInput("the (1,1) overlap block is missing".to_string())
        })
    }
}

impl FrozenJet for JetFrozenAdapter<'_, '_> {
    fn fock(&self, perts: &[PerturbationId]) -> Result<Tagged<AoBlocks>> {
        if perts.len() == 1 {
            return self.first_order.fock(perts);
        }
        if let [a, b, c] = perts {
            // The third-order Fock seam (arbitrary-order response's root): the frozen triple of
            // three nuclear directions from the three-direction engine.
            let triple = self.frozen_triple(*a, *b, *c)?;
            return Ok(Tagged::analytic(AoBlocks::Molecular(triple.fock)));
        }
        let (first, second) = Self::pair(perts)?;
        match (first, second) {
            // Both field: the coupling is linear in F, so the second
            // derivative is identically zero (see the type documentation).
            (
                PerturbationId::ElectricField { axis: a },
                PerturbationId::ElectricField { axis: b },
            ) => {
                check_axis(a, "electric field")?;
                check_axis(b, "electric field")?;
                if self.context.molecule.cell().is_some() {
                    return Err(not_implemented(
                        "the periodic electric field (the position operator is ill-defined \
                         under PBC; the perturbation is d/dk)",
                        "the periodic electric-field response (design §6)",
                    ));
                }
                Ok(Tagged::analytic(self.zero_block()))
            }
            // Mixed (R, F): the geometry derivative of the unit-field
            // coupling operator.
            (PerturbationId::ElectricField { axis }, other)
            | (other, PerturbationId::ElectricField { axis }) => {
                check_axis(axis, "electric field")?;
                let Some(pattern) = self.gamma_pattern(other)? else {
                    return Err(not_implemented(
                        &format!(
                            "the mixed second-order frozen Fock F^({first}, {second}) (only the \
                             (R, F) mixed pair is built at the Jet matrix builder)"
                        ),
                        "nuclear frozen-Fock derivatives (design §5)",
                    ));
                };
                let mixed = self.mixed_field_geometry.ok_or_else(|| {
                    not_implemented(
                        "the mixed (R, F) frozen Fock from a FrozenJet without a supplied \
                         MixedFieldGeometry (building it needs &mut GeneratedScfState, which \
                         the shared ResponseContext of design §2.1 cannot provide — build one \
                         with MixedFieldGeometry::build and pass it to \
                         JetFrozenAdapter::with_mixed_field_geometry)",
                        "the Jet matrix builder (design §1.5; the object exists, the borrow does not)",
                    )
                })?;
                Ok(Tagged::analytic(AoBlocks::Molecular(
                    self.mixed_column_along(mixed, axis, &pattern)?,
                )))
            }
            // Nuclear pair (the frozen Fock Hessian Jet): the frozen Fock HESSIAN matrix is the
            // `[1, 1]` frozen slot of the frozen-kernel Jet seeded on the two
            // coordinates (the density direction is irrelevant to that slot).
            (first, second) => {
                let (Some(a), Some(b)) = (self.gamma_pattern(first)?, self.gamma_pattern(second)?)
                else {
                    return Err(not_implemented(
                        &format!(
                            "the second-order frozen Fock F^({first}, {second}) in the AO basis \
                             (only nuclear pairs and the (R, F) pair are built)"
                        ),
                        "nuclear frozen-Fock derivatives (design §5)",
                    ));
                };
                // The adapter's shared engine: its seed (and, on a cell, the
                // gathered periodic kernel tables, the periodic frozen-kernel Jet) is built once per
                // adapter rather than once per pair.
                let engine = self.first_order.kernel_engine();
                let nao = self.context.density.nrows();
                let zero = Matrix::zeros(nao, nao);
                let slot = engine.fock_p_directions(&a, &b, &zero)?;
                let block = slot.frozen_fock([1, 1])?.clone();
                Ok(Tagged::analytic(AoBlocks::Molecular(block)))
            }
        }
    }

    fn overlap(&self, perts: &[PerturbationId]) -> Result<Tagged<Option<AoBlocks>>> {
        if perts.len() == 1 {
            return self.first_order.overlap(perts);
        }
        if let [a, b, c] = perts {
            let triple = self.frozen_triple(*a, *b, *c)?;
            return Ok(Tagged::analytic(Some(AoBlocks::Molecular(triple.overlap))));
        }
        let (first, second) = Self::pair(perts)?;
        // Any field leg makes the whole mixed metric derivative vanish: the
        // AO basis is field-independent (see the type documentation).
        if let PerturbationId::ElectricField { axis } = first {
            check_axis(axis, "electric field")?;
            if let PerturbationId::ElectricField { axis } = second {
                check_axis(axis, "electric field")?;
            } else {
                self.gamma_pattern(second)?.ok_or_else(|| {
                    not_implemented(
                        &format!("the mixed metric derivative S^({first}, {second})"),
                        "nuclear frozen-Fock derivatives (design §5)",
                    )
                })?;
            }
            return Ok(Tagged::analytic(None));
        }
        if let PerturbationId::ElectricField { axis } = second {
            check_axis(axis, "electric field")?;
            self.gamma_pattern(first)?.ok_or_else(|| {
                not_implemented(
                    &format!("the mixed metric derivative S^({first}, {second})"),
                    "nuclear frozen-Fock derivatives (design §5)",
                )
            })?;
            return Ok(Tagged::analytic(None));
        }
        match (self.gamma_pattern(first)?, self.gamma_pattern(second)?) {
            (Some(a), Some(b)) => Ok(Tagged::analytic(Some(AoBlocks::Molecular(
                self.overlap_second_derivative(&a, &b)?,
            )))),
            _ => Err(not_implemented(
                &format!("the second-order metric derivative S^({first}, {second})"),
                "nuclear frozen-Fock derivatives (design §5, §7)",
            )),
        }
    }

    /// `E^{(ab)}|_P` with the Pulay sector excluded (see
    /// `AnalyticFirstOrderAdapter::frozen_energy_along`): the density-Jet
    /// frozen functional seeded on the two directions.
    fn energy(&self, perts: &[PerturbationId]) -> Result<Tagged<f64>> {
        if perts.len() == 1 {
            return self.first_order.energy(perts);
        }
        let (first, second) = Self::pair(perts)?;
        let a = self.first_order.energy_direction(first)?;
        let b = self.first_order.energy_direction(second)?;
        Ok(Tagged::analytic(
            self.first_order.frozen_energy_along(vec![a, b])?,
        ))
    }

    fn fock_p(&self, perts: &[PerturbationId], dp: &[&AoBlocks]) -> Result<Tagged<AoBlocks>> {
        if perts
            .iter()
            .all(|id| matches!(id, PerturbationId::ElectricField { .. }))
            && !perts.is_empty()
        {
            for id in perts {
                if let PerturbationId::ElectricField { axis } = id {
                    check_axis(*axis, "electric field")?;
                }
            }
            if self.context.molecule.cell().is_some() {
                return Err(not_implemented(
                    "the periodic electric field (the position operator is ill-defined under \
                     PBC; the perturbation is d/dk)",
                    "the periodic electric-field response (design §6)",
                ));
            }
            for blocks in dp {
                blocks.shape_check()?;
            }
            // PROVEN zero: both field Fock channels are constant in P.
            return Ok(Tagged::analytic(self.zero_block()));
        }
        if perts.len() == 1 {
            return self.first_order.fock_p(perts, dp);
        }
        let (first, second) = Self::pair(perts)?;
        for blocks in dp {
            blocks.shape_check()?;
        }
        match (first, second) {
            // Mixed (R, F): a PROVEN zero — the kernel ∂F/∂P is field-blind
            // at every geometry (see the type documentation).
            (PerturbationId::ElectricField { axis }, other)
            | (other, PerturbationId::ElectricField { axis }) => {
                check_axis(axis, "electric field")?;
                if self.context.molecule.cell().is_some() {
                    return Err(not_implemented(
                        "the periodic electric field (the position operator is ill-defined under \
                         PBC; the perturbation is d/dk)",
                        "the periodic electric-field response (design §6)",
                    ));
                }
                self.gamma_pattern(other)?.ok_or_else(|| {
                    not_implemented(
                        &format!(
                            "the density-differentiated mixed frozen Fock F^({first}, {second})_P[X] \
                             (only the (R, F) mixed pair, a proven zero, and the (R, R) pair are \
                             delivered)"
                        ),
                        "nuclear frozen-Fock derivatives (design §5)",
                    )
                })?;
                Ok(Tagged::analytic(self.zero_block()))
            }
            _ => match (self.gamma_pattern(first)?, self.gamma_pattern(second)?) {
                (Some(a), Some(b)) => self.first_order.fock_p_patterns(&a, Some(&b), dp),
                _ => Err(not_implemented(
                    &format!(
                        "the density-differentiated second-order frozen Fock F^({first}, \
                         {second})_P[X] (delivered for two Γ nuclear displacements and for the \
                         (R, F) mixed pair; a strain leg is the strain track's Jet fock_p)"
                    ),
                    "nuclear frozen-Fock derivatives (design §5, §7)",
                )),
            },
        }
    }
}

// ---------------------------------------------------------------------------
// Registry-derived anti-Hermitian selection rule
// ---------------------------------------------------------------------------

/// The energy terms whose FIRST-ORDER response to an ANTISYMMETRIC density
/// variation vanishes identically — derived from the term registry, never
/// hand-listed (design §2.1, theory §2).
///
/// A term whose density dependence is `SymmetricDualPopulation` reaches the
/// energy only through traces `Tr(P·W)` with real SYMMETRIC weight matrices
/// (the overlap for Mulliken populations, the AES moment matrices, ACP
/// projector products); a `SpinPopulation` term only through the diagonal
/// Mulliken occupations of `P^α − P^β`. For an antisymmetric `A`,
/// `Tr(A·W) = 0` and the diagonal occupations are zero, so on the
/// anti-Hermitian sector (`δP = iA`) every one of these terms contributes
/// nothing and only `DensityBilinear` — the direct exchange — survives. That
/// is the whole content of `KernelSectors::ExchangeOnly`.
///
/// Deriving the list means a NEW registry term is classified once, in the
/// registry, and cannot be silently missed here. The set is the three classes
/// `SymmetricDualPopulation`, `SpinPopulation` and `None` (density-independent
/// operators such as H0/ACP, whose `Tr(A·H)` also vanishes for real symmetric
/// `H`) — design §2.1 as amended by a compliance review.
///
/// # One member is silent for a DIFFERENT reason, and saying so matters
///
/// `magnetic_orbital` is `T^mag`, the London-phased kinetic block. It is
/// `PDependence::None` because its Fock does not depend on `P`, but it is NOT
/// real symmetric: the London phase makes it complex Hermitian with a nonzero
/// antisymmetric imaginary part, which is the whole point of the magnetic
/// sector, so `Tr(A·T^mag)` does NOT vanish by the argument above. It is silent
/// here because the term is ABSENT AT ZERO FIELD — it exists only inside
/// `magnetic::field`'s finite-`B` Hamiltonian and the anti-Hermitian response
/// sector lives at `B = 0`, where `T^mag ≡ 0`. Same conclusion, different
/// premise; the premise is written down because a right answer resting on a
/// wrong reason is the failure this registry exists to prevent.
pub fn antihermitian_silent_terms() -> Vec<&'static str> {
    term_registry()
        .iter()
        .filter(|term| {
            matches!(
                term.p_dependence,
                PDependence::SymmetricDualPopulation
                    | PDependence::SpinPopulation
                    | PDependence::None
            )
        })
        .map(|term| term.id)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::molecule::CoordinateUnit;
    use crate::parameters::ParameterStore;

    /// The water fixture the response tests share, with the derivative
    /// buffers ON (the `F_R` and `S^(a)` halves need them).
    fn water() -> (
        GxtbCalculator,
        Molecule,
        GeneratedScfOptions,
        GeneratedScfState,
    ) {
        let calculator =
            GxtbCalculator::new(ParameterStore::from_path("data/parameters").expect("parameters"));
        let molecule =
            Molecule::from_xyz_file("data/water.xyz", CoordinateUnit::Angstrom).expect("water");
        let mut options = GeneratedScfOptions::default();
        options.include_derivative_buffers = true;
        let generated = calculator
            .generate_scf_state(&molecule, options.clone())
            .expect("water SCF");
        (calculator, molecule, options, generated)
    }

    /// Element-by-element `to_bits` equality: the perturbation abstraction acceptance condition is
    /// that the adapter FORWARDS the existing object, not that it reproduces
    /// it to some tolerance.
    fn assert_bit_identical(actual: &Matrix, expected: &Matrix, label: &str) {
        assert_eq!(
            (actual.nrows(), actual.ncols()),
            (expected.nrows(), expected.ncols()),
            "{label}: shape"
        );
        let mut compared = 0usize;
        for (index, (a, b)) in actual.data().iter().zip(expected.data().iter()).enumerate() {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "{label}: element {index} differs ({a:e} vs {b:e})"
            );
            compared += 1;
        }
        assert_eq!(
            compared,
            actual.nrows() * actual.ncols(),
            "{label}: coverage"
        );
    }

    /// (a) + (d): `R{atom 0, x}` forwards the analytic `F_R` column and the
    /// state's `S^(a)` bit for bit, and is tagged `Analytic` — through the
    /// trait AND through the `FrozenJet` adapter.
    #[test]
    fn nuclear_displacement_forwards_the_analytic_geometry_objects_bitwise() {
        let (calculator, molecule, options, generated) = water();
        let density = generated
            .electronic_state
            .density
            .clone()
            .expect("converged density");

        let fock_reference = crate::hessian::fock_geometry::analytic_fock_geometry_derivatives_for(
            &calculator,
            &molecule,
            &options,
            &generated,
            &density,
            &[0],
        )
        .expect("F_R column 0")
        .remove(0);
        let overlap_reference = generated
            .electronic_state
            .overlap_derivatives
            .as_ref()
            .expect("overlap derivatives")[0]
            .clone();
        // There is now exactly ONE overlap-derivative buffer on the state.
        // `GeneratedScfState` used to publish a byte-identical second copy that
        // only this assertion read; design §12 (response caching and streaming (iv)) removed it, so what is
        // pinned here is that `ResponseContext::overlap_derivative` and the
        // `ElectronicState` family are the same object.
        assert!(
            generated
                .electronic_state
                .overlap_derivatives
                .as_ref()
                .is_some_and(|derivatives| !derivatives.is_empty()),
            "the state-level overlap derivatives are populated with derivative buffers on"
        );

        let context = ResponseContext {
            calculator: &calculator,
            molecule: &molecule,
            options: &options,
            state: &generated,
            density: &density,
        };
        let perturbation = NuclearDisplacement::gamma(0, 0);
        let operator = perturbation
            .first_order(&context)
            .expect("R first-order operator");
        assert_eq!(operator.provenance, Provenance::Analytic);
        assert_bit_identical(
            operator.fock.as_molecular().expect("molecular Fock block"),
            &fock_reference,
            "F^(R) vs analytic_fock_geometry_derivatives_for",
        );
        assert_bit_identical(
            operator
                .overlap
                .as_ref()
                .expect("R has an overlap response")
                .as_molecular()
                .expect("molecular overlap block"),
            &overlap_reference,
            "S^(R) vs ElectronicState::overlap_derivatives",
        );

        // Same numbers through the FrozenJet surface, same provenance.
        let jet = AnalyticFirstOrderAdapter::new(&context);
        let id = perturbation.id();
        let fock = jet.fock(&[id]).expect("FrozenJet fock");
        assert_eq!(fock.provenance, Provenance::Analytic);
        assert_bit_identical(
            fock.value.as_molecular().expect("molecular"),
            &fock_reference,
            "FrozenJet::fock vs analytic F_R",
        );
        let overlap = jet.overlap(&[id]).expect("FrozenJet overlap");
        assert_eq!(overlap.provenance, Provenance::Analytic);
        assert_bit_identical(
            overlap
                .value
                .as_ref()
                .expect("Some")
                .as_molecular()
                .expect("molecular"),
            &overlap_reference,
            "FrozenJet::overlap vs S^(a)",
        );

        // (e) The order-n seam, on a live context.
        {
            let label = "order 2";
            let error = jet.fock(&[id, id]).expect_err("order 2 is refused");
            let message = error.to_string();
            let GxtbError::NotImplemented { stage, .. } = &error else {
                panic!("{label}: expected a typed NotImplemented, got {error:?}");
            };
            assert!(
                stage.contains("second-order frozen Jet Fock"),
                "{label}: the refusal must name its stage, got {message}"
            );
        }
        // (e′) The energy channel is the density-Jet frozen functional:
        // E^{(a)}|_P (Pulay excluded) − Tr(W S^{(a)}) is the production
        // gradient component. The identity is the stationarity of the
        // frozen Lagrangian at the CONVERGED density, so it holds only to
        // the SCF residual: a TIGHT state is used for it (the bitwise
        // forwarding checks above are tolerance-free and keep the default
        // state).
        let mut tight = options.clone();
        tight.scf.energy_tolerance = 1.0e-11;
        tight.scf.density_tolerance = 1.0e-9;
        tight.scf.residual_tolerance = 1.0e-9;
        let tight_state = calculator
            .generate_scf_state(&molecule, tight.clone())
            .expect("tight SCF");
        let tight_density = tight_state
            .electronic_state
            .density
            .clone()
            .expect("converged density");
        let tight_context = ResponseContext {
            calculator: &calculator,
            molecule: &molecule,
            options: &tight,
            state: &tight_state,
            density: &tight_density,
        };
        let tight_jet = AnalyticFirstOrderAdapter::new(&tight_context);
        let weighted =
            crate::hessian::hessian_energy_weighted_density(&tight_state.electronic_state)
                .expect("W")
                .expect("W");
        let point = calculator
            .calculate(&molecule, &tight_state.electronic_state)
            .expect("assembly");
        let overlap_derivatives = tight_state
            .electronic_state
            .overlap_derivatives
            .as_ref()
            .expect("overlap derivatives");
        // Every coordinate: the fixture's symmetry makes some gradient
        // components exactly zero, so the gate is judged on the largest one.
        let mut worst = 0.0_f64;
        let mut largest = 0.0_f64;
        for coordinate in 0..3 * molecule.len() {
            let energy = tight_jet
                .energy(&[PerturbationId::NuclearDisplacement {
                    atom: coordinate / 3,
                    axis: coordinate % 3,
                    q: [0.0; 3],
                }])
                .expect("the energy channel is the density-Jet frozen functional");
            energy
                .provenance
                .require_analytic("E^(a)")
                .expect("analytic");
            let gradient = point.gradient[coordinate / 3][coordinate % 3];
            let reconstructed = energy.value
                - weighted
                    .trace_product(&overlap_derivatives[coordinate])
                    .expect("shape");
            worst = worst.max((reconstructed - gradient).abs());
            largest = largest.max(gradient.abs());
        }
        eprintln!(
            "FrozenJet::energy([R]) - Tr(W S^(a)) vs the gradient: worst {worst:.3e} on the \
             largest component {largest:.3e}"
        );
        assert!(largest > 1.0e-3, "vacuous energy-channel gate");
        assert!(
            worst <= 1.0e-9 * largest,
            "the energy channel with the Pulay term added back must be the gradient"
        );

        // (f) The density partner and the `fock_p` channel are the SAME
        // frozen-kernel object (`F^{(R)}_P[X]`), analytic, symmetric,
        // resolvably non-zero, and identical through both surfaces.
        let direction = &operator.fock;
        let partner = perturbation
            .fock_density_partner(&context, direction)
            .expect("the geometry partner is the frozen-kernel Jet")
            .expect("not a proven zero");
        let fock_p = jet
            .fock_p(&[id], &[direction])
            .expect("FrozenJet fock_p for R");
        assert_eq!(fock_p.provenance, Provenance::Analytic);
        let partner = partner.as_molecular().expect("molecular");
        let fock_p = fock_p.value.as_molecular().expect("molecular");
        assert!(partner.max_abs() > 1.0e-6, "vacuous partner");
        assert!(partner.is_symmetric(1.0e-12 * partner.max_abs()));
        assert_bit_identical(fock_p, partner, "FrozenJet::fock_p vs fock_density_partner");
        // The (1, 2) channel g^{(a)}[X, Y] is a typed refusal naming analytic γ.
        let GxtbError::NotImplemented { stage, .. } = jet
            .fock_p(&[id], &[direction, direction])
            .expect_err("g^(a)[X,Y] is refused")
        else {
            panic!("expected a typed NotImplemented");
        };
        assert!(stage.contains("analytic γ"), "{stage}");
    }

    /// (b) + (d): `F{z}` forwards the production field-coupling operator bit
    /// for bit, has no overlap response, and its density partner is an
    /// explicit ZERO rather than a refusal.
    #[test]
    fn electric_field_forwards_the_production_coupling_operator_bitwise() {
        let (calculator, molecule, options, mut generated) = water();
        let density = generated
            .electronic_state
            .density
            .clone()
            .expect("converged density");
        // Reference first: it needs `&mut` on the potential, and the context
        // below borrows the state immutably.
        let reference = crate::response::polarizability::field_coupling_operators(
            &mut generated.scc_potential,
            &density,
        )
        .expect("production field-coupling operators");

        let context = ResponseContext {
            calculator: &calculator,
            molecule: &molecule,
            options: &options,
            state: &generated,
            density: &density,
        };
        let perturbation = ElectricField::new(2);
        let operator = perturbation
            .first_order(&context)
            .expect("F first-order operator");
        assert_eq!(operator.provenance, Provenance::Analytic);
        assert!(
            operator.overlap.is_none(),
            "the electric field does not move the metric"
        );
        assert_bit_identical(
            operator.fock.as_molecular().expect("molecular Fock block"),
            &reference[2],
            "H'^z vs field_coupling_operators[2]",
        );
        assert!(
            perturbation
                .fock_density_partner(&context, &operator.fock)
                .expect("the field partner is a value, not a refusal")
                .is_none(),
            "both field Fock channels are constant in P"
        );

        let jet = AnalyticFirstOrderAdapter::new(&context);
        let fock = jet
            .fock(&[perturbation.id()])
            .expect("FrozenJet fock for F");
        assert_eq!(fock.provenance, Provenance::Analytic);
        assert_bit_identical(
            fock.value.as_molecular().expect("molecular"),
            &reference[2],
            "FrozenJet::fock vs field_coupling_operators[2]",
        );
        assert!(
            jet.overlap(&[perturbation.id()])
                .expect("FrozenJet overlap for F")
                .value
                .is_none(),
            "S^(F) = 0"
        );
        // All three axes, so the axis wiring is checked and not just axis 2.
        for axis in 0..3 {
            let column = ElectricField::new(axis)
                .first_order(&context)
                .expect("axis operator");
            assert_bit_identical(
                column.fock.as_molecular().expect("molecular"),
                &reference[axis],
                "H' axis column",
            );
        }
        assert!(matches!(
            ElectricField::new(3).first_order(&context),
            Err(GxtbError::InvalidInput(_))
        ));
    }

    /// (c) The classification truth table, one row per `PerturbationId`
    /// variant. Pure metadata — no SCF.
    #[test]
    fn classification_truth_table() {
        let gamma = PerturbationId::NuclearDisplacement {
            atom: 0,
            axis: 1,
            q: [0.0; 3],
        };
        let phonon = PerturbationId::NuclearDisplacement {
            atom: 0,
            axis: 1,
            q: [0.25, 0.0, 0.0],
        };
        let rows: [(
            PerturbationId,
            OperatorParity,
            ScalarKind,
            PerturbationSpin,
            KCoupling,
            bool,
            KernelSectors,
        ); 9] = [
            (
                gamma,
                OperatorParity::Hermitian,
                ScalarKind::Real,
                PerturbationSpin::Singlet,
                KCoupling::Molecular,
                true,
                KernelSectors::Full,
            ),
            (
                phonon,
                OperatorParity::Hermitian,
                ScalarKind::Complex,
                PerturbationSpin::Singlet,
                KCoupling::Bloch {
                    q: [0.25, 0.0, 0.0],
                },
                true,
                KernelSectors::Full,
            ),
            (
                PerturbationId::ElectricField { axis: 2 },
                OperatorParity::Hermitian,
                ScalarKind::Real,
                PerturbationSpin::Singlet,
                KCoupling::Molecular,
                false,
                KernelSectors::Full,
            ),
            (
                PerturbationId::Strain { a: 0, b: 1 },
                OperatorParity::Hermitian,
                ScalarKind::Real,
                PerturbationSpin::Singlet,
                KCoupling::Bloch { q: [0.0; 3] },
                true,
                KernelSectors::Full,
            ),
            (
                PerturbationId::NnShift {
                    class: "basis.exponent",
                    index: 3,
                },
                OperatorParity::Hermitian,
                ScalarKind::Real,
                PerturbationSpin::Singlet,
                KCoupling::Molecular,
                true,
                KernelSectors::Full,
            ),
            (
                PerturbationId::NnShift {
                    class: "kernel.gamma",
                    index: 0,
                },
                OperatorParity::Hermitian,
                ScalarKind::Real,
                PerturbationSpin::Singlet,
                KCoupling::Molecular,
                false,
                KernelSectors::Full,
            ),
            (
                PerturbationId::MagneticField { axis: 0 },
                OperatorParity::AntiHermitian,
                ScalarKind::Real,
                PerturbationSpin::Singlet,
                KCoupling::Molecular,
                true,
                KernelSectors::ExchangeOnly,
            ),
            (
                PerturbationId::SpinField { atom: 1 },
                OperatorParity::Hermitian,
                ScalarKind::Real,
                PerturbationSpin::Triplet,
                KCoupling::Molecular,
                false,
                KernelSectors::Full,
            ),
            (
                PerturbationId::NuclearMoment { atom: 1, axis: 2 },
                OperatorParity::Hermitian,
                ScalarKind::Real,
                PerturbationSpin::Triplet,
                KCoupling::Molecular,
                false,
                KernelSectors::Full,
            ),
        ];
        for (id, parity, scalar, spin, k, overlap, sectors) in rows {
            let perturbation = perturbation_for(id);
            assert_eq!(perturbation.id(), id, "{id}: round trip");
            assert_eq!(perturbation.parity(), parity, "{id}: parity");
            assert_eq!(perturbation.scalar(), scalar, "{id}: scalar");
            assert_eq!(perturbation.spin(), spin, "{id}: spin");
            assert_eq!(perturbation.k_coupling(), k, "{id}: k coupling");
            assert_eq!(
                perturbation.has_overlap_response(),
                overlap,
                "{id}: overlap response"
            );
            assert_eq!(
                perturbation.kernel_sectors(),
                sectors,
                "{id}: kernel sectors"
            );
            // The derived rule, restated as an implication so a future
            // override cannot break it silently.
            assert_eq!(
                perturbation.kernel_sectors() == KernelSectors::ExchangeOnly,
                perturbation.parity() == OperatorParity::AntiHermitian,
                "{id}: kernel sectors must follow the parity"
            );
        }
    }

    /// (e) Every deferred seam refuses with a typed error that names its
    /// stage — no panics, no zeros, no silently plausible answers.
    #[test]
    fn deferred_seams_refuse_with_their_stage() {
        // A context is needed for the signatures; the seams below refuse
        // before touching it, which is exactly why an SCF is not run here.
        let calculator =
            GxtbCalculator::new(ParameterStore::from_path("data/parameters").expect("parameters"));
        let molecule =
            Molecule::from_xyz_file("data/water.xyz", CoordinateUnit::Angstrom).expect("water");
        let options = GeneratedScfOptions::default();
        let dummy = AoBlocks::Molecular(Matrix::zeros(1, 1));

        let generated = calculator
            .generate_scf_state(&molecule, options.clone())
            .expect("water SCF");
        let density = generated
            .electronic_state
            .density
            .clone()
            .expect("converged density");
        let context = ResponseContext {
            calculator: &calculator,
            molecule: &molecule,
            options: &options,
            state: &generated,
            density: &density,
        };

        // `(id, first_order stage, fock_density_partner stage)`. The phonon's
        // two channels are deferred to DIFFERENT stages — the operator to the
        // q-phased builder (the q-phased kernel), the partner to the bilinear geometry
        // coupling (second-order response) — and that independence is part of the contract.
        // Strain response (the periodic Jet seed): the strain FIRST-order operator is real —
        // on a MOLECULE it is an input error (no cell to strain), not a
        // deferral — while its density partner is still the typed strain response seam.
        {
            let strain = perturbation_for(PerturbationId::Strain { a: 0, b: 0 });
            let error = strain
                .first_order(&context)
                .map(|_| ())
                .expect_err("a molecule has no cell to strain");
            assert!(
                matches!(&error, GxtbError::InvalidInput(message) if message.contains("cell")),
                "Strain first_order on a molecule: {error:?}"
            );
            let error = strain
                .fock_density_partner(&context, &dummy)
                .map(|_| ())
                .expect_err("deferred seam");
            let GxtbError::NotImplemented { stage, feature } = &error else {
                panic!("Strain fock_density_partner: expected NotImplemented, got {error:?}");
            };
            assert!(stage.starts_with("strain response"), "{stage}");
            assert!(feature.contains("U^ε solves are available"), "{feature}");
        }

        // The q ≠ 0 displacement's density partner is the phased
        // kernel-geometry object on the DFPT supercell — the q-phased kernel like its
        // operator; the Γ partner is DELIVERED (the frozen-kernel Jet) and is
        // gated in `nuclear_displacement_forwards_the_analytic_geometry_objects_bitwise`.
        let cases: [(PerturbationId, &str, &str); 5] = [
            (
                PerturbationId::NuclearDisplacement {
                    atom: 0,
                    axis: 0,
                    q: [0.5, 0.0, 0.0],
                },
                "the q-phased kernel",
                "the q-phased kernel",
            ),
            (
                PerturbationId::NnShift {
                    class: "basis.exponent",
                    index: 0,
                },
                "analytic NN parameter adjoints",
                "analytic NN parameter adjoints",
            ),
            (
                PerturbationId::MagneticField { axis: 0 },
                "molecular GIAO conventions",
                "molecular GIAO conventions",
            ),
            (
                PerturbationId::SpinField { atom: 0 },
                "collinear spin response",
                "collinear spin response",
            ),
            (
                PerturbationId::NuclearMoment { atom: 0, axis: 0 },
                "nuclear-moment perturbations and J coupling",
                "nuclear-moment perturbations and J coupling",
            ),
        ];
        for (id, operator_stage, partner_stage) in cases {
            let perturbation = perturbation_for(id);
            for (channel, stage, error) in [
                (
                    "first_order",
                    operator_stage,
                    perturbation
                        .first_order(&context)
                        .map(|_| ())
                        .expect_err("deferred seam"),
                ),
                (
                    "fock_density_partner",
                    partner_stage,
                    perturbation
                        .fock_density_partner(&context, &dummy)
                        .map(|_| ())
                        .expect_err("deferred seam"),
                ),
            ] {
                let GxtbError::NotImplemented {
                    feature,
                    stage: reported,
                } = &error
                else {
                    panic!("{id} {channel}: expected NotImplemented, got {error:?}");
                };
                assert!(
                    reported.contains(stage),
                    "{id} {channel}: expected the stage {stage} in the stage field {reported}"
                );
                assert!(
                    !feature.is_empty(),
                    "{id} {channel}: the deferral names no feature"
                );
                let message = error.to_string();
                assert!(
                    message.contains("is not implemented yet"),
                    "{id} {channel}: expected an explicit deferral in {message}"
                );
            }
        }
    }

    /// The anti-Hermitian selection rule is DERIVED from the term registry:
    /// the exchange family is absent, every charge / AES / solvation / spin
    /// term is present, and membership is exactly the `p_dependence` test.
    #[test]
    fn antihermitian_silent_terms_follow_the_registry() {
        let silent = antihermitian_silent_terms();
        for exchange in [
            "exchange.unified",
            "exchange.mfx",
            "exchange.bocorr",
            "exchange.ofx",
            "exchange.vsh",
        ] {
            assert!(
                !silent.contains(&exchange),
                "{exchange} is DensityBilinear: it is the one family that survives on the \
                 anti-Hermitian sector"
            );
        }
        for term in [
            "repulsion.charge",
            "charge.first_onsite",
            "charge.first_offsite",
            "charge.second",
            "charge.second_reference",
            "charge.third_onsite",
            "charge.third_twobody",
            "charge.fourth",
            "aes",
            "external_field",
            "solvation.alpb",
            "dispersion.d4_scf",
            "spin",
        ] {
            assert!(silent.contains(&term), "{term} must be silent on iA");
        }
        // Derived, not hand-listed: membership ⇔ the registry property.
        for descriptor in term_registry() {
            let expected = matches!(
                descriptor.p_dependence,
                PDependence::SymmetricDualPopulation
                    | PDependence::SpinPopulation
                    | PDependence::None
            );
            assert_eq!(
                silent.contains(&descriptor.id),
                expected,
                "{}: membership must follow p_dependence {:?}",
                descriptor.id,
                descriptor.p_dependence
            );
        }
        assert_eq!(
            silent.len(),
            // 20 → 21 with `magnetic_orbital`, whose membership
            // rests on the term being ABSENT at zero field rather than on the
            // real-symmetry argument the other twenty use — see
            // `antihermitian_silent_terms`.
            // 21 → 22 with `nn_density`, a function of Mulliken populations.
            22,
            "the registry currently classifies 22 terms as silent; update this count \
             together with the registry, deliberately"
        );
    }

    /// `AoBlocks::shape_check` catches the malformed carriers, and
    /// `as_molecular` refuses the periodic shapes instead of panicking.
    #[test]
    fn ao_block_shapes_are_validated() {
        let good = AoBlocks::Molecular(Matrix::zeros(3, 3));
        good.shape_check().expect("square");
        assert!(good.as_molecular().is_ok());

        assert!(
            AoBlocks::Molecular(Matrix::zeros(2, 3))
                .shape_check()
                .is_err()
        );
        assert!(
            AoBlocks::Molecular(Matrix::zeros(0, 0))
                .shape_check()
                .is_err()
        );

        let home = AoBlocks::HomeRow {
            re: vec![Matrix::zeros(2, 2), Matrix::zeros(2, 2)],
            im: vec![Matrix::zeros(2, 2), Matrix::zeros(2, 2)],
            translations: vec![[0.0; 3], [1.0, 0.0, 0.0]],
        };
        home.shape_check().expect("uniform blocks");
        assert!(home.as_molecular().is_err());

        assert!(
            AoBlocks::HomeRow {
                re: vec![Matrix::zeros(2, 2)],
                im: vec![Matrix::zeros(2, 2)],
                translations: vec![[0.0; 3], [1.0, 0.0, 0.0]],
            }
            .shape_check()
            .is_err(),
            "a translation count that does not match the blocks must be refused"
        );
        assert!(
            AoBlocks::HomeRow {
                re: vec![Matrix::zeros(2, 2), Matrix::zeros(3, 3)],
                im: vec![Matrix::zeros(2, 2), Matrix::zeros(3, 3)],
                translations: vec![[0.0; 3], [1.0, 0.0, 0.0]],
            }
            .shape_check()
            .is_err(),
            "non-uniform block sizes must be refused"
        );
        assert!(
            AoBlocks::HomeRow {
                re: Vec::new(),
                im: Vec::new(),
                translations: Vec::new(),
            }
            .shape_check()
            .is_err()
        );

        let bloch = AoBlocks::Bloch(vec![Mat::<c64>::zeros(2, 2), Mat::<c64>::zeros(2, 2)]);
        bloch.shape_check().expect("uniform k blocks");
        assert!(bloch.as_molecular().is_err());
        assert!(AoBlocks::Bloch(Vec::new()).shape_check().is_err());
        assert!(
            AoBlocks::Bloch(vec![Mat::<c64>::zeros(2, 2), Mat::<c64>::zeros(3, 3)])
                .shape_check()
                .is_err()
        );
    }

    /// `Provenance` refuses finite-difference objects in production assembly
    /// (design §15(e)), and `Tagged::analytic` is the closed-form tag.
    #[test]
    fn provenance_gates_finite_difference() {
        Provenance::Analytic
            .require_analytic("test assembly")
            .expect("analytic passes");
        let fd = Provenance::FiniteDifference { step: 1.0e-3 };
        let error = fd
            .require_analytic("test assembly")
            .expect_err("FD is refused");
        assert!(matches!(error, GxtbError::InvalidInput(_)));
        assert!(error.to_string().contains("test assembly"));
        assert_eq!(Tagged::analytic(7.0).provenance, Provenance::Analytic);
    }

    /// The identities print in the compact convention the logs and error
    /// messages use.
    #[test]
    fn identities_display_compactly() {
        assert_eq!(
            PerturbationId::NuclearDisplacement {
                atom: 2,
                axis: 1,
                q: [0.0; 3]
            }
            .to_string(),
            "R(atom 2, y)"
        );
        assert_eq!(
            PerturbationId::NuclearDisplacement {
                atom: 0,
                axis: 2,
                q: [0.5, 0.0, 0.0]
            }
            .to_string(),
            "R(atom 0, z; q = [0.5, 0, 0])"
        );
        assert_eq!(
            PerturbationId::ElectricField { axis: 0 }.to_string(),
            "F(x)"
        );
        assert_eq!(
            PerturbationId::Strain { a: 0, b: 2 }.to_string(),
            "Strain(xz)"
        );
        assert_eq!(
            PerturbationId::NnShift {
                class: "basis.exponent",
                index: 4
            }
            .to_string(),
            "NnShift(basis.exponent[4])"
        );
        assert_eq!(
            PerturbationId::MagneticField { axis: 1 }.to_string(),
            "B(y)"
        );
        assert_eq!(
            PerturbationId::SpinField { atom: 3 }.to_string(),
            "SpinField(atom 3)"
        );
        assert_eq!(
            PerturbationId::NuclearMoment { atom: 1, axis: 0 }.to_string(),
            "NuclearMoment(atom 1, x)"
        );
    }

    /// design §2.2 names ONE site for the "did it converge?" → [`Provenance`]
    /// mapping. [`Provenance::from_convergence`] must therefore be a special
    /// case of [`Provenance::from_convergence_with`] rather than a second
    /// body, and the unconverged branch must be the same one for a route whose
    /// converged provenance is `FiniteDifference` (the `β` difference route).
    #[test]
    fn the_convergence_to_provenance_mapping_is_written_once() {
        let (residual, iterations) = (3.5e-4, 17usize);
        let unconverged = Provenance::Unconverged {
            residual,
            iterations,
        };
        assert_eq!(
            Provenance::from_convergence(true, residual, iterations),
            Provenance::Analytic
        );
        assert_eq!(
            Provenance::from_convergence(false, residual, iterations),
            unconverged
        );
        // The delegation, spelled out: the two entry points agree wherever the
        // converged provenance is `Analytic`.
        for converged in [true, false] {
            assert_eq!(
                Provenance::from_convergence(converged, residual, iterations),
                Provenance::from_convergence_with(
                    Provenance::Analytic,
                    converged,
                    residual,
                    iterations
                )
            );
        }
        let fd = Provenance::FiniteDifference { step: 2.0e-3 };
        assert_eq!(
            Provenance::from_convergence_with(fd, true, residual, iterations),
            fd
        );
        assert_eq!(
            Provenance::from_convergence_with(fd, false, residual, iterations),
            unconverged
        );
        // A contradictory request ("converged, and the converged provenance is
        // Unconverged") resolves to the residual-carrying branch rather than
        // being kept as-is with someone else's residual.
        assert_eq!(
            Provenance::from_convergence_with(
                Provenance::Unconverged {
                    residual: 1.0,
                    iterations: 1
                },
                true,
                residual,
                iterations
            ),
            unconverged
        );
    }

    // -----------------------------------------------------------------
    // the Jet matrix builder: the order-2 FrozenJet
    // -----------------------------------------------------------------

    /// The water fixture with the Hessian buffers on (the Jet overlap seed
    /// needs the second-order q-vSZP response tables).
    fn water_hessian() -> (
        GxtbCalculator,
        Molecule,
        GeneratedScfOptions,
        GeneratedScfState,
    ) {
        let calculator =
            GxtbCalculator::new(ParameterStore::from_path("data/parameters").expect("parameters"));
        let molecule =
            Molecule::from_xyz_file("data/water.xyz", CoordinateUnit::Angstrom).expect("water");
        let mut options = GeneratedScfOptions::default();
        options.include_derivative_buffers = true;
        options.need_hessian = true;
        let generated = calculator
            .generate_scf_state(&molecule, options.clone())
            .expect("water SCF");
        (calculator, molecule, options, generated)
    }

    fn nuclear(atom: usize, axis: usize) -> PerturbationId {
        PerturbationId::NuclearDisplacement {
            atom,
            axis,
            q: [0.0; 3],
        }
    }

    /// The Jet matrix builder gate: the order-2 metric derivative delivered through the
    /// `FrozenJet` surface is the SAME object the production frozen Hessian
    /// contracts — `Tr(P ∂²S/∂R_a∂R_b)` against
    /// `raw_overlap_hessian_contract`, ≤ 1e-12 relative.
    ///
    /// This is the seam the nuclear frozen-Fock derivatives assemblies were blocked on: before the Jet matrix builder an
    /// order-2 `overlap` call was `NotImplemented { stage: "second-order frozen Jet Fock" }`.
    #[test]
    fn jet_frozen_order_two_overlap_is_the_production_overlap_hessian_channel() {
        let (calculator, molecule, options, generated) = water_hessian();
        let density = generated
            .electronic_state
            .density
            .clone()
            .expect("converged density");
        let reference = crate::hessian::overlap::raw_overlap_hessian_contract(
            &calculator.parameters,
            &molecule,
            &options,
            &density,
            0.0,
        )
        .expect("production overlap Hessian contraction");
        let context = ResponseContext {
            calculator: &calculator,
            molecule: &molecule,
            options: &options,
            state: &generated,
            density: &density,
        };
        let jet = JetFrozenAdapter::new(&context);

        let scale = reference.max_abs();
        assert!(scale > 1.0e-2, "vacuous reference (scale {scale:.3e})");
        let mut worst = 0.0_f64;
        let mut compared = 0usize;
        for (a, b) in [(0usize, 0usize), (0, 4), (2, 7), (5, 5), (8, 1)] {
            let blocks = jet
                .overlap(&[nuclear(a / 3, a % 3), nuclear(b / 3, b % 3)])
                .expect("order-2 overlap");
            assert_eq!(blocks.provenance, Provenance::Analytic);
            let matrix = blocks
                .value
                .as_ref()
                .expect("the metric moves under two displacements")
                .as_molecular()
                .expect("molecular");
            let trace = matrix.trace_product(&density).expect("trace");
            let error = (trace - reference[(a, b)]).abs() / scale;
            assert!(
                error <= 1.0e-12,
                "Tr(P d2S/dR_{a}dR_{b}): {trace:+.12e} vs {:+.12e} (scaled error {error:.3e})",
                reference[(a, b)]
            );
            worst = worst.max(error);
            compared += 1;

            // The mixed partial is symmetric in the two directions, and the
            // builder must produce that rather than merely be close to it.
            let swapped = jet
                .overlap(&[nuclear(b / 3, b % 3), nuclear(a / 3, a % 3)])
                .expect("order-2 overlap, swapped");
            let swapped = swapped
                .value
                .as_ref()
                .expect("Some")
                .as_molecular()
                .expect("molecular");
            let mut asymmetry = 0.0_f64;
            for mu in 0..matrix.nrows() {
                for nu in 0..matrix.ncols() {
                    asymmetry = asymmetry.max((matrix[(mu, nu)] - swapped[(mu, nu)]).abs());
                }
            }
            assert!(
                asymmetry <= 1.0e-15 * matrix.max_abs().max(1.0e-8),
                "S^(ab) != S^(ba) by {asymmetry:.3e}"
            );
        }
        eprintln!(
            "the Jet matrix builder FrozenJet overlap order 2 vs raw_overlap_hessian_contract: worst {worst:.3e} \
             over {compared} pairs (scale {scale:.3e})"
        );
    }

    /// The three PROVEN zeros of the field direction, each checked against the
    /// model rather than asserted: the field coupling operator is verified
    /// LINEAR in the field (so its second derivative is zero), and the metric
    /// is verified field-independent by the builder's own mixed `(R, F)` seed
    /// (the Jet matrix builder gate 5).
    #[test]
    fn jet_frozen_field_second_order_channels_are_proven_zeros() {
        let (calculator, molecule, options, generated) = water_hessian();
        let density = generated
            .electronic_state
            .density
            .clone()
            .expect("converged density");

        // (a) The linearity that makes d2F/dF_a dF_b = 0. `h(2e_z)` must be
        // exactly `2 h(e_z)`; anything else and the zero below would be a
        // stub.
        let single = generated
            .scc_potential
            .field_coupling_fock_shared([0.0, 0.0, 1.0])
            .expect("h^F");
        let doubled = generated
            .scc_potential
            .field_coupling_fock_shared([0.0, 0.0, 2.0])
            .expect("h^2F");
        let mut nonlinearity = 0.0_f64;
        for mu in 0..single.nrows() {
            for nu in 0..single.ncols() {
                nonlinearity = nonlinearity.max((doubled[(mu, nu)] - 2.0 * single[(mu, nu)]).abs());
            }
        }
        eprintln!(
            "the Jet matrix builder FrozenJet field linearity |h(2F) - 2h(F)|: {nonlinearity:.3e} (scale {:.3e})",
            single.max_abs()
        );
        assert!(single.max_abs() > 1.0e-3, "vacuous linearity probe");
        assert!(
            nonlinearity <= 1.0e-14 * single.max_abs(),
            "the field coupling is NOT linear ({nonlinearity:.3e}); the (F, F) zero below \
             would be a stub"
        );

        let context = ResponseContext {
            calculator: &calculator,
            molecule: &molecule,
            options: &options,
            state: &generated,
            density: &density,
        };
        let jet = JetFrozenAdapter::new(&context);
        let field = |axis: usize| PerturbationId::ElectricField { axis };

        // (b) F^(F_a F_b) = 0, with the right shape.
        let fock = jet.fock(&[field(2), field(0)]).expect("F^(FF)");
        assert_eq!(fock.provenance, Provenance::Analytic);
        let block = fock.value.as_molecular().expect("molecular");
        assert_eq!(block.nrows(), density.nrows());
        assert_eq!(block.max_abs(), 0.0, "F^(FF) must be identically zero");

        // (c) S^(FF) and S^(RF) are None — the metric does not see the field.
        assert!(
            jet.overlap(&[field(2), field(0)])
                .expect("S^(FF)")
                .value
                .is_none()
        );
        assert!(
            jet.overlap(&[nuclear(1, 0), field(2)])
                .expect("S^(RF)")
                .value
                .is_none()
        );
        assert!(
            jet.overlap(&[field(2), nuclear(1, 0)])
                .expect("S^(FR)")
                .value
                .is_none()
        );

        // (d) dF^(F...)/dP = 0 at both orders.
        let dp = AoBlocks::Molecular(density.clone());
        for perts in [vec![field(1)], vec![field(1), field(2)]] {
            let partner = jet.fock_p(&perts, &[&dp]).expect("field fock_p");
            assert_eq!(
                partner.value.as_molecular().expect("molecular").max_abs(),
                0.0,
                "dF^(F)/dP must be identically zero"
            );
        }
    }

    /// The mixed `(R, F)` frozen Fock: the `FrozenJet` surface delivers the
    /// production object bit for bit, AND — with the AES channel switched off,
    /// which isolates the Mulliken half — an INDEPENDENT reconstruction
    /// `map(dv; S) + map(v; ∂S/∂R)` from the state's own overlap and overlap
    /// derivative reproduces it. That second comparison is what pins the mixed
    /// direction rather than merely forwarding it.
    #[test]
    fn jet_frozen_mixed_field_geometry_matches_the_production_and_an_independent_route() {
        let calculator =
            GxtbCalculator::new(ParameterStore::from_path("data/parameters").expect("parameters"));
        let molecule =
            Molecule::from_xyz_file("data/water.xyz", CoordinateUnit::Angstrom).expect("water");
        let mut options = GeneratedScfOptions::default();
        options.include_derivative_buffers = true;
        options.need_hessian = true;
        // AES off: `field_geometry_frozen_fock` then carries the
        // `charge.efield` Mulliken map alone, which is reconstructible here.
        options.include_aes = false;
        let mut generated = calculator
            .generate_scf_state(&molecule, options.clone())
            .expect("water SCF");
        let density = generated
            .electronic_state
            .density
            .clone()
            .expect("converged density");

        let mixed = MixedFieldGeometry::build(&calculator, &molecule, &options, &mut generated)
            .expect("mixed field-geometry frozen Fock");
        let context = ResponseContext {
            calculator: &calculator,
            molecule: &molecule,
            options: &options,
            state: &generated,
            density: &density,
        };
        let jet = JetFrozenAdapter::new(&context).with_mixed_field_geometry(&mixed);

        let ndof = 3 * molecule.len();
        let potential = &generated.scc_potential;
        let mut worst = 0.0_f64;
        let mut scale = 0.0_f64;
        let mut compared = 0usize;
        for axis in 0..3 {
            let mut unit = [0.0; 3];
            unit[axis] = 1.0;
            for coordinate in 0..ndof {
                let blocks = jet
                    .fock(&[
                        nuclear(coordinate / 3, coordinate % 3),
                        PerturbationId::ElectricField { axis },
                    ])
                    .expect("F^(RF)");
                assert_eq!(blocks.provenance, Provenance::Analytic);
                let actual = blocks.value.as_molecular().expect("molecular");
                // (i) the adapter FORWARDS the production object, bit for bit.
                let production = mixed.column(axis, coordinate).expect("column");
                assert_bit_identical(
                    actual,
                    production,
                    &format!("F^(F{axis} R{coordinate}) vs field_geometry_frozen_fock"),
                );
                // And the operand order does not matter.
                let swapped = jet
                    .fock(&[
                        PerturbationId::ElectricField { axis },
                        nuclear(coordinate / 3, coordinate % 3),
                    ])
                    .expect("F^(FR)");
                assert_bit_identical(
                    swapped.value.as_molecular().expect("molecular"),
                    production,
                    "F^(FR) vs F^(RF)",
                );

                // (ii) the INDEPENDENT reconstruction:
                //   v_sh  = -(F . R_{A(sh)}),  dv_sh = -F_beta delta_{A(sh),kappa}
                //   F^(FR) = map(dv; S) + map(v; dS/dR)
                let nshell = potential.shell_atoms.len();
                let mut v = vec![0.0; nshell];
                let mut dv = vec![0.0; nshell];
                for (shell, &atom) in potential.shell_atoms.iter().enumerate() {
                    let position = molecule.atoms()[atom].position;
                    v[shell] =
                        -(unit[0] * position[0] + unit[1] * position[1] + unit[2] * position[2]);
                    if atom == coordinate / 3 {
                        dv[shell] = -unit[coordinate % 3];
                    }
                }
                let ds = context.overlap_derivative(coordinate).expect("dS/dR");
                let mut expected = Matrix::zeros(density.nrows(), density.nrows());
                if potential.use_population_sign_for_charge_potential_ao_mapping {
                    crate::scf::add_shell_population_potential_to_ao(
                        &mut expected,
                        &potential.overlap,
                        &potential.ao_shell,
                        &dv,
                    )
                    .expect("map(dv; S)");
                    crate::scf::add_shell_population_potential_to_ao(
                        &mut expected,
                        ds,
                        &potential.ao_shell,
                        &v,
                    )
                    .expect("map(v; dS)");
                } else {
                    crate::scf::add_shell_potential_to_ao(
                        &mut expected,
                        &potential.overlap,
                        &potential.ao_shell,
                        &dv,
                    )
                    .expect("map(dv; S)");
                    crate::scf::add_shell_potential_to_ao(
                        &mut expected,
                        ds,
                        &potential.ao_shell,
                        &v,
                    )
                    .expect("map(v; dS)");
                }
                let local = expected.max_abs();
                scale = scale.max(local);
                for mu in 0..expected.nrows() {
                    for nu in 0..expected.ncols() {
                        worst = worst.max((actual[(mu, nu)] - expected[(mu, nu)]).abs());
                        compared += 1;
                    }
                }
            }
        }
        eprintln!(
            "the Jet matrix builder FrozenJet F^(RF) vs the independent Mulliken map: worst {worst:.3e} over \
             {compared} elements (scale {scale:.3e})"
        );
        assert!(scale > 1.0e-3, "vacuous mixed-derivative gate");
        assert!(
            worst <= 1.0e-12 * scale,
            "F^(RF) mismatch {worst:.3e} (scale {scale:.3e})"
        );
    }

    /// Everything the order-2 `FrozenJet` still refuses says which stage owns
    /// it — including the one refusal that is about a BORROW and not about
    /// missing physics.
    #[test]
    fn jet_frozen_remaining_seams_name_their_stage() {
        let (calculator, molecule, options, generated) = water_hessian();
        let density = generated
            .electronic_state
            .density
            .clone()
            .expect("converged density");
        let context = ResponseContext {
            calculator: &calculator,
            molecule: &molecule,
            options: &options,
            state: &generated,
            density: &density,
        };
        let jet = JetFrozenAdapter::new(&context);
        let dp = AoBlocks::Molecular(density.clone());
        let r = nuclear(0, 0);
        let f = PerturbationId::ElectricField { axis: 2 };
        // The frozen Fock Hessian Jet: the frozen Fock Hessian of a nuclear pair is no longer a seam
        // (it is the frozen-kernel Jet's `[1, 1]` frozen slot).
        let f_rr = jet
            .fock(&[r, r])
            .expect("F^(RR) is built since the frozen Fock Hessian Jet");
        f_rr.provenance
            .require_analytic("F^(RR)")
            .expect("F^(RR) must be analytic");
        // The frozen energy second derivative is the density-Jet frozen
        // functional's: E^{(RR)}|_P (Pulay excluded) − Tr(W S^{(RR)}) is the
        // production frozen Hessian element.
        let energy_rr = jet
            .energy(&[r, r])
            .expect("E^(RR) is the density-Jet frozen functional");
        energy_rr
            .provenance
            .require_analytic("E^(RR)")
            .expect("analytic");
        let s_rr = jet
            .overlap(&[r, r])
            .expect("S^(RR)")
            .value
            .expect("a nuclear pair moves the metric")
            .as_molecular()
            .expect("molecular")
            .clone();
        let weighted = crate::hessian::hessian_energy_weighted_density(&generated.electronic_state)
            .expect("W")
            .expect("W");
        let hessian = crate::hessian::frozen_density_hessian(
            &calculator,
            &molecule,
            &options,
            &generated.electronic_state,
            1.0e-4,
        )
        .expect("frozen Hessian");
        let reconstructed = energy_rr.value - weighted.trace_product(&s_rr).expect("shape");
        let reference = hessian.matrix[(0, 0)];
        let scale = hessian.matrix.max_abs();
        eprintln!(
            "FrozenJet::energy([R,R]) − Tr(W S^(RR)) = {reconstructed:+.12e} vs the frozen \
             Hessian {reference:+.12e} (scale {scale:.3e})"
        );
        assert!(
            (reconstructed - reference).abs() <= 1.0e-8 * scale,
            "the energy channel with the Pulay term added back must be the frozen Hessian element"
        );
        // Arbitrary-order response's root, the third-order Fock seam: `F^(RRR)` and `S^(RRR)`
        // from the three-direction engine (one coordinate thrice) equal
        // `3!·F_3` and `3!·S_3` of the single-direction Taylor object along
        // that coordinate — two instantiations of the const-generic engine,
        // one physics.
        let f_rrr = jet
            .fock(&[r, r, r])
            .expect("F^(RRR) is built since arbitrary-order response");
        f_rrr
            .provenance
            .require_analytic("F^(RRR)")
            .expect("analytic");
        let f_rrr = f_rrr.value.as_molecular().expect("molecular").clone();
        let s_rrr = jet
            .overlap(&[r, r, r])
            .expect("S^(RRR)")
            .value
            .expect("a nuclear triple moves the metric")
            .as_molecular()
            .expect("molecular")
            .clone();
        let mut pattern = vec![[0.0; 3]; molecule.len()];
        pattern[0][0] = 1.0;
        let taylor = crate::response::kernel_jet::FrozenKernelJet::new(
            &calculator,
            &molecule,
            &options,
            &generated,
            &density,
        )
        .fock_taylor_along(&pattern, 3, std::slice::from_ref(&density))
        .expect("the single-direction Taylor object");
        let nao_rrr = density.nrows();
        let (mut worst_f, mut worst_s) = (0.0_f64, 0.0_f64);
        for i in 0..nao_rrr {
            for j in 0..nao_rrr {
                worst_f = worst_f.max((f_rrr[(i, j)] - 6.0 * taylor.fock[3][(i, j)]).abs());
                worst_s = worst_s.max((s_rrr[(i, j)] - 6.0 * taylor.overlap[3][(i, j)]).abs());
            }
        }
        eprintln!(
            "FrozenJet::fock([R,R,R]) vs 3!·F_3 of the Taylor object: {worst_f:.3e} on scale \
             {:.3e}; overlap([R,R,R]) vs 3!·S_3: {worst_s:.3e} on scale {:.3e}",
            f_rrr.max_abs(),
            s_rrr.max_abs()
        );
        assert!(f_rrr.max_abs() > 1.0e-3, "vacuous F^(RRR)");
        assert!(s_rrr.max_abs() > 1.0e-3, "vacuous S^(RRR)");
        assert!(worst_f <= 1.0e-9 * f_rrr.max_abs());
        assert!(worst_s <= 1.0e-9 * s_rrr.max_abs());
        for (label, error, stage) in [
            (
                "the mixed (R, F) Fock without a supplied table",
                jet.fock(&[r, f]).expect_err("F^(RF) needs the table"),
                "the Jet matrix builder",
            ),
            (
                "order 4",
                jet.fock(&[r, r, r, r]).expect_err("order 4 is refused"),
                "nuclear frozen-Fock derivatives",
            ),
            (
                "a field leg in a third-order frozen object",
                jet.fock(&[r, r, f]).expect_err("(R, R, F) is refused"),
                "nuclear frozen-Fock derivatives",
            ),
            (
                "the q != 0 displacement",
                jet.overlap(&[
                    PerturbationId::NuclearDisplacement {
                        atom: 0,
                        axis: 0,
                        q: [0.25, 0.0, 0.0],
                    },
                    r,
                ])
                .expect_err("q != 0 is refused"),
                "the q-phased kernel",
            ),
            (
                "the strain second derivative",
                jet.overlap(&[PerturbationId::Strain { a: 0, b: 1 }, r])
                    .expect_err("strain is refused"),
                "nuclear frozen-Fock derivatives",
            ),
        ] {
            let GxtbError::NotImplemented {
                stage: got,
                feature,
            } = &error
            else {
                panic!("{label}: expected a typed NotImplemented, got {error:?}");
            };
            eprintln!("the Jet matrix builder FrozenJet refusal [{got}] {feature}");
            assert!(
                got.contains(stage),
                "{label}: stage is {got}, wanted {stage}"
            );
        }
        // Order 1 still forwards the perturbation abstraction analytic objects unchanged.
        let first = jet.fock(&[f]).expect("order 1 forwards");
        let reference = generated
            .scc_potential
            .field_coupling_fock_shared([0.0, 0.0, 1.0])
            .expect("h^F");
        assert_bit_identical(
            first.value.as_molecular().expect("molecular"),
            &reference,
            "JetFrozenAdapter order 1 vs the perturbation abstraction adapter",
        );

        // The (R, R) and (R, F) density-differentiated frozen Focks are
        // DELIVERED: (R, R) is the frozen-kernel Jet (analytic, symmetric,
        // resolvably non-zero), (R, F) and (F, R) are the proven zero.
        let rr = jet.fock_p(&[r, r], &[&dp]).expect("F^(RR)_P[X]");
        assert_eq!(rr.provenance, Provenance::Analytic);
        let rr = rr.value.as_molecular().expect("molecular");
        assert!(rr.max_abs() > 1.0e-6, "vacuous F^(RR)_P[X]");
        assert!(rr.is_symmetric(1.0e-12 * rr.max_abs()));
        for perts in [[r, f], [f, r]] {
            let mixed = jet.fock_p(&perts, &[&dp]).expect("F^(RF)_P[X]");
            assert_eq!(mixed.provenance, Provenance::Analytic);
            assert_eq!(
                mixed.value.as_molecular().expect("molecular").max_abs(),
                0.0,
                "F^(RF)_P[X] must be identically zero"
            );
        }
    }

    /// Deliverable 3 (the mixed `(R, F)` density partner): `F^{(RF)}_P[X] = 0`
    /// is a PROVEN zero, and the proof is MEASURED — the field central
    /// difference of the production kernel action `K[X]` at fixed `P` is
    /// exactly zero at every step (so the Richardson ratio is `0/0` and the
    /// assertion is the exact zero, not a bound), while the SAME field probe
    /// applied to the frozen `F^{(R)}` is resolvably non-zero and reproduces
    /// the mixed frozen Fock `F^{(F R)}` — the probe would see a field
    /// dependence of the kernel if the model had one.
    #[test]
    fn the_mixed_field_geometry_fock_p_is_a_proven_zero() {
        use crate::hessian::cpscf::cpscf_analytic_kernel_apply;
        let (calculator, molecule, options, mut generated) = water();
        let density = generated
            .electronic_state
            .density
            .clone()
            .expect("converged density");
        let x = crate::hessian::fock_geometry::analytic_fock_geometry_derivatives_for(
            &calculator,
            &molecule,
            &options,
            &generated,
            &density,
            &[3],
        )
        .expect("a symmetric direction")
        .remove(0);
        let coordinate = 4;
        let axis = 2;
        let mixed = MixedFieldGeometry::build(&calculator, &molecule, &options, &mut generated)
            .expect("F^(FR) table");
        let mixed_column = mixed.column(axis, coordinate).expect("column").clone();
        assert!(mixed_column.max_abs() > 1.0e-4, "vacuous mixed frozen Fock");

        let saved = generated.scc_potential.electric_field;
        let mut at_field = |field: f64| -> (Matrix, Matrix) {
            let mut unit = [0.0; 3];
            unit[axis] = field;
            generated.scc_potential.electric_field = Some(unit);
            let kernel = cpscf_analytic_kernel_apply(
                &generated.electronic_state,
                &mut generated.scc_potential,
                &options,
                &x,
            )
            .expect("K[X] at finite field");
            let frozen = crate::hessian::fock_geometry::analytic_fock_geometry_derivatives_for(
                &calculator,
                &molecule,
                &options,
                &generated,
                &density,
                &[coordinate],
            )
            .expect("F^(R) at finite field")
            .remove(0);
            (kernel, frozen)
        };
        let mut worst_frozen = 0.0_f64;
        for h in [4.0e-3, 2.0e-3, 1.0e-3] {
            let (k_plus, f_plus) = at_field(h);
            let (k_minus, f_minus) = at_field(-h);
            let mut kernel_difference = k_plus.clone();
            kernel_difference
                .add_scaled_assign(&k_minus, -1.0)
                .expect("shape");
            let mut frozen_difference = f_plus.clone();
            frozen_difference
                .add_scaled_assign(&f_minus, -1.0)
                .expect("shape");
            let kernel_fd = kernel_difference.max_abs() / (2.0 * h);
            let frozen_fd = frozen_difference.scaled(1.0 / (2.0 * h));
            let mut deviation = frozen_fd.clone();
            deviation
                .add_scaled_assign(&mixed_column, -1.0)
                .expect("shape");
            let frozen_error = deviation.max_abs();
            eprintln!(
                "MIXED_FOCK_P h={h:.1e}: |ΔK[X]/2h| = {kernel_fd:.3e} (exact zero); \
                 |ΔF^(R)/2h − F^(FR)| = {frozen_error:.3e} (scale {:.3e})",
                mixed_column.max_abs()
            );
            assert_eq!(
                kernel_fd, 0.0,
                "the SCC kernel is field-blind at fixed P: its field difference must be \
                 EXACTLY zero, got {kernel_fd:.3e}"
            );
            worst_frozen = worst_frozen.max(frozen_error);
        }
        generated.scc_potential.electric_field = saved;
        // Non-vacuity of the probe: the same field difference of the frozen
        // F^(R) is the mixed frozen Fock (linear in the field, so the central
        // difference is exact to rounding).
        assert!(
            worst_frozen <= 1.0e-9 * mixed_column.max_abs(),
            "the field difference of F^(R) must reproduce F^(FR): {worst_frozen:.3e}"
        );

        // And the delivered object is that exact zero.
        let context = ResponseContext {
            calculator: &calculator,
            molecule: &molecule,
            options: &options,
            state: &generated,
            density: &density,
        };
        let jet = JetFrozenAdapter::new(&context);
        let r = PerturbationId::NuclearDisplacement {
            atom: coordinate / 3,
            axis: coordinate % 3,
            q: [0.0; 3],
        };
        let f = PerturbationId::ElectricField { axis };
        let dp = AoBlocks::Molecular(x.clone());
        let mixed = jet.fock_p(&[r, f], &[&dp]).expect("F^(RF)_P[X]");
        assert_eq!(mixed.provenance, Provenance::Analytic);
        assert_eq!(
            mixed.value.as_molecular().expect("molecular").max_abs(),
            0.0
        );
    }
}
