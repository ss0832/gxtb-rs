// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! The London / GIAO convention layer (design §8.1, plan molecular GIAO conventions =).
//!
//! # The convention, stated once
//!
//! Gauge-including atomic orbitals carry a field-dependent London phase tied
//! to the orbital's own centre,
//!
//! ```text
//!   χ_μ(B) = exp( −(i/2c) (B × R_μ) · r ) χ_μ .
//! ```
//!
//! Every two-centre quantity built by SANDWICHING that basis therefore picks
//! up the pair phase `exp( +(i/2c) (B × R_μν) · r )` with
//! `R_μν := R_μ − R_ν`, because `(B×R_μ)·r − (B×R_ν)·r = B·(R_μν × r)`. Its
//! Taylor coefficients in `B` are ORDINARY CARTESIAN MOMENTS of the pair,
//! which is why this module needs no new Gaussian recursion — it reuses
//! [`crate::formula::overlap::moment_cgto_multi`] and
//! [`crate::formula::overlap::moment_grad_cgto_multi`], exactly the machinery
//! the AES multipoles already run on.
//!
//! **Convention adopted (design §8.1)**: `H0(B)` INHERITS the London phase of
//! the overlap it was built from — `H0 = prefactor × S̃`, `S̃` carries the same
//! phase structure, and the coordination-number levels are `B`-independent.
//! This is the only convention under which an origin shift transforms `H0`
//! the way the true kinetic-plus-potential integrals transform.
//!
//! # The load-bearing statement: the A²/L terms are a MODEL EXTENSION
//!
//! This is the sentence the whole track hangs on (design §8.1, settled item
//! the magnetic model extension), and it is encoded here as a TYPE — [`MagneticModel`] — rather than
//! as a comment, so no caller can consume a magnetic number without having
//! seen which model produced it.
//!
//! g-xTB's `H0` is a PARAMETERIZED two-centre form, not an operator integral.
//! Inheriting the London phase therefore produces ONLY the `r`-moment terms
//! of the expansion. Neither the paramagnetic `L·B/2c` nor the diamagnetic
//! `A²/8c²` piece of `½(p + A/c)²` is generated ANYWHERE by phase inheritance,
//! because there is no `p²` operator in the model to expand. Adding
//!
//! ```text
//!   T^mag := ⟨μ_B| ½(p + A/c)² |ν_B⟩ − ⟨μ| ½p² |ν⟩
//! ```
//!
//! to `H` is consequently an **explicit model extension**, NOT "the GIAO
//! convention". Three consequences follow and are recorded next to the code
//! that depends on them:
//!
//! 1. Gauge-origin invariance (gate N1) holds only if the ADDED term is
//!    itself GIAO-consistent — the phase inheritance alone cannot supply it.
//! 2. The hydrogen-atom Langevin gate `χ = −⟨r²⟩/6c²`
//!    ([`crate::magnetic::susceptibility::hydrogen_langevin_susceptibility`])
//!    is a verification OF THE ADDED TERM: a single centre has `R_μν = 0`, so
//!    every London moment below vanishes identically and phase inheritance
//!    alone gives `χ ≡ 0`.
//! 3. `⟨μ|L_{O,α}|ν⟩` ([`angular_momentum_matrices`]), the pair-midpoint
//!    second moments ([`pair_midpoint_second_moments`]) and the diamagnetic
//!    `(R_μν×r)⊗(R_μν×r)` ([`diamagnetic_second_moment`]) belong to `T^mag`,
//!    not to the convention layer — they are provided here because they are
//!    closed-form moments, and they are labelled as extension ingredients.
//!
//! # What is closed form NOW, and what is deferred
//!
//! Implemented here (all of them plain Gaussian moments):
//!
//! | object | routine | shape |
//! |---|---|---|
//! | `∂S/∂B_α / i` | [`london_overlap_first_derivative`] | real ANTIsymmetric |
//! | `∂²S/∂B_α∂B_β` | [`london_overlap_second_derivative`] | real symmetric |
//! | `⟨μ|(r−O)_β ∂_γ|ν⟩` | [`moment_velocity_matrices`] | general |
//! | `ε` contraction `= L/(−i)` | [`angular_momentum_matrices`] | real ANTIsymmetric |
//! | `⟨μ|(R_μν×r)_α(R_μν×r)_β|ν⟩` | [`diamagnetic_second_moment`] | real symmetric |
//!
//! | `⟨μ|(r−R_mid)_α(r−R_mid)_β|ν⟩` | [`pair_midpoint_second_moments`] | real symmetric, NON-zero on one centre |
//!
//! | `∂H0/∂B_α / i` | [`h0_first_derivative`] | real ANTIsymmetric |
//!
//! The `T^mag` extension itself now SHIPS, assembled from two of those rows —
//! [`crate::magnetic::field::tmag_blocks`], with its gauge declaration in
//! [`crate::magnetic::field`]'s module docs and its own Langevin gate.
//!
//! [`h0_first_derivative`] ships too (it used to be the deferred seam here):
//! the London phase inherited THROUGH the `S̃` chain — the H0 exponent set,
//! the q-vSZP H0 coefficient response and production's own diatomic-frame
//! transform — and gated against the Richardson finite difference of the
//! full-phase `H0(B)` of [`crate::magnetic::full_phase`]. The anisotropy
//! differentiates both site-centred dipole factors. The finite-`B` Hamiltonian
//! ships with the PAIR-MIDPOINT (Peierls) evaluation of the phase by default
//! and reports its measured distance from the full one
//! ([`crate::magnetic::field::LondonPhase::peierls_vs_full_overlap_defect`]).
//!
//! # Honesty note (track-wide, see [`crate::magnetic`])
//!
//! g-xTB is not parameterized for magnetic response. Everything here is
//! verified as FUNCTIONAL FORM — closed forms, exact (anti)symmetries, the
//! vanishing of the same-atom blocks, unit chains — and absolute accuracy
//! against experiment is `[experimental]`.

use crate::error::{GxtbError, Result};
use crate::formula::diatomic::{
    diatomic_frame_scaled_spherical_overlap, spherical_overlap_from_cartesian,
};
use crate::formula::overlap::{moment_cgto_multi, moment_grad_cgto_multi};
use crate::integrals::{GeneratedSccPotential, ShellBasis, pair_diatomic_scales};
use crate::matrix::Matrix;

/// Fine-structure constant α (CODATA 2022), shared with
/// [`crate::magnetic::hyperfine`] so the two magnetic modules cannot drift.
pub const FINE_STRUCTURE_CONSTANT: f64 = super::hyperfine::FINE_STRUCTURE_CONSTANT;

/// Speed of light in atomic units, `c = 1/α ≈ 137.036`.
///
/// Every `1/2c` in the London phase and every `1/c²` in a diamagnetic term
/// goes through this constant.
pub const SPEED_OF_LIGHT_AU: f64 = 1.0 / FINE_STRUCTURE_CONSTANT;

/// WHICH MAGNETIC MODEL produced a number — the caller-visible declaration
/// demanded by design §8.1.
///
/// The two variants are not two approximations of one thing; they are
/// different Hamiltonians. [`MagneticModel::LondonPhaseInheritance`] is what
/// the g-xTB energy expression itself implies once the basis carries the
/// London phase, and it contains NO `p²`-derived magnetic coupling at all.
/// [`MagneticModel::LondonPhasePlusTmag`] additionally carries the declared
/// model extension `T^mag` (module docs), which is where the paramagnetic
/// `L·B/2c` and diamagnetic `A²/8c²` couplings enter.
///
/// A result type that reports a magnetizability or a shielding MUST carry
/// this field: reporting a phase-inheritance-only number under the name
/// "magnetizability" would be reporting a quantity that is identically zero
/// for an atom.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MagneticModel {
    /// Only the London phase of the existing g-xTB operators (`S`, `S̃`,
    /// `H0`, the ACP projector, the exchange metric). Closed under the
    /// g-xTB energy expression; gives `χ ≡ 0` for a one-centre system.
    LondonPhaseInheritance,
    /// Phase inheritance PLUS the declared extension
    /// `T^mag = ⟨μ_B|½(p+A/c)²|ν_B⟩ − ⟨μ|½p²|ν⟩`. This is a model extension,
    /// not a convention — see the module docs.
    LondonPhasePlusTmag,
}

impl MagneticModel {
    /// A one-line statement fit for a warning list or a report header.
    ///
    /// Deliberately verbose: this string is what a user sees next to a
    /// magnetic number, and the point of design §8.1 is that the extension
    /// is never silent.
    pub fn declaration(self) -> &'static str {
        match self {
            Self::LondonPhaseInheritance => {
                "London phase inheritance only: g-xTB's H0 is a parameterized two-centre form, \
                 so the phase produces only r-moment terms and NO p²-derived magnetic coupling \
                 (paramagnetic L·B/2c and diamagnetic A²/8c² are absent; a one-centre system \
                 has chi identically zero)"
            }
            Self::LondonPhasePlusTmag => {
                "London phase inheritance PLUS the declared model extension \
                 T^mag = <mu_B|(p+A/c)^2/2|nu_B> - <mu|p^2/2|nu> (design §8.1). This is a MODEL \
                 EXTENSION, not a convention: gauge-origin invariance depends on the added term \
                 being GIAO-consistent, and the hydrogen Langevin gate verifies the added term"
            }
        }
    }
}

/// Which second moment a periodic/projected magnetic assembly used
/// (design §8.4 asks for this next to the §8.1 conventions).
///
/// With a parameterized `H0` the object `r H r` is undefined, so the periodic
/// theory works with the PROJECTED position `r̂ := S⁻¹X`. Molecular gates must
/// compare like with like, and the `Exact − Projected` difference is always
/// reported as a basis-projection diagnostic rather than hidden.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SecondMoment {
    /// The genuine two-centre second moment `⟨μ|r_α r_β|ν⟩`.
    Exact,
    /// `X S⁻¹ X` built from the first-moment (position) operator — the only
    /// object available when the Hamiltonian is parameterized (design §8.4).
    Projected,
}

/// Origin convention for the `(r − O)` weight of the orbital-angular-momentum
/// family.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum MomentOrigin {
    /// One global origin for every shell pair (the gauge origin).
    Global([f64; 3]),
    /// `O = ½(R_μ + R_ν)` per shell pair — the GIAO-natural choice
    /// (design §8.1: "the angular-momentum integral as its ε contraction with
    /// pair-midpoint origins"). Symmetric under `μ ↔ ν`, which is what keeps
    /// the ε contraction exactly antisymmetric.
    PairMidpoint,
}

/// Levi-Civita symbol `ε_{abc}` (exact small integers in `f64`).
pub(crate) fn levi_civita(a: usize, b: usize, c: usize) -> f64 {
    match (a, b, c) {
        (0, 1, 2) | (1, 2, 0) | (2, 0, 1) => 1.0,
        (0, 2, 1) | (2, 1, 0) | (1, 0, 2) => -1.0,
        _ => 0.0,
    }
}

/// `(u × v)_axis` for two Cartesian 3-vectors.
fn cross_component(u: [f64; 3], v: [f64; 3], axis: usize) -> f64 {
    let mut out = 0.0;
    for b in 0..3 {
        for c in 0..3 {
            let eps = levi_civita(axis, b, c);
            if eps != 0.0 {
                out += eps * u[b] * v[c];
            }
        }
    }
    out
}

/// Total AO count implied by the shell list.
fn ao_count(shells: &[ShellBasis]) -> usize {
    shells
        .last()
        .map(|shell| shell.ao_offset + shell.ao_count)
        .unwrap_or(0)
}

/// Scatter a spherical shell-pair block into a full AO matrix.
///
/// No mirroring: every ordered shell pair is visited, so each block is
/// written exactly once. That costs a factor of two in integrals and buys the
/// thing scaffolding needs most — the (anti)symmetries below are MEASURED by
/// the tests instead of being imposed by the scatter.
fn scatter(target: &mut Matrix, block: &Matrix, row_offset: usize, col_offset: usize) {
    for r in 0..block.nrows() {
        for c in 0..block.ncols() {
            target[(row_offset + r, col_offset + c)] = block[(r, c)];
        }
    }
}

/// The three first Cartesian moment powers `x, y, z`.
pub(crate) const DIPOLE_POWERS: [[usize; 3]; 3] = [[1, 0, 0], [0, 1, 0], [0, 0, 1]];

/// The six independent second Cartesian moment powers, in the order
/// `(xx, xy, xz, yy, yz, zz)`.
pub(crate) const SECOND_POWERS: [[usize; 3]; 6] = [
    [2, 0, 0],
    [1, 1, 0],
    [1, 0, 1],
    [0, 2, 0],
    [0, 1, 1],
    [0, 0, 2],
];

/// Index into [`SECOND_POWERS`] for the (unordered) axis pair `(a, b)`.
pub(crate) fn second_power_index(a: usize, b: usize) -> usize {
    let (lo, hi) = if a <= b { (a, b) } else { (b, a) };
    match (lo, hi) {
        (0, 0) => 0,
        (0, 1) => 1,
        (0, 2) => 2,
        (1, 1) => 3,
        (1, 2) => 4,
        _ => 5,
    }
}

/// `Λ^{(α)} := ∂S/∂B_α / i`, the REAL antisymmetric London metric response
/// (design §2.1 marks `B{α}` as the one perturbation with an imaginary `S^(B)`).
///
/// # Derivation
///
/// With the pair phase of the module docs,
/// `S_μν(B) = ⟨μ| exp( (i/2c) B·(R_μν × r) ) |ν⟩`, so at `B = 0`
///
/// ```text
///   ∂S_μν/∂B_α = (i/2c) ⟨μ| (R_μν × r)_α |ν⟩ ,   R_μν = R_μ − R_ν ,
/// ```
///
/// i.e. `S^(B_α) = i Λ^(α)` with the real matrix returned here,
///
/// ```text
///   Λ^(α)_μν = (1/2c) Σ_{βγ} ε_{αβγ} (R_μν)_β ⟨μ| r_γ |ν⟩ .
/// ```
///
/// The moments are taken about the COORDINATE ORIGIN, because the London
/// phase is written in the absolute `r`; the residual origin dependence is
/// exactly the diagonal gauge `D = diag(e^{iφ_μ})` of gate N1, and is not a
/// free parameter of this routine.
///
/// # Exact properties (asserted by the unit tests, not imposed by the code)
///
/// - `Λ^(α)` is ANTISYMMETRIC: `⟨μ|r_γ|ν⟩` is symmetric and `(R_μν)_β` flips
///   sign under `μ ↔ ν`.
/// - Every SAME-ATOM block is exactly zero (`R_μν = 0` there), so `S^(B)`
///   is a purely inter-atomic object — an atom has no London metric response.
/// - `S(B)` Hermitian ⇒ `i Λ` Hermitian ⇒ `Λ` real antisymmetric: consistent.
pub fn london_overlap_first_derivative(potential: &GeneratedSccPotential) -> Result<[Matrix; 3]> {
    let shells = &potential.shells;
    let n = ao_count(shells);
    let dipoles = moment_matrices(shells, [0.0; 3])?;
    let mut out = [
        Matrix::zeros(n, n),
        Matrix::zeros(n, n),
        Matrix::zeros(n, n),
    ];
    let scale = 1.0 / (2.0 * SPEED_OF_LIGHT_AU);
    for left in shells {
        for right in shells {
            let mut r_pair = [0.0; 3];
            for axis in 0..3 {
                r_pair[axis] = left.center[axis] - right.center[axis];
            }
            for row in 0..left.ao_count {
                let mu = left.ao_offset + row;
                for col in 0..right.ao_count {
                    let nu = right.ao_offset + col;
                    let moment = [
                        dipoles[0][(mu, nu)],
                        dipoles[1][(mu, nu)],
                        dipoles[2][(mu, nu)],
                    ];
                    for (axis, matrix) in out.iter_mut().enumerate() {
                        matrix[(mu, nu)] = scale * cross_component(r_pair, moment, axis);
                    }
                }
            }
        }
    }
    Ok(out)
}

/// `∂²S/∂B_α∂B_β` — the real symmetric SECOND-order London metric response
/// (`CONV-DERIV`: the bare mixed partial, with no `λ²/2` normalization).
///
/// # Derivation
///
/// `exp(i u·B)` with `u_α = (1/2c)(R_μν × r)_α` gives
/// `∂²/∂B_α∂B_β exp(i u·B)|₀ = −u_α u_β`, hence
///
/// ```text
///   S^(B_α B_β)_μν = −(1/4c²) ⟨μ| (R_μν × r)_α (R_μν × r)_β |ν⟩ .
/// ```
///
/// This is the "Mulliken analogue of diamagnetism" of design §8.1(d): even when
/// the first-order charge response vanishes (`q^(B) = 0`, by the antisymmetry
/// of `δP`), every Mulliken-dependent term still receives
/// `Σ_s v_s pop_s^{(BB)}` from this REAL SYMMETRIC second-order metric — a
/// frozen second-order contribution to `χ` that a first-order-only
/// implementation silently drops.
pub fn london_overlap_second_derivative(
    potential: &GeneratedSccPotential,
) -> Result<[[Matrix; 3]; 3]> {
    let raw = diamagnetic_second_moment(potential)?;
    let scale = -1.0 / (4.0 * SPEED_OF_LIGHT_AU * SPEED_OF_LIGHT_AU);
    Ok(raw.map(|row| row.map(|block| block.scaled(scale))))
}

/// `⟨μ| (R_μν × r)_α (R_μν × r)_β |ν⟩` — the diamagnetic second moment of
/// design §8.1, real and symmetric in both the AO indices and `(α, β)`.
///
/// Assembled from the six Cartesian second moments about the coordinate
/// origin,
///
/// ```text
///   (R×r)_α (R×r)_β = Σ_{jk,lm} ε_{αjk} ε_{βlm} R_j R_l ⟨r_k r_m⟩ ,
/// ```
///
/// so no new recursion is needed. Same-atom blocks vanish exactly.
pub fn diamagnetic_second_moment(potential: &GeneratedSccPotential) -> Result<[[Matrix; 3]; 3]> {
    let shells = &potential.shells;
    let n = ao_count(shells);
    let seconds = second_moment_matrices(shells, [0.0; 3])?;
    let mut out: [[Matrix; 3]; 3] =
        std::array::from_fn(|_| std::array::from_fn(|_| Matrix::zeros(n, n)));
    for left in shells {
        for right in shells {
            let mut r_pair = [0.0; 3];
            for axis in 0..3 {
                r_pair[axis] = left.center[axis] - right.center[axis];
            }
            if r_pair == [0.0; 3] {
                continue;
            }
            for row in 0..left.ao_count {
                let mu = left.ao_offset + row;
                for col in 0..right.ao_count {
                    let nu = right.ao_offset + col;
                    for alpha in 0..3 {
                        for beta in 0..3 {
                            let mut value = 0.0;
                            for j in 0..3 {
                                for k in 0..3 {
                                    let e1 = levi_civita(alpha, j, k);
                                    if e1 == 0.0 {
                                        continue;
                                    }
                                    for l in 0..3 {
                                        for m in 0..3 {
                                            let e2 = levi_civita(beta, l, m);
                                            if e2 == 0.0 {
                                                continue;
                                            }
                                            value += e1
                                                * e2
                                                * r_pair[j]
                                                * r_pair[l]
                                                * seconds[second_power_index(k, m)][(mu, nu)];
                                        }
                                    }
                                }
                            }
                            out[alpha][beta][(mu, nu)] = value;
                        }
                    }
                }
            }
        }
    }
    Ok(out)
}

/// `⟨μ| (r − O)_β ∂_γ |ν⟩`, indexed `[β][γ]` (design §8.1's new-integral list).
///
/// # Why this needs no new recursion
///
/// A Gaussian on centre `B` depends on `r` only through `r − B`, so
/// `∂_γ χ_ν = −∂χ_ν/∂B_γ` and therefore
///
/// ```text
///   ⟨μ| (r−O)_β ∂_γ |ν⟩ = − ∂⟨μ|(r−O)_β|ν⟩ / ∂R_{ν,γ}
/// ```
///
/// which is exactly `−moment_grad_cgto_multi(...).d_center_b[γ]` for the
/// power `e_β`. The PARTIAL derivative at fixed origin is what is wanted, so
/// only `d_center_b` is read — never `d_center_b + d_origin`. That matters
/// for [`MomentOrigin::PairMidpoint`], where the origin itself moves with the
/// ket centre; `moment_grad_cgto_multi` keeps the two channels separate,
/// which is why the midpoint convention costs nothing here.
pub fn moment_velocity_matrices(
    potential: &GeneratedSccPotential,
    origin: MomentOrigin,
) -> Result<[[Matrix; 3]; 3]> {
    let shells = &potential.shells;
    let n = ao_count(shells);
    let mut out: [[Matrix; 3]; 3] =
        std::array::from_fn(|_| std::array::from_fn(|_| Matrix::zeros(n, n)));
    for left in shells {
        let left_functions = left.cartesian_functions(&left.coefficients);
        for right in shells {
            let right_functions = right.cartesian_functions(&right.coefficients);
            let pair_origin = match origin {
                MomentOrigin::Global(o) => o,
                MomentOrigin::PairMidpoint => {
                    let mut o = [0.0; 3];
                    for axis in 0..3 {
                        o[axis] = 0.5 * (left.center[axis] + right.center[axis]);
                    }
                    o
                }
            };
            // cartesian[beta][gamma] over the shell-pair cartesian block.
            let mut cartesian: [[Matrix; 3]; 3] = std::array::from_fn(|_| {
                std::array::from_fn(|_| Matrix::zeros(left_functions.len(), right_functions.len()))
            });
            for (row, left_function) in left_functions.iter().enumerate() {
                for (col, right_function) in right_functions.iter().enumerate() {
                    let batch = moment_grad_cgto_multi(
                        left_function,
                        right_function,
                        pair_origin,
                        &DIPOLE_POWERS,
                    )?;
                    for beta in 0..3 {
                        for gamma in 0..3 {
                            cartesian[beta][gamma][(row, col)] = -batch.d_center_b[beta][gamma];
                        }
                    }
                }
            }
            for beta in 0..3 {
                for gamma in 0..3 {
                    let spherical = spherical_overlap_from_cartesian(
                        &cartesian[beta][gamma],
                        left.angular_momentum,
                        right.angular_momentum,
                    )?;
                    scatter(
                        &mut out[beta][gamma],
                        &spherical,
                        left.ao_offset,
                        right.ao_offset,
                    );
                }
            }
        }
    }
    Ok(out)
}

/// The orbital angular momentum family, with the `−i` FACTORED OUT.
///
/// `L_{O,α} = −i ε_{αβγ} (r−O)_β ∂_γ`, so the matrix returned here is
///
/// ```text
///   M_α := Σ_{βγ} ε_{αβγ} ⟨μ| (r−O)_β ∂_γ |ν⟩ ,      ⟨μ|L_{O,α}|ν⟩ = −i M_α .
/// ```
///
/// `M_α` is REAL and, for an origin that is symmetric under `μ ↔ ν`
/// (a global origin, or [`MomentOrigin::PairMidpoint`]), exactly
/// ANTISYMMETRIC — `(r−O)×∇` is anti-Hermitian on real functions. The tests
/// measure that antisymmetry rather than symmetrizing it away, because a
/// forgotten `d_origin` channel or a wrong `ε` sign shows up there and
/// nowhere else.
///
/// **This object is an ingredient of the declared model extension `T^mag`**
/// ([`MagneticModel::LondonPhasePlusTmag`]), not of the phase-inheritance
/// convention: g-xTB's parameterized `H0` never produces an `L·B` coupling on
/// its own.
pub fn angular_momentum_matrices(
    potential: &GeneratedSccPotential,
    origin: MomentOrigin,
) -> Result<[Matrix; 3]> {
    let mv = moment_velocity_matrices(potential, origin)?;
    let n = mv[0][0].nrows();
    let mut out = [
        Matrix::zeros(n, n),
        Matrix::zeros(n, n),
        Matrix::zeros(n, n),
    ];
    for (alpha, matrix) in out.iter_mut().enumerate() {
        for beta in 0..3 {
            for gamma in 0..3 {
                let eps = levi_civita(alpha, beta, gamma);
                if eps != 0.0 {
                    matrix.add_scaled_assign(&mv[beta][gamma], eps)?;
                }
            }
        }
    }
    Ok(out)
}

/// `⟨μ| (r − R_mid)_α (r − R_mid)_β |ν⟩` with `R_mid = ½(R_μ + R_ν)` the PAIR
/// MIDPOINT, indexed `[α][β]` — the Langevin block of the `T^mag` model
/// extension (theory §14, second order).
///
/// # Why the midpoint and not a global origin
///
/// The extension is written in the GIAO-consistent form
/// `T^mag(B) = Θ(B) ∘ (t⁽¹⁾ + t⁽²⁾)` (see [`crate::magnetic::field`]), where
/// the pair phase `Θ` already carries the whole reference-point dependence.
/// Both cores are therefore referred to the SAME point — the pair midpoint —
/// which makes each of them translation INVARIANT and leaves the covariance
/// entirely to `Θ`. A global origin here would put a second, inconsistent
/// reference point into the same operator and break gate N1 at `O(B²)`.
///
/// Real and SYMMETRIC in both index pairs (the integrand is symmetric under
/// `μ ↔ ν` because the midpoint is), and NON-ZERO on same-atom blocks — which
/// is the whole point: a one-centre system's magnetizability comes from here
/// and from nowhere else.
pub fn pair_midpoint_second_moments(potential: &GeneratedSccPotential) -> Result<[[Matrix; 3]; 3]> {
    let shells = &potential.shells;
    let n = ao_count(shells);
    let mut out: [[Matrix; 3]; 3] =
        std::array::from_fn(|_| std::array::from_fn(|_| Matrix::zeros(n, n)));
    let mut values = vec![0.0; SECOND_POWERS.len()];
    for left in shells {
        let left_functions = left.cartesian_functions(&left.coefficients);
        for right in shells {
            let right_functions = right.cartesian_functions(&right.coefficients);
            let mut origin = [0.0; 3];
            for axis in 0..3 {
                origin[axis] = 0.5 * (left.center[axis] + right.center[axis]);
            }
            let mut cartesian: Vec<Matrix> = (0..SECOND_POWERS.len())
                .map(|_| Matrix::zeros(left_functions.len(), right_functions.len()))
                .collect();
            for (row, left_function) in left_functions.iter().enumerate() {
                for (col, right_function) in right_functions.iter().enumerate() {
                    moment_cgto_multi(
                        left_function,
                        right_function,
                        origin,
                        &SECOND_POWERS,
                        &mut values,
                    )?;
                    for (index, &value) in values.iter().enumerate() {
                        cartesian[index][(row, col)] = value;
                    }
                }
            }
            for alpha in 0..3 {
                for beta in 0..3 {
                    let spherical = spherical_overlap_from_cartesian(
                        &cartesian[second_power_index(alpha, beta)],
                        left.angular_momentum,
                        right.angular_momentum,
                    )?;
                    scatter(
                        &mut out[alpha][beta],
                        &spherical,
                        left.ao_offset,
                        right.ao_offset,
                    );
                }
            }
        }
    }
    Ok(out)
}

/// `⟨μ| r_κ |ν⟩` about `origin`, over the production q-vSZP spherical basis.
///
/// Same composition as [`crate::response::dipole::ao_dipole_matrices`]
/// (cartesian block → spherical transform), written here over all ordered
/// shell pairs so the callers above can read a full matrix without relying on
/// a mirroring convention.
fn moment_matrices(shells: &[ShellBasis], origin: [f64; 3]) -> Result<[Matrix; 3]> {
    let blocks = moment_family(shells, origin, &DIPOLE_POWERS)?;
    let mut iter = blocks.into_iter();
    let x = iter.next().expect("three dipole powers");
    let y = iter.next().expect("three dipole powers");
    let z = iter.next().expect("three dipole powers");
    Ok([x, y, z])
}

/// The six second moments `⟨μ| r_a r_b |ν⟩` about `origin`, in the
/// [`SECOND_POWERS`] order.
fn second_moment_matrices(shells: &[ShellBasis], origin: [f64; 3]) -> Result<Vec<Matrix>> {
    moment_family(shells, origin, &SECOND_POWERS)
}

/// Contracted Cartesian moments for an arbitrary power list, transformed to
/// the production spherical AO basis.
fn moment_family(
    shells: &[ShellBasis],
    origin: [f64; 3],
    powers: &[[usize; 3]],
) -> Result<Vec<Matrix>> {
    let n = ao_count(shells);
    let mut out: Vec<Matrix> = (0..powers.len()).map(|_| Matrix::zeros(n, n)).collect();
    let mut values = vec![0.0; powers.len()];
    for left in shells {
        let left_functions = left.cartesian_functions(&left.coefficients);
        for right in shells {
            let right_functions = right.cartesian_functions(&right.coefficients);
            let mut cartesian: Vec<Matrix> = (0..powers.len())
                .map(|_| Matrix::zeros(left_functions.len(), right_functions.len()))
                .collect();
            for (row, left_function) in left_functions.iter().enumerate() {
                for (col, right_function) in right_functions.iter().enumerate() {
                    moment_cgto_multi(left_function, right_function, origin, powers, &mut values)?;
                    for (index, &value) in values.iter().enumerate() {
                        cartesian[index][(row, col)] = value;
                    }
                }
            }
            for (index, block) in cartesian.iter().enumerate() {
                let spherical = spherical_overlap_from_cartesian(
                    block,
                    left.angular_momentum,
                    right.angular_momentum,
                )?;
                scatter(&mut out[index], &spherical, left.ao_offset, right.ao_offset);
            }
        }
    }
    Ok(out)
}

/// `Λ^{H0,(α)} := ∂H0/∂B_α / i` under FULL (operator-valued) phase
/// inheritance — real ANTISYMMETRIC (molecular GIAO conventions).
///
/// # The chain, and why it is not a matrix multiplication on `H0`
///
/// `H0 = prefactor ∘ S̃` with `S̃` the diatomic-frame SCALED overlap over the
/// H0 exponent set and the q-vSZP H0 coefficient response, and the prefactor
/// `B`-independent (it is a function of the interatomic distances and the
/// shell levels alone). Inheriting the London phase means phasing `S̃`, so the
/// exact finite-`B` block is [`crate::magnetic::full_phase`]'s
///
/// ```text
///   H0(B)_μν = Θ_μν(B) · [ H0 + prefactor ∘ ΔS̃(B) ]_μν ,
///   Θ_μν(B) = exp( i θ_μν ) ,  θ_μν = (1/2c) B·(R_μ × R_ν) ,
///   ΔS̃(B)_μν = (the S̃ chain at the pair wave vector u) − (the S̃ chain at 0) ,
///   u = (1/2c)(B × R_μν) .
/// ```
///
/// Differentiating that product at `B = 0` (where `Θ = 1` and `ΔS̃ = 0`) gives
/// two legs, and the SECOND one is the whole content of this routine:
///
/// ```text
///   ∂H0_μν/∂B_α = i [ θ^{(α)}_μν H0_μν + prefactor_μν · (1/2c) (R_μν × m_μν)_α ] ,
///   θ^{(α)}_μν = (1/2c)(R_μ × R_ν)_α ,
///   m_{k,μν}   = the S̃ CHAIN applied to ⟨μ| (r − R_mid)_k |ν⟩ ,
/// ```
///
/// because `∂/∂u_k` of `⟨μ| e^{i u·(r−R_mid)} |ν⟩` at `u = 0` is
/// `i ⟨μ|(r−R_mid)_k|ν⟩` and `∂u_k/∂B_α = (1/2c) ε_{kαb}(R_μν)_b`, whose
/// contraction is the cross product above. The moments are taken over the H0
/// cartesian functions with the H0 coefficient response and pushed through
/// `pair_diatomic_scales` + [`diatomic_frame_scaled_spherical_overlap`] —
/// production's own transform, which is a REAL LINEAR map on the block and
/// therefore applies to a moment exactly as it applies to the overlap. That
/// is what "the phase is inherited through `S̃`" means operationally; applying
/// a phase to the ASSEMBLED `H0` would produce the first leg only.
///
/// # Exact properties (measured by the tests, not imposed)
///
/// - real ANTISYMMETRIC (`θ` and `R_μν` are antisymmetric, `H0` and `m` are
///   symmetric);
/// - identically zero on every SAME-CENTRE block (`R_μν = 0` removes both legs),
///   so — exactly like [`london_overlap_first_derivative`] — an atom has no
///   `H0` response to `B` at all;
/// - gated against the Richardson finite difference of the FULL-phase `H0(B)`
///   of [`crate::magnetic::full_phase::FullOperatorBlocks`], which is a
///   different code path (a complex-centre moment recursion) for the same
///   object.
///
/// # Errors
///
/// Also differentiates the generated H0 anisotropy, including the distinct
/// origins of the left and right dipole-field factors. An externally supplied
/// anisotropy matrix needs an associated operator representation.
pub fn h0_first_derivative(
    state: &crate::integrals::GeneratedScfState,
    options: &crate::integrals::GeneratedScfOptions,
) -> Result<[Matrix; 3]> {
    let potential = &state.scc_potential;
    let shells = &potential.shells;
    let n = ao_count(shells);
    if state.h0.nrows() != n {
        return Err(GxtbError::InvalidInput(format!(
            "the London-phased H0 derivative needs an H0 of the AO dimension {n}, got {}",
            state.h0.nrows()
        )));
    }
    let prefactor = crate::magnetic::full_phase::eht_prefactor_matrix(state)?;

    // `m_k` — the pair-midpoint FIRST MOMENTS pushed through the S̃ chain.
    let mut moments = [
        Matrix::zeros(n, n),
        Matrix::zeros(n, n),
        Matrix::zeros(n, n),
    ];
    let mut values = vec![0.0; DIPOLE_POWERS.len()];
    for left in shells {
        let left_functions = left.h0_cartesian_functions(&left.h0_response.coeff);
        for right in shells {
            let mut bond = [0.0; 3];
            let mut origin = [0.0; 3];
            for axis in 0..3 {
                bond[axis] = left.center[axis] - right.center[axis];
                origin[axis] = 0.5 * (left.center[axis] + right.center[axis]);
            }
            // A same-centre pair has `R_μν = 0`: both legs vanish, and the
            // block is skipped rather than built and multiplied by zero.
            if bond == [0.0; 3] {
                continue;
            }
            let right_functions = right.h0_cartesian_functions(&right.h0_response.coeff);
            let pair_scales = pair_diatomic_scales(left, right, options.diatomic_scales);
            let mut cartesian: Vec<Matrix> = (0..DIPOLE_POWERS.len())
                .map(|_| Matrix::zeros(left_functions.len(), right_functions.len()))
                .collect();
            for (row, left_function) in left_functions.iter().enumerate() {
                for (col, right_function) in right_functions.iter().enumerate() {
                    moment_cgto_multi(
                        left_function,
                        right_function,
                        origin,
                        &DIPOLE_POWERS,
                        &mut values,
                    )?;
                    for (index, &value) in values.iter().enumerate() {
                        cartesian[index][(row, col)] = value;
                    }
                }
            }
            for (axis, block) in cartesian.iter().enumerate() {
                let spherical = spherical_overlap_from_cartesian(
                    block,
                    left.angular_momentum,
                    right.angular_momentum,
                )?;
                let scaled = diatomic_frame_scaled_spherical_overlap(
                    &spherical,
                    left.angular_momentum,
                    right.angular_momentum,
                    bond,
                    pair_scales,
                )?;
                scatter(&mut moments[axis], &scaled, left.ao_offset, right.ao_offset);
            }
        }
    }

    let scale = 1.0 / (2.0 * SPEED_OF_LIGHT_AU);
    let mut out = [
        Matrix::zeros(n, n),
        Matrix::zeros(n, n),
        Matrix::zeros(n, n),
    ];
    let centers = ao_centers(shells);
    for mu in 0..n {
        for nu in 0..n {
            let a = centers[mu];
            let b = centers[nu];
            let bond = [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
            let moment = [
                moments[0][(mu, nu)],
                moments[1][(mu, nu)],
                moments[2][(mu, nu)],
            ];
            let cross_centers = [
                a[1] * b[2] - a[2] * b[1],
                a[2] * b[0] - a[0] * b[2],
                a[0] * b[1] - a[1] * b[0],
            ];
            for (axis, matrix) in out.iter_mut().enumerate() {
                matrix[(mu, nu)] = scale
                    * (cross_centers[axis] * state.h0[(mu, nu)]
                        + prefactor[(mu, nu)] * cross_component(bond, moment, axis));
            }
        }
    }
    if state.electronic_state.h0_anisotropy.is_some() {
        let anisotropy = crate::magnetic::full_phase::h0_anisotropy_first(state)?;
        for (axis, block) in out.iter_mut().zip(&anisotropy) {
            axis.add_assign(block)?;
        }
    }
    Ok(out)
}

/// Centre of every AO, expanded from the shell list (the same expansion
/// [`crate::magnetic::field`] makes for its phase table).
fn ao_centers(shells: &[ShellBasis]) -> Vec<[f64; 3]> {
    let mut centers = vec![[0.0; 3]; ao_count(shells)];
    for shell in shells {
        for index in 0..shell.ao_count {
            centers[shell.ao_offset + index] = shell.center;
        }
    }
    centers
}

// `T^mag = ⟨μ_B|½(p+A/c)²|ν_B⟩ − ⟨μ|½p²|ν⟩`, the DECLARED MODEL EXTENSION,
// used to be refused here (molecular GIAO conventions) pending "which gauge the vector potential
// is written in, how the added term is made GIAO-consistent so gate N1
// survives, and how it enters the SCF Fock rather than only the response".
// All three are now settled and the term SHIPS — see
// [`crate::magnetic::field::tmag_blocks`] (the two legs) and
// [`crate::magnetic::field`]'s module docs (the gauge declaration: the
// extension is written as `Θ ∘ (t⁽¹⁾ + t⁽²⁾)` with both cores referred to the
// pair midpoint, so `Θ` alone carries the covariance and N1 holds at every
// order in `B`). It enters the SCF Fock in
// [`crate::magnetic::field::magnetic_field_scf`], not only the response.

#[cfg(test)]
mod tests {
    use super::*;
    use crate::calculator::GxtbCalculator;
    use crate::integrals::GeneratedScfOptions;
    use crate::molecule::{CoordinateUnit, Molecule};
    use crate::parameters::ParameterStore;

    fn water() -> (Molecule, crate::integrals::GeneratedScfState) {
        let calculator =
            GxtbCalculator::new(ParameterStore::from_path("data/parameters").expect("parameters"));
        let molecule =
            Molecule::from_xyz_file("data/water.xyz", CoordinateUnit::Angstrom).expect("water");
        let options = GeneratedScfOptions::default();
        let state = calculator
            .generate_scf_state(&molecule, options)
            .expect("water SCF");
        (molecule, state)
    }

    fn max_asymmetry(matrix: &Matrix, sign: f64) -> f64 {
        let mut worst = 0.0_f64;
        for r in 0..matrix.nrows() {
            for c in 0..matrix.ncols() {
                worst = worst.max((matrix[(r, c)] - sign * matrix[(c, r)]).abs());
            }
        }
        worst
    }

    /// The London metric response is EXACTLY antisymmetric, and exactly zero
    /// on every same-atom block.
    ///
    /// Both are structural: `(R_μ − R_ν)` flips sign under the swap while the
    /// dipole moment does not, and `R_μν = 0` on an atom. The second half is
    /// the statement that an ATOM has no London metric response at all —
    /// which is why the whole magnetizability of a one-centre system comes
    /// from the declared `T^mag` extension and not from the convention.
    #[test]
    fn london_overlap_first_derivative_is_antisymmetric_and_interatomic() {
        let (molecule, state) = water();
        let lambda = london_overlap_first_derivative(&state.scc_potential).expect("Lambda");
        let shells = &state.scc_potential.shells;
        for (axis, matrix) in lambda.iter().enumerate() {
            let defect = max_asymmetry(matrix, -1.0);
            // Threshold: exact cancellation of identical products — f64
            // rounding of a sum of ≤3 terms, so 1e-14 absolute is generous.
            assert!(
                defect <= 1.0e-14,
                "axis {axis}: antisymmetry defect {defect:e}"
            );
            let mut same_atom_max = 0.0_f64;
            for left in shells {
                for right in shells {
                    if left.atom_index != right.atom_index {
                        continue;
                    }
                    for row in 0..left.ao_count {
                        for col in 0..right.ao_count {
                            same_atom_max = same_atom_max
                                .max(matrix[(left.ao_offset + row, right.ao_offset + col)].abs());
                        }
                    }
                }
            }
            assert_eq!(
                same_atom_max, 0.0,
                "axis {axis}: a same-atom block of S^(B) is non-zero"
            );
        }
        assert_eq!(molecule.len(), 3, "water fixture");
    }

    /// The second-order London metric is real symmetric in the AO indices and
    /// in `(α, β)`, and it is NOT zero — it is the frozen "Mulliken
    /// diamagnetism" of design §8.1(d) that a first-order-only implementation
    /// drops silently.
    #[test]
    fn london_overlap_second_derivative_is_symmetric_and_nonzero() {
        let (_molecule, state) = water();
        let second = london_overlap_second_derivative(&state.scc_potential).expect("S^(BB)");
        let mut largest = 0.0_f64;
        for alpha in 0..3 {
            for beta in 0..3 {
                let defect = max_asymmetry(&second[alpha][beta], 1.0);
                assert!(
                    defect <= 1.0e-14,
                    "({alpha},{beta}): AO symmetry defect {defect:e}"
                );
                let cartesian = second[alpha][beta]
                    .sub(&second[beta][alpha])
                    .expect("same shape")
                    .max_abs();
                assert!(
                    cartesian <= 1.0e-14,
                    "({alpha},{beta}): Cartesian symmetry defect {cartesian:e}"
                );
                largest = largest.max(second[alpha][beta].max_abs());
            }
        }
        assert!(
            largest > 1.0e-8,
            "the second-order London metric collapsed to zero ({largest:e}) — the frozen \
             second-order (Mulliken-diamagnetic) contribution to chi would be lost"
        );
    }

    /// The ε contraction of the moment-velocity family is exactly
    /// antisymmetric, for BOTH origin conventions.
    ///
    /// This is the gate on the `d_center_b`-only reading: had the routine
    /// added `d_origin` (the total rather than the partial derivative), the
    /// pair-midpoint variant would break antisymmetry while the global-origin
    /// variant would not, so running both separates the two mistakes.
    #[test]
    fn angular_momentum_is_antisymmetric_for_both_origins() {
        let (_molecule, state) = water();
        for origin in [MomentOrigin::Global([0.0; 3]), MomentOrigin::PairMidpoint] {
            let l = angular_momentum_matrices(&state.scc_potential, origin).expect("L");
            for (axis, matrix) in l.iter().enumerate() {
                let defect = max_asymmetry(matrix, -1.0);
                // Threshold: 1e-12 absolute. The elements are contracted
                // Gaussian derivatives of order ~1, so this is several
                // hundred ulp — a sign or channel error is O(1).
                assert!(
                    defect <= 1.0e-12,
                    "{origin:?} axis {axis}: antisymmetry defect {defect:e}"
                );
            }
        }
    }

    /// `⟨μ|(r−O)_β ∂_γ|ν⟩` traced against the overlap-like identity: summing
    /// the DIAGONAL of the `β = γ` blocks over the three axes gives
    /// `⟨μ| (r−O)·∇ |μ⟩`, which for a normalized real orbital is exactly
    /// `−3/2` times the norm (virial-style scaling identity
    /// `∫ χ (r·∇) χ = −(3/2)∫χ²`, from integrating `∇·(r χ²)` by parts).
    ///
    /// It is worth a test because it exercises the same `d_center_b` channel
    /// the angular momentum uses, with a completely different contraction —
    /// an ε-sign error passes the antisymmetry test and fails this one.
    #[test]
    fn moment_velocity_diagonal_reproduces_the_scaling_identity() {
        let (_molecule, state) = water();
        let mv = moment_velocity_matrices(&state.scc_potential, MomentOrigin::PairMidpoint)
            .expect("moment velocity");
        // The zeroth moment built through the SAME composition (cartesian
        // contraction → spherical transform), so the identity is tested
        // against the norm this module actually sees...
        let own = moment_family(&state.scc_potential.shells, [0.0; 3], &[[0, 0, 0]])
            .expect("zeroth moment");
        let overlap = &own[0];
        let n = overlap.nrows();
        let mut worst = 0.0_f64;
        for mu in 0..n {
            let mut trace = 0.0;
            for axis in 0..3 {
                trace += mv[axis][axis][(mu, mu)];
            }
            let expected = -1.5 * overlap[(mu, mu)];
            worst = worst.max((trace - expected).abs());
        }
        // Threshold: 1e-12 absolute on quantities of order 1.5.
        assert!(
            worst <= 1.0e-12,
            "the (r-O)·grad scaling identity is off by {worst:e}"
        );
        // ...and that composition is the PRODUCTION one: the zeroth moment
        // must be the production overlap. This is what certifies that the
        // London/GIAO matrices live in the same AO basis the density matrix
        // refers to (the point-value gate's argument, one order up).
        //
        // MEASURED SUBTLETY, worth a line because it would otherwise look
        // like a basis bug: the PRODUCTION overlap carries
        // `GeneratedScfOptions::overlap_diagonal_shift` (default 1e-8) on its
        // diagonal, a conditioning shift for the generalized eigenproblem.
        // The raw moment integrals do not. The comparison therefore removes
        // that known shift instead of loosening the tolerance to 1e-8, which
        // would have hidden a real 1e-9 basis discrepancy.
        let shift = GeneratedScfOptions::default().overlap_diagonal_shift;
        assert!(shift > 0.0, "the fixture is built with the default shift");
        let mut worst_pair = (0usize, 0usize);
        let mut mismatch = 0.0_f64;
        for r in 0..n {
            for c in 0..n {
                let production = state.overlap[(r, c)] - if r == c { shift } else { 0.0 };
                let d = (overlap[(r, c)] - production).abs();
                if d > mismatch {
                    mismatch = d;
                    worst_pair = (r, c);
                }
            }
        }
        assert!(
            mismatch <= 1.0e-12,
            "the zeroth moment differs from the (shift-corrected) production overlap by \
             {mismatch:e} at {worst_pair:?} — the GIAO moments would be in a different basis \
             from the density matrix"
        );
    }

    #[test]
    fn the_h0_anisotropy_phase_matches_independent_finite_field_integrals() {
        use crate::magnetic::field::{LondonPhase, LondonPhaseModel};
        use crate::magnetic::full_phase::FullOperatorBlocks;
        let (mut state, options) = full_phase_water(true);
        let with_anisotropy = h0_first_derivative(&state, &options).unwrap();
        let anisotropy = state.electronic_state.h0_anisotropy.take().unwrap();
        let isotropic = h0_first_derivative(&state, &options).unwrap();
        state.electronic_state.h0_anisotropy = Some(anisotropy);
        let expected: [_; 3] =
            std::array::from_fn(|axis| with_anisotropy[axis].sub(&isotropic[axis]).unwrap());
        let mut norm = 0.0_f64;
        let mut errors = [0.0_f64; 4];
        let mut extrapolated_error = 0.0_f64;
        for (axis, analytic) in expected.iter().enumerate() {
            norm = norm.max(analytic.max_abs());
            let mut differences = Vec::new();
            for (step_index, width) in [0.16, 0.08, 0.04, 0.02].into_iter().enumerate() {
                let mut field = [0.0; 3];
                let mut finite = Matrix::zeros(state.ao_count, state.ao_count);
                for sign in [-1.0, 1.0] {
                    field[axis] = sign * width;
                    let full = FullOperatorBlocks::build(&state, &options, field).unwrap();
                    let iso_baseline = state.electronic_state.h0_anisotropy.take();
                    let isotropic = FullOperatorBlocks::build(&state, &options, field).unwrap();
                    state.electronic_state.h0_anisotropy = iso_baseline;
                    let phase = LondonPhase::new(
                        &state.scc_potential,
                        field,
                        LondonPhaseModel::FullOperator,
                    )
                    .unwrap();
                    let using_anisotropy = phase.apply_complex(&full.h_core).im;
                    let isotropic = phase.apply_complex(&isotropic.h_core).im;
                    finite
                        .add_scaled_assign(
                            &using_anisotropy.sub(&isotropic).unwrap(),
                            sign / (2.0 * width),
                        )
                        .unwrap();
                }
                errors[step_index] =
                    errors[step_index].max(finite.sub(analytic).unwrap().max_abs());
                differences.push(finite);
            }
            let mut extrapolation = differences[3].scaled(4.0 / 3.0);
            extrapolation
                .add_scaled_assign(&differences[2], -1.0 / 3.0)
                .unwrap();
            extrapolated_error =
                extrapolated_error.max(extrapolation.sub(analytic).unwrap().max_abs());
        }
        println!(
            "H2O H0 anisotropy dH/dB scale {norm:.9e}, errors {errors:?}, Richardson {extrapolated_error:.9e}"
        );
        assert!(norm > 1e-6);
        assert!((3.5..=4.5).contains(&(errors[0] / errors[1])));
        assert!(extrapolated_error < 1e-10 * norm);
    }

    /// The `FullOperator` water fixture, with AES switched off.
    fn full_phase_water(
        include_anisotropy: bool,
    ) -> (crate::integrals::GeneratedScfState, GeneratedScfOptions) {
        let calculator =
            GxtbCalculator::new(ParameterStore::from_path("data/parameters").expect("parameters"));
        let molecule =
            Molecule::from_xyz_file("data/water.xyz", CoordinateUnit::Angstrom).expect("water");
        let mut options = GeneratedScfOptions::default();
        options.include_h0_anisotropy = include_anisotropy;
        options.include_aes = false;
        let state = calculator
            .generate_scf_state(&molecule, options.clone())
            .expect("water SCF");
        (state, options)
    }

    /// design §8.2 gate (v): the CLOSED-FORM `∂H0/∂B` against the Richardson
    /// finite difference of the FULL-phase `H0(B)`.
    ///
    /// The two sides are different code: the analytic one runs a real
    /// first-moment recursion through production's diatomic-frame transform;
    /// the FD side evaluates `Θ(B) ∘ W^{H0}(B)` with `W` from
    /// [`crate::magnetic::london`]'s COMPLEX-PRODUCT-CENTRE moment recursion.
    /// Agreement is therefore a statement about the derivation, not about one
    /// routine reproducing itself.
    ///
    /// Arbitration: a central difference has an `O(h²)` error, so the error
    /// ratio between step `h` and `h/2` must sit in `[3.5, 4.5]` — the same
    /// convergence-ratio arbitration design §1.6(d) uses — and the Richardson
    /// extrapolate `(4 D(h/2) − D(h))/3` must then agree far more tightly
    /// than either difference alone.
    #[test]
    fn the_h0_first_derivative_matches_the_full_phase_richardson_difference() {
        use crate::magnetic::full_phase::FullOperatorBlocks;
        let (state, options) = full_phase_water(false);
        let analytic = h0_first_derivative(&state, &options).expect("dH0/dB");
        let n = analytic[0].nrows();

        // The full-phase `H0(B)` = `Θ(B) ∘ W^{H0}(B)`, imaginary channel.
        let imaginary_h0 = |field: [f64; 3]| -> Matrix {
            let blocks = FullOperatorBlocks::build(&state, &options, field).expect("W(B)");
            let phase = crate::magnetic::field::LondonPhase::new(
                &state.scc_potential,
                field,
                crate::magnetic::field::LondonPhaseModel::FullOperator,
            )
            .expect("phase");
            phase.apply_complex(&blocks.h_core).im
        };

        for axis in 0..3 {
            let mut errors = [0.0_f64; 2];
            let mut differences: Vec<Matrix> = Vec::new();
            for (index, step) in [1.0e-3_f64, 5.0e-4].into_iter().enumerate() {
                let mut plus = [0.0; 3];
                let mut minus = [0.0; 3];
                plus[axis] = step;
                minus[axis] = -step;
                let up = imaginary_h0(plus);
                let down = imaginary_h0(minus);
                let mut difference = Matrix::zeros(n, n);
                let mut worst = 0.0_f64;
                for r in 0..n {
                    for c in 0..n {
                        let value = (up[(r, c)] - down[(r, c)]) / (2.0 * step);
                        difference[(r, c)] = value;
                        worst = worst.max((value - analytic[axis][(r, c)]).abs());
                    }
                }
                errors[index] = worst;
                differences.push(difference);
            }
            let ratio = errors[0] / errors[1].max(f64::MIN_POSITIVE);
            // Richardson: (4 D(h/2) − D(h)) / 3.
            let mut extrapolated = 0.0_f64;
            for r in 0..n {
                for c in 0..n {
                    let value = (4.0 * differences[1][(r, c)] - differences[0][(r, c)]) / 3.0;
                    extrapolated = extrapolated.max((value - analytic[axis][(r, c)]).abs());
                }
            }
            let scale = analytic[axis].max_abs();
            println!(
                "axis {axis}: |dH0/dB| = {scale:.6e}; FD error h = {:.3e}, h/2 = {:.3e}, ratio \
                 {ratio:.3}; Richardson residual {extrapolated:.3e}",
                errors[0], errors[1]
            );
            assert!(
                scale > 1.0e-8,
                "axis {axis}: the analytic dH0/dB vanished ({scale:e}) — the gate would be vacuous"
            );
            assert!(
                (3.5..=4.5).contains(&ratio),
                "axis {axis}: the central-difference convergence ratio is {ratio}, outside \
                 [3.5, 4.5] — the two sides are not the same derivative"
            );
            // Threshold: 1e-9 ABSOLUTE on the Richardson extrapolate. The
            // remaining error is the O(h⁴) term plus f64 cancellation at
            // h = 5e-4 on entries of order 1e-3, i.e. ~1e-11 expected; the
            // bound is two orders looser so a rounding tail cannot flake it.
            assert!(
                extrapolated <= 1.0e-9,
                "axis {axis}: Richardson residual {extrapolated:e} exceeds 1e-9"
            );
        }
    }

    /// `∂H0/∂B_α / i` is exactly antisymmetric and exactly zero on every
    /// same-centre block — the same two structural facts
    /// [`london_overlap_first_derivative`] has, for the same reason
    /// (`R_μν = 0`), and the reason an ATOM has no `H0` response to `B`.
    #[test]
    fn the_h0_first_derivative_is_antisymmetric_and_interatomic() {
        let (state, options) = full_phase_water(false);
        let lambda = h0_first_derivative(&state, &options).expect("dH0/dB");
        let shells = &state.scc_potential.shells;
        for (axis, matrix) in lambda.iter().enumerate() {
            let defect = max_asymmetry(matrix, -1.0);
            // Threshold: 1e-14 absolute — the two legs are products of
            // identical f64 words with opposite signs.
            assert!(
                defect <= 1.0e-14,
                "axis {axis}: antisymmetry defect {defect:e}"
            );
            let mut same_atom_max = 0.0_f64;
            for left in shells {
                for right in shells {
                    if left.atom_index != right.atom_index {
                        continue;
                    }
                    for row in 0..left.ao_count {
                        for col in 0..right.ao_count {
                            same_atom_max = same_atom_max
                                .max(matrix[(left.ao_offset + row, right.ao_offset + col)].abs());
                        }
                    }
                }
            }
            assert_eq!(
                same_atom_max, 0.0,
                "axis {axis}: a same-atom block of dH0/dB is non-zero"
            );
        }
    }

    /// The pair-midpoint second moments are real, symmetric in both index
    /// pairs, and — unlike every other block in this module — NON-ZERO on the
    /// same-atom diagonal.
    ///
    /// That last clause is the load-bearing one: `S^(B)`, `S^(BB)` and the
    /// diamagnetic `(R_μν×r)⊗(R_μν×r)` all vanish identically when
    /// `R_μν = 0`, so a one-centre system's entire magnetic response comes
    /// from THIS block — the Langevin leg of the declared `T^mag` extension.
    #[test]
    fn the_pair_midpoint_second_moments_are_symmetric_and_nonzero_on_one_centre() {
        let (_molecule, state) = water();
        let seconds = pair_midpoint_second_moments(&state.scc_potential).expect("second moments");
        for alpha in 0..3 {
            for beta in 0..3 {
                // Threshold: 1e-13 absolute. The entries are contracted
                // Gaussian second moments of order 1; a transform or origin
                // error is O(1).
                let defect = max_asymmetry(&seconds[alpha][beta], 1.0);
                assert!(
                    defect <= 1.0e-13,
                    "({alpha},{beta}): AO symmetry defect {defect:e}"
                );
                let cartesian = seconds[alpha][beta]
                    .sub(&seconds[beta][alpha])
                    .expect("same shape")
                    .max_abs();
                assert!(
                    cartesian <= 1.0e-14,
                    "({alpha},{beta}): Cartesian symmetry defect {cartesian:e}"
                );
            }
        }
        // The trace of the diagonal on the FIRST AO (an oxygen s function):
        // ⟨r²⟩ about its own centre, which must be a positive number of order
        // one bohr² — zero here would mean the whole T^mag extension is
        // vacuous.
        let mean_square = seconds[0][0][(0, 0)] + seconds[1][1][(0, 0)] + seconds[2][2][(0, 0)];
        assert!(
            mean_square > 0.1,
            "the one-centre <r^2> collapsed to {mean_square:e}"
        );
    }

    /// The model declaration is not empty prose: both variants say, in one
    /// sentence, whether the `p²`-derived coupling is present.
    #[test]
    fn the_magnetic_model_declares_whether_tmag_is_present() {
        assert!(
            MagneticModel::LondonPhaseInheritance
                .declaration()
                .contains("identically zero")
        );
        assert!(
            MagneticModel::LondonPhasePlusTmag
                .declaration()
                .contains("MODEL EXTENSION")
        );
        assert_ne!(
            MagneticModel::LondonPhaseInheritance,
            MagneticModel::LondonPhasePlusTmag
        );
    }

    /// `c = 1/α` to the precision of the shared constant.
    #[test]
    fn the_speed_of_light_is_the_inverse_fine_structure_constant() {
        assert!((SPEED_OF_LIGHT_AU - 137.035_999_177).abs() < 1.0e-6);
        assert!((SPEED_OF_LIGHT_AU * FINE_STRUCTURE_CONSTANT - 1.0).abs() < 1.0e-15);
    }
}
