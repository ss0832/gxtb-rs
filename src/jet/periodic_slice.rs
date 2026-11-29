// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! the periodic and strain Jet seeds verification slice: the periodic layer — lattice algebra, image
//! translations, the softmin window and both Ewald kernels — read through
//! `Jet`s (design §1.3 (the periodic and strain Jet seeds), §1.4(e)/(f), §1.6).
//!
//! Ten gate families, all in the `assert!(err <= tol)` form (NaN fails) with an
//! explicit non-vacuity floor on every compared reference scale:
//!
//! 1. **bit identity** — `periodic::lattice::legacy`, `periodic::ewald::legacy`
//!    and `periodic::ewald_q::legacy` (the verbatim pre-the periodic and strain Jet seeds bodies) vs the
//!    `::<f64>` instantiation on a fixed grid of 1040 (cell, α, displacement,
//!    `same_site`) points for the Ewald kernels plus 260 for the lattice and
//!    softmin bodies and 240 for the finite-q kernel, `to_bits()` equality;
//!    plus `EwaldSummation::lift::<f64>` reproducing the constructor's own
//!    image/G data bit for bit;
//! 2. **orders 1–2** vs the hand-written `field_kernel`,
//!    `field_gradient_kernel`, `pair_potential_strain`, `field_kernel_strain`,
//!    `field_gradient_kernel_strain`, `EwaldSummation::stress` and
//!    `softmin_pair_kernel_second_derivative`, and — order 3 — against
//!    `field_hessian_kernel`, which is a hand-written THIRD derivative and so
//!    a stronger reference than any finite difference;
//! 3. **orders 3–4** vs Richardson-arbitrated central differences of those
//!    hand-written second derivatives (design §1.6(d): ratio in [3.5, 4.5]),
//!    including the two objects that have NO hand-written reference anywhere —
//!    `∇⁴Γ_per` and the `ε⊗ε` second strain derivative;
//! 4. **α invariance** of the tolerance-converged energy AND of its Jet
//!    derivatives, at two splitting parameters, including the IMAGINARY part
//!    of the finite-q kernel;
//! 5. **strain identities** — the Jet strain derivative of the total energy vs
//!    the production `stress`, the mixed `(R, ε)` second derivative vs two
//!    independent one-sided routes, and rigid-rotation invariance;
//! 6. **all 16 mixed subsets** vs the independent nested-`Dual` cross engine;
//! 7. the **`G·r` phase rule** of design §1.4(e)/the strain-only constancy of G·r: exact zeros under a
//!    pure-strain seed, a surviving `u` component under a mixed one;
//! 8. the **softmin `best` shift** cancelling identically in the normalization
//!    (the claim that licenses keeping `best` an `f64` constant, design §1.2);
//! 9. **softmin wrap continuity** — value, gradient and Hessian across the
//!    integer-wrap event the softmin convention exists to smooth;
//! 10. the **analytic lattice-strain derivatives** `∂V/∂ε = V δ` and
//!     `∂b_i/∂ε = −εᵀ b_i` read off a strain Jet;
//! 11. the finite-q kernel's `∇` vs central differences and its **Hermiticity
//!     at EVERY Taylor order** (design §1.3 (the periodic and strain Jet seeds)).
//!
//! Explicitly deferred: the phase-twist supercell identity of
//! [`crate::periodic::ewald_q`] is NOT re-run per Jet order here. It needs a
//! Jet-valued supercell Ewald sum (`N_cells`× the image and G sets of an
//! already-tolerance-converged evaluator), which costs more than every other
//! gate in this file put together; the `f64` phase-twist gate in `ewald_q.rs`
//! plus gate 11's per-order Hermiticity and gate 4's per-order α invariance
//! (which is what actually caught a conjugated reciprocal phase, both here in
//! the earlier plan and independently in the reference PM3 code) cover the same failure
//! mode. Revisit if §4b periodic arbitrary-order response needs it.
//!
//! # The strain FRAME, and why the second-order finite differences carry an
//! extra closed-form term (design §1.4(e), plan the strain-only constancy of G·r)
//!
//! The Jet seed of [`seed`](super::seed) is LINEAR: with two strain directions
//! the total deformation is `S(t) = 1 + t_A εᴬ + t_B εᴮ`, and with a Cartesian
//! direction the displacement is `x = S d⁰ + t_u u` — the POST-strain Cartesian
//! frame, no `ε·u` cross term.
//!
//! The hand-written `pair_potential_strain` is a MULTIPLICATIVE derivative
//! instead: at a configuration `S₀` it returns
//! `M_αβ(S₀) = ∂/∂δ Γ((1 + δ e_αβ) S₀)|₀ = Σ_ν ∂Γ/∂S_αν S₀_βν`. Composing it in
//! a finite difference therefore differentiates `S = (1 + δεᴬ)(1 + tεᴮ)`, whose
//! expansion carries the product `δt εᴬεᴮ` that the linear seed does not have.
//! The two second derivatives differ by exactly that term:
//!
//! ```text
//!   d/dt [Σ εᴬ M(1 + tεᴮ)]|₀ = ∂²Γ/∂t_A∂t_B  +  Σ_αν (εᴬεᴮ)_αν ∂Γ/∂S_αν
//!   d/dt [Σ εᴬ M(d⁰ + t u)]|₀ = ∂²Γ/∂t_u∂t_ε  +  Σ_α (∂Γ/∂x_α)(εᴬu)_α
//! ```
//!
//! Both correction terms are FIRST derivatives contracted with a product of
//! the two seed directions, i.e. they are the `MixedDerivativeFrame` conversion
//! of design §1.4(e), not an error on either side: gates 3 and 5 therefore
//! compare `Jet + frame term` against the finite difference, and gate 5's
//! `field_kernel_strain` route — a FIRST derivative, hence frame-independent —
//! is what checks the Jet itself. Measured on the periodic and strain Jet seeds fixture the frame terms
//! are `−2.53e-5` (`ε⊗ε`) and `−1.44e-3` (mixed `(R, ε)`), i.e. 77 % and 75 %
//! of the finite difference: not a rounding-level detail.
//!
//! **§7 strain response must not feed a linear-seed Jet second derivative into a formula
//! derived for the affine frame** — elastic constants, the internal-strain
//! tensor and TOEC are exactly such formulas — or it picks this term up with
//! the wrong sign or not at all.
//!
//! # Why the fixtures are symmetry-broken
//! The generic cell `TRICLINIC` is a full 3×3 with no zero entry, no repeated
//! entry and no axis alignment; the pair displacements avoid every coordinate
//! plane and every equal-component direction. On a cubic cell with an
//! axis-aligned displacement whole families of mixed derivatives —
//! `∂³Γ/∂x∂y∂z` and the entire `ε_12` strain response among them — vanish
//! identically and the comparisons would be vacuous; `ORTHORHOMBIC` and the
//! real NaCl rocksalt cell are kept because they are the cases production
//! actually runs, and they are used only where the reference is non-zero
//! anyway (the non-vacuity floor enforces that).
//!
//! # Guards, kinks and value-level decisions found in the periodic and strain Jet seeds scope
//! * `r <= 1e-14` in every Ewald real-space loop is a numerical guard on a
//!   genuine `1/r` singularity — a constant branch, zero derivative. It is NOT
//!   the `Matrix::mul` `aik == 0.0` sparsity skip of design §1.2: dropping it
//!   would produce `inf`/`NaN`, not merely restore a term.
//! * `r > real_cutoff` (and `distance > real_cutoff` in the finite-q kernel)
//!   is the FIXED IMAGE SET convention, not an optimization: the set is decided
//!   at the base point and held, exactly as α is (design §1.4(e)). Dropping it
//!   would ADD terms and change the `f64` value, so it stays; the α-invariance
//!   gate is what proves the set is big enough.
//! * `f.value().round()` in the softmin window is an integer wrap — a
//!   piecewise-CONSTANT selection, so the Jet is the exact derivative of the
//!   branch the base point sits in. Gate 9 shows the softmin blend is smooth
//!   ACROSS that branch change, which is the whole point of the convention.
//! * `best = min d²` is an `f64` constant by design §1.2; gate 8 proves the
//!   claim that licenses it.
//! * the `normalized >= 1e-16` retention filter is a model truncation, not a
//!   sparsity skip: the dropped weights are below `f64` resolution of the
//!   value, but dropping the FILTER would change the `f64` value, so it stays
//!   and the retained set is fixed at the base point like every other set.
//! * **no `aik == 0.0`-style value-sparsity skip exists anywhere in the periodic and strain Jet seeds
//!   scope**, so the "drop it in the generic body" rule of design §1.2 has no
//!   call site here. Every value branch listed above is either a singularity
//!   guard or a fixed-set decision, and each is allow-listed in
//!   [`super::kink_audit`] with that reason.
//!
//! # Body frame vs lab frame under strain
//! Everything in this scope that rides on an atom or a cell was audited for
//! whether it is a LAB-frame length (scales as `(1+ε)`) or a body-frame /
//! computational constant (does not):
//! * lab frame, scaled by the seed: the pair displacement `r_i − r_j`, the
//!   image translations `T = n·A(ε)`, the reciprocal vectors `G = m·B(ε)`, the
//!   cell volume `V = det A(ε)` and everything built from them;
//! * constants, deliberately NOT scaled: the Ewald splitting parameter `α`,
//!   the real cutoff and `g_max`, the tolerance, the self term `2α/√π`, and
//!   the softmin sharpness `τ²`. `α` and `τ²` are convention choices, and the
//!   production `f64` stress path treats both as constants too — scaling
//!   either would put a spurious term in the virial.
//! * there is no fixed atom-attached offset in this scope (the AES multipole
//!   site offsets, which are body-frame lengths, live in `formula/multipole.rs`
//!   and are outside the periodic and strain Jet seeds).

use crate::integrals::{
    exchange_softmin_tau_sq, softmin_pair_kernel, softmin_pair_kernel_second_derivative,
    softmin_pair_kernel_value,
};
use crate::periodic::ewald::{
    EwaldSummation, EwaldSummationT, ReciprocalPhase, legacy as ewald_legacy,
};
use crate::periodic::ewald_q::{EwaldQ, legacy as ewald_q_legacy};
use crate::periodic::lattice::{self, Lattice, legacy as lattice_legacy};

use super::dual::{Dual4, Nested};
use super::seed::{self, Direction};
use super::{Jet, Jet2x4, Jet3x2, Jet3x4, Jet4x4, LhsOps, Scalar, richardson_arbitrated};

/// Floor below which a reference is treated as numerically meaningless and the
/// comparison as vacuous.
const NON_VACUITY_FLOOR: f64 = 1.0e-11;

/// The Ewald tolerance of the accuracy gates (the production default range).
const TIGHT_TOLERANCE: f64 = 1.0e-12;
/// The Ewald tolerance of the bit-identity grid — looser only to keep 1040
/// grid points × four kernels inside a test budget; bit identity does not
/// depend on how converged the sum is.
const GRID_TOLERANCE: f64 = 1.0e-8;

// ---------------------------------------------------------------------------
// Fixtures
// ---------------------------------------------------------------------------

/// Generic triclinic cell: a full 3×3 with no zero, no repeated entry and no
/// axis alignment (see the module header).
const TRICLINIC: [[f64; 3]; 3] = [[6.90, 0.31, -0.47], [0.83, 6.10, 0.22], [-0.41, 0.57, 7.70]];
/// Orthorhombic cell with three different edges.
const ORTHORHOMBIC: [[f64; 3]; 3] = [[7.30, 0.0, 0.0], [0.0, 8.10, 0.0], [0.0, 0.0, 9.50]];
/// Strongly skewed ("near-degenerate") cell — the one `neighbors.rs` uses to
/// stress the translation bound.
const SKEWED: [[f64; 3]; 3] = [[6.0, 0.0, 0.0], [3.0, 5.2, 0.0], [1.0, 1.3, 7.5]];
/// The compact triclinic water cell the EEQ-BC / phonon periodic gates use.
const WATER_CELL: [[f64; 3]; 3] = [[12.0, 0.0, 0.0], [0.6, 12.0, 0.0], [-0.4, 0.3, 12.0]];
/// NaCl rocksalt conventional lattice parameter (bohr).
const NACL_A: f64 = 10.66;

fn nacl_rows() -> [[f64; 3]; 3] {
    let h = 0.5 * NACL_A;
    [[0.0, h, h], [h, 0.0, h], [h, h, 0.0]]
}

/// The five cells of the bit grid, in a fixed order.
fn grid_cells() -> Vec<(&'static str, [[f64; 3]; 3])> {
    vec![
        ("triclinic", TRICLINIC),
        ("orthorhombic", ORTHORHOMBIC),
        ("skewed", SKEWED),
        ("water", WATER_CELL),
        ("nacl-fcc", nacl_rows()),
    ]
}

fn lattice_of(rows: [[f64; 3]; 3]) -> Lattice {
    Lattice::new(rows).expect("fixture cell")
}

/// Thirteen separations from coincident through 12 bohr, spanning inside and
/// outside the softmin weight horizon (`Δd² ≥ 37τ² = 18.5 bohr²`) and both
/// sides of every real-space cutoff the grid uses.
const GRID_DISTANCES: [f64; 13] = [
    0.0, 0.05, 0.3, 0.8, 1.5, 2.2, 3.1, 4.0, 5.5, 7.0, 8.5, 10.0, 12.0,
];

/// Four unit orientations: one axis-parallel (the degenerate case) and three
/// generic ones with no vanishing or repeated component.
fn grid_orientations() -> [[f64; 3]; 4] {
    let n = |v: [f64; 3]| {
        let r = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
        [v[0] / r, v[1] / r, v[2] / r]
    };
    [
        [0.0, 0.0, 1.0],
        n([0.63, -0.41, 0.87]),
        n([-0.22, 0.94, 0.13]),
        n([0.37, 0.71, -0.59]),
    ]
}

/// 13 × 4 = 52 displacements.
fn grid_displacements() -> Vec<[f64; 3]> {
    let mut out = Vec::with_capacity(52);
    for distance in GRID_DISTANCES {
        for u in grid_orientations() {
            out.push([distance * u[0], distance * u[1], distance * u[2]]);
        }
    }
    out
}

/// The accuracy-gate pair: a generic displacement inside the triclinic cell,
/// far from every coordinate plane, from the wrap edge and from `r = 0`.
const PAIR_DISPLACEMENT: [f64; 3] = [1.37, -0.83, 2.11];

/// Two atoms carrying the accuracy-gate displacement, plus a third that breaks
/// every remaining symmetry of the two-atom set.
fn accuracy_positions() -> Vec<[f64; 3]> {
    vec![
        [0.29, 0.41, -0.17],
        [
            0.29 - PAIR_DISPLACEMENT[0],
            0.41 - PAIR_DISPLACEMENT[1],
            -0.17 - PAIR_DISPLACEMENT[2],
        ],
        [2.13, -1.47, 3.02],
    ]
}

/// The EXACT base-point pair displacement `r_0 − r_1` of
/// [`accuracy_positions`] — equal to [`PAIR_DISPLACEMENT`] up to the rounding
/// of the subtraction, and used as the reference point so that the Jet and the
/// hand-written route are evaluated at literally the same number.
fn base_displacement() -> [f64; 3] {
    let p = accuracy_positions();
    [p[0][0] - p[1][0], p[0][1] - p[1][1], p[0][2] - p[1][2]]
}

/// Charges with `Σq ≠ 0`, so the uniform-background piece is exercised too
/// (it is invisible on a neutral cell).
const ACCURACY_CHARGES: [f64; 3] = [0.43, -0.27, -0.11];

/// Two independent strain directions, both with a non-zero trace, non-zero
/// shear and no symmetry: `ε⊗ε` and the mixed `(R, ε)` blocks would be
/// degenerate on a pure dilation.
const STRAIN_A: [[f64; 3]; 3] = [
    [0.021, 0.013, -0.007],
    [0.005, -0.017, 0.011],
    [0.009, -0.003, 0.015],
];
/// See [`STRAIN_A`].
const STRAIN_B: [[f64; 3]; 3] = [
    [-0.011, 0.008, 0.019],
    [0.014, 0.023, -0.006],
    [-0.004, 0.012, -0.009],
];
/// An ANTISYMMETRIC "strain" — an infinitesimal rigid rotation.
const ROTATION: [[f64; 3]; 3] = [
    [0.0, 0.017, -0.009],
    [-0.017, 0.0, 0.023],
    [0.009, -0.023, 0.0],
];
/// Two Cartesian directions, neither axis-parallel nor parallel to each other.
const CART_A: [f64; 3] = [0.71, -0.33, 0.62];
/// See [`CART_A`].
const CART_B: [f64; 3] = [-0.28, 0.83, 0.44];

// ---------------------------------------------------------------------------
// Error accounting (the first Jet slice/the generic q-vSZP value path/the generic overlap value path shape)
// ---------------------------------------------------------------------------

/// Worst SCALED error of a gate together with the range of scales it was
/// measured against.
struct GateStats {
    worst: f64,
    min_scale: f64,
    max_scale: f64,
    comparisons: usize,
}

impl GateStats {
    fn new() -> Self {
        Self {
            worst: 0.0,
            min_scale: f64::INFINITY,
            max_scale: 0.0,
            comparisons: 0,
        }
    }

    /// Record one comparison against an explicit `scale`. Panics on a
    /// non-finite value on either side and on a scale below
    /// [`NON_VACUITY_FLOOR`], so an all-zero fixture FAILS rather than passing.
    fn record_scaled(&mut self, actual: f64, reference: f64, scale: f64, what: &str) -> f64 {
        assert!(
            actual.is_finite() && reference.is_finite(),
            "{what}: non-finite ({actual:e} vs reference {reference:e})"
        );
        assert!(
            scale >= NON_VACUITY_FLOOR,
            "{what}: comparison scale {scale:e} is below the non-vacuity floor \
             {NON_VACUITY_FLOOR:e} - the fixture is numerically empty"
        );
        let error = (actual - reference).abs() / scale;
        self.worst = self.worst.max(error);
        self.min_scale = self.min_scale.min(scale);
        self.max_scale = self.max_scale.max(scale);
        self.comparisons += 1;
        error
    }

    fn finish(&self, gate: &str, tolerance: f64) {
        assert!(
            self.comparisons > 0,
            "{gate}: no comparisons were made at all"
        );
        assert!(
            self.worst <= tolerance,
            "{gate}: worst scaled error {:e} exceeds {tolerance:e} ({} comparisons, \
             scale in [{:e}, {:e}])",
            self.worst,
            self.comparisons,
            self.min_scale,
            self.max_scale
        );
        println!(
            "{gate}: worst scaled error {:e} (tol {tolerance:e}), {} comparisons, \
             scale in [{:e}, {:e}]",
            self.worst, self.comparisons, self.min_scale, self.max_scale
        );
    }
}

/// The multi-index with one unit per listed direction (repeats accumulate).
fn multi_index<const D: usize>(directions: &[usize]) -> [u8; D] {
    let mut out = [0u8; D];
    for &d in directions {
        out[d] += 1;
    }
    out
}

/// Richardson-arbitrated first derivative, panicking (never silently passing)
/// when the `[3.5, 4.5]` convergence-ratio window rejects the stencil.
fn arbitrate(what: &str, f: impl Fn(f64) -> f64, h: f64) -> (f64, f64) {
    let estimate = richardson_arbitrated(f, h).unwrap_or_else(|error| panic!("{what}: {error}"));
    (estimate.richardson, estimate.ratio)
}

/// Largest absolute entry of a nested `f64` array view, as a comparison scale.
fn max_abs(values: impl IntoIterator<Item = f64>) -> f64 {
    values.into_iter().fold(0.0_f64, |acc, v| acc.max(v.abs()))
}

// ---------------------------------------------------------------------------
// Generic helpers shared by the accuracy gates
// ---------------------------------------------------------------------------

/// Constant (derivative-free) lattice rows over a generic scalar.
fn lift_rows_const<T: Scalar>(rows: &[[f64; 3]; 3]) -> [[T; 3]; 3]
where
    f64: LhsOps<T>,
{
    std::array::from_fn(|k| std::array::from_fn(|axis| T::from_f64(rows[k][axis])))
}

/// The reciprocal rows of a `Scalar`-valued cell, through the generic
/// [`lattice::det`] / [`lattice::reciprocal`] chain.
fn reciprocal_of<T: Scalar>(rows: &[[T; 3]; 3]) -> [[T; 3]; 3]
where
    f64: LhsOps<T>,
{
    lattice::reciprocal(rows, lattice::det(rows))
}

/// `r_i − r_j` over a generic scalar.
fn displacement_of<T: Scalar>(ri: &[T; 3], rj: &[T; 3]) -> [T; 3]
where
    f64: LhsOps<T>,
{
    [ri[0] - rj[0], ri[1] - rj[1], ri[2] - rj[2]]
}

/// `0.5 * q_i * q_j` — an `f64 ∘ f64` product hoisted out of the generic
/// [`ewald_energy`] scope (design §1.2, the `LhsOps` rule), in the association
/// of `EwaldSummation::energy`'s `0.5 * charges[i] * charges[j] * value`.
#[inline(always)]
fn half_charge_product(qi: f64, qj: f64) -> f64 {
    0.5 * qi * qj
}

/// `E = ½ qᵀ Γ_per q` over a generic scalar, in the accumulation order of
/// `EwaldSummation::coulomb_matrix` followed by `EwaldSummation::energy`
/// (upper triangle mirrored, then the full double sum).
fn ewald_energy<T: Scalar>(ewald: &EwaldSummationT<T>, positions: &[[T; 3]], charges: &[f64]) -> T
where
    f64: LhsOps<T>,
{
    let nat = positions.len();
    let mut matrix = vec![vec![T::from_f64(0.0); nat]; nat];
    for i in 0..nat {
        for j in i..nat {
            let value = ewald.pair_potential(displacement_of(&positions[i], &positions[j]), i == j);
            matrix[i][j] = value;
            matrix[j][i] = value;
        }
    }
    let mut energy = T::from_f64(0.0);
    for (i, row) in matrix.iter().enumerate() {
        for (j, value) in row.iter().enumerate() {
            energy += half_charge_product(charges[i], charges[j]) * *value;
        }
    }
    energy
}

/// Seed the accuracy geometry with the given directions.
fn seed_accuracy<const D: usize, const ORDER: usize, const N: usize>(
    rows: [[f64; 3]; 3],
    dirs: &[Direction],
) -> seed::SeededPositions<Jet<D, ORDER, N>> {
    seed::seed::<D, ORDER, N>(&accuracy_positions(), Some(rows), dirs)
        .expect("the periodic and strain Jet seeds seed")
}

/// `Σ_αβ ε_αβ M_αβ` — the directional contraction a one-direction strain Jet
/// coefficient must equal.
fn contract_strain(strain: &[[f64; 3]; 3], m: &[[f64; 3]; 3]) -> f64 {
    let mut sum = 0.0;
    for a in 0..3 {
        for b in 0..3 {
            sum += strain[a][b] * m[a][b];
        }
    }
    sum
}

/// The matrix product `(εᴬεᴮ)_αν = Σ_β εᴬ_αβ εᴮ_βν` — the frame term of the
/// `ε⊗ε` gate (see the module header's frame section).
fn strain_product(a: &[[f64; 3]; 3], b: &[[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let mut out = [[0.0; 3]; 3];
    for alpha in 0..3 {
        for nu in 0..3 {
            for beta in 0..3 {
                out[alpha][nu] += a[alpha][beta] * b[beta][nu];
            }
        }
    }
    out
}

/// `(ε u)_α = Σ_β ε_αβ u_β` — the frame term of the mixed `(R, ε)` gate.
fn strain_times_vector(strain: &[[f64; 3]; 3], u: [f64; 3]) -> [f64; 3] {
    std::array::from_fn(|alpha| {
        strain[alpha][0] * u[0] + strain[alpha][1] * u[1] + strain[alpha][2] * u[2]
    })
}

/// The soft test kernel of the softmin gates: `γ(r) = 1/√(r² + a²)` with
/// `a = 1.3` — the Klopman–Ohno shape of the production `γ₂`, smooth
/// everywhere including `r = 0`, with closed-form derivatives.
const SOFTMIN_KERNEL_A2: f64 = 1.69;

fn softmin_kernel<T: Scalar>(r: T) -> T
where
    f64: LhsOps<T>,
{
    1.0 / (r * r + SOFTMIN_KERNEL_A2).sqrt()
}

fn softmin_kernel_d1(r: f64) -> f64 {
    -r / (r * r + SOFTMIN_KERNEL_A2).powf(1.5)
}

fn softmin_kernel_d2(r: f64) -> f64 {
    (2.0 * r * r - SOFTMIN_KERNEL_A2) / (r * r + SOFTMIN_KERNEL_A2).powf(2.5)
}

// ---------------------------------------------------------------------------
// Gate 1 — bit identity (design §1.2, §1.6(b))
// ---------------------------------------------------------------------------

#[test]
fn gate1_lattice_bodies_are_bit_identical_to_legacy() {
    let tau_sq = exchange_softmin_tau_sq();
    let mut compared = 0usize;
    let mut nontrivial = 0usize;
    for (name, rows) in grid_cells() {
        // Volume + reciprocal construction.
        let (legacy_volume, legacy_reciprocal) = lattice_legacy::volume_and_reciprocal(rows);
        let volume = lattice::det(&rows);
        let reciprocal = lattice::reciprocal(&rows, volume);
        assert_eq!(
            volume.to_bits(),
            legacy_volume.to_bits(),
            "{name}: det A differs from the pre-the periodic and strain Jet seeds body"
        );
        compared += 1;
        for k in 0..3 {
            for axis in 0..3 {
                assert_eq!(
                    reciprocal[k][axis].to_bits(),
                    legacy_reciprocal[k][axis].to_bits(),
                    "{name}: reciprocal[{k}][{axis}] differs from the pre-the periodic and strain Jet seeds body"
                );
                compared += 1;
                if reciprocal[k][axis].abs() > NON_VACUITY_FLOOR {
                    nontrivial += 1;
                }
            }
        }
        // cross / scaled / norm3 on the rows themselves.
        for (a, b) in [(0usize, 1usize), (1, 2), (2, 0)] {
            let c = lattice::cross(rows[a], rows[b]);
            let legacy_c = lattice_legacy::cross(rows[a], rows[b]);
            let s = lattice::scaled(c, 0.375);
            let legacy_s = lattice_legacy::scaled(legacy_c, 0.375);
            for axis in 0..3 {
                assert_eq!(c[axis].to_bits(), legacy_c[axis].to_bits(), "{name}: cross");
                assert_eq!(
                    s[axis].to_bits(),
                    legacy_s[axis].to_bits(),
                    "{name}: scaled"
                );
                compared += 2;
            }
            assert_eq!(
                lattice::norm3(c).to_bits(),
                lattice_legacy::norm3(legacy_c).to_bits(),
                "{name}: norm3"
            );
            assert_eq!(
                lattice::dot(rows[a], rows[b]).to_bits(),
                crate::molecule::dot(rows[a], rows[b]).to_bits(),
                "{name}: dot vs crate::molecule::dot"
            );
            compared += 2;
        }
        // Fractional transforms, translations and the softmin window.
        for n in [[0, 0, 0], [1, -2, 3], [-4, 5, -1]] {
            let t = lattice::translation_rows(&rows, n);
            let legacy_t = lattice_legacy::translation(&rows, n);
            for axis in 0..3 {
                assert_eq!(
                    t[axis].to_bits(),
                    legacy_t[axis].to_bits(),
                    "{name}: translation {n:?}"
                );
                compared += 1;
            }
        }
        for displacement in grid_displacements() {
            let f = lattice::fractional_from_cartesian_rows(&reciprocal, displacement);
            let legacy_f = lattice_legacy::fractional_from_cartesian(&reciprocal, displacement);
            let back = lattice::cartesian_from_fractional_rows(&rows, f);
            let legacy_back = lattice_legacy::cartesian_from_fractional(&rows, legacy_f);
            for axis in 0..3 {
                assert_eq!(
                    f[axis].to_bits(),
                    legacy_f[axis].to_bits(),
                    "{name}: fractional"
                );
                assert_eq!(
                    back[axis].to_bits(),
                    legacy_back[axis].to_bits(),
                    "{name}: cartesian_from_fractional"
                );
                compared += 2;
            }
            for half_width in [1_i64, 2] {
                let images = lattice::softmin_images_window(
                    &rows,
                    &reciprocal,
                    displacement,
                    tau_sq,
                    half_width,
                );
                let legacy_images = lattice_legacy::softmin_images_window(
                    &rows,
                    &reciprocal,
                    displacement,
                    tau_sq,
                    half_width,
                );
                assert_eq!(
                    images.is_none(),
                    legacy_images.is_none(),
                    "{name}: softmin window acceptance differs at half_width {half_width}"
                );
                let (Some(images), Some(legacy_images)) = (images, legacy_images) else {
                    continue;
                };
                assert_eq!(images.len(), legacy_images.len(), "{name}: retained count");
                for (image, legacy_image) in images.iter().zip(legacy_images.iter()) {
                    assert_eq!(
                        image.weight.to_bits(),
                        legacy_image.weight.to_bits(),
                        "{name}: softmin weight"
                    );
                    assert_eq!(
                        image.distance.to_bits(),
                        legacy_image.distance.to_bits(),
                        "{name}: softmin distance"
                    );
                    for axis in 0..3 {
                        assert_eq!(
                            image.displacement[axis].to_bits(),
                            legacy_image.displacement[axis].to_bits(),
                            "{name}: softmin displacement"
                        );
                    }
                    compared += 5;
                    if image.weight > 1.0e-6 {
                        nontrivial += 1;
                    }
                }
            }
        }
    }
    assert!(
        nontrivial > 100,
        "only {nontrivial} of {compared} lattice bit comparisons were non-trivial"
    );
    println!(
        "the periodic and strain Jet seeds gate1 lattice: {compared} bit comparisons, {nontrivial} non-trivial"
    );
}

#[test]
fn gate1_ewald_kernels_are_bit_identical_to_legacy() {
    let displacements = grid_displacements();
    let mut compared = 0usize;
    let mut nontrivial = 0usize;
    let mut points = 0usize;
    for (name, rows) in grid_cells() {
        let cell = lattice_of(rows);
        for alpha in [0.28_f64, 0.47] {
            let ewald =
                EwaldSummation::with_alpha(&cell, alpha, GRID_TOLERANCE).expect("grid ewald");
            let reference = ewald_legacy::Ewald::from_production(&ewald);
            for &point in &displacements {
                // The legacy fixed image list is complete for compact
                // pairs. Representatives outside it have a separate
                // lattice-translation regression.
                let fractional = cell.fractional_from_cartesian(point);
                let displacement = if fractional.iter().any(|value| value.abs() > 1.0) {
                    let translation = cell.cartesian_from_fractional(fractional.map(f64::round));
                    std::array::from_fn(|axis| point[axis] - translation[axis])
                } else {
                    point
                };
                for same_site in [false, true] {
                    points += 1;
                    let value = ewald.pair_potential(displacement, same_site);
                    let legacy_value = reference.pair_potential(displacement, same_site);
                    assert_eq!(
                        value.to_bits(),
                        legacy_value.to_bits(),
                        "{name} alpha={alpha}: pair_potential at {displacement:?} \
                         (same_site={same_site})"
                    );
                    compared += 1;
                    if value.abs() > NON_VACUITY_FLOOR {
                        nontrivial += 1;
                    }
                    let field = ewald.field_kernel(displacement, same_site);
                    let legacy_field = reference.field_kernel(displacement, same_site);
                    let gradient = ewald.field_gradient_kernel(displacement, same_site);
                    let legacy_gradient = reference.field_gradient_kernel(displacement, same_site);
                    let third = ewald.field_hessian_kernel(displacement, same_site);
                    let legacy_third = reference.field_hessian_kernel(displacement, same_site);
                    for a in 0..3 {
                        assert_eq!(
                            field[a].to_bits(),
                            legacy_field[a].to_bits(),
                            "{name} alpha={alpha}: field_kernel[{a}]"
                        );
                        compared += 1;
                        for b in 0..3 {
                            assert_eq!(
                                gradient[a][b].to_bits(),
                                legacy_gradient[a][b].to_bits(),
                                "{name} alpha={alpha}: field_gradient_kernel[{a}][{b}]"
                            );
                            compared += 1;
                            for c in 0..3 {
                                assert_eq!(
                                    third[a][b][c].to_bits(),
                                    legacy_third[a][b][c].to_bits(),
                                    "{name} alpha={alpha}: field_hessian_kernel[{a}][{b}][{c}]"
                                );
                                compared += 1;
                            }
                        }
                    }
                }
            }
        }
    }
    assert!(
        points >= 1000,
        "the bit grid has only {points} points; design §1.6(b) asks for >= 1000"
    );
    assert!(
        nontrivial > 500,
        "only {nontrivial} of {points} pair potentials were non-trivial"
    );
    println!(
        "the periodic and strain Jet seeds gate1 ewald: {points} grid points, {compared} bit comparisons, {nontrivial} non-trivial values"
    );
}

#[test]
fn gate1_lift_at_f64_reproduces_the_constructor() {
    let mut compared = 0usize;
    for (name, rows) in grid_cells() {
        let cell = lattice_of(rows);
        let ewald = EwaldSummation::with_alpha(&cell, 0.35, GRID_TOLERANCE).expect("ewald");
        let lifted = ewald.lift::<f64>(cell.vectors(), ReciprocalPhase::General);
        assert_eq!(lifted.real_images().len(), ewald.real_images().len());
        for (a, b) in lifted.real_images().iter().zip(ewald.real_images()) {
            assert_eq!(a.n, b.n, "{name}: image order changed under lift");
            for axis in 0..3 {
                assert_eq!(
                    a.translation[axis].to_bits(),
                    b.translation[axis].to_bits(),
                    "{name}: lifted translation {:?}",
                    a.n
                );
                compared += 1;
            }
        }
        assert_eq!(
            lifted.reciprocal_terms().len(),
            ewald.reciprocal_terms().len()
        );
        for (a, b) in lifted
            .reciprocal_terms()
            .iter()
            .zip(ewald.reciprocal_terms())
        {
            assert_eq!(a.m, b.m, "{name}: G order changed under lift");
            assert_eq!(
                a.coefficient.to_bits(),
                b.coefficient.to_bits(),
                "{name}: lifted A_G at {:?}",
                a.m
            );
            compared += 1;
            for axis in 0..3 {
                assert_eq!(a.g[axis].to_bits(), b.g[axis].to_bits(), "{name}: lifted G");
                compared += 1;
            }
        }
        assert_eq!(
            lifted.background().to_bits(),
            ewald.background().to_bits(),
            "{name}: lifted background"
        );
        assert_eq!(lifted.self_term().to_bits(), ewald.self_term().to_bits());
        compared += 2;
    }
    assert!(compared > 1000, "only {compared} lift comparisons");
    println!("the periodic and strain Jet seeds gate1 lift::<f64>: {compared} bit comparisons");
}

#[test]
fn gate1_finite_q_kernel_is_bit_identical_to_legacy() {
    let displacements: Vec<[f64; 3]> = grid_displacements().into_iter().step_by(2).collect();
    let mut compared = 0usize;
    let mut nontrivial = 0usize;
    let mut points = 0usize;
    for (name, rows) in [("triclinic", TRICLINIC), ("nacl-fcc", nacl_rows())] {
        let cell = lattice_of(rows);
        for q in [[0.3, 0.1, -0.2], [0.25, -0.4, 0.15], [0.5, 0.0, 0.0]] {
            for alpha in [0.3_f64, 0.45] {
                let kernel = EwaldQ::new(&cell, q, alpha, GRID_TOLERANCE).expect("EwaldQ");
                let reference = ewald_q_legacy::EwaldQ::from_production(kernel.kernel());
                for &displacement in &displacements {
                    for same_site in [false, true] {
                        points += 1;
                        let spread = crate::molecule::dot(displacement, displacement).sqrt();
                        let images = kernel
                            .images_for::<f64>(cell.vectors(), spread)
                            .expect("images");
                        let legacy_images = crate::periodic::lattice_translations_within(
                            &cell,
                            kernel.kernel().real_cutoff(),
                            spread,
                        )
                        .expect("legacy images");
                        let (re, im) =
                            kernel
                                .kernel()
                                .pair_potential(&images, displacement, same_site);
                        let (legacy_re, legacy_im) =
                            reference.pair_potential(&legacy_images, displacement, same_site);
                        assert_eq!(
                            re.to_bits(),
                            legacy_re.to_bits(),
                            "{name} q={q:?} alpha={alpha}: Re at {displacement:?}"
                        );
                        assert_eq!(
                            im.to_bits(),
                            legacy_im.to_bits(),
                            "{name} q={q:?} alpha={alpha}: Im at {displacement:?}"
                        );
                        compared += 2;
                        if re.abs() > NON_VACUITY_FLOOR {
                            nontrivial += 1;
                        }
                        if im.abs() > NON_VACUITY_FLOOR {
                            nontrivial += 1;
                        }
                    }
                }
            }
        }
    }
    assert!(points >= 200, "only {points} finite-q grid points");
    assert!(
        nontrivial > 150,
        "only {nontrivial} of {} finite-q comparisons were non-trivial",
        compared
    );
    println!(
        "the periodic and strain Jet seeds gate1 ewald_q: {points} grid points, {compared} bit comparisons, {nontrivial} non-trivial"
    );
}

// ---------------------------------------------------------------------------
// Gate 2 — orders 1–3 vs the hand-written kernels (design §1.6(c))
// ---------------------------------------------------------------------------

/// Three Cartesian axis directions on atom 0 only, so the seeded displacement
/// `r_0 − r_1` moves exactly as the Jet variable does.
fn cartesian_axis_directions(atoms: usize, atom: usize) -> Vec<Direction> {
    (0..3)
        .map(|axis| {
            let mut pattern = vec![[0.0; 3]; atoms];
            pattern[atom][axis] = 1.0;
            Direction::Cartesian(pattern)
        })
        .collect()
}

#[test]
fn gate2_cartesian_orders_one_to_three_match_the_hand_written_kernels() {
    let mut stats = GateStats::new();
    for (name, rows) in [("triclinic", TRICLINIC), ("nacl-fcc", nacl_rows())] {
        let cell = lattice_of(rows);
        let ewald = EwaldSummation::with_alpha(&cell, 0.35, TIGHT_TOLERANCE).expect("ewald");
        let dirs = cartesian_axis_directions(3, 0);
        let seeded = seed_accuracy::<3, 4, 35>(rows, &dirs);
        let rows_jet = seeded.lattice.expect("seeded lattice");
        let lifted = ewald.lift::<Jet3x4>(&rows_jet, ReciprocalPhase::General);
        let displacement = displacement_of(&seeded.positions[0], &seeded.positions[1]);
        let jet = lifted.pair_potential(displacement, false);

        let base = base_displacement();
        let field = ewald.field_kernel(base, false);
        let gradient = ewald.field_gradient_kernel(base, false);
        let third = ewald.field_hessian_kernel(base, false);

        let field_scale = max_abs(field).max(NON_VACUITY_FLOOR);
        let gradient_scale = max_abs(gradient.iter().flatten().copied());
        let third_scale = max_abs(third.iter().flatten().flatten().copied());
        for a in 0..3 {
            stats.record_scaled(
                jet.derivative(&multi_index::<3>(&[a])).expect("order 1"),
                field[a],
                field_scale,
                &format!("{name} field[{a}]"),
            );
            for b in 0..3 {
                stats.record_scaled(
                    jet.derivative(&multi_index::<3>(&[a, b])).expect("order 2"),
                    gradient[a][b],
                    gradient_scale,
                    &format!("{name} field_gradient[{a}][{b}]"),
                );
                for c in 0..3 {
                    stats.record_scaled(
                        jet.derivative(&multi_index::<3>(&[a, b, c]))
                            .expect("order 3"),
                        third[a][b][c],
                        third_scale,
                        &format!("{name} field_hessian[{a}][{b}][{c}]"),
                    );
                }
            }
        }
    }
    stats.finish(
        "the periodic and strain Jet seeds gate2 Cartesian orders 1-3",
        1.0e-12,
    );
}

#[test]
fn gate2_strain_first_derivatives_match_the_hand_written_routes() {
    let mut stats = GateStats::new();
    for (name, rows) in [("triclinic", TRICLINIC), ("nacl-fcc", nacl_rows())] {
        let cell = lattice_of(rows);
        let ewald = EwaldSummation::with_alpha(&cell, 0.35, TIGHT_TOLERANCE).expect("ewald");
        for (strain_name, strain) in [("A", STRAIN_A), ("B", STRAIN_B)] {
            let dirs = [Direction::Strain(strain), Direction::Strain(strain)];
            let seeded = seed_accuracy::<2, 4, 15>(rows, &dirs);
            let rows_jet = seeded.lattice.expect("seeded lattice");
            // Pure-strain seed: the reciprocal phase is exactly invariant.
            let lifted = ewald.lift::<Jet2x4>(&rows_jet, ReciprocalPhase::StrainInvariant);
            let displacement = displacement_of(&seeded.positions[0], &seeded.positions[1]);

            let base = base_displacement();
            // Γ_per strain derivative.
            let jet = lifted.pair_potential(displacement, false);
            let analytic = ewald.pair_potential_strain(base, false);
            let reference = contract_strain(&strain, &analytic);
            let scale = max_abs(analytic.iter().flatten().copied()).max(reference.abs());
            stats.record_scaled(
                jet.derivative(&multi_index::<2>(&[0])).expect("order 1"),
                reference,
                scale,
                &format!("{name}/{strain_name} pair_potential_strain"),
            );

            // field_kernel strain derivative (the mixed ∂²Γ/∂r∂ε route).
            let field_jet = lifted.field_kernel(displacement, false);
            let field_strain = ewald.field_kernel_strain(base, false);
            let field_scale = max_abs(field_strain.iter().flatten().flatten().copied());
            for gamma in 0..3 {
                let reference = contract_strain(&strain, &field_strain[gamma]);
                stats.record_scaled(
                    field_jet[gamma]
                        .derivative(&multi_index::<2>(&[0]))
                        .expect("order 1"),
                    reference,
                    field_scale,
                    &format!("{name}/{strain_name} field_kernel_strain[{gamma}]"),
                );
            }

            // field_gradient_kernel strain derivative.
            let hessian_jet = lifted.field_gradient_kernel(displacement, false);
            let hessian_strain = ewald.field_gradient_kernel_strain(base, false);
            let hessian_scale =
                max_abs(hessian_strain.iter().flatten().flatten().flatten().copied());
            for row in 0..3 {
                for col in 0..3 {
                    let reference = contract_strain(&strain, &hessian_strain[row][col]);
                    stats.record_scaled(
                        hessian_jet[row][col]
                            .derivative(&multi_index::<2>(&[0]))
                            .expect("order 1"),
                        reference,
                        hessian_scale,
                        &format!("{name}/{strain_name} field_gradient_kernel_strain[{row}][{col}]"),
                    );
                }
            }
        }
    }
    stats.finish(
        "the periodic and strain Jet seeds gate2 strain order 1",
        1.0e-12,
    );
}

#[test]
fn gate2_softmin_second_derivative_matches_the_hand_written_route() {
    let tau_sq = exchange_softmin_tau_sq();
    let mut stats = GateStats::new();
    for (name, rows) in [("triclinic", TRICLINIC), ("nacl-fcc", nacl_rows())] {
        let cell = lattice_of(rows);
        for home in [PAIR_DISPLACEMENT, [3.1, -2.4, 1.05], [0.62, 1.83, -2.71]] {
            let dirs = cartesian_axis_directions(2, 0);
            let seeded =
                seed::seed::<3, 2, 10>(&[home, [0.0; 3]], Some(rows), &dirs).expect("softmin seed");
            let rows_jet = seeded.lattice.expect("seeded lattice");
            let reciprocal_jet = reciprocal_of(&rows_jet);
            let home_jet = seeded.positions[0];
            let value: Jet3x2 = softmin_pair_kernel_value(
                Some((&rows_jet, &reciprocal_jet)),
                home_jet,
                tau_sq,
                softmin_kernel::<Jet3x2>,
            )
            .expect("softmin value jet");

            // Value against the production evaluator, bit for bit.
            let production = softmin_pair_kernel(
                Some(&cell),
                home,
                tau_sq,
                softmin_kernel::<f64>,
                softmin_kernel_d1,
                false,
            )
            .expect("production softmin");
            let f64_value: f64 = softmin_pair_kernel_value(
                Some((cell.vectors(), cell.reciprocal())),
                home,
                tau_sq,
                softmin_kernel::<f64>,
            )
            .expect("softmin value f64");
            assert_eq!(
                f64_value.to_bits(),
                production.value.to_bits(),
                "{name}: the softmin value twin is not bit-identical to production"
            );

            let analytic = softmin_pair_kernel_second_derivative(
                Some(&cell),
                home,
                tau_sq,
                softmin_kernel::<f64>,
                softmin_kernel_d1,
                softmin_kernel_d2,
            )
            .expect("softmin second derivative");
            let scale = max_abs(analytic.iter().flatten().copied());
            let jet_hessian = value.hessian();
            for a in 0..3 {
                for b in 0..3 {
                    stats.record_scaled(
                        jet_hessian[a][b],
                        analytic[a][b],
                        scale,
                        &format!("{name} softmin d2[{a}][{b}] at {home:?}"),
                    );
                }
            }
        }
    }
    stats.finish(
        "the periodic and strain Jet seeds gate2 softmin second derivative",
        1.0e-12,
    );
}

#[test]
fn gate2_energy_strain_derivative_matches_the_production_stress() {
    let mut stats = GateStats::new();
    for (name, rows) in [("triclinic", TRICLINIC), ("nacl-fcc", nacl_rows())] {
        let cell = lattice_of(rows);
        let ewald = EwaldSummation::with_alpha(&cell, 0.35, TIGHT_TOLERANCE).expect("ewald");
        let positions = accuracy_positions();
        let volume = cell.volume();
        let sigma = ewald.stress(&positions, &ACCURACY_CHARGES, volume);
        let scale = max_abs(sigma.iter().flatten().copied()) * volume;
        for (strain_name, strain) in [("A", STRAIN_A), ("B", STRAIN_B)] {
            let dirs = [Direction::Strain(strain), Direction::Strain(strain)];
            let seeded = seed_accuracy::<2, 4, 15>(rows, &dirs);
            let rows_jet = seeded.lattice.expect("seeded lattice");
            let lifted = ewald.lift::<Jet2x4>(&rows_jet, ReciprocalPhase::StrainInvariant);
            let energy = ewald_energy(&lifted, &seeded.positions, &ACCURACY_CHARGES);
            let reference = contract_strain(&strain, &sigma) * volume;
            stats.record_scaled(
                energy.derivative(&multi_index::<2>(&[0])).expect("order 1"),
                reference,
                scale,
                &format!("{name}/{strain_name} dE/dt vs V·tr(εσ)"),
            );
            // Non-vacuity of the ENERGY itself, not just of the stress.
            assert!(
                energy.value().abs() > NON_VACUITY_FLOOR,
                "{name}: the fixture's Ewald energy vanished"
            );
        }
    }
    stats.finish(
        "the periodic and strain Jet seeds gate2 stress vs Jet strain derivative",
        1.0e-12,
    );
}

#[test]
fn gate10_analytic_lattice_strain_derivatives() {
    let mut stats = GateStats::new();
    for (name, rows) in grid_cells() {
        let cell = lattice_of(rows);
        for (strain_name, strain) in [("A", STRAIN_A), ("B", STRAIN_B)] {
            let dirs = [Direction::Strain(strain)];
            let seeded = seed::seed::<1, 4, 5>(&accuracy_positions(), Some(rows), &dirs)
                .expect("strain seed");
            let rows_jet = seeded.lattice.expect("seeded lattice");
            let volume = lattice::det(&rows_jet);
            let reciprocal = lattice::reciprocal(&rows_jet, volume);

            // ∂V/∂t = V·tr(ε) (design §1.4(e): V(ε) = V⁰ det(1+ε)).
            let trace = strain[0][0] + strain[1][1] + strain[2][2];
            stats.record_scaled(
                volume.derivative(&[1]).expect("dV"),
                cell.volume() * trace,
                cell.volume() * trace.abs(),
                &format!("{name}/{strain_name} dV/dt"),
            );
            // ∂b_i/∂t = −εᵀ b_i.
            let base_reciprocal = *cell.reciprocal();
            let scale = max_abs(base_reciprocal.iter().flatten().copied()) * 0.02;
            for k in 0..3 {
                for a in 0..3 {
                    let mut expected = 0.0;
                    for g in 0..3 {
                        expected -= strain[g][a] * base_reciprocal[k][g];
                    }
                    stats.record_scaled(
                        reciprocal[k][a].derivative(&[1]).expect("db"),
                        expected,
                        scale,
                        &format!("{name}/{strain_name} db[{k}][{a}]/dt"),
                    );
                }
            }
            // The strained rows themselves must equal `Lattice::apply_strain`
            // at any finite t (the seed is exactly linear).
            let t = 0.37;
            let scaled_strain = strain.map(|row| row.map(|v| t * v));
            let strained = cell.apply_strain(&scaled_strain).expect("apply_strain");
            for k in 0..3 {
                for a in 0..3 {
                    let jet = rows_jet[k][a];
                    let value = jet.value() + t * jet.derivative(&[1]).expect("dA");
                    stats.record_scaled(
                        value,
                        strained.vectors()[k][a],
                        max_abs(rows.iter().flatten().copied()),
                        &format!("{name}/{strain_name} A(tε)[{k}][{a}]"),
                    );
                }
            }
        }
    }
    stats.finish(
        "the periodic and strain Jet seeds gate10 analytic lattice strain derivatives",
        1.0e-13,
    );
}

// ---------------------------------------------------------------------------
// Gate 3 — orders 3–4 vs Richardson-arbitrated central differences (§1.6(d))
// ---------------------------------------------------------------------------

#[test]
fn gate3_cartesian_orders_three_and_four_match_richardson() {
    let cell = lattice_of(TRICLINIC);
    let ewald = EwaldSummation::with_alpha(&cell, 0.35, TIGHT_TOLERANCE).expect("ewald");
    let dirs = cartesian_axis_directions(3, 0);
    let seeded = seed_accuracy::<3, 4, 35>(TRICLINIC, &dirs);
    let rows_jet = seeded.lattice.expect("seeded lattice");
    let lifted = ewald.lift::<Jet3x4>(&rows_jet, ReciprocalPhase::General);
    let jet = lifted.pair_potential(
        displacement_of(&seeded.positions[0], &seeded.positions[1]),
        false,
    );

    let base = base_displacement();
    let step_of =
        |v: [f64; 3], t: f64| [base[0] + t * v[0], base[1] + t * v[1], base[2] + t * v[2]];
    let mut third = GateStats::new();
    let mut fourth = GateStats::new();
    let mut ratio_min = f64::INFINITY;
    let mut ratio_max = 0.0_f64;
    for (v_name, v) in [("A", CART_A), ("B", CART_B)] {
        let gradient_scale = max_abs(
            ewald
                .field_gradient_kernel(base, false)
                .iter()
                .flatten()
                .copied(),
        );
        let third_scale = max_abs(
            ewald
                .field_hessian_kernel(base, false)
                .iter()
                .flatten()
                .flatten()
                .copied(),
        );
        for a in 0..3 {
            for b in 0..3 {
                // Order 3: FD of the analytic SECOND derivative along v.
                let (reference, ratio) = arbitrate(
                    &format!("d3 {v_name}[{a}][{b}]"),
                    |t| ewald.field_gradient_kernel(step_of(v, t), false)[a][b],
                    2.0e-3,
                );
                ratio_min = ratio_min.min(ratio);
                ratio_max = ratio_max.max(ratio);
                let mut jet_value = 0.0;
                for l in 0..3 {
                    jet_value += v[l] * jet.derivative(&multi_index::<3>(&[a, b, l])).unwrap();
                }
                third.record_scaled(
                    jet_value,
                    reference,
                    gradient_scale,
                    &format!("d3 {v_name}[{a}][{b}]"),
                );
                for c in 0..3 {
                    // Order 4: FD of the analytic THIRD derivative along v —
                    // ∇⁴Γ_per has no hand-written reference anywhere.
                    let (reference, ratio) = arbitrate(
                        &format!("d4 {v_name}[{a}][{b}][{c}]"),
                        |t| ewald.field_hessian_kernel(step_of(v, t), false)[a][b][c],
                        4.0e-3,
                    );
                    ratio_min = ratio_min.min(ratio);
                    ratio_max = ratio_max.max(ratio);
                    let mut jet_value = 0.0;
                    for l in 0..3 {
                        jet_value +=
                            v[l] * jet.derivative(&multi_index::<3>(&[a, b, c, l])).unwrap();
                    }
                    fourth.record_scaled(
                        jet_value,
                        reference,
                        third_scale,
                        &format!("d4 {v_name}[{a}][{b}][{c}]"),
                    );
                }
            }
        }
    }
    third.finish(
        "the periodic and strain Jet seeds gate3 order 3 vs Richardson",
        1.0e-7,
    );
    fourth.finish(
        "the periodic and strain Jet seeds gate3 order 4 (nabla^4) vs Richardson",
        1.0e-5,
    );
    println!(
        "the periodic and strain Jet seeds gate3 Richardson ratios in [{ratio_min}, {ratio_max}]"
    );
}

#[test]
fn gate3_second_strain_derivative_matches_richardson() {
    let rows = TRICLINIC;
    let cell = lattice_of(rows);
    let ewald = EwaldSummation::with_alpha(&cell, 0.35, TIGHT_TOLERANCE).expect("ewald");
    let dirs = [Direction::Strain(STRAIN_A), Direction::Strain(STRAIN_B)];
    let seeded = seed_accuracy::<2, 4, 15>(rows, &dirs);
    let rows_jet = seeded.lattice.expect("seeded lattice");
    let lifted = ewald.lift::<Jet2x4>(&rows_jet, ReciprocalPhase::StrainInvariant);
    let jet = lifted.pair_potential(
        displacement_of(&seeded.positions[0], &seeded.positions[1]),
        false,
    );

    // Richardson of the analytic FIRST strain derivative along STRAIN_B, at a
    // FIXED image / G set: the strained evaluator is `lift::<f64>` of the same
    // base object, so the sets cannot change under the stencil.
    let base = base_displacement();
    let strained_first = |t: f64| -> f64 {
        let scaled = STRAIN_B.map(|row| row.map(|v| t * v));
        let mut strained_rows = [[0.0; 3]; 3];
        for (k, row) in rows.iter().enumerate() {
            for a in 0..3 {
                strained_rows[k][a] =
                    row[a] + scaled[a][0] * row[0] + scaled[a][1] * row[1] + scaled[a][2] * row[2];
            }
        }
        let mut strained_displacement = [0.0; 3];
        for a in 0..3 {
            strained_displacement[a] =
                base[a] + scaled[a][0] * base[0] + scaled[a][1] * base[1] + scaled[a][2] * base[2];
        }
        let strained = ewald.lift::<f64>(&strained_rows, ReciprocalPhase::General);
        contract_strain(
            &STRAIN_A,
            &strained.pair_potential_strain(strained_displacement, false),
        )
    };
    let (reference, ratio) = arbitrate("d2/de_A de_B", strained_first, 4.0e-3);
    let analytic = ewald.pair_potential_strain(base, false);
    let scale = max_abs(analytic.iter().flatten().copied());
    let jet_value = jet.derivative(&multi_index::<2>(&[0, 1])).expect("mixed");
    // The affine-frame correction of the module header: the finite difference
    // composes two MULTIPLICATIVE strains, the linear Jet seed does not.
    let frame = contract_strain(&strain_product(&STRAIN_A, &STRAIN_B), &analytic);
    let err = (jet_value + frame - reference).abs() / scale;
    assert!(
        err <= 1.0e-7,
        "the periodic and strain Jet seeds gate3 epsilon-epsilon: Jet {jet_value:e} + frame {frame:e} vs Richardson \
         {reference:e} (scaled error {err:e}, ratio {ratio})"
    );
    assert!(
        jet_value.abs() >= NON_VACUITY_FLOOR,
        "the epsilon-epsilon second derivative vanished ({jet_value:e}) - vacuous gate"
    );
    assert!(
        frame.abs() >= NON_VACUITY_FLOOR,
        "the affine-frame term vanished ({frame:e}); this gate would then not be \
         distinguishing the two frames at all"
    );
    println!(
        "the periodic and strain Jet seeds gate3 epsilon-epsilon: scaled error {err:e} (tol 1e-7), ratio {ratio}, \
         Jet {jet_value:e}, frame term {frame:e}"
    );
}

// ---------------------------------------------------------------------------
// Gate 4 — α invariance of the energy AND of its Jet derivatives
// ---------------------------------------------------------------------------

#[test]
fn gate4_alpha_invariance_of_the_energy_and_its_derivatives() {
    let mut stats = GateStats::new();
    for (name, rows) in [("triclinic", TRICLINIC), ("nacl-fcc", nacl_rows())] {
        let cell = lattice_of(rows);
        // A mixed (Cartesian, strain) seed: the α invariance must hold for the
        // strain response, the Cartesian response AND their mixed blocks.
        let mut cartesian = vec![[0.0; 3]; 3];
        cartesian[0] = CART_A;
        let dirs = [Direction::Cartesian(cartesian), Direction::Strain(STRAIN_A)];
        let seeded = seed_accuracy::<2, 4, 15>(rows, &dirs);
        let rows_jet = seeded.lattice.expect("seeded lattice");

        let energy_at = |alpha: f64| -> Jet2x4 {
            let ewald = EwaldSummation::with_alpha(&cell, alpha, TIGHT_TOLERANCE).expect("ewald");
            // MIXED seed ⇒ ReciprocalPhase::General is mandatory (design §1.4(e)).
            let lifted = ewald.lift::<Jet2x4>(&rows_jet, ReciprocalPhase::General);
            ewald_energy(&lifted, &seeded.positions, &ACCURACY_CHARGES)
        };
        let reference = energy_at(0.30);
        let probe = energy_at(0.52);
        let scale = max_abs(reference.taylor_coefficients().iter().copied());
        for alpha_index in Jet2x4::MULTI_INDEX.iter() {
            let a = reference.derivative(alpha_index).expect("coefficient");
            let b = probe.derivative(alpha_index).expect("coefficient");
            stats.record_scaled(
                b,
                a,
                scale,
                &format!("{name} alpha invariance {alpha_index:?}"),
            );
        }
        assert!(
            reference.derivative(&[1, 1]).expect("mixed").abs() > NON_VACUITY_FLOOR,
            "{name}: the mixed (R, eps) energy derivative vanished - vacuous gate"
        );
    }
    stats.finish(
        "the periodic and strain Jet seeds gate4 alpha invariance (energy + derivatives)",
        1.0e-9,
    );
}

#[test]
fn gate4_alpha_invariance_of_the_finite_q_kernel_real_and_imaginary() {
    let rows = nacl_rows();
    let cell = lattice_of(rows);
    let q = [0.3, 0.1, -0.2];
    let mut cartesian = vec![[0.0; 3]; 3];
    cartesian[0] = CART_A;
    let dirs = [Direction::Cartesian(cartesian), Direction::Strain(STRAIN_A)];
    let seeded = seed_accuracy::<2, 4, 15>(rows, &dirs);
    let rows_jet = seeded.lattice.expect("seeded lattice");
    let displacement = displacement_of(&seeded.positions[0], &seeded.positions[1]);
    let spread = crate::molecule::dot(base_displacement(), base_displacement()).sqrt();

    let kernel_at = |alpha: f64| -> (Jet2x4, Jet2x4) {
        let builder = EwaldQ::new(&cell, q, alpha, TIGHT_TOLERANCE).expect("EwaldQ");
        let images = builder.images_for(&rows_jet, spread).expect("images");
        let lifted = builder.lift::<Jet2x4>(&rows_jet, ReciprocalPhase::General);
        lifted.pair_potential(&images, displacement, false)
    };
    let (re_ref, im_ref) = kernel_at(0.30);
    let (re_probe, im_probe) = kernel_at(0.50);
    let scale = max_abs(
        re_ref
            .taylor_coefficients()
            .iter()
            .chain(im_ref.taylor_coefficients().iter())
            .copied(),
    );
    let mut stats = GateStats::new();
    for alpha_index in Jet2x4::MULTI_INDEX.iter() {
        stats.record_scaled(
            re_probe.derivative(alpha_index).unwrap(),
            re_ref.derivative(alpha_index).unwrap(),
            scale,
            &format!("EwaldQ Re {alpha_index:?}"),
        );
        stats.record_scaled(
            im_probe.derivative(alpha_index).unwrap(),
            im_ref.derivative(alpha_index).unwrap(),
            scale,
            &format!("EwaldQ Im {alpha_index:?}"),
        );
    }
    // The imaginary part is the half a conjugated phase convention hides in
    // (the earlier plan lesson, independently confirmed by the reference PM3 code):
    // it must be non-vacuous at every order this gate compares.
    assert!(
        im_ref.value().abs() > NON_VACUITY_FLOOR,
        "the finite-q imaginary part vanished at order 0 ({:e})",
        im_ref.value()
    );
    assert!(
        im_ref.derivative(&[1, 1]).unwrap().abs() > NON_VACUITY_FLOOR,
        "the finite-q imaginary mixed (R, eps) derivative vanished - vacuous gate"
    );
    stats.finish(
        "the periodic and strain Jet seeds gate4 EwaldQ alpha invariance (Re and Im)",
        1.0e-9,
    );
}

// ---------------------------------------------------------------------------
// Gate 5 — strain identities
// ---------------------------------------------------------------------------

#[test]
fn gate5_mixed_second_derivative_matches_two_one_sided_routes() {
    let rows = TRICLINIC;
    let cell = lattice_of(rows);
    let ewald = EwaldSummation::with_alpha(&cell, 0.35, TIGHT_TOLERANCE).expect("ewald");
    let mut cartesian = vec![[0.0; 3]; 3];
    cartesian[0] = CART_A;
    let dirs = [Direction::Cartesian(cartesian), Direction::Strain(STRAIN_A)];
    let seeded = seed_accuracy::<2, 4, 15>(rows, &dirs);
    let rows_jet = seeded.lattice.expect("seeded lattice");
    let lifted = ewald.lift::<Jet2x4>(&rows_jet, ReciprocalPhase::General);
    let jet = lifted.pair_potential(
        displacement_of(&seeded.positions[0], &seeded.positions[1]),
        false,
    );
    let mixed = jet.derivative(&[1, 1]).expect("mixed (R, eps)");

    let base = base_displacement();
    // Route A: the hand-written analytic mixed derivative.
    let field_strain = ewald.field_kernel_strain(base, false);
    let mut route_a = 0.0;
    for gamma in 0..3 {
        route_a += CART_A[gamma] * contract_strain(&STRAIN_A, &field_strain[gamma]);
    }
    // Route B: Richardson of the analytic STRAIN derivative along the
    // Cartesian direction (the other one-sided order).
    let (route_b, ratio) = arbitrate(
        "mixed route B",
        |t| {
            let moved = [
                base[0] + t * CART_A[0],
                base[1] + t * CART_A[1],
                base[2] + t * CART_A[2],
            ];
            contract_strain(&STRAIN_A, &ewald.pair_potential_strain(moved, false))
        },
        2.0e-3,
    );
    let scale = max_abs(field_strain.iter().flatten().flatten().copied());
    assert!(
        mixed.abs() >= NON_VACUITY_FLOOR,
        "the mixed (R, eps) derivative vanished ({mixed:e}) - vacuous gate"
    );
    // Route A is a FIRST derivative (`∂field_γ/∂ε`), hence frame-independent:
    // it checks the Jet itself. Route B composes a MULTIPLICATIVE strain with
    // a Cartesian step and therefore carries the affine-frame term of
    // the module header's frame section.
    let field = ewald.field_kernel(base, false);
    let strained_u = strain_times_vector(&STRAIN_A, CART_A);
    let frame: f64 = (0..3).map(|a| field[a] * strained_u[a]).sum();
    let err_a = (mixed - route_a).abs() / scale;
    let err_b = (mixed + frame - route_b).abs() / scale;
    assert!(
        err_a <= 1.0e-12,
        "the periodic and strain Jet seeds gate5 mixed vs field_kernel_strain: {mixed:e} vs {route_a:e} (err {err_a:e})"
    );
    assert!(
        frame.abs() >= NON_VACUITY_FLOOR,
        "the affine-frame term vanished ({frame:e}); this gate would then not be \
         distinguishing the two frames at all"
    );
    assert!(
        err_b <= 1.0e-7,
        "the periodic and strain Jet seeds gate5 mixed vs Richardson of pair_potential_strain: {mixed:e} + frame \
         {frame:e} vs {route_b:e} (err {err_b:e}, ratio {ratio})"
    );
    println!(
        "the periodic and strain Jet seeds gate5 mixed (R,eps): analytic err {err_a:e}, Richardson err {err_b:e} \
         (ratio {ratio}, frame term {frame:e})"
    );
}

#[test]
fn gate5_rigid_rotation_leaves_the_energy_unchanged() {
    for (name, rows) in [("triclinic", TRICLINIC), ("nacl-fcc", nacl_rows())] {
        let cell = lattice_of(rows);
        let ewald = EwaldSummation::with_alpha(&cell, 0.35, TIGHT_TOLERANCE).expect("ewald");
        // A LINEAR seed reproduces `exp(tW)` only to first order, so this gate
        // asserts the first-order response — which is exactly the statement
        // that the virial is symmetric (a symmetric tensor contracted with an
        // antisymmetric one is zero).
        let response = |strain: [[f64; 3]; 3]| -> f64 {
            let dirs = [Direction::Strain(strain), Direction::Strain(strain)];
            let seeded = seed_accuracy::<2, 4, 15>(rows, &dirs);
            let rows_jet = seeded.lattice.expect("seeded lattice");
            let lifted = ewald.lift::<Jet2x4>(&rows_jet, ReciprocalPhase::General);
            ewald_energy(&lifted, &seeded.positions, &ACCURACY_CHARGES)
                .derivative(&multi_index::<2>(&[0]))
                .expect("order 1")
        };
        let symmetric = response(STRAIN_A);
        let rotation = response(ROTATION);
        assert!(
            symmetric.abs() > NON_VACUITY_FLOOR,
            "{name}: the symmetric strain response vanished ({symmetric:e}) - the \
             rotation gate would be vacuous"
        );
        let relative = rotation.abs() / symmetric.abs();
        assert!(
            relative <= 1.0e-12,
            "{name}: an antisymmetric strain moved the energy by {rotation:e} \
             ({relative:e} of the symmetric response {symmetric:e})"
        );
        println!(
            "the periodic and strain Jet seeds gate5 rotation {name}: {relative:e} of the symmetric response"
        );
    }
}

// ---------------------------------------------------------------------------
// Gate 6 — mixed subsets vs the nested-Dual cross engine (design §1.6(a))
// ---------------------------------------------------------------------------

/// Four seed directions: two Cartesian (on different atoms, so every subset
/// mixes them) and two strain, so the 16 subsets cover pure-R, pure-ε and
/// every mixed block.
fn cross_directions() -> Vec<Direction> {
    let mut a = vec![[0.0; 3]; 3];
    a[0] = CART_A;
    let mut b = vec![[0.0; 3]; 3];
    b[1] = CART_B;
    vec![
        Direction::Cartesian(a),
        Direction::Cartesian(b),
        Direction::Strain(STRAIN_A),
        Direction::Strain(STRAIN_B),
    ]
}

#[test]
fn gate6_mixed_subsets_match_nested_dual() {
    let rows = TRICLINIC;
    let cell = lattice_of(rows);
    let ewald = EwaldSummation::with_alpha(&cell, 0.35, TIGHT_TOLERANCE).expect("ewald");
    let dirs = cross_directions();
    let positions = accuracy_positions();
    let tangents: Vec<seed::Tangent> = dirs
        .iter()
        .map(|dir| dir.tangent(&positions, Some(&rows)).expect("tangent"))
        .collect();

    let seeded = seed_accuracy::<4, 4, 70>(rows, &dirs);
    let jet_rows = seeded.lattice.expect("seeded lattice");
    let jet_lifted = ewald.lift::<Jet4x4>(&jet_rows, ReciprocalPhase::General);
    let jet = jet_lifted.pair_potential(
        displacement_of(&seeded.positions[0], &seeded.positions[1]),
        false,
    );

    // The same seed, built independently for the nested dual engine: nesting
    // level `d` carries the tangent of direction `d`, matching `Jet::seeded`.
    let dual_of = |base: f64, tangent: [f64; 4]| -> Dual4 {
        let mut x = <Dual4 as Scalar>::from_f64(base);
        for (level, &t) in tangent.iter().enumerate() {
            x += Dual4::seed(0.0, level) * t;
        }
        x
    };
    let dual_positions: Vec<[Dual4; 3]> = (0..positions.len())
        .map(|i| {
            std::array::from_fn(|axis| {
                let t: [f64; 4] = std::array::from_fn(|d| tangents[d].positions[i][axis]);
                dual_of(positions[i][axis], t)
            })
        })
        .collect();
    let dual_rows: [[Dual4; 3]; 3] = std::array::from_fn(|k| {
        std::array::from_fn(|axis| {
            let t: [f64; 4] = std::array::from_fn(|d| tangents[d].lattice[k][axis]);
            dual_of(rows[k][axis], t)
        })
    });
    let dual_lifted = ewald.lift::<Dual4>(&dual_rows, ReciprocalPhase::General);
    let dual = dual_lifted.pair_potential(
        displacement_of(&dual_positions[0], &dual_positions[1]),
        false,
    );

    let mut stats = GateStats::new();
    let scale = (0..16u32).fold(0.0_f64, |acc, mask| acc.max(dual.component(mask).abs()));
    for mask in 0..16u32 {
        let directions: Vec<usize> = (0..4).filter(|d| mask >> d & 1 == 1).collect();
        stats.record_scaled(
            jet.derivative(&multi_index::<4>(&directions)).unwrap(),
            dual.component(mask),
            scale,
            &format!("subset {mask:04b}"),
        );
    }
    assert!(
        dual.component(0b1111).abs() >= NON_VACUITY_FLOOR,
        "the (1,1,1,1) mixed derivative vanished ({:e}) - the fixture is symmetric",
        dual.component(0b1111)
    );
    stats.finish(
        "the periodic and strain Jet seeds gate6 Jet vs nested Dual",
        1.0e-13,
    );
    println!(
        "the periodic and strain Jet seeds gate6 largest (1,1,1,1) component = {:e}",
        dual.component(0b1111)
    );
}

// ---------------------------------------------------------------------------
// Gate 7 — the `G·r` phase rule (design §1.4(e), plan the strain-only constancy of G·r)
// ---------------------------------------------------------------------------

#[test]
fn gate7_reciprocal_phase_is_strain_invariant_but_not_mixed() {
    let rows = TRICLINIC;
    let cell = lattice_of(rows);
    let ewald = EwaldSummation::with_alpha(&cell, 0.35, TIGHT_TOLERANCE).expect("ewald");

    // (a) PURE strain: every ε-direction component must be EXACTLY zero under
    //     `StrainInvariant`, and zero to rounding under `General` — the second
    //     half is what proves the constification is an optimization and not a
    //     change of value.
    let strain_dirs = [Direction::Strain(STRAIN_A), Direction::Strain(STRAIN_B)];
    let strained = seed_accuracy::<2, 4, 15>(rows, &strain_dirs);
    let strained_rows = strained.lattice.expect("seeded lattice");
    let strained_displacement = displacement_of(&strained.positions[0], &strained.positions[1]);
    let strain_lift_const = ewald.lift::<Jet2x4>(&strained_rows, ReciprocalPhase::StrainInvariant);
    let strain_lift_full = ewald.lift::<Jet2x4>(&strained_rows, ReciprocalPhase::General);

    let mut checked = 0usize;
    let mut worst_algebraic = 0.0_f64;
    for (constified, algebraic) in strain_lift_const
        .reciprocal_terms()
        .iter()
        .zip(strain_lift_full.reciprocal_terms())
        .take(64)
    {
        let exact = ReciprocalPhase::StrainInvariant.phase(&constified.g, &strained_displacement);
        let full = ReciprocalPhase::General.phase(&algebraic.g, &strained_displacement);
        assert!(
            exact.value().abs() > 0.0,
            "the constified phase itself vanished - vacuous gate"
        );
        for alpha_index in Jet2x4::MULTI_INDEX.iter() {
            if alpha_index.iter().all(|&k| k == 0) {
                continue;
            }
            let constified_derivative = exact.derivative(alpha_index).unwrap();
            assert_eq!(
                constified_derivative, 0.0,
                "StrainInvariant left a non-zero eps component {alpha_index:?}: \
                 {constified_derivative:e}"
            );
            worst_algebraic = worst_algebraic
                .max(full.derivative(alpha_index).unwrap().abs() / exact.value().abs());
            checked += 1;
        }
    }
    assert!(checked > 100, "only {checked} phase components checked");
    assert!(
        worst_algebraic <= 1.0e-13,
        "the pure-strain reciprocal phase is not invariant under the FULL algebra: \
         worst relative eps component {worst_algebraic:e}"
    );

    // (b) MIXED (R, ε): the `u` component of `G·(r⁰+u)` must SURVIVE, so
    //     `General` is mandatory there and `StrainInvariant` would delete it.
    let mut cartesian = vec![[0.0; 3]; 3];
    cartesian[0] = CART_A;
    let mixed_dirs = [Direction::Cartesian(cartesian), Direction::Strain(STRAIN_A)];
    let mixed = seed_accuracy::<2, 4, 15>(rows, &mixed_dirs);
    let mixed_rows = mixed.lattice.expect("seeded lattice");
    let mixed_displacement = displacement_of(&mixed.positions[0], &mixed.positions[1]);
    let mixed_lift = ewald.lift::<Jet2x4>(&mixed_rows, ReciprocalPhase::General);
    let mut largest_u = 0.0_f64;
    for term in mixed_lift.reciprocal_terms().iter().take(64) {
        let phase = ReciprocalPhase::General.phase(&term.g, &mixed_displacement);
        largest_u = largest_u.max(phase.derivative(&[1, 0]).unwrap().abs());
        // The constified route would return exactly zero there — the
        // documented precondition violation.
        let constified = ReciprocalPhase::StrainInvariant.phase(&term.g, &mixed_displacement);
        assert_eq!(constified.derivative(&[1, 0]).unwrap(), 0.0);
    }
    assert!(
        largest_u > 1.0e-3,
        "the u-direction component of G·(r+u) vanished under a mixed seed \
         ({largest_u:e}) - design §1.4(e)/the strain-only constancy of G·r would be untested"
    );
    println!(
        "the periodic and strain Jet seeds gate7: {checked} exact zeros under StrainInvariant, worst algebraic eps \
         residue {worst_algebraic:e}, largest mixed u component {largest_u:e}"
    );
}

// ---------------------------------------------------------------------------
// Gate 11 — the finite-q kernel: ∇ vs FD, and Hermiticity AT EVERY ORDER
// (design §1.3 (the periodic and strain Jet seeds): "EwaldQ ∇ vs FD 1e-8 plus the Hermiticity identity at each order")
// ---------------------------------------------------------------------------

#[test]
fn gate11_finite_q_gradient_and_per_order_hermiticity() {
    let rows = nacl_rows();
    let cell = lattice_of(rows);
    let q = [0.3, 0.1, -0.2];
    let builder = EwaldQ::new(&cell, q, 0.35, TIGHT_TOLERANCE).expect("EwaldQ");
    let base = base_displacement();
    let spread = crate::molecule::dot(base, base).sqrt();
    let rows_jet = lift_rows_const::<Jet3x2>(&rows);
    let images = builder.images_for(&rows_jet, spread).expect("images");
    let lifted = builder.lift::<Jet3x2>(&rows_jet, ReciprocalPhase::General);

    // ∇ vs central differences of the production `f64` kernel.
    let seeded = seed::seed::<3, 2, 10>(
        &[base, [0.0; 3]],
        Some(rows),
        &cartesian_axis_directions(2, 0),
    )
    .expect("seed");
    let (re, im) = lifted.pair_potential(&images, seeded.positions[0], false);
    let step = 1.0e-5;
    let mut worst = 0.0_f64;
    let scale = max_abs(re.gradient().iter().chain(im.gradient().iter()).copied());
    assert!(
        scale >= NON_VACUITY_FLOOR,
        "the finite-q gradient vanished ({scale:e}) - vacuous gate"
    );
    for axis in 0..3 {
        let mut plus = base;
        let mut minus = base;
        plus[axis] += step;
        minus[axis] -= step;
        let (re_plus, im_plus) = builder.pair_potential(plus, false).expect("f64 +");
        let (re_minus, im_minus) = builder.pair_potential(minus, false).expect("f64 -");
        worst =
            worst.max((re.gradient()[axis] - (re_plus - re_minus) / (2.0 * step)).abs() / scale);
        worst =
            worst.max((im.gradient()[axis] - (im_plus - im_minus) / (2.0 * step)).abs() / scale);
    }
    assert!(
        worst <= 1.0e-8,
        "the periodic and strain Jet seeds gate11 finite-q gradient vs FD: worst scaled error {worst:e}"
    );

    // Hermiticity at EVERY Taylor order: `Γ̃_q(−r) = conj(Γ̃_q(r))`, so seeding
    // `−r₀` with the NEGATED directions must reproduce every `re` coefficient
    // and negate every `im` coefficient. A conjugated phase on either half of
    // the Poisson split (the earlier plan failure mode, and the bug the reference PM3
    // code shipped for months) breaks this at first order, not just at order 0.
    let negated = [-base[0], -base[1], -base[2]];
    let mirrored_dirs: Vec<Direction> = (0..3)
        .map(|axis| {
            let mut pattern = vec![[0.0; 3]; 2];
            pattern[0][axis] = -1.0;
            Direction::Cartesian(pattern)
        })
        .collect();
    let mirrored = seed::seed::<3, 2, 10>(&[negated, [0.0; 3]], Some(rows), &mirrored_dirs)
        .expect("mirrored seed");
    let mirrored_images = builder.images_for(&rows_jet, spread).expect("images");
    let (re_mirror, im_mirror) =
        lifted.pair_potential(&mirrored_images, mirrored.positions[0], false);
    let mut stats = GateStats::new();
    let coefficient_scale = max_abs(
        re.taylor_coefficients()
            .iter()
            .chain(im.taylor_coefficients().iter())
            .copied(),
    );
    for alpha_index in Jet3x2::MULTI_INDEX.iter() {
        stats.record_scaled(
            re_mirror.derivative(alpha_index).unwrap(),
            re.derivative(alpha_index).unwrap(),
            coefficient_scale,
            &format!("hermitian Re {alpha_index:?}"),
        );
        stats.record_scaled(
            im_mirror.derivative(alpha_index).unwrap(),
            -im.derivative(alpha_index).unwrap(),
            coefficient_scale,
            &format!("hermitian Im {alpha_index:?}"),
        );
    }
    assert!(
        max_abs(im.gradient().iter().copied()) > NON_VACUITY_FLOOR,
        "the finite-q IMAGINARY gradient vanished - the Hermiticity gate would only \
         be testing the real half"
    );
    // Tolerance note: `Γ̃_q(−r) = conj(Γ̃_q(r))` is EXACT for the full lattice
    // sum (substitute `T → −T`), but the Poisson-split halves are not
    // separately negation-symmetric — `{q+G}` is closed under negation only
    // when `2q` is a reciprocal lattice vector — so the identity holds to the
    // convergence tolerance of the split, not to machine precision. The
    // production `f64` gate in `ewald_q.rs` uses `1e-11` on values; the
    // derivative orders inherit the same truncation.
    stats.finish(
        "the periodic and strain Jet seeds gate11 per-order Hermiticity",
        1.0e-9,
    );
    println!(
        "the periodic and strain Jet seeds gate11 finite-q gradient vs FD: worst scaled error {worst:e} (tol 1e-8)"
    );
}

// ---------------------------------------------------------------------------
// Gate 8 — the softmin `best` shift cancels in the normalization (design §1.2)
// ---------------------------------------------------------------------------

#[test]
fn gate8_softmin_best_shift_cancels_in_the_normalization() {
    let tau_sq = exchange_softmin_tau_sq();
    let squared: Vec<f64> = vec![4.10, 4.35, 6.02, 11.7, 19.4, 4.10, 27.9];
    let best = squared.iter().copied().fold(f64::INFINITY, f64::min);
    let reference = lattice::softmin_weights(&squared, best, tau_sq);
    let sum: f64 = reference.iter().sum();
    assert!(
        (sum - 1.0).abs() <= 1.0e-14,
        "softmin weights do not sum to one: {sum}"
    );
    assert!(
        reference.iter().filter(|w| **w > 1.0e-6).count() >= 2,
        "the fixture has only one significant weight - the normalization is untested"
    );
    let mut worst = 0.0_f64;
    for shift in [0.0_f64, best, best - 1.5, best + 2.75] {
        let probe = lattice::softmin_weights(&squared, shift, tau_sq);
        for (a, b) in probe.iter().zip(reference.iter()) {
            worst = worst.max((a - b).abs() / b.max(NON_VACUITY_FLOOR));
        }
    }
    assert!(
        worst <= 1.0e-13,
        "the softmin `best` shift does NOT cancel in the normalization \
         (worst relative change {worst:e}); design §1.2 keeps it an f64 constant \
         precisely because it does"
    );
    println!(
        "the periodic and strain Jet seeds gate8 softmin best-shift invariance: worst relative change {worst:e}"
    );
}

// ---------------------------------------------------------------------------
// Gate 9 — softmin wrap continuity (the failure mode the convention exists for)
// ---------------------------------------------------------------------------

/// Richardson step of the wrap gate, in FRACTIONAL coordinates.
///
/// The softmin weights vary on the fractional scale `τ²/(2|a₁|²)` ≈ `5e-3`
/// here, so the `h²` regime needs a step well inside that: at `h = 1e-3` the
/// arbitration still accepts (ratio ≈ 4) but the Richardson residue is `4e-6`
/// relative, i.e. genuine truncation rather than a discontinuity. `2.5e-4`
/// puts it at `~1e-8` while keeping `D_h − D_{h/2}` four orders above the
/// round-off floor.
const WRAP_STEP: f64 = 2.5e-4;

/// The softmin blend and its Jet derivatives at a displacement `t` lattice rows
/// away from `base` along `axis_row`.
fn softmin_walk(
    rows: [[f64; 3]; 3],
    base: [f64; 3],
    axis_row: [f64; 3],
    tau_sq: f64,
    t: f64,
) -> (f64, [f64; 3], [[f64; 3]; 3]) {
    let home = [
        base[0] + t * axis_row[0],
        base[1] + t * axis_row[1],
        base[2] + t * axis_row[2],
    ];
    let dirs = cartesian_axis_directions(2, 0);
    let seeded = seed::seed::<3, 2, 10>(&[home, [0.0; 3]], Some(rows), &dirs).expect("seed");
    let rows_jet = seeded.lattice.expect("rows");
    let reciprocal_jet = reciprocal_of(&rows_jet);
    let value: Jet3x2 = softmin_pair_kernel_value(
        Some((&rows_jet, &reciprocal_jet)),
        seeded.positions[0],
        tau_sq,
        softmin_kernel::<Jet3x2>,
    )
    .expect("softmin jet");
    (value.value(), value.gradient(), value.hessian())
}

#[test]
fn gate9_softmin_is_smooth_across_a_wrap_event() {
    let tau_sq = exchange_softmin_tau_sq();
    // Put the pair EXACTLY on the half-integer fractional coordinate of the
    // first axis, where `f.value().round()` changes branch, and walk along that
    // lattice row so the walk parameter IS the fractional coordinate. The sharp
    // minimum image is only piecewise smooth here (that is why v0.4.0 replaced
    // it, periodic/THEORY.md §7); the softmin blend must be C² through it.
    //
    // The gate is a Richardson stencil STRADDLING the wrap compared with the
    // analytic Jet derivative AT the wrap: a jump makes the central difference
    // diverge like 1/h and the [3.5, 4.5] ratio window refuses it outright, so
    // this cannot pass by accident on a discontinuous function.
    //
    // Two fixtures, for two different things. The ORTHORHOMBIC one is
    // deliberately NOT symmetry-broken along the walk axis: `a₁ ⊥ a₂, a₃` makes
    // the two candidates at fractional `±1/2` an EXACT two-fold tie, so each
    // carries weight 1/2 and the whole blend — not a `1e-7` tail of it — is at
    // stake in the branch change. That is the case the softmin convention was
    // introduced for, and it is used here only because the tie IS the subject.
    // The TRICLINIC one is the generic case: the same branch change with the
    // tie broken, where the second image is a small but non-negligible tail.
    let mut tied = 0usize;
    for (name, rows, minimum_weight) in [
        ("orthorhombic (exact two-fold tie)", ORTHORHOMBIC, 0.4),
        ("triclinic (branch change, tie broken)", TRICLINIC, 1.0e-8),
    ] {
        let cell = lattice_of(rows);
        // Walk along `a₁ + 0.37 a₂`, not along `a₁`: the walk parameter still
        // IS the first fractional coordinate (so the wrap sits exactly at
        // t = 0), but the `a₂` component breaks the `t → −t` symmetry that an
        // exact two-fold tie otherwise has. Along `a₁` alone the blend is EVEN
        // in `t` — the two tied images simply exchange roles — so every odd
        // derivative vanishes identically and `richardson_arbitrated` refuses
        // the stencil (correctly: an identically-zero function cannot arbitrate
        // anything). That refusal is how this fixture was found.
        let axis_row: [f64; 3] = std::array::from_fn(|a| rows[0][a] + 0.37 * rows[1][a]);
        let base = cell.cartesian_from_fractional([0.5, 0.23, -0.31]);
        let (value_zero, gradient_zero, hessian_zero) =
            softmin_walk(rows, base, axis_row, tau_sq, 0.0);
        assert!(
            value_zero.abs() > NON_VACUITY_FLOOR,
            "{name}: the softmin value vanished at the wrap ({value_zero:e}) - vacuous"
        );

        // The wrap really is a branch change, and the second image really is
        // retained (otherwise there would be nothing to be smooth about).
        let images = cell.softmin_images(base, tau_sq).expect("images");
        assert!(
            images.len() >= 2,
            "{name}: retained {} image(s) - the wrap gate would not probe the blend",
            images.len()
        );
        let smallest = images
            .iter()
            .map(|image| image.weight)
            .fold(f64::INFINITY, f64::min);
        assert!(
            smallest > minimum_weight,
            "{name}: the second image carries only weight {smallest:e} (< {minimum_weight:e})"
        );
        if smallest > 0.4 {
            tied += 1;
        }

        // Value: the straddling first derivative vs `axis_row · ∇γ̄`.
        let expected: f64 = (0..3).map(|a| axis_row[a] * gradient_zero[a]).sum();
        let (measured, ratio) = arbitrate(
            &format!("{name} wrap value derivative"),
            |t| softmin_walk(rows, base, axis_row, tau_sq, t).0,
            WRAP_STEP,
        );
        let scale =
            max_abs(gradient_zero.iter().copied()) * max_abs(axis_row.iter().copied()) * 3.0;
        assert!(
            scale >= NON_VACUITY_FLOOR,
            "{name}: the softmin gradient vanished at the wrap - vacuous gate"
        );
        let value_error = (measured - expected).abs() / scale;
        // Gradient: the straddling derivative of each component vs `axis_row·H`.
        let mut gradient_error = 0.0_f64;
        let hessian_scale = max_abs(hessian_zero.iter().flatten().copied())
            * max_abs(axis_row.iter().copied())
            * 3.0;
        let mut ratio_min = ratio;
        let mut ratio_max = ratio;
        for component in 0..3 {
            let expected: f64 = (0..3)
                .map(|a| axis_row[a] * hessian_zero[a][component])
                .sum();
            let (measured, ratio) = arbitrate(
                &format!("{name} wrap gradient[{component}] derivative"),
                |t| softmin_walk(rows, base, axis_row, tau_sq, t).1[component],
                WRAP_STEP,
            );
            ratio_min = ratio_min.min(ratio);
            ratio_max = ratio_max.max(ratio);
            gradient_error = gradient_error.max((measured - expected).abs() / hessian_scale);
        }
        assert!(
            value_error <= 1.0e-7 && gradient_error <= 1.0e-6,
            "{name}: the softmin blend is not C² across the wrap: value-derivative \
             error {value_error:e}, gradient-derivative error {gradient_error:e}"
        );
        println!(
            "the periodic and strain Jet seeds gate9 wrap continuity [{name}]: value-derivative error {value_error:e}, \
             gradient-derivative error {gradient_error:e}, Richardson ratios in \
             [{ratio_min}, {ratio_max}], {} retained images (smallest weight {smallest:e})",
            images.len()
        );
    }
    assert!(
        tied >= 1,
        "no fixture reached an exact two-fold tie; the gate would only probe the \
         tie-free branch change"
    );
}
