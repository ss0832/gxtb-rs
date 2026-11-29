// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! the generic overlap value path verification slice: the primitive Gaussian overlap/moment kernels,
//! the diatomic channel projectors and the projector-scaled overlap sandwich
//! read through `Jet`s (design §1.3 (the generic overlap value path), §1.6).
//!
//! Seven gate families, all in the `assert!(err <= tol)` form (NaN fails) with
//! an explicit non-vacuity floor on every compared reference or block scale:
//!
//! 1. **bit identity** — `formula::overlap::legacy` and
//!    `hessian::scaled_overlap_analytic::legacy` (the verbatim pre-the generic overlap value path bodies),
//!    plus the untouched `Trio2` route of
//!    [`crate::formula::diatomic_projectors::channel_projectors`], vs the
//!    `::<f64>` instantiation on a fixed 1040-point geometry grid (exponents
//!    0.05–50, distances 0–12 bohr, axis-parallel and general orientations, all
//!    `l <= 3` pairs), `to_bits()` equality;
//! 2. **orders 1–2** vs the hand-written `primitive_overlap_deriv_center_a`,
//!    `primitive_overlap_deriv2_center`, `primitive_moment_second_derivatives`,
//!    `scaled_block_center_hessian` and `diatomic_frame_scaled_overlap_derivs`,
//!    and — on a real parameter-table shell pair — against the contracted
//!    routes `cartesian_overlap_block_derivs_wrt_a` and
//!    `raw_block_deriv2_wrt_centers_from_functions`;
//! 3. **orders 3–4** vs Richardson-arbitrated central differences of those
//!    hand-written *second* derivatives (design §1.6(d): ratio in [3.5, 4.5]);
//! 4. **all 16 mixed subsets** vs the independent nested-`Dual` cross engine;
//! 5. **axis-parallel coupling** — the projector value path via Jet vs a
//!    ratio-arbitrated value finite difference, on an EXACTLY axis-parallel
//!    bond and on one `1e-9` off axis;
//! 6. **translation invariance** `∂_A + ∂_B = 0` at orders 1–4, as the
//!    executable identity "a Jet seeded with a simultaneous translation of
//!    every center has zero coefficients above degree 0";
//! 7. **rotational covariance** of a p–p block at first order (Wigner-block
//!    identity `Σ_i R_ij ∂_i S|_{RA,RB} = D (∂_j S|_{A,B}) Dᵀ`).
//!
//! # Why the fixtures are symmetry-broken
//! The generic two-center fixture puts the centers at `A = (0.31, −0.47, 0.73)`
//! and `B = (−0.62, 0.85, −1.19)`: no component of the bond vanishes, no two
//! components are equal, the two exponents differ and the two contraction
//! coefficients have opposite signs, and the moment origin is off the bond
//! line. On any axis-aligned or exponent-symmetric fixture whole families of
//! mixed coefficients — every odd-order Cartesian partial across the symmetry
//! plane, `(1,1,1,1)` included — vanish identically and the comparisons would
//! be vacuous. The axis-parallel fixtures of gate 5 are deliberately the
//! opposite and are used ONLY where the branch structure is the subject.
//!
//! # Guards and kinks found in the generic overlap value path scope
//! * `validate_primitive` (`exponent <= 0.0`) is a constant branch on the base
//!   value; every fixture keeps `exponent >= 0.05` with stencil reach `<= 0.1`.
//! * `gaussian_moment`'s odd-power early return branches on an INTEGER, so it
//!   selects the identically-zero function rather than bending one.
//! * `channel_projectors_value` divides by `r = |bond|` with no floor: `r = 0`
//!   is a genuine singularity, not a kink, and every fixture keeps `r >= 1.9`.
//! * `diatomic_frame_scaled_overlap_derivs` now uses the same gauge-free
//!   projectors at every orientation; gate 5 pins the axis and near-axis
//!   cases without an angular threshold.
//! * `Matrix::mul`'s `aik == 0.0` skip could not be carried into the generic
//!   sandwich (it would drop the derivative coefficients of a Jet entry whose
//!   value vanishes); see `block_mul` in
//!   [`crate::hessian::scaled_overlap_analytic`] for why dropping it is
//!   nevertheless bit-neutral at `T = f64`.

use crate::formula::diatomic::{
    DiatomicChannelScales, cartesian_angular_tuples, spherical_overlap_from_cartesian,
};
use crate::formula::diatomic_grad::diatomic_frame_scaled_overlap_derivs;
use crate::formula::diatomic_projectors::{channel_projectors, channel_projectors_value};
use crate::formula::overlap::{
    CartesianGaussianPrimitive, CartesianGaussianPrimitiveT, ContractedGaussian,
    ContractedGaussianT, cartesian_primitive_normalization, gaussian_moment, legacy, moment_1d,
    moment_cgto, overlap_1d, overlap_cgto, primitive_moment, primitive_moment_raw,
    primitive_moment_second_derivatives, primitive_overlap, primitive_overlap_deriv_center_a,
    primitive_overlap_deriv2_center, primitive_overlap_raw,
};
use crate::formula::{EhtShell, QvszpCoefficientResponse};
use crate::hessian::scaled_overlap_analytic::{
    legacy as sandwich_legacy, scaled_block_center_hessian, scaled_block_value_projector_form,
};
use crate::integrals::{
    ShellBasis, cartesian_overlap_block_derivs_wrt_a, pair_diatomic_scales,
    raw_block_deriv2_wrt_centers_from_functions,
};
use crate::matrix::Matrix;
use crate::parameters::ParameterStore;

use super::builder;
use super::dual::{Dual4, Nested};
use super::seed::{self, Direction};
use super::{Jet, Jet3x4, Jet4x4, LhsOps, Scalar, richardson_arbitrated};

/// Six directions (three Cartesian axes on each of two centers) to THIRD order:
/// `binom(6+3, 3) = 84` coefficients.
///
/// Every two-center comparison in this slice — orders 1 and 2 against the
/// hand-written `h_ab`/`h_bb`/`h_ao`/`h_bo`/`h_oo` blocks, and the mixed
/// `∂³/∂A∂A∂B` Richardson gate — needs at most third order. The fourth-order
/// coefficients come from a `Jet3x4` on a single center (gate 3) and from the
/// four-direction `Jet4x4` cross check against the nested dual (gate 4), whose
/// `(1,1,1,1)` component already mixes both centers. Using `Jet6x4` (210
/// coefficients) instead would buy nothing and cost a third of the generic overlap value path
/// compile-time budget — design §1.7 caps `cargo test --lib` at +25 %.
type Jet6x3 = Jet<6, 3, 84>;

/// Floor below which a reference (or a block's largest element) is treated as
/// numerically meaningless and the comparison as vacuous.
const NON_VACUITY_FLOOR: f64 = 1.0e-11;

// ---------------------------------------------------------------------------
// Fixtures
// ---------------------------------------------------------------------------

/// Generic (symmetry-broken) left center; see the module header.
const CENTER_A: [f64; 3] = [0.31, -0.47, 0.73];
/// Generic (symmetry-broken) right center: `|A − B| ≈ 2.51` bohr, no vanishing
/// or repeated bond component.
const CENTER_B: [f64; 3] = [-0.62, 0.85, -1.19];
/// Moment origin, deliberately off the bond line and off both centers.
const MOMENT_ORIGIN: [f64; 3] = [0.17, 0.29, -0.41];

/// The two primitive exponents of the generic fixture (unequal on purpose).
const EXPONENT_A: f64 = 0.83;
/// See [`EXPONENT_A`].
const EXPONENT_B: f64 = 1.47;
/// Contraction coefficients with opposite signs (so no accidental symmetry).
const COEFFICIENT_A: f64 = 0.62;
/// See [`COEFFICIENT_A`].
const COEFFICIENT_B: f64 = -0.91;

/// Angular pairs spanning `l <= 3` on both sides.
const ANGULAR_PAIRS: [([usize; 3], [usize; 3]); 8] = [
    ([0, 0, 0], [0, 0, 0]),
    ([1, 0, 0], [0, 0, 0]),
    ([0, 1, 0], [0, 0, 1]),
    ([1, 1, 0], [1, 0, 0]),
    ([2, 0, 1], [0, 1, 1]),
    ([1, 1, 1], [1, 1, 1]),
    ([3, 0, 0], [0, 0, 1]),
    ([0, 2, 1], [1, 1, 1]),
];

/// Cartesian moment powers exercised by the moment gates.
const MOMENT_POWERS: [[usize; 3]; 5] = [[0, 0, 0], [1, 0, 0], [0, 1, 1], [2, 0, 0], [1, 1, 1]];

fn primitive_a(angular: [usize; 3]) -> CartesianGaussianPrimitive {
    CartesianGaussianPrimitive {
        exponent: EXPONENT_A,
        coefficient: COEFFICIENT_A,
        angular,
    }
}

fn primitive_b(angular: [usize; 3]) -> CartesianGaussianPrimitive {
    CartesianGaussianPrimitive {
        exponent: EXPONENT_B,
        coefficient: COEFFICIENT_B,
        angular,
    }
}

/// Lift an `f64` primitive to `T` (exponent and coefficient are constants: The generic overlap value path
/// only seeds geometry here, but the kernels are generic in them too).
fn lift_primitive<T: Scalar>(p: CartesianGaussianPrimitive) -> CartesianGaussianPrimitiveT<T>
where
    f64: LhsOps<T>,
{
    CartesianGaussianPrimitiveT {
        exponent: T::from_f64(p.exponent),
        coefficient: T::from_f64(p.coefficient),
        angular: p.angular,
    }
}

fn constant_center<T: Scalar>(c: [f64; 3]) -> [T; 3]
where
    f64: LhsOps<T>,
{
    [T::from_f64(c[0]), T::from_f64(c[1]), T::from_f64(c[2])]
}

// The three block helpers below WERE written out here at the generic overlap value path. the Jet matrix builder moved
// the bodies into `crate::jet::builder`, which is the production consumer of
// the same patterns (design §1.5: the builder makes them reusable rather than
// re-implemented); what remains here are the `f64`-coefficient / panicking
// adapters this slice's call sites are written against.

/// `contracted_functions` over a generic scalar center with `f64`
/// contraction coefficients (the builder's twin takes them as `T` too).
fn contracted_functions_jet<T: Scalar>(
    angular_momentum: usize,
    center: [T; 3],
    exponents: &[f64],
    coefficients: &[f64],
) -> Vec<ContractedGaussianT<T>>
where
    f64: LhsOps<T>,
{
    let lifted: Vec<T> = coefficients.iter().map(|&c| T::from_f64(c)).collect();
    builder::contracted_functions_jet(
        angular_momentum,
        center,
        &builder::constant_exponents(exponents),
        &lifted,
    )
}

/// The Cartesian overlap block of two contracted-function lists.
fn cartesian_block<T: Scalar>(
    left: &[ContractedGaussianT<T>],
    right: &[ContractedGaussianT<T>],
) -> Vec<Vec<T>>
where
    f64: LhsOps<T>,
{
    builder::cartesian_overlap_block_jet(left, right).expect("contracted overlap")
}

/// `spherical_overlap_from_cartesian` over a generic scalar.
fn spherical_block<T: Scalar>(cart: &[Vec<T>], la: usize, lb: usize) -> Vec<Vec<T>>
where
    f64: LhsOps<T>,
{
    builder::spherical_block(cart, la, lb).expect("spherical transform")
}

// ---------------------------------------------------------------------------
// Error accounting
// ---------------------------------------------------------------------------

/// Worst SCALED error of a gate together with the range of scales it was
/// measured against — so "the gate passed" always comes with "and here is what
/// it actually compared".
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

    /// Record one comparison against an explicit `scale` (for a matrix block:
    /// the largest reference element of that block, so that structurally-zero
    /// elements are still compared meaningfully). Panics on a non-finite value
    /// on either side and on a scale below [`NON_VACUITY_FLOOR`].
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

/// Largest absolute entry of a `3x3` block pair, as the comparison scale.
fn block_scale3(blocks: &[&[[f64; 3]; 3]]) -> f64 {
    let mut scale = 0.0_f64;
    for block in blocks {
        for row in block.iter() {
            for value in row {
                scale = scale.max(value.abs());
            }
        }
    }
    scale
}

/// The multi-index with one unit per listed direction (repeats accumulate).
fn alpha<const D: usize>(directions: &[usize]) -> [u8; D] {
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

// ---------------------------------------------------------------------------
// Seeded geometries
// ---------------------------------------------------------------------------

/// Cartesian unit directions: `count` atoms, three axes each, in atom-major
/// order (atom 0 gets directions 0..3, atom 1 directions 3..6).
fn unit_axis_directions(atoms: usize, moving: &[usize]) -> Vec<Direction> {
    let mut dirs = Vec::with_capacity(3 * moving.len());
    for &atom in moving {
        for axis in 0..3 {
            let mut pattern = vec![[0.0; 3]; atoms];
            pattern[atom][axis] = 1.0;
            dirs.push(Direction::Cartesian(pattern));
        }
    }
    dirs
}

/// Six-direction seed (three Cartesian axes on each of the two listed atoms)
/// over the geometry `positions`.
fn seed6(positions: &[[f64; 3]], moving: [usize; 2]) -> Vec<[Jet6x3; 3]> {
    let dirs = unit_axis_directions(positions.len(), &moving);
    seed::seed::<6, 3, 84>(positions, None, &dirs)
        .expect("six-direction seed")
        .positions
}

/// Three-direction seed (the Cartesian axes of one atom).
fn seed3(positions: &[[f64; 3]], moving: usize) -> Vec<[Jet3x4; 3]> {
    let dirs = unit_axis_directions(positions.len(), &[moving]);
    seed::seed::<3, 4, 35>(positions, None, &dirs)
        .expect("three-direction seed")
        .positions
}

// ---------------------------------------------------------------------------
// Gate 1 — bit identity (design §1.2, §1.6(b))
// ---------------------------------------------------------------------------

/// One geometry/exponent point of the bit-identity grid.
struct GridPoint {
    exponent_a: f64,
    exponent_b: f64,
    center_a: [f64; 3],
    center_b: [f64; 3],
}

/// Ten exponent pairs spanning 0.05–50 (both orders, both extremes together).
const GRID_EXPONENTS: [(f64, f64); 10] = [
    (0.05, 0.05),
    (0.05, 50.0),
    (50.0, 0.05),
    (0.17, 0.9),
    (0.9, 0.17),
    (3.3, 3.3),
    (12.0, 0.31),
    (50.0, 50.0),
    (1.7, 7.4),
    (0.62, 21.0),
];

/// Thirteen separations covering coincident centers through 12 bohr.
const GRID_DISTANCES: [f64; 13] = [
    0.0, 0.05, 0.2, 0.5, 1.0, 1.5, 2.0, 3.0, 4.5, 6.0, 8.0, 10.0, 12.0,
];

/// Eight unit orientations: the three coordinate axes and one reversed axis
/// (the axis-parallel cases), plus four generic directions.
fn grid_orientations() -> [[f64; 3]; 8] {
    let n = |v: [f64; 3]| {
        let r = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
        [v[0] / r, v[1] / r, v[2] / r]
    };
    [
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [0.0, 0.0, -1.0],
        n([0.63, -0.41, 0.87]),
        n([-0.22, 0.94, 0.13]),
        n([1.0, 1.0, 1.0]),
        n([0.05, -0.71, 0.33]),
    ]
}

/// 10 exponent pairs x 13 distances x 8 orientations = 1040 points.
fn bit_identity_grid() -> Vec<GridPoint> {
    let mut points = Vec::with_capacity(1040);
    for (exponent_a, exponent_b) in GRID_EXPONENTS {
        for distance in GRID_DISTANCES {
            for u in grid_orientations() {
                points.push(GridPoint {
                    exponent_a,
                    exponent_b,
                    center_a: CENTER_A,
                    center_b: [
                        CENTER_A[0] - distance * u[0],
                        CENTER_A[1] - distance * u[1],
                        CENTER_A[2] - distance * u[2],
                    ],
                });
            }
        }
    }
    points
}

#[test]
fn gate1_bit_identity_against_legacy_bodies() {
    let grid = bit_identity_grid();
    assert!(
        grid.len() >= 1000,
        "bit-identity grid has only {} points",
        grid.len()
    );
    let mut compared = 0usize;
    let mut nontrivial = 0usize;

    // Normalization is geometry-independent: swept over every exponent that
    // appears in the grid times every `l <= 3` Cartesian tuple.
    for (exponent_a, exponent_b) in GRID_EXPONENTS {
        for exponent in [exponent_a, exponent_b] {
            for l in 0..=3usize {
                for angular in cartesian_angular_tuples(l) {
                    let new = cartesian_primitive_normalization::<f64>(exponent, angular);
                    let old = legacy::cartesian_primitive_normalization(exponent, angular);
                    assert_eq!(
                        new.to_bits(),
                        old.to_bits(),
                        "cartesian_primitive_normalization bits differ at \
                         exponent={exponent}, angular={angular:?}"
                    );
                    compared += 1;
                }
            }
        }
    }

    for point in &grid {
        let (ea, eb) = (point.exponent_a, point.exponent_b);
        let p = ea + eb;
        for power in 0..=8usize {
            let new = gaussian_moment::<f64>(power, p);
            let old = legacy::gaussian_moment(power, p);
            assert_eq!(
                new.to_bits(),
                old.to_bits(),
                "gaussian_moment bits differ at power={power}, exponent={p}"
            );
            compared += 1;
        }
        for (axis, (&ca, &cb)) in point.center_a.iter().zip(point.center_b.iter()).enumerate() {
            for i in 0..=3usize {
                for j in 0..=3usize {
                    let new = overlap_1d::<f64>(i, j, ea, eb, ca, cb);
                    let old = legacy::overlap_1d(i, j, ea, eb, ca, cb);
                    assert_eq!(
                        new.to_bits(),
                        old.to_bits(),
                        "overlap_1d bits differ at (i={i}, j={j}, axis={axis}, ea={ea}, eb={eb})"
                    );
                    compared += 1;
                    if new.abs() > 1.0e-8 {
                        nontrivial += 1;
                    }
                    if axis == 0 {
                        for q in 0..=2usize {
                            let new = moment_1d::<f64>(i, j, q, ea, eb, ca, cb, MOMENT_ORIGIN[0]);
                            let old = legacy::moment_1d(i, j, q, ea, eb, ca, cb, MOMENT_ORIGIN[0]);
                            assert_eq!(
                                new.to_bits(),
                                old.to_bits(),
                                "moment_1d bits differ at (i={i}, j={j}, q={q}, ea={ea}, eb={eb})"
                            );
                            compared += 1;
                        }
                    }
                }
            }
        }
        for (angular_a, angular_b) in ANGULAR_PAIRS {
            let new = primitive_overlap_raw::<f64>(
                ea,
                angular_a,
                point.center_a,
                eb,
                angular_b,
                point.center_b,
            );
            let old = legacy::primitive_overlap_raw(
                ea,
                angular_a,
                point.center_a,
                eb,
                angular_b,
                point.center_b,
            );
            assert_eq!(
                new.to_bits(),
                old.to_bits(),
                "primitive_overlap_raw bits differ at {angular_a:?}/{angular_b:?}"
            );
            compared += 1;
            for power in MOMENT_POWERS {
                let new = primitive_moment_raw::<f64>(
                    ea,
                    angular_a,
                    point.center_a,
                    eb,
                    angular_b,
                    point.center_b,
                    MOMENT_ORIGIN,
                    power,
                );
                let old = legacy::primitive_moment_raw(
                    ea,
                    angular_a,
                    point.center_a,
                    eb,
                    angular_b,
                    point.center_b,
                    MOMENT_ORIGIN,
                    power,
                );
                assert_eq!(
                    new.to_bits(),
                    old.to_bits(),
                    "primitive_moment_raw bits differ at {angular_a:?}/{angular_b:?}, {power:?}"
                );
                compared += 1;
            }

            let pa = CartesianGaussianPrimitive {
                exponent: ea,
                coefficient: COEFFICIENT_A,
                angular: angular_a,
            };
            let pb = CartesianGaussianPrimitive {
                exponent: eb,
                coefficient: COEFFICIENT_B,
                angular: angular_b,
            };
            let new =
                primitive_overlap::<f64>(pa, point.center_a, pb, point.center_b).expect("overlap");
            let old =
                legacy::primitive_overlap(pa, point.center_a, pb, point.center_b).expect("overlap");
            assert_eq!(
                new.to_bits(),
                old.to_bits(),
                "primitive_overlap bits differ at {angular_a:?}/{angular_b:?}"
            );
            compared += 1;
            let new = primitive_moment::<f64>(
                pa,
                point.center_a,
                pb,
                point.center_b,
                MOMENT_ORIGIN,
                MOMENT_POWERS[2],
            )
            .expect("moment");
            let old = legacy::primitive_moment(
                pa,
                point.center_a,
                pb,
                point.center_b,
                MOMENT_ORIGIN,
                MOMENT_POWERS[2],
            )
            .expect("moment");
            assert_eq!(
                new.to_bits(),
                old.to_bits(),
                "primitive_moment bits differ at {angular_a:?}/{angular_b:?}"
            );
            compared += 1;
        }

        // Contracted wrappers over `ContractedGaussianT<f64>`.
        let a = ContractedGaussian {
            center: point.center_a,
            primitives: vec![
                CartesianGaussianPrimitive {
                    exponent: ea,
                    coefficient: COEFFICIENT_A,
                    angular: [1, 0, 1],
                },
                CartesianGaussianPrimitive {
                    exponent: ea * 2.7,
                    coefficient: 0.31,
                    angular: [1, 0, 1],
                },
            ],
        };
        let b = ContractedGaussian {
            center: point.center_b,
            primitives: vec![
                CartesianGaussianPrimitive {
                    exponent: eb,
                    coefficient: COEFFICIENT_B,
                    angular: [0, 2, 0],
                },
                CartesianGaussianPrimitive {
                    exponent: eb * 0.41,
                    coefficient: 0.77,
                    angular: [0, 2, 0],
                },
            ],
        };
        let new = overlap_cgto::<f64>(&a, &b).expect("overlap_cgto");
        let old = legacy::overlap_cgto(&a, &b).expect("legacy overlap_cgto");
        assert_eq!(new.to_bits(), old.to_bits(), "overlap_cgto bits differ");
        let new = moment_cgto::<f64>(&a, &b, MOMENT_ORIGIN, MOMENT_POWERS[4]).expect("moment_cgto");
        let old =
            legacy::moment_cgto(&a, &b, MOMENT_ORIGIN, MOMENT_POWERS[4]).expect("legacy moment");
        assert_eq!(new.to_bits(), old.to_bits(), "moment_cgto bits differ");
        compared += 2;
    }

    assert!(
        nontrivial >= 10_000,
        "only {nontrivial} of the compared 1D integrals carried a non-trivial value"
    );
    println!(
        "the generic overlap value path gate1 kernels: {compared} bit comparisons over {} grid points, {nontrivial} non-trivial",
        grid.len()
    );
}

/// Bonds for the projector / sandwich bit gates: generic, exactly axis-parallel
/// (all three axes, both signs) and 1e-9 off axis.
fn projector_bonds() -> Vec<[f64; 3]> {
    vec![
        [0.93, -1.32, 1.92],
        [0.0, 0.0, 2.4],
        [0.0, 0.0, -2.4],
        [1.7, 0.0, 0.0],
        [0.0, -3.1, 0.0],
        [1.0e-9, 0.0, 2.4],
        [0.4, 2.2, -0.1],
        [-1.05, 0.77, -2.31],
    ]
}

#[test]
fn gate1_projector_value_path_is_bit_identical_to_trio2() {
    let mut compared = 0usize;
    let mut nontrivial = 0usize;
    for bond in projector_bonds() {
        assert!(
            channel_projectors_value::<f64>(3, bond).is_none()
                && channel_projectors(3, bond).is_none(),
            "l = 3 must stay unscaled in both routes"
        );
        for l in 0..=2usize {
            let generic = channel_projectors_value::<f64>(l, bond).expect("generic projectors");
            let trio = channel_projectors(l, bond).expect("Trio2 projectors");
            let n = 2 * l + 1;
            for c in 0..3 {
                for (i, row) in generic[c].iter().enumerate().take(n) {
                    for (j, value) in row.iter().enumerate().take(n) {
                        assert_eq!(
                            value.to_bits(),
                            trio[c].value[(i, j)].to_bits(),
                            "channel_projectors_value[{c}][{i}][{j}] bits differ at l={l}, \
                             bond {bond:?}"
                        );
                        compared += 1;
                        if value.abs() > 1.0e-6 {
                            nontrivial += 1;
                        }
                    }
                }
            }
        }
    }
    assert!(
        nontrivial >= 100,
        "only {nontrivial} projector entries were non-trivial"
    );
    println!(
        "the generic overlap value path gate1 projectors: {compared} bit comparisons, {nontrivial} non-trivial"
    );
}

#[test]
fn gate1_projector_sandwich_is_bit_identical_to_legacy() {
    let scales = gate_scales();
    let mut compared = 0usize;
    let mut nontrivial = 0usize;
    for bond in projector_bonds() {
        let center_a = CENTER_A;
        let center_b = [
            center_a[0] - bond[0],
            center_a[1] - bond[1],
            center_a[2] - bond[2],
        ];
        for la in 0..=2usize {
            for lb in 0..=2usize {
                let lf = contracted_functions_jet::<f64>(
                    la,
                    center_a,
                    &[0.9, 0.35],
                    &[COEFFICIENT_A, 0.5],
                );
                let rf = contracted_functions_jet::<f64>(
                    lb,
                    center_b,
                    &[1.1, 0.28],
                    &[0.7, COEFFICIENT_B],
                );
                let cart = cartesian_block(&lf, &rf);
                let sph_rows = spherical_block(&cart, la, lb);
                let sph = rows_to_matrix(&sph_rows);
                let generic =
                    scaled_block_value_projector_form::<f64>(&sph_rows, la, lb, bond, scales);
                let old =
                    sandwich_legacy::scaled_block_value_projector_form(&sph, la, lb, bond, scales)
                        .expect("legacy sandwich");
                for (i, row) in generic.iter().enumerate() {
                    for (j, value) in row.iter().enumerate() {
                        assert_eq!(
                            value.to_bits(),
                            old[(i, j)].to_bits(),
                            "scaled sandwich [{i}][{j}] bits differ at la={la}, lb={lb}, \
                             bond {bond:?}"
                        );
                        compared += 1;
                        if value.abs() > 1.0e-8 {
                            nontrivial += 1;
                        }
                    }
                }
            }
        }
    }
    assert!(
        nontrivial >= 100,
        "only {nontrivial} sandwich entries were non-trivial"
    );
    println!(
        "the generic overlap value path gate1 sandwich: {compared} bit comparisons, {nontrivial} non-trivial"
    );
}

/// Non-unit channel scales (so the sandwich terms are actually active).
fn gate_scales() -> DiatomicChannelScales {
    DiatomicChannelScales {
        sigma: 1.35,
        pi: 0.72,
        delta: 1.6,
        phi: 1.0,
        gamma: 1.0,
    }
}

fn rows_to_matrix(rows: &[Vec<f64>]) -> Matrix {
    let nrows = rows.len();
    let ncols = rows.first().map_or(0, Vec::len);
    let mut m = Matrix::zeros(nrows, ncols);
    for (i, row) in rows.iter().enumerate() {
        for (j, value) in row.iter().enumerate() {
            m[(i, j)] = *value;
        }
    }
    m
}

// ---------------------------------------------------------------------------
// Gate 2 — orders 1 and 2 vs the hand-written routes (design §1.6(c))
// ---------------------------------------------------------------------------

#[test]
fn gate2_primitive_overlap_orders_one_and_two() {
    let seeded = seed6(&[CENTER_A, CENTER_B], [0, 1]);
    let (a, b) = (seeded[0], seeded[1]);
    let mut first = GateStats::new();
    let mut second = GateStats::new();
    let mut worst_value = 0.0_f64;

    for (angular_a, angular_b) in ANGULAR_PAIRS {
        let pa = primitive_a(angular_a);
        let pb = primitive_b(angular_b);
        let jet = primitive_overlap(
            lift_primitive::<Jet6x3>(pa),
            a,
            lift_primitive::<Jet6x3>(pb),
            b,
        )
        .expect("Jet primitive overlap");
        let value = primitive_overlap::<f64>(pa, CENTER_A, pb, CENTER_B).expect("f64 overlap");
        // The Jet VALUE slot is the direct quotient through every division
        // (the `jet` module docs), so it is expected bit-identical;
        // the 1e-15 relative comparison is kept as the recorded floor.
        worst_value = worst_value.max((jet.value() - value).abs() / value.abs().max(1.0e-12));

        let gradient =
            primitive_overlap_deriv_center_a(pa, CENTER_A, pb, CENTER_B).expect("hand gradient");
        let gradient_scale = gradient.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
        for (axis, reference) in gradient.iter().enumerate() {
            first.record_scaled(
                jet.derivative(&alpha::<6>(&[axis])).unwrap(),
                *reference,
                gradient_scale,
                &format!("dS/dA_{axis} {angular_a:?}/{angular_b:?}"),
            );
        }

        let (h_aa, h_ab) =
            primitive_overlap_deriv2_center(pa, CENTER_A, pb, CENTER_B).expect("hand Hessian");
        let scale = block_scale3(&[&h_aa, &h_ab]);
        for i in 0..3 {
            for j in 0..3 {
                second.record_scaled(
                    jet.derivative(&alpha::<6>(&[i, j])).unwrap(),
                    h_aa[i][j],
                    scale,
                    &format!("d2S/dA_{i}dA_{j} {angular_a:?}/{angular_b:?}"),
                );
                second.record_scaled(
                    jet.derivative(&alpha::<6>(&[i, 3 + j])).unwrap(),
                    h_ab[i][j],
                    scale,
                    &format!("d2S/dA_{i}dB_{j} {angular_a:?}/{angular_b:?}"),
                );
            }
        }
    }
    assert!(
        worst_value <= 1.0e-15,
        "Jet overlap VALUE drifted from the f64 path by {worst_value:e} rel"
    );
    first.finish(
        "the generic overlap value path gate2 primitive overlap order 1",
        1.0e-12,
    );
    second.finish(
        "the generic overlap value path gate2 primitive overlap order 2",
        1.0e-12,
    );
    println!(
        "the generic overlap value path gate2 primitive overlap value worst rel error = {worst_value:e}"
    );
}

#[test]
fn gate2_primitive_moment_second_derivatives() {
    // Three six-direction seeds cover all six position blocks of
    // `MomentSecondDerivatives`: (A,B) -> aa/ab/bb, (A,O) -> aa/ao/oo,
    // (B,O) -> bb/bo/oo.
    let geometry = [CENTER_A, CENTER_B, MOMENT_ORIGIN];
    let ab = seed6(&geometry, [0, 1]);
    let ao = seed6(&geometry, [0, 2]);
    let bo = seed6(&geometry, [1, 2]);
    let mut stats = GateStats::new();

    for (angular_a, angular_b) in ANGULAR_PAIRS {
        let pa = primitive_a(angular_a);
        let pb = primitive_b(angular_b);
        for power in MOMENT_POWERS {
            let h = primitive_moment_second_derivatives(
                pa,
                CENTER_A,
                pb,
                CENTER_B,
                MOMENT_ORIGIN,
                power,
            )
            .expect("hand-written moment Hessian");
            let scale = block_scale3(&[&h.h_aa, &h.h_ab, &h.h_ao, &h.h_bb, &h.h_bo, &h.h_oo]);
            if scale < NON_VACUITY_FLOOR {
                // A structurally zero moment block (odd power against an even
                // angular pattern): nothing to compare, and the Jet must agree
                // that it is zero.
                continue;
            }
            let lifted_a = lift_primitive::<Jet6x3>(pa);
            let lifted_b = lift_primitive::<Jet6x3>(pb);
            let jet_ab = primitive_moment(
                lifted_a,
                ab[0],
                lifted_b,
                ab[1],
                constant_center(MOMENT_ORIGIN),
                power,
            )
            .expect("Jet moment (A,B)");
            let jet_ao = primitive_moment(
                lifted_a,
                ao[0],
                lifted_b,
                constant_center(CENTER_B),
                ao[2],
                power,
            )
            .expect("Jet moment (A,O)");
            let jet_bo = primitive_moment(
                lifted_a,
                constant_center(CENTER_A),
                lifted_b,
                bo[1],
                bo[2],
                power,
            )
            .expect("Jet moment (B,O)");

            let tag = |what: &str, i: usize, j: usize| {
                format!("{what}[{i}][{j}] {angular_a:?}/{angular_b:?} power {power:?}")
            };
            for i in 0..3 {
                for j in 0..3 {
                    stats.record_scaled(
                        jet_ab.derivative(&alpha::<6>(&[i, j])).unwrap(),
                        h.h_aa[i][j],
                        scale,
                        &tag("h_aa", i, j),
                    );
                    stats.record_scaled(
                        jet_ab.derivative(&alpha::<6>(&[i, 3 + j])).unwrap(),
                        h.h_ab[i][j],
                        scale,
                        &tag("h_ab", i, j),
                    );
                    stats.record_scaled(
                        jet_ab.derivative(&alpha::<6>(&[3 + i, 3 + j])).unwrap(),
                        h.h_bb[i][j],
                        scale,
                        &tag("h_bb", i, j),
                    );
                    stats.record_scaled(
                        jet_ao.derivative(&alpha::<6>(&[i, 3 + j])).unwrap(),
                        h.h_ao[i][j],
                        scale,
                        &tag("h_ao", i, j),
                    );
                    stats.record_scaled(
                        jet_ao.derivative(&alpha::<6>(&[3 + i, 3 + j])).unwrap(),
                        h.h_oo[i][j],
                        scale,
                        &tag("h_oo", i, j),
                    );
                    stats.record_scaled(
                        jet_bo.derivative(&alpha::<6>(&[i, 3 + j])).unwrap(),
                        h.h_bo[i][j],
                        scale,
                        &tag("h_bo", i, j),
                    );
                }
            }
        }
    }
    stats.finish(
        "the generic overlap value path gate2 primitive moment order 2",
        1.0e-12,
    );
}

/// A `ShellBasis` carrying only what the scaled-block routes read: angular
/// momentum, center, H0 exponents and the per-element diatomic channels.
fn shell_fixture(
    angular_momentum: usize,
    center: [f64; 3],
    exponents: Vec<f64>,
    coefficients: Vec<f64>,
    diatomic_channels: [f64; 3],
) -> ShellBasis {
    let response = QvszpCoefficientResponse {
        qeff: 0.0,
        dqeff_dq: 0.0,
        dqeff_dcn: 0.0,
        raw: coefficients.clone(),
        coeff: coefficients.clone(),
        dcoeff_dqeff: vec![0.0; coefficients.len()],
        dcoeff_dq: vec![0.0; coefficients.len()],
        dcoeff_dcn: vec![0.0; coefficients.len()],
    };
    ShellBasis {
        atom_index: 0,
        atomic_number: 6,
        shell0: 0,
        angular_momentum,
        center,
        exponents: exponents.clone(),
        coefficients: coefficients.clone(),
        response: response.clone(),
        second_response: None,
        h0_exponents: exponents,
        h0_response: response,
        h0_second_response: None,
        ao_offset: 0,
        ao_count: 2 * angular_momentum + 1,
        h0_shell: EhtShell {
            atom: 0,
            angular_momentum,
            level: -0.5,
            wolfsberg: 1.0,
            shpoly_element: 0.0,
            shpoly_shell: 0.0,
            covalent_radius: 1.0,
            hamiltonian_scale: 1.0,
        },
        shell_level_derivative_factor: 0.0,
        reference_occupation: 1.0,
        diatomic_channels,
    }
}

/// The Jet-valued projector-scaled spherical block with the LEFT center seeded
/// (`bond = A − B`, `B` frozen — exactly what `scaled_block_center_hessian`
/// differentiates).
fn scaled_block_jet(
    left: &ShellBasis,
    right: &ShellBasis,
    cl: &[f64],
    cr: &[f64],
    scales: DiatomicChannelScales,
    a: [Jet3x4; 3],
) -> Vec<Vec<Jet3x4>> {
    let lf = contracted_functions_jet::<Jet3x4>(left.angular_momentum, a, &left.h0_exponents, cl);
    let rf = contracted_functions_jet::<Jet3x4>(
        right.angular_momentum,
        constant_center(right.center),
        &right.h0_exponents,
        cr,
    );
    let cart = cartesian_block(&lf, &rf);
    let sph = spherical_block(&cart, left.angular_momentum, right.angular_momentum);
    let bond = [
        a[0] - right.center[0],
        a[1] - right.center[1],
        a[2] - right.center[2],
    ];
    scaled_block_value_projector_form(
        &sph,
        left.angular_momentum,
        right.angular_momentum,
        bond,
        scales,
    )
}

#[test]
fn gate2_scaled_block_center_hessian() {
    let mut stats = GateStats::new();
    let mut first = GateStats::new();
    for (la, lb) in [(1usize, 2usize), (2, 2), (0, 1), (2, 0), (1, 1)] {
        let cl = vec![0.6, 0.5];
        let cr = vec![0.7, 0.4];
        let left = shell_fixture(
            la,
            CENTER_A,
            vec![0.9, 0.35],
            cl.clone(),
            [1.31, 0.78, 1.44],
        );
        let right = shell_fixture(
            lb,
            CENTER_B,
            vec![1.1, 0.28],
            cr.clone(),
            [1.42, 0.65, 1.72],
        );
        let scales = pair_diatomic_scales(&left, &right, DiatomicChannelScales::default());
        assert!(
            !scales.is_unit(),
            "fixture channel scales collapsed to unity - the sandwich would be inert"
        );
        let reference = scaled_block_center_hessian(&left, &right, &cl, &cr).expect("reference");
        let seeded = seed3(&[CENTER_A], 0);
        let jet = scaled_block_jet(&left, &right, &cl, &cr, scales, seeded[0]);

        let mut scale = 0.0_f64;
        for row in reference.iter() {
            for m in row.iter() {
                for i in 0..m.nrows() {
                    for j in 0..m.ncols() {
                        scale = scale.max(m[(i, j)].abs());
                    }
                }
            }
        }
        for (a_axis, row) in reference.iter().enumerate() {
            for (b_axis, m) in row.iter().enumerate() {
                for i in 0..m.nrows() {
                    for j in 0..m.ncols() {
                        stats.record_scaled(
                            jet[i][j]
                                .derivative(&alpha::<3>(&[a_axis, b_axis]))
                                .unwrap(),
                            m[(i, j)],
                            scale,
                            &format!("d2S~[{i}][{j}]/dA_{a_axis}dA_{b_axis} (la={la}, lb={lb})"),
                        );
                    }
                }
            }
        }

        // Order 1 on the SAME object: the axis-parallel projector branch of the
        // production first derivative is compared separately (gate 5); here the
        // value block itself is pinned against the production scaled overlap.
        let lf = contracted_functions_jet::<f64>(la, CENTER_A, &left.h0_exponents, &cl);
        let rf = contracted_functions_jet::<f64>(lb, CENTER_B, &right.h0_exponents, &cr);
        let cart = rows_to_matrix(&cartesian_block(&lf, &rf));
        let production = crate::formula::diatomic::diatomic_frame_scaled_overlap(
            &cart,
            la,
            lb,
            bond_of(CENTER_A, CENTER_B),
            scales,
        )
        .expect("production scaled block");
        let value_scale = (0..production.nrows())
            .flat_map(|i| (0..production.ncols()).map(move |j| (i, j)))
            .fold(0.0_f64, |m, (i, j)| m.max(production[(i, j)].abs()));
        for i in 0..production.nrows() {
            for j in 0..production.ncols() {
                first.record_scaled(
                    jet[i][j].value(),
                    production[(i, j)],
                    value_scale,
                    &format!("S~[{i}][{j}] (la={la}, lb={lb})"),
                );
            }
        }
    }
    stats.finish(
        "the generic overlap value path gate2 scaled_block_center_hessian",
        1.0e-12,
    );
    // The projector form and the harmonic-transform production form agree only
    // up to the analytically-vanishing m-mismatched local elements, which is a
    // roundoff-level (not machine-epsilon-level) statement - the same 1e-11
    // absolute budget the existing value gate in
    // `hessian::scaled_overlap_analytic` uses.
    first.finish(
        "the generic overlap value path gate2 S~ value vs production transform",
        1.0e-11,
    );
}

fn bond_of(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[test]
fn gate2_real_parameter_table_shell_pair() {
    // A real q-vSZP shell pair straight out of the shipped tables (as
    // `qvszp_slice` does): oxygen shell 0 against carbon shell 1.
    let store = ParameterStore::from_path("data/parameters").expect("parameters");
    let view = store.gxtb();
    let shell = |z: u8, shell0: usize| -> (usize, Vec<f64>, Vec<f64>) {
        let angular = usize::try_from(view.qvszp_ang_shell(z, shell0).expect("angular"))
            .expect("non-negative angular momentum");
        let n_prim = view.qvszp_n_prim(z, shell0).expect("primitive count");
        assert!(n_prim >= 2, "fixture needs a contracted shell");
        let mut exponents = Vec::with_capacity(n_prim);
        let mut coefficients = Vec::with_capacity(n_prim);
        for primitive in 0..n_prim {
            exponents.push(view.qvszp_exponent(z, shell0, primitive).expect("exponent"));
            coefficients.push(
                view.qvszp_coefficient(z, shell0, primitive)
                    .expect("coefficient"),
            );
        }
        (angular, exponents, coefficients)
    };
    // A p x d pair: the largest spherical block the generic overlap value path scope reaches, on real
    // exponents/coefficients rather than the synthetic fixture.
    let (la, ea, ca) = shell(8, 1);
    let (lb, eb, cb) = shell(26, 2);
    assert!(
        la >= 1 && lb >= 1,
        "real-table fixture collapsed to s shells (la={la}, lb={lb})"
    );

    // Bit identity of the contracted wrappers on the real shells.
    let lf64 = contracted_functions_jet::<f64>(la, CENTER_A, &ea, &ca);
    let rf64 = contracted_functions_jet::<f64>(lb, CENTER_B, &eb, &cb);
    for l in &lf64 {
        for r in &rf64 {
            let new = overlap_cgto::<f64>(l, r).expect("overlap");
            let old = legacy::overlap_cgto(l, r).expect("legacy overlap");
            assert_eq!(
                new.to_bits(),
                old.to_bits(),
                "real-table overlap_cgto bits differ"
            );
        }
    }

    let seeded = seed6(&[CENTER_A, CENTER_B], [0, 1]);
    let lf = contracted_functions_jet::<Jet6x3>(la, seeded[0], &ea, &ca);
    let rf = contracted_functions_jet::<Jet6x3>(lb, seeded[1], &eb, &cb);
    let cart = cartesian_block(&lf, &rf);
    let sph = spherical_block(&cart, la, lb);

    let (ref_cart, ref_dcart) =
        cartesian_overlap_block_derivs_wrt_a(&lf64, &rf64).expect("contracted reference");
    let (sph_aa, sph_ab) =
        raw_block_deriv2_wrt_centers_from_functions(&lf64, &rf64, la, lb).expect("second order");
    let ref_sph = spherical_overlap_from_cartesian(&ref_cart, la, lb).expect("spherical");
    let ref_dsph: Vec<Matrix> = ref_dcart
        .iter()
        .map(|m| spherical_overlap_from_cartesian(m, la, lb).expect("spherical derivative"))
        .collect();

    let mut value = GateStats::new();
    let mut first = GateStats::new();
    let mut second = GateStats::new();
    let value_scale = matrix_max(&ref_sph);
    let first_scale = ref_dsph.iter().fold(0.0_f64, |m, x| m.max(matrix_max(x)));
    let second_scale = sph_aa
        .iter()
        .chain(sph_ab.iter())
        .fold(0.0_f64, |m, x| m.max(matrix_max(x)));

    for i in 0..ref_sph.nrows() {
        for j in 0..ref_sph.ncols() {
            value.record_scaled(
                sph[i][j].value(),
                ref_sph[(i, j)],
                value_scale,
                &format!("real S[{i}][{j}]"),
            );
            for axis in 0..3 {
                first.record_scaled(
                    sph[i][j].derivative(&alpha::<6>(&[axis])).unwrap(),
                    ref_dsph[axis][(i, j)],
                    first_scale,
                    &format!("real dS[{i}][{j}]/dA_{axis}"),
                );
            }
            for a_axis in 0..3 {
                for b_axis in 0..3 {
                    second.record_scaled(
                        sph[i][j]
                            .derivative(&alpha::<6>(&[a_axis, b_axis]))
                            .unwrap(),
                        sph_aa[3 * a_axis + b_axis][(i, j)],
                        second_scale,
                        &format!("real d2S[{i}][{j}]/dA_{a_axis}dA_{b_axis}"),
                    );
                    second.record_scaled(
                        sph[i][j]
                            .derivative(&alpha::<6>(&[a_axis, 3 + b_axis]))
                            .unwrap(),
                        sph_ab[3 * a_axis + b_axis][(i, j)],
                        second_scale,
                        &format!("real d2S[{i}][{j}]/dA_{a_axis}dB_{b_axis}"),
                    );
                }
            }
        }
    }
    value.finish(
        "the generic overlap value path gate2 real shell pair value",
        1.0e-13,
    );
    first.finish(
        "the generic overlap value path gate2 real shell pair order 1",
        1.0e-12,
    );
    second.finish(
        "the generic overlap value path gate2 real shell pair order 2",
        1.0e-12,
    );
    println!(
        "the generic overlap value path gate2 real shell pair: la={la} (O shell 1), lb={lb} (Fe shell 2)"
    );
}

fn matrix_max(m: &Matrix) -> f64 {
    let mut out = 0.0_f64;
    for i in 0..m.nrows() {
        for j in 0..m.ncols() {
            out = out.max(m[(i, j)].abs());
        }
    }
    out
}

// ---------------------------------------------------------------------------
// Gate 3 — orders 3 and 4 vs Richardson-arbitrated FD of the hand-written
// second derivatives (design §1.6(d))
// ---------------------------------------------------------------------------

/// Inner stencil step; the base geometry sits 2.5 bohr apart with exponents
/// `O(1)`, so the analytic second derivative is smooth on this scale and the
/// largest total reach (`H_INNER + H_OUTER = 0.08`) never approaches any guard.
/// Measured: at `H_INNER = 2e-2` / `H_OUTER = 6e-2` the fourth-order gate lands
/// at `1.6e-5`, i.e. the `O(h_outer⁴)` truncation of the OUTER Richardson pass
/// alone exceeds the 1e-5 budget. Halving both steps divides that truncation by
/// 16 while the round-off floor (`eps / (h_inner·h_outer) ≈ 3e-13` absolute)
/// stays four orders below the tolerance.
const H_INNER: f64 = 1.0e-2;
/// Outer stencil step of the nested (fourth-order) arbitration.
const H_OUTER: f64 = 3.0e-2;

#[test]
fn gate3_orders_three_and_four_match_richardson() {
    let seeded = seed6(&[CENTER_A, CENTER_B], [0, 1]);
    let (a6, b6) = (seeded[0], seeded[1]);
    // Fourth order lives on the single-center `Jet3x4`; the two-center Jet only
    // has to reach the mixed THIRD derivatives (see the `Jet6x3` note above).
    let a3 = seed3(&[CENTER_A], 0)[0];
    let mut third = GateStats::new();
    let mut fourth = GateStats::new();
    let mut ratio_min = f64::INFINITY;
    let mut ratio_max = f64::NEG_INFINITY;

    for (angular_a, angular_b) in ANGULAR_PAIRS {
        let pa = primitive_a(angular_a);
        let pb = primitive_b(angular_b);
        let jet = primitive_overlap(
            lift_primitive::<Jet6x3>(pa),
            a6,
            lift_primitive::<Jet6x3>(pb),
            b6,
        )
        .expect("Jet primitive overlap");
        let jet_a = primitive_overlap(
            lift_primitive::<Jet3x4>(pa),
            a3,
            lift_primitive::<Jet3x4>(pb),
            constant_center(CENTER_B),
        )
        .expect("single-center Jet primitive overlap");

        // The analytic SECOND derivative at a displaced left center: the root of
        // every stencil below (never a Jet against a Jet).
        let hessian_at = |displacement: [f64; 3]| {
            let center = [
                CENTER_A[0] + displacement[0],
                CENTER_A[1] + displacement[1],
                CENTER_A[2] + displacement[2],
            ];
            primitive_overlap_deriv2_center(pa, center, pb, CENTER_B).expect("displaced Hessian")
        };
        let h_aa_at = |displacement: [f64; 3], j: usize, k: usize| hessian_at(displacement).0[j][k];
        let h_ab_at = |displacement: [f64; 3], j: usize, k: usize| hessian_at(displacement).1[j][k];
        let shift = |axis: usize, t: f64| {
            let mut d = [0.0; 3];
            d[axis] = t;
            d
        };
        let shift2 = |axis_a: usize, ta: f64, axis_b: usize, tb: f64| {
            let mut d = [0.0; 3];
            d[axis_a] += ta;
            d[axis_b] += tb;
            d
        };

        let (h_aa, h_ab) =
            primitive_overlap_deriv2_center(pa, CENTER_A, pb, CENTER_B).expect("base Hessian");
        let scale = block_scale3(&[&h_aa, &h_ab]);

        // --- order 3, pure A and mixed A/B
        for (i, j, k) in [(0usize, 0usize, 0usize), (0, 1, 2), (1, 1, 2), (2, 0, 1)] {
            let (value, ratio) = arbitrate(
                &format!("d3S/dA_{i}dA_{j}dA_{k} {angular_a:?}/{angular_b:?}"),
                |t| h_aa_at(shift(i, t), j, k),
                H_INNER,
            );
            third.record_scaled(
                jet.derivative(&alpha::<6>(&[i, j, k])).unwrap(),
                value,
                scale,
                &format!("d3S/dA_{i}dA_{j}dA_{k} {angular_a:?}/{angular_b:?}"),
            );
            ratio_min = ratio_min.min(ratio);
            ratio_max = ratio_max.max(ratio);

            let (value, ratio) = arbitrate(
                &format!("d3S/dA_{i}dA_{j}dB_{k} {angular_a:?}/{angular_b:?}"),
                |t| h_ab_at(shift(i, t), j, k),
                H_INNER,
            );
            third.record_scaled(
                jet.derivative(&alpha::<6>(&[i, j, 3 + k])).unwrap(),
                value,
                scale,
                &format!("d3S/dA_{i}dA_{j}dB_{k} {angular_a:?}/{angular_b:?}"),
            );
            ratio_min = ratio_min.min(ratio);
            ratio_max = ratio_max.max(ratio);
        }

        // --- order 4: a second Richardson pass over the arbitrated third
        //     derivative. Both levels are arbitrated and the root is still the
        //     hand-written analytic second derivative.
        for (i, j, k, l) in [
            (0usize, 0usize, 1usize, 2usize),
            (0, 1, 1, 2),
            (1, 2, 0, 0),
            (2, 2, 2, 2),
        ] {
            let name = format!("d4S/dA_{i}dA_{j}dA_{k}dA_{l} {angular_a:?}/{angular_b:?}");
            let inner = |xi: f64| {
                arbitrate(
                    &format!("inner {name}"),
                    |t| h_aa_at(shift2(i, xi, j, t), k, l),
                    H_INNER,
                )
                .0
            };
            let (value, ratio) = arbitrate(&name, inner, H_OUTER);
            fourth.record_scaled(
                jet_a.derivative(&alpha::<3>(&[i, j, k, l])).unwrap(),
                value,
                scale,
                &name,
            );
            ratio_min = ratio_min.min(ratio);
            ratio_max = ratio_max.max(ratio);
        }
    }
    assert!(
        (3.5..=4.5).contains(&ratio_min) && (3.5..=4.5).contains(&ratio_max),
        "Richardson ratios [{ratio_min}, {ratio_max}] left the arbitration window"
    );
    third.finish("the generic overlap value path gate3 order 3", 1.0e-7);
    fourth.finish("the generic overlap value path gate3 order 4", 1.0e-5);
    println!(
        "the generic overlap value path gate3 Richardson ratios in [{ratio_min}, {ratio_max}]"
    );
}

// ---------------------------------------------------------------------------
// Gate 4 — all 16 mixed subsets vs the nested-Dual cross engine (design §1.6(a))
// ---------------------------------------------------------------------------

/// Four generic (non-axis, non-parallel) seed directions: two on each center,
/// so every subset of size <= 4 mixes the two centers.
const CROSS_DIRECTIONS: [(usize, [f64; 3]); 4] = [
    (0, [0.70, -0.30, 0.55]),
    (0, [-0.25, 0.80, 0.40]),
    (1, [0.35, 0.62, -0.71]),
    (1, [0.90, -0.15, 0.28]),
];

#[test]
fn gate4_mixed_subsets_match_nested_dual() {
    let dirs: Vec<Direction> = CROSS_DIRECTIONS
        .iter()
        .map(|&(atom, v)| {
            let mut pattern = vec![[0.0; 3]; 2];
            pattern[atom] = v;
            Direction::Cartesian(pattern)
        })
        .collect();
    let seeded = seed::seed::<4, 4, 70>(&[CENTER_A, CENTER_B], None, &dirs)
        .expect("four-direction seed")
        .positions;

    // The same seed, built independently for the nested dual engine: nesting
    // level `d` carries the tangent of direction `d`, matching `Jet::seeded`.
    let dual_center = |base: [f64; 3], atom: usize| -> [Dual4; 3] {
        std::array::from_fn(|axis| {
            let mut x = <Dual4 as Scalar>::from_f64(base[axis]);
            for (level, &(a, v)) in CROSS_DIRECTIONS.iter().enumerate() {
                if a == atom {
                    x += Dual4::seed(0.0, level) * v[axis];
                }
            }
            x
        })
    };
    let dual_a = dual_center(CENTER_A, 0);
    let dual_b = dual_center(CENTER_B, 1);

    let mut stats = GateStats::new();
    let mut largest_top = 0.0_f64;
    for (angular_a, angular_b) in ANGULAR_PAIRS {
        let pa = primitive_a(angular_a);
        let pb = primitive_b(angular_b);
        let jet = primitive_overlap(
            lift_primitive::<Jet4x4>(pa),
            seeded[0],
            lift_primitive::<Jet4x4>(pb),
            seeded[1],
        )
        .expect("Jet4x4 overlap");
        let dual = primitive_overlap(
            lift_primitive::<Dual4>(pa),
            dual_a,
            lift_primitive::<Dual4>(pb),
            dual_b,
        )
        .expect("nested dual overlap");

        // Scale: the largest of the 16 subset components at this angular pair.
        let mut scale = 0.0_f64;
        for mask in 0..16u32 {
            scale = scale.max(dual.component(mask).abs());
        }
        for mask in 0..16u32 {
            let directions: Vec<usize> = (0..4).filter(|d| mask >> d & 1 == 1).collect();
            stats.record_scaled(
                jet.derivative(&alpha::<4>(&directions)).unwrap(),
                dual.component(mask),
                scale,
                &format!("subset {mask:04b} {angular_a:?}/{angular_b:?}"),
            );
        }
        largest_top = largest_top.max(dual.component(0b1111).abs());
    }
    assert!(
        largest_top >= NON_VACUITY_FLOOR,
        "the (1,1,1,1) mixed derivative vanished on every angular pair \
         ({largest_top:e}) - the fixture is symmetric"
    );
    stats.finish(
        "the generic overlap value path gate4 Jet vs nested Dual",
        1.0e-13,
    );
    println!("the generic overlap value path gate4 largest (1,1,1,1) component = {largest_top:e}");
}

// ---------------------------------------------------------------------------
// Gate 5 — axis-parallel coupling (design §1.3 (the generic overlap value path) "axis-parallel coupling")
// ---------------------------------------------------------------------------

/// Exactly axis-parallel and near-axis bonds. Both value and derivative
/// paths are smooth projector polynomials in `u = bond/r`; the production
/// derivative no longer chooses a formula using an angular threshold.
/// Stencil step of the projector value FD. Small enough that the Richardson
/// truncation `O(h⁴·P⁽⁵⁾)` is `~1e-11` absolute and large enough that the
/// round-off floor `eps/h` stays at `~2e-14`.
const PROJECTOR_STEP: f64 = 5.0e-3;

/// Fraction of the block scale below which a projector derivative is treated as
/// unresolvable by the finite difference (see the branch in gate 5).
const FD_RESOLVABLE: f64 = 1.0e-6;

fn axis_parallel_fixtures() -> [([f64; 3], &'static str); 2] {
    [
        ([0.0, 0.0, 2.4], "projector branch (xy/r = 0)"),
        ([1.0e-9, 0.0, 2.4], "projector derivative (xy/r = 4.17e-10)"),
    ]
}

#[test]
fn gate5_axis_parallel_projector_value_path() {
    let mut stats = GateStats::new();
    let mut ratio_min = f64::INFINITY;
    let mut ratio_max = f64::NEG_INFINITY;
    let mut nontrivial = 0usize;
    let mut trivial_checked = 0usize;

    for (bond, branch) in axis_parallel_fixtures() {
        let xy = (bond[0] * bond[0] + bond[1] * bond[1]).sqrt();
        let r = (bond[0] * bond[0] + bond[1] * bond[1] + bond[2] * bond[2]).sqrt();
        println!(
            "the generic overlap value path gate5 bond {bond:?}: xy/r = {:e} -> {branch}",
            xy / r
        );
        assert!(r > 1.9, "fixture must stay far from the r = 0 singularity");

        // Seed the BOND itself (three Cartesian directions on a single "atom").
        let seeded = seed3(&[bond], 0);
        let bond_jet = seeded[0];
        for l in 1..=2usize {
            let jet = channel_projectors_value::<Jet3x4>(l, bond_jet).expect("Jet projectors");
            let n = 2 * l + 1;
            // Scale: the largest first derivative anywhere in this l-block.
            let mut scale = 0.0_f64;
            for channel in &jet {
                for row in channel.iter().take(n) {
                    for entry in row.iter().take(n) {
                        for axis in 0..3 {
                            scale =
                                scale.max(entry.derivative(&alpha::<3>(&[axis])).unwrap().abs());
                        }
                    }
                }
            }
            assert!(
                scale >= NON_VACUITY_FLOOR,
                "l={l} at bond {bond:?}: every projector derivative vanished \
                 ({scale:e}) - the comparison would be vacuous"
            );
            for (c, channel) in jet.iter().enumerate() {
                for (i, row) in channel.iter().enumerate().take(n) {
                    for (j, entry) in row.iter().enumerate().take(n) {
                        for axis in 0..3 {
                            let analytic = entry.derivative(&alpha::<3>(&[axis])).unwrap();
                            let name =
                                format!("dP_{c}[{i}][{j}]/db_{axis} at l={l}, bond {bond:?}");
                            if analytic.abs() > FD_RESOLVABLE * scale {
                                let (value, ratio) = arbitrate(
                                    &name,
                                    |t| projector_entry(l, bond, axis, t, c, i, j),
                                    PROJECTOR_STEP,
                                );
                                stats.record_scaled(analytic, value, scale, &name);
                                ratio_min = ratio_min.min(ratio);
                                ratio_max = ratio_max.max(ratio);
                                nontrivial += 1;
                            } else {
                                // Below the finite difference's OWN resolution.
                                // Two families land here, both peculiar to an
                                // (almost) axis-parallel bond: entries that are
                                // exactly EVEN in the transverse components, so
                                // every central difference is exactly zero and
                                // the convergence ratio is 0/0; and entries
                                // whose derivative is `O(1e-9)` of the block
                                // (the `1e-9`-off-axis fixture), where the three
                                // differences agree to round-off and the ratio
                                // is pure noise. The RATIO carries no
                                // information in either case, but the Richardson
                                // EXTRAPOLATION still does — it cancels the
                                // `O(h²)` term that dominates an even entry's
                                // central difference — so the comparison is
                                // made against it without the arbitration.
                                let central = |step: f64| {
                                    (projector_entry(l, bond, axis, step, c, i, j)
                                        - projector_entry(l, bond, axis, -step, c, i, j))
                                        / (2.0 * step)
                                };
                                let d_h = central(PROJECTOR_STEP);
                                let d_h2 = central(0.5 * PROJECTOR_STEP);
                                stats.record_scaled(
                                    analytic,
                                    (4.0 * d_h2 - d_h) / 3.0,
                                    scale,
                                    &name,
                                );
                                trivial_checked += 1;
                            }
                        }
                    }
                }
            }
        }
    }
    assert!(
        nontrivial >= 40,
        "only {nontrivial} non-trivial projector derivatives were arbitrated"
    );
    assert!(
        (3.5..=4.5).contains(&ratio_min) && (3.5..=4.5).contains(&ratio_max),
        "Richardson ratios [{ratio_min}, {ratio_max}] left the arbitration window"
    );
    stats.finish(
        "the generic overlap value path gate5 projector value FD",
        1.0e-8,
    );
    println!(
        "the generic overlap value path gate5: {nontrivial} ratio-arbitrated, {trivial_checked} below the FD resolution \
         (even/near-zero entries), ratios in [{ratio_min}, {ratio_max}]"
    );
}

/// One projector entry at `bond` displaced by `t` along `axis` (the FD root of
/// gate 5).
fn projector_entry(
    l: usize,
    bond: [f64; 3],
    axis: usize,
    t: f64,
    channel: usize,
    i: usize,
    j: usize,
) -> f64 {
    let mut displaced = bond;
    displaced[axis] += t;
    channel_projectors_value::<f64>(l, displaced).expect("projectors")[channel][i][j]
}

#[test]
fn gate5_axis_parallel_scaled_first_derivative_matches_production() {
    // On the EXACTLY axis-parallel bond the production first derivative takes
    // the gauge-free projector branch, so this is a like-for-like order-1 gate
    // against `diatomic_frame_scaled_overlap_derivs`.
    let scales = gate_scales();
    let bond = [0.0, 0.0, 2.4];
    let center_a = [0.3, -0.2, 0.5];
    let center_b = [
        center_a[0] - bond[0],
        center_a[1] - bond[1],
        center_a[2] - bond[2],
    ];
    let mut stats = GateStats::new();
    for (la, lb) in [(1usize, 2usize), (2, 2), (0, 1), (2, 0)] {
        let lf64 = contracted_functions_jet::<f64>(la, center_a, &[0.9, 0.35], &[0.6, 0.5]);
        let rf64 = contracted_functions_jet::<f64>(lb, center_b, &[1.1, 0.28], &[0.7, 0.4]);
        let (cart, dcart) =
            cartesian_overlap_block_derivs_wrt_a(&lf64, &rf64).expect("cartesian derivatives");
        let (_, analytic) =
            diatomic_frame_scaled_overlap_derivs(&cart, &dcart, la, lb, bond, scales)
                .expect("production derivatives");

        let seeded = seed3(&[center_a], 0);
        let a = seeded[0];
        let lf = contracted_functions_jet::<Jet3x4>(la, a, &[0.9, 0.35], &[0.6, 0.5]);
        let rf = contracted_functions_jet::<Jet3x4>(
            lb,
            constant_center(center_b),
            &[1.1, 0.28],
            &[0.7, 0.4],
        );
        let sph = spherical_block(&cartesian_block(&lf, &rf), la, lb);
        let bond_jet = [a[0] - center_b[0], a[1] - center_b[1], a[2] - center_b[2]];
        let jet = scaled_block_value_projector_form(&sph, la, lb, bond_jet, scales);

        let scale = analytic
            .iter()
            .fold(0.0_f64, |m, matrix| m.max(matrix_max(matrix)));
        for (axis, matrix) in analytic.iter().enumerate() {
            for i in 0..matrix.nrows() {
                for j in 0..matrix.ncols() {
                    stats.record_scaled(
                        jet[i][j].derivative(&alpha::<3>(&[axis])).unwrap(),
                        matrix[(i, j)],
                        scale,
                        &format!("dS~[{i}][{j}]/dA_{axis} (la={la}, lb={lb})"),
                    );
                }
            }
        }
    }
    stats.finish(
        "the generic overlap value path gate5 diatomic_frame_scaled_overlap_derivs (axis-parallel branch)",
        1.0e-12,
    );
}

// ---------------------------------------------------------------------------
// Gate 6 — translation invariance (identity gate, orders 1-4)
// ---------------------------------------------------------------------------

#[test]
fn gate6_translation_invariance_orders_one_to_four() {
    // Three directions, each translating EVERY center simultaneously: a
    // two-center integral depends only on `A − B`, so every coefficient of
    // total degree >= 1 must vanish. This is `∂_A + ∂_B = 0` at all four
    // orders in one read-out.
    let translation_dirs: Vec<Direction> = (0..3)
        .map(|axis| {
            let mut pattern = vec![[0.0; 3]; 3];
            for atom in pattern.iter_mut() {
                atom[axis] = 1.0;
            }
            Direction::Cartesian(pattern)
        })
        .collect();
    let geometry = [CENTER_A, CENTER_B, MOMENT_ORIGIN];
    let translated = seed::seed::<3, 4, 35>(&geometry, None, &translation_dirs)
        .expect("translation seed")
        .positions;
    // The reference magnitudes come from the SAME quantity differentiated with
    // respect to A alone, so the residual is measured against a real derivative
    // of the same order rather than against zero.
    let moved_a = seed3(&geometry, 0);

    let mut worst = 0.0_f64;
    let mut checked = 0usize;
    let mut smallest_scale = f64::INFINITY;

    for (angular_a, angular_b) in ANGULAR_PAIRS {
        let pa = lift_primitive::<Jet3x4>(primitive_a(angular_a));
        let pb = lift_primitive::<Jet3x4>(primitive_b(angular_b));
        let invariant =
            primitive_overlap(pa, translated[0], pb, translated[1]).expect("translated overlap");
        let reference = primitive_overlap(pa, moved_a[0], pb, constant_center(CENTER_B))
            .expect("A-derivative overlap");
        check_invariance(
            &invariant,
            &reference,
            &format!("overlap {angular_a:?}/{angular_b:?}"),
            &mut worst,
            &mut checked,
            &mut smallest_scale,
        );

        for power in MOMENT_POWERS {
            // The moment is invariant only when the ORIGIN translates too - it
            // is seeded as atom 2 of the same geometry.
            let invariant =
                primitive_moment(pa, translated[0], pb, translated[1], translated[2], power)
                    .expect("translated moment");
            let reference = primitive_moment(
                pa,
                moved_a[0],
                pb,
                constant_center(CENTER_B),
                constant_center(MOMENT_ORIGIN),
                power,
            )
            .expect("A-derivative moment");
            check_invariance(
                &invariant,
                &reference,
                &format!("moment {angular_a:?}/{angular_b:?} power {power:?}"),
                &mut worst,
                &mut checked,
                &mut smallest_scale,
            );
        }
    }
    assert!(
        worst <= 1.0e-13,
        "translation invariance residual {worst:e} exceeds 1e-13 ({checked} coefficients)"
    );
    println!(
        "the generic overlap value path gate6 translation invariance: worst {worst:e} over {checked} coefficients \
         (smallest order scale {smallest_scale:e})"
    );
}

/// Every coefficient of `invariant` above degree 0 must vanish, measured
/// against the largest derivative of the SAME total degree in `reference`.
fn check_invariance(
    invariant: &Jet3x4,
    reference: &Jet3x4,
    what: &str,
    worst: &mut f64,
    checked: &mut usize,
    smallest_scale: &mut f64,
) {
    for order in 1..=4u8 {
        let mut scale = 0.0_f64;
        for multi in Jet3x4::MULTI_INDEX.iter() {
            if multi.iter().sum::<u8>() == order {
                scale = scale.max(reference.derivative(multi).unwrap().abs());
            }
        }
        assert!(
            scale >= NON_VACUITY_FLOOR,
            "{what}: no order-{order} derivative exceeded the non-vacuity floor \
             ({scale:e}) - the identity would be vacuous"
        );
        *smallest_scale = smallest_scale.min(scale);
        for multi in Jet3x4::MULTI_INDEX.iter() {
            if multi.iter().sum::<u8>() != order {
                continue;
            }
            let residual = invariant.derivative(multi).unwrap().abs() / scale;
            assert!(
                residual.is_finite(),
                "{what}: non-finite translation residual at {multi:?}"
            );
            *worst = worst.max(residual);
            *checked += 1;
        }
    }
}

// ---------------------------------------------------------------------------
// Gate 7 — rotational covariance of a p-p block at first order
// ---------------------------------------------------------------------------

/// A fixed generic rotation (three elementary rotations, no axis preserved).
fn rotation() -> [[f64; 3]; 3] {
    let rz = |t: f64| {
        [
            [t.cos(), -t.sin(), 0.0],
            [t.sin(), t.cos(), 0.0],
            [0.0, 0.0, 1.0],
        ]
    };
    let ry = |t: f64| {
        [
            [t.cos(), 0.0, t.sin()],
            [0.0, 1.0, 0.0],
            [-t.sin(), 0.0, t.cos()],
        ]
    };
    let rx = |t: f64| {
        [
            [1.0, 0.0, 0.0],
            [0.0, t.cos(), -t.sin()],
            [0.0, t.sin(), t.cos()],
        ]
    };
    mat3(&mat3(&rz(0.37), &ry(-0.81)), &rx(1.13))
}

fn mat3(a: &[[f64; 3]; 3], b: &[[f64; 3]; 3]) -> [[f64; 3]; 3] {
    std::array::from_fn(|i| {
        std::array::from_fn(|j| {
            let mut acc = 0.0;
            for k in 0..3 {
                acc += a[i][k] * b[k][j];
            }
            acc
        })
    })
}

fn apply(r: &[[f64; 3]; 3], v: [f64; 3]) -> [f64; 3] {
    std::array::from_fn(|i| r[i][0] * v[0] + r[i][1] * v[1] + r[i][2] * v[2])
}

#[test]
fn gate7_rotational_covariance_of_a_pp_block() {
    let r = rotation();
    // Orthogonality of the fixture rotation.
    for i in 0..3 {
        for j in 0..3 {
            let mut dot = 0.0;
            for k in 0..3 {
                dot += r[k][i] * r[k][j];
            }
            let expected = if i == j { 1.0 } else { 0.0 };
            assert!(
                (dot - expected).abs() <= 1.0e-15,
                "fixture rotation is not orthogonal ({i},{j}): {dot}"
            );
        }
    }
    // Wigner block of the p shell: the tblite spherical order is
    // `[py, pz, px]`, i.e. lab components `[y, z, x]`, so `D_ij = R_{m(i)m(j)}`.
    let map = [1usize, 2, 0];
    let d: [[f64; 3]; 3] = std::array::from_fn(|i| std::array::from_fn(|j| r[map[i]][map[j]]));

    let exponents = [0.83, 0.29];
    let coefficients = [0.62, -0.41];
    let block = |a: [f64; 3], b: [f64; 3]| -> Vec<Vec<f64>> {
        let lf = contracted_functions_jet::<f64>(1, a, &exponents, &coefficients);
        let rf = contracted_functions_jet::<f64>(1, b, &exponents, &coefficients);
        spherical_block(&cartesian_block(&lf, &rf), 1, 1)
    };
    let jet_block = |a: [Jet3x4; 3], b: [f64; 3]| -> Vec<Vec<Jet3x4>> {
        let lf = contracted_functions_jet::<Jet3x4>(1, a, &exponents, &coefficients);
        let rf =
            contracted_functions_jet::<Jet3x4>(1, constant_center(b), &exponents, &coefficients);
        spherical_block(&cartesian_block(&lf, &rf), 1, 1)
    };

    let base = block(CENTER_A, CENTER_B);
    let rotated_a = apply(&r, CENTER_A);
    let rotated_b = apply(&r, CENTER_B);
    let rotated = block(rotated_a, rotated_b);
    let scale = base.iter().flatten().fold(0.0_f64, |m, v| m.max(v.abs()));
    assert!(
        scale >= NON_VACUITY_FLOOR,
        "the p-p block vanished ({scale:e}) - the covariance test would be vacuous"
    );

    // Order 0 validates the Wigner block itself: S(RA, RB) = D S Dᵀ.
    let mut value = GateStats::new();
    let conjugated = conjugate(&d, &base);
    for i in 0..3 {
        for j in 0..3 {
            value.record_scaled(
                rotated[i][j],
                conjugated[i][j],
                scale,
                &format!("S(RA,RB)[{i}][{j}]"),
            );
        }
    }
    value.finish(
        "the generic overlap value path gate7 p-p value covariance",
        1.0e-13,
    );

    // Order 1: Σ_i R_ij ∂_i S|_(RA,RB) = D (∂_j S|_(A,B)) Dᵀ.
    let base_jet = jet_block(seed3(&[CENTER_A], 0)[0], CENTER_B);
    let rotated_jet = jet_block(seed3(&[rotated_a], 0)[0], rotated_b);
    let gradient = |b: &[Vec<Jet3x4>], axis: usize| -> Vec<Vec<f64>> {
        b.iter()
            .map(|row| {
                row.iter()
                    .map(|e| e.derivative(&alpha::<3>(&[axis])).unwrap())
                    .collect()
            })
            .collect()
    };
    let mut gradient_scale = 0.0_f64;
    for axis in 0..3 {
        for v in gradient(&base_jet, axis).iter().flatten() {
            gradient_scale = gradient_scale.max(v.abs());
        }
    }
    assert!(
        gradient_scale >= NON_VACUITY_FLOOR,
        "the p-p gradient vanished ({gradient_scale:e})"
    );

    let mut first = GateStats::new();
    for j in 0..3 {
        // LHS: Σ_i R_ij ∂_i S at the rotated geometry.
        let mut lhs = vec![vec![0.0; 3]; 3];
        for i in 0..3 {
            let g = gradient(&rotated_jet, i);
            for (row, g_row) in lhs.iter_mut().zip(g.iter()) {
                for (slot, value) in row.iter_mut().zip(g_row.iter()) {
                    *slot += r[i][j] * value;
                }
            }
        }
        let rhs = conjugate(&d, &gradient(&base_jet, j));
        for (a, b) in lhs.iter().flatten().zip(rhs.iter().flatten()) {
            first.record_scaled(*a, *b, gradient_scale, &format!("Wigner order 1, j={j}"));
        }
    }
    first.finish(
        "the generic overlap value path gate7 p-p first-order covariance",
        1.0e-13,
    );
}

/// `D · M · Dᵀ` for `3x3` blocks.
fn conjugate(d: &[[f64; 3]; 3], m: &[Vec<f64>]) -> Vec<Vec<f64>> {
    let mut out = vec![vec![0.0; 3]; 3];
    for (i, out_row) in out.iter_mut().enumerate() {
        for (j, slot) in out_row.iter_mut().enumerate() {
            let mut acc = 0.0;
            for (k, m_row) in m.iter().enumerate() {
                for (l, value) in m_row.iter().enumerate() {
                    acc += d[i][k] * value * d[j][l];
                }
            }
            *slot = acc;
        }
    }
    out
}
