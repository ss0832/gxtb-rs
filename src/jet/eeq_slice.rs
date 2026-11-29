// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! the generic EEQ-BC value path verification slice: the end-to-end EEQ-BC charge response read
//! through `Jet`s (design §1.3 (the generic EEQ-BC value path), §1.4(c), §1.6).
//!
//! The chain under test is the whole implicit function: seed four Cartesian
//! directions into the atomic positions, run the genericized EEQ-BC
//! coordination/local-charge sums and the augmented KKT assembly at
//! `T = Jet4x4`, and hand the Jet-valued system to
//! [`JetLinearSolve`](super::linear::JetLinearSolve), which produces every
//! Taylor coefficient of `q(t)` order by order from ONE LU factorization of
//! the value matrix.
//!
//! Six gate families, all in the `assert!(err <= tol)` form (NaN fails), each
//! with an explicit error scale and a non-vacuity floor on the reference
//! magnitudes it actually met:
//!
//! 1. **bit identity** — the `Jet` assembly's VALUE coefficients vs the `f64`
//!    assembly (`to_bits`), and the returned charge Jets' value coefficients
//!    vs `eeqbc2025_solve`;
//! 2. **orders 1–2** vs `eeqbc2025_charge_derivatives_analytic(input, false)`
//!    and `(input, true)` — the hand-written implicit differentiation — for
//!    the molecule AND the periodic fold (which dispatches to
//!    `…_analytic_periodic` / `…_second_derivatives_analytic_periodic`);
//! 3. **orders 3–4** vs Richardson-arbitrated central differences of those
//!    hand-written SECOND derivatives (design §1.6(d): ratio in [3.5, 4.5]);
//! 4. **the `(1,1,1,1)` coefficient** vs the independent nested-`Dual4`
//!    engine, which solves the very same assembled system by direct
//!    elimination in dual arithmetic instead of by the order-by-order
//!    recursion;
//! 5. **charge conservation on every Taylor coefficient** — `Σ_A q_A(t)` is
//!    the total charge for `α = 0` and exactly zero for every `|α| ≥ 1`,
//!    because the KKT constraint row is linear and position-independent;
//! 6. **guard/consistency** — the EEQ-BC counting function is the first Jet slice
//!    `coordination::d4_erf_count` bit for bit (reconciliation), covered in
//!    `formula::eeqbc`'s own the generic EEQ-BC value path gate.
//!
//! # Error scale
//! Every family reports `|actual − reference| / max(|reference|, S)` where
//! `S` is the LARGEST reference magnitude in that family, printed with the
//! result. Scaling by the family maximum keeps a near-cancelling contraction
//! from turning a perfectly good absolute agreement into a meaningless
//! relative blow-up, while still being the ordinary relative error for the
//! entries that carry the physics. Each family additionally asserts that its
//! maximum reference clears a non-vacuity floor.

use std::cell::{Cell, RefCell};

use crate::formula::eeqbc::{
    Eeqbc2025Input, assemble_eeqbc_system, assemble_periodic_eeqbc_system, eeqbc_cn_qloc,
    eeqbc_periodic_images, eeqbc2025_charge_derivatives_analytic, eeqbc2025_solve,
    periodic_eeqbc_cn_qloc,
};
use crate::periodic::Lattice;

use super::dual::{Dual4, Nested};
use super::linear::JetLinearSolve;
use super::seed::{Direction, seed};
use super::{Jet4x4, LhsOps, Scalar, richardson_arbitrated};

/// Atoms in the fixture (water / water crystal).
const NAT: usize = 3;
/// Cartesian degrees of freedom.
const NDOF: usize = 3 * NAT;
/// Jet variables.
const DIRS: usize = 4;

/// The four Cartesian direction patterns seeded into the Jet variables
/// (Bohr per unit of the Jet variable). Direction 0 is a bare single-atom
/// axis move — so the gate also pins a plain `∂/∂R` column — and the other
/// three are dense, deliberately non-symmetric patterns that touch every atom
/// and every axis, which is what makes the mixed fourth coefficients
/// non-trivial.
const DIRECTIONS: [[[f64; 3]; NAT]; DIRS] = [
    [[1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
    [[0.0, 0.3, -0.2], [0.7, 0.0, 0.1], [-0.4, 0.2, 0.0]],
    [[0.2, -0.5, 0.4], [0.0, 0.6, -0.3], [0.1, 0.0, 0.5]],
    [[-0.3, 0.1, 0.6], [0.25, -0.4, 0.0], [0.5, 0.15, -0.2]],
];

/// [`DIRECTIONS`] flattened to the `a = 3·atom + axis` DOF indexing the
/// hand-written derivative tensors use.
fn direction_flat(d: usize) -> [f64; NDOF] {
    let mut out = [0.0; NDOF];
    for (atom, row) in DIRECTIONS[d].iter().enumerate() {
        for (axis, value) in row.iter().enumerate() {
            out[3 * atom + axis] = *value;
        }
    }
    out
}

// ---------------------------------------------------------------------------
// Fixtures
// ---------------------------------------------------------------------------

/// The standard water EEQ-BC fixture — the same geometry and
/// reference-calibrated per-atom parameters as `formula::eeqbc`'s own
/// `water_input` (that one is private to its test module). The reference
/// charges are re-asserted in gate 1, so a drift in either copy is caught.
fn water() -> Eeqbc2025Input {
    let aatoau = 1.0 / 0.529_177_210_67;
    let ang = [
        [0.0, 0.0, 0.0],
        [0.758_602, 0.0, 0.504_284],
        [-0.758_602, 0.0, 0.504_284],
    ];
    Eeqbc2025Input {
        positions: ang
            .iter()
            .map(|p| [p[0] * aatoau, p[1] * aatoau, p[2] * aatoau])
            .collect(),
        numbers: vec![8, 1, 1],
        total_charge: 0.0,
        chi: vec![1.968_035_346, 1.519_149_906_6, 1.519_149_906_6],
        eta: vec![-0.563_896_771_6, 9.058_206_151_1, 9.058_206_151_1],
        rad: vec![0.253_104_215_5, 0.983_941_008_4, 0.983_941_008_4],
        kcnchi: vec![1.664_205_594_8, 4.496_830_253_8, 4.496_830_253_8],
        kqchi: vec![1.742_423_317_5, 1.330_353_112_5, 1.330_353_112_5],
        cap: vec![7.347_860_698_2, 2.521_627_619_6, 2.521_627_619_6],
        rvdw_scale: vec![1.08, 1.0, 1.0],
        rcov: vec![1.273_558_323_9, 0.543_683_945_1, 0.543_683_945_1],
        avg_cn: vec![0.871_81, 0.392_11, 0.392_11],
        cell: None,
    }
}

/// The periodic fixture the `formula::eeqbc` periodic gates use: the same
/// water in a compact 12-bohr triclinic cell, where the images genuinely
/// interact (its own supercell-invariance gate asserts that).
fn water_crystal() -> Eeqbc2025Input {
    let mut input = water();
    input.cell =
        Some(Lattice::new([[12.0, 0.0, 0.0], [0.6, 12.0, 0.0], [-0.4, 0.3, 12.0]]).unwrap());
    input
}

/// The C2v water fixture with one O–H bond stretched and bent out of the
/// mirror plane.
///
/// Found while writing gate 3: the pristine fixture is symmetric under
/// `x → −x` (with the two hydrogens exchanged) and under `y → −y`, so several
/// odd directional derivatives vanish IDENTICALLY — `∂³q_O/∂x³ ≡ 0` for the
/// bare oxygen move of direction 0, for instance. A Richardson stencil cannot
/// arbitrate an identically-zero function (all three central differences are
/// round-off, and the convergence ratio is meaningless), so every gate that
/// needs a non-degenerate reference runs on this distorted geometry instead of
/// quietly widening its tolerance. The symmetric fixture keeps serving the
/// gates whose references are non-zero anyway.
fn distorted(mut input: Eeqbc2025Input) -> Eeqbc2025Input {
    input.positions[1][0] += 0.21;
    input.positions[1][1] -= 0.13;
    input.positions[2][2] += 0.17;
    input
}

// ---------------------------------------------------------------------------
// Error accounting
// ---------------------------------------------------------------------------

/// Worst error of a gate family, scaled by the family's largest reference
/// (see the module documentation), together with the reference range it was
/// measured against.
struct GateStats {
    worst_abs: f64,
    worst_at: String,
    min_reference: f64,
    max_reference: f64,
    comparisons: usize,
}

impl GateStats {
    fn new() -> Self {
        Self {
            worst_abs: 0.0,
            worst_at: String::new(),
            min_reference: f64::INFINITY,
            max_reference: 0.0,
            comparisons: 0,
        }
    }

    /// Record one comparison; panics immediately on a non-finite number on
    /// either side (a NaN must never be able to pass a gate).
    fn record(&mut self, actual: f64, reference: f64, what: &str) {
        assert!(
            actual.is_finite() && reference.is_finite(),
            "{what}: non-finite ({actual:e} vs reference {reference:e})"
        );
        let error = (actual - reference).abs();
        if error > self.worst_abs {
            self.worst_abs = error;
            self.worst_at = what.to_string();
        }
        self.min_reference = self.min_reference.min(reference.abs());
        self.max_reference = self.max_reference.max(reference.abs());
        self.comparisons += 1;
    }

    fn finish(&self, gate: &str, tolerance: f64, non_vacuity_floor: f64) {
        assert!(
            self.comparisons > 0,
            "{gate}: no comparisons were made at all"
        );
        assert!(
            self.max_reference >= non_vacuity_floor,
            "{gate}: largest reference {:e} is below the non-vacuity floor {non_vacuity_floor:e}",
            self.max_reference
        );
        let scaled = self.worst_abs / self.max_reference;
        assert!(
            scaled <= tolerance,
            "{gate}: worst error {:e} (scaled {scaled:e}) exceeds {tolerance:e} at [{}] \
             ({} comparisons, |ref| in [{:e}, {:e}])",
            self.worst_abs,
            self.worst_at,
            self.comparisons,
            self.min_reference,
            self.max_reference
        );
        println!(
            "{gate}: worst scaled error {scaled:e} (abs {:e} at [{}], scale {:e}, tol \
             {tolerance:e}), {} comparisons, |ref| in [{:e}, {:e}]",
            self.worst_abs,
            self.worst_at,
            self.max_reference,
            self.comparisons,
            self.min_reference,
            self.max_reference
        );
    }
}

// ---------------------------------------------------------------------------
// The chain under test
// ---------------------------------------------------------------------------

/// Positions seeded with the four Cartesian directions (no lattice seed: the
/// image translations stay `f64` constants in the generic EEQ-BC value path — Jet-valued
/// translations under strain are the periodic and strain Jet seeds).
fn seeded_positions(input: &Eeqbc2025Input) -> Vec<[Jet4x4; 3]> {
    let dirs: Vec<Direction> = DIRECTIONS
        .iter()
        .map(|pattern| Direction::Cartesian(pattern.to_vec()))
        .collect();
    seed::<DIRS, 4, 70>(&input.positions, None, &dirs)
        .expect("Cartesian direction seed")
        .positions
}

/// The genericized assembly at an arbitrary [`Scalar`], dispatching on the
/// cell exactly as `eeqbc2025_solve` does.
fn assemble<T: Scalar>(input: &Eeqbc2025Input, positions: &[[T; 3]]) -> (Vec<Vec<T>>, Vec<T>)
where
    f64: LhsOps<T>,
{
    match input.cell {
        Some(_) => {
            let images = eeqbc_periodic_images(input).expect("periodic image set");
            // Cartesian directions only here (the seed passes `lattice: None`),
            // so the translations are the production `f64` constants lifted to
            // `T`; the strain route seeds them as Jets instead.
            let translations: Vec<[T; 3]> = images
                .iter()
                .map(|image| {
                    [
                        T::from_f64(image.translation[0]),
                        T::from_f64(image.translation[1]),
                        T::from_f64(image.translation[2]),
                    ]
                })
                .collect();
            let (cn, qloc) = periodic_eeqbc_cn_qloc::<T>(input, positions, &images, &translations);
            assemble_periodic_eeqbc_system::<T>(
                input,
                positions,
                &images,
                &translations,
                &cn,
                &qloc,
            )
        }
        None => {
            let (cn, qloc) = eeqbc_cn_qloc::<T>(input, positions);
            assemble_eeqbc_system::<T>(input, positions, &cn, &qloc)
        }
    }
}

/// The augmented production solution `(charges…, λ)`.
fn production_augmented(input: &Eeqbc2025Input) -> Vec<f64> {
    let solution = eeqbc2025_solve(input).expect("production EEQ-BC solve");
    let mut q0 = solution.charges;
    q0.push(solution.lagrange_multiplier);
    q0
}

/// The full the generic EEQ-BC value path chain: seeded positions → generic CN/qloc → generic KKT
/// assembly → [`JetLinearSolve`].
fn charge_jets(input: &Eeqbc2025Input) -> Vec<Jet4x4> {
    let positions = seeded_positions(input);
    let (amat, xvec) = assemble::<Jet4x4>(input, &positions);
    let q0 = production_augmented(input);
    JetLinearSolve::solve(&amat, &xvec, &q0).expect("Jet linear solve")
}

/// The hand-written implicit-differentiation reference, contracted onto the
/// Jet directions: `order1[i][d]` and `order2[i][d][e]`.
#[allow(clippy::type_complexity)]
fn analytic_directional(
    input: &Eeqbc2025Input,
    need_second: bool,
) -> (Vec<[f64; DIRS]>, Vec<[[f64; DIRS]; DIRS]>) {
    let (q_a, q_ab) = eeqbc2025_charge_derivatives_analytic(input, need_second)
        .expect("hand-written analytic charge derivatives");
    let flat: Vec<[f64; NDOF]> = (0..DIRS).map(direction_flat).collect();
    let order1: Vec<[f64; DIRS]> = (0..NAT)
        .map(|i| std::array::from_fn(|d| (0..NDOF).map(|a| flat[d][a] * q_a[i][a]).sum::<f64>()))
        .collect();
    let order2: Vec<[[f64; DIRS]; DIRS]> = if need_second {
        (0..NAT)
            .map(|i| {
                std::array::from_fn(|d| {
                    std::array::from_fn(|e| {
                        let mut sum = 0.0;
                        for a in 0..NDOF {
                            if flat[d][a] == 0.0 {
                                continue;
                            }
                            for b in 0..NDOF {
                                sum += flat[d][a] * flat[e][b] * q_ab[i][a][b];
                            }
                        }
                        sum
                    })
                })
            })
            .collect()
    } else {
        Vec::new()
    };
    (order1, order2)
}

/// The multi-index of the mixed derivative along the listed directions.
fn multi_index(directions: &[usize]) -> [u8; DIRS] {
    let mut alpha = [0u8; DIRS];
    for &d in directions {
        alpha[d] += 1;
    }
    alpha
}

// ---------------------------------------------------------------------------
// Gate 1 — bit identity (design §1.2, §1.6(b))
// ---------------------------------------------------------------------------

/// Deviation of a Jet VALUE coefficient from the `f64` instantiation of the
/// same expression, in units of the `f64` result's ulp.
///
/// Previously it was not always zero: `Jet` division was `a * b.recip()`
/// in the value slot too, so a value coefficient that went through a division
/// carried the reciprocal's rounding — at most a fraction of an ulp per
/// division. the value slot is the direct quotient (module
/// documentation of [`crate::jet`]) and the count is expected to be 0; the
/// ≤ 4 ulp bound stays as the recorded floor. The bit-identity
/// contract of design §1.2 is about the `T = f64` INSTANTIATION of the
/// genericized body versus the hand-written original, and that one is asserted
/// with `to_bits` in `formula::eeqbc`'s own the generic EEQ-BC value path gate; here the Jet's value
/// coefficient is held to a few ulp and the count of entries that differ at all
/// is printed, so a real drift (which would be many ulp, or would touch the
/// division-free constraint rows) cannot hide.
fn ulps_from(jet_value: f64, reference: f64) -> f64 {
    if jet_value == reference {
        return 0.0;
    }
    let ulp = if reference == 0.0 {
        f64::MIN_POSITIVE
    } else {
        f64::EPSILON * reference.abs()
    };
    (jet_value - reference).abs() / ulp
}

#[test]
fn gate1_value_coefficients_are_bit_identical_to_production() {
    for (name, input) in [("water", water()), ("water crystal", water_crystal())] {
        let positions = seeded_positions(&input);
        let (amat_jet, xvec_jet) = assemble::<Jet4x4>(&input, &positions);
        let (amat_f64, xvec_f64) = assemble::<f64>(&input, &input.positions);
        let mut compared = 0usize;
        let mut nontrivial = 0usize;
        let mut differing = 0usize;
        let mut worst_ulps = 0.0_f64;
        for i in 0..xvec_f64.len() {
            let ulps = ulps_from(xvec_jet[i].value(), xvec_f64[i]);
            assert!(
                ulps <= 4.0,
                "{name}: xvec[{i}] value coefficient is {ulps} ulp from the f64 assembly"
            );
            if ulps > 0.0 {
                differing += 1;
            }
            worst_ulps = worst_ulps.max(ulps);
            compared += 1;
            if xvec_f64[i].abs() > 1.0e-8 {
                nontrivial += 1;
            }
            for j in 0..xvec_f64.len() {
                let ulps = ulps_from(amat_jet[i][j].value(), amat_f64[i][j]);
                assert!(
                    ulps <= 4.0,
                    "{name}: amat[{i}][{j}] value coefficient is {ulps} ulp from the f64 assembly"
                );
                if ulps > 0.0 {
                    differing += 1;
                }
                worst_ulps = worst_ulps.max(ulps);
                compared += 1;
                if amat_f64[i][j].abs() > 1.0e-8 {
                    nontrivial += 1;
                }
            }
        }
        // The constraint row/column and the corner never go through a
        // division: those must be bit-identical.
        let nat = xvec_f64.len() - 1;
        for k in 0..=nat {
            assert_eq!(
                amat_jet[nat][k].value().to_bits(),
                amat_f64[nat][k].to_bits(),
                "{name}: KKT constraint row entry [{nat}][{k}] is not bit-identical"
            );
            assert_eq!(
                amat_jet[k][nat].value().to_bits(),
                amat_f64[k][nat].to_bits(),
                "{name}: KKT constraint column entry [{k}][{nat}] is not bit-identical"
            );
        }
        println!(
            "the generic EEQ-BC value path gate1 [{name}] assembly: {compared} value comparisons, {differing} differ, \
             worst {worst_ulps} ulp"
        );

        let q0 = production_augmented(&input);
        let jets = JetLinearSolve::solve(&amat_jet, &xvec_jet, &q0).expect("Jet linear solve");
        for (i, jet) in jets.iter().enumerate() {
            assert_eq!(
                jet.value().to_bits(),
                q0[i].to_bits(),
                "{name}: charge Jet value coefficient [{i}] differs from eeqbc2025_solve"
            );
            compared += 1;
        }
        assert!(
            nontrivial >= 10,
            "{name}: only {nontrivial} of the compared entries were non-trivial"
        );
        println!(
            "the generic EEQ-BC value path gate1 [{name}]: {compared} comparisons, {nontrivial} non-trivial, charge Jet \
             values bit-identical to eeqbc2025_solve"
        );
    }

    // The fixture really is the calibrated water of the `formula::eeqbc`
    // reference test (guards against a silent drift of this copy).
    let solution = eeqbc2025_solve(&water()).expect("water solve");
    assert!((solution.charges[0] - (-0.333_418_552_277_1)).abs() < 2.0e-10);
    assert!((solution.charges[1] - 0.166_709_276_138_55).abs() < 2.0e-10);
}

// ---------------------------------------------------------------------------
// Gate 2 — orders 1 and 2 vs the hand-written implicit differentiation
// (design §1.6(c))
// ---------------------------------------------------------------------------

fn gate2_for(name: &str, input: &Eeqbc2025Input) {
    let jets = charge_jets(input);
    let (order1, _) = analytic_directional(input, false);
    let (order1_again, order2) = analytic_directional(input, true);

    let mut first = GateStats::new();
    let mut second = GateStats::new();
    for i in 0..NAT {
        for d in 0..DIRS {
            // The `need_second = false` and `need_second = true` dispatches
            // must agree on the first derivatives (they share one first stage).
            assert!(
                (order1[i][d] - order1_again[i][d]).abs() <= 1.0e-14,
                "{name}: the two analytic dispatches disagree at ({i}, {d})"
            );
            first.record(
                jets[i].derivative(&multi_index(&[d])).unwrap(),
                order1[i][d],
                &format!("{name} dq[{i}]/dt{d}"),
            );
            for e in 0..DIRS {
                second.record(
                    jets[i].derivative(&multi_index(&[d, e])).unwrap(),
                    order2[i][d][e],
                    &format!("{name} d2q[{i}]/dt{d}dt{e}"),
                );
            }
        }
    }
    first.finish(
        &format!("the generic EEQ-BC value path gate2 order 1 [{name}]"),
        1.0e-12,
        1.0e-3,
    );
    second.finish(
        &format!("the generic EEQ-BC value path gate2 order 2 [{name}]"),
        1.0e-12,
        1.0e-4,
    );
}

#[test]
fn gate2_orders_one_and_two_match_the_analytic_implicit_derivatives() {
    gate2_for("water", &water());
}

#[test]
fn gate2_periodic_orders_one_and_two_match_the_analytic_implicit_derivatives() {
    gate2_for("water crystal", &water_crystal());
}

// ---------------------------------------------------------------------------
// Gate 3 — orders 3 and 4 vs Richardson-arbitrated finite differences of the
// hand-written SECOND derivatives (design §1.6(d))
// ---------------------------------------------------------------------------

/// Inner Richardson step (differentiating the analytic second derivative).
const H_INNER: f64 = 1.0e-2;
/// Outer Richardson step (differentiating the arbitrated third derivative).
const H_OUTER: f64 = 3.0e-2;

/// Memoized directional second derivatives of the hand-written implicit
/// differentiation. The finite-difference stencils revisit the same displaced
/// geometries for every `(i, d, e)`, and one periodic call is an
/// `O(ndof²·nat²·n_img)` job — the cache turns a 4th-order gate from minutes
/// into a fraction of a second.
struct SecondCache<'a> {
    input: &'a Eeqbc2025Input,
    entries: RefCell<Vec<([u64; DIRS], Vec<[[f64; DIRS]; DIRS]>)>>,
    calls: Cell<usize>,
}

impl<'a> SecondCache<'a> {
    fn new(input: &'a Eeqbc2025Input) -> Self {
        Self {
            input,
            entries: RefCell::new(Vec::new()),
            calls: Cell::new(0),
        }
    }

    /// `∂²q_i/∂t_d ∂t_e` at the base geometry displaced by
    /// `Σ_f offsets[f] · direction_f`.
    fn second(&self, offsets: [f64; DIRS], i: usize, d: usize, e: usize) -> f64 {
        let key = offsets.map(f64::to_bits);
        if let Some((_, table)) = self
            .entries
            .borrow()
            .iter()
            .find(|(cached, _)| *cached == key)
        {
            return table[i][d][e];
        }
        let mut moved = self.input.clone();
        for (f, &t) in offsets.iter().enumerate() {
            if t == 0.0 {
                continue;
            }
            for (atom, row) in moved.positions.iter_mut().enumerate() {
                for axis in 0..3 {
                    row[axis] += t * DIRECTIONS[f][atom][axis];
                }
            }
        }
        let (_, table) = analytic_directional(&moved, true);
        self.calls.set(self.calls.get() + 1);
        let value = table[i][d][e];
        self.entries.borrow_mut().push((key, table));
        value
    }

    /// Richardson-arbitrated third directional derivative
    /// `∂³q_i/∂t_d ∂t_e ∂t_f` at `base`, panicking (never silently passing)
    /// when the `[3.5, 4.5]` convergence window rejects the stencil.
    fn third(&self, base: [f64; DIRS], i: usize, d: usize, e: usize, f: usize) -> (f64, f64) {
        let estimate = richardson_arbitrated(
            |t| {
                let mut offsets = base;
                offsets[f] += t;
                self.second(offsets, i, d, e)
            },
            H_INNER,
        )
        .unwrap_or_else(|error| panic!("d3q[{i}]/dt{d}dt{e}dt{f}: {error}"));
        (estimate.richardson, estimate.ratio)
    }

    /// Richardson-arbitrated fourth directional derivative: a second pass over
    /// the already-arbitrated third derivative. Both levels are arbitrated and
    /// the root of the whole stencil is still the hand-written analytic SECOND
    /// derivative, so no Jet is ever compared against a Jet.
    fn fourth(&self, i: usize, d: usize, e: usize, f: usize, g: usize) -> (f64, f64) {
        let estimate = richardson_arbitrated(
            |x| {
                let mut base = [0.0; DIRS];
                base[g] += x;
                self.third(base, i, d, e, f).0
            },
            H_OUTER,
        )
        .unwrap_or_else(|error| panic!("d4q[{i}]/dt{d}dt{e}dt{f}dt{g}: {error}"));
        (estimate.richardson, estimate.ratio)
    }
}

/// Direction triples for the third-order gate: a pure repeated direction, a
/// two-plus-one mix, and a fully mixed one.
const TRIPLES: [[usize; 3]; 4] = [[0, 0, 0], [0, 0, 1], [1, 2, 3], [2, 2, 3]];
/// Direction quadruples for the fourth-order gate.
const QUADRUPLES: [[usize; 4]; 3] = [[0, 0, 0, 0], [0, 0, 1, 1], [0, 1, 2, 3]];

fn gate3_for(name: &str, input: &Eeqbc2025Input, quadruples: &[[usize; 4]]) {
    let jets = charge_jets(input);
    let cache = SecondCache::new(input);
    let mut third = GateStats::new();
    let mut fourth = GateStats::new();
    let mut ratio_min = f64::INFINITY;
    let mut ratio_max = f64::NEG_INFINITY;

    for i in 0..NAT {
        for triple in TRIPLES {
            let (value, ratio) = cache.third([0.0; DIRS], i, triple[0], triple[1], triple[2]);
            ratio_min = ratio_min.min(ratio);
            ratio_max = ratio_max.max(ratio);
            third.record(
                jets[i].derivative(&multi_index(&triple)).unwrap(),
                value,
                &format!(
                    "{name} d3q[{i}]/dt{}dt{}dt{}",
                    triple[0], triple[1], triple[2]
                ),
            );
        }
        for quad in quadruples {
            let (value, ratio) = cache.fourth(i, quad[0], quad[1], quad[2], quad[3]);
            ratio_min = ratio_min.min(ratio);
            ratio_max = ratio_max.max(ratio);
            fourth.record(
                jets[i].derivative(&multi_index(quad)).unwrap(),
                value,
                &format!(
                    "{name} d4q[{i}]/dt{}dt{}dt{}dt{}",
                    quad[0], quad[1], quad[2], quad[3]
                ),
            );
        }
    }
    assert!(
        (3.5..=4.5).contains(&ratio_min) && (3.5..=4.5).contains(&ratio_max),
        "{name}: Richardson ratios [{ratio_min}, {ratio_max}] left the arbitration window"
    );
    third.finish(
        &format!("the generic EEQ-BC value path gate3 order 3 [{name}]"),
        1.0e-7,
        1.0e-4,
    );
    fourth.finish(
        &format!("the generic EEQ-BC value path gate3 order 4 [{name}]"),
        1.0e-5,
        1.0e-4,
    );
    println!(
        "the generic EEQ-BC value path gate3 [{name}]: Richardson ratios in [{ratio_min}, {ratio_max}], \
         {} analytic second-derivative evaluations",
        cache.calls.get()
    );
}

#[test]
fn gate3_orders_three_and_four_match_richardson() {
    gate3_for("water", &distorted(water()), &QUADRUPLES);
}

#[test]
fn gate3_periodic_orders_three_and_four_match_richardson() {
    // One fourth-order quadruple for the periodic fold: each one costs 36
    // image-summed `O(ndof²·nat²·n_img)` second-derivative assemblies.
    gate3_for(
        "water crystal",
        &distorted(water_crystal()),
        &QUADRUPLES[2..],
    );
}

// ---------------------------------------------------------------------------
// Gate 4 — the (1,1,1,1) coefficient vs the nested-Dual cross engine
// (design §1.6(a))
// ---------------------------------------------------------------------------

/// Dense Gaussian elimination with value-pivoting, generic over [`Scalar`] —
/// the cross engine's solver. It carries the dual tangents through the
/// elimination itself, so nothing about the order-by-order recursion of
/// [`JetLinearSolve`] is reused: an error in that recursion cannot cancel here.
fn dense_solve_scalar<T: Scalar>(mut a: Vec<Vec<T>>, mut b: Vec<T>) -> Option<Vec<T>>
where
    f64: LhsOps<T>,
{
    let n = b.len();
    for col in 0..n {
        let mut pivot = col;
        let mut pivot_abs = a[col][col].value().abs();
        for row in (col + 1)..n {
            let value = a[row][col].value().abs();
            if value > pivot_abs {
                pivot = row;
                pivot_abs = value;
            }
        }
        if pivot_abs < 1.0e-300 {
            return None;
        }
        if pivot != col {
            a.swap(pivot, col);
            b.swap(pivot, col);
        }
        let pivot_row = a[col].clone();
        let pivot_rhs = b[col];
        for row in 0..n {
            if row == col {
                continue;
            }
            let factor = a[row][col] / pivot_row[col];
            for k in col..n {
                a[row][k] -= factor * pivot_row[k];
            }
            b[row] -= factor * pivot_rhs;
        }
    }
    Some((0..n).map(|i| b[i] / a[i][i]).collect())
}

/// Positions seeded into four nesting levels of the dual engine, matching the
/// Jet seed exactly: `r = r⁰ + Σ_d t_d v_d`.
fn dual_positions(input: &Eeqbc2025Input) -> Vec<[Dual4; 3]> {
    input
        .positions
        .iter()
        .enumerate()
        .map(|(atom, r)| {
            std::array::from_fn(|axis| {
                let mut value = Dual4::from_f64(r[axis]);
                for d in 0..DIRS {
                    value += Dual4::seed(0.0, d) * DIRECTIONS[d][atom][axis];
                }
                value
            })
        })
        .collect()
}

#[test]
fn gate4_mixed_fourth_coefficient_matches_the_nested_dual_engine() {
    for (name, input) in [("water", water()), ("water crystal", water_crystal())] {
        let jets = charge_jets(&input);
        let positions = dual_positions(&input);
        let (amat, xvec) = assemble::<Dual4>(&input, &positions);
        let dual = dense_solve_scalar(amat, xvec).expect("nested-dual elimination");

        let mut stats = GateStats::new();
        for i in 0..NAT {
            // All four directions: the fully mixed fourth derivative.
            stats.record(
                jets[i].derivative(&[1, 1, 1, 1]).unwrap(),
                dual[i].component(0b1111),
                &format!("{name} d4q[{i}]/dt0dt1dt2dt3"),
            );
            // Every lower mixed subset the cross engine can reach.
            for mask in [0b0111u32, 0b1011, 0b1101, 0b1110, 0b0011, 0b1100, 0b0101] {
                let alpha: [u8; DIRS] = std::array::from_fn(|d| u8::from(mask & (1 << d) != 0));
                stats.record(
                    jets[i].derivative(&alpha).unwrap(),
                    dual[i].component(mask),
                    &format!("{name} mixed q[{i}] mask {mask:04b}"),
                );
            }
            // And the value itself.
            stats.record(
                jets[i].value(),
                dual[i].component(0),
                &format!("{name} q[{i}] value"),
            );
        }
        stats.finish(
            &format!("the generic EEQ-BC value path gate4 [{name}]"),
            1.0e-13,
            1.0e-3,
        );
    }
}

// ---------------------------------------------------------------------------
// Gate 5 — charge conservation on EVERY Taylor coefficient
// ---------------------------------------------------------------------------

#[test]
fn gate5_charge_conservation_holds_for_every_taylor_coefficient() {
    for total_charge in [0.0_f64, -1.0, 0.5] {
        for (name, base) in [("water", water()), ("water crystal", water_crystal())] {
            let mut input = base;
            input.total_charge = total_charge;
            let jets = charge_jets(&input);
            let mut worst_value = 0.0_f64;
            let mut worst_higher = 0.0_f64;
            let mut higher_checked = 0usize;
            for alpha in Jet4x4::MULTI_INDEX {
                let sum: f64 = (0..NAT).map(|i| jets[i].taylor(&alpha).unwrap()).sum();
                if alpha.iter().all(|&k| k == 0) {
                    worst_value = worst_value.max((sum - total_charge).abs());
                } else {
                    worst_higher = worst_higher.max(sum.abs());
                    higher_checked += 1;
                }
            }
            assert_eq!(higher_checked, 69, "{name}: unexpected coefficient count");
            assert!(
                worst_value <= 1.0e-13,
                "{name} (q = {total_charge}): Σq deviates from the total charge by {worst_value:e}"
            );
            assert!(
                worst_higher <= 1.0e-13,
                "{name} (q = {total_charge}): a higher Taylor coefficient of Σq is {worst_higher:e}, \
                 not zero"
            );
            // Non-vacuity: the individual charges and their responses are real.
            let largest_first = (0..NAT)
                .flat_map(|i| (0..DIRS).map(move |d| (i, d)))
                .map(|(i, d)| jets[i].derivative(&multi_index(&[d])).unwrap().abs())
                .fold(0.0_f64, f64::max);
            assert!(
                largest_first > 1.0e-3,
                "{name}: the charge response is vacuous ({largest_first:e})"
            );
            println!(
                "the generic EEQ-BC value path gate5 [{name}, q = {total_charge}]: |Σq − q_tot| = {worst_value:e}, \
                 worst higher coefficient {worst_higher:e}, largest first response {largest_first:e}"
            );
        }
    }
}
