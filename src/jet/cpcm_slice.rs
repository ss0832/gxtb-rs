// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! the Jet-valued CPCM-X charges verification slice: the CPCM-X apparent surface charge `σ` read
//! through `Jet`s (design §11b review item the Jet-valued CPCM-X charges, §1.4(c), §15(b)).
//!
//! The object under test is the solution of a Jet-valued linear system. The
//! CPCM functional `E = min_σ [σᵀAσ/(2f) + σᵀBq]` is variational in `σ`, which
//! removes `dσ/dR` from the ENERGY's FIRST derivative and from nothing else:
//! the potential `v = Bᵀσ = Gq` that the Fock matrix sees has `dσ/dR` in its
//! first derivative already, and `d²E/dR²` carries `d²(A⁻¹)/dR²` and the mixed
//! `dA·dB`. That is why the CPCM `F_R` row and the frozen-`P` block were
//! finite differences, and why the fix is to solve
//! `A(λ)σ(λ) = −f B(λ)q` **in Jet arithmetic** through
//! [`JetLinearSolve`](crate::jet::linear::JetLinearSolve) rather than to
//! differentiate a factorization.
//!
//! Gate families, all in the `assert!(err <= tol)` form (NaN fails), each with
//! an explicit error scale and a non-vacuity floor:
//!
//! 0. **value coefficients** of `σ` are the production dense Cholesky solve
//!    BIT for bit (that is the contract that keeps the CPCM energy, gradient
//!    and operator unmoved by this work);
//! 1. **order 1** vs a Richardson-arbitrated central difference of the
//!    PRODUCTION dense `σ` — an independent reference, not the Jet's own
//!    value;
//! 2. **order 2** vs a Richardson-arbitrated central difference of the Jet's
//!    order 1 at displaced geometries (there is no hand-written `d²σ/dR²`
//!    anywhere: that is the gap the Jet-valued CPCM-X charges closes);
//! 3. **order 3** vs the same of the Jet's order 2;
//! 4. **order 4** vs the same of the Jet's order 3;
//! 5. **the analytic `charge.alpb` `F_R` row under CPCM-X** vs the
//!    per-channel finite-difference row it replaces, on converged SCF states
//!    (the Jet-valued CPCM-X charges sibling of `jet::alpb_slice` gate 5);
//! 6. **the fixed-charge Hessian blocks** (`cpcm::fixed_charge_atom_block` /
//!    `fixed_charge_pair_block`, the primitives the frozen-`P` CPCM Hessian
//!    block needs) vs a Richardson-arbitrated central difference of the
//!    production fixed-charge force `cpcm::gradient` — two genuinely different
//!    routes, since that force is the variational one and never mentions
//!    `dσ`.
//!
//! # Fixtures and the END-MARGIN rule (design §1.2)
//! The SWIG switching function is `C²` and no more: `s(t) = 10t³ − 15t⁴ + 6t⁵`
//! has `s'''(0⁺) = 60` against `0` below, so the THIRD derivative jumps at each
//! band edge `d = R_j ∓ w`. A central difference whose stencil straddles an
//! edge is not the derivative of the smooth branch. Every finite-difference
//! reference here therefore runs on an orientation whose every (cavity point,
//! neighbour) distance sits at least `5h` from BOTH edges, with `h` CHOSEN from
//! the measured margin (`h = min(margin/5, STEP_CAP)`) rather than assumed;
//! `cpcm::switch_band_margin` measures it over the full grid including the
//! points the cavity drops, and [`end_margin_orientation`] rotates the fixture
//! (the Lebedev directions are fixed in the LAB frame, so a rotation re-deals
//! every point-to-neighbour distance) until the margin clears the request. The
//! measured margins and steps are printed by every gate. Widening the switch
//! to make a gate pass is forbidden — it would move the energy (design §1.7).
//!
//! The `MIN_SWITCH` truncation (`1e-10`) gets a margin of its own: a switching
//! product only approaches it within ~`1e-4` bohr of an inner band edge, which
//! the end margin already excludes, and the gates both assert a factor-1000
//! margin on the smallest kept switch AND assert that the kept point COUNT is
//! identical at every stencil point rather than assuming it.

use std::cell::RefCell;

use crate::hessian::fock_geometry::{
    FOCK_GEOMETRY_FALLBACK_FD_STEP, analytic_fock_geometry_terms,
    fallback_channel_fock_geometry_term,
};
use crate::solvation::cpcm::{
    build_state, cavity_diagnostics, fixed_charge_atom_block, fixed_charge_pair_block, gradient,
    min_switch, surface_charge_jet_at, surface_charge_value, switch_band_margin,
};
use crate::solvation::{AlpbModel, SolvationRequest};

use super::richardson_arbitrated;
use super::seed::Direction;

/// Largest step any stencil may take; the end margin must clear `5×` this.
const STEP_CAP: f64 = 8.0e-3;
/// Smallest step the gates accept before a central difference is round-off
/// dominated.
const STEP_FLOOR: f64 = 1.0e-4;
/// Error scale below which a comparison is treated as vacuous.
const NON_VACUITY_FLOOR: f64 = 1.0e-12;
/// Lebedev grid for the σ gates. 110 points keeps the `n³` LU of every
/// stencil point cheap; the `F_R` gate runs at the PRODUCTION grid instead.
const SLICE_GRID: usize = 110;

/// A CPCM fixture: geometry, elements, fixed charges and solvent model.
struct Fixture {
    label: &'static str,
    positions: Vec<[f64; 3]>,
    numbers: Vec<u8>,
    charges: Vec<f64>,
    model: std::sync::Arc<AlpbModel>,
}

fn model_for(solvent: &str) -> std::sync::Arc<AlpbModel> {
    SolvationRequest::cpcm_from_solvent_name("data/parameters", solvent)
        .expect("cpcm solvent")
        .model
}

/// Two overlapping nitrogen spheres: the cavity seam sits inside the switching
/// band, so the `C²` switch is genuinely exercised.
fn dinitrogen(solvent: &str) -> Fixture {
    Fixture {
        label: "N2",
        positions: vec![[0.0, 0.0, 0.0], [0.0, 0.7, 2.2]],
        numbers: vec![7, 7],
        charges: vec![0.35, -0.35],
        model: model_for(solvent),
    }
}

/// A symmetry-broken water: three spheres, two of which bury parts of the
/// oxygen surface.
fn water(solvent: &str) -> Fixture {
    let positions = vec![
        [0.0, 0.0, -0.143225],
        [0.0, 1.489554, 1.136548],
        [0.15, -1.489554, 1.05],
    ];
    Fixture {
        label: "water",
        positions,
        numbers: vec![8, 1, 1],
        charges: vec![-0.62, 0.33, 0.29],
        model: model_for(solvent),
    }
}

/// Rodrigues rotation of a whole geometry about the normalized `axis`.
fn rotate(positions: &[[f64; 3]], axis: [f64; 3], angle: f64) -> Vec<[f64; 3]> {
    let norm = (axis[0] * axis[0] + axis[1] * axis[1] + axis[2] * axis[2]).sqrt();
    let u = [axis[0] / norm, axis[1] / norm, axis[2] / norm];
    let (s, c) = angle.sin_cos();
    positions
        .iter()
        .map(|p| {
            let dot = u[0] * p[0] + u[1] * p[1] + u[2] * p[2];
            let cross = [
                u[1] * p[2] - u[2] * p[1],
                u[2] * p[0] - u[0] * p[2],
                u[0] * p[1] - u[1] * p[0],
            ];
            std::array::from_fn(|k| p[k] * c + cross[k] * s + u[k] * dot * (1.0 - c))
        })
        .collect()
}

/// Rotate the fixture until every (cavity point, neighbour sphere) distance
/// sits at least `requested` bohr from both switching-band edges, and return
/// the orientation together with the margin it achieves.
///
/// The search is a fixed deterministic list of (axis, angle) pairs, so a gate
/// that passes today passes tomorrow; if nothing clears `requested` the BEST
/// orientation is returned and the caller's assertion reports the number rather
/// than silently running on a straddling stencil.
fn end_margin_orientation(fixture: &Fixture, grid: usize, requested: f64) -> (Vec<[f64; 3]>, f64) {
    let axes = [[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.577, 0.577, 0.577]];
    let mut best = (fixture.positions.clone(), f64::NEG_INFINITY);
    for axis in axes {
        for step in 0..72 {
            let angle = f64::from(step) * (std::f64::consts::PI / 72.0);
            let rotated = rotate(&fixture.positions, axis, angle);
            let margin = switch_band_margin(&fixture.model, &rotated, &fixture.numbers, grid)
                .expect("switch band margin");
            if margin > best.1 {
                best = (rotated, margin);
            }
            if best.1 >= requested {
                return best;
            }
        }
    }
    best
}

/// The direction patterns the σ gates differentiate along: a bare single-atom
/// axis move (so a plain `∂/∂R` column is pinned) and a dense pattern that
/// touches every atom and every axis.
fn patterns(nat: usize) -> Vec<(&'static str, Vec<[f64; 3]>)> {
    let mut single = vec![[0.0f64; 3]; nat];
    single[0][2] = 1.0;
    let dense: Vec<[f64; 3]> = (0..nat)
        .map(|atom| {
            let a = f64::from(u32::try_from(atom).expect("atom index")) + 1.0;
            [0.31 / a, -0.22 * a, 0.17 + 0.09 * a]
        })
        .collect();
    vec![("single-atom z", single), ("dense pattern", dense)]
}

/// Displace a geometry by `t` along a Cartesian pattern.
fn displaced(positions: &[[f64; 3]], pattern: &[[f64; 3]], t: f64) -> Vec<[f64; 3]> {
    positions
        .iter()
        .zip(pattern.iter())
        .map(|(p, d)| std::array::from_fn(|k| p[k] + t * d[k]))
        .collect()
}

/// Richardson with a step LADDER: `h`, `h/2`, `h/4`, `h/8`, stopping at the
/// first step whose convergence ratio lands in design §15(b)'s `[3.5, 4.5]`.
///
/// The arbitration is the acceptance criterion, so the step has to be chosen
/// BY it rather than guessed once for a few hundred cavity points at four
/// different orders: the largest step that clears the end margin is still in
/// the `h⁴` regime for some points and already in the `h²` regime for others,
/// and a single step would either be refused by the first group or add
/// truncation to the second. Every step on the ladder still clears the end
/// margin (it only shrinks) and is floored at [`STEP_FLOOR`], so a refusal at
/// the end of the ladder is a real one and fails the gate.
///
/// # Why a converged difference may be accepted with the ratio out of window
/// The `[3.5, 4.5]` window is a KINK DETECTOR: it asks whether the `h²` error
/// term still dominates. When a component depends on `t` so nearly linearly
/// that `D_h`, `D_{h/2}` and `D_{h/4}` agree down to the linear solver round-off,
/// there is no `h²` term left to measure and the ratio is the quotient of two
/// noise samples — measured on this slice at `|D_h − D_{h/2}| = 7.7e-15` against
/// `|D_h| = 5.1e-5`, which is exactly `κ·ε·|σ|/2h` for the `κ ≈ 100` Cholesky
/// this slice solves. Refusing such a point would be a FALSE positive, so the
/// ladder also accepts a step at which BOTH successive differences sit below
/// `noise_floor`: a kink cannot hide there, because a kink inside the stencil
/// moves `D_h` against `D_{h/2}` by a fraction of the JUMP, not by an ulp. The
/// caller passes the floor as a fraction of the measured family scale (`0.0`
/// disables the escape and demands the window).
///
/// Returns the accepted estimate, how many halvings it took, and whether the
/// noise escape was used (the gates print both).
fn arbitrated(
    f: impl Fn(f64) -> f64,
    h: f64,
    noise_floor: f64,
) -> Result<(super::RichardsonEstimate, usize, bool), super::RichardsonError> {
    let mut last = None;
    for halving in 0..4 {
        let step = h / f64::from(1u32 << halving);
        if step < STEP_FLOOR {
            break;
        }
        match richardson_arbitrated(&f, step) {
            Ok(estimate) => return Ok((estimate, halving, false)),
            Err(super::RichardsonError::RatioOutOfRange {
                h: used,
                ratio,
                d_h,
                d_h2,
                d_h4,
            }) => {
                if (d_h - d_h2).abs() <= noise_floor && (d_h2 - d_h4).abs() <= noise_floor {
                    return Ok((
                        super::RichardsonEstimate {
                            h: used,
                            d_h,
                            d_h2,
                            d_h4,
                            richardson: (4.0 * d_h2 - d_h) / 3.0,
                            ratio,
                        },
                        halving,
                        true,
                    ));
                }
                last = Some(super::RichardsonError::RatioOutOfRange {
                    h: used,
                    ratio,
                    d_h,
                    d_h2,
                    d_h4,
                });
            }
            Err(err) => last = Some(err),
        }
    }
    Err(last.unwrap_or(super::RichardsonError::InvalidStep { h }))
}

/// Plain central difference — the first pass that MEASURES the family scale, so
/// that the noise floor handed to [`arbitrated`] is a fraction of a measured
/// number rather than an absolute guess.
fn central(f: impl Fn(f64) -> f64, h: f64) -> f64 {
    (f(h) - f(-h)) / (2.0 * h)
}

/// The noise escape threshold, as a fraction of the family largest central
/// difference. `1e-9` sits three orders above the measured solver round-off
/// (`1.7e-12` relative on the worst fixture) and well below the smallest
/// genuine `h²` term any accepted point showed.
const RICHARDSON_NOISE: f64 = 1.0e-9;

/// Record the worst RELATIVE deviation, NaN-safely (a non-finite sample fails
/// rather than being folded away by a `max`).
fn record(worst: &mut f64, actual: f64, reference: f64, scale: f64) {
    assert!(
        actual.is_finite() && reference.is_finite(),
        "non-finite comparison: {actual:e} vs {reference:e}"
    );
    *worst = worst.max((actual - reference).abs() / scale);
}

/// A displacement-keyed memo. Richardson visits six stencil points per gate,
/// and every σ sample is an `n³` solve, so a gate that re-solved per cavity
/// point would be `O(n⁴)`. The key is the exact bit pattern of `t`, which is
/// what [`richardson_arbitrated`] passes (`h`, `−h`, `0.5h`, `−(0.5h)`, …).
struct Memo<V> {
    entries: RefCell<Vec<(u64, u64, V)>>,
}

impl<V: Clone> Memo<V> {
    fn new() -> Self {
        Self {
            entries: RefCell::new(Vec::new()),
        }
    }

    fn get_or(&self, tag: u64, t: f64, build: impl FnOnce() -> V) -> V {
        let key = t.to_bits();
        if let Some(hit) = self
            .entries
            .borrow()
            .iter()
            .find(|(a, b, _)| *a == tag && *b == key)
            .map(|(_, _, value)| value.clone())
        {
            return hit;
        }
        let value = build();
        self.entries.borrow_mut().push((tag, key, value.clone()));
        value
    }
}

// ---------------------------------------------------------------------------
// Gate 0 — the value coefficients ARE the production dense solve
// ---------------------------------------------------------------------------

/// The degree-0 coefficient of the Jet `σ` is the production dense Cholesky
/// solution BIT for bit, and `Bᵀσ` reproduces the production operator's `G q`.
///
/// This is the contract that makes "the CPCM energy and gradient are unchanged
/// by the Jet-valued CPCM-X charges work" a measurement rather than a claim: every consumer's value
/// comes from the same dense solve it came from before, and only the higher
/// coefficients are new.
#[test]
fn a11_gate0_sigma_value_coefficients_are_the_production_dense_solve() {
    let mut compared = 0usize;
    for fixture in [dinitrogen("water"), water("water"), water("hexane")] {
        let all = patterns(fixture.numbers.len());
        let dirs = [Direction::Cartesian(all[1].1.clone())];
        let (sigma, potential) = surface_charge_jet_at::<1, 4, 5>(
            &fixture.model,
            &fixture.positions,
            &fixture.numbers,
            &fixture.charges,
            &dirs,
            SLICE_GRID,
        )
        .expect("sigma Jet");
        let reference = surface_charge_value(
            &fixture.model,
            &fixture.positions,
            &fixture.numbers,
            &fixture.charges,
            SLICE_GRID,
        )
        .expect("production sigma");
        assert_eq!(
            sigma.len(),
            reference.len(),
            "[{}] the Jet and production cavities differ in size",
            fixture.label
        );
        let mut nontrivial = 0usize;
        for (k, (jet, value)) in sigma.iter().zip(reference.iter()).enumerate() {
            assert_eq!(
                jet.value().to_bits(),
                value.to_bits(),
                "[{}] sigma[{k}] = {:.17e} vs production {value:.17e}",
                fixture.label,
                jet.value()
            );
            compared += 1;
            if value.abs() > 1.0e-6 {
                nontrivial += 1;
            }
        }
        assert!(
            nontrivial > sigma.len() / 4,
            "[{}] only {nontrivial} of {} surface charges are non-trivial",
            fixture.label,
            sigma.len()
        );

        let state = build_state(
            &fixture.model,
            &fixture.positions,
            &fixture.numbers,
            SLICE_GRID,
        )
        .expect("state");
        let production = state.charge_potential(&fixture.charges);
        let scale = production
            .iter()
            .fold(0.0f64, |m, v| m.max(v.abs()))
            .max(NON_VACUITY_FLOOR);
        let mut worst = 0.0f64;
        for (jet, value) in potential.iter().zip(production.iter()) {
            record(&mut worst, jet.value(), *value, scale);
        }
        println!(
            "[{}] gate 0: {} cavity points, B^T sigma vs G q: {worst:.3e} relative \
             (scale {scale:.3e})",
            fixture.label,
            sigma.len()
        );
        assert!(
            scale > 1.0e-4,
            "[{}] gate 0 is vacuous: max |G q| = {scale:.3e}",
            fixture.label
        );
        assert!(
            worst <= 1.0e-12,
            "[{}] B^T sigma vs the production G q: {worst:.3e} > 1e-12",
            fixture.label
        );
    }
    assert!(
        compared > 300,
        "only {compared} surface charges compared — the bit gate is vacuous"
    );
}

// ---------------------------------------------------------------------------
// Gates 1-4 — the derivative orders of sigma
// ---------------------------------------------------------------------------

/// Orders 1 through 4 of `σ` against Richardson-arbitrated central differences
/// (design §15(b): the estimate is accepted only when the convergence ratio lands
/// in `[3.5, 4.5]`).
///
/// Order 1's reference is the PRODUCTION dense `σ` at displaced geometries — an
/// independent route through the Cholesky, not the Jet's own value — so a
/// systematic error in the Jet recursion cannot hide behind itself. Orders 2, 3
/// and 4 difference the Jet's own order below, because no hand-written
/// `d²σ/dR²` exists anywhere in the crate: that IS the gap the Jet-valued CPCM-X charges closes.
#[test]
fn a11_gates1to4_sigma_derivative_orders_match_arbitrated_differences() {
    // Order -> tolerance, relative to the family's own maximum. The budget
    // loosens by an order every time a difference is taken, which is the
    // `jet::alpb_slice` convention.
    // Measured worsts over these fixtures: order 1 2.9e-8, order 2 4.3e-7,
    // order 3 4.5e-8, order 4 1.4e-6 (relative to the family maximum).
    // The tolerances keep ~7x headroom and are NOT monotone in the
    // order, because the SCALE is not: the order-2 family of the N2
    // fixture is the smallest of the eight.
    let tolerances = [2.0e-7, 2.0e-6, 5.0e-7, 1.0e-5];
    for fixture in [dinitrogen("water"), water("water"), water("hexane")] {
        let (positions, margin) = end_margin_orientation(&fixture, SLICE_GRID, 5.0 * STEP_CAP);
        let step = (margin / 5.0).min(STEP_CAP);
        let (points, smallest_switch) =
            cavity_diagnostics(&fixture.model, &positions, &fixture.numbers, SLICE_GRID)
                .expect("cavity diagnostics");
        println!(
            "[{}] gates 1-4: switch-band margin {margin:.3e} bohr -> h = {step:.3e}; \
             {points} cavity points, smallest kept switch {smallest_switch:.3e}",
            fixture.label
        );
        assert!(
            step >= STEP_FLOOR,
            "[{}] the end margin {margin:.3e} forces h = {step:.3e} below the round-off \
             floor {STEP_FLOOR:.1e}: no orientation of this fixture is usable",
            fixture.label
        );
        assert!(
            smallest_switch > 1.0e3 * min_switch(),
            "[{}] a kept cavity point sits at switch {smallest_switch:.3e}, within a factor \
             1000 of the MIN_SWITCH truncation: the point set is not stable over the stencil",
            fixture.label
        );

        for (pattern_index, (pattern_label, pattern)) in
            patterns(fixture.numbers.len()).into_iter().enumerate()
        {
            let jets: Memo<Vec<[f64; 5]>> = Memo::new();
            let dense: Memo<Vec<f64>> = Memo::new();
            let tag = u64::try_from(pattern_index).expect("pattern index");
            let coefficients = |t: f64| -> Vec<[f64; 5]> {
                jets.get_or(tag, t, || {
                    let geometry = displaced(&positions, &pattern, t);
                    let dirs = [Direction::Cartesian(pattern.clone())];
                    let (sigma, _) = surface_charge_jet_at::<1, 4, 5>(
                        &fixture.model,
                        &geometry,
                        &fixture.numbers,
                        &fixture.charges,
                        &dirs,
                        SLICE_GRID,
                    )
                    .expect("sigma Jet");
                    sigma
                        .iter()
                        .map(|jet| {
                            std::array::from_fn(|order| {
                                jet.derivative(&[u8::try_from(order).expect("order")])
                                    .expect("in-range order")
                            })
                        })
                        .collect()
                })
            };
            let production = |t: f64| -> Vec<f64> {
                dense.get_or(tag, t, || {
                    surface_charge_value(
                        &fixture.model,
                        &displaced(&positions, &pattern, t),
                        &fixture.numbers,
                        &fixture.charges,
                        SLICE_GRID,
                    )
                    .expect("production sigma")
                })
            };

            let base = coefficients(0.0);
            let n = base.len();
            // The kept point set must be identical at every stencil point, or
            // the comparison is between vectors with different meanings.
            for t in [
                step,
                -step,
                0.5 * step,
                -(0.5 * step),
                0.25 * step,
                -(0.25 * step),
            ] {
                assert_eq!(
                    coefficients(t).len(),
                    n,
                    "[{}/{pattern_label}] the cavity changed size at t = {t:.3e}",
                    fixture.label
                );
                assert_eq!(
                    production(t).len(),
                    n,
                    "[{}/{pattern_label}] the production cavity changed size at t = {t:.3e}",
                    fixture.label
                );
            }

            for order in 1usize..=4 {
                let mut worst = 0.0f64;
                let mut worst_ratio_gap = 0.0f64;
                let mut deepest = 0usize;
                let mut escapes = 0usize;
                let mut references = Vec::with_capacity(n);
                // First pass: the family own scale, so the noise floor below is
                // a fraction of a MEASURED number.
                let mut scale = NON_VACUITY_FLOOR;
                for k in 0..n {
                    let raw = if order == 1 {
                        central(|t| production(t)[k], step)
                    } else {
                        central(|t| coefficients(t)[k][order - 1], step)
                    };
                    assert!(
                        raw.is_finite(),
                        "[{}/{pattern_label}] order {order}, point {k}: non-finite difference",
                        fixture.label
                    );
                    scale = scale.max(raw.abs());
                }
                let noise_floor = RICHARDSON_NOISE * scale;
                for k in 0..n {
                    let (estimate, halvings, escaped) = if order == 1 {
                        arbitrated(|t| production(t)[k], step, noise_floor)
                    } else {
                        arbitrated(|t| coefficients(t)[k][order - 1], step, noise_floor)
                    }
                    .unwrap_or_else(|err| {
                        panic!(
                            "[{}/{pattern_label}] order {order}, point {k}: {err}",
                            fixture.label
                        )
                    });
                    if escaped {
                        escapes += 1;
                    } else {
                        worst_ratio_gap = worst_ratio_gap.max((estimate.ratio - 4.0).abs());
                    }
                    deepest = deepest.max(halvings);
                    scale = scale.max(estimate.richardson.abs());
                    references.push(estimate.richardson);
                }
                assert!(
                    escapes * 4 < n,
                    "[{}/{pattern_label}] order {order}: {escapes} of {n} points took the \
                     noise escape instead of the ratio window — the step is wrong for this \
                     fixture, not the points",
                    fixture.label
                );
                for (k, reference) in references.iter().enumerate() {
                    record(&mut worst, base[k][order], *reference, scale);
                }
                println!(
                    "  [{}/{pattern_label}] order {order}: worst {worst:.3e} relative \
                     (scale {scale:.3e}, worst |ratio-4| {worst_ratio_gap:.3}, \
                     deepest h/{}, {escapes}/{n} noise escapes)",
                    fixture.label,
                    1u32 << deepest
                );
                assert!(
                    scale > 1.0e3 * NON_VACUITY_FLOOR,
                    "[{}/{pattern_label}] order {order} is vacuous: scale {scale:.3e}",
                    fixture.label
                );
                assert!(
                    worst <= tolerances[order - 1],
                    "[{}/{pattern_label}] sigma order {order}: {worst:.3e} exceeds {:.1e}",
                    fixture.label,
                    tolerances[order - 1]
                );
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Gate 5 — the analytic `charge.alpb` F_R row under CPCM-X vs the FD row
// ---------------------------------------------------------------------------

/// The FD row's step for gate 5, the same `1e-4` `jet::alpb_slice` uses: the
/// production step `1e-3` would need a `5e-3` margin that no orientation of a
/// real molecule clears at the production grid. The production-step comparison
/// is printed alongside for the record.
const GATE5_FD_STEP: f64 = 1.0e-4;

fn cpcm_state(
    positions: &[[f64; 3]],
    numbers: &[u8],
    total_charge: i32,
    solvent: &str,
) -> (
    crate::calculator::GxtbCalculator,
    crate::molecule::Molecule,
    crate::integrals::GeneratedScfOptions,
    crate::integrals::GeneratedScfState,
) {
    use crate::molecule::{Atom, Molecule};
    let calculator = crate::calculator::GxtbCalculator::new(
        crate::parameters::ParameterStore::from_path("data/parameters").expect("parameters"),
    );
    let atoms = numbers
        .iter()
        .zip(positions.iter())
        .map(|(&atomic_number, &position)| Atom {
            atomic_number,
            position,
        })
        .collect();
    let molecule = Molecule::new(atoms, total_charge).expect("molecule");
    let mut options = crate::integrals::GeneratedScfOptions::default();
    options.solvation = Some(
        SolvationRequest::cpcm_from_solvent_name("data/parameters", solvent).expect("cpcm request"),
    );
    options.include_derivative_buffers = true;
    options.scf.energy_tolerance = 1.0e-11;
    options.scf.density_tolerance = 1.0e-9;
    options.scf.residual_tolerance = 1.0e-9;
    let generated = calculator
        .generate_scf_state(&molecule, options.clone())
        .expect("solvated SCF state");
    (calculator, molecule, options, generated)
}

#[test]
fn a11_gate5_analytic_cpcm_fock_geometry_row_matches_the_fd_row() {
    let production_grid = SolvationRequest::cpcm_from_solvent_name("data/parameters", "water")
        .expect("cpcm request")
        .grid_size;
    for (fixture, total_charge, solvent) in
        [(water("water"), 0, "water"), (water("hexane"), 0, "hexane")]
    {
        let (positions, margin) =
            end_margin_orientation(&fixture, production_grid, 5.0 * GATE5_FD_STEP);
        println!(
            "[{} / {solvent}] gate 5: switch-band margin {margin:.3e} bohr (5h = {:.1e})",
            fixture.label,
            5.0 * GATE5_FD_STEP
        );
        let (calculator, molecule, options, generated) =
            cpcm_state(&positions, &fixture.numbers, total_charge, solvent);
        let density = generated
            .electronic_state
            .density
            .as_ref()
            .expect("density")
            .clone();
        let ndof = 3 * molecule.len();
        let mut worst = 0.0f64;
        let mut worst_production_step = 0.0f64;
        let mut scale = 0.0f64;
        for coordinate in 0..ndof {
            let terms = analytic_fock_geometry_terms(
                &calculator,
                &molecule,
                &options,
                &generated,
                &density,
                coordinate,
                None,
            )
            .expect("analytic F_R terms");
            let analytic = &terms
                .iter()
                .find(|(name, _)| *name == "charge.alpb")
                .expect("the analytic charge.alpb row")
                .1;
            let reference = fallback_channel_fock_geometry_term(
                &calculator,
                &molecule,
                &options,
                &density,
                coordinate,
                GATE5_FD_STEP,
                "charge.alpb",
            )
            .expect("FD charge.alpb row");
            let production = fallback_channel_fock_geometry_term(
                &calculator,
                &molecule,
                &options,
                &density,
                coordinate,
                FOCK_GEOMETRY_FALLBACK_FD_STEP,
                "charge.alpb",
            )
            .expect("FD charge.alpb row at the production step");
            for i in 0..analytic.nrows() {
                for j in 0..analytic.ncols() {
                    worst = worst.max((analytic[(i, j)] - reference[(i, j)]).abs());
                    worst_production_step =
                        worst_production_step.max((analytic[(i, j)] - production[(i, j)]).abs());
                    scale = scale.max(reference[(i, j)].abs());
                }
            }
        }
        println!(
            "[{} / {solvent}] gate 5: analytic CPCM charge.alpb F_R vs FD row at 1e-4: \
             {worst:.3e} Eh/bohr^2 (max |row| {scale:.3e}); vs the production-step FD row \
             at 1e-3: {worst_production_step:.3e}",
            fixture.label
        );
        assert!(
            scale > 1.0e-4,
            "[{} / {solvent}] gate 5 is vacuous: max |F_R| = {scale:.3e}",
            fixture.label
        );
        // MEASURED: 5.9e-10 (water) and 2.3e-10 (hexane) Eh/bohr^2 against the
        // 1e-4 FD row, on rows of size 1.2e-1 and 4.5e-2. Four orders tighter
        // than the ALPB sibling gate, and the reason is the model: ALPB carries
        // the C1 SASA smoothing, whose one-sided second derivative sets a 1e-5
        // floor, while the CPCM cavity is C2 everywhere and the residual here is
        // the FD row own O(h^2) truncation (visible as the 5.9e-8 / 2.3e-8
        // printed for the 10x coarser production step: the ratio is 100, i.e.
        // exactly h^2).
        assert!(
            worst <= 1.0e-8,
            "[{} / {solvent}] analytic CPCM charge.alpb F_R row vs the FD row: {worst:.3e} \
             Eh/bohr^2 exceeds the 1e-8 floor set by the FD row own truncation",
            fixture.label
        );
    }
}

// ---------------------------------------------------------------------------
// Gate 6 — the fixed-charge Hessian blocks vs the production force
// ---------------------------------------------------------------------------

/// The fixed-charge second derivatives of the CPCM energy (the primitives the
/// frozen-`P` CPCM Hessian block is assembled from) against
/// Richardson-arbitrated central differences of the PRODUCTION fixed-charge
/// force [`gradient`], plus `∂(Gq)_B/∂R_{A,α}` against differences of the
/// production operator's own charge potential.
///
/// `gradient` is the hand-written variational force — `σᵀdAσ/(2f) + σᵀdBq`
/// with no `dσ` at all — so this compares two genuinely different routes: the
/// block carries `d²(A⁻¹)` through the Jet recursion, the reference reaches the
/// same number by differencing a formula that never mentions it.
#[test]
fn a11_gate6_fixed_charge_blocks_match_differences_of_the_production_force() {
    for fixture in [dinitrogen("water"), water("water")] {
        let (positions, margin) = end_margin_orientation(&fixture, SLICE_GRID, 5.0 * STEP_CAP);
        let step = (margin / 5.0).min(STEP_CAP);
        println!(
            "[{}] gate 6: switch-band margin {margin:.3e} bohr -> h = {step:.3e}",
            fixture.label
        );
        assert!(
            step >= STEP_FLOOR,
            "[{}] gate 6: h = {step:.3e} below the floor {STEP_FLOOR:.1e}",
            fixture.label
        );
        let nat = fixture.numbers.len();
        let forces: Memo<Vec<[f64; 3]>> = Memo::new();
        let potentials: Memo<Vec<f64>> = Memo::new();
        let force_at = |moved: usize, axis: usize, t: f64| -> Vec<[f64; 3]> {
            let tag = u64::try_from(3 * moved + axis).expect("coordinate");
            forces.get_or(tag, t, || {
                let mut shifted = positions.clone();
                shifted[moved][axis] += t;
                gradient(
                    &fixture.model,
                    &shifted,
                    &fixture.numbers,
                    &fixture.charges,
                    SLICE_GRID,
                )
                .expect("production force")
            })
        };
        let potential_at = |moved: usize, axis: usize, t: f64| -> Vec<f64> {
            let tag = u64::try_from(3 * moved + axis).expect("coordinate");
            potentials.get_or(tag, t, || {
                let mut shifted = positions.clone();
                shifted[moved][axis] += t;
                build_state(&fixture.model, &shifted, &fixture.numbers, SLICE_GRID)
                    .expect("state")
                    .charge_potential(&fixture.charges)
            })
        };

        let mut worst = 0.0f64;
        let mut scale = NON_VACUITY_FLOOR;
        let mut worst_ratio_gap = 0.0f64;
        let mut compared = 0usize;
        let mut analytic: Vec<(f64, f64)> = Vec::new();
        for atom_a in 0..nat {
            let (diagonal, potential_gradient) = fixed_charge_atom_block(
                &fixture.model,
                &positions,
                &fixture.numbers,
                &fixture.charges,
                atom_a,
                SLICE_GRID,
            )
            .expect("atom block");
            for alpha in 0..3 {
                for beta in 0..3 {
                    let (estimate, _, _) =
                        arbitrated(|t| force_at(atom_a, alpha, t)[atom_a][beta], step, 0.0)
                            .unwrap_or_else(|err| {
                                panic!("[{}] atom {atom_a} {alpha}{beta}: {err}", fixture.label)
                            });
                    worst_ratio_gap = worst_ratio_gap.max((estimate.ratio - 4.0).abs());
                    scale = scale.max(estimate.richardson.abs());
                    analytic.push((diagonal[alpha][beta], estimate.richardson));
                }
                for (target, row) in potential_gradient.iter().enumerate() {
                    let (estimate, _, _) =
                        arbitrated(|t| potential_at(atom_a, alpha, t)[target], step, 0.0)
                            .unwrap_or_else(|err| {
                                panic!(
                                    "[{}] potential gradient {target}/{atom_a}{alpha}: {err}",
                                    fixture.label
                                )
                            });
                    worst_ratio_gap = worst_ratio_gap.max((estimate.ratio - 4.0).abs());
                    scale = scale.max(estimate.richardson.abs());
                    analytic.push((row[alpha], estimate.richardson));
                }
            }
            for atom_b in (atom_a + 1)..nat {
                let cross = fixed_charge_pair_block(
                    &fixture.model,
                    &positions,
                    &fixture.numbers,
                    &fixture.charges,
                    atom_a,
                    atom_b,
                    SLICE_GRID,
                )
                .expect("pair block");
                for alpha in 0..3 {
                    for beta in 0..3 {
                        let (estimate, _, _) =
                            arbitrated(|t| force_at(atom_a, alpha, t)[atom_b][beta], step, 0.0)
                                .unwrap_or_else(|err| {
                                    panic!(
                                        "[{}] pair {atom_a}{alpha}/{atom_b}{beta}: {err}",
                                        fixture.label
                                    )
                                });
                        worst_ratio_gap = worst_ratio_gap.max((estimate.ratio - 4.0).abs());
                        scale = scale.max(estimate.richardson.abs());
                        analytic.push((cross[alpha][beta], estimate.richardson));
                    }
                }
            }
        }
        for (value, reference) in &analytic {
            record(&mut worst, *value, *reference, scale);
            compared += 1;
        }
        println!(
            "[{}] gate 6: {compared} comparisons, worst {worst:.3e} relative (scale \
             {scale:.3e}, worst |ratio-4| {worst_ratio_gap:.3})",
            fixture.label
        );
        assert!(
            compared >= 18,
            "[{}] only {compared} comparisons",
            fixture.label
        );
        assert!(
            scale > 1.0e-6,
            "[{}] gate 6 is vacuous: scale {scale:.3e}",
            fixture.label
        );
        // Measured: 1.4e-8 (N2), 5.1e-10 (water), relative to the family max.
        assert!(
            worst <= 1.0e-7,
            "[{}] fixed-charge CPCM blocks vs differences of the production force: \
             {worst:.3e} > 1e-7",
            fixture.label
        );
    }
}

/// `fixed_charge_pair_block` refuses its own diagonal rather than answering
/// with a redundant six-direction Jet.
#[test]
fn a11_pair_block_refuses_the_diagonal() {
    let fixture = dinitrogen("water");
    let error = fixed_charge_pair_block(
        &fixture.model,
        &fixture.positions,
        &fixture.numbers,
        &fixture.charges,
        1,
        1,
        SLICE_GRID,
    )
    .expect_err("the diagonal block must be refused");
    assert!(
        error.to_string().contains("fixed_charge_atom_block"),
        "the refusal must name the right route: {error}"
    );
}
