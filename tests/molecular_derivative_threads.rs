// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Thread-count bit-identity of the PARALLEL molecular derivative loops
//! (design §12 PERF, the molecular-derivative wave).
//!
//! These routes now run their independent work items at once and fold the
//! results in the serial order:
//! * the open-shell UCPHF Hessian columns;
//! * the lambda+ri stencil columns of the frozen Hessian;
//! * the first-order nuclear legs, closed and open shell (the fixed cost of
//!   the cubic and quartic force constants and of the excited-state Hessian);
//! * the quartic engine's frozen pair objects and quadruples;
//! * the excited-state Hessian's per-coordinate kernel objects and its
//!   frozen pair legs.
//!
//! Each item is computed by the same code on read-only inputs and placed by
//! position, so the result cannot depend on the schedule — and this file is
//! the falsifier that says so at the level of the public entries: the same
//! request under pool sizes 1, 3 and 7 (not powers of two, see
//! `thread_determinism.rs`) must give the same bits. A reduction whose
//! grouping followed the pool size, or a fold that followed completion order,
//! fails here on the first differing size.

use gxtb_rs::response::TdOptions;
use gxtb_rs::response::cubic_force::{AnalyticCubicOptions, analytic_cubic_force_constants_along};
use gxtb_rs::response::excited_hessian::excited_state_hessian;
use gxtb_rs::response::quartic_force::{AnalyticQuarticOptions, analytic_quartic_force_constants};
use gxtb_rs::{Atom, GeneratedScfOptions, GxtbCalculator, Molecule, ParameterStore};

const POOL_SIZES: [usize; 3] = [1, 3, 7];

fn calculator() -> GxtbCalculator {
    GxtbCalculator::new(ParameterStore::from_path("data/parameters").expect("parameters"))
}

fn atom(atomic_number: u8, position: [f64; 3]) -> Atom {
    Atom {
        atomic_number,
        position,
    }
}

/// Distorted water (bohr), off every symmetry element.
fn water() -> Molecule {
    Molecule::new(
        vec![
            atom(8, [0.031, -0.017, -0.121]),
            atom(1, [0.214, 1.711, 1.152]),
            atom(1, [-0.203, 1.902, -0.935]),
        ],
        0,
    )
    .expect("water")
}

/// Distorted NH2 radical (bohr), doublet.
fn nh2() -> Molecule {
    Molecule::with_charge_and_multiplicity(
        vec![
            atom(7, [0.0, 0.019, 0.0]),
            atom(1, [0.038, 1.512, 1.181]),
            atom(1, [-0.028, -1.540, 1.143]),
        ],
        0,
        2,
    )
    .expect("NH2 radical")
}

fn bits(values: impl IntoIterator<Item = f64>) -> Vec<u64> {
    values.into_iter().map(f64::to_bits).collect()
}

/// Run `fingerprint` under every pool size and require the same bits.
fn assert_pool_size_cannot_move_a_bit(what: &str, fingerprint: impl Fn() -> Vec<u64> + Sync) {
    let mut reference: Option<Vec<u64>> = None;
    for threads in POOL_SIZES {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .expect("thread pool");
        let values = pool.install(&fingerprint);
        match &reference {
            None => {
                assert!(!values.is_empty(), "{what}: nothing was fingerprinted");
                reference = Some(values);
            }
            Some(first) => {
                assert_eq!(
                    first.len(),
                    values.len(),
                    "{what}, threads {threads}: length"
                );
                let moved = first
                    .iter()
                    .zip(values.iter())
                    .filter(|(a, b)| a != b)
                    .count();
                assert_eq!(
                    moved,
                    0,
                    "{what}, threads {threads}: {moved} of {} values changed with the pool size",
                    first.len()
                );
            }
        }
    }
}

#[test]
fn the_analytic_hessians_are_bit_identical_at_every_thread_count() {
    let calculator = calculator();
    for (what, molecule) in [("water", water()), ("NH2 radical", nh2())] {
        assert_pool_size_cannot_move_a_bit(&format!("analytic Hessian, {what}"), || {
            let report = gxtb_rs::hessian::analytic_hessian_report(
                &calculator,
                &molecule,
                &GeneratedScfOptions::default(),
            )
            .expect("analytic Hessian");
            bits(report.cartesian.data().iter().copied())
        });
    }
}

#[test]
fn the_legs_and_the_quartic_engine_are_bit_identical_at_every_thread_count() {
    let calculator = calculator();
    let options = GeneratedScfOptions::default();
    for (what, molecule, quadruples) in [
        ("water", water(), vec![[0, 1, 2, 3], [0, 0, 4, 4]]),
        ("NH2 radical", nh2(), vec![[0, 1, 2, 3]]),
    ] {
        assert_pool_size_cannot_move_a_bit(&format!("quartic force constants, {what}"), || {
            let quartic = analytic_quartic_force_constants(
                &calculator,
                &molecule,
                &options,
                &AnalyticQuarticOptions::default(),
                &quadruples,
            )
            .expect("quartic force constants");
            let patterns: Vec<Vec<[f64; 3]>> = (0..9)
                .map(|dof| {
                    let mut pattern = vec![[0.0; 3]; 3];
                    pattern[dof / 3][dof % 3] = 1.0;
                    pattern
                })
                .collect();
            let cubic = analytic_cubic_force_constants_along(
                &calculator,
                &molecule,
                &options,
                &AnalyticCubicOptions::default(),
                &patterns,
                &[[0, 4, 8], [2, 2, 5]],
            )
            .expect("cubic force constants");
            bits(quartic.values.iter().chain(cubic.values.iter()).copied())
        });
    }
}

#[test]
fn the_excited_state_hessian_is_bit_identical_at_every_thread_count() {
    let calculator = calculator();
    let td = TdOptions {
        n_states: 2,
        ..TdOptions::default()
    };
    assert_pool_size_cannot_move_a_bit("excited-state Hessian, water", || {
        let result = excited_state_hessian(
            &calculator,
            &water(),
            &GeneratedScfOptions::default(),
            &td,
            0,
            &gxtb_rs::response::ResponseSolverConfig::default(),
        )
        .expect("excited-state Hessian");
        bits(
            result
                .total_hessian
                .data()
                .iter()
                .chain(result.omega_hessian.data().iter())
                .copied(),
        )
    });
}
