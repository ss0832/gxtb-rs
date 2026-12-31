// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.

//! Symmetric densities C diag(w) Cᵀ, including negative energy weights.
//! See [axtb 0.2.0, weighted_outer_sym](https://github.com/atomsforhumanity/axtb/blob/65d0f64a9a8211f73b0738ff908b7a414975f50b/crates/base/src/linalg/density.rs)
//! and [faer 0.24 triangular matrix products](https://docs.rs/faer/0.24.0/faer/linalg/matmul/triangular/fn.matmul.html).
//! Each selected column is retained, including subnormal or negative weights.

use crate::matrix::Matrix;
use faer::linalg::matmul::triangular::{BlockStructure, matmul};
use faer::{Accum, MatMut, MatRef, Par};
use std::cell::Cell;

pub(super) const BLOCKED_MIN_DIM: usize = 64;

#[derive(Default)]
struct DensityWorkspace {
    weighted: Vec<f64>,
    selected: Vec<f64>,
}

thread_local! {
    // A `Cell`, taken for the product and put back after it, never borrowed
    // across it: the product runs on faer's rayon pool, and a rayon worker
    // waiting there runs other queued work on the same thread, which may be
    // another density on this thread (a finite-difference Hessian, a
    // caller's own parallel loop). A `RefCell` held across that wait
    // panicked with "already borrowed" (1299 of 60 000 calls on 4 threads).
    // A nested call now takes an empty workspace and allocates its own.
    static WORKSPACE: Cell<DensityWorkspace> = Cell::new(DensityWorkspace::default());
}

// Test-only: a product to run on this thread while the next blocked
// product is in progress, as a rayon worker does with queued work.
#[cfg(test)]
thread_local! {
    static NESTED: std::cell::RefCell<Option<Box<dyn FnOnce()>>> = const { std::cell::RefCell::new(None) };
}

pub(super) fn occupied_outer_product(c: &Matrix, orbitals: &[(usize, f64)]) -> Matrix {
    let n = c.nrows();
    let mut density = Matrix::zeros(n, n);
    if orbitals.is_empty() {
        return density;
    }
    if n >= BLOCKED_MIN_DIM {
        let mut work = WORKSPACE.take();
        #[cfg(test)]
        if let Some(nested) = NESTED.with_borrow_mut(Option::take) {
            nested();
        }
        work.contract(c, orbitals, &mut density);
        WORKSPACE.set(work);
    } else {
        for &(column, weight) in orbitals {
            for i in 0..n {
                let weighted = weight * c[(i, column)];
                for j in 0..=i {
                    density[(i, j)] += weighted * c[(j, column)];
                }
            }
        }
    }
    for row in 0..n {
        for col in 0..row {
            density[(col, row)] = density[(row, col)];
        }
    }
    density
}

impl DensityWorkspace {
    fn contract(&mut self, c: &Matrix, orbitals: &[(usize, f64)], density: &mut Matrix) {
        let n = c.nrows();
        let k = orbitals.len();
        self.weighted.resize(n * k, 0.0);
        let start = orbitals[0].0;
        let consecutive = orbitals
            .iter()
            .enumerate()
            .all(|(i, &(column, _))| column == start + i);
        if !consecutive {
            self.selected.resize(n * k, 0.0);
        }
        for row in 0..n {
            for (slot, &(column, weight)) in orbitals.iter().enumerate() {
                let value = c[(row, column)];
                self.weighted[row * k + slot] = weight * value;
                if !consecutive {
                    self.selected[row * k + slot] = value;
                }
            }
        }
        let plain = if consecutive {
            MatRef::from_row_major_slice(c.data(), n, c.ncols()).subcols(start, k)
        } else {
            MatRef::from_row_major_slice(&self.selected[..n * k], n, k)
        };
        matmul(
            MatMut::from_row_major_slice_mut(density.data_mut(), n, n),
            BlockStructure::TriangularLower,
            Accum::Replace,
            MatRef::from_row_major_slice(&self.weighted, n, k),
            BlockStructure::Rectangular,
            plain.transpose(),
            BlockStructure::Rectangular,
            1.0,
            Par::rayon(0),
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Many products at once on a rayon pool, as a finite-difference Hessian
    /// or a caller's own parallel loop does. Counts the calls that panic.
    fn parallel_panics(n: usize, tasks: usize, threads: usize) -> usize {
        use rayon::prelude::*;
        let mut c = Matrix::zeros(n, n);
        for (i, x) in c.data_mut().iter_mut().enumerate() {
            *x = (i as f64).sin();
        }
        let orbitals: Vec<(usize, f64)> = (0..n / 2).map(|i| (i, 2.0)).collect();
        let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap();
        let bad = std::sync::atomic::AtomicUsize::new(0);
        pool.install(|| {
            (0..tasks).into_par_iter().for_each(|_| {
                let call = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    occupied_outer_product(&c, &orbitals)
                }));
                if call.is_err() {
                    bad.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                }
            });
        });
        bad.into_inner()
    }

    /// The schedule that panicked, made certain: while one blocked product
    /// is in progress on a thread, a second one runs on the same thread (what
    /// a rayon worker does with queued work while it waits inside faer).
    /// Both must finish and give the products they give alone. With the
    /// workspace borrowed across the product this panics on every run.
    #[test]
    fn a_product_nested_inside_another_on_one_thread_completes() {
        for (outer_n, inner_n) in [(64, 64), (64, 113), (113, 64), (64, 7)] {
            let matrix = |n: usize, phase: f64| {
                let mut c = Matrix::zeros(n, n);
                for (i, x) in c.data_mut().iter_mut().enumerate() {
                    *x = (i as f64 * 0.37 + phase).sin();
                }
                c
            };
            let outer = matrix(outer_n, 0.1);
            let inner = matrix(inner_n, 0.7);
            let outer_orbitals: Vec<(usize, f64)> = (0..outer_n / 2).map(|i| (i, 2.0)).collect();
            let inner_orbitals: Vec<(usize, f64)> = vec![(0, 1.0), (2, 0.5), (3, -0.25)];
            let alone_outer = occupied_outer_product(&outer, &outer_orbitals);
            let alone_inner = occupied_outer_product(&inner, &inner_orbitals);
            let nested_result = std::rc::Rc::new(std::cell::RefCell::new(None));
            let slot = nested_result.clone();
            let inner_copy = inner.clone();
            let inner_orbitals_copy = inner_orbitals.clone();
            NESTED.with_borrow_mut(|n| {
                *n = Some(Box::new(move || {
                    *slot.borrow_mut() = Some(occupied_outer_product(&inner_copy, &inner_orbitals_copy));
                }))
            });
            let with_nested = occupied_outer_product(&outer, &outer_orbitals);
            assert!(NESTED.with_borrow(Option::is_none), "the nested product did not run");
            let nested = nested_result.borrow_mut().take().expect("nested product");
            assert_eq!(with_nested.data(), alone_outer.data(), "{outer_n} {inner_n}");
            assert_eq!(nested.data(), alone_inner.data(), "{outer_n} {inner_n}");
            // The workspace still works afterwards.
            assert_eq!(occupied_outer_product(&outer, &outer_orbitals).data(), alone_outer.data());
        }
    }

    /// The real schedule on a rayon pool. Whether a worker steals inside
    /// faer is up to the scheduler (with the borrowed workspace: 0, 0 and
    /// 1299 panics in three rounds of 20 000 calls), so this cannot fail on
    /// every run of the old code; the test above makes the same schedule
    /// certain. Ten rounds take about a second.
    #[test]
    fn parallel_products_on_a_rayon_pool_never_panic() {
        let n: usize = std::env::var("N").ok().and_then(|v| v.parse().ok()).unwrap_or(64);
        let tasks: usize = std::env::var("TASKS").ok().and_then(|v| v.parse().ok()).unwrap_or(20000);
        let mut total = 0;
        for round in 0..10 {
            let panics = parallel_panics(n, tasks, 4);
            eprintln!("round {round}: n {n} tasks {tasks} panics {panics}");
            total += panics;
        }
        assert_eq!(total, 0);
    }

    #[test]
    fn signed_and_fractional_weights_match_every_entry() {
        for n in [7, 64, 113] {
            let m = 5;
            let c = Matrix::from_vec(n, m, (0..n * m).map(|i| (i as f64 + 0.25).sin()).collect())
                .unwrap();
            for selected in [
                vec![(0, -2.0), (1, 0.55), (2, -0.125), (3, 0.0), (4, 1e-17)],
                vec![(4, 1e-17), (2, -0.125), (0, 0.55)],
                vec![(3, -1e-150)],
                vec![(3, -1e-302)],
            ] {
                let result = occupied_outer_product(&c, &selected);
                for i in 0..n {
                    for j in 0..n {
                        let reference: f64 = selected
                            .iter()
                            .map(|&(col, w)| c[(i, col)] * (w * c[(j, col)]))
                            .sum();
                        let scale: f64 = selected
                            .iter()
                            .map(|&(col, w)| (c[(i, col)] * w * c[(j, col)]).abs())
                            .sum();
                        assert!(
                            (result[(i, j)] - reference).abs()
                                <= 4.0 * f64::EPSILON * scale + 2.0 * f64::from_bits(1),
                            "{n} {i} {j}"
                        );
                        assert_eq!(result[(i, j)].to_bits(), result[(j, i)].to_bits());
                    }
                }
            }
        }
    }
}
