// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Proofs with [Kani](https://model-checking.github.io/kani/) over the file the
//! program itself compiles. Run `cargo kani` in this directory.
//!
//! Kani also checks every arithmetic operation for overflow and every remainder
//! for a zero divisor, so each proof below says that too.

#[allow(dead_code)]
#[path = "../../../src/index_maps.rs"]
mod index_maps;

#[cfg(kani)]
mod proofs {
    use super::index_maps::*;

    /// Any torus of one to `most` cells along each axis.
    fn torus(most: usize) -> [usize; 3] {
        let factors: [usize; 3] = kani::any();
        kani::assume(factors.iter().all(|&f| (1..=most).contains(&f)));
        factors
    }

    fn cell(factors: [usize; 3]) -> usize {
        let cell = kani::any();
        kani::assume(cell < factors[0] * factors[1] * factors[2]);
        cell
    }

    #[kani::proof]
    fn a_cell_and_its_indices_determine_each_other() {
        let factors = torus(8);
        let c = cell(factors);
        let indices = cell_indices(factors, c);
        assert!((0..3).all(|axis| indices[axis] < factors[axis]));
        assert!(cell_of(factors, indices) == c);
    }

    #[kani::proof]
    fn a_difference_is_a_cell_and_adds_up() {
        let factors = torus(5);
        let (a, b) = (cell(factors), cell(factors));
        let d = difference(factors, a, b);
        assert!(d < factors[0] * factors[1] * factors[2]);
        // a + d = b on every axis.
        let (a, b, d) =
            (cell_indices(factors, a), cell_indices(factors, b), cell_indices(factors, d));
        assert!((0..3).all(|axis| (a[axis] + d[axis]) % factors[axis] == b[axis]));
    }

    #[kani::proof]
    fn the_first_cell_is_zero_and_negation_undoes_itself() {
        let factors = torus(5);
        let c = cell(factors);
        assert!(difference(factors, 0, c) == c);
        assert!(difference(factors, c, c) == 0);
        assert!(negated(factors, negated(factors, c)) == c);
    }

    /// Different columns of one block row lie in different relative cells: the
    /// copies of the first row never overwrite one another.
    #[kani::proof]
    fn different_cells_have_different_differences() {
        let factors = torus(4);
        let (from, a, b) = (cell(factors), cell(factors), cell(factors));
        kani::assume(a != b);
        assert!(difference(factors, from, a) != difference(factors, from, b));
    }

    /// The list of pairs `i ≤ j` has no gap, no double and no entry outside.
    #[kani::proof]
    #[kani::solver(kissat)]
    fn pairs_fill_their_list() {
        let count: usize = kani::any();
        kani::assume((1..=255).contains(&count));
        let (i, j): (usize, usize) = kani::any();
        kani::assume(i <= j && j < count);
        let index = upper_pair_index(count, i, j);
        assert!(index < count * (count + 1) / 2);
        assert!((index == 0) == (i == 0 && j == 0));
        // The next pair in the row-by-row order is the next place.
        if j + 1 < count {
            assert!(upper_pair_index(count, i, j + 1) == index + 1);
        } else if i + 1 < count {
            assert!(upper_pair_index(count, i + 1, i + 1) == index + 1);
        } else {
            assert!(index + 1 == count * (count + 1) / 2);
        }
    }

    /// A chosen element of a chosen matrix is visited exactly once, and nothing
    /// outside the matrix is.
    #[kani::proof]
    #[kani::unwind(4)]
    fn tiles_visit_every_element_once() {
        let (rows, columns): (usize, usize) = kani::any();
        // Two tiles a side, the last one cut or not.
        kani::assume(rows <= 3 && columns <= 3);
        let (i, j): (usize, usize) = kani::any();
        kani::assume(i < rows && j < columns);
        let mut visits = 0;
        for_each_tile::<2>(rows, columns, |r, c| {
            assert!(r < rows && c < columns);
            if (r, c) == (i, j) {
                visits += 1;
            }
        });
        assert!(visits == 1);
    }
}
