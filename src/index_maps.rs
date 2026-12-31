// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Integer maps of the periodic loops.
//!
//! They stand alone, on the standard library, so that `validation/kani` can
//! compile this very file and prove that no index leaves its range, that no
//! arithmetic overflows and that every element is visited once.

/// The indices of a cell on a torus of `factors` cells, the last axis running
/// fastest.
pub(crate) fn cell_indices(factors: [usize; 3], cell: usize) -> [usize; 3] {
    [
        cell / (factors[1] * factors[2]),
        cell / factors[2] % factors[1],
        cell % factors[2],
    ]
}

/// The inverse of [`cell_indices`].
pub(crate) fn cell_of(factors: [usize; 3], indices: [usize; 3]) -> usize {
    (indices[0] * factors[1] + indices[1]) * factors[2] + indices[2]
}

/// The cell `to − from`.
pub(crate) fn difference(factors: [usize; 3], from: usize, to: usize) -> usize {
    let (from, to) = (cell_indices(factors, from), cell_indices(factors, to));
    let relative = |axis: usize| (to[axis] + factors[axis] - from[axis]) % factors[axis];
    cell_of(factors, [relative(0), relative(1), relative(2)])
}

/// The cell `−point`.
pub(crate) fn negated(factors: [usize; 3], point: usize) -> usize {
    difference(factors, point, 0)
}

/// The place of the pair `i ≤ j < count` in a row-by-row list of such pairs.
pub(crate) fn upper_pair_index(count: usize, i: usize, j: usize) -> usize {
    i * (2 * count - i + 1) / 2 + (j - i)
}

/// `f(i, j)` for every element, tile by tile: an element and its mirror image
/// stay in the cache together. For work whose elements do not depend on one
/// another.
pub(crate) fn for_each_tile<const TILE: usize>(
    rows: usize,
    columns: usize,
    mut f: impl FnMut(usize, usize),
) {
    for top in (0..rows).step_by(TILE) {
        for left in (0..columns).step_by(TILE) {
            for i in top..(top + TILE).min(rows) {
                for j in left..(left + TILE).min(columns) {
                    f(i, j);
                }
            }
        }
    }
}
