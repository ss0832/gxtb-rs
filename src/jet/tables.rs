// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Compile-time index tables behind [`Jet`](super::Jet): the coefficient count,
//! the graded-lex multi-index list, the product (index-addition) table, the
//! multi-index factorials and two helper tables for the truncated convolution.
//!
//! Everything here is a `const fn` evaluated once per `Jet` instantiation
//! (as associated consts of the generic impl), so the runtime paths only index
//! into read-only tables. The functions are written as plain `while` loops with
//! mutable locals — the subset of Rust that is `const`-stable on the crate's
//! floor toolchain (`rust-version = 1.87`, no `#![feature]`).
//!
//! # Ordering convention (`CONV-TAYLOR` companion)
//! Multi-indices `α ∈ ℕ^D` with `|α| ≤ ORDER` are listed in **graded
//! lexicographic** order: all of degree 0, then all of degree 1, …; within a
//! degree block, in *descending* lexicographic order of the exponent tuple
//! (the first variable's exponent decreases first). For `D = 3, ORDER = 2`:
//!
//! ```text
//! 0: (0,0,0)
//! 1: (1,0,0)   2: (0,1,0)   3: (0,0,1)
//! 4: (2,0,0)   5: (1,1,0)   6: (1,0,1)   7: (0,2,0)   8: (0,1,1)   9: (0,0,2)
//! ```
//!
//! Two consequences the accessors rely on: the first-order coefficient of
//! direction `d` sits at index `1 + d`, and every prefix `0..ncoef(D, k)` of
//! the list is exactly the set of indices with degree `≤ k`.

/// Number of multi-indices in `d` variables with total degree `≤ order`,
/// i.e. `binom(d + order, order)`.
///
/// This is the coefficient count `N` of `Jet<d, order, N>`; the `Jet`
/// constructors assert `N == ncoef(D, ORDER)` at compile time.
///
/// ```
/// use gxtb_rs::jet::tables::ncoef;
/// assert_eq!(ncoef(1, 4), 5);
/// assert_eq!(ncoef(4, 4), 70);
/// assert_eq!(ncoef(6, 4), 210);
/// assert_eq!(ncoef(3, 2), 10);
/// ```
pub const fn ncoef(d: usize, order: usize) -> usize {
    // binom(d + order, order) = Π_{k=1..order} (d + k) / k, exact at every
    // step because the running value is binom(d + k, k) itself.
    let mut result = 1usize;
    let mut k = 1usize;
    while k <= order {
        result = result * (d + k) / k;
        k += 1;
    }
    result
}

/// Number of compositions of `n` into `parts` non-negative parts,
/// `binom(n + parts - 1, parts - 1)`; `parts ≥ 1`.
const fn compositions(n: usize, parts: usize) -> usize {
    ncoef(parts - 1, n)
}

/// Total degree `|α|` of a multi-index.
pub const fn degree<const D: usize>(alpha: &[u8; D]) -> usize {
    let mut total = 0usize;
    let mut d = 0;
    while d < D {
        total += alpha[d] as usize;
        d += 1;
    }
    total
}

/// Position of the multi-index `alpha` in the graded-lex list of
/// [`multi_indices`], or `None` when `|α| > ORDER` (the coefficient is
/// truncated away).
///
/// Closed-form ranking, `O(D·ORDER)` integer operations and no table
/// lookup — usable in `const` context to pin an index at compile time:
///
/// ```
/// use gxtb_rs::jet::tables::index_of;
/// const MIXED: Option<usize> = index_of::<4, 4>(&[1, 1, 1, 1]);
/// assert_eq!(MIXED, Some(35 + 14)); // degree-4 block starts at 35
/// assert_eq!(index_of::<4, 4>(&[0, 0, 0, 4]), Some(69)); // last of 70
/// assert_eq!(index_of::<3, 2>(&[1, 0, 1]), Some(6));
/// assert_eq!(index_of::<3, 2>(&[1, 1, 1]), None);
/// ```
pub const fn index_of<const D: usize, const ORDER: usize>(alpha: &[u8; D]) -> Option<usize> {
    let total = degree(alpha);
    if total > ORDER {
        return None;
    }
    // Offset of the degree block = number of multi-indices of lower degree.
    let mut index = if total == 0 { 0 } else { ncoef(D, total - 1) };
    // Within the block (descending lex): count the compositions that precede
    // `alpha`, one leading component at a time. With `remaining` still to be
    // distributed over components `i..D`, every composition whose component
    // `i` exceeds `alpha[i]` comes first.
    let mut remaining = total;
    let mut i = 0;
    while i + 1 < D {
        let a = alpha[i] as usize;
        let parts_after = D - i - 1;
        let mut b = a + 1;
        while b <= remaining {
            index += compositions(remaining - b, parts_after);
            b += 1;
        }
        remaining -= a;
        i += 1;
    }
    Some(index)
}

/// The graded-lex list of all multi-indices with `|α| ≤ ORDER`
/// (`N == ncoef(D, ORDER)` entries).
pub const fn multi_indices<const D: usize, const ORDER: usize, const N: usize>() -> [[u8; D]; N] {
    let mut table = [[0u8; D]; N];
    let mut pos = 0usize;
    let mut total = 0usize;
    while total <= ORDER {
        // First composition of `total` in descending lex: (total, 0, …, 0).
        let mut alpha = [0u8; D];
        alpha[0] = total as u8;
        loop {
            table[pos] = alpha;
            pos += 1;
            // Successor: find the rightmost non-zero component before the
            // last one, move one unit from it to the next slot together with
            // everything that sat in the last slot.
            let mut i = D - 1;
            let mut found = false;
            while i > 0 {
                i -= 1;
                if alpha[i] > 0 {
                    found = true;
                    break;
                }
            }
            if !found {
                break;
            }
            let tail = alpha[D - 1];
            alpha[D - 1] = 0;
            alpha[i] -= 1;
            alpha[i + 1] += tail + 1;
        }
        total += 1;
    }
    table
}

/// Degree `|α_i|` of every listed multi-index.
pub const fn degree_table<const D: usize, const N: usize>(indices: &[[u8; D]; N]) -> [u8; N] {
    let mut table = [0u8; N];
    let mut i = 0;
    while i < N {
        table[i] = degree(&indices[i]) as u8;
        i += 1;
    }
    table
}

/// Product table: entry `[i][j]` is the position of `α_i + α_j` in the list,
/// or `u16::MAX` when `|α_i| + |α_j| > ORDER` (the term is truncated).
///
/// Symmetric by construction (`α_i + α_j = α_j + α_i`).
pub const fn product_table<const D: usize, const ORDER: usize, const N: usize>(
    indices: &[[u8; D]; N],
) -> [[u16; N]; N] {
    let degrees = degree_table::<D, N>(indices);
    let mut table = [[u16::MAX; N]; N];
    let mut i = 0;
    while i < N {
        let mut j = i;
        while j < N {
            if degrees[i] as usize + degrees[j] as usize <= ORDER {
                let mut sum = [0u8; D];
                let mut d = 0;
                while d < D {
                    sum[d] = indices[i][d] + indices[j][d];
                    d += 1;
                }
                if let Some(target) = index_of::<D, ORDER>(&sum) {
                    table[i][j] = target as u16;
                    table[j][i] = target as u16;
                }
            }
            j += 1;
        }
        i += 1;
    }
    table
}

/// For every index `i`, the number of list positions `j` whose degree
/// satisfies `|α_i| + |α_j| ≤ ORDER`. Because the list is graded, those `j`
/// are exactly the prefix `0..count`, which lets the truncated convolution
/// loop over `j` without consulting the truncation marker.
pub const fn partner_count_table<const D: usize, const ORDER: usize, const N: usize>(
    indices: &[[u8; D]; N],
) -> [u16; N] {
    let mut table = [0u16; N];
    let mut i = 0;
    while i < N {
        let free = ORDER - degree(&indices[i]);
        table[i] = ncoef(D, free) as u16;
        i += 1;
    }
    table
}

/// `α! = Π_d α_d!` for every listed multi-index, as exactly representable
/// `f64` integers (`≤ 24` per component for `ORDER ≤ 4`).
pub const fn factorial_table<const D: usize, const N: usize>(indices: &[[u8; D]; N]) -> [f64; N] {
    let mut table = [1.0f64; N];
    let mut i = 0;
    while i < N {
        let mut product = 1u64;
        let mut d = 0;
        while d < D {
            let mut k = indices[i][d] as u64;
            while k > 1 {
                product *= k;
                k -= 1;
            }
            d += 1;
        }
        table[i] = product as f64;
        i += 1;
    }
    table
}

/// Position of `e_a + e_b` (the second-order coefficient coupling directions
/// `a` and `b`) for every pair, or `u16::MAX` when `ORDER < 2`.
pub const fn pair_index_table<const D: usize, const ORDER: usize>() -> [[u16; D]; D] {
    let mut table = [[u16::MAX; D]; D];
    let mut a = 0;
    while a < D {
        let mut b = 0;
        while b < D {
            let mut alpha = [0u8; D];
            alpha[a] += 1;
            alpha[b] += 1;
            if let Some(target) = index_of::<D, ORDER>(&alpha) {
                table[a][b] = target as u16;
            }
            b += 1;
        }
        a += 1;
    }
    table
}
