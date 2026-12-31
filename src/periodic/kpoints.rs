// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Brillouin-zone sampling grids (periodic/THEORY.md §6).
//!
//! - Monkhorst–Pack: `f_i = (2n_i − N_i − 1)/(2N_i)`, `n_i = 1..N_i`
//!   (PRB 13, 5188). Symmetric under `k ↔ −k` as a set.
//! - Γ-centered: `f_i = n_i/N_i`, `n_i = 0..N_i−1`. Contains Γ and the exact
//!   FOLDING set of an `N₁×N₂×N₃` supercell at Γ — the k-folding identity
//!   gate (§9 gate 5) uses this kind. Symmetric under `k ↔ −k` modulo a
//!   reciprocal lattice vector.
//!
//! Full grids only (no symmetry reduction yet); equal weights `1/N_k`.

use super::lattice::Lattice;
use crate::error::{GxtbError, Result};

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum KGridKind {
    MonkhorstPack,
    GammaCentered,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct KPoint {
    /// Fractional coordinates in the reciprocal basis (`k = Σ f_i b_i`).
    pub fractional: [f64; 3],
    /// Cartesian k (bohr⁻¹).
    pub cartesian: [f64; 3],
    /// Integration weight (equal, `1/N_k`).
    pub weight: f64,
}

/// The number of points `N₁·N₂·N₃` of a grid, or of cells of a supercell.
///
/// # Errors
/// [`GxtbError::InvalidInput`] when the product leaves the range of `usize`.
/// An unchecked product wraps in a release build, and the loops over the grid
/// would then outgrow the storage reserved for it.
pub(crate) fn grid_points(divisions: [usize; 3]) -> Result<usize> {
    divisions
        .into_iter()
        .try_fold(1usize, |total, n| total.checked_mul(n))
        .ok_or_else(|| {
            GxtbError::InvalidInput(format!(
                "a grid of {divisions:?} divisions has more points than can be counted"
            ))
        })
}

/// An empty vector with room for `count` items, or a refusal instead of an
/// abort when the memory cannot be had.
pub(crate) fn reserve_points<T>(count: usize) -> Result<Vec<T>> {
    let mut storage = Vec::new();
    storage.try_reserve_exact(count).map_err(|error| {
        GxtbError::InvalidInput(format!("cannot allocate {count} grid entries: {error}"))
    })?;
    Ok(storage)
}

/// Fold a k grid onto its TIME-REVERSAL irreducible set.
///
/// For a system with no magnetic field the Hamiltonian obeys `H(−k) = H(k)*`,
/// so `ε_n(−k) = ε_n(k)` and `P(−k) = P(k)*`. The real-space density sum
/// `P(T) = Σ_k w_k Re[e^{−ik·T} P(k)]` therefore receives IDENTICAL
/// contributions from `k` and `−k`, and one of each pair can be dropped with
/// its partner's weight folded in.
///
/// TRIM points — those with `k ≡ −k` modulo a reciprocal lattice vector, i.e.
/// every fractional coordinate `0` or `1/2` — are their OWN partner and keep
/// weight `1×`. Doubling them is the classic off-by-one-half of this
/// reduction: it silently misweights Γ (always present on a Γ-centered grid)
/// and every zone-boundary point, giving a wrong density with no error.
///
/// Works for both kinds of [`KGridKind`]. A Monkhorst–Pack grid with an even
/// division has its points halfway between the multiples of `1/N`, so the
/// lookup uses multiples of `1/(2N)`, which hold every point of either kind.
///
/// Returns the kept points in their original order. The total weight is that
/// of the input.
pub fn time_reversal_reduce(kpoints: &[KPoint], grid: [usize; 3]) -> Vec<KPoint> {
    // Index the grid by its INTEGER coordinates in units of `1/(2N)`, so the
    // `−k` lookup is exact rather than a float comparison with a tolerance.
    let index_of = |k: &KPoint| -> [i64; 3] {
        let mut indices = [0i64; 3];
        for axis in 0..3 {
            let divisions = 2.0 * grid[axis] as f64;
            let raw = (k.fractional[axis] * divisions).round() as i64;
            indices[axis] = raw.rem_euclid(2 * grid[axis] as i64);
        }
        indices
    };
    let negate = |indices: [i64; 3]| -> [i64; 3] {
        let mut out = [0i64; 3];
        for axis in 0..3 {
            out[axis] = (-indices[axis]).rem_euclid(2 * grid[axis] as i64);
        }
        out
    };

    let all: Vec<[i64; 3]> = kpoints.iter().map(index_of).collect();
    let mut position: std::collections::HashMap<[i64; 3], usize> =
        std::collections::HashMap::with_capacity(all.len());
    for (slot, indices) in all.iter().enumerate() {
        position.entry(*indices).or_insert(slot);
    }

    let mut kept: Vec<KPoint> = Vec::new();
    let mut consumed = vec![false; kpoints.len()];
    for (slot, kpoint) in kpoints.iter().enumerate() {
        if consumed[slot] {
            continue;
        }
        consumed[slot] = true;
        let partner = negate(all[slot]);
        let mut weight = kpoint.weight;
        if partner != all[slot]
            && let Some(&other) = position.get(&partner)
            && other != slot
            && !consumed[other]
        {
            consumed[other] = true;
            weight += kpoints[other].weight;
        }
        kept.push(KPoint { weight, ..*kpoint });
    }
    // The pairing above already conserves the total weight; renormalizing would
    // only mask a pairing bug, so the sum is left as accumulated.
    kept
}

/// The full `N₁×N₂×N₃` k grid in deterministic lexicographic order. Along a
/// non-periodic lattice vector the Brillouin zone has no extent, so a division
/// other than 1 there is refused rather than sampling a direction that does
/// not exist.
pub fn kpoint_grid(lattice: &Lattice, grid: [usize; 3], kind: KGridKind) -> Result<Vec<KPoint>> {
    if grid.contains(&0) {
        return Err(GxtbError::InvalidInput(format!(
            "k grid divisions must be positive, got {grid:?}"
        )));
    }
    for axis in lattice.periodicity().vacuum_axes() {
        if grid[axis] != 1 {
            return Err(GxtbError::InvalidInput(format!(
                "k grid division {} along reciprocal vector b{} is meaningless: lattice vector \
                 a{} is not periodic (pbc {}), so there is no Brillouin zone to sample there — \
                 use 1",
                grid[axis],
                axis + 1,
                axis + 1,
                lattice.periodicity()
            )));
        }
    }
    let total = grid_points(grid)?;
    let weight = 1.0 / total as f64;
    let reciprocal = lattice.reciprocal();
    let mut kpoints = reserve_points(total)?;
    for n1 in 0..grid[0] {
        for n2 in 0..grid[1] {
            for n3 in 0..grid[2] {
                let indices = [n1, n2, n3];
                let mut fractional = [0.0; 3];
                for axis in 0..3 {
                    let n = indices[axis] as f64;
                    let divisions = grid[axis] as f64;
                    fractional[axis] = match kind {
                        KGridKind::MonkhorstPack => {
                            (2.0 * (n + 1.0) - divisions - 1.0) / (2.0 * divisions)
                        }
                        KGridKind::GammaCentered => n / divisions,
                    };
                }
                let mut cartesian = [0.0; 3];
                for (f, b_row) in fractional.iter().zip(reciprocal.iter()) {
                    for axis in 0..3 {
                        cartesian[axis] += f * b_row[axis];
                    }
                }
                kpoints.push(KPoint {
                    fractional,
                    cartesian,
                    weight,
                });
            }
        }
    }
    Ok(kpoints)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cubic(a: f64) -> Lattice {
        Lattice::new([[a, 0.0, 0.0], [0.0, a, 0.0], [0.0, 0.0, a]]).expect("cubic")
    }

    #[test]
    fn gamma_centered_contains_gamma_and_folding_set() {
        let grid = kpoint_grid(&cubic(8.0), [2, 1, 1], KGridKind::GammaCentered).expect("grid");
        assert_eq!(grid.len(), 2);
        assert_eq!(grid[0].fractional, [0.0, 0.0, 0.0]);
        assert_eq!(grid[1].fractional, [0.5, 0.0, 0.0]);
        assert!((grid.iter().map(|k| k.weight).sum::<f64>() - 1.0).abs() < 1.0e-15);
    }

    #[test]
    fn monkhorst_pack_two_grid_straddles_gamma() {
        let grid = kpoint_grid(&cubic(8.0), [2, 2, 2], KGridKind::MonkhorstPack).expect("grid");
        assert_eq!(grid.len(), 8);
        for k in &grid {
            for axis in 0..3 {
                assert!((k.fractional[axis].abs() - 0.25).abs() < 1.0e-15);
            }
        }
        // k ↔ −k closure (exact set symmetry for MP).
        for k in &grid {
            let negated = [-k.fractional[0], -k.fractional[1], -k.fractional[2]];
            assert!(
                grid.iter().any(|other| other.fractional == negated),
                "MP grid not k ↔ −k symmetric"
            );
        }
    }

    #[test]
    fn single_division_reduces_to_gamma_or_mp_center() {
        let gamma = kpoint_grid(&cubic(8.0), [1, 1, 1], KGridKind::GammaCentered).expect("grid");
        assert_eq!(gamma[0].fractional, [0.0, 0.0, 0.0]);
        let mp = kpoint_grid(&cubic(8.0), [1, 1, 1], KGridKind::MonkhorstPack).expect("grid");
        assert_eq!(mp[0].fractional, [0.0, 0.0, 0.0]);
    }
}

#[cfg(test)]
mod time_reversal_tests {
    use super::*;

    fn cubic(a: f64) -> Lattice {
        Lattice::new([[a, 0.0, 0.0], [0.0, a, 0.0], [0.0, 0.0, a]]).expect("cubic")
    }

    /// A [2,1,1] Γ-centered grid is Γ + the zone boundary — BOTH are TRIM
    /// points, so nothing may be paired and nothing may be reweighted.
    ///
    /// This is the case a naive "halve the grid, double the weights" reduction
    /// gets wrong, and it gets it wrong SILENTLY: the density comes out with
    /// the wrong normalization and the SCF still converges.
    #[test]
    fn a_grid_of_only_trim_points_is_not_reduced() {
        let grid = kpoint_grid(&cubic(8.0), [2, 1, 1], KGridKind::GammaCentered).expect("grid");
        let reduced = time_reversal_reduce(&grid, [2, 1, 1]);
        assert_eq!(
            reduced.len(),
            2,
            "Γ and the zone boundary are self-partnered"
        );
        for k in &reduced {
            assert!(
                (k.weight - 0.5).abs() < 1.0e-15,
                "TRIM weights must be untouched, got {}",
                k.weight
            );
        }
    }

    /// A [3,1,1] grid is Γ (TRIM) plus one genuine ±k pair.
    #[test]
    fn a_genuine_pair_is_folded_and_the_trim_point_is_not() {
        let grid = kpoint_grid(&cubic(8.0), [3, 1, 1], KGridKind::GammaCentered).expect("grid");
        assert_eq!(grid.len(), 3);
        let reduced = time_reversal_reduce(&grid, [3, 1, 1]);
        assert_eq!(reduced.len(), 2, "1/3 and 2/3 are partners");
        // Γ comes first and keeps 1/3; the pair carries 2/3.
        assert_eq!(reduced[0].fractional, [0.0, 0.0, 0.0]);
        assert!((reduced[0].weight - 1.0 / 3.0).abs() < 1.0e-15);
        assert!((reduced[1].weight - 2.0 / 3.0).abs() < 1.0e-15);
    }

    /// Every kept point of a Monkhorst–Pack grid carries the weight of itself
    /// and of its exact negative. An even division places the points at half
    /// multiples of `1/N`; rounding those to whole multiples paired
    /// `(−3/8, −1/8)` with `(−3/8, +1/8)`, which is not its time reverse.
    #[test]
    fn monkhorst_pack_grids_pair_each_point_with_its_negative() {
        for grid in [[2, 1, 1], [4, 1, 1], [4, 4, 1], [2, 2, 2], [4, 3, 2], [3, 3, 3]] {
            let full = kpoint_grid(&cubic(8.0), grid, KGridKind::MonkhorstPack).expect("grid");
            let reduced = time_reversal_reduce(&full, grid);
            // `f(k) = cos(2πk·n) + i sin(2πk·n)`: time reversal conjugates it,
            // so the reduced sum of the real part equals the full sum.
            for n in [[1, 0, 0], [0, 1, 0], [1, 1, 0], [1, -1, 0], [2, 1, 1], [1, 2, -1]] {
                let real = |points: &[KPoint]| -> f64 {
                    points
                        .iter()
                        .map(|k| {
                            let phase: f64 =
                                (0..3).map(|axis| k.fractional[axis] * f64::from(n[axis])).sum();
                            k.weight * (2.0 * std::f64::consts::PI * phase).cos()
                        })
                        .sum()
                };
                assert!(
                    (real(&full) - real(&reduced)).abs() < 1.0e-14,
                    "grid {grid:?}, n {n:?}: {} against {}",
                    real(&full),
                    real(&reduced)
                );
            }
            let expected = (full.len() + full.iter().filter(|k| k.fractional == [0.0; 3]).count())
                .div_ceil(2);
            assert_eq!(reduced.len(), expected, "grid {grid:?}");
        }
    }

    #[test]
    fn a_grid_beyond_the_address_space_is_refused() {
        // 2^22 · 2^21 · 2^21 = 2^64 wraps to zero, 2^21 · 2^21 · 2^21 does not wrap.
        for grid in [[1 << 22, 1 << 21, 1 << 21], [1 << 21; 3], [usize::MAX, 1, 2]] {
            for kind in [KGridKind::GammaCentered, KGridKind::MonkhorstPack] {
                assert!(kpoint_grid(&cubic(8.0), grid, kind).is_err(), "{grid:?}");
            }
        }
    }

    /// Weight conservation is the invariant that must hold for EVERY grid, and
    /// it is checked without renormalizing — renormalization would turn a
    /// pairing bug into a silently wrong-but-normalized weight set.
    #[test]
    fn reduction_conserves_total_weight_on_every_grid_shape() {
        for grid in [
            [1, 1, 1],
            [2, 1, 1],
            [3, 1, 1],
            [4, 1, 1],
            [2, 2, 1],
            [3, 3, 1],
            [2, 2, 2],
            [3, 2, 2],
            [4, 3, 2],
        ] {
            let full = kpoint_grid(&cubic(8.0), grid, KGridKind::GammaCentered).expect("grid");
            let reduced = time_reversal_reduce(&full, grid);
            let sum: f64 = reduced.iter().map(|k| k.weight).sum();
            assert!(
                (sum - 1.0).abs() < 1.0e-12,
                "grid {grid:?}: reduced weights sum to {sum}, not 1"
            );
            assert!(
                reduced.len() <= full.len(),
                "grid {grid:?}: reduction grew the set"
            );
            // Every kept point must be distinct.
            for (a, first) in reduced.iter().enumerate() {
                for second in reduced.iter().skip(a + 1) {
                    assert!(
                        first.fractional != second.fractional,
                        "grid {grid:?}: duplicate k in the reduced set"
                    );
                }
            }
        }
    }

    /// The reduced set must cover every original point exactly once, counting
    /// each kept point for itself and its time-reversal partner. A missing
    /// point and a doubled point both conserve the weight sum, so the sum
    /// alone cannot catch them.
    #[test]
    fn reduction_covers_the_full_grid_exactly_once() {
        let grid = [4, 3, 2];
        let full = kpoint_grid(&cubic(8.0), grid, KGridKind::GammaCentered).expect("grid");
        let reduced = time_reversal_reduce(&full, grid);
        let key = |k: &KPoint| -> [i64; 3] {
            let mut out = [0i64; 3];
            for axis in 0..3 {
                out[axis] = ((k.fractional[axis] * grid[axis] as f64).round() as i64)
                    .rem_euclid(grid[axis] as i64);
            }
            out
        };
        let mut covered: std::collections::HashMap<[i64; 3], usize> =
            std::collections::HashMap::new();
        for k in &reduced {
            let indices = key(k);
            *covered.entry(indices).or_insert(0) += 1;
            let mut partner = [0i64; 3];
            for axis in 0..3 {
                partner[axis] = (-indices[axis]).rem_euclid(grid[axis] as i64);
            }
            if partner != indices {
                *covered.entry(partner).or_insert(0) += 1;
            }
        }
        assert_eq!(
            covered.len(),
            full.len(),
            "reduced set does not cover the full grid"
        );
        for (indices, count) in &covered {
            assert_eq!(
                *count, 1,
                "k {indices:?} is covered {count} times, not once"
            );
        }
    }
}
