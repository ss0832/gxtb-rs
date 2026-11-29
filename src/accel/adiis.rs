// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! ADIIS: augmented Roothaan–Hall energy-DIIS (Hu & Yang, J. Chem. Phys.
//! 132, 054109 (2010)).
//!
//! Minimizes the local energy model
//!   q(c) = 2 Σ_i c_i ⟨D_i − D_n, F_n⟩ + Σ_ij c_i c_j ⟨D_i − D_n, F_j − F_n⟩
//! over the simplex {c_i ≥ 0, Σ c_i = 1} (traces of symmetric-matrix
//! products = dot products of the flattened operators; on concatenated
//! α⊕β vectors the spin traces simply add). The mixed Fock is Σ c_i F_i.
//!
//! Simplex solver: the substitution c_i = t_i²/Σ t² turns the constrained
//! problem into an unconstrained one; a fixed-iteration projected gradient
//! descent (deterministic step from a Lipschitz bound, no randomness)
//! drives ‖∇_t q‖ below tolerance, with a KKT verification and a guard
//! that never returns a c worse than the pure-latest choice e_n.

use super::{FockAccelerator, HistoryVector, MixInput, max_abs};
use crate::error::Result;
use std::collections::VecDeque;
use std::sync::Arc;

/// Both operators are stored packed when symmetric ([`HistoryVector`]) and
/// read back in full-index order, word for word.
#[derive(Clone, Debug)]
struct AdiisEntry {
    density: HistoryVector,
    /// Shared with the CDIIS member of the hybrid (one copy per cycle, not
    /// two); read-only here.
    fock: Arc<HistoryVector>,
}

#[derive(Clone, Debug)]
pub struct Adiis {
    capacity: usize,
    entries: VecDeque<AdiisEntry>,
    last_error: f64,
}

impl Adiis {
    pub fn new(capacity: usize) -> Self {
        Self {
            capacity: capacity.max(1),
            entries: VecDeque::new(),
            last_error: f64::NAN,
        }
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Whether the history holds no entries yet.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// [`FockAccelerator::advance`] with the target Fock handed over as a
    /// vector the caller may also be holding (the hybrid shares one copy
    /// with its CDIIS member). Same arithmetic, same result.
    pub(crate) fn advance_shared(
        &mut self,
        fock: Arc<HistoryVector>,
        density: &[f64],
        residual: &[f64],
    ) -> Result<Vec<f64>> {
        self.last_error = max_abs(residual);
        self.entries.push_back(AdiisEntry {
            density: HistoryVector::from_slice(density),
            fock,
        });
        while self.entries.len() > self.capacity {
            self.entries.pop_front();
        }
        let m = self.entries.len();
        if m < 2 {
            return Ok(self.entries[m - 1].fock.to_vec());
        }

        let latest = &self.entries[m - 1];
        // b_i = 2 <D_i - D_n, F_n>;  A_ij = <D_i - D_n, F_j - F_n>.
        //
        // design §12 PERF (memory): this used to materialize all `m` density
        // differences AND all `m` Fock differences before the first dot
        // product — `2m` operator-sized vectors, i.e. twelve `nao²` matrices
        // at the default window, the largest transient of an SCF cycle and a
        // direct contributor to its peak resident set. Now ONE density
        // difference is held at a time (reused across rows) and the Fock
        // difference of each column is formed inside the dot product. Every
        // product is the same `(D_i[k] − D_n[k]) · (F_j[k] − F_n[k])` of the
        // same two subtractions, summed by the same `Iterator::sum` in the
        // same index order as `dot` summed the stored vectors, so `b` and `A`
        // are bit-identical (`the_streamed_model_is_the_materialized_one`).
        let mut b = Vec::with_capacity(m);
        let mut a = vec![vec![0.0; m]; m];
        let mut delta_density = vec![0.0; latest.density.len()];
        for (i, entry) in self.entries.iter().enumerate() {
            for ((slot, d), dn) in delta_density
                .iter_mut()
                .zip(entry.density.iter())
                .zip(latest.density.iter())
            {
                *slot = d - dn;
            }
            // `dot(&delta_density, &latest.fock)`, spelled out over the
            // stored Fock's full-index iteration (the same products, summed
            // by the same fold in the same order).
            b.push(
                2.0 * delta_density
                    .iter()
                    .zip(latest.fock.iter())
                    .map(|(a, b)| a * b)
                    .sum::<f64>(),
            );
            for (j, column) in self.entries.iter().enumerate() {
                a[i][j] = delta_density
                    .iter()
                    .zip(column.fock.iter().zip(latest.fock.iter()))
                    .map(|(dd, (f, fn_))| dd * (f - fn_))
                    .sum();
            }
        }
        // Symmetrized quadratic form (only the symmetric part enters q).
        let mut a_sym = vec![vec![0.0; m]; m];
        for i in 0..m {
            for j in 0..m {
                a_sym[i][j] = 0.5 * (a[i][j] + a[j][i]);
            }
        }

        let c = minimize_on_simplex(&b, &a_sym);
        // Never accept a model value worse than the pure-latest choice
        // (q(e_n) = 0 by construction: D_n - D_n = 0).
        let q_c = model_value(&b, &a_sym, &c);
        let coefficients = if q_c <= 0.0 {
            c
        } else {
            let mut e_n = vec![0.0; m];
            e_n[m - 1] = 1.0;
            e_n
        };

        let vector_len = latest.fock.len();
        let mut mixed = vec![0.0; vector_len];
        for (coefficient, entry) in coefficients.iter().zip(self.entries.iter()) {
            for (out, value) in mixed.iter_mut().zip(entry.fock.iter()) {
                *out += coefficient * value;
            }
        }
        Ok(mixed)
    }
}

impl FockAccelerator for Adiis {
    fn advance(&mut self, input: MixInput<'_>) -> Result<Vec<f64>> {
        self.advance_shared(
            Arc::new(HistoryVector::from_slice(input.fock)),
            input.density,
            input.residual,
        )
    }

    fn error(&self) -> f64 {
        self.last_error
    }

    fn reset(&mut self) {
        self.entries.clear();
        self.last_error = f64::NAN;
    }

    fn name(&self) -> &'static str {
        "adiis"
    }
}

fn model_value(b: &[f64], a_sym: &[Vec<f64>], c: &[f64]) -> f64 {
    let m = b.len();
    let mut value = 0.0;
    for i in 0..m {
        value += b[i] * c[i];
        for j in 0..m {
            value += c[i] * a_sym[i][j] * c[j];
        }
    }
    value
}

/// Exact global minimum of `q(c) = b^T c + c^T A c` over the simplex by
/// support-set enumeration: for every nonempty support `S ⊆ {1..m}` solve
/// the equality-constrained stationary system
///   `[2A_S  −1; 1^T  0] [c_S; μ] = [−b_S; 1]`
/// and keep the feasible candidate (`c_S ≥ 0`) with the lowest model value
/// (size-1 supports are the simplex vertices, so every face is covered —
/// for an indefinite `A` the constrained minimum on the compact simplex is
/// attained on some face's stationary point or vertex, all enumerated).
/// Deterministic, exact, and cheap for the DIIS window sizes in use
/// (`m ≤ 12` ⇒ ≤ 4095 solves of ≤ 13×13); larger windows fall back to the
/// uniform-simplex/vertex scan (still deterministic).
pub(crate) fn minimize_on_simplex(b: &[f64], a_sym: &[Vec<f64>]) -> Vec<f64> {
    let m = b.len();
    let mut best_c = vec![0.0; m];
    best_c[m - 1] = 1.0;
    let unit = b
        .iter()
        .chain(a_sym.iter().flatten())
        .map(|value| value.abs())
        .fold(0.0_f64, f64::max);
    if unit == 0.0 || !unit.is_finite() {
        return best_c;
    }
    // Work in a common model unit so the affine constraint's coefficient
    // does not set the numerical rank of the physical curvature.
    let b: Vec<f64> = b.iter().map(|value| value / unit).collect();
    let a_sym: Vec<Vec<f64>> = a_sym
        .iter()
        .map(|row| row.iter().map(|value| value / unit).collect())
        .collect();
    let mut best_q = model_value(&b, &a_sym, &best_c);

    let consider = |candidate: Vec<f64>, best_c: &mut Vec<f64>, best_q: &mut f64| {
        let q = model_value(&b, &a_sym, &candidate);
        if q < *best_q {
            *best_q = q;
            *best_c = candidate;
        }
    };

    if m <= 12 {
        for support_bits in 1_u32..(1 << m) {
            let support: Vec<usize> = (0..m).filter(|i| support_bits & (1 << i) != 0).collect();
            let s = support.len();
            if s == 1 {
                let mut vertex = vec![0.0; m];
                vertex[support[0]] = 1.0;
                consider(vertex, &mut best_c, &mut best_q);
                continue;
            }
            // Bordered stationary system on the face.
            let mut matrix = vec![vec![0.0; s + 1]; s + 1];
            let mut rhs = vec![0.0; s + 1];
            for (row, &i) in support.iter().enumerate() {
                for (col, &j) in support.iter().enumerate() {
                    matrix[row][col] = 2.0 * a_sym[i][j];
                }
                matrix[row][s] = -1.0;
                matrix[s][row] = 1.0;
                rhs[row] = -b[i];
            }
            rhs[s] = 1.0;
            let Some(solution) = crate::accel::solve_dense_linear_system(matrix, rhs) else {
                continue;
            };
            if solution[..s].iter().any(|&ci| ci < -1.0e-14) {
                continue;
            }
            let mut candidate = vec![0.0; m];
            for (row, &i) in support.iter().enumerate() {
                candidate[i] = solution[row].max(0.0);
            }
            // Renormalize the clamp roundoff.
            let total: f64 = candidate.iter().sum();
            if total > 0.0 {
                for value in candidate.iter_mut() {
                    *value /= total;
                }
            }
            consider(candidate, &mut best_c, &mut best_q);
        }
    } else {
        // Oversized window: vertices + uniform point (deterministic fallback;
        // production windows are far below this).
        for i in 0..m {
            let mut vertex = vec![0.0; m];
            vertex[i] = 1.0;
            consider(vertex, &mut best_c, &mut best_q);
        }
        consider(vec![1.0 / m as f64; m], &mut best_c, &mut best_q);
    }
    best_c
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::accel::dot;

    /// `len` random words, or (`square = Some((n, blocks))`) `blocks`
    /// symmetric `n × n` operators whose mirrored words are equal bit for bit
    /// (so the history stores them packed).
    fn operator(
        next: &mut impl FnMut() -> f64,
        len: usize,
        square: Option<(usize, usize)>,
    ) -> Vec<f64> {
        let Some((n, blocks)) = square else {
            return (0..len).map(|_| next()).collect();
        };
        let mut values = vec![0.0; blocks * n * n];
        for block in 0..blocks {
            let base = block * n * n;
            for i in 0..n {
                for j in i..n {
                    let value = next();
                    values[base + i * n + j] = value;
                    values[base + j * n + i] = value;
                }
            }
        }
        values
    }

    /// The model `(b, A)` streamed without the `2m` difference vectors, over
    /// the history's stored operators, is the one built from the materialized
    /// differences of the plain vectors, bit for bit, and so is the mixed
    /// Fock — the reference arm below is the former code. Run on plain
    /// vectors (stored whole) and on one- and two-block symmetric operators
    /// (stored packed, design §12 (the scaling survey) memory).
    fn streamed_model_against_materialized(len: usize, square: Option<(usize, usize)>) {
        let mut seed = 0x9E37_79B9_7F4A_7C15_u64;
        let mut next = || {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((seed >> 11) as f64) / ((1u64 << 53) as f64) - 0.5
        };
        let mut adiis = Adiis::new(6);
        let mut entries: Vec<(Vec<f64>, Vec<f64>)> = Vec::new();
        for cycle in 0..9 {
            let density = operator(&mut next, len, square);
            let fock: Vec<f64> = operator(&mut next, len, square)
                .iter()
                .map(|v| 3.0 * v)
                .collect();
            let residual: Vec<f64> = (0..len).map(|_| 1.0e-2 * next()).collect();
            entries.push((density.clone(), fock.clone()));
            if entries.len() > 6 {
                entries.remove(0);
            }
            let mixed = adiis
                .advance(MixInput {
                    fock: &fock,
                    density: &density,
                    residual: &residual,
                })
                .unwrap();
            // Reference: the materialized model and the same mixing.
            let m = entries.len();
            if m < 2 {
                assert_eq!(mixed, fock);
                continue;
            }
            let (latest_d, latest_f) = &entries[m - 1];
            let dd: Vec<Vec<f64>> = entries
                .iter()
                .map(|(d, _)| d.iter().zip(latest_d.iter()).map(|(x, y)| x - y).collect())
                .collect();
            let df: Vec<Vec<f64>> = entries
                .iter()
                .map(|(_, f)| f.iter().zip(latest_f.iter()).map(|(x, y)| x - y).collect())
                .collect();
            let b: Vec<f64> = dd.iter().map(|v| 2.0 * dot(v, latest_f)).collect();
            let mut a_sym = vec![vec![0.0; m]; m];
            for i in 0..m {
                for j in 0..m {
                    a_sym[i][j] = 0.5 * (dot(&dd[i], &df[j]) + dot(&dd[j], &df[i]));
                }
            }
            let c = minimize_on_simplex(&b, &a_sym);
            let coefficients = if model_value(&b, &a_sym, &c) <= 0.0 {
                c
            } else {
                let mut e_n = vec![0.0; m];
                e_n[m - 1] = 1.0;
                e_n
            };
            let mut reference = vec![0.0; len];
            for (coefficient, (_, f)) in coefficients.iter().zip(entries.iter()) {
                for (out, value) in reference.iter_mut().zip(f.iter()) {
                    *out += coefficient * value;
                }
            }
            for (k, (x, y)) in reference.iter().zip(mixed.iter()).enumerate() {
                assert_eq!(
                    x.to_bits(),
                    y.to_bits(),
                    "{square:?}: cycle {cycle}, entry {k}"
                );
            }
        }
    }

    #[test]
    fn the_streamed_model_is_the_materialized_one() {
        streamed_model_against_materialized(97, None);
    }

    #[test]
    fn the_packed_history_model_is_the_materialized_one() {
        // 37 x 37 restricted and 2 x 35 x 35 unrestricted: several packed
        // tiles, a partial last tile.
        streamed_model_against_materialized(37 * 37, Some((37, 1)));
        streamed_model_against_materialized(2 * 35 * 35, Some((35, 2)));
    }

    #[test]
    fn flat_simplex_faces_resolve_small_tilts_across_model_scales() {
        let mut worst_objective = 0.0_f64;
        for exponent in [-600, -20, 0, 20, 600] {
            let scale = 2.0_f64.powi(exponent);
            for eta in [0.0, -2.0_f64.powi(-30), 2.0_f64.powi(-30)] {
                let quadratic = [1.0, 1.0, 0.0];
                let linear = [-1.0 + eta, -1.0, 0.0];
                for permutation in [[0, 1, 2], [2, 0, 1], [2, 1, 0]] {
                    let a: Vec<Vec<f64>> = permutation
                        .iter()
                        .map(|&i| {
                            permutation
                                .iter()
                                .map(|&j| scale * quadratic[i] * quadratic[j])
                                .collect()
                        })
                        .collect();
                    let b = permutation.map(|i| scale * linear[i]);
                    let solution = minimize_on_simplex(&b, &a);
                    assert!(
                        solution
                            .iter()
                            .all(|&value| value.is_finite() && value >= 0.0)
                    );
                    assert!((solution.iter().sum::<f64>() - 1.0).abs() < 1.0e-12);
                    let mut c = [0.0; 3];
                    for (index, label) in permutation.into_iter().enumerate() {
                        c[label] = solution[index];
                    }
                    // Minimize first over c[0] at fixed s, then over s.
                    let value = (c[0] + c[1] - 0.5).powi(2) + eta * c[0];
                    let expected = if eta < 0.0 {
                        0.5 * eta - 0.25 * eta * eta
                    } else {
                        0.0
                    };
                    worst_objective = worst_objective.max((value - expected).abs());
                    assert!((value - expected).abs() <= 1.0e-13);
                }
            }
        }
        eprintln!("ADIIS maximum analytic objective error {worst_objective:.3e}");
    }

    /// KKT conditions on random-ish SPD models: interior coefficients share
    /// the multiplier, boundary coefficients have gradient >= mu.
    #[test]
    fn simplex_minimizer_satisfies_kkt() {
        // Deterministic pseudo-random SPD model (no RNG: LCG by hand).
        let mut seed = 0x2545F4914F6CDD1D_u64;
        let mut next = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            ((seed >> 33) as f64) / (u32::MAX as f64) - 0.5
        };
        for trial in 0..20 {
            let m = 2 + (trial % 5);
            let mut root = vec![vec![0.0; m]; m];
            for row in root.iter_mut() {
                for value in row.iter_mut() {
                    *value = next();
                }
            }
            // A = root^T root (PSD) + small ridge.
            let mut a = vec![vec![0.0; m]; m];
            for i in 0..m {
                for j in 0..m {
                    let mut sum = 0.0;
                    for k in 0..m {
                        sum += root[k][i] * root[k][j];
                    }
                    a[i][j] = sum + if i == j { 1.0e-3 } else { 0.0 };
                }
            }
            let b: Vec<f64> = (0..m).map(|_| next()).collect();
            let c = minimize_on_simplex(&b, &a);
            // Simplex membership.
            let sum: f64 = c.iter().sum();
            assert!((sum - 1.0).abs() < 1.0e-12, "sum(c) = {sum}");
            assert!(c.iter().all(|&ci| ci >= -1.0e-14));
            // KKT: g_i ≈ mu on the support, g_i >= mu - tol off it.
            let mut g = b.clone();
            for i in 0..m {
                for j in 0..m {
                    g[i] += 2.0 * a[i][j] * c[j];
                }
            }
            let mu: f64 = c.iter().zip(&g).map(|(ci, gi)| ci * gi).sum();
            let scale = g.iter().fold(1.0_f64, |acc, v| acc.max(v.abs()));
            for i in 0..m {
                if c[i] > 1.0e-8 {
                    assert!(
                        (g[i] - mu).abs() <= 1.0e-6 * scale,
                        "trial {trial}: interior KKT violated: g[{i}]={} mu={mu}",
                        g[i]
                    );
                } else {
                    assert!(
                        g[i] >= mu - 1.0e-6 * scale,
                        "trial {trial}: boundary KKT violated: g[{i}]={} mu={mu}",
                        g[i]
                    );
                }
            }
        }
    }
}
