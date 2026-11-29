// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! `ForceConstantAccumulator` — the q-ready scatter target every periodic
//! PAIR-kernel second derivative writes through (the periodic Γ Hessian and q ≠ 0 DFPT work).
//!
//! A pair kernel `φ(|r_i − r_j + T|)` contributes the same `3 × 3` block `B` to
//! four force-constant slots for every image `T`:
//!
//! ```text
//!   Φ_{iα,iβ} += B,  Φ_{jα,jβ} += B,  Φ_{iα,jβ} −= B,  Φ_{jα,iβ} −= B
//! ```
//!
//! At Γ that is exactly the molecular scatter with the image sum folded in
//! ([`GammaForceConstants`]). At finite `q` the SAME per-image blocks build the
//! dynamical matrix `D(q)` — the cross terms pick up `e^{iq·T}` while the
//! self terms do not:
//!
//! ```text
//!   D_{iα,jβ}(q) −= B e^{iq·T},   D_{iα,iβ}(q) += B,   D_{jα,jβ}(q) += B
//! ```
//!
//! Writing every pair term against this trait (rather than against a `3N × 3N`
//! matrix) is what lets the Γ Hessian and the q≠0 frozen dynamical matrix share
//! ONE assembly — the plan's "all frozen pair terms go through
//! `ForceConstantAccumulator`" requirement — instead of growing a second
//! image-sum implementation later.

use crate::matrix::Matrix;

/// Scatter target for per-(pair, image) `3 × 3` force-constant blocks.
pub(crate) trait ForceConstantAccumulator {
    /// Accumulate the block `B` of the pair `(i, j)` at lattice translation
    /// `translation` (`T`, bohr). `B` must already be the second derivative
    /// with respect to the pair SEPARATION, i.e. the molecular
    /// `pair_hessian_block` convention: `∂²φ/∂r_i∂r_i = +B`,
    /// `∂²φ/∂r_i∂r_j = −B`.
    ///
    /// Self-pairs (`i == j`) whose separation is a pure lattice vector are
    /// derivative-null and must NOT be handed to the accumulator: both copies
    /// move together, so their contribution is identically zero at Γ and, at
    /// finite `q`, is the `(1 − e^{iq·T})`-weighted term the caller has to
    /// build deliberately if it is ever needed.
    fn add_pair_image(&mut self, i: usize, j: usize, translation: [f64; 3], block: [[f64; 3]; 3]);
}

/// Γ-point (`q = 0`) accumulator: a real `3N × 3N` force-constant matrix. The
/// translation is ignored (`e^{i0·T} = 1`), which reduces the scatter to the
/// molecular one — so a molecular caller (single home image) and a periodic
/// caller share the same code path exactly.
pub(crate) struct GammaForceConstants {
    matrix: Matrix,
}

impl GammaForceConstants {
    pub(crate) fn new(natoms: usize) -> Self {
        Self {
            matrix: Matrix::zeros(3 * natoms, 3 * natoms),
        }
    }

    pub(crate) fn into_matrix(self) -> Matrix {
        self.matrix
    }
}

impl ForceConstantAccumulator for GammaForceConstants {
    fn add_pair_image(&mut self, i: usize, j: usize, _translation: [f64; 3], block: [[f64; 3]; 3]) {
        for (a, row) in block.iter().enumerate() {
            for (b, value) in row.iter().enumerate() {
                let value = *value;
                if value == 0.0 {
                    continue;
                }
                self.matrix[(3 * i + a, 3 * i + b)] += value;
                self.matrix[(3 * j + a, 3 * j + b)] += value;
                self.matrix[(3 * i + a, 3 * j + b)] -= value;
                self.matrix[(3 * j + a, 3 * i + b)] -= value;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hessian::analytic::{add_pair_hessian, pair_hessian_block};

    /// The Γ accumulator reproduces the molecular `add_pair_hessian` scatter
    /// exactly (bit-identical), which is what lets a periodic pair-term
    /// assembler replace a molecular one without changing the molecular
    /// numbers.
    #[test]
    fn gamma_accumulator_matches_molecular_pair_scatter() {
        let delta = [1.1, -0.6, 0.35];
        let block = pair_hessian_block(delta, -0.37, 0.82);
        let natoms = 3;

        let mut accumulator = GammaForceConstants::new(natoms);
        accumulator.add_pair_image(0, 2, [0.0, 0.0, 0.0], block);
        let from_accumulator = accumulator.into_matrix();

        let mut reference = Matrix::zeros(3 * natoms, 3 * natoms);
        add_pair_hessian(&mut reference, 0, 2, block);

        for a in 0..3 * natoms {
            for b in 0..3 * natoms {
                assert_eq!(
                    from_accumulator[(a, b)].to_bits(),
                    reference[(a, b)].to_bits(),
                    "accumulator vs molecular scatter differ at ({a},{b})"
                );
            }
        }
    }
}
