// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! The cubic force-constant tensor and its symmetry.
//!
//! # Basis and units — stated because the numbers are meaningless without them
//!
//! Indices run over the RETAINED vibrational normal modes of the reference
//! geometry (translations, rotations and anything below the frequency cut are
//! excluded), in ascending harmonic frequency. The coordinates are
//! MASS-WEIGHTED normal coordinates `q` in `amu^½·bohr`, so
//!
//! ```text
//!   [Φ_ijk] = Eh · amu^{-3/2} · bohr^{-3}
//!   [Φ_iijj] = Eh · amu^{-2} · bohr^{-4}
//! ```
//!
//! A different convention (dimensionless normal coordinates, or `cm⁻¹` units)
//! rescales every element by mode-dependent factors, so a value quoted without
//! its basis cannot be compared to anything.

use crate::anharmonic::AnharmonicRoute;
use crate::response::perturbation::Provenance;

/// Cubic and semi-diagonal quartic force constants in the normal-mode basis.
#[derive(Clone, Debug)]
pub struct CubicForceConstants {
    /// Harmonic frequencies (cm⁻¹) of the retained modes, ascending.
    pub frequencies_cm: Vec<f64>,
    /// `cubic[i][j][k] = Φ_ijk` (Eh·amu^{-3/2}·bohr^{-3}).
    pub cubic: Vec<Vec<Vec<f64>>>,
    /// `quartic[i][j] = Φ_iijj` (Eh·amu^{-2}·bohr^{-4}), when requested.
    pub quartic: Option<Vec<Vec<f64>>>,
    /// The displacement the tensor was differenced with (`amu^½·bohr`);
    /// `0` for the analytic force field, which displaces nothing.
    pub mode_step: f64,
    /// The route that ACTUALLY ran, not the one requested
    /// ([`AnharmonicRoute`]). [`AnharmonicRoute::Analytic`] is the statement
    /// that `quartic` is the ANALYTIC `2n+2` fourth nuclear derivative —
    /// which is what VPT2 then consumes — rather than a second difference of
    /// analytic Hessians.
    pub route: AnharmonicRoute,
    /// [`Provenance::Analytic`] for the `2n+1`/`2n+2` force field
    /// ([`crate::anharmonic::analytic_force_field`]),
    /// [`Provenance::FiniteDifference`] with the mode step for a converged
    /// mode-differenced force field, or [`Provenance::Unconverged`] with the
    /// worst failed Hessian solve used in that stencil.
    pub provenance: Provenance,
    /// Largest measured response residual or failed reference SCF RMS residual.
    pub max_residual: f64,
    /// Solver warnings from the reference and displaced Hessians.
    pub warnings: Vec<String>,
}

impl CubicForceConstants {
    pub fn modes(&self) -> usize {
        self.frequencies_cm.len()
    }

    /// The largest absolute cubic force constant. An incomplete or nonfinite
    /// tensor returns infinity, so it cannot pass a finite accuracy check.
    pub fn max_abs_cubic(&self) -> f64 {
        let n = self.modes();
        if self.cubic.len() != n {
            return f64::INFINITY;
        }
        let mut maximum = 0.0_f64;
        for plane in &self.cubic {
            if plane.len() != n {
                return f64::INFINITY;
            }
            for row in plane {
                if row.len() != n {
                    return f64::INFINITY;
                }
                for &value in row {
                    if !value.is_finite() {
                        return f64::INFINITY;
                    }
                    maximum = maximum.max(value.abs());
                }
            }
        }
        maximum
    }

    /// The worst violation of `Φ_ijk = Φ_jik = Φ_ikj` …, RELATIVE to the
    /// largest element.
    ///
    /// `Φ` is a third derivative of a smooth function, so it is symmetric under
    /// every permutation of its indices — exactly, independent of the method,
    /// the basis or the parameters. Nothing in the finite-difference
    /// construction enforces that: `Φ_ijk` comes from displacing along `i` and
    /// reading the `(j,k)` Hessian element, while `Φ_jik` comes from displacing
    /// along `j`. They agree only if the whole chain is right, which makes this
    /// the strongest reference-free check available on the tensor. An
    /// incomplete or nonfinite tensor returns infinity.
    pub fn permutation_asymmetry(&self) -> f64 {
        let scale = self.max_abs_cubic();
        if !scale.is_finite() {
            return f64::INFINITY;
        }
        if scale == 0.0 {
            return 0.0;
        }
        let n = self.modes();
        let mut worst = 0.0_f64;
        let mut overflow_worst = 0.0_f64;
        for i in 0..n {
            for j in 0..n {
                for k in 0..n {
                    let reference = self.cubic[i][j][k];
                    for &other in &[
                        self.cubic[i][k][j],
                        self.cubic[j][i][k],
                        self.cubic[j][k][i],
                        self.cubic[k][i][j],
                        self.cubic[k][j][i],
                    ] {
                        let difference = reference - other;
                        if difference.is_finite() {
                            worst = worst.max(difference.abs());
                        } else {
                            overflow_worst =
                                overflow_worst.max((reference / scale - other / scale).abs());
                        }
                    }
                }
            }
        }
        (worst / scale).max(overflow_worst)
    }

    /// The fully index-symmetrized tensor.
    ///
    /// Average the six equivalent derivatives before contraction. Their
    /// numerical errors may be correlated, so averaging does not establish
    /// accuracy. Inspect [`Self::permutation_asymmetry`] on the raw tensor;
    /// the input remains available for that check.
    pub fn symmetrized(&self) -> Vec<Vec<Vec<f64>>> {
        let n = self.modes();
        let mut out = vec![vec![vec![0.0f64; n]; n]; n];
        for i in 0..n {
            for j in 0..n {
                for k in 0..n {
                    out[i][j][k] = (self.cubic[i][j][k]
                        + self.cubic[i][k][j]
                        + self.cubic[j][i][k]
                        + self.cubic[j][k][i]
                        + self.cubic[k][i][j]
                        + self.cubic[k][j][i])
                        / 6.0;
                }
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cubic_diagnostics_distinguish_nonfinite_and_incomplete_tensors_from_zero() {
        let clean = CubicForceConstants {
            frequencies_cm: vec![500.0, 700.0],
            cubic: vec![vec![vec![0.0; 2]; 2]; 2],
            quartic: None,
            mode_step: 0.0,
            route: AnharmonicRoute::Analytic,
            provenance: Provenance::Analytic,
            max_residual: 0.0,
            warnings: Vec::new(),
        };
        assert_eq!(clean.max_abs_cubic(), 0.0);
        assert_eq!(clean.permutation_asymmetry(), 0.0);
        for i in 0..2 {
            for j in 0..2 {
                for k in 0..2 {
                    for invalid in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
                        let mut damaged = clean.clone();
                        damaged.cubic[i][j][k] = invalid;
                        assert_eq!(damaged.max_abs_cubic(), f64::INFINITY);
                        assert_eq!(damaged.permutation_asymmetry(), f64::INFINITY);
                    }
                }
            }
        }
        let mut incomplete = clean.clone();
        incomplete.cubic[1][0].pop();
        assert_eq!(incomplete.max_abs_cubic(), f64::INFINITY);
        assert_eq!(incomplete.permutation_asymmetry(), f64::INFINITY);

        let mut asymmetric = clean;
        let largest = 2.0_f64.powi(1023);
        asymmetric.cubic[0][1][1] = largest;
        asymmetric.cubic[1][0][1] = -largest;
        assert_eq!(asymmetric.max_abs_cubic(), largest);
        assert_eq!(asymmetric.permutation_asymmetry(), 2.0);
    }
}
