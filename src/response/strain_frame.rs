// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Strain conventions held as TYPES (design §1.4(e) `CONV-VOIGT`, §7
//! `CONV-FRAME`).
//!
//! Two independent choices silently change every strain derivative by a
//! factor of 2–4 and every mixed `(R, ε)` derivative by a force-sized term:
//! how a Voigt shear amplitude maps onto the symmetric strain tensor
//! ([`StrainBasis`]) and which displacement parametrization a mixed
//! derivative is taken in ([`MixedDerivativeFrame`]). Both are enums here so
//! that `elastic.rs`, `third_order.rs`, the Jet strain seeds and the strain response
//! response track share ONE definition instead of re-deriving the factor
//! (an earlier finite-difference route was caught by exactly such a factor). The numerical examples are
//! pinned by the doctests of [`super::conventions::CONV_VOIGT`] and
//! [`super::conventions::CONV_FRAME`]; the engineering default is asserted
//! against the production probe builder `elastic::voigt_strain` below.

use crate::error::{GxtbError, Result};

/// Voigt order `0..6 = xx, yy, zz, yz, xz, xy` → tensor index pair `(i, j)`,
/// the order of `crate::elastic` and of every strain derivative in the crate.
pub const VOIGT_PAIRS: [(usize, usize); 6] = [(0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1)];

fn voigt_pair(voigt: usize) -> Result<(usize, usize)> {
    VOIGT_PAIRS.get(voigt).copied().ok_or_else(|| {
        GxtbError::InvalidInput(format!(
            "Voigt component must be 0..=5 (xx, yy, zz, yz, xz, xy), got {voigt}"
        ))
    })
}

/// How a Voigt shear amplitude `v_I` (`I` = yz, xz, xy) sets the symmetric
/// strain tensor (`CONV-VOIGT`, design §1.4(e)). Normal components are
/// `ε_ii = v_I` in both bases.
///
/// The chain rule follows from the amplitude map: for a shear `I = (ij)`,
/// `∂E/∂v_I = w_I (∂E/∂ε_ij + ∂E/∂ε_ji)` with `w_I` = [`Self::shear_weight`]
/// (½ engineering, 1 tensor), so second derivatives taken with respect to
/// tensor-basis shear amplitudes are 2× (one shear index) or 4× (two shear
/// indices) the engineering Voigt constants `C_IJ`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum StrainBasis {
    /// ENGINEERING shear `γ_I = ε_ij + ε_ji`: the amplitude sets
    /// `ε_ij = ε_ji = v_I / 2`. The crate default (`elastic::voigt_strain`,
    /// `--elastic`/`--toec`/`--foec`); `C_IJ = ∂²U/∂γ_I∂γ_J` are the standard
    /// engineering Voigt constants (`C_44 = C_2323`).
    #[default]
    Engineering,
    /// TENSOR shear: the amplitude sets `ε_ij = ε_ji = v_I`.
    Tensor,
}

impl StrainBasis {
    /// `w_I`: the weight of the symmetrized tensor derivative in
    /// `∂E/∂v_I = w_I (∂_ij E + ∂_ji E)` for a shear component (½ for
    /// [`Self::Engineering`], 1 for [`Self::Tensor`]); 1 for a normal
    /// component, where `∂E/∂v_I = ∂_ii E` in both bases.
    pub fn shear_weight(self, voigt: usize) -> Result<f64> {
        let (i, j) = voigt_pair(voigt)?;
        Ok(if i == j {
            1.0
        } else {
            match self {
                Self::Engineering => 0.5,
                Self::Tensor => 1.0,
            }
        })
    }

    /// The symmetric strain tensor set by the six Voigt amplitudes in this
    /// basis (`ε_ij = ε_ji = w_I v_I` for shears, `ε_ii = v_I` for normals).
    ///
    /// This is the ONE amplitude map of the crate: `elastic::voigt_strain`
    /// (and therefore `--elastic`, `--toec`/`--foec`, the internal-strain
    /// routes and the strain response strain seeds) is a thin wrapper over it.
    pub fn tensor_from_voigt(self, voigt: &[f64; 6]) -> [[f64; 3]; 3] {
        let mut strain = [[0.0; 3]; 3];
        for (index, &(i, j)) in VOIGT_PAIRS.iter().enumerate() {
            // The weight inline rather than through the fallible accessor:
            // `VOIGT_PAIRS` indices are in range by construction, and an
            // `expect` here would be a panic on the production `--elastic`
            // path.
            let weight = if i == j {
                1.0
            } else {
                match self {
                    Self::Engineering => 0.5,
                    Self::Tensor => 1.0,
                }
            };
            let value = weight * voigt[index];
            strain[i][j] = value;
            strain[j][i] = value;
        }
        strain
    }

    /// Per-index factor converting a derivative with respect to THIS basis'
    /// amplitude into the engineering-Voigt derivative: `v_I = γ_I / (2 w_I)`
    /// for a shear, so `∂/∂v_I = 2 w_I ∂/∂γ_I`, i.e. divide by `2 w_I`
    /// (1 engineering, ½ tensor); 1 for normals.
    pub fn to_engineering_factor(self, voigt: usize) -> Result<f64> {
        let (i, j) = voigt_pair(voigt)?;
        Ok(if i == j {
            1.0
        } else {
            1.0 / (2.0 * self.shear_weight(voigt)?)
        })
    }

    /// Convert a first derivative `∂U/∂v_I` taken in this basis to the
    /// engineering-Voigt one `∂U/∂γ_I` (the symmetrized stress `V σ_ij`).
    pub fn first_derivative_to_engineering(self, voigt: usize, d1: f64) -> Result<f64> {
        Ok(d1 * self.to_engineering_factor(voigt)?)
    }

    /// Convert a second derivative `∂²U/∂v_I∂v_J` taken in this basis to the
    /// engineering Voigt constant `C_IJ·V` (`∂²U/∂γ_I∂γ_J`): the tensor
    /// basis carries an extra factor 2 per shear index (4 for `C_44`-type,
    /// 2 for `C_14`-type entries).
    pub fn second_derivative_to_engineering(self, i: usize, j: usize, d2: f64) -> Result<f64> {
        Ok(d2 * self.to_engineering_factor(i)? * self.to_engineering_factor(j)?)
    }
}

/// Which displacement parametrization a mixed `(strain, position)` derivative
/// is taken in (`CONV-FRAME`, design §7).
///
/// With `r⁰` the reference positions and `ε` the strain, the two frames are
///
/// ```text
///   PreStrainAffine:     r = (1 + ε)(r⁰ + u)   (u before the strain, carried affinely
///                                               = fractional coordinates fixed under ε)
///   PostStrainCartesian: r = (1 + ε) r⁰ + u    (u a Cartesian displacement of the
///                                               strained positions)
/// ```
///
/// Since `(1+ε)(r⁰+u) = (1+ε)r⁰ + u + εu`, a pre-strain displacement enters
/// the post-strain frame as `u' = (1+ε)u`, `∂u'_κi/∂u_κβ = δ_iβ + ε_iβ`, and
/// differentiating `∂E/∂u_κβ|pre = Σ_i (∂E/∂u'_κi)(δ_iβ + ε_iβ)` with respect
/// to `ε_ij` at `u = 0` gives the 9-component rule
///
/// ```text
///   ∂²E/∂ε_ij∂u_κβ|pre = ∂²E/∂ε_ij∂u_κβ|post − δ_jβ F_κi,     F = −∂E/∂r
/// ```
///
/// which vanishes at equilibrium but NOT on a pre-stressed fixture (the
/// strained-NaCl gate). The Maxwell relation
/// `∂(Vσ_ij)/∂R_κβ|cell = −∂F_κβ/∂ε_ij|frac = ∂²E/∂ε_ij∂R_κβ` lives in the
/// pre-strain affine frame; Cartesian forces of a strained cell are
/// post-strain objects. When the derivative is taken with respect to a
/// symmetric Voigt amplitude the correction is carried through the same chain
/// rule as any first strain derivative of the [`StrainBasis`]
/// ([`Self::affine_force_correction`]): shear `I = (ij)` ⇒
/// `−w_I (δ_jβ F_κi + δ_iβ F_κj)` with `w_I` = ½ engineering / 1 tensor;
/// normal ⇒ `−δ_iβ F_κi`. (design §7 writes the shear form with the
/// explicit ½; under the §1.4(e) amplitude definitions that ½ is the
/// ENGINEERING weight — the tensor amplitude basis carries the full sum. The
/// registry pins both numerically so the two readings cannot be confused.)
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MixedDerivativeFrame {
    /// `r = (1 + ε)(r⁰ + u)`: the frame of `∂(Vσ)/∂R|cell`, of the internal
    /// strain tensor `Λ` and of the relaxed-ion correction `C − ΛᵀΦ⁻¹Λ`.
    PreStrainAffine,
    /// `r = (1 + ε)r⁰ + u`: the frame of the Cartesian force `F_κβ(ε)`
    /// evaluated at the strained geometry.
    PostStrainCartesian,
}

impl MixedDerivativeFrame {
    /// The term to ADD to a [`Self::PostStrainCartesian`] mixed derivative
    /// `∂²E/∂v_I∂u_κβ` to obtain the [`Self::PreStrainAffine`] one, for Voigt
    /// component `I` in `basis`, Cartesian axis `β`, and the Cartesian force
    /// `F_κ` (Eh/bohr) on the displaced atom: `−δ_iβ F_κi` (normal) or
    /// `−w_I (δ_jβ F_κi + δ_iβ F_κj)` (shear, `w_I` per the basis).
    pub fn affine_force_correction(
        basis: StrainBasis,
        voigt: usize,
        beta: usize,
        force_kappa: [f64; 3],
    ) -> Result<f64> {
        if beta > 2 {
            return Err(GxtbError::InvalidInput(format!(
                "Cartesian axis must be 0..=2, got {beta}"
            )));
        }
        let (i, j) = voigt_pair(voigt)?;
        let delta = |a: usize, b: usize| if a == b { 1.0 } else { 0.0 };
        let weight = basis.shear_weight(voigt)?;
        Ok(if i == j {
            -delta(i, beta) * force_kappa[i]
        } else {
            -weight * (delta(j, beta) * force_kappa[i] + delta(i, beta) * force_kappa[j])
        })
    }

    /// Re-express a mixed derivative `∂²E/∂v_I∂u_κβ` taken in `self` in the
    /// `target` frame (identity when the frames agree; the correction is
    /// added going post → pre and subtracted going pre → post).
    pub fn convert(
        self,
        target: Self,
        basis: StrainBasis,
        voigt: usize,
        beta: usize,
        force_kappa: [f64; 3],
        value: f64,
    ) -> Result<f64> {
        let correction = Self::affine_force_correction(basis, voigt, beta, force_kappa)?;
        Ok(match (self, target) {
            (Self::PostStrainCartesian, Self::PreStrainAffine) => value + correction,
            (Self::PreStrainAffine, Self::PostStrainCartesian) => value - correction,
            _ => value,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The engineering amplitude map, pinned by HAND-WRITTEN tensors — and
    /// the production probe builder (`elastic::voigt_strain`) reproduces
    /// them.
    ///
    /// ★ `elastic::voigt_strain` now DELEGATES to
    /// [`StrainBasis::tensor_from_voigt`] (that unification is the point of
    /// `CONV-VOIGT`), so comparing the two to each other would be vacuous:
    /// one call would be checking the other's return value against itself.
    /// The literals below are therefore the reference, and BOTH sides are
    /// checked against them. A ½-vs-1 shear slip fails on the shear rows; a
    /// transposed Voigt index fails on the placement.
    #[test]
    fn engineering_amplitude_map_is_pinned_by_literals() {
        let a = 0.02_f64;
        let expected: [[[f64; 3]; 3]; 6] = [
            [[a, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
            [[0.0, 0.0, 0.0], [0.0, a, 0.0], [0.0, 0.0, 0.0]],
            [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, a]],
            [[0.0, 0.0, 0.0], [0.0, 0.0, 0.01], [0.0, 0.01, 0.0]],
            [[0.0, 0.0, 0.01], [0.0, 0.0, 0.0], [0.01, 0.0, 0.0]],
            [[0.0, 0.01, 0.0], [0.01, 0.0, 0.0], [0.0, 0.0, 0.0]],
        ];
        for (component, reference) in expected.iter().enumerate() {
            let mut voigt = [0.0; 6];
            voigt[component] = a;
            let registry = StrainBasis::Engineering.tensor_from_voigt(&voigt);
            let production = crate::elastic::voigt_strain(component, a).expect("probe");
            for i in 0..3 {
                for j in 0..3 {
                    assert_eq!(
                        registry[i][j], reference[i][j],
                        "registry component {component} ({i},{j})"
                    );
                    assert_eq!(
                        production[i][j], reference[i][j],
                        "elastic::voigt_strain component {component} ({i},{j})"
                    );
                }
            }
            // The tensor basis doubles every shear slot and leaves the
            // normal ones alone — the factor `C_44` hangs on.
            let tensor = StrainBasis::Tensor.tensor_from_voigt(&voigt);
            let factor = if component < 3 { 1.0 } else { 2.0 };
            for i in 0..3 {
                for j in 0..3 {
                    assert_eq!(tensor[i][j], factor * reference[i][j]);
                }
            }
        }
        assert!(crate::elastic::voigt_strain(6, 1.0e-3).is_err());
        assert!(crate::elastic::voigt_strain(0, f64::NAN).is_err());
    }

    #[test]
    fn tensor_basis_doubles_each_shear_index() {
        // C44-type: 4×; C14-type: 2×; C11-type: 1×.
        assert_eq!(
            StrainBasis::Tensor
                .second_derivative_to_engineering(3, 3, 4.0)
                .unwrap(),
            1.0
        );
        assert_eq!(
            StrainBasis::Tensor
                .second_derivative_to_engineering(0, 5, 2.0)
                .unwrap(),
            1.0
        );
        assert_eq!(
            StrainBasis::Tensor
                .second_derivative_to_engineering(1, 1, 1.0)
                .unwrap(),
            1.0
        );
        for i in 0..6 {
            for j in 0..6 {
                assert_eq!(
                    StrainBasis::Engineering
                        .second_derivative_to_engineering(i, j, 0.7)
                        .unwrap(),
                    0.7
                );
            }
        }
        assert!(StrainBasis::Tensor.shear_weight(6).is_err());
    }

    #[test]
    fn frame_conversion_round_trips_and_vanishes_at_equilibrium() {
        let force = [0.3, -0.2, 0.5];
        for basis in [StrainBasis::Engineering, StrainBasis::Tensor] {
            for voigt in 0..6 {
                for beta in 0..3 {
                    let post = 1.25;
                    let pre = MixedDerivativeFrame::PostStrainCartesian
                        .convert(
                            MixedDerivativeFrame::PreStrainAffine,
                            basis,
                            voigt,
                            beta,
                            force,
                            post,
                        )
                        .unwrap();
                    let back = MixedDerivativeFrame::PreStrainAffine
                        .convert(
                            MixedDerivativeFrame::PostStrainCartesian,
                            basis,
                            voigt,
                            beta,
                            force,
                            pre,
                        )
                        .unwrap();
                    assert!((back - post).abs() <= 1.0e-15);
                    let same = MixedDerivativeFrame::PreStrainAffine
                        .convert(
                            MixedDerivativeFrame::PreStrainAffine,
                            basis,
                            voigt,
                            beta,
                            force,
                            post,
                        )
                        .unwrap();
                    assert_eq!(same, post);
                    let equilibrium =
                        MixedDerivativeFrame::affine_force_correction(basis, voigt, beta, [0.0; 3])
                            .unwrap();
                    assert_eq!(equilibrium, 0.0);
                }
            }
        }
        // The shear correction is the engineering (½) form doubled in the
        // tensor basis; a normal component is basis-independent.
        let eng =
            MixedDerivativeFrame::affine_force_correction(StrainBasis::Engineering, 5, 0, force)
                .unwrap();
        let ten = MixedDerivativeFrame::affine_force_correction(StrainBasis::Tensor, 5, 0, force)
            .unwrap();
        // xy: i = 0, j = 1, β = x ⇒ −w (δ_{1,0} F_0 + δ_{0,0} F_1) = −w F_y.
        assert_eq!(eng, 0.5 * 0.2);
        assert_eq!(ten, 0.2);
        assert!(
            MixedDerivativeFrame::affine_force_correction(StrainBasis::Tensor, 0, 3, force)
                .is_err()
        );
    }
}
