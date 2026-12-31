// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! The radial edge basis: spherical Bessel functions with a smooth cutoff.
//!
//! Every edge `(i, j)` in the atomic graph is described by a vector of `n_basis`
//! radial features of the distance, multiplied by an envelope that takes the
//! feature and its first two derivatives to zero at the cutoff.
//!
//! # Why Bessel and not Gaussians
//!
//! Gaussian radial bases need a width and a set of centres, and both are extra
//! hyperparameters that interact badly with the cutoff. The spherical Bessel
//! basis (Klicpera et al., *Directional Message Passing*, ICLR 2020, adopted by
//! NN-xTB) is the orthogonal basis of the radial Laplacian on the ball of radius
//! `rc`,
//!
//! ```text
//! b_n(r) = sqrt(2/rc) · sin(nπr/rc) / r,      n = 1 … n_basis
//! ```
//!
//! with no free parameters at all. It is complete, its members are orthonormal
//! on the ball, and the frequency ladder is fixed by the cutoff rather than
//! chosen.
//!
//! # The envelope, and why C² matters
//!
//! `b_n(rc) = 0` already, but its DERIVATIVE is not zero there, so an atom
//! crossing the cutoff would produce a force discontinuity. The polynomial
//! envelope (same reference)
//!
//! ```text
//! u(x) = 1 − ((p+1)(p+2)/2)·x^p + p(p+2)·x^(p+1) − (p(p+1)/2)·x^(p+2),   x = r/rc
//! ```
//!
//! has `u(1) = u'(1) = u''(1) = 0` for any `p ≥ 2`. The second derivative
//! matters here specifically: this model feeds a potential energy surface whose
//! HESSIAN is computed, so a `C¹` cutoff would give finite but wrong force
//! constants for any pair sitting near `rc` — and nothing in an energy or force
//! check would show it.
//!
//! The envelope is Eq. (8) in Gasteiger (Klicpera), Groß and Günnemann,
//! [Directional Message Passing for Molecular Graphs](https://arxiv.org/html/2003.03123v2),
//! ICLR 2020. This implementation uses `p = 6` and applies the scalar
//! factor to the complete edge message so learned biases also vanish at the cutoff.
//! The tensor-product message follows [Batatia et al., NeurIPS 2022](https://doi.org/10.52202/068431-0830).

/// The order-six cutoff in factored form. The explicit triple root keeps
/// small edge weights and their derivatives accurate immediately inside the cutoff.
pub(super) fn cutoff_polynomial<T>(x: T) -> T
where
    T: Copy
        + std::ops::Mul<Output = T>
        + std::ops::Mul<f64, Output = T>
        + std::ops::Add<f64, Output = T>
        + std::ops::Sub<f64, Output = T>
        + std::ops::Neg<Output = T>,
{
    let gap = -(x - 1.0);
    let polynomial = ((((x * 21.0 + 15.0) * x + 10.0) * x + 6.0) * x + 3.0) * x + 1.0;
    gap * gap * gap * polynomial
}

/// The radial basis for one cutoff.
#[derive(Clone, Debug, PartialEq)]
pub struct BesselBasis {
    /// Number of basis functions.
    pub n_basis: usize,
    /// Cutoff radius in BOHR. Configs speak Ångström; the conversion happens at
    /// the config boundary so there is exactly one unit crossing.
    pub cutoff: f64,
}

impl BesselBasis {
    /// A basis of `n_basis` functions on the ball of radius `cutoff` (bohr).
    pub fn new(n_basis: usize, cutoff: f64) -> Self {
        Self { n_basis, cutoff }
    }

    /// The factor `u(r)` on a whole edge message, and `u'(r)`. The recorded
    /// v003 predictions predate it (`UNGATED_MESSAGES`).
    pub(super) fn message_gate(&self, r: f64) -> (f64, f64) {
        #[cfg(test)]
        if UNGATED_MESSAGES.with(|flag| flag.get()) {
            return (1.0, 0.0);
        }
        (self.envelope(r), self.envelope_derivative(r))
    }

    /// `u(r/rc)`, the smooth cutoff envelope.
    pub fn envelope(&self, r: f64) -> f64 {
        let x = r / self.cutoff;
        if x >= 1.0 {
            return 0.0;
        }
        cutoff_polynomial(x)
    }

    /// `du/dr`.
    pub fn envelope_derivative(&self, r: f64) -> f64 {
        let x = r / self.cutoff;
        if x >= 1.0 {
            return 0.0;
        }
        -168.0 * x.powi(5) * (1.0 - x).powi(2) / self.cutoff
    }

    /// The angular factor of a complete message is u(r) Y(direction).
    /// Applying the scalar gate here also covers learned radial biases.
    pub(super) fn message_harmonics_with_gradient(
        &self,
        delta: [f64; 3],
        distance: f64,
        lmax: usize,
        values: &mut [f64],
        gradients: &mut [[f64; 3]],
    ) {
        super::spherical::spherical_harmonics_with_gradient(delta, lmax, values, gradients);
        let (gate, slope) = self.message_gate(distance);
        let slope = slope / distance;
        for (value, gradient) in values.iter_mut().zip(gradients) {
            for (component, displacement) in gradient.iter_mut().zip(delta) {
                *component = gate * *component + *value * slope * displacement;
            }
            *value *= gate;
        }
    }

    /// Evaluate the enveloped basis at `r`, writing `n_basis` values into `out`.
    pub fn evaluate(&self, r: f64, out: &mut [f64]) {
        debug_assert_eq!(out.len(), self.n_basis);
        if r >= self.cutoff {
            out.fill(0.0);
            return;
        }
        let envelope = self.envelope(r);
        let norm = (2.0 / self.cutoff).sqrt();
        // r → 0 is a removable singularity: sin(kr)/r → k. Atoms never coincide
        // in a real structure, but a training set can contain a near-duplicate,
        // and returning inf there would carry through to a whole batch's gradients rather
        // than produce a visible error.
        let safe_r = r.max(1.0e-12);
        for (index, slot) in out.iter_mut().enumerate() {
            let k = (index + 1) as f64 * std::f64::consts::PI / self.cutoff;
            // Written EXACTLY as `evaluate_with_derivative` writes it — same
            // libm call, same association order — so the two agree bit for bit.
            // `norm * envelope * sin / r` and `norm * envelope * (sin / r)`
            // round differently, and two code paths computing the same quantity
            // to within an ulp is how a forward pass and its own gradient check
            // start disagreeing at the noise floor for reasons nobody can find.
            let bare = (k * safe_r).sin_cos().0 / safe_r;
            *slot = norm * envelope * bare;
        }
    }

    /// Evaluate the basis and its `d/dr`, for the force chain.
    pub fn evaluate_with_derivative(&self, r: f64, out: &mut [f64], d_out: &mut [f64]) {
        debug_assert_eq!(out.len(), self.n_basis);
        debug_assert_eq!(d_out.len(), self.n_basis);
        if r >= self.cutoff {
            out.fill(0.0);
            d_out.fill(0.0);
            return;
        }
        let envelope = self.envelope(r);
        let d_envelope = self.envelope_derivative(r);
        let norm = (2.0 / self.cutoff).sqrt();
        let safe_r = r.max(1.0e-12);
        for (index, (slot, d_slot)) in out.iter_mut().zip(d_out.iter_mut()).enumerate() {
            let k = (index + 1) as f64 * std::f64::consts::PI / self.cutoff;
            let (sin, cos) = (k * safe_r).sin_cos();
            // Must stay identical to `evaluate`'s expression; see the note there.
            let bare = sin / safe_r;
            let d_bare = (k * cos * safe_r - sin) / (safe_r * safe_r);
            *slot = norm * envelope * bare;
            *d_slot = norm * (d_envelope * bare + envelope * d_bare);
        }
    }
}

#[cfg(test)]
thread_local! {
    /// Test switch: the edge messages of the first MACE version, whose biased
    /// radial map was not multiplied by the cutoff envelope.
    static UNGATED_MESSAGES: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Test helper: run `f` on one worker thread with [`UNGATED_MESSAGES`] set.
#[cfg(test)]
pub(crate) fn with_ungated_messages<R: Send>(f: impl FnOnce() -> R + Send) -> R {
    rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .expect("a pool of one thread")
        .install(|| {
            UNGATED_MESSAGES.with(|flag| flag.set(true));
            f()
        })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The envelope vanishes to THIRD ORDER at the cutoff — so `u`, `u'` and
    /// `u''` all reach zero there.
    ///
    /// The test measures the vanishing ORDER by halving the distance to the
    /// cutoff and reading the ratio, rather than comparing each derivative
    /// against a hand-picked threshold. The order is the actual claim, and it
    /// is what separates the cases: a `C²` envelope gives `u ~ δ³`, `u' ~ δ²`,
    /// `u'' ~ δ¹`, while a merely `C¹` one would leave `u''` at a constant and
    /// its ratio at 1. A threshold test cannot tell those apart without
    /// somebody choosing the threshold to make it come out right.
    ///
    /// `u''` is the one that matters and the one a force-only check would miss:
    /// this model feeds a surface whose Hessian is computed, so a `C¹` cutoff
    /// gives finite, plausible, WRONG force constants for any pair near `rc`.
    #[test]
    fn the_envelope_vanishes_to_third_order_at_the_cutoff() {
        let basis = BesselBasis::new(8, 9.45);
        let rc = basis.cutoff;
        assert_eq!(basis.envelope(rc), 0.0);
        assert_eq!(basis.envelope_derivative(rc), 0.0);

        let curvature = |r: f64| {
            let h = 1.0e-6;
            (basis.envelope_derivative(r + h) - basis.envelope_derivative(r - h)) / (2.0 * h)
        };

        let value = |r: f64| basis.envelope(r);
        let slope = |r: f64| basis.envelope_derivative(r);
        let evaluators: [(&str, f64, &dyn Fn(f64) -> f64); 3] = [
            ("u", 3.0, &value),
            ("u'", 2.0, &slope),
            ("u''", 1.0, &curvature),
        ];
        for (name, order, evaluate) in evaluators {
            let far = evaluate(rc - 0.2).abs();
            let near = evaluate(rc - 0.1).abs();
            let ratio = far / near;
            let expected = 2.0f64.powf(order);
            assert!(
                (ratio - expected).abs() < 0.15 * expected,
                "{name} shrank by {ratio:.3}× when the distance to the cutoff was halved; a \
                 third-order zero requires {expected:.0}×. The cutoff is not C², so force \
                 constants for pairs near rc would be wrong with no visible symptom"
            );
        }
    }

    /// The analytic radial derivative matches a central difference.
    ///
    /// The whole force chain multiplies by `db/dr`. A wrong one gives forces
    /// that are smooth and plausible and inconsistent with the energy.
    #[test]
    fn the_radial_derivative_matches_a_finite_difference() {
        let basis = BesselBasis::new(8, 9.45);
        let step = 1.0e-6;
        let mut value = vec![0.0; 8];
        let mut derivative = vec![0.0; 8];
        let mut plus = vec![0.0; 8];
        let mut minus = vec![0.0; 8];

        for &r in &[0.5, 1.4, 3.0, 6.0, 9.0, 9.4] {
            basis.evaluate_with_derivative(r, &mut value, &mut derivative);
            basis.evaluate(r + step, &mut plus);
            basis.evaluate(r - step, &mut minus);
            for index in 0..8 {
                let numerical = (plus[index] - minus[index]) / (2.0 * step);
                assert!(
                    (derivative[index] - numerical).abs() <= 1.0e-6 * (1.0 + numerical.abs()),
                    "r={r} n={index}: db/dr analytic {:.9e} vs FD {numerical:.9e}",
                    derivative[index]
                );
            }
            // `evaluate` and `evaluate_with_derivative` must agree — two code
            // paths computing the same quantity is how they drift apart.
            let mut plain = vec![0.0; 8];
            basis.evaluate(r, &mut plain);
            for index in 0..8 {
                assert_eq!(
                    plain[index].to_bits(),
                    value[index].to_bits(),
                    "the two evaluators disagree at r={r}, n={index}"
                );
            }
        }
    }

    /// Everything is zero at and beyond the cutoff, exactly.
    ///
    /// Not "small": an atom leaving the neighbourhood must contribute nothing,
    /// or the energy jumps by whatever the residual was.
    #[test]
    fn the_basis_is_exactly_zero_beyond_the_cutoff() {
        let basis = BesselBasis::new(8, 9.45);
        let mut value = vec![1.0; 8];
        let mut derivative = vec![1.0; 8];
        for &r in &[9.45, 9.46, 20.0, 1.0e6] {
            basis.evaluate_with_derivative(r, &mut value, &mut derivative);
            assert!(
                value.iter().all(|v| *v == 0.0) && derivative.iter().all(|v| *v == 0.0),
                "r = {r} is at or beyond the cutoff but the basis is {value:?}"
            );
        }
    }

    /// A coincident pair produces finite numbers.
    ///
    /// `sin(kr)/r` has a removable singularity at the origin. Real structures
    /// never place two atoms at the same point, but training sets contain
    /// mistakes, and an `inf` here would carry through to a whole batch's gradients
    /// instead of producing something visible.
    #[test]
    fn a_coincident_pair_stays_finite() {
        let basis = BesselBasis::new(8, 9.45);
        let mut value = vec![0.0; 8];
        let mut derivative = vec![0.0; 8];
        basis.evaluate_with_derivative(0.0, &mut value, &mut derivative);
        assert!(
            value.iter().all(|v| v.is_finite()) && derivative.iter().all(|v| v.is_finite()),
            "r = 0 gave {value:?} / {derivative:?}"
        );
    }
}
