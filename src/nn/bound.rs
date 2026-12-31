// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! The bounded parameterization that turns a network output into a parameter
//! shift.
//!
//! This g-xTB adaptation uses a smooth bounded map. The NN-xTB paper
//! (Xia, Thie, Soon and Barca, Nat. Commun. 17:7302 (2026)) instead uses a
//! gradient-preserving clamp; the tanh below is our choice, not its formula.
//! The network writes an unbounded real `x`, which becomes a bounded shift
//!
//! ```text
//! B(x) = s · tanh(c · x / s),        |B| < s,   B(0) = 0,   B'(0) = c
//! ```
//!
//! Three separate jobs are riding on that one expression, and dropping any of
//! them breaks something different:
//!
//!  * **Bounding.** `|B| < s` keeps a parameter inside a physically sensible
//!    window no matter what the network emits, including during early training
//!    when it emits out-of-range values. Without it a single bad step can produce a
//!    parameter that makes the SCF diverge, and the training run dies rather
//!    than recovering.
//!  * **Identity initialization.** `c = 1e-4` — the paper's inner scale — makes
//!    the initial shift `O(1e-4)` for an MLP whose outputs are `O(1)`. Training
//!    therefore STARTS from the baseline potential energy surface and moves away
//!    from it, rather than starting somewhere arbitrary and having to find its
//!    way back. Using a bare `s·tanh(x/s)` looks equivalent and is not: the
//!    first forward pass would already have displaced every parameter by an
//!    `O(s)` amount.
//!  * **Gradient conditioning.** `B'(x) = c·sech²(c·x/s)` is small and nearly
//!    constant near the origin, so the parameter head cannot saturate before the
//!    encoder has learned anything.
//!
//! `tanh` is `C^∞`, so the potential energy surface stays twice differentiable
//! and the learned forces are consistent with the learned energies — a `clamp`
//! would have given a kink where the derivative jumps, and the force at that
//! geometry would be wrong on one side.
//!
//! # Additive versus multiplicative
//!
//! Some parameters must stay positive: a Hubbard `η ≤ 0` destroys the SCC
//! energy's convexity, a repulsion `α ≤ 0` turns the repulsive wall into an
//! attractive well. An additive shift bounded by `s` can cross zero whenever
//! `s > p⁰`, so those classes use
//!
//! ```text
//! p = p⁰ · exp(B(x))
//! ```
//!
//! which is positive for every real `x` — structurally, not by a runtime check
//! that a training run would trip a thousand times.
//!
//! The two forms give `s` DIFFERENT UNITS, and the bound table has to be read
//! accordingly: additive `s` is in the parameter's own physical units, while
//! multiplicative `s` is a dimensionless log-space bound (`s = 0.15` means
//! `e^±0.15`, about ±16%).

/// How a class's shift is applied to its baseline value.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Parameterization {
    /// `p = p⁰ + B(x)`. `bound` is in the parameter's physical units.
    Additive,
    /// `p = p⁰ · exp(B(x))`. `bound` is a dimensionless log-space bound.
    Multiplicative,
}

/// The paper's inner scale. See the module docs: this is what makes an
/// untrained network start from the baseline surface.
pub const INNER_SCALE: f64 = 1.0e-4;

/// `B(x) = s · tanh(c · x / s)`.
pub fn bounded_shift(x: f64, bound: f64) -> f64 {
    if bound <= 0.0 {
        return 0.0;
    }
    bound * (INNER_SCALE * x / bound).tanh()
}

/// `dB/dx = c · sech²(c·x/s)`.
///
/// Needed by every adjoint: the loss gradient reaching the network head is
/// `∂L/∂p · dp/dx`, and `dp/dx` runs through here.
pub fn bounded_shift_derivative(x: f64, bound: f64) -> f64 {
    if bound <= 0.0 {
        return 0.0;
    }
    let t = (INNER_SCALE * x / bound).tanh();
    INNER_SCALE * (1.0 - t * t)
}

/// `B''(x) = −2c²/s · tanh(u) · sech²(u)`, `u = c·x/s`.
///
/// # Who needs this, and who does not
///
/// NOT the force adjoint. `∂²E/∂x∂R = (∂²E/∂p∂R)·B'(x)` because `B` is a
/// function of `x` ALONE — the bounded map does not know where the nuclei are —
/// so the mixed second derivative picks up the first derivative of `B` and
/// nothing else. design §11 (the analytic force-loss adjoint) therefore never reaches here.
///
/// The nuclear derivative of the composed map `B(x(R))` DOES need it:
/// `B_RR = B' x_RR + B'' x_R x_R^T`. This is used by
/// `NuclearOutputDerivatives::bounded`. A second derivative with respect
/// to raw parameter outputs also needs this term.
pub fn bounded_shift_second_derivative(x: f64, bound: f64) -> f64 {
    if bound <= 0.0 {
        return 0.0;
    }
    let t = (INNER_SCALE * x / bound).tanh();
    -2.0 * INNER_SCALE * INNER_SCALE / bound * t * (1.0 - t * t)
}

/// The `tanh` argument `u = c·x/s` — the natural coordinate for asking how far
/// a slot has pushed into the plateau.
///
/// `|B|/s = tanh(|u|)` is the fraction of the bound the slot has spent and
/// `sech²(u) = B'(x)/c` is what is left of its gradient. A zero or negative
/// bound is a disabled class, whose `u` is zero by definition rather than by
/// division.
pub fn saturation_argument(x: f64, bound: f64) -> f64 {
    if bound <= 0.0 {
        return 0.0;
    }
    INNER_SCALE * x / bound
}

/// Whether a slot has pushed past `warn` in units of `u = c·x/s`.
///
/// This is a MEASUREMENT, not a limit: nothing clamps, and `B` stays `C^∞`
/// however far out `x` goes. At the default `warn = 0.9` a slot has spent
/// `tanh(0.9) = 72%` of its bound and has `sech²(0.9) = 49%` of its gradient,
/// which is the point at which a head is on its way to no longer learning —
/// while the loss curve still moves, because the other heads are still free.
pub fn is_saturated(x: f64, bound: f64, warn: f64) -> bool {
    saturation_argument(x, bound).abs() > warn
}

/// Apply a network output to a baseline parameter.
pub fn apply(baseline: f64, x: f64, bound: f64, kind: Parameterization) -> f64 {
    let shift = bounded_shift(x, bound);
    match kind {
        Parameterization::Additive => baseline + shift,
        Parameterization::Multiplicative => baseline * shift.exp(),
    }
}

/// `dp/dx` for the applied parameter.
pub fn apply_derivative(baseline: f64, x: f64, bound: f64, kind: Parameterization) -> f64 {
    let d_shift = bounded_shift_derivative(x, bound);
    match kind {
        Parameterization::Additive => d_shift,
        Parameterization::Multiplicative => baseline * bounded_shift(x, bound).exp() * d_shift,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `B` is bounded by `s` for any input, including inputs no sane network
    /// would produce.
    ///
    /// This is the property the whole design rests on: it is what lets a
    /// training run survive a bad optimizer step instead of producing a
    /// parameter set that makes the SCF diverge.
    #[test]
    fn the_shift_is_bounded_for_every_input() {
        for &bound in &[0.01, 0.5, 20.0] {
            for &x in &[
                0.0,
                1.0,
                -1.0,
                1.0e6,
                -1.0e6,
                1.0e30,
                -1.0e30,
                f64::MAX,
                f64::MIN,
            ] {
                let shift = bounded_shift(x, bound);
                assert!(
                    shift.abs() <= bound,
                    "B({x}) = {shift} escaped the bound {bound}"
                );
                assert!(shift.is_finite(), "B({x}) = {shift} is not finite");
            }
        }
    }

    /// An untrained network — outputs `O(1)` — must leave the parameters
    /// essentially where they were.
    ///
    /// This is the identity-initialization claim, and it is the one that a bare
    /// `s·tanh(x/s)` would silently break: without the `c = 1e-4` inner scale
    /// the same `O(1)` output would move the parameter by `O(s)` on the very
    /// first forward pass, and training would start from a displaced potential
    /// energy surface rather than from the baseline one.
    #[test]
    fn an_untrained_network_starts_from_the_baseline_surface() {
        let bound = 0.5;
        for &x in &[-2.0, -1.0, -0.5, 0.5, 1.0, 2.0] {
            let shift = bounded_shift(x, bound);
            assert!(
                shift.abs() < 3.0e-4,
                "an O(1) network output moved the parameter by {shift:.3e}; with the inner \
                 scale c = {INNER_SCALE} it must stay of that order"
            );
        }
        assert_eq!(bounded_shift(0.0, bound), 0.0, "B(0) must be exactly zero");
    }

    /// A multiplicative class stays strictly positive for ANY input.
    ///
    /// Not "usually positive" — a Hubbard `η ≤ 0` destroys the SCC energy's
    /// convexity and a repulsion `α ≤ 0` inverts the repulsive wall, and both
    /// would be reported as a converged calculation with a wrong answer.
    #[test]
    fn multiplicative_classes_cannot_cross_zero() {
        for &baseline in &[1.0e-3, 0.47, 12.0] {
            for &x in &[0.0, 1.0e6, -1.0e6, 1.0e30, -1.0e30, f64::MAX, f64::MIN] {
                let value = apply(baseline, x, 0.15, Parameterization::Multiplicative);
                assert!(
                    value > 0.0 && value.is_finite(),
                    "p⁰ = {baseline}, x = {x} gave p = {value}, which is not a positive finite \
                     number"
                );
            }
        }
        // An ADDITIVE shift with a bound larger than the baseline CAN cross
        // zero — which is exactly why positive-required classes may not use it.
        let crossed = apply(0.1, -1.0e9, 0.5, Parameterization::Additive);
        assert!(
            crossed < 0.0,
            "the additive form must be able to cross zero, or this test is not \
             demonstrating why the multiplicative form is needed"
        );
    }

    /// The analytic derivative must match a finite difference of the applied
    /// parameter, for both parameterizations.
    ///
    /// Every training adjoint multiplies by `dp/dx`. A wrong factor here scales
    /// every gradient in the model by a constant, which does not stop training —
    /// it just makes it converge to the wrong place at the wrong rate.
    #[test]
    fn the_parameter_derivative_matches_a_finite_difference() {
        let step = 1.0e-3;
        for kind in [Parameterization::Additive, Parameterization::Multiplicative] {
            for &baseline in &[0.05, 1.0, 7.5] {
                for &bound in &[0.05, 0.4] {
                    for &x in &[-3.0, -0.4, 0.0, 0.7, 5.0] {
                        let analytic = apply_derivative(baseline, x, bound, kind);
                        let numerical = (apply(baseline, x + step, bound, kind)
                            - apply(baseline, x - step, bound, kind))
                            / (2.0 * step);
                        assert!(
                            (analytic - numerical).abs() <= 1.0e-12 + 1.0e-6 * analytic.abs(),
                            "{kind:?} p⁰={baseline} s={bound} x={x}: dp/dx analytic \
                             {analytic:.12e} vs FD {numerical:.12e}"
                        );
                    }
                }
            }
        }
    }

    /// `B''` matches a central difference of `B'`, for every bound.
    ///
    /// Nothing in production calls `B''` yet (the force adjoint does not need
    /// it — see its doc), so this gate is what keeps it correct until
    /// something does. A second derivative that is only exercised the day a
    /// second-order optimizer lands is a second derivative nobody checked.
    ///
    /// The probe runs over `|u| <= 4`, which is `|B|/s` up to `0.9993` — far
    /// beyond anything a training run reaches. Past about `|u| = 10` the
    /// EXISTING `bounded_shift_derivative` loses most of its significant
    /// digits to the cancellation in `1 - t*t` as `t → 1` (at `u = 13` the
    /// subtraction keeps four digits of a value that is itself `1e-11`), so a
    /// difference of it out there measures that cancellation and not `B''`.
    /// The regime is irrelevant — `B'` is `1e-15 · c` there and the head has
    /// stopped learning long before — so the expression is left alone and the
    /// gate stays where the numbers mean something.
    #[test]
    fn the_second_derivative_matches_a_difference_of_the_first() {
        let step = 1.0e-1;
        let mut worst = 0.0f64;
        let mut worst_at = (0.0, 0.0);
        for &bound in &[0.02, 0.15, 1.0] {
            // `x` chosen so `u = c·x/s` covers the same range for every bound.
            for &u in &[-4.0, -2.0, -1.0, -0.3, 0.0, 0.3, 1.0, 2.0, 4.0] {
                let x = u * bound / INNER_SCALE;
                let analytic = bounded_shift_second_derivative(x, bound);
                let numerical = (bounded_shift_derivative(x + step, bound)
                    - bounded_shift_derivative(x - step, bound))
                    / (2.0 * step);
                let scale = analytic.abs().max(numerical.abs());
                if scale == 0.0 {
                    assert_eq!(analytic, numerical, "both must be zero at u = {u}");
                    continue;
                }
                let error = (analytic - numerical).abs() / scale;
                if error > worst {
                    worst = error;
                    worst_at = (bound, u);
                }
            }
        }
        println!(
            "B'' vs a central difference of B': worst relative {worst:.3e} at s = {}, u = {}",
            worst_at.0, worst_at.1
        );
        assert!(
            worst <= 1.0e-6,
            "B'' disagrees with a difference by {worst:.3e}"
        );
        // At the origin `tanh(0) = 0`, so the curvature vanishes exactly: the
        // map is locally LINEAR there, which is what identity initialization
        // rests on.
        assert_eq!(bounded_shift_second_derivative(0.0, 0.15), 0.0);
        // A disabled class has no curvature either.
        assert_eq!(bounded_shift_second_derivative(1.0e6, 0.0), 0.0);
    }

    /// The saturation predicate is the documented `|c·x/s| > warn`, and the
    /// numbers the reports quote follow from it.
    #[test]
    fn the_saturation_predicate_is_the_tanh_argument() {
        // Exactness first, on a case with no rounding anywhere: with `s = 1`
        // the argument is `c·x`, so `x = 1` gives `u = c` EXACTLY and the
        // threshold comparison is not a coin flip on the last bit.
        assert_eq!(saturation_argument(1.0, 1.0), INNER_SCALE);
        assert!(
            !is_saturated(1.0, 1.0, INNER_SCALE),
            "the threshold is exclusive: |u| > warn, not >="
        );
        assert!(is_saturated(1.000_001, 1.0, INNER_SCALE));
        assert!(is_saturated(-1.000_001, 1.0, INNER_SCALE), "and symmetric");

        let bound = 0.15;
        let warn = 0.9;
        let at = warn * bound / INNER_SCALE;
        assert!((saturation_argument(at, bound) - warn).abs() <= 1.0e-12);
        assert!(is_saturated(at * 1.01, bound, warn));
        assert!(!is_saturated(at * 0.99, bound, warn));
        assert!(!is_saturated(0.0, bound, warn));
        // The two numbers the reports print, from the same `u`.
        let u = saturation_argument(at, bound);
        let spent = bounded_shift(at, bound).abs() / bound;
        assert!(
            (spent - u.tanh()).abs() <= 1.0e-12,
            "|B|/s = {spent} is not tanh(u) = {}",
            u.tanh()
        );
        let remaining = bounded_shift_derivative(at, bound) / INNER_SCALE;
        assert!(
            (remaining - (1.0 - u.tanh() * u.tanh())).abs() <= 1.0e-12,
            "B'/c = {remaining} is not sech^2(u)"
        );
        println!(
            "at u = {u:.3}: |B|/s = {spent:.4}, B'/c = {remaining:.4} — the two numbers every \
             saturation report quotes"
        );
        // A disabled class is never saturated, whatever the network emits.
        assert!(!is_saturated(1.0e30, 0.0, warn));
    }

    /// A zero bound disables the class entirely, and does so EXACTLY.
    ///
    /// This is how a class is turned off in a training config, and how an
    /// untrained-element fallback zeroes a shift. "Very nearly the baseline" is
    /// not good enough: the bit-parity fixtures compare byte patterns, so a
    /// disabled class has to give back the baseline bit for bit.
    #[test]
    fn a_zero_bound_returns_the_baseline_exactly() {
        for kind in [Parameterization::Additive, Parameterization::Multiplicative] {
            for &baseline in &[0.0, -3.25, 1.0e-9, 88.125] {
                for &x in &[0.0, 5.0, -5.0, 1.0e12] {
                    let value = apply(baseline, x, 0.0, kind);
                    assert_eq!(
                        value.to_bits(),
                        baseline.to_bits(),
                        "{kind:?} with a zero bound must return the baseline bit for bit"
                    );
                }
            }
        }
    }
}
