// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Richardson arbitration helper for the third/fourth-order gates
//! (design §1.6(d)).
//!
//! The higher-order gates compare an analytic derivative against central
//! differences of a lower-order analytic quantity. A central difference is
//! only trustworthy when its error really scales like `h²`, which is exactly
//! what a kink (one-sided derivative, guard branch inside the stencil) or a
//! round-off-dominated step destroys. [`richardson_arbitrated`] therefore
//! never returns a bare number: it returns the Richardson-extrapolated
//! estimate together with the measured convergence ratio, and refuses — with
//! a typed error — whenever that ratio is outside `[3.5, 4.5]` or any sample
//! is non-finite. The check is NaN-safe by construction (a NaN ratio is
//! "not inside the window").
//!
//! Dependency-free on purpose: later gates call it on kernels and on
//! frozen-density Hessian rows alike.

use std::fmt::{Display, Formatter};

/// Lower edge of the accepted convergence-ratio window.
pub const RATIO_MIN: f64 = 3.5;
/// Upper edge of the accepted convergence-ratio window.
pub const RATIO_MAX: f64 = 4.5;

/// Result of an accepted Richardson arbitration.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RichardsonEstimate {
    /// The coarsest step used.
    pub h: f64,
    /// Central difference `(f(h) − f(−h)) / 2h`.
    pub d_h: f64,
    /// Central difference at `h/2`.
    pub d_h2: f64,
    /// Central difference at `h/4`.
    pub d_h4: f64,
    /// Richardson extrapolation `(4·D_{h/2} − D_h) / 3` (error `O(h⁴)`).
    pub richardson: f64,
    /// Convergence ratio `(D_h − D_{h/2}) / (D_{h/2} − D_{h/4})`; `≈ 4` for a
    /// smooth function.
    pub ratio: f64,
}

/// Why an arbitration was refused.
#[derive(Clone, Debug, PartialEq)]
pub enum RichardsonError {
    /// `h` was not a finite positive number.
    InvalidStep { h: f64 },
    /// A function sample or central difference was NaN or infinite.
    NonFinite {
        h: f64,
        d_h: f64,
        d_h2: f64,
        d_h4: f64,
    },
    /// The convergence ratio was outside `[RATIO_MIN, RATIO_MAX]` (or NaN):
    /// a kink inside the stencil, a step too large for the `h²` regime, or a
    /// step so small that round-off dominates.
    RatioOutOfRange {
        h: f64,
        ratio: f64,
        d_h: f64,
        d_h2: f64,
        d_h4: f64,
    },
}

impl Display for RichardsonError {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidStep { h } => {
                write!(f, "richardson: step h = {h:e} is not finite and positive")
            }
            Self::NonFinite { h, d_h, d_h2, d_h4 } => write!(
                f,
                "richardson: non-finite central difference at h = {h:e} (D_h = {d_h:e}, D_h/2 = {d_h2:e}, D_h/4 = {d_h4:e})"
            ),
            Self::RatioOutOfRange {
                h,
                ratio,
                d_h,
                d_h2,
                d_h4,
            } => write!(
                f,
                "richardson: convergence ratio {ratio} outside [{RATIO_MIN}, {RATIO_MAX}] at h = {h:e} \
                 (D_h = {d_h:e}, D_h/2 = {d_h2:e}, D_h/4 = {d_h4:e}): kink or bad step"
            ),
        }
    }
}

impl std::error::Error for RichardsonError {}

/// Central-difference derivative of `f` at displacement `0`, Richardson
/// extrapolated from steps `h` and `h/2` and **arbitrated** by the `h/4`
/// convergence ratio.
///
/// `f(t)` must evaluate the differentiated quantity at displacement `t`
/// from the base point along the chosen direction (the caller closes over
/// the base point); the estimate is `d/dt f(t)` at `t = 0`.
///
/// # Errors
/// - [`RichardsonError::InvalidStep`] if `h` is not finite and positive;
/// - [`RichardsonError::NonFinite`] if any central difference is non-finite;
/// - [`RichardsonError::RatioOutOfRange`] if
///   `(D_h − D_{h/2}) / (D_{h/2} − D_{h/4})` is not inside
///   `[RATIO_MIN, RATIO_MAX]` — a NaN ratio (all three differences equal,
///   which includes a symmetric kink at the base point, and also a function
///   that is exactly polynomial of degree `≤ 2` in `t`) is refused too.
///
/// ```
/// use gxtb_rs::jet::richardson_arbitrated;
/// let x0 = 0.7_f64;
/// let est = richardson_arbitrated(|t| (x0 + t).sin(), 1.0e-2).unwrap();
/// assert!((est.richardson - x0.cos()).abs() <= 1.0e-9);
/// assert!((est.ratio - 4.0).abs() <= 1.0e-2);
/// assert!(richardson_arbitrated(|t| (t + 0.003).abs(), 1.0e-2).is_err());
/// ```
pub fn richardson_arbitrated(
    f: impl Fn(f64) -> f64,
    h: f64,
) -> Result<RichardsonEstimate, RichardsonError> {
    if !h.is_finite() || h <= 0.0 {
        return Err(RichardsonError::InvalidStep { h });
    }
    let central = |step: f64| (f(step) - f(-step)) / (2.0 * step);
    let d_h = central(h);
    let d_h2 = central(0.5 * h);
    let d_h4 = central(0.25 * h);
    if !(d_h.is_finite() && d_h2.is_finite() && d_h4.is_finite()) {
        return Err(RichardsonError::NonFinite { h, d_h, d_h2, d_h4 });
    }
    let richardson = (4.0 * d_h2 - d_h) / 3.0;
    let ratio = (d_h - d_h2) / (d_h2 - d_h4);
    // `RangeInclusive::contains` is `RATIO_MIN <= ratio && ratio <= RATIO_MAX`:
    // false for NaN, so a 0/0 ratio is refused rather than accepted.
    if !(RATIO_MIN..=RATIO_MAX).contains(&ratio) || !richardson.is_finite() {
        return Err(RichardsonError::RatioOutOfRange {
            h,
            ratio,
            d_h,
            d_h2,
            d_h4,
        });
    }
    Ok(RichardsonEstimate {
        h,
        d_h,
        d_h2,
        d_h4,
        richardson,
        ratio,
    })
}
