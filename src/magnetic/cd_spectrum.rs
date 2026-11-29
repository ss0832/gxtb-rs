// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Area-normalized, signed circular-dichroism line broadening.
//!
//! The Rosenfeld convention used here is
//! `Delta_epsilon(x) = C * x * sum_n R_n g(x-x_n)` with unit-area `g`.
//! `R` is in `10^-40 esu^2 cm^2`, `x` and FWHM share either eV or cm^-1,
//! and `C = 32 pi^3 N_A 10^-40 / (3000 ln(10) h c)` (Gaussian cgs).
//! Thus changing the linear energy unit leaves Delta-epsilon unchanged.
//! Integrating `Delta_epsilon(x)/x` recovers the signed rotatory-strength sum.
//! Wavelengths are companion coordinates, never a density per nanometre.

use crate::magnetic::compensated_sum;
use crate::error::{GxtbError, Result};

/// Molar differential extinction per `x * R[10^-40] * profile[1/x]`.
pub const DELTA_EPSILON_PER_CGS_1E40: f64 = 32.0
    * std::f64::consts::PI
    * std::f64::consts::PI
    * std::f64::consts::PI
    * 6.022_140_76e23
    * 1.0e-40
    / (3000.0 * std::f64::consts::LN_10 * 6.626_070_15e-27 * 2.997_924_58e10);

/// A unit-area line shape. Widths are full widths at half maximum.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CdLineShape {
    Gaussian,
    Lorentzian,
}

impl CdLineShape {
    pub fn parse(name: &str) -> Result<Self> {
        match name {
            "gaussian" => Ok(Self::Gaussian),
            "lorentzian" => Ok(Self::Lorentzian),
            _ => Err(GxtbError::InvalidInput(format!(
                "CD profile must be gaussian or lorentzian, got {name}"
            ))),
        }
    }
    pub fn name(self) -> &'static str {
        match self {
            Self::Gaussian => "gaussian",
            Self::Lorentzian => "lorentzian",
        }
    }
    pub fn density(self, delta: f64, fwhm: f64) -> f64 {
        match self {
            Self::Gaussian => {
                let a = 4.0 * std::f64::consts::LN_2;
                (a / std::f64::consts::PI).sqrt() / fwhm * (-a * (delta / fwhm).powi(2)).exp()
            }
            Self::Lorentzian => {
                let scale = fwhm.max(delta.abs());
                let distance = delta / scale;
                let width = fwhm / scale;
                let square = distance * distance + 0.25 * width * width;
                (0.5 / (std::f64::consts::PI * square)) * width / scale
            }
        }
    }
}

/// The linear energy coordinate of a CD curve.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CdAxis {
    ElectronVolt,
    Wavenumber,
}
impl CdAxis {
    pub fn unit(self) -> &'static str {
        match self {
            Self::ElectronVolt => "eV",
            Self::Wavenumber => "cm^-1",
        }
    }
}

/// Uniform inclusive grid and line broadening, all in the selected axis unit.
#[derive(Clone, Copy, Debug)]
pub struct CdBroadening {
    pub start: f64,
    pub stop: f64,
    pub points: usize,
    pub fwhm: f64,
    pub profile: CdLineShape,
}
impl CdBroadening {
    pub fn validate(&self) -> Result<()> {
        if !self.start.is_finite()
            || !self.stop.is_finite()
            || self.start < 0.0
            || self.stop <= self.start
            || !self.fwhm.is_finite()
            || self.fwhm <= 0.0
            || self.points < 2
            || self.points > 1_000_001
        {
            return Err(GxtbError::InvalidInput("CD broadening needs 0 <= start < stop, finite positive FWHM, and 2..1000001 points".into()));
        }
        Ok(())
    }
}

/// Continuous curve. The rotatory density is in `10^-40 esu^2 cm^2 / axis_unit`.
#[derive(Clone, Debug)]
pub struct ContinuousCdSpectrum {
    pub grid: Vec<f64>,
    pub rotatory_density: Vec<f64>,
    /// Differential molar extinction, `L mol^-1 cm^-1`, positive or negative.
    pub delta_epsilon: Vec<f64>,
    pub axis: CdAxis,
    pub broadening: CdBroadening,
    /// Whether every electronic/response solve behind the supplied sticks converged.
    /// `None` means the sticks were supplied independently and their status is unknown.
    pub converged: Option<bool>,
    pub warnings: Vec<String>,
}

/// Broaden positive-frequency sticks `(center, R[10^-40])` without clipping signs.
/// Empty sticks yield a zero curve. Invalid sticks or grid controls are refused.
pub fn broaden_cd(
    sticks: &[(f64, f64)],
    axis: CdAxis,
    options: &CdBroadening,
) -> Result<ContinuousCdSpectrum> {
    options.validate()?;
    if sticks
        .iter()
        .any(|(x, r)| !x.is_finite() || *x <= 0.0 || !r.is_finite())
    {
        return Err(GxtbError::InvalidInput(
            "CD sticks need finite positive frequencies and finite signed rotatory strengths"
                .into(),
        ));
    }
    let mut grid = Vec::with_capacity(options.points);
    let mut density = Vec::with_capacity(options.points);
    let mut epsilon = Vec::with_capacity(options.points);
    for p in 0..options.points {
        let x = options.start
            + (options.stop - options.start) * (p as f64 / (options.points - 1) as f64);
        let r = compensated_sum(sticks.iter().map(|(center, strength)| {
            strength * options.profile.density(x - center, options.fwhm)
        }));
        grid.push(x);
        density.push(r);
        epsilon.push(DELTA_EPSILON_PER_CGS_1E40 * x * r);
    }
    Ok(ContinuousCdSpectrum {
        grid,
        rotatory_density: density,
        delta_epsilon: epsilon,
        axis,
        broadening: *options,
        converged: None,
        warnings: Vec::new(),
    })
}

/// Select the existing ECD length or velocity stick strengths.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EcdGauge {
    Length,
    Velocity,
}

/// Continuous ECD of already-computed TD states; performs no SCF or TD solve.
pub fn broaden_ecd(
    ecd: &super::ecd::EcdSpectrum,
    gauge: EcdGauge,
    options: &CdBroadening,
) -> Result<ContinuousCdSpectrum> {
    let sticks: Vec<_> = ecd
        .states
        .iter()
        .map(|s| {
            (
                s.omega_ev,
                match gauge {
                    EcdGauge::Length => s.rotatory_length_cgs,
                    EcdGauge::Velocity => s.rotatory_velocity_cgs,
                },
            )
        })
        .collect();
    let mut result = broaden_cd(&sticks, CdAxis::ElectronVolt, options)?;
    result.converged = Some(ecd.converged);
    result.warnings = ecd.warnings.clone();
    Ok(result)
}
