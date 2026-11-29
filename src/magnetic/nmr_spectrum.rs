// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Unit-area NMR Lorentzians on a width-resolving grid. Fixed 2001-point
//! sampling across different elements can miss narrow peaks. Width is FWHM
//! in ppm; auto sampling uses >=32 intervals per width, with no rescaling.
use super::cd_spectrum::CdLineShape;
use crate::error::{GxtbError, Result};
pub const NMR_MAX_POINTS: usize = 2_000_001;
#[derive(Clone, Copy, Debug)]
pub struct NmrSpectrumOptions {
    pub fwhm_ppm: f64,
    pub start: Option<f64>,
    pub stop: Option<f64>,
    pub points: Option<usize>,
}
impl Default for NmrSpectrumOptions {
    fn default() -> Self {
        Self {
            fwhm_ppm: 0.01,
            start: None,
            stop: None,
            points: None,
        }
    }
}
#[derive(Clone, Debug)]
pub struct NmrSpectrum {
    pub grid_ppm: Vec<f64>,
    pub elements: Vec<u8>,
    /// One column per element, one unit-area line per nucleus.
    pub intensity: Vec<Vec<f64>>,
    pub fwhm_ppm: f64,
    /// Nominal spacing of the uniformly sampled interval, in ppm.
    pub spacing_ppm: f64,
}
/// Broaden supplied shielding or consistently referenced shift positions.
/// Negative ppm is valid. Performs no electronic calculation. Explicit
/// grids must resolve the width as well as the automatic grid does. The
/// returned absolute coordinates must be strictly increasing in binary64.
pub fn broaden_nmr(sticks: &[(f64, u8)], o: &NmrSpectrumOptions) -> Result<NmrSpectrum> {
    if sticks.is_empty()
        || sticks
            .iter()
            .any(|(x, z)| !x.is_finite() || *z == 0 || *z > 118)
        || !o.fwhm_ppm.is_finite()
        || o.fwhm_ppm <= 0.
    {
        return Err(GxtbError::InvalidInput(
            "NMR needs finite positions, valid elements and positive finite FWHM in ppm".into(),
        ));
    }
    let low = o.start.unwrap_or_else(|| {
        sticks.iter().map(|(x, _)| *x).fold(f64::INFINITY, f64::min) - 5. * o.fwhm_ppm
    });
    let high = o.stop.unwrap_or_else(|| {
        sticks
            .iter()
            .map(|(x, _)| *x)
            .fold(f64::NEG_INFINITY, f64::max)
            + 5. * o.fwhm_ppm
    });
    if !low.is_finite() || !high.is_finite() || high <= low {
        return Err(GxtbError::InvalidInput(
            "NMR range needs finite start < stop".into(),
        ));
    }
    let required_intervals = ((high - low) / o.fwhm_ppm * 32.).ceil();
    if !required_intervals.is_finite() || required_intervals > (NMR_MAX_POINTS - 1) as f64 {
        return Err(GxtbError::InvalidInput(format!(
            "NMR width {} ppm across {low}..{high} ppm needs more than {NMR_MAX_POINTS} points; select an element, narrow the range or increase the width",
            o.fwhm_ppm
        )));
    }
    let required = required_intervals as usize + 1;
    let points = o.points.unwrap_or(required.max(2001));
    if points < required || !(2..=NMR_MAX_POINTS).contains(&points) {
        return Err(GxtbError::InvalidInput(format!(
            "NMR grid cannot resolve FWHM {} ppm: need {required}..{NMR_MAX_POINTS} points, got {points}; >=32 intervals per FWHM required",
            o.fwhm_ppm
        )));
    }
    let spacing = (high - low) / (points - 1) as f64;
    let grid: Vec<_> = (0..points)
        .map(|i| low + (high - low) * (i as f64 / (points - 1) as f64))
        .collect();
    if let Some(index) = grid.windows(2).position(|pair| pair[1] <= pair[0]) {
        return Err(GxtbError::InvalidInput(format!(
            "NMR grid exceeds floating-point resolution at points {index} and {}: \
             both round to {:.16e} ppm (nominal spacing {spacing:.6e} ppm). \
             Shift the reference toward zero or adjust the requested grid.",
            index + 1, grid[index],
        )));
    }
    let mut elements = Vec::new();
    for (_, z) in sticks {
        if !elements.contains(z) {
            elements.push(*z);
        }
    }
    let intensity = elements
        .iter()
        .map(|z| {
            grid.iter()
                .map(|x| {
                    sticks
                        .iter()
                        .filter(|(_, other)| other == z)
                        .map(|(center, _)| CdLineShape::Lorentzian.density(x - center, o.fwhm_ppm))
                        .sum()
                })
                .collect()
        })
        .collect();
    Ok(NmrSpectrum {
        grid_ppm: grid,
        elements,
        intensity,
        fwhm_ppm: o.fwhm_ppm,
        spacing_ppm: spacing,
    })
}
