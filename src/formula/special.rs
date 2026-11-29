// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.

pub const SQRT_PI: f64 = 1.772_453_850_905_515_9;

/// Coefficients of erf(sqrt(x)) / (2 sqrt(x) / sqrt(pi)) through x⁶.
/// See [DLMF 7.6.1](https://dlmf.nist.gov/7.6.E1).
pub(crate) const GAUSSIAN_ERF_SERIES: [f64; 7] = [
    1.0, -1.0 / 3.0, 0.1, -1.0 / 42.0, 1.0 / 216.0, -1.0 / 1320.0, 1.0 / 9360.0,
];

/// Above this reduced squared radius, use the regular error function.
pub(crate) const GAUSSIAN_ERF_SERIES_LIMIT: f64 = 0.01;


pub fn erf(x: f64) -> f64 {
    let ax = x.abs();
    if ax > 1.0 {
        if x < 0.0 {
            erfc(ax) - 1.0
        } else {
            1.0 - erfc(ax)
        }
    } else {
        let z = x * x;
        x * polevl(z, &ERF_T) / p1evl(z, &ERF_U)
    }
}

pub fn erfc(x: f64) -> f64 {
    if x < 0.0 {
        return 2.0 - erfc(-x);
    }
    if x < 1.0 {
        return 1.0 - erf(x);
    }

    let z = (-x * x).exp();
    if z == 0.0 {
        return 0.0;
    }

    if x < 8.0 {
        z * polevl(x, &ERFC_P) / p1evl(x, &ERFC_Q)
    } else {
        z * polevl(x, &ERFC_R) / p1evl(x, &ERFC_S)
    }
}

fn polevl(x: f64, coefficients: &[f64]) -> f64 {
    coefficients
        .iter()
        .fold(0.0, |value, coefficient| value * x + coefficient)
}

fn p1evl(x: f64, coefficients: &[f64]) -> f64 {
    let mut iter = coefficients.iter();
    let first = iter.next().copied().unwrap_or(0.0);
    iter.fold(x + first, |value, coefficient| value * x + coefficient)
}

const ERF_T: [f64; 5] = [
    9.604_973_739_870_516,
    90.026_019_720_384_27,
    2_232.005_345_946_843,
    7_003.325_141_128_051,
    55_592.301_301_039_49,
];

const ERF_U: [f64; 5] = [
    33.561_714_164_750_31,
    521.357_949_780_152_7,
    4_594.323_829_709_801,
    22_629.000_061_389_093,
    49_267.394_260_863_59,
];

const ERFC_P: [f64; 9] = [
    2.461_969_814_735_305e-10,
    0.564_189_564_831_068_9,
    7.463_210_564_422_699,
    48.637_197_098_568_14,
    196.520_832_956_077_1,
    526.445_194_995_477_3,
    934.528_527_171_957_6,
    1_027.551_886_895_157,
    557.535_335_369_399_4,
];

const ERFC_Q: [f64; 8] = [
    13.228_195_115_474_499,
    86.707_214_088_598_97,
    354.937_778_887_819_9,
    975.708_501_743_205_5,
    1_823.909_166_879_097_3,
    2_246.337_608_187_109_7,
    1_656.663_091_941_613_4,
    557.535_340_817_727_7,
];

const ERFC_R: [f64; 6] = [
    0.564_189_583_547_755_1,
    1.275_366_707_599_781,
    5.019_050_422_511_805,
    6.160_210_979_930_536,
    7.409_742_699_504_489_5,
    2.978_866_653_721_002,
];

const ERFC_S: [f64; 6] = [
    2.260_528_632_201_172_6,
    9.396_035_249_380_014,
    12.048_953_980_809_665,
    17.081_445_074_756_59,
    9.608_968_090_632_859,
    3.369_076_451_000_815,
];

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn erf_matches_reference_points() {
        assert!((erf(0.0) - 0.0).abs() < 1.0e-15);
        assert!((erf(1.0) - 0.842_700_792_949_714_9).abs() < 1.0e-15);
        assert!((erf(-1.0) + 0.842_700_792_949_714_9).abs() < 1.0e-15);
        assert!((erfc(1.0) - 0.157_299_207_050_285_13).abs() < 1.0e-15);
    }
}
