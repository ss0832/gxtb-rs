// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//
// The molecular model below follows the source of multicharge
// (https://github.com/grimme-lab/multicharge, Apache-2.0), files
// src/multicharge/model/eeqbc.f90 and src/multicharge/param.f90, and is treated
// as a modified version of it. License text:
// third_party/licenses/multicharge-0.6.0/LICENSE.
// Changes: rewritten in Rust; g-xTB 2.0.1 constants and element parameters; no
// `kqeta` term; element-scaled van der Waals radii; right-hand side formed from
// pair differences; separate periodic image sums; generic Jet evaluation and
// analytic derivatives.

//! Bond-capacitor electronegativity equilibration charge model (EEQ-BC 2025).
//!
//! This is the charge model that feeds the q-vSZP basis `q_input` in the
//! reference g-xTB Reference (multicharge `new_eeqbc2025_model`). It replaces the
//! earlier simplified diagonal-capacitance EEQ. The model solves an augmented
//! linear system `A q = x` of dimension `nat + 1`; the atomic charges are the
//! first `nat` entries.
//!
//! Reference: T. Froitzheim, M. Müller, A. Hansen, S. Grimme,
//! [*J. Chem. Phys.* **162**, 214109 (2025)](https://doi.org/10.1063/5.0268978).
//!
//! Globals are the g-xTB values (which differ from multicharge GitHub main):
//! `kcnrad = 0.3`, `kbc = 0.75`, `cn_exp = 2.0`, `norm_exp = 0.75`, no `kqeta`
//! term.

use rayon::prelude::*;

use crate::error::{GxtbError, Result};
use crate::formula::eeqbc_data::{PAULING_EN, VDWRAD_PACKED};
use crate::formula::special::{GAUSSIAN_ERF_SERIES, GAUSSIAN_ERF_SERIES_LIMIT, erf};
use crate::jet::{LhsOps, Scalar};

/// CN scaling factor for the effective charge width.
pub const EEQBC_KCNRAD: f64 = 0.3;
/// Steepness of the error function in the bond capacitance.
pub const EEQBC_KBC: f64 = 0.75;
/// Steepness of the EEQ-BC coordination-number counting function.
pub const EEQBC_CN_EXP: f64 = 2.0;
/// Exponent of the distance/CN normalization.
pub const EEQBC_NORM_EXP: f64 = 0.75;

pub(crate) const SQRT_2_OVER_PI: f64 = 0.797_884_560_802_865_4; // sqrt(2/pi)
const EEQBC_EN_NORM: f64 = 3.98; // fluorine Pauling EN

/// Resolved per-atom element parameters plus geometry for the EEQ-BC solve.
///
/// All distances are in Bohr; positions follow the molecule convention.
#[derive(Clone, Debug)]
pub struct Eeqbc2025Input {
    pub positions: Vec<[f64; 3]>,
    pub numbers: Vec<u8>,
    pub total_charge: f64,
    pub chi: Vec<f64>,
    pub eta: Vec<f64>,
    /// Charge width (`rad`).
    pub rad: Vec<f64>,
    pub kcnchi: Vec<f64>,
    pub kqchi: Vec<f64>,
    pub cap: Vec<f64>,
    /// Element scale applied to the pair VdW radius before bond capacitance.
    pub rvdw_scale: Vec<f64>,
    /// Covalent radii used for the EEQ-BC coordination number (`rcov`).
    pub rcov: Vec<f64>,
    pub avg_cn: Vec<f64>,
    /// 3D periodic cell: the EEQ-BC model is SHORT-RANGED (its Coulomb block
    /// is modulated by the erf-switched bond capacitance), so the periodic
    /// solve is a pure real-space image sum with Γ-point folding — no Ewald
    /// (periodic/THEORY.md §5).
    pub cell: Option<crate::periodic::Lattice>,
}

/// Result of an EEQ-BC charge solve, including the intermediates that are
/// useful for analysis runs and for cross-checking against reference results.
#[derive(Clone, Debug)]
pub struct Eeqbc2025Solution {
    pub charges: Vec<f64>,
    pub cn: Vec<f64>,
    pub qloc: Vec<f64>,
    pub lagrange_multiplier: f64,
}

/// Pauling electronegativity normalized to fluorine, with the actinide
/// overrides used by the EEQ-BC 2025 parametrization.
pub fn eeqbc_en_normalized(z: u8) -> f64 {
    let num = z as usize;
    let mut en = if num >= 1 && num <= PAULING_EN.len() {
        PAULING_EN[num - 1]
    } else {
        0.0
    };
    if num >= 90 {
        en = 1.30;
    }
    match num {
        87 => en = 0.80,
        89 => en = 1.00,
        90 | 91 | 92 | 95 => en = 1.10,
        93 | 94 | 97 | 103 => en = 1.20,
        _ => {}
    }
    en / EEQBC_EN_NORM
}

/// D3 van-der-Waals pair radius (Angstrom) used as `rvdw` in the bond
/// capacitance. The packed table is `aatoau * [...]`; the EEQ-BC model later
/// multiplies by `autoaa`, so the two conversions cancel and the literal
/// Angstrom value is returned directly.
pub fn eeqbc_vdw_rad_pair(z1: u8, z2: u8) -> f64 {
    let (a, b) = (z1 as usize, z2 as usize);
    let (hi, lo) = if a >= b { (a, b) } else { (b, a) };
    // Atomic number zero names no element. Without this line `hi - 1` leaves
    // the range of `usize` for (0, 0), and (0, Z) reads the entry of another pair.
    if lo == 0 {
        return 0.0;
    }
    // 1-based packed index lo + hi*(hi-1)/2; here 0-based subtract 1.
    let idx = lo + hi * (hi - 1) / 2;
    if idx >= 1 && idx <= VDWRAD_PACKED.len() {
        VDWRAD_PACKED[idx - 1]
    } else {
        0.0
    }
}

// --- f64-only helpers hoisted out of the generic bodies (design §1.2 `LhsOps`) --
// Inside a scope carrying `where f64: LhsOps<T>` an `f64 ∘ f64` binary operation
// resolves against the param-env candidate `f64: Op<T>` and fails to compile.
// Every purely-`f64` arithmetic expression of the genericized EEQ-BC value path
// therefore lives in one of these non-generic helpers; each is the VERBATIM
// sub-expression it replaced, so the `T = f64` instantiation is bit-identical.

/// `rcov_i + rcov_j` — the EEQ-BC coordination-number pair radius.
#[inline]
fn eeqbc_rcov_sum(rcov: &[f64], i: usize, j: usize) -> f64 {
    rcov[i] + rcov[j]
}

/// `en_j − en_i` — the EN weight of the local-charge counting function.
#[inline]
fn eeqbc_en_difference(en: &[f64], j: usize, i: usize) -> f64 {
    en[j] - en[i]
}

/// `total_charge / nat` — the uniform `qloc` offset.
#[inline]
fn eeqbc_charge_per_atom(total_charge: f64, nat: usize) -> f64 {
    total_charge / nat as f64
}

/// `rvdw_pair · ½ (scale_i + scale_j)` — the element-scaled pair vdW radius.
#[inline]
fn eeqbc_pair_rvdw(input: &Eeqbc2025Input, i: usize, j: usize) -> f64 {
    eeqbc_vdw_rad_pair(input.numbers[i], input.numbers[j])
        * 0.5
        * (input.rvdw_scale[i] + input.rvdw_scale[j])
}

/// `1 / avg_cn^{norm_exp}` — the CN normalization of the charge width.
#[inline]
fn eeqbc_radv_norm_cn(avg_cn: f64) -> f64 {
    1.0 / avg_cn.powf(EEQBC_NORM_EXP)
}

/// `√(cap_i cap_j) · ½` — the geometry-independent prefactor of [`cpair`].
#[inline]
fn cpair_prefactor(cap_i: f64, cap_j: f64) -> f64 {
    (cap_i * cap_j).sqrt() * 0.5
}

/// EEQ-BC coordination-number counting function
/// `½ (1 + erf(−cn_exp (r − rc) / rc^{norm_exp}))`.
///
/// Value path genericized over [`Scalar`] (the generic EEQ-BC value path); bit-identical at
/// `T = f64` — [`Scalar::erf`] for `f64` forwards to the same
/// [`crate::formula::special::erf`] the original called (see the `legacy` test
/// module). `rc` is a parameter and stays `f64`. No kinks: `erf` is entire.
pub(crate) fn erf_count<T: Scalar>(r: T, rc: f64) -> T
where
    f64: LhsOps<T>,
{
    0.5 * (1.0 + (-EEQBC_CN_EXP * (r - rc) / rc.powf(EEQBC_NORM_EXP)).erf())
}

/// `|r_i − r_j|` in the operation order of the hand-written EEQ-BC pair loops.
fn distance<T: Scalar>(positions: &[[T; 3]], i: usize, j: usize) -> T
where
    f64: LhsOps<T>,
{
    let d = [
        positions[i][0] - positions[j][0],
        positions[i][1] - positions[j][1],
        positions[i][2] - positions[j][2],
    ];
    (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt()
}

/// Bond capacitance between two atoms: `sqrt(cap_i cap_j) * 0.5 * (1 + erf(arg))`
/// with `arg = -kbc (r - rvdw) / rvdw`.
///
/// Value path genericized over [`Scalar`] (the generic EEQ-BC value path); the `√(cap_i cap_j)·½`
/// prefactor is hoisted into [`cpair_prefactor`] because it is an `f64 ∘ f64`
/// product (design §1.2 `LhsOps` rule) — `a * b * c` associates as `(a*b)*c`, so
/// the split is bit-identical.
pub(crate) fn cpair<T: Scalar>(r: T, rvdw: f64, cap_i: f64, cap_j: f64) -> T
where
    f64: LhsOps<T>,
{
    let arg = -EEQBC_KBC * (r - rvdw) / rvdw;
    cpair_prefactor(cap_i, cap_j) * (1.0 + arg.erf())
}

/// The EEQ-BC screened-Coulomb VALUE kernel `erf(√(r² s)) / r` exactly as the
/// production solve writes it (`s = gam2 = 1/(radv_i² + radv_j²)`).
///
/// At small distances the even series gives the finite value and curvature,
/// including when differentiated through a Jet.
pub(crate) fn screened_coulomb_value<T: Scalar>(r: T, gam2: T) -> T
where
    f64: LhsOps<T>,
{
    let x = r * r * gam2;
    if x.value() < GAUSSIAN_ERF_SERIES_LIMIT {
        let series = GAUSSIAN_ERF_SERIES
            .iter()
            .rev()
            .fold(T::from_f64(0.0), |sum, &coefficient| sum * x + coefficient);
        return EEQBC_TWO_OVER_SQRT_PI * gam2.sqrt() * series;
    }
    x.sqrt().erf() / r
}

// --- Analytic sub-derivatives for the EEQ-BC charge Hessian (Tier 0.6) --------
// `erf_count` and `cpair` depend on the interatomic distance `r` ONLY (their
// other arguments — `rc`, `rvdw`, `cap_i`, `cap_j` — are geometry-independent),
// so a single `d/dr`/`d²/dr²` fully captures their geometry response; the atomic
// chain rule (`r_a`, `r_ab`) is applied by the caller. All are additive helpers
// for the analytic implicit-differentiation of the EEQ-BC solve; they are not on
// the production charge/gradient path.

/// `2/√π` — the erf derivative prefactor (`erf'(x) = (2/√π) e^{−x²}`).
pub(crate) const EEQBC_TWO_OVER_SQRT_PI: f64 = std::f64::consts::FRAC_2_SQRT_PI;

/// `∂/∂r` of [`erf_count`] (`u = −cn_exp (r−rc)/rc^{norm_exp}`, `du/dr = −k`).
pub(crate) fn erf_count_deriv(r: f64, rc: f64) -> f64 {
    let k = EEQBC_CN_EXP / rc.powf(EEQBC_NORM_EXP);
    let u = -k * (r - rc);
    0.5 * EEQBC_TWO_OVER_SQRT_PI * (-u * u).exp() * (-k)
}

/// `∂²/∂r²` of [`erf_count`]: `½·(2/√π)·(−2 u k²) e^{−u²}`.
pub(crate) fn erf_count_deriv2(r: f64, rc: f64) -> f64 {
    let k = EEQBC_CN_EXP / rc.powf(EEQBC_NORM_EXP);
    let u = -k * (r - rc);
    0.5 * EEQBC_TWO_OVER_SQRT_PI * (-2.0 * u * k * k) * (-u * u).exp()
}

/// `∂/∂r` of [`cpair`] (`arg = −kbc (r−rvdw)/rvdw`, `darg/dr = −m`).
pub(crate) fn cpair_deriv(r: f64, rvdw: f64, cap_i: f64, cap_j: f64) -> f64 {
    let m = EEQBC_KBC / rvdw;
    let arg = -m * (r - rvdw);
    (cap_i * cap_j).sqrt() * 0.5 * EEQBC_TWO_OVER_SQRT_PI * (-arg * arg).exp() * (-m)
}

/// `∂²/∂r²` of [`cpair`]: `√(cap_i cap_j)·½·(2/√π)·(−2 arg m²) e^{−arg²}`.
pub(crate) fn cpair_deriv2(r: f64, rvdw: f64, cap_i: f64, cap_j: f64) -> f64 {
    let m = EEQBC_KBC / rvdw;
    let arg = -m * (r - rvdw);
    (cap_i * cap_j).sqrt()
        * 0.5
        * EEQBC_TWO_OVER_SQRT_PI
        * (-2.0 * arg * m * m)
        * (-arg * arg).exp()
}

/// Value and the five partial derivatives of the EEQ-BC screened Coulomb
/// kernel `g(r, s) = erf(r·√s) / r`, where `s = gam2 = 1/(radv_i²+radv_j²)`.
///
/// This kernel is the off-diagonal Coulomb entry `A[i][j] = g(r_ij, gam2_ij)`.
/// Both arguments are geometry-dependent (`r` through the interatomic distance,
/// `s` through the CN-scaled charge widths), so the analytic charge Hessian
/// needs the full `(r, s)` chain: `g_r`, `g_rr` (radial), `g_s`, `g_ss`
/// (width), and the mixed `g_rs`. The atomic chain rule (`r_a`, `r_ab`,
/// `s_a`, `s_ab`) is applied by the caller.
#[derive(Clone, Copy, Debug)]
pub(crate) struct ScreenedCoulomb {
    pub g: f64,
    pub g_r: f64,
    pub g_rr: f64,
    pub g_s: f64,
    pub g_rs: f64,
    pub g_ss: f64,
}

/// Evaluate [`ScreenedCoulomb`] at a strictly positive distance `r` and width
/// `s`. The even power series in s r² preserves the radial curvature at coalescence.
pub(crate) fn screened_coulomb_derivatives(r: f64, s: f64) -> ScreenedCoulomb {
    let e2 = EEQBC_TWO_OVER_SQRT_PI;
    let sqrt_s = s.sqrt();
    let w = r * sqrt_s;
    let x = w * w;
    let exp_term = (-r * r * s).exp();
    let (g, g_r, g_rr) = if x < GAUSSIAN_ERF_SERIES_LIMIT {
        // erf(w)/w = 2/sqrt(pi) * sum (-w²)^k/(k! (2k+1)).
        // Accumulate the series and its two x derivatives by Horner's rule.
        let (mut f, mut df, mut ddf) = (0.0, 0.0, 0.0);
        for &coefficient in GAUSSIAN_ERF_SERIES.iter().rev() {
            ddf = ddf * x + 2.0 * df;
            df = df * x + f;
            f = f * x + coefficient;
        }
        let scale = e2 * sqrt_s;
        (
            scale * f,
            2.0 * scale * s * r * df,
            2.0 * scale * s * (df + 2.0 * x * ddf),
        )
    } else {
        let erf_w = erf(w);
        let inv_r = r.recip();
        let inv_r2 = inv_r * inv_r;
        let inv_r3 = inv_r2 * inv_r;
        (
            erf_w * inv_r,
            e2 * sqrt_s * exp_term * inv_r - erf_w * inv_r2,
            e2 * sqrt_s * exp_term * (-2.0 * s - 2.0 * inv_r2) + 2.0 * erf_w * inv_r3,
        )
    };
    let g_s = e2 * exp_term / (2.0 * sqrt_s);
    let g_rs = -e2 * r * sqrt_s * exp_term;
    let g_ss = -(e2 / 2.0) * exp_term * (r * r / sqrt_s + 1.0 / (2.0 * s * sqrt_s));

    ScreenedCoulomb {
        g,
        g_r,
        g_rr,
        g_s,
        g_rs,
        g_ss,
    }
}

/// MOLECULAR EEQ-BC coordination number and EN-weighted local charge
/// (`qloc`, uniform `q/nat` offset included), generic over [`Scalar`]
/// (the generic EEQ-BC value path).
///
/// Extracted VERBATIM from [`eeqbc2025_solve`]: the same triangular `j < i`
/// walk, the same `r < 1e-12` skip, the same directed `±(en_j − en_i)`
/// accumulation order. `positions` is a separate argument (not
/// `input.positions`) precisely so a Jet-seeded geometry can be fed through
/// the same body; every per-atom parameter stays `f64`.
///
/// Kink audit (design §1.2): the `r < 1e-12` coincident-atom guard branches on
/// `T::value()` — the same boolean as the `f64` path — and skips the pair
/// entirely, i.e. contributes zero to every derivative order. That is the
/// existing piecewise definition the finite-difference gates already see.
pub fn eeqbc_cn_qloc<T: Scalar>(input: &Eeqbc2025Input, positions: &[[T; 3]]) -> (Vec<T>, Vec<T>)
where
    f64: LhsOps<T>,
{
    let nat = input.numbers.len();
    // Coordination number (erf counting, directed +1) and EN-weighted local
    // charge (erf_en counting, directed -1, pair weight en_j - en_i).
    let en: Vec<f64> = input
        .numbers
        .iter()
        .map(|z| eeqbc_en_normalized(*z))
        .collect();
    let mut cn = vec![T::from_f64(0.0); nat];
    let mut qloc = vec![T::from_f64(0.0); nat];
    for i in 0..nat {
        for j in 0..i {
            let r = distance(positions, i, j);
            if r.value() < 1.0e-12 {
                continue;
            }
            let rc = eeqbc_rcov_sum(&input.rcov, i, j);
            let count = erf_count(r, rc);
            cn[i] += count;
            cn[j] += count;
            let den = eeqbc_en_difference(&en, j, i);
            qloc[i] += den * count;
            qloc[j] -= den * count;
        }
    }
    let charge_per_atom = eeqbc_charge_per_atom(input.total_charge, nat);
    for value in qloc.iter_mut() {
        *value += charge_per_atom;
    }
    (cn, qloc)
}

/// The augmented `(nat + 1)²` capacitance matrix `C` of the EEQ-BC system: the
/// bond-capacitance graph Laplacian with `C[nat][nat] = 1` (the right-hand
/// side is `C·x̃`, so `∂b/∂χ = −C`). [`assemble_eeqbc_system`] builds its `C`
/// here; the NN-xTB path Hessian differentiates it along the nuclei.
pub(crate) fn eeqbc_capacitance<T: Scalar>(
    input: &Eeqbc2025Input,
    positions: &[[T; 3]],
) -> Vec<Vec<T>>
where
    f64: LhsOps<T>,
{
    let nat = input.numbers.len();
    let zero = T::from_f64(0.0);
    let ndim = nat + 1;
    let mut cmat = vec![vec![zero; ndim]; ndim];
    for i in 0..nat {
        for j in 0..i {
            let r = distance(positions, i, j);
            if r.value() < 1.0e-12 {
                continue;
            }
            let rvdw = eeqbc_pair_rvdw(input, i, j);
            let c = cpair(r, rvdw, input.cap[i], input.cap[j]);
            cmat[j][i] = -c;
            cmat[i][j] = -c;
            cmat[i][i] += c;
            cmat[j][j] += c;
        }
    }
    cmat[nat][nat] = T::from_f64(1.0);
    cmat
}

fn eeqbc_rhs_precursor<T: Scalar>(input: &Eeqbc2025Input, cn: &[T], qloc: &[T]) -> Vec<T>
where
    f64: LhsOps<T>,
{
    let reference = input.chi.first().copied().unwrap_or(0.0);
    let mut precursor: Vec<T> = (0..input.numbers.len())
        .map(|i| {
            let centered_chi = std::ops::Sub::<f64>::sub(reference, input.chi[i]);
            T::from_f64(centered_chi) + input.kcnchi[i] * cn[i] + input.kqchi[i] * qloc[i]
        })
        .collect();
    precursor.push(T::from_f64(input.total_charge));
    precursor
}

/// Apply the atomic graph Laplacian through pair differences to preserve its
/// constant null direction. The augmented constraint carries the final entry.
fn apply_capacitance<T: Scalar>(capacitance: &[Vec<T>], precursor: &[T]) -> Vec<T>
where
    f64: LhsOps<T>,
{
    let (constraint, atoms) = precursor.split_last().expect("augmented charge constraint");
    let mut rhs: Vec<T> = atoms
        .iter()
        .enumerate()
        .map(|(i, &center)| {
            let mut sum = T::from_f64(0.0);
            for (j, &other) in atoms.iter().enumerate() {
                if j != i {
                    sum += capacitance[i][j] * (other - center);
                }
            }
            sum
        })
        .collect();
    rhs.push(*constraint);
    rhs
}

/// MOLECULAR EEQ-BC augmented KKT system `(A, x)` of dimension `nat + 1`,
/// generic over [`Scalar`] (the generic EEQ-BC value path, design §1.3 (the generic EEQ-BC value path)).
///
/// Assembles, in the EXACT loop and accumulation order of [`eeqbc2025_solve`]:
/// the CN-scaled charge widths `radv`, the bond-capacitance graph Laplacian
/// `C` (augmented with `C[nat][nat] = 1`), the capacitance-screened Coulomb
/// matrix `A` (off-diagonal `g(r, γ²)·C[j][i]`, diagonal
/// `(η_i + √(2/π)/radv_i)·C[i][i] + 1`, charge-conservation row/column of ones
/// and a zero corner). The right-hand side applies the capacitance to the
/// electronegativities relative to the first atom and the local corrections.
/// The dimension `nat + 1` carries the total charge.
///
/// `cn` and `qloc` come from [`eeqbc_cn_qloc`] on the same `positions`. A
/// `Jet` instantiation returns the Taylor coefficients of `A(t)` and `x(t)` that
/// [`crate::jet::linear::JetLinearSolve`] consumes.
pub fn assemble_eeqbc_system<T: Scalar>(
    input: &Eeqbc2025Input,
    positions: &[[T; 3]],
    cn: &[T],
    qloc: &[T],
) -> (Vec<Vec<T>>, Vec<T>)
where
    f64: LhsOps<T>,
{
    let nat = input.numbers.len();
    let zero = T::from_f64(0.0);

    // Effective charge widths.
    let radv: Vec<T> = (0..nat)
        .map(|i| {
            let norm_cn = eeqbc_radv_norm_cn(input.avg_cn[i]);
            input.rad[i] * (1.0 - EEQBC_KCNRAD * cn[i] * norm_cn)
        })
        .collect();

    // Capacitance (constraint) matrix as a graph Laplacian, augmented to nat+1.
    let ndim = nat + 1;
    let cmat = eeqbc_capacitance(input, positions);

    // Coulomb matrix: off-diagonal screened Coulomb modulated by the
    // capacitance, diagonal effective hardness times capacitance plus one.
    let mut amat = vec![vec![zero; ndim]; ndim];
    for i in 0..nat {
        for j in 0..i {
            let r = distance(positions, i, j);
            if r.value() < 1.0e-12 {
                continue;
            }
            let gam2 = 1.0 / (radv[i] * radv[i] + radv[j] * radv[j]);
            let tmp = screened_coulomb_value(r, gam2) * cmat[j][i];
            amat[j][i] = tmp;
            amat[i][j] = tmp;
        }
        let diag = input.eta[i] + SQRT_2_OVER_PI / radv[i];
        amat[i][i] += diag * cmat[i][i] + 1.0;
    }
    for k in 0..ndim {
        amat[nat][k] = T::from_f64(1.0);
        amat[k][nat] = T::from_f64(1.0);
    }
    amat[nat][nat] = zero;

    // Right-hand side: xvec = C * xtmp.
    let xtmp = eeqbc_rhs_precursor(input, cn, qloc);
    let xvec = apply_capacitance(&cmat, &xtmp);
    (amat, xvec)
}

/// Solve the EEQ-BC 2025 charge model. Returns the atomic charges and the
/// coordination-number / local-charge intermediates.
pub fn eeqbc2025_solve(input: &Eeqbc2025Input) -> Result<Eeqbc2025Solution> {
    let nat = input.numbers.len();
    if input.positions.len() != nat
        || input.chi.len() != nat
        || input.eta.len() != nat
        || input.rad.len() != nat
        || input.kcnchi.len() != nat
        || input.kqchi.len() != nat
        || input.cap.len() != nat
        || input.rvdw_scale.len() != nat
        || input.rcov.len() != nat
        || input.avg_cn.len() != nat
    {
        return Err(GxtbError::DimensionMismatch {
            context: "EEQ-BC 2025 input".to_string(),
            expected: format!("{nat} per-atom parameter entries"),
            actual: "mismatched parameter array length".to_string(),
        });
    }
    if nat == 0 {
        return Ok(Eeqbc2025Solution {
            charges: Vec::new(),
            cn: Vec::new(),
            qloc: Vec::new(),
            lagrange_multiplier: 0.0,
        });
    }

    // Periodic dispatch: Γ-folded real-space image sums (THEORY.md §5) —
    // every EEQ-BC kernel is capacitance-screened and short-ranged.
    if input.cell.is_some() {
        return eeqbc2025_solve_periodic(input);
    }

    // the generic EEQ-BC value path: the descriptor and matrix assembly is the `Scalar`-generic
    // [`eeqbc_cn_qloc`] / [`assemble_eeqbc_system`]; the production path is
    // their `f64` instantiation followed by the untouched `solve_dense`.
    let (cn, qloc) = eeqbc_cn_qloc::<f64>(input, &input.positions);
    let (amat, xvec) = assemble_eeqbc_system::<f64>(input, &input.positions, &cn, &qloc);

    let solution = solve_dense(amat, xvec).ok_or_else(|| {
        GxtbError::InvalidInput("EEQ-BC 2025 linear system is singular".to_string())
    })?;

    Ok(Eeqbc2025Solution {
        charges: solution[..nat].to_vec(),
        cn,
        qloc,
        lagrange_multiplier: solution[nat],
    })
}

/// Real-space cutoff (bohr) for the periodic EEQ-BC image sums. Every kernel
/// (erf CN count, bond capacitance, capacitance-screened Coulomb) is switched
/// off around the covalent/vdW radii — 40 bohr is far past every switch.
pub(crate) const EEQBC_PERIODIC_CUTOFF: f64 = 40.0;

/// Γ-folded periodic EEQ-BC solve (periodic/THEORY.md §5). The infinite
/// bond-capacitance network is folded onto the cell atoms:
///
/// - CN / qloc: plain image sums (self-image EN differences vanish).
/// - Capacitance Laplacian `C_fold`: per image bond `{i@0, j@T}` (i≠j) the
///   molecular stencil; SELF-bonds `{i@0, i@T}` cancel exactly in the folded
///   Laplacian (both incidences and both couplings land on `C[i][i]`).
/// - Coulomb matrix: off-diagonal `Σ_T g(|r+T|)·(−cpair_T)`; the diagonal
///   keeps the molecular `η_i + √(2/π)/radv_i` times the FULL incidence
///   `C_full[i]` (self-bonds included — the infinite-crystal diagonal) plus
///   the folded self-bond Coulomb `Σ_{T≠0} g(|T|)·(−cpair(|T|))`.
///
/// No oracle exists for periodic g-xTB; this folding is validated by the
/// supercell-invariance and molecular-limit gates.
///
/// the single-convention ownership work: the assembly lives in [`fold_periodic_eeqbc`], the SINGLE owner of the
/// folding convention shared with both implicit-differentiation builders.
fn eeqbc2025_solve_periodic(input: &Eeqbc2025Input) -> Result<Eeqbc2025Solution> {
    let fold = fold_periodic_eeqbc(input)?;
    Ok(Eeqbc2025Solution {
        charges: fold.charges,
        cn: fold.cn,
        qloc: fold.qloc,
        lagrange_multiplier: fold.lagrange_multiplier,
    })
}

/// The Γ-folded periodic EEQ-BC system, assembled and solved ONCE. Before the single-convention ownership work
/// the production solve, the Cartesian `dq/dR` builder, and the strain `dq/dε`
/// builder each carried their own copy of this assembly (documented as
/// "mirrors the solve EXACTLY") — the highest-risk periodic value-convention
/// drift surface in the codebase. Now all three consume this one struct: the
/// image set, the home-skip rules, the cutoff window, the folded Laplacian /
/// full incidence / augmented Coulomb matrices, the RHS precursor, and the
/// converged charges have exactly one owner.
pub(crate) struct PeriodicEeqbcFold {
    pub(crate) images: Vec<crate::periodic::neighbors::LatticeImage>,
    en: Vec<f64>,
    cn: Vec<f64>,
    qloc: Vec<f64>,
    /// Effective charge widths in the SOLVE's numeric form
    /// `rad·(1 − k·CN·norm)`. (The derivative builders historically used the
    /// algebraically equal `rad − (rad·k·norm)·CN`, which differs by ~1 ulp;
    /// since the single-convention ownership work they consume this one, so value and derivative kernels share
    /// the same floats.)
    pub(crate) radv: Vec<f64>,
    /// Folded capacitance Laplacian, augmented (`ndim = nat + 1`).
    pub(crate) cmat: Vec<Vec<f64>>,
    /// FULL bond incidence per atom (self-bonds included) — the Coulomb
    /// diagonal weight.
    pub(crate) full_incidence: Vec<f64>,
    /// Final augmented Coulomb matrix (diagonal + constraint rows applied).
    pub(crate) amat: Vec<Vec<f64>>,
    /// RHS precursor `xtmp` (`xvec = C·xtmp` is transient to the solve).
    xtmp: Vec<f64>,
    charges: Vec<f64>,
    lagrange_multiplier: f64,
}

/// Folding-convention walker (ordered pairs): every `(i, j, T)` with the HOME
/// self-pair skipped and `r ∈ (1e-12, cutoff]`, in the exact historical
/// iteration order (image outer, `i`, `j` inner). Values accumulate to `i`.
/// Used by the CN/qloc value sums and both derivative builders' CN legs —
/// consumers that skip a derivative-null subclass (e.g. all self-pairs for
/// Cartesian derivatives) do so explicitly inside their closure.
#[inline]
fn for_each_ordered_image_pair<T: Scalar, F: FnMut(usize, usize, [T; 3], T)>(
    positions: &[[T; 3]],
    images: &[crate::periodic::neighbors::LatticeImage],
    translations: &[[T; 3]],
    mut f: F,
) where
    f64: LhsOps<T>,
{
    let nat = positions.len();
    for (index, image) in images.iter().enumerate() {
        let t = translations[index];
        for i in 0..nat {
            for j in 0..nat {
                if image.is_home() && i == j {
                    continue;
                }
                let s = [
                    positions[i][0] - positions[j][0] + t[0],
                    positions[i][1] - positions[j][1] + t[1],
                    positions[i][2] - positions[j][2] + t[2],
                ];
                let r = (s[0] * s[0] + s[1] * s[1] + s[2] * s[2]).sqrt();
                if !(1.0e-12..=EEQBC_PERIODIC_CUTOFF).contains(&r.value()) {
                    continue;
                }
                f(i, j, s, r);
            }
        }
    }
}

/// Folding-convention walker (one triangular pair's images): every image of
/// the pair `(i, j)` with the home SAME-ATOM image skipped and
/// `r ∈ (1e-12, cutoff]`. Non-home same-atom images ARE visited (they fold
/// onto the Coulomb diagonal / full incidence; the strain builder needs their
/// `|T|` response). Shared by the capacitance/Coulomb assembly and both
/// derivative builders' pair legs.
#[inline]
fn for_each_pair_image<T: Scalar, F: FnMut([T; 3], T)>(
    positions: &[[T; 3]],
    images: &[crate::periodic::neighbors::LatticeImage],
    translations: &[[T; 3]],
    i: usize,
    j: usize,
    mut f: F,
) where
    f64: LhsOps<T>,
{
    let same_atom = i == j;
    for (index, image) in images.iter().enumerate() {
        if same_atom && image.is_home() {
            continue;
        }
        let t = translations[index];
        let s = [
            positions[i][0] - positions[j][0] + t[0],
            positions[i][1] - positions[j][1] + t[1],
            positions[i][2] - positions[j][2] + t[2],
        ];
        let r = (s[0] * s[0] + s[1] * s[1] + s[2] * s[2]).sqrt();
        if !(1.0e-12..=EEQBC_PERIODIC_CUTOFF).contains(&r.value()) {
            continue;
        }
        f(s, r);
    }
}

/// The lattice-image set of the Γ-folded periodic EEQ-BC solve — the single
/// owner of the image-set convention (cutoff + pair margin), so a Jet-seeded
/// assembly runs over exactly the images the production fold uses.
///
/// # Errors
/// The input must carry a cell, and the translation enumeration must succeed.
pub fn eeqbc_periodic_images(
    input: &Eeqbc2025Input,
) -> Result<Vec<crate::periodic::neighbors::LatticeImage>> {
    let cell = input
        .cell
        .as_ref()
        .ok_or_else(|| GxtbError::InvalidInput("periodic EEQ-BC needs a cell".to_string()))?;
    crate::periodic::lattice_translations_within(
        cell,
        EEQBC_PERIODIC_CUTOFF,
        crate::periodic::neighbors::pair_margin_positions(cell, &input.positions),
    )
}

/// PERIODIC EEQ-BC coordination number and EN-weighted local charge, generic
/// over [`Scalar`] (the generic EEQ-BC value path) — the image-summed sibling of
/// [`eeqbc_cn_qloc`], extracted VERBATIM from `fold_periodic_eeqbc`.
///
/// Ordered image-pair walk (values accumulate to `i`); the self-image EN
/// difference is zero, self-image counts still contribute to CN.
pub fn periodic_eeqbc_cn_qloc<T: Scalar>(
    input: &Eeqbc2025Input,
    positions: &[[T; 3]],
    images: &[crate::periodic::neighbors::LatticeImage],
    translations: &[[T; 3]],
) -> (Vec<T>, Vec<T>)
where
    f64: LhsOps<T>,
{
    let nat = input.numbers.len();
    let en: Vec<f64> = input
        .numbers
        .iter()
        .map(|z| eeqbc_en_normalized(*z))
        .collect();
    let mut cn = vec![T::from_f64(0.0); nat];
    let mut qloc = vec![T::from_f64(0.0); nat];
    for_each_ordered_image_pair(positions, images, translations, |i, j, _s, r| {
        let rc = eeqbc_rcov_sum(&input.rcov, i, j);
        let count = erf_count(r, rc);
        cn[i] += count;
        qloc[i] += eeqbc_en_difference(&en, j, i) * count;
    });
    let charge_per_atom = eeqbc_charge_per_atom(input.total_charge, nat);
    for value in qloc.iter_mut() {
        *value += charge_per_atom;
    }
    (cn, qloc)
}

/// Every matrix the Γ-folded periodic EEQ-BC assembly produces, generic over
/// the scalar type (the generic EEQ-BC value path). [`fold_periodic_eeqbc`] keeps them all;
/// [`assemble_periodic_eeqbc_system`] exposes just the `(A, x)` pair the
/// Jet solve needs.
pub(crate) struct PeriodicEeqbcMatrices<T> {
    pub(crate) radv: Vec<T>,
    pub(crate) cmat: Vec<Vec<T>>,
    pub(crate) full_incidence: Vec<T>,
    pub(crate) amat: Vec<Vec<T>>,
    pub(crate) xtmp: Vec<T>,
    pub(crate) xvec: Vec<T>,
}

/// The Γ-folded periodic EEQ-BC assembly, generic over [`Scalar`] (the generic EEQ-BC value path).
///
/// Extracted VERBATIM from [`fold_periodic_eeqbc`], which stays the SINGLE
/// owner of the folding convention (it is the only caller that also owns the
/// image set and the solve). The fold rules are unchanged: self-bonds cancel
/// in the Laplacian, the full incidence keeps them for the Coulomb diagonal,
/// and the self-image Coulomb folds onto that diagonal.
fn fold_periodic_eeqbc_matrices<T: Scalar>(
    input: &Eeqbc2025Input,
    positions: &[[T; 3]],
    images: &[crate::periodic::neighbors::LatticeImage],
    translations: &[[T; 3]],
    cn: &[T],
    qloc: &[T],
) -> PeriodicEeqbcMatrices<T>
where
    f64: LhsOps<T>,
{
    let nat = input.numbers.len();
    let zero = T::from_f64(0.0);

    let radv: Vec<T> = (0..nat)
        .map(|i| {
            let norm_cn = eeqbc_radv_norm_cn(input.avg_cn[i]);
            input.rad[i] * (1.0 - EEQBC_KCNRAD * cn[i] * norm_cn)
        })
        .collect();

    // Folded capacitance Laplacian (self-bonds cancel) + full incidence
    // (self-bonds included, for the Coulomb diagonal) + Coulomb matrix.
    let ndim = nat + 1;
    let mut cmat = vec![vec![zero; ndim]; ndim];
    let mut full_incidence = vec![zero; nat];
    let mut amat = vec![vec![zero; ndim]; ndim];
    for i in 0..nat {
        for j in 0..=i {
            let same_atom = i == j;
            let rvdw = eeqbc_pair_rvdw(input, i, j);
            let gam2 = 1.0 / (radv[i] * radv[i] + radv[j] * radv[j]);
            let mut coulomb = zero;
            for_each_pair_image(positions, images, translations, i, j, |_s, r| {
                let c = cpair(r, rvdw, input.cap[i], input.cap[j]);
                if same_atom {
                    // Folded Laplacian: cancels. Full incidence: one bond
                    // end per image bond. Coulomb: folds onto the diagonal.
                    full_incidence[i] += c;
                    coulomb += screened_coulomb_value(r, gam2) * (-c);
                } else {
                    cmat[j][i] -= c;
                    cmat[i][j] -= c;
                    cmat[i][i] += c;
                    cmat[j][j] += c;
                    full_incidence[i] += c;
                    full_incidence[j] += c;
                    coulomb += screened_coulomb_value(r, gam2) * (-c);
                }
            });
            if same_atom {
                amat[i][i] += coulomb;
            } else {
                amat[j][i] += coulomb;
                amat[i][j] += coulomb;
            }
        }
    }
    cmat[nat][nat] = T::from_f64(1.0);
    for i in 0..nat {
        let diag = input.eta[i] + SQRT_2_OVER_PI / radv[i];
        amat[i][i] += diag * full_incidence[i] + 1.0;
    }
    for k in 0..ndim {
        amat[nat][k] = T::from_f64(1.0);
        amat[k][nat] = T::from_f64(1.0);
    }
    amat[nat][nat] = zero;

    let xtmp = eeqbc_rhs_precursor(input, cn, qloc);
    let xvec = apply_capacitance(&cmat, &xtmp);

    PeriodicEeqbcMatrices {
        radv,
        cmat,
        full_incidence,
        amat,
        xtmp,
        xvec,
    }
}

/// The Γ-folded periodic EEQ-BC augmented KKT system `(A, x)` of dimension
/// `nat + 1`, generic over [`Scalar`] (the generic EEQ-BC value path) — the periodic sibling of
/// [`assemble_eeqbc_system`].
///
/// `images` come from [`eeqbc_periodic_images`] and fix the SET (the design notes
/// §1.4(e): decided on the base geometry, the screens read `r.value()`);
/// `translations[k]` is that image's translation `T_k = n_k·A(t)` in the
/// SAME scalar as `positions`, so a Cartesian seed passes the `f64`
/// translations of [`eeqbc_image_translations`] (the generic EEQ-BC value path) and a STRAIN seed
/// passes Jets, which is what makes `d²q_EEQ/dε²` reachable at all (the periodic and strain Jet seeds;
/// before it the translations were `f64` constants and a strain seed's
/// EEQ-BC leg was exact to order 0 in the lattice).
/// `cn`/`qloc` come from [`periodic_eeqbc_cn_qloc`] on the same `positions`
/// and `translations`.
pub fn assemble_periodic_eeqbc_system<T: Scalar>(
    input: &Eeqbc2025Input,
    positions: &[[T; 3]],
    images: &[crate::periodic::neighbors::LatticeImage],
    translations: &[[T; 3]],
    cn: &[T],
    qloc: &[T],
) -> (Vec<Vec<T>>, Vec<T>)
where
    f64: LhsOps<T>,
{
    let matrices = fold_periodic_eeqbc_matrices(input, positions, images, translations, cn, qloc);
    (matrices.amat, matrices.xvec)
}

/// The `f64` translations of an image set, in image order — what a `T = f64`
/// (or Cartesian-seeded) periodic EEQ-BC assembly passes where a strain-seeded
/// one passes Jet-valued `n·A(ε)`.
pub fn eeqbc_image_translations(
    images: &[crate::periodic::neighbors::LatticeImage],
) -> Vec<[f64; 3]> {
    images.iter().map(|image| image.translation).collect()
}

pub(crate) fn fold_periodic_eeqbc(input: &Eeqbc2025Input) -> Result<PeriodicEeqbcFold> {
    let nat = input.numbers.len();
    let images = eeqbc_periodic_images(input)?;

    let en: Vec<f64> = input
        .numbers
        .iter()
        .map(|z| eeqbc_en_normalized(*z))
        .collect();

    let translations = eeqbc_image_translations(&images);
    let (cn, qloc) = periodic_eeqbc_cn_qloc::<f64>(input, &input.positions, &images, &translations);
    let matrices = fold_periodic_eeqbc_matrices::<f64>(
        input,
        &input.positions,
        &images,
        &translations,
        &cn,
        &qloc,
    );
    let PeriodicEeqbcMatrices {
        radv,
        cmat,
        full_incidence,
        amat,
        xtmp,
        xvec,
    } = matrices;

    let solution = solve_dense(amat.clone(), xvec).ok_or_else(|| {
        GxtbError::InvalidInput("periodic EEQ-BC 2025 linear system is singular".to_string())
    })?;

    Ok(PeriodicEeqbcFold {
        images,
        en,
        cn,
        qloc,
        radv,
        cmat,
        full_incidence,
        amat,
        xtmp,
        charges: solution[..nat].to_vec(),
        lagrange_multiplier: solution[nat],
    })
}

/// `∂q_i/∂χ_B` of the EEQ-BC basis charges for every atom `B`
/// (design §1.3 (the parameter-direction Jet seed) step 3, the `eeqbc_chi` parameter direction).
///
/// The augmented system `A(R, CN, q_loc) q̃ = C·x(χ)` has a right-hand side
/// that is affine in the electronegativities. The matrix is independent of
/// χ, so `∂q̃/∂χ_B = A⁻¹ (−C e_B)`. Factor `A` once and use one triangular
/// solve for each atom.
///
/// Returns `table[B][i]` (the derivative of atom `i`'s charge with respect to
/// atom `B`'s electronegativity), `nat × nat`.
///
/// # Errors
/// A periodic input (the periodic EEQ-BC solve folds its own image sum;
/// its χ derivative is not built here — typed, never a zero), a singular
/// system, or an inconsistent input.
pub(crate) fn eeqbc2025_chi_derivatives(input: &Eeqbc2025Input) -> Result<Vec<Vec<f64>>> {
    if input.cell.is_some() {
        return Err(GxtbError::NotImplemented {
            feature: "the EEQ-BC electronegativity derivative ∂q/∂χ on a periodic cell (the \
                      folded image system of the periodic solve is not differentiated here)"
                .to_string(),
            stage: "the parameter-direction Jet seed (design §1.3)".to_string(),
        });
    }
    let nat = input.numbers.len();
    let (cn, qloc) = eeqbc_cn_qloc::<f64>(input, &input.positions);
    let (amat, _) = assemble_eeqbc_system::<f64>(input, &input.positions, &cn, &qloc);
    let capacitance = eeqbc_capacitance(input, &input.positions);
    let (lu, pivots) = lu_factor(amat).ok_or_else(|| {
        GxtbError::InvalidInput(
            "EEQ-BC χ derivative: the augmented capacitance system is singular".to_string(),
        )
    })?;
    let mut table = Vec::with_capacity(nat);
    for atom in 0..nat {
        let rhs: Vec<f64> = capacitance.iter().map(|row| -row[atom]).collect();
        let solution = lu_solve(&lu, &pivots, &rhs);
        table.push(solution[..nat].to_vec());
    }
    Ok(table)
}

/// `Σ_i λ_i ∂q_i/∂χ_B` for every atom `B`: the EEQ-BC electronegativity
/// derivative CONTRACTED with a charge adjoint `λ` (design §12 (NN-xTB performance), the
/// `eeqbc_chi` slope of an NN-xTB run), in ONE solve instead of the `nat`
/// solves of [`eeqbc2025_chi_derivatives`].
///
/// The augmented system `A q̃ = C·x(χ)` has `A` symmetric (the bordered
/// capacitance-Coulomb matrix and its unit constraint row/column) and
/// independent of χ, and `x_i = −χ_i + …` affine in it, so
///
/// ```text
///   Σ_i λ_i ∂q_i/∂χ_B = yᵀ ∂(C x)/∂χ_B = −(C y)_B,     A y = [λ; 0].
/// ```
///
/// Apply the atomic capacitance directly to the adjoint, preserving its
/// constant null direction.
///
/// # Errors
/// A periodic input (typed, as [`eeqbc2025_chi_derivatives`]); `lambda` not
/// `nat` long; a singular system.
pub(crate) fn eeqbc2025_chi_adjoint(input: &Eeqbc2025Input, lambda: &[f64]) -> Result<Vec<f64>> {
    if input.cell.is_some() {
        return Err(GxtbError::NotImplemented {
            feature: "the EEQ-BC electronegativity adjoint on a periodic cell (the folded image \
                      system of the periodic solve is not differentiated here)"
                .to_string(),
            stage: "the parameter-direction Jet seed (design §1.3)".to_string(),
        });
    }
    let nat = input.numbers.len();
    if lambda.len() != nat {
        return Err(GxtbError::DimensionMismatch {
            context: "EEQ-BC χ adjoint".to_string(),
            expected: format!("{nat} charge adjoints"),
            actual: format!("{} charge adjoints", lambda.len()),
        });
    }
    let (cn, qloc) = eeqbc_cn_qloc::<f64>(input, &input.positions);
    let (amat, _) = assemble_eeqbc_system::<f64>(input, &input.positions, &cn, &qloc);
    let capacitance = eeqbc_capacitance(input, &input.positions);
    let mut rhs = lambda.to_vec();
    rhs.push(0.0);
    let y = solve_dense(amat, rhs).ok_or_else(|| {
        GxtbError::InvalidInput(
            "EEQ-BC χ adjoint: the augmented capacitance system is singular".to_string(),
        )
    })?;
    let mut contraction = apply_capacitance(&capacitance, &y);
    contraction.pop();
    contraction.iter_mut().for_each(|value| *value = -*value);
    Ok(contraction)
}

/// Gaussian elimination with partial pivoting for the dense augmented system.
pub(crate) fn solve_dense(mut a: Vec<Vec<f64>>, mut b: Vec<f64>) -> Option<Vec<f64>> {
    let n = b.len();
    for col in 0..n {
        let mut pivot = col;
        let mut pivot_abs = a[col][col].abs();
        for row in (col + 1)..n {
            let value = a[row][col].abs();
            if value > pivot_abs {
                pivot = row;
                pivot_abs = value;
            }
        }
        if pivot_abs < 1.0e-300 {
            return None;
        }
        if pivot != col {
            a.swap(pivot, col);
            b.swap(pivot, col);
        }
        for row in 0..n {
            if row == col {
                continue;
            }
            let factor = a[row][col] / a[col][col];
            if factor == 0.0 {
                continue;
            }
            for k in col..n {
                a[row][k] -= factor * a[col][k];
            }
            b[row] -= factor * b[col];
        }
    }
    Some((0..n).map(|i| b[i] / a[i][i]).collect())
}

// --- Reusable LU factorization for the analytic EEQ-BC charge Hessian ---------
// The augmented EEQ-BC matrix is symmetric but INDEFINITE (KKT saddle structure
// from the charge-conservation Lagrange row/col), so a partial-pivot LU is the
// correct dense factorization (NOT Cholesky). Factoring ONCE and back-solving
// for every DOF derivative is the whole point of the implicit-differentiation
// approach — `solve_dense` above re-eliminates on every call and is only used on
// the (single) production charge solve.

/// Partial-pivot LU factorization storing the unit-lower multipliers below the
/// diagonal and `U` on/above it, plus the row permutation `piv` (`piv[i]` is the
/// original row now sitting at position `i`). Returns `None` if singular.
pub(crate) fn lu_factor(mut a: Vec<Vec<f64>>) -> Option<(Vec<Vec<f64>>, Vec<usize>)> {
    let n = a.len();
    let mut piv: Vec<usize> = (0..n).collect();
    for col in 0..n {
        let mut pivot = col;
        let mut pivot_abs = a[col][col].abs();
        for row in (col + 1)..n {
            let value = a[row][col].abs();
            if value > pivot_abs {
                pivot = row;
                pivot_abs = value;
            }
        }
        if pivot_abs < 1.0e-300 {
            return None;
        }
        if pivot != col {
            a.swap(pivot, col);
            piv.swap(pivot, col);
        }
        let diag = a[col][col];
        for row in (col + 1)..n {
            let factor = a[row][col] / diag;
            a[row][col] = factor;
            for k in (col + 1)..n {
                a[row][k] -= factor * a[col][k];
            }
        }
    }
    Some((a, piv))
}

/// Back-solve `A x = b` from a [`lu_factor`] result (applies the row permutation
/// to `b`, then unit-lower forward and upper backward substitution).
pub(crate) fn lu_solve(lu: &[Vec<f64>], piv: &[usize], b: &[f64]) -> Vec<f64> {
    let n = b.len();
    let mut x: Vec<f64> = (0..n).map(|i| b[piv[i]]).collect();
    for i in 0..n {
        for j in 0..i {
            x[i] -= lu[i][j] * x[j];
        }
    }
    for i in (0..n).rev() {
        for j in (i + 1)..n {
            x[i] -= lu[i][j] * x[j];
        }
        x[i] /= lu[i][i];
    }
    x
}

/// First geometry derivative of the interatomic distance `r_ij` w.r.t. Cartesian
/// DOF `a = 3*A + α`: `±û_α` on the two endpoints, `0` otherwise.
#[inline]
fn dist_first(a: usize, i: usize, j: usize, u: &[f64; 3]) -> f64 {
    let atom = a / 3;
    let comp = a % 3;
    if atom == i {
        u[comp]
    } else if atom == j {
        -u[comp]
    } else {
        0.0
    }
}

/// Second geometry derivative `∂²r_ij/∂R_a∂R_b = s_A s_B (δ_αβ − û_α û_β)/r`
/// (nonzero only when both DOFs sit on an endpoint of the pair).
#[inline]
fn dist_second(a: usize, b: usize, i: usize, j: usize, r: f64, u: &[f64; 3]) -> f64 {
    let (aa, ac) = (a / 3, a % 3);
    let (ba, bc) = (b / 3, b % 3);
    let sa = if aa == i {
        1.0
    } else if aa == j {
        -1.0
    } else {
        0.0
    };
    let sb = if ba == i {
        1.0
    } else if ba == j {
        -1.0
    } else {
        0.0
    };
    if sa == 0.0 || sb == 0.0 {
        return 0.0;
    }
    let delta = if ac == bc { 1.0 } else { 0.0 };
    sa * sb * (delta - u[ac] * u[bc]) / r
}

/// Unit bond vector `(R_i − R_j)/r` and distance `r` for a pair, or `None` if
/// the atoms coincide (matching the `eeqbc2025_solve` skip guard).
#[inline]
fn pair_unit_vector(positions: &[[f64; 3]], i: usize, j: usize) -> Option<(f64, [f64; 3])> {
    let d = [
        positions[i][0] - positions[j][0],
        positions[i][1] - positions[j][1],
        positions[i][2] - positions[j][2],
    ];
    let r = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
    if r < 1.0e-12 {
        return None;
    }
    Some((r, [d[0] / r, d[1] / r, d[2] / r]))
}

/// First and second geometry derivatives of the EEQ-BC 2025 atomic charges, by
/// EXACT implicit differentiation of the augmented linear solve `A(R) q = x(R)`.
///
/// Returns `(q_a, q_ab)` with `q_a[i][a] = ∂q_i/∂R_a` and
/// `q_ab[i][a][b] = ∂²q_i/∂R_a∂R_b`, `i` over the `nat` atoms and `a,b` over the
/// `3*nat` Cartesian DOFs (`a = 3*A + α`). All per-atom element parameters
/// (`chi/eta/rad/...`, `avg_cn`) are geometry-CONSTANT, so the only geometry
/// channels are interatomic distances and the EEQ-BC coordination number.
///
/// Additive analytic Hessian helper — NOT on the production charge/gradient
/// path. Storage of the first-derivative `A_a`/`C_a` matrices is `O(nat³)`;
/// the second derivatives are streamed per `(a,b)` (no `O(nat⁴)` tensor).
/// First geometry derivatives of the PERIODIC EEQ-BC charges (PBC Phase 7)
/// by exact implicit differentiation of the folded augmented solve — the
/// image-summed mirror of the molecular path, following
/// [`eeqbc2025_solve_periodic`]'s assembly EXACTLY (folded capacitance
/// Laplacian with canceling self-bonds, full incidence for the Coulomb
/// diagonal, self-image Coulomb fold). Self-image pair terms carry NO direct
/// position derivative (both copies move together) but DO respond through
/// the `radv(CN)` chain in the screened-Coulomb width `gam2`.
/// Returns `q_a[i][a] = ∂q_i/∂R_a`, `a = 3·atom + axis`.
fn eeqbc2025_charge_derivatives_analytic_periodic(input: &Eeqbc2025Input) -> Result<Vec<Vec<f64>>> {
    let nat = input.numbers.len();
    if nat == 0 {
        return Ok(Vec::new());
    }
    let ndof = 3 * nat;
    let first = periodic_eeqbc_first_order(input)?;
    let mut out = vec![vec![0.0; ndof]; nat];
    for (a, q_a) in first.q_a.iter().enumerate() {
        for (i, row) in out.iter_mut().enumerate() {
            row[a] = q_a[i];
        }
    }
    Ok(out)
}

/// Everything the periodic implicit-differentiation SECOND stage needs from
/// the FIRST stage (the periodic Γ Hessian `eeq_second` foundation): the shared fold, the CN/qloc
/// first derivatives, the per-DOF derivative matrices, and the solved
/// augmented first-order responses. Built once by
/// [`periodic_eeqbc_first_order`], consumed by the public Cartesian
/// first-derivative wrapper and by
/// [`eeqbc2025_charge_second_derivatives_analytic_periodic`].
struct PeriodicEeqbcFirstOrder {
    fold: PeriodicEeqbcFold,
    alpha: Vec<f64>,
    radv_a: Vec<Vec<f64>>,
    cmat_a: Vec<Vec<Vec<f64>>>,
    amat_a: Vec<Vec<Vec<f64>>>,
    full_incidence_a: Vec<Vec<f64>>,
    xtmp_a: Vec<Vec<f64>>,
    /// Augmented converged vector (charges + Lagrange multiplier).
    q_aug: Vec<f64>,
    /// Augmented first-order responses `q_a[a][0..=nat]` (Lagrange row kept).
    q_a: Vec<Vec<f64>>,
    lu: Vec<Vec<f64>>,
    piv: Vec<usize>,
}

fn periodic_eeqbc_first_order(input: &Eeqbc2025Input) -> Result<PeriodicEeqbcFirstOrder> {
    let nat = input.numbers.len();
    let ndof = 3 * nat;
    let ndim = nat + 1;

    // ONE shared assembly+solve (the single-convention ownership work): the base folded system (images, folded
    // Laplacian, full incidence, augmented Coulomb matrix, RHS precursor,
    // converged charges) comes from `fold_periodic_eeqbc` — no local rebuild.
    let fold = fold_periodic_eeqbc(input)?;
    let translations = eeqbc_image_translations(&fold.images);
    let en = &fold.en;
    let radv = &fold.radv;
    let alpha: Vec<f64> = (0..nat)
        .map(|i| {
            let norm_cn = 1.0 / input.avg_cn[i].powf(EEQBC_NORM_EXP);
            input.rad[i] * EEQBC_KCNRAD * norm_cn
        })
        .collect();

    // CN / qloc first derivatives over images (ordered pairs, values to i;
    // i == j self-images have zero position derivative and are skipped —
    // derivative-null subclass of the shared walk).
    let mut cn_a = vec![vec![0.0; ndof]; nat];
    let mut qloc_a = vec![vec![0.0; ndof]; nat];
    for_each_ordered_image_pair(
        &input.positions,
        &fold.images,
        &translations,
        |i, j, shifted, r| {
            if i == j {
                return;
            }
            let rc = input.rcov[i] + input.rcov[j];
            let ec1 = erf_count_deriv(r, rc);
            let den = en[j] - en[i];
            for axis in 0..3 {
                let unit = shifted[axis] / r;
                let d_count = ec1 * unit;
                cn_a[i][3 * i + axis] += d_count;
                cn_a[i][3 * j + axis] -= d_count;
                qloc_a[i][3 * i + axis] += den * d_count;
                qloc_a[i][3 * j + axis] -= den * d_count;
            }
        },
    );
    let radv_a: Vec<Vec<f64>> = (0..nat)
        .map(|i| cn_a[i].iter().map(|c| -alpha[i] * c).collect())
        .collect();

    // Per-DOF derivative matrices (dense, mirroring the molecular helper).
    // Only the DERIVATIVE accumulations remain — the base matrices are the
    // fold's.
    let mut cmat_a = vec![vec![vec![0.0; ndim]; ndim]; ndof];
    let mut amat_a = vec![vec![vec![0.0; ndim]; ndim]; ndof];
    let mut full_incidence_a = vec![vec![0.0; ndof]; nat];
    for i in 0..nat {
        for j in 0..=i {
            let same_atom = i == j;
            let rvdw = eeqbc_vdw_rad_pair(input.numbers[i], input.numbers[j])
                * 0.5
                * (input.rvdw_scale[i] + input.rvdw_scale[j]);
            let gam2 = 1.0 / (radv[i] * radv[i] + radv[j] * radv[j]);
            // Accumulated Σ_T g_s·(−c) for the gam2 (radv/CN) chain — dense
            // over every DOF, applied after the image loop.
            let mut gam2_chain = 0.0;
            for_each_pair_image(
                &input.positions,
                &fold.images,
                &translations,
                i,
                j,
                |shifted, r| {
                    let c = cpair(r, rvdw, input.cap[i], input.cap[j]);
                    let sc = screened_coulomb_derivatives(r, gam2);
                    gam2_chain += sc.g_s * (-c);
                    if same_atom {
                        // No direct position derivative: both copies move together.
                        return;
                    }
                    // Geometric derivative parts (only the 6 pair DOFs).
                    let c_r = cpair_deriv(r, rvdw, input.cap[i], input.cap[j]);
                    for axis in 0..3 {
                        let unit = shifted[axis] / r;
                        for (dof, sign) in [(3 * i + axis, 1.0), (3 * j + axis, -1.0)] {
                            let ra = sign * unit;
                            let c_a = c_r * ra;
                            let g_a = sc.g_r * ra;
                            cmat_a[dof][i][j] -= c_a;
                            cmat_a[dof][j][i] -= c_a;
                            cmat_a[dof][i][i] += c_a;
                            cmat_a[dof][j][j] += c_a;
                            full_incidence_a[i][dof] += c_a;
                            full_incidence_a[j][dof] += c_a;
                            let val = g_a * (-c) + sc.g * (-c_a);
                            amat_a[dof][i][j] += val;
                            amat_a[dof][j][i] += val;
                        }
                    }
                },
            );
            // gam2 (radv/CN) chain — every DOF, off-diagonal AND self-image
            // diagonal fold alike.
            if gam2_chain != 0.0 {
                for dof in 0..ndof {
                    let d_denominator = 2.0 * (radv[i] * radv_a[i][dof] + radv[j] * radv_a[j][dof]);
                    let gam2_a = -gam2 * gam2 * d_denominator;
                    if gam2_a == 0.0 {
                        continue;
                    }
                    let val = gam2_chain * gam2_a;
                    if same_atom {
                        amat_a[dof][i][i] += val;
                    } else {
                        amat_a[dof][i][j] += val;
                        amat_a[dof][j][i] += val;
                    }
                }
            }
        }
    }
    for i in 0..nat {
        let h = input.eta[i] + SQRT_2_OVER_PI / radv[i];
        for dof in 0..ndof {
            let h_a = -SQRT_2_OVER_PI / (radv[i] * radv[i]) * radv_a[i][dof];
            amat_a[dof][i][i] += h_a * fold.full_incidence[i] + h * full_incidence_a[i][dof];
        }
    }

    let mut q_aug = fold.charges.clone();
    q_aug.push(fold.lagrange_multiplier);

    let (lu, piv) = lu_factor(fold.amat.clone()).ok_or_else(|| {
        GxtbError::InvalidInput("periodic EEQ-BC derivative: singular system".to_string())
    })?;

    let mut xtmp_a = vec![vec![0.0; ndim]; ndof];
    let mut q_a = vec![vec![0.0; ndim]; ndof];
    for a in 0..ndof {
        for i in 0..nat {
            xtmp_a[a][i] = input.kcnchi[i] * cn_a[i][a] + input.kqchi[i] * qloc_a[i][a];
        }
        let mut rhs = vec![0.0; ndim];
        for i in 0..ndim {
            let mut s = 0.0;
            for k in 0..ndim {
                s += cmat_a[a][i][k] * fold.xtmp[k] + fold.cmat[i][k] * xtmp_a[a][k];
                s -= amat_a[a][i][k] * q_aug[k];
            }
            rhs[i] = s;
        }
        q_a[a] = lu_solve(&lu, &piv, &rhs);
    }
    Ok(PeriodicEeqbcFirstOrder {
        fold,
        alpha,
        radv_a,
        cmat_a,
        amat_a,
        full_incidence_a,
        xtmp_a,
        q_aug,
        q_a,
        lu,
        piv,
    })
}

/// The image sums of one atom pair that the second derivatives of the folded
/// solve need. With `u = (R_i − R_j + T)/r`, `c` the capacitance and `g(r, γ²)`
/// the screened Coulomb kernel of the pair:
#[derive(Clone, Copy, Debug, Default)]
struct EeqbcPairFold {
    gam2: f64,
    /// `∂²/∂R_i² Σ_T c`.
    capacitance: [[f64; 3]; 3],
    /// `−∂²/∂R_i² Σ_T g c` at a fixed width.
    coulomb: [[f64; 3]; 3],
    /// `−∂/∂R_i ∂/∂γ² Σ_T g c`.
    width_cross: [f64; 3],
    /// `−∂/∂γ² Σ_T g c`.
    width_first: f64,
    /// `−∂²/∂(γ²)² Σ_T g c`.
    width_second: f64,
}

/// `f'' u⊗u + (f'/r)(1 − u⊗u)`, the second derivative of `f(|r|)`, onto `block`.
fn add_radial_curvature(block: &mut [[f64; 3]; 3], u: &[f64; 3], second: f64, first_over_r: f64) {
    for a in 0..3 {
        block[a][a] += first_over_r;
        for b in 0..3 {
            block[a][b] += (second - first_over_r) * u[a] * u[b];
        }
    }
}

/// PERIODIC EEQ-BC charge FIRST + SECOND derivatives (the periodic Γ Hessian `eeq_second`
/// foundation) — the image-summed sibling of the molecular second stage of
/// [`eeqbc2025_charge_derivatives_analytic`], by twice-implicit
/// differentiation of the folded augmented solve:
///
/// ```text
/// A q_ab = [C_ab x̃ + C_a x̃_b + C_b x̃_a + C x̃_ab]
///        − [A_ab q + A_a q_b + A_b q_a]
/// ```
///
/// Every base/first-order quantity comes from the SHARED
/// [`periodic_eeqbc_first_order`] stage (single folding convention, the single-convention ownership work).
/// Image classes:
/// - `i ≠ j` image pairs: the full molecular product rule per image, with the
///   image-shifted direction fed to `dist_first`/`dist_second`;
/// - SAME-ATOM self-images (`i == j`, `T ≠ 0`): `r = |T|` is
///   position-INDEPENDENT, so every direct derivative vanishes — but the
///   folded diagonal Coulomb `Σ_T g(|T|, γ²)·(−c)` still responds through the
///   `γ²(radv(CN(R)))` chain; the surviving second-derivative term is
///   `(−c)·[g_ss·γ²_a·γ²_b + g_s·γ²_ab]`;
/// - the diagonal hardness row rides the FULL incidence (self-bonds included);
///   its Cartesian derivatives carry no self-image legs (`c_ab = 0` there).
///
/// The images enter once per pair ([`EeqbcPairFold`]), so the loop over
/// `(a ≤ b)` costs `O(ndof²·nat²)`; the output holds `O(nat·ndof²)`. Returns `(q_a[i][a], q_ab[i][a][b])`, both per
/// ATOM (the Lagrange row is trimmed).
pub(crate) fn eeqbc2025_charge_second_derivatives_analytic_periodic(
    input: &Eeqbc2025Input,
) -> Result<(Vec<Vec<f64>>, Vec<Vec<Vec<f64>>>)> {
    let nat = input.numbers.len();
    if nat == 0 {
        return Ok((Vec::new(), Vec::new()));
    }
    let ndof = 3 * nat;
    let ndim = nat + 1;
    let first = periodic_eeqbc_first_order(input)?;
    let fold = &first.fold;
    let translations = eeqbc_image_translations(&fold.images);
    let en = &fold.en;
    let radv = &fold.radv;
    let alpha = &first.alpha;
    let radv_a = &first.radv_a;

    // Every special function depends on one image of one pair, so the images
    // are summed once per pair, before the loop over the coordinates.
    let mut count = vec![[[0.0; 3]; 3]; nat * nat];
    for_each_ordered_image_pair(&input.positions, &fold.images, &translations, |i, j, s, r| {
        if i != j {
            let u = [s[0] / r, s[1] / r, s[2] / r];
            let rc = input.rcov[i] + input.rcov[j];
            add_radial_curvature(
                &mut count[i * nat + j],
                &u,
                erf_count_deriv2(r, rc),
                erf_count_deriv(r, rc) / r,
            );
        }
    });
    let folds: Vec<EeqbcPairFold> = (0..nat * nat)
        .into_par_iter()
        .map(|slot| {
            let (i, j) = (slot / nat, slot % nat);
            let mut pair = EeqbcPairFold::default();
            if j > i {
                return pair;
            }
            let rvdw = eeqbc_vdw_rad_pair(input.numbers[i], input.numbers[j])
                * 0.5
                * (input.rvdw_scale[i] + input.rvdw_scale[j]);
            pair.gam2 = 1.0 / (radv[i] * radv[i] + radv[j] * radv[j]);
            for_each_pair_image(&input.positions, &fold.images, &translations, i, j, |s, r| {
                let c = cpair(r, rvdw, input.cap[i], input.cap[j]);
                let sc = screened_coulomb_derivatives(r, pair.gam2);
                pair.width_first -= sc.g_s * c;
                pair.width_second -= sc.g_ss * c;
                if i == j {
                    return;
                }
                let u = [s[0] / r, s[1] / r, s[2] / r];
                let c1 = cpair_deriv(r, rvdw, input.cap[i], input.cap[j]);
                let c2 = cpair_deriv2(r, rvdw, input.cap[i], input.cap[j]);
                add_radial_curvature(&mut pair.capacitance, &u, c2, c1 / r);
                add_radial_curvature(
                    &mut pair.coulomb,
                    &u,
                    -(sc.g_rr * c + 2.0 * sc.g_r * c1 + sc.g * c2),
                    -(sc.g_r * c + sc.g * c1) / r,
                );
                for axis in 0..3 {
                    pair.width_cross[axis] -= (sc.g_rs * c + sc.g_s * c1) * u[axis];
                }
            });
            pair
        })
        .collect();

    let coordinate_pairs: Vec<(usize, usize)> =
        (0..ndof).flat_map(|a| (a..ndof).map(move |b| (a, b))).collect();
    let solutions: Vec<Vec<f64>> = coordinate_pairs
        .par_iter()
        .map(|&(a, b)| {
            let ((atom_a, axis_a), (atom_b, axis_b)) = ((a / 3, a % 3), (b / 3, b % 3));
            // How a pair's vector moves with a coordinate.
            let sign = |i: usize, j: usize, atom: usize| {
                f64::from(u8::from(atom == i)) - f64::from(u8::from(atom == j))
            };
            let mut cn2 = vec![0.0; nat];
            let mut qloc2 = vec![0.0; nat];
            for i in 0..nat {
                for j in 0..nat {
                    let signs = sign(i, j, atom_a) * sign(i, j, atom_b);
                    let value = signs * count[i * nat + j][axis_a][axis_b];
                    cn2[i] += value;
                    qloc2[i] += (en[j] - en[i]) * value;
                }
            }
            let radv2: Vec<f64> = (0..nat).map(|i| -alpha[i] * cn2[i]).collect();

            // A_ab / C_ab / full-incidence_ab.
            let mut amat_ab = vec![vec![0.0; ndim]; ndim];
            let mut cmat_ab = vec![vec![0.0; ndim]; ndim];
            let mut full_incidence_ab = vec![0.0; nat];
            for i in 0..nat {
                for j in 0..=i {
                    let pair = &folds[i * nat + j];
                    let gam2 = pair.gam2;
                    let d_a = 2.0 * (radv[i] * radv_a[i][a] + radv[j] * radv_a[j][a]);
                    let d_b = 2.0 * (radv[i] * radv_a[i][b] + radv[j] * radv_a[j][b]);
                    let d_ab = 2.0
                        * (radv_a[i][a] * radv_a[i][b]
                            + radv[i] * radv2[i]
                            + radv_a[j][a] * radv_a[j][b]
                            + radv[j] * radv2[j]);
                    let gam2_a = -gam2 * gam2 * d_a;
                    let gam2_b = -gam2 * gam2 * d_b;
                    let gam2_ab = 2.0 * gam2 * gam2 * gam2 * d_a * d_b - gam2 * gam2 * d_ab;
                    let mut value =
                        pair.width_second * gam2_a * gam2_b + pair.width_first * gam2_ab;
                    if i == j {
                        amat_ab[i][i] += value;
                        continue;
                    }
                    let (sign_a, sign_b) = (sign(i, j, atom_a), sign(i, j, atom_b));
                    value += sign_a * pair.width_cross[axis_a] * gam2_b
                        + sign_b * pair.width_cross[axis_b] * gam2_a
                        + sign_a * sign_b * pair.coulomb[axis_a][axis_b];
                    amat_ab[i][j] += value;
                    amat_ab[j][i] += value;
                    let c_ab = sign_a * sign_b * pair.capacitance[axis_a][axis_b];
                    cmat_ab[i][j] -= c_ab;
                    cmat_ab[j][i] -= c_ab;
                    cmat_ab[i][i] += c_ab;
                    cmat_ab[j][j] += c_ab;
                    full_incidence_ab[i] += c_ab;
                    full_incidence_ab[j] += c_ab;
                }
            }
            // Diagonal hardness row on the FULL incidence.
            for i in 0..nat {
                let h = input.eta[i] + SQRT_2_OVER_PI / radv[i];
                let h_a = -SQRT_2_OVER_PI / (radv[i] * radv[i]) * radv_a[i][a];
                let h_b = -SQRT_2_OVER_PI / (radv[i] * radv[i]) * radv_a[i][b];
                let h_ab = SQRT_2_OVER_PI
                    * (2.0 / (radv[i] * radv[i] * radv[i]) * radv_a[i][a] * radv_a[i][b]
                        - radv2[i] / (radv[i] * radv[i]));
                amat_ab[i][i] += h_ab * fold.full_incidence[i]
                    + h_a * first.full_incidence_a[i][b]
                    + h_b * first.full_incidence_a[i][a]
                    + h * full_incidence_ab[i];
            }
            // RHS = [C_ab x̃ + C_a x̃_b + C_b x̃_a + C x̃_ab] − [A_a q_b + A_b q_a + A_ab q].
            let mut xtmp_ab = vec![0.0; ndim];
            for i in 0..nat {
                xtmp_ab[i] = input.kcnchi[i] * cn2[i] + input.kqchi[i] * qloc2[i];
            }
            let mut rhs = vec![0.0; ndim];
            for i in 0..ndim {
                let mut s = 0.0;
                for k in 0..ndim {
                    s += cmat_ab[i][k] * fold.xtmp[k]
                        + first.cmat_a[a][i][k] * first.xtmp_a[b][k]
                        + first.cmat_a[b][i][k] * first.xtmp_a[a][k]
                        + fold.cmat[i][k] * xtmp_ab[k];
                    s -= first.amat_a[a][i][k] * first.q_a[b][k]
                        + first.amat_a[b][i][k] * first.q_a[a][k]
                        + amat_ab[i][k] * first.q_aug[k];
                }
                rhs[i] = s;
            }
            lu_solve(&first.lu, &first.piv, &rhs)
        })
        .collect();
    let mut q_ab = vec![vec![vec![0.0; ndof]; ndof]; nat];
    for (&(a, b), solution) in coordinate_pairs.iter().zip(&solutions) {
        for (i, row) in q_ab.iter_mut().enumerate() {
            row[a][b] = solution[i];
            row[b][a] = solution[i];
        }
    }

    let q_a_atoms: Vec<Vec<f64>> = (0..nat)
        .map(|i| (0..ndof).map(|a| first.q_a[a][i]).collect())
        .collect();
    Ok((q_a_atoms, q_ab))
}

/// STRAIN derivatives `dq_i/dε_αβ` of the PERIODIC EEQ-BC charges — the strain
/// sibling of `eeqbc2025_charge_derivatives_analytic_periodic`, by implicit
/// differentiation of the SAME folded augmented solve. Every geometric channel
/// the Cartesian derivative scatters as `∂/∂R_c = f'(r)(s_axis/r)·sign` is
/// contracted here as the strain virial `∂/∂ε_αβ = f'(r) s_α s_β/r`. ★Unlike the
/// Cartesian derivative, SAME-ATOM SELF-IMAGES contribute: both copies move
/// together so the Cartesian position derivative is zero, but under strain the
/// image distance `|T|` scales (`s⊗s` even in `T`), so the self-image Coulomb and
/// incidence carry a real strain derivative and are ADDED (`amat_s[i][i]`,
/// `full_incidence_s[i]`). The CN self-image leg feeds `cn_s`; the `qloc`
/// self-image leg vanishes (`en_i − en_i = 0`). Storage is `O(9·nat²)` (nine
/// `s⊗s` components) versus the Cartesian `O(nat³)`. Returns
/// `q_strain[i][α][β] = ∂q_i/∂ε_αβ`; feeds the q-vSZP basis-charge `dq_EEQ/dε`
/// legs of the periodic stress (band + charge-response overlap).
pub fn eeqbc2025_charge_strain_derivatives_periodic(
    input: &Eeqbc2025Input,
) -> Result<Vec<[[f64; 3]; 3]>> {
    let nat = input.numbers.len();
    if nat == 0 {
        return Ok(Vec::new());
    }
    let ndim = nat + 1;

    // ONE shared assembly+solve (the single-convention ownership work): base folded system from
    // `fold_periodic_eeqbc` — no local rebuild.
    let fold = fold_periodic_eeqbc(input)?;
    let translations = eeqbc_image_translations(&fold.images);
    let en = &fold.en;
    let radv = &fold.radv;
    let alpha: Vec<f64> = (0..nat)
        .map(|i| {
            let norm_cn = 1.0 / input.avg_cn[i].powf(EEQBC_NORM_EXP);
            input.rad[i] * EEQBC_KCNRAD * norm_cn
        })
        .collect();

    let zero3 = [[0.0; 3]; 3];
    // CN / qloc strain derivatives (self-images INCLUDED for CN; qloc's vanish).
    let mut cn_s = vec![zero3; nat];
    let mut qloc_s = vec![zero3; nat];
    for_each_ordered_image_pair(
        &input.positions,
        &fold.images,
        &translations,
        |i, j, s, r| {
            let rc = input.rcov[i] + input.rcov[j];
            let ec1 = erf_count_deriv(r, rc);
            let den = en[j] - en[i];
            for a in 0..3 {
                for b in 0..3 {
                    let w = ec1 * s[a] * s[b] / r;
                    cn_s[i][a][b] += w;
                    qloc_s[i][a][b] += den * w;
                }
            }
        },
    );
    let radv_s: Vec<[[f64; 3]; 3]> = (0..nat)
        .map(|i| {
            let mut m = zero3;
            for a in 0..3 {
                for b in 0..3 {
                    m[a][b] = -alpha[i] * cn_s[i][a][b];
                }
            }
            m
        })
        .collect();

    // Strain-derivative matrices only — the base matrices are the fold's.
    let mut cmat_s = vec![vec![zero3; ndim]; ndim];
    let mut amat_s = vec![vec![zero3; ndim]; ndim];
    let mut full_incidence_s = vec![zero3; nat];
    for i in 0..nat {
        for j in 0..=i {
            let same_atom = i == j;
            let rvdw = eeqbc_vdw_rad_pair(input.numbers[i], input.numbers[j])
                * 0.5
                * (input.rvdw_scale[i] + input.rvdw_scale[j]);
            let gam2 = 1.0 / (radv[i] * radv[i] + radv[j] * radv[j]);
            let mut gam2_chain = 0.0;
            let mut coulomb_s = zero3;
            for_each_pair_image(
                &input.positions,
                &fold.images,
                &translations,
                i,
                j,
                |s, r| {
                    let c = cpair(r, rvdw, input.cap[i], input.cap[j]);
                    let c_r = cpair_deriv(r, rvdw, input.cap[i], input.cap[j]);
                    let sc = screened_coulomb_derivatives(r, gam2);
                    gam2_chain += sc.g_s * (-c);
                    let dcoul_dr = sc.g_r * (-c) + sc.g * (-c_r);
                    for a in 0..3 {
                        for b in 0..3 {
                            coulomb_s[a][b] += dcoul_dr * s[a] * s[b] / r;
                        }
                    }
                    if same_atom {
                        // ★Unlike the Cartesian derivative, self-images carry a
                        // real strain derivative (|T| scales under strain).
                        for a in 0..3 {
                            for b in 0..3 {
                                full_incidence_s[i][a][b] += c_r * s[a] * s[b] / r;
                            }
                        }
                        return;
                    }
                    for a in 0..3 {
                        for b in 0..3 {
                            let cs = c_r * s[a] * s[b] / r;
                            cmat_s[j][i][a][b] -= cs;
                            cmat_s[i][j][a][b] -= cs;
                            cmat_s[i][i][a][b] += cs;
                            cmat_s[j][j][a][b] += cs;
                            full_incidence_s[i][a][b] += cs;
                            full_incidence_s[j][a][b] += cs;
                        }
                    }
                },
            );
            if same_atom {
                for a in 0..3 {
                    for b in 0..3 {
                        amat_s[i][i][a][b] += coulomb_s[a][b];
                    }
                }
            } else {
                for a in 0..3 {
                    for b in 0..3 {
                        amat_s[j][i][a][b] += coulomb_s[a][b];
                        amat_s[i][j][a][b] += coulomb_s[a][b];
                    }
                }
            }
            if gam2_chain != 0.0 {
                for a in 0..3 {
                    for b in 0..3 {
                        let d_denominator =
                            2.0 * (radv[i] * radv_s[i][a][b] + radv[j] * radv_s[j][a][b]);
                        let gam2_a = -gam2 * gam2 * d_denominator;
                        if gam2_a == 0.0 {
                            continue;
                        }
                        let val = gam2_chain * gam2_a;
                        if same_atom {
                            amat_s[i][i][a][b] += val;
                        } else {
                            amat_s[i][j][a][b] += val;
                            amat_s[j][i][a][b] += val;
                        }
                    }
                }
            }
        }
    }
    for i in 0..nat {
        let h = input.eta[i] + SQRT_2_OVER_PI / radv[i];
        for a in 0..3 {
            for b in 0..3 {
                let h_a = -SQRT_2_OVER_PI / (radv[i] * radv[i]) * radv_s[i][a][b];
                amat_s[i][i][a][b] += h_a * fold.full_incidence[i] + h * full_incidence_s[i][a][b];
            }
        }
    }

    let mut q = fold.charges.clone();
    q.push(fold.lagrange_multiplier);

    let (lu, piv) = lu_factor(fold.amat.clone()).ok_or_else(|| {
        GxtbError::InvalidInput("periodic EEQ-BC strain derivative: singular system".to_string())
    })?;

    let mut out = vec![zero3; nat];
    for a in 0..3 {
        for b in 0..3 {
            let mut xtmp_s = vec![0.0; ndim];
            for i in 0..nat {
                xtmp_s[i] = input.kcnchi[i] * cn_s[i][a][b] + input.kqchi[i] * qloc_s[i][a][b];
            }
            let mut rhs = vec![0.0; ndim];
            for (i, rhs_i) in rhs.iter_mut().enumerate() {
                let mut ssum = 0.0;
                for k in 0..ndim {
                    ssum += cmat_s[i][k][a][b] * fold.xtmp[k] + fold.cmat[i][k] * xtmp_s[k];
                    ssum -= amat_s[i][k][a][b] * q[k];
                }
                *rhs_i = ssum;
            }
            let q_s = lu_solve(&lu, &piv, &rhs);
            for (i, out_i) in out.iter_mut().enumerate() {
                out_i[a][b] = q_s[i];
            }
        }
    }
    Ok(out)
}

/// SECOND strain derivative `d²q_i/dε_αβ dε_γδ` of the periodic EEQ-BC basis
/// charges (parameter-direction frozen-Fock derivatives) — the order-2 sibling of
/// [`eeqbc2025_charge_strain_derivatives_periodic`], and the second of the two
/// tables that make a periodic strain Jet seed exact to order 2 rather than
/// order 1 (`jet::builder::SeededGeometry::driver_order`).
///
/// This is design §1.4(c)'s implicit-function chain, not a hand-written second
/// derivative: `A(t) q(t) = b(t)` is assembled ONCE per direction batch with
/// Jet-valued positions AND Jet-valued image translations — the
/// genericisation [`assemble_periodic_eeqbc_system`] gained for exactly this,
/// since with `f64` translations a strain seed's EEQ-BC leg would be missing
/// the lattice half of the deformation entirely — and then solved order by
/// order by [`crate::jet::linear::JetLinearSolve`] from ONE LU of `A_0`. That
/// solver copies the degree-0 coefficients verbatim from the production value
/// solution, so nothing here perturbs `solve_dense`'s bit parity.
///
/// Both seeded legs are EXACTLY linear in the strain amplitude
/// (`r → (1 + ε) r` and `T = n·A → (1 + ε) T`, the linear parts of
/// [`crate::elastic::strained_molecule`] and
/// [`crate::periodic::Lattice::apply_strain`]), so the seeds carry a
/// first-order term and nothing above it: every higher coefficient of `q(t)`
/// is the solve's own, which is what makes the second derivative exact rather
/// than a truncation.
///
/// The nine strain components have 45 unordered direction pairs and one Jet
/// carries `D` variables, so the work is THREE `D = 6` batches whose pairs
/// cover all of them (in the `3α+β` numbering): `{0,1,2,3,4,5}`,
/// `{0,1,2,6,7,8}`, `{3,4,5,6,7,8}`.
///
/// Returns one `[3][3][3][3]` block per atom (the Lagrange row trimmed),
/// indexed `[α][β][γ][δ]` and symmetric under the pair swap by construction.
///
/// # Errors
/// A molecule (no cell); a singular `A_0`; a non-finite Jet coefficient.
pub fn eeqbc2025_charge_strain_second_derivatives_periodic(
    input: &Eeqbc2025Input,
) -> Result<Vec<[[[[f64; 3]; 3]; 3]; 3]>> {
    /// Six strain components per batch; three batches cover all 45 pairs.
    const BATCHES: [[usize; 6]; 3] = [[0, 1, 2, 3, 4, 5], [0, 1, 2, 6, 7, 8], [3, 4, 5, 6, 7, 8]];
    type StrainJet = crate::jet::Jet<6, 2, 28>;

    let nat = input.numbers.len();
    let fold = fold_periodic_eeqbc(input)?;
    let mut augmented = fold.charges.clone();
    augmented.push(fold.lagrange_multiplier);
    let images = eeqbc_periodic_images(input)?;

    let mut out = vec![[[[[0.0f64; 3]; 3]; 3]; 3]; nat];
    let mut filled = [[false; 9]; 9];
    for batch in BATCHES {
        // `ε^d = e_a ⊗ e_b` for component `d = 3a + b`; the affine tangent of
        // any base vector `x` along it is `(ε^d x)_α = δ_{αa} x_b`.
        let seeded = |base: [f64; 3]| -> [StrainJet; 3] {
            std::array::from_fn(|alpha| {
                let mut jet = StrainJet::constant(base[alpha]);
                for (variable, &component) in batch.iter().enumerate() {
                    if component / 3 != alpha {
                        continue;
                    }
                    jet += StrainJet::variable(0.0, variable) * base[component % 3];
                }
                jet
            })
        };
        let positions: Vec<[StrainJet; 3]> = input.positions.iter().map(|r| seeded(*r)).collect();
        let translations: Vec<[StrainJet; 3]> = images
            .iter()
            .map(|image| seeded(image.translation))
            .collect();
        let (cn, qloc) =
            periodic_eeqbc_cn_qloc::<StrainJet>(input, &positions, &images, &translations);
        let (amat, xvec) = assemble_periodic_eeqbc_system::<StrainJet>(
            input,
            &positions,
            &images,
            &translations,
            &cn,
            &qloc,
        );
        let charges =
            crate::jet::linear::JetLinearSolve::solve::<6, 2, 28>(&amat, &xvec, &augmented)?;
        for (left, &first) in batch.iter().enumerate() {
            for (right, &second) in batch.iter().enumerate().skip(left) {
                if filled[first][second] {
                    continue;
                }
                let mut alpha = [0u8; 6];
                alpha[left] += 1;
                alpha[right] += 1;
                for (atom, block) in out.iter_mut().enumerate() {
                    let value = charges[atom].derivative(&alpha).ok_or_else(|| {
                        GxtbError::InvalidInput(format!(
                            "periodic EEQ-BC strain second derivative: the Jet carries no \
                             coefficient for strain components ({first}, {second})"
                        ))
                    })?;
                    block[first / 3][first % 3][second / 3][second % 3] = value;
                    block[second / 3][second % 3][first / 3][first % 3] = value;
                }
                filled[first][second] = true;
                filled[second][first] = true;
            }
        }
    }
    for (first, row) in filled.iter().enumerate() {
        for (second, &done) in row.iter().enumerate() {
            if !done {
                return Err(GxtbError::InvalidInput(format!(
                    "periodic EEQ-BC strain second derivative: the direction batches left the \
                     pair ({first}, {second}) uncovered"
                )));
            }
        }
    }
    Ok(out)
}

/// MIXED `(R, ε)` cross derivative `∂²q_i/∂R_{kγ} ∂ε_{αβ}` of the periodic
/// EEQ-BC basis charges (mixed strain-displacement descriptor derivatives) — the third table of the
/// descriptor-leg family, and the one that (with
/// `coordination::periodic_coordination_mixed_strain_derivatives`) lifts a
/// MIXED Jet seed's `jet::builder::SeededGeometry::driver_order` from 1 to 2.
///
/// The same implicit-function chain as
/// [`eeqbc2025_charge_strain_second_derivatives_periodic`] — `A(t) q(t) =
/// b(t)` assembled once per direction batch with Jet-valued positions AND
/// Jet-valued image translations, then solved order by order by
/// [`crate::jet::linear::JetLinearSolve`] from ONE LU of `A_0` — with a seed
/// that carries BOTH kinds of amplitude at once, in `jet::seed`'s
/// [`MixedDerivativeFrame::PostStrainCartesian`](crate::response::strain_frame::MixedDerivativeFrame)
/// frame:
///
/// ```text
///   r_k(t) = r_k⁰ + Σ_ε t_ε (ε r_k⁰) + t_{kγ} e_γ        (positions)
///   T(t)   = T⁰   + Σ_ε t_ε (ε T⁰)                        (translations)
/// ```
///
/// The Cartesian amplitude moves ONE atom and leaves the lattice alone; the
/// strain amplitude moves every position and every translation. Neither seed
/// has a `t_R t_ε` term of its own, which is precisely what makes the frame
/// `PostStrainCartesian` (`r = (1 + ε)r⁰ + u`, not `(1 + ε)(r⁰ + u)`) — a
/// consumer that wants the pre-strain affine frame owes the
/// `−δ_{γβ} ∂q/∂R_{kα}`-shaped conversion, exactly as `CONV-FRAME` says.
/// Every higher coefficient of `q(t)` is then the SOLVE's own, so the cross
/// derivative is exact rather than a truncation.
///
/// One `Jet<6, 2, 28>` carries six amplitudes; a batch spends three of them on
/// one atom's `(x, y, z)` and three on a strain triple, covering nine of the
/// `3·nat × 9` cross pairs. The batches are therefore
/// `nat × {0,1,2}, {3,4,5}, {6,7,8}` — `3·nat` assemblies, which is why the
/// caller ([`crate::jet::builder`]) builds this table LAZILY and only for a
/// seed that actually mixes and actually asks for `|α| = 2`.
///
/// Returns `[atom][3·nat][α][β]` (the Cartesian index flattened as
/// `3·moved + axis`, the Hessian row order).
///
/// # Errors
/// A molecule (no cell); a singular `A_0`; a non-finite Jet coefficient.
pub fn eeqbc2025_charge_mixed_strain_derivatives_periodic(
    input: &Eeqbc2025Input,
) -> Result<Vec<Vec<[[f64; 3]; 3]>>> {
    /// Three strain components per batch; the three triples cover all nine.
    const STRAIN_TRIPLES: [[usize; 3]; 3] = [[0, 1, 2], [3, 4, 5], [6, 7, 8]];
    type MixedJet = crate::jet::Jet<6, 2, 28>;

    let nat = input.numbers.len();
    let fold = fold_periodic_eeqbc(input)?;
    let mut augmented = fold.charges.clone();
    augmented.push(fold.lagrange_multiplier);
    let images = eeqbc_periodic_images(input)?;

    let mut out = vec![vec![[[0.0f64; 3]; 3]; 3 * nat]; nat];
    for moved in 0..nat {
        for triple in STRAIN_TRIPLES {
            // Strain amplitudes occupy Jet variables 3..6; the Cartesian
            // `(moved, axis)` amplitude occupies variable `axis`.
            let strain_tangent = |base: [f64; 3], alpha: usize| -> MixedJet {
                let mut jet = MixedJet::constant(base[alpha]);
                for (variable, &component) in triple.iter().enumerate() {
                    if component / 3 != alpha {
                        continue;
                    }
                    jet += MixedJet::variable(0.0, 3 + variable) * base[component % 3];
                }
                jet
            };
            let positions: Vec<[MixedJet; 3]> = input
                .positions
                .iter()
                .enumerate()
                .map(|(atom, r)| {
                    std::array::from_fn(|alpha| {
                        let mut jet = strain_tangent(*r, alpha);
                        if atom == moved {
                            jet += MixedJet::variable(0.0, alpha);
                        }
                        jet
                    })
                })
                .collect();
            let translations: Vec<[MixedJet; 3]> = images
                .iter()
                .map(|image| std::array::from_fn(|alpha| strain_tangent(image.translation, alpha)))
                .collect();
            let (cn, qloc) =
                periodic_eeqbc_cn_qloc::<MixedJet>(input, &positions, &images, &translations);
            let (amat, xvec) = assemble_periodic_eeqbc_system::<MixedJet>(
                input,
                &positions,
                &images,
                &translations,
                &cn,
                &qloc,
            );
            let charges =
                crate::jet::linear::JetLinearSolve::solve::<6, 2, 28>(&amat, &xvec, &augmented)?;
            for axis in 0..3 {
                for (variable, &component) in triple.iter().enumerate() {
                    let mut alpha = [0u8; 6];
                    alpha[axis] += 1;
                    alpha[3 + variable] += 1;
                    for (atom, block) in out.iter_mut().enumerate() {
                        let value = charges[atom].derivative(&alpha).ok_or_else(|| {
                            GxtbError::InvalidInput(format!(
                                "periodic EEQ-BC mixed strain derivative: the Jet carries no \
                                 coefficient for (atom {moved}, axis {axis}) × strain component \
                                 {component}"
                            ))
                        })?;
                        block[3 * moved + axis][component / 3][component % 3] = value;
                    }
                }
            }
        }
    }
    Ok(out)
}

pub fn eeqbc2025_charge_derivatives_analytic(
    input: &Eeqbc2025Input,
    need_second: bool,
) -> Result<(Vec<Vec<f64>>, Vec<Vec<Vec<f64>>>)> {
    if input.cell.is_some() {
        if need_second {
            // the periodic Γ Hessian eeq_second: image-summed twice-implicit differentiation of
            // the folded solve (no longer refused).
            return eeqbc2025_charge_second_derivatives_analytic_periodic(input);
        }
        let q_a = eeqbc2025_charge_derivatives_analytic_periodic(input)?;
        return Ok((q_a, Vec::new()));
    }
    let nat = input.numbers.len();
    let ndof = 3 * nat;
    let ndim = nat + 1;

    // Base solve (charges, cn, qloc) + reconstructed augmented state.
    let sol = eeqbc2025_solve(input)?;
    if nat == 0 {
        return Ok((Vec::new(), Vec::new()));
    }
    let en: Vec<f64> = input
        .numbers
        .iter()
        .map(|z| eeqbc_en_normalized(*z))
        .collect();
    // Per-atom radv linearization coefficient: radv_i = rad_i − alpha_i·cn_i.
    let alpha: Vec<f64> = (0..nat)
        .map(|i| {
            let norm_cn = 1.0 / input.avg_cn[i].powf(EEQBC_NORM_EXP);
            input.rad[i] * EEQBC_KCNRAD * norm_cn
        })
        .collect();
    let radv: Vec<f64> = (0..nat)
        .map(|i| input.rad[i] - alpha[i] * sol.cn[i])
        .collect();

    // Precompute per-pair vdw radius (geometry-constant) for the capacitance.
    let rvdw: Vec<Vec<f64>> = (0..nat)
        .map(|i| {
            (0..nat)
                .map(|j| {
                    eeqbc_vdw_rad_pair(input.numbers[i], input.numbers[j])
                        * 0.5
                        * (input.rvdw_scale[i] + input.rvdw_scale[j])
                })
                .collect()
        })
        .collect();

    // Reconstruct the base capacitance Laplacian and Coulomb matrix exactly as
    // in eeqbc2025_solve (so the LU factorization matches the production solve).
    let mut cmat = vec![vec![0.0; ndim]; ndim];
    let mut amat = vec![vec![0.0; ndim]; ndim];
    for i in 0..nat {
        for j in 0..i {
            if let Some((r, _u)) = pair_unit_vector(&input.positions, i, j) {
                let c = cpair(r, rvdw[i][j], input.cap[i], input.cap[j]);
                cmat[i][j] = -c;
                cmat[j][i] = -c;
                cmat[i][i] += c;
                cmat[j][j] += c;
                let gam2 = 1.0 / (radv[i] * radv[i] + radv[j] * radv[j]);
                let g = erf((r * r * gam2).sqrt()) / r;
                amat[i][j] = -g * c;
                amat[j][i] = -g * c;
            }
        }
    }
    cmat[nat][nat] = 1.0;
    for i in 0..nat {
        amat[i][i] += (input.eta[i] + SQRT_2_OVER_PI / radv[i]) * cmat[i][i] + 1.0;
    }
    for k in 0..ndim {
        amat[nat][k] = 1.0;
        amat[k][nat] = 1.0;
    }
    amat[nat][nat] = 0.0;

    // Base RHS xtmp and augmented charge vector q (charges + Lagrange).
    let xtmp = eeqbc_rhs_precursor(input, &sol.cn, &sol.qloc);
    let mut q = sol.charges.clone();
    q.push(sol.lagrange_multiplier);

    let (lu, piv) = lu_factor(amat.clone()).ok_or_else(|| {
        GxtbError::InvalidInput("EEQ-BC 2025 Hessian: singular system".to_string())
    })?;

    // First derivatives of cn and qloc (dense, small: [nat][ndof]).
    let mut cn_a = vec![vec![0.0; ndof]; nat];
    let mut qloc_a = vec![vec![0.0; ndof]; nat];
    for i in 0..nat {
        for j in 0..i {
            let Some((r, u)) = pair_unit_vector(&input.positions, i, j) else {
                continue;
            };
            let rc = input.rcov[i] + input.rcov[j];
            let ec1 = erf_count_deriv(r, rc);
            let den = en[j] - en[i];
            for &a in &[3 * i, 3 * i + 1, 3 * i + 2, 3 * j, 3 * j + 1, 3 * j + 2] {
                let ra = dist_first(a, i, j, &u);
                let d_count = ec1 * ra;
                cn_a[i][a] += d_count;
                cn_a[j][a] += d_count;
                qloc_a[i][a] += den * d_count;
                qloc_a[j][a] -= den * d_count;
            }
        }
    }
    // radv_a[i][a] = -alpha_i · cn_a[i][a].
    let radv_a: Vec<Vec<f64>> = (0..nat)
        .map(|i| cn_a[i].iter().map(|c| -alpha[i] * c).collect())
        .collect();

    // Assemble the first-derivative matrices A_a, C_a and solve A q_a = x_a − A_a q.
    let mut amat_a = vec![vec![vec![0.0; ndim]; ndim]; ndof];
    let mut cmat_a = vec![vec![vec![0.0; ndim]; ndim]; ndof];
    let mut xtmp_a = vec![vec![0.0; ndim]; ndof];
    let mut q_a = vec![vec![0.0; ndim]; ndof];
    for a in 0..ndof {
        let am = &mut amat_a[a];
        let cm = &mut cmat_a[a];
        // Off-diagonal + capacitance-diagonal accumulation.
        for i in 0..nat {
            for j in 0..i {
                let Some((r, u)) = pair_unit_vector(&input.positions, i, j) else {
                    continue;
                };
                let ra = dist_first(a, i, j, &u);
                // capacitance c(r): first derivative.
                let c = cpair(r, rvdw[i][j], input.cap[i], input.cap[j]);
                let c_a = cpair_deriv(r, rvdw[i][j], input.cap[i], input.cap[j]) * ra;
                cm[i][j] -= c_a;
                cm[j][i] -= c_a;
                cm[i][i] += c_a;
                cm[j][j] += c_a;
                // screened Coulomb g(r, gam2): gam2 depends on radv_i, radv_j.
                let gam2 = 1.0 / (radv[i] * radv[i] + radv[j] * radv[j]);
                let d_a = 2.0 * (radv[i] * radv_a[i][a] + radv[j] * radv_a[j][a]); // dD/da
                let gam2_a = -gam2 * gam2 * d_a;
                let sc = screened_coulomb_derivatives(r, gam2);
                let g_a = sc.g_r * ra + sc.g_s * gam2_a;
                // A_offdiag = g·(−c). Product rule.
                let val = g_a * (-c) + sc.g * (-c_a);
                am[i][j] += val;
                am[j][i] += val;
            }
        }
        // Diagonal A_a[i][i] = h_i,a·C_ii + h_i·C_ii,a.
        for i in 0..nat {
            let h = input.eta[i] + SQRT_2_OVER_PI / radv[i];
            let h_a = -SQRT_2_OVER_PI / (radv[i] * radv[i]) * radv_a[i][a];
            am[i][i] += h_a * cmat[i][i] + h * cm[i][i];
        }
        // xtmp_a and xvec_a = C_a·xtmp + C·xtmp_a.
        for i in 0..nat {
            xtmp_a[a][i] = input.kcnchi[i] * cn_a[i][a] + input.kqchi[i] * qloc_a[i][a];
        }
        let mut xvec_a = vec![0.0; ndim];
        for i in 0..ndim {
            let mut s = 0.0;
            for k in 0..ndim {
                s += cm[i][k] * xtmp[k] + cmat[i][k] * xtmp_a[a][k];
            }
            xvec_a[i] = s;
        }
        // RHS = xvec_a − A_a·q.
        let mut rhs = xvec_a;
        for i in 0..ndim {
            let mut s = 0.0;
            for k in 0..ndim {
                s += am[i][k] * q[k];
            }
            rhs[i] -= s;
        }
        q_a[a] = lu_solve(&lu, &piv, &rhs);
    }

    // Second derivatives: stream over (a ≤ b), build A_ab, C_ab, xvec_ab. This is
    // O(ndof²·nat²) = O(N⁴) time AND O(nat·ndof²) memory. Only the analytic Hessian
    // needs it; the nuclear GRADIENT (and every energy-only caller) passes
    // `need_second = false`, leaving `q_ab` empty and skipping the loop entirely
    // (an empty range) — this was the dominant cost of the large-system gradient.
    let mut q_ab: Vec<Vec<Vec<f64>>> = if need_second {
        vec![vec![vec![0.0; ndof]; ndof]; nat]
    } else {
        Vec::new()
    };
    let second_range = if need_second { ndof } else { 0 };
    // Second-derivative (a, b) blocks are independent (each writes disjoint
    // q_ab slots), so they run in parallel with solutions placed back in
    // (a, b) order: same values, same slots, bit for bit. The body is
    // infallible (pair screening is `continue`, solves are back-substitution),
    // so no error ordering exists to preserve.
    use rayon::prelude::*;
    let ab_pairs: Vec<(usize, usize)> = (0..second_range)
        .flat_map(|a| (a..ndof).map(move |b| (a, b)))
        .collect();
    let ab_solutions: Vec<Vec<f64>> = ab_pairs
        .par_iter()
        .map(|(a, b)| {
            let (a, b) = (*a, *b);
            // Per-(a,b) second derivatives of cn, qloc, radv (nat-length).
            let mut cn2 = vec![0.0; nat];
            let mut qloc2 = vec![0.0; nat];
            let mut amat_ab = vec![vec![0.0; ndim]; ndim];
            let mut cmat_ab = vec![vec![0.0; ndim]; ndim];
            // First pass: cn/qloc second derivatives.
            for i in 0..nat {
                for j in 0..i {
                    let Some((r, u)) = pair_unit_vector(&input.positions, i, j) else {
                        continue;
                    };
                    let rc = input.rcov[i] + input.rcov[j];
                    let ec1 = erf_count_deriv(r, rc);
                    let ec2 = erf_count_deriv2(r, rc);
                    let ra = dist_first(a, i, j, &u);
                    let rb = dist_first(b, i, j, &u);
                    let rab = dist_second(a, b, i, j, r, &u);
                    let d2_count = ec2 * ra * rb + ec1 * rab;
                    cn2[i] += d2_count;
                    cn2[j] += d2_count;
                    let den = en[j] - en[i];
                    qloc2[i] += den * d2_count;
                    qloc2[j] -= den * d2_count;
                }
            }
            let radv2: Vec<f64> = (0..nat).map(|i| -alpha[i] * cn2[i]).collect();
            // Second pass: A_ab, C_ab off-diagonal + capacitance-diagonal.
            for i in 0..nat {
                for j in 0..i {
                    let Some((r, u)) = pair_unit_vector(&input.positions, i, j) else {
                        continue;
                    };
                    let ra = dist_first(a, i, j, &u);
                    let rb = dist_first(b, i, j, &u);
                    let rab = dist_second(a, b, i, j, r, &u);
                    // capacitance derivatives.
                    let c1 = cpair_deriv(r, rvdw[i][j], input.cap[i], input.cap[j]);
                    let c2 = cpair_deriv2(r, rvdw[i][j], input.cap[i], input.cap[j]);
                    let c_a = c1 * ra;
                    let c_b = c1 * rb;
                    let c_ab = c2 * ra * rb + c1 * rab;
                    cmat_ab[i][j] -= c_ab;
                    cmat_ab[j][i] -= c_ab;
                    cmat_ab[i][i] += c_ab;
                    cmat_ab[j][j] += c_ab;
                    // gam2 = 1/D, D = radv_i² + radv_j².
                    let d = radv[i] * radv[i] + radv[j] * radv[j];
                    let gam2 = 1.0 / d;
                    let d_a = 2.0 * (radv[i] * radv_a[i][a] + radv[j] * radv_a[j][a]);
                    let d_b = 2.0 * (radv[i] * radv_a[i][b] + radv[j] * radv_a[j][b]);
                    let d_ab = 2.0
                        * (radv_a[i][a] * radv_a[i][b]
                            + radv[i] * radv2[i]
                            + radv_a[j][a] * radv_a[j][b]
                            + radv[j] * radv2[j]);
                    let gam2_a = -gam2 * gam2 * d_a;
                    let gam2_b = -gam2 * gam2 * d_b;
                    let gam2_ab = 2.0 * gam2 * gam2 * gam2 * d_a * d_b - gam2 * gam2 * d_ab;
                    let sc = screened_coulomb_derivatives(r, gam2);
                    let g_a = sc.g_r * ra + sc.g_s * gam2_a;
                    let g_b = sc.g_r * rb + sc.g_s * gam2_b;
                    let g_ab = sc.g_rr * ra * rb
                        + sc.g_rs * (ra * gam2_b + rb * gam2_a)
                        + sc.g_ss * gam2_a * gam2_b
                        + sc.g_r * rab
                        + sc.g_s * gam2_ab;
                    let c = cpair(r, rvdw[i][j], input.cap[i], input.cap[j]);
                    // A_offdiag = g·(−c): full second-order product rule.
                    let val = g_ab * (-c) + g_a * (-c_b) + g_b * (-c_a) + sc.g * (-c_ab);
                    amat_ab[i][j] += val;
                    amat_ab[j][i] += val;
                }
            }
            // Diagonal A_ab[i][i].
            for i in 0..nat {
                let h = input.eta[i] + SQRT_2_OVER_PI / radv[i];
                let h_a = -SQRT_2_OVER_PI / (radv[i] * radv[i]) * radv_a[i][a];
                let h_b = -SQRT_2_OVER_PI / (radv[i] * radv[i]) * radv_a[i][b];
                let h_ab = SQRT_2_OVER_PI
                    * (2.0 / (radv[i] * radv[i] * radv[i]) * radv_a[i][a] * radv_a[i][b]
                        - radv2[i] / (radv[i] * radv[i]));
                let cii = cmat[i][i];
                let cii_a = cmat_a[a][i][i];
                let cii_b = cmat_a[b][i][i];
                let cii_ab = cmat_ab[i][i];
                amat_ab[i][i] += h_ab * cii + h_a * cii_b + h_b * cii_a + h * cii_ab;
            }
            // xtmp_ab and xvec_ab = C_ab·xtmp + C_a·xtmp_b + C_b·xtmp_a + C·xtmp_ab.
            let mut xtmp_ab = vec![0.0; ndim];
            for i in 0..nat {
                xtmp_ab[i] = input.kcnchi[i] * cn2[i] + input.kqchi[i] * qloc2[i];
            }
            let mut xvec_ab = vec![0.0; ndim];
            for i in 0..ndim {
                let mut s = 0.0;
                for k in 0..ndim {
                    s += cmat_ab[i][k] * xtmp[k]
                        + cmat_a[a][i][k] * xtmp_a[b][k]
                        + cmat_a[b][i][k] * xtmp_a[a][k]
                        + cmat[i][k] * xtmp_ab[k];
                }
                xvec_ab[i] = s;
            }
            // RHS = xvec_ab − A_a·q_b − A_b·q_a − A_ab·q.
            let mut rhs = xvec_ab;
            for i in 0..ndim {
                let mut s = 0.0;
                for k in 0..ndim {
                    s += amat_a[a][i][k] * q_a[b][k]
                        + amat_a[b][i][k] * q_a[a][k]
                        + amat_ab[i][k] * q[k];
                }
                rhs[i] -= s;
            }
            lu_solve(&lu, &piv, &rhs)
        })
        .collect();
    for ((a, b), sol_ab) in ab_pairs.iter().zip(&ab_solutions) {
        for (i, row) in q_ab.iter_mut().enumerate() {
            row[*a][*b] = sol_ab[i];
            row[*b][*a] = sol_ab[i];
        }
    }

    // Trim the augmented Lagrange row from the first-derivative output.
    let q_a_atoms: Vec<Vec<f64>> = (0..nat)
        .map(|i| (0..ndof).map(|a| q_a[a][i]).collect())
        .collect();
    Ok((q_a_atoms, q_ab))
}

/// the generic EEQ-BC value path bit-identity references (design §1.6(b)): the pre-genericization
/// `f64` bodies of every EEQ-BC value function and of the whole molecular /
/// periodic system assembly, moved here VERBATIM. The `to_bits` comparisons
/// against the generic bodies instantiated at `T = f64` live in the test
/// module below. Delete in retiring the legacy dual numbers.
#[cfg(test)]
pub(crate) mod legacy {
    use super::{
        EEQBC_CN_EXP, EEQBC_KBC, EEQBC_KCNRAD, EEQBC_NORM_EXP, EEQBC_PERIODIC_CUTOFF,
        Eeqbc2025Input, SQRT_2_OVER_PI, eeqbc_en_normalized, eeqbc_vdw_rad_pair,
    };
    use crate::formula::special::erf;

    pub(crate) fn erf_count(r: f64, rc: f64) -> f64 {
        0.5 * (1.0 + erf(-EEQBC_CN_EXP * (r - rc) / rc.powf(EEQBC_NORM_EXP)))
    }

    pub(crate) fn distance(positions: &[[f64; 3]], i: usize, j: usize) -> f64 {
        let d = [
            positions[i][0] - positions[j][0],
            positions[i][1] - positions[j][1],
            positions[i][2] - positions[j][2],
        ];
        (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt()
    }

    pub(crate) fn cpair(r: f64, rvdw: f64, cap_i: f64, cap_j: f64) -> f64 {
        let arg = -EEQBC_KBC * (r - rvdw) / rvdw;
        (cap_i * cap_j).sqrt() * 0.5 * (1.0 + erf(arg))
    }

    /// The screened-Coulomb value as the SOLVE writes it.
    pub(crate) fn screened_coulomb_value(r: f64, gam2: f64) -> f64 {
        erf((r * r * gam2).sqrt()) / r
    }

    /// The molecular `eeqbc2025_solve` body up to (but not including)
    /// `solve_dense`: `(cn, qloc, amat, xvec)`.
    #[allow(clippy::type_complexity)]
    pub(crate) fn molecular_system(
        input: &Eeqbc2025Input,
    ) -> (Vec<f64>, Vec<f64>, Vec<Vec<f64>>, Vec<f64>) {
        let nat = input.numbers.len();
        let en: Vec<f64> = input
            .numbers
            .iter()
            .map(|z| eeqbc_en_normalized(*z))
            .collect();
        let mut cn = vec![0.0; nat];
        let mut qloc = vec![0.0; nat];
        for i in 0..nat {
            for j in 0..i {
                let r = distance(&input.positions, i, j);
                if r < 1.0e-12 {
                    continue;
                }
                let rc = input.rcov[i] + input.rcov[j];
                let count = erf_count(r, rc);
                cn[i] += count;
                cn[j] += count;
                let den = en[j] - en[i];
                qloc[i] += den * count;
                qloc[j] -= den * count;
            }
        }
        let charge_per_atom = input.total_charge / nat as f64;
        for value in qloc.iter_mut() {
            *value += charge_per_atom;
        }

        let radv: Vec<f64> = (0..nat)
            .map(|i| {
                let norm_cn = 1.0 / input.avg_cn[i].powf(EEQBC_NORM_EXP);
                input.rad[i] * (1.0 - EEQBC_KCNRAD * cn[i] * norm_cn)
            })
            .collect();

        let ndim = nat + 1;
        let mut cmat = vec![vec![0.0; ndim]; ndim];
        for i in 0..nat {
            for j in 0..i {
                let r = distance(&input.positions, i, j);
                if r < 1.0e-12 {
                    continue;
                }
                let rvdw = eeqbc_vdw_rad_pair(input.numbers[i], input.numbers[j])
                    * 0.5
                    * (input.rvdw_scale[i] + input.rvdw_scale[j]);
                let c = cpair(r, rvdw, input.cap[i], input.cap[j]);
                cmat[j][i] = -c;
                cmat[i][j] = -c;
                cmat[i][i] += c;
                cmat[j][j] += c;
            }
        }
        cmat[nat][nat] = 1.0;

        let mut amat = vec![vec![0.0; ndim]; ndim];
        for i in 0..nat {
            for j in 0..i {
                let r = distance(&input.positions, i, j);
                if r < 1.0e-12 {
                    continue;
                }
                let gam2 = 1.0 / (radv[i] * radv[i] + radv[j] * radv[j]);
                let tmp = erf((r * r * gam2).sqrt()) / r * cmat[j][i];
                amat[j][i] = tmp;
                amat[i][j] = tmp;
            }
            let diag = input.eta[i] + SQRT_2_OVER_PI / radv[i];
            amat[i][i] += diag * cmat[i][i] + 1.0;
        }
        for k in 0..ndim {
            amat[nat][k] = 1.0;
            amat[k][nat] = 1.0;
        }
        amat[nat][nat] = 0.0;

        let mut xtmp = vec![0.0; ndim];
        for i in 0..nat {
            xtmp[i] = -input.chi[i] + input.kcnchi[i] * cn[i] + input.kqchi[i] * qloc[i];
        }
        xtmp[nat] = input.total_charge;
        let mut xvec = vec![0.0; ndim];
        for i in 0..ndim {
            let mut s = 0.0;
            for j in 0..ndim {
                s += cmat[i][j] * xtmp[j];
            }
            xvec[i] = s;
        }
        (cn, qloc, amat, xvec)
    }

    fn for_each_ordered_image_pair<F: FnMut(usize, usize, [f64; 3], f64)>(
        positions: &[[f64; 3]],
        images: &[crate::periodic::neighbors::LatticeImage],
        mut f: F,
    ) {
        let nat = positions.len();
        for image in images {
            let t = image.translation;
            for i in 0..nat {
                for j in 0..nat {
                    if image.is_home() && i == j {
                        continue;
                    }
                    let s = [
                        positions[i][0] - positions[j][0] + t[0],
                        positions[i][1] - positions[j][1] + t[1],
                        positions[i][2] - positions[j][2] + t[2],
                    ];
                    let r = (s[0] * s[0] + s[1] * s[1] + s[2] * s[2]).sqrt();
                    if !(1.0e-12..=EEQBC_PERIODIC_CUTOFF).contains(&r) {
                        continue;
                    }
                    f(i, j, s, r);
                }
            }
        }
    }

    fn for_each_pair_image<F: FnMut([f64; 3], f64)>(
        positions: &[[f64; 3]],
        images: &[crate::periodic::neighbors::LatticeImage],
        i: usize,
        j: usize,
        mut f: F,
    ) {
        let same_atom = i == j;
        for image in images {
            if same_atom && image.is_home() {
                continue;
            }
            let t = image.translation;
            let s = [
                positions[i][0] - positions[j][0] + t[0],
                positions[i][1] - positions[j][1] + t[1],
                positions[i][2] - positions[j][2] + t[2],
            ];
            let r = (s[0] * s[0] + s[1] * s[1] + s[2] * s[2]).sqrt();
            if !(1.0e-12..=EEQBC_PERIODIC_CUTOFF).contains(&r) {
                continue;
            }
            f(s, r);
        }
    }

    /// The `fold_periodic_eeqbc` body up to (but not including) `solve_dense`:
    /// `(cn, qloc, radv, cmat, full_incidence, amat, xtmp, xvec)`.
    #[allow(clippy::type_complexity)]
    pub(crate) fn periodic_system(
        input: &Eeqbc2025Input,
        images: &[crate::periodic::neighbors::LatticeImage],
    ) -> (
        Vec<f64>,
        Vec<f64>,
        Vec<f64>,
        Vec<Vec<f64>>,
        Vec<f64>,
        Vec<Vec<f64>>,
        Vec<f64>,
        Vec<f64>,
    ) {
        let nat = input.numbers.len();
        let en: Vec<f64> = input
            .numbers
            .iter()
            .map(|z| eeqbc_en_normalized(*z))
            .collect();

        let mut cn = vec![0.0; nat];
        let mut qloc = vec![0.0; nat];
        for_each_ordered_image_pair(&input.positions, images, |i, j, _s, r| {
            let rc = input.rcov[i] + input.rcov[j];
            let count = erf_count(r, rc);
            cn[i] += count;
            qloc[i] += (en[j] - en[i]) * count;
        });
        let charge_per_atom = input.total_charge / nat as f64;
        for value in qloc.iter_mut() {
            *value += charge_per_atom;
        }

        let radv: Vec<f64> = (0..nat)
            .map(|i| {
                let norm_cn = 1.0 / input.avg_cn[i].powf(EEQBC_NORM_EXP);
                input.rad[i] * (1.0 - EEQBC_KCNRAD * cn[i] * norm_cn)
            })
            .collect();

        let ndim = nat + 1;
        let mut cmat = vec![vec![0.0; ndim]; ndim];
        let mut full_incidence = vec![0.0; nat];
        let mut amat = vec![vec![0.0; ndim]; ndim];
        for i in 0..nat {
            for j in 0..=i {
                let same_atom = i == j;
                let rvdw = eeqbc_vdw_rad_pair(input.numbers[i], input.numbers[j])
                    * 0.5
                    * (input.rvdw_scale[i] + input.rvdw_scale[j]);
                let gam2 = 1.0 / (radv[i] * radv[i] + radv[j] * radv[j]);
                let mut coulomb = 0.0;
                for_each_pair_image(&input.positions, images, i, j, |_s, r| {
                    let c = cpair(r, rvdw, input.cap[i], input.cap[j]);
                    if same_atom {
                        full_incidence[i] += c;
                        coulomb += erf((r * r * gam2).sqrt()) / r * (-c);
                    } else {
                        cmat[j][i] -= c;
                        cmat[i][j] -= c;
                        cmat[i][i] += c;
                        cmat[j][j] += c;
                        full_incidence[i] += c;
                        full_incidence[j] += c;
                        coulomb += erf((r * r * gam2).sqrt()) / r * (-c);
                    }
                });
                if same_atom {
                    amat[i][i] += coulomb;
                } else {
                    amat[j][i] += coulomb;
                    amat[i][j] += coulomb;
                }
            }
        }
        cmat[nat][nat] = 1.0;
        for i in 0..nat {
            let diag = input.eta[i] + SQRT_2_OVER_PI / radv[i];
            amat[i][i] += diag * full_incidence[i] + 1.0;
        }
        for k in 0..ndim {
            amat[nat][k] = 1.0;
            amat[k][nat] = 1.0;
        }
        amat[nat][nat] = 0.0;

        let mut xtmp = vec![0.0; ndim];
        for i in 0..nat {
            xtmp[i] = -input.chi[i] + input.kcnchi[i] * cn[i] + input.kqchi[i] * qloc[i];
        }
        xtmp[nat] = input.total_charge;
        let mut xvec = vec![0.0; ndim];
        for i in 0..ndim {
            let mut s = 0.0;
            for j in 0..ndim {
                s += cmat[i][j] * xtmp[j];
            }
            xvec[i] = s;
        }
        (cn, qloc, radv, cmat, full_incidence, amat, xtmp, xvec)
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn screened_curvature_matches_the_gaussian_integral_at_short_range() {
        for r in [0.0_f64, 1e-9, 1e-8, 1e-5, 0.01, 0.099, 0.101, 0.25] {
            for s in [0.25_f64, 1.0, 4.0] {
                // Differentiate the defining Gaussian integral under the integral
                // sign and integrate by composite Simpson quadrature.
                let n = 1024;
                let mut integral = 0.0;
                for k in 0..=n {
                    let t = k as f64 / n as f64;
                    let t2 = t*t;
                    let integrand = (4.0*s*s*r*r*t2*t2 - 2.0*s*t2) * (-s*r*r*t2).exp();
                    let weight = if k == 0 || k == n {1.0} else if k%2 == 0 {2.0} else {4.0};
                    integral += weight * integrand;
                }
                let reference = std::f64::consts::FRAC_2_SQRT_PI*s.sqrt()*integral/(3.0*n as f64);
                let curvature = super::screened_coulomb_derivatives(r, s).g_rr;
                assert!((curvature-reference).abs() < 2e-11, "s={s}, r={r}: {curvature} vs {reference}");
            }
        }
    }

    use super::*;

    /// design §1.3 (the parameter-direction Jet seed) step 3, part gate: `∂q/∂χ_B` from
    /// [`eeqbc2025_chi_derivatives`] is the EXACT response of the production
    /// solve — the right-hand side is affine in χ and the matrix does not
    /// depend on it, so a central difference of [`eeqbc2025_solve`] in χ_B
    /// has NO truncation error: two steps (1e-2 and 1e-3) agree with the
    /// table and with each other to round-off (measured ≤ 1e-11), which is
    /// how "affine" is asserted rather than assumed. Non-vacuous: the
    /// largest entry is O(0.1) e per Eh of χ (the atom's own response is
    /// negative, its neighbours' positive — charge conservation).
    #[test]
    fn eeqbc2025_chi_derivatives_are_the_exact_affine_response() {
        let parameters =
            crate::parameters::ParameterStore::from_path("data/parameters").expect("parameters");
        let molecule = crate::molecule::Molecule::from_xyz_file(
            "data/water.xyz",
            crate::molecule::CoordinateUnit::Angstrom,
        )
        .expect("water");
        let input =
            crate::integrals::eeqbc2025_basis_input(&parameters, &molecule).expect("EEQ-BC input");
        let nat = input.numbers.len();
        let table = eeqbc2025_chi_derivatives(&input).expect("χ derivatives");
        assert_eq!(table.len(), nat);
        let mut largest = 0.0_f64;
        let mut worst = 0.0_f64;
        for atom in 0..nat {
            assert_eq!(table[atom].len(), nat);
            // Charge conservation: Σ_i ∂q_i/∂χ_B = 0 exactly (the constraint
            // row of the augmented system is χ-independent).
            let conservation: f64 = table[atom].iter().sum();
            assert!(
                conservation.abs() <= 1.0e-12,
                "Σ_i ∂q_i/∂χ_{atom} = {conservation:.3e}"
            );
            for h in [1.0e-2, 1.0e-3] {
                let mut plus = input.clone();
                plus.chi[atom] += h;
                let mut minus = input.clone();
                minus.chi[atom] -= h;
                let qp = eeqbc2025_solve(&plus).expect("q(χ+h)").charges;
                let qm = eeqbc2025_solve(&minus).expect("q(χ−h)").charges;
                for i in 0..nat {
                    let fd = (qp[i] - qm[i]) / (2.0 * h);
                    largest = largest.max(table[atom][i].abs());
                    worst = worst.max((fd - table[atom][i]).abs());
                }
            }
        }
        eprintln!(
            "the parameter-direction Jet seed step 3 ∂q/∂χ: max|table| {largest:.3e}, worst |FD − table| over h = 1e-2, \
             1e-3: {worst:.3e}"
        );
        assert!(
            largest > 1.0e-2,
            "vacuous χ gate: max|∂q/∂χ| = {largest:.3e}"
        );
        assert!(
            worst <= 1.0e-9,
            "∂q/∂χ is not the affine response: worst |FD − table| = {worst:.3e}"
        );
    }

    /// [`eeqbc2025_chi_adjoint`] is the χ table CONTRACTED with the adjoint:
    /// for a generic `λ` (every entry distinct, both signs) on caffeine (24
    /// atoms, so the constraint border and a dense `C` are both exercised),
    /// `Σ_i λ_i table[B][i]` from the `nat`-solve table and the one-solve
    /// adjoint agree to round-off. Bar, set before the run: 1e-11 of the
    /// largest contracted entry.
    #[test]
    fn eeqbc2025_chi_adjoint_is_the_contracted_table() {
        let parameters =
            crate::parameters::ParameterStore::from_path("data/parameters").expect("parameters");
        let molecule = crate::molecule::Molecule::from_xyz_file(
            "validation/oracle/parity_cases/caffeine.xyz",
            crate::molecule::CoordinateUnit::Angstrom,
        )
        .expect("caffeine");
        let input =
            crate::integrals::eeqbc2025_basis_input(&parameters, &molecule).expect("EEQ-BC input");
        let nat = input.numbers.len();
        let lambda: Vec<f64> = (0..nat)
            .map(|i| 0.3 * ((i as f64) * 0.71 + 0.2).sin() - 0.05 * (i % 3) as f64)
            .collect();
        let table = eeqbc2025_chi_derivatives(&input).expect("χ derivatives");
        let adjoint = eeqbc2025_chi_adjoint(&input, &lambda).expect("χ adjoint");
        assert_eq!(adjoint.len(), nat);
        let mut largest = 0.0_f64;
        let mut worst = 0.0_f64;
        for atom in 0..nat {
            let contracted: f64 = table[atom].iter().zip(&lambda).map(|(t, l)| t * l).sum();
            largest = largest.max(contracted.abs());
            worst = worst.max((contracted - adjoint[atom]).abs());
        }
        eprintln!(
            "NN-xTB performance EEQ-BC χ adjoint: max|λᵀ∂q/∂χ| {largest:.3e}, worst |table − adjoint| \
             {worst:.3e}"
        );
        assert!(largest > 1.0e-3, "vacuous χ-adjoint gate: {largest:.3e}");
        assert!(
            worst <= 1.0e-11 * largest,
            "the χ adjoint is not the contracted table: {worst:.3e} of {largest:.3e}"
        );
    }

    /// A periodic input is a typed refusal naming the stage (never a zero
    /// table that would look like a converged derivative).
    #[test]
    fn eeqbc2025_chi_derivatives_refuse_a_periodic_input() {
        let parameters =
            crate::parameters::ParameterStore::from_path("data/parameters").expect("parameters");
        let cell =
            crate::periodic::Lattice::new([[9.0, 0.0, 0.0], [0.0, 9.0, 0.0], [0.0, 0.0, 9.0]])
                .expect("cell");
        let molecule = crate::molecule::Molecule::from_xyz_file(
            "data/water.xyz",
            crate::molecule::CoordinateUnit::Angstrom,
        )
        .expect("water")
        .with_cell(cell);
        let input =
            crate::integrals::eeqbc2025_basis_input(&parameters, &molecule).expect("EEQ-BC input");
        assert!(input.cell.is_some(), "the fixture must carry its cell");
        let error = eeqbc2025_chi_derivatives(&input).expect_err("periodic input refused");
        assert!(
            matches!(&error, GxtbError::NotImplemented { stage, .. } if stage.starts_with("the parameter-direction Jet seed")),
            "{error}"
        );
    }

    #[test]
    fn eeqbc_sub_derivatives_match_finite_difference() {
        // `erf_count` and `cpair` are r-only; validate their 1st/2nd r-derivatives
        // against central finite differences (1st: h=1e-6; 2nd: h=1e-4 to limit
        // the ÷h² cancellation).
        let h1 = 1.0e-6;
        let h2 = 1.0e-4;
        for &(r, rc) in &[(2.0, 2.5), (3.2, 2.5), (1.6, 3.1)] {
            let fd1 = (erf_count(r + h1, rc) - erf_count(r - h1, rc)) / (2.0 * h1);
            assert!(
                (erf_count_deriv(r, rc) - fd1).abs() < 1.0e-8,
                "erf_count' r={r}: {} vs {fd1}",
                erf_count_deriv(r, rc)
            );
            let fd2 = (erf_count(r + h2, rc) - 2.0 * erf_count(r, rc) + erf_count(r - h2, rc))
                / (h2 * h2);
            assert!(
                (erf_count_deriv2(r, rc) - fd2).abs() < 1.0e-5,
                "erf_count'' r={r}: {} vs {fd2}",
                erf_count_deriv2(r, rc)
            );
        }
        for &(r, rvdw, ci, cj) in &[(3.0, 4.0, 2.0, 3.0), (2.6, 4.6, 1.5, 2.4)] {
            let fd1 = (cpair(r + h1, rvdw, ci, cj) - cpair(r - h1, rvdw, ci, cj)) / (2.0 * h1);
            assert!(
                (cpair_deriv(r, rvdw, ci, cj) - fd1).abs() < 1.0e-6,
                "cpair' r={r}: {} vs {fd1}",
                cpair_deriv(r, rvdw, ci, cj)
            );
            let fd2 = (cpair(r + h2, rvdw, ci, cj) - 2.0 * cpair(r, rvdw, ci, cj)
                + cpair(r - h2, rvdw, ci, cj))
                / (h2 * h2);
            assert!(
                (cpair_deriv2(r, rvdw, ci, cj) - fd2).abs() < 1.0e-4,
                "cpair'' r={r}: {} vs {fd2}",
                cpair_deriv2(r, rvdw, ci, cj)
            );
        }
    }

    #[test]
    fn electronegativity_origin_does_not_change_charge_or_its_adjoint() {
        let mut base = water_input();
        base.chi = vec![0.25, 0.5, 0.75];
        base.positions[1][0] += 0.125;
        base.total_charge = 0.375;
        let mut largest_former_defect = 0.0_f64;
        let mut largest_duality_defect = 0.0_f64;
        let direction = [1.0, -2.0, 1.0];
        let adjoint = [0.3, -0.4, 0.8];
        let (cn, qloc) = eeqbc_cn_qloc(&base, &base.positions);
        let (a, rhs) = assemble_eeqbc_system(&base, &base.positions, &cn, &qloc);
        let (_, _, old_a, old_rhs) = legacy::molecular_system(&base);
        let independent = solve_dense(old_a, old_rhs.clone()).unwrap();
        let solution = eeqbc2025_solve(&base).unwrap();
        let jacobian = eeqbc2025_chi_derivatives(&base).unwrap();
        let contracted = eeqbc2025_chi_adjoint(&base, &adjoint).unwrap();
        assert!((solution.lagrange_multiplier - independent[3]).abs() < 1.0e-14);
        for i in 0..3 {
            assert!((solution.charges[i] - independent[i]).abs() < 1.0e-14);
            assert!(jacobian[i].iter().sum::<f64>().abs() < 1.0e-14);
            assert!(jacobian.iter().map(|column| column[i]).sum::<f64>().abs() < 1.0e-14);
            let direct = adjoint
                .iter()
                .zip(&jacobian[i])
                .map(|(w, q)| w * q)
                .sum::<f64>();
            largest_duality_defect = largest_duality_defect.max((direct - contracted[i]).abs());
        }
        assert!(contracted.iter().sum::<f64>().abs() < 1.0e-14);
        let h = 2.0_f64.powi(-10);
        let at = |step: f64| {
            let mut input = base.clone();
            for (chi, delta) in input.chi.iter_mut().zip(direction) {
                *chi += step * delta;
            }
            eeqbc2025_solve(&input).unwrap().charges
        };
        let plus = at(h);
        let minus = at(-h);
        let mut max_derivative = 0.0_f64;
        for i in 0..3 {
            let finite_difference = (plus[i] - minus[i]) / (2.0 * h);
            let exact: f64 = jacobian
                .iter()
                .zip(direction)
                .map(|(column, d)| column[i] * d)
                .sum();
            assert!((finite_difference - exact).abs() < 3.0e-12);
            max_derivative = max_derivative.max(exact.abs());
        }
        assert!(max_derivative > 0.01);
        for offset in [2.0_f64.powi(20), -2.0_f64.powi(20)] {
            let mut input = base.clone();
            input.chi.iter_mut().for_each(|chi| *chi += offset);
            assert_eq!(
                (a.clone(), rhs.clone()),
                assemble_eeqbc_system(&input, &input.positions, &cn, &qloc)
            );
            let shifted = eeqbc2025_solve(&input).unwrap();
            assert_eq!(solution.charges, shifted.charges);
            assert_eq!(solution.lagrange_multiplier, shifted.lagrange_multiplier);
            assert_eq!(jacobian, eeqbc2025_chi_derivatives(&input).unwrap());
            assert_eq!(contracted, eeqbc2025_chi_adjoint(&input, &adjoint).unwrap());
            let (_, _, _, old_shifted_rhs) = legacy::molecular_system(&input);
            for (value, original) in old_shifted_rhs.iter().zip(&old_rhs) {
                largest_former_defect = largest_former_defect.max((value - original).abs());
            }
            let lattice = crate::periodic::Lattice::new([
                [12.0, 0.0, 0.0],
                [0.6, 12.0, 0.0],
                [-0.4, 0.3, 12.0],
            ])
            .unwrap();
            let mut periodic_base = base.clone();
            periodic_base.cell = Some(lattice.clone());
            input.cell = Some(lattice);
            let unshifted_periodic = eeqbc2025_solve(&periodic_base).unwrap();
            let shifted_periodic = eeqbc2025_solve(&input).unwrap();
            assert_eq!(unshifted_periodic.charges, shifted_periodic.charges);
            assert_eq!(
                unshifted_periodic.lagrange_multiplier,
                shifted_periodic.lagrange_multiplier
            );
        }
        assert!(largest_duality_defect < 1.0e-14);
        eprintln!(
            "Former RHS shift defect {largest_former_defect:.3e}, adjoint duality error {largest_duality_defect:.3e}, nonuniform response {max_derivative:.3e}"
        );
    }

    #[test]
    fn screened_coulomb_derivatives_follow_the_regular_small_radius_series() {
        type J = crate::jet::Jet<2, 2, 6>;
        let mut error = [0.0_f64; 6];
        let mut former_jet_error = 0.0_f64;
        for zeta in [0.25_f64, 1.0, 4.0] {
            let s = zeta * zeta;
            for exponent in [-4, -10, -20, -30] {
                let r = 2.0_f64.powi(exponent) / zeta;
                let x = r * r * s;
                let mut term = 1.0;
                let mut independent = [0.0; 6];
                for n in 0..20 {
                    let degree = f64::from(n);
                    let scale = std::f64::consts::FRAC_2_SQRT_PI * zeta * term;
                    independent[0] += scale;
                    independent[1] += scale * 2.0 * degree / r;
                    independent[2] += scale * 2.0 * degree * (2.0 * degree - 1.0) / (r * r);
                    independent[3] += scale * (degree + 0.5) / s;
                    independent[4] += scale * (degree + 0.5) * 2.0 * degree / (r * s);
                    independent[5] += scale * (degree + 0.5) * (degree - 0.5) / (s * s);
                    term *= -x * (2.0 * degree + 1.0) / ((degree + 1.0) * (2.0 * degree + 3.0));
                }
                let radial = J::variable(r, 0);
                let width = J::variable(s, 1);
                let from_jet = screened_coulomb_value(radial, width);
                let [dr, ds] = from_jet.gradient();
                let [[drr, drs], [_, dss]] = from_jet.hessian();
                let d = screened_coulomb_derivatives(r, s);
                let scales = [
                    zeta,
                    zeta.powi(2),
                    zeta.powi(3),
                    zeta.recip(),
                    1.0,
                    zeta.powi(-3),
                ];
                for values in [
                    [from_jet.value(), dr, drr, ds, drs, dss],
                    [d.g, d.g_r, d.g_rr, d.g_s, d.g_rs, d.g_ss],
                ] {
                    for i in 0..6 {
                        error[i] = error[i].max((values[i] - independent[i]).abs() / scales[i]);
                    }
                }
                let old_jet = (radial * radial * width).sqrt().erf() / radial;
                former_jet_error = former_jet_error
                    .max((old_jet.hessian()[0][0] - independent[2]).abs() / scales[2]);
            }
        }
        assert!(error[0] < 1.0e-13 && error[1..].iter().all(|&v| v < 1.0e-10));
        eprintln!(
            "Screened Coulomb scaled errors {error:?}, former Jet curvature error {former_jet_error:.3e}"
        );
    }

    #[test]
    fn screened_coulomb_partials_match_finite_difference() {
        // g(r, s) = erf(r√s)/r; validate all five partials against central
        // finite differences of the raw kernel over several (r, s) points.
        let g_val = |r: f64, s: f64| erf(r * s.sqrt()) / r;
        let h1 = 1.0e-6; // 1st-derivative step
        let h2 = 1.0e-4; // 2nd-derivative step (limits ÷h² cancellation)
        for &(r, s) in &[
            (2.3, 0.15),
            (1.4, 0.42),
            (3.7, 0.08),
            (2.0, 0.25),
            (1.1, 0.6),
        ] {
            let d = screened_coulomb_derivatives(r, s);
            // value
            assert!((d.g - g_val(r, s)).abs() < 1.0e-14, "g r={r} s={s}");
            // g_r
            let g_r_fd = (g_val(r + h1, s) - g_val(r - h1, s)) / (2.0 * h1);
            assert!(
                (d.g_r - g_r_fd).abs() < 1.0e-7,
                "g_r r={r} s={s}: {} vs {g_r_fd}",
                d.g_r
            );
            // g_s
            let g_s_fd = (g_val(r, s + h1) - g_val(r, s - h1)) / (2.0 * h1);
            assert!(
                (d.g_s - g_s_fd).abs() < 1.0e-7,
                "g_s r={r} s={s}: {} vs {g_s_fd}",
                d.g_s
            );
            // g_rr
            let g_rr_fd = (g_val(r + h2, s) - 2.0 * g_val(r, s) + g_val(r - h2, s)) / (h2 * h2);
            assert!(
                (d.g_rr - g_rr_fd).abs() < 1.0e-4,
                "g_rr r={r} s={s}: {} vs {g_rr_fd}",
                d.g_rr
            );
            // g_ss
            let g_ss_fd = (g_val(r, s + h2) - 2.0 * g_val(r, s) + g_val(r, s - h2)) / (h2 * h2);
            assert!(
                (d.g_ss - g_ss_fd).abs() < 1.0e-4,
                "g_ss r={r} s={s}: {} vs {g_ss_fd}",
                d.g_ss
            );
            // g_rs (4-corner mixed)
            let g_rs_fd = (g_val(r + h2, s + h2) - g_val(r + h2, s - h2) - g_val(r - h2, s + h2)
                + g_val(r - h2, s - h2))
                / (4.0 * h2 * h2);
            assert!(
                (d.g_rs - g_rs_fd).abs() < 1.0e-4,
                "g_rs r={r} s={s}: {} vs {g_rs_fd}",
                d.g_rs
            );
        }
    }

    /// Water EEQ-BC input (Angstrom→Bohr) with the reference-calibrated per-atom
    /// parameters — shared by the reference-charge and analytic-derivative tests.
    fn water_input() -> Eeqbc2025Input {
        let aatoau = 1.0 / 0.529_177_210_67;
        let ang = [
            [0.0, 0.0, 0.0],
            [0.758_602, 0.0, 0.504_284],
            [-0.758_602, 0.0, 0.504_284],
        ];
        let positions: Vec<[f64; 3]> = ang
            .iter()
            .map(|p| [p[0] * aatoau, p[1] * aatoau, p[2] * aatoau])
            .collect();
        Eeqbc2025Input {
            positions,
            numbers: vec![8, 1, 1],
            total_charge: 0.0,
            chi: vec![1.968_035_346, 1.519_149_906_6, 1.519_149_906_6],
            eta: vec![-0.563_896_771_6, 9.058_206_151_1, 9.058_206_151_1],
            rad: vec![0.253_104_215_5, 0.983_941_008_4, 0.983_941_008_4],
            kcnchi: vec![1.664_205_594_8, 4.496_830_253_8, 4.496_830_253_8],
            kqchi: vec![1.742_423_317_5, 1.330_353_112_5, 1.330_353_112_5],
            cap: vec![7.347_860_698_2, 2.521_627_619_6, 2.521_627_619_6],
            rvdw_scale: vec![1.08, 1.0, 1.0],
            rcov: vec![1.273_558_323_9, 0.543_683_945_1, 0.543_683_945_1],
            avg_cn: vec![0.871_81, 0.392_11, 0.392_11],
            cell: None,
        }
    }

    /// the generic EEQ-BC value path gate (design §1.2, §1.6(b)): every genericized EEQ-BC value
    /// kernel instantiated at `T = f64` is `to_bits`-identical to the verbatim
    /// pre-the generic EEQ-BC value path body on a fixed 1200+-point grid.
    #[test]
    fn kernel_bit_identity_against_legacy_bodies() {
        let mut compared = 0usize;
        let mut nontrivial = 0usize;
        // 60 distances x (8 CN radii + 6 capacitance pairs + 8 widths) plus 75
        // `distance` points = 1395 comparisons.
        for ir in 0..60 {
            let r = 0.35 + 0.24 * f64::from(ir);
            for irc in 0..8 {
                let rc = 1.1 + 0.37 * f64::from(irc);
                let new = erf_count::<f64>(r, rc);
                let old = legacy::erf_count(r, rc);
                assert_eq!(
                    new.to_bits(),
                    old.to_bits(),
                    "erf_count bits differ at r={r}, rc={rc}"
                );
                // The first Jet slice <-> the generic EEQ-BC value path reconciliation: the EEQ-BC counting function is
                // the first Jet slice `coordination::d4_erf_count` at
                // `(steepness, exponent) = (cn_exp, norm_exp)` BIT FOR BIT
                // (`(-k)*x/d` and `-(k*x/d)` differ only by an exact sign
                // flip), so the two stages cannot drift apart unnoticed. The
                // EEQ-BC body is nonetheless kept here: it is the one the
                // bit-parity snapshots exercise, and coupling the charge model
                // to another module's kernel would make that guarantee
                // non-local.
                let s2 =
                    crate::coordination::d4_erf_count::<f64>(r, rc, EEQBC_CN_EXP, EEQBC_NORM_EXP);
                assert_eq!(
                    new.to_bits(),
                    s2.to_bits(),
                    "erf_count differs from coordination::d4_erf_count at r={r}, rc={rc}"
                );
                compared += 1;
                if new > 1.0e-8 && new < 1.0 - 1.0e-8 {
                    nontrivial += 1;
                }
            }
            for &(rvdw, ci, cj) in &[
                (2.1768, 7.3478, 2.5216),
                (2.4817, 7.3478, 7.3478),
                (2.1823, 2.5216, 2.5216),
                (4.0, 1.5, 2.4),
                (3.3, 0.8, 9.1),
                (5.2, 3.1, 0.6),
            ] {
                let new = cpair::<f64>(r, rvdw, ci, cj);
                let old = legacy::cpair(r, rvdw, ci, cj);
                assert_eq!(
                    new.to_bits(),
                    old.to_bits(),
                    "cpair bits differ at r={r}, rvdw={rvdw}"
                );
                compared += 1;
                if new.abs() > 1.0e-8 {
                    nontrivial += 1;
                }
            }
            for &gam2 in &[0.08_f64, 0.15, 0.25, 0.42, 0.6, 1.7, 3.4, 9.8] {
                let new = screened_coulomb_value::<f64>(r, gam2);
                let old = legacy::screened_coulomb_value(r, gam2);
                if r * r * gam2 < GAUSSIAN_ERF_SERIES_LIMIT {
                    assert!((new - old).abs() < 4.0 * f64::EPSILON * old.abs());
                } else {
                    assert_eq!(
                        new.to_bits(),
                        old.to_bits(),
                        "screened_coulomb_value bits differ at r={r}, s={gam2}"
                    );
                }
                compared += 1;
                if new.abs() > 1.0e-8 {
                    nontrivial += 1;
                }
            }
        }
        // `distance` on a fixed set of displaced water geometries.
        let base = water_input().positions;
        for step in 0..25 {
            let shift = -0.6 + 0.05 * f64::from(step);
            let mut positions = base.clone();
            positions[1][0] += shift;
            positions[2][2] -= 0.5 * shift;
            for i in 0..3 {
                for j in 0..i {
                    let new = distance::<f64>(&positions, i, j);
                    let old = legacy::distance(&positions, i, j);
                    assert_eq!(new.to_bits(), old.to_bits(), "distance bits differ");
                    compared += 1;
                    nontrivial += 1;
                }
            }
        }
        assert!(
            compared >= 1000 && nontrivial >= 500,
            "the generic EEQ-BC value path kernel bit-identity grid too small: {compared} comparisons, {nontrivial} non-trivial"
        );
        println!(
            "the generic EEQ-BC value path kernel bit identity: {compared} comparisons, {nontrivial} non-trivial"
        );
    }

    /// The operator and descriptors retain the legacy operation order.
    /// The gauge-invariant RHS and solve agree within ordinary roundoff.
    #[test]
    fn assembly_matches_the_legacy_molecular_and_periodic_systems() {
        use crate::periodic::Lattice;
        let base = water_input();
        let mut compared = 0usize;
        for step in 0..7 {
            let shift = -0.3 + 0.1 * f64::from(step);
            let mut input = base.clone();
            input.positions[1][0] += shift;
            input.positions[2][2] -= 0.5 * shift;
            input.total_charge = 0.25 * f64::from(step) - 0.75;

            let (cn, qloc) = eeqbc_cn_qloc::<f64>(&input, &input.positions);
            let (amat, xvec) = assemble_eeqbc_system::<f64>(&input, &input.positions, &cn, &qloc);
            let (cn_old, qloc_old, amat_old, xvec_old) = legacy::molecular_system(&input);
            for i in 0..cn.len() {
                assert_eq!(cn[i].to_bits(), cn_old[i].to_bits(), "cn[{i}] bits differ");
                assert_eq!(
                    qloc[i].to_bits(),
                    qloc_old[i].to_bits(),
                    "qloc[{i}] bits differ"
                );
                compared += 2;
            }
            for i in 0..xvec.len() {
                assert!((xvec[i] - xvec_old[i]).abs() < 2.0e-14, "xvec[{i}]");
                compared += 1;
                for j in 0..xvec.len() {
                    assert_eq!(
                        amat[i][j].to_bits(),
                        amat_old[i][j].to_bits(),
                        "amat[{i}][{j}] bits differ"
                    );
                    compared += 1;
                }
            }
            // Compare to the independent legacy solve at the physical charge scale.
            let production = eeqbc2025_solve(&input).unwrap();
            let reference = solve_dense(amat_old, xvec_old).unwrap();
            for i in 0..cn.len() {
                assert!(
                    (production.charges[i] - reference[i]).abs() < 2.0e-14,
                    "production charge[{i}]"
                );
                compared += 1;
            }

            // Periodic fold.
            let mut crystal = input.clone();
            crystal.cell = Some(
                Lattice::new([[12.0, 0.0, 0.0], [0.6, 12.0, 0.0], [-0.4, 0.3, 12.0]]).unwrap(),
            );
            let images = eeqbc_periodic_images(&crystal).unwrap();
            let ptranslations = eeqbc_image_translations(&images);
            let (pcn, pqloc) = periodic_eeqbc_cn_qloc::<f64>(
                &crystal,
                &crystal.positions,
                &images,
                &ptranslations,
            );
            let (pamat, pxvec) = assemble_periodic_eeqbc_system::<f64>(
                &crystal,
                &crystal.positions,
                &images,
                &ptranslations,
                &pcn,
                &pqloc,
            );
            let (pcn_old, pqloc_old, _radv, _cmat, _inc, pamat_old, _xtmp, pxvec_old) =
                legacy::periodic_system(&crystal, &images);
            for i in 0..pcn.len() {
                assert_eq!(
                    pcn[i].to_bits(),
                    pcn_old[i].to_bits(),
                    "periodic cn[{i}] bits differ"
                );
                assert_eq!(
                    pqloc[i].to_bits(),
                    pqloc_old[i].to_bits(),
                    "periodic qloc[{i}] bits differ"
                );
                compared += 2;
            }
            for i in 0..pxvec.len() {
                assert!(
                    (pxvec[i] - pxvec_old[i]).abs() < 2.0e-14,
                    "periodic xvec[{i}]"
                );
                compared += 1;
                for j in 0..pxvec.len() {
                    assert_eq!(
                        pamat[i][j].to_bits(),
                        pamat_old[i][j].to_bits(),
                        "periodic amat[{i}][{j}] bits differ"
                    );
                    compared += 1;
                }
            }
            let periodic_production = eeqbc2025_solve(&crystal).unwrap();
            let periodic_reference = solve_dense(pamat_old, pxvec_old).unwrap();
            for i in 0..pcn.len() {
                assert!(
                    (periodic_production.charges[i] - periodic_reference[i]).abs() < 2.0e-14,
                    "periodic production charge[{i}]"
                );
                compared += 1;
            }
        }
        assert!(
            compared > 200,
            "the molecular and periodic assembly gate is too small"
        );
        println!("EEQ-BC legacy assembly comparison: {compared} comparisons");
    }

    /// PBC Phase 7 gate: the periodic EEQ-BC charge derivatives (implicit
    /// differentiation of the folded solve, incl. the CN/qloc/radv chains
    /// and the self-image gam2 response) match central FD of the production
    /// periodic solve on a compact crystal where images genuinely interact.
    #[test]
    fn periodic_eeqbc_charge_derivatives_match_finite_differences() {
        use crate::periodic::Lattice;
        let mut crystal = water_input();
        let a = 12.0;
        crystal.cell = Some(Lattice::new([[a, 0.0, 0.0], [0.6, a, 0.0], [-0.4, 0.3, a]]).unwrap());
        let nat = crystal.numbers.len();

        let (q_a, q_ab) = eeqbc2025_charge_derivatives_analytic(&crystal, false).unwrap();
        assert!(q_ab.is_empty());
        assert_eq!(q_a.len(), nat);

        let step = 1.0e-6;
        for component in 0..3 * nat {
            let mut plus = crystal.clone();
            let mut minus = crystal.clone();
            plus.positions[component / 3][component % 3] += step;
            minus.positions[component / 3][component % 3] -= step;
            let q_plus = eeqbc2025_solve(&plus).unwrap().charges;
            let q_minus = eeqbc2025_solve(&minus).unwrap().charges;
            for i in 0..nat {
                let fd = (q_plus[i] - q_minus[i]) / (2.0 * step);
                assert!(
                    (q_a[i][component] - fd).abs() < 1.0e-7,
                    "periodic EEQ dq mismatch at atom {i}, component {component}: \
                     analytic {} vs FD {fd}",
                    q_a[i][component]
                );
            }
        }
        // Non-vacuous: the derivatives must carry real magnitude.
        let max_dq = q_a
            .iter()
            .flat_map(|row| row.iter())
            .map(|v| v.abs())
            .fold(0.0_f64, f64::max);
        assert!(
            max_dq > 1.0e-3,
            "periodic EEQ derivatives vacuous: {max_dq:.3e}"
        );
    }

    /// the periodic Γ Hessian eeq_second FOUNDATION gate: the PERIODIC EEQ-BC charge SECOND
    /// derivatives (image-summed twice-implicit differentiation of the folded
    /// solve, self-image γ²(radv) chain included) match a central FD of the
    /// ANALYTIC periodic first derivatives — a tighter reference than a
    /// double-FD of the charges. Also pins symmetry `q_ab = q_ba` (exact by
    /// construction) and non-vacuousness.
    #[test]
    fn periodic_eeqbc_charge_second_derivatives_match_finite_differences() {
        use crate::periodic::Lattice;
        let mut crystal = water_input();
        let a = 12.0;
        crystal.cell = Some(Lattice::new([[a, 0.0, 0.0], [0.6, a, 0.0], [-0.4, 0.3, a]]).unwrap());
        let nat = crystal.numbers.len();
        let ndof = 3 * nat;

        let (q_a, q_ab) = eeqbc2025_charge_derivatives_analytic(&crystal, true).unwrap();
        assert_eq!(q_ab.len(), nat);

        // The analytic first derivatives must be unchanged by the second-stage
        // dispatch (same shared first stage).
        let (q_a_only, empty) = eeqbc2025_charge_derivatives_analytic(&crystal, false).unwrap();
        assert!(empty.is_empty());
        for i in 0..nat {
            for c in 0..ndof {
                assert!(
                    (q_a[i][c] - q_a_only[i][c]).abs() < 1.0e-14,
                    "first-derivative mismatch between stages at ({i},{c})"
                );
            }
        }

        let step = 1.0e-5;
        let mut max_dev = 0.0_f64;
        let mut max_q2 = 0.0_f64;
        for b in 0..ndof {
            let mut plus = crystal.clone();
            let mut minus = crystal.clone();
            plus.positions[b / 3][b % 3] += step;
            minus.positions[b / 3][b % 3] -= step;
            let (qa_plus, _) = eeqbc2025_charge_derivatives_analytic(&plus, false).unwrap();
            let (qa_minus, _) = eeqbc2025_charge_derivatives_analytic(&minus, false).unwrap();
            for i in 0..nat {
                for c in 0..ndof {
                    let fd = (qa_plus[i][c] - qa_minus[i][c]) / (2.0 * step);
                    max_dev = max_dev.max((q_ab[i][c][b] - fd).abs());
                    max_q2 = max_q2.max(q_ab[i][c][b].abs());
                }
            }
        }
        eprintln!("PERIODIC_EEQ_Q2 max dev = {max_dev:.3e} e/bohr^2, max |q_ab| = {max_q2:.3e}");
        assert!(
            max_dev < 1.0e-7,
            "periodic EEQ d2q mismatch: max dev {max_dev:.3e} e/bohr^2"
        );
        assert!(
            max_q2 > 1.0e-4,
            "periodic EEQ second derivatives vacuous: {max_q2:.3e}"
        );
    }

    /// PBC analytic-stress FOUNDATION gate: the periodic EEQ-BC charge STRAIN
    /// derivatives (`eeqbc2025_charge_strain_derivatives_periodic`, implicit
    /// differentiation of the folded solve with the self-image virial terms the
    /// Cartesian derivative omits) match central FD of the production periodic
    /// solve under a single-component strain (positions AND cell strained,
    /// images regenerated — the `cpair` bond capacitance is ~0 at the 40-bohr
    /// cutoff so the regenerated-image FD is kink-free). Compact crystal ⇒
    /// images genuinely interact.
    #[test]
    fn periodic_eeqbc_charge_strain_derivatives_match_finite_differences() {
        use crate::periodic::Lattice;
        let base_rows = [[12.0, 0.0, 0.0], [0.6, 12.0, 0.0], [-0.4, 0.3, 12.0]];
        let mut crystal = water_input();
        crystal.cell = Some(Lattice::new(base_rows).unwrap());
        let nat = crystal.numbers.len();
        let base_positions = crystal.positions.clone();

        let analytic = eeqbc2025_charge_strain_derivatives_periodic(&crystal).unwrap();
        assert_eq!(analytic.len(), nat);

        let strain_apply = |eps: [[f64; 3]; 3], v: [f64; 3]| -> [f64; 3] {
            let mut o = v;
            for (aa, oi) in o.iter_mut().enumerate() {
                for (bb, &vb) in v.iter().enumerate() {
                    *oi += eps[aa][bb] * vb;
                }
            }
            o
        };
        let charges_at = |eps: [[f64; 3]; 3]| -> Vec<f64> {
            let mut inp = crystal.clone();
            inp.positions = base_positions
                .iter()
                .map(|&p| strain_apply(eps, p))
                .collect();
            inp.cell = Some(
                Lattice::new([
                    strain_apply(eps, base_rows[0]),
                    strain_apply(eps, base_rows[1]),
                    strain_apply(eps, base_rows[2]),
                ])
                .unwrap(),
            );
            eeqbc2025_solve(&inp).unwrap().charges
        };
        let step = 1.0e-6;
        for a_ax in 0..3 {
            for b_ax in 0..3 {
                let mut ep = [[0.0; 3]; 3];
                let mut em = [[0.0; 3]; 3];
                ep[a_ax][b_ax] = step;
                em[a_ax][b_ax] = -step;
                let qp = charges_at(ep);
                let qm = charges_at(em);
                for i in 0..nat {
                    let fd = (qp[i] - qm[i]) / (2.0 * step);
                    let a = analytic[i][a_ax][b_ax];
                    assert!(
                        (a - fd).abs() < 1.0e-7,
                        "periodic EEQ dq/dε mismatch atom {i} ({a_ax},{b_ax}): \
                         analytic {a} vs FD {fd}"
                    );
                }
            }
        }
        let max_dq = analytic
            .iter()
            .flat_map(|m| m.iter().flat_map(|row| row.iter()))
            .map(|v| v.abs())
            .fold(0.0_f64, f64::max);
        assert!(max_dq > 1.0e-3, "vacuous: {max_dq:.3e}");
    }

    /// **The parameter-direction frozen-Fock derivatives EEQ-BC gate.** `d²q/dε²`
    /// (`eeqbc2025_charge_strain_second_derivatives_periodic`, the
    /// `JetLinearSolve` implicit-function chain over Jet-valued positions AND
    /// Jet-valued image translations) contracted with `ε ⊗ ε`, against the
    /// Richardson-extrapolated SECOND central difference of the PRODUCTION
    /// periodic solve along that strain. The reference is `eeqbc2025_solve` at
    /// strained geometries — positions and cell both strained, images
    /// regenerated — so it knows nothing about the Jet route.
    ///
    /// Four directions, the last ASYMMETRIC so that every off-diagonal pair
    /// `[α][β][γ][δ]` enters: a table that only got the `(ab) = (cd)` diagonal
    /// right would pass the first three and fail the fourth. The first-order
    /// gate above proves the same object's order-1 coefficient, so a
    /// disagreement here is a genuine second-order one.
    #[test]
    fn periodic_eeqbc_charge_strain_second_derivatives_match_finite_differences() {
        use crate::jet::gates::{RATIO_MAX, RATIO_MIN};
        use crate::periodic::Lattice;
        let base_rows = [[12.0, 0.0, 0.0], [0.6, 12.0, 0.0], [-0.4, 0.3, 12.0]];
        let mut crystal = water_input();
        crystal.cell = Some(Lattice::new(base_rows).unwrap());
        let nat = crystal.numbers.len();
        let base_positions = crystal.positions.clone();

        let second = eeqbc2025_charge_strain_second_derivatives_periodic(&crystal).unwrap();
        assert_eq!(second.len(), nat);

        let strain_apply = |eps: [[f64; 3]; 3], v: [f64; 3]| -> [f64; 3] {
            let mut o = v;
            for (aa, oi) in o.iter_mut().enumerate() {
                for (bb, &vb) in v.iter().enumerate() {
                    *oi += eps[aa][bb] * vb;
                }
            }
            o
        };
        let charges_at = |eps: [[f64; 3]; 3]| -> Vec<f64> {
            let mut inp = crystal.clone();
            inp.positions = base_positions
                .iter()
                .map(|&p| strain_apply(eps, p))
                .collect();
            inp.cell = Some(
                Lattice::new([
                    strain_apply(eps, base_rows[0]),
                    strain_apply(eps, base_rows[1]),
                    strain_apply(eps, base_rows[2]),
                ])
                .unwrap(),
            );
            eeqbc2025_solve(&inp).unwrap().charges
        };
        let base = charges_at([[0.0; 3]; 3]);

        let directions: [[[f64; 3]; 3]; 4] = [
            [[1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
            [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 1.0]],
            [[0.0, 0.5, 0.0], [0.5, 0.0, 0.0], [0.0, 0.0, 0.0]],
            [[0.3, -0.7, 0.2], [0.4, 0.1, -0.5], [-0.6, 0.25, 0.35]],
        ];
        let mut worst = 0.0_f64;
        let mut worst_ratio = 0.0_f64;
        let mut scale = 0.0_f64;
        for (index, direction) in directions.iter().enumerate() {
            let mut analytic = vec![0.0; nat];
            for (atom, value) in analytic.iter_mut().enumerate() {
                for a in 0..3 {
                    for b in 0..3 {
                        for c in 0..3 {
                            for d in 0..3 {
                                *value +=
                                    direction[a][b] * direction[c][d] * second[atom][a][b][c][d];
                            }
                        }
                    }
                }
                scale = scale.max(value.abs());
            }
            let curvature = |h: f64| -> Vec<f64> {
                let plus = charges_at(direction.map(|row| row.map(|v| h * v)));
                let minus = charges_at(direction.map(|row| row.map(|v| -h * v)));
                (0..nat)
                    .map(|i| (plus[i] - 2.0 * base[i] + minus[i]) / (h * h))
                    .collect()
            };
            let d = [curvature(4.0e-3), curvature(2.0e-3), curvature(1.0e-3)];
            for atom in 0..nat {
                let richardson = (4.0 * d[1][atom] - d[0][atom]) / 3.0;
                if (d[1][atom] - d[2][atom]).abs() > 1.0e-8 {
                    let ratio = (d[0][atom] - d[1][atom]) / (d[1][atom] - d[2][atom]);
                    worst_ratio = worst_ratio.max((ratio - 4.0).abs());
                    assert!(
                        (RATIO_MIN..=RATIO_MAX).contains(&ratio),
                        "direction {index} atom {atom}: Richardson ratio {ratio:.3} outside \
                         [{RATIO_MIN}, {RATIO_MAX}]"
                    );
                }
                worst = worst.max((analytic[atom] - richardson).abs());
            }
        }
        eprintln!(
            "parameter-direction frozen-Fock derivatives EEQ-BC gate: d²q/dε² vs second-difference Richardson, worst {worst:.3e} \
             (curvature scale {scale:.3e}, worst |ratio − 4| = {worst_ratio:.3})"
        );
        assert!(scale > 1.0e-3, "vacuous d²q/dε² ({scale:.3e})");
        assert!(
            worst <= 1.0e-6,
            "d²q/dε² deviates from the FD curvature by {worst:.3e}"
        );
    }

    /// Periodic EEQ-BC gates: supercell invariance of the folded solve and
    /// the molecular limit in a huge box (periodic/THEORY.md §5, §9).
    #[test]
    fn periodic_eeqbc_supercell_invariance_and_molecular_limit() {
        use crate::periodic::Lattice;

        // Molecular limit: water in a 200-bohr box == molecular solve.
        let molecular = water_input();
        let reference = eeqbc2025_solve(&molecular).unwrap();
        let mut boxed = molecular.clone();
        boxed.cell =
            Some(Lattice::new([[200.0, 0.0, 0.0], [0.0, 200.0, 0.0], [0.0, 0.0, 200.0]]).unwrap());
        let periodic = eeqbc2025_solve(&boxed).unwrap();
        for (a, b) in reference.charges.iter().zip(periodic.charges.iter()) {
            assert!((a - b).abs() < 1.0e-12, "molecular limit: {a} vs {b}");
        }

        // Supercell invariance: a compact periodic water crystal (a = 12 bohr
        // cubic, images DO interact) doubled along x.
        let mut crystal = molecular.clone();
        let a = 12.0;
        crystal.cell = Some(Lattice::new([[a, 0.0, 0.0], [0.0, a, 0.0], [0.0, 0.0, a]]).unwrap());
        let unit = eeqbc2025_solve(&crystal).unwrap();
        // Interaction with images must actually matter for the gate to test it.
        assert!(
            (unit.charges[0] - reference.charges[0]).abs() > 1.0e-8,
            "crystal too dilute for a meaningful supercell gate"
        );

        let mut doubled = crystal.clone();
        doubled.cell =
            Some(Lattice::new([[2.0 * a, 0.0, 0.0], [0.0, a, 0.0], [0.0, 0.0, a]]).unwrap());
        for i in 0..3 {
            doubled.positions.push([
                crystal.positions[i][0] + a,
                crystal.positions[i][1],
                crystal.positions[i][2],
            ]);
            doubled.numbers.push(crystal.numbers[i]);
            doubled.chi.push(crystal.chi[i]);
            doubled.eta.push(crystal.eta[i]);
            doubled.rad.push(crystal.rad[i]);
            doubled.kcnchi.push(crystal.kcnchi[i]);
            doubled.kqchi.push(crystal.kqchi[i]);
            doubled.cap.push(crystal.cap[i]);
            doubled.rvdw_scale.push(crystal.rvdw_scale[i]);
            doubled.rcov.push(crystal.rcov[i]);
            doubled.avg_cn.push(crystal.avg_cn[i]);
        }
        let super_solution = eeqbc2025_solve(&doubled).unwrap();
        for i in 0..3 {
            assert!(
                (super_solution.charges[i] - unit.charges[i]).abs() < 1.0e-10,
                "supercell charge differs from unit cell at atom {i}: {} vs {}",
                super_solution.charges[i],
                unit.charges[i]
            );
            assert!(
                (super_solution.charges[i] - super_solution.charges[i + 3]).abs() < 1.0e-10,
                "replica charges differ at atom {i}"
            );
            assert!(
                (super_solution.cn[i] - unit.cn[i]).abs() < 1.0e-10,
                "supercell CN differs at atom {i}"
            );
        }
    }

    #[test]
    fn analytic_charge_derivatives_match_finite_difference() {
        let input = water_input();
        let nat = input.numbers.len();
        let ndof = 3 * nat;
        let (q_a, q_ab) = eeqbc2025_charge_derivatives_analytic(&input, true).unwrap();

        // Solve charges at displaced geometry (all element params held fixed).
        let solve_at = |disp: &[[f64; 3]]| -> Vec<f64> {
            let mut inp = input.clone();
            inp.positions = disp.to_vec();
            eeqbc2025_solve(&inp).unwrap().charges
        };
        let base = input.positions.clone();
        let bump = |a: usize, s: f64| -> Vec<[f64; 3]> {
            let mut p = base.clone();
            p[a / 3][a % 3] += s;
            p
        };
        let bump2 = |a: usize, sa: f64, b: usize, sb: f64| -> Vec<[f64; 3]> {
            let mut p = base.clone();
            p[a / 3][a % 3] += sa;
            p[b / 3][b % 3] += sb;
            p
        };

        // First derivatives: central 3-point over every (atom i, DOF a).
        let h1 = 1.0e-5;
        for a in 0..ndof {
            let fp = solve_at(&bump(a, h1));
            let fm = solve_at(&bump(a, -h1));
            for i in 0..nat {
                let fd = (fp[i] - fm[i]) / (2.0 * h1);
                assert!(
                    (q_a[i][a] - fd).abs() < 1.0e-7,
                    "q_a[{i}][{a}]: analytic {} vs fd {fd}",
                    q_a[i][a]
                );
            }
        }

        // Second derivatives over every (i, a, b): diagonal 3-point, mixed 4-corner.
        let h2 = 1.0e-4;
        let f0 = solve_at(&base);
        for a in 0..ndof {
            // diagonal a == b
            let fp = solve_at(&bump(a, h2));
            let fm = solve_at(&bump(a, -h2));
            for i in 0..nat {
                let fd = (fp[i] - 2.0 * f0[i] + fm[i]) / (h2 * h2);
                assert!(
                    (q_ab[i][a][a] - fd).abs() < 2.0e-4,
                    "q_ab[{i}][{a}][{a}] diag: analytic {} vs fd {fd}",
                    q_ab[i][a][a]
                );
            }
            for b in (a + 1)..ndof {
                let fpp = solve_at(&bump2(a, h2, b, h2));
                let fpm = solve_at(&bump2(a, h2, b, -h2));
                let fmp = solve_at(&bump2(a, -h2, b, h2));
                let fmm = solve_at(&bump2(a, -h2, b, -h2));
                for i in 0..nat {
                    let fd = (fpp[i] - fpm[i] - fmp[i] + fmm[i]) / (4.0 * h2 * h2);
                    assert!(
                        (q_ab[i][a][b] - fd).abs() < 2.0e-4,
                        "q_ab[{i}][{a}][{b}] mixed: analytic {} vs fd {fd}",
                        q_ab[i][a][b]
                    );
                }
            }
        }
    }

    #[test]
    fn vdw_pair_indices_match_table() {
        // H-H, O-H, O-O literal Angstrom radii from the D3 table.
        assert!((eeqbc_vdw_rad_pair(1, 1) - 2.1823).abs() < 1.0e-9);
        assert!((eeqbc_vdw_rad_pair(8, 1) - 2.1768).abs() < 1.0e-9);
        assert!((eeqbc_vdw_rad_pair(1, 8) - 2.1768).abs() < 1.0e-9);
        assert!((eeqbc_vdw_rad_pair(8, 8) - 2.4817).abs() < 1.0e-9);
        // Zero names no element, alone or in a pair.
        for z in 0..=u8::MAX {
            assert_eq!(eeqbc_vdw_rad_pair(0, z), 0.0);
            assert_eq!(eeqbc_vdw_rad_pair(z, 0), 0.0);
        }
    }

    #[test]
    fn en_normalized_water_atoms() {
        assert!((eeqbc_en_normalized(1) - 2.20 / 3.98).abs() < 1.0e-12);
        assert!((eeqbc_en_normalized(8) - 3.44 / 3.98).abs() < 1.0e-12);
    }

    #[test]
    fn water_charges_match_eeqbc2025_reference() {
        // Water geometry (Angstrom) -> Bohr.
        let aatoau = 1.0 / 0.529_177_210_67;
        let ang = [
            [0.0, 0.0, 0.0],
            [0.758_602, 0.0, 0.504_284],
            [-0.758_602, 0.0, 0.504_284],
        ];
        let positions: Vec<[f64; 3]> = ang
            .iter()
            .map(|p| [p[0] * aatoau, p[1] * aatoau, p[2] * aatoau])
            .collect();
        // Reference-calibrated EEQ-BC parameters for O (Z=8) and H (Z=1).
        let input = Eeqbc2025Input {
            positions,
            numbers: vec![8, 1, 1],
            total_charge: 0.0,
            chi: vec![1.968_035_346, 1.519_149_906_6, 1.519_149_906_6],
            eta: vec![-0.563_896_771_6, 9.058_206_151_1, 9.058_206_151_1],
            rad: vec![0.253_104_215_5, 0.983_941_008_4, 0.983_941_008_4],
            kcnchi: vec![1.664_205_594_8, 4.496_830_253_8, 4.496_830_253_8],
            kqchi: vec![1.742_423_317_5, 1.330_353_112_5, 1.330_353_112_5],
            cap: vec![7.347_860_698_2, 2.521_627_619_6, 2.521_627_619_6],
            rvdw_scale: vec![1.08, 1.0, 1.0],
            rcov: vec![1.273_558_323_9, 0.543_683_945_1, 0.543_683_945_1],
            avg_cn: vec![0.871_81, 0.392_11, 0.392_11],
            cell: None,
        };
        let sol = eeqbc2025_solve(&input).unwrap();
        // Matches the reference qeff input when the rvdw build applies
        // 0.5 * (scale_i + scale_j):
        // O = -0.3334185523, H = +0.1667092761.
        assert!(
            (sol.charges[0] - (-0.333_418_552_277_1)).abs() < 2.0e-10,
            "O charge {}",
            sol.charges[0]
        );
        assert!((sol.charges[1] - 0.166_709_276_138_55).abs() < 2.0e-10);
        assert!((sol.charges[1] - sol.charges[2]).abs() < 1.0e-10);
        assert!((sol.charges.iter().sum::<f64>()).abs() < 1.0e-10);
    }
}
