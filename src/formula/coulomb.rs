// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! The nuclear-attraction integral family of design §8.3 (plan NMR integral families): the
//! Boys function, the McMurchie–Davidson Hermite machinery, and the
//! one-electron operators that NMR `σ` (PSO/DSO), `J_NN'` (FC/SD/PSO/DSO) and
//! the hyperfine dipolar tensor all need.
//!
//! # What is here
//!
//! | object | operator | entry point |
//! |---|---|---|
//! | nuclear attraction | `1/r_N` | [`nuclear_attraction_matrix`] |
//! | nuclear field | `(r−R_N)_α / r_N³` | [`nuclear_field_matrices`] |
//! | field gradient | `∂_α∂_β (1/r_N)` | [`field_gradient_matrices`] |
//! | spin dipole (traceless) | `∂_α∂_β(1/r_N) + (4π/3)δ_αβ δ(r_N)` | [`spin_dipole_matrices`] |
//! | PSO | `(r_N × ∇)_α / r_N³` | [`pso_matrices`] |
//! | DSO | `[(r_ν·r_N)δ_αβ − r_{N,α} r_{ν,β}] / r_N³` | [`dso_matrices`] |
//! | DSO, pair-midpoint reference | `[(r_mid·r_N)δ_αβ − r_{N,α} r_{mid,β}] / r_N³` | [`dso_pair_midpoint_matrices`] (NMR shielding) |
//! | centre derivatives | `∂/∂R_μ`, `∂/∂R_ν`, `∂/∂R_N` of `1/r_N` | [`nuclear_attraction_center_derivatives`] |
//!
//! Every one of them is returned in the crate's AO basis — the same
//! metric-normalized real pure-spherical AOs the production overlap lives in,
//! built by contracting normalized Cartesian primitives
//! ([`crate::formula::overlap::cartesian_primitive_normalization`]) and
//! sandwiching the SINGLE crate transform
//! [`crate::formula::diatomic::cartesian_to_spherical_transform`]. No second
//! `m` ordering is defined here; [`ao_values_at_point`] is gated bit-identical
//! against the point-value machinery it shares that transform with.
//!
//! # The McMurchie–Davidson chain, and where the signs live
//!
//! With `p = a + b`, `P` the Gaussian product centre and `C = R_N`,
//!
//! ```text
//!   V(s) := (2π/p) Σ_{tuv} E_t^{i_x j_x} E_u^{i_y j_y} E_v^{i_z j_z} R_{t+s_x, u+s_y, v+s_z}
//! ```
//!
//! where `R_{tuv} = (∂/∂P_x)^t (∂/∂P_y)^u (∂/∂P_z)^v F_0(p|P−C|²)` is the
//! Hermite Coulomb integral built from `R^n_{000} = (−2p)^n F_n(p|P−C|²)`.
//! Because `R` depends on `P − C`, `∂/∂C_α = −∂/∂P_α`, so EVERY nuclear
//! derivative is an exact Hermite index shift — never a finite difference:
//!
//! ```text
//!   ⟨μ|1/r_N|ν⟩            = V(0)
//!   ∂/∂C_α ⟨μ|1/r_N|ν⟩     = −V(1_α)
//!   ∂²/∂C_α∂C_β ⟨…⟩        = +V(1_α+1_β)
//! ```
//!
//! **Sign of the field.** With `r_N := r − R_N`,
//! `∂/∂R_{N,α} (1/|r−R_N|) = +(r−R_N)_α/|r−R_N|³`, so the field operator IS the
//! `+∂/∂R_N` derivative (not `−∂/∂R_N`): both minus signs — the one from
//! `∇_r (1/r) = −r/r³` and the one from `∂/∂R_N = −∂/∂r` — cancel. The brief
//! this module was written from stated the opposite sign in passing; the
//! convention actually implemented is the one written above, and it is the one
//! the translation-invariance gate `∂_μ + ∂_ν + ∂_N = 0` forces (a flipped
//! nuclear leg misses that identity by twice the nuclear derivative).
//!
//! **Sign of the field gradient.** `∂_α∂_β` in the operator means the ELECTRON
//! coordinate. For a function of `r − R_N` the two electron derivatives equal
//! the two nuclear derivatives (`(−1)² = +1`), hence the `+V(1_α+1_β)` above.
//!
//! **The spin-dipole contact term** follows theory §13 / design §8.3:
//!
//! ```text
//!   ∂_α∂_β (1/r_N) = (3 r_{N,α} r_{N,β} − r_N² δ_αβ)/r_N⁵ − (4π/3) δ_αβ δ(r_N)
//!   SD_αβ          = ∂_α∂_β (1/r_N) + (4π/3) δ_αβ δ(r_N)
//! ```
//!
//! so [`spin_dipole_matrices`] ADDS `(4π/3) δ_αβ χ_μ(R_N) χ_ν(R_N)`. The sign
//! is pinned — not chosen — by the Laplace identity
//! `Σ_α ⟨μ|∂²_α(1/r_N)|ν⟩ = −4π χ_μ(R_N) χ_ν(R_N)`, gated in
//! `tests/coulomb_integrals.rs`.
//!
//! # Conventions that had to be chosen (and are therefore written down)
//!
//! * **DSO reference centre.** `r_ν` in the DSO operator is referenced to the
//!   KET SHELL centre `R_ν` (design §8.3: "referenced to the GIAO ket centre,
//!   then Hermitized"). The ket-referenced tensor is NOT symmetric under
//!   `μ ↔ ν`; [`DsoMatrices`] carries both the raw ket-referenced tensor and
//!   the Hermitized one, so the Hermitization can be shown to be non-vacuous
//!   instead of hiding a convention error.
//! * **Angular-momentum ceiling.** AO shells are refused above
//!   [`MAX_SHELL_ANGULAR_MOMENTUM`] `= 4` (the crate's upper `l`). The Hermite
//!   `E` tables internally go one unit higher
//!   ([`MAX_HERMITE_PRIMITIVE_ANGULAR`] `= 5`) because the ket derivative (PSO),
//!   the ket moment (DSO) and the bra/ket centre derivatives each raise ONE
//!   Cartesian power by one; the Hermite `R` order stays inside
//!   [`MAX_HERMITE_TOTAL_ORDER`] `= 11` and the Boys order inside
//!   [`MAX_BOYS_ORDER`] `= 12`.
//! * **`(r_N × ∇)`** in the PSO operator differentiates the KET.
//!
//! # Boys function
//!
//! See [`boys_function`] for the switch points (`x < 30` series + downward
//! recursion, `x ≥ 30` closed-form `F_0` + upward recursion) and the accuracy
//! argument.

use crate::error::{GxtbError, Result};
use crate::formula::diatomic::{
    cartesian_angular_tuples, cartesian_shell_size, cartesian_to_spherical_transform,
    spherical_shell_size,
};
use crate::formula::overlap::cartesian_primitive_normalization;
use crate::formula::special::erf;
use crate::integrals::{GeneratedScfOptions, ShellBasis};
use crate::matrix::Matrix;
use crate::molecule::Molecule;
use crate::parameters::ParameterStore;

// ---------------------------------------------------------------------------
// Ceilings
// ---------------------------------------------------------------------------

/// Highest AO shell angular momentum this family accepts (the crate's basis
/// limit). `l > 4` is a typed [`GxtbError::InvalidInput`], never a silent
/// truncation.
pub const MAX_SHELL_ANGULAR_MOMENTUM: usize = 4;

/// Highest per-axis Cartesian power the Hermite `E` tables accept.
///
/// One unit above [`MAX_SHELL_ANGULAR_MOMENTUM`]: the PSO ket derivative, the
/// DSO ket moment and the bra/ket centre derivatives each raise exactly one
/// Cartesian power by one. Nothing in this module raises BOTH centres at once,
/// so `i + j ≤ 2·4 + 1 = 9` always holds.
pub const MAX_HERMITE_PRIMITIVE_ANGULAR: usize = MAX_SHELL_ANGULAR_MOMENTUM + 1;

/// Highest total Hermite order `t + u + v` of `R_{tuv}` (design §8.3: `L ≤ 11`).
pub const MAX_HERMITE_TOTAL_ORDER: usize = 11;

/// Highest Boys order `m` (design §8.3: `m ≤ 12`).
pub const MAX_BOYS_ORDER: usize = 12;

// Four f Gaussians contribute twelve angular powers. Two nuclear
// derivatives can raise the total to fourteen in the ERI recurrence.
const MAX_ERI_BOYS_ORDER: usize = 14;

/// Below this `x` the Boys function uses the ascending series for the TOP
/// order plus downward recursion; at or above it, the closed-form `F_0` plus
/// upward recursion. See [`boys_function`].
pub const BOYS_SERIES_LIMIT: f64 = 30.0;

/// `(4π/3)`, the weight of the contact term that makes the spin-dipole
/// operator traceless (theory §13).
pub const SPIN_DIPOLE_CONTACT_WEIGHT: f64 = 4.0 * std::f64::consts::PI / 3.0;

// ---------------------------------------------------------------------------
// Boys function
// ---------------------------------------------------------------------------

/// The Boys function `F_m(x) = ∫₀¹ t^{2m} e^{−x t²} dt` for `m ≤`
/// [`MAX_BOYS_ORDER`] and `x ≥ 0`.
///
/// # Branches, and why the switch sits at `x = 30`
///
/// * **`x < 30` — ascending series for the TOP order, then DOWNWARD
///   recursion.** `F_m(x) = e^{−x} Σ_{k≥0} (2m−1)!! (2x)^k / (2m+2k+1)!!`.
///   Every term is positive, so there is no cancellation and the relative
///   error is `O(n_terms · ε)`; the worst case inside the branch
///   (`m = 12, x → 30`) needs ~90 terms with a largest term only ~13× the sum.
///   The ladder is then walked DOWN with
///   `F_{m−1} = (2x F_m + e^{−x})/(2m−1)`, which is unconditionally stable
///   (again a sum of positives).
/// * **`x ≥ 30` — closed-form `F_0` and UPWARD recursion.**
///   `F_0(x) = √π erf(√x)/(2√x)`; for `x ≥ 30` this is the asymptotic form
///   `√π/(2√x)` completed by the exponentially small tail
///   (`erfc(√30) ≈ 9.6e−15`), and beyond `x ≈ 36` it IS the asymptotic form to
///   the last bit. The ladder is then walked UP with
///   `F_{m+1} = ((2m+1) F_m − e^{−x})/(2x)`. That subtraction is benign
///   exactly here: at `x = 30` the subtrahend `e^{−x}` is `6.6e−5` of
///   `(2m+1)F_m` at the worst order `m = 11 → 12`, and it falls off
///   exponentially, so no digits are lost. (The pure asymptotic form WITHOUT
///   the upward ladder would be wrong by `1.1e−4` relative at `m = 12,
///   x = 30` — the neglected tail `∫₁^∞ t^{24} e^{−30t²} dt` — which is why the
///   large-`x` branch is built from `F_0` and not from the per-`m` asymptote.)
///
/// # Accuracy
///
/// Gated in `tests/coulomb_integrals.rs` against Romberg quadrature of the
/// defining integral, the closed forms `F_m(0) = 1/(2m+1)` and
/// `F_0(x) = √π erf(√x)/(2√x)`, and the exact ladder identity
/// `(2m+1) F_m(x) = 2x F_{m+1}(x) + e^{−x}` (which ties the upward and
/// downward recursions to each other).
pub fn boys_function(m: usize, x: f64) -> Result<f64> {
    let mut table = vec![0.0; m + 1];
    boys_function_table(m, x, &mut table)?;
    Ok(table[m])
}

/// `F_0(x) … F_{m_max}(x)` in one pass, written into `out[0..=m_max]`.
///
/// The whole ladder costs one series (or one `erf`) plus `m_max` recursion
/// steps, which is why every primitive pair evaluates it exactly once.
pub fn boys_function_table(m_max: usize, x: f64, out: &mut [f64]) -> Result<()> {
    if m_max > MAX_BOYS_ORDER {
        return Err(GxtbError::InvalidInput(format!(
            "Boys order m = {m_max} exceeds the supported maximum {MAX_BOYS_ORDER} (design §8.3)"
        )));
    }
    boys_function_table_for_order(m_max, x, out)
}

fn boys_function_table_for_order(m_max: usize, x: f64, out: &mut [f64]) -> Result<()> {
    if !(x >= 0.0) || !x.is_finite() {
        return Err(GxtbError::InvalidInput(format!(
            "Boys argument must be finite and non-negative, got {x}"
        )));
    }
    if out.len() < m_max + 1 {
        return Err(GxtbError::DimensionMismatch {
            context: "Boys function table".to_string(),
            expected: format!("{} entries", m_max + 1),
            actual: format!("{} entries", out.len()),
        });
    }
    let exp_minus_x = (-x).exp();
    if x < BOYS_SERIES_LIMIT {
        // Ascending series for the TOP order, then downward recursion.
        let mut term = 1.0 / (2 * m_max + 1) as f64;
        let mut sum = term;
        let two_x = 2.0 * x;
        let mut k = 1usize;
        loop {
            term *= two_x / ((2 * m_max + 2 * k + 1) as f64);
            sum += term;
            if term <= sum * 1.0e-18 {
                break;
            }
            k += 1;
            if k > 500 {
                return Err(GxtbError::InvalidInput(format!(
                    "Boys series did not converge for m = {m_max}, x = {x}"
                )));
            }
        }
        out[m_max] = sum * exp_minus_x;
        for m in (0..m_max).rev() {
            out[m] = (2.0 * x * out[m + 1] + exp_minus_x) / ((2 * m + 1) as f64);
        }
    } else {
        // Closed-form F_0 (= the asymptotic form plus its exponentially small
        // tail) and upward recursion.
        let root = x.sqrt();
        out[0] = 0.5 * (std::f64::consts::PI / x).sqrt() * erf(root);
        for m in 0..m_max {
            out[m + 1] = (((2 * m + 1) as f64) * out[m] - exp_minus_x) / (2.0 * x);
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Hermite expansion coefficients E^{ij}_t
// ---------------------------------------------------------------------------

/// The one-dimensional Hermite (McMurchie–Davidson) expansion coefficients
/// `E^{ij}_t`, `t = 0..=i+j`, for
/// `x_A^i x_B^j e^{−a x_A²} e^{−b x_B²} = Σ_t E^{ij}_t Λ_t(x_P)`.
///
/// `Λ_t = (∂/∂P_x)^t e^{−p x_P²}` with `p = a + b`. Built from
/// `E^{00}_0 = exp(−μ X_AB²)` (`μ = ab/p`) by the two standard upward
/// recursions
///
/// ```text
///   E^{i+1,j}_t = (1/2p) E^{ij}_{t−1} + X_PA E^{ij}_t + (t+1) E^{ij}_{t+1}
///   E^{i,j+1}_t = (1/2p) E^{ij}_{t−1} + X_PB E^{ij}_t + (t+1) E^{ij}_{t+1}
/// ```
///
/// Refuses `i` or `j` above [`MAX_HERMITE_PRIMITIVE_ANGULAR`] with a typed
/// [`GxtbError::InvalidInput`].
pub fn hermite_expansion_coefficients(
    i: usize,
    j: usize,
    exponent_a: f64,
    exponent_b: f64,
    center_a: f64,
    center_b: f64,
) -> Result<Vec<f64>> {
    let table = HermiteAxis::build(i, j, exponent_a, exponent_b, center_a, center_b)?;
    Ok((0..=i + j).map(|t| table.at(i, j, t)).collect())
}

/// One axis' `E^{ij}_t` table for a primitive pair, filled once for every
/// `(i, j)` up to the requested ceilings.
struct HermiteAxis {
    values: Vec<f64>,
    n_j: usize,
    n_t: usize,
}

impl HermiteAxis {
    fn build(
        i_max: usize,
        j_max: usize,
        exponent_a: f64,
        exponent_b: f64,
        center_a: f64,
        center_b: f64,
    ) -> Result<Self> {
        if i_max > MAX_HERMITE_PRIMITIVE_ANGULAR || j_max > MAX_HERMITE_PRIMITIVE_ANGULAR {
            return Err(GxtbError::InvalidInput(format!(
                "Hermite expansion needs Cartesian powers ({i_max}, {j_max}); the supported \
                 maximum is {MAX_HERMITE_PRIMITIVE_ANGULAR} per centre (design §8.3: AO shells \
                 up to l = {MAX_SHELL_ANGULAR_MOMENTUM} plus the single unit a ket derivative, \
                 ket moment or centre derivative adds)"
            )));
        }
        if !(exponent_a > 0.0) || !(exponent_b > 0.0) {
            return Err(GxtbError::InvalidInput(format!(
                "Hermite expansion needs positive exponents, got ({exponent_a}, {exponent_b})"
            )));
        }
        let n_i = i_max + 1;
        let n_j = j_max + 1;
        let n_t = i_max + j_max + 2;
        let mut values = vec![0.0; n_i * n_j * n_t];
        let p = exponent_a + exponent_b;
        let mu = exponent_a * exponent_b / p;
        let ab = center_a - center_b;
        let product_center = (exponent_a * center_a + exponent_b * center_b) / p;
        let xpa = product_center - center_a;
        let xpb = product_center - center_b;
        let half_inverse_p = 0.5 / p;
        let index = |i: usize, j: usize, t: usize| (i * n_j + j) * n_t + t;
        values[index(0, 0, 0)] = (-mu * ab * ab).exp();
        for i in 1..=i_max {
            for t in 0..=i {
                let mut value = xpa * values[index(i - 1, 0, t)];
                if t > 0 {
                    value += half_inverse_p * values[index(i - 1, 0, t - 1)];
                }
                if t + 1 < n_t {
                    value += ((t + 1) as f64) * values[index(i - 1, 0, t + 1)];
                }
                values[index(i, 0, t)] = value;
            }
        }
        for i in 0..=i_max {
            for j in 1..=j_max {
                for t in 0..=(i + j) {
                    let mut value = xpb * values[index(i, j - 1, t)];
                    if t > 0 {
                        value += half_inverse_p * values[index(i, j - 1, t - 1)];
                    }
                    if t + 1 < n_t {
                        value += ((t + 1) as f64) * values[index(i, j - 1, t + 1)];
                    }
                    values[index(i, j, t)] = value;
                }
            }
        }
        Ok(Self { values, n_j, n_t })
    }

    #[inline]
    fn at(&self, i: usize, j: usize, t: usize) -> f64 {
        self.values[(i * self.n_j + j) * self.n_t + t]
    }
}

// ---------------------------------------------------------------------------
// Hermite Coulomb integrals R_{tuv}
// ---------------------------------------------------------------------------

/// The Hermite Coulomb integrals `R_{tuv}(p, R_PC)` with `t + u + v ≤ l_total`.
///
/// `R_{tuv} = (∂/∂P_x)^t (∂/∂P_y)^u (∂/∂P_z)^v F_0(p|P−C|²)`, built from
/// `R^n_{000} = (−2p)^n F_n(p|P−C|²)` by
///
/// ```text
///   R^n_{t+1,u,v} = t R^{n+1}_{t−1,u,v} + X_PC R^{n+1}_{t,u,v}     (and cyclically)
/// ```
///
/// Only the `n = 0` layer is retained: everything downstream is a Hermite
/// index shift of it.
#[derive(Clone, Debug)]
pub struct HermiteCoulomb {
    values: Vec<f64>,
    dimension: usize,
    l_total: usize,
}

impl HermiteCoulomb {
    /// Build the table for `t + u + v ≤ l_total`.
    pub fn build(l_total: usize, p: f64, rpc: [f64; 3]) -> Result<Self> {
        if l_total > MAX_HERMITE_TOTAL_ORDER {
            return Err(GxtbError::InvalidInput(format!(
                "Hermite Coulomb order L = {l_total} exceeds the supported maximum \
                 {MAX_HERMITE_TOTAL_ORDER} (design §8.3)"
            )));
        }
        Self::build_eri(l_total, p, rpc)
    }

    /// ERIs and their first two nuclear derivatives use a separate angular
    /// bound because all four orbitals contribute to the Hermite order.
    pub(crate) fn build_eri(l_total: usize, p: f64, rpc: [f64; 3]) -> Result<Self> {
        if l_total > MAX_ERI_BOYS_ORDER {
            return Err(GxtbError::InvalidInput(format!(
                "ERI Hermite order {l_total} exceeds {MAX_ERI_BOYS_ORDER}"
            )));
        }
        if !(p > 0.0) || !p.is_finite() {
            return Err(GxtbError::InvalidInput(format!(
                "Hermite Coulomb needs a positive Gaussian exponent sum, got {p}"
            )));
        }
        let dimension = l_total + 1;
        let stride_n = dimension * dimension * dimension;
        let mut work = vec![0.0; dimension * stride_n];
        let index = |n: usize, t: usize, u: usize, v: usize| {
            n * stride_n + (t * dimension + u) * dimension + v
        };
        let argument = p * (rpc[0] * rpc[0] + rpc[1] * rpc[1] + rpc[2] * rpc[2]);
        let mut boys = vec![0.0; l_total + 1];
        boys_function_table_for_order(l_total, argument, &mut boys)?;
        let mut factor = 1.0;
        for n in 0..=l_total {
            work[index(n, 0, 0, 0)] = factor * boys[n];
            factor *= -2.0 * p;
        }
        for order in 1..=l_total {
            for t in 0..=order {
                for u in 0..=(order - t) {
                    let v = order - t - u;
                    for n in 0..=(l_total - order) {
                        let value = if t > 0 {
                            let mut acc = rpc[0] * work[index(n + 1, t - 1, u, v)];
                            if t > 1 {
                                acc += ((t - 1) as f64) * work[index(n + 1, t - 2, u, v)];
                            }
                            acc
                        } else if u > 0 {
                            let mut acc = rpc[1] * work[index(n + 1, t, u - 1, v)];
                            if u > 1 {
                                acc += ((u - 1) as f64) * work[index(n + 1, t, u - 2, v)];
                            }
                            acc
                        } else {
                            let mut acc = rpc[2] * work[index(n + 1, t, u, v - 1)];
                            if v > 1 {
                                acc += ((v - 1) as f64) * work[index(n + 1, t, u, v - 2)];
                            }
                            acc
                        };
                        work[index(n, t, u, v)] = value;
                    }
                }
            }
        }
        let mut values = vec![0.0; stride_n];
        values.copy_from_slice(&work[0..stride_n]);
        Ok(Self {
            values,
            dimension,
            l_total,
        })
    }

    /// `R_{tuv}`; `t + u + v` must not exceed the order the table was built
    /// for (the callers validate that before entering their loops).
    #[inline]
    pub fn at(&self, t: usize, u: usize, v: usize) -> f64 {
        debug_assert!(t + u + v <= self.l_total);
        self.values[(t * self.dimension + u) * self.dimension + v]
    }

    /// The total order this table was built for.
    pub fn order(&self) -> usize {
        self.l_total
    }
}

// ---------------------------------------------------------------------------
// One primitive pair: E tables + R table + the V(shift) contraction
// ---------------------------------------------------------------------------

/// Everything one primitive pair needs to answer `V(shift)` for any Cartesian
/// tuple pair inside the ceilings it was built with.
struct PrimitivePair {
    axes: [HermiteAxis; 3],
    hermite: HermiteCoulomb,
    prefactor: f64,
}

impl PrimitivePair {
    fn build(
        exponent_a: f64,
        center_a: [f64; 3],
        i_max: usize,
        exponent_b: f64,
        center_b: [f64; 3],
        j_max: usize,
        nucleus: [f64; 3],
        l_total: usize,
    ) -> Result<Self> {
        let p = exponent_a + exponent_b;
        let mut rpc = [0.0; 3];
        for axis in 0..3 {
            let product_center = (exponent_a * center_a[axis] + exponent_b * center_b[axis]) / p;
            rpc[axis] = product_center - nucleus[axis];
        }
        let axes = [
            HermiteAxis::build(
                i_max,
                j_max,
                exponent_a,
                exponent_b,
                center_a[0],
                center_b[0],
            )?,
            HermiteAxis::build(
                i_max,
                j_max,
                exponent_a,
                exponent_b,
                center_a[1],
                center_b[1],
            )?,
            HermiteAxis::build(
                i_max,
                j_max,
                exponent_a,
                exponent_b,
                center_a[2],
                center_b[2],
            )?,
        ];
        let hermite = HermiteCoulomb::build(l_total, p, rpc)?;
        Ok(Self {
            axes,
            hermite,
            prefactor: 2.0 * std::f64::consts::PI / p,
        })
    }

    /// `V(shift) = (2π/p) Σ_{tuv} E_t E_u E_v R_{t+s_x, u+s_y, v+s_z}` over the
    /// RAW (un-normalized) Cartesian primitives with powers `la`, `lb`.
    fn v(&self, la: [usize; 3], lb: [usize; 3], shift: [usize; 3]) -> Result<f64> {
        let mut needed = 0usize;
        for axis in 0..3 {
            needed += la[axis] + lb[axis] + shift[axis];
        }
        if needed > self.hermite.order() {
            return Err(GxtbError::InvalidInput(format!(
                "McMurchie–Davidson contraction needs Hermite order {needed}, the table carries \
                 {} (design §8.3 caps L at {MAX_HERMITE_TOTAL_ORDER})",
                self.hermite.order()
            )));
        }
        let mut total = 0.0;
        for t in 0..=(la[0] + lb[0]) {
            let ex = self.axes[0].at(la[0], lb[0], t);
            if ex == 0.0 {
                continue;
            }
            for u in 0..=(la[1] + lb[1]) {
                let ey = self.axes[1].at(la[1], lb[1], u);
                if ey == 0.0 {
                    continue;
                }
                let exy = ex * ey;
                for v in 0..=(la[2] + lb[2]) {
                    let ez = self.axes[2].at(la[2], lb[2], v);
                    if ez == 0.0 {
                        continue;
                    }
                    total += exy * ez * self.hermite.at(t + shift[0], u + shift[1], v + shift[2]);
                }
            }
        }
        Ok(self.prefactor * total)
    }
}

/// `⟨x_A^{la} e^{−a r_A²} | 1/|r−C| | x_B^{lb} e^{−b r_B²}⟩` over RAW
/// (un-normalized, uncontracted) Cartesian primitives.
///
/// This is the object the s–s closed form
/// `(2π/p) e^{−μ R_AB²} F_0(p R_PC²)` is stated for, and the gate in
/// `tests/coulomb_integrals.rs` compares against it directly.
pub fn primitive_nuclear_attraction_raw(
    exponent_a: f64,
    angular_a: [usize; 3],
    center_a: [f64; 3],
    exponent_b: f64,
    angular_b: [usize; 3],
    center_b: [f64; 3],
    nucleus: [f64; 3],
) -> Result<f64> {
    let i_max = angular_a.iter().copied().max().unwrap_or(0);
    let j_max = angular_b.iter().copied().max().unwrap_or(0);
    let l_total: usize = (0..3).map(|axis| angular_a[axis] + angular_b[axis]).sum();
    let pair = PrimitivePair::build(
        exponent_a, center_a, i_max, exponent_b, center_b, j_max, nucleus, l_total,
    )?;
    pair.v(angular_a, angular_b, [0, 0, 0])
}

// ---------------------------------------------------------------------------
// The AO basis this family integrates over
// ---------------------------------------------------------------------------

/// One contracted, metric-normalized real pure-spherical AO shell — the same
/// object the production overlap integrates.
///
/// The AOs of the shell occupy `ao_offset .. ao_offset + 2·angular_momentum+1`
/// of the matrices this module returns, with `m` ascending `−l..=l` exactly as
/// [`crate::formula::diatomic::cartesian_to_spherical_transform`] orders them.
#[derive(Clone, Debug, PartialEq)]
pub struct CoulombShell {
    /// Shell angular momentum `l` (`≤` [`MAX_SHELL_ANGULAR_MOMENTUM`]).
    pub angular_momentum: usize,
    /// Shell centre in bohr.
    pub center: [f64; 3],
    /// Primitive exponents.
    pub exponents: Vec<f64>,
    /// Contraction coefficients, one per exponent (multiplying the NORMALIZED
    /// Cartesian primitive, as `primitive_overlap` does).
    pub coefficients: Vec<f64>,
    /// First AO index of the shell.
    pub ao_offset: usize,
}

impl CoulombShell {
    pub(crate) fn validate(&self) -> Result<()> {
        if self.angular_momentum > MAX_SHELL_ANGULAR_MOMENTUM {
            return Err(GxtbError::InvalidInput(format!(
                "the §8.3 integral family supports AO shells up to l = \
                 {MAX_SHELL_ANGULAR_MOMENTUM} (the crate's basis limit); got l = {}",
                self.angular_momentum
            )));
        }
        if self.exponents.len() != self.coefficients.len() {
            return Err(GxtbError::DimensionMismatch {
                context: "CoulombShell contraction".to_string(),
                expected: format!("{} coefficients", self.exponents.len()),
                actual: format!("{} coefficients", self.coefficients.len()),
            });
        }
        if self.exponents.is_empty() {
            return Err(GxtbError::InvalidInput(
                "a CoulombShell needs at least one primitive".to_string(),
            ));
        }
        for &exponent in &self.exponents {
            if !(exponent > 0.0) || !exponent.is_finite() {
                return Err(GxtbError::InvalidInput(format!(
                    "Gaussian exponent must be positive and finite, got {exponent}"
                )));
            }
        }
        Ok(())
    }
}

/// Number of AOs the shell list spans.
pub fn coulomb_basis_ao_count(shells: &[CoulombShell]) -> usize {
    shells
        .iter()
        .map(|shell| shell.ao_offset + spherical_shell_size(shell.angular_momentum))
        .max()
        .unwrap_or(0)
}

/// The PRODUCTION q-vSZP AO basis of `molecule`, in the AO order every density
/// and overlap matrix of the crate uses.
///
/// Rebuilt through the same `production_shells` recipe the point-value
/// machinery uses, so the matrices returned by this module are directly
/// contractible with a converged density matrix. `options` must be the options
/// the state was generated with.
pub fn production_coulomb_basis(
    parameters: &ParameterStore,
    molecule: &Molecule,
    options: &GeneratedScfOptions,
) -> Result<Vec<CoulombShell>> {
    if molecule.cell().is_some() {
        return Err(GxtbError::InvalidInput(
            "the §8.3 nuclear-attraction family is molecular only (no periodic images)".to_string(),
        ));
    }
    let shells = crate::output::molden::production_shells(parameters, molecule, options)?;
    coulomb_basis_from_shells(&shells)
}

pub(crate) fn coulomb_basis_from_shells(shells: &[ShellBasis]) -> Result<Vec<CoulombShell>> {
    let mut out = Vec::with_capacity(shells.len());
    for shell in shells {
        let converted = CoulombShell {
            angular_momentum: shell.angular_momentum,
            center: shell.center,
            exponents: shell.exponents.clone(),
            coefficients: shell.coefficients.clone(),
            ao_offset: shell.ao_offset,
        };
        converted.validate()?;
        out.push(converted);
    }
    Ok(out)
}

/// The AO basis a converged state ACTUALLY lives in, read straight off its
/// SCC potential — not reconstructed.
///
/// [`production_coulomb_basis`] rebuilds the basis from the options (EEQ-BC
/// drivers), which reproduces the SCF's basis only when no outer q-vSZP
/// charge iteration moved it. A response assembly contracts these integrals
/// with the state's own density and response densities, so it must use the
/// state's own contraction: this is that basis, shell for shell, with the
/// same exponents, contraction coefficients, centres and AO offsets the
/// production overlap was built from.
///
/// # Errors
///
/// [`GxtbError::InvalidInput`] for a periodic state (the family is
/// molecular) or a shell outside the §8.3 ceilings.
pub(crate) fn coulomb_basis_from_potential(
    potential: &crate::integrals::GeneratedSccPotential,
) -> Result<Vec<CoulombShell>> {
    if potential.molecule.cell().is_some() {
        return Err(GxtbError::InvalidInput(
            "the §8.3 nuclear-attraction family is molecular only (no periodic images)".to_string(),
        ));
    }
    coulomb_basis_from_shells(&potential.shells)
}

/// Contracted NORMALIZED Cartesian component values of one shell at `point`.
fn contracted_cartesian_values(shell: &CoulombShell, point: [f64; 3]) -> Vec<f64> {
    let delta = [
        point[0] - shell.center[0],
        point[1] - shell.center[1],
        point[2] - shell.center[2],
    ];
    let r2 = delta[0] * delta[0] + delta[1] * delta[1] + delta[2] * delta[2];
    let tuples = cartesian_angular_tuples(shell.angular_momentum);
    let mut values = vec![0.0; tuples.len()];
    for (&exponent, &coefficient) in shell.exponents.iter().zip(shell.coefficients.iter()) {
        let radial = coefficient * (-exponent * r2).exp();
        if radial == 0.0 {
            continue;
        }
        for (value, tuple) in values.iter_mut().zip(tuples.iter()) {
            let mut polynomial = 1.0;
            for axis in 0..3 {
                for _ in 0..tuple[axis] {
                    polynomial *= delta[axis];
                }
            }
            *value += radial * cartesian_primitive_normalization(exponent, *tuple) * polynomial;
        }
    }
    values
}

/// Contracted NORMALIZED Cartesian component values AND their electron-
/// coordinate gradients at `point`.
fn contracted_cartesian_values_and_gradients(
    shell: &CoulombShell,
    point: [f64; 3],
) -> (Vec<f64>, Vec<[f64; 3]>) {
    let delta = [
        point[0] - shell.center[0],
        point[1] - shell.center[1],
        point[2] - shell.center[2],
    ];
    let r2 = delta[0] * delta[0] + delta[1] * delta[1] + delta[2] * delta[2];
    let tuples = cartesian_angular_tuples(shell.angular_momentum);
    let mut values = vec![0.0; tuples.len()];
    let mut gradients = vec![[0.0; 3]; tuples.len()];
    for (&exponent, &coefficient) in shell.exponents.iter().zip(shell.coefficients.iter()) {
        let radial = coefficient * (-exponent * r2).exp();
        if radial == 0.0 {
            continue;
        }
        for (index, tuple) in tuples.iter().enumerate() {
            let norm = cartesian_primitive_normalization(exponent, *tuple);
            let mut polynomial = 1.0;
            for axis in 0..3 {
                for _ in 0..tuple[axis] {
                    polynomial *= delta[axis];
                }
            }
            values[index] += radial * norm * polynomial;
            for axis in 0..3 {
                // ∂/∂r_axis [Δ^tuple e^{−α r²}]
                //   = tuple[axis] Δ^{tuple−1_axis} e^{…} − 2α Δ^{tuple+1_axis} e^{…}
                let mut lowered = 1.0;
                if tuple[axis] == 0 {
                    lowered = 0.0;
                } else {
                    for other in 0..3 {
                        let power = if other == axis {
                            tuple[other] - 1
                        } else {
                            tuple[other]
                        };
                        for _ in 0..power {
                            lowered *= delta[other];
                        }
                    }
                }
                let raised = polynomial * delta[axis];
                gradients[index][axis] +=
                    radial * norm * ((tuple[axis] as f64) * lowered - 2.0 * exponent * raised);
            }
        }
    }
    (values, gradients)
}

/// A reusable AO point evaluator: the Cartesian→spherical transforms are built
/// ONCE instead of once per point.
///
/// Quadrature cross-checks evaluate the AO basis at `10⁵`–`10⁶` points, where
/// rebuilding the transform per point dominates the run time. The arithmetic
/// is the same as [`ao_values_at_point`] / [`ao_gradients_at_point`], which
/// delegate here.
#[derive(Clone, Debug)]
pub struct AoPointEvaluator {
    shells: Vec<CoulombShell>,
    transforms: Vec<Matrix>,
    nao: usize,
}

impl AoPointEvaluator {
    /// Validate the shells and cache their transforms.
    pub fn new(shells: &[CoulombShell]) -> Result<Self> {
        let mut transforms = Vec::with_capacity(shells.len());
        for shell in shells {
            shell.validate()?;
            transforms.push(cartesian_to_spherical_transform(shell.angular_momentum)?);
        }
        Ok(Self {
            shells: shells.to_vec(),
            transforms,
            nao: coulomb_basis_ao_count(shells),
        })
    }

    /// Number of AOs.
    pub fn ao_count(&self) -> usize {
        self.nao
    }

    /// `χ_μ(point)` for every AO.
    pub fn values(&self, point: [f64; 3]) -> Vec<f64> {
        let mut values = vec![0.0; self.nao];
        for (shell, transform) in self.shells.iter().zip(self.transforms.iter()) {
            let cartesian = contracted_cartesian_values(shell, point);
            apply_transform(transform, &cartesian, &mut values[shell.ao_offset..]);
        }
        values
    }

    /// `χ_μ(point)` and `∇_r χ_μ(point)` for every AO, in one pass.
    pub fn values_and_gradients(&self, point: [f64; 3]) -> (Vec<f64>, Vec<[f64; 3]>) {
        let mut values = vec![0.0; self.nao];
        let mut gradients = vec![[0.0; 3]; self.nao];
        let mut column = Vec::new();
        let mut scratch = Vec::new();
        for (shell, transform) in self.shells.iter().zip(self.transforms.iter()) {
            let (cartesian, cartesian_gradients) =
                contracted_cartesian_values_and_gradients(shell, point);
            apply_transform(transform, &cartesian, &mut values[shell.ao_offset..]);
            let count = spherical_shell_size(shell.angular_momentum);
            for axis in 0..3 {
                column.clear();
                column.extend(cartesian_gradients.iter().map(|gradient| gradient[axis]));
                scratch.clear();
                scratch.resize(count, 0.0);
                apply_transform(transform, &column, &mut scratch);
                for index in 0..count {
                    gradients[shell.ao_offset + index][axis] = scratch[index];
                }
            }
        }
        (values, gradients)
    }
}

/// `out[m] += Σ_cart T[cart, m] · cartesian[cart]` — the single crate
/// Cartesian→spherical contraction, in the row order the point-value
/// machinery uses (so the results stay bit-identical to it).
fn apply_transform(transform: &Matrix, cartesian: &[f64], out: &mut [f64]) {
    for column in 0..transform.ncols() {
        let mut sum = 0.0;
        for (row, &cart) in cartesian.iter().enumerate() {
            sum += transform[(row, column)] * cart;
        }
        out[column] = sum;
    }
}

/// Values of every AO at `point`, indexed like the AO axes of the matrices
/// this module returns.
///
/// Identical (bit for bit, gated in this module's tests) to the point-value machinery
/// `crate::magnetic::hyperfine` point-value machinery: same normalization,
/// same contraction, same transform, same `m` order. It is duplicated here
/// only because the hyperfine entry point is keyed on a crate-private shell
/// type; the ORDERING is not re-derived anywhere.
pub fn ao_values_at_point(shells: &[CoulombShell], point: [f64; 3]) -> Result<Vec<f64>> {
    Ok(AoPointEvaluator::new(shells)?.values(point))
}

/// Electron-coordinate gradients `∇_r χ_μ(point)` of every AO, in the same AO
/// order as [`ao_values_at_point`].
pub fn ao_gradients_at_point(shells: &[CoulombShell], point: [f64; 3]) -> Result<Vec<[f64; 3]>> {
    Ok(AoPointEvaluator::new(shells)?.values_and_gradients(point).1)
}

/// `⟨μ|δ(r − R_N)|ν⟩ = χ_μ(R_N) χ_ν(R_N)` — the point-value matrix the
/// spin-dipole contact term and the Laplace identity are built on.
pub fn delta_function_matrix(shells: &[CoulombShell], nucleus: [f64; 3]) -> Result<Matrix> {
    let values = ao_values_at_point(shells, nucleus)?;
    let nao = values.len();
    let mut matrix = Matrix::zeros(nao, nao);
    for mu in 0..nao {
        for nu in 0..nao {
            matrix[(mu, nu)] = values[mu] * values[nu];
        }
    }
    Ok(matrix)
}

// ---------------------------------------------------------------------------
// Generic shell-pair assembly
// ---------------------------------------------------------------------------

/// The primitive-pair context a kernel is evaluated in.
struct KernelContext<'a> {
    pair: &'a PrimitivePair,
    angular_a: [usize; 3],
    angular_b: [usize; 3],
    exponent_b: f64,
}

/// Assemble `N` AO matrices from a per-Cartesian-pair kernel.
///
/// `extra_bra` / `extra_ket` are the per-axis Cartesian headroom the kernel
/// needs (a ket derivative, a ket moment or a centre derivative each need 1),
/// and `hermite_extra` the number of Hermite index shifts (1 for a field, 2
/// for a field gradient).
fn assemble<const N: usize>(
    shells: &[CoulombShell],
    nucleus: [f64; 3],
    extra_bra: usize,
    extra_ket: usize,
    hermite_extra: usize,
    kernel: impl Fn(&KernelContext<'_>) -> Result<[f64; N]>,
) -> Result<[Matrix; N]> {
    for shell in shells {
        shell.validate()?;
    }
    let nao = coulomb_basis_ao_count(shells);
    let mut out: [Matrix; N] = std::array::from_fn(|_| Matrix::zeros(nao, nao));
    for shell_a in shells {
        let la = shell_a.angular_momentum;
        let tuples_a = cartesian_angular_tuples(la);
        let transform_a = cartesian_to_spherical_transform(la)?;
        let n_cart_a = cartesian_shell_size(la);
        let n_sph_a = spherical_shell_size(la);
        for shell_b in shells {
            let lb = shell_b.angular_momentum;
            let tuples_b = cartesian_angular_tuples(lb);
            let transform_b = cartesian_to_spherical_transform(lb)?;
            let n_cart_b = cartesian_shell_size(lb);
            let n_sph_b = spherical_shell_size(lb);
            let l_total = la + lb + extra_bra + extra_ket + hermite_extra;
            if l_total > MAX_HERMITE_TOTAL_ORDER {
                return Err(GxtbError::InvalidInput(format!(
                    "shell pair (l = {la}, l = {lb}) needs Hermite order {l_total}, above the \
                     supported maximum {MAX_HERMITE_TOTAL_ORDER} (design §8.3)"
                )));
            }
            let mut blocks: [Vec<f64>; N] = std::array::from_fn(|_| vec![0.0; n_cart_a * n_cart_b]);
            for (&exponent_a, &coefficient_a) in
                shell_a.exponents.iter().zip(shell_a.coefficients.iter())
            {
                for (&exponent_b, &coefficient_b) in
                    shell_b.exponents.iter().zip(shell_b.coefficients.iter())
                {
                    let pair = PrimitivePair::build(
                        exponent_a,
                        shell_a.center,
                        la + extra_bra,
                        exponent_b,
                        shell_b.center,
                        lb + extra_ket,
                        nucleus,
                        l_total,
                    )?;
                    for (index_a, &angular_a) in tuples_a.iter().enumerate() {
                        let norm_a = cartesian_primitive_normalization(exponent_a, angular_a);
                        for (index_b, &angular_b) in tuples_b.iter().enumerate() {
                            let norm_b = cartesian_primitive_normalization(exponent_b, angular_b);
                            let scale = coefficient_a * coefficient_b * norm_a * norm_b;
                            let context = KernelContext {
                                pair: &pair,
                                angular_a,
                                angular_b,
                                exponent_b,
                            };
                            let values = kernel(&context)?;
                            let slot = index_a * n_cart_b + index_b;
                            for component in 0..N {
                                blocks[component][slot] += scale * values[component];
                            }
                        }
                    }
                }
            }
            for component in 0..N {
                let cart =
                    Matrix::from_vec(n_cart_a, n_cart_b, std::mem::take(&mut blocks[component]))?;
                let spherical = transform_a.transpose().mul(&cart)?.mul(&transform_b)?;
                for row in 0..n_sph_a {
                    for column in 0..n_sph_b {
                        out[component][(shell_a.ao_offset + row, shell_b.ao_offset + column)] +=
                            spherical[(row, column)];
                    }
                }
            }
        }
    }
    Ok(out)
}

#[inline]
fn raise(angular: [usize; 3], axis: usize) -> [usize; 3] {
    let mut out = angular;
    out[axis] += 1;
    out
}

#[inline]
fn lower(angular: [usize; 3], axis: usize) -> Option<[usize; 3]> {
    if angular[axis] == 0 {
        return None;
    }
    let mut out = angular;
    out[axis] -= 1;
    Some(out)
}

#[inline]
fn unit_shift(axis: usize) -> [usize; 3] {
    let mut shift = [0usize; 3];
    shift[axis] = 1;
    shift
}

/// `⟨μ| ω_α ∂_α |ν⟩`-style ket derivative: `∂/∂r_axis` applied to the KET
/// primitive, evaluated with the Hermite shift `shift`.
fn ket_derivative(context: &KernelContext<'_>, axis: usize, shift: [usize; 3]) -> Result<f64> {
    let mut value = -2.0
        * context.exponent_b
        * context
            .pair
            .v(context.angular_a, raise(context.angular_b, axis), shift)?;
    if let Some(lowered) = lower(context.angular_b, axis) {
        value +=
            (context.angular_b[axis] as f64) * context.pair.v(context.angular_a, lowered, shift)?;
    }
    Ok(value)
}

// ---------------------------------------------------------------------------
// The operators
// ---------------------------------------------------------------------------

/// `⟨μ| 1/|r − R_N| |ν⟩` in the AO basis.
pub fn nuclear_attraction_matrix(shells: &[CoulombShell], nucleus: [f64; 3]) -> Result<Matrix> {
    let [matrix] = assemble::<1>(shells, nucleus, 0, 0, 0, |context| {
        Ok([context
            .pair
            .v(context.angular_a, context.angular_b, [0, 0, 0])?])
    })?;
    Ok(matrix)
}

/// `⟨μ| (r − R_N)_α / |r − R_N|³ |ν⟩`, `α = x, y, z`.
///
/// Exactly `+∂/∂R_{N,α}` of [`nuclear_attraction_matrix`] (see the module
/// docs for the sign), obtained by a single Hermite index shift — not by a
/// finite difference.
pub fn nuclear_field_matrices(shells: &[CoulombShell], nucleus: [f64; 3]) -> Result<[Matrix; 3]> {
    assemble::<3>(shells, nucleus, 0, 0, 1, |context| {
        let mut values = [0.0; 3];
        for axis in 0..3 {
            // ∂/∂C_α = −∂/∂P_α  ⇒  ∂V/∂C_α = −V(1_α).
            values[axis] =
                -context
                    .pair
                    .v(context.angular_a, context.angular_b, unit_shift(axis))?;
        }
        Ok(values)
    })
}

/// `⟨μ| ∂_α ∂_β (1/|r − R_N|) |ν⟩` — the DISTRIBUTIONAL second derivative,
/// delta term included (its trace is `−4π χ_μ(R_N) χ_ν(R_N)`, not zero).
///
/// Two Hermite index shifts; `[α][β]` in the outer/inner index.
pub fn field_gradient_matrices(
    shells: &[CoulombShell],
    nucleus: [f64; 3],
) -> Result<[[Matrix; 3]; 3]> {
    let flat = assemble::<9>(shells, nucleus, 0, 0, 2, |context| {
        let mut values = [0.0; 9];
        for alpha in 0..3 {
            for beta in 0..3 {
                let mut shift = unit_shift(alpha);
                shift[beta] += 1;
                // ∂²V/∂C_α∂C_β = +V(1_α + 1_β), and ∂_α∂_β on the electron
                // coordinate equals ∂²/∂R_{N,α}∂R_{N,β}.
                values[alpha * 3 + beta] =
                    context
                        .pair
                        .v(context.angular_a, context.angular_b, shift)?;
            }
        }
        Ok(values)
    })?;
    Ok(unflatten(flat))
}

/// The TRACELESS spin-dipole operator
/// `SD_αβ = ∂_α∂_β(1/r_N) + (4π/3) δ_αβ δ(r_N) = (3 r_{N,α} r_{N,β} − r_N² δ_αβ)/r_N⁵`.
///
/// The contact term's sign is the one theory §13 pins with the Laplace
/// identity; reversing it would leave a spurious Fermi-contact admixture.
pub fn spin_dipole_matrices(
    shells: &[CoulombShell],
    nucleus: [f64; 3],
) -> Result<[[Matrix; 3]; 3]> {
    let mut tensor = field_gradient_matrices(shells, nucleus)?;
    let delta = delta_function_matrix(shells, nucleus)?;
    for axis in 0..3 {
        tensor[axis][axis].add_scaled_assign(&delta, SPIN_DIPOLE_CONTACT_WEIGHT)?;
    }
    Ok(tensor)
}

/// `⟨μ| (r_N × ∇)_α / r_N³ |ν⟩` with `∇` acting on the KET, `α = x, y, z`.
///
/// `(r_N × ∇)_α / r_N³ = ε_{αβγ} (r_{N,β}/r_N³) ∂_γ`, i.e. the nuclear field
/// on the bra side and a ket derivative on the other. The operator is
/// ANTI-Hermitian (`ε_{αβγ} ∂_γ (r_{N,β}/r_N³) = 0`), so the real matrix must
/// come out antisymmetric — [`antisymmetry_defect`] measures it and the gate
/// asserts it; nothing here antisymmetrizes.
pub fn pso_matrices(shells: &[CoulombShell], nucleus: [f64; 3]) -> Result<[Matrix; 3]> {
    assemble::<3>(shells, nucleus, 0, 1, 1, |context| {
        let mut values = [0.0; 3];
        for alpha in 0..3 {
            let beta = (alpha + 1) % 3;
            let gamma = (alpha + 2) % 3;
            // ε_{αβγ} = +1 for (β, γ) = (α+1, α+2) and −1 for the swap.
            let plus = -ket_derivative(context, gamma, unit_shift(beta))?;
            let minus = -ket_derivative(context, beta, unit_shift(gamma))?;
            values[alpha] = plus - minus;
        }
        Ok(values)
    })
}

/// DSO matrices, raw (ket-referenced) and Hermitized.
#[derive(Clone, Debug)]
pub struct DsoMatrices {
    /// `⟨μ| [(r_ν·r_N) δ_αβ − r_{N,α} r_{ν,β}] / r_N³ |ν⟩` with `r_ν` measured
    /// from the KET SHELL centre. Not symmetric under `μ ↔ ν`.
    pub ket_referenced: [[Matrix; 3]; 3],
    /// `½(raw + rawᵀ)` in the AO indices — the form design §8.3 consumes.
    pub hermitized: [[Matrix; 3]; 3],
}

/// `Q_{αβ} = ⟨μ| (r − R_ν)_β (r − R_N)_α / r_N³ |ν⟩`, flat `[α·3 + β]` — the
/// KET-referenced moment every DSO reference point is built from.
fn dso_ket_moments(shells: &[CoulombShell], nucleus: [f64; 3]) -> Result<[Matrix; 9]> {
    assemble::<9>(shells, nucleus, 0, 1, 1, |context| {
        let mut values = [0.0; 9];
        for alpha in 0..3 {
            for beta in 0..3 {
                values[alpha * 3 + beta] = -context.pair.v(
                    context.angular_a,
                    raise(context.angular_b, beta),
                    unit_shift(alpha),
                )?;
            }
        }
        Ok(values)
    })
}

/// `(r_ref·r_N)δ_αβ − r_{N,α} r_{ref,β}` over `r_N³` from the moments
/// `Q_{αβ} = ⟨μ|(r − R_ref)_β (r − R_N)_α / r_N³|ν⟩`.
fn dso_from_moments(q: &[Matrix; 9], nao: usize) -> Result<[[Matrix; 3]; 3]> {
    let mut trace = Matrix::zeros(nao, nao);
    for axis in 0..3 {
        trace.add_assign(&q[axis * 3 + axis])?;
    }
    let mut out: [[Matrix; 3]; 3] =
        std::array::from_fn(|_| std::array::from_fn(|_| Matrix::zeros(nao, nao)));
    for alpha in 0..3 {
        for beta in 0..3 {
            let mut block = q[alpha * 3 + beta].scaled(-1.0);
            if alpha == beta {
                block.add_assign(&trace)?;
            }
            out[alpha][beta] = block;
        }
    }
    Ok(out)
}

/// The DSO operator `(r_ν·r_N)δ_αβ − r_{N,α} r_{ν,β}` over `r_N³`, with `r_ν`
/// referenced to the KET SHELL centre (design §8.3).
///
/// The reference centre makes the raw tensor asymmetric in `μ ↔ ν`; the
/// Hermitized partner is returned alongside it so the asymmetry is visible
/// (and gateable as non-vacuous) rather than silently averaged away.
pub fn dso_matrices(shells: &[CoulombShell], nucleus: [f64; 3]) -> Result<DsoMatrices> {
    let q = dso_ket_moments(shells, nucleus)?;
    let nao = coulomb_basis_ao_count(shells);
    let raw = dso_from_moments(&q, nao)?;
    let mut hermitized: [[Matrix; 3]; 3] =
        std::array::from_fn(|_| std::array::from_fn(|_| Matrix::zeros(nao, nao)));
    for alpha in 0..3 {
        for beta in 0..3 {
            let mut block = raw[alpha][beta].clone();
            block.symmetrize();
            hermitized[alpha][beta] = block;
        }
    }
    Ok(DsoMatrices {
        ket_referenced: raw,
        hermitized,
    })
}

/// The DSO operator with `r_ref` referenced to the PAIR MIDPOINT
/// `R_mid = ½(R_μ + R_ν)` of the two AO shell centres:
///
/// ```text
///   DSO^mid_αβ = ⟨μ| [(r_mid·r_N)δ_αβ − r_{N,α} r_{mid,β}] / r_N³ |ν⟩ ,
///   r_mid = r − ½(R_μ + R_ν) .
/// ```
///
/// This is the reference point of the pair-midpoint `T^mag` model extension
/// ([`crate::magnetic::field::tmag_blocks`]): the cross term
/// `(1/c²) A_B·A_N` of `½(p + (A_B + A_N)/c)²` with `A_B = ½ B × (r − R_mid)`
/// is `(1/2c²) Σ_αβ B_α m_β DSO^mid_αβ`, which is what NMR shielding
/// differentiates ([`crate::magnetic::shielding`]).
///
/// No new recursion: `r − R_mid = (r − R_ν) + ½(R_ν − R_μ)`, so
///
/// ```text
///   Q^mid_αβ = Q^ket_αβ + ½(R_ν − R_μ)_β ⟨μ| (r−R_N)_α / r_N³ |ν⟩ ,
/// ```
///
/// the ket-referenced moment of [`dso_matrices`] plus the nuclear field of
/// [`nuclear_field_matrices`], both exact. Unlike the ket-referenced tensor,
/// the integrand is symmetric under `μ ↔ ν` (the midpoint is), so the result
/// is SYMMETRIC in the AO indices — measured by the gates, never imposed.
pub fn dso_pair_midpoint_matrices(
    shells: &[CoulombShell],
    nucleus: [f64; 3],
) -> Result<[[Matrix; 3]; 3]> {
    let mut q = dso_ket_moments(shells, nucleus)?;
    let field = nuclear_field_matrices(shells, nucleus)?;
    let nao = coulomb_basis_ao_count(shells);
    let mut centers = vec![[0.0_f64; 3]; nao];
    for shell in shells {
        for index in 0..spherical_shell_size(shell.angular_momentum) {
            centers[shell.ao_offset + index] = shell.center;
        }
    }
    for alpha in 0..3 {
        for beta in 0..3 {
            let block = &mut q[alpha * 3 + beta];
            for mu in 0..nao {
                for nu in 0..nao {
                    let shift = 0.5 * (centers[nu][beta] - centers[mu][beta]);
                    if shift != 0.0 {
                        block[(mu, nu)] += shift * field[alpha][(mu, nu)];
                    }
                }
            }
        }
    }
    dso_from_moments(&q, nao)
}

/// Analytic centre derivatives of `⟨μ|1/r_N|ν⟩`.
#[derive(Clone, Debug)]
pub struct NuclearAttractionCenterDerivatives {
    /// `∂/∂R_{μ,α}` — the BRA shell centre.
    pub bra: [Matrix; 3],
    /// `∂/∂R_{ν,α}` — the KET shell centre.
    pub ket: [Matrix; 3],
    /// `∂/∂R_{N,α}` — the nucleus (= [`nuclear_field_matrices`]).
    pub nucleus: [Matrix; 3],
}

/// All three analytic centre derivatives of `⟨μ|1/r_N|ν⟩` in one pass.
///
/// Every leg is an exact derivative: the bra/ket legs from
/// `∂/∂A_γ = 2a·(raise γ) − i_γ·(lower γ)`, the nuclear leg from a Hermite
/// index shift. Translation invariance `∂_μ + ∂_ν + ∂_N = 0` is therefore an
/// identity between analytic objects, and the gate never finite-differences.
pub fn nuclear_attraction_center_derivatives(
    shells: &[CoulombShell],
    nucleus: [f64; 3],
) -> Result<NuclearAttractionCenterDerivatives> {
    // Bra leg: needs the BRA exponent, which the shared kernel context does
    // not carry, so it gets its own pass.
    let bra = assemble_with_bra_exponent(shells, nucleus)?;
    // Ket leg: ∂/∂R_{ν,γ} = −∂/∂r_γ acting on the ket primitive. No Hermite
    // shift, one unit of ket Cartesian headroom.
    let ket = assemble::<3>(shells, nucleus, 0, 1, 0, |context| {
        let mut values = [0.0; 3];
        for axis in 0..3 {
            values[axis] = -ket_derivative(context, axis, [0, 0, 0])?;
        }
        Ok(values)
    })?;
    // Nuclear leg: a single Hermite index shift — the field matrices.
    let nucleus_leg = nuclear_field_matrices(shells, nucleus)?;
    Ok(NuclearAttractionCenterDerivatives {
        bra,
        ket,
        nucleus: nucleus_leg,
    })
}

/// The bra-centre derivative pass (it needs the BRA exponent, so it cannot go
/// through the shared kernel signature).
fn assemble_with_bra_exponent(shells: &[CoulombShell], nucleus: [f64; 3]) -> Result<[Matrix; 3]> {
    for shell in shells {
        shell.validate()?;
    }
    let nao = coulomb_basis_ao_count(shells);
    let mut out: [Matrix; 3] = std::array::from_fn(|_| Matrix::zeros(nao, nao));
    for shell_a in shells {
        let la = shell_a.angular_momentum;
        let tuples_a = cartesian_angular_tuples(la);
        let transform_a = cartesian_to_spherical_transform(la)?;
        let n_cart_a = cartesian_shell_size(la);
        let n_sph_a = spherical_shell_size(la);
        for shell_b in shells {
            let lb = shell_b.angular_momentum;
            let tuples_b = cartesian_angular_tuples(lb);
            let transform_b = cartesian_to_spherical_transform(lb)?;
            let n_cart_b = cartesian_shell_size(lb);
            let n_sph_b = spherical_shell_size(lb);
            let l_total = la + lb + 1;
            let mut blocks: [Vec<f64>; 3] = std::array::from_fn(|_| vec![0.0; n_cart_a * n_cart_b]);
            for (&exponent_a, &coefficient_a) in
                shell_a.exponents.iter().zip(shell_a.coefficients.iter())
            {
                for (&exponent_b, &coefficient_b) in
                    shell_b.exponents.iter().zip(shell_b.coefficients.iter())
                {
                    let pair = PrimitivePair::build(
                        exponent_a,
                        shell_a.center,
                        la + 1,
                        exponent_b,
                        shell_b.center,
                        lb,
                        nucleus,
                        l_total,
                    )?;
                    for (index_a, &angular_a) in tuples_a.iter().enumerate() {
                        let norm_a = cartesian_primitive_normalization(exponent_a, angular_a);
                        for (index_b, &angular_b) in tuples_b.iter().enumerate() {
                            let norm_b = cartesian_primitive_normalization(exponent_b, angular_b);
                            let scale = coefficient_a * coefficient_b * norm_a * norm_b;
                            let slot = index_a * n_cart_b + index_b;
                            for axis in 0..3 {
                                // ∂/∂A_axis = 2a·(raise) − i_axis·(lower).
                                let mut value = 2.0
                                    * exponent_a
                                    * pair.v(raise(angular_a, axis), angular_b, [0, 0, 0])?;
                                if let Some(lowered) = lower(angular_a, axis) {
                                    value -= (angular_a[axis] as f64)
                                        * pair.v(lowered, angular_b, [0, 0, 0])?;
                                }
                                blocks[axis][slot] += scale * value;
                            }
                        }
                    }
                }
            }
            for axis in 0..3 {
                let cart = Matrix::from_vec(n_cart_a, n_cart_b, std::mem::take(&mut blocks[axis]))?;
                let spherical = transform_a.transpose().mul(&cart)?.mul(&transform_b)?;
                for row in 0..n_sph_a {
                    for column in 0..n_sph_b {
                        out[axis][(shell_a.ao_offset + row, shell_b.ao_offset + column)] +=
                            spherical[(row, column)];
                    }
                }
            }
        }
    }
    Ok(out)
}

fn unflatten(flat: [Matrix; 9]) -> [[Matrix; 3]; 3] {
    let mut iterator = flat.into_iter();
    let mut rows: Vec<[Matrix; 3]> = Vec::with_capacity(3);
    for _ in 0..3 {
        let a = iterator.next().expect("9 blocks");
        let b = iterator.next().expect("9 blocks");
        let c = iterator.next().expect("9 blocks");
        rows.push([a, b, c]);
    }
    let mut drain = rows.into_iter();
    let r0 = drain.next().expect("3 rows");
    let r1 = drain.next().expect("3 rows");
    let r2 = drain.next().expect("3 rows");
    [r0, r1, r2]
}

// ---------------------------------------------------------------------------
// Symmetry diagnostics (measured, never applied)
// ---------------------------------------------------------------------------

/// `max |M − Mᵀ|` — the Hermiticity defect of a real matrix.
pub fn hermiticity_defect(matrix: &Matrix) -> f64 {
    let mut worst: f64 = 0.0;
    for row in 0..matrix.nrows() {
        for column in 0..matrix.ncols() {
            worst = worst.max((matrix[(row, column)] - matrix[(column, row)]).abs());
        }
    }
    worst
}

/// `max |M + Mᵀ|` — the ANTIsymmetry defect of a real matrix.
pub fn antisymmetry_defect(matrix: &Matrix) -> f64 {
    let mut worst: f64 = 0.0;
    for row in 0..matrix.nrows() {
        for column in 0..matrix.ncols() {
            worst = worst.max((matrix[(row, column)] + matrix[(column, row)]).abs());
        }
    }
    worst
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::calculator::GxtbCalculator;
    use crate::molecule::CoordinateUnit;

    fn parameters() -> ParameterStore {
        ParameterStore::from_path("data/parameters").expect("parameter fixture")
    }

    fn scf_options() -> GeneratedScfOptions {
        GeneratedScfOptions {
            include_derivative_buffers: false,
            ..GeneratedScfOptions::default()
        }
    }

    /// The point-value machinery here must be the SAME object uses — not
    /// "close", identical — because the spin-dipole contact term and the
    /// Laplace identity tie the two families together. A drifting `m` order or
    /// a different normalization would show up as a non-zero difference.
    #[test]
    fn ao_point_values_match_the_hyperfine_machinery_bit_for_bit() {
        let calculator = GxtbCalculator::new(parameters());
        let options = scf_options();
        let molecule =
            Molecule::from_xyz_file("data/water.xyz", CoordinateUnit::Angstrom).expect("water");
        let production =
            crate::output::molden::production_shells(calculator.parameters(), &molecule, &options)
                .expect("production shells");
        let shells =
            production_coulomb_basis(calculator.parameters(), &molecule, &options).expect("basis");
        for point in [
            [0.0, 0.0, 0.0],
            [0.3, -0.7, 1.1],
            molecule.atoms()[0].position,
            molecule.atoms()[2].position,
        ] {
            let mine = ao_values_at_point(&shells, point).expect("coulomb AO values");
            let theirs = crate::magnetic::hyperfine::ao_values_at_point(&production, point)
                .expect("hyperfine AO values");
            assert_eq!(mine.len(), theirs.len());
            for (index, (a, b)) in mine.iter().zip(theirs.iter()).enumerate() {
                assert!(
                    a.to_bits() == b.to_bits(),
                    "AO {index} at {point:?}: coulomb {a:e} vs hyperfine {b:e}"
                );
            }
        }
    }

    /// The AO gradient must reproduce a central difference of the AO value.
    #[test]
    fn ao_gradients_match_a_central_difference_of_the_values() {
        let calculator = GxtbCalculator::new(parameters());
        let options = scf_options();
        let molecule =
            Molecule::from_xyz_file("data/water.xyz", CoordinateUnit::Angstrom).expect("water");
        let shells =
            production_coulomb_basis(calculator.parameters(), &molecule, &options).expect("basis");
        let point = [0.35, -0.62, 0.91];
        let analytic = ao_gradients_at_point(&shells, point).expect("gradients");
        let step = 1.0e-5;
        let mut worst: f64 = 0.0;
        let mut scale: f64 = 0.0;
        for axis in 0..3 {
            let mut plus = point;
            let mut minus = point;
            plus[axis] += step;
            minus[axis] -= step;
            let vp = ao_values_at_point(&shells, plus).expect("values");
            let vm = ao_values_at_point(&shells, minus).expect("values");
            for index in 0..vp.len() {
                let fd = (vp[index] - vm[index]) / (2.0 * step);
                worst = worst.max((fd - analytic[index][axis]).abs());
                scale = scale.max(fd.abs());
            }
        }
        assert!(
            worst <= 1.0e-7 * scale.max(1.0),
            "AO gradient vs central difference: {worst:e} (scale {scale:e})"
        );
    }

    /// Theory §13 gate (i): `Σ_α ∂²_α(1/r_N) = −4π δ(r_N)` elementwise, and
    /// therefore `Tr T = 0` for the traceless combination
    /// `T = ∂∂(1/r) + (4π/3)δδ(r)`.
    ///
    /// The two halves pin the two signs a spin-dipole implementation can get
    /// wrong independently: the Laplace sign (a flipped overall sign of the
    /// field-gradient integrals) and the contact weight (reversing the
    /// `(4π/3)` addition leaves a spurious Fermi-contact admixture of exactly
    /// `-8πδ`, i.e. twice the FC operator with the wrong sign).
    #[test]
    fn spin_dipole_laplace_identity_pins_the_contact_sign() {
        use std::f64::consts::PI;
        let calculator = GxtbCalculator::new(parameters());
        let options = scf_options();
        let molecule =
            Molecule::from_xyz_file("data/water.xyz", CoordinateUnit::Angstrom).expect("water");
        let shells =
            production_coulomb_basis(calculator.parameters(), &molecule, &options).expect("basis");
        let nucleus = molecule.atoms()[0].position;
        let grad = field_gradient_matrices(&shells, nucleus).expect("field gradient");
        let delta = delta_function_matrix(&shells, nucleus).expect("contact density");
        let nao = delta.nrows();
        let mut scale = 0.0_f64;
        let mut laplace = 0.0_f64;
        for i in 0..nao {
            for j in 0..nao {
                scale = scale.max(delta[(i, j)].abs());
                let mut trace = 0.0;
                for axis in 0..3 {
                    trace += grad[axis][axis][(i, j)];
                }
                laplace = laplace.max((trace + 4.0 * PI * delta[(i, j)]).abs());
            }
        }
        assert!(
            scale > 0.0,
            "the contact density vanishes: the Laplace gate would be vacuous"
        );
        assert!(
            laplace <= 1.0e-10 * scale,
            "Laplace identity violated: {laplace:e} on scale {scale:e}"
        );
        let tensor = spin_dipole_matrices(&shells, nucleus).expect("spin dipole");
        let mut trace = 0.0_f64;
        for i in 0..nao {
            for j in 0..nao {
                let mut sum = 0.0;
                for axis in 0..3 {
                    sum += tensor[axis][axis][(i, j)];
                }
                trace = trace.max(sum.abs());
            }
        }
        assert!(
            trace <= 1.0e-10 * scale,
            "the spin-dipole tensor is not traceless: {trace:e} on scale {scale:e}"
        );
    }

    /// The spin-dipole tensor is symmetric and rotates as a rank-2 Cartesian
    /// tensor. Rotating the whole molecule (same atom order, so the AO
    /// indices align) must give `T' = R T Rᵀ` elementwise.
    #[test]
    fn spin_dipole_is_symmetric_and_rotation_covariant() {
        let calculator = GxtbCalculator::new(parameters());
        let options = scf_options();
        let molecule =
            Molecule::from_xyz_file("data/water.xyz", CoordinateUnit::Angstrom).expect("water");
        let shells =
            production_coulomb_basis(calculator.parameters(), &molecule, &options).expect("basis");
        let tensor = spin_dipole_matrices(&shells, molecule.atoms()[0].position).expect("SD");
        let nao = tensor[0][0].nrows();
        let mut scale = 0.0_f64;
        let mut asymmetry = 0.0_f64;
        for alpha in 0..3 {
            for beta in 0..3 {
                for i in 0..nao {
                    for j in 0..nao {
                        scale = scale.max(tensor[alpha][beta][(i, j)].abs());
                        asymmetry = asymmetry
                            .max((tensor[alpha][beta][(i, j)] - tensor[beta][alpha][(i, j)]).abs());
                    }
                }
            }
        }
        assert!(scale > 0.0, "the spin-dipole tensor vanishes");
        assert!(
            asymmetry <= 1.0e-12 * scale,
            "spin-dipole tensor not symmetric: {asymmetry:e} on {scale:e}"
        );
        // Rotation covariance on the S-subspace. A 90° rotation MIXES the p
        // components (p_x -> p_y), so full-AO covariance would need the
        // angular rotation matrices; s functions are invariant (D = +1), and
        // the H 1s (plus O 1s) shells give a non-trivial subspace.
        let mut s_aos = Vec::new();
        for shell in shells.iter() {
            if shell.angular_momentum == 0 {
                s_aos.push(shell.ao_offset);
            }
        }
        assert!(
            s_aos.len() >= 2,
            "no s-shell pair to test rotation covariance on"
        );
        // 90° about z: (x, y, z) -> (-y, x, z).
        let rotation = [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]];
        let rotated_atoms: Vec<crate::molecule::Atom> = molecule
            .atoms()
            .iter()
            .map(|atom| crate::molecule::Atom {
                atomic_number: atom.atomic_number,
                position: [-atom.position[1], atom.position[0], atom.position[2]],
            })
            .collect();
        let rotated = Molecule::new(rotated_atoms, molecule.total_charge()).expect("rotated water");
        let rotated_shells =
            production_coulomb_basis(calculator.parameters(), &rotated, &options).expect("basis");
        let rotated_tensor =
            spin_dipole_matrices(&rotated_shells, rotated.atoms()[0].position).expect("SD'");
        let mut worst = 0.0_f64;
        for alpha in 0..3 {
            for beta in 0..3 {
                for &i in &s_aos {
                    for &j in &s_aos {
                        let mut expect = 0.0;
                        for gamma in 0..3 {
                            for delta in 0..3 {
                                expect += rotation[alpha][gamma]
                                    * rotation[beta][delta]
                                    * tensor[gamma][delta][(i, j)];
                            }
                        }
                        worst = worst.max((rotated_tensor[alpha][beta][(i, j)] - expect).abs());
                    }
                }
            }
        }
        assert!(
            worst <= 1.0e-8 * scale,
            "spin-dipole rotation covariance violated: {worst:e} on {scale:e}"
        );
    }

    /// `⟨μ|(r_N × ∇)/r_N³|ν⟩` is real antisymmetric (the operator is
    /// anti-Hermitian) and rotates as an axial vector. Both are exact
    /// identities of the integrals, so the bounds are tight.
    #[test]
    fn pso_matrices_are_antisymmetric_and_rotate_as_axial_vectors() {
        let calculator = GxtbCalculator::new(parameters());
        let options = scf_options();
        let molecule =
            Molecule::from_xyz_file("data/water.xyz", CoordinateUnit::Angstrom).expect("water");
        let shells =
            production_coulomb_basis(calculator.parameters(), &molecule, &options).expect("basis");
        let matrices = pso_matrices(&shells, molecule.atoms()[0].position).expect("PSO");
        let nao = matrices[0].nrows();
        let mut scale = 0.0_f64;
        let mut defect = 0.0_f64;
        for block in &matrices {
            for i in 0..nao {
                for j in 0..nao {
                    scale = scale.max(block[(i, j)].abs());
                    defect = defect.max((block[(i, j)] + block[(j, i)]).abs());
                }
            }
        }
        assert!(scale > 0.0, "the PSO matrices vanish");
        assert!(
            defect <= 1.0e-12 * scale,
            "PSO matrices not antisymmetric: {defect:e} on {scale:e}"
        );
        // Axial-vector rotation on the s-subspace (p components mix, as
        // above; s functions are invariant).
        let mut s_aos = Vec::new();
        for shell in shells.iter() {
            if shell.angular_momentum == 0 {
                s_aos.push(shell.ao_offset);
            }
        }
        assert!(
            s_aos.len() >= 2,
            "no s-shell pair to test rotation covariance on"
        );
        let rotation = [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]];
        let rotated_atoms: Vec<crate::molecule::Atom> = molecule
            .atoms()
            .iter()
            .map(|atom| crate::molecule::Atom {
                atomic_number: atom.atomic_number,
                position: [-atom.position[1], atom.position[0], atom.position[2]],
            })
            .collect();
        let rotated = Molecule::new(rotated_atoms, molecule.total_charge()).expect("rotated water");
        let rotated_shells =
            production_coulomb_basis(calculator.parameters(), &rotated, &options).expect("basis");
        let rotated_matrices =
            pso_matrices(&rotated_shells, rotated.atoms()[0].position).expect("PSO'");
        let mut worst = 0.0_f64;
        for alpha in 0..3 {
            for &i in &s_aos {
                for &j in &s_aos {
                    let mut expect = 0.0;
                    for beta in 0..3 {
                        expect += rotation[alpha][beta] * matrices[beta][(i, j)];
                    }
                    worst = worst.max((rotated_matrices[alpha][(i, j)] - expect).abs());
                }
            }
        }
        assert!(
            worst <= 1.0e-8 * scale,
            "PSO axial-vector rotation violated: {worst:e} on {scale:e}"
        );
    }
}
