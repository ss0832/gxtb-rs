// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! The OPERATOR-VALUED London phase in closed form: contracted-Gaussian moment
//! integrals carrying `exp(i u·(r − R_mid))` exactly, to ALL orders in `B`
//! (design §8.1 (molecular GIAO conventions) — the object
//! [`super::field::LondonPhaseModel::FullOperator`] is built from).
//!
//! # The closed form, derived
//!
//! The London pair phase of §8.1 is `exp((i/2c) B·(R_μν × r)) = exp(i u·r)`
//! with the pair WAVE VECTOR
//!
//! ```text
//!   u_μν := (1/2c) (B × R_μν) ,   R_μν = R_μ − R_ν .
//! ```
//!
//! For two Cartesian Gaussian primitives on `A` and `B` with exponents `a`,
//! `b`, the Gaussian product theorem gives `p = a + b`,
//! `P = (aA + bB)/p`, and completing the square in the exponent
//!
//! ```text
//!   e^{−p(r−P)²} e^{i u·r} = e^{−p (r − P′)²} · e^{i u·P} · e^{−|u|²/(4p)} ,
//!   P′ := P + i u/(2p)  (a COMPLEX product centre).
//! ```
//!
//! So the whole operator phase is (i) a REAL Gaussian damping `e^{−|u|²/4p}`,
//! (ii) the scalar `e^{iu·P}`, and (iii) the ORDINARY Cartesian moment
//! recursion evaluated at a complex product centre. Two exact facts make this
//! the right decomposition for this crate:
//!
//! - `u ⊥ R_μν` by construction, and both `P` and the pair midpoint
//!   `R_mid = ½(R_μ + R_ν)` lie ON the `R_μν` axis, so `u·P = u·R_mid`
//!   EXACTLY — independently of the exponents. The scalar (ii) is therefore
//!   the Peierls phase `Θ_μν = exp((i/2c) B·(R_μ × R_ν))` for every primitive
//!   pair of the shell pair, and it factors out of the contraction.
//! - What is left, `W := Θ̄ ∘ (the full block)`, is the MIDPOINT-REFERRED
//!   operator factor `⟨μ| (r−o)^n e^{i u·(r − R_mid)} |ν⟩`. It is complex
//!   HERMITIAN (swapping `μ ↔ ν` flips `u` and conjugates every complex shift)
//!   and equals the production real block at `B = 0`.
//!
//! Hence the exact statement this module serves:
//!
//! ```text
//!   (full operator phase) = Θ ∘ W ,     W = (production block) + Δ ,
//! ```
//!
//! and only `Δ` is new. The Peierls evaluation of
//! [`super::field`] is the same expression with `W → production block`, i.e.
//! `Δ ≡ 0`; the difference between the two Hamiltonians IS `Δ`.
//!
//! # Why the routines here return `Δ`, not `W`
//!
//! `Δ` is evaluated as `(this module at u) − (this module at u = 0)`, i.e. as
//! a difference of two numbers produced by ONE code path. That buys two
//! things a direct evaluation of `W` cannot:
//!
//! - **the zero-field bit-identity is structural**. At `B = 0` the two
//!   evaluations have bit-identical inputs, so `Δ` is `0.0` bit for bit and
//!   `W` is the production block bit for bit — no reliance on this module
//!   reproducing `moment_cgto_multi`'s exact operation order.
//! - **the same holds per pair**: every SAME-CENTRE block has `u = 0`
//!   (`R_μν = 0`), so `Δ` vanishes there identically, and the overlap
//!   regularizer `overlap_diagonal_shift` — which lives on the diagonal and is
//!   not an integral — is carried through untouched.
//!
//! The absolute SCALE of `Δ` still depends on this module agreeing with
//! production at `u = 0`; that is not assumed, it is MEASURED
//! (`the_london_engine_reproduces_production_at_zero_field`, 0.0 exactly on
//! water's overlap and scaled-overlap blocks).
//!
//! # Scope
//!
//! Plain contracted-Gaussian moment integrals only — the same class
//! [`crate::formula::overlap::moment_cgto_multi`] covers, which is what the
//! AO overlap, the H0 scaled overlap `S̃`, the AES moment blocks and the ACP
//! projector overlaps are all built from. No Boys function, no new recursion.

use crate::error::Result;
use crate::formula::ContractedGaussian;
use crate::formula::cartesian_primitive_normalization;
use crate::formula::overlap::{gaussian_moment, moment_cgto_multi};
use crate::matrix::Matrix;

/// `C(n, k)` for the small integers a Cartesian shell needs (exact in `f64`).
fn binomial(n: usize, k: usize) -> f64 {
    if k > n {
        return 0.0;
    }
    let mut result = 1.0_f64;
    for step in 0..k {
        result = result * (n - step) as f64 / (step + 1) as f64;
    }
    result
}

/// `(re, im)` powers `z^0 … z^order` of one complex shift.
fn complex_powers(re: f64, im: f64, order: usize) -> (Vec<f64>, Vec<f64>) {
    let mut pr = vec![0.0; order + 1];
    let mut pi = vec![0.0; order + 1];
    pr[0] = 1.0;
    for index in 1..=order {
        pr[index] = pr[index - 1] * re - pi[index - 1] * im;
        pi[index] = pr[index - 1] * im + pi[index - 1] * re;
    }
    (pr, pi)
}

/// The 1D moment integrals `∫ (x−A)^i (x−B)^j (x−o)^q e^{−p(x−P′)²} dx` for
/// `q = 0 … out.len()−1`, with the COMPLEX product centre `P′ = P + i w/(2p)`
/// and the real damping `e^{−w²/(4p)}` folded in.
///
/// A transliteration of the private `moment_1d_orders` of
/// [`crate::formula::overlap`] with exactly one change — the three shifts
/// `P′−A`, `P′−B`, `P′−o` are complex — so `w = 0` reproduces it.
#[allow(clippy::too_many_arguments)]
pub(super) fn london_moment_1d_orders(
    i: usize,
    j: usize,
    exponent_a: f64,
    exponent_b: f64,
    center_a: f64,
    center_b: f64,
    moment_origin: f64,
    wave: f64,
    out_re: &mut [f64],
    out_im: &mut [f64],
) {
    let p = exponent_a + exponent_b;
    let product_center = (exponent_a * center_a + exponent_b * center_b) / p;
    let mu = exponent_a * exponent_b / p;
    let shift = wave / (2.0 * p);
    let prefactor = (-mu * (center_a - center_b).powi(2)).exp() * (-wave * wave / (4.0 * p)).exp();
    let qmax = out_re.len().saturating_sub(1);
    let (pa_re, pa_im) = complex_powers(product_center - center_a, shift, i);
    let (pb_re, pb_im) = complex_powers(product_center - center_b, shift, j);
    let (pq_re, pq_im) = complex_powers(product_center - moment_origin, shift, qmax);
    for q in 0..=qmax {
        let mut sum_re = 0.0;
        let mut sum_im = 0.0;
        for m in 0..=i {
            for n in 0..=j {
                for t in 0..=q {
                    let power = m + n + t;
                    let weight = binomial(i, m)
                        * binomial(j, n)
                        * binomial(q, t)
                        * gaussian_moment(power, p);
                    // (P′−A)^{i−m} (P′−B)^{j−n} (P′−o)^{q−t}
                    let (ab_re, ab_im) = (
                        pa_re[i - m] * pb_re[j - n] - pa_im[i - m] * pb_im[j - n],
                        pa_re[i - m] * pb_im[j - n] + pa_im[i - m] * pb_re[j - n],
                    );
                    sum_re += weight * (ab_re * pq_re[q - t] - ab_im * pq_im[q - t]);
                    sum_im += weight * (ab_re * pq_im[q - t] + ab_im * pq_re[q - t]);
                }
            }
        }
        out_re[q] = prefactor * sum_re;
        out_im[q] = prefactor * sum_im;
    }
}

/// `Δ_n = ⟨a| (r−o)^n e^{i u·(r − R_mid)} |b⟩ − ⟨a| (r−o)^n |b⟩` for a list of
/// Cartesian moment powers, over CONTRACTED Gaussians.
///
/// The subtraction is taken per PRIMITIVE PAIR, against the same routine at
/// `u = 0`, so `u = 0` gives exactly `0.0` (module docs).
#[allow(clippy::too_many_arguments)]
pub(crate) fn london_moment_delta_cgto_multi(
    a: &ContractedGaussian,
    b: &ContractedGaussian,
    moment_origin: [f64; 3],
    wave: [f64; 3],
    moment_powers: &[[usize; 3]],
    out_re: &mut [f64],
    out_im: &mut [f64],
) -> Result<()> {
    let mut max_order = [0usize; 3];
    for power in moment_powers {
        for axis in 0..3 {
            max_order[axis] = max_order[axis].max(power[axis]);
        }
    }
    let mut phased_re: [Vec<f64>; 3] = std::array::from_fn(|a| vec![0.0; max_order[a] + 1]);
    let mut phased_im: [Vec<f64>; 3] = std::array::from_fn(|a| vec![0.0; max_order[a] + 1]);
    let mut bare_re: [Vec<f64>; 3] = std::array::from_fn(|a| vec![0.0; max_order[a] + 1]);
    let mut bare_im: [Vec<f64>; 3] = std::array::from_fn(|a| vec![0.0; max_order[a] + 1]);
    out_re.fill(0.0);
    out_im.fill(0.0);
    for &primitive_a in &a.primitives {
        let norm_a = cartesian_primitive_normalization(primitive_a.exponent, primitive_a.angular);
        for &primitive_b in &b.primitives {
            let norm_b =
                cartesian_primitive_normalization(primitive_b.exponent, primitive_b.angular);
            let scale = primitive_a.coefficient * primitive_b.coefficient * norm_a * norm_b;
            for axis in 0..3 {
                london_moment_1d_orders(
                    primitive_a.angular[axis],
                    primitive_b.angular[axis],
                    primitive_a.exponent,
                    primitive_b.exponent,
                    a.center[axis],
                    b.center[axis],
                    moment_origin[axis],
                    wave[axis],
                    &mut phased_re[axis],
                    &mut phased_im[axis],
                );
                london_moment_1d_orders(
                    primitive_a.angular[axis],
                    primitive_b.angular[axis],
                    primitive_a.exponent,
                    primitive_b.exponent,
                    a.center[axis],
                    b.center[axis],
                    moment_origin[axis],
                    0.0,
                    &mut bare_re[axis],
                    &mut bare_im[axis],
                );
            }
            for (index, power) in moment_powers.iter().enumerate() {
                let (mut re, mut im) = (1.0_f64, 0.0_f64);
                let (mut zre, mut zim) = (1.0_f64, 0.0_f64);
                for axis in 0..3 {
                    let (fr, fi) = (phased_re[axis][power[axis]], phased_im[axis][power[axis]]);
                    let next_re = re * fr - im * fi;
                    im = re * fi + im * fr;
                    re = next_re;
                    let (br, bi) = (bare_re[axis][power[axis]], bare_im[axis][power[axis]]);
                    let next_zre = zre * br - zim * bi;
                    zim = zre * bi + zim * br;
                    zre = next_zre;
                }
                out_re[index] += scale * (re - zre);
                out_im[index] += scale * (im - zim);
            }
        }
    }
    Ok(())
}

/// The three `x, y, z` Cartesian powers.
pub(crate) const OVERLAP_POWERS: [[usize; 3]; 1] = [[0, 0, 0]];

/// Imaginary coefficient of the midpoint-referred phase for a unit field.
/// Adding one Cartesian power evaluates each factor of `u·(r−R_mid)`
/// directly, including the constant when the operator has a different origin.
pub(crate) fn london_cartesian_first_moments(
    left_functions: &[ContractedGaussian],
    right_functions: &[ContractedGaussian],
    moment_origin: [f64; 3],
    midpoint: [f64; 3],
    wave: [f64; 3],
    moment_powers: &[[usize; 3]],
) -> Result<Vec<Matrix>> {
    let (rows, cols) = (left_functions.len(), right_functions.len());
    let mut blocks = vec![Matrix::zeros(rows, cols); moment_powers.len()];
    let powers: Vec<_> = moment_powers
        .iter()
        .flat_map(|power| {
            std::iter::once(*power).chain((0..3).map(|axis| {
                let mut raised = *power;
                raised[axis] += 1;
                raised
            }))
        })
        .collect();
    let offset = (0..3)
        .map(|axis| wave[axis] * (moment_origin[axis] - midpoint[axis]))
        .sum::<f64>();
    let mut values = vec![0.0; powers.len()];
    for (row, left) in left_functions.iter().enumerate() {
        for (col, right) in right_functions.iter().enumerate() {
            moment_cgto_multi(left, right, moment_origin, &powers, &mut values)?;
            for (block, integral) in blocks.iter_mut().zip(values.chunks_exact(4)) {
                block[(row, col)] = offset * integral[0]
                    + (0..3)
                        .map(|axis| wave[axis] * integral[axis + 1])
                        .sum::<f64>();
            }
        }
    }
    Ok(blocks)
}

/// `Δ` of a CARTESIAN shell-pair block, one `(re, im)` pair per moment power.
///
/// `left_functions` / `right_functions` are the same contracted Cartesian
/// functions production feeds its own builder, so the pair `(Δ, production
/// block)` refers to one and the same integral.
pub(crate) fn london_cartesian_delta_blocks(
    left_functions: &[ContractedGaussian],
    right_functions: &[ContractedGaussian],
    moment_origin: [f64; 3],
    wave: [f64; 3],
    moment_powers: &[[usize; 3]],
) -> Result<Vec<(Matrix, Matrix)>> {
    let (rows, cols) = (left_functions.len(), right_functions.len());
    let mut blocks: Vec<(Matrix, Matrix)> = moment_powers
        .iter()
        .map(|_| (Matrix::zeros(rows, cols), Matrix::zeros(rows, cols)))
        .collect();
    let mut values_re = vec![0.0; moment_powers.len()];
    let mut values_im = vec![0.0; moment_powers.len()];
    for (row, left) in left_functions.iter().enumerate() {
        for (col, right) in right_functions.iter().enumerate() {
            london_moment_delta_cgto_multi(
                left,
                right,
                moment_origin,
                wave,
                moment_powers,
                &mut values_re,
                &mut values_im,
            )?;
            for (index, block) in blocks.iter_mut().enumerate() {
                block.0[(row, col)] = values_re[index];
                block.1[(row, col)] = values_im[index];
            }
        }
    }
    Ok(blocks)
}

/// The pair wave vector `u = (1/2c)(B × (left − right))` and the pair midpoint.
pub(crate) fn pair_wave_vector(
    field: [f64; 3],
    left: [f64; 3],
    right: [f64; 3],
) -> ([f64; 3], [f64; 3]) {
    let scale = 1.0 / (2.0 * super::giao::SPEED_OF_LIGHT_AU);
    let bond = [left[0] - right[0], left[1] - right[1], left[2] - right[2]];
    let wave = [
        scale * (field[1] * bond[2] - field[2] * bond[1]),
        scale * (field[2] * bond[0] - field[0] * bond[2]),
        scale * (field[0] * bond[1] - field[1] * bond[0]),
    ];
    let midpoint = [
        0.5 * (left[0] + right[0]),
        0.5 * (left[1] + right[1]),
        0.5 * (left[2] + right[2]),
    ];
    (wave, midpoint)
}

/// The atom that carries a moment operator's origin.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum MomentCentre {
    Left,
    Right,
}

/// One 1D factor of [`london_moment_1d_orders`] for a single moment order,
/// with its partial derivatives in the bra centre, the moment origin and the
/// wave component. `(re, im)` throughout.
#[derive(Clone, Copy, Debug, Default)]
struct Factor {
    value: [f64; 2],
    centre_a: [f64; 2],
    origin: [f64; 2],
    wave: [f64; 2],
}

fn complex_product(a: [f64; 2], b: [f64; 2]) -> [f64; 2] {
    [a[0] * b[0] - a[1] * b[1], a[0] * b[1] + a[1] * b[0]]
}

/// The 1D factors for `q = 0 … out.len()−1`, differentiated in closed form.
///
/// With `z₁ = P−A+is`, `z₂ = P−B+is`, `z₃ = P−o+is`, `s = w/2p`, the integral
/// is `K(A,B) e^{−w²/4p} f(z₁, z₂, z₃)`, `f` a polynomial. At fixed `B`, `o`
/// and `w`, `∂_A z₁ = −b/p`, `∂_A z₂ = ∂_A z₃ = a/p`; `∂_o z₃ = −1`; and
/// `∂_w z_k = i/2p` for all three.
#[allow(clippy::too_many_arguments)]
fn london_moment_1d_derivatives(
    i: usize,
    j: usize,
    exponent_a: f64,
    exponent_b: f64,
    center_a: f64,
    center_b: f64,
    moment_origin: f64,
    wave: f64,
    out: &mut [Factor],
) {
    let p = exponent_a + exponent_b;
    let product_center = (exponent_a * center_a + exponent_b * center_b) / p;
    let mu = exponent_a * exponent_b / p;
    let shift = wave / (2.0 * p);
    let bond = center_a - center_b;
    let prefactor = (-mu * bond.powi(2)).exp() * (-wave * wave / (4.0 * p)).exp();
    let qmax = out.len().saturating_sub(1);
    let (pa_re, pa_im) = complex_powers(product_center - center_a, shift, i);
    let (pb_re, pb_im) = complex_powers(product_center - center_b, shift, j);
    let (pq_re, pq_im) = complex_powers(product_center - moment_origin, shift, qmax);
    let lowered = |re: &[f64], im: &[f64], power: usize| -> [f64; 2] {
        if power == 0 {
            [0.0; 2]
        } else {
            let n = power as f64;
            [n * re[power - 1], n * im[power - 1]]
        }
    };
    for (q, factor) in out.iter_mut().enumerate() {
        // f and its three partial derivatives in z₁, z₂, z₃.
        let mut sums = [[0.0_f64; 2]; 4];
        for m in 0..=i {
            let za = [pa_re[i - m], pa_im[i - m]];
            let dza = lowered(&pa_re, &pa_im, i - m);
            for n in 0..=j {
                let zb = [pb_re[j - n], pb_im[j - n]];
                let dzb = lowered(&pb_re, &pb_im, j - n);
                let ab = complex_product(za, zb);
                let dab = [complex_product(dza, zb), complex_product(za, dzb)];
                for t in 0..=q {
                    let weight = binomial(i, m)
                        * binomial(j, n)
                        * binomial(q, t)
                        * gaussian_moment(m + n + t, p);
                    if weight == 0.0 {
                        continue;
                    }
                    let zq = [pq_re[q - t], pq_im[q - t]];
                    let dzq = lowered(&pq_re, &pq_im, q - t);
                    for (sum, term) in sums.iter_mut().zip([
                        complex_product(ab, zq),
                        complex_product(dab[0], zq),
                        complex_product(dab[1], zq),
                        complex_product(ab, dzq),
                    ]) {
                        sum[0] += weight * term[0];
                        sum[1] += weight * term[1];
                    }
                }
            }
        }
        let [value, d1, d2, d3] = sums;
        for part in 0..2 {
            factor.value[part] = prefactor * value[part];
            factor.centre_a[part] = prefactor
                * (-2.0 * mu * bond * value[part] - exponent_b / p * d1[part]
                    + exponent_a / p * (d2[part] + d3[part]));
            factor.origin[part] = -prefactor * d3[part];
        }
        // i(d₁+d₂+d₃)/2p − (w/2p) f
        let total = [d1[0] + d2[0] + d3[0], d1[1] + d2[1] + d3[1]];
        factor.wave = [
            prefactor * (-total[1] / (2.0 * p) - shift * value[0]),
            prefactor * (total[0] / (2.0 * p) - shift * value[1]),
        ];
    }
}

/// `dΔ/dA` of a CARTESIAN shell-pair block for a displacement of the bra
/// centre `A`: one `[(re, im); 3]` per moment power.
///
/// The wave `u = (1/2c) B×(A−B)` follows the centres, and the origin moves
/// with `A` when the operator is centred there. The product centre and the
/// pair midpoint both lie on the bond, so the phase reference never enters.
/// Every block depends on the centres through `A − B` alone, so `dΔ/dB` is
/// the negative of this.
///
/// A pair whose bond is parallel to the field has `u = 0` and `Δ = 0`, but a
/// nonzero derivative. Callers may skip coincident centres only.
pub(crate) fn london_cartesian_delta_centre_gradient(
    left_functions: &[ContractedGaussian],
    right_functions: &[ContractedGaussian],
    origin: MomentCentre,
    field: [f64; 3],
    moment_powers: &[[usize; 3]],
) -> Vec<[(Matrix, Matrix); 3]> {
    let (rows, cols) = (left_functions.len(), right_functions.len());
    let mut blocks: Vec<[(Matrix, Matrix); 3]> = moment_powers
        .iter()
        .map(|_| std::array::from_fn(|_| (Matrix::zeros(rows, cols), Matrix::zeros(rows, cols))))
        .collect();
    let mut max_order = [0usize; 3];
    for power in moment_powers {
        for axis in 0..3 {
            max_order[axis] = max_order[axis].max(power[axis]);
        }
    }
    let table = || -> [Vec<Factor>; 3] {
        std::array::from_fn(|axis| vec![Factor::default(); max_order[axis] + 1])
    };
    let mut phased = table();
    let mut bare = table();
    let scale_b = 1.0 / (2.0 * super::giao::SPEED_OF_LIGHT_AU);
    // du_c/dA_a = (1/2c) (B × e_a)_c, stored as [a][c].
    let wave_response = [
        [0.0, scale_b * field[2], -scale_b * field[1]],
        [-scale_b * field[2], 0.0, scale_b * field[0]],
        [scale_b * field[1], -scale_b * field[0], 0.0],
    ];
    let origin_moves = origin == MomentCentre::Left;
    for (row, left) in left_functions.iter().enumerate() {
        for (col, right) in right_functions.iter().enumerate() {
            let (wave, _) = pair_wave_vector(field, left.center, right.center);
            let moment_origin = if origin_moves { left.center } else { right.center };
            for &a in &left.primitives {
                let norm_a = cartesian_primitive_normalization(a.exponent, a.angular);
                for &b in &right.primitives {
                    let norm_b = cartesian_primitive_normalization(b.exponent, b.angular);
                    let scale = a.coefficient * b.coefficient * norm_a * norm_b;
                    if scale == 0.0 {
                        continue;
                    }
                    for axis in 0..3 {
                        for (target, component) in
                            [(&mut phased[axis], wave[axis]), (&mut bare[axis], 0.0)]
                        {
                            london_moment_1d_derivatives(
                                a.angular[axis],
                                b.angular[axis],
                                a.exponent,
                                b.exponent,
                                left.center[axis],
                                right.center[axis],
                                moment_origin[axis],
                                component,
                                target,
                            );
                        }
                    }
                    for (block, power) in blocks.iter_mut().zip(moment_powers) {
                        let p: [Factor; 3] = std::array::from_fn(|c| phased[c][power[c]]);
                        let z: [Factor; 3] = std::array::from_fn(|c| bare[c][power[c]]);
                        let others = |f: &[Factor; 3], c: usize| {
                            complex_product(f[(c + 1) % 3].value, f[(c + 2) % 3].value)
                        };
                        let rest: [[f64; 2]; 3] = std::array::from_fn(|c| others(&p, c));
                        for axis in 0..3 {
                            let direct = |f: &Factor| -> [f64; 2] {
                                if origin_moves {
                                    [f.centre_a[0] + f.origin[0], f.centre_a[1] + f.origin[1]]
                                } else {
                                    f.centre_a
                                }
                            };
                            let mut sum = complex_product(direct(&p[axis]), rest[axis]);
                            for c in 0..3 {
                                let response = wave_response[axis][c];
                                if response != 0.0 {
                                    let term = complex_product(p[c].wave, rest[c]);
                                    sum[0] += response * term[0];
                                    sum[1] += response * term[1];
                                }
                            }
                            let zero = complex_product(direct(&z[axis]), others(&z, axis));
                            block[axis].0[(row, col)] += scale * (sum[0] - zero[0]);
                            block[axis].1[(row, col)] += scale * (sum[1] - zero[1]);
                        }
                    }
                }
            }
        }
    }
    blocks
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::formula::ContractedGaussian;

    /// `dΔ/dA` against a Richardson-extrapolated central difference of the
    /// production `Δ`, at a field large enough that the wave derivative
    /// dominates, on both origins, for s through f functions and moment
    /// powers up to two. Includes a bond along the field, where `Δ = 0`.
    #[test]
    fn the_centre_gradient_matches_the_difference_of_the_operator_blocks() {
        let powers = [[0, 0, 0], [1, 0, 0], [0, 1, 1], [0, 0, 2]];
        let angular = [[0, 0, 0], [1, 0, 0], [0, 1, 1], [1, 0, 2]];
        let shell = |center: [f64; 3], shift: f64| -> Vec<ContractedGaussian> {
            angular
                .iter()
                .map(|&l| {
                    let primitive = |exponent, coefficient| crate::formula::overlap::CartesianGaussianPrimitiveT {
                        exponent,
                        coefficient,
                        angular: l,
                    };
                    ContractedGaussian {
                        center,
                        primitives: vec![primitive(0.7 + shift, 0.6), primitive(1.9 - shift, -0.3)],
                    }
                })
                .collect()
        };
        let field = [40.0, -25.0, 60.0];
        for (a, b) in [
            ([0.3, -0.2, 0.5], [-0.9, 0.7, 1.4]),
            ([0.0, 0.0, 0.0], [-0.4, 0.25, -0.6]),
        ] {
            let right = shell(b, 0.2);
            for origin in [MomentCentre::Left, MomentCentre::Right] {
                let analytic = london_cartesian_delta_centre_gradient(
                    &shell(a, 0.0),
                    &right,
                    origin,
                    field,
                    &powers,
                );
                let blocks = |axis: usize, step: f64| {
                    let mut moved = a;
                    moved[axis] += step;
                    let (wave, _) = pair_wave_vector(field, moved, b);
                    let o = if origin == MomentCentre::Left { moved } else { b };
                    london_cartesian_delta_blocks(&shell(moved, 0.0), &right, o, wave, &powers)
                        .unwrap()
                };
                let mut worst = 0.0_f64;
                let mut largest = 0.0_f64;
                for axis in 0..3 {
                    let h = 2.0e-3;
                    let sets = [blocks(axis, h), blocks(axis, -h), blocks(axis, 2.0 * h), blocks(axis, -2.0 * h)];
                    for index in 0..powers.len() {
                        for part in 0..2 {
                            let pick = |m: &(Matrix, Matrix), r, c| if part == 0 { m.0[(r, c)] } else { m.1[(r, c)] };
                            for r in 0..angular.len() {
                                for c in 0..angular.len() {
                                    let v: Vec<f64> = sets.iter().map(|s| pick(&s[index], r, c)).collect();
                                    let fd = (8.0 * (v[0] - v[1]) - (v[2] - v[3])) / (12.0 * h);
                                    let an = pick(&analytic[index][axis], r, c);
                                    worst = worst.max((fd - an).abs());
                                    largest = largest.max(an.abs());
                                }
                            }
                        }
                    }
                }
                println!("operator gradient {origin:?}: worst {worst:.3e} of {largest:.3e}");
                assert!(largest > 1.0e-2 && worst < 1.0e-9);
            }
        }
    }
}
