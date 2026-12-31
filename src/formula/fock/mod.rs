// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.

use crate::error::{GxtbError, Result};
use crate::formula::special::{SQRT_PI, erf};
use crate::jet::{LhsOps, Scalar};
use crate::matrix::Matrix;

/// Combined shell weight `w = avg(U_i, U_j; xi) * sqrt(F_i F_j)` used inside the
/// MFX exchange kernel denominator, where `U` is the exchange shell hardness
/// (`ps_fock_shell_hubbard * pa_hubbard_parameter`) and `F` is the offdiagonal-l
/// scale (`pg_fock_offdiag_l`).
/// GENERIC over the scalar (periodic NN-xTB): the exchange hardnesses `u_a`, `u_b`
/// carry the Jet when the `hubbard` parameter direction is seeded, while the
/// off-diagonal scales and the averaging exponent are plain `f64` because no
/// parameter class moves them.
///
/// Every expression keeps its ORIGINAL ASSOCIATION, and `impl Scalar for f64`
/// forwards to the same `f64` intrinsics, so instantiating at `T = f64` is the
/// former body operation for operation — this is a genericisation, not a
/// rewrite, and `tests/bitparity_snapshots.rs` is what says so.
pub fn mfx_shell_weight<T: Scalar>(u_a: T, u_b: T, f_a: f64, f_b: f64, xi: f64) -> T
where
    f64: LhsOps<T>,
{
    avg_mfx_hardness(u_a, u_b, xi) * offdiag_root(f_a, f_b)
}

/// `sqrt(F_a F_b)` — the pure-`f64` half of [`mfx_shell_weight`].
///
/// It lives OUTSIDE the generic body on purpose. Inside a function carrying
/// `f64: LhsOps<T>`, that where-clause bound is what the compiler reaches for
/// when it resolves `f64 * _`, so even `f_a * f_b` between two concrete
/// `f64`s is typed as `f64 * T -> T` and fails. Pure-`f64` arithmetic
/// therefore has to be computed where the bound is not in scope. Same values,
/// same order, no bound in sight.
#[inline]
fn offdiag_root(f_a: f64, f_b: f64) -> f64 {
    (f_a * f_b).sqrt()
}

/// The `xi`-only quantities of [`avg_mfx_hardness`]: the two branch tests and
/// the two exponents, computed outside the generic body for the reason
/// [`offdiag_root`] gives.
///
/// Returns `(xi - 2, xi - 1, xi/2, 2^(xi-1))`.
#[inline]
fn mfx_hardness_exponents(xi: f64) -> (f64, f64, f64, f64) {
    (xi - 2.0, xi - 1.0, 0.5 * xi, 2.0_f64.powf(xi - 1.0))
}

/// Off-site (different-atom) MFX exchange interaction kernel.
///
/// Shell-resolved gamma used by the g-xTB exchange path:
///
/// ```text
/// gamma = (alpha + (1 - alpha) * erf(omega * r)) / (r + exp(-a r) / w)
/// a     = k0 + k1 * r0
/// ```
///
/// where `w = mfx_shell_weight(...)`, `r0` is the scaled vdW pair reference
/// distance, `k0 = exchange_mfx_scalar_2`, and `k1 = exchange_literal_4`.
pub fn mfx_offsite_gamma(r: f64, w: f64, r0: f64, alpha: f64, omega: f64, k0: f64, k1: f64) -> f64 {
    // No `r == 0` guard: the kernel is finite there (`γ(0) = α·w`, since
    // `den(0) = 1/w`), and every production caller reaches this function for
    // DIFFERENT-atom shell pairs only (`charge_kernels` routes same-atom
    // pairs to the on-site kernel or skips them), so a coincident pair was
    // never a reachable input. The former `return 0.0` was a dead branch
    // that also made the `Scalar` twin carry a value branch (design §1.2).
    let num = alpha + (1.0 - alpha) * erf(omega * r);
    let a = k0 + k1 * r0;
    let den = r + (-a * r).exp() / w;
    num / den
}

/// The VALUE path of [`mfx_offsite_gamma`] over a generic
/// [`Scalar`] — the twin the frozen-kernel engine
/// (`crate::response::kernel_jet`) differentiates when it builds the MFX
/// shell kernel over Jet-valued pair distances (design §1.3 L3: the production
/// routine keeps its name and its `f64` body; the twin is gated against it
/// bit for bit on a 1000-point grid in `legacy_gates`).
///
/// The two `f64 ∘ f64` sub-expressions of the original (`1 − α` and
/// `k0 + k1·r0`) are hoisted into `one_minus_alpha` and
/// `mfx_exponent`: inside a body carrying `where f64: LhsOps<T>` an
/// `f64 + f64` resolves against the param-env candidate `f64: Add<T>` and
/// fails to compile (design §1.2, the `LhsOps` pitfall). Hoisting keeps the
/// arithmetic literally the original's, so the `f64` instantiation is the
/// same instruction sequence.
///
/// # Kink audit (design §1.2 items 3 and 5)
/// Branch-free: the kernel is smooth on `r ≥ 0` (`den = r + e^{−ar}/w > 0`),
/// so the twin carries no value guard at all.
pub fn mfx_offsite_gamma_value<T: Scalar>(
    r: T,
    w: f64,
    r0: f64,
    alpha: f64,
    omega: f64,
    k0: f64,
    k1: f64,
) -> T
where
    f64: LhsOps<T>,
{
    let num = alpha + one_minus_alpha(alpha) * (omega * r).erf();
    let a = mfx_exponent(k0, k1, r0);
    let den = r + (-a * r).exp() / w;
    num / den
}

/// `1.0 - alpha`, hoisted out of the generic body (see
/// [`mfx_offsite_gamma_value`]).
#[inline(always)]
fn one_minus_alpha(alpha: f64) -> f64 {
    1.0 - alpha
}

/// `k0 + k1 * r0`, hoisted out of the generic body (see
/// [`mfx_offsite_gamma_value`]).
#[inline(always)]
fn mfx_exponent(k0: f64, k1: f64, r0: f64) -> f64 {
    k0 + k1 * r0
}

/// Radial derivative of [`mfx_offsite_gamma`] with respect to `r`.
pub fn mfx_offsite_gamma_deriv_r(
    r: f64,
    w: f64,
    r0: f64,
    alpha: f64,
    omega: f64,
    k0: f64,
    k1: f64,
) -> f64 {
    if r == 0.0 {
        return 0.0;
    }
    let a = k0 + k1 * r0;
    let num = alpha + (1.0 - alpha) * erf(omega * r);
    let nump = (1.0 - alpha) * 2.0 * omega / SQRT_PI * (-(omega * r).powi(2)).exp();
    let exp = (-a * r).exp();
    let den = r + exp / w;
    let denp = 1.0 - a * exp / w;
    (nump * den - num * denp) / (den * den)
}

/// Second radial derivative `∂²/∂r²` of the MFX offsite exchange kernel
/// `γ = N/D`, `N = α + (1−α)erf(ωr)`, `D = r + e^{−ar}/w` (`a = k0 + k1 r0`) — the
/// radial geometry-kernel factor of the (range-separated) exchange energy Hessian.
/// From the quotient rule
/// `γ'' = N''/D − 2N'D'/D² − N D''/D² + 2N D'²/D³` with `N'' = −2ω²r·N'` and
/// `D'' = a² e^{−ar}/w`. (The full exchange Hessian is a density-response term;
/// this is its geometry-kernel factor.)
pub fn mfx_offsite_gamma_deriv2_r(
    r: f64,
    w: f64,
    r0: f64,
    alpha: f64,
    omega: f64,
    k0: f64,
    k1: f64,
) -> f64 {
    if r == 0.0 {
        return 0.0;
    }
    let a = k0 + k1 * r0;
    let ea = (-a * r).exp() / w;
    let n = alpha + (1.0 - alpha) * erf(omega * r);
    let np = (1.0 - alpha) * 2.0 * omega / SQRT_PI * (-(omega * r).powi(2)).exp();
    let npp = -2.0 * omega * omega * r * np;
    let d = r + ea;
    let dp = 1.0 - a * ea;
    let dpp = a * a * ea;
    npp / d - 2.0 * np * dp / (d * d) - n * dpp / (d * d) + 2.0 * n * dp * dp / (d * d * d)
}

/// g-xTB exchange shell-pair hardness interpolation.
///
/// The Reference and paper use the universal interpolation
///
/// eta = 2^(xi-1) * (U_A U_B)^(xi/2) / (U_A + U_B)^(xi-1),
///
/// which gives the geometric mean for xi=1 and the harmonic mean for xi=2.
/// GENERIC over the scalar (periodic NN-xTB). See [`mfx_shell_weight`] for why,
/// and for why instantiating at `T = f64` is the former body exactly.
///
/// The domain guard reads the VALUE of each hardness: a Jet's derivative
/// coefficients cannot turn a positive hardness non-positive, so the branch
/// taken is the branch the `f64` path took on the same numbers. `xi` is a
/// plain `f64`, so all three branch tests are unchanged.
pub fn avg_mfx_hardness<T: Scalar>(u_a: T, u_b: T, xi: f64) -> T
where
    f64: LhsOps<T>,
{
    if !u_a.value().is_finite()
        || !u_b.value().is_finite()
        || !xi.is_finite()
        || u_a.value() <= 0.0
        || u_b.value() <= 0.0
    {
        return T::from_f64(f64::NAN);
    }
    let (to_harmonic, to_geometric, half_xi, lead) = mfx_hardness_exponents(xi);
    if to_harmonic.abs() < 1.0e-12 {
        // `2.0_f64`, not `2.0`: against a generic right-hand side an untyped
        // float literal has no type to infer. The association is untouched —
        // `((2.0 * u_a) * u_b) / (u_a + u_b)`, as before.
        2.0_f64 * u_a * u_b / (u_a + u_b)
    } else if to_geometric.abs() < 1.0e-12 {
        (u_a * u_b).sqrt()
    } else {
        lead * (u_a * u_b).powf(half_xi) / (u_a + u_b).powf(to_geometric)
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct MfxResult {
    pub energy: f64,
    pub fock: Matrix,
    pub overlap_adjoint: Matrix,
    pub gamma_adjoint: Matrix,
}

#[derive(Clone, Debug, PartialEq)]
pub struct MfxGradientResult {
    pub energy: f64,
    pub fock: Matrix,
    pub overlap_adjoint: Matrix,
    pub gamma_adjoint: Matrix,
    pub gradient_components: Vec<f64>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct MfxCartesianGradientResult {
    pub energy: f64,
    pub fock: Matrix,
    pub overlap_adjoint: Matrix,
    pub gamma_adjoint: Matrix,
    pub gradient: Vec<[f64; 3]>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct MfxFockPotentialAdjointResult {
    pub overlap_adjoint: Matrix,
    pub gamma_adjoint: Matrix,
}

#[derive(Clone, Debug, PartialEq)]
pub struct MfxFockPotentialGradientResult {
    pub overlap_adjoint: Matrix,
    pub gamma_adjoint: Matrix,
    pub gradient_components: Vec<f64>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct MfxFockPotentialCartesianGradientResult {
    pub gradient: Vec<[f64; 3]>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct BocorrResult {
    pub energy: f64,
    pub dual_fock: Matrix,
    pub kernel_adjoint: Matrix,
}

#[derive(Clone, Debug, PartialEq)]
pub struct BocorrGradientResult {
    pub energy: f64,
    pub dual_fock: Matrix,
    pub kernel_adjoint: Matrix,
    pub gradient_components: Vec<f64>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct BocorrCartesianGradientResult {
    pub energy: f64,
    pub dual_fock: Matrix,
    pub kernel_adjoint: Matrix,
    pub gradient: Vec<[f64; 3]>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct OfxResult {
    pub energy: f64,
    pub dual_fock: Matrix,
    pub lambda_adjoint: Matrix,
}

#[derive(Clone, Debug, PartialEq)]
pub struct OfxGradientResult {
    pub energy: f64,
    pub dual_fock: Matrix,
    pub lambda_adjoint: Matrix,
    pub gradient_components: Vec<f64>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct OfxCartesianGradientResult {
    pub energy: f64,
    pub dual_fock: Matrix,
    pub lambda_adjoint: Matrix,
    pub gradient: Vec<[f64; 3]>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct KfockUnifiedResult {
    pub energy: f64,
    pub fock: Matrix,
    pub overlap_adjoint: Matrix,
    pub gamma_adjoint: Matrix,
    pub bocorr_adjoint: Matrix,
    pub lambda_adjoint: Matrix,
    pub ri_adjoint: Vec<f64>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct OfxSymvWorkVectors {
    pub pdual_diag: Vec<f64>,
    pub overlap_pdual_diag: Vec<f64>,
    pub overlap_pdual_overlap_diag: Vec<f64>,
}

mod kfock;
mod mfx;
mod ofx_bocorr;

pub use kfock::*;
pub use mfx::*;
pub use ofx_bocorr::*;

/// The design §1.6(b) bit gate of [`mfx_offsite_gamma_value`]: the `f64`
/// instantiation of the generic twin against the LIVE production body
/// [`mfx_offsite_gamma`] (not a frozen copy — the production routine keeps
/// its name, so the gate is against the routine itself) on a fixed
/// 1000-point grid spanning the physical domain (`r ∈ [0.3, 14]` bohr,
/// `w ∈ [0.1, 2]`, `r0 ∈ [1, 8]`, `α ∈ [0, 1]`, `ω ∈ [0.05, 1]`,
/// `k0 ∈ [0, 1]`, `k1 ∈ [0, 0.5]`), `to_bits` equality at every point.
#[cfg(test)]
mod legacy_gates {
    use super::{mfx_offsite_gamma, mfx_offsite_gamma_value};

    const GRID: usize = 1000;

    /// `i/999` on the fixed grid and six decorrelated companions.
    fn unit(i: usize) -> [f64; 7] {
        let u = i as f64 / (GRID - 1) as f64;
        [
            u,
            (u * 0.618_033_988_749_895 * 37.0).fract(),
            (u * 0.414_213_562_373_095 * 53.0).fract(),
            (u * 0.732_050_807_568_877 * 29.0).fract(),
            (u * 0.236_067_977_499_790 * 41.0).fract(),
            (u * 0.302_775_637_731_995 * 43.0).fract(),
            (u * 0.162_277_660_168_379 * 47.0).fract(),
        ]
    }

    #[test]
    fn mfx_offsite_gamma_value_is_bit_identical_at_f64() {
        for i in 0..GRID {
            let [u, v, w, x, y, z, t] = unit(i);
            let r = 0.3 + 13.7 * u;
            let weight = 0.1 + 1.9 * v;
            let r0 = 1.0 + 7.0 * w;
            let alpha = x;
            let omega = 0.05 + 0.95 * y;
            let k0 = z;
            let k1 = 0.5 * t;
            let generic = mfx_offsite_gamma_value::<f64>(r, weight, r0, alpha, omega, k0, k1);
            let legacy = mfx_offsite_gamma(r, weight, r0, alpha, omega, k0, k1);
            assert_eq!(
                generic.to_bits(),
                legacy.to_bits(),
                "mfx_offsite_gamma: bit drift at grid point {i}: generic {generic:e} vs \
                 production {legacy:e}"
            );
        }
        // `r = 0` is a regular point of the kernel (`γ(0) = α / (1/w)`), not a
        // guarded one: both bodies evaluate it and agree bit for bit.
        let at_zero = mfx_offsite_gamma(0.0, 1.0, 2.0, 0.3, 0.4, 0.5, 0.1);
        assert_eq!(
            mfx_offsite_gamma_value::<f64>(0.0, 1.0, 2.0, 0.3, 0.4, 0.5, 0.1).to_bits(),
            at_zero.to_bits()
        );
        assert_eq!(
            at_zero.to_bits(),
            (0.3_f64 / (0.0_f64 + 1.0_f64 / 1.0)).to_bits()
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gbocorr_kernel_second_radial_derivative_matches_finite_difference() {
        // The bond-order-correction damping kernel's radial curvature (geometry
        // kernel factor) vs a central difference of its first derivative.
        let h = 1.0e-6;
        for &(r, r0, d, coeff, s) in &[
            (3.0f64, 2.0f64, 1.5f64, 0.9f64, 1.2f64),
            (1.8, 2.2, 1.3, 0.7, 0.8),
        ] {
            let fd = (gbocorr_kernel_deriv_r(r + h, r0, d, coeff, s)
                - gbocorr_kernel_deriv_r(r - h, r0, d, coeff, s))
                / (2.0 * h);
            let analytic = gbocorr_kernel_deriv2_r(r, r0, d, coeff, s);
            assert!(
                (fd - analytic).abs() < 1.0e-6,
                "gbocorr''({r}) = {analytic} vs fd {fd}"
            );
        }
    }

    #[test]
    fn mfx_offsite_gamma_second_radial_derivative_matches_finite_difference() {
        // The MFX offsite exchange kernel's radial curvature (exchange geometry-
        // kernel factor) vs a central difference of γ'.
        let h = 1.0e-6;
        for &(r, w, r0, alpha, omega, k0, k1) in &[
            (2.6f64, 1.3f64, 1.1f64, 0.2f64, 0.35f64, 0.5f64, 0.1f64),
            (1.9, 0.9, 1.4, 0.35, 0.5, 0.4, 0.2),
        ] {
            let fd = (mfx_offsite_gamma_deriv_r(r + h, w, r0, alpha, omega, k0, k1)
                - mfx_offsite_gamma_deriv_r(r - h, w, r0, alpha, omega, k0, k1))
                / (2.0 * h);
            let analytic = mfx_offsite_gamma_deriv2_r(r, w, r0, alpha, omega, k0, k1);
            assert!(
                (fd - analytic).abs() < 1.0e-6,
                "mfx γ''({r}) = {analytic} vs fd {fd}"
            );
        }
    }

    #[test]
    fn exchange_s_transform_blocks_formula() {
        // S = identity -> first sandwich = 0.5*P1 ; final = Kbase + P2 + 0.5*P3.
        let s = Matrix::from_vec(2, 2, vec![1.0, 0.0, 0.0, 1.0]).unwrap();
        let p1 = Matrix::from_vec(2, 2, vec![2.0, 0.6, 0.6, 1.0]).unwrap();
        let k1 = exchange_first_s_sandwich(&s, &p1).unwrap();
        assert!((k1[(0, 0)] - 1.0).abs() < 1e-14 && (k1[(0, 1)] - 0.3).abs() < 1e-14);
        let kbase = Matrix::from_vec(2, 2, vec![0.1, 0.0, 0.0, 0.2]).unwrap();
        let p2 = Matrix::from_vec(2, 2, vec![0.4, 0.1, 0.1, 0.3]).unwrap();
        let p3 = Matrix::from_vec(2, 2, vec![1.0, 0.2, 0.2, 0.5]).unwrap();
        let kstage = exchange_final_s_transform(&s, &kbase, &p2, &p3).unwrap();
        // Kbase + P2 + 0.5*P3
        assert!((kstage[(0, 0)] - (0.1 + 0.4 + 0.5)).abs() < 1e-14);
        assert!((kstage[(0, 1)] - (0.0 + 0.1 + 0.1)).abs() < 1e-14);
        // Non-identity S: verify against an independent S*P1*S computation.
        let s2 = Matrix::from_vec(2, 2, vec![1.0, 0.3, 0.3, 1.0]).unwrap();
        let k1b = exchange_first_s_sandwich(&s2, &p1).unwrap();
        let indep = s2.mul(&p1).unwrap().mul(&s2).unwrap().scaled(0.5);
        for i in 0..2 {
            for j in 0..2 {
                assert!((k1b[(i, j)] - indep[(i, j)]).abs() < 1e-14);
            }
        }
    }

    #[test]
    fn exchange_s_transform_matches_reference_fixture() {
        // Binary get_kfock fixture (water --gxtb, getkfock_1). Verifies the BLAS-equivalent
        // S-transform functions reproduce the official Kstage/K1 to machine precision.
        let s = Matrix::from_vec(
            6,
            6,
            vec![
                0.9999999999999998,
                0.0,
                0.0,
                0.0,
                0.47887182728662386,
                0.4788718266768423,
                0.0,
                1.0,
                0.0,
                0.0,
                0.0,
                0.44699629437654537,
                0.0,
                0.0,
                1.0,
                0.0,
                0.4617443232711543,
                -0.11576757938912982,
                0.0,
                0.0,
                0.0,
                1.0,
                0.0,
                0.0,
                0.47887182728662386,
                0.0,
                0.4617443232711543,
                0.0,
                0.9999999999999999,
                0.20715594076423793,
                0.4788718266768423,
                0.44699629437654537,
                -0.11576757938912982,
                0.0,
                0.20715594076423793,
                1.0,
            ],
        )
        .unwrap();
        let p1 = Matrix::from_vec(
            6,
            6,
            vec![
                1.7697409034550915,
                -0.43618188132727737,
                -0.3376062856371126,
                9.111409945864911e-09,
                0.036186403914058134,
                0.03618644947207411,
                -0.43618188132727737,
                1.177173518507284,
                0.20069975578937027,
                -2.151398739670001e-08,
                0.03211029090118688,
                0.6130201573137442,
                -0.3376062856371126,
                0.20069975578937027,
                1.0732150818017745,
                4.0041548701822036e-08,
                0.6249296659148216,
                -0.12559639613201481,
                9.11140994586491e-09,
                -2.151398739670001e-08,
                4.0041548701822036e-08,
                1.9999999999501585,
                -4.83157310673521e-08,
                3.1370131908772644e-08,
                0.036186403914058134,
                0.03211029090118688,
                0.6249296659148216,
                -4.831573106735211e-08,
                0.39746952193816526,
                -0.09320067801555497,
                0.03618644947207411,
                0.6130201573137442,
                -0.12559639613201481,
                3.1370131908772644e-08,
                -0.09320067801555497,
                0.3974695712412814,
            ],
        )
        .unwrap();
        let p2 = Matrix::from_vec(
            6,
            6,
            vec![
                1.1642799973293458,
                -0.018150660307221147,
                -0.014048670977710499,
                2.2832466142111748e-10,
                0.015787618712689824,
                0.015787624691439888,
                -0.04127576656615051,
                0.3340527318584193,
                0.031161940792468857,
                -1.6685826435925174e-09,
                -0.0014360296318240114,
                0.11889453985816582,
                -0.031947587413327996,
                0.031161942553790508,
                0.3179114743769335,
                3.1387918088051985e-09,
                0.1231892151309433,
                -0.03227591160785653,
                8.693110810760276e-10,
                -4.584050538916358e-09,
                8.532374825186358e-09,
                0.4523572929759243,
                -7.2651660885302235e-09,
                4.717081031475863e-09,
                0.07888124054831663,
                0.006450482194674152,
                0.1500632079246204,
                -2.851749425356029e-09,
                0.22619675565512712,
                -0.0032914996121708798,
                0.07888124042821468,
                0.14688746293709215,
                -0.03137907897334356,
                1.7250659542225185e-09,
                -0.0032915010674523346,
                0.2261967804143531,
            ],
        )
        .unwrap();
        let p3 = Matrix::from_vec(
            6,
            6,
            vec![
                1.1110685830896827,
                -0.04736510314028501,
                -0.0366607537464678,
                9.894103591054453e-10,
                0.001142076415970894,
                0.0011420778540815475,
                -0.04736510314028501,
                0.25375870611947215,
                0.04326406391827911,
                -4.637686389836543e-09,
                0.0030547448393237592,
                0.05831838047726903,
                -0.0366607537464678,
                0.04326406391827911,
                0.23134879120561586,
                8.631600549831192e-09,
                0.05945136647214431,
                -0.011948348400641443,
                9.89410359105445e-10,
                -4.637686389836543e-09,
                8.631600549831192e-09,
                0.431132202897203,
                -4.596415229944025e-09,
                2.9843313738566095e-09,
                0.001142076415970894,
                0.0030547448393237592,
                0.05945136647214431,
                -4.596415229944026e-09,
                0.13143260149141955,
                -0.00227650308029362,
                0.0011420778540815475,
                0.05831838047726903,
                -0.011948348400641443,
                2.9843313738566095e-09,
                -0.00227650308029362,
                0.13143261779464901,
            ],
        )
        .unwrap();
        let kbase = Matrix::from_vec(
            6,
            6,
            vec![
                0.6210980136747059,
                -0.0024944226606345606,
                -0.001930691008330051,
                5.411269169585001e-11,
                0.016382813988566593,
                0.016382814359622605,
                -0.0024944226606345623,
                0.19450806085708702,
                0.005239652647027719,
                -8.074733963361666e-10,
                0.000944923066197777,
                0.05800831689040654,
                -0.001930691008330053,
                0.005239652647027719,
                0.19179402724916877,
                1.5197830420801824e-09,
                0.059677496057113026,
                -0.014047475836778251,
                5.41126916958501e-11,
                -8.074733963361666e-10,
                1.5197830420801828e-09,
                0.2155661014486015,
                -9.021008144180187e-10,
                5.456942985297214e-10,
                0.016382813988566596,
                0.000944923066197777,
                0.059677496057113026,
                -9.021008144180188e-10,
                0.24076136321700242,
                0.004316867361570829,
                0.016382814359622605,
                0.05800831689040654,
                -0.014047475836778251,
                5.456942985297214e-10,
                0.004316867361570828,
                0.24076137162970285,
            ],
        )
        .unwrap();
        let k1_expected = Matrix::from_vec(
            6,
            6,
            vec![
                0.9893021696268351,
                -0.022970961674431356,
                -0.01777959680106362,
                4.98319946600179e-10,
                0.5190853396050348,
                0.5190853512448228,
                -0.022970961674431373,
                0.9023128383597793,
                0.024306477742496353,
                -3.745827339687607e-09,
                0.009932664144075929,
                0.6097608893567096,
                -0.017779596801063637,
                0.02430647774249635,
                0.8897225767666422,
                7.05019496029007e-09,
                0.6273066522546422,
                -0.14766160817307528,
                4.983199466001798e-10,
                -3.745827339687607e-09,
                7.050194960290072e-09,
                0.9999999999750793,
                -9.482533270953215e-09,
                5.736126449195392e-09,
                0.5190853396050349,
                0.009932664144075929,
                0.6273066522546422,
                -9.482533270953217e-09,
                0.7280941170847196,
                0.17673376701503457,
                0.5190853512448228,
                0.6097608893567096,
                -0.14766160817307528,
                5.736126449195392e-09,
                0.17673376701503454,
                0.7280941425258353,
            ],
        )
        .unwrap();
        let kstage_expected = Matrix::from_vec(
            6,
            6,
            vec![
                2.38674446349508,
                -0.008497255105747198,
                -0.0065769013605639325,
                3.911517608078709e-10,
                0.8875946064458818,
                0.8875946092678793,
                0.017568200251195376,
                0.747784156739409,
                0.034629947429401974,
                -4.12790670219417e-09,
                0.02944266029447847,
                0.41042446584212844,
                0.013597853782541932,
                0.03462994791689501,
                0.7298465429385641,
                7.740446396265903e-09,
                0.4163405013398941,
                -0.07588176225121189,
                -1.8806796976697067e-10,
                -4.934856856174409e-09,
                9.233295160849795e-09,
                0.8834894958731272,
                -2.5934312964901517e-09,
                8.540502484434658e-10,
                0.5031067795903038,
                0.01660512623049921,
                0.42323173874119613,
                -3.513250217479379e-09,
                0.8123251061141272,
                0.21560731348421863,
                0.5031067924732333,
                0.41387700455607734,
                -0.09003702449221253,
                1.9875948858057334e-09,
                0.2156073182619659,
                0.8123251420985562,
            ],
        )
        .unwrap();
        let k1 = exchange_first_s_sandwich(&s, &p1).unwrap();
        let kstage = exchange_final_s_transform(&s, &kbase, &p2, &p3).unwrap();
        for i in 0..6 {
            for j in 0..6 {
                assert!(
                    (k1[(i, j)] - k1_expected[(i, j)]).abs() < 1.0e-9,
                    "K1[{i},{j}]"
                );
                assert!(
                    (kstage[(i, j)] - kstage_expected[(i, j)]).abs() < 1.0e-9,
                    "Kstage[{i},{j}]"
                );
            }
        }
    }

    // V143 exchange-helper fixtures (water, shell order [O_s,O_p,H1,H2]; AO [O_s,O_py,O_pz,O_px,H1,H2]).
    fn water_ao_shell() -> Vec<usize> {
        vec![0, 1, 1, 1, 2, 3]
    }
    fn water_ao_atom() -> Vec<usize> {
        vec![0, 0, 0, 0, 1, 2]
    }
    fn water_lambda() -> Matrix {
        // block-local onsite shell coupling; O: s-p=0.0296552, p-p=0.0077775; H: 0.
        Matrix::from_vec(
            4,
            4,
            vec![
                0.0,
                0.029655238426884136,
                0.0,
                0.0,
                0.029655238426884136,
                0.007777501538410048,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
            ],
        )
        .unwrap()
    }

    #[test]
    fn onsite_fx_symv_matches_reference_fixture() {
        // symv1: x = diag(P); reference y (sp+0x18 after).
        let x = [
            1.737314016576609,
            1.9999999999501608,
            1.42011886136833,
            0.8714288625705366,
            0.3803948871802882,
            0.380394887180289,
        ];
        let expected = [
            0.12726687097228104,
            0.08489798040865412,
            0.08489798040865412,
            0.08489798040865412,
            0.0,
            0.0,
        ];
        let y = onsite_fx_symv(&x, &water_lambda(), &water_ao_shell(), &water_ao_atom());
        for i in 0..6 {
            assert!((y[i] - expected[i]).abs() < 1.0e-12, "symv[{i}]={} ", y[i]);
        }
    }

    #[test]
    fn kfock_unified_matches_reference_converged_water() {
        // V161 closure: the unified staged exchange reproduces the reference implementation's
        // CONVERGED water exchange Fock, reconstructed end-to-end (passes -> S-transform
        // -> finalize) from debug_dumps/exchange_helper_full_v143.json. W1 is the reference implementation's
        // converged total density (Tr(W1*S)=8); g_shell/k_atom/lambda/ri are the reference implementation's
        // converged kernels read out of the same helper trace. See close_assembly.py.
        let w1 = Matrix::from_vec(
            6,
            6,
            vec![
                1.737314016576609,
                -1.8832738895274072e-17,
                -0.5473293307988085,
                6.614549898617835e-16,
                0.05138498628036242,
                0.05138498628036313,
                -1.8832738895274072e-17,
                1.9999999999501608,
                -1.3482176932211832e-17,
                -1.7535026313463613e-17,
                3.192929910499659e-17,
                1.6939627145417672e-18,
                -0.5473293307988085,
                -1.3482176932211832e-17,
                1.42011886136833,
                1.0284654777058465e-15,
                0.3927463921877391,
                0.39274639218773955,
                6.614549898617835e-16,
                -1.7535026313463613e-17,
                1.0284654777058465e-15,
                0.8714288625705366,
                0.46191429086783037,
                -0.4619142908678298,
                0.05138498628036242,
                3.192929910499659e-17,
                0.3927463921877391,
                0.46191429086783037,
                0.3803948871802882,
                -0.10929468192245569,
                0.05138498628036313,
                1.6939627145417672e-18,
                0.39274639218773955,
                -0.4619142908678298,
                -0.10929468192245569,
                0.380394887180289,
            ],
        )
        .unwrap();
        let s = Matrix::from_vec(
            6,
            6,
            vec![
                1.0,
                0.0,
                0.0,
                0.0,
                0.5046558325449679,
                0.504655832544968,
                0.0,
                1.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                1.0,
                0.0,
                0.2641492427891232,
                0.2641492427891232,
                0.0,
                0.0,
                0.0,
                1.0,
                0.39736367578252446,
                -0.39736367578252446,
                0.5046558325449679,
                0.0,
                0.2641492427891232,
                0.39736367578252446,
                1.0,
                0.19463406972460717,
                0.504655832544968,
                0.0,
                0.2641492427891232,
                -0.39736367578252446,
                0.19463406972460717,
                1.0,
            ],
        )
        .unwrap();
        let g_shell = Matrix::from_vec(
            4,
            4,
            vec![
                0.6278142641787433,
                0.09379017430499079,
                0.03128930618958334,
                0.03128930618958334,
                0.09379017430499079,
                0.2142910912731564,
                0.09499880899443484,
                0.09499880899443484,
                0.03128930618958334,
                0.09499880899443484,
                0.3306734082415171,
                0.024422853574691795,
                0.03128930618958334,
                0.09499880899443484,
                0.024422853574691795,
                0.3306734082415171,
            ],
        )
        .unwrap();
        let k_atom = Matrix::from_vec(
            3,
            3,
            vec![
                0.0,
                -0.013813945681874948,
                -0.013813945681874948,
                -0.013813945681874948,
                0.0,
                -0.009863249199999584,
                -0.013813945681874948,
                -0.009863249199999584,
                0.0,
            ],
        )
        .unwrap();
        let ri = vec![0.0, 0.0012962502564016747, 0.0, 0.0];
        let k_expected = Matrix::from_vec(
            6,
            6,
            vec![
                -0.62125980776968703,
                -1.1121969973893321e-20,
                -0.0015524654761374015,
                4.3368086899420177e-17,
                -0.18534461158649435,
                -0.18534461158649435,
                -1.1121969973893321e-20,
                -0.2386630181085109,
                -1.8671197442870408e-19,
                -2.5699509922112776e-19,
                1.5270338463123142e-19,
                5.883265946834798e-20,
                -0.0015524654761374015,
                -1.8671197442870408e-19,
                -0.21583121874862973,
                1.2403272853234171e-16,
                -0.065578017936136837,
                -0.06557801793613692,
                4.3368086899420177e-17,
                -2.5699509922112776e-19,
                1.2403272853234171e-16,
                -0.19413555348248085,
                -0.085118091453215472,
                0.085118091453215583,
                -0.18534461158649435,
                1.5270338463123142e-19,
                -0.065578017936136837,
                -0.085118091453215472,
                -0.20719417806098367,
                -0.05262273959314985,
                -0.18534461158649435,
                5.883265946834798e-20,
                -0.06557801793613692,
                0.085118091453215583,
                -0.05262273959314985,
                -0.20719417806098378,
            ],
        )
        .unwrap();
        let k = kfock_unified(
            &w1,
            &s,
            &g_shell,
            &k_atom,
            &water_lambda(),
            &ri,
            &water_ao_shell(),
            &water_ao_atom(),
        )
        .unwrap();
        for i in 0..6 {
            for j in 0..6 {
                assert!(
                    (k[(i, j)] - k_expected[(i, j)]).abs() < 3.0e-7,
                    "K[{i},{j}] = {} vs {}",
                    k[(i, j)],
                    k_expected[(i, j)]
                );
            }
        }
    }

    #[test]
    fn kfock_unified_lambda_adjoint_matches_finite_difference() {
        let density = Matrix::from_vec(
            3,
            3,
            vec![0.9, 0.12, -0.04, 0.12, 0.7, 0.08, -0.04, 0.08, 0.5],
        )
        .unwrap();
        let s = Matrix::from_vec(
            3,
            3,
            vec![1.0, 0.15, -0.05, 0.15, 1.0, 0.09, -0.05, 0.09, 1.0],
        )
        .unwrap();
        let g_shell = Matrix::from_vec(2, 2, vec![0.6, 0.2, 0.2, 0.4]).unwrap();
        let k_atom = Matrix::from_vec(1, 1, vec![0.0]).unwrap();
        let lambda = Matrix::from_vec(2, 2, vec![0.05, 0.12, 0.07, 0.03]).unwrap();
        let ri = vec![0.01, 0.02];
        let ao_shell = vec![0, 1, 1];
        let ao_atom = vec![0, 0, 0];

        let result = kfock_unified_with_adjoint(
            &density, &s, &g_shell, &k_atom, &lambda, &ri, &ao_shell, &ao_atom,
        )
        .unwrap();
        let h = 1.0e-6;
        for (a, b) in [(0, 1), (1, 0), (1, 1)] {
            let mut plus = lambda.clone();
            let mut minus = lambda.clone();
            plus[(a, b)] += h;
            minus[(a, b)] -= h;
            let e_plus = kfock_unified_with_adjoint(
                &density, &s, &g_shell, &k_atom, &plus, &ri, &ao_shell, &ao_atom,
            )
            .unwrap()
            .energy;
            let e_minus = kfock_unified_with_adjoint(
                &density, &s, &g_shell, &k_atom, &minus, &ri, &ao_shell, &ao_atom,
            )
            .unwrap()
            .energy;
            let finite_difference = (e_plus - e_minus) / (2.0 * h);
            assert!(
                (finite_difference - result.lambda_adjoint[(a, b)]).abs() < 1.0e-9,
                "lambda adjoint ({a},{b}) analytic={} fd={finite_difference}",
                result.lambda_adjoint[(a, b)]
            );
        }
    }

    fn synthetic_kfock_unified_inputs() -> (
        Matrix,
        Matrix,
        Matrix,
        Matrix,
        Matrix,
        Vec<f64>,
        Vec<usize>,
        Vec<usize>,
    ) {
        let density = Matrix::from_vec(
            3,
            3,
            vec![0.9, 0.12, -0.04, 0.12, 0.7, 0.08, -0.04, 0.08, 0.5],
        )
        .unwrap();
        let s = Matrix::from_vec(
            3,
            3,
            vec![1.0, 0.15, -0.05, 0.15, 1.0, 0.09, -0.05, 0.09, 1.0],
        )
        .unwrap();
        let g_shell = Matrix::from_vec(2, 2, vec![0.6, 0.2, 0.3, 0.4]).unwrap();
        let k_atom = Matrix::from_vec(2, 2, vec![0.0, 0.11, 0.13, 0.0]).unwrap();
        let lambda = Matrix::from_vec(2, 2, vec![0.05, 0.12, 0.07, 0.03]).unwrap();
        let ri = vec![0.01, 0.02];
        let ao_shell = vec![0, 1, 1];
        let ao_atom = vec![0, 1, 1];
        (density, s, g_shell, k_atom, lambda, ri, ao_shell, ao_atom)
    }

    #[test]
    fn kfock_unified_geometry_adjoints_match_finite_difference() {
        let (density, s, g_shell, k_atom, lambda, ri, ao_shell, ao_atom) =
            synthetic_kfock_unified_inputs();
        let result = kfock_unified_with_adjoint(
            &density, &s, &g_shell, &k_atom, &lambda, &ri, &ao_shell, &ao_atom,
        )
        .unwrap();
        let h = 1.0e-6;

        for (a, b) in [(0, 1), (1, 2), (2, 0)] {
            let mut plus = s.clone();
            let mut minus = s.clone();
            plus[(a, b)] += h;
            minus[(a, b)] -= h;
            let e_plus = kfock_unified_with_adjoint(
                &density, &plus, &g_shell, &k_atom, &lambda, &ri, &ao_shell, &ao_atom,
            )
            .unwrap()
            .energy;
            let e_minus = kfock_unified_with_adjoint(
                &density, &minus, &g_shell, &k_atom, &lambda, &ri, &ao_shell, &ao_atom,
            )
            .unwrap()
            .energy;
            let finite_difference = (e_plus - e_minus) / (2.0 * h);
            assert!(
                (finite_difference - result.overlap_adjoint[(a, b)]).abs() < 1.0e-9,
                "overlap adjoint ({a},{b}) analytic={} fd={finite_difference}",
                result.overlap_adjoint[(a, b)]
            );
        }

        for (a, b) in [(0, 1), (1, 0), (1, 1)] {
            let mut plus = g_shell.clone();
            let mut minus = g_shell.clone();
            plus[(a, b)] += h;
            minus[(a, b)] -= h;
            let e_plus = kfock_unified_with_adjoint(
                &density, &s, &plus, &k_atom, &lambda, &ri, &ao_shell, &ao_atom,
            )
            .unwrap()
            .energy;
            let e_minus = kfock_unified_with_adjoint(
                &density, &s, &minus, &k_atom, &lambda, &ri, &ao_shell, &ao_atom,
            )
            .unwrap()
            .energy;
            let finite_difference = (e_plus - e_minus) / (2.0 * h);
            assert!(
                (finite_difference - result.gamma_adjoint[(a, b)]).abs() < 1.0e-9,
                "gamma adjoint ({a},{b}) analytic={} fd={finite_difference}",
                result.gamma_adjoint[(a, b)]
            );
        }

        for (a, b) in [(0, 1), (1, 0)] {
            let mut plus = k_atom.clone();
            let mut minus = k_atom.clone();
            plus[(a, b)] += h;
            minus[(a, b)] -= h;
            let e_plus = kfock_unified_with_adjoint(
                &density, &s, &g_shell, &plus, &lambda, &ri, &ao_shell, &ao_atom,
            )
            .unwrap()
            .energy;
            let e_minus = kfock_unified_with_adjoint(
                &density, &s, &g_shell, &minus, &lambda, &ri, &ao_shell, &ao_atom,
            )
            .unwrap()
            .energy;
            let finite_difference = (e_plus - e_minus) / (2.0 * h);
            assert!(
                (finite_difference - result.bocorr_adjoint[(a, b)]).abs() < 1.0e-9,
                "BOCORR adjoint ({a},{b}) analytic={} fd={finite_difference}",
                result.bocorr_adjoint[(a, b)]
            );
        }

        for shell in 0..ri.len() {
            let mut plus = ri.clone();
            let mut minus = ri.clone();
            plus[shell] += h;
            minus[shell] -= h;
            let e_plus = kfock_unified_with_adjoint(
                &density, &s, &g_shell, &k_atom, &lambda, &plus, &ao_shell, &ao_atom,
            )
            .unwrap()
            .energy;
            let e_minus = kfock_unified_with_adjoint(
                &density, &s, &g_shell, &k_atom, &lambda, &minus, &ao_shell, &ao_atom,
            )
            .unwrap()
            .energy;
            let finite_difference = (e_plus - e_minus) / (2.0 * h);
            assert!(
                (finite_difference - result.ri_adjoint[shell]).abs() < 1.0e-9,
                "RI adjoint shell {shell} analytic={} fd={finite_difference}",
                result.ri_adjoint[shell]
            );
        }
    }

    #[test]
    fn onsite_fx_hadamard_add_uses_transpose_and_cross_l() {
        // The reference implementation helper reads X_vu (transpose) and includes s-p cross-l on the
        // same center; same-shell m != m' pairs carry the RI coefficient instead.
        let mut y = Matrix::zeros(6, 6);
        let mut x = Matrix::zeros(6, 6);
        x[(0, 2)] = 0.5; // O_s,O_pz
        x[(2, 0)] = 0.9; // O_pz,O_s (asymmetric, to expose the transpose)
        x[(1, 2)] = 0.7; // O_px,O_py (same shell, m != m')
        let ri = [0.011, 0.013, 0.017, 0.019];
        onsite_fx_hadamard_add(
            &mut y,
            &x,
            &water_lambda(),
            &ri,
            &water_ao_shell(),
            &water_ao_atom(),
        );
        // Y[2,0] = 0.5*lambda[O_p][O_s]*X[0,2]; Y[0,2] = 0.5*lambda[O_s][O_p]*X[2,0].
        assert!((y[(2, 0)] - 0.5 * 0.029655238426884136 * 0.5).abs() < 1.0e-15);
        assert!((y[(0, 2)] - 0.5 * 0.029655238426884136 * 0.9).abs() < 1.0e-15);
        // Same-shell off-diagonal: RI[shell] * ((2l-1 + 2) X_vu - 2 X_uv).
        assert!((y[(2, 1)] - ri[1] * 3.0 * 0.7).abs() < 1.0e-15);
        assert!((y[(1, 2)] - ri[1] * (-2.0) * 0.7).abs() < 1.0e-15);
    }

    /// The on-site exchange of one shell commutes with every orthogonal mixing
    /// of its functions, for a density with a symmetric and an antisymmetric
    /// part. `RI = lambda / (2(2l+1))` as the potential builds it.
    #[test]
    fn the_exchange_within_a_shell_is_invariant_under_rotations_for_p_d_and_f() {
        for l in 1..=3_usize {
            let n = 2 * l + 1;
            let (shell, atom) = (vec![0_usize; n], vec![0_usize; n]);
            let mut lambda = Matrix::zeros(1, 1);
            lambda[(0, 0)] = 0.7;
            let ri = [0.7 / (2.0 * n as f64)];
            let image = |x: &Matrix| {
                let mut y = Matrix::zeros(n, n);
                onsite_fx_hadamard_add(&mut y, x, &lambda, &ri, &shell, &atom);
                onsite_ri_hadamard_add(&mut y, x, &ri, &shell);
                y
            };
            let mut x = Matrix::zeros(n, n);
            for u in 0..n {
                for v in 0..n {
                    x[(u, v)] = ((3 * u + 7 * v + 1) as f64).sin();
                }
            }
            // A product of plane rotations that mixes every pair.
            let mut turned = x.clone();
            let mut expected = image(&x);
            for p in 0..n {
                for q in p + 1..n {
                    let (sine, cosine) = (0.3 + 0.17 * (p * n + q) as f64).sin_cos();
                    for matrix in [&mut turned, &mut expected] {
                        for k in 0..n {
                            let (a, b) = (matrix[(p, k)], matrix[(q, k)]);
                            matrix[(p, k)] = cosine * a - sine * b;
                            matrix[(q, k)] = sine * a + cosine * b;
                        }
                        for k in 0..n {
                            let (a, b) = (matrix[(k, p)], matrix[(k, q)]);
                            matrix[(k, p)] = cosine * a - sine * b;
                            matrix[(k, q)] = sine * a + cosine * b;
                        }
                    }
                }
            }
            let difference = image(&turned).sub(&expected).unwrap().max_abs();
            assert!(difference < 1.0e-13, "l = {l}: {difference:e}");
        }
    }

    #[test]
    fn shell_atom_ri_hadamard_and_finalize_formulas() {
        let ao_shell = water_ao_shell();
        let ao_atom = water_ao_atom();
        let g = Matrix::from_vec(
            4,
            4,
            vec![
                0.6278142641787433,
                0.09379017430499079,
                0.03128930618958334,
                0.03128930618958334,
                0.09379017430499079,
                0.2142910912731564,
                0.09499880899443484,
                0.09499880899443484,
                0.03128930618958334,
                0.09499880899443484,
                0.3306734082415171,
                0.024422853574691795,
                0.03128930618958334,
                0.09499880899443484,
                0.024422853574691795,
                0.3306734082415171,
            ],
        )
        .unwrap();
        let k_atom = Matrix::from_vec(
            3,
            3,
            vec![
                0.0,
                -0.013813945681874948,
                -0.013813945681874948,
                -0.013813945681874948,
                0.0,
                -0.009863249199999584,
                -0.013813945681874948,
                -0.009863249199999584,
                0.0,
            ],
        )
        .unwrap();
        let ri = [0.0, 0.001296250256, 0.0, 0.0]; // per shell [O_s,O_p,H1,H2]

        // shell_hadamard_add: Y[0,0] = G[O_s,O_s]*X[0,0].
        let mut y = Matrix::zeros(6, 6);
        let mut x = Matrix::zeros(6, 6);
        x[(0, 0)] = 1.789177;
        shell_hadamard_add(&mut y, &x, &g, &ao_shell);
        assert!((y[(0, 0)] - 0.6278142641787433 * 1.789177).abs() < 1.0e-12);

        // atom_hadamard_add: off-atom only. Y[0,4] = -4*K_atom[O,H1]*X[0,4]; Y[0,0] (same atom) = 0.
        let mut y = Matrix::zeros(6, 6);
        let mut x = Matrix::zeros(6, 6);
        x[(0, 4)] = 0.793555;
        x[(0, 0)] = 1.0;
        atom_hadamard_add(&mut y, &x, &k_atom, &ao_atom);
        assert!((y[(0, 4)] - (-4.0) * (-0.013813945681874948) * 0.793555).abs() < 1.0e-12);
        assert_eq!(y[(0, 0)], 0.0);

        // onsite_ri_hadamard_add: diagonal only. Y[1,1] = -2*RI[O_p]*X[1,1].
        let mut y = Matrix::zeros(6, 6);
        let mut x = Matrix::zeros(6, 6);
        x[(1, 1)] = 2.0;
        x[(1, 2)] = 5.0; // off-diagonal must be ignored
        onsite_ri_hadamard_add(&mut y, &x, &ri, &ao_shell);
        assert!((y[(1, 1)] - (-2.0) * 0.001296250256 * 2.0).abs() < 1.0e-15);
        assert_eq!(y[(1, 2)], 0.0);

        // finalize_ktrue: K_ii = -1/4 stage_ii ; K_ij = -1/8 (stage_ij + stage_ji).
        let mut stage = Matrix::zeros(6, 6);
        stage[(0, 0)] = 2.0;
        stage[(0, 1)] = 1.0;
        stage[(1, 0)] = 3.0;
        let k = finalize_ktrue(&stage);
        assert!((k[(0, 0)] - (-0.5)).abs() < 1.0e-15);
        assert!((k[(0, 1)] - (-0.125 * 4.0)).abs() < 1.0e-15);
        assert!((k[(1, 0)] - (-0.125 * 4.0)).abs() < 1.0e-15);
    }

    fn perturb_matrix(base: &Matrix, derivative: &Matrix, scale: f64) -> Matrix {
        Matrix::from_vec(
            base.nrows(),
            base.ncols(),
            base.data()
                .iter()
                .zip(derivative.data().iter())
                .map(|(value, dvalue)| value + scale * dvalue)
                .collect(),
        )
        .unwrap()
    }

    fn assert_vec_close(actual: &[f64], expected: &[f64], tolerance: f64) {
        assert_eq!(actual.len(), expected.len());
        for (idx, (lhs, rhs)) in actual.iter().zip(expected.iter()).enumerate() {
            assert!(
                (lhs - rhs).abs() <= tolerance,
                "idx={idx}: actual={lhs:.16e}, expected={rhs:.16e}"
            );
        }
    }

    fn assert_ofx_work_vectors_close(
        actual: &OfxSymvWorkVectors,
        expected_pdual_diag: &[f64],
        expected_overlap_pdual_diag: &[f64],
        expected_overlap_pdual_overlap_diag: &[f64],
    ) {
        assert_vec_close(&actual.pdual_diag, expected_pdual_diag, 2.0e-11);
        assert_vec_close(
            &actual.overlap_pdual_diag,
            expected_overlap_pdual_diag,
            2.0e-11,
        );
        assert_vec_close(
            &actual.overlap_pdual_overlap_diag,
            expected_overlap_pdual_overlap_diag,
            2.0e-11,
        );
    }

    #[test]
    fn ofx_symv_work_vectors_match_full_matrix_products() {
        let pdual =
            Matrix::from_vec(3, 3, vec![0.7, -0.2, 0.4, 0.1, 1.3, -0.5, -0.6, 0.8, 0.9]).unwrap();
        let overlap =
            Matrix::from_vec(3, 3, vec![1.0, 0.3, -0.1, -0.2, 0.9, 0.5, 0.4, -0.7, 1.1]).unwrap();
        let overlap_pdual = overlap.mul(&pdual).unwrap();
        let overlap_pdual_overlap = overlap_pdual.mul(&overlap).unwrap();
        let work = ofx_symv_work_vectors(&pdual, &overlap).unwrap();

        for i in 0..3 {
            assert!((work.pdual_diag[i] - pdual[(i, i)]).abs() < 1.0e-14);
            assert!((work.overlap_pdual_diag[i] - overlap_pdual[(i, i)]).abs() < 1.0e-14);
            assert!(
                (work.overlap_pdual_overlap_diag[i] - overlap_pdual_overlap[(i, i)]).abs()
                    < 1.0e-14
            );
        }
    }

    #[test]
    fn gamma_derivative_matches_finite_difference() {
        // (w, r0, alpha, omega, k0, k1)
        let r = 2.3;
        let h = 1.0e-6;
        let (w, r0, alpha, omega, k0, k1) = (0.9, 2.0, 0.15, 0.2, -0.296, 0.0185);
        let fd = (mfx_offsite_gamma(r + h, w, r0, alpha, omega, k0, k1)
            - mfx_offsite_gamma(r - h, w, r0, alpha, omega, k0, k1))
            / (2.0 * h);
        let analytic = mfx_offsite_gamma_deriv_r(r, w, r0, alpha, omega, k0, k1);
        assert!((fd - analytic).abs() < 3.0e-7);
    }

    #[test]
    fn gbocorr_kernel_derivative_matches_finite_difference() {
        let r = 2.2;
        let r0 = 1.7;
        let reference_distance = 4.2780980611967259;
        let coeff = 0.018511538388678535;
        let damping_scale = 1.8897261246204404;
        let h = 1.0e-6;
        let finite_difference =
            (gbocorr_kernel(r + h, r0, reference_distance, coeff, damping_scale)
                - gbocorr_kernel(r - h, r0, reference_distance, coeff, damping_scale))
                / (2.0 * h);
        let analytic = gbocorr_kernel_deriv_r(r, r0, reference_distance, coeff, damping_scale);
        assert!((finite_difference - analytic).abs() < 1.0e-11);
    }

    #[test]
    fn gbocorr_kernel_reproduces_water_oxygen_hydrogen() {
        let bohr = 1.8897261246204404;
        let r = (0.7586020_f64.powi(2) + 0.5042840_f64.powi(2)).sqrt() * bohr;
        let cscale_o = -0.0178181598;
        let cscale_h = -0.0098632492;
        let crad_o = 2.7996336557;
        let crad_h = 14.3839259001;
        let coeff = gbocorr_pair_prefactor(cscale_o, cscale_h, 1.0);
        let r0 = gbocorr_pair_radius(crad_o, crad_h);
        let reference_distance = 4.2780980611967259;
        let damping_scale = 1.8897261246204404;
        let value = gbocorr_kernel(r, r0, reference_distance, coeff, damping_scale);
        assert!((value - -0.013813945681874948).abs() < 1.0e-15);
    }

    #[test]
    fn mfx_hardness_interpolation_matches_reference_formula() {
        let ua: f64 = 0.37;
        let ub: f64 = 0.91;
        let geometric = (ua * ub).sqrt();
        let harmonic = 2.0 * ua * ub / (ua + ub);
        let midpoint = 2.0_f64.powf(0.5) * (ua * ub).powf(0.75) / (ua + ub).powf(0.5);
        assert!((avg_mfx_hardness(ua, ub, 1.0) - geometric).abs() < 1.0e-15);
        assert!((avg_mfx_hardness(ua, ub, 2.0) - harmonic).abs() < 1.0e-15);
        assert!((avg_mfx_hardness(ua, ub, 1.5) - midpoint).abs() < 1.0e-15);
    }

    #[test]
    fn mfx_offsite_gamma_reproduces_water_oxygen_hydrogen() {
        // Reference shell gamma O(s)-H(s) = 0.031289306189583331 at the water
        // geometry, with U_O(s)=3.0270849480, U_H=1.5943831701, F_O(s)=F_H(s)=0.05,
        // r0(O,H)=4.2780980611967259.
        let alpha = 0.15;
        let omega = 0.2;
        let k0 = -0.2960502355;
        let k1 = 0.018511538388678535;
        let bohr = 1.8897261246204404;
        // O at origin, H at (0.7586020, 0.0, 0.5042840) Angstrom.
        let r = (0.7586020_f64.powi(2) + 0.5042840_f64.powi(2)).sqrt() * bohr;
        let w = mfx_shell_weight(3.0270849480213791, 1.5943831701693221, 0.05, 0.05, 1.0);
        let r0 = 4.2780980611967259;
        let value = mfx_offsite_gamma(r, w, r0, alpha, omega, k0, k1);
        assert!((value - 0.031289306189583331).abs() < 1.0e-9);
    }

    #[test]
    fn ofx_energy_matches_pdf_eq43_without_trace_term() {
        let angular = [1, 1];
        let pdual = Matrix::from_vec(2, 2, vec![0.6, 0.2, 0.2, 0.4]).unwrap();
        let lambda = Matrix::from_vec(2, 2, vec![0.8, 0.15, 0.15, 0.7]).unwrap();
        let result = onsite_ofx_energy_fock_adjoint(&angular, &pdual, &lambda).unwrap();

        let first = 0.2 * 0.15 * 0.2 + 0.2 * 0.15 * 0.2;
        let denom = 3.0;
        let rotational = (2.0 / denom) * 0.6 * 0.8 * 0.6
            + (-1.0 / denom) * 0.6 * 0.15 * 0.4
            + (-1.0 / denom) * 0.4 * 0.15 * 0.6
            + (2.0 / denom) * 0.4 * 0.7 * 0.4;
        let expected = first + rotational;
        assert!((result.energy - expected).abs() < 1.0e-15);
    }

    #[test]
    fn mfx_reference_runs() {
        let p = Matrix::identity(2);
        let s = Matrix::identity(2);
        let gamma = Matrix::from_vec(2, 2, vec![1.0, 0.5, 0.5, 1.0]).unwrap();
        let result = mfx_energy_fock_overlap(&p, &s, &gamma).unwrap();
        assert!(result.energy < 0.0);
        assert_eq!(result.fock.nrows(), 2);
        assert_eq!(result.gamma_adjoint.nrows(), 2);
    }

    #[test]
    fn mfx_lean_energy_fock_is_bit_identical_to_full_for_small_systems() {
        let p = Matrix::from_vec(2, 2, vec![1.1, 0.2, 0.2, 0.7]).unwrap();
        let s = Matrix::from_vec(2, 2, vec![1.0, 0.3, 0.3, 1.0]).unwrap();
        let gamma = Matrix::from_vec(2, 2, vec![1.0, 0.5, 0.5, 0.8]).unwrap();
        let full = mfx_energy_fock_overlap(&p, &s, &gamma).unwrap();
        let (energy, fock) = mfx_energy_fock(&p, &s, &gamma).unwrap();
        assert_eq!(energy.to_bits(), full.energy.to_bits());
        for (lhs, rhs) in fock.data().iter().zip(full.fock.data().iter()) {
            assert_eq!(lhs.to_bits(), rhs.to_bits());
        }
    }

    #[test]
    fn mfx_gemm_energy_fock_matches_direct_loop_for_large_systems() {
        // Above FAER_MFX_MIN_DIM the lean path uses the GEMM factorization;
        // it must reproduce the exact quadruple-loop kernel.
        let n = FAER_MFX_MIN_DIM + 6;
        let symmetric = |seed: f64, scale: f64| {
            let mut m = Matrix::zeros(n, n);
            for i in 0..n {
                for j in 0..=i {
                    let x = (i as f64) * 0.013 + (j as f64) * 0.029 + seed;
                    let value = scale * (x.sin() + 0.4 * x.cos());
                    m[(i, j)] = value;
                    m[(j, i)] = value;
                }
            }
            m
        };
        let p = symmetric(0.3, 0.2);
        let s = {
            let mut s = symmetric(0.9, 0.05);
            for i in 0..n {
                s[(i, i)] = 1.0;
            }
            s
        };
        let gamma = symmetric(1.7, 0.3);
        let full = mfx_energy_fock_overlap(&p, &s, &gamma).unwrap();
        let (energy, fock) = mfx_energy_fock(&p, &s, &gamma).unwrap();
        assert!(
            (energy - full.energy).abs() < 1.0e-9,
            "energy gemm {energy} vs direct {}",
            full.energy
        );
        let mut max_abs = 0.0_f64;
        for (lhs, rhs) in fock.data().iter().zip(full.fock.data().iter()) {
            max_abs = max_abs.max((lhs - rhs).abs());
        }
        assert!(max_abs < 1.0e-9, "fock max abs diff {max_abs}");
    }

    #[test]
    fn mfx_gamma_adjoint_matches_finite_difference() {
        let p = Matrix::from_vec(2, 2, vec![1.1, 0.2, 0.2, 0.7]).unwrap();
        let s = Matrix::from_vec(2, 2, vec![1.0, 0.3, 0.3, 1.0]).unwrap();
        let gamma = Matrix::from_vec(2, 2, vec![1.0, 0.5, 0.5, 0.8]).unwrap();
        let result = mfx_energy_fock_overlap(&p, &s, &gamma).unwrap();
        let h = 1.0e-6;
        let mut plus = gamma.clone();
        let mut minus = gamma.clone();
        plus[(0, 1)] += h;
        minus[(0, 1)] -= h;
        let e_plus = mfx_energy_fock_overlap(&p, &s, &plus).unwrap().energy;
        let e_minus = mfx_energy_fock_overlap(&p, &s, &minus).unwrap().energy;
        let finite_difference = (e_plus - e_minus) / (2.0 * h);
        assert!((finite_difference - result.gamma_adjoint[(0, 1)]).abs() < 1.0e-8);
    }

    #[test]
    fn mfx_energy_gradient_matches_finite_difference_and_reports_values() {
        let p = Matrix::from_vec(2, 2, vec![1.1, 0.2, 0.2, 0.7]).unwrap();
        let s = Matrix::from_vec(2, 2, vec![1.0, 0.3, 0.3, 1.0]).unwrap();
        let gamma = Matrix::from_vec(2, 2, vec![1.0, 0.5, 0.5, 0.8]).unwrap();
        let ds = Matrix::from_vec(2, 2, vec![0.0, 0.04, 0.04, 0.0]).unwrap();
        let dgamma = Matrix::from_vec(2, 2, vec![0.1, -0.03, -0.03, 0.2]).unwrap();
        let zero = Matrix::zeros(2, 2);
        let mut overlap_derivatives = vec![zero.clone(); 6];
        let mut gamma_derivatives = vec![zero; 6];
        overlap_derivatives[0] = ds.clone();
        gamma_derivatives[0] = dgamma.clone();

        let result = mfx_energy_fock_cartesian_gradient(
            &p,
            &s,
            &gamma,
            2,
            &overlap_derivatives,
            &gamma_derivatives,
        )
        .unwrap();
        let h = 1.0e-6;
        let plus_s = perturb_matrix(&s, &ds, h);
        let minus_s = perturb_matrix(&s, &ds, -h);
        let plus_gamma = perturb_matrix(&gamma, &dgamma, h);
        let minus_gamma = perturb_matrix(&gamma, &dgamma, -h);
        let e_plus = mfx_energy_fock_overlap(&p, &plus_s, &plus_gamma)
            .unwrap()
            .energy;
        let e_minus = mfx_energy_fock_overlap(&p, &minus_s, &minus_gamma)
            .unwrap()
            .energy;
        let finite_difference = (e_plus - e_minus) / (2.0 * h);
        println!(
            "mfx_test energy={:.12} grad_atom0_x={:.12} fd_atom0_x={:.12}",
            result.energy, result.gradient[0][0], finite_difference
        );
        assert!((finite_difference - result.gradient[0][0]).abs() < 1.0e-9);
    }

    #[test]
    fn ofx_energy_gradient_matches_finite_difference_and_reports_values() {
        let angular = [1, 1];
        let pdual = Matrix::from_vec(2, 2, vec![0.6, 0.2, 0.2, 0.4]).unwrap();
        let lambda = Matrix::from_vec(2, 2, vec![0.8, 0.15, 0.15, 0.7]).unwrap();
        let dpdual = Matrix::from_vec(2, 2, vec![0.03, -0.02, -0.02, 0.05]).unwrap();
        let dlambda = Matrix::from_vec(2, 2, vec![0.02, 0.04, 0.04, -0.01]).unwrap();
        let zero = Matrix::zeros(2, 2);
        let mut pdual_derivatives = vec![zero.clone(); 6];
        let mut lambda_derivatives = vec![zero; 6];
        pdual_derivatives[0] = dpdual.clone();
        lambda_derivatives[0] = dlambda.clone();

        let result = onsite_ofx_energy_cartesian_gradient(
            &angular,
            &pdual,
            &lambda,
            2,
            &pdual_derivatives,
            &lambda_derivatives,
        )
        .unwrap();
        let h = 1.0e-6;
        let plus_pdual = perturb_matrix(&pdual, &dpdual, h);
        let minus_pdual = perturb_matrix(&pdual, &dpdual, -h);
        let plus_lambda = perturb_matrix(&lambda, &dlambda, h);
        let minus_lambda = perturb_matrix(&lambda, &dlambda, -h);
        let e_plus = onsite_ofx_energy_fock(&angular, &plus_pdual, &plus_lambda)
            .unwrap()
            .0;
        let e_minus = onsite_ofx_energy_fock(&angular, &minus_pdual, &minus_lambda)
            .unwrap()
            .0;
        let finite_difference = (e_plus - e_minus) / (2.0 * h);
        println!(
            "ofx_test energy={:.12} grad_atom0_x={:.12} fd_atom0_x={:.12}",
            result.energy, result.gradient[0][0], finite_difference
        );
        assert!((finite_difference - result.gradient[0][0]).abs() < 2.0e-10);
    }

    #[test]
    fn ofx_symv_work_vectors_reproduce_gdb_water_trace() {
        let pdual = Matrix::from_vec(
            6,
            6,
            vec![
                0.974206987552,
                0.0,
                -0.540068991253,
                -6.79377649164e-16,
                0.325548836097,
                0.325548836097,
                0.0,
                1.99999999995,
                0.0,
                0.0,
                0.0,
                0.0,
                -0.540068991253,
                0.0,
                1.71566570105,
                -2.88193116628e-16,
                0.172764217536,
                0.172764217536,
                -6.79377649164e-16,
                0.0,
                -2.88193116628e-16,
                1.00569179824,
                0.434942891546,
                -0.434942891546,
                0.325548836097,
                0.0,
                0.172764217536,
                0.434942891546,
                0.384995369418,
                0.008786039207,
                0.325548836097,
                0.0,
                0.172764217536,
                -0.434942891546,
                0.008786039207,
                0.384995369418,
            ],
        )
        .unwrap();
        let overlap = Matrix::from_vec(
            6,
            6,
            vec![
                1.0,
                0.0,
                0.0,
                0.0,
                0.504655832545,
                0.504655832545,
                0.0,
                1.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                1.0,
                0.0,
                0.264149242789,
                0.264149242789,
                0.0,
                0.0,
                0.0,
                1.0,
                0.397363675783,
                -0.397363675783,
                0.504655832545,
                0.0,
                0.264149242789,
                0.397363675783,
                1.0,
                0.194634069725,
                0.504655832545,
                0.0,
                0.264149242789,
                -0.397363675783,
                0.194634069725,
                1.0,
            ],
        )
        .unwrap();

        let work = ofx_symv_work_vectors(&pdual, &overlap).unwrap();
        assert_ofx_work_vectors_close(
            &work,
            &[
                0.974206987552,
                1.99999999995,
                1.71566570105,
                1.00569179824,
                0.384995369418,
                0.384995369418,
            ],
            &[
                1.30278722538117,
                1.99999999995,
                1.80693677553634,
                1.35135281052081,
                0.769461594283783,
                0.769461594283783,
            ],
            &[
                1.83194199994195,
                1.99999999995,
                1.95315990577712,
                1.81581914230473,
                1.56558062230703,
                1.56558062230703,
            ],
        );
    }

    #[test]
    fn ofx_symv_work_vectors_reproduce_gdb_methane_trace() {
        let pdual = Matrix::from_vec(
            8,
            8,
            vec![
                0.756198625165,
                -1.66109123018e-16,
                -3.32103233838e-16,
                -1.84806185215e-16,
                0.219480686093,
                0.219480686093,
                0.219480686093,
                0.219480686093,
                -1.66109123018e-16,
                0.829671810875,
                6.77535805238e-12,
                5.24577603578e-12,
                0.326701388483,
                -0.326701388478,
                0.326701388474,
                -0.326701388479,
                -3.32103233838e-16,
                6.77530254123e-12,
                0.829671810869,
                -7.85665976721e-12,
                0.326701388476,
                0.326701388477,
                -0.326701388471,
                -0.326701388482,
                -1.84806185215e-16,
                5.2457482802e-12,
                -7.85665976721e-12,
                0.829671810873,
                0.326701388477,
                -0.326701388483,
                -0.326701388473,
                0.326701388479,
                0.219480686093,
                0.326701388483,
                0.326701388476,
                0.326701388477,
                0.44963995013,
                -0.0649432661992,
                -0.0649432661934,
                -0.0649432661984,
                0.219480686093,
                -0.326701388478,
                0.326701388477,
                -0.326701388483,
                -0.0649432661992,
                0.449639950131,
                -0.0649432661942,
                -0.0649432661983,
                0.219480686093,
                0.326701388474,
                -0.326701388471,
                -0.326701388473,
                -0.0649432661934,
                -0.0649432661942,
                0.449639950123,
                -0.0649432661959,
                0.219480686093,
                -0.326701388479,
                -0.326701388482,
                0.326701388479,
                -0.0649432661984,
                -0.0649432661983,
                -0.0649432661959,
                0.449639950132,
            ],
        )
        .unwrap();
        let overlap = Matrix::from_vec(
            8,
            8,
            vec![
                1.0,
                0.0,
                0.0,
                0.0,
                0.491707220161,
                0.491707220161,
                0.491707220161,
                0.491707220161,
                0.0,
                1.0,
                0.0,
                0.0,
                0.283253110364,
                -0.283253110364,
                0.283253110364,
                -0.283253110364,
                0.0,
                0.0,
                1.0,
                0.0,
                0.283253110364,
                0.283253110364,
                -0.283253110364,
                -0.283253110364,
                0.0,
                0.0,
                0.0,
                1.0,
                0.283253110364,
                -0.283253110364,
                -0.283253110364,
                0.283253110364,
                0.491707220161,
                0.283253110364,
                0.283253110364,
                0.283253110364,
                1.0,
                0.16434368651,
                0.16434368651,
                0.16434368651,
                0.491707220161,
                -0.283253110364,
                0.283253110364,
                -0.283253110364,
                0.16434368651,
                1.0,
                0.16434368651,
                0.16434368651,
                0.491707220161,
                0.283253110364,
                -0.283253110364,
                -0.283253110364,
                0.16434368651,
                0.16434368651,
                1.0,
                0.16434368651,
                0.491707220161,
                -0.283253110364,
                -0.283253110364,
                0.283253110364,
                0.16434368651,
                0.16434368651,
                0.16434368651,
                1.0,
            ],
        )
        .unwrap();

        let work = ofx_symv_work_vectors(&pdual, &overlap).unwrap();
        assert_ofx_work_vectors_close(
            &work,
            &[
                0.756198625165,
                0.829671810875,
                0.829671810869,
                0.829671810873,
                0.44963995013,
                0.449639950131,
                0.449639950123,
                0.449639950132,
            ],
            &[
                1.18787957731627,
                1.19982854866209,
                1.19982854865382,
                1.19982854865952,
                0.803158694165832,
                0.803158694167283,
                0.803158694154966,
                0.803158694168702,
            ],
            &[
                1.86598843643476,
                1.73513011689115,
                1.73513011687953,
                1.73513011688773,
                1.58028279165448,
                1.58028279165655,
                1.58028279163735,
                1.58028279165871,
            ],
        );
    }

    #[test]
    fn mfx_fock_potential_gradient_matches_finite_difference() {
        let p = Matrix::from_vec(2, 2, vec![1.1, 0.2, 0.2, 0.7]).unwrap();
        let s = Matrix::from_vec(2, 2, vec![1.0, 0.3, 0.3, 1.0]).unwrap();
        let gamma = Matrix::from_vec(2, 2, vec![1.0, 0.5, 0.5, 0.8]).unwrap();
        let fock_adjoint = Matrix::from_vec(2, 2, vec![0.4, -0.1, 0.2, 0.7]).unwrap();
        let ds = Matrix::from_vec(2, 2, vec![0.0, 0.04, -0.01, 0.0]).unwrap();
        let dgamma = Matrix::from_vec(2, 2, vec![0.1, -0.03, 0.02, 0.2]).unwrap();
        let zero = Matrix::zeros(2, 2);
        let mut overlap_derivatives = vec![zero.clone(); 6];
        let mut gamma_derivatives = vec![zero; 6];
        overlap_derivatives[0] = ds.clone();
        gamma_derivatives[0] = dgamma.clone();

        let result = mfx_fock_potential_cartesian_gradient(
            &p,
            &s,
            &gamma,
            &fock_adjoint,
            2,
            &overlap_derivatives,
            &gamma_derivatives,
        )
        .unwrap();

        let h = 1.0e-6;
        let plus_s = perturb_matrix(&s, &ds, h);
        let minus_s = perturb_matrix(&s, &ds, -h);
        let plus_gamma = perturb_matrix(&gamma, &dgamma, h);
        let minus_gamma = perturb_matrix(&gamma, &dgamma, -h);
        let plus_fock = mfx_energy_fock_overlap(&p, &plus_s, &plus_gamma)
            .unwrap()
            .fock;
        let minus_fock = mfx_energy_fock_overlap(&p, &minus_s, &minus_gamma)
            .unwrap()
            .fock;
        let finite_difference = (fock_adjoint.trace_product(&plus_fock).unwrap()
            - fock_adjoint.trace_product(&minus_fock).unwrap())
            / (2.0 * h);
        assert!((finite_difference - result.gradient[0][0]).abs() < 1.0e-8);
    }

    #[test]
    fn dual_density_from_overlap_derivative_matches_finite_difference() {
        let p = Matrix::from_vec(2, 2, vec![0.6, 0.2, 0.2, 0.4]).unwrap();
        let s = Matrix::from_vec(2, 2, vec![1.0, 0.1, 0.1, 1.0]).unwrap();
        let ds = Matrix::from_vec(2, 2, vec![0.0, 0.03, 0.03, -0.02]).unwrap();
        let analytic = dual_density_from_overlap_derivative(&p, &s, &ds).unwrap();
        let h = 1.0e-6;
        let plus = dual_density_from_overlap(&p, &perturb_matrix(&s, &ds, h)).unwrap();
        let minus = dual_density_from_overlap(&p, &perturb_matrix(&s, &ds, -h)).unwrap();
        for row in 0..2 {
            for col in 0..2 {
                let finite_difference = (plus[(row, col)] - minus[(row, col)]) / (2.0 * h);
                assert!((finite_difference - analytic[(row, col)]).abs() < 1.0e-10);
            }
        }
    }

    #[test]
    fn ofx_dual_density_overlap_derivative_matches_finite_difference() {
        let p = Matrix::from_vec(2, 2, vec![0.6, 0.2, 0.2, 0.4]).unwrap();
        let s = Matrix::from_vec(2, 2, vec![1.0, 0.1, 0.1, 1.0]).unwrap();
        let ds = Matrix::from_vec(2, 2, vec![0.0, 0.03, 0.03, -0.02]).unwrap();
        let analytic = ofx_dual_density_overlap_derivative(&p, &s, &ds).unwrap();
        let h = 1.0e-6;
        let plus = symmetric_dual_density(&p, &perturb_matrix(&s, &ds, h)).unwrap();
        let minus = symmetric_dual_density(&p, &perturb_matrix(&s, &ds, -h)).unwrap();
        for row in 0..2 {
            for col in 0..2 {
                let finite_difference = (plus[(row, col)] - minus[(row, col)]) / (2.0 * h);
                assert!((finite_difference - analytic[(row, col)]).abs() < 1.0e-10);
            }
        }
    }
}
