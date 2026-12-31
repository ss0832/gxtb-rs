// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Born radii: the GBOBC-II descreening integral and its rescaling.
//! See [Onufriev, Bashford and Case (2004)](https://doi.org/10.1002/prot.20033).
//!
//! Each atom's effective Born radius measures how buried it is. The raw
//! descreening integral `ψ_i` sums, over neighbours `j`, how much of atom `i`'s
//! Coulomb field is displaced by `j`'s descreening sphere `ρ_j = R_j·s_j`; the
//! GBOBC-II rescaling then maps `ψ` onto a radius that saturates smoothly
//! instead of diverging.
//!
//! ```text
//!   x_i    = ψ_i · svdw_i / 2
//!   arg    = α·x − β·x² + γ·x³           (α = 1, β = 0.8, γ = 4.85)
//!   R^B_i  = c₁ / ( 1/svdw_i − tanh(arg)/R_i )
//! ```
//!
//! Two regimes of the integrand exist and they are NOT the same expression:
//! a neighbour's descreening sphere either reaches inside atom `i`'s own vdW
//! sphere or it does not. The overlapping branch also carries an extra `1/r`
//! on its derivative that the non-overlapping one does not — the two code paths
//! look alike and differ in exactly that factor, which is the single easiest
//! thing to get wrong here (and would show up only as a wrong gradient, since
//! the values would still be right).
//!
//! # Generic value path (the generic solvation value paths, design §1.3)
//! The three production functions here each return a VALUE together with a
//! hand-written first derivative (`pair_integrand` as a tuple, `BornPsi` and
//! `BornRadii` as structs), so design §1.3's same-name rule cannot apply; under
//! the **value-path twin rule** (the generic q-vSZP value path/the generic overlap value path precedent) each
//! gets a `*_value<T: Scalar>` twin beside it — `pair_integrand_value`,
//! `descreening_integral_value`, `born_radii_value` (crate-private, so named
//! rather than linked) — whose `f64`
//! instantiation is gated `to_bits` against the LIVE production body on a
//! 1000-point grid (the `twin_gates` test module). Seeded with a
//! [`Jet`](crate::jet::Jet) in the positions, the twins carry the Born radii
//! to any order; the hand-written `dpsi`/`dradii` stay the production first
//! derivative and the order-1 gate reference (`crate::jet::alpb_slice`).
//!
//! Kinks (design §1.2, audited in `crate::jet::kink_audit`): the two region
//! edges of the integrand — `r = R_i + ρ_j` (non-overlapping ↔ overlapping)
//! and `r + ρ_j = R_i` (overlapping ↔ engulfed) — are MODEL kinks, `C⁰` in
//! the integrand and therefore `C⁰` in `ψ`; the gate fixtures keep every pair
//! at least `5h` from both edges. The 35 Å cutoff and the coincident-atom
//! exclusion are numerical guards decided on the base-point value.

use crate::jet::{LhsOps, Scalar};

/// GBOBC-II rescaling constants (Onufriev–Bashford–Case, "OBC-II").
const OBC_ALPHA: f64 = 1.0;
const OBC_BETA: f64 = 0.8;
const OBC_GAMMA: f64 = 4.85;

/// Descreening-integral cutoff (35 Å in bohr): beyond this a neighbour's
/// contribution to `ψ` is below the model's own noise. This is the ONLY cutoff
/// on the Born side — the Born INTERACTION matrix has none.
pub(crate) const BORN_INTEGRAL_CUTOFF: f64 = 35.0 * crate::solvation::model::ANGSTROM_TO_BOHR;
/// `BORN_INTEGRAL_CUTOFF²`, the squared-distance form the pair loop compares
/// against. A `const` so the generic loop can use it without an `f64 * f64`
/// product inside the `LhsOps` scope (design §1.2); const evaluation is the same
/// correctly-rounded IEEE product as the run-time one, so the bits agree.
const BORN_INTEGRAL_CUTOFF2: f64 = BORN_INTEGRAL_CUTOFF * BORN_INTEGRAL_CUTOFF;

// ---------------------------------------------------------------------------
// `f64`-only prefactors of the generic bodies (design §1.2 `LhsOps` trap): inside
// a scope carrying `where f64: LhsOps<T>` an `f64 ∘ f64` binary operation
// resolves against the param-env candidate and fails to compile, so every
// purely-`f64` piece of the twins below is a NON-generic `#[inline(always)]`
// helper in the EXACT operation order of the production body.
// ---------------------------------------------------------------------------

/// `a + b` — the `vdw_self + descreening_other` region edge.
#[inline(always)]
fn sum_f64(a: f64, b: f64) -> f64 {
    a + b
}

/// `a − b` — the `vdw_radii[atom] - born_offset` shift.
#[inline(always)]
fn difference_f64(a: f64, b: f64) -> f64 {
    a - b
}

/// `1.0 / x` — the `inverse_vdw` / `inverse_shifted` reciprocals, kept as a
/// literal division (design §1.2 forbids `recip()` on the `f64` path).
#[inline(always)]
fn reciprocal_f64(x: f64) -> f64 {
    1.0 / x
}

/// The descreening integral and its geometry derivatives.
#[cfg(test)]
pub(crate) struct BornPsi {
    /// `psi[i]`, dimensionless.
    pub psi: Vec<f64>,
    /// `dpsi[i][j] = ∂ψ_i/∂R_j` (3-vector). Note the index order: the OUTER
    /// index owns the ψ, the inner one is differentiated. The transposed
    /// layout gives a gradient that looks nearly right — the matrix is close to
    /// symmetric — which is why it is stated here rather than left to the
    /// reader.
    pub dpsi: Vec<Vec<[f64; 3]>>,
}

/// Contributions to the partial-overlap integral and its radial derivative
/// near the inner tangency. Integrate in the coordinate z = r + s - rho,
/// where the two vanishing factors are explicit: z (2 s - z)/(r + s - z)^3.
fn inner_tangency_cap<T: Scalar>(outer: T, exposed: T, s: f64, inverse_r: T) -> (T, T)
where
    f64: LhsOps<T>,
{
    let ratio = exposed / outer;
    let mut coefficient = T::from_f64(1.0);
    let mut value_series = T::from_f64(0.0);
    let mut derivative_series = T::from_f64(0.0);
    for k in 0..16 {
        let order = f64::from(k);
        let [
            model_value,
            model_derivative,
            coefficient_ratio,
            denominator_value,
            denominator_derivative,
        ] = tangency_series_coefficients(s, order);
        value_series += coefficient * (model_value - exposed / denominator_value);
        derivative_series += coefficient * (model_derivative - exposed / denominator_derivative);
        coefficient *= ratio * coefficient_ratio;
    }
    let kernel = (exposed / outer) * inverse_r / (outer * outer);
    let value = 0.5 * kernel * exposed * value_series;
    let radial = kernel * derivative_series - value * inverse_r;
    (value, radial)
}

fn tangency_series_coefficients(s: f64, order: f64) -> [f64; 5] {
    let (first, second, third) = (order + 1.0, order + 2.0, order + 3.0);
    [2.0 * s / second, s / first, third / first, third, second]
}

/// One atom's contribution to the pair integrand, as `(value, radial
/// derivative coefficient)` where the coefficient already multiplies the
/// CARTESIAN separation vector.
fn pair_integrand(
    distance: f64,
    inverse_distance: f64,
    descreening_other: f64,
    vdw_self: f64,
) -> (f64, f64) {
    let plus = distance + descreening_other;
    let minus = distance - descreening_other;
    if distance >= vdw_self + descreening_other {
        // NON-OVERLAPPING: the neighbour's descreening sphere lies entirely
        // outside this atom's vdW sphere.
        let product = plus * minus;
        let ratio = descreening_other / product;
        let logarithm = 0.5 * (minus / plus).ln() * inverse_distance;
        let value = ratio + logarithm;
        let derivative =
            -2.0 * ratio / product + (ratio - logarithm) * inverse_distance * inverse_distance;
        (value, derivative)
    } else if plus > vdw_self {
        let exposed = plus - vdw_self;
        if exposed <= 0.0625 * plus {
            let (value, radial) =
                inner_tangency_cap(plus, exposed, descreening_other, inverse_distance);
            return (value, radial * inverse_distance);
        }
        // OVERLAPPING. When this guard fails the neighbour's sphere is fully
        // engulfed and contributes EXACTLY zero — not a small amount.
        let half = 0.5 * inverse_distance;
        let quarter = half * half;
        let inverse_vdw = 1.0 / vdw_self;
        let inverse_plus = 1.0 / plus;
        let scaled = plus * inverse_vdw;
        let logarithm = scaled.ln();
        let value = inverse_vdw - inverse_plus
            + half * (0.5 * minus * (inverse_plus - inverse_vdw * scaled) - logarithm);
        let derivative = inverse_plus
            * inverse_plus
            * (1.0 - 0.25 * minus * inverse_distance * (1.0 + scaled * scaled))
            + descreening_other * quarter * (inverse_plus - inverse_vdw * scaled)
            + half * (inverse_distance * logarithm - inverse_plus);
        // ★ The extra 1/r that the non-overlapping branch does NOT have.
        (value, derivative * inverse_distance)
    } else {
        (0.0, 0.0)
    }
}

/// VALUE-PATH TWIN of [`pair_integrand`]: the integrand
/// alone, generic over [`Scalar`], in the production operation order —
/// bit-identical to `pair_integrand(..).0` at `T = f64` (`twin_gates`).
///
/// Both region tests are taken on the base-point VALUE (design §1.2): they are
/// the model's `C⁰` kinks, so a Jet returns the one-sided derivative of the
/// branch the base point sits in, and gate fixtures keep an edge margin.
pub(crate) fn pair_integrand_value<T: Scalar>(
    distance: T,
    inverse_distance: T,
    descreening_other: f64,
    vdw_self: f64,
) -> T
where
    f64: LhsOps<T>,
{
    let plus = distance + descreening_other;
    let minus = distance - descreening_other;
    if distance.value() >= sum_f64(vdw_self, descreening_other) {
        let product = plus * minus;
        let ratio = descreening_other / product;
        let logarithm = 0.5 * (minus / plus).ln() * inverse_distance;
        ratio + logarithm
    } else if plus.value() > vdw_self {
        let exposed = plus - vdw_self;
        if exposed.value() <= (plus * 0.0625).value() {
            return inner_tangency_cap(plus, exposed, descreening_other, inverse_distance).0;
        }
        let half = 0.5 * inverse_distance;
        let inverse_vdw = reciprocal_f64(vdw_self);
        let inverse_plus = 1.0 / plus;
        let scaled = plus * inverse_vdw;
        let logarithm = scaled.ln();
        inverse_vdw - inverse_plus
            + half * (0.5 * minus * (inverse_plus - inverse_vdw * scaled) - logarithm)
    } else {
        T::from_f64(0.0)
    }
}

/// Compute `ψ` and `∂ψ/∂R` for every atom.
/// `descreening_radii` holds RHO = R_vdw * s in BOHR, not the dimensionless
/// factor `s`. Passing `s` by mistake is silent: the integrand stays finite and
/// smooth, every derivative gate still passes, and the Born radii come out
/// barely different from the isolated ones — the model just stops describing
/// burial. (Caught here by a hand calculation disagreeing with the code by 19x.)
#[cfg(test)]
pub(crate) fn descreening_integral(
    positions: &[[f64; 3]],
    vdw_radii: &[f64],
    descreening_radii: &[f64],
) -> BornPsi {
    let count = positions.len();
    let mut psi = vec![0.0f64; count];
    let mut dpsi = vec![vec![[0.0f64; 3]; count]; count];

    for_descreening_pair(positions, vdw_radii, descreening_radii, |i, j, separation, vi, di, vj, dj| {
        psi[i] += vi;
        psi[j] += vj;
        for axis in 0..3 {
            let left = di * separation[axis];
            let right = dj * separation[axis];
            dpsi[i][i][axis] += left;
            dpsi[i][j][axis] -= left;
            dpsi[j][j][axis] -= right;
            dpsi[j][i][axis] += right;
        }
    });
    BornPsi { psi, dpsi }
}

fn for_descreening_pair(
    positions: &[[f64; 3]], vdw_radii: &[f64], descreening_radii: &[f64],
    mut visit: impl FnMut(usize, usize, [f64; 3], f64, f64, f64, f64),
) {
    let count = positions.len();
    for i in 0..count {
        for j in 0..i {
            let mut separation = [0.0f64; 3];
            let mut distance2 = 0.0;
            for axis in 0..3 {
                separation[axis] = positions[i][axis] - positions[j][axis];
                distance2 += separation[axis] * separation[axis];
            }
            if distance2 >= BORN_INTEGRAL_CUTOFF * BORN_INTEGRAL_CUTOFF {
                continue;
            }
            let distance = distance2.sqrt();
            if distance < 1.0e-12 {
                // Coincident atoms: the Fortran has no guard here and produces
                // NaN. Skipping is the only defensible answer — a zero-distance
                // pair is a broken geometry, and passing it to every downstream
                // energy with NaN diagnoses it worse than not contributing.
                continue;
            }
            let inverse_distance = 1.0 / distance;

            let (vi, di) = pair_integrand(distance, inverse_distance, descreening_radii[j], vdw_radii[i]);
            let (vj, dj) = pair_integrand(distance, inverse_distance, descreening_radii[i], vdw_radii[j]);
            visit(i,j,separation,vi,di,vj,dj);
        }
    }
}

/// Add the Cartesian derivative of an energy with the specified descreening
/// adjoints dE/dψ (Hartree per unit of the descreening integral).
/// The reverse contraction follows [axtb's Born kernel](https://github.com/atomsforhumanity/axtb/blob/65d0f64a9a8211f73b0738ff908b7a414975f50b/crates/solvation/src/born.rs).
pub(crate) fn add_descreening_gradient(
    positions: &[[f64; 3]], vdw: &[f64], descreening: &[f64], adjoints: &[f64], gradient: &mut [[f64; 3]],
) {
    for_descreening_pair(positions, vdw, descreening, |i,j,r,_,di,_,dj| {
        let factor = adjoints[i] * di + adjoints[j] * dj;
        for axis in 0..3 {
            let term = factor * r[axis];
            gradient[i][axis] += term;
            gradient[j][axis] -= term;
        }
    });
}

/// VALUE-PATH TWIN of [`descreening_integral`]: `ψ` alone,
/// generic over [`Scalar`] in the positions, in the production loop order —
/// bit-identical to `descreening_integral(..).psi` at `T = f64`
/// (`twin_gates`). The 35 Å cutoff and the coincident-atom exclusion are
/// decided on the base-point value (numerical guards, zero derivative; the
/// pair SET is fixed at the base point exactly as the Ewald image sets are).
pub(crate) fn descreening_integral_value<T: Scalar>(
    positions: &[[T; 3]],
    vdw_radii: &[f64],
    descreening_radii: &[f64],
) -> Vec<T>
where
    f64: LhsOps<T>,
{
    let count = positions.len();
    let mut psi = vec![T::from_f64(0.0); count];
    for i in 0..count {
        for j in 0..i {
            let mut separation = [T::from_f64(0.0); 3];
            let mut distance2 = T::from_f64(0.0);
            for axis in 0..3 {
                separation[axis] = positions[i][axis] - positions[j][axis];
                distance2 += separation[axis] * separation[axis];
            }
            if distance2.value() >= BORN_INTEGRAL_CUTOFF2 {
                continue;
            }
            let distance = distance2.sqrt();
            if distance.value() < 1.0e-12 {
                continue;
            }
            let inverse_distance = 1.0 / distance;
            psi[i] += pair_integrand_value(
                distance,
                inverse_distance,
                descreening_radii[j],
                vdw_radii[i],
            );
            psi[j] += pair_integrand_value(
                distance,
                inverse_distance,
                descreening_radii[i],
                vdw_radii[j],
            );
        }
    }
    psi
}

/// Effective Born radii and `∂R^B/∂R` from the descreening integral.
#[cfg(test)]
pub(crate) struct BornRadii {
    /// Effective Born radius per atom (bohr).
    pub radii: Vec<f64>,
    /// `dradii[i][j] = ∂R^B_i/∂R_j`, same index order as [`BornPsi::dpsi`].
    pub dradii: Vec<Vec<[f64; 3]>>,
}

/// Apply the GBOBC-II rescaling to `ψ`, chaining its derivative onto `∂ψ/∂R`.
#[cfg(test)]
pub(crate) fn born_radii(
    psi: &BornPsi,
    vdw_radii: &[f64],
    born_offset: f64,
    born_scale: f64,
) -> BornRadii {
    let count = vdw_radii.len();
    let mut radii = vec![0.0f64; count];
    let mut dradii = psi.dpsi.clone();
    for atom in 0..count {
        let (radius, chain) = born_radius_and_slope(psi.psi[atom], vdw_radii[atom], born_offset, born_scale);
        radii[atom] = radius;
        for other in 0..count {
            for axis in 0..3 {
                dradii[atom][other][axis] *= chain;
            }
        }
    }
    BornRadii { radii, dradii }
}

/// GBOBC-II radius and derivative with respect to its descreening integral.
pub(crate) fn born_radius_and_slope(psi: f64, vdw: f64, born_offset: f64, born_scale: f64) -> (f64, f64) {
        let shifted = vdw - born_offset;
        let inverse_shifted = 1.0 / shifted;
        let inverse_vdw = 1.0 / vdw;
        let x = psi * 0.5 * shifted;
        let quadratic = x * (OBC_GAMMA * x - OBC_BETA);
        let argument = x * (OBC_ALPHA + quadratic);
        // d(argument)/dx = 3γx² − 2βx + α, written as the Fortran does so the
        // two can be compared line by line.
        let argument_derivative = 2.0 * quadratic + OBC_ALPHA + OBC_GAMMA * x * x;
        let tanh = argument.tanh();
        let cosh = argument.cosh();
        let denominator = inverse_shifted - inverse_vdw * tanh;
        let radius = born_scale / denominator;
        let scaled_cosh = cosh * denominator;
        let chain = born_scale * 0.5 * shifted * inverse_vdw * argument_derivative
            / (scaled_cosh * scaled_cosh);
    (radius, chain)
}

/// VALUE-PATH TWIN of [`born_radii`]: the GBOBC-II
/// rescaling of a [`Scalar`]-valued `ψ`, in the production operation order —
/// bit-identical to `born_radii(..).radii` at `T = f64` (`twin_gates`). No
/// guards, no kinks: `tanh` is entire and the two reciprocals are of
/// parameters.
pub(crate) fn born_radii_value<T: Scalar>(
    psi: &[T],
    vdw_radii: &[f64],
    born_offset: f64,
    born_scale: f64,
) -> Vec<T>
where
    f64: LhsOps<T>,
{
    let count = vdw_radii.len();
    let mut radii = vec![T::from_f64(0.0); count];
    for atom in 0..count {
        let shifted = difference_f64(vdw_radii[atom], born_offset);
        let inverse_shifted = reciprocal_f64(shifted);
        let inverse_vdw = reciprocal_f64(vdw_radii[atom]);
        let x = psi[atom] * 0.5 * shifted;
        let quadratic = x * (OBC_GAMMA * x - OBC_BETA);
        let argument = x * (OBC_ALPHA + quadratic);
        let tanh = argument.tanh();
        let denominator = inverse_shifted - inverse_vdw * tanh;
        radii[atom] = born_scale / denominator;
    }
    radii
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn descreening_preserves_the_correct_one_sided_tangency_limits() {
        type J = crate::jet::Jet<1, 1, 2>;
        let mut distances = vec![1.5, 2.0, 3.0, 4.0, 5.0];
        for edge in [2.0, 4.0] {
            for exponent in [-8, -16, -24] {
                let step = 2.0_f64.powi(exponent);
                distances.extend([edge - step, edge + step]);
            }
        }
        let reference = |r: f64, panels: usize| {
            let low = (r - 1.0).max(3.0);
            let span = r + 1.0 - low;
            if span <= 0.0 {
                return [0.0, 0.0];
            }
            let step = 1.0 / panels as f64;
            let mut sum = [0.0; 2];
            for i in 0..=panels {
                let t = i as f64 * step;
                let rho = low + span * t;
                let weight = if i == 0 || i == panels {
                    1.0
                } else if i % 2 == 1 {
                    4.0
                } else {
                    2.0
                };
                let denominator = rho.powi(3);
                sum[0] +=
                    weight * (span * (1.0 - t)) * ((low - (r - 1.0)) + span * t) / denominator;
                sum[1] += weight * 2.0 * (rho - r) / denominator;
            }
            let value = sum[0] * span * step / (6.0 * r);
            let derivative = sum[1] * span * step / (6.0 * r) - value / r;
            [value, derivative]
        };
        let mut value_error = 0.0_f64;
        let mut derivative_error = 0.0_f64;
        let mut cap_relative_error = 0.0_f64;
        for r in distances {
            let exact = reference(r, 2048);
            let coarse = reference(r, 1024);
            assert!((exact[0] - coarse[0]).abs() < 1e-13 && (exact[1] - coarse[1]).abs() < 1e-10);
            let (value, cartesian) = pair_integrand(r, r.recip(), 1.0, 3.0);
            let recovered = J::variable(r, 0);
            let jet = pair_integrand_value(recovered, J::constant(1.0) / recovered, 1.0, 3.0);
            assert_eq!(value, jet.value());
            value_error = value_error.max((value - exact[0]).abs());
            for derivative in [cartesian * r, jet.gradient()[0]] {
                derivative_error = derivative_error.max((derivative - exact[1]).abs());
                if r > 2.0 && r < 2.01 {
                    assert!(derivative > 0.0);
                    cap_relative_error =
                        cap_relative_error.max((derivative / exact[1] - 1.0).abs());
                }
                if r <= 2.0 {
                    assert_eq!(derivative, 0.0);
                }
            }
            if r > 2.0 && r < 2.01 {
                assert!(value > 0.0);
                cap_relative_error = cap_relative_error.max((value / exact[0] - 1.0).abs());
            }
            if r <= 2.0 {
                assert_eq!(value, 0.0);
            }
        }
        assert!(value_error < 1e-12 && derivative_error < 1e-9 && cap_relative_error < 1e-11);
        eprintln!(
            "Born value error {value_error:.3e}, radial error {derivative_error:.3e}, cap relative error {cap_relative_error:.3e}"
        );
    }


    /// An ISOLATED atom has `ψ = 0`, hence `arg = 0` and `tanh = 0`, so its
    /// Born radius is exactly `c₁·R_vdw` when the offset vanishes (which it
    /// does for every shipped ALPB set). Closed form, so this pins the
    /// rescaling algebra without any reference data.
    #[test]
    fn an_isolated_atom_has_the_scaled_vdw_radius() {
        let positions = [[0.0, 0.0, 0.0]];
        let vdw = [3.0];
        // RHO = R * s in bohr, not the bare factor s.
        let descreening = [3.0 * 0.8];
        let psi = descreening_integral(&positions, &vdw, &descreening);
        assert_eq!(psi.psi[0], 0.0, "an isolated atom cannot be descreened");
        let radii = born_radii(&psi, &vdw, 0.0, 1.5);
        assert!(
            (radii.radii[0] - 4.5).abs() < 1.0e-14,
            "isolated Born radius must be c1*R = 4.5, got {}",
            radii.radii[0]
        );
    }

    /// Burying an atom must GROW its effective Born radius, monotonically as
    /// the neighbour approaches.
    ///
    /// The direction is worth stating because it reads backwards at first: a
    /// BIGGER effective radius means LESS solvation, since the Born energy goes
    /// like `k_ε q²/(2R^B)` with `k_ε < 0`. A buried atom behaves like a large,
    /// hard-to-reach sphere. Getting the sign of the descreening integral
    /// backwards would make buried atoms MORE solvated than exposed ones —
    /// qualitatively wrong, and perfectly smooth, so nothing else would catch
    /// it. (This test was first written with the opposite expectation and the
    /// code was right.)
    #[test]
    fn burying_an_atom_grows_its_born_radius() {
        let vdw = [3.0, 3.0];
        let descreening = [3.0 * 0.8, 3.0 * 0.8];
        let isolated = born_radii(
            &descreening_integral(&[[0.0, 0.0, 0.0]], &[3.0], &[3.0 * 0.8]),
            &[3.0],
            0.0,
            1.0,
        )
        .radii[0];
        let mut previous = isolated;
        // The last three separations are inside `R_i + rho_j = 5.4`, so the
        // sweep crosses into the OVERLAPPING branch — the growth must stay
        // monotone across that boundary, which is what makes the two branches
        // a single continuous function rather than two functions that happen to
        // be defined on adjacent intervals.
        for separation in [12.0, 9.0, 7.0, 5.5, 4.5, 3.5] {
            let positions = [[0.0, 0.0, 0.0], [separation, 0.0, 0.0]];
            let radii = born_radii(
                &descreening_integral(&positions, &vdw, &descreening),
                &vdw,
                0.0,
                1.0,
            );
            assert!(
                radii.radii[0] > previous,
                "separation {separation}: Born radius {} did not grow above {previous}",
                radii.radii[0]
            );
            previous = radii.radii[0];
        }
        assert!(previous > isolated);

        // Magnitude, on a geometry that is actually BURIED: one atom at the
        // centre of an octahedron of six neighbours. A single neighbour moves
        // the radius by a fraction of a percent no matter how close it comes,
        // so asserting a percentage on the two-atom sweep above would have been
        // a threshold with no physical content.
        let shell = 4.0;
        let mut positions = vec![[0.0, 0.0, 0.0]];
        for axis in 0..3 {
            for sign in [1.0, -1.0] {
                let mut neighbour = [0.0f64; 3];
                neighbour[axis] = sign * shell;
                positions.push(neighbour);
            }
        }
        let buried_vdw = vec![3.0; positions.len()];
        let buried_descreening = vec![3.0 * 0.8; positions.len()];
        let buried = born_radii(
            &descreening_integral(&positions, &buried_vdw, &buried_descreening),
            &buried_vdw,
            0.0,
            1.0,
        );
        assert!(
            buried.radii[0] > 1.2 * isolated,
            "an octahedrally buried atom must have a substantially larger Born radius than an \
             isolated one: {} vs {isolated}",
            buried.radii[0]
        );
        // ...and its neighbours, exposed on five sides, much less so.
        assert!(
            buried.radii[1] < buried.radii[0],
            "the central atom must be more buried than the shell: {} vs {}",
            buried.radii[0],
            buried.radii[1]
        );
    }

    /// `∂R^B/∂R` must match a central difference of the radii themselves —
    /// the gate that catches the overlapping branch's extra `1/r`, a sign slip,
    /// or the transposed `dpsi` index order (all three leave the VALUES right).
    #[test]
    fn born_radius_derivatives_match_finite_differences() {
        let vdw = [3.0, 2.6, 3.4];
        let descreening = [3.0 * 0.8, 2.6 * 0.72, 3.4 * 0.9];
        // Deliberately close enough that the OVERLAPPING branch is active for
        // at least one pair: 4.4 < R_i + rho_j for these radii.
        let positions = [[0.0, 0.0, 0.0], [4.4, 0.0, 0.0], [1.1, 3.9, 0.6]];
        let analytic = born_radii(
            &descreening_integral(&positions, &vdw, &descreening),
            &vdw,
            0.0,
            1.4,
        );

        let step = 1.0e-5;
        let mut worst = 0.0f64;
        let mut scale = 0.0f64;
        for moved in 0..positions.len() {
            for axis in 0..3 {
                let mut plus = positions;
                let mut minus = positions;
                plus[moved][axis] += step;
                minus[moved][axis] -= step;
                let radii_plus = born_radii(
                    &descreening_integral(&plus, &vdw, &descreening),
                    &vdw,
                    0.0,
                    1.4,
                );
                let radii_minus = born_radii(
                    &descreening_integral(&minus, &vdw, &descreening),
                    &vdw,
                    0.0,
                    1.4,
                );
                for owner in 0..positions.len() {
                    let reference =
                        (radii_plus.radii[owner] - radii_minus.radii[owner]) / (2.0 * step);
                    worst = worst.max((analytic.dradii[owner][moved][axis] - reference).abs());
                    scale = scale.max(reference.abs());
                }
            }
        }
        assert!(
            scale > 1.0e-3,
            "fixture is too far apart to exercise the derivative: max |dR/dr| = {scale:.3e}"
        );
        assert!(
            worst < 1.0e-7,
            "analytic dR^B/dR vs FD: max dev {worst:.3e} (max |dR/dr| = {scale:.3e})"
        );
    }

    /// Translating the whole molecule must not change any Born radius, so every
    /// row of `∂R^B/∂R` must sum to zero. Reference-free, and it catches an
    /// asymmetric scatter that an FD check against the same code would not.
    #[test]
    fn born_radius_derivatives_are_translationally_invariant() {
        let vdw = [3.0, 2.6, 3.4, 2.2];
        let descreening = [3.0 * 0.8, 2.6 * 0.72, 3.4 * 0.9, 2.2 * 0.65];
        let positions = [
            [0.0, 0.0, 0.0],
            [4.4, 0.0, 0.0],
            [1.1, 3.9, 0.6],
            [-2.3, 1.4, 3.1],
        ];
        let radii = born_radii(
            &descreening_integral(&positions, &vdw, &descreening),
            &vdw,
            0.0,
            1.4,
        );
        let mut worst = 0.0f64;
        for owner in 0..positions.len() {
            for axis in 0..3 {
                let sum: f64 = (0..positions.len())
                    .map(|moved| radii.dradii[owner][moved][axis])
                    .sum();
                worst = worst.max(sum.abs());
            }
        }
        assert!(
            worst < 1.0e-12,
            "translational invariance of dR^B/dR violated by {worst:.3e}"
        );
    }
}

/// the generic solvation value paths twin gates (a compliance review, design §1.6(b)): the `f64`
/// instantiation of each value-path twin against the LIVE production body it
/// shadows, `to_bits` on a fixed 1000-point grid. Stronger than a frozen
/// `mod legacy`: the reference is the code production runs today.
#[cfg(test)]
mod twin_gates {
    use super::*;

    const GRID: usize = 1000;

    /// `i/999` on the fixed grid, and two decorrelated companions.
    fn unit(i: usize) -> (f64, f64, f64) {
        let u = i as f64 / (GRID - 1) as f64;
        let v = (u * 0.618_033_988_749_895 * 37.0).fract();
        let w = (u * 0.414_213_562_373_095 * 53.0).fract();
        (u, v, w)
    }

    fn assert_bits(what: &str, i: usize, twin: f64, live: f64) {
        assert_eq!(
            twin.to_bits(),
            live.to_bits(),
            "{what}: bit drift at grid point {i}: twin {twin:e} vs live {live:e}"
        );
    }

    /// 1000 points spanning the physical domain of the integrand: distances
    /// `r ∈ [0.3, 14]` bohr, descreening radii `ρ ∈ [0.5, 4.5]`, vdW radii
    /// `R ∈ [1.5, 5]`. All three branches are visited (the sweep crosses both
    /// region edges; every 100th point is forced onto the engulfed branch by
    /// a tiny distance).
    #[test]
    fn pair_integrand_value_is_bit_identical_to_the_live_body() {
        let mut branches = [0usize; 3];
        for i in 0..GRID {
            let (u, v, w) = unit(i);
            let distance = if i % 100 == 0 { 0.3 } else { 0.3 + 13.7 * u };
            let descreening_other = 0.5 + 4.0 * v;
            let vdw_self = 1.5 + 3.5 * w;
            let inverse_distance = 1.0 / distance;
            let live = pair_integrand(distance, inverse_distance, descreening_other, vdw_self);
            let twin = pair_integrand_value::<f64>(
                distance,
                inverse_distance,
                descreening_other,
                vdw_self,
            );
            assert_bits("pair_integrand_value", i, twin, live.0);
            let branch = if distance >= vdw_self + descreening_other {
                0
            } else if distance + descreening_other > vdw_self {
                1
            } else {
                2
            };
            branches[branch] += 1;
        }
        assert!(
            branches.iter().all(|&n| n > 0),
            "the grid did not visit every branch of the integrand: {branches:?}"
        );
        println!(
            "the generic solvation value paths pair_integrand twin: 1000/1000 bit-identical, branch visits {branches:?}"
        );
    }

    /// 1000 four-atom geometries (positions in a 12-bohr box, radii from the
    /// physical range) for the full `ψ` and Born-radius chains, `to_bits` on
    /// every atom. Every 250th geometry carries a coincident pair (the
    /// `r < 1e-12` guard) and every 333rd a pair beyond the 35 Å cutoff.
    #[test]
    fn descreening_and_born_radii_twins_are_bit_identical_to_the_live_bodies() {
        let mut guarded = 0usize;
        for i in 0..GRID {
            let (u, v, w) = unit(i);
            let mut positions = [[0.0f64; 3]; 4];
            for (atom, position) in positions.iter_mut().enumerate() {
                let (a, b, c) = unit((i * 7 + atom * 131) % GRID);
                *position = [12.0 * a - 6.0, 12.0 * b - 6.0, 12.0 * c - 6.0];
            }
            if i % 250 == 0 {
                positions[1] = positions[0];
                guarded += 1;
            }
            if i % 333 == 0 {
                positions[3][0] += 80.0;
                guarded += 1;
            }
            let vdw = [1.5 + 3.5 * u, 2.0 + 2.0 * v, 1.8 + 3.0 * w, 2.5 + 1.5 * u];
            let descreening = [
                vdw[0] * 0.8,
                vdw[1] * (0.5 + 0.4 * v),
                vdw[2] * 0.72,
                vdw[3] * 0.9,
            ];
            let offset = if i % 2 == 0 { 0.0 } else { 0.09 * v };
            let scale = 1.0 + 0.8 * w;

            let live_psi = descreening_integral(&positions, &vdw, &descreening);
            let twin_psi = descreening_integral_value::<f64>(&positions, &vdw, &descreening);
            for atom in 0..4 {
                assert_bits(
                    &format!("descreening_integral_value[{atom}]"),
                    i,
                    twin_psi[atom],
                    live_psi.psi[atom],
                );
            }
            let live_radii = born_radii(&live_psi, &vdw, offset, scale);
            let twin_radii = born_radii_value::<f64>(&twin_psi, &vdw, offset, scale);
            for atom in 0..4 {
                assert_bits(
                    &format!("born_radii_value[{atom}]"),
                    i,
                    twin_radii[atom],
                    live_radii.radii[atom],
                );
            }
        }
        assert!(
            guarded >= 7,
            "the guard branches were not exercised ({guarded})"
        );
        println!(
            "the generic solvation value paths descreening/born twins: 1000/1000 geometries bit-identical ({guarded} guard \
             visits)"
        );
    }
}
