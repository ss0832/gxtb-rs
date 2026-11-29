// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! GAUGE-FREE sigma/pi/delta channel projectors of the diatomic frame, with
//! EXACT bond derivatives (value / gradient / Hessian via [`Trio2`]).
//!
//! The tblite harmonic transform `T(bond)` has a gauge-arbitrary azimuth that
//! is SINGULAR for axis-parallel bonds, but the assembled scaled overlap
//! `S~ = T (K o (T^T S T')) T'^T` is gauge-invariant and equals the projector
//! form `S~ = S + sum_c (k_c - 1) P_c^{lL}(u) S P_c^{lR}(u)` with
//! `u = bond/|bond|` -- the channel projectors `P_c^l(u)` are POLYNOMIAL
//! matrices in `u` (smooth everywhere off `r = 0`, no gauge singularity):
//!
//! - s: `P_sigma = [1]`;
//! - p (tblite order `[py, pz, px]`, lab components `y,z,x`):
//!   `P_sigma[(i,j)] = u_i u_j`, `P_pi = I - P_sigma`;
//! - d (tblite order `[dxy, dyz, dz2, dxz, dx2-y2]`): via the trace-orthonormal
//!   symmetric-traceless matrix representation `M_i` of the real d harmonics
//!   and the exact channel operators on that space (`sig = u u^T`,
//!   `pi = I - sig`): `P_pi(M) = sig M pi + pi M sig`,
//!   `P_delta(M) = pi M pi - (1/2) pi tr(pi M)`, `P_sigma = 1 - P_pi - P_delta`;
//!   matrix elements `P_c[(i,j)] = tr(M_i P_c(M_j))`;
//! - l >= 3: tblite leaves f/g UNTRANSFORMED and UNSCALED -- no channel term
//!   (`channel_projectors` returns `None`).
//!
//! The projector form and the production transform sandwich differ only on
//! the m-MISMATCHED local channel elements, which vanish analytically by the
//! diatomic m-selection rule (asserted to roundoff in the
//! `hessian::scaled_overlap_analytic` value gate). Consumers: the production
//! first derivative's axis-parallel branch
//! ([`crate::formula::diatomic_grad::diatomic_frame_scaled_overlap_derivs`])
//! and the fully-analytic scaled-PP Hessian channel
//! (`hessian::scaled_overlap_analytic`).

//! # the generic overlap value path (design §1.3 (the generic overlap value path))
//! [`channel_projectors_value`] is the same construction written once over
//! `T: Scalar`. At `T = f64` it reproduces the `.value` blocks of
//! [`channel_projectors`] BIT FOR BIT (the `Trio2` value component is exactly
//! the scalar chain: `mul`/`add`/`sub`/`div`/`scale` set `out.v` to
//! `a.v*b.v`, `a.v+b.v`, `a.v-b.v`, `a.v/b.v`, `v*s`, and `sqrt` sets it to
//! `v.sqrt()`), and at `T = Jet` it delivers the bond derivatives to fourth
//! order. The `Trio2` route stays in place as the order-1/2 gate reference
//! until retiring the legacy dual numbers retires it.
//!
//! The generic value path was `#[cfg(test)]` at the generic overlap value path because the projector VALUE
//! had no standalone production consumer: production read the `Trio2` triple
//! (value + gradient + Hessian) here, and the harmonic-transform form in
//! `diatomic.rs` elsewhere. **the Jet matrix builder promoted it** (design §1.3 (the generic overlap value path)'s
//! deferral ledger entry): [`crate::jet::builder`] builds `S̃` through this
//! function with `T = Jet`, so it is production code with a production
//! consumer and no `#[cfg(test)]` gate. The `Trio2` route stays as the
//! order-1/2 bit reference until retiring the legacy dual numbers retires it.

use crate::formula::forward2::Trio2;
use crate::jet::{LhsOps, Scalar};
use crate::matrix::Matrix;

/// One channel projector with its exact bond derivatives.
pub(crate) struct ProjectorBlock {
    pub(crate) value: Matrix,
    pub(crate) grad: [Matrix; 3],
    pub(crate) hess: [[Matrix; 3]; 3],
}

fn projector_from_trio(entries: &[Vec<Trio2>]) -> ProjectorBlock {
    let n = entries.len();
    let mut value = Matrix::zeros(n, n);
    let mut grad = [
        Matrix::zeros(n, n),
        Matrix::zeros(n, n),
        Matrix::zeros(n, n),
    ];
    let mut hess = std::array::from_fn(|_| std::array::from_fn(|_| Matrix::zeros(n, n)));
    for (i, row) in entries.iter().enumerate() {
        for (j, e) in row.iter().enumerate() {
            value[(i, j)] = e.v;
            for a in 0..3 {
                grad[a][(i, j)] = e.g[a];
                for b in 0..3 {
                    hess[a][b][(i, j)] = e.h[a][b];
                }
            }
        }
    }
    ProjectorBlock { value, grad, hess }
}

type Trio3x3 = [[Trio2; 3]; 3];

fn trio3_mul_const(a: &Trio3x3, m: &[[f64; 3]; 3]) -> Trio3x3 {
    std::array::from_fn(|i| {
        std::array::from_fn(|j| {
            let mut acc = Trio2::constant(0.0);
            for (k, row) in m.iter().enumerate() {
                acc = acc.add(a[i][k].scale(row[j]));
            }
            acc
        })
    })
}

fn trio3_mul(a: &Trio3x3, b: &Trio3x3) -> Trio3x3 {
    std::array::from_fn(|i| {
        std::array::from_fn(|j| {
            let mut acc = Trio2::constant(0.0);
            for k in 0..3 {
                acc = acc.add(a[i][k].mul(b[k][j]));
            }
            acc
        })
    })
}

/// The trace-orthonormal symmetric-traceless matrices of the real d harmonics
/// in the tblite spherical ordering `[dxy, dyz, dz2, dxz, dx2-y2]`
/// (`tr(M_i M_j) = delta_ij`).
fn d_basis_matrices() -> [[[f64; 3]; 3]; 5] {
    let s2 = 1.0 / 2.0_f64.sqrt();
    let s6 = 1.0 / 6.0_f64.sqrt();
    [
        // dxy
        [[0.0, s2, 0.0], [s2, 0.0, 0.0], [0.0, 0.0, 0.0]],
        // dyz
        [[0.0, 0.0, 0.0], [0.0, 0.0, s2], [0.0, s2, 0.0]],
        // dz2
        [[-s6, 0.0, 0.0], [0.0, -s6, 0.0], [0.0, 0.0, 2.0 * s6]],
        // dxz
        [[0.0, 0.0, s2], [0.0, 0.0, 0.0], [s2, 0.0, 0.0]],
        // dx2-y2
        [[s2, 0.0, 0.0], [0.0, -s2, 0.0], [0.0, 0.0, 0.0]],
    ]
}

/// Channel projectors `[sigma, pi, delta]` for the spherical `l`-block at the
/// given bond vector, with exact bond-gradient/-Hessian entries. `None` for
/// `l >= 3` (tblite leaves f/g untransformed AND unscaled -- no channel term).
/// Channels absent at a given `l` (delta on s/p, pi on s) are ZERO blocks.
pub(crate) fn channel_projectors(l: usize, bond: [f64; 3]) -> Option<[ProjectorBlock; 3]> {
    if l > 2 {
        return None;
    }
    let d: [Trio2; 3] = std::array::from_fn(|k| Trio2::variable(bond[k], k));
    let r = d[0]
        .mul(d[0])
        .add(d[1].mul(d[1]))
        .add(d[2].mul(d[2]))
        .sqrt();
    let u: [Trio2; 3] = std::array::from_fn(|k| d[k].div(r));

    match l {
        0 => {
            let one = vec![vec![Trio2::constant(1.0)]];
            let zero = vec![vec![Trio2::constant(0.0)]];
            Some([
                projector_from_trio(&one),
                projector_from_trio(&zero.clone()),
                projector_from_trio(&zero),
            ])
        }
        1 => {
            // tblite p ordering [py, pz, px] -> lab components [y, z, x].
            let map = [1usize, 2, 0];
            let mut sigma = vec![vec![Trio2::constant(0.0); 3]; 3];
            let mut pi = vec![vec![Trio2::constant(0.0); 3]; 3];
            for i in 0..3 {
                for j in 0..3 {
                    let s = u[map[i]].mul(u[map[j]]);
                    sigma[i][j] = s;
                    let delta = if i == j { 1.0 } else { 0.0 };
                    pi[i][j] = Trio2::constant(delta).sub(s);
                }
            }
            let zero = vec![vec![Trio2::constant(0.0); 3]; 3];
            Some([
                projector_from_trio(&sigma),
                projector_from_trio(&pi),
                projector_from_trio(&zero),
            ])
        }
        2 => {
            // sig = u u^T, pi3 = I - sig (3x3 Trio2 matrices).
            let sig: Trio3x3 = std::array::from_fn(|i| std::array::from_fn(|j| u[i].mul(u[j])));
            let pi3: Trio3x3 = std::array::from_fn(|i| {
                std::array::from_fn(|j| {
                    let delta = if i == j { 1.0 } else { 0.0 };
                    Trio2::constant(delta).sub(sig[i][j])
                })
            });
            let basis = d_basis_matrices();
            let mut pi_m = vec![vec![Trio2::constant(0.0); 5]; 5];
            let mut delta_m = vec![vec![Trio2::constant(0.0); 5]; 5];
            let mut sigma_m = vec![vec![Trio2::constant(0.0); 5]; 5];
            for (j, mj) in basis.iter().enumerate() {
                // P_pi(M_j) = sig M_j pi3 + pi3 M_j sig.
                let sig_mj = trio3_mul_const(&sig, mj); // sig * M_j
                let pi_mj = trio3_mul_const(&pi3, mj); // pi3 * M_j
                let p_pi = {
                    let a = trio3_mul(&sig_mj, &pi3);
                    let b = trio3_mul(&pi_mj, &sig);
                    let out: Trio3x3 =
                        std::array::from_fn(|i| std::array::from_fn(|k| a[i][k].add(b[i][k])));
                    out
                };
                // P_delta(M_j) = pi3 M_j pi3 - (1/2) pi3 tr(pi3 M_j).
                let p_delta = {
                    let a = trio3_mul(&pi_mj, &pi3);
                    let mut trace = Trio2::constant(0.0);
                    for k in 0..3 {
                        trace = trace.add(pi_mj[k][k]);
                    }
                    let out: Trio3x3 = std::array::from_fn(|i| {
                        std::array::from_fn(|k| a[i][k].sub(pi3[i][k].mul(trace).scale(0.5)))
                    });
                    out
                };
                for (i, mi) in basis.iter().enumerate() {
                    let mut acc_pi = Trio2::constant(0.0);
                    let mut acc_delta = Trio2::constant(0.0);
                    for (k, mi_row) in mi.iter().enumerate() {
                        for (lc, &m_entry) in mi_row.iter().enumerate() {
                            if m_entry == 0.0 {
                                continue;
                            }
                            acc_pi = acc_pi.add(p_pi[k][lc].scale(m_entry));
                            acc_delta = acc_delta.add(p_delta[k][lc].scale(m_entry));
                        }
                    }
                    pi_m[i][j] = acc_pi;
                    delta_m[i][j] = acc_delta;
                    let delta_ij = if i == j { 1.0 } else { 0.0 };
                    sigma_m[i][j] = Trio2::constant(delta_ij).sub(acc_pi).sub(acc_delta);
                }
            }
            Some([
                projector_from_trio(&sigma_m),
                projector_from_trio(&pi_m),
                projector_from_trio(&delta_m),
            ])
        }
        _ => unreachable!(),
    }
}

// ---------------------------------------------------------------------------
// the generic overlap value path: the same construction over a generic scalar (value path only)
// ---------------------------------------------------------------------------

/// The three channel projector blocks `[sigma, pi, delta]` as dense row-major
/// `(2l+1) x (2l+1)` matrices over `T`.
pub(crate) type ChannelProjectorValues<T> = [Vec<Vec<T>>; 3];

/// `3x3` matrix over `T`.
type Mat3<T> = [[T; 3]; 3];

/// `a * m` with `m` a constant `f64` matrix — the generic twin of
/// [`trio3_mul_const`] (same `acc = acc + a[i][k]*m[k][j]` accumulation order).
fn mat3_mul_const<T: Scalar>(a: &Mat3<T>, m: &[[f64; 3]; 3]) -> Mat3<T>
where
    f64: LhsOps<T>,
{
    std::array::from_fn(|i| {
        std::array::from_fn(|j| {
            let mut acc = T::from_f64(0.0);
            for (k, row) in m.iter().enumerate() {
                acc += a[i][k] * row[j];
            }
            acc
        })
    })
}

/// `a * b` — the generic twin of [`trio3_mul`].
fn mat3_mul<T: Scalar>(a: &Mat3<T>, b: &Mat3<T>) -> Mat3<T>
where
    f64: LhsOps<T>,
{
    std::array::from_fn(|i| {
        std::array::from_fn(|j| {
            let mut acc = T::from_f64(0.0);
            for k in 0..3 {
                acc += a[i][k] * b[k][j];
            }
            acc
        })
    })
}

/// A square `n x n` block of the constant `c`.
fn square_block<T: Scalar>(n: usize, c: f64) -> Vec<Vec<T>>
where
    f64: LhsOps<T>,
{
    vec![vec![T::from_f64(c); n]; n]
}

/// Channel projector VALUES `[sigma, pi, delta]` for the spherical `l`-block at
/// the given bond vector, generic over the scalar (design §1.3 (the generic overlap value path)). `None`
/// for `l >= 3`, exactly like [`channel_projectors`]; channels absent at a given
/// `l` (delta on s/p, pi on s) are ZERO blocks.
///
/// # Guard
/// `r = |bond|` is used as a divisor with no epsilon floor, matching the
/// `Trio2` route: `r = 0` is not a kink but a genuine singularity of the unit
/// vector `u = bond/r`, and every caller has already established `r > 0`
/// (`diatomic_frame_scaled_overlap_derivs` tests `len > 0.0`; a shell pair on
/// one center never reaches the diatomic scaling). There is therefore no
/// constant branch here and no FD margin to keep beyond `r` being bounded away
/// from zero — the generic overlap value path fixtures sit at `r >= 1.9` bohr with stencil reach
/// `<= 0.05`.
///
/// The AXIS-PARALLEL configuration (`bond_x = bond_y = 0`) is NOT special for
/// this function: the projector entries are polynomials in `u`, smooth through
/// the axis. It is special only for the production harmonic transform, whose
/// azimuth gauge is discontinuous there — which is precisely why the
/// axis-parallel branch of `diatomic_frame_scaled_overlap_derivs` switches to
/// this form.
pub(crate) fn channel_projectors_value<T: Scalar>(
    l: usize,
    bond: [T; 3],
) -> Option<ChannelProjectorValues<T>>
where
    f64: LhsOps<T>,
{
    if l > 2 {
        return None;
    }
    let d = bond;
    let r = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
    let u: [T; 3] = std::array::from_fn(|k| d[k] / r);

    match l {
        0 => Some([
            square_block(1, 1.0),
            square_block(1, 0.0),
            square_block(1, 0.0),
        ]),
        1 => {
            // tblite p ordering [py, pz, px] -> lab components [y, z, x].
            let map = [1usize, 2, 0];
            let mut sigma = square_block::<T>(3, 0.0);
            let mut pi = square_block::<T>(3, 0.0);
            for i in 0..3 {
                for j in 0..3 {
                    let s = u[map[i]] * u[map[j]];
                    sigma[i][j] = s;
                    let delta = if i == j { 1.0 } else { 0.0 };
                    pi[i][j] = T::from_f64(delta) - s;
                }
            }
            Some([sigma, pi, square_block(3, 0.0)])
        }
        2 => {
            // sig = u u^T, pi3 = I - sig (3x3 matrices over T).
            let sig: Mat3<T> = std::array::from_fn(|i| std::array::from_fn(|j| u[i] * u[j]));
            let pi3: Mat3<T> = std::array::from_fn(|i| {
                std::array::from_fn(|j| {
                    let delta = if i == j { 1.0 } else { 0.0 };
                    T::from_f64(delta) - sig[i][j]
                })
            });
            let basis = d_basis_matrices();
            let mut pi_m = square_block::<T>(5, 0.0);
            let mut delta_m = square_block::<T>(5, 0.0);
            let mut sigma_m = square_block::<T>(5, 0.0);
            for (j, mj) in basis.iter().enumerate() {
                // P_pi(M_j) = sig M_j pi3 + pi3 M_j sig.
                let sig_mj = mat3_mul_const(&sig, mj); // sig * M_j
                let pi_mj = mat3_mul_const(&pi3, mj); // pi3 * M_j
                let p_pi = {
                    let a = mat3_mul(&sig_mj, &pi3);
                    let b = mat3_mul(&pi_mj, &sig);
                    let out: Mat3<T> =
                        std::array::from_fn(|i| std::array::from_fn(|k| a[i][k] + b[i][k]));
                    out
                };
                // P_delta(M_j) = pi3 M_j pi3 - (1/2) pi3 tr(pi3 M_j).
                let p_delta = {
                    let a = mat3_mul(&pi_mj, &pi3);
                    let mut trace = T::from_f64(0.0);
                    for k in 0..3 {
                        trace += pi_mj[k][k];
                    }
                    let out: Mat3<T> = std::array::from_fn(|i| {
                        std::array::from_fn(|k| a[i][k] - pi3[i][k] * trace * 0.5)
                    });
                    out
                };
                for (i, mi) in basis.iter().enumerate() {
                    let mut acc_pi = T::from_f64(0.0);
                    let mut acc_delta = T::from_f64(0.0);
                    for (k, mi_row) in mi.iter().enumerate() {
                        for (lc, &m_entry) in mi_row.iter().enumerate() {
                            // `m_entry` is a CONSTANT of the d-harmonic basis
                            // table, never a `T`: skipping its zeros drops no
                            // derivative information.
                            if m_entry == 0.0 {
                                continue;
                            }
                            acc_pi += p_pi[k][lc] * m_entry;
                            acc_delta += p_delta[k][lc] * m_entry;
                        }
                    }
                    pi_m[i][j] = acc_pi;
                    delta_m[i][j] = acc_delta;
                    let delta_ij = if i == j { 1.0 } else { 0.0 };
                    sigma_m[i][j] = T::from_f64(delta_ij) - acc_pi - acc_delta;
                }
            }
            Some([sigma_m, pi_m, delta_m])
        }
        _ => unreachable!(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn channel_projectors_have_chart_free_derivatives_at_an_axis() {
        use crate::jet::Jet;
        type J = Jet<3, 2, 10>;
        let spherical_d = |matrix: [[f64; 3]; 3]| {
            let two = 2.0_f64.sqrt();
            [
                two * matrix[0][1],
                two * matrix[1][2],
                (2.0 * matrix[2][2] - matrix[0][0] - matrix[1][1]) / 6.0_f64.sqrt(),
                two * matrix[0][2],
                (matrix[0][0] - matrix[1][1]) / two,
            ]
        };
        let independent = |l: usize, bond: [f64; 3]| {
            let norm = bond[0].hypot(bond[1]).hypot(bond[2]);
            let u = bond.map(|entry| entry / norm);
            let (sigma, pi) = if l == 1 {
                let p = [u[1], u[2], u[0]];
                let sigma =
                    Matrix::from_vec(3, 3, (0..3).flat_map(|i| p.map(|v| p[i] * v)).collect())
                        .unwrap();
                let pi = Matrix::identity(3).sub(&sigma).unwrap();
                (sigma, pi)
            } else {
                let normalization = 1.5_f64.sqrt();
                let sigma_vector = spherical_d(std::array::from_fn(|i| {
                    std::array::from_fn(|j| normalization * (u[i] * u[j] - f64::from(i == j) / 3.0))
                }));
                let sigma = Matrix::from_vec(
                    5,
                    5,
                    (0..5)
                        .flat_map(|i| sigma_vector.map(|v| sigma_vector[i] * v))
                        .collect(),
                )
                .unwrap();
                let mut pi = Matrix::zeros(5, 5);
                // Resolve the transverse plane using three projected laboratory
                // basis vectors. Their frame operator on the plane is identity.
                for axis in 0..3 {
                    let v: [f64; 3] =
                        std::array::from_fn(|i| f64::from(i == axis) - u[i] * u[axis]);
                    let tensor = spherical_d(std::array::from_fn(|i| {
                        std::array::from_fn(|j| (u[i] * v[j] + v[i] * u[j]) / 2.0_f64.sqrt())
                    }));
                    for i in 0..5 {
                        for j in 0..5 {
                            pi[(i, j)] += tensor[i] * tensor[j];
                        }
                    }
                }
                (sigma, pi)
            };
            let mut delta = Matrix::identity(sigma.nrows());
            delta.add_scaled_assign(&sigma, -1.0).unwrap();
            delta.add_scaled_assign(&pi, -1.0).unwrap();
            [sigma, pi, delta]
        };
        let mut errors = [0.0_f64; 4];
        for l in [1, 2] {
            let n = 2 * l + 1;
            for delta in [
                0.0,
                2.0_f64.powi(-12),
                -2.0_f64.powi(-12),
                2.0_f64.powi(-26),
                -2.0_f64.powi(-26),
            ] {
                let bond = [1.0, delta, 0.0];
                let base = channel_projectors(l, bond).unwrap();
                for factor in [2.0_f64.powi(-6), 1.0, 2.0_f64.powi(6)] {
                    let bond = bond.map(|coordinate| coordinate * factor);
                    let actual = channel_projectors(l, bond).unwrap();
                    let jet = channel_projectors_value(
                        l,
                        std::array::from_fn(|axis| J::variable(bond[axis], axis)),
                    )
                    .unwrap();
                    let reference = independent(l, bond);
                    for c in 0..3 {
                        let p = &actual[c];
                        let rank = if c == 0 {
                            1.0
                        } else if c == 2 && l == 1 {
                            0.0
                        } else {
                            2.0
                        };
                        let trace = (0..n).map(|i| p.value[(i, i)]).sum::<f64>();
                        errors[0] = errors[0]
                            .max((trace - rank).abs())
                            .max(p.value.sub(&reference[c]).unwrap().max_abs());
                        for other in 0..3 {
                            let product = p.value.mul(&actual[other].value).unwrap();
                            let expected = p.value.scaled(f64::from(c == other));
                            errors[0] = errors[0].max(product.sub(&expected).unwrap().max_abs());
                        }
                        for a in 0..3 {
                            let grad = &p.grad[a];
                            let mut identity = p.value.mul(grad).unwrap();
                            identity
                                .add_scaled_assign(&grad.mul(&p.value).unwrap(), 1.0)
                                .unwrap();
                            identity.add_scaled_assign(grad, -1.0).unwrap();
                            errors[1] = errors[1]
                                .max(identity.max_abs() * factor)
                                .max(grad.scaled(factor).sub(&base[c].grad[a]).unwrap().max_abs());
                        }
                    }
                    for i in 0..n {
                        for j in 0..n {
                            errors[0] = errors[0].max(
                                (actual.iter().map(|p| p.value[(i, j)]).sum::<f64>()
                                    - f64::from(i == j))
                                .abs(),
                            );
                            for a in 0..3 {
                                errors[1] = errors[1].max(
                                    actual.iter().map(|p| p.grad[a][(i, j)]).sum::<f64>().abs()
                                        * factor,
                                );
                                for b in 0..3 {
                                    errors[2] = errors[2].max(
                                        actual
                                            .iter()
                                            .map(|p| p.hess[a][b][(i, j)])
                                            .sum::<f64>()
                                            .abs()
                                            * factor
                                            * factor,
                                    );
                                }
                            }
                            for c in 0..3 {
                                let p = &actual[c];
                                let h = jet[c][i][j].hessian();
                                let g = jet[c][i][j].gradient();
                                let radial =
                                    (0..3).map(|a| bond[a] * p.grad[a][(i, j)]).sum::<f64>();
                                errors[1] = errors[1].max(radial.abs());
                                for a in 0..3 {
                                    let euler =
                                        (0..3).map(|b| bond[b] * p.hess[a][b][(i, j)]).sum::<f64>()
                                            + p.grad[a][(i, j)];
                                    errors[2] = errors[2].max(euler.abs() * factor);
                                    errors[3] =
                                        errors[3].max((g[a] - p.grad[a][(i, j)]).abs() * factor);
                                    for b in 0..3 {
                                        errors[2] = errors[2].max(
                                            (p.hess[a][b][(i, j)] * factor * factor
                                                - base[c].hess[a][b][(i, j)])
                                                .abs(),
                                        );
                                        errors[3] = errors[3].max(
                                            (h[a][b] - p.hess[a][b][(i, j)]).abs()
                                                * factor
                                                * factor,
                                        );
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        assert!(errors[0] < 1e-12 && errors[1..].iter().all(|&v| v < 1e-10));
        eprintln!("Projector value, gradient, Hessian and Jet errors {errors:?}");
    }
}
