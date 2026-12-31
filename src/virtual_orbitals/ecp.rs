// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Scalar semilocal q-vSZP effective cores. The retained upstream data and
//! radial powers are documented in data/ionic_core/README.md. For the local
//! and angular-projector integral decomposition see McMurchie and Davidson,
//! JCP 44, 289 (1981), <https://doi.org/10.1016/0021-9991(81)90053-X>.
//! Angular Gaussian moments are evaluated analytically by differentiating
//! 4 pi sinh(|k|)/|k|. Only the multicentre radial integral needs quadrature.

use super::{
    gaussians::{Term, functions},
    invalid,
};
use crate::{Result, formula::CoulombShell, matrix::Matrix};
use std::{f64::consts::PI, sync::LazyLock};

#[derive(Clone, Copy)]
struct Radial {
    power: usize,
    coefficient: f64,
    exponent: f64,
}

#[derive(Default)]
pub(super) struct Potential {
    pub ncore: usize,
    local: Vec<Radial>,
    difference: Vec<Vec<Radial>>,
}

static TABLE: LazyLock<Vec<Potential>> = LazyLock::new(|| {
    let mut table: Vec<_> = (0..104).map(|_| Potential::default()).collect();
    for block in include_str!("../../data/ionic_core/qvszp/ecpq").split('*') {
        let mut lines = block.trim().lines();
        let Some(z) = lines.next() else { continue };
        let z: usize = z.trim().parse().expect("pinned q-vSZP element");
        let meta: Vec<_> = lines.next().unwrap().split_whitespace().collect();
        let ncore = meta[2].parse().unwrap();
        let lmax: usize = meta[5].parse().unwrap();
        let mut p = Potential {
            ncore,
            local: Vec::new(),
            difference: vec![vec![]; lmax],
        };
        let mut channel = None;
        for line in lines {
            let v: Vec<_> = line.split_whitespace().collect();
            if v.len() == 1 {
                channel = v[0].split_once('-').map(|(l, _)| "spdfgh".find(l).unwrap());
            } else {
                let coefficient = v[0].parse().unwrap();
                if coefficient == 0.0 {
                    continue;
                }
                let term = Radial {
                    coefficient,
                    power: v[1].parse().unwrap(),
                    exponent: v[2].parse().unwrap(),
                };
                if let Some(l) = channel {
                    p.difference[l].push(term);
                } else {
                    p.local.push(term);
                }
            }
        }
        table[z] = p;
    }
    table
});

pub(super) fn potential(z: u8) -> Result<&'static Potential> {
    TABLE
        .get(usize::from(z))
        .filter(|p| p.ncore > 0)
        .ok_or_else(|| invalid(format!("no q-vSZP ECP for Z={z}")))
}

pub(super) fn semicore(z: u8) -> Vec<CoulombShell> {
    static SHELLS: LazyLock<Vec<Vec<CoulombShell>>> = LazyLock::new(|| {
        let mut result = vec![Vec::new(); 104];
        for line in include_str!("../../data/ionic_core/semicore.tsv")
            .lines()
            .filter(|s| !s.starts_with('#'))
        {
            let cols: Vec<_> = line.split_whitespace().collect();
            let z: usize = cols[0].parse().unwrap();
            let (exponents, coefficients) = cols[4..]
                .chunks_exact(2)
                .map(|c| (c[0].parse::<f64>().unwrap(), c[1].parse::<f64>().unwrap()))
                .unzip();
            result[z].push(CoulombShell {
                center: [0.; 3],
                angular_momentum: cols[1].parse().unwrap(),
                ao_offset: 0,
                exponents,
                coefficients,
            });
        }
        result
    });
    SHELLS[usize::from(z)].clone()
}

// Gamma(n/2) for positive integer n. Unit-sphere normalization matches the
// contracted solid harmonics in the molecular integral provider.
pub(super) fn half_gamma(n: usize) -> f64 {
    if n == 1 {
        PI.sqrt()
    } else if n == 2 {
        1.
    } else {
        (n - 2) as f64 * 0.5 * half_gamma(n - 2)
    }
}

fn atomic_matrix(p: &Potential, shells: &[CoulombShell]) -> Matrix {
    let n = shells.iter().map(|s| 2 * s.angular_momentum + 1).sum();
    let mut out = Matrix::zeros(n, n);
    for (i, a) in shells.iter().enumerate() {
        let l = a.angular_momentum;
        for b in &shells[..=i] {
            if b.angular_momentum != l {
                continue;
            }
            let mut v = 0.;
            for (&alpha, &ca) in a.exponents.iter().zip(&a.coefficients) {
                for (&beta, &cb) in b.exponents.iter().zip(&b.coefficients) {
                    let pref = ca * cb * (2.0 * (alpha * beta).sqrt()).powf(l as f64 + 1.5)
                        / half_gamma(2 * l + 3);
                    for t in p
                        .local
                        .iter()
                        .chain(p.difference.get(l).into_iter().flatten())
                    {
                        let k = 2 * l + t.power + 1;
                        v += pref * t.coefficient * half_gamma(k)
                            / (alpha + beta + t.exponent).powf(k as f64 * 0.5);
                    }
                }
            }
            for m in 0..2 * l + 1 {
                out[(a.ao_offset + m, b.ao_offset + m)] = v;
                out[(b.ao_offset + m, a.ao_offset + m)] = v;
            }
        }
    }
    out
}

pub(super) type Mono = ([usize; 3], f64);

fn factorial(n: usize) -> f64 {
    (1..=n).map(|v| v as f64).product()
}

/// e^-x i_l(x) / x^l. At small x the positive series has a finite limit.
/// At large x upward spherical-Bessel recurrence avoids exponent overflow.
fn scaled_bessel(x: f64, n: usize) -> [f64; SPHERE_MOMENTS] {
    let mut f = [0.; SPHERE_MOMENTS];
    if x < 32. {
        let mut leading = 1.;
        for (l, slot) in f[..=n].iter_mut().enumerate() {
            if l > 0 {
                leading /= (2 * l + 1) as f64;
            }
            let mut term = leading;
            let mut sum = term;
            for k in 1..128 {
                term *= x * x / ((2 * k) * (2 * l + 2 * k + 1)) as f64;
                sum += term;
                if term <= f64::EPSILON * sum {
                    break;
                }
            }
            *slot = (-x).exp() * sum;
        }
    } else {
        let e = (-2. * x).exp();
        let mut prev = (1. - e) / (2. * x);
        let mut cur = ((1. + e) * 0.5 - prev) / x;
        f[0] = prev;
        let mut factor = x.recip();
        for (l, slot) in f[1..=n].iter_mut().enumerate() {
            *slot = cur * factor;
            (prev, cur) = (cur, prev - (2 * l + 3) as f64 / x * cur);
            factor /= x;
        }
    }
    f
}

fn norm(d: [f64; 3]) -> f64 {
    d.iter().map(|x| x * x).sum::<f64>().sqrt()
}
fn diff(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    std::array::from_fn(|d| a[d] - b[d])
}

// A Cartesian AO term can carry two extra powers after nuclear
// differentiation. The radial kernel can pair two such terms.
const SPHERE_MOMENTS: usize = 2 * (crate::formula::MAX_SHELL_ANGULAR_MOMENTUM + 2) + 1;

struct Sphere {
    k: [f64; 3],
    bessel: [f64; SPHERE_MOMENTS],
}
impl Sphere {
    fn new(k: [f64; 3], n: usize) -> Self {
        Self {
            k,
            bessel: scaled_bessel(norm(k), n),
        }
    }
    fn moment(&self, p: [usize; 3]) -> f64 {
        let degree: usize = p.iter().sum();
        let mut sum = 0.;
        for i in 0..=p[0] / 2 {
            for j in 0..=p[1] / 2 {
                for k in 0..=p[2] / 2 {
                    let mut v = self.bessel[degree - i - j - k] / 2.0f64.powi((i + j + k) as i32);
                    for (d, h) in [i, j, k].into_iter().enumerate() {
                        let remain = p[d] - 2 * h;
                        v *= factorial(p[d]) * self.k[d].powi(remain as i32)
                            / (factorial(h) * factorial(remain));
                    }
                    sum += v;
                }
            }
        }
        4. * PI * sum
    }
}

fn shift(p: [usize; 3], d: [f64; 3], r: f64) -> Vec<Mono> {
    let mut out = Vec::new();
    for i in 0..=p[0] {
        for j in 0..=p[1] {
            for k in 0..=p[2] {
                let q = [i, j, k];
                let w: f64 = (0..3)
                    .map(|v| {
                        factorial(p[v]) / (factorial(q[v]) * factorial(p[v] - q[v]))
                            * r.powi(q[v] as i32)
                            * (-d[v]).powi((p[v] - q[v]) as i32)
                    })
                    .product();
                if w != 0. {
                    out.push((q, w));
                }
            }
        }
    }
    out
}

fn angular(s: &Sphere, a: &[Mono], b: &[Mono]) -> f64 {
    a.iter()
        .map(|(i, x)| {
            b.iter()
                .map(|(j, y)| x * y * s.moment(std::array::from_fn(|d| i[d] + j[d])))
                .sum::<f64>()
        })
        .sum()
}

pub(super) fn harmonics(l: usize) -> Result<Vec<Vec<Mono>>> {
    let shell = CoulombShell {
        angular_momentum: l,
        center: [0.; 3],
        ao_offset: 0,
        exponents: vec![1.],
        coefficients: vec![1.],
    };
    let scale = (half_gamma(2 * l + 3) / (2. * 2.0_f64.powf(l as f64 + 1.5))).sqrt();
    Ok(functions(&[shell])?
        .iter()
        .map(|ao| ao.iter().map(|t| (t.angular, t.weight * scale)).collect())
        .collect())
}

fn radial_value(v: &[Radial], r: f64) -> f64 {
    // The Jacobian r^2 is included. No singular power is evaluated at r=0.
    v.iter()
        .map(|t| t.coefficient * r.powi(t.power as i32) * (-t.exponent * r * r).exp())
        .sum()
}

fn shell_integrand(
    p: &Potential,
    center: [f64; 3],
    aos: &[Vec<Term>],
    y: &[Vec<Vec<Mono>>],
    r: f64,
) -> Matrix {
    let n = aos.len();
    let mut out = Matrix::zeros(n, n);
    for (l, channels) in y.iter().enumerate() {
        let u = radial_value(&p.difference[l], r);
        if u == 0. {
            continue;
        }
        let mut proj = Matrix::zeros(n, channels.len());
        for (i, ao) in aos.iter().enumerate() {
            for t in ao {
                let d = diff(t.center, center);
                let scale = t.weight * (-t.exponent * (r - norm(d)).powi(2)).exp();
                if scale == 0. {
                    continue;
                }
                let sphere = Sphere::new(
                    d.map(|x| 2. * t.exponent * r * x),
                    l + t.angular.iter().sum::<usize>(),
                );
                let poly = shift(t.angular, d, r);
                for (m, harm) in channels.iter().enumerate() {
                    proj[(i, m)] += scale * angular(&sphere, &poly, harm);
                }
            }
        }
        for i in 0..n {
            for j in 0..=i {
                out[(i, j)] += u
                    * (0..channels.len())
                        .map(|m| proj[(i, m)] * proj[(j, m)])
                        .sum::<f64>();
            }
        }
    }
    let local = radial_value(&p.local, r);
    if local != 0. {
        for (i, bra) in aos.iter().enumerate() {
            for (j, ket) in aos[..=i].iter().enumerate() {
                let mut sum = 0.;
                for a in bra {
                    for b in ket {
                        let da = diff(a.center, center);
                        let db = diff(b.center, center);
                        let width = a.exponent + b.exponent;
                        let dp = std::array::from_fn(|d| {
                            (a.exponent * da[d] + b.exponent * db[d]) / width
                        });
                        let scale = (-width * (r - norm(dp)).powi(2)
                            - a.exponent * b.exponent / width * norm(diff(da, db)).powi(2))
                        .exp();
                        if scale == 0. {
                            continue;
                        }
                        let s = Sphere::new(
                            dp.map(|x| 2. * width * r * x),
                            a.angular.iter().chain(&b.angular).sum(),
                        );
                        sum += a.weight
                            * b.weight
                            * scale
                            * angular(&s, &shift(a.angular, da, r), &shift(b.angular, db, r));
                    }
                }
                out[(i, j)] += local * sum;
            }
        }
    }
    out
}

pub(super) fn matrix(p: &Potential, center: [f64; 3], shells: &[CoulombShell]) -> Result<Matrix> {
    if shells.iter().all(|s| s.center == center) {
        return Ok(atomic_matrix(p, shells));
    }
    let aos = functions(shells)?;
    matrix_from_terms(p, center, shells, &aos)
}

/// Radial quadrature for raw Gaussian orbital expansions, including angular
/// shifts for analytic nuclear derivatives. `shells` supplies the unchanged
/// primitive centres and widths that set the quadrature breakpoints.
pub(super) fn matrix_from_terms(
    p: &Potential,
    center: [f64; 3],
    shells: &[CoulombShell],
    aos: &[Vec<Term>],
) -> Result<Matrix> {
    let y: Vec<_> = (0..p.difference.len())
        .map(harmonics)
        .collect::<Result<_>>()?;
    let terms: Vec<_> = p
        .local
        .iter()
        .chain(p.difference.iter().flatten())
        .collect();
    let outer = terms
        .iter()
        .map(|t| ((64. + t.coefficient.abs().max(1.).ln()) / t.exponent).sqrt())
        .fold(0., f64::max);
    let mut breaks = vec![0., outer];
    for t in terms {
        breaks.push(1. / t.exponent.sqrt());
    }
    for s in shells {
        let c = norm(diff(s.center, center));
        breaks.push(c);
        for width in &s.exponents {
            let delta = 1. / width.sqrt();
            breaks.extend([c - delta, c + delta]);
        }
    }
    breaks.retain(|x| *x >= 0. && *x <= outer);
    breaks.sort_by(f64::total_cmp);
    breaks.dedup_by(|a, b| (*a - *b).abs() < 1e-10 * outer);
    let mut previous: Option<Matrix> = None;
    for order in [4, 8, 16, 32, 64] {
        let (x, w) = crate::magnetic::quadrature::gauss_legendre(order);
        let mut sum = Matrix::zeros(aos.len(), aos.len());
        for ends in breaks.windows(2) {
            let mid = (ends[0] + ends[1]) * 0.5;
            let half = (ends[1] - ends[0]) * 0.5;
            for (&x, &w) in x.iter().zip(&w) {
                sum.add_scaled_assign(
                    &shell_integrand(p, center, aos, &y, mid + half * x),
                    w * half,
                )?;
            }
        }
        if let Some(mut old) = previous {
            old.add_scaled_assign(&sum, -1.)?;
            if old.max_abs() < 1e-10 && sum.data().iter().all(|v| v.is_finite()) {
                for i in 0..sum.nrows() {
                    for j in 0..i {
                        sum[(j, i)] = sum[(i, j)];
                    }
                }
                return Ok(sum);
            }
        }
        previous = Some(sum);
    }
    Err(invalid(
        "semilocal ECP radial integral did not converge to 1e-10 hartree",
    ))
}

// ---------------------------------------------------------------------------
// Semilocal spin–orbit potentials at displaced centres.
//
// The two-component operator of a semilocal spin–orbit ECP is
//   H_SO = Σ_l U_l(r_C) P_l(C) (ℓ_C · s) P_l(C),
// with U_l(r) = Σ_t c_t r^(n_t − 2) exp(−ζ_t r²) as tabulated in
// data/ionic_core/spin_orbit.tsv (the same r-power convention as the scalar
// table) and ℓ = −i r × ∇ about the potential centre C. Writing ℓ_k = −i Λ_k
// with real antisymmetric rotation generators Λ_k in the real solid-harmonic
// basis gives
//   ⟨χ_μ|U_l P_l ℓ_k P_l|χ_ν⟩ = −i B^k_μν,
//   B^k_μν = ∫ r² U_l(r) Σ_mm' A_μm(r) (Λ_k)_mm' A_νm'(r) dr,
// where A_μm(r) is the angular projection of χ_μ on the normalized harmonic
// m at radius r. B^k is real antisymmetric. The angular projections reuse the
// analytic sphere moments of the scalar projector above; only the radial
// integral needs quadrature.

/// Spin–orbit radial terms by angular momentum for Fr, Ra and Lr, the only
/// elements whose two-component potential accompanies the scalar core here.
fn spin_orbit_channels(z: u8) -> Vec<Vec<Radial>> {
    let mut channels: Vec<Vec<Radial>> = Vec::new();
    for line in include_str!("../../data/ionic_core/spin_orbit.tsv")
        .lines()
        .filter(|s| !s.starts_with('#') && !s.trim().is_empty())
    {
        let c: Vec<_> = line.split_ascii_whitespace().collect();
        let atomic_number: u8 = c[0].parse().expect("pinned spin-orbit element");
        if atomic_number != z {
            continue;
        }
        let l: usize = c[1].parse().expect("pinned spin-orbit channel");
        if channels.len() <= l {
            channels.resize(l + 1, Vec::new());
        }
        channels[l].push(Radial {
            power: c[2].parse().expect("pinned spin-orbit power"),
            exponent: c[3].parse().expect("pinned spin-orbit exponent"),
            coefficient: c[4].parse().expect("pinned spin-orbit coefficient"),
        });
    }
    channels
}

pub(super) fn has_spin_orbit(z: u8) -> bool {
    spin_orbit_channels(z).iter().any(|c| !c.is_empty())
}

fn apply_generator(axis: usize, poly: &[Mono]) -> Vec<Mono> {
    // Λ_x = y∂z − z∂y, Λ_y = z∂x − x∂z, Λ_z = x∂y − y∂x.
    let (a, b) = match axis {
        0 => (1, 2),
        1 => (2, 0),
        _ => (0, 1),
    };
    let mut out = Vec::new();
    for &(p, w) in poly {
        // a-coordinate times ∂_b.
        if p[b] > 0 {
            let mut q = p;
            q[a] += 1;
            q[b] -= 1;
            out.push((q, w * p[b] as f64));
        }
        // minus b-coordinate times ∂_a.
        if p[a] > 0 {
            let mut q = p;
            q[b] += 1;
            q[a] -= 1;
            out.push((q, -w * p[a] as f64));
        }
    }
    out
}

/// Real antisymmetric Λ_k in the normalized real harmonics of `harmonics(l)`,
/// together with the largest deviation of their sphere Gram matrix from I.
pub(super) fn rotation_generators(l: usize) -> Result<([Matrix; 3], f64)> {
    let y = harmonics(l)?;
    let n = y.len();
    let sphere = Sphere::new([0.; 3], 2 * l + 2);
    let mut gram_error = 0f64;
    for (m, a) in y.iter().enumerate() {
        for (k, b) in y.iter().enumerate() {
            let target = f64::from(m == k);
            gram_error = gram_error.max((angular(&sphere, a, b) - target).abs());
        }
    }
    let mut out: [Matrix; 3] = std::array::from_fn(|_| Matrix::zeros(n, n));
    for (axis, generator) in out.iter_mut().enumerate() {
        for (k, b) in y.iter().enumerate() {
            let rotated = apply_generator(axis, b);
            for (m, a) in y.iter().enumerate() {
                generator[(m, k)] = angular(&sphere, a, &rotated);
            }
        }
        // Remove roundoff from the exactly antisymmetric representation.
        for m in 0..n {
            for k in 0..m {
                let v = 0.5 * (generator[(m, k)] - generator[(k, m)]);
                generator[(m, k)] = v;
                generator[(k, m)] = -v;
            }
            generator[(m, m)] = 0.0;
        }
    }
    Ok((out, gram_error))
}

fn spin_orbit_integrand(
    channels: &[Vec<Radial>],
    generators: &[[Matrix; 3]],
    center: [f64; 3],
    aos: &[Vec<Term>],
    y: &[Vec<Vec<Mono>>],
    r: f64,
) -> [Matrix; 3] {
    let n = aos.len();
    let mut out: [Matrix; 3] = std::array::from_fn(|_| Matrix::zeros(n, n));
    for (l, terms) in channels.iter().enumerate() {
        if l == 0 || terms.is_empty() {
            continue;
        }
        let u = radial_value(terms, r);
        if u == 0. {
            continue;
        }
        let channels_l = &y[l];
        let mut proj = Matrix::zeros(n, channels_l.len());
        for (i, ao) in aos.iter().enumerate() {
            for t in ao {
                let d = diff(t.center, center);
                let scale = t.weight * (-t.exponent * (r - norm(d)).powi(2)).exp();
                if scale == 0. {
                    continue;
                }
                let sphere = Sphere::new(
                    d.map(|x| 2. * t.exponent * r * x),
                    l + t.angular.iter().sum::<usize>(),
                );
                let poly = shift(t.angular, d, r);
                for (m, harm) in channels_l.iter().enumerate() {
                    proj[(i, m)] += scale * angular(&sphere, &poly, harm);
                }
            }
        }
        for (k, generator) in generators[l].iter().enumerate() {
            // proj Λ projᵀ, accumulated as an exact antisymmetric matrix.
            let mut left = Matrix::zeros(n, channels_l.len());
            for i in 0..n {
                for m in 0..channels_l.len() {
                    left[(i, m)] = (0..channels_l.len())
                        .map(|q| proj[(i, q)] * generator[(q, m)])
                        .sum::<f64>();
                }
            }
            for i in 0..n {
                for j in 0..i {
                    let v = u
                        * (0..channels_l.len())
                            .map(|m| left[(i, m)] * proj[(j, m)])
                            .sum::<f64>();
                    out[k][(i, j)] += v;
                }
            }
        }
    }
    out
}

/// Real antisymmetric B^k (k = x, y, z) of a semilocal spin–orbit potential
/// at `center`, for the AO list of `shells`. The physical two-component
/// operator is −(i/2) Σ_k B^k ⊗ σ_k. Radial Gauss–Legendre quadrature is
/// refined until every entry agrees within 1e-10 hartree, as for the scalar
/// projector.
pub(super) fn spin_orbit_matrices(
    z: u8,
    center: [f64; 3],
    shells: &[CoulombShell],
) -> Result<[Matrix; 3]> {
    let aos = functions(shells)?;
    let n = aos.len();
    let channels = spin_orbit_channels(z);
    if channels.iter().all(|c| c.is_empty()) {
        return Ok(std::array::from_fn(|_| Matrix::zeros(n, n)));
    }
    let y: Vec<_> = (0..channels.len())
        .map(harmonics)
        .collect::<Result<_>>()?;
    let generators: Vec<[Matrix; 3]> = (0..channels.len())
        .map(|l| rotation_generators(l).map(|(g, _)| g))
        .collect::<Result<_>>()?;
    let terms: Vec<_> = channels.iter().flatten().collect();
    let outer = terms
        .iter()
        .map(|t| ((64. + t.coefficient.abs().max(1.).ln()) / t.exponent).sqrt())
        .fold(0., f64::max);
    let mut breaks = vec![0., outer];
    for t in &terms {
        breaks.push(1. / t.exponent.sqrt());
    }
    for s in shells {
        let c = norm(diff(s.center, center));
        breaks.push(c);
        for width in &s.exponents {
            let delta = 1. / width.sqrt();
            breaks.extend([c - delta, c + delta]);
        }
    }
    breaks.retain(|x| *x >= 0. && *x <= outer);
    breaks.sort_by(f64::total_cmp);
    breaks.dedup_by(|a, b| (*a - *b).abs() < 1e-10 * outer);
    let mut previous: Option<[Matrix; 3]> = None;
    for order in [4, 8, 16, 32, 64] {
        let (x, w) = crate::magnetic::quadrature::gauss_legendre(order);
        let mut sum: [Matrix; 3] = std::array::from_fn(|_| Matrix::zeros(n, n));
        for ends in breaks.windows(2) {
            let mid = (ends[0] + ends[1]) * 0.5;
            let half = (ends[1] - ends[0]) * 0.5;
            for (&x, &w) in x.iter().zip(&w) {
                let part =
                    spin_orbit_integrand(&channels, &generators, center, &aos, &y, mid + half * x);
                for k in 0..3 {
                    sum[k].add_scaled_assign(&part[k], w * half)?;
                }
            }
        }
        if let Some(old) = previous {
            let mut change = 0f64;
            for k in 0..3 {
                let mut d = old[k].clone();
                d.add_scaled_assign(&sum[k], -1.)?;
                change = change.max(d.max_abs());
            }
            if change < 1e-10 && sum.iter().all(|m| m.data().iter().all(|v| v.is_finite())) {
                for m in &mut sum {
                    for i in 0..n {
                        for j in 0..i {
                            m[(j, i)] = -m[(i, j)];
                        }
                    }
                }
                return Ok(sum);
            }
        }
        previous = Some(sum);
    }
    Err(invalid(
        "semilocal spin–orbit radial integral did not converge to 1e-10 hartree",
    ))
}
