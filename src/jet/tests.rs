// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! The Jet foundation/the Jet cross engine gates for the Jet engine (design §1.6(a) and the Jet foundation/the Jet cross engine list).
//!
//! Every comparison is `assert!(err <= tol)` so a NaN fails; each message
//! states the tolerance and its scale. Closed forms in this file are written
//! independently of the production derivative tables (different algebraic
//! form wherever one exists). Each test prints `WORST[<name>] = <err>` for
//! the stage report.

use super::dual::{Dual4, Nested};
use super::tables::{self, ncoef};
use super::{
    Jet, Jet1x4, Jet2x4, Jet3x2, Jet3x4, Jet4x4, Jet5x4, Jet6x4, LhsOps, Normalization,
    RichardsonError, Scalar, richardson_arbitrated,
};
use crate::formula::special;

// ------------------------------------------------------------ helpers

/// xorshift64* — deterministic, dependency-free.
struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Rng(seed | 1)
    }
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    fn unit(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }
    fn uniform(&mut self, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * self.unit()
    }
}

/// Independent binomial coefficient (Pascal recursion).
fn binomial(n: usize, k: usize) -> usize {
    if k == 0 || k == n {
        1
    } else {
        binomial(n - 1, k - 1) + binomial(n - 1, k)
    }
}

/// Generalized binomial coefficient `binom(p, k) = Π_{j<k} (p − j)/(j + 1)`.
fn gen_binomial(p: f64, k: usize) -> f64 {
    let mut b = 1.0;
    for j in 0..k {
        b *= (p - j as f64) / (j as f64 + 1.0);
    }
    b
}

fn factorial(k: usize) -> f64 {
    (1..=k).fold(1.0, |acc, j| acc * j as f64)
}

/// `(−1)^k`.
fn sign(k: usize) -> f64 {
    if k.is_multiple_of(2) { 1.0 } else { -1.0 }
}

fn inf_norm<const D: usize, const ORDER: usize, const N: usize>(j: &Jet<D, ORDER, N>) -> f64 {
    j.taylor_coefficients()
        .iter()
        .fold(0.0_f64, |m, c| m.max(c.abs()))
}

fn max_diff<const D: usize, const ORDER: usize, const N: usize>(
    a: &Jet<D, ORDER, N>,
    b: &Jet<D, ORDER, N>,
) -> f64 {
    a.taylor_coefficients()
        .iter()
        .zip(b.taylor_coefficients())
        .fold(0.0_f64, |m, (x, y)| m.max((x - y).abs()))
}

/// `assert!(err <= tol)` with the tolerance and scale in the message; returns
/// the normalized error `err / scale` for the worst-error bookkeeping.
fn check(what: &str, err: f64, tol: f64, scale: f64) -> f64 {
    let bound = tol * scale;
    assert!(
        err <= bound,
        "{what}: err = {err:e} exceeds tol {tol:e} x scale {scale:e} = {bound:e}"
    );
    err / scale
}

fn random_seeded4(rng: &mut Rng) -> Jet4x4 {
    let v = rng.uniform(1.0, 2.0);
    let s = [
        rng.uniform(-0.25, 0.25),
        rng.uniform(-0.25, 0.25),
        rng.uniform(-0.25, 0.25),
        rng.uniform(-0.25, 0.25),
    ];
    Jet4x4::seeded(v, &s)
}

// ------------------------------------------------------------ 1. tables

fn graded_lex_less<const D: usize>(a: &[u8; D], b: &[u8; D]) -> bool {
    let (da, db) = (tables::degree(a), tables::degree(b));
    da < db || (da == db && a > b)
}

fn check_tables<const D: usize, const ORDER: usize, const N: usize>() {
    let mi = &Jet::<D, ORDER, N>::MULTI_INDEX;
    let product = &Jet::<D, ORDER, N>::PRODUCT;
    let fact = &Jet::<D, ORDER, N>::FACTORIAL;
    let partners = &Jet::<D, ORDER, N>::PARTNERS;
    assert_eq!(
        N,
        binomial(D + ORDER, ORDER),
        "N vs binomial for D={} ORDER={}",
        D,
        ORDER
    );
    assert_eq!(N, ncoef(D, ORDER), "ncoef for D={} ORDER={}", D, ORDER);
    // Strict graded-lex order ⇒ all entries distinct; N distinct valid
    // entries with N == binom(D+ORDER, ORDER) ⇒ the list is complete.
    for i in 0..N {
        assert!(tables::degree(&mi[i]) <= ORDER, "degree bound at {i}");
        assert_eq!(
            Jet::<D, ORDER, N>::index_of(&mi[i]),
            Some(i),
            "index_of round trip at {i}"
        );
        if i > 0 {
            assert!(
                graded_lex_less(&mi[i - 1], &mi[i]),
                "graded-lex order broken at {i}"
            );
        }
        // factorial: independent integer product
        let expected: f64 = mi[i].iter().map(|&a| factorial(a as usize)).product();
        assert_eq!(fact[i].to_bits(), expected.to_bits(), "factorial at {i}");
        // partner prefix
        let free = ORDER - tables::degree(&mi[i]);
        let count = (0..N).filter(|&j| tables::degree(&mi[j]) <= free).count();
        assert_eq!(partners[i] as usize, count, "partner count at {i}");
        for j in 0..N {
            assert_eq!(
                tables::degree(&mi[j]) <= free,
                j < count,
                "partner prefix at ({i},{j})"
            );
        }
    }
    // Product table vs index addition by linear search; symmetry.
    for i in 0..N {
        for j in 0..N {
            let mut sum = [0u8; D];
            for d in 0..D {
                sum[d] = mi[i][d] + mi[j][d];
            }
            let expected = if tables::degree(&sum) <= ORDER {
                let k = (0..N)
                    .find(|&k| mi[k] == sum)
                    .expect("every in-range sum must be listed");
                k as u16
            } else {
                u16::MAX
            };
            assert_eq!(product[i][j], expected, "product entry ({i},{j})");
            assert_eq!(product[i][j], product[j][i], "product symmetry ({i},{j})");
        }
    }
    // Degree-1 block starts at 1 (gradient read-out relies on it).
    for d in 0..D {
        let mut e = [0u8; D];
        e[d] = 1;
        assert_eq!(mi[1 + d], e, "unit index position for direction {d}");
    }
}

#[test]
fn tables_are_consistent() {
    for d in 0..=6 {
        for order in 0..=4 {
            assert_eq!(
                ncoef(d, order),
                binomial(d + order, order),
                "ncoef({d},{order})"
            );
        }
    }
    check_tables::<1, 1, 2>();
    check_tables::<1, 2, 3>();
    check_tables::<1, 3, 4>();
    check_tables::<1, 4, 5>();
    check_tables::<2, 1, 3>();
    check_tables::<2, 2, 6>();
    check_tables::<2, 4, 15>();
    check_tables::<3, 2, 10>();
    check_tables::<3, 3, 20>();
    check_tables::<3, 4, 35>();
    check_tables::<4, 1, 5>();
    check_tables::<4, 4, 70>();
    check_tables::<5, 2, 21>();
    check_tables::<5, 4, 126>();
    check_tables::<6, 1, 7>();
    check_tables::<6, 2, 28>();
    check_tables::<6, 3, 84>();
    check_tables::<6, 4, 210>();
    // The documented D=3, ORDER=2 listing.
    assert_eq!(
        Jet3x2::MULTI_INDEX,
        [
            [0, 0, 0],
            [1, 0, 0],
            [0, 1, 0],
            [0, 0, 1],
            [2, 0, 0],
            [1, 1, 0],
            [1, 0, 1],
            [0, 2, 0],
            [0, 1, 1],
            [0, 0, 2]
        ]
    );
    println!("WORST[tables] = 0 (exact)");
}

#[test]
fn accessors_refuse_truncated_indices_and_read_derivatives() {
    // f = x y² + z³ on Jet3x4 at (x, y, z) = (0.7, -1.3, 0.4).
    let (x0, y0, z0) = (0.7, -1.3, 0.4);
    let x = Jet3x4::variable(x0, 0);
    let y = Jet3x4::variable(y0, 1);
    let z = Jet3x4::variable(z0, 2);
    let f = x * y * y + z * z * z;
    assert_eq!(f.taylor(&[3, 2, 0]), None, "degree 5 must be refused");
    assert_eq!(f.derivative(&[0, 0, 5]), None, "degree 5 must be refused");
    let g = f.gradient();
    let h = f.hessian();
    let mut worst: f64 = 0.0;
    let expect_g = [y0 * y0, 2.0 * x0 * y0, 3.0 * z0 * z0];
    let expect_h = [
        [0.0, 2.0 * y0, 0.0],
        [2.0 * y0, 2.0 * x0, 0.0],
        [0.0, 0.0, 6.0 * z0],
    ];
    for a in 0..3 {
        worst = worst.max(check("gradient", (g[a] - expect_g[a]).abs(), 1e-14, 1.0));
        for b in 0..3 {
            worst = worst.max(check(
                "hessian",
                (h[a][b] - expect_h[a][b]).abs(),
                1e-14,
                1.0,
            ));
        }
    }
    // derivative = α!·taylor: ∂³f/∂z³ = 6 = 3!·c_(0,0,3).
    worst = worst.max(check(
        "d3/dz3",
        (f.derivative(&[0, 0, 3]).unwrap() - 6.0).abs(),
        1e-14,
        1.0,
    ));
    worst = worst.max(check(
        "c_(0,0,3)",
        (f.taylor(&[0, 0, 3]).unwrap() - 1.0).abs(),
        1e-14,
        1.0,
    ));
    // Second-order Jet: hessian available, degree 3 refused.
    let q = Jet3x2::variable(z0, 2);
    let q3 = q * q * q;
    assert_eq!(q3.taylor(&[0, 0, 3]), None);
    worst = worst.max(check(
        "Jet3x2 hessian",
        (q3.hessian()[2][2] - 6.0 * z0).abs(),
        1e-14,
        1.0,
    ));
    println!("WORST[accessors] = {worst:e}");
}

#[test]
fn normalization_marker_separates_taylor_from_derivative() {
    // f = x²y on Jet3x4: c_(2,1,0) = 1, ∂³f/∂x²∂y = 2!·1!·1 = 2 — the
    // repeated-index factor the marker exists to protect.
    let x = Jet3x4::variable(0.0, 0);
    let y = Jet3x4::variable(0.0, 1);
    let f = x * x * y;
    let alpha = [2, 1, 0];
    // The two read-outs are SEPARATE entry points since a compliance review
    //: `derivative_coefficient` is public, `taylor_coefficient` is
    // `pub(crate)`, so no caller outside the engine can name the Taylor one at
    // all. The rest of this gate is unchanged — the marker still has to
    // separate them.
    let der = f.derivative_coefficient(&alpha).unwrap();
    let tay = f.taylor_coefficient(&alpha).unwrap();
    assert_eq!(der.normalization(), Normalization::Derivative);
    assert_eq!(tay.normalization(), Normalization::Taylor);
    assert_eq!(der.multi_index(), alpha);
    // An assembly layer calling only `derivative()` cannot read a Taylor
    // coefficient by accident: the wrong normalization is a typed refusal.
    assert_eq!(tay.derivative(), None);
    assert_eq!(der.taylor(), None);
    let mut worst: f64 = 0.0;
    worst = worst.max(check(
        "derivative read-out",
        (der.derivative().unwrap() - 2.0).abs(),
        1e-14,
        2.0,
    ));
    worst = worst.max(check(
        "taylor read-out",
        (tay.taylor().unwrap() - 1.0).abs(),
        1e-14,
        1.0,
    ));
    worst = worst.max(check(
        "raw agrees with the tag",
        (der.raw() - f.derivative(&alpha).unwrap()).abs() + (tay.raw() - 1.0).abs(),
        1e-14,
        2.0,
    ));
    // Truncated indices are refused in both normalizations.
    assert_eq!(f.derivative_coefficient(&[3, 2, 0]), None);
    assert_eq!(f.taylor_coefficient(&[0, 0, 5]), None);
    println!("WORST[normalization marker] = {worst:e}");
}

// ------------------------------------------------------------ 2. algebra

#[test]
fn algebra_identities_on_jet4x4() {
    let mut rng = Rng::new(0x5EED_0002);
    let mut worst: f64 = 0.0;
    for point in 0..25 {
        let a = random_seeded4(&mut rng);
        let b = random_seeded4(&mut rng);
        let c = random_seeded4(&mut rng);
        // (a*b)/b == a, relative to the magnitude of the summed terms.
        let ab = a * b;
        let rb = b.recip();
        let q = ab / b;
        let scale = 1.0_f64.max(inf_norm(&ab) * inf_norm(&rb));
        worst = worst.max(check(
            &format!("(a*b)/b == a at point {point}"),
            max_diff(&q, &a),
            1e-14,
            scale,
        ));
        // a + (-a) == 0 exactly.
        let zero = a + (-a);
        worst = worst.max(check("a + (-a) == 0", inf_norm(&zero), 1e-14, 1.0));
        // Associativity.
        let lhs = (a * b) * c;
        let rhs = a * (b * c);
        let scale = 1.0_f64.max(inf_norm(&a) * inf_norm(&b) * inf_norm(&c));
        worst = worst.max(check(
            &format!("(ab)c == a(bc) at point {point}"),
            max_diff(&lhs, &rhs),
            1e-14,
            scale,
        ));
        // Commutativity (rounding only) and distributivity.
        worst = worst.max(check(
            "ab == ba",
            max_diff(&(a * b), &(b * a)),
            1e-14,
            scale,
        ));
        let dist = max_diff(&(a * (b + c)), &(a * b + a * c));
        worst = worst.max(check("a(b+c) == ab+ac", dist, 1e-14, scale));
        // Mixed f64 operators keep their textual shape.
        let k = rng.uniform(0.5, 3.0);
        let kj = Jet4x4::constant(k);
        worst = worst.max(check("k * a", max_diff(&(k * a), &(kj * a)), 1e-14, scale));
        worst = worst.max(check("a * k", max_diff(&(a * k), &(a * kj)), 1e-14, scale));
        worst = worst.max(check("k + a", max_diff(&(k + a), &(kj + a)), 1e-14, scale));
        worst = worst.max(check("a + k", max_diff(&(a + k), &(a + kj)), 1e-14, scale));
        worst = worst.max(check("k - a", max_diff(&(k - a), &(kj - a)), 1e-14, scale));
        worst = worst.max(check("a - k", max_diff(&(a - k), &(a - kj)), 1e-14, scale));
        worst = worst.max(check(
            "k / a",
            max_diff(&(k / a), &(kj / a)),
            1e-14,
            scale * inf_norm(&a.recip()),
        ));
        worst = worst.max(check("a / k", max_diff(&(a / k), &(a / kj)), 1e-14, scale));
        let mut m = a;
        m += b;
        m -= c;
        m *= b;
        m /= c;
        m += k;
        m -= k;
        m *= k;
        m /= k;
        let direct = (((a + b - c) * b) / c + k - k) * k / k;
        let scale = 1.0_f64.max(inf_norm(&direct) * inf_norm(&c.recip()));
        worst = worst.max(check("assign forms", max_diff(&m, &direct), 1e-14, scale));
    }
    println!("WORST[algebra] = {worst:e}");
}

// ------------------------------------------------------------ 3. elementary

/// `|c_k − g^{(k)}(x0)/k!| ≤ 1e-14·max(1, |g^{(k)}/k!|)` on `Jet1x4`.
fn check_series(
    name: &str,
    f: impl Fn(Jet1x4) -> Jet1x4,
    closed: impl Fn(f64) -> [f64; 5],
    points: &[f64],
) -> f64 {
    let mut worst: f64 = 0.0;
    for &x0 in points {
        let j = f(Jet1x4::variable(x0, 0));
        let e = closed(x0);
        for k in 0..5 {
            let c = j.taylor(&[k as u8]).unwrap();
            let scale = 1.0_f64.max(e[k].abs());
            worst = worst.max(check(
                &format!("{name} c_{k} at x0 = {x0}"),
                (c - e[k]).abs(),
                1e-14,
                scale,
            ));
        }
    }
    worst
}

fn points(rng: &mut Rng, lo: f64, hi: f64, n: usize) -> Vec<f64> {
    (0..n).map(|_| rng.uniform(lo, hi)).collect()
}

#[test]
fn elementary_functions_match_closed_form_taylor_coefficients() {
    let mut rng = Rng::new(0x5EED_0003);
    let pos = points(&mut rng, 0.3, 2.5, 25);
    let sym = points(&mut rng, -2.0, 2.0, 25);
    let ln1p = points(&mut rng, -0.5, 2.0, 25);
    let mut worst: f64 = 0.0;

    worst = worst.max(check_series(
        "exp",
        Jet1x4::exp,
        |x| std::array::from_fn(|k| x.exp() / factorial(k)),
        &sym,
    ));
    worst = worst.max(check_series(
        "ln",
        Jet1x4::ln,
        |x| {
            std::array::from_fn(|k| {
                if k == 0 {
                    x.ln()
                } else {
                    -sign(k) / (k as f64 * x.powi(k as i32))
                }
            })
        },
        &pos,
    ));
    worst = worst.max(check_series(
        "ln_1p",
        Jet1x4::ln_1p,
        |x| {
            std::array::from_fn(|k| {
                if k == 0 {
                    (1.0 + x).ln()
                } else {
                    -sign(k) / (k as f64 * (1.0 + x).powi(k as i32))
                }
            })
        },
        &ln1p,
    ));
    worst = worst.max(check_series(
        "sqrt",
        Jet1x4::sqrt,
        |x| std::array::from_fn(|k| gen_binomial(0.5, k) * x.powf(0.5 - k as f64)),
        &pos,
    ));
    worst = worst.max(check_series(
        "cbrt",
        Jet1x4::cbrt,
        |x| std::array::from_fn(|k| gen_binomial(1.0 / 3.0, k) * x.powf(1.0 / 3.0 - k as f64)),
        &pos,
    ));
    for p in [0.5, -1.5, 2.25, 1.0 / 3.0, 3.0, -0.75] {
        worst = worst.max(check_series(
            &format!("powf({p})"),
            |j| j.powf(p),
            |x| std::array::from_fn(|k| gen_binomial(p, k) * x.powf(p - k as f64)),
            &pos,
        ));
    }
    for n in [-3_i32, -2, -1, 0, 1, 2, 3, 4, 5, 7] {
        worst = worst.max(check_series(
            &format!("powi({n})"),
            |j| j.powi(n),
            |x| {
                std::array::from_fn(|k| {
                    let coef = gen_binomial(f64::from(n), k);
                    if coef == 0.0 {
                        0.0
                    } else {
                        coef * x.powi(n - k as i32)
                    }
                })
            },
            &pos,
        ));
    }
    worst = worst.max(check_series(
        "recip",
        Jet1x4::recip,
        |x| std::array::from_fn(|k| sign(k) / x.powi(k as i32 + 1)),
        &pos,
    ));
    // erf / erfc: Hermite polynomials by the three-term recurrence.
    let hermite = |x: f64| -> [f64; 4] {
        let mut h = [1.0, 2.0 * x, 0.0, 0.0];
        for n in 1..3 {
            h[n + 1] = 2.0 * x * h[n] - 2.0 * n as f64 * h[n - 1];
        }
        h
    };
    let erf_series = move |x: f64| -> [f64; 5] {
        let h = hermite(x);
        let gauss = 2.0 / std::f64::consts::PI.sqrt() * (-x * x).exp();
        std::array::from_fn(|k| {
            if k == 0 {
                special::erf(x)
            } else {
                -sign(k) * h[k - 1] * gauss / factorial(k)
            }
        })
    };
    worst = worst.max(check_series("erf", Jet1x4::erf, erf_series, &sym));
    worst = worst.max(check_series(
        "erfc",
        Jet1x4::erfc,
        move |x| {
            let e = erf_series(x);
            std::array::from_fn(|k| if k == 0 { 1.0 - special::erf(x) } else { -e[k] })
        },
        &sym,
    ));
    // tanh: derivatives as polynomials in t = tanh x.
    worst = worst.max(check_series(
        "tanh",
        Jet1x4::tanh,
        |x| {
            let t = x.tanh();
            let (t2, t3, t4, t5) = (t * t, t * t * t, t * t * t * t, t * t * t * t * t);
            [
                t,
                1.0 - t2,
                -t + t3,
                (-1.0 + 4.0 * t2 - 3.0 * t4) / 3.0,
                (2.0 * t - 5.0 * t3 + 3.0 * t5) / 3.0,
            ]
        },
        &sym,
    ));
    worst = worst.max(check_series(
        "cosh",
        Jet1x4::cosh,
        |x| std::array::from_fn(|k| (x.exp() + sign(k) * (-x).exp()) / 2.0 / factorial(k)),
        &sym,
    ));
    worst = worst.max(check_series(
        "sinh",
        Jet1x4::sinh,
        |x| std::array::from_fn(|k| (x.exp() - sign(k) * (-x).exp()) / 2.0 / factorial(k)),
        &sym,
    ));
    worst = worst.max(check_series(
        "sin",
        Jet1x4::sin,
        |x| {
            std::array::from_fn(|k| {
                (x + k as f64 * std::f64::consts::FRAC_PI_2).sin() / factorial(k)
            })
        },
        &sym,
    ));
    worst = worst.max(check_series(
        "cos",
        Jet1x4::cos,
        |x| {
            std::array::from_fn(|k| {
                (x + k as f64 * std::f64::consts::FRAC_PI_2).cos() / factorial(k)
            })
        },
        &sym,
    ));
    println!("WORST[elementary closed forms] = {worst:e}");
}

#[test]
fn elementary_identities_on_jet4x4() {
    let mut rng = Rng::new(0x5EED_0033);
    let mut worst: f64 = 0.0;
    for _ in 0..25 {
        let a = random_seeded4(&mut rng);
        let one = Jet4x4::constant(1.0);
        // exp(ln a) = a
        let e = a.ln().exp();
        worst = worst.max(check(
            "exp(ln a) == a",
            max_diff(&e, &a),
            1e-14,
            1.0_f64.max(inf_norm(&a)),
        ));
        // sqrt(a)^2 = a
        let s = a.sqrt();
        worst = worst.max(check(
            "sqrt(a)^2 == a",
            max_diff(&(s * s), &a),
            1e-14,
            1.0_f64.max(inf_norm(&s) * inf_norm(&s)),
        ));
        // erf + erfc = 1 (all derivative coefficients cancel exactly)
        let sum = a.erf() + a.erfc();
        worst = worst.max(check("erf + erfc == 1", max_diff(&sum, &one), 1e-14, 1.0));
        // sin² + cos² = 1
        let (sn, cs) = (a.sin(), a.cos());
        let scale = 1.0_f64
            .max(inf_norm(&sn) * inf_norm(&sn))
            .max(inf_norm(&cs) * inf_norm(&cs));
        worst = worst.max(check(
            "sin^2 + cos^2 == 1",
            max_diff(&(sn * sn + cs * cs), &one),
            1e-14,
            scale,
        ));
        // cosh² − sinh² = 1
        let (ch, sh) = (a.cosh(), a.sinh());
        let scale = 1.0_f64
            .max(inf_norm(&ch) * inf_norm(&ch))
            .max(inf_norm(&sh) * inf_norm(&sh));
        worst = worst.max(check(
            "cosh^2 - sinh^2 == 1",
            max_diff(&(ch * ch - sh * sh), &one),
            1e-14,
            scale,
        ));
        // recip(recip a) = a, a / a = 1
        let r = a.recip();
        let a_again = a;
        worst = worst.max(check(
            "1/(1/a) == a",
            max_diff(&r.recip(), &a),
            1e-14,
            1.0_f64.max(inf_norm(&a) * inf_norm(&r)),
        ));
        worst = worst.max(check(
            "a / a == 1",
            max_diff(&(a / a_again), &one),
            1e-14,
            1.0_f64.max(inf_norm(&a) * inf_norm(&r)),
        ));
    }
    println!("WORST[elementary identities] = {worst:e}");
}

// ------------------------------------------------------------ 4. composite vs nested dual

/// Four nesting levels of the cross engine: every mixed partial in which each
/// of the four directions appears at most once.
type D4 = Dual4;

fn f_exp_over_sqrt<T: Scalar>(x: T, y: T, _z: T, _w: T) -> T
where
    f64: LhsOps<T>,
{
    (x * y).exp() / (1.0 + x * x).sqrt()
}

fn f_erf_tanh<T: Scalar>(x: T, y: T, z: T, _w: T) -> T
where
    f64: LhsOps<T>,
{
    (x - y).erf() * z.tanh()
}

fn f_ln_cos<T: Scalar>(x: T, y: T, z: T, w: T) -> T
where
    f64: LhsOps<T>,
{
    (1.0 + x * x + y * y).ln() * (z * w).cos()
}

/// Every `Scalar` function and operator at least once (kinks kept away from
/// the sampled domain: `abs` of a negative quantity, `max_f64`/`min_f64` with
/// the Jet branch always selected).
fn f_kitchen_sink<T: Scalar>(x: T, y: T, z: T, w: T) -> T
where
    f64: LhsOps<T>,
{
    let mut acc = (1.0 + x * x).cbrt() * (0.3 * y).sinh() * z.cosh() * (1.0 + w * w).powi(3);
    acc += (x * y).ln_1p() * (2.0 + z).powf(1.7) * w.erfc();
    acc -= (x * z + 0.5).abs() * y.max_f64(0.1) / w.min_f64(5.0);
    acc *= 2.0 - (x / y).sin();
    acc /= 1.0 + (z - w).powi(2);
    acc - 1.0 / (x + 2.0) + 0.25 * y.sqrt()
}

type JetFn4 = fn(Jet4x4, Jet4x4, Jet4x4, Jet4x4) -> Jet4x4;
type DualFn4 = fn(D4, D4, D4, D4) -> D4;

/// `jet_f` and `dual_f` are the two instantiations of one generic function.
fn cross_check(name: &str, jet_f: JetFn4, dual_f: DualFn4, rng: &mut Rng, worst: &mut f64) {
    for point in 0..6 {
        let p = [
            rng.uniform(0.3, 1.2),
            rng.uniform(0.3, 1.2),
            rng.uniform(0.3, 1.2),
            rng.uniform(0.3, 1.2),
        ];
        let jet = jet_f(
            Jet4x4::variable(p[0], 0),
            Jet4x4::variable(p[1], 1),
            Jet4x4::variable(p[2], 2),
            Jet4x4::variable(p[3], 3),
        );
        let dual = dual_f(
            D4::seed(p[0], 0),
            D4::seed(p[1], 1),
            D4::seed(p[2], 2),
            D4::seed(p[3], 3),
        );
        for mask in 0..16u32 {
            let alpha: [u8; 4] = std::array::from_fn(|d| ((mask >> d) & 1) as u8);
            let expected = dual.component(mask);
            let got = jet.derivative(&alpha).unwrap();
            let scale = 1.0_f64.max(expected.abs());
            *worst = worst.max(check(
                &format!("{name} alpha={alpha:?} point {point}"),
                (got - expected).abs(),
                1e-13,
                scale,
            ));
        }
    }
}

#[test]
fn composite_functions_match_nested_dual_cross_engine() {
    let mut rng = Rng::new(0x5EED_0004);
    let mut worst: f64 = 0.0;
    cross_check(
        "exp(xy)/sqrt(1+x^2)",
        f_exp_over_sqrt::<Jet4x4>,
        f_exp_over_sqrt::<D4>,
        &mut rng,
        &mut worst,
    );
    cross_check(
        "erf(x-y) tanh(z)",
        f_erf_tanh::<Jet4x4>,
        f_erf_tanh::<D4>,
        &mut rng,
        &mut worst,
    );
    cross_check(
        "ln(1+x^2+y^2) cos(zw)",
        f_ln_cos::<Jet4x4>,
        f_ln_cos::<D4>,
        &mut rng,
        &mut worst,
    );
    cross_check(
        "kitchen sink",
        f_kitchen_sink::<Jet4x4>,
        f_kitchen_sink::<D4>,
        &mut rng,
        &mut worst,
    );
    println!("WORST[composite vs nested dual] = {worst:e}");
}

// ------------------------------------------------------------ 5. repeated direction

#[test]
fn nearly_dependent_directions_preserve_fourth_order_polarization() {
    let polynomial =
        |[x, y, z]: [f64; 3]| (x + 2.0 * y - z).powi(4) + 3.0 * x * x * y * z + 2.0 * y.powi(4);
    let mut worst = 0.0_f64;
    for delta in [1.0, 2.0_f64.powi(-12), 0.0] {
        let original = [
            [1.0, 0.0, 0.0],
            [1.0, delta, 0.0],
            [0.0, 1.0, 1.0],
            [1.0, -1.0, 2.0],
        ];
        let symbolic = 24.0
            * original
                .iter()
                .map(|v| v[0] + 2.0 * v[1] - v[2])
                .product::<f64>()
            + 48.0 * original.iter().map(|v| v[1]).product::<f64>()
            + (0..4)
                .flat_map(|y| {
                    (0..4).filter(move |&z| y != z).map(move |z| {
                        6.0 * original[y][1]
                            * original[z][2]
                            * (0..4)
                                .filter(|&x| x != y && x != z)
                                .map(|x| original[x][0])
                                .product::<f64>()
                    })
                })
                .sum::<f64>();
        for scales in [[1.0; 4], [0.0625, 16.0, 1.0, 1.0], [2.0, 1.0, 0.5, -1.0]] {
            let directions =
                std::array::from_fn::<_, 4, _>(|axis| original[axis].map(|v| v * scales[axis]));
            let [x, y, z] = std::array::from_fn(|coordinate| {
                Jet4x4::seeded(0.0, &directions.map(|direction| direction[coordinate]))
            });
            let actual = ((x + 2.0 * y - z).powi(4) + 3.0 * x * x * y * z + 2.0 * y.powi(4))
                .derivative(&[1, 1, 1, 1])
                .unwrap();
            let mut polarized = 0.0;
            let mut magnitude = 0.0;
            for signs in 0..16_u32 {
                let sign = |axis: usize| {
                    if signs & (1_u32 << axis) == 0 {
                        1.0
                    } else {
                        -1.0
                    }
                };
                let input = std::array::from_fn(|coordinate| {
                    (0..4)
                        .map(|axis| sign(axis) * directions[axis][coordinate])
                        .sum()
                });
                let term = polynomial(input);
                polarized += if signs.count_ones() % 2 == 0 {
                    term
                } else {
                    -term
                };
                magnitude += term.abs();
            }
            let expected = symbolic * scales.iter().product::<f64>();
            worst = worst
                .max((actual - expected).abs())
                .max((actual - polarized / 16.0).abs());
            assert!((actual - expected).abs() <= 1.0e-11 * magnitude);
            assert!((actual - polarized / 16.0).abs() <= 1.0e-11 * magnitude);
        }
    }
    eprintln!("Fourth-order polarization maximum absolute error {worst:.3e}");
}

#[test]
fn repeated_direction_fourth_derivative() {
    let mut worst: f64 = 0.0;
    for &x0 in &[-1.3, -0.2, 0.45, 1.7] {
        let x = Jet4x4::variable(x0, 0);
        let alpha = [4, 0, 0, 0];
        worst = worst.max(check(
            "d4/dx4 exp(x) == exp(x0)",
            (x.exp().derivative(&alpha).unwrap() - x0.exp()).abs(),
            1e-14,
            1.0_f64.max(x0.exp()),
        ));
        worst = worst.max(check(
            "d4/dx4 x^4 (powi) == 24",
            (x.powi(4).derivative(&alpha).unwrap() - 24.0).abs(),
            1e-14,
            24.0,
        ));
        worst = worst.max(check(
            "d4/dx4 x^4 (products) == 24",
            ((x * x * x * x).derivative(&alpha).unwrap() - 24.0).abs(),
            1e-14,
            24.0,
        ));
        worst = worst.max(check(
            "d4/dx4 sin(x) == sin(x0)",
            (x.sin().derivative(&alpha).unwrap() - x0.sin()).abs(),
            1e-14,
            1.0,
        ));
        // Mixed-with-repeat: ∂³/∂x²∂y of x² y = 2.
        let y = Jet4x4::variable(0.9, 1);
        worst = worst.max(check(
            "d3/dx2dy x^2 y == 2",
            ((x * x * y).derivative(&[2, 1, 0, 0]).unwrap() - 2.0).abs(),
            1e-14,
            2.0,
        ));
    }
    println!("WORST[repeated direction] = {worst:e}");
}

// ------------------------------------------------------------ 6. f64 forwarding

#[test]
fn scalar_f64_forwarding_is_bit_identical() {
    let grid = |lo: f64, hi: f64| (0..1000).map(move |i| lo + (hi - lo) * i as f64 / 999.0);
    for x in grid(-5.0, 5.0) {
        assert_eq!(<f64 as Scalar>::exp(x).to_bits(), x.exp().to_bits());
        assert_eq!(<f64 as Scalar>::erf(x).to_bits(), special::erf(x).to_bits());
        assert_eq!(
            <f64 as Scalar>::erfc(x).to_bits(),
            special::erfc(x).to_bits()
        );
        assert_eq!(<f64 as Scalar>::tanh(x).to_bits(), x.tanh().to_bits());
        assert_eq!(<f64 as Scalar>::cosh(x).to_bits(), x.cosh().to_bits());
        assert_eq!(<f64 as Scalar>::sinh(x).to_bits(), x.sinh().to_bits());
        assert_eq!(<f64 as Scalar>::sin(x).to_bits(), x.sin().to_bits());
        assert_eq!(<f64 as Scalar>::cos(x).to_bits(), x.cos().to_bits());
        assert_eq!(<f64 as Scalar>::cbrt(x).to_bits(), x.cbrt().to_bits());
        assert_eq!(<f64 as Scalar>::abs(x).to_bits(), x.abs().to_bits());
        assert_eq!(<f64 as Scalar>::value(x).to_bits(), x.to_bits());
        assert_eq!(<f64 as Scalar>::from_f64(x).to_bits(), x.to_bits());
        for n in [-3, -1, 2, 3, 4] {
            assert_eq!(<f64 as Scalar>::powi(x, n).to_bits(), x.powi(n).to_bits());
        }
        for c in [-1.0, 0.25, 2.0] {
            assert_eq!(<f64 as Scalar>::max_f64(x, c).to_bits(), x.max(c).to_bits());
            assert_eq!(<f64 as Scalar>::min_f64(x, c).to_bits(), x.min(c).to_bits());
        }
    }
    for x in grid(1e-3, 10.0) {
        assert_eq!(<f64 as Scalar>::sqrt(x).to_bits(), x.sqrt().to_bits());
        assert_eq!(<f64 as Scalar>::ln(x).to_bits(), x.ln().to_bits());
        assert_eq!(<f64 as Scalar>::ln_1p(x).to_bits(), x.ln_1p().to_bits());
        for p in [0.5, -1.5, 2.25] {
            assert_eq!(<f64 as Scalar>::powf(x, p).to_bits(), x.powf(p).to_bits());
        }
    }
    // Operators on f64 through the trait bounds are the primitive operators.
    fn through_trait<T: Scalar>(x: T, y: T) -> T
    where
        f64: LhsOps<T>,
    {
        (2.0 * x - y / 3.0 + 1.0) * x - 1.0 / y
    }
    for x in grid(0.5, 4.0) {
        let y = x * 0.7 + 0.1;
        let direct = (2.0 * x - y / 3.0 + 1.0) * x - 1.0 / y;
        assert_eq!(through_trait(x, y).to_bits(), direct.to_bits());
    }
    println!("WORST[f64 forwarding] = 0 (bit-identical)");
}

// ------------------------------------------------------------ 7. directional seed

#[test]
fn directional_seed_norm_derivatives() {
    let mut rng = Rng::new(0x5EED_0007);
    let mut worst: f64 = 0.0;
    for point in 0..25 {
        let r0: [f64; 3] = std::array::from_fn(|_| rng.uniform(-2.0, 2.0));
        let v1: [f64; 3] = std::array::from_fn(|_| rng.uniform(-1.0, 1.0));
        let v2: [f64; 3] = std::array::from_fn(|_| rng.uniform(-1.0, 1.0));
        let rho = (r0[0] * r0[0] + r0[1] * r0[1] + r0[2] * r0[2]).sqrt();
        if rho < 0.5 {
            continue;
        }
        // r(t) = r0 + t1 v1 + t2 v2, componentwise seeded Jet2x4.
        let r: [Jet2x4; 3] = std::array::from_fn(|i| Jet2x4::seeded(r0[i], &[v1[i], v2[i]]));
        let norm = (r[0] * r[0] + r[1] * r[1] + r[2] * r[2]).sqrt();
        let u = [r0[0] / rho, r0[1] / rho, r0[2] / rho];
        let dot = |a: &[f64; 3], b: &[f64; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
        // ∂ρ/∂t1 = u·v1
        let d1 = norm.derivative(&[1, 0]).unwrap();
        let expect1 = dot(&u, &v1);
        worst = worst.max(check(
            &format!("u.v1 at point {point}"),
            (d1 - expect1).abs(),
            1e-13,
            1.0_f64.max(expect1.abs()),
        ));
        // ∂²ρ/∂t1∂t2 = v1ᵀ (I − u uᵀ) v2 / ρ
        let d12 = norm.derivative(&[1, 1]).unwrap();
        let expect12 = (dot(&v1, &v2) - dot(&u, &v1) * dot(&u, &v2)) / rho;
        worst = worst.max(check(
            &format!("v1 P v2 / rho at point {point}"),
            (d12 - expect12).abs(),
            1e-13,
            1.0_f64.max(expect12.abs()),
        ));
        // ∂²ρ/∂t1² = v1ᵀ P v1 / ρ (DERIVATIVE normalization: 2·c_(2,0)).
        let d11 = norm.derivative(&[2, 0]).unwrap();
        let expect11 = (dot(&v1, &v1) - dot(&u, &v1) * dot(&u, &v1)) / rho;
        worst = worst.max(check(
            &format!("v1 P v1 / rho at point {point}"),
            (d11 - expect11).abs(),
            1e-13,
            1.0_f64.max(expect11.abs()),
        ));
        assert_eq!(
            norm.value().to_bits(),
            rho.to_bits(),
            "value is the plain f64 norm"
        );
    }
    println!("WORST[directional seed] = {worst:e}");
}

// ------------------------------------------------------------ 8. Richardson arbitration

#[test]
fn richardson_accepts_smooth_and_refuses_kinks_and_nan() {
    let mut worst: f64 = 0.0;
    // Smooth: d/dt exp(0.7 (x0 + t)) at t = 0.
    let x0 = 0.4;
    let est =
        richardson_arbitrated(|t| (0.7 * (x0 + t)).exp(), 1e-2).expect("smooth function accepted");
    let exact = 0.7 * (0.7 * x0).exp();
    worst = worst.max(check(
        "richardson estimate",
        (est.richardson - exact).abs(),
        1e-9,
        exact.abs(),
    ));
    worst = worst.max(check(
        "convergence ratio ~ 4",
        (est.ratio - 4.0).abs(),
        1e-2,
        4.0,
    ));
    // Symmetric kink at the base point: all central differences equal ⇒ 0/0.
    match richardson_arbitrated(|t| t.abs(), 1e-2) {
        Err(RichardsonError::RatioOutOfRange { ratio, .. }) => {
            assert!(ratio.is_nan(), "|t| gives 0/0")
        }
        other => panic!("|t| must be refused, got {other:?}"),
    }
    // Offset kink inside the stencil: ratio far from 4.
    match richardson_arbitrated(|t| (t + 0.003).abs(), 1e-2) {
        Err(RichardsonError::RatioOutOfRange { ratio, .. }) => {
            assert!(
                !(3.5..=4.5).contains(&ratio),
                "offset kink ratio {ratio} must be outside the window"
            )
        }
        other => panic!("offset |t| must be refused, got {other:?}"),
    }
    // Kink far outside the stencil is invisible (as it must be: margin rule).
    let far = richardson_arbitrated(|t| (t + 0.5).abs().powf(2.5), 1e-2)
        .expect("kink outside the stencil");
    worst = worst.max(check(
        "far kink ratio ~ 4",
        (far.ratio - 4.0).abs(),
        1e-2,
        4.0,
    ));
    // NaN-producing function.
    match richardson_arbitrated(|t| (t - 0.5).sqrt(), 1e-2) {
        Err(RichardsonError::NonFinite { .. }) => {}
        other => panic!("NaN samples must be refused, got {other:?}"),
    }
    // Invalid steps.
    assert!(matches!(
        richardson_arbitrated(|t| t, 0.0),
        Err(RichardsonError::InvalidStep { .. })
    ));
    assert!(matches!(
        richardson_arbitrated(|t| t, f64::NAN),
        Err(RichardsonError::InvalidStep { .. })
    ));
    assert!(matches!(
        richardson_arbitrated(|t| t, -1e-2),
        Err(RichardsonError::InvalidStep { .. })
    ));
    println!("WORST[richardson] = {worst:e}");
}

// ------------------------------------------------------------ aliases instantiate

#[test]
fn every_alias_instantiates_and_composes() {
    let mut worst: f64 = 0.0;
    fn probe<const D: usize, const ORDER: usize, const N: usize>() -> f64 {
        // f = exp(Σ_d x_d) at x = 0: every derivative is 1.
        let mut s = Jet::<D, ORDER, N>::constant(0.0);
        for d in 0..D {
            s += Jet::<D, ORDER, N>::variable(0.0, d);
        }
        let e = s.exp();
        let mut worst: f64 = 0.0;
        for i in 0..N {
            let alpha = Jet::<D, ORDER, N>::MULTI_INDEX[i];
            let got = e.derivative(&alpha).unwrap();
            worst = worst.max(check(
                &format!("exp(sum x) derivative {:?} D={} ORDER={}", alpha, D, ORDER),
                (got - 1.0).abs(),
                1e-14,
                1.0,
            ));
        }
        worst
    }
    worst = worst.max(probe::<1, 4, 5>());
    worst = worst.max(probe::<2, 4, 15>());
    worst = worst.max(probe::<3, 4, 35>());
    worst = worst.max(probe::<4, 4, 70>());
    worst = worst.max(probe::<5, 4, 126>());
    worst = worst.max(probe::<6, 4, 210>());
    worst = worst.max(probe::<3, 2, 10>());
    let _ = (
        Jet1x4::constant(1.0),
        Jet5x4::constant(1.0),
        Jet6x4::constant(1.0),
    );
    println!("WORST[aliases] = {worst:e}");
}
