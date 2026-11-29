// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! the generic q-vSZP value path verification slice: the q-vSZP dynamic-coefficient chain read
//! through `Jet`s (design §1.3 (the generic q-vSZP value path), §1.4(d), §1.6).
//!
//! Six gate families, all in the `assert!(err <= tol)` form (NaN fails) with an
//! explicit non-vacuity floor on every compared reference:
//!
//! 1. **bit identity** — `formula::qvszp::legacy` (the verbatim pre-the generic q-vSZP value path bodies)
//!    vs the `::<f64>` instantiation on a fixed 1353-point grid, `to_bits()`
//!    equality;
//! 2. **orders 1–2** vs the hand-written `qvszp_dqeff_d{q,cn}`,
//!    `qvszp_qeff_second_derivatives`, `qvszp_dynamic_coefficients(_second)`
//!    and `hessian::dynamic_basis::shell_coefficient_second_derivative_component`;
//! 3. **orders 3–4** vs Richardson-arbitrated central differences of those
//!    hand-written *second* derivatives (design §1.6(d): ratio in [3.5, 4.5]);
//! 4. **mixed `∂⁴/∂q²∂CN²`** vs the independent nested-`Dual` cross engine;
//! 5. **normalization identity** `cᵀMc = 1` on *every* Taylor coefficient of
//!    the Jet — the executable form of design §1.4(d);
//! 6. **CN guard branches** — the constant branch, `CN = 0` exactly, and the
//!    smooth side just above the hand-written guard.
//!
//! # Guard-window note (found while writing gate 6)
//! The value path floors the CN channel at `shifted = CN + 1e-12 ≤ 0`, while
//! the hand-written derivatives switch to their constant branch at
//! `shifted ≤ 1e-14`. The two therefore disagree on the `1e-14`-wide window
//! `shifted ∈ (0, 1e-14]`, where the Jet reports the (enormous but finite)
//! smooth derivative and the hand-written routine reports zero. That window is
//! unreachable for any physical `CN ≥ 0`; every gate fixture below keeps a
//! margin from it, and the fact is recorded here rather than papered over.

use crate::formula::qvszp::{
    legacy, normalize_with_metric, qvszp_cn_channel, qvszp_coefficients_jet, qvszp_dqeff_dcn,
    qvszp_dqeff_dq, qvszp_dynamic_coefficients, qvszp_dynamic_coefficients_second,
    qvszp_qeff_second_derivatives, qvszp_qeff_value, qvszp_raw_coefficients,
};
use crate::formula::{CartesianGaussianPrimitive, cartesian_angular_tuples, primitive_overlap};
use crate::hessian::dynamic_basis::shell_coefficient_second_derivative_component;
use crate::matrix::Matrix;
use crate::parameters::ParameterStore;

use super::dual::{Dual4, Nested};
use super::{Jet2x4, richardson_arbitrated};

/// Jet direction 0 is the driver charge `q`, direction 1 the coordination
/// number `CN`; `derivative(&[a, b])` is `∂^{a+b}f/∂q^a∂CN^b` (CONV-DERIV).
const DIR_Q: usize = 0;
/// See [`DIR_Q`].
const DIR_CN: usize = 1;

/// Floor below which a reference number is treated as numerically meaningless
/// and the comparison as vacuous. Every gate additionally reports the smallest
/// reference it actually met (`min |ref|` in the test output), so the margin to
/// this floor is visible rather than assumed.
const NON_VACUITY_FLOOR: f64 = 1.0e-11;

// ---------------------------------------------------------------------------
// Fixtures
// ---------------------------------------------------------------------------

/// One shell's q-vSZP contraction data: the fixture the whole chain runs on.
struct ShellFixture {
    name: &'static str,
    c0: Vec<f64>,
    c1: Vec<f64>,
    metric: Matrix,
    /// `(k0, k1, k2, k3)` of the effective-charge map.
    k: [f64; 4],
}

/// Symmetric, diagonally dominant (hence positive definite) 3x3 metric — the
/// same shape `qvszp.rs`'s own tests use.
fn spd_metric_3() -> Matrix {
    Matrix::from_vec(3, 3, vec![1.0, 0.2, 0.1, 0.2, 1.0, 0.3, 0.1, 0.3, 1.0]).unwrap()
}

/// The primitive metric of a shell, built exactly as
/// `integrals::basis::primitive_metric` builds it (that module is private, so
/// the gate reconstructs it from the public `primitive_overlap`).
///
/// Both primitives sit on the **same** center, so the metric is
/// translation-invariant: positions never enter it (design §1.4(d)) and it stays
/// `f64` in the generic q-vSZP value path chain.
fn primitive_metric_reference(exponents: &[f64], angular_momentum: usize) -> Matrix {
    let center = [0.0, 0.0, 0.0];
    let angular_tuples = cartesian_angular_tuples(angular_momentum);
    let n = exponents.len();
    let mut metric = Matrix::zeros(n, n);
    for i in 0..n {
        for j in i..n {
            let mut value = 0.0;
            for angular in &angular_tuples {
                let left = CartesianGaussianPrimitive {
                    exponent: exponents[i],
                    coefficient: 1.0,
                    angular: *angular,
                };
                let right = CartesianGaussianPrimitive {
                    exponent: exponents[j],
                    coefficient: 1.0,
                    angular: *angular,
                };
                value += primitive_overlap(left, center, right, center).unwrap();
            }
            value /= angular_tuples.len() as f64;
            metric[(i, j)] = value;
            metric[(j, i)] = value;
        }
    }
    metric
}

/// A real element's q-vSZP shell straight out of the shipped parameter tables
/// (`data/parameters`), metric included.
fn real_shell(name: &'static str, z: u8, shell0: usize) -> ShellFixture {
    let store = ParameterStore::from_path("data/parameters").expect("parameters");
    let view = store.gxtb();
    let angular = usize::try_from(view.qvszp_ang_shell(z, shell0).expect("angular momentum"))
        .expect("non-negative angular momentum");
    let n_prim = view.qvszp_n_prim(z, shell0).expect("primitive count");
    assert!(n_prim >= 2, "{name}: fixture needs a contracted shell");
    let mut exponents = Vec::with_capacity(n_prim);
    let mut c0 = Vec::with_capacity(n_prim);
    let mut c1 = Vec::with_capacity(n_prim);
    for primitive in 0..n_prim {
        exponents.push(view.qvszp_exponent(z, shell0, primitive).expect("exponent"));
        c0.push(
            view.qvszp_coefficient(z, shell0, primitive)
                .expect("coefficient"),
        );
        c1.push(
            view.qvszp_coefficient_env(z, shell0, primitive)
                .expect("environment coefficient"),
        );
    }
    let metric = primitive_metric_reference(&exponents, angular);
    let k = [
        view.qvszp_p_k0(z).expect("k0"),
        view.qvszp_p_k1(z).expect("k1"),
        view.qvszp_p_k2(z).expect("k2"),
        view.qvszp_p_k3(z).expect("k3"),
    ];
    ShellFixture {
        name,
        c0,
        c1,
        metric,
        k,
    }
}

/// The three gate shells: a mild synthetic one, one with a **large `c1`**
/// (strong `q_eff` dependence, so the normalization curvature is big), and a
/// real oxygen shell from the shipped tables.
fn shell_fixtures() -> Vec<ShellFixture> {
    vec![
        ShellFixture {
            name: "synthetic-mild",
            c0: vec![1.0, 0.35, 0.12],
            c1: vec![0.18, -0.07, 0.05],
            metric: spd_metric_3(),
            k: [0.9, 0.15, 0.12, 0.06],
        },
        ShellFixture {
            name: "synthetic-strong-c1",
            c0: vec![1.0, 0.35, 0.12],
            c1: vec![0.85, -0.62, 0.47],
            metric: spd_metric_3(),
            k: [1.0, 0.2272460655, 0.4237989919, -0.1482235383],
        },
        real_shell("O shell 0 (real q-vSZP table)", 8, 0),
    ]
}

// ---------------------------------------------------------------------------
// Error accounting
// ---------------------------------------------------------------------------

/// Worst relative error of a gate together with the range of reference
/// magnitudes it was measured against — so "the gate passed" always comes with
/// "and here is what it actually compared".
struct GateStats {
    worst: f64,
    min_reference: f64,
    max_reference: f64,
    comparisons: usize,
}

impl GateStats {
    fn new() -> Self {
        Self {
            worst: 0.0,
            min_reference: f64::INFINITY,
            max_reference: 0.0,
            comparisons: 0,
        }
    }

    /// Record one comparison. Panics on a non-finite value on either side and
    /// on a reference below [`NON_VACUITY_FLOOR`] (a vacuous comparison is a
    /// test failure, not a free pass).
    fn record(&mut self, actual: f64, reference: f64, what: &str) -> f64 {
        assert!(
            actual.is_finite() && reference.is_finite(),
            "{what}: non-finite ({actual:e} vs reference {reference:e})"
        );
        assert!(
            reference.abs() >= NON_VACUITY_FLOOR,
            "{what}: reference {reference:e} is below the non-vacuity floor {NON_VACUITY_FLOOR:e}"
        );
        let error = (actual - reference).abs() / reference.abs();
        self.worst = self.worst.max(error);
        self.min_reference = self.min_reference.min(reference.abs());
        self.max_reference = self.max_reference.max(reference.abs());
        self.comparisons += 1;
        error
    }

    fn finish(&self, gate: &str, tolerance: f64) {
        assert!(
            self.comparisons > 0,
            "{gate}: no comparisons were made at all"
        );
        assert!(
            self.worst <= tolerance,
            "{gate}: worst rel error {:e} exceeds {tolerance:e} ({} comparisons, \
             |ref| in [{:e}, {:e}])",
            self.worst,
            self.comparisons,
            self.min_reference,
            self.max_reference
        );
        println!(
            "{gate}: worst rel error {:e} (tol {tolerance:e}), {} comparisons, \
             |ref| in [{:e}, {:e}]",
            self.worst, self.comparisons, self.min_reference, self.max_reference
        );
    }
}

/// `Jet2x4` seeded with `q` on direction 0 and `CN` on direction 1.
fn seed(q: f64, cn: f64) -> (Jet2x4, Jet2x4) {
    (Jet2x4::variable(q, DIR_Q), Jet2x4::variable(cn, DIR_CN))
}

fn coefficients_jet(fixture: &ShellFixture, q: Jet2x4, cn: Jet2x4) -> Vec<Jet2x4> {
    let [k0, k1, k2, k3] = fixture.k;
    qvszp_coefficients_jet(
        q,
        cn,
        &fixture.c0,
        &fixture.c1,
        &fixture.metric,
        k0,
        k1,
        k2,
        k3,
    )
    .expect("jet coefficient chain")
}

// ---------------------------------------------------------------------------
// Gate 1 — bit identity (design §1.2, §1.6(b))
// ---------------------------------------------------------------------------

/// 41 charges spanning `q ∈ [−2, 2]` times (25 CN values spanning
/// `CN ∈ [0, 12]` plus 8 CN specials) = 1353 points: `CN = 0` exactly, CN just
/// above the numerical guard, and points on the constant branch below the
/// value-path floor at `CN = −1e-12`.
fn bit_identity_grid() -> Vec<(f64, f64)> {
    const CN_SPECIALS: [f64; 8] = [
        0.0,      // exactly zero (shifted = 1e-12, smooth branch)
        1.0e-12,  // just above zero
        1.0e-10,  // just above the hand-written `shifted > 1e-14` guard
        1.0e-6,   // small but ordinary
        1.0e-3,   // small but ordinary
        -9.0e-13, // shifted = 1e-13: smooth in both paths
        -1.0e-3,  // constant branch (shifted < 0)
        -1.0,     // deep in the constant branch
    ];
    let mut points = Vec::with_capacity(41 * 33);
    for iq in 0..41 {
        let q = -2.0 + 4.0 * f64::from(iq) / 40.0;
        for icn in 0..25 {
            points.push((q, 12.0 * f64::from(icn) / 24.0));
        }
        for cn in CN_SPECIALS {
            points.push((q, cn));
        }
    }
    points
}

#[test]
fn gate1_bit_identity_against_legacy_bodies() {
    let fixtures = shell_fixtures();
    let grid = bit_identity_grid();
    assert!(
        grid.len() >= 1000,
        "bit-identity grid has only {} points",
        grid.len()
    );
    let mut nontrivial = 0usize;
    let mut compared = 0usize;
    for fixture in &fixtures {
        let [k0, k1, k2, k3] = fixture.k;
        for &(q, cn) in &grid {
            let channel_new = qvszp_cn_channel::<f64>(cn);
            let channel_old = legacy::qvszp_cn_channel(cn);
            assert_eq!(
                channel_new.to_bits(),
                channel_old.to_bits(),
                "qvszp_cn_channel bits differ at cn={cn:e}"
            );

            let qeff_new = qvszp_qeff_value::<f64>(q, cn, k0, k1, k2, k3);
            let qeff_old = legacy::qvszp_qeff_value(q, cn, k0, k1, k2, k3);
            assert_eq!(
                qeff_new.to_bits(),
                qeff_old.to_bits(),
                "qvszp_qeff_value bits differ at ({q}, {cn:e}) [{}]",
                fixture.name
            );

            let raw_new = qvszp_raw_coefficients::<f64>(qeff_new, &fixture.c0, &fixture.c1);
            let raw_old = legacy::qvszp_raw_coefficients(qeff_old, &fixture.c0, &fixture.c1);
            for (i, (new, old)) in raw_new.iter().zip(raw_old.iter()).enumerate() {
                assert_eq!(
                    new.to_bits(),
                    old.to_bits(),
                    "qvszp_raw_coefficients[{i}] bits differ at ({q}, {cn:e}) [{}]",
                    fixture.name
                );
            }

            let coeff_new = normalize_with_metric::<f64>(&raw_new, &fixture.metric)
                .expect("generic normalization");
            let coeff_old =
                legacy::legacy_normalized_coefficients(&raw_old, &fixture.c1, &fixture.metric)
                    .expect("legacy normalization");
            let chain = qvszp_coefficients_jet::<f64>(
                q,
                cn,
                &fixture.c0,
                &fixture.c1,
                &fixture.metric,
                k0,
                k1,
                k2,
                k3,
            )
            .expect("f64 chain");
            let response = qvszp_dynamic_coefficients(
                &fixture.c0,
                &fixture.c1,
                &fixture.metric,
                q,
                cn,
                k0,
                k1,
                k2,
                k3,
            )
            .expect("production response");
            let mut largest = 0.0_f64;
            for i in 0..fixture.c0.len() {
                assert_eq!(
                    coeff_new[i].to_bits(),
                    coeff_old[i].to_bits(),
                    "normalize_with_metric[{i}] bits differ at ({q}, {cn:e}) [{}]",
                    fixture.name
                );
                assert_eq!(
                    chain[i].to_bits(),
                    coeff_old[i].to_bits(),
                    "qvszp_coefficients_jet[{i}] bits differ at ({q}, {cn:e}) [{}]",
                    fixture.name
                );
                assert_eq!(
                    response.coeff[i].to_bits(),
                    coeff_old[i].to_bits(),
                    "production coeff[{i}] bits differ at ({q}, {cn:e}) [{}]",
                    fixture.name
                );
                largest = largest.max(coeff_new[i].abs());
                compared += 1;
            }
            // Non-vacuity: the compared numbers are genuine, not all zero.
            if largest > 1.0e-3 && qeff_new.abs() > 1.0e-6 {
                nontrivial += 1;
            }
        }
    }
    assert!(
        nontrivial >= 3000,
        "only {nontrivial} of the compared grid points carried a non-trivial value"
    );
    println!(
        "the generic q-vSZP value path gate1: {compared} coefficient bit comparisons over {} grid points x {} shells, \
         {nontrivial} non-trivial",
        grid.len(),
        fixtures.len()
    );
}

// ---------------------------------------------------------------------------
// Gate 2 — orders 1–2 vs the hand-written derivatives (design §1.6(c))
// ---------------------------------------------------------------------------

#[test]
fn gate2_qeff_orders_one_and_two_match_hand_written() {
    let cases = [
        (0.3_f64, 1.7_f64, [0.8, 0.2, 0.1, 0.05]),
        (-1.4, 0.35, [0.9, 0.15, 0.12, 0.06]),
        (0.85, 6.2, [1.0, 0.2272460655, 0.4237989919, -0.1482235383]),
        (-0.05, 11.5, [1.0, 0.0118176989, 0.3137107221, 0.1795566137]),
    ];
    let mut stats = GateStats::new();
    for (q0, cn0, k) in cases {
        let [k0, k1, k2, k3] = k;
        let (q, cn) = seed(q0, cn0);
        let jet = qvszp_qeff_value(q, cn, k0, k1, k2, k3);
        let (d2_q2, d2_qcn, d2_cn2) = qvszp_qeff_second_derivatives(q0, cn0, k0, k1, k2, k3);
        stats.record(
            jet.value(),
            qvszp_qeff_value::<f64>(q0, cn0, k0, k1, k2, k3),
            "q_eff value",
        );
        stats.record(
            jet.derivative(&[1, 0]).unwrap(),
            qvszp_dqeff_dq(q0, cn0, k0, k1, k3),
            "dq_eff/dq",
        );
        stats.record(
            jet.derivative(&[0, 1]).unwrap(),
            qvszp_dqeff_dcn(q0, cn0, k2, k3),
            "dq_eff/dCN",
        );
        stats.record(jet.derivative(&[2, 0]).unwrap(), d2_q2, "d2q_eff/dq2");
        stats.record(jet.derivative(&[1, 1]).unwrap(), d2_qcn, "d2q_eff/dq dCN");
        stats.record(jet.derivative(&[0, 2]).unwrap(), d2_cn2, "d2q_eff/dCN2");
    }
    stats.finish(
        "the generic q-vSZP value path gate2 q_eff orders 1-2",
        1.0e-12,
    );
}

#[test]
fn gate2_coefficient_orders_one_and_two_match_hand_written() {
    let drivers = [(0.3_f64, 1.7_f64), (-1.1, 0.8), (0.7, 5.5), (-0.4, 11.0)];
    let fixtures = shell_fixtures();
    let mut stats = GateStats::new();
    let mut worst_value: f64 = 0.0;
    for fixture in &fixtures {
        let [k0, k1, k2, k3] = fixture.k;
        for (q0, cn0) in drivers {
            let (q, cn) = seed(q0, cn0);
            let jet = coefficients_jet(fixture, q, cn);
            let first = qvszp_dynamic_coefficients(
                &fixture.c0,
                &fixture.c1,
                &fixture.metric,
                q0,
                cn0,
                k0,
                k1,
                k2,
                k3,
            )
            .expect("first order");
            let second = qvszp_dynamic_coefficients_second(
                &fixture.c0,
                &fixture.c1,
                &fixture.metric,
                q0,
                cn0,
                k0,
                k1,
                k2,
                k3,
            )
            .expect("second order");
            for i in 0..fixture.c0.len() {
                let tag = |what: &str| format!("{} coeff[{i}] {what}", fixture.name);
                // The VALUE is not bit-identical on a Jet (Jet division is
                // `a * b.recip()`, design §1.2 / jet module docs), so it is
                // compared at 1e-15 rather than by bits.
                worst_value =
                    worst_value.max(stats.record(jet[i].value(), first.coeff[i], &tag("value")));
                stats.record(
                    jet[i].derivative(&[1, 0]).unwrap(),
                    first.dcoeff_dq[i],
                    &tag("dcoeff/dq"),
                );
                stats.record(
                    jet[i].derivative(&[0, 1]).unwrap(),
                    first.dcoeff_dcn[i],
                    &tag("dcoeff/dCN"),
                );
                stats.record(
                    jet[i].derivative(&[2, 0]).unwrap(),
                    second.d2coeff_dq2[i],
                    &tag("d2coeff/dq2"),
                );
                stats.record(
                    jet[i].derivative(&[1, 1]).unwrap(),
                    second.d2coeff_dqdcn[i],
                    &tag("d2coeff/dq dCN"),
                );
                stats.record(
                    jet[i].derivative(&[0, 2]).unwrap(),
                    second.d2coeff_dcn2[i],
                    &tag("d2coeff/dCN2"),
                );
            }
        }
    }
    assert!(
        worst_value <= 1.0e-15,
        "Jet coefficient VALUE drifted from the f64 path by {worst_value:e} rel"
    );
    stats.finish(
        "the generic q-vSZP value path gate2 coefficients orders 0-2",
        1.0e-12,
    );
    println!(
        "the generic q-vSZP value path gate2 coefficient value worst rel error = {worst_value:e}"
    );
}

#[test]
fn gate2_matches_dynamic_basis_second_derivative_component() {
    // `shell_coefficient_second_derivative_component` composes the driver
    // chain `d2coeff/dR_a dR_b`. The Jet reproduces it by seeding the drivers
    // themselves as functions of the two coordinate displacements:
    //   q(t_a, t_b)  = q0  + q_a*t_a  + q_b*t_b  + q_ab*t_a*t_b
    //   CN(t_a, t_b) = CN0 + cn_a*t_a + cn_b*t_b + cn_ab*t_a*t_b
    // so `derivative(&[1, 1])` IS `d2coeff/dR_a dR_b`.
    let fixture = real_shell("O shell 0 (real q-vSZP table)", 8, 0);
    let [k0, k1, k2, k3] = fixture.k;
    let (q0, cn0) = (-0.3334185522771, 2.0417325062067);
    let (q_a, cn_a, q_b, cn_b, q_ab, cn_ab) = (0.21, -0.34, -0.13, 0.47, 0.056, -0.082);

    let ta = Jet2x4::variable(0.0, DIR_Q);
    let tb = Jet2x4::variable(0.0, DIR_CN);
    let q = Jet2x4::constant(q0) + ta * q_a + tb * q_b + ta * tb * q_ab;
    let cn = Jet2x4::constant(cn0) + ta * cn_a + tb * cn_b + ta * tb * cn_ab;
    let jet = coefficients_jet(&fixture, q, cn);

    let first = qvszp_dynamic_coefficients(
        &fixture.c0,
        &fixture.c1,
        &fixture.metric,
        q0,
        cn0,
        k0,
        k1,
        k2,
        k3,
    )
    .expect("first order");
    let second = qvszp_dynamic_coefficients_second(
        &fixture.c0,
        &fixture.c1,
        &fixture.metric,
        q0,
        cn0,
        k0,
        k1,
        k2,
        k3,
    )
    .expect("second order");
    let mut reference = vec![0.0; fixture.c0.len()];
    shell_coefficient_second_derivative_component(
        &first,
        &second,
        q_a,
        cn_a,
        q_b,
        cn_b,
        q_ab,
        cn_ab,
        &mut reference,
    );

    let mut stats = GateStats::new();
    for i in 0..fixture.c0.len() {
        stats.record(
            jet[i].derivative(&[1, 1]).unwrap(),
            reference[i],
            &format!("d2coeff[{i}]/dR_a dR_b"),
        );
    }
    stats.finish(
        "the generic q-vSZP value path gate2 dynamic_basis component",
        1.0e-12,
    );
}

// ---------------------------------------------------------------------------
// Gate 3 — orders 3–4 vs Richardson-arbitrated FD of the hand-written second
// derivatives (design §1.6(d))
// ---------------------------------------------------------------------------

/// Which hand-written second derivative a Richardson stencil differentiates.
#[derive(Clone, Copy)]
enum Second {
    Dq2,
    Dcn2,
}

/// The hand-written second derivative `component` of primitive `i` at
/// `(q, cn)` — the root of every stencil in this gate.
fn hand_written_second(
    fixture: &ShellFixture,
    component: Second,
    i: usize,
    q: f64,
    cn: f64,
) -> f64 {
    let [k0, k1, k2, k3] = fixture.k;
    let second = qvszp_dynamic_coefficients_second(
        &fixture.c0,
        &fixture.c1,
        &fixture.metric,
        q,
        cn,
        k0,
        k1,
        k2,
        k3,
    )
    .expect("hand-written second derivatives");
    match component {
        Second::Dq2 => second.d2coeff_dq2[i],
        Second::Dcn2 => second.d2coeff_dcn2[i],
    }
}

/// Richardson-arbitrated first derivative, panicking (never silently passing)
/// when the `[3.5, 4.5]` convergence-ratio window rejects the stencil.
fn arbitrate(what: &str, f: impl Fn(f64) -> f64, h: f64) -> (f64, f64) {
    let estimate = richardson_arbitrated(f, h).unwrap_or_else(|error| panic!("{what}: {error}"));
    (estimate.richardson, estimate.ratio)
}

#[test]
fn gate3_orders_three_and_four_match_richardson() {
    // Base point well inside the smooth region: CN = 3.4 is ~3e12 guard widths
    // from the CN floor, and the largest stencil reach is 0.06.
    let (q0, cn0) = (0.42_f64, 3.4_f64);
    const H_INNER: f64 = 1.0e-2;
    const H_OUTER: f64 = 3.0e-2;
    let fixtures = shell_fixtures();
    let mut third = GateStats::new();
    let mut fourth = GateStats::new();
    let mut ratio_min = f64::INFINITY;
    let mut ratio_max = f64::NEG_INFINITY;

    for fixture in &fixtures {
        let (q, cn) = seed(q0, cn0);
        let jet = coefficients_jet(fixture, q, cn);
        for i in 0..fixture.c0.len() {
            // --- order 3: one Richardson pass over the analytic 2nd derivative
            let (d3_q, r3_q) = arbitrate(
                &format!("{} d3coeff[{i}]/dq3", fixture.name),
                |t| hand_written_second(fixture, Second::Dq2, i, q0 + t, cn0),
                H_INNER,
            );
            let (d3_cn, r3_cn) = arbitrate(
                &format!("{} d3coeff[{i}]/dCN3", fixture.name),
                |t| hand_written_second(fixture, Second::Dcn2, i, q0, cn0 + t),
                H_INNER,
            );
            // mixed order 3: d/dCN of the analytic d2/dq2
            let (d3_q2cn, r3_mixed) = arbitrate(
                &format!("{} d3coeff[{i}]/dq2 dCN", fixture.name),
                |t| hand_written_second(fixture, Second::Dq2, i, q0, cn0 + t),
                H_INNER,
            );
            third.record(
                jet[i].derivative(&[3, 0]).unwrap(),
                d3_q,
                &format!("{} d3coeff[{i}]/dq3", fixture.name),
            );
            third.record(
                jet[i].derivative(&[0, 3]).unwrap(),
                d3_cn,
                &format!("{} d3coeff[{i}]/dCN3", fixture.name),
            );
            third.record(
                jet[i].derivative(&[2, 1]).unwrap(),
                d3_q2cn,
                &format!("{} d3coeff[{i}]/dq2 dCN", fixture.name),
            );

            // --- order 4: a second Richardson pass over the arbitrated third
            //     derivative. Both levels are arbitrated and the root of the
            //     whole stencil is still the hand-written analytic 2nd
            //     derivative, so this never compares a Jet against a Jet.
            let d3_q_at = |x: f64| {
                arbitrate(
                    &format!("{} inner d3coeff[{i}]/dq3", fixture.name),
                    |t| hand_written_second(fixture, Second::Dq2, i, x + t, cn0),
                    H_INNER,
                )
                .0
            };
            let d3_cn_at = |x: f64| {
                arbitrate(
                    &format!("{} inner d3coeff[{i}]/dCN3", fixture.name),
                    |t| hand_written_second(fixture, Second::Dcn2, i, q0, x + t),
                    H_INNER,
                )
                .0
            };
            let (d4_q, r4_q) = arbitrate(
                &format!("{} d4coeff[{i}]/dq4", fixture.name),
                |t| d3_q_at(q0 + t),
                H_OUTER,
            );
            let (d4_cn, r4_cn) = arbitrate(
                &format!("{} d4coeff[{i}]/dCN4", fixture.name),
                |t| d3_cn_at(cn0 + t),
                H_OUTER,
            );
            fourth.record(
                jet[i].derivative(&[4, 0]).unwrap(),
                d4_q,
                &format!("{} d4coeff[{i}]/dq4", fixture.name),
            );
            fourth.record(
                jet[i].derivative(&[0, 4]).unwrap(),
                d4_cn,
                &format!("{} d4coeff[{i}]/dCN4", fixture.name),
            );
            for ratio in [r3_q, r3_cn, r3_mixed, r4_q, r4_cn] {
                ratio_min = ratio_min.min(ratio);
                ratio_max = ratio_max.max(ratio);
            }
        }
    }
    assert!(
        (3.5..=4.5).contains(&ratio_min) && (3.5..=4.5).contains(&ratio_max),
        "Richardson ratios [{ratio_min}, {ratio_max}] left the arbitration window"
    );
    third.finish("the generic q-vSZP value path gate3 order 3", 1.0e-7);
    fourth.finish("the generic q-vSZP value path gate3 order 4", 1.0e-5);
    println!("the generic q-vSZP value path gate3 Richardson ratios in [{ratio_min}, {ratio_max}]");
}

// ---------------------------------------------------------------------------
// Gate 4 — mixed fourth partial vs the nested-Dual cross engine (design §1.6(a))
// ---------------------------------------------------------------------------

#[test]
fn gate4_mixed_fourth_partial_matches_nested_dual() {
    let (q0, cn0) = (0.42_f64, 3.4_f64);
    let fixtures = shell_fixtures();
    let mut stats = GateStats::new();
    for fixture in &fixtures {
        let [k0, k1, k2, k3] = fixture.k;
        let (q, cn) = seed(q0, cn0);
        let jet = coefficients_jet(fixture, q, cn);

        // Four nesting levels: q carries levels 0 and 1, CN levels 2 and 3, so
        // the all-four-subset component is d4/dq2 dCN2.
        let q_dual = Dual4::seed(q0, 0) + Dual4::seed(0.0, 1);
        let cn_dual = Dual4::seed(cn0, 2) + Dual4::seed(0.0, 3);
        let dual = qvszp_coefficients_jet(
            q_dual,
            cn_dual,
            &fixture.c0,
            &fixture.c1,
            &fixture.metric,
            k0,
            k1,
            k2,
            k3,
        )
        .expect("dual coefficient chain");

        for i in 0..fixture.c0.len() {
            stats.record(
                jet[i].derivative(&[2, 2]).unwrap(),
                dual[i].component(0b1111),
                &format!("{} d4coeff[{i}]/dq2 dCN2", fixture.name),
            );
            // The cross engine also pins the lower mixed orders it can reach.
            stats.record(
                jet[i].derivative(&[2, 1]).unwrap(),
                dual[i].component(0b0111),
                &format!("{} d3coeff[{i}]/dq2 dCN (dual)", fixture.name),
            );
            stats.record(
                jet[i].derivative(&[1, 1]).unwrap(),
                dual[i].component(0b0101),
                &format!("{} d2coeff[{i}]/dq dCN (dual)", fixture.name),
            );
        }
    }
    stats.finish(
        "the generic q-vSZP value path gate4 Jet vs nested Dual",
        1.0e-13,
    );
}

// ---------------------------------------------------------------------------
// Gate 5 — the normalization identity holds on every Taylor coefficient
// (design §1.4(d): the normalization chain is mechanical)
// ---------------------------------------------------------------------------

#[test]
fn gate5_normalization_identity_on_every_jet_coefficient() {
    let drivers = [(0.42_f64, 3.4_f64), (-1.3, 0.9), (1.6, 9.7)];
    let fixtures = shell_fixtures();
    let mut worst_value: f64 = 0.0;
    let mut worst_higher: f64 = 0.0;
    let mut largest_higher_coefficient: f64 = 0.0;
    for fixture in &fixtures {
        for (q0, cn0) in drivers {
            let (q, cn) = seed(q0, cn0);
            let jet = coefficients_jet(fixture, q, cn);
            let n = fixture.c0.len();
            // c^T M c as a Jet: every Taylor coefficient must be that of the
            // constant 1.
            let mut quadratic = Jet2x4::constant(0.0);
            for i in 0..n {
                for j in 0..n {
                    quadratic += jet[i] * fixture.metric[(i, j)] * jet[j];
                }
            }
            let coefficients = quadratic.taylor_coefficients();
            worst_value = worst_value.max((coefficients[0] - 1.0).abs());
            for value in &coefficients[1..] {
                worst_higher = worst_higher.max(value.abs());
            }
            // Non-vacuity: the Jets really carry derivative information, so the
            // identity is a statement about a non-constant object.
            for c in &jet {
                for value in &c.taylor_coefficients()[1..] {
                    largest_higher_coefficient = largest_higher_coefficient.max(value.abs());
                }
            }
        }
    }
    assert!(
        largest_higher_coefficient >= 1.0e-4,
        "coefficient Jets were effectively constant (largest higher Taylor coefficient \
         {largest_higher_coefficient:e}) - the identity would be vacuous"
    );
    // Scale: c^T M c is identically 1 and the coefficient Jets are O(1), so
    // these are absolute errors on an O(1) quantity.
    assert!(
        worst_value <= 1.0e-13,
        "c^T M c value deviated by {worst_value:e}"
    );
    assert!(
        worst_higher <= 1.0e-13,
        "a higher Taylor coefficient of c^T M c reached {worst_higher:e}"
    );
    println!(
        "the generic q-vSZP value path gate5: |c^T M c - 1| = {worst_value:e}, worst higher coefficient = {worst_higher:e} \
         (largest coefficient-Jet Taylor coefficient {largest_higher_coefficient:e})"
    );
}

// ---------------------------------------------------------------------------
// Gate 6 — CN guard branches (design §1.2 items 3–5)
// ---------------------------------------------------------------------------

#[test]
fn gate6_cn_guard_branches() {
    let fixtures = shell_fixtures();
    let fixture = &fixtures[1]; // strong-c1: the guard matters most here
    let [k0, k1, k2, k3] = fixture.k;
    let q0 = 0.37_f64;
    assert!(
        (k3 * q0).abs() > 1.0e-3,
        "fixture makes the constant-branch reference vacuous"
    );

    // (a) Constant branch (shifted = CN + 1e-12 < 0): the CN channel is frozen,
    //     so the only CN dependence left is the bilinear `k3*CN*q` term and
    //     every CN derivative of order >= 2 is exactly zero.
    for cn0 in [-1.0_f64, -1.0e-3, -1.0e-6] {
        let (q, cn) = seed(q0, cn0);
        let jet = qvszp_qeff_value(q, cn, k0, k1, k2, k3);
        let d_cn = jet.derivative(&[0, 1]).unwrap();
        assert_eq!(
            d_cn,
            k3 * q0,
            "constant branch at CN={cn0}: dq_eff/dCN = {d_cn} instead of k3*q"
        );
        assert_eq!(
            qvszp_dqeff_dcn(q0, cn0, k2, k3),
            d_cn,
            "hand-written guard disagrees with the Jet constant branch at CN={cn0}"
        );
        for order in 2..=4u8 {
            let higher = jet.derivative(&[0, order]).unwrap();
            assert_eq!(
                higher, 0.0,
                "constant branch at CN={cn0}: CN derivative of order {order} is {higher:e}, \
                 not zero"
            );
        }
        // q-derivatives are unaffected by the CN branch.
        let mut stats = GateStats::new();
        stats.record(
            jet.derivative(&[1, 0]).unwrap(),
            qvszp_dqeff_dq(q0, cn0, k0, k1, k3),
            "constant branch dq_eff/dq",
        );
        stats.finish(
            "the generic q-vSZP value path gate6 constant branch dq_eff/dq",
            1.0e-12,
        );
        // The full coefficient chain stays finite on the constant branch.
        let coefficients = coefficients_jet(fixture, q, cn);
        for c in &coefficients {
            for value in c.taylor_coefficients() {
                assert!(
                    value.is_finite(),
                    "CN={cn0}: non-finite coefficient Jet on the constant branch"
                );
            }
        }
    }

    // (b) CN = 0 exactly and just above the hand-written `shifted > 1e-14`
    //     guard: the smooth branch is active on BOTH sides (shifted = 1e-12 and
    //     1e-13 respectively), the derivatives are large but finite, and Jet and
    //     hand-written agree.
    let mut stats = GateStats::new();
    for cn0 in [0.0_f64, -9.0e-13, 1.0e-10, 1.0e-6, 1.0e-3] {
        let (q, cn) = seed(q0, cn0);
        let jet = qvszp_qeff_value(q, cn, k0, k1, k2, k3);
        let (_, _, d2_cn2) = qvszp_qeff_second_derivatives(q0, cn0, k0, k1, k2, k3);
        let d_cn = jet.derivative(&[0, 1]).unwrap();
        let dd_cn = jet.derivative(&[0, 2]).unwrap();
        assert!(
            d_cn.is_finite() && dd_cn.is_finite(),
            "CN={cn0:e}: non-finite CN derivatives ({d_cn:e}, {dd_cn:e})"
        );
        assert!(
            d_cn.abs() > 1.0,
            "CN={cn0:e}: dq_eff/dCN = {d_cn:e} - the fixture is not actually near the guard"
        );
        stats.record(
            d_cn,
            qvszp_dqeff_dcn(q0, cn0, k2, k3),
            "near-guard dq_eff/dCN",
        );
        stats.record(dd_cn, d2_cn2, "near-guard d2q_eff/dCN2");
        stats.record(
            jet.derivative(&[1, 0]).unwrap(),
            qvszp_dqeff_dq(q0, cn0, k0, k1, k3),
            "near-guard dq_eff/dq",
        );
        // The full coefficient chain stays finite on the guard's smooth side.
        let coefficients = coefficients_jet(fixture, q, cn);
        for c in &coefficients {
            for value in c.taylor_coefficients() {
                assert!(value.is_finite(), "CN={cn0:e}: non-finite coefficient Jet");
            }
        }
    }
    stats.finish("the generic q-vSZP value path gate6 near-guard", 1.0e-12);
}
