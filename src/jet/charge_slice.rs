// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! the generic charge value paths verification slice: every value kernel genericized in the generic charge value paths
//! read through `Jet`s (design §1.3 (the generic charge value paths), §1.4(a), §1.6),
//! plus the two review fixes (the first Jet slice `γ2` leg had no
//! derivative gate).
//!
//! Gate families, all in the `assert!(err <= tol)` form (NaN fails) with an
//! explicit non-vacuity floor on every compared reference and every accepted
//! Richardson convergence ratio asserted into `[3.5, 4.5]`:
//!
//! * **(a) orders 1–2 vs the hand-written derivatives** (`≤ 1e-12` rel) for
//!   every the generic charge value paths kernel — the `γ4` onsite forms, the first-order charge switch,
//!   the AES damping, the EEQ-BC pair capacitance, the D4 CN-Gaussian and
//!   tanh-`ζ` weights, the `γ3`/`τ3` kernels, the D4 reference weights
//!   (normalization included), the screened two-body damping, the screened ATM
//!   edge damping, the BOCORR kernel and the H0 shell polynomial / level /
//!   EHT prefactor — **including the S2-genericized
//!   `gxtb_effective_coulomb_gamma` against
//!   `gxtb_effective_coulomb_gamma_second_derivatives` over the FULL
//!   `(r, η_i, η_j)` set and `gxtb_effective_coulomb_eta` against
//!   `gxtb_effective_coulomb_eta_deriv2_cn`**;
//! * **(b) orders 3–4** vs Richardson-arbitrated nested central differences of
//!   the deepest hand-written derivative (`1e-7` at one FD level, `1e-5` at
//!   two, `1e-3` at three), and — where a hand-written THIRD derivative exists
//!   (`d3switch_first_order_dq`, `d4_d3zeta_tanh_dx3`,
//!   `d4srev_pairwise_reference_weight_thirds`) — order 3 directly at `1e-12`;
//! * **(c) the screened ATM triple energy** as a `Jet` over the NINE Cartesian
//!   vertex coordinates vs `xtb_screened_atm_triple_geometry_hessian` (the
//!   whole 9-vector gradient and the whole 9×9 Hessian, `1e-12`) and, along
//!   four seeded directions, orders 3–4 by Richardson;
//! * **(d) the D4 reference-weight normalization identity** `Σ_A W^A = 1` on
//!   EVERY Taylor coefficient of the Jet (value `1`, all higher coefficients
//!   `0`, both to `1e-13`);
//! * **(e) mixed 4th partials vs the nested `Dual4` cross engine** (`1e-13`)
//!   on two composite chains: `γ3`/`τ3` driven by `η(CN)`, and the D4
//!   `ζ·w` product folded through the Casimir–Polder integral;
//! * **(f) the `γ2` radial closed form**: `gxtb_effective_coulomb_gamma` as a
//!   `Jet3x4` in the pair VECTOR against the design §1.4(a) radial tensor built
//!   from its hand-written `γ'`, `γ''` (`1e-13` for orders ≤ 2).
//!
//! # Why some kernels use the cross engine instead of Richardson
//! [`richardson_arbitrated`] refuses a convergence ratio outside `[3.5, 4.5]`,
//! and a function that is EXACTLY a polynomial of degree ≤ 2 in the
//! differentiation direction has three identical central differences, hence a
//! `0/0` ratio — the arbitration doing its job. The `γ4` onsite forms and the
//! third-order onsite energy have exactly that property (their hand-written
//! second derivatives are `½γ₄q²` and `2γ₃q`), so their orders above the
//! hand-written ladder are gated against the independent nested-`Dual` engine
//! (design §1.6(a)) instead, at the tighter `1e-13`. Kernels whose high orders
//! vanish IDENTICALLY (`h0_shell_level` above order 1, `shell_polynomial` and
//! `tau3_onsite_value` above order 2, `eht_prefactor` in any `CN` beyond
//! first order) are asserted to be zero instead of compared.

use std::cell::RefCell;
use std::collections::BTreeMap;

use crate::formula::charge::{
    aes_damping, aes_damping_deriv_r, aes_damping_deriv2_r, d2switch_first_order_dq,
    d3switch_first_order_dq, d4_weight_cn as charge_weight_cn, d4_zeta_tanh as charge_zeta_tanh,
    dswitch_first_order_core_dq, e_fourth, eeqbc_cpair, eeqbc_dcpair_dr, first_order_switch_core,
    gxtb_effective_coulomb_eta, gxtb_effective_coulomb_eta_deriv_cn,
    gxtb_effective_coulomb_eta_deriv2_cn, gxtb_effective_coulomb_gamma,
    gxtb_effective_coulomb_gamma_deriv_eta_i, gxtb_effective_coulomb_gamma_deriv_r,
    gxtb_effective_coulomb_gamma_deriv2_r, gxtb_effective_coulomb_gamma_second_derivatives,
    h_fourth, v_fourth,
};
use crate::formula::d4srev::Dual9;
use crate::formula::d4srev::{
    D4ElementReferenceTable, D4ReferenceState, D4SRevParameters, D4TanhParameters,
    d4_d2weight_cn_dcn2, d4_d2zeta_tanh_dx2, d4_d3zeta_tanh_dx3, d4_dweight_cn_dcn,
    d4_dynamic_polarizability_integral, d4_dzeta_tanh_dx, d4_reference_weights_second_derivatives,
    d4_reference_weights_values, d4_screened_damping, d4_screened_effective_radius,
    d4_screened_inverse_radius, d4_weight_cn as d4srev_weight_cn, d4_zeta_tanh as d4srev_zeta_tanh,
    d4srev_pairwise_reference_weight_thirds, d4srev_pairwise_reference_weight_values,
    d4srev_pairwise_reference_weights_second_derivatives, xtb_screened_atm_energy_dual,
    xtb_screened_atm_energy_value, xtb_screened_atm_triple_geometry_hessian,
    xtb_screened_edge_damping, xtb_screened_edge_damping_value,
};
use crate::formula::fock::{gbocorr_kernel, gbocorr_kernel_deriv_r, gbocorr_kernel_deriv2_r};
use crate::formula::h0::{
    eht_prefactor, eht_prefactor_second_derivatives, h0_shell_level, h0_shell_level_deriv_cn,
    shell_polynomial, shell_polynomial_deriv_r, shell_polynomial_deriv2_r,
};
use crate::formula::thirdorder::{
    gamma3_offsite, gamma3_offsite_deriv_r, gamma3_offsite_deriv2_r, gamma3_onsite,
    tau3_offsite_deriv_h, tau3_offsite_deriv_r_deriv_h, tau3_offsite_deriv_r_h,
    tau3_offsite_deriv2_h, tau3_offsite_deriv2_r_h, tau3_offsite_value, tau3_onsite_deriv_h,
    tau3_onsite_deriv2_h, tau3_onsite_value, third_order_onsite_energy,
    third_order_onsite_potential, third_order_onsite_potential_deriv,
};

use super::dual::{Dual4, Nested};
use super::{Jet, Jet1x4, Jet2x4, Jet3x4, Jet4x4, LhsOps, Scalar, richardson_arbitrated};

/// Every compared reference must exceed this magnitude; each gate additionally
/// reports the smallest reference it actually met, so the margin is visible
/// rather than assumed.
const NON_VACUITY_FLOOR: f64 = 1.0e-11;

/// Central-difference steps tried in order by [`nested_richardson`]. Each FD
/// level is a SECOND Richardson step over two arbitrated first-level estimates
/// (truncation `h⁶f⁽⁷⁾/322560`), so the step can stay large enough for the
/// `h²` terms to sit above the round-off floor.
const STEPS: &[f64] = &[1.0e-2, 5.0e-3, 2.0e-2, 2.5e-3, 1.0e-3, 4.0e-2];

// ---------------------------------------------------------------------------
// Error accounting
// ---------------------------------------------------------------------------

struct GateStat {
    worst: f64,
    count: usize,
    min_reference: f64,
    max_reference: f64,
}

/// One kernel's gate report: worst relative error per gate family, the
/// reference magnitudes it was measured against, and the structural-zero count.
struct Report {
    name: String,
    gates: BTreeMap<&'static str, GateStat>,
    zeros: usize,
    exact_zeros: usize,
}

impl Report {
    fn new(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            gates: BTreeMap::new(),
            zeros: 0,
            exact_zeros: 0,
        }
    }

    /// `assert!(err <= tol·|reference|)` with the non-vacuity floor on the
    /// reference (NaN on either side fails).
    fn check(&mut self, gate: &'static str, what: &str, got: f64, reference: f64, tol: f64) {
        self.check_scaled(gate, what, got, reference, tol, reference.abs());
    }

    /// `assert!(err <= tol·scale)` where `scale` is the magnitude the
    /// comparison is relative to. Use this instead of [`Report::check`] where a
    /// coefficient is the near-total CANCELLATION of much larger terms (the
    /// normalization identity `Σ_A W^A = 1`, a small mixed partial of a chain
    /// whose intermediates are `O(1)`): a pure relative tolerance would then
    /// measure the cancellation, not the engine. The non-vacuity floor applies
    /// to the SCALE, so the comparison still cannot be satisfied by comparing
    /// two zeros.
    fn check_scaled(
        &mut self,
        gate: &'static str,
        what: &str,
        got: f64,
        reference: f64,
        tol: f64,
        scale: f64,
    ) {
        assert!(
            got.is_finite() && reference.is_finite(),
            "[{}] {gate} {what}: non-finite ({got:e} vs reference {reference:e})",
            self.name
        );
        assert!(
            scale > NON_VACUITY_FLOOR,
            "[{}] {gate} {what}: comparison scale {scale:e} is below the non-vacuity floor \
             {NON_VACUITY_FLOOR:e} (reference {reference:e})",
            self.name
        );
        let err = (got - reference).abs();
        assert!(
            err <= tol * scale,
            "[{}] {gate} {what}: jet {got:e} vs reference {reference:e}, err {err:e} exceeds \
             tol {tol:e} x scale {scale:e}",
            self.name
        );
        let stat = self.gates.entry(gate).or_insert(GateStat {
            worst: 0.0,
            count: 0,
            min_reference: f64::INFINITY,
            max_reference: 0.0,
        });
        stat.worst = stat.worst.max(err / scale);
        stat.count += 1;
        stat.min_reference = stat.min_reference.min(scale);
        stat.max_reference = stat.max_reference.max(scale);
    }

    /// A coefficient that vanishes IDENTICALLY by the kernel's algebraic
    /// structure: asserted against the kernel's own derivative scale.
    fn zero(&mut self, what: &str, got: f64, scale: f64) {
        assert!(
            scale > NON_VACUITY_FLOOR,
            "[{}] structural zero {what}: the kernel's derivative scale {scale:e} is itself \
             below the non-vacuity floor",
            self.name
        );
        assert!(
            got.abs() <= 1.0e-13 * scale,
            "[{}] structural zero {what}: jet {got:e} is not zero to 1e-13 x scale {scale:e}",
            self.name
        );
        self.zeros += 1;
        if got == 0.0 {
            self.exact_zeros += 1;
        }
    }

    fn print(&self, ratios: &[f64]) {
        for (gate, stat) in &self.gates {
            println!(
                "WORST[{}][{gate}] = {:e} rel (n = {}, |ref| in [{:e}, {:e}])",
                self.name, stat.worst, stat.count, stat.min_reference, stat.max_reference
            );
        }
        if self.zeros > 0 {
            println!(
                "ZEROS[{}] {} structural zeros ({} of them exactly 0.0)",
                self.name, self.zeros, self.exact_zeros
            );
        }
        if !ratios.is_empty() {
            let (lo, hi) = ratios
                .iter()
                .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), &r| {
                    (lo.min(r), hi.max(r))
                });
            println!(
                "RATIO[{}] Richardson convergence ratios in [{lo:.4}, {hi:.4}] over {} arbitrations",
                self.name,
                ratios.len()
            );
        }
        assert!(
            !self.gates.is_empty() || self.zeros > 0,
            "[{}] the gate made no comparisons at all",
            self.name
        );
    }
}

/// Every accepted ratio must be inside the arbitration window (the helper
/// enforces it; this re-asserts it at the call site as the brief requires).
fn assert_ratio_window(name: &str, ratios: &[f64]) {
    for &r in ratios {
        assert!(
            (3.5..=4.5).contains(&r),
            "[{name}] an accepted Richardson ratio {r} left the [3.5, 4.5] window"
        );
    }
}

// ---------------------------------------------------------------------------
// Nested arbitrated Richardson (design §1.6(d))
// ---------------------------------------------------------------------------

/// `∂^n f/∂t_{d_1}…∂t_{d_n}` at `t0` by nesting one Richardson level per
/// direction in `fd_dirs`. Each level takes TWO [`richardson_arbitrated`]
/// estimates (`h` and `h/2`), demands both convergence ratios inside
/// `[3.5, 4.5]`, records them, and combines them by the second Richardson step
/// `(16 R(h/2) − R(h))/15`. Steps are tried in the order of [`STEPS`]; the
/// first arbitrated pair wins. `Err` carries every refusal.
fn nested_richardson<const D: usize>(
    f: &dyn Fn(&[f64; D]) -> f64,
    t0: [f64; D],
    fd_dirs: &[usize],
    ratios: &RefCell<Vec<f64>>,
) -> Result<f64, Vec<String>> {
    let Some((&last, rest)) = fd_dirs.split_last() else {
        return Ok(f(&t0));
    };
    let inner_refusals: RefCell<Vec<String>> = RefCell::new(Vec::new());
    let g = |s: f64| {
        let mut t = t0;
        t[last] += s;
        match nested_richardson(f, t, rest, ratios) {
            Ok(value) => value,
            Err(errors) => {
                inner_refusals.borrow_mut().extend(errors);
                f64::NAN
            }
        }
    };
    let mut refusals = Vec::new();
    for &h in STEPS {
        let coarse = richardson_arbitrated(g, h);
        let fine = richardson_arbitrated(g, 0.5 * h);
        if !inner_refusals.borrow().is_empty() {
            return Err(inner_refusals.borrow().clone());
        }
        match (coarse, fine) {
            (Ok(a), Ok(b)) => {
                ratios.borrow_mut().push(a.ratio);
                ratios.borrow_mut().push(b.ratio);
                return Ok((16.0 * b.richardson - a.richardson) / 15.0);
            }
            (a, b) => {
                for refused in [a, b].into_iter().filter_map(Result::err) {
                    refusals.push(format!("along {fd_dirs:?} at t0 = {t0:?}: {refused}"));
                }
            }
        }
    }
    Err(refusals)
}

// ---------------------------------------------------------------------------
// The per-kernel harness
// ---------------------------------------------------------------------------

/// The multi-index `α` as a sorted list of repeated direction indices.
fn expand<const D: usize>(alpha: &[u8; D]) -> Vec<usize> {
    let mut idx = Vec::new();
    for (d, &count) in alpha.iter().enumerate() {
        for _ in 0..count {
            idx.push(d);
        }
    }
    idx
}

/// Every distinct way of splitting `idx` (sorted, `len ≤ 4`) into a
/// hand-written base of `base_len` directions and the rest for finite
/// differences. Mathematically identical, but their FD paths differ, and a
/// path whose `h²` term happens to be tiny is refused by the arbitration while
/// another resolves.
fn splits(idx: &[usize], base_len: usize) -> Vec<(Vec<usize>, Vec<usize>)> {
    let n = idx.len();
    let mut out: Vec<(Vec<usize>, Vec<usize>)> = Vec::new();
    for mask in 0u32..(1u32 << n) {
        if mask.count_ones() as usize != base_len {
            continue;
        }
        let base: Vec<usize> = (0..n)
            .filter(|&p| (mask >> p) & 1 == 1)
            .map(|p| idx[p])
            .collect();
        let fd: Vec<usize> = (0..n)
            .filter(|&p| (mask >> p) & 1 == 0)
            .map(|p| idx[p])
            .collect();
        if out.iter().any(|(b, _)| *b == base) {
            continue;
        }
        out.push((base, fd));
    }
    out
}

/// Where a coefficient above the hand-written ladder gets its reference.
enum High<'a, const D: usize> {
    /// Richardson-arbitrated nested central differences of the deepest
    /// hand-written derivative (design §1.6(d)).
    Richardson,
    /// The independent nested-`Dual` cross engine (design §1.6(a)), used where
    /// the deepest hand-written derivative is EXACTLY a polynomial of degree
    /// ≤ 2 in the remaining direction: its three central differences then
    /// coincide, the convergence ratio is `0/0` and `richardson_arbitrated`
    /// refuses it BY DESIGN. The closure evaluates the SAME generic kernel on
    /// `Dual4` and returns `∂^{|idx|}f`.
    Cross(&'a dyn Fn(&[usize]) -> f64),
}

/// One scalar kernel under test.
struct KernelGate<'a, const D: usize, const N: usize> {
    name: &'a str,
    /// The order-4 Jet of the VALUE at the base point, variable `d` seeded on
    /// Jet direction `d`.
    jet: Jet<D, 4, N>,
    /// The hand-written `∂^{|idx|}f` at the point displaced by `t`, or `None`
    /// when no hand-written form exists at that multi-index.
    hand: &'a dyn Fn(&[usize], &[f64; D]) -> Option<f64>,
    /// Deepest hand-written order that may serve as a Richardson base.
    max_hand_order: usize,
    /// Multi-indices whose coefficient vanishes identically by construction.
    zero: &'a dyn Fn(&[usize]) -> bool,
    high: High<'a, D>,
}

impl<const D: usize, const N: usize> KernelGate<'_, D, N> {
    fn run(&self, ratios: &RefCell<Vec<f64>>) -> Report {
        let mut report = Report::new(self.name);
        assert!(
            self.jet.taylor_coefficients().iter().all(|c| c.is_finite()),
            "[{}] non-finite Jet coefficient",
            self.name
        );
        // Scale for the structural zeros: the largest non-vanishing derivative
        // of this kernel.
        let mut scale = self.jet.value().abs();
        for alpha in Jet::<D, 4, N>::MULTI_INDEX {
            let idx = expand(&alpha);
            if idx.is_empty() || (self.zero)(&idx) {
                continue;
            }
            scale = scale.max(self.jet.derivative(&alpha).expect("|alpha| <= 4").abs());
        }

        for alpha in Jet::<D, 4, N>::MULTI_INDEX {
            let idx = expand(&alpha);
            let n = idx.len();
            if n == 0 {
                continue;
            }
            let what = format!("alpha = {alpha:?}");
            let got = self.jet.derivative(&alpha).expect("|alpha| <= 4");
            if (self.zero)(&idx) {
                report.zero(&what, got, scale);
                continue;
            }
            if let Some(reference) = (self.hand)(&idx, &[0.0; D]) {
                let gate = match n {
                    1 => "gate-a order-1 vs hand-written derivative",
                    2 => "gate-a order-2 vs hand-written derivative",
                    _ => "gate-b order-3 vs hand-written third derivative",
                };
                report.check(gate, &what, got, reference, 1.0e-12);
                continue;
            }
            match self.high {
                High::Cross(cross) => {
                    report.check(
                        "gate-b high order vs nested Dual cross engine",
                        &what,
                        got,
                        cross(&idx),
                        1.0e-13,
                    );
                }
                High::Richardson => {
                    let mut reference = None;
                    let mut depth = 0usize;
                    let mut refusals = Vec::new();
                    'search: for base_len in (1..n.min(self.max_hand_order + 1)).rev() {
                        for (base, fd) in splits(&idx, base_len) {
                            if (self.hand)(&base, &[0.0; D]).is_none() {
                                continue;
                            }
                            let f = |t: &[f64; D]| {
                                (self.hand)(&base, t).expect("hand-written base exists")
                            };
                            match nested_richardson(&f, [0.0; D], &fd, ratios) {
                                Ok(value) => {
                                    reference = Some(value);
                                    depth = fd.len();
                                    break 'search;
                                }
                                Err(errors) => {
                                    refusals.push(format!("{base:?} fd {fd:?}: {errors:?}"));
                                }
                            }
                        }
                    }
                    let reference = reference.unwrap_or_else(|| {
                        panic!(
                            "[{}] no arbitrated Richardson split for {what}: {refusals:#?}",
                            self.name
                        )
                    });
                    let (tol, gate) = match depth {
                        1 => (
                            1.0e-7,
                            "gate-b vs Richardson of the hand-written top (1 level)",
                        ),
                        2 => (
                            1.0e-5,
                            "gate-b vs Richardson of the hand-written top (2 levels)",
                        ),
                        _ => (
                            1.0e-3,
                            "gate-b vs Richardson of the hand-written top (3 levels)",
                        ),
                    };
                    report.check(gate, &what, got, reference, tol);
                }
            }
        }
        report
    }
}

/// Seed `idx.len() ≤ 4` nesting levels of the cross engine onto the variables
/// named by `idx`, and the mask that reads the corresponding mixed partial.
fn dual_seed<const D: usize>(base: &[f64; D], idx: &[usize]) -> ([Dual4; D], u32) {
    assert!(idx.len() <= 4, "the nested Dual engine carries four levels");
    let mut x: [Dual4; D] = std::array::from_fn(|d| <Dual4 as Scalar>::from_f64(base[d]));
    for (level, &d) in idx.iter().enumerate() {
        x[d] += Dual4::seed(0.0, level);
    }
    (x, (1u32 << idx.len()) - 1)
}

/// One Jet variable per kernel argument.
fn seed1(x: f64) -> Jet1x4 {
    Jet1x4::variable(x, 0)
}

fn seed2(x: [f64; 2]) -> [Jet2x4; 2] {
    [Jet2x4::variable(x[0], 0), Jet2x4::variable(x[1], 1)]
}

fn seed3(x: [f64; 3]) -> [Jet3x4; 3] {
    [
        Jet3x4::variable(x[0], 0),
        Jet3x4::variable(x[1], 1),
        Jet3x4::variable(x[2], 2),
    ]
}

fn never(_: &[usize]) -> bool {
    false
}

// ---------------------------------------------------------------------------
// Gate family (a)/(b): src/formula/charge.rs
// ---------------------------------------------------------------------------

/// The first-order onsite charge switch: hand-written ladder to THIRD order
/// (`d3switch_first_order_dq`, compared directly at 1e-12), order 4 by
/// Richardson of that third derivative.
#[test]
fn charge_first_order_switch() {
    let (q0, kdis, kx, ks) = (0.37, 1.6, 1.9, 0.55);
    let ratios = RefCell::new(Vec::new());
    let gate = KernelGate::<1, 5> {
        name: "first_order_switch_core(q)",
        jet: first_order_switch_core(seed1(q0), kdis, kx, ks),
        hand: &|idx, t| {
            let q = q0 + t[0];
            match idx.len() {
                1 => Some(dswitch_first_order_core_dq(q, kdis, kx, ks)),
                2 => Some(d2switch_first_order_dq(q, kdis, kx, ks)),
                3 => Some(d3switch_first_order_dq(q, kdis, kx, ks)),
                _ => None,
            }
        },
        max_hand_order: 3,
        zero: &never,
        high: High::Richardson,
    };
    let report = gate.run(&ratios);
    let ratios = ratios.borrow();
    assert_ratio_window(gate.name, &ratios);
    report.print(&ratios);
    // The value itself against the production f64 path.
    let value = first_order_switch_core::<f64>(q0, kdis, kx, ks);
    assert_eq!(gate.jet.value().to_bits(), value.to_bits());
}

/// AES error-function damping, EEQ-BC pair capacitance and the BOCORR kernel:
/// the three `erf`/`erfc` radial kernels of the generic charge value paths.
#[test]
fn charge_and_bocorr_radial_kernels() {
    let ratios = RefCell::new(Vec::new());

    let (r_aes, r0_aes, k_aes, s_aes) = (2.4, 3.1, 1.35, 0.8);
    let aes = KernelGate::<1, 5> {
        name: "aes_damping(r)",
        jet: aes_damping(seed1(r_aes), r0_aes, k_aes, s_aes),
        hand: &|idx, t| {
            let r = r_aes + t[0];
            match idx.len() {
                1 => Some(aes_damping_deriv_r(r, r0_aes, k_aes, s_aes)),
                2 => Some(aes_damping_deriv2_r(r, r0_aes, k_aes, s_aes)),
                _ => None,
            }
        },
        max_hand_order: 2,
        zero: &never,
        high: High::Richardson,
    };
    let report = aes.run(&ratios);
    report.print(&[]);

    let (r_c, r0_c, scale_c, cap_a, cap_b) = (2.0, 2.6, 1.4, 1.1, 0.8);
    let cpair = KernelGate::<1, 5> {
        name: "eeqbc_cpair(r)",
        jet: eeqbc_cpair(seed1(r_c), r0_c, scale_c, cap_a, cap_b),
        hand: &|idx, t| {
            let r = r_c + t[0];
            // Only the FIRST radial derivative exists by hand for this kernel,
            // so orders 2, 3 and 4 sit at Richardson depth 1, 2 and 3.
            (idx.len() == 1).then(|| eeqbc_dcpair_dr(r, r0_c, scale_c, cap_a, cap_b))
        },
        max_hand_order: 1,
        zero: &never,
        high: High::Richardson,
    };
    let report = cpair.run(&ratios);
    report.print(&[]);

    let (r_b, r0_b, d_b, coeff_b, s_b) = (2.9, 2.2, 3.4, 0.72, 2.1);
    let bocorr = KernelGate::<1, 5> {
        name: "gbocorr_kernel(r)",
        jet: gbocorr_kernel(seed1(r_b), r0_b, d_b, coeff_b, s_b),
        hand: &|idx, t| {
            let r = r_b + t[0];
            match idx.len() {
                1 => Some(gbocorr_kernel_deriv_r(r, r0_b, d_b, coeff_b, s_b)),
                2 => Some(gbocorr_kernel_deriv2_r(r, r0_b, d_b, coeff_b, s_b)),
                _ => None,
            }
        },
        max_hand_order: 2,
        zero: &never,
        high: High::Richardson,
    };
    let report = bocorr.run(&ratios);
    let ratios = ratios.borrow();
    assert_ratio_window("radial erf kernels", &ratios);
    report.print(&ratios);
}

/// The `γ4` onsite family: `e_fourth` with `v_fourth`/`h_fourth` as its
/// hand-written first/second derivatives, orders 3–4 against the cross engine
/// (see the module note on exact polynomials).
#[test]
fn charge_fourth_order_onsite() {
    let (q0, gamma4) = (0.63, 0.42);
    let ratios = RefCell::new(Vec::new());
    let cross = |idx: &[usize]| {
        let (x, mask) = dual_seed(&[q0], idx);
        e_fourth(x[0], gamma4).component(mask)
    };
    let gate = KernelGate::<1, 5> {
        name: "e_fourth(q)",
        jet: e_fourth(seed1(q0), gamma4),
        hand: &|idx, t| {
            let q = q0 + t[0];
            match idx.len() {
                1 => Some(v_fourth(q, gamma4)),
                2 => Some(h_fourth(q, gamma4)),
                _ => None,
            }
        },
        max_hand_order: 2,
        zero: &never,
        high: High::Cross(&cross),
    };
    let report = gate.run(&ratios);
    report.print(&[]);

    // `v_fourth` and `h_fourth` are themselves the generic charge value paths value kernels: their own
    // Jets must reproduce the ladder one step shifted.
    let v_jet = v_fourth(seed1(q0), gamma4);
    let h_jet = h_fourth(seed1(q0), gamma4);
    let mut extra = Report::new("v_fourth/h_fourth(q)");
    extra.check(
        "gate-a order-1 vs hand-written derivative",
        "dv/dq",
        v_jet.derivative(&[1]).expect("order 1"),
        h_fourth(q0, gamma4),
        1.0e-12,
    );
    extra.check(
        "gate-a order-2 vs hand-written derivative",
        "d2v/dq2",
        v_jet.derivative(&[2]).expect("order 2"),
        gamma4 * q0,
        1.0e-12,
    );
    extra.check(
        "gate-a order-1 vs hand-written derivative",
        "dh/dq",
        h_jet.derivative(&[1]).expect("order 1"),
        gamma4 * q0,
        1.0e-12,
    );
    extra.check(
        "gate-a order-2 vs hand-written derivative",
        "d2h/dq2",
        h_jet.derivative(&[2]).expect("order 2"),
        gamma4,
        1.0e-12,
    );
    extra.print(&[]);
    assert!(
        ratios.borrow().is_empty(),
        "the γ4 family needs no FD at all"
    );
}

/// The two D4 descriptor kernels as they appear in BOTH modules
/// (`formula::charge` and `formula::d4srev::model` carry the same bodies), with
/// the tanh `ζ`'s hand-written THIRD derivative compared directly.
#[test]
fn d4_descriptor_kernels() {
    let ratios = RefCell::new(Vec::new());
    let (cn0, cnref, width) = (2.3, 1.7, 4.0);
    for (name, jet) in [
        (
            "charge::d4_weight_cn(CN)",
            charge_weight_cn(seed1(cn0), cnref, width),
        ),
        (
            "d4srev::d4_weight_cn(CN)",
            d4srev_weight_cn(seed1(cn0), cnref, width),
        ),
    ] {
        let gate = KernelGate::<1, 5> {
            name,
            jet,
            hand: &|idx, t| {
                let cn = cn0 + t[0];
                match idx.len() {
                    1 => Some(d4_dweight_cn_dcn(cn, cnref, width)),
                    2 => Some(d4_d2weight_cn_dcn2(cn, cnref, width)),
                    _ => None,
                }
            },
            max_hand_order: 2,
            zero: &never,
            high: High::Richardson,
        };
        gate.run(&ratios).print(&[]);
    }

    let (q0, xref, a0, a1, x0, k) = (0.31, -0.15, 1.0, 0.55, -0.1, 1.7);
    for (name, jet) in [
        (
            "charge::d4_zeta_tanh(q)",
            charge_zeta_tanh(seed1(q0), xref, a0, a1, x0, k),
        ),
        (
            "d4srev::d4_zeta_tanh(q)",
            d4srev_zeta_tanh(seed1(q0), xref, a0, a1, x0, k),
        ),
    ] {
        let gate = KernelGate::<1, 5> {
            name,
            jet,
            hand: &|idx, t| {
                let q = q0 + t[0];
                match idx.len() {
                    1 => Some(d4_dzeta_tanh_dx(q, xref, a0, a1, x0, k)),
                    2 => Some(d4_d2zeta_tanh_dx2(q, xref, a0, a1, x0, k)),
                    3 => Some(d4_d3zeta_tanh_dx3(q, xref, a0, a1, x0, k)),
                    _ => None,
                }
            },
            max_hand_order: 3,
            zero: &never,
            high: High::Richardson,
        };
        gate.run(&ratios).print(&[]);
    }

    let ratios = ratios.borrow();
    assert_ratio_window("D4 descriptor kernels", &ratios);
    println!(
        "RATIO[D4 descriptor kernels] {} arbitrations, all inside [3.5, 4.5]",
        ratios.len()
    );
}

// ---------------------------------------------------------------------------
// A compliance review: the first Jet slice γ2 leg
// ---------------------------------------------------------------------------

/// The S2-genericized `gxtb_effective_coulomb_gamma` over the FULL
/// `(r, η_i, η_j)` variable set against the hand-written
/// `gxtb_effective_coulomb_gamma_second_derivatives` (all six second
/// derivatives and, through the `η_i ↔ η_j` symmetry of the harmonic average,
/// both first `η` derivatives), plus `gxtb_effective_coulomb_eta` against
/// `gxtb_effective_coulomb_eta_deriv2_cn`. Orders 3–4 by Richardson.
#[test]
fn gamma2_derivative_gate() {
    let ratios = RefCell::new(Vec::new());

    let (r0, eta_i0, eta_j0, gexp) = (4.2, 0.44, 0.37, 2.0);
    let base = [r0, eta_i0, eta_j0];
    let seeded = seed3(base);
    let gamma_gate = KernelGate::<3, 35> {
        name: "gxtb_effective_coulomb_gamma(r, eta_i, eta_j)",
        jet: gxtb_effective_coulomb_gamma(seeded[0], seeded[1], seeded[2], gexp),
        hand: &|idx, t| {
            let (r, ei, ej) = (r0 + t[0], eta_i0 + t[1], eta_j0 + t[2]);
            match idx {
                [0] => Some(gxtb_effective_coulomb_gamma_deriv_r(r, ei, ej, gexp)),
                [1] => Some(gxtb_effective_coulomb_gamma_deriv_eta_i(r, ei, ej, gexp)),
                // γ depends on (η_i, η_j) only through the SYMMETRIC harmonic
                // average, so ∂γ/∂η_j is the same routine with the two
                // hardnesses exchanged.
                [2] => Some(gxtb_effective_coulomb_gamma_deriv_eta_i(r, ej, ei, gexp)),
                [a, b] => {
                    let d2 = gxtb_effective_coulomb_gamma_second_derivatives(r, ei, ej, gexp);
                    Some(match (a, b) {
                        (0, 0) => d2.d2_dr2,
                        (0, 1) => d2.d2_dr_deta_i,
                        (0, 2) => d2.d2_dr_deta_j,
                        (1, 1) => d2.d2_deta_i2,
                        (1, 2) => d2.d2_deta_i_deta_j,
                        _ => d2.d2_deta_j2,
                    })
                }
                _ => None,
            }
        },
        max_hand_order: 2,
        zero: &never,
        high: High::Richardson,
    };
    let report = gamma_gate.run(&ratios);
    report.print(&[]);
    // The Jet value is the production kernel value, bit for bit.
    assert_eq!(
        gamma_gate.jet.value().to_bits(),
        gxtb_effective_coulomb_gamma::<f64>(r0, eta_i0, eta_j0, gexp).to_bits()
    );

    let (u_shell, kcn, cn0) = (0.42, 0.31, 3.4);
    let eta_gate = KernelGate::<1, 5> {
        name: "gxtb_effective_coulomb_eta(CN)",
        jet: gxtb_effective_coulomb_eta(u_shell, kcn, seed1(cn0)),
        hand: &|idx, t| {
            let cn = cn0 + t[0];
            match idx.len() {
                1 => Some(gxtb_effective_coulomb_eta_deriv_cn(u_shell, kcn, cn)),
                2 => Some(gxtb_effective_coulomb_eta_deriv2_cn(u_shell, kcn, cn)),
                _ => None,
            }
        },
        max_hand_order: 2,
        zero: &never,
        high: High::Richardson,
    };
    let report = eta_gate.run(&ratios);
    let ratios = ratios.borrow();
    assert_ratio_window("a compliance review", &ratios);
    report.print(&ratios);
    assert!(
        ratios.len() >= 20,
        "the γ2-leg gate must exercise the Richardson ladder, got {} arbitrations",
        ratios.len()
    );
}

/// Gate (f): the `γ2` kernel as a `Jet3x4` in the pair VECTOR against the
/// design §1.4(a) radial tensor `f_α = γ' u_α`,
/// `f_αβ = γ'' u_α u_β + γ' (δ_αβ − u_α u_β)/ρ` built from the hand-written
/// radial derivatives (1e-13, orders ≤ 2).
#[test]
fn gamma2_radial_closed_form() {
    let (eta_i, eta_j, gexp) = (0.44, 0.37, 2.0);
    let mut report = Report::new("gxtb_effective_coulomb_gamma radial tensor");
    let mut points = 0usize;
    for &v in &[
        [2.1, -1.3, 0.9],
        [3.4, 0.7, -2.2],
        [-1.1, 2.6, 1.8],
        [0.4, -0.3, 4.1],
        [-2.7, -1.9, -0.6],
    ] {
        let rho = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
        let u: [f64; 3] = std::array::from_fn(|a| v[a] / rho);
        let p: [[f64; 3]; 3] = std::array::from_fn(|a| {
            std::array::from_fn(|b| (if a == b { 1.0 } else { 0.0 }) - u[a] * u[b])
        });
        let d1 = gxtb_effective_coulomb_gamma_deriv_r(rho, eta_i, eta_j, gexp);
        let d2 = gxtb_effective_coulomb_gamma_deriv2_r(rho, eta_i, eta_j, gexp);

        let seeded = seed3(v);
        let jet_rho =
            (seeded[0] * seeded[0] + seeded[1] * seeded[1] + seeded[2] * seeded[2]).sqrt();
        let gamma = gxtb_effective_coulomb_gamma(
            jet_rho,
            Jet3x4::constant(eta_i),
            Jet3x4::constant(eta_j),
            gexp,
        );
        assert!(
            (gamma.value() - gxtb_effective_coulomb_gamma::<f64>(rho, eta_i, eta_j, gexp)).abs()
                <= 1.0e-15,
            "value drift in the radial gate"
        );
        for a in 0..3 {
            let mut alpha = [0u8; 3];
            alpha[a] += 1;
            report.check(
                "gate-f order-1 vs the design §1.4(a) radial tensor",
                &format!("d/dr_{a} at v = {v:?}"),
                gamma.derivative(&alpha).expect("order 1"),
                d1 * u[a],
                1.0e-13,
            );
            for b in 0..3 {
                let mut alpha = [0u8; 3];
                alpha[a] += 1;
                alpha[b] += 1;
                report.check(
                    "gate-f order-2 vs the design §1.4(a) radial tensor",
                    &format!("d2/dr_{a}dr_{b} at v = {v:?}"),
                    gamma.derivative(&alpha).expect("order 2"),
                    d2 * u[a] * u[b] + d1 * p[a][b] / rho,
                    1.0e-13,
                );
            }
        }
        points += 1;
    }
    assert_eq!(points, 5, "the radial gate must run every fixture point");
    report.print(&[]);
}

// ---------------------------------------------------------------------------
// Gate family (a)/(b): src/formula/thirdorder.rs
// ---------------------------------------------------------------------------

/// The offsite `γ3` kernel (radial ladder to second order) and the V140
/// two-body `τ3(r, h)` with its COMPLETE hand-written `(r, h)` second-order
/// set; plus the onsite forms, whose high orders are exact polynomials.
#[test]
fn thirdorder_kernels() {
    let ratios = RefCell::new(Vec::new());

    let (r_g, ui, uj, k3, kx) = (3.3, 0.44, 0.37, 0.9, 1.1);
    let gamma3 = KernelGate::<1, 5> {
        name: "gamma3_offsite(r)",
        jet: gamma3_offsite(
            seed1(r_g),
            Jet1x4::constant(ui),
            Jet1x4::constant(uj),
            k3,
            kx,
        ),
        hand: &|idx, t| {
            let r = r_g + t[0];
            match idx.len() {
                1 => Some(gamma3_offsite_deriv_r(r, ui, uj, k3, kx)),
                2 => Some(gamma3_offsite_deriv2_r(r, ui, uj, k3, kx)),
                _ => None,
            }
        },
        max_hand_order: 2,
        zero: &never,
        high: High::Richardson,
    };
    gamma3.run(&ratios).print(&[]);

    let (r_t, h_t) = (2.5, 0.5);
    let seeded = seed2([r_t, h_t]);
    let tau3 = KernelGate::<2, 15> {
        name: "tau3_offsite_value(r, h)",
        jet: tau3_offsite_value(seeded[0], seeded[1]),
        hand: &|idx, t| {
            let (r, h) = (r_t + t[0], h_t + t[1]);
            match idx {
                [0] => Some(tau3_offsite_deriv_r_h(r, h)),
                [1] => Some(tau3_offsite_deriv_h(r, h)),
                [0, 0] => Some(tau3_offsite_deriv2_r_h(r, h)),
                [0, 1] => Some(tau3_offsite_deriv_r_deriv_h(r, h)),
                [1, 1] => Some(tau3_offsite_deriv2_h(r, h)),
                _ => None,
            }
        },
        max_hand_order: 2,
        zero: &never,
        high: High::Richardson,
    };
    tau3.run(&ratios).print(&[]);

    // `tau3_onsite_value(h) = −C h²` is exactly quadratic: orders 3 and 4
    // vanish identically.
    let tau_on = KernelGate::<1, 5> {
        name: "tau3_onsite_value(h)",
        jet: tau3_onsite_value(seed1(h_t)),
        hand: &|idx, t| {
            let h = h_t + t[0];
            match idx.len() {
                1 => Some(tau3_onsite_deriv_h(h)),
                2 => Some(tau3_onsite_deriv2_h(h)),
                _ => None,
            }
        },
        max_hand_order: 2,
        zero: &|idx| idx.len() >= 3,
        high: High::Richardson,
    };
    tau_on.run(&ratios).print(&[]);

    // `third_order_onsite_energy(q) = γ₃q³/3` is exactly cubic: its
    // hand-written second derivative `2γ₃q` is LINEAR, so its central
    // difference is exact and the arbitration refuses a 0/0 ratio; order 3 is
    // gated against the cross engine and order 4 vanishes identically.
    let (q_on, g3_on) = (0.37, 0.6);
    let cross = |idx: &[usize]| {
        let (x, mask) = dual_seed(&[q_on], idx);
        third_order_onsite_energy(x[0], g3_on).component(mask)
    };
    let onsite = KernelGate::<1, 5> {
        name: "third_order_onsite_energy(q)",
        jet: third_order_onsite_energy(seed1(q_on), g3_on),
        hand: &|idx, t| {
            let q = q_on + t[0];
            match idx.len() {
                1 => Some(third_order_onsite_potential(q, g3_on)),
                2 => Some(third_order_onsite_potential_deriv(q, g3_on)),
                _ => None,
            }
        },
        max_hand_order: 2,
        zero: &|idx| idx.len() >= 4,
        high: High::Cross(&cross),
    };
    onsite.run(&ratios).print(&[]);

    let ratios = ratios.borrow();
    assert_ratio_window("third-order kernels", &ratios);
    println!(
        "RATIO[third-order kernels] {} arbitrations, all inside [3.5, 4.5]",
        ratios.len()
    );
}

// ---------------------------------------------------------------------------
// Gate family (a)/(b)/(d): src/formula/d4srev/model.rs
// ---------------------------------------------------------------------------

/// A two-state reference table with multi-Gaussian counts and a non-trivial
/// partner width factor (the shape `model.rs`'s own pairwise tests use), so the
/// CN quotient, the `ζ` charge scaling and the normalization are all genuinely
/// exercised.
///
/// # Why the two states carry DIFFERENT tanh parameters
/// With a shared `(a0, a1, x0, k)` the tanh numerator `a0 + a1 tanh(x0+kq)` is
/// the same for every reference state and only the constant denominators
/// differ, so the charge dependence **cancels exactly** out of the NORMALIZED
/// weight `W^A = w^A/Σ_C w^C` and every `∂/∂q` is identically zero — a
/// structurally vacuous gate, which the non-vacuity floor caught. Giving the
/// states distinct `(a1, x0, k)` (and distinct `cn_width`) keeps the charge
/// leg alive.
fn reference_table(partner_z: u8) -> D4ElementReferenceTable {
    let mut pair_weight_factors = [0.0; 118];
    pair_weight_factors[(partner_z - 1) as usize] = 5.0;
    let state = |cn: f64, charge: f64, pol: Vec<f64>, gc: usize, weight: D4TanhParameters| {
        D4ReferenceState {
            cn,
            charge,
            polarizability: pol,
            r4r2: 3.1,
            weight,
            gaussian_count: gc,
        }
    };
    D4ElementReferenceTable {
        atomic_number: 6,
        effective_charge: 4.0,
        hardness: 0.5,
        pair_weight_factors,
        states: vec![
            state(
                0.6,
                0.10,
                vec![1.3, 0.8, 0.35, 0.12],
                3,
                D4TanhParameters {
                    cn_width: 2.4,
                    a0: 1.0,
                    a1: 0.55,
                    x0: -0.1,
                    k: 1.7,
                },
            ),
            state(
                2.4,
                -0.20,
                vec![1.0, 0.6, 0.25, 0.08],
                2,
                D4TanhParameters {
                    cn_width: 3.7,
                    a0: 1.0,
                    a1: 0.31,
                    x0: 0.35,
                    k: 2.3,
                },
            ),
        ],
    }
}

/// The gate base point for the D4 reference-weight kernels.
///
/// `CN = 1.15` sits deliberately OFF the midpoint `1.5` of the two reference
/// CNs: at the symmetric point `∂²W/∂CN²` is an almost exact cancellation of
/// `O(1)` quotient-rule terms, so the hand-written routine's own round-off
/// (~1e-14 absolute) is a 2e-12 RELATIVE error and the 1e-12 gate would be
/// measuring the reference's conditioning rather than the Jet.
const D4_WEIGHT_BASE: [f64; 2] = [1.15, 0.13];

/// Gate (d): `Σ_A W^A = 1` on EVERY Taylor coefficient of the Jet — value `1`,
/// every higher coefficient `0`.
///
/// The zero is asserted relative to the SUP-NORM of the per-state weight Jets,
/// `max_A max_β |c_β^A|`, because that is the magnitude the `f64` round-off of
/// the whole computation is proportional to: the pairwise Gaussians reach
/// widths of `3 × 5 = 15`, so an individual state's fourth-order Taylor
/// coefficient in `CN` is `O(10)`, and an ABSOLUTE `1e-13` on their sum would
/// be asking `f64` for fifteen digits of cancellation. Two non-vacuity guards
/// keep this from becoming a free pass: the sup-norm must clear the floor, and
/// at least one DERIVATIVE coefficient must be large, so the identity is a real
/// cancellation of varying quantities and not a sum of constants.
///
/// Multi-indices where every state's coefficient is exactly zero (the
/// charge-scaling-free pairwise weights carry no `q` dependence at all) are
/// counted as structural and skipped.
fn normalization_identity(name: &str, weights: &[Jet2x4]) {
    let mut sum = Jet2x4::constant(0.0);
    for w in weights {
        sum += *w;
    }
    assert!(
        (sum.value() - 1.0).abs() <= 1.0e-13,
        "{name} = {} at the base point, not 1",
        sum.value()
    );
    let sup_norm = weights
        .iter()
        .flat_map(|w| w.taylor_coefficients().iter())
        .fold(0.0_f64, |m, c| m.max(c.abs()));
    let derivative_norm = weights
        .iter()
        .flat_map(|w| w.taylor_coefficients().iter().skip(1))
        .fold(0.0_f64, |m, c| m.max(c.abs()));
    assert!(
        sup_norm > NON_VACUITY_FLOOR,
        "{name}: the weight Jets' sup-norm {sup_norm:e} is below the non-vacuity floor"
    );
    assert!(
        derivative_norm > 1.0e-3,
        "{name}: the largest per-state DERIVATIVE coefficient is only {derivative_norm:e}; the \
         identity would be the trivial sum of constants"
    );
    let mut worst_absolute = 0.0_f64;
    let mut checked = 0usize;
    let mut structural = 0usize;
    for alpha in Jet2x4::MULTI_INDEX {
        if alpha == [0, 0] {
            continue;
        }
        let coefficient = sum.taylor(&alpha).expect("|alpha| <= 4");
        let per_state = weights
            .iter()
            .map(|w| w.taylor(&alpha).expect("|alpha| <= 4").abs())
            .fold(0.0_f64, f64::max);
        if per_state == 0.0 {
            assert_eq!(
                coefficient, 0.0,
                "{name}: every state's coefficient at {alpha:?} is exactly zero but the sum is \
                 {coefficient:e}"
            );
            structural += 1;
            continue;
        }
        assert!(
            coefficient.abs() <= 1.0e-13 * sup_norm,
            "{name}: Taylor coefficient {alpha:?} is {coefficient:e}, not zero to 1e-13 x the \
             weight sup-norm {sup_norm:e}"
        );
        worst_absolute = worst_absolute.max(coefficient.abs());
        checked += 1;
    }
    assert!(
        checked >= 4,
        "{name}: only {checked} coefficients were non-trivially checked"
    );
    println!(
        "WORST[gate-d normalization identity {name}] value err {:e}, higher coefficients \
         {worst_absolute:e} abs = {:e} x sup-norm {sup_norm:e} ({checked} checked, {structural} \
         structurally zero, largest derivative coefficient {derivative_norm:e})",
        (sum.value() - 1.0).abs(),
        worst_absolute / sup_norm
    );
}

/// The normalized D4 reference weights `W^A(CN, q)`: orders 1–2 against
/// `d4_reference_weights_second_derivatives`, orders 3–4 by Richardson, and
/// gate (d) — the normalization identity `Σ_A W^A = 1` on EVERY Taylor
/// coefficient.
#[test]
fn d4_reference_weight_values() {
    let table = reference_table(8);
    let ref_cn: Vec<f64> = table.states.iter().map(|s| s.cn).collect();
    let ref_q: Vec<f64> = table.states.iter().map(|s| s.charge).collect();
    let params: Vec<D4TanhParameters> = table.states.iter().map(|s| s.weight).collect();
    let [cn0, q0] = D4_WEIGHT_BASE;
    let ratios = RefCell::new(Vec::new());
    let seeded = seed2([cn0, q0]);
    let weights = d4_reference_weights_values(seeded[0], seeded[1], &ref_cn, &ref_q, &params);
    assert_eq!(
        weights.len(),
        2,
        "the fixture table has two reference states"
    );

    for (state, jet) in weights.iter().enumerate() {
        let gate = KernelGate::<2, 15> {
            name: "d4_reference_weights_values(CN, q)",
            jet: *jet,
            hand: &|idx, t| {
                let (cn, q) = (cn0 + t[0], q0 + t[1]);
                let d2 = d4_reference_weights_second_derivatives(cn, q, &ref_cn, &ref_q, &params);
                let entry = d2[state];
                match idx {
                    [0] => Some(entry.d_cn),
                    [1] => Some(entry.d_q),
                    [0, 0] => Some(entry.d_cn2),
                    [0, 1] => Some(entry.d_cndq),
                    [1, 1] => Some(entry.d_q2),
                    _ => None,
                }
            },
            max_hand_order: 2,
            zero: &never,
            high: High::Richardson,
        };
        gate.run(&ratios).print(&[]);
    }

    // Gate (d): the normalization identity on every Taylor coefficient.
    normalization_identity("Sum_A W^A (d4_reference_weights_values)", &weights);

    let ratios = ratios.borrow();
    assert_ratio_window("d4_reference_weights_values", &ratios);
    assert!(!ratios.is_empty(), "the weight gate made no arbitration");
}

/// The pairwise D4 reference weights: orders 1–2 against
/// `d4srev_pairwise_reference_weights_second_derivatives`, order 3 against the
/// hand-written `d4srev_pairwise_reference_weight_thirds` where it exists
/// (`∂³/∂q³` and `∂³/∂q²∂CN`), the rest by Richardson; plus gate (d) on the
/// charge-scaling-free variant, where `Σ_A W^A = 1` identically.
#[test]
fn d4srev_pairwise_reference_weight_values_jet() {
    let table = reference_table(8);
    let partner: u8 = 8;
    let [cn0, q0] = D4_WEIGHT_BASE;
    let ratios = RefCell::new(Vec::new());
    let seeded = seed2([cn0, q0]);
    let weights =
        d4srev_pairwise_reference_weight_values(seeded[0], seeded[1], &table, partner, true);
    assert_eq!(weights.len(), 2);

    for (state, jet) in weights.iter().enumerate() {
        let gate = KernelGate::<2, 15> {
            name: "d4srev_pairwise_reference_weight_values(CN, q)",
            jet: *jet,
            hand: &|idx, t| {
                let (cn, q) = (cn0 + t[0], q0 + t[1]);
                match idx {
                    [0] | [1] | [0, 0] | [0, 1] | [1, 1] => {
                        let d2 = d4srev_pairwise_reference_weights_second_derivatives(
                            cn, q, &table, partner,
                        );
                        let entry = d2[state];
                        Some(match idx {
                            [0] => entry.d_cn,
                            [1] => entry.d_q,
                            [0, 0] => entry.d_cn2,
                            [0, 1] => entry.d_cndq,
                            _ => entry.d_q2,
                        })
                    }
                    // The hand-written thirds cover the two multi-indices with
                    // at least two charge legs (the only ones the TD response
                    // needs); `∂³/∂CN³` and `∂³/∂CN²∂q` have no hand-written
                    // form and fall to Richardson.
                    [1, 1, 1] | [0, 1, 1] => {
                        let d3 = d4srev_pairwise_reference_weight_thirds(cn, q, &table, partner);
                        let entry = d3[state];
                        Some(if idx == [1, 1, 1] {
                            entry.d_q3
                        } else {
                            entry.d_q2cn
                        })
                    }
                    _ => None,
                }
            },
            max_hand_order: 3,
            zero: &never,
            high: High::Richardson,
        };
        gate.run(&ratios).print(&[]);
    }

    // Gate (d) on the CN-only weights: `Σ_A G^A = 1` identically.
    let cn_weights =
        d4srev_pairwise_reference_weight_values(seeded[0], seeded[1], &table, partner, false);
    normalization_identity("Sum_A G^A (d4srev_pairwise CN weights)", &cn_weights);

    let ratios = ratios.borrow();
    assert_ratio_window("d4srev pairwise weights", &ratios);
    assert!(!ratios.is_empty(), "the pairwise gate made no arbitration");
}

// ---------------------------------------------------------------------------
// Gate family (a)/(b)/(c): src/formula/d4srev/damping_energy.rs
// ---------------------------------------------------------------------------

fn srev_params() -> D4SRevParameters {
    let mut params = D4SRevParameters::default();
    // The shipped `a1` is 0, which would make `r0` independent of `rdamp`;
    // a non-zero slope exercises the whole `r0 = a1·rdamp + a2` chain.
    params.base.a1 = 0.11;
    params.base.a2 = 7.3;
    params
}

/// The screened two-body effective radius and the screened ATM edge damping:
/// order 1 against the hand-written `dreff_dr` and the production `Dual9`
/// gradient, orders 2–4 by Richardson.
#[test]
fn d4srev_screened_damping() {
    let params = srev_params();
    let ratios = RefCell::new(Vec::new());

    let (r0, rdamp) = (4.3, 3.1);
    let reff = KernelGate::<1, 5> {
        name: "d4_screened_effective_radius(r)",
        jet: d4_screened_effective_radius(seed1(r0), rdamp, params),
        hand: &|idx, t| {
            let r = r0 + t[0];
            (idx.len() == 1).then(|| d4_screened_damping(r, rdamp, params).dreff_dr)
        },
        max_hand_order: 1,
        zero: &never,
        high: High::Richardson,
    };
    reff.run(&ratios).print(&[]);

    // 1/r_eff: order 1 is `−r_eff′/r_eff²` from the same hand-written slope.
    let inv = KernelGate::<1, 5> {
        name: "d4_screened_inverse_radius(r)",
        jet: d4_screened_inverse_radius(seed1(r0), rdamp, params),
        hand: &|idx, t| {
            let r = r0 + t[0];
            (idx.len() == 1).then(|| {
                let damp = d4_screened_damping(r, rdamp, params);
                -damp.dreff_dr * damp.inv_reff * damp.inv_reff
            })
        },
        max_hand_order: 1,
        zero: &never,
        high: High::Richardson,
    };
    inv.run(&ratios).print(&[]);

    let edge = KernelGate::<1, 5> {
        name: "xtb_screened_edge_damping_value(r)",
        jet: xtb_screened_edge_damping_value(seed1(r0), rdamp, params),
        hand: &|idx, t| {
            let r = r0 + t[0];
            (idx.len() == 1)
                .then(|| xtb_screened_edge_damping(Dual9::variable(r, 0), rdamp, params).deriv[0])
        },
        max_hand_order: 1,
        zero: &never,
        high: High::Richardson,
    };
    let report = edge.run(&ratios);
    let ratios = ratios.borrow();
    assert_ratio_window("screened damping", &ratios);
    report.print(&ratios);
}

/// Three non-degenerate vertices of the ATM gate fixture.
fn atm_triangle() -> [[f64; 3]; 3] {
    [[0.0, 0.0, 0.0], [4.6, 0.31, -0.22], [1.4, 3.9, 1.1]]
}

/// Gate (c): the screened ATM triple energy as a `Jet` over the NINE Cartesian
/// vertex coordinates. Orders 1–2 read out the WHOLE 9-vector gradient and the
/// WHOLE 9×9 Hessian and compare them with the closed-form `Trio2` route
/// `xtb_screened_atm_triple_geometry_hessian` (1e-12); orders 3–4 use a
/// four-direction `Jet4x4` against Richardson of the same Hessian.
#[test]
fn d4srev_atm_triple_energy_jet() {
    let params = srev_params();
    let pos = atm_triangle();
    let (c9, c_ij, c_jk, c_ik) = (-3.7, 3.2, 3.6, 2.9);
    let reference = xtb_screened_atm_triple_geometry_hessian(
        pos[0], pos[1], pos[2], c9, c_ij, c_jk, c_ik, params, 1.0e-4,
    );
    let dual = xtb_screened_atm_energy_dual(pos[0], pos[1], pos[2], c9, c_ij, c_jk, c_ik, params);

    // Orders 0-2: a Jet over the nine coordinates themselves.
    type Jet9x2 = Jet<9, 2, 55>;
    let seeded: [[Jet9x2; 3]; 3] = std::array::from_fn(|atom| {
        std::array::from_fn(|axis| Jet9x2::variable(pos[atom][axis], 3 * atom + axis))
    });
    let jet = xtb_screened_atm_energy_value(
        seeded[0], seeded[1], seeded[2], c9, c_ij, c_jk, c_ik, params,
    );
    let mut report = Report::new("xtb_screened_atm_energy_value(9 coordinates)");
    assert_eq!(
        jet.value().to_bits(),
        dual.energy.to_bits(),
        "the Jet value must be the production Dual9 energy bit for bit"
    );
    report.check(
        "gate-c order-0 vs the Trio2 geometry-Hessian route",
        "E",
        jet.value(),
        reference.energy,
        1.0e-13,
    );
    for a in 0..9 {
        let mut alpha = [0u8; 9];
        alpha[a] += 1;
        report.check(
            "gate-c order-1 vs the closed-form ATM gradient",
            &format!("dE/dR_{a}"),
            jet.derivative(&alpha).expect("order 1"),
            reference.gradient[a],
            1.0e-12,
        );
        report.check(
            "gate-c order-1 vs the production Dual9 gradient",
            &format!("dE/dR_{a}"),
            jet.derivative(&alpha).expect("order 1"),
            dual.gradient[a / 3][a % 3],
            1.0e-12,
        );
        for b in 0..9 {
            let mut alpha = [0u8; 9];
            alpha[a] += 1;
            alpha[b] += 1;
            report.check(
                "gate-c order-2 vs the closed-form ATM Hessian",
                &format!("d2E/dR_{a}dR_{b}"),
                jet.derivative(&alpha).expect("order 2"),
                reference.hessian[a][b],
                1.0e-12,
            );
        }
    }
    report.print(&[]);

    // Orders 3-4 along four seeded directions in the 9-dimensional coordinate
    // space (one per Jet variable), against Richardson of the closed-form
    // Hessian contracted with the direction tangents.
    let directions: [[f64; 9]; 4] = [
        [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
        [0.31, -0.22, 0.44, 0.17, 0.53, -0.28, -0.36, 0.19, 0.41],
    ];
    let configure = |t: &[f64; 4]| -> [[f64; 3]; 3] {
        std::array::from_fn(|atom| {
            std::array::from_fn(|axis| {
                let k = 3 * atom + axis;
                pos[atom][axis]
                    + t.iter()
                        .zip(directions.iter())
                        .map(|(td, v)| td * v[k])
                        .sum::<f64>()
            })
        })
    };
    let seeded4: [[Jet4x4; 3]; 3] = std::array::from_fn(|atom| {
        std::array::from_fn(|axis| {
            let k = 3 * atom + axis;
            let tangents: [f64; 4] = std::array::from_fn(|d| directions[d][k]);
            Jet4x4::seeded(pos[atom][axis], &tangents)
        })
    });
    let jet4 = xtb_screened_atm_energy_value(
        seeded4[0], seeded4[1], seeded4[2], c9, c_ij, c_jk, c_ik, params,
    );
    let ratios = RefCell::new(Vec::new());
    let gate = KernelGate::<4, 70> {
        name: "xtb_screened_atm_energy_value(4 directions)",
        jet: jet4,
        hand: &|idx, t| {
            if idx.len() > 2 {
                return None;
            }
            let p = configure(t);
            let h = xtb_screened_atm_triple_geometry_hessian(
                p[0], p[1], p[2], c9, c_ij, c_jk, c_ik, params, 1.0e-4,
            );
            Some(match idx {
                [a] => (0..9).map(|k| directions[*a][k] * h.gradient[k]).sum(),
                [a, b] => (0..9)
                    .map(|k| {
                        directions[*a][k]
                            * (0..9)
                                .map(|l| h.hessian[k][l] * directions[*b][l])
                                .sum::<f64>()
                    })
                    .sum(),
                _ => unreachable!("|idx| <= 2 was checked above"),
            })
        },
        max_hand_order: 2,
        zero: &never,
        high: High::Richardson,
    };
    let report = gate.run(&ratios);
    let ratios = ratios.borrow();
    assert_ratio_window("ATM triple directional", &ratios);
    report.print(&ratios);
}

// ---------------------------------------------------------------------------
// Gate family (a)/(b): src/formula/h0.rs
// ---------------------------------------------------------------------------

/// The H0 shell polynomial, the CN-linear shell level, and the composite EHT
/// prefactor `f(r, CN_a, CN_b)` against the hand-written
/// `eht_prefactor_second_derivatives`.
#[test]
fn h0_kernels() {
    let ratios = RefCell::new(Vec::new());

    let (es, ss, r0, crs) = (0.87, 1.23, 3.1, 4.4);
    let poly = KernelGate::<1, 5> {
        name: "shell_polynomial(r)",
        jet: shell_polynomial(es, ss, seed1(r0), crs),
        hand: &|idx, t| {
            let r = r0 + t[0];
            match idx.len() {
                1 => Some(shell_polynomial_deriv_r(es, ss, r, crs)),
                2 => Some(shell_polynomial_deriv2_r(es, ss, crs)),
                _ => None,
            }
        },
        max_hand_order: 2,
        // Quadratic in the distance.
        zero: &|idx| idx.len() >= 3,
        high: High::Richardson,
    };
    poly.run(&ratios).print(&[]);

    let (selfe, cn_shift, cn0) = (-0.62, 0.043, 3.4);
    let level = KernelGate::<1, 5> {
        name: "h0_shell_level(CN)",
        jet: h0_shell_level(selfe, cn_shift, seed1(cn0)),
        hand: &|idx, _t| (idx.len() == 1).then(|| h0_shell_level_deriv_cn(cn_shift)),
        max_hand_order: 1,
        // Linear in CN.
        zero: &|idx| idx.len() >= 2,
        high: High::Richardson,
    };
    level.run(&ratios).print(&[]);

    // The composite prefactor: levels from CN, polynomials from r.
    let (selfe_a, selfe_b) = (-0.62, -0.41);
    let (k_a, k_b) = (0.043, 0.037);
    let (es_a, ss_a, crs_a) = (0.87, 1.23, 4.4);
    let (es_b, ss_b, crs_b) = (0.64, 0.95, 4.4);
    let (cn_a0, cn_b0, wolfsberg) = (3.4, 2.1, 1.15);
    let prefactor = |r: Jet3x4, cn_a: Jet3x4, cn_b: Jet3x4| {
        eht_prefactor(
            h0_shell_level(selfe_a, k_a, cn_a),
            h0_shell_level(selfe_b, k_b, cn_b),
            wolfsberg,
            shell_polynomial(es_a, ss_a, r, crs_a),
            shell_polynomial(es_b, ss_b, r, crs_b),
        )
    };
    let seeded = seed3([r0, cn_a0, cn_b0]);
    let hand_hessian = |t: &[f64; 3]| {
        let (r, cn_a, cn_b) = (r0 + t[0], cn_a0 + t[1], cn_b0 + t[2]);
        eht_prefactor_second_derivatives(
            wolfsberg,
            h0_shell_level(selfe_a, k_a, cn_a),
            h0_shell_level(selfe_b, k_b, cn_b),
            k_a,
            k_b,
            shell_polynomial(es_a, ss_a, r, crs_a),
            shell_polynomial_deriv_r(es_a, ss_a, r, crs_a),
            shell_polynomial_deriv2_r(es_a, ss_a, crs_a),
            shell_polynomial(es_b, ss_b, r, crs_b),
            shell_polynomial_deriv_r(es_b, ss_b, r, crs_b),
            shell_polynomial_deriv2_r(es_b, ss_b, crs_b),
        )
    };
    // Orders above the hand-written ladder: the prefactor is QUARTIC in `r`
    // (a product of two quadratics) and LINEAR in each CN, so the deepest
    // hand-written derivative is a polynomial of degree ≤ 2 in `r` — exactly
    // the case the arbitration refuses. Cross engine.
    let cross = |idx: &[usize]| {
        let (x, mask) = dual_seed(&[r0, cn_a0, cn_b0], idx);
        eht_prefactor(
            h0_shell_level(selfe_a, k_a, x[1]),
            h0_shell_level(selfe_b, k_b, x[2]),
            wolfsberg,
            shell_polynomial(es_a, ss_a, x[0], crs_a),
            shell_polynomial(es_b, ss_b, x[0], crs_b),
        )
        .component(mask)
    };
    let gate = KernelGate::<3, 35> {
        name: "eht_prefactor(r, CN_a, CN_b)",
        jet: prefactor(seeded[0], seeded[1], seeded[2]),
        hand: &|idx, t| {
            let h = hand_hessian(t);
            match idx {
                [a] => Some(h.gradient[*a]),
                [a, b] => Some(h.hessian[*a][*b]),
                _ => None,
            }
        },
        max_hand_order: 2,
        // Second and higher order in either CN vanishes (levels are CN-linear
        // and the prefactor is linear in each level), and so does the mixed
        // CN_a-CN_b block.
        zero: &|idx| {
            let a = idx.iter().filter(|&&d| d == 1).count();
            let b = idx.iter().filter(|&&d| d == 2).count();
            a >= 2 || b >= 2 || (a >= 1 && b >= 1)
        },
        high: High::Cross(&cross),
    };
    let mut report = gate.run(&ratios);
    // The value against the hand-written prefactor routine's own value. These
    // two are deliberately NOT compared bit for bit: `eht_prefactor` associates
    // `((W·½)·(ε_a+ε_b))·P_a·P_b` while `eht_prefactor_second_derivatives`
    // forms `W·(½(ε_a+ε_b))·(P_a·P_b)`, which differ by one ULP. Bit identity
    // of `eht_prefactor` itself is gated against its VERBATIM pre-the generic charge value paths body in
    // `formula::h0::legacy`.
    report.check(
        "gate-a order-0 vs eht_prefactor_second_derivatives",
        "f",
        gate.jet.value(),
        hand_hessian(&[0.0; 3]).value,
        1.0e-15,
    );
    let ratios = ratios.borrow();
    assert_ratio_window("H0 kernels", &ratios);
    report.print(&ratios);
}

// ---------------------------------------------------------------------------
// Gate family (e): composite chains vs the nested Dual cross engine
// ---------------------------------------------------------------------------

/// Chain 1: the third-order shell kernels driven by `η(CN)` — the whole
/// `CN → η → (γ₃, τ₃)` composition of the generic charge value paths, written ONCE for every
/// [`Scalar`].
fn gamma3_tau3_chain<T: Scalar>(cn_i: T, cn_j: T, r: T) -> T
where
    f64: LhsOps<T>,
{
    let eta_i = gxtb_effective_coulomb_eta(0.42, 0.31, cn_i);
    let eta_j = gxtb_effective_coulomb_eta(0.37, 0.24, cn_j);
    let h = gamma3_onsite(eta_i, eta_j);
    gamma3_offsite(r, eta_i, eta_j, 0.9, 1.1) + tau3_offsite_value(r, h) + tau3_onsite_value(h)
}

/// Chain 2: the D4 `ζ·w` product folded through the Casimir–Polder integral —
/// `W^A(CN, q)` normalized, contracted with the reference polarizabilities and
/// integrated against a second atom's polarizability.
fn d4_zeta_weight_chain<T: Scalar>(
    cn: T,
    q: T,
    table: &D4ElementReferenceTable,
    frequencies: &[f64],
) -> T
where
    f64: LhsOps<T>,
{
    let ref_cn: Vec<f64> = table.states.iter().map(|s| s.cn).collect();
    let ref_q: Vec<f64> = table.states.iter().map(|s| s.charge).collect();
    let params: Vec<D4TanhParameters> = table.states.iter().map(|s| s.weight).collect();
    let weights = d4_reference_weights_values(cn, q, &ref_cn, &ref_q, &params);
    let alpha: Vec<T> = (0..frequencies.len())
        .map(|f| {
            let mut sum = T::from_f64(0.0);
            for (state, w) in table.states.iter().zip(weights.iter()) {
                sum += *w * state.polarizability[f];
            }
            sum
        })
        .collect();
    // The partner atom's polarizability is a fixed reference state, so the
    // integral is linear in the weighted alpha above.
    let partner: Vec<T> = (0..frequencies.len())
        .map(|f| T::from_f64(table.states[1].polarizability[f]))
        .collect();
    d4_dynamic_polarizability_integral(frequencies, &alpha, &partner)
        .expect("Casimir-Polder integral")
}

/// Gate (e): every mixed partial the four-direction `Jet4x4` carries against
/// the independent nested-`Dual` engine on the same two generic chains
/// (1e-13). Directions repeat a variable so genuine `∂⁴/∂x²∂y²` partials are
/// covered, not only multilinear ones.
#[test]
fn composite_chains_vs_nested_dual() {
    let mut report = Report::new("composite chains vs nested Dual");

    // Chain 1: directions (CN_i, CN_j, r, r).
    let (cn_i0, cn_j0, r0) = (3.4, 2.1, 2.5);
    let jet = gamma3_tau3_chain(
        Jet4x4::variable(cn_i0, 0),
        Jet4x4::variable(cn_j0, 1),
        Jet4x4::seeded(r0, &[0.0, 0.0, 1.0, 1.0]),
    );
    let dual = gamma3_tau3_chain(
        <Dual4 as Scalar>::from_f64(cn_i0) + Dual4::seed(0.0, 0),
        <Dual4 as Scalar>::from_f64(cn_j0) + Dual4::seed(0.0, 1),
        <Dual4 as Scalar>::from_f64(r0) + Dual4::seed(0.0, 2) + Dual4::seed(0.0, 3),
    );
    assert!(
        (jet.value() - dual.component(0)).abs() <= 1.0e-15 * jet.value().abs(),
        "chain 1 value mismatch between the two engines"
    );
    // Scale: the largest component of the whole 16-partial set. A small mixed
    // partial of a chain whose intermediates are O(1) cannot be compared to
    // 1e-13 RELATIVE to itself — that would measure the cancellation between
    // two independent engines, not their agreement.
    let scale = (0..16u32)
        .map(|mask| dual.component(mask).abs())
        .fold(0.0_f64, f64::max);
    for mask in 1..16u32 {
        let alpha: [u8; 4] = std::array::from_fn(|d| ((mask >> d) & 1) as u8);
        report.check_scaled(
            "gate-e gamma3/tau3 with eta(CN) vs nested Dual",
            &format!("alpha = {alpha:?}"),
            jet.derivative(&alpha).expect("subset"),
            dual.component(mask),
            1.0e-13,
            dual.component(mask).abs().max(scale),
        );
    }

    // Chain 2: directions (CN, CN, q, q).
    let table = reference_table(8);
    let frequencies = [0.0, 0.28, 0.9, 2.4];
    let [cn0, q0] = D4_WEIGHT_BASE;
    let jet = d4_zeta_weight_chain(
        Jet4x4::seeded(cn0, &[1.0, 1.0, 0.0, 0.0]),
        Jet4x4::seeded(q0, &[0.0, 0.0, 1.0, 1.0]),
        &table,
        &frequencies,
    );
    let dual = d4_zeta_weight_chain(
        <Dual4 as Scalar>::from_f64(cn0) + Dual4::seed(0.0, 0) + Dual4::seed(0.0, 1),
        <Dual4 as Scalar>::from_f64(q0) + Dual4::seed(0.0, 2) + Dual4::seed(0.0, 3),
        &table,
        &frequencies,
    );
    assert!(
        (jet.value() - dual.component(0)).abs() <= 1.0e-15 * jet.value().abs(),
        "chain 2 value mismatch between the two engines"
    );
    // Scale: the largest component of the whole 16-partial set. A small mixed
    // partial of a chain whose intermediates are O(1) cannot be compared to
    // 1e-13 RELATIVE to itself — that would measure the cancellation between
    // two independent engines, not their agreement.
    let scale = (0..16u32)
        .map(|mask| dual.component(mask).abs())
        .fold(0.0_f64, f64::max);
    for mask in 1..16u32 {
        let alpha: [u8; 4] = std::array::from_fn(|d| ((mask >> d) & 1) as u8);
        report.check_scaled(
            "gate-e D4 zeta*w product vs nested Dual",
            &format!("alpha = {alpha:?}"),
            jet.derivative(&alpha).expect("subset"),
            dual.component(mask),
            1.0e-13,
            dual.component(mask).abs().max(scale),
        );
    }
    report.print(&[]);
}
