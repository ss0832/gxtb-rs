// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Arbitrary-order response (design §4b) gates on the public surface: the arbitrary-order
//! Taylor-mode CPSCF against the hand-written first-, second-, third- and
//! fourth-order machinery, stationarity, Richardson-arbitrated finite
//! differences, the convergence-report policy and the typed refusals.
//!
//! Every comparison is written `assert!(err <= tol)` (NaN fails) and every
//! measured number is printed, so the report can quote it.

use gxtb_rs::error::GxtbError;
use gxtb_rs::jet::richardson_arbitrated;
use gxtb_rs::molecule::{Atom, Molecule};
use gxtb_rs::periodic::Lattice;
use gxtb_rs::response::assembly_2np1::{
    AssemblyOptions, field_first_order_legs, restricted_system, second_order_pair_objects,
};
use gxtb_rs::response::hyperpolarizability::analytic_hyperpolarizability_with_options;
use gxtb_rs::response::perturbation::{PerturbationId, Provenance};
use gxtb_rs::response::polarizability::static_polarizability_and_response_with_config;
use gxtb_rs::response::second_order::{
    frozen_pair_objects, second_order_field_responses_from_state,
};
use gxtb_rs::response::solver::WARNING_PREFIX;
use gxtb_rs::response::{
    BetaOptions, GammaOptions, ResponseSolverConfig, TaylorResponse, TaylorResponseOptions,
    static_second_hyperpolarizability_with_options, taylor_response_from_state,
};
use gxtb_rs::{GeneratedScfOptions, GxtbCalculator, ParameterStore};
use std::time::Instant;

fn calculator() -> GxtbCalculator {
    GxtbCalculator::new(ParameterStore::from_path("data/parameters").expect("parameters"))
}

/// A DISTORTED water (bohr): no symmetry plane, no equal bond lengths, so
/// every mixed coefficient is non-trivial.
fn distorted_water() -> Molecule {
    Molecule::new(
        vec![
            Atom {
                atomic_number: 8,
                position: [0.031, -0.017, -0.121],
            },
            Atom {
                atomic_number: 1,
                position: [0.214, 1.611, 1.052],
            },
            Atom {
                atomic_number: 1,
                position: [-0.148, -1.372, 1.219],
            },
        ],
        0,
    )
    .expect("distorted water")
}

fn ch3_radical() -> Molecule {
    let atom = |z: u8, position: [f64; 3]| Atom {
        atomic_number: z,
        position,
    };
    Molecule::with_charge_and_multiplicity(
        vec![
            atom(6, [0.02, -0.01, 0.06]),
            atom(1, [2.05, 0.11, -0.04]),
            atom(1, [-1.00, 1.76, 0.02]),
            atom(1, [-1.06, -1.73, -0.01]),
        ],
        0,
        2,
    )
    .expect("CH3")
}

/// Tight SCF (the `second_order.rs` recipe): the gates difference nearly
/// equal responses, so the SCF noise must sit far below the signal.
fn tight_options() -> GeneratedScfOptions {
    let mut options = GeneratedScfOptions::default();
    options.include_derivative_buffers = false;
    options.scf.energy_tolerance = options.scf.energy_tolerance.min(1.0e-12);
    options.scf.density_tolerance = options.scf.density_tolerance.min(1.0e-10);
    options.scf.residual_tolerance = options.scf.residual_tolerance.min(1.0e-10);
    options
}

/// CG to 1e-12: the 2n+1 / 2n+2 gates read "a threshold derived from the CG
/// tolerance" (design §4b (iii)), and this is the tolerance they derive from.
const CG_TOLERANCE: f64 = 1.0e-12;

fn solver_config() -> ResponseSolverConfig {
    let mut config = ResponseSolverConfig::default();
    config.tolerance = CG_TOLERANCE;
    config
}

fn taylor_options() -> TaylorResponseOptions {
    TaylorResponseOptions {
        solver: solver_config(),
        assembly: AssemblyOptions::default(),
    }
}

fn fields(axes: &[usize]) -> Vec<PerturbationId> {
    axes.iter()
        .map(|&axis| PerturbationId::ElectricField { axis })
        .collect()
}

fn max_abs_difference(a: &gxtb_rs::matrix::Matrix, b: &gxtb_rs::matrix::Matrix) -> f64 {
    let mut worst = 0.0_f64;
    for r in 0..a.nrows() {
        for c in 0..a.ncols() {
            worst = worst.max((a[(r, c)] - b[(r, c)]).abs());
        }
    }
    worst
}

fn run(
    molecule: &Molecule,
    options: &GeneratedScfOptions,
    axes: &[usize],
    order: usize,
) -> TaylorResponse {
    let mut generated = calculator()
        .generate_scf_state(molecule, options.clone())
        .expect("SCF");
    taylor_response_from_state(
        &mut generated,
        options,
        &fields(axes),
        order,
        &taylor_options(),
    )
    .expect("arbitrary-order response")
}

// ---------------------------------------------------------------------------
// Gate (i): n = 1 against the first-order field solve (≤ 1e-12 relative)
// ---------------------------------------------------------------------------

#[test]
fn order_one_matches_the_first_order_field_response() {
    let options = tight_options();
    let molecule = distorted_water();
    let mut generated = calculator()
        .generate_scf_state(&molecule, options.clone())
        .expect("SCF");
    let (polarizability, first_order) =
        static_polarizability_and_response_with_config(&mut generated, &options, &solver_config())
            .expect("first-order field response");
    let u_reference = first_order
        .u_restricted
        .as_ref()
        .expect("restricted amplitudes");
    let started = Instant::now();
    let response = taylor_response_from_state(
        &mut generated,
        &options,
        &fields(&[0, 1, 2]),
        1,
        &taylor_options(),
    )
    .expect("arbitrary-order response n=1");
    let elapsed = started.elapsed();
    assert!(response.converged, "{:?}", response.warnings);
    assert_eq!(response.solve_count, 3);

    let mut worst_u = 0.0_f64;
    let mut worst_p = 0.0_f64;
    let mut identical = true;
    for k in 0..3 {
        let mut alpha = [0u8; 3];
        alpha[k] = 1;
        let u = response.rotation_derivative(&alpha).expect("U");
        let p = response.density_derivative(&alpha).expect("P");
        let scale_u = u_reference[k].max_abs();
        let scale_p = first_order.dp_dfield[k].max_abs();
        let du = max_abs_difference(&u, &u_reference[k]);
        let dp = max_abs_difference(&p, &first_order.dp_dfield[k]);
        identical &= du == 0.0;
        worst_u = worst_u.max(du / scale_u);
        worst_p = worst_p.max(dp / scale_p);
        // The order-1 energy is −μ_k; the Taylor E_1 must not depend on the
        // solved block at all (stationarity, gate (iv)).
        let order = response.order(&alpha).expect("order");
        eprintln!(
            "arbitrary-order response n=1 F({k}): |U − U_ref|/|U| = {:.3e} (bit-identical: {}), |P − P_ref|/|P| = \
             {:.3e}, E_1 = {:.9e}, stationarity defect {:.3e}, oo contribution {:.3e}",
            du / scale_u,
            du == 0.0,
            dp / scale_p,
            order.energy,
            order.stationarity_defect,
            order.normalization_energy
        );
        assert!(scale_u > 1.0e-3, "vacuous amplitude scale");
        assert!(order.stationarity_defect.abs() <= 1.0e-12 * order.energy.abs().max(1.0e-3));
        assert_eq!(
            order.normalization_energy, 0.0,
            "a field has U_oo = 0 at first order"
        );
    }
    eprintln!(
        "arbitrary-order response n=1 (D=3): worst U rel {worst_u:.3e}, worst P rel {worst_p:.3e}, all bit-identical: \
         {identical}; 3 solves in {elapsed:?} (polarizability path converged: {})",
        polarizability.converged
    );
    assert!(worst_u <= 1.0e-12, "U_1 vs first-order solve: {worst_u:e}");
    assert!(worst_p <= 1.0e-12, "P_1 vs dP/dF: {worst_p:e}");
}

// ---------------------------------------------------------------------------
// Gate (ii): n = 2 against the fixed-projector U^{(ab)} (≤ 1e-12)
// ---------------------------------------------------------------------------

#[test]
fn order_two_matches_the_fixed_projector_second_order_response() {
    let options = tight_options();
    let molecule = distorted_water();
    let mut generated = calculator()
        .generate_scf_state(&molecule, options.clone())
        .expect("SCF");
    let finished =
        second_order_field_responses_from_state(&mut generated, &options, &solver_config())
            .expect("second-order field response");
    assert!(finished.converged);
    let (propagator, system) = restricted_system(&generated).expect("system");
    let legs =
        field_first_order_legs(&mut generated, &options, &propagator, &finished).expect("legs");

    let started = Instant::now();
    let response = taylor_response_from_state(
        &mut generated,
        &options,
        &fields(&[0, 1, 2]),
        2,
        &taylor_options(),
    )
    .expect("arbitrary-order response n=2");
    let elapsed = started.elapsed();
    assert!(response.converged, "{:?}", response.warnings);
    assert_eq!(response.solve_count, 9);

    let occupied = propagator.occupied_indices();
    let virtuals = propagator.virtual_indices();
    let norb = propagator.num_orbitals();
    let (mut worst_vo, mut worst_oo, mut worst_p, mut worst_eps, mut worst_alpha) =
        (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
    for pair in &finished.pairs {
        let (a, b) = pair.axes;
        let mut alpha = [0u8; 3];
        alpha[a] += 1;
        alpha[b] += 1;
        let u = response.rotation_derivative(&alpha).expect("U^(ab)");
        let p = response.density_derivative(&alpha).expect("P^(ab)");
        let eps = response.multiplier_derivative(&alpha).expect("ε^(ab)");
        // The reference objects.
        let u_vo = pair
            .response
            .u_vo
            .to_ov_matrices(&system)
            .expect("vo")
            .remove(0);
        let frozen_pair = frozen_pair_objects(
            None,
            legs[a].id,
            legs[b].id,
            &legs[a].density,
            &legs[b].density,
        )
        .expect("frozen pair");
        let objects = second_order_pair_objects(
            &mut generated,
            &options,
            &propagator,
            &system,
            &legs[a],
            &legs[b],
            &frozen_pair,
            &pair.response,
        )
        .expect("pair objects");
        let mut dvo = 0.0_f64;
        let mut scale_vo = 0.0_f64;
        for &v in &virtuals {
            for &i in &occupied {
                dvo = dvo.max((u[(v, i)] - u_vo[(v, i)]).abs());
                scale_vo = scale_vo.max(u_vo[(v, i)].abs());
            }
        }
        let mut doo = 0.0_f64;
        let mut scale_oo = 0.0_f64;
        for (r, &i) in occupied.iter().enumerate() {
            for (c, &j) in occupied.iter().enumerate() {
                doo = doo.max((u[(i, j)] - pair.response.u_oo[(r, c)]).abs());
                scale_oo = scale_oo.max(pair.response.u_oo[(r, c)].abs());
            }
        }
        let dp = max_abs_difference(&p, &pair.response.p_ab) / pair.response.p_ab.max_abs();
        let deps =
            max_abs_difference(&eps, &objects.multiplier_mo) / objects.multiplier_mo.max_abs();
        // α_ab = −∂²E/∂F_a∂F_b against the polarizability of the same run.
        let e2 = response
            .energy_derivative(&alpha, &AssemblyOptions::default())
            .expect("E^(ab)");
        let alpha_ref = finished.polarizability.tensor[a][b];
        let dalpha = (-e2 - alpha_ref).abs() / alpha_ref.abs();
        eprintln!(
            "arbitrary-order response n=2 ({a},{b}): |U_vo − ref|/|U_vo| = {:.3e}, |U_oo − ref|/|U_oo| = {:.3e}, \
             |P − ref|/|P| = {dp:.3e}, |ε − ref|/|ε| = {deps:.3e}; −E^(ab) = {:.9e} vs α = \
             {alpha_ref:.9e} (rel {dalpha:.3e})",
            dvo / scale_vo,
            doo / scale_oo,
            -e2
        );
        assert!(scale_vo > 1.0e-3 && scale_oo > 1.0e-4, "vacuous scales");
        worst_vo = worst_vo.max(dvo / scale_vo);
        worst_oo = worst_oo.max(doo / scale_oo);
        worst_p = worst_p.max(dp);
        worst_eps = worst_eps.max(deps);
        worst_alpha = worst_alpha.max(dalpha);
        let _ = norb;
    }
    eprintln!(
        "arbitrary-order response n=2 (D=3): worst U_vo {worst_vo:.3e}, U_oo {worst_oo:.3e}, P {worst_p:.3e}, ε \
         {worst_eps:.3e}, α {worst_alpha:.3e}; 9 solves in {elapsed:?}"
    );
    assert!(worst_vo <= 1.0e-12, "U^(ab)_vo: {worst_vo:e}");
    assert!(worst_oo <= 1.0e-12, "U^(ab)_oo: {worst_oo:e}");
    assert!(worst_p <= 1.0e-12, "P^(ab): {worst_p:e}");
    assert!(worst_eps <= 1.0e-12, "ε^(ab): {worst_eps:e}");
    // α from the first-order densities vs −E^(ab) from the second-order
    // Taylor energy: two different objects, agreement limited by CG.
    assert!(worst_alpha <= 1.0e-9, "α vs −E^(ab): {worst_alpha:e}");
}

// ---------------------------------------------------------------------------
// Gate (iii): the 2n+1 and 2n+2 theorems as numerical gates
// ---------------------------------------------------------------------------

/// Direct Taylor `E^{(abc)}` (U carried to THIRD order) against the `2n+1`
/// assembly behind the analytic `β` (first-order U only): all 10 multisets of
/// three axes.
#[test]
fn direct_taylor_third_order_energy_equals_the_2np1_assembly() {
    let options = tight_options();
    let molecule = distorted_water();
    let beta = analytic_hyperpolarizability_with_options(
        &calculator(),
        &molecule,
        &options,
        &BetaOptions {
            solver: solver_config(),
            assembly: AssemblyOptions::default(),
        },
    )
    .expect("analytic β");
    assert!(beta.converged);
    let started = Instant::now();
    let response = run(&molecule, &options, &[0, 1, 2], 3);
    let elapsed = started.elapsed();
    assert!(response.converged, "{:?}", response.warnings);
    assert_eq!(response.solve_count, 19);
    let scale = beta
        .tensor
        .iter()
        .flatten()
        .flatten()
        .fold(0.0_f64, |m, v| m.max(v.abs()));
    let mut worst = 0.0_f64;
    for a in 0..3 {
        for b in a..3 {
            for c in b..3 {
                let mut alpha = [0u8; 3];
                alpha[a] += 1;
                alpha[b] += 1;
                alpha[c] += 1;
                let e3 = response
                    .energy_derivative(&alpha, &AssemblyOptions::default())
                    .expect("E^(abc)");
                // β = −∂³E/∂F³.
                let reference = -beta.tensor[a][b][c];
                let error = (e3 - reference).abs() / scale;
                eprintln!(
                    "arbitrary-order response 2n+1 gate ({a},{b},{c}) α = {alpha:?}: direct Taylor {e3:.10e} vs \
                     assembly {reference:.10e}, rel {error:.3e}"
                );
                worst = worst.max(error);
            }
        }
    }
    // Threshold derived from the CG tolerance: the direct-Taylor E_3 is
    // LINEAR in the order-2/3 amplitude errors (the assembly is stationary),
    // so 1e4 × CG_TOLERANCE relative to |β|.
    let threshold = 1.0e4 * CG_TOLERANCE;
    eprintln!(
        "arbitrary-order response 2n+1 gate: worst relative {worst:.3e} (threshold {threshold:.1e}, |β| = \
         {scale:.3e}); 19 solves in {elapsed:?}"
    );
    assert!(scale > 1.0, "vacuous β");
    assert!(worst <= threshold, "2n+1 gate: {worst:e}");
}

/// Direct Taylor `E^{(abcd)}` (U carried to FOURTH order) against the `2n+2`
/// assembly behind the analytic `γ` (second-order U only): all 15 multisets.
#[test]
fn direct_taylor_fourth_order_energy_equals_the_2np2_assembly() {
    let options = tight_options();
    let molecule = distorted_water();
    let gamma = static_second_hyperpolarizability_with_options(
        &calculator(),
        &molecule,
        &options,
        &GammaOptions {
            solver: solver_config(),
            assembly: AssemblyOptions::default(),
        },
    )
    .expect("analytic γ");
    assert!(gamma.converged);
    let started = Instant::now();
    let response = run(&molecule, &options, &[0, 1, 2], 4);
    let elapsed = started.elapsed();
    assert!(response.converged, "{:?}", response.warnings);
    assert_eq!(response.solve_count, 34);
    let scale = gamma.max_abs();
    let mut worst = 0.0_f64;
    for a in 0..3 {
        for b in a..3 {
            for c in b..3 {
                for d in c..3 {
                    let mut alpha = [0u8; 3];
                    alpha[a] += 1;
                    alpha[b] += 1;
                    alpha[c] += 1;
                    alpha[d] += 1;
                    let e4 = response
                        .energy_derivative(&alpha, &AssemblyOptions::default())
                        .expect("E^(abcd)");
                    // γ = −∂⁴E/∂F⁴.
                    let reference = -gamma.tensor[a][b][c][d];
                    let error = (e4 - reference).abs() / scale;
                    eprintln!(
                        "arbitrary-order response 2n+2 gate ({a},{b},{c},{d}) α = {alpha:?}: direct Taylor {e4:.10e} \
                         vs assembly {reference:.10e}, rel {error:.3e}"
                    );
                    worst = worst.max(error);
                }
            }
        }
    }
    let threshold = 1.0e4 * CG_TOLERANCE;
    eprintln!(
        "arbitrary-order response 2n+2 gate: worst relative {worst:.3e} (threshold {threshold:.1e}, |γ| = \
         {scale:.3e}, pairing asymmetry of γ {:.3e}); 34 solves in {elapsed:?}",
        gamma.pairing_asymmetry
    );
    assert!(scale > 1.0, "vacuous γ");
    assert!(worst <= threshold, "2n+2 gate: {worst:e}");
}

// ---------------------------------------------------------------------------
// Gate (iv): stationarity (and the vo-only stationarity asymmetry)
// ---------------------------------------------------------------------------

#[test]
fn the_solved_block_does_not_enter_the_energy_but_the_normalization_does() {
    let options = tight_options();
    let response = run(&distorted_water(), &options, &[0, 2], 4);
    assert!(response.converged, "{:?}", response.warnings);
    let mut worst = 0.0_f64;
    let mut oo_seen = 0.0_f64;
    for order in response.orders.iter().skip(1) {
        let scale = order
            .energy
            .abs()
            .max(order.normalization_energy.abs())
            .max(1.0e-6);
        let defect = order.stationarity_defect.abs() / scale;
        eprintln!(
            "arbitrary-order response stationarity α = {:?}: E_α = {:.9e}, vo contribution {:.3e} (rel {defect:.3e}), \
             oo (normalization) contribution {:.9e}",
            order.alpha, order.energy, order.stationarity_defect, order.normalization_energy
        );
        worst = worst.max(defect);
        if order.alpha.iter().map(|&a| a as usize).sum::<usize>() >= 2 {
            oo_seen = oo_seen.max(order.normalization_energy.abs());
        }
    }
    eprintln!(
        "arbitrary-order response stationarity: worst relative vo contribution {worst:.3e}; largest oo contribution {oo_seen:.3e}"
    );
    assert!(worst <= 1.0e-12, "U_vo enters E_n: {worst:e}");
    // the design notes the vo-only stationarity: the oo block DOES contribute (−Σ f_i ε_i [T_n]_ii ≠ 0).
    assert!(
        oo_seen > 1.0e-6,
        "the normalization contribution vanished: {oo_seen:e}"
    );
}

// ---------------------------------------------------------------------------
// Gate (v): order n against a Richardson-arbitrated FD of order n − 1
// ---------------------------------------------------------------------------

/// `f(t)` = an order-(n−1) analytic derivative at base field `t ẑ`; the
/// order-n value at zero field must equal its Richardson-arbitrated central
/// difference (ratio in [3.5, 4.5], else the comparison is REJECTED, not
/// passed loosely — design §1.6(d)).
fn scf_options_with_field(t: f64) -> GeneratedScfOptions {
    let mut options = tight_options();
    options.electric_field = Some([0.0, 0.0, t]);
    options
}

#[test]
fn every_order_matches_the_richardson_difference_of_the_order_below() {
    let molecule = distorted_water();
    let options = tight_options();
    let started = Instant::now();
    let response = run(&molecule, &options, &[2], 6);
    let elapsed = started.elapsed();
    assert!(response.converged, "{:?}", response.warnings);
    assert_eq!(response.solve_count, 6);
    let e = |n: u8| {
        response
            .energy_derivative(&[n], &AssemblyOptions::default())
            .expect("E^(n)")
    };
    eprintln!(
        "arbitrary-order response D=1 n=6 along z: E' = {:.9e}, E'' = {:.9e}, E''' = {:.9e}, E'''' = {:.9e}, \
         E^(5) = {:.9e}, E^(6) = {:.9e}; 6 solves in {elapsed:?}",
        e(1),
        e(2),
        e(3),
        e(4),
        e(5),
        e(6)
    );
    let h = 2.0e-3;

    // n = 1: dE/dF_z against the SCF total energy (order 0).
    let total_energy = |t: f64| {
        calculator()
            .calculate_with_generated_scf(&molecule, scf_options_with_field(t))
            .expect("SCF")
            .energy
            .total()
    };
    let est = richardson_arbitrated(total_energy, h).expect("n=1 arbitration");
    let err1 = (e(1) - est.richardson).abs() / est.richardson.abs();
    eprintln!(
        "arbitrary-order response FD gate n=1: E' = {:.10e} vs Richardson {:.10e} (ratio {:.4}), rel {err1:.3e}",
        e(1),
        est.richardson,
        est.ratio
    );
    assert!(err1 <= 1.0e-7, "n=1 vs FD(E): {err1:e}");

    // n = 2: E'' against −α_zz(F) — no, against the order-1 quantity: dE/dF_z
    // = −μ_z(F) from the first-order response at finite field is not a
    // public scalar; use the arbitrary-order response order-1 energy at finite field.
    let taylor_at = |t: f64, order: usize| -> TaylorResponse {
        let mut generated = calculator()
            .generate_scf_state(&molecule, scf_options_with_field(t))
            .expect("SCF");
        taylor_response_from_state(
            &mut generated,
            &scf_options_with_field(t),
            &fields(&[2]),
            order,
            &taylor_options(),
        )
        .expect("arbitrary-order response at finite field")
    };
    for n in 2..=6u8 {
        let lower = |t: f64| {
            taylor_at(t, (n - 1) as usize)
                .energy_derivative(&[n - 1], &AssemblyOptions::default())
                .expect("E^(n-1)")
        };
        let est = richardson_arbitrated(lower, h).expect("arbitration");
        let err = (e(n) - est.richardson).abs() / est.richardson.abs().max(1.0e-30);
        let tol = match n {
            2 | 3 => 1.0e-7,
            _ => 1.0e-5,
        };
        eprintln!(
            "arbitrary-order response FD gate n={n}: E^({n}) = {:.10e} vs Richardson of E^({}) {:.10e} (ratio \
             {:.4}, D_h {:.6e}, D_h/2 {:.6e}, D_h/4 {:.6e}), rel {err:.3e} (tol {tol:.0e})",
            e(n),
            n - 1,
            est.richardson,
            est.ratio,
            est.d_h,
            est.d_h2,
            est.d_h4
        );
        assert!(err <= tol, "n={n} vs Richardson FD of n−1: {err:e}");
    }

    // External references for n = 3 and n = 4: the crate's own analytic α and β.
    let alpha_zz = |t: f64| {
        let mut generated = calculator()
            .generate_scf_state(&molecule, scf_options_with_field(t))
            .expect("SCF");
        static_polarizability_and_response_with_config(
            &mut generated,
            &scf_options_with_field(t),
            &solver_config(),
        )
        .expect("α")
        .0
        .tensor[2][2]
    };
    let est = richardson_arbitrated(alpha_zz, h).expect("α arbitration");
    // E''' = −dα_zz/dF_z.
    let err3 = (e(3) + est.richardson).abs() / est.richardson.abs();
    eprintln!(
        "arbitrary-order response FD gate n=3 (external α): E''' = {:.10e} vs −dα/dF {:.10e} (ratio {:.4}), rel \
         {err3:.3e}",
        e(3),
        -est.richardson,
        est.ratio
    );
    assert!(err3 <= 1.0e-7, "n=3 vs FD(α): {err3:e}");
    let beta_zzz = |t: f64| {
        analytic_hyperpolarizability_with_options(
            &calculator(),
            &molecule,
            &scf_options_with_field(t),
            &BetaOptions {
                solver: solver_config(),
                assembly: AssemblyOptions::default(),
            },
        )
        .expect("β")
        .tensor[2][2][2]
    };
    let est = richardson_arbitrated(beta_zzz, h).expect("β arbitration");
    // E'''' = −dβ_zzz/dF_z.
    let err4 = (e(4) + est.richardson).abs() / est.richardson.abs();
    eprintln!(
        "arbitrary-order response FD gate n=4 (external β): E'''' = {:.10e} vs −dβ/dF {:.10e} (ratio {:.4}), rel \
         {err4:.3e}",
        e(4),
        -est.richardson,
        est.ratio
    );
    assert!(err4 <= 1.0e-5, "n=4 vs FD(β): {err4:e}");
}

// ---------------------------------------------------------------------------
// Convergence reporting (design §2.2)
// ---------------------------------------------------------------------------

#[test]
fn artificial_non_convergence_reaches_the_top_of_the_api() {
    let options = tight_options();
    let molecule = distorted_water();
    let mut generated = calculator()
        .generate_scf_state(&molecule, options.clone())
        .expect("SCF");
    let mut capped = taylor_options();
    capped.solver.max_iterations = 2;
    let response =
        taylor_response_from_state(&mut generated, &options, &fields(&[0, 1]), 2, &capped)
            .expect("an unconverged solve is RETURNED, not refused");
    assert!(!response.converged, "2 CG steps cannot converge to 1e-12");
    assert!(!response.report.converged);
    assert!(
        response
            .warnings
            .iter()
            .any(|w| w.starts_with(WARNING_PREFIX) && w.contains("arbitrary-order response order")),
        "warnings: {:?}",
        response.warnings
    );
    assert_eq!(response.warnings.len(), response.solve_count);
    for order in response.orders.iter().skip(1) {
        assert!(
            matches!(order.provenance, Provenance::Unconverged { .. }),
            "α = {:?}: {:?}",
            order.alpha,
            order.provenance
        );
        let solve = order.solve.as_ref().expect("solve summary");
        assert!(!solve.converged && solve.iterations == 2);
    }
    let error = response
        .energy_derivative(&[1, 1], &AssemblyOptions::default())
        .expect_err("the assembly refuses by default");
    assert!(
        error.to_string().contains("UNCONVERGED"),
        "refusal text: {error}"
    );
    let allowed = response
        .energy_derivative(
            &[1, 1],
            &AssemblyOptions {
                allow_unconverged: true,
            },
        )
        .expect("allow_unconverged continues with the warnings kept");
    assert!(allowed.is_finite());
    eprintln!(
        "arbitrary-order response convergence policy: {} warnings, first: {}",
        response.warnings.len(),
        response.warnings[0]
    );
}

// ---------------------------------------------------------------------------
// Typed refusals (design §15(h2))
// ---------------------------------------------------------------------------

#[test]
fn deferred_configurations_are_typed_refusals() {
    let options = tight_options();
    // A cell: JetC / periodic arbitrary-order response.
    let crystal = distorted_water().with_cell(
        Lattice::new([[10.0, 0.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 10.0]]).expect("cell"),
    );
    let mut generated = calculator()
        .generate_scf_state(&crystal, options.clone())
        .expect("Γ SCF");
    let error = taylor_response_from_state(
        &mut generated,
        &options,
        &fields(&[2]),
        1,
        &taylor_options(),
    )
    .expect_err("PBC is deferred");
    match &error {
        GxtbError::NotImplemented { stage, .. } => {
            assert!(
                stage.contains("JetC") && stage.contains("periodic arbitrary-order response"),
                "{stage}"
            )
        }
        other => panic!("expected NotImplemented, got {other}"),
    }
    // An open shell: per-spin Jet densities.
    let mut generated = calculator()
        .generate_scf_state(&ch3_radical(), options.clone())
        .expect("UHF SCF");
    assert!(generated.electronic_state.alpha_density.is_some());
    let error = taylor_response_from_state(
        &mut generated,
        &options,
        &fields(&[2]),
        1,
        &taylor_options(),
    )
    .expect_err("open shell is deferred");
    match &error {
        GxtbError::NotImplemented { stage, .. } => {
            assert!(stage.starts_with("arbitrary-order response"), "{stage}")
        }
        other => panic!("expected NotImplemented, got {other}"),
    }
    // A perturbation with a density partner: the mixed (λ, P) Jet.
    let mut generated = calculator()
        .generate_scf_state(&distorted_water(), options.clone())
        .expect("SCF");
    let displacement = PerturbationId::NuclearDisplacement {
        atom: 0,
        axis: 2,
        q: [0.0; 3],
    };
    let error = taylor_response_from_state(
        &mut generated,
        &options,
        &[displacement],
        1,
        &taylor_options(),
    )
    .expect_err("R is deferred");
    match &error {
        GxtbError::NotImplemented { stage, feature } => {
            assert!(stage.starts_with("arbitrary-order response"), "{stage}");
            assert!(feature.contains("fock_p"), "{feature}");
        }
        other => panic!("expected NotImplemented, got {other}"),
    }
    // Statements about the input stay InvalidInput.
    for (label, directions, order) in [
        ("empty", Vec::new(), 1usize),
        ("repeated", fields(&[1, 1]), 1),
        ("order 0", fields(&[1]), 0),
    ] {
        let error = taylor_response_from_state(
            &mut generated,
            &options,
            &directions,
            order,
            &taylor_options(),
        )
        .expect_err(label);
        assert!(
            matches!(error, GxtbError::InvalidInput(_)),
            "{label}: {error}"
        );
    }
}

// ---------------------------------------------------------------------------
// Cost (design §4b: binom(D+n, n) − 1 solves)
// ---------------------------------------------------------------------------

#[test]
fn solve_count_and_wall_time_scale_as_the_binomial() {
    let options = tight_options();
    let molecule = distorted_water();
    for (axes, order, expected) in [
        (vec![2usize], 4usize, 4usize),
        (vec![0, 2], 3, 9),
        (vec![0, 1, 2], 2, 9),
        (vec![0, 1, 2], 3, 19),
    ] {
        let response = run(&molecule, &options, &axes, order);
        assert_eq!(response.solve_count, expected);
        assert_eq!(response.orders.len(), expected + 1);
        eprintln!(
            "arbitrary-order response cost D={} n={order}: {} solves, {} CG iterations, wall {:?}",
            axes.len(),
            response.solve_count,
            response.report.iterations,
            response.wall_time
        );
    }
}
