// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! The ANALYTIC anharmonic force field (the anharmonic track on the 2n+1/2n+2 assembly machinery): the
//! cubic constants from the analytic Cartesian cubic tensor projected onto
//! the mass-weighted normal modes, the semi-diagonal quartic constants
//! `Φ_iijj` from the `2n+2` quartic engine seeded on the mode PATTERNS
//! `L/√m` — against the mode-differenced force field (the former production
//! route, kept as the cross gate), the VPT2 fundamentals of both, the
//! production routing, and the pattern engine against the contraction of
//! Cartesian quadruples.

use gxtb_rs::anharmonic::{
    AnharmonicOptions, AnharmonicRoute, analytic_force_field, analytic_force_field_applies,
    anharmonic_report, cubic_force_constants, mode_differenced_force_field, vpt2_fundamentals,
};
use gxtb_rs::calculator::GxtbCalculator;
use gxtb_rs::integrals::GeneratedScfOptions;
use gxtb_rs::molecule::{Atom, Molecule};
use gxtb_rs::parameters::ParameterStore;
use gxtb_rs::response::perturbation::Provenance;
use gxtb_rs::response::quartic_force::{
    AnalyticQuarticOptions, analytic_quartic_force_constants_along,
};

fn calculator() -> GxtbCalculator {
    GxtbCalculator::new(ParameterStore::from_path("data/parameters").expect("parameters"))
}

/// Water with every symmetry element removed (no degenerate modes, no
/// accidental zeros in the tensors).
fn distorted_water() -> Molecule {
    let atom = |z: u8, position: [f64; 3]| Atom {
        atomic_number: z,
        position,
    };
    Molecule::new(
        vec![
            atom(8, [0.03, 0.05, 0.10]),
            atom(1, [1.45, 1.10, -0.20]),
            atom(1, [-1.52, 1.04, 0.17]),
        ],
        0,
    )
    .expect("water")
}

#[test]
fn near_trigonal_nh3_uses_non_diagonal_quartics_in_its_physical_polyads() {
    let radius = 1.815;
    let mut atoms = vec![Atom {
        atomic_number: 7,
        position: [0.0; 3],
    }];
    for i in 0..3 {
        let theta = i as f64 * std::f64::consts::TAU / 3.0;
        let mut position = [radius * theta.cos(), radius * theta.sin(), 0.72];
        if i == 1 {
            for (value, displacement) in position.iter_mut().zip([0.00019, -0.00029, 0.00014]) {
                *value += displacement;
            }
        }
        atoms.push(Atom {
            atomic_number: 1,
            position,
        });
    }
    let molecule = Molecule::new(atoms, 0).unwrap();
    let calculator = calculator();
    let scf = options();
    let analytic =
        anharmonic_report(&calculator, &molecule, &scf, &AnharmonicOptions::default()).unwrap();
    assert_eq!(analytic.force_field.provenance, Provenance::Analytic);
    assert_eq!(analytic.vpt2.harmonic_cm.len(), 6);
    assert!(
        analytic
            .vpt2
            .polyads
            .iter()
            .any(|p| p.occupations.len() >= 2)
    );
    assert!(
        analytic
            .resonant_quartic
            .iter()
            .any(|c| c.value.abs() > 1.0e-7)
    );
    let mut coarse: Option<Vec<f64>> = None;
    let mut previous_error: Option<f64> = None;
    let mut richardson_error = 0.0_f64;
    for step in [0.04, 0.02, 0.01, 0.005] {
        let numerical = anharmonic_report(
            &calculator,
            &molecule,
            &scf,
            &AnharmonicOptions {
                route: AnharmonicRoute::ModeDifferenced,
                mode_step: step,
                ..Default::default()
            },
        )
        .unwrap();
        assert!(matches!(
            numerical.force_field.provenance,
            Provenance::FiniteDifference { .. }
        ));
        assert_eq!(
            numerical.resonant_quartic.len(),
            analytic.resonant_quartic.len()
        );
        let mut error = 0.0_f64;
        let mut values = Vec::new();
        for (i, (exact, stencil)) in analytic
            .resonant_quartic
            .iter()
            .zip(&numerical.resonant_quartic)
            .enumerate()
        {
            assert_eq!(exact.modes, stencil.modes);
            error = error.max((exact.value - stencil.value).abs());
            values.push(stencil.value);
            if let Some(old) = &coarse {
                let extrapolated = (4.0 * stencil.value - old[i]) / 3.0;
                if i == 0 {
                    richardson_error = 0.0;
                }
                richardson_error = richardson_error.max((exact.value - extrapolated).abs());
            }
        }
        println!(
            "NH3 {step:.3} amu^0.5 bohr: {} non-diagonal quartic components, maximum error {error:.7e}, Richardson {richardson_error:.7e}",
            values.len()
        );
        if let Some(coarse_error) = previous_error {
            assert!((3.8..=4.2).contains(&(coarse_error / error)));
        }
        previous_error = Some(error);
        coarse = Some(values);
    }
    assert!(richardson_error < 2.0e-7, "{richardson_error:e}");
    println!(
        "NH3 harmonic {:?}, selected {:?}, Watson {:?} cm^-1",
        analytic.vpt2.harmonic_cm,
        analytic.resonant_quartic,
        analytic.coriolis.watson_zero_point_cm
    );
}

fn methyl_radical() -> Molecule {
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
    .expect("CH3 radical")
}

fn options() -> GeneratedScfOptions {
    let mut options = GeneratedScfOptions::default();
    options.scf.energy_tolerance = 1.0e-11;
    options.scf.density_tolerance = 1.0e-9;
    options.scf.residual_tolerance = 1.0e-9;
    options
}

fn max_abs3(t: &[Vec<Vec<f64>>]) -> f64 {
    t.iter()
        .flatten()
        .flatten()
        .fold(0.0_f64, |m, v| m.max(v.abs()))
}

fn max_abs2(t: &[Vec<f64>]) -> f64 {
    t.iter().flatten().fold(0.0_f64, |m, v| m.max(v.abs()))
}

/// Gate 1: the analytic force field against the Richardson-extrapolated
/// mode differences of the analytic Hessian — the cubic tensor, the
/// semi-diagonal quartic constants and the VPT2 fundamentals built from
/// each. The reference is the former production route, whose truncation is
/// `O(δ⁴)` after Richardson on a machine-precision Hessian; the plan's
/// acceptance is `1e-3` relative (cubic) and `1e-2` (quartic), the measured
/// agreement is printed.
#[test]
fn the_analytic_force_field_matches_the_richardson_mode_differences() {
    let calculator = calculator();
    let molecule = distorted_water();
    let scf = options();
    let analytic =
        analytic_force_field(&calculator, &molecule, &scf, &AnharmonicOptions::default())
            .expect("analytic force field");
    assert_eq!(analytic.provenance, Provenance::Analytic);
    let fd_options = AnharmonicOptions {
        richardson: true,
        ..AnharmonicOptions::default()
    };
    let differenced = mode_differenced_force_field(&calculator, &molecule, &scf, &fd_options)
        .expect("mode-differenced force field");
    assert!(matches!(
        differenced.provenance,
        Provenance::FiniteDifference { .. }
    ));
    assert_eq!(analytic.modes(), differenced.modes());
    assert_eq!(analytic.modes(), 3, "distorted water has three vibrations");
    for (a, b) in analytic
        .frequencies_cm
        .iter()
        .zip(&differenced.frequencies_cm)
    {
        assert!(
            (a - b).abs() <= 1.0e-6,
            "the two routes share the harmonic reference: {a} vs {b} cm^-1"
        );
    }

    let cubic_scale = max_abs3(&differenced.cubic);
    assert!(
        cubic_scale > 1.0e-4,
        "vacuous cubic tensor: {cubic_scale:.3e}"
    );
    let mut cubic_worst = 0.0_f64;
    for i in 0..3 {
        for j in 0..3 {
            for k in 0..3 {
                cubic_worst =
                    cubic_worst.max((analytic.cubic[i][j][k] - differenced.cubic[i][j][k]).abs());
            }
        }
    }
    let quartic_analytic = analytic.quartic.as_ref().expect("analytic Φ_iijj");
    let quartic_differenced = differenced.quartic.as_ref().expect("differenced Φ_iijj");
    let quartic_scale = max_abs2(quartic_differenced);
    assert!(
        quartic_scale > 1.0e-5,
        "vacuous quartic table: {quartic_scale:.3e}"
    );
    let mut quartic_worst = 0.0_f64;
    for i in 0..3 {
        for j in 0..3 {
            quartic_worst =
                quartic_worst.max((quartic_analytic[i][j] - quartic_differenced[i][j]).abs());
            // The analytic table is symmetric by construction (one value per
            // unordered pair), the differenced one only approximately.
            assert_eq!(quartic_analytic[i][j], quartic_analytic[j][i]);
        }
    }
    let asymmetry = analytic.permutation_asymmetry();
    eprintln!(
        "analytic anharmonic force field: cubic vs Richardson mode differences {cubic_worst:.3e} \
         on scale {cubic_scale:.3e} (rel {:.3e}); Φ_iijj {quartic_worst:.3e} on scale \
         {quartic_scale:.3e} (rel {:.3e}); analytic cubic permutation asymmetry {asymmetry:.3e} \
         (relative), differenced {:.3e}",
        cubic_worst / cubic_scale,
        quartic_worst / quartic_scale,
        differenced.permutation_asymmetry()
    );
    assert!(
        cubic_worst <= 1.0e-3 * cubic_scale,
        "analytic cubic constants differ from the mode differences by {cubic_worst:.3e} on \
         scale {cubic_scale:.3e}"
    );
    assert!(
        quartic_worst <= 1.0e-2 * quartic_scale,
        "analytic Φ_iijj differ from the mode differences by {quartic_worst:.3e} on scale \
         {quartic_scale:.3e}"
    );
    assert!(
        asymmetry <= 1.0e-6,
        "the analytic cubic tensor is permutation-symmetric to the assembly's own residual, \
         got {asymmetry:.3e}"
    );

    let vpt2_analytic = vpt2_fundamentals(&analytic).expect("VPT2 (analytic)");
    let vpt2_differenced = vpt2_fundamentals(&differenced).expect("VPT2 (differenced)");
    let mut fundamental_worst = 0.0_f64;
    for (a, b) in vpt2_analytic
        .fundamental_cm
        .iter()
        .zip(&vpt2_differenced.fundamental_cm)
    {
        fundamental_worst = fundamental_worst.max((a - b).abs());
    }
    eprintln!(
        "analytic anharmonic force field: VPT2 fundamentals {:?} vs {:?} cm^-1 (worst \
         {fundamental_worst:.3e}), ZPE {:.4} vs {:.4}",
        vpt2_analytic.fundamental_cm,
        vpt2_differenced.fundamental_cm,
        vpt2_analytic.zero_point_cm,
        vpt2_differenced.zero_point_cm
    );
    assert!(
        fundamental_worst <= 0.5,
        "VPT2 fundamentals from the two force fields differ by {fundamental_worst:.3} cm^-1"
    );
}

/// Gate 2: the production route is the analytic force field where it
/// applies, and the mode-differenced one — announced, never silent — where
/// it does not.
///
/// The fallback trigger here is a FINITE EXTERNAL FIELD, not an open shell:
/// since the open-shell frozen-kernel engine increment landed, an open-shell reference is served
/// ANALYTICALLY (per-spin legs on the coupled UCPHF, the unrestricted `2n+1`
/// assembly, the per-spin quartic engine), and this gate used to pin the
/// opposite. It now asserts BOTH halves of what is true — the radical
/// applies, the field does not — so the next change to
/// `analytic_force_field_applies` cannot silently invert either one.
#[test]
fn the_production_route_is_analytic_and_falls_back_with_a_reason() {
    let calculator = calculator();
    let scf = options();
    let water = distorted_water();
    analytic_force_field_applies(&water, &scf).expect("closed-shell gas-phase water applies");
    let production =
        cubic_force_constants(&calculator, &water, &scf, &AnharmonicOptions::default())
            .expect("production force field");
    assert_eq!(production.provenance, Provenance::Analytic);
    let report = anharmonic_report(&calculator, &water, &scf, &AnharmonicOptions::default())
        .expect("anharmonic report");
    let potential = vpt2_fundamentals(&report.force_field).expect("potential-only VPT2");
    let watson = report
        .coriolis
        .watson_zero_point_cm
        .expect("nonlinear water");
    let expected = potential.zero_point_cm + report.coriolis.zero_point_cm + watson;
    assert!((report.vpt2.zero_point_cm - expected).abs() < 1.0e-10);
    assert!(watson < -0.01);
    println!(
        "water VPT2 zero point {:.10} cm^-1 = potential {:.10} + Coriolis {:.10} + Watson {watson:.10}",
        report.vpt2.zero_point_cm, potential.zero_point_cm, report.coriolis.zero_point_cm
    );
    assert!(
        report
            .messages
            .iter()
            .any(|line| line.contains("ANALYTIC cubic")),
        "the report must announce the analytic route: {:?}",
        report.messages
    );

    // An OPEN SHELL applies: the open-shell frozen-kernel engine engines serve it analytically.
    let radical = methyl_radical();
    analytic_force_field_applies(&radical, &scf)
        .expect("an open-shell reference is served by the open-shell frozen-kernel engine engines");

    // A nonlinear molecule in a fixed field needs the axial kinetic operator.
    let mut field = options();
    field.electric_field = Some([0.0, 0.0, 1.0e-3]);
    let reason = analytic_force_field_applies(&water, &field)
        .expect_err("nonlinear water in an electric field");
    assert!(
        reason
            .to_string()
            .contains("rotational-librational kinetic operator"),
        "the refusal must identify the residual axial kinetics: {reason}"
    );
    for route in [AnharmonicRoute::Analytic, AnharmonicRoute::ModeDifferenced] {
        let error = anharmonic_report(
            &calculator,
            &water,
            &field,
            &AnharmonicOptions {
                route,
                ..Default::default()
            },
        )
        .expect_err("a differencing route still needs the axial kinetic term");
        assert!(
            error
                .to_string()
                .contains("rotational-librational kinetic operator")
        );
    }
    let opted_out = cubic_force_constants(
        &calculator,
        &water,
        &scf,
        &AnharmonicOptions {
            route: AnharmonicRoute::ModeDifferenced,
            include_quartic: false,
            ..AnharmonicOptions::default()
        },
    )
    .expect("the mode-differenced route on request");
    assert!(matches!(
        opted_out.provenance,
        Provenance::FiniteDifference { .. }
    ));
    // The route CHOICE is explicit on the result, not inferred from the
    // provenance: `Analytic` there is the statement that Φ_iijj is the
    // analytic 2n+2 fourth nuclear derivative.
    assert_eq!(production.route, AnharmonicRoute::Analytic);
    assert_eq!(opted_out.route, AnharmonicRoute::ModeDifferenced);
    assert_eq!(report.route, AnharmonicRoute::Analytic);
    assert!(
        report
            .messages
            .iter()
            .any(|line| line.contains("ANALYTIC 2n+2 FOURTH nuclear derivative")),
        "the report must name the fourth derivative VPT2 consumed: {:?}",
        report.messages
    );
}

/// Gate 4 (deliverable 1): the ANALYTIC FOURTH nuclear derivative VPT2
/// consumes, `Φ_iijj`, against second differences of the analytic Hessian
/// along the same modes — RICHARDSON-ARBITRATED.
///
/// The mode-differenced `Φ_iijj` is a central second difference of an exact
/// second derivative, so its truncation is `O(δ²)` and the successive
/// differences must fall by four. The ratio
/// `(D_h − D_{h/2}) / (D_{h/2} − D_{h/4})` is therefore ASSERTED into
/// `[3.5, 4.5]` before the comparison is believed: outside that window the
/// reference is dominated by round-off or by a higher-order term, and an
/// agreement (or a disagreement) with it would mean nothing. Only then is
/// the `O(δ⁴)` extrapolant `(4·D_{h/2} − D_h)/3` held against the analytic
/// value.
///
/// This is the gate that separates "VPT2 reads an analytic fourth
/// derivative" from "VPT2 reads a difference": the two are compared on the
/// SAME modes of the SAME reference Hessian, so nothing but the fourth
/// derivative itself is under test.
#[test]
fn the_analytic_fourth_derivative_matches_the_richardson_arbitrated_mode_differences() {
    let calculator = calculator();
    let molecule = distorted_water();
    let scf = options();
    let analytic =
        analytic_force_field(&calculator, &molecule, &scf, &AnharmonicOptions::default())
            .expect("analytic force field");
    assert_eq!(analytic.route, AnharmonicRoute::Analytic);
    let quartic_analytic = analytic.quartic.as_ref().expect("analytic Φ_iijj");

    // Three steps, each the previous halved: D_h, D_{h/2}, D_{h/4}.
    let coarse_step = 0.02_f64;
    let differenced = |step: f64| {
        mode_differenced_force_field(
            &calculator,
            &molecule,
            &scf,
            &AnharmonicOptions {
                route: AnharmonicRoute::ModeDifferenced,
                mode_step: step,
                richardson: false,
                ..AnharmonicOptions::default()
            },
        )
        .expect("mode-differenced force field")
    };
    let d_h = differenced(coarse_step);
    let d_half = differenced(0.5 * coarse_step);
    let d_quarter = differenced(0.25 * coarse_step);
    let table = |field: &gxtb_rs::anharmonic::CubicForceConstants| {
        field.quartic.as_ref().expect("differenced Φ_iijj").clone()
    };
    let (q_h, q_half, q_quarter) = (table(&d_h), table(&d_half), table(&d_quarter));

    let modes = analytic.modes();
    assert_eq!(modes, 3, "distorted water has three vibrations");
    let scale = max_abs2(&q_quarter);
    assert!(scale > 1.0e-5, "vacuous quartic table: {scale:.3e}");

    // Arbitrate on every element large enough for the ratio to mean
    // anything; an element at the noise floor has no Richardson ratio and is
    // reported rather than tested.
    let mut arbitrated = 0usize;
    let mut worst_relative = 0.0_f64;
    for i in 0..modes {
        for j in 0..modes {
            let (a, b, c) = (q_h[i][j], q_half[i][j], q_quarter[i][j]);
            if c.abs() < 1.0e-2 * scale {
                continue;
            }
            let (first, second) = (a - b, b - c);
            if second.abs() < 1.0e-9 * scale {
                eprintln!(
                    "Φ_iijj[{i}][{j}]: the h/2 → h/4 difference {second:.3e} is at the \
                     round-off floor on scale {scale:.3e}; no ratio to arbitrate"
                );
                continue;
            }
            let ratio = first / second;
            let richardson = (4.0 * b - a) / 3.0;
            let relative = (quartic_analytic[i][j] - richardson).abs() / scale;
            eprintln!(
                "Φ_iijj[{i}][{j}]: analytic 2n+2 {:+.10e}, D_h {a:+.10e}, D_h/2 {b:+.10e}, \
                 D_h/4 {c:+.10e}, Richardson ratio {ratio:.4}, extrapolant {richardson:+.10e} \
                 (relative gap {relative:.3e})",
                quartic_analytic[i][j]
            );
            assert!(
                (3.5..=4.5).contains(&ratio),
                "Φ_iijj[{i}][{j}]: the Richardson ratio {ratio:.4} is outside [3.5, 4.5], so \
                 the mode-differenced reference is NOT in its O(δ²) regime and the \
                 comparison is REJECTED"
            );
            arbitrated += 1;
            worst_relative = worst_relative.max(relative);
        }
    }
    assert!(
        arbitrated >= 3,
        "only {arbitrated} Φ_iijj elements were arbitrated; the gate is vacuous"
    );
    assert!(
        worst_relative <= 1.0e-2,
        "the ANALYTIC fourth nuclear derivative differs from the Richardson-arbitrated mode \
         differences by {worst_relative:.3e} relative on scale {scale:.3e}"
    );

    // And the consequence the user sees: the VPT2 fundamentals built from the
    // analytic fourth derivative and from the arbitrated difference agree.
    let vpt2_analytic = vpt2_fundamentals(&analytic).expect("VPT2 (analytic Φ_iijj)");
    let vpt2_differenced = vpt2_fundamentals(&d_quarter).expect("VPT2 (differenced Φ_iijj)");
    let mut worst = 0.0_f64;
    for (a, b) in vpt2_analytic
        .fundamental_cm
        .iter()
        .zip(&vpt2_differenced.fundamental_cm)
    {
        worst = worst.max((a - b).abs());
    }
    eprintln!(
        "VPT2 fundamentals: analytic fourth derivative {:?} vs mode-differenced {:?} cm^-1 \
         (worst {worst:.3} cm^-1)",
        vpt2_analytic.fundamental_cm, vpt2_differenced.fundamental_cm
    );
    assert!(
        worst <= 1.0,
        "the two fourth-derivative routes give fundamentals {worst:.3} cm^-1 apart"
    );
}

/// Gate 3: the pattern engine. A general displacement pattern `v` on two
/// coordinates: `Φ(v,v,v,v)` from the pattern seed must equal the
/// contraction `Σ v_a v_b v_c v_d Φ_abcd` of the sixteen Cartesian
/// quadruples assembled in the same call (unit patterns keep their
/// Cartesian identities), to the assembly's own permutation residual. This
/// is what makes a normal-mode pattern trustworthy: the combined legs, the
/// pattern-seeded pairs and the pattern-seeded frozen scalars all enter.
#[test]
fn a_pattern_quadruple_is_the_contraction_of_the_cartesian_quadruples() {
    let calculator = calculator();
    let molecule = distorted_water();
    let scf = options();
    let nat = molecule.len();
    let dofs = [1usize, 5usize];
    let weights = [0.7_f64, -0.4_f64];
    let unit = |dof: usize| -> Vec<[f64; 3]> {
        let mut pattern = vec![[0.0; 3]; nat];
        pattern[dof / 3][dof % 3] = 1.0;
        pattern
    };
    let mut combined = vec![[0.0; 3]; nat];
    for (&dof, &weight) in dofs.iter().zip(&weights) {
        combined[dof / 3][dof % 3] = weight;
    }
    let patterns = vec![unit(dofs[0]), unit(dofs[1]), combined];
    let mut quadruples: Vec<[usize; 4]> = Vec::new();
    for a in 0..2 {
        for b in 0..2 {
            for c in 0..2 {
                for d in 0..2 {
                    quadruples.push([a, b, c, d]);
                }
            }
        }
    }
    quadruples.push([2, 2, 2, 2]);
    let result = analytic_quartic_force_constants_along(
        &calculator,
        &molecule,
        &scf,
        &AnalyticQuarticOptions::default(),
        &patterns,
        &quadruples,
    )
    .expect("pattern quartic");
    assert!(result.converged);
    let mut contraction = 0.0_f64;
    let mut scale = 0.0_f64;
    for (index, q) in quadruples[..16].iter().enumerate() {
        let weight: f64 = q.iter().map(|&slot| weights[slot]).product();
        contraction += weight * result.values[index];
        scale = scale.max((weight * result.values[index]).abs());
    }
    let pattern_value = result.values[16];
    let difference = (pattern_value - contraction).abs();
    eprintln!(
        "pattern quartic: Φ(v,v,v,v) {pattern_value:+.10e} vs the Cartesian contraction \
         {contraction:+.10e} (|Δ| {difference:.3e}, largest term {scale:.3e})"
    );
    assert!(
        scale > 1.0e-4,
        "vacuous pattern gate: largest term {scale:.3e}"
    );
    assert!(
        difference <= 1.0e-7 * scale,
        "the pattern quadruple differs from the Cartesian contraction by {difference:.3e} \
         (largest term {scale:.3e})"
    );
}
