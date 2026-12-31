// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! The MIXED third derivative `(R, R, F)` — design §13's missing row, and the
//! electrical anharmonicity of the infrared intensities.
//!
//! `∂²μ_γ/∂R_a∂R_b = −∂³E/∂R_a∂R_b∂F_γ`, so the engine is gated against a
//! RICHARDSON-ARBITRATED central difference of the ANALYTIC atomic polar
//! tensor along `R_b`: the reference is an exact first derivative of the
//! dipole differenced once, `O(h²)`, and the ratio
//! `(D_h − D_{h/2}) / (D_{h/2} − D_{h/4})` must land in `[3.5, 4.5]` or the
//! comparison is REJECTED (design §1.6(d)).
//!
//! Also gated: the pure-nuclear routing (a request with no field slot must
//! return the directional cubic force constants BIT for bit, because it is
//! the same engine), the open-shell values, and the errors of invalid input.

use gxtb_rs::molecule::{Atom, Molecule};
use gxtb_rs::response::apt::analytic_apt;
use gxtb_rs::response::cubic_force::{
    AnalyticCubicOptions, analytic_cubic_force_constants_along, analytic_third_derivatives_along,
};
use gxtb_rs::response::quartic_force::Slot;
use gxtb_rs::{GeneratedScfOptions, GxtbCalculator, ParameterStore};

fn calculator() -> GxtbCalculator {
    GxtbCalculator::new(ParameterStore::from_path("data/parameters").expect("parameters"))
}

/// Water with every symmetry element removed: no accidental zeros in
/// `∂²μ/∂R∂R`, which a symmetric geometry would supply for free.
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

fn options() -> GeneratedScfOptions {
    let mut options = GeneratedScfOptions::default();
    options.scf.energy_tolerance = 1.0e-12;
    options.scf.density_tolerance = 1.0e-10;
    options.scf.residual_tolerance = 1.0e-10;
    options.include_derivative_buffers = true;
    options
}

fn displaced(molecule: &Molecule, coordinate: usize, step: f64) -> Molecule {
    let mut atoms = molecule.atoms().to_vec();
    atoms[coordinate / 3].position[coordinate % 3] += step;
    Molecule::new(atoms, 0).expect("displaced molecule")
}

fn unit_pattern(nat: usize, coordinate: usize) -> Vec<[f64; 3]> {
    let mut pattern = vec![[0.0; 3]; nat];
    pattern[coordinate / 3][coordinate % 3] = 1.0;
    pattern
}

/// GATE: `∂²μ/∂R_a∂R_b` against the Richardson-arbitrated difference of the
/// analytic APT.
#[test]
fn mixed_third_derivative_matches_the_richardson_difference_of_the_analytic_apt() {
    let calculator = calculator();
    let molecule = distorted_water();
    let scf = options();
    let nat = molecule.len();
    // Differentiate along coordinate `b`; compare the whole `a` column.
    let b = 4usize;
    let patterns: Vec<Vec<[f64; 3]>> = (0..3 * nat).map(|a| unit_pattern(nat, a)).collect();
    let mut triples: Vec<[Slot; 3]> = Vec::new();
    for a in 0..3 * nat {
        for axis in 0..3 {
            triples.push([Slot::Pattern(a), Slot::Pattern(b), Slot::Field(axis)]);
        }
    }
    let mixed = analytic_third_derivatives_along(
        &calculator,
        &molecule,
        &scf,
        &AnalyticCubicOptions::default(),
        &patterns,
        &triples,
    )
    .expect("mixed third derivatives");
    assert!(mixed.converged, "{:?}", mixed.warnings);
    assert_eq!(mixed.values.len(), triples.len());
    // μ = −∂E/∂F, so ∂²μ/∂R∂R = −Φ(R, R, F).
    let analytic = |a: usize, axis: usize| -> f64 { -mixed.values[3 * a + axis] };

    let apt_at = |step: f64| -> Vec<[f64; 3]> {
        analytic_apt(&calculator, &displaced(&molecule, b, step), &scf).expect("APT")
    };
    let h = 4.0e-3_f64;
    let (plus, minus) = (apt_at(h), apt_at(-h));
    let (plus_half, minus_half) = (apt_at(0.5 * h), apt_at(-0.5 * h));
    let (plus_quarter, minus_quarter) = (apt_at(0.25 * h), apt_at(-0.25 * h));

    let scale = mixed.max_abs();
    assert!(scale > 1.0e-3, "vacuous fixture: max |Phi| = {scale:.3e}");

    let mut arbitrated = 0usize;
    let mut worst = 0.0_f64;
    for a in 0..3 * nat {
        for axis in 0..3 {
            let d_h = (plus[a][axis] - minus[a][axis]) / (2.0 * h);
            let d_half = (plus_half[a][axis] - minus_half[a][axis]) / h;
            let d_quarter = (plus_quarter[a][axis] - minus_quarter[a][axis]) / (0.5 * h);
            let value = analytic(a, axis);
            if d_quarter.abs() < 1.0e-2 * scale {
                continue;
            }
            let (first, second) = (d_h - d_half, d_half - d_quarter);
            if second.abs() < 1.0e-9 * scale {
                eprintln!(
                    "d2mu[{a}][{axis}]: the h/2 -> h/4 difference {second:.3e} is at the \
                     round-off floor; no ratio to arbitrate"
                );
                continue;
            }
            let ratio = first / second;
            let richardson = (4.0 * d_half - d_h) / 3.0;
            let gap = (value - richardson).abs();
            eprintln!(
                "d2mu/dR{a}dR{b} [axis {axis}]: analytic (R,R,F) {value:+.10e}, D_h \
                 {d_h:+.10e}, D_h/2 {d_half:+.10e}, D_h/4 {d_quarter:+.10e}, ratio \
                 {ratio:.4}, extrapolant {richardson:+.10e} (|gap| {gap:.3e})"
            );
            assert!(
                (3.5..=4.5).contains(&ratio),
                "d2mu[{a}][{axis}]: the Richardson ratio {ratio:.4} is outside [3.5, 4.5], \
                 so the APT-difference reference is not in its O(h^2) regime and the \
                 comparison is REJECTED"
            );
            arbitrated += 1;
            worst = worst.max(gap);
        }
    }
    assert!(
        arbitrated >= 6,
        "only {arbitrated} elements were arbitrated; the gate is vacuous"
    );
    assert!(
        worst <= 1.0e-5 * scale,
        "the analytic (R,R,F) derivative differs from the Richardson-arbitrated APT \
         difference by {worst:.3e} on a scale of {scale:.3e}"
    );
    eprintln!(
        "MIXED (R,R,F): {arbitrated} elements arbitrated, worst gap {worst:.3e} on scale \
         {scale:.3e}, {} leg solves",
        mixed.leg_solves
    );
}

/// GATE: a request with NO field slot is the directional cubic force
/// constants, bit for bit — the mixed entry point routes there rather than
/// keeping a second copy of the same arithmetic.
#[test]
fn a_pure_nuclear_mixed_request_is_the_directional_cubic_bit_for_bit() {
    let calculator = calculator();
    let molecule = distorted_water();
    let scf = options();
    let nat = molecule.len();
    let patterns = vec![unit_pattern(nat, 0), unit_pattern(nat, 4)];
    let pattern_triples = [[0usize, 0, 0], [0, 0, 1], [0, 1, 1], [1, 1, 1]];
    let slot_triples: Vec<[Slot; 3]> = pattern_triples
        .iter()
        .map(|t| t.map(Slot::Pattern))
        .collect();
    let direct = analytic_cubic_force_constants_along(
        &calculator,
        &molecule,
        &scf,
        &AnalyticCubicOptions::default(),
        &patterns,
        &pattern_triples,
    )
    .expect("directional cubic");
    let routed = analytic_third_derivatives_along(
        &calculator,
        &molecule,
        &scf,
        &AnalyticCubicOptions::default(),
        &patterns,
        &slot_triples,
    )
    .expect("mixed engine on nuclear slots");
    for (triple, (left, right)) in pattern_triples
        .iter()
        .zip(direct.values.iter().zip(routed.values.iter()))
    {
        assert_eq!(
            left.to_bits(),
            right.to_bits(),
            "{triple:?}: the mixed entry gave {right:.17e} where the directional one gives \
             {left:.17e}"
        );
    }
    assert!(direct.max_abs() > 1.0e-3, "vacuous fixture");
}

/// GATE: an empty request and an unknown pattern are input errors.
#[test]
fn invalid_mixed_requests_are_input_errors() {
    let calculator = calculator();
    let molecule = distorted_water();
    let scf = options();
    let nat = molecule.len();
    let patterns = vec![unit_pattern(nat, 0)];
    let options = AnalyticCubicOptions::default();

    let err =
        analytic_third_derivatives_along(&calculator, &molecule, &scf, &options, &patterns, &[])
            .expect_err("an empty request");
    assert!(matches!(err, gxtb_rs::GxtbError::InvalidInput(_)), "{err}");

    let err = analytic_third_derivatives_along(
        &calculator,
        &molecule,
        &scf,
        &options,
        &patterns,
        &[[Slot::Pattern(0), Slot::Pattern(9), Slot::Field(0)]],
    )
    .expect_err("a pattern index outside the table");
    assert!(matches!(err, gxtb_rs::GxtbError::InvalidInput(_)), "{err}");
}

/// `∂²μ/∂R_a∂R_b` of an open shell against extrapolated differences of the
/// analytic APT, for equal and for different displacements. The differences
/// leave an error of fourth order in the 2e-3 bohr step.
#[test]
fn the_open_shell_mixed_derivative_matches_the_difference_of_the_apt() {
    let calculator = calculator();
    let scf = options();
    let cation = |step: f64| {
        let moved = displaced(&distorted_water(), 4, step);
        Molecule::with_charge_and_multiplicity(moved.atoms().to_vec(), 1, 2).expect("cation")
    };
    let nat = cation(0.0).len();
    let patterns = vec![unit_pattern(nat, 4), unit_pattern(nat, 2)];
    let triples: Vec<[Slot; 3]> = (0..2)
        .flat_map(|a| (0..3).map(move |x| [Slot::Pattern(a), Slot::Pattern(0), Slot::Field(x)]))
        .collect();
    let mixed = analytic_third_derivatives_along(
        &calculator,
        &cation(0.0),
        &scf,
        &AnalyticCubicOptions::default(),
        &patterns,
        &triples,
    )
    .expect("open-shell mixed derivatives");
    assert!(mixed.converged && mixed.max_abs() > 1.0e-2);
    let apt = |step: f64| analytic_apt(&calculator, &cation(step), &scf).expect("APT");
    let h = 2.0e-3_f64;
    let (p1, m1, p2, m2) = (apt(h), apt(-h), apt(2.0 * h), apt(-2.0 * h));
    for (slot, value) in mixed.values.iter().enumerate() {
        let (row, axis) = ([4usize, 2][slot / 3], slot % 3);
        let central = |p: &[[f64; 3]], m: &[[f64; 3]], step: f64| {
            (p[row][axis] - m[row][axis]) / (2.0 * step)
        };
        let numeric = (4.0 * central(&p1, &m1, h) - central(&p2, &m2, 2.0 * h)) / 3.0;
        println!("{row} {axis}: {:+.9e} {numeric:+.9e}", -value);
        assert!(
            (-value - numeric).abs() < 1.0e-8,
            "{row} {axis}: {value} {numeric}"
        );
    }
}
