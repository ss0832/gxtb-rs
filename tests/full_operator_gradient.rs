// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! The geometry gradient under the operator-valued London phase, against
//! Richardson-extrapolated directional differences of its own total energy.
//!
//! Every displaced point regenerates the q-vSZP state and converges the
//! complex SCF again. The fields are far larger than laboratory ones, so that
//! the operator corrections stand well above the finite-difference floor.

use gxtb_rs::GxtbCalculator;
use gxtb_rs::integrals::{GeneratedScfOptions, GeneratedScfState};
use gxtb_rs::magnetic::{
    LondonPhaseModel, MagneticFieldOptions, MagneticGradient, magnetic_field_gradient,
    magnetic_field_scf, magnetic_field_unrestricted_gradient,
};
use gxtb_rs::molecule::{Atom, Molecule};
use gxtb_rs::parameters::ParameterStore;

const FIELD: [f64; 3] = [9.0, -6.0, 15.0];

fn calculator() -> GxtbCalculator {
    GxtbCalculator::new(ParameterStore::from_path("data/parameters").unwrap())
}

fn molecule(atoms: &[(u8, [f64; 3])], charge: i32, multiplicity: u8) -> Molecule {
    let atoms = atoms
        .iter()
        .map(|&(atomic_number, position)| Atom {
            atomic_number,
            position,
        })
        .collect();
    Molecule::with_charge_and_multiplicity(atoms, charge, multiplicity).unwrap()
}

fn water() -> Molecule {
    molecule(
        &[
            (8, [0.05, -0.02, 0.11]),
            (1, [1.45, 0.20, -0.95]),
            (1, [-1.38, 0.31, -0.99]),
        ],
        0,
        1,
    )
}

fn methyl() -> Molecule {
    molecule(
        &[
            (6, [0.02, -0.01, 0.06]),
            (1, [2.05, 0.11, -0.04]),
            (1, [-1.00, 1.76, 0.02]),
            (1, [-1.06, -1.73, -0.01]),
        ],
        0,
        2,
    )
}

/// Second-row atoms bring d shells, so the diatomic frame carries all three
/// channels.
fn thionyl_fragment(charge: i32, multiplicity: u8) -> Molecule {
    molecule(
        &[
            (16, [0.0, 0.1, 0.05]),
            (17, [3.75, -0.3, 0.6]),
            (1, [-0.9, 2.3, -0.5]),
        ],
        charge,
        multiplicity,
    )
}

fn options() -> GeneratedScfOptions {
    let mut options = GeneratedScfOptions {
        include_derivative_buffers: true,
        ..GeneratedScfOptions::default()
    };
    options.scf.energy_tolerance = 1.0e-13;
    options.scf.density_tolerance = 1.0e-11;
    options.scf.residual_tolerance = 1.0e-11;
    options.scf.max_cycles = 500;
    options
}

fn config(phase_model: LondonPhaseModel) -> MagneticFieldOptions {
    let mut config = MagneticFieldOptions {
        phase_model,
        include_zero_field_reference: false,
        ..MagneticFieldOptions::default()
    };
    config.scf.energy_tolerance = 1.0e-13;
    config.scf.residual_tolerance = 1.0e-10;
    config.scf.max_cycles = 800;
    config
}

fn evaluate(
    molecule: &Molecule,
    field: [f64; 3],
    model: LondonPhaseModel,
    electric: Option<[f64; 3]>,
) -> (GeneratedScfState, MagneticGradient) {
    let calculator = calculator();
    let mut options = options();
    options.electric_field = electric;
    let state = calculator.generate_scf_state(molecule, options).unwrap();
    let config = config(model);
    let run = magnetic_field_scf(&state, &state.scc_options, field, &config).unwrap();
    assert!(run.converged, "residual {:.3e}", run.residual);
    let gradient = match &run.spin {
        None => magnetic_field_gradient(
            &calculator,
            &state,
            field,
            &config,
            &run.density,
            run.energy_weighted_density.as_ref().unwrap(),
        ),
        Some(spin) => magnetic_field_unrestricted_gradient(
            &calculator,
            &state,
            field,
            &config,
            &spin.alpha_density,
            &spin.beta_density,
            &spin.alpha_energy_weighted_density,
            &spin.beta_energy_weighted_density,
        ),
    }
    .unwrap();
    (state, gradient)
}

fn displaced(base: &Molecule, direction: &[[f64; 3]], step: f64) -> Molecule {
    let mut atoms = base.atoms().to_vec();
    for (atom, d) in atoms.iter_mut().zip(direction) {
        for axis in 0..3 {
            atom.position[axis] += step * d[axis];
        }
    }
    Molecule::with_charge_and_multiplicity(atoms, base.total_charge(), base.spin_multiplicity())
        .unwrap()
}

fn maximum(leg: &[[f64; 3]]) -> f64 {
    leg.iter().flatten().fold(0.0, |acc, x| acc.max(x.abs()))
}

fn check(name: &str, base: &Molecule, open: bool, electric: Option<[f64; 3]>) {
    let (state, analytic) = evaluate(base, FIELD, LondonPhaseModel::FullOperator, electric);
    assert_eq!(state.unrestricted_scf.is_some(), open);
    assert!(
        (analytic.result.energy.total() - analytic.total_energy).abs() < 1.0e-10,
        "the breakdown must sum to the differentiated energy"
    );
    let operator = maximum(&analytic.operator_leg);
    // Quasi-random directions touch every coordinate at once.
    for seed in 0..2 {
        let direction: Vec<[f64; 3]> = (0..base.len())
            .map(|atom| {
                std::array::from_fn(|axis| {
                    (1.7 * (3 * atom + axis) as f64 + 0.9 + 2.3 * seed as f64).sin()
                })
            })
            .collect();
        let project = |legs: &[[f64; 3]]| -> f64 {
            legs.iter()
                .zip(&direction)
                .map(|(g, d)| g[0] * d[0] + g[1] * d[1] + g[2] * d[2])
                .sum()
        };
        let central = |h: f64| {
            let energy = |step| {
                evaluate(
                    &displaced(base, &direction, step),
                    FIELD,
                    LondonPhaseModel::FullOperator,
                    electric,
                )
                .1
                .total_energy
            };
            (energy(h) - energy(-h)) / (2.0 * h)
        };
        let (coarse, middle, fine) = (central(0.016), central(0.008), central(0.004));
        let ratio = (coarse - middle) / (middle - fine);
        let reference = (4.0 * fine - middle) / 3.0;
        let error = (reference - project(&analytic.gradient)).abs();
        println!(
            "{name} [{seed}]: analytic {:.9e} difference {reference:.9e} error {error:.2e} \
             ratio {ratio:.3} operator leg {:.2e} (max {operator:.2e})",
            project(&analytic.gradient),
            project(&analytic.operator_leg),
        );
        assert!((3.5..4.5).contains(&ratio), "step halving ratio {ratio}");
        assert!(error < 1.0e-8, "{name}: {error:.3e}");
    }
    assert!(operator > 1.0e-5, "the operator leg is not exercised");
    // Translational sum rule. A neutral molecule feels no net electric force.
    if base.total_charge() == 0 || electric.is_none() {
        for axis in 0..3 {
            let sum: f64 = analytic.gradient.iter().map(|g| g[axis]).sum();
            assert!(sum.abs() < 1.0e-9, "{name}: sum rule {sum:.3e}");
        }
    }
}

#[test]
fn restricted_water() {
    check("H2O", &water(), false, None);
}

#[test]
fn unrestricted_methyl() {
    check("CH3", &methyl(), true, None);
}

#[test]
fn restricted_d_shells() {
    check("HSCl", &thionyl_fragment(0, 1), false, None);
}

#[test]
fn unrestricted_d_shells() {
    check("HSCl+", &thionyl_fragment(1, 2), true, None);
}

/// At zero field both phase models are the production gradient.
#[test]
fn zero_field_limit() {
    for base in [water(), methyl()] {
        let (_, full) = evaluate(&base, [0.0; 3], LondonPhaseModel::FullOperator, None);
        let (_, pair) = evaluate(&base, [0.0; 3], LondonPhaseModel::PairMidpoint, None);
        for (a, b) in full
            .gradient
            .iter()
            .flatten()
            .zip(pair.gradient.iter().flatten())
        {
            assert!((a - b).abs() < 1.0e-12, "{a} {b}");
        }
        assert_eq!(maximum(&full.operator_leg), 0.0);
    }
}

/// An electric field couples to the populations and atomic dipoles, which
/// carry the second operator contraction.
#[test]
fn simultaneous_electric_field() {
    check("H2O + F", &water(), false, Some([0.004, -0.006, 0.003]));
}

/// Rotating molecule and field together leaves the energy unchanged. A
/// diatomic scaling tied to one azimuth of the bond frame breaks this for
/// p–p and d–p pairs at second order in the field.
#[test]
fn rotational_invariance() {
    let (s, c) = 0.7_f64.sin_cos();
    let (t, d) = 1.1_f64.sin_cos();
    let rotate = |v: [f64; 3]| {
        let [x, y, z] = [c * v[0] - s * v[1], s * v[0] + c * v[1], v[2]];
        [x, d * y - t * z, t * y + d * z]
    };
    let base = thionyl_fragment(0, 1);
    let turned = molecule(
        &base
            .atoms()
            .iter()
            .map(|atom| (atom.atomic_number, rotate(atom.position)))
            .collect::<Vec<_>>(),
        0,
        1,
    );
    let (_, a) = evaluate(&base, FIELD, LondonPhaseModel::FullOperator, None);
    let (_, b) = evaluate(&turned, rotate(FIELD), LondonPhaseModel::FullOperator, None);
    assert!((a.total_energy - b.total_energy).abs() < 1.0e-10);
    for (g, h) in a.gradient.iter().zip(&b.gradient) {
        for (x, y) in rotate(*g).iter().zip(h) {
            assert!((x - y).abs() < 1.0e-8, "{x} {y}");
        }
    }
}
