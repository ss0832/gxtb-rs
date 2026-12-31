// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! The analytic nuclear derivative of the magnetizability against
//! Richardson-extrapolated directional differences of the analytic tensor.
//! Every displaced point regenerates the basis and converges the SCF again.

use gxtb_rs::GxtbCalculator;
use gxtb_rs::integrals::{GeneratedScfOptions, GeneratedScfState};
use gxtb_rs::magnetic::{
    ExchangeAntisym, MagneticModel, MagnetizabilityGradient, MagnetizabilityReference,
    magnetizability_geometry_gradient_with_config, magnetizability_with_config,
};
use gxtb_rs::molecule::{Atom, Molecule};
use gxtb_rs::parameters::ParameterStore;
use gxtb_rs::response::solver_config::ResponseSolverConfig;
use gxtb_rs::solvation::SolvationRequest;

type Tensor = [[f64; 3]; 3];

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

/// S and Cl carry d shells.
fn chlorosulfane(charge: i32, multiplicity: u8) -> Molecule {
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

fn config() -> ResponseSolverConfig {
    ResponseSolverConfig {
        tolerance: 1.0e-11,
        ..ResponseSolverConfig::default()
    }
}

fn state(molecule: &Molecule, edit: &dyn Fn(&mut GeneratedScfOptions)) -> GeneratedScfState {
    let mut options = options();
    edit(&mut options);
    calculator().generate_scf_state(molecule, options).unwrap()
}

fn chi(state: &GeneratedScfState, model: MagneticModel) -> Tensor {
    let result = magnetizability_with_config(
        state,
        &state.scc_options,
        model,
        ExchangeAntisym::production(),
        &config(),
    )
    .unwrap();
    assert!(result.converged);
    result.chi
}

fn gradient(state: &GeneratedScfState, model: MagneticModel) -> MagnetizabilityGradient {
    let result =
        magnetizability_geometry_gradient_with_config(&calculator(), state, model, &config())
            .unwrap();
    assert!(result.converged, "{:?}", result.warnings);
    result
}

fn displaced(base: &Molecule, direction: &[f64], step: f64) -> Molecule {
    let mut atoms = base.atoms().to_vec();
    for (k, d) in direction.iter().enumerate() {
        atoms[k / 3].position[k % 3] += step * d;
    }
    Molecule::with_charge_and_multiplicity(atoms, base.total_charge(), base.spin_multiplicity())
        .unwrap()
}

fn combine(a: &Tensor, x: f64, b: &Tensor, y: f64) -> Tensor {
    std::array::from_fn(|r| std::array::from_fn(|c| x * a[r][c] + y * b[r][c]))
}

fn largest(t: &Tensor) -> f64 {
    t.iter().flatten().fold(0.0, |m, v| m.max(v.abs()))
}

fn check(
    name: &str,
    base: &Molecule,
    model: MagneticModel,
    edit: &dyn Fn(&mut GeneratedScfOptions),
) {
    check_with_step(name, base, model, edit, 0.02);
}

fn check_with_step(
    name: &str,
    base: &Molecule,
    model: MagneticModel,
    edit: &dyn Fn(&mut GeneratedScfOptions),
    step: f64,
) {
    let reference = state(base, edit);
    let analytic = gradient(&reference, model);
    println!(
        "{name}: stationarity {:.2e} CG {:.2e} translation {:.2e}",
        analytic.stationarity_residual, analytic.max_cg_residual, analytic.translation_residual
    );
    // A quasi-random direction touches every coordinate at once.
    let direction: Vec<f64> = (0..3 * base.len())
        .map(|k| (1.7 * k as f64 + 0.9).sin())
        .collect();
    let mut projected = [[0.0; 3]; 3];
    for (tensor, d) in analytic.derivative.iter().zip(&direction) {
        projected = combine(&projected, 1.0, tensor, *d);
    }
    let central = |h: f64| {
        let at = |step| chi(&state(&displaced(base, &direction, step), edit), model);
        combine(&at(h), 0.5 / h, &at(-h), -0.5 / h)
    };
    let (coarse, middle, fine) = (central(step), central(0.5 * step), central(0.25 * step));
    let difference = combine(&fine, 4.0 / 3.0, &middle, -1.0 / 3.0);
    let error = largest(&combine(&difference, 1.0, &projected, -1.0));
    let ratio = largest(&combine(&coarse, 1.0, &middle, -1.0))
        / largest(&combine(&middle, 1.0, &fine, -1.0));
    let size = largest(&projected);
    println!(
        "{name}: analytic {projected:?}\n  size {size:.3e} error {error:.2e} ratio {ratio:.3}"
    );
    assert!((3.5..4.5).contains(&ratio), "{name}: step ratio {ratio}");
    assert!(error < 2.0e-6 * size, "{name}: {error:.3e} of {size:.3e}");
    // The electric field is only applied to neutral molecules.
    assert!(analytic.translation_residual < 1.0e-8 * size);
    assert!(analytic.stationarity_residual < 1.0e-8);
}

const TMAG: MagneticModel = MagneticModel::LondonPhasePlusTmag;

#[test]
fn restricted_water() {
    check("H2O", &water(), TMAG, &|_| {});
}

#[test]
fn restricted_water_phase_only() {
    check(
        "H2O phase",
        &water(),
        MagneticModel::LondonPhaseInheritance,
        &|_| {},
    );
}

#[test]
fn restricted_d_shells() {
    check("HSCl", &chlorosulfane(0, 1), TMAG, &|_| {});
}

#[test]
fn unrestricted_d_shells() {
    check("HSCl+", &chlorosulfane(1, 2), TMAG, &|_| {});
}

#[test]
fn unrestricted_methyl() {
    let base = methyl();
    check("CH3", &base, TMAG, &|_| {});
    assert!(matches!(
        gradient(&state(&base, &|_| {}), TMAG).reference,
        MagnetizabilityReference::Unrestricted { .. }
    ));
}

#[test]
fn with_an_electric_field() {
    check("H2O + F", &water(), TMAG, &|options| {
        options.electric_field = Some([0.004, -0.006, 0.003]);
    });
}

#[test]
fn with_an_implicit_solvent() {
    // The surface-area switching functions are stiff, so the differences need
    // shorter steps than in the gas phase.
    let solvent = |options: &mut GeneratedScfOptions| {
        options.solvation =
            Some(SolvationRequest::from_solvent_name("data/parameters", "water").unwrap());
    };
    check_with_step("H2O in water", &water(), TMAG, &solvent, 0.01);
}
