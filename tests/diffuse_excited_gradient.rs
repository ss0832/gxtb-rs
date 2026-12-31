// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Gradients of excitation energies with diffuse functions: every component
//! against differences of the energies, the limit without added functions
//! against the gradient of the g-xTB excitations, and refusals.

use gxtb_rs::nn::NnParameterShifts;
use gxtb_rs::response::diffuse::{
    DiffuseOptions, diffuse_excitations_from_state, diffuse_excited_gradient,
};
use gxtb_rs::response::gradient::{ExcitedStateGradient, excited_state_gradient};
use gxtb_rs::response::{TdMethod, TdOptions, TdSpin};
use gxtb_rs::{Atom, GeneratedScfOptions, GxtbCalculator, Molecule, ParameterStore};
use rayon::prelude::*;

type Atoms = Vec<(u8, [f64; 3])>;

fn calculator() -> GxtbCalculator {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/data/parameters");
    GxtbCalculator::new(ParameterStore::from_path(path).expect("parameters"))
}

fn tight() -> GeneratedScfOptions {
    let mut options = GeneratedScfOptions::default();
    options.scf.energy_tolerance = 1e-13;
    options.scf.density_tolerance = 1e-11;
    options.scf.residual_tolerance = 1e-11;
    options.scc_charge_tolerance = 1e-12;
    options
}

fn molecule(atoms: &Atoms) -> Molecule {
    let atoms = atoms
        .iter()
        .map(|&(atomic_number, position)| Atom {
            atomic_number,
            position,
        })
        .collect();
    Molecule::new(atoms, 0).expect("molecule")
}

fn bohr(atoms: &[(u8, [f64; 3])]) -> Atoms {
    atoms
        .iter()
        .map(|&(z, p)| (z, p.map(|x| x / 0.529177210544)))
        .collect()
}

fn bent_water() -> Atoms {
    bohr(&[
        (8, [0.03, -0.02, 0.01]),
        (1, [0.80, 0.05, 0.55]),
        (1, [-0.71, 0.11, 0.66]),
    ])
}

/// All four elements, no symmetry.
fn formamide() -> Atoms {
    bohr(&[
        (6, [0.02, 0.01, 0.05]),
        (8, [1.21, -0.03, 0.0]),
        (7, [-0.68, 1.18, -0.04]),
        (1, [-0.58, -0.94, 0.1]),
        (1, [-1.69, 1.2, 0.12]),
        (1, [-0.18, 2.05, -0.15]),
    ])
}

fn td(method: TdMethod, spin: TdSpin, whole: bool, n_states: usize) -> TdOptions {
    TdOptions {
        n_states,
        method,
        spin,
        tolerance: 1.0e-10,
        max_iterations: 400,
        include_antisym_exchange: whole,
    }
}

/// Every method, spin and exchange.
fn models(n_states: usize) -> Vec<TdOptions> {
    let mut out = Vec::new();
    for method in [TdMethod::Tda, TdMethod::Rpa] {
        for spin in [TdSpin::Singlet, TdSpin::Triplet] {
            for whole in [false, true] {
                out.push(td(method, spin, whole, n_states));
            }
        }
    }
    out
}

fn solver() -> DiffuseOptions {
    let mut options = DiffuseOptions::default();
    options.solver.tolerance = 1.0e-11;
    options
}

fn gradient(atoms: &Atoms, td: &TdOptions, state: usize) -> ExcitedStateGradient {
    let (result, gradient) = diffuse_excited_gradient(
        &calculator(),
        &molecule(atoms),
        &tight(),
        &solver(),
        td,
        state,
    )
    .expect("gradient");
    assert_eq!(result.states.len(), td.n_states);
    assert_eq!(result.states[state].omega, gradient.excitation_energy);
    assert!(gradient.converged);
    gradient
}

/// `[model][state]` at one geometry, from one ground state.
fn energies(atoms: &Atoms, models: &[TdOptions]) -> Vec<Vec<f64>> {
    let mut state = calculator()
        .generate_scf_state(&molecule(atoms), tight())
        .expect("state");
    models
        .iter()
        .map(|td| {
            diffuse_excitations_from_state(&mut state, &solver(), td, None)
                .expect("excitations")
                .states
                .iter()
                .map(|state| state.omega)
                .collect()
        })
        .collect()
}

/// Compare the gradients of every state among the lowest `count` that has no
/// other state within `ISOLATED` with five-point differences, for every
/// coordinate.
fn follow_the_energies(atoms: &Atoms, count: usize) {
    const STEP: f64 = 2.0e-3;
    const ISOLATED: f64 = 4.0e-3;
    let models = models(count + 1);
    // The error of an energy is of second order in the residual.
    let rough: Vec<TdOptions> = models
        .iter()
        .map(|td| TdOptions {
            tolerance: 1.0e-7,
            ..td.clone()
        })
        .collect();
    let center = energies(atoms, &rough);
    let displaced: Vec<[Vec<Vec<f64>>; 4]> = (0..3 * atoms.len())
        .into_par_iter()
        .map(|coordinate| {
            [-2.0, -1.0, 1.0, 2.0].map(|steps| {
                let mut moved = atoms.clone();
                moved[coordinate / 3].1[coordinate % 3] += steps * STEP;
                energies(&moved, &rough)
            })
        })
        .collect();
    for (index, model) in models.iter().enumerate() {
        let at = &center[index];
        let gap = |state: usize| {
            (0..at.len())
                .filter(|&other| other != state)
                .map(|other| (at[other] - at[state]).abs())
                .fold(f64::INFINITY, f64::min)
        };
        let selected: Vec<usize> = (0..count).filter(|&state| gap(state) > ISOLATED).collect();
        assert!(selected.len() > 1, "{model:?}: {at:?}");
        for state in selected {
            let analytic = gradient(atoms, model, state).excitation_gradient;
            let mut largest = 0.0_f64;
            for (coordinate, values) in displaced.iter().enumerate() {
                let [a, b, c, d] = [0, 1, 2, 3].map(|k| values[k][index][state]);
                // No other state came near on the way.
                assert!((d - a).abs() < 0.5 * ISOLATED, "state {state} of {model:?}");
                let numerical = (a - 8.0 * b + 8.0 * c - d) / (12.0 * STEP);
                let value = analytic[coordinate / 3][coordinate % 3];
                largest = largest.max(value.abs());
                assert!(
                    (value - numerical).abs() < 2.0e-7,
                    "{model:?} state {state} coordinate {coordinate}: {value} {numerical}"
                );
            }
            assert!(largest > 1.0e-2, "{model:?} state {state}: {largest}");
        }
    }
}

#[test]
fn the_gradients_of_water_match_differences_of_the_energies() {
    follow_the_energies(&bent_water(), 5);
}

#[test]
fn the_gradients_of_formamide_match_differences_of_the_energies() {
    follow_the_energies(&formamide(), 4);
}

/// Without added functions and moments the model is that of g-xTB, whose
/// gradient is another implementation. It has no exchange of antisymmetric
/// densities.
#[test]
fn without_added_functions_the_gradient_is_that_of_the_g_xtb_excitation() {
    let mut options = solver();
    for element in options.parameters.elements.values_mut() {
        element.shells.clear();
    }
    options.parameters.parent_coulomb = 0.0;
    let molecule = molecule(&formamide());
    for td in models(4).iter().filter(|td| !td.include_antisym_exchange) {
        for state in [0, 3] {
            let (_, expected) =
                excited_state_gradient(&calculator(), &molecule, &tight(), td, state)
                    .expect("g-xTB");
            let (_, found) =
                diffuse_excited_gradient(&calculator(), &molecule, &tight(), &options, td, state)
                    .expect("diffuse");
            assert!((expected.total_energy - found.total_energy).abs() < 1.0e-9);
            assert!((expected.ground_energy - found.ground_energy).abs() < 1.0e-10);
            for (a, b) in [
                (&expected.excitation_gradient, &found.excitation_gradient),
                (&expected.total_gradient, &found.total_gradient),
            ] {
                for (x, y) in a.iter().flatten().zip(b.iter().flatten()) {
                    assert!((x - y).abs() < 1.0e-7, "{td:?} state {state}: {x} {y}");
                }
            }
        }
    }
}

#[test]
fn the_total_gradient_adds_that_of_the_ground_state() {
    let atoms = bent_water();
    let mut scf = tight();
    scf.include_derivative_buffers = true;
    let state = calculator()
        .generate_scf_state(&molecule(&atoms), scf)
        .expect("state");
    let ground = calculator()
        .calculate(&molecule(&atoms), &state.electronic_state)
        .expect("ground state");
    let found = gradient(&atoms, &td(TdMethod::Rpa, TdSpin::Singlet, true, 2), 1);
    assert!((found.ground_energy - ground.energy.free_energy()).abs() < 1.0e-11);
    assert_eq!(
        found.total_energy,
        found.ground_energy + found.excitation_energy
    );
    for ((total, g), w) in found
        .total_gradient
        .iter()
        .zip(&ground.gradient)
        .zip(&found.excitation_gradient)
    {
        for axis in 0..3 {
            assert!((total[axis] - g[axis] - w[axis]).abs() < 1.0e-9);
        }
    }
}

#[test]
fn states_without_a_derivative_and_other_requests_are_refused_by_name() {
    let refuse = |atoms: &Atoms, scf: &GeneratedScfOptions, td: &TdOptions, state: usize| {
        diffuse_excited_gradient(&calculator(), &molecule(atoms), scf, &solver(), td, state)
            .expect_err("refused")
            .to_string()
    };
    let singlets = |n| td(TdMethod::Tda, TdSpin::Singlet, false, n);
    // The first singlet and the second triplet of nitrogen are doubly
    // degenerate. The highest requested state is the one asked for, so that
    // its partner lies outside the request.
    let nitrogen: Atoms = vec![(7, [0.0, 0.0, 0.0]), (7, [0.0, 0.0, 2.08])];
    for (spin, state) in [(TdSpin::Singlet, 0), (TdSpin::Triplet, 1)] {
        let td = td(TdMethod::Rpa, spin, true, state + 1);
        let text = refuse(&nitrogen, &tight(), &td, state);
        assert!(text.contains("degenerate"), "{spin:?}: {text}");
    }
    let text = refuse(&bent_water(), &tight(), &singlets(2), 2);
    assert!(
        text.contains("state 3") && text.contains("2 were requested"),
        "{text}"
    );
    let mut network = tight();
    network.nn_shifts = Some(NnParameterShifts::zeros(3, 4).into());
    let text = refuse(&bent_water(), &network, &singlets(1), 0);
    assert!(text.contains("neural-network"), "{text}");
}
