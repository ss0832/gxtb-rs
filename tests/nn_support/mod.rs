// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Structures and random networks shared by the tests of the NN-xTB
//! derivatives.
#![allow(dead_code)]

use gxtb_rs::calculator::GxtbCalculator;
use gxtb_rs::integrals::GeneratedScfOptions;
use gxtb_rs::molecule::{Atom, Molecule};
use gxtb_rs::nn::{Architecture, NnModel, NnParameterShifts};
use gxtb_rs::parameters::ParameterStore;
use std::sync::Arc;

pub fn calculator() -> GxtbCalculator {
    GxtbCalculator::new(ParameterStore::from_path("data/parameters").expect("parameters"))
}

pub fn options() -> GeneratedScfOptions {
    let mut options = GeneratedScfOptions::default();
    options.scf.energy_tolerance = 1.0e-13;
    options.scf.density_tolerance = 1.0e-11;
    options.scf.residual_tolerance = 1.0e-11;
    options
}

pub fn molecule(atoms: &[(u8, [f64; 3])], charge: i32, multiplicity: u8) -> Molecule {
    let atoms = atoms
        .iter()
        .map(|&(atomic_number, position)| Atom {
            atomic_number,
            position,
        })
        .collect();
    Molecule::with_charge_and_multiplicity(atoms, charge, multiplicity).expect("molecule")
}

/// Water without any symmetry (bohr).
pub fn water() -> Molecule {
    molecule(
        &[
            (8, [0.0, 0.05, 0.02]),
            (1, [1.43, 0.1, 1.11]),
            (1, [-1.38, -0.05, 1.16]),
        ],
        0,
        1,
    )
}

/// The NH2 doublet without any symmetry (bohr).
pub fn amidogen() -> Molecule {
    molecule(
        &[
            (7, [0.0, 0.05, 0.02]),
            (1, [1.56, 0.1, 1.17]),
            (1, [-1.49, -0.05, 1.26]),
        ],
        0,
        2,
    )
}

pub fn displaced(molecule: &Molecule, pattern: &[[f64; 3]], step: f64) -> Molecule {
    let mut atoms = molecule.atoms().to_vec();
    for (atom, shift) in atoms.iter_mut().zip(pattern) {
        for axis in 0..3 {
            atom.position[axis] += step * shift[axis];
        }
    }
    let moved = Molecule::with_charge_and_multiplicity(
        atoms,
        molecule.total_charge(),
        molecule.spin_multiplicity(),
    )
    .expect("moved");
    match molecule.cell() {
        Some(cell) => moved.with_cell(cell.clone()),
        None => moved,
    }
}

pub fn unit(atoms: usize, coordinate: usize) -> Vec<[f64; 3]> {
    let mut pattern = vec![[0.0; 3]; atoms];
    pattern[coordinate / 3][coordinate % 3] = 1.0;
    pattern
}

/// A network whose shifts are a visible share of their bounds: the last map of
/// every head is random, scaled so that the largest `tanh` argument of its
/// class in `molecule` is `reach`. The classes of `silent` keep the zero they
/// start with.
pub fn model(molecule: &Molecule, channels: usize, reach: f64, silent: &[&str]) -> Arc<NnModel> {
    Arc::new(random_model(molecule, channels, reach, silent, false))
}

/// [`model`] with a density head that speaks: the last map of the head is
/// random as well.
pub fn density_model(
    molecule: &Molecule,
    channels: usize,
    reach: f64,
    silent: &[&str],
) -> Arc<NnModel> {
    let mut model = random_model(molecule, channels, reach, silent, true);
    let mut sign = 1.0;
    for tensor in model.tensor_layout() {
        if tensor.name.starts_with("density.2") {
            let range = tensor.offset..tensor.offset + tensor.len;
            for (i, slot) in model.parameters[range].iter_mut().enumerate() {
                *slot = sign * (300.0 + 61.0 * (i % 7) as f64);
                sign = -sign;
            }
        }
    }
    Arc::new(model)
}

fn random_model(
    molecule: &Molecule,
    channels: usize,
    reach: f64,
    silent: &[&str],
    density_head: bool,
) -> NnModel {
    let architecture = if channels < 32 {
        Architecture {
            channels,
            radial_hidden: 8,
            radial_depth: 2,
            readout_hidden: 8,
            correlation: 2,
            density_head,
            ..Architecture::lite()
        }
    } else {
        Architecture {
            channels,
            density_head,
            ..Architecture::lite()
        }
    };
    let mut species: Vec<u8> = molecule.atoms().iter().map(|a| a.atomic_number).collect();
    species.sort_unstable();
    species.dedup();
    let mut model = NnModel::with_species(architecture, &species, 7).expect("model");
    let mut state = 0x9e37_79b9_7f4a_7c15_u64;
    let mut draw = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state >> 11) as f64 / (1u64 << 53) as f64 - 0.5
    };
    let heads: Vec<(String, std::ops::Range<usize>)> = model
        .tensor_layout()
        .into_iter()
        .filter_map(|tensor| {
            let parts: Vec<&str> = tensor.name.split('.').collect();
            let class = gxtb_rs::nn::implemented_classes()
                .map(|entry| entry.id)
                .find(|id| parts.contains(id))?;
            let last = parts.len() >= 2 && parts[parts.len() - 2] == "2";
            (last && !silent.contains(&class))
                .then(|| (class.to_string(), tensor.offset..tensor.offset + tensor.len))
        })
        .collect();
    for (_, range) in &heads {
        for slot in &mut model.parameters[range.clone()] {
            *slot = draw();
        }
    }
    let shifts = model.predict(molecule).expect("shifts");
    for (class, range) in &heads {
        let bound = gxtb_rs::nn::class(class).expect("class").bound;
        let largest = shifts
            .raw(class)
            .map_or(0.0, |raw| raw.iter().fold(0.0, |m: f64, x| m.max(x.abs())));
        if largest == 0.0 {
            continue;
        }
        let scale = reach * bound / (1.0e-4 * largest);
        for slot in &mut model.parameters[range.clone()] {
            *slot *= scale;
        }
    }
    model
}

/// `options()` with the shifts of `model` following the geometry.
pub fn following(model: &Arc<NnModel>, molecule: &Molecule) -> GeneratedScfOptions {
    let mut options = options();
    options.nn_shifts = Some(Arc::new(
        NnParameterShifts::following(model.clone(), molecule).expect("shifts"),
    ));
    options
}

/// `options()` with the same shifts as constants.
pub fn fixed(model: &Arc<NnModel>, molecule: &Molecule) -> GeneratedScfOptions {
    let mut options = options();
    options.nn_shifts = Some(Arc::new(model.predict(molecule).expect("shifts")));
    options
}

/// `df/dt` at zero from `f` at `±h, ±2h`, fourth order.
pub fn five_point(h: f64, f: impl Fn(f64) -> Vec<f64> + Sync) -> Vec<f64> {
    let steps = [-2.0 * h, -h, h, 2.0 * h];
    let values: Vec<Vec<f64>> = std::thread::scope(|scope| {
        let f = &f;
        let tasks: Vec<_> = steps
            .iter()
            .map(|&step| scope.spawn(move || f(step)))
            .collect();
        tasks
            .into_iter()
            .map(|task| task.join().expect("probe"))
            .collect()
    });
    (0..values[0].len())
        .map(|i| {
            (8.0 * (values[2][i] - values[1][i]) - (values[3][i] - values[0][i])) / (12.0 * h)
        })
        .collect()
}
