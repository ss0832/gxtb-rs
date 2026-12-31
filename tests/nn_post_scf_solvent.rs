// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! NN-xTB with the additive CPCM-X mode. The energy `E_c[P_c] + ΔG(q[P_c])` is
//! not stationary in the density, so the network's part of the gradient needs
//! the density response as well. The reference is the difference of energies.

use gxtb_rs::calculator::GxtbCalculator;
use gxtb_rs::integrals::GeneratedScfOptions;
use gxtb_rs::molecule::{Atom, Molecule};
use gxtb_rs::nn::{self, Architecture, NnModel, layers::SplitMix64};
use gxtb_rs::parameters::ParameterStore;
use gxtb_rs::solvation::{SolvationRequest, cpcmx::CpcmxMode};

/// A small random model whose shifts move with the geometry.
fn model(density_head: bool) -> NnModel {
    let architecture = Architecture {
        channels: 6,
        layers: 1,
        hidden_lmax: 0,
        global_heads: false,
        density_head,
        ..Architecture::lite()
    };
    let mut model = NnModel::with_species(architecture, &[1, 8], 5).expect("model");
    let mut rng = SplitMix64::new(11);
    for tensor in model.tensor_layout() {
        let scale = if tensor.name.starts_with("density.2") {
            900.0
        } else if tensor.name.starts_with("readout") && tensor.name.contains(".2.") {
            150.0
        } else {
            continue;
        };
        for value in &mut model.parameters[tensor.offset..tensor.offset + tensor.len] {
            *value = scale * rng.next_symmetric();
        }
    }
    model
}

fn water(charge: i32, multiplicity: u8, moved: (usize, usize, f64)) -> Molecule {
    let mut atoms = vec![
        Atom { atomic_number: 8, position: [0.02, 0.0, -0.14] },
        Atom { atomic_number: 1, position: [0.1, 1.49, 1.137] },
        Atom { atomic_number: 1, position: [0.0, -1.45, 1.10] },
    ];
    atoms[moved.0].position[moved.1] += moved.2;
    Molecule::with_charge_and_multiplicity(atoms, charge, multiplicity).expect("water")
}

/// The four-point difference approaches the gradient as the fourth power of
/// the step (1.1e-7 at 4e-3 bohr, 4e-10 at 1e-3). At 1e-3 bohr an SCF error of
/// 1e-12 Eh is worth 1e-9 Eh/bohr.
fn check(density_head: bool, charge: i32, multiplicity: u8) {
    let calculator =
        GxtbCalculator::new(ParameterStore::from_path("data/parameters").expect("parameters"));
    let model = model(density_head);
    let mut options = GeneratedScfOptions::default();
    options.scf.energy_tolerance = 1.0e-12;
    options.scf.density_tolerance = 1.0e-10;
    options.scf.residual_tolerance = 1.0e-10;
    options.scf.max_cycles = options.scf.max_cycles.max(400);
    options.solvation = Some(
        SolvationRequest::cpcmx_from_solvent_name("data/parameters", "water", CpcmxMode::PostScf)
            .expect("solvent"),
    );
    let start = water(charge, multiplicity, (0, 0, 0.0));
    let (result, _, _, chain) =
        nn::consistent_calculate(&calculator, &model, &start, options.clone()).expect("gradient");
    assert!(chain > 1.0e-5, "the network must move with the geometry");
    assert_eq!(density_head, result.energy.nn_density != 0.0);
    let at = |molecule: &Molecule| {
        nn::consistent_energy(&calculator, &model, molecule, &options).expect("energy")
    };
    assert!((at(&start) - result.energy.total()).abs() < 1.0e-9, "one energy surface");
    let h = 1.0e-3;
    for (atom, axis) in [(0, 2), (2, 1)] {
        let central = |step: f64| {
            let side = |step: f64| at(&water(charge, multiplicity, (atom, axis, step)));
            (side(step) - side(-step)) / (2.0 * step)
        };
        let numeric = (4.0 * central(h) - central(2.0 * h)) / 3.0;
        let analytic = result.gradient[atom][axis];
        assert!((numeric - analytic).abs() < 1.0e-8, "{numeric} {analytic}");
    }
}

#[test]
fn the_gradient_of_a_closed_shell_is_the_derivative_of_its_energy() {
    check(false, 0, 1);
}

#[test]
fn the_gradient_with_a_density_head_is_the_derivative_of_its_energy() {
    check(true, 0, 1);
}

#[test]
fn the_gradient_of_a_radical_is_the_derivative_of_its_energy() {
    check(true, 1, 2);
}
