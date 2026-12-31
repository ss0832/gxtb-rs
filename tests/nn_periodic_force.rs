// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! The force and the stress of a periodic cell on the NN-xTB surface.
//!
//! `dE/dR = ∂E/∂R|_Δp + Σ (∂E/∂Δp)(dΔp/dR)` under a cell: each factor has its
//! own gate (`tests/nn_periodic.rs`, `tests/nn_periodic_adjoint.rs`); this file
//! gates the PRODUCT against differences of `nn::consistent_energy`, which
//! predicts the shifts again at every probe and shares no derivative code with
//! the assembled force.

use gxtb_rs::calculator::GxtbCalculator;
use gxtb_rs::integrals::GeneratedScfOptions;
use gxtb_rs::molecule::{Atom, Molecule};
use gxtb_rs::nn::{
    Architecture, NnModel, NnParameterShifts, consistent_calculate, consistent_energy,
    consistent_periodic_calculate, consistent_periodic_stress,
    consistent_periodic_stress_numerical,
};
use gxtb_rs::parameters::ParameterStore;
use gxtb_rs::periodic::Lattice;

/// The classes that move the basis; their slopes come from the frozen
/// functional.
const BASIS_CLASSES: [&str; 4] = [
    "qvszp_exponent_scale",
    "cn_covalent_radius",
    "eeqbc_chi",
    "acp_projector_exponent",
];

fn calculator() -> GxtbCalculator {
    GxtbCalculator::new(ParameterStore::from_path("data/parameters").expect("parameters"))
}

fn options() -> GeneratedScfOptions {
    let mut options = GeneratedScfOptions::default();
    options.scf.energy_tolerance = 1.0e-11;
    options.scf.density_tolerance = 1.0e-9;
    options
}

/// A dense triclinic water cell, off its symmetric geometry so no force
/// component vanishes by symmetry.
fn crystal() -> Molecule {
    let atoms = vec![
        Atom {
            atomic_number: 8,
            position: [0.0, 0.05, 0.0],
        },
        Atom {
            atomic_number: 1,
            position: [1.43, 0.1, 1.11],
        },
        Atom {
            atomic_number: 1,
            position: [-1.38, -0.05, 1.16],
        },
    ];
    Molecule::new(atoms, 0).expect("water").with_cell(
        Lattice::new([[7.0, 0.0, 0.0], [0.3, 7.1, 0.0], [-0.2, 0.25, 6.9]]).expect("cell"),
    )
}

/// A small network whose shifts are a visible share of their bounds: the last
/// map of every head is random, scaled so that the largest `tanh` argument of
/// its class in the crystal is 0.7. The classes of `silent` keep the zero they
/// start with.
fn model(silent: &[&str]) -> NnModel {
    let architecture = Architecture {
        channels: 8,
        radial_hidden: 8,
        radial_depth: 2,
        readout_hidden: 8,
        correlation: 2,
        ..Architecture::lite()
    };
    let mut model = NnModel::with_species(architecture, &[1, 8], 7).expect("model");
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
            match parts.as_slice() {
                ["readout", _, class, _, "2", _] if !silent.contains(class) => Some((
                    (*class).to_string(),
                    tensor.offset..tensor.offset + tensor.len,
                )),
                _ => None,
            }
        })
        .collect();
    for (_, range) in &heads {
        for slot in &mut model.parameters[range.clone()] {
            *slot = draw();
        }
    }
    let shifts = model.predict(&crystal()).expect("shifts");
    for (class, range) in &heads {
        let bound = gxtb_rs::nn::class(class).expect("class").bound;
        let scale = 0.7 * bound / (1.0e-4 * worst_shift(&shifts, class));
        for slot in &mut model.parameters[range.clone()] {
            *slot *= scale;
        }
    }
    model
}

fn moved(molecule: &Molecule, atom: usize, axis: usize, step: f64) -> Molecule {
    let mut atoms = molecule.atoms().to_vec();
    atoms[atom].position[axis] += step;
    Molecule::new(atoms, 0)
        .expect("moved")
        .with_cell(molecule.cell().expect("cell").clone())
}

/// `dE/dR` of the NN energy, fourth-order central difference.
fn difference(model: &NnModel, molecule: &Molecule, atom: usize, axis: usize) -> f64 {
    let calculator = calculator();
    let h = 5.0e-3;
    let at = |factor: f64| {
        consistent_energy(
            &calculator,
            model,
            &moved(molecule, atom, axis, factor * h),
            &options(),
        )
        .expect("probe")
    };
    (8.0 * (at(1.0) - at(-1.0)) - (at(2.0) - at(-2.0))) / (12.0 * h)
}

fn worst_shift(shifts: &NnParameterShifts, id: &str) -> f64 {
    shifts
        .raw(id)
        .map_or(0.0, |raw| raw.iter().fold(0.0, |m: f64, x| m.max(x.abs())))
}

fn check_force(model: &NnModel, probes: &[(usize, usize)]) {
    let molecule = crystal();
    let (result, _, _, chain) =
        consistent_calculate(&calculator(), model, &molecule, options()).expect("force");
    assert!(
        chain > 1.0e-4,
        "the network chain is too small to test: {chain:.3e}"
    );
    for &(atom, axis) in probes {
        let reference = difference(model, &molecule, atom, axis);
        let value = result.gradient[atom][axis];
        println!("atom {atom} axis {axis}: {value:+.9e} against {reference:+.9e}");
        assert!(
            (value - reference).abs() < 2.0e-7,
            "atom {atom} axis {axis}: {value:.9e} against {reference:.9e} (chain {chain:.3e})"
        );
    }
    for axis in 0..3 {
        let sum: f64 = result.gradient.iter().map(|g| g[axis]).sum();
        assert!(sum.abs() < 1.0e-8, "net force {sum:.3e} along {axis}");
    }
}

/// The classes that move the basis are silent.
#[test]
fn the_periodic_force_of_the_analytic_classes_is_the_derivative_of_the_energy() {
    let model = model(&BASIS_CLASSES);
    for id in BASIS_CLASSES {
        assert!(model.class_is_rigid(id), "{id}");
    }
    assert!(!model.class_is_rigid("h0_selfenergy"));
    let shifts = model.predict(&crystal()).expect("shifts");
    assert!(worst_shift(&shifts, "h0_selfenergy") > 100.0);
    check_force(&model, &[(0, 0), (1, 1), (2, 2)]);
}

/// Every class active.
#[test]
fn the_periodic_force_of_every_class_is_the_derivative_of_the_energy() {
    let model = model(&[]);
    for id in BASIS_CLASSES {
        assert!(!model.class_is_rigid(id), "{id}");
    }
    check_force(&model, &[(0, 1), (2, 0)]);
}

/// A k-point grid is the Born–von-Kármán supercell at Γ: the force of the
/// folded run is the force of the plain supercell.
#[test]
fn a_k_point_grid_has_the_force_of_its_supercell() {
    let model = model(&BASIS_CLASSES);
    let primitive = crystal();
    let supercell = gxtb_rs::periodic::supercell(&primitive, [2, 1, 1]).expect("supercell");
    let calculator = calculator();
    let plain = consistent_calculate(&calculator, &model, &supercell, options()).expect("plain");
    let mut folded_options = options();
    folded_options.kpoint_grid = Some([2, 1, 1]);
    let energy = consistent_energy(&calculator, &model, &supercell, &folded_options).expect("k");
    let folded =
        consistent_calculate(&calculator, &model, &supercell, folded_options).expect("folded");
    assert!((energy - plain.0.energy.total()).abs() < 1.0e-8);
    for (atom, (a, b)) in plain.0.gradient.iter().zip(&folded.0.gradient).enumerate() {
        for axis in 0..3 {
            assert!((a[axis] - b[axis]).abs() < 1.0e-9, "atom {atom}");
            // Both copies of the primitive atom feel the same force.
            let twin = plain.0.gradient[(atom + primitive.len()) % supercell.len()][axis];
            assert!((a[axis] - twin).abs() < 1.0e-7, "atom {atom}");
        }
    }
}

/// The analytic stress (the fixed-shift tensor plus the network's strain
/// response) against the difference of the NN energy over strained cells.
///
/// Both sides are split at the fixed shifts, because the two parts agree to
/// different depths. The strain response is the network's own and is held to
/// `1e-10`. The fixed-shift tensor is plain g-xTB's, and in this cell that
/// tensor differs from its own energy difference by `2e-8` to `5e-8` with no
/// model at all; it is held to that, `6e-8`.
fn check_stress(model: &NnModel) {
    const BASELINE: f64 = 6.0e-8;
    const RESPONSE: f64 = 1.0e-10;
    let molecule = crystal();
    let calculator = calculator();
    let point =
        consistent_periodic_calculate(&calculator, model, &molecule, options()).expect("analytic");
    let analytic = point.stress.expect("stress");
    // Richardson: the O(h²) error of the central differences removed.
    let extrapolate = |at: &dyn Fn(f64) -> [[f64; 3]; 3]| {
        let (coarse, fine) = (at(2.0e-3), at(1.0e-3));
        let mut out = [[0.0; 3]; 3];
        for a in 0..3 {
            for b in 0..3 {
                out[a][b] = (4.0 * fine[a][b] - coarse[a][b]) / 3.0;
            }
        }
        out
    };
    let mut shifted = options();
    shifted.nn_shifts = Some(point.shifts.clone());
    let fixed = gxtb_rs::calculator::periodic_analytic_stress(&calculator, &molecule, &shifted)
        .expect("fixed shifts");
    let fixed_difference = extrapolate(&|h| {
        gxtb_rs::calculator::periodic_numerical_stress(&calculator, &molecule, &shifted, h)
            .expect("fixed difference")
    });
    let difference = extrapolate(&|h| {
        consistent_periodic_stress_numerical(&calculator, model, &molecule, &options(), h)
            .expect("difference")
    });
    let mut chain: f64 = 0.0;
    for a in 0..3 {
        for b in 0..3 {
            let reference = difference[a][b];
            println!(
                "({a},{b}): {:+.9e} against {reference:+.9e}; fixed shifts {:+.9e} against {:+.9e}",
                analytic[a][b], fixed[a][b], fixed_difference[a][b]
            );
        }
    }
    for a in 0..3 {
        for b in 0..3 {
            assert!(
                (fixed[a][b] - fixed_difference[a][b]).abs() < BASELINE,
                "fixed shifts ({a},{b}): {:.6e} against {:.6e}",
                fixed[a][b],
                fixed_difference[a][b]
            );
            let response = analytic[a][b] - fixed[a][b];
            let reference = difference[a][b] - fixed_difference[a][b];
            assert!(
                (response - reference).abs() < RESPONSE,
                "strain response ({a},{b}): {response:.9e} against {reference:.9e}"
            );
            chain = chain.max(response.abs());
        }
    }
    assert!(
        chain > 1.0e4 * RESPONSE,
        "the chain {chain:.3e} is not tested"
    );
}

#[test]
fn the_periodic_stress_of_the_analytic_classes_is_the_strain_derivative() {
    check_stress(&model(&BASIS_CLASSES));
}

#[test]
fn the_periodic_stress_of_every_class_is_the_strain_derivative() {
    check_stress(&model(&[]));
}

/// A silent model has the stress of plain g-xTB.
#[test]
fn a_silent_model_has_the_baseline_stress() {
    let molecule = crystal();
    let calculator = calculator();
    let baseline =
        gxtb_rs::calculator::periodic_analytic_stress(&calculator, &molecule, &options())
            .expect("baseline");
    let silent = NnModel::with_species(Architecture::lite(), &[1, 8], 3).expect("silent");
    let same =
        consistent_periodic_stress(&calculator, &silent, &molecule, &options(), 1.0e-3).expect("a");
    for a in 0..3 {
        for b in 0..3 {
            assert!((same[a][b] - baseline[a][b]).abs() < 1.0e-10);
        }
    }
}
