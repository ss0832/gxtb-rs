// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! The density head: the correction that reads the SCF's charges and spins.
//!
//! Every expected value is a difference of energies, a sum over fragments or a
//! symmetry; none is a number the implementation printed.

use std::sync::Arc;

use gxtb_rs::calculator::GxtbCalculator;
use gxtb_rs::integrals::GeneratedScfOptions;
use gxtb_rs::molecule::{Atom, Molecule};
use gxtb_rs::nn::{
    self, Architecture, NnModel,
    checkpoint::{self, CheckpointMetadata},
    density::DENSITY_BOUND,
    layers::SplitMix64,
};
use gxtb_rs::parameters::ParameterStore;

fn calculator() -> GxtbCalculator {
    GxtbCalculator::new(ParameterStore::from_path("data/parameters").expect("parameters"))
}

fn molecule(atoms: &[(u8, [f64; 3])], charge: i32, multiplicity: u8) -> Molecule {
    let atoms = atoms
        .iter()
        .map(|&(atomic_number, position)| Atom {
            atomic_number,
            position,
        })
        .collect();
    Molecule::with_charge_and_multiplicity(atoms, charge, multiplicity).expect("molecule")
}

const WATER: [(u8, [f64; 3]); 3] = [
    (8, [0.02, 0.0, -0.14]),
    (1, [0.1, 1.49, 1.137]),
    (1, [0.0, -1.45, 1.10]),
];

/// A small model; `heads` scales the random last layers of the ordinary heads,
/// `density` that of the density head (raw outputs of order 10³ use the range).
fn model(heads: f64, density: f64) -> NnModel {
    let architecture = Architecture {
        channels: 6,
        layers: 1,
        hidden_lmax: 0,
        global_heads: false,
        density_head: true,
        ..Architecture::lite()
    };
    let mut model = NnModel::with_species(architecture, &[1, 7, 8], 5).expect("model");
    let mut rng = SplitMix64::new(11);
    for tensor in model.tensor_layout() {
        let scale = if tensor.name.starts_with("density.2") {
            density
        } else if tensor.name.starts_with("readout") && tensor.name.contains(".2.") {
            heads
        } else {
            continue;
        };
        for value in &mut model.parameters[tensor.offset..tensor.offset + tensor.len] {
            *value = scale * rng.next_symmetric();
        }
    }
    model
}

fn tight() -> GeneratedScfOptions {
    let mut options = GeneratedScfOptions::default();
    options.scf.energy_tolerance = 1.0e-12;
    options.scf.density_tolerance = 1.0e-10;
    options.scf.residual_tolerance = 1.0e-10;
    options.scf.max_cycles = options.scf.max_cycles.max(400);
    options
}

fn populations(n: usize, seed: u64) -> (Vec<f64>, Vec<f64>) {
    let mut rng = SplitMix64::new(seed);
    let draw = |rng: &mut SplitMix64| (0..n).map(|_| 0.8 * rng.next_symmetric()).collect();
    (draw(&mut rng), draw(&mut rng))
}

/// `v = ∂E/∂q`, `w = ∂E/∂m` and the kernel, each against central differences
/// (step 1e-4: truncation about 1e-9 of the largest third derivative) of the
/// quantity one order below.
#[test]
fn potentials_and_kernel_are_the_derivatives_of_the_energy() {
    let shifts = model(0.0, 900.0)
        .predict(&molecule(&WATER, 0, 1))
        .expect("shifts");
    let density = shifts.density().expect("density head");
    let (q, m) = populations(3, 3);
    let at = |dq: usize, dm: usize, h: f64| {
        let (mut q, mut m) = (q.clone(), m.clone());
        if dq < 3 {
            q[dq] += h;
        }
        if dm < 3 {
            m[dm] += h;
        }
        density.evaluate(&q, &m).expect("evaluate")
    };
    let h = 1.0e-4;
    let here = density.evaluate(&q, &m).expect("evaluate");
    let largest = here
        .charge_potential
        .iter()
        .chain(&here.spin_potential)
        .fold(0.0_f64, |a, b| a.max(b.abs()));
    assert!(largest > 1.0e-3, "the test head must act: {largest:.2e}");
    for atom in 0..3 {
        for (is_spin, analytic) in [
            (false, here.charge_potential[atom]),
            (true, here.spin_potential[atom]),
        ] {
            let (dq, dm) = if is_spin { (9, atom) } else { (atom, 9) };
            let (plus, minus) = (at(dq, dm, h), at(dq, dm, -h));
            let numeric = (plus.energy - minus.energy) / (2.0 * h);
            assert!((numeric - analytic).abs() < 1.0e-9, "{numeric} {analytic}");
            let mut unit = (vec![0.0; 3], vec![0.0; 3]);
            let changed = if is_spin { &mut unit.1 } else { &mut unit.0 };
            changed[atom] = 1.0;
            let (dv, dw) = density.kernel(&q, &m, &unit.0, &unit.1).expect("kernel");
            for other in 0..3 {
                let v = (plus.charge_potential[other] - minus.charge_potential[other]) / (2.0 * h);
                let w = (plus.spin_potential[other] - minus.spin_potential[other]) / (2.0 * h);
                assert!((v - dv[other]).abs() < 1.0e-8, "{v} {}", dv[other]);
                assert!((w - dw[other]).abs() < 1.0e-8, "{w} {}", dw[other]);
            }
        }
    }
}

/// `E(q, m) = E(q, −m)`; no spin potential at `m = 0`; the bound holds for
/// populations far outside anything an SCF gives; a wrong length is an error.
#[test]
fn spin_reversal_bound_and_lengths() {
    let shifts = model(0.0, 900.0)
        .predict(&molecule(&WATER, 0, 1))
        .expect("shifts");
    let density = shifts.density().expect("density head");
    let (q, m) = populations(3, 4);
    let flipped: Vec<f64> = m.iter().map(|m| -m).collect();
    let (up, down) = (
        density.evaluate(&q, &m).expect("up"),
        density.evaluate(&q, &flipped).expect("down"),
    );
    assert_eq!(up.energy.to_bits(), down.energy.to_bits());
    for (a, b) in up.spin_potential.iter().zip(&down.spin_potential) {
        assert_eq!(*a, -b);
    }
    let closed = density.evaluate(&q, &[0.0; 3]).expect("closed");
    assert!(closed.spin_potential.iter().all(|&w| w == 0.0));
    for extreme in [-50.0, 50.0] {
        let far = density.evaluate(&[extreme; 3], &[extreme; 3]).expect("far");
        assert!(far.atoms.iter().all(|e| e.abs() <= DENSITY_BOUND));
        assert!(far.charge_potential.iter().all(|v| v.is_finite()));
    }
    assert!(density.evaluate(&q[..2], &m).is_err());
    assert!(density.evaluate(&q, &m[..2]).is_err());
    assert!(density.kernel(&q, &m, &q[..2], &m).is_err());
}

/// Atoms beyond the cutoff do not enter: the correction of two distant
/// fragments is the sum of theirs, to the last bit per atom.
#[test]
fn the_correction_of_distant_fragments_is_their_sum() {
    let model = model(0.0, 900.0);
    let ammonia = [
        (7, [0.0, 0.0, 0.1]),
        (1, [0.0, 1.77, -0.6]),
        (1, [1.53, -0.88, -0.6]),
        (1, [-1.53, -0.88, -0.6]),
    ];
    let mut both: Vec<_> = WATER.to_vec();
    both.extend(ammonia.iter().map(|&(z, r)| (z, [r[0] + 40.0, r[1], r[2]])));
    let correct = |atoms: &[(u8, [f64; 3])], q: &[f64], m: &[f64]| {
        let shifts = model.predict(&molecule(atoms, 0, 1)).expect("shifts");
        shifts
            .density()
            .expect("head")
            .evaluate(q, m)
            .expect("evaluate")
            .atoms
    };
    let (q, m) = populations(7, 9);
    let whole = correct(&both, &q, &m);
    let parts = [
        correct(&WATER, &q[..3], &m[..3]),
        correct(&both[3..], &q[3..], &m[3..]),
    ]
    .concat();
    for (a, b) in whole.iter().zip(&parts) {
        assert!((a - b).abs() < 1.0e-15, "{a} {b}");
    }
}

/// The gradient of the deployed energy against energy differences, for a
/// neutral closed shell, an anion, and a radical cation: the head's potentials
/// in the Fock matrices, the overlap term and the network chain together. With
/// step 2e-3 bohr and four points the truncation is below 1e-9 and the SCF
/// leaves about 1e-12/2e-3.
fn check_gradient(charge: i32, multiplicity: u8, atoms: &[(u8, [f64; 3])]) {
    let calculator = calculator();
    let model = model(150.0, 900.0);
    let molecule = molecule(atoms, charge, multiplicity);
    let (result, state, _, chain) =
        nn::consistent_calculate(&calculator, &model, &molecule, tight()).expect("gradient");
    assert!(chain > 1.0e-5, "the network must move with the geometry");
    assert!(result.energy.nn_density.abs() > 1.0e-4, "the head must act");
    drop(state);
    let (materialized, ..) =
        nn::consistent_calculate_materialized(&calculator, &model, &molecule, tight())
            .expect("materialized");
    let energy = |atom: usize, axis: usize, step: f64| {
        let mut moved = molecule.atoms().to_vec();
        moved[atom].position[axis] += step;
        let moved =
            Molecule::with_charge_and_multiplicity(moved, charge, multiplicity).expect("moved");
        nn::consistent_energy(&calculator, &model, &moved, &tight()).expect("energy")
    };
    let h = 2.0e-3;
    for (atom, axis) in [(0, 2), (1, 1), (2, 0), (2, 2)] {
        let numeric = (8.0 * (energy(atom, axis, h) - energy(atom, axis, -h))
            - (energy(atom, axis, 2.0 * h) - energy(atom, axis, -2.0 * h)))
            / (12.0 * h);
        for analytic in [&result, &materialized] {
            let analytic = analytic.gradient[atom][axis];
            assert!(
                (numeric - analytic).abs() < 2.0e-8,
                "charge {charge}, atom {atom} axis {axis}: {numeric:.10} {analytic:.10}"
            );
        }
    }
}

#[test]
fn the_gradient_of_a_neutral_molecule_is_the_derivative_of_its_energy() {
    check_gradient(0, 1, &WATER);
}

#[test]
fn the_gradient_of_a_cation_radical_is_the_derivative_of_its_energy() {
    check_gradient(1, 2, &WATER);
}

#[test]
fn the_gradient_of_an_anion_is_the_derivative_of_its_energy() {
    check_gradient(
        -1,
        1,
        &[
            (8, [0.0, 0.0, 0.0]),
            (1, [0.1, 0.0, 1.83]),
            (8, [0.3, 0.1, 4.9]),
            (1, [0.4, 0.2, 6.7]),
        ],
    );
}

/// The response kernel: the polarizability of the coupled equations against
/// the change of the dipole in a finite field, closed and open shell.
#[test]
fn the_polarizability_is_the_derivative_of_the_dipole() {
    let calculator = calculator();
    let model = model(0.0, 900.0);
    for (charge, multiplicity) in [(0, 1), (1, 2)] {
        let molecule = molecule(&WATER, charge, multiplicity);
        let mut options = tight();
        options.nn_shifts = Some(Arc::new(model.predict(&molecule).expect("shifts")));
        let dipole = |field: f64| {
            let mut options = options.clone();
            options.electric_field = Some([0.0, field, 0.0]);
            options.include_derivative_buffers = false;
            calculator
                .calculate_with_generated_scf(&molecule, options)
                .expect("field")
                .dipole
                .expect("dipole")[1]
        };
        let h = 1.0e-3;
        let numeric =
            (8.0 * (dipole(h) - dipole(-h)) - (dipole(2.0 * h) - dipole(-2.0 * h))) / (12.0 * h);
        let (_, mut state) = calculator
            .calculate_with_generated_state(&molecule, options.clone())
            .expect("state");
        let analytic = gxtb_rs::response::static_polarizability_from_state(&mut state, &options)
            .expect("polarizability");
        assert!(analytic.converged);
        assert!(
            (analytic.tensor[1][1] - numeric).abs() < 1.0e-5,
            "charge {charge}: {} {numeric}",
            analytic.tensor[1][1]
        );
    }
}

/// `β` and `γ` need the third and fourth derivatives of the head in the
/// charges and spins. Each is compared with the difference of the order below
/// it in a finite field; with the head left out both must miss.
#[test]
fn the_hyperpolarizabilities_are_the_derivatives_of_the_order_below() {
    let calculator = calculator();
    let model = model(0.0, 900.0);
    for (charge, multiplicity) in [(0, 1), (1, 2)] {
        let molecule = molecule(&WATER, charge, multiplicity);
        let mut options = tight();
        options.nn_shifts = Some(Arc::new(model.predict(&molecule).expect("shifts")));
        let in_field = |field: f64| {
            let mut options = options.clone();
            options.electric_field = Some([0.0, 0.6 * field, 0.8 * field]);
            options
        };
        let alpha = |field: f64| {
            let options = in_field(field);
            let (_, mut state) = calculator
                .calculate_with_generated_state(&molecule, options.clone())
                .expect("state");
            gxtb_rs::response::static_polarizability_from_state(&mut state, &options)
                .expect("polarizability")
                .tensor
                .concat()
        };
        let beta = |options: &GeneratedScfOptions| {
            gxtb_rs::response::analytic_hyperpolarizability(&calculator, &molecule, options)
                .expect("beta")
                .tensor
        };
        let along = |tensor: &[[[f64; 3]; 3]; 3]| -> Vec<f64> {
            (0..9)
                .map(|k| 0.6 * tensor[k / 3][k % 3][1] + 0.8 * tensor[k / 3][k % 3][2])
                .collect()
        };
        let h = 1.0e-3;
        let differences = |f: &dyn Fn(f64) -> Vec<f64>| -> Vec<f64> {
            let [m2, m1, p1, p2] = [-2.0, -1.0, 1.0, 2.0].map(|k| f(k * h));
            (0..m2.len())
                .map(|i| (8.0 * (p1[i] - m1[i]) - (p2[i] - m2[i])) / (12.0 * h))
                .collect()
        };
        let largest = |a: &[f64], b: &[f64]| {
            a.iter()
                .zip(b)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0, f64::max)
        };
        let plain = tight();
        let expected = differences(&alpha);
        let error = largest(&along(&beta(&options)), &expected);
        let without = largest(&along(&beta(&plain)), &expected);
        println!("charge {charge}: beta {error:.2e}, plain g-xTB {without:.2e}");
        assert!(error < 1.0e-5 && without > 1.0e-2, "{error:e} {without:e}");

        let gamma = |options: &GeneratedScfOptions| -> Vec<f64> {
            let tensor = gxtb_rs::response::static_second_hyperpolarizability(
                &calculator,
                &molecule,
                options,
            )
            .expect("gamma")
            .tensor;
            tensor.iter().flat_map(|block| along(block)).collect()
        };
        let expected = differences(&|field| beta(&in_field(field)).concat().concat());
        let error = largest(&gamma(&options), &expected);
        let without = largest(&gamma(&plain), &expected);
        println!("charge {charge}: gamma {error:.2e}, plain g-xTB {without:.2e}");
        assert!(error < 1.0e-5 && without > 1.0e-1, "{error:e} {without:e}");
    }
}

/// An untrained head changes nothing, and removing the model removes the term.
#[test]
fn an_untrained_head_leaves_the_energy_alone() {
    let calculator = calculator();
    let molecule = molecule(&WATER, 1, 2);
    let plain = calculator
        .calculate_with_generated_scf(&molecule, tight())
        .expect("g-xTB")
        .energy
        .total();
    let energy = nn::consistent_energy(&calculator, &model(0.0, 0.0), &molecule, &tight())
        .expect("untrained");
    assert!((energy - plain).abs() < 1.0e-10, "{energy} {plain}");
}

/// An element the model was not trained on has no correction and is no
/// neighbour of one that has.
#[test]
fn an_unknown_element_takes_no_part() {
    let mut model = model(0.0, 900.0);
    model.covered_elements = vec![8];
    let shifts = model.predict(&molecule(&WATER, 0, 1)).expect("shifts");
    let density = shifts.density().expect("head");
    let (q, m) = populations(3, 6);
    let here = density.evaluate(&q, &m).expect("evaluate");
    assert!(here.atoms[0] != 0.0 && here.atoms[1..] == [0.0, 0.0]);
    let mut other = q.clone();
    other[1] += 0.3;
    assert_eq!(
        density.evaluate(&other, &m).expect("evaluate").atoms,
        here.atoms
    );
}

/// Both formats keep the head; a model without one is written as before, and
/// the head adds a few kilobytes.
#[test]
fn checkpoints_keep_the_head_and_the_old_formats() {
    let model = model(100.0, 900.0);
    let path = |name: &str| {
        std::env::temp_dir().join(format!("gxtb-density-{}-{name}.gxnn", std::process::id()))
    };
    let (full, compact, plain) = (path("full"), path("compact"), path("plain"));
    checkpoint::save(&model, &full).expect("save");
    let rounded =
        checkpoint::save_compact(&model, &CheckpointMetadata::default(), &compact).expect("save");
    assert_eq!(checkpoint::load(&full).expect("load"), model);
    assert_eq!(checkpoint::load(&compact).expect("load"), rounded);
    let mut architecture = model.architecture.clone();
    architecture.density_head = false;
    let without = NnModel::with_species(architecture, &[1, 7, 8], 5).expect("model");
    checkpoint::save(&without, &plain).expect("save");
    let magic = |path| std::fs::read(path).expect("read")[..8].to_vec();
    assert_eq!(magic(&full), b"GXNNv007");
    assert_eq!(magic(&compact), b"GXNNv008");
    assert_eq!(magic(&plain), b"GXNNv005");
    // The model without the head is a prefix of the one with it.
    let extra = 4 * (model.parameters.len() - without.parameters.len());
    assert!(extra < 8_000, "{extra} bytes");
    // The JSON export is lossless as well.
    let text = nn::weights::to_json(&model, &CheckpointMetadata::default()).expect("export");
    assert_eq!(nn::weights::from_json(&text).expect("import").0, model);
    for file in [full, compact, plain] {
        std::fs::remove_file(file).expect("clean up");
    }
}

/// Force and stress of a cell against differences of its energy: atoms of
/// neighbouring cells are neighbours of the head, and its potentials enter the
/// overlap term of the strain. The stress bar is that of plain g-xTB in this
/// cell, whose analytic stress leaves 5e-8 against its own energy.
#[test]
fn force_and_stress_of_a_cell_are_derivatives_of_its_energy() {
    use gxtb_rs::periodic::Lattice;
    let calculator = calculator();
    let model = model(0.0, 900.0);
    let cell = Lattice::new([[7.0, 0.0, 0.0], [0.3, 7.1, 0.0], [-0.2, 0.25, 6.9]]).expect("cell");
    let crystal = molecule(&WATER, 0, 1).with_cell(cell.clone());
    let mut options = tight();
    options.scf.energy_tolerance = 1.0e-11;
    let point = nn::consistent_periodic_calculate(&calculator, &model, &crystal, options.clone())
        .expect("point");
    assert!(point.result.energy.nn_density.abs() > 1.0e-4);
    let energy = |atom: usize, axis: usize, step: f64| {
        let mut atoms = crystal.atoms().to_vec();
        atoms[atom].position[axis] += step;
        let moved = Molecule::new(atoms, 0)
            .expect("moved")
            .with_cell(cell.clone());
        nn::consistent_energy(&calculator, &model, &moved, &options).expect("energy")
    };
    let h = 2.0e-3;
    for (atom, axis) in [(0, 2), (1, 1)] {
        let numeric = (8.0 * (energy(atom, axis, h) - energy(atom, axis, -h))
            - (energy(atom, axis, 2.0 * h) - energy(atom, axis, -2.0 * h)))
            / (12.0 * h);
        let analytic = point.result.gradient[atom][axis];
        assert!((numeric - analytic).abs() < 5.0e-8, "{numeric} {analytic}");
    }
    let numeric =
        nn::consistent_periodic_stress_numerical(&calculator, &model, &crystal, &options, 1.0e-3)
            .expect("numerical stress");
    let analytic = point.stress.expect("stress");
    for a in 0..3 {
        for b in 0..3 {
            assert!(
                (numeric[a][b] - analytic[a][b]).abs() < 6.0e-8,
                "{a}{b}: {} {}",
                numeric[a][b],
                analytic[a][b]
            );
        }
    }
}

/// The Hessian of `consistent_hessian` against differences of the deployed
/// gradient, for a closed shell and a radical and with either head active
/// alone and both together. `tests/nn_following.rs` holds the larger set of
/// molecules and the cells.
#[test]
fn the_hessian_is_the_derivative_of_the_deployed_gradient() {
    let calculator = calculator();
    let solver = gxtb_rs::response::ResponseSolverConfig::default();
    for (kind, scale) in [("density head", 0.0), ("both heads", 100.0)] {
        let model = model(scale, 900.0);
        for (charge, multiplicity) in [(0, 1), (1, 2)] {
            let start = molecule(&WATER, charge, multiplicity);
            let report = nn::consistent_hessian(&calculator, &model, &start, &tight(), &solver)
                .expect("Hessian");
            assert!(report.converged, "{:?}", report.warnings);
            assert_eq!(
                report.provenance,
                gxtb_rs::response::perturbation::Provenance::Analytic,
                "{kind}"
            );
            let gradient = |step: f64, along: usize| {
                let mut atoms = start.atoms().to_vec();
                atoms[along / 3].position[along % 3] += step;
                let moved = Molecule::with_charge_and_multiplicity(atoms, charge, multiplicity)
                    .expect("moved");
                nn::consistent_calculate(&calculator, &model, &moved, tight())
                    .expect("gradient")
                    .0
                    .gradient
                    .concat()
            };
            let h = 5.0e-3;
            for column in 0..9 {
                let [m2, m1, p1, p2] =
                    [-2.0, -1.0, 1.0, 2.0].map(|step| gradient(step * h, column));
                for row in 0..9 {
                    let numeric = (8.0 * (p1[row] - m1[row]) - (p2[row] - m2[row])) / (12.0 * h);
                    let analytic = report.cartesian[(row, column)];
                    assert!(
                        (numeric - analytic).abs() < 5.0e-9,
                        "{kind}, charge {charge}, ({row}, {column}): {numeric} {analytic}"
                    );
                }
            }
        }
    }
}

/// ROKS: the doublet's energy with one set of orbitals and its gradient, as
/// above. The Hartree step and the four-point rule are those of the
/// unrestricted check; the reference stops at a rotation gradient of 1e-9,
/// second order in the energy.
#[test]
fn the_roks_gradient_is_the_derivative_of_its_energy() {
    let calculator = calculator();
    let model = model(150.0, 900.0);
    let start = molecule(&WATER, 1, 2);
    let run = |molecule: &Molecule| {
        nn::consistent_roks_calculate(&calculator, &model, molecule, tight(), 1.0e-9)
            .expect("ROKS")
            .1
    };
    let here = run(&start);
    let h = 2.0e-3;
    for (atom, axis) in [(0, 2), (1, 1)] {
        let energy = |step: f64| {
            let mut atoms = start.atoms().to_vec();
            atoms[atom].position[axis] += step;
            run(&Molecule::with_charge_and_multiplicity(atoms, 1, 2).expect("moved")).energy_total
        };
        let numeric =
            (8.0 * (energy(h) - energy(-h)) - (energy(2.0 * h) - energy(-2.0 * h))) / (12.0 * h);
        let analytic = here.gradient[atom][axis];
        assert!((numeric - analytic).abs() < 3.0e-8, "{numeric} {analytic}");
    }
}

/// With an implicit solvent both corrections act on the same charges.
#[test]
fn the_gradient_in_a_solvent_is_the_derivative_of_its_energy() {
    let calculator = calculator();
    let model = model(150.0, 900.0);
    let start = molecule(&WATER, 0, 1);
    let mut options = tight();
    options.solvation = Some(
        gxtb_rs::solvation::SolvationRequest::from_parameter_file(
            "data/parameters",
            "data/parameters/solvation/alpb_water.tsv",
        )
        .expect("solvent"),
    );
    let (result, ..) =
        nn::consistent_calculate(&calculator, &model, &start, options.clone()).expect("gradient");
    assert!(result.energy.solvation.abs() > 1.0e-3 && result.energy.nn_density.abs() > 1.0e-4);
    let h = 2.0e-3;
    for (atom, axis) in [(0, 2), (2, 1)] {
        let energy = |step: f64| {
            let mut atoms = start.atoms().to_vec();
            atoms[atom].position[axis] += step;
            let moved = Molecule::new(atoms, 0).expect("moved");
            nn::consistent_energy(&calculator, &model, &moved, &options).expect("energy")
        };
        let numeric =
            (8.0 * (energy(h) - energy(-h)) - (energy(2.0 * h) - energy(-2.0 * h))) / (12.0 * h);
        let analytic = result.gradient[atom][axis];
        assert!((numeric - analytic).abs() < 5.0e-8, "{numeric} {analytic}");
    }
}

/// The excitation kernels against two independent results. The complete RPA
/// spectrum summed over states is the static polarizability of the coupled
/// equations; and the singlets and triplets of a closed shell are together the
/// excitations of the same molecule treated with two spin densities.
#[test]
fn excitations_use_the_same_kernel_as_the_ground_state_response() {
    use gxtb_rs::response::{
        DynamicPolarizabilityOptions, TdMethod, TdOptions, TdSpin, excitations_from_state,
        rpa_field_spectrum, static_polarizability_from_state,
    };
    let calculator = calculator();
    let model = model(0.0, 900.0);
    let molecule = molecule(&WATER, 0, 1);
    let mut options = tight();
    options.nn_shifts = Some(Arc::new(model.predict(&molecule).expect("shifts")));
    let mut state = calculator
        .generate_scf_state(&molecule, options.clone())
        .expect("state");
    let alpha = static_polarizability_from_state(&mut state, &options).expect("static");
    let spectrum = rpa_field_spectrum(
        &mut state,
        &options,
        usize::MAX,
        &DynamicPolarizabilityOptions::default(),
    )
    .expect("spectrum");
    assert!(spectrum.complete);
    for axis in 0..3 {
        let sum: f64 = spectrum
            .omegas
            .iter()
            .zip(&spectrum.moments)
            .map(|(omega, moment)| 2.0 * moment[axis] * moment[axis] / omega)
            .sum();
        assert!(
            (sum - alpha.tensor[axis][axis]).abs() < 1.0e-6,
            "axis {axis}: {sum} {}",
            alpha.tensor[axis][axis]
        );
    }

    let lowest = |state: &mut _, options: &GeneratedScfOptions, spin, n_states| {
        let td = TdOptions {
            method: TdMethod::Rpa,
            spin,
            n_states,
            tolerance: 1.0e-9,
            ..TdOptions::default()
        };
        excitations_from_state(state, options, &td)
            .expect("excitations")
            .states
            .iter()
            .map(|state| state.omega)
            .collect::<Vec<f64>>()
    };
    let mut separate = lowest(&mut state, &options, TdSpin::Singlet, 4);
    separate.extend(lowest(&mut state, &options, TdSpin::Triplet, 4));
    separate.sort_by(f64::total_cmp);
    options.force_unrestricted = true;
    let mut open = calculator
        .generate_scf_state(&molecule, options.clone())
        .expect("two spin densities");
    let together = lowest(&mut open, &options, TdSpin::Singlet, 4);
    for (a, b) in separate.iter().zip(&together) {
        assert!((a - b).abs() < 1.0e-7, "{separate:?} {together:?}");
    }
}

/// Two cycles do not converge this molecule: an error, not an energy.
#[test]
fn an_unconverged_scf_is_an_error() {
    let calculator = calculator();
    let model = model(150.0, 900.0);
    let molecule = molecule(&WATER, 0, 1);
    let mut options = tight();
    options.scf.max_cycles = 2;
    assert!(nn::consistent_energy(&calculator, &model, &molecule, &options).is_err());
    assert!(nn::consistent_calculate(&calculator, &model, &molecule, options).is_err());
}

/// Routes whose charge and spin response is not implemented say so by name:
/// the Hessian at fixed shifts and the excited-state gradient.
#[test]
fn routes_without_the_response_of_the_head_refuse_it() {
    let calculator = calculator();
    let model = model(0.0, 900.0);
    for (charge, multiplicity) in [(0, 1), (1, 2)] {
        let molecule = molecule(&WATER, charge, multiplicity);
        let mut options = tight();
        options.nn_shifts = Some(Arc::new(model.predict(&molecule).expect("shifts")));
        let routes = [
            (
                "analytic Hessian",
                gxtb_rs::hessian::analytic_hessian(&calculator, &molecule, &options).err(),
            ),
            (
                "excited-state gradient",
                gxtb_rs::response::excited_state_gradient(
                    &calculator,
                    &molecule,
                    &options,
                    &gxtb_rs::response::TdOptions::default(),
                    0,
                )
                .err(),
            ),
        ];
        for (name, error) in routes {
            let message = error
                .unwrap_or_else(|| panic!("{name} at charge {charge} must refuse"))
                .to_string();
            assert!(message.contains("density head"), "{name}: {message}");
        }
    }
}

const FIXTURE: &str = "tests/fixtures/nn/density-v008.gxnn";

/// The stored file of an earlier build still holds the same model: every
/// weight is the single-precision value of the one built here.
#[test]
fn the_stored_model_keeps_its_meaning() {
    let stored = checkpoint::load(FIXTURE).expect("fixture");
    let built = model(150.0, 900.0);
    assert_eq!(stored.architecture, built.architecture);
    assert_eq!(stored.species(), built.species());
    assert_eq!(stored.parameters.len(), built.parameters.len());
    for (a, b) in stored.parameters.iter().zip(&built.parameters) {
        assert_eq!(*a, f64::from(*b as f32));
    }
}

#[test]
#[ignore = "writes the fixture"]
fn write_the_stored_model() {
    checkpoint::save_compact(
        &model(150.0, 900.0),
        &CheckpointMetadata::default(),
        FIXTURE,
    )
    .expect("save");
}
