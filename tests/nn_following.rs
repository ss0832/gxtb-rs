// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Forces, stress and Hessians of the NN-xTB energy through the calculator's
//! own entry points, with shifts that follow the geometry.
//!
//! Every reference class is run as a molecule and as a cell. The reference is
//! always a difference of energies or forces of displaced structures, at which
//! the network predicts again. The same quantity with the shifts held fixed
//! must miss it, or the network's part would not be tested.

mod nn_support;

use gxtb_rs::calculator::periodic_analytic_stress;
use gxtb_rs::hessian::analytic_hessian_report;
use gxtb_rs::integrals::GeneratedScfOptions;
use gxtb_rs::matrix::Matrix;
use gxtb_rs::molecule::Molecule;
use gxtb_rs::nn::{NnModel, consistent_calculate, consistent_energy};
use gxtb_rs::periodic::Lattice;
use nn_support::*;
use std::sync::Arc;

fn cell(molecule: Molecule) -> Molecule {
    molecule.with_cell(
        Lattice::new([[7.0, 0.0, 0.0], [0.3, 7.1, 0.0], [-0.2, 0.25, 6.9]]).expect("cell"),
    )
}

fn methylene() -> Molecule {
    molecule(
        &[
            (6, [0.0, 0.05, 0.02]),
            (1, [1.86, 0.1, 0.77]),
            (1, [-1.79, -0.05, 0.86]),
        ],
        0,
        3,
    )
}

fn charged(charge: i32) -> Molecule {
    molecule(
        &[
            (8, [0.0, 0.05, 0.02]),
            (1, [1.43, 0.1, 1.11]),
            (1, [-1.38, -0.05, 1.16]),
        ],
        charge,
        2,
    )
}

fn hydroxide() -> Molecule {
    molecule(&[(8, [0.0, 0.05, 0.02]), (1, [1.1, 0.5, 1.4])], -1, 1)
}

/// Every reference class: closed and open shells, neutral and charged.
fn molecules() -> Vec<(&'static str, Molecule)> {
    vec![
        ("closed shell", water()),
        ("anion", hydroxide()),
        ("doublet", amidogen()),
        ("cation doublet", charged(1)),
        ("triplet", methylene()),
    ]
}

/// Two atoms in a cell keep a periodic Hessian at some seconds.
fn pair(element: u8, stretch: f64, multiplicity: u8) -> Molecule {
    let atoms = [
        (element, [0.0, 0.05, 0.02]),
        (1, [1.1, 0.5, 1.4].map(|x| stretch * x)),
    ];
    cell(molecule(&atoms, 0, multiplicity))
}

fn cells() -> Vec<(&'static str, Molecule)> {
    vec![
        ("closed-shell cell", pair(9, 1.0, 1)),
        ("doublet cell", pair(4, 1.35, 2)),
        ("triplet cell", pair(7, 1.05, 3)),
    ]
}

/// Two displacements without any symmetry: with a symmetric matrix of up to
/// nine coordinates, an error in one element shows in both products.
fn general_directions(atoms: usize) -> [Vec<[f64; 3]>; 2] {
    let values = [
        0.31, 0.12, -0.27, 0.14, -0.23, 0.08, -0.11, 0.21, 0.35, -0.17, 0.29, 0.05,
    ];
    [0, 5].map(|start| {
        (0..atoms)
            .map(|atom| {
                std::array::from_fn(|axis| values[(3 * atom + axis + start) % values.len()])
            })
            .collect()
    })
}

/// `H v`.
fn product(hessian: &Matrix, along: &[[f64; 3]]) -> Vec<f64> {
    let v = along.concat();
    (0..v.len())
        .map(|row| (0..v.len()).map(|c| hessian[(row, c)] * v[c]).sum())
        .collect()
}

fn energy(model: &NnModel, molecule: &Molecule) -> f64 {
    consistent_energy(&calculator(), model, molecule, &options()).expect("energy")
}

fn gradient(molecule: &Molecule, mut options: GeneratedScfOptions) -> Vec<f64> {
    options.include_derivative_buffers = true;
    calculator()
        .calculate_with_generated_scf(molecule, options)
        .expect("gradient")
        .gradient
        .concat()
}

fn largest(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max)
}

/// `bar` is for the whole force, whose difference reference in a cell has the
/// steps of images that cross a cutoff. They are the same with the shifts held
/// fixed, so the network's part is compared without them.
fn check_forces(name: &str, molecule: &Molecule, bar: f64) {
    for (head, model) in both_heads(molecule) {
        check_forces_of(&format!("{name}, {head}"), &model, molecule, bar);
    }
}

/// A network that reads the structure alone, and one that reads the charges
/// and spins of the SCF as well.
fn both_heads(molecule: &Molecule) -> [(&'static str, Arc<NnModel>); 2] {
    [
        ("shifts", model(molecule, 8, 0.7, &[])),
        (
            "shifts and density head",
            density_model(molecule, 8, 0.7, &[]),
        ),
    ]
}

fn check_forces_of(name: &str, model: &Arc<NnModel>, molecule: &Molecule, bar: f64) {
    let value = gradient(molecule, following(model, molecule));
    let held = gradient(molecule, fixed(model, molecule));
    let (mut whole, mut part, mut chain) = (0.0f64, 0.0f64, 0.0f64);
    for c in 0..value.len() {
        let both = five_point(5.0e-3, |t| {
            let moved = displaced(molecule, &unit(molecule.len(), c), t);
            let plain = calculator()
                .calculate_with_generated_scf(&moved, fixed(model, molecule))
                .expect("point");
            vec![energy(model, &moved), plain.energy.total()]
        });
        whole = whole.max((value[c] - both[0]).abs());
        part = part.max((value[c] - held[c] - (both[0] - both[1])).abs());
        chain = chain.max((value[c] - held[c]).abs());
    }
    println!(
        "{name}: force error {whole:.2e}, of the network's part {part:.2e} (largest {chain:.2e})"
    );
    assert!(whole < bar, "{name}: the force is off by {whole:e}");
    assert!(
        part < 1.0e-9,
        "{name}: the network's part of the force is off by {part:e}"
    );
    assert!(chain > 1.0e-4, "{name}: the network's part is too small");
}

#[test]
fn the_force_of_every_molecule_is_the_derivative_of_its_energy() {
    for (name, molecule) in molecules() {
        check_forces(name, &molecule, 5.0e-9);
    }
}

#[test]
fn the_force_of_every_cell_is_the_derivative_of_its_energy() {
    for (name, molecule) in cells() {
        check_forces(name, &molecule, 2.0e-8);
    }
}

/// The structure under the strain `1 + t ε`.
fn strained(molecule: &Molecule, strain: &[[f64; 3]; 3], t: f64) -> Molecule {
    let map = |v: &[f64; 3]| -> [f64; 3] {
        std::array::from_fn(|a| v[a] + t * (0..3).map(|b| strain[a][b] * v[b]).sum::<f64>())
    };
    let mut atoms = molecule.atoms().to_vec();
    for atom in &mut atoms {
        atom.position = map(&atom.position);
    }
    let vectors = molecule.cell().expect("cell").vectors().map(|v| map(&v));
    Molecule::with_charge_and_multiplicity(atoms, molecule.total_charge(), molecule.spin_multiplicity())
        .expect("strained")
        .with_cell(Lattice::new(vectors).expect("cell"))
}

#[test]
fn the_stress_of_every_cell_is_the_strain_derivative_of_its_energy() {
    let structures = cells().into_iter().flat_map(|(name, molecule)| {
        both_heads(&molecule)
            .map(|(head, model)| (format!("{name}, {head}"), model, molecule.clone()))
    });
    for (name, model, molecule) in structures {
        let volume = molecule.cell().expect("cell").volume();
        let stress = |options| periodic_analytic_stress(&calculator(), &molecule, &options).expect("stress");
        let (value, held) = (stress(following(&model, &molecule)), stress(fixed(&model, &molecule)));
        let mut chain = 0.0f64;
        for (a, b) in [(0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1)] {
            let mut strain = [[0.0; 3]; 3];
            strain[a][b] += 0.5;
            strain[b][a] += 0.5;
            // Images that cross a cutoff put steps of up to 3e-8 Eh/bohr³
            // into any difference over the strain, of either sign and
            // whichever way the step of the difference is chosen. The energy
            // with the shifts held fixed has the same steps, so the network's
            // part is compared without them and the whole within them.
            let both = five_point(2.0e-3, |t| {
                let point = strained(&molecule, &strain, t);
                let plain = calculator()
                    .calculate_with_generated_scf(&point, fixed(&model, &molecule))
                    .expect("point");
                vec![energy(&model, &point), plain.energy.total()]
            });
            let (whole, part) = (both[0] / volume, (both[0] - both[1]) / volume);
            let (error, value_part) = ((value[a][b] - whole).abs(), value[a][b] - held[a][b]);
            chain = chain.max(value_part.abs());
            println!(
                "{name} {a}{b}: whole error {error:.1e}, network's part {value_part:+.6e} against {part:+.6e}"
            );
            assert!(
                error < 1.0e-7,
                "{name} {a}{b}: {:e} is not {whole:e}",
                value[a][b]
            );
            assert!(
                (value_part - part).abs() < 1.0e-11,
                "{name} {a}{b}: {value_part:e} is not {part:e}"
            );
            assert!((value[a][b] - value[b][a]).abs() < 1.0e-14);
        }
        assert!(chain > 1.0e-6, "{name}: the network's part is too small: {chain:.2e}");
    }
}

fn hessian(molecule: &Molecule, options: &GeneratedScfOptions) -> Matrix {
    let report = analytic_hessian_report(&calculator(), molecule, options).expect("hessian");
    assert!(report.converged, "{:?}", report.warnings);
    assert!(report.antisymmetry < 1.0e-6, "{:e}", report.antisymmetry);
    report.cartesian
}

fn minus(a: &[f64], b: &[f64]) -> Vec<f64> {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).map(|(a, b)| a - b).collect()
}

/// Largest accepted error of `H v` (Eh/bohr²).
const HESSIAN_BAR: f64 = 2.0e-9;

/// The whole Hessian and the network's part of it. Without what the moving
/// structure does to the shifts and features the result must miss.
///
/// The Hessian at fixed shifts needs a model without a density head. With one
/// the network's part is the difference from plain g-xTB.
fn check_hessian(name: &str, molecule: &Molecule) {
    for (head, model) in both_heads(molecule) {
        check_hessian_of(&format!("{name}, {head}"), &model, molecule);
    }
}

fn check_hessian_of(name: &str, model: &Arc<NnModel>, molecule: &Molecule) {
    let value = hessian(molecule, &following(model, molecule));
    let reads_charges = model.has_density_head();
    let reference = if reads_charges {
        options()
    } else {
        fixed(model, molecule)
    };
    let plain_value = hessian(molecule, &reference);
    for along in general_directions(molecule.len()) {
        let moved = |t| displaced(molecule, &along, t);
        let expected = five_point(5.0e-3, |t| gradient(&moved(t), following(model, &moved(t))));
        let held = five_point(5.0e-3, |t| gradient(&moved(t), fixed(model, molecule)));
        let plain = if reads_charges {
            five_point(5.0e-3, |t| gradient(&moved(t), options()))
        } else {
            held.clone()
        };
        let (value, plain_value) = (product(&value, &along), product(&plain_value, &along));
        let whole = largest(&value, &expected);
        let part = largest(&minus(&value, &plain_value), &minus(&expected, &plain));
        let chain = largest(&held, &expected);
        println!(
            "{name}: Hessian error {whole:.2e}, of the network's part {part:.2e} (largest {chain:.2e})"
        );
        assert!(whole < HESSIAN_BAR, "{name}: {value:?} against {expected:?}");
        assert!(
            part < HESSIAN_BAR,
            "{name}: the network's part of the Hessian is off by {part:e}"
        );
        assert!(chain > 1.0e-4, "{name}: the network's part is too small");
    }
}

#[test]
fn the_hessian_of_every_molecule_is_the_derivative_of_its_force() {
    for (name, molecule) in molecules() {
        check_hessian(name, &molecule);
    }
}

#[test]
fn the_hessian_of_every_cell_is_the_derivative_of_its_force() {
    for (name, molecule) in cells() {
        check_hessian(name, &molecule);
    }
}

/// Each class of parameters alone: a slope that is missing for one class can
/// hide behind the others.
fn check_every_class_alone(system: &str, molecule: &Molecule) {
    let ids: Vec<&'static str> = gxtb_rs::nn::implemented_classes()
        .map(|entry| entry.id)
        .collect();
    assert!(ids.len() >= 15, "{ids:?}");
    let [along, _] = general_directions(molecule.len());
    let moved = |t| displaced(molecule, &along, t);
    let mut checked = 0;
    for &alone in &ids {
        let silent: Vec<&str> = ids.iter().copied().filter(|&id| id != alone).collect();
        let model = model(molecule, 8, 0.7, &silent);
        let shifts = model.predict(molecule).expect("shifts");
        if shifts
            .raw(alone)
            .is_none_or(|raw| raw.iter().all(|&x| x == 0.0))
        {
            println!("{system} {alone}: no head");
            continue;
        }
        checked += 1;
        let options = following(&model, molecule);
        // The energies at fixed shifts carry the same steps of a cell.
        let constant = fixed(&model, molecule);
        let slope: f64 = minus(
            &gradient(molecule, options.clone()),
            &gradient(molecule, constant.clone()),
        )
        .iter()
        .zip(along.iter().flatten())
        .map(|(a, b)| a * b)
        .sum();
        let expected = five_point(5.0e-3, |t| {
            let plain = calculator()
                .calculate_with_generated_scf(&moved(t), constant.clone())
                .expect("point");
            vec![energy(&model, &moved(t)) - plain.energy.total()]
        })[0];
        assert!(
            (slope - expected).abs() < 1.0e-9,
            "{system} {alone}: force {slope:e} against {expected:e}"
        );
        let value = product(&hessian(molecule, &options), &along);
        let expected = five_point(5.0e-3, |t| {
            gradient(&moved(t), following(&model, &moved(t)))
        });
        let held = five_point(5.0e-3, |t| gradient(&moved(t), fixed(&model, molecule)));
        // As above, the steps of a cell drop out of the network's part.
        let error = if molecule.cell().is_some() {
            let at_fixed = product(&hessian(molecule, &fixed(&model, molecule)), &along);
            largest(&minus(&value, &at_fixed), &minus(&expected, &held))
        } else {
            largest(&value, &expected)
        };
        let chain = largest(&held, &expected);
        println!(
            "{system} {alone}: Hessian error {error:.2e}, without the network's part {chain:.2e}"
        );
        assert!(
            error < HESSIAN_BAR,
            "{system} {alone}: {value:?} against {expected:?}"
        );
        // A class whose part is below the bar would pass without its slope.
        // The spin constants of a closed shell have none.
        assert!(
            chain > 5.0 * HESSIAN_BAR
                || (alone == "spin_scale" && molecule.spin_multiplicity() == 1),
            "{system} {alone}: the network's part {chain:e} does not test the Hessian"
        );
    }
    assert!(
        checked >= 12,
        "{system}: only {checked} classes have a head"
    );
}

#[test]
fn every_class_alone_has_its_force_and_hessian() {
    check_every_class_alone("closed shell", &water());
    check_every_class_alone("doublet", &amidogen());
}

#[test]
#[ignore = "minutes: a periodic Hessian and eight SCFs for every class and reference"]
fn every_class_alone_has_its_force_and_hessian_in_a_cell() {
    for (name, molecule) in cells() {
        check_every_class_alone(name, &molecule);
    }
}

/// A network that says nothing leaves every number of plain g-xTB.
#[test]
fn a_silent_network_changes_nothing() {
    let silent: Vec<&str> = gxtb_rs::nn::implemented_classes().map(|entry| entry.id).collect();
    for (name, molecule) in molecules().into_iter().chain(cells()) {
        let model = model(&molecule, 8, 0.7, &silent);
        assert!(!model.has_density_head());
        let options_nn = following(&model, &molecule);
        let error = largest(&gradient(&molecule, options_nn.clone()), &gradient(&molecule, options()));
        assert!(error < 1.0e-9, "{name}: the force moved by {error:e}");
        let (a, b) = (hessian(&molecule, &options_nn), hessian(&molecule, &options()));
        let n = 3 * molecule.len();
        let error = (0..n * n).map(|k| (a[(k / n, k % n)] - b[(k / n, k % n)]).abs()).fold(0.0, f64::max);
        assert!(error < 1.0e-7, "{name}: the Hessian moved by {error:e}");
        if molecule.cell().is_some() {
            let at = |options| periodic_analytic_stress(&calculator(), &molecule, &options).expect("stress").concat();
            let error = largest(&at(options_nn), &at(options()));
            assert!(error < 1.0e-10, "{name}: the stress moved by {error:e}");
        }
    }
}

/// The options of one structure, given to another, mean the energy surface:
/// the network predicts again. Held as constants they do not.
#[test]
fn options_of_another_structure_predict_again() {
    for (name, molecule) in molecules().into_iter().chain(cells()) {
        let model = density_model(&molecule, 8, 0.7, &[]);
        let options = following(&model, &molecule);
        let pattern: Vec<[f64; 3]> = (0..molecule.len()).map(|a| [0.1 * a as f64, 0.05, -0.08 * a as f64]).collect();
        for step in [0.2, 0.7, 1.0] {
            let moved = displaced(&molecule, &pattern, step);
            let expected = consistent_calculate(&calculator(), &model, &moved, nn_support::options());
            let reused = gradient(&moved, options.clone());
            let expected = expected.expect("point").0.gradient.concat();
            let error = largest(&reused, &expected);
            assert!(error < 1.0e-8, "{name}, step {step}: {error:e}");
            let constant = gradient(&moved, fixed(&model, &molecule));
            assert!(largest(&reused, &constant) > 1.0e-4, "{name}, step {step}: the shifts did not move");
        }
    }
}

/// The turn of a partly filled π shell about the axis is free. The Hessian of
/// a linear radical has one value whichever way the molecule points and
/// wherever the SCF left the shell.
#[test]
fn a_linear_radical_has_one_hessian_in_every_orientation() {
    let along = |axis: [f64; 3]| {
        let norm = axis.iter().map(|x| x * x).sum::<f64>().sqrt();
        molecule(&[(8, [0.0; 3]), (1, axis.map(|x| 1.83 * x / norm))], 0, 2)
    };
    let first = along([0.0, 0.0, 1.0]);
    for (name, model) in [
        ("shifts", model(&first, 8, 0.7, &[])),
        (
            "shifts and density head",
            density_model(&first, 8, 0.7, &[]),
        ),
    ] {
        let mut seen: Vec<[f64; 2]> = Vec::new();
        for axis in [
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.3, -0.5, 0.8],
            [-0.2, 0.9, 0.1],
        ] {
            let report = gxtb_rs::hessian::analytic_hessian_report(
                &calculator(),
                &along(axis),
                &following(&model, &along(axis)),
            )
            .unwrap_or_else(|error| panic!("{name} {axis:?}: {error}"));
            assert!(report.converged, "{name} {axis:?}: {:?}", report.warnings);
            let norm = axis.iter().map(|x| x * x).sum::<f64>().sqrt();
            let block = |i: usize, j: usize| report.cartesian[(i, j)];
            // The stretch, and the transverse part that a gradient along the
            // bond leaves.
            let stretch: f64 = (0..3)
                .flat_map(|i| (0..3).map(move |j| (i, j)))
                .map(|(i, j)| block(i, j) * axis[i] * axis[j] / (norm * norm))
                .sum();
            let trace: f64 = (0..3).map(|i| block(i, i)).sum();
            seen.push([stretch, trace - stretch]);
        }
        println!("{name}: {seen:?}");
        for values in &seen[1..] {
            for (a, b) in values.iter().zip(&seen[0]) {
                assert!((a - b).abs() < 1.0e-6, "{name}: {seen:?}");
            }
        }
    }
}

const ANGSTROM: f64 = 1.889_726_124_626;
const PARAMETERS: &str = "data/parameters";

/// A chain along z in ångström, its second atom moved by `bend` along x, all
/// turned by `r`.
fn bent_chain(chain: &[(u8, f64)], charge: i32, bend: f64, r: &[[f64; 3]; 3]) -> Molecule {
    let atoms: Vec<_> = chain
        .iter()
        .enumerate()
        .map(|(k, &(z, height))| {
            let x = [if k == 1 { bend } else { 0.0 }, 0.0, height];
            let place = std::array::from_fn(|i| {
                (0..3).map(|j| r[i][j] * x[j]).sum::<f64>() * ANGSTROM
            });
            (z, place)
        })
        .collect();
    molecule(&atoms, charge, 2)
}

fn turned([a, b, c]: [f64; 3]) -> [[f64; 3]; 3] {
    let (sa, ca) = f64::sin_cos(a);
    let (sb, cb) = f64::sin_cos(b);
    let (sc, cc) = f64::sin_cos(c);
    [
        [cb * cc, sa * sb * cc - ca * sc, ca * sb * cc + sa * sc],
        [cb * sc, sa * sb * sc + ca * cc, ca * sb * sc - sa * cc],
        [-sb, sa * cb, ca * cb],
    ]
}

const NCO: &[(u8, f64)] = &[(7, 0.0), (6, 1.23), (8, 2.43)];
const CO2: &[(u8, f64)] = &[(8, 0.0), (6, 1.18), (8, 2.36)];
const HCCH: &[(u8, f64)] = &[(1, 0.0), (6, 1.07), (6, 2.30), (1, 3.37)];

/// The Hessian of a bent chain without a warning, as the derivative of the
/// force, and the same in every orientation of `turns` besides the first.
fn almost_linear(
    name: &str,
    chain: &[(u8, f64)],
    charge: i32,
    bend: f64,
    turns: &[[f64; 3]],
    largest_step: f64,
    environment: fn(&mut GeneratedScfOptions),
) {
    let n = chain.len();
    let straight = bent_chain(chain, charge, bend, &turned([0.0; 3]));
    let options = |model: &Arc<NnModel>, here: &Molecule| {
        let mut options = following(model, here);
        environment(&mut options);
        options
    };
    for (head, model) in both_heads(&straight) {
        let name = format!("{name} bent by {bend} Å, {head}");
        let report = analytic_hessian_report(&calculator(), &straight, &options(&model, &straight))
            .unwrap_or_else(|error| panic!("{name}: {error}"));
        assert!(report.converged, "{name}: {:?}", report.warnings);
        assert!(report.warnings.is_empty(), "{name}: {:?}", report.warnings);
        // In the plane of the bend the shell keeps its orientation.
        let along: Vec<[f64; 3]> = [
            [0.3, 0.0, -0.2],
            [-0.7, 0.0, 0.4],
            [0.5, 0.0, 0.1],
            [-0.2, 0.0, 0.6],
        ][..n]
            .to_vec();
        let step = (0.1 * bend * ANGSTROM).min(largest_step);
        let expected = five_point(step, |t| {
            let moved = displaced(&straight, &along, t);
            gradient(&moved, options(&model, &moved))
        });
        let value = product(&report.cartesian, &along);
        let error = largest(&value, &expected);
        println!("{name}: {error:.1e} from the difference of forces");
        assert!(error < 2.0e-8, "{name}: {value:?} against {expected:?}");
        for &angles in turns {
            let r = turned(angles);
            let here = bent_chain(chain, charge, bend, &r);
            let turned = analytic_hessian_report(&calculator(), &here, &options(&model, &here))
                .unwrap_or_else(|error| panic!("{name} {angles:?}: {error}"));
            assert!(turned.converged && turned.warnings.is_empty(), "{name}: {:?}", turned.warnings);
            let mut error = 0.0_f64;
            for (row, column) in (0..3 * n).flat_map(|p| (0..3 * n).map(move |q| (p, q))) {
                let (a, i, b, j) = (row / 3, row % 3, column / 3, column % 3);
                let mut back = 0.0;
                for k in 0..3 {
                    for l in 0..3 {
                        back += r[k][i] * turned.cartesian[(3 * a + k, 3 * b + l)] * r[l][j];
                    }
                }
                error = error.max((back - report.cartesian[(row, column)]).abs());
            }
            println!("{name} {angles:?}: {error:.1e} from the first orientation");
            assert!(error < 2.0e-8, "{name} {angles:?}: {error:e}");
        }
    }
}

const TURNS: [[f64; 3]; 3] = [[0.7, 0.0, 0.0], [0.4, -1.1, 0.3], [1.6, 0.5, -2.2]];

/// A radical that is almost linear keeps a π shell that turns at almost no
/// cost. Its Hessian belongs to the lower of the two orientations that the
/// bend allows, turns with the molecule and is the derivative of the force.
#[test]
fn almost_linear_radicals_of_three_atoms_have_the_hessian_of_the_ground_orientation() {
    for (name, chain, charge) in [("NCO", NCO, 0), ("CO2+", CO2, 1)] {
        for bend in [1.0e-3, 1.0e-2, 1.0e-1] {
            almost_linear(name, chain, charge, bend, &TURNS, 5.0e-3, |_| ());
        }
    }
}

#[test]
fn an_almost_linear_radical_of_four_atoms_has_the_hessian_of_the_ground_orientation() {
    for bend in [1.0e-2, 1.0e-1] {
        almost_linear("HCCH+", HCCH, 1, bend, &TURNS, 5.0e-3, |_| ());
    }
}

/// ALPB in the response of the same shell. Its surface grid does not turn
/// with the molecule, so only the difference of forces is compared, with a
/// step inside one smooth piece of the surface.
#[test]
fn an_almost_linear_radical_in_a_solvent_has_the_derivative_of_the_force() {
    for bend in [1.0e-2, 1.0e-1] {
        almost_linear("NCO in ALPB", NCO, 0, bend, &[], 5.0e-5, |options| {
            options.solvation = Some(
                gxtb_rs::solvation::SolvationRequest::from_parameter_file(
                    PARAMETERS,
                    "data/parameters/solvation/alpb_water.tsv",
                )
                .expect("ALPB"),
            );
        });
    }
}

/// Closer to the line the shell turns at almost no cost, and the rounding of
/// that cost enters the value: the spread over the orientations grows as the
/// inverse square of the bend, down to 1e-5 Å. Below that the turn is solved
/// around, and the report says that the response did not converge.
#[test]
fn a_radical_closer_to_the_line_keeps_one_hessian() {
    let mut failures = Vec::new();
    // (bend in Å, bar, whether the turn is settled).
    for (bend, bar, settled) in [
        (1.0e-6, 2.0e-9, false),
        (3.0e-6, 2.0e-9, false),
        (1.0e-5, 2.0e-5, true),
        (3.0e-5, 2.0e-6, true),
        (1.0e-4, 2.0e-7, true),
        (1.0e-3, 2.0e-9, true),
    ] {
        for (head, model) in both_heads(&bent_chain(NCO, 0, bend, &turned([0.0; 3]))) {
            let mut first: Option<Vec<f64>> = None;
            for angles in [[0.0; 3], TURNS[0], TURNS[2]] {
                let r = turned(angles);
                let here = bent_chain(NCO, 0, bend, &r);
                let report =
                    analytic_hessian_report(&calculator(), &here, &following(&model, &here))
                        .unwrap_or_else(|error| panic!("{bend} {head} {angles:?}: {error}"));
                let trace: f64 = (0..9).map(|i| report.cartesian[(i, i)]).sum();
                let square: f64 = (0..81)
                    .map(|k| report.cartesian[(k / 9, k % 9)].powi(2))
                    .sum();
                println!(
                    "{bend} {head} {angles:?}: {trace:.10} {square:.10} {} {:?}",
                    report.converged, report.warnings
                );
                if report.converged != settled || report.warnings.is_empty() != settled {
                    failures.push(format!("{bend} {head}: {:?}", report.warnings));
                }
                let here = vec![trace, square];
                if let Some(first) = &first {
                    let error = largest(&here, first);
                    if error > bar {
                        failures.push(format!("{bend} {head} {angles:?}: {error:e}"));
                    }
                } else {
                    first = Some(here);
                }
            }
        }
    }
    assert!(failures.is_empty(), "{failures:#?}");
}
