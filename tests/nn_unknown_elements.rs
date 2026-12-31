// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! An element that the model was not trained on keeps the parameters of g-xTB,
//! and no trained atom reads it: the energy, forces, stress and Hessian do not
//! depend on the untrained weights of its row, and the shifts of every other
//! atom are those it has without it. For closed and open shells, molecules and
//! cells, the unknown atom as a neighbour, far away and in the middle of trained
//! atoms (TiCl4), two unknown kinds bound to each other, elements missing from
//! the list and elements listed without training, with and without a density
//! head, and for both widths of the network. Where nothing is known the results
//! are those of g-xTB.

mod nn_support;

use gxtb_rs::calculator::periodic_analytic_stress;
use gxtb_rs::molecule::Molecule;
use gxtb_rs::nn::{NnModel, implemented_classes};
use gxtb_rs::periodic::Lattice;
use nn_support::*;
use std::sync::Arc;

struct System {
    name: &'static str,
    structure: Molecule,
    trained: Vec<u8>,
}

impl System {
    fn is_known(&self, atom: usize) -> bool {
        self.trained
            .contains(&self.structure.atoms()[atom].atomic_number)
    }

    /// The atoms outside the training and the others.
    fn split(&self) -> (Vec<usize>, Vec<usize>) {
        (0..self.structure.len()).partition(|&atom| !self.is_known(atom))
    }

    fn unknown_kinds(&self) -> Vec<u8> {
        let (unknown, _) = self.split();
        let mut kinds: Vec<u8> = unknown
            .iter()
            .map(|&a| self.structure.atoms()[a].atomic_number)
            .collect();
        kinds.sort_unstable();
        kinds.dedup();
        kinds
    }
}

fn systems() -> Vec<System> {
    let near = [
        (8, [0.0, 0.05, 0.02]),
        (1, [1.43, 0.1, 1.11]),
        (9, [-1.98, -0.55, 1.86]),
    ];
    let complex = |x: f64| {
        molecule(
            &[
                (8, [0.0, 0.05, 0.02]),
                (1, [1.43, 0.1, 1.11]),
                (1, [-1.38, -0.05, 1.16]),
                (9, [x, 0.4, -3.9]),
            ],
            -1,
            1,
        )
    };
    let crystal = molecule(&near, 0, 1).with_cell(
        Lattice::new([[5.9, 0.0, 0.0], [0.3, 7.1, 0.0], [-0.2, 0.25, 6.9]]).expect("cell"),
    );
    // Titanium in the middle of four trained atoms that touch nothing else.
    let tetrachloride = molecule(
        &[
            (22, [0.02, -0.03, 0.05]),
            (17, [2.41, 2.36, 2.38]),
            (17, [2.33, -2.40, -2.37]),
            (17, [-2.42, 2.35, -2.36]),
            (17, [-2.37, -2.39, 2.43]),
        ],
        0,
        1,
    );
    // Two unknown kinds, bound to each other and one of them to oxygen.
    let two_kinds = molecule(
        &[
            (1, [-1.45, 1.02, 0.31]),
            (8, [0.0, 0.03, -0.02]),
            (16, [3.02, 0.55, 0.12]),
            (9, [4.15, -2.18, -0.24]),
        ],
        0,
        1,
    );
    let nothing_known = molecule(&[(17, [0.1, 0.0, -0.05]), (9, [0.2, 0.1, 3.05])], 0, 1);
    let water = || vec![1, 8];
    [
        ("closed shell", molecule(&near, 0, 1), water()),
        ("doublet", molecule(&near, 1, 2), water()),
        ("neighbour without a bond", complex(0.6), water()),
        ("far away", complex(45.0), water()),
        ("cell", crystal, water()),
        ("unknown centre", tetrachloride, vec![17]),
        ("two unknown kinds", two_kinds, water()),
        ("nothing known", nothing_known, water()),
    ]
    .into_iter()
    .map(|(name, structure, trained)| System {
        name,
        structure,
        trained,
    })
    .collect()
}

/// Models that know the trained elements of `system` only: the others missing
/// from the list, and listed without training.
fn models(system: &System) -> Vec<(String, NnModel)> {
    let mut out = Vec::new();
    let known: Vec<(u8, [f64; 3])> = match system.trained[..] {
        [17] => vec![(17, [0.0; 3]), (17, [3.7, 0.2, 0.0])],
        _ => water()
            .atoms()
            .iter()
            .map(|atom| (atom.atomic_number, atom.position))
            .collect(),
    };
    let mut listed_atoms = known.clone();
    for (k, kind) in system.unknown_kinds().into_iter().enumerate() {
        listed_atoms.push((kind, [-2.6, 0.3, 3.1 * k as f64]));
    }
    let neutral = |atoms: &[(u8, [f64; 3])]| {
        let electrons: u32 = atoms.iter().map(|&(z, _)| u32::from(z)).sum();
        molecule(atoms, 0, 1 + (electrons % 2) as u8)
    };
    for channels in [8, 32] {
        for listed in [false, true] {
            for head in [false, true] {
                let basis = neutral(if listed { &listed_atoms } else { &known });
                let global = ["h0_kshell", "tb3_kshell"];
                let built = if head {
                    density_model(&basis, channels, 0.6, &global)
                } else {
                    model(&basis, channels, 0.6, &global)
                };
                let mut built = Arc::unwrap_or_clone(built);
                built.covered_elements = system.trained.clone();
                out.push((
                    format!("{channels} channels, listed {listed}, head {head}"),
                    built,
                ));
            }
        }
    }
    out
}

/// `model` with other weights in the rows of `kinds`: their own or, for an
/// element that is not listed, the shared one.
fn retouched(model: &NnModel, kinds: &[u8]) -> NnModel {
    let mut other = model.clone();
    let mut rows: Vec<usize> = kinds
        .iter()
        .map(|kind| {
            model
                .species()
                .binary_search(kind)
                .unwrap_or(model.species().len())
        })
        .collect();
    rows.dedup();
    let mut touched = 0;
    for tensor in model.tensor_layout() {
        let per_element = tensor.name == "embedding"
            || tensor.name.ends_with(".product")
            || tensor.name.ends_with(".skip");
        if per_element {
            let width = tensor.len / tensor.shape[0];
            for row in &rows {
                let start = tensor.offset + row * width;
                for (i, value) in other.parameters[start..start + width]
                    .iter_mut()
                    .enumerate()
                {
                    *value += 0.7 - 0.31 * (i % 5) as f64;
                }
            }
            touched += 1;
        }
    }
    assert!(touched >= 3, "the rows of the elements were not found");
    other
}

fn bits(values: &[f64]) -> Vec<u64> {
    values.iter().map(|v| v.to_bits()).collect()
}

/// Every shift of `atoms`, in the order of the classes. A value of the whole
/// structure belongs to no atom.
fn shifts_of(model: &NnModel, molecule: &Molecule, atoms: &[usize]) -> Vec<f64> {
    let shifts = model.predict(molecule).expect("shifts");
    let mut out = Vec::new();
    for class in implemented_classes() {
        let Some(raw) = shifts.raw(class.id) else {
            continue;
        };
        if class.layout.is_global() {
            continue;
        }
        let width = raw.len() / molecule.len();
        assert_eq!(raw.len(), width * molecule.len(), "{}", class.id);
        for &atom in atoms {
            out.extend(&raw[atom * width..(atom + 1) * width]);
        }
    }
    out
}

#[test]
fn an_unknown_element_has_no_shift_and_no_part_in_those_of_the_others() {
    for system in systems() {
        let (name, structure) = (system.name, &system.structure);
        let (unknown, others) = system.split();
        assert!(!unknown.is_empty(), "{name}");
        // The network reads no charge, so any valid one will do.
        let without = (!others.is_empty()).then(|| {
            let atoms: Vec<_> = others
                .iter()
                .map(|&a| structure.atoms()[a].clone())
                .collect();
            let electrons: u32 = atoms.iter().map(|a| u32::from(a.atomic_number)).sum();
            let rest = Molecule::with_charge_and_multiplicity(atoms, 0, 1 + (electrons % 2) as u8)
                .expect("the rest");
            match structure.cell() {
                Some(cell) => rest.with_cell(cell.clone()),
                None => rest,
            }
        });
        let kept: Vec<usize> = (0..others.len()).collect();
        for (kind, model) in models(&system) {
            let own = shifts_of(&model, structure, &unknown);
            assert!(
                !own.is_empty() && own.iter().all(|&x| x == 0.0),
                "{name}, {kind}"
            );
            let Some(without) = &without else {
                continue;
            };
            let here = shifts_of(&model, structure, &others);
            assert!(here.iter().any(|&x| x != 0.0), "{name}, {kind}: silent");
            assert_eq!(
                bits(&here),
                bits(&shifts_of(&model, without, &kept)),
                "{name}, {kind}"
            );
        }
    }
}

/// Without a trained atom NN-xTB is g-xTB: energy, forces and Hessian.
#[test]
fn a_structure_of_unknown_elements_has_the_results_of_plain_gxtb() {
    let system = systems()
        .into_iter()
        .find(|system| system.name == "nothing known")
        .expect("system");
    let structure = &system.structure;
    assert!(system.split().1.is_empty());
    let point = |mut options: gxtb_rs::integrals::GeneratedScfOptions| {
        options.include_derivative_buffers = true;
        calculator()
            .calculate_with_generated_scf(structure, options)
            .expect("point")
    };
    let hessian = |options: &gxtb_rs::integrals::GeneratedScfOptions| {
        gxtb_rs::hessian::analytic_hessian_report(&calculator(), structure, options)
            .expect("Hessian")
            .cartesian
    };
    let (plain, plain_hessian) = (point(options()), hessian(&options()));
    for (kind, model) in models(&system) {
        let options = following(&Arc::new(model), structure);
        let here = point(options.clone());
        assert!(
            (here.energy.total() - plain.energy.total()).abs() < 1.0e-12,
            "{kind}"
        );
        for (a, b) in here
            .gradient
            .iter()
            .flatten()
            .zip(plain.gradient.iter().flatten())
        {
            assert!((a - b).abs() < 1.0e-11, "{kind}: {a} {b}");
        }
        let here = hessian(&options);
        for row in 0..3 * structure.len() {
            for column in 0..3 * structure.len() {
                let (a, b) = (here[(row, column)], plain_hessian[(row, column)]);
                assert!((a - b).abs() < 1.0e-9, "{kind}: {a} {b}");
            }
        }
    }
}

#[test]
fn no_result_depends_on_the_untrained_weights() {
    for system in systems() {
        let (name, structure) = (system.name, &system.structure);
        for (kind, model) in models(&system) {
            // The width picks the network's code before a cell plays a part,
            // and the first test compares both widths in the cell.
            if name == "cell" && kind.starts_with("32 ") {
                continue;
            }
            let results = |model: NnModel| -> Vec<f64> {
                let options = following(&Arc::new(model), structure);
                let mut with_forces = options.clone();
                with_forces.include_derivative_buffers = true;
                let point = calculator()
                    .calculate_with_generated_scf(structure, with_forces)
                    .expect("point");
                let mut out = vec![point.energy.total()];
                out.extend(point.gradient.concat());
                if structure.cell().is_some() {
                    out.extend(
                        periodic_analytic_stress(&calculator(), structure, &options)
                            .expect("stress")
                            .concat(),
                    );
                }
                out
            };
            let here = results(model.clone());
            assert_eq!(
                bits(&here),
                bits(&results(retouched(&model, &system.unknown_kinds()))),
                "{name}, {kind}"
            );
        }
    }
}

/// The unknown atom moves too: its force is that of g-xTB at the shifts of the
/// others, and the Hessian is the derivative of the forces.
#[test]
fn the_forces_and_the_hessian_beside_an_unknown_element_are_derivatives() {
    for system in systems() {
        let (name, structure) = (system.name, &system.structure);
        if name == "far away" {
            continue;
        }
        let along: Vec<[f64; 3]> = (0..structure.len())
            .map(|a| {
                [
                    0.3 - 0.2 * a as f64,
                    0.15 * a as f64,
                    -0.25 + 0.2 * a as f64,
                ]
            })
            .collect();
        for (kind, model) in models(&system)
            .into_iter()
            .filter(|(kind, _)| kind.starts_with("8 "))
        {
            // An element without a row and one without training end in the same
            // mask; the small molecules have both, the two large cases one each.
            if name == "cell" && kind.contains("listed false")
                || name == "unknown centre" && kind.contains("listed true")
            {
                continue;
            }
            let model = Arc::new(model);
            let point = |t: f64| {
                let moved = displaced(structure, &along, t);
                let mut options = following(&model, &moved);
                options.include_derivative_buffers = true;
                calculator()
                    .calculate_with_generated_scf(&moved, options)
                    .expect("point")
            };
            let force: f64 = point(0.0)
                .gradient
                .iter()
                .flatten()
                .zip(along.iter().flatten())
                .map(|(g, v)| g * v)
                .sum();
            let expected = five_point(5.0e-3, |t| vec![point(t).energy.total()])[0];
            assert!(
                (force - expected).abs() < 1.0e-8,
                "{name}, {kind}: {force} {expected}"
            );
            let hessian = gxtb_rs::nn::consistent_hessian(
                &calculator(),
                &model,
                structure,
                &options(),
                &Default::default(),
            )
            .expect("Hessian")
            .cartesian;
            let slope = five_point(5.0e-3, |t| point(t).gradient.concat());
            for (row, expected) in slope.iter().enumerate() {
                let value: f64 = along
                    .iter()
                    .flatten()
                    .enumerate()
                    .map(|(column, v)| hessian[(row, column)] * v)
                    .sum();
                assert!(
                    (value - expected).abs() < 1.0e-6,
                    "{name}, {kind}, row {row}: {value} {expected}"
                );
            }
        }
    }
}
