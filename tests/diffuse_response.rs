// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! The response with diffuse functions: limits with a known answer, values of
//! an independent implementation, symmetries, analytic against difference
//! derivatives, and refusals.

use gxtb_rs::hessian::HessianMethod;
use gxtb_rs::nn::NnParameterShifts;
use gxtb_rs::periodic::Lattice;
use gxtb_rs::response::diffuse::{
    DiffuseElement, DiffuseOptions, DiffuseParameters, DiffuseShell, diffuse_polarizability,
    diffuse_polarizability_from_state, diffuse_raman, diffuse_raman_from_state,
};
use gxtb_rs::solvation::SolvationRequest;
use gxtb_rs::vibrational::{VibrationalOptions, vibrational_analysis};
use gxtb_rs::{Atom, GeneratedScfOptions, GxtbCalculator, Molecule, ParameterStore};

type Tensor = [[f64; 3]; 3];

/// Rounding of the tabulated values of the independent implementation.
const VALUE_TOLERANCE: f64 = 1e-5;

fn calculator() -> GxtbCalculator {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/data/parameters");
    GxtbCalculator::new(ParameterStore::from_path(path).expect("parameters"))
}

fn tight() -> GeneratedScfOptions {
    let mut options = GeneratedScfOptions::default();
    options.scf.energy_tolerance = 1e-12;
    options.scf.density_tolerance = 1e-10;
    options.scf.residual_tolerance = 1e-10;
    options.scc_charge_tolerance = 1e-12;
    options
}

fn molecule(atoms: &[(u8, [f64; 3])], charge: i32) -> Molecule {
    Molecule::new(
        atoms
            .iter()
            .map(|&(atomic_number, position)| Atom {
                atomic_number,
                position,
            })
            .collect(),
        charge,
    )
    .expect("molecule")
}

/// Equilibrium structures (bohr) of the reference calculations.
fn water() -> Vec<(u8, [f64; 3])> {
    let (r, half) = (0.9578 / 0.529177210544, (104.4776_f64 / 2.0).to_radians());
    vec![
        (8, [0.0, 0.0, 0.0]),
        (1, [r * half.sin(), 0.0, r * half.cos()]),
        (1, [-r * half.sin(), 0.0, r * half.cos()]),
    ]
}

/// A structure without symmetry that has all four elements.
fn distorted_formamide() -> Vec<(u8, [f64; 3])> {
    let scale = 1.0 / 0.529177210544;
    [
        (6, [0.02, 0.01, 0.05]),
        (8, [1.21, -0.03, 0.0]),
        (7, [-0.68, 1.18, -0.04]),
        (1, [-0.58, -0.94, 0.1]),
        (1, [-1.69, 1.2, 0.12]),
        (1, [-0.18, 2.05, -0.15]),
    ]
    .map(|(z, p): (u8, [f64; 3])| (z, p.map(|x| x * scale)))
    .to_vec()
}

fn largest(a: &Tensor, b: &Tensor) -> f64 {
    a.iter()
        .flatten()
        .zip(b.iter().flatten())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f64::max)
}

fn rotate(r: &Tensor, t: &Tensor) -> Tensor {
    std::array::from_fn(|i| {
        std::array::from_fn(|j| {
            (0..3)
                .flat_map(|k| (0..3).map(move |l| (k, l)))
                .map(|(k, l)| r[i][k] * r[j][l] * t[k][l])
                .sum()
        })
    })
}

fn rotation() -> Tensor {
    let ((s, c), (u, v)) = (0.7_f64.sin_cos(), (-0.4_f64).sin_cos());
    [[c, -s, 0.0], [s * v, c * v, -u], [s * u, c * u, v]]
}

fn without_added_functions() -> DiffuseOptions {
    let mut options = DiffuseOptions::default();
    for element in options.parameters.elements.values_mut() {
        element.shells.clear();
    }
    options.parameters.parent_coulomb = 0.0;
    options
}

#[test]
fn without_added_functions_the_result_is_the_g_xtb_response() {
    let (calculator, options) = (calculator(), without_added_functions());
    let system = molecule(&distorted_formamide(), 0);
    let raman = diffuse_raman(&calculator, &system, &tight(), &options).expect("diffuse");
    assert_eq!(raman.polarizability.added_functions, 0);
    let alpha = calculator
        .static_polarizability(&system, &tight())
        .expect("standard polarizability");
    let error = largest(&raman.polarizability.tensor, &alpha.tensor);
    assert!(error < 1e-7, "{error:.2e}");
    let standard = gxtb_rs::response::raman::analytic_raman_tensor(&calculator, &system, &tight())
        .expect("standard Raman");
    for (a, b) in raman.dalpha_dr.iter().zip(&standard.dalpha_dr) {
        assert!(largest(a, b) < 1e-6, "{a:?} {b:?}");
    }
    assert!(raman.converged && raman.max_residual < 1e-9);
}

// BEGIN prototype
/// Name, charge, atoms (bohr) and the elements xx, yy, zz, xy, xz, yz from the
/// dense Python prototype of the model with the standard parameters.
type Atoms = &'static [(u8, [f64; 3])];
const PROTOTYPE_VALUES: &[(&str, i32, Atoms, [f64; 6])] = &[
    (
        "hydrogen",
        0,
        &[(1, [0.0, 0.0, 0.0]), (1, [0.0, 0.0, 1.401043])],
        [4.651779, 4.651779, 6.54598, 0.0, 0.0, 0.0],
    ),
    (
        "nitrogen",
        0,
        &[(7, [0.0, 0.0, 0.0]), (7, [0.0, 0.0, 2.074352])],
        [10.324643, 10.324643, 15.025183, 0.0, 0.0, 0.0],
    ),
    (
        "water",
        0,
        &[
            (8, [0.0, 0.0, 0.0]),
            (1, [1.430915, 0.0, 1.108381]),
            (1, [-1.430915, 0.0, 1.108381]),
        ],
        [10.138002, 8.782573, 8.903516, 0.0, 0.0, 0.0],
    ),
    (
        "ammonia",
        0,
        &[
            (7, [0.0, 0.0, 0.0]),
            (1, [1.770974, 0.0, 0.719754]),
            (1, [-0.885487, 1.533708, 0.719754]),
            (1, [-0.885487, -1.533708, 0.719754]),
        ],
        [13.544888, 13.544886, 13.494617, 0.0, 1e-06, 0.0],
    ),
    (
        "hydrogen cyanide",
        0,
        &[
            (1, [0.0, 0.0, 0.0]),
            (6, [0.0, 0.0, 2.013503]),
            (7, [0.0, 0.0, 4.192735]),
        ],
        [14.741202, 14.741202, 21.551108, 0.0, 0.0, 0.0],
    ),
    (
        "ethene",
        0,
        &[
            (6, [0.0, 0.0, 1.25714]),
            (6, [0.0, 0.0, -1.25714]),
            (1, [1.741893, 0.0, 2.322484]),
            (1, [-1.741893, 0.0, 2.322484]),
            (1, [1.741893, 0.0, -2.322484]),
            (1, [-1.741893, 0.0, -2.322484]),
        ],
        [25.006104, 22.072112, 34.054833, 0.0, 0.0, 0.0],
    ),
    (
        "carbon dioxide",
        0,
        &[
            (8, [0.0, 0.0, 0.0]),
            (6, [0.0, 0.0, 2.192082]),
            (8, [0.0, 0.0, 4.384165]),
        ],
        [12.759824, 12.759824, 27.599056, 0.0, 0.0, 0.0],
    ),
    (
        "formamide without symmetry",
        0,
        &[
            (6, [0.037795, 0.018897, 0.094486]),
            (8, [2.286569, -0.056692, 0.0]),
            (7, [-1.285014, 2.229877, -0.075589]),
            (1, [-1.096041, -1.776343, 0.188973]),
            (1, [-3.193637, 2.267671, 0.226767]),
            (1, [-0.340151, 3.873939, -0.283459]),
        ],
        [
            32.660151, 28.492897, 20.035531, -4.69687, -0.187212, -0.492943,
        ],
    ),
    (
        "ammonium",
        1,
        &[
            (7, [0.0, 0.0, 0.0]),
            (1, [1.118528, 1.118528, 1.118528]),
            (1, [1.118528, -1.118528, -1.118528]),
            (1, [-1.118528, 1.118528, -1.118528]),
            (1, [-1.118528, -1.118528, 1.118528]),
        ],
        [8.733054, 8.733054, 8.733054, 0.0, 0.0, 0.0],
    ),
    (
        "cyanide",
        -1,
        &[(6, [0.0, 0.0, 0.0]), (7, [0.0, 0.0, 2.224208])],
        [24.436576, 24.436576, 22.457375, 0.0, 0.0, 0.0],
    ),
    (
        "nitrite",
        -1,
        &[
            (7, [0.0, 0.0, 0.0]),
            (8, [2.022952, 0.0, 1.259125]),
            (8, [-2.022952, 0.0, 1.259125]),
        ],
        [31.351554, 19.65299, 21.068651, 0.0, 0.0, 0.0],
    ),
    (
        "formate",
        -1,
        &[
            (6, [0.0, 0.0, 0.0]),
            (1, [0.0, 0.0, -2.135391]),
            (8, [2.135391, 0.0, 1.001555]),
            (8, [-2.135391, 0.0, 1.001555]),
        ],
        [33.559975, 22.508897, 28.511178, 0.0, 0.0, 0.0],
    ),
    (
        "oxonium",
        1,
        &[
            (8, [0.0, 0.0, 0.188973]),
            (1, [1.776343, 0.0, -0.321253]),
            (1, [-0.888171, 1.538358, -0.321253]),
            (1, [-0.888171, -1.538358, -0.321253]),
        ],
        [7.046531, 7.04653, 4.675116, 0.0, 0.0, 0.0],
    ),
    (
        "carbon monoxide",
        0,
        &[(6, [0.0, 0.0, 0.0]), (8, [0.0, 0.0, 2.132181])],
        [12.291205, 12.291205, 14.735399, 0.0, 0.0, 0.0],
    ),
    (
        "methanol",
        0,
        &[
            (6, [-0.09, 1.25, 0.0]),
            (8, [-0.09, -1.43, 0.0]),
            (1, [-1.96, 1.87, 0.0]),
            (1, [0.83, 1.99, 1.68]),
            (1, [0.83, 1.99, -1.68]),
            (1, [1.61, -2.01, 0.0]),
        ],
        [19.626448, 22.052789, 19.199984, -0.810762, 0.0, 0.0],
    ),
];

/// Anions whose highest electrons are bound by about 1 eV or less: the prototype
/// finds a negative eigenvalue of the response operator.
const UNSTABLE: &[(&str, i32, Atoms)] = &[
    (
        "hydroxide",
        -1,
        &[(8, [0.0, 0.0, 0.0]), (1, [0.0, 0.0, 1.822263])],
    ),
    (
        "amide",
        -1,
        &[
            (7, [0.0, 0.0, 0.0]),
            (1, [1.511781, 0.0, 1.228322]),
            (1, [-1.511781, 0.0, 1.228322]),
        ],
    ),
    (
        "methanide",
        -1,
        &[
            (6, [0.0, 0.0, 0.566918]),
            (1, [1.946418, 0.0, -0.188973]),
            (1, [-0.973209, 1.685647, -0.188973]),
            (1, [-0.973209, -1.685647, -0.188973]),
        ],
    ),
];
// END prototype

#[test]
fn values_match_an_independent_dense_implementation() {
    let calculator = calculator();
    for &(name, charge, atoms, expected) in PROTOTYPE_VALUES {
        let alpha = diffuse_polarizability(
            &calculator,
            &molecule(atoms, charge),
            &tight(),
            &DiffuseOptions::default(),
        )
        .expect(name);
        let [xx, yy, zz, xy, xz, yz] = expected;
        let reference = [[xx, xy, xz], [xy, yy, yz], [xz, yz, zz]];
        let error = largest(&alpha.tensor, &reference);
        assert!(
            error < VALUE_TOLERANCE,
            "{name}: {error:.1e} {:?}",
            alpha.tensor
        );
        assert!((alpha.isotropic() - (xx + yy + zz) / 3.0).abs() < VALUE_TOLERANCE);
        assert!(alpha.converged && alpha.iterations > 0 && alpha.dropped_functions == 0);
    }
}

#[test]
fn weakly_bound_anions_are_refused_as_unstable() {
    let (calculator, options) = (calculator(), DiffuseOptions::default());
    for &(name, charge, atoms) in UNSTABLE {
        let system = molecule(atoms, charge);
        for error in [
            diffuse_polarizability(&calculator, &system, &tight(), &options).err(),
            diffuse_raman(&calculator, &system, &tight(), &options).err(),
        ] {
            assert!(error.expect(name).to_string().contains("is not stable"));
        }
    }
}

#[test]
fn the_analytic_derivative_matches_differences_of_the_polarizability() {
    let (calculator, options) = (calculator(), DiffuseOptions::default());
    let atoms = distorted_formamide();
    let raman =
        diffuse_raman(&calculator, &molecule(&atoms, 0), &tight(), &options).expect("raman");
    let at = |coordinate: usize, shift: f64| {
        let mut moved = atoms.clone();
        moved[coordinate / 3].1[coordinate % 3] += shift;
        diffuse_polarizability(&calculator, &molecule(&moved, 0), &tight(), &options)
            .expect("displaced")
            .tensor
    };
    let h = 4e-3;
    for coordinate in 0..3 * atoms.len() {
        let (p1, m1) = (at(coordinate, h), at(coordinate, -h));
        let (p2, m2) = (at(coordinate, 2.0 * h), at(coordinate, -2.0 * h));
        let numeric: Tensor = std::array::from_fn(|i| {
            std::array::from_fn(|j| {
                (8.0 * (p1[i][j] - m1[i][j]) - (p2[i][j] - m2[i][j])) / (12.0 * h)
            })
        });
        let error = largest(&raman.dalpha_dr[coordinate], &numeric);
        assert!(error < 2e-6, "coordinate {coordinate}: {error:.2e}");
    }
}

#[test]
fn tensors_follow_translation_rotation_and_atom_order() {
    let (calculator, options) = (calculator(), DiffuseOptions::default());
    let atoms = distorted_formamide();
    let base = diffuse_raman(&calculator, &molecule(&atoms, 0), &tight(), &options).expect("base");
    // The sum over atoms is the response to a translation.
    for axis in 0..3 {
        let mut sum = [[0.0; 3]; 3];
        for atom in 0..atoms.len() {
            for i in 0..3 {
                for j in 0..3 {
                    sum[i][j] += base.dalpha_dr[3 * atom + axis][i][j];
                }
            }
        }
        assert!(
            largest(&sum, &[[0.0; 3]; 3]) < 1e-6,
            "translation {axis}: {sum:?}"
        );
    }
    // The torque-like sum is the commutator of the tensor with the generator.
    let alpha = &base.polarizability.tensor;
    for (x, y) in [(0, 1), (1, 2), (2, 0)] {
        let mut sum = [[0.0; 3]; 3];
        for (atom, (_, r)) in atoms.iter().enumerate() {
            for i in 0..3 {
                for j in 0..3 {
                    sum[i][j] += r[x] * base.dalpha_dr[3 * atom + y][i][j]
                        - r[y] * base.dalpha_dr[3 * atom + x][i][j];
                }
            }
        }
        let mut generator = [[0.0; 3]; 3];
        generator[y][x] = 1.0;
        generator[x][y] = -1.0;
        let expected: Tensor = std::array::from_fn(|i| {
            std::array::from_fn(|j| {
                (0..3)
                    .map(|k| generator[i][k] * alpha[k][j] + generator[j][k] * alpha[i][k])
                    .sum()
            })
        });
        assert!(
            largest(&sum, &expected) < 1e-6,
            "rotation {x}{y}: {sum:?} {expected:?}"
        );
    }
    let r = rotation();
    let moved: Vec<(u8, [f64; 3])> = atoms
        .iter()
        .rev()
        .map(|&(z, p)| {
            let turned: [f64; 3] =
                std::array::from_fn(|i| (0..3).map(|k| r[i][k] * p[k]).sum::<f64>());
            (z, [turned[0] + 11.0, turned[1] - 7.0, turned[2] + 3.0])
        })
        .collect();
    let other = diffuse_polarizability(&calculator, &molecule(&moved, 0), &tight(), &options)
        .expect("moved");
    assert!(largest(&other.tensor, &rotate(&r, alpha)) < 1e-6);
}

#[test]
fn distant_molecules_have_additive_polarizabilities() {
    let (calculator, options) = (calculator(), DiffuseOptions::default());
    let alpha = |atoms: &[(u8, [f64; 3])]| {
        diffuse_polarizability(&calculator, &molecule(atoms, 0), &tight(), &options)
            .expect("polarizability")
            .tensor
    };
    // Nitrogen has no dipole, so the neighbour does not polarise it.
    let nitrogen = |y: f64| [(7, [-1.037, y, 0.0]), (7, [1.037, y, 0.0])];
    let single = alpha(&nitrogen(0.0));
    let sum: Tensor = std::array::from_fn(|i| std::array::from_fn(|j| 2.0 * single[i][j]));
    // Two induced dipoles α change the total by about 2 α² / R³ across the
    // axis and twice that along it, at every distance.
    for distance in [25.0, 50.0, 100.0, 200.0_f64] {
        let double = alpha(&[nitrogen(0.0), nitrogen(distance)].concat());
        for (axis, factor) in [(0, -2.0), (1, 4.0), (2, -2.0)] {
            let change = (double[axis][axis] - sum[axis][axis]) * distance.powi(3);
            let expected = factor * single[axis][axis].powi(2);
            // Higher multipoles enter at higher orders of 1/R, and the change
            // meets rounding at the far end.
            let slack = 0.1 * expected.abs() + 2e-7 * distance.powi(3);
            assert!(
                (change - expected).abs() < slack,
                "R {distance} axis {axis}: {change} {expected}"
            );
        }
    }
}

#[test]
fn charged_closed_shells_and_single_atoms_are_covered() {
    let calculator = calculator();
    let mut ammonium = vec![(7, [0.0, 0.0, 0.0])];
    let d = 1.02 / 0.529177210544 / 3.0_f64.sqrt();
    for s in [
        [1.0, 1.0, 1.0],
        [1.0, -1.0, -1.0],
        [-1.0, 1.0, -1.0],
        [-1.0, -1.0, 1.0],
    ] {
        ammonium.push((1, s.map(|x: f64| x * d)));
    }
    let alpha = diffuse_polarizability(
        &calculator,
        &molecule(&ammonium, 1),
        &tight(),
        &DiffuseOptions::default(),
    )
    .expect("ammonium")
    .tensor;
    // A cubic group leaves a multiple of the unit matrix.
    assert!((alpha[0][0] - alpha[1][1]).abs() < 1e-7 && (alpha[0][0] - alpha[2][2]).abs() < 1e-7);
    assert!(alpha[0][1].abs() < 1e-7 && alpha[0][0] > 0.0);

    let mut options = DiffuseOptions::default();
    options.parameters.elements.insert(
        10,
        DiffuseElement {
            shells: vec![DiffuseShell {
                angular_momentum: 2,
                exponent: 0.6,
                kinetic_scale: 0.4,
            }],
            coupling: 0.1,
            width: 2.0,
        },
    );
    let atom = diffuse_raman(
        &calculator,
        &molecule(&[(10, [0.3, 0.1, -0.2])], 0),
        &tight(),
        &options,
    )
    .expect("neon");
    let alpha = atom.polarizability.tensor;
    assert!((alpha[0][0] - alpha[1][1]).abs() < 1e-8 && (alpha[0][0] - alpha[2][2]).abs() < 1e-8);
    assert!(alpha[0][0] > 0.0 && atom.polarizability.added_functions == 5);
    for row in &atom.dalpha_dr {
        assert!(largest(row, &[[0.0; 3]; 3]) < 1e-9);
    }
}

#[test]
fn each_added_shell_raises_the_polarizability() {
    let calculator = calculator();
    let system = molecule(&distorted_formamide(), 0);
    let mut options = DiffuseOptions::default();
    // The variational bound holds for a fixed operator: every added function
    // then enlarges the space, so no eigenvalue of the tensor can fall. The
    // moment widths and the parent Coulomb factor do not depend on the shells.
    let complete = options.parameters.clone();
    for element in options.parameters.elements.values_mut() {
        element.shells.clear();
    }
    let along = [
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [0.6, -0.5, 0.3],
    ];
    let measure = |options: &DiffuseOptions| {
        let t = diffuse_polarizability(&calculator, &system, &tight(), options)
            .expect("polarizability")
            .tensor;
        along.map(|v| {
            (0..3)
                .flat_map(|i| (0..3).map(move |j| (i, j)))
                .map(|(i, j)| v[i] * v[j] * t[i][j])
                .sum::<f64>()
        })
    };
    let mut previous = measure(&options);
    let mut steps = 0;
    for (&z, element) in &complete.elements {
        for &shell in &element.shells {
            options
                .parameters
                .elements
                .get_mut(&z)
                .expect("element")
                .shells
                .push(shell);
            let next = measure(&options);
            for (a, b) in next.iter().zip(&previous) {
                assert!(
                    *a > b - 1e-9,
                    "element {z}, {shell:?}: {next:?} after {previous:?}"
                );
            }
            assert!(
                next[0] > previous[0] + 1e-3,
                "element {z}, {shell:?} changed nothing"
            );
            previous = next;
            steps += 1;
        }
    }
    assert_eq!(steps, 11);
    assert_eq!(options.parameters, complete);
}

#[test]
fn a_repeated_shell_is_dropped_for_every_element_and_angular_momentum() {
    let calculator = calculator();
    let system = molecule(&distorted_formamide(), 0);
    let run = |options: &DiffuseOptions| {
        diffuse_polarizability(&calculator, &system, &tight(), options).expect("polarizability")
    };
    let base = run(&DiffuseOptions::default());
    for (z, count) in [(1, 3), (6, 1), (7, 1), (8, 1)] {
        for shell in DiffuseParameters::standard().elements[&z].shells.clone() {
            let mut options = DiffuseOptions::default();
            options
                .parameters
                .elements
                .get_mut(&z)
                .expect("element")
                .shells
                .push(shell);
            let twice = run(&options);
            let extra = count * (2 * shell.angular_momentum + 1);
            assert_eq!(twice.added_functions, base.added_functions + extra);
            assert_eq!(twice.dropped_functions, extra, "element {z}, {shell:?}");
            assert!(
                largest(&twice.tensor, &base.tensor) < 1e-6,
                "element {z}, {shell:?}"
            );
        }
    }
}

#[test]
fn every_parameter_reaches_the_polarizability() {
    let calculator = calculator();
    let system = molecule(&distorted_formamide(), 0);
    let run = |parameters: DiffuseParameters| {
        let options = DiffuseOptions {
            parameters,
            ..Default::default()
        };
        diffuse_polarizability(&calculator, &system, &tight(), &options)
            .expect("polarizability")
            .tensor
    };
    let standard = DiffuseParameters::standard();
    let base = run(standard.clone());
    type Edit = Box<dyn Fn(&mut DiffuseParameters)>;
    let mut edits: Vec<(String, Edit)> = vec![
        (
            "width ratio".into(),
            Box::new(|p| p.parent_width_ratio *= 1.1),
        ),
        (
            "parent Coulomb".into(),
            Box::new(|p| p.parent_coulomb *= 1.1),
        ),
    ];
    for (&z, element) in &standard.elements {
        edits.push((
            format!("coupling {z}"),
            Box::new(move |p| {
                p.elements.get_mut(&z).expect("element").coupling *= 1.1;
            }),
        ));
        edits.push((
            format!("width {z}"),
            Box::new(move |p| {
                p.elements.get_mut(&z).expect("element").width *= 1.1;
            }),
        ));
        for l in 0..element.shells.len() {
            edits.push((
                format!("exponent {z} {l}"),
                Box::new(move |p| {
                    p.elements.get_mut(&z).expect("element").shells[l].exponent *= 1.1;
                }),
            ));
            edits.push((
                format!("kinetic scale {z} {l}"),
                Box::new(move |p| {
                    p.elements.get_mut(&z).expect("element").shells[l].kinetic_scale *= 1.1;
                }),
            ));
        }
    }
    assert_eq!(edits.len(), 2 + 4 * 2 + 11 * 2);
    // Ten per cent moves the tensor by more than the tolerance of the value
    // test, so that test sees a wrong entry in the table.
    for (name, edit) in edits {
        let mut changed = standard.clone();
        edit(&mut changed);
        let shift = largest(&run(changed), &base);
        assert!(shift > 5.0 * VALUE_TOLERANCE, "{name}: {shift:.2e}");
    }
}

#[test]
fn the_vibrational_analysis_changes_only_the_raman_part() {
    let calculator = calculator();
    let system = molecule(&water(), 0);
    let analysis = |diffuse: Option<DiffuseOptions>| {
        vibrational_analysis(
            &calculator,
            &system,
            &tight(),
            &VibrationalOptions {
                ir: true,
                raman: true,
                diffuse,
                ..Default::default()
            },
        )
        .expect("analysis")
    };
    let (standard, diffuse) = (analysis(None), analysis(Some(DiffuseOptions::default())));
    let direct =
        diffuse_raman(&calculator, &system, &tight(), &DiffuseOptions::default()).expect("direct");
    for (a, b) in diffuse
        .dalpha_dr
        .as_ref()
        .expect("tensor")
        .iter()
        .zip(&direct.dalpha_dr)
    {
        assert!(largest(a, b) < 1e-8);
    }
    assert!(diffuse.converged);
    let unused = vibrational_analysis(
        &calculator,
        &system,
        &tight(),
        &VibrationalOptions {
            raman: false,
            diffuse: Some(DiffuseOptions::default()),
            ..Default::default()
        },
    );
    assert!(
        unused
            .expect_err("nothing would use it")
            .to_string()
            .contains("Raman activities only")
    );
    let mut changed = 0;
    for (a, b) in standard.modes.iter().zip(&diffuse.modes) {
        assert!((a.frequency_cm - b.frequency_cm).abs() < 1e-6);
        assert!(
            (a.ir_intensity_km_mol.expect("IR") - b.ir_intensity_km_mol.expect("IR")).abs() < 1e-6
        );
        let (s, d) = (
            a.raman_activity_a4_amu.expect("Raman"),
            b.raman_activity_a4_amu.expect("Raman"),
        );
        changed += usize::from((s - d).abs() > 1.0);
    }
    assert_eq!(changed, 3, "the three vibrations of water change");
}

fn solvent(cpcm: bool) -> SolvationRequest {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/data/parameters");
    if cpcm {
        SolvationRequest::cpcm_from_solvent_name(path, "water").expect("CPCM-X")
    } else {
        SolvationRequest::from_solvent_name(path, "water").expect("ALPB")
    }
}

fn refused_by_every_entry(
    calculator: &GxtbCalculator,
    system: &Molecule,
    options: &GeneratedScfOptions,
    name: &str,
) {
    let diffuse = DiffuseOptions::default();
    // An invalid Hessian method setting would be the first error of a run that
    // started with the Hessian.
    let mut vibrational = VibrationalOptions {
        raman: true,
        diffuse: Some(diffuse.clone()),
        ..Default::default()
    };
    vibrational.hessian.method = HessianMethod::Numerical;
    vibrational.hessian.step_bohr = f64::NAN;
    for (entry, error) in [
        (
            "polarizability",
            diffuse_polarizability(calculator, system, options, &diffuse).err(),
        ),
        (
            "raman",
            diffuse_raman(calculator, system, options, &diffuse).err(),
        ),
        (
            "vibrations",
            vibrational_analysis(calculator, system, options, &vibrational).err(),
        ),
    ] {
        let error = error
            .unwrap_or_else(|| panic!("{entry} took {name}"))
            .to_string();
        assert!(error.contains(name), "{entry}, {name}: {error}");
    }
}

#[test]
fn every_element_without_parameters_is_named_wherever_it_stands() {
    let calculator = calculator();
    for z in 1..=103_u8 {
        for place in 0..3 {
            let mut atoms = vec![(1, [0.0; 3]), (6, [0.0, 0.0, 4.0])];
            atoms.insert(place, (z, [0.0, 6.0, 0.0]));
            // An even and an odd number of electrons: the element comes first.
            let system = molecule(&atoms, 0);
            if [1, 6, 7, 8].contains(&z) {
                let known = gxtb_rs::response::diffuse::applies(
                    &system,
                    &tight(),
                    &DiffuseParameters::standard(),
                );
                assert!(!format!("{known:?}").contains("atomic number"), "{known:?}");
            } else {
                refused_by_every_entry(
                    &calculator,
                    &system,
                    &tight(),
                    &format!("atomic number {z};"),
                );
            }
        }
    }
}

#[test]
fn states_outside_the_model_are_refused_by_name() {
    let calculator = calculator();
    let system = molecule(&water(), 0);
    let edits: [(&str, &dyn Fn(&mut GeneratedScfOptions)); 7] = [
        ("a static electric field", &|o| {
            o.electric_field = Some([0.0, 0.0, 1e-3])
        }),
        ("an electronic temperature", &|o| {
            o.scf.electronic_kt = Some(1e-3)
        }),
        ("iterated q-vSZP basis charges", &|o| {
            o.iterate_qvszp_basis_charges = true
        }),
        ("a magnetic field", &|o| {
            o.magnetic_field = Some(gxtb_rs::magnetic::MagneticFieldRequest::new([
                0.0, 0.0, 1e-3,
            ]));
        }),
        ("implicit solvation", &|o| {
            o.solvation = Some(solvent(false))
        }),
        ("implicit solvation", &|o| o.solvation = Some(solvent(true))),
        ("an open-shell or unrestricted reference", &|o| {
            o.force_unrestricted = true
        }),
    ];
    for (name, edit) in edits {
        let mut options = tight();
        edit(&mut options);
        refused_by_every_entry(&calculator, &system, &options, name);
    }
    for multiplicity in [3, 5] {
        let open = Molecule::with_charge_and_multiplicity(system.atoms().to_vec(), 0, multiplicity)
            .expect("open shell");
        refused_by_every_entry(
            &calculator,
            &open,
            &tight(),
            "an open-shell or unrestricted reference",
        );
    }
    let mut cell = system.clone();
    cell.set_cell(Some(
        Lattice::new([[12.0, 0.0, 0.0], [0.0, 12.0, 0.0], [0.0, 0.0, 12.0]]).expect("cell"),
    ));
    let options = DiffuseOptions::default();
    for error in [
        diffuse_polarizability(&calculator, &cell, &tight(), &options).err(),
        diffuse_raman(&calculator, &cell, &tight(), &options).err(),
    ] {
        assert!(error.expect("cell").to_string().contains("a periodic cell"));
    }
    let cation =
        Molecule::with_charge_and_multiplicity(system.atoms().to_vec(), 1, 2).expect("ion");
    refused_by_every_entry(
        &calculator,
        &cation,
        &tight(),
        "an open-shell or unrestricted reference",
    );
    // The same ion without a stated multiplicity, and a bare proton.
    for (system, name) in [
        (molecule(&water(), 1), "an odd number of electrons"),
        (molecule(&water(), -1), "an odd number of electrons"),
        (molecule(&[(1, [0.0; 3])], 1), "no electron"),
    ] {
        refused_by_every_entry(&calculator, &system, &tight(), name);
    }
}

/// The derivative leaves out the motion of the shifts and says so. Without a
/// derivative, shifts that are zero change nothing.
#[test]
fn only_the_derivative_refuses_network_shifts() {
    let calculator = calculator();
    let system = molecule(&water(), 0);
    let diffuse = DiffuseOptions::default();
    let mut options = tight();
    options.nn_shifts = Some(NnParameterShifts::zeros(3, 4).into());
    let vibrational = VibrationalOptions {
        raman: true,
        diffuse: Some(diffuse.clone()),
        ..Default::default()
    };
    for error in [
        diffuse_raman(&calculator, &system, &options, &diffuse).err(),
        vibrational_analysis(&calculator, &system, &options, &vibrational).err(),
    ] {
        let error = error.expect("refused").to_string();
        assert!(error.contains("neural-network shifts"), "{error}");
    }
    let plain = diffuse_polarizability(&calculator, &system, &tight(), &diffuse).expect("plain");
    let zero = diffuse_polarizability(&calculator, &system, &options, &diffuse).expect("zero");
    for (a, b) in plain.tensor.iter().flatten().zip(zero.tensor.iter().flatten()) {
        assert!((a - b).abs() < 1e-9, "{a} {b}");
    }
}

#[test]
fn a_memory_limit_below_the_need_is_refused_and_a_sufficient_one_changes_nothing() {
    let calculator = calculator();
    let system = molecule(&water(), 0);
    let with = |limit: Option<u64>| DiffuseOptions {
        memory_limit_bytes: limit,
        ..Default::default()
    };
    let free = diffuse_raman(&calculator, &system, &tight(), &with(None)).expect("free");
    for limit in [0, 1, 1024, 16384] {
        for error in [
            diffuse_raman(&calculator, &system, &tight(), &with(Some(limit))).err(),
            diffuse_polarizability(&calculator, &system, &tight(), &with(Some(limit))).err(),
        ] {
            let error = error.expect("limit").to_string();
            assert!(error.contains("the diffuse response"), "{error}");
        }
    }
    for limit in [1 << 20, 1 << 30] {
        let bounded =
            diffuse_raman(&calculator, &system, &tight(), &with(Some(limit))).expect("bounded");
        for (a, b) in free.dalpha_dr.iter().zip(&bounded.dalpha_dr) {
            assert!(largest(a, b) < 1e-9);
        }
    }
}

#[test]
fn every_solver_step_brings_the_polarizability_closer() {
    let calculator = calculator();
    let system = molecule(&distorted_formamide(), 0);
    let exact = diffuse_polarizability(&calculator, &system, &tight(), &DiffuseOptions::default())
        .expect("converged");
    let mut previous = [f64::INFINITY; 3];
    let mut finished = 0;
    for steps in 1..=40 {
        let mut options = DiffuseOptions::default();
        options.solver.max_iterations = steps;
        let alpha =
            diffuse_polarizability(&calculator, &system, &tight(), &options).expect("stopped");
        assert_eq!(
            alpha.converged,
            alpha.max_residual < options.solver.tolerance
        );
        for k in 0..3 {
            // Conjugate gradients approach the diagonal from below.
            let missing = exact.tensor[k][k] - alpha.tensor[k][k];
            assert!(
                missing > -1e-8 && missing < previous[k] + 1e-9,
                "step {steps}, axis {k}"
            );
            previous[k] = missing;
        }
        finished += usize::from(alpha.converged);
    }
    assert!(previous.iter().all(|m| m.abs() < 1e-8) && finished > 0);
}

#[test]
fn solver_limits_are_reported_or_refused() {
    let calculator = calculator();
    let system = molecule(&water(), 0);
    let mut options = DiffuseOptions::default();
    options.solver.max_iterations = 1;
    let alpha = diffuse_polarizability(&calculator, &system, &tight(), &options).expect("stopped");
    assert!(!alpha.converged && alpha.iterations == 3 && alpha.max_residual > 1e-6);
    let error = diffuse_raman(&calculator, &system, &tight(), &options)
        .expect_err("unconverged")
        .to_string();
    assert!(error.contains("converged responses"), "{error}");
    let mut options = DiffuseOptions::default();
    options.solver.min_denominator = 10.0;
    let error = diffuse_polarizability(&calculator, &system, &tight(), &options)
        .expect_err("gap")
        .to_string();
    assert!(error.contains("orbital gap"), "{error}");
    let mut options = DiffuseOptions::default();
    options.solver.max_iterations = 0;
    assert!(diffuse_polarizability(&calculator, &system, &tight(), &options).is_err());
}

#[test]
fn an_attractive_added_space_is_reported_as_unstable() {
    let calculator = calculator();
    let mut options = DiffuseOptions::default();
    // A large coupling pushes the lowest combination below the occupied levels.
    for element in options.parameters.elements.values_mut() {
        element.coupling = 40.0;
    }
    let error = diffuse_polarizability(&calculator, &molecule(&water(), 0), &tight(), &options)
        .expect_err("unstable")
        .to_string();
    assert!(error.contains("not stable"), "{error}");
}

#[test]
fn converged_states_can_be_reused_and_unsuitable_ones_are_refused() {
    let calculator = calculator();
    let system = molecule(&water(), 0);
    let options = DiffuseOptions::default();
    let mut scf = tight();
    scf.include_derivative_buffers = false;
    let mut state = calculator.generate_scf_state(&system, scf).expect("state");
    let reused = diffuse_polarizability_from_state(&mut state, &options).expect("reused");
    let fresh = diffuse_polarizability(&calculator, &system, &tight(), &options).expect("fresh");
    assert!(largest(&reused.tensor, &fresh.tensor) < 1e-8);

    let mut state = calculator
        .generate_scf_state(&system, tight())
        .expect("state");
    diffuse_raman_from_state(&calculator, &mut state, &options).expect("with buffers");
    let mut open = tight();
    open.force_unrestricted = true;
    let mut unrestricted = calculator.generate_scf_state(&system, open).expect("open");
    for error in [
        diffuse_polarizability_from_state(&mut unrestricted, &options).err(),
        diffuse_raman_from_state(&calculator, &mut unrestricted, &options).err(),
    ] {
        assert!(
            error
                .expect("open")
                .to_string()
                .contains("unrestricted reference")
        );
    }
    let mut unfinished = calculator
        .generate_scf_state(&system, tight())
        .expect("state");
    unfinished.scf.converged = false;
    assert!(diffuse_polarizability_from_state(&mut unfinished, &options).is_err());
    state.scc_converged = false;
    let error = diffuse_polarizability_from_state(&mut state, &options)
        .expect_err("not converged")
        .to_string();
    assert!(error.contains("converged g-xTB ground state"), "{error}");
}

#[test]
fn the_default_parameters_are_the_standard_set() {
    assert_eq!(
        DiffuseOptions::default().parameters,
        DiffuseParameters::standard()
    );
    let mut options = DiffuseOptions::default();
    options.parameters.parent_width_ratio = -1.0;
    let result = diffuse_polarizability(&calculator(), &molecule(&water(), 0), &tight(), &options);
    assert!(
        result
            .expect_err("invalid")
            .to_string()
            .contains("parent_width_ratio")
    );
}
