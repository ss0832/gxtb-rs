// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Brillouin-zone normalization and fixed-cell spinor Cartesian derivatives.

use gxtb_rs::molecule::Periodicity;
use gxtb_rs::periodic::{Lattice, supercell};
use gxtb_rs::spin::generalized_ks::{GksDerivativeOrder, periodic_gks};
use gxtb_rs::spin::{SpinRotation, ZetaModel};
use gxtb_rs::{Atom, GeneratedScfOptions, GxtbCalculator, Molecule, ParameterStore};

fn structure(elements: [u8; 2], axes: [bool; 3]) -> Molecule {
    let atoms = [
        Atom {
            atomic_number: elements[0],
            position: [0.0, 0.0, 0.0],
        },
        Atom {
            atomic_number: elements[1],
            position: [0.25, -0.10, if elements[0] == 1 { 1.45 } else { 2.35 }],
        },
    ];
    let axes = Periodicity::new(axes).unwrap();
    let cell =
        Lattice::with_periodicity([[6.0, 0.0, 0.0], [0.0, 52.0, 0.0], [0.0, 0.0, 54.0]], axes)
            .unwrap();
    Molecule::new(atoms.to_vec(), 0).unwrap().with_cell(cell)
}

fn options(grid: [usize; 3], kt: f64) -> GeneratedScfOptions {
    let mut options = GeneratedScfOptions::default();
    options.scf.electronic_kt = Some(kt);
    options.scf.energy_tolerance = 1.0e-12;
    options.scf.density_tolerance = 1.0e-10;
    options.scf.residual_tolerance = 1.0e-9;
    options.scf.max_cycles = 600;
    options.kpoint_grid = Some(grid);
    options
}

fn displaced(primitive: &Molecule, coordinate: usize, step: f64) -> Molecule {
    let mut atoms = primitive.atoms().to_vec();
    atoms[coordinate / 3].position[coordinate % 3] += step;
    Molecule::new(atoms, primitive.total_charge())
        .unwrap()
        .with_cell(primitive.cell().unwrap().clone())
}

#[test]
fn folded_hydrogen_bands_match_the_scalar_cell_and_preserve_the_axes() {
    let calculator = GxtbCalculator::new(ParameterStore::standard());
    let primitive = structure([1, 1], [true, false, false]);
    for grid in [[1, 1, 1], [3, 1, 1]] {
        for kt in [0.0, 0.20] {
            let mut settings = options(grid, kt);
            settings.include_derivative_buffers = false;
            let result = periodic_gks(
                &calculator,
                &primitive,
                settings.clone(),
                GksDerivativeOrder::Energy,
                None,
                None,
            )
            .unwrap();
            let scalar = calculator
                .calculate_with_generated_scf(&supercell(&primitive, grid).unwrap(), settings)
                .unwrap();
            assert_eq!(result.periodic_axes, [true, false, false]);
            assert_eq!(result.grid, grid);
            let bands = result.supercell.spinor.bands.as_ref().unwrap();
            assert_eq!(bands.kpoints.len(), grid[0]);
            let count: f64 = bands
                .kpoints
                .iter()
                .zip(&bands.occupations)
                .map(|(k, occ)| k.weight * occ.iter().sum::<f64>())
                .sum();
            assert!((count - 2.0).abs() < 3.0e-12);
            assert!((result.energy() - scalar.energy.total() / grid[0] as f64).abs() < 1.0e-8);
            assert!(
                (result.free_energy() - scalar.energy.free_energy() / grid[0] as f64).abs()
                    < 1.0e-8
            );
            for spectrum in &bands.energies {
                for pair in spectrum.chunks_exact(2) {
                    assert!((pair[0] - pair[1]).abs() < 1.0e-9);
                }
            }
            if grid[0] == 3 {
                assert!((bands.energies[1][0] - bands.energies[0][0]).abs() > 1.0e-6);
                for (positive, negative) in bands.energies[1].iter().zip(&bands.energies[2]) {
                    assert!((positive - negative).abs() < 1.0e-9);
                }
                if kt > 0.0 {
                    let weights = result.supercell_spin_weights().unwrap();
                    assert_eq!(weights.conditional_electron_count, Some(6));
                    assert!((0.0..1.0).contains(&weights.sector_probability.unwrap()));
                    assert!(weights.spin_squared_residual < 1.0e-10);
                    assert!(weights.weights[1].weight > 0.01);
                }
            }
            eprintln!(
                "H2 chain {grid:?} kT={kt}: E={} A={} N={count}",
                result.energy(),
                result.free_energy()
            );
        }
    }
    let invalid = periodic_gks(
        &calculator,
        &primitive,
        options([1, 2, 1], 0.0),
        GksDerivativeOrder::Energy,
        None,
        None,
    )
    .unwrap_err();
    assert!(invalid.to_string().contains("not periodic"));
}

#[test]
fn periodic_hydrogen_cartesian_derivatives() {
    let calculator = GxtbCalculator::new(ParameterStore::standard());
    let primitive = structure([1, 1], [true, false, false]);
    for (grid, kt) in [
        ([1, 1, 1], 0.0),
        ([2, 1, 1], 0.0),
        ([1, 1, 1], 0.2),
        ([2, 1, 1], 0.2),
    ] {
        let settings = options(grid, kt);
        let center = periodic_gks(
            &calculator,
            &primitive,
            settings.clone(),
            GksDerivativeOrder::Hessian,
            None,
            None,
        )
        .unwrap();
        let g = center.gradient.as_ref().unwrap();
        let hessian = center.hessian.as_ref().unwrap();
        let mut previous: Option<(Vec<f64>, Vec<f64>)> = None;
        let mut errors = Vec::new();
        for step in [0.008, 0.004, 0.002, 0.001, 0.0005] {
            let mut slopes = vec![0.0; 6];
            let mut curvatures = vec![0.0; 36];
            for col in 0..6 {
                let evaluate = |delta: f64| {
                    periodic_gks(
                        &calculator,
                        &displaced(&primitive, col, delta),
                        settings.clone(),
                        GksDerivativeOrder::Gradient,
                        None,
                        None,
                    )
                    .unwrap()
                };
                let (plus, minus) = (evaluate(step), evaluate(-step));
                slopes[col] =
                    (plus.free_energy() - minus.free_energy()) / (2.0 * step) - g[col / 3][col % 3];
                for row in 0..6 {
                    let p = plus.gradient.as_ref().unwrap()[row / 3][row % 3];
                    let m = minus.gradient.as_ref().unwrap()[row / 3][row % 3];
                    curvatures[row * 6 + col] = (p - m) / (2.0 * step) - hessian[(row, col)];
                }
            }
            if let Some((coarse_gradient, coarse_hessian)) = previous {
                let difference = |fine: &[f64], coarse: &[f64]| {
                    fine.iter()
                        .zip(coarse)
                        .enumerate()
                        .map(|(index, (f, c))| (index, ((4.0 * f - c) / 3.0).abs()))
                        .max_by(|a, b| a.1.total_cmp(&b.1))
                        .unwrap()
                };
                errors.push((
                    step,
                    difference(&slopes, &coarse_gradient),
                    difference(&curvatures, &coarse_hessian),
                ));
            }
            previous = Some((slopes, curvatures));
        }
        eprintln!(
            "H2 chain {grid:?} kT={kt}, four-point Cartesian gradient and Hessian errors {errors:?}"
        );
        let (_, (_, gradient_error), (_, hessian_error)) = errors[3];
        assert!(
            gradient_error < 1.0e-7 && hessian_error < 1.0e-6,
            "{errors:?}"
        );
        assert!(center.response_residual.unwrap() < 1.0e-8);
        for i in 0..6 {
            for axis in 0..3 {
                assert!((hessian[(i, axis)] + hessian[(i, axis + 3)]).abs() < 1.0e-7);
            }
        }
    }
}

#[test]
fn periodic_spin_orbit_thermal_derivatives_and_kramers_pairs() {
    let calculator = GxtbCalculator::new(ParameterStore::standard());
    let primitive = structure([17, 1], [true; 3])
        .with_cell(Lattice::new([[7.0, 0.0, 0.0], [0.0, 12.0, 0.0], [0.0, 0.0, 13.0]]).unwrap());
    let model = |zeta| ZetaModel::Supplied {
        values: (1..=3)
            .flat_map(|l| [((1, l), 0.0), ((17, l), zeta)])
            .collect(),
        provenance: "Explicit HCl test constants".into(),
    };
    let soc = model(0.07);
    let zero = model(0.0);
    for grid in [[1, 1, 1], [2, 1, 1]] {
        let settings = options(grid, 0.2);
        let gamma = grid == [1, 1, 1];
        let center = periodic_gks(
            &calculator,
            &primitive,
            settings.clone(),
            if gamma {
                GksDerivativeOrder::Hessian
            } else {
                GksDerivativeOrder::Gradient
            },
            None,
            Some(&soc),
        )
        .unwrap();
        let bands = center.supercell.spinor.bands.as_ref().unwrap();
        let count: f64 = bands
            .kpoints
            .iter()
            .zip(&bands.occupations)
            .map(|(k, occ)| k.weight * occ.iter().sum::<f64>())
            .sum();
        assert!((count - 8.0).abs() < 1.0e-12);
        assert!(center.supercell.energy.spin_orbit.abs() > 1.0e-5);
        assert!(
            center
                .supercell
                .spin_orbit
                .as_ref()
                .unwrap()
                .hermiticity_residual
                < 1.0e-14
        );
        let pair_residual = bands
            .energies
            .iter()
            .flat_map(|levels| levels.chunks_exact(2))
            .map(|pair| (pair[0] - pair[1]).abs())
            .fold(0.0_f64, f64::max);
        // The two meshes contain only time-reversal-invariant momenta.
        assert!(pair_residual < 1.0e-9);
        if gamma {
            let evaluate = |model| {
                periodic_gks(
                    &calculator,
                    &primitive,
                    settings.clone(),
                    GksDerivativeOrder::Energy,
                    None,
                    model,
                )
                .unwrap()
                .free_energy()
            };
            assert!((evaluate(None) - evaluate(Some(&zero))).abs() < 1.0e-10);
        }
        let evaluate = |delta| {
            periodic_gks(
                &calculator,
                &displaced(&primitive, 5, delta),
                settings.clone(),
                if gamma {
                    GksDerivativeOrder::Gradient
                } else {
                    GksDerivativeOrder::Energy
                },
                None,
                Some(&soc),
            )
            .unwrap()
        };
        let mut previous: Option<f64> = None;
        let mut errors = Vec::new();
        let mut prior_column: Option<[f64; 6]> = None;
        let mut column_errors = Vec::new();
        let analytic = center.gradient.as_ref().unwrap()[1][2];
        for h in [0.008, 0.004, 0.002, 0.001, 0.0005] {
            let (plus, minus) = (evaluate(h), evaluate(-h));
            let slope = (plus.free_energy() - minus.free_energy()) / (2.0 * h);
            if let Some(coarse) = previous {
                errors.push(((4.0 * slope - coarse) / 3.0 - analytic).abs());
            }
            previous = Some(slope);
            if let Some(hessian) = &center.hessian {
                let p = plus.gradient.as_ref().unwrap();
                let m = minus.gradient.as_ref().unwrap();
                let column =
                    std::array::from_fn(|i| (p[i / 3][i % 3] - m[i / 3][i % 3]) / (2.0 * h));
                if let Some(coarse) = prior_column {
                    let error = (0..6)
                        .map(|i| ((4.0 * column[i] - coarse[i]) / 3.0 - hessian[(i, 5)]).abs())
                        .fold(0.0_f64, f64::max);
                    column_errors.push(error);
                }
                prior_column = Some(column);
            }
        }
        eprintln!(
            "periodic HCl {grid:?}: E_SOC={}, Kramers residual={pair_residual:e}, dA/dz={analytic}, four-point errors {errors:?}, Hessian column errors {column_errors:?}",
            center.supercell.energy.spin_orbit / center.replicas as f64
        );
        assert!(errors[3] < 1.0e-7);
        if gamma {
            assert!(column_errors[3] < 1.0e-7);
            assert!(center.response_residual.unwrap() < 1.0e-9);
            assert!(center.thermal_stability_floor.unwrap() > 0.0);
        }
    }
}

#[test]
fn periodic_magnetic_seed_converges_without_relaxed_tolerances() {
    let calculator = GxtbCalculator::new(ParameterStore::standard());
    let molecule = Molecule::with_charge_and_multiplicity(
        [
            [0.0, 0.0, 0.0],
            [4.0, 0.0, 0.0],
            [2.0, 12.0_f64.sqrt(), 0.0],
        ]
        .into_iter()
        .map(|position| Atom {
            atomic_number: 1,
            position,
        })
        .collect(),
        0,
        4,
    )
    .unwrap()
    .with_cell(Lattice::new([[11.0, 0.0, 0.0], [0.0, 12.0, 0.0], [0.0, 0.0, 13.0]]).unwrap());
    let rotations = [0.0_f64, 120.0, 240.0]
        .map(|angle| SpinRotation::about([0.0, 1.0, 0.0], angle.to_radians()).unwrap());
    for grid in [[1, 1, 1], [2, 1, 1]] {
        let settings = GeneratedScfOptions {
            kpoint_grid: Some(grid),
            ..GeneratedScfOptions::default()
        };
        let result = periodic_gks(
            &calculator,
            &molecule,
            settings.clone(),
            GksDerivativeOrder::Gradient,
            Some(&rotations),
            None,
        )
        .unwrap();
        let spinor = &result.supercell.spinor;
        assert!(spinor.converged);
        let unmixed = spinor.orbitals.density();
        for (density, solved) in [
            (&spinor.density.aa, &unmixed.aa),
            (&spinor.density.ab, &unmixed.ab),
            (&spinor.density.ba, &unmixed.ba),
            (&spinor.density.bb, &unmixed.bb),
        ] {
            assert!(density.re.sub(&solved.re).unwrap().max_abs() < 1.0e-8);
            assert!(density.im.sub(&solved.im).unwrap().max_abs() < 1.0e-8);
        }
        let [a, b, _] = &spinor.magnetization[..3] else {
            unreachable!()
        };
        let cross = (0..3)
            .map(|i| (a[(i + 1) % 3] * b[(i + 2) % 3] - a[(i + 2) % 3] * b[(i + 1) % 3]).powi(2))
            .sum::<f64>()
            .sqrt();
        assert!(
            cross > 0.1,
            "the converged H3 texture is collinear: {:?}",
            spinor.magnetization
        );
        for axis in 0..3 {
            assert!(
                result
                    .gradient
                    .as_ref()
                    .unwrap()
                    .iter()
                    .map(|g| g[axis])
                    .sum::<f64>()
                    .abs()
                    < 1e-8
            );
        }
        if grid == [2, 1, 1] {
            let global = SpinRotation::about([0.0, 1.0, 0.0], 40.0_f64.to_radians()).unwrap();
            let seeds = rotations.map(|rotation| global.compose(&rotation));
            let rotated = periodic_gks(
                &calculator,
                &molecule,
                settings,
                GksDerivativeOrder::Gradient,
                Some(&seeds),
                None,
            )
            .unwrap();
            assert!((rotated.energy() - result.energy()).abs() < 1.0e-10);
            for (a, b) in result
                .gradient
                .as_ref()
                .unwrap()
                .iter()
                .flatten()
                .zip(rotated.gradient.as_ref().unwrap().iter().flatten())
            {
                assert!((a - b).abs() < 1.0e-9);
            }
            for (a, b) in spinor
                .magnetization
                .iter()
                .zip(&rotated.supercell.spinor.magnetization)
            {
                for (row, value) in global.so3().into_iter().zip(b) {
                    let expected = row.into_iter().zip(a).map(|(r, m)| r * m).sum::<f64>();
                    assert!((expected - value).abs() < 1.0e-7);
                }
            }
        }
        eprintln!(
            "Periodic magnetic H3 {grid:?}: E={}, cycles={}, |m1 x m2|={cross}",
            result.energy(),
            spinor.cycles
        );
    }
}
