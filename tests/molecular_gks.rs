// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.

use gxtb_rs::matrix::Matrix;
use gxtb_rs::response::perturbation::Provenance;
use gxtb_rs::spin::generalized_ks::{
    TotalSpinAnalysis, molecular_gks, molecular_gks_hessian, molecular_gks_hessian_with_soc,
    molecular_gks_with_soc, spinor_spin_weights,
};
use gxtb_rs::spin::noncollinear::{SpinRotation, SpinorOrbitals};
use gxtb_rs::{Atom, GeneratedScfOptions, GxtbCalculator, Molecule, ParameterStore};

fn options() -> GeneratedScfOptions {
    let mut options = GeneratedScfOptions::default();
    options.scf.max_cycles = 2200;
    options.scf.energy_tolerance = 1.0e-13;
    options.scf.density_tolerance = 1.0e-11;
    options.scf.residual_tolerance = 1.0e-10;
    options
}

fn molecule(elements: &[u8], positions: &[[f64; 3]], charge: i32, multiplicity: u8) -> Molecule {
    Molecule::with_charge_and_multiplicity(
        elements
            .iter()
            .zip(positions)
            .map(|(&atomic_number, &position)| Atom {
                atomic_number,
                position,
            })
            .collect(),
        charge,
        multiplicity,
    )
    .unwrap()
}

fn calculator() -> GxtbCalculator {
    GxtbCalculator::new(ParameterStore::standard())
}

fn verify_spin_weights(spin: &TotalSpinAnalysis, expected: &[(usize, f64)]) {
    assert_eq!(spin.weights.len(), expected.len());
    for (entry, &(two_s, weight)) in spin.weights.iter().zip(expected) {
        assert_eq!(entry.two_s, two_s);
        assert_eq!(entry.multiplicity, two_s + 1);
        assert!((entry.weight - weight).abs() < 1.0e-12, "{spin:?}");
    }
    assert!((spin.weights.iter().map(|entry| entry.weight).sum::<f64>() - 1.0).abs() < 1.0e-14);
    assert!(spin.normalization_residual < 1.0e-13);
    assert!(spin.spin_squared_residual < 1.0e-13);
    assert!(spin.imaginary_residual < 1.0e-13);
}

#[test]
fn character_projection_matches_exact_spin_multiplets() {
    let localized = |angles: &[f64]| {
        let n = angles.len();
        let mut re = Matrix::zeros(2 * n, n);
        for (i, &angle) in angles.iter().enumerate() {
            let (sin, cos) = (angle * 0.5).sin_cos();
            re[(i, i)] = cos;
            re[(i + n, i)] = sin;
        }
        SpinorOrbitals {
            re,
            im: Matrix::zeros(2 * n, n),
            occupied: (0..n).collect(),
        }
    };
    let closed_shell = SpinorOrbitals {
        re: Matrix::identity(2),
        im: Matrix::zeros(2, 2),
        occupied: vec![0, 1],
    };
    let singlet = spinor_spin_weights(&closed_shell, &Matrix::identity(1)).unwrap();
    verify_spin_weights(&singlet, &[(0, 1.0), (2, 0.0)]);
    eprintln!("Closed-shell projection diagnostics: {singlet:?}");
    verify_spin_weights(
        &spinor_spin_weights(&localized(&[0.64]), &Matrix::identity(1)).unwrap(),
        &[(1, 1.0)],
    );
    let antiparallel = localized(&[0.0, std::f64::consts::PI]);
    verify_spin_weights(
        &spinor_spin_weights(&antiparallel, &Matrix::identity(2)).unwrap(),
        &[(0, 0.5), (2, 0.5)],
    );
    let frustrated = localized(&[0.0, 120.0_f64.to_radians(), 240.0_f64.to_radians()]);
    verify_spin_weights(
        &spinor_spin_weights(&frustrated, &Matrix::identity(3)).unwrap(),
        &[(1, 0.75), (3, 0.25)],
    );

    let mut invalid = closed_shell;
    invalid.occupied = vec![0, 0];
    assert!(
        spinor_spin_weights(&invalid, &Matrix::identity(1))
            .unwrap_err()
            .to_string()
            .contains("orthonormal")
    );
}

fn displaced(reference: &Molecule, coordinate: usize, step: f64) -> Molecule {
    let mut atoms = reference.atoms().to_vec();
    atoms[coordinate / 3].position[coordinate % 3] += step;
    Molecule::with_charge_and_multiplicity(
        atoms,
        reference.total_charge(),
        reference.spin_multiplicity(),
    )
    .unwrap()
}

fn audit(calculator: &GxtbCalculator, molecule: &Molecule, rotations: Option<&[SpinRotation]>) {
    let point = molecular_gks_hessian(calculator, molecule, options(), rotations).unwrap();
    assert_eq!(point.provenance, Provenance::Analytic);
    assert!(point.reference.spinor.converged && point.asymmetry < 1.0e-7);
    let coordinates = 3 * molecule.len();
    let analytic = point.reference.gradient.as_ref().unwrap();
    for axis in 0..3 {
        let force_sum: f64 = analytic.iter().map(|atom| atom[axis]).sum();
        assert!(force_sum.abs() < 1.0e-8);
        for a in 0..coordinates {
            let translation: f64 = (0..molecule.len())
                .map(|atom| point.matrix[(a, 3 * atom + axis)])
                .sum();
            assert!(translation.abs() < 1.0e-7);
        }
    }
    if rotations.is_some() {
        let moments = &point.reference.spinor.magnetization;
        let cross = |a: &[f64; 3], b: &[f64; 3]| {
            (0..3)
                .map(|i| {
                    let j = (i + 1) % 3;
                    let k = (i + 2) % 3;
                    (a[j] * b[k] - a[k] * b[j]).powi(2)
                })
                .sum::<f64>()
                .sqrt()
        };
        let noncollinear = moments
            .iter()
            .flat_map(|a| moments.iter().map(move |b| cross(a, b)))
            .fold(0.0_f64, f64::max);
        assert!(
            noncollinear > 1.0e-3,
            "local spin texture collapsed: {moments:?}"
        );
        assert_eq!(point.spin_rotation_nullity, 3);
        eprintln!(
            "H3 local moments {moments:?}, max cross product {noncollinear:.8e}, positive orbital curvature {:?}",
            point.smallest_orbital_curvature,
        );
    }
    let mut previous: Option<(Vec<f64>, Vec<f64>)> = None;
    let mut errors = Vec::new();
    let mut extrapolated = Vec::new();
    for step in [0.008, 0.004, 0.002, 0.001, 0.0005] {
        let mut gradients = vec![0.0; coordinates];
        let mut hessians = vec![0.0; coordinates * coordinates];
        for b in 0..coordinates {
            let plus = molecular_gks(
                calculator,
                &displaced(molecule, b, step),
                options(),
                rotations,
                true,
            )
            .unwrap();
            let minus = molecular_gks(
                calculator,
                &displaced(molecule, b, -step),
                options(),
                rotations,
                true,
            )
            .unwrap();
            let slope = (plus.energy.total() - minus.energy.total()) / (2.0 * step);
            gradients[b] = slope - analytic[b / 3][b % 3];
            for a in 0..coordinates {
                let row = |out: &gxtb_rs::spin::generalized_ks::MolecularGksResult| {
                    out.gradient.as_ref().unwrap()[a / 3][a % 3]
                };
                let curvature = (row(&plus) - row(&minus)) / (2.0 * step);
                hessians[a * coordinates + b] = curvature - point.matrix[(a, b)];
            }
        }
        errors.push((step, largest_error(&gradients), largest_error(&hessians)));
        if let Some((coarse_gradient, coarse_hessian)) = previous {
            let richardson = |fine: &[f64], coarse: &[f64]| {
                fine.iter()
                    .zip(coarse)
                    .map(|(fine, coarse)| (4.0 * fine - coarse) / 3.0)
                    .collect::<Vec<_>>()
            };
            let gradient = richardson(&gradients, &coarse_gradient);
            let hessian = richardson(&hessians, &coarse_hessian);
            extrapolated.push((step, largest_error(&gradient), largest_error(&hessian)));
        }
        previous = Some((gradients, hessians));
    }
    eprintln!("spinor Cartesian central errors (step, gradient, flattened Hessian): {errors:?}");
    eprintln!(
        "spinor Cartesian four-point gradient and Richardson Hessian errors: {extrapolated:?}"
    );
    let (_, (_, gradient), (_, hessian)) = extrapolated[3];
    assert!(gradient < 3.0e-8 && hessian < 2.0e-7, "{extrapolated:?}");
    assert!(
        errors[0].1.1 > 2.5 * errors[1].1.1 && errors[0].2.1 > 2.5 * errors[1].2.1,
        "{errors:?}"
    );
}

fn largest_error(values: &[f64]) -> (usize, f64) {
    values
        .iter()
        .enumerate()
        .map(|(index, value)| (index, value.abs()))
        .max_by(|left, right| left.1.total_cmp(&right.1))
        .unwrap()
}

#[test]
fn closed_shell_and_collinear_radical_geometry() {
    let calculator = calculator();
    let systems = [
        molecule(&[1, 1], &[[0.0, 0.0, 0.0], [0.25, -0.1, 1.45]], 0, 1),
        molecule(
            &[8, 1, 1],
            &[[0.0, 0.0, 0.0], [1.42, 0.1, 1.13], [-1.45, 0.04, 1.1]],
            1,
            2,
        ),
    ];
    for system in &systems {
        let mut ordinary_options = options();
        ordinary_options.include_derivative_buffers = true;
        let ordinary = calculator
            .calculate_with_generated_scf(system, ordinary_options)
            .unwrap();
        let spinor = molecular_gks(&calculator, system, options(), None, true).unwrap();
        assert!((ordinary.energy.total() - spinor.energy.total()).abs() < 1.0e-9);
        for (expected, actual) in ordinary
            .gradient
            .iter()
            .zip(spinor.gradient.as_ref().unwrap())
        {
            for axis in 0..3 {
                assert!((expected[axis] - actual[axis]).abs() < 2.0e-8);
            }
        }
        audit(&calculator, system, None);
    }
}

/// The π hole of a linear radical gives zero curvatures that no global spin
/// rotation explains. A displacement along the bond does not couple to them,
/// so the Hessian exists, with only the spin rotations counted as such.
#[test]
fn a_spatial_degeneracy_is_counted_apart_from_spin_rotations() {
    let oh = molecule(&[8, 1], &[[0.0, 0.0, 0.0], [0.25, -0.1, 1.75]], 0, 2);
    let hessian = molecular_gks_hessian(&calculator(), &oh, options(), None).unwrap();
    assert_eq!(hessian.spin_rotation_nullity, 2);
    let bond = [0.25, -0.1, 1.75];
    let gradient = |step: f64| {
        let position = bond.map(|x| x * (1.0 + step));
        let moved = molecule(&[8, 1], &[[0.0, 0.0, 0.0], position], 0, 2);
        molecular_gks(&calculator(), &moved, options(), None, true)
            .unwrap()
            .gradient
            .unwrap()
    };
    let (plus, minus) = (gradient(1.0e-3), gradient(-1.0e-3));
    for row in 0..6 {
        let analytic: f64 = (0..3)
            .map(|axis| hessian.matrix[(row, 3 + axis)] * bond[axis])
            .sum();
        let numeric = (plus[row / 3][row % 3] - minus[row / 3][row % 3]) / 2.0e-3;
        assert!((analytic - numeric).abs() < 2.0e-5, "{analytic} {numeric}");
    }
}

#[test]
fn thermal_free_energy_and_all_cartesian_derivatives() {
    let calculator = calculator();
    let kt = 0.25;
    for charge in [0, 1] {
        let system = molecule(
            &[1, 1],
            &[[0.0, 0.0, 0.0], [0.25, -0.1, 1.45]],
            charge,
            if charge == 0 { 1 } else { 2 },
        );
        let settings = |temperature| {
            let mut options = options();
            options.scf.electronic_kt = Some(temperature);
            options
        };
        let base = molecular_gks_hessian(&calculator, &system, settings(kt), None).unwrap();
        let energy = &base.reference.energy;
        let thermal = base.reference.spinor.thermal.as_ref().unwrap();
        let mu = thermal.chemical_potential.unwrap();
        assert!((thermal.occupations.iter().sum::<f64>() - f64::from(2 - charge)).abs() < 1.0e-12);
        assert!(thermal.occupations.iter().all(|f| (0.0..=1.0).contains(f)));
        assert!(thermal.occupations.iter().any(|f| (0.05..0.95).contains(f)));
        let mut binary_entropy = 0.0_f64;
        for (&eps, &f) in base
            .reference
            .spinor
            .orbital_energies
            .iter()
            .zip(&thermal.occupations)
        {
            let independent = 1.0 / (1.0 + ((eps - mu) / kt).exp());
            assert!((independent - f).abs() < 1.0e-13);
            binary_entropy += f * f.ln() + (1.0 - f) * (1.0 - f).ln();
        }
        assert!((energy.components.electronic_entropy - kt * binary_entropy).abs() < 1.0e-13);
        assert!(
            energy.components.electronic_entropy < -0.05 && energy.free_energy() < energy.total()
        );
        assert!(base.thermal_stability_floor.unwrap() > 0.0);
        assert!(base.response_residual < 1.0e-9);
        let spin = base.reference.spin_weights().unwrap();
        assert_eq!(spin.conditional_electron_count, Some((2 - charge) as usize));
        let probability = spin.sector_probability.unwrap();
        assert!((0.0..=1.0).contains(&probability));
        if charge == 0 {
            let zero = molecular_gks_hessian(&calculator, &system, settings(0.0), None).unwrap();
            let cold = molecular_gks_hessian(&calculator, &system, settings(1.0e-4), None).unwrap();
            assert!(
                (cold.reference.energy.free_energy() - zero.reference.energy.total()).abs() < 1e-11
            );
            assert!(cold.matrix.sub(&zero.matrix).unwrap().max_abs() < 1.0e-9);
            let f = thermal.occupations[0];
            let g = thermal.occupations[2];
            let separated = f * (1.0 - f) * g * (1.0 - g);
            let expected_probability =
                f * f * (1.0 - g).powi(2) + g * g * (1.0 - f).powi(2) + 4.0 * separated;
            assert!((probability - expected_probability).abs() < 1e-13);
            let triplet = 3.0 * separated / expected_probability;
            verify_spin_weights(&spin, &[(0, 1.0 - triplet), (2, triplet)]);
        } else {
            verify_spin_weights(&spin, &[(1, 1.0)]);
        }
        let derivative = |delta: f64| {
            molecular_gks(&calculator, &system, settings(kt + delta), None, false)
                .unwrap()
                .energy
                .free_energy()
        };
        let ht = 1.0e-5;
        assert!(((derivative(ht) - derivative(-ht)) / (2.0 * ht) - binary_entropy).abs() < 1.0e-8);

        let reference_gradient = base.reference.gradient.as_ref().unwrap();
        let mut previous: Option<(Vec<f64>, Vec<f64>)> = None;
        let mut errors = Vec::new();
        for step in [0.008, 0.004, 0.002, 0.001, 0.0005] {
            let mut slopes = vec![0.0; 6];
            let mut curvatures = vec![0.0; 36];
            for coord in 0..6 {
                let sample = |sign: f64| {
                    molecular_gks(
                        &calculator,
                        &displaced(&system, coord, sign * step),
                        settings(kt),
                        None,
                        true,
                    )
                    .unwrap()
                };
                let (plus, minus) = (sample(1.0), sample(-1.0));
                slopes[coord] = (plus.energy.free_energy() - minus.energy.free_energy())
                    / (2.0 * step)
                    - reference_gradient[coord / 3][coord % 3];
                for row in 0..6 {
                    let p = plus.gradient.as_ref().unwrap()[row / 3][row % 3];
                    let m = minus.gradient.as_ref().unwrap()[row / 3][row % 3];
                    curvatures[row * 6 + coord] =
                        (p - m) / (2.0 * step) - base.matrix[(row, coord)];
                }
            }
            if let Some((coarse_slope, coarse_curvature)) = previous {
                let extrapolate = |fine: &[f64], coarse: &[f64]| {
                    fine.iter()
                        .zip(coarse)
                        .map(|(fine, coarse)| (4.0 * fine - coarse) / 3.0)
                        .collect::<Vec<_>>()
                };
                errors.push((
                    step,
                    largest_error(&extrapolate(&slopes, &coarse_slope)),
                    largest_error(&extrapolate(&curvatures, &coarse_curvature)),
                ));
            }
            previous = Some((slopes, curvatures));
        }
        eprintln!(
            "H2, charge={charge}, kT={kt}, occupations={:?}, mu={mu}, E={}, A={}, Fermi Hessian errors: {errors:?}",
            thermal.occupations,
            energy.total(),
            energy.free_energy()
        );
        let (_, (_, gradient_error), (_, hessian_error)) = errors[3];
        assert!(
            gradient_error < 4.0e-8 && hessian_error < 3.0e-7,
            "{errors:?}"
        );
        for row in 0..6 {
            for axis in 0..3 {
                assert!((base.matrix[(row, axis)] + base.matrix[(row, axis + 3)]).abs() < 1.0e-7);
            }
        }
    }
}

#[test]
fn onsite_soc_zerolimit_kramers_pairs_and_thermal_cartesian_response() {
    let calculator = calculator();
    let system = molecule(&[17, 1], &[[0.0, 0.0, 0.0], [0.31, -0.22, 2.35]], 0, 1);
    let model = |value: f64| gxtb_rs::spin::ZetaModel::Supplied {
        values: (1..=4)
            .flat_map(|l| [((17, l), value), ((1, l), 0.0)])
            .collect(),
        provenance: "Explicit SOC control for the HCl derivative regression".into(),
    };
    let no_soc = molecular_gks_hessian(&calculator, &system, options(), None).unwrap();
    let zero_soc =
        molecular_gks_hessian_with_soc(&calculator, &system, options(), None, &model(0.0)).unwrap();
    assert!((no_soc.reference.energy.total() - zero_soc.reference.energy.total()).abs() < 1e-11);
    assert!(no_soc.matrix.sub(&zero_soc.matrix).unwrap().max_abs() < 1e-9);
    let positive_soc = model(0.07);
    for kt in [0.0, 0.2] {
        let mut settings = options();
        settings.scf.electronic_kt = Some(kt);
        let center = molecular_gks_hessian_with_soc(
            &calculator,
            &system,
            settings.clone(),
            None,
            &positive_soc,
        )
        .unwrap();
        let levels = &center.reference.spinor.orbital_energies;
        for pair in levels.chunks_exact(2) {
            assert!((pair[0] - pair[1]).abs() < 1e-9, "Kramers pair {pair:?}");
        }
        let report = center.reference.spin_orbit.as_ref().unwrap();
        assert!(center.reference.energy.spin_orbit.abs() > 1e-8);
        assert!(report.max_abs > 0.02 && report.hermiticity_residual < 1e-15);
        assert!(center.response_residual < 1e-9);
        assert_eq!(center.spin_rotation_nullity, 0);
        let mut prior: Option<(Vec<f64>, Vec<f64>)> = None;
        let mut errors = Vec::new();
        for step in [0.008, 0.004, 0.002, 0.001, 0.0005] {
            let mut slopes = vec![0.0; 6];
            let mut curvatures = vec![0.0; 36];
            for coord in 0..6 {
                let signal = |sign: f64| {
                    molecular_gks_with_soc(
                        &calculator,
                        &displaced(&system, coord, sign * step),
                        settings.clone(),
                        None,
                        true,
                        &positive_soc,
                    )
                    .unwrap()
                };
                let (plus, minus) = (signal(1.0), signal(-1.0));
                slopes[coord] = (plus.energy.free_energy() - minus.energy.free_energy())
                    / (2.0 * step)
                    - center.reference.gradient.as_ref().unwrap()[coord / 3][coord % 3];
                for row in 0..6 {
                    let p = plus.gradient.as_ref().unwrap()[row / 3][row % 3];
                    let m = minus.gradient.as_ref().unwrap()[row / 3][row % 3];
                    curvatures[row * 6 + coord] =
                        (p - m) / (2.0 * step) - center.matrix[(row, coord)];
                }
            }
            if let Some((coarse_slope, coarse_curvature)) = prior {
                let extrapolate = |fine: &[f64], coarse: &[f64]| {
                    fine.iter()
                        .zip(coarse)
                        .map(|(fine, coarse)| (4.0 * fine - coarse) / 3.0)
                        .collect::<Vec<_>>()
                };
                errors.push((
                    step,
                    largest_error(&extrapolate(&slopes, &coarse_slope)),
                    largest_error(&extrapolate(&curvatures, &coarse_curvature)),
                ));
            }
            prior = Some((slopes, curvatures));
        }
        eprintln!(
            "HCl kT={kt}, SOC={}, gradient and Hessian errors {errors:?}",
            center.reference.energy.spin_orbit
        );
        let (_, (_, gradient_error), (_, hessian_error)) = errors[3];
        assert!(
            gradient_error < 4.0e-8 && hessian_error < 3.0e-7,
            "{errors:?}"
        );
    }
}

#[test]
fn frustrated_hydrogen_triangle_geometry() {
    let calculator = calculator();
    let side = 4.0;
    let system = molecule(
        &[1, 1, 1],
        &[
            [0.0, 0.0, 0.0],
            [side, 0.0, 0.0],
            [0.5 * side, 0.5 * 3.0_f64.sqrt() * side, 0.0],
        ],
        0,
        4,
    );
    let rotations = [0.0, 120.0_f64.to_radians(), 240.0_f64.to_radians()]
        .map(|angle| SpinRotation::about([0.0, 1.0, 0.0], angle).unwrap());
    audit(&calculator, &system, Some(&rotations));
    let original =
        molecular_gks_hessian(&calculator, &system, options(), Some(&rotations)).unwrap();
    let u = SpinRotation::about([1.0, 2.0, 3.0], 0.78).unwrap();
    let rotated = rotations.map(|rotation| u.compose(&rotation));
    let other = molecular_gks_hessian(&calculator, &system, options(), Some(&rotated)).unwrap();
    let spin = original.reference.spin_weights().unwrap();
    let rotated_spin = other.reference.spin_weights().unwrap();
    eprintln!("Real H3 total-spin projection: {spin:?}");
    assert_eq!(spin.weights.len(), 2);
    assert!(spin.weights.iter().all(|entry| entry.weight > 0.1));
    let weighted: Vec<(usize, f64)> = spin
        .weights
        .iter()
        .map(|entry| (entry.two_s, entry.weight))
        .collect();
    verify_spin_weights(&rotated_spin, &weighted);
    assert!((original.reference.energy.total() - other.reference.energy.total()).abs() < 1.0e-9);
    assert!(original.matrix.sub(&other.matrix).unwrap().max_abs() < 1.0e-7);
    for (m, rotated) in original
        .reference
        .spinor
        .magnetization
        .iter()
        .zip(other.reference.spinor.magnetization)
    {
        let expected = u
            .so3()
            .map(|row| (0..3).map(|i| row[i] * m[i]).sum::<f64>());
        for i in 0..3 {
            assert!((expected[i] - rotated[i]).abs() < 1.0e-6);
        }
    }
    let positions = system
        .atoms()
        .iter()
        .map(|atom| {
            u.so3()
                .map(|row| (0..3).map(|i| row[i] * atom.position[i]).sum::<f64>())
        })
        .collect::<Vec<_>>();
    let rotated_geometry = molecule(&[1, 1, 1], &positions, 0, 4);
    let spatial =
        molecular_gks_hessian(&calculator, &rotated_geometry, options(), Some(&rotations)).unwrap();
    assert!((original.reference.energy.total() - spatial.reference.energy.total()).abs() < 1.0e-9);
    let rotation = u.so3();
    let original_gradient = original.reference.gradient.as_ref().unwrap();
    let spatial_gradient = spatial.reference.gradient.as_ref().unwrap();
    for (atom, (original_force, spatial_force)) in
        original_gradient.iter().zip(spatial_gradient).enumerate()
    {
        for a in 0..3 {
            let gradient = (0..3)
                .map(|x| rotation[a][x] * original_force[x])
                .sum::<f64>();
            assert!((gradient - spatial_force[a]).abs() < 1.0e-7);
            for other_atom in 0..rotated_geometry.len() {
                for b in 0..3 {
                    let mut sum = 0.0;
                    for x in 0..3 {
                        for y in 0..3 {
                            sum += rotation[a][x]
                                * original.matrix[(3 * atom + x, 3 * other_atom + y)]
                                * rotation[b][y];
                        }
                    }
                    assert!(
                        (sum - spatial.matrix[(3 * atom + a, 3 * other_atom + b)]).abs() < 1.0e-7
                    );
                }
            }
        }
    }
}
