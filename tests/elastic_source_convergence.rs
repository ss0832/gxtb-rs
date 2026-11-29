// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Verify child solver verdicts through the periodic property drivers.

use gxtb_rs::calculator::{periodic_analytic_stress, periodic_numerical_stress};
use gxtb_rs::elastic::christoffel::{ChristoffelOptions, christoffel_report};
use gxtb_rs::elastic::eos::{EosOptions, equation_of_state};
use gxtb_rs::elastic::moduli::elastic_moduli_report;
use gxtb_rs::elastic::third_order::{
    ThirdOrderElasticOptions, fourth_order_components, third_order_components,
};
use gxtb_rs::elastic::{ElasticOptions, analytic_elastic_constants, elastic_constants};
use gxtb_rs::periodic::Lattice;
use gxtb_rs::phonon::frozen_phonon::frozen_phonon_force_constants;
use gxtb_rs::response::perturbation::Provenance;
use gxtb_rs::{Atom, GeneratedScfOptions, GxtbCalculator, Molecule, ParameterStore};

fn water_cell() -> Molecule {
    Molecule::new(
        vec![
            Atom {
                atomic_number: 8,
                position: [0.0, 0.0, 0.0],
            },
            Atom {
                atomic_number: 1,
                position: [1.43, 0.0, 1.11],
            },
            Atom {
                atomic_number: 1,
                position: [-1.43, 0.25, 1.11],
            },
        ],
        0,
    )
    .unwrap()
    .with_cell(Lattice::new([[7., 0., 0.], [0.3, 7.1, 0.], [-0.2, 0.25, 6.9]]).unwrap())
}

#[test]
fn angular_work_on_a_sheared_water_cell_agrees_with_rotated_cell_energies() {
    let calc = GxtbCalculator::new(ParameterStore::from_path("data/parameters").unwrap());
    let water = water_cell();
    let mut options = GeneratedScfOptions::default();
    options.include_derivative_buffers = false;
    options.scf.energy_tolerance = 1.0e-12;
    options.scf.density_tolerance = 1.0e-10;
    options.scf.residual_tolerance = 1.0e-10;
    let h = 0.004;
    let high = ThirdOrderElasticOptions {
        route: gxtb_rs::elastic::third_order::HighOrderElasticRoute::StressDifferences { step: h },
        ..Default::default()
    };
    let (_, observed) =
        third_order_components(&calc, &water, &options, &high, &[[5, 5, 5]]).unwrap();
    let mut max_work = 0.0f64;
    let mut max_piola_antisymmetry = 0.0f64;
    let mut max_energy_fd_error = 0.0f64;
    for shear in [-h, 0.0, h] {
        let probe = gxtb_rs::elastic::strained_molecule(
            &water,
            &gxtb_rs::elastic::voigt_strain(5, shear).unwrap(),
        )
        .unwrap();
        let cell = probe.cell().unwrap();
        let volume = cell.volume();
        let sigma = periodic_analytic_stress(&calc, &probe, &options).unwrap();
        let half = shear * 0.5;
        let det = 1.0 - half * half;
        let inverse = [
            [1.0 / det, -half / det, 0.0],
            [-half / det, 1.0 / det, 0.0],
            [0.0, 0.0, 1.0],
        ];
        let piola: [[f64; 3]; 3] = std::array::from_fn(|i| {
            std::array::from_fn(|j| {
                volume * (0..3).map(|k| sigma[i][k] * inverse[k][j]).sum::<f64>()
            })
        });
        for (axis, &(i, j)) in [(1, 2), (2, 0), (0, 1)].iter().enumerate() {
            let work = volume * (sigma[j][i] - sigma[i][j]);
            max_work = max_work.max(work.abs());
            max_piola_antisymmetry = max_piola_antisymmetry.max((piola[i][j] - piola[j][i]).abs());
            let rotated_energy = |angle: f64| {
                let (sin, cos) = angle.sin_cos();
                let rotate = |v: [f64; 3]| {
                    let mut r = v;
                    r[i] = cos * v[i] - sin * v[j];
                    r[j] = sin * v[i] + cos * v[j];
                    r
                };
                let mut atoms = probe.atoms().to_vec();
                for atom in &mut atoms {
                    atom.position = rotate(atom.position);
                }
                let rotated = Molecule::new(atoms, 0)
                    .unwrap()
                    .with_cell(Lattice::new(cell.vectors().map(rotate)).unwrap());
                calc.calculate_with_generated_scf(&rotated, options.clone())
                    .unwrap()
                    .energy
                    .total()
            };
            let steps = [0.08, 0.04, 0.02, 0.01];
            let fd =
                steps.map(|step| (rotated_energy(step) - rotated_energy(-step)) / (2.0 * step));
            for value in fd {
                max_energy_fd_error = max_energy_fd_error.max((work - value).abs());
            }
            eprintln!("water shear {shear:+.4} axis {axis} angular work {work:.6e} Eh, FD {fd:?}");
        }
    }
    eprintln!(
        "water angular work {observed:.9e}; raw virial {max_work:.9e}; Piola antisymmetry {max_piola_antisymmetry:.9e}; worst rotational energy FD error {max_energy_fd_error:.9e} Eh"
    );
    assert!(max_piola_antisymmetry > 1e-6);
    assert!((observed - max_work).abs() < 1e-11);
    assert!(max_energy_fd_error < 1e-7);
}

#[test]
fn higher_order_probes_keep_the_requested_electronic_construction() {
    let calc = GxtbCalculator::new(ParameterStore::from_path("data/parameters").unwrap());
    let water = water_cell();
    let h = 0.004;
    let high = ThirdOrderElasticOptions {
        route: gxtb_rs::elastic::third_order::HighOrderElasticRoute::StressDifferences { step: h },
        ..Default::default()
    };
    for buffers in [false, true] {
        let mut options = GeneratedScfOptions::default();
        options.include_derivative_buffers = buffers;
        let (_, measured) =
            third_order_components(&calc, &water, &options, &high, &[[5, 5, 5]]).unwrap();
        let mut direct = 0.0_f64;
        for shear in [-h, 0.0, h] {
            let probe = gxtb_rs::elastic::strained_molecule(
                &water,
                &gxtb_rs::elastic::voigt_strain(5, shear).unwrap(),
            )
            .unwrap();
            let stress = periodic_analytic_stress(&calc, &probe, &options).unwrap();
            let volume = probe.cell().unwrap().volume();
            for (i, j) in [(1, 2), (2, 0), (0, 1)] {
                direct = direct.max(volume * (stress[i][j] - stress[j][i]).abs());
            }
        }
        eprintln!(
            "derivative buffers {buffers}, high-order angular work {measured:.9e}, matched raw angular work {direct:.9e} Eh"
        );
        assert!((measured - direct).abs() < 1e-11);
    }
}

#[test]
fn a_finite_unfinished_scf_cannot_certify_a_stress_or_volume_derivative() {
    let calc = GxtbCalculator::new(ParameterStore::from_path("data/parameters").unwrap());
    let water = water_cell();
    let mut capped = GeneratedScfOptions::default();
    capped.scf.max_cycles = 1;
    capped.permit_unconverged_scf = true;
    let (point, state) = calc
        .calculate_with_generated_state(&water, capped.clone())
        .unwrap();
    assert!(point.energy.total().is_finite() && !state.scf.converged);
    let high = ThirdOrderElasticOptions::default();
    let cases = [
        (
            "strain response reference",
            elastic_moduli_report(&calc, &water, &capped, &ElasticOptions::default()).unwrap_err(),
        ),
        (
            "strain response reference",
            christoffel_report(
                &calc,
                &water,
                &capped,
                &ElasticOptions::default(),
                &ChristoffelOptions::default(),
            )
            .unwrap_err(),
        ),
        (
            "analytic periodic stress",
            periodic_analytic_stress(&calc, &water, &capped).unwrap_err(),
        ),
        (
            "periodic stress probe",
            periodic_numerical_stress(&calc, &water, &capped, 0.001).unwrap_err(),
        ),
        (
            "elastic reference stress",
            elastic_constants(&calc, &water, &capped, &ElasticOptions::default()).unwrap_err(),
        ),
        (
            "position relaxation",
            elastic_constants(
                &calc,
                &water,
                &capped,
                &ElasticOptions {
                    relax_ions: true,
                    ..Default::default()
                },
            )
            .unwrap_err(),
        ),
        (
            "equation-of-state energy at scale",
            equation_of_state(&calc, &water, &capped, &EosOptions::default()).unwrap_err(),
        ),
        (
            "higher-order elastic stress probe",
            third_order_components(&calc, &water, &capped, &high, &[[0, 1, 5]]).unwrap_err(),
        ),
        (
            "higher-order elastic stress probe",
            fourth_order_components(&calc, &water, &capped, &high, &[[0, 1, 5, 5]]).unwrap_err(),
        ),
    ];
    for (label, error) in cases {
        let message = error.to_string();
        eprintln!("{label}: {message}");
        assert!(
            message.contains(label)
                && message.contains("SCF did not converge after 1 cycles")
                && message.contains("SCF update"),
            "{message}"
        );
    }
    let (force, _) = frozen_phonon_force_constants(&calc, &water, [1; 3], &capped, 0.005).unwrap();
    assert!(!force.converged && force.warnings.len() == 18);
    assert!(
        force
            .warnings
            .iter()
            .all(|w| w.contains("SCF did not converge after 1 cycles"))
    );
    assert!(
        force
            .warnings
            .iter()
            .any(|w| w.contains("atom 2, axis 2, displacement -"))
    );
    let mut permitted = GeneratedScfOptions::default();
    permitted.permit_unconverged_scf = true;
    let stress = periodic_analytic_stress(&calc, &water, &permitted).unwrap();
    assert!(stress.iter().flatten().all(|entry| entry.is_finite()));
    let (force, _) =
        frozen_phonon_force_constants(&calc, &water, [1; 3], &permitted, 0.005).unwrap();
    assert!(force.converged && force.warnings.is_empty());
}

#[test]
fn frozen_phonon_displacements_preserve_the_reference_triplet() {
    let calc = GxtbCalculator::new(ParameterStore::from_path("data/parameters").unwrap());
    let geometry = |delta: f64, spin| {
        Molecule::with_charge_and_multiplicity(
            vec![
                Atom {
                    atomic_number: 1,
                    position: [delta, 0.0, 0.0],
                },
                Atom {
                    atomic_number: 1,
                    position: [1.58, 0.0, 0.0],
                },
            ],
            0,
            spin,
        )
        .unwrap()
        .with_cell(Lattice::new([[8.0, 0.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 11.0]]).unwrap())
    };
    let scf = GeneratedScfOptions::default();
    let gradient = |delta, spin| {
        let (point, state) = calc
            .calculate_with_generated_state(&geometry(delta, spin), scf.clone())
            .unwrap();
        assert!(state.scf.converged);
        assert_eq!(state.unrestricted_scf.is_some(), spin == 3);
        point.gradient[0][0]
    };
    for h in [0.04, 0.02, 0.01, 0.005] {
        let triplet = (gradient(h, 3) - gradient(-h, 3)) / (2.0 * h);
        let singlet = (gradient(h, 1) - gradient(-h, 1)) / (2.0 * h);
        let (force, supercell) =
            frozen_phonon_force_constants(&calc, &geometry(0.0, 3), [1; 3], &scf, h).unwrap();
        assert_eq!(supercell.molecule.spin_multiplicity(), 3);
        assert!(force.converged && force.warnings.is_empty());
        assert!((force.blocks[0][(0, 0)] - triplet).abs() < 1e-11);
        assert!((triplet - singlet).abs() > 1e-3);
        eprintln!(
            "frozen H2 displacement {h} bohr; triplet {triplet:.9e}, singlet {singlet:.9e} Eh/bohr^2"
        );
    }
}

#[test]
fn incomplete_strain_response_survives_moduli_and_christoffel_postprocessing() {
    let calc = GxtbCalculator::new(ParameterStore::from_path("data/parameters").unwrap());
    let water = water_cell();
    let options = GeneratedScfOptions::default();
    assert!(
        calc.generate_scf_state(&water, options.clone())
            .unwrap()
            .scf
            .converged
    );
    let mut capped = ElasticOptions::default();
    capped.solver.max_iterations = 1;
    let source = analytic_elastic_constants(&calc, &water, &options, &capped).unwrap();
    assert!(!source.converged && !source.warnings.is_empty());
    let Provenance::Unconverged {
        residual,
        iterations,
    } = source.provenance
    else {
        panic!("missing strain residual")
    };
    assert!(residual.is_finite() && residual > 0.0 && iterations > 0);
    let moduli = elastic_moduli_report(&calc, &water, &options, &capped).unwrap();
    let acoustic = christoffel_report(
        &calc,
        &water,
        &options,
        &capped,
        &ChristoffelOptions {
            polar_samples: 4,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(!moduli.converged && acoustic.converged == Some(false));
    assert_eq!(moduli.provenance, source.provenance);
    assert_eq!(acoustic.provenance, Some(source.provenance));
    for warning in &source.warnings {
        assert!(moduli.warnings.contains(warning) && moduli.messages.contains(warning));
        assert!(acoustic.warnings.contains(warning) && acoustic.messages.contains(warning));
    }
    assert!(moduli.warnings.iter().any(|w| w.contains("provisional")));
    assert!(acoustic.warnings.iter().any(|w| w.contains("provisional")));
    eprintln!(
        "SCF converged; capped strain residual {residual:.9e}, {iterations} iterations, {} causal warnings passed into both reports",
        source.warnings.len()
    );
    let completed = ElasticOptions::default();
    let full = elastic_moduli_report(&calc, &water, &options, &completed).unwrap();
    let acoustic = christoffel_report(
        &calc,
        &water,
        &options,
        &completed,
        &ChristoffelOptions {
            polar_samples: 4,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(full.converged && acoustic.converged == Some(true));
    assert_eq!(full.provenance, Provenance::Analytic);
    assert_eq!(acoustic.provenance, Some(Provenance::Analytic));
}
