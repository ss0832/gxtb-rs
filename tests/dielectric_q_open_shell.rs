// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Finite-wavevector longitudinal response of a collinear periodic radical.

use faer::c64;
use gxtb_rs::dfpt::dynmat_q::{DynmatQInputs, dynamical_matrix_q};
use gxtb_rs::dfpt::field_q::dielectric_response_at_q;
use gxtb_rs::matrix::Matrix;
use gxtb_rs::molecule::dot;
use gxtb_rs::periodic::Lattice;
use gxtb_rs::phonon::supercell::build_supercell;
use gxtb_rs::response::ResponseSolverConfig;
use gxtb_rs::scf::{
    UnrestrictedScfInput, UnrestrictedScfPotential, generalized_symmetric_eigen,
    run_unrestricted_scf_with_potential,
};
use gxtb_rs::{Atom, GeneratedScfOptions, GxtbCalculator, Molecule, ParameterStore};

fn nh2() -> Molecule {
    Molecule::with_charge_and_multiplicity(
        vec![
            Atom {
                atomic_number: 7,
                position: [0.0, 0.0, 0.0],
            },
            Atom {
                atomic_number: 1,
                position: [1.50, 0.05, 1.20],
            },
            Atom {
                atomic_number: 1,
                position: [-1.46, 0.10, 1.25],
            },
        ],
        0,
        2,
    )
    .unwrap()
    .with_cell(Lattice::new([[7.5, 0.0, 0.0], [0.3, 7.6, 0.0], [-0.2, 0.25, 7.4]]).unwrap())
}

#[test]
fn open_shell_q_shell_response_matches_reconverged_supercell() {
    let primitive = nh2();
    check_shell_response(&primitive, GeneratedScfOptions::default(), "NH2");
}

#[test]
fn open_shell_thermal_q_shell_response_matches_reconverged_supercell() {
    let (primitive, options) = thermal_h3();
    check_shell_response(&primitive, options, "thermal H3");
}

fn thermal_h3() -> (Molecule, GeneratedScfOptions) {
    let primitive = Molecule::with_charge_and_multiplicity(
        [[0.0; 3], [1.6, 0.17, 0.32], [0.31, 2.14, -0.26]]
            .into_iter()
            .map(|position| Atom {
                atomic_number: 1,
                position,
            })
            .collect(),
        0,
        2,
    )
    .unwrap()
    .with_cell(Lattice::new([[7.2, 0.0, 0.0], [0.52, 15.5, 0.0], [-0.36, 0.81, 17.2]]).unwrap());
    let mut options = GeneratedScfOptions {
        include_d4: false,
        ..Default::default()
    };
    options.scf.electronic_kt = Some(0.035);
    (primitive, options)
}

fn thermal_density(fock: &Matrix, metric: &Matrix, particles: usize, kt: f64) -> Matrix {
    let eigen = generalized_symmetric_eigen(fock, metric).unwrap();
    let n = eigen.values.len();
    let fermi = |energy: f64, mu: f64| 1.0 / (1.0 + ((energy - mu) / kt).exp());
    let mut lower = eigen.values[0] - 64.0 * kt;
    let mut upper = eigen.values[n - 1] + 64.0 * kt;
    for _ in 0..90 {
        let mid = (lower + upper) / 2.0;
        let n_electrons: f64 = eigen.values.iter().map(|&e| fermi(e, mid)).sum();
        if n_electrons < particles as f64 {
            lower = mid;
        } else {
            upper = mid;
        }
    }
    let mut density = Matrix::zeros(n, n);
    for (orbital, &energy) in eigen.values.iter().enumerate() {
        let occupation = fermi(energy, (lower + upper) / 2.0);
        for row in 0..n {
            for col in 0..n {
                density[(row, col)] +=
                    occupation * eigen.vectors[(row, orbital)] * eigen.vectors[(col, orbital)];
            }
        }
    }
    density
}

fn reconverge_thermal_wave(
    input: UnrestrictedScfInput,
    mut potential: impl UnrestrictedScfPotential,
    kt: f64,
) -> Matrix {
    // An independently filled fixed point of the full nonlinear Fock, without
    // response kernels, occupation derivatives, SCC mixing or shared filler.
    let mut alpha = input.initial_alpha_density.unwrap();
    let mut beta = input.initial_beta_density.unwrap();
    for _ in 0..400 {
        let mut alpha_fock = input.h_core.clone();
        let mut beta_fock = input.h_core.clone();
        potential
            .energy_and_focks(&alpha, &beta, &mut alpha_fock, &mut beta_fock)
            .unwrap();
        let new_alpha = thermal_density(&alpha_fock, &input.overlap, input.alpha_electrons, kt);
        let new_beta = thermal_density(&beta_fock, &input.overlap, input.beta_electrons, kt);
        let d_alpha = new_alpha.sub(&alpha).unwrap();
        let d_beta = new_beta.sub(&beta).unwrap();
        if d_alpha.max_abs().max(d_beta.max_abs()) < 1e-13 {
            let mut total = new_alpha;
            total.add_assign(&new_beta).unwrap();
            return total;
        }
        alpha.add_scaled_assign(&d_alpha, 0.25).unwrap();
        beta.add_scaled_assign(&d_beta, 0.25).unwrap();
    }
    panic!("independent finite wave thermal SCF did not converge");
}

fn check_shell_response(primitive: &Molecule, mut options: GeneratedScfOptions, system_name: &str) {
    let replication = [3, 1, 1];
    let supercell = build_supercell(primitive, replication).unwrap();
    let calculator = GxtbCalculator::new(ParameterStore::from_path("data/parameters").unwrap());
    options.include_derivative_buffers = false;
    options.scf.energy_tolerance = 1e-14;
    options.scf.density_tolerance = 1e-12;
    options.scf.residual_tolerance = 1e-12;
    let mut state = calculator
        .generate_scf_state(&supercell.molecule, options.clone())
        .unwrap();
    let config = ResponseSolverConfig {
        tolerance: 1e-11,
        ..Default::default()
    };
    let report = dielectric_response_at_q(
        &mut state,
        &supercell.molecule,
        replication,
        &options,
        [1.0 / 3.0, 0.0, 0.0],
        &config,
    )
    .unwrap();
    report.require_converged().unwrap();
    let reference = dielectric_response_at_q(
        &mut state,
        &supercell.molecule,
        replication,
        &options,
        [-1.0 / 3.0, 0.0, 0.0],
        &config,
    )
    .unwrap();
    reference.require_converged().unwrap();
    let nshell = report.induced_shell_charges.len();
    let q_cartesian = primitive.cell().unwrap().reciprocal()[0].map(|value| value / 3.0);
    for (reported, expected) in report.q_cartesian.iter().zip(q_cartesian) {
        assert!((*reported - expected).abs() < 1e-14);
    }
    let shells = state.scc_potential.ao_shell_indices();
    let wave: Vec<_> = state
        .shell_atoms
        .iter()
        .map(|atom| {
            let angle = dot(q_cartesian, supercell.molecule.atoms()[*atom].position);
            c64::new(angle.cos(), angle.sin())
        })
        .collect();
    let scf = state.unrestricted_scf.as_ref().unwrap();
    // Recover the shared one-electron core of the actual reference, including
    // the anisotropic band term omitted from the separately reported H0.
    let mut alpha_interaction = Matrix::zeros(state.ao_count, state.ao_count);
    let mut beta_interaction = alpha_interaction.clone();
    state
        .scc_potential
        .clone()
        .energy_and_focks(
            &scf.alpha_density,
            &scf.beta_density,
            &mut alpha_interaction,
            &mut beta_interaction,
        )
        .unwrap();
    let core = scf.alpha_fock.sub(&alpha_interaction).unwrap();
    let beta_core = scf.beta_fock.sub(&beta_interaction).unwrap();
    assert!(core.sub(&beta_core).unwrap().max_abs() < 1e-10);
    if let Some(kt) = options.scf.electronic_kt {
        for (energies, count) in [
            (
                &scf.orbital_energies_alpha,
                state.electronic_state.alpha_electron_count.unwrap(),
            ),
            (
                &scf.orbital_energies_beta,
                state.electronic_state.beta_electron_count.unwrap(),
            ),
        ] {
            let occupations =
                gxtb_rs::scf::fermi_occupations_with_level(energies, count as f64, kt).0;
            assert!(occupations.iter().any(|&f| 1e-3 < f && f < 1.0 - 1e-3));
        }
    } else {
        assert!(core.sub(&state.h0).unwrap().max_abs() > 1e-4);
    }
    let as_density = |strength: f64, part: fn(c64) -> f64| {
        let mut h_core = core.clone();
        for row in 0..state.ao_count {
            for col in 0..state.ao_count {
                h_core[(row, col)] -= strength
                    * 0.5
                    * (part(wave[shells[row]]) + part(wave[shells[col]]))
                    * state.overlap[(row, col)];
            }
        }
        let input = UnrestrictedScfInput {
            h_core,
            overlap: state.overlap.clone(),
            alpha_electrons: state.electronic_state.alpha_electron_count.unwrap(),
            beta_electrons: state.electronic_state.beta_electron_count.unwrap(),
            initial_alpha_density: Some(scf.alpha_density.clone()),
            initial_beta_density: Some(scf.beta_density.clone()),
        };
        let mut potential = state.scc_potential.clone();
        if let Some(kt) = options.scf.electronic_kt {
            reconverge_thermal_wave(input, potential, kt)
        } else {
            let result =
                run_unrestricted_scf_with_potential(&input, &mut potential, &options.scf).unwrap();
            assert!(result.converged, "finite wave SCF at {strength:.3e}");
            result.density
        }
    };
    let expected: Vec<_> = supercell
        .translations
        .iter()
        .flat_map(|translation| {
            let angle = dot(*translation, q_cartesian);
            let phase = c64::new(angle.cos(), angle.sin());
            report
                .induced_shell_charges
                .iter()
                .map(move |&charge| phase * charge)
        })
        .collect();
    let scale = expected.iter().map(|c| c.norm()).fold(0.0_f64, f64::max);
    assert!(scale > 1e-3);
    assert!(expected.iter().map(|c| c.im.abs()).fold(0.0_f64, f64::max) > 1e-3);
    assert!(expected.iter().copied().sum::<c64>().norm() < 1e-10);
    for (plus, minus) in report
        .induced_shell_charges
        .iter()
        .zip(reference.induced_shell_charges)
    {
        assert!((*plus - minus.conj()).norm() < 1e-10);
    }
    assert!(report.chi.re < -1e-6 && report.chi.im.abs() < 1e-12);
    let steps = [0.004, 0.002, 0.001, 0.0005];
    let finite_wave = |step| {
        let mut response = vec![c64::new(0.0, 0.0); nshell * replication[0]];
        for (part, complex_axis) in [
            ((|v: c64| v.re) as fn(c64) -> f64, c64::new(1.0, 0.0)),
            ((|v: c64| v.im) as fn(c64) -> f64, c64::new(0.0, 1.0)),
        ] {
            let difference = as_density(step, part)
                .sub(&as_density(-step, part))
                .unwrap();
            for row in 0..state.ao_count {
                for col in 0..state.ao_count {
                    response[shells[row]] -=
                        complex_axis * difference[(row, col)] * state.overlap[(col, row)]
                            / (2.0 * step);
                }
            }
        }
        response
    };
    let values = std::thread::scope(|scope| {
        steps
            .map(|step| scope.spawn(move || finite_wave(step)))
            .map(|worker| worker.join().unwrap())
    });
    let max_error = |values: &[c64]| {
        values
            .iter()
            .zip(&expected)
            .map(|(got, reference)| (*got - reference).norm())
            .fold(0.0_f64, f64::max)
    };
    let errors = values.each_ref().map(|q| max_error(q));
    let richardson: Vec<_> = values[3]
        .iter()
        .zip(&values[2])
        .map(|(last, before)| (*last * 4.0 - *before) / 3.0)
        .collect();
    let error = max_error(&richardson);
    println!(
        "{system_name} q=(1/3,0,0) shell scale {scale:.9e}, raw errors {errors:?}, Richardson {error:.9e}"
    );
    println!(
        "{system_name} dielectric chi {:?}, epsilon {:?}, residual {:.3e}",
        report.chi, report.epsilon, report.residual
    );
    assert!((3.3..=4.7).contains(&(errors[0] / errors[1])));
    assert!(
        error < 1e-7 * scale,
        "open-shell shell-response difference {error:.9e}"
    );
}

#[test]
fn open_shell_dynamical_matrix_matches_reconverged_wavevector_forces() {
    check_dynamical_matrix(&nh2(), GeneratedScfOptions::default(), "NH2");
}

#[test]
fn open_shell_thermal_dynamical_matrix_matches_reconverged_wavevector_forces() {
    let (primitive, options) = thermal_h3();
    check_dynamical_matrix(&primitive, options, "thermal H3");
}

fn check_dynamical_matrix(primitive: &Molecule, options: GeneratedScfOptions, name: &str) {
    let calculator = GxtbCalculator::new(ParameterStore::from_path("data/parameters").unwrap());
    let mut inputs = DynmatQInputs::build(&calculator, primitive, [3, 1, 1], &options).unwrap();
    let config = ResponseSolverConfig {
        tolerance: 1e-11,
        ..Default::default()
    };
    let q = [1.0 / 3.0, 0.0, 0.0];
    let result = dynamical_matrix_q(&mut inputs, q, &config).unwrap();
    result.require_analytic().unwrap();
    assert!(result.iterations > 1 && result.residual <= 1e-11);
    assert!(result.imaginary_magnitude > 1e-6 && result.hermiticity < 1e-9);
    assert!(result.real.sub(&result.frozen_real).unwrap().max_abs() > 1e-3);
    let rejected = dynamical_matrix_q(&mut inputs, [0.25, 0.0, 0.0], &config).unwrap_err();
    assert!(rejected.to_string().contains("not commensurate"));
    let supercell = &inputs.supercell;
    let dof = primitive.len() * 3;
    let reciprocal = primitive.cell().unwrap().reciprocal()[0];
    let phases: Vec<_> = supercell
        .translations
        .iter()
        .map(|&shift| {
            let angle = -dot(reciprocal, shift) / 3.0;
            c64::new(angle.cos(), angle.sin())
        })
        .collect();
    let reference = inputs.state.unrestricted_scf.as_ref().unwrap();
    let mut displacement_options = inputs.options.clone();
    // One displaced atom breaks the translations that a k-point mesh imposes.
    displacement_options.kpoint_grid = None;
    displacement_options.initial_spin_density = Some((
        reference.alpha_density.clone(),
        reference.beta_density.clone(),
    ));
    // Shift one home-cell coordinate. Gradients in translated cells give
    // the required column after changing T to -T in the image sum.
    let gradient = |coordinate: usize, step: f64| {
        let molecule = &supercell.molecule;
        let mut atoms = molecule.atoms().to_vec();
        atoms[coordinate / 3].position[coordinate % 3] += step;
        let shifted = Molecule::with_charge_and_multiplicity(
            atoms,
            molecule.total_charge(),
            molecule.spin_multiplicity(),
        )
        .unwrap()
        .with_cell(molecule.cell().unwrap().clone());
        let (evaluation, state) = calculator
            .calculate_with_generated_state(&shifted, displacement_options.clone())
            .unwrap();
        assert!(state.scc_converged && state.unrestricted_scf.unwrap().converged);
        evaluation.gradient
    };
    let mut worst = [0.0_f64; 4];
    let mut richardson = 0.0_f64;
    for column in 0..dof {
        let steps = [0.008, 0.004, 0.002, 0.001];
        let estimate = |step| {
            let plus = gradient(column, step);
            let minus = gradient(column, -step);
            (0..dof)
                .map(|row| {
                    phases
                        .iter()
                        .enumerate()
                        .map(|(cell, phase)| {
                            let index = cell * dof + row;
                            let delta = plus[index / 3][index % 3] - minus[index / 3][index % 3];
                            phase * (delta / (2.0 * step))
                        })
                        .sum::<c64>()
                })
                .collect::<Vec<_>>()
        };
        let estimates = std::thread::scope(|scope| {
            steps
                .map(|step| scope.spawn(move || estimate(step)))
                .map(|worker| worker.join().unwrap())
        });
        for row in 0..dof {
            let analytic = c64::new(result.real[(row, column)], result.imag[(row, column)]);
            let extrapolated = (4.0 * estimates[3][row] - estimates[2][row]) / 3.0;
            richardson = richardson.max((analytic - extrapolated).norm());
            for (worst_step, at_step) in worst.iter_mut().zip(&estimates) {
                *worst_step = worst_step.max((analytic - at_step[row]).norm());
            }
        }
        println!("{name} D(q): verified displaced forces for Cartesian column {column}");
    }
    println!(
        "{name} analytic D(1/3,0,0): gradient differences {worst:?}, Richardson {richardson:.9e} Eh/bohr^2, largest Im {:.6e}",
        result.imaginary_magnitude,
    );
    assert!((3.3..=4.7).contains(&(worst[0] / worst[1])));
    assert!(richardson < 3e-6);
}
