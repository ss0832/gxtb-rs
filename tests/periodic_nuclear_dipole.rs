// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Gaussian integrals of the periodic nuclear moment against a real-space identity.

use std::f64::consts::PI;

use gxtb_rs::formula::coulomb::CoulombShell;
use gxtb_rs::formula::diatomic::cartesian_to_spherical_transform;
use gxtb_rs::integrals::GeneratedSccPotential;
use gxtb_rs::magnetic::periodic::{
    periodic_nuclear_dipole_operators, periodic_nuclear_dipole_response,
};
use gxtb_rs::magnetic::scf_complex::{
    ComplexFockBuilder, ComplexMatrix, ComplexScfOptions, run_complex_scf,
};
use gxtb_rs::matrix::Matrix;
use gxtb_rs::periodic::Lattice;
use gxtb_rs::{Atom, GeneratedScfOptions, GxtbCalculator, Molecule, ParameterStore};

#[test]
fn cubic_gaussian_pso_and_dso_match_the_real_lattice_gauss_law() {
    for exponent in [0.5, 30.0] {
        cubic_gaussian_check(exponent);
    }
}

fn cubic_gaussian_check(exponent: f64) {
    let cell = 6.0;
    let gauss_exponent = 2.0 * exponent;
    let lattice = Lattice::new([[cell, 0.0, 0.0], [0.0, cell, 0.0], [0.0, 0.0, cell]]).unwrap();
    let shells = [
        CoulombShell {
            angular_momentum: 0,
            center: [0.0; 3],
            exponents: vec![exponent],
            coefficients: vec![1.0],
            ao_offset: 0,
        },
        CoulombShell {
            angular_momentum: 1,
            center: [0.0; 3],
            exponents: vec![exponent],
            coefficients: vec![1.0],
            ao_offset: 1,
        },
    ];
    // The periodic Poisson equation has a uniform neutralizing background.
    // Integration by parts over the Gaussian gives
    // ∫x E_x exp(-p r²) = 4π/(6p) [Σ_T exp(-p T²) - (π/p)^(3/2)/V].
    // This direct lattice sum uses no reciprocal-vector grid or AO recurrence.
    let sum_1d: f64 = (-6_i32..=6)
        .map(|i| (-gauss_exponent * (cell * f64::from(i)).powi(2)).exp())
        .sum();
    let field_position = 4.0 * PI / (6.0 * gauss_exponent)
        * (sum_1d.powi(3) - (PI / gauss_exponent).powf(1.5) / cell.powi(3));
    let s_norm_square = (2.0 * exponent / PI).powf(1.5);
    let p_expected = 4.0 * exponent * s_norm_square * field_position;
    let s_expected = 2.0 * s_norm_square * field_position;
    let transform = cartesian_to_spherical_transform(1).unwrap();
    let mut errors = Vec::new();
    // The cutoff divides the reciprocal and the real sum, not the accuracy.
    for cutoff in [2.0, 4.0, 8.0, 16.0] {
        let results =
            periodic_nuclear_dipole_operators(&lattice, &shells, [0.0; 3], 4.0, cutoff).unwrap();
        assert_eq!(results.len(), 1);
        let home = &results[0];
        assert_eq!(home.image, [0; 3]);
        let mut error = 0.0_f64;
        for alpha in 0..3 {
            let mut spherical = Matrix::zeros(3, 3);
            for i in 0..3 {
                for j in 0..3 {
                    spherical[(i, j)] = home.pso[alpha][(i + 1, j + 1)];
                }
            }
            let cartesian = transform
                .mul(&spherical)
                .unwrap()
                .mul(&transform.transpose())
                .unwrap();
            let first = (alpha + 1) % 3;
            let second = (alpha + 2) % 3;
            for i in 0..3 {
                for j in 0..3 {
                    let expected = if (i, j) == (first, second) {
                        p_expected
                    } else if (i, j) == (second, first) {
                        -p_expected
                    } else {
                        0.0
                    };
                    error = error.max((cartesian[(i, j)] - expected).abs() / p_expected);
                }
            }
            assert!(home.pso[alpha][(0, 0)].abs() < 1e-15);
            for beta in 0..3 {
                let expected = if alpha == beta { s_expected } else { 0.0 };
                error = error
                    .max((home.dso_midpoint[alpha][beta][(0, 0)] - expected).abs() / s_expected);
            }
        }
        errors.push(error);
    }
    println!(
        "nuclear dipole raw PSO = {p_expected:.9e} bohr^-3 and DSO = {s_expected:.9e} bohr^-1, relative errors {errors:?}"
    );
    assert!(p_expected > 0.1 && s_expected > 0.1);
    assert!(errors.iter().all(|error| *error < 1e-11));
}

struct DipoleField<'a> {
    potential: &'a mut GeneratedSccPotential,
    core: ComplexMatrix,
}

impl ComplexFockBuilder for DipoleField<'_> {
    fn energy_and_fock(
        &mut self,
        density: &ComplexMatrix,
    ) -> gxtb_rs::Result<(f64, ComplexMatrix)> {
        // This fixture turns off exchange. All remaining density-dependent
        // terms use the real density at fixed AO metric. The nuclear source
        // contributes only a fixed, imaginary one-electron block.
        let (nonlinear, image) = self.potential.nonlinear_energy_and_fock(&density.re)?;
        let mut fock = self.core.clone();
        fock.re.add_assign(&image)?;
        let energy = nonlinear + self.core.trace_product_real(density)?;
        Ok((energy, fock))
    }
}

#[test]
fn periodic_lithium_hydride_nuclear_density_matches_reconverged_complex_scf_without_exchange() {
    let molecule = Molecule::new(
        vec![
            Atom {
                atomic_number: 3,
                position: [0.0; 3],
            },
            Atom {
                atomic_number: 1,
                position: [1.9, 0.35, -0.24],
            },
        ],
        0,
    )
    .unwrap()
    .with_cell(Lattice::new([[5.3, 0.0, 0.0], [0.21, 5.5, 0.0], [-0.15, 0.32, 5.9]]).unwrap());
    let calculator = GxtbCalculator::new(ParameterStore::from_path("data/parameters").unwrap());
    let mut scf_options = GeneratedScfOptions {
        include_derivative_buffers: false,
        include_mfx: false,
        include_ofx: false,
        include_d4: false,
        ..Default::default()
    };
    scf_options.scf.energy_tolerance = 2e-14;
    scf_options.scf.residual_tolerance = 2e-12;
    scf_options.scf.density_tolerance = 2e-12;
    let mut state = calculator
        .generate_scf_state(&molecule, scf_options)
        .unwrap();
    let response =
        periodic_nuclear_dipole_response(&state, 1, 7.0, 28.0, &Default::default()).unwrap();
    assert!(response.converged && response.residual < 1e-10);
    assert_eq!(response.density.len(), 1);
    let overlap = ComplexMatrix::from_real(state.overlap.clone());
    let density =
        ComplexMatrix::from_real(state.electronic_state.density.as_ref().unwrap().clone());
    let (_, zero_field_scc) = state
        .scc_potential
        .nonlinear_energy_and_fock(&density.re)
        .unwrap();
    let core_real = state
        .electronic_state
        .fock
        .as_ref()
        .unwrap()
        .sub(&zero_field_scc)
        .unwrap();
    let electrons = state.electronic_state.electron_count.unwrap();
    let controls = ComplexScfOptions {
        energy_tolerance: 1e-14,
        residual_tolerance: 1e-12,
        ..Default::default()
    };
    let mut errors = [0.0_f64; 4];
    let mut richardson = 0.0_f64;
    let mut induced = 0.0_f64;
    for axis in 0..3 {
        let response_component = &response.density[0][axis];
        induced = induced.max(response_component.max_abs());
        let mut run = |field: f64| {
            let mut builder = DipoleField {
                potential: &mut state.scc_potential,
                core: ComplexMatrix {
                    re: core_real.clone(),
                    im: response.bare_fock[axis].scaled(field),
                },
            };
            let field_state = run_complex_scf(
                &mut builder,
                &overlap,
                density.clone(),
                electrons,
                &controls,
            )
            .unwrap();
            assert!(field_state.converged && field_state.hermiticity_defect < 1e-12);
            field_state.density.im
        };
        let estimate = [0.16, 0.08, 0.04, 0.02]
            .map(|step| run(step).sub(&run(-step)).unwrap().scaled(0.5 / step));
        for (maximum, component) in errors.iter_mut().zip(&estimate) {
            *maximum = maximum.max(response_component.sub(component).unwrap().max_abs());
        }
        let refined = estimate[3]
            .scaled(4.0)
            .sub(&estimate[2])
            .unwrap()
            .scaled(1.0 / 3.0);
        richardson = richardson.max(response_component.sub(&refined).unwrap().max_abs());
    }
    println!(
        "periodic LiH orbital nuclear source: max response {induced:.9e}, four complex SCF differences {errors:?}, Richardson {richardson:.9e}"
    );
    assert!(induced > 1e-5);
    assert!((3.7..4.3).contains(&(errors[0] / errors[1])));
    assert!(richardson < 2e-9);
}
