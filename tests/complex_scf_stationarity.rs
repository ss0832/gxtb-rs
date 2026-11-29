// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.

use gxtb_rs::Result;
use gxtb_rs::magnetic::scf_complex::{
    ComplexFockBuilder, ComplexMatrix, ComplexScfOptions, ComplexUnrestrictedFockBuilder,
    run_complex_scf, run_complex_unrestricted_scf,
};

fn diagonal(first: f64, second: f64) -> ComplexMatrix {
    let mut matrix = ComplexMatrix::zeros(2, 2);
    matrix.re[(0, 0)] = first;
    matrix.re[(1, 1)] = second;
    matrix
}

struct OccupationCycle;

impl ComplexFockBuilder for OccupationCycle {
    fn energy_and_fock(&mut self, density: &ComplexMatrix) -> Result<(f64, ComplexMatrix)> {
        // S = diag(2, 3). This energy penalizes charge polarization
        // x = 2 P_00 - 3 P_11. E and [F, P]_S are identical on the two
        // integer-charge states, but the canonical filling switches sites.
        let x = 2. * density.re[(0, 0)] - 3. * density.re[(1, 1)];
        Ok((0.5 * x * x, diagonal(2. * x, -3. * x)))
    }
}

impl ComplexUnrestrictedFockBuilder for OccupationCycle {
    fn energy_and_focks(
        &mut self,
        alpha: &ComplexMatrix,
        beta: &ComplexMatrix,
    ) -> Result<(f64, ComplexMatrix, ComplexMatrix)> {
        let (alpha_energy, alpha_fock) = self.energy_and_fock(alpha)?;
        let beta_energy = -2. * beta.re[(0, 0)] + 3. * beta.re[(1, 1)];
        Ok((alpha_energy + beta_energy, alpha_fock, diagonal(-2., 3.)))
    }
}

fn controls(max_cycles: usize) -> ComplexScfOptions {
    ComplexScfOptions {
        max_cycles,
        damping: 0.,
        diis_size: 0,
        ..ComplexScfOptions::default()
    }
}

fn assert_diagonal(matrix: &ComplexMatrix, first: f64, second: f64) {
    assert!((matrix.re[(0, 0)] - first).abs() < 5e-15, "{matrix:?}");
    assert!((matrix.re[(1, 1)] - second).abs() < 5e-15, "{matrix:?}");
    assert_eq!(matrix.re[(0, 1)], 0.);
    assert_eq!(matrix.re[(1, 0)], 0.);
    assert_eq!(matrix.im.max_abs(), 0.);
}

#[test]
fn a_restricted_occupation_cycle_is_unconverged_and_keeps_its_density_weight() {
    let result = run_complex_scf(
        &mut OccupationCycle,
        &diagonal(2., 3.),
        diagonal(1., 0.),
        2,
        &controls(4),
    )
    .unwrap();
    assert!(
        !result.converged,
        "occupation cycle accepted at {}",
        result.cycles
    );
    assert_eq!(result.cycles, 4);
    assert!(result.residual <= 1e-14 && result.energy_delta <= 1e-14);
    assert!((result.occupation_residual - 2.0_f64.sqrt()).abs() < 5e-15);
    assert!(result.warnings[0].contains("canonical density RMS"));
    println!(
        "restricted occupation residual {:.12e}",
        result.occupation_residual
    );
    assert!((result.energy - 2.).abs() < 5e-15);
    assert_diagonal(&result.density, 0., 2. / 3.);
    assert_diagonal(&result.fock, -4., 6.);
    assert_diagonal(&result.energy_weighted_density, 0., 4. / 3.);
    assert!((result.orbital_energies[0] + 2.).abs() < 5e-15);
    assert!((result.orbital_energies[1] - 2.).abs() < 5e-15);
}

#[test]
fn one_oscillating_spin_channel_prevents_unrestricted_convergence() {
    let result = run_complex_unrestricted_scf(
        &mut OccupationCycle,
        &diagonal(2., 3.),
        diagonal(0.5, 0.),
        diagonal(0.5, 0.),
        1,
        1,
        &controls(4),
    )
    .unwrap();
    assert!(
        !result.converged,
        "occupation cycle accepted at {}",
        result.cycles
    );
    assert_eq!(result.cycles, 4);
    assert!(result.residual <= 1e-14 && result.energy_delta <= 1e-14);
    assert!((result.occupation_residual - 0.5 * 2.0_f64.sqrt()).abs() < 5e-15);
    assert!(result.warnings[0].contains("canonical density RMS"));
    println!(
        "unrestricted occupation residual {:.12e}",
        result.occupation_residual
    );
    assert!((result.energy + 0.5).abs() < 5e-15);
    assert_diagonal(&result.alpha_density, 0., 1. / 3.);
    assert_diagonal(&result.alpha_fock, -2., 3.);
    assert_diagonal(&result.alpha_energy_weighted_density, 0., 1. / 3.);
    assert_diagonal(&result.beta_density, 0.5, 0.);
    assert_diagonal(&result.beta_fock, -2., 3.);
    assert_diagonal(&result.beta_energy_weighted_density, -0.5, 0.);
}

struct FixedFock;

impl ComplexFockBuilder for FixedFock {
    fn energy_and_fock(&mut self, density: &ComplexMatrix) -> Result<(f64, ComplexMatrix)> {
        Ok((
            -2. * density.re[(0, 0)] + 3. * density.re[(1, 1)],
            diagonal(-2., 3.),
        ))
    }
}

#[test]
fn an_integer_or_thermal_fixed_filling_has_the_canonical_density_and_weight() {
    let overlap = diagonal(2., 3.);
    for temperature in [0., 0.25] {
        let result = run_complex_scf(
            &mut FixedFock,
            &overlap,
            diagonal(0., 2. / 3.),
            2,
            &ComplexScfOptions {
                electronic_kt: temperature,
                ..controls(4)
            },
        )
        .unwrap();
        assert!(result.converged, "{:?}", result.warnings);
        assert_eq!(result.cycles, 3);
        assert!(result.occupation_residual < 5e-15);
        // Half-filled symmetric spectrum has chemical potential zero.
        let empty = if temperature == 0. {
            0.
        } else {
            1. / (1. + (1. / temperature).exp())
        };
        assert_diagonal(&result.density, 1. - empty, 2. * empty / 3.);
        assert_diagonal(
            &result.energy_weighted_density,
            -(1. - empty),
            2. * empty / 3.,
        );
    }
}

struct FixedComplexFock(ComplexMatrix);

impl ComplexFockBuilder for FixedComplexFock {
    fn energy_and_fock(&mut self, density: &ComplexMatrix) -> Result<(f64, ComplexMatrix)> {
        Ok((self.0.trace_product_real(density)?, self.0.clone()))
    }
}

#[test]
fn a_complex_metric_preserves_the_phase_of_the_canonical_density_and_weight() {
    let mut overlap = diagonal(2., 3.);
    overlap.im[(0, 1)] = 0.4;
    overlap.im[(1, 0)] = -0.4;
    let mut fock = diagonal(-1., 1.);
    fock.im[(0, 1)] = 0.3;
    fock.im[(1, 0)] = -0.3;
    let result = run_complex_scf(
        &mut FixedComplexFock(fock),
        &overlap,
        diagonal(1., 0.),
        2,
        &controls(4),
    )
    .unwrap();
    assert!(result.converged, "{:?}", result.warnings);
    assert!(result.occupation_residual < 5e-15);

    // det(F - epsilon S) = 5.84 epsilon² + 1.24 epsilon - 1.09.
    // The lower eigenvector is proportional to (1, i b).
    let energy = (-1.24 - (1.24_f64.powi(2) + 4. * 5.84 * 1.09).sqrt()) / (2. * 5.84);
    let b = (0.3 - 0.4 * energy) / (1. - 3. * energy);
    let norm = 2. - 0.8 * b + 3. * b * b;
    let mut reference = diagonal(2. / norm, 2. * b * b / norm);
    reference.im[(0, 1)] = -2. * b / norm;
    reference.im[(1, 0)] = 2. * b / norm;
    assert!(reference.im[(0, 1)].abs() > 0.1);
    for (matrix, expected) in [
        (&result.density, reference.clone()),
        (&result.energy_weighted_density, reference.scaled(energy)),
    ] {
        assert!(matrix.re.sub(&expected.re).unwrap().max_abs() < 5e-15);
        assert!(matrix.im.sub(&expected.im).unwrap().max_abs() < 5e-15);
    }
    assert!((result.energy - 2. * energy).abs() < 5e-15);
}

struct CoupledTwoLevel {
    alpha_off_diagonal: Vec<f64>,
}

impl ComplexUnrestrictedFockBuilder for CoupledTwoLevel {
    fn energy_and_focks(
        &mut self,
        alpha: &ComplexMatrix,
        _beta: &ComplexMatrix,
    ) -> Result<(f64, ComplexMatrix, ComplexMatrix)> {
        let off_diagonal = alpha.re[(0, 1)];
        self.alpha_off_diagonal.push(off_diagonal);
        let energy =
            -alpha.re[(0, 0)] + alpha.re[(1, 1)] + 0.4 * off_diagonal + 0.5 * off_diagonal.powi(2);
        let mut fock = diagonal(-1., 1.);
        let coupling = 0.2 + 0.5 * off_diagonal;
        fock.re[(0, 1)] = coupling;
        fock.re[(1, 0)] = coupling;
        Ok((energy, fock, diagonal(-2., 3.)))
    }
}

#[test]
fn unrestricted_diis_extrapolates_the_two_spin_blocks() {
    let mut builder = CoupledTwoLevel {
        alpha_off_diagonal: Vec::new(),
    };
    run_complex_unrestricted_scf(
        &mut builder,
        &diagonal(1., 1.),
        diagonal(1., 0.),
        diagonal(1., 0.),
        1,
        1,
        &ComplexScfOptions {
            diis_size: 2,
            ..controls(3)
        },
    )
    .unwrap();
    assert_eq!(builder.alpha_off_diagonal.len(), 3);

    // The model Fock is [-1, x; x, 1]. Its occupied off-diagonal
    // density is -x/(2*sqrt(1+x²)). The beta commutator is zero.
    let density = |x: f64| -x / (2. * (1. + x * x).sqrt());
    let first_coupling = 0.2;
    let second_coupling = 0.2 + 0.5 * density(first_coupling);
    let first_error = -first_coupling;
    let second_error =
        (first_coupling - second_coupling) / (1. + first_coupling * first_coupling).sqrt();
    let first_coefficient = second_error / (second_error - first_error);
    let extrapolated =
        first_coefficient * first_coupling + (1. - first_coefficient) * second_coupling;
    assert!((builder.alpha_off_diagonal[1] - density(first_coupling)).abs() < 1e-15);
    let actual = builder.alpha_off_diagonal[2];
    println!(
        "unrestricted DIIS density {actual:.15e}; expected {:.15e}",
        density(extrapolated)
    );
    assert!((density(second_coupling) - density(extrapolated)).abs() > 1e-3);
    assert!(
        (actual - density(extrapolated)).abs() < 1e-15,
        "third density {actual:.15e}; expected {:.15e}",
        density(extrapolated)
    );
}
