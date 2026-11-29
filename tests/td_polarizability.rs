// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Static polarizability: CPHF/UCPHF linear response vs the production
//! finite-field (`--efield`) path. This is the end-to-end gate for the whole
//! response plumbing (field operators, kernel, solver, density contraction):
//! `α = dμ/dF` from ±field SCF dipoles and `α = −∂²E/∂F²` from field energies
//! must both match the analytic response tensor.

use gxtb_rs::{
    CoordinateUnit, GeneratedScfOptions, GxtbCalculator, Molecule, ParameterStore,
    static_polarizability,
};

fn calculator() -> GxtbCalculator {
    GxtbCalculator::new(ParameterStore::from_path("data/parameters").expect("parameters"))
}

fn water() -> Molecule {
    Molecule::from_xyz_file("data/water.xyz", CoordinateUnit::Angstrom).expect("water geometry")
}

fn options(field: Option<[f64; 3]>) -> GeneratedScfOptions {
    let mut options = GeneratedScfOptions::default();
    options.include_derivative_buffers = false;
    options.electric_field = field;
    options
}

/// Central-difference dμ/dF and −∂²E/∂F² references from full ±field SCF runs.
fn finite_field_references(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    h: f64,
) -> ([[f64; 3]; 3], [f64; 3]) {
    let zero = calculator
        .calculate_with_generated_scf(molecule, options(None))
        .expect("zero-field run");
    let mut dmu = [[0.0; 3]; 3];
    let mut d2e = [0.0; 3];
    for kappa in 0..3 {
        let mut field = [0.0; 3];
        field[kappa] = h;
        let plus = calculator
            .calculate_with_generated_scf(molecule, options(Some(field)))
            .expect("plus-field run");
        field[kappa] = -h;
        let minus = calculator
            .calculate_with_generated_scf(molecule, options(Some(field)))
            .expect("minus-field run");
        let plus_dipole = plus
            .dipole
            .expect("this fixture is molecular, so it has a length-gauge dipole");
        let minus_dipole = minus
            .dipole
            .expect("this fixture is molecular, so it has a length-gauge dipole");
        for lambda in 0..3 {
            dmu[lambda][kappa] = (plus_dipole[lambda] - minus_dipole[lambda]) / (2.0 * h);
        }
        d2e[kappa] =
            -(plus.energy.total() + minus.energy.total() - 2.0 * zero.energy.total()) / (h * h);
    }
    (dmu, d2e)
}

#[test]
fn water_polarizability_matches_finite_field() {
    let calculator = calculator();
    let molecule = water();
    let alpha = static_polarizability(&calculator, &molecule, &options(None))
        .expect("analytic polarizability");
    assert!(
        alpha.max_cg_residual < 1.0e-6,
        "CG residual {}",
        alpha.max_cg_residual
    );
    // Tensor symmetry (exact identity of the response formulation).
    for k in 0..3 {
        for l in (k + 1)..3 {
            let asym = (alpha.tensor[k][l] - alpha.tensor[l][k]).abs();
            assert!(asym < 1.0e-8, "α[{k}][{l}] asymmetry {asym:e}");
        }
    }
    // Positive-definite diagonal for a stable ground state.
    for k in 0..3 {
        assert!(
            alpha.tensor[k][k] > 0.0,
            "α[{k}][{k}] = {} not positive",
            alpha.tensor[k][k]
        );
    }
    let (dmu, d2e) = finite_field_references(&calculator, &molecule, 1.0e-3);
    for k in 0..3 {
        for l in 0..3 {
            let delta = (alpha.tensor[l][k] - dmu[l][k]).abs();
            assert!(
                delta < 2.0e-4,
                "α[{l}][{k}] analytic {} vs FD dμ/dF {}",
                alpha.tensor[l][k],
                dmu[l][k]
            );
        }
        let delta = (alpha.tensor[k][k] - d2e[k]).abs();
        assert!(
            delta < 5.0e-4,
            "α[{k}][{k}] analytic {} vs −∂²E/∂F² {}",
            alpha.tensor[k][k],
            d2e[k]
        );
    }
}

#[test]
fn open_shell_polarizability_matches_finite_field() {
    // Slightly distorted planar CH3 radical (bohr), doublet — the UCPHF path.
    let molecule = Molecule::with_charge_and_multiplicity(
        vec![
            gxtb_rs::Atom {
                atomic_number: 6,
                position: [0.02, -0.01, 0.06],
            },
            gxtb_rs::Atom {
                atomic_number: 1,
                position: [2.05, 0.11, -0.04],
            },
            gxtb_rs::Atom {
                atomic_number: 1,
                position: [-1.00, 1.76, 0.02],
            },
            gxtb_rs::Atom {
                atomic_number: 1,
                position: [-1.06, -1.73, -0.01],
            },
        ],
        0,
        2,
    )
    .expect("CH3 radical");
    let calculator = calculator();
    let alpha = static_polarizability(&calculator, &molecule, &options(None))
        .expect("open-shell polarizability");
    assert!(
        alpha.max_cg_residual < 1.0e-6,
        "CG residual {}",
        alpha.max_cg_residual
    );
    let (dmu, _) = finite_field_references(&calculator, &molecule, 1.0e-3);
    for k in 0..3 {
        for l in 0..3 {
            let delta = (alpha.tensor[l][k] - dmu[l][k]).abs();
            assert!(
                delta < 5.0e-4,
                "α[{l}][{k}] analytic {} vs FD dμ/dF {}",
                alpha.tensor[l][k],
                dmu[l][k]
            );
        }
    }
}
