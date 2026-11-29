// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Independent small-system linear response from the full complex ground-state Fock Jacobian.
//! See docs/floquet-validation.md for the relation of the molecular Liouville oracle to Orr and Ward (1971), DOI 10.1080/00268977100100481.

use faer::Mat;
use faer::linalg::solvers::Solve;
use gxtb_rs::magnetic::{
    MagneticModel,
    field::{LondonPhaseModel, MagneticFieldOptions, magnetic_energy_and_fock},
    scf_complex::ComplexMatrix,
};
use gxtb_rs::matrix::Matrix;
use gxtb_rs::response::perturbation::{AoBlocks, ElectricField, Perturbation, ResponseContext};
use gxtb_rs::{
    GeneratedScfOptions, GeneratedScfState, GxtbCalculator, Molecule, Result,
    generalized_symmetric_eigen,
};

/// Differentiate real and imaginary Hermitian tangent directions separately and directly solve the coupled density equation.
pub fn complex_alpha(
    calc: &GxtbCalculator,
    mol: &Molecule,
    scf: &GeneratedScfOptions,
    state: &GeneratedScfState,
    frequency: f64,
    step: f64,
) -> Result<[[f64; 3]; 3]> {
    let eig = generalized_symmetric_eigen(&state.scf.fock, &state.overlap)?;
    let c = &eig.vectors;
    let n = c.nrows();
    let occ = state.scf.density.trace_product(&state.overlap)?.round() as usize / 2;
    let pairs: Vec<_> = (0..occ)
        .flat_map(|i| (occ..n).map(move |a| (a, i)))
        .collect();
    let count = pairs.len();
    let config = MagneticFieldOptions {
        model: MagneticModel::LondonPhaseInheritance,
        phase_model: LondonPhaseModel::PairMidpoint,
        ..Default::default()
    };
    let context = ResponseContext {
        calculator: calc,
        molecule: mol,
        options: scf,
        state,
        density: &state.scf.density,
    };
    let mut field = Vec::new();
    for j in 0..3 {
        let AoBlocks::Molecular(w) = ElectricField::new(j).first_order(&context)?.fock else {
            unreachable!()
        };
        field.push(c.transpose().mul(&w)?.mul(c)?);
    }
    let mut equations = Mat::<f64>::zeros(2 * count, 2 * count);
    for (column, &(a, i)) in pairs.iter().enumerate() {
        for component in 0..2 {
            let mut d = Matrix::zeros(n, n);
            d[(a, i)] = 1.;
            d[(i, a)] = if component == 0 { 1. } else { -1. };
            let dp = c.mul(&d)?.mul(&c.transpose())?;
            let mut jac = Matrix::zeros(n, n);
            for (multiplier, weight) in [(-2., 1.), (-1., -8.), (1., 8.), (2., -1.)] {
                let mut p = ComplexMatrix::from_real(state.scf.density.clone());
                if component == 0 {
                    p.re.add_scaled_assign(&dp, multiplier * step)?;
                } else {
                    p.im.add_scaled_assign(&dp, multiplier * step)?;
                }
                let (_, f) = magnetic_energy_and_fock(state, scf, [0.; 3], &config, &p)?;
                jac.add_scaled_assign(
                    if component == 0 { &f.re } else { &f.im },
                    weight / (12. * step),
                )?;
            }
            let jac = c.transpose().mul(&jac)?.mul(c)?;
            for (row, &(b, j)) in pairs.iter().enumerate() {
                equations[(component * count + row, component * count + column)] = 2. * jac[(b, j)];
            }
            equations[(component * count + column, component * count + column)] +=
                eig.values[a] - eig.values[i];
        }
        equations[(column, count + column)] = frequency;
        equations[(count + column, column)] = frequency;
    }
    let rhs = Mat::from_fn(2 * count, 3, |row, k| {
        if row < count {
            let (a, i) = pairs[row];
            -2. * field[k][(a, i)]
        } else {
            0.
        }
    });
    let amplitudes = equations.partial_piv_lu().solve(&rhs);
    Ok(std::array::from_fn(|j| {
        std::array::from_fn(|k| {
            -2. * pairs
                .iter()
                .enumerate()
                .map(|(r, &(a, i))| field[j][(a, i)] * amplitudes[(r, k)])
                .sum::<f64>()
        })
    }))
}
