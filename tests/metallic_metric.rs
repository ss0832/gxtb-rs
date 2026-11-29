// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Particle-conserving density derivatives at a nearly saturated filling.

use gxtb_rs::hessian::metallic::{MolecularSmearedState, UnrestrictedSmearedState};
use gxtb_rs::matrix::Matrix;
use gxtb_rs::response::ResponseSolverConfig;
use gxtb_rs::scf::generalized_symmetric_eigen;

fn exact_densities(
    fock: &Matrix,
    overlap: &Matrix,
    electrons: f64,
    spin_weight: f64,
    kt: f64,
) -> gxtb_rs::Result<[Matrix; 2]> {
    let eigen = generalized_symmetric_eigen(fock, overlap)?;
    let energy = &eigen.values;
    let filling = |e: f64, mu: f64| spin_weight / (1.0 + ((e - mu) / kt).exp());
    let (mut low, mut high) = (energy[0] - 0.5, energy[3] + 0.5);
    for _ in 0..90 {
        let mu = 0.5 * (low + high);
        if energy.iter().map(|&e| filling(e, mu)).sum::<f64>() < electrons {
            low = mu;
        } else {
            high = mu;
        }
    }
    let mut density = Matrix::zeros(4, 4);
    let mut weighted = Matrix::zeros(4, 4);
    for i in 0..4 {
        let f = filling(energy[i], 0.5 * (low + high));
        for row in 0..4 {
            for col in 0..4 {
                let element = f * eigen.vectors[(row, i)] * eigen.vectors[(col, i)];
                density[(row, col)] += element;
                weighted[(row, col)] += element * energy[i];
            }
        }
    }
    Ok([density, weighted])
}

#[test]
fn saturated_active_pairs_preserve_molecular_pulay_response() -> gxtb_rs::Result<()> {
    let overlap = Matrix::identity(4);
    let fock = Matrix::from_vec(
        4,
        4,
        vec![
            -0.39, 0., 0., 0., 0., -0.17, 0., 0., 0., 0., 0.17, 0., 0., 0., 0., 0.39,
        ],
    )?;
    let ds = Matrix::from_vec(
        4,
        4,
        vec![
            0.04, 0.10, 0.013, -0.027, 0.10, -0.03, 0.018, 0.011, 0.013, 0.018, -0.01, 0.003,
            -0.027, 0.011, 0.003, 0.02,
        ],
    )?;
    let df = Matrix::from_vec(
        4,
        4,
        vec![
            0.013, 0.039, 0.008, 0.027, 0.039, -0.009, 0.056, -0.019, 0.008, 0.056, 0.016, -0.008,
            0.027, -0.019, -0.008, -0.002,
        ],
    )?;
    let kt = 0.005;
    let restricted = MolecularSmearedState::from_converged_restricted(&fock, &overlap, 4, kt)?;
    let unrestricted = UnrestrictedSmearedState::from_converged(&fock, &fock, &overlap, 2, 2, kt)?;
    assert_eq!(restricted.occupations()[0], 2.0);
    assert!((0.0..4e-15).contains(&(2.0 - restricted.occupations()[1])));
    assert!(restricted.occupations()[1] < 2.0);
    let config = ResponseSolverConfig {
        tolerance: 1e-10,
        ..Default::default()
    };
    let analytical = restricted.solve(
        &df,
        &ds,
        &mut |_| Ok(Matrix::zeros(4, 4)),
        "restricted",
        &config,
    )?;
    let spin = unrestricted.solve(
        &df,
        &df,
        &ds,
        &mut |_, _| Ok((Matrix::zeros(4, 4), Matrix::zeros(4, 4))),
        "unrestricted",
        &config,
    )?;
    assert!(analytical.converged && spin.converged);
    let references = [
        ([analytical.density, analytical.energy_weighted], 4.0, 2.0),
        ([spin.density_alpha, spin.energy_weighted_alpha], 2.0, 1.0),
        ([spin.density_beta, spin.energy_weighted_beta], 2.0, 1.0),
    ];
    for (expected, electrons, weight) in references {
        let finite = |step: f64| -> gxtb_rs::Result<[Matrix; 2]> {
            let mut bumped_fock = fock.clone();
            bumped_fock.add_scaled_assign(&df, step)?;
            let mut bumped_overlap = overlap.clone();
            bumped_overlap.add_scaled_assign(&ds, step)?;
            exact_densities(&bumped_fock, &bumped_overlap, electrons, weight, kt)
        };
        let mut errors = [[0.0_f64; 2]; 4];
        let mut previous: [Matrix; 2] = std::array::from_fn(|_| Matrix::zeros(4, 4));
        let mut richardson = [0.0_f64; 2];
        for (index, h) in [0.016, 0.008, 0.004, 0.002].into_iter().enumerate() {
            let plus = finite(h)?;
            let minus = finite(-h)?;
            for sector in 0..2 {
                let derivative = plus[sector].sub(&minus[sector])?.scaled(0.5 / h);
                errors[index][sector] = derivative.sub(&expected[sector])?.max_abs();
                if index == 3 {
                    let refined = derivative
                        .scaled(4.0)
                        .sub(&previous[sector])?
                        .scaled(1.0 / 3.0);
                    richardson[sector] = refined.sub(&expected[sector])?.max_abs();
                }
                previous[sector] = derivative;
            }
        }
        println!("spin weight {weight}: P/W errors {errors:?}, Richardson {richardson:?}");
        assert!(richardson[0] < 1e-9 && richardson[1] < 1e-9);
        assert!((3.3..=4.7).contains(&(errors[0][0] / errors[1][0])));
    }
    Ok(())
}

#[test]
fn thermal_response_uses_the_level_at_which_occupations_were_evaluated() -> gxtb_rs::Result<()> {
    let kt = 0.01;
    let overlap = Matrix::identity(3);
    let energies = [-0.2, 0.2, 0.2];
    let mut fock = Matrix::zeros(3, 3);
    let field = [0.02, -0.03, 0.045];
    let mut perturbation = Matrix::zeros(3, 3);
    for i in 0..3 {
        fock[(i, i)] = energies[i];
        perturbation[(i, i)] = field[i];
    }
    let state = MolecularSmearedState::from_converged_spin(&fock, &overlap, 1, kt)?;
    let (filled, reported_level) = gxtb_rs::scf::fermi_occupations_with_level(&energies, 1., kt);
    // The HOMO–LUMO midpoint already meets the compatibility filler count
    // tolerance. One final Newton update moves only its reported level.
    let tail = (-20.0_f64).exp();
    assert!(reported_level < -0.002);
    assert_eq!(filled, state.occupations());
    assert!((filled[1] - tail / (1.0 + tail)).abs() < 1e-23);
    let slope = tail / (kt * (1.0 + tail).powi(2));
    let zero = Matrix::zeros(3, 3);
    let response = state.solve(
        &perturbation,
        &zero,
        &mut |_| Ok(zero.clone()),
        "thermal population response",
        &ResponseSolverConfig {
            tolerance: 1e-12,
            ..Default::default()
        },
    )?;
    assert!(response.converged);
    let multiplier = field.into_iter().sum::<f64>() / 3.0;
    let error = response
        .delta_f
        .iter()
        .zip(field)
        .map(|(got, shift)| (got + slope * (shift - multiplier)).abs())
        .fold(0.0_f64, f64::max);
    println!(
        "evaluated occupation chemical potential {:.9e}, reported {:.9e}, δf error {error:.9e}",
        state.smearing().fermi_level(),
        reported_level,
    );
    assert!(error < 1e-16);
    assert!(response.delta_f.iter().sum::<f64>().abs() < 1e-20);
    Ok(())
}
