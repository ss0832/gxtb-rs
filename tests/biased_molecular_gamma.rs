// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.

use gxtb_rs::response::dynamic_beta::{BetaFrequencies, dynamic_first_hyperpolarizability};
use gxtb_rs::response::dynamic_hyperpolarizability::{
    GammaFrequencies, dynamic_second_hyperpolarizability,
};
use gxtb_rs::{Atom, GeneratedScfOptions, GxtbCalculator, Molecule, ParameterStore};

fn components(tensor: &[[[[f64; 3]; 3]; 3]; 3]) -> &[f64] {
    tensor.as_flattened().as_flattened().as_flattened()
}

#[test]
fn biased_static_and_dc_kerr_gamma_match_all_field_derivatives() {
    let calculator = GxtbCalculator::new(ParameterStore::from_path("data/parameters").unwrap());
    let molecule = Molecule::new(
        vec![
            Atom {
                atomic_number: 8,
                position: [0.03, 0.05, 0.10],
            },
            Atom {
                atomic_number: 1,
                position: [1.45, 1.10, -0.20],
            },
            Atom {
                atomic_number: 1,
                position: [-1.52, 1.04, 0.17],
            },
        ],
        0,
    )
    .unwrap();
    let mut options = GeneratedScfOptions::default();
    options.scf.energy_tolerance = 1e-12;
    options.scf.density_tolerance = 1e-10;
    options.scf.residual_tolerance = 1e-10;
    let field = [0.012, -0.009, 0.007];
    options.electric_field = Some(field);
    let mut alpb = options.clone();
    alpb.solvation = Some(
        gxtb_rs::solvation::SolvationRequest::from_solvent_name("data/parameters", "water")
            .unwrap(),
    );
    let mut cpcm = options.clone();
    cpcm.solvation = Some(
        gxtb_rs::solvation::SolvationRequest::cpcm_from_solvent_name("data/parameters", "water")
            .unwrap(),
    );
    let mut shifted = options.clone();
    let mut shifts = gxtb_rs::nn::NnParameterShifts::zeros(molecule.len(), 4);
    shifts.set("hubbard_derivs", vec![0.5, -0.25, 0.1]).unwrap();
    shifts.set("hubbard", vec![0.5, -0.3, 0.4]).unwrap();
    shifted.nn_shifts = Some(std::sync::Arc::new(shifts));
    let mut gas_tensors = Vec::new();
    for (label, options) in [
        ("gas", options),
        ("ALPB", alpb),
        ("CPCM", cpcm),
        ("NN", shifted),
    ] {
        for (process, omega) in [0.0, 0.06].into_iter().enumerate() {
            let frequencies = GammaFrequencies::dc_kerr(omega);
            let gamma = dynamic_second_hyperpolarizability(
                &calculator,
                &molecule,
                &options,
                &frequencies,
                &Default::default(),
            )
            .unwrap();
            assert!(gamma.converged);
            if label == "gas" {
                gas_tensors.push(gamma.tensor);
            } else {
                let difference = components(&gamma.tensor)
                    .iter()
                    .zip(components(&gas_tensors[process]))
                    .map(|(solvated, gas)| (solvated - gas).abs())
                    .fold(0.0_f64, f64::max);
                assert!(
                    difference > 1e-5,
                    "{label} made no physical change: {difference}"
                );
                println!("{label}, omega {omega}, max change from gas {difference:.9e}");
            }
            let scale = gamma.max_abs();
            assert!(
                scale > 1.,
                "a complete zero tensor cannot test field response"
            );
            let mut errors = [0f64; 3];
            let mut richardson_error = 0f64;
            let mut residuals = 0f64;
            for axis in 0..3 {
                let derivative = |h: f64| {
                    let mut shifted = options.clone();
                    let mut field = field;
                    field[axis] += h;
                    shifted.electric_field = Some(field);
                    let beta = dynamic_first_hyperpolarizability(
                        &calculator,
                        &molecule,
                        &shifted,
                        &BetaFrequencies::sum_frequency(omega, 0.0),
                        &Default::default(),
                    )
                    .unwrap();
                    assert!(beta.converged);
                    (beta.tensor, beta.max_cg_residual)
                };
                let stencil = [1e-3, 5e-4, 2.5e-4].map(|h| {
                    let (plus, rp) = derivative(h);
                    let (minus, rm) = derivative(-h);
                    residuals = residuals.max(rp).max(rm);
                    std::array::from_fn::<_, 3, _>(|i| {
                        std::array::from_fn::<_, 3, _>(|j| {
                            std::array::from_fn::<_, 3, _>(|k| {
                                (plus[i][j][k] - minus[i][j][k]) / (2. * h)
                            })
                        })
                    })
                });
                for i in 0..3 {
                    for j in 0..3 {
                        for k in 0..3 {
                            let value = gamma.tensor[i][j][k][axis];
                            for s in 0..3 {
                                errors[s] = errors[s].max((stencil[s][i][j][k] - value).abs());
                            }
                            let extrapolated =
                                (4. * stencil[2][i][j][k] - stencil[1][i][j][k]) / 3.;
                            richardson_error = richardson_error.max((extrapolated - value).abs());
                            assert!(
                                (extrapolated - value).abs() < 1e-7 * scale,
                                "omega {omega} [{i},{j},{k},{axis}], analytic {value}, differentiated {extrapolated}"
                            );
                        }
                    }
                }
            }
            println!(
                "biased {label} water at omega {omega} Eh, scale {scale:.8e}, 81 component errors {errors:?}, Richardson {richardson_error:.5e}, max beta residual {residuals:.5e}, gamma residual {:.5e}",
                gamma.max_cg_residual
            );
            assert!(
                errors[1] < errors[0] / 3.5 && errors[2] < errors[1] / 3.5,
                "{errors:?}"
            );
        }
    }
}
