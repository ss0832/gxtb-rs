// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.

use gxtb_rs::magnetic::{
    MagneticModel, ShieldingResult, finite_field_shielding_oracle, nmr_shieldings_with_config,
};
use gxtb_rs::molecule::{Atom, Molecule};
use gxtb_rs::parameters::ParameterStore;
use gxtb_rs::response::perturbation::Provenance;
use gxtb_rs::response::solver_config::ResponseSolverConfig;
use gxtb_rs::{GeneratedScfOptions, GxtbCalculator};

const MODEL: MagneticModel = MagneticModel::LondonPhasePlusTmag;

fn methyl_radical(translation: [f64; 3]) -> Molecule {
    let atoms = [
        (6, [0.02, -0.01, 0.06]),
        (1, [2.05, 0.11, -0.04]),
        (1, [-1.00, 1.76, 0.02]),
        (1, [-1.06, -1.73, -0.01]),
    ]
    .into_iter()
    .map(|(atomic_number, position)| Atom {
        atomic_number,
        position: std::array::from_fn(|axis| position[axis] + translation[axis]),
    })
    .collect();
    Molecule::with_charge_and_multiplicity(atoms, 0, 2).expect("doublet CH3")
}

fn relative_error(reference: &ShieldingResult, candidate: &ShieldingResult) -> f64 {
    assert_eq!(reference.atoms.len(), candidate.atoms.len());
    let mut worst = 0.0_f64;
    for (a, b) in reference.atoms.iter().zip(&candidate.atoms) {
        assert_eq!(a.atom_index, b.atom_index);
        assert_eq!(a.atomic_number, b.atomic_number);
        let scale = a
            .sigma_ppm
            .iter()
            .flatten()
            .copied()
            .map(f64::abs)
            .fold(0.0, f64::max);
        assert!(
            scale.is_finite() && scale > 1.0,
            "shielding scale {scale} ppm"
        );
        for (&x, &y) in a
            .sigma_ppm
            .iter()
            .flatten()
            .zip(b.sigma_ppm.iter().flatten())
        {
            assert!(
                x.is_finite() && y.is_finite(),
                "non-finite shielding component"
            );
            worst = worst.max((x - y).abs() / scale);
        }
    }
    worst
}

fn convergence_fit(steps: [f64; 4], errors: [f64; 4]) -> (f64, f64, f64) {
    let x = steps.map(f64::ln);
    let y = errors.map(|error| error.abs().ln());
    let average = |values: [f64; 4]| values.iter().sum::<f64>() / values.len() as f64;
    let mean_x = average(x);
    let mean_y = average(y);
    let x_variance = x.iter().map(|x| (x - mean_x).powi(2)).sum::<f64>();
    let y_variance = y.iter().map(|y| (y - mean_y).powi(2)).sum::<f64>();
    let covariance = x
        .iter()
        .zip(y)
        .map(|(x, y)| (x - mean_x) * (y - mean_y))
        .sum::<f64>();
    let order = covariance / x_variance;
    let log_prefactor = mean_y - order * mean_x;
    let residual = x
        .iter()
        .zip(y)
        .map(|(x, y)| (y - order * x - log_prefactor).powi(2))
        .sum::<f64>();
    (log_prefactor.exp(), order, 1.0 - residual / y_variance)
}

#[test]
fn orbital_shielding_of_methyl_radical_matches_complex_unrestricted_scf() {
    let calculator =
        GxtbCalculator::new(ParameterStore::from_path("data/parameters").expect("parameters"));
    let mut options = GeneratedScfOptions::default();
    options.scf.energy_tolerance = 1.0e-13;
    options.scf.density_tolerance = 1.0e-11;
    options.scf.residual_tolerance = 1.0e-11;
    let solver = ResponseSolverConfig {
        tolerance: 1.0e-12,
        ..Default::default()
    };
    let solve = |translation| {
        let state = calculator
            .generate_scf_state(&methyl_radical(translation), options.clone())
            .expect("methyl radical SCF");
        let (alpha, beta) = (
            state.electronic_state.alpha_electron_count,
            state.electronic_state.beta_electron_count,
        );
        assert_eq!((alpha, beta), (Some(4), Some(3)));
        let result = nmr_shieldings_with_config(&state, &options, MODEL, &solver)
            .expect("orbital shielding");
        assert!(result.converged, "{:?}", result.warnings);
        assert!(matches!(result.provenance, Provenance::Analytic));
        (state, result)
    };
    let (state, analytic) = solve([0.0; 3]);
    let (_, translated) = solve([0.37, -1.21, 0.83]);
    let translation_error = relative_error(&analytic, &translated);
    assert!(
        translation_error < 1.0e-8,
        "translation error {translation_error:e}"
    );

    let mut cross_motion = 0.0_f64;
    let mut paramagnetic = 0.0_f64;
    for (a, b) in analytic.atoms.iter().zip(&translated.atoms) {
        let a = a.breakdown.as_ref().expect("analytic breakdown");
        let b = b.breakdown.as_ref().expect("translated breakdown");
        for (&x, &y) in a
            .giao_cross_ppm
            .iter()
            .flatten()
            .zip(b.giao_cross_ppm.iter().flatten())
        {
            cross_motion = cross_motion.max((x - y).abs());
        }
        for &x in a.paramagnetic_ppm.iter().flatten() {
            paramagnetic = paramagnetic.max(x.abs());
        }
    }
    assert!(
        cross_motion > 0.1,
        "cross term changed by {cross_motion} ppm"
    );
    assert!(
        paramagnetic > 1.0,
        "paramagnetic term is {paramagnetic} ppm"
    );

    // At the trial widths 0.1 and 0.2 Gaussian a.u. several off-diagonal
    // errors changed sign and their fitted order was poorly resolved. Keep
    // 0.4 and 0.8 for Richardson extrapolation and extend the fit to 1.6 and 3.2.
    let steps = [0.4, 0.8, 1.6, 3.2];
    let oracle = steps.map(|step| {
        let result = finite_field_shielding_oracle(&state, &options, MODEL, step)
            .expect("independent complex UHF SCF");
        assert!(result.converged);
        assert!(matches!(result.provenance, Provenance::FiniteDifference { step: h } if h == step));
        result
    });
    let errors = oracle
        .each_ref()
        .map(|result| relative_error(&analytic, result));
    let mut richardson = oracle[0].clone();
    for (fine, coarse) in richardson.atoms.iter_mut().zip(&oracle[1].atoms) {
        for (fine, coarse) in fine
            .sigma_ppm
            .iter_mut()
            .flatten()
            .zip(coarse.sigma_ppm.iter().flatten())
        {
            *fine = (4.0 * *fine - *coarse) / 3.0;
        }
    }
    let extrapolated = relative_error(&analytic, &richardson);
    println!(
        "CH3 orbital shielding tensors (ppm): {:?}",
        analytic
            .atoms
            .iter()
            .map(|atom| atom.sigma_ppm)
            .collect::<Vec<_>>()
    );
    for (step, result) in steps.iter().zip(&oracle) {
        println!(
            "CH3 finite-field shielding tensors at h = {step} a.u. (ppm): {:?}",
            result
                .atoms
                .iter()
                .map(|atom| atom.sigma_ppm)
                .collect::<Vec<_>>()
        );
    }
    for (atom, reference) in analytic.atoms.iter().enumerate() {
        for (a, row) in reference.sigma_ppm.iter().enumerate() {
            for (b, &value) in row.iter().enumerate() {
                let errors = std::array::from_fn(|k| oracle[k].atoms[atom].sigma_ppm[a][b] - value);
                let (prefactor, order, r_squared) = convergence_fit(steps, errors);
                println!(
                    "CH3 shielding atom {atom}, axes ({a}, {b}): errors {errors:?} ppm, \
                     prefactor {prefactor:.6e}, order {order:.6}, R² {r_squared:.6}"
                );
                assert!((1.9..=2.4).contains(&order) && r_squared > 0.98);
            }
        }
    }
    println!(
        "steps {steps:?} a.u., max atom-scaled errors {errors:?}, Richardson {extrapolated:.3e}, \
         translation {translation_error:.3e}, GIAO cross movement {cross_motion:.6} ppm, \
         max paramagnetic contribution {paramagnetic:.6} ppm"
    );
    assert!((3.5..=4.5).contains(&(errors[3] / errors[2])), "{errors:?}");
    assert!(extrapolated < 1.0e-6, "Richardson error {extrapolated:e}");
}
