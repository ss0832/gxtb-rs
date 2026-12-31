// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Self-consistent Floquet weak-field coefficients of a distorted ammonia molecule against the
//! separate frequency-domain g-xTB response implementations (TD α(ω),
//! SHG β(−2ω; ω, ω) and THG γ(−3ω; ω, ω, ω)).
//!
//! The real-symmetric density kernel is the time-dependent extension used by
//! the perturbative implementation, so its Floquet coefficients must agree
//! with them. The full-complex kernel adds the time-odd exchange response and
//! is reported beside them. Only projections on the drive polarization are
//! compared: 2μ₁/A → α·p, 8μ₂/A² → β:pp and 48μ₃/A³ → γ:ppp at phase zero.

use gxtb_rs::floquet::{
    FloquetOptions,
    scc::{DensityKernel, SccOptions, periodic_scc},
};
use gxtb_rs::response::dynamic_beta::{
    BetaFrequencies, DynamicBetaOptions, dynamic_beta_from_state,
};
use gxtb_rs::response::dynamic_hyperpolarizability::{
    DynamicGammaOptions, GammaFrequencies, dynamic_gamma_from_state,
};
use gxtb_rs::response::{ResponseSolverConfig, dynamic_polarizability::dynamic_polarizability};
use gxtb_rs::{Atom, GeneratedScfOptions, GxtbCalculator, Molecule, ParameterStore};

const OMEGA: f64 = 0.05;

fn ammonia() -> Molecule {
    let a = 1.0 / 0.529_177_210_903;
    let atoms = [
        (7, [0.01, -0.02, 0.11]),
        (1, [0.95, 0.02, -0.26]),
        (1, [-0.46, 0.82, -0.28]),
        (1, [-0.48, -0.80, -0.27]),
    ];
    Molecule::new(
        atoms
            .iter()
            .map(|&(z, p)| Atom {
                atomic_number: z,
                position: p.map(|x| x * a),
            })
            .collect(),
        0,
    )
    .unwrap()
}

fn scf() -> GeneratedScfOptions {
    let mut scf = GeneratedScfOptions::default();
    scf.scf.electronic_kt = Some(0.);
    scf.scf.energy_tolerance = 1e-12;
    scf.scf.residual_tolerance = 1e-10;
    scf.scf.density_tolerance = 1e-10;
    scf.include_derivative_buffers = true;
    scf
}

/// Projected α·p, β:pp and γ:ppp from two amplitudes (A, A/2) by Richardson
/// extrapolation of the A² error of each normalized harmonic.
fn floquet_coefficients(
    calc: &GxtbCalculator,
    mol: &Molecule,
    scf: &GeneratedScfOptions,
    kernel: DensityKernel,
    p: [f64; 3],
) -> [[f64; 3]; 3] {
    let state = calc.generate_scf_state(mol, scf.clone()).unwrap();
    let run = |field: f64| {
        let opts = SccOptions {
            kernel,
            drive: FloquetOptions {
                omega: OMEGA,
                field,
                polarization: p,
                cutoff: 4,
                harmonic_order: 3,
                phase: 0.,
                ramp_steps: 8,
            },
            samples: 25,
            max_iterations: 600,
            tolerance: 1e-12,
            mixing: 0.25,
            rt_steps: 0,
        };
        let r = periodic_scc(calc, mol, scf, &state, &opts).unwrap();
        assert!(
            r.converged,
            "SCC Floquet at field {field}: Fock change {:e}, residual {:e}, charge {:e}",
            r.max_fock_change,
            r.equation_residual,
            r.max_charge_error
        );
        let h = &r.harmonics_real;
        [
            h[1].map(|x| 2.0 * x / field),
            h[2].map(|x| 8.0 * x / field.powi(2)),
            h[3].map(|x| 48.0 * x / field.powi(3)),
        ]
    };
    let coarse = run(0.008);
    let fine = run(0.004);
    std::array::from_fn(|order| {
        std::array::from_fn(|j| (4.0 * fine[order][j] - coarse[order][j]) / 3.0)
    })
}

#[test]
fn ammonia_floquet_weak_field_limits_match_the_frequency_domain_response() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    let calc =
        GxtbCalculator::new(ParameterStore::from_path(root.join("data/parameters")).unwrap());
    let mol = ammonia();
    let scf = scf();
    let mut state = calc.generate_scf_state(&mol, scf.clone()).unwrap();
    let alpha = dynamic_polarizability(&mut state, &scf, &ResponseSolverConfig::default(), &[OMEGA])
        .unwrap()
        .remove(0)
        .tensor;
    let beta = dynamic_beta_from_state(
        &mut state,
        &scf,
        &BetaFrequencies::second_harmonic(OMEGA),
        &DynamicBetaOptions::default(),
    )
    .unwrap()
    .tensor;
    let gamma = dynamic_gamma_from_state(
        &mut state,
        &scf,
        &GammaFrequencies::third_harmonic(OMEGA),
        &DynamicGammaOptions::default(),
    )
    .unwrap()
    .tensor;
    for raw in [[1.0, 2.0, 3.0], [-2.0, 1.0, 0.5]] {
        let norm = (raw.iter().map(|x: &f64| x * x).sum::<f64>()).sqrt();
        let p = raw.map(|x| x / norm);
        let reference: [[f64; 3]; 3] = [
            std::array::from_fn(|j| (0..3).map(|k| alpha[j][k] * p[k]).sum()),
            std::array::from_fn(|j| {
                (0..3)
                    .flat_map(|k| (0..3).map(move |l| (k, l)))
                    .map(|(k, l)| beta[j][k][l] * p[k] * p[l])
                    .sum()
            }),
            std::array::from_fn(|j| {
                let mut s = 0.0;
                for k in 0..3 {
                    for l in 0..3 {
                        for m in 0..3 {
                            s += gamma[j][k][l][m] * p[k] * p[l] * p[m];
                        }
                    }
                }
                s
            }),
        ];
        for kernel in [DensityKernel::RealSymmetric, DensityKernel::FullComplex] {
            let floquet = floquet_coefficients(&calc, &mol, &scf, kernel, raw);
            let mut errors = [0f64; 3];
            let mut scale = [0f64; 3];
            for order in 0..3 {
                for j in 0..3 {
                    errors[order] =
                        errors[order].max((floquet[order][j] - reference[order][j]).abs());
                    scale[order] = scale[order].max(reference[order][j].abs());
                }
                eprintln!(
                    "{kernel:?} p={raw:?} order {}: Floquet {:?} TD {:?}",
                    order + 1,
                    floquet[order],
                    reference[order]
                );
            }
            eprintln!(
                "{kernel:?} p={raw:?}: max |Floquet − TD| α {:.3e}, β {:.3e}, γ {:.3e} (max |TD| {:.3e}, {:.3e}, {:.3e})",
                errors[0], errors[1], errors[2], scale[0], scale[1], scale[2]
            );
            if kernel == DensityKernel::RealSymmetric {
                assert!(errors[0] < 1e-6 * scale[0].max(1.0), "α {errors:?}");
                assert!(errors[1] < 1e-5 * scale[1].max(1.0), "β {errors:?}");
                assert!(errors[2] < 2e-4 * scale[2].max(1.0), "γ {errors:?}");
            }
        }
    }
}
