// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Cross-route checks of the frequency-dependent g-xTB response.
//!
//! 1. Overall permutation symmetry. Without damping, the response tensors are
//!    real and invariant under any permutation of their (index, frequency)
//!    slots, and under reversing every frequency. Each identity below pairs
//!    two frequency arguments that the 2n+1 (β) or 2n+2 (γ) assembly builds
//!    from different response vectors:
//!    β_ijk(0; ω, −ω) = β_kji(−ω; ω, 0);
//!    β_abc(−ω; 2ω, −ω) = β_bac(−2ω; ω, ω);
//!    γ_abcd(0; ω, −ω, 0) = γ_cbad(−ω; ω, 0, 0);
//!    γ_abcd(−ω; 3ω, −ω, −ω) = γ_bacd(−3ω; ω, ω, ω).
//!    Closed-shell ammonia and the open-shell amino radical are tested.
//! 2. Density kernel. The perturbative response uses the real-symmetric
//!    extension E(Sym P). The full-complex extension adds a time-odd exchange
//!    kernel that acts only on the imaginary (antisymmetric) density response,
//!    which a static field does not create. In the paired form
//!    α(ω) = 2 Vᵀ[(A+B) − ω²(A−B)⁻¹]⁻¹V the time-odd kernel enters only
//!    through (A−B), so the two kernels must agree at ω = 0 and differ by
//!    O(ω²). The self-consistent Floquet solver evaluates both kernels.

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

fn calculator() -> GxtbCalculator {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    GxtbCalculator::new(ParameterStore::from_path(root.join("data/parameters")).unwrap())
}

fn options() -> GeneratedScfOptions {
    let mut scf = GeneratedScfOptions::default();
    scf.scf.electronic_kt = Some(0.);
    scf.scf.energy_tolerance = 1e-12;
    scf.scf.residual_tolerance = 1e-10;
    scf.scf.density_tolerance = 1e-10;
    scf.include_derivative_buffers = true;
    scf
}

fn molecule(atoms: &[(u8, [f64; 3])], multiplicity: u8) -> Molecule {
    let a = 1.0 / 0.529_177_210_903;
    Molecule::with_charge_and_multiplicity(
        atoms
            .iter()
            .map(|&(z, p)| Atom {
                atomic_number: z,
                position: p.map(|x| x * a),
            })
            .collect(),
        0,
        multiplicity,
    )
    .unwrap()
}

fn ammonia() -> Molecule {
    molecule(
        &[
            (7, [0.01, -0.02, 0.11]),
            (1, [0.95, 0.02, -0.26]),
            (1, [-0.46, 0.82, -0.28]),
            (1, [-0.48, -0.80, -0.27]),
        ],
        1,
    )
}

fn amino() -> Molecule {
    molecule(
        &[
            (7, [0.0, 0.0, 0.14]),
            (1, [0.0, 0.81, -0.43]),
            (1, [0.05, -0.79, -0.41]),
        ],
        2,
    )
}

fn beta(
    state: &mut gxtb_rs::GeneratedScfState,
    scf: &GeneratedScfOptions,
    input: [f64; 2],
) -> [[[f64; 3]; 3]; 3] {
    let r = dynamic_beta_from_state(
        state,
        scf,
        &BetaFrequencies { input },
        &DynamicBetaOptions::default(),
    )
    .unwrap();
    assert!(r.converged);
    r.tensor
}

fn gamma(
    state: &mut gxtb_rs::GeneratedScfState,
    scf: &GeneratedScfOptions,
    input: [f64; 3],
) -> [[[[f64; 3]; 3]; 3]; 3] {
    let r = dynamic_gamma_from_state(
        state,
        scf,
        &GammaFrequencies { input },
        &DynamicGammaOptions::default(),
    )
    .unwrap();
    assert!(r.converged);
    r.tensor
}

#[test]
fn hyperpolarizabilities_obey_overall_permutation_symmetry_closed_and_open_shell() {
    let calc = calculator();
    let scf = options();
    let w = 0.04;
    for (label, mol) in [("NH3", ammonia()), ("NH2", amino())] {
        let mut state = calc.generate_scf_state(&mol, scf.clone()).unwrap();
        assert_eq!(state.unrestricted_scf.is_some(), label == "NH2");
        let or = beta(&mut state, &scf, [w, -w]);
        let eope = beta(&mut state, &scf, [w, 0.0]);
        let shg = beta(&mut state, &scf, [w, w]);
        let mixed = beta(&mut state, &scf, [2.0 * w, -w]);
        let mut errors = [0f64; 4];
        let mut scale = [0f64; 4];
        for i in 0..3 {
            for j in 0..3 {
                for k in 0..3 {
                    errors[0] = errors[0].max((or[i][j][k] - eope[k][j][i]).abs());
                    errors[1] = errors[1].max((mixed[i][j][k] - shg[j][i][k]).abs());
                    scale[0] = scale[0].max(or[i][j][k].abs());
                    scale[1] = scale[1].max(shg[i][j][k].abs());
                }
            }
        }
        let dc_or = gamma(&mut state, &scf, [w, -w, 0.0]);
        let dck = gamma(&mut state, &scf, [w, 0.0, 0.0]);
        let thg = gamma(&mut state, &scf, [w, w, w]);
        let shifted = gamma(&mut state, &scf, [3.0 * w, -w, -w]);
        for a in 0..3 {
            for b in 0..3 {
                for c in 0..3 {
                    for d in 0..3 {
                        errors[2] = errors[2].max((dc_or[a][b][c][d] - dck[c][b][a][d]).abs());
                        errors[3] =
                            errors[3].max((shifted[a][b][c][d] - thg[b][a][c][d]).abs());
                        scale[2] = scale[2].max(dck[a][b][c][d].abs());
                        scale[3] = scale[3].max(thg[a][b][c][d].abs());
                    }
                }
            }
        }
        eprintln!(
            "{label}: β OR↔Pockels {:.2e} (|β| {:.2e}), β(−ω;2ω,−ω)↔SHG {:.2e} (|β| {:.2e}), γ(0;ω,−ω,0)↔dc-Kerr {:.2e} (|γ| {:.2e}), γ(−ω;3ω,−ω,−ω)↔THG {:.2e} (|γ| {:.2e})",
            errors[0], scale[0], errors[1], scale[1], errors[2], scale[2], errors[3], scale[3]
        );
        for (e, s) in errors.iter().zip(scale) {
            assert!(*e < 1e-6 * s.max(1.0), "{label} {errors:?}");
        }
    }
}

#[test]
fn time_odd_exchange_enters_the_polarizability_at_order_omega_squared() {
    let calc = calculator();
    let scf = options();
    let mol = ammonia();
    let p = [1.0, 2.0, 3.0];
    let norm = 14f64.sqrt();
    let alpha_p = |kernel: DensityKernel, omega: f64| -> [f64; 3] {
        let state = calc.generate_scf_state(&mol, scf.clone()).unwrap();
        let run = |field: f64| {
            let opts = SccOptions {
                kernel,
                drive: FloquetOptions {
                    omega,
                    field,
                    polarization: p,
                    cutoff: 4,
                    harmonic_order: 1,
                    phase: 0.,
                    ramp_steps: 8,
                },
                samples: 25,
                max_iterations: 600,
                tolerance: 1e-12,
                mixing: 0.25,
                rt_steps: 0,
            };
            let r = periodic_scc(&calc, &mol, &scf, &state, &opts).unwrap();
            assert!(r.converged);
            r.harmonics_real[1].map(|x| 2.0 * x / field)
        };
        let (coarse, fine) = (run(0.004), run(0.002));
        std::array::from_fn(|j| (4.0 * fine[j] - coarse[j]) / 3.0)
    };
    let mut state = calc.generate_scf_state(&mol, scf.clone()).unwrap();
    let mut differences = Vec::new();
    for omega in [0.05, 0.025] {
        let td = dynamic_polarizability(&mut state, &scf, &ResponseSolverConfig::default(), &[omega])
            .unwrap()
            .remove(0)
            .tensor;
        let reference: [f64; 3] =
            std::array::from_fn(|j| (0..3).map(|k| td[j][k] * p[k] / norm).sum());
        let symmetric = alpha_p(DensityKernel::RealSymmetric, omega);
        let complex = alpha_p(DensityKernel::FullComplex, omega);
        let sym_error = (0..3)
            .map(|j| (symmetric[j] - reference[j]).abs())
            .fold(0f64, f64::max);
        let odd: [f64; 3] = std::array::from_fn(|j| complex[j] - reference[j]);
        eprintln!(
            "ω={omega}: real-symmetric − TD {sym_error:.2e}; full-complex − TD {odd:?}"
        );
        assert!(sym_error < 1e-7);
        differences.push(odd);
    }
    // Halving ω divides the time-odd contribution by four up to O(ω⁴).
    for j in 0..3 {
        let ratio = differences[0][j] / differences[1][j];
        eprintln!("component {j}: Δ(0.05)/Δ(0.025) = {ratio:.4}");
        assert!((ratio - 4.0).abs() < 0.2, "component {j} ratio {ratio}");
    }
}
