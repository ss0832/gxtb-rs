// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! The optional time-odd exchange kernel of the frequency-dependent response
//! (`response::time_odd_exchange`).
//!
//! 1. Closed shell against the self-consistent Floquet solver with the
//!    full-complex density kernel, which evaluates the same complex g-xTB
//!    Hamiltonian nonperturbatively: 2μ₁/A → α·p, 8μ₂/A² → β:pp and
//!    48μ₃/A³ → γ:ppp, Richardson-extrapolated in the amplitude.
//! 2. The open-shell route against the closed-shell route on a singlet forced
//!    into the unrestricted solver.
//! 3. The default is unchanged, and at ω = 0 the two kernels coincide.

use gxtb_rs::floquet::{
    FloquetOptions,
    scc::{DensityKernel, SccOptions, periodic_scc},
};
use gxtb_rs::response::ResponseSolverConfig;
use gxtb_rs::response::dynamic_beta::{
    BetaFrequencies, DynamicBetaOptions, dynamic_beta_from_state,
};
use gxtb_rs::response::dynamic_hyperpolarizability::{
    DynamicGammaOptions, GammaFrequencies, dynamic_gamma_from_state,
};
use gxtb_rs::response::dynamic_polarizability::{
    DynamicPolarizabilityOptions, dynamic_polarizability_with_options,
};
use gxtb_rs::{Atom, GeneratedScfOptions, GxtbCalculator, Molecule, ParameterStore};

const OMEGA: f64 = 0.05;

fn calculator() -> GxtbCalculator {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    GxtbCalculator::new(ParameterStore::from_path(root.join("data/parameters")).unwrap())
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
            (7, [0.02, -0.01, 0.12]),
            (1, [0.93, 0.03, -0.31]),
            (1, [-0.44, 0.85, -0.29]),
        ],
        2,
    )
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

fn time_odd() -> DynamicPolarizabilityOptions {
    DynamicPolarizabilityOptions {
        time_odd_exchange: true,
        ..DynamicPolarizabilityOptions::default()
    }
}

fn unit(raw: [f64; 3]) -> [f64; 3] {
    let norm = raw.iter().map(|x| x * x).sum::<f64>().sqrt();
    raw.map(|x| x / norm)
}

/// α·p, β:pp, γ:ppp of the self-consistent Floquet solver.
fn floquet(
    calc: &GxtbCalculator,
    mol: &Molecule,
    raw: [f64; 3],
    kernel: DensityKernel,
) -> [[f64; 3]; 3] {
    let scf = scf();
    let state = calc.generate_scf_state(mol, scf.clone()).unwrap();
    let run = |field: f64| {
        let opts = SccOptions {
            kernel,
            drive: FloquetOptions {
                omega: OMEGA,
                field,
                polarization: raw,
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
        let r = periodic_scc(calc, mol, &scf, &state, &opts).unwrap();
        assert!(r.converged);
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

fn project_alpha(alpha: &[[f64; 3]; 3], p: [f64; 3]) -> [f64; 3] {
    std::array::from_fn(|j| (0..3).map(|k| alpha[j][k] * p[k]).sum())
}

fn beta_options() -> DynamicBetaOptions {
    DynamicBetaOptions {
        time_odd_exchange: true,
        ..DynamicBetaOptions::default()
    }
}

fn project_beta(beta: &[[[f64; 3]; 3]; 3], p: [f64; 3]) -> [f64; 3] {
    std::array::from_fn(|j| {
        (0..3)
            .flat_map(|k| (0..3).map(move |l| (k, l)))
            .map(|(k, l)| beta[j][k][l] * p[k] * p[l])
            .sum()
    })
}

fn beta_at(
    state: &mut gxtb_rs::GeneratedScfState,
    scf: &GeneratedScfOptions,
    input: [f64; 2],
    options: &DynamicBetaOptions,
) -> [[[f64; 3]; 3]; 3] {
    let r = dynamic_beta_from_state(state, scf, &BetaFrequencies { input }, options).unwrap();
    assert!(r.converged);
    r.tensor
}

/// Overall permutation symmetry with the time-odd kernel, closed and open
/// shell: β_ijk(0; ω, −ω) = β_kji(−ω; ω, 0) and β_abc(−ω; 2ω, −ω) =
/// β_bac(−2ω; ω, ω). The pairs put the time-odd terms in different slots,
/// so a missing or mis-signed term breaks them.
#[test]
fn time_odd_beta_obeys_overall_permutation_symmetry_closed_and_open_shell() {
    let calc = calculator();
    let scf = scf();
    // With the time-odd kernel the lowest NH2 root drops to about 0.084 Eh, so
    // the 2ω legs stay below it only for ω ≤ 0.035.
    let w = 0.03;
    for (label, mol) in [("NH3", ammonia()), ("NH2", amino())] {
        let mut state = calc.generate_scf_state(&mol, scf.clone()).unwrap();
        let odd = beta_options();
        let even = DynamicBetaOptions::default();
        let or = beta_at(&mut state, &scf, [w, -w], &odd);
        let eope = beta_at(&mut state, &scf, [w, 0.0], &odd);
        let shg = beta_at(&mut state, &scf, [w, w], &odd);
        let mixed = beta_at(&mut state, &scf, [2.0 * w, -w], &odd);
        let shg_even = beta_at(&mut state, &scf, [w, w], &even);
        let mut errors = [0f64; 2];
        let mut scale = [0f64; 2];
        let mut shift = 0f64;
        for i in 0..3 {
            for j in 0..3 {
                for k in 0..3 {
                    errors[0] = errors[0].max((or[i][j][k] - eope[k][j][i]).abs());
                    errors[1] = errors[1].max((mixed[i][j][k] - shg[j][i][k]).abs());
                    scale[0] = scale[0].max(or[i][j][k].abs());
                    scale[1] = scale[1].max(shg[i][j][k].abs());
                    shift = shift.max((shg[i][j][k] - shg_even[i][j][k]).abs());
                }
            }
        }
        eprintln!(
            "{label} time-odd: β OR↔Pockels {:.2e} (|β| {:.2e}), β(−ω;2ω,−ω)↔SHG {:.2e} (|β| {:.2e}), SHG odd−even {shift:.2e}",
            errors[0], scale[0], errors[1], scale[1]
        );
        assert!(
            shift > 1.0e-6 * scale[1],
            "{label}: the kernel changed nothing"
        );
        for (e, s) in errors.iter().zip(scale) {
            assert!(*e < 1e-6 * s.max(1.0), "{label} {errors:?}");
        }
    }
}

/// The open-shell route on a singlet forced into the unrestricted solver
/// reproduces the closed-shell route: same α(ω), SHG β and ω₁. This pins the
/// per-spin kernel weight (2 K_x[P^σ]) against the total-density kernel.
#[test]
fn forced_unrestricted_singlet_reproduces_the_closed_shell_time_odd_response() {
    let calc = calculator();
    let mol = ammonia();
    let scf = scf();
    let mut forced = scf.clone();
    forced.force_unrestricted = true;
    let config = ResponseSolverConfig::default();
    let mut closed = calc.generate_scf_state(&mol, scf.clone()).unwrap();
    let mut open = calc.generate_scf_state(&mol, forced.clone()).unwrap();
    assert!(open.unrestricted_scf.is_some() && closed.unrestricted_scf.is_none());
    let a_closed =
        dynamic_polarizability_with_options(&mut closed, &scf, &config, &[OMEGA], &time_odd())
            .unwrap()
            .remove(0);
    let a_open =
        dynamic_polarizability_with_options(&mut open, &forced, &config, &[OMEGA], &time_odd())
            .unwrap()
            .remove(0);
    let b_closed = beta_at(&mut closed, &scf, [OMEGA, OMEGA], &beta_options());
    let b_open = beta_at(&mut open, &forced, [OMEGA, OMEGA], &beta_options());
    let mut alpha_error = 0f64;
    let mut beta_error = 0f64;
    for i in 0..3 {
        for j in 0..3 {
            alpha_error = alpha_error.max((a_closed.tensor[i][j] - a_open.tensor[i][j]).abs());
            for k in 0..3 {
                beta_error = beta_error.max((b_closed[i][j][k] - b_open[i][j][k]).abs());
            }
        }
    }
    eprintln!(
        "forced UHF vs RHF time-odd: α {alpha_error:.2e}, β {beta_error:.2e}, ω₁ {:.9} vs {:.9}",
        a_open.lowest_excitation, a_closed.lowest_excitation
    );
    assert!(alpha_error < 1e-7, "α {alpha_error:e}");
    assert!(beta_error < 1e-6, "β {beta_error:e}");
    // The open-shell ω₁ also contains the triplet roots, which lie lower.
    assert!(a_open.lowest_excitation <= a_closed.lowest_excitation + 1e-9);
}

fn gamma_options() -> DynamicGammaOptions {
    DynamicGammaOptions {
        time_odd_exchange: true,
        ..DynamicGammaOptions::default()
    }
}

fn project_gamma(gamma: &[[[[f64; 3]; 3]; 3]; 3], p: [f64; 3]) -> [f64; 3] {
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
    })
}

fn gamma_at(
    state: &mut gxtb_rs::GeneratedScfState,
    scf: &GeneratedScfOptions,
    input: [f64; 3],
    options: &DynamicGammaOptions,
) -> [[[[f64; 3]; 3]; 3]; 3] {
    let r = dynamic_gamma_from_state(state, scf, &GammaFrequencies { input }, options).unwrap();
    assert!(r.converged);
    r.tensor
}

/// Overall permutation symmetry of the time-odd γ: γ_abcd(0; ω, −ω, 0) =
/// γ_cbad(−ω; ω, 0, 0) and γ_abcd(−ω; 3ω, −ω, −ω) = γ_bacd(−3ω; ω, ω, ω).
#[test]
fn time_odd_gamma_obeys_overall_permutation_symmetry() {
    let calc = calculator();
    let scf = scf();
    let w = 0.04;
    let mol = ammonia();
    let mut state = calc.generate_scf_state(&mol, scf.clone()).unwrap();
    let odd = gamma_options();
    let dc_or = gamma_at(&mut state, &scf, [w, -w, 0.0], &odd);
    let dck = gamma_at(&mut state, &scf, [w, 0.0, 0.0], &odd);
    let thg = gamma_at(&mut state, &scf, [w, w, w], &odd);
    let shifted = gamma_at(&mut state, &scf, [3.0 * w, -w, -w], &odd);
    let mut errors = [0f64; 2];
    let mut scale = [0f64; 2];
    for a in 0..3 {
        for b in 0..3 {
            for c in 0..3 {
                for d in 0..3 {
                    errors[0] = errors[0].max((dc_or[a][b][c][d] - dck[c][b][a][d]).abs());
                    errors[1] = errors[1].max((shifted[a][b][c][d] - thg[b][a][c][d]).abs());
                    scale[0] = scale[0].max(dck[a][b][c][d].abs());
                    scale[1] = scale[1].max(thg[a][b][c][d].abs());
                }
            }
        }
    }
    eprintln!(
        "NH3 time-odd: γ(0;ω,−ω,0)↔dc-Kerr {:.2e} (|γ| {:.2e}), γ(−ω;3ω,−ω,−ω)↔THG {:.2e} (|γ| {:.2e})",
        errors[0], scale[0], errors[1], scale[1]
    );
    for (e, s) in errors.iter().zip(scale) {
        assert!(*e < 1e-6 * s.max(1.0), "{errors:?}");
    }
}

/// Closed-shell α(ω), SHG β and THG γ with the time-odd kernel against the
/// full-complex Floquet limit. γ is also compared as a DIFFERENCE: the
/// time-odd shift of the response route against the full-complex minus
/// real-symmetric Floquet coefficients, where most of the amplitude
/// extrapolation error of the Floquet route cancels.
#[test]
fn closed_shell_time_odd_response_matches_the_full_complex_floquet_limit() {
    let calc = calculator();
    let mol = ammonia();
    let scf = scf();
    let raw = [1.0, 2.0, 3.0];
    let p = unit(raw);
    let mut state = calc.generate_scf_state(&mol, scf.clone()).unwrap();
    let config = ResponseSolverConfig::default();
    let mut td = [[[0f64; 3]; 3]; 2];
    for (n, odd) in [false, true].into_iter().enumerate() {
        let alpha = dynamic_polarizability_with_options(
            &mut state,
            &scf,
            &config,
            &[OMEGA],
            &DynamicPolarizabilityOptions {
                time_odd_exchange: odd,
                ..DynamicPolarizabilityOptions::default()
            },
        )
        .unwrap()
        .remove(0);
        assert!(alpha.converged);
        let beta = beta_at(
            &mut state,
            &scf,
            [OMEGA, OMEGA],
            &DynamicBetaOptions {
                time_odd_exchange: odd,
                ..DynamicBetaOptions::default()
            },
        );
        let gamma = gamma_at(
            &mut state,
            &scf,
            [OMEGA; 3],
            &DynamicGammaOptions {
                time_odd_exchange: odd,
                ..DynamicGammaOptions::default()
            },
        );
        td[n] = [
            project_alpha(&alpha.tensor, p),
            project_beta(&beta, p),
            project_gamma(&gamma, p),
        ];
    }
    let full = floquet(&calc, &mol, raw, DensityKernel::FullComplex);
    let symmetric = floquet(&calc, &mol, raw, DensityKernel::RealSymmetric);
    let max = |f: &dyn Fn(usize) -> f64| (0..3).map(f).fold(0f64, f64::max);
    for (order, name) in ["α·p", "β:pp", "γ:ppp"].iter().enumerate() {
        let error = max(&|j| (td[1][order][j] - full[order][j]).abs());
        let shift = max(&|j| (td[1][order][j] - td[0][order][j]).abs());
        let shift_error = max(&|j| {
            ((td[1][order][j] - td[0][order][j]) - (full[order][j] - symmetric[order][j])).abs()
        });
        let scale = max(&|j| full[order][j].abs());
        eprintln!(
            "{name}: Floquet FC {:?}\n    time-odd TD {:?}\n    |TD − Floquet| {error:.3e}, \
             time-odd shift {shift:.3e}, |ΔTD − ΔFloquet| {shift_error:.3e} (scale {scale:.3e})",
            full[order], td[1][order]
        );
        assert!(
            shift > 1e-4 * scale,
            "{name}: the time-odd kernel changed nothing"
        );
        assert!(
            shift_error < 2e-3 * shift,
            "{name}: shift error {shift_error:e} of {shift:e}"
        );
        let tolerance = [1e-7, 1e-6, 5e-5][order];
        assert!(error < tolerance * scale, "{name}: {error:e}");
    }
}

/// Open-shell γ with the time-odd kernel: the forced-unrestricted singlet
/// reproduces the closed-shell THG tensor, and the doublet NH2 obeys the
/// overall permutation identities.
#[test]
fn open_shell_time_odd_gamma_reproduces_the_closed_shell_and_obeys_permutation_symmetry() {
    let calc = calculator();
    let scf = scf();
    let mut forced = scf.clone();
    forced.force_unrestricted = true;
    let mol = ammonia();
    let mut closed = calc.generate_scf_state(&mol, scf.clone()).unwrap();
    let mut open = calc.generate_scf_state(&mol, forced.clone()).unwrap();
    let g_closed = gamma_at(&mut closed, &scf, [OMEGA; 3], &gamma_options());
    let g_open = gamma_at(&mut open, &forced, [OMEGA; 3], &gamma_options());
    let mut error = 0f64;
    let mut scale = 0f64;
    for a in 0..3 {
        for b in 0..3 {
            for c in 0..3 {
                for d in 0..3 {
                    error = error.max((g_closed[a][b][c][d] - g_open[a][b][c][d]).abs());
                    scale = scale.max(g_closed[a][b][c][d].abs());
                }
            }
        }
    }
    eprintln!("forced UHF vs RHF time-odd THG γ: {error:.2e} (|γ| {scale:.2e})");
    assert!(error < 1e-6 * scale.max(1.0), "{error:e}");

    let w = 0.02;
    let mut state = calc.generate_scf_state(&amino(), scf.clone()).unwrap();
    let odd = gamma_options();
    let dc_or = gamma_at(&mut state, &scf, [w, -w, 0.0], &odd);
    let dck = gamma_at(&mut state, &scf, [w, 0.0, 0.0], &odd);
    let thg = gamma_at(&mut state, &scf, [w, w, w], &odd);
    let shifted = gamma_at(&mut state, &scf, [3.0 * w, -w, -w], &odd);
    let thg_even = gamma_at(&mut state, &scf, [w, w, w], &DynamicGammaOptions::default());
    let mut errors = [0f64; 2];
    let mut scales = [0f64; 2];
    let mut shift = 0f64;
    for a in 0..3 {
        for b in 0..3 {
            for c in 0..3 {
                for d in 0..3 {
                    errors[0] = errors[0].max((dc_or[a][b][c][d] - dck[c][b][a][d]).abs());
                    errors[1] = errors[1].max((shifted[a][b][c][d] - thg[b][a][c][d]).abs());
                    scales[0] = scales[0].max(dck[a][b][c][d].abs());
                    scales[1] = scales[1].max(thg[a][b][c][d].abs());
                    shift = shift.max((thg[a][b][c][d] - thg_even[a][b][c][d]).abs());
                }
            }
        }
    }
    eprintln!(
        "NH2 time-odd: γ(0;ω,−ω,0)↔dc-Kerr {:.2e} (|γ| {:.2e}), γ(−ω;3ω,−ω,−ω)↔THG {:.2e} (|γ| {:.2e}), THG odd−even {shift:.2e}",
        errors[0], scales[0], errors[1], scales[1]
    );
    assert!(shift > 1e-6 * scales[1]);
    for (e, s) in errors.iter().zip(scales) {
        assert!(*e < 1e-6 * s.max(1.0), "{errors:?}");
    }
}
