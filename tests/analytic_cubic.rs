// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Gates of the analytic cubic force constants (design §13 row "cubic FC",
//! `response::cubic_force`): (i) the full `3N × 3N` slice `Φ_{ab,c}` against a
//! Richardson-arbitrated central difference of the ANALYTIC Hessian along
//! `c` (design §1.6(d): ratio in [3.5, 4.5]); (ii) the permutation asymmetry
//! of the non-symmetric assembly and the translational sum rule, measured;
//! (iii) the mode-basis projection against the finite-difference route
//! `anharmonic::cubic_force_constants` it supersedes (kept as the cross
//! gate, design §15(a)).

use gxtb_rs::anharmonic::{AnharmonicOptions, cubic_force_constants, harmonic_reference};
use gxtb_rs::hessian::analytic_hessian;
use gxtb_rs::molecule::{Atom, Molecule};
use gxtb_rs::response::cubic_force::{
    AnalyticCubicOptions, analytic_cubic_force_constants, analytic_cubic_force_constants_along,
    analytic_cubic_force_constants_block,
};
use gxtb_rs::{GeneratedScfOptions, GxtbCalculator, ParameterStore};

fn calculator() -> GxtbCalculator {
    GxtbCalculator::new(ParameterStore::from_path("data/parameters").expect("parameters"))
}

/// Distorted water (bohr): no symmetry.
fn water() -> Molecule {
    Molecule::new(
        vec![
            Atom {
                atomic_number: 8,
                position: [0.031, -0.017, -0.121],
            },
            Atom {
                atomic_number: 1,
                position: [0.214, 1.711, 1.152],
            },
            Atom {
                atomic_number: 1,
                position: [-0.203, 1.902, -0.935],
            },
        ],
        0,
    )
    .expect("water")
}

fn options() -> GeneratedScfOptions {
    let mut options = GeneratedScfOptions::default();
    options.scf.energy_tolerance = 1.0e-12;
    options.scf.density_tolerance = 1.0e-10;
    options.scf.residual_tolerance = 1.0e-10;
    options.include_derivative_buffers = true;
    options
}

fn displaced(molecule: &Molecule, dof: usize, h: f64) -> Molecule {
    let mut atoms = molecule.atoms().to_vec();
    atoms[dof / 3].position[dof % 3] += h;
    Molecule::new(atoms, 0).expect("displaced molecule")
}

#[test]
fn analytic_cubic_force_constants_match_a_richardson_difference_of_the_analytic_hessian() {
    let calculator = calculator();
    let molecule = water();
    let options = options();
    let nat = molecule.len();
    let ndof = 3 * nat;
    let cubic = analytic_cubic_force_constants(
        &calculator,
        &molecule,
        &options,
        &AnalyticCubicOptions {
            permutation_samples: 6,
            ..AnalyticCubicOptions::default()
        },
    )
    .expect("analytic cubic force constants");
    assert!(cubic.converged, "{:?}", cubic.warnings);
    let scale = cubic.max_abs();
    eprintln!(
        "analytic cubic FC: {} triples, max |Φ| {scale:.6e}, permutation asymmetry {:.3e}, \
         translation residual {:.3e}",
        cubic.evaluations, cubic.permutation_asymmetry, cubic.translation_residual
    );
    assert!(scale > 1.0e-3, "vacuous cubic gate: scale {scale:.3e}");
    assert!(
        cubic.permutation_asymmetry <= 1.0e-9 * scale,
        "permutation asymmetry {:.3e} > 1e-9 × {scale:.3e}",
        cubic.permutation_asymmetry
    );
    assert!(
        cubic.translation_residual <= 1.0e-8 * scale,
        "translation residual {:.3e} > 1e-8 × {scale:.3e}",
        cubic.translation_residual
    );
    // (i) the Hessian difference along c = 4 (H1_y).
    let c = 4usize;
    let hessian_at = |h: f64| {
        analytic_hessian(&calculator, &displaced(&molecule, c, h), &options).expect("Hessian")
    };
    let fd = |h: f64| -> Vec<Vec<f64>> {
        let (p, m) = (hessian_at(h), hessian_at(-h));
        (0..ndof)
            .map(|a| {
                (0..ndof)
                    .map(|b| (p[(a, b)] - m[(a, b)]) / (2.0 * h))
                    .collect()
            })
            .collect()
    };
    let h = 4.0e-3;
    let (d1, d2) = (fd(h), fd(0.5 * h));
    let mut worst_h = 0.0_f64;
    let mut worst_h2 = 0.0_f64;
    let mut worst_richardson = 0.0_f64;
    for a in 0..ndof {
        for b in 0..ndof {
            let phi = cubic.cartesian[a][b][c];
            worst_h = worst_h.max((phi - d1[a][b]).abs());
            worst_h2 = worst_h2.max((phi - d2[a][b]).abs());
            worst_richardson =
                worst_richardson.max((phi - (4.0 * d2[a][b] - d1[a][b]) / 3.0).abs());
        }
    }
    let ratio = worst_h / worst_h2.max(1.0e-300);
    eprintln!(
        "analytic cubic FC vs Hessian FD along c=4: error at h / h/2 = {worst_h:.3e} / {worst_h2:.3e} \
         (ratio {ratio:.3}), vs Richardson {worst_richardson:.3e} (relative {:.3e})",
        worst_richardson / scale
    );
    assert!(
        (3.5..=4.5).contains(&ratio),
        "Richardson ratio {ratio:.3} outside [3.5, 4.5]"
    );
    assert!(
        worst_richardson <= 1.0e-6 * scale,
        "Φ vs Richardson-extrapolated Hessian difference {worst_richardson:.3e} > 1e-6 × {scale:.3e}"
    );
    // (iii) the mode basis vs the finite-difference route.
    let reference = harmonic_reference(&calculator, &molecule, &options, 1.0).expect("modes");
    let nmodes = reference.modes.len();
    let ism = &reference.inverse_sqrt_mass;
    let modes = &reference.modes;
    // Φ_ijk = Σ_abc L_ia L_jb L_kc (m_a m_b m_c)^{-1/2} Φ_abc.
    let mut half: Vec<Vec<Vec<f64>>> = vec![vec![vec![0.0; ndof]; ndof]; nmodes];
    for i in 0..nmodes {
        for b in 0..ndof {
            for cc in 0..ndof {
                let mut v = 0.0;
                for a in 0..ndof {
                    v += modes[i][a] * ism[a] * cubic.cartesian[a][b][cc];
                }
                half[i][b][cc] = v;
            }
        }
    }
    let mut mode_cubic = vec![vec![vec![0.0; nmodes]; nmodes]; nmodes];
    for i in 0..nmodes {
        for j in 0..nmodes {
            for k in 0..nmodes {
                let mut v = 0.0;
                for b in 0..ndof {
                    for cc in 0..ndof {
                        v += modes[j][b] * ism[b] * modes[k][cc] * ism[cc] * half[i][b][cc];
                    }
                }
                mode_cubic[i][j][k] = v;
            }
        }
    }
    let fd_route = cubic_force_constants(
        &calculator,
        &molecule,
        &options,
        &AnharmonicOptions {
            richardson: true,
            ..AnharmonicOptions::default()
        },
    )
    .expect("FD cubic force constants");
    assert_eq!(fd_route.modes(), nmodes);
    let fd_scale = fd_route.max_abs_cubic();
    let mut worst = 0.0_f64;
    for i in 0..nmodes {
        for j in 0..nmodes {
            for k in 0..nmodes {
                worst = worst.max((mode_cubic[i][j][k] - fd_route.cubic[i][j][k]).abs());
            }
        }
    }
    eprintln!(
        "analytic cubic FC (mode basis) vs anharmonic::cubic_force_constants (Richardson FD of \
         Hessians): worst |Δ| {worst:.3e} on a scale of {fd_scale:.3e} (relative {:.3e})",
        worst / fd_scale
    );
    assert!(fd_scale > 1.0e-4);
    assert!(
        worst <= 2.0e-6 * fd_scale,
        "mode-basis cubic vs FD route {worst:.3e} > 2e-6 × {fd_scale:.3e}"
    );
}

// An OPEN-shell cell is not a refusal any more (periodic open-shell response): it
// routes to the per-spin engine, gated in tests/analytic_open_shell_periodic.rs.

/// Two fixed non-unit patterns (uniform-x shift; O-z/H-z breathing).
fn patterns() -> Vec<Vec<[f64; 3]>> {
    vec![
        vec![[1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
        vec![[0.0, 0.0, 1.0], [0.0, 0.0, -0.5], [0.0, 0.0, -0.5]],
    ]
}

/// Directional cubic constants equal the contraction of the full tensor.
///
/// The pattern engine seeds different Jet directions than the Cartesian
/// engine, so this is a genuine cross-check of the seeding + leg-combination
/// machinery, not a tautology. Same legs, same context, same assembly.
#[test]
fn directional_cubic_matches_contraction_of_the_full_tensor() {
    let calculator = calculator();
    let molecule = water();
    let patterns = patterns();
    let triples = [[0, 0, 0], [0, 0, 1], [0, 1, 1], [1, 1, 1]];
    let along = analytic_cubic_force_constants_along(
        &calculator,
        &molecule,
        &options(),
        &AnalyticCubicOptions {
            permutation_samples: 2,
            ..AnalyticCubicOptions::default()
        },
        &patterns,
        &triples,
    )
    .expect("directional cubic");
    assert!(
        along.converged,
        "legs did not converge: {:?}",
        along.warnings
    );
    let full = analytic_cubic_force_constants(
        &calculator,
        &molecule,
        &options(),
        &AnalyticCubicOptions::default(),
    )
    .expect("full cubic");
    let contract = |triple: [usize; 3]| -> f64 {
        let mut sum = 0.0;
        for a in 0..9 {
            for b in 0..9 {
                for c in 0..9 {
                    sum += patterns[triple[0]][a / 3][a % 3]
                        * patterns[triple[1]][b / 3][b % 3]
                        * patterns[triple[2]][c / 3][c % 3]
                        * full.cartesian[a][b][c];
                }
            }
        }
        sum
    };
    let scale = along.max_abs().max(1.0e-30);
    eprintln!(
        "CUBIC-ALONG max |Phi| = {scale:.4e}, permutation asymmetry = {:.3e}",
        along.permutation_asymmetry
    );
    for (triple, value) in along.triples.iter().zip(along.values.iter()) {
        let expected = contract(*triple);
        let deviation = (value - expected).abs();
        eprintln!("  pattern triple {triple:?}: along {value:.6e} vs contracted {expected:.6e}");
        assert!(
            deviation <= 1.0e-9 * scale.max(expected.abs()),
            "pattern triple {triple:?} deviates {deviation:.3e}"
        );
    }
}

/// A coordinate block equals the corresponding full-tensor entries.
///
/// Unit patterns reproduce Cartesian legs bit-near-identically, so this is
/// the selectiveness check: only the requested coordinates are evaluated.
#[test]
fn block_cubic_matches_the_full_subtensor() {
    let calculator = calculator();
    let molecule = water();
    // Oxygen (0, 1, 2) plus H1-x (3): a mixed block, not a leading prefix.
    let coordinates = [0, 1, 2, 3];
    let block = analytic_cubic_force_constants_block(
        &calculator,
        &molecule,
        &options(),
        &AnalyticCubicOptions::default(),
        &coordinates,
    )
    .expect("block cubic");
    assert!(
        block.converged,
        "legs did not converge: {:?}",
        block.warnings
    );
    let full = analytic_cubic_force_constants(
        &calculator,
        &molecule,
        &options(),
        &AnalyticCubicOptions::default(),
    )
    .expect("full cubic");
    let scale = block.max_abs().max(1.0e-30);
    assert_eq!(
        block.triples.len(),
        block.values.len(),
        "one value per triple"
    );
    // 4 coordinates -> C(4+3-1,3) = 20 triples.
    assert_eq!(
        block.triples.len(),
        20,
        "all triples of the block evaluated"
    );
    for (triple, value) in block.triples.iter().zip(block.values.iter()) {
        let expected = full.cartesian[triple[0]][triple[1]][triple[2]];
        let deviation = (value - expected).abs();
        assert!(
            deviation <= 1.0e-9 * scale.max(expected.abs()),
            "block triple {triple:?} deviates {deviation:.3e}"
        );
    }
    eprintln!(
        "CUBIC-BLOCK {} triples, max |Phi| = {scale:.4e}",
        block.triples.len()
    );
}

/// Open-shell directional cubic runs the per-spin engine and stays finite.
#[test]
fn directional_cubic_runs_open_shell() {
    let calculator = calculator();
    let cation = Molecule::with_charge_and_multiplicity(water().atoms().to_vec(), 1, 2)
        .expect("water cation");
    let patterns = patterns();
    let triples = [[0, 0, 0], [0, 1, 1]];
    let along = analytic_cubic_force_constants_along(
        &calculator,
        &cation,
        &options(),
        &AnalyticCubicOptions::default(),
        &patterns,
        &triples,
    )
    .expect("open-shell directional cubic");
    assert!(
        along.converged,
        "legs did not converge: {:?}",
        along.warnings
    );
    assert_eq!(along.values.len(), 2, "one value per triple");
    for (triple, value) in along.triples.iter().zip(along.values.iter()) {
        assert!(value.is_finite(), "pattern triple {triple:?} is not finite");
    }
    eprintln!(
        "CUBIC-ALONG (UHF cation) max |Phi| = {:.4e}",
        along.max_abs()
    );
}

/// The heavy-gate backlog gate: the pair-keyed `S^{(jk)}` cache agrees to f64 roundoff.
///
/// `AnalyticCubicOptions::pair_overlap_cache_mib = 0` switches the cache off
/// and restores the per-triple `materialize(RawOverlap)` call, so the two
/// paths are compared in one binary on one geometry. Every tensor entry is
/// checked at 16 * f64::EPSILON times the largest tensor magnitude; measured
/// residuals allow the rounding of their subtractions and coordinate sums.
/// This accepts machine precision differences while rejecting physical drift.
///
/// Run on the OPEN-SHELL cation as well as the closed-shell molecule,
/// because the two go through different assemblies (`third_derivative` and
/// `third_derivative_unrestricted`) and share one cache — the metric is
/// spin-free, which is the fact that makes sharing legitimate and which this
/// asserts rather than assumes.
#[test]
fn the_pair_overlap_cache_agrees_to_machine_precision() {
    let calculator = calculator();
    let cation = Molecule::with_charge_and_multiplicity(water().atoms().to_vec(), 1, 2)
        .expect("water cation");
    for (label, molecule) in [("closed shell", water()), ("open shell", cation)] {
        let run = |mib: usize| {
            let start = std::time::Instant::now();
            let tensor = analytic_cubic_force_constants(
                &calculator,
                &molecule,
                &options(),
                &AnalyticCubicOptions {
                    permutation_samples: 2,
                    pair_overlap_cache_mib: mib,
                    ..AnalyticCubicOptions::default()
                },
            )
            .expect("analytic cubic force constants");
            (tensor, start.elapsed().as_secs_f64())
        };
        let (uncached, uncached_seconds) = run(0);
        let (cached, cached_seconds) =
            run(gxtb_rs::response::cubic_force::DEFAULT_PAIR_OVERLAP_CACHE_MIB);
        eprintln!(
            "the heavy-gate backlog TIME [{label}]: uncached {uncached_seconds:.3} s, cached {cached_seconds:.3} s \
             (speedup {:.3}x, {} triples, RAYON_NUM_THREADS={})",
            uncached_seconds / cached_seconds.max(f64::MIN_POSITIVE),
            uncached.evaluations,
            std::env::var("RAYON_NUM_THREADS").unwrap_or_else(|_| "default".to_string())
        );

        assert_eq!(uncached.overlap_cache.budget_bytes, 0, "the cache is off");
        assert!(
            cached.overlap_cache.hits > 0,
            "{label}: the cache served nothing, so this gate proves nothing: {:?}",
            cached.overlap_cache
        );
        assert_eq!(
            cached.overlap_cache.refused, 0,
            "{label}: the default budget should hold every pair of this molecule"
        );

        let ndof = uncached.cartesian.len();
        let scale = uncached
            .cartesian
            .iter()
            .chain(cached.cartesian.iter())
            .flatten()
            .flatten()
            .map(|v| v.abs())
            .fold(0.0_f64, f64::max);
        let tolerance = 16.0 * f64::EPSILON * scale.max(f64::MIN_POSITIVE);
        let mut compared = 0usize;
        let mut max_delta = 0.0_f64;
        for a in 0..ndof {
            for b in 0..ndof {
                for c in 0..ndof {
                    let (left, right) = (uncached.cartesian[a][b][c], cached.cartesian[a][b][c]);
                    assert!(
                        left.is_finite() && right.is_finite() && (left - right).abs() <= tolerance,
                        "{label}: Phi[{a}][{b}][{c}]: uncached {left:.17e} vs cached \
                         {right:.17e}; machine-precision tolerance {tolerance:.3e}"
                    );
                    max_delta = max_delta.max((left - right).abs());
                    compared += 1;
                }
            }
        }
        assert!(
            (uncached.permutation_asymmetry - cached.permutation_asymmetry).abs()
                <= 2.0 * tolerance,
            "{label}: the measured permutation asymmetry moved"
        );
        assert!(
            (uncached.translation_residual - cached.translation_residual).abs()
                <= ndof as f64 * tolerance,
            "{label}: the measured translation residual moved"
        );
        assert_eq!(uncached.evaluations, cached.evaluations);
        eprintln!(
            "the heavy-gate backlog [{label}]: {compared} tensor entries; max difference {max_delta:.3e}, \
             tolerance {tolerance:.3e}; cache {:?}",
            cached.overlap_cache
        );
    }
}

/// The heavy-gate backlog: a budget-limited cache returns the same tensor.
///
/// The assertion is on the CONTRACT rather than on a particular hit count:
/// whatever the budget refuses, the tensor agrees to roundoff and the held bytes
/// stay inside the budget.
#[test]
fn a_budget_limited_pair_cache_still_returns_the_same_tensor() {
    let calculator = calculator();
    let molecule = water();
    let run = |mib: usize| {
        analytic_cubic_force_constants(
            &calculator,
            &molecule,
            &options(),
            &AnalyticCubicOptions {
                pair_overlap_cache_mib: mib,
                ..AnalyticCubicOptions::default()
            },
        )
        .expect("analytic cubic force constants")
    };
    let generous = run(gxtb_rs::response::cubic_force::DEFAULT_PAIR_OVERLAP_CACHE_MIB);
    let tight = run(1);
    let ndof = generous.cartesian.len();
    let scale = generous
        .cartesian
        .iter()
        .chain(tight.cartesian.iter())
        .flatten()
        .flatten()
        .map(|v| v.abs())
        .fold(0.0_f64, f64::max);
    let tolerance = 16.0 * f64::EPSILON * scale.max(f64::MIN_POSITIVE);
    for a in 0..ndof {
        for b in 0..ndof {
            for c in 0..ndof {
                let (left, right) = (generous.cartesian[a][b][c], tight.cartesian[a][b][c]);
                assert!(
                    left.is_finite() && right.is_finite() && (left - right).abs() <= tolerance,
                    "the budget changed Phi[{a}][{b}][{c}] beyond {tolerance:.3e}"
                );
            }
        }
    }
    assert_eq!(tight.overlap_cache.budget_bytes, 1024 * 1024);
    assert!(
        tight.overlap_cache.bytes <= tight.overlap_cache.budget_bytes,
        "the cache held {} bytes against a {} byte budget",
        tight.overlap_cache.bytes,
        tight.overlap_cache.budget_bytes
    );
    eprintln!(
        "the heavy-gate backlog budget: generous {:?}, tight {:?}",
        generous.overlap_cache, tight.overlap_cache
    );
}
