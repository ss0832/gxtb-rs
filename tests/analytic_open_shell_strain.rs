// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Strain slots on the UNRESTRICTED reference (v0.6.0 plan A2): the mixed
//! analytic third derivatives and the analytic fourth derivatives with
//! engineering-Voigt strain slots on an open-shell cell (the NH2 radical of
//! `tests/analytic_open_shell_periodic.rs`), each against the Richardson
//! STRAIN difference of the analytic derivative one order lower.
//!
//! # The frame terms
//!
//! A strain slot's Jet tangent is `δr = ε r` at fixed Cartesian displacement
//! directions. The reference differentiates the lower-order derivative on
//! the deformed cell with the displacement patterns deformed WITH it,
//! `F(h) = Φ_{n}[(1+hε)d₁, …]` at `(1+hε)r⁰`, so
//!
//! ```text
//!   dF/dh|₀ = Φ_{n+1}(d₁, …, ε) + Σ_k Φ_n(ε d_k, d_{≠k})
//! ```
//!
//! and the gate adds the frame sum (analytic, on the deformed patterns
//! `ε d_k`). A strain slot inside `Φ_n` composes with the deformation as
//! `(1+tε_J)(1+hε_I)`, whose `ht` cross term is the deformation `ε_J ε_I`
//! (the stress would multiply it); the gate uses `ε_xx` and `ε_yy`, whose
//! product is the zero matrix, so that slot needs no frame term of its own.
//!
//! # Tolerance
//!
//! `1e-6 · max|Φ_{n+1}|`, the closed-shell and open-shell periodic gates'
//! bound for Richardson differences of analytic objects at `h = 4e-3`, with
//! the ratio of the one-level differences on the largest element required in
//! `[3.5, 4.5]` (the `O(h²)` regime). The runs take minutes, so they are
//! `#[ignore]`d and run explicitly.

use gxtb_rs::hessian::analytic_hessian_report;
use gxtb_rs::molecule::{Atom, Molecule};
use gxtb_rs::periodic::Lattice;
use gxtb_rs::response::cubic_force::{
    AnalyticCubicOptions, analytic_cubic_force_constants_along, analytic_third_derivatives_along,
};
use gxtb_rs::response::quartic_force::{
    AnalyticQuarticOptions, Slot, analytic_fourth_derivatives_along,
};
use gxtb_rs::response::strain_frame::StrainBasis;
use gxtb_rs::{GeneratedScfOptions, GxtbCalculator, ParameterStore};

fn calculator() -> GxtbCalculator {
    GxtbCalculator::new(ParameterStore::from_path("data/parameters").expect("parameters"))
}

fn nh2_atoms() -> Vec<Atom> {
    vec![
        Atom {
            atomic_number: 7,
            position: [0.0, 0.0, 0.0],
        },
        Atom {
            atomic_number: 1,
            position: [1.50, 0.05, 1.20],
        },
        Atom {
            atomic_number: 1,
            position: [-1.46, 0.10, 1.25],
        },
    ]
}

fn cell() -> Lattice {
    Lattice::new([[7.5, 0.0, 0.0], [0.3, 7.6, 0.0], [-0.2, 0.25, 7.4]]).expect("compact cell")
}

/// The NH2 radical; `GATE_CLOSED_SHELL_TWIN=1` swaps in the closed-shell
/// NH2⁻ anion in the same cell, the control that runs the SAME reference
/// construction through the restricted engines (gated independently in
/// `tests/analytic_mixed_strain_quartic.rs`).
fn radical() -> Molecule {
    let (charge, multiplicity) = if std::env::var_os("GATE_CLOSED_SHELL_TWIN").is_some() {
        (-1, 1)
    } else {
        (0, 2)
    };
    Molecule::with_charge_and_multiplicity(nh2_atoms(), charge, multiplicity)
        .expect("NH2")
        .with_cell(cell())
}

/// AES on by default; `GATE_OPEN_SHELL_AES=off` turns it off for the
/// diagnosis of a strain reference (the AES multipole map is rebuilt on
/// every strained probe, which puts a per-probe floor under the difference).
fn options() -> GeneratedScfOptions {
    let mut options = GeneratedScfOptions::default();
    options.include_aes = std::env::var_os("GATE_OPEN_SHELL_AES").is_none_or(|v| v != "off");
    // `GATE_TIGHT_SCF=1`: the closed-shell mixed-strain quartic gate's
    // tolerances, for the diagnosis of the reference's noise.
    if std::env::var_os("GATE_TIGHT_SCF").is_some() {
        options.scf.energy_tolerance = 1.0e-13;
        options.scf.density_tolerance = 1.0e-11;
        options.scf.residual_tolerance = 1.0e-11;
        return options;
    }
    options.scf.energy_tolerance = 1.0e-12;
    options.scf.density_tolerance = 1.0e-10;
    options.scf.residual_tolerance = 1.0e-10;
    options
}

const H: f64 = 4.0e-3;

fn strain(voigt: usize, h: f64) -> [[f64; 3]; 3] {
    let mut amplitudes = [0.0; 6];
    amplitudes[voigt] = h;
    StrainBasis::Engineering.tensor_from_voigt(&amplitudes)
}

fn strained(voigt: usize, h: f64) -> Molecule {
    gxtb_rs::elastic::strained_molecule(&radical(), &strain(voigt, h)).expect("strained")
}

/// `(1 + hε) d` per atom.
fn deform(pattern: &[[f64; 3]], voigt: usize, h: f64) -> Vec<[f64; 3]> {
    let e = strain(voigt, h);
    pattern
        .iter()
        .map(|d| std::array::from_fn(|a| d[a] + (0..3).map(|b| e[a][b] * d[b]).sum::<f64>()))
        .collect()
}

/// `ε d` for the unit pattern of `coordinate` (the frame pattern).
fn delta(coordinate: usize, voigt: usize) -> Vec<[f64; 3]> {
    deform(&unit(coordinate), voigt, 1.0)
        .iter()
        .zip(unit(coordinate))
        .map(|(x, y)| std::array::from_fn(|q| x[q] - y[q]))
        .collect()
}

fn unit(coordinate: usize) -> Vec<[f64; 3]> {
    let mut p = vec![[0.0; 3]; 3];
    p[coordinate / 3][coordinate % 3] = 1.0;
    p
}

/// Richardson over `±H, ±H/2` of `f`, with the ratio of the one-level
/// quotients against `analytic` (for the regime check).
fn richardson(f: &dyn Fn(f64) -> f64) -> (f64, f64, f64) {
    let fd_h = (f(H) - f(-H)) / (2.0 * H);
    let fd_half = (f(0.5 * H) - f(-0.5 * H)) / H;
    ((4.0 * fd_half - fd_h) / 3.0, fd_h, fd_half)
}

fn check(label: &str, analytic: &[f64], references: &[(f64, f64, f64)]) {
    let scale = analytic.iter().fold(0.0f64, |m, v| m.max(v.abs()));
    assert!(scale > 1e-3, "{label}: vacuous ({scale:.3e})");
    let mut worst = 0.0f64;
    let mut largest = (0.0f64, 0.0f64);
    for (value, (reference, fd_h, fd_half)) in analytic.iter().zip(references) {
        let delta = (value - reference).abs();
        eprintln!("{label}: analytic {value:+.10e}, Richardson {reference:+.10e}, |Δ| {delta:.3e}");
        worst = worst.max(delta);
        if value.abs() > largest.0 {
            largest = (
                value.abs(),
                (value - fd_h).abs() / (value - fd_half).abs().max(1e-300),
            );
        }
    }
    eprintln!(
        "{label}: worst {worst:.3e} on scale {scale:.3e}; ratio on the largest {:.3}",
        largest.1
    );
    assert!(
        (3.5..=4.5).contains(&largest.1),
        "{label}: ratio {:.3} outside [3.5, 4.5]",
        largest.1
    );
    assert!(
        worst <= 1e-6 * scale,
        "{label}: {worst:.3e} > 1e-6 × {scale:.3e}"
    );
}

/// `Φ(a, b, ε_I)` against the strain difference of the open-shell periodic
/// analytic Hessian contracted with the deformed patterns, plus the frame
/// terms `H(ε d_a, d_b) + H(d_a, ε d_b)`.
#[test]
#[ignore = "runtime: four open-shell periodic Hessians and one mixed cubic run; run explicitly"]
fn open_shell_cell_mixed_strain_cubic_matches_the_strain_difference_of_the_hessian() {
    let calc = calculator();
    let scf = options();
    let voigt = 0usize;
    let pairs = [(1usize, 4usize), (3, 3), (0, 7)];
    let patterns: Vec<Vec<[f64; 3]>> = (0..9).map(unit).collect();
    let triples: Vec<[Slot; 3]> = pairs
        .iter()
        .map(|&(a, b)| [Slot::Pattern(a), Slot::Pattern(b), Slot::Strain(voigt)])
        .collect();
    let analytic = analytic_third_derivatives_along(
        &calc,
        &radical(),
        &scf,
        &AnalyticCubicOptions::default(),
        &patterns,
        &triples,
    )
    .expect("open-shell mixed strain cubic");
    assert!(analytic.converged);
    let contract = |h: &gxtb_rs::matrix::Matrix, x: &[[f64; 3]], y: &[[f64; 3]]| {
        let mut sum = 0.0;
        for i in 0..9 {
            for j in 0..9 {
                sum += x[i / 3][i % 3] * h[(i, j)] * y[j / 3][j % 3];
            }
        }
        sum
    };
    let hessian = |h: f64| {
        analytic_hessian_report(&calc, &strained(voigt, h), &scf)
            .expect("Hessian")
            .cartesian
    };
    let base = hessian(0.0);
    let ladder: Vec<(f64, gxtb_rs::matrix::Matrix)> = [H, -H, 0.5 * H, -0.5 * H]
        .iter()
        .map(|&h| (h, hessian(h)))
        .collect();
    let mut references = Vec::new();
    for &(a, b) in &pairs {
        let f = |h: f64| {
            let m = &ladder.iter().find(|(s, _)| *s == h).expect("ladder").1;
            contract(m, &deform(&unit(a), voigt, h), &deform(&unit(b), voigt, h))
        };
        let (reference, fd_h, fd_half) = richardson(&f);
        let frame = contract(
            &base,
            &deform(&unit(a), voigt, 1.0)
                .iter()
                .zip(unit(a))
                .map(|(x, y)| std::array::from_fn(|k| x[k] - y[k]))
                .collect::<Vec<[f64; 3]>>(),
            &unit(b),
        ) + contract(
            &base,
            &unit(a),
            &deform(&unit(b), voigt, 1.0)
                .iter()
                .zip(unit(b))
                .map(|(x, y)| std::array::from_fn(|k| x[k] - y[k]))
                .collect::<Vec<[f64; 3]>>(),
        );
        references.push((reference - frame, fd_h - frame, fd_half - frame));
    }
    check("open-shell Φ(a,b,ε_xx)", &analytic.values, &references);
}

/// `Φ(a, b, c, ε_I)` against the strain difference of the open-shell
/// periodic PATTERN cubic on the deformed patterns, plus the frame terms
/// `Σ_k Φ(ε d_k, d_{≠k})`.
///
/// Measured (AES on): 3.6e-8 on the scale 9.2e-2, ratio 4.06; 13.6 min.
#[test]
#[ignore = "runtime: one open-shell periodic quartic and five cubic runs (about 14 min); run explicitly"]
fn open_shell_cell_strain_quartic_matches_the_strain_difference_of_the_cubic() {
    let calc = calculator();
    let scf = options();
    let voigt = 0usize;
    let abc = [[1usize, 4, 4], [0, 3, 7]];
    let unit_patterns: Vec<Vec<[f64; 3]>> = (0..9).map(unit).collect();
    let quadruples: Vec<[Slot; 4]> = abc
        .iter()
        .map(|t| {
            [
                Slot::Pattern(t[0]),
                Slot::Pattern(t[1]),
                Slot::Pattern(t[2]),
                Slot::Strain(voigt),
            ]
        })
        .collect();
    let analytic = analytic_fourth_derivatives_along(
        &calc,
        &radical(),
        &scf,
        &AnalyticQuarticOptions::default(),
        &unit_patterns,
        &quadruples,
    )
    .expect("open-shell strain quartic");
    assert!(analytic.converged);
    // One cubic run per strained probe (all triples on the deformed unit
    // patterns of the nine coordinates) and one at the reference for the
    // frame terms (the unit patterns and their deformations `ε d_k`).
    let cubic_triples: Vec<[usize; 3]> = abc.to_vec();
    let at_probe = |h: f64| -> Vec<f64> {
        let patterns: Vec<Vec<[f64; 3]>> = (0..9).map(|c| deform(&unit(c), voigt, h)).collect();
        analytic_cubic_force_constants_along(
            &calc,
            &strained(voigt, h),
            &scf,
            &AnalyticCubicOptions::default(),
            &patterns,
            &cubic_triples,
        )
        .expect("open-shell pattern cubic on a strained probe")
        .values
    };
    let probes: Vec<Vec<f64>> = [H, -H, 0.5 * H, -0.5 * H]
        .iter()
        .map(|&h| at_probe(h))
        .collect();
    let mut frame_patterns: Vec<Vec<[f64; 3]>> = (0..9).map(unit).collect();
    frame_patterns.extend((0..9).map(|c| delta(c, voigt)));
    let frame_triples: Vec<[usize; 3]> = abc
        .iter()
        .flat_map(|t| {
            (0..3).map(move |k| std::array::from_fn(|m| if m == k { 9 + t[m] } else { t[m] }))
        })
        .collect();
    let frames = analytic_cubic_force_constants_along(
        &calc,
        &radical(),
        &scf,
        &AnalyticCubicOptions::default(),
        &frame_patterns,
        &frame_triples,
    )
    .expect("open-shell frame cubic")
    .values;
    let references: Vec<(f64, f64, f64)> = (0..abc.len())
        .map(|i| {
            let fd_h = (probes[0][i] - probes[1][i]) / (2.0 * H);
            let fd_half = (probes[2][i] - probes[3][i]) / H;
            let frame: f64 = frames[3 * i..3 * i + 3].iter().sum();
            (
                (4.0 * fd_half - fd_h) / 3.0 - frame,
                fd_h - frame,
                fd_half - frame,
            )
        })
        .collect();
    check("open-shell Φ(a,b,c,ε_xx)", &analytic.values, &references);
}

/// `Φ(a, b, ε_J, ε_I)` (`ε_yy`, `ε_xx`: `ε_J ε_I = 0`) against the strain
/// difference of the open-shell MIXED cubic `Φ(a, b, ε_J)` on the deformed
/// patterns, plus the frame terms `Φ(ε_I d_a, d_b, ε_J) + Φ(d_a, ε_I d_b, ε_J)`.
///
/// The difference runs along a VOLUME-changing strain, so it also reads every
/// real-space cutoff of the periodic sums: while the dispersion sums of a cell
/// stopped at a hard cutoff (before 0.6.0-alpha.7) this comparison was off by
/// about 1e-5 relative, and with the faded cutoffs it holds to 1.4e-7.
///
/// Measured: 9.8e-9 on the scale 7.1e-2, ratio 4.03; 8.3 min.
#[test]
#[ignore = "runtime: one open-shell periodic quartic and five mixed cubic runs (about 8 min); run explicitly"]
fn open_shell_cell_double_strain_quartic_matches_the_strain_difference_of_the_mixed_cubic() {
    let calc = calculator();
    let scf = options();
    // `GATE_SWAP_STRAINS=1` differences along ε_yy instead (the identity is
    // symmetric in the two strain slots; the frame terms move to the other
    // element), a control on the frame-term bookkeeping.
    let (outer, inner) = if std::env::var_os("GATE_SWAP_STRAINS").is_some() {
        (1usize, 0usize)
    } else {
        (0usize, 1usize)
    };
    let ab = [[1usize, 4], [3, 3]];
    let unit_patterns: Vec<Vec<[f64; 3]>> = (0..9).map(unit).collect();
    let quadruples: Vec<[Slot; 4]> = ab
        .iter()
        .map(|p| {
            [
                Slot::Pattern(p[0]),
                Slot::Pattern(p[1]),
                Slot::Strain(inner),
                Slot::Strain(outer),
            ]
        })
        .collect();
    let analytic = analytic_fourth_derivatives_along(
        &calc,
        &radical(),
        &scf,
        &AnalyticQuarticOptions::default(),
        &unit_patterns,
        &quadruples,
    )
    .expect("open-shell double-strain quartic");
    assert!(analytic.converged);
    let mixed = |patterns: &[Vec<[f64; 3]>], molecule: &Molecule, pairs: &[[usize; 2]]| {
        let triples: Vec<[Slot; 3]> = pairs
            .iter()
            .map(|p| {
                [
                    Slot::Pattern(p[0]),
                    Slot::Pattern(p[1]),
                    Slot::Strain(inner),
                ]
            })
            .collect();
        analytic_third_derivatives_along(
            &calc,
            molecule,
            &scf,
            &AnalyticCubicOptions::default(),
            patterns,
            &triples,
        )
        .expect("open-shell mixed cubic")
        .values
    };
    let probes: Vec<Vec<f64>> = [H, -H, 0.5 * H, -0.5 * H]
        .iter()
        .map(|&h| {
            let patterns: Vec<Vec<[f64; 3]>> = (0..9).map(|c| deform(&unit(c), outer, h)).collect();
            mixed(&patterns, &strained(outer, h), &ab)
        })
        .collect();
    let mut frame_patterns: Vec<Vec<[f64; 3]>> = (0..9).map(unit).collect();
    frame_patterns.extend((0..9).map(|c| delta(c, outer)));
    let frame_pairs: Vec<[usize; 2]> = ab
        .iter()
        .flat_map(|p| [[9 + p[0], p[1]], [p[0], 9 + p[1]]])
        .collect();
    let frames = mixed(&frame_patterns, &radical(), &frame_pairs);
    let references: Vec<(f64, f64, f64)> = (0..ab.len())
        .map(|i| {
            let fd_h = (probes[0][i] - probes[1][i]) / (2.0 * H);
            let fd_half = (probes[2][i] - probes[3][i]) / H;
            let frame = frames[2 * i] + frames[2 * i + 1];
            (
                (4.0 * fd_half - fd_h) / 3.0 - frame,
                fd_h - frame,
                fd_half - frame,
            )
        })
        .collect();
    check("open-shell Φ(a,b,ε_yy,ε_xx)", &analytic.values, &references);
}

/// A molecule has no strain slot (cheap: refused before any SCF).
#[test]
fn a_strain_slot_on_a_molecule_is_refused_before_the_scf() {
    let calc = calculator();
    let molecule = Molecule::with_charge_and_multiplicity(nh2_atoms(), 0, 2).expect("NH2");
    let patterns: Vec<Vec<[f64; 3]>> = (0..9).map(unit).collect();
    let error = analytic_third_derivatives_along(
        &calc,
        &molecule,
        &options(),
        &AnalyticCubicOptions::default(),
        &patterns,
        &[[Slot::Pattern(0), Slot::Pattern(1), Slot::Strain(0)]],
    )
    .expect_err("a molecule has no strain");
    assert!(
        matches!(error, gxtb_rs::error::GxtbError::InvalidInput(_)),
        "{error}"
    );
}

/// Three strain slots per tuple are refused by name before any SCF, at third
/// and at fourth order, and four at fourth (one and two are carried).
#[test]
fn more_than_two_open_shell_strain_slots_are_refused_before_the_scf() {
    let calc = calculator();
    let patterns: Vec<Vec<[f64; 3]>> = (0..9).map(unit).collect();
    let start = std::time::Instant::now();
    let cubic = analytic_third_derivatives_along(
        &calc,
        &radical(),
        &options(),
        &AnalyticCubicOptions::default(),
        &patterns,
        &[[Slot::Strain(0), Slot::Strain(1), Slot::Strain(5)]],
    )
    .expect_err("three strain slots in an open-shell cubic tuple");
    let quartic = |tuple: [Slot; 4]| {
        analytic_fourth_derivatives_along(
            &calc,
            &radical(),
            &options(),
            &AnalyticQuarticOptions::default(),
            &patterns,
            // A carried tuple first: every tuple of a request is read.
            &[[Slot::Pattern(0), Slot::Pattern(1), Slot::Strain(0), Slot::Strain(1)], tuple],
        )
        .expect_err("more than two strain slots in an open-shell quartic tuple")
    };
    let three = quartic([Slot::Pattern(0), Slot::Strain(0), Slot::Strain(1), Slot::Strain(2)]);
    let four = quartic([Slot::Strain(0), Slot::Strain(1), Slot::Strain(2), Slot::Strain(3)]);
    for (count, error) in [(3, cubic), (3, three), (4, four)] {
        match error {
            gxtb_rs::error::GxtbError::NotImplemented { feature, stage } => {
                assert!(feature.contains(&format!("{count} STRAIN slot(s)")), "{feature}");
                assert!(stage.starts_with("periodic open-shell response"), "{stage}");
            }
            other => panic!("expected the slot-count refusal, got {other}"),
        }
    }
    assert!(start.elapsed().as_secs_f64() < 5.0, "the refusals must come before any SCF");
}

/// `Φ(d_a, d_b, ε_yy, ε_xx)` against the NUCLEAR Richardson difference of
/// the two-strain cubic `Φ(d_b, ε_yy, ε_xx)` along `d_a`, with the frame terms
/// `Φ(ε_xx d_a, d_b, ε_yy) + Φ(ε_yy d_a, d_b, ε_xx)` — the reference
/// construction of the closed-shell gate `tests/analytic_mixed_strain_quartic.rs`
/// (a nuclear move does not change the meaning of a pattern slot, and each
/// strain slot picks up `h v (ε_k d_a)`). The bound and the ratio window are
/// the other gates' (`check`).
///
/// Measured: worst 2.9e-9 on the scale 7.1e-2, ratio 4.03 (radical, AES
/// on); 7.6e-9 on 0.17, ratio 3.98 (closed-shell twin).
#[test]
#[ignore = "runtime: open-shell periodic quartic plus eight cubic runs (about 11 min); run explicitly"]
fn open_shell_cell_double_strain_quartic_matches_the_nuclear_difference_of_the_two_strain_cubic() {
    let calc = calculator();
    let scf = options();
    let ab = [[1usize, 4], [3, 3]];
    let patterns: Vec<Vec<[f64; 3]>> = (0..9).map(unit).collect();
    let quadruples: Vec<[Slot; 4]> = ab
        .iter()
        .map(|p| {
            [
                Slot::Pattern(p[0]),
                Slot::Pattern(p[1]),
                Slot::Strain(1),
                Slot::Strain(0),
            ]
        })
        .collect();
    let analytic = analytic_fourth_derivatives_along(
        &calc,
        &radical(),
        &scf,
        &AnalyticQuarticOptions::default(),
        &patterns,
        &quadruples,
    )
    .expect("open-shell double-strain quartic");
    assert!(analytic.converged);
    let reference_molecule = radical();
    let displaced = |c: usize, h: f64| {
        let mut atoms = reference_molecule.atoms().to_vec();
        atoms[c / 3].position[c % 3] += h;
        Molecule::with_charge_and_multiplicity(
            atoms,
            reference_molecule.total_charge(),
            reference_molecule.spin_multiplicity(),
        )
        .expect("displaced")
        .with_cell(cell())
    };
    let two_strain = |molecule: &Molecule, pats: &[Vec<[f64; 3]>]| {
        analytic_third_derivatives_along(
            &calc,
            molecule,
            &scf,
            &AnalyticCubicOptions::default(),
            pats,
            &[[Slot::Pattern(0), Slot::Strain(1), Slot::Strain(0)]],
        )
        .expect("two-strain cubic")
        .values[0]
    };
    let mut references = Vec::new();
    for p in ab {
        let d_b = vec![unit(p[1])];
        let f = |h: f64| two_strain(&displaced(p[0], h), &d_b);
        let (reference, fd_h, fd_half) = richardson(&f);
        let frame_x = analytic_third_derivatives_along(
            &calc,
            &radical(),
            &scf,
            &AnalyticCubicOptions::default(),
            &[delta(p[0], 0), unit(p[1]), delta(p[0], 1)],
            &[
                [Slot::Pattern(0), Slot::Pattern(1), Slot::Strain(1)],
                [Slot::Pattern(2), Slot::Pattern(1), Slot::Strain(0)],
            ],
        )
        .expect("frame cubic")
        .values;
        let frame = frame_x[0] + frame_x[1];
        references.push((reference - frame, fd_h - frame, fd_half - frame));
    }
    check(
        "Φ(a,b,ε_yy,ε_xx) vs the nuclear difference",
        &analytic.values,
        &references,
    );
}

/// The public entry (`elastic::analytic_elastic_constants`, which `--elastic`,
/// `--christoffel`, the moduli report and the Python `elastic` call reach):
/// the clamped-ion tensor of the open-shell cell is analytic (provenance,
/// convergence, the interchange identity measured on the unsymmetrised
/// assembly at 1e-10 of its scale, the bulk modulus the Voigt average of
/// the tensor it returns). The value itself is gated in
/// `response::strain_response_uhf` against the frame-corrected stress
/// difference, and the relaxed-ion tensor in `tests/open_shell_strain_orders.rs`.
#[test]
fn the_open_shell_clamped_ion_elastic_tensor_is_analytic_through_the_public_entry() {
    let calc = calculator();
    let report = gxtb_rs::elastic::analytic_elastic_constants(
        &calc,
        &radical(),
        &options(),
        &gxtb_rs::elastic::ElasticOptions::default(),
    )
    .expect("open-shell clamped-ion analytic C");
    let c = report.constants.voigt;
    let scale = c.iter().flatten().fold(0.0f64, |m, v| m.max(v.abs()));
    assert!(report.converged, "{:?}", report.warnings);
    assert!(
        matches!(report.provenance, gxtb_rs::response::perturbation::Provenance::Analytic),
        "{:?}",
        report.provenance
    );
    assert!(scale > 1e-4, "vacuous ({scale:.3e})");
    assert!(report.interchange_asymmetry <= 1e-10 * scale, "{:.3e}", report.interchange_asymmetry);
    let voigt_bulk =
        (c[0][0] + c[1][1] + c[2][2] + 2.0 * (c[0][1] + c[0][2] + c[1][2])) / 9.0;
    assert!((report.constants.bulk_modulus - voigt_bulk).abs() <= 1e-14 * scale);
}

/// The open-shell analytic internal strain `Λ` (v0.6.0 plan A2, the relaxed-ion
/// ingredient) against central differences of the analytic periodic STRESS of
/// the radical cell under atomic displacement (`internal_strain_from_stress`,
/// the closed-shell gate's reference route, native pre-strain affine frame),
/// Richardson over `h = 5e-3, 2.5e-3`. Bound: the closed-shell gate's design
/// §7 bound, 1e-5 Eh/bohr absolute, plus the acoustic sum rule.
#[test]
#[ignore = "runtime: 36 open-shell periodic stress SCFs; run explicitly"]
fn the_open_shell_internal_strain_meets_the_stress_displacement_difference() {
    use gxtb_rs::elastic::internal_strain::{InternalStrainOptions, internal_strain_from_stress};
    use gxtb_rs::response::strain_response::analytic_internal_strain;
    let calculator = calculator();
    let molecule = radical();
    let scf = options();
    let strain_options = InternalStrainOptions::default();
    let analytic =
        analytic_internal_strain(&calculator, &molecule, &scf, &strain_options).expect("analytic Λ");
    assert!(analytic.converged, "{:?}", analytic.warnings);
    let scale = analytic.max_abs();
    eprintln!(
        "open-shell Λ: max |Λ| {scale:.6e}, max frame correction {:.3e}, acoustic residual {:.3e}",
        analytic.max_frame_correction(),
        analytic.acoustic_residual()
    );
    assert!(scale > 1e-3, "vacuous Λ ({scale:.3e})");
    assert!(analytic.acoustic_residual() <= 1e-6);
    let mut routes = Vec::new();
    for step in [5.0e-3, 2.5e-3] {
        let tensor = internal_strain_from_stress(
            &calculator,
            &molecule,
            &scf,
            &InternalStrainOptions { displacement_step: step, ..strain_options.clone() },
        )
        .expect("stress route");
        assert!(tensor.converged, "{:?}", tensor.warnings);
        routes.push(tensor.lambda);
    }
    let (mut worst_h, mut worst) = (0.0_f64, 0.0_f64);
    for (row, (coarse, fine)) in analytic.lambda.iter().zip(routes[0].iter().zip(&routes[1])) {
        for v in 0..6 {
            worst_h = worst_h.max((row[v] - coarse[v]).abs());
            worst = worst.max((row[v] - (4.0 * fine[v] - coarse[v]) / 3.0).abs());
        }
    }
    eprintln!("open-shell Λ vs stress route: {worst_h:.3e} at h = 5e-3, {worst:.3e} after Richardson");
    assert!(worst <= 1.0e-5, "{worst:.3e}");
}
