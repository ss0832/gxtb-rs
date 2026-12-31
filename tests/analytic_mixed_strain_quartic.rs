// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Gates of the MIXED (nuclear, strain) analytic fourth derivatives (v0.6.0):
//! `Φ_{RRRε}`, `Φ_{RRεε}` and `Φ_{Rεεε}` on a closed-shell periodic cell, from
//! the `2n+2` engine with the mixed second-order pairs built on the
//! frozen-kernel Jet in the CONV-VOIGT registry.
//!
//! # The reference, and the frame term it must carry
//!
//! The Jet seed is LINEAR in every direction (`jet::seed::Direction::tangent`):
//! a pattern `d` moves the atoms by `t d`, a strain `ε` moves them by `v ε r⁰`
//! and the lattice by `v A⁰ εᵀ`, and the two never compose. Moving the
//! reference to `r⁰ + h d₀` therefore changes the meaning of every strain
//! slot: at the new reference the strain moves the atoms by `v ε (r⁰ + h d₀)`,
//! which is the old family plus the extra nuclear displacement `h v (ε d₀)`.
//! Differentiating once in `h` and once in that `v` picks it up, so
//!
//! ```text
//!   d/dh Φ_{S}(r⁰ + h d₀)|₀ = Φ_{d₀ S} + Σ_{strain slots k of S} Φ_{(ε_k d₀), S∖k}
//! ```
//!
//! where `(ε_k d₀)_A = ε_k d₀_A` is a nuclear pattern. Every term on the right
//! except `Φ_{d₀ S}` is a THIRD derivative the analytic `2n+1` engine already
//! gives, so the gate compares the analytic fourth derivative with a
//! Richardson-extrapolated central difference of the analytic third
//! derivative minus the analytic frame terms. A wrong frame convention, a
//! factor of two on a shear (the CONV-VOIGT trap) or a missing mixed pair
//! object each moves the comparison by far more than the bar.

use gxtb_rs::molecule::{Atom, Molecule};
use gxtb_rs::periodic::Lattice;
use gxtb_rs::response::cubic_force::{AnalyticCubicOptions, analytic_third_derivatives_along};
use gxtb_rs::response::perturbation::Provenance;
use gxtb_rs::response::quartic_force::{
    AnalyticQuarticOptions, Slot, analytic_fourth_derivatives_along,
};
use gxtb_rs::response::strain_frame::StrainBasis;
use gxtb_rs::{GeneratedScfOptions, GxtbCalculator, ParameterStore};

fn calculator() -> GxtbCalculator {
    GxtbCalculator::new(ParameterStore::from_path("data/parameters").expect("parameters"))
}

/// The tilted H2 cell of the periodic quartic gates: no symmetry element, so
/// no constant vanishes by symmetry.
fn hydrogen_cell() -> Molecule {
    Molecule::new(
        vec![
            Atom {
                atomic_number: 1,
                position: [0.0; 3],
            },
            Atom {
                atomic_number: 1,
                position: [0.4, 0.6, 1.2],
            },
        ],
        0,
    )
    .expect("H2")
    .with_cell(Lattice::new([[6.5, 0.3, 0.1], [0.4, 7.5, 0.2], [0.1, 0.8, 8.2]]).expect("cell"))
}

fn options() -> GeneratedScfOptions {
    let mut options = GeneratedScfOptions::default();
    options.scf.energy_tolerance = 1.0e-13;
    options.scf.density_tolerance = 1.0e-11;
    options.scf.residual_tolerance = 1.0e-11;
    options
}

/// The differenced nuclear pattern `d₀`: off every axis, both atoms moving.
fn d0() -> Vec<[f64; 3]> {
    vec![[0.6, -0.3, 0.2], [-0.1, 0.5, 0.4]]
}

fn displaced(molecule: &Molecule, pattern: &[[f64; 3]], h: f64) -> Molecule {
    let mut atoms = molecule.atoms().to_vec();
    for (atom, d) in atoms.iter_mut().zip(pattern) {
        for axis in 0..3 {
            atom.position[axis] += h * d[axis];
        }
    }
    Molecule::new(atoms, molecule.total_charge())
        .expect("displaced")
        .with_cell(molecule.cell().expect("cell").clone())
}

/// `(ε_I d)_A = ε_I d_A`, the ENGINEERING unit Voigt tensor of `voigt` applied
/// to each atom vector of `pattern` — the tangent formula of the strain seed.
fn strained_pattern(voigt: usize, pattern: &[[f64; 3]]) -> Vec<[f64; 3]> {
    let mut amplitudes = [0.0; 6];
    amplitudes[voigt] = 1.0;
    let strain = StrainBasis::Engineering.tensor_from_voigt(&amplitudes);
    pattern
        .iter()
        .map(|d| {
            std::array::from_fn(|alpha| {
                strain[alpha][0] * d[0] + strain[alpha][1] * d[1] + strain[alpha][2] * d[2]
            })
        })
        .collect()
}

fn third(molecule: &Molecule, patterns: &[Vec<[f64; 3]>], triple: [Slot; 3]) -> f64 {
    let result = analytic_third_derivatives_along(
        &calculator(),
        molecule,
        &options(),
        &AnalyticCubicOptions::default(),
        patterns,
        &[triple],
    )
    .expect("analytic third derivative");
    assert!(result.converged, "{:?}", result.warnings);
    assert_eq!(result.provenance, Provenance::Analytic);
    result.values[0]
}

/// Run one gate: `quad` is `[Pattern(0), rest...]` with pattern 0 = `d₀` and
/// `rest` the third-order slots `S` that are differenced.
fn gate(label: &str, rest: [Slot; 3], extra_patterns: &[Vec<[f64; 3]>]) {
    let molecule = hydrogen_cell();
    let mut patterns = vec![d0()];
    patterns.extend(extra_patterns.iter().cloned());
    let quad = [Slot::Pattern(0), rest[0], rest[1], rest[2]];
    let fourth = analytic_fourth_derivatives_along(
        &calculator(),
        &molecule,
        &options(),
        &AnalyticQuarticOptions::default(),
        &patterns,
        &[quad],
    )
    .expect("analytic mixed fourth derivative");
    assert!(fourth.converged, "{:?}", fourth.warnings);
    assert_eq!(fourth.provenance, Provenance::Analytic);
    let value = fourth.values[0];

    // The frame terms Σ_k Φ_{(ε_k d₀), S∖k} at the reference.
    let mut frame = 0.0;
    for (k, slot) in rest.iter().enumerate() {
        if let Slot::Strain(voigt) = *slot {
            let mut table = patterns.clone();
            table.push(strained_pattern(voigt, &d0()));
            let extra = Slot::Pattern(table.len() - 1);
            let mut triple = rest;
            triple[k] = extra;
            frame += third(&molecule, &table, triple);
        }
    }

    // Richardson-extrapolated central difference of the analytic third
    // derivative along d₀ (the strain slots keep their meaning at each
    // displaced reference, which is exactly what the frame term accounts for).
    let steps = [0.02, 0.01, 0.005];
    let differences: Vec<f64> = steps
        .iter()
        .map(|&h| {
            let plus = third(&displaced(&molecule, &d0(), h), &patterns, rest);
            let minus = third(&displaced(&molecule, &d0(), -h), &patterns, rest);
            (plus - minus) / (2.0 * h)
        })
        .collect();
    let richardson_coarse = (4.0 * differences[1] - differences[0]) / 3.0;
    let richardson_fine = (4.0 * differences[2] - differences[1]) / 3.0;
    let ratio = (differences[0] - differences[1]) / (differences[1] - differences[2]);
    let reference = richardson_fine - frame;
    let error = (value - reference).abs();
    let scale = value.abs().max(reference.abs()).max(1e-6);
    eprintln!(
        "{label}: analytic {value:.12e}; differences {differences:?}; ratio {ratio:.3}; \
         Richardson {richardson_coarse:.12e} / {richardson_fine:.12e}; frame {frame:.12e}; \
         reference {reference:.12e}; |error| {error:.3e} (relative {:.3e})",
        error / scale
    );
    // Non-vacuity: the frame term must matter wherever a strain slot exists,
    // otherwise the gate could not distinguish the two conventions.
    assert!(frame.abs() > 1e2 * error, "{label}: the frame term {frame:e} is vacuous");
    assert!(
        error <= 2e-6 * scale,
        "{label}: mixed fourth derivative {value:e} against reference {reference:e}"
    );
}

#[test]
#[ignore = "runtime: ~8 min (seven analytic third derivatives per gate plus one mixed 2n+2 quadruple); run explicitly for the v0.6.0 mixed-strain gates"]
fn rrre_matches_the_nuclear_difference_of_the_analytic_rre() {
    // S = (d₀, d₀, ε_yz): a shear, where the CONV-VOIGT factor of two lives.
    gate("RRRe", [Slot::Pattern(0), Slot::Pattern(0), Slot::Strain(3)], &[]);
}

#[test]
#[ignore = "runtime: ~8 min (seven analytic third derivatives per gate plus one mixed 2n+2 quadruple); run explicitly for the v0.6.0 mixed-strain gates"]
fn rree_matches_the_nuclear_difference_of_the_analytic_ree() {
    let other = vec![vec![[0.0, 0.0, 0.0], [0.3, 0.1, -0.7]]];
    gate("RRee", [Slot::Pattern(1), Slot::Strain(0), Slot::Strain(5)], &other);
}

#[test]
#[ignore = "runtime: ~8 min (seven analytic third derivatives per gate plus one mixed 2n+2 quadruple); run explicitly for the v0.6.0 mixed-strain gates"]
fn reee_matches_the_nuclear_difference_of_the_analytic_eee() {
    gate("Reee", [Slot::Strain(1), Slot::Strain(3), Slot::Strain(4)], &[]);
}
