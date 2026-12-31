// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Frozen ionic-core excitation energies beside measured lines.
//!
//! This is a model-error report, not a numerical-correctness gate: it prints
//! the calculated gaps next to the experimental values and only asserts that
//! the calculation runs and that the spin–orbit ordering is physical.
//! Run with `cargo test --release --test ionic_experiment_comparison -- --ignored --nocapture`.
//!
//! Experimental references (cm⁻¹):
//! - Alkali resonance doublets nS₁/₂ → nP₁/₂, nP₃/₂, NIST Atomic Spectra
//!   Database (<https://physics.nist.gov/asd>): Na 16956.170, 16973.366;
//!   K 12985.185, 13042.876; Rb 12578.950, 12816.545; Cs 11178.268, 11732.307;
//!   Fr 12237.409, 13923.998; Ra⁺ 21351.20, 26208.86.
//! - RaF band origins T₀ relative to X²Σ₁/₂ (Athanasakis-Kaklamanakis et al.,
//!   arXiv:2308.14862, Table I): A²Π₁/₂ 13284.427, A²Π₃/₂ 15335.73,
//!   C²Σ₁/₂ 16612.06.

use gxtb_rs::virtual_orbitals::{
    IonicVirtualOptions, ionic_two_component_excitations, ionic_virtual_orbitals,
};
use gxtb_rs::{Atom, GeneratedScfOptions, GxtbCalculator, Molecule, ParameterStore};

const CM: f64 = 219_474.631_363_2;

fn scf() -> GeneratedScfOptions {
    let mut options = GeneratedScfOptions::default();
    options.scf.mixer = Some(gxtb_rs::accel::MixerKind::AdiisCdiis);
    options
}

fn atom(z: u8, charge: i32) -> Molecule {
    Molecule::with_charge_and_multiplicity(
        vec![Atom {
            atomic_number: z,
            position: [0.0; 3],
        }],
        charge,
        2,
    )
    .unwrap()
}

#[test]
#[ignore = "model-error report against experiment; minutes in release"]
fn frozen_ionic_core_lines_beside_experiment() {
    let calc = GxtbCalculator::new(ParameterStore::from_path("data/parameters").unwrap());
    let options = |layers: usize, max_l: usize| IonicVirtualOptions {
        shells: layers,
        largest_exponent: 0.75,
        ratio: 2.5,
        max_l,
        ..Default::default()
    };
    println!("# system\tlayers\tmax_l\tquantity\tcalculated_cm-1\texperiment_cm-1\tdifference_cm-1");
    // Scalar alkali resonance lines against the degeneracy-weighted doublet centre.
    for (name, z, exp) in [
        ("Na", 11u8, [16956.170, 16973.366]),
        ("K", 19, [12985.185, 13042.876]),
        ("Rb", 37, [12578.950, 12816.545]),
        ("Cs", 55, [11178.268, 11732.307]),
    ] {
        let centre = (exp[0] + 2.0 * exp[1]) / 3.0;
        for layers in [6, 8] {
            let levels = ionic_virtual_orbitals(&calc, &atom(z, 0), &scf(), &options(layers, 1))
                .unwrap();
            let spectrum = levels.optical_excitations(6).unwrap();
            let (best, _) = spectrum
                .oscillator_strengths
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .unwrap();
            let gap = spectrum.energy_gaps_hartree[(0, best)] * CM;
            println!(
                "{name}\t{layers}\t1\tscalar nS-nP centre\t{gap:.1}\t{centre:.1}\t{:.1}",
                gap - centre
            );
        }
    }
    // Two-component Fr and Ra+ resonance doublets.
    for (name, z, charge, exp) in [
        ("Fr", 87u8, 0, [12237.409, 13923.998]),
        ("Ra+", 88, 1, [21351.20, 26208.86]),
    ] {
        for layers in [6, 8] {
            let s = ionic_two_component_excitations(
                &calc,
                &atom(z, charge),
                &scf(),
                &options(layers, 1),
                6,
            )
            .unwrap();
            // The lowest p1/2 (twofold) and p3/2 (fourfold) bright levels.
            let bright: Vec<_> = s
                .lines
                .iter()
                .filter(|l| l.oscillator_strength > 1e-3)
                .collect();
            let half = bright
                .iter()
                .find(|l| s.levels[l.final_level].degeneracy == 2)
                .unwrap();
            let three = bright
                .iter()
                .find(|l| s.levels[l.final_level].degeneracy == 4)
                .unwrap();
            let (a, b) = (
                half.excitation_energy_hartree * CM,
                three.excitation_energy_hartree * CM,
            );
            assert!(b > a);
            for (label, calc_value, exp_value) in [
                ("P1/2", a, exp[0]),
                ("P3/2", b, exp[1]),
                ("fine-structure splitting", b - a, exp[1] - exp[0]),
            ] {
                println!(
                    "{name}\t{layers}\t1\t{label}\t{calc_value:.1}\t{exp_value:.1}\t{:.1}",
                    calc_value - exp_value
                );
            }
        }
    }
    // RaF at its ground-state bond length (2.24 Å = 4.23 bohr).
    let raf = Molecule::with_charge_and_multiplicity(
        vec![
            Atom {
                atomic_number: 88,
                position: [0.0; 3],
            },
            Atom {
                atomic_number: 9,
                position: [0.0, 0.0, 4.23],
            },
        ],
        0,
        2,
    )
    .unwrap();
    for (layers, max_l) in [(3, 1), (6, 1), (3, 2)] {
        let s = ionic_two_component_excitations(&calc, &raf, &scf(), &options(layers, max_l), 8)
            .unwrap();
        for line in &s.lines {
            let level = &s.levels[line.final_level];
            println!(
                "RaF\t{layers}\t{max_l}\tlevel {} (scalar root {}, weight {:.2}, f {:.4})\t{:.1}\t\t",
                line.final_level,
                level.dominant_scalar_root,
                level.dominant_scalar_weight,
                line.oscillator_strength,
                line.excitation_energy_hartree * CM
            );
        }
        let bright: Vec<_> = s
            .lines
            .iter()
            .filter(|l| l.oscillator_strength > 1e-2)
            .collect();
        let (a, b) = (
            bright[0].excitation_energy_hartree * CM,
            bright[1].excitation_energy_hartree * CM,
        );
        for (label, calc_value, exp_value) in [
            ("A2Pi1/2", a, 13284.427),
            ("A2Pi3/2", b, 15335.73),
            ("A-state splitting", b - a, 15335.73 - 13284.427),
        ] {
            println!(
                "RaF\t{layers}\t{max_l}\t{label}\t{calc_value:.1}\t{exp_value:.1}\t{:.1}",
                calc_value - exp_value
            );
        }
    }
}
