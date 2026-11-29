// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Periodic linear response (PBC Phase 10, periodic/THEORY.md §6): the Γ-BvK
//! TD is the molecular TD machinery run verbatim on the periodic state — the
//! converged folded Fock/S give the real propagator, the CPHF kernel comes
//! from the stored periodic kernel matrices plus the periodized AES + D4
//! sectors, and transition moments use the image-folded VELOCITY operator
//! (the length gauge is ill-defined under PBC and is reported as zero).
//!
//! NO oracle exists — the gates are internal consistency:
//!   (1) big-box Γ-BvK TD == molecular TD (a nonpolar cell: the kernel image
//!       sums and the SCF finite-size tail both vanish, so the excitation
//!       energies converge to the molecular values);
//!   (2) compact-cell smoke: finite, sorted, positive excitation energies,
//!       velocity-gauge oscillator strengths ≥ 0, length-gauge moments zero.

use gxtb_rs::periodic::Lattice;
use gxtb_rs::response::{TdMethod, TdOptions, TdSpin, excitations};
use gxtb_rs::{Atom, GeneratedScfOptions, GxtbCalculator, Molecule, ParameterStore};

fn calculator() -> GxtbCalculator {
    GxtbCalculator::new(ParameterStore::from_path("data/parameters").expect("parameters"))
}

/// Methane in Bohr (tetrahedral, C–H = 2.054 bohr). Nonpolar → its atomic
/// AES moments vanish by Td symmetry and it carries no cell dipole, so the
/// large-box periodic limit is clean for a tight comparison.
fn methane() -> Vec<Atom> {
    let d = 2.054 / 3.0_f64.sqrt();
    vec![
        Atom {
            atomic_number: 6,
            position: [0.0, 0.0, 0.0],
        },
        Atom {
            atomic_number: 1,
            position: [d, d, d],
        },
        Atom {
            atomic_number: 1,
            position: [d, -d, -d],
        },
        Atom {
            atomic_number: 1,
            position: [-d, d, -d],
        },
        Atom {
            atomic_number: 1,
            position: [-d, -d, d],
        },
    ]
}

fn scf_options() -> GeneratedScfOptions {
    let mut options = GeneratedScfOptions::default();
    options.include_derivative_buffers = false;
    options
}

fn td(n_states: usize) -> TdOptions {
    let mut td = TdOptions::default();
    td.n_states = n_states;
    td.spin = TdSpin::Singlet;
    td.tolerance = 1.0e-7;
    td
}

/// Big-box Γ-BvK TDA excitation energies must match the molecular values.
#[test]
fn big_box_periodic_tda_matches_molecular() {
    let calc = calculator();
    let molecule = Molecule::new(methane(), 0).expect("molecule");
    let molecular = excitations(&calc, &molecule, &scf_options(), &td(5)).expect("molecular TDA");

    let l = 40.0;
    let crystal = Molecule::new(methane(), 0)
        .expect("molecule")
        .with_cell(Lattice::new([[l, 0.0, 0.0], [0.0, l, 0.0], [0.0, 0.0, l]]).expect("cell"));
    let periodic = excitations(&calc, &crystal, &scf_options(), &td(5)).expect("periodic TDA");

    assert_eq!(periodic.states.len(), molecular.states.len());
    let mut max_dev = 0.0_f64;
    for (p, m) in periodic.states.iter().zip(molecular.states.iter()) {
        max_dev = max_dev.max((p.omega - m.omega).abs());
    }
    assert!(
        max_dev < 1.0e-6,
        "big-box periodic TDA excitation energies differ from molecular by {max_dev:.3e}"
    );
    // The length gauge is ill-defined under PBC → zeroed; the velocity gauge
    // is the meaningful periodic oscillator strength and stays finite.
    for state in &periodic.states {
        assert_eq!(state.transition_dipole, [0.0, 0.0, 0.0]);
        assert_eq!(state.oscillator_strength, 0.0);
        assert!(state.oscillator_strength_velocity >= 0.0);
    }
}

/// Big-box RPA agrees too (the same kernel, the ±Y block).
#[test]
fn big_box_periodic_rpa_matches_molecular() {
    let calc = calculator();
    let mut options = td(4);
    options.method = TdMethod::Rpa;

    let molecule = Molecule::new(methane(), 0).expect("molecule");
    let molecular = excitations(&calc, &molecule, &scf_options(), &options).expect("molecular RPA");

    let l = 40.0;
    let crystal = Molecule::new(methane(), 0)
        .expect("molecule")
        .with_cell(Lattice::new([[l, 0.0, 0.0], [0.0, l, 0.0], [0.0, 0.0, l]]).expect("cell"));
    let periodic = excitations(&calc, &crystal, &scf_options(), &options).expect("periodic RPA");

    let mut max_dev = 0.0_f64;
    for (p, m) in periodic.states.iter().zip(molecular.states.iter()) {
        max_dev = max_dev.max((p.omega - m.omega).abs());
    }
    assert!(
        max_dev < 1.0e-6,
        "big-box periodic RPA excitation energies differ from molecular by {max_dev:.3e}"
    );
}

/// Compact-crystal smoke: the whole periodic TD stack (folded SCF + periodic
/// kernel image sums + folded velocity moments) produces a physical spectrum.
#[test]
fn compact_crystal_periodic_tda_smoke() {
    let calc = calculator();
    let l = 9.0;
    let crystal = Molecule::new(methane(), 0)
        .expect("molecule")
        .with_cell(Lattice::new([[l, 0.0, 0.0], [0.0, l, 0.0], [0.0, 0.0, l]]).expect("cell"));
    let result =
        excitations(&calc, &crystal, &scf_options(), &td(5)).expect("compact periodic TDA");

    assert!(result.max_residual < 1.0e-6);
    assert_eq!(result.states.len(), 5);
    let mut previous = 0.0;
    for (index, state) in result.states.iter().enumerate() {
        assert!(
            state.omega > 0.0 && state.omega >= previous,
            "state {index} not sorted/positive: {} after {previous}",
            state.omega
        );
        assert!(state.omega.is_finite());
        previous = state.omega;
        let norm: f64 = state.amplitudes.iter().map(|x| x * x).sum();
        assert!((norm - 1.0).abs() < 1.0e-9, "state {index} norm {norm}");
        // Symmetry permits equal excitation energies. Distinct roots must
        // still carry orthogonal amplitudes, including a degenerate block.
        for other in &result.states[..index] {
            let overlap: f64 = state
                .amplitudes
                .iter()
                .zip(&other.amplitudes)
                .map(|(left, right)| left * right)
                .sum();
            assert!(
                overlap.abs() < 1.0e-8,
                "state {index}: root overlap {overlap:.3e}"
            );
        }
        assert!(state.oscillator_strength_velocity >= 0.0);
        assert_eq!(state.transition_dipole, [0.0, 0.0, 0.0]);
    }
    // The compact cell must actually differ from the isolated molecule — the
    // periodic kernel image sums shift the excitation energies.
    let molecule = Molecule::new(methane(), 0).expect("molecule");
    let molecular = excitations(&calc, &molecule, &scf_options(), &td(5)).expect("molecular TDA");
    let shift: f64 = result
        .states
        .iter()
        .zip(molecular.states.iter())
        .map(|(p, m)| (p.omega - m.omega).abs())
        .fold(0.0, f64::max);
    assert!(
        shift > 1.0e-6,
        "compact crystal excitation energies vacuously equal the molecule: {shift:.3e}"
    );
}

#[test]
fn periodic_doublet_transition_strengths_survive_translation_and_wrapping() {
    let calculator = calculator();
    let length = 24.0;
    let cell = Lattice::new([[length, 0.0, 0.0], [0.0, length, 0.0], [0.0, 0.0, length]]).unwrap();
    let mut reference = Vec::new();
    for (shift, wrap) in [(0.0, false), (1.3, false), (1.3, true)] {
        let atoms = [
            (7, [0., 0., 0.]),
            (1, [1.69, 0.1, 0.77]),
            (1, [-1.61, 0., 0.90]),
        ]
        .into_iter()
        .enumerate()
        .map(|(i, (atomic_number, mut position))| {
            position[0] += shift + if wrap && i == 1 { length } else { 0.0 };
            Atom {
                atomic_number,
                position,
            }
        })
        .collect();
        let mol = Molecule::with_charge_and_multiplicity(atoms, 0, 2)
            .unwrap()
            .with_cell(cell.clone());
        let states = excitations(&calculator, &mol, &scf_options(), &td(4))
            .unwrap()
            .states;
        let mut strengths = Vec::new();
        for state in states {
            assert_eq!(state.transition_dipole, [0.; 3]);
            assert_eq!(state.oscillator_strength, 0.);
            strengths.push(state.oscillator_strength_velocity);
        }
        assert!(strengths.iter().any(|v| *v > 1e-5));
        if reference.is_empty() {
            reference = strengths;
        } else {
            for (a, b) in reference.iter().zip(strengths) {
                assert!(
                    (a - b).abs() < 1e-6,
                    "velocity oscillator strengths {a} and {b} differ"
                );
            }
        }
    }
}
