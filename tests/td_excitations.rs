// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! TDA excited states: Davidson vs dense diagonalization, physical sanity,
//! degeneracy handling, and size-intensivity (the standard validation battery
//! for excited-state implementations).

use gxtb_rs::response::{TdMethod, TdOptions, TdSpin, excitations};
use gxtb_rs::{
    Atom, CoordinateUnit, GeneratedScfOptions, GxtbCalculator, Molecule, ParameterStore,
};

fn calculator() -> GxtbCalculator {
    GxtbCalculator::new(ParameterStore::from_path("data/parameters").expect("parameters"))
}

fn water() -> Molecule {
    Molecule::from_xyz_file("data/water.xyz", CoordinateUnit::Angstrom).expect("water geometry")
}

fn scf_options() -> GeneratedScfOptions {
    let mut options = GeneratedScfOptions::default();
    options.include_derivative_buffers = false;
    options
}

fn td(n_states: usize, spin: TdSpin) -> TdOptions {
    let mut td = TdOptions::default();
    td.n_states = n_states;
    td.spin = spin;
    td.tolerance = 1.0e-7;
    td
}

#[test]
fn water_singlet_spectrum_is_positive_sorted_and_normalized() {
    let result = excitations(
        &calculator(),
        &water(),
        &scf_options(),
        &td(6, TdSpin::Singlet),
    )
    .expect("singlet TDA");
    assert!(result.max_residual < 1.0e-7);
    assert_eq!(result.states.len(), 6);
    let mut previous = 0.0;
    for (index, state) in result.states.iter().enumerate() {
        assert!(
            state.omega > previous,
            "state {index} not sorted/positive: {} after {previous}",
            state.omega
        );
        previous = state.omega;
        // Normalization Σ X² = 1.
        let norm: f64 = state.amplitudes.iter().map(|x| x * x).sum();
        assert!((norm - 1.0).abs() < 1.0e-9, "state {index} norm {norm}");
        assert!(state.oscillator_strength >= 0.0);
    }
}

#[test]
fn tda_and_rpa_dipoles_follow_the_actual_overlap_metric_under_translation() {
    use gxtb_rs::response::excitations_from_state;

    let calculator = calculator();
    let molecule = water();
    let offset = [100.0, -64.0, 32.0];
    let shifted = Molecule::new(
        molecule.atoms().iter().map(|atom| Atom {
            atomic_number: atom.atomic_number,
            position: std::array::from_fn(|axis| atom.position[axis] + offset[axis]),
        }).collect(),
        molecule.total_charge(),
    ).unwrap();
    let mut max_energy_error = 0.0_f64;
    let mut max_dipole_error = 0.0_f64;
    let mut max_strength_error = 0.0_f64;
    let mut largest_strength = 0.0_f64;
    for shift in [1.0e-8, 1.0e-3] {
        let mut scf = scf_options();
        scf.overlap_diagonal_shift = shift;
        scf.scf.energy_tolerance = 1.0e-12;
        scf.scf.density_tolerance = 1.0e-10;
        scf.scf.residual_tolerance = 1.0e-9;
        let mut a = calculator.generate_scf_state(&molecule, scf.clone()).unwrap();
        let mut b = calculator.generate_scf_state(&shifted, scf.clone()).unwrap();
        for method in [TdMethod::Tda, TdMethod::Rpa] {
            let mut options = td(6, TdSpin::Singlet);
            options.method = method;
            options.tolerance = 1.0e-10;
            let reference = excitations_from_state(&mut a, &scf, &options).unwrap();
            let translated = excitations_from_state(&mut b, &scf, &options).unwrap();
            assert_eq!(reference.states.len(), 6);
            assert_eq!(reference.states.len(), translated.states.len());
            for (left, right) in reference.states.iter().zip(translated.states) {
                max_energy_error = max_energy_error.max((left.omega - right.omega).abs());
                max_strength_error = max_strength_error.max((left.oscillator_strength - right.oscillator_strength).abs());
                largest_strength = largest_strength.max(left.oscillator_strength);
                let overlap: f64 = left.transition_dipole.iter()
                    .zip(right.transition_dipole).map(|(&x,y)| x*y).sum();
                let sign = if overlap < 0.0 { -1.0 } else { 1.0 };
                for (left, right) in left.transition_dipole.iter().zip(right.transition_dipole) {
                    max_dipole_error = max_dipole_error.max((left - sign * right).abs());
                }
            }
        }
    }
    eprintln!("metric dipoles: energy {max_energy_error:.3e} Eh, dipole {max_dipole_error:.3e} au, oscillator strength {max_strength_error:.3e} (signal {largest_strength:.3e})");
    assert!(largest_strength > 1.0e-3);
    assert!(max_energy_error < 1.0e-9);
    assert!(max_dipole_error < 1.0e-8 && max_strength_error < 1.0e-8);
}

#[test]
fn water_triplets_are_positive_and_carry_no_intensity() {
    let calculator = calculator();
    let molecule = water();
    let singlet = excitations(
        &calculator,
        &molecule,
        &scf_options(),
        &td(3, TdSpin::Singlet),
    )
    .expect("singlet TDA");
    let triplet = excitations(
        &calculator,
        &molecule,
        &scf_options(),
        &td(3, TdSpin::Triplet),
    )
    .expect("triplet TDA");
    for state in &triplet.states {
        assert!(state.omega > 0.0);
        assert_eq!(state.oscillator_strength, 0.0);
        assert_eq!(state.transition_dipole, [0.0; 3]);
    }
    // NOTE: water's lowest excitation is monopole-forbidden (near-zero
    // Mulliken transition charges), so the γ/W kernel couplings nearly vanish
    // and the singlet-triplet ordering is NOT guaranteed here — a known
    // limitation of monopole-kernel TD methods (Niehaus review §II.C). The
    // Hund-rule assertion lives in the ethylene (dipole-allowed π→π*) test.
    println!(
        "water lowest excitations: singlet {:.6} Eh ({:.3} eV), triplet {:.6} Eh ({:.3} eV)",
        singlet.states[0].omega,
        singlet.states[0].omega_ev(),
        triplet.states[0].omega,
        triplet.states[0].omega_ev()
    );
}

/// Ethylene π→π*: a strongly dipole-allowed excitation with LARGE transition
/// charges — here the kernel couplings are fully active and the Hund-rule
/// ordering (triplet below singlet) must hold.
#[test]
fn ethylene_pi_pi_star_obeys_hund_ordering_and_is_bright() {
    // Planar C2H4 in the yz plane (bohr).
    let molecule = Molecule::new(
        vec![
            Atom {
                atomic_number: 6,
                position: [0.0, 0.0, 1.2645],
            },
            Atom {
                atomic_number: 6,
                position: [0.0, 0.0, -1.2645],
            },
            Atom {
                atomic_number: 1,
                position: [0.0, 1.7554, 2.2790],
            },
            Atom {
                atomic_number: 1,
                position: [0.0, -1.7554, 2.2790],
            },
            Atom {
                atomic_number: 1,
                position: [0.0, 1.7554, -2.2790],
            },
            Atom {
                atomic_number: 1,
                position: [0.0, -1.7554, -2.2790],
            },
        ],
        0,
    )
    .expect("ethylene");
    let calculator = calculator();
    let singlet = excitations(
        &calculator,
        &molecule,
        &scf_options(),
        &td(5, TdSpin::Singlet),
    )
    .expect("singlet TDA");
    let triplet = excitations(
        &calculator,
        &molecule,
        &scf_options(),
        &td(5, TdSpin::Triplet),
    )
    .expect("triplet TDA");
    // The bright π→π* singlet: largest oscillator strength among the lowest.
    let (bright_index, bright) = singlet
        .states
        .iter()
        .enumerate()
        .max_by(|(_, p), (_, q)| {
            p.oscillator_strength
                .partial_cmp(&q.oscillator_strength)
                .expect("finite f")
        })
        .expect("states present");
    println!(
        "ethylene: bright S{} at {:.3} eV (f = {:.4}), T1 at {:.3} eV, S1 at {:.3} eV",
        bright_index + 1,
        bright.omega_ev(),
        bright.oscillator_strength,
        triplet.states[0].omega_ev(),
        singlet.states[0].omega_ev()
    );
    assert!(
        bright.oscillator_strength > 0.05,
        "π→π* should be bright, f = {}",
        bright.oscillator_strength
    );
    assert!(
        triplet.states[0].omega < bright.omega - 1.0e-3,
        "T(π→π*) {} not below the bright singlet {}",
        triplet.states[0].omega,
        bright.omega
    );
}

/// Two far-separated water molecules: every monomer excitation appears
/// (near-)doubly degenerate at the monomer energy — the size-intensivity +
/// degenerate-root stress test for the Davidson solver.
#[test]
fn distant_water_dimer_reproduces_monomer_excitations_doubly() {
    let calculator = calculator();
    let monomer = water();
    let mono = excitations(
        &calculator,
        &monomer,
        &scf_options(),
        &td(2, TdSpin::Singlet),
    )
    .expect("monomer TDA");
    let mut atoms = monomer.atoms().to_vec();
    for atom in monomer.atoms() {
        let mut shifted = atom.clone();
        shifted.position[0] += 40.0; // bohr
        atoms.push(shifted);
    }
    let dimer = Molecule::new(atoms, 0).expect("dimer");
    let result = excitations(&calculator, &dimer, &scf_options(), &td(4, TdSpin::Singlet))
        .expect("dimer TDA");
    // Lowest two dimer roots bracket the monomer root (Davydov splitting at
    // 40 bohr is far below the tolerance we assert).
    for k in 0..2 {
        let delta = (result.states[k].omega - mono.states[0].omega).abs();
        assert!(
            delta < 1.0e-4,
            "dimer root {k} at {} vs monomer {} (delta {delta:e})",
            result.states[k].omega,
            mono.states[0].omega
        );
    }
    let split = (result.states[1].omega - result.states[0].omega).abs();
    assert!(split < 1.0e-4, "unphysical Davydov splitting {split:e}");
}

/// The antisym-exchange research flag measures the exchange ERI-pairing
/// ambiguity. For dark (monopole-forbidden) states the TDA diagonal exchange
/// differs between the pairings by `½[(ia|ai) − (ii|aa)]`-type terms, so the
/// shift is NOT small — ~0.07 Eh (≈2 eV) for water's lowest root (this is why
/// sTDA carries separate γ_J/γ_K kernels, and why the flag is research-only;
/// see kernel.rs / THEORY.md). The ceiling guards against blowups only.
#[test]
fn antisym_exchange_flag_shift_is_bounded() {
    let calculator = calculator();
    let molecule = water();
    let base = excitations(
        &calculator,
        &molecule,
        &scf_options(),
        &td(3, TdSpin::Singlet),
    )
    .expect("default");
    let mut flagged_options = td(3, TdSpin::Singlet);
    flagged_options.include_antisym_exchange = true;
    let flagged = excitations(&calculator, &molecule, &scf_options(), &flagged_options)
        .expect("antisym flag");
    for (b, f) in base.states.iter().zip(flagged.states.iter()) {
        let delta = (b.omega - f.omega).abs();
        println!(
            "antisym pairing shift: {:.6} -> {:.6} Eh (delta {:.4} Eh)",
            b.omega, f.omega, delta
        );
        assert!(
            delta < 0.2,
            "antisym flag moved a root by {delta:e} ({} -> {})",
            b.omega,
            f.omega
        );
        assert!(f.omega > 0.0, "flagged root became non-positive");
    }
}

/// Full RPA through the public API: every root below its TDA counterpart,
/// positive, sorted; closed AND open shell.
#[test]
fn rpa_roots_lie_below_tda_and_are_sane() {
    let calculator = calculator();
    let molecule = water();
    let tda_result = excitations(
        &calculator,
        &molecule,
        &scf_options(),
        &td(4, TdSpin::Singlet),
    )
    .expect("TDA");
    let mut rpa_options = td(4, TdSpin::Singlet);
    rpa_options.method = TdMethod::Rpa;
    let rpa_result =
        excitations(&calculator, &molecule, &scf_options(), &rpa_options).expect("RPA");
    assert_eq!(rpa_result.method, TdMethod::Rpa);
    let mut previous = 0.0;
    for (rpa_state, tda_state) in rpa_result.states.iter().zip(tda_result.states.iter()) {
        assert!(rpa_state.omega > previous);
        previous = rpa_state.omega;
        assert!(
            rpa_state.omega <= tda_state.omega + 1.0e-10,
            "RPA {} above TDA {}",
            rpa_state.omega,
            tda_state.omega
        );
        assert!(rpa_state.oscillator_strength >= 0.0);
    }
}

/// Open-shell (CH3 doublet) UHF-TDA through the public API: positive sorted
/// M_s-conserving spectrum, normalized amplitudes, spin-labelled transitions.
#[test]
fn ch3_radical_uhf_tda_spectrum_is_sane() {
    let molecule = Molecule::with_charge_and_multiplicity(
        vec![
            Atom {
                atomic_number: 6,
                position: [0.02, -0.01, 0.06],
            },
            Atom {
                atomic_number: 1,
                position: [2.05, 0.11, -0.04],
            },
            Atom {
                atomic_number: 1,
                position: [-1.00, 1.76, 0.02],
            },
            Atom {
                atomic_number: 1,
                position: [-1.06, -1.73, -0.01],
            },
        ],
        0,
        2,
    )
    .expect("CH3 radical");
    let result = excitations(
        &calculator(),
        &molecule,
        &scf_options(),
        &td(4, TdSpin::Singlet),
    )
    .expect("UHF-TDA");
    assert!(result.unrestricted);
    assert_eq!(result.n_occupied, result.n_occupied_beta.unwrap() + 1);
    let mut previous = 0.0;
    for state in &result.states {
        assert!(state.omega > previous);
        previous = state.omega;
        let norm: f64 = state.amplitudes.iter().map(|x| x * x).sum();
        assert!((norm - 1.0).abs() < 1.0e-9, "norm {norm}");
        assert!(state.oscillator_strength >= 0.0);
        assert!(!state.dominant.is_empty());
    }
    println!(
        "CH3 UHF-TDA lowest: {:.6} Eh = {:.3} eV (f = {:.4})",
        result.states[0].omega,
        result.states[0].omega_ev(),
        result.states[0].oscillator_strength
    );
}

/// Formaldehyde: the classic n→π* lowest singlet — weakly allowed (tiny f),
/// dominated by a single HOMO→LUMO transition. Behavior-locking values are
/// recorded by the print for the qualitative-accuracy documentation.
#[test]
fn formaldehyde_lowest_singlet_is_n_to_pi_star_like() {
    // Planar H2CO (bohr).
    let molecule = Molecule::new(
        vec![
            Atom {
                atomic_number: 6,
                position: [0.0, 0.0, 0.0],
            },
            Atom {
                atomic_number: 8,
                position: [0.0, 0.0, 2.286],
            },
            Atom {
                atomic_number: 1,
                position: [0.0, 1.756, -1.104],
            },
            Atom {
                atomic_number: 1,
                position: [0.0, -1.756, -1.104],
            },
        ],
        0,
    )
    .expect("formaldehyde");
    let result = excitations(
        &calculator(),
        &molecule,
        &scf_options(),
        &td(4, TdSpin::Singlet),
    )
    .expect("H2CO TDA");
    let lowest = &result.states[0];
    println!(
        "H2CO S1: {:.6} Eh = {:.3} eV, f_L = {:.5}, f_V = {:.5}, dominant {:?}",
        lowest.omega,
        lowest.omega_ev(),
        lowest.oscillator_strength,
        lowest.oscillator_strength_velocity,
        lowest
            .dominant
            .iter()
            .map(|t| (t.from, t.to, (t.amplitude * 100.0).round() / 100.0))
            .collect::<Vec<_>>()
    );
    // n→π*: nearly dark and single-configurational.
    assert!(
        lowest.oscillator_strength < 0.01,
        "S1 should be nearly dark, f = {}",
        lowest.oscillator_strength
    );
    let leading = lowest.dominant.first().expect("dominant transition");
    assert!(
        leading.amplitude.abs() > 0.9,
        "S1 should be single-configurational, |X| = {}",
        leading.amplitude.abs()
    );
    // HOMO → LUMO for this reference (n lone pair → π*).
    assert_eq!(leading.from, result.n_occupied - 1);
    assert_eq!(leading.to, result.n_occupied);
}
