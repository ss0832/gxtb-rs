// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! `TdOptions::include_antisym_exchange`: TDA and RPA with the exchange of
//! the antisymmetric part of the transition density.
//!
//! No reference energies are used. The tests check the equations and the
//! limits that fix the operator:
//!
//! 1. A charge-transfer state between two molecules has one attraction
//!    integral and no overlap of its orbitals. The option doubles its shift
//!    in TDA and removes its `B`, so that RPA and TDA agree.
//! 2. The two RPA equations are paired: the sum over all states gives the
//!    static polarizability, which the option leaves unchanged.
//! 3. The iterative solvers reproduce the complete spectrum of a molecule
//!    whose excitation space is larger than their subspace.
//! 4. A closed shell in the unrestricted solver gives the union of singlets
//!    and triplets.
//! 5. Rigid motions and the order of the atoms change nothing.
//! 6. Properties that do not support the option refuse it.

use gxtb_rs::response::gradient::excited_state_gradient;
use gxtb_rs::response::{TdMethod, TdOptions, TdResult, TdSpin, excitations};
use gxtb_rs::{
    Atom, GeneratedScfOptions, GxtbCalculator, Molecule, ParameterStore, static_polarizability,
};

const BOHR: f64 = 0.529_177_210_903;
const METHODS: [TdMethod; 2] = [TdMethod::Tda, TdMethod::Rpa];
/// More states than any space here has.
const ALL: usize = 1_000_000;
const SPINS: [TdSpin; 2] = [TdSpin::Singlet, TdSpin::Triplet];

fn calculator() -> GxtbCalculator {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    GxtbCalculator::new(ParameterStore::from_path(root.join("data/parameters")).unwrap())
}

fn molecule(atoms: &[(u8, [f64; 3])], charge: i32, multiplicity: u8) -> Molecule {
    Molecule::with_charge_and_multiplicity(
        atoms
            .iter()
            .map(|&(atomic_number, position)| Atom {
                atomic_number,
                position: position.map(|x| x / BOHR),
            })
            .collect(),
        charge,
        multiplicity,
    )
    .unwrap()
}

const FORMALDEHYDE: [(u8, [f64; 3]); 4] = [
    (8, [0.03, 0.02, 1.21]),
    (6, [0.0, 0.01, 0.0]),
    (1, [0.94, 0.0, -0.54]),
    (1, [-0.93, 0.03, -0.59]),
];

/// The formaldehyde cation: a doublet of low symmetry.
fn cation() -> Molecule {
    molecule(&FORMALDEHYDE, 1, 2)
}

fn benzene() -> Molecule {
    let mut atoms = Vec::new();
    for k in 0..6 {
        let (sin, cos) = (k as f64 * std::f64::consts::FRAC_PI_3).sin_cos();
        atoms.push((6, [1.395 * cos, 1.395 * sin, 0.0]));
        atoms.push((1, [2.48 * cos, 2.48 * sin, 0.0]));
    }
    molecule(&atoms, 0, 1)
}

fn scf() -> GeneratedScfOptions {
    let mut options = GeneratedScfOptions::default();
    options.include_derivative_buffers = false;
    options.scf.energy_tolerance = 1.0e-12;
    options.scf.density_tolerance = 1.0e-10;
    options.scf.residual_tolerance = 1.0e-10;
    options
}

fn td(method: TdMethod, spin: TdSpin, n_states: usize) -> TdOptions {
    TdOptions {
        n_states,
        method,
        spin,
        tolerance: 1.0e-8,
        include_antisym_exchange: true,
        ..TdOptions::default()
    }
}

fn solve(molecule: &Molecule, options: &TdOptions) -> TdResult {
    excitations(&calculator(), molecule, &scf(), options).unwrap()
}

fn energies(result: &TdResult) -> Vec<f64> {
    result.states.iter().map(|state| state.omega).collect()
}

fn largest_difference(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f64::max)
}

/// Ammonia and difluorine: the lone pair of the first and the antibonding
/// orbital of the second give a charge-transfer state. With the orbital
/// difference `Δ` and one attraction integral `J`:
///
/// ```text
///   default:  TDA Δ − J/2,   RPA √(Δ(Δ − J))        (A − B = Δ)
///   option:   TDA Δ − J,     RPA Δ − J              (B = 0)
/// ```
///
/// The g-xTB exchange is damped at long range, so `J` vanishes faster than
/// `1/R` and the four values meet at `Δ`.
#[test]
fn a_charge_transfer_state_has_the_whole_attraction_in_tda_and_rpa() {
    let pair = |distance: f64| {
        molecule(
            &[
                (7, [0.0, 0.0, 0.0]),
                (1, [0.94, 0.0, -0.38]),
                (1, [-0.47, 0.814, -0.38]),
                (1, [-0.47, -0.814, -0.38]),
                (9, [-0.70, 0.0, distance]),
                (9, [0.70, 0.0, distance]),
            ],
            0,
            1,
        )
    };
    let mut previous = f64::INFINITY;
    for distance in [6.0, 8.0, 12.0, 40.0] {
        let molecule = pair(distance);
        for spin in SPINS {
            let energy = |method: TdMethod, whole: bool| -> f64 {
                let mut options = td(method, spin, 6);
                options.include_antisym_exchange = whole;
                let result = solve(&molecule, &options);
                let highest = result.n_occupied - 1;
                let state = result
                    .states
                    .iter()
                    .find(|state| {
                        let leading = &state.dominant[0];
                        (leading.from, leading.to) == (highest, highest + 1)
                    })
                    .expect("the charge-transfer state");
                assert!(state.dominant[0].amplitude.abs() > 0.99);
                state.omega
            };
            let [tda, whole_tda] = [false, true].map(|whole| energy(TdMethod::Tda, whole));
            let [rpa, whole_rpa] = [false, true].map(|whole| energy(TdMethod::Rpa, whole));
            let (attraction, gap) = (2.0 * (tda - whole_tda), 2.0 * tda - whole_tda);
            let pairing = (whole_rpa - whole_tda).abs();
            let casida = (rpa * rpa - gap * whole_tda).abs();
            println!(
                "R {distance:4} {spin:?}: attraction {attraction:.6} Eh, RPA − TDA {pairing:.2e}, \
                 default RPA {casida:.2e}"
            );
            assert!(pairing < 1.0e-5 && casida < 1.0e-5);
            if spin == TdSpin::Singlet {
                assert!(attraction < previous);
                previous = attraction;
            }
            assert_eq!(attraction > 1.0e-2, distance < 20.0, "{attraction}");
        }
    }
    assert!(previous < 1.0e-5);
}

/// `α_xy = Σ_n 2 μ_x μ_y / ω_n` over the complete RPA spectrum, and
/// `⟨X+Y|X−Y⟩ = 1` for every state.
#[test]
fn the_complete_rpa_spectrum_sums_to_the_unchanged_static_polarizability() {
    let calculator = calculator();
    for (name, molecule) in [
        ("formaldehyde", molecule(&FORMALDEHYDE, 0, 1)),
        ("cation", cation()),
    ] {
        let mut options = scf();
        options.include_derivative_buffers = true;
        let reference = static_polarizability(&calculator, &molecule, &options).unwrap();
        let scale = reference
            .tensor
            .iter()
            .flatten()
            .fold(0.0_f64, |m, v| m.max(v.abs()));
        let result = solve(&molecule, &td(TdMethod::Rpa, TdSpin::Singlet, ALL));
        let dimension = result.n_occupied * result.n_virtual
            + result.n_occupied_beta.unwrap_or(0) * result.n_virtual_beta.unwrap_or(0);
        assert_eq!(result.states.len(), dimension, "{name}");
        let mut difference = 0.0_f64;
        for x in 0..3 {
            for y in 0..3 {
                let sum: f64 = result
                    .states
                    .iter()
                    .map(|s| 2.0 * s.transition_dipole[x] * s.transition_dipole[y] / s.omega)
                    .sum();
                difference = difference.max((sum - reference.tensor[x][y]).abs());
            }
        }
        let metric = result
            .states
            .iter()
            .map(|state| {
                let product: f64 = state
                    .amplitudes
                    .iter()
                    .zip(&state.velocity_amplitudes)
                    .map(|(p, m)| p * m)
                    .sum();
                (product - 1.0).abs()
            })
            .fold(0.0, f64::max);
        println!("{name}: sum over states {difference:.3e} of {scale:.3}, metric {metric:.3e}");
        assert!(difference < 1.0e-7 * scale, "{name}: {difference:e}");
        assert!(metric < 1.0e-9, "{name}: {metric:e}");
    }
}

/// Benzene has 225 occupied–virtual pairs and degenerate roots. A request for
/// a few states runs the iterative solvers, and a request for all of them the
/// complete diagonalization.
#[test]
fn a_few_states_are_the_lowest_of_the_complete_spectrum() {
    let molecule = benzene();
    for method in METHODS {
        for spin in SPINS {
            let few = energies(&solve(&molecule, &td(method, spin, 8)));
            let all = energies(&solve(&molecule, &td(method, spin, ALL)));
            assert!(all.len() > 200);
            let difference = largest_difference(&few, &all[..few.len()]);
            println!(
                "{method:?} {spin:?}: {difference:.3e}, lowest {:.6}",
                few[0]
            );
            assert!(
                difference < 1.0e-7,
                "{method:?} {spin:?}: {few:?} {:?}",
                &all[..8]
            );
        }
    }
}

#[test]
fn the_unrestricted_solver_gives_the_union_of_singlets_and_triplets() {
    let calculator = calculator();
    let molecule = molecule(&FORMALDEHYDE, 0, 1);
    let mut unrestricted = scf();
    unrestricted.force_unrestricted = true;
    for method in METHODS {
        let mut union: Vec<f64> = SPINS
            .iter()
            .flat_map(|&spin| energies(&solve(&molecule, &td(method, spin, ALL))))
            .collect();
        union.sort_by(f64::total_cmp);
        let options = td(method, TdSpin::Singlet, ALL);
        let open = excitations(&calculator, &molecule, &unrestricted, &options).unwrap();
        assert!(open.unrestricted);
        let difference = largest_difference(&energies(&open), &union);
        println!(
            "{method:?}: union {difference:.3e} over {} states",
            union.len()
        );
        assert!(difference < 1.0e-7, "{method:?}: {difference:e}");
    }
}

#[test]
fn the_energies_and_strengths_follow_rigid_motions_and_atom_order() {
    let moved = |multiplicity: u8, charge: i32| {
        let axis = [2.0_f64 / 7.0, 3.0 / 7.0, 6.0 / 7.0];
        let (sin, cos) = 1.1_f64.sin_cos();
        let mut atoms: Vec<(u8, [f64; 3])> = FORMALDEHYDE
            .iter()
            .map(|&(z, r)| {
                let cross = [
                    axis[1] * r[2] - axis[2] * r[1],
                    axis[2] * r[0] - axis[0] * r[2],
                    axis[0] * r[1] - axis[1] * r[0],
                ];
                let along: f64 = axis.iter().zip(&r).map(|(a, b)| a * b).sum();
                let shift = [1.7, -0.9, 2.3];
                let position = std::array::from_fn(|k| {
                    cos * r[k] + sin * cross[k] + (1.0 - cos) * along * axis[k] + shift[k]
                });
                (z, position)
            })
            .collect();
        atoms.reverse();
        molecule(&atoms, charge, multiplicity)
    };
    for (charge, multiplicity) in [(0, 1), (1, 2)] {
        for method in METHODS {
            let options = td(method, TdSpin::Singlet, 6);
            let here = solve(&molecule(&FORMALDEHYDE, charge, multiplicity), &options);
            let there = solve(&moved(multiplicity, charge), &options);
            let energy = largest_difference(&energies(&here), &energies(&there));
            let strengths = |result: &TdResult| -> Vec<f64> {
                result
                    .states
                    .iter()
                    .flat_map(|s| [s.oscillator_strength, s.oscillator_strength_velocity])
                    .collect()
            };
            let strength = largest_difference(&strengths(&here), &strengths(&there));
            println!("{charge:+} {method:?}: energy {energy:.3e}, strength {strength:.3e}");
            assert!(energy < 1.0e-8 && strength < 1.0e-6);
        }
    }
}

/// The option changes the energies, and only when it is asked for.
#[test]
fn the_default_is_the_symmetric_kernel() {
    assert!(!TdOptions::default().include_antisym_exchange);
    let molecule = molecule(&FORMALDEHYDE, 0, 1);
    for method in METHODS {
        for spin in SPINS {
            let mut options = td(method, spin, 4);
            let whole = energies(&solve(&molecule, &options));
            options.include_antisym_exchange = false;
            let default = energies(&solve(&molecule, &options));
            println!("{method:?} {spin:?}: {default:.5?} -> {whole:.5?}");
            assert!(largest_difference(&whole, &default) > 1.0e-3);
        }
    }
}

#[test]
fn the_gradient_refuses_the_option() {
    for method in METHODS {
        let error = excited_state_gradient(
            &calculator(),
            &molecule(&FORMALDEHYDE, 0, 1),
            &scf(),
            &td(method, TdSpin::Singlet, 2),
            0,
        )
        .unwrap_err()
        .to_string();
        assert!(error.contains("antisym"), "{error}");
    }
}
