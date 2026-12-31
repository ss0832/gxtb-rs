// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Excitations with diffuse functions: limits with a known answer, the sum
//! rule that ties them to the static polarizability, the per-shell shifts and
//! their derivatives, symmetries and refusals. No reference energies are used.

use gxtb_rs::response::diffuse::{
    DiffuseExcitations, DiffuseOptions, DiffuseOrbital, DiffuseShellLabel, ExcitationShifts,
    diffuse_excitations, diffuse_polarizability,
};
use gxtb_rs::response::{TdMethod, TdOptions, TdSpin, excitations};
use gxtb_rs::{Atom, GeneratedScfOptions, GxtbCalculator, Molecule, ParameterStore};

/// More states than any space here has.
const ALL: usize = 1_000_000;
const METHODS: [TdMethod; 2] = [TdMethod::Tda, TdMethod::Rpa];
const SPINS: [TdSpin; 2] = [TdSpin::Singlet, TdSpin::Triplet];

fn calculator() -> GxtbCalculator {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/data/parameters");
    GxtbCalculator::new(ParameterStore::from_path(path).expect("parameters"))
}

fn tight() -> GeneratedScfOptions {
    let mut options = GeneratedScfOptions::default();
    options.scf.energy_tolerance = 1e-12;
    options.scf.density_tolerance = 1e-10;
    options.scf.residual_tolerance = 1e-10;
    options.scc_charge_tolerance = 1e-12;
    options
}

type Atoms = Vec<(u8, [f64; 3])>;

fn molecule(atoms: &[(u8, [f64; 3])]) -> Molecule {
    ion(atoms, 0)
}

fn ion(atoms: &[(u8, [f64; 3])], charge: i32) -> Molecule {
    let atoms = atoms
        .iter()
        .map(|&(atomic_number, position)| Atom {
            atomic_number,
            position: position.map(|x| x / 0.529177210544),
        })
        .collect();
    Molecule::new(atoms, charge).expect("molecule")
}

/// All four elements, no symmetry.
fn formamide() -> Atoms {
    vec![
        (6, [0.02, 0.01, 0.05]),
        (8, [1.21, -0.03, 0.0]),
        (7, [-0.68, 1.18, -0.04]),
        (1, [-0.58, -0.94, 0.1]),
        (1, [-1.69, 1.2, 0.12]),
        (1, [-0.18, 2.05, -0.15]),
    ]
}

fn water() -> Atoms {
    vec![
        (8, [0.0, 0.0, 0.0]),
        (1, [0.757, 0.0, 0.587]),
        (1, [-0.757, 0.0, 0.587]),
    ]
}

fn benzene() -> Atoms {
    (0..6)
        .flat_map(|k| {
            let (sin, cos) = (k as f64 * std::f64::consts::FRAC_PI_3).sin_cos();
            [
                (6, [1.395 * cos, 1.395 * sin, 0.0]),
                (1, [2.48 * cos, 2.48 * sin, 0.0]),
            ]
        })
        .collect()
}

fn td(method: TdMethod, spin: TdSpin, n_states: usize, whole: bool) -> TdOptions {
    TdOptions {
        n_states,
        method,
        spin,
        tolerance: 1.0e-9,
        max_iterations: 300,
        include_antisym_exchange: whole,
    }
}

fn solve(
    atoms: &[(u8, [f64; 3])],
    td: &TdOptions,
    shifts: Option<&ExcitationShifts>,
) -> DiffuseExcitations {
    diffuse_excitations(
        &calculator(),
        &molecule(atoms),
        &tight(),
        &DiffuseOptions::default(),
        td,
        shifts,
    )
    .expect("excitations")
}

fn energies(result: &DiffuseExcitations) -> Vec<f64> {
    result.states.iter().map(|state| state.omega).collect()
}

fn largest(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f64::max)
}

/// Every combination of method, spin and exchange.
fn models() -> impl Iterator<Item = (TdMethod, TdSpin, bool)> {
    METHODS.into_iter().flat_map(|method| {
        SPINS
            .into_iter()
            .flat_map(move |spin| [false, true].map(|whole| (method, spin, whole)))
    })
}

#[test]
fn without_added_functions_the_states_are_those_of_g_xtb() {
    let mut options = DiffuseOptions::default();
    for element in options.parameters.elements.values_mut() {
        element.shells.clear();
    }
    options.parameters.parent_coulomb = 0.0;
    let (calculator, system) = (calculator(), molecule(&formamide()));
    for (method, spin, whole) in models() {
        let request = td(method, spin, 12, whole);
        let ours =
            diffuse_excitations(&calculator, &system, &tight(), &options, &request, None).unwrap();
        let reference = excitations(&calculator, &system, &tight(), &request).unwrap();
        assert_eq!(ours.added_functions, 0);
        let energy = largest(
            &energies(&ours),
            &reference.states.iter().map(|s| s.omega).collect::<Vec<_>>(),
        );
        let strength = largest(
            &ours
                .states
                .iter()
                .map(|s| s.oscillator_strength)
                .collect::<Vec<_>>(),
            &reference
                .states
                .iter()
                .map(|s| s.oscillator_strength)
                .collect::<Vec<_>>(),
        );
        println!("{method:?} {spin:?} {whole}: energy {energy:.2e}, strength {strength:.2e}");
        assert!(energy < 1e-9 && strength < 1e-7);
        assert!(ours.states.iter().all(|s| s.added_fraction == 0.0));
    }
}

/// `α_xy = Σ_n 2 μ_x μ_y / ω_n` over all RPA singlets, for both exchanges, two
/// neutral molecules and an ion with threefold degenerate states.
#[test]
fn the_rpa_states_sum_to_the_diffuse_polarizability() {
    let a = 0.59;
    let ammonium = vec![
        (7, [0.0; 3]),
        (1, [a, a, a]),
        (1, [a, -a, -a]),
        (1, [-a, a, -a]),
        (1, [-a, -a, a]),
    ];
    for (atoms, charge) in [(water(), 0), (formamide(), 0), (ammonium, 1)] {
        let system = ion(&atoms, charge);
        let reference =
            diffuse_polarizability(&calculator(), &system, &tight(), &DiffuseOptions::default())
                .unwrap();
        for whole in [false, true] {
            let result = diffuse_excitations(
                &calculator(),
                &system,
                &tight(),
                &DiffuseOptions::default(),
                &td(TdMethod::Rpa, TdSpin::Singlet, ALL, whole),
                None,
            )
            .expect("excitations");
            assert_eq!(
                result.states.len(),
                result.n_occupied
                    * (result.n_virtual + result.added_functions - result.dropped_functions)
            );
            let mut worst = 0.0_f64;
            for x in 0..3 {
                for y in 0..3 {
                    let sum: f64 = result
                        .states
                        .iter()
                        .map(|s| 2.0 * s.transition_dipole[x] * s.transition_dipole[y] / s.omega)
                        .sum();
                    worst = worst.max((sum - reference.tensor[x][y]).abs());
                }
            }
            println!("{} atoms, {whole}: {worst:.2e}", atoms.len());
            assert!(worst < 1e-6);
        }
    }
}

/// Stored network weights on the ground state: without added functions the
/// states are those of `excitations` with the same weights, and with them the
/// sum over states is the polarizability with the same weights. One model has
/// parameter shifts alone, the other a density head as well.
#[test]
fn stored_network_weights_change_the_ground_state_under_the_excitations() {
    let (calculator, system) = (calculator(), molecule(&water()));
    let mut empty = DiffuseOptions::default();
    for element in empty.parameters.elements.values_mut() {
        element.shells.clear();
    }
    empty.parameters.parent_coulomb = 0.0;
    let full = DiffuseOptions::default();
    for file in ["mace-v003", "density-v008"] {
        let path = format!(
            "{}/tests/fixtures/nn/{file}.gxnn",
            env!("CARGO_MANIFEST_DIR")
        );
        let model = gxtb_rs::nn::load_model(&path).expect("weights");
        let mut options = tight();
        gxtb_rs::nn::install_shifts(&model, &system, &mut options).expect("shifts");
        let run = |options: &GeneratedScfOptions, diffuse: &DiffuseOptions, request: &TdOptions| {
            diffuse_excitations(&calculator, &system, options, diffuse, request, None)
                .expect("excitations")
        };
        for (method, spin, whole) in models() {
            let request = td(method, spin, 6, whole);
            let ours = energies(&run(&options, &empty, &request));
            let reference = excitations(&calculator, &system, &options, &request).unwrap();
            let reference: Vec<f64> = reference.states.iter().map(|s| s.omega).collect();
            let plain = energies(&run(&tight(), &empty, &request));
            let (error, moved) = (largest(&ours, &reference), largest(&ours, &plain));
            println!("{file} {method:?} {spin:?} {whole}: {error:.2e}, moved by {moved:.2e}");
            assert!(error < 1e-9 && moved > 1e-5);
        }
        let alpha = diffuse_polarizability(&calculator, &system, &options, &full).unwrap();
        let states = run(
            &options,
            &full,
            &td(TdMethod::Rpa, TdSpin::Singlet, ALL, true),
        )
        .states;
        for x in 0..3 {
            for y in 0..3 {
                let sum: f64 = states
                    .iter()
                    .map(|s| 2.0 * s.transition_dipole[x] * s.transition_dipole[y] / s.omega)
                    .sum();
                assert!((sum - alpha.tensor[x][y]).abs() < 1e-6);
            }
        }
    }
}

/// The iterations against the complete diagonalization.
#[test]
fn a_few_states_are_the_lowest_of_the_complete_spectrum() {
    for atoms in [formamide(), benzene()] {
        for (method, spin, whole) in models() {
            // The complete spectrum of benzene is checked once for each method.
            if atoms.len() > 6 && (spin == TdSpin::Triplet || !whole) {
                continue;
            }
            let few = energies(&solve(&atoms, &td(method, spin, 6, whole), None));
            let all = energies(&solve(&atoms, &td(method, spin, ALL, whole), None));
            let difference = largest(&few, &all[..6]);
            println!(
                "{} {method:?} {spin:?} {whole}: {difference:.2e} of {} states, {:.4?}",
                atoms.len(),
                all.len(),
                &all[..3]
            );
            assert!(difference < 1e-8);
        }
    }
}

fn patterned(count: usize, scale: f64, seed: f64) -> Vec<f64> {
    (0..count)
        .map(|k| scale * ((k as f64 + 1.0) * seed).sin())
        .collect()
}

/// Shells of formamide in the parent basis and in the added space.
fn formamide_shells() -> (usize, usize) {
    let result = solve(
        &formamide(),
        &td(TdMethod::Tda, TdSpin::Singlet, 1, false),
        None,
    );
    let labels = |shells: &[DiffuseShellLabel]| -> Vec<(usize, usize)> {
        shells
            .iter()
            .map(|s| (s.atom, s.angular_momentum))
            .collect()
    };
    let expected = |heavy: usize, hydrogen: usize| -> Vec<(usize, usize)> {
        (0..6)
            .flat_map(|atom| (0..if atom < 3 { heavy } else { hydrogen }).map(move |l| (atom, l)))
            .collect()
    };
    assert_eq!(labels(&result.parent_shells), expected(2, 1));
    assert_eq!(labels(&result.added_shells), expected(3, 2));
    (result.parent_shells.len(), result.added_shells.len())
}

/// A shift that is the same for every shell moves the levels rigidly. With
/// `w` on the particle and `u` on the hole, each TDA energy moves by `w − u`.
#[test]
fn a_uniform_level_shift_moves_every_tda_state_by_the_same_energy() {
    let (parent, added) = formamide_shells();
    let shifts = ExcitationShifts {
        particle: vec![0.03; parent],
        added: vec![0.03; added],
        hole: vec![-0.02; parent],
        ..Default::default()
    };
    for spin in SPINS {
        for whole in [false, true] {
            let request = td(TdMethod::Tda, spin, 10, whole);
            let before = energies(&solve(&formamide(), &request, None));
            let after = energies(&solve(&formamide(), &request, Some(&shifts)));
            let moved: Vec<f64> = before.iter().map(|omega| omega + 0.05).collect();
            let error = largest(&after, &moved);
            println!("{spin:?} {whole}: {error:.2e}");
            assert!(error < 1e-9);
        }
    }
}

/// Shifts of the added shells with mixed signs move no TDA level by more than
/// the largest of them, although the added functions are almost dependent.
#[test]
fn added_shifts_move_no_state_by_more_than_the_largest() {
    let (_, added) = formamide_shells();
    for scale in [0.001, 0.05, 0.3] {
        let shifts = ExcitationShifts {
            added: patterned(added, scale, 2.7),
            ..Default::default()
        };
        let bound = shifts.added.iter().fold(0.0_f64, |m, w| m.max(w.abs()));
        for spin in SPINS {
            let request = td(TdMethod::Tda, spin, ALL, true);
            let before = energies(&solve(&formamide(), &request, None));
            let after = energies(&solve(&formamide(), &request, Some(&shifts)));
            let moved = largest(&before, &after);
            println!("{spin:?} {scale}: {moved:.3e} of {bound:.3e}");
            assert!(moved > 0.1 * bound && moved <= bound + 1e-9);
        }
    }
}

/// Zero shifts and no shifts are the same model, and the interaction shifts
/// of one spin do not touch the other.
#[test]
fn shifts_act_only_where_they_belong() {
    let (parent, added) = formamide_shells();
    let zeros = ExcitationShifts {
        particle: vec![0.0; parent],
        hole: vec![0.0; parent],
        added: vec![0.0; added],
        singlet: vec![0.0; parent],
        triplet: vec![0.0; parent],
    };
    for (method, spin, whole) in models() {
        let request = td(method, spin, 5, whole);
        let plain = energies(&solve(&formamide(), &request, None));
        assert!(
            largest(
                &plain,
                &energies(&solve(&formamide(), &request, Some(&zeros)))
            ) < 1e-12
        );
        let mut other = zeros.clone();
        let mut own = zeros.clone();
        let values = vec![0.1; parent];
        match spin {
            TdSpin::Singlet => (own.singlet, other.triplet) = (values.clone(), values),
            TdSpin::Triplet => (own.triplet, other.singlet) = (values.clone(), values),
        }
        assert!(
            largest(
                &plain,
                &energies(&solve(&formamide(), &request, Some(&other)))
            ) < 1e-12
        );
        assert!(
            largest(
                &plain,
                &energies(&solve(&formamide(), &request, Some(&own)))
            ) > 1e-5
        );
    }
}

/// Five-point difference.
fn slope(at: impl Fn(f64) -> Vec<f64>) -> Vec<f64> {
    let step = 2e-4;
    let [a, b, c, d] = [-2.0, -1.0, 1.0, 2.0].map(|k| at(k * step));
    (0..a.len())
        .map(|k| (a[k] - 8.0 * b[k] + 8.0 * c[k] - d[k]) / (12.0 * step))
        .collect()
}

/// Every list of derivatives against differences, for every model, at shifts
/// that are not zero.
#[test]
fn the_shift_derivatives_match_differences() {
    let (parent, added) = formamide_shells();
    let base = ExcitationShifts {
        particle: patterned(parent, 0.02, 1.3),
        hole: patterned(parent, 0.02, 2.1),
        added: patterned(added, 0.02, 0.7),
        singlet: patterned(parent, 0.1, 1.9),
        triplet: patterned(parent, 0.1, 0.9),
    };
    type List = fn(&mut ExcitationShifts) -> &mut Vec<f64>;
    let lists: [(&str, List); 5] = [
        ("particle", |s| &mut s.particle),
        ("hole", |s| &mut s.hole),
        ("added", |s| &mut s.added),
        ("singlet", |s| &mut s.singlet),
        ("triplet", |s| &mut s.triplet),
    ];
    let mut worst = 0.0_f64;
    for (method, spin, whole) in models() {
        let request = td(method, spin, 4, whole);
        let analytic = solve(&formamide(), &request, Some(&base));
        for (name, list) in lists {
            // One direction that touches every shell with its own weight.
            let count = list(&mut base.clone()).len();
            let direction = patterned(count, 1.0, 2.7);
            let expected = slope(|scale| {
                let mut moved = base.clone();
                for (value, d) in list(&mut moved).iter_mut().zip(&direction) {
                    *value += scale * d;
                }
                energies(&solve(&formamide(), &request, Some(&moved)))
            });
            for (root, state) in analytic.states.iter().enumerate() {
                let expected = expected[root];
                let mut derivatives = state.shift_derivatives.clone();
                let value: f64 = list(&mut derivatives)
                    .iter()
                    .zip(&direction)
                    .map(|(g, d)| g * d)
                    .sum();
                assert_eq!(list(&mut derivatives).len(), count, "{name}");
                worst = worst.max((value - expected).abs());
                assert!(
                    (value - expected).abs() < 1e-6,
                    "{method:?} {spin:?} {whole} {name} root {root}: {value} {expected}"
                );
            }
        }
    }
    println!("shift derivatives: {worst:.2e}");
}

/// Per shell, not only along one direction.
#[test]
fn each_shift_derivative_belongs_to_its_shell() {
    let (parent, added) = formamide_shells();
    let request = td(TdMethod::Rpa, TdSpin::Singlet, 2, true);
    let analytic = solve(&formamide(), &request, None);
    let mut seen = 0.0_f64;
    for shell in 0..parent.max(added) {
        for (on_added, count) in [(false, parent), (true, added)] {
            if shell >= count {
                continue;
            }
            let expected = slope(|value| {
                let mut values = vec![0.0; count];
                values[shell] = value;
                let shifts = if on_added {
                    ExcitationShifts {
                        added: values,
                        ..Default::default()
                    }
                } else {
                    ExcitationShifts {
                        particle: values,
                        ..Default::default()
                    }
                };
                energies(&solve(&formamide(), &request, Some(&shifts)))
            })[0];
            let derivatives = &analytic.states[0].shift_derivatives;
            let value = if on_added {
                derivatives.added[shell]
            } else {
                derivatives.particle[shell]
            };
            seen = seen.max(value.abs());
            assert!(
                (value - expected).abs() < 1e-6,
                "{on_added} {shell}: {value} {expected}"
            );
        }
    }
    assert!(seen > 0.05);
}

/// The particle and hole each hold one electron: the derivatives add to
/// `⟨X²⟩ = 1` in TDA, to the same number for particle and hole in RPA.
#[test]
fn the_level_derivatives_count_one_electron_and_one_hole() {
    for (method, spin, whole) in models() {
        for state in solve(&formamide(), &td(method, spin, 6, whole), None).states {
            let d = &state.shift_derivatives;
            let sum = |values: &[f64]| values.iter().sum::<f64>();
            let particle = sum(&d.particle) + sum(&d.added);
            assert!((particle + sum(&d.hole)).abs() < 1e-10);
            if method == TdMethod::Tda {
                assert!((particle - 1.0).abs() < 1e-10);
                assert!((sum(&d.added) - state.added_fraction).abs() < 1e-10);
                let bounds = -1e-12..1.0 + 1e-12;
                assert!(d.added.iter().all(|share| bounds.contains(share)));
            } else {
                assert!(particle > 1.0 - 1e-10);
            }
        }
    }
}

#[test]
fn rigid_motions_and_atom_order_change_nothing() {
    let (sin, cos) = 0.8_f64.sin_cos();
    let mut moved: Atoms = formamide()
        .into_iter()
        .map(|(z, [x, y, w])| {
            let (x, y) = (cos * x - sin * y, sin * x + cos * y);
            let (y, w) = (cos * y - sin * w, sin * y + cos * w);
            (z, [x + 3.0, y - 2.0, w + 5.0])
        })
        .collect();
    moved.reverse();
    for (method, spin, whole) in models() {
        let request = td(method, spin, 6, whole);
        let (here, there) = (
            solve(&formamide(), &request, None),
            solve(&moved, &request, None),
        );
        assert!(largest(&energies(&here), &energies(&there)) < 1e-8);
        for (a, b) in here.states.iter().zip(&there.states) {
            assert!((a.oscillator_strength - b.oscillator_strength).abs() < 1e-6);
            assert!((a.added_fraction - b.added_fraction).abs() < 1e-6);
        }
    }
}

/// Two molecules far apart keep the states of each.
#[test]
fn distant_molecules_keep_their_states() {
    let mut pair = water();
    pair.extend(
        water()
            .into_iter()
            .map(|(z, [x, y, w])| (z, [x, y + 60.0, w])),
    );
    for (method, spin, whole) in models() {
        let one = energies(&solve(&water(), &td(method, spin, 3, whole), None));
        let two = energies(&solve(&pair, &td(method, spin, 12, whole), None));
        // Transitions between the molecules stand between the local ones.
        for omega in &one {
            let near = two
                .iter()
                .filter(|other| (*other - omega).abs() < 2e-4)
                .count();
            assert!(near >= 2, "{method:?} {spin:?} {whole} {omega}: {two:?}");
        }
    }
}

#[test]
fn the_orbitals_of_a_transition_have_global_numbers() {
    let result = solve(
        &water(),
        &td(TdMethod::Tda, TdSpin::Singlet, ALL, false),
        None,
    );
    let mut kinds = [false; 2];
    for state in &result.states {
        assert!(state.added_fraction > -1e-12 && state.added_fraction < 1.0 + 1e-12);
        for transition in &state.dominant {
            assert!(transition.from < result.n_occupied);
            match transition.to {
                DiffuseOrbital::Parent(index) => {
                    kinds[0] = true;
                    assert!(index >= result.n_occupied);
                    assert!(index < result.n_occupied + result.n_virtual);
                }
                DiffuseOrbital::Added(index) => {
                    kinds[1] = true;
                    assert!(index < result.added_functions - result.dropped_functions);
                }
            }
        }
    }
    assert_eq!(kinds, [true, true]);
}

#[test]
fn requests_outside_the_model_are_refused_by_name() {
    let (calculator, system) = (calculator(), molecule(&water()));
    let run = |options: &DiffuseOptions, request: &TdOptions, shifts: ExcitationShifts| {
        diffuse_excitations(
            &calculator,
            &system,
            &tight(),
            options,
            request,
            Some(&shifts),
        )
        .expect_err("refused")
        .to_string()
    };
    let request = td(TdMethod::Tda, TdSpin::Singlet, 3, false);
    let options = DiffuseOptions::default();
    let none = ExcitationShifts::default;
    let zero_states = td(TdMethod::Tda, TdSpin::Singlet, 0, false);
    assert!(run(&options, &zero_states, none()).contains("at least one state"));
    for name in ["particle", "hole", "added", "singlet", "triplet"] {
        for (values, message) in [(vec![0.0; 99], "99 numbers"), (vec![f64::NAN; 4], "")] {
            let mut shifts = none();
            *match name {
                "particle" => &mut shifts.particle,
                "hole" => &mut shifts.hole,
                "added" => &mut shifts.added,
                "singlet" => &mut shifts.singlet,
                _ => &mut shifts.triplet,
            } = values;
            let error = run(&options, &request, shifts);
            assert!(error.contains(name) && error.contains(message), "{error}");
        }
    }
    let small = DiffuseOptions {
        memory_limit_bytes: Some(1000),
        ..Default::default()
    };
    assert!(run(&small, &request, none()).contains("memory"));
    let mut hot = tight();
    hot.scf.electronic_kt = Some(0.01);
    let error = diffuse_excitations(&calculator, &system, &hot, &options, &request, None)
        .expect_err("refused")
        .to_string();
    assert!(error.contains("electronic temperature"), "{error}");
}
