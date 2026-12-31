// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! An open-shell molecule with a degenerate shell in a weak uniform electric
//! field (`response::degenerate_shell`).
//!
//! Before the fix, the SCF entry left both the settling of the shell and
//! the retry of a non-converging SCF with a direct minimiser to field-free
//! runs. In a field of 1e-4 a.u., CH3O distorted by 0.01 and 0.03 Angstrom
//! stopped after 500 cycles of the default mixer, although every named mixer
//! converged in a few, and at the symmetric geometry with the field along the
//! threefold axis the state depended on the mixer by 3.2e-7 Eh.
//!
//! What these tests hold the code to, for every pair of three distortions
//! (0, 0.01 and 0.03 Angstrom) and three field directions (along the
//! threefold axis, across it, and oblique):
//! - the SCF converges with the default options;
//! - its energy is not above the lowest of the states that four mixers reach
//!   without the settling step;
//! - it is the same in two orientations of the molecule with the field
//!   turned along with it.
use gxtb_rs::accel::MixerKind;
use gxtb_rs::molecule::{Atom, Molecule};
use gxtb_rs::{GeneratedScfOptions, GxtbCalculator, ParameterStore};

const ANGSTROM: f64 = 1.0 / 0.529177210544;
const FIELD: f64 = 1.0e-4;
/// Energies of tightly converged states agree to this (Eh).
const SAME: f64 = 2.0e-9;

fn calculator() -> GxtbCalculator {
    GxtbCalculator::new(ParameterStore::from_path("data/parameters").expect("parameters"))
}

fn turn(k: usize) -> [[f64; 3]; 3] {
    let q: [f64; 4] = if k == 0 { [1.0, 0.0, 0.0, 0.0] } else { [0.83, 0.31, -0.42, 0.19] };
    let n = q.iter().map(|x| x * x).sum::<f64>().sqrt();
    let [w, x, y, z] = q.map(|v| v / n);
    [
        [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
        [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
        [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
    ]
}

fn apply(r: &[[f64; 3]; 3], v: [f64; 3]) -> [f64; 3] {
    std::array::from_fn(|a| (0..3).map(|b| r[a][b] * v[b]).sum())
}

/// CH3O with the C-O bond along z, distorted by `size` Angstrom, turned by
/// orientation `k`.
fn ch3o(size: f64, k: usize) -> Molecule {
    let (s, c) = (110f64.to_radians().sin(), 110f64.to_radians().cos());
    let mut atoms = vec![(6u8, [0.0, 0.0, 0.0]), (8, [0.0, 0.0, 1.37])];
    atoms.extend((0..3).map(|i| {
        let p = 2.0 * std::f64::consts::PI * f64::from(i) / 3.0;
        (1u8, [1.10 * s * p.cos(), 1.10 * s * p.sin(), 1.10 * c])
    }));
    atoms[2].1[0] += size;
    atoms[3].1[1] -= 0.7 * size;
    atoms[4].1[2] += 0.4 * size;
    let r = turn(k);
    Molecule::with_charge_and_multiplicity(
        atoms
            .iter()
            .map(|&(z, p)| Atom { atomic_number: z, position: apply(&r, p).map(|x| x * ANGSTROM) })
            .collect(),
        0,
        2,
    )
    .expect("CH3O")
}

fn field(direction: [f64; 3], k: usize) -> [f64; 3] {
    let n = direction.iter().map(|x| x * x).sum::<f64>().sqrt();
    apply(&turn(k), direction.map(|x| FIELD * x / n))
}

fn tight(mut options: GeneratedScfOptions) -> GeneratedScfOptions {
    options.scf.energy_tolerance = 1e-12;
    options.scf.density_tolerance = 1e-10;
    options.scf.residual_tolerance = 1e-9;
    options
}

const DISTORTIONS: [f64; 3] = [0.0, 1.0e-2, 3.0e-2];
const DIRECTIONS: [(&str, [f64; 3]); 3] =
    [("along the axis", [0.0, 0.0, 1.0]), ("across it", [1.0, 0.0, 0.0]), ("oblique", [0.3, -0.5, 0.8])];

#[test]
fn a_weak_field_converges_to_the_lowest_state_in_every_orientation() {
    let calculator = calculator();
    let mut failures = Vec::new();
    for size in DISTORTIONS {
        for (name, direction) in DIRECTIONS {
            let reference_options = |mixer: MixerKind| {
                let mut o = tight(GeneratedScfOptions::default());
                o.electric_field = Some(field(direction, 0));
                o.settle_degenerate_shell = false;
                o.scf.mixer = Some(mixer);
                o
            };
            let lowest = [MixerKind::Gdm, MixerKind::Cdiis, MixerKind::AdiisCdiisSoscf]
                .into_iter()
                .filter_map(|m| calculator.generate_scf_state(&ch3o(size, 0), reference_options(m)).ok())
                .map(|s| s.scf.energy_electronic)
                .fold(f64::INFINITY, f64::min);
            assert!(lowest.is_finite(), "d {size}, {name}: no mixer converged");
            let mut energies = Vec::new();
            for k in 0..2 {
                let mut options = tight(GeneratedScfOptions::default());
                options.electric_field = Some(field(direction, k));
                match calculator.generate_scf_state(&ch3o(size, k), options) {
                    Ok(state) => energies.push(state.scf.energy_electronic),
                    Err(error) => failures.push(format!("d {size}, {name}, orientation {k}: {error}")),
                }
            }
            println!("d {size:e} field {name}: lowest of the mixers {lowest:.12}, default {energies:.12?}");
            for (k, e) in energies.iter().enumerate() {
                if *e > lowest + SAME {
                    failures.push(format!(
                        "d {size}, {name}, orientation {k}: {e:.12} lies {:.2e} Eh above the lowest state",
                        e - lowest
                    ));
                }
            }
            if energies.len() == 2 && (energies[0] - energies[1]).abs() > SAME {
                failures.push(format!(
                    "d {size}, {name}: the two orientations differ by {:.2e} Eh",
                    energies[0] - energies[1]
                ));
            }
        }
    }
    assert!(failures.is_empty(), "{failures:#?}");
}
