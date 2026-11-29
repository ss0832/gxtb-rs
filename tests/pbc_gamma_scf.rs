// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Γ-point periodic SCF gates (periodic/THEORY.md §9).
//!
//! No oracle exists for periodic g-xTB; these are the internal-consistency
//! gates: the big-box molecular limit (every periodized term must reduce to
//! the molecular code exactly) and a compact-crystal sanity run.

use gxtb_rs::molecule::{Atom, Molecule};
use gxtb_rs::periodic::Lattice;
use gxtb_rs::{GeneratedScfOptions, GxtbCalculator, ParameterStore};

fn periodic_options() -> GeneratedScfOptions {
    let mut options = GeneratedScfOptions::default();
    // Energy-only until the PBC force phase; AES/H0-anisotropy land with the
    // multipole-Ewald phase (both are ZERO at high-symmetry sites anyway).
    options.include_derivative_buffers = false;
    options.include_aes = false;
    options.include_h0_anisotropy = false;
    options
}

fn water() -> Molecule {
    Molecule::new(
        vec![
            Atom {
                atomic_number: 8,
                position: [0.0, 0.0, -0.143225],
            },
            Atom {
                atomic_number: 1,
                position: [0.0, 1.489554, 1.136548],
            },
            Atom {
                atomic_number: 1,
                position: [0.0, -1.489554, 1.136548],
            },
        ],
        0,
    )
    .expect("water")
}

fn methane() -> Molecule {
    let d = 1.18;
    Molecule::new(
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
                position: [-d, -d, d],
            },
            Atom {
                atomic_number: 1,
                position: [-d, d, -d],
            },
            Atom {
                atomic_number: 1,
                position: [d, -d, -d],
            },
        ],
        0,
    )
    .expect("methane")
}

fn scf_energy_and_charges(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    options: &GeneratedScfOptions,
) -> (f64, Vec<f64>) {
    let state = calculator
        .generate_scf_state(molecule, options.clone())
        .expect("SCF");
    let result = calculator
        .calculate(molecule, &state.electronic_state)
        .expect("energy");
    let charges = state
        .electronic_state
        .atomic_charges
        .clone()
        .expect("charges");
    (result.energy.total(), charges)
}

/// Gate 4 (end-to-end molecular limit): a big-box Γ-point periodic SCF must
/// reproduce the molecular SCF. A NONPOLAR molecule (CH4) converges to the
/// gas phase essentially exactly (leading image coupling is
/// quadrupole–lattice, ~1/L⁵); a POLAR molecule (water) retains the genuine
/// dipole–image-lattice electrostatics, which must vanish as ~1/L³ — the
/// scaling is asserted to distinguish physics from bugs.
#[test]
fn periodic_gamma_scf_molecular_limit() {
    let store = ParameterStore::from_path("data/parameters").expect("parameters");
    let calculator = GxtbCalculator::new(store);
    let options = periodic_options();

    // Nonpolar: tight gate.
    let ch4 = methane();
    let (molecular_energy, molecular_charges) = scf_energy_and_charges(&calculator, &ch4, &options);
    let boxed_ch4 = methane().with_cell(
        Lattice::new([[250.0, 0.0, 0.0], [0.0, 250.0, 0.0], [0.0, 0.0, 250.0]]).expect("box"),
    );
    let (periodic_energy, periodic_charges) =
        scf_energy_and_charges(&calculator, &boxed_ch4, &options);
    let delta = (periodic_energy - molecular_energy).abs();
    assert!(
        delta < 1.0e-8,
        "CH4 molecular-limit total energy: periodic {periodic_energy} vs molecular \
         {molecular_energy} (Δ {delta:.3e})"
    );
    for (index, (a, b)) in molecular_charges
        .iter()
        .zip(periodic_charges.iter())
        .enumerate()
    {
        assert!(
            (a - b).abs() < 1.0e-8,
            "CH4 molecular-limit charge at atom {index}: {b} vs {a}"
        );
    }

    // Polar: the residual is the dipole–image-lattice energy, ~1/L³.
    let (water_energy, _) = scf_energy_and_charges(&calculator, &water(), &options);
    let mut deltas = Vec::new();
    for l in [250.0, 400.0] {
        let boxed = water()
            .with_cell(Lattice::new([[l, 0.0, 0.0], [0.0, l, 0.0], [0.0, 0.0, l]]).expect("box"));
        let (energy, _) = scf_energy_and_charges(&calculator, &boxed, &options);
        deltas.push((energy - water_energy).abs());
    }
    // (250/400)³ ≈ 0.244; allow slack for subleading orders.
    assert!(
        deltas[1] < 0.5 * deltas[0],
        "water finite-size residual does not decay like a dipole-lattice term: \
         Δ(250) = {:.3e}, Δ(400) = {:.3e}",
        deltas[0],
        deltas[1]
    );
    assert!(
        deltas[1] < 5.0e-8,
        "water residual too large at L=400: {:.3e}",
        deltas[1]
    );
}

/// Compact-crystal sanity: the Γ-point SCF on a small periodic water crystal
/// (images genuinely interacting) converges to a finite energy that DIFFERS
/// from the gas-phase molecule, with charge neutrality preserved.
#[test]
fn periodic_gamma_scf_compact_crystal_smoke() {
    let store = ParameterStore::from_path("data/parameters").expect("parameters");
    let calculator = GxtbCalculator::new(store);
    let options = periodic_options();

    let molecule = water();
    let molecular_state = calculator
        .generate_scf_state(&molecule, options.clone())
        .expect("molecular SCF");
    let molecular = calculator
        .calculate(&molecule, &molecular_state.electronic_state)
        .expect("molecular energy");

    let crystal = water().with_cell(
        Lattice::new([[10.0, 0.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 10.0]]).expect("cell"),
    );
    let crystal_state = calculator
        .generate_scf_state(&crystal, options.clone())
        .expect("crystal SCF");
    let crystal_result = calculator
        .calculate(&crystal, &crystal_state.electronic_state)
        .expect("crystal energy");

    let total = crystal_result.energy.total();
    assert!(total.is_finite(), "crystal energy not finite");
    assert!(
        (total - molecular.energy.total()).abs() > 1.0e-6,
        "10-bohr crystal shows no periodic interaction — smoke test vacuous"
    );
    let charges = crystal_state
        .electronic_state
        .atomic_charges
        .as_ref()
        .expect("crystal charges");
    let net: f64 = charges.iter().sum();
    assert!(net.abs() < 1.0e-8, "crystal charge not conserved: {net}");
    for (index, charge) in charges.iter().enumerate() {
        assert!(
            charge.is_finite() && charge.abs() < 2.0,
            "unphysical crystal charge at atom {index}: {charge}"
        );
    }
}
