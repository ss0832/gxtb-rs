// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Periodic AES gates (PBC Phase 6, periodic/THEORY.md §8/§9).
//!
//! The AES multipole electrostatics is the last SCC channel to be
//! periodized (Nymand–Linse Ewald for the conditionally-convergent q–µ and
//! µ–µ/q–Θ channels + short-range damped images + Γ-folded moment blocks).
//! Gates: the big-box molecular limit with AES ON, the Oh symmetry-zero
//! identity on rocksalt (atomic µ/Θ vanish ⇒ AES contributes nothing —
//! THEORY.md gate 8), a compact molecular crystal where AES genuinely acts,
//! and the k-fold SCF identity with AES enabled (the BvK supercell engine
//! consumes the periodic AES unchanged).

use gxtb_rs::molecule::{Atom, Molecule};
use gxtb_rs::periodic::{Lattice, supercell};
use gxtb_rs::{GeneratedScfOptions, GxtbCalculator, ParameterStore};

const ANGSTROM: f64 = 1.889_726_124_626_2;

/// FULL PRODUCTION defaults (AES and H0 anisotropy both ON) — with Phase 6
/// complete, the only periodic restriction left is energy-only.
fn aes_options() -> GeneratedScfOptions {
    let mut options = GeneratedScfOptions::default();
    options.include_derivative_buffers = false;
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

fn nacl_primitive() -> Molecule {
    let a = 5.64 * ANGSTROM;
    let h = a / 2.0;
    Molecule::new(
        vec![
            Atom {
                atomic_number: 11,
                position: [0.0, 0.0, 0.0],
            },
            Atom {
                atomic_number: 17,
                position: [h, h, h],
            },
        ],
        0,
    )
    .expect("NaCl")
    .with_cell(Lattice::new([[0.0, h, h], [h, 0.0, h], [h, h, 0.0]]).expect("fcc"))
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

/// Molecular limit with AES ON: nonpolar CH4 exact; polar water budgeted by
/// the genuine ~1/L³ moment-lattice physics (tin-foil).
#[test]
fn periodic_aes_scf_molecular_limit() {
    let store = ParameterStore::from_path("data/parameters").expect("parameters");
    let calculator = GxtbCalculator::new(store);
    let mut options = aes_options();
    // Resolve charges below the existing molecular-limit tolerance.
    options.scf.energy_tolerance = 1.0e-13;
    options.scf.density_tolerance = 1.0e-11;
    options.scf.residual_tolerance = 1.0e-11;

    let ch4 = methane();
    let (molecular_energy, molecular_charges) = scf_energy_and_charges(&calculator, &ch4, &options);
    let boxed = methane().with_cell(
        Lattice::new([[250.0, 0.0, 0.0], [0.0, 250.0, 0.0], [0.0, 0.0, 250.0]]).expect("box"),
    );
    let (periodic_energy, periodic_charges) = scf_energy_and_charges(&calculator, &boxed, &options);
    let delta = (periodic_energy - molecular_energy).abs();
    assert!(
        delta < 1.0e-8,
        "CH4 AES molecular limit: periodic {periodic_energy} vs molecular {molecular_energy} \
         (Δ {delta:.3e})"
    );
    let charge_error = molecular_charges.iter().zip(&periodic_charges)
        .map(|(molecular, periodic)| (molecular - periodic).abs())
        .fold(0.0_f64, f64::max);
    eprintln!("CH4 AES molecular limit: maximum charge difference {charge_error:.3e} e");
    for (index, (a, b)) in molecular_charges
        .iter()
        .zip(periodic_charges.iter())
        .enumerate()
    {
        assert!(
            (a - b).abs() < 1.0e-8,
            "CH4 AES molecular-limit charge at atom {index}: {b} vs {a}"
        );
    }

    let (water_energy, _) = scf_energy_and_charges(&calculator, &water(), &options);
    let mut deltas = Vec::new();
    for l in [250.0, 400.0] {
        let boxed = water()
            .with_cell(Lattice::new([[l, 0.0, 0.0], [0.0, l, 0.0], [0.0, 0.0, l]]).expect("box"));
        let (energy, _) = scf_energy_and_charges(&calculator, &boxed, &options);
        deltas.push((energy - water_energy).abs());
    }
    assert!(
        deltas[1] < 0.5 * deltas[0],
        "water AES finite-size residual does not decay like 1/L³: Δ(250) = {:.3e}, \
         Δ(400) = {:.3e}",
        deltas[0],
        deltas[1]
    );
    assert!(
        deltas[1] < 5.0e-8,
        "water AES residual too large at L=400: {:.3e}",
        deltas[1]
    );
}

/// THEORY.md gate 8: at Oh sites (rocksalt) the atomic dipoles and traceless
/// quadrupoles vanish by symmetry, so switching AES on must not move the
/// energy or the charges — a nontrivial cancellation across the folded
/// moment blocks and every Ewald channel.
#[test]
fn periodic_aes_symmetry_zero_on_rocksalt() {
    let store = ParameterStore::from_path("data/parameters").expect("parameters");
    let calculator = GxtbCalculator::new(store);
    let crystal = nacl_primitive();

    // Both anisotropic channels off vs FULL defaults: at Oh sites the atomic
    // µ/Θ AND the H0-anisotropy atom fields vanish by symmetry.
    let mut aes_off = aes_options();
    aes_off.include_aes = false;
    aes_off.include_h0_anisotropy = false;
    let (energy_off, charges_off) = scf_energy_and_charges(&calculator, &crystal, &aes_off);
    let (energy_on, charges_on) = scf_energy_and_charges(&calculator, &crystal, &aes_options());

    let delta = (energy_on - energy_off).abs();
    assert!(
        delta < 1.0e-8,
        "AES/anisotropy not symmetry-silent on rocksalt: {energy_on} vs {energy_off} \
         (Δ {delta:.3e})"
    );
    for (index, (a, b)) in charges_off.iter().zip(charges_on.iter()).enumerate() {
        assert!(
            (a - b).abs() < 1.0e-8,
            "AES moved a rocksalt charge at atom {index}: {b} vs {a}"
        );
    }
}

/// Compact water crystal: AES genuinely acts (low site symmetry), the SCF
/// converges, charge is conserved, and the k-fold identity holds WITH AES —
/// the BvK supercell engine consumes the periodic AES unchanged.
#[test]
fn periodic_aes_compact_crystal_and_kscf_identity() {
    let store = ParameterStore::from_path("data/parameters").expect("parameters");
    let calculator = GxtbCalculator::new(store);
    let options = aes_options();

    let crystal = water().with_cell(
        Lattice::new([[10.0, 0.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 10.0]]).expect("cell"),
    );
    let (aes_energy, aes_charges) = scf_energy_and_charges(&calculator, &crystal, &options);
    let net: f64 = aes_charges.iter().sum();
    assert!(
        net.abs() < 1.0e-8,
        "AES crystal charge not conserved: {net}"
    );

    // Non-vacuous: the anisotropic channels must actually shift the
    // compact-crystal energy.
    let mut aes_off = aes_options();
    aes_off.include_aes = false;
    aes_off.include_h0_anisotropy = false;
    let (off_energy, _) = scf_energy_and_charges(&calculator, &crystal, &aes_off);
    assert!(
        (aes_energy - off_energy).abs() > 1.0e-6,
        "AES/anisotropy numerically silent on the compact water crystal — gate vacuous"
    );

    // k-fold SCF identity with AES enabled.
    let doubled = supercell(&crystal, [2, 1, 1]).expect("supercell");
    let (super_energy, super_charges) = scf_energy_and_charges(&calculator, &doubled, &options);
    let mut k_options = aes_options();
    k_options.kpoint_grid = Some([2, 1, 1]);
    let (k_energy, k_charges) = scf_energy_and_charges(&calculator, &doubled, &k_options);
    let delta = (k_energy - super_energy).abs();
    assert!(
        delta < 1.0e-6,
        "k-fold identity violated with AES: k-split {k_energy} vs real {super_energy} \
         (Δ {delta:.3e})"
    );
    for (index, (a, b)) in super_charges.iter().zip(k_charges.iter()).enumerate() {
        assert!(
            (a - b).abs() < 1.0e-6,
            "k-fold AES charge mismatch at atom {index}: {b} vs {a}"
        );
    }
}

/// Regression: a cell whose half-diagonal EXCEEDS the AES moment image cutoff
/// (25 bohr) must not error. On such a cell (here a 2×2×2 supercell of an
/// ~8.2-Å water cell → a ~31-bohr cube, half-diagonal ~27 bohr) a
/// corner-to-corner shell pair has its minimum image beyond the cutoff; the
/// periodic AES moment cache previously errored with "periodic AES moment
/// pair has no images within the cutoff" instead of using the negligible
/// (~1e-14) nearest-image block. Bug found by bug-hunting `--kpoints 2 2 2`
/// on a water crystal.
#[test]
fn periodic_aes_large_cell_no_missing_image_error() {
    let store = ParameterStore::from_path("data/parameters").expect("parameters");
    let calculator = GxtbCalculator::new(store);
    let options = aes_options();

    let l = 8.2 * ANGSTROM; // ~15.5 bohr primitive cell
    let crystal = water()
        .with_cell(Lattice::new([[l, 0.0, 0.0], [0.0, l, 0.0], [0.0, 0.0, l]]).expect("cell"));
    // 2×2×2 supercell ⇒ ~31-bohr cube, half-diagonal ~27 bohr > the 25-bohr
    // AES moment cutoff.
    let big = supercell(&crystal, [2, 2, 2]).expect("supercell");
    assert!(big.cell().expect("cell").volume() > (2.0 * l).powi(3) - 1.0);

    // Must NOT panic/error (the whole point of the regression).
    let (energy, charges) = scf_energy_and_charges(&calculator, &big, &options);
    assert!(
        energy.is_finite(),
        "large-cell AES energy not finite: {energy}"
    );
    let net: f64 = charges.iter().sum();
    assert!(
        net.abs() < 1.0e-7,
        "large-cell AES charge not conserved: {net}"
    );
    // Energy is extensive: ≈ 24 waters × the per-water value (loose bound —
    // just confirms it is a sane, non-degenerate number).
    let per_atom = energy / big.len() as f64;
    assert!(
        (-30.0..-1.0).contains(&per_atom),
        "large-cell AES energy per atom implausible: {per_atom}"
    );
}
