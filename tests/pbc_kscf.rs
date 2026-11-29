// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! k-point SCF gates (PBC Phase 5b, periodic/THEORY.md §9).
//!
//! No oracle exists for periodic g-xTB; the k engine is validated by two
//! internal identities on a compact (genuinely interacting) water crystal:
//!
//! - Gate A (Γ consistency): a `[1,1,1]` k grid must reproduce the Phase 4
//!   real Γ-point SCF on the same cell.
//! - Gate B (k-fold SCF identity): on an `N×1×1` BvK supercell, the k-split
//!   diagonalization (`N` k points on primitive blocks) must reproduce the
//!   real supercell eigensolve through the ENTIRE self-consistent loop —
//!   exact linear algebra on a block-circulant Fock, so the converged
//!   energies and charges must agree to solver precision.

use gxtb_rs::molecule::{Atom, Molecule};
use gxtb_rs::periodic::{Lattice, supercell};
use gxtb_rs::{GeneratedScfOptions, GxtbCalculator, ParameterStore};

fn periodic_options() -> GeneratedScfOptions {
    let mut options = GeneratedScfOptions::default();
    // Same policy as the Γ gates: energy-only, AES/H0-anisotropy land with
    // the multipole-Ewald phase.
    options.include_derivative_buffers = false;
    options.include_aes = false;
    options.include_h0_anisotropy = false;
    options
}

fn water_crystal() -> Molecule {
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
    .with_cell(Lattice::new([[10.0, 0.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 10.0]]).expect("cell"))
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

/// Gate A: `kpoint_grid = [1,1,1]` routes through the complex k machinery
/// (extraction of the trivial torus, c64 solve at Γ, BZ aufbau with one k)
/// and must land on the Phase 4 real Γ-point result.
#[test]
fn kscf_gamma_grid_matches_real_gamma_path() {
    let store = ParameterStore::from_path("data/parameters").expect("parameters");
    let calculator = GxtbCalculator::new(store);
    let crystal = water_crystal();

    let gamma_options = periodic_options();
    let (gamma_energy, gamma_charges) =
        scf_energy_and_charges(&calculator, &crystal, &gamma_options);

    let mut k_options = periodic_options();
    k_options.kpoint_grid = Some([1, 1, 1]);
    let (k_energy, k_charges) = scf_energy_and_charges(&calculator, &crystal, &k_options);

    let delta = (k_energy - gamma_energy).abs();
    assert!(
        delta < 1.0e-8,
        "Γ-grid k-SCF deviates from the real Γ path: {k_energy} vs {gamma_energy} (Δ {delta:.3e})"
    );
    for (index, (a, b)) in gamma_charges.iter().zip(k_charges.iter()).enumerate() {
        assert!(
            (a - b).abs() < 1.0e-8,
            "Γ-grid charge mismatch at atom {index}: {b} vs {a}"
        );
    }
}

/// Gate B: on the SAME 2×1×1 BvK supercell, the k-split SCF (2 k points on
/// primitive blocks) and the real supercell eigensolve must converge to the
/// same total energy and charges — the block-circulant identity holds
/// through every SCF cycle. Also asserts the k run is physically meaningful:
/// charge-neutral, replica-symmetric, and the per-cell energy carries real
/// BZ resolution beyond the primitive Γ-only run.
#[test]
fn kscf_two_kpoints_match_real_supercell_scf() {
    let store = ParameterStore::from_path("data/parameters").expect("parameters");
    let calculator = GxtbCalculator::new(store);
    let crystal = water_crystal();
    let doubled = supercell(&crystal, [2, 1, 1]).expect("supercell");

    let gamma_options = periodic_options();
    let (super_energy, super_charges) =
        scf_energy_and_charges(&calculator, &doubled, &gamma_options);

    let mut k_options = periodic_options();
    k_options.kpoint_grid = Some([2, 1, 1]);
    let (k_energy, k_charges) = scf_energy_and_charges(&calculator, &doubled, &k_options);

    let delta = (k_energy - super_energy).abs();
    assert!(
        delta < 1.0e-8,
        "k-fold SCF identity violated: k-split {k_energy} vs real supercell {super_energy} \
         (Δ {delta:.3e})"
    );
    for (index, (a, b)) in super_charges.iter().zip(k_charges.iter()).enumerate() {
        assert!(
            (a - b).abs() < 1.0e-8,
            "k-fold charge mismatch at atom {index}: {b} vs {a}"
        );
    }

    // Physical sanity on the k run.
    let net: f64 = k_charges.iter().sum();
    assert!(net.abs() < 1.0e-8, "k-SCF charge not conserved: {net}");
    let nat_prim = crystal.len();
    for atom in 0..nat_prim {
        let home = k_charges[atom];
        let replica = k_charges[nat_prim + atom];
        assert!(
            (home - replica).abs() < 1.0e-8,
            "k-SCF replica charge asymmetry at atom {atom}: {home} vs {replica}"
        );
    }

    // Non-vacuousness: 2×1×1 sampling resolves band dispersion the primitive
    // Γ-only run cannot (per-cell energies must differ measurably).
    let (primitive_energy, _) = scf_energy_and_charges(&calculator, &crystal, &gamma_options);
    let dispersion_gain = (k_energy / 2.0 - primitive_energy).abs();
    assert!(
        dispersion_gain > 1.0e-10,
        "2×1×1 k sampling indistinguishable from Γ-only — gate vacuous ({dispersion_gain:.3e})"
    );
}

const ANGSTROM: f64 = 1.889_726_124_626_2;

/// Rock-salt NaCl, FCC primitive cell (2 atoms), a = 5.64 Å — a DENSE ionic
/// crystal, the regime that exposed the replica-asymmetric q-vSZP basis CN
/// bug (edge-truncated molecular CN loop on the supercell → non-circulant
/// overlap → S(k) lost positive definiteness).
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

/// Dense ionic crystal gates on NaCl:
/// - `[1,1,1]` k == real Γ (digit-exact in practice, gated at 1e-8),
/// - `[2,1,1]` k-split == real supercell energy (the identity holds to the
///   SCF tolerance; the real path retains a small soft-mode charge
///   asymmetry the k path removes by symmetry — energies agree to ~3e-8),
/// - the k-path charges are EXACTLY replica-symmetric and ±q ionic,
/// - the 2-point grid resolves real band dispersion (E/cell shifts by
///   ~5e-2 Eh vs Γ-only — non-vacuous).
#[test]
fn kscf_nacl_dense_ionic_crystal() {
    let store = ParameterStore::from_path("data/parameters").expect("parameters");
    let calculator = GxtbCalculator::new(store);
    let options = periodic_options();
    let primitive = nacl_primitive();

    // Γ identity on the primitive cell.
    let (gamma_energy, gamma_charges) = scf_energy_and_charges(&calculator, &primitive, &options);
    let mut k_options = periodic_options();
    k_options.kpoint_grid = Some([1, 1, 1]);
    let (k_gamma_energy, k_gamma_charges) =
        scf_energy_and_charges(&calculator, &primitive, &k_options);
    assert!(
        (k_gamma_energy - gamma_energy).abs() < 1.0e-8,
        "NaCl Γ-grid vs real Γ: {k_gamma_energy} vs {gamma_energy}"
    );
    for (a, b) in gamma_charges.iter().zip(k_gamma_charges.iter()) {
        assert!((a - b).abs() < 1.0e-8, "NaCl Γ-grid charge mismatch");
    }

    // k-fold identity on the 2×1×1 torus.
    let doubled = supercell(&primitive, [2, 1, 1]).expect("supercell");
    let (super_energy, _) = scf_energy_and_charges(&calculator, &doubled, &options);
    let mut k2_options = periodic_options();
    k2_options.kpoint_grid = Some([2, 1, 1]);
    let (k2_energy, k2_charges) = scf_energy_and_charges(&calculator, &doubled, &k2_options);
    assert!(
        (k2_energy - super_energy).abs() < 1.0e-6,
        "NaCl k-fold identity: k-split {k2_energy} vs real supercell {super_energy}"
    );

    // The k path enforces the block-circulant symmetry exactly: replicas
    // carry identical charges and the ionic pattern is ±q.
    let nat_prim = primitive.len();
    for atom in 0..nat_prim {
        assert!(
            (k2_charges[atom] - k2_charges[nat_prim + atom]).abs() < 1.0e-8,
            "NaCl k-path replica asymmetry at atom {atom}"
        );
    }
    assert!(
        (k2_charges[0] + k2_charges[1]).abs() < 1.0e-8,
        "NaCl k-path not ±q ionic: {} vs {}",
        k2_charges[0],
        k2_charges[1]
    );
    assert!(
        k2_charges[0] > 0.5,
        "NaCl under-ionized: q(Na) = {}",
        k2_charges[0]
    );

    // Non-vacuous BZ resolution.
    assert!(
        (k2_energy / 2.0 - gamma_energy).abs() > 1.0e-3,
        "NaCl 2-point grid indistinguishable from Γ-only"
    );
}

/// Gate C: TIME-REVERSAL reduction must be an exact no-op on the physics.
///
/// `H(−k) = H(k)*` makes `k` and `−k` contribute identically to
/// `P(T) = Σ_k w_k Re[e^{−ik·T} P(k)]`, so folding a ±k pair into one point
/// with double weight changes which eigenproblems are solved but not their sum.
/// The converged energy and charges must therefore agree to solver precision,
/// not merely to the SCC tolerance.
///
/// The fixture is `[3,1,1]`: it has Γ (a TRIM point, which must KEEP weight
/// 1/3) and exactly one genuine ±k pair (which must carry 2/3). A `[2,1,1]`
/// grid would be a vacuous test — both its points are TRIM, so the reduction is
/// the identity and the comparison would pass with the code deleted.
#[test]
fn kscf_time_reversal_reduction_matches_the_full_grid() {
    let store = ParameterStore::from_path("data/parameters").expect("parameters");
    let calculator = GxtbCalculator::new(store);
    let cell = supercell(&water_crystal(), [3, 1, 1]).expect("supercell");

    let mut full_options = periodic_options();
    full_options.kpoint_grid = Some([3, 1, 1]);
    let (full_energy, full_charges) = scf_energy_and_charges(&calculator, &cell, &full_options);

    let mut reduced_options = periodic_options();
    reduced_options.kpoint_grid = Some([3, 1, 1]);
    reduced_options.reduce_kpoints_by_time_reversal = true;
    let (reduced_energy, reduced_charges) =
        scf_energy_and_charges(&calculator, &cell, &reduced_options);

    // The reduction must actually have removed a point, or this proves nothing.
    let reduced_state = calculator
        .generate_scf_state(&cell, reduced_options)
        .expect("reduced SCF");
    let kept = reduced_state
        .kpoint_bands
        .as_ref()
        .expect("bands")
        .kpoints
        .len();
    assert_eq!(
        kept, 2,
        "the [3,1,1] grid must reduce from 3 k points to 2 (Γ + one ±k pair); \
         a reduction that kept all 3 would make this gate vacuous"
    );

    assert!(
        (full_energy - reduced_energy).abs() < 1.0e-9,
        "time-reversal reduction changed the energy: full {full_energy:.12} vs reduced \
         {reduced_energy:.12} Eh"
    );
    for (atom, (full, reduced)) in full_charges.iter().zip(reduced_charges.iter()).enumerate() {
        assert!(
            (full - reduced).abs() < 1.0e-9,
            "atom {atom}: charge {full:.12} vs {reduced:.12} e"
        );
    }
}
