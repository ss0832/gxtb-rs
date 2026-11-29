// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Periodic DC-g-xTB (the divide-and-conquer track): the torus partitioning on a cell at Γ.
//!
//! The DC solver replaces the diagonalization step of the production SCF, and
//! the periodic Γ SCF runs through that same driver, so periodic DC is the
//! molecular DC machinery on the folded Γ Fock plus one new ingredient: the
//! partition must see the TORUS (minimum-image distances), not the home-cell
//! Cartesian positions. The gates below are identities, in the order they
//! isolate a defect:
//!
//! 1. one subsystem covering the cell reproduces the production periodic
//!    free energy, gradient and stress (the DC reduction is exact there);
//! 2. wrapping atoms through the cell boundary leaves a REAL partition and
//!    its DC free energy unchanged (only a torus partition does that — the
//!    Cartesian partition of the wrapped cell is shown to differ);
//! 3. a partitioned periodic run tracks the production Γ free energy per
//!    atom without collapsing onto it;
//! 4. DC on the Born–von-Kármán supercell at Γ reproduces the k-point SCF
//!    per cell (the folding identity — how k-points are expressed in DC);
//! 5. the cell-width guard refuses a cell narrower than one subsystem.

use gxtb_rs::calculator::periodic_stress;
use gxtb_rs::dc::{Partition, PartitionKind, PartitionOptions, dc_stress, partition, run_dc};
use gxtb_rs::molecule::{Atom, Molecule};
use gxtb_rs::periodic::{Lattice, supercell};
use gxtb_rs::{GeneratedScfOptions, GxtbCalculator, ParameterStore};

/// Kelvin → Hartree.
const KT_PER_KELVIN: f64 = 3.166_808_578_545_117e-06;

fn calculator() -> GxtbCalculator {
    let store = ParameterStore::from_path("data/parameters").expect("parameters");
    GxtbCalculator::new(store)
}

fn cube(edge: f64) -> Lattice {
    Lattice::new([[edge, 0.0, 0.0], [0.0, edge, 0.0], [0.0, 0.0, edge]]).expect("cell")
}

fn orthorhombic(a: f64, b: f64, c: f64) -> Lattice {
    Lattice::new([[a, 0.0, 0.0], [0.0, b, 0.0], [0.0, 0.0, c]]).expect("cell")
}

/// The compact water crystal of the bit-parity fixtures (10 bohr cube).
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
    .with_cell(cube(10.0))
}

/// `n` slightly asymmetric waters along `x` at `spacing`, in a box whose `x`
/// edge is exactly `n·spacing`: the chain continues seamlessly through the
/// boundary, so every water has the same environment on the torus. The
/// asymmetry (one hydrogen pulled in) removes the exact distance ties a
/// symmetric water would put into the greedy seeding.
fn torus_chain(n: usize, spacing: f64, transverse: f64, shift: f64) -> Molecule {
    let edge = n as f64 * spacing;
    let mut atoms = Vec::with_capacity(3 * n);
    for index in 0..n {
        let x = (index as f64 * spacing + shift).rem_euclid(edge);
        atoms.push(Atom {
            atomic_number: 8,
            position: [x, 0.0, -0.143225],
        });
        atoms.push(Atom {
            atomic_number: 1,
            position: [x, 1.489554, 1.136548],
        });
        atoms.push(Atom {
            atomic_number: 1,
            position: [x, -1.41, 1.09],
        });
    }
    Molecule::new(atoms, 0)
        .expect("water chain")
        .with_cell(orthorhombic(edge, transverse, transverse))
}

fn tight_scf(kt: f64) -> GeneratedScfOptions {
    let mut options = GeneratedScfOptions::default();
    options.scf.electronic_kt = Some(kt);
    options.scf.energy_tolerance = 1.0e-11;
    options.scf.density_tolerance = 1.0e-9;
    options.scf.max_cycles = 300;
    options
}

/// The subsystem structure as a comparable value: (central, all) per
/// subsystem, sorted.
fn signature(partition: &Partition) -> Vec<(Vec<usize>, Vec<usize>)> {
    let mut items: Vec<(Vec<usize>, Vec<usize>)> = partition
        .subsystems
        .iter()
        .map(|subsystem| (subsystem.central.clone(), subsystem.atoms.clone()))
        .collect();
    items.sort();
    items
}

fn max_abs_difference(a: &[[f64; 3]], b: &[[f64; 3]]) -> (f64, f64) {
    let mut largest = 0.0f64;
    let mut magnitude = 0.0f64;
    for (row_a, row_b) in a.iter().zip(b) {
        for axis in 0..3 {
            largest = largest.max((row_a[axis] - row_b[axis]).abs());
            magnitude = magnitude.max(row_b[axis].abs());
        }
    }
    (largest, magnitude)
}

/// Gate 1: one subsystem covering the cell reproduces the production periodic
/// Γ run — free energy, gradient and stress — because the DC reduction is
/// exact there (every weight 1, the global Fermi solve over one spectrum).
/// A periodic cell narrower than the default radii is fine with ONE
/// subsystem: the guard only applies to a real partition.
#[test]
fn single_subsystem_periodic_dc_reproduces_the_production_gamma_run() {
    let calc = calculator();
    let molecule = water_crystal();
    let kt = 300.0 * KT_PER_KELVIN;
    let options = PartitionOptions::default();

    let dc = run_dc(&calc, &molecule, tight_scf(kt), &options, kt).expect("periodic DC water");
    assert_eq!(
        dc.partition.subsystems.len(),
        1,
        "the 10-bohr water cell must be one subsystem under the default radii"
    );
    let reference = calc
        .calculate_with_generated_scf(&molecule, tight_scf(kt))
        .expect("production periodic water");

    let free_difference = (dc.free_energy() - reference.energy.free_energy()).abs();
    eprintln!(
        "periodic DC single subsystem: A_dc {:.12} vs A_prod {:.12} (|Δ| {free_difference:.3e})",
        dc.free_energy(),
        reference.energy.free_energy()
    );
    assert!(
        free_difference <= 1.0e-9,
        "single-subsystem periodic DC free energy differs from the production Γ run by \
         {free_difference:.3e} Eh"
    );

    let (gradient_difference, force_scale) =
        max_abs_difference(&dc.result.gradient, &reference.gradient);
    eprintln!(
        "periodic DC single subsystem: gradient |Δ| {gradient_difference:.3e} on the largest force \
         {force_scale:.3e}"
    );
    assert!(
        force_scale > 1.0e-3,
        "the fixture's forces are {force_scale:.3e} Eh/bohr — too close to equilibrium"
    );
    assert!(
        gradient_difference <= 1.0e-9,
        "single-subsystem periodic DC gradient differs by {gradient_difference:.3e} Eh/bohr \
         (largest force {force_scale:.3e})"
    );

    let stress = dc_stress(&calc, &molecule, &dc, 1.0e-4).expect("DC stress");
    let reference_stress =
        periodic_stress(&calc, &molecule, &tight_scf(kt), 1.0e-4).expect("production stress");
    let mut stress_difference = 0.0f64;
    let mut stress_scale = 0.0f64;
    for a in 0..3 {
        for b in 0..3 {
            stress_difference =
                stress_difference.max((stress[a][b] - reference_stress[a][b]).abs());
            stress_scale = stress_scale.max(reference_stress[a][b].abs());
        }
    }
    eprintln!(
        "periodic DC single subsystem: stress |Δ| {stress_difference:.3e} on scale {stress_scale:.3e}"
    );
    assert!(
        stress_scale > 1.0e-6,
        "the fixture's stress is {stress_scale:.3e} Eh/bohr³ — vacuous"
    );
    assert!(
        stress_difference <= 1.0e-9,
        "single-subsystem periodic DC stress differs by {stress_difference:.3e} Eh/bohr³ \
         (scale {stress_scale:.3e})"
    );
}

/// Gates 2 and 3: a REAL partition of a seamless torus chain. Shifting every
/// atom along the chain and wrapping it back into the cell moves atoms through
/// the boundary; the torus partition must not notice (minimum-image distances
/// are invariant), the production Γ free energy must not notice, and so the
/// DC free energy must not notice either. The Cartesian partition of the
/// wrapped cell is shown to differ, so the invariance is not vacuous. On top
/// of that the partitioned run has to track the production value per atom
/// without collapsing onto it.
#[test]
fn torus_partitioned_dc_is_wrap_invariant_and_tracks_the_gamma_scf() {
    let calc = calculator();
    let kt = 300.0 * KT_PER_KELVIN;
    let (n, spacing, transverse) = (4usize, 5.5, 22.0);
    let options = PartitionOptions {
        central_radius: 3.0,
        buffer_radius: 7.5,
        kind: PartitionKind::Hard,
    };
    let home = torus_chain(n, spacing, transverse, 0.0);
    // A shift that is not a multiple of the spacing: the wrapped cell has a
    // water sitting against the boundary whose nearest neighbour is only
    // reachable through the image.
    let wrapped = torus_chain(n, spacing, transverse, 20.0);

    let home_partition = partition(&home, &options).expect("home partition");
    let wrapped_partition = partition(&wrapped, &options).expect("wrapped partition");
    eprintln!(
        "torus chain: {} subsystems, sizes {:?}",
        home_partition.subsystems.len(),
        home_partition
            .subsystems
            .iter()
            .map(|subsystem| (subsystem.central.len(), subsystem.atoms.len()))
            .collect::<Vec<_>>()
    );
    assert!(
        home_partition.subsystems.len() > 1,
        "the chain must be genuinely partitioned (got {} subsystem)",
        home_partition.subsystems.len()
    );
    assert!(
        home_partition
            .subsystems
            .iter()
            .all(|subsystem| subsystem.atoms.len() < home.len()),
        "every subsystem must be smaller than the cell, or the gate collapses onto the exact SCF"
    );
    assert_eq!(
        signature(&home_partition),
        signature(&wrapped_partition),
        "the torus partition must be invariant under wrapping atoms through the boundary"
    );
    // Non-vacuity: the same wrapped positions WITHOUT the cell (Cartesian
    // distances) partition differently — the boundary water loses its
    // neighbours.
    let wrapped_no_cell =
        Molecule::new(wrapped.atoms().to_vec(), 0).expect("wrapped chain without a cell");
    let cartesian_partition = partition(&wrapped_no_cell, &options).expect("Cartesian partition");
    assert_ne!(
        signature(&cartesian_partition),
        signature(&wrapped_partition),
        "the Cartesian partition of the wrapped cell must differ from the torus partition, \
         otherwise the wrap invariance tests nothing"
    );

    let home_reference = calc
        .calculate_with_generated_scf(&home, tight_scf(kt))
        .expect("production home chain")
        .energy
        .free_energy();
    let wrapped_reference = calc
        .calculate_with_generated_scf(&wrapped, tight_scf(kt))
        .expect("production wrapped chain")
        .energy
        .free_energy();
    let production_shift = (home_reference - wrapped_reference).abs();
    eprintln!(
        "torus chain: production A {home_reference:.12} vs wrapped {wrapped_reference:.12} \
         (|Δ| {production_shift:.3e})"
    );
    assert!(
        production_shift <= 1.0e-8,
        "the production periodic Γ free energy moved by {production_shift:.3e} Eh under a \
         lattice-vector wrap of some atoms — that is a defect in the production path, not in DC"
    );

    let home_dc = run_dc(&calc, &home, tight_scf(kt), &options, kt).expect("DC home chain");
    let wrapped_dc =
        run_dc(&calc, &wrapped, tight_scf(kt), &options, kt).expect("DC wrapped chain");
    let dc_shift = (home_dc.free_energy() - wrapped_dc.free_energy()).abs();
    eprintln!(
        "torus chain: DC A {:.12} vs wrapped {:.12} (|Δ| {dc_shift:.3e})",
        home_dc.free_energy(),
        wrapped_dc.free_energy()
    );
    assert!(
        dc_shift <= 1.0e-8,
        "the periodic DC free energy moved by {dc_shift:.3e} Eh under a wrap that left the \
         torus partition and the production energy unchanged"
    );

    // Gate 3: tracks the production value per atom, does not collapse onto it.
    let per_atom = (home_dc.free_energy() - home_reference).abs() / home.len() as f64;
    eprintln!("torus chain: DC vs production {per_atom:.3e} Eh/atom");
    assert!(
        per_atom <= 1.0e-5,
        "partitioned periodic DC is {per_atom:.3e} Eh/atom from the production Γ value"
    );
    assert!(
        per_atom > 0.0,
        "a genuinely partitioned periodic DC run must differ from the exact SCF"
    );
}

/// Gate 4: k-points in DC are the Born–von-Kármán supercell at Γ. DC on the
/// `[2,1,1]` supercell (one subsystem, so the DC reduction is exact) must
/// reproduce the k-point SCF of the same grid per cell — the folding
/// identity, which is how the periodic DC path is defined for k-points.
#[test]
fn dc_on_the_bvk_supercell_reproduces_the_kpoint_scf_per_cell() {
    let calc = calculator();
    let kt = 300.0 * KT_PER_KELVIN;
    let grid = [2usize, 1, 1];
    let cells = (grid[0] * grid[1] * grid[2]) as f64;
    let supercell = supercell(&water_crystal(), grid).expect("supercell");

    let dc = run_dc(
        &calc,
        &supercell,
        tight_scf(kt),
        &PartitionOptions::default(),
        kt,
    )
    .expect("DC on the BvK supercell");
    assert_eq!(
        dc.partition.subsystems.len(),
        1,
        "the [2,1,1] water supercell must be one subsystem under the default radii"
    );

    let mut kpoint_options = tight_scf(kt);
    kpoint_options.kpoint_grid = Some(grid);
    let kpoint = calc
        .calculate_with_generated_scf(&supercell, kpoint_options)
        .expect("k-point SCF");

    let per_cell = (dc.free_energy() - kpoint.energy.free_energy()).abs() / cells;
    eprintln!(
        "BvK folding: DC A/cell {:.12} vs k-point A/cell {:.12} (|Δ| {per_cell:.3e})",
        dc.free_energy() / cells,
        kpoint.energy.free_energy() / cells
    );
    assert!(
        per_cell <= 1.0e-7,
        "DC on the BvK supercell differs from the k-point SCF by {per_cell:.3e} Eh/cell"
    );
}

/// Gate 5: the cell-width guard. Two subsystems in a cell narrower than
/// `2·(central + buffer)` would let a buffer wrap onto its own central
/// region; the refusal names the remedy (a supercell). The same radii on a
/// wide enough cell are accepted.
#[test]
fn the_cell_width_guard_refuses_a_buffer_that_wraps_onto_its_own_region() {
    let options = PartitionOptions {
        central_radius: 3.0,
        buffer_radius: 4.0,
        kind: PartitionKind::Hard,
    };
    // Two waters 6 bohr apart in a 12-bohr cube: two subsystems, 14 > 12.
    let narrow = torus_chain(2, 6.0, 12.0, 0.0);
    let error = partition(&narrow, &options)
        .expect_err("a buffer wrapping onto its own central region must be refused");
    let message = error.to_string();
    assert!(
        message.contains("supercell"),
        "the guard must name the remedy, got: {message}"
    );
    // The same chain in a wide enough transverse box still has the narrow
    // chain axis (12 bohr): refused for the same reason.
    let narrow_axis = torus_chain(2, 6.0, 30.0, 0.0);
    assert!(
        partition(&narrow_axis, &options).is_err(),
        "the guard must look at every perpendicular width"
    );
    // Four waters at 6 bohr in a 24-bohr box: 14 ≤ 24, accepted with a real
    // partition.
    let wide = torus_chain(4, 6.0, 24.0, 0.0);
    let accepted = partition(&wide, &options).expect("wide enough cell");
    assert!(accepted.subsystems.len() > 1);
}
