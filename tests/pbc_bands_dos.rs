// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Band structure and density of states on the BvK k engine (PBC P3).
//!
//! The band interpolation claims to be "the same fold the SCF performs, at a
//! different argument". That claim has an exact test: evaluated AT the folding
//! grid points, the interpolated eigenvalues must reproduce the SCF's own band
//! energies to solver precision, because there the interpolation is not
//! interpolating at all — it is recomputing the identical Hermitian pencil.
//! Anything less than machine agreement means the blocks, the translations, or
//! the phase convention is wrong, and no smoothness or plausibility check on a
//! plotted band structure would reveal it.

use gxtb_rs::integrals::kpoint_realspace_blocks;
use gxtb_rs::molecule::{Atom, Molecule};
use gxtb_rs::periodic::{
    KPath, KPathVertex, Lattice, density_of_states, interpolate_bands, parse_k_path, sample_k_path,
    supercell,
};
use gxtb_rs::{GeneratedScfOptions, GxtbCalculator, ParameterStore};

fn periodic_options() -> GeneratedScfOptions {
    let mut options = GeneratedScfOptions::default();
    options.include_derivative_buffers = false;
    options.include_aes = false;
    options.include_h0_anisotropy = false;
    options
}

/// A compact, genuinely interacting water crystal — the same fixture family the
/// k-SCF identity gates use.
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
    .with_cell(Lattice::new([[9.0, 0.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 10.0]]).expect("cell"))
}

/// DECISIVE GATE: at the folding grid the interpolation must BE the SCF.
#[test]
fn interpolated_bands_reproduce_the_scf_eigenvalues_at_the_folding_grid() {
    let store = ParameterStore::from_path("data/parameters").expect("parameters");
    let calculator = GxtbCalculator::new(store);
    let factors = [3, 1, 1];
    let cell = supercell(&water_crystal(), factors).expect("supercell");

    let mut options = periodic_options();
    options.kpoint_grid = Some(factors);
    let state = calculator
        .generate_scf_state(&cell, options)
        .expect("k-point SCF");
    let bands = state
        .kpoint_bands
        .as_ref()
        .expect("a k-point run must retain its bands");

    let (fock_blocks, overlap_blocks, translations) =
        kpoint_realspace_blocks(&state, &cell, factors).expect("real-space blocks");

    // A path made of EXACTLY the folding k points, in the SCF's own order.
    let path = KPath {
        kpoints_cartesian: bands.kpoints.iter().map(|k| k.cartesian).collect(),
        kpoints_fractional: bands.kpoints.iter().map(|k| k.fractional).collect(),
        distances: vec![0.0; bands.kpoints.len()],
        ticks: Vec::new(),
    };
    let interpolated = interpolate_bands(
        &fock_blocks,
        &overlap_blocks,
        &translations,
        &path,
        bands.fermi_level,
    )
    .expect("interpolated bands");

    assert_eq!(interpolated.energies.len(), bands.band_energies.len());
    let mut worst = 0.0f64;
    let mut spread = 0.0f64;
    for (got, expected) in interpolated.energies.iter().zip(bands.band_energies.iter()) {
        assert_eq!(got.len(), expected.len(), "band count must match per k");
        for (&a, &b) in got.iter().zip(expected.iter()) {
            worst = worst.max((a - b).abs());
            spread = spread.max(b.abs());
        }
    }
    // Non-vacuity: a fixture whose bands were all ~0 would pass trivially.
    assert!(
        spread > 0.1,
        "band energies are too small for this gate to mean anything: max |e| = {spread:.3e}"
    );
    assert!(
        worst < 1.0e-10,
        "interpolation at the folding grid must reproduce the SCF eigenvalues to solver \
         precision: max dev {worst:.3e} Eh (max |e| = {spread:.3e})"
    );
}

/// The interpolated bands must be CONTINUOUS between grid points.
///
/// The folding-grid gate above cannot see a wrong phase convention that happens
/// to be right at the sampled points (e.g. `e^{-ik·T}` instead of `e^{+ik·T}`
/// on a grid where both agree). A dense path does: a sign error in the phase
/// makes the interpolant jump between grid points even though it matches on
/// them.
#[test]
fn interpolated_bands_are_continuous_between_grid_points() {
    let store = ParameterStore::from_path("data/parameters").expect("parameters");
    let calculator = GxtbCalculator::new(store);
    let factors = [3, 1, 1];
    let cell = supercell(&water_crystal(), factors).expect("supercell");

    let mut options = periodic_options();
    options.kpoint_grid = Some(factors);
    let state = calculator
        .generate_scf_state(&cell, options)
        .expect("k-point SCF");
    let bands = state.kpoint_bands.as_ref().expect("bands");
    let (fock_blocks, overlap_blocks, translations) =
        kpoint_realspace_blocks(&state, &cell, factors).expect("blocks");

    // The primitive lattice, which is what the path must be expressed in.
    let primitive = water_crystal();
    let vertices = parse_k_path("G:0.5,0,0").expect("path");
    let path =
        sample_k_path(primitive.cell().expect("primitive cell"), &vertices, 41).expect("sampled");
    let structure = interpolate_bands(
        &fock_blocks,
        &overlap_blocks,
        &translations,
        &path,
        bands.fermi_level,
    )
    .expect("interpolated");

    // Largest jump in the lowest band between neighbouring path points.
    let mut largest_jump = 0.0f64;
    for window in structure.energies.windows(2) {
        largest_jump = largest_jump.max((window[1][0] - window[0][0]).abs());
    }
    // The whole band width, as the scale to compare the jump against.
    let mut lowest = f64::INFINITY;
    let mut highest = f64::NEG_INFINITY;
    for point in &structure.energies {
        lowest = lowest.min(point[0]);
        highest = highest.max(point[0]);
    }
    let width = highest - lowest;
    assert!(
        width > 1.0e-6,
        "the lowest band is flat, so this continuity gate is vacuous: width {width:.3e}"
    );
    assert!(
        largest_jump < 0.2 * width,
        "interpolated band is discontinuous between path points: largest step {largest_jump:.3e} \
         Eh against a band width of {width:.3e} Eh (a phase-convention error shows up here and \
         NOT at the folding grid)"
    );
}

/// The density of states must integrate to the electron count per primitive
/// cell over the occupied range — the property that catches a wrong k weight or
/// a wrong spin factor, neither of which changes the shape of the curve.
#[test]
fn density_of_states_integrates_to_the_electron_count() {
    let store = ParameterStore::from_path("data/parameters").expect("parameters");
    let calculator = GxtbCalculator::new(store);
    let factors = [2, 1, 1];
    let cell = supercell(&water_crystal(), factors).expect("supercell");

    let mut options = periodic_options();
    options.kpoint_grid = Some(factors);
    let state = calculator
        .generate_scf_state(&cell, options)
        .expect("k-point SCF");
    let bands = state.kpoint_bands.as_ref().expect("bands");

    let weights: Vec<f64> = bands.kpoints.iter().map(|k| k.weight).collect();
    let weight_sum: f64 = weights.iter().sum();
    assert!(
        (weight_sum - 1.0).abs() < 1.0e-12,
        "k weights must sum to 1, got {weight_sum}"
    );

    let dos = density_of_states(
        &bands.band_energies,
        &weights,
        2.0,
        bands.fermi_level,
        20_001,
        0.005,
        0.5,
    )
    .expect("dos");
    let step = dos.energies[1] - dos.energies[0];
    let total: f64 = dos.values.iter().sum::<f64>() * step;

    // Every band of the primitive cell, doubly occupied where filled: the total
    // integral counts ALL states (occupied + virtual), which is 2 x nao_prim.
    let nao_primitive = state.overlap.nrows() / factors.iter().product::<usize>();
    let expected = 2.0 * nao_primitive as f64;
    assert!(
        (total - expected).abs() < 1.0e-3,
        "DOS must integrate to 2 x nao_prim = {expected} states per primitive cell, got \
         {total:.6}"
    );
}

/// A k-path vertex list is not enough on its own: the fixture's own primitive
/// cell must be what the path is built from. This pins the accessor contract —
/// passing the SUPERCELL lattice would silently shrink the Brillouin zone by
/// the grid factor and plot a fraction of the intended path.
#[test]
fn supercell_and_primitive_reciprocal_lattices_differ_by_the_grid_factor() {
    let primitive = water_crystal();
    let factors = [3, 1, 1];
    let cell = supercell(&primitive, factors).expect("supercell");
    let vertex = KPathVertex {
        label: None,
        fractional: [0.5, 0.0, 0.0],
    };
    let on_primitive = sample_k_path(
        primitive.cell().expect("cell"),
        &[
            KPathVertex {
                label: None,
                fractional: [0.0; 3],
            },
            vertex.clone(),
        ],
        2,
    )
    .expect("primitive path");
    let on_supercell = sample_k_path(
        cell.cell().expect("cell"),
        &[
            KPathVertex {
                label: None,
                fractional: [0.0; 3],
            },
            vertex,
        ],
        2,
    )
    .expect("supercell path");
    let primitive_edge = on_primitive.kpoints_cartesian[1][0];
    let supercell_edge = on_supercell.kpoints_cartesian[1][0];
    assert!(
        (primitive_edge / supercell_edge - 3.0).abs() < 1.0e-12,
        "the primitive zone edge must be {} times the supercell one, got {primitive_edge} vs \
         {supercell_edge}",
        factors[0]
    );
}
