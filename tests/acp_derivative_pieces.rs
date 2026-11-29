// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! The ACP projector-derivative PIECES against the expansion, on the bit
//! (design §12 (the scaling survey)).
//!
//! `∂B/∂R` is the largest `3N`-long family the state carries — MEASURED at
//! 579.6 MiB of a 96-atom default run's 1439.1 MiB peak — and it is an outer
//! product of rank two in the component index: the q-vSZP coefficient response
//! contributes `s_dq(c)·B_dq + s_dcn(c)·B_dcn`, in which only the two scalars
//! depend on `c`. `GeneratedScfOptions::acp_projector_derivative_pieces` keeps
//! the family in that form and contracts it on demand.
//!
//! # Why this gate is bitwise and not a tolerance
//!
//! design §12 (response caching and streaming (iv)) made the STREAMED periodic gradient an explicit exception:
//! it contracts in pair order instead of row-major, so it is gated at ≤1e-12
//! relative. This route is NOT that exception and must not be allowed to become
//! it. `AcpProjectorDerivativePieces::write_spec_block` replays the original
//! scatter in the original order — shells in shell order, the direct part
//! before the response part, each row-major — so for a fixed component it
//! performs exactly the sequence of `+=` the expanded builder performed, and
//! the contraction accumulates the projectors' row bands in ascending row
//! order, which is the order `Matrix::trace_product` walks the expansion in.
//! Every one of those statements is an equality on the bit, so the test asserts
//! equality on the bit. A tolerance here would hide precisely the reordering
//! the design claims not to do.
//!
//! The zero-scalar skip is part of that claim: `-0.0 + 0.0` is `+0.0`, so
//! adding a zero term is not the same as not adding it, and the replay skips
//! exactly where the builder skipped.

use gxtb_rs::{
    Atom, CoordinateUnit, GeneratedScfOptions, GxtbCalculator, Molecule, ParameterStore,
};

fn calculator() -> GxtbCalculator {
    GxtbCalculator::new(ParameterStore::from_path("data/parameters").expect("parameters"))
}

fn options(pieces: bool) -> GeneratedScfOptions {
    let mut options = GeneratedScfOptions::default();
    options.include_derivative_buffers = true;
    options.acp_projector_derivative_pieces = pieces;
    options.scf.energy_tolerance = 1.0e-12;
    options.scf.density_tolerance = 1.0e-10;
    options.scf.residual_tolerance = 1.0e-10;
    options
}

/// Energy, gradient and dipole as raw bits — the only comparison that can catch
/// a moved last bit.
fn fingerprint(molecule: &Molecule, pieces: bool) -> Vec<u64> {
    // The MATERIALIZED route: the pieces are a representation of a
    // materialized family. The result-only `calculate_with_generated_scf`
    // streams a molecular gradient by default, and the streamed
    // route builds neither form — through it both fingerprints would agree
    // without testing anything.
    let (result, _) = calculator()
        .calculate_with_generated_state(molecule, options(pieces))
        .expect("single point");
    let mut bits = vec![result.energy.total().to_bits()];
    bits.push(result.energy.acp.to_bits());
    for row in &result.gradient {
        for value in row {
            bits.push(value.to_bits());
        }
    }
    // `dipole` is `Option<[f64; 3]>`: `None` on a cell (the home-cell sum is
    // gauge-dependent on the BvK torus), `Some` on a molecule. Both halves are
    // ASSERTED rather than skipped: a molecular `None` would silently shrink
    // the fingerprint by three numbers and still compare equal, and a periodic
    // `Some` would mean the periodic branch stopped withholding a gauge-
    // dependent number. (From d46f0d5 this helper asserted
    // `Some` for every fixture, which failed the periodic fixture below.)
    match (molecule.cell(), result.dipole) {
        (None, Some(dipole)) => {
            for value in &dipole {
                bits.push(value.to_bits());
            }
        }
        (None, None) => panic!("a molecular fixture must report a dipole"),
        (Some(_), None) => {}
        (Some(_), Some(dipole)) => {
            panic!("a periodic fixture reported a dipole {dipole:?}; the cell's is gauge-dependent")
        }
    }
    bits
}

fn assert_bitwise_identical(what: &str, molecule: &Molecule) {
    let expanded = fingerprint(molecule, false);
    let compressed = fingerprint(molecule, true);
    assert_eq!(
        expanded.len(),
        compressed.len(),
        "{what}: the fingerprints have different lengths"
    );
    let moved = expanded
        .iter()
        .zip(compressed.iter())
        .filter(|(a, b)| a != b)
        .count();
    eprintln!("{what}: {} values compared, {moved} moved", expanded.len());
    assert_eq!(
        moved,
        0,
        "{what}: {moved} of {} values changed when the ACP projector derivative \
         was kept in its generated (rank-2) form. The replay in \
         `AcpProjectorDerivativePieces::write_spec_block` is supposed to \
         reproduce the expanded builder's `+=` sequence exactly; a difference \
         here means the scatter order, the zero-skip or the row-band \
         accumulation order drifted from it",
        expanded.len()
    );
}

/// A water DIMER, not a monomer: the monomer's projector–shell pairs are almost
/// all same-atom, and those contribute no direct derivative at all, so a
/// monomer would exercise the response half and leave the direct half untested.
fn water_dimer() -> Molecule {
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
            Atom {
                atomic_number: 8,
                position: [5.3, 0.8, 0.456775],
            },
            Atom {
                atomic_number: 1,
                position: [3.810446, 0.8, 1.736548],
            },
            Atom {
                atomic_number: 1,
                position: [6.789554, 0.8, 1.736548],
            },
        ],
        0,
    )
    .expect("water dimer")
}

/// Second-row elements, so the projector set carries `l = 1` and `l = 2` rows
/// and the spherical transform is exercised beyond `s`.
fn lithium_fluoride_chain() -> Molecule {
    Molecule::new(
        vec![
            Atom {
                atomic_number: 3,
                position: [0.0, 0.0, 0.0],
            },
            Atom {
                atomic_number: 9,
                position: [0.0, 0.0, 3.0],
            },
            Atom {
                atomic_number: 3,
                position: [0.2, 0.1, 6.1],
            },
            Atom {
                atomic_number: 9,
                position: [0.0, 0.3, 9.2],
            },
        ],
        0,
    )
    .expect("LiF chain")
}

/// Under a cell the pieces are stored per (shell, IMAGE) rather than per shell,
/// because the expanded builder scatters image by image and pre-accumulating
/// the images would regroup that sum.
///
/// Parsed from the literal: a fixed-name file in the shared temp directory
/// is the race `tests/thread_determinism.rs` lost to (`fs::write` truncates
/// before it writes, and cargo runs the tests of a file concurrently).
fn water_crystal() -> Molecule {
    let text = "3\nLattice=\"7.0 0.0 0.0 0.0 7.1 0.0 0.0 0.0 7.2\"\n\
                O 0.000000 0.000000 -0.075791\nH 0.000000 0.788262 0.601352\n\
                H 0.000000 -0.788262 0.601352\n";
    Molecule::from_xyz_str(text, CoordinateUnit::Angstrom).expect("periodic fixture")
}

#[test]
fn the_molecular_acp_pieces_reproduce_the_expansion_on_the_bit() {
    assert_bitwise_identical("water dimer", &water_dimer());
}

#[test]
fn the_acp_pieces_reproduce_the_expansion_for_higher_projector_degrees() {
    assert_bitwise_identical("LiF chain", &lithium_fluoride_chain());
}

#[test]
fn the_periodic_acp_pieces_reproduce_the_expansion_on_the_bit() {
    assert_bitwise_identical("water crystal", &water_crystal());
}
