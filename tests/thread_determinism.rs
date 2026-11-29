// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Thread-count bit-identity of the PERIODIC and MOLECULAR pipelines
//! (design §12, and the `frozen_h0aniso_analytic` incident generalized).
//!
//! `f64` addition is not associative, so the grouping of a parallel sum is part
//! of its value. `rayon`'s `fold`/`reduce` and `try_reduce` choose that
//! grouping at run time: the splitter starts at `current_num_threads()` and
//! splits further whenever a job is stolen, so the result follows the pool size
//! and whatever contention the machine is under. A crate whose invariant is
//! bit-parity cannot use them on a value anyone compares.
//!
//! One such site was found and fixed in the molecular frozen Hessian, with a
//! test beside it. Seven more were live afterwards, all on the periodic path,
//! and one of them — the matrix-free Ewald reciprocal sum — is applied every
//! SCC cycle. The symptom was measured, not predicted: the `bands_dos` CLI
//! golden regenerated with `fermi_level_Eh -0.19094372543763088` against a
//! recorded `-0.19094372543763066`, on an unchanged binary, together with
//! moved `~1e-16` gradient components.
//!
//! This file is the falsifier at the level a user sees: the same single point,
//! under several pool sizes, must produce bit-identical energy, gradient,
//! dipole and stress. With any of those reductions restored it fails on the
//! first differing size; with the ordered forms it cannot fail at all.
//!
//! Both pipelines are covered. The periodic gates came first because that is
//! where the seven live reductions were; the molecular gates at the bottom of
//! this file came with design §12 (the thread-pool policy), which makes the DEFAULT pool size a
//! policy and therefore needs the default route gated too.
//!
//! The pool sizes are deliberately not powers of two: 3 and 7 split a work
//! list differently from 2, 4 and 8, and a reduction that is accidentally
//! stable on binary splits is not stable.

use gxtb_rs::{
    Atom, CoordinateUnit, GeneratedScfOptions, GxtbCalculator, Molecule, ParameterStore,
};

const POOL_SIZES: [usize; 5] = [1, 2, 3, 7, 16];

fn calculator() -> GxtbCalculator {
    GxtbCalculator::new(ParameterStore::from_path("data/parameters").expect("parameters"))
}

/// A two-atom hydrogen cell with sides that differ, so no Voigt component is
/// degenerate by accident and every reciprocal shell carries distinct weights.
///
/// Parsed from the literal, NOT round-tripped through a temp file. Both
/// periodic tests call this and `cargo test` runs them CONCURRENTLY, and the
/// path they shared was a fixed name in the shared temp directory with no pid
/// in it — so the two tests in one process, and any two trees running this
/// binary on one machine, all wrote and read the same
/// `/tmp/gxtb_thread_determinism_h2box.xyz` at once. `fs::write` truncates
/// before it writes, so a reader landing in that window sees an EMPTY file and
/// the parse fails: the loser of the race panicked with `missing atom count
/// line` while the winner passed.
///
/// Measured: 1 failure in 158 runs of this file under load, and
/// 2 in 300 of the two-test binary whose gate failed — which
/// still exists, and which reproduced the same panic in the same test with a
/// `1 passed; 1 failed` summary line identical to the one recorded then. That
/// is almost certainly what happened: the gate piped `cargo test` through
/// `grep -E "test result|FAILED"`, so the panic line never reached the record,
/// and the 12 re-runs that "could not reproduce it" passed `--test-threads=1`,
/// which serialises the tests and removes the race by construction.
///
/// Note what this was NOT: every moved-bit count was 0 in the reproduced
/// failure itself. The bit-parity invariant held; only the fixture broke.
///
/// `from_xyz_file` is `read_to_string` then `from_xyz_str`, so this parses the
/// same bytes into the same molecule with the filesystem taken out of a test
/// that was never about the filesystem.
fn crystal() -> Molecule {
    let text = "2\nLattice=\"7.0 0.0 0.0 0.0 7.1 0.0 0.0 0.0 7.2\"\n\
                H 0.000000 0.000000 0.000000\nH 0.000000 0.000000 0.740000\n";
    Molecule::from_xyz_str(text, CoordinateUnit::Angstrom).expect("periodic fixture")
}

fn options() -> GeneratedScfOptions {
    let mut options = GeneratedScfOptions::default();
    options.include_derivative_buffers = true;
    options.scf.energy_tolerance = 1.0e-12;
    options.scf.density_tolerance = 1.0e-10;
    options.scf.residual_tolerance = 1.0e-10;
    options
}

/// Every scalar of the run, as raw bits — the only comparison that can catch a
/// moved last bit.
fn fingerprint(calculator: &GxtbCalculator, molecule: &Molecule) -> Vec<u64> {
    let result = calculator
        .calculate_with_generated_scf(molecule, options())
        .expect("single point");
    let mut bits = vec![result.energy.total().to_bits()];
    for row in &result.gradient {
        for value in row {
            bits.push(value.to_bits());
        }
    }
    // A cell carries no length-gauge dipole (the position operator is `i d/dk`
    // under PBC), so on this periodic fixture there is nothing to fingerprint
    // here. The `for` stays rather than being deleted so a molecular caller of
    // `fingerprint` keeps the dipole in its bit pattern.
    for value in result.dipole.iter().flatten() {
        bits.push(value.to_bits());
    }
    bits
}

#[test]
fn the_periodic_single_point_is_bit_identical_at_every_thread_count() {
    let calculator = calculator();
    let molecule = crystal();
    let mut reference: Option<Vec<u64>> = None;
    for threads in POOL_SIZES {
        let bits = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .expect("rayon pool")
            .install(|| fingerprint(&calculator, &molecule));
        match reference.as_ref() {
            None => {
                eprintln!("threads {threads}: {} values fingerprinted", bits.len());
                reference = Some(bits);
            }
            Some(first) => {
                assert_eq!(
                    first.len(),
                    bits.len(),
                    "threads {threads}: the fingerprint changed length"
                );
                let moved = first
                    .iter()
                    .zip(bits.iter())
                    .filter(|(a, b)| a != b)
                    .count();
                eprintln!("threads {threads}: {moved} moved bits");
                assert_eq!(
                    moved,
                    0,
                    "threads {threads}: {moved} of {} values changed with the pool size. A \
                     parallel sum is grouping by thread count somewhere on the periodic path; \
                     find it and give it a FIXED partition (the template is \
                     `hessian::frozen_h0aniso_analytic`)",
                    first.len()
                );
            }
        }
    }
}

/// The same, for the periodic STRESS — the virials are where six of the seven
/// order-dependent reductions lived.
#[test]
fn the_periodic_stress_is_bit_identical_at_every_thread_count() {
    let calculator = calculator();
    let molecule = crystal();
    let stress = |threads: usize| -> Vec<u64> {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .expect("rayon pool")
            .install(|| {
                let tensor = gxtb_rs::periodic_stress(&calculator, &molecule, &options(), 1.0e-4)
                    .expect("periodic stress");
                tensor
                    .iter()
                    .flat_map(|row| row.iter().map(|value| value.to_bits()))
                    .collect()
            })
    };
    let reference = stress(POOL_SIZES[0]);
    for threads in &POOL_SIZES[1..] {
        let bits = stress(*threads);
        let moved = reference
            .iter()
            .zip(bits.iter())
            .filter(|(a, b)| a != b)
            .count();
        eprintln!("stress, threads {threads}: {moved} moved bits");
        assert_eq!(
            moved,
            0,
            "threads {threads}: the periodic stress moved {moved} of {} components with the \
             pool size",
            reference.len()
        );
    }
}

// ---------------------------------------------------------------------------
// The MOLECULAR pipeline
// ---------------------------------------------------------------------------
//
// The two gates above are periodic, because that is where the seven live
// reductions were found. The route the CLI runs by default is the MOLECULAR
// one, and it was covered only indirectly: `bitparity_snapshots` pins its
// values, but every snapshot is taken at whatever pool size the test runner
// happened to have, so a pool-size dependence there would move the baseline
// and the recorded file together and never be seen.
//
// That gap matters now that the default pool size is a POLICY (design §12 (the thread-pool policy),
// `threads::configure_global_thread_pool`) rather than whatever rayon picked:
// a policy that changes the thread count is only safe to call a performance
// change if the molecular path is gated the same way the periodic one is.
// These two tests are that gate — one closed shell, one open shell, because
// the spin moments and the UHF exchange legs are their own summations.

/// A water DIMER, not a monomer: a monomer is small enough that several
/// parallel loops never split at all, so it cannot falsify a grouping bug.
/// The second molecule is rotated a quarter turn about `z` and offset off every
/// axis, so no pair distance and no component is degenerate by symmetry.
/// Positions are bohr, matching the `water()` fixture above.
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

/// Hydroxyl radical, a 9-electron doublet: the smallest fixture that puts the
/// UHF branch, the spin moments and the spin-resolved exchange legs on the
/// same gate as the closed-shell one.
fn hydroxyl_radical() -> Molecule {
    Molecule::with_charge_and_multiplicity(
        vec![
            Atom {
                atomic_number: 8,
                position: [0.0, 0.0, 0.0],
            },
            Atom {
                atomic_number: 1,
                position: [0.0, 0.0, 1.832_4],
            },
        ],
        0,
        2,
    )
    .expect("hydroxyl radical doublet")
}

/// Fingerprint `molecule` under every pool size in [`POOL_SIZES`] and assert
/// that not one bit moved.
///
/// The failure message names the remedy rather than the symptom, because a
/// moved bit here always has the same cause: a `fold`/`reduce`/`try_reduce`
/// that grouped a sum by thread count.
fn assert_pool_size_cannot_move_a_bit(what: &str, molecule: &Molecule) {
    let calculator = calculator();
    let mut reference: Option<Vec<u64>> = None;
    for threads in POOL_SIZES {
        let bits = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .expect("rayon pool")
            .install(|| fingerprint(&calculator, molecule));
        match reference.as_ref() {
            None => {
                eprintln!(
                    "{what}, threads {threads}: {} values fingerprinted",
                    bits.len()
                );
                reference = Some(bits);
            }
            Some(first) => {
                assert_eq!(
                    first.len(),
                    bits.len(),
                    "{what}, threads {threads}: the fingerprint changed length"
                );
                let moved = first
                    .iter()
                    .zip(bits.iter())
                    .filter(|(a, b)| a != b)
                    .count();
                eprintln!("{what}, threads {threads}: {moved} moved bits");
                assert_eq!(
                    moved,
                    0,
                    "{what}, threads {threads}: {moved} of {} values changed with the pool \
                     size. A parallel sum is grouping by thread count somewhere on the \
                     MOLECULAR path; find it and give it a FIXED partition with an ordered \
                     collect (the template is `hessian::frozen_h0aniso_analytic`)",
                    first.len()
                );
            }
        }
    }
}

#[test]
fn the_molecular_single_point_is_bit_identical_at_every_thread_count() {
    assert_pool_size_cannot_move_a_bit("water dimer", &water_dimer());
}

#[test]
fn the_open_shell_molecular_single_point_is_bit_identical_at_every_thread_count() {
    assert_pool_size_cannot_move_a_bit("hydroxyl radical", &hydroxyl_radical());
}
