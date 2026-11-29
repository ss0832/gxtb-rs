// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Fixed-geometry, spin-conserving electric-dipole transitions. Independent
//! PySCF/SciPy matrices and the actual unaugmented g-xTB Molden orbitals are
//! used by tools/reference_ionic_spectra.py. Each final magnetic sublevel,
//! including forbidden s-to-s and s-to-d transitions, is retained.

use gxtb_rs::{
    Atom, GxtbCalculator, Molecule, ParameterStore,
    integrals::GeneratedScfOptions,
    virtual_orbitals::{
        IonicVirtualOptions, ionic_parent_excitations, ionic_spin_orbit_excitations,
        ionic_virtual_orbitals,
    },
};

fn atomic_scf() -> GeneratedScfOptions {
    let mut options = GeneratedScfOptions::default();
    // These spectra test the ionic Hamiltonian on a stationary reference.
    options.scf.mixer = Some(gxtb_rs::accel::MixerKind::AdiisCdiis);
    options
}

#[test]
fn atomic_spin_orbit_multiplets_match_independent_spinor_matrices() {
    let calc = GxtbCalculator::new(ParameterStore::from_path("data/parameters").unwrap());
    let reference: Vec<Vec<f64>> = include_str!("fixtures/ionic_core/spin_orbit.tsv")
        .lines()
        .chain(include_str!("fixtures/ionic_core/spin_orbit_lr.tsv").lines())
        .filter(|line| !line.starts_with('#'))
        .map(|line| {
            line.split_whitespace()
                .map(|x| x.parse().unwrap())
                .collect()
        })
        .collect();
    for (z, layers_to_test) in [(87, &[3, 6, 8][..]), (88, &[3, 6, 8]), (103, &[3])] {
        let mol = Molecule::with_charge_and_multiplicity(
            vec![Atom {
                atomic_number: z,
                position: [0.0; 3],
            }],
            i32::from(z) - 87,
            2,
        )
        .unwrap();
        for &layers in layers_to_test {
            let options = IonicVirtualOptions {
                shells: layers,
                largest_exponent: 0.75,
                ratio: 2.5,
                ..Default::default()
            };
            let spectrum = ionic_spin_orbit_excitations(
                &calc,
                &mol,
                &atomic_scf(),
                &options,
                8,
            )
            .unwrap();
            assert_eq!(spectrum.initial_angular_momentum, usize::from(z == 103));
            assert_eq!(
                spectrum.initial_twice_total_angular_momentum,
                if z == 103 { 3 } else { 1 }
            );
            let rows: Vec<_> = reference
                .iter()
                .filter(|r| r[0] == f64::from(z) && r[1] == layers as f64)
                .collect();
            assert_eq!(rows.len(), spectrum.lines.len());
            let mut errors = [0.0_f64; 5];
            for (line, row) in spectrum.lines.iter().zip(rows) {
                assert_eq!(line.angular_momentum, row[4] as usize);
                assert_eq!(line.twice_total_angular_momentum, row[5] as usize);
                assert_eq!(line.multiplicity, row[5] as usize + 1);
                for (k, (actual, expected)) in [
                    spectrum.initial_orbital_energy_hartree,
                    line.final_orbital_energy_hartree,
                    line.excitation_energy_hartree,
                    line.oscillator_strength,
                ]
                .into_iter()
                .zip([row[3], row[6], row[7], row[8]])
                .enumerate()
                {
                    errors[k] = errors[k].max((actual - expected).abs());
                }
                for (actual, &expected) in
                    line.line_strength_e2_bohr2.iter().flatten().zip(&row[9..])
                {
                    errors[4] = errors[4].max((actual - expected).abs());
                }
            }
            println!(
                "Z={z}, layers={layers}, max errors [initial Eh, final Eh, gap Eh, oscillator f, Cartesian (e bohr)^2] {errors:?}"
            );
            assert!(
                errors.iter().all(|&error| error < 5e-8),
                "Z={z}, layers={layers}, spin-orbit errors {errors:?}"
            );
        }
    }
}

#[test]
fn lawrencium_twenty_three_primitives_matches_independent_stationary_core() {
    use gxtb_rs::virtual_orbitals::atomic_radial::spherical_semicore;
    let reference: Vec<Vec<f64>> = include_str!("fixtures/ionic_core/semicore23_lr.tsv")
        .lines()
        .filter(|line| !line.starts_with('#'))
        .map(|line| {
            line.split_whitespace()
                .map(|x| x.parse().unwrap())
                .collect()
        })
        .collect();
    let native = spherical_semicore(103, 23).unwrap();
    let last = native.history.last().unwrap();
    assert!(last.energy_change_hartree.abs() < 2e-12);
    assert!(last.orbital_gradient_hartree < 5e-9);
    assert!((native.energy_hartree - reference[0][2]).abs() < 2e-8);
    assert_eq!(native.shells.len(), reference.len());
    let mut energy_error = 0.0_f64;
    let mut overlap_error = 0.0_f64;
    for (i, (shell, &energy)) in native
        .shells
        .iter()
        .zip(&native.orbital_energies_hartree)
        .enumerate()
    {
        assert_eq!(shell.angular_momentum, reference[i][1] as usize);
        energy_error = energy_error.max((energy - reference[i][3]).abs());
        for (j, row) in reference.iter().enumerate() {
            if shell.angular_momentum != row[1] as usize {
                continue;
            }
            let mut overlap = 0.0;
            for (&a, &ca) in shell.exponents.iter().zip(&shell.coefficients) {
                for p in row[4..].chunks_exact(2) {
                    let (b, cb) = (p[0], p[1]);
                    overlap += ca
                        * cb
                        * (2.0 * (a * b).sqrt() / (a + b))
                            .powf(shell.angular_momentum as f64 + 1.5);
                }
            }
            let expected = if i == j { 1.0 } else { 0.0 };
            overlap_error = overlap_error.max((overlap.abs() - expected).abs());
        }
    }
    println!(
        "Lr 23 primitive native vs independent complete occupied block, max energy error {energy_error:e} Eh, overlap error {overlap_error:e}"
    );
    assert!(energy_error < 2e-7);
    assert!(overlap_error < 2e-8);
}

// A degenerate p multiplet may rotate under a change of eigensolver. Its
// Cartesian dipole tensor summed over the complete multiplet is invariant.
// A spherical s parent requires all three diagonal entries to agree and
// all six off-diagonal entries to vanish.
fn check_polarizations(energy: &[f64], strength: &[f64], dipole: impl Fn(usize, usize) -> f64) {
    let mut start = 0;
    while start < energy.len() {
        let end = energy.partition_point(|e| *e - energy[start] < 1e-9);
        let isotropic = (start..end)
            .map(|i| strength[i] / (2. * energy[i]))
            .sum::<f64>();
        for d in 0..3 {
            for e in 0..3 {
                let actual = (start..end)
                    .map(|i| dipole(i, d) * dipole(i, e))
                    .sum::<f64>();
                let expected = if d == e { isotropic } else { 0. };
                assert!((actual - expected).abs() < 3e-8);
            }
        }
        start = end;
    }
}

#[test]
fn spin_channel_excitations_of_na_fr_and_ra_plus() {
    let calculator = GxtbCalculator::new(ParameterStore::from_path("data/parameters").unwrap());
    let scf = GeneratedScfOptions::default();
    let golden: Vec<Vec<f64>> = include_str!("fixtures/ionic_core/spectra.tsv")
        .lines()
        .map(|s| s.split_whitespace().map(|v| v.parse().unwrap()).collect())
        .collect();
    for (z, charge) in [(11, 0), (87, 0), (88, 1)] {
        let atom = Molecule::with_charge_and_multiplicity(
            vec![Atom {
                atomic_number: z,
                position: [0.; 3],
            }],
            charge,
            2,
        )
        .unwrap();
        for layers in [3, 6, 8] {
            let options = IonicVirtualOptions {
                shells: layers,
                largest_exponent: 0.75,
                ratio: 2.5,
                max_l: 1,
                ..Default::default()
            };
            let orbitals = ionic_virtual_orbitals(&calculator, &atom, &scf, &options).unwrap();
            let attached = orbitals.optical_excitations(8).unwrap();
            let parent = ionic_parent_excitations(&calculator, &atom, &scf, &options, 8).unwrap();
            assert!(parent.parent_overlap_error < 1e-10);
            assert_eq!(attached.initial_energies_hartree.len(), 1);
            check_polarizations(
                &parent.energies_hartree,
                &parent.oscillator_strengths,
                |a, d| parent.dipoles[(a, d)],
            );
            check_polarizations(
                attached.energy_gaps_hartree.data(),
                &attached.oscillator_strengths,
                |a, d| attached.dipoles[d][(0, a)],
            );
            let mut max: f64 = 0.;
            for row in golden
                .iter()
                .filter(|r| r[0] == f64::from(z) && r[2] == layers as f64)
            {
                let i = row[3] as usize;
                for (k, actual) in [
                    attached.energy_gaps_hartree[(0, i)],
                    attached.oscillator_strengths[i],
                    parent.energies_hartree[i],
                    parent.oscillator_strengths[i],
                ]
                .into_iter()
                .enumerate()
                {
                    max = max.max((actual - row[4 + k]).abs());
                }
            }
            assert!(max < 3e-8, "Z={z} layers={layers}, maximum error {max:e}");
        }
    }
}

#[test]
fn public_attachment_solver_covers_every_standard_element() {
    let calc = GxtbCalculator::new(ParameterStore::from_path("data/parameters").unwrap());
    let scf = atomic_scf();
    let options = IonicVirtualOptions {
        shells: 1,
        largest_exponent: 0.75,
        ratio: 2.5,
        ..Default::default()
    };
    for z in 1..=103 {
        let refcore = match z {
            1..=2 => 0,
            3..=10 => 2,
            11..=18 => 10,
            19..=29 => 18,
            30..=36 => 28,
            37..=47 => 36,
            48..=54 => 46,
            55..=71 => 54,
            72..=79 => 68,
            80..=86 => 78,
            _ => 86,
        };
        let (charge, mult) = if z == 18 {
            (0, 1)
        } else {
            (i32::from(z) - refcore - 1, 2)
        };
        let molecule = Molecule::with_charge_and_multiplicity(
            vec![Atom {
                atomic_number: z,
                position: [0.; 3],
            }],
            charge,
            mult,
        )
        .unwrap();
        let r = ionic_virtual_orbitals(&calc, &molecule, &scf, &options)
            .unwrap_or_else(|e| panic!("Z={z} {e}"));
        assert_eq!(
            r.core_electrons.iter().sum::<usize>(),
            (i32::from(z) - charge - 1) as usize
        );
        assert!(r.coefficients.nrows() >= r.original_ao_count + 4);
        assert!(r.projected_residual_hartree < 1e-9 && r.core_overlap_error < 1e-8);
    }
}

#[test]
fn parent_and_attachment_multiplets_with_twenty_six_restored_electrons() {
    let calc = GxtbCalculator::new(ParameterStore::from_path("data/parameters").unwrap());
    let scf = atomic_scf();
    let options = IonicVirtualOptions {
        shells: 3,
        largest_exponent: 0.75,
        ratio: 2.5,
        ..Default::default()
    };
    let rows: Vec<Vec<f64>> = include_str!("fixtures/ionic_core/f_block.tsv")
        .lines()
        .map(|s| s.split_whitespace().map(|n| n.parse().unwrap()).collect())
        .collect();
    for (z, q) in [(58, 3), (92, 5), (103, 16)] {
        let mol = Molecule::with_charge_and_multiplicity(
            vec![Atom {
                atomic_number: z,
                position: [0.; 3],
            }],
            q,
            2,
        )
        .unwrap();
        let r = ionic_virtual_orbitals(&calc, &mol, &scf, &options).unwrap();
        assert_eq!(r.frozen_core_orbitals, 13);
        let attached = r.optical_excitations(8).unwrap();
        let parent = ionic_parent_excitations(&calc, &mol, &scf, &options, 8).unwrap();
        for row in rows.iter().filter(|row| row[0] == f64::from(z)) {
            let (start, end) = (row[3] as usize, row[4] as usize);
            let energies = if row[2] == 0. {
                &attached.energy_gaps_hartree.data()[..attached.energy_gaps_hartree.ncols()]
            } else {
                &parent.energies_hartree
            };
            let f = if row[2] == 0. {
                &attached.oscillator_strengths
            } else {
                &parent.oscillator_strengths
            };
            let mean = energies[start..end].iter().sum::<f64>() / (end - start) as f64;
            let total = f[start..end].iter().sum::<f64>();
            assert!(
                (mean - row[5]).abs() < 1e-8,
                "Z={z} energies {mean} vs {}",
                row[5]
            );
            assert!(
                (total - row[6]).abs() < 1e-7,
                "Z={z} strengths {total} vs {}",
                row[6]
            );
        }
    }
}

#[test]
fn molecular_na_h_spectra_with_relaxed_spectators() {
    let calc = GxtbCalculator::new(ParameterStore::from_path("data/parameters").unwrap());
    let mol = Molecule::with_charge_and_multiplicity(
        vec![
            Atom {
                atomic_number: 11,
                position: [0.; 3],
            },
            Atom {
                atomic_number: 1,
                position: [0., 0., 3.57],
            },
        ],
        0,
        1,
    )
    .unwrap();
    let mut scf = GeneratedScfOptions::default();
    // Compare the actual relaxed spin density with a separate Molden export.
    // Converge both beyond the MO/density reconstruction uncertainty.
    scf.scf.energy_tolerance = 1e-12;
    scf.scf.density_tolerance = 1e-10;
    scf.scf.residual_tolerance = 1e-10;
    let options = IonicVirtualOptions {
        shells: 1,
        largest_exponent: 0.75,
        ratio: 2.5,
        ..Default::default()
    };
    let attachment = ionic_virtual_orbitals(&calc, &mol, &scf, &options)
        .unwrap()
        .optical_excitations(12)
        .unwrap();
    let parent = ionic_parent_excitations(&calc, &mol, &scf, &options, 12).unwrap();
    let rows: Vec<Vec<f64>> = include_str!("fixtures/ionic_core/nah.tsv")
        .lines()
        .map(|s| s.split_whitespace().map(|x| x.parse().unwrap()).collect())
        .collect();
    assert_eq!(rows.len(), parent.energies_hartree.len());
    let mut error: f64 = 0.;
    for (i, expected) in rows.iter().enumerate() {
        for (a, b) in [
            attachment.energy_gaps_hartree[(0, i)],
            attachment.oscillator_strengths[i],
            parent.energies_hartree[i],
            parent.oscillator_strengths[i],
        ]
        .into_iter()
        .zip(expected)
        {
            error = error.max((a - b).abs());
        }
    }
    assert!(
        error < 2e-8,
        "maximum independent NaH spectral error {error:e}"
    );
}
