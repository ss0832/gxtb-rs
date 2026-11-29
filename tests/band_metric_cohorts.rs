// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Off-grid overlap regression on five actual crystals, including the Si path
//! where the finite minimum-image overlap interpolation was indefinite.
use gxtb_rs::periodic::band_report::{BandsDosOptions, bands_and_dos};
use gxtb_rs::periodic::{Lattice, supercell};
use gxtb_rs::{Atom, GeneratedScfOptions, GxtbCalculator, Molecule, ParameterStore};

#[test]
fn five_crystals_have_finite_time_reversal_symmetric_off_grid_bands() {
    let calculator = GxtbCalculator::new(ParameterStore::from_path("data/parameters").unwrap());
    for (name, first, second, a, fractional) in [
        ("Si", 14, 14, 5.431, 0.25),
        ("GaAs", 31, 33, 5.653, 0.25),
        ("diamond", 6, 6, 3.567, 0.25),
        ("LiF", 3, 9, 4.027, 0.5),
        ("NaCl", 11, 17, 5.64, 0.5),
    ] {
        let a = a * gxtb_rs::molecule::BOHR_PER_ANGSTROM;
        let h = a / 2.0;
        let cell = Lattice::new([[0.0, h, h], [h, 0.0, h], [h, h, 0.0]]).unwrap();
        let home = Molecule::new(
            vec![
                Atom {
                    atomic_number: first,
                    position: [0.0; 3],
                },
                Atom {
                    atomic_number: second,
                    position: [a * fractional; 3],
                },
            ],
            0,
        )
        .unwrap()
        .with_cell(cell.clone());
        let molecule = supercell(&home, [2; 3]).unwrap();
        let mut options = GeneratedScfOptions::default();
        options.kpoint_grid = Some([2; 3]);
        options.include_derivative_buffers = false;
        let state = calculator.generate_scf_state(&molecule, options).unwrap();
        assert!(
            state.scf.converged && state.scc_converged,
            "{name}: reference"
        );
        let forward = bands_and_dos(
            &state,
            &molecule,
            Some(&cell),
            Some([2; 3]),
            &BandsDosOptions {
                band_path: Some("G:0.5,0.5,0:0.5,0.25,0.75:0.5,0.5,0.5:G"),
                points_per_segment: 11,
                bands_save: None,
                dos: false,
                dos_broadening_ev: 0.1,
                dos_points: 51,
                dos_save: None,
            },
        )
        .unwrap_or_else(|e| panic!("{name}: {e}"));
        let backward = bands_and_dos(
            &state,
            &molecule,
            Some(&cell),
            Some([2; 3]),
            &BandsDosOptions {
                band_path: Some("G:-0.5,-0.5,0:-0.5,-0.25,-0.75:-0.5,-0.5,-0.5:G"),
                points_per_segment: 11,
                bands_save: None,
                dos: false,
                dos_broadening_ev: 0.1,
                dos_points: 51,
                dos_save: None,
            },
        )
        .unwrap();
        let plus = forward.band_path.unwrap();
        let minus = backward.band_path.unwrap();
        let mut error = 0.0f64;
        for (a, b) in plus.energies.iter().zip(&minus.energies) {
            for (x, y) in a.iter().zip(b) {
                assert!(x.is_finite());
                error = error.max((x - y).abs());
            }
        }
        eprintln!("{name}: off-grid time-reversal error {error:.3e} Eh");
        assert!(error < 1.0e-9, "{name}: {error}");
    }
}

#[test]
fn five_ionic_wannier_flows_have_consistent_zero_chern() {
    let calculator = GxtbCalculator::new(ParameterStore::from_path("data/parameters").unwrap());
    for (name, first, second, a) in [
        ("LiF", 3, 9, 4.027),
        ("NaF", 11, 9, 4.635),
        ("NaCl", 11, 17, 5.64),
        ("KF", 19, 9, 5.347),
        ("KCl", 19, 17, 6.291),
    ] {
        let h = a * gxtb_rs::molecule::BOHR_PER_ANGSTROM / 2.0;
        let home = Molecule::new(
            vec![
                Atom {
                    atomic_number: first,
                    position: [0.0; 3],
                },
                Atom {
                    atomic_number: second,
                    position: [h; 3],
                },
            ],
            0,
        )
        .unwrap()
        .with_cell(Lattice::new([[0.0, h, h], [h, 0.0, h], [h, h, 0.0]]).unwrap());
        let result = gxtb_rs::dfpt::report::wannier_flow_report(
            &calculator,
            &home,
            &GeneratedScfOptions::default(),
            [2; 3],
            0,
            1,
            0.0,
            17,
            17,
            None,
        );
        let flow = result.unwrap_or_else(|error| panic!("{name} off-grid Wannier flow: {error}"));
        assert!(
            flow.centres
                .iter()
                .flatten()
                .all(|x| x.is_finite() && *x >= 0.0 && *x < 1.0)
        );
        // The raw finite-mesh Wilson product loses norm between k points.
        // Its polar factor supplies the phases; the determinant/eigenphase
        // identity is the numerical gate, while the raw defect is retained
        // as a mesh diagnostic.
        assert!(
            flow.worst_sum_defect < 1.0e-8,
            "{name}: phase sum {}",
            flow.worst_sum_defect
        );
        assert_eq!(
            flow.chern_winding, 0,
            "{name}: time-reversal-symmetric crystal"
        );
        assert_eq!(
            flow.plaquette_chern,
            Some(0),
            "{name}: independent Chern route {:?}",
            flow.messages
        );
        if flow.worst_unitarity_defect > 0.5 {
            assert!(
                flow.warnings
                    .iter()
                    .any(|s| s.contains("away from unitary")),
                "{name}: mesh diagnostic missing"
            );
        }
        eprintln!(
            "{name}: Wannier metric unitarity={:e}; Chern={}",
            flow.worst_unitarity_defect, flow.chern_winding
        );
    }
}
