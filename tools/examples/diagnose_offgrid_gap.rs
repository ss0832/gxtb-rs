// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Sample the occupied/virtual gap without using Berry link phases.
use gxtb_rs::periodic::band_report::{BandsDosOptions, bands_and_dos};
use gxtb_rs::periodic::{Lattice, supercell};
use gxtb_rs::{Atom, GeneratedScfOptions, GxtbCalculator, Molecule, ParameterStore};

fn main() -> gxtb_rs::error::Result<()> {
    let calculator = GxtbCalculator::new(ParameterStore::from_path("data/parameters")?);
    for (name, z1, z2, a, fractional) in [
        ("LiF", 3, 9, 4.027, 0.5),
        ("NaF", 11, 9, 4.635, 0.5),
        ("NaCl", 11, 17, 5.64, 0.5),
        ("KF", 19, 9, 5.347, 0.5),
        ("KCl", 19, 17, 6.291, 0.5),
        ("GaAs", 31, 33, 5.653, 0.25),
    ] {
        if std::env::args().nth(1).is_some_and(|s| s != name) {
            continue;
        }
        let a = a * gxtb_rs::molecule::BOHR_PER_ANGSTROM;
        let h = a / 2.0;
        let cell = Lattice::new([[0.0, h, h], [h, 0.0, h], [h, h, 0.0]])?;
        let home = Molecule::new(
            vec![
                Atom {
                    atomic_number: z1,
                    position: [0.0; 3],
                },
                Atom {
                    atomic_number: z2,
                    position: [a * fractional; 3],
                },
            ],
            0,
        )?
        .with_cell(cell.clone());
        let molecule = supercell(&home, [2; 3])?;
        let mut options = GeneratedScfOptions::default();
        options.kpoint_grid = Some([2; 3]);
        options.include_derivative_buffers = false;
        let state = calculator.generate_scf_state(&molecule, options)?;
        assert!(state.scf.converged && state.scc_converged);
        let ground = gxtb_rs::dfpt::ground_state::BlochGroundState::from_supercell_state(
            &state, &molecule, [2; 3],
        )?;
        let occupied = ground.occupied_bands()?;
        for mesh in [17usize, 32] {
            let path = (0..mesh)
                .flat_map(|i| {
                    (0..mesh).map(move |j| {
                        format!("{},{},0", i as f64 / mesh as f64, j as f64 / mesh as f64)
                    })
                })
                .collect::<Vec<_>>()
                .join(":");
            let report = bands_and_dos(
                &state,
                &molecule,
                Some(&cell),
                Some([2; 3]),
                &BandsDosOptions {
                    band_path: Some(&path),
                    points_per_segment: 2,
                    bands_save: None,
                    dos: false,
                    dos_broadening_ev: 0.1,
                    dos_points: 51,
                    dos_save: None,
                },
            )?;
            let bands = report.band_path.unwrap();
            let mut minimum = f64::INFINITY;
            let mut point = 0;
            for (i, energies) in bands.energies.iter().enumerate() {
                let gap = energies[occupied] - energies[occupied - 1];
                if gap < minimum {
                    minimum = gap;
                    point = i;
                }
            }
            println!(
                "{name}: mesh={mesh} occupied={occupied} minimum_gap={minimum:.12e} Eh k={:?}",
                [point / mesh, point % mesh].map(|x| x as f64 / mesh as f64)
            );
        }
        let mesh = 1001usize;
        let path = (0..mesh)
            .map(|i| format!("{0},{0},0", i as f64 / (mesh - 1) as f64))
            .collect::<Vec<_>>()
            .join(":");
        let report = bands_and_dos(
            &state,
            &molecule,
            Some(&cell),
            Some([2; 3]),
            &BandsDosOptions {
                band_path: Some(&path),
                points_per_segment: 2,
                bands_save: None,
                dos: false,
                dos_broadening_ev: 0.1,
                dos_points: 51,
                dos_save: None,
            },
        )?;
        let mut minimum = f64::INFINITY;
        let mut point = 0;
        for (i, e) in report.band_path.unwrap().energies.iter().enumerate() {
            let gap = e[occupied] - e[occupied - 1];
            if gap < minimum {
                minimum = gap;
                point = i;
            }
        }
        println!(
            "{name}: diagonal minimum_gap={minimum:.12e} Eh k={:.6}",
            point as f64 / (mesh - 1) as f64
        );
    }
    Ok(())
}
