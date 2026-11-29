// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Compare topology diagnostics at several meshes without setting an integer.
use gxtb_rs::periodic::Lattice;
use gxtb_rs::{Atom, GeneratedScfOptions, GxtbCalculator, Molecule, ParameterStore};
fn main() -> gxtb_rs::error::Result<()> {
    let calculator = GxtbCalculator::new(ParameterStore::from_path("data/parameters")?);
    for (name, z1, z2, a, fractional) in [
        ("LiF", 3, 9, 4.027, 0.5),
        ("NaCl", 11, 17, 5.64, 0.5),
        ("GaAs", 31, 33, 5.653, 0.25),
    ] {
        let a = a * gxtb_rs::molecule::BOHR_PER_ANGSTROM;
        let h = a / 2.0;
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
        .with_cell(Lattice::new([[0.0, h, h], [h, 0.0, h], [h, h, 0.0]])?);
        for mesh in [17usize, 33, 65] {
            match gxtb_rs::dfpt::report::wannier_flow_report(
                &calculator,
                &home,
                &GeneratedScfOptions::default(),
                [2; 3],
                0,
                1,
                0.0,
                mesh,
                mesh,
                None,
            ) {
                Ok(r) => println!(
                    "{name}: mesh={mesh} winding={} plaquette={:?} phase_step={} unitarity={} warnings={:?}",
                    r.chern_winding,
                    r.plaquette_chern,
                    r.worst_phase_step,
                    r.worst_unitarity_defect,
                    r.warnings
                ),
                Err(e) => println!("{name}: mesh={mesh} refused={e}"),
            }
        }
    }
    Ok(())
}
