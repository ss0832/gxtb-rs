// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Reproduce the closed-shell atomic semicore TSV with the native Gaussian
//! integral and radial RHF driver. Usage: ionic_semicore radial_count Z [Z ...].

use gxtb_rs::virtual_orbitals::atomic_radial::spherical_semicore;
use std::error::Error;

fn main() -> Result<(), Box<dyn Error>> {
    let mut args = std::env::args().skip(1);
    let radial: usize = args
        .next()
        .ok_or("usage: ionic_semicore radial_count Z [Z ...]")?
        .parse()?;
    let elements: Vec<u8> = args.map(|a| a.parse()).collect::<Result<_, _>>()?;
    if elements.is_empty() {
        return Err("a semicore element is required".into());
    }
    println!("# Z l atomic_RHF_energy_Eh orbital_energy_Eh exponent_bohr^-2 coefficient");
    eprintln!("# Z primitives cycle total_Eh delta_Eh occupied_virtual_Frobenius_Eh");
    for z in elements {
        let result = spherical_semicore(z, radial)?;
        for (i, cycle) in result.history.iter().enumerate() {
            eprintln!(
                "{z}\t{radial}\t{}\t{:.15e}\t{:.8e}\t{:.8e}",
                i + 1,
                cycle.energy_hartree,
                cycle.energy_change_hartree,
                cycle.orbital_gradient_hartree
            );
        }
        eprintln!(
            "# Z={z} minimum radial overlap {:.8e}",
            result.minimum_radial_overlap
        );
        for (shell, &e) in result.shells.iter().zip(&result.orbital_energies_hartree) {
            print!(
                "{z} {} {:.16e} {:.16e}",
                shell.angular_momentum, result.energy_hartree, e
            );
            for (&a, &c) in shell.exponents.iter().zip(&shell.coefficients) {
                print!(" {:.16e} {:.16e}", a, c);
            }
            println!();
        }
    }
    Ok(())
}
