// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Command-line report of the restricted open-shell reference (RO-g-xTB).

use crate::integrals::{
    PeriodicRoksRequest, RoksDriver, RoksReference, periodic_roks, restricted_open_shell_gradient,
};
use crate::response::apt::ElectricResponse;
use crate::{GeneratedScfOptions, GxtbCalculator, GxtbError, Molecule, Result};

const TOLERANCE: f64 = 1.0e-9;

/// The `--roks*` flags as parsed.
#[derive(Default)]
pub(super) struct Request {
    pub enabled: bool,
    pub hessian: bool,
    pub stress: bool,
}

impl Request {
    pub fn validate(&self, nn: bool) -> Result<()> {
        for (flag, given) in [
            ("--roks-hessian", self.hessian),
            ("--roks-stress", self.stress),
        ] {
            if given && !self.enabled {
                return Err(GxtbError::InvalidInput(format!(
                    "{flag} configures ROKS; add --roks"
                )));
            }
        }
        if nn && self.hessian {
            return Err(GxtbError::NotImplemented {
                feature: "the ROKS Hessian under an NN model (the network's second nuclear \
                          derivatives)"
                    .to_string(),
                stage: "RO-g-xTB (theory §31.10)".to_string(),
            });
        }
        if nn && self.stress {
            return Err(GxtbError::NotImplemented {
                feature: "the ROKS stress under an NN model (the strain derivative of the shifts)"
                    .to_string(),
                stage: "RO-g-xTB (theory §31.2b)".to_string(),
            });
        }
        Ok(())
    }

    /// `primitive` is the cell before a k mesh replicated it; the report is
    /// then per primitive cell.
    pub fn report(
        &self,
        calculator: &GxtbCalculator,
        molecule: &Molecule,
        primitive: Option<&Molecule>,
        options: &GeneratedScfOptions,
        nn: Option<&crate::nn::NnModel>,
    ) -> Result<()> {
        if !self.enabled {
            return Ok(());
        }
        if let Some(primitive) = primitive {
            return self.report_periodic(calculator, primitive, options, nn.is_some());
        }
        if self.stress {
            return Err(GxtbError::InvalidInput(
                "--roks-stress needs a periodic cell".to_string(),
            ));
        }
        let (reference, gradient) = match nn {
            Some(model) => {
                let mut options = options.clone();
                options.nn_shifts = None;
                let (reference, gradient, _, largest) = crate::nn::consistent_roks_calculate(
                    calculator, model, molecule, options, TOLERANCE,
                )?;
                println!(
                    "ROKS NN force chain: largest correction {largest:.3e} Eh/bohr (included in \
                     the gradient below)"
                );
                (reference, gradient)
            }
            None => restricted_open_shell_gradient(
                calculator,
                molecule,
                options,
                TOLERANCE,
                RoksDriver::Both,
            )?,
        };
        print_reference(&reference, "");
        println!(
            "ROKS total energy = {:.10} Eh; analytic gradient (Eh/bohr, W = C (eps + eps^T)/2 \
             C^T):",
            gradient.energy_total
        );
        print_gradient(&gradient.gradient);
        if self.hessian {
            let result = crate::response::mrsf::hessian::restricted_open_shell_hessian(
                calculator, molecule, options, TOLERANCE,
            )?;
            println!(
                "ROKS analytic Hessian (theory §31.10) [experimental]: permutation asymmetry max \
                 |H_ab - H_ba| = {:.3e} Eh/bohr^2 (measured, never symmetrized); orbital-response \
                 residual {:.3e}",
                result.asymmetry, result.max_residual
            );
            super::print_nuclear_hessian(&result.matrix, molecule)?;
            if let Some(electric) = &result.electric {
                print_electric(
                    "ROKS",
                    molecule,
                    &result.matrix,
                    electric,
                    options.electric_field,
                )?;
            }
        }
        Ok(())
    }

    fn report_periodic(
        &self,
        calculator: &GxtbCalculator,
        primitive: &Molecule,
        options: &GeneratedScfOptions,
        fixed_shifts: bool,
    ) -> Result<()> {
        let result = periodic_roks(
            calculator,
            primitive,
            options,
            TOLERANCE,
            PeriodicRoksRequest {
                gradient: true,
                stress: self.stress,
                hessian: self.hessian,
            },
        )?;
        print_reference(&result.supercell, " of the Born-von-Karman torus");
        println!(
            "ROKS k mesh {:?} ({} primitive cells); translation defect of the density {:.3e}",
            result.grid, result.replicas, result.translation_residual
        );
        println!(
            "ROKS total energy per primitive cell = {:.10} Eh; analytic gradient per primitive \
             cell (Eh/bohr{}):",
            result.energy_total,
            if fixed_shifts {
                ", at fixed NN shifts"
            } else {
                ""
            }
        );
        print_gradient(result.gradient.as_deref().unwrap_or_default());
        if let Some(stress) = result.stress {
            println!("ROKS analytic stress (1/V) dA/d(strain) (Eh/bohr^3):");
            for row in stress {
                println!(
                    "  {:>+18.10e} {:>+18.10e} {:>+18.10e}",
                    row[0], row[1], row[2]
                );
            }
        }
        if let (Some(hessian), Some(asymmetry)) = (&result.hessian, result.hessian_asymmetry) {
            println!(
                "ROKS analytic Hessian per primitive cell, cell-periodic displacements (theory \
                 §31.10) [experimental]: permutation asymmetry {asymmetry:.3e} Eh/bohr^2"
            );
            super::print_nuclear_hessian(hessian, primitive)?;
        }
        Ok(())
    }
}

fn print_reference(reference: &RoksReference, scope: &str) {
    println!();
    println!(
        "ROKS reference{scope} (theory §31.2{}): n_closed = {}, n_open = {}, E_el = {:.10} Eh \
         (UHF E_el = {:.10} Eh, E_ROKS - E_UHF = {:+.3e} Eh), {} cycles, converged {}, max |g| = \
         {:.3e}, multiplier asymmetry {:.3e}",
        if reference.kt > 0.0 {
            "a, restricted Mermin"
        } else {
            ""
        },
        reference.n_closed,
        reference.n_open,
        reference.free_energy_electronic,
        reference.uhf_energy_electronic,
        reference.free_energy_electronic - reference.uhf_energy_electronic,
        reference.cycles,
        reference.converged,
        reference.gradient_max,
        reference.multiplier_asymmetry
    );
    if !reference.uhf_converged {
        println!(
            "WARNING [roks] the UHF state the orbitals started from did not converge; its energy \
             above is that of its last densities"
        );
    }
}

fn print_gradient(gradient: &[[f64; 3]]) {
    for (atom, g) in gradient.iter().enumerate() {
        println!(
            "  {:4} {:>16.10} {:>16.10} {:>16.10}",
            atom + 1,
            g[0],
            g[1],
            g[2]
        );
    }
}

/// Dipole, polarizability, polar tensors and harmonic IR intensities of one
/// analytic Hessian, for the surfaces whose response is their own.
pub(super) fn print_electric(
    label: &str,
    molecule: &Molecule,
    hessian: &crate::matrix::Matrix,
    electric: &ElectricResponse,
    field: Option<[f64; 3]>,
) -> Result<()> {
    let [x, y, z] = electric.dipole;
    println!("{label} dipole moment (e bohr): {x:+.10e} {y:+.10e} {z:+.10e}");
    println!("# {label} static polarizability (bohr^3)");
    for row in &electric.polarizability {
        println!(
            "  {:>+18.10e} {:>+18.10e} {:>+18.10e}",
            row[0], row[1], row[2]
        );
    }
    println!("# {label} atomic polar tensors d(mu)/dR (e; atom, axis, mu_x, mu_y, mu_z)");
    for (coordinate, row) in electric.polar_tensor.iter().enumerate() {
        println!(
            "  {:4} {} {:>+18.10e} {:>+18.10e} {:>+18.10e}",
            coordinate / 3 + 1,
            ["x", "y", "z"][coordinate % 3],
            row[0],
            row[1],
            row[2]
        );
    }
    let modes = crate::vibrational::harmonic_modes_with_polar_tensor(
        molecule,
        hessian,
        &electric.polar_tensor,
        field,
        None,
    )?;
    println!("# {label} harmonic frequencies (cm^-1) and IR intensities (km/mol)");
    for mode in modes.iter().filter(|mode| !mode.rigid_body) {
        println!(
            "  {:>12.4} {:>14.6}",
            mode.frequency_cm,
            mode.ir_intensity_km_mol.unwrap_or(0.0)
        );
    }
    Ok(())
}
