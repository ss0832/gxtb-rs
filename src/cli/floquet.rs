// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Command-line controls for the molecular fixed-Hamiltonian Floquet calculation.
//! The frequency, phase and harmonic output conventions are defined in docs/floquet-validation.md
//! and follow Sambe (1973), DOI 10.1103/PhysRevA.7.2203.

use crate::floquet::{FloquetOptions, FloquetSpectrum, UnrestrictedFloquetSpectrum};
use crate::{GxtbError, Result};

#[derive(Default)]
pub(super) struct Request {
    drive: Option<[f64; 2]>,
    polarization: Option<[f64; 3]>,
    cutoff: Option<usize>,
    harmonics: Option<usize>,
    phase: Option<f64>,
    ramp_steps: Option<usize>,
}

impl Request {
    pub(super) fn parse(&mut self, args: &[String], index: &mut usize) -> Result<()> {
        let flag = &args[*index];
        *index += 1;
        let value = args.get(*index).ok_or_else(|| GxtbError::InvalidInput(format!("{flag} requires a value")))?;
        let bad = || GxtbError::InvalidInput(format!("invalid {flag} value '{value}'"));
        match flag.as_str() {
            "--floquet" => self.drive = Some(super::parse_float_list(value, flag)?.try_into().map_err(|_| GxtbError::InvalidInput("--floquet expects OMEGA,FIELD in atomic units".into()))?),
            "--floquet-polarization" => self.polarization = Some(super::parse_float_list(value, flag)?.try_into().map_err(|_| bad())?),
            "--floquet-cutoff" => self.cutoff = Some(value.parse().map_err(|_| bad())?),
            "--floquet-harmonics" => self.harmonics = Some(value.parse().map_err(|_| bad())?),
            "--floquet-phase" => self.phase = Some(value.parse().map_err(|_| bad())?),
            "--floquet-ramp-steps" => self.ramp_steps = Some(value.parse().map_err(|_| bad())?),
            _ => return Err(bad()),
        }
        Ok(())
    }

    pub(super) fn options(&self) -> Result<Option<FloquetOptions>> {
        let Some([omega, field]) = self.drive else {
            if self.polarization.is_some() || self.cutoff.is_some() || self.harmonics.is_some()
                || self.phase.is_some() || self.ramp_steps.is_some() {
                return Err(GxtbError::InvalidInput("Floquet controls require --floquet OMEGA,FIELD".into()));
            }
            return Ok(None);
        };
        Ok(Some(FloquetOptions {
            omega, field,
            polarization: self.polarization.unwrap_or([0.0, 0.0, 1.0]),
            cutoff: self.cutoff.unwrap_or(4),
            harmonic_order: self.harmonics.unwrap_or(3),
            phase: self.phase.unwrap_or(0.0),
            ramp_steps: self.ramp_steps.unwrap_or(6),
        }))
    }
}

pub(super) fn print_spectrum(result: &FloquetSpectrum) {
    println!("molecular Floquet spectrum (fixed Hamiltonian, atomic units)");
    println!("  field-free and unfolded quasienergies (Eh), one row per physical orbital:");
    for (i, (&energy, &quasi)) in result.field_free_energies.iter().zip(&result.all_quasienergies).enumerate() {
        println!("  orbital {i} {energy:.12e} {quasi:.12e}  shift {:+.12e}", quasi - energy);
    }
    println!("  converged = {}", result.converged());
    println!("  period-averaged virtual population = {:.12e} electrons", result.virtual_population);
    println!("  electronic rectified dipole (au) = {:?}", result.rectified_dipole);
    println!("  harmonic  Re(x,y,z)  Im(x,y,z) (electronic dipole, au)");
    for (order, (re, im)) in result.harmonics_real.iter().zip(&result.harmonics_imag).enumerate() {
        println!("  harmonic {order} {:.12e} {:.12e} {:.12e} {:.12e} {:.12e} {:.12e}", re[0], re[1], re[2], im[0], im[1], im[2]);
    }
    println!("  residual {:.3e} Eh, outer-sector weight {:.3e}, charge error {:.3e}, minimum continuation overlap {:.6}", result.residual, result.boundary_weight, result.max_charge_error, result.min_continuation_overlap);
}

/// An unrestricted reference: each spin channel as [`print_spectrum`] prints a
/// restricted one, then the spin-summed observables.
pub(super) fn print_unrestricted_spectrum(result: &UnrestrictedFloquetSpectrum) {
    for (name, channel) in [("alpha", &result.alpha), ("beta", &result.beta)] {
        match channel {
            Some(channel) => {
                println!("{name} spin channel:");
                print_spectrum(channel);
            }
            None => println!("{name} spin channel: no electrons"),
        }
    }
    println!("unrestricted molecular Floquet, spin-summed observables (atomic units)");
    println!("  converged = {}", result.converged());
    println!("  period-averaged virtual population = {:.12e} electrons", result.virtual_population);
    println!("  electronic rectified dipole (au) = {:?}", result.rectified_dipole);
    println!("  harmonic  Re(x,y,z)  Im(x,y,z) (electronic dipole, au)");
    for (order, (re, im)) in result.harmonics_real.iter().zip(&result.harmonics_imag).enumerate() {
        println!("  harmonic {order} {:.12e} {:.12e} {:.12e} {:.12e} {:.12e} {:.12e}", re[0], re[1], re[2], im[0], im[1], im[2]);
    }
}
