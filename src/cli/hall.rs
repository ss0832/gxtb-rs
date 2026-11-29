// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Insulating Hall sheet and stack report.

use crate::dfpt::ground_state::ReferenceChannel;
use crate::dfpt::hall_crystal::{CrystalHallOptions, crystal_hall_conductivity};
use crate::error::{GxtbError, Result};
use crate::{GeneratedScfOptions, GxtbCalculator, Molecule};

#[derive(Default)]
pub(super) struct HallRequest {
    pub(super) geometry: Option<CrystalHallOptions>,
    spin: Option<ReferenceChannel>,
}

impl HallRequest {
    pub(super) fn parse(&mut self, args: &[String], i: &mut usize) -> Result<bool> {
        fn take<'a>(args: &'a [String], i: &mut usize) -> Result<&'a str> {
            *i += 1;
            args.get(*i).map(String::as_str).ok_or_else(|| {
                GxtbError::InvalidInput("missing crystal Hall option argument; see --help".into())
            })
        }
        fn pair(s: &str) -> Result<[usize; 2]> {
            let (a, b) = s.split_once(',').ok_or_else(|| {
                GxtbError::InvalidInput(format!(
                    "Hall plane and mesh use a comma-separated pair, got {s}"
                ))
            })?;
            let integer = |v: &str| {
                v.parse()
                    .map_err(|_| GxtbError::InvalidInput(format!("invalid Hall integer {v}")))
            };
            Ok([integer(a)?, integer(b)?])
        }
        let number = |s: &str| {
            s.parse::<f64>()
                .map_err(|_| GxtbError::InvalidInput(format!("invalid Hall value {s}")))
        };
        match args[*i].as_str() {
            "--hall-conductivity" => {
                let replication = super::parse_replication(
                    args,
                    i,
                    "--hall-conductivity",
                    "BvK crystal sampling",
                )?;
                let axes = pair(take(args, i)?)?;
                if axes.iter().any(|a| !(1..=3).contains(a)) {
                    return Err(GxtbError::InvalidInput(
                        "Hall reciprocal plane axes must be in 1..=3".into(),
                    ));
                }
                let plane = axes.map(|a| a - 1);
                let offset = number(take(args, i)?)?;
                let mesh = pair(take(args, i)?)?;
                let repeat_distance_bohr = number(take(args, i)?)?;
                let options = CrystalHallOptions {
                    replication,
                    plane,
                    offset,
                    mesh,
                    repeat_distance_bohr,
                    spin: None,
                };
                options.validate()?;
                self.geometry = Some(options);
            }
            "--hall-spin" => {
                self.spin = Some(match take(args, i)? {
                    "alpha" => ReferenceChannel::Alpha,
                    "beta" => ReferenceChannel::Beta,
                    s => {
                        return Err(GxtbError::InvalidInput(format!(
                            "--hall-spin requires alpha or beta, got {s}"
                        )));
                    }
                })
            }
            _ => return Ok(false),
        }
        Ok(true)
    }

    pub(super) fn validate(&self) -> Result<()> {
        if self.spin.is_some() && self.geometry.is_none() {
            return Err(GxtbError::InvalidInput(
                "--hall-spin requires --hall-conductivity".into(),
            ));
        }
        Ok(())
    }

    pub(super) fn evaluate(
        &self,
        calculator: &GxtbCalculator,
        molecule: &Molecule,
        scf: &GeneratedScfOptions,
    ) -> Result<()> {
        let Some(mut opts) = self.geometry else {
            return Ok(());
        };
        opts.spin = self.spin;
        let value = crystal_hall_conductivity(calculator, molecule, scf, &opts)?;
        println!(
            "Hall conductivity: ordered reciprocal axes {:?}, fractional offset {:.12}, mesh {:?}, repeat {:.12} bohr, converged {}",
            opts.plane.map(|a| a + 1),
            opts.offset.rem_euclid(1.),
            opts.mesh,
            opts.repeat_distance_bohr,
            value.converged
        );
        if let Some(residual) = value.scf_residual {
            println!("  SCF commutator RMS {residual:.12e}");
        }
        for c in &value.channels {
            if let Some(r) = &c.result {
                println!(
                    "  {} occupied {} spin weight {} Chern {} raw {:.12e} transverse {:?} max phase/pi {:.6e} worst link deficit {:.6e}",
                    c.channel.label(),
                    c.occupied_bands,
                    c.channel.f_max(),
                    r.chern.integer,
                    r.chern.value,
                    r.transverse_check,
                    r.chern.worst_plaquette_phase_over_pi,
                    r.chern.worst_link_deficit
                );
            } else {
                println!(
                    "  {} empty occupied manifold, zero sheet current",
                    c.channel.label()
                );
            }
        }
        println!(
            "  sheet conductance {:.12e} S",
            value.sheet_conductance_siemens
        );
        match value.stack_conductivity_siemens_per_metre {
            Some(bulk) => println!("  stack conductivity {bulk:.12e} S/m"),
            None => println!("  stack conductivity unavailable from the two sampled planes"),
        }
        for warning in &value.warnings {
            println!("{warning}");
        }
        Ok(())
    }
}
