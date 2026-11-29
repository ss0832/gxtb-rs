// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Command-line controls for molecular active-space Faraday C.

use crate::magnetic::MolecularCurieOptions;
use crate::{GxtbError, Result};

#[derive(Default)]
pub(super) struct Request {
    bands: Option<usize>,
    guide_charge: Option<i32>,
    active_orbitals: Option<usize>,
    frozen_orbitals: Option<usize>,
    temperature_kelvin: Option<f64>,
}

impl Request {
    pub(super) fn parse(&mut self, args: &[String], index: &mut usize) -> Result<()> {
        let flag = &args[*index];
        *index += 1;
        let value = args
            .get(*index)
            .ok_or_else(|| GxtbError::InvalidInput(format!("{flag} requires a value")))?;
        let invalid = || GxtbError::InvalidInput(format!("invalid {flag} value {value:?}"));
        match flag.as_str() {
            "--molecular-mcd-curie" => self.bands = Some(value.parse().map_err(|_| invalid())?),
            "--mcd-guide-charge" => self.guide_charge = Some(value.parse().map_err(|_| invalid())?),
            "--mcd-active-orbitals" => {
                self.active_orbitals = Some(value.parse().map_err(|_| invalid())?)
            }
            "--mcd-frozen-orbitals" => {
                self.frozen_orbitals = Some(value.parse().map_err(|_| invalid())?)
            }
            "--mcd-temperature" => {
                self.temperature_kelvin = Some(value.parse().map_err(|_| invalid())?)
            }
            _ => return Err(invalid()),
        }
        Ok(())
    }

    pub(super) fn options(&self) -> Result<Option<MolecularCurieOptions>> {
        let Some(bands) = self.bands else {
            if self.guide_charge.is_some()
                || self.active_orbitals.is_some()
                || self.frozen_orbitals.is_some()
                || self.temperature_kelvin.is_some()
            {
                return Err(GxtbError::InvalidInput(
                    "the molecular Curie controls require --molecular-mcd-curie N".into(),
                ));
            }
            return Ok(None);
        };
        let guide_charge = self.guide_charge.ok_or_else(|| {
            GxtbError::InvalidInput("--molecular-mcd-curie requires --mcd-guide-charge Q".into())
        })?;
        let active_orbitals = self.active_orbitals.ok_or_else(|| {
            GxtbError::InvalidInput("--molecular-mcd-curie requires --mcd-active-orbitals N".into())
        })?;
        Ok(Some(MolecularCurieOptions {
            guide_charge,
            active_orbitals,
            frozen_orbitals: self.frozen_orbitals.unwrap_or(0),
            bands,
            temperature_kelvin: self.temperature_kelvin.unwrap_or(300.0),
        }))
    }
}
