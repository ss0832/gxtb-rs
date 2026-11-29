// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Joint geometry/density derivatives of the molecular SCF solvent.
//! ALPB/CPCM are quadratic in charge; CPCM-X SCF also carries the nonlinear
//! restoring potential. Post-SCF response solves use the conductor alone.
use super::{SolvationMethod, SolvationRequest};
use crate::error::{GxtbError, Result};
use crate::jet::Jet;

/// Molecular solvent requests carried by the joint Jet functional.
pub(crate) fn supported(request: Option<&SolvationRequest>) -> bool {
    request.is_some()
}

/// Public energy derivatives must include the restoring correction, whereas
/// internal post-SCF response solves deliberately differentiate its reference.
pub(crate) fn require_total_response(request: Option<&SolvationRequest>) -> Result<()> {
    if request.is_some_and(|r| r.cpcmx.is_some()) {
        return Err(GxtbError::NotImplemented {
            feature: "third/fourth nuclear derivatives of the complete CPCM-X restoring free energy (returning the conductor reference would omit the correction)".into(),
            stage: "CPCM-X high-order restoring response".into(),
        });
    }
    Ok(())
}

/// The polynomial kernel-geometry contractions lack the displacement
/// derivatives of the restoring surface and charge maps. Molecular Taylor
/// response carries those geometry derivatives in its joint Fock.
pub(crate) fn require_polynomial_kernel(request: Option<&SolvationRequest>) -> Result<()> {
    if request
        .and_then(|r| r.cpcmx.as_ref())
        .is_some_and(|x| x.mode == super::cpcmx::CpcmxMode::SelfConsistent)
    {
        return Err(GxtbError::NotImplemented {
            feature: "nonlinear CPCM-X in the polynomial higher-density kernel; use the molecular nuclear Taylor response".into(),
            stage: "CPCM-X mixed density response".into(),
        });
    }
    Ok(())
}

pub(crate) fn energy_potential<const D: usize, const O: usize, const N: usize>(
    request: &SolvationRequest,
    positions: &[[Jet<D, O, N>; 3]],
    numbers: &[u8],
    charges: &[Jet<D, O, N>],
) -> Result<(Jet<D, O, N>, Vec<Jet<D, O, N>>)> {
    if request
        .cpcmx
        .as_ref()
        .is_some_and(|x| x.mode == super::cpcmx::CpcmxMode::SelfConsistent)
    {
        return Ok((
            super::cpcmx::energy_jet(request, positions, numbers, charges, true)?,
            super::cpcmx::charge_potential_jet(request, positions, numbers, charges)?,
        ));
    }
    if !supported(Some(request)) {
        return Err(GxtbError::InvalidInput(
            "nonquadratic CPCM-X requires its restoring response".into(),
        ));
    }
    let (constant, potential) = match request.method {
        SolvationMethod::Alpb => {
            let state =
                super::gb::build_state(&request.model, positions, numbers, request.grid_size)?;
            let potential = state
                .operator
                .iter()
                .map(|row| {
                    row.iter()
                        .zip(charges)
                        .fold(Jet::constant(0.0), |sum, (k, q)| sum + *k * *q)
                })
                .collect();
            (state.constant_energy, potential)
        }
        SolvationMethod::Cpcm => {
            let (_, potential) = super::cpcm::surface_charge_jet(
                &request.model,
                positions,
                numbers,
                charges,
                request.grid_size,
            )?;
            (Jet::constant(0.0), potential)
        }
    };
    let energy = charges
        .iter()
        .zip(&potential)
        .fold(constant, |sum, (q, v)| sum + *q * *v * 0.5);
    Ok((energy, potential))
}
