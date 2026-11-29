// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Intrinsic Hall response of the occupied crystal bands on an oriented plane.
//! For the TKNN conductance and lattice plaquette construction see [`super::hall`].

use super::dk_sternheimer::BlochImages;
use super::field::primitive_ao_positions;
use super::ground_state::{BlochGroundState, ReferenceChannel};
use super::hall::{CrystalManifold, HallConductivity, hall_conductivity_at};
use super::report::supercell_state;
use crate::error::{GxtbError, Result};
use crate::{GeneratedScfOptions, GxtbCalculator, Molecule};

/// Reciprocal coordinates are fractional. The layer repeat is perpendicular
/// to the requested plane and is independent of the BvK replication.
#[derive(Clone, Copy, Debug)]
pub struct CrystalHallOptions {
    pub replication: [usize; 3],
    pub plane: [usize; 2],
    pub offset: f64,
    pub mesh: [usize; 2],
    pub repeat_distance_bohr: f64,
    /// Omit to sum all occupied spin channels.
    pub spin: Option<ReferenceChannel>,
}

impl CrystalHallOptions {
    pub fn validate(&self) -> Result<()> {
        if self.replication.contains(&0)
            || self.mesh.iter().any(|&n| n < 3)
            || self.plane.iter().any(|&a| a >= 3)
            || self.plane[0] == self.plane[1]
            || !self.offset.is_finite()
            || !(self.repeat_distance_bohr.is_finite() && self.repeat_distance_bohr > 0.)
        {
            return Err(GxtbError::InvalidInput("crystal Hall response requires positive replication, distinct reciprocal axes in 0..3, a finite transverse offset, a mesh of at least 3 by 3, and a positive finite repeat distance in bohr".into()));
        }
        Ok(())
    }
}

#[derive(Clone, Debug)]
pub struct CrystalHallChannel {
    pub channel: ReferenceChannel,
    pub occupied_bands: usize,
    /// An empty band manifold carries exactly zero current.
    pub result: Option<HallConductivity>,
}

#[derive(Clone, Debug)]
pub struct CrystalHallReport {
    pub channels: Vec<CrystalHallChannel>,
    pub sheet_conductance_siemens: f64,
    /// Conversion using the supplied repeat when both sampled Chern indices agree.
    pub stack_conductivity_siemens_per_metre: Option<f64>,
    pub converged: bool,
    /// Last commutator RMS of the electronic reference, in atomic units.
    pub scf_residual: Option<f64>,
    pub warnings: Vec<String>,
}

/// Compute a spin-summed or spin-resolved insulating Hall sheet. A matched
/// off-grid Bloch overlap preserves the occupied-projector metric at the
/// ends of each link. The fully occupied restricted spatial manifold carries
/// both spins. Separate alpha and beta projectors each carry one electron.
pub fn crystal_hall_conductivity(
    calculator: &GxtbCalculator,
    primitive: &Molecule,
    scf: &GeneratedScfOptions,
    options: &CrystalHallOptions,
) -> Result<CrystalHallReport> {
    options.validate()?;
    if scf.nn_shifts.is_some() {
        return Err(GxtbError::InvalidInput("crystal Hall conductivity needs an electronic reference prepared on the complete repeated cell; primitive NN shifts cannot be reused on that supercell".into()));
    }
    let (supercell, state, _) = supercell_state(
        calculator,
        primitive,
        options.replication,
        scf,
        "Hall conductivity",
    )?;
    let open = state.electronic_state.alpha_density.is_some();
    use ReferenceChannel::{Alpha, Beta, Restricted};
    let selected: &[ReferenceChannel] = match (open, options.spin) {
        (false, None | Some(Restricted)) => &[Restricted],
        (true, None) => &[Alpha, Beta],
        (true, Some(Alpha)) => &[Alpha],
        (true, Some(Beta)) => &[Beta],
        _ => {
            return Err(GxtbError::InvalidInput(
                "Hall spin selection does not match the reference".into(),
            ));
        }
    };
    let mut channels = Vec::new();
    let mut sheet = 0.;
    let mut stack = Some(0.);
    let mut warnings = Vec::new();
    for &channel in selected {
        let ground = if channel == Restricted {
            BlochGroundState::from_supercell_state(
                &state,
                &supercell.molecule,
                options.replication,
            )?
        } else {
            BlochGroundState::from_supercell_state_for_spin(
                &state,
                &supercell.molecule,
                options.replication,
                channel,
            )?
        };
        let occupied_bands = ground.occupied_bands()?;
        if state
            .electronic_state
            .electronic_kt
            .is_some_and(|kt| kt > 0.)
        {
            let density = match (&state.unrestricted_scf, channel) {
                (Some(uhf), Alpha) => &uhf.alpha_density,
                (Some(uhf), Beta) => &uhf.beta_density,
                _ => &state.scf.density,
            };
            let mut error = density.mul(&state.overlap)?.mul(density)?;
            error.add_scaled_assign(density, -channel.f_max())?;
            let norm = |a: &crate::matrix::Matrix| a.data().iter().fold(0f64, |n, &x| n.hypot(x));
            let relative = norm(&error) / (channel.f_max() * norm(density)).max(f64::MIN_POSITIVE);
            if relative > 1e-10 {
                return Err(GxtbError::InvalidInput(format!(
                    "quantized Hall conductance requires a filled insulating manifold; {} density has relative projector defect {relative:.6e}",
                    channel.label()
                )));
            }
        }
        if occupied_bands != 0 && occupied_bands < ground.nao_primitive {
            let mut valence = f64::NEG_INFINITY;
            let mut conduction = f64::INFINITY;
            for k in 0..ground.kpoints().len() {
                let energies = &ground.eigen_at(k)?.values;
                valence = valence.max(energies[occupied_bands - 1]);
                conduction = conduction.min(energies[occupied_bands]);
            }
            if conduction <= valence {
                return Err(GxtbError::InvalidInput(format!(
                    "quantized Hall conductance requires an insulating filling; {} indirect gap on the converged grid is {:.6e} Eh",
                    channel.label(),
                    conduction - valence
                )));
            }
        }
        let result = if occupied_bands == 0 {
            None
        } else {
            let positions =
                primitive_ao_positions(&state, &supercell.molecule, ground.nao_primitive)?;
            let images =
                BlochImages::of_unaliased_metric(&ground, &positions, &state, &supercell.molecule)?;
            let manifold = CrystalManifold::new(&images, &positions, occupied_bands)?;
            let hall = hall_conductivity_at(
                &manifold,
                options.plane.into(),
                options.offset,
                options.mesh.into(),
                options.repeat_distance_bohr,
            )?;
            let multiplicity = channel.f_max();
            sheet += multiplicity * hall.sheet_conductance_si;
            stack = stack
                .zip(hall.checked_stack_conductivity())
                .map(|(total, current)| total + multiplicity * current);
            warnings.extend(
                hall.warnings
                    .iter()
                    .map(|m| format!("{}: {m}", channel.label())),
            );
            Some(hall)
        };
        channels.push(CrystalHallChannel {
            channel,
            occupied_bands,
            result,
        });
    }
    let history = state
        .unrestricted_scf
        .as_ref()
        .map_or(&state.scf.history, |uhf| &uhf.history);
    Ok(CrystalHallReport {
        channels,
        sheet_conductance_siemens: sheet,
        stack_conductivity_siemens_per_metre: stack,
        converged: state.scc_converged,
        scf_residual: history.last().map(|step| step.residual_rms),
        warnings,
    })
}
