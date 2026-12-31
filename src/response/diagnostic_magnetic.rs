// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.

use serde::Deserialize;

use super::{DiagnosticResult, MagneticGammaSpin, invalid, matrix_values};
use crate::magnetic::commensurate::{
    FluxRequest, MagneticFluxRequest, MagneticMeshOptions, MagneticMeshSolution,
    periodic_magnetic_scf,
};
use crate::magnetic::scf_complex::{ComplexMatrix, ComplexScfOptions};
use crate::{GeneratedScfOptions, GxtbCalculator, Molecule, Result};

/// The numerator of the flux through one lattice plane, or the numerators of
/// the fluxes through the three faces of the cell.
#[derive(Clone, Copy, Debug, Deserialize)]
#[serde(untagged)]
pub enum FluxNumerators {
    Plane(i64),
    Faces([i64; 3]),
}

/// The field and the model of a commensurate magnetic SCF.
pub(crate) struct MagneticScfRequest {
    pub(crate) numerators: FluxNumerators,
    pub(crate) denominator: usize,
    /// The plane of a [`FluxNumerators::Plane`] flux.
    pub(crate) plane: [usize; 2],
    /// Momenta along the vectors of the magnetic cell.
    pub(crate) mesh: [usize; 3],
    /// Anisotropic multipole electrostatics and zeroth-order anisotropy.
    pub(crate) include_multipoles: bool,
}

pub(crate) fn magnetic_gamma_scf(
    calculator: &GxtbCalculator,
    primitive: &Molecule,
    mut scf: GeneratedScfOptions,
    request: &MagneticScfRequest,
) -> Result<DiagnosticResult> {
    let lattice = primitive
        .cell()
        .ok_or_else(|| invalid("magnetic Γ SCF requires a bulk cell"))?;
    crate::periodic::reduced::require_bulk(lattice, "magnetic Γ SCF")?;
    let flux = match request.numerators {
        FluxNumerators::Plane(numerator) => MagneticFluxRequest::Plane {
            plane: (request.plane[0], request.plane[1]),
            flux: FluxRequest::Fraction {
                numerator,
                denominator: request.denominator,
            },
        },
        FluxNumerators::Faces(numerators) => MagneticFluxRequest::Faces {
            numerators,
            denominator: request.denominator,
        },
    };
    scf.include_aes = request.include_multipoles;
    scf.include_h0_anisotropy = request.include_multipoles;
    scf.include_d4 = false;
    let mut field_scf = ComplexScfOptions::default();
    field_scf.apply_convergence_controls(
        Some(scf.scf.max_cycles),
        Some(scf.scf.energy_tolerance),
        Some(scf.scf.density_tolerance),
        Some(scf.scf.residual_tolerance),
    );
    let options = MagneticMeshOptions {
        mesh: request.mesh,
        max_denominator: request.denominator.max(1),
        scf: field_scf,
        ..MagneticMeshOptions::default()
    };
    let result = periodic_magnetic_scf(calculator, primitive, scf, flux, &options)?;
    let converged = result.converged();
    let values = |matrix: &ComplexMatrix| matrix_values(&matrix.to_faer());
    let momenta: usize = request.mesh.iter().product();
    let magnetic_cell = result.flux.denominator as f64;
    macro_rules! report {
        ($model:literal, $gamma:expr, $density:expr, $spin:expr) => {{
            let gamma = $gamma;
            let density = $density;
            let electrons = density.trace_product_real(&gamma.overlap)?;
            DiagnosticResult::MagneticGammaScf {
                model: $model,
                flux_numerator: result.flux.numerator,
                flux_denominator: result.flux.denominator,
                plane: [result.plane.0, result.plane.1],
                lattice_transform: result.lattice_transform,
                momentum_mesh: request.mesh,
                magnetic_replication: result.replication,
                primitive_plane_area_bohr2: result.flux.cell_area_bohr2,
                magnetic_field_atomic_units: result.field_au,
                electronic_energy_hartree_per_magnetic_cell: result.energy * magnetic_cell,
                electronic_energy_hartree_per_primitive_cell: result.energy,
                reference_electronic_energy_hartree_per_magnetic_cell: result.reference_energy
                    * magnetic_cell,
                electrons_per_magnetic_cell: electrons / momenta as f64,
                density: values(&density),
                overlap: values(&gamma.overlap),
                spin: $spin,
                converged,
                reference_cycles: result.reference_cycles,
                scf_cycles: gamma.scf.cycles,
                residual: gamma.scf.residual,
                occupation_residual: gamma.scf.occupation_residual,
                zero_field_metric_difference: gamma.zero_field_metric_difference,
                zero_field_core_difference_hartree: gamma.zero_field_core_difference,
                acp_included: gamma.zero_field_acp_projector_difference.is_some(),
                multipoles_included: request.include_multipoles,
                zero_field_acp_projector_difference: gamma.zero_field_acp_projector_difference,
                warnings: gamma.scf.warnings.clone(),
            }
        }};
    }
    Ok(match &result.solution {
        MagneticMeshSolution::Restricted(gamma) => report!(
            "restricted-gamma-pair-midpoint-orbital-scc",
            gamma,
            gamma.scf.density.clone(),
            None
        ),
        MagneticMeshSolution::Unrestricted(gamma) => {
            let [alpha, beta] = [&gamma.scf.alpha_density, &gamma.scf.beta_density];
            let count = |density: &ComplexMatrix| -> Result<f64> {
                Ok(density.trace_product_real(&gamma.overlap)? / momenta as f64)
            };
            let spin = MagneticGammaSpin {
                alpha_electrons_per_magnetic_cell: count(alpha)?,
                beta_electrons_per_magnetic_cell: count(beta)?,
                alpha_density: values(alpha),
                beta_density: values(beta),
            };
            let mut density = alpha.clone();
            density.add_assign(beta)?;
            report!(
                "unrestricted-gamma-pair-midpoint-orbital-scc",
                gamma,
                density,
                Some(spin)
            )
        }
    })
}
