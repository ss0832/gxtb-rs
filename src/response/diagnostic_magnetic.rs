// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.

use super::{DiagnosticResult, MagneticGammaSpin, invalid, matrix_values};
use crate::magnetic::commensurate::{
    CommensurateFlux, FluxRequest, periodic_magnetic_gamma_scf,
    periodic_magnetic_gamma_unrestricted_scf,
};
use crate::magnetic::scf_complex::{ComplexMatrix, ComplexScfOptions};
use crate::periodic::lattice::{cross, norm3};
use crate::{GeneratedScfOptions, GeneratedScfState, GxtbCalculator, GxtbError, Molecule, Result};

struct GammaSolution {
    model: &'static str,
    energy: f64,
    density: ComplexMatrix,
    overlap: ComplexMatrix,
    converged: bool,
    cycles: usize,
    residual: f64,
    occupation_residual: f64,
    zero_field_metric_difference: f64,
    zero_field_core_difference: f64,
    zero_field_acp_projector_difference: Option<f64>,
    spin: Option<MagneticGammaSpin>,
    warnings: Vec<String>,
}

impl GammaSolution {
    fn solve(
        state: &GeneratedScfState,
        flux: CommensurateFlux,
        plane: (usize, usize),
        options: &ComplexScfOptions,
    ) -> Result<Self> {
        if state.unrestricted_scf.is_some() {
            let result = periodic_magnetic_gamma_unrestricted_scf(state, flux, plane, options)?;
            let solution = result.scf;
            let spin = MagneticGammaSpin {
                alpha_electrons_per_magnetic_cell: solution
                    .alpha_density
                    .trace_product_real(&result.overlap)?,
                beta_electrons_per_magnetic_cell: solution
                    .beta_density
                    .trace_product_real(&result.overlap)?,
                alpha_density: matrix_values(&solution.alpha_density.to_faer()),
                beta_density: matrix_values(&solution.beta_density.to_faer()),
            };
            let mut density = solution.alpha_density;
            density.add_assign(&solution.beta_density)?;
            return Ok(Self {
                model: "unrestricted-gamma-pair-midpoint-orbital-scc",
                energy: solution.energy,
                density,
                overlap: result.overlap,
                converged: solution.converged,
                cycles: solution.cycles,
                residual: solution.residual,
                occupation_residual: solution.occupation_residual,
                zero_field_metric_difference: result.zero_field_metric_difference,
                zero_field_core_difference: result.zero_field_core_difference,
                zero_field_acp_projector_difference: result.zero_field_acp_projector_difference,
                spin: Some(spin),
                warnings: solution.warnings,
            });
        }
        let result = periodic_magnetic_gamma_scf(state, flux, plane, options)?;
        let solution = result.scf;
        Ok(Self {
            model: "restricted-gamma-pair-midpoint-orbital-scc",
            energy: solution.energy,
            density: solution.density,
            overlap: result.overlap,
            converged: solution.converged,
            cycles: solution.cycles,
            residual: solution.residual,
            occupation_residual: solution.occupation_residual,
            zero_field_metric_difference: result.zero_field_metric_difference,
            zero_field_core_difference: result.zero_field_core_difference,
            zero_field_acp_projector_difference: result.zero_field_acp_projector_difference,
            spin: None,
            warnings: solution.warnings,
        })
    }
}

pub(crate) fn magnetic_gamma_scf(
    calculator: &GxtbCalculator,
    primitive: &Molecule,
    mut scf: GeneratedScfOptions,
    numerator: i64,
    denominator: usize,
    plane: [usize; 2],
) -> Result<DiagnosticResult> {
    let lattice = primitive
        .cell()
        .ok_or_else(|| invalid("magnetic Γ SCF requires a bulk cell"))?;
    crate::periodic::reduced::require_bulk(lattice, "magnetic Γ SCF")?;
    let [first, second] = plane;
    if first >= 3 || second >= 3 || first == second {
        return Err(invalid(
            "the magnetic plane must name two distinct lattice axes",
        ));
    }
    if scf.resolved_electronic_kt() != 0.0 || scf.electric_field.is_some() {
        return Err(GxtbError::NotImplemented {
            feature: "a finite-temperature or electric-field reference".into(),
            stage: "the commensurate magnetic Γ self-consistent field".into(),
        });
    }
    let normal = cross(lattice.vectors()[first], lattice.vectors()[second]);
    let area = norm3(normal);
    let flux = FluxRequest::Fraction {
        numerator,
        denominator,
    }
    .resolve(area, denominator, 1e-12)?;
    let mut replication = [1; 3];
    replication[first] = flux.denominator;
    let supercell = crate::phonon::supercell::build_supercell(primitive, replication)?;

    scf.include_derivative_buffers = false;
    scf.include_aes = false;
    scf.include_h0_anisotropy = false;
    scf.include_d4 = false;
    let mut field_scf = ComplexScfOptions::default();
    field_scf.apply_convergence_controls(
        Some(scf.scf.max_cycles),
        Some(scf.scf.energy_tolerance),
        Some(scf.scf.density_tolerance),
        Some(scf.scf.residual_tolerance),
    );
    let state = calculator.generate_scf_state(&supercell.molecule, scf)?;
    let solution = GammaSolution::solve(&state, flux, (first, second), &field_scf)?;
    let electrons = solution.density.trace_product_real(&solution.overlap)?;
    Ok(DiagnosticResult::MagneticGammaScf {
        model: solution.model,
        flux_numerator: flux.numerator,
        flux_denominator: flux.denominator,
        plane,
        magnetic_replication: replication,
        primitive_plane_area_bohr2: area,
        magnetic_field_atomic_units: normal.map(|component| component * flux.field_au / area),
        electronic_energy_hartree_per_magnetic_cell: solution.energy,
        electronic_energy_hartree_per_primitive_cell: solution.energy / flux.denominator as f64,
        reference_electronic_energy_hartree_per_magnetic_cell: state.scf.energy_electronic,
        electrons_per_magnetic_cell: electrons,
        density: matrix_values(&solution.density.to_faer()),
        overlap: matrix_values(&solution.overlap.to_faer()),
        spin: solution.spin,
        converged: solution.converged,
        reference_cycles: state.scf.cycles,
        scf_cycles: solution.cycles,
        residual: solution.residual,
        occupation_residual: solution.occupation_residual,
        zero_field_metric_difference: solution.zero_field_metric_difference,
        zero_field_core_difference_hartree: solution.zero_field_core_difference,
        acp_included: solution.zero_field_acp_projector_difference.is_some(),
        zero_field_acp_projector_difference: solution.zero_field_acp_projector_difference,
        warnings: solution.warnings,
    })
}
