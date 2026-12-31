// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Reference-spectrum response and synthetic magnetic verification.
//!
//! CLI and Python use the same tagged TOML request format described in
//! `docs/response-diagnostics.md`.

use crate::dfpt::generalized::Frequency;
use crate::dfpt::generalized::screened;
use crate::dfpt::generalized::spectral::{ParticleConstraint, SpectralPropagator};
use crate::dfpt::thermodynamic::{Ensemble, ThermalBandPoint, occupation_response_from_bands};
use crate::magnetic::synthetic_tb;
use crate::response::solver::FermiDiracSmearing;
use crate::response::solver_config::ResponseSolverConfig;
use crate::{GxtbError, Result};
use faer::{Mat, c64};
use serde::{Deserialize, Serialize};

#[path = "diagnostic_analytic.rs"]
mod analytic;
pub(crate) use analytic::{orbital_nmr_options, periodic_converse_nmr, periodic_projected_direct_nmr};
pub use analytic::{DiagnosticGeometry, TaylorCoefficient, TaylorDirection};
#[path = "diagnostic_polarizability.rs"]
mod polarization;
#[path = "diagnostic_magnetic.rs"]
mod magnetic;
pub use magnetic::FluxNumerators;
pub(crate) use magnetic::{MagneticScfRequest, magnetic_gamma_scf};

type ComplexMatrix = Vec<Vec<[f64; 2]>>;

/// A response calculation with a user-supplied band reference or an explicit
/// synthetic magnetic model. The input energies and sources are in Hartree.
#[derive(Deserialize)]
#[serde(tag = "kind", rename_all = "kebab-case", deny_unknown_fields)]
pub enum DiagnosticRequest {
    MagneticGammaScf {
        geometry: DiagnosticGeometry,
        flux_numerator: FluxNumerators,
        flux_denominator: usize,
        #[serde(default = "first_plane")]
        plane: [usize; 2],
        #[serde(default = "gamma_grid")]
        mesh: [usize; 3],
        #[serde(default)]
        include_acp: bool,
        #[serde(default)]
        include_multipoles: bool,
    },
    ConverseNmr {
        geometry: DiagnosticGeometry,
        #[serde(default = "gamma_grid")]
        kpoints: [usize; 3],
        real_cutoff_bohr: Option<f64>,
        reciprocal_cutoff_inverse_bohr: Option<f64>,
        #[serde(default)]
        solver: ResponseSolverConfig,
    },
    ProjectedDirectNmr {
        geometry: DiagnosticGeometry,
        #[serde(default = "gamma_grid")]
        kpoints: [usize; 3],
        real_cutoff_bohr: Option<f64>,
        reciprocal_cutoff_inverse_bohr: Option<f64>,
        #[serde(default)]
        solver: ResponseSolverConfig,
    },
    SpectralPolarizability {
        geometry: DiagnosticGeometry,
        #[serde(default)]
        solver: ScreenedSolver,
    },
    Taylor {
        geometry: DiagnosticGeometry,
        direction: TaylorDirection,
        order: usize,
    },
    ThirdFieldDerivative {
        geometry: DiagnosticGeometry,
    },
    StreamedGradient {
        geometry: DiagnosticGeometry,
    },
    Occupation {
        kt_hartree: f64,
        #[serde(default)]
        delta_kt_hartree: f64,
        ensemble: OccupationEnsemble,
        channels: Vec<OccupationChannel>,
    },
    Spectral {
        reference: Spectrum,
        frequency: SpectralFrequency,
        constraint: SpectralConstraint,
        source_hartree: ComplexMatrix,
        #[serde(default)]
        pair: Option<SpectralPair>,
    },
    Screened {
        reference: Spectrum,
        frequency: SpectralFrequency,
        constraint: SpectralConstraint,
        source_hartree: ComplexMatrix,
        #[serde(default)]
        pair: Option<SpectralPair>,
        kernel_hartree: ComplexMatrix,
        #[serde(default)]
        solver: ScreenedSolver,
    },
    SyntheticMagnetism {
        t1_hartree: f64,
        t2_hartree: f64,
        phase_radian: f64,
        mass_hartree: f64,
        mesh: [usize; 2],
        chemical_potential_hartree: f64,
    },
}

#[derive(Deserialize)]
#[serde(tag = "type", rename_all = "kebab-case", deny_unknown_fields)]
pub enum OccupationEnsemble {
    Canonical,
    FixedChannelPopulations,
    GrandCanonical { delta_mu_hartree: Vec<f64> },
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OccupationChannel {
    chemical_potential_hartree: f64,
    f_max: f64,
    points: Vec<OccupationPoint>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct OccupationPoint {
    weight: f64,
    energies_hartree: Vec<f64>,
    delta_energies_hartree: Vec<f64>,
}

#[derive(Deserialize)]
#[serde(tag = "type", rename_all = "kebab-case", deny_unknown_fields)]
pub enum Spectrum {
    Thermal {
        energies_hartree: Vec<f64>,
        kt_hartree: f64,
        chemical_potential_hartree: f64,
        f_max: f64,
    },
    Integer {
        energies_hartree: Vec<f64>,
        occupations: Vec<f64>,
        f_max: f64,
    },
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SpectralPair {
    transfer_fractional: [f64; 3],
    bra_energies_hartree: Vec<f64>,
    bra_occupations: Option<Vec<f64>>,
}

impl Spectrum {
    fn propagator(self, pair: Option<SpectralPair>) -> Result<SpectralPropagator> {
        match (self, pair) {
            (
                Self::Thermal {
                    energies_hartree,
                    kt_hartree,
                    chemical_potential_hartree,
                    f_max,
                },
                None,
            ) => SpectralPropagator::thermal(
                energies_hartree,
                kt_hartree,
                chemical_potential_hartree,
                f_max,
            ),
            (
                Self::Thermal {
                    energies_hartree,
                    kt_hartree,
                    chemical_potential_hartree,
                    f_max,
                },
                Some(pair),
            ) => {
                if pair.bra_occupations.is_some() {
                    return Err(invalid(
                        "a thermal pair derives both occupations from one reservoir",
                    ));
                }
                SpectralPropagator::thermal_pair(
                    pair.bra_energies_hartree,
                    energies_hartree,
                    kt_hartree,
                    chemical_potential_hartree,
                    f_max,
                    pair.transfer_fractional,
                )
            }
            (
                Self::Integer {
                    energies_hartree,
                    occupations,
                    f_max,
                },
                None,
            ) => SpectralPropagator::integer(energies_hartree, occupations, f_max),
            (
                Self::Integer {
                    energies_hartree,
                    occupations,
                    f_max,
                },
                Some(pair),
            ) => {
                let bra_occupations = pair
                    .bra_occupations
                    .ok_or_else(|| invalid("an integer pair requires bra occupations"))?;
                SpectralPropagator::integer_pair(
                    pair.bra_energies_hartree,
                    bra_occupations,
                    energies_hartree,
                    occupations,
                    f_max,
                    pair.transfer_fractional,
                )
            }
        }
    }
}

#[derive(Deserialize)]
#[serde(tag = "type", rename_all = "kebab-case", deny_unknown_fields)]
pub enum SpectralFrequency {
    Static,
    Retarded {
        omega_hartree: f64,
        eta_hartree: f64,
    },
    Matsubara {
        index: i64,
        kt_hartree: f64,
    },
}

impl From<SpectralFrequency> for Frequency {
    fn from(value: SpectralFrequency) -> Self {
        match value {
            SpectralFrequency::Static => Self::Static,
            SpectralFrequency::Retarded {
                omega_hartree,
                eta_hartree,
            } => Self::Retarded {
                omega: omega_hartree,
                eta: eta_hartree,
            },
            SpectralFrequency::Matsubara { index, kt_hartree } => Self::Matsubara {
                index,
                kt: kt_hartree,
            },
        }
    }
}

#[derive(Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum SpectralConstraint {
    FixedNumber,
    FixedChemicalPotential,
}

impl From<SpectralConstraint> for ParticleConstraint {
    fn from(value: SpectralConstraint) -> Self {
        match value {
            SpectralConstraint::FixedNumber => Self::FixedNumber,
            SpectralConstraint::FixedChemicalPotential => Self::FixedChemicalPotential,
        }
    }
}

#[derive(Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ScreenedSolver {
    restart: usize,
    max_iterations: usize,
    tolerance: f64,
}

impl Default for ScreenedSolver {
    fn default() -> Self {
        let config = ResponseSolverConfig::default();
        Self {
            restart: 32,
            max_iterations: config.max_iterations,
            tolerance: config.tolerance,
        }
    }
}

/// Spin-resolved density and metric electron counts of a collinear magnetic Γ state.
#[derive(Serialize)]
pub struct MagneticGammaSpin {
    pub alpha_electrons_per_magnetic_cell: f64,
    pub beta_electrons_per_magnetic_cell: f64,
    pub alpha_density: ComplexMatrix,
    pub beta_density: ComplexMatrix,
}

/// Values and metadata returned by each response diagnostic.
#[derive(Serialize)]
#[serde(tag = "kind", rename_all = "kebab-case")]
pub enum DiagnosticResult {
    MagneticGammaScf {
        model: &'static str,
        flux_numerator: i64,
        flux_denominator: usize,
        plane: [usize; 2],
        lattice_transform: [[i64; 3]; 3],
        momentum_mesh: [usize; 3],
        magnetic_replication: [usize; 3],
        primitive_plane_area_bohr2: f64,
        magnetic_field_atomic_units: [f64; 3],
        electronic_energy_hartree_per_magnetic_cell: f64,
        electronic_energy_hartree_per_primitive_cell: f64,
        reference_electronic_energy_hartree_per_magnetic_cell: f64,
        electrons_per_magnetic_cell: f64,
        density: ComplexMatrix,
        overlap: ComplexMatrix,
        #[serde(skip_serializing_if = "Option::is_none")]
        spin: Option<MagneticGammaSpin>,
        converged: bool,
        reference_cycles: usize,
        scf_cycles: usize,
        residual: f64,
        occupation_residual: f64,
        zero_field_metric_difference: f64,
        zero_field_core_difference_hartree: f64,
        acp_included: bool,
        multipoles_included: bool,
        #[serde(skip_serializing_if = "Option::is_none")]
        zero_field_acp_projector_difference: Option<f64>,
        warnings: Vec<String>,
    },
    ConverseNmr {
        sigma_ppm: Vec<[[f64; 3]; 3]>,
        cell_volume_bohr_cubed: f64,
        kpoints: [usize; 3],
        converged: bool,
        relative_residual: f64,
        operator_applications: usize,
        provenance: String,
        warnings: Vec<String>,
    },
    ProjectedDirectNmr {
        model: &'static str,
        sigma_ppm: Vec<[[f64; 3]; 3]>,
        cell_volume_bohr_cubed: f64,
        kpoints: [usize; 3],
        converged: bool,
        relative_residual: f64,
        operator_applications: usize,
        provenance: String,
        warnings: Vec<String>,
    },
    SpectralPolarizability {
        bare_tensor_bohr_cubed: [[f64; 3]; 3],
        screened_tensor_bohr_cubed: [[f64; 3]; 3],
        /// Trace of the density derivative in the orthonormal MO basis.
        delta_particles_per_atomic_field: [f64; 3],
        relative_residuals: [f64; 3],
        operator_applications: [usize; 3],
        converged: bool,
        warnings: Vec<String>,
    },
    Taylor {
        coefficients: Vec<TaylorCoefficient>,
        direction_units: &'static str,
        solve_count: usize,
        converged: bool,
        warnings: Vec<String>,
    },
    ThirdFieldDerivative {
        derivative_atomic_units: [[[f64; 3]; 3]; 3],
        provenance: &'static str,
        solve_count: usize,
        max_response_residual: f64,
        converged: bool,
        warnings: Vec<String>,
    },
    StreamedGradient {
        energy_hartree: f64,
        free_energy_hartree: f64,
        gradient_hartree_per_bohr: Vec<[f64; 3]>,
        provenance: &'static str,
        converged: bool,
        scf_cycles: usize,
        adjoint_legs: Vec<String>,
        derivative_families: Vec<String>,
    },
    Occupation {
        delta_mu_hartree: Vec<f64>,
        delta_f: Vec<Vec<Vec<f64>>>,
        delta_particles: Vec<f64>,
        fermi_dos_inverse_hartree: Vec<f64>,
    },
    Spectral {
        transfer_fractional: [f64; 3],
        delta_density: ComplexMatrix,
    },
    Screened {
        transfer_fractional: [f64; 3],
        delta_density: ComplexMatrix,
        relative_residual: f64,
        converged: bool,
        iterations: usize,
        operator_applications: usize,
        warnings: Vec<String>,
    },
    SyntheticMagnetism {
        model: &'static str,
        magnetization_au: [f64; 3],
        dm_dmu_au_per_hartree: [f64; 3],
        chern: f64,
        minimum_gap_hartree: f64,
        chemical_potential_margin_hartree: f64,
        k_points: usize,
        converged: bool,
        warnings: Vec<String>,
    },
}

pub fn response_diagnostic(request: DiagnosticRequest) -> Result<DiagnosticResult> {
    match request {
        DiagnosticRequest::MagneticGammaScf {
            geometry,
            flux_numerator,
            flux_denominator,
            plane,
            mesh,
            include_acp,
            include_multipoles,
        } => {
            let (calc, molecule, mut scf) = geometry.setup()?;
            scf.include_acp = include_acp;
            let request = MagneticScfRequest {
                numerators: flux_numerator,
                denominator: flux_denominator,
                plane,
                mesh,
                include_multipoles,
            };
            magnetic_gamma_scf(&calc, &molecule, scf, &request)
        }
        DiagnosticRequest::ConverseNmr {
            geometry,
            kpoints,
            real_cutoff_bohr,
            reciprocal_cutoff_inverse_bohr,
            solver,
        } => {
            let (calc, molecule, scf) = geometry.setup()?;
            let mut options = orbital_nmr_options(real_cutoff_bohr, reciprocal_cutoff_inverse_bohr);
            options.solver = solver;
            periodic_converse_nmr(&calc, &molecule, scf, kpoints, &options)
        }
        DiagnosticRequest::ProjectedDirectNmr {
            geometry,
            kpoints,
            real_cutoff_bohr,
            reciprocal_cutoff_inverse_bohr,
            solver,
        } => {
            let (calc, molecule, scf) = geometry.setup()?;
            let mut options = orbital_nmr_options(real_cutoff_bohr, reciprocal_cutoff_inverse_bohr);
            options.solver = solver;
            periodic_projected_direct_nmr(&calc, &molecule, scf, kpoints, &options)
        }
        DiagnosticRequest::SpectralPolarizability { geometry, solver } => {
            let (calc, molecule, options) = geometry.setup()?;
            polarization::static_polarizability(&calc, &molecule, options, solver)
        }
        DiagnosticRequest::Taylor {
            geometry,
            direction,
            order,
        } => {
            let (calc, molecule, options) = geometry.setup()?;
            analytic::taylor(&calc, &molecule, &options, direction, order)
        }
        DiagnosticRequest::ThirdFieldDerivative { geometry } => {
            let (calc, molecule, options) = geometry.setup()?;
            analytic::third_field(&calc, &molecule, &options)
        }
        DiagnosticRequest::StreamedGradient { geometry } => {
            let (calc, molecule, options) = geometry.setup()?;
            analytic::streamed_gradient(&calc, &molecule, options)
        }
        DiagnosticRequest::Occupation {
            kt_hartree,
            delta_kt_hartree,
            ensemble,
            channels,
        } => occupation(&channels, kt_hartree, delta_kt_hartree, ensemble),
        DiagnosticRequest::Spectral {
            reference,
            frequency,
            constraint,
            source_hartree,
            pair,
        } => {
            let propagator = reference.propagator(pair)?;
            let source = matrix(
                &source_hartree,
                propagator.rows(),
                propagator.cols(),
                "source",
            )?;
            let density = propagator.apply(&source, frequency.into(), constraint.into())?;
            Ok(DiagnosticResult::Spectral {
                transfer_fractional: propagator.transfer(),
                delta_density: matrix_values(&density),
            })
        }
        DiagnosticRequest::Screened {
            reference,
            frequency,
            constraint,
            source_hartree,
            pair,
            kernel_hartree,
            solver,
        } => {
            let propagator = reference.propagator(pair)?;
            let (rows, cols) = (propagator.rows(), propagator.cols());
            let source = matrix(&source_hartree, rows, cols, "source")?;
            let size = rows
                .checked_mul(cols)
                .ok_or_else(|| invalid("density size overflow"))?;
            let kernel = matrix(&kernel_hartree, size, size, "kernel")?;
            let mut induced = |density: &Mat<c64>| {
                Ok(Mat::from_fn(rows, cols, |i, j| {
                    (0..size).fold(c64::new(0.0, 0.0), |sum, k| {
                        sum + kernel[(i * cols + j, k)] * density[(k / cols, k % cols)]
                    })
                }))
            };
            let config = ResponseSolverConfig {
                max_iterations: solver.max_iterations,
                tolerance: solver.tolerance,
                ..ResponseSolverConfig::default()
            };
            let result = screened::solve_source(
                &propagator,
                &source,
                frequency.into(),
                constraint.into(),
                &mut induced,
                &config,
                solver.restart,
            )?;
            Ok(DiagnosticResult::Screened {
                transfer_fractional: propagator.transfer(),
                delta_density: matrix_values(&result.density),
                relative_residual: result.residual,
                converged: result.residual <= config.tolerance,
                iterations: result.iterations,
                operator_applications: result.operator_applications,
                warnings: result.warnings,
            })
        }
        DiagnosticRequest::SyntheticMagnetism {
            t1_hartree,
            t2_hartree,
            phase_radian,
            mass_hartree,
            mesh,
            chemical_potential_hartree,
        } => {
            if mesh.into_iter().any(|n| n < 2) || mesh[0].checked_mul(mesh[1]).is_none() {
                return Err(invalid(
                    "the synthetic magnetic mesh needs at least two points per axis and a representable size",
                ));
            }
            let lattice =
                synthetic_tb::haldane_lattice(t1_hartree, t2_hartree, phase_radian, mass_hartree)?;
            let model = lattice.zero_field_model()?;
            let sites: Vec<_> = lattice.sites().iter().map(|site| site.position).collect();
            let value = synthetic_tb::orbital_magnetization_tb(
                &model,
                [mesh[0], mesh[1], 1],
                1,
                chemical_potential_hartree,
                None,
            )?;
            let chern = synthetic_tb::chern_number_tb(&model, &sites, mesh, 1)?;
            Ok(DiagnosticResult::SyntheticMagnetism {
                model: "synthetic-haldane",
                magnetization_au: value.magnetization,
                dm_dmu_au_per_hartree: value.dm_dmu,
                chern,
                minimum_gap_hartree: value.minimum_gap,
                chemical_potential_margin_hartree: value.chemical_potential_margin,
                k_points: value.k_points,
                converged: value.converged,
                warnings: value.warnings,
            })
        }
    }
}

fn occupation(
    channels: &[OccupationChannel],
    kt: f64,
    delta_kt: f64,
    ensemble: OccupationEnsemble,
) -> Result<DiagnosticResult> {
    let bands = channels
        .iter()
        .map(|channel| {
            let weight: f64 = channel.points.iter().map(|point| point.weight).sum();
            if !weight.is_finite() || (weight - 1.0).abs() > 1.0e-12 {
                return Err(invalid("k-point weights must sum to one in each channel"));
            }
            let smearing =
                FermiDiracSmearing::new(kt, channel.chemical_potential_hartree, channel.f_max)?;
            Ok(channel
                .points
                .iter()
                .map(|point| ThermalBandPoint {
                    energies: &point.energies_hartree,
                    weight: point.weight,
                    smearing,
                })
                .collect::<Vec<_>>())
        })
        .collect::<Result<Vec<_>>>()?;
    let shifts = channels
        .iter()
        .map(|channel| {
            channel
                .points
                .iter()
                .map(|point| point.delta_energies_hartree.clone())
                .collect()
        })
        .collect::<Vec<_>>();
    let ensemble = match ensemble {
        OccupationEnsemble::Canonical => Ensemble::Canonical,
        OccupationEnsemble::FixedChannelPopulations => Ensemble::FixedChannelPopulations,
        OccupationEnsemble::GrandCanonical { delta_mu_hartree } => Ensemble::GrandCanonical {
            delta_mu: delta_mu_hartree,
        },
    };
    let result = occupation_response_from_bands(&bands, &shifts, delta_kt, &ensemble)?;
    Ok(DiagnosticResult::Occupation {
        delta_mu_hartree: result.delta_mu,
        delta_f: result.delta_f,
        delta_particles: result.delta_particles,
        fermi_dos_inverse_hartree: result.fermi_dos,
    })
}

fn matrix(values: &ComplexMatrix, rows: usize, cols: usize, name: &str) -> Result<Mat<c64>> {
    if values.len() != rows || values.iter().any(|row| row.len() != cols) {
        return Err(invalid(&format!("{name} must have shape {rows} by {cols}")));
    }
    if values.iter().flatten().flatten().any(|v| !v.is_finite()) {
        return Err(invalid(&format!("{name} entries must be finite")));
    }
    Ok(Mat::from_fn(rows, cols, |i, j| {
        let [re, im] = values[i][j];
        c64::new(re, im)
    }))
}

fn matrix_values(matrix: &Mat<c64>) -> ComplexMatrix {
    (0..matrix.nrows())
        .map(|i| {
            (0..matrix.ncols())
                .map(|j| {
                    let value = matrix[(i, j)];
                    [value.re, value.im]
                })
                .collect()
        })
        .collect()
}

pub fn response_diagnostic_toml(request: &str) -> Result<DiagnosticResult> {
    let request = toml::from_str(request).map_err(|error| invalid(&error.to_string()))?;
    response_diagnostic(request)
}

fn invalid(message: &str) -> GxtbError {
    GxtbError::InvalidInput(format!("response diagnostic: {message}"))
}

fn first_plane() -> [usize; 2] {
    [0, 1]
}

fn gamma_grid() -> [usize; 3] {
    [1, 1, 1]
}
