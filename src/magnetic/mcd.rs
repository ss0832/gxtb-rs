// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Molecular Faraday coefficients from the analytic orbital-field derivative
//! of a spin-conserving spectrum. The field enters the same pair-midpoint
//! London Hamiltonian as the molecular finite-field SCF, including its
//! orbital kinetic extension. The reference has integer occupations and
//! resolved orbital gaps. Collinear spin populations are fixed.
//!
//! A line represents a whole degenerate excited band. For the circular
//! dipoles (d_x ± i d_y)/√2, the signed strength is I₊ − I₋. The isotropic
//! first derivative with respect to the magnetic field is −A f′ + B f,
//! with f centred on the band's unperturbed energy. The spin-free electric
//! transition operator gives a zero population C term for a spin-only multiplet.
//! The model and numerical checks are described in theory §22.2.
//! [Stephens](https://doi.org/10.1063/1.1673514).

use crate::GxtbCalculator;
use crate::error::{GxtbError, Result};
use crate::hessian::cpscf::refuse_smeared_reference;
use crate::integrals::{GeneratedScfOptions, GeneratedScfState};
use crate::molecule::Molecule;
use crate::parameters::ParameterSource;
use crate::response::{ResponseSolverConfig, TdMethod, TdOptions, TdSpin};

mod curie;
pub(in crate::magnetic) mod london_tda;
mod molecular_curie;

pub use curie::{CURIE_MODEL, McdCurieSpectrum, McdCurieState, faraday_curie_with_options};
pub use molecular_curie::{
    MOLECULAR_CURIE_MODEL, MolecularCurieBand, MolecularCurieOptions, MolecularCurieSpectrum,
    molecular_faraday_curie,
};

/// Stage for MCD of general degenerate ground-state multiplets.
pub const MCD_STAGE: &str =
    "open-shell magnetic circular dichroism and degenerate-ground-state Faraday C";

/// One resolved line or degenerate band of the magnetic circular dichroism spectrum.
#[derive(Clone, Debug, PartialEq)]
pub struct McdState {
    /// Vertical excitation energy (Eh).
    pub omega: f64,
    /// Number of unperturbed excited states in this band.
    pub degeneracy: usize,
    /// Faraday A (dipole-strength × Eh per Gaussian atomic unit of field).
    /// An isolated state has no first-order splitting A term.
    pub faraday_a: Option<f64>,
    /// Faraday B (dipole-strength per Gaussian atomic unit of field).
    pub faraday_b: f64,
    /// Faraday C (dipole-strength × Eh per Gaussian atomic unit of field).
    /// The spin-conserving orbital model has no ground-state population term.
    pub faraday_c: f64,
}

/// Isotropic Faraday line coefficients of a molecular spin-conserving calculation.
#[derive(Clone, Debug, PartialEq)]
pub struct McdSpectrum {
    /// One entry per band, in ascending excitation energy.
    pub states: Vec<McdState>,
    /// Whether the ground-state SCF and all field response solves converged.
    pub converged: bool,
    /// Largest reported magnetic response residual.
    pub max_residual: f64,
    /// Model declarations and solver warnings.
    pub warnings: Vec<String>,
}

pub(crate) fn validate_mcd_request(molecule: &Molecule, td: &TdOptions) -> Result<()> {
    if td.n_states == 0 || !td.tolerance.is_finite() || td.tolerance <= 0.0 {
        return Err(GxtbError::InvalidInput(
            "MCD needs a positive number of states and a positive finite tolerance".into(),
        ));
    }
    if td.spin == TdSpin::Triplet && molecule.spin_multiplicity() > 1 {
        return Err(GxtbError::InvalidInput(
            "MCD: spin selection applies to closed-shell references; an unrestricted reference \
             returns spin-conserving excitations (leave spin at the singlet default)"
                .into(),
        ));
    }
    Ok(())
}

/// Calculate Faraday terms using the selected standard parameter source.
pub fn faraday_terms(molecule: &Molecule, td: &TdOptions) -> Result<McdSpectrum> {
    validate_mcd_request(molecule, td)?;
    let calculator = GxtbCalculator::new(ParameterSource::resolve(None)?.load()?);
    faraday_terms_with_options(&calculator, molecule, &GeneratedScfOptions::default(), td)
}

/// Calculate Faraday terms with explicit molecular SCF settings.
pub fn faraday_terms_with_options(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    options: &GeneratedScfOptions,
    td: &TdOptions,
) -> Result<McdSpectrum> {
    validate_mcd_request(molecule, td)?;
    let mut options = options.clone();
    options.include_derivative_buffers = false;
    let mut state = calculator.generate_scf_state(molecule, options)?;
    faraday_terms_from_state(&mut state, td)
}

/// Calculate Faraday terms on an existing zero-magnetic-field SCF state.
/// The reported bands include the full eigenspace of the final requested root.
pub fn faraday_terms_from_state(
    state: &mut GeneratedScfState,
    td: &TdOptions,
) -> Result<McdSpectrum> {
    validate_mcd_request(&state.scc_potential.molecule, td)?;
    refuse_smeared_reference(&state.electronic_state, "magnetic circular dichroism")?;
    if state
        .magnetic_field
        .as_ref()
        .is_some_and(|field| field.field != [0.0; 3])
        || state.scc_options.scf.dc.is_some()
    {
        return Err(GxtbError::InvalidInput(
            "MCD needs global molecular orbitals at zero magnetic field".into(),
        ));
    }
    let mut config = ResponseSolverConfig::default();
    config.tolerance = config.tolerance.min(td.tolerance);
    if state.scc_potential.molecule.cell().is_some() {
        return super::periodic::cell_circular_dichroism(state, td, &config);
    }
    if td.spin == TdSpin::Triplet {
        if state.unrestricted_scf.is_some() {
            return Err(GxtbError::InvalidInput(
                "MCD triplet roots need a restricted closed-shell reference".into(),
            ));
        }
        return london_tda::triplet_spectrum(state, td);
    }
    if state.unrestricted_scf.is_some() {
        return london_tda::rpa::unrestricted::spectrum(state, td.n_states, td.method, &config);
    }
    match td.method {
        // The default Tamm-Dancoff kernel acts on the symmetric transition
        // density alone.
        TdMethod::Tda if !td.include_antisym_exchange => {
            london_tda::spectrum(state, td.n_states, &config)
        }
        method => london_tda::rpa::spectrum(state, td.n_states, method, &config),
    }
}
