// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Static polarizability, Raman derivatives and excitations with diffuse
//! functions, without two-electron integrals.
//!
//! The minimal valence basis of g-xTB cannot follow an electric field well.
//! This module leaves the converged g-xTB ground state as it is and lets only
//! the linear response reach a set of added atom-centred Gaussians. The added
//! space `d⊥ = d − p S_pp⁻¹ S_pd` is orthogonal to the parent functions `p`.
//! For each field direction the response has an amplitude `X` in the parent
//! virtual orbitals and an amplitude `Y` in the added space, and `α = dᵀG⁻¹d`
//! with
//!
//! * the g-xTB response kernel between parent amplitudes,
//! * `4 (√λ T⊥ √λ − ε_i S⊥)` between added amplitudes: the kinetic energy of
//!   the added electron scaled by an element and shell parameter `λ`, measured
//!   from the energy of the occupied orbital that it leaves,
//! * `4 κ T_{p⊥}` between the two, with an element parameter `κ`,
//! * the Coulomb interaction of the induced atomic charges and dipoles, each a
//!   Gaussian of element width `a`.
//!
//! Only two-centre integrals appear, the matrices need `O(N²)` memory, and the
//! equations are solved by conjugate gradients. Without added functions and
//! with a zero parent Coulomb factor the result is the g-xTB polarizability.

mod excitations;
mod integrals;
mod nuclear;
mod parameters;
mod space;

pub use excitations::{
    DIFFUSE_EXCITATION_WARNING, DiffuseExcitations, DiffuseExcitedState, DiffuseOrbital,
    DiffuseShellLabel, DiffuseTransition, ExcitationShifts, diffuse_excitations,
    diffuse_excitations_from_state, diffuse_excited_gradient,
};
pub use nuclear::{DiffuseRaman, diffuse_raman, diffuse_raman_from_state};
pub use parameters::{DiffuseElement, DiffuseParameters, DiffuseShell};

use crate::integrals::{GeneratedScfOptions, GeneratedScfState};
use crate::response::ResponseSolverConfig;
use crate::{GxtbCalculator, GxtbError, Molecule, Result};
use space::Space;

/// Sent with every result on the ground state of a network model.
pub const NETWORK_WARNING: &str = "WARNING [diffuse response] RESULT LIKELY WRONG: the network \
    weights were not trained for the response with diffuse functions, the parameters of these \
    functions were fitted on g-xTB densities, and the two together have not been compared with \
    reference data";

/// Controls of the diffuse response.
#[derive(Clone, Debug)]
pub struct DiffuseOptions {
    /// Added functions and model parameters by element.
    pub parameters: DiffuseParameters,
    /// Conjugate-gradient controls.
    pub solver: ResponseSolverConfig,
    /// Largest number of bytes for the matrices of the calculation. The
    /// default uses the memory that the system reports as available.
    pub memory_limit_bytes: Option<u64>,
}

impl Default for DiffuseOptions {
    fn default() -> Self {
        Self {
            parameters: DiffuseParameters::standard(),
            solver: ResponseSolverConfig::DEFAULT,
            memory_limit_bytes: None,
        }
    }
}

/// Static polarizability with diffuse functions.
#[derive(Clone, Debug)]
pub struct DiffusePolarizability {
    /// `α` in bohr³.
    pub tensor: [[f64; 3]; 3],
    /// Number of added functions.
    pub added_functions: usize,
    /// Added combinations dropped because the other functions already span
    /// them.
    pub dropped_functions: usize,
    /// Conjugate-gradient steps over the three field directions.
    pub iterations: usize,
    /// Largest relative residual.
    pub max_residual: f64,
    /// Every solve reached the requested tolerance.
    pub converged: bool,
}

impl DiffusePolarizability {
    /// Mean of the diagonal, bohr³.
    pub fn isotropic(&self) -> f64 {
        (self.tensor[0][0] + self.tensor[1][1] + self.tensor[2][2]) / 3.0
    }
}

/// Static polarizability of `molecule` with diffuse functions.
///
/// # Errors
/// A reference outside the covered class (an isolated closed-shell molecule in
/// the gas phase at integer occupation), an element without parameters, a
/// memory limit below the need, or an unstable response.
pub fn diffuse_polarizability(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    scf_options: &GeneratedScfOptions,
    options: &DiffuseOptions,
) -> Result<DiffusePolarizability> {
    applies(molecule, scf_options, &options.parameters)?;
    let mut state = calculator.generate_scf_state(molecule, scf_options.clone())?;
    diffuse_polarizability_from_state(&mut state, options)
}

/// [`diffuse_polarizability`] on a converged state.
///
/// # Errors
/// As [`diffuse_polarizability`].
pub fn diffuse_polarizability_from_state(
    state: &mut GeneratedScfState,
    options: &DiffuseOptions,
) -> Result<DiffusePolarizability> {
    let scf = checked_state(state, options)?;
    let space = Space::new(state, options, false)?;
    let kernel = crate::hessian::cpscf::PreparedCpscfKernel::new(
        &state.electronic_state,
        &mut state.scc_potential,
        &scf,
    )?;
    if scf.nn_shifts.is_some() {
        crate::diagnostics::warning_sink::emit(NETWORK_WARNING);
    }
    let fields = space.field_responses(&kernel, &options.solver)?;
    summarise(&space, &fields)
}

fn summarise(space: &Space, fields: &space::Solutions) -> Result<DiffusePolarizability> {
    let mut tensor = [[0.0; 3]; 3];
    for (k, row) in tensor.iter_mut().enumerate() {
        for (l, value) in row.iter_mut().enumerate() {
            // The two orders differ by the solver residual only.
            *value = 0.5
                * (space.source(k).dot(&fields.amplitudes[l])
                    + space.source(l).dot(&fields.amplitudes[k]));
        }
    }
    if tensor.iter().flatten().any(|value| !value.is_finite()) {
        return Err(invalid("the diffuse polarizability is not finite"));
    }
    Ok(DiffusePolarizability {
        tensor,
        added_functions: space.added(),
        dropped_functions: space.dropped(),
        iterations: fields.iterations,
        max_residual: fields.max_residual,
        converged: fields.converged,
    })
}

/// Whether the nuclear derivative of the diffuse response covers this request.
/// It leaves out how network shifts move with the structure.
pub(crate) fn derivative_applies(
    molecule: &Molecule,
    options: &GeneratedScfOptions,
    parameters: &DiffuseParameters,
) -> Result<()> {
    applies(molecule, options, parameters)?;
    if options.nn_shifts.is_some() {
        return Err(invalid(
            "the nuclear derivative of the diffuse response does not take neural-network shifts",
        ));
    }
    Ok(())
}

/// Whether the diffuse response covers this request. The ground state may be
/// that of NN-xTB, although the parameters were fitted on g-xTB densities.
///
/// # Errors
/// [`GxtbError::InvalidInput`] naming what is outside.
pub fn applies(
    molecule: &Molecule,
    options: &GeneratedScfOptions,
    parameters: &DiffuseParameters,
) -> Result<()> {
    parameters.validate()?;
    // First, so that an element is named whatever else the request has.
    for atom in molecule.atoms() {
        parameters.element(atom.atomic_number)?;
    }
    if molecule.cell().is_some() {
        return Err(outside("a periodic cell"));
    }
    if !options.reference_class_for(molecule).is_restricted() {
        return Err(outside("an open-shell or unrestricted reference"));
    }
    // The cores hold even numbers of electrons, so the nuclear charges decide.
    let electrons: i64 = molecule
        .atoms()
        .iter()
        .map(|atom| i64::from(atom.atomic_number))
        .sum::<i64>()
        - i64::from(molecule.total_charge());
    for (present, name) in [
        (electrons <= 0, "no electron"),
        (electrons % 2 != 0, "an odd number of electrons"),
        (
            options.scf.electronic_kt.is_some_and(|kt| kt > 0.0),
            "an electronic temperature",
        ),
        (options.solvation.is_some(), "implicit solvation"),
        (options.electric_field.is_some(), "a static electric field"),
        (options.magnetic_field.is_some(), "a magnetic field"),
        (
            options.iterate_qvszp_basis_charges,
            "iterated q-vSZP basis charges",
        ),
    ] {
        if present {
            return Err(outside(name));
        }
    }
    Ok(())
}

fn checked_state(
    state: &GeneratedScfState,
    options: &DiffuseOptions,
) -> Result<GeneratedScfOptions> {
    options.solver.validate()?;
    let scf = state.scc_options.clone();
    applies(&state.scc_potential.molecule, &scf, &options.parameters)?;
    if !state.scf.converged || !state.scc_converged {
        return Err(invalid(
            "the diffuse response needs a converged g-xTB ground state",
        ));
    }
    if state.unrestricted_scf.is_some() {
        return Err(outside("an open-shell or unrestricted reference"));
    }
    Ok(scf)
}

fn outside(what: &str) -> GxtbError {
    invalid(format!(
        "the diffuse response covers isolated closed-shell molecules in the gas phase; this \
         request has {what}"
    ))
}

fn invalid(message: impl Into<String>) -> GxtbError {
    GxtbError::InvalidInput(message.into())
}
