// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Self-consistent magnetic Γ point of a commensurate Born–von Kármán cell.
//!
//! Magnetic translations phase each unfolded one-electron image before
//! assembly. The charge and exchange functional is evaluated in the
//! resulting complex metric after every density update.
//! See [Brown (1964)](https://doi.org/10.1103/PhysRev.133.A1038).

use faer::{Mat, c64};

use super::{CommensurateFlux, FluxRequest, MagneticCell, MagneticSupercell};
use crate::error::{GxtbError, Result};
use crate::integrals::{GeneratedScfState, build_periodic_band_blocks, periodic_band_cutoff};
use crate::magnetic::field::{magnetic_gamma_cycle, magnetic_gamma_unrestricted_cycle};
use crate::magnetic::scf_complex::{
    ComplexMatrix, ComplexScfOptions, ComplexScfResult, ComplexUnrestrictedScfResult,
    run_complex_scf, run_complex_unrestricted_scf,
};
use crate::matrix::Matrix;
use crate::molecule::Molecule;
use crate::periodic::Lattice;
use crate::periodic::complex::generalized_hermitian_eigen;

/// Restricted self-consistent orbital solution in a magnetic Γ supercell.
#[derive(Clone, Debug)]
pub struct MagneticGammaScf {
    /// Signed flux through the primitive plane.
    pub flux: CommensurateFlux,
    /// The evaluated overlap of the magnetic supercell.
    pub overlap: ComplexMatrix,
    /// The one-electron core, including the orbital magnetic kinetic terms.
    pub core: ComplexMatrix,
    /// Complex SCC result, including energy, orbitals, density and diagnostics.
    pub scf: ComplexScfResult,
    /// Maximum zero-field metric deviation from the supplied reference.
    pub zero_field_metric_difference: f64,
    /// Maximum zero-field core deviation from the supplied reference.
    pub zero_field_core_difference: f64,
    /// Maximum deviation in the unfolded zero-field ACP projection, when used.
    pub zero_field_acp_projector_difference: Option<f64>,
}

/// Collinear unrestricted orbital SCF in a commensurate magnetic Γ supercell.
#[derive(Clone, Debug)]
pub struct MagneticGammaUnrestrictedScf {
    /// Signed flux through the primitive plane.
    pub flux: CommensurateFlux,
    /// The evaluated overlap of the magnetic supercell.
    pub overlap: ComplexMatrix,
    /// The one-electron core, including the orbital magnetic kinetic terms.
    pub core: ComplexMatrix,
    /// Complex SCC result with separate α and β operators and densities.
    pub scf: ComplexUnrestrictedScfResult,
    /// Maximum zero-field metric deviation from the supplied reference.
    pub zero_field_metric_difference: f64,
    /// Maximum zero-field core deviation from the supplied reference.
    pub zero_field_core_difference: f64,
    /// Maximum deviation in the unfolded zero-field ACP projection, when used.
    pub zero_field_acp_projector_difference: Option<f64>,
}

struct MagneticGammaPencil {
    flux: CommensurateFlux,
    core: Mat<c64>,
    overlap: Mat<c64>,
    zero_field_metric_difference: f64,
    zero_field_core_difference: f64,
    zero_field_acp_projector_difference: Option<f64>,
}

fn split_channels(matrix: &Mat<c64>) -> ComplexMatrix {
    let mut result = ComplexMatrix::zeros(matrix.nrows(), matrix.ncols());
    for j in 0..matrix.ncols() {
        for i in 0..matrix.nrows() {
            let value = matrix[(i, j)];
            result.re[(i, j)] = value.re;
            result.im[(i, j)] = value.im;
        }
    }
    result
}

fn comparison(complex: &Mat<c64>, real: &Matrix) -> f64 {
    let mut difference = 0.0_f64;
    for j in 0..real.ncols() {
        for i in 0..real.nrows() {
            difference = difference.max((complex[(i, j)] - real[(i, j)]).norm());
        }
    }
    difference
}

/// Re-converge g-xTB with the periodic Peierls and pair-midpoint Gaussian
/// magnetic Hamiltonian at Γ. The supplied state was converged at zero
/// field on the same `q × 1` magnetic supercell. Its basis and ionic
/// geometry remain fixed while the density, charges and exchange respond.
/// The orbital energy is per magnetic supercell.
///
/// The current model is restricted and requires a Γ reference with the
/// unified exchange functional, without AES or core anisotropy. The optional
/// reference ACP factors use the same pair-midpoint magnetic phase.
/// The field is normal to the selected plane. The unfolded basis is
/// checked against the supplied Γ state before the magnetic solve.
pub fn periodic_magnetic_gamma_scf(
    state: &GeneratedScfState,
    request: CommensurateFlux,
    plane: (usize, usize),
    options: &ComplexScfOptions,
) -> Result<MagneticGammaScf> {
    if state.unrestricted_scf.is_some() {
        return Err(GxtbError::NotImplemented {
            feature: "magnetic Γ SCF requires a zero-field restricted Γ reference with unified exchange and without electric field, core anisotropy or AES".into(),
            stage: "the commensurate magnetic Γ self-consistent field".into(),
        });
    }
    let pencil = assemble_magnetic_gamma(state, request, plane, options)?;
    let electrons = state.electronic_state.electron_count.ok_or_else(|| {
        GxtbError::InvalidInput("magnetic Γ SCF requires a reference electron count".into())
    })?;
    if electrons % 2 != 0 || electrons / 2 > state.ao_count {
        return Err(GxtbError::InvalidInput(
            "restricted magnetic Γ SCF requires an even electron count within the AO space".into(),
        ));
    }
    let initial = if pencil.flux.numerator == 0 {
        ComplexMatrix::from_real(state.scf.density.clone())
    } else {
        let eigen = generalized_hermitian_eigen(&pencil.core, &pencil.overlap)?;
        let occupied = eigen.vectors.subcols(0, electrons / 2);
        split_channels(&((occupied * occupied.adjoint()) * 2.0))
    };
    let (core, overlap) = (
        split_channels(&pencil.core),
        split_channels(&pencil.overlap),
    );
    let mut evaluator = magnetic_gamma_cycle(state, overlap.clone(), core.clone())?;
    let scf = run_complex_scf(&mut evaluator, &overlap, initial, electrons, options)?;
    Ok(MagneticGammaScf {
        flux: pencil.flux,
        overlap,
        core,
        scf,
        zero_field_metric_difference: pencil.zero_field_metric_difference,
        zero_field_core_difference: pencil.zero_field_core_difference,
        zero_field_acp_projector_difference: pencil.zero_field_acp_projector_difference,
    })
}

/// Re-converge a collinear open-shell magnetic supercell at fixed spin counts.
///
/// The magnetic AO pencil and all scope requirements are shared with
/// [`periodic_magnetic_gamma_scf`]. The α and β densities feed the total
/// shell-charge potential, per-spin exchange and shell-spin polarization
/// in the same complex metric. The field couples to the orbital Hamiltonian.
/// See [Pople and Nesbet (1954)](https://doi.org/10.1063/1.1740120)
/// for independent spin-orbital occupations.
pub fn periodic_magnetic_gamma_unrestricted_scf(
    state: &GeneratedScfState,
    request: CommensurateFlux,
    plane: (usize, usize),
    options: &ComplexScfOptions,
) -> Result<MagneticGammaUnrestrictedScf> {
    let reference = state.unrestricted_scf.as_ref().ok_or_else(|| {
        GxtbError::InvalidInput(
            "unrestricted magnetic Γ SCF requires an unrestricted reference".into(),
        )
    })?;
    let electrons = &state.electronic_state;
    let (Some(alpha), Some(beta), Some(total)) = (
        electrons.alpha_electron_count,
        electrons.beta_electron_count,
        electrons.electron_count,
    ) else {
        return Err(GxtbError::InvalidInput(
            "unrestricted magnetic Γ SCF requires recorded α and β electron counts".into(),
        ));
    };
    if alpha > state.ao_count || beta > state.ao_count || alpha.checked_add(beta) != Some(total) {
        return Err(GxtbError::InvalidInput(
            "the recorded α and β populations must sum to the electron count within the AO space"
                .into(),
        ));
    }
    let pencil = assemble_magnetic_gamma(state, request, plane, options)?;
    let (initial_alpha, initial_beta) = if pencil.flux.numerator == 0 {
        (
            ComplexMatrix::from_real(reference.alpha_density.clone()),
            ComplexMatrix::from_real(reference.beta_density.clone()),
        )
    } else {
        let eigen = generalized_hermitian_eigen(&pencil.core, &pencil.overlap)?;
        let density = |count| {
            let occupied = eigen.vectors.subcols(0, count);
            split_channels(&(occupied * occupied.adjoint()))
        };
        (density(alpha), density(beta))
    };
    let (core, overlap) = (
        split_channels(&pencil.core),
        split_channels(&pencil.overlap),
    );
    let mut evaluator = magnetic_gamma_unrestricted_cycle(state, overlap.clone(), core.clone())?;
    let scf = run_complex_unrestricted_scf(
        &mut evaluator,
        &overlap,
        initial_alpha,
        initial_beta,
        alpha,
        beta,
        options,
    )?;
    Ok(MagneticGammaUnrestrictedScf {
        flux: pencil.flux,
        overlap,
        core,
        scf,
        zero_field_metric_difference: pencil.zero_field_metric_difference,
        zero_field_core_difference: pencil.zero_field_core_difference,
        zero_field_acp_projector_difference: pencil.zero_field_acp_projector_difference,
    })
}

fn assemble_magnetic_gamma(
    state: &GeneratedScfState,
    request: CommensurateFlux,
    plane: (usize, usize),
    options: &ComplexScfOptions,
) -> Result<MagneticGammaPencil> {
    crate::calculator::require_converged_probe(state, "magnetic Γ SCF reference")?;
    let potential = &state.scc_potential;
    let molecule = &potential.molecule;
    let supercell = molecule.cell().ok_or_else(|| {
        GxtbError::InvalidInput("magnetic Γ SCF requires a periodic reference".into())
    })?;
    if plane.0 >= 3 || plane.1 >= 3 || plane.0 == plane.1 {
        return Err(GxtbError::InvalidInput(
            "magnetic Γ SCF requires two distinct lattice axes".into(),
        ));
    }
    if !supercell.periodicity().axes()[plane.0] || !supercell.periodicity().axes()[plane.1] {
        return Err(GxtbError::InvalidInput(
            "the magnetic plane requires two periodic lattice axes".into(),
        ));
    }
    if state.magnetic_field.is_some()
        || state
            .scc_options
            .kpoint_grid
            .is_some_and(|mesh| mesh != [1; 3])
        || state.scc_options.electric_field.is_some()
        || state.electronic_state.h0_anisotropy.is_some()
        || potential.aes_enabled
        || crate::magnetic::scf_complex::exchange_inputs(potential, &state.shell_charges).is_none()
    {
        return Err(GxtbError::NotImplemented {
            feature: "magnetic Γ SCF requires a zero-field Γ reference with unified exchange and without electric field, core anisotropy or AES".into(),
            stage: "the commensurate magnetic Γ self-consistent field".into(),
        });
    }
    if options.electronic_kt != 0.0 {
        return Err(GxtbError::NotImplemented {
            feature: "magnetic Γ SCF with finite temperature".into(),
            stage: "the commensurate magnetic Γ self-consistent field".into(),
        });
    }
    crate::hessian::cpscf::refuse_smeared_reference(&state.electronic_state, "magnetic Γ SCF")?;
    let q = request.denominator;
    let total = state.ao_count;
    if q == 0
        || q > i32::MAX as usize
        || total % q != 0
        || molecule.len() % q != 0
        || molecule.total_charge() % q as i32 != 0
    {
        return Err(GxtbError::InvalidInput(
            "the Γ state must contain the number of identical primitive cells and associated charge specified by the magnetic denominator".into(),
        ));
    }
    let mut vectors = *supercell.vectors();
    vectors[plane.0] = vectors[plane.0].map(|x| x / q as f64);
    let lattice = Lattice::with_periodicity(vectors, supercell.periodicity())?;
    let primitive_atoms = molecule.len() / q;
    let primitive_aos = total / q;
    let home = &molecule.atoms()[..primitive_atoms];
    for (column, atoms) in molecule.atoms().chunks_exact(primitive_atoms).enumerate() {
        let shift = vectors[plane.0].map(|value| value * column as f64);
        for (replica, atom) in atoms.iter().zip(home) {
            if replica.atomic_number != atom.atomic_number
                || (0..3).any(|axis| {
                    (replica.position[axis] - atom.position[axis] - shift[axis]).abs() > 1e-9
                })
            {
                return Err(GxtbError::InvalidInput(
                    "the magnetic Γ reference must use column-major primitive-cell replicas of the selected lattice axis".into(),
                ));
            }
        }
    }
    let primitive = Molecule::new(home.to_vec(), molecule.total_charge() / q as i32)?
        .with_cell(lattice.clone());
    let shell_end = potential
        .shells
        .partition_point(|shell| shell.ao_offset < primitive_aos);
    let shells = &potential.shells[..shell_end];
    let centres = crate::dfpt::field::primitive_ao_positions(state, molecule, primitive_aos)?;
    let blocks = build_periodic_band_blocks(
        &primitive,
        &lattice,
        shells,
        &state.scc_options,
        periodic_band_cutoff(shells),
    )?;
    let translations: Vec<_> = blocks
        .images
        .iter()
        .map(|image| image.n.map(i64::from))
        .collect();
    let home_image = translations
        .iter()
        .position(|&image| image == [0; 3])
        .ok_or_else(|| GxtbError::InvalidInput("the magnetic Γ basis has no home image".into()))?;
    let complex = |blocks: Vec<Matrix>| {
        blocks
            .into_iter()
            .map(|block| {
                Mat::from_fn(block.nrows(), block.ncols(), |i, j| {
                    c64::new(block[(i, j)], 0.0)
                })
            })
            .collect::<Vec<_>>()
    };
    let mut cell = MagneticCell::new(
        lattice,
        centres,
        translations,
        complex(blocks.h0),
        complex(blocks.raw_overlap),
        plane,
    )?;
    let flux = FluxRequest::Fraction {
        numerator: request.numerator,
        denominator: q,
    }
    .resolve(cell.cell_area(), q, 1e-12)?;
    if flux.denominator != q
        || !request.cell_area_bohr2.is_finite()
        || (request.cell_area_bohr2 - cell.cell_area()).abs() > 1e-9 * cell.cell_area()
    {
        return Err(GxtbError::InvalidInput(
            "the flux period and primitive area must describe the supplied Γ supercell".into(),
        ));
    }
    // Keep all q columns in this zero-field fold for comparison with the
    // supplied ordinary Γ supercell. This internal period is not a flux.
    let zero = CommensurateFlux {
        denominator: q,
        ..CommensurateFlux::zero(cell.cell_area())
    };
    let (_, unregularized) = MagneticSupercell::new(&cell, zero).bloch([0.0; 3])?;
    if let super::MagneticImages::Complex { overlap, .. } = &mut cell.images {
        for i in 0..primitive_aos {
            overlap[home_image][(i, i)] +=
                c64::new(state.overlap[(i, i)] - unregularized[(i, i)].re, 0.0);
        }
    }
    let (zero_core, zero_overlap) = MagneticSupercell::new(&cell, zero).bloch([0.0; 3])?;
    let zero_field_metric_difference = comparison(&zero_overlap, &state.overlap);
    let zero_field_core_difference = comparison(&zero_core, &state.h0);
    if zero_field_metric_difference > 1e-9 || zero_field_core_difference > 1e-9 {
        return Err(GxtbError::InvalidInput(format!(
            "the unfolded magnetic Γ basis disagrees with the zero-field Γ state: overlap {zero_field_metric_difference:.6e}, core {zero_field_core_difference:.6e} Hartree"
        )));
    }
    let cell = cell.with_pair_midpoint_kinetic(state)?;
    let magnetic = MagneticSupercell::new(&cell, flux);
    let (mut core, overlap) = magnetic.bloch([0.0; 3])?;
    let zero_field_acp_projector_difference = magnetic
        .acp_at_gamma(state, &primitive, shells)?
        .map(|(acp, defect)| {
            core = &core + &acp;
            defect
        });
    Ok(MagneticGammaPencil {
        flux,
        overlap,
        core,
        zero_field_metric_difference,
        zero_field_core_difference,
        zero_field_acp_projector_difference,
    })
}
