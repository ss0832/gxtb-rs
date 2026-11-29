// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Nuclear gradient of an isolated frozen-core attachment root. The Pulay
//! term and the derivatives of both occupied-state constraints follow the
//! constrained variational equation of the physical Gaussian Fock operator.
//! See <https://doi.org/10.1080/00268976900100941> and the orthogonality-
//! constrained treatment at <https://doi.org/10.1016/S0009-2614(00)00714-4>.

use super::{
    basis::shell_responses,
    constraints::{append_column, eigenvalue_derivative, parent_covector, product_response},
    fock::FockGeometry,
    gaussian::{basis_response, overlap_integral, two_center_derivative},
    projector::{DensityResponse, density_response, frame_derivative, valence_outside_core},
};
use crate::formula::CoulombShell;
use crate::integrals::{GeneratedScfOptions, GeneratedScfState};
use crate::matrix::Matrix;
use crate::response::{
    ResponseSolverConfig,
    geometry_density::{GeometryResponseColumn, density_geometry_columns_for},
    orbital_response::ORBITAL_DEGENERACY_TOLERANCE,
};
use crate::virtual_orbitals::{
    AttachmentReference, IonicVirtualOptions, IonicVirtualOrbitals, calculate_attachment,
    gaussians, invalid, occupied, parent,
};
use crate::{GxtbCalculator, GxtbError, Molecule, Result};

/// Choose a zero-based root of either frozen ionic-core energy spectrum.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IonicRoot {
    Attachment(usize),
    ParentOrthogonal(usize),
}

/// Nuclear energy derivatives in hartree/bohr for one isolated attachment root.
#[derive(Clone, Debug)]
pub struct IonicEnergyGradient {
    pub root: IonicRoot,
    pub coordinates: Vec<usize>,
    pub orbital_energy_hartree: f64,
    pub final_energy_hartree: f64,
    pub excitation_energy_hartree: f64,
    pub parent_gradient: Vec<f64>,
    pub ion_gradient: Vec<f64>,
    pub attachment_gradient: Vec<f64>,
    pub final_gradient: Vec<f64>,
    pub excitation_gradient: Vec<f64>,
    /// Largest relative residual of the parent and ion coupled SCF responses.
    pub max_response_residual: f64,
}

pub(super) fn embed_rows(c: &Matrix, n: usize) -> Matrix {
    let mut padded = Matrix::zeros(n, c.ncols());
    for i in 0..c.nrows() {
        for j in 0..c.ncols() {
            padded[(i, j)] = c[(i, j)];
        }
    }
    padded
}

pub(in crate::virtual_orbitals) fn shell_owners(
    molecule: &Molecule,
    shells: &[CoulombShell],
) -> Result<Vec<usize>> {
    shells
        .iter()
        .map(|shell| {
            molecule
                .atoms()
                .iter()
                .position(|atom| atom.position == shell.center)
                .ok_or_else(|| invalid("physical Gaussian shell has no nuclear centre"))
        })
        .collect()
}

fn occupied_responses(
    state: &GeneratedScfState,
    column: &GeometryResponseColumn,
    coordinate: usize,
    frames: &[Matrix; 2],
    frozen: usize,
    metric: &Matrix,
    dmetric: &Matrix,
) -> Result<([DensityResponse; 2], [Matrix; 2])> {
    let s_gx = &state.overlap;
    let ds_gx = state
        .electronic_state
        .overlap_derivatives
        .as_ref()
        .and_then(|all| all.get(coordinate))
        .ok_or_else(|| invalid("missing analytical g-xTB overlap response"))?;
    let mut core_frame = Matrix::zeros(metric.nrows(), frozen);
    for i in 0..frozen {
        core_frame[(state.ao_count + i, i)] = 1.0;
    }
    let core = density_response(
        &core_frame,
        &Matrix::zeros(metric.nrows(), frozen),
        metric,
        dmetric,
    )?;
    let half = state.scf.density.scaled(0.5);
    let half_d = column.density.scaled(0.5);
    let densities = state
        .unrestricted_scf
        .as_ref()
        .map_or([&half, &half], |u| [&u.alpha_density, &u.beta_density]);
    let derivatives = column
        .spin
        .as_ref()
        .map_or([&half_d, &half_d], |u| [&u.alpha, &u.beta]);
    let respond = |spin: usize| -> Result<_> {
        let valence = occupied(densities[spin], frames[spin].ncols() - frozen, s_gx, s_gx)?;
        let gx = DensityResponse {
            value: densities[spin].clone(),
            derivative: derivatives[spin].clone(),
        };
        let dvalence = frame_derivative(&valence, &gx, s_gx, ds_gx)?;
        let (projected, dprojected) = valence_outside_core(
            &embed_rows(&valence, metric.nrows()),
            &embed_rows(&dvalence, metric.nrows()),
            &core,
            metric,
            dmetric,
        )?;
        let mut physical = density_response(&projected, &dprojected, metric, dmetric)?;
        physical.value.add_assign(&core.value)?;
        physical.derivative.add_assign(&core.derivative)?;
        let expected = frames[spin].mul(&frames[spin].transpose())?;
        if physical.value.sub(&expected)?.max_abs() > 1e-8 * expected.max_abs().max(1.0) {
            return Err(invalid(
                "transported physical density disagrees with the attachment reference",
            ));
        }
        physical.value = expected;
        let dframe = frame_derivative(&frames[spin], &physical, metric, dmetric)?;
        Ok((physical, dframe))
    };
    let (alpha, da) = respond(0)?;
    let (beta, db) = respond(1)?;
    Ok(([alpha, beta], [da, db]))
}

pub(in crate::virtual_orbitals) fn density_columns(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    state: &mut GeneratedScfState,
    coordinates: &[usize],
    solver: &ResponseSolverConfig,
) -> Result<(Vec<GeometryResponseColumn>, f64)> {
    if state.scf.density.max_abs() == 0.0 {
        let columns = coordinates
            .iter()
            .map(|_| GeometryResponseColumn {
                density: Matrix::zeros(state.ao_count, state.ao_count),
                amplitude: None,
                spin: None,
            })
            .collect();
        return Ok((columns, 0.0));
    }
    let options = state.scc_options.clone();
    let (columns, report) =
        density_geometry_columns_for(calculator, molecule, &options, state, coordinates, solver)?;
    if !report.converged || report.inherited_fd_step.is_some() {
        return Err(invalid(format!(
            "analytical coupled density response is unavailable (relative residual {:.3e})",
            report.max_residual
        )));
    }
    Ok((columns, report.max_residual))
}

pub(super) struct PreparedIonicRoot {
    pub orbitals: IonicVirtualOrbitals,
    pub parent_ref: Option<parent::Reference>,
    pub retained: AttachmentReference,
    pub energy: f64,
    pub coefficient: Matrix,
}

pub(super) fn prepare_ionic_root(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    scf: &GeneratedScfOptions,
    options: &IonicVirtualOptions,
    root: IonicRoot,
) -> Result<PreparedIonicRoot> {
    let with_parent = matches!(root, IonicRoot::ParentOrthogonal(_));
    let mut opts = scf.clone();
    opts.include_derivative_buffers = true;
    opts.derivative_streaming = false;
    let (orbitals, parent_ref, retained) =
        calculate_attachment(calculator, molecule, &opts, options, with_parent, true)?;
    let retained = retained.expect("attachment reference requested");
    if orbitals.discarded_metric_directions != 0 {
        return Err(GxtbError::NotImplemented {
            feature: "nuclear attachment derivatives with discarded overlap directions".into(),
            stage: "transport of the overlap-rank cutoff subspace".into(),
        });
    }
    let (index, energies, coefficients) = match root {
        IonicRoot::Attachment(index) => (
            index,
            orbitals.orbital_energies_hartree.clone(),
            orbitals.coefficients.clone(),
        ),
        IonicRoot::ParentOrthogonal(index) => {
            let reference = parent_ref.as_ref().expect("parent constraint requested");
            let (overlaps, _) = parent::moments(&orbitals, reference)?;
            let norm = overlaps.data().iter().map(|x| x * x).sum::<f64>().sqrt();
            if norm <= 32.0 * f64::EPSILON * overlaps.nrows() as f64 {
                return Err(invalid(
                    "the parent determinant constraint is rank deficient",
                ));
            }
            let (energies, rotation) = parent::constrained_rotation(&orbitals, &overlaps)?;
            if energies[0] + orbitals.ionization_hartree <= 0.0 {
                return Err(invalid(
                    "the parent is unstable against the selected attachment channel",
                ));
            }
            (index, energies, orbitals.coefficients.mul(&rotation)?)
        }
    };
    let energy = *energies
        .get(index)
        .ok_or_else(|| invalid("attachment root index out of range"))?;
    if energies
        .iter()
        .enumerate()
        .any(|(i, &e)| i != index && (e - energy).abs() < ORBITAL_DEGENERACY_TOLERANCE)
    {
        return Err(invalid(
            "an individual attachment derivative requires an isolated nondegenerate root",
        ));
    }
    let mut coefficient = Matrix::zeros(coefficients.nrows(), 1);
    for i in 0..coefficient.nrows() {
        coefficient[(i, 0)] = coefficients[(i, index)];
    }
    Ok(PreparedIonicRoot {
        orbitals,
        parent_ref,
        retained,
        energy,
        coefficient,
    })
}

pub(in crate::virtual_orbitals) fn validated_coordinates(
    molecule: &Molecule,
    coordinates: Option<&[usize]>,
) -> Result<Vec<usize>> {
    let coords = coordinates.map_or_else(|| (0..3 * molecule.len()).collect(), <[_]>::to_vec);
    if coords.is_empty() || coords.iter().any(|&c| c >= 3 * molecule.len()) {
        return Err(invalid("choose at least one valid Cartesian coordinate"));
    }
    Ok(coords)
}

/// Differentiate the ion total energy, the attachment root, their sum and
/// its gap from the neutral parent. `coordinates = None` returns every
/// Cartesian coordinate in atom-major x/y/z order.
pub fn ionic_energy_gradient(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    scf: &GeneratedScfOptions,
    options: &IonicVirtualOptions,
    root: IonicRoot,
    coordinates: Option<&[usize]>,
    solver: &ResponseSolverConfig,
) -> Result<IonicEnergyGradient> {
    let coords = validated_coordinates(molecule, coordinates)?;
    let with_parent = matches!(root, IonicRoot::ParentOrthogonal(_));
    let PreparedIonicRoot {
        orbitals,
        parent_ref,
        mut retained,
        energy,
        coefficient: c,
    } = prepare_ionic_root(calculator, molecule, scf, options, root)?;
    let (ion_response, ion_residual) = density_columns(
        calculator,
        &retained.ion_molecule,
        &mut retained.ion,
        &coords,
        solver,
    )?;
    let (parent_response, parent_residual) = if with_parent {
        density_columns(calculator, molecule, &mut retained.parent, &coords, solver)?
    } else {
        (Vec::new(), 0.0)
    };
    let ion_basis = &orbitals.basis;
    let ion_aos = gaussians::functions(ion_basis)?;
    let ion_owners = shell_owners(molecule, ion_basis)?;
    let s = &retained.integrals.overlap;
    let frozen = orbitals.frozen_core_orbitals;
    let ion_frames = retained.occupied.map(|frame| embed_rows(&frame, s.nrows()));
    let parent_geometry = parent_ref
        .as_ref()
        .map(|reference| -> Result<_> {
            let basis = &reference.basis;
            let [metric, ..] = gaussians::cross_moments(basis, basis, [0.0; 3])?;
            let [cross, ..] = gaussians::cross_moments(basis, ion_basis, [0.0; 3])?;
            Ok((
                gaussians::functions(basis)?,
                shell_owners(molecule, basis)?,
                metric,
                cross,
            ))
        })
        .transpose()?;

    let mut attachment_gradient = Vec::with_capacity(coords.len());
    let spin = retained.spin;
    let occupied_ion = ion_frames.iter().any(|frame| frame.ncols() != 0);
    for (i, &coordinate) in coords.iter().enumerate() {
        let motion = shell_responses(&retained.ion, ion_basis, &ion_owners, coordinate)?;
        let geometry = FockGeometry::build(
            &retained.ion_molecule,
            ion_basis,
            &ion_aos,
            &motion,
            coordinate,
            occupied_ion,
        )?;
        let ds = &geometry.overlap;
        let (density, dion) = occupied_responses(
            &retained.ion,
            &ion_response[i],
            coordinate,
            &ion_frames,
            frozen,
            s,
            ds,
        )?;
        let mut total = density[0].value.clone();
        total.add_assign(&density[1].value)?;
        let mut dtotal = density[0].derivative.clone();
        dtotal.add_assign(&density[1].derivative)?;
        let dfock =
            geometry.relaxed_expectation(&total, &dtotal, &ion_frames[spin], &dion[spin], &c)?;
        let (mut g, mut dg) = product_response(s, ds, &ion_frames[spin], &dion[spin])?;
        if let (Some(reference), Some((parent_aos, owners, metric, cross))) =
            (&parent_ref, &parent_geometry)
        {
            let parent_motion =
                shell_responses(&retained.parent, &reference.basis, owners, coordinate)?;
            let dparent_aos =
                basis_response(&reference.basis, parent_aos, &parent_motion, [0.0; 3])?;
            let ds_parent = two_center_derivative(
                parent_aos,
                parent_aos,
                &dparent_aos,
                &dparent_aos,
                overlap_integral,
            )?;
            let dion_aos = basis_response(ion_basis, &ion_aos, &motion, [0.0; 3])?;
            let dcross = two_center_derivative(
                parent_aos,
                &ion_aos,
                &dparent_aos,
                &dion_aos,
                overlap_integral,
            )?;
            let (_, dparent) = occupied_responses(
                &retained.parent,
                &parent_response[i],
                coordinate,
                &reference.parent,
                frozen,
                metric,
                &ds_parent,
            )?;
            let (parent_g, parent_dg) = parent_covector(
                &reference.parent,
                &dparent,
                &ion_frames,
                &dion,
                cross,
                &dcross,
                spin,
            )?;
            g = append_column(&g, &parent_g);
            dg = append_column(&dg, &parent_dg);
        }
        attachment_gradient.push(eigenvalue_derivative(
            &c,
            energy,
            &retained.fock,
            dfock,
            s,
            ds,
            &g,
            &dg,
        )?);
    }
    let component = |gradient: Option<Vec<[f64; 3]>>| -> Result<Vec<f64>> {
        let gradient =
            gradient.ok_or_else(|| invalid("missing analytic ground-state energy gradient"))?;
        Ok(coords.iter().map(|&k| gradient[k / 3][k % 3]).collect())
    };
    let parent_gradient = component(retained.parent_gradient)?;
    let ion_gradient = component(retained.ion_gradient)?;
    let final_gradient: Vec<_> = ion_gradient
        .iter()
        .zip(&attachment_gradient)
        .map(|(i, e)| i + e)
        .collect();
    let excitation_gradient = final_gradient
        .iter()
        .zip(&parent_gradient)
        .map(|(f, p)| f - p)
        .collect();
    Ok(IonicEnergyGradient {
        root,
        coordinates: coords,
        orbital_energy_hartree: energy,
        final_energy_hartree: orbitals.ion_energy_hartree + energy,
        excitation_energy_hartree: orbitals.ionization_hartree + energy,
        parent_gradient,
        ion_gradient,
        attachment_gradient,
        final_gradient,
        excitation_gradient,
        max_response_residual: ion_residual.max(parent_residual),
    })
}
