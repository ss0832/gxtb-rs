// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Analytic mixed nuclear response of a frozen-core attachment surface.
//! The derivative of the constrained generalized eigenproblem uses the
//! moving-metric treatment of Pulay, <https://doi.org/10.1080/00268976900100941>.

use super::{
    basis::{shell_mixed_coefficients, shell_responses},
    constraints::{append_motion_column, eigenvalue_mixed_derivative, mixed_parent_covector},
    density_hessian::{SecondDensityResponse, second_density_response},
    fock::{FockGeometry, orbital_terms},
    gaussian::{
        basis_response, mixed_basis_response, overlap_integral, two_center_derivative,
        two_center_mixed_derivative,
    },
    ionic::{
        IonicRoot, PreparedIonicRoot, density_columns, embed_rows, prepare_ionic_root,
        shell_owners, validated_coordinates,
    },
    metric::{MatrixMotion, normalize_frame},
};
use crate::formula::CoulombShell;
use crate::hessian::{analytic_hessian_report_with_solver, overlap::RawOverlapHessianContext};
use crate::integrals::{GeneratedScfOptions, GeneratedScfState};
use crate::matrix::Matrix;
use crate::response::{
    ResponseSolverConfig, geometry_density::GeometryResponseColumn, perturbation::Provenance,
};
use crate::virtual_orbitals::{IonicVirtualOptions, gaussians, invalid, occupied};
use crate::{GxtbCalculator, Molecule, Result};

/// Nuclear second derivatives for the same energy conventions as the gradient.
/// Every matrix is in hartree/bohr² and indexed by the selected coordinates.
#[derive(Clone, Debug)]
pub struct IonicEnergyHessian {
    atom_count: usize,
    pub root: IonicRoot,
    pub coordinates: Vec<usize>,
    pub orbital_energy_hartree: f64,
    pub final_energy_hartree: f64,
    pub excitation_energy_hartree: f64,
    pub parent_hessian: Matrix,
    pub ion_hessian: Matrix,
    pub attachment_hessian: Matrix,
    pub final_hessian: Matrix,
    pub excitation_hessian: Matrix,
    /// Maximum absolute pre-symmetrization defect in hartree/bohr².
    pub antisymmetry: f64,
    /// Largest relative residual of the first and second density response.
    pub max_response_residual: f64,
}

fn physical_frames(
    state: &GeneratedScfState,
    first: [&GeometryResponseColumn; 2],
    second: &SecondDensityResponse,
    frames: &[Matrix; 2],
    frozen: usize,
    physical_metric: &MatrixMotion,
) -> Result<[MatrixMotion; 2]> {
    let gx_metric = &state.overlap;
    let n = physical_metric.value.nrows();
    let mut core = Matrix::zeros(n, frozen);
    for i in 0..frozen {
        core[(state.ao_count + i, i)] = 1.0;
    }
    let core = normalize_frame(&MatrixMotion::constant(core), physical_metric)?;
    let core_projector = core.mul(&core.transpose())?;
    let mut complement = MatrixMotion::constant(Matrix::identity(n));
    complement.add_scaled_assign(&core_projector.mul(physical_metric)?, -1.0)?;
    let half = state.scf.density.scaled(0.5);
    let density = state
        .unrestricted_scf
        .as_ref()
        .map_or([&half, &half], |u| [&u.alpha_density, &u.beta_density]);
    let dx = first[0].density.scaled(0.5);
    let dy = first[1].density.scaled(0.5);
    let dx = first[0]
        .spin
        .as_ref()
        .map_or([&dx, &dx], |u| [&u.alpha, &u.beta]);
    let dy = first[1]
        .spin
        .as_ref()
        .map_or([&dy, &dy], |u| [&u.alpha, &u.beta]);
    let respond = |spin: usize| -> Result<MatrixMotion> {
        let value = occupied(
            density[spin],
            frames[spin].ncols() - frozen,
            gx_metric,
            gx_metric,
        )?;
        let dual = gx_metric.mul(&value)?;
        let valence = MatrixMotion {
            value: embed_rows(&value, n),
            x: embed_rows(&dx[spin].mul(&dual)?, n),
            y: embed_rows(&dy[spin].mul(&dual)?, n),
            xy: embed_rows(&second.spin[spin].mul(&dual)?, n),
        };
        let valence = normalize_frame(&complement.mul(&valence)?, physical_metric)?;
        let mut density = valence.mul(&valence.transpose())?;
        density.add_scaled_assign(&core_projector, 1.0)?;
        // Anchor the occupied frame at the exact base determinant. The
        // propagating coordinates span the same moving physical subspace.
        let anchor = MatrixMotion::constant(physical_metric.value.mul(&frames[spin])?);
        let out = normalize_frame(&density.mul(&anchor)?, physical_metric)?;
        if out.value.sub(&frames[spin])?.max_abs() > 1e-8 {
            return Err(invalid(
                "the transported determinant differs from the frozen ionic reference",
            ));
        }
        Ok(out)
    };
    Ok([respond(0)?, respond(1)?])
}

fn sum_rule_error(h: &Matrix, coordinates: &[usize], n: usize) -> Option<f64> {
    if coordinates.len() != 3 * n || coordinates.iter().enumerate().any(|(i, &j)| i != j) {
        return None;
    }
    let mut error = 0.0_f64;
    for a in 0..h.nrows() {
        for axis in 0..3 {
            error = error.max((0..n).map(|i| h[(a, 3 * i + axis)]).sum::<f64>().abs());
        }
    }
    Some(error)
}

/// Exact axis reflections of the input geometry. Only a bijective mapping
/// of identical nuclei and exactly matching positions qualifies.
fn reflections(molecule: &Molecule) -> Vec<(Vec<usize>, [i8; 3])> {
    let atoms = molecule.atoms();
    let midpoint_twice: [f64; 3] = std::array::from_fn(|k| {
        let (min, max) = atoms
            .iter()
            .fold((f64::INFINITY, f64::NEG_INFINITY), |(min, max), atom| {
                (min.min(atom.position[k]), max.max(atom.position[k]))
            });
        min + max
    });
    (1..8)
        .filter_map(|mask| {
            let sign: [i8; 3] = std::array::from_fn(|k| if mask & (1 << k) == 0 { 1 } else { -1 });
            let mut used = vec![false; atoms.len()];
            let mut permutation = Vec::with_capacity(atoms.len());
            for atom in atoms {
                let position = std::array::from_fn(|k| {
                    if sign[k] > 0 {
                        atom.position[k]
                    } else {
                        midpoint_twice[k] - atom.position[k]
                    }
                });
                let target = atoms.iter().enumerate().position(|(i, candidate)| {
                    !used[i]
                        && candidate.atomic_number == atom.atomic_number
                        && candidate.position == position
                })?;
                used[target] = true;
                permutation.push(target);
            }
            Some((permutation, sign))
        })
        .collect()
}

fn reflected_basis(
    shells: &[CoulombShell],
    owners: &[usize],
    aos: &[Vec<gaussians::Term>],
    permutation: &[usize],
    sign: [i8; 3],
) -> Option<Vec<(usize, f64)>> {
    let mut mapping = vec![(0, 0.0); aos.len()];
    let mut used = vec![false; shells.len()];
    for (i, source) in shells.iter().enumerate() {
        let target = shells.iter().enumerate().position(|(j, candidate)| {
            !used[j]
                && owners[j] == permutation[owners[i]]
                && candidate.angular_momentum == source.angular_momentum
                && candidate.exponents == source.exponents
                && candidate
                    .coefficients
                    .iter()
                    .zip(&source.coefficients)
                    .all(|(a, b)| (a - b).abs() < 2e-13 * a.abs().max(b.abs()).max(1.0))
        })?;
        used[target] = true;
        for m in 0..=2 * source.angular_momentum {
            let source_ao = source.ao_offset + m;
            let phase = |angular: [usize; 3]| {
                (0..3)
                    .filter(|&k| angular[k] % 2 == 1)
                    .map(|k| sign[k])
                    .product::<i8>()
            };
            let terms = &aos[source_ao];
            let eigenphase = phase(terms.first()?.angular);
            if terms.iter().any(|t| phase(t.angular) != eigenphase) {
                return None;
            }
            mapping[source_ao] = (shells[target].ao_offset + m, f64::from(eigenphase));
        }
    }
    Some(mapping)
}

fn density_respects_reflection(density: &[Matrix; 2], mapping: &[(usize, f64)]) -> bool {
    density.iter().all(|spin| {
        let tolerance = 2e-9 * spin.max_abs().max(1.0);
        mapping.iter().enumerate().all(|(i, &(a, si))| {
            mapping
                .iter()
                .enumerate()
                .all(|(j, &(b, sj))| (spin[(a, b)] - si * sj * spin[(i, j)]).abs() < tolerance)
        })
    })
}

fn spin_density(frames: &[Matrix; 2]) -> Result<[Matrix; 2]> {
    Ok([
        frames[0].mul(&frames[0].transpose())?,
        frames[1].mul(&frames[1].transpose())?,
    ])
}

fn reflected_curvature(
    computed: &Matrix,
    reflections: &[(Vec<usize>, [i8; 3])],
    coords: &[usize],
    i: usize,
    j: usize,
) -> Option<f64> {
    let mut result = None;
    for (permutation, sign) in reflections {
        let (a, b) = (permutation[i], permutation[j]);
        let orientation = sign[coords[i] % 3] * sign[coords[j] % 3];
        if (a, b) == (i, j) && orientation == -1 {
            return Some(0.0);
        }
        if a < coords.len() && b < coords.len() && (a, b) < (i, j) {
            result = Some(f64::from(orientation) * computed[(a, b)]);
        }
    }
    result
}

impl IonicEnergyHessian {
    /// Maximum excitation-Hessian translational sum, when all coordinates
    /// were requested in their standard order. No sum rule is imposed.
    pub fn excitation_acoustic_sum_residual(&self) -> Option<f64> {
        sum_rule_error(&self.excitation_hessian, &self.coordinates, self.atom_count)
    }
}

/// Exact second derivative on a locally smooth, nondegenerate attachment
/// branch. `coordinates = None` yields the full Cartesian matrix.
pub fn ionic_energy_hessian(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    scf: &GeneratedScfOptions,
    options: &IonicVirtualOptions,
    root: IonicRoot,
    coordinates: Option<&[usize]>,
    solver: &ResponseSolverConfig,
) -> Result<IonicEnergyHessian> {
    let coords = validated_coordinates(molecule, coordinates)?;
    let mut opts = scf.clone();
    opts.need_hessian = true;
    opts.include_derivative_buffers = true;
    opts.derivative_streaming = false;
    let PreparedIonicRoot {
        orbitals,
        parent_ref,
        mut retained,
        energy,
        coefficient,
    } = prepare_ionic_root(calculator, molecule, &opts, options, root, false)?;
    let ground = |m: &Molecule| -> Result<_> {
        let hessian = analytic_hessian_report_with_solver(calculator, m, &opts, solver)?;
        if !hessian.converged || hessian.provenance != Provenance::Analytic {
            return Err(invalid(
                "attachment Hessian requires analytic and converged reference Hessians",
            ));
        }
        Ok(hessian)
    };
    let parent_hess = ground(molecule)?;
    let ion_hess = ground(&retained.ion_molecule)?;
    let mut max_residual = parent_hess.max_cg_residual.max(ion_hess.max_cg_residual);
    let (ion_first, ion_residual) = density_columns(
        calculator,
        &retained.ion_molecule,
        &mut retained.ion,
        &coords,
        solver,
    )?;
    max_residual = max_residual.max(ion_residual);
    let parent_first = if parent_ref.is_some() {
        let (data, residual) =
            density_columns(calculator, molecule, &mut retained.parent, &coords, solver)?;
        max_residual = max_residual.max(residual);
        data
    } else {
        Vec::new()
    };
    let ion_drivers = RawOverlapHessianContext::build(
        calculator.parameters(),
        &retained.ion_molecule,
        &opts,
        0.0,
    )?;
    let ion_basis = &orbitals.basis;
    let ion_aos = gaussians::functions(ion_basis)?;
    let ion_owners = shell_owners(molecule, ion_basis)?;
    let s = &retained.integrals.overlap;
    let frozen = orbitals.frozen_core_orbitals;
    let ion_frames = retained.occupied.map(|frame| embed_rows(&frame, s.nrows()));
    let occupied_ion = ion_frames.iter().any(|frame| frame.ncols() != 0);
    let parent_data = parent_ref
        .as_ref()
        .map(|reference| -> Result<_> {
            let drivers =
                RawOverlapHessianContext::build(calculator.parameters(), molecule, &opts, 0.0)?;
            let [metric, ..] =
                gaussians::cross_moments(&reference.basis, &reference.basis, [0.0; 3])?;
            let [cross, ..] = gaussians::cross_moments(&reference.basis, ion_basis, [0.0; 3])?;
            Ok((
                drivers,
                gaussians::functions(&reference.basis)?,
                shell_owners(molecule, &reference.basis)?,
                metric,
                cross,
            ))
        })
        .transpose()?;
    let n = coords.len();
    let mut root_hessian = Matrix::zeros(n, n);
    let spin = retained.spin;
    let zero = [0.0; 3];
    // A symmetric nuclear geometry can still have symmetry-broken spin
    // densities. Reuse a derivative only for a reflection respected by
    // both determinants in this branch and by the isolated attachment orbital.
    let ion_density = spin_density(&ion_frames)?;
    let parent_density = parent_ref
        .as_ref()
        .map(|p| spin_density(&p.parent))
        .transpose()?;
    let mut coordinate_reflections = Vec::new();
    for (atom_permutation, sign) in reflections(molecule) {
        let Some(ao) = reflected_basis(ion_basis, &ion_owners, &ion_aos, &atom_permutation, sign)
        else {
            continue;
        };
        if !density_respects_reflection(&ion_density, &ao) {
            continue;
        }
        let mut transformed = Matrix::zeros(coefficient.nrows(), 1);
        for (i, &(row, phase)) in ao.iter().enumerate() {
            transformed[(row, 0)] = phase * coefficient[(i, 0)];
        }
        let overlap = coefficient.transpose_mul(&s.mul(&transformed)?)?[(0, 0)];
        if (1.0 - overlap.abs()).abs() > 2e-9 {
            continue;
        }
        if let (Some(reference), Some((_, aos, owners, _, _)), Some(density)) =
            (&parent_ref, &parent_data, &parent_density)
        {
            let Some(ao) = reflected_basis(&reference.basis, owners, aos, &atom_permutation, sign)
            else {
                continue;
            };
            if !density_respects_reflection(density, &ao) {
                continue;
            }
        }
        let coordinates = coords
            .iter()
            .map(|&k| {
                let reflected = 3 * atom_permutation[k / 3] + k % 3;
                coords.iter().position(|&a| a == reflected).unwrap_or(n)
            })
            .collect();
        coordinate_reflections.push((coordinates, sign));
    }
    let mut first_actions = vec![None; n];
    for (i, &a) in coords.iter().enumerate() {
        let ax = shell_responses(&retained.ion, ion_basis, &ion_owners, a)?;
        let geo_a = FockGeometry::build(
            &retained.ion_molecule,
            ion_basis,
            &ion_aos,
            &ax,
            a,
            occupied_ion,
        )?;
        for (j, &b) in coords.iter().enumerate() {
            if let Some(value) =
                reflected_curvature(&root_hessian, &coordinate_reflections, &coords, i, j)
            {
                root_hessian[(i, j)] = value;
                continue;
            }
            let ab = shell_responses(&retained.ion, ion_basis, &ion_owners, b)?;
            let coeff_ab = shell_mixed_coefficients(&retained.ion, ion_basis, &ion_drivers, a, b)?;
            let geo_b = FockGeometry::build(
                &retained.ion_molecule,
                ion_basis,
                &ion_aos,
                &ab,
                b,
                occupied_ion,
            )?;
            let geo_ab = FockGeometry::build_mixed(
                &retained.ion_molecule,
                ion_basis,
                &ion_aos,
                &ax,
                &ab,
                &coeff_ab,
                [a, b],
                occupied_ion,
            )?;
            let second = second_density_response(
                calculator,
                &retained.ion_molecule,
                &mut retained.ion,
                a,
                b,
                &ion_first[i],
                &ion_first[j],
                solver,
            )?;
            max_residual = max_residual.max(second.relative_residual);
            let ion_metric = MatrixMotion {
                value: s.clone(),
                x: geo_a.overlap.clone(),
                y: geo_b.overlap.clone(),
                xy: geo_ab.overlap.clone(),
            };
            let frames = physical_frames(
                &retained.ion,
                [&ion_first[i], &ion_first[j]],
                &second,
                &ion_frames,
                frozen,
                &ion_metric,
            )?;
            let pa = frames[0].mul(&frames[0].transpose())?;
            let pb = frames[1].mul(&frames[1].transpose())?;
            let mut total = pa.clone();
            total.add_scaled_assign(&pb, 1.0)?;
            let active = if spin == 0 { &pa } else { &pb };
            for (coordinate, geometry, d_total, d_active) in [
                (i, &geo_a, &total.x, &active.x),
                (j, &geo_b, &total.y, &active.y),
            ] {
                if first_actions[coordinate].is_none() {
                    let first = geometry.relaxed_action(
                        &retained.integrals,
                        &total.value,
                        d_total,
                        d_active,
                        &frames[spin].value,
                        &coefficient,
                    )?;
                    first_actions[coordinate] = Some(first);
                }
            }
            let mixed = geo_ab.mixed_relaxed_expectation(
                &geo_a,
                &geo_b,
                &total,
                &frames[spin],
                &coefficient,
            )?;
            let mut constraint = ion_metric.mul(&frames[spin])?;
            if let (Some(reference), Some((drivers, p_aos, owners, s0, cross0))) =
                (&parent_ref, &parent_data)
            {
                let bx = shell_responses(&retained.parent, &reference.basis, owners, a)?;
                let by = shell_responses(&retained.parent, &reference.basis, owners, b)?;
                let bxy =
                    shell_mixed_coefficients(&retained.parent, &reference.basis, drivers, a, b)?;
                let px = basis_response(&reference.basis, p_aos, &bx, zero)?;
                let py = basis_response(&reference.basis, p_aos, &by, zero)?;
                let pxy =
                    mixed_basis_response(&reference.basis, p_aos, &bx, &by, &bxy, zero, zero)?;
                let parent_terms = orbital_terms(p_aos, &px, &py, &pxy);
                let ix = basis_response(ion_basis, &ion_aos, &ax, zero)?;
                let iy = basis_response(ion_basis, &ion_aos, &ab, zero)?;
                let ixy =
                    mixed_basis_response(ion_basis, &ion_aos, &ax, &ab, &coeff_ab, zero, zero)?;
                let ion_terms = orbital_terms(&ion_aos, &ix, &iy, &ixy);
                let parent_metric = MatrixMotion {
                    value: s0.clone(),
                    x: two_center_derivative(p_aos, p_aos, &px, &px, overlap_integral)?,
                    y: two_center_derivative(p_aos, p_aos, &py, &py, overlap_integral)?,
                    xy: two_center_mixed_derivative(
                        &parent_terms,
                        &parent_terms,
                        overlap_integral,
                    )?,
                };
                let cross = MatrixMotion {
                    value: cross0.clone(),
                    x: two_center_derivative(p_aos, &ion_aos, &px, &ix, overlap_integral)?,
                    y: two_center_derivative(p_aos, &ion_aos, &py, &iy, overlap_integral)?,
                    xy: two_center_mixed_derivative(&parent_terms, &ion_terms, overlap_integral)?,
                };
                let second = second_density_response(
                    calculator,
                    molecule,
                    &mut retained.parent,
                    a,
                    b,
                    &parent_first[i],
                    &parent_first[j],
                    solver,
                )?;
                max_residual = max_residual.max(second.relative_residual);
                let parent_frames = physical_frames(
                    &retained.parent,
                    [&parent_first[i], &parent_first[j]],
                    &second,
                    &reference.parent,
                    frozen,
                    &parent_metric,
                )?;
                constraint = append_motion_column(
                    &constraint,
                    &mixed_parent_covector(&parent_frames, &frames, &cross, spin)?,
                );
            }
            root_hessian[(i, j)] = eigenvalue_mixed_derivative(
                &coefficient,
                energy,
                &retained.fock,
                [
                    first_actions[i]
                        .as_ref()
                        .expect("first Fock action prepared"),
                    first_actions[j]
                        .as_ref()
                        .expect("first Fock action prepared"),
                ],
                mixed,
                &ion_metric,
                &constraint,
            )?;
        }
    }
    let antisymmetry = root_hessian
        .sub(&root_hessian.transpose())?
        .max_abs()
        .max(parent_hess.antisymmetry)
        .max(ion_hess.antisymmetry);
    root_hessian.symmetrize();
    let select = |full: &Matrix| {
        let mut selected = Matrix::zeros(n, n);
        for (i, &a) in coords.iter().enumerate() {
            for (j, &b) in coords.iter().enumerate() {
                selected[(i, j)] = full[(a, b)];
            }
        }
        selected
    };
    let parent_hessian = select(&parent_hess.cartesian);
    let ion_hessian = select(&ion_hess.cartesian);
    let mut final_hessian = ion_hessian.clone();
    final_hessian.add_assign(&root_hessian)?;
    let excitation_hessian = final_hessian.sub(&parent_hessian)?;
    Ok(IonicEnergyHessian {
        atom_count: molecule.len(),
        root,
        coordinates: coords,
        orbital_energy_hartree: energy,
        final_energy_hartree: orbitals.ion_energy_hartree + energy,
        excitation_energy_hartree: orbitals.ionization_hartree + energy,
        parent_hessian,
        ion_hessian,
        attachment_hessian: root_hessian,
        final_hessian,
        excitation_hessian,
        antisymmetry,
        max_response_residual: max_residual,
    })
}
