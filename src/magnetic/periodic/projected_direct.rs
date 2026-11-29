// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Direct adjoint of the projected valence orbital shielding.
//!
//! The moment-array and orbital magnetization conventions are those of
//! [Thonhauser et al. (2009)](https://doi.org/10.1063/1.3216028).
//! This calculation reverses the coupled exchange response of that
//! projected model, with three adjoint solves independent of atom count.

use faer::{Mat, c64};

use super::converse::{angular_variation, fold_source_on_torus};
use super::nuclear_dipole_bloch::fold_nuclear_dipole_bloch;
use super::orbital_reference::{OrbitalChannel, OrbitalPoint, OrbitalReference};
use super::projected_orbital_moment_at_k;
use super::{
    ConverseNmrOptions, PeriodicMagneticBlochVariation, periodic_nuclear_dipole_operators,
};
use crate::dfpt::orthogonal_interpolation::OrthogonalFock;
use crate::dfpt::phased::Torus;
use crate::error::{GxtbError, Result};
use crate::integrals::GeneratedScfState;
use crate::magnetic::susceptibility::{
    AntiHermitianKernel, ImaginaryResponse, ImaginarySector, UnrestrictedImaginarySector,
};
use crate::matrix::Matrix;
use crate::response::assembly_2np1::unrestricted_system;
use crate::response::perturbation::Provenance;
use crate::response::solver::{ResponseReport, SolveSummary};

/// Orbital shielding of the SCF-grid-projected valence model, with the
/// uniform orbital moment as the adjoint source.
#[derive(Clone, Debug, PartialEq)]
pub struct ProjectedDirectNmr {
    /// Per-nucleus shielding in ppm, with uniform field rows and moment columns.
    pub sigma_ppm: Vec<[[f64; 3]; 3]>,
    /// Primitive moment-array volume in bohr³.
    pub cell_volume: f64,
    /// Whether all three adjoint responses converged.
    pub converged: bool,
    /// Largest relative residual of the adjoint responses.
    pub residual: f64,
    /// Number of response operator applications.
    pub iterations: usize,
    /// Basis projection and solver diagnostics.
    pub warnings: Vec<String>,
    /// Origin of the derivatives in the stated projected model.
    pub provenance: Provenance,
}

fn point_variation(
    channel: &OrbitalChannel,
    point: &OrbitalPoint,
    fock: &Mat<c64>,
    momentum: &[Mat<c64>; 3],
    angular: &[Mat<c64>; 3],
) -> Result<[f64; 3]> {
    projected_orbital_moment_at_k(
        &point.pencil(),
        channel.occupied,
        channel.chemical_potential,
        Some(&PeriodicMagneticBlochVariation {
            fock,
            fock_momentum: momentum,
            angular_momentum: angular,
            chemical_potential: 0.0,
        }),
    )?
    .derivative
    .ok_or_else(|| {
        GxtbError::InvalidInput("projected orbital moment returned no derivative".into())
    })
}

fn primitive_exchange_adjoint(
    channel: &OrbitalChannel,
    points: &[OrbitalPoint],
    torus: Torus,
    nao: usize,
) -> Result<[Matrix; 3]> {
    let cells = torus.cells();
    let mut result = std::array::from_fn(|_| Matrix::zeros(nao * cells, nao * cells));
    if channel.occupied == 0 {
        return Ok(result);
    }
    let zero_angular = std::array::from_fn(|_| Mat::zeros(nao, nao));
    let mut basis = vec![Matrix::zeros(nao, nao); cells];
    let weight = channel.ground.kpoint_weight() * channel.ground.f_max() / (2 * cells) as f64;
    for image in 0..cells {
        let reverse = torus.negate(image);
        for i in 0..nao {
            for j in 0..nao {
                if (image, i, j) >= (reverse, j, i) {
                    continue;
                }
                basis[image][(i, j)] = 1.0;
                basis[reverse][(j, i)] = -1.0;
                let model =
                    OrthogonalFock::imaginary_variation(&channel.ground, &channel.centres, &basis)?;
                let mut coordinates = [0.0; 3];
                for point in points {
                    let fold = |axes| {
                        model.ao_fock(
                            &channel.images.overlap,
                            &channel.images.translations,
                            point.k,
                            axes,
                        )
                    };
                    let fock = fold(&[])?;
                    let momentum = [fold(&[0])?, fold(&[1])?, fold(&[2])?];
                    let derivative =
                        point_variation(channel, point, &fock, &momentum, &zero_angular)?;
                    for (total, value) in coordinates.iter_mut().zip(derivative) {
                        *total += weight * value;
                    }
                }
                for left in 0..cells {
                    let right = torus.add(left, image);
                    let row = left * nao + i;
                    let col = right * nao + j;
                    for (matrix, value) in result.iter_mut().zip(coordinates) {
                        matrix[(row, col)] = value;
                        matrix[(col, row)] = -value;
                    }
                }
                basis[image][(i, j)] = 0.0;
                basis[reverse][(j, i)] = 0.0;
            }
        }
    }
    Ok(result)
}

fn solve_moment_adjoints(
    state: &GeneratedScfState,
    gradient: &[[Matrix; 3]],
    options: &ConverseNmrOptions,
) -> Result<(Vec<[Matrix; 3]>, ResponseReport)> {
    let mut report = ResponseReport::new();
    let mut record = |label: String, response: &ImaginaryResponse| {
        report.absorb_summary(
            SolveSummary {
                perturbation: label,
                residual: response.residual,
                iterations: response.iterations,
                converged: response.converged,
            },
            &response.warnings,
        );
    };
    let n = state.ao_count;
    let blank = || std::array::from_fn(|_| Matrix::zeros(n, n));
    if let [alpha, beta] = gradient {
        let reference = unrestricted_system(state)?;
        let solver = UnrestrictedImaginarySector::new(
            state,
            &reference,
            state.shell_charges.clone(),
            options.solver,
        )?;
        let mut up = blank();
        let mut down = blank();
        for axis in 0..3 {
            let sources = [solver.kernel(&alpha[axis])?, solver.kernel(&beta[axis])?];
            let label = format!("orbital shielding adjoint axis {axis}");
            let [a, b] = solver.solve(sources.each_ref(), None, &label)?;
            record(label, &a);
            up[axis] = a.density;
            down[axis] = b.density;
        }
        Ok((vec![up, down], report))
    } else if let [gradient] = gradient {
        let solver = ImaginarySector::new(state, state.shell_charges.clone(), options.solver)?;
        let mut result = blank();
        for (axis, (block, output)) in gradient.iter().zip(&mut result).enumerate() {
            let source = solver.kernel(block)?;
            let label = format!("orbital shielding adjoint axis {axis}");
            let response = solver.solve(&source, None, &label)?;
            record(label, &response);
            *output = response.density;
        }
        Ok((vec![result], report))
    } else {
        Err(GxtbError::InvalidInput(
            "orbital shielding adjoints require one or two spin channels".into(),
        ))
    }
}

/// Projected direct valence shielding using three adjoint coupled responses.
///
/// The method uses the same projected orbital moment as the converse
/// model, its Gaussian nuclear dipole operator and the specified cutoffs.
/// It reports the orbital contribution to mixed derivatives in this
/// model for zero-field integer-filled bulk references.
pub fn projected_direct_nmr_shieldings(
    state: &GeneratedScfState,
    options: &ConverseNmrOptions,
) -> Result<ProjectedDirectNmr> {
    options.solver.validate()?;
    let reference = OrbitalReference::new(state)?;
    if reference.lattice.periodicity().axes() != [true; 3] {
        return Err(GxtbError::InvalidInput(
            "projected direct NMR needs a three-dimensional bulk lattice".into(),
        ));
    }
    let torus = Torus::new(reference.replication)?;
    let nao = state.ao_count / torus.cells();
    let mut points = Vec::with_capacity(reference.channels.len());
    let mut gradient = Vec::with_capacity(reference.channels.len());
    for channel in &reference.channels {
        if channel.occupied != 0
            && channel.ground.minimum_denominator([0.0; 3])? < options.solver.min_denominator
        {
            return Err(GxtbError::InvalidInput(format!(
                "the {} shielding adjoint gap is below the requested response minimum",
                channel.ground.channel.label(),
            )));
        }
        let channel_points = channel
            .ground
            .kpoints()
            .iter()
            .map(|&fractional| channel.point(fractional))
            .collect::<Result<Vec<_>>>()?;
        gradient.push(primitive_exchange_adjoint(
            channel,
            &channel_points,
            torus,
            nao,
        )?);
        points.push(channel_points);
    }
    let (adjoints, report) = solve_moment_adjoints(state, &gradient, options)?;
    let potential = &state.scc_potential;
    let home_shells = potential
        .shells
        .partition_point(|shell| shell.ao_offset < nao);
    let shells =
        crate::formula::coulomb::coulomb_basis_from_shells(&potential.shells[..home_shells])?;
    let atoms = &potential.molecule.atoms()[..potential.molecule.len() / torus.cells()];
    let mut sigma_ppm = Vec::with_capacity(atoms.len());
    for atom in atoms {
        let operators = periodic_nuclear_dipole_operators(
            &reference.lattice,
            &shells,
            atom.position,
            options.real_cutoff,
            options.reciprocal_cutoff,
        )?;
        let bare = fold_source_on_torus(torus, nao, &operators)?;
        let mut tensor = [[0.0; 3]; 3];
        for ((channel, points), adjoint) in reference.channels.iter().zip(&points).zip(&adjoints) {
            if channel.occupied == 0 {
                continue;
            }
            let weight = channel.ground.kpoint_weight() * channel.ground.f_max();
            for point in points {
                let folded = fold_nuclear_dipole_bloch(&operators, point.k)?;
                for axis in 0..3 {
                    let angular = angular_variation(&operators, nao, axis, point.k);
                    let derivative = point_variation(
                        channel,
                        point,
                        &folded.perturbation[axis],
                        &folded.momentum_derivative[axis],
                        &angular,
                    )?;
                    for (row, value) in tensor.iter_mut().zip(derivative) {
                        row[axis] += weight * value;
                    }
                }
            }
            for (row, response) in tensor.iter_mut().zip(adjoint) {
                for (component, source) in row.iter_mut().zip(&bare) {
                    // The real matrix contraction is the Frobenius
                    // pairing of the two imaginary coefficients.
                    *component += response.trace_product(source)?;
                }
            }
        }
        for value in tensor.iter_mut().flatten() {
            *value *= -1e6;
        }
        sigma_ppm.push(tensor);
    }
    let provenance = report.provenance();
    let mut warnings = vec![
        "Projected valence orbital shielding with a zero-average periodic nuclear-moment source and SCF-grid Fock interpolation.".into(),
    ];
    warnings.extend(report.warnings);
    Ok(ProjectedDirectNmr {
        sigma_ppm,
        cell_volume: reference.lattice.volume(),
        converged: report.converged,
        residual: report.max_residual,
        iterations: report.iterations,
        warnings,
        provenance,
    })
}
