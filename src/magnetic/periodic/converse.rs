// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Analytical projected converse nuclear shielding from
//! [Thonhauser et al.](https://doi.org/10.1063/1.3216028).

use crate::dfpt::orthogonal_interpolation::OrthogonalFock;
use crate::dfpt::phased::Torus;
use crate::error::{GxtbError, Result};
use crate::integrals::GeneratedScfState;
use crate::magnetic::giao::SPEED_OF_LIGHT_AU;
use crate::matrix::Matrix;
use crate::molecule::dot;
use crate::periodic::complex::unit_phase;
use crate::response::perturbation::Provenance;
use faer::{Mat, c64};

use super::nuclear_dipole::{NuclearDipoleImage, solve_periodic_dipole_source};
use super::nuclear_dipole_bloch::fold_nuclear_dipole_bloch;
use super::orbital_reference::OrbitalReference;
use super::{
    ConverseNmr, ConverseNmrOptions, PeriodicMagneticBlochVariation,
    periodic_nuclear_dipole_operators, projected_orbital_moment_at_k,
};

pub(super) fn fold_source_on_torus(
    torus: Torus,
    nao: usize,
    images: &[NuclearDipoleImage],
) -> Result<[Matrix; 3]> {
    let cells = torus.cells();
    let factors = torus.factors();
    let mut blocks: [Vec<Matrix>; 3] =
        std::array::from_fn(|_| vec![Matrix::zeros(nao, nao); cells]);
    for image in images {
        let cell = torus.index(std::array::from_fn(|axis| {
            (i64::from(image.image[axis])).rem_euclid(factors[axis] as i64) as usize
        }));
        for (family, block) in blocks.iter_mut().zip(&image.pso) {
            family[cell].add_scaled_assign(block, -1.0 / SPEED_OF_LIGHT_AU)?;
        }
    }
    Ok(blocks.map(|family| {
        let mut matrix = Matrix::zeros(cells * nao, cells * nao);
        for left in 0..cells {
            for right in 0..cells {
                let block = &family[torus.sub(right, left)];
                for mu in 0..nao {
                    for nu in 0..nao {
                        matrix[(left * nao + mu, right * nao + nu)] = block[(mu, nu)];
                    }
                }
            }
        }
        matrix
    }))
}

fn density_exchange_home_rows(torus: Torus, nao: usize, operator: &Matrix) -> Result<Vec<Matrix>> {
    let mut blocks = vec![Matrix::zeros(nao, nao); torus.cells()];
    let mut defect = 0.0_f64;
    for left in 0..torus.cells() {
        for right in 0..torus.cells() {
            let difference = torus.sub(right, left);
            let block = &mut blocks[difference];
            for mu in 0..nao {
                for nu in 0..nao {
                    let value = operator[(left * nao + mu, right * nao + nu)];
                    if !value.is_finite() {
                        return Err(GxtbError::InvalidInput(
                            "the periodic dipole-induced exchange has non-finite elements".into(),
                        ));
                    }
                    if left == 0 {
                        block[(mu, nu)] = value;
                    } else {
                        defect = defect.max((value - block[(mu, nu)]).abs());
                    }
                }
            }
        }
    }
    if defect > 1e-8 * operator.max_abs().max(1.0) {
        return Err(GxtbError::InvalidInput(format!(
            "the induced Fock of the periodic nuclear dipole violates the primitive Bloch symmetry by {defect:.6e} Hartree"
        )));
    }
    let roundoff_limit = 64.0 * f64::EPSILON * operator.nrows() as f64 * operator.max_abs();
    for cell in 0..torus.cells() {
        let partner = torus.negate(cell);
        for mu in 0..nao {
            for nu in 0..nao {
                if (cell, mu, nu) > (partner, nu, mu) {
                    continue;
                }
                let value = blocks[cell][(mu, nu)];
                let opposite = blocks[partner][(nu, mu)];
                let discrepancy = (value + opposite).abs();
                if discrepancy > roundoff_limit {
                    return Err(GxtbError::InvalidInput(format!(
                        "the nuclear exchange Fock violates antisymmetry in opposite images by {discrepancy:.6e} Hartree"
                    )));
                }
                // Use the same independent entry for both sides of each
                // antisymmetric image pair. The bound above counts the
                // floating-point accumulation over the full AO space.
                let paired = 0.5 * (value - opposite);
                blocks[cell][(mu, nu)] = paired;
                blocks[partner][(nu, mu)] = -paired;
            }
        }
    }
    Ok(blocks)
}

pub(super) fn angular_variation(
    images: &[NuclearDipoleImage],
    nao: usize,
    dipole_axis: usize,
    k: [f64; 3],
) -> [Mat<c64>; 3] {
    let mut out = std::array::from_fn(|_| Mat::zeros(nao, nao));
    for image in images {
        let phase = unit_phase(dot(k, image.translation)) / SPEED_OF_LIGHT_AU;
        for (uniform_axis, matrix) in out.iter_mut().enumerate() {
            for mu in 0..nao {
                for nu in 0..nao {
                    matrix[(mu, nu)] +=
                        phase * image.dso_midpoint[uniform_axis][dipole_axis][(mu, nu)];
                }
            }
        }
    }
    out
}

pub(super) fn projected_converse_shielding(
    state: &GeneratedScfState,
    options: &ConverseNmrOptions,
) -> Result<ConverseNmr> {
    options.solver.validate()?;
    let reference = OrbitalReference::new(state)?;
    if reference.lattice.periodicity().axes() != [true; 3] {
        return Err(GxtbError::InvalidInput(
            "periodic converse NMR needs a three-dimensional bulk lattice".into(),
        ));
    }
    for channel in &reference.channels {
        if channel.occupied != 0 {
            let gap = channel.ground.minimum_denominator([0.0; 3])?;
            if gap < options.solver.min_denominator {
                return Err(GxtbError::InvalidInput(format!(
                    "the {} periodic nuclear response gap {gap:.6e} Hartree is below the requested response minimum {:.6e} Hartree",
                    channel.ground.channel.label(),
                    options.solver.min_denominator
                )));
            }
        }
    }
    let torus = Torus::new(reference.replication)?;
    let nao = state.ao_count / torus.cells();
    let potential = &state.scc_potential;
    let home_shells = potential
        .shells
        .partition_point(|shell| shell.ao_offset < nao);
    let shells =
        crate::formula::coulomb::coulomb_basis_from_shells(&potential.shells[..home_shells])?;
    let atoms = &potential.molecule.atoms()[..potential.molecule.len() / torus.cells()];
    let mut warnings = vec![format!(
        "Projected orbital response using the SCF-grid Fock interpolation. The zero-average periodic nuclear-source field uses real/reciprocal cutoffs {:.6} bohr / {:.6} bohr⁻¹.",
        options.real_cutoff, options.reciprocal_cutoff
    )];
    let mut sigma_ppm = Vec::with_capacity(atoms.len());
    let mut converged = true;
    let mut residual = 0.0_f64;
    let mut iterations = 0;
    for (site, atom) in atoms.iter().enumerate() {
        let operators = periodic_nuclear_dipole_operators(
            &reference.lattice,
            &shells,
            atom.position,
            options.real_cutoff,
            options.reciprocal_cutoff,
        )?;
        let source = fold_source_on_torus(torus, nao, &operators)?;
        let solution = solve_periodic_dipole_source(state, site, source, &options.solver)?;
        if solution.induced_fock.len() != reference.channels.len() {
            return Err(GxtbError::InvalidInput(
                "the Bloch reference and the nuclear dipole response disagree on spin channels"
                    .into(),
            ));
        }
        warnings.extend(solution.warnings);
        converged &= solution.converged;
        residual = residual.max(solution.residual);
        iterations += solution.iterations;
        let mut tensor = [[0.0; 3]; 3];
        for (channel, induced) in reference.channels.iter().zip(&solution.induced_fock) {
            if channel.occupied == 0 {
                continue;
            }
            let induced_models = induced.each_ref().map(|operator| {
                if operator.max_abs() == 0.0 {
                    return Ok(None);
                }
                let blocks = density_exchange_home_rows(torus, nao, operator)?;
                OrthogonalFock::imaginary_variation(&channel.ground, &channel.centres, &blocks)
                    .map(Some)
            });
            let [x, y, z] = induced_models;
            let induced_models = [x?, y?, z?];
            let weight = -1e6 * channel.ground.kpoint_weight() * channel.ground.f_max();
            for &fractional in channel.ground.kpoints() {
                let point = channel.point(fractional)?;
                let pencil = point.pencil();
                let bare = fold_nuclear_dipole_bloch(&operators, point.k)?;
                for (axis, model) in induced_models.iter().enumerate() {
                    let fold_exchange = |axes| {
                        if let Some(model) = model {
                            model.ao_fock(
                                &channel.images.overlap,
                                &channel.images.translations,
                                point.k,
                                axes,
                            )
                        } else {
                            Ok(Mat::zeros(nao, nao))
                        }
                    };
                    let fock = &bare.perturbation[axis] + fold_exchange(&[])?;
                    let [x, y, z] = &bare.momentum_derivative[axis];
                    let fock_momentum = [
                        x + fold_exchange(&[0])?,
                        y + fold_exchange(&[1])?,
                        z + fold_exchange(&[2])?,
                    ];
                    let delta_angular = angular_variation(&operators, nao, axis, point.k);
                    let result = projected_orbital_moment_at_k(
                        &pencil,
                        channel.occupied,
                        channel.chemical_potential,
                        Some(&PeriodicMagneticBlochVariation {
                            fock: &fock,
                            fock_momentum: &fock_momentum,
                            angular_momentum: &delta_angular,
                            chemical_potential: 0.0,
                        }),
                    )?;
                    let derivative = result.derivative.ok_or_else(|| {
                        GxtbError::InvalidInput(
                            "the mixed orbital response returned no derivative".into(),
                        )
                    })?;
                    for (row, value) in tensor.iter_mut().zip(derivative) {
                        row[axis] += weight * value;
                    }
                }
            }
        }
        sigma_ppm.push(tensor);
    }
    Ok(ConverseNmr {
        sigma_ppm,
        cell_volume: reference.lattice.volume(),
        converged,
        residual,
        iterations,
        warnings,
        provenance: if converged {
            Provenance::Analytic
        } else {
            Provenance::Unconverged {
                residual,
                iterations,
            }
        },
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::calculator::GxtbCalculator;
    use crate::dfpt::metric_transport::roots;
    use crate::integrals::{GeneratedSccPotential, GeneratedScfOptions};
    use crate::magnetic::scf_complex::{
        ComplexFockBuilder, ComplexMatrix, ComplexScfOptions, complex_unified_exchange,
        exchange_inputs, exchange_lambda_response_potential, run_complex_scf,
    };
    use crate::molecule::{Atom, Molecule};
    use crate::parameters::ParameterStore;
    use crate::periodic::Lattice;
    use crate::periodic::complex::generalized_hermitian_eigen;

    struct DipoleFock<'a> {
        core: ComplexMatrix,
        potential: &'a mut GeneratedSccPotential,
        metric: &'a ComplexMatrix,
    }

    impl ComplexFockBuilder for DipoleFock<'_> {
        fn energy_and_fock(&mut self, density: &ComplexMatrix) -> Result<(f64, ComplexMatrix)> {
            let (mut energy, image) = self.potential.nonlinear_energy_and_fock(&density.re)?;
            let mut fock = self.core.clone();
            fock.re.add_assign(&image)?;
            energy += self.core.trace_product_real(density)?;
            let charges = self
                .potential
                .charge_shell_charges_for_density(&density.re)?;
            if let Some(inputs) = exchange_inputs(self.potential, &charges) {
                let imaginary_density = ComplexMatrix {
                    re: Matrix::zeros(density.nrows(), density.ncols()),
                    im: density.im.clone(),
                };
                let exchange = complex_unified_exchange(
                    &imaginary_density,
                    self.metric,
                    &inputs.kernel.g_shell,
                    &inputs.kernel.k_atom,
                    &inputs.kernel.shell_lambda,
                    &inputs.kernel.ri,
                    &self.potential.ao_shell,
                    &inputs.kernel.ao_atom,
                )?;
                energy += exchange.energy;
                fock.add_assign(&exchange.fock)?;
                let lambda = exchange_lambda_response_potential(&inputs, &exchange);
                crate::scf::add_shell_potential_to_ao(
                    &mut fock.re,
                    &self.metric.re,
                    &self.potential.ao_shell,
                    &lambda,
                )?;
            }
            Ok((energy, fock))
        }
    }

    // Rebuild the bare perturbation independently from its native image list.
    // The finite momentum stencil below never uses the analytic k derivative.
    fn bare_source(
        images: &[NuclearDipoleImage],
        nao: usize,
        k: [f64; 3],
        moment: usize,
    ) -> Mat<c64> {
        Mat::from_fn(nao, nao, |row, col| {
            images
                .iter()
                .map(|image| {
                    let (sin, cos) = dot(k, image.translation).sin_cos();
                    c64::new(sin, -cos) * image.pso[moment][(row, col)] / SPEED_OF_LIGHT_AU
                })
                .sum()
        })
    }

    #[test]
    fn lithium_hydride_converse_shielding_matches_fully_reconverged_dipole_fields() -> Result<()> {
        let molecule = Molecule::new(
            vec![
                Atom {
                    atomic_number: 3,
                    position: [0.0; 3],
                },
                Atom {
                    atomic_number: 1,
                    position: [1.9, 0.35, -0.24],
                },
            ],
            0,
        )?
        .with_cell(Lattice::new([
            [5.3, 0.0, 0.0],
            [0.21, 5.5, 0.0],
            [-0.15, 0.32, 5.9],
        ])?);
        let calculator = GxtbCalculator::new(ParameterStore::from_path("data/parameters")?);
        let mut scf_options = GeneratedScfOptions {
            include_derivative_buffers: false,
            include_d4: false,
            ..Default::default()
        };
        scf_options.scf.energy_tolerance = 2e-14;
        scf_options.scf.residual_tolerance = 2e-12;
        scf_options.scf.density_tolerance = 2e-12;
        let mut state = calculator.generate_scf_state(&molecule, scf_options)?;
        let controls = ConverseNmrOptions {
            real_cutoff: 7.0,
            reciprocal_cutoff: 28.0,
            solver: crate::response::ResponseSolverConfig {
                tolerance: 1e-12,
                ..Default::default()
            },
        };
        let report = super::super::converse_nmr_shieldings_with_options(&state, &controls)?;
        assert!(report.converged && report.provenance == Provenance::Analytic);
        assert_eq!(report.sigma_ppm.len(), 2);
        let reference = OrbitalReference::new(&state)?;
        let channel = &reference.channels[0];
        let gamma = channel.point([0.0; 3])?;
        let gamma = gamma.pencil();
        let (_, inverse_gamma) = roots(gamma.overlap)?;
        let metric = ComplexMatrix::from_real(state.overlap.clone());
        let initial =
            ComplexMatrix::from_real(state.electronic_state.density.as_ref().unwrap().clone());
        let n = state.ao_count;
        let electrons = state.electronic_state.electron_count.unwrap();
        let (_, response) = state.scc_potential.nonlinear_energy_and_fock(&initial.re)?;
        let core = state
            .electronic_state
            .fock
            .as_ref()
            .unwrap()
            .sub(&response)?;
        let shells =
            crate::formula::coulomb::coulomb_basis_from_shells(&state.scc_potential.shells)?;
        let mut discrepancies = [0.0_f64; 4];
        let mut richardson = 0.0_f64;
        let mut nonzero = 0.0_f64;
        let scf = ComplexScfOptions {
            energy_tolerance: 1e-14,
            residual_tolerance: 1e-12,
            ..Default::default()
        };
        for (site, atom) in molecule.atoms().iter().enumerate() {
            let operators = periodic_nuclear_dipole_operators(
                &reference.lattice,
                &shells,
                atom.position,
                controls.real_cutoff,
                controls.reciprocal_cutoff,
            )?;
            for moment in 0..3 {
                let bare_gamma = bare_source(&operators, n, [0.0; 3], moment);
                let mut finite_moment = |field: f64| -> Result<[f64; 3]> {
                    let mut core = ComplexMatrix::from_real(core.clone());
                    for r in 0..n {
                        for c in 0..n {
                            core.im[(r, c)] = bare_gamma[(r, c)].im * field;
                        }
                    }
                    let solution = run_complex_scf(
                        &mut DipoleFock {
                            core,
                            potential: &mut state.scc_potential,
                            metric: &metric,
                        },
                        &metric,
                        initial.clone(),
                        electrons,
                        &scf,
                    )?;
                    assert!(solution.converged && solution.hermiticity_defect < 1e-12);
                    let converged = solution.fock.to_faer();
                    let corrected =
                        Mat::from_fn(n, n, |r, c| converged[(r, c)] - bare_gamma[(r, c)] * field);
                    let orthogonal = &inverse_gamma * corrected * &inverse_gamma;
                    let eigen = generalized_hermitian_eigen(&converged, gamma.overlap)?;
                    let c = &eigen.vectors;
                    let occupied = channel.occupied;
                    let density_projector = |orbitals: &Mat<c64>| {
                        Mat::from_fn(n, n, |row, col| {
                            (0..occupied)
                                .map(|i| orbitals[(row, i)] * orbitals[(col, i)].conj())
                                .sum()
                        })
                    };
                    let mut velocity = Vec::with_capacity(3);
                    for axis in 0..3 {
                        let projector = |step| -> Result<Mat<c64>> {
                            let mut k = [0.0; 3];
                            k[axis] = step;
                            let overlap = crate::periodic::complex::bloch_matrix(
                                &channel.images.overlap,
                                &channel.images.translations,
                                k,
                            )?;
                            let (root, _) = roots(&overlap)?;
                            let bare = bare_source(&operators, n, k, moment);
                            let fock = &root * &orthogonal * root
                                + Mat::from_fn(n, n, |row, col| bare[(row, col)] * field);
                            Ok(density_projector(
                                &generalized_hermitian_eigen(&fock, &overlap)?.vectors,
                            ))
                        };
                        let h = 1e-4;
                        let plus = projector(h)?;
                        let minus = projector(-h)?;
                        let delta =
                            Mat::from_fn(n, n, |r, c| (plus[(r, c)] - minus[(r, c)]) / (2.0 * h));
                        let position = Mat::from_fn(n, n, |r, c| {
                            c64::new(0.0, 1.0) * gamma.position[axis][(r, c)]
                        });
                        velocity.push(
                            c.adjoint() * (gamma.overlap * delta * gamma.overlap - position) * c,
                        );
                    }
                    let density = solution.density.to_faer();
                    Ok(std::array::from_fn(|axis| {
                        let mut value = 0.0;
                        for row in 0..n {
                            for col in 0..n {
                                let mut angular = gamma.angular_momentum[axis][(col, row)];
                                let dso: f64 = operators
                                    .iter()
                                    .map(|image| image.dso_midpoint[axis][moment][(col, row)])
                                    .sum();
                                angular += c64::new(field * dso / SPEED_OF_LIGHT_AU, 0.0);
                                value -= 0.5 * (density[(row, col)] * angular).re;
                            }
                        }
                        let a = &velocity[(axis + 1) % 3];
                        let b = &velocity[(axis + 2) % 3];
                        let curvature = c.adjoint() * &gamma.basis_curvature.unwrap()[axis] * c;
                        for o in 0..occupied {
                            value += 4.0
                                * (eigen.values[o] - channel.chemical_potential)
                                * curvature[(o, o)].re;
                        }
                        for v in occupied..n {
                            for o in 0..occupied {
                                let energy = eigen.values[v] + eigen.values[o]
                                    - 2.0 * channel.chemical_potential;
                                value += 2.0 * (a[(v, o)].conj() * b[(v, o)]).im * energy;
                            }
                        }
                        -1e6 * value / SPEED_OF_LIGHT_AU
                    }))
                };
                let mut derivatives = [[0.0; 3]; 4];
                for (step, h) in [0.16, 0.08, 0.04, 0.02].into_iter().enumerate() {
                    let plus = finite_moment(h)?;
                    let minus = finite_moment(-h)?;
                    for axis in 0..3 {
                        let finite = (plus[axis] - minus[axis]) / (2.0 * h);
                        let analytic = report.sigma_ppm[site][axis][moment];
                        nonzero = nonzero.max(analytic.abs());
                        derivatives[step][axis] = finite;
                        discrepancies[step] = discrepancies[step].max((finite - analytic).abs());
                    }
                }
                for axis in 0..3 {
                    let refined = (4.0 * derivatives[3][axis] - derivatives[2][axis]) / 3.0;
                    richardson =
                        richardson.max((refined - report.sigma_ppm[site][axis][moment]).abs());
                }
            }
        }
        eprintln!(
            "LiH projected converse shielding, ppm: {:?}; max analytic {nonzero:e}; four finite-field errors {discrepancies:?}; Richardson error {richardson:e}",
            report.sigma_ppm
        );
        assert!(nonzero > 1e-2 && richardson < 2e-4);
        Ok(())
    }
}
