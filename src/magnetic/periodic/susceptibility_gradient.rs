// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Nuclear derivative of the magnetizability of a crystal.
//!
//! The energy of the parent module's expansion is stationary in the density
//! under `P⋆S⋆P = fP`, so its derivative needs the densities through order
//! two and no response to the nuclei. With the multiplier
//!
//! ```text
//!   Λ = (S⋆P⋆F + F⋆P⋆S)/f − F,      W = P⋆Λ⋆P/f,
//! ```
//!
//! the order-two derivative collects
//!
//! - the frozen-density Fock derivative at zero field against `P₂`;
//! - `−Tr W ∂S`;
//! - the integral derivatives of the exchange and projector chains that `P₀`
//!   and `P₁` close through the triangle phases, and of the magnetic kinetic
//!   energy;
//! - the bond vectors in the phases of every chain, including `Λ⋆P⋆S⋆P`.
//!
//! A nucleus moves together with its lattice images. The derivative is that
//! of the value per primitive cell.
//!
//! The cyclic order of the star products is used throughout. On a torus it
//! holds up to matrix elements at the boundary, so the result and a
//! difference quotient of the magnetizability agree as the mesh grows.

use rayon::prelude::*;

use super::fourth::Expansion;
use super::star::{BondAdjoint, Series, bond_adjoint, star, transverse_frame};
use super::uniform_field::{
    Direction, Orbitals, Reference, cell_reference, per_cell_note, torus_of,
};
use crate::calculator::GxtbCalculator;
use crate::error::{GxtbError, Result};
use crate::hessian::cpscf::KernelSectors;
use crate::hessian::fock_geometry::{
    analytic_fock_geometry_derivatives_for, analytic_spin_fock_geometry_derivatives,
};
use crate::integrals::{GeneratedScfOptions, GeneratedScfState};
use crate::magnetic::MagneticModel;
use crate::magnetic::field::acp_projector_row_owners;
use crate::magnetic::gradient::{ao_atom_map, exchange_integral_gradient, tmag_image_gradient};
use crate::magnetic::magnetizability_gradient::{MagnetizabilityGradient, tensor_derivative};
use crate::magnetic::scf_complex::{
    ExchangeInputs, ExchangeKernelAdjoints, exchange_inputs, exchange_pass,
};
use crate::matrix::Matrix;
use crate::molecule::norm;
use crate::response::ResponseSolverConfig;
use crate::response::solver::ResponseSystem;

type Gradient = Vec<[f64; 3]>;

fn accumulate(total: &mut Gradient, part: &Gradient, scale: f64) {
    for (a, b) in total.iter_mut().zip(part) {
        for axis in 0..3 {
            a[axis] += scale * b[axis];
        }
    }
}

/// The atoms at the ends of the bonds of a two-centre matrix.
struct Ends<'a> {
    rows: &'a [usize],
    columns: &'a [usize],
}

/// Turn the derivatives with respect to bond components into forces.
fn spread(gradient: &mut Gradient, forces: &[Matrix; 2], ends: &Ends<'_>, frame: [[f64; 3]; 2]) {
    for (matrix, axis) in forces.iter().zip(frame) {
        for (i, &a) in ends.rows.iter().enumerate() {
            for (j, &b) in ends.columns.iter().enumerate() {
                for c in 0..3 {
                    let force = matrix[(i, j)] * axis[c];
                    gradient[a][c] += force;
                    gradient[b][c] -= force;
                }
            }
        }
    }
}

/// Everything that does not depend on the field direction.
struct Geometry<'a> {
    state: &'a GeneratedScfState,
    reference: &'a Reference<'a>,
    inputs: Option<&'a ExchangeInputs>,
    /// The frozen-density Fock derivatives of the first `home` atoms, by
    /// channel and coordinate.
    fock: Vec<Vec<Matrix>>,
    ao_atom: Vec<usize>,
    projector_atom: Vec<usize>,
    /// Atoms of the primitive cell.
    home: usize,
    cells: usize,
}

/// The integral derivative of the magnetic kinetic energy for every field
/// direction, per primitive cell of `home` atoms.
fn kinetic_derivatives(
    state: &GeneratedScfState,
    densities: &[Vec<Series>],
    normals: &[[f64; 3]],
    home: usize,
    cells: usize,
) -> Result<Vec<Gradient>> {
    let potential = &state.scc_potential;
    let n = potential.overlap.nrows();
    let translations = match potential.molecule.cell() {
        Some(cell) => {
            let centres: Vec<[f64; 3]> = potential.shells.iter().map(|s| s.center).collect();
            crate::periodic::lattice_translations_within(
                cell,
                crate::integrals::periodic_band_cutoff(&potential.shells),
                crate::periodic::neighbors::pair_margin_positions(cell, &centres),
            )?
            .iter()
            .map(|image| image.translation)
            .collect()
        }
        None => vec![[0.0; 3]],
    };
    let sum = |series: &[Series], order: usize| -> Result<Matrix> {
        let mut total = Matrix::zeros(n, n);
        for term in series
            .iter()
            .filter_map(|series| series.terms[order].as_ref())
        {
            total.add_assign(term)?;
        }
        Ok(total)
    };
    let base = sum(&densities[0], 0)?;
    let first = densities
        .iter()
        .map(|series| sum(series, 1))
        .collect::<Result<Vec<_>>>()?;
    let fields: Vec<([f64; 3], &Matrix)> = normals.iter().copied().zip(&first).collect();
    let home_shells = potential
        .shells
        .partition_point(|shell| shell.ao_offset < n / cells);
    let legs = tmag_image_gradient(
        potential,
        &state.scc_options,
        &state.coordination.basis_derivatives,
        &base,
        &fields,
        home_shells,
        &translations,
    )?;
    Ok(legs
        .iter()
        .map(|leg| {
            let mut out = vec![[0.0; 3]; home];
            for (atom, force) in leg.total.iter().enumerate() {
                for axis in 0..3 {
                    out[atom % home][axis] += force[axis];
                }
            }
            out
        })
        .collect())
}

/// The parts of the derivative that chains with phases contribute, in the
/// stored sign: the energy of order two is minus the stored term.
struct Chains {
    frame: [[f64; 3]; 2],
    gradient: Gradient,
    /// Dual of the overlap.
    overlap: Matrix,
}

impl Geometry<'_> {
    /// `[dE/dR]₂` per primitive cell of a field along the unit vector
    /// `normal`, without the integral derivative of the kinetic energy.
    fn derivative(
        &self,
        expansion: &mut Expansion<'_, '_>,
        direction: &Direction,
        densities: &[Series],
        shared: &Matrix,
        normal: [f64; 3],
    ) -> Result<Gradient> {
        let (channels, operators) = (&self.reference.channels, &self.reference.operators);
        let potential = &self.state.scc_potential;
        let electronic = &self.state.electronic_state;
        let missing = |what: &str| {
            GxtbError::InvalidInput(format!(
                "dchi/dR needs {what}; build the state with derivative buffers"
            ))
        };
        let overlap_derivatives = electronic
            .overlap_derivatives
            .as_ref()
            .ok_or_else(|| missing("the overlap derivatives"))?;
        let n = operators.overlap.nrows();
        let nat = potential.molecule.len();
        let w = &direction.weights;
        let metric = Series::constant(operators.overlap.clone());
        let ends = Ends {
            rows: &self.ao_atom,
            columns: &self.ao_atom,
        };
        let mut chains = Chains {
            frame: transverse_frame(normal),
            gradient: vec![[0.0; 3]; nat],
            overlap: Matrix::zeros(n, n),
        };
        let add_bonds = |chains: &mut Chains, bonds: &BondAdjoint| {
            spread(&mut chains.gradient, &bonds.left, &ends, chains.frame);
            spread(&mut chains.gradient, &bonds.right, &ends, chains.frame);
        };

        // The pair-local energy and the zero-field chains, linear in `P₂`.
        let seconds: Vec<Matrix> = densities
            .iter()
            .map(|series| {
                series.terms[2]
                    .clone()
                    .unwrap_or_else(|| Matrix::zeros(n, n))
            })
            .collect();
        let mut local = vec![[0.0; 3]; self.home];
        for (columns, second) in self.fock.iter().zip(&seconds) {
            for (coordinate, column) in columns.iter().enumerate() {
                local[coordinate / 3][coordinate % 3] += column.trace_product(second)?;
            }
        }

        let responses = expansion.kernel(&seconds, KernelSectors::All)?;
        let scale = -0.125 * operators.exchange_weight;
        let mut kernels = self
            .inputs
            .map(|inputs| ExchangeKernelAdjoints::zeros(&inputs.kernel));
        let mut early = Series::default();
        for ((channel, density), response) in channels.iter().zip(densities).zip(&responses) {
            let mut first = density.clone();
            first.terms[2] = None;
            early = early.add(&first, 1.0)?;

            // The Fock operator through order two and the multiplier.
            let mut fock = Series::constant(channel.fock.clone());
            for order in 1..=2 {
                fock.terms[order].clone_from(&direction.core.terms[order]);
            }
            if let Some(mut exchange) = operators.exchange_fock(&first, w, 2)? {
                for order in 1..=2 {
                    fock.accumulate(order, exchange.take(order, n), 1.0)?;
                }
            }
            fock.accumulate(2, shared.clone(), 1.0)?;
            fock.accumulate(2, response.clone(), 1.0)?;
            let filling = channel.filling;
            let ps = star(density, w, &metric, w, 2)?;
            let fps = star(&fock, w, &ps, w, 2)?;
            let multiplier = Series::default()
                .add(&fps, 1.0 / filling)?
                .add(&fps.adjoint(), 1.0 / filling)?
                .add(&fock, -1.0)?;
            let left =
                Series::default().add(&star(density, w, &multiplier, w, 2)?, -1.0 / filling)?;
            let weighted = star(&left, w, density, w, 2)?;
            if let Some(weighted) = &weighted.terms[2] {
                chains.overlap.add_assign(weighted)?;
            }
            add_bonds(
                &mut chains,
                &bond_adjoint(&left, w, density, w, &metric, w)?,
            );
            let outer = Series::default().add(&multiplier, -1.0 / filling)?;
            add_bonds(&mut chains, &bond_adjoint(&outer, w, &ps, w, density, w)?);

            // The exchange `scale (2 Tr K[P] ½S⋆P⋆S + Tr S⋆P K[S⋆P])`.
            let (Some(inputs), Some(kernels)) = (self.inputs, &mut kernels) else {
                continue;
            };
            let pass = |series: &Series, atoms: bool| Series {
                terms: std::array::from_fn(|order| {
                    series.terms[order]
                        .as_ref()
                        .map(|x| exchange_pass(x, atoms, &inputs.kernel, operators.ao_shell))
                }),
            };
            let sp = star(&metric, w, &first, w, 2)?;
            let half_sps = Series::default().add(&star(&sp, w, &metric, w, 2)?, 0.5)?;
            let outer = Series::default().add(&pass(&first, false), scale)?;
            let inner = Series::default()
                .add(&pass(&sp, true), 2.0 * scale)?
                .add(&star(&metric, w, &outer, w, 2)?, 1.0)?;
            for product in [star(&first, w, &inner, w, 2)?, star(&outer, w, &sp, w, 2)?] {
                if let Some(term) = &product.terms[2] {
                    chains.overlap.add_assign(term)?;
                }
            }
            add_bonds(
                &mut chains,
                &bond_adjoint(&inner, w, &metric, w, &first, w)?,
            );
            add_bonds(&mut chains, &bond_adjoint(&outer, w, &sp, w, &metric, w)?);
            for (a, x, factor, atoms) in [
                (&first, &half_sps, 2.0 * scale, false),
                (&sp, &sp, scale, true),
            ] {
                for order in 0..=2 {
                    if let (Some(a), Some(x)) = (&a.terms[2 - order], &x.terms[order]) {
                        kernels.add_pass(
                            &a.transpose(),
                            x,
                            factor,
                            atoms,
                            inputs,
                            operators.ao_shell,
                        );
                    }
                }
            }
        }
        chains.overlap.symmetrize();

        // The integral derivatives of the overlap and the exchange kernels.
        let mut total = chains.gradient;
        if let (Some(inputs), Some(kernels)) = (self.inputs, &kernels) {
            let response = crate::integrals::dynamic_ofx_lambda_response_potential(
                &kernels.lambda_total,
                &inputs.base_shell_lambda,
                &inputs.kq_shell,
            );
            let mut base = Matrix::zeros(n, n);
            for channel in channels {
                base.add_assign(&channel.density)?;
            }
            let shell_rep = crate::calculator::representative_ao_per_shell(
                &potential.ao_shell,
                potential.shells.len(),
            )?;
            let atom_rep = crate::calculator::representative_ao_per_atom(&inputs.kernel.ao_atom)?;
            let leg = exchange_integral_gradient(
                electronic,
                &potential.ao_shell,
                &shell_rep,
                &atom_rep,
                &chains.overlap,
                &kernels.gamma,
                &kernels.bocorr,
                &kernels.lambda_total,
                &response,
                &base,
                nat,
            )?;
            accumulate(&mut total, &leg, 1.0);
        } else {
            for (coordinate, derivative) in overlap_derivatives.iter().enumerate() {
                total[coordinate / 3][coordinate % 3] +=
                    chains.overlap.trace_product(derivative)?;
            }
        }

        // The projectors: `Tr P⋆A†⋆(WA)` with `P₀` and `P₁`.
        if let Some(projectors) = &operators.projectors {
            let derivatives = electronic
                .acp_projector_overlap_derivatives
                .as_ref()
                .ok_or_else(|| missing("the ACP projector derivatives"))?;
            let bonds = projectors.bonds.along(chains.frame[0], chains.frame[1], 2);
            let reversed = bonds.reversed();
            let mut weighted = projectors.overlap.clone();
            for i in 0..weighted.nrows() {
                for j in 0..weighted.ncols() {
                    weighted[(i, j)] *= projectors.weights[i];
                }
            }
            let adjoint = Series::constant(projectors.overlap.transpose());
            let weighted = Series::constant(weighted);
            let product = star(&early, w, &adjoint, &reversed, 2)?;
            if let Some(term) = &product.terms[2] {
                let mut dual = term.transpose();
                for i in 0..dual.nrows() {
                    for j in 0..dual.ncols() {
                        dual[(i, j)] *= 2.0 * projectors.weights[i];
                    }
                }
                let leg = crate::formula::acp_cartesian_gradient_from_derivatives(
                    &dual,
                    nat,
                    derivatives,
                )?;
                accumulate(&mut total, &leg, 1.0);
            }
            let forces = bond_adjoint(&early, w, &adjoint, &reversed, &weighted, &bonds)?;
            spread(
                &mut total,
                &forces.left,
                &Ends {
                    rows: &self.ao_atom,
                    columns: &self.projector_atom,
                },
                chains.frame,
            );
            spread(
                &mut total,
                &forces.right,
                &Ends {
                    rows: &self.projector_atom,
                    columns: &self.ao_atom,
                },
                chains.frame,
            );
        }

        // Average over the cells of the torus and restore the sign of order
        // two.
        let mut out = vec![[0.0; 3]; self.home];
        accumulate(&mut out, &local, -1.0);
        for (atom, force) in total.iter().enumerate() {
            for axis in 0..3 {
                out[atom % self.home][axis] -= force[axis] / self.cells as f64;
            }
        }
        Ok(out)
    }
}

/// `dχ/dR` per primitive cell of the periodic torus, or of a molecule.
pub(in crate::magnetic) fn cell_magnetizability_gradient(
    calculator: &GxtbCalculator,
    state: &GeneratedScfState,
    options: &GeneratedScfOptions,
    model: MagneticModel,
    config: &ResponseSolverConfig,
) -> Result<MagnetizabilityGradient> {
    let potential = &state.scc_potential;
    let molecule = &potential.molecule;
    let nat = molecule.len();
    let cells = match molecule.cell() {
        Some(_) => torus_of(state)?.1.cells(),
        None => 1,
    };
    let home = nat / cells;
    let orbitals = Orbitals::of(state)?;
    let reference = Reference::new(state, &orbitals, config)?;
    let system = match &orbitals {
        Orbitals::Restricted(propagator) => ResponseSystem::molecular_restricted(propagator)?,
        Orbitals::Unrestricted(system) => ResponseSystem::molecular_unrestricted(system)?,
    };
    let coordinates: Vec<usize> = (0..3 * home).collect();
    let fock = match reference.channels.as_slice() {
        [channel] => vec![analytic_fock_geometry_derivatives_for(
            calculator,
            molecule,
            options,
            state,
            &channel.density,
            &coordinates,
        )?],
        [alpha, beta] => {
            let (a, b) = coordinates
                .par_iter()
                .map(|&coordinate| {
                    analytic_spin_fock_geometry_derivatives(
                        calculator,
                        molecule,
                        options,
                        state,
                        &alpha.density,
                        &beta.density,
                        coordinate,
                    )
                })
                .collect::<Result<Vec<_>>>()?
                .into_iter()
                .unzip();
            vec![a, b]
        }
        _ => {
            return Err(GxtbError::InvalidInput(
                "dchi/dR supports one or two spin channels".into(),
            ));
        }
    };
    let projector_atom = match &potential.acp_projector_overlap {
        Some(overlap) => acp_projector_row_owners(potential, options, overlap.nrows())?
            .into_iter()
            .map(|(atom, _)| atom)
            .collect(),
        None => Vec::new(),
    };
    let inputs = exchange_inputs(potential, &state.shell_charges);
    let geometry = Geometry {
        state,
        reference: &reference,
        inputs: inputs.as_ref(),
        fock,
        ao_atom: ao_atom_map(potential),
        projector_atom,
        home,
        cells,
    };

    let vectors = [
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [1.0, 1.0, 0.0],
        [1.0, 0.0, 1.0],
        [0.0, 1.0, 1.0],
    ];
    let kinetic = model == MagneticModel::LondonPhasePlusTmag;
    let normals = vectors.map(|v| v.map(|x| x / norm(v)));
    let directions = reference.directions(state, &normals, 2, kinetic)?;
    let mut report = reference.first_order(&directions)?;
    let results = directions
        .par_iter()
        .zip(&normals)
        .enumerate()
        .map(|(index, (direction, &normal))| {
            let mut work = state.clone();
            let mut expansion = Expansion {
                state: &mut work,
                reference: &reference,
                inputs: inputs.as_ref(),
                system: &system,
                config,
            };
            let second = expansion.second_order(
                direction,
                &report,
                normal,
                &format!("dchi/dR second-order uniform field, direction {index}"),
            )?;
            let gradient = geometry.derivative(
                &mut expansion,
                direction,
                &second.densities,
                &second.shared,
                normal,
            )?;
            Ok((second, gradient))
        })
        .collect::<Result<Vec<_>>>()?;
    let mut coefficients = Vec::with_capacity(vectors.len());
    let mut densities = Vec::with_capacity(vectors.len());
    for (second, gradient) in results {
        report.converged &= second.converged;
        report.residual = report.residual.max(second.residual);
        report.iterations += second.iterations;
        report.warnings.extend(second.warnings);
        densities.push(second.densities);
        coefficients.push(gradient);
    }
    if kinetic {
        let legs = kinetic_derivatives(state, &densities, &normals, home, cells)?;
        for (total, leg) in coefficients.iter_mut().zip(&legs) {
            accumulate(total, leg, 1.0);
        }
    }
    for (gradient, vector) in coefficients.iter_mut().zip(vectors) {
        let square = norm(vector).powi(2);
        for value in gradient.iter_mut().flatten() {
            *value *= square;
        }
    }
    let (derivative, isotropic, translation_residual) = tensor_derivative(&coefficients);
    let mut warnings = vec![
        model.declaration().to_string(),
        per_cell_note("magnetizability derivative"),
    ];
    warnings.extend(report.warnings);
    Ok(MagnetizabilityGradient {
        derivative,
        isotropic,
        translation_residual,
        stationarity_residual: report.torus_defect,
        max_cg_residual: report.residual,
        solve_count: 3 + vectors.len(),
        model,
        reference: cell_reference(state, cells),
        converged: report.converged,
        warnings,
        route: "star-product expansion of the periodic uniform field; Hellmann-Feynman nuclear derivative",
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ParameterStore;
    use crate::magnetic::magnetizability_geometry_gradient_with_config;
    use crate::molecule::{Atom, Molecule};

    /// Bond vectors of a molecule are additive, so the expansion in triangle
    /// phases must reproduce the derivative that is assembled from globally
    /// phased matrices.
    #[test]
    fn a_molecule_reproduces_the_london_derivative() {
        let config = ResponseSolverConfig {
            tolerance: 1e-11,
            ..ResponseSolverConfig::default()
        };
        let calculator = GxtbCalculator::new(ParameterStore::from_path("data/parameters").unwrap());
        for (name, first, second, multiplicity) in [
            ("H2O", 8, [-0.29, 1.70, 0.34], 1),
            ("NH2", 7, [-0.19, 1.70, 0.34], 2),
        ] {
            let atoms = [
                (first, [0.18, -0.04, 0.12]),
                (1, [1.96, 0.17, 0.51]),
                (1, second),
            ]
            .map(|(atomic_number, position)| Atom {
                atomic_number,
                position,
            });
            let molecule =
                Molecule::with_charge_and_multiplicity(atoms.to_vec(), 0, multiplicity).unwrap();
            let mut options = GeneratedScfOptions {
                include_derivative_buffers: true,
                ..GeneratedScfOptions::default()
            };
            options.scf.energy_tolerance = 1e-13;
            options.scf.density_tolerance = 1e-11;
            options.scf.residual_tolerance = 1e-11;
            let state = calculator.generate_scf_state(&molecule, options).unwrap();
            for model in [
                MagneticModel::LondonPhasePlusTmag,
                MagneticModel::LondonPhaseInheritance,
            ] {
                let star = cell_magnetizability_gradient(
                    &calculator,
                    &state,
                    &state.scc_options,
                    model,
                    &config,
                )
                .unwrap();
                let london = magnetizability_geometry_gradient_with_config(
                    &calculator,
                    &state,
                    model,
                    &config,
                )
                .unwrap();
                let flat = |g: &MagnetizabilityGradient| -> Vec<f64> {
                    g.derivative.iter().flatten().flatten().copied().collect()
                };
                let size = flat(&london).iter().fold(0.0_f64, |m, x| m.max(x.abs()));
                let error = flat(&star)
                    .iter()
                    .zip(flat(&london))
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0, f64::max);
                println!(
                    "{name} {model:?}: {error:.3e} of {size:.6e}, translation {:.2e}",
                    star.translation_residual
                );
                assert!(star.converged && london.converged);
                assert!(error < 1e-8 * size);
            }
        }
    }
}
