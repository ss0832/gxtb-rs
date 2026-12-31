// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Fourth-order orbital response of a crystal to a uniform magnetic field.
//!
//! The expansion of the parent module is carried to order four. The first-
//! and second-order densities determine the energy through order five, so
//! one more coupled solve per direction is needed: the real second-order
//! occupied–virtual equations of the full self-consistent kernel, with the
//! star-product terms of order two as the source. The densities of orders
//! three and four follow from one purification step
//! `D ← 3D⋆S⋆D − 2D⋆S⋆D⋆S⋆D`, whose error is of order six.
//!
//! The density is even in the field at every atom, so the charge functional
//! contributes its potential and its second derivative at zero field only.
//! The charge-dependent exchange coefficients are linear in the charges and
//! are expanded with them.

use rayon::prelude::*;

use super::star::{PlaneWeights, Series, star};
use super::uniform_field::{
    Direction, FirstOrder, Orbitals, Reference, UniformFieldOptions, cell_reference, per_cell_note,
    provenance, torus_of,
};
use crate::error::{GxtbError, Result};
use crate::hessian::cpscf::KernelSectors;
use crate::integrals::{GeneratedScfState, UnifiedExchangeKernelInputs};
use crate::magnetic::MagneticModel;
use crate::magnetic::hypermagnetizability::{
    Hypermagnetizability, MagneticFourthTensor, fourth_directional, kernel, tensor_from_directions,
};
use crate::magnetic::scf_complex::{ExchangeInputs, exchange_inputs, exchange_pass};
use crate::matrix::Matrix;
use crate::molecule::norm;
use crate::response::ResponseSolverConfig;
use crate::response::perturbation::Provenance;
use crate::response::solver::{self, Amplitude, Density, ResponseSystem};

const ORDER: usize = 4;

/// Pure orbital fourth magnetic response of an insulating crystal.
#[derive(Clone, Debug, PartialEq)]
pub struct PeriodicHypermagnetizability {
    /// `X_abcd = −∂⁴E/∂B_a∂B_b∂B_c∂B_d` per primitive cell, the convention
    /// of [`crate::magnetic::hypermagnetizability`].
    pub tensor: MagneticFourthTensor,
    /// `(1/5) Σ_ab X_aabb`.
    pub isotropic_average: f64,
    /// The susceptibility per primitive cell from the same energy expansion.
    pub chi: [[f64; 3]; 3],
    /// Largest relative difference between separate directions and the
    /// reconstructed tensor.
    pub reconstruction_residual: f64,
    /// Whether all first- and second-order solves converged.
    pub converged: bool,
    /// Largest relative residual of the solves.
    pub residual: f64,
    /// Number of response operator applications.
    pub iterations: usize,
    /// See [`super::PeriodicSusceptibility::torus_defect`].
    pub torus_defect: f64,
    /// Warnings, propagated verbatim.
    pub warnings: Vec<String>,
    /// Where the derivative came from.
    pub provenance: Provenance,
}

/// The factors of the exchange energy of one channel: `P`, `S⋆P`, `½S⋆P⋆S`.
struct Chains {
    density: Series,
    left: Series,
    both: Series,
}

impl Chains {
    fn new(overlap: &Matrix, density: &Series, w: &PlaneWeights, order: usize) -> Result<Self> {
        let metric = Series::constant(overlap.clone());
        let left = star(&metric, w, density, w, order)?;
        let both = Series::default().add(&star(&left, w, &metric, w, order)?, 0.5)?;
        Ok(Self {
            density: density.clone(),
            left,
            both,
        })
    }

    /// The stored term of `½ Tr P K[P]` of the given order. Every factor
    /// pair is a closed bond pair, so only the chains carry phases.
    fn energy(
        &self,
        inputs: &UnifiedExchangeKernelInputs,
        ao_shell: &[usize],
        order: usize,
    ) -> Result<f64> {
        let mut total = 0.0;
        for b in 0..=order {
            let mut pair = |a: &Series, c: &Series, atoms: bool| -> Result<()> {
                if let (Some(left), Some(right)) = (&a.terms[order - b], &c.terms[b]) {
                    let image = exchange_pass(right, atoms, inputs, ao_shell);
                    total += left.trace_product(&image.transpose())?;
                }
                Ok(())
            };
            pair(&self.density, &self.both, false)?;
            pair(&self.left, &self.left, true)?;
            pair(&self.both, &self.density, false)?;
        }
        Ok(-0.125 * total)
    }
}

/// The exchange inputs that a change of the shell charges adds.
pub(super) fn charge_derivative(
    inputs: &ExchangeInputs,
    dq: &[f64],
) -> UnifiedExchangeKernelInputs {
    let shells = dq.len();
    let mut out = inputs.kernel.clone();
    out.g_shell = Matrix::zeros(out.g_shell.nrows(), out.g_shell.ncols());
    out.k_atom = Matrix::zeros(out.k_atom.nrows(), out.k_atom.ncols());
    for a in 0..shells {
        for b in 0..shells {
            out.shell_lambda[(a, b)] = -0.5
                * inputs.base_shell_lambda[(a, b)]
                * (inputs.kq_shell[a] * dq[a] + inputs.kq_shell[b] * dq[b]);
        }
        out.ri[a] = out.shell_lambda[(a, a)] / (2.0 * (2.0 * inputs.shell_angular[a] + 1.0));
    }
    out
}

/// One expansion of the crystal along a unit vector.
pub(super) struct Expansion<'a, 'b> {
    pub(super) state: &'a mut GeneratedScfState,
    pub(super) reference: &'a Reference<'b>,
    pub(super) inputs: Option<&'a ExchangeInputs>,
    pub(super) system: &'a ResponseSystem<f64>,
    pub(super) config: &'a ResponseSolverConfig,
}

/// The stationary densities of one direction through second order.
pub(super) struct SecondOrder {
    /// By channel, terms zero to two.
    pub(super) densities: Vec<Series>,
    /// The second-order potential of the charge-dependent exchange
    /// coefficients that the first two density orders cause.
    pub(super) shared: Matrix,
    pub(super) converged: bool,
    pub(super) residual: f64,
    pub(super) iterations: usize,
    pub(super) warnings: Vec<String>,
}

/// Energies of orders two and four, and the report of the second-order solve.
struct Energies {
    second: f64,
    fourth: f64,
    converged: bool,
    residual: f64,
    iterations: usize,
    warnings: Vec<String>,
}

impl Expansion<'_, '_> {
    /// The potential `∂E_x/∂q` of the charge-dependent coefficients, as a
    /// Fock term, of the given order.
    fn coefficient_potential(&self, chains: &[Chains], order: usize) -> Result<Matrix> {
        let operators = &self.reference.operators;
        let n = operators.overlap.nrows();
        let mut fock = Matrix::zeros(n, n);
        let Some(inputs) = self.inputs else {
            return Ok(fock);
        };
        let shells = inputs.kq_shell.len();
        let potential = (0..shells)
            .into_par_iter()
            .map(|shell| {
                if inputs.kq_shell[shell] == 0.0 {
                    return Ok(0.0);
                }
                let mut dq = vec![0.0; shells];
                dq[shell] = 1.0;
                let derivative = charge_derivative(inputs, &dq);
                chains
                    .iter()
                    .map(|chain| chain.energy(&derivative, operators.ao_shell, order))
                    .sum::<Result<f64>>()
                    .map(|value| value * operators.exchange_weight)
            })
            .collect::<Result<Vec<_>>>()?;
        crate::scf::add_shell_potential_to_ao(
            &mut fock,
            operators.overlap,
            operators.ao_shell,
            &potential,
        )?;
        Ok(fock)
    }

    pub(super) fn kernel(
        &mut self,
        deltas: &[Matrix],
        sectors: KernelSectors,
    ) -> Result<Vec<Matrix>> {
        let base: Vec<Matrix> = self
            .reference
            .channels
            .iter()
            .map(|channel| channel.density.clone())
            .collect();
        let options = self.state.scc_options.clone();
        kernel(self.state, &options, &base, deltas, sectors)
    }

    /// The densities through order two of a field along `normal`.
    pub(super) fn second_order(
        &mut self,
        direction: &Direction,
        first: &FirstOrder,
        normal: [f64; 3],
        label: &str,
    ) -> Result<SecondOrder> {
        let reference = self.reference;
        let (channels, operators) = (&reference.channels, &reference.operators);
        let n = operators.overlap.nrows();
        let w = &direction.weights;
        let metric = Series::constant(operators.overlap.clone());

        // Orders zero and one, and the part of order two that the
        // idempotency condition fixes.
        let mut densities = Vec::with_capacity(channels.len());
        let mut fixed = Vec::with_capacity(channels.len());
        for (channel, axes) in channels.iter().zip(&first.density) {
            let mut linear = Matrix::zeros(n, n);
            for a in 0..3 {
                linear.add_scaled_assign(&axes[a], normal[a])?;
            }
            let mut series = Series::constant(channel.density.clone());
            series.terms[1] = Some(linear);
            let mut remainder = channel.square(operators.overlap, &series, w, 2)?.take(2, n);
            remainder.symmetrize();
            let (blocks, _) = channel.idempotent_blocks(operators.overlap, &remainder)?;
            fixed.push(channel.from_mo(&blocks)?);
            densities.push(series);
        }

        let chains = densities
            .iter()
            .map(|series| Chains::new(operators.overlap, series, w, 2))
            .collect::<Result<Vec<_>>>()?;
        let shared = self.coefficient_potential(&chains, 2)?;
        let responses = self.kernel(&fixed, KernelSectors::All)?;
        let mut sides = Vec::with_capacity(channels.len());
        for (((channel, series), fixed), response) in
            channels.iter().zip(&densities).zip(&fixed).zip(&responses)
        {
            let mut fock = Series::constant(channel.fock.clone());
            fock.terms[1].clone_from(&direction.core.terms[1]);
            fock.terms[2].clone_from(&direction.core.terms[2]);
            if let Some(mut exchange) = operators.exchange_fock(series, w, 2)? {
                fock.accumulate(1, exchange.take(1, n), 1.0)?;
                fock.accumulate(2, exchange.take(2, n), 1.0)?;
            }
            fock.accumulate(2, shared.clone(), 1.0)?;
            fock.accumulate(2, response.clone(), 1.0)?;
            let mut density = series.clone();
            density.terms[2] = Some(fixed.clone());
            let product = star(&star(&fock, w, &density, w, 2)?, w, &metric, w, 2)?.take(2, n);
            let commutator = product.sub(&product.transpose())?;
            let mo = channel.propagator.fock_to_mo(&commutator)?;
            let occupied = channel.occupied();
            let mut side = Matrix::zeros(mo.nrows(), mo.ncols());
            for a in 0..mo.nrows() {
                for i in 0..mo.ncols() {
                    if !occupied[a] && occupied[i] {
                        side[(a, i)] = -mo[(a, i)] / channel.filling;
                    }
                }
            }
            sides.push(side);
        }
        let (system, config) = (self.system, self.config);
        let mut apply = |density: &Density<f64>| -> Result<Density<f64>> {
            let deltas = if channels.len() == 1 {
                vec![density.single()?.clone()]
            } else {
                let (a, b) = density.pair()?;
                vec![a.clone(), b.clone()]
            };
            let mut images = self.kernel(&deltas, KernelSectors::All)?.into_iter();
            Ok(match (images.next(), images.next()) {
                (Some(a), Some(b)) => Density::unrestricted(a, b),
                (Some(a), None) => Density::restricted(a),
                _ => {
                    return Err(GxtbError::InvalidInput(
                        "the response kernel returned no channel".into(),
                    ));
                }
            })
        };
        let refs: Vec<&Matrix> = sides.iter().collect();
        let solution = solver::solve(
            system,
            &mut apply,
            &Amplitude::from_ov_matrices(system, &refs)?,
            label,
            config,
        )?;
        let blocks = solution.amplitudes.to_ov_matrices(system)?;

        for (((channel, series), fixed), ov) in
            channels.iter().zip(&mut densities).zip(fixed).zip(&blocks)
        {
            let occupied = channel.occupied();
            let mut mo = Matrix::zeros(ov.nrows(), ov.ncols());
            for a in 0..ov.nrows() {
                for i in 0..ov.ncols() {
                    if !occupied[a] && occupied[i] {
                        mo[(a, i)] = channel.filling * ov[(a, i)];
                        mo[(i, a)] = channel.filling * ov[(a, i)];
                    }
                }
            }
            let mut second = channel.from_mo(&mo)?;
            second.add_assign(&fixed)?;
            series.terms[2] = Some(second);
        }
        Ok(SecondOrder {
            densities,
            shared,
            converged: solution.converged,
            residual: solution.residual,
            iterations: solution.iterations,
            warnings: solution.warnings,
        })
    }

    fn energies(
        &mut self,
        direction: &Direction,
        first: &FirstOrder,
        normal: [f64; 3],
        label: &str,
    ) -> Result<Energies> {
        let solution = self.second_order(direction, first, normal, label)?;
        let reference = self.reference;
        let (channels, operators) = (&reference.channels, &reference.operators);
        let n = operators.overlap.nrows();
        let w = &direction.weights;
        let metric = Series::constant(operators.overlap.clone());
        let mut densities = solution.densities;

        // The densities of all orders and the exchange chains built on them.
        let mut seconds = Vec::with_capacity(channels.len());
        for (channel, series) in channels.iter().zip(&mut densities) {
            seconds.push(
                series.terms[2]
                    .clone()
                    .unwrap_or_else(|| Matrix::zeros(n, n)),
            );
            let square = channel.square(operators.overlap, series, w, ORDER)?;
            let cube = star(&star(&square, w, &metric, w, ORDER)?, w, series, w, ORDER)?;
            let mut purified = Series::default()
                .add(&square, 3.0)?
                .add(&cube, -2.0 / channel.filling)?;
            for order in 3..=ORDER {
                series.terms[order] = Some(purified.take(order, n));
            }
        }
        let chains = densities
            .iter()
            .map(|series| Chains::new(operators.overlap, series, w, ORDER))
            .collect::<Result<Vec<_>>>()?;

        // The charge functional: its potential on every order and its second
        // derivative on the second-order density.
        let images = self.kernel(&seconds, KernelSectors::PairLocalOnly)?;
        let mut quadratic = 0.0;
        for (second, image) in seconds.iter().zip(&images) {
            quadratic += 0.5 * second.trace_product(image)?;
        }
        let coefficient_fock = self.coefficient_potential(&chains, 0)?;
        let mut stored = [0.0, quadratic];
        for (channel, series) in channels.iter().zip(&densities) {
            let mut local = channel.fock.sub(&coefficient_fock)?;
            let zeroth = Series::constant(channel.density.clone());
            if let Some(mut exchange) = operators.exchange_fock(&zeroth, w, 0)? {
                local = local.sub(&exchange.take(0, n))?;
            }
            let mut core = direction.core.clone();
            core.terms[0] = Some(local);
            for (total, order) in stored.iter_mut().zip([2, 4]) {
                *total += series.trace_with(&core, order)?;
            }
        }
        if let Some(inputs) = self.inputs {
            let mut charges = Vec::with_capacity(2);
            for order in [2, 4] {
                let mut total = Matrix::zeros(n, n);
                for series in &densities {
                    if let Some(term) = &series.terms[order] {
                        total.add_assign(term)?;
                    }
                }
                charges.push(crate::scf::mulliken_shell_charges(
                    &vec![0.0; inputs.kq_shell.len()],
                    &total,
                    operators.overlap,
                    operators.ao_shell,
                )?);
            }
            let second = charge_derivative(inputs, &charges[0]);
            let fourth = charge_derivative(inputs, &charges[1]);
            for chain in &chains {
                let energy = |inputs: &UnifiedExchangeKernelInputs, order| {
                    chain
                        .energy(inputs, operators.ao_shell, order)
                        .map(|value| value * operators.exchange_weight)
                };
                stored[0] += energy(&inputs.kernel, 2)? + energy(&second, 0)?;
                stored[1] += energy(&inputs.kernel, 4)? + energy(&second, 2)? + energy(&fourth, 0)?;
            }
        }
        Ok(Energies {
            // `i² = −1` and `i⁴ = 1` restore the stored factors.
            second: -stored[0],
            fourth: stored[1],
            converged: solution.converged,
            residual: solution.residual,
            iterations: solution.iterations,
            warnings: solution.warnings,
        })
    }
}

/// The tensors of the whole torus or molecule.
pub(super) fn fourth_order(
    state: &GeneratedScfState,
    config: &ResponseSolverConfig,
    kinetic: bool,
) -> Result<PeriodicHypermagnetizability> {
    if crate::diagnostics::flag("DIAG_UHF_OFX_TOTAL") {
        return Err(GxtbError::InvalidInput(
            "the fourth magnetic response does not support the DIAG_UHF_OFX_TOTAL diagnostic \
             exchange functional"
                .into(),
        ));
    }
    let orbitals = Orbitals::of(state)?;
    let reference = Reference::new(state, &orbitals, config)?;
    let system = match &orbitals {
        Orbitals::Restricted(propagator) => ResponseSystem::molecular_restricted(propagator)?,
        Orbitals::Unrestricted(system) => ResponseSystem::molecular_unrestricted(system)?,
    };
    // Fifteen directions determine the symmetric tensor, two more test it.
    let mut vectors = vec![[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    for (a, b) in [(0, 1), (0, 2), (1, 2)] {
        for scale in [1.0, -1.0, 2.0] {
            let mut v = [0.0; 3];
            v[a] = 1.0;
            v[b] = scale;
            vectors.push(v);
        }
    }
    vectors.extend([
        [1.0, 1.0, 1.0],
        [1.0, 1.0, -1.0],
        [1.0, -1.0, 1.0],
        [0.5, -0.75, 1.25],
        [1.25, 0.25, -0.5],
    ]);
    let normals: Vec<[f64; 3]> = vectors.iter().map(|&v| v.map(|x| x / norm(v))).collect();
    let directions = reference.directions(state, &normals, ORDER, kinetic)?;
    let first = reference.first_order(&directions)?;
    let inputs = exchange_inputs(&state.scc_potential, &state.shell_charges);
    let results = directions
        .par_iter()
        .zip(&normals)
        .enumerate()
        .map(|(index, (direction, &normal))| {
            let mut work = state.clone();
            Expansion {
                state: &mut work,
                reference: &reference,
                inputs: inputs.as_ref(),
                system: &system,
                config,
            }
            .energies(
                direction,
                &first,
                normal,
                &format!("second-order uniform field, direction {index}"),
            )
        })
        .collect::<Result<Vec<_>>>()?;
    let mut fourth = Vec::with_capacity(vectors.len());
    let mut quadratic = Vec::with_capacity(vectors.len());
    let mut report = first;
    for (energies, &vector) in results.into_iter().zip(&vectors) {
        let square = norm(vector).powi(2);
        fourth.push(-24.0 * square * square * energies.fourth);
        quadratic.push(-2.0 * square * energies.second);
        report.converged &= energies.converged;
        report.residual = report.residual.max(energies.residual);
        report.iterations += energies.iterations;
        report.warnings.extend(energies.warnings);
    }
    let tensor = tensor_from_directions(&fourth[..15]);
    let size = fourth.iter().fold(1.0e-300_f64, |m, x| m.max(x.abs()));
    let reconstruction_residual = (15..vectors.len())
        .map(|index| (fourth_directional(&tensor, vectors[index]) - fourth[index]).abs() / size)
        .fold(0.0, f64::max);
    let mut chi = [[0.0; 3]; 3];
    for a in 0..3 {
        chi[a][a] = quadratic[a];
    }
    for (slot, (a, b)) in [(0, 1), (0, 2), (1, 2)].into_iter().enumerate() {
        let value = 0.5 * (quadratic[3 + 3 * slot] - quadratic[a] - quadratic[b]);
        chi[a][b] = value;
        chi[b][a] = value;
    }
    let mut isotropic_average = 0.0;
    for a in 0..3 {
        for b in 0..3 {
            isotropic_average += tensor[a][a][b][b] / 5.0;
        }
    }
    Ok(PeriodicHypermagnetizability {
        tensor,
        isotropic_average,
        chi,
        reconstruction_residual,
        converged: report.converged,
        residual: report.residual,
        iterations: report.iterations,
        torus_defect: report.torus_defect,
        provenance: provenance(&report),
        warnings: report.warnings,
    })
}

/// The molecular hypermagnetizability report for a periodic state.
pub(in crate::magnetic) fn cell_hypermagnetizability(
    state: &GeneratedScfState,
    model: MagneticModel,
    solver: &ResponseSolverConfig,
) -> Result<Hypermagnetizability> {
    let (_, torus) = torus_of(state)?;
    let mut result = fourth_order(state, solver, model == MagneticModel::LondonPhasePlusTmag)?;
    result.scale(1.0 / torus.cells() as f64);
    let mut warnings = vec![
        model.declaration().into(),
        per_cell_note("hypermagnetizability"),
    ];
    warnings.extend(result.warnings);
    Ok(Hypermagnetizability {
        max_abs: result
            .tensor
            .iter()
            .flatten()
            .flatten()
            .flatten()
            .fold(0.0, |m: f64, x| m.max(x.abs())),
        tensor: result.tensor,
        isotropic_average: result.isotropic_average,
        magnetizability: result.chi,
        reconstruction_residual: result.reconstruction_residual,
        max_cg_residual: result.residual,
        solve_count: 3 + 17,
        model,
        reference: cell_reference(state, torus.cells()),
        converged: result.converged,
        warnings,
        route: "star-product expansion of the periodic uniform field; stationary second-order CPSCF",
    })
}

impl PeriodicHypermagnetizability {
    fn scale(&mut self, factor: f64) {
        for value in self.tensor.iter_mut().flatten().flatten().flatten() {
            *value *= factor;
        }
        for value in self.chi.iter_mut().flatten() {
            *value *= factor;
        }
        self.isotropic_average *= factor;
    }
}

/// Pure orbital fourth magnetic response of a periodic insulator per
/// primitive cell, in the model of [`super::periodic_susceptibility`].
///
/// # Errors
/// As [`super::periodic_susceptibility_with_options`].
pub fn periodic_hypermagnetizability(
    state: &GeneratedScfState,
    options: &UniformFieldOptions,
) -> Result<PeriodicHypermagnetizability> {
    let (_, torus) = torus_of(state)?;
    let mut result = fourth_order(state, &options.solver, true)?;
    result.scale(1.0 / torus.cells() as f64);
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::integrals::GeneratedScfOptions;
    use crate::magnetic::hypermagnetizability::hypermagnetizability_with_config;
    use crate::molecule::{Atom, Molecule};
    use crate::{GxtbCalculator, ParameterStore};

    /// Bond vectors of a molecule are additive, so the star-product expansion
    /// must reproduce the molecular fourth response, which is assembled from
    /// globally phased matrices and an orbital parametrization.
    #[test]
    fn a_molecule_reproduces_the_london_hypermagnetizability() {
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
            let mut options = GeneratedScfOptions::default();
            options.scf.energy_tolerance = 1e-13;
            options.scf.density_tolerance = 1e-11;
            options.scf.residual_tolerance = 1e-11;
            let mut state = calculator.generate_scf_state(&molecule, options).unwrap();
            for (kinetic, model) in [
                (true, MagneticModel::LondonPhasePlusTmag),
                (false, MagneticModel::LondonPhaseInheritance),
            ] {
                let star = fourth_order(&state, &config, kinetic).unwrap();
                let scc = state.scc_options.clone();
                let london =
                    hypermagnetizability_with_config(&mut state, &scc, model, &config).unwrap();
                let flat = |t: &MagneticFourthTensor| -> Vec<f64> {
                    t.iter().flatten().flatten().flatten().copied().collect()
                };
                let error = flat(&star.tensor)
                    .iter()
                    .zip(flat(&london.tensor))
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0, f64::max);
                let chi = star
                    .chi
                    .iter()
                    .flatten()
                    .zip(london.magnetizability.iter().flatten())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0, f64::max);
                println!(
                    "{name}, kinetic {kinetic}: fourth {error:.3e} of {:.6e}, second {chi:.3e}, \
                     reconstruction {:.2e}",
                    london.max_abs, star.reconstruction_residual
                );
                assert!(star.converged && london.converged);
                assert!(error < 1e-7 * london.max_abs && chi < 1e-12);
                assert!(star.reconstruction_residual < 1e-7);
            }
        }
    }
}
