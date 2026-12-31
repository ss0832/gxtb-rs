// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Analytic nuclear derivatives of the diffuse polarizability and of the
//! excitation energies with diffuse functions.
//!
//! With `E^{kl}[z_k, z_l] = z_kᵀ G z_l − d_k·z_l − d_l·z_k`, which equals
//! `−α_kl` at the solutions and is stationary in both amplitudes, only the
//! explicit geometry dependence and the relaxation of the ground state remain.
//! One response equation of the g-xTB ground state for each pair of field
//! directions, or for each excited state, replaces its `3N` orbital
//! derivatives, so the work after the integral derivatives does not grow with
//! the number of coordinates.

use super::integrals::{CoefficientSlopes, OPERATORS, PAIRS, Shell, Weights, accumulate};
use super::space::{Amplitude, Moments, Solutions, Space, gaussian_coulomb};
use super::{DiffuseOptions, DiffusePolarizability, checked_state, derivative_applies, invalid};
use crate::calculator::ElectronicState;
use crate::hessian::cpscf::PreparedCpscfKernel;
use crate::hessian::fock_geometry::analytic_fock_geometry_derivatives_for;
use crate::integrals::{
    GeneratedScfOptions, GeneratedScfState, response_scalar_dcn_for_atom,
    response_scalar_dq_for_atom,
};
use crate::matrix::Matrix;
use crate::response::assembly_2np1::SolveStatus;
use crate::response::kernel::{AntisymmetricExchange, apply_triplet_kernel};
use crate::response::kernel_geometry::{
    coupling_geometry_bilinear, spin_coupling_geometry_gradient,
};
use crate::response::perturbation::Provenance;
use crate::response::third_derivative::{SpinDensities, restricted_g_bilinear, triplet_g_bilinear};
use crate::response::{TdMethod, TdSpin};
use crate::spin::generalized_ks::exchange::{
    quadratic_form_density_derivative, quadratic_form_gradient,
};
use crate::{GxtbCalculator, Molecule, Result};

/// The symmetric pairs of field directions, in the order of the sweeps.
const FIELD_PAIRS: [(usize, usize); PAIRS] = [(0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2)];

/// Nuclear derivative of the diffuse polarizability.
#[derive(Clone, Debug)]
pub struct DiffuseRaman {
    /// `dα/dR` in bohr² for the `3N` Cartesian coordinates.
    pub dalpha_dr: Vec<[[f64; 3]; 3]>,
    /// The polarizability at this geometry.
    pub polarizability: DiffusePolarizability,
    /// Largest relative residual over every solve.
    pub max_residual: f64,
    /// Every solve reached the requested tolerance.
    pub converged: bool,
}

impl DiffuseRaman {
    /// How the derivative was obtained.
    pub fn provenance(&self) -> Provenance {
        SolveStatus {
            converged: self.converged,
            max_residual: self.max_residual,
            iterations: self.polarizability.iterations,
        }
        .provenance()
    }
}

/// `dα/dR` of `molecule` with diffuse functions, from one ground state, three
/// field responses and six response equations of the ground state.
///
/// # Errors
/// As [`super::diffuse_polarizability`].
pub fn diffuse_raman(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    scf_options: &GeneratedScfOptions,
    options: &DiffuseOptions,
) -> Result<DiffuseRaman> {
    derivative_applies(molecule, scf_options, &options.parameters)?;
    let mut scf = scf_options.clone();
    scf.include_derivative_buffers = true;
    let mut state = calculator.generate_scf_state(molecule, scf)?;
    diffuse_raman_from_state(calculator, &mut state, options)
}

/// First-order objects of one field direction or one part of an excitation.
struct Leg {
    /// The field direction that the fields below include.
    axis: Option<usize>,
    /// Factor of the interaction of the induced density.
    interaction: f64,
    amplitude: Amplitude,
    psi: Matrix,
    y: Matrix,
    density: Matrix,
    /// `C_o Yᵀ`.
    transition: Matrix,
    parent_moments: Vec<Moments>,
    added_moments: Vec<Moments>,
    at_parent: Vec<Moments>,
    at_added: Vec<Moments>,
    /// Response Fock matrix minus the field, in the parent functions.
    fock: Matrix,
    /// The same between the parent and the added functions.
    mixed: Matrix,
    /// `S Ψ`.
    metric_psi: Matrix,
    /// `C_oᵀ (fock C_o + κ T_{p⊥} Y)`, with the exchange of `odd`.
    occupied_block: Matrix,
    odd: Option<Odd>,
}

/// The exchange of the antisymmetric density `A = 2 (Ψ C_oᵀ − C_o Ψᵀ)`, which
/// adds `−⅛ factor ⟨A, L(A)⟩` to the function of its leg.
struct Odd {
    factor: f64,
    density: Matrix,
    /// The exchange matrix of `A`, antisymmetric, times the factor.
    fock: Matrix,
}

impl Odd {
    fn weight(&self) -> f64 {
        -0.125 * self.factor
    }
}

/// Second-order objects of one differentiated function.
struct Pair {
    /// Place of the function in the sweeps.
    slot: usize,
    /// Density that the derivative of the ground-state Fock matrix meets.
    density: Matrix,
    /// Weight of the derivative of the parent overlap matrix.
    overlap_weight: Matrix,
    /// The same of `S⊥`, from a normalization of the amplitudes.
    added_weight: Option<Matrix>,
}

/// A differentiated function `Σ E^{kl} − factor (⟨a|b⟩ − 1)` over the listed
/// pairs of legs.
struct Function {
    pairs: Vec<(usize, usize)>,
    /// `factor`, `a` and `b`.
    norm: Option<(f64, usize, usize)>,
}

/// The response kernel of the ground state between the parent functions, for
/// induced densities of one spin.
struct Kernel<'a> {
    prepared: &'a PreparedCpscfKernel<'a>,
    electronic: &'a ElectronicState,
    spin: TdSpin,
    /// The exchange of antisymmetric densities, where a leg asks for it.
    exchange: Option<AntisymmetricExchange>,
}

impl Kernel<'_> {
    /// Response of the ground state itself.
    fn ground(&self, density: &Matrix) -> Result<Matrix> {
        self.prepared.apply(density)
    }

    fn apply(&self, density: &Matrix) -> Result<Matrix> {
        match self.spin {
            TdSpin::Singlet => self.prepared.apply(density),
            TdSpin::Triplet => {
                Ok(
                    apply_triplet_kernel(self.electronic, self.prepared.potential(), density)?
                        .scaled(0.5),
                )
            }
        }
    }

    /// Derivative of `tr(P1_a 𝒦[P1_b])` with respect to the ground-state
    /// density.
    fn density_derivative(
        &self,
        scf: &GeneratedScfOptions,
        a: &Matrix,
        b: &Matrix,
    ) -> Result<Matrix> {
        let potential = self.prepared.potential();
        match self.spin {
            TdSpin::Singlet => restricted_g_bilinear(self.electronic, potential, scf, a, b),
            TdSpin::Triplet => triplet_g_bilinear(self.electronic, potential, scf, a, b),
        }
    }
}

/// Weights of the base matrices of one field pair.
struct BaseWeights {
    parent: [Matrix; OPERATORS],
    mixed: [Matrix; OPERATORS],
    added: [Matrix; 2],
}

/// [`diffuse_raman`] on a converged state that keeps its derivative buffers.
///
/// # Errors
/// As [`super::diffuse_polarizability`], and a state without the buffers.
pub fn diffuse_raman_from_state(
    calculator: &GxtbCalculator,
    state: &mut GeneratedScfState,
    options: &DiffuseOptions,
) -> Result<DiffuseRaman> {
    let scf = checked_state(state, options)?;
    derivative_applies(&state.scc_potential.molecule, &scf, &options.parameters)?;
    if state.scc_options.initial_charge_derivatives.is_none() {
        return Err(invalid(
            "the diffuse Raman derivative needs a state generated with \
             include_derivative_buffers",
        ));
    }
    let space = Space::new(state, options, true)?;
    let (polarizability, legs, pairs, status) = electronic(&space, state, &scf, options)?;
    let state: &GeneratedScfState = state;
    let molecule = &state.scc_potential.molecule;
    let mut result = vec![[0.0; PAIRS]; 3 * molecule.len()];

    ground_state_terms(
        (calculator, molecule, &scf, state),
        (TdSpin::Singlet, &legs, &FIELD_PAIRS),
        &pairs,
        fock_batch(
            result.len(),
            state.overlap.nrows(),
            options.memory_limit_bytes,
        ),
        &mut result,
    )?;
    let weights = FIELD_PAIRS
        .iter()
        .zip(&pairs)
        .map(|(&(k, l), pair)| base_weights(&space, &legs[k], &legs[l], Some(pair)))
        .collect::<Result<Vec<_>>>()?;
    drop(pairs);
    integral_terms(&space, state, &weights, &mut result);
    moment_terms(&space, &legs, &FIELD_PAIRS, &mut result)?;

    let mut dalpha_dr = vec![[[0.0; 3]; 3]; result.len()];
    for (tensor, row) in dalpha_dr.iter_mut().zip(&result) {
        for (&(k, l), value) in FIELD_PAIRS.iter().zip(row) {
            if !value.is_finite() {
                return Err(invalid("a diffuse Raman derivative is not finite"));
            }
            tensor[k][l] = -value;
            tensor[l][k] = -value;
        }
    }
    Ok(DiffuseRaman {
        dalpha_dr,
        max_residual: status.0.max(polarizability.max_residual),
        converged: status.1 && polarizability.converged,
        polarizability,
    })
}

/// One root of the excitations with diffuse functions, with
/// `⟨sum|difference⟩ = 1`. Both are `X` for TDA.
pub(super) struct Root {
    pub omega: f64,
    pub sum: Amplitude,
    pub difference: Amplitude,
}

/// `dω/dR` for the `3N` Cartesian coordinates, the largest relative residual
/// of the response of the ground state, and whether it converged.
///
/// With `E[z] = zᵀ G z` as for the polarizability, where a leg scales the
/// interaction by a factor and may add the exchange of its antisymmetric
/// density, the energy of a normalized root is
///
/// ```text
///   TDA:  ω = E[X/2] with ½K and K_a,                        4⟨X/2|X/2⟩ = 1
///   RPA:  ω = E[(X+Y)/√8] with K + E[(X−Y)/√8] with 2K_a,    8⟨·|·⟩ = 1
/// ```
///
/// and stationary under the normalization, which enters through the overlaps.
pub(super) fn root_gradient(
    (calculator, options): (&GxtbCalculator, &DiffuseOptions),
    (space, state, scf): (&Space, &mut GeneratedScfState, &GeneratedScfOptions),
    (method, spin): (TdMethod, TdSpin),
    root: &Root,
    exchange: Option<AntisymmetricExchange>,
) -> Result<(Vec<f64>, f64, bool)> {
    let (scale, parts, factor): (f64, Vec<(&Amplitude, [f64; 2])>, f64) = match method {
        TdMethod::Tda => (0.5, vec![(&root.sum, [0.5, 1.0])], 4.0),
        TdMethod::Rpa => (
            0.125_f64.sqrt(),
            vec![(&root.sum, [1.0, 0.0]), (&root.difference, [0.0, 2.0])],
            8.0,
        ),
    };
    let leg_pairs: Vec<(usize, usize)> = (0..parts.len()).map(|t| (t, t)).collect();
    let function = Function {
        pairs: leg_pairs.clone(),
        norm: Some((factor * root.omega, 0, parts.len() - 1)),
    };
    let (legs, relaxed, status) = {
        let electronic = &state.electronic_state;
        let prepared = PreparedCpscfKernel::new(electronic, &mut state.scc_potential, scf)?;
        let kernel = Kernel {
            prepared: &prepared,
            electronic,
            spin,
            exchange,
        };
        let legs = parts
            .into_iter()
            .map(|(amplitude, factors)| leg(space, &kernel, None, factors, amplitude.scaled(scale)))
            .collect::<Result<Vec<_>>>()?;
        let (relaxed, status) = relax(space, &kernel, scf, options, &legs, &[function])?;
        (legs, relaxed, status)
    };
    let state: &GeneratedScfState = state;
    let molecule = &state.scc_potential.molecule;
    let mut result = vec![[0.0; PAIRS]; 3 * molecule.len()];
    ground_state_terms(
        (calculator, molecule, scf, state),
        (spin, &legs, &leg_pairs),
        &relaxed,
        fock_batch(
            result.len(),
            state.overlap.nrows(),
            options.memory_limit_bytes,
        ),
        &mut result,
    )?;
    let weights = legs
        .iter()
        .enumerate()
        .map(|(t, leg)| base_weights(space, leg, leg, relaxed.iter().find(|pair| pair.slot == t)))
        .collect::<Result<Vec<_>>>()?;
    drop(relaxed);
    integral_terms(space, state, &weights, &mut result);
    moment_terms(space, &legs, &leg_pairs, &mut result)?;
    let gradient: Vec<f64> = result.iter().map(|row| row.iter().sum()).collect();
    if gradient.iter().any(|value| !value.is_finite()) {
        return Err(invalid("a gradient of a diffuse excitation is not finite"));
    }
    Ok((gradient, status.0, status.1))
}

type Electronic = (DiffusePolarizability, Vec<Leg>, Vec<Pair>, (f64, bool));

/// The field responses and the relaxed second-order densities.
fn electronic(
    space: &Space,
    state: &mut GeneratedScfState,
    scf: &GeneratedScfOptions,
    options: &DiffuseOptions,
) -> Result<Electronic> {
    let electronic_state = &state.electronic_state;
    let prepared = PreparedCpscfKernel::new(electronic_state, &mut state.scc_potential, scf)?;
    let kernel = Kernel {
        prepared: &prepared,
        electronic: electronic_state,
        spin: TdSpin::Singlet,
        exchange: None,
    };
    let fields = space.field_responses(kernel.prepared, &options.solver)?;
    accepted(&fields, options)?;
    let polarizability = super::summarise(space, &fields)?;
    let legs = fields
        .amplitudes
        .into_iter()
        .enumerate()
        .map(|(axis, amplitude)| leg(space, &kernel, Some(axis), [1.0, 0.0], amplitude))
        .collect::<Result<Vec<_>>>()?;
    let functions: Vec<Function> = FIELD_PAIRS
        .iter()
        .map(|&pair| Function {
            pairs: vec![pair],
            norm: None,
        })
        .collect();
    let (pairs, status) = relax(space, &kernel, scf, options, &legs, &functions)?;
    Ok((polarizability, legs, pairs, status))
}

/// The relaxed density and the overlap weight of each function.
fn relax(
    space: &Space,
    kernel: &Kernel,
    scf: &GeneratedScfOptions,
    options: &DiffuseOptions,
    legs: &[Leg],
    functions: &[Function],
) -> Result<(Vec<Pair>, (f64, bool))> {
    let (n, no) = (space.atom_of.len(), space.occupied_energies.len());
    let occupied = &space.occupied;
    let occupied_t = occupied.transpose();
    let mut unrelaxed = Vec::with_capacity(functions.len());
    let mut sources = Vec::with_capacity(functions.len());
    for function in functions {
        let mut total_density = Matrix::zeros(n, n);
        let mut total_gradient = Matrix::zeros(n, no);
        let mut constraint = Matrix::zeros(n, no);
        for &(k, l) in &function.pairs {
            let (a, b) = (&legs[k], &legs[l]);
            // M = ½ (x_kᵀ x_l + z_kᵀ z_l + transpose).
            let mut metric = a.amplitude.x.transpose().mul(&b.amplitude.x)?;
            metric.add_assign(&a.amplitude.z.transpose().mul(&b.amplitude.z)?)?;
            metric.symmetrize();
            let mut density = occupied.mul(&metric)?.mul(&occupied_t)?.scaled(-4.0);
            let outer = a.psi.mul(&b.psi.transpose())?;
            density.add_scaled_assign(&outer, 2.0)?;
            density.add_scaled_assign(&outer.transpose(), 2.0)?;

            let mut gradient = if a.interaction == 0.0 {
                Matrix::zeros(n, no)
            } else {
                kernel
                    .density_derivative(scf, &a.density, &b.density)?
                    .mul(occupied)?
                    .scaled(a.interaction)
            };
            for (u, v) in [(a, b), (b, a)] {
                gradient.add_assign(&u.fock.mul(&v.psi)?)?;
                gradient.add_assign(&u.mixed.mul(&v.y)?)?;
                if let Some(odd) = &u.odd {
                    // The transpose of an antisymmetric matrix.
                    gradient.add_scaled_assign(&odd.fock.mul(&v.psi)?, -1.0)?;
                }
            }
            if let Some(odd) = &a.odd {
                // The exchange kernel follows the charges of the ground state.
                let potential = quadratic_form_density_derivative(
                    kernel.prepared.potential(),
                    kernel.electronic,
                    &odd.density,
                    odd.weight(),
                )?;
                gradient.add_assign(&potential.mul(occupied)?)?;
            }
            gradient = gradient.scaled(4.0);
            // −8 S C_o ε M.
            for i in 0..metric.nrows() {
                for j in 0..metric.ncols() {
                    metric[(i, j)] *= space.occupied_energies[i];
                }
            }
            gradient
                .add_scaled_assign(&space.parent_matrices[0].mul(occupied)?.mul(&metric)?, -8.0)?;
            for (u, v) in [(a, b), (b, a)] {
                constraint
                    .add_scaled_assign(&v.metric_psi.mul(&u.occupied_block.transpose())?, -4.0)?;
            }
            total_density.add_assign(&density)?;
            total_gradient.add_assign(&gradient)?;
        }
        let (density, gradient) = (total_density, total_gradient);
        let fock = kernel.ground(&density)?;
        let mut source = gradient.clone();
        source.add_scaled_assign(&fock.mul(occupied)?, 4.0)?;
        source.add_assign(&constraint)?;
        let mut source = space.project(&source, &Matrix::zeros(space.added(), occupied.ncols()))?;
        source.z.fill(0.0);
        sources.push(source);
        unrelaxed.push((density, gradient, fock));
    }
    let relaxation = space.solve(&sources, &options.solver, |v| {
        space.apply_parent(kernel.prepared, v)
    })?;
    accepted(&relaxation, options)?;
    let mut pairs: Vec<Pair> = Vec::with_capacity(functions.len());
    let mut slot = 0;
    for ((function, (mut density, gradient, mut fock)), z) in
        functions.iter().zip(unrelaxed).zip(&relaxation.amplitudes)
    {
        let multiplier = space.virtuals.mul(&z.x)?;
        let half = multiplier.mul(&occupied_t)?;
        let mut response = half.scaled(-0.5);
        response.add_scaled_assign(&half.transpose(), -0.5)?;
        fock.add_assign(&kernel.ground(&response)?)?;
        density.add_assign(&response)?;

        // Occupied-occupied part of the orbital normalisation.
        let mut inner = occupied_t.mul(&fock.mul(occupied)?)?.scaled(2.0);
        inner.add_scaled_assign(&occupied_t.mul(&gradient)?, 0.5)?;
        inner.symmetrize();
        let mut weight = occupied.mul(&inner)?.mul(&occupied_t)?.scaled(-1.0);
        let weighted = |m: &Matrix| {
            let mut out = m.clone();
            for i in 0..out.nrows() {
                for (j, e) in space.occupied_energies.iter().enumerate() {
                    out[(i, j)] *= e;
                }
            }
            out
        };
        weight.add_assign(&weighted(&multiplier).mul(&occupied_t)?)?;
        for &(k, l) in &function.pairs {
            let (a, b) = (&legs[k], &legs[l]);
            weight.add_scaled_assign(&weighted(&a.psi).mul(&b.psi.transpose())?, -4.0)?;
            for (u, v) in [(a, b), (b, a)] {
                weight.add_scaled_assign(
                    &occupied.mul(&u.occupied_block)?.mul(&v.psi.transpose())?,
                    -4.0,
                )?;
            }
        }
        let mut added_weight = None;
        if let Some((factor, k, l)) = function.norm {
            let (a, b) = (&legs[k], &legs[l]);
            weight.add_scaled_assign(&a.psi.mul(&b.psi.transpose())?, -factor)?;
            let mut added = a.y.mul(&b.y.transpose())?.scaled(-factor);
            added.symmetrize();
            added_weight = Some(added);
        }
        weight.symmetrize();
        pairs.push(Pair {
            slot,
            density,
            overlap_weight: weight,
            added_weight,
        });
        slot += function.pairs.len();
    }
    Ok((pairs, (relaxation.max_residual, relaxation.converged)))
}

/// The derivative formula holds only at the solutions.
fn accepted(solutions: &Solutions, options: &DiffuseOptions) -> Result<()> {
    if solutions.max_residual <= options.solver.accept_residual {
        return Ok(());
    }
    Err(invalid(format!(
        "the nuclear derivative with diffuse functions needs converged responses: relative residual {:.3e}, \
         accepted {:.1e}",
        solutions.max_residual, options.solver.accept_residual
    )))
}

fn leg(
    space: &Space,
    kernel: &Kernel,
    axis: Option<usize>,
    [interaction, antisymmetric]: [f64; 2],
    amplitude: Amplitude,
) -> Result<Leg> {
    let (psi, y) = space.expand(&amplitude)?;
    let density = space.density(&psi)?;
    let transition = space.occupied.mul(&y.transpose())?;
    let (mut parent_moments, mut added_moments) = space.moments(&density, &transition);
    if kernel.spin == TdSpin::Triplet {
        // The induced charges and dipoles of the two spins cancel.
        parent_moments.fill([0.0; 4]);
        added_moments.fill([0.0; 4]);
    }
    let (mut at_parent, mut at_added) = space.potentials(&parent_moments, &added_moments)?;
    for value in at_parent.iter_mut().chain(&mut at_added).flatten() {
        *value *= interaction;
    }
    let mut fock = if interaction == 0.0 {
        Matrix::zeros(density.nrows(), density.ncols())
    } else {
        kernel.apply(&density)?.scaled(interaction)
    };
    fock.add_assign(&space.parent_potential(&at_parent))?;
    let mut mixed = space.mixed_potential(&at_added);
    if let Some(axis) = axis {
        fock.add_scaled_assign(&space.parent_matrices[2 + axis], -1.0)?;
        mixed.add_scaled_assign(&space.position[axis], -1.0)?;
    }
    let mut upper = fock.mul(&space.occupied)?;
    upper.add_assign(&space.coupled(&y)?)?;
    let odd = match &kernel.exchange {
        Some(exchange) if antisymmetric != 0.0 => {
            let half = psi.mul(&space.occupied.transpose())?;
            let fock = exchange
                .apply(kernel.prepared.potential(), &half)?
                .scaled(antisymmetric);
            upper.add_assign(&fock.mul(&space.occupied)?)?;
            Some(Odd {
                factor: antisymmetric,
                density: half.sub(&half.transpose())?.scaled(2.0),
                fock,
            })
        }
        _ => None,
    };
    Ok(Leg {
        axis,
        odd,
        interaction,
        occupied_block: space.occupied.transpose().mul(&upper)?,
        metric_psi: space.parent_matrices[0].mul(&psi)?,
        amplitude,
        psi,
        y,
        density,
        transition,
        parent_moments,
        added_moments,
        at_parent,
        at_added,
        fock,
        mixed,
    })
}

/// Coordinates whose Fock derivatives are held together: as many as a quarter
/// of the memory takes, and at least one.
fn fock_batch(coordinates: usize, functions: usize, limit: Option<u64>) -> usize {
    let budget = limit
        .into_iter()
        .chain(crate::memory::available_bytes())
        .min()
        .unwrap_or(u64::MAX)
        / 4;
    let matrix = 8 * (functions as u64) * (functions as u64);
    usize::try_from(budget / matrix.max(1))
        .unwrap_or(usize::MAX)
        .clamp(1, coordinates.max(1))
}

/// `tr(P2 F_R)` and `tr(P1_k F_P^{(R)}[P1_l])` of the g-xTB functional.
fn ground_state_terms(
    (calculator, molecule, scf, state): (
        &GxtbCalculator,
        &Molecule,
        &GeneratedScfOptions,
        &GeneratedScfState,
    ),
    (spin, legs, leg_pairs): (TdSpin, &[Leg], &[(usize, usize)]),
    pairs: &[Pair],
    batch: usize,
    result: &mut [[f64; PAIRS]],
) -> Result<()> {
    for (index, &(k, l)) in leg_pairs.iter().enumerate() {
        let (a, b) = (&legs[k], &legs[l]);
        if let Some(odd) = &a.odd {
            let exchange = quadratic_form_gradient(
                &state.scc_potential,
                &state.electronic_state,
                &odd.density,
                odd.weight(),
                &state.scf.density,
            )?;
            for (row, value) in result.iter_mut().zip(exchange) {
                row[index] += value;
            }
        }
        if a.interaction == 0.0 {
            continue;
        }
        let kernel = match spin {
            TdSpin::Singlet => coupling_geometry_bilinear(
                calculator, molecule, scf, state, &a.density, &b.density,
            )?,
            TdSpin::Triplet => {
                triplet_kernel_geometry((calculator, molecule, scf, state), &a.density)?
            }
        };
        for (row, value) in result.iter_mut().zip(kernel) {
            // The bilinear form is twice the contraction.
            row[index] += 0.5 * a.interaction * value;
        }
    }
    let coordinates: Vec<usize> = (0..result.len()).collect();
    for part in coordinates.chunks(batch) {
        let derivatives = analytic_fock_geometry_derivatives_for(
            calculator,
            molecule,
            scf,
            state,
            &state.scf.density,
            part,
        )?;
        for (&coordinate, fock) in part.iter().zip(&derivatives) {
            for pair in pairs {
                result[coordinate][pair.slot] += pair
                    .density
                    .data()
                    .iter()
                    .zip(fock.data())
                    .map(|(p, f)| p * f)
                    .sum::<f64>();
            }
        }
    }
    Ok(())
}

/// Twice the geometry derivative of the triplet kernel between `density` and
/// itself. The densities of the two spins are opposite, so that no charge is
/// induced, and the spin-resolved form counts the interaction twice.
fn triplet_kernel_geometry(
    (calculator, molecule, scf, state): (
        &GxtbCalculator,
        &Molecule,
        &GeneratedScfOptions,
        &GeneratedScfState,
    ),
    density: &Matrix,
) -> Result<Vec<f64>> {
    let half = state.scf.density.scaled(0.5);
    let minus = density.scaled(-1.0);
    let base = SpinDensities {
        alpha: &half,
        beta: &half,
    };
    let direction = SpinDensities {
        alpha: density,
        beta: &minus,
    };
    let mut out =
        spin_coupling_geometry_gradient(calculator, molecule, scf, state, base, direction)?;
    out.iter_mut().for_each(|value| *value *= 0.5);
    Ok(out)
}

/// Collect every derivative of `E^{kl}` with respect to the integrals between
/// the original (not orthogonalised) functions.
fn base_weights(space: &Space, a: &Leg, b: &Leg, pair: Option<&Pair>) -> Result<BaseWeights> {
    let (n, m) = (space.atom_of.len(), space.added());
    let c = &space.projection;
    let ct = c.transpose();
    // Weights of T⊥, S⊥, T_{p⊥} and r_{p⊥}.
    let outer = a.y.mul(&b.y.transpose())?;
    let mut kinetic = Matrix::zeros(m, m);
    for i in 0..m {
        for j in 0..m {
            kinetic[(i, j)] =
                2.0 * (outer[(i, j)] + outer[(j, i)]) * space.scale[i] * space.scale[j];
        }
    }
    let mut energy_y = a.y.clone();
    for i in 0..m {
        for (j, e) in space.occupied_energies.iter().enumerate() {
            energy_y[(i, j)] *= -4.0 * e;
        }
    }
    let mut metric = energy_y.mul(&b.y.transpose())?;
    metric.symmetrize();
    if let Some(weight) = pair.and_then(|pair| pair.added_weight.as_ref()) {
        metric.add_assign(weight)?;
    }
    let mut coupling = a.psi.mul(&b.y.transpose())?;
    coupling.add_assign(&b.psi.mul(&a.y.transpose())?)?;
    let mut position: [Matrix; 3] = std::array::from_fn(|_| Matrix::zeros(n, m));
    for row in 0..n {
        let atom = space.atom_of[row];
        for column in 0..m {
            coupling[(row, column)] *= 4.0 * space.coupling[row];
            for (x, weight) in position.iter_mut().enumerate() {
                let field = |leg: &Leg| if leg.axis == Some(x) { 1.0 } else { 0.0 };
                weight[(row, column)] = -4.0
                    * ((field(a) + a.at_added[atom][x + 1]) * b.transition[(row, column)]
                        + (field(b) + b.at_added[atom][x + 1]) * a.transition[(row, column)]);
            }
        }
    }
    // Weight of dc = S_pp⁻¹ (dS_pd − dS_pp c).
    let mut inner = space.kinetic.mul(&kinetic)?.scaled(-2.0);
    inner.add_scaled_assign(&space.parent_matrices[1].mul(&coupling)?, -1.0)?;
    for (matrix, weight) in space.parent_matrices[2..].iter().zip(&position) {
        inner.add_scaled_assign(&matrix.mul(weight)?, -1.0)?;
    }
    let mut overlap = space.inverse_root.mul(&space.inverse_root.mul(&inner)?)?;
    // The parent overlap also enters S⊥ = S_dd − S_dp S_pp⁻¹ S_pd.
    let projected_metric = c.mul(&metric)?;
    let mut parent_overlap = projected_metric.mul(&ct)?;
    parent_overlap.add_scaled_assign(&overlap.mul(&ct)?, -1.0)?;
    if let Some(pair) = pair {
        parent_overlap.add_assign(&pair.overlap_weight)?;
    }
    overlap.add_scaled_assign(&projected_metric, -2.0)?;

    let projected_kinetic = c.mul(&kinetic)?;
    let mut parent_kinetic = projected_kinetic.mul(&ct)?;
    parent_kinetic.add_scaled_assign(&coupling.mul(&ct)?, -1.0)?;
    coupling.add_scaled_assign(&projected_kinetic, -2.0)?;

    let mut parent_position: Vec<Matrix> = position
        .iter()
        .map(|weight| Ok(weight.mul(&ct)?.scaled(-1.0)))
        .collect::<Result<_>>()?;
    for (u, v) in [(a, b), (b, a)] {
        if let Some(axis) = u.axis {
            parent_position[axis].add_scaled_assign(&v.density, -1.0)?;
        }
        let shifted: Vec<f64> = u
            .at_parent
            .iter()
            .zip(&space.centers)
            .map(|(p, r)| {
                p[0] - (0..3)
                    .map(|x| p[x + 1] * (r[x] - space.origin[x]))
                    .sum::<f64>()
            })
            .collect();
        for i in 0..n {
            for j in 0..n {
                let (p, q) = (space.atom_of[i], space.atom_of[j]);
                let half = -0.5 * v.density[(i, j)];
                parent_overlap[(i, j)] += half * (shifted[p] + shifted[q]);
                for (x, weight) in parent_position.iter_mut().enumerate() {
                    weight[(i, j)] += half * (u.at_parent[p][x + 1] + u.at_parent[q][x + 1]);
                }
            }
        }
    }
    let [px, py, pz]: [Matrix; 3] = parent_position
        .try_into()
        .map_err(|_| invalid("three position weights expected"))?;
    let [dx, dy, dz] = position;
    Ok(BaseWeights {
        parent: [parent_overlap, parent_kinetic, px, py, pz],
        mixed: [overlap, coupling, dx, dy, dz],
        added: [metric, kinetic],
    })
}

/// Contract the weights with the derivatives of the Gaussian integrals.
fn integral_terms(
    space: &Space,
    state: &GeneratedScfState,
    weights: &[BaseWeights],
    result: &mut [[f64; PAIRS]],
) {
    let shells = &state.scc_potential.shells;
    let slopes: Vec<CoefficientSlopes> = shells
        .iter()
        .map(|s| {
            [
                s.response.dcoeff_dq.as_slice(),
                s.response.dcoeff_dcn.as_slice(),
            ]
        })
        .collect();
    let fixed: Vec<CoefficientSlopes> = vec![[&[], &[]]; space.added_shells.len()];
    let parent: (&[Shell], &[CoefficientSlopes]) = (&space.parent, &slopes);
    let added: (&[Shell], &[CoefficientSlopes]) = (&space.added_shells, &fixed);
    let table = |choose: for<'a> fn(&'a BaseWeights, usize) -> Option<&'a Matrix>| -> Weights<'_> {
        std::array::from_fn(|pair| {
            std::array::from_fn(|op| weights.get(pair).and_then(|w| choose(w, op)))
        })
    };
    let mut drivers = vec![[[0.0; 2]; PAIRS]; space.centers.len()];
    for (left, right, weights) in [
        (parent, parent, table(|w, op| Some(&w.parent[op]))),
        (parent, added, table(|w, op| Some(&w.mixed[op]))),
        (added, added, table(|w, op| w.added.get(op))),
    ] {
        let (lhs, rhs) = accumulate(left, right, &weights, space.origin);
        for (group, adjoints) in [(left.0, lhs), (right.0, rhs)] {
            for (shell, adjoint) in group.iter().zip(adjoints) {
                for (index, value) in adjoint.iter().enumerate() {
                    for axis in 0..3 {
                        result[3 * shell.atom + axis][index] += value.center[axis];
                    }
                    for driver in 0..2 {
                        drivers[shell.atom][index][driver] += value.drivers[driver];
                    }
                }
            }
        }
    }
    // The contraction coefficients follow the basis charge and the
    // coordination number of their atom.
    let charges = state.scc_options.initial_charge_derivatives.as_deref();
    let coordination = &state.coordination.basis_derivatives;
    for (atom, driver) in drivers.iter().enumerate() {
        for (coordinate, row) in result.iter_mut().enumerate() {
            let (moved, axis) = (coordinate / 3, coordinate % 3);
            let q = response_scalar_dq_for_atom(atom, moved, axis, charges);
            let cn = response_scalar_dcn_for_atom(atom, moved, axis, coordination);
            for (value, [dq, dcn]) in row.iter_mut().zip(driver) {
                *value += q * dq + cn * dcn;
            }
        }
    }
}

/// Derivatives of the Coulomb tensors and of the nuclei from which the parent
/// dipoles are measured.
fn moment_terms(
    space: &Space,
    legs: &[Leg],
    leg_pairs: &[(usize, usize)],
    result: &mut [[f64; PAIRS]],
) -> Result<()> {
    let nat = space.centers.len();
    for (index, &(k, l)) in leg_pairs.iter().enumerate() {
        let (u, v) = (&legs[k], &legs[l]);
        for a in 0..nat {
            for (p, q) in [(u, v), (v, u)] {
                for axis in 0..3 {
                    result[3 * a + axis][index] -=
                        p.at_parent[a][axis + 1] * q.parent_moments[a][0];
                }
            }
            for b in 0..nat {
                if a == b {
                    continue;
                }
                let r = std::array::from_fn(|x| space.centers[a][x] - space.centers[b][x]);
                let (pa, pb) = (space.parent_width2[a], space.parent_width2[b]);
                let (da, db) = (space.added_width2[a], space.added_width2[b]);
                let (mp, me) = (&u.parent_moments[a], &u.added_moments[a]);
                let (np, ne) = (&v.parent_moments[b], &v.added_moments[b]);
                for (scale, width2, bra, ket) in [
                    (space.parent_coulomb, pa + pb, mp, np),
                    (1.0, pa + db, mp, ne),
                    (1.0, da + pb, me, np),
                    (1.0, da + db, me, ne),
                ] {
                    let scale = scale * u.interaction;
                    if scale == 0.0 {
                        continue;
                    }
                    let slope = interaction_slope(&r, &gaussian_coulomb(&r, width2)?, bra, ket);
                    for axis in 0..3 {
                        result[3 * a + axis][index] += scale * slope[axis];
                        result[3 * b + axis][index] -= scale * slope[axis];
                    }
                }
            }
        }
    }
    Ok(())
}

/// Gradient of the interaction of the moments `a` at `r` with the moments `b`
/// at the origin.
fn interaction_slope(r: &[f64; 3], t: &[f64; 4], a: &Moments, b: &Moments) -> [f64; 3] {
    let along = |m: &Moments| -> f64 { (0..3).map(|k| m[k + 1] * r[k]).sum() };
    let (ar, br) = (along(a), along(b));
    let ab: f64 = (1..4).map(|k| a[k] * b[k]).sum();
    std::array::from_fn(|k| {
        let (x, ma, mb) = (r[k], a[k + 1], b[k + 1]);
        a[0] * ((mb - b[0] * x) * t[1] - br * t[2] * x)
            - b[0] * (ma * t[1] - ar * t[2] * x)
            - t[2] * (x * ab + mb * ar + ma * br)
            + t[3] * ar * br * x
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Atom, ParameterStore};

    fn water() -> Molecule {
        let atoms = [
            (8, [0.1, 0.0, -0.1]),
            (1, [1.5, 0.1, 1.0]),
            (1, [-1.4, 0.0, 1.2]),
        ];
        Molecule::new(
            atoms
                .into_iter()
                .map(|(atomic_number, position)| Atom {
                    atomic_number,
                    position,
                })
                .collect(),
            0,
        )
        .expect("water")
    }

    fn calculator() -> GxtbCalculator {
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/data/parameters");
        GxtbCalculator::new(ParameterStore::from_path(path).expect("parameters"))
    }

    #[test]
    fn the_batch_of_diffuse_fock_derivatives_follows_the_budget() {
        // Ten functions: 800 bytes for each matrix, a quarter of the limit.
        for (limit, expected) in [
            (0, 1),
            (3199, 1),
            (3200, 1),
            (6399, 1),
            (6400, 2),
            (9600, 3),
            (3200 * 9, 9),
            (3200 * 10, 9),
            (u64::MAX, 9),
        ] {
            if limit == u64::MAX && crate::memory::available_bytes().is_some_and(|b| b < 28800) {
                continue;
            }
            assert_eq!(fock_batch(9, 10, Some(limit)), expected, "limit {limit}");
        }
        assert_eq!(fock_batch(0, 0, Some(0)), 1);
    }

    #[test]
    fn every_batch_size_gives_the_same_diffuse_ground_state_terms() {
        let (calculator, molecule) = (calculator(), water());
        let mut scf = GeneratedScfOptions::default();
        scf.include_derivative_buffers = true;
        let mut state = calculator
            .generate_scf_state(&molecule, scf)
            .expect("state");
        let options = DiffuseOptions::default();
        let scf = checked_state(&state, &options).expect("covered");
        let space = Space::new(&state, &options, true).expect("space");
        let (_, legs, pairs, _) =
            electronic(&space, &mut state, &scf, &options).expect("responses");
        let run = |batch: usize| {
            let mut result = vec![[0.0; PAIRS]; 9];
            ground_state_terms(
                (&calculator, &molecule, &scf, &state),
                (TdSpin::Singlet, &legs, &FIELD_PAIRS),
                &pairs,
                batch,
                &mut result,
            )
            .expect("terms");
            result
        };
        let whole = run(9);
        assert!(whole.iter().flatten().any(|v| v.abs() > 1e-2));
        for batch in 1..9 {
            for (a, b) in run(batch).iter().flatten().zip(whole.iter().flatten()) {
                assert!((a - b).abs() < 1e-12, "batch {batch}: {a} {b}");
            }
        }
    }

    #[test]
    fn the_diffuse_memory_limit_acts_at_the_estimate() {
        let calculator = calculator();
        let molecule = water();
        let state = calculator
            .generate_scf_state(&molecule, GeneratedScfOptions::default())
            .expect("state");
        let n = state.overlap.nrows();
        for nuclear in [false, true] {
            let need = super::super::space::required_bytes(n, 17, 4, nuclear).expect("size");
            let at = |limit: u64| {
                let options = DiffuseOptions {
                    memory_limit_bytes: Some(limit),
                    ..Default::default()
                };
                Space::new(&state, &options, nuclear).map(|s| s.added())
            };
            assert_eq!(at(need).expect("enough"), 17);
            assert!(at(need - 1).is_err());
        }
        // The derivative needs more, and sizes beyond the integer range are
        // an error and not a small number.
        let size = super::super::space::required_bytes;
        assert!(size(n, 17, 4, true) > size(n, 17, 4, false));
        assert_eq!(size(usize::MAX, usize::MAX, usize::MAX, true), None);
    }
}
