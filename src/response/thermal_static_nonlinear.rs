// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Static fixed-particle-number Fermi response through the fourth density
//! derivative. The density is the Fermi matrix function of the displaced
//! Fock operator minus a separate chemical potential in each spin channel.
//! The known mixed terms use the higher Daleckii–Krein formula, with
//! repeated energies evaluated by Hermite divided differences.
//! [Rubensson](https://doi.org/10.1137/23M1580589) ·
//! [Mermin](https://doi.org/10.1103/PhysRev.137.A1441).

use std::collections::HashMap;
use std::rc::Rc;

use super::{DensityFunctional, MolecularFunctional, Tensor};
use crate::hessian::cpscf::cpscf_analytic_kernel_apply;
use crate::hessian::cpscf_uhf::ucphf_analytic_kernel_apply;
use crate::hessian::metallic::{MolecularSmearedState, UnrestrictedSmearedState};
use crate::matrix::Matrix;
use crate::response::assembly_2np1::SolveStatus;
use crate::response::kernel_jet::FrozenKernelJet;
use crate::response::polarizability::field_coupling_operators;
use crate::response::solver::{ResponseReport, SolveSummary};
use crate::response::solver_config::ResponseSolverConfig;
use crate::response::taylor_fock::MultiIndexTable;
use crate::scf::thermal::fermi_pair;
use crate::{GeneratedScfOptions, GeneratedScfState, GxtbCalculator, GxtbError, Result};
use faer::c64;

#[path = "thermal_nuclear.rs"]
pub(crate) mod nuclear;

/// Log of the product of the electron and hole populations at capacity one.
fn log_weight(x: f64) -> f64 {
    -x.abs() - 2.0 * (-x.abs()).exp().ln_1p()
}

#[derive(Clone, Copy)]
enum FermiFunction {
    Occupation,
    ScaledSlope { log_scale: f64 },
}

impl FermiFunction {
    fn divided<const N: usize>(self, mut nodes: [f64; N]) -> f64 {
        nodes.sort_unstable_by(f64::total_cmp);
        self.sorted(&nodes)
    }

    fn sorted(self, nodes: &[f64]) -> f64 {
        let degree = nodes.len() - 1;
        let span = nodes[degree] - nodes[0];
        if degree == 0 {
            return match self {
                Self::Occupation => fermi_pair(nodes[0]).0,
                Self::ScaledSlope { log_scale } => -(log_weight(nodes[0]) - log_scale).exp(),
            };
        }
        if degree == 1 && span > 0.0 && matches!(self, Self::Occupation) {
            return fermi_pair(nodes[0]).0 * fermi_pair(nodes[1]).1 * (-span).exp_m1() / span;
        }
        if span > 0.125 {
            return (self.sorted(&nodes[1..]) - self.sorted(&nodes[..degree])) / span;
        }

        // The Taylor series about the midpoint has singularities at least
        // π away. All offsets here are ≤ 1/16. The tanh recurrence preserves
        // the particle-hole symmetry at zero and seeds the slope from both
        // tails when tanh has rounded to ±1.
        const SERIES_LENGTH: usize = 14;
        let center = nodes[0] + 0.5 * span;
        let (amplitude, seed) = match self {
            Self::Occupation => {
                let (electron, hole) = fermi_pair(center);
                (1.0, 2.0 * electron * hole)
            }
            Self::ScaledSlope { log_scale } => (
                log_scale.exp(),
                2.0 * (log_weight(center) - log_scale).exp(),
            ),
        };
        let mut tanh = [0.0; SERIES_LENGTH];
        tanh[0] = (0.5 * center).tanh();
        tanh[1] = seed;
        for k in 1..SERIES_LENGTH - 1 {
            let inner: f64 = (1..k).map(|s| tanh[s] * tanh[k - s]).sum();
            tanh[k + 1] = -(tanh[0] * tanh[k] + 0.5 * amplitude * inner) / (k + 1) as f64;
        }
        // Taylor divided differences of a monomial are the complete
        // homogeneous polynomials of the offsets.
        let mut homogeneous = [0.0; SERIES_LENGTH];
        homogeneous[0] = 1.0;
        for &node in nodes {
            let offset = node - center;
            for k in 1..SERIES_LENGTH - degree {
                homogeneous[k] += offset * homogeneous[k - 1];
            }
        }
        let value: f64 = match self {
            Self::Occupation => tanh[degree..]
                .iter()
                .zip(homogeneous)
                .map(|(a, b)| a * b)
                .sum(),
            Self::ScaledSlope { .. } => tanh[degree + 1..]
                .iter()
                .zip(homogeneous)
                .enumerate()
                .map(|(k, (a, b))| (degree + k + 1) as f64 * a * b)
                .sum(),
        };
        -0.5 * value
    }
}

struct Channel {
    energies: Vec<f64>,
    weights: Vec<f64>,
    weight_sum: f64,
    slope: FermiFunction,
    capacity: f64,
    kt: f64,
}

impl Channel {
    fn new(reference: &MolecularSmearedState) -> Result<Self> {
        let smearing = reference.smearing();
        let capacity = smearing.f_max();
        let kt = smearing.kt();
        if !smearing.fermi_level().is_finite() {
            // A channel with exactly zero or full fixed population is constant.
            let first = reference.occupations().first().copied().unwrap_or(0.0);
            if !(first == 0.0 || first == capacity)
                || reference.occupations().iter().any(|&value| value != first)
            {
                return Err(GxtbError::InvalidInput(
                    "the thermal spin channel has no finite Fermi reference".into(),
                ));
            }
            return Ok(Self {
                energies: Vec::new(),
                weights: vec![0.0; reference.orbitals()],
                weight_sum: 0.0,
                slope: FermiFunction::ScaledSlope { log_scale: 0.0 },
                capacity,
                kt,
            });
        }
        let energies: Vec<_> = reference
            .energies()
            .iter()
            .map(|&e| smearing.reduced(e))
            .collect();
        if energies.iter().any(|energy| !energy.is_finite()) {
            return Err(GxtbError::InvalidInput(
                "the reduced thermal orbital energies are non-finite".into(),
            ));
        }
        let log_scale = energies
            .iter()
            .map(|&x| log_weight(x))
            .fold(f64::NEG_INFINITY, f64::max);
        let weights: Vec<_> = energies
            .iter()
            .map(|&x| (log_weight(x) - log_scale).exp())
            .collect();
        let weight_sum = weights.iter().sum();
        Ok(Self {
            energies,
            weights,
            weight_sum,
            slope: FermiFunction::ScaledSlope { log_scale },
            capacity,
            kt,
        })
    }

    fn pair(&self, initial: &mut Known, left: &Matrix, right: &Matrix) {
        let e = &self.energies;
        for (i, &x) in e.iter().enumerate() {
            for (m, &y) in e.iter().enumerate() {
                let diagonal_product = left[(i, m)] * right[(m, i)] + right[(i, m)] * left[(m, i)];
                initial.scaled_trace += 0.5 * self.slope.divided([x, y]) * diagonal_product;
                for (j, &z) in e.iter().enumerate() {
                    let product = left[(i, m)] * right[(m, j)] + right[(i, m)] * left[(m, j)];
                    initial.density[(i, j)] +=
                        self.capacity * FermiFunction::Occupation.divided([x, y, z]) * product;
                }
            }
        }
    }

    fn triple(&self, initial: &mut Known, [a, b, c]: [&Matrix; 3]) {
        let permutations = [
            [a, b, c],
            [a, c, b],
            [b, a, c],
            [b, c, a],
            [c, a, b],
            [c, b, a],
        ];
        let e = &self.energies;
        for (i, &x) in e.iter().enumerate() {
            for (m, &y) in e.iter().enumerate() {
                for (n, &z) in e.iter().enumerate() {
                    let product = |j| {
                        permutations
                            .iter()
                            .map(|[a, b, c]| a[(i, m)] * b[(m, n)] * c[(n, j)])
                            .sum::<f64>()
                    };
                    initial.scaled_trace += self.slope.divided([x, y, z]) * product(i) / 3.0;
                    for (j, &w) in e.iter().enumerate() {
                        initial.density[(i, j)] += self.capacity
                            * FermiFunction::Occupation.divided([x, y, z, w])
                            * product(j);
                    }
                }
            }
        }
    }

    fn quadruple(&self, initial: &mut Known, fock: [&Matrix; 4]) {
        // Permute labelled derivative slots, including equal field axes.
        const PERMUTATIONS: [[usize; 4]; 24] = [
            [0, 1, 2, 3],
            [0, 1, 3, 2],
            [0, 2, 1, 3],
            [0, 2, 3, 1],
            [0, 3, 1, 2],
            [0, 3, 2, 1],
            [1, 0, 2, 3],
            [1, 0, 3, 2],
            [1, 2, 0, 3],
            [1, 2, 3, 0],
            [1, 3, 0, 2],
            [1, 3, 2, 0],
            [2, 0, 1, 3],
            [2, 0, 3, 1],
            [2, 1, 0, 3],
            [2, 1, 3, 0],
            [2, 3, 0, 1],
            [2, 3, 1, 0],
            [3, 0, 1, 2],
            [3, 0, 2, 1],
            [3, 1, 0, 2],
            [3, 1, 2, 0],
            [3, 2, 0, 1],
            [3, 2, 1, 0],
        ];
        let e = &self.energies;
        for (i, &x) in e.iter().enumerate() {
            for (m, &y) in e.iter().enumerate() {
                for (n, &z) in e.iter().enumerate() {
                    for (p, &w) in e.iter().enumerate() {
                        let mut partial = [0.0; 4];
                        for [a, b, c, d] in PERMUTATIONS {
                            partial[d] += fock[a][(i, m)] * fock[b][(m, n)] * fock[c][(n, p)];
                        }
                        let product = |j| {
                            partial
                                .iter()
                                .zip(fock)
                                .map(|(&path, last)| path * last[(p, j)])
                                .sum::<f64>()
                        };
                        initial.scaled_trace += self.slope.divided([x, y, z, w]) * product(i) / 4.0;
                        for (j, &v) in e.iter().enumerate().skip(i) {
                            initial.density[(i, j)] += self.capacity
                                * FermiFunction::Occupation.divided([x, y, z, w, v])
                                * product(j);
                        }
                    }
                }
            }
        }
        for i in 0..e.len() {
            for j in i + 1..e.len() {
                initial.density[(j, i)] = initial.density[(i, j)];
            }
        }
    }

    fn shifted_fock(&self, mut fock: Matrix, scaled_trace: f64) -> Matrix {
        if self.weight_sum == 0.0 {
            return Matrix::zeros(fock.nrows(), fock.ncols());
        }
        let mean: f64 = self
            .weights
            .iter()
            .enumerate()
            .map(|(i, &weight)| weight * fock[(i, i)])
            .sum();
        let mu = (mean - self.kt * scaled_trace) / self.weight_sum;
        for i in 0..self.weights.len() {
            fock[(i, i)] -= mu;
        }
        fock.scaled(1.0 / self.kt)
    }

    fn project(&self, known: &mut Known) {
        if self.weight_sum == 0.0 {
            return;
        }
        let trace: f64 = (0..self.weights.len()).map(|i| known.density[(i, i)]).sum();
        for (i, &weight) in self.weights.iter().enumerate() {
            known.density[(i, i)] -= trace * (weight / self.weight_sum);
        }
        known.density.symmetrize();
    }
}

struct Known {
    density: Matrix,
    // The cyclic trace identity evaluates trace derivatives with f' divided
    // differences. The normalizing factor avoids cancellation of filled
    // bands and keeps the chemical-potential response finite at low kT.
    scaled_trace: f64,
}

struct Direction {
    density: Vec<Matrix>,
    fock: Vec<Matrix>,
    status: SolveStatus,
}

enum Reference {
    Restricted(Box<MolecularSmearedState>),
    Unrestricted(Box<UnrestrictedSmearedState>),
}

impl Reference {
    fn new(generated: &GeneratedScfState, kt: f64) -> Result<Self> {
        let state = &generated.electronic_state;
        let missing = || missing_state("the converged thermal orbitals and electron counts");
        if generated.reference_class().is_unrestricted() {
            let reference = UnrestrictedSmearedState::from_converged(
                state.alpha_fock.as_ref().ok_or_else(missing)?,
                state.beta_fock.as_ref().ok_or_else(missing)?,
                &generated.overlap,
                state.alpha_electron_count.ok_or_else(missing)?,
                state.beta_electron_count.ok_or_else(missing)?,
                kt,
            )?;
            Ok(Self::Unrestricted(Box::new(reference)))
        } else {
            let reference = MolecularSmearedState::from_converged_restricted(
                state.fock.as_ref().ok_or_else(missing)?,
                &generated.overlap,
                state.electron_count.ok_or_else(missing)?,
                kt,
            )?;
            Ok(Self::Restricted(Box::new(reference)))
        }
    }

    fn channels(&self) -> Vec<&MolecularSmearedState> {
        match self {
            Self::Restricted(reference) => vec![reference],
            Self::Unrestricted(reference) => vec![&reference.alpha, &reference.beta],
        }
    }

    fn solve(
        &self,
        functional: &mut MolecularFunctional<'_>,
        rhs: &[Matrix],
        metric: &Matrix,
        label: &str,
        config: &ResponseSolverConfig,
    ) -> Result<(Vec<Matrix>, SolveStatus, Vec<String>)> {
        let state = &functional.state.electronic_state;
        let potential = &mut functional.state.scc_potential;
        match self {
            Self::Restricted(reference) => {
                let mut kernel = |delta: &Matrix| {
                    cpscf_analytic_kernel_apply(state, potential, functional.options, delta)
                };
                let result = reference.solve(&rhs[0], metric, &mut kernel, label, config)?;
                let status = SolveStatus {
                    converged: result.converged,
                    max_residual: result.residual,
                    iterations: result.iterations,
                };
                Ok((vec![result.density], status, result.warnings))
            }
            Self::Unrestricted(reference) => {
                let mut kernel = |alpha: &Matrix, beta: &Matrix| {
                    ucphf_analytic_kernel_apply(
                        state,
                        potential,
                        functional.options,
                        &functional.base[0],
                        &functional.base[1],
                        alpha,
                        beta,
                    )
                };
                let result =
                    reference.solve(&rhs[0], &rhs[1], metric, &mut kernel, label, config)?;
                let status = SolveStatus {
                    converged: result.converged,
                    max_residual: result.residual,
                    iterations: result.iterations,
                };
                Ok((
                    vec![result.density_alpha, result.density_beta],
                    status,
                    result.warnings,
                ))
            }
        }
    }
}

struct StaticResponse<'a> {
    functional: MolecularFunctional<'a>,
    reference: Reference,
    channels: Vec<Channel>,
    field: [Matrix; 3],
    zero: Matrix,
    config: ResponseSolverConfig,
    cache: HashMap<Vec<usize>, Rc<Direction>>,
    status: SolveStatus,
    warnings: Vec<String>,
}

impl StaticResponse<'_> {
    fn direction(&mut self, requested: &[usize]) -> Result<Rc<Direction>> {
        let mut key = requested.to_vec();
        key.sort_unstable();
        if let Some(done) = self.cache.get(&key) {
            return Ok(Rc::clone(done));
        }
        let mut nonlinear_density: Vec<_> = self
            .channels
            .iter()
            .map(|channel| Known {
                density: Matrix::zeros(channel.weights.len(), channel.weights.len()),
                scaled_trace: 0.0,
            })
            .collect();
        let explicit = match *key.as_slice() {
            [a] => vec![self.field[a].clone(); self.channels.len()],
            [a, b] => {
                let a = self.direction(&[a])?;
                let b = self.direction(&[b])?;
                for (s, channel) in self.channels.iter().enumerate() {
                    channel.pair(&mut nonlinear_density[s], &a.fock[s], &b.fock[s]);
                }
                self.functional.bilinear(&a.density, &b.density)?
            }
            [a, b, c] => {
                let singles = [
                    self.direction(&[a])?,
                    self.direction(&[b])?,
                    self.direction(&[c])?,
                ];
                let pairs = [
                    self.direction(&[b, c])?,
                    self.direction(&[a, c])?,
                    self.direction(&[a, b])?,
                ];
                let [a, b, c] = &singles;
                let mut explicit = self
                    .functional
                    .trilinear(&a.density, &b.density, &c.density)?;
                for (s, channel) in self.channels.iter().enumerate() {
                    channel.triple(
                        &mut nonlinear_density[s],
                        [&a.fock[s], &b.fock[s], &c.fock[s]],
                    );
                    for (single, pair) in singles.iter().zip(&pairs) {
                        channel.pair(&mut nonlinear_density[s], &single.fock[s], &pair.fock[s]);
                    }
                }
                for (single, pair) in singles.iter().zip(&pairs) {
                    let nonlinear = self.functional.bilinear(&single.density, &pair.density)?;
                    for (fock, part) in explicit.iter_mut().zip(nonlinear) {
                        fock.add_assign(&part)?;
                    }
                }
                explicit
            }
            _ => unreachable!("the first three orders are solved recursively"),
        };
        self.complete(key, nonlinear_density, explicit)
    }

    fn fourth_direction(
        &mut self,
        axes: [usize; 4],
        explicit: Vec<Matrix>,
    ) -> Result<Rc<Direction>> {
        let [a, b, c, d] = axes;
        let singles = [
            self.direction(&[a])?,
            self.direction(&[b])?,
            self.direction(&[c])?,
            self.direction(&[d])?,
        ];
        let triples = [
            self.direction(&[b, c, d])?,
            self.direction(&[a, c, d])?,
            self.direction(&[a, b, d])?,
            self.direction(&[a, b, c])?,
        ];
        let pairs = [
            self.direction(&[a, b])?,
            self.direction(&[c, d])?,
            self.direction(&[a, c])?,
            self.direction(&[b, d])?,
            self.direction(&[a, d])?,
            self.direction(&[b, c])?,
        ];
        let mut nonlinear_density = Vec::with_capacity(self.channels.len());
        for (spin, channel) in self.channels.iter().enumerate() {
            let mut known = Known {
                density: self.zero.clone(),
                scaled_trace: 0.0,
            };
            channel.quadruple(&mut known, singles.each_ref().map(|slot| &slot.fock[spin]));
            // The two-block partitions are four singles paired with their
            // complementary triples and the three splits into two pairs.
            for (first, third) in singles.iter().zip(&triples) {
                channel.pair(&mut known, &first.fock[spin], &third.fock[spin]);
            }
            for split in pairs.chunks_exact(2) {
                channel.pair(&mut known, &split[0].fock[spin], &split[1].fock[spin]);
            }
            // The three-block partitions each have one pair and two singles.
            for (&(i, j), pair) in [(2, 3), (0, 1), (1, 3), (0, 2), (1, 2), (0, 3)]
                .iter()
                .zip(&pairs)
            {
                channel.triple(
                    &mut known,
                    [
                        &pair.fock[spin],
                        &singles[i].fock[spin],
                        &singles[j].fock[spin],
                    ],
                );
            }
            nonlinear_density.push(known);
        }
        self.complete(axes.to_vec(), nonlinear_density, explicit)
    }

    fn complete(
        &mut self,
        key: Vec<usize>,
        mut nonlinear_density: Vec<Known>,
        mut explicit: Vec<Matrix>,
    ) -> Result<Rc<Direction>> {
        let references = self.reference.channels();
        let mut known_ao = Vec::with_capacity(nonlinear_density.len());
        for ((term, channel), reference) in nonlinear_density
            .iter_mut()
            .zip(&self.channels)
            .zip(&references)
        {
            channel.project(term);
            let c = reference.coefficients();
            known_ao.push(c.mul(&term.density)?.mul(&c.transpose())?);
        }

        let known_image = self.functional.kernel(&known_ao)?;
        let rhs: Vec<_> = explicit
            .iter()
            .zip(known_image)
            .map(|(fock, known)| {
                let mut rhs = fock.clone();
                rhs.add_assign(&known)?;
                Ok(rhs)
            })
            .collect::<Result<_>>()?;
        let label = format!("equilibrium thermal field response {key:?}");
        let (mut corrections, status, warnings) =
            self.reference
                .solve(&mut self.functional, &rhs, &self.zero, &label, &self.config)?;
        self.status.converged &= status.converged;
        self.status.max_residual = self.status.max_residual.max(status.max_residual);
        self.status.iterations = self.status.iterations.max(status.iterations);
        self.warnings.extend(warnings);
        for (correction, known) in corrections.iter_mut().zip(known_ao) {
            correction.add_assign(&known)?;
        }
        let fock_image = self.functional.kernel(&corrections)?;
        let mut fock = Vec::with_capacity(references.len());
        for (s, ((known, image), reference)) in explicit
            .iter_mut()
            .zip(fock_image)
            .zip(references)
            .enumerate()
        {
            known.add_assign(&image)?;
            let c = reference.coefficients();
            let fock_mo = c.transpose().mul(known)?.mul(c)?;
            fock.push(self.channels[s].shifted_fock(fock_mo, nonlinear_density[s].scaled_trace));
        }
        let result = Rc::new(Direction {
            density: corrections,
            fock,
            status,
        });
        self.cache.insert(key, Rc::clone(&result));
        Ok(result)
    }
}

impl<'a> StaticResponse<'a> {
    fn new(
        state: &'a mut GeneratedScfState,
        options: &'a GeneratedScfOptions,
        config: &ResponseSolverConfig,
    ) -> Result<Self> {
        if !state.scc_converged
            || state.scc_potential.molecule.cell().is_some()
            || state.magnetic_field.is_some()
            || options.magnetic_field.is_some()
        {
            return Err(missing_state("a converged real molecular reference"));
        }
        let electronic = &state.electronic_state;
        let kt = electronic
            .electronic_kt
            .filter(|&kt| kt > 0.0)
            .ok_or_else(|| missing_state("a positive electronic temperature"))?;
        let total = electronic
            .density
            .as_ref()
            .ok_or_else(|| missing_state("the total density"))?;
        let base = if state.reference_class().is_unrestricted() {
            vec![
                electronic
                    .alpha_density
                    .clone()
                    .ok_or_else(|| missing_state("the alpha density"))?,
                electronic
                    .beta_density
                    .clone()
                    .ok_or_else(|| missing_state("the beta density"))?,
            ]
        } else {
            Vec::new()
        };
        let reference = Reference::new(state, kt)?;
        let channels = reference
            .channels()
            .into_iter()
            .map(Channel::new)
            .collect::<Result<Vec<_>>>()?;
        let field = field_coupling_operators(&mut state.scc_potential, total)?;
        let zero = Matrix::zeros(state.overlap.nrows(), state.overlap.nrows());
        Ok(Self {
            functional: MolecularFunctional {
                state,
                options,
                base,
            },
            reference,
            channels,
            field,
            zero,
            config: *config,
            cache: HashMap::new(),
            status: SolveStatus {
                converged: true,
                max_residual: 0.0,
                iterations: 0,
            },
            warnings: Vec::new(),
        })
    }

    fn field_fock(&mut self, direction: &Direction, explicit: &[Matrix]) -> Result<Vec<Matrix>> {
        let mut fock = self.functional.kernel(&direction.density)?;
        for (matrix, term) in fock.iter_mut().zip(explicit) {
            matrix.add_assign(term)?;
        }
        Ok(fock)
    }
}

/// An electric response pair at fixed geometry and finite temperature.
pub(crate) struct ThermalFieldPair {
    pub axes: [usize; 2],
    pub density: Vec<Matrix>,
    pub energy_weighted_density: Matrix,
}

pub(crate) struct ThermalFieldPairs {
    pub first: [Vec<Matrix>; 3],
    pub pairs: Vec<ThermalFieldPair>,
    pub status: SolveStatus,
    pub warnings: Vec<String>,
}

/// Return the physical AO electric derivatives needed by the geometric
/// derivative of the equilibrium free energy. Unlike the shifted Fock
/// in the Fermi recurrence, the Pulay trace uses the physical, unshifted
/// Fock. At fixed S, W = S^(-1) F P for each spin channel.
pub(crate) fn field_pairs(
    state: &mut GeneratedScfState,
    options: &GeneratedScfOptions,
    config: &ResponseSolverConfig,
) -> Result<ThermalFieldPairs> {
    let electronic = &state.electronic_state;
    let missing = || missing_state("the converged densities and Fock matrices");
    let (p0, fock0) = if state.reference_class().is_unrestricted() {
        (
            vec![
                electronic.alpha_density.clone().ok_or_else(missing)?,
                electronic.beta_density.clone().ok_or_else(missing)?,
            ],
            vec![
                electronic.alpha_fock.clone().ok_or_else(missing)?,
                electronic.beta_fock.clone().ok_or_else(missing)?,
            ],
        )
    } else {
        (
            vec![electronic.density.clone().ok_or_else(missing)?],
            vec![electronic.fock.clone().ok_or_else(missing)?],
        )
    };
    let mut response = StaticResponse::new(state, options, config)?;
    let first = [
        response.direction(&[0])?,
        response.direction(&[1])?,
        response.direction(&[2])?,
    ];
    let mut fock1 = Vec::with_capacity(3);
    for (axis, direction) in first.iter().enumerate() {
        let explicit = vec![response.field[axis].clone(); p0.len()];
        fock1.push(response.field_fock(direction, &explicit)?);
    }
    let coefficients = response.reference.channels()[0].coefficients();
    let inverse_overlap = coefficients.mul(&coefficients.transpose())?;
    let mut pairs = Vec::with_capacity(6);
    for a in 0..3 {
        for b in a..3 {
            let pair = response.direction(&[a, b])?;
            let explicit = response
                .functional
                .bilinear(&first[a].density, &first[b].density)?;
            let fock2 = response.field_fock(&pair, &explicit)?;
            let mut weighted = Matrix::zeros(inverse_overlap.nrows(), inverse_overlap.ncols());
            for spin in 0..p0.len() {
                weighted.add_assign(&fock0[spin].mul(&pair.density[spin])?)?;
                weighted.add_assign(&fock1[a][spin].mul(&first[b].density[spin])?)?;
                weighted.add_assign(&fock1[b][spin].mul(&first[a].density[spin])?)?;
                weighted.add_assign(&fock2[spin].mul(&p0[spin])?)?;
            }
            let mut energy_weighted_density = inverse_overlap.mul(&weighted)?;
            energy_weighted_density.symmetrize();
            pairs.push(ThermalFieldPair {
                axes: [a, b],
                density: pair.density.clone(),
                energy_weighted_density,
            });
        }
    }
    Ok(ThermalFieldPairs {
        first: first.map(|direction| direction.density.clone()),
        pairs,
        status: response.status,
        warnings: response.warnings,
    })
}

pub(crate) fn tensor(
    state: &mut GeneratedScfState,
    options: &GeneratedScfOptions,
    rank: usize,
    config: &ResponseSolverConfig,
) -> Result<(Tensor, Vec<String>)> {
    let mut response = StaticResponse::new(state, options, config)?;
    let stride = 3usize.pow(rank as u32);
    let mut values = vec![c64::ZERO; 3 * stride];
    for i in 0..stride {
        let axes: Vec<_> = (0..rank)
            .rev()
            .map(|a| i / 3usize.pow(a as u32) % 3)
            .collect();
        let direction = response.direction(&axes)?;
        for (axis, operator) in response.field.iter().enumerate() {
            let mut dipole = 0.0;
            for density in &direction.density {
                for (x, y) in density.data().iter().zip(operator.data()) {
                    dipole -= x * y;
                }
            }
            if !dipole.is_finite() {
                return Err(GxtbError::InvalidInput(
                    "the equilibrium thermal dipole derivative is non-finite".into(),
                ));
            }
            values[axis * stride + i] = c64::new(dipole, 0.0);
        }
    }
    Ok((
        Tensor {
            values,
            status: response.status,
            count: response.cache.len(),
        },
        response.warnings,
    ))
}

/// Total AO density coefficients in the Taylor convention of `MultiIndexTable`.
/// The derivatives are evaluated at fixed temperature and spin particle counts.
pub(crate) fn field_density_series(
    state: &mut GeneratedScfState,
    options: &GeneratedScfOptions,
    order: usize,
    config: &ResponseSolverConfig,
) -> Result<(MultiIndexTable, Vec<Matrix>, ResponseReport)> {
    if !(1..=4).contains(&order) {
        return Err(missing_state(
            "an electric density series order of one through four",
        ));
    }
    let table = MultiIndexTable::new(3, order)?;
    let base = state
        .electronic_state
        .density
        .clone()
        .ok_or_else(|| missing_state("the total density"))?;
    let mut response = StaticResponse::new(state, options, config)?;
    let mut report = ResponseReport::new();
    let mut spin_coefficients = if response.functional.base.is_empty() {
        vec![vec![base.clone()]]
    } else {
        vec![response.functional.base.clone()]
    };
    let lower_end = if order == 4 {
        table.degree_range(4).start
    } else {
        table.len()
    };
    let axes = |index| {
        table
            .multi_index(index)
            .iter()
            .enumerate()
            .flat_map(|(axis, &power)| std::iter::repeat_n(axis, usize::from(power)))
            .collect::<Vec<_>>()
    };
    let mut record =
        |coefficients: &mut Vec<Vec<Matrix>>, index, axes: &[usize], direction: &Direction| {
            let factor = 1.0 / table.factorial(index);
            coefficients.push(
                direction
                    .density
                    .iter()
                    .map(|density| density.scaled(factor))
                    .collect(),
            );
            report.absorb_summary(
                SolveSummary {
                    perturbation: format!("equilibrium thermal field response {axes:?}"),
                    residual: direction.status.max_residual,
                    iterations: direction.status.iterations,
                    converged: direction.status.converged,
                },
                &[],
            );
        };
    for index in 1..lower_end {
        let axes = axes(index);
        let direction = response.direction(&axes)?;
        record(&mut spin_coefficients, index, &axes, &direction);
    }
    if order == 4 {
        let range = table.degree_range(4);
        // Compose the same static conductor Fock with all lower density
        // coefficients in one Jet. The degree-four density is left at
        // zero here. Its linear contribution is found by the thermal solve.
        let state = &response.functional.state;
        let calculator = GxtbCalculator::new(state.scc_potential.parameters.clone());
        let engine = FrozenKernelJet::new(
            &calculator,
            &state.scc_potential.molecule,
            options,
            state,
            &base,
        );
        let explicit = if response.channels.len() == 1 {
            let densities = spin_coefficients
                .iter()
                .map(|spin| spin[0].clone())
                .collect::<Vec<_>>();
            engine
                .fock_taylor_fixed_geometry(4, &densities, range.clone())?
                .into_iter()
                .map(|fock| vec![fock])
                .collect::<Vec<_>>()
        } else {
            let densities = spin_coefficients
                .iter()
                .map(|spin| [spin[0].clone(), spin[1].clone()])
                .collect::<Vec<_>>();
            engine
                .spin_fock_taylor_fixed_geometry(4, &densities, range.clone())?
                .into_iter()
                .map(Vec::from)
                .collect::<Vec<_>>()
        };
        for (index, mut explicit) in range.zip(explicit) {
            let axes = axes(index);
            for fock in &mut explicit {
                *fock = fock.scaled(table.factorial(index));
            }
            let direction = response.fourth_direction(
                axes.as_slice().try_into().expect("four field derivatives"),
                explicit,
            )?;
            record(&mut spin_coefficients, index, &axes, &direction);
        }
    }
    report.warnings = response.warnings;
    let mut coefficients = Vec::with_capacity(table.len());
    coefficients.push(base);
    for channels in spin_coefficients.into_iter().skip(1) {
        let mut channels = channels.into_iter();
        let mut total = channels.next().expect("at least one thermal spin channel");
        for density in channels {
            total.add_assign(&density)?;
        }
        coefficients.push(total);
    }
    Ok((table, coefficients, report))
}

fn missing_state(what: &str) -> GxtbError {
    GxtbError::InvalidInput(format!(
        "equilibrium thermal field response requires {what}"
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fermi_divided_differences_keep_repeated_levels_and_hole_tails() {
        let occupation = FermiFunction::Occupation;
        assert_eq!(occupation.divided([0.0; 2]), -0.25);
        assert_eq!(occupation.divided([0.0; 3]), 0.0);
        assert!((occupation.divided([0.0; 4]) - 1.0 / 48.0).abs() < 1e-16);
        assert_eq!(occupation.divided([0.0; 5]), 0.0);
        for x in [-60.0_f64, 60.0] {
            let tail = (-x.abs()).exp();
            let first = -tail / (1.0 + tail).powi(2);
            assert!((occupation.divided([x; 2]) / first - 1.0).abs() < 1e-14);
            let slope = FermiFunction::ScaledSlope {
                log_scale: log_weight(x),
            };
            assert_eq!(slope.divided([x; 1]), -1.0);
            assert!((slope.divided([x; 2]) - (0.5 * x).tanh()).abs() < 1e-14);
        }
        for x in [-60.0_f64, -1.5, 0.4, 60.0] {
            let (p, h) = fermi_pair(x);
            let tangent = (0.5 * x).tanh();
            let scaled_fourth = tangent * (3.0 * tangent * tangent - 2.0);
            let exact = p * h * scaled_fourth / 24.0;
            let slope = FermiFunction::ScaledSlope {
                log_scale: log_weight(x),
            };
            assert!((occupation.divided([x; 5]) / exact - 1.0).abs() < 1e-14);
            assert!((slope.divided([x; 4]) - scaled_fourth / 6.0).abs() < 1e-14);
        }
    }
}
