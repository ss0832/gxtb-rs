// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! The perturbative ordering follows B. J. Orr and J. F. Ward, *Mol. Phys.*
//! **20**, 513–526 (1971), [DOI](https://doi.org/10.1080/00268977100100481).
//! For quadratic response with relaxation see P. Norman et al., *J. Chem.
//! Phys.* **123**, 194103 (2005), [DOI](https://doi.org/10.1063/1.2107627).
//! This solver implements independent adiabatic switching of the incident
//! fields and the symmetric-density g-xTB model. The summed widths and the
//! two-state pole and finite-amplitude gates are documented in
//! `docs/damped-nonlinear-response.md`.
//! Causal mixed derivatives of the time-dependent mean-field density.
//!
//! Each driving field is switched on from the remote past as
//! exp(-i omega t + eta t). A set of m input legs therefore propagates at
//! sum(omega) + i m eta. This is an adiabatic line width per incident field.
//! The signs of negative input frequencies are retained. No output field
//! enters the solve: its dipole operator contracts the final density.

use std::collections::HashMap;
use std::rc::Rc;

use faer::linalg::solvers::{PartialPivLu, Solve};
use faer::{Mat, c64};

use crate::dfpt::generalized::screened::gmres;
use crate::error::{GxtbError, Result};
use crate::hessian::cpscf::{OccVirtResponsePropagator, cpscf_analytic_kernel_apply};
use crate::hessian::cpscf_uhf::ucphf_analytic_kernel_apply;
use crate::integrals::{GeneratedScfOptions, GeneratedScfState};
use crate::matrix::Matrix;
use crate::response::assembly_2np1::{SolveStatus, restricted_system, to_ao};
use crate::response::dynamic_polarizability::UnrestrictedPaired;
use crate::response::dynamic_polarizability::ensemble::thermal_propagators;
use crate::response::fifth_kernel::quadrilinear;
use crate::response::fourth_kernel::{restricted_h_trilinear, unrestricted_h_trilinear};
use crate::response::polarizability::field_coupling_operators;
use crate::response::solver_config::ResponseSolverConfig;
use crate::response::third_derivative::{
    SpinDensities, add_density_head_response, add_density_head_spin_response,
    restricted_g_bilinear, unrestricted_g_bilinear,
};

type ComplexMatrix = Mat<c64>;
type Blocks = Vec<ComplexMatrix>;

#[path = "thermal_static_nonlinear.rs"]
pub(crate) mod equilibrium;

#[derive(Clone)]
struct Direction {
    density: Blocks,
    fock: Blocks,
    // Each real energy kernel sees the symmetric AO density, including its
    // imaginary coefficient. This is a transpose, never an adjoint.
    ao: [Vec<Matrix>; 2],
}

#[derive(Clone, Copy)]
struct Pair {
    spin: usize,
    virt: usize,
    occ: usize,
    gap: f64,
    occupation_difference: f64,
}

fn zeros(props: &[OccVirtResponsePropagator]) -> Blocks {
    props
        .iter()
        .map(|p| Mat::zeros(p.num_orbitals(), p.num_orbitals()))
        .collect()
}

fn ao_components(
    props: &[OccVirtResponsePropagator],
    density: &[ComplexMatrix],
) -> Result<[Vec<Matrix>; 2]> {
    let mut parts = [Vec::new(), Vec::new()];
    for (prop, block) in props.iter().zip(density) {
        let n = prop.num_orbitals();
        let mut re = Matrix::zeros(n, n);
        let mut im = Matrix::zeros(n, n);
        for i in 0..n {
            for j in 0..n {
                let value = (block[(i, j)] + block[(j, i)]) * 0.5;
                re[(i, j)] = value.re;
                im[(i, j)] = value.im;
            }
        }
        parts[0].push(to_ao(prop, &re)?);
        parts[1].push(to_ao(prop, &im)?);
    }
    Ok(parts)
}

fn spins(m: &[Matrix]) -> SpinDensities<'_> {
    SpinDensities {
        alpha: &m[0],
        beta: &m[1],
    }
}

fn total(blocks: &[Matrix]) -> Result<Matrix> {
    let mut out = blocks[0].clone();
    for block in &blocks[1..] {
        out.add_assign(block)?;
    }
    Ok(out)
}

/// AO derivatives of the self-consistent Fock operator.
trait DensityFunctional {
    fn kernel(&mut self, x: &[Matrix]) -> Result<Vec<Matrix>>;
    fn bilinear(&self, x: &[Matrix], y: &[Matrix]) -> Result<Vec<Matrix>>;
    fn trilinear(&self, x: &[Matrix], y: &[Matrix], z: &[Matrix]) -> Result<Vec<Matrix>>;
    /// Needed only by a fourth-order density, which the restoring leg asks for.
    fn quadrilinear(&self, _directions: [&[Matrix]; 4]) -> Result<Vec<Matrix>> {
        Err(GxtbError::InvalidInput(
            "This density functional carries no fifth energy derivative".into(),
        ))
    }
}

/// An additive functional of the total density, entering with an
/// infinitesimal strength `λ`. The mixed density derivatives with one `λ` leg
/// give the first-order change of the driven dipole.
pub(crate) trait AdditivePotential {
    /// `∂^k V/∂P^k` contracted with `k ≤ 3` total densities, where `V` is the
    /// AO potential of the functional.
    fn potential(&self, directions: &[&Matrix]) -> Result<Matrix>;
}

/// Largest number of response pairs for which an additive correction factors
/// the paired operator instead of iterating.
const DENSE_PAIR_LIMIT: usize = 400;

/// The axis label of the static `λ` leg.
const ADDITIVE_LEG: usize = 3;

/// Every partition of the legs in `mask` into nonempty blocks.
fn partitions(mask: usize) -> Vec<Vec<usize>> {
    if mask == 0 {
        return vec![Vec::new()];
    }
    let first = mask & mask.wrapping_neg();
    let rest = mask ^ first;
    let mut out = Vec::new();
    // Choose the block of the first leg, then partition what is left.
    let mut subset = rest;
    loop {
        for mut tail in partitions(rest ^ subset) {
            tail.push(first | subset);
            out.push(tail);
        }
        if subset == 0 {
            return out;
        }
        subset = (subset - 1) & rest;
    }
}

struct MolecularFunctional<'a> {
    state: &'a mut GeneratedScfState,
    options: &'a GeneratedScfOptions,
    base: Vec<Matrix>,
}

struct Equations<F> {
    functional: F,
    props: Vec<OccVirtResponsePropagator>,
    fields: Vec<[Matrix; 3]>,
    projector_occupation: Option<f64>,
}

pub(crate) fn is_thermal(state: &GeneratedScfState) -> bool {
    state
        .electronic_state
        .electronic_kt
        .is_some_and(|kt| kt > 0.0)
}

impl<'a> Equations<MolecularFunctional<'a>> {
    fn new(state: &'a mut GeneratedScfState, options: &'a GeneratedScfOptions) -> Result<Self> {
        if !state.scc_converged
            || state.magnetic_field.is_some()
            || options.magnetic_field.is_some()
        {
            return Err(GxtbError::InvalidInput(
                "Damped nonlinear response requires a converged real collinear reference".into(),
            ));
        }
        let total_density = state.electronic_state.density.as_ref().ok_or_else(|| {
            GxtbError::InvalidInput("Damped response requires the converged density".into())
        })?;
        let operators = field_coupling_operators(&mut state.scc_potential, total_density)?;
        let electronic = &state.electronic_state;
        let (props, base, projector_occupation) = if let Some(kt) =
            electronic.electronic_kt.filter(|&kt| kt > 0.0)
        {
            let base = if state.reference_class().is_unrestricted() {
                let missing_spin = || {
                    GxtbError::InvalidInput(
                        "Damped ensemble response requires both converged spin densities".into(),
                    )
                };
                vec![
                    electronic
                        .alpha_density
                        .as_ref()
                        .ok_or_else(missing_spin)?
                        .clone(),
                    electronic
                        .beta_density
                        .as_ref()
                        .ok_or_else(missing_spin)?
                        .clone(),
                ]
            } else {
                Vec::new()
            };
            (thermal_propagators(state, kt)?, base, None)
        } else if state.reference_class().is_unrestricted() {
            let paired = UnrestrictedPaired::from_state(state)?;
            (
                vec![paired.system.alpha, paired.system.beta],
                Vec::from(paired.base),
                Some(1.0),
            )
        } else {
            (vec![restricted_system(state)?.0], Vec::new(), Some(2.0))
        };
        let mut fields = Vec::new();
        for p in &props {
            fields.push([
                p.fock_to_mo(&operators[0])?,
                p.fock_to_mo(&operators[1])?,
                p.fock_to_mo(&operators[2])?,
            ]);
        }
        Ok(Self {
            functional: MolecularFunctional {
                state,
                options,
                base,
            },
            props,
            fields,
            projector_occupation,
        })
    }
}

impl DensityFunctional for MolecularFunctional<'_> {
    fn kernel(&mut self, x: &[Matrix]) -> Result<Vec<Matrix>> {
        let state = &self.state.electronic_state;
        let potential = &mut self.state.scc_potential;
        if self.base.is_empty() {
            Ok(vec![cpscf_analytic_kernel_apply(
                state,
                potential,
                self.options,
                &x[0],
            )?])
        } else {
            let (a, b) = ucphf_analytic_kernel_apply(
                state,
                potential,
                self.options,
                &self.base[0],
                &self.base[1],
                &x[0],
                &x[1],
            )?;
            Ok(vec![a, b])
        }
    }

    fn bilinear(&self, x: &[Matrix], y: &[Matrix]) -> Result<Vec<Matrix>> {
        let state = &self.state.electronic_state;
        let potential = &self.state.scc_potential;
        if self.base.is_empty() {
            Ok(vec![restricted_g_bilinear(
                state,
                potential,
                self.options,
                &x[0],
                &y[0],
            )?])
        } else {
            let (a, b) = unrestricted_g_bilinear(
                state,
                potential,
                self.options,
                spins(&self.base),
                spins(x),
                spins(y),
            )?;
            Ok(vec![a, b])
        }
    }

    fn trilinear(&self, x: &[Matrix], y: &[Matrix], z: &[Matrix]) -> Result<Vec<Matrix>> {
        let state = &self.state.electronic_state;
        let potential = &self.state.scc_potential;
        if self.base.is_empty() {
            return Ok(vec![restricted_h_trilinear(
                state,
                potential,
                self.options,
                &x[0],
                &y[0],
                &z[0],
            )?]);
        }
        unrestricted_h_trilinear(
            state,
            potential,
            self.options,
            spins(&self.base),
            [spins(x), spins(y), spins(z)],
        )
        .map(Vec::from)
    }

    fn quadrilinear(&self, directions: [&[Matrix]; 4]) -> Result<Vec<Matrix>> {
        let state = &self.state.electronic_state;
        let potential = &self.state.scc_potential;
        // g-xTB itself reads the total density at this order; the density head
        // of an NN model also reads the spin densities.
        let [x, y, z, w] = directions.map(total);
        let kernel = quadrilinear(state, potential, self.options, [&x?, &y?, &z?, &w?])?;
        if self.base.is_empty() {
            let mut kernel = kernel;
            let blocks = directions.map(|d| &d[0]);
            add_density_head_response(state, potential, &blocks, &mut kernel)?;
            return Ok(vec![kernel]);
        }
        let (mut alpha, mut beta) = (kernel.clone(), kernel);
        add_density_head_spin_response(
            potential,
            spins(&self.base),
            &directions.map(spins),
            &mut alpha,
            &mut beta,
        )?;
        Ok(vec![alpha, beta])
    }
}

impl<F: DensityFunctional> Equations<F> {
    fn add_mo(&self, out: &mut [ComplexMatrix], ao: &[Matrix], n_imaginary: usize) -> Result<()> {
        let factor = [c64::ONE, c64::I, -c64::ONE, -c64::I][n_imaginary % 4];
        for ((dest, p), a) in out.iter_mut().zip(&self.props).zip(ao) {
            let mo = p.fock_to_mo(a)?;
            for i in 0..mo.nrows() {
                for j in 0..mo.ncols() {
                    dest[(i, j)] += factor * mo[(i, j)];
                }
            }
        }
        Ok(())
    }

    fn add_linear(&mut self, out: &mut [ComplexMatrix], parts: &[Vec<Matrix>; 2]) -> Result<()> {
        for (im, ao) in parts.iter().enumerate() {
            let k = self.functional.kernel(ao)?;
            self.add_mo(out, &k, im)?;
        }
        Ok(())
    }
}

/// Occupied-virtual part of (z - [F0, .] - [K[.], P0]) P = B.
/// Eliminating v=(P_ai-P_ia)/2 leaves a complex symmetric paired
/// response operator for u=(P_ai+P_ia)/2.
struct Resolvent {
    pairs: Vec<Pair>,
    /// The paired operator of a dense solve. `None` selects the iteration.
    stiffness: Option<Matrix>,
    factors: HashMap<(u64, u64), PartialPivLu<c64>>,
    count: usize,
    iterations: usize,
    residual: f64,
}

impl Resolvent {
    #[cfg(test)]
    fn new<F: DensityFunctional>(eq: &mut Equations<F>) -> Result<Self> {
        let mut resolvent = Self::pairs(eq)?;
        if eq.projector_occupation.is_some() {
            resolvent.build_stiffness(eq)?;
        }
        Ok(resolvent)
    }

    /// The response pairs without a factorizable operator, which selects the
    /// iterative solver.
    fn pairs<F>(eq: &Equations<F>) -> Result<Self> {
        let mut pairs = Vec::new();
        if eq.projector_occupation.is_none() {
            for (spin, p) in eq.props.iter().enumerate() {
                for a in 0..p.num_orbitals() {
                    for i in 0..a {
                        let occupation_difference = p.occupations[i] - p.occupations[a];
                        if occupation_difference == 0.0 {
                            continue;
                        }
                        let gap = p.orbital_energies[a] - p.orbital_energies[i];
                        if !(occupation_difference.is_finite()
                            && occupation_difference > 0.0
                            && gap.is_finite()
                            && gap >= 0.0)
                        {
                            return Err(GxtbError::InvalidInput(
                                "Damped ensemble response requires ordered energies and monotone occupations".into(),
                            ));
                        }
                        pairs.push(Pair {
                            spin,
                            virt: a,
                            occ: i,
                            gap,
                            occupation_difference,
                        });
                    }
                }
            }
        } else {
            for (spin, p) in eq.props.iter().enumerate() {
                for &a in p.virtuals() {
                    for &i in p.occupied() {
                        let gap = p.orbital_energies[a] - p.orbital_energies[i];
                        if !gap.is_finite() || gap <= 0.0 {
                            return Err(GxtbError::InvalidInput(format!(
                                "Damped paired response needs a positive occupied-virtual gap, got {gap}"
                            )));
                        }
                        pairs.push(Pair {
                            spin,
                            virt: a,
                            occ: i,
                            gap,
                            occupation_difference: p.occupations[i],
                        });
                    }
                }
            }
        }
        Ok(Self {
            pairs,
            stiffness: None,
            factors: HashMap::new(),
            count: 0,
            iterations: 0,
            residual: 0.0,
        })
    }

    fn build_stiffness<F: DensityFunctional>(&mut self, eq: &mut Equations<F>) -> Result<()> {
        let pairs = &self.pairs;
        let mut stiffness = Matrix::zeros(pairs.len(), pairs.len());
        for (col, p) in pairs.iter().enumerate() {
            let mut unit = zeros(&eq.props);
            unit[p.spin][(p.virt, p.occ)] = c64::ONE;
            unit[p.spin][(p.occ, p.virt)] = c64::ONE;
            let ao = ao_components(&eq.props, &unit)?;
            let k = eq.functional.kernel(&ao[0])?;
            let mo: Vec<_> = eq
                .props
                .iter()
                .zip(&k)
                .map(|(prop, k)| prop.fock_to_mo(k))
                .collect::<Result<_>>()?;
            for (row, q) in pairs.iter().enumerate() {
                stiffness[(row, col)] = q.occupation_difference * mo[q.spin][(q.virt, q.occ)];
            }
            stiffness[(col, col)] += p.gap;
        }
        self.stiffness = Some(stiffness);
        Ok(())
    }

    fn solve(
        &mut self,
        density: &mut [ComplexMatrix],
        source: &[ComplexMatrix],
        z: c64,
    ) -> Result<()> {
        let n = self.pairs.len();
        if n == 0 {
            return Ok(());
        }
        let stiffness = self.stiffness.as_ref().ok_or_else(|| {
            GxtbError::InvalidInput("The dense response operator was not built".into())
        })?;
        let mut rhs = Mat::zeros(n, 1);
        let mut even = Vec::with_capacity(n);
        for (j, p) in self.pairs.iter().enumerate() {
            let b = source[p.spin][(p.virt, p.occ)];
            let c = source[p.spin][(p.occ, p.virt)];
            even.push((b + c) * 0.5);
            rhs[(j, 0)] = -(b - c) * 0.5 - z / p.gap * even[j];
        }
        let matrix_element = |i: usize, j: usize| {
            let real = c64::new(stiffness[(i, j)], 0.0);
            if i == j {
                real - z * z / self.pairs[i].gap
            } else {
                real
            }
        };
        let factor = self
            .factors
            .entry((z.re.to_bits(), z.im.to_bits()))
            .or_insert_with(|| Mat::from_fn(n, n, matrix_element).partial_piv_lu());
        let u = factor.solve(&rhs);
        let mut residual = 0.0;
        let mut scale = 0.0;
        for (i, p) in self.pairs.iter().enumerate() {
            let r = (0..n)
                .map(|j| matrix_element(i, j) * u[(j, 0)])
                .sum::<c64>()
                - rhs[(i, 0)];
            residual += r.norm_sqr();
            scale += rhs[(i, 0)].norm_sqr();
            let v = (z * u[(i, 0)] - even[i]) / p.gap;
            density[p.spin][(p.virt, p.occ)] = u[(i, 0)] + v;
            density[p.spin][(p.occ, p.virt)] = u[(i, 0)] - v;
        }
        let error = if scale == 0.0 {
            residual.sqrt()
        } else {
            (residual / scale).sqrt()
        };
        if !error.is_finite() {
            return Err(GxtbError::InvalidInput(
                "The complex response solve has a non-finite residual".into(),
            ));
        }
        self.count += 1;
        self.residual = self.residual.max(error);
        Ok(())
    }

    fn ensemble_kernel<F: DensityFunctional>(
        &self,
        eq: &mut Equations<F>,
        even: &[c64],
    ) -> Result<Vec<c64>> {
        let mut density = zeros(&eq.props);
        for (value, p) in even.iter().zip(&self.pairs) {
            density[p.spin][(p.virt, p.occ)] = *value;
            density[p.spin][(p.occ, p.virt)] = *value;
        }
        let ao = ao_components(&eq.props, &density)?;
        let mut fock = zeros(&eq.props);
        eq.add_linear(&mut fock, &ao)?;
        Ok(self
            .pairs
            .iter()
            .map(|p| p.occupation_difference * fock[p.spin][(p.virt, p.occ)])
            .collect())
    }

    fn solve_ensemble<F: DensityFunctional>(
        &mut self,
        eq: &mut Equations<F>,
        density: &mut [ComplexMatrix],
        source: &[ComplexMatrix],
        z: c64,
        config: &ResponseSolverConfig,
    ) -> Result<()> {
        let mut even = Vec::with_capacity(self.pairs.len());
        let mut odd = Vec::with_capacity(self.pairs.len());
        let mut diagonal = Vec::with_capacity(self.pairs.len());
        let mut kernel_weight = Vec::with_capacity(self.pairs.len());
        let mut rhs = Vec::with_capacity(self.pairs.len());
        let mut maximum_residual_gain = 0.0_f64;
        let mut source_norm = 0.0_f64;
        let z_norm = z.norm();
        for p in &self.pairs {
            let b = source[p.spin][(p.virt, p.occ)];
            let c = source[p.spin][(p.occ, p.virt)];
            let be = (b + c) * 0.5;
            let bo = (b - c) * 0.5;
            even.push(be);
            odd.push(bo);
            source_norm = source_norm.hypot(be.norm()).hypot(bo.norm());
            let frequency_scale = p.gap.max(z_norm);
            if z.im == 0.0 {
                // Divide the eliminated equation by max(Δ, |z|), never by
                // its free diagonal. A bare pole can lie off the coupled
                // spectrum even when that diagonal vanishes exactly.
                let gap = p.gap / frequency_scale;
                let frequency = z.re / frequency_scale;
                diagonal.push(c64::new(
                    (gap - frequency) * (gap + frequency) * frequency_scale,
                    0.0,
                ));
                kernel_weight.push(c64::new(gap, 0.0));
                rhs.push(-gap * bo - frequency * be);
                maximum_residual_gain = 1.0;
            } else {
                // Strictly positive width keeps the free diagonal invertible.
                let free = p.gap * p.gap - z * z;
                diagonal.push(c64::ONE);
                kernel_weight.push(p.gap / free);
                rhs.push((-p.gap * bo - z * be) / free);
                maximum_residual_gain = maximum_residual_gain.max(free.norm() / frequency_scale);
            }
        }
        let solution = if rhs.iter().all(|&v| v == c64::ZERO) {
            rhs
        } else {
            let restart = 24.min(rhs.len());
            let rhs_norm = rhs
                .iter()
                .fold(0.0_f64, |norm, value| norm.hypot(value.norm()));
            // Recovering the odd component satisfies one of the two original
            // equations. The residual in the other is the GMRES residual
            // times the recorded row gain. Convert the requested relative
            // tolerance using that bound and the RHS norms.
            let residual_conversion = (maximum_residual_gain * rhs_norm / source_norm).max(1.0);
            if !residual_conversion.is_finite() {
                return Err(GxtbError::InvalidInput(
                    "The damped ensemble response residual scaling is non-finite".into(),
                ));
            }
            let gmres_config = ResponseSolverConfig {
                tolerance: config.tolerance / residual_conversion,
                accept_residual: config.accept_residual / residual_conversion,
                ..*config
            };
            let mut action = |vector: &[c64]| {
                let kernel = self.ensemble_kernel(eq, vector)?;
                Ok(vector
                    .iter()
                    .zip(&diagonal)
                    .zip(kernel_weight.iter().zip(kernel))
                    .map(|((&u, &free), (&weight, k))| free * u + weight * k)
                    .collect())
            };
            let (response, _, iterations) = gmres(&rhs, &gmres_config, restart, &mut action)?;
            self.iterations = self.iterations.max(iterations);
            response
        };
        let kernel = self.ensemble_kernel(eq, &solution)?;
        let mut residual = 0.0;
        let mut norm = 0.0;
        for (row, p) in self.pairs.iter().enumerate() {
            let u = solution[row];
            let shifted_odd = odd[row] + p.gap * u + kernel[row];
            let v = if p.gap > z_norm {
                (z * u - even[row]) / p.gap
            } else {
                shifted_odd / z
            };
            residual +=
                (z * u - p.gap * v - even[row]).norm_sqr() + (z * v - shifted_odd).norm_sqr();
            norm += even[row].norm_sqr() + odd[row].norm_sqr();
            density[p.spin][(p.virt, p.occ)] = u + v;
            density[p.spin][(p.occ, p.virt)] = u - v;
        }
        let error = if norm == 0.0 {
            residual.sqrt()
        } else {
            (residual / norm).sqrt()
        };
        if !error.is_finite() {
            return Err(GxtbError::InvalidInput(
                "The damped ensemble response has a non-finite residual".into(),
            ));
        }
        self.count += 1;
        self.residual = self.residual.max(error);
        Ok(())
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
struct Leg {
    axis: usize,
    omega_bits: u64,
}

impl Leg {
    fn new(axis: usize, omega: f64) -> Self {
        Self {
            axis,
            omega_bits: if omega == 0.0 { 0 } else { omega.to_bits() },
        }
    }
    fn omega(self) -> f64 {
        f64::from_bits(self.omega_bits)
    }
}

struct Response<'v, F> {
    equations: Equations<F>,
    additive: Option<&'v dyn AdditivePotential>,
    propagator: Resolvent,
    eta: f64,
    config: ResponseSolverConfig,
    cache: HashMap<Vec<Leg>, Rc<Direction>>,
}

/// Smallest detuning (Eh) for which a fourth-order equal-occupation element
/// is taken from its commutator equation.
const MINIMUM_DETUNING: f64 = 1.0e-3;

/// Occupation differences below this count as equal in the fourth-order
/// expansion, where a second-order density can be the only numerator.
const FOURTH_ORDER_DEGENERACY: f64 = 1.0e-9;

/// The fixed eigenvalues of the collisionless density give its equal-
/// occupation blocks without dividing by a frequency. For an occupation
/// `f` with projector `A`, set `Q = 1 − A`. Since `P − fI` has nullity
/// `rank(A)`, its Schur complement in the complementary block vanishes:
/// `A(P − fI)A = APQ [Q(P − fI)Q]⁻¹ QPA`. Expand through fourth order.
/// Divide first-order densities by an occupation difference where one is
/// present. Each first-order transition is proportional to that difference.
fn equal_population(
    orbitals: &OccVirtResponsePropagator,
    subsets: &[Rc<Direction>],
    all: usize,
    [spin, i, j]: [usize; 3],
) -> c64 {
    let occupation = orbitals.occupations[i];
    let from = |mask: usize| &subsets[mask - 1].density[spin];
    let ratio = |element: c64, difference: f64| {
        c64::new(element.re / difference, element.im / difference)
    };
    let tolerance = if all == 15 { FOURTH_ORDER_DEGENERACY } else { 0.0 };
    let others: Vec<(usize, f64)> = orbitals
        .occupations
        .iter()
        .enumerate()
        .map(|(k, &other)| (k, other - occupation))
        .filter(|(_, difference)| difference.abs() > tolerance)
        .collect();
    let mut value = c64::ZERO;
    for &(k, difference) in &others {
        for left in 1..all {
            let right = all ^ left;
            let a = from(left)[(i, k)];
            let b = from(right)[(k, j)];
            value += if left.is_power_of_two() {
                ratio(a, difference) * b
            } else {
                a * ratio(b, difference)
            };
        }
    }
    if all == 3 {
        return value;
    }
    // −Σ a_ik b_kl c_lj / (d_k d_l) over the ordered three-block partitions.
    for a in 1..all {
        let rest = all ^ a;
        let mut c = (rest - 1) & rest;
        while c != 0 {
            let b = rest ^ c;
            for &(k, dk) in &others {
                let left = ratio(from(a)[(i, k)], dk);
                for &(l, dl) in &others {
                    value -= left * from(b)[(k, l)] * ratio(from(c)[(l, j)], dl);
                }
            }
            c = (c - 1) & rest;
        }
    }
    if all == 7 {
        return value;
    }
    // +Σ a_ik b_kl c_lm d_mj / (d_k d_l d_m) over the ordered single legs.
    for a in 0..4 {
        for b in (0..4).filter(|&b| b != a) {
            for c in (0..4).filter(|&c| c != a && c != b) {
                let d = 6 - a - b - c;
                let [a, b, c, d] = [a, b, c, d].map(|slot| from(1 << slot));
                for &(k, dk) in &others {
                    let left = ratio(a[(i, k)], dk);
                    for &(l, dl) in &others {
                        let middle = left * ratio(b[(k, l)], dl);
                        for &(m, dm) in &others {
                            value += middle * c[(l, m)] * ratio(d[(m, j)], dm);
                        }
                    }
                }
            }
        }
    }
    value
}

impl<F: DensityFunctional> Response<'_, F> {
    fn direction(&mut self, legs: &[Leg]) -> Result<Rc<Direction>> {
        let mut key = legs.to_vec();
        key.sort_unstable();
        if let Some(hit) = self.cache.get(&key) {
            return Ok(Rc::clone(hit));
        }
        let all = (1usize << key.len()) - 1;
        let mut subsets = Vec::new();
        for mask in 1..all {
            let subset: Vec<_> = key
                .iter()
                .enumerate()
                .filter_map(|(slot, &leg)| (mask & (1 << slot) != 0).then_some(leg))
                .collect();
            subsets.push(self.direction(&subset)?);
        }
        let eq = &mut self.equations;
        let mut density = zeros(&eq.props);
        let mut source = zeros(&eq.props);
        let mut fock = zeros(&eq.props);
        let additive_slot = key.iter().position(|leg| leg.axis == ADDITIVE_LEG);
        if let Some(slot) = additive_slot {
            let potential = self.additive.ok_or_else(|| {
                GxtbError::InvalidInput("The additive response leg carries no potential".into())
            })?;
            for blocks in partitions(all ^ (1 << slot)) {
                // Each block density has a real and an imaginary AO part.
                for parts in 0..1_usize << blocks.len() {
                    let densities = blocks
                        .iter()
                        .enumerate()
                        .map(|(i, &block)| total(&subsets[block - 1].ao[parts >> i & 1]))
                        .collect::<Result<Vec<_>>>()?;
                    let term = potential.potential(&densities.iter().collect::<Vec<_>>())?;
                    let spins = vec![term; eq.props.len()];
                    eq.add_mo(&mut fock, &spins, parts.count_ones() as usize)?;
                }
            }
        } else if key.len() == 1 {
            for (block, field) in fock.iter_mut().zip(&eq.fields) {
                *block = Mat::from_fn(block.nrows(), block.ncols(), |i, j| {
                    c64::new(field[key[0].axis][(i, j)], 0.0)
                });
            }
        }
        for mask in 1..all {
            let complement = all ^ mask;
            let left = &subsets[mask - 1];
            let right = &subsets[complement - 1];
            for s in 0..eq.props.len() {
                if eq.projector_occupation.is_some() {
                    density[s] += &left.density[s] * &right.density[s];
                }
                let f = &left.fock[s];
                let p = &right.density[s];
                source[s] += f * p - p * f;
            }
            if mask < complement {
                // Each unordered bipartition occurs once in the mixed
                // derivative of F[P]. Each ordered product occurs above.
                for (i, x) in left.ao.iter().enumerate() {
                    for (j, y) in right.ao.iter().enumerate() {
                        let g = eq.functional.bilinear(x, y)?;
                        eq.add_mo(&mut fock, &g, i + j)?;
                    }
                }
            }
        }
        if key.len() == 3 {
            for (i, x) in subsets[0].ao.iter().enumerate() {
                for (j, y) in subsets[1].ao.iter().enumerate() {
                    for (k, z) in subsets[3].ao.iter().enumerate() {
                        let h = eq.functional.trilinear(x, y, z)?;
                        eq.add_mo(&mut fock, &h, i + j + k)?;
                    }
                }
            }
        }
        if key.len() == 4 {
            for blocks in partitions(all) {
                if blocks.len() < 3 {
                    continue;
                }
                for parts in 0..1_usize << blocks.len() {
                    let ao: Vec<&[Matrix]> = blocks
                        .iter()
                        .enumerate()
                        .map(|(i, &block)| subsets[block - 1].ao[parts >> i & 1].as_slice())
                        .collect();
                    let term = match *ao.as_slice() {
                        [x, y, z] => eq.functional.trilinear(x, y, z)?,
                        [x, y, z, w] => eq.functional.quadrilinear([x, y, z, w])?,
                        _ => unreachable!("four legs form at most four blocks"),
                    };
                    eq.add_mo(&mut fock, &term, parts.count_ones() as usize)?;
                }
            }
        }
        // The additive functional is static and carries no line width.
        let driven = key.len() - usize::from(additive_slot.is_some());
        let z = c64::new(
            key.iter().map(|l| l.omega()).sum(),
            driven as f64 * self.eta,
        );
        // Equal-occupation blocks are independent of [dF, P0]. The scaled
        // projector applies at integer occupation. At fractional occupation
        // use the damped commutator or the lossless fixed-spectrum identity.
        for (s, ((p, block), spin_source)) in
            eq.props.iter().zip(&mut density).zip(&source).enumerate()
        {
            for i in 0..block.nrows() {
                for j in 0..block.ncols() {
                    if let Some(occupation) = eq.projector_occupation {
                        let divisor = occupation - p.occupations[i] - p.occupations[j];
                        if divisor == 0.0 {
                            block[(i, j)] = c64::ZERO;
                        } else {
                            block[(i, j)] /= divisor;
                        }
                    } else if p.occupations[i] == p.occupations[j] && !subsets.is_empty() {
                        let gap = p.orbital_energies[i] - p.orbital_energies[j];
                        let detuning = z - gap;
                        // A fourth-order element divides products of
                        // higher-order densities by occupation differences.
                        // The commutator is the better conditioned form away
                        // from its own pole.
                        let commutator = self.eta != 0.0
                            || (key.len() == 4 && detuning.norm() > MINIMUM_DETUNING);
                        block[(i, j)] = if commutator {
                            spin_source[(i, j)] / detuning
                        } else {
                            equal_population(p, &subsets, all, [s, i, j])
                        };
                    }
                }
            }
        }
        let known = ao_components(&eq.props, &density)?;
        let mut known_fock = fock.clone();
        eq.add_linear(&mut known_fock, &known)?;
        for (s, p) in eq.props.iter().enumerate() {
            for i in 0..p.num_orbitals() {
                for j in 0..p.num_orbitals() {
                    source[s][(i, j)] +=
                        known_fock[s][(i, j)] * (p.occupations[j] - p.occupations[i]);
                }
            }
        }
        if self.propagator.stiffness.is_some() {
            self.propagator.solve(&mut density, &source, z)?;
        } else {
            self.propagator
                .solve_ensemble(eq, &mut density, &source, z, &self.config)?;
        }
        let ao = ao_components(&eq.props, &density)?;
        eq.add_linear(&mut fock, &ao)?;
        let result = Rc::new(Direction { density, fock, ao });
        self.cache.insert(key, Rc::clone(&result));
        Ok(result)
    }

    fn dipole(&self, direction: &Direction, axis: usize) -> c64 {
        let mut value = c64::new(0.0, 0.0);
        for (fields, p) in self.equations.fields.iter().zip(&direction.density) {
            for i in 0..p.nrows() {
                for j in 0..p.ncols() {
                    value -= fields[axis][(i, j)] * p[(j, i)];
                }
            }
        }
        value
    }
}

pub(crate) struct Tensor {
    /// The output axis is outermost. Input axes follow in caller order.
    pub values: Vec<c64>,
    pub status: SolveStatus,
    pub count: usize,
}

pub(crate) fn tensor(
    state: &mut GeneratedScfState,
    options: &GeneratedScfOptions,
    frequencies: &[f64],
    damping: f64,
    config: &ResponseSolverConfig,
) -> Result<Tensor> {
    let mut tensors = driven_tensors(state, options, &[frequencies], damping, None, config)?;
    Ok(tensors.remove(0))
}

/// The driven dipole tensor of each frequency set, or with `additive` its
/// first-order change under that functional. The functional leg is static and
/// lossless. It keeps the occupations of the ensemble, like every other leg.
pub(crate) fn driven_tensors(
    state: &mut GeneratedScfState,
    options: &GeneratedScfOptions,
    frequency_sets: &[&[f64]],
    damping: f64,
    additive: Option<&dyn AdditivePotential>,
    config: &ResponseSolverConfig,
) -> Result<Vec<Tensor>> {
    let mut equations = Equations::new(state, options)?;
    let mut propagator = Resolvent::pairs(&equations)?;
    if equations.projector_occupation.is_some() {
        if let Some(pair) = propagator
            .pairs
            .iter()
            .find(|pair| pair.gap < config.min_denominator)
        {
            return Err(GxtbError::InvalidInput(format!(
                "The damped response occupied-virtual gap {} Eh is below the configured minimum {} Eh",
                pair.gap, config.min_denominator
            )));
        }
        // One kernel application per pair and a cubic factorization cost more
        // than the few iterative solves of an additive correction.
        if additive.is_none() || propagator.pairs.len() <= DENSE_PAIR_LIMIT {
            propagator.build_stiffness(&mut equations)?;
        }
    }
    let mut response = Response {
        equations,
        additive,
        propagator,
        eta: damping,
        config: *config,
        cache: HashMap::new(),
    };
    let mut tensors = Vec::with_capacity(frequency_sets.len());
    for frequencies in frequency_sets {
        let stride = 3usize.pow(frequencies.len() as u32);
        let mut values = vec![c64::new(0.0, 0.0); 3 * stride];
        for index in 0..stride {
            let mut axes = index;
            let mut legs = Vec::new();
            for &omega in frequencies.iter().rev() {
                legs.push(Leg::new(axes % 3, omega));
                axes /= 3;
            }
            if additive.is_some() {
                legs.push(Leg::new(ADDITIVE_LEG, 0.0));
            }
            let direction = response.direction(&legs)?;
            for axis in 0..3 {
                values[axis * stride + index] = response.dipole(&direction, axis);
            }
        }
        let prop = &mut response.propagator;
        if prop.residual > config.accept_residual {
            return Err(GxtbError::InvalidInput(format!(
                "The complex response relative residual {:.3e} exceeds the acceptance threshold {:.3e}",
                prop.residual, config.accept_residual
            )));
        }
        tensors.push(Tensor {
            values,
            count: std::mem::take(&mut prop.count),
            status: SolveStatus {
                converged: prop.residual <= config.tolerance,
                max_residual: prop.residual,
                iterations: prop.iterations,
            },
        });
        // Only the static additive leg is shared between frequency sets.
        prop.factors.clear();
        response
            .cache
            .retain(|legs, _| legs.iter().all(|leg| leg.axis == ADDITIVE_LEG));
    }
    Ok(tensors)
}

/// The real and imaginary total AO densities of one mixed direction of
/// `(axis, frequency)` field legs.
#[cfg(test)]
pub(crate) fn driven_density(
    state: &mut GeneratedScfState,
    options: &GeneratedScfOptions,
    legs: &[(usize, f64)],
    config: &ResponseSolverConfig,
) -> Result<[Matrix; 2]> {
    let mut equations = Equations::new(state, options)?;
    let propagator = Resolvent::new(&mut equations)?;
    let mut response = Response {
        equations,
        additive: None,
        propagator,
        eta: 0.0,
        config: *config,
        cache: HashMap::new(),
    };
    let legs: Vec<_> = legs.iter().map(|&(axis, omega)| Leg::new(axis, omega)).collect();
    let direction = response.direction(&legs)?;
    Ok([total(&direction.ao[0])?, total(&direction.ao[1])?])
}

/// Compare complex Cartesian components in a common norm. All overall
/// permutations are reported as dispersion at finite linewidth.
pub(crate) struct Symmetry {
    pub dispersion: f64,
    pub intrinsic: f64,
    pub intrinsic_count: usize,
    pub overall: f64,
    pub overall_count: usize,
}

pub(crate) fn symmetry(values: &[c64], frequencies: &[f64]) -> Symmetry {
    let rank = frequencies.len();
    let weight: Vec<_> = (0..rank)
        .map(|i| 3usize.pow((rank - i - 1) as u32))
        .collect();
    let norm = values.iter().map(|v| v.norm()).fold(0.0, f64::max);
    let mut result = Symmetry {
        dispersion: 0.0,
        intrinsic: 0.0,
        intrinsic_count: 0,
        overall: 0.0,
        overall_count: 0,
    };
    for (index, &value) in values.iter().enumerate() {
        let axes: Vec<_> = weight.iter().map(|w| index / w % 3).collect();
        let mut family = axes.clone();
        family.sort_unstable();
        for (other, v) in values.iter().enumerate().skip(index + 1) {
            let mut labels: Vec<_> = weight.iter().map(|w| other / w % 3).collect();
            labels.sort_unstable();
            if labels == family {
                result.dispersion = result.dispersion.max((value - v).norm());
            }
        }
        for i in 0..rank {
            for j in i + 1..rank {
                if frequencies[i] != frequencies[j] {
                    continue;
                }
                let to = index - axes[i] * weight[i] - axes[j] * weight[j]
                    + axes[j] * weight[i]
                    + axes[i] * weight[j];
                let residual = (value - values[to]).norm();
                if i == 0 {
                    result.overall = result.overall.max(residual);
                    result.overall_count += 1
                } else {
                    result.intrinsic = result.intrinsic.max(residual);
                    result.intrinsic_count += 1
                }
            }
        }
    }
    if norm > 0.0 {
        result.dispersion /= norm;
        result.intrinsic /= norm;
        result.overall /= norm;
    }
    result
}

#[cfg(test)]
#[path = "damped_nonlinear_tests.rs"]
mod molecular_tests;

#[cfg(test)]
mod tests {
    use super::*;

    struct Noninteracting;

    impl DensityFunctional for Noninteracting {
        fn kernel(&mut self, density: &[Matrix]) -> Result<Vec<Matrix>> {
            Ok(vec![Matrix::zeros(density[0].nrows(), density[0].ncols())])
        }
        fn bilinear(&self, density: &[Matrix], _: &[Matrix]) -> Result<Vec<Matrix>> {
            Ok(vec![Matrix::zeros(density[0].nrows(), density[0].ncols())])
        }
        fn trilinear(&self, density: &[Matrix], _: &[Matrix], _: &[Matrix]) -> Result<Vec<Matrix>> {
            Ok(vec![Matrix::zeros(density[0].nrows(), density[0].ncols())])
        }
    }

    #[test]
    fn real_ensemble_solve_remains_regular_at_an_unshifted_orbital_gap() {
        struct LinearKernel(f64);

        impl DensityFunctional for LinearKernel {
            fn kernel(&mut self, density: &[Matrix]) -> Result<Vec<Matrix>> {
                Ok(vec![density[0].scaled(self.0)])
            }

            fn bilinear(&self, density: &[Matrix], other: &[Matrix]) -> Result<Vec<Matrix>> {
                Noninteracting.bilinear(density, other)
            }

            fn trilinear(
                &self,
                density: &[Matrix],
                other: &[Matrix],
                third: &[Matrix],
            ) -> Result<Vec<Matrix>> {
                Noninteracting.trilinear(density, other, third)
            }
        }

        let field = Matrix::from_vec(2, 2, vec![0.0, 1.0, 1.0, 0.0]).unwrap();
        let mut equations = Equations {
            functional: LinearKernel(0.6),
            props: vec![OccVirtResponsePropagator {
                orbital_coefficients: Matrix::identity(2),
                orbital_energies: vec![0.0, 1.0],
                occupations: vec![0.81, 0.19].into(),
            }],
            fields: vec![[field, Matrix::zeros(2, 2), Matrix::zeros(2, 2)]],
            projector_occupation: None,
        };
        let propagator = Resolvent::new(&mut equations).unwrap();
        let mut response = Response {
            equations,
            additive: None,
            propagator,
            eta: 0.0,
            config: ResponseSolverConfig::default(),
            cache: HashMap::new(),
        };
        let occupation_difference = 0.81 - 0.19;
        for frequency in [1.0_f64, -1.0, 1.0 - 1e-10, 1.0 + 1e-10] {
            let density = response.direction(&[Leg::new(0, frequency)]).unwrap();
            let expected = 2.0 * occupation_difference
                / (1.0 + occupation_difference * 0.6 - frequency * frequency);
            assert!((response.dipole(&density, 0) - expected).norm() < 1e-13);
        }
        assert!(response.propagator.residual < 1e-13);
        response.equations.props[0].occupations = vec![0.5, 0.5].into();
        response.propagator = Resolvent::new(&mut response.equations).unwrap();
        response.cache.clear();
        let uniform = response.direction(&[Leg::new(0, 0.5); 2]).unwrap();
        assert_eq!(response.dipole(&uniform, 0), c64::ZERO);
    }

    fn model(eta: f64) -> Response<'static, Noninteracting> {
        let prop = OccVirtResponsePropagator {
            orbital_coefficients: Matrix::identity(2),
            orbital_energies: vec![0.0, 1.0],
            occupations: vec![1.0, 0.0].into(),
        };
        let fields = [
            Matrix::from_vec(2, 2, vec![0.0, 1.0, 1.0, 0.4]).unwrap(),
            Matrix::from_vec(2, 2, vec![0.1, -0.45, -0.45, 0.3]).unwrap(),
            Matrix::from_vec(2, 2, vec![-0.3, 0.6, 0.6, 0.2]).unwrap(),
        ];
        let mut equations = Equations {
            functional: Noninteracting,
            props: vec![prop],
            fields: vec![fields],
            projector_occupation: Some(1.0),
        };
        let propagator = Resolvent::new(&mut equations).unwrap();
        Response {
            equations,
            additive: None,
            propagator,
            eta,
            config: ResponseSolverConfig::default(),
            cache: HashMap::new(),
        }
    }

    // Independent time-ordered sum over all exact energy eigenstates.
    // It propagates every matrix element, including populations, and uses
    // neither the paired equation nor projector normalization.
    fn spectral_density(
        fields: &[Matrix; 3],
        energies: &[f64],
        occupations: &[f64],
        legs: &[Leg],
        eta: f64,
    ) -> ComplexMatrix {
        let dimension = energies.len();
        let mut out = Mat::zeros(dimension, dimension);
        if legs.is_empty() {
            for (i, &occupation) in occupations.iter().enumerate() {
                out[(i, i)] = c64::new(occupation, 0.0);
            }
            return out;
        }
        let z = c64::new(
            legs.iter().map(|l| l.omega()).sum(),
            legs.len() as f64 * eta,
        );
        for (last, leg) in legs.iter().enumerate() {
            let mut previous = legs.to_vec();
            previous.remove(last);
            let p = spectral_density(fields, energies, occupations, &previous, eta);
            let v = &fields[leg.axis];
            for m in 0..dimension {
                for n in 0..dimension {
                    let numerator = (0..dimension)
                        .map(|k| v[(m, k)] * p[(k, n)] - p[(m, k)] * v[(k, n)])
                        .sum::<c64>();
                    out[(m, n)] += numerator / (z - (energies[m] - energies[n]));
                }
            }
        }
        out
    }

    #[test]
    fn damped_two_level_poles_match_the_time_ordered_state_sum() {
        for eta in [0.04, 0.02, 0.01, 0.005] {
            let mut response = model(eta);
            for frequencies in [
                vec![1.0],
                vec![0.5, 0.5],
                vec![1.0 / 3.0; 3],
                vec![0.5, 0.5, -0.5],
                vec![1.0, -1.0, 0.0],
            ] {
                let n = frequencies.len();
                let mut maximum = 0.0_f64;
                let mut scale = 0.0_f64;
                for cartesian in 0..3usize.pow(n as u32) {
                    let legs: Vec<_> = frequencies
                        .iter()
                        .enumerate()
                        .map(|(j, &w)| Leg::new((cartesian / 3usize.pow(j as u32)) % 3, w))
                        .collect();
                    let p = spectral_density(
                        &response.equations.fields[0],
                        &[0.0, 1.0],
                        &[1.0, 0.0],
                        &legs,
                        eta,
                    );
                    let positive = response.direction(&legs).unwrap();
                    let negative = response
                        .direction(
                            &legs
                                .iter()
                                .map(|l| Leg::new(l.axis, -l.omega()))
                                .collect::<Vec<_>>(),
                        )
                        .unwrap();
                    for axis in 0..3 {
                        let mut exact = c64::new(0.0, 0.0);
                        let mu = &response.equations.fields[0][axis];
                        for i in 0..2 {
                            for j in 0..2 {
                                exact -= mu[(i, j)] * p[(j, i)]
                            }
                        }
                        let actual = response.dipole(&positive, axis);
                        scale = scale.max(exact.norm());
                        maximum = maximum.max((actual - exact).norm());
                        assert!(
                            (actual.conj() - response.dipole(&negative, axis)).norm()
                                < 1e-10 * (1.0 + actual.norm())
                        );
                        if n == 1 && legs[0].axis == 0 && axis == 0 {
                            let pole = c64::new(1.0, eta);
                            let alpha = 2.0 / (1.0 - pole * pole);
                            assert!((alpha - actual).norm() < 1e-12);
                            assert!(actual.im > 0.0);
                            println!(
                                "one-photon absorption eta={eta:.3} Im(alpha_xx)={:.12e}",
                                actual.im
                            );
                        }
                    }
                }
                println!(
                    "two-level order {n} frequencies {frequencies:?} eta={eta:.3}, max complex error {maximum:.3e}, scale {scale:.3e}"
                );
                assert!(scale > 0.5 && maximum < 2e-11 * scale);
            }
        }
    }

    #[test]
    fn degenerate_thermal_populations_and_coherences_match_the_state_sum() {
        let eta = 0.006;
        let energies = [0.0, 0.0, 0.0003];
        let occupations = [0.45, 0.45, 0.1];
        let prop = OccVirtResponsePropagator {
            orbital_coefficients: Matrix::identity(3),
            orbital_energies: energies.to_vec(),
            occupations: occupations.to_vec().into(),
        };
        let fields = [
            Matrix::from_vec(3, 3, vec![0.1, 0.2, 0.7, 0.2, -0.3, 0.9, 0.7, 0.9, 0.15]).unwrap(),
            Matrix::from_vec(3, 3, vec![0.3, 0.5, 0.4, 0.5, 0.2, -0.7, 0.4, -0.7, 0.6]).unwrap(),
            Matrix::from_vec(3, 3, vec![0.0, 0.8, 0.3, 0.8, -0.2, 0.6, 0.3, 0.6, 0.5]).unwrap(),
        ];
        let mut equations = Equations {
            functional: Noninteracting,
            props: vec![prop],
            fields: vec![fields.clone()],
            projector_occupation: None,
        };
        let propagator = Resolvent::new(&mut equations).unwrap();
        let mut response = Response {
            equations,
            additive: None,
            propagator,
            eta,
            config: ResponseSolverConfig::default(),
            cache: HashMap::new(),
        };
        let legs = [Leg::new(0, 0.004), Leg::new(1, -0.004), Leg::new(2, 0.0)];
        for order in 1..=3 {
            let actual = &response.direction(&legs[..order]).unwrap().density[0];
            let expected = spectral_density(&fields, &energies, &occupations, &legs[..order], eta);
            let mut trace = c64::ZERO;
            for i in 0..3 {
                trace += actual[(i, i)];
                for j in 0..3 {
                    let scale = 1.0 + expected[(i, j)].norm();
                    assert!((actual[(i, j)] - expected[(i, j)]).norm() < 1e-11 * scale);
                }
            }
            assert!(trace.norm() < 1e-11 * (1.0 + actual[(0, 0)].norm()));
            if order == 2 {
                assert!(actual[(0, 0)].norm() > 1.0);
                assert!(actual[(0, 1)].norm() > 1.0);
            }
        }
    }

    #[test]
    fn lossless_zero_sums_preserve_degenerate_fractional_occupations() {
        let energies = [0.0, 0.0, 0.71];
        let occupations = [0.65, 0.65, 0.14];
        let fields = [
            Matrix::from_vec(3, 3, vec![0.1, 0.2, 0.7, 0.2, -0.3, 0.9, 0.7, 0.9, 0.15]).unwrap(),
            Matrix::from_vec(3, 3, vec![0.3, 0.5, 0.4, 0.5, 0.2, -0.7, 0.4, -0.7, 0.6]).unwrap(),
            Matrix::from_vec(3, 3, vec![0.0, 0.8, 0.3, 0.8, -0.2, 0.6, 0.3, 0.6, 0.5]).unwrap(),
        ];
        let prop = OccVirtResponsePropagator {
            orbital_coefficients: Matrix::identity(3),
            orbital_energies: energies.to_vec(),
            occupations: occupations.to_vec().into(),
        };
        let mut equations = Equations {
            functional: Noninteracting,
            props: vec![prop],
            fields: vec![fields.clone()],
            projector_occupation: None,
        };
        let propagator = Resolvent::new(&mut equations).unwrap();
        let mut response = Response {
            equations,
            additive: None,
            propagator,
            eta: 0.0,
            config: ResponseSolverConfig::default(),
            cache: HashMap::new(),
        };
        let legs = [Leg::new(0, 0.23), Leg::new(1, -0.23), Leg::new(2, 0.0)];
        for order in 2..=3 {
            let directions = &legs[..order];
            let zero = response.direction(directions).unwrap();
            let block = &zero.density[0];
            let [c, m, f] = [0.001, 0.0005, 0.00025].map(|width| {
                spectral_density(&fields, &energies, &occupations, directions, width)
            });
            let mut trace = c64::ZERO;
            for i in 0..3 {
                trace += block[(i, i)];
                for j in 0..3 {
                    let expected = (64.0 * f[(i, j)].re - 20.0 * m[(i, j)].re + c[(i, j)].re) / 45.0;
                    assert!((block[(i, j)] - expected).norm() < 2e-9 * (1.0 + expected.abs()));
                }
            }
            assert!(trace.norm() < 1e-10);
            assert!(block[(0, 1)].norm() > 1e-2);
        }
    }
}
