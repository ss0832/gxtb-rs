// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! The AUXILIARY-HAMILTONIAN engine of the direct-minimization mixers (theory
//! §29.9–§29.11): the smeared state (`kT > 0`), the `k`-point SCF and divide
//! and conquer, where the orbital-rotation manifold of §29.1 is not the right
//! variable (fractional occupations; complex Bloch orbitals on a shared Fermi
//! level; no global orbitals at all).
//!
//! The variable is the auxiliary Hamiltonian `H` (AO representation, one per
//! spin channel) and the density is the solver's own map `P = 𝒫(H)` — the
//! Fermi filling of `H`'s generalized eigenproblem, the `k`-split filling of
//! the BvK supercell, or the DC subsystem filling. The SCF closure is
//! `F = F(P)`, the fixed point `H = F`, the residual `R = F(𝒫(H)) − H`.
//!
//! **Merit.** Where a free energy exists — the Mermin functional
//! `A = E − TS` of a Fermi filling, molecular or `k`-point — `dA = Tr(R dP)`
//! (theory §29.9), so the plain SCF step `δH = R` is a descent direction and
//! `A` is minimized. DC's density map is NOT the gradient of a free energy (the
//! partition weights break `Tr(H dP) = Σ ε df`), so there the merit is
//! `½|R|²` and the mixers minimize the fixed-point residual (theory §29.11).
//!
//! **GDM** here is L-BFGS in the natural metric of the map — the search is
//! built on `−R`, the gradient of `A` preconditioned by `(−𝒟)⁻¹` (theory
//! §29.9: the plain SCF step, which also moves the gauge directions of `H`
//! that `A` cannot see toward the fixed point) — with a backtracking line
//! search on the merit. **SOSCF** is Newton–Krylov: GMRES on `J δ = −R` with
//! the EXACT Jacobian action `J v = 𝒦[𝒟[v]] − v`: `𝒟 = ∂𝒫/∂H` the Löwner
//! derivative of the map at the point ([`DensityDerivative`], from the
//! point's own eigenpairs) and `𝒦 = ∂F/∂P` the analytic SCF kernel at the
//! point's density (`direct_minimization::apply_kernel`), inside a trust
//! region.

use super::density_derivative::RealChannel;
use super::direct_minimization::{
    DIRECT_SWITCH_RESIDUAL, DirectPlan, Minimizer, apply_kernel, kernel_at,
};
use super::*;

/// L-BFGS pairs kept on the auxiliary Hamiltonian.
const LBFGS_HISTORY: usize = 8;
/// Krylov dimension of one Newton–Krylov step.
const GMRES_DIMENSION: usize = 12;
/// Initial and largest max-norm trust radius of a Newton–Krylov step (Eh).
const NEWTON_INITIAL_TRUST: f64 = 0.5;
const NEWTON_MAX_TRUST: f64 = 2.0;

/// The exact derivative `𝒟 = ∂𝒫/∂H` of a density map at one point, from
/// the point's own eigenpairs (theory §29.9–§29.11).
pub(crate) enum DensityDerivative {
    /// Molecular Fermi fillings, one channel per spin, each with its level.
    Fermi(Vec<RealChannel>),
    /// The `k`-split filling of the BvK supercell, one channel per spin, each
    /// with one level for the grid.
    Kpoint(Vec<super::kscf::KpointDensityDerivative>),
    /// Divide and conquer, one channel per spin.
    Dc {
        solver: std::sync::Arc<crate::dc::DcSolver>,
        channels: Vec<crate::dc::scf::DcDensityDerivative>,
    },
}

impl DensityDerivative {
    /// `𝒟[V]` per channel.
    pub(crate) fn apply(&self, directions: &[Matrix]) -> Result<Vec<Matrix>> {
        match self {
            Self::Fermi(channels) => channels
                .iter()
                .zip(directions.iter())
                .map(|(channel, direction)| channel.apply(direction))
                .collect(),
            Self::Kpoint(channels) => channels
                .iter()
                .zip(directions.iter())
                .map(|(channel, direction)| channel.apply(direction))
                .collect(),
            Self::Dc { solver, channels } => channels
                .iter()
                .zip(directions.iter())
                .map(|(channel, direction)| solver.apply_derivative(channel, direction))
                .collect(),
        }
    }
}

/// A density map `H ↦ 𝒫(H)` with its SCF closure `P ↦ (F(P), E(P))`.
pub(crate) trait AuxiliaryMap {
    /// The channel densities of the auxiliary Hamiltonians, the entropy term
    /// `−TS` (`≤ 0`, exactly `0` at `kT = 0`) and the map's exact derivative
    /// at these Hamiltonians.
    fn densities(
        &mut self,
        hamiltonians: &[Matrix],
    ) -> Result<(Vec<Matrix>, f64, DensityDerivative)>;
    /// The channel Focks and the energy `E` of the densities.
    fn focks(&mut self, densities: &[Matrix]) -> Result<(Vec<Matrix>, f64)>;
    /// The first Fock(s), built with the driver's initial SCC variables.
    fn initial_focks(
        &mut self,
        densities: &[Matrix],
        variables: &GeneratedSccVariables,
    ) -> Result<Vec<Matrix>>;
    /// `true` when `A = E − TS` is a free energy of `H` (theory §29.9).
    fn variational(&self) -> bool;
    /// The potential (for the exact kernel).
    fn potential(&mut self) -> &mut GeneratedSccPotential;
}

fn flatten(matrices: &[Matrix]) -> Vec<f64> {
    matrices
        .iter()
        .flat_map(|m| m.data().iter().copied())
        .collect()
}

fn unflatten(values: &[f64], n: usize) -> Result<Vec<Matrix>> {
    values
        .chunks(n * n)
        .map(|chunk| {
            let mut m = Matrix::from_vec(n, n, chunk.to_vec())?;
            m.symmetrize();
            Ok(m)
        })
        .collect()
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
}

fn norm(a: &[f64]) -> f64 {
    dot(a, a).sqrt()
}

fn rms(a: &[f64]) -> f64 {
    if a.is_empty() {
        0.0
    } else {
        (dot(a, a) / a.len() as f64).sqrt()
    }
}

fn max_abs(a: &[f64]) -> f64 {
    a.iter().fold(0.0_f64, |m, v| m.max(v.abs()))
}

/// One evaluated auxiliary Hamiltonian.
pub(crate) struct AuxPoint {
    pub(crate) hamiltonians: Vec<Matrix>,
    pub(crate) densities: Vec<Matrix>,
    pub(crate) focks: Vec<Matrix>,
    pub(crate) energy: f64,
    residual: Vec<f64>,
    merit: f64,
    derivative: DensityDerivative,
}

fn evaluate<M: AuxiliaryMap>(map: &mut M, hamiltonians: Vec<Matrix>) -> Result<AuxPoint> {
    let (densities, minus_ts, derivative) = map.densities(&hamiltonians)?;
    let (focks, energy) = map.focks(&densities)?;
    let residual: Vec<f64> = flatten(&focks)
        .iter()
        .zip(flatten(&hamiltonians).iter())
        .map(|(f, h)| f - h)
        .collect();
    let merit = if map.variational() {
        energy + minus_ts
    } else {
        0.5 * dot(&residual, &residual)
    };
    Ok(AuxPoint {
        hamiltonians,
        densities,
        focks,
        energy,
        residual,
        merit,
        derivative,
    })
}

fn shifted(point: &AuxPoint, direction: &[f64], t: f64, n: usize) -> Result<Vec<Matrix>> {
    let values: Vec<f64> = flatten(&point.hamiltonians)
        .iter()
        .zip(direction.iter())
        .map(|(h, d)| h + t * d)
        .collect();
    unflatten(&values, n)
}

struct AuxTracker<'a> {
    options: &'a ScfOptions,
    history: Vec<ScfCycleInfo>,
    previous_energy: Option<f64>,
    previous_densities: Option<Vec<f64>>,
}

impl AuxTracker<'_> {
    /// Record one iteration; `true` when the production stop rule holds:
    /// the energy change and the Fock-mixer residual `rms(F − H)` (theory
    /// §29.10 — at the fixed point `H = F`).
    fn record(&mut self, cycle: usize, point: &AuxPoint, label: &str) -> bool {
        let energy_delta = self
            .previous_energy
            .map(|previous| (point.energy - previous).abs())
            .unwrap_or(f64::INFINITY);
        let densities = flatten(&point.densities);
        let density_rms = match &self.previous_densities {
            Some(previous) => {
                let diff: Vec<f64> = densities
                    .iter()
                    .zip(previous.iter())
                    .map(|(a, b)| a - b)
                    .collect();
                rms(&diff)
            }
            None => f64::INFINITY,
        };
        let residual_rms = rms(&point.residual);
        self.history.push(ScfCycleInfo {
            cycle,
            energy: point.energy,
            energy_delta,
            density_rms,
            residual_rms,
        });
        if self.options.verbose {
            eprintln!(
                "scf {cycle:>4} [{label}] energy={:>18.10e} dE={energy_delta:>12.4e} \
                 dP={density_rms:>12.4e} residual={residual_rms:>12.4e} merit={:>18.10e}",
                point.energy, point.merit
            );
        }
        self.previous_energy = Some(point.energy);
        self.previous_densities = Some(densities);
        energy_delta <= self.options.energy_tolerance
            && residual_rms <= self.options.density_tolerance
    }
}

/// What the engine returns to the driver.
pub(crate) struct AuxOutcome {
    pub(crate) point: AuxPoint,
    pub(crate) cycles: usize,
    pub(crate) converged: bool,
    pub(crate) history: Vec<ScfCycleInfo>,
}

/// The auxiliary-Hamiltonian minimization (module docs), including the DIIS
/// warm-up of a hybrid.
pub(crate) fn minimize_auxiliary<M: AuxiliaryMap>(
    map: &mut M,
    overlap: &Matrix,
    options: &ScfOptions,
    plan: DirectPlan,
    initial_densities: Vec<Matrix>,
    initial_variables: &GeneratedSccVariables,
) -> Result<AuxOutcome> {
    let n = overlap.nrows();
    let eigen_context = crate::scf::GeneralizedEigenContext::new(overlap)?;
    let mut tracker = AuxTracker {
        options,
        history: Vec::new(),
        previous_energy: None,
        previous_densities: None,
    };
    let label = match plan.minimizer {
        Minimizer::Gdm => "gdm-aux",
        Minimizer::Soscf => "newton-aux",
    };
    let mut hamiltonians = map.initial_focks(&initial_densities, initial_variables)?;
    let mut cycle = 0;

    if let Some(kind) = plan.warmup {
        let mut accelerator = make_fock_accelerator(kind, options)?.ok_or_else(|| {
            GxtbError::InvalidInput(format!(
                "the warm-up mixer '{}' of a direct-minimization hybrid is not a Fock accelerator",
                kind.label()
            ))
        })?;
        loop {
            cycle += 1;
            let point = evaluate(map, hamiltonians)?;
            if tracker.record(cycle, &point, "diis") {
                return Ok(AuxOutcome {
                    point,
                    cycles: cycle,
                    converged: true,
                    history: tracker.history,
                });
            }
            if rms(&point.residual) < DIRECT_SWITCH_RESIDUAL {
                hamiltonians = point.hamiltonians;
                break;
            }
            if cycle >= options.max_cycles {
                return Ok(AuxOutcome {
                    point,
                    cycles: cycle,
                    converged: false,
                    history: tracker.history,
                });
            }
            let residuals = point
                .focks
                .iter()
                .zip(point.densities.iter())
                .map(|(f, p)| {
                    eigen_context
                        .orthonormalize(&generated_fock_commutator_residual(f, p, overlap)?)
                })
                .collect::<Result<Vec<_>>>()?;
            let mixed = accelerator.advance(crate::accel::MixInput {
                fock: &flatten(&point.focks),
                density: &flatten(&point.densities),
                residual: &flatten(&residuals),
            })?;
            hamiltonians = unflatten(&mixed, n)?;
        }
    }

    let mut point = evaluate(map, hamiltonians)?;
    let mut history: Vec<(Vec<f64>, Vec<f64>)> = Vec::new();
    let mut previous: Option<(Vec<f64>, Vec<f64>)> = None;
    let mut trust = NEWTON_INITIAL_TRUST;
    loop {
        cycle += 1;
        if tracker.record(cycle, &point, label) {
            return Ok(AuxOutcome {
                point,
                cycles: cycle,
                converged: true,
                history: tracker.history,
            });
        }
        if cycle >= options.max_cycles {
            return Ok(AuxOutcome {
                point,
                cycles: cycle,
                converged: false,
                history: tracker.history,
            });
        }
        point = match plan.minimizer {
            Minimizer::Gdm => lbfgs_step(map, &point, n, &mut history, &mut previous)?,
            Minimizer::Soscf => newton_krylov_step(map, &point, n, &mut trust)?,
        };
    }
}

fn accepts(trial: &AuxPoint, point: &AuxPoint) -> bool {
    let noise = 1.0e-12 * point.merit.abs().max(1.0);
    trial.merit.is_finite() && trial.merit <= point.merit + noise
}

/// L-BFGS on `H` with the surrogate gradient `−R` (module docs).
fn lbfgs_step<M: AuxiliaryMap>(
    map: &mut M,
    point: &AuxPoint,
    n: usize,
    history: &mut Vec<(Vec<f64>, Vec<f64>)>,
    previous: &mut Option<(Vec<f64>, Vec<f64>)>,
) -> Result<AuxPoint> {
    let gradient: Vec<f64> = point.residual.iter().map(|r| -r).collect();
    if let Some((step, grad)) = previous.take() {
        let y: Vec<f64> = gradient
            .iter()
            .zip(grad.iter())
            .map(|(g, h)| g - h)
            .collect();
        if dot(&step, &y) > 1.0e-12 * norm(&step) * norm(&y) {
            if history.len() == LBFGS_HISTORY {
                history.remove(0);
            }
            history.push((step, y));
        }
    }
    let mut q = gradient.clone();
    let mut alphas = Vec::with_capacity(history.len());
    for (s, y) in history.iter().rev() {
        let rho = 1.0 / dot(y, s);
        let alpha = rho * dot(s, &q);
        for (qk, yk) in q.iter_mut().zip(y.iter()) {
            *qk -= alpha * yk;
        }
        alphas.push((rho, alpha));
    }
    for ((s, y), (rho, alpha)) in history.iter().zip(alphas.iter().rev()) {
        let beta = rho * dot(y, &q);
        for (qk, sk) in q.iter_mut().zip(s.iter()) {
            *qk += sk * (alpha - beta);
        }
    }
    let mut direction: Vec<f64> = q.iter().map(|v| -v).collect();
    for attempt in 0..2 {
        if attempt == 1 || dot(&direction, &point.residual) <= 0.0 {
            history.clear();
            direction = point.residual.clone();
        }
        let mut t = 1.0;
        for _ in 0..6 {
            let trial = evaluate(map, shifted(point, &direction, t, n)?)?;
            if accepts(&trial, point) {
                *previous = Some((direction.iter().map(|d| t * d).collect(), gradient));
                return Ok(trial);
            }
            t *= 0.5;
        }
    }
    Err(GxtbError::InvalidInput(
        "direct minimization (auxiliary Hamiltonian): no step along the quasi-Newton or the plain \
         SCF direction lowers the merit"
            .to_string(),
    ))
}

/// The exact Jacobian action `J v = 𝒦[𝒟[v]] − v` of `R(H) = F(𝒫(H)) − H`
/// at a point (module docs), `kernel` the analytic kernel at its density.
fn jacobian_action<M: AuxiliaryMap>(
    map: &mut M,
    point: &AuxPoint,
    kernel: &super::direct_minimization::KernelAt,
    n: usize,
    v: &[f64],
) -> Result<Vec<f64>> {
    let responses = point.derivative.apply(&unflatten(v, n)?)?;
    let kernels = apply_kernel(map.potential(), kernel, &responses)?;
    Ok(flatten(&kernels)
        .iter()
        .zip(v.iter())
        .map(|(k, x)| k - x)
        .collect())
}

/// Newton–Krylov on `R(H) = 0` (module docs): GMRES on `J δ = −R` with the
/// exact Jacobian, a max-norm trust region, backtracking on the merit.
fn newton_krylov_step<M: AuxiliaryMap>(
    map: &mut M,
    point: &AuxPoint,
    n: usize,
    trust: &mut f64,
) -> Result<AuxPoint> {
    let residual_norm = norm(&point.residual);
    let kernel = kernel_at(map.potential(), &point.densities)?;
    let mut jacobian = |v: &[f64]| jacobian_action(map, point, &kernel, n, v);
    // GMRES (one cycle of GMRES_DIMENSION, x0 = 0) on J δ = −R.
    let b: Vec<f64> = point.residual.iter().map(|r| -r).collect();
    let beta = norm(&b);
    let tolerance = residual_norm.min(0.1) * beta;
    let mut basis: Vec<Vec<f64>> = vec![b.iter().map(|x| x / beta).collect()];
    let mut hessenberg: Vec<Vec<f64>> = Vec::new();
    let mut cs: Vec<f64> = Vec::new();
    let mut sn: Vec<f64> = Vec::new();
    let mut g = vec![beta];
    for j in 0..GMRES_DIMENSION {
        let mut w = jacobian(&basis[j])?;
        let mut column = vec![0.0; j + 2];
        for (i, v) in basis.iter().enumerate() {
            let h = dot(&w, v);
            column[i] = h;
            for (wk, vk) in w.iter_mut().zip(v.iter()) {
                *wk -= h * vk;
            }
        }
        let w_norm = norm(&w);
        column[j + 1] = w_norm;
        for i in 0..j {
            let (a, b2) = (column[i], column[i + 1]);
            column[i] = cs[i] * a + sn[i] * b2;
            column[i + 1] = -sn[i] * a + cs[i] * b2;
        }
        let (a, b2) = (column[j], column[j + 1]);
        let r = (a * a + b2 * b2).sqrt();
        let (c, s) = if r == 0.0 {
            (1.0, 0.0)
        } else {
            (a / r, b2 / r)
        };
        cs.push(c);
        sn.push(s);
        column[j] = r;
        column[j + 1] = 0.0;
        g.push(-s * g[j]);
        g[j] *= c;
        hessenberg.push(column);
        let done = g[j + 1].abs() <= tolerance || w_norm == 0.0;
        if !done {
            basis.push(w.iter().map(|x| x / w_norm).collect());
        }
        if done {
            break;
        }
    }
    let k = hessenberg.len();
    let mut y = vec![0.0; k];
    for i in (0..k).rev() {
        let mut value = g[i];
        for j in i + 1..k {
            value -= hessenberg[j][i] * y[j];
        }
        y[i] = if hessenberg[i][i] != 0.0 {
            value / hessenberg[i][i]
        } else {
            0.0
        };
    }
    let mut delta = vec![0.0; b.len()];
    for (yi, v) in y.iter().zip(basis.iter()) {
        for (dk, vk) in delta.iter_mut().zip(v.iter()) {
            *dk += yi * vk;
        }
    }
    for attempt in 0..2 {
        let mut direction = if attempt == 0 {
            delta.clone()
        } else {
            point.residual.clone()
        };
        let largest = max_abs(&direction);
        if largest > *trust {
            for d in direction.iter_mut() {
                *d *= *trust / largest;
            }
        }
        let capped = max_abs(&direction);
        let mut t = 1.0;
        for _ in 0..6 {
            let trial = evaluate(map, shifted(point, &direction, t, n)?)?;
            if accepts(&trial, point) {
                if t == 1.0 && capped >= 0.99 * *trust {
                    *trust = (2.0 * *trust).min(NEWTON_MAX_TRUST);
                } else if t < 1.0 {
                    *trust = (t * capped).max(1.0e-6);
                }
                return Ok(trial);
            }
            t *= 0.5;
        }
    }
    Err(GxtbError::InvalidInput(
        "direct minimization (auxiliary Hamiltonian): neither the Newton–Krylov step nor the plain \
         SCF step lowers the merit"
            .to_string(),
    ))
}

// ---------------------------------------------------------------------------
// The density maps
// ---------------------------------------------------------------------------

/// The restricted Fermi filling of `H`'s generalized eigenproblem.
pub(crate) struct RestrictedFermiMap<'a> {
    pub(crate) input: &'a ScfInput,
    pub(crate) potential: &'a mut GeneratedSccPotential,
    pub(crate) eigen: crate::scf::GeneralizedEigenContext,
    pub(crate) kt: f64,
}

/// One real Fermi channel of a molecular map: the density `f_s Σ f_p u_p u_pᵀ`
/// by the production filling (`density_from_orbitals_fermi` /
/// `spin_density_from_orbitals_fermi` element for element), its `−TS` and its
/// exact derivative.
fn fermi_channel(
    eigen: crate::scf::EigenDecomposition,
    electrons: f64,
    occupancy: f64,
    kt: f64,
) -> Result<(Matrix, f64, RealChannel)> {
    if electrons > occupancy * eigen.values.len() as f64 {
        return Err(GxtbError::InvalidInput(format!(
            "{electrons} electrons cannot fit into {} orbitals of occupancy {occupancy}",
            eigen.values.len()
        )));
    }
    let filling = crate::scf::fermi_filling_detail(&eigen.values, electrons / occupancy, kt);
    let weighted: Vec<f64> = filling.occupations.iter().map(|f| occupancy * f).collect();
    let mut density = crate::scf::density_from_occupations(&eigen.vectors, &weighted);
    density.symmetrize();
    let minus_ts = occupancy * filling.entropy(&eigen.values, kt);
    let rule = filling.rule(kt);
    let channel = RealChannel {
        vectors: eigen.vectors,
        energies: eigen.values,
        occupations: filling.occupations,
        occupancy,
        rule,
    };
    Ok((density, minus_ts, channel))
}

impl AuxiliaryMap for RestrictedFermiMap<'_> {
    fn densities(
        &mut self,
        hamiltonians: &[Matrix],
    ) -> Result<(Vec<Matrix>, f64, DensityDerivative)> {
        let eigen = self.eigen.eigen(&hamiltonians[0])?;
        let (density, minus_ts, channel) =
            fermi_channel(eigen, self.input.electrons as f64, 2.0, self.kt)?;
        Ok((
            vec![density],
            minus_ts,
            DensityDerivative::Fermi(vec![channel]),
        ))
    }

    fn focks(&mut self, densities: &[Matrix]) -> Result<(Vec<Matrix>, f64)> {
        let variables = self.potential.scc_variables_from_density(&densities[0])?;
        let (fock, energy) = build_generated_fock_for_variables(
            self.input,
            self.potential,
            &densities[0],
            &variables,
        )?;
        Ok((vec![fock], energy))
    }

    fn initial_focks(
        &mut self,
        densities: &[Matrix],
        variables: &GeneratedSccVariables,
    ) -> Result<Vec<Matrix>> {
        let (fock, _) = build_generated_fock_for_variables(
            self.input,
            self.potential,
            &densities[0],
            variables,
        )?;
        Ok(vec![fock])
    }

    fn variational(&self) -> bool {
        true
    }

    fn potential(&mut self) -> &mut GeneratedSccPotential {
        self.potential
    }
}

/// The per-spin Fermi filling (each channel against its own count).
pub(crate) struct UnrestrictedFermiMap<'a> {
    pub(crate) input: &'a UnrestrictedScfInput,
    pub(crate) potential: &'a mut GeneratedSccPotential,
    pub(crate) eigen: crate::scf::GeneralizedEigenContext,
    pub(crate) kt: f64,
}

impl AuxiliaryMap for UnrestrictedFermiMap<'_> {
    fn densities(
        &mut self,
        hamiltonians: &[Matrix],
    ) -> Result<(Vec<Matrix>, f64, DensityDerivative)> {
        let mut densities = Vec::with_capacity(2);
        let mut channels = Vec::with_capacity(2);
        let mut minus_ts = 0.0;
        for (h, electrons) in hamiltonians
            .iter()
            .zip([self.input.alpha_electrons, self.input.beta_electrons])
        {
            let eigen = self.eigen.eigen(h)?;
            let (density, channel_ts, channel) =
                fermi_channel(eigen, electrons as f64, 1.0, self.kt)?;
            minus_ts += channel_ts;
            densities.push(density);
            channels.push(channel);
        }
        Ok((densities, minus_ts, DensityDerivative::Fermi(channels)))
    }

    fn focks(&mut self, densities: &[Matrix]) -> Result<(Vec<Matrix>, f64)> {
        let total = summed_spin_density(&densities[0], &densities[1])?;
        let variables = self.potential.scc_variables_from_density(&total)?;
        let (alpha, beta, energy) = build_generated_unrestricted_focks_for_variables(
            self.input,
            self.potential,
            &densities[0],
            &densities[1],
            &variables,
        )?;
        Ok((vec![alpha, beta], energy))
    }

    fn initial_focks(
        &mut self,
        densities: &[Matrix],
        variables: &GeneratedSccVariables,
    ) -> Result<Vec<Matrix>> {
        let (alpha, beta, _) = build_generated_unrestricted_focks_for_variables(
            self.input,
            self.potential,
            &densities[0],
            &densities[1],
            variables,
        )?;
        Ok(vec![alpha, beta])
    }

    fn variational(&self) -> bool {
        true
    }

    fn potential(&mut self) -> &mut GeneratedSccPotential {
        self.potential
    }
}

/// The `k`-split filling of the BvK supercell (`kscf::PreparedKpointMetric::density_step`),
/// restricted; `−TS = 2 n_cells Σ_k w_k Σ_b s(f_kb)`.
pub(crate) struct KpointMap<'a> {
    pub(crate) input: &'a ScfInput,
    pub(crate) potential: &'a mut GeneratedSccPotential,
    pub(crate) metric: super::kscf::PreparedKpointMetric<'a>,
    pub(crate) kt: f64,
}

impl AuxiliaryMap for KpointMap<'_> {
    fn densities(
        &mut self,
        hamiltonians: &[Matrix],
    ) -> Result<(Vec<Matrix>, f64, DensityDerivative)> {
        let (mut density, derivative) = self.metric.density_with_derivative(
            &hamiltonians[0], self.input.electrons, 2, self.kt,
        )?;
        density.symmetrize();
        let entropy = derivative.weighted_entropy();
        Ok((
            vec![density],
            2.0 * self.metric.spec.n_cells() as f64 * entropy,
            DensityDerivative::Kpoint(vec![derivative]),
        ))
    }

    fn focks(&mut self, densities: &[Matrix]) -> Result<(Vec<Matrix>, f64)> {
        let variables = self.potential.scc_variables_from_density(&densities[0])?;
        let (fock, energy) = build_generated_fock_for_variables(
            self.input,
            self.potential,
            &densities[0],
            &variables,
        )?;
        Ok((vec![fock], energy))
    }

    fn initial_focks(
        &mut self,
        densities: &[Matrix],
        variables: &GeneratedSccVariables,
    ) -> Result<Vec<Matrix>> {
        let (fock, _) = build_generated_fock_for_variables(
            self.input,
            self.potential,
            &densities[0],
            variables,
        )?;
        Ok(vec![fock])
    }

    fn variational(&self) -> bool {
        true
    }

    fn potential(&mut self) -> &mut GeneratedSccPotential {
        self.potential
    }
}

/// The `k`-split filling of both spin channels, each against its own count;
/// `−TS = n_cells Σ_σ Σ_k w_k Σ_b s(f^σ_kb)`.
pub(crate) struct UnrestrictedKpointMap<'a> {
    pub(crate) input: &'a UnrestrictedScfInput,
    pub(crate) potential: &'a mut GeneratedSccPotential,
    pub(crate) metric: super::kscf::PreparedKpointMetric<'a>,
    pub(crate) kt: f64,
}

impl AuxiliaryMap for UnrestrictedKpointMap<'_> {
    fn densities(
        &mut self,
        hamiltonians: &[Matrix],
    ) -> Result<(Vec<Matrix>, f64, DensityDerivative)> {
        let mut densities = Vec::with_capacity(2);
        let mut channels = Vec::with_capacity(2);
        let mut entropy = 0.0;
        for (h, electrons) in hamiltonians
            .iter()
            .zip([self.input.alpha_electrons, self.input.beta_electrons])
        {
            let (mut density, derivative) =
                self.metric.density_with_derivative(h, electrons, 1, self.kt)?;
            density.symmetrize();
            entropy += derivative.weighted_entropy();
            densities.push(density);
            channels.push(derivative);
        }
        Ok((
            densities,
            self.metric.spec.n_cells() as f64 * entropy,
            DensityDerivative::Kpoint(channels),
        ))
    }

    fn focks(&mut self, densities: &[Matrix]) -> Result<(Vec<Matrix>, f64)> {
        let total = summed_spin_density(&densities[0], &densities[1])?;
        let variables = self.potential.scc_variables_from_density(&total)?;
        let (alpha, beta, energy) = build_generated_unrestricted_focks_for_variables(
            self.input,
            self.potential,
            &densities[0],
            &densities[1],
            &variables,
        )?;
        Ok((vec![alpha, beta], energy))
    }

    fn initial_focks(
        &mut self,
        densities: &[Matrix],
        variables: &GeneratedSccVariables,
    ) -> Result<Vec<Matrix>> {
        let (alpha, beta, _) = build_generated_unrestricted_focks_for_variables(
            self.input,
            self.potential,
            &densities[0],
            &densities[1],
            variables,
        )?;
        Ok(vec![alpha, beta])
    }

    fn variational(&self) -> bool {
        true
    }

    fn potential(&mut self) -> &mut GeneratedSccPotential {
        self.potential
    }
}

/// The divide-and-conquer filling (restricted: one DC step at occupancy 2;
/// unrestricted: one per spin at occupancy 1, each against its own count).
/// NOT variational (module docs): the merit is `½|R|²`.
pub(crate) struct DcMap<'a> {
    pub(crate) overlap: &'a Matrix,
    pub(crate) potential: &'a mut GeneratedSccPotential,
    pub(crate) solver: std::sync::Arc<crate::dc::DcSolver>,
    /// `[N]` (restricted) or `[N_α, N_β]`.
    pub(crate) electrons: Vec<usize>,
    pub(crate) last_steps: Vec<crate::dc::DcStep>,
    pub(crate) restricted_input: Option<&'a ScfInput>,
    pub(crate) unrestricted_input: Option<&'a UnrestrictedScfInput>,
}

impl AuxiliaryMap for DcMap<'_> {
    fn densities(
        &mut self,
        hamiltonians: &[Matrix],
    ) -> Result<(Vec<Matrix>, f64, DensityDerivative)> {
        let occupancy = if self.electrons.len() == 1 { 2.0 } else { 1.0 };
        let mut steps = Vec::with_capacity(hamiltonians.len());
        let mut channels = Vec::with_capacity(hamiltonians.len());
        for (h, &electrons) in hamiltonians.iter().zip(self.electrons.iter()) {
            let (step, channel) =
                self.solver
                    .step_with_derivative(h, self.overlap, electrons as f64, occupancy)?;
            steps.push(step);
            channels.push(channel);
        }
        let densities = steps
            .iter()
            .map(|step| {
                let mut density = step.density.clone();
                density.symmetrize();
                density
            })
            .collect();
        let minus_ts = steps.iter().map(|step| step.entropy_term).sum();
        self.last_steps = steps;
        let derivative = DensityDerivative::Dc {
            solver: std::sync::Arc::clone(&self.solver),
            channels,
        };
        Ok((densities, minus_ts, derivative))
    }

    fn focks(&mut self, densities: &[Matrix]) -> Result<(Vec<Matrix>, f64)> {
        if let Some(input) = self.unrestricted_input {
            let total = summed_spin_density(&densities[0], &densities[1])?;
            let variables = self.potential.scc_variables_from_density(&total)?;
            let (alpha, beta, energy) = build_generated_unrestricted_focks_for_variables(
                input,
                self.potential,
                &densities[0],
                &densities[1],
                &variables,
            )?;
            return Ok((vec![alpha, beta], energy));
        }
        let input = self.restricted_input.ok_or_else(|| {
            GxtbError::InvalidInput("the DC map carries neither input".to_string())
        })?;
        let variables = self.potential.scc_variables_from_density(&densities[0])?;
        let (fock, energy) =
            build_generated_fock_for_variables(input, self.potential, &densities[0], &variables)?;
        Ok((vec![fock], energy))
    }

    fn initial_focks(
        &mut self,
        densities: &[Matrix],
        variables: &GeneratedSccVariables,
    ) -> Result<Vec<Matrix>> {
        if let Some(input) = self.unrestricted_input {
            let (alpha, beta, _) = build_generated_unrestricted_focks_for_variables(
                input,
                self.potential,
                &densities[0],
                &densities[1],
                variables,
            )?;
            return Ok(vec![alpha, beta]);
        }
        let input = self.restricted_input.ok_or_else(|| {
            GxtbError::InvalidInput("the DC map carries neither input".to_string())
        })?;
        let (fock, _) =
            build_generated_fock_for_variables(input, self.potential, &densities[0], variables)?;
        Ok(vec![fock])
    }

    fn variational(&self) -> bool {
        false
    }

    fn potential(&mut self) -> &mut GeneratedSccPotential {
        self.potential
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::accel::MixerKind;
    use crate::calculator::GxtbCalculator;
    use crate::molecule::{Atom, Molecule};
    use crate::parameters::ParameterStore;

    fn calculator() -> GxtbCalculator {
        GxtbCalculator::new(ParameterStore::from_path("data/parameters").expect("parameters"))
    }

    fn atom(atomic_number: u8, position: [f64; 3]) -> Atom {
        Atom {
            atomic_number,
            position,
        }
    }

    fn water() -> Molecule {
        Molecule::new(
            vec![
                atom(8, [0.0, 0.0, 0.0]),
                atom(1, [0.13, 1.43, 1.06]),
                atom(1, [-0.17, -1.40, 1.05]),
            ],
            0,
        )
        .expect("water")
    }

    fn methyl() -> Molecule {
        Molecule::with_charge_and_multiplicity(
            vec![
                atom(6, [0.0, 0.0, 0.0]),
                atom(1, [2.04, 0.0, 0.0]),
                atom(1, [-1.02, 1.767, 0.0]),
                atom(1, [-1.02, -1.767, 0.1]),
            ],
            0,
            2,
        )
        .expect("methyl radical")
    }

    fn noise(len: usize, seed: u64) -> Vec<f64> {
        let mut state = seed;
        (0..len)
            .map(|_| {
                state = state
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                ((state >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
            })
            .collect()
    }

    /// Two cycles of a direct-minimization run: the potential then carries the
    /// exact-kernel template the production setup builds (theory §29.3), and
    /// the state is a generic, unconverged point.
    fn fixture(
        molecule: &Molecule,
        adjust: impl Fn(&mut GeneratedScfOptions),
    ) -> crate::integrals::GeneratedScfState {
        let mut options = GeneratedScfOptions::default();
        options.include_h0_anisotropy = false;
        options.scf.mixer = Some(MixerKind::Gdm);
        options.scf.max_cycles = 2;
        options.permit_unconverged_scf = true;
        adjust(&mut options);
        let generated = calculator()
            .generate_scf_state(molecule, options)
            .expect("fixture");
        assert!(
            generated.scc_potential.kernel_template.is_some(),
            "the setup did not build the kernel template"
        );
        generated
    }

    /// Gate (g) of theory §29.13: at a generic auxiliary Hamiltonian (the
    /// Fock of the fixture's density, randomly perturbed), the EXACT
    /// Jacobian action `J v = 𝒦[𝒟[v]] − v` against Richardson differences of
    /// the production map's residual `R(H + t v)`.
    fn jacobian_gate<M: AuxiliaryMap>(label: &str, map: &mut M, densities: &[Matrix]) {
        let n = densities[0].nrows();
        let (focks, _) = map.focks(densities).expect("focks");
        let mut start = flatten(&focks);
        for (h, kick) in start.iter_mut().zip(noise(n * n * focks.len(), 5)) {
            *h += 1.0e-2 * kick;
        }
        let point = evaluate(map, unflatten(&start, n).expect("start")).expect("point");
        let kernel = kernel_at(map.potential(), &point.densities).expect("kernel point");
        let v = flatten(&unflatten(&noise(start.len(), 17), n).expect("direction"));
        let jv = jacobian_action(map, &point, &kernel, n, &v).expect("Jv");
        // Finiteness first: the aggregation below is a max, and `f64::max`
        // DROPS a NaN (`0.0_f64.max(NaN) == 0.0`), so an all-NaN `J v` would
        // otherwise leave `worst` at zero and pass.
        let non_finite = jv.iter().filter(|value| !value.is_finite()).count();
        assert_eq!(
            non_finite,
            0,
            "{label}: {non_finite} of {} J v entries are not finite",
            jv.len()
        );
        let mut residual_at = |t: f64| -> Vec<f64> {
            evaluate(map, shifted(&point, &v, t, n).expect("shift"))
                .expect("R(H + t v)")
                .residual
        };
        let h = 1.0e-4;
        let (p1, m1) = (residual_at(h), residual_at(-h));
        let (p2, m2) = (residual_at(0.5 * h), residual_at(-0.5 * h));
        let mut worst: f64 = 0.0;
        let mut scale: f64 = 0.0;
        for k in 0..jv.len() {
            let wide = (p1[k] - m1[k]) / (2.0 * h);
            let narrow = (p2[k] - m2[k]) / h;
            let richardson = (4.0 * narrow - wide) / 3.0;
            // NaN-propagating on purpose (see the finiteness check above).
            let gap = (jv[k] - richardson).abs();
            if !(gap <= worst) {
                worst = gap;
            }
            scale = scale.max(richardson.abs());
        }
        eprintln!(
            "DM gate (g) {label}: max |Jv − Richardson| {worst:.3e} (scale {scale:.3e}, \
             relative {:.3e})",
            worst / scale
        );
        assert!(
            worst <= 1.0e-7 * scale,
            "{label}: the Jacobian is not the derivative of R"
        );
    }

    #[test]
    fn the_newton_krylov_jacobian_is_exact_on_smeared_molecules() {
        let kt = 3.0e-3;
        let mut closed = fixture(&water(), |o| o.scf.electronic_kt = Some(kt));
        let density = closed.electronic_state.density.clone().expect("density");
        let overlap = closed.overlap.clone();
        let input = ScfInput {
            h_core: closed.h0.clone(),
            overlap: overlap.clone(),
            electrons: density.trace_product(&overlap).expect("trace").round() as usize,
            initial_density: None,
        };
        let mut map = RestrictedFermiMap {
            input: &input,
            potential: &mut closed.scc_potential,
            eigen: crate::scf::GeneralizedEigenContext::new(&overlap).expect("S"),
            kt,
        };
        jacobian_gate(
            "smeared closed shell",
            &mut map,
            std::slice::from_ref(&density),
        );

        let mut open = fixture(&methyl(), |o| o.scf.electronic_kt = Some(kt));
        let alpha = open.electronic_state.alpha_density.clone().expect("alpha");
        let beta = open.electronic_state.beta_density.clone().expect("beta");
        let overlap = open.overlap.clone();
        let count = |p: &Matrix| p.trace_product(&overlap).expect("trace").round() as usize;
        let input = UnrestrictedScfInput {
            h_core: open.h0.clone(),
            overlap: overlap.clone(),
            alpha_electrons: count(&alpha),
            beta_electrons: count(&beta),
            initial_alpha_density: None,
            initial_beta_density: None,
        };
        let mut map = UnrestrictedFermiMap {
            input: &input,
            potential: &mut open.scc_potential,
            eigen: crate::scf::GeneralizedEigenContext::new(&overlap).expect("S"),
            kt,
        };
        jacobian_gate("smeared open shell", &mut map, &[alpha, beta]);
    }

    /// A smeared reference with an EMPTY spin channel (the H···H triplet:
    /// `N_α = 2`, `N_β = 0`, the high-spin determinant of the broken-symmetry
    /// fixture). The production filling of the empty channel is identically
    /// zero for every Hamiltonian, so its derivative is exactly zero; the
    /// filling reports no Fermi level (NaN) for it, and the derivative must
    /// not turn that into a NaN Jacobian.
    #[test]
    fn the_newton_krylov_jacobian_is_exact_with_an_empty_spin_channel() {
        let kt = 3.0e-3;
        let triplet = Molecule::with_charge_and_multiplicity(
            vec![atom(1, [0.0, 0.0, 0.0]), atom(1, [0.0, 0.0, 3.0])],
            0,
            3,
        )
        .expect("H...H triplet");
        let mut generated = fixture(&triplet, |o| o.scf.electronic_kt = Some(kt));
        let alpha = generated
            .electronic_state
            .alpha_density
            .clone()
            .expect("alpha");
        let beta = generated
            .electronic_state
            .beta_density
            .clone()
            .expect("beta");
        let overlap = generated.overlap.clone();
        let count = |p: &Matrix| p.trace_product(&overlap).expect("trace").round() as usize;
        let input = UnrestrictedScfInput {
            h_core: generated.h0.clone(),
            overlap: overlap.clone(),
            alpha_electrons: count(&alpha),
            beta_electrons: count(&beta),
            initial_alpha_density: None,
            initial_beta_density: None,
        };
        assert_eq!(
            (input.alpha_electrons, input.beta_electrons),
            (2, 0),
            "the fixture must have an empty beta channel"
        );
        let mut map = UnrestrictedFermiMap {
            input: &input,
            potential: &mut generated.scc_potential,
            eigen: crate::scf::GeneralizedEigenContext::new(&overlap).expect("S"),
            kt,
        };
        jacobian_gate(
            "smeared triplet, empty beta channel",
            &mut map,
            &[alpha, beta],
        );
    }

    #[test]
    fn the_newton_krylov_jacobian_is_exact_on_kpoint_cells() {
        // The full [2,1,1] grid (uniform weights, the unweighted filling) and
        // the time-reversal-reduced [3,1,1] grid (weighted filling).
        for (factors, reduce) in [([2, 1, 1], false), ([3, 1, 1], true)] {
            let crystal = water().with_cell(
                crate::periodic::Lattice::new([
                    [10.0, 0.0, 0.0],
                    [0.0, 10.0, 0.0],
                    [0.0, 0.0, 10.0],
                ])
                .expect("cell"),
            );
            let supercell = crate::periodic::supercell(&crystal, factors).expect("supercell");
            let mut generated = fixture(&supercell, |o| {
                o.kpoint_grid = Some(factors);
                o.reduce_kpoints_by_time_reversal = reduce;
            });
            let density = generated.electronic_state.density.clone().expect("density");
            let overlap = generated.overlap.clone();
            let input = ScfInput {
                h_core: generated.h0.clone(),
                overlap: overlap.clone(),
                electrons: density.trace_product(&overlap).expect("trace").round() as usize,
                initial_density: None,
            };
            let spec = KpointSpec::from_supercell_with_symmetry(
                supercell.cell().expect("cell"),
                factors,
                overlap.nrows(),
                reduce,
            )
            .expect("spec");
            let mut map = KpointMap {
                input: &input,
                potential: &mut generated.scc_potential,
                metric: super::super::kscf::PreparedKpointMetric::new(&input.overlap, &spec).expect("Bloch metric"),
                kt: 0.0,
            };
            jacobian_gate(
                &format!("k points {factors:?} (time reversal {reduce})"),
                &mut map,
                std::slice::from_ref(&density),
            );
        }
    }

    #[test]
    fn the_newton_krylov_jacobian_is_exact_under_divide_and_conquer() {
        let mut atoms = Vec::new();
        for index in 0..3 {
            let shift = index as f64 * 5.7;
            atoms.push(atom(8, [shift, 0.0, -0.143225]));
            atoms.push(atom(1, [shift, 1.489554, 1.136548]));
            atoms.push(atom(1, [shift, -1.489554, 1.136548]));
        }
        let chain = Molecule::new(atoms, 0).expect("water chain");
        let kt = 300.0 * 3.166_811_563e-6;
        let probe = fixture(&chain, |_| {});
        let ao_atom: Vec<usize> = probe
            .scc_potential
            .ao_shell
            .iter()
            .map(|&shell| probe.scc_potential.shell_atoms[shell])
            .collect();
        let partition = crate::dc::partition::partition(
            &chain,
            &crate::dc::partition::PartitionOptions::default(),
        )
        .expect("partition");
        let solver = std::sync::Arc::new(
            crate::dc::DcSolver::new(&partition, &ao_atom, kt).expect("solver"),
        );
        let mut generated = fixture(&chain, |o| {
            o.scf.electronic_kt = Some(kt);
            o.scf.dc = Some(solver.clone());
        });
        let density = generated.electronic_state.density.clone().expect("density");
        let overlap = generated.overlap.clone();
        let input = ScfInput {
            h_core: generated.h0.clone(),
            overlap: overlap.clone(),
            electrons: density.trace_product(&overlap).expect("trace").round() as usize,
            initial_density: None,
        };
        let mut map = DcMap {
            overlap: &overlap,
            potential: &mut generated.scc_potential,
            solver,
            electrons: vec![input.electrons],
            last_steps: Vec::new(),
            restricted_input: Some(&input),
            unrestricted_input: None,
        };
        jacobian_gate(
            "divide and conquer",
            &mut map,
            std::slice::from_ref(&density),
        );
    }

    /// The DC Jacobian against the production map on a partition with
    /// SEVERAL subsystems (the 3-water chain under a 3-bohr central radius:
    /// one water per central region, the neighbours in the buffer). The
    /// default partition puts that chain in ONE subsystem, where every pair
    /// weight is 1, `p ∘ S = S`, and the DC map is the molecular filling — so
    /// the DC-specific terms (the central-weighted count and its moving
    /// norms) are exercised only here. Returns `(reference Richardson ratio,
    /// relative error)`; the reference is three central differences, which
    /// must shrink by the O(h²) factor before the comparison means anything.
    fn dc_multi_subsystem_jacobian(kt: f64) -> (f64, f64) {
        let mut atoms = Vec::new();
        for index in 0..3 {
            let shift = index as f64 * 5.7;
            atoms.push(atom(8, [shift, 0.0, -0.143225]));
            atoms.push(atom(1, [shift, 1.489554, 1.136548]));
            atoms.push(atom(1, [shift, -1.489554, 1.136548]));
        }
        let chain = Molecule::new(atoms, 0).expect("water chain");
        let probe = fixture(&chain, |_| {});
        let ao_atom: Vec<usize> = probe
            .scc_potential
            .ao_shell
            .iter()
            .map(|&shell| probe.scc_potential.shell_atoms[shell])
            .collect();
        let partition = crate::dc::partition::partition(
            &chain,
            &crate::dc::partition::PartitionOptions {
                central_radius: 3.0,
                buffer_radius: 6.0,
                kind: crate::dc::partition::PartitionKind::Hard,
            },
        )
        .expect("partition");
        let solver = std::sync::Arc::new(
            crate::dc::DcSolver::new(&partition, &ao_atom, kt).expect("solver"),
        );
        assert!(
            solver.subsystem_count() >= 2,
            "non-vacuity: the partition must have several subsystems, got {}",
            solver.subsystem_count()
        );
        let mut generated = fixture(&chain, |o| {
            o.scf.electronic_kt = Some(kt);
            o.scf.dc = Some(solver.clone());
        });
        let density = generated.electronic_state.density.clone().expect("density");
        let overlap = generated.overlap.clone();
        let input = ScfInput {
            h_core: generated.h0.clone(),
            overlap: overlap.clone(),
            electrons: density.trace_product(&overlap).expect("trace").round() as usize,
            initial_density: None,
        };
        let subsystems = solver.subsystem_count();
        let mut map = DcMap {
            overlap: &overlap,
            potential: &mut generated.scc_potential,
            solver,
            electrons: vec![input.electrons],
            last_steps: Vec::new(),
            restricted_input: Some(&input),
            unrestricted_input: None,
        };
        let n = density.nrows();
        let (focks, _) = map.focks(std::slice::from_ref(&density)).expect("focks");
        let mut start = flatten(&focks);
        for (h, kick) in start.iter_mut().zip(noise(n * n, 5)) {
            *h += 1.0e-2 * kick;
        }
        let point = evaluate(&mut map, unflatten(&start, n).expect("start")).expect("point");
        let kernel = kernel_at(map.potential(), &point.densities).expect("kernel point");
        let v = flatten(&unflatten(&noise(start.len(), 17), n).expect("direction"));
        let jv = jacobian_action(&mut map, &point, &kernel, n, &v).expect("Jv");
        let mut central = |h: f64| -> Vec<f64> {
            let plus = evaluate(&mut map, shifted(&point, &v, h, n).expect("+"))
                .expect("R+")
                .residual;
            let minus = evaluate(&mut map, shifted(&point, &v, -h, n).expect("-"))
                .expect("R-")
                .residual;
            plus.iter()
                .zip(minus.iter())
                .map(|(p, m)| (p - m) / (2.0 * h))
                .collect()
        };
        let h = 1.0e-4;
        let (d1, d2, d4) = (central(h), central(0.5 * h), central(0.25 * h));
        let max_gap = |a: &[f64], b: &[f64]| {
            a.iter().zip(b.iter()).fold(0.0_f64, |worst, (x, y)| {
                let gap = (x - y).abs();
                if !(gap <= worst) { gap } else { worst }
            })
        };
        let ratio = max_gap(&d1, &d2) / max_gap(&d2, &d4);
        let richardson: Vec<f64> = d2
            .iter()
            .zip(d4.iter())
            .map(|(a, b)| (4.0 * b - a) / 3.0)
            .collect();
        let scale = richardson.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
        assert!(
            jv.iter().all(|x| x.is_finite()),
            "kT = {kt}: J v is not finite"
        );
        let error = max_gap(&jv, &richardson);
        eprintln!(
            "DM DC {subsystems} subsystems, kT = {kt:.3e}: reference Richardson ratio {ratio:.4}; \
             max |Jv − Richardson| {error:.3e} (scale {scale:.3e}, relative {:.3e})",
            error / scale
        );
        (ratio, error / scale)
    }

    #[test]
    fn the_dc_jacobian_is_exact_on_a_multi_subsystem_partition() {
        let (ratio, relative) = dc_multi_subsystem_jacobian(300.0 * 3.166_811_563e-6);
        assert!(
            (3.5..=4.5).contains(&ratio),
            "the reference is not smooth (ratio {ratio:.4})"
        );
        assert!(
            relative <= 1.0e-7,
            "the DC Jacobian is not the derivative of R: {relative:.3e}"
        );
    }

    /// kT = 0: the weighted aufbau puts a FRACTIONAL occupation
    /// `f_b = (N − Σ_{r<b} w_r)/w_b` on its boundary state, and the weights
    /// `w = f_s n_p` (the central-region norms) move with `H`, so `f_b` does.
    #[test]
    fn the_dc_jacobian_is_exact_at_zero_temperature() {
        let (ratio, relative) = dc_multi_subsystem_jacobian(0.0);
        assert!(
            (3.5..=4.5).contains(&ratio),
            "the kT = 0 DC reference is not smooth at this step (ratio {ratio:.4}): the gate \
             would measure the reference, not the Jacobian"
        );
        assert!(
            relative <= 1.0e-7,
            "the kT = 0 DC Jacobian is not the derivative of R: {relative:.3e}"
        );
    }
}
