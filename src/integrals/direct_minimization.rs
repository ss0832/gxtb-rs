// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Direct minimization of the SCF energy (theory §29): geometric direct
//! minimization (GDM), second-order SCF (SOSCF), and the DIIS hybrids
//! `adiis-cdiis-soscf` and `adiis-gdm`.
//!
//! The variable is the occupied–virtual rotation `κ` of the current orbitals,
//! `C(κ) = C exp(K)` with `K = [[0, −κᵀ], [κ, 0]]`, per spin channel for an
//! unrestricted state; `P = f C_o C_oᵀ` with `f = 2` (closed shell) or `1`
//! (per spin). The energy and Fock are the generated SCC potential's own
//! (`E(P)`, `F(P) = ∂E/∂P`, the SCC variables recomputed from `P`), so the
//! minimum is the SAME stationary point the Fock-mixing drivers converge to;
//! only the path differs. The gradient is `g = 2f C_vᵀ F C_o` (§29.2) and the
//! stop rule measures stationarity (§29.7).
//!
//! **SOSCF's Hessian action** is the exact expression of §29.3,
//! `Hκ = 2f[(F_vv κ − κ F_oo) + C_vᵀ 𝒦[δP(κ)] C_o]`, with `𝒦 = ∂F/∂P` the
//! ANALYTIC SCF kernel (`hessian::cpscf` closed shell, the coupled UCPHF
//! kernel per spin) evaluated AT THE CURRENT DENSITY: the geometry-only charge
//! tables come from the potential's [`KernelTemplate`] (built before the SCF
//! by the assignments the final state uses), the density-dependent entries
//! (density, Mulliken shell and atomic charges) from the current point.
//!
//! **GDM** is L-BFGS in the tangent space of the current point: after every
//! step the rotated orbitals are the new reference, stored step/gradient
//! pairs keep their `ov` coefficients along the step (the GDM transport) and
//! follow the pseudo-canonical `oo`/`vv` rotations, the initial inverse
//! Hessian is the orbital-energy-difference preconditioner.
//!
//! Scope: this module rotates integer-occupied orbitals (`kT = 0`, one
//! global eigenproblem). A smeared state (`kT > 0`), divide and conquer and
//! the `k`-point SCF run on the auxiliary-Hamiltonian engine of
//! `direct_aux` (theory §29.9–§29.11); the SCC-variable (Broyden) mixer
//! combines with any of them as the warm-up (theory §29.12).

use super::*;

/// The residual RMS at which a hybrid hands over from the DIIS phase to the
/// minimizer (theory §29.6). What is measured is each driver's own stop-rule
/// residual, NOT an orthonormalized one: the orbital-rotation driver compares
/// the RMS of the RAW AO-basis Roothaan commutator `FPS − SPF` (the
/// `residual_rms` every Fock-mixing driver reports), the auxiliary engine
/// `rms(F − H)`. The orthonormalized commutator is what the DIIS accelerator
/// is FED, not what this threshold reads.
pub(crate) const DIRECT_SWITCH_RESIDUAL: f64 = 1.0e-3;
/// Largest rotation angle a GDM step may take.
const MAX_ROTATION: f64 = 0.5;
/// L-BFGS pairs GDM keeps.
const GDM_HISTORY: usize = 8;
/// SOSCF's initial and largest trust radius (2-norm of `κ`).
const SOSCF_INITIAL_TRUST: f64 = 0.5;
const SOSCF_MAX_TRUST: f64 = 1.0;
/// Conjugate-gradient iterations per Newton step.
const SOSCF_MAX_CG: usize = 20;
/// The preconditioner floor, in units of `2f` Eh.
const PRECONDITIONER_FLOOR: f64 = 0.1;

/// Which minimizer a direct-minimization mixer runs, and which Fock
/// accelerator (if any) runs before it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Minimizer {
    Gdm,
    Soscf,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct DirectPlan {
    pub(crate) minimizer: Minimizer,
    pub(crate) warmup: Option<crate::accel::MixerKind>,
}

/// The plan of a direct-minimization mixer, `None` for a Fock accelerator.
pub(crate) fn direct_plan(kind: crate::accel::MixerKind) -> Option<DirectPlan> {
    use crate::accel::MixerKind;
    match kind {
        MixerKind::Gdm => Some(DirectPlan {
            minimizer: Minimizer::Gdm,
            warmup: None,
        }),
        MixerKind::Soscf => Some(DirectPlan {
            minimizer: Minimizer::Soscf,
            warmup: None,
        }),
        MixerKind::AdiisCdiisSoscf => Some(DirectPlan {
            minimizer: Minimizer::Soscf,
            warmup: Some(MixerKind::AdiisCdiis),
        }),
        MixerKind::AdiisGdm => Some(DirectPlan {
            minimizer: Minimizer::Gdm,
            warmup: Some(MixerKind::Adiis),
        }),
        MixerKind::AdiisCdiis | MixerKind::Legacy | MixerKind::Cdiis | MixerKind::Adiis => None,
    }
}

/// The geometry-only inputs of the exact SCF kernel (theory §29.3).
#[derive(Clone, Debug)]
pub(crate) struct KernelTemplate {
    pub(crate) state: crate::calculator::ElectronicState,
    pub(crate) options: crate::integrals::GeneratedScfOptions,
}

/// The kernel inputs at one density: the template with the density, the
/// spin densities (two channels) and the Mulliken shell and atomic charges
/// of the total density — exactly the entries the final state carries.
pub(crate) struct KernelAt {
    state: crate::calculator::ElectronicState,
    options: crate::integrals::GeneratedScfOptions,
    densities: Vec<Matrix>,
}

pub(crate) fn kernel_at(
    potential: &GeneratedSccPotential,
    densities: &[Matrix],
) -> Result<KernelAt> {
    let template = potential.kernel_template.as_ref().ok_or_else(|| {
        GxtbError::InvalidInput(
            "direct minimization: the exact-kernel template was not built (the mixer was not a \
             direct-minimization kind when the SCF was set up)"
                .to_string(),
        )
    })?;
    let mut state = template.state.clone();
    let total = match densities {
        [single] => single.clone(),
        [alpha, beta] => summed_spin_density(alpha, beta)?,
        _ => {
            return Err(GxtbError::InvalidInput(format!(
                "direct minimization: {} density channels",
                densities.len()
            )));
        }
    };
    let shell = mulliken_shell_charges(
        &potential.reference_shell_populations,
        &total,
        &potential.overlap,
        &potential.ao_shell,
    )?;
    let atomic = mulliken_atomic_charges(&shell, &potential.shell_atoms, potential.molecule.len())?;
    state.charge_shell_charges = Some(shell);
    state.atomic_charges = Some(atomic);
    state.density = Some(total);
    if let [alpha, beta] = densities {
        state.alpha_density = Some(alpha.clone());
        state.beta_density = Some(beta.clone());
    }
    Ok(KernelAt {
        state,
        options: template.options.clone(),
        densities: densities.to_vec(),
    })
}

/// `𝒦[δP]` per channel at the kernel point (analytic, theory §29.3).
pub(crate) fn apply_kernel(
    potential: &mut GeneratedSccPotential,
    at: &KernelAt,
    delta: &[Matrix],
) -> Result<Vec<Matrix>> {
    match (at.densities.as_slice(), delta) {
        ([_], [d]) => Ok(vec![crate::hessian::cpscf::cpscf_analytic_kernel_apply(
            &at.state,
            potential,
            &at.options,
            d,
        )?]),
        ([alpha, beta], [da, db]) => {
            let (ka, kb) = crate::hessian::cpscf_uhf::ucphf_analytic_kernel_apply(
                &at.state,
                potential,
                &at.options,
                alpha,
                beta,
                da,
                db,
            )?;
            Ok(vec![ka, kb])
        }
        _ => Err(GxtbError::InvalidInput(
            "direct minimization: kernel channels and directions disagree".to_string(),
        )),
    }
}

// ---------------------------------------------------------------------------
// The energy model: restricted (one channel, f = 2) or unrestricted (two, f = 1)
// ---------------------------------------------------------------------------

trait EnergyModel {
    /// `f`: 2 for a closed shell, 1 per spin channel.
    fn factor(&self) -> f64;
    /// Occupied orbitals per channel.
    fn occupied(&self) -> Vec<usize>;
    /// The channel Focks and the energy of the channel densities.
    fn evaluate(&mut self, densities: &[Matrix]) -> Result<(Vec<Matrix>, f64)>;
    /// The first Fock(s), built with the driver's initial SCC variables.
    fn initial_focks(
        &mut self,
        densities: &[Matrix],
        variables: &GeneratedSccVariables,
    ) -> Result<Vec<Matrix>>;
    /// The potential (for the exact kernel).
    fn potential(&mut self) -> &mut GeneratedSccPotential;
}

struct RestrictedModel<'a> {
    input: &'a ScfInput,
    potential: &'a mut GeneratedSccPotential,
}

impl EnergyModel for RestrictedModel<'_> {
    fn factor(&self) -> f64 {
        2.0
    }

    fn occupied(&self) -> Vec<usize> {
        vec![self.input.electrons / 2]
    }

    fn evaluate(&mut self, densities: &[Matrix]) -> Result<(Vec<Matrix>, f64)> {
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

    fn potential(&mut self) -> &mut GeneratedSccPotential {
        self.potential
    }
}

struct UnrestrictedModel<'a> {
    input: &'a UnrestrictedScfInput,
    potential: &'a mut GeneratedSccPotential,
}

impl EnergyModel for UnrestrictedModel<'_> {
    fn factor(&self) -> f64 {
        1.0
    }

    fn occupied(&self) -> Vec<usize> {
        vec![self.input.alpha_electrons, self.input.beta_electrons]
    }

    fn evaluate(&mut self, densities: &[Matrix]) -> Result<(Vec<Matrix>, f64)> {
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

    fn potential(&mut self) -> &mut GeneratedSccPotential {
        self.potential
    }
}

// ---------------------------------------------------------------------------
// Orbital algebra
// ---------------------------------------------------------------------------

/// `(n_v, n_o)` of every channel, and the flattened layout of `κ`
/// (channel by channel, `a`-major).
#[derive(Clone, Debug)]
struct Layout {
    n: usize,
    occupied: Vec<usize>,
}

impl Layout {
    fn blocks(&self) -> impl Iterator<Item = (usize, usize, usize)> + '_ {
        let mut offset = 0;
        self.occupied.iter().map(move |&n_o| {
            let start = offset;
            offset += (self.n - n_o) * n_o;
            (start, self.n - n_o, n_o)
        })
    }

    fn len(&self) -> usize {
        self.occupied.iter().map(|&n_o| (self.n - n_o) * n_o).sum()
    }
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
}

fn norm(a: &[f64]) -> f64 {
    dot(a, a).sqrt()
}

fn max_abs(a: &[f64]) -> f64 {
    a.iter().fold(0.0_f64, |m, v| m.max(v.abs()))
}

/// `P = f C_o C_oᵀ`.
fn channel_density(coefficients: &Matrix, n_o: usize, factor: f64) -> Matrix {
    let n = coefficients.nrows();
    let mut density = Matrix::zeros(n, n);
    for mu in 0..n {
        for nu in 0..=mu {
            let mut value = 0.0;
            for i in 0..n_o {
                value += coefficients[(mu, i)] * coefficients[(nu, i)];
            }
            density[(mu, nu)] = factor * value;
            density[(nu, mu)] = factor * value;
        }
    }
    density
}

/// The eigenvectors of a symmetric matrix (identity metric), ascending.
fn symmetric_eigen(matrix: &Matrix) -> Result<crate::scf::EigenDecomposition> {
    generalized_symmetric_eigen(matrix, &Matrix::identity(matrix.nrows()))
}

/// Rotate `C` to the pseudo-canonical basis of `F` (the eigenvectors of its
/// `oo` and `vv` MO blocks; `P` does not move) and return the rotated
/// orbitals, the two rotations and the orbital energies `(ε_o, ε_v)`.
struct PseudoCanonical {
    coefficients: Matrix,
    u_o: Matrix,
    u_v: Matrix,
    eps_o: Vec<f64>,
    eps_v: Vec<f64>,
    /// `C_vᵀ F C_o` in the rotated basis.
    f_vo: Matrix,
}

fn pseudo_canonical(coefficients: &Matrix, fock: &Matrix, n_o: usize) -> Result<PseudoCanonical> {
    let n = coefficients.nrows();
    let n_v = n - n_o;
    let f_mo = coefficients.transpose().mul(fock)?.mul(coefficients)?;
    let block = |rows: std::ops::Range<usize>, cols: std::ops::Range<usize>| {
        let mut out = Matrix::zeros(rows.len(), cols.len());
        for (r, i) in rows.clone().enumerate() {
            for (c, j) in cols.clone().enumerate() {
                out[(r, c)] = f_mo[(i, j)];
            }
        }
        out
    };
    let (u_o, eps_o) = if n_o > 0 {
        let mut f_oo = block(0..n_o, 0..n_o);
        f_oo.symmetrize();
        let eigen = symmetric_eigen(&f_oo)?;
        (eigen.vectors, eigen.values)
    } else {
        (Matrix::zeros(0, 0), Vec::new())
    };
    let (u_v, eps_v) = if n_v > 0 {
        let mut f_vv = block(n_o..n, n_o..n);
        f_vv.symmetrize();
        let eigen = symmetric_eigen(&f_vv)?;
        (eigen.vectors, eigen.values)
    } else {
        (Matrix::zeros(0, 0), Vec::new())
    };
    let mut rotated = Matrix::zeros(n, n);
    for mu in 0..n {
        for p in 0..n_o {
            let mut value = 0.0;
            for i in 0..n_o {
                value += coefficients[(mu, i)] * u_o[(i, p)];
            }
            rotated[(mu, p)] = value;
        }
        for q in 0..n_v {
            let mut value = 0.0;
            for a in 0..n_v {
                value += coefficients[(mu, n_o + a)] * u_v[(a, q)];
            }
            rotated[(mu, n_o + q)] = value;
        }
    }
    let f_vo_raw = block(n_o..n, 0..n_o);
    let f_vo = if n_o > 0 && n_v > 0 {
        u_v.transpose().mul(&f_vo_raw)?.mul(&u_o)?
    } else {
        Matrix::zeros(n_v, n_o)
    };
    Ok(PseudoCanonical {
        coefficients: rotated,
        u_o,
        u_v,
        eps_o,
        eps_v,
        f_vo,
    })
}

/// `v ← U_vᵀ v U_o` on one channel block of a flattened vector.
fn transport_block(values: &mut [f64], u_v: &Matrix, u_o: &Matrix, n_v: usize, n_o: usize) {
    if n_v == 0 || n_o == 0 {
        return;
    }
    let mut block = Matrix::zeros(n_v, n_o);
    for a in 0..n_v {
        for i in 0..n_o {
            block[(a, i)] = values[a * n_o + i];
        }
    }
    let mut out = Matrix::zeros(n_v, n_o);
    for b in 0..n_v {
        for j in 0..n_o {
            let mut value = 0.0;
            for a in 0..n_v {
                let ua = u_v[(a, b)];
                if ua == 0.0 {
                    continue;
                }
                for i in 0..n_o {
                    value += ua * block[(a, i)] * u_o[(i, j)];
                }
            }
            out[(b, j)] = value;
        }
    }
    for b in 0..n_v {
        for j in 0..n_o {
            values[b * n_o + j] = out[(b, j)];
        }
    }
}

/// `exp(K)` of `K = [[0, −κᵀ], [κ, 0]]` (see [`orthogonal_exponential`]).
fn rotation(kappa: &[f64], n: usize, n_o: usize) -> Result<Matrix> {
    let n_v = n - n_o;
    let mut k = Matrix::zeros(n, n);
    for a in 0..n_v {
        for i in 0..n_o {
            let value = kappa[a * n_o + i];
            k[(n_o + a, i)] = value;
            k[(i, n_o + a)] = -value;
        }
    }
    orthogonal_exponential(&k)
}

/// `exp(K)` of an antisymmetric `K` by scaling and squaring of a Taylor
/// series (`‖K‖ ≤ ¼` after scaling), polished once by Newton–Schulz towards
/// orthogonality. Shared by the orbital rotations here and the ROKS
/// rotations of [`super::roks`].
pub(crate) fn orthogonal_exponential(k: &Matrix) -> Result<Matrix> {
    let n = k.nrows();
    let row_norm = (0..n)
        .map(|r| (0..n).map(|c| k[(r, c)].abs()).sum::<f64>())
        .fold(0.0_f64, f64::max);
    let mut squarings = 0;
    let mut scale = 1.0;
    while row_norm * scale > 0.25 {
        scale *= 0.5;
        squarings += 1;
    }
    let a = k.scaled(scale);
    let mut result = Matrix::identity(n);
    let mut term = Matrix::identity(n);
    for order in 1..=18 {
        term = term.mul(&a)?.scaled(1.0 / order as f64);
        if term.max_abs() < 1.0e-18 {
            break;
        }
        result.add_assign(&term)?;
    }
    for _ in 0..squarings {
        result = result.mul(&result)?;
    }
    // One Newton–Schulz step: E ← E (3I − EᵀE) / 2.
    let mut correction = Matrix::identity(n).scaled(3.0);
    correction.add_scaled_assign(&result.transpose().mul(&result)?, -1.0)?;
    Ok(result.mul(&correction)?.scaled(0.5))
}

/// The state of every channel at one point.
struct Point {
    coefficients: Vec<Matrix>,
    densities: Vec<Matrix>,
    focks: Vec<Matrix>,
    energy: f64,
}

fn point_from<M: EnergyModel>(model: &mut M, coefficients: Vec<Matrix>) -> Result<Point> {
    let factor = model.factor();
    let occupied = model.occupied();
    let densities: Vec<Matrix> = coefficients
        .iter()
        .zip(occupied.iter())
        .map(|(c, &n_o)| channel_density(c, n_o, factor))
        .collect();
    let (focks, energy) = model.evaluate(&densities)?;
    Ok(Point {
        coefficients,
        densities,
        focks,
        energy,
    })
}

fn rotated_point<M: EnergyModel>(
    model: &mut M,
    layout: &Layout,
    coefficients: &[Matrix],
    kappa: &[f64],
) -> Result<Point> {
    let mut rotated = Vec::with_capacity(coefficients.len());
    for ((start, n_v, n_o), c) in layout.blocks().zip(coefficients.iter()) {
        if n_v == 0 || n_o == 0 {
            rotated.push(c.clone());
            continue;
        }
        let r = rotation(&kappa[start..start + n_v * n_o], layout.n, n_o)?;
        rotated.push(c.mul(&r)?);
    }
    point_from(model, rotated)
}

fn rms_channels(matrices: &[Matrix]) -> f64 {
    let count: usize = matrices.iter().map(|m| m.data().len()).sum();
    if count == 0 {
        return 0.0;
    }
    let sum: f64 = matrices
        .iter()
        .flat_map(|m| m.data().iter())
        .map(|v| v * v)
        .sum();
    (sum / count as f64).sqrt()
}

fn commutator_rms(point: &Point, overlap: &Matrix) -> Result<f64> {
    let residuals = point
        .focks
        .iter()
        .zip(point.densities.iter())
        .map(|(f, p)| generated_fock_commutator_residual(f, p, overlap))
        .collect::<Result<Vec<_>>>()?;
    Ok(rms_channels(&residuals))
}

fn density_change(a: &[Matrix], b: &[Matrix]) -> Result<f64> {
    let differences = a
        .iter()
        .zip(b.iter())
        .map(|(x, y)| x.sub(y))
        .collect::<Result<Vec<_>>>()?;
    Ok(rms_channels(&differences))
}

/// Aufbau orbitals of every channel's Fock.
fn aufbau(
    eigen_context: &crate::scf::GeneralizedEigenContext,
    focks: &[Matrix],
) -> Result<Vec<Matrix>> {
    focks
        .iter()
        .map(|f| Ok(eigen_context.eigen(f)?.vectors))
        .collect()
}

/// What the minimizer returns to the driver.
pub(crate) struct DirectOutcome {
    pub(crate) densities: Vec<Matrix>,
    pub(crate) focks: Vec<Matrix>,
    pub(crate) energy: f64,
    pub(crate) cycles: usize,
    pub(crate) converged: bool,
    pub(crate) history: Vec<ScfCycleInfo>,
}

struct Tracker<'a> {
    options: &'a ScfOptions,
    history: Vec<ScfCycleInfo>,
    previous_energy: Option<f64>,
    previous_densities: Option<Vec<Matrix>>,
}

impl Tracker<'_> {
    /// Record one iteration at `point`; `true` when the stop rule holds.
    fn record(
        &mut self,
        cycle: usize,
        point: &Point,
        overlap: &Matrix,
        label: &str,
    ) -> Result<bool> {
        let residual_rms = commutator_rms(point, overlap)?;
        let energy_delta = self
            .previous_energy
            .map(|previous| (point.energy - previous).abs())
            .unwrap_or(f64::INFINITY);
        let density_rms = match &self.previous_densities {
            Some(previous) => density_change(&point.densities, previous)?,
            None => f64::INFINITY,
        };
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
                 dP={density_rms:>12.4e} residual={residual_rms:>12.4e}",
                point.energy
            );
        }
        self.previous_energy = Some(point.energy);
        self.previous_densities = Some(point.densities.clone());
        Ok(energy_delta <= self.options.energy_tolerance
            && density_rms <= self.options.density_tolerance
            && residual_rms <= self.options.residual_tolerance)
    }
}

// ---------------------------------------------------------------------------
// The driver
// ---------------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
fn minimize<M: EnergyModel>(
    model: &mut M,
    overlap: &Matrix,
    options: &ScfOptions,
    plan: DirectPlan,
    initial_densities: Vec<Matrix>,
    initial_variables: &GeneratedSccVariables,
) -> Result<DirectOutcome> {
    let eigen_context = crate::scf::GeneralizedEigenContext::new(overlap)?;
    let n = overlap.nrows();
    let factor = model.factor();
    let occupied = model.occupied();
    let layout = Layout {
        n,
        occupied: occupied.clone(),
    };
    let mut tracker = Tracker {
        options,
        history: Vec::new(),
        previous_energy: None,
        previous_densities: None,
    };
    let finish =
        |tracker: Tracker<'_>, point: Point, cycles: usize, converged: bool| DirectOutcome {
            densities: point.densities,
            focks: point.focks,
            energy: point.energy,
            cycles,
            converged,
            history: tracker.history,
        };

    // Cycle 1's Fock is built with the driver's initial SCC variables, as the
    // Fock-mixing drivers build it.
    let first_focks = model.initial_focks(&initial_densities, initial_variables)?;
    let mut cycle = 0;
    let mut coefficients = aufbau(&eigen_context, &first_focks)?;

    // --- The DIIS warm-up of a hybrid (theory §29.6). ---------------------
    if let Some(kind) = plan.warmup {
        let mut accelerator = make_fock_accelerator(kind, options)?.ok_or_else(|| {
            GxtbError::InvalidInput(format!(
                "the warm-up mixer '{}' of a direct-minimization hybrid is not a Fock accelerator",
                kind.label()
            ))
        })?;
        let mut densities = initial_densities;
        let mut target_focks = first_focks;
        loop {
            cycle += 1;
            if cycle > 1 {
                let (focks, energy) = model.evaluate(&densities)?;
                target_focks = focks;
                let point = Point {
                    coefficients: coefficients.clone(),
                    densities: densities.clone(),
                    focks: target_focks.clone(),
                    energy,
                };
                if tracker.record(cycle, &point, overlap, "diis")? {
                    return Ok(finish(tracker, point, cycle, true));
                }
                if tracker
                    .history
                    .last()
                    .is_some_and(|info| info.residual_rms < DIRECT_SWITCH_RESIDUAL)
                {
                    coefficients = aufbau(&eigen_context, &target_focks)?;
                    break;
                }
            }
            if cycle >= options.max_cycles {
                let (focks, energy) = model.evaluate(&densities)?;
                let point = Point {
                    coefficients,
                    densities,
                    focks,
                    energy,
                };
                return Ok(finish(tracker, point, cycle, false));
            }
            let raw = target_focks
                .iter()
                .zip(densities.iter())
                .map(|(f, p)| generated_fock_commutator_residual(f, p, overlap))
                .collect::<Result<Vec<_>>>()?;
            let orthonormal = raw
                .iter()
                .map(|r| eigen_context.orthonormalize(r))
                .collect::<Result<Vec<_>>>()?;
            let flatten = |matrices: &[Matrix]| -> Vec<f64> {
                matrices
                    .iter()
                    .flat_map(|m| m.data().iter().copied())
                    .collect()
            };
            let mixed = accelerator.advance(crate::accel::MixInput {
                fock: &flatten(&target_focks),
                density: &flatten(&densities),
                residual: &flatten(&orthonormal),
            })?;
            let mut mixed_focks = Vec::with_capacity(occupied.len());
            for channel in 0..occupied.len() {
                let mut fock =
                    Matrix::from_vec(n, n, mixed[channel * n * n..(channel + 1) * n * n].to_vec())?;
                fock.symmetrize();
                mixed_focks.push(fock);
            }
            coefficients = aufbau(&eigen_context, &mixed_focks)?;
            densities = coefficients
                .iter()
                .zip(occupied.iter())
                .map(|(c, &n_o)| channel_density(c, n_o, factor))
                .collect();
        }
    }

    // --- The minimizer. ----------------------------------------------------
    let mut point = point_from(model, coefficients)?;
    let mut trust = SOSCF_INITIAL_TRUST;
    let mut history: Vec<(Vec<f64>, Vec<f64>)> = Vec::new();
    let mut previous: Option<(Vec<f64>, Vec<f64>)> = None; // (step, gradient)
    loop {
        cycle += 1;
        let label = match plan.minimizer {
            Minimizer::Gdm => "gdm",
            Minimizer::Soscf => "soscf",
        };
        if tracker.record(cycle, &point, overlap, label)? {
            return Ok(finish(tracker, point, cycle, true));
        }
        if cycle >= options.max_cycles {
            return Ok(finish(tracker, point, cycle, false));
        }
        // Pseudo-canonical frame, gradient and preconditioner.
        let mut gradient = vec![0.0; layout.len()];
        let mut diagonal = vec![0.0; layout.len()];
        let mut canonical = Vec::with_capacity(occupied.len());
        for (channel, (start, n_v, n_o)) in layout.blocks().enumerate() {
            let pc = pseudo_canonical(&point.coefficients[channel], &point.focks[channel], n_o)?;
            for a in 0..n_v {
                for i in 0..n_o {
                    gradient[start + a * n_o + i] = 2.0 * factor * pc.f_vo[(a, i)];
                    diagonal[start + a * n_o + i] = (2.0 * factor * (pc.eps_v[a] - pc.eps_o[i]))
                        .max(2.0 * factor * PRECONDITIONER_FLOOR);
                }
            }
            if let Some((step, grad)) = previous.as_mut() {
                transport_block(
                    &mut step[start..start + n_v * n_o],
                    &pc.u_v,
                    &pc.u_o,
                    n_v,
                    n_o,
                );
                transport_block(
                    &mut grad[start..start + n_v * n_o],
                    &pc.u_v,
                    &pc.u_o,
                    n_v,
                    n_o,
                );
            }
            for (s, y) in history.iter_mut() {
                transport_block(&mut s[start..start + n_v * n_o], &pc.u_v, &pc.u_o, n_v, n_o);
                transport_block(&mut y[start..start + n_v * n_o], &pc.u_v, &pc.u_o, n_v, n_o);
            }
            canonical.push(pc);
        }
        point.coefficients = canonical.iter().map(|pc| pc.coefficients.clone()).collect();

        let next = match plan.minimizer {
            Minimizer::Gdm => gdm_step(
                model,
                &layout,
                &point,
                &gradient,
                &diagonal,
                &mut history,
                &mut previous,
            )?,
            Minimizer::Soscf => soscf_step(
                model, &layout, &point, &canonical, &gradient, &diagonal, &mut trust,
            )?,
        };
        point = next;
    }
}

/// One GDM iteration (theory §29.5): the L-BFGS direction with the
/// preconditioner as initial inverse Hessian, capped, with a backtracking
/// line search on the energy.
fn gdm_step<M: EnergyModel>(
    model: &mut M,
    layout: &Layout,
    point: &Point,
    gradient: &[f64],
    diagonal: &[f64],
    history: &mut Vec<(Vec<f64>, Vec<f64>)>,
    previous: &mut Option<(Vec<f64>, Vec<f64>)>,
) -> Result<Point> {
    if let Some((step, grad)) = previous.take() {
        let y: Vec<f64> = gradient
            .iter()
            .zip(grad.iter())
            .map(|(g, h)| g - h)
            .collect();
        let sy = dot(&step, &y);
        if sy > 1.0e-12 * norm(&step) * norm(&y) {
            if history.len() == GDM_HISTORY {
                history.remove(0);
            }
            history.push((step, y));
        }
    }
    let lbfgs = |history: &[(Vec<f64>, Vec<f64>)]| -> Vec<f64> {
        let mut q = gradient.to_vec();
        let mut alphas = Vec::with_capacity(history.len());
        for (s, y) in history.iter().rev() {
            let rho = 1.0 / dot(y, s);
            let alpha = rho * dot(s, &q);
            for (qk, yk) in q.iter_mut().zip(y.iter()) {
                *qk -= alpha * yk;
            }
            alphas.push((rho, alpha));
        }
        let mut r: Vec<f64> = q.iter().zip(diagonal.iter()).map(|(v, d)| v / d).collect();
        for ((s, y), (rho, alpha)) in history.iter().zip(alphas.iter().rev()) {
            let beta = rho * dot(y, &r);
            for (rk, sk) in r.iter_mut().zip(s.iter()) {
                *rk += sk * (alpha - beta);
            }
        }
        r.iter().map(|v| -v).collect()
    };
    let cap = |direction: Vec<f64>| -> Vec<f64> {
        let largest = max_abs(&direction);
        if largest > MAX_ROTATION {
            direction
                .iter()
                .map(|v| v * MAX_ROTATION / largest)
                .collect()
        } else {
            direction
        }
    };
    let noise = 1.0e-12 * point.energy.abs().max(1.0);
    for attempt in 0..2 {
        let mut direction = if attempt == 0 {
            lbfgs(history)
        } else {
            history.clear();
            gradient
                .iter()
                .zip(diagonal.iter())
                .map(|(g, d)| -g / d)
                .collect()
        };
        if dot(&direction, gradient) >= 0.0 {
            history.clear();
            direction = gradient
                .iter()
                .zip(diagonal.iter())
                .map(|(g, d)| -g / d)
                .collect();
        }
        let direction = cap(direction);
        let slope = dot(&direction, gradient);
        let mut t = 1.0;
        for _ in 0..5 {
            let step: Vec<f64> = direction.iter().map(|v| t * v).collect();
            let trial = rotated_point(model, layout, &point.coefficients, &step)?;
            if trial.energy <= point.energy + 1.0e-4 * t * slope + noise {
                *previous = Some((step, gradient.to_vec()));
                return Ok(trial);
            }
            t *= 0.5;
        }
    }
    Err(GxtbError::InvalidInput(
        "GDM: no step along the preconditioned steepest descent lowers the energy (a saddle \
         point of the orbital-rotation energy, or noise above the gradient)"
            .to_string(),
    ))
}

/// The Hessian action of theory §29.3 at a point already in its
/// pseudo-canonical frame: the orbital part `2f(ε_a − ε_i)v` and the kernel
/// part `2f C_vᵀ 𝒦[δP(v)] C_o` with the ANALYTIC kernel at the point's density
/// (`kernel`, built once per point by [`kernel_at`]).
fn hessian_action<M: EnergyModel>(
    model: &mut M,
    layout: &Layout,
    point: &Point,
    canonical: &[PseudoCanonical],
    kernel: &KernelAt,
    v: &[f64],
) -> Result<Vec<f64>> {
    let factor = model.factor();
    let mut out = vec![0.0; layout.len()];
    for (channel, (start, n_v, n_o)) in layout.blocks().enumerate() {
        let pc = &canonical[channel];
        for a in 0..n_v {
            for i in 0..n_o {
                let k = start + a * n_o + i;
                out[k] = 2.0 * factor * (pc.eps_v[a] - pc.eps_o[i]) * v[k];
            }
        }
    }
    let mut delta = Vec::with_capacity(layout.occupied.len());
    for (channel, (start, n_v, n_o)) in layout.blocks().enumerate() {
        let c = &point.coefficients[channel];
        let n = layout.n;
        let mut dp = Matrix::zeros(n, n);
        for mu in 0..n {
            for nu in 0..n {
                let mut value = 0.0;
                for a in 0..n_v {
                    let cva = c[(mu, n_o + a)];
                    for i in 0..n_o {
                        value += cva * v[start + a * n_o + i] * c[(nu, i)];
                    }
                }
                dp[(mu, nu)] += factor * value;
                dp[(nu, mu)] += factor * value;
            }
        }
        delta.push(dp);
    }
    let kernels = apply_kernel(model.potential(), kernel, &delta)?;
    for (channel, (start, n_v, n_o)) in layout.blocks().enumerate() {
        let c = &point.coefficients[channel];
        let projected = c.transpose().mul(&kernels[channel])?.mul(c)?;
        for a in 0..n_v {
            for i in 0..n_o {
                out[start + a * n_o + i] += 2.0 * factor * projected[(n_o + a, i)];
            }
        }
    }
    Ok(out)
}

/// The Steihaug–Toint truncated conjugate gradients of theory §29.4 for the
/// Newton equation `H s = −g` inside `‖s‖ ≤ trust`, preconditioned by the
/// positive `diagonal`: stop at the boundary, on non-positive curvature
/// (walking to the boundary along it), or at the forcing residual
/// `min(‖g‖, 0.1)·‖g‖`. Returns `(s, H s)`. `action` applies `H`. Shared by
/// SOSCF here and the ROKS SCF of [`super::roks`].
pub(crate) fn steihaug_toint(
    gradient: &[f64],
    diagonal: &[f64],
    trust: f64,
    mut action: impl FnMut(&[f64]) -> Result<Vec<f64>>,
) -> Result<(Vec<f64>, Vec<f64>)> {
    let g_norm = norm(gradient);
    let forcing = g_norm.min(0.1);
    let mut s = vec![0.0; gradient.len()];
    let mut hs = vec![0.0; gradient.len()];
    let mut r: Vec<f64> = gradient.iter().map(|g| -g).collect();
    let mut z: Vec<f64> = r.iter().zip(diagonal.iter()).map(|(x, d)| x / d).collect();
    let mut p = z.clone();
    let mut rz = dot(&r, &z);
    for _ in 0..SOSCF_MAX_CG {
        let hp = action(&p)?;
        let curvature = dot(&p, &hp);
        let to_boundary = |s: &[f64], p: &[f64], radius: f64| -> f64 {
            let (ss, sp, pp) = (dot(s, s), dot(s, p), dot(p, p));
            (-sp + (sp * sp + pp * (radius * radius - ss)).max(0.0).sqrt()) / pp
        };
        if curvature <= 0.0 {
            let tau = to_boundary(&s, &p, trust);
            for k in 0..s.len() {
                s[k] += tau * p[k];
                hs[k] += tau * hp[k];
            }
            break;
        }
        let alpha = rz / curvature;
        let next: Vec<f64> = s.iter().zip(p.iter()).map(|(x, y)| x + alpha * y).collect();
        if norm(&next) >= trust {
            let tau = to_boundary(&s, &p, trust);
            for k in 0..s.len() {
                s[k] += tau * p[k];
                hs[k] += tau * hp[k];
            }
            break;
        }
        s = next;
        for k in 0..s.len() {
            hs[k] += alpha * hp[k];
            r[k] -= alpha * hp[k];
        }
        if norm(&r) <= forcing * g_norm {
            break;
        }
        z = r.iter().zip(diagonal.iter()).map(|(x, d)| x / d).collect();
        let rz_next = dot(&r, &z);
        let beta = rz_next / rz;
        rz = rz_next;
        for k in 0..p.len() {
            p[k] = z[k] + beta * p[k];
        }
    }
    Ok((s, hs))
}

/// [`steihaug_toint`] in the inner product `⟨a, b⟩ = Σ w a b`, `w ≥ 0`: the
/// coupled orbital and occupation problem of a Mermin free energy, whose
/// variables are level shifts weighted by the Fermi slope. A component of
/// vanishing weight moves no density and is still followed, so no division by
/// a slope occurs anywhere.
pub(crate) fn weighted_newton_step(
    gradient: &[f64],
    diagonal: &[f64],
    weights: &[f64],
    trust: f64,
    mut action: impl FnMut(&[f64]) -> Result<Vec<f64>>,
) -> Result<(Vec<f64>, Vec<f64>)> {
    let dot = |a: &[f64], b: &[f64]| weighted_dot(weights, a, b);
    let precondition =
        |r: &[f64]| -> Vec<f64> { r.iter().zip(diagonal).map(|(v, d)| v / d).collect() };
    let mut step = vec![0.0; gradient.len()];
    let mut image = vec![0.0; gradient.len()];
    let mut residual: Vec<f64> = gradient.iter().map(|g| -g).collect();
    let start = dot(&residual, &residual).sqrt();
    // The forcing term keeps the outer convergence superlinear.
    let target = start * start.clamp(1.0e-4, 0.1);
    let mut z = precondition(&residual);
    let mut p = z.clone();
    let mut rz = dot(&residual, &z);
    for _ in 0..SOSCF_MAX_CG {
        if !(rz > 0.0) {
            break;
        }
        let hp = action(&p)?;
        let curvature = dot(&p, &hp);
        let (pp, sp, ss) = (dot(&p, &p), dot(&step, &p), dot(&step, &step));
        let boundary = (-sp
            + (sp * sp + pp * (trust * trust - ss).max(0.0))
                .max(0.0)
                .sqrt())
            / pp;
        let newton = if curvature > 0.0 {
            rz / curvature
        } else {
            f64::INFINITY
        };
        let alpha = newton.min(boundary);
        for k in 0..step.len() {
            step[k] += alpha * p[k];
            image[k] += alpha * hp[k];
            residual[k] -= alpha * hp[k];
        }
        if newton >= boundary || dot(&residual, &residual).sqrt() <= target {
            break;
        }
        z = precondition(&residual);
        let next = dot(&residual, &z);
        let beta = next / rz;
        rz = next;
        for k in 0..p.len() {
            p[k] = z[k] + beta * p[k];
        }
    }
    Ok((step, image))
}

pub(crate) fn weighted_dot(weights: &[f64], a: &[f64], b: &[f64]) -> f64 {
    a.iter()
        .zip(b)
        .zip(weights)
        .map(|((x, y), w)| w * x * y)
        .sum()
}

/// One SOSCF iteration (theory §29.4): Steihaug–Toint truncated conjugate
/// gradients on the Newton equation inside the trust region, with the
/// actual-versus-predicted ratio updating the radius.
fn soscf_step<M: EnergyModel>(
    model: &mut M,
    layout: &Layout,
    point: &Point,
    canonical: &[PseudoCanonical],
    gradient: &[f64],
    diagonal: &[f64],
    trust: &mut f64,
) -> Result<Point> {
    let kernel = kernel_at(model.potential(), &point.densities)?;
    for _ in 0..8 {
        let (s, hs) = steihaug_toint(gradient, diagonal, *trust, |p| {
            hessian_action(model, layout, point, canonical, &kernel, p)
        })?;
        let predicted = dot(gradient, &s) + 0.5 * dot(&s, &hs);
        let trial = rotated_point(model, layout, &point.coefficients, &s)?;
        let actual = trial.energy - point.energy;
        let noise = 1.0e-12 * point.energy.abs().max(1.0);
        let step_norm = norm(&s);
        if actual > noise || !trial.energy.is_finite() {
            *trust = (0.25 * step_norm).max(1.0e-8);
            continue;
        }
        let ratio = if predicted < 0.0 {
            actual / predicted
        } else {
            1.0
        };
        if ratio < 0.25 {
            *trust = (0.25 * step_norm).max(1.0e-8);
        } else if ratio > 0.75 && step_norm >= 0.99 * *trust {
            *trust = (2.0 * *trust).min(SOSCF_MAX_TRUST);
        }
        return Ok(trial);
    }
    Err(GxtbError::InvalidInput(
        "SOSCF: eight trust-region shrinks without an energy-lowering step (the trust radius \
         collapsed; the orbital-rotation energy is not locally convex here)"
            .to_string(),
    ))
}

// ---------------------------------------------------------------------------
// The two entry points the Fock-mixing drivers delegate to.
// ---------------------------------------------------------------------------

/// The restricted direct-minimization SCF: orbital rotations at `kT = 0`,
/// the auxiliary-Hamiltonian engine under DC or at `kT > 0`.
pub(crate) fn run_generated_direct_minimization(
    input: &ScfInput,
    potential: &mut GeneratedSccPotential,
    options: &ScfOptions,
    initial_variables: GeneratedSccVariables,
    plan: DirectPlan,
) -> Result<ScfResult> {
    if !input.electrons.is_multiple_of(2) {
        return Err(GxtbError::InvalidInput(format!(
            "restricted direct minimization needs an even electron count, got {}",
            input.electrons
        )));
    }
    let n = input.h_core.nrows();
    let mut density = input
        .initial_density
        .clone()
        .unwrap_or_else(|| Matrix::zeros(n, n));
    density.symmetrize();
    let eigen_context = crate::scf::GeneralizedEigenContext::new(&input.overlap)?;
    let kt = options.resolved_electronic_kt();
    if let Some(solver) = options.dc.clone() {
        let mut map = super::direct_aux::DcMap {
            overlap: &input.overlap,
            potential,
            solver,
            electrons: vec![input.electrons],
            last_steps: Vec::new(),
            restricted_input: Some(input),
            unrestricted_input: None,
        };
        let outcome = super::direct_aux::minimize_auxiliary(
            &mut map,
            &input.overlap,
            options,
            plan,
            vec![density],
            &initial_variables,
        )?;
        // The DC outputs of the FINAL auxiliary Hamiltonian (a trial point
        // may have been the last one evaluated).
        super::direct_aux::AuxiliaryMap::densities(&mut map, &outcome.point.hamiltonians)?;
        let step = map
            .last_steps
            .pop()
            .ok_or_else(|| GxtbError::InvalidInput("the DC map returned no step".to_string()))?;
        let subsystem_count = options
            .dc
            .as_ref()
            .map_or(0, |solver| solver.subsystem_count());
        let mut point = outcome.point;
        return Ok(ScfResult {
            energy_electronic: point.energy,
            density: point.densities.remove(0),
            fock: point.focks.remove(0),
            orbital_energies: step.pooled_orbital_energies,
            cycles: outcome.cycles,
            converged: outcome.converged,
            history: outcome.history,
            dc: Some(crate::scf::DcScfOutputs {
                energy_weighted_density: step.energy_weighted_density,
                fermi_level: step.fermi_level,
                entropy_term: step.entropy_term,
                subsystem_count,
            }),
        });
    }
    if kt > 0.0 {
        let mut map = super::direct_aux::RestrictedFermiMap {
            input,
            potential,
            eigen: crate::scf::GeneralizedEigenContext::new(&input.overlap)?,
            kt,
        };
        let outcome = super::direct_aux::minimize_auxiliary(
            &mut map,
            &input.overlap,
            options,
            plan,
            vec![density],
            &initial_variables,
        )?;
        let mut point = outcome.point;
        let fock = point.focks.remove(0);
        let orbital_energies = eigen_context.eigen(&fock)?.values;
        return Ok(ScfResult {
            energy_electronic: point.energy,
            density: point.densities.remove(0),
            fock,
            orbital_energies,
            cycles: outcome.cycles,
            converged: outcome.converged,
            history: outcome.history,
            dc: None,
        });
    }
    let mut model = RestrictedModel { input, potential };
    let outcome = minimize(
        &mut model,
        &input.overlap,
        options,
        plan,
        vec![density],
        &initial_variables,
    )?;
    let fock = outcome.focks.into_iter().next().ok_or_else(|| {
        GxtbError::InvalidInput("direct minimization returned no Fock".to_string())
    })?;
    let density = outcome.densities.into_iter().next().ok_or_else(|| {
        GxtbError::InvalidInput("direct minimization returned no density".to_string())
    })?;
    let orbital_energies = eigen_context.eigen(&fock)?.values;
    Ok(ScfResult {
        energy_electronic: outcome.energy,
        density,
        fock,
        orbital_energies,
        cycles: outcome.cycles,
        converged: outcome.converged,
        history: outcome.history,
        dc: None,
    })
}

/// The unrestricted direct-minimization SCF (same routing as the restricted
/// one; DC runs one step per spin at occupancy 1, each against its own count;
/// a mesh in `kpoints` takes the auxiliary engine at every temperature).
pub(crate) fn run_generated_unrestricted_direct_minimization(
    input: &UnrestrictedScfInput,
    potential: &mut GeneratedSccPotential,
    options: &ScfOptions,
    initial_variables: GeneratedSccVariables,
    plan: DirectPlan,
    kpoints: Option<&KpointSpec>,
) -> Result<UnrestrictedScfResult> {
    let n = input.h_core.nrows();
    let (mut alpha, mut beta) = match (&input.initial_alpha_density, &input.initial_beta_density) {
        (Some(alpha), Some(beta)) => (alpha.clone(), beta.clone()),
        (None, None) => (Matrix::zeros(n, n), Matrix::zeros(n, n)),
        _ => {
            return Err(GxtbError::InvalidInput(
                "unrestricted SCF requires both or neither initial spin density".to_string(),
            ));
        }
    };
    alpha.symmetrize();
    beta.symmetrize();
    let kt = options.resolved_electronic_kt();
    let (densities, focks, energy, cycles, converged, history, dc_steps) =
        if let Some(solver) = options.dc.clone() {
            let mut map = super::direct_aux::DcMap {
                overlap: &input.overlap,
                potential: &mut *potential,
                solver,
                electrons: vec![input.alpha_electrons, input.beta_electrons],
                last_steps: Vec::new(),
                restricted_input: None,
                unrestricted_input: Some(input),
            };
            let outcome = super::direct_aux::minimize_auxiliary(
                &mut map,
                &input.overlap,
                options,
                plan,
                vec![alpha, beta],
                &initial_variables,
            )?;
            super::direct_aux::AuxiliaryMap::densities(&mut map, &outcome.point.hamiltonians)?;
            let mut steps = std::mem::take(&mut map.last_steps).into_iter();
            let dc_steps = match (steps.next(), steps.next()) {
                (Some(a), Some(b)) => Some((a, b)),
                _ => None,
            };
            let point = outcome.point;
            (
                point.densities,
                point.focks,
                point.energy,
                outcome.cycles,
                outcome.converged,
                outcome.history,
                dc_steps,
            )
        } else if let Some(spec) = kpoints {
            let mut map = super::direct_aux::UnrestrictedKpointMap {
                input,
                potential: &mut *potential,
                metric: super::kscf::PreparedKpointMetric::new(&input.overlap, spec)?,
                kt,
            };
            let outcome = super::direct_aux::minimize_auxiliary(
                &mut map,
                &input.overlap,
                options,
                plan,
                vec![alpha, beta],
                &initial_variables,
            )?;
            let point = outcome.point;
            (
                point.densities,
                point.focks,
                point.energy,
                outcome.cycles,
                outcome.converged,
                outcome.history,
                None,
            )
        } else if kt > 0.0 {
            let mut map = super::direct_aux::UnrestrictedFermiMap {
                input,
                potential: &mut *potential,
                eigen: crate::scf::GeneralizedEigenContext::new(&input.overlap)?,
                kt,
            };
            let outcome = super::direct_aux::minimize_auxiliary(
                &mut map,
                &input.overlap,
                options,
                plan,
                vec![alpha, beta],
                &initial_variables,
            )?;
            let point = outcome.point;
            (
                point.densities,
                point.focks,
                point.energy,
                outcome.cycles,
                outcome.converged,
                outcome.history,
                None,
            )
        } else {
            let mut model = UnrestrictedModel {
                input,
                potential: &mut *potential,
            };
            let outcome = minimize(
                &mut model,
                &input.overlap,
                options,
                plan,
                vec![alpha, beta],
                &initial_variables,
            )?;
            (
                outcome.densities,
                outcome.focks,
                outcome.energy,
                outcome.cycles,
                outcome.converged,
                outcome.history,
                None,
            )
        };
    let mut densities = densities.into_iter();
    let (Some(alpha), Some(beta)) = (densities.next(), densities.next()) else {
        return Err(GxtbError::InvalidInput(
            "unrestricted direct minimization returned fewer than two densities".to_string(),
        ));
    };
    let mut focks = focks.into_iter();
    let (Some(alpha_fock), Some(beta_fock)) = (focks.next(), focks.next()) else {
        return Err(GxtbError::InvalidInput(
            "unrestricted direct minimization returned fewer than two Focks".to_string(),
        ));
    };
    let total = summed_spin_density(&alpha, &beta)?;
    let variables = potential.scc_variables_from_density(&total)?;
    let filling = OrbitalFilling::new(&input.overlap, kpoints)?;
    finalize_generated_unrestricted_result(
        input,
        potential,
        alpha,
        beta,
        &variables,
        cycles,
        converged,
        history,
        &filling,
        Some((alpha_fock, beta_fock, energy)),
        dc_steps,
    )
}

/// The `k`-point direct-minimization SCF (the auxiliary-Hamiltonian engine
/// on the BvK supercell's `k`-split filling, theory §29.10).
pub(crate) fn run_generated_kpoint_direct_minimization(
    input: &ScfInput,
    potential: &mut GeneratedSccPotential,
    options: &ScfOptions,
    initial_variables: GeneratedSccVariables,
    spec: &KpointSpec,
    plan: DirectPlan,
) -> Result<(ScfResult, KscfBands)> {
    let n = input.h_core.nrows();
    let mut density = input
        .initial_density
        .clone()
        .unwrap_or_else(|| Matrix::zeros(n, n));
    density.symmetrize();
    let kt = options.resolved_electronic_kt();
    let mut map = super::direct_aux::KpointMap {
        input,
        potential,
        metric: super::kscf::PreparedKpointMetric::new(&input.overlap, spec)?,
        kt,
    };
    let outcome = super::direct_aux::minimize_auxiliary(
        &mut map,
        &input.overlap,
        options,
        plan,
        vec![density],
        &initial_variables,
    )?;
    let mut point = outcome.point;
    let fock = point.focks.remove(0);
    let (_, bands) = map.metric.density_step(&fock, input.electrons, 2, kt)?;
    let orbital_energies = {
        let mut all: Vec<f64> = bands.band_energies.iter().flatten().copied().collect();
        all.sort_by(f64::total_cmp);
        all
    };
    Ok((
        ScfResult {
            energy_electronic: point.energy,
            density: point.densities.remove(0),
            fock,
            orbital_energies,
            cycles: outcome.cycles,
            converged: outcome.converged,
            history: outcome.history,
            dc: None,
        },
        bands,
    ))
}

/// The SCC-variable (Broyden) mixer as the warm-up of a direct minimizer
/// (theory §29.12): the Broyden driver runs to the switch threshold, its
/// density seeds the minimizer, and the minimizer's own DIIS warm-up is
/// skipped (it has been done).
pub(crate) fn scc_variable_warmup_plan(plan: DirectPlan) -> DirectPlan {
    DirectPlan {
        minimizer: plan.minimizer,
        warmup: None,
    }
}

/// The switch-level options of the Broyden warm-up.
pub(crate) fn scc_variable_warmup_options(options: &ScfOptions) -> ScfOptions {
    let mut warmup = options.clone();
    warmup.mixer = None;
    warmup.energy_tolerance = options.energy_tolerance.max(1.0e-6);
    warmup.density_tolerance = options.density_tolerance.max(DIRECT_SWITCH_RESIDUAL);
    warmup
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::calculator::GxtbCalculator;
    use crate::molecule::{Atom, Molecule};
    use crate::parameters::ParameterStore;

    fn water() -> Molecule {
        Molecule::new(
            vec![
                Atom {
                    atomic_number: 8,
                    position: [0.0, 0.0, 0.0],
                },
                Atom {
                    atomic_number: 1,
                    position: [0.13, 1.43, 1.06],
                },
                Atom {
                    atomic_number: 1,
                    position: [-0.17, -1.40, 1.05],
                },
            ],
            0,
        )
        .expect("water")
    }

    /// Deterministic pseudo-random values in `[-1, 1]`.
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

    fn methyl() -> Molecule {
        let atom = |atomic_number: u8, position: [f64; 3]| Atom {
            atomic_number,
            position,
        };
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

    fn converged(
        molecule: &Molecule,
    ) -> (crate::integrals::GeneratedScfState, GeneratedScfOptions) {
        let calculator =
            GxtbCalculator::new(ParameterStore::from_path("data/parameters").expect("parameters"));
        let mut options = GeneratedScfOptions::default();
        options.include_h0_anisotropy = false;
        options.scf.energy_tolerance = 1.0e-12;
        options.scf.density_tolerance = 1.0e-10;
        let mut generated = calculator
            .generate_scf_state(molecule, options.clone())
            .expect("SCF");
        // The converged state carries every geometry-only table the kernel
        // reads; `kernel_at` replaces the density-dependent entries.
        generated.scc_potential.kernel_template = Some(std::sync::Arc::new(KernelTemplate {
            state: generated.electronic_state.clone(),
            options: options.clone(),
        }));
        (generated, options)
    }

    /// Gate (a) of theory §29.8 on one model: at a point away from the
    /// minimum, the gradient `g·d` and the EXACT Hessian action `d·Hd`
    /// (analytic kernel at the point's density) against Richardson
    /// differences of `E(t)` along the rotation `t d`.
    fn orbital_gate<M: EnergyModel>(
        label: &str,
        model: &mut M,
        layout: &Layout,
        minimum: &[Matrix],
    ) {
        let factor = model.factor();
        let kick: Vec<f64> = noise(layout.len(), 11).iter().map(|v| 0.05 * v).collect();
        let kicked = rotated_point(model, layout, minimum, &kick).expect("kick");
        let mut canonical = Vec::new();
        let mut gradient = vec![0.0; layout.len()];
        for (channel, (start, n_v, n_o)) in layout.blocks().enumerate() {
            let pc = pseudo_canonical(&kicked.coefficients[channel], &kicked.focks[channel], n_o)
                .expect("pc");
            for a in 0..n_v {
                for i in 0..n_o {
                    gradient[start + a * n_o + i] = 2.0 * factor * pc.f_vo[(a, i)];
                }
            }
            canonical.push(pc);
        }
        let point = Point {
            coefficients: canonical.iter().map(|pc| pc.coefficients.clone()).collect(),
            densities: kicked.densities.clone(),
            focks: kicked.focks.clone(),
            energy: kicked.energy,
        };
        let kernel = kernel_at(model.potential(), &point.densities).expect("kernel point");
        let direction = noise(layout.len(), 29);
        let hd =
            hessian_action(model, layout, &point, &canonical, &kernel, &direction).expect("Hd");
        let mut energy_at = |t: f64| -> f64 {
            let step: Vec<f64> = direction.iter().map(|v| t * v).collect();
            rotated_point(model, layout, &point.coefficients, &step)
                .expect("E(t)")
                .energy
        };
        let h = 2.0e-3;
        let (p1, m1) = (energy_at(h), energy_at(-h));
        let (p2, m2) = (energy_at(0.5 * h), energy_at(-0.5 * h));
        let first_h = (p1 - m1) / (2.0 * h);
        let first_half = (p2 - m2) / h;
        let second_h = (p1 - 2.0 * point.energy + m1) / (h * h);
        let second_half = (p2 - 2.0 * point.energy + m2) / (0.25 * h * h);
        let d1 = (4.0 * first_half - first_h) / 3.0;
        let d2 = (4.0 * second_half - second_h) / 3.0;
        let (gd, dhd) = (dot(&gradient, &direction), dot(&direction, &hd));
        eprintln!(
            "DM gate (a) {label}: g.d {gd:+.10e} vs first derivative {d1:+.10e} (|delta| {:.3e}); \
             d.Hd {dhd:+.10e} vs second derivative {d2:+.10e} (relative {:.3e})",
            (gd - d1).abs(),
            (dhd - d2).abs() / d2.abs()
        );
        assert!(
            (gd - d1).abs() <= 1.0e-7 * gd.abs().max(1.0e-3),
            "{label}: gradient"
        );
        assert!(
            (dhd - d2).abs() <= 1.0e-6 * d2.abs(),
            "{label}: Hessian action"
        );
    }

    #[test]
    fn the_gradient_and_exact_hessian_action_match_differences_of_the_energy() {
        let (mut generated, _) = converged(&water());
        let density = generated.electronic_state.density.clone().expect("density");
        let overlap = generated.overlap.clone();
        let electrons = density.trace_product(&overlap).expect("trace").round() as usize;
        let input = ScfInput {
            h_core: generated.h0.clone(),
            overlap: overlap.clone(),
            electrons,
            initial_density: None,
        };
        let reference_energy = generated.scf.energy_electronic;
        let final_fock = generated.scf.fock.clone();
        let mut model = RestrictedModel {
            input: &input,
            potential: &mut generated.scc_potential,
        };
        let (_, energy) = model
            .evaluate(std::slice::from_ref(&density))
            .expect("model");
        eprintln!("DM model energy {energy:+.12e} vs SCF {reference_energy:+.12e}");
        assert!(
            (energy - reference_energy).abs() < 1.0e-9,
            "the model is not the SCF energy"
        );
        let layout = Layout {
            n: overlap.nrows(),
            occupied: vec![electrons / 2],
        };
        let eigen_context = crate::scf::GeneralizedEigenContext::new(&overlap).expect("S");
        let minimum = eigen_context.eigen(&final_fock).expect("eigen").vectors;
        orbital_gate(
            "closed shell",
            &mut model,
            &layout,
            std::slice::from_ref(&minimum),
        );
    }

    #[test]
    fn the_open_shell_hessian_action_is_exact_too() {
        let (mut generated, _) = converged(&methyl());
        let unrestricted = generated
            .unrestricted_scf
            .clone()
            .expect("an open-shell SCF");
        let overlap = generated.overlap.clone();
        let count = |p: &Matrix| p.trace_product(&overlap).expect("trace").round() as usize;
        let input = UnrestrictedScfInput {
            h_core: generated.h0.clone(),
            overlap: overlap.clone(),
            alpha_electrons: count(&unrestricted.alpha_density),
            beta_electrons: count(&unrestricted.beta_density),
            initial_alpha_density: None,
            initial_beta_density: None,
        };
        let mut model = UnrestrictedModel {
            input: &input,
            potential: &mut generated.scc_potential,
        };
        let (_, energy) = model
            .evaluate(&[
                unrestricted.alpha_density.clone(),
                unrestricted.beta_density.clone(),
            ])
            .expect("model");
        eprintln!(
            "DM open-shell model energy {energy:+.12e} vs SCF {:+.12e}",
            unrestricted.energy_electronic
        );
        assert!((energy - unrestricted.energy_electronic).abs() < 1.0e-9);
        let layout = Layout {
            n: overlap.nrows(),
            occupied: vec![input.alpha_electrons, input.beta_electrons],
        };
        let eigen_context = crate::scf::GeneralizedEigenContext::new(&overlap).expect("S");
        let minimum = [
            eigen_context
                .eigen(&unrestricted.alpha_fock)
                .expect("alpha")
                .vectors,
            eigen_context
                .eigen(&unrestricted.beta_fock)
                .expect("beta")
                .vectors,
        ];
        orbital_gate("open shell", &mut model, &layout, &minimum);
    }
}
