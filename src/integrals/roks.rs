// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! The restricted open-shell reference (ROKS) of the g-xTB UHF functional —
//! theory §31.2 and §31.2a, MRSF the ROKS reference.
//!
//! One set of real spatial orbitals `C` (`CᵀSC = 1`) with per-spin occupations
//! `f^σ`, `P^σ = C diag(f^σ) Cᵀ`, and the energy is the PRODUCTION unrestricted
//! functional `E[P^α, P^β]` — the same Fock builder the UHF SCF runs, with any
//! installed NN shifts and the variational solvation term, molecular or a
//! Γ-point cell. The model is checked to reproduce the UHF energy at the UHF
//! densities before anything else.
//!
//! At `kT = 0` the occupations are the high-spin integers, `f^α = 1` on
//! `C ∪ O`, `f^β = 1` on `C`. At `kT > 0` the variational quantity is the
//! restricted Mermin functional (31.2a): `A = E + kT Σ_σ Σ_p [f ln f +
//! (1 − f) ln(1 − f)]`, whose occupation condition is the Fermi filling of the
//! DIAGONAL of `F̃^σ` in the shared orbitals.
//!
//! The orbital variables are the rotations `C → C exp(K)`, `K` antisymmetric,
//! over every pair whose occupations differ in either spin (at `kT = 0`
//! exactly the blocks `(C,O)`, `(C,V)`, `(O,V)`). With
//! `K = Σ t_pq (e_p e_qᵀ − e_q e_pᵀ)`, `P^σ → C e^K f^σ e^{−K} Cᵀ` (`f` read as
//! the diagonal matrix), so
//!
//! ```text
//!   g_pq = Σ_σ ([f^σ, F̃^σ]_qp − [f^σ, F̃^σ]_pq) = Σ_σ 2F̃^σ_pq (f^σ_q − f^σ_p)
//!   (H d)_pq = Σ_σ [ ½(the ROKS reference + the spin-flip kernel) + MRSF-TDA ]_qp − [ … ]_pq,
//!     The ROKS reference = [[D, f^σ], F̃^σ],  the spin-flip kernel = [f^σ, [F̃^σ, D]],  MRSF-TDA = [f^σ, Cᵀ𝒦^σ[δP[D]]C],
//!     δP^σ[D] = C [D, f^σ] Cᵀ,
//! ```
//!
//! `D` the antisymmetric matrix of the direction and `𝒦` the analytic UCPHF
//! kernel at the point (theory §29.3; periodic at Γ, with the ALPB / CPCM-X
//! channel and the shifted parameters). At `kT = 0` the gradient reproduces
//! §31.2 (`g_CO = −2F̃^β_CO`, `g_CV = −2(F̃^α + F̃^β)_CV`, `g_OV = −2F̃^α_OV`).
//!
//! The SCF at `kT = 0`: UHF natural orbitals, then Guest–Saunders (the
//! effective Fock whose off-diagonal blocks are the three gradient blocks)
//! with DIIS, then SOSCF on the exact Hessian through the Steihaug–Toint
//! helper shared with theory §29.4. At `kT > 0` there is no `C | O | V`
//! partition to build Guest–Saunders on, and the run alternates the Fermi
//! filling of the diagonals (damped when the occupation change grows) with
//! SOSCF steps at fixed occupations. The multipliers `ε = Σ_σ F̃^σ f^σ`
//! (symmetric exactly at stationarity) are what the ROKS gradient (the ROKS gradient)
//! builds `W = C·½(ε + εᵀ)·Cᵀ` from ([`roks_gradient_at_reference`]).

use super::*;

mod periodic;
pub(crate) mod thermal;

pub use periodic::{PeriodicRoks, PeriodicRoksRequest, periodic_roks};

/// Largest trust radius of the ROKS SOSCF steps (radians).
const ROKS_MAX_TRUST: f64 = 0.5;
/// Guest–Saunders + DIIS cycles before SOSCF takes over (`kT = 0`).
const ROKS_GS_CYCLES: usize = 60;
/// The gradient (max-abs) at which Guest–Saunders hands over to SOSCF.
const ROKS_GS_HANDOVER: f64 = 1.0e-4;
/// SOSCF iterations (`kT = 0`), or alternations (`kT > 0`).
const ROKS_SOSCF_CYCLES: usize = 60;
const ROKS_SMEARED_CYCLES: usize = 300;
/// The largest orbital gradient or occupation change at which a smeared run
/// starts Newton steps on the coupled problem.
const ROKS_NEWTON_ONSET: f64 = 0.05;
/// SCF cycles spent on the collinear seed before the second-order retry.
const SEED_CYCLES: usize = 150;
/// Two orbitals whose occupations agree to this in both spins are a
/// redundant rotation.
const ROKS_REDUNDANT_PAIR: f64 = 1.0e-12;

/// Which accelerator a `kT = 0` ROKS run uses. `Both` is the production
/// route; `GuestSaunders` runs the accelerator alone to the tolerance (the
/// "DIIS = SOSCF" gate compares the two). At `kT > 0` the choice is moot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RoksDriver {
    /// Guest–Saunders + DIIS to the transition, then SOSCF.
    Both,
    /// Guest–Saunders + DIIS only, to the final tolerance.
    GuestSaunders,
}

/// A converged ROKS reference (theory §31.2, §31.2a).
#[derive(Clone, Debug)]
pub struct RoksReference {
    /// The shared spatial orbitals, `CᵀSC = 1`; at `kT = 0` ordered
    /// `[C_C | C_O | C_V]`.
    pub coefficients: Matrix,
    /// `N_β` (the doubly occupied count at `kT = 0`).
    pub n_closed: usize,
    /// `N_α − N_β` (the singly occupied count at `kT = 0`).
    pub n_open: usize,
    /// The electronic temperature (Eh); 0 for the integer reference.
    pub kt: f64,
    /// `f^α`, `f^β` per orbital.
    pub alpha_occupations: Vec<f64>,
    pub beta_occupations: Vec<f64>,
    /// `E[P^α, P^β]`, electronic.
    pub energy_electronic: f64,
    /// `kT Σ_σ Σ_p [f ln f + (1 − f) ln(1 − f)]` (non-positive; 0 at `kT = 0`).
    pub entropy_term: f64,
    /// `A = E + entropy_term`, the variational quantity.
    pub free_energy_electronic: f64,
    /// The UHF electronic energy the reference was started from.
    pub uhf_energy_electronic: f64,
    /// Whether that UHF state converged. The restricted minimization needs its
    /// densities only as a start, so an unconverged one is accepted; its
    /// energy is then the functional at those densities, not a UHF minimum.
    pub uhf_converged: bool,
    pub alpha_density: Matrix,
    pub beta_density: Matrix,
    /// `F^σ = ∂E/∂P^σ` at the ROKS densities (AO).
    pub alpha_fock: Matrix,
    pub beta_fock: Matrix,
    /// `ε = Σ_σ F̃^σ f^σ` in the orbital basis (symmetric at stationarity).
    pub multipliers: Matrix,
    /// `max |g|` over the non-redundant rotations at the result.
    pub gradient_max: f64,
    /// `max |Δf|` of one more Fermi filling at the result (0 at `kT = 0`).
    pub occupation_change: f64,
    /// `max |ε − εᵀ|`, the stationarity measure of the multipliers.
    pub multiplier_asymmetry: f64,
    pub cycles: usize,
    pub converged: bool,
    /// `(cycle, phase, energy or free energy, max |g| or max |Δf|)`.
    pub history: Vec<(usize, &'static str, f64, f64)>,
}

/// The high-spin integer occupations `(f^α, f^β)`.
fn integer_occupations(n: usize, n_closed: usize, n_open: usize) -> (Vec<f64>, Vec<f64>) {
    let alpha = (0..n)
        .map(|p| if p < n_closed + n_open { 1.0 } else { 0.0 })
        .collect();
    let beta = (0..n)
        .map(|p| if p < n_closed { 1.0 } else { 0.0 })
        .collect();
    (alpha, beta)
}

/// `Σ_p f_p c_p c_pᵀ` (terms with `f_p = 0` skipped).
fn weighted_density(coefficients: &Matrix, occupations: &[f64]) -> Matrix {
    let n = coefficients.nrows();
    let mut density = Matrix::zeros(n, n);
    for mu in 0..n {
        for nu in 0..=mu {
            let mut value = 0.0;
            for (p, &f) in occupations.iter().enumerate() {
                if f != 0.0 {
                    value += coefficients[(mu, p)] * coefficients[(nu, p)] * f;
                }
            }
            density[(mu, nu)] = value;
            density[(nu, mu)] = value;
        }
    }
    density
}

/// The non-redundant rotation pairs `(p, q)`, `p < q`: occupations differ in
/// at least one spin.
fn active_pairs(alpha: &[f64], beta: &[f64]) -> Vec<(usize, usize)> {
    let n = alpha.len();
    let mut pairs = Vec::new();
    for p in 0..n {
        for q in (p + 1)..n {
            if (alpha[p] - alpha[q]).abs() > ROKS_REDUNDANT_PAIR
                || (beta[p] - beta[q]).abs() > ROKS_REDUNDANT_PAIR
            {
                pairs.push((p, q));
            }
        }
    }
    pairs
}

/// The antisymmetric `K` of a parameter vector.
fn generator(pairs: &[(usize, usize)], values: &[f64], n: usize) -> Matrix {
    let mut k = Matrix::zeros(n, n);
    for (&(p, q), &value) in pairs.iter().zip(values.iter()) {
        k[(p, q)] = value;
        k[(q, p)] = -value;
    }
    k
}

/// `[A, B] = AB − BA` with `B` diagonal (`n` the diagonal).
fn commutator_diagonal_right(a: &Matrix, n: &[f64]) -> Matrix {
    let size = a.nrows();
    let mut out = Matrix::zeros(size, size);
    for p in 0..size {
        for q in 0..size {
            out[(p, q)] = a[(p, q)] * (n[q] - n[p]);
        }
    }
    out
}

/// `M_qp − M_pq` over the rotation pairs (the derivative of `tr(K M)`).
fn antisymmetric_part(pairs: &[(usize, usize)], m: &Matrix, out: &mut [f64], scale: f64) {
    for (value, &(p, q)) in out.iter_mut().zip(pairs.iter()) {
        *value += scale * (m[(q, p)] - m[(p, q)]);
    }
}

/// The Fermi filling of the DIAGONAL of `F̃` (31.2a), `electrons` in the
/// channel. `kt <= 0` gives the aufbau filling of the diagonal.
fn diagonal_filling(mo_fock: &Matrix, electrons: usize, kt: f64) -> Vec<f64> {
    let n = mo_fock.nrows();
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| mo_fock[(a, a)].total_cmp(&mo_fock[(b, b)]));
    let sorted: Vec<f64> = order.iter().map(|&p| mo_fock[(p, p)]).collect();
    let filled = crate::scf::fermi_occupations(&sorted, electrons as f64, kt);
    let mut occupations = vec![0.0; n];
    for (k, &p) in order.iter().enumerate() {
        occupations[p] = filled[k];
    }
    occupations
}

fn max_abs(values: &[f64]) -> f64 {
    values.iter().fold(0.0_f64, |m, v| m.max(v.abs()))
}

fn max_abs_difference(a: &[f64], b: &[f64]) -> f64 {
    a.iter()
        .zip(b)
        .fold(0.0_f64, |m, (x, y)| m.max((x - y).abs()))
}

/// One ROKS point: orbitals, spin densities, Focks, energy and the orbital
/// Focks `F̃^σ`.
struct RoksPoint {
    coefficients: Matrix,
    densities: [Matrix; 2],
    focks: [Matrix; 2],
    mo_focks: [Matrix; 2],
    energy: f64,
}

/// The production unrestricted functional as a function of the orbitals at
/// fixed occupations.
struct RoksModel<'a> {
    input: &'a UnrestrictedScfInput,
    potential: &'a mut GeneratedSccPotential,
    f_alpha: Vec<f64>,
    f_beta: Vec<f64>,
    pairs: Vec<(usize, usize)>,
    /// The torus whose primitive translations every orbital step keeps.
    torus: Option<&'a crate::integrals::kscf::KpointSpec>,
}

impl RoksModel<'_> {
    fn set_occupations(&mut self, alpha: Vec<f64>, beta: Vec<f64>) {
        self.pairs = active_pairs(&alpha, &beta);
        self.f_alpha = alpha;
        self.f_beta = beta;
    }

    fn evaluate(&mut self, alpha: &Matrix, beta: &Matrix) -> Result<(Matrix, Matrix, f64)> {
        let total = summed_spin_density(alpha, beta)?;
        let variables = self.potential.scc_variables_from_density(&total)?;
        build_generated_unrestricted_focks_for_variables(
            self.input,
            self.potential,
            alpha,
            beta,
            &variables,
        )
    }

    fn point(&mut self, coefficients: Matrix) -> Result<RoksPoint> {
        let alpha = weighted_density(&coefficients, &self.f_alpha);
        let beta = weighted_density(&coefficients, &self.f_beta);
        let (fock_alpha, fock_beta, energy) = self.evaluate(&alpha, &beta)?;
        let ct = coefficients.transpose();
        let mo_alpha = ct.mul(&fock_alpha)?.mul(&coefficients)?;
        let mo_beta = ct.mul(&fock_beta)?.mul(&coefficients)?;
        Ok(RoksPoint {
            coefficients,
            densities: [alpha, beta],
            focks: [fock_alpha, fock_beta],
            mo_focks: [mo_alpha, mo_beta],
            energy,
        })
    }

    fn rotated(&mut self, point: &RoksPoint, step: &[f64]) -> Result<RoksPoint> {
        let rotation =
            super::direct_minimization::orthogonal_exponential(&self.generator(point, step)?)?;
        self.point(point.coefficients.mul(&rotation)?)
    }

    /// The generator of a step; on a torus its translation-invariant part, so
    /// that rounding does not grow into a symmetry-broken state.
    fn generator(&self, point: &RoksPoint, step: &[f64]) -> Result<Matrix> {
        let d = generator(&self.pairs, step, point.coefficients.nrows());
        let Some(spec) = self.torus else {
            return Ok(d);
        };
        let c = &point.coefficients;
        let average = periodic::translation_average(spec, &c.mul(&d)?.mul(&c.transpose())?).0;
        let sc = self.input.overlap.mul(c)?;
        sc.transpose().mul(&average)?.mul(&sc)
    }

    fn occupations(&self) -> [&[f64]; 2] {
        [&self.f_alpha, &self.f_beta]
    }

    fn gradient(&self, point: &RoksPoint) -> Vec<f64> {
        let mut g = vec![0.0; self.pairs.len()];
        for (fock, f) in point.mo_focks.iter().zip(self.occupations()) {
            // [f, F̃] = −[F̃, f].
            let commutator = commutator_diagonal_right(fock, f).scaled(-1.0);
            antisymmetric_part(&self.pairs, &commutator, &mut g, 1.0);
        }
        g
    }

    /// The one-electron diagonal of the Hessian (the SOSCF preconditioner):
    /// `Σ_σ 2(f_q^σ − f_p^σ)(F̃^σ_pp − F̃^σ_qq)` with a positive
    /// preconditioner bound proportional to the occupation contrast.
    /// Nearly redundant fractional-occupation rotations therefore retain
    /// their curvature scale. This bound does not modify the Hessian action.
    fn diagonal(&self, point: &RoksPoint) -> Vec<f64> {
        self.pairs
            .iter()
            .map(|&(p, q)| {
                let mut value = 0.0;
                let mut contrast = 0.0;
                for (fock, f) in point.mo_focks.iter().zip(self.occupations()) {
                    value += 2.0 * (f[q] - f[p]) * (fock[(p, p)] - fock[(q, q)]);
                    contrast += (f[q] - f[p]).abs();
                }
                value.max(0.05 * contrast)
            })
            .collect()
    }

    fn hessian_action(
        &mut self,
        point: &RoksPoint,
        kernel: &super::direct_minimization::KernelAt,
        direction: &[f64],
    ) -> Result<Vec<f64>> {
        let n = point.coefficients.nrows();
        let d = generator(&self.pairs, direction, n);
        let mut out = vec![0.0; self.pairs.len()];
        let occupations = [self.f_alpha.clone(), self.f_beta.clone()];
        let mut deltas = Vec::with_capacity(2);
        for (fock, occupation) in point.mo_focks.iter().zip(occupations.iter()) {
            // The ROKS reference = [[D, f], F̃].
            let df = commutator_diagonal_right(&d, occupation);
            let m1 = df.mul(fock)?.sub(&fock.mul(&df)?)?;
            // The spin-flip kernel = [f, [F̃, D]] = −[[F̃, D], f].
            let fd = fock.mul(&d)?.sub(&d.mul(fock)?)?;
            let m2 = commutator_diagonal_right(&fd, occupation).scaled(-1.0);
            let mut sum = m1;
            sum.add_assign(&m2)?;
            antisymmetric_part(&self.pairs, &sum, &mut out, 0.5);
            // δP^σ = C [D, f^σ] Cᵀ.
            deltas.push(
                point
                    .coefficients
                    .mul(&df)?
                    .mul(&point.coefficients.transpose())?,
            );
        }
        let kernels = super::direct_minimization::apply_kernel(self.potential, kernel, &deltas)?;
        for (response, occupation) in kernels.iter().zip(occupations.iter()) {
            let projected = point
                .coefficients
                .transpose()
                .mul(response)?
                .mul(&point.coefficients)?;
            // MRSF-TDA = [f, G̃] = −[G̃, f].
            let m3 = commutator_diagonal_right(&projected, occupation).scaled(-1.0);
            antisymmetric_part(&self.pairs, &m3, &mut out, 1.0);
        }
        Ok(out)
    }

    /// The joint second variation of the restricted Mermin functional over the
    /// rotations `t` and the occupations `φ^σ` (theory §31.10a), WITHOUT the
    /// entropy diagonal `kT/[f(1−f)]`, which the caller's scaled occupation
    /// variables turn into the identity:
    ///
    /// ```text
    ///   (∂g/∂t) t + Σ_σ { 2F̃^σ_pq (φ^σ_q − φ^σ_p) + 2 K̃^σ[φ]_pq (f^σ_q − f^σ_p) }
    ///   [F̃^σ, D]_pp + K̃^σ[δP]_pp
    /// ```
    ///
    /// with `δP^σ = C([D, f^σ] + diag φ^σ)Cᵀ`. Both off-diagonal blocks are the
    /// transpose of each other term by term.
    ///
    /// # Errors
    /// Anything the kernel returns.
    fn joint_action(
        &mut self,
        point: &RoksPoint,
        kernel: &super::direct_minimization::KernelAt,
        direction: &[f64],
        occupation: [&[f64]; 2],
    ) -> Result<(Vec<f64>, [Vec<f64>; 2])> {
        let c = &point.coefficients;
        let n = c.nrows();
        let ct = c.transpose();
        let d = generator(&self.pairs, direction, n);
        let fractions = [self.f_alpha.clone(), self.f_beta.clone()];
        let mut out = self.hessian_action(point, kernel, direction)?;
        // The occupation direction's kernel images and the rotation's: one
        // linear kernel, evaluated on the two density legs separately because
        // `hessian_action` already holds the rotation's share of `out`.
        let mut rotation_density = Vec::with_capacity(2);
        let mut occupation_density = Vec::with_capacity(2);
        for s in 0..2 {
            rotation_density.push(
                c.mul(&commutator_diagonal_right(&d, &fractions[s]))?
                    .mul(&ct)?,
            );
            occupation_density.push(weighted_density(c, occupation[s]));
        }
        let from_rotation =
            super::direct_minimization::apply_kernel(self.potential, kernel, &rotation_density)?;
        let from_occupation =
            super::direct_minimization::apply_kernel(self.potential, kernel, &occupation_density)?;
        let mut levels = [vec![0.0; n], vec![0.0; n]];
        for s in 0..2 {
            let fock = &point.mo_focks[s];
            let k_rotation = ct.mul(&from_rotation[s])?.mul(c)?;
            let k_occupation = ct.mul(&from_occupation[s])?.mul(c)?;
            for (value, &(p, q)) in out.iter_mut().zip(self.pairs.iter()) {
                *value += 2.0 * fock[(p, q)] * (occupation[s][q] - occupation[s][p])
                    + 2.0 * k_occupation[(p, q)] * (fractions[s][q] - fractions[s][p]);
            }
            for p in 0..n {
                let rotated: f64 = (0..n).map(|q| -2.0 * d[(p, q)] * fock[(p, q)]).sum();
                levels[s][p] = rotated + k_rotation[(p, p)] + k_occupation[(p, p)];
            }
        }
        Ok((out, levels))
    }

    /// Resolve the near-stationary orbital residual of a small fractional
    /// reference using the occupation-scaled exact Hessian.
    fn fractional_residual_step(
        &mut self,
        point: &RoksPoint,
        gradient: &[f64],
        diagonal: &[f64],
        kernel: &super::direct_minimization::KernelAt,
        trust: f64,
    ) -> Result<Option<RoksPoint>> {
        let n=gradient.len();
        if n == 0 || n > 256 || max_abs(gradient) > 1.0e-7
            || !self.f_alpha.iter().chain(&self.f_beta).any(|&f|f>0.0 && f<1.0) {
            return Ok(None);
        }
        // Near stationarity, weak fractional-occupation directions can
        // truncate the trust-region CG at negative curvature before it
        // resolves the orbital residual. Solve the occupation-scaled exact
        // Hessian on small systems, with a rank threshold from roundoff.
        // Validate every candidate against the original energy and residual;
        // no eigenvalue floor or relaxed stationarity test is used.
        let root:Vec<_>=diagonal.iter().map(|d|d.sqrt()).collect();
        let mut hessian=Matrix::zeros(n,n);
        let mut identity=Matrix::zeros(n,n);
        for j in 0..n {
            identity[(j,j)]=1.0;
            let mut basis=vec![0.0;n];basis[j]=1.0/root[j];
            let image=self.hessian_action(point,kernel,&basis)?;
            for i in 0..n {hessian[(i,j)]=image[i]/root[i];}
        }
        let mut scale=0.0_f64;let mut defect=0.0_f64;
        for i in 0..n {for j in 0..n {
            scale=scale.max(hessian[(i,j)].abs());
            defect=defect.max((hessian[(i,j)]-hessian[(j,i)]).abs());
        }}
        let roundoff=64.0*f64::EPSILON*n as f64*scale;
        if crate::diagnostics::flag("DIAG_ROKS_DENSE_RESIDUAL") {
            eprintln!("ROKS residual Newton: n={n} gradient={:e} scaled Hessian={scale:e} asymmetry={defect:e} roundoff={roundoff:e}",max_abs(gradient));
        }
        if !scale.is_finite() || defect>roundoff {return Ok(None);}
        let eigen=crate::scf::generalized_symmetric_eigen(&hessian,&identity)?;
        let mut step=vec![0.0;n];
        for j in 0..n {
            let value=eigen.values[j];
            if value.abs()<=roundoff {continue;}
            let projection:f64=(0..n).map(|i|eigen.vectors[(i,j)]*(-gradient[i]/root[i])).sum();
            for i in 0..n {step[i]+=eigen.vectors[(i,j)]*(projection/value)/root[i];}
        }
        let norm=step.iter().map(|v|v*v).sum::<f64>().sqrt();
        if !norm.is_finite() || norm==0.0 {return Ok(None);}
        let mut fraction=(trust/norm).min(1.0);
        let noise=64.0*f64::EPSILON*point.energy.abs().max(1.0);
        let old_norm2:f64=gradient.iter().map(|v|v*v).sum();
        for _ in 0..12 {
            let trial_step:Vec<_>=step.iter().map(|v|fraction*v).collect();
            let trial=self.rotated(point,&trial_step)?;
            let trial_norm2:f64=self.gradient(&trial).iter().map(|v|v*v).sum();
            if trial.energy.is_finite() && trial.energy-point.energy<=noise && trial_norm2<old_norm2 {
                return Ok(Some(trial));
            }
            fraction*=0.5;
        }
        Ok(None)
    }

    fn soscf_step(
        &mut self,
        point: &RoksPoint,
        gradient: &[f64],
        trust: &mut f64,
    ) -> Result<RoksPoint> {
        let diagonal = self.diagonal(point);
        let kernel = super::direct_minimization::kernel_at(
            self.potential,
            &[point.densities[0].clone(), point.densities[1].clone()],
        )?;
        if let Some(trial)=self.fractional_residual_step(point,gradient,&diagonal,&kernel,*trust)? {
            return Ok(trial);
        }
        for _ in 0..8 {
            let (s, hs) =
                super::direct_minimization::steihaug_toint(gradient, &diagonal, *trust, |p| {
                    self.hessian_action(point, &kernel, p)
                })?;
            let predicted: f64 = gradient
                .iter()
                .zip(s.iter())
                .map(|(a, b)| a * b)
                .sum::<f64>()
                + 0.5 * s.iter().zip(hs.iter()).map(|(a, b)| a * b).sum::<f64>();
            let trial = self.rotated(point, &s)?;
            let actual = trial.energy - point.energy;
            let noise = 64.0 * f64::EPSILON * point.energy.abs().max(1.0);
            let step_norm = s.iter().map(|v| v * v).sum::<f64>().sqrt();
            // Energy differences cannot resolve a Newton decrease of order
            // g^2 near stationarity. Use the exact orbital residual there;
            // a rounded energy ratio must not shrink a useful Newton step.
            if predicted.abs() <= noise && actual.abs() <= noise {
                let trial_gradient = self.gradient(&trial);
                let norm2 = |v:&[f64]| v.iter().map(|x|x*x).sum::<f64>();
                if norm2(&trial_gradient) < norm2(gradient) {
                    return Ok(trial);
                }
                *trust = (0.25 * step_norm).max(1.0e-14);
                continue;
            }
            if actual > noise || !trial.energy.is_finite() {
                *trust = (0.25 * step_norm).max(1.0e-14);
                continue;
            }
            let ratio = if predicted < 0.0 {
                actual / predicted
            } else {
                1.0
            };
            if ratio < 0.25 {
                *trust = (0.25 * step_norm).max(1.0e-14);
            } else if ratio > 0.75 && step_norm >= 0.99 * *trust {
                *trust = (2.0 * *trust).min(ROKS_MAX_TRUST);
            }
            return Ok(trial);
        }
        Err(GxtbError::InvalidInput(
            format!("ROKS SOSCF: eight trust-region shrinks without an energy-lowering step (orbital residual {:e}, trust {:e})", max_abs(gradient), *trust),
        ))
    }

    /// The Guest–Saunders effective Fock in the orbital basis (`kT = 0`):
    /// every diagonal block `½(F̃^α + F̃^β)`, the off-diagonal blocks the three
    /// stationarity blocks `F̃^β_CO`, `F̃^α_OV`, `½(F̃^α + F̃^β)_CV`. Returns it
    /// with its off-diagonal part (the DIIS error).
    fn guest_saunders(
        &self,
        point: &RoksPoint,
        n_closed: usize,
        n_open: usize,
    ) -> (Matrix, Matrix) {
        let n = point.coefficients.nrows();
        let block = |p: usize| -> usize {
            if p < n_closed {
                0
            } else if p < n_closed + n_open {
                1
            } else {
                2
            }
        };
        let [fa, fb] = &point.mo_focks;
        let mut effective = Matrix::zeros(n, n);
        let mut error = Matrix::zeros(n, n);
        for p in 0..n {
            for q in 0..n {
                let (bp, bq) = (block(p), block(q));
                let value = match (bp.min(bq), bp.max(bq)) {
                    (0, 1) => fb[(p, q)],
                    (1, 2) => fa[(p, q)],
                    _ => 0.5 * (fa[(p, q)] + fb[(p, q)]),
                };
                effective[(p, q)] = value;
                if bp != bq {
                    error[(p, q)] = value;
                }
            }
        }
        (effective, error)
    }
}

/// The collinear state the ROKS and spinor minimizations start from. They only
/// take its geometry tables and a starting density, so a self-consistent field
/// that does not converge does not stop them: it is continued once with the
/// second-order mixer from where it stopped, and the better-converged of the
/// two is used, its own `converged` flag telling which it was.
///
/// # Errors
/// Anything [`crate::calculator::GxtbCalculator::generate_scf_state`] returns
/// other than the convergence failure.
pub(crate) fn open_shell_seed_state(
    calculator: &crate::calculator::GxtbCalculator,
    molecule: &Molecule,
    options: &GeneratedScfOptions,
) -> Result<GeneratedScfState> {
    let mut seed = options.clone();
    seed.permit_unconverged_scf = true;
    seed.scf.max_cycles = seed.scf.max_cycles.min(SEED_CYCLES);
    let first = calculator.generate_scf_state(molecule, seed.clone())?;
    let converged = |state: &GeneratedScfState| match &state.unrestricted_scf {
        Some(unrestricted) => unrestricted.converged,
        None => state.scf.converged,
    };
    if converged(&first) || seed.scf.dc.is_some() {
        return Ok(first);
    }
    seed.scf.mixer = Some(crate::accel::MixerKind::AdiisCdiisSoscf);
    match &first.unrestricted_scf {
        Some(unrestricted) => {
            seed.initial_spin_density = Some((
                unrestricted.alpha_density.clone(),
                unrestricted.beta_density.clone(),
            ));
        }
        None => seed.initial_density = Some(first.scf.density.clone()),
    }
    match calculator.generate_scf_state(molecule, seed) {
        Ok(second) if converged(&second) => Ok(second),
        _ => Ok(first),
    }
}

/// The ROKS reference from a UHF generated state of the same
/// system (theory §31.2, §31.2a; MRSF the ROKS reference): a molecule or a Γ-point cell, at
/// `kT = 0` or `kT > 0`, with or without NN shifts and a solvent.
/// `n_open = N_α − N_β ≥ 0` (0 is the closed-shell limit, gated against RHF).
///
/// # Errors
/// Divide and conquer and `k`-point sampling (refused by name); a state that
/// is not unrestricted; a model that does not reproduce the UHF energy at the
/// UHF densities; an SCF that does not converge.
pub(crate) fn roks_from_unrestricted_state(
    generated: &mut GeneratedScfState,
    options: &GeneratedScfOptions,
    tolerance: f64,
    driver: RoksDriver,
    torus: Option<&crate::integrals::kscf::KpointSpec>,
) -> Result<RoksReference> {
    refuse_out_of_scope(generated, options)?;
    let unrestricted = generated.unrestricted_scf.clone().ok_or_else(|| {
        GxtbError::InvalidInput(
            "ROKS: the reference state is not unrestricted (run the UHF of the open-shell \
             system first; a closed shell takes --unrestricted)"
                .to_string(),
        )
    })?;
    let overlap = Matrix::clone(&generated.overlap);
    let count = |p: &Matrix| -> Result<usize> { Ok(p.trace_product(&overlap)?.round() as usize) };
    let (n_alpha_electrons, n_beta_electrons) = (
        count(&unrestricted.alpha_density)?,
        count(&unrestricted.beta_density)?,
    );
    if n_beta_electrons > n_alpha_electrons {
        return Err(GxtbError::InvalidInput(format!(
            "ROKS: the high-spin reference needs N_alpha >= N_beta, got {n_alpha_electrons} / \
             {n_beta_electrons}"
        )));
    }
    let n = overlap.nrows();
    let n_closed = n_beta_electrons;
    let n_open = n_alpha_electrons - n_beta_electrons;
    if n_closed + n_open > n {
        return Err(GxtbError::InvalidInput(
            "ROKS: more occupied orbitals than basis functions".to_string(),
        ));
    }
    let kt = options.scf.resolved_electronic_kt();
    if generated.scc_potential.kernel_template.is_none() {
        // The converged state carries every geometry-only table the exact
        // kernel reads; `kernel_at` replaces the density-dependent entries.
        generated.scc_potential.kernel_template = Some(std::sync::Arc::new(
            super::direct_minimization::KernelTemplate {
                state: generated.electronic_state.clone(),
                options: options.clone(),
            },
        ));
    }
    let input = UnrestrictedScfInput {
        h_core: core_hamiltonian(generated)?,
        overlap: overlap.clone(),
        alpha_electrons: n_alpha_electrons,
        beta_electrons: n_beta_electrons,
        initial_alpha_density: None,
        initial_beta_density: None,
    };
    let (f_alpha, f_beta) = integer_occupations(n, n_closed, n_open);
    let pairs = active_pairs(&f_alpha, &f_beta);
    let mut model = RoksModel {
        input: &input,
        potential: &mut generated.scc_potential,
        f_alpha,
        f_beta,
        pairs,
        torus,
    };
    // The model IS the UHF functional: it must reproduce the UHF energy at
    // the UHF densities before it is trusted with anything else.
    let (_, _, uhf_model_energy) =
        model.evaluate(&unrestricted.alpha_density, &unrestricted.beta_density)?;
    // (A UHF seed that stopped short of convergence records the energy of its
    // last mixed iterate, which is no test of the functional.)
    if unrestricted.converged
        && (uhf_model_energy - unrestricted.energy_electronic).abs()
        > 1.0e-8 * unrestricted.energy_electronic.abs().max(1.0)
    {
        return Err(GxtbError::InvalidInput(format!(
            "ROKS: the unrestricted model gives {uhf_model_energy:.12} Eh at the UHF densities, \
             the UHF SCF {:.12} Eh — the functional is not the one the SCF minimized",
            unrestricted.energy_electronic
        )));
    }

    // Start: the UHF natural orbitals, ordered by occupation (−SPS C = S C (−n)).
    let eigen = crate::scf::GeneralizedEigenContext::new(&overlap)?;
    let sps = overlap
        .mul(&unrestricted.density)?
        .mul(&overlap)?
        .scaled(-1.0);
    let natural = eigen.eigen(&sps)?;
    let mut point = model.point(natural.vectors)?;
    let mut history = Vec::new();
    let mut cycle = 0usize;
    let mut converged = false;

    if kt > 0.0 {
        // 31.2a: alternate the Fermi filling of the diagonals with SOSCF
        // steps at fixed occupations.
        let mut trust = 0.1_f64;
        let mut mixing = 1.0_f64;
        let mut last_change = f64::INFINITY;
        let mut newton: Option<thermal::ThermalNewton> = None;
        let mut newton_refusals = 0;
        for _ in 0..ROKS_SMEARED_CYCLES {
            cycle += 1;
            let target_alpha = diagonal_filling(&point.mo_focks[0], n_alpha_electrons, kt);
            let target_beta = diagonal_filling(&point.mo_focks[1], n_beta_electrons, kt);
            let change = max_abs_difference(&target_alpha, &model.f_alpha)
                .max(max_abs_difference(&target_beta, &model.f_beta));
            let g = model.gradient(&point);
            let g_max = max_abs(&g);
            let free = point.energy
                + crate::scf::electronic_entropy(&model.f_alpha, kt)
                + crate::scf::electronic_entropy(&model.f_beta, kt);
            history.push((cycle, "smeared", free, g_max.max(change)));
            if g_max <= tolerance && change <= tolerance {
                converged = true;
                break;
            }
            // Near the solution the two residuals feed each other: Newton on
            // the coupled problem. A refused step goes back to alternating.
            // Close to it, where only rounding refuses a step, always again.
            let distance = g_max.max(change);
            if newton.is_none()
                && distance <= ROKS_NEWTON_ONSET
                && (newton_refusals < 3 || distance <= 1.0e-6)
            {
                let (start, moved) = thermal::ThermalNewton::start(
                    &mut model,
                    point,
                    kt,
                    [n_alpha_electrons, n_beta_electrons],
                )?;
                newton = Some(start);
                point = moved;
            }
            if let Some(solver) = newton.as_mut() {
                if let Some(next) = solver.step(&mut model, &point)? {
                    point = next;
                    continue;
                }
                newton = None;
                newton_refusals += 1;
            }
            // Occupations and orbitals are coupled unknowns. A below-tolerance
            // occupation residual must not freeze a nonstationary orbital
            // problem; stop their updates only at joint convergence above.
            if change > 0.0 {
                if change > last_change {
                    mixing = (0.5 * mixing).max(0.1);
                }
                last_change = change;
                let blend = |old: &[f64], new: &[f64]| -> Vec<f64> {
                    old.iter()
                        .zip(new)
                        .map(|(o, t)| o + mixing * (t - o))
                        .collect()
                };
                let alpha = blend(&model.f_alpha, &target_alpha);
                let beta = blend(&model.f_beta, &target_beta);
                model.set_occupations(alpha, beta);
                point = model.point(point.coefficients)?;
            }
            let g = model.gradient(&point);
            // The same requested residual defines both stationarity and
            // whether another orbital step is needed. Occupation updates
            // continue independently; do not request sub-tolerance steps
            // whose energy decrease is no longer numerically resolvable.
            if max_abs(&g) > tolerance {
                point = model.soscf_step(&point, &g, &mut trust)?;
            }
        }
    } else {
        let handover = match driver {
            RoksDriver::Both => ROKS_GS_HANDOVER.max(tolerance),
            RoksDriver::GuestSaunders => tolerance,
        };
        let gs_cycles = match driver {
            RoksDriver::Both => ROKS_GS_CYCLES,
            RoksDriver::GuestSaunders => 10 * ROKS_GS_CYCLES,
        };
        // Guest–Saunders + DIIS to the transition, then SOSCF. If SOSCF finds
        // no energy-lowering step (the displaced SiH2 triplet of the
        // validation: eight trust-region shrinks, while Guest–Saunders alone
        // converges the same point to 2.5e-11 in 11 cycles), the run goes
        // back to Guest–Saunders from where SOSCF stopped, to the FINAL
        // tolerance — the route of the Guest–Saunders driver. The convergence
        // test is the same exact orbital gradient on either route, and the
        // switch is recorded in the history ("soscf-failed").
        let mut target = handover;
        let mut budget = gs_cycles;
        let mut soscf_tried = false;
        loop {
            let mut diis = crate::scf::DiisMixer::new(8);
            for _ in 0..budget {
                cycle += 1;
                let g = model.gradient(&point);
                let g_max = max_abs(&g);
                history.push((cycle, "guest-saunders", point.energy, g_max));
                if g_max <= target {
                    converged = g_max <= tolerance;
                    break;
                }
                let (effective, error) = model.guest_saunders(&point, n_closed, n_open);
                // Both to the AO basis (S C · C^T S), where the DIIS combination of
                // matrices from different orbital sets is meaningful.
                let sc = overlap.mul(&point.coefficients)?;
                let to_ao = |m: &Matrix| -> Result<Matrix> { sc.mul(m)?.mul(&sc.transpose()) };
                let effective_ao = to_ao(&effective)?;
                let error_ao = to_ao(&error)?;
                diis.push(effective_ao.data().to_vec(), error_ao.data().to_vec())?;
                let mixed = match diis.extrapolate()? {
                    Some(values) => Matrix::from_vec(n, n, values)?,
                    None => effective_ao,
                };
                let mut symmetric = match torus {
                    Some(spec) => periodic::translation_average(spec, &mixed).0,
                    None => mixed,
                };
                symmetric.symmetrize();
                let next = eigen.eigen(&symmetric)?;
                point = model.point(next.vectors)?;
            }
            if converged || driver != RoksDriver::Both || soscf_tried {
                break;
            }
            // SOSCF on the exact Hessian.
            soscf_tried = true;
            let mut trust = 0.1_f64;
            let mut soscf_failed = false;
            for _ in 0..ROKS_SOSCF_CYCLES {
                cycle += 1;
                let g = model.gradient(&point);
                let g_max = max_abs(&g);
                history.push((cycle, "soscf", point.energy, g_max));
                if g_max <= tolerance {
                    converged = true;
                    break;
                }
                match model.soscf_step(&point, &g, &mut trust) {
                    Ok(next) => point = next,
                    Err(_) => {
                        history.push((cycle, "soscf-failed", point.energy, g_max));
                        soscf_failed = true;
                        break;
                    }
                }
            }
            if !soscf_failed {
                break;
            }
            target = tolerance;
            budget = 10 * ROKS_GS_CYCLES;
        }
    }

    let g = model.gradient(&point);
    let gradient_max = max_abs(&g);
    let occupation_change = if kt > 0.0 {
        max_abs_difference(
            &diagonal_filling(&point.mo_focks[0], n_alpha_electrons, kt),
            &model.f_alpha,
        )
        .max(max_abs_difference(
            &diagonal_filling(&point.mo_focks[1], n_beta_electrons, kt),
            &model.f_beta,
        ))
    } else {
        0.0
    };
    let mut multipliers = Matrix::zeros(n, n);
    for (fock, f) in point.mo_focks.iter().zip(model.occupations()) {
        for p in 0..n {
            for q in 0..n {
                multipliers[(p, q)] += fock[(p, q)] * f[q];
            }
        }
    }
    let mut multiplier_asymmetry = 0.0_f64;
    for p in 0..n {
        for q in 0..n {
            multiplier_asymmetry =
                multiplier_asymmetry.max((multipliers[(p, q)] - multipliers[(q, p)]).abs());
        }
    }
    let entropy_term = if kt > 0.0 {
        crate::scf::electronic_entropy(&model.f_alpha, kt)
            + crate::scf::electronic_entropy(&model.f_beta, kt)
    } else {
        0.0
    };
    let alpha_occupations = model.f_alpha.clone();
    let beta_occupations = model.f_beta.clone();
    let [alpha_density, beta_density] = point.densities;
    let [alpha_fock, beta_fock] = point.focks;
    Ok(RoksReference {
        coefficients: point.coefficients,
        n_closed,
        n_open,
        kt,
        alpha_occupations,
        beta_occupations,
        energy_electronic: point.energy,
        entropy_term,
        free_energy_electronic: point.energy + entropy_term,
        uhf_energy_electronic: if unrestricted.converged {
            unrestricted.energy_electronic
        } else {
            uhf_model_energy
        },
        uhf_converged: unrestricted.converged,
        alpha_density,
        beta_density,
        alpha_fock,
        beta_fock,
        multipliers,
        gradient_max,
        occupation_change,
        multiplier_asymmetry,
        cycles: cycle,
        converged,
        history,
    })
}

/// The ROKS reference of `molecule` (theory §31.2, §31.2a; MRSF the ROKS reference): the
/// UHF generated state of the same system first (its `options` must make it
/// unrestricted: an open shell, or `force_unrestricted` on a closed one),
/// then the restricted open-shell minimization from its natural orbitals, to
/// `max |g| ≤ gradient_tolerance` over the orbital rotations (and the same on
/// the occupation change at `kT > 0`). Returns the UHF state — with the exact
/// kernel's template attached, which the MRSF stages evaluate the spin-flip
/// kernel on — and the reference.
///
/// # Errors
/// As the internal `roks_from_unrestricted_state`, and any failure of the UHF SCF.
pub fn restricted_open_shell_reference(
    calculator: &crate::calculator::GxtbCalculator,
    molecule: &Molecule,
    options: &GeneratedScfOptions,
    gradient_tolerance: f64,
    driver: RoksDriver,
) -> Result<(GeneratedScfState, RoksReference)> {
    if options.kpoint_grid.is_some_and(|grid| grid != [1; 3]) {
        return Err(GxtbError::InvalidInput(
            "the ROKS reference of a k mesh is integrals::periodic_roks, which normalizes the \
             Born–von Kármán torus per primitive cell"
                .to_string(),
        ));
    }
    let mut options = options.clone();
    options.kpoint_grid = None;
    // The refill at the ROKS densities reads every derivative table.
    options.derivative_streaming = false;
    let options = &options;
    let mut generated = open_shell_seed_state(calculator, molecule, options)?;
    let reference =
        roks_from_unrestricted_state(&mut generated, options, gradient_tolerance, driver, None)?;
    Ok((generated, reference))
}

/// The collinear UCPHF kernel `(𝒦^α, 𝒦^β)[δP^α, δP^β]` at the ROKS
/// densities — the second, independent route to the spin-flip kernel that
/// MRSF the spin-flip kernel gates its non-collinear route against (theory §31.3: `K_SF[T_s] =
/// ½(δF^α − δF^β)` at `(T_s, −T_s)`). Test support: production evaluates the
/// spin-flip kernel through the non-collinear routines only.
#[cfg(test)]
pub(crate) fn collinear_kernel_at_reference(
    generated: &mut GeneratedScfState,
    reference: &RoksReference,
    delta_alpha: &Matrix,
    delta_beta: &Matrix,
) -> Result<(Matrix, Matrix)> {
    let at = super::direct_minimization::kernel_at(
        &generated.scc_potential,
        &[
            reference.alpha_density.clone(),
            reference.beta_density.clone(),
        ],
    )?;
    let mut out = super::direct_minimization::apply_kernel(
        &mut generated.scc_potential,
        &at,
        &[delta_alpha.clone(), delta_beta.clone()],
    )?;
    match (out.pop(), out.pop()) {
        (Some(beta), Some(alpha)) => Ok((alpha, beta)),
        _ => Err(GxtbError::InvalidInput(
            "the collinear kernel returned fewer than two channels".to_string(),
        )),
    }
}

/// The reference's scope: a molecule or a Γ-point cell, with or without
/// smearing, NN shifts and a solvent, and a molecule in a uniform electric
/// field (the field term is part of the unrestricted functional the model is
/// checked against). A `k` mesh runs through `integrals::periodic_roks`, which holds
/// the Bloch-periodic orbitals on the Born–von Kármán torus. Refused by name:
/// divide and conquer, and a finite magnetic field (its London orbitals are
/// complex, and the shared real rotations here are not the stationary set).
fn refuse_out_of_scope(generated: &GeneratedScfState, options: &GeneratedScfOptions) -> Result<()> {
    let refuse = |what: &str| -> Result<()> {
        Err(GxtbError::NotImplemented {
            feature: format!("a ROKS reference {what}"),
            stage: "the ROKS reference (theory §31.2a: molecules and Γ-point cells)".to_string(),
        })
    };
    if options.scf.dc.is_some() {
        return refuse("under divide and conquer");
    }
    if options.magnetic_field.is_some() {
        return refuse("in a finite magnetic field (its orbitals are complex)");
    }
    if generated.kpoint_bands.is_some() {
        return refuse("on a k-point stack (a k mesh runs through integrals::periodic_roks)");
    }
    Ok(())
}

/// `h_core = H0 + H0-anisotropy`: the one-electron matrix the SCF drivers
/// were handed (`cycle_build`). `generated.h0` alone lacks the anisotropy
/// matrix, which is on by default.
pub(crate) fn core_hamiltonian(generated: &GeneratedScfState) -> Result<Matrix> {
    let mut core = generated.h0.clone();
    if let Some(anisotropy) = generated.electronic_state.h0_anisotropy.as_ref() {
        core.add_assign(anisotropy)?;
    }
    Ok(core)
}

/// The unrestricted SCF input whose functional the reference minimizes:
/// `h_core`, `S` and the high-spin electron counts.
pub(crate) fn roks_scf_input(
    generated: &GeneratedScfState,
    reference: &RoksReference,
) -> Result<UnrestrictedScfInput> {
    Ok(UnrestrictedScfInput {
        h_core: core_hamiltonian(generated)?,
        overlap: Matrix::clone(&generated.overlap),
        alpha_electrons: reference.n_closed + reference.n_open,
        beta_electrons: reference.n_closed,
        initial_alpha_density: None,
        initial_beta_density: None,
    })
}

/// The exact ROKS orbital Hessian at a reference, on the non-redundant
/// rotations `t_pq` (`p < q`, occupations differing in either spin) — the
/// Z-vector operator of MRSF the MRSF gradient (theory §31.9). The action is the one the
/// SOSCF uses and the Hessian gate checks against Richardson differences of
/// `E(t)`.
pub(crate) struct RoksOrbitalHessian<'a> {
    model: RoksModel<'a>,
    point: RoksPoint,
    kernel: super::direct_minimization::KernelAt,
}

impl<'a> RoksOrbitalHessian<'a> {
    /// # Errors
    /// Anything the Fock build or the kernel set-up returns.
    pub(crate) fn new(
        potential: &'a mut GeneratedSccPotential,
        input: &'a UnrestrictedScfInput,
        reference: &RoksReference,
    ) -> Result<Self> {
        let pairs = active_pairs(&reference.alpha_occupations, &reference.beta_occupations);
        let mut model = RoksModel {
            input,
            potential,
            f_alpha: reference.alpha_occupations.clone(),
            f_beta: reference.beta_occupations.clone(),
            pairs,
            torus: None,
        };
        let point = model.point(reference.coefficients.clone())?;
        let kernel = super::direct_minimization::kernel_at(
            model.potential,
            &[point.densities[0].clone(), point.densities[1].clone()],
        )?;
        Ok(Self {
            model,
            point,
            kernel,
        })
    }

    /// The rotation pairs `(p, q)`, `p < q`, in the parameter order.
    pub(crate) fn pairs(&self) -> &[(usize, usize)] {
        &self.model.pairs
    }

    /// `H d`.
    ///
    /// # Errors
    /// Anything the kernel returns.
    pub(crate) fn apply(&mut self, direction: &[f64]) -> Result<Vec<f64>> {
        self.model
            .hessian_action(&self.point, &self.kernel, direction)
    }

    /// The one-electron diagonal (the preconditioner), floored.
    pub(crate) fn diagonal(&self) -> Vec<f64> {
        self.model.diagonal(&self.point)
    }

    /// `max |g|` at the point (the stationarity the Z-vector relies on).
    pub(crate) fn gradient_max(&self) -> f64 {
        max_abs(&self.model.gradient(&self.point))
    }

    /// [`RoksModel::joint_action`] at the reference.
    ///
    /// # Errors
    /// Anything the kernel returns.
    pub(crate) fn apply_joint(
        &mut self,
        direction: &[f64],
        occupation: [&[f64]; 2],
    ) -> Result<(Vec<f64>, [Vec<f64>; 2])> {
        self.model
            .joint_action(&self.point, &self.kernel, direction, occupation)
    }

    /// `(𝒦^α, 𝒦^β)[δP^α, δP^β]`: the exact UCPHF kernel at the reference.
    ///
    /// # Errors
    /// Anything the kernel returns.
    pub(crate) fn kernel_images(&mut self, deltas: &[Matrix]) -> Result<Vec<Matrix>> {
        super::direct_minimization::apply_kernel(self.model.potential, &self.kernel, deltas)
    }
}

/// The ROKS total energy and its analytic nuclear gradient (theory §31.9,
/// MRSF the ROKS gradient).
#[derive(Clone, Debug)]
pub struct RoksGradient {
    /// `E_ROKS` (total, Eh); at `kT > 0` the free energy `A = E − TS`.
    pub energy_total: f64,
    /// `dE/dR` (Eh/bohr), per atom.
    pub gradient: Vec<[f64; 3]>,
    /// Dipole moment of the ROKS density (e·bohr) about the coordinate
    /// origin; `None` for a cell, whose dipole is not a cell property.
    pub dipole: Option<[f64; 3]>,
}

/// The ROKS gradient at a converged reference. With the orbitals parameterized as
/// `C(R) = C(1 − ½ CᵀS^{(R)}C) e^{K(R)}`, stationarity removes `dK/dR` and
/// the orthonormalization leaves the Pulay term with
///
/// ```text
///   W = C · ½(ε + εᵀ) · Cᵀ,   ε = Σ_σ F̃^σ f^σ
/// ```
///
/// — the half-sum is the exact form of `−½ Σ_σ tr(F̃^σ (S̃f + fS̃))`, not a
/// repair of an asymmetric `ε` (whose asymmetry is the stationarity measure
/// the reference reports). At `kT > 0` the occupation derivative vanishes by
/// the Fermi condition at fixed `N_σ`, so the same `W` holds with the
/// fractional `f`. Everything else is production's own gradient assembly at
/// the ROKS spin densities
/// ([`crate::magnetic::electronic_state_at_spin_densities`]), which is the
/// derivative of the functional the reference minimizes. Returns the
/// gradient and the generated state refilled at the ROKS densities (the
/// frame the MRSF gradient differentiates in).
///
/// A `post-scf` CPCM-X request adds the non-electrostatic `ΔG(q)` and its
/// gradient, whose charge response is that of the ROKS orbitals.
///
/// # Errors
/// A missing derivative-buffer family; anything the assembly returns.
pub(crate) fn roks_gradient_at_reference(
    calculator: &crate::calculator::GxtbCalculator,
    generated: &GeneratedScfState,
    reference: &RoksReference,
) -> Result<(RoksGradient, GeneratedScfState)> {
    if generated
        .electronic_state
        .overlap_derivatives
        .as_ref()
        .is_none_or(|derivatives| derivatives.is_empty())
    {
        return Err(GxtbError::InvalidInput(
            "the ROKS gradient needs the state's derivative buffers (generate it with \
             include_derivative_buffers = true)"
                .to_string(),
        ));
    }
    roks_energy_and_gradient(calculator, generated, reference)
}

/// [`roks_gradient_at_reference`] on a state that may carry no derivative
/// buffers: the total energy is complete either way, the gradient then empty
/// of every term that needs them and not to be read.
fn roks_energy_and_gradient(
    calculator: &crate::calculator::GxtbCalculator,
    generated: &GeneratedScfState,
    reference: &RoksReference,
) -> Result<(RoksGradient, GeneratedScfState)> {
    let c = &reference.coefficients;
    let mut half_sum = reference.multipliers.clone();
    half_sum.add_assign(&reference.multipliers.transpose())?;
    let half_sum = half_sum.scaled(0.5);
    let energy_weighted = c.mul(&half_sum)?.mul(&c.transpose())?;
    let total = summed_spin_density(&reference.alpha_density, &reference.beta_density)?;
    let mut state = crate::magnetic::electronic_state_at_spin_densities(
        generated,
        &total,
        &reference.alpha_density,
        &reference.beta_density,
        energy_weighted,
    )?;
    state.alpha_fock = Some(reference.alpha_fock.clone());
    state.beta_fock = Some(reference.beta_fock.clone());
    let molecule = generated.scc_potential.molecule.clone();
    let result = calculator.calculate(&molecule, &state)?;
    let mut refilled = generated.clone();
    refilled.electronic_state = state;
    let dipole = if molecule.cell().is_none() {
        Some(crate::response::apt::state_dipole(&molecule, &refilled)?)
    } else {
        None
    };
    let mut gradient = RoksGradient {
        energy_total: result.energy.total() + reference.entropy_term,
        gradient: result.gradient,
        dipole,
    };
    if crate::solvation::cpcmx_post::requested(&generated.scc_options) {
        let mut response_state = generated.clone();
        let (first, legs) = crate::response::mrsf::hessian::roks_first_order_legs(
            calculator,
            &molecule,
            &generated.scc_options,
            &mut response_state,
            &refilled,
            reference,
            1.0e-10,
            molecule.cell().is_none(),
            1,
        )?;
        if let Some(dipole) = gradient.dipole.as_mut() {
            let extra = crate::solvation::cpcmx_post::electric::dipole_from_density_response(
                &refilled,
                &generated.scc_options,
                &first.field_density,
            )?;
            for (value, extra) in dipole.iter_mut().zip(extra) {
                *value += extra;
            }
        }
        let density: Vec<Matrix> = legs
            .density
            .iter()
            .map(|[alpha, beta]| summed_spin_density(alpha, beta))
            .collect::<Result<_>>()?;
        let correction = crate::solvation::cpcmx_post::correction_at_density_response(
            &molecule,
            &generated.scc_options,
            &refilled,
            &density,
        )?;
        gradient.energy_total += correction.energy;
        for (value, extra) in gradient.gradient.iter_mut().zip(correction.gradient) {
            for axis in 0..3 {
                value[axis] += extra[axis];
            }
        }
    }
    Ok((gradient, refilled))
}

/// The ROKS reference of `molecule` with its total energy and analytic
/// nuclear gradient (MRSF the ROKS gradient). As [`restricted_open_shell_reference`], plus
/// the gradient's own refusal (no derivative buffers).
///
/// # Errors
/// As the two functions it chains, and a reference that did not converge.
pub fn restricted_open_shell_gradient(
    calculator: &crate::calculator::GxtbCalculator,
    molecule: &Molecule,
    options: &GeneratedScfOptions,
    gradient_tolerance: f64,
    driver: RoksDriver,
) -> Result<(RoksReference, RoksGradient)> {
    let (generated, reference) =
        restricted_open_shell_reference(calculator, molecule, options, gradient_tolerance, driver)?;
    if !reference.converged {
        return Err(GxtbError::InvalidInput(format!(
            "ROKS gradient: the reference did not converge (max |g| {:.3e} after {} cycles)",
            reference.gradient_max, reference.cycles
        )));
    }
    let (gradient, _) = roks_gradient_at_reference(calculator, &generated, &reference)?;
    Ok((reference, gradient))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::calculator::GxtbCalculator;
    use crate::molecule::{Atom, Molecule};
    use crate::parameters::ParameterStore;

    fn calculator() -> GxtbCalculator {
        GxtbCalculator::new(ParameterStore::from_path("data/parameters").expect("parameters"))
    }

    fn tight() -> GeneratedScfOptions {
        let mut options = GeneratedScfOptions::default();
        options.scf.energy_tolerance = 1.0e-12;
        options.scf.density_tolerance = 1.0e-10;
        options
    }

    /// Triplet O2 at 1.21 Å — two open π* shells, the MRSF reference shape.
    fn oxygen() -> Molecule {
        Molecule::with_charge_and_multiplicity(
            vec![
                Atom {
                    atomic_number: 8,
                    position: [0.0, 0.0, 0.0],
                },
                Atom {
                    atomic_number: 8,
                    position: [0.0, 0.0, 2.2866],
                },
            ],
            0,
            3,
        )
        .expect("O2")
    }

    /// Triplet twisted ethylene (90°), the MRSF test case of theory §31.13.
    fn twisted_ethylene() -> Molecule {
        let a = 1.8897261246257702;
        Molecule::with_charge_and_multiplicity(
            vec![
                Atom {
                    atomic_number: 6,
                    position: [0.0, 0.0, 0.0],
                },
                Atom {
                    atomic_number: 6,
                    position: [0.0, 0.0, 1.40 * a],
                },
                Atom {
                    atomic_number: 1,
                    position: [0.92 * a, 0.0, -0.56 * a],
                },
                Atom {
                    atomic_number: 1,
                    position: [-0.92 * a, 0.0, -0.56 * a],
                },
                Atom {
                    atomic_number: 1,
                    position: [0.0, 0.92 * a, 1.96 * a],
                },
                Atom {
                    atomic_number: 1,
                    position: [0.0, -0.92 * a, 1.96 * a],
                },
            ],
            0,
            3,
        )
        .expect("ethylene")
    }

    /// Triplet O2 in a skewed Γ-point cell (8 × 8.2 × 8.4 bohr).
    fn oxygen_cell() -> Molecule {
        oxygen().with_cell(
            crate::periodic::Lattice::new([[8.0, 0.0, 0.0], [0.4, 8.2, 0.0], [-0.3, 0.5, 8.4]])
                .expect("cell"),
        )
    }

    fn uhf(molecule: &Molecule, options: &GeneratedScfOptions) -> GeneratedScfState {
        calculator()
            .generate_scf_state(molecule, options.clone())
            .expect("UHF")
    }

    fn noise(len: usize, seed: u64) -> Vec<f64> {
        let mut state = seed;
        (0..len)
            .map(|_| {
                state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                ((state >> 11) as f64 / (1u64 << 53) as f64) - 0.5
            })
            .collect()
    }

    /// Gate (§31.13, §31.2a): the gradient and the EXACT Hessian action at
    /// the reference's occupations against Richardson differences of `E(t)`
    /// along a random rotation, at a point kicked off the minimum (so the
    /// Fock blocks that stationarity removes are nonzero and every term of
    /// the action is exercised). Returns the reference.
    fn hessian_gate(
        label: &str,
        molecule: &Molecule,
        options: &GeneratedScfOptions,
    ) -> RoksReference {
        let mut generated = uhf(molecule, options);
        let reference =
            roks_from_unrestricted_state(&mut generated, options, 1.0e-8, RoksDriver::Both, None)
                .unwrap_or_else(|error| panic!("{label}: ROKS failed: {error}"));
        assert!(reference.converged, "{label}: ROKS did not converge");
        let unrestricted = generated.unrestricted_scf.clone().expect("UHF");
        let overlap = Matrix::clone(&generated.overlap);
        let input = UnrestrictedScfInput {
            h_core: core_hamiltonian(&generated).expect("h_core"),
            overlap: overlap.clone(),
            alpha_electrons: reference.n_closed + reference.n_open,
            beta_electrons: reference.n_closed,
            initial_alpha_density: None,
            initial_beta_density: None,
        };
        let pairs = active_pairs(&reference.alpha_occupations, &reference.beta_occupations);
        let mut model = RoksModel {
            input: &input,
            potential: &mut generated.scc_potential,
            f_alpha: reference.alpha_occupations.clone(),
            f_beta: reference.beta_occupations.clone(),
            pairs,
            torus: None,
        };
        let minimum = model
            .point(reference.coefficients.clone())
            .expect("minimum");
        let kick: Vec<f64> = noise(model.pairs.len(), 7)
            .iter()
            .map(|v| 0.05 * v)
            .collect();
        let point = model.rotated(&minimum, &kick).expect("kicked");
        let gradient = model.gradient(&point);
        let kernel = super::super::direct_minimization::kernel_at(
            model.potential,
            &[point.densities[0].clone(), point.densities[1].clone()],
        )
        .expect("kernel");
        let direction = noise(model.pairs.len(), 31);
        let hd = model
            .hessian_action(&point, &kernel, &direction)
            .expect("Hd");
        let mut energy_at = |t: f64| -> f64 {
            let step: Vec<f64> = direction.iter().map(|v| t * v).collect();
            model.rotated(&point, &step).expect("E(t)").energy
        };
        let h = 2.0e-3;
        let (p1, m1) = (energy_at(h), energy_at(-h));
        let (p2, m2) = (energy_at(0.5 * h), energy_at(-0.5 * h));
        let d1 = (4.0 * ((p2 - m2) / h) - (p1 - m1) / (2.0 * h)) / 3.0;
        let second_h = (p1 - 2.0 * point.energy + m1) / (h * h);
        let second_half = (p2 - 2.0 * point.energy + m2) / (0.25 * h * h);
        let d2 = (4.0 * second_half - second_h) / 3.0;
        let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f64>();
        let (gd, dhd) = (dot(&gradient, &direction), dot(&direction, &hd));
        eprintln!(
            "ROKS gate {label}: A_ROKS {:.12} (E {:.12}, -TS {:.3e}) vs E_UHF {:.12}; g.d \
             {gd:+.10e} vs {d1:+.10e} (|delta| {:.3e}); d.Hd {dhd:+.10e} vs {d2:+.10e} \
             (relative {:.3e}); multipliers asymmetric by {:.3e}, max |df| {:.3e}; {} cycles",
            reference.free_energy_electronic,
            reference.energy_electronic,
            reference.entropy_term,
            unrestricted.energy_electronic,
            (gd - d1).abs(),
            (dhd - d2).abs() / d2.abs(),
            reference.multiplier_asymmetry,
            reference.occupation_change,
            reference.cycles
        );
        assert!(
            (gd - d1).abs() <= 1.0e-7 * gd.abs().max(1.0e-3),
            "{label}: gradient"
        );
        assert!(
            (dhd - d2).abs() <= 1.0e-6 * d2.abs(),
            "{label}: Hessian action"
        );
        assert!(
            reference.multiplier_asymmetry <= 1.0e-6,
            "{label}: multipliers"
        );
        assert!(
            reference.occupation_change <= 1.0e-8,
            "{label}: occupations"
        );
        reference
    }

    #[test]
    fn the_roks_gradient_and_exact_hessian_action_match_differences_of_the_energy() {
        for (label, molecule) in [("O2", oxygen()), ("twisted ethylene", twisted_ethylene())] {
            let options = tight();
            let reference = hessian_gate(label, &molecule, &options);
            assert!(
                reference.energy_electronic >= reference.uhf_energy_electronic - 1.0e-9,
                "{label}: ROKS below UHF"
            );
        }
    }

    /// Gate (§31.2a): a Γ-point cell, a smeared reference, an NN-shifted
    /// functional, and ALPB and CPCM-X (`scf`) solvents — each through the
    /// same model check and exact-Hessian gate.
    #[test]
    fn the_roks_reference_widened_to_cells_smearing_nn_and_solvents_is_exact_too() {
        let mut cell = tight();
        cell.scf.max_cycles = 400;
        hessian_gate("O2 in a Γ-point cell", &oxygen_cell(), &cell);

        let mut smeared = tight();
        smeared.scf.electronic_kt = Some(2.0e-2);
        let reference = hessian_gate("twisted ethylene, kT = 2e-2", &twisted_ethylene(), &smeared);
        assert!(
            reference.entropy_term < 0.0,
            "the smeared reference is not smeared"
        );

        let molecule = twisted_ethylene();
        let mut shifted = tight();
        let atoms = molecule.len();
        let mut shifts = crate::nn::NnParameterShifts::zeros(atoms, 4);
        shifts
            .set(
                "hubbard_derivs",
                (0..atoms).map(|a| 150.0 - 35.0 * a as f64).collect(),
            )
            .expect("set");
        shifts
            .set(
                "increment",
                (0..atoms).map(|a| -110.0 + 30.0 * a as f64).collect(),
            )
            .expect("set");
        shifted.nn_shifts = Some(std::sync::Arc::new(shifts));
        hessian_gate("twisted ethylene, NN shifts", &molecule, &shifted);

        let mut alpb = tight();
        alpb.solvation = Some(
            crate::solvation::SolvationRequest::from_solvent_name("data/parameters", "water")
                .expect("ALPB water"),
        );
        hessian_gate("twisted ethylene, ALPB water", &molecule, &alpb);

        let mut cpcmx = tight();
        cpcmx.solvation = Some(
            crate::solvation::SolvationRequest::cpcmx_from_spec("data/parameters", "water", None)
                .expect("CPCM-X water"),
        );
        hessian_gate("twisted ethylene, CPCM-X water", &molecule, &cpcmx);
    }

    /// Gate (§31.2a): `kT → 0` reproduces the integer ROKS.
    #[test]
    fn the_smeared_roks_tends_to_the_integer_one() {
        let molecule = twisted_ethylene();
        let options = tight();
        let mut generated = uhf(&molecule, &options);
        let integer =
            roks_from_unrestricted_state(&mut generated, &options, 1.0e-9, RoksDriver::Both, None)
                .expect("integer");
        let mut cold = tight();
        cold.scf.electronic_kt = Some(1.0e-4);
        let mut generated = uhf(&molecule, &cold);
        let smeared =
            roks_from_unrestricted_state(&mut generated, &cold, 1.0e-9, RoksDriver::Both, None)
                .expect("smeared");
        eprintln!(
            "ROKS kT -> 0: integer E {:.12}, kT = 1e-4 A {:.12} (E {:.12}, -TS {:.3e})",
            integer.energy_electronic,
            smeared.free_energy_electronic,
            smeared.energy_electronic,
            smeared.entropy_term
        );
        assert!(
            (smeared.free_energy_electronic - integer.energy_electronic).abs() <= 1.0e-8,
            "the kT -> 0 limit"
        );
    }

    /// Gate (§31.13, ROKS): Guest–Saunders + DIIS alone and the production
    /// route (with SOSCF) reach the same energy to 1e-10 Eh and the same
    /// densities to 1e-7. The effective Fock's diagonal blocks (its
    /// canonicalization) only steer the Guest–Saunders iterations; SOSCF uses
    /// none, so the agreement is the invariance of the stationary point under
    /// that choice. Orbital energies are NOT invariant, which is why no
    /// surface reports ROKS orbital energies.
    #[test]
    fn guest_saunders_diis_and_soscf_reach_the_same_roks_energy() {
        let options = tight();
        let mut generated = uhf(&twisted_ethylene(), &options);
        let both =
            roks_from_unrestricted_state(&mut generated, &options, 1.0e-9, RoksDriver::Both, None)
                .expect("both");
        let mut generated = uhf(&twisted_ethylene(), &options);
        let diis = roks_from_unrestricted_state(
            &mut generated,
            &options,
            1.0e-9,
            RoksDriver::GuestSaunders,
            None,
        )
        .expect("GS-DIIS");
        eprintln!(
            "ROKS drivers: production {:.12} ({} cycles), GS-DIIS {:.12} ({} cycles), |delta| \
             {:.3e}",
            both.energy_electronic,
            both.cycles,
            diis.energy_electronic,
            diis.cycles,
            (both.energy_electronic - diis.energy_electronic).abs()
        );
        for (cycle, phase, energy, g) in &both.history {
            eprintln!("  {cycle:3} {phase:15} {energy:.12} {g:.3e}");
        }
        let density_gap = |a: &Matrix, b: &Matrix| {
            a.data()
                .iter()
                .zip(b.data())
                .fold(0.0_f64, |m, (x, y)| m.max((x - y).abs()))
        };
        let densities = density_gap(&both.alpha_density, &diis.alpha_density)
            .max(density_gap(&both.beta_density, &diis.beta_density));
        eprintln!("ROKS drivers: max |P(production) - P(GS-DIIS)| {densities:.3e}");
        assert!(both.converged && diis.converged);
        assert!((both.energy_electronic - diis.energy_electronic).abs() <= 1.0e-10);
        assert!(
            densities <= 1.0e-7,
            "the ROKS densities depend on the driver"
        );
    }

    /// `molecule` with one Cartesian coordinate moved by `step` bohr.
    pub(crate) fn displaced(molecule: &Molecule, atom: usize, axis: usize, step: f64) -> Molecule {
        let mut atoms = molecule.atoms().to_vec();
        atoms[atom].position[axis] += step;
        Molecule::with_charge_and_multiplicity(
            atoms,
            molecule.total_charge(),
            molecule.spin_multiplicity(),
        )
        .expect("displaced")
    }

    /// Central differences of `f` at `h`, `h/2`, `h/4`: the Richardson value
    /// `(4D(h/4) − D(h/2))/3` and the ratio `(D(h) − D(h/2))/(D(h/2) − D(h/4))`
    /// (4 for an `h²` error; `NaN` when the differences are at noise level).
    pub(crate) fn richardson(mut f: impl FnMut(f64) -> f64, h: f64) -> (f64, f64) {
        let mut central = |step: f64| (f(step) - f(-step)) / (2.0 * step);
        let (d1, d2, d4) = (central(h), central(0.5 * h), central(0.25 * h));
        let ratio = if (d2 - d4).abs() > 1.0e-10 {
            (d1 - d2) / (d2 - d4)
        } else {
            f64::NAN
        };
        ((4.0 * d4 - d2) / 3.0, ratio)
    }

    /// Gate (§31.9, the ROKS gradient): the ROKS analytic gradient against Richardson
    /// differences of the ROKS energy on coordinates of twisted ethylene —
    /// integer, `kT = 2e-2` (genuinely fractional occupations), NN-shifted and in ALPB water — and the
    /// bookkeeping `E_tot(ROKS) − E_tot(UHF) = E_el(ROKS) − E_el(UHF)`
    /// (production's assembly at the ROKS densities is the functional the
    /// reference minimizes).
    #[test]
    fn the_roks_gradient_is_the_derivative_of_the_roks_energy() {
        let calc = calculator();
        let mut smeared = tight();
        smeared.scf.electronic_kt = Some(2.0e-2);
        let molecule = twisted_ethylene();
        let mut shifted = tight();
        let atoms = molecule.len();
        let mut shifts = crate::nn::NnParameterShifts::zeros(atoms, 4);
        shifts
            .set(
                "hubbard_derivs",
                (0..atoms).map(|a| 150.0 - 35.0 * a as f64).collect(),
            )
            .expect("set");
        shifted.nn_shifts = Some(std::sync::Arc::new(shifts));
        let mut alpb = tight();
        alpb.solvation = Some(
            crate::solvation::SolvationRequest::from_solvent_name("data/parameters", "water")
                .expect("ALPB water"),
        );
        let both = vec![(0usize, 2usize), (2, 0)];
        let one = vec![(2usize, 0usize)];
        for (label, options, coordinates) in [
            ("integer", tight(), both.clone()),
            ("kT = 2e-2", smeared, both),
            ("NN shifts", shifted, one.clone()),
            ("ALPB water", alpb, one),
        ] {
            let (reference, gradient) = restricted_open_shell_gradient(
                &calc,
                &molecule,
                &options,
                1.0e-10,
                RoksDriver::Both,
            )
            .expect("ROKS gradient");
            if options.scf.resolved_electronic_kt() > 0.0 {
                assert!(
                    reference.entropy_term < 0.0,
                    "{label}: the smeared reference is not smeared"
                );
            }
            if options.scf.resolved_electronic_kt() == 0.0 {
                let generated = uhf(&molecule, &options);
                let uhf_total = calc
                    .calculate(&molecule, &generated.electronic_state)
                    .expect("UHF total")
                    .energy
                    .total();
                let bookkeeping = (gradient.energy_total - uhf_total)
                    - (reference.energy_electronic - reference.uhf_energy_electronic);
                eprintln!("ROKS the ROKS gradient {label}: bookkeeping residual {bookkeeping:.3e}");
                assert!(bookkeeping.abs() <= 1.0e-9, "{label}: bookkeeping");
            }
            let mut sum = [0.0_f64; 3];
            for g in &gradient.gradient {
                for axis in 0..3 {
                    sum[axis] += g[axis];
                }
            }
            for (atom, axis) in coordinates {
                let energy = |step: f64| -> f64 {
                    restricted_open_shell_gradient(
                        &calc,
                        &displaced(&molecule, atom, axis, step),
                        &options,
                        1.0e-10,
                        RoksDriver::Both,
                    )
                    .expect("displaced ROKS")
                    .1
                    .energy_total
                };
                let (fd, ratio) = richardson(energy, 1.0e-2);
                let analytic = gradient.gradient[atom][axis];
                eprintln!(
                    "ROKS the ROKS gradient {label}: atom {atom} axis {axis}: analytic {analytic:+.10e}, \
                     Richardson {fd:+.10e}, |delta| {:.3e}, ratio {ratio:.3}; sum rule {:.3e}",
                    (analytic - fd).abs(),
                    sum.iter().fold(0.0_f64, |m, v| m.max(v.abs()))
                );
                assert!(
                    (analytic - fd).abs() <= 1.0e-6 * analytic.abs().max(1.0e-2),
                    "{label}"
                );
                assert!(
                    ratio.is_nan() || (3.5..=4.5).contains(&ratio),
                    "{label}: ratio {ratio}"
                );
            }
            assert!(
                sum.iter().all(|v| v.abs() <= 1.0e-9),
                "{label}: translation sum rule"
            );
        }
    }

    /// Diagnosis of the known `kT > 0` stall (0.4.0 known issue): the
    /// displaced twisted-ethylene points of the ROKS gradient `kT = 2e-2` gate, each
    /// run to the gate's 1e-10 and reported rather than asserted — whether
    /// the run converged, the final orbital gradient and occupation change
    /// separately, and the history (every 10th alternation plus the last 12),
    /// so a plateau can be told from slow linear decay or an oscillation.
    /// `#[ignore]`, run on demand.
    #[test]
    #[ignore]
    fn roks_smeared_stall_diagnosis() {
        let mut smeared = tight();
        smeared.scf.electronic_kt = Some(2.0e-2);
        let molecule = twisted_ethylene();
        for (atom, axis) in [(0usize, 2usize), (2, 0)] {
            for step in [1.0e-2, -1.0e-2, 5.0e-3, -5.0e-3] {
                let displaced_molecule = displaced(&molecule, atom, axis, step);
                let mut generated = uhf(&displaced_molecule, &smeared);
                let reference = roks_from_unrestricted_state(
                    &mut generated,
                    &smeared,
                    1.0e-10,
                    RoksDriver::Both,
                    None,
                )
                .expect("ROKS (converged or not)");
                let label = format!("atom {atom} axis {axis} step {step:+.1e}");
                eprintln!(
                    "[ROKS kT stall] {label}: converged {}, cycles {}, max|g| {:.3e}, max|df| {:.3e}, \
                     multiplier asymmetry {:.3e}",
                    reference.converged,
                    reference.cycles,
                    reference.gradient_max,
                    reference.occupation_change,
                    reference.multiplier_asymmetry
                );
                let count = reference.history.len();
                for (index, (cycle, phase, free, measure)) in reference.history.iter().enumerate() {
                    if index % 10 == 0 || index + 12 >= count {
                        eprintln!(
                            "[ROKS kT stall] {label}:   cycle {cycle:3} {phase} A {free:+.12e} \
                             max(|g|,|df|) {measure:.3e}"
                        );
                    }
                }
            }
        }
    }

    /// Gate (§31.13, ROKS): with no open shell the ROKS energy is the RHF one.
    #[test]
    fn a_roks_reference_without_open_shells_is_the_rhf() {
        let mut options = tight();
        options.force_unrestricted = true;
        let water = Molecule::new(
            vec![
                Atom {
                    atomic_number: 8,
                    position: [0.0, 0.0, 0.2217],
                },
                Atom {
                    atomic_number: 1,
                    position: [0.0, 1.4309, -0.8867],
                },
                Atom {
                    atomic_number: 1,
                    position: [0.0, -1.4309, -0.8867],
                },
            ],
            0,
        )
        .expect("water");
        let mut generated = uhf(&water, &options);
        let reference =
            roks_from_unrestricted_state(&mut generated, &options, 1.0e-9, RoksDriver::Both, None)
                .expect("ROKS");
        let rhf = calculator()
            .generate_scf_state(&water, tight())
            .expect("RHF");
        eprintln!(
            "ROKS n_O = 0: {:.12} vs RHF {:.12}",
            reference.energy_electronic, rhf.scf.energy_electronic
        );
        assert_eq!(reference.n_open, 0);
        assert!((reference.energy_electronic - rhf.scf.energy_electronic).abs() <= 1.0e-10);
    }
}
