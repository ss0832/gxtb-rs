// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! The EXACT analytic gradient of the DC-g-xTB free energy (v0.6.0).
//!
//! The Yang–Lee DC density is the fixed point of the DC map
//! `P = Φ(F(P), S)`, not a minimizer of the free energy, so the ordinary
//! assembly gradient evaluated at the DC density (what
//! [`super::run_dc`] reports) misses the response of the density. This module
//! adds it through a Lagrangian with the DC map as the constraint.
//!
//! # The formula (derivation note `derivations/B-dc-exact-gradient.md`)
//!
//! With `A = E[P; R] − T S_DC(F, S)` and `F = F(P; R)`,
//!
//! ```text
//!   h = Φ_Fᵀ F − T S_F*                      (the non-variational residual)
//!   (1 − Φ_Fᵀ K) y = h                        (the adjoint / Z-vector equation)
//!   dA/dR = ∂_R E|_P − Tr(W_eff S^R) + ⟨y, F^R⟩,
//!   W_eff = −∂/∂S [⟨F + K y, P(F, S)⟩ − T S_DC(F, S)]
//! ```
//!
//! where every derivative of the DC map is TOTAL (the common chemical
//! potential is eliminated through the central-weighted electron count).
//! In the single-subsystem limit the Fermi filling is the stationary point of
//! the Mermin functional, `h = 0`, `y = 0` and `W_eff` is the ordinary
//! Fermi-weighted `W`: the formula reduces to the production gradient.
//!
//! # The spectral adjoint
//!
//! Every quantity the formula differentiates is a sum over subsystems of
//! `⟨A_α, U_α φ(ε_α) U_αᵀ⟩` for a spectral function `φ` of the local
//! generalized eigenproblem `F_α U = S_α U ε`: the density (`φ = m f`,
//! `A = p^α ∘ X`), the count and the entropy (`A = p^α ∘ S_α`, because the
//! central norm `n_p = u_pᵀ (p∘S) u_p` makes `Σ_p n_p φ_p = ⟨p∘S, U φ Uᵀ⟩`).
//! For such a term
//!
//! ```text
//!   ∂/∂F = U (L^φ ∘ Ã) Uᵀ,    ∂/∂S = −U (L^{εφ} ∘ Ã) Uᵀ (+ p ∘ U φ Uᵀ if A = p∘S),
//!   Ã = Uᵀ A U,   L^g_pq = (g(ε_p) − g(ε_q)) / (ε_p − ε_q),  L^g_pp = g'(ε_p),
//! ```
//!
//! and the level is eliminated as `∇J − (∂_μ J / ∂_μ N) ∇N`.

use crate::calculator::GxtbCalculator;
use crate::error::{GxtbError, Result};
use crate::matrix::Matrix;
use crate::molecule::Molecule;
use crate::scf::EigenDecomposition;

use super::driver::DcCalculation;
use super::scf::SubsystemBlocks;

/// A spectral function of the reduced level `x = (ε − μ)/kT`, with its
/// derivative in `ε`.
#[derive(Clone, Copy, Debug)]
enum Spectral {
    /// `m f(x)`.
    Occupation,
    /// `m kT [f ln f + (1−f) ln(1−f)](x)` — the per-level `−T S` factor.
    NegativeEntropy,
}

/// The data of one converged DC step needed to differentiate it.
pub(crate) struct DcSpectralAdjoint<'a> {
    blocks: &'a [SubsystemBlocks],
    solutions: &'a [EigenDecomposition],
    overlap: &'a Matrix,
    level: f64,
    kt: f64,
    degeneracy: f64,
}

/// `(∂J/∂F, ∂J/∂S)` at fixed level, and `∂J/∂μ`.
struct Partials {
    fock: Matrix,
    overlap: Matrix,
    level: f64,
}

impl<'a> DcSpectralAdjoint<'a> {
    pub(crate) fn new(
        blocks: &'a [SubsystemBlocks],
        solutions: &'a [EigenDecomposition],
        overlap: &'a Matrix,
        level: f64,
        kt: f64,
        degeneracy: f64,
    ) -> Result<Self> {
        if !(kt > 0.0 && kt.is_finite()) || !level.is_finite() {
            return Err(GxtbError::InvalidInput(
                "the exact DC gradient needs a positive finite electronic temperature and a \
                 resolved Fermi level (the zero-temperature DC map is not differentiable)"
                    .into(),
            ));
        }
        if blocks.len() != solutions.len() {
            return Err(GxtbError::DimensionMismatch {
                context: "DC spectral adjoint".into(),
                expected: format!("{} subsystem solutions", blocks.len()),
                actual: format!("{}", solutions.len()),
            });
        }
        Ok(Self {
            blocks,
            solutions,
            overlap,
            level,
            kt,
            degeneracy,
        })
    }

    fn value(&self, kind: Spectral, energy: f64) -> f64 {
        let x = (energy - self.level) / self.kt;
        match kind {
            Spectral::Occupation => self.degeneracy * crate::scf::thermal::fermi_pair(x).0,
            Spectral::NegativeEntropy => {
                self.degeneracy * self.kt * crate::scf::thermal::negative_entropy(x)
            }
        }
    }

    /// `dφ/dε`.
    fn slope(&self, kind: Spectral, energy: f64) -> f64 {
        let x = (energy - self.level) / self.kt;
        let (f, hole) = crate::scf::thermal::fermi_pair(x);
        match kind {
            Spectral::Occupation => -self.degeneracy * f * hole / self.kt,
            Spectral::NegativeEntropy => self.degeneracy * x * f * hole,
        }
    }

    /// The divided difference of `g = φ` (`weighted = false`) or `g = εφ`
    /// (`weighted = true`). Close levels take the derivative at the midpoint:
    /// the error is `O(Δ²)` in a function that varies on the scale `kT`.
    fn divided(&self, kind: Spectral, weighted: bool, a: f64, b: f64) -> f64 {
        let g = |e: f64| {
            let v = self.value(kind, e);
            if weighted { e * v } else { v }
        };
        let dg = |e: f64| {
            let d = self.slope(kind, e);
            if weighted { self.value(kind, e) + e * d } else { d }
        };
        let delta = a - b;
        if delta.abs() <= 1.0e-6 * self.kt {
            dg(0.5 * (a + b))
        } else {
            (g(a) - g(b)) / delta
        }
    }

    /// Partials of `Σ_α ⟨A_α, U φ Uᵀ⟩` where `A_α = p^α ∘ X_α` (`metric =
    /// false`) or `A_α = p^α ∘ S_α` (`metric = true`, which adds the explicit
    /// `p ∘ U φ Uᵀ` overlap term).
    fn partials(&self, kind: Spectral, contraction: Option<&Matrix>, metric: bool) -> Result<Partials> {
        let nao = self.overlap.nrows();
        let mut fock = Matrix::zeros(nao, nao);
        let mut overlap = Matrix::zeros(nao, nao);
        let mut level = 0.0;
        for (block, solved) in self.blocks.iter().zip(self.solutions) {
            let count = block.aos.len();
            let source = if metric { self.overlap } else {
                contraction.ok_or_else(|| GxtbError::InvalidInput("DC adjoint: no contraction".into()))?
            };
            let mut local = Matrix::zeros(count, count);
            for (i, &mu) in block.aos.iter().enumerate() {
                for (j, &nu) in block.aos.iter().enumerate() {
                    local[(i, j)] = block.pair_weight[i][j] * source[(mu, nu)];
                }
            }
            let u = &solved.vectors;
            let tilde = u.transpose().mul(&local)?.mul(u)?;
            let e = &solved.values;
            let mut lf = Matrix::zeros(count, count);
            let mut ls = Matrix::zeros(count, count);
            let mut phi = Matrix::zeros(count, count);
            for p in 0..count {
                level -= tilde[(p, p)] * self.slope(kind, e[p]);
                phi[(p, p)] = self.value(kind, e[p]);
                for q in 0..count {
                    lf[(p, q)] = self.divided(kind, false, e[p], e[q]) * tilde[(p, q)];
                    ls[(p, q)] = -self.divided(kind, true, e[p], e[q]) * tilde[(p, q)];
                }
            }
            let gf = u.mul(&lf)?.mul(&u.transpose())?;
            let gs = u.mul(&ls)?.mul(&u.transpose())?;
            let explicit = if metric { Some(u.mul(&phi)?.mul(&u.transpose())?) } else { None };
            for (i, &mu) in block.aos.iter().enumerate() {
                for (j, &nu) in block.aos.iter().enumerate() {
                    fock[(mu, nu)] += gf[(i, j)];
                    overlap[(mu, nu)] += gs[(i, j)];
                    if let Some(explicit) = &explicit {
                        overlap[(mu, nu)] += block.pair_weight[i][j] * explicit[(i, j)];
                    }
                }
            }
        }
        fock.symmetrize();
        overlap.symmetrize();
        Ok(Partials { fock, overlap, level })
    }

    /// `∂J/∂w^α_A` for every subsystem member, for the SAME `J` as
    /// [`Self::gradients_with_multiplier`] with its multiplier `λ`:
    /// `∂J/∂p^α_ij = [(X − λS) ∘ D_α + c S ∘ E_α]_ij` with `D_α = U (m f) Uᵀ`,
    /// `E_α = U (m kT s) Uᵀ`, and `p_ij = ½(w_A + w_B)` folds the pair
    /// gradient onto the atoms as row sums.
    pub(crate) fn weight_coefficients(
        &self,
        contraction: &Matrix,
        entropy: f64,
        lambda: f64,
        ao_atom: &[usize],
        subsystem_atoms: &[Vec<usize>],
    ) -> Result<Vec<Vec<f64>>> {
        let mut out = Vec::with_capacity(self.blocks.len());
        for ((block, solved), atoms) in self.blocks.iter().zip(self.solutions).zip(subsystem_atoms) {
            let count = block.aos.len();
            let u = &solved.vectors;
            let mut occ = Matrix::zeros(count, count);
            let mut ent = Matrix::zeros(count, count);
            for p in 0..count {
                occ[(p, p)] = self.value(Spectral::Occupation, solved.values[p]);
                ent[(p, p)] = self.value(Spectral::NegativeEntropy, solved.values[p]);
            }
            let d = u.mul(&occ)?.mul(&u.transpose())?;
            let e = u.mul(&ent)?.mul(&u.transpose())?;
            let mut coefficients = vec![0.0f64; atoms.len()];
            for (i, &mu) in block.aos.iter().enumerate() {
                let slot = atoms.iter().position(|&a| a == ao_atom[mu]).ok_or_else(|| {
                    GxtbError::InvalidInput("DC weight coefficients: AO outside its subsystem".into())
                })?;
                for (j, &nu) in block.aos.iter().enumerate() {
                    let s = self.overlap[(mu, nu)];
                    coefficients[slot] +=
                        (contraction[(mu, nu)] - lambda * s) * d[(i, j)] + entropy * s * e[(i, j)];
                }
            }
            out.push(coefficients);
        }
        Ok(out)
    }

    /// TOTAL gradients `(∂J/∂F, ∂J/∂S)` of
    /// `J = ⟨X, P(F, S)⟩ + c·(−T S_DC(F, S))`, the level eliminated through the
    /// central-weighted electron count.
    pub(crate) fn gradients(&self, contraction: Option<&Matrix>, entropy: f64) -> Result<(Matrix, Matrix)> {
        let (fock, overlap, _) = self.gradients_with_multiplier(contraction, entropy)?;
        Ok((fock, overlap))
    }

    /// [`Self::gradients`] plus the level multiplier `λ = ∂_μ J / ∂_μ N`.
    pub(crate) fn gradients_with_multiplier(
        &self,
        contraction: Option<&Matrix>,
        entropy: f64,
    ) -> Result<(Matrix, Matrix, f64)> {
        let nao = self.overlap.nrows();
        let mut fock = Matrix::zeros(nao, nao);
        let mut overlap = Matrix::zeros(nao, nao);
        let mut level = 0.0;
        if let Some(x) = contraction {
            let part = self.partials(Spectral::Occupation, Some(x), false)?;
            fock.add_assign(&part.fock)?;
            overlap.add_assign(&part.overlap)?;
            level += part.level;
        }
        if entropy != 0.0 {
            let part = self.partials(Spectral::NegativeEntropy, None, true)?;
            fock.add_scaled_assign(&part.fock, entropy)?;
            overlap.add_scaled_assign(&part.overlap, entropy)?;
            level += entropy * part.level;
        }
        let count = self.partials(Spectral::Occupation, None, true)?;
        if count.level == 0.0 {
            return Err(GxtbError::InvalidInput(
                "DC adjoint: the electron count does not depend on the level".into(),
            ));
        }
        let lambda = level / count.level;
        Ok((
            fock.sub(&count.fock.scaled(lambda))?,
            overlap.sub(&count.overlap.scaled(lambda))?,
            lambda,
        ))
    }
}

/// The exact DC gradient and the diagnostics of its adjoint solve.
#[derive(Clone, Debug)]
pub struct ExactDcGradient {
    /// `dA/dR` (Eh/bohr), including the density response of the DC map.
    pub gradient: Vec<[f64; 3]>,
    /// The ordinary assembly gradient at the DC density (the pre-0.6.0 DC
    /// gradient), for comparison.
    pub assembly_gradient: Vec<[f64; 3]>,
    /// `‖h‖_max`: how far the DC density is from a stationary point of `A`.
    pub non_variational_residual: f64,
    /// Relative residual of the adjoint solve.
    pub adjoint_residual: f64,
    /// Adjoint iterations.
    pub adjoint_iterations: usize,
    /// `‖Φ(F(P)) − P‖_max` at the converged state (SCF stationarity of the DC
    /// map, which the formula assumes).
    pub fixed_point_residual: f64,
}

/// The solved adjoint of one DC run: everything the exact gradient and the
/// exact stress share. Restricted runs carry ONE channel (degeneracy 2);
/// unrestricted runs carry two (α, β; degeneracy 1 each), each with its own
/// Fermi level, exactly as the DC SCF fills them.
struct DcAdjointSolution {
    generated: crate::integrals::GeneratedScfState,
    /// Per-channel converged densities (`[P]` or `[P_α, P_β]`).
    densities: Vec<Matrix>,
    /// Per-channel adjoint vectors.
    y: Vec<Matrix>,
    w_eff: Matrix,
    weight_coefficients: Vec<Vec<f64>>,
    weight_gradients: Vec<Vec<super::partition::WeightGradient>>,
    non_variational_residual: f64,
    adjoint_residual: f64,
    adjoint_iterations: usize,
    fixed_point_residual: f64,
}

impl DcAdjointSolution {
    fn is_unrestricted(&self) -> bool {
        self.densities.len() == 2
    }
}

/// Packs per-channel symmetric matrices into one block-diagonal matrix so the
/// Frobenius inner product of the pack is the sum over channels (the GMRES
/// inner product of the coupled per-spin adjoint system).
fn pack_channels(channels: &[Matrix]) -> Matrix {
    let n = channels[0].nrows();
    let mut packed = Matrix::zeros(n * channels.len(), n * channels.len());
    for (c, m) in channels.iter().enumerate() {
        for i in 0..n {
            for j in 0..n {
                packed[(c * n + i, c * n + j)] = m[(i, j)];
            }
        }
    }
    packed
}

fn unpack_channels(packed: &Matrix, count: usize) -> Vec<Matrix> {
    let n = packed.nrows() / count;
    (0..count)
        .map(|c| {
            let mut m = Matrix::zeros(n, n);
            for i in 0..n {
                for j in 0..n {
                    m[(i, j)] = packed[(c * n + i, c * n + j)];
                }
            }
            m
        })
        .collect()
}

/// The SCF response kernel on every channel: `K v` (restricted) or the
/// unrestricted UCPHF kernel `(K v)_σ = Σ_τ K_στ v_τ`.
fn apply_channel_kernel(
    electronic: &crate::calculator::ElectronicState,
    potential: &mut crate::integrals::GeneratedSccPotential,
    options: &crate::integrals::GeneratedScfOptions,
    densities: &[Matrix],
    v: &[Matrix],
) -> Result<Vec<Matrix>> {
    if densities.len() == 1 {
        Ok(vec![crate::hessian::cpscf::cpscf_analytic_kernel_apply(
            electronic, potential, options, &v[0],
        )?])
    } else {
        let (ka, kb) = crate::hessian::cpscf_uhf::ucphf_analytic_kernel_apply(
            electronic, potential, options, &densities[0], &densities[1], &v[0], &v[1],
        )?;
        Ok(vec![ka, kb])
    }
}

fn solve_dc_adjoint(molecule: &Molecule, dc: &DcCalculation) -> Result<DcAdjointSolution> {
    let options = &dc.scf_options;
    let kt = options.scf.electronic_kt.unwrap_or(0.0);
    let mut generated = dc.state.clone();
    let missing = |what: &str| GxtbError::InvalidInput(format!("DC adjoint: the state has no {what}"));
    let electronic = &generated.electronic_state;
    // (density, fock, max occupation) per channel.
    let channels: Vec<(Matrix, Matrix, f64)> = if electronic.alpha_density.is_some() {
        vec![
            (
                electronic.alpha_density.clone().ok_or_else(|| missing("α density"))?,
                electronic.alpha_fock.clone().ok_or_else(|| missing("α Fock"))?,
                1.0,
            ),
            (
                electronic.beta_density.clone().ok_or_else(|| missing("β density"))?,
                electronic.beta_fock.clone().ok_or_else(|| missing("β Fock"))?,
                1.0,
            ),
        ]
    } else {
        vec![(
            electronic.density.clone().ok_or_else(|| missing("density"))?,
            electronic.fock.clone().ok_or_else(|| missing("Fock"))?,
            2.0,
        )]
    };
    let overlap = generated.overlap.clone();
    let ao_atom = super::driver::ao_atom_map(&generated)?;
    let solver = super::scf::DcSolver::new(&dc.partition, &ao_atom, kt)?;
    let mut steps = Vec::with_capacity(channels.len());
    let mut fixed_point_residual = 0.0f64;
    for (density, fock, occupation) in &channels {
        let electrons = density.trace_product(&overlap)?;
        let (step, derivative) = solver.step_with_derivative(fock, &overlap, electrons, *occupation)?;
        fixed_point_residual = fixed_point_residual.max(step.density.sub(density)?.max_abs());
        steps.push((step, derivative));
    }
    let adjoints = channels
        .iter()
        .zip(&steps)
        .map(|((_, _, occupation), (step, derivative))| {
            DcSpectralAdjoint::new(
                solver.blocks(),
                derivative.solutions(),
                &overlap,
                step.fermi_level,
                kt,
                *occupation,
            )
        })
        .collect::<Result<Vec<_>>>()?;
    let densities: Vec<Matrix> = channels.iter().map(|(p, _, _)| p.clone()).collect();
    let focks: Vec<Matrix> = channels.iter().map(|(_, f, _)| f.clone()).collect();
    let count = channels.len();

    // h_σ = Φ_σ,Fᵀ F_σ − T S_σ,F*.
    let h: Vec<Matrix> = adjoints
        .iter()
        .zip(&focks)
        .map(|(adjoint, fock)| adjoint.gradients(Some(fock), 1.0).map(|(g, _)| g))
        .collect::<Result<_>>()?;
    let non_variational_residual = h.iter().map(Matrix::max_abs).fold(0.0, f64::max);

    // (1 − Φ_Fᵀ K) y = h by restarted GMRES on (packed) symmetric matrices.
    let (y, adjoint_residual, adjoint_iterations) = {
        let electronic = generated.electronic_state.clone();
        let potential = &mut generated.scc_potential;
        let mut operator = |packed: &Matrix| -> Result<Matrix> {
            let v = unpack_channels(packed, count);
            let kv = apply_channel_kernel(&electronic, potential, options, &densities, &v)?;
            let out = v
                .iter()
                .zip(&kv)
                .zip(&adjoints)
                .map(|((vi, kvi), adjoint)| {
                    let (phi_t, _) = adjoint.gradients(Some(kvi), 0.0)?;
                    vi.sub(&phi_t)
                })
                .collect::<Result<Vec<_>>>()?;
            Ok(pack_channels(&out))
        };
        let (packed, residual, iterations) =
            gmres_symmetric(&mut operator, &pack_channels(&h), 1.0e-10, 200)?;
        (unpack_channels(&packed, count), residual, iterations)
    };

    // W_eff = −Σ_σ ∂/∂S [⟨F_σ + (K y)_σ, P_σ⟩ − T S_σ].
    let ky = apply_channel_kernel(
        &generated.electronic_state,
        &mut generated.scc_potential,
        options,
        &densities,
        &y,
    )?;
    let subsystem_atoms: Vec<Vec<usize>> =
        dc.partition.subsystems.iter().map(|s| s.atoms.clone()).collect();
    let nao = overlap.nrows();
    let mut w_eff = Matrix::zeros(nao, nao);
    let mut weight_coefficients: Vec<Vec<f64>> =
        subsystem_atoms.iter().map(|atoms| vec![0.0; atoms.len()]).collect();
    for ((adjoint, fock), kyi) in adjoints.iter().zip(&focks).zip(&ky) {
        let mut shifted = fock.clone();
        shifted.add_assign(kyi)?;
        let (_, gs, lambda) = adjoint.gradients_with_multiplier(Some(&shifted), 1.0)?;
        w_eff.add_scaled_assign(&gs, -1.0)?;
        let coefficients =
            adjoint.weight_coefficients(&shifted, 1.0, lambda, &ao_atom, &subsystem_atoms)?;
        for (total, part) in weight_coefficients.iter_mut().zip(coefficients) {
            for (t, p) in total.iter_mut().zip(part) {
                *t += p;
            }
        }
    }
    let weight_gradients =
        super::partition::weight_gradients(molecule, &dc.partition_options, &dc.partition);
    Ok(DcAdjointSolution {
        weight_coefficients,
        weight_gradients,
        generated,
        densities,
        y,
        w_eff,
        non_variational_residual,
        adjoint_residual,
        adjoint_iterations,
        fixed_point_residual,
    })
}

/// The exact analytic gradient of a DC run (restricted or unrestricted, finite
/// temperature, hard or smooth partition).
///
/// # Errors
/// A zero electronic temperature, or a failed adjoint solve.
pub fn exact_dc_gradient(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    dc: &DcCalculation,
) -> Result<ExactDcGradient> {
    let solution = solve_dc_adjoint(molecule, dc)?;
    let options = &dc.scf_options;
    let generated = &solution.generated;
    let assembly_gradient = calculator.calculate(molecule, &generated.electronic_state)?.gradient;
    let mut state = generated.electronic_state.clone();
    state.energy_weighted_density_override = Some(solution.w_eff.clone());
    let pulay_exact = calculator.calculate(molecule, &state)?.gradient;

    // Σ_σ ⟨y_σ, F_σ^R⟩.
    let contractions: Vec<f64> = if solution.is_unrestricted() {
        (0..3 * molecule.atoms().len())
            .map(|coordinate| {
                let (fa, fb) = crate::hessian::fock_geometry::analytic_spin_fock_geometry_derivatives(
                    calculator,
                    molecule,
                    options,
                    generated,
                    &solution.densities[0],
                    &solution.densities[1],
                    coordinate,
                )?;
                Ok(fa.trace_product(&solution.y[0])? + fb.trace_product(&solution.y[1])?)
            })
            .collect::<Result<_>>()?
    } else if molecule.cell().is_none() {
        crate::hessian::fock_geometry::analytic_fock_geometry_contractions(
            calculator, molecule, options, generated, &solution.densities[0], &solution.y[0],
        )?
    } else {
        crate::hessian::fock_geometry::analytic_fock_geometry_derivatives_all(
            calculator, molecule, options, generated, &solution.densities[0],
        )?
        .iter()
        .map(|fr| fr.trace_product(&solution.y[0]))
        .collect::<Result<Vec<f64>>>()?
    };
    let mut gradient: Vec<[f64; 3]> = pulay_exact
        .iter()
        .enumerate()
        .map(|(atom, g)| std::array::from_fn(|axis| g[axis] + contractions[3 * atom + axis]))
        .collect();
    for (coefficients, gradients) in solution.weight_coefficients.iter().zip(&solution.weight_gradients) {
        for (c, g) in coefficients.iter().zip(gradients) {
            for &(atom, d) in &g.atoms {
                for axis in 0..3 {
                    gradient[atom][axis] += c * d[axis];
                }
            }
        }
    }
    Ok(ExactDcGradient {
        gradient,
        assembly_gradient,
        non_variational_residual: solution.non_variational_residual,
        adjoint_residual: solution.adjoint_residual,
        adjoint_iterations: solution.adjoint_iterations,
        fixed_point_residual: solution.fixed_point_residual,
    })
}

/// The exact analytic stress of a periodic DC run.
#[derive(Clone, Debug)]
pub struct ExactDcStress {
    /// `σ_αβ = (1/V) dA/dε_αβ` (Eh/bohr³), including the density response.
    pub stress: [[f64; 3]; 3],
    /// The production stress at the DC density (the pre-0.6.0 DC stress).
    pub assembly_stress: [[f64; 3]; 3],
    /// See [`ExactDcGradient`].
    pub non_variational_residual: f64,
    /// See [`ExactDcGradient`].
    pub adjoint_residual: f64,
}

/// The exact analytic stress of a periodic DC run at Γ (restricted, finite
/// temperature, hard partition): the production strain virials with the
/// adjoint `W_eff` in the Pulay leg, plus `⟨y, F^(ε)⟩ / V`.
///
/// # Errors
/// As [`exact_dc_gradient`], plus a molecule without a cell.
pub fn exact_dc_stress(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    dc: &DcCalculation,
) -> Result<ExactDcStress> {
    let cell = molecule
        .cell()
        .ok_or_else(|| GxtbError::InvalidInput("the DC stress needs a periodic cell".into()))?;
    let volume = cell.volume();
    let solution = solve_dc_adjoint(molecule, dc)?;
    let options = &dc.scf_options;
    let assembly_stress = crate::calculator::periodic_stress::periodic_analytic_stress_from_state(
        calculator,
        molecule,
        options,
        &solution.generated,
    )?;
    let mut generated = solution.generated.clone();
    generated.electronic_state.energy_weighted_density_override = Some(solution.w_eff.clone());
    let mut stress = crate::calculator::periodic_stress::periodic_analytic_stress_from_state(
        calculator, molecule, options, &generated,
    )?;
    if solution.is_unrestricted() {
        // v0.6.0 (plan A2): the per-spin frozen-density strain Focks at the
        // DC spin densities, in the CONV-VOIGT engineering basis. A normal
        // component is `∂/∂ε_aa`; an engineering shear `∂/∂γ_ab` is the
        // symmetric part `½(∂/∂ε_ab + ∂/∂ε_ba)`, so it fills both `[a][b]`
        // and `[b][a]` — the symmetric stress the free-energy difference
        // along a symmetric strain measures.
        let mut spin_state = solution.generated.clone();
        spin_state.electronic_state.alpha_density = Some(solution.densities[0].clone());
        spin_state.electronic_state.beta_density = Some(solution.densities[1].clone());
        let mut total = solution.densities[0].clone();
        total.add_assign(&solution.densities[1])?;
        spin_state.electronic_state.density = Some(total);
        let fock = crate::response::strain_response_uhf::unrestricted_strain_fock_derivatives(
            calculator, molecule, options, &spin_state,
        )?;
        for (voigt, &(a, b)) in crate::response::strain_frame::VOIGT_PAIRS.iter().enumerate() {
            let contraction = fock.alpha[voigt].trace_product(&solution.y[0])?
                + fock.beta[voigt].trace_product(&solution.y[1])?;
            stress[a][b] += contraction / volume;
            if a != b {
                stress[b][a] += contraction / volume;
            }
        }
    } else {
        let strain_fock = crate::response::strain_response::strain_fock_derivatives_for_state(
            calculator,
            molecule,
            options,
            &solution.generated,
            &solution.densities[0],
        )?;
        for (alpha, row) in stress.iter_mut().enumerate() {
            for (beta, value) in row.iter_mut().enumerate() {
                *value +=
                    strain_fock.tensor_component(alpha, beta)?.trace_product(&solution.y[0])? / volume;
            }
        }
    }
    for (coefficients, gradients) in solution.weight_coefficients.iter().zip(&solution.weight_gradients) {
        for (c, g) in coefficients.iter().zip(gradients) {
            for (alpha, row) in stress.iter_mut().enumerate() {
                for (beta, value) in row.iter_mut().enumerate() {
                    *value += c * g.strain[alpha][beta] / volume;
                }
            }
        }
    }
    Ok(ExactDcStress {
        stress,
        assembly_stress,
        non_variational_residual: solution.non_variational_residual,
        adjoint_residual: solution.adjoint_residual,
    })
}

/// Restarted GMRES for `A y = b` on symmetric matrices (Frobenius inner
/// product). Returns `(y, relative residual, operator applications)`.
pub(crate) fn gmres_symmetric(
    apply: &mut dyn FnMut(&Matrix) -> Result<Matrix>,
    b: &Matrix,
    tolerance: f64,
    max_iterations: usize,
) -> Result<(Matrix, f64, usize)> {
    let n = b.nrows();
    let norm_b = b.frobenius_norm();
    if norm_b == 0.0 {
        return Ok((Matrix::zeros(n, n), 0.0, 0));
    }
    let restart = 40usize;
    let mut x = Matrix::zeros(n, n);
    let mut applications = 0usize;
    loop {
        let r = b.sub(&apply(&x)?)?;
        applications += 1;
        let beta = r.frobenius_norm();
        if beta / norm_b <= tolerance || applications >= max_iterations {
            return Ok((x, beta / norm_b, applications));
        }
        let mut basis = vec![r.scaled(1.0 / beta)];
        let mut hessenberg = vec![vec![0.0f64; restart]; restart + 1];
        let mut g = vec![0.0f64; restart + 1];
        g[0] = beta;
        let (mut cs, mut sn) = (vec![0.0f64; restart], vec![0.0f64; restart]);
        let mut k_used = 0;
        for k in 0..restart {
            let mut w = apply(&basis[k])?;
            applications += 1;
            for (i, v) in basis.iter().enumerate() {
                let hik = w.trace_product(v)?;
                hessenberg[i][k] = hik;
                w.add_scaled_assign(v, -hik)?;
            }
            let hnext = w.frobenius_norm();
            hessenberg[k + 1][k] = hnext;
            for i in 0..k {
                let temp = cs[i] * hessenberg[i][k] + sn[i] * hessenberg[i + 1][k];
                hessenberg[i + 1][k] = -sn[i] * hessenberg[i][k] + cs[i] * hessenberg[i + 1][k];
                hessenberg[i][k] = temp;
            }
            let denom = (hessenberg[k][k].powi(2) + hessenberg[k + 1][k].powi(2)).sqrt();
            cs[k] = hessenberg[k][k] / denom;
            sn[k] = hessenberg[k + 1][k] / denom;
            hessenberg[k][k] = denom;
            hessenberg[k + 1][k] = 0.0;
            g[k + 1] = -sn[k] * g[k];
            g[k] *= cs[k];
            k_used = k + 1;
            if hnext > 0.0 {
                basis.push(w.scaled(1.0 / hnext));
            }
            if g[k + 1].abs() / norm_b <= tolerance || hnext == 0.0 || applications >= max_iterations {
                break;
            }
        }
        let mut coefficients = vec![0.0f64; k_used];
        for i in (0..k_used).rev() {
            let mut s = g[i];
            for j in i + 1..k_used {
                s -= hessenberg[i][j] * coefficients[j];
            }
            coefficients[i] = s / hessenberg[i][i];
        }
        for (i, c) in coefficients.iter().enumerate() {
            x.add_scaled_assign(&basis[i], *c)?;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dc::partition::{PartitionKind, PartitionOptions, partition};
    use crate::molecule::Atom;
    use crate::{GeneratedScfOptions, ParameterStore};

    fn water_chain(n: usize, spacing: f64) -> Molecule {
        let mut atoms = Vec::new();
        for index in 0..n {
            let shift = index as f64 * spacing;
            atoms.push(Atom { atomic_number: 8, position: [shift, 0.0, -0.143225] });
            atoms.push(Atom { atomic_number: 1, position: [shift + 0.1, 1.489554, 1.136548] });
            atoms.push(Atom { atomic_number: 1, position: [shift, -1.489554, 1.036548] });
        }
        Molecule::new(atoms, 0).expect("chain")
    }

    fn pseudo_random(n: usize, seed: u64) -> Matrix {
        let mut state = seed;
        let mut m = Matrix::zeros(n, n);
        for i in 0..n {
            for j in 0..=i {
                state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let v = ((state >> 11) as f64 / (1u64 << 53) as f64) - 0.5;
                m[(i, j)] = v;
                m[(j, i)] = v;
            }
        }
        m
    }

    /// The transposed density derivative is the adjoint of the forward one
    /// (`DcSolver::apply_derivative`, theory §29.11), and the overlap
    /// partial matches a central difference of the DC step in `S`.
    #[test]
    fn the_spectral_adjoint_is_the_transpose_of_the_dc_map_derivative() {
        let calc = GxtbCalculator::new(ParameterStore::from_path("data/parameters").unwrap());
        let molecule = water_chain(3, 5.7);
        let options = PartitionOptions {
            central_radius: 3.0 * crate::dc::ANGSTROM_TO_BOHR,
            buffer_radius: 3.0 * crate::dc::ANGSTROM_TO_BOHR,
            kind: PartitionKind::Hard,
        };
        let kt = 3.0e-3;
        let mut scf = GeneratedScfOptions::default();
        scf.scf.electronic_kt = Some(kt);
        let dc = crate::dc::run_dc(&calc, &molecule, scf, &options, kt).unwrap();
        assert!(partition(&molecule, &options).unwrap().subsystems.len() > 1);
        let fock = dc.state.electronic_state.fock.clone().unwrap();
        let overlap = dc.state.overlap.clone();
        let electrons = dc.state.electronic_state.density.as_ref().unwrap().trace_product(&overlap).unwrap();
        let ao_atom = crate::dc::driver::ao_atom_map(&dc.state).unwrap();
        let solver = crate::dc::DcSolver::new(&dc.partition, &ao_atom, kt).unwrap();
        let (step, derivative) = solver.step_with_derivative(&fock, &overlap, electrons, 2.0).unwrap();
        let adjoint = DcSpectralAdjoint::new(solver.blocks(), derivative.solutions(), &overlap, step.fermi_level, kt, 2.0).unwrap();
        let n = fock.nrows();
        let x = pseudo_random(n, 7);
        let v = pseudo_random(n, 11);
        let forward = solver.apply_derivative(&derivative, &v).unwrap().trace_product(&x).unwrap();
        let (phi_t, _) = adjoint.gradients(Some(&x), 0.0).unwrap();
        let backward = phi_t.trace_product(&v).unwrap();
        eprintln!("<X, Phi_F V> = {forward:.15e}, <Phi_F^T X, V> = {backward:.15e}");
        assert!((forward - backward).abs() <= 1e-9 * forward.abs().max(1.0));

        // Overlap and entropy partials against central differences of the step.
        let functional = |f: &Matrix, s: &Matrix| -> f64 {
            let (st, _) = solver.step_with_derivative(f, s, electrons, 2.0).unwrap();
            st.density.trace_product(&x).unwrap() + st.entropy_term
        };
        let (gf, gs) = adjoint.gradients(Some(&x), 1.0).unwrap();
        let h = 1e-5;
        let mut sp = overlap.clone();
        sp.add_scaled_assign(&v, h).unwrap();
        let mut sm = overlap.clone();
        sm.add_scaled_assign(&v, -h).unwrap();
        let ds = (functional(&fock, &sp) - functional(&fock, &sm)) / (2.0 * h);
        let mut fp = fock.clone();
        fp.add_scaled_assign(&v, h).unwrap();
        let mut fm = fock.clone();
        fm.add_scaled_assign(&v, -h).unwrap();
        let df = (functional(&fp, &overlap) - functional(&fm, &overlap)) / (2.0 * h);
        let as_ = gs.trace_product(&v).unwrap();
        let af = gf.trace_product(&v).unwrap();
        eprintln!("dS: analytic {as_:.12e} fd {ds:.12e}; dF: analytic {af:.12e} fd {df:.12e}");
        assert!((as_ - ds).abs() <= 1e-6 * ds.abs().max(1e-3));
        assert!((af - df).abs() <= 1e-6 * df.abs().max(1e-3));
    }
}
