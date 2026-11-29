// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! The MRSF-TDA analytic nuclear gradient (theory §31.9, the MRSF gradient).
//!
//! `E_K = E_ROKS + ω_K` with `ω_K = vᵀ A_k v` at the normalized channel
//! eigenvector (Hellmann–Feynman in `v`). `ω` is written through the
//! operator's energy expansion:
//!
//! ```text
//!   ω = Σ_σ tr(F̃^σ M_σ) + Σ_t w_t ⟨C L_t Cᵀ, K_SF[C R_t Cᵀ]⟩ ,
//! ```
//!
//! a function of the orbitals `C`, of the ROKS densities `P^σ = C f^σ Cᵀ`
//! (through `F^σ` and through the reference charges `q` of `K_SF`), and of
//! the geometry at fixed `(C, P)`. With `C(R) = C(1 − ½S̃^{(R)})e^{K(R)}` and
//! the ROKS stationarity `g(C) = 0` over the non-redundant rotations, the
//! Lagrangian `ℒ = ω + z·g` is stationary in `K` when
//!
//! ```text
//!   H z = −∂ω/∂t ,         (∂ω/∂t)_pq = G_pq − G_qp            (31.9 Z-vector)
//! ```
//!
//! with `H` the exact ROKS orbital Hessian and `G` the orbital gradient
//! matrix of `ω` (`δω = Σ_pq Δ_pq G_pq` for `δC = CΔ`):
//!
//! ```text
//!   G = Σ_σ 2F̃^σ M_σ
//!     + Σ_t w_t (K̃_R L_tᵀ + K̃_Rᵀ L_t + K̃_L R_tᵀ + K̃_Lᵀ R_t),   K̃_X = CᵀK_SF[CXCᵀ]C
//!     + Σ_τ 2 (Cᵀ V^τ C) f^τ,     V^τ = 𝒦^τ[C M_α Cᵀ, C M_β Cᵀ] + g_SF
//! ```
//!
//! (`𝒦` the exact UCPHF kernel at the ROKS point, `g_SF = Σ_t w_t
//! ∂⟨L_t, K_SF[R_t]⟩/∂P_ref`, the same for both spins). `z·g = Σ_σ tr(Ẑ^σ F̃^σ)`
//! with `Ẑ^σ_pq = Ẑ^σ_qp = z_pq (f^σ_q − f^σ_p)` adds `2F̃^σẐ^σ` and
//! `2(Cᵀ𝒦^τ[CẐCᵀ]C)f^τ` to `G`. Then
//!
//! ```text
//!   dE_K/dR = dE_ROKS/dR
//!           + Σ_σ ⟨C(M_σ + Ẑ^σ)Cᵀ, F^{σ(R)}⟩          (explicit Fock, fixed P)
//!           + Σ_t w_t ⟨L_t, K_SF^{(R)}[R_t]⟩            (explicit kernel, fixed P, T)
//!           − ⟨W, S^{(R)}⟩,   W = ½ C·½(G_ℒ + G_ℒᵀ)·Cᵀ   (orthonormalization)
//! ```
//!
//! The explicit kernel derivative is read off the non-collinear exchange
//! itself: `K_x[T] = −⅛(stage[T] + stage^⋆[T] + stage[Tᵀ]ᵀ + stage^⋆[Tᵀ]ᵀ)`
//! (theory 15.15 on the transverse blocks, both parities at once) is linear in
//! the kernel tuple `(γ, κ, λ, ri)` and a homogeneous quadratic in `S`, so its
//! geometric derivative at fixed `(T, P)` expands EXACTLY into production stage
//! evaluations on the first-order Taylor tables of a Jet frame (the metric and
//! the tuple of the Mulliken charges `q(P, S(t))`), plus the transverse `W`
//! term on the moving metric (`kernel::kernel_leg_derivative`).

use super::kernel::{SfKernel, SfKernelMode};
use super::tda::{MrsfChannel, MrsfOperator, MrsfRequest, frobenius, mrsf_scope};
use crate::error::{GxtbError, Result};
use crate::matrix::Matrix;

/// Which MRSF state to differentiate.
#[derive(Clone, Debug)]
pub struct MrsfGradientRequest {
    pub channel: MrsfChannel,
    /// Root index within the channel (0 = lowest).
    pub root: usize,
    /// Kernel, coupling and tolerances (the `n_states` of the Davidson is
    /// raised to `root + 2` when smaller, to measure the gap).
    pub base: MrsfRequest,
    /// The Z-vector residual (max-abs, relative to the right-hand side).
    pub z_tolerance: f64,
}

impl Default for MrsfGradientRequest {
    fn default() -> Self {
        let base = MrsfRequest {
            tolerance: 1.0e-9,
            reference_tolerance: 1.0e-10,
            ..MrsfRequest::default()
        };
        Self {
            channel: MrsfChannel::Singlet,
            root: 0,
            base,
            z_tolerance: 1.0e-10,
        }
    }
}

/// One MRSF state's energy and analytic gradient (theory §31.9).
#[derive(Clone, Debug)]
pub struct MrsfGradient {
    pub channel: MrsfChannel,
    pub root: usize,
    /// `ω` relative to the ROKS triplet (Eh).
    pub omega: f64,
    /// `E_ROKS + ω` (total, Eh).
    pub energy_total: f64,
    /// `dE_K/dR` (Eh/bohr), per atom.
    pub gradient: Vec<[f64; 3]>,
    /// `dE_ROKS/dR`.
    pub reference_gradient: Vec<[f64; 3]>,
    /// The three `dω/dR` pieces, flattened `3N`: explicit Fock, explicit
    /// kernel, orthonormalization.
    pub fock: Vec<f64>,
    pub kernel: Vec<f64>,
    pub pulay: Vec<f64>,
    pub z_iterations: usize,
    /// `max |Hz + ∂ω/∂t|` at the solution.
    pub z_residual: f64,
    /// `|expansion − ω|` (the expansion is checked before it is used).
    pub expansion_residual: f64,
    /// The distance to the nearest other root of the channel (Eh).
    pub gap: f64,
}

/// `E_ROKS + ω` of one MRSF state, without the gradient (the Richardson
/// reference of the gates and the energy of the MECI tooling).
///
/// # Errors
/// As [`mrsf_gradient`]'s energy part.
pub fn mrsf_state_energy(
    calculator: &crate::calculator::GxtbCalculator,
    molecule: &crate::molecule::Molecule,
    options: &crate::integrals::GeneratedScfOptions,
    channel: MrsfChannel,
    root: usize,
    base: &MrsfRequest,
) -> Result<(f64, f64)> {
    // A singlet input runs on the triplet of the same electron count (§31.1).
    let reference_molecule = mrsf_scope(molecule, options)?;
    let molecule = &reference_molecule;
    let (generated, reference) = crate::integrals::restricted_open_shell_reference(
        calculator,
        molecule,
        options,
        base.reference_tolerance,
        crate::integrals::RoksDriver::Both,
    )?;
    require_converged(&reference)?;
    let (roks, _) =
        crate::integrals::roks::roks_gradient_at_reference(calculator, &generated, &reference)?;
    let kernel = SfKernel::new(
        &generated.scc_potential,
        &reference.alpha_density,
        &reference.beta_density,
        base.kernel,
    )?;
    let c = reference.coefficients.clone();
    let (fa, fb) = mo_focks(&reference)?;
    let op = MrsfOperator::new(&kernel, c, reference.n_closed, fa, fb, base.coupling, true)?;
    let n_states = (root + 1).max(base.n_states).min(op.dimension(channel));
    let solved = op.lowest(channel, n_states, base.tolerance)?;
    let omega = *solved.eigenvalues.get(root).ok_or_else(|| {
        GxtbError::InvalidInput(format!("MRSF: root {root} is beyond the channel dimension"))
    })?;
    if !solved.converged {
        return Err(GxtbError::InvalidInput(format!(
            "MRSF: the Davidson solve did not converge (max residual {:.3e})",
            solved.max_residual
        )));
    }
    Ok((roks.energy_total + omega, omega))
}

fn require_converged(reference: &crate::integrals::RoksReference) -> Result<()> {
    if reference.converged {
        Ok(())
    } else {
        Err(GxtbError::InvalidInput(format!(
            "MRSF: the ROKS reference did not converge (max |g| {:.3e} after {} cycles)",
            reference.gradient_max, reference.cycles
        )))
    }
}

fn mo_focks(reference: &crate::integrals::RoksReference) -> Result<(Matrix, Matrix)> {
    let c = &reference.coefficients;
    let ct = c.transpose();
    Ok((
        ct.mul(&reference.alpha_fock)?.mul(c)?,
        ct.mul(&reference.beta_fock)?.mul(c)?,
    ))
}

/// `X f` with `f` a diagonal: `(X f)_pq = X_pq f_q`.
fn times_diagonal(x: &Matrix, f: &[f64]) -> Matrix {
    let mut out = x.clone();
    for p in 0..x.nrows() {
        for q in 0..x.ncols() {
            out[(p, q)] *= f[q];
        }
    }
    out
}

/// The MRSF-TDA state energy and its analytic nuclear gradient (theory
/// §31.9, the MRSF gradient). Molecules, the integer ROKS triplet, the gas-phase
/// functional without NN shifts; both kernels and both couplings.
///
/// # Errors
/// The shared MRSF scope refusals (cell, divide and conquer, `kT > 0`, not
/// a triplet); a solvent or NN shifts (refused by name); a
/// state without derivative buffers; a ROKS reference, Davidson solve or
/// Z-vector that does not converge; an expansion that does not reproduce
/// `ω`; anything the kernels return.
pub fn mrsf_gradient(
    calculator: &crate::calculator::GxtbCalculator,
    molecule: &crate::molecule::Molecule,
    options: &crate::integrals::GeneratedScfOptions,
    request: &MrsfGradientRequest,
) -> Result<MrsfGradient> {
    Ok(mrsf_gradient_with_state(calculator, molecule, options, request)?.0)
}

/// The stationary objects of one MRSF state that the Hessian (the ROKS/MRSF Hessians) builds on:
/// the generated state (with the exact-kernel template), the refilled state
/// at the ROKS densities, the reference and its gradient, the channel
/// eigenvector, its energy expansion and the Z-vector `Ẑ^σ` (orbital basis).
pub(crate) struct MrsfStationary {
    pub(crate) generated: crate::integrals::GeneratedScfState,
    pub(crate) refilled: crate::integrals::GeneratedScfState,
    pub(crate) reference: crate::integrals::RoksReference,
    pub(crate) roks: crate::integrals::RoksGradient,
    pub(crate) vector: Vec<f64>,
    pub(crate) expansion: super::tda::MrsfExpansion,
    pub(crate) z_mo: [Matrix; 2],
}

/// [`mrsf_gradient`] with the stationary objects the Hessian reuses.
///
/// # Errors
/// As [`mrsf_gradient`].
pub(crate) fn mrsf_gradient_with_state(
    calculator: &crate::calculator::GxtbCalculator,
    molecule: &crate::molecule::Molecule,
    options: &crate::integrals::GeneratedScfOptions,
    request: &MrsfGradientRequest,
) -> Result<(MrsfGradient, MrsfStationary)> {
    // A singlet input runs on the triplet of the same electron count (§31.1).
    let reference_molecule = mrsf_scope(molecule, options)?;
    let molecule = &reference_molecule;
    if options.solvation.is_some() {
        return Err(GxtbError::NotImplemented {
            feature: "the MRSF gradient in a solvent".to_string(),
            stage: "the MRSF gradient (theory §31.9: the gas-phase functional)".to_string(),
        });
    }
    if options.nn_shifts.is_some() {
        return Err(GxtbError::NotImplemented {
            feature: "the MRSF gradient with NN parameter shifts".to_string(),
            stage: "the MRSF gradient (theory §31.9: the unshifted functional)".to_string(),
        });
    }
    if !options.include_derivative_buffers {
        return Err(GxtbError::InvalidInput(
            "the MRSF gradient needs include_derivative_buffers = true".to_string(),
        ));
    }
    let channel = request.channel;
    let root = request.root;
    let (mut generated, reference) = crate::integrals::restricted_open_shell_reference(
        calculator,
        molecule,
        options,
        request.base.reference_tolerance,
        crate::integrals::RoksDriver::Both,
    )?;
    require_converged(&reference)?;
    let (roks, refilled) =
        crate::integrals::roks::roks_gradient_at_reference(calculator, &generated, &reference)?;
    let c = reference.coefficients.clone();
    let ct = c.transpose();
    let n = c.ncols();
    let (mo_alpha, mo_beta) = mo_focks(&reference)?;
    let to_ao = |m: &Matrix| -> Result<Matrix> { c.mul(m)?.mul(&ct) };
    let to_mo = |m: &Matrix| -> Result<Matrix> { ct.mul(m)?.mul(&c) };

    // ---- the state, its expansion, and everything read off K_SF ----------
    let (omega, gap, vector, expansion, images, g_sf, expansion_residual) = {
        let kernel = SfKernel::new(
            &generated.scc_potential,
            &reference.alpha_density,
            &reference.beta_density,
            request.base.kernel,
        )?;
        let op = MrsfOperator::new(
            &kernel,
            c.clone(),
            reference.n_closed,
            mo_alpha.clone(),
            mo_beta.clone(),
            request.base.coupling,
            true,
        )?;
        let dimension = op.dimension(channel);
        if root >= dimension {
            return Err(GxtbError::InvalidInput(format!(
                "MRSF gradient: root {root} is beyond the channel dimension {dimension}"
            )));
        }
        let n_states = (root + 2).max(request.base.n_states).min(dimension);
        let solved = op.lowest(channel, n_states, request.base.tolerance)?;
        if !solved.converged {
            return Err(GxtbError::InvalidInput(format!(
                "MRSF gradient: the Davidson solve did not converge (max residual {:.3e})",
                solved.max_residual
            )));
        }
        let omega = solved.eigenvalues[root];
        let gap = solved
            .eigenvalues
            .iter()
            .enumerate()
            .filter(|(k, _)| *k != root)
            .fold(f64::INFINITY, |m, (_, value)| m.min((value - omega).abs()));
        let vector = solved.eigenvectors[root].clone();
        let expansion = op.energy_expansion(channel, &vector)?;
        let value = expansion.value(&c, [&mo_alpha, &mo_beta], &kernel)?;
        let expansion_residual = (value - omega).abs();
        if expansion_residual > 1.0e-8 * omega.abs().max(1.0) {
            return Err(GxtbError::InvalidInput(format!(
                "MRSF gradient: the energy expansion gives {value:.12} for omega {omega:.12}; \
                 the object being differentiated is not the state's energy"
            )));
        }
        let mut images = Vec::with_capacity(expansion.terms.len());
        let mut g_sf = Matrix::zeros(n, n);
        for term in &expansion.terms {
            let left = to_ao(&term.left)?;
            let right = to_ao(&term.right)?;
            let k_left = to_mo(&kernel.apply(&left)?)?;
            let k_right = to_mo(&kernel.apply(&right)?)?;
            images.push((k_left, k_right));
            // g_SF: ¼(g(L + R) − g(L − R)).
            let mut plus = left.clone();
            plus.add_assign(&right)?;
            let mut minus = left;
            minus.add_scaled_assign(&right, -1.0)?;
            g_sf.add_scaled_assign(&kernel.reference_response(&plus)?, 0.25 * term.weight)?;
            if minus.max_abs() > 0.0 {
                g_sf.add_scaled_assign(&kernel.reference_response(&minus)?, -0.25 * term.weight)?;
            }
        }
        (
            omega,
            gap,
            vector,
            expansion,
            images,
            g_sf,
            expansion_residual,
        )
    };

    // ---- the orbital gradient of ω and the Z-vector ------------------------
    let occupations = [
        reference.alpha_occupations.clone(),
        reference.beta_occupations.clone(),
    ];
    let focks = [&mo_alpha, &mo_beta];
    let mut g_omega = Matrix::zeros(n, n);
    for s in 0..2 {
        g_omega.add_scaled_assign(&focks[s].mul(&expansion.fock[s])?, 2.0)?;
    }
    for (term, (k_left, k_right)) in expansion.terms.iter().zip(images.iter()) {
        let w = term.weight;
        g_omega.add_scaled_assign(&k_right.mul(&term.left.transpose())?, w)?;
        g_omega.add_scaled_assign(&k_right.transpose().mul(&term.left)?, w)?;
        g_omega.add_scaled_assign(&k_left.mul(&term.right.transpose())?, w)?;
        g_omega.add_scaled_assign(&k_left.transpose().mul(&term.right)?, w)?;
    }
    let d_omega = [to_ao(&expansion.fock[0])?, to_ao(&expansion.fock[1])?];
    let input = crate::integrals::roks::roks_scf_input(&generated, &reference)?;
    let (z_densities, z_mo, z_iterations, z_residual, g_lagrangian) = {
        let mut hessian = crate::integrals::roks::RoksOrbitalHessian::new(
            &mut generated.scc_potential,
            &input,
            &reference,
        )?;
        // The Z-vector rests on g(C) = 0: a reference that is not stationary
        // at the model's own orbitals would leave a first-order term out.
        let stationarity = hessian.gradient_max();
        if stationarity > 1.0e-6 {
            return Err(GxtbError::InvalidInput(format!(
                "MRSF gradient: the ROKS reference is not stationary (max |g| {stationarity:.3e}); \
                 tighten the reference tolerance"
            )));
        }
        let k_omega = hessian.kernel_images(&d_omega)?;
        for s in 0..2 {
            let mut v = k_omega[s].clone();
            v.add_assign(&g_sf)?;
            g_omega.add_scaled_assign(&times_diagonal(&to_mo(&v)?, &occupations[s]), 2.0)?;
        }
        let pairs = hessian.pairs().to_vec();
        let rhs: Vec<f64> = pairs
            .iter()
            .map(|&(p, q)| -(g_omega[(p, q)] - g_omega[(q, p)]))
            .collect();
        let (z, iterations, _) =
            super::hessian::roks_pcg(&mut hessian, &rhs, request.z_tolerance, "MRSF Z-vector")?;
        let hz = hessian.apply(&z)?;
        let residual = hz
            .iter()
            .zip(rhs.iter())
            .fold(0.0_f64, |m, (a, b)| m.max((a - b).abs()));
        let mut z_mo = [Matrix::zeros(n, n), Matrix::zeros(n, n)];
        for (&(p, q), &value) in pairs.iter().zip(z.iter()) {
            for s in 0..2 {
                let entry = value * (occupations[s][q] - occupations[s][p]);
                z_mo[s][(p, q)] = entry;
                z_mo[s][(q, p)] = entry;
            }
        }
        let z_ao = [to_ao(&z_mo[0])?, to_ao(&z_mo[1])?];
        let k_z = hessian.kernel_images(&z_ao)?;
        let mut g_lagrangian = g_omega.clone();
        for s in 0..2 {
            g_lagrangian.add_scaled_assign(&focks[s].mul(&z_mo[s])?, 2.0)?;
            g_lagrangian
                .add_scaled_assign(&times_diagonal(&to_mo(&k_z[s])?, &occupations[s]), 2.0)?;
        }
        (z_ao, z_mo, iterations, residual, g_lagrangian)
    };
    let mut half_sum = g_lagrangian.clone();
    half_sum.add_assign(&g_lagrangian.transpose())?;
    let w_ao = to_ao(&half_sum.scaled(0.25))?;

    // ---- geometry -------------------------------------------------------------
    let refilled_state = refilled;
    let refilled = &refilled_state;
    let overlap_derivatives = refilled
        .electronic_state
        .overlap_derivatives
        .as_ref()
        .ok_or_else(|| GxtbError::InvalidInput("MRSF gradient: overlap derivatives".to_string()))?;
    let nat = molecule.len();
    let ndof = 3 * nat;
    let relaxed: Vec<Matrix> = (0..2)
        .map(|s| -> Result<Matrix> {
            let mut m = d_omega[s].clone();
            m.add_assign(&z_densities[s])?;
            Ok(m)
        })
        .collect::<Result<Vec<Matrix>>>()?;
    use rayon::prelude::*;
    let per_coordinate: Vec<(f64, f64)> = (0..ndof)
        .into_par_iter()
        .map(|coordinate| -> Result<(f64, f64)> {
            let (f_alpha, f_beta) =
                crate::hessian::fock_geometry::analytic_spin_fock_geometry_derivatives(
                    calculator,
                    molecule,
                    options,
                    refilled,
                    &reference.alpha_density,
                    &reference.beta_density,
                    coordinate,
                )?;
            let fock = frobenius(&relaxed[0], &f_alpha) + frobenius(&relaxed[1], &f_beta);
            let pulay = -frobenius(&w_ao, &overlap_derivatives[coordinate]);
            Ok((fock, pulay))
        })
        .collect::<Result<Vec<(f64, f64)>>>()?;
    let (fock, pulay): (Vec<f64>, Vec<f64>) = per_coordinate.into_iter().unzip();

    // The explicit kernel derivative `Σ_t w_t ⟨L_t, K_SF^{(a)}[R_t]⟩` at fixed
    // (T, P): per coordinate, the stage tables of a first-order Jet frame at
    // the constant reference (the metric S(t), the kernel tuple with the
    // Mulliken charges q(P, S(t))) and the exact expansion of the stage in
    // them (`kernel::kernel_leg_derivative`). One route for both parities —
    // the non-collinear exchange itself, not a collinear or finite-field
    // stand-in.
    let mut total = reference.alpha_density.clone();
    total.add_assign(&reference.beta_density)?;
    let context = crate::response::strain_frozen::FrozenContext::gather_with_weighted(
        calculator,
        molecule,
        options,
        refilled,
        &total,
        w_ao.clone(),
    )?;
    let constant_total: crate::response::strain_frozen::JetMat<crate::jet::Jet<1, 1, 2>> = (0..n)
        .map(|i| {
            (0..n)
                .map(|j| crate::jet::Jet::<1, 1, 2>::constant(total[(i, j)]))
                .collect()
        })
        .collect();
    let term_densities: Vec<(f64, Matrix, Matrix)> = expansion
        .terms
        .iter()
        .map(|term| -> Result<(f64, Matrix, Matrix)> {
            Ok((term.weight, to_ao(&term.left)?, to_ao(&term.right)?))
        })
        .collect::<Result<Vec<_>>>()?;
    let mut kernel_part = vec![0.0; ndof];
    for (coordinate, slot) in kernel_part.iter_mut().enumerate() {
        let mut pattern = vec![[0.0; 3]; nat];
        pattern[coordinate / 3][coordinate % 3] = 1.0;
        let dirs = crate::jet::builder::JetDirections::new(
            vec![crate::jet::seed::Direction::Cartesian(pattern)],
            1,
        )?;
        let geometry = context.seed().seed_route_a::<1, 1, 2>(&dirs)?;
        let frame = context.spin_flip_frame(&geometry, &constant_total)?;
        let base = frame.tables(&[0])?;
        let first = frame.tables(&[1])?;
        let maps = super::kernel::StageMaps {
            ao_shell: &generated.scc_potential.ao_shell,
            ao_atom: frame.ao_atom().ok_or_else(|| {
                GxtbError::InvalidInput("MRSF gradient: the frame has no exchange".to_string())
            })?,
            nshell: generated.scc_potential.reference_shell_populations.len(),
            coupling: frame.coupling(),
            covariant: request.base.kernel == SfKernelMode::Covariant,
        };
        let mut value = 0.0;
        for (weight, left, right) in &term_densities {
            let derivative = super::kernel::kernel_leg_derivative(right, &base, &first, &maps)?;
            value += weight * frobenius(left, &derivative);
        }
        *slot = value;
    }

    let mut gradient = roks.gradient.clone();
    for atom in 0..nat {
        for axis in 0..3 {
            let k = 3 * atom + axis;
            gradient[atom][axis] += fock[k] + kernel_part[k] + pulay[k];
        }
    }
    let result = MrsfGradient {
        channel,
        root,
        omega,
        energy_total: roks.energy_total + omega,
        gradient,
        reference_gradient: roks.gradient.clone(),
        fock,
        kernel: kernel_part,
        pulay,
        z_iterations,
        z_residual,
        expansion_residual,
        gap,
    };
    Ok((
        result,
        MrsfStationary {
            generated,
            refilled: refilled_state,
            reference,
            roks,
            vector,
            expansion,
            z_mo,
        },
    ))
}

#[cfg(test)]
mod tests {
    use super::super::tda::MrsfCoupling;
    use super::*;
    use crate::calculator::GxtbCalculator;
    use crate::integrals::{GeneratedScfOptions, RoksDriver, restricted_open_shell_reference};
    use crate::molecule::{Atom, Molecule};
    use crate::parameters::ParameterStore;

    const ANGSTROM: f64 = 1.8897261246257702;

    fn calculator() -> GxtbCalculator {
        GxtbCalculator::new(ParameterStore::from_path("data/parameters").expect("parameters"))
    }

    fn tight() -> GeneratedScfOptions {
        let mut options = GeneratedScfOptions::default();
        options.scf.energy_tolerance = 1.0e-12;
        options.scf.density_tolerance = 1.0e-10;
        options
    }

    /// Twisted ethylene with its `D2d` symmetry broken (one H moved), so no
    /// channel root is degenerate by symmetry.
    fn skewed_ethylene() -> Molecule {
        let a = ANGSTROM;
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
                    position: [0.12 * a, 0.95 * a, 1.99 * a],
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

    /// Triplet formaldehyde (n→π*), planar.
    fn formaldehyde() -> Molecule {
        let a = ANGSTROM;
        Molecule::with_charge_and_multiplicity(
            vec![
                Atom {
                    atomic_number: 6,
                    position: [0.0, 0.0, 0.0],
                },
                Atom {
                    atomic_number: 8,
                    position: [0.0, 0.0, 1.27 * a],
                },
                Atom {
                    atomic_number: 1,
                    position: [0.94 * a, 0.0, -0.58 * a],
                },
                Atom {
                    atomic_number: 1,
                    position: [-0.93 * a, 0.05 * a, -0.57 * a],
                },
            ],
            0,
            3,
        )
        .expect("formaldehyde")
    }

    fn displaced(molecule: &Molecule, atom: usize, axis: usize, step: f64) -> Molecule {
        let mut atoms = molecule.atoms().to_vec();
        atoms[atom].position[axis] += step;
        Molecule::with_charge_and_multiplicity(
            atoms,
            molecule.total_charge(),
            molecule.spin_multiplicity(),
        )
        .expect("displaced")
    }

    /// `(4D(h/4) − D(h/2))/3` and the ratio `(D(h) − D(h/2))/(D(h/2) − D(h/4))`.
    fn richardson(mut f: impl FnMut(f64) -> f64, h: f64) -> (f64, f64) {
        let mut central = |step: f64| (f(step) - f(-step)) / (2.0 * step);
        let (d1, d2, d4) = (central(h), central(0.5 * h), central(0.25 * h));
        let ratio = if (d2 - d4).abs() > 1.0e-10 {
            (d1 - d2) / (d2 - d4)
        } else {
            f64::NAN
        };
        ((4.0 * d4 - d2) / 3.0, ratio)
    }

    fn noise_matrix(n: usize, seed: u64) -> Matrix {
        let mut state = seed;
        let mut m = Matrix::zeros(n, n);
        for r in 0..n {
            for c in 0..n {
                state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                m[(r, c)] = ((state >> 11) as f64 / (1u64 << 53) as f64) - 0.5;
            }
        }
        m
    }

    fn max_diff(a: &Matrix, b: &Matrix) -> f64 {
        a.data()
            .iter()
            .zip(b.data())
            .fold(0.0_f64, |m, (x, y)| m.max((x - y).abs()))
    }

    /// Gates of theory §31.9 on the pieces the gradient rests on, at the ROKS
    /// reference of twisted ethylene:
    ///
    /// - `E_x^{NC}[T] = ⟨T, K^{NC}[T]⟩` for a transverse `T` (what makes the
    ///   level-shift Fock of `T` the reference derivative of `⟨T, K_SF[T]⟩`);
    /// - the stage formula `K_x[T] = −⅛(stage[T] + stage^⋆[T] + stage[Tᵀ]ᵀ +
    ///   stage^⋆[Tᵀ]ᵀ)` (plus the transverse `W`) on the production tables
    ///   reproduces `K_SF[T]` in both modes, both parities at once (the route of
    ///   the kernel's geometry derivatives);
    /// - `g_SF` against the collinear kernel (review point 1):
    ///   `½(δF^α + δF^β)[(T_s, −T_s)] = ¼(g(m + T_s) − g(m − T_s))`, `m =
    ///   P^α − P^β`, with `g(X) = ∂⟨X, K_SF[X]⟩/∂P_ref`.
    #[test]
    fn the_reference_response_and_the_exchange_identities_hold() {
        let calc = calculator();
        let (mut generated, reference) = restricted_open_shell_reference(
            &calc,
            &skewed_ethylene(),
            &tight(),
            1.0e-10,
            RoksDriver::Both,
        )
        .expect("ROKS");
        let n = reference.coefficients.nrows();
        let t = noise_matrix(n, 3);
        let (t_s, t_a) = crate::response::kernel::split_symmetric_antisymmetric(&t);
        let (k_alpha, k_beta) = crate::integrals::roks::collinear_kernel_at_reference(
            &mut generated,
            &reference,
            &t_s,
            &t_s.scaled(-1.0),
        )
        .expect("collinear");
        let mut collinear_sum = k_alpha;
        collinear_sum.add_assign(&k_beta).expect("sum");
        let collinear_sum = collinear_sum.scaled(0.5);
        let potential = &generated.scc_potential;
        let exchange_only = SfKernel::new(
            potential,
            &reference.alpha_density,
            &reference.beta_density,
            SfKernelMode::ExchangeOnly,
        )
        .expect("kernel");
        let covariant = SfKernel::new(
            potential,
            &reference.alpha_density,
            &reference.beta_density,
            SfKernelMode::Covariant,
        )
        .expect("kernel");
        // (1)
        let energy = exchange_only.transverse_exchange_energy(&t).expect("E_x");
        let quadratic = frobenius(&t, &exchange_only.apply(&t).expect("K"));
        // (2) the stage formula of the non-collinear exchange on the production
        // tables IS the kernel both modes apply (both parities at once).
        let inputs = potential
            .unified_exchange_kernel_inputs(exchange_only.shell_charges())
            .expect("the unified exchange is on");
        let tables = crate::response::strain_frozen::StageTables {
            overlap: Matrix::clone(&potential.overlap),
            g_shell: inputs.g_shell.clone(),
            k_atom: inputs.k_atom.clone(),
            lambda: inputs.shell_lambda.clone(),
            ri: inputs.ri.clone(),
        };
        let stage_routes: Vec<f64> = [(false, &exchange_only), (true, &covariant)]
            .into_iter()
            .map(|(is_covariant, kernel)| {
                let maps = super::super::kernel::StageMaps {
                    ao_shell: &potential.ao_shell,
                    ao_atom: &inputs.ao_atom,
                    nshell: potential.reference_shell_populations.len(),
                    coupling: potential.spin_coupling.as_deref(),
                    covariant: is_covariant,
                };
                let formula = super::super::kernel::kernel_from_tables(&t, &tables, &maps)
                    .expect("stage formula");
                max_diff(&formula, &kernel.apply(&t).expect("K_SF"))
            })
            .collect();
        let antisymmetric = frobenius(&t_a, &covariant.apply(&t_a).expect("K[A]"));
        // (3)
        let mut m = reference.alpha_density.clone();
        m.add_scaled_assign(&reference.beta_density, -1.0)
            .expect("m");
        let mut plus = m.clone();
        plus.add_assign(&t_s).expect("plus");
        let mut minus = m;
        minus.add_scaled_assign(&t_s, -1.0).expect("minus");
        let mut g_sf = covariant.reference_response(&plus).expect("g+");
        g_sf.add_scaled_assign(&covariant.reference_response(&minus).expect("g-"), -1.0)
            .expect("difference");
        let g_sf = g_sf.scaled(0.25);
        let routes = max_diff(&collinear_sum, &g_sf);
        eprintln!(
            "MRSF the MRSF gradient identities: E_x^NC[T] {energy:+.12e} vs <T,K_x T> {quadratic:+.12e}; \
             stage formula vs K_SF: exchange-only {:.3e}, covariant {:.3e} (<A,K A> \
             {antisymmetric:+.3e}); |collinear sum - g_SF| {routes:.3e} (scale {:.3e})",
            stage_routes[0],
            stage_routes[1],
            collinear_sum.max_abs()
        );
        assert!((energy - quadratic).abs() <= 1.0e-10 * quadratic.abs().max(1.0e-3));
        assert!(antisymmetric.abs() > 1.0e-4, "vacuous antisymmetric half");
        let scale = covariant.apply(&t).expect("K_SF").max_abs();
        assert!(
            stage_routes.iter().all(|r| *r <= 1.0e-12 * scale),
            "stage formula"
        );
        assert!(collinear_sum.max_abs() > 1.0e-6, "vacuous g_SF gate");
        assert!(
            routes <= 1.0e-9 * collinear_sum.max_abs().max(1.0e-6),
            "g_SF"
        );
    }

    /// Gate (§31.13, the MRSF gradient): the analytic MRSF gradient against Richardson
    /// differences of `E_ROKS + ω` (ratio in [3.5, 4.5]) on skewed twisted
    /// ethylene (S0 and the lowest triplet; S0 again with the exchange-only
    /// kernel and the union-space coupling) and formaldehyde (S0, S1); the
    /// translational sum rule on every gradient.
    #[test]
    fn the_mrsf_gradient_is_the_derivative_of_the_state_energy() {
        let calc = calculator();
        let options = tight();
        let cases = [
            (
                "ethylene S0",
                skewed_ethylene(),
                MrsfChannel::Singlet,
                0,
                SfKernelMode::Covariant,
                MrsfCoupling::Published,
                vec![(0usize, 2usize), (4, 0), (5, 1)],
            ),
            (
                "ethylene T",
                skewed_ethylene(),
                MrsfChannel::Triplet,
                0,
                SfKernelMode::Covariant,
                MrsfCoupling::Published,
                vec![(0, 2), (4, 1)],
            ),
            (
                "ethylene S0 exchange-only union-CI",
                skewed_ethylene(),
                MrsfChannel::Singlet,
                0,
                SfKernelMode::ExchangeOnly,
                MrsfCoupling::UnionCi,
                vec![(4, 0)],
            ),
            (
                "formaldehyde S0",
                formaldehyde(),
                MrsfChannel::Singlet,
                0,
                SfKernelMode::Covariant,
                MrsfCoupling::Published,
                vec![(1, 2), (3, 0)],
            ),
            (
                "formaldehyde S1",
                formaldehyde(),
                MrsfChannel::Singlet,
                1,
                SfKernelMode::Covariant,
                MrsfCoupling::Published,
                vec![(1, 2), (3, 0)],
            ),
        ];
        for (label, molecule, channel, root, kernel, coupling, coordinates) in cases {
            let mut request = MrsfGradientRequest {
                channel,
                root,
                ..MrsfGradientRequest::default()
            };
            request.base.kernel = kernel;
            request.base.coupling = coupling;
            let result =
                mrsf_gradient(&calc, &molecule, &options, &request).expect("MRSF gradient");
            let mut sum = [0.0_f64; 3];
            for g in &result.gradient {
                for axis in 0..3 {
                    sum[axis] += g[axis];
                }
            }
            let sum_max = sum.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
            eprintln!(
                "MRSF the MRSF gradient {label}: omega {:+.8} (E {:.10}), gap {:.3e}, Z {} iterations \
                 (residual {:.3e}), expansion {:.3e}, sum rule {sum_max:.3e}",
                result.omega,
                result.energy_total,
                result.gap,
                result.z_iterations,
                result.z_residual,
                result.expansion_residual
            );
            assert!(sum_max <= 1.0e-8, "{label}: translational sum rule");
            if result.gap < 5.0e-3 {
                eprintln!(
                    "  {label}: gap below 5e-3 Eh, the root may swap under displacement; skipped"
                );
                continue;
            }
            for (atom, axis) in coordinates {
                let energy = |step: f64| -> f64 {
                    mrsf_state_energy(
                        &calc,
                        &displaced(&molecule, atom, axis, step),
                        &options,
                        channel,
                        root,
                        &request.base,
                    )
                    .expect("displaced MRSF")
                    .0
                };
                let (fd, ratio) = richardson(energy, 1.0e-2);
                let analytic = result.gradient[atom][axis];
                let k = 3 * atom + axis;
                eprintln!(
                    "  atom {atom} axis {axis}: analytic {analytic:+.10e} (ROKS {:+.6e}, Fock \
                     {:+.6e}, kernel {:+.6e}, Pulay {:+.6e}), Richardson {fd:+.10e}, |delta| \
                     {:.3e}, ratio {ratio:.3}",
                    result.reference_gradient[atom][axis],
                    result.fock[k],
                    result.kernel[k],
                    result.pulay[k],
                    (analytic - fd).abs()
                );
                assert!(
                    (analytic - fd).abs() <= 1.0e-6 * analytic.abs().max(1.0e-2),
                    "{label}: atom {atom} axis {axis}"
                );
                assert!(
                    ratio.is_nan() || (3.5..=4.5).contains(&ratio),
                    "{label}: ratio {ratio}"
                );
            }
        }
    }

    /// Gate (0.4.1, theory §31.1): a SINGLET input runs on the ROKS triplet
    /// of the same electron count — every state and the analytic gradient of
    /// S0 are BIT for bit those of the triplet input, the report records which
    /// input it was given (and says so for the singlet), and an odd electron
    /// count or a quintet is refused by name.
    #[test]
    fn a_singlet_input_runs_on_the_triplet_of_the_same_electron_count() {
        let calc = calculator();
        let options = tight();
        let triplet = formaldehyde();
        let singlet = Molecule::with_charge_and_multiplicity(triplet.atoms().to_vec(), 0, 1)
            .expect("singlet");
        let request = MrsfRequest {
            n_states: 2,
            ..MrsfRequest::default()
        };
        let from_singlet = super::super::tda::mrsf_states(&calc, &singlet, &options, &request)
            .expect("singlet input");
        let from_triplet = super::super::tda::mrsf_states(&calc, &triplet, &options, &request)
            .expect("triplet input");
        assert_eq!(
            (
                from_singlet.input_multiplicity,
                from_triplet.input_multiplicity
            ),
            (1, 3)
        );
        let says = |messages: &[String]| {
            messages
                .iter()
                .any(|m| m.contains("the input is a SINGLET"))
        };
        assert!(says(&from_singlet.messages) && !says(&from_triplet.messages));
        assert_eq!(from_singlet.states.len(), from_triplet.states.len());
        assert!(
            from_singlet.states.len() >= 4,
            "vacuous: {} states",
            from_singlet.states.len()
        );
        for (a, b) in from_singlet.states.iter().zip(&from_triplet.states) {
            assert_eq!((a.channel, a.root), (b.channel, b.root));
            assert_eq!(a.omega.to_bits(), b.omega.to_bits());
            assert_eq!(a.energy_electronic.to_bits(), b.energy_electronic.to_bits());
            assert_eq!(a.spin_squared.to_bits(), b.spin_squared.to_bits());
        }
        let s0 = MrsfGradientRequest {
            channel: MrsfChannel::Singlet,
            root: 0,
            ..Default::default()
        };
        let g_singlet =
            mrsf_gradient(&calc, &singlet, &options, &s0).expect("S0 gradient (singlet)");
        let g_triplet =
            mrsf_gradient(&calc, &triplet, &options, &s0).expect("S0 gradient (triplet)");
        assert_eq!(
            g_singlet.energy_total.to_bits(),
            g_triplet.energy_total.to_bits()
        );
        for (a, b) in g_singlet.gradient.iter().zip(&g_triplet.gradient) {
            for axis in 0..3 {
                assert_eq!(a[axis].to_bits(), b[axis].to_bits());
            }
        }
        assert!(
            g_singlet
                .gradient
                .iter()
                .flatten()
                .any(|v| v.abs() > 1.0e-4),
            "vacuous: a zero gradient"
        );
        // An odd electron count has no triplet; a quintet is not n_O = 2.
        let doublet = Molecule::with_charge_and_multiplicity(triplet.atoms().to_vec(), 1, 2)
            .expect("doublet cation");
        match super::super::tda::mrsf_states(&calc, &doublet, &options, &request) {
            Err(GxtbError::InvalidInput(message)) => {
                assert!(
                    message.contains("MRSF starts from a ROKS TRIPLET"),
                    "{message}"
                )
            }
            other => panic!(
                "a doublet must be refused by name, got {:?}",
                other.map(|r| r.states.len())
            ),
        }
        let quintet = Molecule::with_charge_and_multiplicity(triplet.atoms().to_vec(), 0, 5)
            .expect("quintet");
        assert!(matches!(
            super::super::tda::mrsf_states(&calc, &quintet, &options, &request),
            Err(GxtbError::NotImplemented { .. })
        ));
    }
}
