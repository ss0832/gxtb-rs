// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Full RPA (Casida) excitations.
//!
//! By default the exchange of an antisymmetric transition density is zero
//! (`THEORY.md` §2), so `(A−B) = Δε` is DIAGONAL and the non-Hermitian Casida
//! problem reduces exactly to Casida's Hermitian form
//! ([Casida, 1995](https://doi.org/10.1142/9789812830586_0005)):
//!
//! ```text
//!   Ω = Δ^½ (A+B) Δ^½,   Ω Z = ω² Z,
//!   (A+B) V = Δε·V + 2·(TDA coupling)[V]        (𝒦[V + Vᵀ] = 2·𝒦[V_s])
//!   X−Y = √ω · Δ^{−½} Z,   X+Y = ω^{−½} · Δ^{½} Z    (‖Z‖ = 1
//!                                   ⇒ ⟨X+Y|X−Y⟩ = 1)
//! ```
//!
//! With `include_antisym_exchange` the operator `G = A−B = Δε + 2K_a` is not
//! diagonal and has no square root without its dense matrix. The same roots
//! follow from the product form
//!
//! ```text
//!   (A+B) G u = ω² u,   uᵀGu = 1,
//!   X−Y = √ω · u,   X+Y = ω^{−½} · G u,
//! ```
//!
//! which is symmetric in the metric `G` of a stable reference.
//!
//! Nonpositive squared frequencies and positive squared frequencies whose
//! sign is unresolved are reported as errors. Normalization requires a
//! resolved positive frequency.

use crate::calculator::ElectronicState;
use crate::error::{GxtbError, Result};
use crate::hessian::cpscf::OccVirtResponsePropagator;
use crate::hessian::cpscf_uhf::UcphfSystem;
use crate::integrals::{GeneratedSccPotential, GeneratedScfOptions};
use crate::matrix::Matrix;

use super::davidson::{DavidsonOptions, davidson_lowest};
use super::kernel::{
    AntisymmetricExchange, apply_singlet_kernel, apply_triplet_kernel, project_occ_virt,
    split_symmetric_antisymmetric, transition_density_from_amplitudes,
};
use super::metric_davidson::{MetricControls, MetricProblem};
use super::tda::{OvSpace, add_antisymmetric_exchange};
use super::{TdSpin, TdaEngineOptions};

/// One converged RPA root in the flat ov layout.
pub(crate) struct RpaRoot {
    /// Excitation energy `ω` (Eh).
    pub omega: f64,
    /// `X+Y` (length-gauge/property vector; `⟨X+Y|X−Y⟩ = 1`).
    pub xpy: Vec<f64>,
    /// `X−Y` (velocity-gauge vector).
    pub xmy: Vec<f64>,
}

pub(crate) struct RpaSolution {
    pub roots: Vec<RpaRoot>,
    pub iterations: usize,
    pub max_residual: f64,
    pub matvec_count: usize,
}

fn check_gaps(gaps: &[f64]) -> Result<()> {
    if gaps.is_empty() {
        return Err(GxtbError::InvalidInput(
            "RPA: empty occupied-virtual excitation space".to_string(),
        ));
    }
    for (k, gap) in gaps.iter().enumerate() {
        if !gap.is_finite() || *gap <= 0.0 {
            return Err(GxtbError::InvalidInput(format!(
                "RPA requires finite positive orbital-energy gaps; pair {k} has Δε = {gap}"
            )));
        }
    }
    Ok(())
}

/// Generic Hermitian-Casida driver over a flat ov space with orbital-energy
/// gaps `gaps` and the TDA coupling closure `coupling(flat) → P_ov[𝒦[D]]`.
fn casida_hermitian_driver<F>(
    gaps: &[f64],
    coupling: &mut F,
    engine: &TdaEngineOptions,
) -> Result<RpaSolution>
where
    F: FnMut(&[f64]) -> Result<Vec<f64>>,
{
    let dim = gaps.len();
    check_gaps(gaps)?;
    let sqrt_gaps: Vec<f64> = gaps.iter().map(|g| g.sqrt()).collect();
    let n_states = engine.n_states.min(dim);
    let block = (n_states + engine.block_buffer).min(dim);

    let mut order: Vec<usize> = (0..dim).collect();
    order.sort_by(|&p, &q| gaps[p].partial_cmp(&gaps[q]).expect("finite gaps"));
    let guess: Vec<Vec<f64>> = order[..block]
        .iter()
        .map(|&k| {
            let mut v = vec![0.0; dim];
            v[k] = 1.0;
            v
        })
        .collect();

    let mut matvec_omega = |z: &[f64]| -> Result<Vec<f64>> {
        let v: Vec<f64> = z.iter().zip(&sqrt_gaps).map(|(z, s)| z * s).collect();
        let mut sigma = coupling(&v)?;
        for k in 0..dim {
            sigma[k] = sqrt_gaps[k] * (gaps[k] * v[k] + 2.0 * sigma[k]);
        }
        Ok(sigma)
    };
    let gaps_squared: Vec<f64> = gaps.iter().map(|g| g * g).collect();
    let mut preconditioner = |residual: &[f64], theta: f64| -> Vec<f64> {
        residual
            .iter()
            .enumerate()
            .map(|(k, &value)| {
                let denom = gaps_squared[k] - theta;
                let clamped = if denom.abs() < 0.05 {
                    0.05_f64.copysign(denom)
                } else {
                    denom
                };
                value / clamped
            })
            .collect()
    };
    let davidson_options = DavidsonOptions {
        n_states,
        tolerance: engine.tolerance,
        max_iterations: engine.max_iterations,
        max_subspace: engine.max_subspace,
        block_size: block,
    };
    let result = davidson_lowest(
        dim,
        &mut matvec_omega,
        &mut preconditioner,
        guess,
        &davidson_options,
    )?;
    if !result.converged {
        return Err(GxtbError::InvalidInput(format!(
            "RPA Davidson did not converge: residual {:.3e} after {} iterations",
            result.max_residual, result.iterations
        )));
    }
    let mut roots = Vec::with_capacity(result.eigenvalues.len());
    let mut max_residual = result.max_residual;
    let mut matvec_count = result.matvec_count;
    for (&omega_squared, z) in result.eigenvalues.iter().zip(result.eigenvectors.iter()) {
        if !omega_squared.is_finite() {
            return Err(GxtbError::InvalidInput(
                "RPA Davidson returned a nonfinite squared frequency".into(),
            ));
        }
        if omega_squared <= 0.0 {
            return Err(GxtbError::InvalidInput(format!(
                "RPA instability: ω² = {omega_squared:.6e} ≤ 0 (the reference is unstable \
                 against this excitation; TDA remains well-defined)"
            )));
        }
        // Acting on Z adds D² Z and the scaled kernel image. Their
        // cancellation limits the sign accuracy at a vanishing excitation.
        let diagonal_scale = gaps_squared
            .iter()
            .zip(z)
            .fold(0.0_f64, |norm, (gap_squared, component)| {
                norm.hypot(gap_squared * component)
            });
        let rounding = 8.0 * f64::EPSILON * diagonal_scale.max(omega_squared);
        if omega_squared <= rounding + result.max_residual {
            // Other roots can dominate the block residual. Measure this
            // root with the original operator before classifying its sign.
            let residual = matvec_omega(z)?.iter().zip(z).fold(
                0.0_f64,
                |norm, (value, component)| norm.hypot(value - omega_squared * component),
            );
            matvec_count += 1;
            max_residual = max_residual.max(residual);
            let uncertainty = rounding + residual;
            if !uncertainty.is_finite() || omega_squared <= uncertainty {
                return Err(GxtbError::InvalidInput(format!(
                    "RPA: unresolved positive ω² = {omega_squared:.6e} Eh² \
                     (residual and cancellation bound {uncertainty:.3e} Eh²)"
                )));
            }
        }
        let omega = omega_squared.sqrt();
        let sqrt_omega = omega.sqrt();
        let mut xpy = vec![0.0; dim];
        let mut xmy = vec![0.0; dim];
        for k in 0..dim {
            xpy[k] = sqrt_gaps[k] * z[k] / sqrt_omega;
            xmy[k] = sqrt_omega * z[k] / sqrt_gaps[k];
        }
        roots.push(RpaRoot { omega, xpy, xmy });
    }
    Ok(RpaSolution {
        roots,
        iterations: result.iterations,
        max_residual,
        matvec_count,
    })
}

/// The roots of `(A+B) G u = ω² u` for a nondiagonal `G = A−B`: `even` applies
/// `A+B` and `odd` applies `G`. The residual of a root is
/// `‖Δ^½((A+B)Gu − ω²u)‖`, the residual of the Hermitian form when `G = Δ`.
pub(crate) fn product_driver<E, O>(
    gaps: &[f64],
    even: E,
    odd: O,
    engine: &TdaEngineOptions,
) -> Result<RpaSolution>
where
    E: FnMut(&[f64]) -> Result<Vec<f64>>,
    O: FnMut(&[f64]) -> Result<Vec<f64>>,
{
    check_gaps(gaps)?;
    let squares: Vec<f64> = gaps.iter().map(|gap| gap * gap).collect();
    let solution = MetricProblem {
        what: "RPA",
        diagonal: &squares,
        weight: gaps,
        even,
        metric: Some(odd),
    }
    .solve(MetricControls {
        n_states: engine.n_states,
        buffer: engine.block_buffer,
        tolerance: engine.tolerance,
        max_iterations: engine.max_iterations,
        max_subspace: engine.max_subspace,
    })?;
    let mut max_residual = 0.0_f64;
    let mut roots = Vec::with_capacity(solution.roots.len());
    for root in solution.roots {
        let (squared, residual) = (root.value, root.residual);
        max_residual = max_residual.max(residual);
        if !squared.is_finite() || !residual.is_finite() {
            return Err(GxtbError::InvalidInput(
                "RPA returned a nonfinite squared frequency".into(),
            ));
        }
        if squared <= 0.0 {
            return Err(GxtbError::InvalidInput(format!(
                "RPA instability: ω² = {squared:.6e} ≤ 0 (the reference is unstable against this \
                 excitation; TDA remains well-defined)"
            )));
        }
        let scale = root
            .vector
            .vector
            .iter()
            .zip(gaps)
            .fold(0.0_f64, |norm, (value, gap)| {
                norm.hypot(gap.sqrt() * gap * gap * value)
            });
        let uncertainty = residual + 8.0 * f64::EPSILON * scale.max(squared);
        if squared <= uncertainty {
            return Err(GxtbError::InvalidInput(format!(
                "RPA: unresolved positive ω² = {squared:.6e} Eh² (residual and cancellation bound \
                 {uncertainty:.3e} Eh²)"
            )));
        }
        let omega = squared.sqrt();
        roots.push(RpaRoot {
            omega,
            xpy: root.vector.metric.iter().map(|v| v / omega.sqrt()).collect(),
            xmy: root.vector.vector.iter().map(|v| v * omega.sqrt()).collect(),
        });
    }
    // The iterations stop at the tolerance or fail. A complete diagonalization
    // has the residual of rounding, which grows with the highest `ω²`; it is
    // returned with the states.
    Ok(RpaSolution {
        roots,
        iterations: solution.iterations,
        max_residual,
        matvec_count: solution.applications,
    })
}

/// `P_ov 𝒦[D(V)]` of a closed shell: `(A + B) V = Δε·V + 2 P_ov 𝒦[D(V)]`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn coupling_restricted(
    state: &ElectronicState,
    potential: &mut GeneratedSccPotential,
    options: &GeneratedScfOptions,
    propagator: &OccVirtResponsePropagator,
    space: &OvSpace,
    spin: TdSpin,
    flat: &[f64],
) -> Result<Vec<f64>> {
    let amplitudes = space.unflatten(flat, propagator.num_orbitals());
    let density = transition_density_from_amplitudes(propagator, &amplitudes)?;
    let kernel_ao = match spin {
        TdSpin::Singlet => apply_singlet_kernel(state, potential, options, &density)?,
        TdSpin::Triplet => apply_triplet_kernel(state, potential, &density)?,
    };
    Ok(space.flatten(&project_occ_virt(propagator, &kernel_ao)?))
}

/// [`coupling_restricted`] over the combined `α ⊕ β` space.
pub(crate) fn coupling_unrestricted(
    state: &ElectronicState,
    potential: &mut GeneratedSccPotential,
    options: &GeneratedScfOptions,
    system: &UcphfSystem,
    base: [&Matrix; 2],
    spaces: [&OvSpace; 2],
    flat: &[f64],
) -> Result<Vec<f64>> {
    let (alpha_flat, beta_flat) = flat.split_at(spaces[0].dim());
    let x_alpha = spaces[0].unflatten(alpha_flat, system.alpha.num_orbitals());
    let x_beta = spaces[1].unflatten(beta_flat, system.beta.num_orbitals());
    let d_alpha = transition_density_from_amplitudes(&system.alpha, &x_alpha)?;
    let d_beta = transition_density_from_amplitudes(&system.beta, &x_beta)?;
    let (d_alpha_sym, _) = split_symmetric_antisymmetric(&d_alpha);
    let (d_beta_sym, _) = split_symmetric_antisymmetric(&d_beta);
    let (k_alpha, k_beta) = crate::hessian::cpscf_uhf::ucphf_analytic_kernel_apply(
        state,
        potential,
        options,
        base[0],
        base[1],
        &d_alpha_sym,
        &d_beta_sym,
    )?;
    let mut out = spaces[0].flatten(&project_occ_virt(&system.alpha, &k_alpha)?);
    out.extend(spaces[1].flatten(&project_occ_virt(&system.beta, &k_beta)?));
    Ok(out)
}

/// Closed-shell RPA (singlet or triplet channel).
pub(crate) fn rpa_excitations_engine(
    state: &ElectronicState,
    potential: &mut GeneratedSccPotential,
    options: &GeneratedScfOptions,
    propagator: &OccVirtResponsePropagator,
    spin: TdSpin,
    engine: &TdaEngineOptions,
) -> Result<(RpaSolution, OvSpace)> {
    let space = OvSpace::from_propagator(propagator);
    if engine.include_antisym_exchange
        && let Some(exchange) = AntisymmetricExchange::new(state, potential, options)?
    {
        // Both operators read the potential; the symmetric kernel needs it
        // mutably.
        let potential = std::cell::RefCell::new(potential);
        let even = |flat: &[f64]| -> Result<Vec<f64>> {
            let mut image = coupling_restricted(
                state,
                &mut potential.borrow_mut(),
                options,
                propagator,
                &space,
                spin,
                flat,
            )?;
            for ((value, x), gap) in image.iter_mut().zip(flat).zip(&space.gaps) {
                *value = 2.0 * *value + gap * x;
            }
            Ok(image)
        };
        let odd = |flat: &[f64]| -> Result<Vec<f64>> {
            let mut image: Vec<f64> = flat.iter().zip(&space.gaps).map(|(x, g)| x * g).collect();
            add_antisymmetric_exchange(
                &exchange,
                &potential.borrow(),
                propagator,
                &space,
                flat,
                2.0,
                &mut image,
            )?;
            Ok(image)
        };
        let solution = product_driver(&space.gaps, even, odd, engine)?;
        return Ok((solution, space));
    }
    let mut coupling = |flat: &[f64]| {
        coupling_restricted(state, potential, options, propagator, &space, spin, flat)
    };
    let solution = casida_hermitian_driver(&space.gaps, &mut coupling, engine)?;
    Ok((solution, space))
}

/// Unrestricted (UHF) RPA over the combined `α ⊕ β` space.
#[allow(clippy::too_many_arguments)]
pub(crate) fn rpa_excitations_engine_uhf(
    state: &ElectronicState,
    potential: &mut GeneratedSccPotential,
    options: &GeneratedScfOptions,
    system: &UcphfSystem,
    base_alpha: &Matrix,
    base_beta: &Matrix,
    engine: &TdaEngineOptions,
) -> Result<(RpaSolution, OvSpace, OvSpace)> {
    let alpha_space = OvSpace::from_propagator(&system.alpha);
    let beta_space = OvSpace::from_propagator(&system.beta);
    let mut gaps = alpha_space.gaps.clone();
    gaps.extend_from_slice(&beta_space.gaps);
    if engine.include_antisym_exchange
        && let Some(exchange) = AntisymmetricExchange::new(state, potential, options)?
    {
        let potential = std::cell::RefCell::new(potential);
        let even = |flat: &[f64]| -> Result<Vec<f64>> {
            let mut image = coupling_unrestricted(
                state,
                &mut potential.borrow_mut(),
                options,
                system,
                [base_alpha, base_beta],
                [&alpha_space, &beta_space],
                flat,
            )?;
            for ((value, x), gap) in image.iter_mut().zip(flat).zip(&gaps) {
                *value = 2.0 * *value + gap * x;
            }
            Ok(image)
        };
        let odd = |flat: &[f64]| -> Result<Vec<f64>> {
            let mut image: Vec<f64> = flat.iter().zip(&gaps).map(|(x, g)| x * g).collect();
            let potential = potential.borrow();
            let (alpha_flat, beta_flat) = flat.split_at(alpha_space.dim());
            let (alpha, beta) = image.split_at_mut(alpha_space.dim());
            for (propagator, space, flat, image) in [
                (&system.alpha, &alpha_space, alpha_flat, alpha),
                (&system.beta, &beta_space, beta_flat, beta),
            ] {
                add_antisymmetric_exchange(
                    &exchange, &potential, propagator, space, flat, 2.0, image,
                )?;
            }
            Ok(image)
        };
        let solution = product_driver(&gaps, even, odd, engine)?;
        return Ok((solution, alpha_space, beta_space));
    }
    let mut coupling = |flat: &[f64]| {
        coupling_unrestricted(
            state,
            potential,
            options,
            system,
            [base_alpha, base_beta],
            [&alpha_space, &beta_space],
            flat,
        )
    };
    let solution = casida_hermitian_driver(&gaps, &mut coupling, engine)?;
    Ok((solution, alpha_space, beta_space))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::response::metric_davidson::dot;
    use crate::scf::generalized_symmetric_eigen;
    use crate::calculator::GxtbCalculator;
    use crate::molecule::{Atom, Molecule};
    use crate::parameters::ParameterStore;

    /// A symmetric positive definite matrix with a controlled spectrum.
    fn dressed(gaps: &[f64], seed: u64, strength: f64, blocks: usize) -> Matrix {
        let dim = gaps.len();
        let mut state = seed;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state as f64 / u64::MAX as f64) - 0.5
        };
        let mut matrix = Matrix::zeros(dim, dim);
        for row in 0..dim {
            for column in row..dim {
                let value = strength * next();
                if row % blocks == column % blocks {
                    matrix[(row, column)] = value;
                    matrix[(column, row)] = value;
                }
            }
            matrix[(row, row)] += gaps[row];
        }
        matrix
    }

    /// The pairs `X ± Y` satisfy both equations and the metric condition.
    #[test]
    fn the_product_form_solves_the_paired_equations() {
        let dim = 60;
        let gaps: Vec<f64> = (0..dim).map(|k| 0.3 + 0.02 * k as f64).collect();
        let plus = dressed(&gaps, 11, 0.02, 1);
        let minus = dressed(&gaps, 29, 0.02, 1);
        for max_subspace in [1, dim] {
            let engine = TdaEngineOptions {
                n_states: 4,
                tolerance: 1.0e-10,
                max_iterations: 200,
                max_subspace,
                block_buffer: 3,
                include_antisym_exchange: true,
            };
            let solution =
                product_driver(&gaps, |v| plus.mul_vec(v), |v| minus.mul_vec(v), &engine).unwrap();
            for root in &solution.roots {
                let sum = plus.mul_vec(&root.xpy).unwrap();
                let difference = minus.mul_vec(&root.xmy).unwrap();
                for k in 0..dim {
                    assert!((sum[k] - root.omega * root.xmy[k]).abs() < 1.0e-9);
                    assert!((difference[k] - root.omega * root.xpy[k]).abs() < 1.0e-9);
                }
                assert!((dot(&root.xpy, &root.xmy) - 1.0).abs() < 1.0e-10);
            }
        }
    }

    /// With a diagonal `A − B` the product form is the Hermitian one.
    #[test]
    fn the_product_form_reduces_to_the_hermitian_form() {
        let dim = 60;
        let gaps: Vec<f64> = (0..dim).map(|k| 0.2 + 0.013 * k as f64).collect();
        let plus = dressed(&gaps, 5, 0.03, 1);
        let mut engine = TdaEngineOptions {
            n_states: 5,
            tolerance: 1.0e-9,
            max_iterations: 200,
            max_subspace: 40,
            block_buffer: 3,
            include_antisym_exchange: false,
        };
        let hermitian = casida_hermitian_driver(
            &gaps,
            &mut |v: &[f64]| {
                let mut image = plus.mul_vec(v)?;
                for ((image, v), gap) in image.iter_mut().zip(v).zip(&gaps) {
                    *image = 0.5 * (*image - gap * v);
                }
                Ok(image)
            },
            &engine,
        )
        .unwrap();
        for max_subspace in [40, dim] {
            engine.max_subspace = max_subspace;
            let product = product_driver(
                &gaps,
                |v| plus.mul_vec(v),
                |v| Ok(v.iter().zip(&gaps).map(|(v, gap)| v * gap).collect()),
                &engine,
            )
            .unwrap();
            for (a, b) in product.roots.iter().zip(&hermitian.roots) {
                assert!((a.omega - b.omega).abs() < 1.0e-12);
                let sign = dot(&a.xpy, &b.xmy).signum();
                for (x, y) in a.xpy.iter().zip(&b.xpy).chain(a.xmy.iter().zip(&b.xmy)) {
                    assert!((x - sign * y).abs() < 1.0e-6);
                }
            }
        }
    }

    /// An even operator that is not positive has its own message.
    #[test]
    fn the_product_form_names_an_unstable_even_operator() {
        let dim = 50;
        let gaps: Vec<f64> = (0..dim).map(|k| 0.2 + 0.01 * k as f64).collect();
        for max_subspace in [1, dim] {
            for (lowest, message) in [(-0.1, "RPA instability: ω²"), (0.0, "RPA")] {
                let mut values = gaps.clone();
                values[1] = lowest;
                let engine = TdaEngineOptions {
                    n_states: 3,
                    tolerance: 1.0e-9,
                    max_iterations: 100,
                    max_subspace,
                    block_buffer: 3,
                    include_antisym_exchange: true,
                };
                let error = product_driver(
                    &gaps,
                    |v| Ok(v.iter().zip(&values).map(|(v, value)| v * value).collect()),
                    |v| Ok(v.iter().zip(&gaps).map(|(v, gap)| v * gap).collect()),
                    &engine,
                )
                .err()
                .expect("an unstable reference")
                .to_string();
                assert!(error.contains(message), "{lowest}: {error}");
            }
        }
    }

    #[test]
    fn casida_finds_the_lowest_frequency_outside_the_orbital_gap_guess() {
        let gaps = [0.1, 0.2, 0.3, 0.4, 0.5];
        let frequencies = [0.15_f64, 0.25, 0.35, 0.45, 0.05];
        let mut coupling = |vector: &[f64]| -> Result<Vec<f64>> {
            Ok(vector
                .iter()
                .zip(gaps)
                .zip(frequencies)
                .map(|((&v, gap), omega)| 0.5 * (omega.powi(2) / gap - gap) * v)
                .collect())
        };
        let engine = TdaEngineOptions {
            n_states: 1,
            tolerance: 1.0e-12,
            max_iterations: 1,
            max_subspace: 4,
            block_buffer: 3,
            include_antisym_exchange: false,
        };
        let solution = casida_hermitian_driver(&gaps, &mut coupling, &engine).unwrap();
        let root = &solution.roots[0];
        assert!((root.omega - frequencies[4]).abs() < 1.0e-14);
        assert!(
            root.xpy[..4]
                .iter()
                .chain(&root.xmy[..4])
                .all(|v| v.abs() < 1.0e-15)
        );
        let metric_norm = root
            .xpy
            .iter()
            .zip(&root.xmy)
            .map(|(x, y)| x * y)
            .sum::<f64>();
        assert!((metric_norm - 1.0).abs() < 1.0e-14);
        assert!(solution.max_residual < engine.tolerance);
        assert_eq!(solution.matvec_count, gaps.len());
    }

    #[test]
    fn soft_casida_roots_keep_their_physical_pair_normalization() {
        let gaps = [0.2_f64, 0.4];
        let high = 0.3_f64;
        let engine = TdaEngineOptions {
            n_states: 2,
            tolerance: 1.0e-13,
            max_iterations: 10,
            max_subspace: 4,
            block_buffer: 0,
            include_antisym_exchange: false,
        };
        let solve = |squared: f64, degrees: f64| {
            let (sin, cos) = degrees.to_radians().sin_cos();
            let q = [[cos, -sin], [sin, cos]];
            let diagonal = [squared, high * high];
            let ab: [[f64; 2]; 2] = std::array::from_fn(|i| {
                std::array::from_fn(|j| {
                    (0..2).map(|k| q[i][k] * diagonal[k] * q[j][k]).sum::<f64>()
                        / (gaps[i] * gaps[j]).sqrt()
                })
            });
            let mut kernel = |v: &[f64]| -> Result<Vec<f64>> {
                Ok((0..2).map(|i| {
                    0.5 * (ab[i].iter().zip(v).map(|(&a, b)| a * b).sum::<f64>() - gaps[i] * v[i])
                }).collect())
            };
            (casida_hermitian_driver(&gaps, &mut kernel, &engine), ab)
        };

        for delta in [1.0e-2_f64, 1.0e-4, 1.0e-6] {
            let (result, ab) = solve(delta * delta, 31.0);
            let result = result.unwrap();
            for (root, expected) in result.roots.iter().zip([delta, high]) {
                let frequency_error = (root.omega - expected).abs();
                let bound = 1.0e-12 + 16.0 * f64::EPSILON * high.powi(2) / (2.0 * expected);
                assert!(root.omega > 0.0 && frequency_error < bound);
                let norm = |v: &[f64]| v.iter().fold(0.0_f64, |n, &x| n.hypot(x));
                let metric = root.xpy.iter().zip(&root.xmy).map(|(p, m)| p * m).sum::<f64>();
                assert!((metric - 1.0).abs() < 1.0e-10);
                let residuals: [[f64; 2]; 2] = std::array::from_fn(|equation| {
                    std::array::from_fn(|i| if equation == 0 {
                        ab[i].iter().zip(&root.xpy).map(|(&a, p)| a * p).sum::<f64>()
                            - root.omega * root.xmy[i]
                    } else {
                        gaps[i] * root.xmy[i] - root.omega * root.xpy[i]
                    })
                });
                let scales = [
                    ab.iter().map(|row| norm(row)).fold(0.0_f64, f64::hypot) * norm(&root.xpy),
                    gaps[1] * norm(&root.xmy),
                ];
                let backward = norm(&residuals[0]) / scales[0];
                assert!(backward < 1.0e-10);
                assert!(norm(&residuals[1]) / scales[1] < 1.0e-10);
                println!(
                    "Casida expected {expected:.6e} Eh, frequency error {frequency_error:.3e} Eh, paired backward error {backward:.3e}, metric {metric:.12}"
                );
            }
        }
        for (eigenvalue, angle) in [(-1e-6, 31.0), (0.0, 0.0), (0.0, 31.0), (0.0, 73.0)] {
            match solve(eigenvalue, angle).0 {
                Ok(result) => panic!(
                    "the nonpositive reference ({eigenvalue}, {angle}) produced {:.9e} Eh",
                    result.roots[0].omega
                ),
                Err(error) => {
                    let diagnostic = error.to_string();
                    assert!(
                        diagnostic.contains("instability") || diagnostic.contains("unresolved"),
                        "{diagnostic}"
                    );
                }
            }
        }
    }

    fn water() -> Molecule {
        Molecule::new(
            vec![
                Atom {
                    atomic_number: 8,
                    position: [0.0, 0.0, -0.143225],
                },
                Atom {
                    atomic_number: 1,
                    position: [0.0, 1.489554, 1.136548],
                },
                Atom {
                    atomic_number: 1,
                    position: [0.0, -1.489554, 1.136548],
                },
            ],
            0,
        )
        .expect("water molecule")
    }

    fn water_state() -> (
        crate::integrals::GeneratedScfState,
        crate::integrals::GeneratedScfOptions,
        OccVirtResponsePropagator,
    ) {
        let calculator =
            GxtbCalculator::new(ParameterStore::from_path("data/parameters").expect("parameters"));
        let mut options = crate::integrals::GeneratedScfOptions::default();
        options.include_derivative_buffers = false;
        let generated = calculator
            .generate_scf_state(&water(), options.clone())
            .expect("water SCF");
        let propagator = OccVirtResponsePropagator::from_converged_restricted(
            generated.electronic_state.fock.as_ref().expect("fock"),
            generated.electronic_state.overlap.as_ref().expect("S"),
            generated
                .electronic_state
                .electron_count
                .expect("electrons"),
        )
        .expect("propagator");
        (generated, options, propagator)
    }

    fn engine(n_states: usize) -> TdaEngineOptions {
        TdaEngineOptions {
            n_states,
            tolerance: 1.0e-9,
            max_iterations: 300,
            max_subspace: 64,
            block_buffer: 3,
            include_antisym_exchange: false,
        }
    }

    #[test]
    fn a_hidden_rpa_branch_is_checked_before_certifying_the_lowest_frequency() {
        let gaps: [f64; 5] = [0.15, 0.18, 0.22, 0.24, 0.5];
        let mut options = engine(1);
        options.tolerance = 1.0e-12;
        options.max_iterations = 1;
        for squared in [0.05_f64.powi(2), -0.05_f64.powi(2)] {
            // The uncoupled first four pairs form an invariant initial
            // subspace. Only the highest-gap pair has a kernel correction.
            let last_kernel = (squared / gaps[4] - gaps[4]) / 2.0;
            let mut coupling = |vector: &[f64]| {
                let mut out = vec![0.0; 5];
                out[4] = last_kernel * vector[4];
                Ok(out)
            };
            let result = casida_hermitian_driver(&gaps, &mut coupling, &options);
            if squared > 0.0 {
                let solution = result.unwrap();
                let reference = gaps[..4].iter().map(|gap| gap.powi(2))
                    .chain(std::iter::once(squared)).fold(f64::INFINITY, f64::min).sqrt();
                assert!((solution.roots[0].omega - reference).abs() < 1.0e-15);
                assert!(solution.max_residual < 1.0e-12);
                assert!(solution.matvec_count >= gaps.len());
                eprintln!("hidden Casida root {:.15e} Eh, residual {:.3e}, applications {}",
                    solution.roots[0].omega, solution.max_residual, solution.matvec_count);
            } else {
                assert!(matches!(result, Err(GxtbError::InvalidInput(message)) if message.contains("RPA instability")));
            }
        }
    }

    /// Davidson-RPA vs dense diagonalization of Ω, plus `ω_RPA ≤ ω_TDA` for
    /// the lowest root, both spin channels.
    #[test]
    fn rpa_matches_dense_and_lies_below_tda() {
        let (mut generated, options, propagator) = water_state();
        for spin in [TdSpin::Singlet, TdSpin::Triplet] {
            let space = OvSpace::from_propagator(&propagator);
            let dim = space.dim();
            // Dense Ω via the same coupling closure.
            let norb = propagator.num_orbitals();
            let sqrt_gaps: Vec<f64> = space.gaps.iter().map(|g| g.sqrt()).collect();
            let mut omega_dense = Matrix::zeros(dim, dim);
            for col in 0..dim {
                let mut z = vec![0.0; dim];
                z[col] = 1.0;
                let v: Vec<f64> = z.iter().zip(&sqrt_gaps).map(|(z, s)| z * s).collect();
                let amplitudes = space.unflatten(&v, norb);
                let density =
                    transition_density_from_amplitudes(&propagator, &amplitudes).expect("D");
                let kernel_ao = {
                    let state = &generated.electronic_state;
                    match spin {
                        TdSpin::Singlet => apply_singlet_kernel(
                            state,
                            &mut generated.scc_potential,
                            &options,
                            &density,
                        )
                        .expect("kernel"),
                        TdSpin::Triplet => {
                            apply_triplet_kernel(state, &generated.scc_potential, &density)
                                .expect("kernel")
                        }
                    }
                };
                let coupling =
                    space.flatten(&project_occ_virt(&propagator, &kernel_ao).expect("proj"));
                for row in 0..dim {
                    omega_dense[(row, col)] =
                        sqrt_gaps[row] * (space.gaps[row] * v[row] + 2.0 * coupling[row]);
                }
            }
            let identity = Matrix::identity(dim);
            let dense_eigen =
                generalized_symmetric_eigen(&omega_dense, &identity).expect("dense eigen");

            let (solution, _) = {
                let state = &generated.electronic_state;
                rpa_excitations_engine(
                    state,
                    &mut generated.scc_potential,
                    &options,
                    &propagator,
                    spin,
                    &engine(4),
                )
                .expect("rpa")
            };
            for (k, root) in solution.roots.iter().enumerate() {
                let dense_omega = dense_eigen.values[k].max(0.0).sqrt();
                let delta = (root.omega - dense_omega).abs();
                assert!(
                    delta < 1.0e-8,
                    "{spin:?} root {k}: davidson {} vs dense {}",
                    root.omega,
                    dense_omega
                );
            }
            // ω_RPA ≤ ω_TDA (lowest root).
            let tda_engine = engine(1);
            let (tda, _) = {
                let state = &generated.electronic_state;
                super::super::tda::tda_excitations_engine(
                    state,
                    &mut generated.scc_potential,
                    &options,
                    &propagator,
                    spin,
                    &tda_engine,
                )
                .expect("tda")
            };
            assert!(
                solution.roots[0].omega <= tda.eigenvalues[0] + 1.0e-10,
                "{spin:?}: RPA {} above TDA {}",
                solution.roots[0].omega,
                tda.eigenvalues[0]
            );
        }
    }

    /// The exact RPA identity: the sum-over-states polarizability from ALL
    /// singlet RPA roots equals the CPHF static polarizability — computed with
    /// the SAME (g-xTB field-coupling) dipole operator on both sides. The
    /// strongest end-to-end gate of the response stack.
    #[test]
    fn sos_rpa_polarizability_equals_cphf() {
        let (mut generated, options, propagator) = water_state();
        let space = OvSpace::from_propagator(&propagator);
        let dim = space.dim();
        // ALL roots via the engine (n_states = dim; the subspace spans the
        // full space, so Davidson terminates exactly).
        let (solution, _) = {
            let state = &generated.electronic_state;
            rpa_excitations_engine(
                state,
                &mut generated.scc_potential,
                &options,
                &propagator,
                TdSpin::Singlet,
                &engine(dim),
            )
            .expect("all RPA roots")
        };
        assert_eq!(solution.roots.len(), dim);
        // g-xTB dipole-operator ov blocks (−H'^κ).
        let density = generated.electronic_state.density.clone().expect("density");
        let field_ops = super::super::polarizability::field_coupling_operators(
            &mut generated.scc_potential,
            &density,
        )
        .expect("field ops");
        let mut mu_ov = Vec::with_capacity(3);
        for op in field_ops.iter() {
            let projected = project_occ_virt(&propagator, op).expect("proj");
            mu_ov.push(space.flatten(&projected));
        }
        let mut sos = [[0.0_f64; 3]; 3];
        for root in &solution.roots {
            let mut t = [0.0_f64; 3];
            for axis in 0..3 {
                let mut acc = 0.0;
                for k in 0..dim {
                    acc += root.xpy[k] * mu_ov[axis][k];
                }
                t[axis] = std::f64::consts::SQRT_2 * acc;
            }
            for k in 0..3 {
                for l in 0..3 {
                    sos[k][l] += 2.0 * t[k] * t[l] / root.omega;
                }
            }
        }
        let alpha = super::super::static_polarizability_from_state(&mut generated, &options)
            .expect("CPHF alpha");
        for k in 0..3 {
            for l in 0..3 {
                let delta = (sos[k][l] - alpha.tensor[k][l]).abs();
                assert!(
                    delta < 1.0e-6,
                    "SOS α[{k}][{l}] = {} vs CPHF {}",
                    sos[k][l],
                    alpha.tensor[k][l]
                );
            }
        }
    }
}
