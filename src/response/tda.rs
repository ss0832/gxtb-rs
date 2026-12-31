// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Closed-shell TDA excitations: the matrix-free `A·X` sigma vector on the
//! spin-adapted kernels of `super::kernel`, solved with the block Davidson
//! of [`super::davidson`]. Conventions: `THEORY.md` §1–§4.

use crate::calculator::ElectronicState;
use crate::error::{GxtbError, Result};
use crate::hessian::cpscf::OccVirtResponsePropagator;
use crate::integrals::{GeneratedSccPotential, GeneratedScfOptions};
use crate::matrix::Matrix;

use super::metric_davidson::{MetricControls, MetricProblem};
use super::davidson::{DavidsonOptions, DavidsonResult, davidson_lowest};
use super::kernel::{
    AntisymmetricExchange, apply_singlet_kernel, apply_triplet_kernel, project_occ_virt,
    transition_density_from_amplitudes,
};
use super::{TdSpin, TdaEngineOptions};

/// The occ→virt excitation space of a closed-shell reference: index maps
/// between the flat Davidson layout `k = i_pos · n_virt + a_pos` (THEORY.md
/// §1) and the `(a, i)` MO-pair block.
pub(crate) struct OvSpace {
    pub occupied: Vec<usize>,
    pub virtuals: Vec<usize>,
    pub gaps: Vec<f64>,
}

impl OvSpace {
    pub(crate) fn from_propagator(propagator: &OccVirtResponsePropagator) -> Self {
        let occupied = propagator.occupied_indices();
        let virtuals = propagator.virtual_indices();
        let mut gaps = Vec::with_capacity(occupied.len() * virtuals.len());
        for &i in &occupied {
            for &a in &virtuals {
                gaps.push(propagator.orbital_energies[a] - propagator.orbital_energies[i]);
            }
        }
        Self {
            occupied,
            virtuals,
            gaps,
        }
    }

    pub(crate) fn dim(&self) -> usize {
        self.occupied.len() * self.virtuals.len()
    }

    /// Flat vector → `(a, i)` amplitude block (`norb × norb`, ov block only).
    pub(crate) fn unflatten(&self, flat: &[f64], norb: usize) -> Matrix {
        let mut amplitudes = Matrix::zeros(norb, norb);
        let mut k = 0;
        for &i in &self.occupied {
            for &a in &self.virtuals {
                amplitudes[(a, i)] = flat[k];
                k += 1;
            }
        }
        amplitudes
    }

    /// `(a, i)` amplitude block → flat vector.
    pub(crate) fn flatten(&self, amplitudes: &Matrix) -> Vec<f64> {
        let mut flat = Vec::with_capacity(self.dim());
        for &i in &self.occupied {
            for &a in &self.virtuals {
                flat.push(amplitudes[(a, i)]);
            }
        }
        flat
    }
}

/// `σ += P_ov[2·F[D_a]]` of one spin channel (`super::kernel`): the half of
/// the electron–hole attraction that the symmetric kernel leaves out of the
/// Tamm–Dancoff matrix. `A − B` holds the same image twice.
pub(crate) fn add_antisymmetric_exchange(
    exchange: &AntisymmetricExchange,
    potential: &GeneratedSccPotential,
    propagator: &OccVirtResponsePropagator,
    space: &OvSpace,
    flat: &[f64],
    scale: f64,
    sigma: &mut [f64],
) -> Result<()> {
    let amplitudes = space.unflatten(flat, propagator.num_orbitals());
    let density = transition_density_from_amplitudes(propagator, &amplitudes)?;
    let image = project_occ_virt(propagator, &exchange.apply(potential, &density)?)?;
    for (value, image) in sigma.iter_mut().zip(space.flatten(&image)) {
        *value += scale * image;
    }
    Ok(())
}

/// One TDA sigma application: `σ = Δε·X + P_ov[𝒦^{S/T}[D(X)]]`, with the
/// antisymmetric exchange when it is given.
#[allow(clippy::too_many_arguments)]
pub(crate) fn tda_sigma(
    state: &ElectronicState,
    potential: &mut GeneratedSccPotential,
    options: &GeneratedScfOptions,
    propagator: &OccVirtResponsePropagator,
    space: &OvSpace,
    spin: TdSpin,
    antisymmetric: Option<&AntisymmetricExchange>,
    flat: &[f64],
) -> Result<Vec<f64>> {
    let norb = propagator.num_orbitals();
    let amplitudes = space.unflatten(flat, norb);
    let density = transition_density_from_amplitudes(propagator, &amplitudes)?;
    let kernel_ao = match spin {
        TdSpin::Singlet => apply_singlet_kernel(state, potential, options, &density)?,
        TdSpin::Triplet => apply_triplet_kernel(state, potential, &density)?,
    };
    let coupling = project_occ_virt(propagator, &kernel_ao)?;
    let mut sigma = space.flatten(&coupling);
    for (value, (x, gap)) in sigma.iter_mut().zip(flat.iter().zip(space.gaps.iter())) {
        *value += gap * x;
    }
    if let Some(exchange) = antisymmetric {
        add_antisymmetric_exchange(
            exchange, potential, propagator, space, flat, 1.0, &mut sigma,
        )?;
    }
    Ok(sigma)
}

/// The lowest roots of a Tamm–Dancoff matrix with the solver that also looks
/// for low roots of a symmetry that no low orbital pair has. An attraction of
/// the size of the orbital energy differences reorders the states, so such
/// roots are common there.
pub(crate) fn all_symmetry_tda_roots(
    what: &str,
    gaps: &[f64],
    matvec: impl FnMut(&[f64]) -> Result<Vec<f64>>,
    engine: &TdaEngineOptions,
) -> Result<DavidsonResult> {
    if gaps.is_empty() {
        return Err(GxtbError::InvalidInput(format!(
            "{what}: empty occupied-virtual excitation space"
        )));
    }
    let solution = MetricProblem {
        what,
        diagonal: gaps,
        weight: &vec![1.0; gaps.len()],
        even: matvec,
        metric: None::<fn(&[f64]) -> Result<Vec<f64>>>,
    }
    .solve(MetricControls {
        n_states: engine.n_states,
        buffer: engine.block_buffer,
        tolerance: engine.tolerance,
        max_iterations: engine.max_iterations,
        max_subspace: engine.max_subspace,
    })?;
    let max_residual = solution
        .roots
        .iter()
        .map(|root| root.residual)
        .fold(0.0, f64::max);
    Ok(DavidsonResult {
        eigenvalues: solution.roots.iter().map(|root| root.value).collect(),
        eigenvectors: solution
            .roots
            .into_iter()
            .map(|root| root.vector.vector)
            .collect(),
        iterations: solution.iterations,
        max_residual,
        converged: true,
        matvec_count: solution.applications,
    })
}

/// The lowest roots of a Tamm–Dancoff matrix from its action. `gaps` is its
/// diagonal without the interaction: it orders the starting vectors and
/// preconditions the residuals. `what` names the method in errors.
fn lowest_tda_roots(
    what: &str,
    gaps: &[f64],
    matvec: &mut impl FnMut(&[f64]) -> Result<Vec<f64>>,
    engine: &TdaEngineOptions,
) -> Result<DavidsonResult> {
    let dim = gaps.len();
    if dim == 0 {
        return Err(GxtbError::InvalidInput(format!(
            "{what}: empty occupied-virtual excitation space"
        )));
    }
    let n_states = engine.n_states.min(dim);
    let block = (n_states + engine.block_buffer).min(dim);

    // Guesses: unit vectors on the smallest orbital-energy gaps.
    let mut order: Vec<usize> = (0..dim).collect();
    order.sort_by(|&p, &q| gaps[p].partial_cmp(&gaps[q]).expect("finite orbital gaps"));
    let guess: Vec<Vec<f64>> = order[..block]
        .iter()
        .map(|&k| {
            let mut v = vec![0.0; dim];
            v[k] = 1.0;
            v
        })
        .collect();
    let mut preconditioner = |residual: &[f64], theta: f64| -> Vec<f64> {
        residual
            .iter()
            .enumerate()
            .map(|(k, &value)| {
                let denom = gaps[k] - theta;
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
    let result = davidson_lowest(dim, matvec, &mut preconditioner, guess, &davidson_options)?;
    if !result.converged {
        return Err(GxtbError::InvalidInput(format!(
            "{what} Davidson did not converge: residual {:.3e} after {} iterations",
            result.max_residual, result.iterations
        )));
    }
    Ok(result)
}

/// Solve the closed-shell TDA eigenproblem for the lowest states. Returns the
/// Davidson result together with the space/propagator the caller needs for
/// properties (transition moments, dominant amplitudes).
pub(crate) fn tda_excitations_engine(
    state: &ElectronicState,
    potential: &mut GeneratedSccPotential,
    options: &GeneratedScfOptions,
    propagator: &OccVirtResponsePropagator,
    spin: TdSpin,
    engine: &TdaEngineOptions,
) -> Result<(DavidsonResult, OvSpace)> {
    let space = OvSpace::from_propagator(propagator);
    let antisymmetric = if engine.include_antisym_exchange {
        AntisymmetricExchange::new(state, potential, options)?
    } else {
        None
    };
    let mut matvec = |flat: &[f64]| -> Result<Vec<f64>> {
        tda_sigma(
            state,
            potential,
            options,
            propagator,
            &space,
            spin,
            antisymmetric.as_ref(),
            flat,
        )
    };
    let result = if antisymmetric.is_some() {
        all_symmetry_tda_roots("TDA", &space.gaps, matvec, engine)?
    } else {
        lowest_tda_roots("TDA", &space.gaps, &mut matvec, engine)?
    };
    Ok((result, space))
}

/// One spin-TDA sigma application for an UNRESTRICTED reference:
/// `σ^σ = Δε^σ·X^σ + P_ov^σ[ K^σ[Sym(D_α), Sym(D_β)] ]` with the full
/// spin-coupled UCPHF kernel (charge channels at the total density, per-spin
/// exchange, W-spin magnetization). Flat layout: alpha block then beta block.
#[allow(clippy::too_many_arguments)]
pub(crate) fn tda_sigma_uhf(
    state: &ElectronicState,
    potential: &mut GeneratedSccPotential,
    options: &GeneratedScfOptions,
    system: &crate::hessian::cpscf_uhf::UcphfSystem,
    alpha_space: &OvSpace,
    beta_space: &OvSpace,
    base_alpha: &Matrix,
    base_beta: &Matrix,
    antisymmetric: Option<&AntisymmetricExchange>,
    flat: &[f64],
) -> Result<Vec<f64>> {
    use super::kernel::split_symmetric_antisymmetric;
    let (alpha_flat, beta_flat) = flat.split_at(alpha_space.dim());
    let norb_alpha = system.alpha.num_orbitals();
    let norb_beta = system.beta.num_orbitals();
    let x_alpha = alpha_space.unflatten(alpha_flat, norb_alpha);
    let x_beta = beta_space.unflatten(beta_flat, norb_beta);
    let d_alpha = transition_density_from_amplitudes(&system.alpha, &x_alpha)?;
    let d_beta = transition_density_from_amplitudes(&system.beta, &x_beta)?;
    let (d_alpha_sym, _) = split_symmetric_antisymmetric(&d_alpha);
    let (d_beta_sym, _) = split_symmetric_antisymmetric(&d_beta);
    let (k_alpha, k_beta) = crate::hessian::cpscf_uhf::ucphf_analytic_kernel_apply(
        state,
        potential,
        options,
        base_alpha,
        base_beta,
        &d_alpha_sym,
        &d_beta_sym,
    )?;
    let coupling_alpha = project_occ_virt(&system.alpha, &k_alpha)?;
    let coupling_beta = project_occ_virt(&system.beta, &k_beta)?;
    let mut sigma = alpha_space.flatten(&coupling_alpha);
    sigma.extend(beta_space.flatten(&coupling_beta));
    for (value, (x, gap)) in sigma.iter_mut().zip(
        flat.iter()
            .zip(alpha_space.gaps.iter().chain(beta_space.gaps.iter())),
    ) {
        *value += gap * x;
    }
    if let Some(exchange) = antisymmetric {
        let (alpha, beta) = sigma.split_at_mut(alpha_space.dim());
        for (propagator, space, flat, sigma) in [
            (&system.alpha, alpha_space, alpha_flat, alpha),
            (&system.beta, beta_space, beta_flat, beta),
        ] {
            add_antisymmetric_exchange(exchange, potential, propagator, space, flat, 1.0, sigma)?;
        }
    }
    Ok(sigma)
}

/// Solve the unrestricted (UHF) TDA eigenproblem: spin-conserving
/// (`M_s`-preserving) excitations over the combined `α ⊕ β` occ→virt space.
pub(crate) fn tda_excitations_engine_uhf(
    state: &ElectronicState,
    potential: &mut GeneratedSccPotential,
    options: &GeneratedScfOptions,
    system: &crate::hessian::cpscf_uhf::UcphfSystem,
    base_alpha: &Matrix,
    base_beta: &Matrix,
    engine: &TdaEngineOptions,
) -> Result<(DavidsonResult, OvSpace, OvSpace)> {
    let alpha_space = OvSpace::from_propagator(&system.alpha);
    let beta_space = OvSpace::from_propagator(&system.beta);
    let mut gaps = alpha_space.gaps.clone();
    gaps.extend_from_slice(&beta_space.gaps);
    let antisymmetric = if engine.include_antisym_exchange {
        AntisymmetricExchange::new(state, potential, options)?
    } else {
        None
    };
    let mut matvec = |flat: &[f64]| -> Result<Vec<f64>> {
        tda_sigma_uhf(
            state,
            potential,
            options,
            system,
            &alpha_space,
            &beta_space,
            base_alpha,
            base_beta,
            antisymmetric.as_ref(),
            flat,
        )
    };
    let result = if antisymmetric.is_some() {
        all_symmetry_tda_roots("UHF-TDA", &gaps, matvec, engine)?
    } else {
        lowest_tda_roots("UHF-TDA", &gaps, &mut matvec, engine)?
    };
    Ok((result, alpha_space, beta_space))
}

/// Dense TDA matrix (matvec on every unit vector) — the small-system
/// validation reference for the Davidson path (test-only).
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn dense_tda_matrix(
    state: &ElectronicState,
    potential: &mut GeneratedSccPotential,
    options: &GeneratedScfOptions,
    propagator: &OccVirtResponsePropagator,
    space: &OvSpace,
    spin: TdSpin,
    antisymmetric: Option<&AntisymmetricExchange>,
) -> Result<Matrix> {
    let dim = space.dim();
    let mut a = Matrix::zeros(dim, dim);
    for col in 0..dim {
        let mut unit = vec![0.0; dim];
        unit[col] = 1.0;
        let sigma = tda_sigma(
            state,
            potential,
            options,
            propagator,
            space,
            spin,
            antisymmetric,
            &unit,
        )?;
        for (row, value) in sigma.into_iter().enumerate() {
            a[(row, col)] = value;
        }
    }
    Ok(a)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::calculator::GxtbCalculator;
    use crate::hessian::cpscf_uhf::UcphfSystem;
    use crate::molecule::{Atom, Molecule};
    use crate::parameters::ParameterStore;
    use crate::scf::generalized_symmetric_eigen;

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

    /// Davidson vs explicit dense diagonalization of the SAME sigma operator,
    /// plus the symmetry of the dense A matrix (the ov-space image of the
    /// kernel pair symmetry) — for both spin channels.
    #[test]
    fn davidson_matches_dense_diagonalization() {
        let calculator =
            GxtbCalculator::new(ParameterStore::from_path("data/parameters").expect("parameters"));
        let mut options = crate::integrals::GeneratedScfOptions::default();
        options.include_derivative_buffers = false;
        let mut generated = calculator
            .generate_scf_state(&water(), options.clone())
            .expect("water SCF");
        let fock = generated
            .electronic_state
            .fock
            .clone()
            .expect("converged Fock");
        let overlap = generated.electronic_state.overlap.clone().expect("overlap");
        let electrons = generated
            .electronic_state
            .electron_count
            .expect("electron count");
        let propagator =
            OccVirtResponsePropagator::from_converged_restricted(&fock, &overlap, electrons)
                .expect("propagator");
        for spin in [super::super::TdSpin::Singlet, super::super::TdSpin::Triplet] {
            let space = OvSpace::from_propagator(&propagator);
            let dense = {
                let state = &generated.electronic_state;
                dense_tda_matrix(
                    state,
                    &mut generated.scc_potential,
                    &options,
                    &propagator,
                    &space,
                    spin,
                    None,
                )
                .expect("dense A")
            };
            let dim = space.dim();
            let mut asymmetry = 0.0_f64;
            for r in 0..dim {
                for c in 0..dim {
                    asymmetry = asymmetry.max((dense[(r, c)] - dense[(c, r)]).abs());
                }
            }
            assert!(
                asymmetry < 1.0e-10,
                "{spin:?} dense A asymmetry {asymmetry:e}"
            );
            let identity = Matrix::identity(dim);
            let reference = generalized_symmetric_eigen(&dense, &identity).expect("dense eigen");
            let engine = super::super::TdaEngineOptions {
                n_states: 5,
                tolerance: 1.0e-9,
                max_iterations: 200,
                max_subspace: 60,
                block_buffer: 3,
                include_antisym_exchange: false,
            };
            let (davidson, _) = {
                let state = &generated.electronic_state;
                tda_excitations_engine(
                    state,
                    &mut generated.scc_potential,
                    &options,
                    &propagator,
                    spin,
                    &engine,
                )
                .expect("davidson")
            };
            for k in 0..engine.n_states {
                let delta = (davidson.eigenvalues[k] - reference.values[k]).abs();
                assert!(
                    delta < 1.0e-8,
                    "{spin:?} root {k}: davidson {} vs dense {}",
                    davidson.eigenvalues[k],
                    reference.values[k]
                );
            }
        }
    }

    /// A CLOSED-SHELL reference run through the UHF-TDA engine (α = β blocks
    /// built from the restricted Fock/density) must reproduce the UNION of the
    /// restricted singlet and triplet spectra — the strongest cross-check of
    /// the spin-coupled kernel wiring and the spin-adaptation factors.
    #[test]
    fn uhf_engine_on_closed_shell_reproduces_singlet_triplet_union() {
        let calculator =
            GxtbCalculator::new(ParameterStore::from_path("data/parameters").expect("parameters"));
        let mut options = crate::integrals::GeneratedScfOptions::default();
        options.include_derivative_buffers = false;
        let mut generated = calculator
            .generate_scf_state(&water(), options.clone())
            .expect("water SCF");
        let fock = generated
            .electronic_state
            .fock
            .clone()
            .expect("converged Fock");
        let overlap = generated.electronic_state.overlap.clone().expect("overlap");
        let electrons = generated
            .electronic_state
            .electron_count
            .expect("electron count");
        let density = generated
            .electronic_state
            .density
            .clone()
            .expect("converged density");
        let propagator =
            OccVirtResponsePropagator::from_converged_restricted(&fock, &overlap, electrons)
                .expect("propagator");

        // Restricted references: FULL dense spectra of both spin channels.
        let mut restricted_union = Vec::new();
        for spin in [super::super::TdSpin::Singlet, super::super::TdSpin::Triplet] {
            let space = OvSpace::from_propagator(&propagator);
            let dense = {
                let state = &generated.electronic_state;
                dense_tda_matrix(
                    state,
                    &mut generated.scc_potential,
                    &options,
                    &propagator,
                    &space,
                    spin,
                    None,
                )
                .expect("dense A")
            };
            let identity = Matrix::identity(space.dim());
            let eigen = generalized_symmetric_eigen(&dense, &identity).expect("dense eigen");
            restricted_union.extend(eigen.values);
        }
        restricted_union.sort_by(|p, q| p.partial_cmp(q).expect("finite"));

        // UHF engine on the SAME closed-shell state.
        let half = density.scaled(0.5);
        let system =
            UcphfSystem::from_converged(&fock, &fock, &overlap, electrons / 2, electrons / 2)
                .expect("ucphf system");
        let engine = super::super::TdaEngineOptions {
            n_states: 6,
            tolerance: 1.0e-9,
            max_iterations: 300,
            max_subspace: 64,
            block_buffer: 4,
            include_antisym_exchange: false,
        };
        let (davidson, _, _) = {
            let state = &generated.electronic_state;
            tda_excitations_engine_uhf(
                state,
                &mut generated.scc_potential,
                &options,
                &system,
                &half,
                &half,
                &engine,
            )
            .expect("uhf davidson")
        };
        for k in 0..engine.n_states {
            let delta = (davidson.eigenvalues[k] - restricted_union[k]).abs();
            assert!(
                delta < 1.0e-7,
                "union root {k}: UHF {} vs restricted union {}",
                davidson.eigenvalues[k],
                restricted_union[k]
            );
        }
    }

    /// Open-shell (CH3 doublet) UHF-TDA: Davidson vs the dense spin-coupled
    /// operator, and symmetry of the dense matrix.
    #[test]
    fn uhf_davidson_matches_dense_on_radical() {
        let calculator =
            GxtbCalculator::new(ParameterStore::from_path("data/parameters").expect("parameters"));
        let mut options = crate::integrals::GeneratedScfOptions::default();
        options.include_derivative_buffers = false;
        let molecule = Molecule::with_charge_and_multiplicity(
            vec![
                Atom {
                    atomic_number: 6,
                    position: [0.02, -0.01, 0.06],
                },
                Atom {
                    atomic_number: 1,
                    position: [2.05, 0.11, -0.04],
                },
                Atom {
                    atomic_number: 1,
                    position: [-1.00, 1.76, 0.02],
                },
                Atom {
                    atomic_number: 1,
                    position: [-1.06, -1.73, -0.01],
                },
            ],
            0,
            2,
        )
        .expect("CH3 radical");
        let mut generated = calculator
            .generate_scf_state(&molecule, options.clone())
            .expect("CH3 SCF");
        let (alpha_fock, beta_fock, overlap, na, nb, base_alpha, base_beta) = {
            let state = &generated.electronic_state;
            (
                state.alpha_fock.clone().expect("alpha Fock"),
                state.beta_fock.clone().expect("beta Fock"),
                state.overlap.clone().expect("overlap"),
                state.alpha_electron_count.expect("alpha electrons"),
                state.beta_electron_count.expect("beta electrons"),
                state.alpha_density.clone().expect("alpha density"),
                state.beta_density.clone().expect("beta density"),
            )
        };
        let system =
            UcphfSystem::from_converged(&alpha_fock, &beta_fock, &overlap, na, nb).expect("system");
        let alpha_space = OvSpace::from_propagator(&system.alpha);
        let beta_space = OvSpace::from_propagator(&system.beta);
        let dim = alpha_space.dim() + beta_space.dim();
        let mut dense = Matrix::zeros(dim, dim);
        for col in 0..dim {
            let mut unit = vec![0.0; dim];
            unit[col] = 1.0;
            let sigma = {
                let state = &generated.electronic_state;
                tda_sigma_uhf(
                    state,
                    &mut generated.scc_potential,
                    &options,
                    &system,
                    &alpha_space,
                    &beta_space,
                    &base_alpha,
                    &base_beta,
                    None,
                    &unit,
                )
                .expect("uhf sigma")
            };
            for (row, value) in sigma.into_iter().enumerate() {
                dense[(row, col)] = value;
            }
        }
        let mut asymmetry = 0.0_f64;
        for r in 0..dim {
            for c in 0..dim {
                asymmetry = asymmetry.max((dense[(r, c)] - dense[(c, r)]).abs());
            }
        }
        assert!(asymmetry < 1.0e-10, "dense UHF A asymmetry {asymmetry:e}");
        let identity = Matrix::identity(dim);
        let reference = generalized_symmetric_eigen(&dense, &identity).expect("dense eigen");
        let engine = super::super::TdaEngineOptions {
            n_states: 5,
            tolerance: 1.0e-9,
            max_iterations: 300,
            max_subspace: 64,
            block_buffer: 3,
            include_antisym_exchange: false,
        };
        let (davidson, _, _) = {
            let state = &generated.electronic_state;
            tda_excitations_engine_uhf(
                state,
                &mut generated.scc_potential,
                &options,
                &system,
                &base_alpha,
                &base_beta,
                &engine,
            )
            .expect("uhf davidson")
        };
        for k in 0..engine.n_states {
            let delta = (davidson.eigenvalues[k] - reference.values[k]).abs();
            assert!(
                delta < 1.0e-8,
                "root {k}: davidson {} vs dense {}",
                davidson.eigenvalues[k],
                reference.values[k]
            );
        }
    }
}
