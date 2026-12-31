// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! The analytic nuclear Hessians of the ROKS reference and of an MRSF state
//! (theory §31.10, the ROKS/MRSF Hessians).
//!
//! **The ROKS Hessian** (the reference's own, and the orbital legs every MRSF
//! Hessian term reads). With `C(R) = C(1 + Δ(R))` to first order, `Δ^b =
//! −½S̃^{(b)} + K(κ^b)`, `S̃^{(b)} = CᵀS^{(b)}C`, and `κ^b` the non-redundant
//! rotation that keeps the ROKS gradient zero,
//!
//! ```text
//!   H κ^b = −g^{(b)},     g^{(b)}_pq = G^b_pq − G^b_qp,
//!   G^b = Σ_σ 2 [ Cᵀ F^{σ(b)} C + ΔᵀF̃^σ + F̃^σΔ + Cᵀ𝒦^σ[C(Δf^σ + f^σΔᵀ)Cᵀ]C ] f^σ   (Δ = −½S̃^{(b)})
//! ```
//!
//! (`H` the exact ROKS orbital Hessian, `F^{σ(b)} = ∂F^σ/∂R_b|_P`, `𝒦` the
//! exact UCPHF kernel at the ROKS point). The gradient is `∂E/∂R_a|_P −
//! ⟨W, S^{(a)}⟩` with `W = C·½(ε + εᵀ)·Cᵀ`, `ε = Σ_σ F̃^σ f^σ`; its total
//! derivative along `R_b` is
//!
//! ```text
//!   H_ab = L_ab + Σ_σ ⟨F^{σ(a)}, P^{σ(b)}⟩ − ⟨W^{(b)}, S^{(a)}⟩
//!   P^{σ(b)} = C(Δ^b f^σ + f^σ Δ^{bᵀ})Cᵀ
//!   W^{(b)}  = C[Δ^b s(ε) + s(ε)Δ^{bᵀ} + s(ε^{(b)})]Cᵀ,   s(M) = ½(M + Mᵀ)
//!   ε^{(b)}  = Σ_σ [Cᵀ(F^{σ(b)} + 𝒦^σ[P^{(b)}])C + Δ^{bᵀ}F̃^σ + F̃^σΔ^b] f^σ
//! ```
//!
//! with `L_ab = ∂²E/∂R_a∂R_b|_P − ⟨W, S^{(ab)}⟩` the frozen-(P, W) Hessian of
//! production ([`crate::hessian::frozen_total::frozen_density_hessian`]) at the
//! ROKS densities and the ROKS `W`. `W` is invariant under the redundant
//! rotations, so the gauge of `κ^b` inside the blocks does not enter. The
//! matrix is NOT symmetrized: its permutation asymmetry is measured and
//! reported, and the gates assert it.

use crate::error::{GxtbError, Result};
use crate::integrals::roks::thermal::{ThermalResponse, pcg};
use crate::matrix::Matrix;

/// The ROKS analytic Hessian and the first-order orbital legs it solved.
#[derive(Clone, Debug)]
pub struct RoksHessian {
    /// `d²E_ROKS/dR_a dR_b` (Eh/bohr²), `3N × 3N`, row = the Hellmann–Feynman
    /// index `a`, column = the response index `b`; not symmetrized.
    pub matrix: Matrix,
    /// The frozen-(P, W) part `L_ab` alone.
    pub frozen: Matrix,
    /// `max |H − Hᵀ|` of [`Self::matrix`].
    pub asymmetry: f64,
    /// `E_ROKS` total (Eh) and the analytic gradient it is the Jacobian of.
    pub energy_total: f64,
    pub gradient: Vec<[f64; 3]>,
    /// The worst orbital-response residual `max |Hκ^b + g^{(b)}|`.
    pub max_residual: f64,
    /// Dipole moment, static polarizability and atomic polar tensors of the
    /// same reference; `None` for a cell.
    pub electric: Option<crate::response::apt::ElectricResponse>,
}

/// The per-coordinate first-order ROKS legs (MO basis unless stated).
pub(crate) struct RoksLegs {
    /// `Δ^b = −½S̃^{(b)} + K(κ^b)`.
    pub(crate) delta: Vec<Matrix>,
    /// `P^{σ(b)}` (AO).
    pub(crate) density: Vec<[Matrix; 2]>,
    /// `F^{σ(b)} + 𝒦^σ[P^{(b)}]` (AO): the total first derivative of the
    /// Fock at the moving orbitals, in the AO basis.
    pub(crate) fock_total: Vec<[Matrix; 2]>,
}

/// The first-order response beside the legs: what the reference Hessian
/// contracts and the gradient and MRSF routes do not read.
pub(crate) struct RoksFirstOrder {
    /// `F^{σ(a)}|_P` (AO).
    fock_explicit: Vec<[Matrix; 2]>,
    /// `W^{(b)}` (AO).
    weighted: Vec<Matrix>,
    max_residual: f64,
    /// The total density along a uniform field in `x`, `y`, `z`, on request.
    pub(crate) field_density: Vec<Matrix>,
}

/// `X f` with `f` a diagonal.
fn times_diagonal(x: &Matrix, f: &[f64]) -> Matrix {
    let mut out = x.clone();
    for p in 0..x.nrows() {
        for q in 0..x.ncols() {
            out[(p, q)] *= f[q];
        }
    }
    out
}

/// `½(M + Mᵀ)`.
fn half_sum(m: &Matrix) -> Result<Matrix> {
    let mut out = m.clone();
    out.add_assign(&m.transpose())?;
    Ok(out.scaled(0.5))
}

fn frobenius(a: &Matrix, b: &Matrix) -> f64 {
    a.data().iter().zip(b.data()).map(|(x, y)| x * y).sum()
}

/// `C(Δf + fΔᵀ + diag φ)Cᵀ`: the first-order density of the orbital variation
/// `CΔ` and the occupation variation `φ`.
fn orbital_density(c: &Matrix, delta: &Matrix, f: &[f64], phi: &[f64]) -> Result<Matrix> {
    let df = times_diagonal(delta, f);
    let mut mo = df.clone();
    mo.add_assign(&df.transpose())?;
    for (p, &value) in phi.iter().enumerate() {
        mo[(p, p)] += value;
    }
    c.mul(&mo)?.mul(&c.transpose())
}

/// PCG on the ROKS Hessian: `H x = b`.
pub(crate) fn roks_pcg(
    hessian: &mut crate::integrals::roks::RoksOrbitalHessian<'_>,
    b: &[f64],
    tolerance: f64,
    label: &str,
) -> Result<(Vec<f64>, usize, f64)> {
    let diagonal = hessian.diagonal();
    pcg(
        &mut |p: &[f64]| hessian.apply(p),
        &|_: &mut [f64]| {},
        &diagonal,
        b,
        tolerance,
        label,
    )
}

/// A converged ROKS point, as the Hessian reads it.
pub(crate) struct RoksStationaryPoint<'a> {
    /// The reference's own generated state (the kernel template).
    pub(crate) generated: &'a mut crate::integrals::GeneratedScfState,
    /// The generated state at the ROKS densities with the ROKS `W` (from
    /// [`crate::integrals::roks::roks_gradient_at_reference`]).
    pub(crate) refilled: &'a crate::integrals::GeneratedScfState,
    pub(crate) reference: &'a crate::integrals::RoksReference,
    /// The analytic gradient the Hessian is the Jacobian of.
    pub(crate) gradient: &'a crate::integrals::RoksGradient,
}

/// The sum of `matrices[k]` over `k ≡ b (mod period)`, for each `b`.
fn collective(matrices: &[Matrix], period: usize) -> Result<Vec<Matrix>> {
    let mut out = matrices[..period].to_vec();
    for (k, matrix) in matrices.iter().enumerate().skip(period) {
        out[k % period].add_assign(matrix)?;
    }
    Ok(out)
}

/// The first-order response of a converged ROKS reference to every nuclear
/// coordinate (theory §31.10, and §31.10a at `kT > 0`, where the occupations
/// respond beside the orbitals at fixed `N_σ`), and with `electric` to a
/// uniform electric field.
///
/// With `replicas > 1` the molecule is a torus of that many primitive cells
/// and a coordinate moves an atom in all of them at once. The response then
/// stays translation invariant, so a mode that breaks the translations does
/// not enter it even where the torus is unstable against that mode.
///
/// # Errors
/// An orbital response that does not converge; anything the Fock derivatives
/// or the kernel return.
pub(crate) fn roks_first_order_legs(
    calculator: &crate::calculator::GxtbCalculator,
    molecule: &crate::molecule::Molecule,
    options: &crate::integrals::GeneratedScfOptions,
    generated: &mut crate::integrals::GeneratedScfState,
    refilled: &crate::integrals::GeneratedScfState,
    reference: &crate::integrals::RoksReference,
    tolerance: f64,
    electric: bool,
    replicas: usize,
) -> Result<(RoksFirstOrder, RoksLegs)> {
    options.refuse_moving_shifts("the restricted open-shell geometry response")?;
    let c = reference.coefficients.clone();
    let ct = c.transpose();
    let n = c.ncols();
    let total = 3 * molecule.len();
    let ndof = total / replicas;
    let f = [
        reference.alpha_occupations.clone(),
        reference.beta_occupations.clone(),
    ];
    let mo_focks = [
        ct.mul(&reference.alpha_fock)?.mul(&c)?,
        ct.mul(&reference.beta_fock)?.mul(&c)?,
    ];
    let overlap_derivatives = refilled
        .electronic_state
        .overlap_derivatives
        .as_ref()
        .ok_or_else(|| GxtbError::InvalidInput("ROKS response: overlap derivatives".to_string()))?;
    let overlap_derivatives = collective(overlap_derivatives, ndof)?;

    // F^{σ(a)} for every coordinate.
    let mut fock_explicit: Vec<[Matrix; 2]> = {
        use rayon::prelude::*;
        let single = (0..total)
            .into_par_iter()
            .map(|coordinate| -> Result<[Matrix; 2]> {
                let (a, b) =
                    crate::hessian::fock_geometry::analytic_spin_fock_geometry_derivatives(
                        calculator,
                        molecule,
                        options,
                        refilled,
                        &reference.alpha_density,
                        &reference.beta_density,
                        coordinate,
                    )?;
                Ok([a, b])
            })
            .collect::<Result<Vec<[Matrix; 2]>>>()?;
        let (alpha, beta): (Vec<Matrix>, Vec<Matrix>) =
            single.into_iter().map(|[a, b]| (a, b)).unzip();
        collective(&alpha, ndof)?
            .into_iter()
            .zip(collective(&beta, ndof)?)
            .map(|(a, b)| [a, b])
            .collect()
    };
    if electric {
        for axis in 0..3 {
            let mut direction = [0.0; 3];
            direction[axis] = 1.0;
            let h = generated.scc_potential.field_coupling_fock(direction)?;
            fock_explicit.push([h.clone(), h]);
        }
    }
    let fixed_metric = Matrix::zeros(n, n);
    let half_eps = half_sum(&reference.multipliers)?;

    let input = crate::integrals::roks::roks_scf_input(generated, reference)?;
    let mut hessian = crate::integrals::roks::RoksOrbitalHessian::new(
        &mut generated.scc_potential,
        &input,
        reference,
    )?;
    let pairs = hessian.pairs().to_vec();
    let thermal = (reference.kt > 0.0).then(|| ThermalResponse::new(&f, reference.kt, pairs.len()));
    let still = vec![0.0; n];
    let mut deltas = Vec::with_capacity(ndof);
    let mut densities = Vec::with_capacity(ndof);
    let mut weighted = Vec::with_capacity(ndof);
    let mut fock_total = Vec::with_capacity(ndof);
    let mut max_residual = 0.0_f64;
    for b in 0..fock_explicit.len() {
        let s_tilde = ct
            .mul(overlap_derivatives.get(b).unwrap_or(&fixed_metric))?
            .mul(&c)?;
        let metric = s_tilde.scaled(-0.5);
        // G^b along Δ = −½S̃^b plus the explicit Fock derivative.
        let metric_density = [
            orbital_density(&c, &metric, &f[0], &still)?,
            orbital_density(&c, &metric, &f[1], &still)?,
        ];
        let k_metric = hessian.kernel_images(&metric_density)?;
        let mut g_matrix = Matrix::zeros(n, n);
        let mut levels = [vec![0.0; n], vec![0.0; n]];
        for s in 0..2 {
            let mut varied = ct.mul(&fock_explicit[b][s])?.mul(&c)?;
            varied.add_assign(&metric.transpose().mul(&mo_focks[s])?)?;
            varied.add_assign(&mo_focks[s].mul(&metric)?)?;
            varied.add_assign(&ct.mul(&k_metric[s])?.mul(&c)?)?;
            for p in 0..n {
                levels[s][p] = -varied[(p, p)];
            }
            g_matrix.add_scaled_assign(&times_diagonal(&varied, &f[s]), 2.0)?;
        }
        let rhs: Vec<f64> = pairs
            .iter()
            .map(|&(p, q)| -(g_matrix[(p, q)] - g_matrix[(q, p)]))
            .collect();
        let (kappa, phi, residual) = match &thermal {
            Some(thermal) => {
                let diagonal = hessian.diagonal();
                thermal.solve(
                    &mut |t: &[f64], phi: [&[f64]; 2]| hessian.apply_joint(t, phi),
                    &diagonal,
                    &rhs,
                    &levels,
                    tolerance,
                )?
            }
            None => {
                let (kappa, _, _) =
                    roks_pcg(&mut hessian, &rhs, tolerance, "ROKS orbital response")?;
                let residual = hessian
                    .apply(&kappa)?
                    .iter()
                    .zip(rhs.iter())
                    .fold(0.0_f64, |m, (a, r)| m.max((a - r).abs()));
                (kappa, [still.clone(), still.clone()], residual)
            }
        };
        max_residual = max_residual.max(residual);
        let mut delta = metric;
        for (&(p, q), &value) in pairs.iter().zip(kappa.iter()) {
            delta[(p, q)] += value;
            delta[(q, p)] -= value;
        }
        let density = [
            orbital_density(&c, &delta, &f[0], &phi[0])?,
            orbital_density(&c, &delta, &f[1], &phi[1])?,
        ];
        let k_density = hessian.kernel_images(&density)?;
        let mut eps_b = Matrix::zeros(n, n);
        let mut totals = Vec::with_capacity(2);
        for s in 0..2 {
            let mut total = fock_explicit[b][s].clone();
            total.add_assign(&k_density[s])?;
            let mut varied = ct.mul(&total)?.mul(&c)?;
            varied.add_assign(&delta.transpose().mul(&mo_focks[s])?)?;
            varied.add_assign(&mo_focks[s].mul(&delta)?)?;
            eps_b.add_assign(&times_diagonal(&varied, &f[s]))?;
            eps_b.add_assign(&times_diagonal(&mo_focks[s], &phi[s]))?;
            totals.push(total);
        }
        let beta_total = totals.pop().expect("two spins");
        let alpha_total = totals.pop().expect("two spins");
        fock_total.push([alpha_total, beta_total]);
        let mut w_mo = delta.mul(&half_eps)?;
        w_mo.add_assign(&half_eps.mul(&delta.transpose())?)?;
        w_mo.add_assign(&half_sum(&eps_b)?)?;
        weighted.push(c.mul(&w_mo)?.mul(&ct)?);
        deltas.push(delta);
        densities.push(density);
    }
    let field_density = densities
        .split_off(ndof)
        .into_iter()
        .map(|[mut alpha, beta]| -> Result<Matrix> {
            alpha.add_assign(&beta)?;
            Ok(alpha)
        })
        .collect::<Result<_>>()?;
    fock_explicit.truncate(ndof);
    weighted.truncate(ndof);
    deltas.truncate(ndof);
    fock_total.truncate(ndof);
    Ok((
        RoksFirstOrder {
            fock_explicit,
            weighted,
            max_residual,
            field_density,
        },
        RoksLegs {
            delta: deltas,
            density: densities,
            fock_total,
        },
    ))
}

/// The ROKS analytic Hessian at a converged reference (theory §31.10), with
/// the legs the MRSF Hessian reuses. At `kT > 0` it is the Hessian of the
/// restricted Mermin free energy at fixed `N_α`, `N_β`. On a torus of
/// `replicas` primitive cells it is the Hessian per cell of the displacements
/// that repeat from cell to cell.
///
/// The options must describe a variational energy: the entries take the
/// restoring part of post-SCF CPCM-X apart.
///
/// # Errors
/// A frozen term without an analytic second derivative; an
/// orbital response that does not converge; anything the frozen Hessian, the
/// Fock derivatives or the kernel return.
pub(crate) fn roks_hessian_with_legs(
    calculator: &crate::calculator::GxtbCalculator,
    molecule: &crate::molecule::Molecule,
    options: &crate::integrals::GeneratedScfOptions,
    point: RoksStationaryPoint<'_>,
    tolerance: f64,
    replicas: usize,
) -> Result<(RoksHessian, RoksLegs)> {
    let RoksStationaryPoint {
        generated,
        refilled,
        reference,
        gradient,
    } = point;
    let ndof = 3 * molecule.len() / replicas;
    let scale = 1.0 / replicas as f64;
    // The frozen-(P, W) part at the ROKS densities and W.
    let frozen = crate::hessian::frozen_total::frozen_density_hessian(
        calculator,
        molecule,
        options,
        &refilled.electronic_state,
        1.0e-3,
    )?;
    if let Some((_, names)) = frozen.finite_difference_rows() {
        return Err(GxtbError::InvalidInput(format!(
            "ROKS Hessian: nonanalytic frozen terms: {}",
            names.join(", ")
        )));
    }
    // The split-exchange path is a diagnostic route: the open-shell exchange of
    // the production functional is the unified one, whose frozen part is wired.
    if let Some(term) = frozen
        .pending_terms()
        .find(|term| term.name != "MFX/BOCORR exchange (open-shell SPLIT path)")
    {
        return Err(GxtbError::InvalidInput(format!(
            "ROKS Hessian: the frozen part of {} has no analytic second derivative here",
            term.name
        )));
    }
    let electric = molecule.cell().is_none();
    let (first, legs) = roks_first_order_legs(
        calculator, molecule, options, generated, refilled, reference, tolerance, electric,
        replicas,
    )?;
    let electric = if electric {
        let nuclear = legs
            .density
            .iter()
            .map(|[alpha, beta]| {
                let mut total = alpha.clone();
                total.add_assign(beta)?;
                Ok(total)
            })
            .collect::<Result<Vec<Matrix>>>()?;
        Some(crate::response::apt::electric_response(
            calculator,
            molecule,
            options,
            refilled,
            &nuclear,
            &first.field_density,
        )?)
    } else {
        None
    };
    let overlap_derivatives = refilled
        .electronic_state
        .overlap_derivatives
        .as_ref()
        .ok_or_else(|| GxtbError::InvalidInput("ROKS Hessian: overlap derivatives".to_string()))?;
    let overlap_derivatives = collective(overlap_derivatives, ndof)?;
    let mut frozen_matrix = Matrix::zeros(ndof, ndof);
    for a in 0..frozen.matrix.nrows() {
        for b in 0..frozen.matrix.ncols() {
            frozen_matrix[(a % ndof, b % ndof)] += scale * frozen.matrix[(a, b)];
        }
    }
    let mut matrix = frozen_matrix.clone();
    for a in 0..ndof {
        for b in 0..ndof {
            matrix[(a, b)] += scale
                * (frobenius(&first.fock_explicit[a][0], &legs.density[b][0])
                    + frobenius(&first.fock_explicit[a][1], &legs.density[b][1])
                    - frobenius(&first.weighted[b], &overlap_derivatives[a]));
        }
    }
    let mut asymmetry = 0.0_f64;
    for a in 0..ndof {
        for b in 0..ndof {
            asymmetry = asymmetry.max((matrix[(a, b)] - matrix[(b, a)]).abs());
        }
    }
    Ok((
        RoksHessian {
            matrix,
            frozen: frozen_matrix,
            asymmetry,
            energy_total: gradient.energy_total,
            gradient: gradient.gradient.clone(),
            max_residual: first.max_residual,
            electric,
        },
        legs,
    ))
}

/// The ROKS analytic Hessian of `molecule` (theory §31.10; MRSF the ROKS/MRSF Hessians's
/// reference part): the ROKS reference, its gradient (the ROKS gradient) and the Hessian.
/// Molecules and Γ-point cells at `kT ≥ 0`, with or without a solvent, NN
/// shifts (held fixed) and, for a molecule, a uniform electric field. The
/// restoring part of a post-SCF CPCM-X Hessian is the derivative of the
/// self-consistent one in the strength of the free energy.
///
/// # Errors
/// A reference or an orbital
/// response that does not converge; anything the pieces return.
pub fn restricted_open_shell_hessian(
    calculator: &crate::calculator::GxtbCalculator,
    molecule: &crate::molecule::Molecule,
    options: &crate::integrals::GeneratedScfOptions,
    gradient_tolerance: f64,
) -> Result<RoksHessian> {
    if crate::solvation::cpcmx_post::requested(options) {
        return post_scf_solvated_hessian(calculator, molecule, options, gradient_tolerance);
    }
    let mut options = options.clone();
    options.include_derivative_buffers = true;
    options.derivative_streaming = false;
    options.need_hessian = true;
    let (mut generated, reference) = crate::integrals::restricted_open_shell_reference(
        calculator,
        molecule,
        &options,
        gradient_tolerance,
        crate::integrals::RoksDriver::Both,
    )?;
    if !reference.converged {
        return Err(GxtbError::InvalidInput(format!(
            "ROKS Hessian: the reference did not converge (max |g| {:.3e})",
            reference.gradient_max
        )));
    }
    let (gradient, refilled) =
        crate::integrals::roks::roks_gradient_at_reference(calculator, &generated, &reference)?;
    let (hessian, _) = roks_hessian_with_legs(
        calculator,
        molecule,
        &options,
        RoksStationaryPoint {
            generated: &mut generated,
            refilled: &refilled,
            reference: &reference,
            gradient: &gradient,
        },
        1.0e-10,
        1,
    )?;
    Ok(hessian)
}

/// The restoring part of the post-SCF CPCM-X ROKS Hessian: the matrix, row by
/// row, then the electric response.
fn restoring_hessian_slope(
    calculator: &crate::calculator::GxtbCalculator,
    molecule: &crate::molecule::Molecule,
    options: &crate::integrals::GeneratedScfOptions,
    gradient_tolerance: f64,
) -> Result<crate::solvation::restoring_strength::StrengthSlope> {
    crate::solvation::restoring_strength::slope(options, |options| {
        let hessian =
            restricted_open_shell_hessian(calculator, molecule, options, gradient_tolerance)?;
        let mut values = hessian.matrix.data().to_vec();
        if let Some(electric) = &hessian.electric {
            values.extend(electric.values());
        }
        Ok(values)
    })
}

fn largest_asymmetry(matrix: &Matrix) -> f64 {
    let n = matrix.nrows();
    let mut largest = 0.0_f64;
    for a in 0..n {
        for b in 0..a {
            largest = largest.max((matrix[(a, b)] - matrix[(b, a)]).abs());
        }
    }
    largest
}

fn post_scf_solvated_hessian(
    calculator: &crate::calculator::GxtbCalculator,
    molecule: &crate::molecule::Molecule,
    options: &crate::integrals::GeneratedScfOptions,
    gradient_tolerance: f64,
) -> Result<RoksHessian> {
    use crate::solvation::restoring_strength;
    let mut hessian = restricted_open_shell_hessian(
        calculator,
        molecule,
        &restoring_strength::conductor(options),
        gradient_tolerance,
    )?;
    let slope = restoring_hessian_slope(calculator, molecule, options, gradient_tolerance)?;
    let electric = hessian.electric.iter_mut().flat_map(|electric| electric.values_mut());
    restoring_strength::add_to(
        hessian.matrix.data_mut().iter_mut().chain(electric),
        &slope.values,
    );
    let mut buffered = options.clone();
    buffered.include_derivative_buffers = true;
    let (_, gradient) = crate::integrals::restricted_open_shell_gradient(
        calculator,
        molecule,
        &buffered,
        gradient_tolerance,
        crate::integrals::RoksDriver::Both,
    )?;
    hessian.asymmetry = largest_asymmetry(&hessian.matrix);
    hessian.energy_total = gradient.energy_total;
    hessian.gradient = gradient.gradient;
    crate::diagnostics::warning_sink::emit(&restoring_strength::note("ROKS Hessian", &slope));
    Ok(hessian)
}

/// The MRSF energy of post-SCF CPCM-X adds the free energy of the ROKS
/// density to the conductor's state energy, so its Hessian adds the restoring
/// part of the ROKS Hessian.
fn post_scf_solvated_mrsf_hessian(
    calculator: &crate::calculator::GxtbCalculator,
    molecule: &crate::molecule::Molecule,
    options: &crate::integrals::GeneratedScfOptions,
    request: &super::gradient::MrsfGradientRequest,
) -> Result<MrsfHessian> {
    use crate::solvation::restoring_strength;
    let mut hessian =
        mrsf_hessian(calculator, molecule, &restoring_strength::conductor(options), request)?;
    let reference = super::tda::mrsf_reference_molecule(molecule)?;
    let slope = restoring_hessian_slope(
        calculator,
        &reference,
        options,
        request.base.reference_tolerance,
    )?;
    for matrix in [&mut hessian.matrix, &mut hessian.reference] {
        restoring_strength::add_to(matrix.data_mut().iter_mut(), &slope.values);
    }
    let mut buffered = options.clone();
    buffered.include_derivative_buffers = true;
    let gradient = super::gradient::mrsf_gradient(calculator, molecule, &buffered, request)?;
    hessian.asymmetry = largest_asymmetry(&hessian.matrix);
    hessian.energy_total = gradient.energy_total;
    hessian.gradient = gradient.gradient;
    hessian.warnings.push(restoring_strength::note("ROKS Hessian", &slope));
    Ok(hessian)
}

// ---------------------------------------------------------------------------
// The MRSF state Hessian (theory §31.10)
// ---------------------------------------------------------------------------

type PairJet = crate::jet::Jet<3, 3, 20>;
type LegJet = crate::jet::Jet<1, 1, 2>;
type JetMat<J> = crate::response::strain_frozen::JetMat<J>;

/// One MRSF state's analytic Hessian (theory §31.10, the ROKS/MRSF Hessians).
#[derive(Clone, Debug)]
pub struct MrsfHessian {
    pub channel: super::tda::MrsfChannel,
    pub root: usize,
    /// `ω` (Eh) and `E_ROKS + ω` (total, Eh).
    pub omega: f64,
    pub energy_total: f64,
    /// `d²E_K/dR_a dR_b` (Eh/bohr²), `3N × 3N`, row = the Hellmann–Feynman
    /// index; NOT symmetrized.
    pub matrix: Matrix,
    /// The ROKS part and the `d²ω` part of [`Self::matrix`].
    pub reference: Matrix,
    pub excitation: Matrix,
    /// `max |H − Hᵀ|`.
    pub asymmetry: f64,
    /// The analytic gradient (the MRSF gradient) the Hessian is the Jacobian of.
    pub gradient: Vec<[f64; 3]>,
    /// `max_a |vᵀA^{[a]}v − dω/dR_a|` against the MRSF gradient: the first-order
    /// operator of the Hessian's amplitude legs, read through an independent
    /// route (the Jet frame, not the kernel-geometry adjoints).
    pub omega_gradient_mismatch: f64,
    /// `max_ab |H^{ROKS}_ab − (∂²E along the orbital path)|`: the ROKS
    /// Hessian of the legs against the second directional derivative of the
    /// frozen functional along the same orbital paths the `Φ` terms use.
    pub reference_route_mismatch: f64,
    /// `max |K_SF[T] − K_x[T; frame tables at t = 0]|` on the amplitude density
    /// (the Jet frame reproduces the kernel at its expansion point).
    pub kernel_frame_mismatch: f64,
    /// The distance to the nearest other root of the channel (Eh).
    pub gap: f64,
    /// The worst true relative residual of the amplitude responses `v^b`.
    pub amplitude_residual: f64,
    pub warnings: Vec<String>,
}

/// `a·b` for a Jet matrix `a` and a plain matrix `b`.
fn jet_times_matrix<const D: usize, const O: usize, const N: usize>(
    a: &JetMat<crate::jet::Jet<D, O, N>>,
    b: &Matrix,
) -> JetMat<crate::jet::Jet<D, O, N>> {
    let rows = a.len();
    let cols = b.ncols();
    let inner = b.nrows();
    let mut out = vec![vec![crate::jet::Jet::<D, O, N>::constant(0.0); cols]; rows];
    for i in 0..rows {
        for k in 0..inner {
            let aik = a[i][k];
            for j in 0..cols {
                let bkj = b[(k, j)];
                if bkj != 0.0 {
                    out[i][j] += aik * bkj;
                }
            }
        }
    }
    out
}

/// `x · yᵀ` for two Jet matrices.
fn jet_times_transpose<const D: usize, const O: usize, const N: usize>(
    x: &JetMat<crate::jet::Jet<D, O, N>>,
    y: &JetMat<crate::jet::Jet<D, O, N>>,
) -> JetMat<crate::jet::Jet<D, O, N>> {
    let rows = x.len();
    let cols = y.len();
    let mut out = vec![vec![crate::jet::Jet::<D, O, N>::constant(0.0); cols]; rows];
    for i in 0..rows {
        for j in 0..cols {
            let mut acc = crate::jet::Jet::<D, O, N>::constant(0.0);
            for (xa, ya) in x[i].iter().zip(y[j].iter()) {
                acc += *xa * *ya;
            }
            out[i][j] = acc;
        }
    }
    out
}

/// `C(t) M C(t)ᵀ`.
fn sandwich<const D: usize, const O: usize, const N: usize>(
    c: &JetMat<crate::jet::Jet<D, O, N>>,
    m: &Matrix,
) -> JetMat<crate::jet::Jet<D, O, N>> {
    jet_times_transpose(&jet_times_matrix(c, m), c)
}

fn jet_add<const D: usize, const O: usize, const N: usize>(
    a: &JetMat<crate::jet::Jet<D, O, N>>,
    b: &JetMat<crate::jet::Jet<D, O, N>>,
    scale: f64,
) -> JetMat<crate::jet::Jet<D, O, N>> {
    a.iter()
        .zip(b.iter())
        .map(|(ra, rb)| {
            ra.iter()
                .zip(rb.iter())
                .map(|(x, y)| *x + *y * scale)
                .collect()
        })
        .collect()
}

/// The unit Cartesian pattern of one coordinate.
fn unit_direction(nat: usize, coordinate: usize) -> crate::jet::seed::Direction {
    let mut pattern = vec![[0.0; 3]; nat];
    pattern[coordinate / 3][coordinate % 3] = 1.0;
    crate::jet::seed::Direction::Cartesian(pattern)
}

/// The TOTAL first derivative of the spin-flip kernel along one leg `T_a`:
/// `K^{[a]}[T] = RᵀK[T] + K[T]R + K[RT + TRᵀ] + (∂_t K)[T]`, where the first
/// three terms carry the orbital rotation `C → C(1 + tΔ^a) = (1 + tR)C`
/// (`R = CΔ^aCᵀS`) into the AO kernel, and the last is the explicit
/// geometry and reference-density derivative, expanded exactly in the stage
/// tables of a first-order Jet frame along `T_a`
/// (`kernel::kernel_leg_derivative`). With it (and the Fock derivative), the
/// MRSF operator built on this map IS `A^{[a]}`: `A` is linear in the kernel
/// and in `F̃`.
struct DerivativeKernel<'k, 'm> {
    base_kernel: &'k super::kernel::SfKernel<'k>,
    rotation: Matrix,
    base: crate::response::strain_frozen::StageTables,
    first: crate::response::strain_frozen::StageTables,
    maps: super::kernel::StageMaps<'m>,
}

impl super::tda::SpinFlipKernelMap for DerivativeKernel<'_, '_> {
    fn apply(&self, t: &Matrix) -> Result<Matrix> {
        let kt = self.base_kernel.apply(t)?;
        let mut out = self.rotation.transpose().mul(&kt)?;
        out.add_assign(&kt.mul(&self.rotation)?)?;
        let mut rotated = self.rotation.mul(t)?;
        rotated.add_assign(&t.mul(&self.rotation.transpose())?)?;
        out.add_assign(&self.base_kernel.apply(&rotated)?)?;
        out.add_assign(&super::kernel::kernel_leg_derivative(
            t,
            &self.base,
            &self.first,
            &self.maps,
        )?)?;
        Ok(out)
    }
}

/// The MRSF state Hessian (theory §31.10, the ROKS/MRSF Hessians): `d²E_K = d²E_ROKS +
/// d²ω`, with
///
/// ```text
///   d²ω/dR_a dR_b = D²Φ[T_a, T_b] + 2 (A^{[a]}v)ᵀ v^b
/// ```
///
/// the symmetric (2n+1) form of the Lagrangian `Φ = vᵀAv + z·g` of the MRSF gradient at
/// fixed `(v, z)`: `T_a = (e_a, κ^a)` are the ROKS legs, the multiplier
/// responses drop out because `Hκ^a = −g^{(a)}` is the Z-adjoint of the
/// multiplier equation, and `v^b` solves `(A − ω)v^b = −(A^{[b]} − ω^{[b]})v`
/// on `v^⊥` (dense spectral solve of the channel matrix). `D²Φ` is read, per
/// pair `(a, b)`, off Jets along the orbital path `C(t) = C(1 + t_aΔ^a +
/// t_bΔ^b + t_at_bΔ^{ab})` (the symmetric part of `Δ^{ab}` from
/// orthonormality; its antisymmetric part does not enter at a stationary
/// point): the Fock traces `Σ_σ⟨C N_σ Cᵀ, F^σ⟩` (`N = M + Ẑ`) from the
/// frozen functional's `(1,1,1)` coefficient at `(P^σ(t) + s C N_σ Cᵀ)`, the
/// kernel bilinears by polarization of the frame's quadratic `E_x^{NC}[Y] +
/// (W)` along the same path.
///
/// # Errors
/// The scope refusals of the MRSF gradient; a state within 1e-6 Eh of another root of
/// its channel; anything the pieces return.
pub fn mrsf_hessian(
    calculator: &crate::calculator::GxtbCalculator,
    molecule: &crate::molecule::Molecule,
    options: &crate::integrals::GeneratedScfOptions,
    request: &super::gradient::MrsfGradientRequest,
) -> Result<MrsfHessian> {
    use super::tda::MrsfOperator;
    if crate::solvation::cpcmx_post::requested(options) {
        return post_scf_solvated_mrsf_hessian(calculator, molecule, options, request);
    }
    // A singlet input runs on the triplet of the same electron count (§31.1);
    // every piece below must see that one molecule.
    let reference_molecule = super::tda::mrsf_reference_molecule(molecule)?;
    let molecule = &reference_molecule;
    let mut options = options.clone();
    options.include_derivative_buffers = true;
    let (gradient, stationary) =
        super::gradient::mrsf_gradient_with_state(calculator, molecule, &options, request)?;
    let super::gradient::MrsfStationary {
        mut generated,
        refilled,
        reference,
        roks,
        vector,
        expansion,
        z_mo,
    } = stationary;
    let channel = request.channel;
    let root = request.root;
    let omega = gradient.omega;
    let covariant = request.base.kernel == super::kernel::SfKernelMode::Covariant;
    let mut warnings = Vec::new();
    let nat = molecule.len();
    let ndof = 3 * nat;
    let c = reference.coefficients.clone();
    let ct = c.transpose();
    let n = c.ncols();
    let occupations = [
        reference.alpha_occupations.clone(),
        reference.beta_occupations.clone(),
    ];
    let mo_focks = [
        ct.mul(&reference.alpha_fock)?.mul(&c)?,
        ct.mul(&reference.beta_fock)?.mul(&c)?,
    ];

    // (1) The ROKS Hessian and its legs.
    let (roks_hessian, legs) = roks_hessian_with_legs(
        calculator,
        molecule,
        &options,
        RoksStationaryPoint {
            generated: &mut generated,
            refilled: &refilled,
            reference: &reference,
            gradient: &roks,
        },
        1.0e-10,
        1,
    )?;
    let overlap_derivatives = refilled
        .electronic_state
        .overlap_derivatives
        .as_ref()
        .ok_or_else(|| GxtbError::InvalidInput("MRSF Hessian: overlap derivatives".to_string()))?;
    let s_tilde: Vec<Matrix> = overlap_derivatives
        .iter()
        .map(|ds| ct.mul(ds)?.mul(&c))
        .collect::<Result<Vec<Matrix>>>()?;

    // (2) The channel operator and the degeneracy guard.
    let potential = &generated.scc_potential;
    let kernel = super::kernel::SfKernel::new(
        potential,
        &reference.alpha_density,
        &reference.beta_density,
        request.base.kernel,
    )?;
    let op = MrsfOperator::new(
        &kernel,
        c.clone(),
        reference.n_closed,
        mo_focks[0].clone(),
        mo_focks[1].clone(),
        request.base.coupling,
        true,
    )?;
    let gap = gradient.gap;
    if gap < 1.0e-6 {
        return Err(GxtbError::InvalidInput(format!(
            "MRSF Hessian: root {root} is within {gap:.2e} Eh of another root of its channel; the \
             Hessian of one root is undefined at a (near-)crossing (theory §31.10 degeneracy \
             guard)"
        )));
    }
    if gap < 1.0e-3 {
        warnings.push(format!(
            "WARNING [mrsf] root {root} is {gap:.2e} Eh from another root of its channel: the \
             amplitude response scales as 1/gap"
        ));
    }

    // (3) The frozen context at the ROKS point.
    let mut total = reference.alpha_density.clone();
    total.add_assign(&reference.beta_density)?;
    let mut half_eps = reference.multipliers.clone();
    half_eps.add_assign(&reference.multipliers.transpose())?;
    let w_roks = c.mul(&half_eps.scaled(0.5))?.mul(&ct)?;
    let context = crate::response::strain_frozen::FrozenContext::gather_with_weighted(
        calculator,
        molecule,
        &options,
        &refilled,
        &total,
        w_roks.clone(),
    )?;
    let overlap = &potential.overlap;

    // (4) A^{[a]}v per leg.
    let omega_gradient_m4: Vec<f64> = gradient
        .gradient
        .iter()
        .zip(gradient.reference_gradient.iter())
        .flat_map(|(g, r)| (0..3).map(move |axis| g[axis] - r[axis]))
        .collect();
    let amplitude_density = {
        let x = op.energy_expansion(channel, &vector)?;
        // The A⁺ bilinear's density (its first term).
        c.mul(&x.terms[0].right)?.mul(&ct)?
    };
    let mut a_v: Vec<Vec<f64>> = Vec::with_capacity(ndof);
    let mut omega_gradient_mismatch = 0.0_f64;
    let mut kernel_frame_mismatch = 0.0_f64;
    for a in 0..ndof {
        let dirs = crate::jet::builder::JetDirections::new(vec![unit_direction(nat, a)], 1)?;
        let geometry = context.seed().seed_route_a::<1, 1, 2>(&dirs)?;
        let mut leg_total = legs.density[a][0].clone();
        leg_total.add_assign(&legs.density[a][1])?;
        let t = LegJet::variable(0.0, 0);
        let total_path: JetMat<LegJet> = (0..n)
            .map(|i| {
                (0..n)
                    .map(|j| LegJet::constant(total[(i, j)]) + t * leg_total[(i, j)])
                    .collect()
            })
            .collect();
        let frame = context.spin_flip_frame(&geometry, &total_path)?;
        let rotation = c.mul(&legs.delta[a])?.mul(&ct)?.mul(overlap)?;
        let maps = super::kernel::StageMaps {
            ao_shell: &potential.ao_shell,
            ao_atom: frame.ao_atom().ok_or_else(|| {
                GxtbError::InvalidInput("MRSF Hessian: the frame has no exchange".to_string())
            })?,
            nshell: potential.reference_shell_populations.len(),
            coupling: frame.coupling(),
            covariant,
        };
        let dk = DerivativeKernel {
            base_kernel: &kernel,
            rotation,
            base: frame.tables(&[0])?,
            first: frame.tables(&[1])?,
            maps,
        };
        if a == 0 {
            let value = super::kernel::kernel_from_tables(&amplitude_density, &dk.base, &dk.maps)?;
            let direct = kernel.apply(&amplitude_density)?;
            kernel_frame_mismatch = value
                .data()
                .iter()
                .zip(direct.data())
                .fold(0.0_f64, |m, (x, y)| m.max((x - y).abs()));
        }
        let mut f_tilde = Vec::with_capacity(2);
        for s in 0..2 {
            let mut m = ct.mul(&legs.fock_total[a][s])?.mul(&c)?;
            m.add_assign(&legs.delta[a].transpose().mul(&mo_focks[s])?)?;
            m.add_assign(&mo_focks[s].mul(&legs.delta[a])?)?;
            f_tilde.push(m);
        }
        let beta_f = f_tilde.pop().expect("two spins");
        let alpha_f = f_tilde.pop().expect("two spins");
        let op_a = MrsfOperator::new(
            &dk,
            c.clone(),
            reference.n_closed,
            alpha_f,
            beta_f,
            request.base.coupling,
            true,
        )?;
        let av = op_a.apply_channel(channel, &vector)?;
        let omega_a: f64 = av.iter().zip(vector.iter()).map(|(x, y)| x * y).sum();
        omega_gradient_mismatch =
            omega_gradient_mismatch.max((omega_a - omega_gradient_m4[a]).abs());
        a_v.push(av);
    }

    // (5) v^b on v^⊥: the projected, split-preconditioned MINRES of the TD
    // Hessian (`A − ω` is indefinite on v^⊥ above the lowest root).
    let solver = crate::response::ResponseSolverConfig {
        tolerance: 1.0e-10,
        ..crate::response::ResponseSolverConfig::default()
    };
    let diagonal = op.diagonal(channel);
    let split: Vec<f64> = diagonal
        .iter()
        .map(|d| 1.0 / (d - omega).abs().max(solver.preconditioner_floor).sqrt())
        .collect();
    let project = |w: &mut [f64]| {
        let overlap: f64 = w.iter().zip(vector.iter()).map(|(a, b)| a * b).sum();
        for (entry, vk) in w.iter_mut().zip(vector.iter()) {
            *entry -= overlap * vk;
        }
    };
    let mut v_responses: Vec<Vec<f64>> = Vec::with_capacity(ndof);
    let mut amplitude_residual = 0.0_f64;
    for (b, av) in a_v.iter().enumerate() {
        let mut rhs: Vec<f64> = av.iter().map(|x| -x).collect();
        project(&mut rhs);
        let b_norm = rhs.iter().map(|x| x * x).sum::<f64>().sqrt();
        if b_norm == 0.0 {
            v_responses.push(vec![0.0; rhs.len()]);
            continue;
        }
        let mut b_hat: Vec<f64> = rhs.iter().zip(split.iter()).map(|(x, s)| x * s).collect();
        project(&mut b_hat);
        let mut shifted_apply = |w: &[f64]| -> Result<Vec<f64>> {
            let mut out = op.apply_channel(channel, w)?;
            for (o, x) in out.iter_mut().zip(w.iter()) {
                *o -= omega * x;
            }
            Ok(out)
        };
        let solved = crate::response::td_response::projected_minres(
            &mut shifted_apply,
            &vector,
            &split,
            &rhs,
            &b_hat,
            b_norm,
            &solver,
            &format!("MRSF amplitude response (coordinate {b})"),
        )?;
        amplitude_residual = amplitude_residual.max(solved.residual);
        warnings.extend(solved.warnings);
        v_responses.push(solved.solution);
    }

    // (6) D²Φ[T_a, T_b] per pair, and the ROKS second route.
    let n_mats: Vec<Matrix> = (0..2)
        .map(|s| -> Result<Matrix> {
            let mut m = expansion.fock[s].clone();
            m.add_assign(&z_mo[s])?;
            Ok(m)
        })
        .collect::<Result<Vec<Matrix>>>()?;
    let f_diag: Vec<Matrix> = (0..2)
        .map(|s| {
            let mut m = Matrix::zeros(n, n);
            for p in 0..n {
                m[(p, p)] = occupations[s][p];
            }
            m
        })
        .collect();
    let mut phi = Matrix::zeros(ndof, ndof);
    let mut reference_route_mismatch = 0.0_f64;
    for a in 0..ndof {
        for b in a..ndof {
            let dirs = crate::jet::builder::JetDirections::new(
                vec![
                    unit_direction(nat, a),
                    unit_direction(nat, b),
                    crate::jet::seed::Direction::Field([0.0; 3]),
                ],
                3,
            )?;
            let geometry = context.seed().seed_route_a::<3, 3, 20>(&dirs)?;
            let metric = context.metric_jet(&geometry)?;
            let mut s_ab = Matrix::zeros(n, n);
            for i in 0..n {
                for j in 0..n {
                    let entry: PairJet = metric[i][j];
                    s_ab[(i, j)] = entry.derivative(&[1, 1, 0]).ok_or_else(|| {
                        GxtbError::InvalidInput("MRSF Hessian: no S^(ab) slot".to_string())
                    })?;
                }
            }
            let s_ab_mo = ct.mul(&s_ab)?.mul(&c)?;
            let (da, db) = (&legs.delta[a], &legs.delta[b]);
            let mut bracket = s_ab_mo.clone();
            bracket.add_assign(&da.transpose().mul(db)?)?;
            bracket.add_assign(&db.transpose().mul(da)?)?;
            bracket.add_assign(&da.transpose().mul(&s_tilde[b])?)?;
            bracket.add_assign(&s_tilde[b].mul(da)?)?;
            bracket.add_assign(&db.transpose().mul(&s_tilde[a])?)?;
            bracket.add_assign(&s_tilde[a].mul(db)?)?;
            let d_ab = bracket.scaled(-0.5);
            let ta = PairJet::variable(0.0, 0);
            let tb = PairJet::variable(0.0, 1);
            let s = PairJet::variable(0.0, 2);
            let cd_a = c.mul(da)?;
            let cd_b = c.mul(db)?;
            let cd_ab = c.mul(&d_ab)?;
            let c_path: JetMat<PairJet> = (0..n)
                .map(|mu| {
                    (0..n)
                        .map(|p| {
                            PairJet::constant(c[(mu, p)])
                                + ta * cd_a[(mu, p)]
                                + tb * cd_b[(mu, p)]
                                + ta * tb * cd_ab[(mu, p)]
                        })
                        .collect()
                })
                .collect();
            let p_path = [sandwich(&c_path, &f_diag[0]), sandwich(&c_path, &f_diag[1])];
            let d_path = [sandwich(&c_path, &n_mats[0]), sandwich(&c_path, &n_mats[1])];
            let seeded = |p: &JetMat<PairJet>, d: &JetMat<PairJet>| -> JetMat<PairJet> {
                p.iter()
                    .zip(d.iter())
                    .map(|(rp, rd)| rp.iter().zip(rd.iter()).map(|(x, y)| *x + s * *y).collect())
                    .collect()
            };
            let alpha = seeded(&p_path[0], &d_path[0]);
            let beta = seeded(&p_path[1], &d_path[1]);
            let energy = context.on_seed_with_spin_densities(&geometry, &alpha, &beta)?;
            let read = |alpha_index: [u8; 3]| -> Result<f64> {
                energy.total.derivative(&alpha_index).ok_or_else(|| {
                    GxtbError::InvalidInput("MRSF Hessian: frozen coefficient missing".to_string())
                })
            };
            let phi_f = read([1, 1, 1])?;
            let second_route = read([1, 1, 0])? + frobenius(&w_roks, &s_ab);
            reference_route_mismatch = reference_route_mismatch
                .max((second_route - roks_hessian.matrix[(a, b)]).abs())
                .max((second_route - roks_hessian.matrix[(b, a)]).abs());
            // The kernel bilinears on the same path.
            let total_path = jet_add(&p_path[0], &p_path[1], 1.0);
            let frame = context.spin_flip_frame(&geometry, &total_path)?;
            let mut phi_k = 0.0;
            for term in &expansion.terms {
                let left = sandwich(&c_path, &term.left);
                let right = sandwich(&c_path, &term.right);
                for (sign, factor) in [(1.0, 0.25 * term.weight), (-1.0, -0.25 * term.weight)] {
                    let y = jet_add(&left, &right, sign);
                    let q = frame.quadratic(&y, covariant);
                    phi_k += factor
                        * q.derivative(&[1, 1, 0]).ok_or_else(|| {
                            GxtbError::InvalidInput("MRSF Hessian: no Q slot".to_string())
                        })?;
                }
            }
            phi[(a, b)] = phi_f + phi_k;
            phi[(b, a)] = phi_f + phi_k;
        }
    }

    // (7) Assembly.
    let mut excitation = Matrix::zeros(ndof, ndof);
    for a in 0..ndof {
        for b in 0..ndof {
            let amplitude: f64 = a_v[a]
                .iter()
                .zip(v_responses[b].iter())
                .map(|(x, y)| x * y)
                .sum();
            excitation[(a, b)] = phi[(a, b)] + 2.0 * amplitude;
        }
    }
    let mut matrix = roks_hessian.matrix.clone();
    matrix.add_assign(&excitation)?;
    let mut asymmetry = 0.0_f64;
    for a in 0..ndof {
        for b in 0..ndof {
            asymmetry = asymmetry.max((matrix[(a, b)] - matrix[(b, a)]).abs());
        }
    }
    Ok(MrsfHessian {
        channel,
        root,
        omega,
        energy_total: gradient.energy_total,
        matrix,
        reference: roks_hessian.matrix,
        excitation,
        asymmetry,
        gradient: gradient.gradient,
        omega_gradient_mismatch,
        reference_route_mismatch,
        kernel_frame_mismatch,
        gap,
        amplitude_residual,
        warnings,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::calculator::GxtbCalculator;
    use crate::integrals::{GeneratedScfOptions, RoksDriver, restricted_open_shell_gradient};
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

    /// Triplet methylene (C2v, bent) — small, non-linear, two open shells.
    fn methylene() -> Molecule {
        let a = ANGSTROM;
        Molecule::with_charge_and_multiplicity(
            vec![
                Atom {
                    atomic_number: 6,
                    position: [0.0, 0.0, 0.0],
                },
                Atom {
                    atomic_number: 1,
                    position: [0.0, 0.9953 * a, 0.4128 * a],
                },
                Atom {
                    atomic_number: 1,
                    position: [0.05 * a, -0.9953 * a, 0.4128 * a],
                },
            ],
            0,
            3,
        )
        .expect("CH2")
    }

    fn displaced(molecule: &Molecule, coordinate: usize, step: f64) -> Molecule {
        let mut atoms = molecule.atoms().to_vec();
        atoms[coordinate / 3].position[coordinate % 3] += step;
        Molecule::with_charge_and_multiplicity(
            atoms,
            molecule.total_charge(),
            molecule.spin_multiplicity(),
        )
        .expect("displaced")
    }

    /// Gate (§31.10, the ROKS/MRSF Hessians reference part): the ROKS analytic Hessian against the
    /// Richardson difference of the analytic ROKS gradient (the ROKS gradient) on every
    /// column of triplet methylene; the permutation asymmetry and the
    /// translational sum rule of the rows.
    #[test]
    fn the_roks_hessian_is_the_jacobian_of_the_roks_gradient() {
        let calc = calculator();
        let options = tight();
        let molecule = methylene();
        let hessian = restricted_open_shell_hessian(&calc, &molecule, &options, 1.0e-10)
            .expect("ROKS Hessian");
        let ndof = 3 * molecule.len();
        let scale = hessian.matrix.max_abs();
        let gradient_at = |step: f64, b: usize| -> Vec<f64> {
            restricted_open_shell_gradient(
                &calc,
                &displaced(&molecule, b, step),
                &options,
                1.0e-10,
                RoksDriver::Both,
            )
            .expect("displaced gradient")
            .1
            .gradient
            .iter()
            .flat_map(|g| g.iter().copied())
            .collect()
        };
        let mut worst = 0.0_f64;
        let mut worst_ratio = 0.0_f64;
        for b in 0..ndof {
            let central = |h: f64| -> Vec<f64> {
                let (plus, minus) = (gradient_at(h, b), gradient_at(-h, b));
                plus.iter()
                    .zip(minus.iter())
                    .map(|(p, m)| (p - m) / (2.0 * h))
                    .collect()
            };
            let h = 1.0e-2;
            let (d1, d2, d4) = (central(h), central(0.5 * h), central(0.25 * h));
            for a in 0..ndof {
                let richardson = (4.0 * d4[a] - d2[a]) / 3.0;
                worst = worst.max((hessian.matrix[(a, b)] - richardson).abs());
                if (d2[a] - d4[a]).abs() > 1.0e-9 {
                    worst_ratio = worst_ratio.max(((d1[a] - d2[a]) / (d2[a] - d4[a]) - 4.0).abs());
                }
            }
        }
        let mut sum_rule = 0.0_f64;
        for a in 0..ndof {
            for axis in 0..3 {
                let mut total = 0.0;
                for atom in 0..molecule.len() {
                    total += hessian.matrix[(a, 3 * atom + axis)];
                }
                sum_rule = sum_rule.max(total.abs());
            }
        }
        eprintln!(
            "ROKS Hessian (CH2 triplet): |H - Richardson dG/dR| {worst:.3e} on a {scale:.3e} scale, \
             worst |ratio - 4| {worst_ratio:.3}; asymmetry {:.3e}; translational sum {sum_rule:.3e}; \
             orbital-response residual {:.3e}",
            hessian.asymmetry, hessian.max_residual
        );
        assert!(
            worst <= 1.0e-6 * scale.max(1.0),
            "the ROKS Hessian is not the gradient's Jacobian"
        );
        assert!(hessian.asymmetry <= 1.0e-8 * scale.max(1.0), "asymmetry");
        assert!(
            sum_rule <= 1.0e-7 * scale.max(1.0),
            "translational sum rule"
        );
    }

    /// Gate (§31.13, the ROKS/MRSF Hessians): the MRSF analytic Hessian of the lowest singlet of
    /// triplet methylene against the Richardson difference of the analytic
    /// MRSF gradient (the MRSF gradient) on every column; the internal cross checks (`ω^{[a]}`
    /// against the MRSF gradient, the ROKS Hessian by its second route, the Jet frame at its
    /// expansion point); asymmetry and the translational sum rule.
    #[test]
    fn the_mrsf_hessian_is_the_jacobian_of_the_mrsf_gradient() {
        use crate::response::mrsf::gradient::{MrsfGradientRequest, mrsf_gradient};
        let calc = calculator();
        let options = tight();
        let molecule = methylene();
        let request = MrsfGradientRequest::default();
        let hessian = mrsf_hessian(&calc, &molecule, &options, &request).expect("MRSF Hessian");
        let ndof = 3 * molecule.len();
        let scale = hessian.matrix.max_abs();
        let gradient_at = |step: f64, b: usize| -> Vec<f64> {
            mrsf_gradient(&calc, &displaced(&molecule, b, step), &options, &request)
                .expect("displaced MRSF gradient")
                .gradient
                .iter()
                .flat_map(|g| g.iter().copied())
                .collect()
        };
        let mut worst = 0.0_f64;
        let mut worst_ratio = 0.0_f64;
        for b in 0..ndof {
            let central = |h: f64| -> Vec<f64> {
                let (plus, minus) = (gradient_at(h, b), gradient_at(-h, b));
                plus.iter()
                    .zip(minus.iter())
                    .map(|(p, m)| (p - m) / (2.0 * h))
                    .collect()
            };
            let h = 1.0e-2;
            let (d1, d2, d4) = (central(h), central(0.5 * h), central(0.25 * h));
            for a in 0..ndof {
                let richardson = (4.0 * d4[a] - d2[a]) / 3.0;
                worst = worst.max((hessian.matrix[(a, b)] - richardson).abs());
                if (d2[a] - d4[a]).abs() > 1.0e-9 {
                    worst_ratio = worst_ratio.max(((d1[a] - d2[a]) / (d2[a] - d4[a]) - 4.0).abs());
                }
            }
        }
        let mut sum_rule = 0.0_f64;
        for a in 0..ndof {
            for axis in 0..3 {
                let mut total = 0.0;
                for atom in 0..molecule.len() {
                    total += hessian.matrix[(a, 3 * atom + axis)];
                }
                sum_rule = sum_rule.max(total.abs());
            }
        }
        eprintln!(
            "MRSF Hessian (CH2, S{}, omega {:+.6}): |H - Richardson dG/dR| {worst:.3e} on a \
             {scale:.3e} scale, worst |ratio - 4| {worst_ratio:.3}; asymmetry {:.3e}; sum rule \
             {sum_rule:.3e}; omega^[a] vs the MRSF gradient {:.3e}; ROKS two routes {:.3e}; frame {:.3e}; gap \
             {:.3e}",
            hessian.root,
            hessian.omega,
            hessian.asymmetry,
            hessian.omega_gradient_mismatch,
            hessian.reference_route_mismatch,
            hessian.kernel_frame_mismatch,
            hessian.gap
        );
        assert!(
            hessian.kernel_frame_mismatch <= 1.0e-12,
            "the Jet frame is not K_SF"
        );
        assert!(
            hessian.omega_gradient_mismatch <= 1.0e-8,
            "omega^[a] against the MRSF gradient"
        );
        assert!(
            hessian.reference_route_mismatch <= 1.0e-7 * scale.max(1.0),
            "the ROKS Hessian by its two routes"
        );
        assert!(
            worst <= 1.0e-6 * scale.max(1.0),
            "the MRSF Hessian is not the gradient's Jacobian"
        );
        assert!(hessian.asymmetry <= 1.0e-7 * scale.max(1.0), "asymmetry");
        assert!(
            sum_rule <= 1.0e-7 * scale.max(1.0),
            "translational sum rule"
        );
    }
}
