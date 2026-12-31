// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Molecular wrapper for the g-xTB **ACP** (atom-centred correction potential /
//! projector) frozen-density Cartesian Hessian.
//!
//! The ACP core energy is
//!
//! ```text
//!   E = Tr(P . H_acp),   H_acp = S_proj^T W S_proj
//! ```
//!
//! where `S_proj` (`nproj x nao`) is the projector-basis x AO overlap (a projector
//! Gaussian centred on each atom times the q-vSZP wavefunction basis), `W = diag(w)`
//! are the geometry-frozen projector weights (`ps_acp_level`), and `P` is the
//! converged density. `H_acp` is a **density-independent** one-electron operator
//! (`dF/dP = 0`), so ACP is NOT part of the CPSCF kernel `K`; it contributes only to
//! the frozen `L_ab` term and to the CPSCF right-hand side (through `d H_acp / dR`).
//!
//! Because `E` is BILINEAR in `S_proj`, its frozen-`P` second derivative is the
//! projector-summed bilinear chain rule
//!
//! ```text
//!   H_ab = Sum_p w_p [ s_{p,ab}^T P s_p + s_p^T P s_{p,ab}
//!                    + s_{p,a}^T P s_{p,b} + s_{p,b}^T P s_{p,a} ]
//! ```
//!
//! which is exactly what the per-term kernel
//! [`crate::hessian::frozen::acp_frozen_density_hessian`] assembles from the
//! projector overlap, its weights, the frozen density, and the projector-overlap
//! geometry 1st/2nd derivatives `ds_dr` / `d2s`. This module builds those molecular
//! inputs from a real molecule + parameters and drives that kernel.
//!
//! ## CN / charge coefficient handling (SI Eq. 80)
//!
//! The ACP coefficient is **absorbed into the projector amplitude**, NOT carried as
//! a separate CN-dependent energy prefactor:
//!
//! * The projector **weight** `w_p = ps_acp_level(Z, shell)` is a per-element/shell
//!   CONSTANT (geometry-independent). There is no `c_a B + c_b B` weight chain rule.
//! * The CN/charge dependence enters ONLY through the **q-vSZP wavefunction basis
//!   coefficients** on the AO side of `S_proj` (the shell's `response.dcoeff_dq` /
//!   `dcoeff_dcn`, driven by the EEQ-BC charge and the q-vSZP basis coordination
//!   number). That dependence lives entirely inside `S_proj(R)`.
//!
//! So `H_ab` has the constant-`W` bilinear form above, and every geometry channel
//! (projector centre, AO centre, and the q-vSZP coefficient response) is captured by
//! differentiating `S_proj(R)` itself. This wrapper builds `ds_dr` and `d2s`
//! **fully analytically** ([`projector_overlap_derivatives_analytic`]): the
//! PP/PC/CC composition over per-(projector, shell) pair blocks with the fixed
//! projector amplitude on the left and the q-vSZP coefficient response on the AO
//! side only, driven by the analytic EEQ-BC charge second derivatives and the
//! basis-CN atom Hessians from [`crate::hessian::overlap::RawOverlapHessianContext`].
//! The earlier central-finite-difference builders
//! ([`projector_overlap_first_derivatives`] /
//! [`projector_overlap_second_derivatives_fd`]) are retained as the elementwise
//! TEST REFERENCE the analytic path is gated against.

use rayon::prelude::*;

use crate::error::Result;
use crate::formula::spherical_overlap_from_cartesian;
use crate::hessian::overlap::RawOverlapHessianContext;
use crate::integrals::{
    GeneratedScfOptions, apply_acp_projector_spherical_scale, build_acp_projector_overlap,
    build_shell_basis, cartesian_overlap_block, eeqbc2025_basis_charges,
    projector_cartesian_functions, qvszp_basis_coordination_numbers,
    qvszp_mctc_erf_coordination_numbers, raw_block_deriv2_wrt_centers_from_functions,
};
use crate::matrix::Matrix;
use crate::molecule::{Atom, Molecule};
use crate::parameters::ParameterStore;

/// Default central-difference step (bohr) for the semi-analytic projector-overlap
/// derivatives. Matches the scale used by the raw-overlap / EEQ finite-difference
/// paths elsewhere in the Hessian framework (`1e-3` bohr) — a good compromise
/// between truncation and round-off for the `S_proj(R)` bilinear.
// The top-level assembler does NOT read this: `frozen_total::frozen_density_hessian`
// threads its own caller-supplied `step` into `acp_molecular_frozen_density_hessian`.
// This constant is the documented default that entry point's `fd_step` doc names,
// and its only reader is this module's own `#[cfg(test)]` FD gate.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) const ACP_FD_STEP_BOHR: f64 = 1.0e-3;

/// Recipe-consistent q-vSZP basis coordination number for a molecule, matching
/// `generate_qvszp_scf_state` / `RawOverlapHessianContext::build` exactly (MCTC-erf
/// by default, with the two option flags switching to the global g-xTB erf CN or the
/// logistic q-vSZP basis CN). Selecting the wrong form here would silently build a
/// different basis than production.
fn basis_coordination_values(
    parameters: &ParameterStore,
    molecule: &Molecule,
    options: &GeneratedScfOptions,
) -> Result<Vec<f64>> {
    let values = if options.use_mctc_erf_coordination_for_qvszp_basis_cn {
        qvszp_mctc_erf_coordination_numbers(parameters, molecule)?.values
    } else if options.use_global_coordination_for_qvszp_basis_cn {
        crate::coordination::gxtb_erf_coordination_numbers(parameters, molecule)?.values
    } else {
        qvszp_basis_coordination_numbers(
            parameters,
            molecule,
            options.coordination_steepness,
            options.qvszp_basis_cn_pair_cutoff,
        )?
        .values
    };
    Ok(values)
}

/// Build the production projector-basis x AO overlap `S_proj(R)` (`nproj x nao`) and
/// the projector weights for a given (possibly displaced) molecule, using the exact
/// production recipe: general g-xTB erf CN (H0/self-energy channel), the
/// production-consistent q-vSZP basis CN, and the single-shot EEQ-BC basis charges.
/// Only the BASE overlap is built (no analytic derivatives); derivatives are taken by
/// finite difference of this function.
///
/// Returns `Ok(None)` when the molecule has no active ACP projector (`S_proj` empty),
/// so callers can treat "ACP not active" as a zero contribution.
#[cfg_attr(not(test), allow(dead_code))] // test reference (the production path is the analytic builder below)
fn build_projector_overlap(
    parameters: &ParameterStore,
    molecule: &Molecule,
    options: &GeneratedScfOptions,
) -> Result<Option<(Matrix, Vec<f64>)>> {
    let view = parameters.gxtb();
    let h0_cn = crate::coordination::gxtb_erf_coordination_numbers(parameters, molecule)?.values;
    let basis_cn = basis_coordination_values(parameters, molecule, options)?;
    let charges = eeqbc2025_basis_charges(parameters, molecule)?;
    let shells = build_shell_basis(parameters, molecule, &basis_cn, &h0_cn, &charges, options)?;

    // The response/derivative path is not used here (base overlap only), so an empty
    // coordination-derivative slice is fine; `include_derivatives = false` never
    // touches it. Sized to the molecule so any future assertion stays valid.
    let empty_cn_derivs: Vec<Vec<[f64; 3]>> = vec![vec![[0.0; 3]; molecule.len()]; molecule.len()];
    let (overlap, weights, _derivs) =
        build_acp_projector_overlap(&view, molecule, &shells, &empty_cn_derivs, options, false)?;
    match (overlap, weights) {
        (Some(overlap), Some(weights)) => Ok(Some((overlap, weights))),
        _ => Ok(None),
    }
}

/// Build `S_proj` at the base geometry displaced along up to two Cartesian
/// coordinates (`shifts` = `[(dof, delta), ...]`), rebuilding the full production
/// recipe (positions + dynamic q-vSZP coefficients) at the displaced geometry. The
/// molecule's total charge and spin multiplicity are preserved. Returns only the
/// `nproj x nao` overlap (weights are geometry-independent and taken from the base).
fn projector_overlap_displaced(
    parameters: &ParameterStore,
    molecule: &Molecule,
    options: &GeneratedScfOptions,
    shifts: &[(usize, f64)],
) -> Result<Matrix> {
    let mut atoms: Vec<Atom> = molecule.atoms().to_vec();
    for &(dof, delta) in shifts {
        atoms[dof / 3].position[dof % 3] += delta;
    }
    let displaced = Molecule::with_charge_and_multiplicity(
        atoms,
        molecule.total_charge(),
        molecule.spin_multiplicity(),
    )?;
    // ACP is active for the base molecule (checked by the caller); the same elements
    // are present after a displacement, so `S_proj` is always `Some` here.
    match build_projector_overlap(parameters, &displaced, options)? {
        Some((overlap, _weights)) => Ok(overlap),
        None => Ok(Matrix::zeros(0, 0)),
    }
}

/// Semi-analytic projector-overlap geometry FIRST derivatives
/// `ds_dr[a] = d S_proj / d R_a` (`3N` matrices of shape `nproj x nao`) by a
/// two-point central difference of the production `S_proj(R)`. Captures every
/// geometry channel (projector centre, AO centre, and q-vSZP coefficient response)
/// because the whole builder is re-run at each displaced geometry.
#[cfg_attr(not(test), allow(dead_code))] // FD test reference for the analytic ds_dr
fn projector_overlap_first_derivatives(
    parameters: &ParameterStore,
    molecule: &Molecule,
    options: &GeneratedScfOptions,
    nproj: usize,
    nao: usize,
    step: f64,
) -> Result<Vec<Matrix>> {
    let ndof = 3 * molecule.len();
    // rayon: each displaced rebuild is independent (arithmetic unchanged).
    (0..ndof)
        .into_par_iter()
        .map(|a| -> Result<Matrix> {
            let plus = projector_overlap_displaced(parameters, molecule, options, &[(a, step)])?;
            let minus = projector_overlap_displaced(parameters, molecule, options, &[(a, -step)])?;
            let mut d = Matrix::zeros(nproj, nao);
            for p in 0..nproj {
                for mu in 0..nao {
                    d[(p, mu)] = (plus[(p, mu)] - minus[(p, mu)]) / (2.0 * step);
                }
            }
            Ok(d)
        })
        .collect()
}

/// Semi-analytic projector-overlap geometry SECOND derivatives
/// `d2s[a][b] = d^2 S_proj / dR_a dR_b` (`3N x 3N` matrices of shape `nproj x nao`),
/// symmetric in `(a, b)`. The diagonal `a == b` uses the 3-point second-difference
/// stencil `(S(+h) - 2 S(0) + S(-h)) / h^2`; the off-diagonal `a != b` uses the
/// 4-corner mixed stencil `(S(++) - S(+-) - S(-+) + S(--)) / (4 h^2)`. The base
/// `S_proj(0)` is passed in to avoid rebuilding it for the diagonal.
#[cfg_attr(not(test), allow(dead_code))] // FD test reference for the analytic d2s
fn projector_overlap_second_derivatives_fd(
    parameters: &ParameterStore,
    molecule: &Molecule,
    options: &GeneratedScfOptions,
    base_overlap: &Matrix,
    step: f64,
) -> Result<Vec<Vec<Matrix>>> {
    let ndof = 3 * molecule.len();
    let nproj = base_overlap.nrows();
    let nao = base_overlap.ncols();
    let h2 = step * step;

    // Work list: diagonal (a,a) 3-point stencils + upper off-diagonal 4-corner
    // stencils -- every item is an independent set of displaced rebuilds, so the
    // whole list runs rayon-parallel (this was the frozen-L hot spot: ~2*(3N)^2
    // full projector-overlap builds; arithmetic per item unchanged).
    let mut jobs: Vec<(usize, usize)> = Vec::with_capacity(ndof * (ndof + 1) / 2);
    for a in 0..ndof {
        jobs.push((a, a));
        for b in (a + 1)..ndof {
            jobs.push((a, b));
        }
    }
    let blocks: Vec<((usize, usize), Matrix)> = jobs
        .into_par_iter()
        .map(|(a, b)| -> Result<((usize, usize), Matrix)> {
            if a == b {
                let plus =
                    projector_overlap_displaced(parameters, molecule, options, &[(a, step)])?;
                let minus =
                    projector_overlap_displaced(parameters, molecule, options, &[(a, -step)])?;
                let mut daa = Matrix::zeros(nproj, nao);
                for p in 0..nproj {
                    for mu in 0..nao {
                        daa[(p, mu)] =
                            (plus[(p, mu)] - 2.0 * base_overlap[(p, mu)] + minus[(p, mu)]) / h2;
                    }
                }
                Ok(((a, a), daa))
            } else {
                let corner = |sa: f64, sb: f64| -> Result<Matrix> {
                    projector_overlap_displaced(
                        parameters,
                        molecule,
                        options,
                        &[(a, sa * step), (b, sb * step)],
                    )
                };
                let pp = corner(1.0, 1.0)?;
                let pm = corner(1.0, -1.0)?;
                let mp = corner(-1.0, 1.0)?;
                let mm = corner(-1.0, -1.0)?;
                let mut dab = Matrix::zeros(nproj, nao);
                for p in 0..nproj {
                    for mu in 0..nao {
                        dab[(p, mu)] =
                            (pp[(p, mu)] - pm[(p, mu)] - mp[(p, mu)] + mm[(p, mu)]) / (4.0 * h2);
                    }
                }
                Ok(((a, b), dab))
            }
        })
        .collect::<Result<_>>()?;

    let mut d2s: Vec<Vec<Matrix>> = (0..ndof)
        .map(|_| vec![Matrix::zeros(nproj, nao); ndof])
        .collect();
    for ((a, b), dab) in blocks {
        if a == b {
            d2s[a][a] = dab;
        } else {
            d2s[b][a] = dab.clone();
            d2s[a][b] = dab;
        }
    }
    Ok(d2s)
}

/// The projector overlap plus its ANALYTIC geometry first/second derivatives.
/// Retained as the element-wise `d2s` FD test reference (the production
/// [`acp_molecular_frozen_density_hessian`] streams instead of materializing `d2s`).
#[cfg_attr(not(test), allow(dead_code))]
struct AcpProjectorDerivatives {
    base: Matrix,
    weights: Vec<f64>,
    ds: Vec<Matrix>,
    d2s: Vec<Vec<Matrix>>,
}

/// Value + Cartesian gradient (`d/d(projector center)`) spherical blocks of a
/// projector x contracted-function overlap, transformed and scaled exactly like
/// the production `build_acp_projector_overlap` derivative path. Only the
/// projector-center gradient is needed: the pair has two centers, so the
/// AO-center derivative is its negative.
fn projector_pair_value_and_grad(
    projector_functions: &[crate::formula::ContractedGaussian],
    functions: &[crate::formula::ContractedGaussian],
    projector_angular: usize,
    shell_angular: usize,
) -> Result<(Matrix, [Matrix; 3])> {
    let ncl = projector_functions.len();
    let ncr = functions.len();
    let mut cart = Matrix::zeros(ncl, ncr);
    let mut cart_d = [
        Matrix::zeros(ncl, ncr),
        Matrix::zeros(ncl, ncr),
        Matrix::zeros(ncl, ncr),
    ];
    for i in 0..ncl {
        for j in 0..ncr {
            let grad = crate::formula::overlap_grad_cgto(&projector_functions[i], &functions[j])?;
            cart[(i, j)] = grad.overlap;
            for (axis, block) in cart_d.iter_mut().enumerate() {
                block[(i, j)] = grad.d_center_a[axis];
            }
        }
    }
    let mut value = spherical_overlap_from_cartesian(&cart, projector_angular, shell_angular)?;
    apply_acp_projector_spherical_scale(&mut value, projector_angular)?;
    let mut derivs: Vec<Matrix> = Vec::with_capacity(3);
    for block in &cart_d {
        let mut spherical =
            spherical_overlap_from_cartesian(block, projector_angular, shell_angular)?;
        apply_acp_projector_spherical_scale(&mut spherical, projector_angular)?;
        derivs.push(spherical);
    }
    let [dx, dy, dz]: [Matrix; 3] = derivs.try_into().expect("three axis blocks");
    Ok((value, [dx, dy, dz]))
}

/// Value-only spherical block (for the coefficient second-response overlaps).
fn projector_pair_value(
    projector_functions: &[crate::formula::ContractedGaussian],
    functions: &[crate::formula::ContractedGaussian],
    projector_angular: usize,
    shell_angular: usize,
) -> Result<Matrix> {
    let cart = cartesian_overlap_block(projector_functions, functions)?;
    let mut value = spherical_overlap_from_cartesian(&cart, projector_angular, shell_angular)?;
    apply_acp_projector_spherical_scale(&mut value, projector_angular)?;
    Ok(value)
}

/// **Fully-analytic** projector-overlap geometry derivatives: the base
/// `S_proj`, its weights, and the exact `ds_dr` / `d2s` -- replacing the
/// semi-analytic finite differences with the closed-form PP/PC/CC composition.
/// Per (projector p on atom A, AO shell on atom B) pair the block is
/// `s(A, B; c(q_B, CN_B))` with the FIXED projector amplitude on the left and
/// the q-vSZP coefficient response ONLY on the AO side, so:
///
/// - **PP** (position x position): `sigma_a sigma_b h_AA[axis_a][axis_b]`
///   with `sigma = +1` (projector atom) / `-1` (AO atom), via
///   [`raw_block_deriv2_wrt_centers_from_functions`] (translation invariance
///   `H_BB = H_AA`, `H_AB = -H_AA`); vanishes for a same-atom pair.
/// - **PC** (position x coefficient): the position gradient of the dq/dcn
///   response blocks times the OTHER coordinate's driver scalar, both
///   orderings.
/// - **CC** (coefficient x coefficient): the second-response value blocks
///   (`d2coeff_dq2` / `d2coeff_dqdcn` / `d2coeff_dcn2`) with driver products,
///   plus the first-response blocks with the driver SECOND derivatives
///   (analytic EEQ-BC `d2q`, basis-CN atom Hessian).
///
/// Drivers and `need_hessian` shells come from
/// [`RawOverlapHessianContext::build`] (production-consistent basis CN
/// selection + EEQ-BC charges). The `ACP_H0BASIS` env switch mirrors the
/// production base/derivative basis selection.
///
/// Retained as the element-wise `d2s` FD test reference; the production
/// [`acp_molecular_frozen_density_hessian`] streams the same PP/PC/CC composition
/// straight into the Hessian without materializing the `(3N)²` `d2s` tensor.
#[cfg_attr(not(test), allow(dead_code))]
fn projector_overlap_derivatives_analytic(
    parameters: &ParameterStore,
    molecule: &Molecule,
    options: &GeneratedScfOptions,
    driver_step: f64,
) -> Result<Option<AcpProjectorDerivatives>> {
    let view = parameters.gxtb();
    let context = crate::hessian::overlap::RawOverlapHessianContext::build(
        parameters,
        molecule,
        options,
        driver_step,
    )?;
    let shells = context.shells();
    let nao = shells.last().map(|s| s.ao_offset + s.ao_count).unwrap_or(0);
    let nat = molecule.len();
    let ndof = 3 * nat;
    let positions: Vec<[f64; 3]> = molecule.atoms().iter().map(|atom| atom.position).collect();

    // Active projector list (mirrors build_acp_projector_overlap exactly).
    struct Spec {
        atom_index: usize,
        angular: usize,
        exponent: f64,
        level: f64,
    }
    let mut specs = Vec::new();
    for (atom_index, atom) in molecule.atoms().iter().enumerate() {
        for projector0 in 0..crate::parameters::G_XTB_MAX_SHELLS {
            let Ok(projector) = view.acp_projector(atom.atomic_number, projector0) else {
                continue;
            };
            let Ok(angular) = usize::try_from(projector.angular_momentum) else {
                continue;
            };
            if angular > options.max_angular_momentum
                || projector.exponent <= 0.0
                || !projector.exponent.is_finite()
                || !projector.level.is_finite()
                || projector.level.abs() <= 1.0e-14
            {
                continue;
            }
            specs.push(Spec {
                atom_index,
                angular,
                exponent: projector.exponent,
                level: projector.level,
            });
        }
    }
    if specs.is_empty() {
        return Ok(None);
    }

    let mut weights = Vec::new();
    let total_rows: usize = specs
        .iter()
        .map(|spec| {
            let rows = crate::formula::spherical_shell_size(spec.angular);
            weights.extend(std::iter::repeat_n(spec.level, rows));
            rows
        })
        .sum();

    let mut base = Matrix::zeros(total_rows, nao);
    let mut ds: Vec<Matrix> = vec![Matrix::zeros(total_rows, nao); ndof];
    let mut d2s: Vec<Vec<Matrix>> = (0..ndof)
        .map(|_| vec![Matrix::zeros(total_rows, nao); ndof])
        .collect();

    let use_h0_basis = crate::diagnostics::env_flag("ACP_H0BASIS");
    let dq_dr = context.basis_charge_derivatives();
    let dcn_dr = context.basis_cn_derivatives();
    let d2q_dr = context.basis_charge_second_derivatives();
    let d2cn_dr = context.basis_cn_second_derivatives();

    let mut row_offset = 0usize;
    for spec in &specs {
        let row_count = crate::formula::spherical_shell_size(spec.angular);
        let projector_functions = projector_cartesian_functions(
            positions[spec.atom_index],
            spec.angular,
            spec.exponent,
            1.0,
        );
        for shell in shells {
            let (coefficients, dq_vector, dcn_vector, second) = if use_h0_basis {
                let second = shell
                    .h0_second_response
                    .as_ref()
                    .expect("need_hessian shells carry h0_second_response");
                (
                    shell.h0_response.coeff.as_slice(),
                    shell.h0_response.dcoeff_dq.as_slice(),
                    shell.h0_response.dcoeff_dcn.as_slice(),
                    second,
                )
            } else {
                let second = shell
                    .second_response
                    .as_ref()
                    .expect("need_hessian shells carry second_response");
                (
                    shell.coefficients.as_slice(),
                    shell.response.dcoeff_dq.as_slice(),
                    shell.response.dcoeff_dcn.as_slice(),
                    second,
                )
            };
            let build_functions = |vector: &[f64]| {
                if use_h0_basis {
                    shell.h0_cartesian_functions(vector)
                } else {
                    shell.cartesian_functions(vector)
                }
            };
            let functions = build_functions(coefficients);

            // Value + position first derivative of the main block.
            let (value, main_grad) = projector_pair_value_and_grad(
                &projector_functions,
                &functions,
                spec.angular,
                shell.angular_momentum,
            )?;
            // Coefficient first-response blocks (value + position gradient).
            let have_dq = dq_vector.iter().any(|v| *v != 0.0);
            let have_dcn = dcn_vector.iter().any(|v| *v != 0.0);
            let dq_pair = have_dq
                .then(|| {
                    projector_pair_value_and_grad(
                        &projector_functions,
                        &build_functions(dq_vector),
                        spec.angular,
                        shell.angular_momentum,
                    )
                })
                .transpose()?;
            let dcn_pair = have_dcn
                .then(|| {
                    projector_pair_value_and_grad(
                        &projector_functions,
                        &build_functions(dcn_vector),
                        spec.angular,
                        shell.angular_momentum,
                    )
                })
                .transpose()?;
            // Coefficient second-response value blocks.
            let second_block = |vector: &[f64]| -> Result<Option<Matrix>> {
                vector
                    .iter()
                    .any(|v| *v != 0.0)
                    .then(|| {
                        projector_pair_value(
                            &projector_functions,
                            &build_functions(vector),
                            spec.angular,
                            shell.angular_momentum,
                        )
                    })
                    .transpose()
            };
            let q2_block = second_block(&second.d2coeff_dq2)?;
            let qcn_block = second_block(&second.d2coeff_dqdcn)?;
            let cn2_block = second_block(&second.d2coeff_dcn2)?;

            let atom_a = spec.atom_index;
            let atom_b = shell.atom_index;
            let same_center = atom_a == atom_b;

            // Position second derivatives (PP), projector-center pair block.
            let h_aa = if same_center {
                None
            } else {
                let (h_aa, _h_ab) = raw_block_deriv2_wrt_centers_from_functions(
                    &projector_functions,
                    &functions,
                    spec.angular,
                    shell.angular_momentum,
                )?;
                Some(
                    h_aa.into_iter()
                        .map(|mut block| {
                            apply_acp_projector_spherical_scale(&mut block, spec.angular)
                                .map(|_| block)
                        })
                        .collect::<Result<Vec<Matrix>>>()?,
                )
            };

            // Scatter helper: add `scale * block` into the pair's rows/cols of
            // a full `nproj x nao` target.
            let add_block = |target: &mut Matrix, block: &Matrix, scale: f64| {
                if scale == 0.0 {
                    return;
                }
                for row in 0..row_count {
                    for col in 0..shell.ao_count {
                        target[(row_offset + row, shell.ao_offset + col)] +=
                            scale * block[(row, col)];
                    }
                }
            };

            // Base.
            add_block(&mut base, &value, 1.0);

            // First derivatives: position (two centers, sigma = +A / -B) +
            // dense coefficient response.
            if !same_center {
                for axis in 0..3 {
                    add_block(&mut ds[3 * atom_a + axis], &main_grad[axis], 1.0);
                    add_block(&mut ds[3 * atom_b + axis], &main_grad[axis], -1.0);
                }
            }
            for (dof, ds_dof) in ds.iter_mut().enumerate() {
                if let Some((block, _)) = &dq_pair {
                    add_block(ds_dof, block, dq_dr[atom_b][dof]);
                }
                if let Some((block, _)) = &dcn_pair {
                    add_block(ds_dof, block, dcn_dr[atom_b][dof]);
                }
            }

            // PP channel.
            if let Some(h_aa) = &h_aa {
                for (sign_a, atom_i) in [(1.0, atom_a), (-1.0, atom_b)] {
                    for (sign_b, atom_j) in [(1.0, atom_a), (-1.0, atom_b)] {
                        let sign = sign_a * sign_b;
                        for axis_a in 0..3 {
                            for axis_b in 0..3 {
                                add_block(
                                    &mut d2s[3 * atom_i + axis_a][3 * atom_j + axis_b],
                                    &h_aa[3 * axis_a + axis_b],
                                    sign,
                                );
                            }
                        }
                    }
                }
            }

            // PC channel (both orderings).
            if !same_center {
                for (sign, atom_i) in [(1.0, atom_a), (-1.0, atom_b)] {
                    for axis in 0..3 {
                        let p = 3 * atom_i + axis;
                        for dof in 0..ndof {
                            if let Some((_, grads)) = &dq_pair {
                                let scale = sign * dq_dr[atom_b][dof];
                                add_block(&mut d2s[p][dof], &grads[axis], scale);
                                add_block(&mut d2s[dof][p], &grads[axis], scale);
                            }
                            if let Some((_, grads)) = &dcn_pair {
                                let scale = sign * dcn_dr[atom_b][dof];
                                add_block(&mut d2s[p][dof], &grads[axis], scale);
                                add_block(&mut d2s[dof][p], &grads[axis], scale);
                            }
                        }
                    }
                }
            }

            // CC channel: driver products x second-response blocks + driver
            // second derivatives x first-response blocks.
            for a in 0..ndof {
                let qa = dq_dr[atom_b][a];
                let ca = dcn_dr[atom_b][a];
                for b in 0..ndof {
                    let qb = dq_dr[atom_b][b];
                    let cb = dcn_dr[atom_b][b];
                    let target = &mut d2s[a][b];
                    if let Some(block) = &q2_block {
                        add_block(target, block, qa * qb);
                    }
                    if let Some(block) = &qcn_block {
                        add_block(target, block, qa * cb + ca * qb);
                    }
                    if let Some(block) = &cn2_block {
                        add_block(target, block, ca * cb);
                    }
                    if let Some((block, _)) = &dq_pair {
                        add_block(target, block, d2q_dr[atom_b][a][b]);
                    }
                    if let Some((block, _)) = &dcn_pair {
                        add_block(target, block, d2cn_dr[atom_b][a][b]);
                    }
                }
            }
        }
        row_offset += row_count;
    }

    Ok(Some(AcpProjectorDerivatives {
        base,
        weights,
        ds,
        d2s,
    }))
}

/// One-call **ACP projector frozen-density Hessian** (`3N x 3N`): assembles the
/// projector-basis x AO overlap `S_proj`, its weights, and its geometry 1st/2nd
/// derivatives for a real molecule, and feeds them into the per-term kernel
/// [`crate::hessian::frozen::acp_frozen_density_hessian`]. This is the single entry
/// point the top-level `frozen_density_hessian` (src/hessian/frozen_total.rs) can
/// wire with one call.
///
/// Arguments and their sources at the `frozen_total` call site:
/// - `context`: the shared raw-overlap Hessian context (shells, drivers,
///   image set) built once by the frozen assembler.
/// - `parameters`: `calculator.parameters()` (the `ParameterStore`) — used for
///   the projector overlap at displaced geometries.
/// - `molecule`: the calculation molecule (`positions`, `atomic_number`, charge,
///   multiplicity). Displaced copies preserve charge and multiplicity.
/// - `options`: the SAME `GeneratedScfOptions` that produced the state — its CN
///   selection flags and ACP inclusion drive a production-consistent `S_proj`.
/// - `density`: the converged total density `state.density` (frozen `P`, reference AO
///   ordering). ACP is a shared one-electron operator; for open shell pass the TOTAL
///   `P = P_alpha + P_beta` (a single call suffices — the operator is spin-free).
///
/// Missing / inactive-ACP policy (mirrors the other `frozen_total` terms): if the
/// molecule has no active ACP projector (`S_proj` empty), the ACP contribution is a
/// `3N x 3N` zero matrix rather than an error, so the caller can add it
/// unconditionally and record ACP as "not active".
///
/// The projector weights are the FROZEN `ps_acp_level` values (SI Eq. 80 coefficient
/// absorbed into the AO-side amplitude, not an energy prefactor), so no weight chain
/// rule is needed; the kernel is called with the constant `W`.
///
/// **CPSCF role.** ACP has `K = dF/dP = 0` (density-independent operator), so it does
/// NOT enter the CPSCF exchange/Coulomb kernel. It DOES contribute to the frozen
/// `L_ab` (this Hessian) and to the CPSCF right-hand side `b = dF/dR|_P`, whose ACP
/// part is `d H_acp / dR = ds_dr^T W S_proj + S_proj^T W ds_dr` — the same `ds_dr`
/// built here. A future CPSCF module can reuse [`build_projector_overlap`] and the
/// derivative helpers unchanged.
///
/// **Memory / cost (streaming).** The bilinear ACP Hessian
/// `H_ab = Σ_p w_p [ 2 s_{p,ab}ᵀ P s_p + 2 s_{p,a}ᵀ P s_{p,b} ]` is assembled WITHOUT
/// ever materializing the `(3N)²` tensor `d2s`. Two channels:
///
/// * **`v·S_ab` (second-derivative)**: each per-`(projector, shell)` block that would
///   scatter into `d2s[a][b]` is instead contracted on the fly against the adjoint
///   `A = 2·diag(w)·(S_proj·P)` (a single `nproj × nao` matrix). The dense coefficient
///   (CC) channel is grouped by the AO atom so its `Σ_pairs bd·(driver⊗driver)` collapses
///   to **O(nat·(3N)²)** (was O(nat²·(3N)²)); PP/PC stay per-pair and cheap.
/// * **`S_a·S_b` (first-derivative cross)**: `Σ_p w_p s_{p,a}ᵀ P s_{p,b}` is collapsed
///   from O(nproj·nao²) to O(nproj·nao·rank) via the low-rank density factor
///   `P = L Lᵀ` ([`density_low_rank_factor`]); with `Y_a = ds_a·L` the cross term is
///   `2 Σ_p w_p Y_a[p,:]·Y_b[p,:]`.
///
/// Peak memory is `O(3N·nproj·nao)` (the first-derivative `ds`, freed after `Y`) instead
/// of `O((3N)²·nproj·nao)`. The materializing [`projector_overlap_derivatives_analytic`]
/// and kernel [`crate::hessian::frozen::acp_frozen_density_hessian`] remain as the
/// element-wise / FD test reference.
pub(crate) fn acp_molecular_frozen_density_hessian(
    context: &RawOverlapHessianContext,
    parameters: &ParameterStore,
    molecule: &Molecule,
    options: &GeneratedScfOptions,
    density: &Matrix,
) -> Result<Matrix> {
    let nat = molecule.len();
    let ndof = 3 * nat;

    // ACP off entirely, or no element with an active projector => zero contribution.
    if !options.include_acp {
        return Ok(Matrix::zeros(ndof, ndof));
    }

    // Attribution section for the Hessian profile (the ACP term had no
    // scope); the explicit drop closes the section.
    let acp_scope = crate::profiler::profile_scope("hessian.frozen.acp");
    let view = parameters.gxtb_with_shifts(options.nn_shift_view());
    if let Some(hessian) =
        super::acp_second::acp_hessian(context, &view, molecule, options, density)?
    {
        return Ok(hessian);
    }
    // The shared raw-overlap Hessian context (shells, drivers, image set)
    // built once by the frozen assembler — never rebuilt here. It carries
    // the same (molecule, options) the local build used, plus the
    // second-response tables, whose shared entries are bit-identical.
    let shells = context.shells();
    let nao = shells.last().map(|s| s.ao_offset + s.ao_count).unwrap_or(0);
    let positions: Vec<[f64; 3]> = molecule.atoms().iter().map(|atom| atom.position).collect();

    // Active projector list (mirrors build_acp_projector_overlap / the analytic path).
    struct Spec {
        atom_index: usize,
        angular: usize,
        exponent: f64,
        level: f64,
    }
    let mut specs = Vec::new();
    for (atom_index, atom) in molecule.atoms().iter().enumerate() {
        for projector0 in 0..crate::parameters::G_XTB_MAX_SHELLS {
            let Ok(projector) =
                view.acp_projector_for_atom(atom.atomic_number, projector0, atom_index)
            else {
                continue;
            };
            let Ok(angular) = usize::try_from(projector.angular_momentum) else {
                continue;
            };
            if angular > options.max_angular_momentum
                || projector.exponent <= 0.0
                || !projector.exponent.is_finite()
                || !projector.level.is_finite()
                || projector.level.abs() <= 1.0e-14
            {
                continue;
            }
            specs.push(Spec {
                atom_index,
                angular,
                exponent: projector.exponent,
                level: projector.level,
            });
        }
    }
    if specs.is_empty() {
        return Ok(Matrix::zeros(ndof, ndof));
    }

    let mut weights = Vec::new();
    let total_rows: usize = specs
        .iter()
        .map(|spec| {
            let rows = crate::formula::spherical_shell_size(spec.angular);
            weights.extend(std::iter::repeat_n(spec.level, rows));
            rows
        })
        .sum();

    // Fold the projector overlap BEFORE its bilinear energy contraction.
    // Squaring each image separately would omit cross-image S_a^T W S_b.
    // The range and home-image rule are exactly the production ACP fold.
    let cutoff =
        crate::integrals::periodic_acp_cutoff(specs.iter().map(|spec| spec.exponent), shells);
    let translations: Vec<(bool, [f64; 3])> = match molecule.cell() {
        Some(cell) => crate::periodic::lattice_translations_within(
            cell,
            cutoff,
            crate::periodic::pair_margin(cell, molecule.atoms()),
        )?
        .iter()
        .map(|image| (image.is_home(), image.translation))
        .collect(),
        None => vec![(true, [0.0; 3])],
    };
    let image_shells = |shell: &crate::integrals::ShellBasis, center: [f64; 3]| {
        translations
            .iter()
            .filter_map(|(home, t)| {
                let mut shifted = shell.clone();
                shifted.center = std::array::from_fn(|axis| shell.center[axis] + t[axis]);
                let distance = (0..3)
                    .map(|axis| (center[axis] - shifted.center[axis]).powi(2))
                    .sum::<f64>()
                    .sqrt();
                (*home || distance <= cutoff).then_some(shifted)
            })
            .collect::<Vec<_>>()
    };

    let use_h0_basis = crate::diagnostics::env_flag("ACP_H0BASIS");
    let dq_dr = context.basis_charge_derivatives();
    let dcn_dr = context.basis_cn_derivatives();
    let d2q_dr = context.basis_charge_second_derivatives();
    let d2cn_dr = context.basis_cn_second_derivatives();

    // ---- Pass 1: base = S_proj (value blocks only). ----
    let mut base = Matrix::zeros(total_rows, nao);
    {
        let mut row_offset = 0usize;
        for spec in &specs {
            let row_count = crate::formula::spherical_shell_size(spec.angular);
            let projector_functions = projector_cartesian_functions(
                positions[spec.atom_index],
                spec.angular,
                spec.exponent,
                1.0,
            );
            for home_shell in shells {
                for shell in &image_shells(home_shell, positions[spec.atom_index]) {
                    let coefficients = if use_h0_basis {
                        shell.h0_response.coeff.as_slice()
                    } else {
                        shell.coefficients.as_slice()
                    };
                    let functions = if use_h0_basis {
                        shell.h0_cartesian_functions(coefficients)
                    } else {
                        shell.cartesian_functions(coefficients)
                    };
                    let value = projector_pair_value(
                        &projector_functions,
                        &functions,
                        spec.angular,
                        shell.angular_momentum,
                    )?;
                    scatter_block(
                        &mut base,
                        &value,
                        1.0,
                        row_offset,
                        row_count,
                        shell.ao_offset,
                        shell.ao_count,
                    );
                }
            }
            row_offset += row_count;
        }
    }

    // Adjoint A = 2·diag(w)·(S_proj·P) for the streamed v·S_ab contraction.
    let mut adjoint = base.mul(density)?;
    for p in 0..total_rows {
        let scale = 2.0 * weights[p];
        for mu in 0..nao {
            adjoint[(p, mu)] *= scale;
        }
    }
    let blockdot = |ro: usize, rc: usize, ao: usize, ac: usize, block: &Matrix| -> f64 {
        let mut s = 0.0;
        for r in 0..rc {
            for c in 0..ac {
                s += block[(r, c)] * adjoint[(ro + r, ao + c)];
            }
        }
        s
    };

    let mut hessian = Matrix::zeros(ndof, ndof);
    let mut ds: Vec<Matrix> = vec![Matrix::zeros(total_rows, nao); ndof];
    // Per-AO-atom accumulated CC coefficients (driver ⊗ driver + driver 2nd-deriv);
    // grouping over shells collapses the CC channel to O(nat·(3N)²).
    let mut cc_q2 = vec![0.0f64; nat];
    let mut cc_qcn = vec![0.0f64; nat];
    let mut cc_cn2 = vec![0.0f64; nat];
    let mut cc_dq = vec![0.0f64; nat];
    let mut cc_dcn = vec![0.0f64; nat];

    // ---- Pass 2: ds (materialized) + streamed d2s (PP/PC) + CC accumulation. ----
    let mut row_offset = 0usize;
    for spec in &specs {
        let row_count = crate::formula::spherical_shell_size(spec.angular);
        let projector_functions = projector_cartesian_functions(
            positions[spec.atom_index],
            spec.angular,
            spec.exponent,
            1.0,
        );
        for home_shell in shells {
            for shell in &image_shells(home_shell, positions[spec.atom_index]) {
                let (coefficients, dq_vector, dcn_vector, second) = if use_h0_basis {
                    let second = shell
                        .h0_second_response
                        .as_ref()
                        .expect("need_hessian shells carry h0_second_response");
                    (
                        shell.h0_response.coeff.as_slice(),
                        shell.h0_response.dcoeff_dq.as_slice(),
                        shell.h0_response.dcoeff_dcn.as_slice(),
                        second,
                    )
                } else {
                    let second = shell
                        .second_response
                        .as_ref()
                        .expect("need_hessian shells carry second_response");
                    (
                        shell.coefficients.as_slice(),
                        shell.response.dcoeff_dq.as_slice(),
                        shell.response.dcoeff_dcn.as_slice(),
                        second,
                    )
                };
                let build_functions = |vector: &[f64]| {
                    if use_h0_basis {
                        shell.h0_cartesian_functions(vector)
                    } else {
                        shell.cartesian_functions(vector)
                    }
                };
                let functions = build_functions(coefficients);
                let (_value, main_grad) = projector_pair_value_and_grad(
                    &projector_functions,
                    &functions,
                    spec.angular,
                    shell.angular_momentum,
                )?;
                let have_dq = dq_vector.iter().any(|v| *v != 0.0);
                let have_dcn = dcn_vector.iter().any(|v| *v != 0.0);
                let dq_pair = have_dq
                    .then(|| {
                        projector_pair_value_and_grad(
                            &projector_functions,
                            &build_functions(dq_vector),
                            spec.angular,
                            shell.angular_momentum,
                        )
                    })
                    .transpose()?;
                let dcn_pair = have_dcn
                    .then(|| {
                        projector_pair_value_and_grad(
                            &projector_functions,
                            &build_functions(dcn_vector),
                            spec.angular,
                            shell.angular_momentum,
                        )
                    })
                    .transpose()?;
                let second_block = |vector: &[f64]| -> Result<Option<Matrix>> {
                    vector
                        .iter()
                        .any(|v| *v != 0.0)
                        .then(|| {
                            projector_pair_value(
                                &projector_functions,
                                &build_functions(vector),
                                spec.angular,
                                shell.angular_momentum,
                            )
                        })
                        .transpose()
                };
                let q2_block = second_block(&second.d2coeff_dq2)?;
                let qcn_block = second_block(&second.d2coeff_dqdcn)?;
                let cn2_block = second_block(&second.d2coeff_dcn2)?;

                let atom_a = spec.atom_index;
                let atom_b = shell.atom_index;
                let same_center = atom_a == atom_b;
                let (ao_offset, ao_count) = (shell.ao_offset, shell.ao_count);

                // Position second derivatives (PP), projector-center pair block.
                let h_aa = if same_center {
                    None
                } else {
                    let (h_aa, _h_ab) = raw_block_deriv2_wrt_centers_from_functions(
                        &projector_functions,
                        &functions,
                        spec.angular,
                        shell.angular_momentum,
                    )?;
                    Some(
                        h_aa.into_iter()
                            .map(|mut block| {
                                apply_acp_projector_spherical_scale(&mut block, spec.angular)
                                    .map(|_| block)
                            })
                            .collect::<Result<Vec<Matrix>>>()?,
                    )
                };

                // ds: position (two centers, σ = +A / −B) + dense coefficient response.
                if !same_center {
                    for axis in 0..3 {
                        scatter_block(
                            &mut ds[3 * atom_a + axis],
                            &main_grad[axis],
                            1.0,
                            row_offset,
                            row_count,
                            ao_offset,
                            ao_count,
                        );
                        scatter_block(
                            &mut ds[3 * atom_b + axis],
                            &main_grad[axis],
                            -1.0,
                            row_offset,
                            row_count,
                            ao_offset,
                            ao_count,
                        );
                    }
                }
                for dof in 0..ndof {
                    if let Some((block, _)) = &dq_pair {
                        scatter_block(
                            &mut ds[dof],
                            block,
                            dq_dr[atom_b][dof],
                            row_offset,
                            row_count,
                            ao_offset,
                            ao_count,
                        );
                    }
                    if let Some((block, _)) = &dcn_pair {
                        scatter_block(
                            &mut ds[dof],
                            block,
                            dcn_dr[atom_b][dof],
                            row_offset,
                            row_count,
                            ao_offset,
                            ao_count,
                        );
                    }
                }

                // PP channel: hdot[aa][ab] = A : h_aa[aa,ab], scatter into the 4 blocks.
                if let Some(h_aa) = &h_aa {
                    let mut hdot = [[0.0f64; 3]; 3];
                    for axis_a in 0..3 {
                        for axis_b in 0..3 {
                            hdot[axis_a][axis_b] = blockdot(
                                row_offset,
                                row_count,
                                ao_offset,
                                ao_count,
                                &h_aa[3 * axis_a + axis_b],
                            );
                        }
                    }
                    for (sign_a, atom_i) in [(1.0, atom_a), (-1.0, atom_b)] {
                        for (sign_b, atom_j) in [(1.0, atom_a), (-1.0, atom_b)] {
                            let sign = sign_a * sign_b;
                            for axis_a in 0..3 {
                                for axis_b in 0..3 {
                                    hessian[(3 * atom_i + axis_a, 3 * atom_j + axis_b)] +=
                                        sign * hdot[axis_a][axis_b];
                                }
                            }
                        }
                    }
                }

                // PC channel (both orderings): A : (dq/dcn position grad) × driver.
                if !same_center {
                    let gq = dq_pair.as_ref().map(|(_, grads)| {
                        [
                            blockdot(row_offset, row_count, ao_offset, ao_count, &grads[0]),
                            blockdot(row_offset, row_count, ao_offset, ao_count, &grads[1]),
                            blockdot(row_offset, row_count, ao_offset, ao_count, &grads[2]),
                        ]
                    });
                    let gc = dcn_pair.as_ref().map(|(_, grads)| {
                        [
                            blockdot(row_offset, row_count, ao_offset, ao_count, &grads[0]),
                            blockdot(row_offset, row_count, ao_offset, ao_count, &grads[1]),
                            blockdot(row_offset, row_count, ao_offset, ao_count, &grads[2]),
                        ]
                    });
                    if gq.is_some() || gc.is_some() {
                        for (sign, atom_i) in [(1.0, atom_a), (-1.0, atom_b)] {
                            for axis in 0..3 {
                                let p = 3 * atom_i + axis;
                                let gqa = gq.map(|g| g[axis]).unwrap_or(0.0);
                                let gca = gc.map(|g| g[axis]).unwrap_or(0.0);
                                if gqa == 0.0 && gca == 0.0 {
                                    continue;
                                }
                                for dof in 0..ndof {
                                    let val = sign
                                        * (gqa * dq_dr[atom_b][dof] + gca * dcn_dr[atom_b][dof]);
                                    if val == 0.0 {
                                        continue;
                                    }
                                    hessian[(p, dof)] += val;
                                    hessian[(dof, p)] += val;
                                }
                            }
                        }
                    }
                }

                // CC channel: accumulate per-AO-atom coefficients (grouped over shells).
                if let Some(block) = &q2_block {
                    cc_q2[atom_b] += blockdot(row_offset, row_count, ao_offset, ao_count, block);
                }
                if let Some(block) = &qcn_block {
                    cc_qcn[atom_b] += blockdot(row_offset, row_count, ao_offset, ao_count, block);
                }
                if let Some(block) = &cn2_block {
                    cc_cn2[atom_b] += blockdot(row_offset, row_count, ao_offset, ao_count, block);
                }
                if let Some((block, _)) = &dq_pair {
                    cc_dq[atom_b] += blockdot(row_offset, row_count, ao_offset, ao_count, block);
                }
                if let Some((block, _)) = &dcn_pair {
                    cc_dcn[atom_b] += blockdot(row_offset, row_count, ao_offset, ao_count, block);
                }
            }
        }
        row_offset += row_count;
    }

    // ---- CC channel: per-AO-atom driver outer products + driver 2nd derivatives. ----
    for atom_b in 0..nat {
        let (c_q2, c_qcn, c_cn2, c_dq, c_dcn) = (
            cc_q2[atom_b],
            cc_qcn[atom_b],
            cc_cn2[atom_b],
            cc_dq[atom_b],
            cc_dcn[atom_b],
        );
        if c_q2 != 0.0 || c_qcn != 0.0 || c_cn2 != 0.0 {
            let dqv = &dq_dr[atom_b];
            let cnv = &dcn_dr[atom_b];
            for a in 0..ndof {
                let (qa, ca) = (dqv[a], cnv[a]);
                if qa == 0.0 && ca == 0.0 {
                    continue;
                }
                for b in 0..ndof {
                    let (qb, cb) = (dqv[b], cnv[b]);
                    hessian[(a, b)] +=
                        c_q2 * qa * qb + c_qcn * (qa * cb + ca * qb) + c_cn2 * ca * cb;
                }
            }
        }
        if c_dq != 0.0 {
            let d2 = &d2q_dr[atom_b];
            for a in 0..ndof {
                for b in 0..ndof {
                    hessian[(a, b)] += c_dq * d2[a][b];
                }
            }
        }
        if c_dcn != 0.0 {
            let d2 = &d2cn_dr[atom_b];
            for a in 0..ndof {
                for b in 0..ndof {
                    hessian[(a, b)] += c_dcn * d2[a][b];
                }
            }
        }
    }

    // ---- S_a·S_b first-derivative cross via the low-rank density factor. ----
    let factor = density_low_rank_factor(density)?;
    let projected: Vec<Matrix> = ds
        .par_iter()
        .map(|m| m.mul(&factor))
        .collect::<Result<Vec<_>>>()?;
    drop(ds);
    let rank = factor.ncols();
    let cross_rows: Vec<Vec<f64>> = (0..ndof)
        .into_par_iter()
        .map(|a| {
            let ya = &projected[a];
            (0..ndof)
                .map(|b| {
                    let yb = &projected[b];
                    let mut sum = 0.0;
                    for p in 0..total_rows {
                        let w = weights[p];
                        if w == 0.0 {
                            continue;
                        }
                        let mut inner = 0.0;
                        for k in 0..rank {
                            inner += ya[(p, k)] * yb[(p, k)];
                        }
                        sum += w * inner;
                    }
                    2.0 * sum
                })
                .collect()
        })
        .collect();
    for (a, row) in cross_rows.iter().enumerate() {
        for (b, value) in row.iter().enumerate() {
            hessian[(a, b)] += value;
        }
    }

    drop(acp_scope);
    Ok(hessian)
}

/// Scatter `scale · block` (a `row_count × ao_count` per-pair block) into the
/// `(row_offset.., ao_offset..)` window of a full `total_rows × nao` target.
fn scatter_block(
    target: &mut Matrix,
    block: &Matrix,
    scale: f64,
    row_offset: usize,
    row_count: usize,
    ao_offset: usize,
    ao_count: usize,
) {
    if scale == 0.0 {
        return;
    }
    for row in 0..row_count {
        for col in 0..ao_count {
            target[(row_offset + row, ao_offset + col)] += scale * block[(row, col)];
        }
    }
}

/// Low-rank symmetric factor `L` (`nao × rank`) of a PSD density matrix with
/// `P ≈ L Lᵀ`: eigendecompose `P`, keep the eigenpairs with `λ > tol`, and set
/// `L[:,k] = √λ_k · v_k`. Collapses the ACP `Σ_p w_p s_{p,a}ᵀ P s_{p,b}` cross term
/// from `O(nproj·nao²)` to `O(nproj·nao·rank)` (`rank` = number of occupied-ish
/// orbitals). The converged total density is PSD by construction
/// (`P = Σ n_i |ψ_i⟩⟨ψ_i|`, `n_i ∈ [0,2]`); rounding-negative eigenvalues are dropped.
fn density_low_rank_factor(density: &Matrix) -> Result<Matrix> {
    let nao = density.nrows();
    let mut symmetric = density.clone();
    symmetric.symmetrize();
    let eigen = crate::scf::generalized_symmetric_eigen(&symmetric, &Matrix::identity(nao))?;
    let lambda_max = eigen.values.iter().fold(0.0_f64, |m, &v| m.max(v.abs()));
    let tol = (lambda_max * 1.0e-12).max(1.0e-14);
    let columns: Vec<usize> = eigen
        .values
        .iter()
        .enumerate()
        .filter(|&(_, &v)| v > tol)
        .map(|(j, _)| j)
        .collect();
    let mut factor = Matrix::zeros(nao, columns.len());
    for (k, &j) in columns.iter().enumerate() {
        let scale = eigen.values[j].sqrt();
        for mu in 0..nao {
            factor[(mu, k)] = scale * eigen.vectors[(mu, j)];
        }
    }
    Ok(factor)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::calculator::GxtbCalculator;
    use crate::formula::acp_energy_fock_weighted;
    use crate::molecule::Atom;

    fn atom(z: u8, position: [f64; 3]) -> Atom {
        Atom {
            atomic_number: z,
            position,
        }
    }

    /// Slightly distorted water (bohr) so no ACP block sits at a symmetry stationary
    /// point; H and O both carry active ACP projectors, so the term is exercised.
    fn water() -> Molecule {
        Molecule::new(
            vec![
                atom(8, [0.0, 0.0, 0.0]),
                atom(1, [0.13, 1.43, 1.06]),
                atom(1, [-0.17, -1.40, 1.05]),
            ],
            0,
        )
        .expect("water molecule")
    }

    fn calculator() -> GxtbCalculator {
        let parameters = ParameterStore::from_path("data/parameters").expect("parameters");
        GxtbCalculator::new(parameters)
    }

    /// Production ACP frozen-density energy `E = Tr(P . S_proj(R)^T W S_proj(R))` with
    /// a FROZEN density `P`, rebuilding `S_proj` (positions + dynamic q-vSZP
    /// coefficients) at the displaced geometry via the exact production recipe. This
    /// is the reference the wrapper's Hessian must reproduce as a 4-corner FD.
    fn frozen_acp_energy(
        parameters: &ParameterStore,
        molecule: &Molecule,
        options: &GeneratedScfOptions,
        weights: &[f64],
        density: &Matrix,
        shifts: &[(usize, f64)],
    ) -> f64 {
        let overlap = projector_overlap_displaced(parameters, molecule, options, shifts)
            .expect("displaced projector overlap");
        acp_energy_fock_weighted(&overlap, weights, density)
            .expect("acp energy")
            .energy
    }

    /// ELEMENTWISE gate: the fully-analytic projector-overlap derivatives
    /// (base / ds_dr / d2s, PP+PC+CC composition) vs the production base and
    /// the semi-analytic FD builders kept as the reference.
    #[test]
    fn acp_projector_overlap_derivatives_analytic_match_fd() {
        let calc = calculator();
        let molecule = water();
        let options = GeneratedScfOptions::default();
        let parameters = calc.parameters();
        let ndof = 3 * molecule.len();

        let analytic =
            projector_overlap_derivatives_analytic(parameters, &molecule, &options, 1.0e-3)
                .expect("analytic ACP derivatives")
                .expect("water has active ACP projectors");
        let (base, weights) = build_projector_overlap(parameters, &molecule, &options)
            .expect("production base")
            .expect("active ACP");
        let nproj = base.nrows();
        let nao = base.ncols();
        assert_eq!(analytic.base.nrows(), nproj);
        assert_eq!(analytic.weights, weights);

        let mut worst_base = 0.0_f64;
        for p in 0..nproj {
            for mu in 0..nao {
                worst_base = worst_base.max((analytic.base[(p, mu)] - base[(p, mu)]).abs());
            }
        }

        let ds_fd = projector_overlap_first_derivatives(
            parameters, &molecule, &options, nproj, nao, 1.0e-3,
        )
        .expect("FD first derivatives");
        let mut worst_ds = 0.0_f64;
        for a in 0..ndof {
            for p in 0..nproj {
                for mu in 0..nao {
                    worst_ds = worst_ds.max((analytic.ds[a][(p, mu)] - ds_fd[a][(p, mu)]).abs());
                }
            }
        }

        let d2s_fd =
            projector_overlap_second_derivatives_fd(parameters, &molecule, &options, &base, 1.0e-3)
                .expect("FD second derivatives");
        let mut worst_d2s = 0.0_f64;
        for a in 0..ndof {
            for b in 0..ndof {
                for p in 0..nproj {
                    for mu in 0..nao {
                        worst_d2s = worst_d2s
                            .max((analytic.d2s[a][b][(p, mu)] - d2s_fd[a][b][(p, mu)]).abs());
                    }
                }
            }
        }

        eprintln!(
            "ACP analytic derivatives vs FD: base {worst_base:.3e}, ds {worst_ds:.3e}, d2s \
             {worst_d2s:.3e}"
        );
        assert!(worst_base < 1.0e-12, "base mismatch {worst_base:.3e}");
        assert!(worst_ds < 1.0e-6, "ds mismatch {worst_ds:.3e}");
        assert!(worst_d2s < 1.0e-4, "d2s mismatch {worst_d2s:.3e}");
    }

    #[test]
    fn acp_molecular_frozen_density_hessian_matches_energy_finite_difference() {
        let calc = calculator();
        let molecule = water();
        let scf_options = GeneratedScfOptions::default();
        let parameters = calc.parameters();

        let generated = calc
            .generate_scf_state(&molecule, scf_options.clone())
            .expect("scf state");
        let state = &generated.electronic_state;
        let density = state.density.as_ref().expect("density").clone();

        // ACP must be active for water (decisive: validate the real production term).
        let (base_overlap, weights) = build_projector_overlap(parameters, &molecule, &scf_options)
            .expect("projector overlap")
            .expect("water has active ACP projectors");
        assert!(
            !weights.is_empty() && weights.iter().any(|w| *w != 0.0),
            "expected non-trivial ACP projector weights for water"
        );

        let step = ACP_FD_STEP_BOHR;
        let context = crate::hessian::overlap::RawOverlapHessianContext::build(
            calc.parameters(),
            &molecule,
            &scf_options,
            step,
        )
        .expect("raw-overlap context");
        let analytic = acp_molecular_frozen_density_hessian(
            &context,
            parameters,
            &molecule,
            &scf_options,
            &density,
        )
        .expect("acp molecular hessian");

        let ndof = 3 * molecule.len();
        assert_eq!(analytic.nrows(), ndof);
        assert_eq!(analytic.ncols(), ndof);
        // Weights are geometry-frozen; base overlap only sanity-checks the shape.
        assert_eq!(base_overlap.ncols(), density.nrows());

        // 4-corner FD of the frozen-density ACP energy. Spot-check a diagonal, a
        // same-atom cross, and an inter-atom cross (covers the projector-centre, the
        // AO-centre, and the mixed channels). The residual is dominated by the
        // semi-analytic d2s finite-difference truncation (step 1e-3 bohr).
        let h = 2.0e-3;
        let mut max_residual = 0.0f64;
        for &(a, b) in &[
            (0usize, 0usize),
            (2usize, 2usize),
            (0usize, 2usize),
            (3usize, 7usize),
            (3usize, 3usize),
            (6usize, 8usize),
        ] {
            let corner = |sa: f64, sb: f64| {
                frozen_acp_energy(
                    parameters,
                    &molecule,
                    &scf_options,
                    &weights,
                    &density,
                    &[(a, sa * h), (b, sb * h)],
                )
            };
            let fd = (corner(1.0, 1.0) - corner(1.0, -1.0) - corner(-1.0, 1.0)
                + corner(-1.0, -1.0))
                / (4.0 * h * h);
            let residual = (analytic[(a, b)] - fd).abs();
            max_residual = max_residual.max(residual);
            assert!(
                residual < 1.0e-3,
                "ACP molecular frozen H[{a}][{b}] = {} vs fd {fd} (residual {residual:.3e})",
                analytic[(a, b)]
            );
            // Hessian symmetry (the bilinear form is symmetric in a<->b).
            assert!(
                (analytic[(a, b)] - analytic[(b, a)]).abs() < 1.0e-9,
                "ACP molecular frozen H not symmetric at ({a},{b})"
            );
        }
        eprintln!("acp_molecular_frozen_density_hessian max FD residual = {max_residual:.3e}");
    }
}
