// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! The ACP Hessian at fixed density on the image kernels.
//!
//! With the projector overlaps `B_pμ`, summed over the images, and the levels
//! `w_p`, the energy is `Σ_p w_p B_p P B_pᵀ`, and
//!
//! ```text
//!   ∂²E = Σ_pμ A_pμ ∂²B_pμ + 2 Σ_p w_p ∂B_p P ∂B_pᵀ,   A = 2 w B P.
//! ```
//!
//! The first sum is one contraction per pair of a projector and a shell
//! ([`PairCurvature`]). In the second, a row of `∂B` moves with five numbers of
//! the shell's atom: its position relative to the projector, its charge and its
//! coordination number. The products are formed once per projector over those
//! five and spread over the geometry afterwards.

use rayon::prelude::*;

use super::overlap::RawOverlapHessianContext;
use crate::error::Result;
use crate::formula::spherical_shell_size;
use crate::integrals::image_folds::{Motion, general_route_requested, image_displacements};
use crate::integrals::image_kernel::{KernelShell, shell_forms};
use crate::integrals::pair_curvature::{
    PairCurvature, PairSecond, SecondDerivatives, coefficient_magnitudes,
};
use crate::integrals::{
    GeneratedScfOptions, active_acp_projectors, fold_acp_projector_shell, periodic_acp_cutoff,
};
use crate::matrix::Matrix;
use crate::molecule::Molecule;
use crate::parameters::GxtbParameterView;

/// The numbers of an atom that a projector overlap follows: position, charge,
/// coordination number.
const MOTIONS: usize = 5;

/// The ACP Hessian for the total `density`; `None` where the kernels do not
/// apply.
pub(crate) fn acp_hessian(
    context: &RawOverlapHessianContext,
    view: &GxtbParameterView<'_>,
    molecule: &Molecule,
    options: &GeneratedScfOptions,
    density: &Matrix,
) -> Result<Option<Matrix>> {
    if general_route_requested() || crate::diagnostics::flag("DIAG_ACP_NO_RESPONSE") {
        return Ok(None);
    }
    let nat = molecule.len();
    let shells = context.shells();
    let nao = context.nao();
    let h0 = crate::diagnostics::env_flag("ACP_H0BASIS");
    let specs = active_acp_projectors(view, molecule, options);
    if specs.is_empty() {
        return Ok(Some(Matrix::zeros(3 * nat, 3 * nat)));
    }
    let Some(magnitudes) = shells
        .iter()
        .map(|shell| coefficient_magnitudes(shell, h0))
        .collect::<Option<Vec<_>>>()
    else {
        return Ok(None);
    };
    let cutoff = periodic_acp_cutoff(specs.iter().map(|spec| spec.exponent), shells);
    let images = match molecule.cell() {
        Some(cell) => crate::periodic::lattice_translations_within(
            cell,
            cutoff,
            crate::periodic::pair_margin(cell, molecule.atoms()),
        )?,
        None => crate::periodic::HOME_IMAGE.to_vec(),
    };
    let mut offsets = Vec::with_capacity(specs.len());
    let mut rows = 0;
    for spec in &specs {
        offsets.push(rows);
        rows += spherical_shell_size(spec.angular);
    }
    let centre = |atom: usize| molecule.atoms()[atom].position;

    // B, and its rows by the five motions of the shell's atom.
    let folded: Option<Vec<Vec<[Matrix; 1 + MOTIONS]>>> = specs
        .par_iter()
        .map(|spec| {
            shells
                .iter()
                .map(|shell| {
                    let fold = fold_acp_projector_shell(
                        (spec.angular, centre(spec.atom_index), &[spec.exponent]),
                        shell,
                        h0,
                        &images,
                        cutoff,
                        Motion::centre(spec.atom_index != shell.atom_index),
                        [true, true],
                    )?;
                    let empty = || Matrix::zeros(fold.value.nrows(), fold.value.ncols());
                    // `direct` is by the projector; the shell moves against it.
                    let [x, y, z] = match &fold.direct {
                        Some(direct) => [0, 1, 2].map(|axis| direct[axis].scaled(-1.0)),
                        None => [empty(), empty(), empty()],
                    };
                    let [_, _, charge, coordination] = fold.responses;
                    let [charge, coordination] = [charge, coordination].map(|m| {
                        m.unwrap_or_else(|| Matrix::zeros(fold.value.nrows(), fold.value.ncols()))
                    });
                    Some([fold.value, x, y, z, charge, coordination])
                })
                .collect()
        })
        .collect();
    let Some(folded) = folded else {
        return Ok(None);
    };
    let mut base = Matrix::zeros(rows, nao);
    for (&offset, blocks) in offsets.iter().zip(&folded) {
        for (shell, [value, ..]) in shells.iter().zip(blocks) {
            for row in 0..value.nrows() {
                for col in 0..value.ncols() {
                    base[(offset + row, shell.ao_offset + col)] = value[(row, col)];
                }
            }
        }
    }
    let projected = base.mul(density)?;

    let mut sum = SecondDerivatives::new(nat);
    // Σ A ∂²B.
    let seconds: Option<Vec<Vec<PairSecond>>> = specs
        .par_iter()
        .zip(&offsets)
        .map(|(spec, &offset)| {
            shells
                .iter()
                .zip(&magnitudes)
                .map(|(shell, magnitudes)| {
                    let exponents = if h0 { &shell.h0_exponents } else { &shell.exponents };
                    let derivatives = spec.atom_index != shell.atom_index;
                    let mut pair = PairCurvature::new(
                        KernelShell {
                            angular_momentum: spec.angular,
                            exponents: &[spec.exponent],
                        },
                        KernelShell {
                            angular_momentum: shell.angular_momentum,
                            exponents,
                        },
                        spec.angular..spec.angular + 1,
                        (&[1.0], magnitudes),
                        derivatives,
                    )?;
                    let displacements: Vec<[f64; 3]> =
                        image_displacements(centre(spec.atom_index), shell.center, &images)
                            .filter(|(image, _, r2)| image.is_home() || r2.sqrt() <= cutoff)
                            .map(|(_, displacement, _)| displacement)
                            .collect();
                    pair.add(&displacements);
                    let mut block = Vec::new();
                    for row in offset..offset + spherical_shell_size(spec.angular) {
                        for col in shell.ao_offset..shell.ao_offset + shell.ao_count {
                            block.push(2.0 * spec.level * projected[(row, col)]);
                        }
                    }
                    let forms = [spec.angular, shell.angular_momentum]
                        .map(|l| &shell_forms(l).shell.value);
                    let mut weight = pair.weight();
                    weight.add(&block, forms[0], forms[1], 1.0);
                    PairSecond::of_fixed_left(&pair.contract(&weight), shell, h0, derivatives)
                })
                .collect()
        })
        .collect();
    let Some(seconds) = seconds else {
        return Ok(None);
    };
    for (spec, pairs) in specs.iter().zip(&seconds) {
        for (shell, pair) in shells.iter().zip(pairs) {
            sum.add(spec.atom_index, shell.atom_index, pair);
        }
    }

    // 2 Σ w ∂B P ∂Bᵀ, per projector over the motions of the atoms.
    let forms: Vec<Matrix> = specs
        .par_iter()
        .zip(&folded)
        .map(|(spec, blocks)| {
            let count = MOTIONS * nat;
            let functions = spherical_shell_size(spec.angular);
            let mut form = Matrix::zeros(count, count);
            for row in 0..functions {
                // P · ∂B_pᵀ by motion.
                let mut half = Matrix::zeros(count, nao);
                for (shell, blocks) in shells.iter().zip(blocks) {
                    for (motion, block) in blocks[1..].iter().enumerate() {
                        let first = (MOTIONS * shell.atom_index + motion) * nao;
                        let target = &mut half.data_mut()[first..first + nao];
                        for col in 0..shell.ao_count {
                            let value = block[(row, col)];
                            if value == 0.0 {
                                continue;
                            }
                            let first = (shell.ao_offset + col) * nao;
                            let source = &density.data()[first..first + nao];
                            for (sum, p) in target.iter_mut().zip(source) {
                                *sum += value * p;
                            }
                        }
                    }
                }
                for m in 0..count {
                    let half = &half.data()[m * nao..(m + 1) * nao];
                    for (shell, blocks) in shells.iter().zip(blocks) {
                        let half = &half[shell.ao_offset..shell.ao_offset + shell.ao_count];
                        for (motion, block) in blocks[1..].iter().enumerate() {
                            let product: f64 =
                                half.iter().enumerate().map(|(col, h)| h * block[(row, col)]).sum();
                            form[(m, MOTIONS * shell.atom_index + motion)] += product;
                        }
                    }
                }
            }
            spread(&form, spec.atom_index, nat, spec.level)
        })
        .collect();
    for form in &forms {
        sum.add_quadratic_form(form, 2.0);
    }
    sum.finish(context.drivers()).map(Some)
}

/// `level · form` over the motions of the atoms relative to the projector on
/// `atom`, as a form in the `3N` positions, then charge and coordination number
/// of every atom.
fn spread(form: &Matrix, atom: usize, nat: usize, level: f64) -> Matrix {
    let mut out = Matrix::zeros(MOTIONS * nat, MOTIONS * nat);
    // The motions behind index `m`: a relative position belongs to two atoms.
    let targets = |m: usize| -> [(usize, f64); 2] {
        let (moved, motion) = (m / MOTIONS, m % MOTIONS);
        if motion < 3 {
            [(3 * moved + motion, 1.0), (3 * atom + motion, -1.0)]
        } else {
            [(3 * nat + 2 * moved + motion - 3, 1.0), (0, 0.0)]
        }
    };
    for m in 0..form.nrows() {
        for n in 0..form.ncols() {
            let value = level * form[(m, n)];
            if value == 0.0 {
                continue;
            }
            for (row, left) in targets(m) {
                for (column, right) in targets(n) {
                    out[(row, column)] += left * right * value;
                }
            }
        }
    }
    out
}
