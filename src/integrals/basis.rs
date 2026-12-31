// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! q-vSZP shell basis construction and overlap-matrix assembly.

use super::*;

pub(crate) fn build_shell_basis(
    parameters: &ParameterStore,
    molecule: &Molecule,
    coordination: &[f64],
    h0_coordination: &[f64],
    atom_charges: &[f64],
    options: &GeneratedScfOptions,
) -> Result<Vec<ShellBasis>> {
    // The H0 shell levels are NN-shiftable, so this view carries the model.
    let view = parameters.gxtb_with_shifts(options.nn_shift_view());
    let mut shell_basis = Vec::new();
    let mut ao_offset = 0usize;

    for (atom_index, atom) in molecule.atoms().iter().enumerate() {
        let z = atom.atomic_number;
        let nshell = view.qvszp_nshell(z)?;
        if nshell == 0 {
            return Err(GxtbError::InvalidInput(format!(
                "q-vSZP nshell for Z={z} must be positive"
            )));
        }
        for shell0 in 0..nshell {
            let angular_momentum =
                usize::try_from(view.qvszp_ang_shell(z, shell0)?).map_err(|_| {
                    GxtbError::InvalidInput(format!(
                        "q-vSZP angular momentum for Z={z}, shell {shell0} is negative"
                    ))
                })?;
            if angular_momentum > options.max_angular_momentum {
                continue;
            }
            let reference_occupation =
                required_finite_parameter("ps_reference_occ", view.reference_occ(z, shell0)?)?;
            let n_prim = view.qvszp_n_prim(z, shell0)?;
            if reference_occupation <= 1.0e-12 && !options.include_zero_reference_basis_shells {
                continue;
            }
            if n_prim == 0 || n_prim > crate::parameters::QVSZP_MAX_PRIMITIVES {
                return Err(GxtbError::InvalidInput(format!(
                    "q-vSZP primitive count for Z={z}, shell {shell0} must be in 1..={}",
                    crate::parameters::QVSZP_MAX_PRIMITIVES
                )));
            }
            let (exponents, c0, c1) = qvszp_primitive_tables(&view, z, shell0, n_prim)?;
            let metric = primitive_metric(&exponents, angular_momentum, atom.position)?;
            let q = atom_charges[atom_index];
            let basis_cn = coordination[atom_index];
            // The H0 self-energy CN shift uses the general g-xTB erf CN, not
            // the q-vSZP basis CN that drives the coefficient response.
            let h0_shell_cn = options
                .h0_shell_coordination_override
                .as_ref()
                .map(|values| values[atom_index])
                .unwrap_or(h0_coordination[atom_index]);
            let response = if let Some(qeff) = &options.basis_qeff_override {
                qvszp_dynamic_coefficients_from_qeff(&c0, &c1, &metric, qeff[atom_index])?
            } else {
                qvszp_response_required(
                    &view,
                    z,
                    &c0,
                    &c1,
                    &metric,
                    q,
                    basis_cn,
                    options.use_h0_scaled_qvszp_basis_response,
                )?
            };
            // H0-specific basis: exponents scaled by ps_h0_qvszp_exp_scal and
            // the dynamic contraction rebuilt with the pa_h0_qvszp_*_scal
            // charge-response factors over the scaled-exponent metric.
            let h0_exp_scale = view.qvszp_exp_scale_for_atom(z, shell0, atom_index)?;
            let h0_exp_scale = if h0_exp_scale.is_finite() && h0_exp_scale > 0.0 {
                h0_exp_scale
            } else {
                1.0
            };
            let h0_exponents: Vec<f64> = exponents
                .iter()
                .map(|exponent| exponent * h0_exp_scale)
                .collect();
            let h0_metric = primitive_metric(&h0_exponents, angular_momentum, atom.position)?;
            let h0_response = if let Some(qeff) = &options.basis_qeff_override {
                qvszp_dynamic_coefficients_from_qeff(&c0, &c1, &h0_metric, qeff[atom_index])?
            } else {
                qvszp_response_required(&view, z, &c0, &c1, &h0_metric, q, basis_cn, true)?
            };
            // q-vSZP coefficient second derivatives for the analytic overlap
            // Hessian (Phase 5). Only built on the Hessian path, and only for the
            // real charge-response basis (the qeff-override probe has no response).
            let build_second = options.need_hessian && options.basis_qeff_override.is_none();
            let second_response = if build_second {
                Some(qvszp_second_response_required(
                    &view,
                    z,
                    &c0,
                    &c1,
                    &metric,
                    q,
                    basis_cn,
                    options.use_h0_scaled_qvszp_basis_response,
                )?)
            } else {
                None
            };
            let h0_second_response = if build_second {
                Some(qvszp_second_response_required(
                    &view, z, &c0, &c1, &h0_metric, q, basis_cn, true,
                )?)
            } else {
                None
            };
            let h0_shell = view.h0_shell_for_atom(z, shell0, atom_index)?;
            let level = h0_shell_level(h0_shell.selfenergy, h0_shell.cn_shift, h0_shell_cn);
            if crate::diagnostics::flag("DIAG_DUMP_H0LEVEL") {
                eprintln!(
                    "H0LEVEL atom={atom_index} z={z} l={angular_momentum} selfE={:.6} cn_shift={:.6} cn={h0_shell_cn:.4} level={level:.6}",
                    h0_shell.selfenergy, h0_shell.cn_shift
                );
            }
            let eht_shell = EhtShell {
                atom: atom_index,
                angular_momentum,
                level,
                wolfsberg: h0_shell.kshell,
                shpoly_element: h0_shell.shpoly2_element,
                shpoly_shell: h0_shell.shpoly2_shell,
                // Shell-polynomial covalent radius is the H0 "slightly adapted
                // Pyykkö" array (q-vSZP covalent radii with H/F/Ne overrides),
                // derived from the reference implementation's get_hamiltonian — NOT the CN radius.
                covalent_radius: view.h0_anisotropy_radius(z)?,
                hamiltonian_scale: view.h0_hamiltonian_diatomic_scale(z, angular_momentum)?,
            };
            let ao_count = spherical_shell_size(angular_momentum);
            shell_basis.push(ShellBasis {
                atom_index,
                atomic_number: z,
                shell0,
                angular_momentum,
                center: atom.position,
                exponents,
                coefficients: response.coeff.clone(),
                response,
                second_response,
                h0_exponents,
                h0_response,
                h0_second_response,
                ao_offset,
                ao_count,
                h0_shell: eht_shell,
                shell_level_derivative_factor: h0_shell_level_deriv_cn(h0_shell.cn_shift),
                reference_occupation,
                diatomic_channels: [
                    view.h0_diatomic_scale(z, 0)?,
                    view.h0_diatomic_scale(z, 1)?,
                    view.h0_diatomic_scale(z, 2)?,
                ],
            });
            ao_offset += ao_count;
        }
    }

    Ok(shell_basis)
}

pub(crate) fn qvszp_primitive_tables(
    view: &GxtbParameterView<'_>,
    z: u8,
    shell0: usize,
    n_prim: usize,
) -> Result<(Vec<f64>, Vec<f64>, Vec<f64>)> {
    let exp_scale = view.qvszp_scaling(z)?.exp_scale[shell0];
    if !exp_scale.is_finite() || exp_scale < 0.0 {
        return Err(GxtbError::InvalidInput(format!(
            "q-vSZP exponent scale for Z={z}, shell {shell0} must be non-negative and finite"
        )));
    }
    let mut exponents = Vec::with_capacity(n_prim);
    let mut c0 = Vec::with_capacity(n_prim);
    let mut c1 = Vec::with_capacity(n_prim);
    for primitive in 0..n_prim {
        let exponent = view.qvszp_exponent(z, shell0, primitive)?;
        if !exponent.is_finite() || exponent <= 0.0 {
            return Err(GxtbError::InvalidInput(format!(
                "q-vSZP exponent for Z={z}, shell {shell0}, primitive {primitive} must be positive and finite"
            )));
        }
        let coefficient = view.qvszp_coefficient(z, shell0, primitive)?;
        if !coefficient.is_finite() {
            return Err(GxtbError::InvalidInput(format!(
                "q-vSZP coefficient for Z={z}, shell {shell0}, primitive {primitive} must be finite"
            )));
        }
        let coefficient_env = view.qvszp_coefficient_env(z, shell0, primitive)?;
        if !coefficient_env.is_finite() {
            return Err(GxtbError::InvalidInput(format!(
                "q-vSZP environment coefficient for Z={z}, shell {shell0}, primitive {primitive} must be finite"
            )));
        }
        exponents.push(exponent);
        c0.push(coefficient);
        c1.push(coefficient_env);
    }
    Ok((exponents, c0, c1))
}

pub(crate) fn qvszp_response_required(
    view: &GxtbParameterView<'_>,
    z: u8,
    c0: &[f64],
    c1: &[f64],
    metric: &Matrix,
    q: f64,
    cn: f64,
    use_h0_scaled_response: bool,
) -> Result<QvszpCoefficientResponse> {
    let base_k0 = view.qvszp_p_k0(z)?;
    let k1 = view.qvszp_p_k1(z)?;
    let base_k2 = view.qvszp_p_k2(z)?;
    let base_k3 = view.qvszp_p_k3(z)?;
    let (k0, k2, k3) = if use_h0_scaled_response {
        let scaling = view.qvszp_scaling(z)?;
        (
            base_k0 * scaling.k0,
            base_k2 * scaling.k2,
            base_k3 * scaling.k3,
        )
    } else {
        (base_k0, base_k2, base_k3)
    };
    qvszp_dynamic_coefficients(c0, c1, metric, q, cn, k0, k1, k2, k3)
}

/// Second-derivative companion to [`qvszp_response_required`]: the q-vSZP
/// coefficient second derivatives w.r.t. the drivers `(q, CN)`, for the analytic
/// overlap Hessian. Uses the exact same `(k0,k1,k2,k3)` (and H0 scaling) as the
/// first-order response so the two are consistent.
pub(crate) fn qvszp_second_response_required(
    view: &GxtbParameterView<'_>,
    z: u8,
    c0: &[f64],
    c1: &[f64],
    metric: &Matrix,
    q: f64,
    cn: f64,
    use_h0_scaled_response: bool,
) -> Result<crate::formula::qvszp::QvszpCoefficientSecondResponse> {
    let base_k0 = view.qvszp_p_k0(z)?;
    let k1 = view.qvszp_p_k1(z)?;
    let base_k2 = view.qvszp_p_k2(z)?;
    let base_k3 = view.qvszp_p_k3(z)?;
    let (k0, k2, k3) = if use_h0_scaled_response {
        let scaling = view.qvszp_scaling(z)?;
        (
            base_k0 * scaling.k0,
            base_k2 * scaling.k2,
            base_k3 * scaling.k3,
        )
    } else {
        (base_k0, base_k2, base_k3)
    };
    crate::formula::qvszp::qvszp_dynamic_coefficients_second(c0, c1, metric, q, cn, k0, k1, k2, k3)
}

pub(crate) fn primitive_metric(
    exponents: &[f64],
    angular_momentum: usize,
    center: [f64; 3],
) -> Result<Matrix> {
    let n = exponents.len();
    let angular_tuples = cartesian_angular_tuples(angular_momentum);
    let mut metric = Matrix::zeros(n, n);
    for i in 0..n {
        for j in i..n {
            let mut value = 0.0;
            for angular in &angular_tuples {
                let left = CartesianGaussianPrimitive {
                    exponent: exponents[i],
                    coefficient: 1.0,
                    angular: *angular,
                };
                let right = CartesianGaussianPrimitive {
                    exponent: exponents[j],
                    coefficient: 1.0,
                    angular: *angular,
                };
                value += primitive_overlap(left, center, right, center)?;
            }
            value /= angular_tuples.len() as f64;
            metric[(i, j)] = value;
            metric[(j, i)] = value;
        }
    }
    Ok(metric)
}

/// The molecular `S`, `∂S/∂R`, `S̃` and `∂S̃/∂R`, the two derivative families
/// materialized as `3N` dense matrices (empty without derivative buffers).
///
/// A [`MaterializeSink`] around [`build_overlap_matrices_into`]: the sink's
/// `add_block` is the former in-builder `add_symmetric_block` loop nest, fed
/// the same blocks in the same pair order, so the tables are bit-identical to
/// what this function built before the sink existed.
pub(crate) fn build_overlap_matrices(
    molecule: &Molecule,
    shells: &[ShellBasis],
    coordination_derivatives: &[Vec<[f64; 3]>],
    options: &GeneratedScfOptions,
) -> Result<(Matrix, Vec<Matrix>, Matrix, Vec<Matrix>)> {
    let nao = shells
        .last()
        .map(|shell| shell.ao_offset + shell.ao_count)
        .unwrap_or(0);
    let ncomp = if options.include_derivative_buffers {
        3 * molecule.len()
    } else {
        0
    };
    let mut sink = MaterializeSink::new();
    if ncomp > 0 {
        sink.reserve(DerivativeFamily::RawOverlap, nao, nao, ncomp)?;
        sink.reserve(DerivativeFamily::ScaledOverlap, nao, nao, ncomp)?;
    }
    let (raw_overlap, scaled_overlap) = build_overlap_matrices_into(
        molecule,
        shells,
        coordination_derivatives,
        options,
        &mut sink,
    )?;
    Ok((
        raw_overlap,
        sink.take(DerivativeFamily::RawOverlap),
        scaled_overlap,
        sink.take(DerivativeFamily::ScaledOverlap),
    ))
}

/// [`build_overlap_matrices`] with `∂S/∂R` and `∂S̃/∂R` delivered to `sink`
/// block by block (AO×AO, `DerivativeFamily::RawOverlap` / `ScaledOverlap`)
/// instead of being materialized — the molecular counterpart of
/// `periodic_band::build_periodic_band_matrices_into` (design §12 (response caching and streaming (iv))).
///
/// Returns `(S, S̃)`. The derivative blocks are emitted only when
/// `options.include_derivative_buffers` is set, in pair order, as the sparse
/// `(component, block)` lists each shell pair produces.
pub(crate) fn build_overlap_matrices_into(
    molecule: &Molecule,
    shells: &[ShellBasis],
    coordination_derivatives: &[Vec<[f64; 3]>],
    options: &GeneratedScfOptions,
    sink: &mut dyn DerivativeSink,
) -> Result<(Matrix, Matrix)> {
    let nao = shells
        .last()
        .map(|shell| shell.ao_offset + shell.ao_count)
        .unwrap_or(0);
    let ncomp = if options.include_derivative_buffers {
        3 * molecule.len()
    } else {
        0
    };
    let mut raw_overlap = Matrix::zeros(nao, nao);
    let mut scaled_overlap = Matrix::zeros(nao, nao);
    // A CONTRACTING sink takes the q-vSZP response as chain blocks: each
    // pair's `B_dq`/`B_dcn` blocks are emitted once and the sink scales their
    // traces by the `dq/dR`, `dCN/dR` rows (`derivative_sink` module docs),
    // so only the direct centre derivative is formed per component — at most
    // the six components the pair's two atoms move along. A materializing
    // sink keeps the per-component blocks below, bit for bit.
    let linear = ncomp > 0 && sink.contracts();
    // Test-only A/B switch, read once on the caller thread (the `compute`
    // closure below runs on rayon workers, which must see the same value).
    #[cfg(test)]
    let separate = FORCE_SEPARATE_OVERLAP_PASSES.with(std::cell::Cell::get);
    #[cfg(not(test))]
    let separate = false;

    // Shell pairs are independent: the integral-heavy per-pair work runs in
    // parallel (chunked) and the small per-pair results are merged IN PAIR
    // ORDER, keeping the accumulation deterministic.
    struct OverlapPairContribution {
        left_index: usize,
        right_index: usize,
        raw_block: Matrix,
        scaled_block: Matrix,
        raw_derivative_blocks: Vec<(usize, Matrix)>,
        scaled_derivative_blocks: Vec<(usize, Matrix)>,
        /// Linear mode only: the (raw, scaled) response blocks, emitted as
        /// chain blocks by the merge.
        chain_responses: Option<(BasisPairResponseBlocks, BasisPairResponseBlocks)>,
    }
    let image_kernels =
        super::image_folds::kernel_images(None, |_| Ok(Vec::new()))?.is_some() && !separate;
    let compute = |left_index: usize, right_index: usize| -> Result<OverlapPairContribution> {
        let left = &shells[left_index];
        let right = &shells[right_index];
        let offsite = left.atom_index != right.atom_index;
        let want_derivs = options.include_derivative_buffers && offsite;
        let want_responses = options.include_derivative_buffers;
        // One tabulated pass per family serves the value, the derivatives
        // and the response blocks; the test-only `separate` switch restores
        // the legacy passes for same-binary benchmarking.
        let folded = image_kernels.then(|| {
            super::image_folds::home_overlap_families(
                left,
                right,
                options,
                want_derivs,
                want_responses,
            )
        });
        let (raw, scaled) = match folded.flatten() {
            Some(families) => families,
            None => (
                raw_overlap_family(left, right, options, want_derivs, want_responses, separate)?,
                scaled_overlap_family(
                    left,
                    right,
                    options.diatomic_scales,
                    options,
                    want_derivs,
                    want_responses,
                    separate,
                )?,
            ),
        };
        let raw_block = raw.value;
        let scaled_block = scaled.value;
        let d_raw_block = raw.derivs;
        let d_scaled_block = scaled.derivs;
        let pair_responses = if want_responses {
            Some((raw.responses, scaled.responses))
        } else {
            None
        };

        let mut raw_derivative_blocks = Vec::new();
        let mut scaled_derivative_blocks = Vec::new();
        if linear {
            // The direct part only: `+∂/∂A` for the left atom, `−∂/∂A` for the
            // right one (translation invariance of a two-centre integral).
            if let (Some(d_raw), Some(d_scaled)) = (&d_raw_block, &d_scaled_block) {
                for (atom, sign) in [(left.atom_index, 1.0), (right.atom_index, -1.0)] {
                    for axis in 0..3 {
                        raw_derivative_blocks.push((3 * atom + axis, d_raw[axis].scaled(sign)));
                        scaled_derivative_blocks
                            .push((3 * atom + axis, d_scaled[axis].scaled(sign)));
                    }
                }
            }
            return Ok(OverlapPairContribution {
                left_index,
                right_index,
                raw_block,
                scaled_block,
                raw_derivative_blocks,
                scaled_derivative_blocks,
                chain_responses: pair_responses,
            });
        }
        for component in 0..ncomp {
            let moved_atom = component / 3;
            let axis = component % 3;
            let mut raw_derivative_block = Matrix::zeros(left.ao_count, right.ao_count);
            let mut derivative_block = Matrix::zeros(left.ao_count, right.ao_count);
            if (moved_atom == left.atom_index || moved_atom == right.atom_index)
                && left.atom_index != right.atom_index
            {
                if let Some(d_block) = &d_raw_block {
                    if moved_atom == left.atom_index {
                        raw_derivative_block = d_block[axis].clone();
                    } else {
                        for r in 0..raw_derivative_block.nrows() {
                            for c in 0..raw_derivative_block.ncols() {
                                raw_derivative_block[(r, c)] = -d_block[axis][(r, c)];
                            }
                        }
                    }
                }
                if let Some(d_block) = &d_scaled_block {
                    if moved_atom == left.atom_index {
                        derivative_block = d_block[axis].clone();
                    } else {
                        for r in 0..derivative_block.nrows() {
                            for c in 0..derivative_block.ncols() {
                                derivative_block[(r, c)] = -d_block[axis][(r, c)];
                            }
                        }
                    }
                }
            }
            if let Some((raw_responses, scaled_responses)) = &pair_responses {
                accumulate_pair_response(
                    &mut raw_derivative_block,
                    raw_responses,
                    left,
                    right,
                    moved_atom,
                    axis,
                    coordination_derivatives,
                    options,
                )?;
                accumulate_pair_response(
                    &mut derivative_block,
                    scaled_responses,
                    left,
                    right,
                    moved_atom,
                    axis,
                    coordination_derivatives,
                    options,
                )?;
            }
            if raw_derivative_block.max_abs() > 0.0 {
                raw_derivative_blocks.push((component, raw_derivative_block));
            }
            if derivative_block.max_abs() > 0.0 {
                scaled_derivative_blocks.push((component, derivative_block));
            }
        }
        Ok(OverlapPairContribution {
            left_index,
            right_index,
            raw_block,
            scaled_block,
            raw_derivative_blocks,
            scaled_derivative_blocks,
            chain_responses: None,
        })
    };

    {
        use rayon::prelude::*;
        let pairs: Vec<(usize, usize)> = (0..shells.len())
            .flat_map(|left| (left..shells.len()).map(move |right| (left, right)))
            .collect();
        // The transient ONE pair stages: the raw and scaled blocks, plus a raw
        // and a scaled derivative block for every component the pair turns out
        // to contribute to.
        //
        // That count is `2 + 2·6` ONLY when the q-vSZP basis response is off,
        // because then the sole nonzero components are the six the pair's two
        // atoms move along. With the response on — which is the DEFAULT, since
        // `generate_qvszp_scf_state` derives `initial_charge_derivatives`
        // internally whenever the caller did not — `accumulate_pair_response`
        // adds `s_dq(c)·B_dq + s_dcn(c)·B_dcn` to EVERY component whose chain
        // scalar is nonzero, and both the EEQ charge response and the (uncut)
        // molecular CN derivative are dense over the atoms in range. So the
        // bound is `2 + 2·ncomp`, not `14`.
        //
        // Budgeting the six-component number left the invariant unenforced by
        // `(2 + 2·ncomp)/14 ≈ 0.43·nat` on exactly the path that has the memory
        // problem — 41× at 96 atoms, and a budget that would have permitted
        // ~100 GB at a thousand. MEASURED consequence of the fix at 96 atoms,
        // at a FIXED 16 threads so the pool policy cannot be confused with it:
        // peak RSS 1456.3 -> 1313.1 MiB, printed total unchanged to the last
        // digit. `ncomp` is already 0 when the derivative buffers are off, so
        // the no-derivative case needs no branch and keeps its single-batch
        // behaviour.
        //
        // Chunking is bit-identical by construction and not by tolerance: the
        // chunks are consecutive slices of `pairs` processed in order, and each
        // chunk's contributions are collected in order, so the sink receives
        // the blocks in exactly pair order whatever the batch size is.
        let block = shells
            .iter()
            .map(|shell| {
                let l = shell.angular_momentum;
                (l + 1) * (l + 2) / 2
            })
            .max()
            .unwrap_or(1);
        let per_pair = (2 + 2 * ncomp)
            .saturating_mul(block)
            .saturating_mul(block)
            .saturating_mul(std::mem::size_of::<f64>());
        for chunk in pairs.chunks(super::pair_batch_size(per_pair)) {
            let compute_scope = profiler::profile_scope("overlap.compute");
            let contributions = chunk
                .par_iter()
                .map(|&(left_index, right_index)| compute(left_index, right_index))
                .collect::<Result<Vec<_>>>()?;
            drop(compute_scope);
            let _merge_scope = profiler::profile_scope("overlap.merge");
            for contribution in contributions {
                let left = &shells[contribution.left_index];
                let right = &shells[contribution.right_index];
                set_symmetric_block(&mut raw_overlap, left, right, &contribution.raw_block);
                set_symmetric_block(&mut scaled_overlap, left, right, &contribution.scaled_block);
                // `add_symmetric_block`'s rule: a diagonal shell block is
                // added once, an off-diagonal one with its transpose.
                let mirror = left.ao_offset != right.ao_offset;
                for (component, block) in &contribution.raw_derivative_blocks {
                    sink.add_block(
                        DerivativeFamily::RawOverlap,
                        *component,
                        left.ao_offset,
                        right.ao_offset,
                        block,
                        mirror,
                    );
                }
                for (component, block) in &contribution.scaled_derivative_blocks {
                    sink.add_block(
                        DerivativeFamily::ScaledOverlap,
                        *component,
                        left.ao_offset,
                        right.ao_offset,
                        block,
                        mirror,
                    );
                }
                if let Some((raw, scaled)) = &contribution.chain_responses {
                    for (family, responses) in [
                        (DerivativeFamily::RawOverlap, raw),
                        (DerivativeFamily::ScaledOverlap, scaled),
                    ] {
                        emit_pair_response_chains(
                            sink,
                            family,
                            responses,
                            left,
                            right,
                            mirror,
                            coordination_derivatives,
                            options,
                        );
                    }
                }
            }
        }
    }

    if crate::diagnostics::flag("DIAG_DUMP_OVERLAP") {
        let mut s = String::new();
        for i in 0..nao {
            s.push_str(&format!(
                "SDIAG {} {:.10} {:.10}\n",
                i,
                raw_overlap[(i, i)],
                scaled_overlap[(i, i)]
            ));
        }
        let _ = std::fs::write("debug_dumps/rust_sdiag.txt", s);
        let mut sf = String::new();
        for j in 0..nao {
            for i in 0..nao {
                sf.push_str(&format!(
                    "SFULL {} {:.10}\n",
                    i + nao * j,
                    raw_overlap[(i, j)]
                ));
                sf.push_str(&format!(
                    "SSCALE {} {:.10}\n",
                    i + nao * j,
                    scaled_overlap[(i, j)]
                ));
            }
        }
        let _ = std::fs::write("debug_dumps/rust_sfull.txt", sf);
    }
    if linear {
        sink.resolve_chains();
    }
    Ok((raw_overlap, scaled_overlap))
}

/// [`accumulate_pair_response`] for a CONTRACTING sink: each response block
/// is emitted once as a chain block scaled by the `dq/dR` or `dCN/dR` row of
/// its side's atom — the rows `response_scalar_dq` / `response_scalar_dcn`
/// read one element of. A side without charge derivatives has a zero `dq`
/// scalar, so its `dq` block is not emitted.
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_pair_response_chains(
    sink: &mut dyn DerivativeSink,
    family: DerivativeFamily,
    blocks: &BasisPairResponseBlocks,
    left: &ShellBasis,
    right: &ShellBasis,
    mirror: bool,
    coordination_derivatives: &[Vec<[f64; 3]>],
    options: &GeneratedScfOptions,
) {
    let charge_rows = options.initial_charge_derivatives.as_deref();
    for (shell, dq, dcn) in [
        (left, &blocks.left_dq, &blocks.left_dcn),
        (right, &blocks.right_dq, &blocks.right_dcn),
    ] {
        let atom = shell.atom_index;
        if let (Some(block), Some(row)) = (dq, charge_rows.and_then(|rows| rows.get(atom))) {
            sink.add_chain_block(
                family,
                left.ao_offset,
                right.ao_offset,
                block,
                mirror,
                ChainKey::Charge(atom),
                row,
            );
        }
        if let Some(block) = dcn {
            sink.add_chain_block(
                family,
                left.ao_offset,
                right.ao_offset,
                block,
                mirror,
                ChainKey::Coordination(atom),
                &coordination_derivatives[atom],
            );
        }
    }
}

pub(crate) fn raw_spherical_block(left: &ShellBasis, right: &ShellBasis) -> Result<Matrix> {
    let cartesian_block = cartesian_overlap_blocks_sets(
        shell_side(left, &left.exponents),
        shell_side(right, &right.exponents),
        &[(&left.coefficients, &right.coefficients)],
    )?
    .remove(0);
    spherical_overlap_from_cartesian(
        &cartesian_block,
        left.angular_momentum,
        right.angular_momentum,
    )
}

/// Second derivatives of the raw (spherical) overlap block with respect to the
/// two shell centers, at frozen contraction coefficients — the PP channel of the
/// overlap Hessian. Returns `(h_aa, h_ab)`, each a length-9 `Vec<Matrix>` indexed
/// `3*a + b` giving the spherical block of `∂²S/∂A_a∂A_b` and `∂²S/∂A_a∂B_b`
/// respectively. By relative-displacement invariance `H_BB = H_AA` and
/// `H_BA = H_AB = −H_AA`, so these two suffice.
pub(crate) fn raw_block_deriv2_wrt_centers_from_functions(
    left_functions: &[ContractedGaussian],
    right_functions: &[ContractedGaussian],
    left_angular_momentum: usize,
    right_angular_momentum: usize,
) -> Result<(Vec<Matrix>, Vec<Matrix>)> {
    let ncl = left_functions.len();
    let ncr = right_functions.len();
    let mut cart_aa: Vec<Matrix> = (0..9).map(|_| Matrix::zeros(ncl, ncr)).collect();
    let mut cart_ab: Vec<Matrix> = (0..9).map(|_| Matrix::zeros(ncl, ncr)).collect();
    for (i, left) in left_functions.iter().enumerate() {
        for (j, right) in right_functions.iter().enumerate() {
            let mut acc_aa = [[0.0f64; 3]; 3];
            let mut acc_ab = [[0.0f64; 3]; 3];
            for &primitive_a in &left.primitives {
                for &primitive_b in &right.primitives {
                    let (haa, hab) = crate::formula::overlap::primitive_overlap_deriv2_center(
                        primitive_a,
                        left.center,
                        primitive_b,
                        right.center,
                    )?;
                    for a in 0..3 {
                        for b in 0..3 {
                            acc_aa[a][b] += haa[a][b];
                            acc_ab[a][b] += hab[a][b];
                        }
                    }
                }
            }
            for a in 0..3 {
                for b in 0..3 {
                    cart_aa[3 * a + b][(i, j)] = acc_aa[a][b];
                    cart_ab[3 * a + b][(i, j)] = acc_ab[a][b];
                }
            }
        }
    }
    let mut sph_aa = Vec::with_capacity(9);
    let mut sph_ab = Vec::with_capacity(9);
    for k in 0..9 {
        sph_aa.push(spherical_overlap_from_cartesian(
            &cart_aa[k],
            left_angular_momentum,
            right_angular_momentum,
        )?);
        sph_ab.push(spherical_overlap_from_cartesian(
            &cart_ab[k],
            left_angular_momentum,
            right_angular_momentum,
        )?);
    }
    Ok((sph_aa, sph_ab))
}

/// `ShellBasis` wrapper of [`raw_block_deriv2_wrt_centers_from_functions`] for the
/// dynamic q-vSZP coefficients (raw overlap basis).
pub(crate) fn raw_spherical_block_deriv2_wrt_centers(
    left: &ShellBasis,
    right: &ShellBasis,
) -> Result<(Vec<Matrix>, Vec<Matrix>)> {
    raw_block_deriv2_wrt_centers_from_functions(
        &left.cartesian_functions(&left.coefficients),
        &right.cartesian_functions(&right.coefficients),
        left.angular_momentum,
        right.angular_momentum,
    )
}

/// Cartesian MOMENT block `⟨i|(r−O)^p|j⟩` over two lists of Cartesian contracted
/// functions — the moment analog of [`cartesian_overlap_block`], for a single
/// Cartesian moment `power` (a dipole/quadrupole component).
pub(crate) fn cartesian_moment_block(
    left_functions: &[ContractedGaussian],
    right_functions: &[ContractedGaussian],
    origin: [f64; 3],
    power: [usize; 3],
) -> Result<Matrix> {
    let mut block = Matrix::zeros(left_functions.len(), right_functions.len());
    for (i, left) in left_functions.iter().enumerate() {
        for (j, right) in right_functions.iter().enumerate() {
            block[(i, j)] = crate::formula::moment_cgto(left, right, origin, power)?;
        }
    }
    Ok(block)
}

/// Base SPHERICAL moment block `⟨μ|(r−O)^p|ν⟩` for a shell pair (dynamic q-vSZP
/// coefficients), one Cartesian moment `power`. The moment analog of
/// [`raw_spherical_block`]; the base block the AES atomic-multipole Hessian's
/// coefficient (CC/PC) channels contract against.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn raw_spherical_moment_block(
    left: &ShellBasis,
    right: &ShellBasis,
    origin: [f64; 3],
    power: [usize; 3],
) -> Result<Matrix> {
    let cart = cartesian_moment_block(
        &left.cartesian_functions(&left.coefficients),
        &right.cartesian_functions(&right.coefficients),
        origin,
        power,
    )?;
    spherical_overlap_from_cartesian(&cart, left.angular_momentum, right.angular_momentum)
}

/// Second derivatives of the spherical moment block with respect to the three
/// positions it depends on — the two basis centers `A`,`B` and the moment origin
/// `O` — at frozen contraction coefficients (the PP position channel of the AES
/// atomic-multipole Hessian). Returns the six blocks `(H_AA, H_AB, H_AO, H_BB,
/// H_BO, H_OO)`, each a length-9 `Vec<Matrix>` indexed `3*a + b` giving the
/// spherical block of `∂²⟨μ|(r−O)^p|ν⟩/∂X_a∂Y_b`. The moment analog of
/// [`raw_block_deriv2_wrt_centers_from_functions`]; unlike the overlap a moment is
/// not translation-invariant in `(A,B)` alone (the origin `O` breaks it), so all
/// six blocks are distinct.
#[allow(clippy::type_complexity)]
pub(crate) fn moment_block_deriv2_wrt_centers_from_functions(
    left_functions: &[ContractedGaussian],
    right_functions: &[ContractedGaussian],
    left_angular_momentum: usize,
    right_angular_momentum: usize,
    origin: [f64; 3],
    power: [usize; 3],
) -> Result<[Vec<Matrix>; 6]> {
    let ncl = left_functions.len();
    let ncr = right_functions.len();
    // Six Cartesian block groups (aa, ab, ao, bb, bo, oo), each 9 = 3*a+b axes.
    let mut cart: [Vec<Matrix>; 6] =
        std::array::from_fn(|_| (0..9).map(|_| Matrix::zeros(ncl, ncr)).collect());
    for (i, left) in left_functions.iter().enumerate() {
        for (j, right) in right_functions.iter().enumerate() {
            let mut acc = [[[0.0f64; 3]; 3]; 6];
            for &primitive_a in &left.primitives {
                for &primitive_b in &right.primitives {
                    let d2 = crate::formula::primitive_moment_second_derivatives(
                        primitive_a,
                        left.center,
                        primitive_b,
                        right.center,
                        origin,
                        power,
                    )?;
                    let blocks = [d2.h_aa, d2.h_ab, d2.h_ao, d2.h_bb, d2.h_bo, d2.h_oo];
                    for (group, block) in blocks.iter().enumerate() {
                        for a in 0..3 {
                            for b in 0..3 {
                                acc[group][a][b] += block[a][b];
                            }
                        }
                    }
                }
            }
            for (group, cart_group) in cart.iter_mut().enumerate() {
                for a in 0..3 {
                    for b in 0..3 {
                        cart_group[3 * a + b][(i, j)] = acc[group][a][b];
                    }
                }
            }
        }
    }
    let mut out: [Vec<Matrix>; 6] = std::array::from_fn(|_| Vec::with_capacity(9));
    for (group, cart_group) in cart.iter().enumerate() {
        for block in cart_group {
            out[group].push(spherical_overlap_from_cartesian(
                block,
                left_angular_momentum,
                right_angular_momentum,
            )?);
        }
    }
    Ok(out)
}

/// `ShellBasis` wrapper of [`moment_block_deriv2_wrt_centers_from_functions`] for
/// the dynamic q-vSZP coefficients (raw basis).
pub(crate) fn raw_spherical_moment_block_deriv2(
    left: &ShellBasis,
    right: &ShellBasis,
    origin: [f64; 3],
    power: [usize; 3],
) -> Result<[Vec<Matrix>; 6]> {
    moment_block_deriv2_wrt_centers_from_functions(
        &left.cartesian_functions(&left.coefficients),
        &right.cartesian_functions(&right.coefficients),
        left.angular_momentum,
        right.angular_momentum,
        origin,
        power,
    )
}

/// First derivatives of the spherical moment block with respect to the three
/// positions it depends on — the two basis centers `A`,`B` and the moment origin
/// `O` — for substituted coefficient vectors. Returns `(dA, dB, dO)`, each three
/// spherical matrices (one per axis). The moment analog of the overlap's
/// `cartesian_overlap_block_derivs_wrt_a` extended with the `∂/∂B` and `∂/∂O` legs;
/// the AES atomic-multipole Hessian's PC (position×coefficient) channel contracts
/// against these.
#[allow(clippy::type_complexity)]
pub(crate) fn moment_block_derivs_from_functions(
    left_functions: &[ContractedGaussian],
    right_functions: &[ContractedGaussian],
    left_angular_momentum: usize,
    right_angular_momentum: usize,
    origin: [f64; 3],
    power: [usize; 3],
) -> Result<([Matrix; 3], [Matrix; 3], [Matrix; 3])> {
    let ncl = left_functions.len();
    let ncr = right_functions.len();
    let mut cart_a: [Matrix; 3] = std::array::from_fn(|_| Matrix::zeros(ncl, ncr));
    let mut cart_b: [Matrix; 3] = std::array::from_fn(|_| Matrix::zeros(ncl, ncr));
    let mut cart_o: [Matrix; 3] = std::array::from_fn(|_| Matrix::zeros(ncl, ncr));
    for (i, left) in left_functions.iter().enumerate() {
        for (j, right) in right_functions.iter().enumerate() {
            let mut acc_a = [0.0f64; 3];
            let mut acc_b = [0.0f64; 3];
            let mut acc_o = [0.0f64; 3];
            for &primitive_a in &left.primitives {
                for &primitive_b in &right.primitives {
                    let da = crate::formula::overlap::primitive_moment_deriv_center_a(
                        primitive_a,
                        left.center,
                        primitive_b,
                        right.center,
                        origin,
                        power,
                    )?;
                    let db = crate::formula::overlap::primitive_moment_deriv_center_b(
                        primitive_a,
                        left.center,
                        primitive_b,
                        right.center,
                        origin,
                        power,
                    )?;
                    let do_ = crate::formula::overlap::primitive_moment_deriv_origin(
                        primitive_a,
                        left.center,
                        primitive_b,
                        right.center,
                        origin,
                        power,
                    )?;
                    for axis in 0..3 {
                        acc_a[axis] += da[axis];
                        acc_b[axis] += db[axis];
                        acc_o[axis] += do_[axis];
                    }
                }
            }
            for axis in 0..3 {
                cart_a[axis][(i, j)] = acc_a[axis];
                cart_b[axis][(i, j)] = acc_b[axis];
                cart_o[axis][(i, j)] = acc_o[axis];
            }
        }
    }
    let sph = |m: &Matrix| {
        spherical_overlap_from_cartesian(m, left_angular_momentum, right_angular_momentum)
    };
    Ok((
        [sph(&cart_a[0])?, sph(&cart_a[1])?, sph(&cart_a[2])?],
        [sph(&cart_b[0])?, sph(&cart_b[1])?, sph(&cart_b[2])?],
        [sph(&cart_o[0])?, sph(&cart_o[1])?, sph(&cart_o[2])?],
    ))
}

/// [`moment_block_derivs_from_functions`] for two shells with the given
/// (substituted) coefficient vectors (raw basis).
#[allow(clippy::type_complexity)]
pub(crate) fn spherical_moment_block_derivs(
    left: &ShellBasis,
    left_coeff: &[f64],
    right: &ShellBasis,
    right_coeff: &[f64],
    origin: [f64; 3],
    power: [usize; 3],
) -> Result<([Matrix; 3], [Matrix; 3], [Matrix; 3])> {
    moment_block_derivs_from_functions(
        &left.cartesian_functions(left_coeff),
        &right.cartesian_functions(right_coeff),
        left.angular_momentum,
        right.angular_momentum,
        origin,
        power,
    )
}

pub(crate) fn scaled_spherical_block(
    left: &ShellBasis,
    right: &ShellBasis,
    scales: DiatomicChannelScales,
) -> Result<Matrix> {
    // DIAG_H0_PLAIN_BASIS: build the H0 overlap from the same (charge-dependent)
    // q-vSZP basis as the plain overlap, instead of the h0_response basis. The
    // reference's get_hamiltonian uses ONE overlap (its raw output 0x48 == rust's
    // plain overlap) for the H0; rust's h0_response basis gives a 3-8% smaller
    // raw overlap (reference-cross-checked on water).
    if crate::diagnostics::flag("DIAG_H0_PLAIN_BASIS") {
        return scaled_spherical_block_from_functions(
            left,
            right,
            &left.cartesian_functions(&left.coefficients),
            &right.cartesian_functions(&right.coefficients),
            scales,
        );
    }
    // DIAG_F_PLAIN_H0: use the PLAIN (un-exp-scaled) q-vSZP basis for f shells in the
    // H0 overlap (h0 exp-scale for s/p/d only). Probe: the reference implementation's f-F H0 overlap is
    // ~raw/scaled ≈ 0.87x rust's exp-scaled f, suggesting f is NOT exp-scaled in the
    // reference's H0 (d IS, and d matches).
    if crate::diagnostics::flag("DIAG_F_PLAIN_H0") {
        let lf = if left.angular_momentum >= 3 {
            left.cartesian_functions(&left.coefficients)
        } else {
            left.h0_cartesian_functions(&left.h0_response.coeff)
        };
        let rf = if right.angular_momentum >= 3 {
            right.cartesian_functions(&right.coefficients)
        } else {
            right.h0_cartesian_functions(&right.h0_response.coeff)
        };
        return scaled_spherical_block_from_functions(left, right, &lf, &rf, scales);
    }
    let cartesian_block = cartesian_overlap_blocks_sets(
        shell_side(left, &left.h0_exponents),
        shell_side(right, &right.h0_exponents),
        &[(&left.h0_response.coeff, &right.h0_response.coeff)],
    )?
    .remove(0);
    scaled_spherical_block_from_cartesian(left, right, &cartesian_block, scales)
}

pub(crate) fn scaled_spherical_block_from_functions(
    left: &ShellBasis,
    right: &ShellBasis,
    left_functions: &[ContractedGaussian],
    right_functions: &[ContractedGaussian],
    scales: DiatomicChannelScales,
) -> Result<Matrix> {
    let cartesian_block = cartesian_overlap_block(left_functions, right_functions)?;
    scaled_spherical_block_from_cartesian(left, right, &cartesian_block, scales)
}

/// The Cartesian→spherical (onsite) or diatomic-frame-scaled (offsite) step of
/// [`scaled_spherical_block_from_functions`], for a Cartesian block built by
/// any route.
pub(crate) fn scaled_spherical_block_from_cartesian(
    left: &ShellBasis,
    right: &ShellBasis,
    cartesian_block: &Matrix,
    scales: DiatomicChannelScales,
) -> Result<Matrix> {
    // Onsite = same atom AND coincident centers. Molecularly the two are
    // equivalent (shells sit on atoms), so this is bit-identical; under PBC a
    // PERIODIC IMAGE of the same atom keeps its atom_index but sits at a
    // shifted center and MUST take the diatomic-scaled branch (missing it
    // drops the kdiat scaling — e.g. 3.098 for the H sigma channel — and
    // broke the k-folding identity).
    let coincident = {
        let dx = left.center[0] - right.center[0];
        let dy = left.center[1] - right.center[1];
        let dz = left.center[2] - right.center[2];
        dx * dx + dy * dy + dz * dz < 1.0e-20
    };
    if left.atom_index == right.atom_index && coincident {
        spherical_overlap_from_cartesian(
            cartesian_block,
            left.angular_momentum,
            right.angular_momentum,
        )
    } else {
        let pair_scales = pair_diatomic_scales(left, right, scales);
        diatomic_frame_scaled_overlap(
            cartesian_block,
            left.angular_momentum,
            right.angular_momentum,
            [
                left.center[0] - right.center[0],
                left.center[1] - right.center[1],
                left.center[2] - right.center[2],
            ],
            pair_scales,
        )
    }
}

pub(crate) fn pair_diatomic_scales(
    left: &ShellBasis,
    right: &ShellBasis,
    _scales: DiatomicChannelScales,
) -> DiatomicChannelScales {
    // SI Eq. 31: each diatomic-frame component (sigma/pi/delta) is scaled by the
    // HARMONIC mean of the two elements' kdiat for THAT channel, 2/(1/k_A^L+1/k_B^L).
    // (Previously rust left sigma unscaled here and band-aided it with a flat
    // sigma-only H0 prefactor, and scaled pi/delta by sqrt of the shells' own
    // l-channel kdiat — neither matches Eq 31, which over-/under-covalent-bonds
    // p/d/f.) f/g stay unscaled (SI Eq. 38), handled in diatomic_frame_scaled_overlap.
    // DIAG_H0_UNIT_DIAT: collapse the diatomic scaling to identity so the H0
    // scaled overlap equals the raw h0-basis spherical overlap (for comparing the
    // basis against the reference implementation's raw overlap output).
    if crate::diagnostics::flag("DIAG_H0_UNIT_DIAT") {
        return DiatomicChannelScales::default();
    }
    let harmonic = |a: f64, b: f64| -> f64 {
        let denom = a + b;
        if denom.abs() < 1.0e-300 {
            0.0
        } else {
            2.0 * a * b / denom
        }
    };
    DiatomicChannelScales {
        sigma: harmonic(left.diatomic_channels[0], right.diatomic_channels[0]),
        pi: harmonic(left.diatomic_channels[1], right.diatomic_channels[1]),
        delta: harmonic(left.diatomic_channels[2], right.diatomic_channels[2]),
        phi: 1.0,
        gamma: 1.0,
    }
}

pub(crate) fn cartesian_overlap_block(
    left_functions: &[ContractedGaussian],
    right_functions: &[ContractedGaussian],
) -> Result<Matrix> {
    let mut block = Matrix::zeros(left_functions.len(), right_functions.len());
    for (i, left) in left_functions.iter().enumerate() {
        for (j, right) in right_functions.iter().enumerate() {
            block[(i, j)] = overlap_cgto(left, right)?;
        }
    }
    Ok(block)
}

/// `[tuple_a][tuple_b]` rows as a `Matrix`.
/// The `slot`-th `rows × cols` block of a flat tabulated-kernel output
/// (`[slot][row][col]`, row-major as [`Matrix`] stores it).
pub(crate) fn flat_block_matrix(
    values: &[f64],
    slot: usize,
    rows: usize,
    cols: usize,
) -> Result<Matrix> {
    let size = rows * cols;
    Matrix::from_vec(rows, cols, values[slot * size..(slot + 1) * size].to_vec())
}

pub(crate) fn nested_block_matrix(rows: &[Vec<f64>]) -> Matrix {
    let columns = rows.first().map_or(0, Vec::len);
    let mut block = Matrix::zeros(rows.len(), columns);
    for (i, row) in rows.iter().enumerate() {
        for (j, value) in row.iter().enumerate() {
            block[(i, j)] = *value;
        }
    }
    block
}

/// [`cartesian_overlap_block`] of `contracted_functions(l, center, exponents,
/// coefficients)` on both sides, for several coefficient sets of one shell
/// pair in one pass (`formula::overlap::overlap_blocks_shells_sets`: the 1D
/// integrals and primitive products are shared). Each block is bit-identical
/// to the per-function route of its set.
pub(crate) fn cartesian_overlap_blocks_sets(
    left: ShellSide<'_>,
    right: ShellSide<'_>,
    sets: &[(&[f64], &[f64])],
) -> Result<Vec<Matrix>> {
    let blocks = crate::formula::overlap::overlap_blocks_shells_sets(left, right, sets)?;
    Ok(blocks
        .iter()
        .map(|rows| nested_block_matrix(rows))
        .collect())
}

/// One side of a shell-pair overlap as the tabulated kernels read it: the
/// angular momentum, the centre and the exponents of `contracted_functions`.
pub(crate) type ShellSide<'a> = (usize, [f64; 3], &'a [f64]);

/// The [`ShellSide`] of `shell` on the given exponents (regular or H0-scaled).
pub(crate) fn shell_side<'a>(shell: &ShellBasis, exponents: &'a [f64]) -> ShellSide<'a> {
    (shell.angular_momentum, shell.center, exponents)
}

/// Per shell-pair q-vSZP response overlap blocks. The coefficient derivative of
/// a shell for any (moved atom, axis) component is `dcoeff_dq * s_dq +
/// dcoeff_dcn * s_dcn` with FIXED vectors and per-component scalars, so the
/// four response integral blocks are built once per shell pair and each of the
/// 3*nat derivative components is a scalar combination (previously a full
/// integral rebuild per component — an O(nat) redundancy dominating the
/// analytic-gradient wall time on large systems).
pub(crate) struct BasisPairResponseBlocks {
    pub(crate) left_dq: Option<Matrix>,
    pub(crate) left_dcn: Option<Matrix>,
    pub(crate) right_dq: Option<Matrix>,
    pub(crate) right_dcn: Option<Matrix>,
}

/// dq chain-rule scalar for one (shell, moved atom, axis) component.
pub(crate) fn response_scalar_dq(
    shell: &ShellBasis,
    moved_atom: usize,
    axis: usize,
    options: &GeneratedScfOptions,
) -> f64 {
    response_scalar_dq_for_atom(
        shell.atom_index,
        moved_atom,
        axis,
        options.initial_charge_derivatives.as_deref(),
    )
}

/// [`response_scalar_dq`] keyed by the shell's ATOM rather than the shell.
///
/// The scalar depends on the shell only through `shell.atom_index`, which is
/// what lets a cached derivative representation (see
/// `aux_build::AcpProjectorDerivativePieces`) carry one atom index per shell
/// instead of borrowing the shell itself. One definition, two spellings, so
/// the cached route cannot drift from the direct one.
pub(crate) fn response_scalar_dq_for_atom(
    shell_atom: usize,
    moved_atom: usize,
    axis: usize,
    charge_derivatives: Option<&[Vec<[f64; 3]>]>,
) -> f64 {
    charge_derivatives
        .and_then(|rows| rows.get(shell_atom))
        .and_then(|row| row.get(moved_atom))
        .map(|axes| axes[axis])
        .unwrap_or(0.0)
}

/// CN chain-rule scalar for one (shell, moved atom, axis) component.
pub(crate) fn response_scalar_dcn(
    shell: &ShellBasis,
    moved_atom: usize,
    axis: usize,
    coordination_derivatives: &[Vec<[f64; 3]>],
) -> f64 {
    response_scalar_dcn_for_atom(shell.atom_index, moved_atom, axis, coordination_derivatives)
}

/// [`response_scalar_dcn`] keyed by the shell's ATOM rather than the shell.
pub(crate) fn response_scalar_dcn_for_atom(
    shell_atom: usize,
    moved_atom: usize,
    axis: usize,
    coordination_derivatives: &[Vec<[f64; 3]>],
) -> f64 {
    coordination_derivatives[shell_atom][moved_atom][axis]
}

pub(crate) fn raw_basis_pair_response_blocks(
    left: &ShellBasis,
    right: &ShellBasis,
    options: &GeneratedScfOptions,
) -> Result<BasisPairResponseBlocks> {
    let have_dq = options.initial_charge_derivatives.is_some();
    let (lr, rr) = (&left.response, &right.response);
    pair_response_blocks(
        [
            (have_dq && nonzero(&lr.dcoeff_dq)).then_some((&lr.dcoeff_dq, &right.coefficients)),
            nonzero(&lr.dcoeff_dcn).then_some((&lr.dcoeff_dcn, &right.coefficients)),
            (have_dq && nonzero(&rr.dcoeff_dq)).then_some((&left.coefficients, &rr.dcoeff_dq)),
            nonzero(&rr.dcoeff_dcn).then_some((&left.coefficients, &rr.dcoeff_dcn)),
        ],
        |sets| {
            cartesian_overlap_blocks_sets(
                shell_side(left, &left.exponents),
                shell_side(right, &right.exponents),
                sets,
            )
        },
        |cartesian| {
            spherical_overlap_from_cartesian(
                cartesian,
                left.angular_momentum,
                right.angular_momentum,
            )
        },
    )
}

pub(crate) fn scaled_basis_pair_response_blocks(
    left: &ShellBasis,
    right: &ShellBasis,
    options: &GeneratedScfOptions,
) -> Result<BasisPairResponseBlocks> {
    let have_dq = options.initial_charge_derivatives.is_some();
    let (lr, rr) = (&left.h0_response, &right.h0_response);
    pair_response_blocks(
        [
            (have_dq && nonzero(&lr.dcoeff_dq)).then_some((&lr.dcoeff_dq, &rr.coeff)),
            nonzero(&lr.dcoeff_dcn).then_some((&lr.dcoeff_dcn, &rr.coeff)),
            (have_dq && nonzero(&rr.dcoeff_dq)).then_some((&lr.coeff, &rr.dcoeff_dq)),
            nonzero(&rr.dcoeff_dcn).then_some((&lr.coeff, &rr.dcoeff_dcn)),
        ],
        |sets| {
            cartesian_overlap_blocks_sets(
                shell_side(left, &left.h0_exponents),
                shell_side(right, &right.h0_exponents),
                sets,
            )
        },
        |cartesian| {
            scaled_spherical_block_from_cartesian(left, right, cartesian, options.diatomic_scales)
        },
    )
}

fn nonzero(vector: &[f64]) -> bool {
    vector.iter().any(|v| *v != 0.0)
}

/// One shell pair's overlap-gradient family: the finished value block, the
/// finished centre-`A` derivative blocks (offsite pairs with derivatives
/// only) and the finished q-vSZP response blocks.
pub(crate) struct OverlapFamilyBlocks {
    pub(crate) value: Matrix,
    pub(crate) derivs: Option<[Matrix; 3]>,
    pub(crate) responses: BasisPairResponseBlocks,
}

impl BasisPairResponseBlocks {
    fn empty() -> Self {
        Self {
            left_dq: None,
            left_dcn: None,
            right_dq: None,
            right_dcn: None,
        }
    }
}

/// The four response coefficient pairs (base-excluded) with nonzero vectors,
/// in `[left_dq, left_dcn, right_dq, right_dcn]` role order — the request
/// assembly the two response builders share. `h0` selects the H0-basis
/// response vectors.
pub(crate) fn overlap_response_requests<'a>(
    left: &'a ShellBasis,
    right: &'a ShellBasis,
    have_dq: bool,
    h0: bool,
) -> [Option<(&'a Vec<f64>, &'a Vec<f64>)>; 4] {
    let (lr, rr) = if h0 {
        (&left.h0_response, &right.h0_response)
    } else {
        (&left.response, &right.response)
    };
    let (lc, rc) = if h0 {
        (&lr.coeff, &rr.coeff)
    } else {
        (&left.coefficients, &right.coefficients)
    };
    [
        (have_dq && nonzero(&lr.dcoeff_dq)).then_some((&lr.dcoeff_dq, rc)),
        nonzero(&lr.dcoeff_dcn).then_some((&lr.dcoeff_dcn, rc)),
        (have_dq && nonzero(&rr.dcoeff_dq)).then_some((lc, &rr.dcoeff_dq)),
        nonzero(&rr.dcoeff_dcn).then_some((lc, &rr.dcoeff_dcn)),
    ]
}

/// Raw-basis family from ONE tabulated pass ([`overlap_grad_blocks_shells_sets`]):
/// the value, the centre-`A` derivatives and the response values share the
/// primitive-pair table and differ only in coefficients. `want_derivs` (offsite
/// pairs with derivative buffers) selects the fused pass; otherwise the legacy
/// value (+ response) passes run. `separate` is the test-only A/B switch that
/// restores the three legacy passes (bit-identical either way).
pub(crate) fn raw_overlap_family(
    left: &ShellBasis,
    right: &ShellBasis,
    options: &GeneratedScfOptions,
    want_derivs: bool,
    want_responses: bool,
    separate: bool,
) -> Result<OverlapFamilyBlocks> {
    let finish = |cartesian: &crate::matrix::Matrix| -> Result<Matrix> {
        spherical_overlap_from_cartesian(cartesian, left.angular_momentum, right.angular_momentum)
    };
    if want_derivs && !separate {
        let a = crate::formula::overlap::ShellFunctions {
            angular_momentum: left.angular_momentum,
            center: left.center,
            exponents: &left.exponents,
            coefficients: &left.coefficients,
        };
        let b = crate::formula::overlap::ShellFunctions {
            angular_momentum: right.angular_momentum,
            center: right.center,
            exponents: &right.exponents,
            coefficients: &right.coefficients,
        };
        let requests = if want_responses {
            overlap_response_requests(left, right, options.initial_charge_derivatives.is_some(), false)
        } else {
            [None, None, None, None]
        };
        let extra_sets: Vec<(&[f64], &[f64])> = requests
            .iter()
            .flatten()
            .map(|(set_left, set_right)| (set_left.as_slice(), set_right.as_slice()))
            .collect();
        let roles: Vec<usize> = requests
            .iter()
            .enumerate()
            .filter_map(|(role, request)| request.map(|_| role))
            .collect();
        let (value, gradient, extra) =
            crate::formula::overlap::overlap_grad_blocks_shells_sets(&a, &b, &extra_sets)?;
        let mut responses = BasisPairResponseBlocks::empty();
        for (role, block) in roles.iter().zip(extra.iter()) {
            let finished = finish(&nested_block_matrix(block))?;
            match role {
                0 => responses.left_dq = Some(finished),
                1 => responses.left_dcn = Some(finished),
                2 => responses.right_dq = Some(finished),
                _ => responses.right_dcn = Some(finished),
            }
        }
        let mut derivs = Vec::with_capacity(3);
        for axis in 0..3 {
            derivs.push(finish(&nested_block_matrix(&gradient[axis]))?);
        }
        let derivs: [Matrix; 3] = derivs
            .try_into()
            .map_err(|_| GxtbError::InvalidInput("raw overlap family derivatives".to_string()))?;
        return Ok(OverlapFamilyBlocks {
            value: finish(&nested_block_matrix(&value))?,
            derivs: Some(derivs),
            responses,
        });
    }
    #[cfg(test)]
    if separate && want_derivs {
        SEPARATE_OVERLAP_FAMILIES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
    let value = raw_spherical_block(left, right)?;
    let derivs = if want_derivs {
        let (_, derivs) = raw_spherical_block_derivs_wrt_a(left, right)?;
        Some(derivs)
    } else {
        None
    };
    let responses = if want_responses {
        raw_basis_pair_response_blocks(left, right, options)?
    } else {
        BasisPairResponseBlocks::empty()
    };
    Ok(OverlapFamilyBlocks {
        value,
        derivs,
        responses,
    })
}

/// H0-basis family: the [`raw_overlap_family`] shape over the H0 exponents
/// and response coefficients with the diatomic-frame finish.
pub(crate) fn scaled_overlap_family(
    left: &ShellBasis,
    right: &ShellBasis,
    scales: DiatomicChannelScales,
    options: &GeneratedScfOptions,
    want_derivs: bool,
    want_responses: bool,
    separate: bool,
) -> Result<OverlapFamilyBlocks> {
    let finish = |cartesian: &crate::matrix::Matrix| -> Result<Matrix> {
        scaled_spherical_block_from_cartesian(left, right, cartesian, scales)
    };
    if want_derivs && !separate {
        let a = crate::formula::overlap::ShellFunctions {
            angular_momentum: left.angular_momentum,
            center: left.center,
            exponents: &left.h0_exponents,
            coefficients: &left.h0_response.coeff,
        };
        let b = crate::formula::overlap::ShellFunctions {
            angular_momentum: right.angular_momentum,
            center: right.center,
            exponents: &right.h0_exponents,
            coefficients: &right.h0_response.coeff,
        };
        let requests = if want_responses {
            overlap_response_requests(left, right, options.initial_charge_derivatives.is_some(), true)
        } else {
            [None, None, None, None]
        };
        let extra_sets: Vec<(&[f64], &[f64])> = requests
            .iter()
            .flatten()
            .map(|(set_left, set_right)| (set_left.as_slice(), set_right.as_slice()))
            .collect();
        let roles: Vec<usize> = requests
            .iter()
            .enumerate()
            .filter_map(|(role, request)| request.map(|_| role))
            .collect();
        let (value, gradient, extra) =
            crate::formula::overlap::overlap_grad_blocks_shells_sets(&a, &b, &extra_sets)?;
        let mut responses = BasisPairResponseBlocks::empty();
        for (role, block) in roles.iter().zip(extra.iter()) {
            let finished = finish(&nested_block_matrix(block))?;
            match role {
                0 => responses.left_dq = Some(finished),
                1 => responses.left_dcn = Some(finished),
                2 => responses.right_dq = Some(finished),
                _ => responses.right_dcn = Some(finished),
            }
        }
        // The frame turns with the bond, so the derivative blocks take the
        // derivative finish (frame term included), not `finish`.
        let cartesian_value = nested_block_matrix(&value);
        let d_cartesian = [
            nested_block_matrix(&gradient[0]),
            nested_block_matrix(&gradient[1]),
            nested_block_matrix(&gradient[2]),
        ];
        let (_, derivs) = scaled_spherical_derivs_from_cartesian(
            left,
            right,
            &cartesian_value,
            &d_cartesian,
            scales,
        )?;
        return Ok(OverlapFamilyBlocks {
            value: finish(&cartesian_value)?,
            derivs: Some(derivs),
            responses,
        });
    }
    let value = scaled_spherical_block(left, right, scales)?;
    let derivs = if want_derivs {
        let (_, derivs) = scaled_spherical_block_derivs_wrt_a(left, right, scales)?;
        Some(derivs)
    } else {
        None
    };
    let responses = if want_responses {
        scaled_basis_pair_response_blocks(left, right, options)?
    } else {
        BasisPairResponseBlocks::empty()
    };
    Ok(OverlapFamilyBlocks {
        value,
        derivs,
        responses,
    })
}

/// The four response blocks `[left_dq, left_dcn, right_dq, right_dcn]` of one
/// shell pair from ONE multi-set Cartesian build over the requested sets
/// (each block bit-identical to building its set alone), then `finish` per
/// block (spherical or diatomic-scaled).
fn pair_response_blocks(
    requests: [Option<(&Vec<f64>, &Vec<f64>)>; 4],
    cartesian: impl FnOnce(&[(&[f64], &[f64])]) -> Result<Vec<Matrix>>,
    finish: impl Fn(&Matrix) -> Result<Matrix>,
) -> Result<BasisPairResponseBlocks> {
    let sets: Vec<(&[f64], &[f64])> = requests
        .iter()
        .flatten()
        .map(|(left, right)| (left.as_slice(), right.as_slice()))
        .collect();
    let mut blocks = if sets.is_empty() {
        Vec::new()
    } else {
        cartesian(&sets)?
    }
    .into_iter();
    let mut take = |requested: &Option<(&Vec<f64>, &Vec<f64>)>| -> Result<Option<Matrix>> {
        match requested {
            None => Ok(None),
            Some(_) => {
                let block = blocks.next().ok_or_else(|| {
                    GxtbError::InvalidInput("response block count mismatch".to_string())
                })?;
                finish(&block).map(Some)
            }
        }
    };
    Ok(BasisPairResponseBlocks {
        left_dq: take(&requests[0])?,
        left_dcn: take(&requests[1])?,
        right_dq: take(&requests[2])?,
        right_dcn: take(&requests[3])?,
    })
}

/// Adds the (moved atom, axis) component of the pair's q-vSZP response to
/// `target`: the four precomputed blocks scaled by their chain-rule scalars.
pub(crate) fn accumulate_pair_response(
    target: &mut Matrix,
    blocks: &BasisPairResponseBlocks,
    left: &ShellBasis,
    right: &ShellBasis,
    moved_atom: usize,
    axis: usize,
    coordination_derivatives: &[Vec<[f64; 3]>],
    options: &GeneratedScfOptions,
) -> Result<()> {
    if let Some(block) = &blocks.left_dq {
        let scalar = response_scalar_dq(left, moved_atom, axis, options);
        if scalar != 0.0 {
            target.add_scaled_assign(block, scalar)?;
        }
    }
    if let Some(block) = &blocks.left_dcn {
        let scalar = response_scalar_dcn(left, moved_atom, axis, coordination_derivatives);
        if scalar != 0.0 {
            target.add_scaled_assign(block, scalar)?;
        }
    }
    if let Some(block) = &blocks.right_dq {
        let scalar = response_scalar_dq(right, moved_atom, axis, options);
        if scalar != 0.0 {
            target.add_scaled_assign(block, scalar)?;
        }
    }
    if let Some(block) = &blocks.right_dcn {
        let scalar = response_scalar_dcn(right, moved_atom, axis, coordination_derivatives);
        if scalar != 0.0 {
            target.add_scaled_assign(block, scalar)?;
        }
    }
    Ok(())
}

pub(crate) fn set_symmetric_block(
    matrix: &mut Matrix,
    left: &ShellBasis,
    right: &ShellBasis,
    block: &Matrix,
) {
    if left.ao_offset == right.ao_offset {
        for i in 0..left.ao_count {
            for j in 0..right.ao_count {
                matrix[(left.ao_offset + i, right.ao_offset + j)] = block[(i, j)];
            }
        }
        return;
    }
    for i in 0..left.ao_count {
        for j in 0..right.ao_count {
            let row = left.ao_offset + i;
            let col = right.ao_offset + j;
            matrix[(row, col)] = block[(i, j)];
            matrix[(col, row)] = block[(i, j)];
        }
    }
}

pub(crate) fn add_symmetric_block(
    matrix: &mut Matrix,
    left: &ShellBasis,
    right: &ShellBasis,
    block: &Matrix,
) {
    if left.ao_offset == right.ao_offset {
        for i in 0..left.ao_count {
            for j in 0..right.ao_count {
                matrix[(left.ao_offset + i, right.ao_offset + j)] += block[(i, j)];
            }
        }
        return;
    }
    for i in 0..left.ao_count {
        for j in 0..right.ao_count {
            let row = left.ao_offset + i;
            let col = right.ao_offset + j;
            matrix[(row, col)] += block[(i, j)];
            matrix[(col, row)] += block[(i, j)];
        }
    }
}

pub(crate) fn build_ao_shell_map(shells: &[ShellBasis]) -> Vec<usize> {
    let mut map = Vec::new();
    for (shell_index, shell) in shells.iter().enumerate() {
        map.extend(std::iter::repeat_n(shell_index, shell.ao_count));
    }
    map
}

pub(crate) fn build_shell_atom_map(shells: &[ShellBasis]) -> Vec<usize> {
    shells.iter().map(|shell| shell.atom_index).collect()
}

pub(crate) fn generated_electron_count(
    shells: &[ShellBasis],
    molecule: &Molecule,
    ao_count: usize,
) -> usize {
    let reference = shells
        .iter()
        .map(|shell| shell.reference_occupation)
        .sum::<f64>()
        .round() as i32;
    let electrons = (reference - molecule.total_charge()).max(0) as usize;
    electrons.min(2 * ao_count)
}

pub(crate) fn unrestricted_electron_counts(
    electrons: usize,
    spin_multiplicity: u8,
) -> Result<Option<(usize, usize)>> {
    if spin_multiplicity == 1 {
        return Ok(None);
    }
    let unpaired = usize::from(spin_multiplicity - 1);
    if electrons < unpaired {
        return Err(GxtbError::InvalidInput(format!(
            "spin multiplicity {spin_multiplicity} needs at least {unpaired} unpaired electrons, but generated electron count is {electrons}"
        )));
    }
    if !(electrons - unpaired).is_multiple_of(2) {
        return Err(GxtbError::InvalidInput(format!(
            "electron count {electrons} is incompatible with spin multiplicity {spin_multiplicity}"
        )));
    }
    let beta = (electrons - unpaired) / 2;
    let alpha = beta + unpaired;
    Ok(Some((alpha, beta)))
}

/// Load spin-resolved densities from a "PALPHA/PBETA idx value" (col-major) file
/// produced by `build_pconv` for an open-shell molden.
pub(crate) fn load_spin_densities(
    path: &str,
    n: usize,
) -> Result<(Option<Matrix>, Option<Matrix>)> {
    let text = std::fs::read_to_string(path)
        .map_err(|e| GxtbError::InvalidInput(format!("cannot read {path}: {e}")))?;
    let mut pa = Matrix::zeros(n, n);
    let mut pb = Matrix::zeros(n, n);
    for line in text.lines() {
        let mut it = line.split_whitespace();
        let tag = it.next();
        let idx: usize = it.next().and_then(|t| t.parse().ok()).unwrap_or(usize::MAX);
        let v: f64 = it.next().and_then(|t| t.parse().ok()).unwrap_or(0.0);
        if idx >= n * n {
            continue;
        }
        match tag {
            Some("PALPHA") => pa[(idx % n, idx / n)] = v,
            Some("PBETA") => pb[(idx % n, idx / n)] = v,
            _ => {}
        }
    }
    Ok((Some(pa), Some(pb)))
}

pub(crate) fn split_initial_density(
    density: Option<&Matrix>,
    alpha_electrons: usize,
    beta_electrons: usize,
) -> Result<(Option<Matrix>, Option<Matrix>)> {
    let Some(density) = density else {
        return Ok((None, None));
    };
    let total = alpha_electrons + beta_electrons;
    if total == 0 {
        return Ok((
            Some(Matrix::zeros(density.nrows(), density.ncols())),
            Some(Matrix::zeros(density.nrows(), density.ncols())),
        ));
    }
    let alpha_scale = alpha_electrons as f64 / total as f64;
    let beta_scale = beta_electrons as f64 / total as f64;
    Ok((
        Some(density.scaled(alpha_scale)),
        Some(density.scaled(beta_scale)),
    ))
}

pub(crate) fn restricted_result_from_unrestricted(
    unrestricted: &UnrestrictedScfResult,
) -> Result<ScfResult> {
    let mut fock = unrestricted.alpha_fock.clone();
    fock.add_assign(&unrestricted.beta_fock)?;
    fock = fock.scaled(0.5);
    let mut orbital_energies = unrestricted.orbital_energies_alpha.clone();
    orbital_energies.extend(unrestricted.orbital_energies_beta.iter().copied());
    Ok(ScfResult {
        energy_electronic: unrestricted.energy_electronic,
        density: unrestricted.density.clone(),
        fock,
        orbital_energies,
        cycles: unrestricted.cycles,
        converged: unrestricted.converged,
        history: unrestricted.history.clone(),
        // Carried through: the DC outputs already hold the SUM over both spin
        // channels (`Wα + Wβ`, `S_α + S_β`), which is exactly what this
        // spin-summed view needs. Dropping them here would leave a DC open-shell
        // run reporting a molecular entropy and a rebuilt `W`.
        dc: unrestricted.dc.clone(),
    })
}

// Test-only A/B switch of the overlap families: `true` restores the legacy
// value, derivative and response passes (read once on the caller thread of
// each builder).
#[cfg(test)]
std::thread_local! {
    pub(crate) static FORCE_SEPARATE_OVERLAP_PASSES: std::cell::Cell<bool> =
        const { std::cell::Cell::new(false) };
}

/// How many offsite family evaluations took the separate passes (a gate's
/// proof that the switch reached the builder rather than a worker thread).
#[cfg(test)]
pub(crate) static SEPARATE_OVERLAP_FAMILIES: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::molecule::{Atom, Molecule};

    /// Run `f` with the overlap families on their separate legacy passes.
    fn separate_overlap_passes<T>(f: impl FnOnce() -> T) -> T {
        struct Restore(bool);
        impl Drop for Restore {
            fn drop(&mut self) {
                FORCE_SEPARATE_OVERLAP_PASSES.with(|flag| flag.set(self.0));
            }
        }
        let _restore = Restore(FORCE_SEPARATE_OVERLAP_PASSES.with(|flag| flag.replace(true)));
        f()
    }

    fn shells_of(molecule: &Molecule) -> Vec<ShellBasis> {
        let parameters = ParameterStore::from_path("data/parameters").expect("parameters");
        let cn = crate::coordination::gxtb_erf_coordination_numbers(&parameters, molecule)
            .expect("cn")
            .values;
        let charges = eeqbc2025_basis_charges(&parameters, molecule).expect("charges");
        build_shell_basis(
            &parameters,
            molecule,
            &cn,
            &cn,
            &charges,
            &GeneratedScfOptions::default(),
        )
        .expect("shells")
    }

    fn assert_bits(reference: &Matrix, fused: &Matrix, what: &str) {
        assert_eq!(
            (reference.nrows(), reference.ncols()),
            (fused.nrows(), fused.ncols()),
            "{what}: shape"
        );
        for i in 0..reference.nrows() {
            for j in 0..reference.ncols() {
                assert_eq!(
                    reference[(i, j)].to_bits(),
                    fused[(i, j)].to_bits(),
                    "{what}[{i},{j}]: separate {:.17e} vs fused {:.17e}",
                    reference[(i, j)],
                    fused[(i, j)]
                );
            }
        }
    }

    /// The fused overlap families (one tabulated pass for the value, the
    /// centre-`A` derivatives and the q-vSZP responses) against the separate
    /// legacy passes, BIT FOR BIT, raw and diatomic-scaled: every shell pair of
    /// off-axis water and of cisplatin (s/p/d shells), each right shell also
    /// shifted off its atom (the periodic image shape), the `q` responses on.
    /// The response count is asserted so an all-`None` fixture cannot pass.
    #[test]
    fn fused_overlap_families_match_the_separate_passes_bit_for_bit() {
        let water = Molecule::new(
            vec![
                Atom {
                    atomic_number: 8,
                    position: [0.0, 0.0, 0.0],
                },
                Atom {
                    atomic_number: 1,
                    position: [0.12, 1.43, 1.02],
                },
                Atom {
                    atomic_number: 1,
                    position: [-0.2, -1.38, 1.1],
                },
            ],
            0,
        )
        .expect("water");
        let cisplatin = Molecule::from_xyz_file(
            "validation/oracle/parity_cases/cisplatin.xyz",
            crate::molecule::CoordinateUnit::Angstrom,
        )
        .expect("cisplatin");
        let mut families = 0usize;
        let mut responses = 0usize;
        for (label, molecule) in [("water", water), ("cisplatin", cisplatin)] {
            let shells = shells_of(&molecule);
            let nat = molecule.len();
            let mut options = GeneratedScfOptions::default();
            options.include_derivative_buffers = true;
            options.initial_charge_derivatives = Some(vec![vec![[0.0; 3]; nat]; nat]);
            let mut rights = shells.clone();
            for shell in &shells {
                let mut shifted = shell.clone();
                shifted.center = [
                    shell.center[0] + 2.0,
                    shell.center[1] - 1.0,
                    shell.center[2] + 0.5,
                ];
                rights.push(shifted);
            }
            for left in &shells {
                for right in &rights {
                    let offsite =
                        left.atom_index != right.atom_index || left.center != right.center;
                    for scaled in [false, true] {
                        let family = |separate: bool| {
                            if scaled {
                                scaled_overlap_family(
                                    left,
                                    right,
                                    options.diatomic_scales,
                                    &options,
                                    offsite,
                                    true,
                                    separate,
                                )
                            } else {
                                raw_overlap_family(left, right, &options, offsite, true, separate)
                            }
                            .expect("overlap family")
                        };
                        let (reference, fused) = (family(true), family(false));
                        let what = format!(
                            "[{label}] {} pair (atom {} l={}, atom {} l={})",
                            if scaled { "scaled" } else { "raw" },
                            left.atom_index,
                            left.angular_momentum,
                            right.atom_index,
                            right.angular_momentum
                        );
                        assert_bits(&reference.value, &fused.value, &format!("{what} value"));
                        match (&reference.derivs, &fused.derivs) {
                            (Some(r), Some(f)) => {
                                for axis in 0..3 {
                                    assert_bits(
                                        &r[axis],
                                        &f[axis],
                                        &format!("{what} d/dA[{axis}]"),
                                    );
                                }
                            }
                            (None, None) => (),
                            _ => panic!("{what}: derivative presence differs"),
                        }
                        for (name, r, f) in [
                            (
                                "left_dq",
                                &reference.responses.left_dq,
                                &fused.responses.left_dq,
                            ),
                            (
                                "left_dcn",
                                &reference.responses.left_dcn,
                                &fused.responses.left_dcn,
                            ),
                            (
                                "right_dq",
                                &reference.responses.right_dq,
                                &fused.responses.right_dq,
                            ),
                            (
                                "right_dcn",
                                &reference.responses.right_dcn,
                                &fused.responses.right_dcn,
                            ),
                        ] {
                            match (r, f) {
                                (Some(r), Some(f)) => {
                                    assert_bits(r, f, &format!("{what} {name}"));
                                    responses += 1;
                                }
                                (None, None) => (),
                                _ => panic!("{what}: response {name} presence differs"),
                            }
                        }
                        families += usize::from(offsite);
                    }
                }
            }
        }
        eprintln!(
            "fused overlap families: {families} offsite families, {responses} response blocks"
        );
        assert!(
            families > 100,
            "only {families} offsite families were compared"
        );
        assert!(
            responses > 100,
            "only {responses} response blocks were compared"
        );
    }

    /// The production energy and streamed gradient with the fused families
    /// equal those with the separate passes BIT FOR BIT on the general route
    /// (cisplatin), the separate run really took the separate passes, and the
    /// image kernels of the default route agree with both to rounding.
    #[test]
    fn the_fused_overlap_families_leave_the_streamed_gradient_bit_identical() {
        let calculator =
            crate::GxtbCalculator::new(ParameterStore::from_path("data/parameters").unwrap());
        let molecule = Molecule::from_xyz_file(
            "validation/oracle/parity_cases/cisplatin.xyz",
            crate::molecule::CoordinateUnit::Angstrom,
        )
        .unwrap();
        let options = GeneratedScfOptions::default();
        let run = || {
            crate::streamed_gradient(&calculator, &molecule, options.clone())
                .unwrap()
                .0
        };
        let before = SEPARATE_OVERLAP_FAMILIES.load(std::sync::atomic::Ordering::Relaxed);
        let reference =
            super::super::image_folds::with_general_route(|| separate_overlap_passes(run));
        let after = SEPARATE_OVERLAP_FAMILIES.load(std::sync::atomic::Ordering::Relaxed);
        assert!(
            after > before,
            "the separate switch never reached the overlap builder"
        );
        let fused = super::super::image_folds::with_general_route(run);
        let kernels = run();
        assert!((kernels.energy.total() - fused.energy.total()).abs() < 1.0e-10);
        for (k, f) in kernels.gradient.iter().flatten().zip(fused.gradient.iter().flatten()) {
            assert!((k - f).abs() < 1.0e-11, "{k:e} {f:e}");
        }
        assert_eq!(
            reference.energy.total().to_bits(),
            fused.energy.total().to_bits(),
            "energy moved"
        );
        let (g_ref, g_fused) = (&reference.gradient, &fused.gradient);
        for (atom, (r, f)) in g_ref.iter().zip(g_fused.iter()).enumerate() {
            for axis in 0..3 {
                assert_eq!(
                    r[axis].to_bits(),
                    f[axis].to_bits(),
                    "gradient atom {atom} axis {axis}: {:.17e} vs {:.17e}",
                    r[axis],
                    f[axis]
                );
            }
        }
    }

    /// Same-binary production cost of the fused families: `GE_XYZ` molecule,
    /// streamed E+G on the general route, median of three per mode (one warmup), no
    /// profiler. Energies must agree to the bit.
    #[test]
    #[ignore = "isolated release benchmark; fixed Rayon threads"]
    fn overlap_fused_production_cost() {
        use std::hint::black_box;
        use std::time::Instant;
        let path = std::env::var("GE_XYZ")
            .unwrap_or_else(|_| "validation/oracle/parity_cases/caffeine.xyz".into());
        let molecule =
            Molecule::from_xyz_file(&path, crate::molecule::CoordinateUnit::Angstrom).unwrap();
        let calculator =
            crate::GxtbCalculator::new(ParameterStore::from_path("data/parameters").unwrap());
        let options = GeneratedScfOptions::default();
        let median = |run: &mut dyn FnMut() -> f64| {
            run();
            let mut times: Vec<_> = (0..3).map(|_| run()).collect();
            times.sort_by(f64::total_cmp);
            times[1]
        };
        let timed = |separate: bool| {
            let t = Instant::now();
            let result = if separate {
                separate_overlap_passes(|| {
                    black_box(
                        crate::integrals::with_general_route(|| crate::streamed_gradient(&calculator, &molecule, options.clone())).unwrap(),
                    )
                })
            } else {
                black_box(
                    crate::integrals::with_general_route(|| crate::streamed_gradient(&calculator, &molecule, options.clone())).unwrap(),
                )
            };
            (t.elapsed().as_secs_f64(), result.0.energy.total())
        };
        let mut before_energy = 0.0;
        let before = median(&mut || {
            let (t, e) = timed(true);
            before_energy = e;
            t
        });
        let mut after_energy = 0.0;
        let after = median(&mut || {
            let (t, e) = timed(false);
            after_energy = e;
            t
        });
        assert_eq!(
            before_energy.to_bits(),
            after_energy.to_bits(),
            "the energy moved"
        );
        println!(
            "GE_CONFIG xyz={path} atoms={} threads={} repeats=3",
            molecule.len(),
            rayon::current_num_threads(),
        );
        println!("GE_CSV gxtb_separate_s,gxtb_fused_s,reduction_percent");
        println!(
            "GE_CSV {before:.9},{after:.9},{:.4}",
            100.0 * (before - after) / before
        );
    }

    fn raw_value(
        l_left: usize,
        ca: [f64; 3],
        l_right: usize,
        cb: [f64; 3],
        exps: &[f64],
        coeffs: &[f64],
    ) -> Matrix {
        let lf = contracted_functions(l_left, ca, exps, coeffs);
        let rf = contracted_functions(l_right, cb, exps, coeffs);
        let cart = cartesian_overlap_block(&lf, &rf).unwrap();
        spherical_overlap_from_cartesian(&cart, l_left, l_right).unwrap()
    }

    #[test]
    fn raw_block_center_second_derivatives_match_finite_difference() {
        // Contracted p-p block: PP second derivatives vs a 4-corner FD of the
        // raw spherical block value, plus the exact H_AB = -H_AA invariant.
        let exps = [1.3, 0.45];
        let coeffs = [0.6, 0.5];
        let ca = [0.12, -0.2, 0.33];
        let cb = [0.85, 0.4, -0.15];
        let (l_left, l_right) = (1usize, 1usize);
        let lf = contracted_functions(l_left, ca, &exps, &coeffs);
        let rf = contracted_functions(l_right, cb, &exps, &coeffs);
        let (h_aa, h_ab) =
            raw_block_deriv2_wrt_centers_from_functions(&lf, &rf, l_left, l_right).unwrap();

        let h = 2.0e-4;
        let (nsl, nsr) = (h_aa[0].nrows(), h_aa[0].ncols());
        for a in 0..3 {
            for b in 0..3 {
                let corner_aa = |sa: f64, sb: f64| {
                    let mut c = ca;
                    c[a] += sa * h;
                    c[b] += sb * h;
                    raw_value(l_left, c, l_right, cb, &exps, &coeffs)
                };
                let (aa_pp, aa_pm, aa_mp, aa_mm) = (
                    corner_aa(1.0, 1.0),
                    corner_aa(1.0, -1.0),
                    corner_aa(-1.0, 1.0),
                    corner_aa(-1.0, -1.0),
                );
                let corner_ab = |sa: f64, sb: f64| {
                    let mut la = ca;
                    la[a] += sa * h;
                    let mut lb = cb;
                    lb[b] += sb * h;
                    raw_value(l_left, la, l_right, lb, &exps, &coeffs)
                };
                let (ab_pp, ab_pm, ab_mp, ab_mm) = (
                    corner_ab(1.0, 1.0),
                    corner_ab(1.0, -1.0),
                    corner_ab(-1.0, 1.0),
                    corner_ab(-1.0, -1.0),
                );
                for i in 0..nsl {
                    for j in 0..nsr {
                        let fd_aa = (aa_pp[(i, j)] - aa_pm[(i, j)] - aa_mp[(i, j)] + aa_mm[(i, j)])
                            / (4.0 * h * h);
                        assert!(
                            (h_aa[3 * a + b][(i, j)] - fd_aa).abs() < 1.0e-5,
                            "AA[{a}][{b}]({i},{j}) {} vs {fd_aa}",
                            h_aa[3 * a + b][(i, j)]
                        );
                        let fd_ab = (ab_pp[(i, j)] - ab_pm[(i, j)] - ab_mp[(i, j)] + ab_mm[(i, j)])
                            / (4.0 * h * h);
                        assert!(
                            (h_ab[3 * a + b][(i, j)] - fd_ab).abs() < 1.0e-5,
                            "AB[{a}][{b}]({i},{j}) {} vs {fd_ab}",
                            h_ab[3 * a + b][(i, j)]
                        );
                        assert!(
                            (h_ab[3 * a + b][(i, j)] + h_aa[3 * a + b][(i, j)]).abs() < 1.0e-9,
                            "H_AB != -H_AA"
                        );
                    }
                }
            }
        }
    }
}
