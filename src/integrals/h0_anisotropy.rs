// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! H0 anisotropy (dipole-field) matrix construction.

use super::derivative_sink::{ChainKey, DerivativeFamily, DerivativeSink, MaterializeSink};
use super::*;

/// Image cutoff (bohr) for the periodic H0-anisotropy pair enumeration.
/// ONE definition: the value builder, the Cartesian derivative, the analytic
/// strain virial ([`periodic_h0_anisotropy_strain_stress`]) and the
/// matrix-level strain derivative
/// ([`periodic_h0_anisotropy_strain_derivatives`]) must enumerate the SAME
/// (pair, image) set, and the strain code's doc asserts that identity — a
/// second copy would let the assertion rot silently.
pub(crate) const H0_ANISOTROPY_IMAGE_CUTOFF: f64 = 25.0;

pub(crate) fn validate_generated_h0_anisotropy(
    input: Option<&GeneratedH0AnisotropyInput>,
    ao_count: usize,
    atom_count: usize,
    include_derivative_buffers: bool,
) -> Result<Option<(Matrix, Vec<Matrix>)>> {
    let Some(input) = input else {
        return Ok(None);
    };

    if input.matrix.nrows() != ao_count || input.matrix.ncols() != ao_count {
        return Err(GxtbError::DimensionMismatch {
            context: "generated H0 anisotropy matrix".to_string(),
            expected: format!("{}x{}", ao_count, ao_count),
            actual: format!("{}x{}", input.matrix.nrows(), input.matrix.ncols()),
        });
    }

    if !input.derivatives.is_empty() {
        let expected_components = 3 * atom_count;
        if input.derivatives.len() != expected_components {
            return Err(GxtbError::DimensionMismatch {
                context: "generated H0 anisotropy derivative components".to_string(),
                expected: format!("{} matrices", expected_components),
                actual: format!("{} matrices", input.derivatives.len()),
            });
        }
        for (idx, derivative) in input.derivatives.iter().enumerate() {
            if derivative.nrows() != ao_count || derivative.ncols() != ao_count {
                return Err(GxtbError::DimensionMismatch {
                    context: format!("generated H0 anisotropy derivative component {}", idx),
                    expected: format!("{}x{}", ao_count, ao_count),
                    actual: format!("{}x{}", derivative.nrows(), derivative.ncols()),
                });
            }
        }
    }

    let derivatives = if include_derivative_buffers {
        input.derivatives.clone()
    } else {
        Vec::new()
    };
    Ok(Some((input.matrix.clone(), derivatives)))
}

pub(crate) fn resolve_generated_h0_anisotropy(
    parameters: &ParameterStore,
    molecule: &Molecule,
    shells: &[ShellBasis],
    coordination_derivatives: &[Vec<[f64; 3]>],
    options: &GeneratedScfOptions,
    ao_count: usize,
) -> Result<Option<(Matrix, Vec<Matrix>)>> {
    if options.h0_anisotropy.is_some() {
        return validate_generated_h0_anisotropy(
            options.h0_anisotropy.as_ref(),
            ao_count,
            molecule.len(),
            options.include_derivative_buffers,
        );
    }
    if !options.include_h0_anisotropy {
        return Ok(None);
    }
    let view = parameters.gxtb();
    build_generated_h0_anisotropy(
        &view,
        molecule,
        shells,
        coordination_derivatives,
        options,
        ao_count,
    )
    .map(Some)
}

#[derive(Clone, Debug)]
pub(crate) struct H0RawMultipoleBlock {
    pub(crate) overlap: Matrix,
    pub(crate) dipole: [Matrix; 3],
    pub(crate) quadrupole: [Matrix; 6],
}

impl H0RawMultipoleBlock {
    pub(crate) fn zeros(nrows: usize, ncols: usize) -> Self {
        Self {
            overlap: Matrix::zeros(nrows, ncols),
            dipole: std::array::from_fn(|_| Matrix::zeros(nrows, ncols)),
            quadrupole: std::array::from_fn(|_| Matrix::zeros(nrows, ncols)),
        }
    }

    pub(crate) fn add_assign(&mut self, rhs: &Self) -> Result<()> {
        self.overlap.add_assign(&rhs.overlap)?;
        for axis in 0..3 {
            self.dipole[axis].add_assign(&rhs.dipole[axis])?;
        }
        for component in 0..6 {
            self.quadrupole[component].add_assign(&rhs.quadrupole[component])?;
        }
        Ok(())
    }

    pub(crate) fn add_scaled_assign(&mut self, rhs: &Self, factor: f64) -> Result<()> {
        self.overlap.add_scaled_assign(&rhs.overlap, factor)?;
        for axis in 0..3 {
            self.dipole[axis].add_scaled_assign(&rhs.dipole[axis], factor)?;
        }
        for component in 0..6 {
            self.quadrupole[component].add_scaled_assign(&rhs.quadrupole[component], factor)?;
        }
        Ok(())
    }
}

/// Per-pair result of the H0 anisotropy build: the base block plus the sparse
/// list of nonzero derivative-component blocks. Pairs are independent, so the
/// heavy integral work runs in parallel; the results are merged IN PAIR ORDER,
/// which keeps the accumulation deterministic.
struct H0PairContribution {
    left_index: usize,
    right_index: usize,
    base: Matrix,
    derivative_blocks: Vec<(usize, Matrix)>,
    /// Linear mode only: the rank-one terms, each emitted once as a chain
    /// block (`derivative_sink` module docs).
    chain_blocks: Vec<(ChainKey, Matrix)>,
}

/// Shared read-only inputs for the per-pair contribution builders.
struct H0PairContext<'a> {
    shells: &'a [ShellBasis],
    atom_fields: &'a [[f64; 3]],
    atom_field_derivatives: &'a [Vec<[f64; 3]>],
    coordination_derivatives: &'a [Vec<[f64; 3]>],
    options: &'a GeneratedScfOptions,
    component_count: usize,
    /// The sink CONTRACTS: emit the q-vSZP response and the atom-field
    /// derivative as chain blocks and form per-component blocks only for the
    /// direct centre derivative. `false` keeps the per-component path, which
    /// is what the materialized family is bit-identical to.
    linear: bool,
    /// Test-only A/B switch: run the legacy value + centre-derivative passes
    /// instead of the fused pair pass (same-binary benchmark isolation; the
    /// results are bit-identical either way).
    separate_passes: bool,
}

/// `∂F_{A,a}/∂R_c` as chain rows: `rows[A][a][moved][axis]` is
/// `atom_field_derivatives[3·moved + axis][A][a]` — the table the
/// per-component path reads one element of, transposed so that one row is
/// one (atom, field component).
fn field_chain_rows(
    atom_field_derivatives: &[Vec<[f64; 3]>],
    nat: usize,
) -> Vec<[Vec<[f64; 3]>; 3]> {
    (0..nat)
        .map(|atom| {
            std::array::from_fn(|a| {
                (0..nat)
                    .map(|moved| {
                        std::array::from_fn(|axis| {
                            atom_field_derivatives[3 * moved + axis][atom][a]
                        })
                    })
                    .collect()
            })
        })
        .collect()
}

pub(crate) fn build_generated_h0_anisotropy(
    view: &GxtbParameterView<'_>,
    molecule: &Molecule,
    shells: &[ShellBasis],
    coordination_derivatives: &[Vec<[f64; 3]>],
    options: &GeneratedScfOptions,
    ao_count: usize,
) -> Result<(Matrix, Vec<Matrix>)> {
    // Materialized front (design §12 (response caching and streaming (iv))); the sink reproduces the former
    // `add_symmetric_block` scatter block for block.
    let mut sink = MaterializeSink::new();
    let matrix = build_generated_h0_anisotropy_into(
        view,
        molecule,
        shells,
        coordination_derivatives,
        options,
        ao_count,
        &mut sink,
    )?;
    Ok((matrix, sink.take(DerivativeFamily::H0Anisotropy)))
}

/// [`build_generated_h0_anisotropy`] with `∂A/∂R` delivered to `sink` block
/// by block (AO×AO, `DerivativeFamily::H0Anisotropy`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn build_generated_h0_anisotropy_into(
    view: &GxtbParameterView<'_>,
    molecule: &Molecule,
    shells: &[ShellBasis],
    coordination_derivatives: &[Vec<[f64; 3]>],
    options: &GeneratedScfOptions,
    ao_count: usize,
    sink: &mut dyn DerivativeSink,
) -> Result<Matrix> {
    use rayon::prelude::*;
    let pair_parameters = build_h0_anisotropy_pair_parameters(molecule, view)?;
    let atom_fields = build_h0_anisotropy_atom_fields(molecule, &pair_parameters)?;
    let mut matrix = Matrix::zeros(ao_count, ao_count);
    let component_count = if options.include_derivative_buffers {
        3 * molecule.len()
    } else {
        0
    };
    if component_count > 0 {
        sink.reserve(
            DerivativeFamily::H0Anisotropy,
            ao_count,
            ao_count,
            component_count,
        )?;
    }
    let atom_field_derivatives = if options.include_derivative_buffers {
        build_h0_anisotropy_atom_field_derivatives(molecule, &pair_parameters)?
    } else {
        Vec::new()
    };
    let linear = component_count > 0 && sink.contracts();
    let field_rows = if linear {
        field_chain_rows(&atom_field_derivatives, molecule.len())
    } else {
        Vec::new()
    };
    // Test-only A/B switch, read once on the caller thread (the pair closures
    // run on rayon workers, which must see the same value): the legacy two
    // passes vs the fused pair pass.
    #[cfg(test)]
    let separate_passes = FORCE_SEPARATE_H0_PASSES.with(std::cell::Cell::get);
    #[cfg(not(test))]
    let separate_passes = false;
    let context = H0PairContext {
        shells,
        atom_fields: &atom_fields,
        atom_field_derivatives: &atom_field_derivatives,
        coordination_derivatives,
        options,
        component_count,
        linear,
        separate_passes,
    };

    let mut merge = |contribution: H0PairContribution| {
        let left = &shells[contribution.left_index];
        let right = &shells[contribution.right_index];
        add_symmetric_block(&mut matrix, left, right, &contribution.base);
        let mirror = left.ao_offset != right.ao_offset;
        for (component, block) in &contribution.derivative_blocks {
            sink.add_block(
                DerivativeFamily::H0Anisotropy,
                *component,
                left.ao_offset,
                right.ao_offset,
                block,
                mirror,
            );
        }
        for (key, block) in &contribution.chain_blocks {
            // The row each key names: the table the per-component path reads
            // `response_scalar_dq` / `response_scalar_dcn` / the field
            // derivative from, at the key's atom.
            let row: &[[f64; 3]] = match *key {
                ChainKey::Charge(atom) => match options.initial_charge_derivatives.as_deref() {
                    Some(rows) => &rows[atom],
                    None => continue,
                },
                ChainKey::Coordination(atom) => &coordination_derivatives[atom],
                ChainKey::Field(atom, a) => &field_rows[atom][a],
            };
            sink.add_chain_block(
                DerivativeFamily::H0Anisotropy,
                left.ao_offset,
                right.ao_offset,
                block,
                mirror,
                *key,
                row,
            );
        }
    };

    // Periodic branch (PBC Phase 6): Γ-fold of the anisotropy blocks. The
    // home same-atom pairs keep the molecular ONSITE path; every image pair
    // — including same-atom shells across cells (the Phase 5a lesson) —
    // takes the OFFSITE path with the right shell's center shifted by T
    // (fields are per-home-atom and translation-invariant). With derivative
    // buffers (PBC Phase 7) the per-image contributions carry their
    // derivative blocks too: the offsite machinery is compositional (moved
    // == both atoms sums both center derivatives, which cancels exactly by
    // translation invariance for same-atom image pairs; the shift-vector
    // derivative is zero there), and the atom-field derivatives fold over
    // images in term_parameters.
    if let Some(cell) = molecule.cell() {
        // Overlap-type multipole blocks (Gaussian decay); 25 bohr keeps every
        // non-negligible image pair (see PERIODIC_OVERLAP_CUTOFF).
        let centers: Vec<[f64; 3]> = shells.iter().map(|shell| shell.center).collect();
        let images = crate::periodic::lattice_translations_within(
            cell,
            H0_ANISOTROPY_IMAGE_CUTOFF,
            crate::periodic::neighbors::pair_margin_positions(cell, &centers),
        )?;
        // One item per (shell pair, contributing image). The per-item block
        // + derivative builds are the O(pairs·images·components) cost, so
        // they run in parallel (read-only `context`) and merge IN ITEM ORDER
        // — deterministic, identical to the former sequential fold.
        enum H0AnisoItem {
            Onsite {
                left: usize,
                right: usize,
            },
            Offsite {
                left: usize,
                right: usize,
                translation: [f64; 3],
            },
        }
        let mut items = Vec::new();
        for left_index in 0..shells.len() {
            for right_index in left_index..shells.len() {
                let same_atom = shells[left_index].atom_index == shells[right_index].atom_index;
                for image in &images {
                    if image.is_home() && same_atom {
                        items.push(H0AnisoItem::Onsite {
                            left: left_index,
                            right: right_index,
                        });
                        continue;
                    }
                    let t = image.translation;
                    let separation: f64 = (0..3)
                        .map(|axis| {
                            let d = shells[left_index].center[axis]
                                - (shells[right_index].center[axis] + t[axis]);
                            d * d
                        })
                        .sum::<f64>()
                        .sqrt();
                    if separation > H0_ANISOTROPY_IMAGE_CUTOFF {
                        continue;
                    }
                    items.push(H0AnisoItem::Offsite {
                        left: left_index,
                        right: right_index,
                        translation: t,
                    });
                }
            }
        }
        crate::profiler::record_batch(
            "h0aniso.periodic_items",
            items.len() as u64,
            std::time::Duration::ZERO,
        );
        for chunk in items.chunks(64) {
            let compute_scope = crate::profiler::profile_scope("h0aniso.compute");
            let contributions = chunk
                .par_iter()
                .map(|item| match item {
                    H0AnisoItem::Onsite { left, right } => {
                        h0_onsite_pair_contribution(&context, *left, *right)
                    }
                    H0AnisoItem::Offsite {
                        left,
                        right,
                        translation,
                    } => {
                        let mut shifted = shells[*right].clone();
                        for axis in 0..3 {
                            shifted.center[axis] += translation[axis];
                        }
                        h0_offsite_pair_contribution_with_right(&context, *left, *right, &shifted)
                    }
                })
                .collect::<Result<Vec<_>>>()?;
            drop(compute_scope);
            let _merge_scope = crate::profiler::profile_scope("h0aniso.merge");
            contributions.into_iter().for_each(&mut merge);
        }
        // `merge`'s borrow of the sink ended at its last use above.
        if linear {
            sink.resolve_chains();
        }
        return Ok(matrix);
    }

    let mut onsite_pairs = Vec::new();
    let mut offsite_pairs = Vec::new();
    for left_index in 0..shells.len() {
        for right_index in left_index..shells.len() {
            if shells[left_index].atom_index == shells[right_index].atom_index {
                onsite_pairs.push((left_index, right_index));
            } else {
                offsite_pairs.push((left_index, right_index));
            }
        }
    }
    for chunk in onsite_pairs.chunks(64) {
        let compute_scope = crate::profiler::profile_scope("h0aniso.compute");
        let contributions = chunk
            .par_iter()
            .map(|&(left_index, right_index)| {
                h0_onsite_pair_contribution(&context, left_index, right_index)
            })
            .collect::<Result<Vec<_>>>()?;
        drop(compute_scope);
        let _merge_scope = crate::profiler::profile_scope("h0aniso.merge");
        contributions.into_iter().for_each(&mut merge);
    }
    for chunk in offsite_pairs.chunks(64) {
        let compute_scope = crate::profiler::profile_scope("h0aniso.compute");
        let contributions = chunk
            .par_iter()
            .map(|&(left_index, right_index)| {
                h0_offsite_pair_contribution(&context, left_index, right_index)
            })
            .collect::<Result<Vec<_>>>()?;
        drop(compute_scope);
        let _merge_scope = crate::profiler::profile_scope("h0aniso.merge");
        contributions.into_iter().for_each(&mut merge);
    }
    if linear {
        sink.resolve_chains();
    }

    Ok(matrix)
}

/// The q-vSZP response terms of a pair in linear mode: each transformed
/// response block keyed by the chain row its per-component scalar is read
/// from (`response_scalar_dq` / `response_scalar_dcn` of its side's atom).
fn response_chain_blocks(
    left: &ShellBasis,
    right: &ShellBasis,
    t_left_dq: Option<Matrix>,
    t_left_dcn: Option<Matrix>,
    t_right_dq: Option<Matrix>,
    t_right_dcn: Option<Matrix>,
) -> Vec<(ChainKey, Matrix)> {
    [
        (ChainKey::Charge(left.atom_index), t_left_dq),
        (ChainKey::Coordination(left.atom_index), t_left_dcn),
        (ChainKey::Charge(right.atom_index), t_right_dq),
        (ChainKey::Coordination(right.atom_index), t_right_dcn),
    ]
    .into_iter()
    .filter_map(|(key, block)| block.map(|block| (key, block)))
    .collect()
}

fn h0_onsite_pair_contribution(
    context: &H0PairContext<'_>,
    left_index: usize,
    right_index: usize,
) -> Result<H0PairContribution> {
    let left = &context.shells[left_index];
    let right = &context.shells[right_index];
    let options = context.options;
    let center_atom = left.atom_index;
    let origin = left.center;
    // One tabulated pass serves the value blocks and the centre derivatives
    // when derivative buffers are on; the legacy value-only call otherwise.
    // The test-only `separate_passes` switch restores the two legacy passes
    // for same-binary benchmarking (bit-identical either way).
    let want_derivs = options.include_derivative_buffers;
    let (raw, responses, centers) = if want_derivs && !context.separate_passes {
        let ((raw, responses), centers) =
            h0_pair_blocks_with_centers(left, right, origin, options)?;
        (raw, responses, Some(centers))
    } else {
        let (raw, responses) = build_h0_pair_blocks(left, right, origin, options, want_derivs)?;
        let centers = want_derivs
            .then(|| h0_raw_multipole_center_derivative_blocks(left, right, origin))
            .transpose()?;
        (raw, responses, centers)
    };

    let base = h0_anisotropy_matrix_from_dipole_field(
        &raw.dipole,
        negated_field(context.atom_fields[center_atom]),
    )?;
    let mut derivative_blocks = Vec::new();

    if options.include_derivative_buffers {
        // Everything downstream of the raw derivative block is LINEAR in it, so
        // the (per-pair constant) q-vSZP response blocks are transformed through
        // the dipole-field contraction ONCE and each of the 3*nat components is
        // assembled from a few scaled adds; only the center-atom components
        // carry a geometric center derivative, and the field derivative is a
        // 3-term AXPY over the raw dipole blocks.
        let field = negated_field(context.atom_fields[center_atom]);
        let transform = |block: &Option<H0RawMultipoleBlock>| -> Result<Option<Matrix>> {
            block
                .as_ref()
                .map(|b| h0_anisotropy_matrix_from_dipole_field(&b.dipole, field))
                .transpose()
        };
        let t_left_dq = transform(&responses.left_dq)?;
        let t_left_dcn = transform(&responses.left_dcn)?;
        let t_right_dq = transform(&responses.right_dq)?;
        let t_right_dcn = transform(&responses.right_dcn)?;
        // Onsite pair: moving the center atom moves BOTH gaussian centers and
        // the gauge origin, so both center-derivative sides contribute (one
        // gradient sweep yields all three axes).
        let centers = centers.expect("the fused pair pass runs with derivative buffers");
        let mut t_center = [const { None }; 3];
        for (axis, slot) in t_center.iter_mut().enumerate() {
            let mut combined =
                h0_anisotropy_matrix_from_dipole_field(&centers.left[axis].dipole, field)?;
            let right_part =
                h0_anisotropy_matrix_from_dipole_field(&centers.right[axis].dipole, field)?;
            combined.add_assign(&right_part)?;
            *slot = Some(combined);
        }
        if context.linear {
            // The per-component loop below, term by term: the centre
            // derivative on the centre atom's three components, the four
            // response transforms and the field derivative
            // `−∂F_{centre}/∂R_c · D` as chain blocks.
            for (axis, t) in t_center.into_iter().enumerate() {
                if let Some(t) = t {
                    derivative_blocks.push((3 * center_atom + axis, t));
                }
            }
            let mut chain_blocks =
                response_chain_blocks(left, right, t_left_dq, t_left_dcn, t_right_dq, t_right_dcn);
            for (a, dipole) in raw.dipole.iter().enumerate() {
                chain_blocks.push((ChainKey::Field(center_atom, a), dipole.scaled(-1.0)));
            }
            return Ok(H0PairContribution {
                left_index,
                right_index,
                base,
                derivative_blocks,
                chain_blocks,
            });
        }
        for component in 0..context.component_count {
            let moved_atom = component / 3;
            let axis = component % 3;
            let mut derivative_block = Matrix::zeros(left.ao_count, right.ao_count);
            if moved_atom == center_atom
                && let Some(t) = &t_center[axis]
            {
                derivative_block.add_assign(t)?;
            }
            let mut add = |t: &Option<Matrix>, scalar: f64| -> Result<()> {
                if let Some(t) = t
                    && scalar != 0.0
                {
                    derivative_block.add_scaled_assign(t, scalar)?;
                }
                Ok(())
            };
            add(
                &t_left_dq,
                response_scalar_dq(left, moved_atom, axis, options),
            )?;
            add(
                &t_left_dcn,
                response_scalar_dcn(left, moved_atom, axis, context.coordination_derivatives),
            )?;
            add(
                &t_right_dq,
                response_scalar_dq(right, moved_atom, axis, options),
            )?;
            add(
                &t_right_dcn,
                response_scalar_dcn(right, moved_atom, axis, context.coordination_derivatives),
            )?;
            let dfield = negated_field(context.atom_field_derivatives[component][center_atom]);
            for (a, &df) in dfield.iter().enumerate() {
                if df != 0.0 {
                    derivative_block.add_scaled_assign(&raw.dipole[a], df)?;
                }
            }
            if derivative_block.max_abs() > 0.0 {
                derivative_blocks.push((component, derivative_block));
            }
        }
    }

    Ok(H0PairContribution {
        left_index,
        right_index,
        base,
        derivative_blocks,
        chain_blocks: Vec::new(),
    })
}

fn h0_offsite_pair_contribution(
    context: &H0PairContext<'_>,
    left_index: usize,
    right_index: usize,
) -> Result<H0PairContribution> {
    let right = &context.shells[right_index];
    h0_offsite_pair_contribution_with_right(context, left_index, right_index, right)
}

/// Offsite contribution with an explicit (possibly image-shifted) right
/// shell: the periodic fold passes a clone with `center += T` (home atom
/// index preserved, so the atom fields and the merge routing stay correct).
fn h0_offsite_pair_contribution_with_right(
    context: &H0PairContext<'_>,
    left_index: usize,
    right_index: usize,
    right: &ShellBasis,
) -> Result<H0PairContribution> {
    let left = &context.shells[left_index];
    let options = context.options;
    let shift_displacement = pair_displacement(left, right);
    let origin = left.center;
    // Fused value+centre pass with derivative buffers; legacy value-only call
    // otherwise (the shifted image shell shares exponents/coefficients, so the
    // shared table is valid for it too). The test-only `separate_passes`
    // switch restores the two legacy passes for same-binary benchmarking.
    let want_derivs = options.include_derivative_buffers;
    let (raw, responses, centers) = if want_derivs && !context.separate_passes {
        let ((raw, responses), centers) =
            h0_pair_blocks_with_centers(left, right, origin, options)?;
        (raw, responses, Some(centers))
    } else {
        let (raw, responses) = build_h0_pair_blocks(left, right, origin, options, want_derivs)?;
        let centers = want_derivs
            .then(|| h0_raw_multipole_center_derivative_blocks(left, right, origin))
            .transpose()?;
        (raw, responses, centers)
    };
    let shifted = h0_shift_multipole_integrals(
        &raw.overlap,
        &raw.dipole,
        &raw.quadrupole,
        shift_displacement,
    )?;
    let base = h0_anisotropy_offsite_block(
        &raw.dipole,
        &shifted.dipole,
        context.atom_fields[left.atom_index],
        context.atom_fields[right.atom_index],
    )?;
    let mut derivative_blocks = Vec::new();

    if options.include_derivative_buffers {
        // Same linearization as the onsite loop: for components that do not
        // move either pair atom the derivative is a scalar combination of the
        // four per-pair response blocks pushed through the (linear) shift +
        // dipole-field transforms; the up to six geometric components keep the
        // full path (center derivative + shift-vector derivative).
        let field_left = context.atom_fields[left.atom_index];
        let field_right = context.atom_fields[right.atom_index];
        let transform = |block: &Option<H0RawMultipoleBlock>| -> Result<Option<Matrix>> {
            block
                .as_ref()
                .map(|b| {
                    let shifted_response = h0_shift_multipole_integrals_derivative(
                        &raw.overlap,
                        &raw.dipole,
                        &raw.quadrupole,
                        shift_displacement,
                        &b.overlap,
                        &b.dipole,
                        &b.quadrupole,
                        [0.0; 3],
                    )?;
                    h0_anisotropy_offsite_block(
                        &b.dipole,
                        &shifted_response.dipole,
                        field_left,
                        field_right,
                    )
                })
                .transpose()
        };
        let t_left_dq = transform(&responses.left_dq)?;
        let t_left_dcn = transform(&responses.left_dcn)?;
        let t_right_dq = transform(&responses.right_dq)?;
        let t_right_dcn = transform(&responses.right_dcn)?;
        let centers = centers.expect("the fused pair pass runs with derivative buffers");
        if context.linear {
            // The per-component loop below split by linearity: on the pair
            // atoms' components the FULL path with the response removed (the
            // centre and shift-vector derivative — the transforms are linear,
            // so the full block is this plus the response transforms), the
            // response transforms on every component as chain blocks, and the
            // field derivative `−½(∂F_right·D_shifted + ∂F_left·D)` as chain
            // blocks.
            let no_response = H0PairResponseBlocks {
                left_dq: None,
                left_dcn: None,
                right_dq: None,
                right_dcn: None,
            };
            let mut atoms = vec![left.atom_index];
            if right.atom_index != left.atom_index {
                atoms.push(right.atom_index);
            }
            for moved_atom in atoms {
                for axis in 0..3 {
                    let raw_derivative = h0_raw_multipole_spherical_derivative_block(
                        left,
                        right,
                        moved_atom,
                        axis,
                        context.coordination_derivatives,
                        options,
                        &no_response,
                        &centers,
                    )?;
                    let d_shift = pair_displacement_derivative(
                        left.atom_index,
                        right.atom_index,
                        moved_atom,
                        axis,
                    );
                    let shifted_derivative = h0_shift_multipole_integrals_derivative(
                        &raw.overlap,
                        &raw.dipole,
                        &raw.quadrupole,
                        shift_displacement,
                        &raw_derivative.overlap,
                        &raw_derivative.dipole,
                        &raw_derivative.quadrupole,
                        d_shift,
                    )?;
                    derivative_blocks.push((
                        3 * moved_atom + axis,
                        h0_anisotropy_offsite_block(
                            &raw_derivative.dipole,
                            &shifted_derivative.dipole,
                            field_left,
                            field_right,
                        )?,
                    ));
                }
            }
            let mut chain_blocks =
                response_chain_blocks(left, right, t_left_dq, t_left_dcn, t_right_dq, t_right_dcn);
            for a in 0..3 {
                chain_blocks.push((
                    ChainKey::Field(right.atom_index, a),
                    shifted.dipole[a].scaled(-0.5),
                ));
                chain_blocks.push((
                    ChainKey::Field(left.atom_index, a),
                    raw.dipole[a].scaled(-0.5),
                ));
            }
            return Ok(H0PairContribution {
                left_index,
                right_index,
                base,
                derivative_blocks,
                chain_blocks,
            });
        }
        for component in 0..context.component_count {
            let moved_atom = component / 3;
            let axis = component % 3;
            let mut derivative_block = if moved_atom == left.atom_index
                || moved_atom == right.atom_index
            {
                let raw_derivative = h0_raw_multipole_spherical_derivative_block(
                    left,
                    right,
                    moved_atom,
                    axis,
                    context.coordination_derivatives,
                    options,
                    &responses,
                    &centers,
                )?;
                let d_shift = pair_displacement_derivative(
                    left.atom_index,
                    right.atom_index,
                    moved_atom,
                    axis,
                );
                let shifted_derivative = h0_shift_multipole_integrals_derivative(
                    &raw.overlap,
                    &raw.dipole,
                    &raw.quadrupole,
                    shift_displacement,
                    &raw_derivative.overlap,
                    &raw_derivative.dipole,
                    &raw_derivative.quadrupole,
                    d_shift,
                )?;
                h0_anisotropy_offsite_block(
                    &raw_derivative.dipole,
                    &shifted_derivative.dipole,
                    field_left,
                    field_right,
                )?
            } else {
                let mut block = Matrix::zeros(left.ao_count, right.ao_count);
                let mut add = |t: &Option<Matrix>, scalar: f64| -> Result<()> {
                    if let Some(t) = t
                        && scalar != 0.0
                    {
                        block.add_scaled_assign(t, scalar)?;
                    }
                    Ok(())
                };
                add(
                    &t_left_dq,
                    response_scalar_dq(left, moved_atom, axis, options),
                )?;
                add(
                    &t_left_dcn,
                    response_scalar_dcn(left, moved_atom, axis, context.coordination_derivatives),
                )?;
                add(
                    &t_right_dq,
                    response_scalar_dq(right, moved_atom, axis, options),
                )?;
                add(
                    &t_right_dcn,
                    response_scalar_dcn(right, moved_atom, axis, context.coordination_derivatives),
                )?;
                block
            };
            // Field-derivative part: h0_anisotropy_offsite_block is linear in
            // the fields, -0.5 * (dF_right . shifted-dipole + dF_left .
            // raw-dipole).
            let dfield_left = context.atom_field_derivatives[component][left.atom_index];
            let dfield_right = context.atom_field_derivatives[component][right.atom_index];
            for a in 0..3 {
                if dfield_right[a] != 0.0 {
                    derivative_block
                        .add_scaled_assign(&shifted.dipole[a], -0.5 * dfield_right[a])?;
                }
                if dfield_left[a] != 0.0 {
                    derivative_block.add_scaled_assign(&raw.dipole[a], -0.5 * dfield_left[a])?;
                }
            }
            if derivative_block.max_abs() > 0.0 {
                derivative_blocks.push((component, derivative_block));
            }
        }
    }

    Ok(H0PairContribution {
        left_index,
        right_index,
        base,
        derivative_blocks,
        chain_blocks: Vec::new(),
    })
}

pub(crate) fn h0_anisotropy_offsite_block(
    left_dipole_integrals: &[Matrix; 3],
    right_dipole_integrals: &[Matrix; 3],
    left_field: [f64; 3],
    right_field: [f64; 3],
) -> Result<Matrix> {
    // The reference get_hamiltonian uses the right atom field with the right-centered
    // shifted dipoles and the left atom field with the left-centered raw dipoles:
    // -1/2 * (F_right . D_right + F_left . D_left).
    let mut out = h0_anisotropy_matrix_from_dipole_field(right_dipole_integrals, right_field)?;
    let other = h0_anisotropy_matrix_from_dipole_field(left_dipole_integrals, left_field)?;
    out.add_assign(&other)?;
    scale_matrix_in_place(&mut out, -0.5);
    Ok(out)
}

pub(crate) fn negated_field(field: [f64; 3]) -> [f64; 3] {
    [-field[0], -field[1], -field[2]]
}

pub(crate) fn pair_displacement(left: &ShellBasis, right: &ShellBasis) -> [f64; 3] {
    [
        left.center[0] - right.center[0],
        left.center[1] - right.center[1],
        left.center[2] - right.center[2],
    ]
}

pub(crate) fn scale_matrix_in_place(matrix: &mut Matrix, scale: f64) {
    if (scale - 1.0).abs() <= f64::EPSILON {
        return;
    }
    for row in 0..matrix.nrows() {
        for col in 0..matrix.ncols() {
            matrix[(row, col)] *= scale;
        }
    }
}

pub(crate) fn pair_displacement_derivative(
    left_atom: usize,
    right_atom: usize,
    moved_atom: usize,
    axis: usize,
) -> [f64; 3] {
    let mut derivative = [0.0; 3];
    if moved_atom == left_atom {
        derivative[axis] += 1.0;
    }
    if moved_atom == right_atom {
        derivative[axis] -= 1.0;
    }
    derivative
}

/// Reference (single-contraction) implementation; production uses
/// `h0_raw_multipole_spherical_blocks_multi`.
///
/// # What the bit-identity claim is actually covered by
///
/// This paragraph used to read "…which is bit-identical per set (verified by
/// `moment_cgto_multi_sets_matches_per_set_calls`)". That test is real, but it
/// lives in `formula::overlap` and compares `formula::moment_cgto_multi_sets`
/// against per-power `moment_cgto` calls -- the PRIMITIVE-PAIR batching kernel,
/// one layer below this function. `h0_raw_multipole_spherical_blocks_multi`
/// calls that kernel, so the kernel's batching is gated; the step this pair of
/// wrappers adds on top of it -- that the two assemble the kernel's output into
/// the SAME spherical block -- is gated by
/// [`tests::multi_set_blocks_are_bit_identical_to_the_single_set_reference`],
/// which is the DECISION design §12 additions (a) asked for: the reference is
/// wired into a gate rather than deleted, so "kept as a cross gate" means
/// "still called".
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn h0_raw_multipole_spherical_block(
    left: &ShellBasis,
    right: &ShellBasis,
    left_coefficients: &[f64],
    right_coefficients: &[f64],
    origin: [f64; 3],
) -> Result<H0RawMultipoleBlock> {
    let left_functions = left.cartesian_functions(left_coefficients);
    let right_functions = right.cartesian_functions(right_coefficients);
    let mut cart = H0RawMultipoleBlock::zeros(left_functions.len(), right_functions.len());
    for (i, left_function) in left_functions.iter().enumerate() {
        for (j, right_function) in right_functions.iter().enumerate() {
            let value = h0_multipole_integral_cgto(left_function, right_function, origin)?;
            cart.overlap[(i, j)] = value.monopole;
            for axis in 0..3 {
                cart.dipole[axis][(i, j)] = value.dipole[axis];
            }
            for component in 0..6 {
                cart.quadrupole[component][(i, j)] = value.quadrupole[component];
            }
        }
    }
    h0_cartesian_multipole_block_to_spherical(left, right, &cart)
}

/// Per-pair q-vSZP response blocks: the coefficient derivative of a shell for
/// any (moved atom, axis) is `dcoeff_dq * s_dq + dcoeff_dcn * s_dcn` with fixed
/// vectors and per-component scalars, so the four response integral blocks are
/// built ONCE per shell pair and every one of the 3*nat derivative components
/// is a scalar combination (previously a full integral rebuild per component —
/// the dominant analytic-gradient cost on 50+ atom systems).
pub(crate) struct H0PairResponseBlocks {
    left_dq: Option<H0RawMultipoleBlock>,
    left_dcn: Option<H0RawMultipoleBlock>,
    right_dq: Option<H0RawMultipoleBlock>,
    right_dcn: Option<H0RawMultipoleBlock>,
}

/// Base moment block and q-vSZP response blocks for one shell pair, computed
/// in a SINGLE pass over the primitive pairs (all five contractions share the
/// per-primitive-pair 1D integrals; see `moment_cgto_multi_sets`).
pub(crate) fn build_h0_pair_blocks(
    left: &ShellBasis,
    right: &ShellBasis,
    origin: [f64; 3],
    options: &GeneratedScfOptions,
    include_responses: bool,
) -> Result<(H0RawMultipoleBlock, H0PairResponseBlocks)> {
    // Cartesian-gradient path: the dq response blocks are only useful when the
    // per-atom Cartesian charge derivatives exist to contract them with.
    build_h0_pair_blocks_with_dq(
        left,
        right,
        origin,
        include_responses,
        include_responses && options.initial_charge_derivatives.is_some(),
    )
}

/// [`build_h0_pair_blocks`] with the dq response gating made EXPLICIT: the
/// strain path (the analytic H0-anisotropy strain) contracts the dq blocks with the analytic EEQ-BC charge
/// STRAIN tensors instead of `options.initial_charge_derivatives` (which the
/// stress assembly does not populate), so it must force `have_dq = true`.
pub(crate) fn build_h0_pair_blocks_with_dq(
    left: &ShellBasis,
    right: &ShellBasis,
    origin: [f64; 3],
    include_responses: bool,
    have_dq: bool,
) -> Result<(H0RawMultipoleBlock, H0PairResponseBlocks)> {
    let (sets, tags) = h0_pair_response_sets(left, right, include_responses, have_dq);
    let mut blocks: Vec<Option<H0RawMultipoleBlock>> =
        h0_raw_multipole_spherical_blocks_multi(left, right, &sets, origin)?
            .into_iter()
            .map(Some)
            .collect();
    let raw = blocks[0].take().expect("base contraction present");
    let mut take = |tag: Option<usize>| tag.and_then(|index| blocks[index].take());
    Ok((
        raw,
        H0PairResponseBlocks {
            left_dq: take(tags[0]),
            left_dcn: take(tags[1]),
            right_dq: take(tags[2]),
            right_dcn: take(tags[3]),
        },
    ))
}

/// Value + centre derivatives of one shell pair from ONE tabulated pass
/// ([`moment_blocks_and_grad_shells_sets`]): the fused replacement for calling
/// [`build_h0_pair_blocks`] and [`h0_raw_multipole_center_derivative_blocks`]
/// per pair. The `(raw, responses)` half is the `include_responses = true`
/// [`build_h0_pair_blocks`] result bit for bit (same sets, same tags, same
/// split), and the centres are the
/// [`h0_raw_multipole_center_derivative_blocks`] result bit for bit.
fn h0_pair_blocks_with_centers(
    left: &ShellBasis,
    right: &ShellBasis,
    origin: [f64; 3],
    options: &GeneratedScfOptions,
) -> Result<(
    (H0RawMultipoleBlock, H0PairResponseBlocks),
    H0CenterDerivativeBlocks,
)> {
    let have_dq = options.initial_charge_derivatives.is_some();
    let (sets, tags) = h0_pair_response_sets(left, right, true, have_dq);
    let (values, batches) = crate::formula::overlap::moment_blocks_and_grad_shells_sets(
        shell_side(left, &left.exponents),
        shell_side(right, &right.exponents),
        origin,
        &crate::formula::H0_MULTIPOLE_POWERS,
        &sets,
    )?;
    let mut blocks: Vec<Option<H0RawMultipoleBlock>> =
        h0_spherical_blocks_from_flat(left, right, &values, sets.len())?
            .into_iter()
            .map(Some)
            .collect();
    let raw = blocks[0].take().expect("base contraction present");
    let mut take = |tag: Option<usize>| tag.and_then(|index| blocks[index].take());
    Ok((
        (
            raw,
            H0PairResponseBlocks {
                left_dq: take(tags[0]),
                left_dcn: take(tags[1]),
                right_dq: take(tags[2]),
                right_dcn: take(tags[3]),
            },
        ),
        h0_centers_from_batches(left, right, &batches)?,
    ))
}

/// Coefficient sets (base first, then the active response vectors) and their
/// response tags for one shell pair — the set assembly both the legacy and
/// the fused pair builders share.
fn h0_pair_response_sets<'a>(
    left: &'a ShellBasis,
    right: &'a ShellBasis,
    include_responses: bool,
    have_dq: bool,
) -> (Vec<(&'a [f64], &'a [f64])>, [Option<usize>; 4]) {
    let have_dq = include_responses && have_dq;
    let mut sets: Vec<(&[f64], &[f64])> =
        vec![(left.coefficients.as_slice(), right.coefficients.as_slice())];
    // Set indices (into `sets`) for each active response vector.
    let mut tags = [None; 4];
    if include_responses {
        if have_dq && left.response.dcoeff_dq.iter().any(|v| *v != 0.0) {
            tags[0] = Some(sets.len());
            sets.push((&left.response.dcoeff_dq, &right.coefficients));
        }
        if left.response.dcoeff_dcn.iter().any(|v| *v != 0.0) {
            tags[1] = Some(sets.len());
            sets.push((&left.response.dcoeff_dcn, &right.coefficients));
        }
        if have_dq && right.response.dcoeff_dq.iter().any(|v| *v != 0.0) {
            tags[2] = Some(sets.len());
            sets.push((&left.coefficients, &right.response.dcoeff_dq));
        }
        if right.response.dcoeff_dcn.iter().any(|v| *v != 0.0) {
            tags[3] = Some(sets.len());
            sets.push((&left.coefficients, &right.response.dcoeff_dcn));
        }
    }
    (sets, tags)
}

/// Raw multipole spherical blocks for several coefficient sets over one shell
/// pair in one primitive-pair pass; bit-identical per set to
/// `h0_raw_multipole_spherical_block`.
pub(crate) fn h0_raw_multipole_spherical_blocks_multi(
    left: &ShellBasis,
    right: &ShellBasis,
    sets: &[(&[f64], &[f64])],
    origin: [f64; 3],
) -> Result<Vec<H0RawMultipoleBlock>> {
    // Every set's Cartesian blocks from one tabulated pass (each entry bit for
    // bit the per-function `moment_cgto_multi_sets`).
    let values = crate::formula::overlap::moment_blocks_shells_sets(
        shell_side(left, &left.exponents),
        shell_side(right, &right.exponents),
        origin,
        &crate::formula::H0_MULTIPOLE_POWERS,
        sets,
    )?;
    h0_spherical_blocks_from_flat(left, right, &values, sets.len())
}

/// Per-set Cartesian→spherical H0 multipole blocks from one flat value table
/// in [`moment_blocks_shells_sets`] layout (`(set · n_powers + power)`).
fn h0_spherical_blocks_from_flat(
    left: &ShellBasis,
    right: &ShellBasis,
    values: &[f64],
    set_count: usize,
) -> Result<Vec<H0RawMultipoleBlock>> {
    let rows = crate::formula::cartesian_angular_tuples(left.angular_momentum).len();
    let cols = crate::formula::cartesian_angular_tuples(right.angular_momentum).len();
    let n_powers = crate::formula::H0_MULTIPOLE_POWERS.len();
    (0..set_count)
        .map(|set| {
            let block =
                |power: usize| flat_block_matrix(values, set * n_powers + power, rows, cols);
            let cart = H0RawMultipoleBlock {
                overlap: block(0)?,
                dipole: [block(1)?, block(2)?, block(3)?],
                quadrupole: [
                    block(4)?,
                    block(5)?,
                    block(6)?,
                    block(7)?,
                    block(8)?,
                    block(9)?,
                ],
            };
            h0_cartesian_multipole_block_to_spherical(left, right, &cart)
        })
        .collect()
}

pub(crate) fn h0_raw_multipole_spherical_derivative_block(
    left: &ShellBasis,
    right: &ShellBasis,
    moved_atom: usize,
    axis: usize,
    coordination_derivatives: &[Vec<[f64; 3]>],
    options: &GeneratedScfOptions,
    responses: &H0PairResponseBlocks,
    centers: &H0CenterDerivativeBlocks,
) -> Result<H0RawMultipoleBlock> {
    let mut out = H0RawMultipoleBlock::zeros(left.ao_count, right.ao_count);

    if moved_atom == left.atom_index {
        out.add_assign(&centers.left[axis])?;
    }
    if moved_atom == right.atom_index {
        out.add_assign(&centers.right[axis])?;
    }

    let dq_scalar = |shell: &ShellBasis| -> f64 {
        options
            .initial_charge_derivatives
            .as_ref()
            .and_then(|rows| rows.get(shell.atom_index))
            .and_then(|row| row.get(moved_atom))
            .map(|axes| axes[axis])
            .unwrap_or(0.0)
    };
    let dcn_scalar = |shell: &ShellBasis| -> f64 {
        coordination_derivatives[shell.atom_index][moved_atom][axis]
    };
    let mut add_scaled = |block: &Option<H0RawMultipoleBlock>, scalar: f64| -> Result<()> {
        if let Some(block) = block
            && scalar != 0.0
        {
            out.add_scaled_assign(block, scalar)?;
        }
        Ok(())
    };
    add_scaled(&responses.left_dq, dq_scalar(left))?;
    add_scaled(&responses.left_dcn, dcn_scalar(left))?;
    add_scaled(&responses.right_dq, dq_scalar(right))?;
    add_scaled(&responses.right_dcn, dcn_scalar(right))?;

    Ok(out)
}

/// Geometric (center) derivative blocks for all six (moved atom, axis)
/// combinations of a shell pair in ONE gradient-integral sweep: the per-AO-pair
/// `h0_multipole_integral_grad_cgto` result already carries the left-center,
/// right-center, and gauge-origin derivatives for every axis, so evaluating it
/// once per pair replaces the previous per-(moved, axis) re-evaluation (a 6x
/// redundancy that dominated the analytic-gradient wall time).
pub(crate) struct H0CenterDerivativeBlocks {
    /// d/d(left center) + d/d(origin) per axis (origin rides the left atom).
    pub(crate) left: [H0RawMultipoleBlock; 3],
    /// d/d(right center) per axis.
    pub(crate) right: [H0RawMultipoleBlock; 3],
}

pub(crate) fn h0_raw_multipole_center_derivative_blocks(
    left: &ShellBasis,
    right: &ShellBasis,
    origin: [f64; 3],
) -> Result<H0CenterDerivativeBlocks> {
    // Every Cartesian pair's gradient batch from one tabulated shell-pair pass
    // (bit for bit the per-pair `moment_grad_cgto_multi` that
    // `h0_multipole_integral_grad_cgto` wraps; powers in its order: monopole,
    // dipole x/y/z, quadrupole xx/xy/yy/xz/yz/zz).
    let batches = crate::formula::overlap::moment_grad_blocks_shells(
        &left.shell_functions(&left.coefficients),
        &right.shell_functions(&right.coefficients),
        origin,
        &crate::formula::H0_MULTIPOLE_POWERS,
    )?;
    h0_centers_from_batches(left, right, &batches)
}

/// Centre-derivative blocks from gradient batches in
/// [`moment_grad_blocks_shells`] order (one entry per Cartesian function
/// pair): the batch→Cartesian scatter plus the Cartesian→spherical finish.
fn h0_centers_from_batches(
    left: &ShellBasis,
    right: &ShellBasis,
    batches: &[crate::formula::overlap::MomentGradBatch],
) -> Result<H0CenterDerivativeBlocks> {
    let rows = crate::formula::cartesian_angular_tuples(left.angular_momentum).len();
    let cols = crate::formula::cartesian_angular_tuples(right.angular_momentum).len();
    let mut cart_left: [H0RawMultipoleBlock; 3] =
        std::array::from_fn(|_| H0RawMultipoleBlock::zeros(rows, cols));
    let mut cart_right: [H0RawMultipoleBlock; 3] =
        std::array::from_fn(|_| H0RawMultipoleBlock::zeros(rows, cols));
    for i in 0..rows {
        for j in 0..cols {
            let batch = &batches[i * cols + j];
            for axis in 0..3 {
                cart_left[axis].overlap[(i, j)] =
                    batch.d_center_a[0][axis] + batch.d_origin[0][axis];
                cart_right[axis].overlap[(i, j)] = batch.d_center_b[0][axis];
                for component in 0..3 {
                    cart_left[axis].dipole[component][(i, j)] =
                        batch.d_center_a[1 + component][axis] + batch.d_origin[1 + component][axis];
                    cart_right[axis].dipole[component][(i, j)] =
                        batch.d_center_b[1 + component][axis];
                }
                for component in 0..6 {
                    cart_left[axis].quadrupole[component][(i, j)] =
                        batch.d_center_a[4 + component][axis] + batch.d_origin[4 + component][axis];
                    cart_right[axis].quadrupole[component][(i, j)] =
                        batch.d_center_b[4 + component][axis];
                }
            }
        }
    }
    let to_spherical = |carts: [H0RawMultipoleBlock; 3]| -> Result<[H0RawMultipoleBlock; 3]> {
        let [x, y, z] = carts;
        Ok([
            h0_cartesian_multipole_block_to_spherical(left, right, &x)?,
            h0_cartesian_multipole_block_to_spherical(left, right, &y)?,
            h0_cartesian_multipole_block_to_spherical(left, right, &z)?,
        ])
    };
    Ok(H0CenterDerivativeBlocks {
        left: to_spherical(cart_left)?,
        right: to_spherical(cart_right)?,
    })
}

/// FULLY-ANALYTIC frozen-density strain virial of the periodic H0-anisotropy
/// sector (the analytic H0-anisotropy strain, — the closed-form replacement for the retired
/// six-probe operator-FD route in `calculator::periodic_stress`; the FD code
/// survives only as the test reference
/// `h0_anisotropy_strain_virial_fd_reference` there).
///
/// Returns all nine affine derivatives of the frozen-density energy. A rigid
/// rotation can do work on an individual sector at fixed AO density. Retaining
/// that antisymmetric part allows cancellation against the other sectors in
/// the total stationary energy. Engineering strains contract with the symmetric
/// part only after the sectors have been assembled.
///
/// Scalar-carrier decomposition (the molecular analytic Hessian pattern,
/// `hessian::frozen_h0aniso_analytic`): per (shell pair, image) item, with
/// `m_p = w·tr(P ⊗ B_p)` the density-contracted overlap/dipole moment scalars
/// about origin = the LEFT center and `w` the symmetric-add weight,
///
/// ```text
///   onsite  (same atom, home image): e = −Σ_ax F_A[ax]·m_dip[ax]
///   offsite (everything else):       e = −½ Σ_ax [ F_A[ax]·m_dip[ax]
///                                        + F_B[ax]·(m_dip[ax] + m_ov·shift[ax]) ]
/// ```
///
/// (`shift = center_L − center_R − T`; production shift operator
/// `shifted_dipole = dipole + overlap·shift`). Every carrier's strain
/// derivative is exact:
/// * `m_p` position channel: the pair depends on geometry only through
///   `u = center_R + T − center_L` (origin rides the LEFT center), and affine
///   strain maps `u → (1+ε)u`, so `∂m_p/∂ε_αβ = t_p[α]·u_β` with `t_p` the
///   density-contracted RIGHT-center derivative blocks
///   ([`h0_raw_multipole_center_derivative_blocks`]) — manifestly
///   translation-invariant, and alive for same-atom IMAGE pairs (`u = T`
///   strains) exactly where the Cartesian derivative is zero;
/// * `m_p` coefficient channels: the q-vSZP response blocks (the SAME
///   `build_h0_pair_blocks` contractions the operator uses) times the analytic
///   basis-CN strain `dCN/dε` and EEQ-BC charge strain `dq/dε` foundations;
/// * `shift`: transforms as a vector, `∂shift_ax/∂ε_αβ = δ_{ax,α}·shift_β`;
/// * `F`: [`build_h0_anisotropy_atom_field_strain_derivatives`].
///
/// The general g-xTB erf CN chain is identically ZERO for this operator: the
/// general CN enters `build_shell_basis` only through the H0 shell LEVELS,
/// which the anisotropy pair blocks never read (fields are pure pair-distance
/// functions; coefficients respond to the q-vSZP basis CN and the EEQ-BC
/// charges only) — the FD reference rebuilds it merely as a `build_shell_basis`
/// input, and the part gates (which strain it) confirm the null chain.
pub(crate) fn periodic_h0_anisotropy_strain_stress(
    view: &GxtbParameterView<'_>,
    molecule: &Molecule,
    shells: &[ShellBasis],
    density: &Matrix,
    cn_strain: &[[[f64; 3]; 3]],
    q_strain: &[[[f64; 3]; 3]],
) -> Result<[[f64; 3]; 3]> {
    use rayon::prelude::*;
    let cell = molecule.cell().ok_or_else(|| {
        GxtbError::InvalidInput(
            "periodic H0-anisotropy strain stress requires a periodic cell".to_string(),
        )
    })?;
    let nat = molecule.len();
    if cn_strain.len() != nat || q_strain.len() != nat {
        return Err(GxtbError::DimensionMismatch {
            context: "H0-anisotropy strain foundations".to_string(),
            expected: format!("{nat} per-atom strain tensors"),
            actual: format!(
                "{} CN and {} q strain tensors",
                cn_strain.len(),
                q_strain.len()
            ),
        });
    }
    let pair_parameters = build_h0_anisotropy_pair_parameters(molecule, view)?;
    let atom_fields = build_h0_anisotropy_atom_fields(molecule, &pair_parameters)?;
    let field_strain =
        build_h0_anisotropy_atom_field_strain_derivatives(molecule, &pair_parameters)?;

    // Identical (pair, image) enumeration to the production operator build in
    // [`build_generated_h0_anisotropy`] — same 25-bohr cutoff, same margin,
    // same onsite/offsite routing — so every block the operator folds has its
    // strain leg here and nothing else.
    let centers_list: Vec<[f64; 3]> = shells.iter().map(|shell| shell.center).collect();
    let images = crate::periodic::lattice_translations_within(
        cell,
        H0_ANISOTROPY_IMAGE_CUTOFF,
        crate::periodic::neighbors::pair_margin_positions(cell, &centers_list),
    )?;
    struct StrainItem {
        left: usize,
        right: usize,
        /// `None` = the onsite (same atom, home image) path.
        translation: Option<[f64; 3]>,
    }
    let mut items = Vec::new();
    for left_index in 0..shells.len() {
        for right_index in left_index..shells.len() {
            let same_atom = shells[left_index].atom_index == shells[right_index].atom_index;
            for image in &images {
                if image.is_home() && same_atom {
                    items.push(StrainItem {
                        left: left_index,
                        right: right_index,
                        translation: None,
                    });
                    continue;
                }
                let t = image.translation;
                let separation: f64 = (0..3)
                    .map(|axis| {
                        let d = shells[left_index].center[axis]
                            - (shells[right_index].center[axis] + t[axis]);
                        d * d
                    })
                    .sum::<f64>()
                    .sqrt();
                if separation > H0_ANISOTROPY_IMAGE_CUTOFF {
                    continue;
                }
                items.push(StrainItem {
                    left: left_index,
                    right: right_index,
                    translation: Some(t),
                });
            }
        }
    }

    // Density-contracted block trace with the production symmetric-add weight
    // (`add_symmetric_block` adds the transpose to the mirror block unless the
    // AO offsets coincide, and the density is symmetric).
    let block_trace = |left: &ShellBasis, right: &ShellBasis, block: &Matrix| -> f64 {
        let weight = if left.ao_offset == right.ao_offset {
            1.0
        } else {
            2.0
        };
        let mut acc = 0.0;
        for i in 0..left.ao_count {
            for j in 0..right.ao_count {
                acc += density[(left.ao_offset + i, right.ao_offset + j)] * block[(i, j)];
            }
        }
        weight * acc
    };
    // Overlap + dipole scalars of one (optional) response block.
    let response_scalars = |left: &ShellBasis,
                            right: &ShellBasis,
                            block: &Option<H0RawMultipoleBlock>|
     -> Option<[f64; 4]> {
        block.as_ref().map(|b| {
            [
                block_trace(left, right, &b.overlap),
                block_trace(left, right, &b.dipole[0]),
                block_trace(left, right, &b.dipole[1]),
                block_trace(left, right, &b.dipole[2]),
            ]
        })
    };

    let partials = items
        .par_iter()
        .map(|item| -> Result<[[f64; 3]; 3]> {
            let mut local = [[0.0f64; 3]; 3];
            let left = &shells[item.left];
            let atom_a = left.atom_index;
            let Some(translation) = item.translation else {
                // ONSITE: `e = −Σ_ax F_A[ax]·m_dip[ax]`. All three centers ride
                // one home atom (`u = 0`), so the position channel is zero and
                // only the field-strain and coefficient-response legs survive.
                let right = &shells[item.right];
                let (raw, responses) =
                    build_h0_pair_blocks_with_dq(left, right, left.center, true, true)?;
                let m_dip = [
                    block_trace(left, right, &raw.dipole[0]),
                    block_trace(left, right, &raw.dipole[1]),
                    block_trace(left, right, &raw.dipole[2]),
                ];
                let v_left_dq = response_scalars(left, right, &responses.left_dq);
                let v_left_dcn = response_scalars(left, right, &responses.left_dcn);
                let v_right_dq = response_scalars(left, right, &responses.right_dq);
                let v_right_dcn = response_scalars(left, right, &responses.right_dcn);
                let field = atom_fields[atom_a];
                let dfield = &field_strain[atom_a];
                for (a, local_row) in local.iter_mut().enumerate() {
                    for (b, slot) in local_row.iter_mut().enumerate() {
                        let s_q = q_strain[atom_a][a][b];
                        let s_cn = cn_strain[atom_a][a][b];
                        let mut acc = 0.0;
                        for ax in 0..3 {
                            let mut dm = 0.0;
                            if let Some(v) = &v_left_dq {
                                dm += v[1 + ax] * s_q;
                            }
                            if let Some(v) = &v_left_dcn {
                                dm += v[1 + ax] * s_cn;
                            }
                            if let Some(v) = &v_right_dq {
                                dm += v[1 + ax] * s_q;
                            }
                            if let Some(v) = &v_right_dcn {
                                dm += v[1 + ax] * s_cn;
                            }
                            acc -= dfield[ax][a][b] * m_dip[ax] + field[ax] * dm;
                        }
                        *slot += acc;
                    }
                }
                return Ok(local);
            };
            // OFFSITE (distinct atoms AND same-atom image pairs): shift the
            // right shell exactly like the operator fold (home atom index
            // preserved so the fields and foundations stay home-indexed).
            let mut right = shells[item.right].clone();
            for axis in 0..3 {
                right.center[axis] += translation[axis];
            }
            let atom_b = right.atom_index;
            let origin = left.center;
            let u = [
                right.center[0] - left.center[0],
                right.center[1] - left.center[1],
                right.center[2] - left.center[2],
            ];
            let shift = [-u[0], -u[1], -u[2]];
            let (raw, responses) = build_h0_pair_blocks_with_dq(left, &right, origin, true, true)?;
            let centers = h0_raw_multipole_center_derivative_blocks(left, &right, origin)?;
            let m_ov = block_trace(left, &right, &raw.overlap);
            let m_dip = [
                block_trace(left, &right, &raw.dipole[0]),
                block_trace(left, &right, &raw.dipole[1]),
                block_trace(left, &right, &raw.dipole[2]),
            ];
            // `t_p[γ] = ∂m_p/∂u_γ`: the RIGHT-center derivative blocks (the
            // left-center + origin family is exactly their negative by
            // translation invariance and never needs contracting).
            let mut t_ov = [0.0; 3];
            let mut t_dip = [[0.0; 3]; 3];
            for gamma in 0..3 {
                t_ov[gamma] = block_trace(left, &right, &centers.right[gamma].overlap);
                for ax in 0..3 {
                    t_dip[gamma][ax] = block_trace(left, &right, &centers.right[gamma].dipole[ax]);
                }
            }
            let v_left_dq = response_scalars(left, &right, &responses.left_dq);
            let v_left_dcn = response_scalars(left, &right, &responses.left_dcn);
            let v_right_dq = response_scalars(left, &right, &responses.right_dq);
            let v_right_dcn = response_scalars(left, &right, &responses.right_dcn);
            let f_a = atom_fields[atom_a];
            let f_b = atom_fields[atom_b];
            let df_a = &field_strain[atom_a];
            let df_b = &field_strain[atom_b];
            for (a, local_row) in local.iter_mut().enumerate() {
                for (b, slot) in local_row.iter_mut().enumerate() {
                    let s_l_q = q_strain[atom_a][a][b];
                    let s_l_cn = cn_strain[atom_a][a][b];
                    let s_r_q = q_strain[atom_b][a][b];
                    let s_r_cn = cn_strain[atom_b][a][b];
                    let response_channel = |power: usize| -> f64 {
                        let mut dm = 0.0;
                        if let Some(v) = &v_left_dq {
                            dm += v[power] * s_l_q;
                        }
                        if let Some(v) = &v_left_dcn {
                            dm += v[power] * s_l_cn;
                        }
                        if let Some(v) = &v_right_dq {
                            dm += v[power] * s_r_q;
                        }
                        if let Some(v) = &v_right_dcn {
                            dm += v[power] * s_r_cn;
                        }
                        dm
                    };
                    let dm_ov = t_ov[a] * u[b] + response_channel(0);
                    let mut acc = 0.0;
                    for ax in 0..3 {
                        let dm_dip = t_dip[a][ax] * u[b] + response_channel(1 + ax);
                        let dshift = if ax == a { shift[b] } else { 0.0 };
                        acc += df_a[ax][a][b] * m_dip[ax]
                            + f_a[ax] * dm_dip
                            + df_b[ax][a][b] * (m_dip[ax] + m_ov * shift[ax])
                            + f_b[ax] * (dm_dip + dm_ov * shift[ax] + m_ov * dshift);
                    }
                    *slot += -0.5 * acc;
                }
            }
            Ok(local)
        })
        .collect::<Result<Vec<[[f64; 3]; 3]>>>()?;
    // ORDERED, not `try_reduce`: `f64` addition is not associative, so the
    // grouping of this sum is part of its value, and a work-stealing reduction
    // groups by thread count and load. Collecting in item order and summing
    // serially makes the result depend only on the item enumeration. The
    // serial tail is one 3x3 add per item; the cost of this function is the
    // integral work inside the map.
    let raw_virial = {
        let mut total = [[0.0f64; 3]; 3];
        for partial in &partials {
            for (total_row, partial_row) in total.iter_mut().zip(partial.iter()) {
                for (total_slot, partial_slot) in total_row.iter_mut().zip(partial_row.iter()) {
                    *total_slot += *partial_slot;
                }
            }
        }
        total
    };

    Ok(raw_virial)
}

/// FULLY-ANALYTIC MATRIX-LEVEL strain derivative of the periodic
/// H0-anisotropy operator (the periodic Jet seed): the nine `∂H_aniso/∂ε_αβ` as
/// `ao_count × ao_count` matrices indexed `3α+β`.
///
/// This is the OPERATOR sibling of [`periodic_h0_anisotropy_strain_stress`],
/// which returns only the density-contracted scalar `tr(P ∂H_aniso/∂ε)`. The
/// strain Fock derivative `F^{(ε)} = ∂F/∂ε|_P`
/// (`response::strain_response::strain_fock_derivatives`) needs the matrix:
/// the anisotropy is a geometry-only core-Hamiltonian term (density
/// INDEPENDENT — no Mulliken-charge channel, see `frozen_h0aniso_molecular`),
/// so its whole contribution to `∂F/∂ε|_P` IS this tensor.
///
/// The return is the RAW AFFINE derivative — no symmetric `½(W_αβ + W_βα)`
/// projection, unlike the virial: the consumer indexes all nine components and
/// applies `CONV-VOIGT` itself through
/// [`StrainBasis`](crate::response::strain_frame::StrainBasis), and projecting
/// here would silently halve every shear column. Contracting this tensor with
/// the density and projecting afterwards reproduces the virial — the cross
/// gate `h0_anisotropy_strain_matrix_contracts_to_the_production_virial`, which
/// is a real check because the two are INDEPENDENT assemblies: the virial
/// contracts each moment block to a scalar `m_p` first and multiplies scalars,
/// this one keeps the blocks and contracts last.
///
/// Same product rule, same carriers, same `(pair, image)` enumeration as the
/// virial (`H0_ANISOTROPY_IMAGE_CUTOFF`, home same-atom pairs onsite and every
/// other pair/image offsite with the right centre shifted by `T`), and the
/// per-item blocks are merged with the production
/// [`add_symmetric_block`](super::basis::add_symmetric_block) so the fold is the
/// exact derivative of the operator AS BUILT by
/// [`build_generated_h0_anisotropy`]:
///
/// * ONSITE (`u = 0`, both centres and the gauge origin ride one atom): only
///   the field strain and the q-vSZP coefficient response survive,
///   `∂/∂ε_αβ [−Σ_ax F_A[ax]·D[ax]] = −Σ_ax (∂F_A[ax]/∂ε_αβ·D[ax] + F_A[ax]·∂D[ax]/∂ε_αβ)`;
/// * OFFSITE, with `u = c_R + T − c_L` and `shift = −u`: the pair depends on
///   geometry through `u` alone (the origin rides the LEFT centre), affine
///   strain maps `u → (1+ε)u`, so the position channel of any moment block `B`
///   is `∂B/∂ε_αβ = B'_α·u_β` with `B'` the RIGHT-centre derivative blocks; the
///   shift transforms as a vector (`∂shift_ax/∂ε_αβ = δ_{ax,α}·shift_β`) and
///   the shifted dipole follows `D̃ = D + S·shift` term by term.
///
/// `cn_strain` is `∂CN^{qvszp}/∂ε` and `q_strain` is `∂q^{EEQ}/∂ε` — the SAME
/// foundations the virial and every other basis leg take. The general g-xTB erf
/// CN chain is identically zero here for the reason the virial documents (the
/// anisotropy pair blocks never read the H0 shell levels).
///
/// # Errors
/// A molecule without a cell; strain foundations of the wrong length; any
/// per-pair integral failure.
pub(crate) fn periodic_h0_anisotropy_strain_derivatives(
    view: &GxtbParameterView<'_>,
    molecule: &Molecule,
    shells: &[ShellBasis],
    ao_count: usize,
    cn_strain: &[[[f64; 3]; 3]],
    q_strain: &[[[f64; 3]; 3]],
) -> Result<Vec<Matrix>> {
    use rayon::prelude::*;
    let cell = molecule.cell().ok_or_else(|| {
        GxtbError::InvalidInput(
            "periodic H0-anisotropy strain derivatives require a periodic cell".to_string(),
        )
    })?;
    let nat = molecule.len();
    if cn_strain.len() != nat || q_strain.len() != nat {
        return Err(GxtbError::DimensionMismatch {
            context: "H0-anisotropy strain foundations".to_string(),
            expected: format!("{nat} per-atom strain tensors"),
            actual: format!(
                "{} CN and {} q strain tensors",
                cn_strain.len(),
                q_strain.len()
            ),
        });
    }
    let pair_parameters = build_h0_anisotropy_pair_parameters(molecule, view)?;
    let atom_fields = build_h0_anisotropy_atom_fields(molecule, &pair_parameters)?;
    let field_strain =
        build_h0_anisotropy_atom_field_strain_derivatives(molecule, &pair_parameters)?;

    // IDENTICAL (pair, image) enumeration to the operator build and to the
    // virial — one convention, three consumers.
    let centers_list: Vec<[f64; 3]> = shells.iter().map(|shell| shell.center).collect();
    let images = crate::periodic::lattice_translations_within(
        cell,
        H0_ANISOTROPY_IMAGE_CUTOFF,
        crate::periodic::neighbors::pair_margin_positions(cell, &centers_list),
    )?;
    struct StrainMatrixItem {
        left: usize,
        right: usize,
        /// `None` = the onsite (same atom, home image) path.
        translation: Option<[f64; 3]>,
    }
    let mut items = Vec::new();
    for left_index in 0..shells.len() {
        for right_index in left_index..shells.len() {
            let same_atom = shells[left_index].atom_index == shells[right_index].atom_index;
            for image in &images {
                if image.is_home() && same_atom {
                    items.push(StrainMatrixItem {
                        left: left_index,
                        right: right_index,
                        translation: None,
                    });
                    continue;
                }
                let t = image.translation;
                let separation: f64 = (0..3)
                    .map(|axis| {
                        let d = shells[left_index].center[axis]
                            - (shells[right_index].center[axis] + t[axis]);
                        d * d
                    })
                    .sum::<f64>()
                    .sqrt();
                if separation > H0_ANISOTROPY_IMAGE_CUTOFF {
                    continue;
                }
                items.push(StrainMatrixItem {
                    left: left_index,
                    right: right_index,
                    translation: Some(t),
                });
            }
        }
    }

    let mut tensor = vec![Matrix::zeros(ao_count, ao_count); 9];
    // Chunked parallel build + merge IN ITEM ORDER: deterministic, and the
    // peak memory is one chunk of nine small pair blocks rather than nine
    // `ao_count × ao_count` matrices per item.
    for chunk in items.chunks(64) {
        let built = chunk
            .par_iter()
            .map(|item| -> Result<(usize, usize, Vec<Matrix>)> {
                let left = &shells[item.left];
                let mut blocks = Vec::with_capacity(9);
                let Some(translation) = item.translation else {
                    // ONSITE: `H_block = −Σ_ax F_A[ax]·D[ax]`, `u = 0`.
                    let right = &shells[item.right];
                    let atom_a = left.atom_index;
                    let (raw, responses) =
                        build_h0_pair_blocks_with_dq(left, right, left.center, true, true)?;
                    let field = atom_fields[atom_a];
                    let dfield = &field_strain[atom_a];
                    for a in 0..3 {
                        for b in 0..3 {
                            let s_q = q_strain[atom_a][a][b];
                            let s_cn = cn_strain[atom_a][a][b];
                            let mut ddip: [Matrix; 3] = std::array::from_fn(|_| {
                                Matrix::zeros(left.ao_count, right.ao_count)
                            });
                            for (block, scalar) in [
                                (&responses.left_dq, s_q),
                                (&responses.left_dcn, s_cn),
                                (&responses.right_dq, s_q),
                                (&responses.right_dcn, s_cn),
                            ] {
                                if let Some(block) = block
                                    && scalar != 0.0
                                {
                                    for ax in 0..3 {
                                        ddip[ax].add_scaled_assign(&block.dipole[ax], scalar)?;
                                    }
                                }
                            }
                            let dfield_ab = [dfield[0][a][b], dfield[1][a][b], dfield[2][a][b]];
                            let mut out = h0_anisotropy_matrix_from_dipole_field(
                                &raw.dipole,
                                negated_field(dfield_ab),
                            )?;
                            let response_part = h0_anisotropy_matrix_from_dipole_field(
                                &ddip,
                                negated_field(field),
                            )?;
                            out.add_assign(&response_part)?;
                            blocks.push(out);
                        }
                    }
                    return Ok((item.left, item.right, blocks));
                };
                // OFFSITE (distinct atoms AND same-atom image pairs).
                let mut right = shells[item.right].clone();
                for axis in 0..3 {
                    right.center[axis] += translation[axis];
                }
                let atom_a = left.atom_index;
                let atom_b = right.atom_index;
                let origin = left.center;
                let u = [
                    right.center[0] - left.center[0],
                    right.center[1] - left.center[1],
                    right.center[2] - left.center[2],
                ];
                let shift = [-u[0], -u[1], -u[2]];
                let (raw, responses) =
                    build_h0_pair_blocks_with_dq(left, &right, origin, true, true)?;
                let centers = h0_raw_multipole_center_derivative_blocks(left, &right, origin)?;
                let shifted = h0_shift_multipole_integrals(
                    &raw.overlap,
                    &raw.dipole,
                    &raw.quadrupole,
                    shift,
                )?;
                let f_a = atom_fields[atom_a];
                let f_b = atom_fields[atom_b];
                let df_a = &field_strain[atom_a];
                let df_b = &field_strain[atom_b];
                for a in 0..3 {
                    for b in 0..3 {
                        let mut d_overlap = Matrix::zeros(left.ao_count, right.ao_count);
                        d_overlap.add_scaled_assign(&centers.right[a].overlap, u[b])?;
                        let mut d_dipole: [Matrix; 3] =
                            std::array::from_fn(|_| Matrix::zeros(left.ao_count, right.ao_count));
                        for ax in 0..3 {
                            d_dipole[ax].add_scaled_assign(&centers.right[a].dipole[ax], u[b])?;
                        }
                        for (block, scalar) in [
                            (&responses.left_dq, q_strain[atom_a][a][b]),
                            (&responses.left_dcn, cn_strain[atom_a][a][b]),
                            (&responses.right_dq, q_strain[atom_b][a][b]),
                            (&responses.right_dcn, cn_strain[atom_b][a][b]),
                        ] {
                            if let Some(block) = block
                                && scalar != 0.0
                            {
                                d_overlap.add_scaled_assign(&block.overlap, scalar)?;
                                for ax in 0..3 {
                                    d_dipole[ax].add_scaled_assign(&block.dipole[ax], scalar)?;
                                }
                            }
                        }
                        // `D̃ = D + S·shift`, so
                        // `∂D̃_ax = ∂D_ax + ∂S·shift_ax + S·δ_{ax,α}·shift_β`.
                        let mut d_shifted: [Matrix; 3] =
                            std::array::from_fn(|_| Matrix::zeros(left.ao_count, right.ao_count));
                        for ax in 0..3 {
                            d_shifted[ax].add_assign(&d_dipole[ax])?;
                            d_shifted[ax].add_scaled_assign(&d_overlap, shift[ax])?;
                            if ax == a {
                                d_shifted[ax].add_scaled_assign(&raw.overlap, shift[b])?;
                            }
                        }
                        let df_a_ab = [df_a[0][a][b], df_a[1][a][b], df_a[2][a][b]];
                        let df_b_ab = [df_b[0][a][b], df_b[1][a][b], df_b[2][a][b]];
                        // `−½ (∂F_A·D + F_A·∂D + ∂F_B·D̃ + F_B·∂D̃)`, the
                        // product rule of `h0_anisotropy_offsite_block`.
                        let mut out = h0_anisotropy_matrix_from_dipole_field(&raw.dipole, df_a_ab)?;
                        out.add_assign(&h0_anisotropy_matrix_from_dipole_field(&d_dipole, f_a)?)?;
                        out.add_assign(&h0_anisotropy_matrix_from_dipole_field(
                            &shifted.dipole,
                            df_b_ab,
                        )?)?;
                        out.add_assign(&h0_anisotropy_matrix_from_dipole_field(&d_shifted, f_b)?)?;
                        scale_matrix_in_place(&mut out, -0.5);
                        blocks.push(out);
                    }
                }
                Ok((item.left, item.right, blocks))
            })
            .collect::<Result<Vec<_>>>()?;
        for (left_index, right_index, blocks) in built {
            let left = &shells[left_index];
            let right = &shells[right_index];
            for (component, block) in blocks.iter().enumerate() {
                add_symmetric_block(&mut tensor[component], left, right, block);
            }
        }
    }
    Ok(tensor)
}

pub(crate) fn h0_cartesian_multipole_block_to_spherical(
    left: &ShellBasis,
    right: &ShellBasis,
    cart: &H0RawMultipoleBlock,
) -> Result<H0RawMultipoleBlock> {
    let overlap = spherical_overlap_from_cartesian(
        &cart.overlap,
        left.angular_momentum,
        right.angular_momentum,
    )?;
    let mut dipole = std::array::from_fn(|_| Matrix::zeros(overlap.nrows(), overlap.ncols()));
    for axis in 0..3 {
        dipole[axis] = spherical_overlap_from_cartesian(
            &cart.dipole[axis],
            left.angular_momentum,
            right.angular_momentum,
        )?;
    }
    let mut quadrupole = std::array::from_fn(|_| Matrix::zeros(overlap.nrows(), overlap.ncols()));
    for component in 0..6 {
        quadrupole[component] = spherical_overlap_from_cartesian(
            &cart.quadrupole[component],
            left.angular_momentum,
            right.angular_momentum,
        )?;
    }
    Ok(H0RawMultipoleBlock {
        overlap,
        dipole,
        quadrupole,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::coordination::gxtb_erf_coordination_numbers;
    use crate::integrals::{GeneratedScfOptions, build_shell_basis, eeqbc2025_basis_charges};
    use crate::molecule::{Atom, Molecule};
    use crate::parameters::ParameterStore;

    fn water_shells() -> Vec<ShellBasis> {
        let parameters = ParameterStore::from_path("data/parameters").expect("parameters");
        // Off-axis water, so no spherical-transform component is a structural zero.
        let molecule = Molecule::new(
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
        .expect("molecule");
        let cn = gxtb_erf_coordination_numbers(&parameters, &molecule)
            .expect("cn")
            .values;
        let charges = eeqbc2025_basis_charges(&parameters, &molecule).expect("charges");
        let options = GeneratedScfOptions::default();
        build_shell_basis(&parameters, &molecule, &cn, &cn, &charges, &options).expect("shells")
    }

    fn assert_block_bits_equal(
        reference: &H0RawMultipoleBlock,
        batched: &H0RawMultipoleBlock,
        what: &str,
    ) {
        let check = |name: &str, r: &Matrix, b: &Matrix| {
            assert_eq!(
                (r.nrows(), r.ncols()),
                (b.nrows(), b.ncols()),
                "{what}: {name} block shape differs"
            );
            for i in 0..r.nrows() {
                for j in 0..r.ncols() {
                    assert_eq!(
                        r[(i, j)].to_bits(),
                        b[(i, j)].to_bits(),
                        "{what}: {name}[{i},{j}] reference {} vs batched {}",
                        r[(i, j)],
                        b[(i, j)]
                    );
                }
            }
        };
        check("overlap", &reference.overlap, &batched.overlap);
        for axis in 0..3 {
            check(
                &format!("dipole[{axis}]"),
                &reference.dipole[axis],
                &batched.dipole[axis],
            );
        }
        for component in 0..6 {
            check(
                &format!("quadrupole[{component}]"),
                &reference.quadrupole[component],
                &batched.quadrupole[component],
            );
        }
    }

    /// The multi-set builder production uses must reproduce the single-set
    /// reference BIT FOR BIT, for every shell pair and every set in the batch.
    ///
    /// This is the block-assembly layer, not the primitive-pair kernel: the
    /// kernel's own batching is gated in `formula::overlap`, and what is gated
    /// here is that both wrappers fold the kernel output into the same Cartesian
    /// block and push it through the same spherical transform. Two sets are
    /// batched (the base contraction and a scaled one) so a set-indexing slip in
    /// the `values` stride cannot pass, and a non-zero origin is used so the
    /// dipole and quadrupole components are origin-shifted rather than centred.
    #[test]
    fn multi_set_blocks_are_bit_identical_to_the_single_set_reference() {
        let shells = water_shells();
        assert!(shells.len() >= 3, "water must give several shells");
        let origin = [0.13, -0.27, 0.41];
        let mut pairs = 0usize;
        for left in &shells {
            for right in &shells {
                let scaled_left: Vec<f64> = left.coefficients.iter().map(|c| 0.5 * c).collect();
                let sets: Vec<(&[f64], &[f64])> = vec![
                    (&left.coefficients[..], &right.coefficients[..]),
                    (&scaled_left[..], &right.coefficients[..]),
                ];
                let batched =
                    h0_raw_multipole_spherical_blocks_multi(left, right, &sets, origin).unwrap();
                assert_eq!(batched.len(), 2);
                for (set, (cl, cr)) in sets.iter().enumerate() {
                    let reference =
                        h0_raw_multipole_spherical_block(left, right, cl, cr, origin).unwrap();
                    assert_block_bits_equal(
                        &reference,
                        &batched[set],
                        &format!(
                            "pair (atom {} l={}, atom {} l={}) set {set}",
                            left.atom_index,
                            left.angular_momentum,
                            right.atom_index,
                            right.angular_momentum
                        ),
                    );
                }
                pairs += 1;
            }
        }
        assert!(pairs > 0, "no shell pairs were compared");
    }

    /// The fused pair pass must reproduce the two separate passes BIT FOR BIT:
    /// `(raw, responses)` against `build_h0_pair_blocks` with responses on and
    /// the centres against `h0_raw_multipole_center_derivative_blocks`, for
    /// every shell pair of off-axis water plus a shifted-right variant (the
    /// periodic image shape). A non-zero origin keeps every power shifted. The
    /// response-set count is asserted so an all-`None` fixture cannot pass
    /// vacuously.
    #[test]
    fn fused_pair_blocks_match_separate_passes_bit_for_bit() {
        let shells = water_shells();
        assert!(shells.len() >= 3, "water must give several shells");
        let nat = 3;
        let mut options = GeneratedScfOptions::default();
        options.initial_charge_derivatives = Some(vec![vec![[0.0; 3]; nat]; nat]);
        let origin = [0.13, -0.27, 0.41];
        let mut pairs = 0usize;
        let mut response_sets = 0usize;
        let mut right_variants: Vec<ShellBasis> = shells.clone();
        for shell in &shells {
            let mut shifted = shell.clone();
            shifted.center = [
                shell.center[0] + 2.0,
                shell.center[1] - 1.0,
                shell.center[2] + 0.5,
            ];
            right_variants.push(shifted);
        }
        for left in &shells {
            for right in right_variants.iter() {
                let ((fused_raw, fused_responses), fused_centers) =
                    h0_pair_blocks_with_centers(left, right, origin, &options)
                        .expect("fused pair blocks");
                let (raw, responses) = build_h0_pair_blocks(left, right, origin, &options, true)
                    .expect("separate pair blocks");
                let centers = h0_raw_multipole_center_derivative_blocks(left, right, origin)
                    .expect("separate centres");
                let what = format!(
                    "pair (atom {} l={}, atom {} l={})",
                    left.atom_index,
                    left.angular_momentum,
                    right.atom_index,
                    right.angular_momentum
                );
                assert_block_bits_equal(&raw, &fused_raw, &format!("{what} raw"));
                for (name, expected, actual) in [
                    ("left_dq", &responses.left_dq, &fused_responses.left_dq),
                    ("left_dcn", &responses.left_dcn, &fused_responses.left_dcn),
                    ("right_dq", &responses.right_dq, &fused_responses.right_dq),
                    (
                        "right_dcn",
                        &responses.right_dcn,
                        &fused_responses.right_dcn,
                    ),
                ] {
                    match (expected, actual) {
                        (Some(expected), Some(actual)) => {
                            assert_block_bits_equal(
                                expected,
                                actual,
                                &format!("{what} response {name}"),
                            );
                            response_sets += 1;
                        }
                        (None, None) => (),
                        _ => panic!("{what}: response {name} presence differs"),
                    }
                }
                for axis in 0..3 {
                    assert_block_bits_equal(
                        &centers.left[axis],
                        &fused_centers.left[axis],
                        &format!("{what} centre left axis {axis}"),
                    );
                    assert_block_bits_equal(
                        &centers.right[axis],
                        &fused_centers.right[axis],
                        &format!("{what} centre right axis {axis}"),
                    );
                }
                pairs += 1;
            }
        }
        assert!(pairs > 0, "no shell pairs were compared");
        assert!(
            response_sets > 0,
            "no response set was active: the fused response path is untested"
        );
    }

    fn separate<T>(f: impl FnOnce() -> T) -> T {
        struct Restore(bool);
        impl Drop for Restore {
            fn drop(&mut self) {
                FORCE_SEPARATE_H0_PASSES.with(|flag| flag.set(self.0));
            }
        }
        let _restore = Restore(FORCE_SEPARATE_H0_PASSES.with(|flag| flag.replace(true)));
        f()
    }

    /// Same-binary production cost of the fused pair pass: `GE_XYZ` molecule,
    /// default streamed E+G, median of three per mode (one warmup), no
    /// profiler. The separate-passes mode uses the same pair-unit scheduling,
    /// isolating the table-sharing change. Energies must agree to the bit.
    #[test]
    #[ignore = "isolated release benchmark; fixed Rayon threads"]
    fn h0_fused_production_cost() {
        use std::hint::black_box;
        use std::time::Instant;
        let path = std::env::var("GE_XYZ")
            .unwrap_or_else(|_| "validation/oracle/parity_cases/caffeine.xyz".into());
        let molecule =
            Molecule::from_xyz_file(&path, crate::molecule::CoordinateUnit::Angstrom).unwrap();
        let calculator =
            crate::GxtbCalculator::new(ParameterStore::from_path("data/parameters").unwrap());
        let mut options = GeneratedScfOptions::default();
        options.include_derivative_buffers = true;
        let median = |run: &mut dyn FnMut() -> f64| {
            run();
            let mut times: Vec<_> = (0..3).map(|_| run()).collect();
            times.sort_by(f64::total_cmp);
            times[1]
        };
        let energy = |separate_passes: bool| {
            let t = Instant::now();
            let (result, _, _) = if separate_passes {
                separate(|| {
                    black_box(
                        crate::streamed_gradient(&calculator, &molecule, options.clone()).unwrap(),
                    )
                })
            } else {
                black_box(
                    crate::streamed_gradient(&calculator, &molecule, options.clone()).unwrap(),
                )
            };
            (t.elapsed().as_secs_f64(), result.energy.total())
        };
        let mut before_energy = 0.0;
        let before = median(&mut || {
            let (t, e) = energy(true);
            before_energy = e;
            t
        });
        let mut after_energy = 0.0;
        let after = median(&mut || {
            let (t, e) = energy(false);
            after_energy = e;
            t
        });
        assert_eq!(
            before_energy.to_bits(),
            after_energy.to_bits(),
            "fused vs separate H0 passes moved the energy"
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
}

#[cfg(test)]
std::thread_local! {
    static FORCE_SEPARATE_H0_PASSES: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}
