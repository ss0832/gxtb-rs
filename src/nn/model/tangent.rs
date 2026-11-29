// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Forward tangents (JVP) of every raw NN output along nuclear directions
//! (design §12, NN-xTB performance, first half): the output Jacobian by forward mode,
//! `O(1)` network passes for any number of directions, instead of one
//! atom-pair Taylor pass per pair ([`NnModel::nuclear_derivatives`]).
//!
//! The values come from one ordinary forward pass with its cache; each
//! direction adds a TANGENT PLANE that rides beside them. Three structural
//! facts keep the planes cheap:
//!
//! * A direction moves an edge only through its displacement `Δ`: the
//!   harmonics by `dY = ∇Y · dΔ` and the radial weights by
//!   `dR = (u · dΔ) ∂R/∂r` (`u = Δ/|Δ|`; the radial MLP reads only the
//!   distance). So per edge the message sweep runs FOUR times — once with
//!   the coefficients `c ∂Y/∂Δ_x` (`x = 0, 1, 2`) and once with `∂R/∂r` —
//!   and every plane combines those four blocks with its own `dΔ`, which is
//!   zero on every edge not incident to a moved atom.
//! * The remaining message term carries the source's lifted-feature tangent
//!   through the value weights; it runs only for the planes where that
//!   tangent is nonzero (none in the first layer, whose input is the
//!   position-independent species embedding).
//! * Every channel map, skip block and readout layer is linear in its input
//!   with the value's own activation derivative, so the planes are extra
//!   rows of the same `faer` products.
//!
//! Wide models only (the fused edge sweeps); the narrow legacy widths keep
//! the atom-pair route.

use rayon::prelude::*;

use super::*;
use crate::nn::layers::{rows_times_weights, rows_times_weights_t, silu_derivative};

/// The raw outputs and their forward tangents.
#[derive(Clone, Debug)]
pub struct OutputTangents {
    /// The raw outputs (`NnModel::predict`, before the bounded map).
    pub values: NnParameterShifts,
    /// Per direction, the tangent of every raw output (same layout).
    pub tangents: Vec<NnParameterShifts>,
}

/// Everything one tangent pass leaves for the Hessian-vector products.
pub(super) struct TangentPass {
    pub(super) values: NnParameterShifts,
    pub(super) cache: ForwardCache,
    pub(super) planes: usize,
    pub(super) slots: Vec<usize>,
    pub(super) geometry: Vec<EdgeGeometry>,
    /// Per layer: the lifted and the mixed (`Â`) tangents,
    /// `[atom][plane][component][k]`.
    pub(super) layers: Vec<(Vec<f64>, Vec<f64>)>,
    /// The last layer's output tangent, `[atom][plane][component][k]`.
    pub(super) d_final: Vec<f64>,
    /// The raw per-atom output tangents, `[atom][plane][readout]`.
    pub(super) d_raw: Vec<f64>,
    /// The global heads' input tangent `[plane][input]` (empty when inactive)
    /// and each global class's `[plane][slot]` output tangents.
    pub(super) d_global_input: Vec<f64>,
    pub(super) global_tangents: Vec<Vec<f64>>,
    /// Per layer, the tangents only the weight route reads (EMPTY unless
    /// the pass was asked for them).
    pub(super) weight_tangents: Vec<LayerWeightTangents>,
}

/// One layer's input, `A` and contraction-output tangents,
/// `[atom][plane][component][k]`: the `dh` of `dg ⊗ h + g ⊗ dh` at
/// `W_up`/skip, `W_A` and `W_m`.
pub(super) struct LayerWeightTangents {
    d_input: Vec<f64>,
    d_a: Vec<f64>,
    d_messages: Vec<f64>,
}

/// One edge's geometry derivatives.
pub(super) struct EdgeGeometry {
    /// `Δ / |Δ|`.
    unit: [f64; 3],
    /// `∂Y_c / ∂Δ` per harmonic component.
    harmonic_gradient: Vec<[f64; 3]>,
    /// `dφ_b / dr` per Bessel function.
    radial_derivative: Vec<f64>,
}

impl NnModel {
    /// Whether [`Self::output_tangents`] and
    /// [`Self::contracted_hessian_products`] serve this model: the wide
    /// (fused-edge) widths with independent final heads.
    pub fn contracted_hessian_supported(&self) -> bool {
        self.fused_edges() && self.architecture.readout_mode == ReadoutMode::FinalIndependent
    }

    /// The raw outputs and their tangents along every direction (each a
    /// `[atom][3]` displacement pattern in bohr): the directional derivative
    /// of every output, `J · v`.
    ///
    /// # Errors
    /// The narrow (legacy) widths and the legacy layer-sum readout (typed
    /// refusals: their atom-pair route stays), a direction of the wrong
    /// length, or anything the forward pass refuses.
    pub fn output_tangents(
        &self,
        molecule: &Molecule,
        directions: &[Vec<[f64; 3]>],
    ) -> Result<OutputTangents> {
        let pass = self.tangent_pass(molecule, directions, false)?;
        let tangents = self.assemble_tangents(molecule, &pass)?;
        Ok(OutputTangents {
            values: pass.values,
            tangents,
        })
    }

    /// The forward pass with its cache and every tangent plane (and, when
    /// `keep_weight_tangents`, the weight route's extra layer tangents).
    pub(super) fn tangent_pass(
        &self,
        molecule: &Molecule,
        directions: &[Vec<[f64; 3]>],
        keep_weight_tangents: bool,
    ) -> Result<TangentPass> {
        let refuse = |why: &str| -> Result<TangentPass> {
            Err(GxtbError::NotImplemented {
                feature: format!("NN output tangents {why}"),
                stage: "NN Hessian (design §12, NN-xTB performance)".to_string(),
            })
        };
        if !self.fused_edges() {
            return refuse(
                "for the narrow (legacy) channel widths (the atom-pair route covers them)",
            );
        }
        if self.architecture.readout_mode != ReadoutMode::FinalIndependent {
            return refuse("for the legacy layer-sum readout");
        }
        let atoms = molecule.len();
        if directions.iter().any(|direction| direction.len() != atoms) {
            return Err(GxtbError::InvalidInput(format!(
                "NN output tangents: every direction needs {atoms} atom displacements"
            )));
        }
        let planes = directions.len();
        let (values, cache) = self.forward(molecule, true)?;
        let k = self.architecture.channels;
        let components = self.architecture.components();
        let basis = BesselBasis::new(self.architecture.radial_basis, self.architecture.cutoff);
        let slots: Vec<usize> = molecule
            .atoms()
            .iter()
            .map(|atom| self.slot_of(atom.atomic_number))
            .collect();
        let edges = &cache.edges;
        let target_ranges = edge_ranges_by_target(edges, atoms)?;
        let geometry: Vec<EdgeGeometry> = edges
            .par_iter()
            .map(|edge| {
                let delta = edge.displacement(molecule);
                let distance =
                    (delta[0] * delta[0] + delta[1] * delta[1] + delta[2] * delta[2]).sqrt();
                let mut harmonic_values = vec![0.0; components];
                let mut harmonic_gradient = vec![[0.0f64; 3]; components];
                basis.message_harmonics_with_gradient(
                    delta,
                    distance,
                    self.architecture.lmax,
                    &mut harmonic_values,
                    &mut harmonic_gradient,
                );
                let mut radial_values = vec![0.0; basis.n_basis];
                let mut radial_derivative = vec![0.0; basis.n_basis];
                basis.evaluate_with_derivative(
                    distance,
                    &mut radial_values,
                    &mut radial_derivative,
                );
                EdgeGeometry {
                    unit: [
                        delta[0] / distance,
                        delta[1] / distance,
                        delta[2] / distance,
                    ],
                    harmonic_gradient,
                    radial_derivative,
                }
            })
            .collect();
        // Per edge and plane: `dΔ = v_source − v_target` (a translation `T`
        // on the edge is constant).
        let displacement = |edge: &Edge, plane: usize| -> [f64; 3] {
            let (s, t) = (
                directions[plane][edge.source],
                directions[plane][edge.target],
            );
            [s[0] - t[0], s[1] - t[1], s[2] - t[2]]
        };
        let slots_planes: Vec<usize> = slots
            .iter()
            .flat_map(|&slot| std::iter::repeat_n(slot, planes))
            .collect();
        let width = self.readout_width();
        // Tangent arrays are `[atom][plane][component][k]`: `atoms · planes`
        // rows of the value layout, so every channel map takes them as is.
        let mut d_features = vec![0.0f64; atoms * planes * k];
        let mut d_raw = vec![0.0f64; atoms * planes * width];
        let mut kept_layers = Vec::with_capacity(self.interactions.len());
        let mut weight_tangents = Vec::new();
        for (t, layer) in self.interactions.iter().enumerate() {
            let layer_cache = &cache.layers[t];
            let ic = component_count(layer.input_lmax);
            let oc = component_count(layer.output_lmax);
            let d_lifted = mix_channels(
                &layer.up,
                &self.parameters,
                &d_features,
                atoms * planes,
                ic,
                k,
            );
            // Which (atom, plane) lifted tangents are nonzero.
            let moving: Vec<bool> = d_lifted
                .par_chunks(ic * k)
                .map(|block| block.iter().any(|&v| v != 0.0))
                .collect();
            let d_a = self.message_tangents(MessageTangents {
                layer,
                layer_cache,
                edges,
                target_ranges: &target_ranges,
                geometry: &geometry,
                displacement: &displacement,
                d_lifted: &d_lifted,
                moving: &moving,
                planes,
            })?;
            let d_mixed = mix_channels(
                &layer.a_linear,
                &self.parameters,
                &d_a,
                atoms * planes,
                components,
                k,
            );
            let mut d_messages = vec![0.0f64; atoms * planes * oc * k];
            d_messages
                .par_chunks_mut(planes * oc * k)
                .zip(layer_cache.mixed.par_chunks(components * k))
                .zip(d_mixed.par_chunks(planes * components * k))
                .zip(slots.par_iter())
                .for_each(|(((out, mixed), d_mixed), &slot)| {
                    self.contract_tangent(layer, slot, mixed, d_mixed, planes, out);
                });
            let mut d_next = mix_channels(
                &layer.m_linear,
                &self.parameters,
                &d_messages,
                atoms * planes,
                oc,
                k,
            );
            if let Some((offset, degrees)) = layer.skip {
                let block = SkipBlock {
                    parameters: &self.parameters,
                    offset,
                    degrees,
                    slots: &slots_planes,
                    input_components: ic,
                    output_components: oc,
                    k,
                };
                skip_forward(block, &d_features, &mut d_next);
            }
            if let Readout::Heads(heads) = &layer.readout {
                let d_scalars: Vec<f64> = d_next
                    .chunks_exact(oc * k)
                    .flat_map(|row| row[..k].iter().copied())
                    .collect();
                let per_head: Vec<Vec<f64>> = heads
                    .par_iter()
                    .take(width)
                    .zip(layer_cache.head_caches.par_iter())
                    .map(|(head, head_cache)| {
                        mlp_rows_tangent(head, &self.parameters, head_cache, &d_scalars, planes)
                    })
                    .collect();
                for (h, tangent) in per_head.iter().enumerate() {
                    for (row, &value) in tangent.iter().enumerate() {
                        d_raw[row * width + h] = value;
                    }
                }
            }
            if keep_weight_tangents {
                weight_tangents.push(LayerWeightTangents {
                    d_input: d_features.clone(),
                    d_a,
                    d_messages,
                });
            }
            kept_layers.push((d_lifted, d_mixed));
            d_features = d_next;
        }

        // The global heads read `(Q, M, Σ_i z_i)`: only the pooled scalars move.
        let mut global_tangents: Vec<Vec<f64>> = vec![Vec::new(); self.global_outputs.len()];
        let mut d_global_input = Vec::new();
        if self.global_heads_active(molecule) {
            let input_width = GLOBAL_CONTEXT + k;
            let mut d_input = vec![0.0f64; planes * input_width];
            for atom in 0..atoms {
                for plane in 0..planes {
                    let row = &d_features[(atom * planes + plane) * k..][..k];
                    for (slot, value) in d_input[plane * input_width + GLOBAL_CONTEXT..][..k]
                        .iter_mut()
                        .zip(row)
                    {
                        *slot += value;
                    }
                }
            }
            let mut head = 0;
            for (index, (_, slots)) in self.global_outputs.iter().enumerate() {
                let mut per_plane = vec![0.0f64; planes * slots];
                for slot in 0..*slots {
                    let tangent = mlp_single_tangent(
                        &self.global_heads[head],
                        &self.parameters,
                        &cache.global[head],
                        &d_input,
                        planes,
                    );
                    for (plane, value) in tangent.iter().enumerate() {
                        per_plane[plane * slots + slot] = *value;
                    }
                    head += 1;
                }
                global_tangents[index] = per_plane;
            }
            d_global_input = d_input;
        }
        Ok(TangentPass {
            values,
            cache,
            planes,
            slots,
            geometry,
            layers: kept_layers,
            d_final: d_features,
            d_raw,
            d_global_input,
            global_tangents,
            weight_tangents,
        })
    }

    /// Per plane, the raw output tangents in the output layout.
    fn assemble_tangents(
        &self,
        molecule: &Molecule,
        pass: &TangentPass,
    ) -> Result<Vec<NnParameterShifts>> {
        let atoms = molecule.len();
        let planes = pass.planes;
        let width = self.readout_width();
        let (d_raw, global_tangents) = (&pass.d_raw, &pass.global_tangents);
        let uncovered = self.uncovered_atoms(molecule);
        let mut tangents = Vec::with_capacity(planes);
        for plane in 0..planes {
            let mut shifts = NnParameterShifts::zeros(atoms, SHELLS_PER_ATOM);
            let mut per_class: Vec<Vec<f64>> = self
                .outputs
                .iter()
                .map(|(_, layout, _)| vec![0.0; layout.width(atoms, SHELLS_PER_ATOM)])
                .collect();
            for atom in 0..atoms {
                let mut cursor = 0usize;
                for (index, (_, _, class_width)) in self.outputs.iter().enumerate() {
                    for offset in 0..*class_width {
                        per_class[index][atom * class_width + offset] =
                            d_raw[(atom * planes + plane) * width + cursor + offset];
                    }
                    cursor += class_width;
                }
            }
            for ((id, _, _), class) in self.outputs.iter().zip(per_class) {
                shifts.set(id, class)?;
            }
            for ((id, slots), per_plane) in self.global_outputs.iter().zip(global_tangents) {
                if !per_plane.is_empty() {
                    shifts.set(id, per_plane[plane * slots..(plane + 1) * slots].to_vec())?;
                }
            }
            if !uncovered.is_empty() {
                shifts.zero_atoms(&uncovered);
            }
            tangents.push(shifts);
        }
        Ok(tangents)
    }

    /// `dA` (`[atom][plane][component][k]`) of one layer's messages.
    fn message_tangents(&self, inputs: MessageTangents<'_>) -> Result<Vec<f64>> {
        let MessageTangents {
            layer,
            layer_cache,
            edges,
            target_ranges,
            geometry,
            displacement,
            d_lifted,
            moving,
            planes,
        } = inputs;
        let k = self.architecture.channels;
        let components = self.architecture.components();
        let atoms = target_ranges.len();
        let ic = component_count(layer.input_lmax);
        let lifted_width = ic * k;
        let paths_k = layer.radial.out_features();
        let last = &layer.radial.layers[layer.radial.layers.len() - 1];
        let hidden_width = last.in_features;
        let hidden = layer_cache
            .radial_cache
            .inputs
            .last()
            .filter(|block| block.len() == edges.len() * hidden_width)
            .ok_or_else(|| {
                GxtbError::InvalidInput(
                    "NN output tangents: the forward cache holds no radial activations".to_string(),
                )
            })?;
        // ∂h/∂r of the radial MLP's last hidden layer, every edge.
        let phi_prime: Vec<f64> = geometry
            .iter()
            .flat_map(|g| g.radial_derivative.iter().copied())
            .collect();
        let hidden_prime = radial_hidden_derivative(
            &layer.radial,
            &self.parameters,
            &layer_cache.radial_cache,
            phi_prime,
        );
        let (entries, keys) = self.sorted_entries(layer, |entry| entry.3);
        let block_width = planes * components * k;
        let mut d_a = vec![0.0f64; atoms * block_width];
        let groups = atom_groups(target_ranges.iter().map(|range| range.len()), EDGE_GROUP);
        let blocks = split_atom_rows(&mut d_a, &groups, block_width);
        blocks
            .into_par_iter()
            .zip(groups.par_iter())
            .for_each(|(block, group)| {
                let rows = target_ranges[group.start].start..target_ranges[group.end - 1].end;
                let n = rows.len();
                if n == 0 {
                    return;
                }
                let area = components * k;
                with_scratch(2 * n * paths_k + 4 * area, |scratch| {
                    let (weights, rest) = scratch.split_at_mut(n * paths_k);
                    let (weights_prime, sweeps) = rest.split_at_mut(n * paths_k);
                    last.forward_rows_seq(
                        &self.parameters,
                        &hidden[rows.start * hidden_width..rows.end * hidden_width],
                        weights,
                    );
                    last.linear_rows_seq(
                        &self.parameters,
                        &hidden_prime[rows.start * hidden_width..rows.end * hidden_width],
                        weights_prime,
                    );
                    let mut value_coefficients = vec![0.0f64; entries.len()];
                    let mut gradient_coefficients = vec![vec![0.0f64; entries.len()]; 3];
                    for (offset, atom) in group.clone().enumerate() {
                        let target = &mut block[offset * block_width..(offset + 1) * block_width];
                        for edge_index in target_ranges[atom].clone() {
                            let edge = &edges[edge_index];
                            let g = &geometry[edge_index];
                            let row = edge_index - rows.start;
                            let w = &weights[row * paths_k..(row + 1) * paths_k];
                            let w_prime = &weights_prime[row * paths_k..(row + 1) * paths_k];
                            let lifted = &layer_cache.lifted
                                [edge.source * lifted_width..(edge.source + 1) * lifted_width];
                            for (i, entry) in entries.iter().enumerate() {
                                value_coefficients[i] = entry.4 * edge.harmonics[entry.2];
                                for (axis, column) in gradient_coefficients.iter_mut().enumerate() {
                                    column[i] = entry.4 * g.harmonic_gradient[entry.2][axis];
                                }
                            }
                            // The four geometric blocks, if any plane moves Δ.
                            let moved: Vec<(usize, [f64; 3])> = (0..planes)
                                .map(|plane| (plane, displacement(edge, plane)))
                                .filter(|(_, d)| d.iter().any(|&x| x != 0.0))
                                .collect();
                            if !moved.is_empty() {
                                sweeps.fill(0.0);
                                for (axis, column) in gradient_coefficients.iter().enumerate() {
                                    crate::nn::simd::edge_message(
                                        &keys,
                                        column,
                                        w,
                                        lifted,
                                        k,
                                        &mut sweeps[axis * area..(axis + 1) * area],
                                    );
                                }
                                crate::nn::simd::edge_message(
                                    &keys,
                                    &value_coefficients,
                                    w_prime,
                                    lifted,
                                    k,
                                    &mut sweeps[3 * area..4 * area],
                                );
                                for &(plane, d) in &moved {
                                    let radial =
                                        g.unit[0] * d[0] + g.unit[1] * d[1] + g.unit[2] * d[2];
                                    let factors = [d[0], d[1], d[2], radial];
                                    let out = &mut target[plane * area..(plane + 1) * area];
                                    for (factor, sweep) in
                                        factors.iter().zip(sweeps.chunks_exact(area))
                                    {
                                        if *factor != 0.0 {
                                            for (slot, &value) in out.iter_mut().zip(sweep) {
                                                *slot += factor * value;
                                            }
                                        }
                                    }
                                }
                            }
                            // The source's lifted tangent through the value weights.
                            for plane in 0..planes {
                                let source_row = edge.source * planes + plane;
                                if !moving[source_row] {
                                    continue;
                                }
                                crate::nn::simd::edge_message(
                                    &keys,
                                    &value_coefficients,
                                    w,
                                    &d_lifted[source_row * lifted_width
                                        ..(source_row + 1) * lifted_width],
                                    k,
                                    &mut target[plane * area..(plane + 1) * area],
                                );
                            }
                        }
                    }
                });
            });
        Ok(d_a)
    }

    /// The tangent of one atom's symmetric contraction for every plane:
    /// `dm = Σ U W dτ` with `d(prefix · last) = d prefix · last + prefix ·
    /// d last` over the plan (`mixed` `[component][k]`, `d_mixed` and `out`
    /// `[plane][component][k]`).
    fn contract_tangent(
        &self,
        layer: &InteractionLayer,
        slot: usize,
        mixed: &[f64],
        d_mixed: &[f64],
        planes: usize,
        out: &mut [f64],
    ) {
        let k = self.architecture.channels;
        let components = self.architecture.components();
        let oc = component_count(layer.output_lmax);
        let basis_total = layer.product.basis_count();
        let row = layer.product_offset + slot * basis_total * k;
        let plan = &layer.plan;
        let n = plan.monomials.len();
        let block = PRODUCT_BLOCK.min(k);
        with_scratch(2 * n * block, |scratch| {
            let (values, tangents) = scratch.split_at_mut(n * block);
            for start in (0..k).step_by(block) {
                let width = block.min(k - start);
                let values = &mut values[..n * width];
                let tangents = &mut tangents[..n * width];
                plan_values(plan, mixed, k, start, width, values);
                for plane in 0..planes {
                    let d_plane = &d_mixed[plane * components * k..(plane + 1) * components * k];
                    for (index, monomial) in plan.monomials.iter().enumerate() {
                        let (done, rest) = tangents.split_at_mut(index * width);
                        let target = &mut rest[..width];
                        let d_last = &d_plane[monomial.last * k + start..][..width];
                        match monomial.prefix {
                            None => target.copy_from_slice(d_last),
                            Some(prefix) => {
                                let last = &mixed[monomial.last * k + start..][..width];
                                let d_prefix = &done[prefix * width..(prefix + 1) * width];
                                let prefix_value = &values[prefix * width..(prefix + 1) * width];
                                for (((slot, &dp), &l), (&p, &dl)) in target
                                    .iter_mut()
                                    .zip(d_prefix)
                                    .zip(last)
                                    .zip(prefix_value.iter().zip(d_last))
                                {
                                    *slot = dp * l + p * dl;
                                }
                            }
                        }
                    }
                    let out_plane = &mut out[plane * oc * k..(plane + 1) * oc * k];
                    for ((contraction, &base), planned) in layer
                        .product
                        .contractions
                        .iter()
                        .zip(&layer.product_bases)
                        .zip(&plan.entry_monomials)
                    {
                        let degree = degree_offset(contraction.degree);
                        for (entry, &index) in contraction.entries.iter().zip(planned) {
                            crate::nn::simd::scaled_triple_axpy(
                                entry.value,
                                &self.parameters[row + (base + entry.eta) * k + start..][..width],
                                &tangents[index * width..(index + 1) * width],
                                &mut out_plane[(degree + entry.m) * k + start..][..width],
                            );
                        }
                    }
                }
            }
        });
    }
}

/// What [`NnModel::message_tangents`] reads.
struct MessageTangents<'a> {
    layer: &'a InteractionLayer,
    layer_cache: &'a LayerCache,
    edges: &'a [Edge],
    target_ranges: &'a [std::ops::Range<usize>],
    geometry: &'a [EdgeGeometry],
    displacement: &'a (dyn Fn(&Edge, usize) -> [f64; 3] + Sync),
    d_lifted: &'a [f64],
    moving: &'a [bool],
    planes: usize,
}

/// `∂h/∂r` of a radial MLP's last hidden layer for every edge, from the
/// Bessel derivatives `phi_prime` (`[edge][basis]`) through the hidden
/// layers with the cached pre-activations.
fn radial_hidden_derivative(
    map: &Mlp,
    parameters: &[f64],
    cache: &MlpRowsCache,
    phi_prime: Vec<f64>,
) -> Vec<f64> {
    let mut x = phi_prime;
    for (index, layer) in map.layers[..map.layers.len() - 1].iter().enumerate() {
        let rows = x.len() / layer.in_features;
        let mut p = vec![0.0f64; rows * layer.out_features];
        rows_times_weights_t(
            layer.weights(parameters),
            layer.out_features,
            layer.in_features,
            &x,
            &mut p,
            false,
        );
        for (value, &pre) in p.iter_mut().zip(&cache.pre[index]) {
            *value *= silu_derivative(pre);
        }
        x = p;
    }
    x
}

/// Tangents of a row-stacked MLP (one output) for `planes` tangent rows per
/// cached value row: `d_input` is `[row][plane][in]`, the result `[row][plane]`.
fn mlp_rows_tangent(
    map: &Mlp,
    parameters: &[f64],
    cache: &MlpRowsCache,
    d_input: &[f64],
    planes: usize,
) -> Vec<f64> {
    let mut x = d_input.to_vec();
    for (index, layer) in map.layers.iter().enumerate() {
        let rows = x.len() / layer.in_features;
        let mut p = vec![0.0f64; rows * layer.out_features];
        rows_times_weights_t(
            layer.weights(parameters),
            layer.out_features,
            layer.in_features,
            &x,
            &mut p,
            false,
        );
        if index + 1 < map.layers.len() {
            let width = layer.out_features;
            for (row, block) in p.chunks_exact_mut(width).enumerate() {
                let pre = &cache.pre[index][(row / planes) * width..(row / planes + 1) * width];
                for (value, &pre) in block.iter_mut().zip(pre) {
                    *value *= silu_derivative(pre);
                }
            }
        }
        x = p;
    }
    x
}

/// Tangents of a single-row MLP (one output) whose per-layer inputs were
/// cached ([`Mlp::forward_maybe_cached`]): `d_input` is `[plane][in]`.
fn mlp_single_tangent(
    map: &Mlp,
    parameters: &[f64],
    inputs: &[Vec<f64>],
    d_input: &[f64],
    planes: usize,
) -> Vec<f64> {
    let mut x = d_input.to_vec();
    for (index, layer) in map.layers.iter().enumerate() {
        let mut p = vec![0.0f64; planes * layer.out_features];
        for (d_in, d_out) in x
            .chunks_exact(layer.in_features)
            .zip(p.chunks_exact_mut(layer.out_features))
        {
            let weights = layer.weights(parameters);
            for (row, slot) in d_out.iter_mut().enumerate() {
                *slot = weights[row * layer.in_features..(row + 1) * layer.in_features]
                    .iter()
                    .zip(d_in)
                    .map(|(w, v)| w * v)
                    .sum();
            }
        }
        if index + 1 < map.layers.len() {
            let mut pre = vec![0.0f64; layer.out_features];
            layer.forward(parameters, &inputs[index], &mut pre);
            for block in p.chunks_exact_mut(layer.out_features) {
                for (value, &pre) in block.iter_mut().zip(&pre) {
                    *value *= silu_derivative(pre);
                }
            }
        }
        x = p;
    }
    x
}

/// `(∇²_R Σ_s μ_s x_s(R)) · v` for every direction `v` — the slope-contracted
/// Hessian of the raw outputs, one column per direction — with the output
/// tangents of the same pass (design §12, NN-xTB performance).
#[derive(Clone, Debug)]
pub struct ContractedHessian {
    /// The raw outputs and their tangents (`J · v`).
    pub tangents: OutputTangents,
    /// Per direction, the Hessian-vector product `[atom][3]`.
    pub products: Vec<Vec<[f64; 3]>>,
}

/// Source atoms per task of the dual edge sweep (at least this many edges):
/// smaller than [`EDGE_GROUP`] because a task keeps its edges' geometric
/// sweep blocks (seven rows per edge) for all planes.
const EDGE_GROUP_DUAL: usize = 16;

/// Planes per radial-cotangent product of the dual edge sweep.
const PLANE_CHUNK: usize = 8;

/// One edge's second-order geometry.
struct EdgeSecond {
    distance: f64,
    /// `∂²Y_c / ∂Δ∂Δ` per harmonic component.
    harmonic_hessian: Vec<[[f64; 3]; 3]>,
    /// `d²φ_b / dr²` per Bessel function.
    radial_second: Vec<f64>,
}

/// The radial MLP's `∂/∂r` chain of every edge: per hidden layer the
/// pre-activation derivative `∂p_l/∂r`, and the last hidden layer's `∂h/∂r`.
struct RadialChain {
    pre_prime: Vec<Vec<f64>>,
    hidden_prime: Vec<f64>,
}

/// What [`NnModel::edge_dual_reverse`] reads.
struct EdgeDual<'a> {
    molecule: &'a Molecule,
    layer: &'a InteractionLayer,
    layer_cache: &'a LayerCache,
    pass: &'a TangentPass,
    directions: &'a [Vec<[f64; 3]>],
    d_lifted: &'a [f64],
    g_a: &'a [f64],
    dg_a: &'a [f64],
}

impl NnModel {
    /// The Hessian-vector products `(∇²_R Σ_s μ_s x_s) v` of the raw outputs
    /// contracted with `weights` (`μ`, raw layout; a class it omits weighs
    /// zero), for every direction, by forward-over-reverse: the tangent pass,
    /// then the reverse sweep of `Σ μ x` with every cotangent carrying its
    /// tangent planes.
    ///
    /// # Errors
    /// As [`Self::output_tangents`].
    pub fn contracted_hessian_products(
        &self,
        molecule: &Molecule,
        weights: &NnParameterShifts,
        directions: &[Vec<[f64; 3]>],
    ) -> Result<ContractedHessian> {
        self.dual_reverse(molecule, weights, directions, None)
    }

    /// `∇_θ Σ_s a_s (J r)_s`, the weight gradient of the raw outputs' tangent
    /// along `direction` contracted with `weights` (`a`, raw layout), ADDED
    /// to `grad_parameters`; returns the outputs and their tangent `J r`.
    ///
    /// The same forward-over-reverse sweep as
    /// [`Self::contracted_hessian_products`]: by symmetry of the mixed
    /// partials `∇_θ(aᵀ J r) = d/dε ∇_θ(aᵀ x)(R + ε r)`, so every weight
    /// cotangent of the reverse sweep of `aᵀx` is differentiated along the
    /// plane — `Σ (dg ⊗ h + g ⊗ dh)` per map, `dg` the cotangent's tangent
    /// and `dh` the input's — the deployed-force training term (design §11).
    ///
    /// # Errors
    /// As [`Self::output_tangents`]; a gradient buffer of the wrong length.
    pub fn tangent_weight_gradient(
        &self,
        molecule: &Molecule,
        weights: &NnParameterShifts,
        direction: &[[f64; 3]],
        grad_parameters: &mut [f64],
    ) -> Result<OutputTangents> {
        if grad_parameters.len() != self.parameters.len() {
            return Err(GxtbError::DimensionMismatch {
                context: "NN tangent weight gradient".to_string(),
                expected: self.parameters.len().to_string(),
                actual: grad_parameters.len().to_string(),
            });
        }
        let directions = [direction.to_vec()];
        let result = self.dual_reverse(molecule, weights, &directions, Some(grad_parameters))?;
        Ok(result.tangents)
    }

    /// The dual sweep of [`Self::contracted_hessian_products`], with the
    /// weight-cotangent tangents summed over the planes into `grad` when given.
    fn dual_reverse(
        &self,
        molecule: &Molecule,
        weights: &NnParameterShifts,
        directions: &[Vec<[f64; 3]>],
        mut grad: Option<&mut [f64]>,
    ) -> Result<ContractedHessian> {
        let pass = self.tangent_pass(molecule, directions, grad.is_some())?;
        let with_weights = grad.is_some();
        let atoms = molecule.len();
        let planes = pass.planes;
        let k = self.architecture.channels;
        let components = self.architecture.components();
        let width = self.readout_width();
        let cache = &pass.cache;
        let mut grad_raw = vec![0.0f64; atoms * width];
        for atom in 0..atoms {
            let mut cursor = 0usize;
            for (id, _, class_width) in &self.outputs {
                if let Some(values) = weights.raw(id) {
                    for offset in 0..*class_width {
                        grad_raw[atom * width + cursor + offset] =
                            values[atom * class_width + offset];
                    }
                }
                cursor += class_width;
            }
        }
        for atom in self.uncovered_atoms(molecule) {
            grad_raw[atom * width..(atom + 1) * width].fill(0.0);
        }
        let last = self.interactions.len() - 1;
        let oc_last = component_count(self.interactions[last].output_lmax);
        let mut g_output = vec![0.0f64; atoms * oc_last * k];
        let mut dg_output = vec![0.0f64; atoms * planes * oc_last * k];
        if let Readout::Heads(heads) = &self.interactions[last].readout {
            let d_scalars: Vec<f64> = pass
                .d_final
                .chunks_exact(oc_last * k)
                .flat_map(|row| row[..k].iter().copied())
                .collect();
            let per_head: Vec<MlpDual> = heads
                .par_iter()
                .enumerate()
                .take(width)
                .zip(cache.layers[last].head_caches.par_iter())
                .map(|((h, head), head_cache)| {
                    let upstream: Vec<f64> =
                        (0..atoms).map(|atom| grad_raw[atom * width + h]).collect();
                    let inputs = with_weights.then_some(head_cache.inputs.as_slice());
                    mlp_dual_reverse(
                        head,
                        &self.parameters,
                        &head_cache.pre,
                        &upstream,
                        &d_scalars,
                        planes,
                        inputs,
                    )
                })
                .collect();
            if let Some(grad) = grad.as_deref_mut() {
                for (head, dual) in heads.iter().zip(&per_head) {
                    add_into(
                        &mut grad[head.layers[0].offset..][..dual.weights.len()],
                        &dual.weights,
                    );
                }
            }
            for MlpDual {
                g: g_in, dg: dg_in, ..
            } in &per_head
            {
                for atom in 0..atoms {
                    add_into(
                        &mut g_output[atom * oc_last * k..][..k],
                        &g_in[atom * k..(atom + 1) * k],
                    );
                    for plane in 0..planes {
                        let row = atom * planes + plane;
                        add_into(
                            &mut dg_output[row * oc_last * k..][..k],
                            &dg_in[row * k..(row + 1) * k],
                        );
                    }
                }
            }
        }
        if !pass.d_global_input.is_empty() {
            let input_width = GLOBAL_CONTEXT + k;
            let mut g_total = vec![0.0f64; input_width];
            let mut dg_total = vec![0.0f64; planes * input_width];
            let mut head = 0;
            for (id, slots) in &self.global_outputs {
                let values = weights.raw(id);
                for slot in 0..*slots {
                    let upstream = values.and_then(|v| v.get(slot)).copied().unwrap_or(0.0);
                    let map = &self.global_heads[head];
                    let pre = single_row_pre(map, &self.parameters, &cache.global[head]);
                    let inputs = with_weights.then_some(cache.global[head].as_slice());
                    let dual = mlp_dual_reverse(
                        map,
                        &self.parameters,
                        &pre,
                        &[upstream],
                        &pass.d_global_input,
                        planes,
                        inputs,
                    );
                    if let Some(grad) = grad.as_deref_mut() {
                        add_into(
                            &mut grad[map.layers[0].offset..][..dual.weights.len()],
                            &dual.weights,
                        );
                    }
                    add_into(&mut g_total, &dual.g);
                    add_into(&mut dg_total, &dual.dg);
                    head += 1;
                }
            }
            for atom in 0..atoms {
                add_into(
                    &mut g_output[atom * oc_last * k..][..k],
                    &g_total[GLOBAL_CONTEXT..],
                );
                for plane in 0..planes {
                    let row = atom * planes + plane;
                    add_into(
                        &mut dg_output[row * oc_last * k..][..k],
                        &dg_total[plane * input_width + GLOBAL_CONTEXT..(plane + 1) * input_width],
                    );
                }
            }
        }
        let slots_planes: Vec<usize> = pass
            .slots
            .iter()
            .flat_map(|&slot| std::iter::repeat_n(slot, planes))
            .collect();
        let mut products = vec![vec![[0.0f64; 3]; atoms]; planes];
        for (t, layer) in self.interactions.iter().enumerate().rev() {
            let layer_cache = &cache.layers[t];
            let (d_lifted, d_mixed) = &pass.layers[t];
            let ic = component_count(layer.input_lmax);
            let oc = component_count(layer.output_lmax);
            let value_shape = |components| BlockShape {
                atoms,
                components,
                k,
            };
            let plane_shape = |components| BlockShape {
                atoms: atoms * planes,
                components,
                k,
            };
            let mut g_messages = vec![0.0f64; atoms * oc * k];
            mix_channels_backward::<false>(
                &layer.m_linear,
                &self.parameters,
                value_shape(oc),
                &[],
                &g_output,
                &mut [],
                &mut g_messages,
            );
            let mut dg_messages = vec![0.0f64; atoms * planes * oc * k];
            mix_channels_backward::<false>(
                &layer.m_linear,
                &self.parameters,
                plane_shape(oc),
                &[],
                &dg_output,
                &mut [],
                &mut dg_messages,
            );
            let stack = PlaneStack { atoms, planes };
            if let Some(grad) = grad.as_deref_mut() {
                let wt = &pass.weight_tangents[t];
                let (inputs, upstream) = stack.pair(
                    (&layer_cache.messages, &wt.d_messages, oc * k),
                    (&g_output, &dg_output, oc * k),
                );
                let mut scratch = vec![0.0f64; inputs.len()];
                mix_channels_backward::<true>(
                    &layer.m_linear,
                    &self.parameters,
                    BlockShape {
                        atoms: 2 * atoms * planes,
                        components: oc,
                        k,
                    },
                    &inputs,
                    &upstream,
                    grad,
                    &mut scratch,
                );
                if let Some((offset, degrees)) = layer.skip {
                    let (inputs, upstream) = stack.pair(
                        (&layer_cache.input, &wt.d_input, ic * k),
                        (&g_output, &dg_output, oc * k),
                    );
                    let slots: Vec<usize> =
                        slots_planes.iter().chain(&slots_planes).copied().collect();
                    let block = SkipBlock {
                        parameters: &self.parameters,
                        offset,
                        degrees,
                        slots: &slots,
                        input_components: ic,
                        output_components: oc,
                        k,
                    };
                    let mut scratch = vec![0.0f64; inputs.len()];
                    skip_backward::<true>(block, &inputs, &upstream, grad, &mut scratch);
                }
            }
            let mut g_input = vec![0.0f64; atoms * ic * k];
            let mut dg_input = vec![0.0f64; atoms * planes * ic * k];
            if let Some((offset, degrees)) = layer.skip {
                let value_block = SkipBlock {
                    parameters: &self.parameters,
                    offset,
                    degrees,
                    slots: &pass.slots,
                    input_components: ic,
                    output_components: oc,
                    k,
                };
                skip_backward::<false>(value_block, &[], &g_output, &mut [], &mut g_input);
                let plane_block = SkipBlock {
                    parameters: &self.parameters,
                    offset,
                    degrees,
                    slots: &slots_planes,
                    input_components: ic,
                    output_components: oc,
                    k,
                };
                skip_backward::<false>(plane_block, &[], &dg_output, &mut [], &mut dg_input);
            }
            let mut g_mixed = vec![0.0f64; atoms * components * k];
            let mut dg_mixed = vec![0.0f64; atoms * planes * components * k];
            let weight_block = layer.product.basis_count() * k;
            let local_weights: Vec<Vec<f64>> = g_mixed
                .par_chunks_mut(components * k)
                .zip(dg_mixed.par_chunks_mut(planes * components * k))
                .enumerate()
                .map(|(atom, (g_atom, dg_atom))| {
                    let mut local = if with_weights {
                        vec![0.0; weight_block]
                    } else {
                        Vec::new()
                    };
                    self.contract_dual_reverse(
                        layer,
                        pass.slots[atom],
                        ProductDual {
                            mixed: &layer_cache.mixed
                                [atom * components * k..(atom + 1) * components * k],
                            d_mixed: &d_mixed[atom * planes * components * k
                                ..(atom + 1) * planes * components * k],
                            g_messages: &g_messages[atom * oc * k..(atom + 1) * oc * k],
                            dg_messages: &dg_messages
                                [atom * planes * oc * k..(atom + 1) * planes * oc * k],
                            planes,
                        },
                        g_atom,
                        dg_atom,
                        with_weights.then_some(local.as_mut_slice()),
                    );
                    local
                })
                .collect();
            if let Some(grad) = grad.as_deref_mut() {
                for (atom, local) in local_weights.iter().enumerate() {
                    let row = layer.product_offset + pass.slots[atom] * weight_block;
                    add_into(&mut grad[row..row + weight_block], local);
                }
            }
            let mut g_a = vec![0.0f64; atoms * components * k];
            mix_channels_backward::<false>(
                &layer.a_linear,
                &self.parameters,
                value_shape(components),
                &[],
                &g_mixed,
                &mut [],
                &mut g_a,
            );
            let mut dg_a = vec![0.0f64; atoms * planes * components * k];
            mix_channels_backward::<false>(
                &layer.a_linear,
                &self.parameters,
                plane_shape(components),
                &[],
                &dg_mixed,
                &mut [],
                &mut dg_a,
            );
            if let Some(grad) = grad.as_deref_mut() {
                let (inputs, upstream) = stack.pair(
                    (
                        &layer_cache.a_features,
                        &pass.weight_tangents[t].d_a,
                        components * k,
                    ),
                    (&g_mixed, &dg_mixed, components * k),
                );
                let mut scratch = vec![0.0f64; inputs.len()];
                mix_channels_backward::<true>(
                    &layer.a_linear,
                    &self.parameters,
                    BlockShape {
                        atoms: 2 * atoms * planes,
                        components,
                        k,
                    },
                    &inputs,
                    &upstream,
                    grad,
                    &mut scratch,
                );
            }
            let (g_lifted, dg_lifted) = self.edge_dual_reverse(
                EdgeDual {
                    molecule,
                    layer,
                    layer_cache,
                    pass: &pass,
                    directions,
                    d_lifted,
                    g_a: &g_a,
                    dg_a: &dg_a,
                },
                &mut products,
                grad.as_deref_mut(),
            )?;
            if let Some(grad) = grad.as_deref_mut() {
                let (inputs, upstream) = stack.pair(
                    (&layer_cache.input, &pass.weight_tangents[t].d_input, ic * k),
                    (&g_lifted, &dg_lifted, ic * k),
                );
                let mut scratch = vec![0.0f64; inputs.len()];
                mix_channels_backward::<true>(
                    &layer.up,
                    &self.parameters,
                    BlockShape {
                        atoms: 2 * atoms * planes,
                        components: ic,
                        k,
                    },
                    &inputs,
                    &upstream,
                    grad,
                    &mut scratch,
                );
            }
            mix_channels_backward::<false>(
                &layer.up,
                &self.parameters,
                value_shape(ic),
                &[],
                &g_lifted,
                &mut [],
                &mut g_input,
            );
            mix_channels_backward::<false>(
                &layer.up,
                &self.parameters,
                plane_shape(ic),
                &[],
                &dg_lifted,
                &mut [],
                &mut dg_input,
            );
            g_output = g_input;
            dg_output = dg_input;
        }
        // The species embedding: its value does not move, so only `dg` reaches it.
        if let Some(grad) = grad {
            let ic0 = component_count(self.interactions[0].input_lmax);
            for (atom, &slot) in pass.slots.iter().enumerate() {
                let row = self.embedding_offset + slot * k;
                for plane in 0..planes {
                    let source = &dg_output[(atom * planes + plane) * ic0 * k..][..k];
                    add_into(&mut grad[row..row + k], source);
                }
            }
        }
        let tangents = self.assemble_tangents(molecule, &pass)?;
        Ok(ContractedHessian {
            tangents: OutputTangents {
                values: pass.values.clone(),
                tangents,
            },
            products,
        })
    }

    /// The reverse of one atom's symmetric contraction with its tangent
    /// planes: the value cotangent `g_Â` (the plan's product DAG, as the
    /// position sweep runs it) and, per plane,
    /// `d(g_prefix) += dg · last + g · d last`,
    /// `d(g_last) += dg · prefix + g · d prefix`, both ADDED to `g_mixed`
    /// (`[component][k]`) and `dg_mixed` (`[plane][component][k]`).
    fn contract_dual_reverse(
        &self,
        layer: &InteractionLayer,
        slot: usize,
        inputs: ProductDual<'_>,
        g_mixed: &mut [f64],
        dg_mixed: &mut [f64],
        mut weight_grad: Option<&mut [f64]>,
    ) {
        let ProductDual {
            mixed,
            d_mixed,
            g_messages,
            dg_messages,
            planes,
        } = inputs;
        let k = self.architecture.channels;
        let components = self.architecture.components();
        let oc = component_count(layer.output_lmax);
        let basis_total = layer.product.basis_count();
        let row = layer.product_offset + slot * basis_total * k;
        let plan = &layer.plan;
        let n = plan.monomials.len();
        let block = PRODUCT_BLOCK.min(k);
        let entries = |start: usize, width: usize, upstream: &[f64], out: &mut [f64]| {
            for ((contraction, &base), planned) in layer
                .product
                .contractions
                .iter()
                .zip(&layer.product_bases)
                .zip(&plan.entry_monomials)
            {
                let degree = degree_offset(contraction.degree);
                for (entry, &index) in contraction.entries.iter().zip(planned) {
                    crate::nn::simd::scaled_triple_axpy(
                        entry.value,
                        &upstream[(degree + entry.m) * k + start..][..width],
                        &self.parameters[row + (base + entry.eta) * k + start..][..width],
                        &mut out[index * width..(index + 1) * width],
                    );
                }
            }
        };
        with_scratch(4 * n * block, |scratch| {
            let (values, rest) = scratch.split_at_mut(n * block);
            let (grads, rest) = rest.split_at_mut(n * block);
            let (tangents, dgrads) = rest.split_at_mut(n * block);
            for start in (0..k).step_by(block) {
                let width = block.min(k - start);
                let values = &mut values[..n * width];
                let grads = &mut grads[..n * width];
                let tangents = &mut tangents[..n * width];
                let dgrads = &mut dgrads[..n * width];
                plan_values(plan, mixed, k, start, width, values);
                grads.fill(0.0);
                entries(start, width, g_messages, grads);
                for (index, monomial) in plan.monomials.iter().enumerate().rev() {
                    let (lower, rest) = grads.split_at_mut(index * width);
                    let g = &rest[..width];
                    let target = &mut g_mixed[monomial.last * k + start..][..width];
                    match monomial.prefix {
                        None => add_into(target, g),
                        Some(prefix) => {
                            let last = &mixed[monomial.last * k + start..][..width];
                            let prefix_value = &values[prefix * width..(prefix + 1) * width];
                            for ((slot, &gg), &p) in target.iter_mut().zip(g).zip(prefix_value) {
                                *slot += gg * p;
                            }
                            for ((slot, &gg), &l) in lower[prefix * width..(prefix + 1) * width]
                                .iter_mut()
                                .zip(g)
                                .zip(last)
                            {
                                *slot += gg * l;
                            }
                        }
                    }
                }
                for plane in 0..planes {
                    let d_plane = &d_mixed[plane * components * k..(plane + 1) * components * k];
                    for (index, monomial) in plan.monomials.iter().enumerate() {
                        let (done, rest) = tangents.split_at_mut(index * width);
                        let target = &mut rest[..width];
                        let d_last = &d_plane[monomial.last * k + start..][..width];
                        match monomial.prefix {
                            None => target.copy_from_slice(d_last),
                            Some(prefix) => {
                                let last = &mixed[monomial.last * k + start..][..width];
                                let d_prefix = &done[prefix * width..(prefix + 1) * width];
                                let prefix_value = &values[prefix * width..(prefix + 1) * width];
                                for (((slot, &dp), &l), (&p, &dl)) in target
                                    .iter_mut()
                                    .zip(d_prefix)
                                    .zip(last)
                                    .zip(prefix_value.iter().zip(d_last))
                                {
                                    *slot = dp * l + p * dl;
                                }
                            }
                        }
                    }
                    // `∂W += value · (dg_m τ + g_m dτ)` per entry: this
                    // atom's species block of the product weights.
                    if let Some(wg) = weight_grad.as_deref_mut() {
                        let dg_plane = &dg_messages[plane * oc * k..(plane + 1) * oc * k];
                        for ((contraction, &base), planned) in layer
                            .product
                            .contractions
                            .iter()
                            .zip(&layer.product_bases)
                            .zip(&plan.entry_monomials)
                        {
                            let degree = degree_offset(contraction.degree);
                            for (entry, &index) in contraction.entries.iter().zip(planned) {
                                let target = &mut wg[(base + entry.eta) * k + start..][..width];
                                let dg = &dg_plane[(degree + entry.m) * k + start..][..width];
                                let g = &g_messages[(degree + entry.m) * k + start..][..width];
                                let value = &values[index * width..(index + 1) * width];
                                let tangent = &tangents[index * width..(index + 1) * width];
                                for i in 0..width {
                                    target[i] +=
                                        entry.value * (dg[i] * value[i] + g[i] * tangent[i]);
                                }
                            }
                        }
                    }
                    dgrads.fill(0.0);
                    entries(
                        start,
                        width,
                        &dg_messages[plane * oc * k..(plane + 1) * oc * k],
                        dgrads,
                    );
                    let dg_plane =
                        &mut dg_mixed[plane * components * k..(plane + 1) * components * k];
                    for (index, monomial) in plan.monomials.iter().enumerate().rev() {
                        let (lower, rest) = dgrads.split_at_mut(index * width);
                        let dg = &rest[..width];
                        let g = &grads[index * width..(index + 1) * width];
                        let target = &mut dg_plane[monomial.last * k + start..][..width];
                        match monomial.prefix {
                            None => add_into(target, dg),
                            Some(prefix) => {
                                let last = &mixed[monomial.last * k + start..][..width];
                                let d_last = &d_plane[monomial.last * k + start..][..width];
                                let prefix_value = &values[prefix * width..(prefix + 1) * width];
                                let d_prefix = &tangents[prefix * width..(prefix + 1) * width];
                                for i in 0..width {
                                    target[i] += dg[i] * prefix_value[i] + g[i] * d_prefix[i];
                                    lower[prefix * width + i] += dg[i] * last[i] + g[i] * d_last[i];
                                }
                            }
                        }
                    }
                }
            }
        });
    }

    /// The reverse of one layer's edge messages with tangent planes: the
    /// value lifted cotangent and its planes (returned, `[atom][ic][k]` and
    /// `[atom][plane][ic][k]`), and every edge's position-step tangent ADDED
    /// to `products` (`[plane][atom][3]`). Per group of source atoms: the
    /// value sweep; the edge's geometric sweeps (`∂Y/∂Δ_x` with `R`, and `R'`
    /// = `∂R/∂r`), combined per plane with its `dΔ`; the upstream-tangent and
    /// lifted-tangent sweeps per plane that carries them; the radial MLP's
    /// cotangent and its tangent (`σ''`) per plane chunk; the position steps.
    ///
    /// With `grad`, the radial MLP's weight-cotangent tangents
    /// `Σ (dg_p ⊗ x + g_p ⊗ dx)` per layer (`g_p` the pre-activation
    /// cotangent, `dx = (u·dΔ) ∂x/∂r`) are ADDED to it.
    fn edge_dual_reverse(
        &self,
        inputs: EdgeDual<'_>,
        products: &mut [Vec<[f64; 3]>],
        grad: Option<&mut [f64]>,
    ) -> Result<(Vec<f64>, Vec<f64>)> {
        let with_weights = grad.is_some();
        let EdgeDual {
            molecule,
            layer,
            layer_cache,
            pass,
            directions,
            d_lifted,
            g_a,
            dg_a,
        } = inputs;
        let atoms = molecule.len();
        let planes = pass.planes;
        let k = self.architecture.channels;
        let components = self.architecture.components();
        let ic = component_count(layer.input_lmax);
        let lifted_width = ic * k;
        let area = components * k;
        let paths_k = layer.radial.out_features();
        let last = &layer.radial.layers[layer.radial.layers.len() - 1];
        let hidden_width = last.in_features;
        let edges = &pass.cache.edges;
        let geometry = &pass.geometry;
        let hidden = layer_cache
            .radial_cache
            .inputs
            .last()
            .filter(|block| block.len() == edges.len() * hidden_width)
            .ok_or_else(|| {
                GxtbError::InvalidInput(
                    "NN Hessian-vector products: the forward cache holds no radial activations"
                        .to_string(),
                )
            })?;
        let n_basis = self.architecture.radial_basis;
        let second: Vec<EdgeSecond> = edges
            .par_iter()
            .map(|edge| {
                edge_second(
                    molecule,
                    edge,
                    self.architecture.lmax,
                    self.architecture.cutoff,
                    n_basis,
                )
            })
            .collect();
        let phi_prime: Vec<f64> = geometry
            .iter()
            .flat_map(|g| g.radial_derivative.iter().copied())
            .collect();
        let chain = radial_chain(
            &layer.radial,
            &self.parameters,
            &layer_cache.radial_cache,
            phi_prime,
        );
        let (entries, keys) = self.sorted_entries(layer, |entry| entry.0);
        let sources = edge_lists_by_source(edges, atoms);
        let moving_upstream: Vec<bool> = dg_a
            .par_chunks(area)
            .map(|block| block.iter().any(|&v| v != 0.0))
            .collect();
        let moving_lifted: Vec<bool> = d_lifted
            .par_chunks(lifted_width)
            .map(|block| block.iter().any(|&v| v != 0.0))
            .collect();
        let displacement = |edge: &Edge, plane: usize| -> [f64; 3] {
            let (s, t) = (
                directions[plane][edge.source],
                directions[plane][edge.target],
            );
            [s[0] - t[0], s[1] - t[1], s[2] - t[2]]
        };
        let mut g_lifted = vec![0.0f64; atoms * lifted_width];
        let mut dg_lifted = vec![0.0f64; atoms * planes * lifted_width];
        let groups = atom_groups(sources.iter().map(Vec::len), EDGE_GROUP_DUAL);
        let value_blocks = split_atom_rows(&mut g_lifted, &groups, lifted_width);
        let plane_blocks = split_atom_rows(&mut dg_lifted, &groups, planes * lifted_width);
        let radial = &layer.radial;
        let radial_base = radial.layers[0].offset;
        let local: Vec<(Vec<[f64; 3]>, Vec<f64>)> = value_blocks
            .into_par_iter()
            .zip(plane_blocks.into_par_iter())
            .zip(groups.par_iter())
            .map(|((g_block, dg_block), group)| {
                let mut local = vec![[0.0f64; 3]; planes * atoms];
                let mut radial_grad = if with_weights {
                    vec![0.0f64; radial.parameter_count()]
                } else {
                    Vec::new()
                };
                let list: Vec<usize> = group
                    .clone()
                    .flat_map(|source| sources[source].iter().copied())
                    .collect();
                let n = list.len();
                if n == 0 {
                    return (local, radial_grad);
                }
                let owner: Vec<usize> = group
                    .clone()
                    .enumerate()
                    .flat_map(|(offset, source)| std::iter::repeat_n(offset, sources[source].len()))
                    .collect();
                let gather = |block: &[f64], width: usize| -> Vec<f64> {
                    let mut rows = Vec::with_capacity(n * width);
                    for &edge_index in &list {
                        rows.extend_from_slice(
                            &block[edge_index * width..(edge_index + 1) * width],
                        );
                    }
                    rows
                };
                let rows_in = gather(hidden, hidden_width);
                let rows_prime = gather(&chain.hidden_prime, hidden_width);
                let chunk = PLANE_CHUNK.min(planes.max(1));
                with_scratch(
                    (6 + chunk) * n * paths_k + 4 * n * lifted_width + paths_k + lifted_width,
                    |scratch| {
                        let (weights, rest) = scratch.split_at_mut(n * paths_k);
                        let (weights_prime, rest) = rest.split_at_mut(n * paths_k);
                        let (grad_w, rest) = rest.split_at_mut(n * paths_k);
                        let (sweep_g, rest) = rest.split_at_mut(3 * n * paths_k);
                        let (d_grad_w, rest) = rest.split_at_mut(chunk * n * paths_k);
                        let (sweep_h, rest) = rest.split_at_mut(4 * n * lifted_width);
                        let (junk_g, junk_share) = rest.split_at_mut(paths_k);
                        let junk_share = &mut junk_share[..lifted_width];
                        last.forward_rows_seq(&self.parameters, &rows_in, weights);
                        last.linear_rows_seq(&self.parameters, &rows_prime, weights_prime);
                        grad_w.fill(0.0);
                        sweep_g.fill(0.0);
                        sweep_h.fill(0.0);
                        let mut grad_y = vec![0.0f64; n * components];
                        let mut grad_y_radial = vec![0.0f64; n * components];
                        let mut edge_weights = vec![0.0f64; entries.len()];
                        let mut axis_weights = vec![vec![0.0f64; entries.len()]; 3];
                        let mut dots = vec![0.0f64; entries.len()];
                        for (row, &edge_index) in list.iter().enumerate() {
                            let edge = &edges[edge_index];
                            let g = &geometry[edge_index];
                            let lifted = &layer_cache.lifted
                                [edge.source * lifted_width..(edge.source + 1) * lifted_width];
                            let upstream = &g_a[edge.target * area..(edge.target + 1) * area];
                            let w_row = &weights[row * paths_k..(row + 1) * paths_k];
                            let w_prime = &weights_prime[row * paths_k..(row + 1) * paths_k];
                            let share = &mut g_block
                                [owner[row] * lifted_width..(owner[row] + 1) * lifted_width];
                            for (i, entry) in entries.iter().enumerate() {
                                edge_weights[i] = entry.4 * edge.harmonics[entry.2];
                                for (axis, column) in axis_weights.iter_mut().enumerate() {
                                    column[i] = entry.4 * g.harmonic_gradient[entry.2][axis];
                                }
                            }
                            crate::nn::simd::edge_message_reverse(
                                &keys,
                                &edge_weights,
                                crate::nn::simd::EdgeRows {
                                    u: upstream,
                                    w: w_row,
                                    l: lifted,
                                },
                                k,
                                &mut grad_w[row * paths_k..(row + 1) * paths_k],
                                share,
                                &mut dots,
                            );
                            for (entry, &dot) in entries.iter().zip(&dots) {
                                grad_y[row * components + entry.2] += entry.4 * dot;
                            }
                            for (axis, column) in axis_weights.iter().enumerate() {
                                crate::nn::simd::edge_message_reverse(
                                    &keys,
                                    column,
                                    crate::nn::simd::EdgeRows {
                                        u: upstream,
                                        w: w_row,
                                        l: lifted,
                                    },
                                    k,
                                    &mut sweep_g[(axis * n + row) * paths_k
                                        ..(axis * n + row + 1) * paths_k],
                                    &mut sweep_h[(axis * n + row) * lifted_width
                                        ..(axis * n + row + 1) * lifted_width],
                                    &mut dots,
                                );
                            }
                            junk_g.fill(0.0);
                            crate::nn::simd::edge_message_reverse(
                                &keys,
                                &edge_weights,
                                crate::nn::simd::EdgeRows {
                                    u: upstream,
                                    w: w_prime,
                                    l: lifted,
                                },
                                k,
                                junk_g,
                                &mut sweep_h[(3 * n + row) * lifted_width
                                    ..(3 * n + row + 1) * lifted_width],
                                &mut dots,
                            );
                            for (entry, &dot) in entries.iter().zip(&dots) {
                                grad_y_radial[row * components + entry.2] += entry.4 * dot;
                            }
                        }
                        let value = radial_value_reverse(
                            &layer.radial,
                            &self.parameters,
                            &layer_cache.radial_cache,
                            &list,
                            grad_w,
                        );
                        let d_distance: Vec<f64> = list
                            .iter()
                            .enumerate()
                            .map(|(row, &edge_index)| {
                                value.grad_phi[row * n_basis..(row + 1) * n_basis]
                                    .iter()
                                    .zip(&geometry[edge_index].radial_derivative)
                                    .map(|(g, d)| g * d)
                                    .sum()
                            })
                            .collect();
                        for plane_start in (0..planes).step_by(chunk) {
                            let chunk_planes = chunk.min(planes - plane_start);
                            let d_grad_w = &mut d_grad_w[..chunk_planes * n * paths_k];
                            d_grad_w.fill(0.0);
                            let mut d_grad_y = vec![0.0f64; chunk_planes * n * components];
                            let mut radial_tangent = vec![0.0f64; chunk_planes * n];
                            for q in 0..chunk_planes {
                                let plane = plane_start + q;
                                for (row, &edge_index) in list.iter().enumerate() {
                                    let edge = &edges[edge_index];
                                    let g = &geometry[edge_index];
                                    let d = displacement(edge, plane);
                                    let target_row = (q * n + row) * paths_k;
                                    let share_row = (owner[row] * planes + plane) * lifted_width;
                                    let ud = g.unit[0] * d[0] + g.unit[1] * d[1] + g.unit[2] * d[2];
                                    radial_tangent[q * n + row] = ud;
                                    if d.iter().any(|&x| x != 0.0) {
                                        for axis in 0..3 {
                                            if d[axis] == 0.0 {
                                                continue;
                                            }
                                            let source = &sweep_g[(axis * n + row) * paths_k
                                                ..(axis * n + row + 1) * paths_k];
                                            for (slot, &v) in d_grad_w
                                                [target_row..target_row + paths_k]
                                                .iter_mut()
                                                .zip(source)
                                            {
                                                *slot += d[axis] * v;
                                            }
                                            let source = &sweep_h[(axis * n + row) * lifted_width
                                                ..(axis * n + row + 1) * lifted_width];
                                            for (slot, &v) in dg_block
                                                [share_row..share_row + lifted_width]
                                                .iter_mut()
                                                .zip(source)
                                            {
                                                *slot += d[axis] * v;
                                            }
                                        }
                                        if ud != 0.0 {
                                            let source = &sweep_h[(3 * n + row) * lifted_width
                                                ..(3 * n + row + 1) * lifted_width];
                                            for (slot, &v) in dg_block
                                                [share_row..share_row + lifted_width]
                                                .iter_mut()
                                                .zip(source)
                                            {
                                                *slot += ud * v;
                                            }
                                            for c in 0..components {
                                                d_grad_y[(q * n + row) * components + c] +=
                                                    ud * grad_y_radial[row * components + c];
                                            }
                                        }
                                    }
                                    let lifted = &layer_cache.lifted[edge.source * lifted_width
                                        ..(edge.source + 1) * lifted_width];
                                    let w_row = &weights[row * paths_k..(row + 1) * paths_k];
                                    for (i, entry) in entries.iter().enumerate() {
                                        edge_weights[i] = entry.4 * edge.harmonics[entry.2];
                                    }
                                    let target_plane = edge.target * planes + plane;
                                    if moving_upstream[target_plane] {
                                        crate::nn::simd::edge_message_reverse(
                                            &keys,
                                            &edge_weights,
                                            crate::nn::simd::EdgeRows {
                                                u: &dg_a[target_plane * area
                                                    ..(target_plane + 1) * area],
                                                w: w_row,
                                                l: lifted,
                                            },
                                            k,
                                            &mut d_grad_w[target_row..target_row + paths_k],
                                            &mut dg_block[share_row..share_row + lifted_width],
                                            &mut dots,
                                        );
                                        for (entry, &dot) in entries.iter().zip(&dots) {
                                            d_grad_y[(q * n + row) * components + entry.2] +=
                                                entry.4 * dot;
                                        }
                                    }
                                    let source_plane = edge.source * planes + plane;
                                    if moving_lifted[source_plane] {
                                        junk_share.fill(0.0);
                                        crate::nn::simd::edge_message_reverse(
                                            &keys,
                                            &edge_weights,
                                            crate::nn::simd::EdgeRows {
                                                u: &g_a
                                                    [edge.target * area..(edge.target + 1) * area],
                                                w: w_row,
                                                l: &d_lifted[source_plane * lifted_width
                                                    ..(source_plane + 1) * lifted_width],
                                            },
                                            k,
                                            &mut d_grad_w[target_row..target_row + paths_k],
                                            junk_share,
                                            &mut dots,
                                        );
                                        for (entry, &dot) in entries.iter().zip(&dots) {
                                            d_grad_y[(q * n + row) * components + entry.2] +=
                                                entry.4 * dot;
                                        }
                                    }
                                }
                            }
                            let mut pre_tangents = Vec::new();
                            let d_grad_phi = radial_tangent_reverse(
                                &layer.radial,
                                &self.parameters,
                                RadialTangent {
                                    cache: &layer_cache.radial_cache,
                                    chain: &chain,
                                    value: &value,
                                    list: &list,
                                    radial_tangent: &radial_tangent,
                                    planes: chunk_planes,
                                },
                                d_grad_w,
                                with_weights.then_some(&mut pre_tangents),
                            );
                            if with_weights {
                                radial_weight_tangents(
                                    RadialWeights {
                                        map: radial,
                                        cache: &layer_cache.radial_cache,
                                        chain: &chain,
                                        geometry,
                                        value: &value,
                                        list: &list,
                                        radial_tangent: &radial_tangent,
                                        planes: chunk_planes,
                                        grad_output: grad_w,
                                        pre_tangents: &pre_tangents,
                                    },
                                    &mut radial_grad[..],
                                );
                            }
                            for q in 0..chunk_planes {
                                let plane = plane_start + q;
                                for (row, &edge_index) in list.iter().enumerate() {
                                    let edge = &edges[edge_index];
                                    let g = &geometry[edge_index];
                                    let s = &second[edge_index];
                                    let d = displacement(edge, plane);
                                    let ud = radial_tangent[q * n + row];
                                    let grad_phi =
                                        &value.grad_phi[row * n_basis..(row + 1) * n_basis];
                                    let d_phi = &d_grad_phi
                                        [(q * n + row) * n_basis..(q * n + row + 1) * n_basis];
                                    let mut d_distance_tangent = 0.0;
                                    for b in 0..n_basis {
                                        d_distance_tangent += d_phi[b] * g.radial_derivative[b]
                                            + grad_phi[b] * s.radial_second[b] * ud;
                                    }
                                    let mut step = [0.0f64; 3];
                                    for axis in 0..3 {
                                        let du = (d[axis] - g.unit[axis] * ud) / s.distance;
                                        step[axis] = d_distance_tangent * g.unit[axis]
                                            + d_distance[row] * du;
                                    }
                                    for c in 0..components {
                                        let dy = d_grad_y[(q * n + row) * components + c];
                                        let gy = grad_y[row * components + c];
                                        for axis in 0..3 {
                                            let mut curvature = 0.0;
                                            for other in 0..3 {
                                                curvature +=
                                                    s.harmonic_hessian[c][axis][other] * d[other];
                                            }
                                            step[axis] +=
                                                dy * g.harmonic_gradient[c][axis] + gy * curvature;
                                        }
                                    }
                                    for axis in 0..3 {
                                        local[plane * atoms + edge.source][axis] += step[axis];
                                        local[plane * atoms + edge.target][axis] -= step[axis];
                                    }
                                }
                            }
                        }
                    },
                );
                (local, radial_grad)
            })
            .collect();
        if let Some(grad) = grad {
            for (_, radial_grad) in &local {
                add_into(
                    &mut grad[radial_base..radial_base + radial_grad.len()],
                    radial_grad,
                );
            }
        }
        for (group, _) in &local {
            for (plane, product) in products.iter_mut().enumerate() {
                for (atom, value) in product.iter_mut().enumerate() {
                    for axis in 0..3 {
                        value[axis] += group[plane * atoms + atom][axis];
                    }
                }
            }
        }
        Ok((g_lifted, dg_lifted))
    }
}

/// What [`NnModel::contract_dual_reverse`] reads for one atom.
struct ProductDual<'a> {
    mixed: &'a [f64],
    d_mixed: &'a [f64],
    g_messages: &'a [f64],
    dg_messages: &'a [f64],
    planes: usize,
}

/// `out += x`.
fn add_into(out: &mut [f64], x: &[f64]) {
    for (slot, value) in out.iter_mut().zip(x) {
        *slot += value;
    }
}

/// `d²/dx² silu(x)`, the numerically stable sigmoid branch of
/// `coordinate::silu_second`.
fn silu_second_derivative(x: f64) -> f64 {
    let s = if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    };
    s * (1.0 - s) * (2.0 + x * (1.0 - 2.0 * s))
}

/// The pre-activations of a single-row MLP from its cached layer inputs.
fn single_row_pre(map: &Mlp, parameters: &[f64], inputs: &[Vec<f64>]) -> Vec<Vec<f64>> {
    map.layers[..map.layers.len() - 1]
        .iter()
        .zip(inputs)
        .map(|(layer, input)| {
            let mut pre = vec![0.0f64; layer.out_features];
            layer.forward(parameters, input, &mut pre);
            pre
        })
        .collect()
}

/// The reverse of an MLP (one output per row) with tangent planes: given the
/// value rows' output cotangent `g_out` (`[row]`), the input tangents
/// `d_input` (`[row][plane][in]`) and the hidden pre-activations `pre`
/// (`[row][out]` per hidden layer), the input cotangent `[row][in]` and its
/// tangent `[row][plane][in]` (`dg_p = σ''(p) dp g_h + σ'(p) dg_h`).
///
/// With the value rows' layer inputs `inputs` (`[layer][row][in]`), also the
/// weight-cotangent tangents `Σ (dg_p ⊗ x + g_p ⊗ dx)` over the map's
/// parameters (`weights`, from its first layer's offset; EMPTY without).
struct MlpDual {
    g: Vec<f64>,
    dg: Vec<f64>,
    weights: Vec<f64>,
}

fn mlp_dual_reverse(
    map: &Mlp,
    parameters: &[f64],
    pre: &[Vec<f64>],
    g_out: &[f64],
    d_input: &[f64],
    planes: usize,
    inputs: Option<&[Vec<f64>]>,
) -> MlpDual {
    let layers = &map.layers;
    let depth = layers.len();
    let rows = g_out.len();
    let base = layers[0].offset;
    let mut weights = if inputs.is_some() {
        vec![0.0f64; map.parameter_count()]
    } else {
        Vec::new()
    };
    // Forward tangents of the hidden pre-activations (and every layer's input).
    let mut d_pre: Vec<Vec<f64>> = Vec::with_capacity(depth - 1);
    let mut d_inputs: Vec<Vec<f64>> = Vec::with_capacity(depth);
    let mut dx = d_input.to_vec();
    for (index, layer) in layers[..depth - 1].iter().enumerate() {
        if inputs.is_some() {
            d_inputs.push(dx.clone());
        }
        let mut dp = vec![0.0f64; rows * planes * layer.out_features];
        rows_times_weights_t(
            layer.weights(parameters),
            layer.out_features,
            layer.in_features,
            &dx,
            &mut dp,
            false,
        );
        let mut next = dp.clone();
        let out = layer.out_features;
        for (row, block) in next.chunks_exact_mut(out).enumerate() {
            let value_row = row / planes;
            for (slot, &p) in block
                .iter_mut()
                .zip(&pre[index][value_row * out..(value_row + 1) * out])
            {
                *slot *= silu_derivative(p);
            }
        }
        d_pre.push(dp);
        dx = next;
    }
    if inputs.is_some() {
        d_inputs.push(dx);
    }
    let mut g = g_out.to_vec();
    let mut dg = vec![0.0f64; rows * planes * layers[depth - 1].out_features];
    for index in (0..depth).rev() {
        let layer = &layers[index];
        let out = layer.out_features;
        if index + 1 < depth {
            for (row, block) in dg.chunks_exact_mut(out).enumerate() {
                let value_row = row / planes;
                for c in 0..out {
                    let p = pre[index][value_row * out + c];
                    block[c] = silu_second_derivative(p)
                        * d_pre[index][row * out + c]
                        * g[value_row * out + c]
                        + silu_derivative(p) * block[c];
                }
            }
            for (value_row, block) in g.chunks_exact_mut(out).enumerate() {
                for (slot, &p) in block
                    .iter_mut()
                    .zip(&pre[index][value_row * out..(value_row + 1) * out])
                {
                    *slot *= silu_derivative(p);
                }
            }
        }
        if let Some(inputs) = inputs {
            let stack = PlaneStack {
                atoms: rows,
                planes,
            };
            let (x, upstream) = stack.pair(
                (&inputs[index], &d_inputs[index], layer.in_features),
                (&g, &dg, out),
            );
            accumulate_layer(
                layer,
                &x,
                &upstream,
                rows * planes,
                &mut weights[layer.offset - base..],
            );
        }
        let mut g_in = vec![0.0f64; rows * layer.in_features];
        rows_times_weights(
            layer.weights(parameters),
            out,
            layer.in_features,
            &g,
            &mut g_in,
        );
        let mut dg_in = vec![0.0f64; rows * planes * layer.in_features];
        rows_times_weights(
            layer.weights(parameters),
            out,
            layer.in_features,
            &dg,
            &mut dg_in,
        );
        g = g_in;
        dg = dg_in;
    }
    MlpDual { g, dg, weights }
}

/// Value rows and their tangent planes stacked for ONE weight-cotangent call:
/// `Σ_planes (dg ⊗ h + g ⊗ dh) = [dg; g_rep]ᵀ [h_rep; dh]` (`_rep` the value
/// row repeated per plane, `[row][plane]` order).
#[derive(Clone, Copy)]
struct PlaneStack {
    atoms: usize,
    planes: usize,
}

impl PlaneStack {
    fn repeat(&self, value: &[f64], width: usize) -> Vec<f64> {
        let mut out = Vec::with_capacity(self.atoms * self.planes * width);
        for row in value.chunks_exact(width) {
            for _ in 0..self.planes {
                out.extend_from_slice(row);
            }
        }
        out
    }

    /// `([h_rep; dh], [dg; g_rep])` from `(h, dh, width_in)` and
    /// `(g, dg, width_out)`.
    fn pair(
        &self,
        (h, dh, width_in): (&[f64], &[f64], usize),
        (g, dg, width_out): (&[f64], &[f64], usize),
    ) -> (Vec<f64>, Vec<f64>) {
        let mut inputs = self.repeat(h, width_in);
        inputs.extend_from_slice(dh);
        let mut upstream = dg.to_vec();
        upstream.extend(self.repeat(g, width_out));
        (inputs, upstream)
    }
}

/// `ΔW += upstreamᵀ x` of one dense layer over a [`PlaneStack`] pair
/// (`[dg; g_rep]`, `[x_rep; dx]`), and `Δb += Σ dg` over the first
/// `tangent_rows` rows only: the bias reads the constant 1, whose tangent is
/// zero, so the `g ⊗ dx` half has no bias share. `block` starts at the
/// layer's weights.
fn accumulate_layer(
    layer: &crate::nn::layers::Linear,
    x: &[f64],
    upstream: &[f64],
    tangent_rows: usize,
    block: &mut [f64],
) {
    let (out, input) = (layer.out_features, layer.in_features);
    crate::nn::layers::weight_gradient(upstream, x, out, input, &mut block[..out * input]);
    if layer.use_bias {
        let bias = &mut block[out * input..out * input + out];
        for row in upstream[..tangent_rows * out].chunks_exact(out) {
            add_into(bias, row);
        }
    }
}

/// What [`radial_weight_tangents`] reads for one group's plane chunk.
struct RadialWeights<'a> {
    map: &'a Mlp,
    cache: &'a MlpRowsCache,
    chain: &'a RadialChain,
    geometry: &'a [EdgeGeometry],
    value: &'a RadialValue,
    list: &'a [usize],
    radial_tangent: &'a [f64],
    planes: usize,
    /// The value output cotangent `[row][paths·k]`.
    grad_output: &'a [f64],
    /// Per layer, the pre-activation cotangent tangent `[plane][row][out]`.
    pre_tangents: &'a [Vec<f64>],
}

/// The radial MLP's weight-cotangent tangents of one plane chunk,
/// `Σ_q (dg_p,q ⊗ x + g_p ⊗ dx_q)` per layer, ADDED to `block` (the MLP's
/// parameters from its first layer's offset): `x` the cached layer inputs,
/// `dx_q = (u·dΔ)_q ∂x/∂r` (`∂φ/∂r` for the first layer, `σ'(p) ∂p/∂r`
/// after), `g_p` the value pre-activation cotangent (`σ'(p) g_h`; the output
/// cotangent for the last layer).
fn radial_weight_tangents(inputs: RadialWeights<'_>, block: &mut [f64]) {
    let RadialWeights {
        map,
        cache,
        chain,
        geometry,
        value,
        list,
        radial_tangent,
        planes,
        grad_output,
        pre_tangents,
    } = inputs;
    let n = list.len();
    let depth = map.layers.len();
    let base = map.layers[0].offset;
    // Σ_q (u·dΔ)_q per row: the value cotangent's share, `g_p ⊗ Σ_q dx_q`.
    let summed: Vec<f64> = (0..n)
        .map(|row| (0..planes).map(|q| radial_tangent[q * n + row]).sum())
        .collect();
    for index in 0..depth {
        let layer = &map.layers[index];
        let (out, width_in) = (layer.out_features, layer.in_features);
        let mut x = Vec::with_capacity((planes + 1) * n * width_in);
        let mut dx = Vec::with_capacity(n * width_in);
        for (row, &edge) in list.iter().enumerate() {
            let slope: Vec<f64> = if index == 0 {
                geometry[edge].radial_derivative.clone()
            } else {
                let previous = map.layers[index - 1].out_features;
                (0..previous)
                    .map(|c| {
                        let p = cache.pre[index - 1][edge * previous + c];
                        silu_derivative(p) * chain.pre_prime[index - 1][edge * previous + c]
                    })
                    .collect()
            };
            dx.extend(slope.iter().map(|d| d * summed[row]));
        }
        for _ in 0..planes {
            for &edge in list {
                x.extend_from_slice(&cache.inputs[index][edge * width_in..(edge + 1) * width_in]);
            }
        }
        x.extend_from_slice(&dx);
        let mut upstream = pre_tangents[index].clone();
        if index + 1 < depth {
            for (row, &edge) in list.iter().enumerate() {
                for c in 0..out {
                    upstream.push(
                        value.grad_hidden[index][row * out + c]
                            * silu_derivative(cache.pre[index][edge * out + c]),
                    );
                }
            }
        } else {
            upstream.extend_from_slice(grad_output);
        }
        accumulate_layer(
            layer,
            &x,
            &upstream,
            planes * n,
            &mut block[layer.offset - base..],
        );
    }
}

/// One edge's `∂²Y/∂Δ²` (a three-variable second-order Jet of the harmonics)
/// and `d²φ/dr²` (a one-variable Jet of the enveloped Bessel functions, the
/// production formula).
fn edge_second(
    molecule: &Molecule,
    edge: &Edge,
    lmax: usize,
    cutoff: f64,
    n_basis: usize,
) -> EdgeSecond {
    type J3 = crate::jet::Jet<3, 2, 10>;
    type R = crate::jet::Jet<1, 2, 3>;
    let delta = edge.displacement(molecule);
    let d: [J3; 3] = std::array::from_fn(|axis| J3::variable(delta[axis], axis));
    let r = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
    let harmonics = super::coordinate::harmonics([d[0] / r, d[1] / r, d[2] / r], lmax);
    let gate = crate::nn::radial::cutoff_polynomial(r / cutoff);
    let harmonic_hessian = harmonics
        .into_iter()
        .map(|y| {
            let y = y * gate;
            std::array::from_fn(|i| {
                std::array::from_fn(|j| {
                    let mut alpha = [0u8; 3];
                    alpha[i] += 1;
                    alpha[j] += 1;
                    y.derivative(&alpha).unwrap_or(0.0)
                })
            })
        })
        .collect();
    let distance = r.value();
    let rr = R::variable(distance, 0);
    let x = rr / cutoff;
    let envelope = crate::nn::radial::cutoff_polynomial(x);
    let radial_second = (1..=n_basis)
        .map(|i| {
            let frequency = i as f64 * std::f64::consts::PI / cutoff;
            let phi = (2.0 / cutoff).sqrt() * envelope * (frequency * rr).sin() / rr;
            phi.derivative(&[2]).unwrap_or(0.0)
        })
        .collect();
    EdgeSecond {
        distance,
        harmonic_hessian,
        radial_second,
    }
}

/// The radial MLP's `∂/∂r` chain for every edge from the Bessel derivatives.
fn radial_chain(
    map: &Mlp,
    parameters: &[f64],
    cache: &MlpRowsCache,
    phi_prime: Vec<f64>,
) -> RadialChain {
    let mut x = phi_prime;
    let mut pre_prime = Vec::new();
    for (index, layer) in map.layers[..map.layers.len() - 1].iter().enumerate() {
        let rows = x.len() / layer.in_features;
        let mut p = vec![0.0f64; rows * layer.out_features];
        rows_times_weights_t(
            layer.weights(parameters),
            layer.out_features,
            layer.in_features,
            &x,
            &mut p,
            false,
        );
        let mut next = p.clone();
        for (value, &pre) in next.iter_mut().zip(&cache.pre[index]) {
            *value *= silu_derivative(pre);
        }
        pre_prime.push(p);
        x = next;
    }
    RadialChain {
        pre_prime,
        hidden_prime: x,
    }
}

/// The value reverse of the radial MLP for a group's edge rows: the input
/// cotangent `grad_phi` (`[row][basis]`) and every hidden layer's
/// post-activation cotangent (`[row][out]`), from the output cotangent.
struct RadialValue {
    grad_phi: Vec<f64>,
    grad_hidden: Vec<Vec<f64>>,
}

fn radial_value_reverse(
    map: &Mlp,
    parameters: &[f64],
    cache: &MlpRowsCache,
    list: &[usize],
    grad_output: &[f64],
) -> RadialValue {
    let depth = map.layers.len();
    let mut grad_hidden = vec![Vec::new(); depth - 1];
    let mut upstream = grad_output.to_vec();
    for index in (0..depth).rev() {
        let layer = &map.layers[index];
        if index + 1 < depth {
            grad_hidden[index] = upstream.clone();
            let width = layer.out_features;
            for (block, &row) in upstream.chunks_exact_mut(width).zip(list) {
                for (slot, &pre) in block
                    .iter_mut()
                    .zip(&cache.pre[index][row * width..(row + 1) * width])
                {
                    *slot *= silu_derivative(pre);
                }
            }
        }
        let mut grad_input = vec![0.0f64; list.len() * layer.in_features];
        layer.input_cotangent_seq(parameters, &upstream, &mut grad_input);
        upstream = grad_input;
    }
    RadialValue {
        grad_phi: upstream,
        grad_hidden,
    }
}

/// What [`radial_tangent_reverse`] reads.
struct RadialTangent<'a> {
    cache: &'a MlpRowsCache,
    chain: &'a RadialChain,
    value: &'a RadialValue,
    list: &'a [usize],
    /// `u · dΔ` per `[plane][row]`.
    radial_tangent: &'a [f64],
    planes: usize,
}

/// The tangent of the radial MLP's input cotangent for a plane chunk: rows
/// `[plane][row]`, from the output-cotangent tangent `d_grad_output`; every
/// hidden layer adds `σ''(p) (u·dΔ) ∂p/∂r · g_h` to `σ'(p) dg_h`.
fn radial_tangent_reverse(
    map: &Mlp,
    parameters: &[f64],
    inputs: RadialTangent<'_>,
    d_grad_output: &[f64],
    mut pre_tangents: Option<&mut Vec<Vec<f64>>>,
) -> Vec<f64> {
    let RadialTangent {
        cache,
        chain,
        value,
        list,
        radial_tangent,
        planes,
    } = inputs;
    let n = list.len();
    let depth = map.layers.len();
    if let Some(kept) = pre_tangents.as_deref_mut() {
        *kept = vec![Vec::new(); depth];
    }
    let mut upstream = d_grad_output.to_vec();
    for index in (0..depth).rev() {
        let layer = &map.layers[index];
        if index + 1 < depth {
            let width = layer.out_features;
            for q in 0..planes {
                for (row, &edge) in list.iter().enumerate() {
                    let block = &mut upstream[(q * n + row) * width..(q * n + row + 1) * width];
                    let ud = radial_tangent[q * n + row];
                    for c in 0..width {
                        let pre = cache.pre[index][edge * width + c];
                        let pre_prime = chain.pre_prime[index][edge * width + c];
                        let g_h = value.grad_hidden[index][row * width + c];
                        block[c] = silu_second_derivative(pre) * ud * pre_prime * g_h
                            + silu_derivative(pre) * block[c];
                    }
                }
            }
        }
        if let Some(kept) = pre_tangents.as_deref_mut() {
            kept[index] = upstream.clone();
        }
        let mut grad_input = vec![0.0f64; planes * n * layer.in_features];
        layer.input_cotangent_seq(parameters, &upstream, &mut grad_input);
        upstream = grad_input;
    }
    upstream
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::molecule::{Atom, Molecule};

    fn molecules() -> Vec<(&'static str, Molecule)> {
        let water = Molecule::new(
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
        .expect("water");
        let methanol = Molecule::new(
            vec![
                Atom {
                    atomic_number: 6,
                    position: [0.02, -0.03, 0.01],
                },
                Atom {
                    atomic_number: 8,
                    position: [2.69, 0.12, -0.05],
                },
                Atom {
                    atomic_number: 1,
                    position: [3.21, -1.58, 0.33],
                },
                Atom {
                    atomic_number: 1,
                    position: [-0.71, 1.93, -0.12],
                },
                Atom {
                    atomic_number: 1,
                    position: [-0.66, -1.02, 1.68],
                },
                Atom {
                    atomic_number: 1,
                    position: [-0.61, -1.01, -1.71],
                },
            ],
            0,
        )
        .expect("methanol");
        vec![("water", water), ("methanol", methanol)]
    }

    /// The forward tangents ARE the exact Jacobian columns of the atom-pair
    /// Taylor route ([`NnModel::nuclear_derivatives`]), for every raw output
    /// (atom, shell and global classes) and every Cartesian direction, on a
    /// four-layer, 32-channel, lmax 3 model with nonzero heads; plus a
    /// non-unit direction against the Jacobian's contraction. Bar (set
    /// before the run): 1e-10·(1 + |J|) per entry; non-vacuity: some
    /// Jacobian entry above 1e-6.
    #[test]
    fn output_tangents_are_the_pair_route_jacobian() {
        let architecture = Architecture {
            channels: 32,
            readout_hidden: 32,
            ..Architecture::unified()
        };
        let mut model = NnModel::with_species(architecture, &[1, 6, 8], 777).expect("model");
        let mut rng = SplitMix64::new(93);
        for tensor in model.tensor_layout() {
            if (tensor.name.starts_with("readout.") || tensor.name.starts_with("global."))
                && tensor.name.ends_with(".2.weight")
            {
                for w in &mut model.parameters[tensor.offset..tensor.offset + tensor.len] {
                    *w = 0.05 * rng.next_symmetric();
                }
            }
        }
        for (name, molecule) in molecules() {
            let n = molecule.len();
            let reference = model.nuclear_derivatives(&molecule).expect("pair route");
            let mut directions: Vec<Vec<[f64; 3]>> = (0..3 * n)
                .map(|c| {
                    let mut d = vec![[0.0; 3]; n];
                    d[c / 3][c % 3] = 1.0;
                    d
                })
                .collect();
            let mixed: Vec<[f64; 3]> = (0..n)
                .map(|_| {
                    [
                        rng.next_symmetric(),
                        rng.next_symmetric(),
                        rng.next_symmetric(),
                    ]
                })
                .collect();
            directions.push(mixed.clone());
            let tangents = model
                .output_tangents(&molecule, &directions)
                .expect("tangents");
            let mut largest = 0.0f64;
            let mut worst = 0.0f64;
            for id in reference.values.class_ids() {
                let jacobian = &reference.jacobians[id];
                for c in 0..=3 * n {
                    let actual = tangents.tangents[c].raw(id).expect("class");
                    for slot in 0..jacobian.nrows() {
                        let expected = if c < 3 * n {
                            jacobian[(slot, c)]
                        } else {
                            (0..3 * n)
                                .map(|e| jacobian[(slot, e)] * mixed[e / 3][e % 3])
                                .sum()
                        };
                        largest = largest.max(expected.abs());
                        let error = (actual[slot] - expected).abs();
                        worst = worst.max(error / (1.0 + expected.abs()));
                        assert!(
                            error <= 1e-10 * (1.0 + expected.abs()),
                            "[{name}] {id}[{slot}] direction {c}: {} vs {expected}",
                            actual[slot]
                        );
                    }
                }
            }
            eprintln!(
                "[{name}] output tangents vs pair Jacobian: max |J| {largest:.3e}, worst scaled {worst:.2e}"
            );
            assert!(largest > 1e-6, "[{name}] vacuous Jacobian ({largest:.3e})");
        }
    }

    /// The Hessian-vector products ARE the slope-contracted Hessian of the
    /// exact atom-pair Taylor route: `Σ_s μ_s ∇²x_s · v` from
    /// [`NnModel::nuclear_derivatives`], every Cartesian direction and a
    /// mixed one, on the same wide fixture as the tangent gate with random
    /// nonzero weights `μ` on every class (global ones included). Bar (set
    /// before the run): 1e-9·(1 + |ref|) per entry; non-vacuity: some entry
    /// above 1e-6.
    #[test]
    fn hessian_vector_products_are_the_pair_route_contraction() {
        let architecture = Architecture {
            channels: 32,
            readout_hidden: 32,
            ..Architecture::unified()
        };
        let mut model = NnModel::with_species(architecture, &[1, 6, 8], 777).expect("model");
        let mut rng = SplitMix64::new(93);
        for tensor in model.tensor_layout() {
            if (tensor.name.starts_with("readout.") || tensor.name.starts_with("global."))
                && tensor.name.ends_with(".2.weight")
            {
                for w in &mut model.parameters[tensor.offset..tensor.offset + tensor.len] {
                    *w = 0.05 * rng.next_symmetric();
                }
            }
        }
        for (name, molecule) in molecules() {
            let n = molecule.len();
            let reference = model.nuclear_derivatives(&molecule).expect("pair route");
            let mut weights = NnParameterShifts::zeros(n, SHELLS_PER_ATOM);
            for id in reference.values.class_ids() {
                let count = reference.values.raw(id).expect("class").len();
                weights
                    .set(id, (0..count).map(|_| rng.next_symmetric()).collect())
                    .expect("weights");
            }
            let mut directions: Vec<Vec<[f64; 3]>> = (0..3 * n)
                .map(|c| {
                    let mut d = vec![[0.0; 3]; n];
                    d[c / 3][c % 3] = 1.0;
                    d
                })
                .collect();
            let mixed: Vec<[f64; 3]> = (0..n)
                .map(|_| {
                    [
                        rng.next_symmetric(),
                        rng.next_symmetric(),
                        rng.next_symmetric(),
                    ]
                })
                .collect();
            directions.push(mixed.clone());
            let hvp = model
                .contracted_hessian_products(&molecule, &weights, &directions)
                .expect("products");
            let contracted = |a: usize, b: usize| -> f64 {
                let mut sum = 0.0;
                for id in reference.values.class_ids() {
                    for (slot, &mu) in weights.raw(id).expect("class").iter().enumerate() {
                        sum += mu * reference.hessians[id][slot][(a, b)];
                    }
                }
                sum
            };
            let mut largest = 0.0f64;
            let mut worst = 0.0f64;
            for c in 0..=3 * n {
                for a in 0..3 * n {
                    let expected = if c < 3 * n {
                        contracted(a, c)
                    } else {
                        (0..3 * n)
                            .map(|e| contracted(a, e) * mixed[e / 3][e % 3])
                            .sum()
                    };
                    let actual = hvp.products[c][a / 3][a % 3];
                    largest = largest.max(expected.abs());
                    let error = (actual - expected).abs();
                    worst = worst.max(error / (1.0 + expected.abs()));
                    assert!(
                        error <= 1e-9 * (1.0 + expected.abs()),
                        "[{name}] direction {c}, coordinate {a}: {actual} vs {expected}"
                    );
                }
            }
            eprintln!(
                "[{name}] Hessian-vector products vs pair route: max {largest:.3e}, worst scaled {worst:.2e}"
            );
            assert!(largest > 1e-6, "[{name}] vacuous products ({largest:.3e})");
        }
    }

    /// The tangent's weight gradient `∇_θ Σ_s a_s (J r)_s` IS the derivative
    /// of the ordinary weight gradient `∇_θ(aᵀx)` along `r`: a Richardson
    /// central difference of [`NnModel::backward`] over the positions, every
    /// parameter, on the wide fixture with random `a` on every class (global
    /// ones included) and a random `r`; the returned tangent IS
    /// [`NnModel::output_tangents`] bit for bit. Bar (set before the run):
    /// 1e-8 of the largest component (the difference's `O(ε⁴)` and rounding);
    /// non-vacuity: largest above 1e-6.
    #[test]
    fn tangent_weight_gradient_is_the_positional_derivative_of_the_weight_gradient() {
        let architecture = Architecture {
            channels: 32,
            readout_hidden: 32,
            ..Architecture::unified()
        };
        let mut model = NnModel::with_species(architecture, &[1, 6, 8], 777).expect("model");
        let mut rng = SplitMix64::new(93);
        for tensor in model.tensor_layout() {
            if (tensor.name.starts_with("readout.") || tensor.name.starts_with("global."))
                && tensor.name.ends_with(".2.weight")
            {
                for w in &mut model.parameters[tensor.offset..tensor.offset + tensor.len] {
                    *w = 0.05 * rng.next_symmetric();
                }
            }
        }
        for (name, molecule) in molecules() {
            let n = molecule.len();
            let values = model.predict(&molecule).expect("predict");
            let mut weights = NnParameterShifts::zeros(n, SHELLS_PER_ATOM);
            for id in values.class_ids() {
                let count = values.raw(id).expect("class").len();
                weights
                    .set(id, (0..count).map(|_| rng.next_symmetric()).collect())
                    .expect("weights");
            }
            let direction: Vec<[f64; 3]> = (0..n)
                .map(|_| {
                    [
                        rng.next_symmetric(),
                        rng.next_symmetric(),
                        rng.next_symmetric(),
                    ]
                })
                .collect();
            let mut analytic = vec![0.0f64; model.parameters.len()];
            let tangents = model
                .tangent_weight_gradient(&molecule, &weights, &direction, &mut analytic)
                .expect("tangent weight gradient");
            let plain = model
                .output_tangents(&molecule, std::slice::from_ref(&direction))
                .expect("tangents");
            for id in values.class_ids() {
                assert_eq!(
                    tangents.tangents[0].raw(id),
                    plain.tangents[0].raw(id),
                    "[{name}] {id}: the returned tangent is not the plain pass's"
                );
            }
            let at = |eps: f64| -> Vec<f64> {
                let atoms: Vec<Atom> = molecule
                    .atoms()
                    .iter()
                    .zip(&direction)
                    .map(|(atom, d)| Atom {
                        atomic_number: atom.atomic_number,
                        position: std::array::from_fn(|axis| atom.position[axis] + eps * d[axis]),
                    })
                    .collect();
                let displaced = Molecule::new(atoms, molecule.total_charge()).expect("displaced");
                let (_, cache) = model.forward(&displaced, true).expect("forward");
                let mut grad = vec![0.0f64; model.parameters.len()];
                model
                    .backward(&displaced, &cache, &weights, &mut grad)
                    .expect("backward");
                grad
            };
            let central = |eps: f64| -> Vec<f64> {
                at(eps)
                    .iter()
                    .zip(at(-eps))
                    .map(|(a, b)| (a - b) / (2.0 * eps))
                    .collect()
            };
            let (coarse, fine) = (central(1.0e-3), central(5.0e-4));
            let mut largest = 0.0f64;
            let mut worst = 0.0f64;
            for ((&value, &c), &f) in analytic.iter().zip(&coarse).zip(&fine) {
                let expected = (4.0 * f - c) / 3.0;
                largest = largest.max(expected.abs());
                worst = worst.max((value - expected).abs());
            }
            eprintln!(
                "[{name}] tangent weight gradient vs d/dr of the weight gradient: {} parameters, \
                 max {largest:.3e}, worst {worst:.3e}, scaled {:.2e}",
                analytic.len(),
                worst / largest
            );
            let mut per_tensor: Vec<(f64, f64, String)> = model
                .tensor_layout()
                .iter()
                .map(|tensor| {
                    let range = tensor.offset..tensor.offset + tensor.len;
                    let (mut error, mut size) = (0.0f64, 0.0f64);
                    for i in range {
                        let expected = (4.0 * fine[i] - coarse[i]) / 3.0;
                        error = error.max((analytic[i] - expected).abs());
                        size = size.max(expected.abs());
                    }
                    (error, size, tensor.name.clone())
                })
                .collect();
            per_tensor.sort_by(|a, b| b.0.total_cmp(&a.0));
            for (error, size, tensor) in per_tensor.iter().take(4) {
                eprintln!("[{name}]   {tensor}: worst {error:.3e} of max {size:.3e}");
            }
            assert!(largest > 1e-6, "[{name}] vacuous gradient ({largest:.3e})");
            assert!(
                worst <= 1e-8 * largest,
                "[{name}] {worst:.3e} of {largest:.3e}"
            );
        }
    }

    /// THE COST OF THE CONTRACTED ROUTE (ignored; prints only): the unified
    /// full-element model, water and caffeine with every Cartesian direction,
    /// imatinib with 24 of them (the rest extrapolated linearly in the plane
    /// count, stated as such); four-thread wall time of
    /// [`NnModel::contracted_hessian_products`] (tangents + Hessian-vector
    /// products).
    #[test]
    #[ignore = "cost probe of the contracted Hessian route; prints only"]
    fn probe_contracted_hessian() {
        use crate::molecule::CoordinateUnit;
        let mut model = NnModel::new(Architecture::unified(), 2026).expect("model");
        let mut rng = SplitMix64::new(708);
        let hidden = model.architecture.readout_hidden as f64;
        for tensor in model.tensor_layout() {
            if (tensor.name.starts_with("readout.") || tensor.name.starts_with("global."))
                && tensor.name.ends_with(".2.weight")
            {
                for w in &mut model.parameters[tensor.offset..tensor.offset + tensor.len] {
                    *w = 0.02 * rng.next_symmetric() / hidden.sqrt();
                }
            }
        }
        for (name, path, limit) in [
            ("water", "data/water.xyz", usize::MAX),
            (
                "caffeine",
                "validation/oracle/parity_cases/caffeine.xyz",
                usize::MAX,
            ),
            (
                "imatinib",
                "validation/oracle/official-v2.0.1/drug/dr47_imatinib.optimized.xyz",
                24,
            ),
        ] {
            let molecule = Molecule::from_xyz_file(path, CoordinateUnit::Angstrom).expect("xyz");
            let n = molecule.len();
            let all = 3 * n;
            let count = all.min(limit);
            let directions: Vec<Vec<[f64; 3]>> = (0..count)
                .map(|c| {
                    let mut d = vec![[0.0; 3]; n];
                    d[c / 3][c % 3] = 1.0;
                    d
                })
                .collect();
            let values = model.predict(&molecule).expect("predict");
            let mut weights = NnParameterShifts::zeros(n, SHELLS_PER_ATOM);
            for id in values.class_ids() {
                let len = values.raw(id).expect("class").len();
                weights
                    .set(id, (0..len).map(|_| rng.next_symmetric()).collect())
                    .expect("weights");
            }
            let started = std::time::Instant::now();
            let result = model
                .contracted_hessian_products(&molecule, &weights, &directions)
                .expect("products");
            let seconds = started.elapsed().as_secs_f64();
            let started = std::time::Instant::now();
            let tangents = model
                .output_tangents(&molecule, &directions)
                .expect("tangents");
            let jvp = started.elapsed().as_secs_f64();
            std::hint::black_box((&result, &tangents));
            println!(
                "CONTRACTED_HESSIAN {name} ({n} atoms): {count} of {all} directions in {seconds:.3} s \
                 (tangents alone {jvp:.3} s); all {all} -> about {:.2} s (linear in directions{})",
                seconds * all as f64 / count as f64,
                if count < all {
                    ", extrapolated"
                } else {
                    ", measured"
                }
            );
        }
    }
}
