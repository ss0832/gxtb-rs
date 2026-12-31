// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Full nuclear derivatives of every NN output, at fixed cell and weights.
//! Six-variable Taylor jets differentiate one atom pair at a time. This keeps
//! intermediate storage independent of 3N; the returned tensors are dense.
//! These are parameter-output derivatives, not the SCF energy Hessian.

use std::collections::BTreeMap;

use rayon::prelude::*;

use super::*;
use crate::jet::Jet;
use crate::matrix::Matrix;

type J = Jet<6, 2, 28>;

const SECOND_PAIRS: [[usize; 2]; 28] = {
    let mut pairs = [[0; 2]; 28];
    let mut i = 7;
    while i < 28 {
        let mut count = 0;
        let mut axis = 0;
        while axis < 6 {
            let mut power = 0;
            while power < J::MULTI_INDEX[i][axis] {
                pairs[i][count] = 1 + axis;
                count += 1;
                power += 1;
            }
            axis += 1;
        }
        i += 1;
    }
    pairs
};

/// Dense second-order product, in the generic Jet convolution's term order.
/// NN activations have dense coefficients: scanning sparse supports for every
/// channel costs more than the three/four terms of each second coefficient.
#[inline]
fn product(a: J, b: J) -> J {
    let (a, b) = (a.taylor_coefficients(), b.taylor_coefficients());
    let mut c = [0.0; 28];
    c[0] = a[0] * b[0];
    for i in 1..7 {
        c[i] = a[0] * b[i] + a[i] * b[0];
    }
    for i in 7..28 {
        let [x, y] = SECOND_PAIRS[i];
        let mut v = a[0] * b[i] + a[x] * b[y];
        if x != y {
            v += a[y] * b[x];
        }
        c[i] = v + a[i] * b[0];
    }
    J::from_taylor(c)
}

#[inline]
fn silu_second(x: J) -> J {
    let a = x.taylor_coefficients();
    let value = a[0];
    let s = if value >= 0.0 {
        1.0 / (1.0 + crate::nn::simd::exp(-value))
    } else {
        let e = crate::nn::simd::exp(value);
        e / (1.0 + e)
    };
    let first = s * (1.0 + value * (1.0 - s));
    let second = s * (1.0 - s) * (2.0 + value * (1.0 - 2.0 * s));
    let mut c = [0.0; 28];
    c[0] = crate::nn::layers::silu(value);
    for i in 1..7 {
        c[i] = first * a[i];
    }
    for i in 7..28 {
        let [u, v] = SECOND_PAIRS[i];
        c[i] = first * a[i] + second * a[u] * a[v] * if u == v { 0.5 } else { 1.0 };
    }
    J::from_taylor(c)
}

/// Derivatives of all raw network outputs with respect to positions in bohr.
#[derive(Clone, Debug)]
pub struct NuclearOutputDerivatives {
    pub values: NnParameterShifts,
    /// Per class: rows are output slots, columns are Cartesian coordinates.
    pub jacobians: BTreeMap<&'static str, Matrix>,
    /// Per class and output slot: a complete 3N x 3N Hessian.
    pub hessians: BTreeMap<&'static str, Vec<Matrix>>,
}

impl NuclearOutputDerivatives {
    /// Apply B(x) to every output, including B'' x_R x_R^T.
    /// For multiplicative classes these are the LOG shifts, not exp(B).
    pub fn bounded(&self) -> Result<Self> {
        use crate::nn::bound::{
            bounded_shift, bounded_shift_derivative, bounded_shift_second_derivative,
        };
        let mut result = self.clone();
        for id in self.values.class_ids() {
            let bound = crate::nn::registry::class(id)?.bound;
            let raw = self.values.raw(id).expect("class");
            result
                .values
                .set(id, raw.iter().map(|&x| bounded_shift(x, bound)).collect())?;
            for (slot, &x) in raw.iter().enumerate() {
                let d = bounded_shift_derivative(x, bound);
                let dd = bounded_shift_second_derivative(x, bound);
                let jac = &self.jacobians[id];
                for a in 0..jac.ncols() {
                    result.jacobians.get_mut(id).expect("class")[(slot, a)] = d * jac[(slot, a)];
                    for b in 0..jac.ncols() {
                        result.hessians.get_mut(id).expect("class")[slot][(a, b)] = d * self
                            .hessians[id][slot][(a, b)]
                            + dd * jac[(slot, a)] * jac[(slot, b)];
                    }
                }
            }
        }
        Ok(result)
    }
}

impl NnModel {
    /// Analytic Jacobians and all 3N x 3N second derivatives of every raw
    /// atom/shell output and every GLOBAL output (whose pooled input makes
    /// its Hessian dense). No coordinate differences, directional-only result,
    /// or Hessian-vector approximation. Periodic translations are held fixed.
    /// Storage is O(number_of_output_slots * (3N)^2).
    pub fn nuclear_derivatives(&self, molecule: &Molecule) -> Result<NuclearOutputDerivatives> {
        let n = molecule.len();
        let ndof = 3 * n;
        let values = self.predict(molecule)?;
        let mut jacobians = BTreeMap::new();
        let mut hessians = BTreeMap::new();
        for id in values.class_ids() {
            let id = crate::nn::registry::class(id)?.id;
            let count = values.raw(id).expect("class").len();
            jacobians.insert(id, Matrix::zeros(count, ndof));
            hessians.insert(id, vec![Matrix::zeros(ndof, ndof); count]);
        }
        let basis = BesselBasis::new(self.architecture.radial_basis, self.architecture.cutoff);
        let edges = self.build_edges(molecule, &basis)?;
        let width = self.readout_width();
        let global_active = self.global_heads_active(molecule);
        // The coordinate-independent half of every layer's symmetric
        // product, formed once for all pairs (wide models).
        let products = self.jet_products(molecule);
        // Likewise every edge's radial rows in its distance (the same in
        // every pass: the seeds move the distance Jet, not its value).
        let radial_rows = self.radial_taylor_rows(molecule, &edges);
        // All outputs are translation invariant. Seed N-1 atoms, then
        // reconstruct the final atom's rows/columns from the exact acoustic
        // sum rule. The returned tensor still contains every 3N direction.
        let independent = n.saturating_sub(1);
        // An off-diagonal pair's Jet carries both atoms' diagonal blocks too
        // (its variables 0..3 and 3..6 among themselves), with the same
        // coefficients a diagonal pass computes: every Taylor coefficient is
        // formed from the value and its own index's lower coefficients only.
        // So a diagonal pass runs only for a single independent atom; atom `a`
        // reads its Jacobian and diagonal block from pair `(a, a + 1)`, the
        // last one from `(a − 1, a)`. `(N−1)(N−2)/2` passes instead of
        // `N(N−1)/2` (water 1 instead of 3).
        let pairs: Vec<_> = if independent == 1 {
            vec![(0, 0)]
        } else {
            (0..independent)
                .flat_map(|a| (a + 1..independent).map(move |b| (a, b)))
                .collect()
        };
        // Bound in-flight feature storage to one pair per worker.
        for chunk in pairs.chunks(rayon::current_num_threads().max(1)) {
            let blocks: Vec<_> = chunk
                .par_iter()
                .map(|&(a, b)| -> Result<_> {
                    let positions: Vec<[J; 3]> = molecule
                        .atoms()
                        .iter()
                        .enumerate()
                        .map(|(i, atom)| {
                            std::array::from_fn(|axis| {
                                let mut seed = [0.0; 6];
                                if i == a {
                                    seed[axis] = 1.0;
                                }
                                if b != a && i == b {
                                    seed[3 + axis] = 1.0;
                                }
                                J::seeded(atom.position[axis], &seed)
                            })
                        })
                        .collect();
                    let (raw, scalars) = self.coordinate_forward(
                        molecule,
                        &positions,
                        &edges,
                        &products,
                        radial_rows.as_deref(),
                    )?;
                    Ok((a, b, raw, scalars))
                })
                .collect::<Result<_>>()?;
            for (a, b, raw, scalars) in blocks {
                // `(atom, first Jet variable)` of every atom whose Jacobian
                // and diagonal block this pass owns, then the block pairs
                // `(row atom, row variable, column atom, column variable)`.
                let mut owned: Vec<(usize, usize)> = Vec::with_capacity(2);
                if a == b || b == a + 1 {
                    owned.push((a, 0));
                }
                if a != b && b == a + 1 && b + 1 == independent {
                    owned.push((b, 3));
                }
                let mut block_pairs: Vec<(usize, usize, usize, usize)> =
                    owned.iter().map(|&(atom, v)| (atom, v, atom, v)).collect();
                if a != b {
                    block_pairs.push((a, 0, b, 3));
                }
                // Writes one output's pair block, and the Jacobian columns and
                // diagonal blocks this pass owns, after checking its value.
                let mut record = |id: &'static str, slot: usize, jet: J| -> Result<()> {
                    let original = values.raw(id).expect("class")[slot];
                    if !jet.value().is_finite()
                        || (jet.value() - original).abs() > 1e-11 * (1.0 + original.abs())
                    {
                        return Err(GxtbError::InvalidInput(format!(
                            "NN coordinate jet value drift in {id}[{slot}]: {} vs {original}",
                            jet.value()
                        )));
                    }
                    for &(atom, v) in &owned {
                        for x in 0..3 {
                            let mut alpha = [0; 6];
                            alpha[v + x] = 1;
                            jacobians.get_mut(id).unwrap()[(slot, 3 * atom + x)] =
                                jet.derivative(&alpha).unwrap();
                        }
                    }
                    for &(row, u, column, v) in &block_pairs {
                        for x in 0..3 {
                            for y in 0..3 {
                                let mut alpha = [0; 6];
                                alpha[u + x] += 1;
                                alpha[v + y] += 1;
                                let derivative = jet.derivative(&alpha).unwrap();
                                if !derivative.is_finite() {
                                    return Err(GxtbError::InvalidInput(format!(
                                        "non-finite NN Hessian in {id}[{slot}]"
                                    )));
                                }
                                let h = &mut hessians.get_mut(id).unwrap()[slot];
                                h[(3 * row + x, 3 * column + y)] = derivative;
                                h[(3 * column + y, 3 * row + x)] = derivative;
                            }
                        }
                    }
                    Ok(())
                };
                for atom in 0..n {
                    let mut cursor = 0;
                    for (id, _, count) in &self.outputs {
                        for offset in 0..*count {
                            record(
                                id,
                                atom * count + offset,
                                raw[atom * width + cursor + offset],
                            )?;
                        }
                        cursor += count;
                    }
                }
                if global_active {
                    // `(Q, M)` are constants; the pooled sum carries every
                    // atom's coordinates, so each pair fills its block.
                    let k = self.architecture.channels;
                    let mut input = vec![J::constant(0.0); GLOBAL_CONTEXT + k];
                    input[0] = J::constant(f64::from(molecule.total_charge()));
                    input[1] = J::constant(f64::from(molecule.spin_multiplicity()));
                    for atom in scalars.chunks_exact(k) {
                        for (slot, &value) in input[GLOBAL_CONTEXT..].iter_mut().zip(atom) {
                            *slot += value;
                        }
                    }
                    let mut head = 0;
                    for (id, slots) in &self.global_outputs {
                        for slot in 0..*slots {
                            let jet = mlp(&self.global_heads[head], &self.parameters, &input)[0];
                            record(id, slot, jet)?;
                            head += 1;
                        }
                    }
                }
            }
        }
        if n > 0 {
            let last = 3 * (n - 1);
            for id in values.class_ids() {
                let jac = jacobians.get_mut(id).unwrap();
                for slot in 0..jac.nrows() {
                    for axis in 0..3 {
                        jac[(slot, last + axis)] = -(0..independent)
                            .map(|i| jac[(slot, 3 * i + axis)])
                            .sum::<f64>();
                    }
                    let h = &mut hessians.get_mut(id).unwrap()[slot];
                    for a in 0..last {
                        for axis in 0..3 {
                            let v = -(0..independent).map(|i| h[(a, 3 * i + axis)]).sum::<f64>();
                            h[(a, last + axis)] = v;
                            h[(last + axis, a)] = v;
                        }
                    }
                    for x in 0..3 {
                        for y in 0..3 {
                            h[(last + x, last + y)] = -(0..independent)
                                .map(|i| h[(3 * i + x, last + y)])
                                .sum::<f64>();
                        }
                    }
                }
            }
        }
        Ok(NuclearOutputDerivatives {
            values,
            jacobians,
            hessians,
        })
    }

    // The value-slot and independent reverse-VJP gates pin this forward Jet
    // implementation to the production network, including legacy readouts.
    // Returns the per-atom raw outputs and the last layer's scalars
    // `[atom][channel]` (the global heads' pooled input).
    fn coordinate_forward(
        &self,
        molecule: &Molecule,
        positions: &[[J; 3]],
        edges: &[Edge],
        products: &[JetProduct],
        radial_rows: Option<&[Vec<[Vec<f64>; 3]>]>,
    ) -> Result<(Vec<J>, Vec<J>)> {
        let atoms = molecule.len();
        let k = self.architecture.channels;
        let components = self.architecture.components();
        let zero = J::constant(0.0);
        let slots: Vec<_> = molecule
            .atoms()
            .iter()
            .map(|a| self.slot_of(a.atomic_number))
            .collect();
        let mut features = vec![zero; atoms * k];
        for (atom, &slot) in slots.iter().enumerate() {
            for c in 0..k {
                features[atom * k + c] =
                    J::constant(self.parameters[self.embedding_offset + slot * k + c]);
            }
        }
        let mut edge_features = Vec::with_capacity(edges.len());
        for edge in edges {
            let delta: [J; 3] = std::array::from_fn(|axis| {
                positions[edge.source][axis] + edge.shift.map_or(0.0, |t| t[axis])
                    - positions[edge.target][axis]
            });
            let r = (delta[0] * delta[0] + delta[1] * delta[1] + delta[2] * delta[2]).sqrt();
            if r.value() <= 1e-12 {
                return Err(GxtbError::InvalidInput("NN second derivatives require separations above the radial safety clamp (1e-12 bohr)".into()));
            }
            let x = r / self.architecture.cutoff;
            let envelope = crate::nn::radial::cutoff_polynomial(x);
            let radial: Vec<_> = (1..=if k < 32 {
                self.architecture.radial_basis
            } else {
                0
            })
                .map(|i| {
                    let frequency = i as f64 * std::f64::consts::PI / self.architecture.cutoff;
                    let bare = (frequency * r).sin() / r;
                    (2.0 / self.architecture.cutoff).sqrt() * envelope * bare
                })
                .collect();
            edge_features.push((
                r,
                radial,
                harmonics(
                    [delta[0] / r, delta[1] / r, delta[2] / r],
                    self.architecture.lmax,
                ).into_iter().map(|value| value * envelope).collect::<Vec<_>>(),
            ));
        }
        let width = self.readout_width();
        let mut raw = vec![zero; atoms * width];
        let target_ranges = edge_ranges_by_target(edges, atoms)?;
        for (layer_index, layer) in self.interactions.iter().enumerate() {
            let ic = component_count(layer.input_lmax);
            let oc = component_count(layer.output_lmax);
            let lift_scope = crate::profiler::profile_scope("nn.hessian.pass.lift");
            let lifted = mix_jet_channels(&layer.up, &self.parameters, &features, atoms, ic, k);
            drop(lift_scope);
            let edge_scope = crate::profiler::profile_scope("nn.hessian.pass.edges");
            let mut a = vec![zero; atoms * components * k];
            if k >= 32 {
                // One target atom per task (the edges are target-major), each
                // adding its edges in edge order into its own block; a pass
                // then uses the whole pool even when there are fewer atom
                // pairs than workers (small molecules).
                let groups = EdgeGroups::new(layer, &self.cg);
                a.par_chunks_mut(components * k)
                    .zip(target_ranges.par_iter())
                    .for_each(|(block, range)| {
                        for (offset, (edge, (distance, _, angular))) in edges[range.clone()]
                            .iter()
                            .zip(&edge_features[range.clone()])
                            .enumerate()
                        {
                            let started =
                                crate::profiler::profile_enabled().then(std::time::Instant::now);
                            let computed;
                            let radial = match radial_rows {
                                Some(rows) => &rows[layer_index][range.start + offset],
                                None => {
                                    computed = radial_distance_taylor(
                                        &layer.radial,
                                        &self.parameters,
                                        distance.value(),
                                        self.architecture.radial_basis,
                                        self.architecture.cutoff,
                                    );
                                    &computed
                                }
                            };
                            if let Some(started) = started {
                                crate::profiler::record_batch(
                                    "nn.hessian.pass.edges.radial",
                                    1,
                                    started.elapsed(),
                                );
                            }
                            jet_edge(
                                &groups,
                                radial,
                                *distance,
                                angular,
                                &lifted[edge.source * ic * k..(edge.source + 1) * ic * k],
                                k,
                                block,
                            );
                        }
                    });
            } else {
                for (edge, (_, radial, angular)) in edges.iter().zip(&edge_features) {
                    let weights = mlp(&layer.radial, &self.parameters, radial);
                    for (p, &pi) in layer.paths.iter().enumerate() {
                        let path = &self.cg.paths()[pi];
                        for entry in &path.entries {
                            // Do not skip a zero VALUE: its derivatives need not vanish.
                            let coefficient = layer.path_scales[p]
                                * entry.value
                                * angular[degree_offset(path.l2) + entry.m2];
                            let source = (edge.source * ic + degree_offset(path.l1) + entry.m1) * k;
                            let target =
                                (edge.target * components + degree_offset(path.l3) + entry.m3) * k;
                            for c in 0..k {
                                a[target + c] += product(
                                    product(coefficient, weights[p * k + c]),
                                    lifted[source + c],
                                );
                            }
                        }
                    }
                }
            }
            drop(edge_scope);
            let mix_scope = crate::profiler::profile_scope("nn.hessian.pass.mix_a");
            let mixed =
                mix_jet_channels(&layer.a_linear, &self.parameters, &a, atoms, components, k);
            drop(mix_scope);
            let product_scope = crate::profiler::profile_scope("nn.hessian.pass.product");
            let mut messages = vec![zero; atoms * oc * k];
            if let Some(product) = products.get(layer_index) {
                messages
                    .par_chunks_mut(oc * k)
                    .zip(mixed.par_chunks(components * k))
                    .zip(slots.par_iter())
                    .for_each(|((block, atom_mixed), slot)| {
                        jet_contract(
                            &layer.plan,
                            product,
                            &product.weights[slot],
                            atom_mixed,
                            k,
                            block,
                        );
                    });
            } else {
                for (atom, &slot) in slots.iter().enumerate() {
                    let row = layer.product_offset + slot * layer.product.basis_count() * k;
                    for (contraction, &base) in
                        layer.product.contractions.iter().zip(&layer.product_bases)
                    {
                        let monomials = monomial_jets(
                            &contraction.monomials,
                            contraction.order,
                            &mixed[atom * components * k..(atom + 1) * components * k],
                            k,
                        );
                        for entry in &contraction.entries {
                            let target =
                                (atom * oc + degree_offset(contraction.degree) + entry.m) * k;
                            for c in 0..k {
                                messages[target + c] += entry.value
                                    * self.parameters[row + (base + entry.eta) * k + c]
                                    * monomials[entry.monomial * k + c];
                            }
                        }
                    }
                }
            }
            drop(product_scope);
            let mix_scope = crate::profiler::profile_scope("nn.hessian.pass.mix_m");
            let mut next =
                mix_jet_channels(&layer.m_linear, &self.parameters, &messages, atoms, oc, k);
            drop(mix_scope);
            let readout_scope = crate::profiler::profile_scope("nn.hessian.pass.skip_readout");
            // Skip and readout: one atom per task (disjoint rows of `next`
            // and `raw`), the heads of an atom in parallel too.
            let features_in = &features;
            next.par_chunks_mut(oc * k)
                .zip(raw.par_chunks_mut(width))
                .enumerate()
                .for_each(|(atom, (next_atom, out))| {
                    if let Some((offset, degrees)) = layer.skip {
                        for c in 0..component_count(degrees - 1) {
                            let matrix = offset + ((slots[atom] * degrees + degree_of(c)) * k) * k;
                            let mut projected = vec![zero; k];
                            linear(
                                &Linear::without_bias(k, k, matrix),
                                &self.parameters,
                                &features_in[(atom * ic + c) * k..][..k],
                                &mut projected,
                            );
                            for (target, value) in next_atom[c * k..][..k].iter_mut().zip(projected)
                            {
                                *target += value;
                            }
                        }
                    }
                    let scalars = &next_atom[..k];
                    match &layer.readout {
                        Readout::None => {}
                        Readout::Heads(heads) => {
                            out.par_iter_mut()
                                .zip(heads.par_iter())
                                .for_each(|(target, h)| {
                                    *target = mlp(h, &self.parameters, scalars)[0];
                                });
                        }
                        Readout::Linear(map) => {
                            let mut v = vec![zero; width];
                            linear(map, &self.parameters, scalars, &mut v);
                            for (a, b) in out.iter_mut().zip(v) {
                                *a += b;
                            }
                        }
                        Readout::Mlp(map) => {
                            for (a, b) in out.iter_mut().zip(mlp(map, &self.parameters, scalars)) {
                                *a += b;
                            }
                        }
                    }
                });
            drop(readout_scope);
            features = next;
        }
        for atom in self.uncovered_atoms(molecule) {
            raw[atom * width..(atom + 1) * width].fill(zero);
        }
        Ok((raw, features))
    }
}

/// Largest radial-row cache [`NnModel::nuclear_derivatives`] keeps (bytes);
/// above it every pass recomputes its rows (the same values).
const RADIAL_ROWS_LIMIT: usize = 1 << 30;

impl NnModel {
    /// Every layer's radial rows `(value, d/dr, d²/dr²/2)` of every edge, at
    /// the edge's `f64` distance formed exactly as the coordinate pass forms
    /// its value (`(r_s + T) − r_t`, then the Euclidean norm), so each row is
    /// bit-identical to the pass's own [`radial_distance_taylor`]. `None` for
    /// the narrow widths (their passes run the radial MLP on the Jet) and when
    /// the cache would exceed [`RADIAL_ROWS_LIMIT`].
    fn radial_taylor_rows(
        &self,
        molecule: &Molecule,
        edges: &[Edge],
    ) -> Option<Vec<Vec<[Vec<f64>; 3]>>> {
        if self.architecture.channels < 32 {
            return None;
        }
        let bytes: usize = self
            .interactions
            .iter()
            .map(|layer| edges.len() * 3 * layer.radial.out_features() * 8)
            .sum();
        if bytes > RADIAL_ROWS_LIMIT {
            return None;
        }
        let atoms = molecule.atoms();
        let distances: Vec<f64> = edges
            .iter()
            .map(|edge| {
                let delta: [f64; 3] = std::array::from_fn(|axis| {
                    atoms[edge.source].position[axis] + edge.shift.map_or(0.0, |t| t[axis])
                        - atoms[edge.target].position[axis]
                });
                (delta[0] * delta[0] + delta[1] * delta[1] + delta[2] * delta[2]).sqrt()
            })
            .collect();
        Some(
            self.interactions
                .iter()
                .map(|layer| {
                    distances
                        .par_iter()
                        .map(|&r| {
                            radial_distance_taylor(
                                &layer.radial,
                                &self.parameters,
                                r,
                                self.architecture.radial_basis,
                                self.architecture.cutoff,
                            )
                        })
                        .collect()
                })
                .collect(),
        )
    }

    /// Every layer's [`JetProduct`] for the species of `molecule` (wide
    /// models; EMPTY for the narrow legacy widths, which keep the
    /// per-contraction evaluation).
    fn jet_products(&self, molecule: &Molecule) -> Vec<JetProduct> {
        let k = self.architecture.channels;
        if k < 32 {
            return Vec::new();
        }
        let slots: std::collections::BTreeSet<usize> = molecule
            .atoms()
            .iter()
            .map(|atom| self.slot_of(atom.atomic_number))
            .collect();
        self.interactions
            .iter()
            .map(|layer| {
                let basis_total = layer.product.basis_count();
                let mut product =
                    JetProduct::new(&layer.product, &layer.plan, &layer.product_bases);
                for &slot in &slots {
                    let row = layer.product_offset + slot * basis_total * k;
                    let weights =
                        product.precontract(&self.parameters[row..row + basis_total * k], k);
                    product.weights.insert(slot, weights);
                }
                product
            })
            .collect()
    }
}

/// The coordinate-independent half of one layer's symmetric product on the
/// coordinate Jets (wide models): every distinct `(output component t,
/// planned monomial τ)` pair its entries couple, with the species weights
/// PRECONTRACTED, `W̃_{z,(t,τ)} = Σ_η U_{η,t,τ} W_{z,η}` — one `faer`
/// product per (layer, species) and call, shared by every atom pair. The
/// sweep then adds `W̃ · τ` per pair (unified shape, per layer: 1555 pairs
/// for 2582 entries) instead of `U · W · τ` per entry.
struct JetProduct {
    /// Per planned monomial: the `(output component, pair)` terms it feeds.
    consumers: Vec<Vec<(usize, usize)>>,
    /// `U`, `[pair][basis]` (the layer's basis blocks side by side).
    coupling: Vec<f64>,
    pairs: usize,
    basis_total: usize,
    /// Planned monomials `stored_start..stored_end` are prefixes of higher
    /// orders (orders `2..max`), kept per channel block.
    stored_start: usize,
    stored_end: usize,
    /// Per species slot of the molecule: `W̃` in blocks of [`WEIGHT_BLOCK`]
    /// channels, `[channel block][pair][channel in block]`, so a SIMD channel
    /// block reads its pairs' weights contiguously.
    weights: BTreeMap<usize, Vec<f64>>,
}

impl JetProduct {
    fn new(
        product: &crate::nn::symmetric::ProductBasis,
        plan: &crate::nn::symmetric::ProductPlan,
        bases: &[usize],
    ) -> Self {
        let basis_total = product.basis_count();
        let mut pair_of: BTreeMap<(usize, usize), usize> = BTreeMap::new();
        let mut consumers = vec![Vec::new(); plan.monomials.len()];
        let mut coupling: Vec<f64> = Vec::new();
        for ((contraction, &base), planned) in product
            .contractions
            .iter()
            .zip(bases)
            .zip(&plan.entry_monomials)
        {
            let out = degree_offset(contraction.degree);
            for (entry, &monomial) in contraction.entries.iter().zip(planned) {
                let target = out + entry.m;
                let pair = match pair_of.get(&(target, monomial)) {
                    Some(&pair) => pair,
                    None => {
                        let pair = pair_of.len();
                        pair_of.insert((target, monomial), pair);
                        consumers[monomial].push((target, pair));
                        coupling.resize((pair + 1) * basis_total, 0.0);
                        pair
                    }
                };
                coupling[pair * basis_total + base + entry.eta] += entry.value;
            }
        }
        let max_order = plan.monomials.last().map_or(0, |m| m.order);
        let stored_start = plan.monomials.iter().take_while(|m| m.order < 2).count();
        let stored_end = plan
            .monomials
            .iter()
            .take_while(|m| m.order < max_order)
            .count();
        Self {
            consumers,
            coupling,
            pairs: pair_of.len(),
            basis_total,
            stored_start,
            stored_end: stored_end.max(stored_start),
            weights: BTreeMap::new(),
        }
    }

    /// `W̃ = U W` for one species row `W` (`[basis][k]`).
    fn precontract(&self, weights: &[f64], k: usize) -> Vec<f64> {
        use faer::{Accum, MatMut, MatRef, Par};
        let mut out = vec![0.0; self.pairs * k];
        faer::linalg::matmul::matmul(
            MatMut::from_row_major_slice_mut(&mut out, self.pairs, k),
            Accum::Replace,
            MatRef::from_row_major_slice(&self.coupling, self.pairs, self.basis_total),
            MatRef::from_row_major_slice(weights, self.basis_total, k),
            1.0,
            Par::Seq,
        );
        let blocks = k.div_ceil(WEIGHT_BLOCK);
        let mut blocked = vec![0.0; blocks * self.pairs * WEIGHT_BLOCK];
        for pair in 0..self.pairs {
            for (channel, &value) in out[pair * k..(pair + 1) * k].iter().enumerate() {
                let (block, lane) = (channel / WEIGHT_BLOCK, channel % WEIGHT_BLOCK);
                blocked[(block * self.pairs + pair) * WEIGHT_BLOCK + lane] = value;
            }
        }
        blocked
    }
}

/// Channels per block of the precontracted weights' layout (the widest SIMD
/// lane count, AVX-512; narrower lanes read aligned sub-blocks).
const WEIGHT_BLOCK: usize = 8;

/// One atom's symmetric product on coordinate Jets (wide models), ADDED to
/// `messages` (`[output component][k]`; `mixed` is `[component][k]`): per
/// block of SIMD-lane channels, every planned monomial once (prefix times
/// last factor, the order-2..max prefixes kept), each feeding its
/// precontracted pairs. Channels are the lanes, the 28 Taylor coefficients
/// are 28 vectors, so the product rule is the dense second-order rule of
/// [`product`] with every multiply-add vectorized across channels.
fn jet_contract(
    plan: &crate::nn::symmetric::ProductPlan,
    product: &JetProduct,
    weights: &[f64],
    mixed: &[J],
    k: usize,
    messages: &mut [J],
) {
    crate::nn::simd::arch().dispatch(JetContract {
        plan,
        product,
        weights,
        mixed,
        k,
        messages,
    });
}

struct JetContract<'a> {
    plan: &'a crate::nn::symmetric::ProductPlan,
    product: &'a JetProduct,
    weights: &'a [f64],
    mixed: &'a [J],
    k: usize,
    messages: &'a mut [J],
}

impl pulp::WithSimd for JetContract<'_> {
    type Output = ();

    #[inline(always)]
    fn with_simd<S: pulp::Simd>(self, simd: S) -> Self::Output {
        let lanes = S::F64_LANES;
        let full = self.k - self.k % lanes;
        let components = self.mixed.len() / self.k;
        let outputs = self.messages.len() / self.k;
        let stored = self.product.stored_end - self.product.stored_start;
        let mut buffers = [
            vec![0.0; components * 28 * lanes],
            vec![0.0; stored * 28 * lanes],
            vec![0.0; outputs * 28 * lanes],
        ];
        let JetContract {
            plan,
            product,
            weights,
            mixed,
            k,
            messages,
        } = self;
        let block = JetBlock {
            plan,
            product,
            weights,
            mixed,
            k,
        };
        for start in (0..full).step_by(lanes) {
            block.run(simd, start, messages, &mut buffers);
        }
        for start in full..k {
            block.run(pulp::Scalar::new(), start, messages, &mut buffers);
        }
    }
}

/// What one channel block of [`jet_contract`] reads.
struct JetBlock<'a> {
    plan: &'a crate::nn::symmetric::ProductPlan,
    product: &'a JetProduct,
    weights: &'a [f64],
    mixed: &'a [J],
    k: usize,
}

impl JetBlock<'_> {
    /// Channels `start..start + S::F64_LANES`; `buffers` are the block's
    /// component, stored-prefix and accumulator vectors (lane-interleaved).
    #[inline(always)]
    fn run<S: pulp::Simd>(
        &self,
        simd: S,
        start: usize,
        messages: &mut [J],
        buffers: &mut [Vec<f64>; 3],
    ) {
        let lanes = S::F64_LANES;
        let k = self.k;
        let components = self.mixed.len() / k;
        let outputs = messages.len() / k;
        let pairs = self.product.pairs;
        let [soa, stored, acc] = buffers;
        let soa = &mut soa[..components * 28 * lanes];
        for component in 0..components {
            for lane in 0..lanes {
                let jet = self.mixed[component * k + start + lane].taylor_coefficients();
                for (coefficient, &value) in jet.iter().enumerate() {
                    soa[(component * 28 + coefficient) * lanes + lane] = value;
                }
            }
        }
        let acc = &mut acc[..outputs * 28 * lanes];
        acc.fill(0.0);
        let stored_len = (self.product.stored_end - self.product.stored_start) * 28 * lanes;
        {
            let (factors, _) = S::as_simd_f64s(soa);
            let (stored, _) = S::as_mut_simd_f64s(&mut stored[..stored_len]);
            let (sums, _) = S::as_mut_simd_f64s(acc);
            let stored_range = self.product.stored_start..self.product.stored_end;
            for (index, monomial) in self.plan.monomials.iter().enumerate() {
                let last = &factors[monomial.last * 28..(monomial.last + 1) * 28];
                let value: [S::f64s; 28] = match monomial.prefix {
                    None => std::array::from_fn(|c| last[c]),
                    Some(prefix) => {
                        let head = &self.plan.monomials[prefix];
                        let first = if head.order == 1 {
                            &factors[head.last * 28..(head.last + 1) * 28]
                        } else {
                            let at = prefix - self.product.stored_start;
                            &stored[at * 28..(at + 1) * 28]
                        };
                        jet_mul(simd, first, last)
                    }
                };
                if stored_range.contains(&index) {
                    let at = index - self.product.stored_start;
                    stored[at * 28..(at + 1) * 28].copy_from_slice(&value);
                }
                for &(target, pair) in &self.product.consumers[index] {
                    let at = ((start / WEIGHT_BLOCK) * pairs + pair) * WEIGHT_BLOCK
                        + start % WEIGHT_BLOCK;
                    let (weight, _) = S::as_simd_f64s(&self.weights[at..at + lanes]);
                    let weight = weight[0];
                    let sum = &mut sums[target * 28..(target + 1) * 28];
                    for (slot, &v) in sum.iter_mut().zip(&value) {
                        *slot = simd.mul_add_e_f64s(weight, v, *slot);
                    }
                }
            }
        }
        for target in 0..outputs {
            for lane in 0..lanes {
                let message = &mut messages[target * k + start + lane];
                let mut coefficients = *message.taylor_coefficients();
                for (coefficient, value) in coefficients.iter_mut().enumerate() {
                    *value += acc[(target * 28 + coefficient) * lanes + lane];
                }
                *message = J::from_taylor(coefficients);
            }
        }
    }
}

/// [`product`] on SIMD lanes: the same dense second-order rule and term
/// order, with fused multiply-adds.
#[inline(always)]
fn jet_mul<S: pulp::Simd>(simd: S, a: &[S::f64s], b: &[S::f64s]) -> [S::f64s; 28] {
    let mut c = [simd.splat_f64s(0.0); 28];
    c[0] = simd.mul_f64s(a[0], b[0]);
    for i in 1..7 {
        c[i] = simd.mul_add_e_f64s(a[i], b[0], simd.mul_f64s(a[0], b[i]));
    }
    for i in 7..28 {
        let [x, y] = SECOND_PAIRS[i];
        let mut v = simd.mul_add_e_f64s(a[x], b[y], simd.mul_f64s(a[0], b[i]));
        if x != y {
            v = simd.mul_add_e_f64s(a[y], b[x], v);
        }
        c[i] = simd.mul_add_e_f64s(a[i], b[0], v);
    }
    c
}

/// Stack every atom/m component sharing W and all 28 Taylor coefficients in
/// one product. Matrix weights are packed/read once per degree, rather than
/// separately for every component; the degrees run in parallel, each product
/// sequential inside.
fn mix_jet_channels(
    maps: &[Linear],
    weights: &[f64],
    input: &[J],
    atoms: usize,
    components: usize,
    k: usize,
) -> Vec<J> {
    let mut output = vec![J::constant(0.0); input.len()];
    if k >= 32 {
        // One task per degree (the products are sequential inside), each
        // degree's block scattered afterwards in degree order.
        let blocks: Vec<Vec<f64>> = maps
            .par_iter()
            .enumerate()
            .map(|(degree, map)| {
                degree_jet_product(map, weights, input, atoms, components, k, degree)
            })
            .collect();
        for ((degree, map), result) in maps.iter().enumerate().zip(&blocks) {
            let width = 2 * degree + 1;
            let offset = degree_offset(degree);
            let columns = atoms * width * 28;
            let biases = map.biases(weights);
            for atom in 0..atoms {
                for m in 0..width {
                    for channel in 0..k {
                        let start = channel * columns + (atom * width + m) * 28;
                        let mut coefficients = std::array::from_fn(|c| result[start + c]);
                        if map.use_bias {
                            coefficients[0] += biases[channel];
                        }
                        output[(atom * components + offset + m) * k + channel] =
                            J::from_taylor(coefficients);
                    }
                }
            }
        }
        return output;
    }
    // Narrow (legacy) widths: one component at a time.
    for (degree, map) in maps.iter().enumerate() {
        let width = 2 * degree + 1;
        let offset = degree_offset(degree);
        for atom in 0..atoms {
            for m in 0..width {
                let start = (atom * components + offset + m) * k;
                linear(
                    map,
                    weights,
                    &input[start..start + k],
                    &mut output[start..start + k],
                );
            }
        }
    }
    output
}

/// One degree's channel map on all atoms/m components and all 28 Taylor
/// coefficients: `[k][atoms · (2l+1) · 28]`, one sequential `faer` product.
fn degree_jet_product(
    map: &Linear,
    weights: &[f64],
    input: &[J],
    atoms: usize,
    components: usize,
    k: usize,
    degree: usize,
) -> Vec<f64> {
    let width = 2 * degree + 1;
    let offset = degree_offset(degree);
    let columns = atoms * width * 28;
    let mut packed = vec![0.0; k * columns];
    for atom in 0..atoms {
        for m in 0..width {
            for channel in 0..k {
                let source = &input[(atom * components + offset + m) * k + channel];
                let start = channel * columns + (atom * width + m) * 28;
                packed[start..start + 28].copy_from_slice(source.taylor_coefficients());
            }
        }
    }
    let mut result = vec![0.0; k * columns];
    use faer::{Accum, MatMut, MatRef, Par};
    faer::linalg::matmul::matmul(
        MatMut::from_row_major_slice_mut(&mut result, k, columns),
        Accum::Replace,
        MatRef::from_row_major_slice(map.weights(weights), k, k),
        MatRef::from_row_major_slice(&packed, k, columns),
        1.0,
        Par::Seq,
    );
    result
}

/// The first factor is already a complete coordinate Jet. Copy it instead
/// of multiplying all 28 coefficients by the constant unit Jet. Narrow models
/// retain their legacy evaluation order; subsequent factors keep their order.
fn monomial_jets(
    monomials: &[[usize; MAX_CORRELATION]],
    order: usize,
    mixed: &[J],
    k: usize,
) -> Vec<J> {
    let mut values = vec![J::constant(1.0); monomials.len() * k];
    for (m, indices) in monomials.iter().enumerate() {
        let first = if k >= 32 && order > 0 {
            values[m * k..(m + 1) * k]
                .copy_from_slice(&mixed[indices[0] * k..(indices[0] + 1) * k]);
            1
        } else {
            0
        };
        for &component in &indices[first..order] {
            for c in 0..k {
                values[m * k + c] = product(values[m * k + c], mixed[component * k + c]);
            }
        }
    }
    values
}

fn linear(layer: &Linear, weights: &[f64], x: &[J], y: &mut [J]) {
    let w = layer.weights(weights);
    let b = layer.biases(weights);
    if layer.in_features >= 32 && layer.out_features >= 8 {
        // A constant-weight linear map acts independently on all 28 Taylor
        // coefficients. Pack them as columns of ONE dense matrix product;
        // there is no change of Taylor/derivative normalization here.
        use faer::{Accum, MatMut, MatRef, Par};
        let packed: Vec<f64> = x
            .iter()
            .flat_map(|v| v.taylor_coefficients().iter().copied())
            .collect();
        let mut output = vec![0.0; layer.out_features * 28];
        faer::linalg::matmul::matmul(
            MatMut::from_row_major_slice_mut(&mut output, layer.out_features, 28),
            Accum::Replace,
            MatRef::from_row_major_slice(w, layer.out_features, layer.in_features),
            MatRef::from_row_major_slice(&packed, layer.in_features, 28),
            1.0,
            Par::Seq,
        );
        for (row, value) in y.iter_mut().enumerate() {
            let mut coefficients = std::array::from_fn(|i| output[row * 28 + i]);
            if layer.use_bias {
                coefficients[0] += b[row];
            }
            *value = J::from_taylor(coefficients);
        }
        return;
    }
    for (row, out) in y.iter_mut().enumerate() {
        let mut sum = J::constant(if layer.use_bias { b[row] } else { 0.0 });
        for (col, &v) in x.iter().enumerate() {
            sum += w[row * layer.in_features + col] * v;
        }
        *out = sum;
    }
}
fn mlp(map: &Mlp, weights: &[f64], x: &[J]) -> Vec<J> {
    let mut current = x.to_vec();
    for (i, layer) in map.layers.iter().enumerate() {
        let mut out = vec![J::constant(0.0); layer.out_features];
        linear(layer, weights, &current, &mut out);
        if i + 1 < map.layers.len() {
            for v in &mut out {
                *v = silu_second(*v);
            }
        }
        current = out;
    }
    current
}
/// Evaluate a radial network in its single independent variable, then apply
/// the full second-order coordinate chain rule. The second Taylor coefficient
/// is half the second derivative; mixed coordinate coefficients need twice it.
/// The reference composition of [`radial_distance_taylor`]; the wide edge
/// kernel ([`jet_edge`]) composes the same rows as `d₀ + d₁ δr + d₂ δr²`.
#[cfg(test)]
fn radial_distance_mlp(map: &Mlp, weights: &[f64], r: J, basis: usize, cutoff: f64) -> Vec<J> {
    let [d0, d1, d2] = radial_distance_taylor(map, weights, r.value(), basis, cutoff);
    let a = r.taylor_coefficients();
    (0..d0.len())
        .map(|o| {
            let mut c = [0.0; 28];
            c[0] = d0[o];
            for i in 1..7 {
                c[i] = d1[o] * a[i];
            }
            for i in 7..28 {
                let [x, y] = SECOND_PAIRS[i];
                c[i] = d1[o] * a[i] + d2[o] * a[x] * a[y] * if x == y { 1.0 } else { 2.0 };
            }
            J::from_taylor(c)
        })
        .collect()
}

/// A radial network in its one variable, the distance `r`: per output its
/// value, first and second Taylor coefficient (`f''/2`), as three `[output]`
/// rows (value-and-two-derivative columns through `faer` products).
fn radial_distance_taylor(
    map: &Mlp,
    weights: &[f64],
    r: f64,
    basis: usize,
    cutoff: f64,
) -> [Vec<f64>; 3] {
    type R = Jet<1, 2, 3>;
    let distance = R::variable(r, 0);
    let x = distance / cutoff;
    let envelope = crate::nn::radial::cutoff_polynomial(x);
    let mut current: Vec<R> = (1..=basis)
        .map(|i| {
            let frequency = i as f64 * std::f64::consts::PI / cutoff;
            (2.0 / cutoff).sqrt() * envelope * (frequency * distance).sin() / distance
        })
        .collect();
    for (i, layer) in map.layers.iter().enumerate() {
        let packed: Vec<f64> = current
            .iter()
            .flat_map(|v| v.taylor_coefficients().iter().copied())
            .collect();
        let mut out = vec![0.0; layer.out_features * 3];
        use faer::{Accum, MatMut, MatRef, Par};
        faer::linalg::matmul::matmul(
            MatMut::from_row_major_slice_mut(&mut out, layer.out_features, 3),
            Accum::Replace,
            MatRef::from_row_major_slice(
                layer.weights(weights),
                layer.out_features,
                layer.in_features,
            ),
            MatRef::from_row_major_slice(&packed, layer.in_features, 3),
            1.0,
            Par::Seq,
        );
        current = out
            .chunks_exact(3)
            .enumerate()
            .map(|(row, c)| {
                let value = c[0]
                    + if layer.use_bias {
                        layer.biases(weights)[row]
                    } else {
                        0.0
                    };
                let mut a = [value, c[1], c[2]];
                if i + 1 < map.layers.len() {
                    let sigmoid = if value >= 0.0 {
                        1.0 / (1.0 + crate::nn::simd::exp(-value))
                    } else {
                        let e = crate::nn::simd::exp(value);
                        e / (1.0 + e)
                    };
                    let first = sigmoid * (1.0 + value * (1.0 - sigmoid));
                    let second = sigmoid * (1.0 - sigmoid) * (2.0 + value * (1.0 - 2.0 * sigmoid));
                    a = [
                        crate::nn::layers::silu(value),
                        first * c[1],
                        first * c[2] + 0.5 * second * c[1] * c[1],
                    ];
                }
                R::from_taylor(a)
            })
            .collect();
    }
    std::array::from_fn(|order| {
        current
            .iter()
            .map(|v| v.taylor_coefficients()[order])
            .collect()
    })
}

/// One layer's edge-coupling entries grouped by `(path, l1 component)`: the
/// radial weight of path `p` times the source's lifted component `m1` is
/// formed once per group and read by every entry of it.
struct EdgeGroups {
    /// `(path, flat m1, [(flat m3, entry)])`.
    groups: Vec<(usize, usize, Vec<(usize, usize)>)>,
    /// Per entry: `(flat m2, path scale · Gaunt value)`.
    entries: Vec<(usize, f64)>,
}

impl EdgeGroups {
    fn new(layer: &InteractionLayer, cg: &crate::nn::clebsch::CgTable) -> Self {
        let mut index: BTreeMap<(usize, usize), usize> = BTreeMap::new();
        let mut groups: Vec<(usize, usize, Vec<(usize, usize)>)> = Vec::new();
        let mut entries = Vec::new();
        for (p, &path_index) in layer.paths.iter().enumerate() {
            let path = &cg.paths()[path_index];
            for entry in &path.entries {
                let m1 = degree_offset(path.l1) + entry.m1;
                let group = *index.entry((p, m1)).or_insert_with(|| {
                    groups.push((p, m1, Vec::new()));
                    groups.len() - 1
                });
                groups[group]
                    .2
                    .push((degree_offset(path.l3) + entry.m3, entries.len()));
                entries.push((
                    degree_offset(path.l2) + entry.m2,
                    layer.path_scales[p] * entry.value,
                ));
            }
        }
        Self { groups, entries }
    }
}

/// One edge's messages on coordinate Jets (wide models), ADDED to the
/// target's A block `a` (`[component][k]`; `lifted` is the source's
/// `[component][k]`): per block of SIMD-lane channels,
/// `A_{m3} += (s·Y_{m2}) ⊗ (w_p ⊗ h̃_{m1})` over the entries, where the radial
/// weight `w_p = d₀ + d₁ δr + d₂ δr²` (`δr = r − r₀`, the distance Jet's
/// derivative part) makes `w_p ⊗ h̃ = d₀ h̃ + d₁ (δr ⊗ h̃) + d₂ (δr² ⊗ h̃)` —
/// the two products per source component are shared by every path, and
/// each `(p, m1)` group's product is shared by its entries.
fn jet_edge(
    groups: &EdgeGroups,
    radial: &[Vec<f64>; 3],
    distance: J,
    angular: &[J],
    lifted: &[J],
    k: usize,
    a: &mut [J],
) {
    let mut delta = *distance.taylor_coefficients();
    delta[0] = 0.0;
    let delta = J::from_taylor(delta);
    let squared = product(delta, delta);
    let coefficients: Vec<[f64; 28]> = groups
        .entries
        .iter()
        .map(|&(m2, scale)| *(scale * angular[m2]).taylor_coefficients())
        .collect();
    crate::nn::simd::arch().dispatch(JetEdge {
        groups,
        coefficients: &coefficients,
        radial,
        delta: [*delta.taylor_coefficients(), *squared.taylor_coefficients()],
        lifted,
        k,
        a,
    });
}

struct JetEdge<'a> {
    groups: &'a EdgeGroups,
    coefficients: &'a [[f64; 28]],
    radial: &'a [Vec<f64>; 3],
    delta: [[f64; 28]; 2],
    lifted: &'a [J],
    k: usize,
    a: &'a mut [J],
}

impl pulp::WithSimd for JetEdge<'_> {
    type Output = ();

    #[inline(always)]
    fn with_simd<S: pulp::Simd>(self, simd: S) -> Self::Output {
        let lanes = S::F64_LANES;
        let full = self.k - self.k % lanes;
        let inputs = self.lifted.len() / self.k;
        let outputs = self.a.len() / self.k;
        let mut buffers = [
            vec![0.0; 3 * inputs * 28 * lanes],
            vec![0.0; outputs * 28 * lanes],
        ];
        let JetEdge {
            groups,
            coefficients,
            radial,
            delta,
            lifted,
            k,
            a,
        } = self;
        let block = EdgeBlock {
            groups,
            coefficients,
            radial,
            delta,
            lifted,
            k,
        };
        for start in (0..full).step_by(lanes) {
            block.run(simd, start, a, &mut buffers);
        }
        for start in full..k {
            block.run(pulp::Scalar::new(), start, a, &mut buffers);
        }
    }
}

/// What one channel block of [`jet_edge`] reads.
struct EdgeBlock<'a> {
    groups: &'a EdgeGroups,
    coefficients: &'a [[f64; 28]],
    radial: &'a [Vec<f64>; 3],
    delta: [[f64; 28]; 2],
    lifted: &'a [J],
    k: usize,
}

impl EdgeBlock<'_> {
    /// Channels `start..start + S::F64_LANES`; `buffers` hold the source's
    /// `h̃, δr ⊗ h̃, δr² ⊗ h̃` and the target accumulator (lane-interleaved).
    #[inline(always)]
    fn run<S: pulp::Simd>(&self, simd: S, start: usize, a: &mut [J], buffers: &mut [Vec<f64>; 2]) {
        let lanes = S::F64_LANES;
        let k = self.k;
        let inputs = self.lifted.len() / k;
        let outputs = a.len() / k;
        let [sources, acc] = buffers;
        let sources = &mut sources[..3 * inputs * 28 * lanes];
        for component in 0..inputs {
            for lane in 0..lanes {
                let jet = self.lifted[component * k + start + lane].taylor_coefficients();
                for (coefficient, &value) in jet.iter().enumerate() {
                    sources[(component * 28 + coefficient) * lanes + lane] = value;
                }
            }
        }
        let acc = &mut acc[..outputs * 28 * lanes];
        acc.fill(0.0);
        {
            let (sources, _) = S::as_mut_simd_f64s(sources);
            let (plain, shifted) = sources.split_at_mut(inputs * 28);
            let (once, twice) = shifted.split_at_mut(inputs * 28);
            let splat =
                |c: &[f64; 28]| -> [S::f64s; 28] { std::array::from_fn(|i| simd.splat_f64s(c[i])) };
            let (delta, squared) = (splat(&self.delta[0]), splat(&self.delta[1]));
            for component in 0..inputs {
                let h = &plain[component * 28..(component + 1) * 28];
                once[component * 28..(component + 1) * 28]
                    .copy_from_slice(&jet_mul(simd, &delta, h));
                twice[component * 28..(component + 1) * 28]
                    .copy_from_slice(&jet_mul(simd, &squared, h));
            }
            let (sums, _) = S::as_mut_simd_f64s(acc);
            for (path, m1, members) in &self.groups.groups {
                let row = path * k + start;
                let load =
                    |order: usize| S::as_simd_f64s(&self.radial[order][row..row + lanes]).0[0];
                let (d0, d1, d2) = (load(0), load(1), load(2));
                let at = m1 * 28;
                let product: [S::f64s; 28] = std::array::from_fn(|i| {
                    simd.mul_add_e_f64s(
                        d2,
                        twice[at + i],
                        simd.mul_add_e_f64s(d1, once[at + i], simd.mul_f64s(d0, plain[at + i])),
                    )
                });
                for &(m3, entry) in members {
                    jet_mul_add_scalar(
                        simd,
                        &self.coefficients[entry],
                        &product,
                        &mut sums[m3 * 28..(m3 + 1) * 28],
                    );
                }
            }
        }
        for target in 0..outputs {
            for lane in 0..lanes {
                let slot = &mut a[target * k + start + lane];
                let mut coefficients = *slot.taylor_coefficients();
                for (coefficient, value) in coefficients.iter_mut().enumerate() {
                    *value += acc[(target * 28 + coefficient) * lanes + lane];
                }
                *slot = J::from_taylor(coefficients);
            }
        }
    }
}

/// `sum += a ⊗ b` for a lane-constant Jet `a`, in [`product`]'s term order.
#[inline(always)]
fn jet_mul_add_scalar<S: pulp::Simd>(
    simd: S,
    a: &[f64; 28],
    b: &[S::f64s; 28],
    sum: &mut [S::f64s],
) {
    let s = |i: usize| simd.splat_f64s(a[i]);
    sum[0] = simd.mul_add_e_f64s(s(0), b[0], sum[0]);
    for i in 1..7 {
        sum[i] = simd.mul_add_e_f64s(s(i), b[0], simd.mul_add_e_f64s(s(0), b[i], sum[i]));
    }
    for i in 7..28 {
        let [x, y] = SECOND_PAIRS[i];
        let mut v = simd.mul_add_e_f64s(s(x), b[y], simd.mul_add_e_f64s(s(0), b[i], sum[i]));
        if x != y {
            v = simd.mul_add_e_f64s(s(y), b[x], v);
        }
        sum[i] = simd.mul_add_e_f64s(s(i), b[0], v);
    }
}

/// The real harmonics of the production convention on any Taylor Jet of the
/// unit vector (the coordinate passes, and `∇²Y` of the Hessian-vector
/// products on a three-variable Jet).
pub(super) fn harmonics<const D: usize, const N: usize>(
    u: [Jet<D, 2, N>; 3],
    lmax: usize,
) -> Vec<Jet<D, 2, N>> {
    use std::f64::consts::PI;
    let (x, y, z) = (u[0], u[1], u[2]);
    let mut out = vec![Jet::<D, 2, N>::constant(0.0); component_count(lmax)];
    out[0] = Jet::<D, 2, N>::constant((1.0 / (4.0 * PI)).sqrt());
    if lmax == 0 {
        return out;
    }
    let c1 = (3.0 / (4.0 * PI)).sqrt();
    out[1] = c1 * y;
    out[2] = c1 * z;
    out[3] = c1 * x;
    if lmax == 1 {
        return out;
    }
    let c2 = (15.0 / (4.0 * PI)).sqrt();
    out[4] = c2 * x * y;
    out[5] = c2 * y * z;
    out[6] = (5.0 / (16.0 * PI)).sqrt() * (3.0 * z * z - 1.0);
    out[7] = c2 * x * z;
    out[8] = 0.5 * c2 * (x * x - y * y);
    if lmax == 2 {
        return out;
    }
    let a = (35.0 / (32.0 * PI)).sqrt();
    let b = (105.0 / (4.0 * PI)).sqrt();
    let c = (21.0 / (32.0 * PI)).sqrt();
    let d = (7.0 / (16.0 * PI)).sqrt();
    out[9] = a * y * (3.0 * x * x - y * y);
    out[10] = b * x * y * z;
    out[11] = c * y * (5.0 * z * z - 1.0);
    out[12] = d * z * (5.0 * z * z - 3.0);
    out[13] = c * x * (5.0 * z * z - 1.0);
    out[14] = 0.5 * b * z * (x * x - y * y);
    out[15] = a * x * (x * x - 3.0 * y * y);
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn specialized_second_order_algebra_matches_generic_jets() {
        let mut rng = SplitMix64::new(778);
        for base in [-1000.0, -30.0, -2.0, 0.0, 1.0, 20.0, 1000.0] {
            let mut coefficients = std::array::from_fn(|_| rng.next_symmetric());
            coefficients[0] = base;
            let a = J::from_taylor(coefficients);
            let b = J::from_taylor(std::array::from_fn(|_| rng.next_symmetric()));
            let sigmoid = if base >= 0.0 {
                1.0 / (1.0 + (-a).exp())
            } else {
                let e = a.exp();
                e / (1.0 + e)
            };
            for (actual, expected) in [(product(a, b), a * b), (silu_second(a), a * sigmoid)] {
                for (x, y) in actual
                    .taylor_coefficients()
                    .iter()
                    .zip(expected.taylor_coefficients())
                {
                    assert!(
                        x.is_finite() && (x - y).abs() < 2e-12 * (1.0 + y.abs()),
                        "{base}: {x} vs {y}"
                    );
                }
            }
        }
    }
    #[test]
    fn dense_taylor_linear_preserves_all_coefficients() {
        let layer = Linear::new(96, 80, 0);
        let mut rng = SplitMix64::new(909);
        let p: Vec<_> = (0..layer.parameter_count())
            .map(|_| rng.next_symmetric())
            .collect();
        let x: Vec<J> = (0..96)
            .map(|_| J::from_taylor(std::array::from_fn(|_| rng.next_symmetric())))
            .collect();
        let mut actual = vec![J::constant(0.0); 80];
        linear(&layer, &p, &x, &mut actual);
        for row in 0..80 {
            let mut expected = J::constant(layer.biases(&p)[row]);
            for col in 0..96 {
                expected += p[row * 96 + col] * x[col];
            }
            for (a, b) in actual[row]
                .taylor_coefficients()
                .iter()
                .zip(expected.taylor_coefficients())
            {
                assert!((a - b).abs() < 2e-13 * (1.0 + b.abs()));
            }
        }
    }
    #[test]
    fn monomial_jets_keep_every_coefficient_and_repeated_factor() {
        let mut rng = SplitMix64::new(573);
        let monomials = [[0, 1, 2], [1, 1, 2], [2, 2, 2]];
        for k in [3, 32, 256] {
            let mixed: Vec<_> = (0..3 * k)
                .map(|_| J::from_taylor(std::array::from_fn(|_| rng.next_symmetric())))
                .collect();
            for order in 1..=3 {
                let actual = monomial_jets(&monomials, order, &mixed, k);
                for (m, indices) in monomials.iter().enumerate() {
                    for c in 0..k {
                        let expected = indices[..order]
                            .iter()
                            .fold(J::constant(1.0), |acc, &component| {
                                product(acc, mixed[component * k + c])
                            });
                        for (a, b) in actual[m * k + c]
                            .taylor_coefficients()
                            .iter()
                            .zip(expected.taylor_coefficients())
                        {
                            assert!(
                                (a - b).abs() <= 1e-14 * (1.0 + b.abs()),
                                "width {k} order {order}: {a} != {b}"
                            );
                        }
                    }
                }
            }
        }
    }

    /// The planned, precontracted, SIMD Jet product ([`jet_contract`]) is
    /// the per-contraction route (`monomial_jets`, then `value · W · τ` per
    /// entry) on every one of the 28 coefficients: the unified shapes
    /// (hidden layer and `L = 0`-only last layer), a width with a scalar tail
    /// and the unified width, random Jets and weights. Bar 2e-12·(1 + |ref|),
    /// set before the run.
    #[test]
    fn planned_jet_product_matches_the_per_contraction_route() {
        use crate::nn::symmetric::{ProductBasis, ProductPlan};
        let mut rng = SplitMix64::new(4021);
        for output_lmax in [3, 0] {
            let basis = ProductBasis::new(3, output_lmax, 3);
            let plan = ProductPlan::new(&basis);
            let mut bases = Vec::new();
            let mut basis_total = 0;
            for contraction in &basis.contractions {
                bases.push(basis_total);
                basis_total += contraction.basis_count;
            }
            let components = component_count(3);
            let outputs = component_count(output_lmax);
            for k in [37, 256] {
                let mixed: Vec<J> = (0..components * k)
                    .map(|_| J::from_taylor(std::array::from_fn(|_| rng.next_symmetric())))
                    .collect();
                let weights: Vec<f64> =
                    (0..basis_total * k).map(|_| rng.next_symmetric()).collect();
                let mut expected = vec![J::constant(0.0); outputs * k];
                for (contraction, &base) in basis.contractions.iter().zip(&bases) {
                    let monomials =
                        monomial_jets(&contraction.monomials, contraction.order, &mixed, k);
                    let out = degree_offset(contraction.degree);
                    for entry in &contraction.entries {
                        for c in 0..k {
                            expected[(out + entry.m) * k + c] += entry.value
                                * weights[(base + entry.eta) * k + c]
                                * monomials[entry.monomial * k + c];
                        }
                    }
                }
                let product = JetProduct::new(&basis, &plan, &bases);
                let precontracted = product.precontract(&weights, k);
                let mut actual = vec![J::constant(0.0); outputs * k];
                jet_contract(&plan, &product, &precontracted, &mixed, k, &mut actual);
                let mut worst = 0.0f64;
                for (a, b) in actual.iter().zip(&expected) {
                    for (x, y) in a.taylor_coefficients().iter().zip(b.taylor_coefficients()) {
                        assert!(
                            (x - y).abs() <= 2e-12 * (1.0 + y.abs()),
                            "output_lmax {output_lmax}, k {k}: {x} vs {y}"
                        );
                        worst = worst.max((x - y).abs() / (1.0 + y.abs()));
                    }
                }
                eprintln!(
                    "planned Jet product (output_lmax {output_lmax}, k {k}): {} pairs, worst scaled {worst:.2e}",
                    product.pairs
                );
            }
        }
    }

    /// The SIMD edge kernel ([`jet_edge`]) is the per-entry route
    /// `A_{m3} += ((s·Y_{m2}) ⊗ w_p) ⊗ h̃_{m1}` with the composed radial Jets,
    /// on every coefficient: a real `lmax = 3` CG path set, random harmonics,
    /// lifted features and distance Jet, a width with a scalar tail and the
    /// unified width. Bar 2e-12·(1 + |ref|), set before the run.
    #[test]
    fn simd_jet_edge_matches_the_per_entry_route() {
        let mut rng = SplitMix64::new(6007);
        let model = NnModel::new(Architecture::lite(), 11).expect("model");
        let layer = &model.interactions[1];
        let groups = EdgeGroups::new(layer, &model.cg);
        let ic = component_count(layer.input_lmax);
        let components = model.architecture.components();
        let paths = layer.paths.len();
        for k in [37, 256] {
            let mut c = std::array::from_fn(|_| 0.3 * rng.next_symmetric());
            c[0] = 2.7;
            let distance = J::from_taylor(c);
            let angular: Vec<J> = (0..components)
                .map(|_| J::from_taylor(std::array::from_fn(|_| rng.next_symmetric())))
                .collect();
            let lifted: Vec<J> = (0..ic * k)
                .map(|_| J::from_taylor(std::array::from_fn(|_| rng.next_symmetric())))
                .collect();
            let radial: [Vec<f64>; 3] =
                std::array::from_fn(|_| (0..paths * k).map(|_| rng.next_symmetric()).collect());
            let a0 = rng.next_symmetric();
            let mut expected = vec![J::constant(a0); components * k];
            let mut actual = expected.clone();
            let a = distance.taylor_coefficients();
            for (p, &pi) in layer.paths.iter().enumerate() {
                let path = &model.cg.paths()[pi];
                for entry in &path.entries {
                    let coefficient = layer.path_scales[p]
                        * entry.value
                        * angular[degree_offset(path.l2) + entry.m2];
                    for ch in 0..k {
                        let o = p * k + ch;
                        let mut w = [0.0; 28];
                        w[0] = radial[0][o];
                        for i in 1..7 {
                            w[i] = radial[1][o] * a[i];
                        }
                        for i in 7..28 {
                            let [x, y] = SECOND_PAIRS[i];
                            w[i] = radial[1][o] * a[i]
                                + radial[2][o] * a[x] * a[y] * if x == y { 1.0 } else { 2.0 };
                        }
                        let target = (degree_offset(path.l3) + entry.m3) * k + ch;
                        expected[target] += product(
                            product(coefficient, J::from_taylor(w)),
                            lifted[(degree_offset(path.l1) + entry.m1) * k + ch],
                        );
                    }
                }
            }
            jet_edge(
                &groups,
                &radial,
                distance,
                &angular,
                &lifted,
                k,
                &mut actual,
            );
            let mut worst = 0.0f64;
            for (x, y) in actual.iter().zip(&expected) {
                for (u, v) in x.taylor_coefficients().iter().zip(y.taylor_coefficients()) {
                    assert!(
                        (u - v).abs() <= 2e-12 * (1.0 + v.abs()),
                        "k {k}: {u} vs {v}"
                    );
                    worst = worst.max((u - v).abs() / (1.0 + v.abs()));
                }
            }
            eprintln!(
                "SIMD Jet edge (k {k}): {} groups for {} entries, worst scaled {worst:.2e}",
                groups.groups.len(),
                groups.entries.len()
            );
        }
    }

    /// THE UNIT OF THE NETWORK HESSIAN (ignored; design §12 (NN-xTB performance), static
    /// first): one atom-pair pass of [`NnModel::nuclear_derivatives`] on the
    /// unified full-element model, timed on the whole pool (intra-pass
    /// parallelism) and on one thread (its CPU cost), for water, caffeine and
    /// imatinib. The whole network Hessian is `(N−1)(N−2)/2` such passes
    /// (one for `N = 2`), run a pool's width at a time; the printed
    /// extrapolation is passes × one-thread time / threads, not a measurement.
    #[test]
    #[ignore = "cost probe of one Hessian pair pass; prints only"]
    fn probe_hessian_pair_pass() {
        use crate::molecule::CoordinateUnit;
        let mut model = NnModel::new(Architecture::unified(), 2026).expect("model");
        randomize_heads(&mut model);
        let threads = rayon::current_num_threads();
        for (name, path) in [
            ("water", "data/water.xyz"),
            ("caffeine", "validation/oracle/parity_cases/caffeine.xyz"),
            (
                "imatinib",
                "validation/oracle/official-v2.0.1/drug/dr47_imatinib.optimized.xyz",
            ),
        ] {
            let molecule = Molecule::from_xyz_file(path, CoordinateUnit::Angstrom).expect("xyz");
            let n = molecule.len();
            let basis =
                BesselBasis::new(model.architecture.radial_basis, model.architecture.cutoff);
            let edges = model.build_edges(&molecule, &basis).expect("edges");
            let products = model.jet_products(&molecule);
            let radial_rows = model.radial_taylor_rows(&molecule, &edges);
            let positions: Vec<[J; 3]> = molecule
                .atoms()
                .iter()
                .enumerate()
                .map(|(i, atom)| {
                    std::array::from_fn(|axis| {
                        let mut seed = [0.0; 6];
                        if i == 0 {
                            seed[axis] = 1.0;
                        }
                        if i == 1 {
                            seed[3 + axis] = 1.0;
                        }
                        J::seeded(atom.position[axis], &seed)
                    })
                })
                .collect();
            let pass = || {
                let started = std::time::Instant::now();
                std::hint::black_box(
                    model
                        .coordinate_forward(
                            &molecule,
                            &positions,
                            &edges,
                            &products,
                            radial_rows.as_deref(),
                        )
                        .expect("pass"),
                );
                started.elapsed().as_secs_f64()
            };
            pass();
            crate::profiler::reset_profile();
            let pooled = (0..3).map(|_| pass()).fold(f64::INFINITY, f64::min);
            let single = rayon::ThreadPoolBuilder::new()
                .num_threads(1)
                .build()
                .expect("pool")
                .install(|| {
                    pass();
                    (0..2).map(|_| pass()).fold(f64::INFINITY, f64::min)
                });
            if crate::profiler::profile_enabled() {
                let mut samples = crate::profiler::profile_snapshot();
                samples.sort_by_key(|sample| std::cmp::Reverse(sample.total));
                for sample in samples
                    .iter()
                    .filter(|s| s.label.starts_with("nn.hessian.pass"))
                {
                    println!(
                        "HESSIAN_PASS_SCOPE {name} {:<34} calls={:<8} total_ms={:>10.2}",
                        sample.label,
                        sample.calls,
                        sample.total.as_secs_f64() * 1000.0
                    );
                }
                crate::profiler::reset_profile();
            }
            let passes = if n <= 2 { 1 } else { (n - 1) * (n - 2) / 2 };
            println!(
                "HESSIAN_PAIR_PASS {name} ({n} atoms, {} edges): {pooled:.4} s on {threads} threads, \
                 {single:.4} s on one; {passes} passes -> about {:.2} s on {threads} threads \
                 (extrapolated)",
                edges.len(),
                passes as f64 * single / threads as f64
            );
        }
    }

    /// Nonzero final head weights (the production fixtures' seed and scale).
    fn randomize_heads(model: &mut NnModel) {
        let mut rng = SplitMix64::new(708);
        let hidden = model.architecture.readout_hidden as f64;
        for spec in model.tensor_layout() {
            if (spec.name.starts_with("readout.") || spec.name.starts_with("global."))
                && spec.name.ends_with(".2.weight")
            {
                for w in &mut model.parameters[spec.offset..spec.offset + spec.len] {
                    *w = 0.02 * rng.next_symmetric() / hidden.sqrt();
                }
            }
        }
    }

    #[test]
    fn radial_distance_chain_matches_full_coordinate_jets() {
        let mut rng = SplitMix64::new(83);
        let (map, size) = Mlp::new(&[8, 64, 64, 1024], 0);
        let weights: Vec<_> = (0..size).map(|_| 0.15 * rng.next_symmetric()).collect();
        for radius in [0.3, 2.4, 7.9] {
            let mut c = std::array::from_fn(|_| 0.2 * rng.next_symmetric());
            c[0] = radius;
            let r = J::from_taylor(c);
            let x = r / 8.0;
            let envelope = 1.0 - 28.0 * x.powi(6) + 48.0 * x.powi(7) - 21.0 * x.powi(8);
            let radial: Vec<_> = (1..=8)
                .map(|i| {
                    let frequency = i as f64 * std::f64::consts::PI / 8.0;
                    0.5 * envelope * ((frequency * r).sin() / r)
                })
                .collect();
            let reference = mlp(&map, &weights, &radial);
            let actual = radial_distance_mlp(&map, &weights, r, 8, 8.0);
            assert!(
                actual
                    .iter()
                    .any(|v| v.taylor_coefficients()[8].abs() > 1e-10)
            );
            for (a, b) in actual.iter().zip(&reference) {
                for (a, b) in a.taylor_coefficients().iter().zip(b.taylor_coefficients()) {
                    assert!(
                        (a - b).abs() <= 2e-12 * (1.0 + b.abs()),
                        "radius {radius}: {a} != {b}"
                    );
                }
            }
        }
    }

    #[test]
    fn batched_jet_channels_match_each_component() {
        let mut rng = SplitMix64::new(733);
        let (atoms, k, components) = (3, 64, 16);
        let mut maps = Vec::new();
        let mut offset = 0;
        for degree in 0..4 {
            let map = if degree == 0 {
                Linear::new(k, k, offset)
            } else {
                Linear::without_bias(k, k, offset)
            };
            offset += map.parameter_count();
            maps.push(map);
        }
        let weights: Vec<_> = (0..offset).map(|_| rng.next_symmetric()).collect();
        let input: Vec<_> = (0..atoms * components * k)
            .map(|_| J::from_taylor(std::array::from_fn(|_| rng.next_symmetric())))
            .collect();
        let actual = mix_jet_channels(&maps, &weights, &input, atoms, components, k);
        for atom in 0..atoms {
            for component in 0..components {
                let start = (atom * components + component) * k;
                let mut expected = vec![J::constant(0.0); k];
                linear(
                    &maps[degree_of(component)],
                    &weights,
                    &input[start..start + k],
                    &mut expected,
                );
                for (a, b) in actual[start..start + k].iter().zip(expected) {
                    for (a, b) in a.taylor_coefficients().iter().zip(b.taylor_coefficients()) {
                        assert!((a - b).abs() < 2e-13 * (1.0 + b.abs()));
                    }
                }
            }
        }
    }
}
