// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Mixed directional derivatives of every network output, up to fourth order.
//!
//! # The arithmetic
//!
//! The mixed derivative `D^m x[v_1, …, v_m]` of an output `x` along `m`
//! directions is the coefficient of `ε_1 ε_2 … ε_m` in `x(R + Σ ε_i v_i)`, with
//! `ε_i² = 0`. The network is evaluated in that algebra: a value is the `2^m`
//! coefficients of the products of distinct `ε`, addressed by the bit mask of
//! the variables in the product, and
//!
//! ```text
//! (a b)_S = Σ_{T ⊆ S} a_T b_{S∖T}
//! ```
//!
//! which is exact: no truncation, no step. One evaluation at `m = 3` therefore
//! returns the output, its three first, three second and one third derivative.
//! Two of the directions may be the same one, so a repeated index (`∂³x/∂R_a²
//! ∂R_b`) is the direction list `[a, a, b]`.
//!
//! # Directions
//!
//! A direction moves the atoms along a pattern, strains the structure, or both
//! ([`NetworkDirection`]). The network sees a structure only through its edge
//! vectors `Δ = r_j + T − r_i`, and those move by `v_j − v_i` or by `ε Δ`: a
//! cell needs nothing else, because a lattice translation strains with the
//! cell. The neighbour list is the one of the base structure; the messages
//! vanish at the cutoff with their first two derivatives (`nn::radial`), so an
//! edge that crosses the cutoff along a direction contributes nothing up to
//! second order and is `O((1 − r/r_c)^{3−m})` in the third and fourth.
//!
//! # Cost
//!
//! A coefficient that is zero because nothing it depends on moves is known from
//! a mask kept per atom and skipped, so directions that move single atoms cost
//! their neighbourhoods rather than the whole structure.

use super::*;

/// The highest derivative order the module provides.
pub const MAX_NETWORK_ORDER: usize = 4;

/// Coefficients of a fourth-order value (`2^4`).
const MAX_WIDTH: usize = 1 << MAX_NETWORK_ORDER;

/// One direction of motion of a structure.
#[derive(Clone, Debug, PartialEq)]
pub struct NetworkDirection {
    /// One displacement per atom (bohr per unit of the variable).
    pub pattern: Option<Vec<[f64; 3]>>,
    /// A homogeneous strain: every edge vector moves by `ε Δ`.
    pub strain: Option<[[f64; 3]; 3]>,
}

impl NetworkDirection {
    /// Whether the direction moves no edge at all.
    fn is_still(&self) -> bool {
        self.pattern
            .as_ref()
            .is_none_or(|pattern| pattern.iter().flatten().all(|&v| v == 0.0))
            && self
                .strain
                .as_ref()
                .is_none_or(|strain| strain.iter().flatten().all(|&v| v == 0.0))
    }

    fn edge_tangent(&self, edge: &TaylorEdge) -> [f64; 3] {
        let mut tangent = [0.0; 3];
        if let Some(pattern) = &self.pattern {
            for (axis, value) in tangent.iter_mut().enumerate() {
                *value += pattern[edge.source][axis] - pattern[edge.target][axis];
            }
        }
        if let Some(strain) = &self.strain {
            for (axis, value) in tangent.iter_mut().enumerate() {
                for beta in 0..3 {
                    *value += strain[axis][beta] * edge.delta[beta];
                }
            }
        }
        tangent
    }
}

/// A value of the algebra; only the first `2^m` entries are used at order `m`.
#[derive(Clone, Copy, Debug)]
struct Multi {
    c: [f64; MAX_WIDTH],
    width: usize,
}

impl Multi {
    fn constant(value: f64, width: usize) -> Self {
        let mut c = [0.0; MAX_WIDTH];
        c[0] = value;
        Self { c, width }
    }

    /// The mask of the coefficients that are not zero (bit `S` for `ε_S`).
    fn mask(&self) -> u16 {
        let mut mask = 1;
        for s in 1..self.width {
            if self.c[s] != 0.0 {
                mask |= 1 << s;
            }
        }
        mask
    }

    fn mul(&self, other: &Self) -> Self {
        let mut out = Self::constant(0.0, self.width);
        for s in 0..self.width {
            let mut sum = 0.0;
            let mut t = s;
            loop {
                sum += self.c[t] * other.c[s ^ t];
                if t == 0 {
                    break;
                }
                t = (t - 1) & s;
            }
            out.c[s] = sum;
        }
        out
    }

    fn add(&self, other: &Self) -> Self {
        let mut out = *self;
        for s in 0..self.width {
            out.c[s] += other.c[s];
        }
        out
    }

    fn scale(&self, factor: f64) -> Self {
        let mut out = *self;
        for value in &mut out.c[..self.width] {
            *value *= factor;
        }
        out
    }

    fn shift(&self, constant: f64) -> Self {
        let mut out = *self;
        out.c[0] += constant;
        out
    }

    /// `f(self)` from the derivatives `f, f', f'', …` at the value.
    fn compose(&self, derivatives: &[f64; MAX_NETWORK_ORDER + 1]) -> Self {
        let mut out = Self::constant(0.0, self.width);
        compose_multilinear(&self.c[..self.width], derivatives, &mut out.c[..self.width]);
        out
    }

    /// `1 / self`.
    fn recip(&self) -> Self {
        let r = 1.0 / self.c[0];
        self.compose(&[
            r,
            -r * r,
            2.0 * r * r * r,
            -6.0 * r * r * r * r,
            24.0 * r * r * r * r * r,
        ])
    }

    /// `√self`.
    fn sqrt(&self) -> Self {
        let x = self.c[0];
        let s = x.sqrt();
        self.compose(&[
            s,
            0.5 / s,
            -0.25 / (s * x),
            0.375 / (s * x * x),
            -0.9375 / (s * x * x * x),
        ])
    }
}

/// `out = f(a)` with `derivatives[n] = f⁽ⁿ⁾(a_0)`. With `a = a_lo + ε a_hi` for
/// the last variable `ε`, `f(a) = f(a_lo) + ε f'(a_lo) a_hi`, and the two halves
/// are the same problem with one variable less.
pub(crate) fn compose_multilinear(a: &[f64], derivatives: &[f64], out: &mut [f64]) {
    if a.len() == 1 {
        out[0] = derivatives[0];
        return;
    }
    let half = a.len() / 2;
    compose_multilinear(&a[..half], derivatives, &mut out[..half]);
    let mut slope = [0.0f64; MAX_WIDTH / 2];
    compose_multilinear(&a[..half], &derivatives[1..], &mut slope[..half]);
    for s in 0..half {
        let mut sum = 0.0;
        let mut t = s;
        loop {
            sum += slope[t] * a[half + (s ^ t)];
            if t == 0 {
                break;
            }
            t = (t - 1) & s;
        }
        out[half + s] = sum;
    }
}

/// SiLU and its first four derivatives at `x`.
fn silu_derivatives(x: f64) -> [f64; MAX_NETWORK_ORDER + 1] {
    let s = if x >= 0.0 {
        1.0 / (1.0 + crate::nn::simd::exp(-x))
    } else {
        let e = crate::nn::simd::exp(x);
        e / (1.0 + e)
    };
    // σ' = σ(1−σ), σ'' = σ'(1−2σ), σ''' = σ'(1−6σ+6σ²),
    // σ'''' = σ'(1−2σ)(1−12σ+12σ²); (xσ)⁽ⁿ⁾ = xσ⁽ⁿ⁾ + nσ⁽ⁿ⁻¹⁾.
    let s1 = s * (1.0 - s);
    let s2 = s1 * (1.0 - 2.0 * s);
    let s3 = s1 * (1.0 - 6.0 * s1);
    let s4 = s2 * (1.0 - 12.0 * s1);
    [
        crate::nn::layers::silu(x),
        x * s1 + s,
        x * s2 + 2.0 * s1,
        x * s3 + 3.0 * s2,
        x * s4 + 4.0 * s3,
    ]
}

/// One edge of the base structure.
struct TaylorEdge {
    target: usize,
    source: usize,
    delta: [f64; 3],
}

/// The part of a structure's network evaluation that no direction changes: the
/// graph, and every edge's radial weights as a Taylor series in its length.
pub(crate) struct TaylorNetwork {
    atoms: usize,
    slots: Vec<usize>,
    edges: Vec<TaylorEdge>,
    ranges: Vec<std::ops::Range<usize>>,
    /// Per layer and edge: `[order 0..=4][paths · k]`, the Taylor coefficients
    /// of the radial network's output about the edge's length.
    radial: Vec<Vec<Vec<f64>>>,
    /// `(Q, M)` when the global heads speak for this structure.
    global: Option<[f64; GLOBAL_CONTEXT]>,
    uncovered: Vec<usize>,
    /// What the density head reads besides the final scalars.
    density: Option<TaylorDensity>,
}

/// The density head's neighbours and the enveloped radial functions of every
/// edge as Taylor series in its length.
struct TaylorDensity {
    /// `(edge, offset of the source element's weights)`.
    neighbours: Vec<(usize, usize)>,
    /// Per edge `[order 0..=4][basis]`.
    basis: Vec<Vec<f64>>,
}

/// `[atom][component][coefficient][channel]` features with, per atom, the mask
/// of the coefficients that can be nonzero.
struct Features {
    values: Vec<f64>,
    components: usize,
    masks: Vec<u16>,
}

impl Features {
    fn zeros(atoms: usize, components: usize, width: usize, k: usize) -> Self {
        Self {
            values: vec![0.0; atoms * components * width * k],
            components,
            masks: vec![0; atoms],
        }
    }

    fn atom(&self, atom: usize, width: usize, k: usize) -> &[f64] {
        let block = self.components * width * k;
        &self.values[atom * block..(atom + 1) * block]
    }

    fn atom_mut(&mut self, atom: usize, width: usize, k: usize) -> &mut [f64] {
        let block = self.components * width * k;
        &mut self.values[atom * block..(atom + 1) * block]
    }
}

/// The mask of a product: `S` is reachable when it is a disjoint union.
fn product_mask(a: u16, b: u16, width: usize) -> u16 {
    let mut mask = 0;
    for s in 0..width {
        let mut t = s;
        loop {
            if a >> t & 1 == 1 && b >> (s ^ t) & 1 == 1 {
                mask |= 1 << s;
                break;
            }
            if t == 0 {
                break;
            }
            t = (t - 1) & s;
        }
    }
    mask
}

/// `out += a b` over `k` channels, `[coefficient][channel]` blocks.
#[inline]
fn product_add(
    out: &mut [f64],
    a: &[f64],
    a_mask: u16,
    b: &[f64],
    b_mask: u16,
    width: usize,
    k: usize,
) {
    for s in 0..width {
        let target = &mut out[s * k..(s + 1) * k];
        let mut t = s;
        loop {
            let u = s ^ t;
            if a_mask >> t & 1 == 1 && b_mask >> u & 1 == 1 {
                let (x, y) = (&a[t * k..(t + 1) * k], &b[u * k..(u + 1) * k]);
                for c in 0..k {
                    target[c] += x[c] * y[c];
                }
            }
            if t == 0 {
                break;
            }
            t = (t - 1) & s;
        }
    }
}

impl NnModel {
    /// Prepare the derivatives of the outputs at `molecule`.
    pub(crate) fn taylor_network(&self, molecule: &Molecule) -> Result<TaylorNetwork> {
        let atoms = molecule.len();
        let basis = BesselBasis::new(self.architecture.radial_basis, self.architecture.cutoff);
        let built = self.build_edges(molecule, &basis)?;
        let ranges = edge_ranges_by_target(&built, atoms)?;
        let edges: Vec<TaylorEdge> = built
            .iter()
            .map(|edge| TaylorEdge {
                target: edge.target,
                source: edge.source,
                delta: edge.displacement(molecule),
            })
            .collect();
        let lengths: Vec<f64> = edges
            .iter()
            .map(|edge| edge.delta.iter().map(|v| v * v).sum::<f64>().sqrt())
            .collect();
        let radial = self
            .interactions
            .iter()
            .map(|layer| {
                lengths
                    .par_iter()
                    .map(|&r| self.radial_series(&layer.radial, r))
                    .collect()
            })
            .collect();
        Ok(TaylorNetwork {
            atoms,
            slots: molecule
                .atoms()
                .iter()
                .map(|atom| self.slot_of(atom.atomic_number))
                .collect(),
            edges,
            ranges,
            radial,
            global: self.global_heads_active(molecule).then(|| {
                [
                    f64::from(molecule.total_charge()),
                    f64::from(molecule.spin_multiplicity()),
                ]
            }),
            uncovered: self.uncovered_atoms(molecule),
            density: self.density_head.as_ref().map(|density| {
                let ends: Vec<(usize, usize)> = built
                    .iter()
                    .map(|edge| (edge.target, edge.source))
                    .collect();
                let slots = self.covered_slots(molecule);
                TaylorDensity {
                    neighbours: self
                        .density_neighbours(density, &slots, &ends)
                        .into_iter()
                        .map(|(neighbour, offset)| (neighbour.edge, offset))
                        .collect(),
                    basis: lengths.iter().map(|&r| self.basis_series(r)).collect(),
                }
            }),
        })
    }

    /// `(class, slots)` of the outputs in the order
    /// [`Self::network_derivatives`] returns them.
    pub(crate) fn output_layout(&self, atoms: usize) -> Vec<(&'static str, usize)> {
        self.outputs
            .iter()
            .map(|&(id, _, width)| (id, width * atoms))
            .chain(self.global_outputs.iter().copied())
            .collect()
    }

    /// The number of values [`Self::network_derivatives`] returns after the
    /// outputs, per coefficient: the final scalars and the rows of the density
    /// head, laid out as in [`DensityFunctional`].
    pub(crate) fn density_feature_counts(&self, network: &TaylorNetwork) -> (usize, usize) {
        network.density.as_ref().map_or((0, 0), |density| {
            (
                network.atoms * self.architecture.channels,
                density.neighbours.len() * 2 * self.architecture.radial_basis,
            )
        })
    }

    /// The enveloped radial functions as a fourth-order Taylor series about
    /// `r`, `[order][basis]` (TAYLOR coefficients, `f⁽ⁿ⁾/n!`).
    fn basis_series(&self, r: f64) -> Vec<f64> {
        type R = crate::jet::Jet<1, MAX_NETWORK_ORDER, { MAX_NETWORK_ORDER + 1 }>;
        const ORDERS: usize = MAX_NETWORK_ORDER + 1;
        let cutoff = self.architecture.cutoff;
        let length = R::variable(r, 0);
        let envelope = crate::nn::radial::cutoff_polynomial(length / cutoff);
        let norm = (2.0 / cutoff).sqrt();
        let n_basis = self.architecture.radial_basis;
        // `[order][feature]`.
        let mut current = vec![0.0; ORDERS * n_basis];
        for index in 0..n_basis {
            let frequency = (index + 1) as f64 * std::f64::consts::PI / cutoff;
            let value = norm * envelope * ((frequency * length).sin() / length);
            for (order, &c) in value.taylor_coefficients().iter().enumerate() {
                current[order * n_basis + index] = c;
            }
        }
        current
    }

    /// The radial network's outputs as a fourth-order Taylor series about `r`,
    /// `[order][paths · k]` (TAYLOR coefficients, `f⁽ⁿ⁾/n!`).
    fn radial_series(&self, map: &Mlp, r: f64) -> Vec<f64> {
        const ORDERS: usize = MAX_NETWORK_ORDER + 1;
        let mut current = self.basis_series(r);
        for (i, layer) in map.layers.iter().enumerate() {
            let mut next = vec![0.0; ORDERS * layer.out_features];
            layer.linear_rows_seq(&self.parameters, &current, &mut next);
            for (value, bias) in next.iter_mut().zip(layer.biases(&self.parameters)) {
                *value += bias;
            }
            if i + 1 < map.layers.len() {
                for unit in 0..layer.out_features {
                    let at = |order: usize| next[order * layer.out_features + unit];
                    let d = silu_derivatives(at(0));
                    // f(a_0 + δ), δ = Σ_{n ≥ 1} a_n h^n, to fourth order.
                    let (a1, a2, a3, a4) = (at(1), at(2), at(3), at(4));
                    let (f1, f2, f3, f4) = (d[1], d[2] / 2.0, d[3] / 6.0, d[4] / 24.0);
                    let series = [
                        d[0],
                        f1 * a1,
                        f1 * a2 + f2 * a1 * a1,
                        f1 * a3 + f2 * 2.0 * a1 * a2 + f3 * a1 * a1 * a1,
                        f1 * a4
                            + f2 * (2.0 * a1 * a3 + a2 * a2)
                            + f3 * 3.0 * a1 * a1 * a2
                            + f4 * a1 * a1 * a1 * a1,
                    ];
                    for (order, value) in series.into_iter().enumerate() {
                        next[order * layer.out_features + unit] = value;
                    }
                }
            }
            current = next;
        }
        current
    }

    /// Every raw output's derivatives along `directions` (at most
    /// [`MAX_NETWORK_ORDER`]): `[output][2^m]`, the coefficient `S` being the
    /// mixed derivative along the directions whose bits are set in `S`. The
    /// outputs are in [`Self::output_layout`] order; a model with a density
    /// head appends [`Self::density_feature_counts`] values in the same form.
    pub(crate) fn network_derivatives(
        &self,
        network: &TaylorNetwork,
        directions: &[&NetworkDirection],
    ) -> Result<Vec<f64>> {
        let order = directions.len();
        if order > MAX_NETWORK_ORDER {
            return Err(GxtbError::InvalidInput(format!(
                "network derivatives of order {order}: at most {MAX_NETWORK_ORDER} are provided"
            )));
        }
        for direction in directions {
            if direction
                .pattern
                .as_ref()
                .is_some_and(|pattern| pattern.len() != network.atoms)
            {
                return Err(GxtbError::DimensionMismatch {
                    context: "network derivative direction".to_string(),
                    expected: format!("{} atom displacements", network.atoms),
                    actual: "another length".to_string(),
                });
            }
        }
        let width = 1usize << order;
        let atoms = network.atoms;
        let k = self.architecture.channels;
        let components = self.architecture.components();
        let still: Vec<bool> = directions.iter().map(|d| d.is_still()).collect();

        // --- the edges' length and harmonics -------------------------------
        let geometry: Vec<(Multi, Vec<Multi>)> = network
            .edges
            .iter()
            .map(|edge| {
                let mut delta: [Multi; 3] =
                    std::array::from_fn(|axis| Multi::constant(edge.delta[axis], width));
                for (d, direction) in directions.iter().enumerate() {
                    if still[d] {
                        continue;
                    }
                    let tangent = direction.edge_tangent(edge);
                    for axis in 0..3 {
                        delta[axis].c[1 << d] = tangent[axis];
                    }
                }
                let square = delta
                    .iter()
                    .map(|v| v.mul(v))
                    .reduce(|a, b| a.add(&b))
                    .expect("three axes");
                let r = square.sqrt();
                let inverse = r.recip();
                let unit = delta.map(|v| v.mul(&inverse));
                let gate = envelope_multi(&r.scale(1.0 / self.architecture.cutoff));
                let harmonics = harmonics_multi(&unit, self.architecture.lmax)
                    .into_iter()
                    .map(|y| y.mul(&gate))
                    .collect();
                (r, harmonics)
            })
            .collect();

        // --- the layers ----------------------------------------------------
        let mut features = Features::zeros(atoms, 1, width, k);
        for (atom, &slot) in network.slots.iter().enumerate() {
            let row = self.embedding_offset + slot * k;
            features.atom_mut(atom, width, k)[..k].copy_from_slice(&self.parameters[row..row + k]);
            features.masks[atom] = 1;
        }
        let outputs = self.readout_width();
        let mut raw = vec![0.0f64; atoms * outputs * width];
        for (layer_index, layer) in self.interactions.iter().enumerate() {
            let ic = component_count(layer.input_lmax);
            let oc = component_count(layer.output_lmax);
            let lifted = self.mix_features(&layer.up, &features, ic, width);
            let mut messages_in = Features::zeros(atoms, components, width, k);
            for atom in 0..atoms {
                let mut mask = 0;
                let block = components * width * k;
                let target = &mut messages_in.values[atom * block..(atom + 1) * block];
                for edge_index in network.ranges[atom].clone() {
                    let edge = &network.edges[edge_index];
                    let (r, harmonics) = &geometry[edge_index];
                    mask |= self.edge_message_multi(
                        layer,
                        &network.radial[layer_index][edge_index],
                        r,
                        harmonics,
                        lifted.atom(edge.source, width, k),
                        lifted.masks[edge.source],
                        width,
                        target,
                    );
                }
                messages_in.masks[atom] = mask;
            }
            let mixed = self.mix_features(&layer.a_linear, &messages_in, components, width);
            let mut messages = Features::zeros(atoms, oc, width, k);
            for atom in 0..atoms {
                messages.masks[atom] = self.contract_multi(
                    layer,
                    network.slots[atom],
                    mixed.atom(atom, width, k),
                    mixed.masks[atom],
                    width,
                    messages.atom_mut(atom, width, k),
                );
            }
            let mut next = self.mix_features(&layer.m_linear, &messages, oc, width);
            if let Some((offset, degrees)) = layer.skip {
                let mut projected = vec![0.0; width * k];
                for atom in 0..atoms {
                    let mask = features.masks[atom];
                    for c in 0..component_count(degrees - 1) {
                        let matrix =
                            offset + ((network.slots[atom] * degrees + degree_of(c)) * k) * k;
                        let block = &features.atom(atom, width, k)[c * width * k..][..width * k];
                        Linear::without_bias(k, k, matrix).linear_rows_seq(
                            &self.parameters,
                            block,
                            &mut projected,
                        );
                        for (value, p) in next.atom_mut(atom, width, k)[c * width * k..]
                            [..width * k]
                            .iter_mut()
                            .zip(&projected)
                        {
                            *value += p;
                        }
                    }
                    next.masks[atom] |= mask;
                }
            }
            for atom in 0..atoms {
                let scalars = &next.atom(atom, width, k)[..width * k];
                let out = &mut raw[atom * outputs * width..(atom + 1) * outputs * width];
                match &layer.readout {
                    Readout::None => {}
                    Readout::Heads(heads) => {
                        for (head, target) in heads.iter().zip(out.chunks_exact_mut(width)) {
                            target.copy_from_slice(&self.mlp_multi(head, scalars, width));
                        }
                    }
                    Readout::Linear(map) => {
                        let mut values = vec![0.0; width * outputs];
                        map.linear_rows_seq(&self.parameters, scalars, &mut values);
                        for (value, bias) in values.iter_mut().zip(map.biases(&self.parameters)) {
                            *value += bias;
                        }
                        for s in 0..width {
                            for h in 0..outputs {
                                out[h * width + s] += values[s * outputs + h];
                            }
                        }
                    }
                    Readout::Mlp(map) => {
                        let values = self.mlp_multi(map, scalars, width);
                        for s in 0..width {
                            for h in 0..outputs {
                                out[h * width + s] += values[s * outputs + h];
                            }
                        }
                    }
                }
            }
            features = next;
        }
        for &atom in &network.uncovered {
            raw[atom * outputs * width..(atom + 1) * outputs * width].fill(0.0);
        }

        // --- the outputs, class by class -----------------------------------
        let layout = self.output_layout(atoms);
        let mut result = Vec::with_capacity(layout.iter().map(|(_, n)| n * width).sum());
        let mut cursor = 0;
        for (_, _, count) in &self.outputs {
            for atom in 0..atoms {
                let start = (atom * outputs + cursor) * width;
                result.extend_from_slice(&raw[start..start + count * width]);
            }
            cursor += count;
        }
        let global_slots: usize = self.global_outputs.iter().map(|(_, n)| n).sum();
        match network.global {
            Some(context) => {
                let inputs = GLOBAL_CONTEXT + k;
                let mut input = vec![0.0; width * inputs];
                input[..GLOBAL_CONTEXT].copy_from_slice(&context);
                for atom in 0..atoms {
                    let scalars = &features.atom(atom, width, k)[..width * k];
                    for s in 0..width {
                        for c in 0..k {
                            input[s * inputs + GLOBAL_CONTEXT + c] += scalars[s * k + c];
                        }
                    }
                }
                for head in &self.global_heads {
                    result.extend_from_slice(&self.mlp_multi(head, &input, width));
                }
            }
            None => result.resize(result.len() + global_slots * width, 0.0),
        }

        // --- what the density head reads -----------------------------------
        if let Some(density) = &network.density {
            let n_basis = self.architecture.radial_basis;
            for atom in 0..atoms {
                let scalars = &features.atom(atom, width, k)[..width * k];
                for c in 0..k {
                    result.extend((0..width).map(|s| scalars[s * k + c]));
                }
            }
            for &(edge, offset) in &density.neighbours {
                let r = &geometry[edge].0;
                let values: Vec<Multi> = (0..n_basis)
                    .map(|n| {
                        let mut factorial = 1.0;
                        let derivatives = std::array::from_fn(|m| {
                            factorial *= m.max(1) as f64;
                            factorial * density.basis[edge][m * n_basis + n]
                        });
                        r.compose(&derivatives)
                    })
                    .collect();
                for i in 0..2 * n_basis {
                    let row = values[i % n_basis].scale(self.parameters[offset + i]);
                    result.extend_from_slice(&row.c[..width]);
                }
            }
        }
        Ok(result)
    }

    /// One linear map per degree over `[component][coefficient][channel]`.
    fn mix_features(
        &self,
        maps: &[Linear],
        features: &Features,
        components: usize,
        width: usize,
    ) -> Features {
        let k = self.architecture.channels;
        let atoms = features.masks.len();
        let mut out = Features::zeros(atoms, components, width, k);
        out.masks.copy_from_slice(&features.masks);
        for atom in 0..atoms {
            if features.masks[atom] == 0 {
                continue;
            }
            let input = features.atom(atom, width, k);
            let target = out.atom_mut(atom, width, k);
            for (l, map) in maps.iter().enumerate() {
                let rows = degree_offset(l) * width * k
                    ..(degree_offset(l) + 2 * l + 1).min(components) * width * k;
                map.linear_rows_seq(
                    &self.parameters,
                    &input[rows.clone()],
                    &mut target[rows.clone()],
                );
                if map.use_bias {
                    for (value, bias) in target[rows][..k]
                        .iter_mut()
                        .zip(map.biases(&self.parameters))
                    {
                        *value += bias;
                    }
                }
            }
        }
        out
    }

    /// Adds one edge's message to its target's A-features; returns the mask of
    /// the coefficients it can reach.
    #[allow(clippy::too_many_arguments)]
    fn edge_message_multi(
        &self,
        layer: &InteractionLayer,
        radial: &[f64],
        r: &Multi,
        harmonics: &[Multi],
        source: &[f64],
        source_mask: u16,
        width: usize,
        target: &mut [f64],
    ) -> u16 {
        let k = self.architecture.channels;
        let paths_k = layer.radial.out_features();
        // The powers of the length's increment.
        let mut step = *r;
        step.c[0] = 0.0;
        let moving = step.mask() != 1;
        let mut powers = [Multi::constant(1.0, width); MAX_NETWORK_ORDER + 1];
        let orders = if moving {
            width.trailing_zeros() as usize
        } else {
            0
        };
        for n in 1..=orders {
            powers[n] = powers[n - 1].mul(&step);
        }
        let mut reached = 0u16;
        // Per harmonic: `Y δ^n`, and its mask; the weights follow per path.
        let mut factor = vec![0.0f64; width * k];
        let mut order_entries: Vec<(usize, usize, usize, f64)> = Vec::new();
        for (p, &path_index) in layer.paths.iter().enumerate() {
            let path = &self.cg.paths()[path_index];
            order_entries.clear();
            order_entries.extend(path.entries.iter().map(|e| (e.m2, e.m1, e.m3, e.value)));
            order_entries.sort_unstable_by_key(|entry| (entry.0, entry.1, entry.2));
            let mut held = usize::MAX;
            let mut factor_mask = 0u16;
            for &(m2, m1, m3, value) in &order_entries {
                if m2 != held {
                    held = m2;
                    let y = &harmonics[degree_offset(path.l2) + m2];
                    factor.fill(0.0);
                    factor_mask = 0;
                    for (n, power) in powers.iter().enumerate().take(orders + 1) {
                        let weights = &radial[n * paths_k + p * k..][..k];
                        let scalar = if n == 0 { *y } else { y.mul(power) };
                        for s in 0..width {
                            let coefficient = scalar.c[s];
                            if coefficient == 0.0 {
                                continue;
                            }
                            factor_mask |= 1 << s;
                            for (out, w) in factor[s * k..(s + 1) * k].iter_mut().zip(weights) {
                                *out += coefficient * w;
                            }
                        }
                    }
                }
                if factor_mask == 0 {
                    continue;
                }
                let from = &source[(degree_offset(path.l1) + m1) * width * k..][..width * k];
                let to = &mut target[(degree_offset(path.l3) + m3) * width * k..][..width * k];
                let scale = layer.path_scales[p] * value;
                for s in 0..width {
                    let row = &mut to[s * k..(s + 1) * k];
                    let mut t = s;
                    loop {
                        let u = s ^ t;
                        if factor_mask >> t & 1 == 1 && source_mask >> u & 1 == 1 {
                            let (x, y) = (&factor[t * k..(t + 1) * k], &from[u * k..(u + 1) * k]);
                            for c in 0..k {
                                row[c] += scale * x[c] * y[c];
                            }
                            reached |= 1 << s;
                        }
                        if t == 0 {
                            break;
                        }
                        t = (t - 1) & s;
                    }
                }
            }
        }
        reached
    }

    /// The symmetric contraction of one atom; returns the reachable mask.
    fn contract_multi(
        &self,
        layer: &InteractionLayer,
        slot: usize,
        mixed: &[f64],
        mask: u16,
        width: usize,
        messages: &mut [f64],
    ) -> u16 {
        if mask == 0 {
            return 0;
        }
        let k = self.architecture.channels;
        let plan = &layer.plan;
        let block = width * k;
        let row = layer.product_offset + slot * layer.product.basis_count() * k;
        let mut masks = [mask; MAX_CORRELATION + 1];
        for order in 2..=MAX_CORRELATION {
            masks[order] = product_mask(masks[order - 1], mask, width);
        }
        with_scratch(plan.monomials.len() * block, |values| {
            for (index, monomial) in plan.monomials.iter().enumerate() {
                let last = &mixed[monomial.last * block..][..block];
                let (before, rest) = values.split_at_mut(index * block);
                let out = &mut rest[..block];
                match monomial.prefix {
                    None => out.copy_from_slice(last),
                    Some(prefix) => {
                        out.fill(0.0);
                        product_add(
                            out,
                            &before[prefix * block..][..block],
                            masks[monomial.order - 1],
                            last,
                            mask,
                            width,
                            k,
                        );
                    }
                }
            }
            for ((contraction, &base), planned) in layer
                .product
                .contractions
                .iter()
                .zip(&layer.product_bases)
                .zip(&plan.entry_monomials)
            {
                let out = degree_offset(contraction.degree);
                let reach = masks[contraction.order];
                for (entry, &index) in contraction.entries.iter().zip(planned) {
                    let weights = &self.parameters[row + (base + entry.eta) * k..][..k];
                    let target = &mut messages[(out + entry.m) * block..][..block];
                    let source = &values[index * block..][..block];
                    for s in 0..width {
                        if reach >> s & 1 == 0 {
                            continue;
                        }
                        let (to, from) = (&mut target[s * k..(s + 1) * k], &source[s * k..]);
                        for c in 0..k {
                            to[c] += entry.value * weights[c] * from[c];
                        }
                    }
                }
            }
        });
        masks[1..=self.architecture.correlation]
            .iter()
            .fold(0, |all, m| all | m)
    }

    /// An MLP over `[coefficient][feature]`; returns `[coefficient][output]`.
    fn mlp_multi(&self, map: &Mlp, input: &[f64], width: usize) -> Vec<f64> {
        let mut current = input.to_vec();
        for (i, layer) in map.layers.iter().enumerate() {
            let n = layer.out_features;
            let mut next = vec![0.0; width * n];
            layer.linear_rows_seq(&self.parameters, &current, &mut next);
            for (value, bias) in next.iter_mut().zip(layer.biases(&self.parameters)) {
                *value += bias;
            }
            if i + 1 < map.layers.len() {
                for unit in 0..n {
                    let mut value = Multi::constant(0.0, width);
                    for s in 0..width {
                        value.c[s] = next[s * n + unit];
                    }
                    let activated = value.compose(&silu_derivatives(value.c[0]));
                    for s in 0..width {
                        next[s * n + unit] = activated.c[s];
                    }
                }
            }
            current = next;
        }
        current
    }
}

/// The cutoff polynomial of the messages ([`crate::nn::radial`]).
fn envelope_multi(x: &Multi) -> Multi {
    let gap = x.scale(-1.0).shift(1.0);
    let polynomial = [15.0, 10.0, 6.0, 3.0, 1.0]
        .into_iter()
        .fold(Multi::constant(21.0, x.width), |value, c| {
            value.mul(x).shift(c)
        });
    gap.mul(&gap).mul(&gap).mul(&polynomial)
}

/// The real harmonics of the production convention ([`crate::nn::spherical`]).
fn harmonics_multi(u: &[Multi; 3], lmax: usize) -> Vec<Multi> {
    use std::f64::consts::PI;
    let (x, y, z) = (u[0], u[1], u[2]);
    let mut out = vec![Multi::constant((1.0 / (4.0 * PI)).sqrt(), x.width)];
    if lmax == 0 {
        return out;
    }
    let c1 = (3.0 / (4.0 * PI)).sqrt();
    out.extend([y.scale(c1), z.scale(c1), x.scale(c1)]);
    if lmax == 1 {
        return out;
    }
    let (xx, yy, zz) = (x.mul(&x), y.mul(&y), z.mul(&z));
    let (xy, yz, xz) = (x.mul(&y), y.mul(&z), x.mul(&z));
    let c2 = (15.0 / (4.0 * PI)).sqrt();
    out.extend([
        xy.scale(c2),
        yz.scale(c2),
        zz.scale(3.0).shift(-1.0).scale((5.0 / (16.0 * PI)).sqrt()),
        xz.scale(c2),
        xx.add(&yy.scale(-1.0)).scale(0.5 * c2),
    ]);
    if lmax == 2 {
        return out;
    }
    let a = (35.0 / (32.0 * PI)).sqrt();
    let b = (105.0 / (4.0 * PI)).sqrt();
    let c = (21.0 / (32.0 * PI)).sqrt();
    let d = (7.0 / (16.0 * PI)).sqrt();
    let axial = zz.scale(5.0).shift(-1.0);
    out.extend([
        y.mul(&xx.scale(3.0).add(&yy.scale(-1.0))).scale(a),
        xy.mul(&z).scale(b),
        y.mul(&axial).scale(c),
        z.mul(&zz.scale(5.0).shift(-3.0)).scale(d),
        x.mul(&axial).scale(c),
        z.mul(&xx.add(&yy.scale(-1.0))).scale(0.5 * b),
        x.mul(&xx.add(&yy.scale(-3.0))).scale(a),
    ]);
    out
}
