// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Dense layers and activations, with hand-written backward passes.
//!
//! There is deliberately no autodiff tape here. The architecture family is
//! built from fixed operations (`lmax ≤ 3`, `ν ≤ 3`, configurable depth), so every backward
//! pass can be written once against a known forward pass. A general tape would
//! cost an allocation and an indirection per elementary operation in the
//! innermost loop of the innermost layer, which is precisely where this model
//! spends its time.
//!
//! The cost of that choice is that a forward pass and its backward pass can
//! drift apart, and the drift is invisible: a wrong VJP still trains, just
//! toward the wrong minimum. Every layer here is therefore gated against a
//! finite difference of its own forward pass, and the gate is on the FULL
//! Jacobian-vector product with a random cotangent, not on one output — a VJP
//! can be right on the diagonal and wrong off it.
//!
//! # Parameters live in one flat vector
//!
//! Weights and biases are slices of a single `Vec<f64>` owned by the model.
//! That is what lets the optimizer, the checkpoint and the gradient buffer all
//! be plain contiguous arrays of the same length, indexed identically. Layers
//! store offsets, not data.

/// SiLU (a.k.a. swish): `x·σ(x)`.
///
/// Smooth everywhere, unlike ReLU. That matters here beyond the usual training
/// arguments: the network output feeds a potential energy surface whose forces
/// and Hessian are taken, and a ReLU kink would put a discontinuity in the
/// force at whatever geometry happened to drive a pre-activation through zero —
/// a wrong force at an unpredictable, structure-dependent place.
#[inline(always)]
pub fn silu(x: f64) -> f64 {
    x / (1.0 + super::simd::exp(-x))
}

/// `d/dx [x·σ(x)] = σ(x)·(1 + x·(1 − σ(x)))`.
#[inline(always)]
pub fn silu_derivative(x: f64) -> f64 {
    let sigma = 1.0 / (1.0 + super::simd::exp(-x));
    sigma * (1.0 + x * (1.0 - sigma))
}

/// `d²/dx² [x·σ(x)] = σ(1 − σ)(2 + x(1 − 2σ))`.
#[inline(always)]
pub fn silu_second_derivative(x: f64) -> f64 {
    let sigma = 1.0 / (1.0 + super::simd::exp(-x));
    sigma * (1.0 - sigma) * (2.0 + x * (1.0 - 2.0 * sigma))
}

/// Rows per task of the batched (row-stacked) products below (design §12
/// NN-xTB performance step 3).
///
/// FIXED, not derived from the thread count: every row is computed by a
/// `faer` call of the same shape whatever the pool size, so the batched
/// passes return the same bits on one thread and on many. The reductions
/// that run OVER the rows (a weight gradient `Gᵀ X`) are split along their
/// OUTPUT rows instead, for the same reason.
pub(crate) const BATCH_ROWS: usize = 64;

/// Output (or inner) width from which a product is split along its FEATURE
/// dimension instead of its rows, in fixed [`BATCH_COLS`] blocks: the radial
/// MLP's last layer maps 64 hidden features to `paths × channels` (thousands),
/// and a row split would re-pack that whole weight matrix for every row
/// chunk. A feature split packs each weight block once; the block shapes, and
/// with them every bit, depend on the matrix shapes only, never on the pool.
const WIDE_FEATURES: usize = 1024;

/// Feature block width of the wide split (see [`WIDE_FEATURES`]).
const BATCH_COLS: usize = 256;

/// `y (+)= x · Wᵀ` for a row-major `rows × in` block `x`, `W` row-major
/// `out × in`: one sequential `faer` product per [`BATCH_ROWS`] chunk, the
/// chunks in parallel.
pub(crate) fn rows_times_weights_t(
    weights: &[f64],
    out_features: usize,
    in_features: usize,
    input: &[f64],
    output: &mut [f64],
    accumulate: bool,
) {
    use faer::{Accum, MatMut, MatRef, Par};
    use rayon::prelude::*;
    let rows = input.len() / in_features.max(1);
    debug_assert_eq!(input.len(), rows * in_features);
    debug_assert_eq!(output.len(), rows * out_features);
    if rows == 0 || out_features == 0 {
        return;
    }
    // Narrow maps are cheaper as scalar dot products. In particular, do
    // not let GEMM choose a different microkernel when another disconnected
    // fragment changes the batch height (the tiny-model separability gate).
    if in_features < 32 || out_features < 8 {
        for (x, y) in input
            .chunks_exact(in_features)
            .zip(output.chunks_exact_mut(out_features))
        {
            for (row, target) in y.iter_mut().enumerate() {
                let mut sum = 0.0;
                for col in 0..in_features {
                    sum += weights[row * in_features + col] * x[col];
                }
                if accumulate {
                    *target += sum;
                } else {
                    *target = sum;
                }
            }
        }
        return;
    }
    let w = MatRef::from_row_major_slice(weights, out_features, in_features);
    let accum = if accumulate {
        Accum::Add
    } else {
        Accum::Replace
    };
    if out_features >= WIDE_FEATURES {
        // Split the OUTPUT features: every block is all rows × one weight
        // block, so each weight block is packed once.
        let x = MatRef::from_row_major_slice(input, rows, in_features);
        let wt = w.transpose();
        let mut rest = MatMut::from_row_major_slice_mut(output, rows, out_features);
        let mut blocks = Vec::new();
        let mut start = 0;
        while start < out_features {
            let width = (out_features - start).min(BATCH_COLS);
            let (block, tail) = rest.split_at_col_mut(width);
            blocks.push((start, block));
            rest = tail;
            start += width;
        }
        blocks.into_par_iter().for_each(|(start, block)| {
            let width = block.ncols();
            faer::linalg::matmul::matmul(block, accum, x, wt.subcols(start, width), 1.0, Par::Seq);
        });
        return;
    }
    output
        .par_chunks_mut(BATCH_ROWS * out_features)
        .zip(input.par_chunks(BATCH_ROWS * in_features))
        .for_each(|(y, x)| {
            let n = x.len() / in_features;
            faer::linalg::matmul::matmul(
                MatMut::from_row_major_slice_mut(y, n, out_features),
                accum,
                MatRef::from_row_major_slice(x, n, in_features),
                w.transpose(),
                1.0,
                Par::Seq,
            );
        });
}

/// `gx += g · W` for a row-major `rows × out` cotangent block `g`: the input
/// cotangent of [`rows_times_weights_t`], chunked the same way.
pub(crate) fn rows_times_weights(
    weights: &[f64],
    out_features: usize,
    in_features: usize,
    grad_output: &[f64],
    grad_input: &mut [f64],
) {
    use faer::{Accum, MatMut, MatRef, Par};
    use rayon::prelude::*;
    let rows = grad_output.len() / out_features.max(1);
    debug_assert_eq!(grad_output.len(), rows * out_features);
    debug_assert_eq!(grad_input.len(), rows * in_features);
    if rows == 0 || in_features == 0 {
        return;
    }
    if in_features < 32 || out_features < 8 {
        // Preserve the scalar accumulation order for narrow/legacy maps,
        // including an input cotangent already containing residual paths.
        for (g, gx) in grad_output
            .chunks_exact(out_features)
            .zip(grad_input.chunks_exact_mut(in_features))
        {
            for row in 0..out_features {
                for col in 0..in_features {
                    gx[col] += weights[row * in_features + col] * g[row];
                }
            }
        }
        return;
    }
    let w = MatRef::from_row_major_slice(weights, out_features, in_features);
    if out_features >= WIDE_FEATURES {
        // The INNER dimension is the wide one: fixed blocks of it, one partial
        // product per block in parallel (each packs one weight block once),
        // summed in block order — a fixed association, whatever the pool.
        let g = MatRef::from_row_major_slice(grad_output, rows, out_features);
        let starts: Vec<usize> = (0..out_features).step_by(BATCH_COLS).collect();
        let partials: Vec<Vec<f64>> = starts
            .par_iter()
            .map(|&start| {
                let width = (out_features - start).min(BATCH_COLS);
                let mut partial = vec![0.0; rows * in_features];
                faer::linalg::matmul::matmul(
                    MatMut::from_row_major_slice_mut(&mut partial, rows, in_features),
                    Accum::Replace,
                    g.subcols(start, width),
                    w.subrows(start, width),
                    1.0,
                    Par::Seq,
                );
                partial
            })
            .collect();
        let mut total = vec![0.0; rows * in_features];
        for partial in &partials {
            for (slot, value) in total.iter_mut().zip(partial) {
                *slot += value;
            }
        }
        for (slot, value) in grad_input.iter_mut().zip(&total) {
            *slot += value;
        }
        return;
    }
    grad_input
        .par_chunks_mut(BATCH_ROWS * in_features)
        .zip(grad_output.par_chunks(BATCH_ROWS * out_features))
        .for_each(|(gx, g)| {
            let n = g.len() / out_features;
            faer::linalg::matmul::matmul(
                MatMut::from_row_major_slice_mut(gx, n, in_features),
                Accum::Add,
                MatRef::from_row_major_slice(g, n, out_features),
                w,
                1.0,
                Par::Seq,
            );
        });
}

/// `ΔW += gᵀ · x` (`out × in`, row-major) over every row of the blocks: the
/// weight cotangent. The reduction over rows stays inside one `faer` call;
/// the parallelism is over [`BATCH_ROWS`]-row slabs of `ΔW`, so the sum order
/// does not depend on the thread count.
pub(crate) fn weight_gradient(
    grad_output: &[f64],
    input: &[f64],
    out_features: usize,
    in_features: usize,
    grad_weights: &mut [f64],
) {
    use faer::{Accum, MatMut, MatRef, Par};
    use rayon::prelude::*;
    let rows = input.len() / in_features.max(1);
    debug_assert_eq!(grad_output.len(), rows * out_features);
    debug_assert_eq!(grad_weights.len(), out_features * in_features);
    if rows == 0 {
        return;
    }
    let g = MatRef::from_row_major_slice(grad_output, rows, out_features).transpose();
    let x = MatRef::from_row_major_slice(input, rows, in_features);
    grad_weights
        .par_chunks_mut(BATCH_ROWS * in_features)
        .enumerate()
        .for_each(|(chunk, dw)| {
            let start = chunk * BATCH_ROWS;
            let n = dw.len() / in_features;
            faer::linalg::matmul::matmul(
                MatMut::from_row_major_slice_mut(dw, n, in_features),
                Accum::Add,
                g.subrows(start, n),
                x,
                1.0,
                Par::Seq,
            );
        });
}

/// A dense layer `y = W x + b`, storing only where its parameters live.
///
/// # The bias is optional, and that is a physics constraint
///
/// A bias is fine on a rotation-INVARIANT quantity (an `l = 0` feature): adding
/// a constant to something that does not transform leaves it not transforming.
/// It is fatal on an `l ≥ 1` feature, where a rotation mixes the `m` components:
/// the message rotates, the constant does not, and the sum is no longer
/// covariant. The symptom is a model whose predictions drift by a fraction of a
/// percent when the input file is rotated — measurable, but far too small to
/// look like a bug and invisible to any loss curve.
#[derive(Clone, Debug, PartialEq)]
pub struct Linear {
    pub in_features: usize,
    pub out_features: usize,
    /// Offset of `W` (row-major, `out × in`) in the model's flat parameter
    /// vector. `b`, when present, follows immediately after.
    pub offset: usize,
    /// See the type docs: only permissible on rotation-invariant features.
    pub use_bias: bool,
}

impl Linear {
    /// A layer WITH a bias. Only for `l = 0` features and for ordinary MLPs.
    pub fn new(in_features: usize, out_features: usize, offset: usize) -> Self {
        Self {
            in_features,
            out_features,
            offset,
            use_bias: true,
        }
    }

    /// A bias-free layer, for equivariant `l ≥ 1` features.
    pub fn without_bias(in_features: usize, out_features: usize, offset: usize) -> Self {
        Self {
            in_features,
            out_features,
            offset,
            use_bias: false,
        }
    }

    /// Number of parameters: `out × in` weights, plus `out` biases if used.
    pub fn parameter_count(&self) -> usize {
        self.out_features * self.in_features + if self.use_bias { self.out_features } else { 0 }
    }

    /// The weight slice `W` (row-major, `out × in`) within the flat vector.
    pub fn weights<'a>(&self, parameters: &'a [f64]) -> &'a [f64] {
        &parameters[self.offset..self.offset + self.out_features * self.in_features]
    }

    /// The bias slice, or an empty one when the layer has none.
    pub fn biases<'a>(&self, parameters: &'a [f64]) -> &'a [f64] {
        if !self.use_bias {
            return &[];
        }
        let start = self.offset + self.out_features * self.in_features;
        &parameters[start..start + self.out_features]
    }

    /// `y = W x + b`.
    pub fn forward(&self, parameters: &[f64], input: &[f64], output: &mut [f64]) {
        debug_assert_eq!(input.len(), self.in_features);
        debug_assert_eq!(output.len(), self.out_features);
        let weights = self.weights(parameters);
        let biases = self.biases(parameters);
        if self.in_features >= 64 && self.out_features >= 16 {
            use faer::{Accum, MatMut, MatRef, Par};
            faer::linalg::matmul::matmul(
                MatMut::from_row_major_slice_mut(output, self.out_features, 1),
                Accum::Replace,
                MatRef::from_row_major_slice(weights, self.out_features, self.in_features),
                MatRef::from_row_major_slice(input, self.in_features, 1),
                1.0,
                Par::Seq,
            );
            if self.use_bias {
                for (value, bias) in output.iter_mut().zip(biases) {
                    *value += bias;
                }
            }
            return;
        }
        for (row, slot) in output.iter_mut().enumerate() {
            let start = row * self.in_features;
            let mut sum = if self.use_bias { biases[row] } else { 0.0 };
            for (column, value) in input.iter().enumerate() {
                sum += weights[start + column] * value;
            }
            *slot = sum;
        }
    }

    /// `y = W x + b` for every row of a row-major `rows × in` block
    /// ([`rows_times_weights_t`], then the bias).
    pub(crate) fn forward_rows(&self, parameters: &[f64], input: &[f64], output: &mut [f64]) {
        if self.in_features < 32 || self.out_features < 8 {
            for (x, y) in input
                .chunks_exact(self.in_features)
                .zip(output.chunks_exact_mut(self.out_features))
            {
                self.forward(parameters, x, y);
            }
            return;
        }
        rows_times_weights_t(
            self.weights(parameters),
            self.out_features,
            self.in_features,
            input,
            output,
            false,
        );
        if self.use_bias {
            let biases = self.biases(parameters);
            for row in output.chunks_exact_mut(self.out_features) {
                for (value, bias) in row.iter_mut().zip(biases) {
                    *value += bias;
                }
            }
        }
    }

    /// [`Self::forward_rows`] for a SMALL row block on the calling thread: one
    /// sequential `faer` product (the scalar rows below the narrow widths),
    /// no task split. The fused edge sweeps call it from inside their own
    /// per-atom tasks, one block per atom.
    pub(crate) fn forward_rows_seq(&self, parameters: &[f64], input: &[f64], output: &mut [f64]) {
        use faer::{Accum, MatMut, MatRef, Par};
        if self.in_features < 32 || self.out_features < 8 {
            for (x, y) in input
                .chunks_exact(self.in_features)
                .zip(output.chunks_exact_mut(self.out_features))
            {
                self.forward(parameters, x, y);
            }
            return;
        }
        let rows = input.len() / self.in_features;
        faer::linalg::matmul::matmul(
            MatMut::from_row_major_slice_mut(output, rows, self.out_features),
            Accum::Replace,
            MatRef::from_row_major_slice(input, rows, self.in_features),
            MatRef::from_row_major_slice(
                self.weights(parameters),
                self.out_features,
                self.in_features,
            )
            .transpose(),
            1.0,
            Par::Seq,
        );
        if self.use_bias {
            let biases = self.biases(parameters);
            for row in output.chunks_exact_mut(self.out_features) {
                for (value, bias) in row.iter_mut().zip(biases) {
                    *value += bias;
                }
            }
        }
    }

    /// `y = W x` for a SMALL row block on the calling thread, WITHOUT the
    /// bias: the tangent of [`Self::forward_rows_seq`] (a bias is constant).
    pub(crate) fn linear_rows_seq(&self, parameters: &[f64], input: &[f64], output: &mut [f64]) {
        use faer::{Accum, MatMut, MatRef, Par};
        let weights = self.weights(parameters);
        if self.in_features < 32 || self.out_features < 8 {
            for (x, y) in input
                .chunks_exact(self.in_features)
                .zip(output.chunks_exact_mut(self.out_features))
            {
                for (row, target) in y.iter_mut().enumerate() {
                    let mut sum = 0.0;
                    for col in 0..self.in_features {
                        sum += weights[row * self.in_features + col] * x[col];
                    }
                    *target = sum;
                }
            }
            return;
        }
        let rows = input.len() / self.in_features;
        faer::linalg::matmul::matmul(
            MatMut::from_row_major_slice_mut(output, rows, self.out_features),
            Accum::Replace,
            MatRef::from_row_major_slice(input, rows, self.in_features),
            MatRef::from_row_major_slice(weights, self.out_features, self.in_features).transpose(),
            1.0,
            Par::Seq,
        );
    }

    /// `gx += g W` for a SMALL row block on the calling thread (the input
    /// cotangent of [`Self::forward_rows_seq`]); the narrow widths keep the
    /// scalar order of [`rows_times_weights`].
    pub(crate) fn input_cotangent_seq(
        &self,
        parameters: &[f64],
        grad_output: &[f64],
        grad_input: &mut [f64],
    ) {
        use faer::{Accum, MatMut, MatRef, Par};
        let weights = self.weights(parameters);
        let rows = grad_output.len() / self.out_features.max(1);
        if self.in_features < 32 || self.out_features < 8 {
            for (g, gx) in grad_output
                .chunks_exact(self.out_features)
                .zip(grad_input.chunks_exact_mut(self.in_features))
            {
                for row in 0..self.out_features {
                    for col in 0..self.in_features {
                        gx[col] += weights[row * self.in_features + col] * g[row];
                    }
                }
            }
            return;
        }
        faer::linalg::matmul::matmul(
            MatMut::from_row_major_slice_mut(grad_input, rows, self.in_features),
            Accum::Add,
            MatRef::from_row_major_slice(grad_output, rows, self.out_features),
            MatRef::from_row_major_slice(weights, self.out_features, self.in_features),
            1.0,
            Par::Seq,
        );
    }

    /// The row-stacked reverse of [`Self::forward_rows`]: `gx += g W` for every
    /// row, and — only when `WEIGHTS` — `∂L/∂W += gᵀ x`, `∂L/∂b += Σ_rows g`.
    /// The input cotangent is computed by the same code either way, so the
    /// weight sweep and the inference sweep agree bit for bit on it.
    pub(crate) fn backward_rows<const WEIGHTS: bool>(
        &self,
        parameters: &[f64],
        input: &[f64],
        grad_output: &[f64],
        grad_parameters: &mut [f64],
        grad_input: &mut [f64],
    ) {
        rows_times_weights(
            self.weights(parameters),
            self.out_features,
            self.in_features,
            grad_output,
            grad_input,
        );
        if WEIGHTS {
            let weights_len = self.out_features * self.in_features;
            weight_gradient(
                grad_output,
                input,
                self.out_features,
                self.in_features,
                &mut grad_parameters[self.offset..self.offset + weights_len],
            );
            if self.use_bias {
                let start = self.offset + weights_len;
                let bias = &mut grad_parameters[start..start + self.out_features];
                for row in grad_output.chunks_exact(self.out_features) {
                    for (slot, g) in bias.iter_mut().zip(row) {
                        *slot += g;
                    }
                }
            }
        }
    }

    /// Accumulate `∂L/∂W`, `∂L/∂b` and `∂L/∂x` from `∂L/∂y`.
    ///
    /// Accumulates rather than assigns: one layer is applied to many atoms and
    /// many edges in a single forward pass, and every application contributes to
    /// the same shared weights. Assigning would keep only the last one, and the
    /// resulting gradient would be right in shape, wrong in magnitude, and would
    /// still train.
    pub fn backward(
        &self,
        parameters: &[f64],
        input: &[f64],
        grad_output: &[f64],
        grad_parameters: &mut [f64],
        grad_input: &mut [f64],
    ) {
        self.backward_impl::<true>(parameters, input, grad_output, grad_parameters, grad_input);
    }

    pub(crate) fn backward_impl<const WEIGHTS: bool>(
        &self,
        parameters: &[f64],
        input: &[f64],
        grad_output: &[f64],
        grad_parameters: &mut [f64],
        grad_input: &mut [f64],
    ) {
        debug_assert_eq!(input.len(), self.in_features);
        debug_assert_eq!(grad_output.len(), self.out_features);
        debug_assert_eq!(grad_input.len(), self.in_features);
        let weights = self.weights(parameters);
        let bias_start = self.offset + self.out_features * self.in_features;
        if !WEIGHTS && self.in_features >= 64 && self.out_features >= 16 {
            use faer::{Accum, MatMut, MatRef, Par};
            faer::linalg::matmul::matmul(
                MatMut::from_row_major_slice_mut(grad_input, self.in_features, 1),
                Accum::Add,
                MatRef::from_row_major_slice(weights, self.out_features, self.in_features)
                    .transpose(),
                MatRef::from_row_major_slice(grad_output, self.out_features, 1),
                1.0,
                Par::Seq,
            );
            return;
        }
        for (row, &upstream) in grad_output.iter().enumerate() {
            if upstream == 0.0 {
                continue;
            }
            let start = row * self.in_features;
            if WEIGHTS && self.use_bias {
                grad_parameters[bias_start + row] += upstream;
            }
            for (column, value) in input.iter().enumerate() {
                if WEIGHTS {
                    grad_parameters[self.offset + start + column] += upstream * value;
                }
                grad_input[column] += upstream * weights[start + column];
            }
        }
    }
}

/// A stack of `Linear` layers with SiLU between them and none after the last.
///
/// No activation on the output: the readout head must be able to emit any real
/// value (it is squashed by [`super::bound`] afterwards), and a saturating
/// activation there would cap the model's expressiveness twice over.
#[derive(Clone, Debug, PartialEq)]
pub struct Mlp {
    pub layers: Vec<Linear>,
}

impl Mlp {
    /// Build an MLP over `widths = [in, hidden…, out]`, allocating parameters
    /// from `offset` onward. Returns the MLP and the next free offset.
    pub fn new(widths: &[usize], offset: usize) -> (Self, usize) {
        assert!(
            widths.len() >= 2,
            "an MLP needs at least an input and output"
        );
        let mut layers = Vec::with_capacity(widths.len() - 1);
        let mut cursor = offset;
        for pair in widths.windows(2) {
            let layer = Linear::new(pair[0], pair[1], cursor);
            cursor += layer.parameter_count();
            layers.push(layer);
        }
        (Self { layers }, cursor)
    }

    /// Total parameters across every layer.
    pub fn parameter_count(&self) -> usize {
        self.layers
            .iter()
            .map(|layer| layer.parameter_count())
            .sum()
    }

    /// Input width (the first layer's).
    pub fn in_features(&self) -> usize {
        self.layers[0].in_features
    }

    /// Output width (the last layer's).
    pub fn out_features(&self) -> usize {
        self.layers[self.layers.len() - 1].out_features
    }

    /// Forward pass, recording every layer's INPUT in `cache` for the backward
    /// pass. `cache` is cleared first and ends with `layers.len()` entries.
    pub fn forward(
        &self,
        parameters: &[f64],
        input: &[f64],
        cache: &mut Vec<Vec<f64>>,
    ) -> Vec<f64> {
        self.forward_maybe_cached(parameters, input, cache, true)
    }

    pub(crate) fn forward_maybe_cached(
        &self,
        parameters: &[f64],
        input: &[f64],
        cache: &mut Vec<Vec<f64>>,
        keep_cache: bool,
    ) -> Vec<f64> {
        cache.clear();
        let mut current = input.to_vec();
        for (index, layer) in self.layers.iter().enumerate() {
            if keep_cache {
                cache.push(current.clone());
            }
            let mut next = vec![0.0; layer.out_features];
            layer.forward(parameters, &current, &mut next);
            if index + 1 < self.layers.len() {
                super::simd::silu_assign(&mut next);
            }
            current = next;
        }
        current
    }

    /// Row-stacked forward pass ([`Linear::forward_rows`] per layer, SiLU
    /// between them): `input` is `rows × in`, the result `rows × out`. With
    /// `keep_cache` every layer's input block and every hidden layer's
    /// PRE-activation block are kept for [`Self::backward_rows`].
    pub(crate) fn forward_rows(
        &self,
        parameters: &[f64],
        input: &[f64],
        keep_cache: bool,
    ) -> (Vec<f64>, MlpRowsCache) {
        let (hidden, mut cache) = self.forward_rows_hidden(parameters, input, keep_cache);
        let last = &self.layers[self.layers.len() - 1];
        let rows = hidden.len() / last.in_features;
        let mut output = vec![0.0; rows * last.out_features];
        last.forward_rows(parameters, &hidden, &mut output);
        if keep_cache {
            cache.inputs.push(hidden);
        }
        (output, cache)
    }

    /// [`Self::forward_rows`] up to, not including, the LAST layer: returns
    /// that layer's row-stacked input (the last hidden activation). The cache
    /// holds every earlier layer's input and pre-activation; a caller that
    /// keeps it pushes the returned block as the last layer's input, and the
    /// cache is then exactly [`Self::forward_rows`]'s. The fused edge sweeps
    /// apply the (wide) last layer themselves, one atom's rows at a time.
    pub(crate) fn forward_rows_hidden(
        &self,
        parameters: &[f64],
        input: &[f64],
        keep_cache: bool,
    ) -> (Vec<f64>, MlpRowsCache) {
        let rows = input.len() / self.in_features();
        let mut cache = MlpRowsCache::default();
        let mut current = input.to_vec();
        for layer in &self.layers[..self.layers.len() - 1] {
            let mut next = vec![0.0; rows * layer.out_features];
            layer.forward_rows(parameters, &current, &mut next);
            if keep_cache {
                cache.inputs.push(std::mem::take(&mut current));
                cache.pre.push(next.clone());
            }
            super::simd::silu_assign(&mut next);
            current = next;
        }
        (current, cache)
    }

    /// `∂L/∂input` of the rows `rows` of a kept [`Self::forward_rows`] cache,
    /// given their `rows.len() × out` output cotangent, on the calling thread
    /// (no task split, no weight cotangent): the per-atom reverse of the fused
    /// edge sweeps.
    pub(crate) fn input_cotangent_rows_seq(
        &self,
        parameters: &[f64],
        cache: &MlpRowsCache,
        rows: &[usize],
        grad_output: &[f64],
    ) -> Vec<f64> {
        debug_assert_eq!(cache.inputs.len(), self.layers.len());
        let mut upstream = grad_output.to_vec();
        for index in (0..self.layers.len()).rev() {
            let layer = &self.layers[index];
            if index + 1 < self.layers.len() {
                let width = layer.out_features;
                let pre = &cache.pre[index];
                for (block, &row) in upstream.chunks_exact_mut(width).zip(rows) {
                    super::simd::mul_silu_derivative(block, &pre[row * width..(row + 1) * width]);
                }
            }
            let mut grad_input = vec![0.0; rows.len() * layer.in_features];
            layer.input_cotangent_seq(parameters, &upstream, &mut grad_input);
            upstream = grad_input;
        }
        upstream
    }

    /// Reverse of [`Self::forward_rows`]: returns `∂L/∂input` (`rows × in`)
    /// and, when `WEIGHTS`, accumulates `∂L/∂θ`.
    pub(crate) fn backward_rows<const WEIGHTS: bool>(
        &self,
        parameters: &[f64],
        cache: &MlpRowsCache,
        grad_output: &[f64],
        grad_parameters: &mut [f64],
    ) -> Vec<f64> {
        debug_assert_eq!(cache.inputs.len(), self.layers.len());
        let mut upstream = grad_output.to_vec();
        for index in (0..self.layers.len()).rev() {
            let layer = &self.layers[index];
            if index + 1 < self.layers.len() {
                super::simd::mul_silu_derivative(&mut upstream, &cache.pre[index]);
            }
            let input = &cache.inputs[index];
            let mut grad_input = vec![0.0; input.len()];
            layer.backward_rows::<WEIGHTS>(
                parameters,
                input,
                &upstream,
                grad_parameters,
                &mut grad_input,
            );
            upstream = grad_input;
        }
        upstream
    }

    /// Backward pass. Returns `∂L/∂input` and accumulates into
    /// `grad_parameters`.
    pub fn backward(
        &self,
        parameters: &[f64],
        cache: &[Vec<f64>],
        grad_output: &[f64],
        grad_parameters: &mut [f64],
    ) -> Vec<f64> {
        self.backward_impl::<true>(parameters, cache, grad_output, grad_parameters)
    }

    pub(crate) fn backward_impl<const WEIGHTS: bool>(
        &self,
        parameters: &[f64],
        cache: &[Vec<f64>],
        grad_output: &[f64],
        grad_parameters: &mut [f64],
    ) -> Vec<f64> {
        debug_assert_eq!(cache.len(), self.layers.len());
        let mut upstream = grad_output.to_vec();
        for index in (0..self.layers.len()).rev() {
            let layer = &self.layers[index];
            let layer_input = &cache[index];
            // The activation sits AFTER this layer for every layer but the
            // last, so its derivative has to be applied before the linear
            // backward — and it needs the PRE-activation, which is recovered by
            // re-running the linear forward rather than stored. Storing it would
            // double the cache; recomputing costs one matrix-vector product on a
            // layer whose forward pass was already one.
            if index + 1 < self.layers.len() {
                let mut pre = vec![0.0; layer.out_features];
                layer.forward(parameters, layer_input, &mut pre);
                super::simd::mul_silu_derivative(&mut upstream, &pre);
            }
            let mut grad_input = vec![0.0; layer.in_features];
            layer.backward_impl::<WEIGHTS>(
                parameters,
                layer_input,
                &upstream,
                grad_parameters,
                &mut grad_input,
            );
            upstream = grad_input;
        }
        upstream
    }
}

/// What [`Mlp::forward_rows`] keeps for [`Mlp::backward_rows`]: per layer
/// the row-stacked INPUT block, per hidden layer the PRE-activation block.
#[derive(Clone, Debug, Default)]
pub(crate) struct MlpRowsCache {
    pub(crate) inputs: Vec<Vec<f64>>,
    pub(crate) pre: Vec<Vec<f64>>,
}

/// A cheap deterministic pseudo-random stream for initialization and tests.
///
/// `Math::random` is unavailable and a real RNG dependency is not worth it:
/// initialization needs reproducibility far more than it needs statistical
/// quality, and a seeded checkpoint that cannot be reproduced from its seed is
/// a checkpoint nobody can debug.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    /// A stream seeded so that the same seed always replays the same draws.
    pub fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    /// The seed of a stream that goes on where this one stands.
    pub fn state(&self) -> u64 {
        self.state
    }

    /// The next raw 64-bit draw.
    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform on `[-1, 1)`.
    pub fn next_symmetric(&mut self) -> f64 {
        let bits = self.next_u64() >> 11;
        2.0 * (bits as f64 / (1u64 << 53) as f64) - 1.0
    }

    /// Approximately standard normal, by summing 12 uniforms (Irwin–Hall).
    pub fn next_normal(&mut self) -> f64 {
        let mut sum = 0.0;
        for _ in 0..12 {
            sum += 0.5 * (self.next_symmetric() + 1.0);
        }
        sum - 6.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// SiLU's derivative matches a finite difference, including where it is
    /// negative.
    ///
    /// SiLU is non-monotonic — it dips below zero around `x ≈ −1.28` — and a
    /// derivative implemented as if it were monotonic (for instance by dropping
    /// the `x·(1−σ)` term) matches on the positive side and fails there.
    #[test]
    fn the_silu_derivative_matches_a_finite_difference() {
        let step = 1.0e-6;
        for &x in &[-8.0, -2.0, -1.28, -0.5, 0.0, 0.5, 2.0, 8.0] {
            let analytic = silu_derivative(x);
            let numerical = (silu(x + step) - silu(x - step)) / (2.0 * step);
            assert!(
                (analytic - numerical).abs() < 1.0e-8,
                "SiLU'({x}) = {analytic:.12} vs FD {numerical:.12}"
            );
        }
        assert!(
            silu(-1.28) < 0.0,
            "SiLU must dip below zero, or this test is not exercising the non-monotonic region"
        );
    }

    /// A `Linear`'s VJP matches a finite difference — in the INPUT and in every
    /// parameter.
    ///
    /// Checked against a random cotangent rather than one output at a time: a
    /// VJP can be correct on the diagonal and transposed off it, and
    /// output-by-output checks on a symmetric test case would not notice.
    #[test]
    fn the_linear_vjp_matches_a_finite_difference() {
        let mut rng = SplitMix64::new(7);
        let layer = Linear::new(5, 3, 0);
        let mut parameters: Vec<f64> = (0..layer.parameter_count())
            .map(|_| rng.next_symmetric())
            .collect();
        let input: Vec<f64> = (0..5).map(|_| rng.next_symmetric()).collect();
        let cotangent: Vec<f64> = (0..3).map(|_| rng.next_symmetric()).collect();

        let loss = |parameters: &[f64], input: &[f64]| {
            let mut output = vec![0.0; 3];
            layer.forward(parameters, input, &mut output);
            output
                .iter()
                .zip(cotangent.iter())
                .map(|(a, b)| a * b)
                .sum::<f64>()
        };

        let mut grad_parameters = vec![0.0; layer.parameter_count()];
        let mut grad_input = vec![0.0; 5];
        layer.backward(
            &parameters,
            &input,
            &cotangent,
            &mut grad_parameters,
            &mut grad_input,
        );

        let step = 1.0e-6;
        for index in 0..layer.parameter_count() {
            let original = parameters[index];
            parameters[index] = original + step;
            let plus = loss(&parameters, &input);
            parameters[index] = original - step;
            let minus = loss(&parameters, &input);
            parameters[index] = original;
            let numerical = (plus - minus) / (2.0 * step);
            assert!(
                (grad_parameters[index] - numerical).abs() < 1.0e-7,
                "dL/dp[{index}] = {:.12} vs FD {numerical:.12}",
                grad_parameters[index]
            );
        }
        let mut shifted = input.clone();
        for index in 0..5 {
            let original = shifted[index];
            shifted[index] = original + step;
            let plus = loss(&parameters, &shifted);
            shifted[index] = original - step;
            let minus = loss(&parameters, &shifted);
            shifted[index] = original;
            let numerical = (plus - minus) / (2.0 * step);
            assert!(
                (grad_input[index] - numerical).abs() < 1.0e-7,
                "dL/dx[{index}] = {:.12} vs FD {numerical:.12}",
                grad_input[index]
            );
        }
    }

    /// A multi-layer MLP's VJP matches a finite difference through the
    /// activations.
    ///
    /// This is where a hand-written backward pass usually breaks: the
    /// activation derivative has to be applied at the PRE-activation of the
    /// layer it follows, and applying it at the post-activation, or off by one
    /// layer, gives a gradient that is the right size and points somewhere
    /// else. Training would still descend, to a different place.
    #[test]
    fn the_mlp_vjp_matches_a_finite_difference_through_the_activations() {
        let mut rng = SplitMix64::new(11);
        let (mlp, total) = Mlp::new(&[4, 7, 6, 3], 0);
        assert_eq!(total, mlp.parameter_count());
        let mut parameters: Vec<f64> = (0..total).map(|_| 0.5 * rng.next_symmetric()).collect();
        let input: Vec<f64> = (0..4).map(|_| rng.next_symmetric()).collect();
        let cotangent: Vec<f64> = (0..3).map(|_| rng.next_symmetric()).collect();

        let loss = |parameters: &[f64], input: &[f64]| {
            let mut cache = Vec::new();
            let output = mlp.forward(parameters, input, &mut cache);
            output
                .iter()
                .zip(cotangent.iter())
                .map(|(a, b)| a * b)
                .sum::<f64>()
        };

        let mut cache = Vec::new();
        mlp.forward(&parameters, &input, &mut cache);
        let mut grad_parameters = vec![0.0; total];
        let grad_input = mlp.backward(&parameters, &cache, &cotangent, &mut grad_parameters);

        let step = 1.0e-6;
        for index in 0..total {
            let original = parameters[index];
            parameters[index] = original + step;
            let plus = loss(&parameters, &input);
            parameters[index] = original - step;
            let minus = loss(&parameters, &input);
            parameters[index] = original;
            let numerical = (plus - minus) / (2.0 * step);
            assert!(
                (grad_parameters[index] - numerical).abs() < 1.0e-7 * (1.0 + numerical.abs()),
                "dL/dp[{index}] = {:.12} vs FD {numerical:.12}",
                grad_parameters[index]
            );
        }
        let mut shifted = input.clone();
        for index in 0..4 {
            let original = shifted[index];
            shifted[index] = original + step;
            let plus = loss(&parameters, &shifted);
            shifted[index] = original - step;
            let minus = loss(&parameters, &shifted);
            shifted[index] = original;
            let numerical = (plus - minus) / (2.0 * step);
            assert!(
                (grad_input[index] - numerical).abs() < 1.0e-7 * (1.0 + numerical.abs()),
                "dL/dx[{index}] = {:.12} vs FD {numerical:.12}",
                grad_input[index]
            );
        }
    }

    /// `Linear::backward` ACCUMULATES.
    ///
    /// One layer is applied to every atom and every edge in a forward pass, and
    /// all of those contribute to the same shared weights. A backward pass that
    /// assigned instead of accumulating would keep only the last contribution:
    /// a gradient of the right shape and the wrong magnitude, which trains.
    #[test]
    fn the_backward_pass_accumulates_across_applications() {
        let layer = Linear::new(2, 2, 0);
        let parameters = vec![1.0, 0.0, 0.0, 1.0, 0.0, 0.0];
        let cotangent = [1.0, 1.0];
        let mut grad = vec![0.0; layer.parameter_count()];
        let mut grad_input = vec![0.0; 2];

        layer.backward(
            &parameters,
            &[1.0, 0.0],
            &cotangent,
            &mut grad,
            &mut grad_input,
        );
        let after_one = grad.clone();
        layer.backward(
            &parameters,
            &[1.0, 0.0],
            &cotangent,
            &mut grad,
            &mut grad_input,
        );

        for (index, (single, double)) in after_one.iter().zip(grad.iter()).enumerate() {
            assert!(
                (double - 2.0 * single).abs() < 1.0e-15,
                "parameter {index}: one application gave {single}, two gave {double}; the \
                 backward pass is not accumulating"
            );
        }
    }

    /// The initializer is reproducible from its seed.
    ///
    /// A checkpoint that records a seed but cannot be rebuilt from it is a
    /// checkpoint nobody can debug.
    #[test]
    fn the_initializer_is_reproducible() {
        let first: Vec<f64> = (0..32).map(|_| SplitMix64::new(42).next_normal()).collect();
        let mut stream = SplitMix64::new(42);
        let second: Vec<f64> = (0..32).map(|_| stream.next_normal()).collect();
        assert_eq!(first[0], second[0]);

        let mut a = SplitMix64::new(2024);
        let mut b = SplitMix64::new(2024);
        for index in 0..64 {
            assert_eq!(
                a.next_u64(),
                b.next_u64(),
                "two streams with the same seed diverged at draw {index}"
            );
        }
        // And a different seed must give a different stream, or the seed is
        // being ignored.
        let mut c = SplitMix64::new(2025);
        let mut d = SplitMix64::new(2024);
        assert_ne!(c.next_u64(), d.next_u64());
    }

    #[test]
    fn dense_inference_matches_scalar_linear_and_input_adjoint() {
        let layer = Linear::new(96, 80, 0);
        let mut rng = SplitMix64::new(551);
        let p: Vec<_> = (0..layer.parameter_count())
            .map(|_| rng.next_symmetric())
            .collect();
        let x: Vec<_> = (0..96).map(|_| rng.next_symmetric()).collect();
        let g: Vec<_> = (0..80).map(|_| rng.next_symmetric()).collect();
        let mut actual = vec![0.0; 80];
        layer.forward(&p, &x, &mut actual);
        for row in 0..80 {
            let mut expected = layer.biases(&p)[row];
            for col in 0..96 {
                expected += p[row * 96 + col] * x[col];
            }
            assert!((actual[row] - expected).abs() < 2e-13 * (1.0 + expected.abs()));
        }
        let mut gp = vec![0.0; p.len()];
        let mut expected = vec![0.25; 96];
        layer.backward(&p, &x, &g, &mut gp, &mut expected);
        let mut actual = vec![0.25; 96];
        layer.backward_impl::<false>(&p, &x, &g, &mut [], &mut actual);
        for (a, b) in actual.iter().zip(expected) {
            assert!((a - b).abs() < 2e-13 * (1.0 + b.abs()));
        }
    }
    /// The FEATURE-split products of a wide map (output wider than
    /// [`WIDE_FEATURES`], the radial MLP's last layer) give the same bits on one
    /// thread and on four, and the per-row values to round-off, forward and
    /// input cotangent.
    #[test]
    fn wide_feature_split_is_thread_independent_and_the_per_row_map() {
        let (rows, inner, outer) = (150, 64, WIDE_FEATURES + 37);
        assert!(outer >= WIDE_FEATURES);
        let layer = Linear::new(inner, outer, 0);
        let mut rng = SplitMix64::new(4321);
        let parameters: Vec<_> = (0..layer.parameter_count())
            .map(|_| 0.1 * rng.next_symmetric())
            .collect();
        let input: Vec<_> = (0..rows * inner).map(|_| rng.next_symmetric()).collect();
        let cotangent: Vec<_> = (0..rows * outer).map(|_| rng.next_symmetric()).collect();
        let run = |threads: usize| {
            rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .expect("pool")
                .install(|| {
                    let mut output = vec![0.0; rows * outer];
                    layer.forward_rows(&parameters, &input, &mut output);
                    let mut grad_input = vec![0.25; rows * inner];
                    layer.backward_rows::<false>(
                        &parameters,
                        &input,
                        &cotangent,
                        &mut [],
                        &mut grad_input,
                    );
                    (output, grad_input)
                })
        };
        let (output, grad_input) = run(1);
        let parallel = run(4);
        assert_eq!(
            output, parallel.0,
            "wide forward bits depend on the thread count"
        );
        assert_eq!(
            grad_input, parallel.1,
            "wide input-cotangent bits depend on the thread count"
        );
        for row in 0..rows {
            let x = &input[row * inner..(row + 1) * inner];
            let mut expected = vec![0.0; outer];
            layer.forward(&parameters, x, &mut expected);
            for (a, b) in output[row * outer..(row + 1) * outer].iter().zip(&expected) {
                assert!((a - b).abs() < 2e-13 * (1.0 + b.abs()));
            }
            let mut expected_grad = vec![0.25; inner];
            layer.backward_impl::<false>(
                &parameters,
                x,
                &cotangent[row * outer..(row + 1) * outer],
                &mut [],
                &mut expected_grad,
            );
            for (a, b) in grad_input[row * inner..(row + 1) * inner]
                .iter()
                .zip(&expected_grad)
            {
                assert!((a - b).abs() < 2e-12 * (1.0 + b.abs()));
            }
        }
    }

    /// The row-stacked passes ([`Mlp::forward_rows`], [`Mlp::backward_rows`])
    /// are the per-row passes: outputs, input cotangents and the summed
    /// weight cotangent agree with the scalar route to round-off, on a batch
    /// longer than [`BATCH_ROWS`] and an output wider than it (so both the
    /// row chunks and the weight-gradient slabs are exercised). The
    /// inference sweep (`WEIGHTS = false`) returns the same input cotangent
    /// bits as the weight sweep, and one thread and four return the same bits.
    #[test]
    fn row_stacked_mlp_is_the_per_row_mlp_and_thread_independent() {
        let rows = 3 * BATCH_ROWS / 2 + 7;
        let (mlp, count) = Mlp::new(&[64, 130, 72, 17], 0);
        let mut rng = SplitMix64::new(782);
        let parameters: Vec<_> = (0..count).map(|_| 0.1 * rng.next_symmetric()).collect();
        let inputs: Vec<_> = (0..rows * 64).map(|_| rng.next_symmetric()).collect();
        let cotangents: Vec<_> = (0..rows * 17).map(|_| rng.next_symmetric()).collect();
        let run = |threads: usize| {
            rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .expect("pool")
                .install(|| {
                    let (output, cache) = mlp.forward_rows(&parameters, &inputs, true);
                    let mut weights = vec![0.0; count];
                    let grad =
                        mlp.backward_rows::<true>(&parameters, &cache, &cotangents, &mut weights);
                    let inference =
                        mlp.backward_rows::<false>(&parameters, &cache, &cotangents, &mut []);
                    (output, grad, inference, weights)
                })
        };
        let (output, grad, inference, weights) = run(1);
        let parallel = run(4);
        assert_eq!(
            output, parallel.0,
            "forward bits depend on the thread count"
        );
        assert_eq!(
            grad, parallel.1,
            "input cotangent bits depend on the thread count"
        );
        assert_eq!(
            weights, parallel.3,
            "weight cotangent bits depend on the thread count"
        );
        assert_eq!(
            grad, inference,
            "the inference sweep changed the input cotangent"
        );
        let mut scalar_weights = vec![0.0; count];
        for item in 0..rows {
            let x = &inputs[item * 64..(item + 1) * 64];
            let mut scalar_cache = Vec::new();
            let expected = mlp.forward(&parameters, x, &mut scalar_cache);
            for (a, b) in output[item * 17..][..17].iter().zip(&expected) {
                assert!((a - b).abs() < 2e-13 * (1.0 + b.abs()));
            }
            let b = mlp.backward(
                &parameters,
                &scalar_cache,
                &cotangents[item * 17..(item + 1) * 17],
                &mut scalar_weights,
            );
            for (a, b) in grad[item * 64..(item + 1) * 64].iter().zip(b) {
                assert!((a - b).abs() < 2e-13 * (1.0 + b.abs()));
            }
        }
        for (a, b) in weights.iter().zip(scalar_weights) {
            assert!((a - b).abs() < 1e-12 * (1.0 + b.abs()));
        }
        let (uncached, cache) = mlp.forward_rows(&parameters, &inputs, false);
        assert!(cache.inputs.is_empty() && cache.pre.is_empty());
        assert_eq!(output, uncached);
    }
}
