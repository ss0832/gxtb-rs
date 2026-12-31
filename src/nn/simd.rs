// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Explicitly vectorized channel sweeps of the network (design §12 (NN-xTB performance) step 3).
//!
//! The depthwise parts of the model — the edge messages, the symmetric
//! contraction and their reverses — are per-channel multiply-adds that no
//! matrix product can carry. Written as plain loops they compile to the
//! crate's baseline target (SSE2: two lanes, no FMA) and ran at ~20 GFLOP/s
//! on four cores whose dense peak is an order of magnitude higher. These
//! kernels go through `pulp`, the SIMD layer `faer` itself dispatches on:
//! the widest instruction set the CPU offers is selected at RUN time (AVX2 +
//! FMA or wider on x86-64), so the binary stays portable and no `unsafe` is
//! written here.
//!
//! Every kernel is exact up to association: a lane-parallel sum (the dot
//! product) is reduced in the SIMD type's fixed order, which depends on the
//! selected instruction set but never on the thread count or the schedule.
//! Narrow channel counts do not come here (the callers keep their original
//! scalar order for the bit-pinned legacy and fragment gates).

use std::sync::OnceLock;

use pulp::{Arch, Simd, WithSimd};

/// The instruction set, detected once.
pub(crate) fn arch() -> Arch {
    static ARCH: OnceLock<Arch> = OnceLock::new();
    *ARCH.get_or_init(Arch::new)
}

/// `eˣ` in plain arithmetic, without a branch or a library call.
///
/// The network evaluates one exponential per hidden unit and edge. Through
/// the C library that was the largest cost of a small network: a call per
/// value, and on AVX-512 machines a stall each time it follows a `faer`
/// product. This one is inlined into the vectorized loops below and gives the
/// same bits in them as alone, on every machine (no fused operation).
///
/// `x = k ln 2 + r`, `|r| ≤ ln2/2`: a Taylor polynomial of degree 13 in `r`
/// (truncation 4e-18), times `2^k`. Within 2 ulp of the correctly rounded
/// value for `|x| ≤ 708`; clamped outside. NaN stays NaN.
#[inline(always)]
pub(crate) fn exp(x: f64) -> f64 {
    const LIMIT: f64 = 708.0;
    const LN2_HI: f64 = 6.931_471_803_691_238_164_90e-1;
    const LN2_LO: f64 = 1.908_214_929_270_587_700_02e-10;
    // 1.5·2⁵²: adding it rounds to an integer and leaves that integer in the
    // low bits of the sum.
    const SHIFT: f64 = 6_755_399_441_055_744.0;
    let x = if x < -LIMIT { -LIMIT } else { x };
    let x = if x > LIMIT { LIMIT } else { x };
    let shifted = x * std::f64::consts::LOG2_E + SHIFT;
    let k = shifted - SHIFT;
    let r = (x - k * LN2_HI) - k * LN2_LO;
    let mut p = 1.0 / 6_227_020_800.0;
    for c in [
        1.0 / 479_001_600.0,
        1.0 / 39_916_800.0,
        1.0 / 3_628_800.0,
        1.0 / 362_880.0,
        1.0 / 40_320.0,
        1.0 / 5_040.0,
        1.0 / 720.0,
        1.0 / 120.0,
        1.0 / 24.0,
        1.0 / 6.0,
        0.5,
        1.0,
        1.0,
    ] {
        p = p * r + c;
    }
    p * f64::from_bits(shifted.to_bits().wrapping_add(1023) << 52)
}

/// `x ← silu(x)` elementwise ([`super::layers::silu`], the same bits).
pub(crate) fn silu_assign(x: &mut [f64]) {
    struct Silu<'a>(&'a mut [f64]);
    impl WithSimd for Silu<'_> {
        type Output = ();

        #[inline(always)]
        fn with_simd<S: Simd>(self, _: S) {
            for value in self.0 {
                *value = super::layers::silu(*value);
            }
        }
    }
    arch().dispatch(Silu(x));
}

/// `out_i ← out_i · silu'(pre_i)`.
pub(crate) fn mul_silu_derivative(out: &mut [f64], pre: &[f64]) {
    struct Scale<'a>(&'a mut [f64], &'a [f64]);
    impl WithSimd for Scale<'_> {
        type Output = ();

        #[inline(always)]
        fn with_simd<S: Simd>(self, _: S) {
            for (value, &pre) in self.0.iter_mut().zip(self.1) {
                *value *= super::layers::silu_derivative(pre);
            }
        }
    }
    debug_assert_eq!(out.len(), pre.len());
    arch().dispatch(Scale(out, pre));
}

/// `out_i += c · a_i · b_i`.
pub(crate) fn scaled_triple_axpy(c: f64, a: &[f64], b: &[f64], out: &mut [f64]) {
    debug_assert!(a.len() == out.len() && b.len() == out.len());
    arch().dispatch(TripleAxpy { c, a, b, out });
}

/// [`scaled_triple_axpy`] for a list of row triples in ONE dispatch:
/// `out[o..o + width] += c · x[a..a + width] · y[b..b + width]` for every
/// entry `(o, a, b, c)`, in entry order — the same operations, element for
/// element, as one call per entry.
pub(crate) fn triple_rows(
    entries: &[(usize, usize, usize, f64)],
    x: &[f64],
    y: &[f64],
    out: &mut [f64],
    width: usize,
) {
    arch().dispatch(TripleRows {
        entries,
        x,
        y,
        out,
        width,
    });
}

/// `out_i *= x_i`.
pub(crate) fn mul_assign(out: &mut [f64], x: &[f64]) {
    debug_assert_eq!(out.len(), x.len());
    arch().dispatch(MulAssign { out, x });
}

/// One CG entry of the reverse edge sweep in one pass over the channels:
/// `grad_w_i += c·u_i·l_i`, `share_i += c·u_i·w_i`, and the returned
/// `Σ_i u_i w_i l_i`.
pub(crate) fn fused_edge_sweep(
    c: f64,
    u: &[f64],
    w: &[f64],
    l: &[f64],
    grad_w: &mut [f64],
    share: &mut [f64],
) -> f64 {
    debug_assert!(u.len() == w.len() && u.len() == l.len());
    debug_assert!(grad_w.len() == u.len() && share.len() == u.len());
    arch().dispatch(FusedEdge {
        c,
        u,
        w,
        l,
        grad_w,
        share,
    })
}

/// SIMD vectors per channel block of the edge kernels: 16 channels on AVX2,
/// 32 on AVX-512. A block of every row an edge touches (its radial weights,
/// the source's lifted features and cotangent, the target's A block and
/// cotangent) stays in L1 while ALL of the edge's entries are swept; a
/// whole-row sweep per entry instead streams ~190 KB per edge from L2 at the
/// unified width.
const BLOCK_VECTORS: usize = 4;

/// One edge's message, channel-blocked: `out[m3] += c_e · w[p] ⊙ l[m1]` for
/// every entry `e = (p, m1, m3)`. `entries` must be SORTED BY `m3` (a run of
/// equal `m3` accumulates in registers and is added to its output row once
/// per block). `w` is `[path][k]`, `l` and `out` `[component][k]`.
pub(crate) fn edge_message(
    entries: &[[u32; 3]],
    coefficients: &[f64],
    w: &[f64],
    l: &[f64],
    k: usize,
    out: &mut [f64],
) {
    debug_assert_eq!(entries.len(), coefficients.len());
    debug_assert!(entries.windows(2).all(|pair| pair[0][2] <= pair[1][2]));
    arch().dispatch(EdgeMessage {
        entries,
        coefficients,
        w,
        l,
        k,
        out,
    });
}

/// The reverse of [`edge_message`] for one edge, channel-blocked: for every
/// entry `e = (p, m1, m3)` with weight `h_e`, `g[p] += h_e · u[m3] ⊙ l[m1]`,
/// `share[m1] += h_e · u[m3] ⊙ w[p]` and `dots[e] = Σ_c u[m3] w[p] l[m1]`.
/// `entries` must be SORTED BY `p` (a run of equal `p` accumulates its `g`
/// block in registers). `u` is the target's `[component][k]` cotangent,
/// `g` `[path][k]`, `share` the source's `[component][k]` cotangent.
pub(crate) fn edge_message_reverse(
    entries: &[[u32; 3]],
    weights: &[f64],
    rows: EdgeRows<'_>,
    k: usize,
    g: &mut [f64],
    share: &mut [f64],
    dots: &mut [f64],
) {
    let EdgeRows { u, w, l } = rows;
    debug_assert!(entries.len() == weights.len() && entries.len() == dots.len());
    debug_assert!(entries.windows(2).all(|pair| pair[0][0] <= pair[1][0]));
    arch().dispatch(EdgeMessageReverse {
        entries,
        weights,
        u,
        w,
        l,
        k,
        g,
        share,
        dots,
    });
}

/// The rows one edge's reverse reads: the target's A cotangent `u`
/// (`[component][k]`), the edge's radial weights `w` (`[path][k]`) and the
/// source's lifted features `l` (`[component][k]`).
pub(crate) struct EdgeRows<'a> {
    pub(crate) u: &'a [f64],
    pub(crate) w: &'a [f64],
    pub(crate) l: &'a [f64],
}

/// `out += acc`, one block.
#[inline(always)]
fn add_block<S: Simd>(simd: S, out: &mut [f64], acc: &[S::f64s]) {
    let (out, _) = S::as_mut_simd_f64s(out);
    for (slot, &value) in out.iter_mut().zip(acc) {
        *slot = simd.add_f64s(*slot, value);
    }
}

struct EdgeMessage<'a> {
    entries: &'a [[u32; 3]],
    coefficients: &'a [f64],
    w: &'a [f64],
    l: &'a [f64],
    k: usize,
    out: &'a mut [f64],
}

impl WithSimd for EdgeMessage<'_> {
    type Output = ();

    #[inline(always)]
    fn with_simd<S: Simd>(self, simd: S) -> Self::Output {
        let Self {
            entries,
            coefficients,
            w,
            l,
            k,
            out,
        } = self;
        let lanes = S::F64_LANES;
        let block = BLOCK_VECTORS * lanes;
        let full = if k % lanes == 0 { k / block * block } else { 0 };
        let zero = simd.splat_f64s(0.0);
        let mut start = 0;
        while start < full && !entries.is_empty() {
            let mut acc = [zero; BLOCK_VECTORS];
            let mut current = entries[0][2] as usize;
            for (entry, &c) in entries.iter().zip(coefficients) {
                let (p, m1, m3) = (entry[0] as usize, entry[1] as usize, entry[2] as usize);
                if m3 != current {
                    add_block(simd, &mut out[current * k + start..][..block], &acc);
                    acc = [zero; BLOCK_VECTORS];
                    current = m3;
                }
                let c = simd.splat_f64s(c);
                let (wv, _) = S::as_simd_f64s(&w[p * k + start..][..block]);
                let (lv, _) = S::as_simd_f64s(&l[m1 * k + start..][..block]);
                for ((slot, &x), &y) in acc.iter_mut().zip(wv).zip(lv) {
                    *slot = simd.mul_add_e_f64s(simd.mul_f64s(c, x), y, *slot);
                }
            }
            add_block(simd, &mut out[current * k + start..][..block], &acc);
            start += block;
        }
        for channel in full..k {
            for (entry, &c) in entries.iter().zip(coefficients) {
                let (p, m1, m3) = (entry[0] as usize, entry[1] as usize, entry[2] as usize);
                out[m3 * k + channel] += c * w[p * k + channel] * l[m1 * k + channel];
            }
        }
    }
}

struct EdgeMessageReverse<'a> {
    entries: &'a [[u32; 3]],
    weights: &'a [f64],
    u: &'a [f64],
    w: &'a [f64],
    l: &'a [f64],
    k: usize,
    g: &'a mut [f64],
    share: &'a mut [f64],
    dots: &'a mut [f64],
}

impl WithSimd for EdgeMessageReverse<'_> {
    type Output = ();

    #[inline(always)]
    fn with_simd<S: Simd>(self, simd: S) -> Self::Output {
        let Self {
            entries,
            weights,
            u,
            w,
            l,
            k,
            g,
            share,
            dots,
        } = self;
        let lanes = S::F64_LANES;
        let block = BLOCK_VECTORS * lanes;
        let full = if k % lanes == 0 { k / block * block } else { 0 };
        let zero = simd.splat_f64s(0.0);
        let mut sums = vec![zero; entries.len()];
        let mut start = 0;
        while start < full && !entries.is_empty() {
            let mut acc = [zero; BLOCK_VECTORS];
            let mut current = entries[0][0] as usize;
            for ((entry, &h), sum) in entries.iter().zip(weights).zip(sums.iter_mut()) {
                let (p, m1, m3) = (entry[0] as usize, entry[1] as usize, entry[2] as usize);
                if p != current {
                    add_block(simd, &mut g[current * k + start..][..block], &acc);
                    acc = [zero; BLOCK_VECTORS];
                    current = p;
                }
                let h = simd.splat_f64s(h);
                let (uv, _) = S::as_simd_f64s(&u[m3 * k + start..][..block]);
                let (wv, _) = S::as_simd_f64s(&w[p * k + start..][..block]);
                let (lv, _) = S::as_simd_f64s(&l[m1 * k + start..][..block]);
                let (sv, _) = S::as_mut_simd_f64s(&mut share[m1 * k + start..][..block]);
                let mut dot = zero;
                for ((((slot, s), &uu), &ww), &ll) in acc.iter_mut().zip(sv).zip(uv).zip(wv).zip(lv)
                {
                    let hu = simd.mul_f64s(h, uu);
                    *slot = simd.mul_add_e_f64s(hu, ll, *slot);
                    *s = simd.mul_add_e_f64s(hu, ww, *s);
                    dot = simd.mul_add_e_f64s(simd.mul_f64s(uu, ww), ll, dot);
                }
                *sum = simd.add_f64s(*sum, dot);
            }
            add_block(simd, &mut g[current * k + start..][..block], &acc);
            start += block;
        }
        for ((slot, sum), (entry, &h)) in
            dots.iter_mut().zip(&sums).zip(entries.iter().zip(weights))
        {
            let (p, m1, m3) = (entry[0] as usize, entry[1] as usize, entry[2] as usize);
            let mut total = simd.reduce_sum_f64s(*sum);
            for channel in full..k {
                let (uu, ww, ll) = (u[m3 * k + channel], w[p * k + channel], l[m1 * k + channel]);
                g[p * k + channel] += h * uu * ll;
                share[m1 * k + channel] += h * uu * ww;
                total += uu * ww * ll;
            }
            *slot = total;
        }
    }
}

struct TripleAxpy<'a> {
    c: f64,
    a: &'a [f64],
    b: &'a [f64],
    out: &'a mut [f64],
}

impl WithSimd for TripleAxpy<'_> {
    type Output = ();

    #[inline(always)]
    fn with_simd<S: Simd>(self, simd: S) -> Self::Output {
        let (out_head, out_tail) = S::as_mut_simd_f64s(self.out);
        let (a_head, a_tail) = S::as_simd_f64s(self.a);
        let (b_head, b_tail) = S::as_simd_f64s(self.b);
        let c = simd.splat_f64s(self.c);
        for ((out, &a), &b) in out_head.iter_mut().zip(a_head).zip(b_head) {
            *out = simd.mul_add_e_f64s(simd.mul_f64s(c, a), b, *out);
        }
        for ((out, &a), &b) in out_tail.iter_mut().zip(a_tail).zip(b_tail) {
            *out += self.c * a * b;
        }
    }
}

struct TripleRows<'a> {
    entries: &'a [(usize, usize, usize, f64)],
    x: &'a [f64],
    y: &'a [f64],
    out: &'a mut [f64],
    width: usize,
}

impl WithSimd for TripleRows<'_> {
    type Output = ();

    #[inline(always)]
    fn with_simd<S: Simd>(self, simd: S) -> Self::Output {
        let Self {
            entries,
            x,
            y,
            out,
            width,
        } = self;
        for &(o, a, b, c) in entries {
            TripleAxpy {
                c,
                a: &x[a..a + width],
                b: &y[b..b + width],
                out: &mut out[o..o + width],
            }
            .with_simd(simd);
        }
    }
}

struct MulAssign<'a> {
    out: &'a mut [f64],
    x: &'a [f64],
}

impl WithSimd for MulAssign<'_> {
    type Output = ();

    #[inline(always)]
    fn with_simd<S: Simd>(self, simd: S) -> Self::Output {
        let (out_head, out_tail) = S::as_mut_simd_f64s(self.out);
        let (x_head, x_tail) = S::as_simd_f64s(self.x);
        for (out, &x) in out_head.iter_mut().zip(x_head) {
            *out = simd.mul_f64s(*out, x);
        }
        for (out, &x) in out_tail.iter_mut().zip(x_tail) {
            *out *= x;
        }
    }
}

struct FusedEdge<'a> {
    c: f64,
    u: &'a [f64],
    w: &'a [f64],
    l: &'a [f64],
    grad_w: &'a mut [f64],
    share: &'a mut [f64],
}

impl WithSimd for FusedEdge<'_> {
    type Output = f64;

    #[inline(always)]
    fn with_simd<S: Simd>(self, simd: S) -> Self::Output {
        let (u_head, u_tail) = S::as_simd_f64s(self.u);
        let (w_head, w_tail) = S::as_simd_f64s(self.w);
        let (l_head, l_tail) = S::as_simd_f64s(self.l);
        let (g_head, g_tail) = S::as_mut_simd_f64s(self.grad_w);
        let (s_head, s_tail) = S::as_mut_simd_f64s(self.share);
        let c = simd.splat_f64s(self.c);
        let mut accumulator = simd.splat_f64s(0.0);
        for ((((g, s), &u), &w), &l) in g_head
            .iter_mut()
            .zip(s_head.iter_mut())
            .zip(u_head)
            .zip(w_head)
            .zip(l_head)
        {
            let cu = simd.mul_f64s(c, u);
            *g = simd.mul_add_e_f64s(cu, l, *g);
            *s = simd.mul_add_e_f64s(cu, w, *s);
            accumulator = simd.mul_add_e_f64s(simd.mul_f64s(u, w), l, accumulator);
        }
        let mut dot = simd.reduce_sum_f64s(accumulator);
        for ((((g, s), &u), &w), &l) in g_tail
            .iter_mut()
            .zip(s_tail.iter_mut())
            .zip(u_tail)
            .zip(w_tail)
            .zip(l_tail)
        {
            *g += self.c * u * l;
            *s += self.c * u * w;
            dot += u * w * l;
        }
        dot
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn the_inlined_exponential_is_the_library_one_to_two_ulp() {
        for i in -70_000..=70_000 {
            let x = f64::from(i) * 0.010_1 + 1.0e-4;
            let (ours, reference) = (super::exp(x), x.exp());
            assert!(
                (ours - reference).abs() <= 2.0 * f64::EPSILON * reference,
                "exp({x}): {ours:e} against {reference:e}"
            );
        }
        assert_eq!(super::exp(0.0), 1.0);
        assert!(super::exp(f64::NAN).is_nan());
        assert!(super::exp(-1.0e9) < 1.0e-300 && super::exp(1.0e9).is_finite());
    }

    #[test]
    fn the_vectorized_activations_are_the_scalar_ones_bit_for_bit() {
        let x: Vec<f64> = (0..203).map(|i| f64::from(i) * 0.17 - 16.0).collect();
        let mut value = x.clone();
        super::silu_assign(&mut value);
        let mut slope = vec![1.5; x.len()];
        super::mul_silu_derivative(&mut slope, &x);
        for ((&x, v), d) in x.iter().zip(value).zip(slope) {
            assert_eq!(v.to_bits(), crate::nn::layers::silu(x).to_bits());
            assert_eq!(
                d.to_bits(),
                (1.5 * crate::nn::layers::silu_derivative(x)).to_bits()
            );
        }
    }

    use super::*;

    #[test]
    fn triple_rows_preserve_individual_updates_including_tails() {
        for width in [1, 3, 16, 31, 32, 64, 65, 256] {
            let x: Vec<_> = (0..4 * width)
                .map(|i| (0.37 * i as f64 + 0.1).sin())
                .collect();
            let y: Vec<_> = (0..6 * width)
                .map(|i| (0.29 * i as f64 + 0.4).cos())
                .collect();
            let mut actual: Vec<_> = (0..3 * width)
                .map(|i| (0.19 * i as f64 + 0.2).sin())
                .collect();
            let mut reference = actual.clone();
            let entries = [
                (0, 0, 0, 0.7),
                (width, width, 2 * width, -0.8),
                (0, 3 * width, 5 * width, 1.2),
                (width, 0, 2 * width, 0.0),
            ];
            for &(out, a, b, c) in &entries {
                scaled_triple_axpy(
                    c,
                    &x[a..a + width],
                    &y[b..b + width],
                    &mut reference[out..out + width],
                );
            }
            triple_rows(&entries, &x, &y, &mut actual, width);
            for (a, b) in actual.iter().zip(&reference) {
                assert_eq!(a.to_bits(), b.to_bits(), "width {width}");
            }
        }
    }

    /// Every kernel is its scalar definition to round-off, on a length that
    /// leaves a scalar tail for every lane width.
    #[test]
    fn the_vector_kernels_are_their_scalar_definitions() {
        let n = 259;
        let v =
            |seed: f64| -> Vec<f64> { (0..n).map(|i| ((i as f64) * 0.37 + seed).sin()).collect() };
        let (a, b, c) = (v(0.1), v(0.7), v(1.3));
        let mut out = v(2.1);
        let mut expected = out.clone();
        scaled_triple_axpy(0.83, &a, &b, &mut out);
        for i in 0..n {
            expected[i] += 0.83 * a[i] * b[i];
        }
        for (x, y) in out.iter().zip(&expected) {
            assert!((x - y).abs() <= 1e-15 * (1.0 + y.abs()));
        }
        let mut product = a.clone();
        mul_assign(&mut product, &b);
        for i in 0..n {
            assert!((product[i] - a[i] * b[i]).abs() <= 1e-15 * (1.0 + (a[i] * b[i]).abs()));
        }
        let (mut g, mut s) = (v(3.0), v(4.0));
        let (g0, s0) = (g.clone(), s.clone());
        let dot = fused_edge_sweep(-0.61, &a, &b, &c, &mut g, &mut s);
        let mut expected_dot = 0.0;
        for i in 0..n {
            assert!((g[i] - (g0[i] - 0.61 * a[i] * c[i])).abs() <= 1e-15 * (1.0 + g[i].abs()));
            assert!((s[i] - (s0[i] - 0.61 * a[i] * b[i])).abs() <= 1e-15 * (1.0 + s[i].abs()));
            expected_dot += a[i] * b[i] * c[i];
        }
        assert!((dot - expected_dot).abs() <= 1e-13 * (1.0 + expected_dot.abs()));
    }

    /// The channel-blocked edge kernels are their per-entry definitions to
    /// round-off: random entries with repeated runs of `m3` (`p`), widths
    /// with and without a scalar tail and the unified one.
    #[test]
    fn the_blocked_edge_kernels_are_the_per_entry_sweeps() {
        let mut state = 0x2545_f491_4f6c_dd1du64;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0
        };
        let (paths, components) = (5usize, 7usize);
        for k in [37usize, 64, 256] {
            let mut entries: Vec<[u32; 3]> = (0..40)
                .map(|i| {
                    [
                        (i * 7 % paths) as u32,
                        (i * 3 % components) as u32,
                        (i * 5 % components) as u32,
                    ]
                })
                .collect();
            let coefficients: Vec<f64> = (0..entries.len()).map(|_| next()).collect();
            let w: Vec<f64> = (0..paths * k).map(|_| next()).collect();
            let l: Vec<f64> = (0..components * k).map(|_| next()).collect();
            let u: Vec<f64> = (0..components * k).map(|_| next()).collect();
            // forward, sorted by m3 (coefficients follow their entries)
            let mut order: Vec<usize> = (0..entries.len()).collect();
            order.sort_by_key(|&i| entries[i][2]);
            let sorted: Vec<[u32; 3]> = order.iter().map(|&i| entries[i]).collect();
            let sorted_c: Vec<f64> = order.iter().map(|&i| coefficients[i]).collect();
            let start: Vec<f64> = (0..components * k).map(|_| next()).collect();
            let mut out = start.clone();
            edge_message(&sorted, &sorted_c, &w, &l, k, &mut out);
            let mut expected = start.clone();
            for (e, &c) in entries.iter().zip(&coefficients) {
                let (p, m1, m3) = (e[0] as usize, e[1] as usize, e[2] as usize);
                for ch in 0..k {
                    expected[m3 * k + ch] += c * w[p * k + ch] * l[m1 * k + ch];
                }
            }
            for (x, y) in out.iter().zip(&expected) {
                assert!(
                    (x - y).abs() <= 1e-13 * (1.0 + y.abs()),
                    "forward k {k}: {x} vs {y}"
                );
            }
            // reverse, sorted by p
            entries.sort_by_key(|e| e[0]);
            let (g0, s0): (Vec<f64>, Vec<f64>) = (
                (0..paths * k).map(|_| next()).collect(),
                (0..components * k).map(|_| next()).collect(),
            );
            let (mut g, mut share, mut dots) = (g0.clone(), s0.clone(), vec![0.0; entries.len()]);
            edge_message_reverse(
                &entries,
                &coefficients,
                EdgeRows {
                    u: &u,
                    w: &w,
                    l: &l,
                },
                k,
                &mut g,
                &mut share,
                &mut dots,
            );
            let (mut eg, mut es) = (g0.clone(), s0.clone());
            for ((e, &h), &dot) in entries.iter().zip(&coefficients).zip(&dots) {
                let (p, m1, m3) = (e[0] as usize, e[1] as usize, e[2] as usize);
                let mut expected_dot = 0.0;
                for ch in 0..k {
                    let (uu, ww, ll) = (u[m3 * k + ch], w[p * k + ch], l[m1 * k + ch]);
                    eg[p * k + ch] += h * uu * ll;
                    es[m1 * k + ch] += h * uu * ww;
                    expected_dot += uu * ww * ll;
                }
                assert!(
                    (dot - expected_dot).abs() <= 1e-13 * (1.0 + expected_dot.abs()),
                    "dot k {k}"
                );
            }
            for (x, y) in g.iter().zip(&eg).chain(share.iter().zip(&es)) {
                assert!(
                    (x - y).abs() <= 1e-13 * (1.0 + y.abs()),
                    "reverse k {k}: {x} vs {y}"
                );
            }
        }
    }

    /// A/B of the edge sweeps (ignored; prints only): one edge of the unified
    /// hidden layer's shape (23 paths, 16 components, 353 entries, k = 256),
    /// the whole-row per-entry kernels against the channel-blocked ones,
    /// forward and reverse, one thread, interleaved repetitions.
    #[test]
    #[ignore = "micro-benchmark of the edge sweeps; prints only"]
    fn edge_sweep_variants_timing() {
        let (paths, components, k, n) = (23usize, 16usize, 256usize, 353usize);
        let mut state = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0
        };
        let raw: Vec<[u32; 3]> = (0..n)
            .map(|i| {
                [
                    (i * 7 % paths) as u32,
                    (i * 3 % components) as u32,
                    (i * 5 % components) as u32,
                ]
            })
            .collect();
        let coefficients: Vec<f64> = (0..n).map(|_| next()).collect();
        let w: Vec<f64> = (0..paths * k).map(|_| next()).collect();
        let l: Vec<f64> = (0..components * k).map(|_| next()).collect();
        let u: Vec<f64> = (0..components * k).map(|_| next()).collect();
        let mut by_m3 = raw.clone();
        by_m3.sort_by_key(|e| e[2]);
        let mut by_p = raw.clone();
        by_p.sort_by_key(|e| e[0]);
        let mut out = vec![0.0; components * k];
        let mut g = vec![0.0; paths * k];
        let mut share = vec![0.0; components * k];
        let mut dots = vec![0.0; n];
        let repeats = 400;
        let time = |f: &mut dyn FnMut()| {
            let started = std::time::Instant::now();
            for _ in 0..repeats {
                f();
            }
            started.elapsed().as_secs_f64() / repeats as f64
        };
        let mut best = [f64::INFINITY; 4];
        for _ in 0..5 {
            best[0] = best[0].min(time(&mut || {
                for (e, &c) in raw.iter().zip(&coefficients) {
                    let (p, m1, m3) = (e[0] as usize, e[1] as usize, e[2] as usize);
                    scaled_triple_axpy(
                        c,
                        &w[p * k..(p + 1) * k],
                        &l[m1 * k..(m1 + 1) * k],
                        &mut out[m3 * k..(m3 + 1) * k],
                    );
                }
            }));
            best[1] = best[1].min(time(&mut || {
                edge_message(&by_m3, &coefficients, &w, &l, k, &mut out);
            }));
            best[2] = best[2].min(time(&mut || {
                for ((e, &c), dot) in raw.iter().zip(&coefficients).zip(dots.iter_mut()) {
                    let (p, m1, m3) = (e[0] as usize, e[1] as usize, e[2] as usize);
                    *dot = fused_edge_sweep(
                        c,
                        &u[m3 * k..(m3 + 1) * k],
                        &w[p * k..(p + 1) * k],
                        &l[m1 * k..(m1 + 1) * k],
                        &mut g[p * k..(p + 1) * k],
                        &mut share[m1 * k..(m1 + 1) * k],
                    );
                }
            }));
            best[3] = best[3].min(time(&mut || {
                edge_message_reverse(
                    &by_p,
                    &coefficients,
                    EdgeRows {
                        u: &u,
                        w: &w,
                        l: &l,
                    },
                    k,
                    &mut g,
                    &mut share,
                    &mut dots,
                );
            }));
        }
        let elements = (n * k) as f64;
        for (label, seconds) in [
            ("forward whole-row", best[0]),
            ("forward blocked", best[1]),
            ("reverse whole-row", best[2]),
            ("reverse blocked", best[3]),
        ] {
            println!(
                "EDGE_SWEEP {label:<18} {:>8.2} us per edge, {:.3} ns per element-entry",
                seconds * 1e6,
                seconds * 1e9 / elements
            );
        }
        assert!(out.iter().chain(&g).chain(&share).all(|v| v.is_finite()));
    }
}
