// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Shell-pair integral blocks that no seed can move once both centres are
//! fixed (design §12 (NN-xTB performance), the NN-xTB Hessian's atom-pair frozen functional).
//!
//! A frozen-functional evaluation on an atom-pair seed rebuilds every shell
//! pair's overlap, moment, H0-basis overlap and ACP projector blocks with
//! Taylor arithmetic, although only the pairs that touch one of the two
//! seeded atoms move their centres. For every other pair of a MOLECULE the
//! centres are constants and the raw q-vSZP exponents are fixed, so the
//! Cartesian block is BILINEAR in the two contraction-coefficient vectors:
//!
//! ```text
//!   B_ij(t) = Σ_{a,b} c_a(t) c_b(t) G^{ab}_ij,    G^{ab} = the unit-coefficient
//!                                                  primitive-pair block
//! ```
//!
//! exactly, at every Taylor order. The H0-basis exponents carry the seeded
//! per-shell scale `s = 1 + δ` (the `qvszp_exponent_scale` direction) and the
//! ACP projector exponent its own `1 + δ`; those blocks are stored as their
//! second-order Taylor coefficients in `δ`, exact for a Jet of order ≤ 2 (a
//! higher order, or a scale that does not start at 1, takes the Taylor
//! route of the builder). The diatomic-frame scaling of `S̃` is linear in the
//! block for a fixed bond, so it is applied to every stored coefficient.
//!
//! Every stored block is the kernel's own unit-coefficient output
//! (`overlap_block_shells`, `moment_blocks_shells`, `acp_projector_block`)
//! followed by the builder's spherical transform: the composed block differs
//! from the direct Taylor build only in summation order.

use rayon::prelude::*;

use crate::error::Result;
use crate::formula::DiatomicChannelScales;
use crate::formula::H0_MULTIPOLE_POWERS;
use crate::formula::overlap::{ShellFunctions, moment_blocks_shells, overlap_block_shells};
use crate::hessian::scaled_overlap_analytic::scaled_block_value_projector_form;
use crate::integrals::{ShellBasis, pair_diatomic_scales};

use super::builder::{AcpProjectors, acp_projector_block, spherical_block};
use super::{Jet, LhsOps};

/// The moment powers stored per pair and origin: `H0_MULTIPOLE_POWERS`
/// (the overlap, the three dipoles, the six second moments). The AES blocks
/// read indices `1..10`, the H0 anisotropy `0..4`.
pub(crate) const STATIC_MOMENT_POWERS: usize = H0_MULTIPOLE_POWERS.len();

/// The bytes the blocks may take before they are not built at all (every
/// pair then takes the builder's Taylor route, as before).
const STATIC_BLOCK_BUDGET_BYTES: usize = 1 << 30;

/// The second-order Taylor monomials of two scale increments, in the order
/// the stored `S̃` coefficients use: `1, δ_L, δ_R, δ_L², δ_L δ_R, δ_R²`.
const SCALED_TAYLOR: [[u8; 2]; 6] = [[0, 0], [1, 0], [0, 1], [2, 0], [1, 1], [0, 2]];

/// The fixed-centre blocks of one shell pair (`left <= right`).
pub(crate) struct StaticPair {
    rows: usize,
    cols: usize,
    /// Raw-basis primitive counts `(left, right)`.
    raw: (usize, usize),
    /// H0-basis primitive counts `(left, right)`.
    h0: (usize, usize),
    /// `[primitive pair][rows · cols]`: the raw-basis spherical overlap.
    overlap: Vec<f64>,
    /// `[origin][power][primitive pair][rows · cols]`: the raw-basis
    /// spherical moments about the left (`0`) and the right (`1`) centre.
    moments: Vec<f64>,
    /// `[monomial][H0 primitive pair][rows · cols]`: the H0-basis block the
    /// builder places for `S̃`, as Taylor coefficients in the two scales.
    scaled: Vec<f64>,
}

/// The fixed-centre blocks of one (projector, shell) pair.
pub(crate) struct StaticProjectorPair {
    rows: usize,
    cols: usize,
    /// Raw-basis primitive count of the shell.
    primitives: usize,
    /// `[monomial 1, δ, δ²][primitive][rows · cols]`.
    blocks: Vec<f64>,
}

/// Every fixed-centre block of a molecule's shell pairs and ACP
/// (projector, shell) pairs.
pub(crate) struct StaticBlocks {
    nshell: usize,
    pairs: Vec<StaticPair>,
    projectors: Vec<StaticProjectorPair>,
}

/// The index of `(left, right)`, `left <= right`, in the upper triangle.
fn pair_index(nshell: usize, left: usize, right: usize) -> usize {
    left * nshell - left * left.saturating_sub(1) / 2 - left + right
}

impl StaticBlocks {
    /// Build the blocks of a molecule's `shells` and `projectors`, or `None`
    /// when they would exceed the byte budget.
    ///
    /// # Errors
    /// Any kernel failure.
    pub(crate) fn build(
        shells: &[ShellBasis],
        projectors: &AcpProjectors,
        channel_scales: DiatomicChannelScales,
    ) -> Result<Option<Self>> {
        let nshell = shells.len();
        let spherical = |l: usize| 2 * l + 1;
        let mut doubles = 0usize;
        for (left_index, left) in shells.iter().enumerate() {
            for right in &shells[left_index..] {
                let rc = spherical(left.angular_momentum) * spherical(right.angular_momentum);
                let raw = left.exponents.len() * right.exponents.len();
                let h0 = left.h0_exponents.len() * right.h0_exponents.len();
                doubles += rc * (raw * (1 + 2 * STATIC_MOMENT_POWERS) + h0 * SCALED_TAYLOR.len());
            }
        }
        for projector in &projectors.specs {
            for shell in shells {
                doubles += 3
                    * spherical(projector.angular)
                    * spherical(shell.angular_momentum)
                    * shell.exponents.len();
            }
        }
        if doubles.saturating_mul(std::mem::size_of::<f64>()) > STATIC_BLOCK_BUDGET_BYTES {
            return Ok(None);
        }
        let upper: Vec<(usize, usize)> = (0..nshell)
            .flat_map(|left| (left..nshell).map(move |right| (left, right)))
            .collect();
        let pairs = upper
            .par_iter()
            .map(|&(left, right)| StaticPair::build(&shells[left], &shells[right], channel_scales))
            .collect::<Result<Vec<_>>>()?;
        let projector_pairs: Vec<(usize, usize)> = (0..projectors.specs.len())
            .flat_map(|p| (0..nshell).map(move |s| (p, s)))
            .collect();
        let projector_blocks = projector_pairs
            .par_iter()
            .map(|&(p, s)| StaticProjectorPair::build(projectors, p, shells, &shells[s]))
            .collect::<Result<Vec<_>>>()?;
        Ok(Some(Self {
            nshell,
            pairs,
            projectors: projector_blocks,
        }))
    }

    /// The blocks of shell pair `(left, right)`, `left <= right`.
    pub(crate) fn pair(&self, left: usize, right: usize) -> &StaticPair {
        &self.pairs[pair_index(self.nshell, left, right)]
    }

    /// The blocks of (projector `p`, shell `s`).
    pub(crate) fn projector(&self, p: usize, s: usize) -> &StaticProjectorPair {
        &self.projectors[p * self.nshell + s]
    }
}

/// One unit-coefficient primitive of a shell, as the kernels read a shell.
fn primitive<'a, T: Copy>(
    angular_momentum: usize,
    center: [T; 3],
    exponent: &'a [T],
    unit: &'a [T],
) -> ShellFunctions<'a, T> {
    ShellFunctions {
        angular_momentum,
        center,
        exponents: exponent,
        coefficients: unit,
    }
}

fn flatten_into(out: &mut Vec<f64>, block: &[Vec<f64>]) {
    for row in block {
        out.extend_from_slice(row);
    }
}

impl StaticPair {
    fn build(
        left: &ShellBasis,
        right: &ShellBasis,
        channel_scales: DiatomicChannelScales,
    ) -> Result<Self> {
        let (la, lb) = (left.angular_momentum, right.angular_momentum);
        let (rows, cols) = (2 * la + 1, 2 * lb + 1);
        let unit = [1.0f64];
        let mut overlap = Vec::new();
        let mut moments_left = Vec::new();
        let mut moments_right = Vec::new();
        for &alpha in &left.exponents {
            for &beta in &right.exponents {
                let (a, b) = ([alpha], [beta]);
                let lf = primitive(la, left.center, &a, &unit);
                let rf = primitive(lb, right.center, &b, &unit);
                let cart = overlap_block_shells(&lf, &rf)?;
                flatten_into(&mut overlap, &spherical_block(&cart, la, lb)?);
                for (origin, sink) in [
                    (left.center, &mut moments_left),
                    (right.center, &mut moments_right),
                ] {
                    let carts = moment_blocks_shells(&lf, &rf, origin, &H0_MULTIPOLE_POWERS)?;
                    for cart in &carts {
                        flatten_into(sink, &spherical_block(cart, la, lb)?);
                    }
                }
            }
        }
        // `[origin][power][pp]`: the kernel returned `[pp][power]`; reorder.
        let raw = (left.exponents.len(), right.exponents.len());
        let pp = raw.0 * raw.1;
        let block = rows * cols;
        let mut moments = vec![0.0; 2 * STATIC_MOMENT_POWERS * pp * block];
        for (origin, source) in [&moments_left, &moments_right].into_iter().enumerate() {
            for p in 0..pp {
                for power in 0..STATIC_MOMENT_POWERS {
                    let from = (p * STATIC_MOMENT_POWERS + power) * block;
                    let to = ((origin * STATIC_MOMENT_POWERS + power) * pp + p) * block;
                    moments[to..to + block].copy_from_slice(&source[from..from + block]);
                }
            }
        }
        // The H0-basis block the builder's `scaled_image_block` places, with
        // exponents `e·(1 + δ)` as a two-variable second-order Jet.
        type Scale = Jet<2, 2, 6>;
        let h0 = (left.h0_exponents.len(), right.h0_exponents.len());
        let onsite = left.atom_index == right.atom_index && {
            let d = [
                left.center[0] - right.center[0],
                left.center[1] - right.center[1],
                left.center[2] - right.center[2],
            ];
            d[0] * d[0] + d[1] * d[1] + d[2] * d[2] < 1.0e-20
        };
        let scales = pair_diatomic_scales(left, right, channel_scales);
        let bond = [
            Scale::constant(left.center[0] - right.center[0]),
            Scale::constant(left.center[1] - right.center[1]),
            Scale::constant(left.center[2] - right.center[2]),
        ];
        let jet_center = |c: [f64; 3]| c.map(Scale::constant);
        let jet_unit = [Scale::constant(1.0)];
        let mut scaled = vec![0.0; SCALED_TAYLOR.len() * h0.0 * h0.1 * block];
        for (pa, &alpha) in left.h0_exponents.iter().enumerate() {
            for (pb, &beta) in right.h0_exponents.iter().enumerate() {
                let a = [(Scale::constant(1.0) + Scale::variable(0.0, 0)) * alpha];
                let b = [(Scale::constant(1.0) + Scale::variable(0.0, 1)) * beta];
                let cart = overlap_block_shells(
                    &primitive(la, jet_center(left.center), &a, &jet_unit),
                    &primitive(lb, jet_center(right.center), &b, &jet_unit),
                )?;
                let sph = spherical_block(&cart, la, lb)?;
                let placed = if onsite || scales.is_unit() {
                    sph
                } else {
                    scaled_block_value_projector_form(&sph, la, lb, bond, scales)
                };
                let p = pa * h0.1 + pb;
                for (k, alpha) in SCALED_TAYLOR.iter().enumerate() {
                    let base = (k * h0.0 * h0.1 + p) * block;
                    for (i, row) in placed.iter().enumerate() {
                        for (j, value) in row.iter().enumerate() {
                            scaled[base + i * cols + j] = value.taylor(alpha).unwrap_or(0.0);
                        }
                    }
                }
            }
        }
        Ok(Self {
            rows,
            cols,
            raw,
            h0,
            overlap,
            moments,
            scaled,
        })
    }

    /// `c_a(t) c_b(t)` for every primitive pair `a·n_b + b`.
    fn products<const D: usize, const O: usize, const N: usize>(
        left: &[Jet<D, O, N>],
        right: &[Jet<D, O, N>],
    ) -> Vec<Jet<D, O, N>> {
        let mut out = Vec::with_capacity(left.len() * right.len());
        for &a in left {
            for &b in right {
                out.push(a * b);
            }
        }
        out
    }

    /// `Σ_pp w_pp G_pp` over one stored block family.
    fn contract<const D: usize, const O: usize, const N: usize>(
        &self,
        weights: &[Jet<D, O, N>],
        blocks: &[f64],
    ) -> Vec<Vec<Jet<D, O, N>>> {
        let block = self.rows * self.cols;
        let mut out = vec![vec![Jet::<D, O, N>::constant(0.0); self.cols]; self.rows];
        for (p, weight) in weights.iter().enumerate() {
            let g = &blocks[p * block..(p + 1) * block];
            for (i, row) in out.iter_mut().enumerate() {
                for (j, slot) in row.iter_mut().enumerate() {
                    let value = g[i * self.cols + j];
                    if value != 0.0 {
                        *slot += *weight * value;
                    }
                }
            }
        }
        out
    }

    /// The raw overlap block for the coefficient Jets of the two shells.
    pub(crate) fn raw_overlap<const D: usize, const O: usize, const N: usize>(
        &self,
        left: &[Jet<D, O, N>],
        right: &[Jet<D, O, N>],
    ) -> Option<Vec<Vec<Jet<D, O, N>>>> {
        (left.len() == self.raw.0 && right.len() == self.raw.1)
            .then(|| self.contract(&Self::products(left, right), &self.overlap))
    }

    /// The raw moment blocks of `powers` (indices into `H0_MULTIPOLE_POWERS`)
    /// about the left (`origin = 0`) or the right (`origin = 1`) centre.
    pub(crate) fn raw_moments<const D: usize, const O: usize, const N: usize>(
        &self,
        origin: usize,
        powers: std::ops::Range<usize>,
        left: &[Jet<D, O, N>],
        right: &[Jet<D, O, N>],
    ) -> Option<Vec<Vec<Vec<Jet<D, O, N>>>>> {
        if left.len() != self.raw.0
            || right.len() != self.raw.1
            || powers.end > STATIC_MOMENT_POWERS
        {
            return None;
        }
        let weights = Self::products(left, right);
        let span = weights.len() * self.rows * self.cols;
        Some(
            powers
                .map(|power| {
                    let start = (origin * STATIC_MOMENT_POWERS + power) * span;
                    self.contract(&weights, &self.moments[start..start + span])
                })
                .collect(),
        )
    }

    /// The H0-basis block the builder places for `S̃`, for the H0 coefficient
    /// Jets and the two seeded exponent scales. `None` when the stored
    /// second-order Taylor coefficients are not exact for this Jet (a scale
    /// that does not start at 1, or a moving scale on an order above 2).
    pub(crate) fn scaled<const D: usize, const O: usize, const N: usize>(
        &self,
        left: &[Jet<D, O, N>],
        right: &[Jet<D, O, N>],
        left_scale: Jet<D, O, N>,
        right_scale: Jet<D, O, N>,
    ) -> Option<Vec<Vec<Jet<D, O, N>>>>
    where
        f64: LhsOps<Jet<D, O, N>>,
    {
        if left.len() != self.h0.0 || right.len() != self.h0.1 {
            return None;
        }
        if left_scale.value() != 1.0 || right_scale.value() != 1.0 {
            return None;
        }
        let dl = left_scale - 1.0;
        let dr = right_scale - 1.0;
        let moving = !is_constant(&dl) || !is_constant(&dr);
        if moving && O > 2 {
            return None;
        }
        let weights = Self::products(left, right);
        let span = weights.len() * self.rows * self.cols;
        let family = |k: usize| self.contract(&weights, &self.scaled[k * span..(k + 1) * span]);
        let mut out = family(0);
        if moving {
            let monomials = [dl, dr, dl * dl, dl * dr, dr * dr];
            for (k, monomial) in monomials.iter().enumerate() {
                let term = family(k + 1);
                for (out_row, row) in out.iter_mut().zip(&term) {
                    for (slot, value) in out_row.iter_mut().zip(row) {
                        *slot += *monomial * *value;
                    }
                }
            }
        }
        Some(out)
    }
}

impl StaticProjectorPair {
    fn build(
        projectors: &AcpProjectors,
        p: usize,
        shells: &[ShellBasis],
        shell: &ShellBasis,
    ) -> Result<Self> {
        type Scale = Jet<1, 2, 3>;
        let projector = &projectors.specs[p];
        let center = shells
            .iter()
            .find(|s| s.atom_index == projector.atom_index)
            .map(|s| s.center)
            .unwrap_or([f64::NAN; 3]);
        let (rows, cols) = (2 * projector.angular + 1, 2 * shell.angular_momentum + 1);
        let block = rows * cols;
        let primitives = shell.exponents.len();
        let mut blocks = vec![0.0; 3 * primitives * block];
        let exponent = (Scale::constant(1.0) + Scale::variable(0.0, 0)) * projector.exponent;
        for (pb, &beta) in shell.exponents.iter().enumerate() {
            let placed = acp_projector_block(
                projector.angular,
                exponent,
                center.map(Scale::constant),
                shell.angular_momentum,
                shell.center.map(Scale::constant),
                &[Scale::constant(beta)],
                &[Scale::constant(1.0)],
            )?;
            for k in 0..3u8 {
                let base = (k as usize * primitives + pb) * block;
                for (i, row) in placed.iter().enumerate() {
                    for (j, value) in row.iter().enumerate() {
                        blocks[base + i * cols + j] = value.taylor(&[k]).unwrap_or(0.0);
                    }
                }
            }
        }
        Ok(Self {
            rows,
            cols,
            primitives,
            blocks,
        })
    }

    /// The projector block for the shell's raw coefficient Jets and the
    /// projector's seeded exponent scale (`None` as for
    /// [`StaticPair::scaled`]).
    pub(crate) fn block<const D: usize, const O: usize, const N: usize>(
        &self,
        coefficients: &[Jet<D, O, N>],
        scale: Jet<D, O, N>,
    ) -> Option<Vec<Vec<Jet<D, O, N>>>>
    where
        f64: LhsOps<Jet<D, O, N>>,
    {
        if coefficients.len() != self.primitives || scale.value() != 1.0 {
            return None;
        }
        let delta = scale - 1.0;
        let moving = !is_constant(&delta);
        if moving && O > 2 {
            return None;
        }
        let block = self.rows * self.cols;
        let family = |k: usize| {
            let mut out = vec![vec![Jet::<D, O, N>::constant(0.0); self.cols]; self.rows];
            for (pb, weight) in coefficients.iter().enumerate() {
                let g = &self.blocks[(k * self.primitives + pb) * block..][..block];
                for (i, row) in out.iter_mut().enumerate() {
                    for (j, slot) in row.iter_mut().enumerate() {
                        let value = g[i * self.cols + j];
                        if value != 0.0 {
                            *slot += *weight * value;
                        }
                    }
                }
            }
            out
        };
        let mut out = family(0);
        if moving {
            for (k, monomial) in [delta, delta * delta].iter().enumerate() {
                let term = family(k + 1);
                for (out_row, row) in out.iter_mut().zip(&term) {
                    for (slot, value) in out_row.iter_mut().zip(row) {
                        *slot += *monomial * *value;
                    }
                }
            }
        }
        Some(out)
    }
}

/// Every Taylor coefficient past the value is exactly zero.
pub(crate) fn is_constant<const D: usize, const O: usize, const N: usize>(
    jet: &Jet<D, O, N>,
) -> bool {
    jet.taylor_coefficients()[1..].iter().all(|&c| c == 0.0)
}

/// A centre whose three coordinates are constants.
pub(crate) fn is_static_center<const D: usize, const O: usize, const N: usize>(
    center: &[Jet<D, O, N>; 3],
) -> bool {
    center.iter().all(is_constant)
}
