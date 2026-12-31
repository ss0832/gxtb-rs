// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Shell-pair integrals for the image sums of a periodic cell.
//!
//! A lattice sum evaluates one shell pair at many displacements. The kernels
//! of [`crate::formula::overlap`] treat each displacement as a new molecule:
//! they normalize every primitive again, take three exponentials and up to
//! nine fractional powers per primitive pair, contract every primitive pair
//! however far apart, and transform every block to spherical functions. This
//! module separates what depends on the displacement from what does not.
//!
//! * [`PairKernel`] holds the primitive pairs of two contracted shells with
//!   everything that is independent of the displacement. [`PairKernel::add`]
//!   adds one displacement to a buffer of contracted, unnormalized Cartesian
//!   overlaps. A primitive pair takes one exponential; one whose largest
//!   possible contribution is below [`PRIMITIVE_LN_TOLERANCE`] takes none.
//! * Moments and centre derivatives are overlaps of neighbouring Cartesian
//!   orders: `(x − A)` raises a left power by one, and `∂/∂A` is
//!   `2ζ · raise − power · lower`. A buffer therefore holds the few orders its
//!   consumer needs ([`Block`]), and a consumer whose operator does not turn
//!   with the displacement sums the buffer over the images first and
//!   transforms it once ([`Form`]).
//! * [`DiatomicFrame`] applies the diatomic channel scales of the EHT overlap,
//!   the one operator that does turn with the displacement.
//!
//! With `d = A − B`, `p = a + b`, the one-dimensional overlaps follow from
//! `I₀₀ = 1` and the recursions of
//! [Obara and Saika (1986)](https://doi.org/10.1063/1.450106),
//!
//! ```text
//!   I(i+1, j) = −(b/p) d I(i, j) + (i I(i−1, j) + j I(i, j−1)) / 2p,
//!   I(i, j+1) =  (a/p) d I(i, j) + (i I(i−1, j) + j I(i, j−1)) / 2p,
//! ```
//!
//! and the common factor `(π/p)^{3/2} exp(−ab d²/p)`.
//!
//! The primitive pairs run in the lanes of [`crate::simd`], so the values do
//! not depend on the instruction set. They agree with the kernels of
//! [`crate::formula::overlap`] to rounding; a molecule is a sum over one
//! displacement.

use std::cell::RefCell;
use std::sync::OnceLock;

use super::*;
use crate::simd::{LANES, Lanes, VectorLoop, dispatch, exp};

/// Largest shell of the basis.
const MAX_L: usize = MAX_SUPPORTED_ANGULAR_MOMENTUM;
/// Highest one-dimensional power a block may ask for, plus one: a `g` shell
/// raised by a second moment and one derivative.
pub(super) const WIDTH: usize = MAX_L + 4;
/// Largest spherical block side.
pub(crate) const MAX_AO: usize = 2 * MAX_L + 1;

/// `ln` of the largest contribution a dropped primitive pair can make to an
/// integral over normalized functions. Three orders below the shell-pair
/// screen (`AES_SCREEN_LN_TOL`), so the kept shell pairs keep their digits.
pub(super) const PRIMITIVE_LN_TOLERANCE: f64 = -43.75;

/// The exponent weight of a contraction.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Zeta {
    One,
    /// `2 ζ_left`: the raising half of a derivative by the left centre.
    TwoLeft,
}

/// One family of contracted Cartesian overlaps: every left monomial of order
/// `left` with every right monomial of order `right`, contracted with the
/// coefficients of `set`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Block {
    pub set: usize,
    pub zeta: Zeta,
    pub left: usize,
    pub right: usize,
}

/// One side of a shell pair.
#[derive(Clone, Copy, Debug)]
pub(crate) struct KernelShell<'a> {
    pub angular_momentum: usize,
    pub exponents: &'a [f64],
}

#[derive(Clone, Copy, Debug)]
pub(super) struct PrimitivePair {
    /// `ab/p`.
    pub reduced: f64,
    /// `−b/p` and `a/p`.
    pub shift: [f64; 2],
    /// `1/2p`.
    pub half: f64,
    /// `ln` of the prefactor bound, minus [`PRIMITIVE_LN_TOLERANCE`].
    pub limit: f64,
}

/// [`LANES`] primitive pairs that are computed together. An empty lane has no
/// weight.
#[derive(Clone, Copy, Debug)]
pub(super) struct PrimitiveLanes {
    pub reduced: Lanes,
    shift: [Lanes; 2],
    half: Lanes,
    /// The smallest `reduced` and the largest `limit`: the lanes are dropped
    /// together, once none of them can contribute.
    pub nearest: f64,
    pub limit: f64,
}

impl PrimitiveLanes {
    pub fn new(pairs: &[PrimitivePair]) -> Self {
        let gather = |field: &dyn Fn(&PrimitivePair) -> f64| {
            let values: Vec<f64> = pairs.iter().map(field).collect();
            Lanes::load(&values, 0.0)
        };
        Self {
            reduced: gather(&|p| p.reduced),
            shift: [gather(&|p| p.shift[0]), gather(&|p| p.shift[1])],
            half: gather(&|p| p.half),
            nearest: pairs.iter().map(|p| p.reduced).fold(f64::INFINITY, f64::min),
            limit: pairs.iter().map(|p| p.limit).fold(f64::NEG_INFINITY, f64::max),
        }
    }
}

pub(super) type AxisTable = [[Lanes; WIDTH]; WIDTH];

/// Work space of [`PairKernel::add`], one per thread.
struct Scratch {
    table: Box<[AxisTable; 3]>,
    sums: Vec<Lanes>,
}

thread_local! {
    static SCRATCH: RefCell<Scratch> = RefCell::new(Scratch {
        table: Box::new([[[Lanes::ZERO; WIDTH]; WIDTH]; 3]),
        sums: Vec::new(),
    });
}

#[derive(Clone, Debug)]
struct Group {
    left: &'static [[usize; 3]],
    right: &'static [[usize; 3]],
    orders: [usize; 2],
    /// (column of `weights`, start in the output buffer).
    targets: Vec<(usize, usize)>,
}

/// See the [module documentation](self).
#[derive(Clone, Debug)]
pub(crate) struct PairKernel {
    primitives: Vec<PrimitiveLanes>,
    /// `[lanes · columns + column]`, prefactor and normalization included.
    weights: Vec<Lanes>,
    columns: usize,
    groups: Vec<Group>,
    offsets: Vec<usize>,
    length: usize,
    /// Highest one-dimensional orders and the highest total order.
    orders: [usize; 3],
}

pub(super) fn monomials(order: usize) -> &'static [[usize; 3]] {
    static TABLES: OnceLock<Vec<Vec<[usize; 3]>>> = OnceLock::new();
    &TABLES.get_or_init(|| (0..WIDTH).map(cartesian_angular_tuples).collect())[order]
}

/// `(2ζ/π)^{3/4} (4ζ)^{l/2}`: the part of the Cartesian normalization that
/// depends on the exponent. The part that depends on the monomial is in
/// [`Form`].
pub(super) fn radial_normalization(exponent: f64, angular_momentum: usize) -> f64 {
    let root = (2.0 * exponent / std::f64::consts::PI).sqrt();
    root * root.sqrt() * (4.0 * exponent).sqrt().powi(angular_momentum as i32)
}

/// Whether the overlap of two contracted `s` shells can lose its digits to
/// cancellation. [`crate::formula::overlap`] evaluates such pairs through the
/// difference from unity, and the callers leave them to it.
fn nearly_dependent(left: KernelShell<'_>, right: KernelShell<'_>, sets: &[(&[f64], &[f64])]) -> bool {
    if left.angular_momentum != 0 || right.angular_momentum != 0 {
        return false;
    }
    let exponents = left.exponents.iter().chain(right.exponents);
    let (low, high) = exponents.fold((f64::INFINITY, 0.0_f64), |(low, high), &e| {
        (low.min(e), high.max(e))
    });
    let cancels = |coefficients: &[f64]| {
        let sum: f64 = coefficients.iter().sum();
        let magnitude: f64 = coefficients.iter().map(|c| c.abs()).sum();
        sum.abs() < 0.25 * magnitude
    };
    high <= 1.25 * low && sets.iter().any(|(a, b)| cancels(a) || cancels(b))
}

impl PairKernel {
    /// `None` when the pair has to go through [`crate::formula::overlap`]:
    /// a missing or invalid exponent (refused there by name), or, for `values`
    /// that enter a matrix, a nearly dependent pair of `s` contractions.
    /// Displacement derivatives have no special form for those.
    pub(crate) fn new(
        left: KernelShell<'_>,
        right: KernelShell<'_>,
        sets: &[(&[f64], &[f64])],
        blocks: &[Block],
        values: bool,
    ) -> Option<Self> {
        let valid = |e: &f64| e.is_finite() && *e > 0.0;
        if left.exponents.is_empty()
            || right.exponents.is_empty()
            || !left.exponents.iter().chain(right.exponents).all(valid)
            || sets.iter().any(|(a, b)| {
                a.len() != left.exponents.len() || b.len() != right.exponents.len()
            })
            || (values && nearly_dependent(left, right, sets))
        {
            return None;
        }
        let mut columns: Vec<(usize, Zeta)> = Vec::new();
        let mut groups: Vec<Group> = Vec::new();
        let mut offsets = Vec::with_capacity(blocks.len());
        let mut length = 0;
        let mut orders = [0; 3];
        for block in blocks {
            let key = (block.set, block.zeta);
            let column = columns.iter().position(|c| *c == key).unwrap_or_else(|| {
                columns.push(key);
                columns.len() - 1
            });
            offsets.push(length);
            let target = (column, length);
            match groups
                .iter_mut()
                .find(|g| g.orders == [block.left, block.right])
            {
                Some(group) => group.targets.push(target),
                None => groups.push(Group {
                    left: monomials(block.left),
                    right: monomials(block.right),
                    orders: [block.left, block.right],
                    targets: vec![target],
                }),
            }
            length += monomials(block.left).len() * monomials(block.right).len();
            orders[0] = orders[0].max(block.left);
            orders[1] = orders[1].max(block.right);
            orders[2] = orders[2].max(block.left + block.right);
        }
        let norms = |shell: KernelShell<'_>| -> Vec<f64> {
            shell
                .exponents
                .iter()
                .map(|&e| radial_normalization(e, shell.angular_momentum))
                .collect()
        };
        let (left_norms, right_norms) = (norms(left), norms(right));
        let mut table: Vec<(PrimitivePair, Vec<f64>)> = Vec::new();
        for (ia, &a) in left.exponents.iter().enumerate() {
            for (ib, &b) in right.exponents.iter().enumerate() {
                let p = a + b;
                let spread = std::f64::consts::PI / p;
                let prefactor = spread * spread.sqrt() * left_norms[ia] * right_norms[ib];
                let weights: Vec<f64> = columns
                    .iter()
                    .map(|&(set, zeta)| {
                        let coefficient = sets[set].0[ia] * sets[set].1[ib];
                        prefactor
                            * coefficient
                            * match zeta {
                                Zeta::One => 1.0,
                                Zeta::TwoLeft => 2.0 * a,
                            }
                    })
                    .collect();
                let largest = weights.iter().fold(0.0_f64, |m, w| m.max(w.abs()));
                if largest == 0.0 {
                    continue;
                }
                // |I(i, j)| ≤ (|d| + w)^{i+j} with w = 1 + √(n/2p), and
                // |d| + w ≤ (1 + |d|) w.
                let half = 0.5 / p;
                let width = 1.0 + (orders[2] as f64 * half).sqrt();
                table.push((
                    PrimitivePair {
                        reduced: a * b / p,
                        shift: [-b / p, a / p],
                        half,
                        limit: largest.ln() + orders[2] as f64 * width.ln()
                            - PRIMITIVE_LN_TOLERANCE,
                    },
                    weights,
                ));
            }
        }
        table.sort_by(|x, y| x.0.reduced.total_cmp(&y.0.reduced));
        let pairs: Vec<PrimitivePair> = table.iter().map(|(pair, _)| *pair).collect();
        let weights = table
            .chunks(LANES)
            .flat_map(|chunk| {
                (0..columns.len()).map(move |column| {
                    let mut lanes = Lanes::ZERO;
                    for (lane, (_, weights)) in lanes.0.iter_mut().zip(chunk) {
                        *lane = weights[column];
                    }
                    lanes
                })
            })
            .collect();
        Some(Self {
            weights,
            primitives: pairs.chunks(LANES).map(PrimitiveLanes::new).collect(),
            columns: columns.len(),
            groups,
            offsets,
            length,
            orders,
        })
    }

    /// A zeroed buffer for [`Self::add`].
    pub(crate) fn buffer(&self) -> Vec<f64> {
        vec![0.0; self.length]
    }

    /// Adds the overlaps at every `displacement = A − B`.
    pub(crate) fn add(&self, displacements: &[[f64; 3]], out: &mut [f64]) {
        SCRATCH.with_borrow_mut(|scratch| {
            scratch.sums.clear();
            scratch.sums.resize(self.length, Lanes::ZERO);
            dispatch(KernelLoop {
                kernel: self,
                displacements,
                scratch,
                out,
            });
        });
    }

    /// The part of a buffer that belongs to block `index`.
    pub(crate) fn block<'b>(&self, buffer: &'b [f64], index: usize) -> &'b [f64] {
        let end = self.offsets.get(index + 1).copied().unwrap_or(self.length);
        &buffer[self.offsets[index]..end]
    }
}

struct KernelLoop<'a> {
    kernel: &'a PairKernel,
    displacements: &'a [[f64; 3]],
    scratch: &'a mut Scratch,
    out: &'a mut [f64],
}

impl VectorLoop for KernelLoop<'_> {
    type Output = ();

    #[inline(always)]
    fn run(self) {
        let kernel = self.kernel;
        let Scratch { table, sums } = self.scratch;
        for displacement in self.displacements {
            let [x, y, z] = *displacement;
            let r2 = x * x + y * y + z * z;
            let growth = kernel.orders[2] as f64 * r2.sqrt().ln_1p();
            for (index, lanes) in kernel.primitives.iter().enumerate() {
                if lanes.nearest * r2 > lanes.limit + growth {
                    continue;
                }
                let gaussian = exp(-(lanes.reduced * Lanes::splat(r2)));
                for axis in 0..3 {
                    axis_overlaps(
                        lanes,
                        displacement[axis],
                        kernel.orders[0],
                        kernel.orders[1],
                        &mut table[axis],
                    );
                }
                let weights =
                    &kernel.weights[index * kernel.columns..(index + 1) * kernel.columns];
                for group in &kernel.groups {
                    group.add(table, gaussian, weights, sums);
                }
            }
        }
        for (value, sum) in self.out.iter_mut().zip(sums.iter()) {
            *value += sum.sum();
        }
    }
}

#[inline(always)]
pub(super) fn axis_overlaps(
    lanes: &PrimitiveLanes,
    distance: f64,
    left: usize,
    right: usize,
    table: &mut AxisTable,
) {
    let distance = Lanes::splat(distance);
    let (left_shift, right_shift) = (lanes.shift[0] * distance, lanes.shift[1] * distance);
    let half = lanes.half;
    table[0][0] = Lanes::splat(1.0);
    for i in 0..left {
        let mut value = left_shift * table[i][0];
        if i > 0 {
            value = value + half * (Lanes::splat(i as f64) * table[i - 1][0]);
        }
        table[i + 1][0] = value;
    }
    for j in 0..right {
        for i in 0..=left {
            let mut value = right_shift * table[i][j];
            if i > 0 {
                value = value + half * (Lanes::splat(i as f64) * table[i - 1][j]);
            }
            if j > 0 {
                value = value + half * (Lanes::splat(j as f64) * table[i][j - 1]);
            }
            table[i][j + 1] = value;
        }
    }
}

impl Group {
    #[inline(always)]
    fn add(&self, table: &[AxisTable; 3], gaussian: Lanes, weights: &[Lanes], out: &mut [Lanes]) {
        let width = self.right.len();
        let mut row = [Lanes::ZERO; 45];
        for (index, left) in self.left.iter().enumerate() {
            let (x, y, z) = (&table[0][left[0]], &table[1][left[1]], &table[2][left[2]]);
            for (value, power) in row.iter_mut().zip(self.right) {
                *value = gaussian * x[power[0]] * y[power[1]] * z[power[2]];
            }
            for &(column, offset) in &self.targets {
                let weight = weights[column];
                let start = offset + index * width;
                for (sum, value) in out[start..start + width].iter_mut().zip(&row) {
                    *sum = *sum + weight * *value;
                }
            }
        }
    }
}

/// The spherical functions of a shell as combinations of the unnormalized
/// monomials of one order: `row m` lists `(monomial, coefficient)`.
#[derive(Clone, Debug)]
pub(crate) struct Form {
    pub order: usize,
    rows: Vec<Vec<(usize, f64)>>,
}

impl Form {
    fn shell(angular_momentum: usize) -> Self {
        let transform = crate::formula::diatomic::cartesian_to_spherical_transform(angular_momentum)
            .expect("supported angular momentum");
        let tuples = monomials(angular_momentum);
        let double_factorial = |n: usize| -> f64 { (1..=n).map(|k| (2 * k - 1) as f64).product() };
        let rows = (0..transform.ncols())
            .map(|column| {
                tuples
                    .iter()
                    .enumerate()
                    .filter(|&(row, _)| transform[(row, column)] != 0.0)
                    .map(|(row, tuple)| {
                        let norm: f64 = tuple.iter().map(|&n| double_factorial(n)).product();
                        (row, transform[(row, column)] / norm.sqrt())
                    })
                    .collect()
            })
            .collect();
        Self {
            order: angular_momentum,
            rows,
        }
    }

    fn map(&self, order: usize, image: impl Fn([usize; 3]) -> Option<([usize; 3], f64)>) -> Self {
        let source = monomials(self.order);
        let target = monomials(order);
        Self {
            order,
            rows: self
                .rows
                .iter()
                .map(|row| {
                    row.iter()
                        .filter_map(|&(index, coefficient)| {
                            let (tuple, factor) = image(source[index])?;
                            let index = target
                                .iter()
                                .position(|t| *t == tuple)
                                .expect("monomial of the target order");
                            Some((index, coefficient * factor))
                        })
                        .collect()
                })
                .collect(),
        }
    }

    /// Multiplied by `(r − centre)^power`.
    fn times(&self, power: [usize; 3]) -> Self {
        self.map(self.order + power.iter().sum::<usize>(), |t| {
            Some(([t[0] + power[0], t[1] + power[1], t[2] + power[2]], 1.0))
        })
    }

    /// `−power · lower`: the half of the centre derivative without `2ζ`.
    fn lowered(&self, axis: usize) -> Option<Self> {
        (self.order > 0).then(|| {
            self.map(self.order - 1, |mut t| {
                let power = t[axis];
                if power == 0 {
                    return None;
                }
                t[axis] -= 1;
                Some((t, -(power as f64)))
            })
        })
    }

    pub(crate) fn len(&self) -> usize {
        self.rows.len()
    }

    /// The functions, each as its `(monomial, coefficient)` list.
    pub(super) fn rows(&self) -> &[Vec<(usize, f64)>] {
        &self.rows
    }
}

/// A [`Form`] and its derivative by the shell's own centre:
/// `∂/∂A_axis = 2ζ · raised[axis] + lowered[axis]`.
#[derive(Clone, Debug)]
pub(crate) struct FormFamily {
    pub value: Form,
    pub raised: [Form; 3],
    pub lowered: [Option<Form>; 3],
}

impl FormFamily {
    fn new(value: Form) -> Self {
        let unit = |axis: usize| {
            let mut power = [0; 3];
            power[axis] = 1;
            power
        };
        Self {
            raised: std::array::from_fn(|axis| value.times(unit(axis))),
            lowered: std::array::from_fn(|axis| value.lowered(axis)),
            value,
        }
    }
}

/// The spherical shell, and the shell times each moment of
/// [`AES_MOMENT_POWERS`] about its own centre.
#[derive(Clone, Debug)]
pub(crate) struct ShellForms {
    pub shell: FormFamily,
    pub moments: Vec<FormFamily>,
}

pub(crate) fn shell_forms(angular_momentum: usize) -> &'static ShellForms {
    static TABLES: OnceLock<Vec<ShellForms>> = OnceLock::new();
    &TABLES.get_or_init(|| {
        (0..=MAX_L)
            .map(|l| {
                let shell = Form::shell(l);
                ShellForms {
                    moments: AES_MOMENT_POWERS
                        .iter()
                        .map(|&power| FormFamily::new(shell.times(power)))
                        .collect(),
                    shell: FormFamily::new(shell),
                }
            })
            .collect()
    })[angular_momentum]
}

/// `out[m][n] += factor · Σ left[m][a] · overlaps[a][b] · right[n][b]`, with
/// `out` stored `[m · right.len() + n]`.
pub(crate) fn transform_add(
    overlaps: &[f64],
    left: &Form,
    right: &Form,
    factor: f64,
    out: &mut [f64],
) {
    let width = monomials(right.order).len();
    let columns = right.len();
    let mut half = [0.0; 45];
    for (row, terms) in left.rows.iter().enumerate() {
        half[..width].fill(0.0);
        for &(index, coefficient) in terms {
            let source = &overlaps[index * width..(index + 1) * width];
            for (sum, value) in half.iter_mut().zip(source) {
                *sum += coefficient * value;
            }
        }
        for (column, terms) in right.rows.iter().enumerate() {
            let mut sum = 0.0;
            for &(index, coefficient) in terms {
                sum += coefficient * half[index];
            }
            out[row * columns + column] += factor * sum;
        }
    }
}

/// A spherical block of at most `MAX_AO × MAX_AO`, `[row · columns + column]`.
pub(crate) type SphericalBlock = [f64; MAX_AO * MAX_AO];

/// The diatomic channel scaling of the EHT overlap at one bond direction:
/// `Φ(S) = S + Σ_m (k_|m| − 1) t_m (t_mᵀ S t_m) t_mᵀ`, where `t_m` are the
/// harmonics of the frame whose `z` axis is the bond. Shells with `l ≥ 3` are
/// neither turned nor scaled.
///
/// The derivative uses that the direction only turns. If the bond turns with
/// angular velocity `ω`, each `t_m` moves by `G(ω) t_m`, up to a rotation about
/// the bond that `Φ` does not see; with `D = ∂S − G S + S G`, the derivative of
/// the block in the turning frame,
///
/// ```text
///   ∂Φ(S) = Φ(D) + G Φ(S) − Φ(S) G.
/// ```
///
/// No azimuth is differentiated, so a bond along `z` is no exception.
#[derive(Clone, Copy, Debug)]
pub(crate) struct DiatomicFrame {
    left: usize,
    right: usize,
    direction: [f64; 3],
    distance: f64,
    /// `[index of the frame harmonic][spherical component]`.
    left_axes: [[f64; 5]; 5],
    right_axes: [[f64; 5]; 5],
    /// `k − 1` by `|m|`; `None` where the block is left alone.
    excess: Option<[f64; 3]>,
}

impl DiatomicFrame {
    /// The frame of the displacement `A − B`, which must not vanish.
    pub(crate) fn new(
        left: usize,
        right: usize,
        displacement: [f64; 3],
        scales: DiatomicChannelScales,
    ) -> Self {
        let distance = displacement.iter().map(|x| x * x).sum::<f64>().sqrt();
        let direction = displacement.map(|x| x / distance);
        let excess = (left <= 2 && right <= 2 && !scales.is_unit())
            .then(|| [scales.sigma - 1.0, scales.pi - 1.0, scales.delta - 1.0]);
        let axes = |l: usize| {
            if excess.is_some() {
                frame_harmonics(l, direction)
            } else {
                [[0.0; 5]; 5]
            }
        };
        Self {
            left,
            right,
            direction,
            distance,
            left_axes: axes(left),
            right_axes: axes(right),
            excess,
        }
    }

    fn sizes(&self) -> (usize, usize) {
        (2 * self.left + 1, 2 * self.right + 1)
    }

    /// `Φ(block)`.
    pub(crate) fn scale(&self, block: &SphericalBlock) -> SphericalBlock {
        let mut out = *block;
        let Some(excess) = self.excess else {
            return out;
        };
        let (rows, columns) = self.sizes();
        let shared = self.left.min(self.right) as i32;
        for m in -shared..=shared {
            let factor = excess[m.unsigned_abs() as usize];
            if factor == 0.0 {
                continue;
            }
            let a = &self.left_axes[(m + self.left as i32) as usize];
            let b = &self.right_axes[(m + self.right as i32) as usize];
            let mut element = 0.0;
            for row in 0..rows {
                let mut sum = 0.0;
                for column in 0..columns {
                    sum += block[row * columns + column] * b[column];
                }
                element += a[row] * sum;
            }
            for row in 0..rows {
                for column in 0..columns {
                    out[row * columns + column] += factor * element * a[row] * b[column];
                }
            }
        }
        out
    }

    /// The derivatives of `Φ(S)` by the left centre, from `S`, `∂S/∂A` and
    /// `scaled = Φ(S)`.
    pub(crate) fn scale_derivatives(
        &self,
        block: &SphericalBlock,
        derivatives: &[SphericalBlock; 3],
        scaled: &SphericalBlock,
    ) -> [SphericalBlock; 3] {
        if self.excess.is_none() {
            return *derivatives;
        }
        let (rows, columns) = self.sizes();
        std::array::from_fn(|axis| {
            // The turn of the bond when A moves along `axis`: ω = u × e / r.
            let u = self.direction;
            let turn = match axis {
                0 => [0.0, u[2], -u[1]],
                1 => [-u[2], 0.0, u[0]],
                _ => [u[1], -u[0], 0.0],
            }
            .map(|x| x / self.distance);
            let left = generator(self.left, turn);
            let right = generator(self.right, turn);
            // G M − M G for a block M.
            let commutator = |m: &SphericalBlock| {
                let mut out = [0.0; MAX_AO * MAX_AO];
                for row in 0..rows {
                    for column in 0..columns {
                        let mut sum = 0.0;
                        for k in 0..rows {
                            sum += left[row][k] * m[k * columns + column];
                        }
                        for k in 0..columns {
                            sum -= m[row * columns + k] * right[k][column];
                        }
                        out[row * columns + column] = sum;
                    }
                }
                out
            };
            let turned = commutator(block);
            let mut inner = derivatives[axis];
            for (value, turned) in inner.iter_mut().zip(&turned).take(rows * columns) {
                *value -= turned;
            }
            let mut out = self.scale(&inner);
            let outer = commutator(scaled);
            for (value, turned) in out.iter_mut().zip(&outer).take(rows * columns) {
                *value += turned;
            }
            out
        })
    }
}

impl DiatomicFrame {
    /// `Φ(M)` of a fixed block `M` with its first and second derivatives by the
    /// left centre, the second ones as `[xx, yy, zz, yz, xz, xy]`.
    ///
    /// `Φ` only turns with the bond: for a turn `ω` its derivative is the
    /// commutator `C_ω Φ = [A_ω, Φ]`, where `A_ω M = G(ω) M − M G(ω)`. When the
    /// left centre moves along a straight line, the bond turns about a fixed
    /// axis by an angle that is not linear in the distance moved, which gives
    ///
    /// ```text
    ///   ∂_a Φ = C_a Φ,   ∂_a ∂_b Φ = ½ (C_a C_b + C_b C_a) Φ − (u_a C_b + u_b C_a) Φ / r,
    /// ```
    ///
    /// with `ω_a = u × e_a / r`.
    pub(crate) fn turning(&self, block: &SphericalBlock) -> TurningBlock {
        let value = self.scale(block);
        let zero = [0.0; MAX_AO * MAX_AO];
        let mut out = TurningBlock {
            value,
            first: [zero; 3],
            second: [zero; 6],
        };
        if self.excess.is_none() {
            return out;
        }
        let (rows, columns) = self.sizes();
        let size = rows * columns;
        let u = self.direction;
        let turns = [[0.0, u[2], -u[1]], [-u[2], 0.0, u[0]], [u[1], -u[0], 0.0]]
            .map(|turn| turn.map(|x| x / self.distance));
        let generators =
            turns.map(|turn| [generator(self.left, turn), generator(self.right, turn)]);
        // A_a M.
        let turn = |axis: usize, m: &SphericalBlock| {
            let [left, right] = &generators[axis];
            let mut out = zero;
            for row in 0..rows {
                for column in 0..columns {
                    let mut sum = 0.0;
                    for k in 0..rows {
                        sum += left[row][k] * m[k * columns + column];
                    }
                    for k in 0..columns {
                        sum -= m[row * columns + k] * right[k][column];
                    }
                    out[row * columns + column] = sum;
                }
            }
            out
        };
        let combine = |terms: &[(f64, &SphericalBlock)]| {
            let mut out = zero;
            for (factor, term) in terms {
                for (sum, value) in out.iter_mut().zip(term.iter()).take(size) {
                    *sum += factor * value;
                }
            }
            out
        };
        // A_a M, Φ A_a M, A_a Φ M.
        let turned: [SphericalBlock; 3] = std::array::from_fn(|a| turn(a, block));
        let inner = turned.map(|m| self.scale(&m));
        let outer: [SphericalBlock; 3] = std::array::from_fn(|a| turn(a, &value));
        out.first = std::array::from_fn(|a| combine(&[(1.0, &outer[a]), (-1.0, &inner[a])]));
        for (target, (a, b)) in out.second.iter_mut().zip(SECOND_AXES) {
            // C_a C_b Φ = A_a (A_b Φ − Φ A_b) − (A_b Φ − Φ A_b) A_a.
            let nested = |a: usize, b: usize| {
                let left = turn(a, &out.first[b]);
                let back = turn(b, &self.scale(&turned[a]));
                let deep = self.scale(&turn(b, &turned[a]));
                combine(&[(1.0, &left), (-1.0, &back), (1.0, &deep)])
            };
            let (ab, ba) = (nested(a, b), nested(b, a));
            *target = combine(&[
                (0.5, &ab),
                (0.5, &ba),
                (-u[a] / self.distance, &out.first[b]),
                (-u[b] / self.distance, &out.first[a]),
            ]);
        }
        out
    }
}

/// The axes of the packed second derivatives `[xx, yy, zz, yz, xz, xy]`.
pub(crate) const SECOND_AXES: [(usize, usize); 6] =
    [(0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1)];

/// See [`DiatomicFrame::turning`].
#[derive(Clone, Copy, Debug)]
pub(crate) struct TurningBlock {
    pub value: SphericalBlock,
    pub first: [SphericalBlock; 3],
    pub second: [SphericalBlock; 6],
}

/// The harmonics of the frame whose `z` axis is `u`, by magnetic label, as
/// vectors over the fixed spherical functions
/// ([`crate::formula::diatomic::reference_harmonic_transform`] by columns).
fn frame_harmonics(angular_momentum: usize, u: [f64; 3]) -> [[f64; 5]; 5] {
    let mut axes = [[0.0; 5]; 5];
    let cost = u[2];
    let sint = (u[0] * u[0] + u[1] * u[1]).sqrt();
    let (cosp, sinp) = if sint == 0.0 {
        (1.0, 0.0)
    } else {
        (u[0] / sint, u[1] / sint)
    };
    match angular_momentum {
        0 => axes[0][0] = 1.0,
        1 => {
            axes[0][..3].copy_from_slice(&[cosp, 0.0, -sinp]);
            axes[1][..3].copy_from_slice(&[sint * sinp, cost, sint * cosp]);
            axes[2][..3].copy_from_slice(&[cost * sinp, -sint, cost * cosp]);
        }
        _ => {
            let (cos2t, sin2t) = (cost * cost - sint * sint, 2.0 * sint * cost);
            let (cos2p, sin2p) = (cosp * cosp - sinp * sinp, 2.0 * sinp * cosp);
            let h = 0.5 * 3.0_f64.sqrt();
            let s2 = sint * sint;
            let q = 0.5 * (1.0 + cost * cost);
            axes[0] = [cost * cos2p, -sint * cosp, 0.0, sint * sinp, -cost * sin2p];
            axes[1] = [sint * cos2p, cost * cosp, 0.0, -cost * sinp, -sint * sin2p];
            axes[2] = [
                h * s2 * sin2p,
                h * sin2t * sinp,
                0.5 * (3.0 * cost * cost - 1.0),
                h * sin2t * cosp,
                h * s2 * cos2p,
            ];
            axes[3] = [
                0.5 * sin2t * sin2p,
                cos2t * sinp,
                -h * sin2t,
                cos2t * cosp,
                0.5 * sin2t * cos2p,
            ];
            axes[4] = [
                q * sin2p,
                -0.5 * sin2t * sinp,
                h * s2,
                -0.5 * sin2t * cosp,
                q * cos2p,
            ];
        }
    }
    axes
}

/// The rotation generator `G(ω)` over the spherical functions of an `s`, `p`
/// or `d` shell: a function carried along by a turn `ω` changes by `G(ω)`.
fn generator(angular_momentum: usize, turn: [f64; 3]) -> [[f64; 5]; 5] {
    let mut out = [[0.0; 5]; 5];
    // (ω ×)_{ij}.
    let cross = [
        [0.0, -turn[2], turn[1]],
        [turn[2], 0.0, -turn[0]],
        [-turn[1], turn[0], 0.0],
    ];
    match angular_momentum {
        0 => {}
        1 => {
            // [py, pz, px]
            let lab = [1, 2, 0];
            for (row, &i) in lab.iter().enumerate() {
                for (column, &j) in lab.iter().enumerate() {
                    out[row][column] = cross[i][j];
                }
            }
        }
        _ => {
            // A d function is a symmetric traceless matrix M; it turns by
            // [ω×, M], and tr(M_i [ω×, M_j]) = 2 tr(M_i (ω×) M_j).
            let basis = d_matrices();
            for (row, left) in basis.iter().enumerate() {
                for (column, right) in basis.iter().enumerate() {
                    let mut trace = 0.0;
                    for i in 0..3 {
                        for j in 0..3 {
                            for k in 0..3 {
                                trace += left[k][i] * cross[i][j] * right[j][k];
                            }
                        }
                    }
                    out[row][column] = 2.0 * trace;
                }
            }
        }
    }
    out
}

/// Trace-orthonormal matrices of `[dxy, dyz, dz2, dxz, dx2−y2]`.
fn d_matrices() -> [[[f64; 3]; 3]; 5] {
    let s = 0.5_f64.sqrt();
    let t = (1.0_f64 / 6.0).sqrt();
    [
        [[0.0, s, 0.0], [s, 0.0, 0.0], [0.0; 3]],
        [[0.0; 3], [0.0, 0.0, s], [0.0, s, 0.0]],
        [[-t, 0.0, 0.0], [0.0, -t, 0.0], [0.0, 0.0, 2.0 * t]],
        [[0.0, 0.0, s], [0.0; 3], [s, 0.0, 0.0]],
        [[s, 0.0, 0.0], [0.0, -s, 0.0], [0.0; 3]],
    ]
}

/// A spherical block as a [`Matrix`].
pub(crate) fn block_matrix(block: &[f64], rows: usize, columns: usize) -> Matrix {
    Matrix::from_vec(rows, columns, block[..rows * columns].to_vec())
        .expect("rows × columns entries")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::formula::diatomic_grad::diatomic_frame_scaled_overlap_derivs;
    use crate::formula::overlap::{ShellFunctions, moment_blocks_shells, overlap_grad_blocks_shells};

    fn exponents(shell: usize) -> Vec<f64> {
        [[4.1, 0.9, 0.21, 0.062], [7.7, 1.3, 0.33, 0.095]][shell].to_vec()
    }

    fn coefficients(shell: usize) -> Vec<f64> {
        [[0.21, 0.55, 0.41, -0.13], [-0.17, 0.43, 0.62, 0.22]][shell].to_vec()
    }

    /// Coincident, along each axis (both signs of z), general, and far enough
    /// that some and then most primitive pairs are dropped.
    fn displacements() -> Vec<[f64; 3]> {
        vec![
            [0.0; 3],
            [1.9, 0.0, 0.0],
            [0.0, -2.3, 0.0],
            [0.0, 0.0, 2.1],
            [0.0, 0.0, -2.1],
            [0.7, -1.4, 2.2],
            [-5.1, 3.3, 1.2],
            [9.0, -6.0, 4.0],
            [15.0, 11.0, -8.0],
        ]
    }

    fn matrix(rows: &[Vec<f64>]) -> Matrix {
        nested_block_matrix(rows)
    }

    fn assert_near(what: &str, new: &[f64], reference: &Matrix, scale: f64) {
        for (index, (new, old)) in new.iter().zip(reference.data()).enumerate() {
            assert!(
                (new - old).abs() <= 4.0e-14 * scale + 1.0e-18,
                "{what} [{index}]: {new:e} against {old:e}"
            );
        }
    }

    fn shells<'a>(
        l: [usize; 2],
        displacement: [f64; 3],
        e: &'a [Vec<f64>; 2],
        c: &'a [Vec<f64>; 2],
    ) -> [ShellFunctions<'a, f64>; 2] {
        let b = [0.31, -0.27, 0.11];
        let a = std::array::from_fn(|x| b[x] + displacement[x]);
        [
            ShellFunctions {
                angular_momentum: l[0],
                center: a,
                exponents: &e[0],
                coefficients: &c[0],
            },
            ShellFunctions {
                angular_momentum: l[1],
                center: b,
                exponents: &e[1],
                coefficients: &c[1],
            },
        ]
    }

    /// The value, derivative and frame kernels of every `l × l'` against the
    /// kernels of the molecules, at every displacement above.
    #[test]
    fn overlaps_derivatives_and_channel_scaling_match_the_molecular_kernels() {
        let (e, c) = ([exponents(0), exponents(1)], [coefficients(0), coefficients(1)]);
        let scales = DiatomicChannelScales {
            sigma: 1.7,
            pi: 0.8,
            delta: 1.3,
            phi: 1.0,
            gamma: 1.0,
        };
        for la in 0..=MAX_L {
            for lb in 0..=MAX_L {
                let mut blocks = vec![
                    Block { set: 0, zeta: Zeta::One, left: la, right: lb },
                    Block { set: 0, zeta: Zeta::TwoLeft, left: la + 1, right: lb },
                ];
                if la > 0 {
                    blocks.push(Block { set: 0, zeta: Zeta::One, left: la - 1, right: lb });
                }
                let kernel = PairKernel::new(
                    KernelShell { angular_momentum: la, exponents: &e[0] },
                    KernelShell { angular_momentum: lb, exponents: &e[1] },
                    &[(&c[0], &c[1])],
                    &blocks,
                    true,
                )
                .unwrap();
                let (fa, fb) = (&shell_forms(la).shell, &shell_forms(lb).shell.value);
                for d in displacements() {
                    let pair = shells([la, lb], d, &e, &c);
                    let (value, gradient) = overlap_grad_blocks_shells(&pair[0], &pair[1]).unwrap();
                    let value = matrix(&value);
                    let gradient = [0, 1, 2].map(|axis| matrix(&gradient[axis]));
                    let mut buffer = kernel.buffer();
                    kernel.add(&[d], &mut buffer);
                    let mut s = [0.0; MAX_AO * MAX_AO];
                    transform_add(kernel.block(&buffer, 0), &fa.value, fb, 1.0, &mut s);
                    let mut ds = [[0.0; MAX_AO * MAX_AO]; 3];
                    for (axis, ds) in ds.iter_mut().enumerate() {
                        transform_add(kernel.block(&buffer, 1), &fa.raised[axis], fb, 1.0, ds);
                        if let Some(form) = &fa.lowered[axis] {
                            transform_add(kernel.block(&buffer, 2), form, fb, 1.0, ds);
                        }
                    }
                    let finish = |m: &Matrix| spherical_overlap_from_cartesian(m, la, lb).unwrap();
                    assert_near("overlap", &s, &finish(&value), 1.0);
                    for axis in 0..3 {
                        assert_near("derivative", &ds[axis], &finish(&gradient[axis]), 4.0);
                    }
                    if d == [0.0; 3] {
                        continue;
                    }
                    let (scaled, d_scaled) =
                        diatomic_frame_scaled_overlap_derivs(&value, &gradient, la, lb, d, scales).unwrap();
                    let frame = DiatomicFrame::new(la, lb, d, scales);
                    let new = frame.scale(&s);
                    assert_near("scaled overlap", &new, &scaled, 4.0);
                    for (axis, new) in frame.scale_derivatives(&s, &ds, &new).iter().enumerate() {
                        assert_near("scaled derivative", new, &d_scaled[axis], 16.0);
                    }
                    // Of a block that stays, only the frame moves.
                    let turning = frame.turning(&s);
                    assert_near("turning block", &turning.value, &matrix_of(&new, la, lb), 4.0);
                    let step = 1.0e-4;
                    for axis in 0..3 {
                        let moved = |sign: f64| {
                            let mut d = d;
                            d[axis] += sign * step;
                            DiatomicFrame::new(la, lb, d, scales).turning(&s)
                        };
                        let (plus, minus) = (moved(1.0), moved(-1.0));
                        let slope = |a: &SphericalBlock, b: &SphericalBlock| -> SphericalBlock {
                            std::array::from_fn(|k| (a[k] - b[k]) / (2.0 * step))
                        };
                        let near = |new: &SphericalBlock, old: &SphericalBlock| {
                            for (a, b) in new.iter().zip(old) {
                                assert!((a - b).abs() < 2.0e-7, "l {la} {lb} {d:?}: {a:e} {b:e}");
                            }
                        };
                        near(&turning.first[axis], &slope(&plus.value, &minus.value));
                        for (k, (a, b)) in SECOND_AXES.into_iter().enumerate() {
                            for (own, other) in [(a, b), (b, a)] {
                                if own == axis {
                                    let old = slope(&plus.first[other], &minus.first[other]);
                                    near(&turning.second[k], &old);
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    fn matrix_of(block: &SphericalBlock, la: usize, lb: usize) -> Matrix {
        let (rows, columns) = (2 * la + 1, 2 * lb + 1);
        Matrix::from_vec(rows, columns, block[..rows * columns].to_vec()).unwrap()
    }

    /// Every dipole and quadrupole moment about either centre.
    #[test]
    fn moments_about_both_centres_match_the_molecular_kernels() {
        let (e, c) = ([exponents(0), exponents(1)], [coefficients(0), coefficients(1)]);
        for la in 0..=MAX_L {
            for lb in 0..=MAX_L {
                let one = |left, right| Block { set: 0, zeta: Zeta::One, left, right };
                let kernel = PairKernel::new(
                    KernelShell { angular_momentum: la, exponents: &e[0] },
                    KernelShell { angular_momentum: lb, exponents: &e[1] },
                    &[(&c[0], &c[1])],
                    &[one(la + 1, lb), one(la + 2, lb), one(la, lb + 1), one(la, lb + 2)],
                    true,
                )
                .unwrap();
                let (fa, fb) = (shell_forms(la), shell_forms(lb));
                for d in displacements() {
                    let pair = shells([la, lb], d, &e, &c);
                    let mut buffer = kernel.buffer();
                    kernel.add(&[d], &mut buffer);
                    for (gauge, origin) in [pair[0].center, pair[1].center].into_iter().enumerate() {
                        let reference =
                            moment_blocks_shells(&pair[0], &pair[1], origin, &AES_MOMENT_POWERS).unwrap();
                        for (power, reference) in reference.iter().enumerate() {
                            let order = usize::from(power >= 3);
                            let mut new = [0.0; MAX_AO * MAX_AO];
                            let overlaps = kernel.block(&buffer, 2 * gauge + order);
                            let (left, right) = if gauge == 0 {
                                (&fa.moments[power].value, &fb.shell.value)
                            } else {
                                (&fa.shell.value, &fb.moments[power].value)
                            };
                            transform_add(overlaps, left, right, 1.0, &mut new);
                            let reference =
                                spherical_overlap_from_cartesian(&matrix(reference), la, lb).unwrap();
                            let scale = reference.max_abs().max(4.0);
                            assert_near("moment", &new, &reference, scale);
                        }
                    }
                }
            }
        }
    }

    /// The same bits on every instruction set, for one displacement and for
    /// many at once, and the sum over many is the sum of the single ones.
    #[test]
    fn instruction_sets_and_batches_agree() {
        use crate::simd::{InstructionSet, set_instruction_set};
        let (e, c) = ([exponents(0), exponents(1)], [coefficients(0), coefficients(1)]);
        for (la, lb) in [(0, 0), (1, 0), (2, 1), (2, 2), (MAX_L, MAX_L)] {
            let kernel = PairKernel::new(
                KernelShell { angular_momentum: la, exponents: &e[0] },
                KernelShell { angular_momentum: lb, exponents: &e[1] },
                &[(&c[0], &c[1])],
                &[
                    Block { set: 0, zeta: Zeta::One, left: la + 2, right: lb },
                    Block { set: 0, zeta: Zeta::TwoLeft, left: la + 1, right: lb },
                ],
                true,
            )
            .unwrap();
            let all = displacements();
            let mut single = kernel.buffer();
            for d in &all {
                kernel.add(std::slice::from_ref(d), &mut single);
            }
            let mut seen = Vec::new();
            for route in [InstructionSet::Baseline, InstructionSet::Avx2] {
                if set_instruction_set(route) {
                    let mut buffer = kernel.buffer();
                    kernel.add(&all, &mut buffer);
                    seen.push(buffer);
                }
            }
            let scale = single.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
            assert!(scale > 1.0e-2);
            for (a, b) in seen[0].iter().zip(&single) {
                assert!((a - b).abs() <= 1.0e-14 * scale, "{a:e} {b:e}");
            }
            for other in &seen {
                assert!(other.iter().zip(&seen[0]).all(|(a, b)| a.to_bits() == b.to_bits()));
            }
        }
    }

    /// Coefficient sets are independent columns: each equals a kernel of its
    /// own, whatever set carries the largest weight.
    #[test]
    fn coefficient_sets_do_not_mix() {
        let e = [exponents(0), exponents(1)];
        let vectors = [vec![1.0, 0.0, 0.0, 0.0], vec![0.0, 0.0, 0.0, 1.0e-9], coefficients(1)];
        let sets: Vec<(&[f64], &[f64])> =
            vectors.iter().flat_map(|a| vectors.iter().map(move |b| (&a[..], &b[..]))).collect();
        for (la, lb) in [(0, 0), (1, 2), (2, 1)] {
            let left = KernelShell { angular_momentum: la, exponents: &e[0] };
            let right = KernelShell { angular_momentum: lb, exponents: &e[1] };
            let block = |set| Block { set, zeta: Zeta::One, left: la, right: lb };
            let all: Vec<Block> = (0..sets.len()).map(block).collect();
            let joint = PairKernel::new(left, right, &sets, &all, true).unwrap();
            for d in displacements() {
                let mut buffer = joint.buffer();
                joint.add(&[d], &mut buffer);
                for (index, set) in sets.iter().enumerate() {
                    let single = PairKernel::new(left, right, &[*set], &[block(0)], true).unwrap();
                    let mut alone = single.buffer();
                    single.add(&[d], &mut alone);
                    for (a, b) in joint.block(&buffer, index).iter().zip(&alone) {
                        assert!((a - b).abs() <= 1.0e-14 * b.abs() + 1.0e-18, "{a:e} {b:e}");
                    }
                }
            }
        }
    }

    #[test]
    fn pairs_that_belong_to_the_molecular_kernels_are_declined() {
        let one = [Block { set: 0, zeta: Zeta::One, left: 0, right: 0 }];
        fn shell(exponents: &[f64]) -> KernelShell<'_> {
            KernelShell { angular_momentum: 0, exponents }
        }
        let sane: &[f64] = &[1.0, 0.3];
        let make = |a: &[f64], b: &[f64], ca: &[f64], cb: &[f64]| {
            PairKernel::new(shell(a), shell(b), &[(ca, cb)], &one, true).is_some()
        };
        assert!(make(sane, sane, &[1.0, 1.0], &[1.0, 1.0]));
        for bad in [&[1.0, -0.3][..], &[f64::NAN, 1.0], &[0.0, 1.0], &[1.0, f64::INFINITY]] {
            assert!(!make(bad, sane, &[1.0, 1.0], &[1.0, 1.0]));
            assert!(!make(sane, bad, &[1.0, 1.0], &[1.0, 1.0]));
        }
        assert!(!make(&[], sane, &[], &[1.0, 1.0]));
        assert!(!make(sane, sane, &[1.0], &[1.0, 1.0]));
        let close: &[f64] = &[1.0, 1.1];
        assert!(!make(close, close, &[1.0, -1.0], &[1.0, 1.0]));
        assert!(!make(close, close, &[1.0, 1.0], &[1.0, -1.0]));
        assert!(make(close, close, &[1.0, 1.0], &[1.0, 1.0]));
        assert!(make(sane, sane, &[1.0, -1.0], &[1.0, 1.0]));
    }
}
