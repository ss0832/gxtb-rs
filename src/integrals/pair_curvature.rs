// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Second geometry derivatives of the overlap-type integrals, contracted with
//! fixed weights.
//!
//! A geometry moves a contracted shell pair in two ways: through the
//! displacement of the centres and through the contraction coefficients, which
//! follow the charge and the coordination number of each atom. The second
//! derivative therefore needs the block with fourteen products of coefficient
//! derivatives, the gradient with four and the second derivative with one.
//! None of these products enters a primitive integral, so
//! [`PairCurvature`] sums the primitive integrals over the images of the pair,
//! with their first and second derivatives by the displacement, and applies
//! the weight of the density first. What is left per primitive pair is ten
//! numbers ([`PrimitiveScalars`]), and every coefficient product is a sum over
//! them.
//!
//! The operator may carry powers of `(r − A)` with the left centre `A`; it
//! moves with `A`, so an integral depends on `A − B` alone.
//! [`SecondDerivatives`] collects the pairs of a structure into the `3N × 3N`
//! matrix.

use super::image_kernel::{
    AxisTable, Form, KernelShell, PrimitiveLanes, PrimitivePair, WIDTH, axis_overlaps, monomials,
    radial_normalization, shell_forms, PRIMITIVE_LN_TOLERANCE,
};
use super::image_folds::base_shell;
use super::*;
use crate::formula::qvszp::QvszpCoefficientSecondResponse;
use crate::simd::{LANES, Lanes, VectorLoop, dispatch, exp};

/// Value, gradient `[x, y, z]` and second derivative
/// `[xx, yy, zz, yz, xz, xy]` by the displacement.
pub(crate) const COMPONENTS: usize = 10;

/// The primitive overlaps of a shell pair summed over displacements.
pub(crate) struct PairCurvature {
    primitives: Vec<PrimitiveLanes>,
    /// `2b` of the right primitives.
    twice_right: Vec<Lanes>,
    /// `(left, right)` primitive of every lane, normalization and prefactor.
    lanes: Vec<(usize, usize, f64)>,
    left_orders: std::ops::Range<usize>,
    right_order: usize,
    left: Vec<[usize; 3]>,
    right: &'static [[usize; 3]],
    derivatives: bool,
    /// `[(chunk · left + l) · right + r]`, each of [`COMPONENTS`].
    sums: Vec<[Lanes; COMPONENTS]>,
    counts: (usize, usize),
}

/// What a weight leaves of a pair, one entry per primitive pair.
pub(crate) struct PrimitiveScalars {
    counts: (usize, usize),
    values: Vec<[f64; COMPONENTS]>,
}

/// The weight of a [`PairCurvature`]: one number per left monomial (all orders
/// in turn) and right monomial.
pub(crate) struct MonomialWeight {
    first_order: usize,
    right_count: usize,
    values: Vec<f64>,
}

impl PairCurvature {
    /// For left monomials of the orders `left_orders` and the right shell.
    /// `magnitudes` bound the coefficients of every product that will be
    /// taken, by primitive. Without `derivatives` only values are formed.
    /// `None` for invalid exponents.
    pub(crate) fn new(
        left: KernelShell<'_>,
        right: KernelShell<'_>,
        left_orders: std::ops::Range<usize>,
        magnitudes: (&[f64], &[f64]),
        derivatives: bool,
    ) -> Option<Self> {
        let valid = |e: &f64| e.is_finite() && *e > 0.0;
        let counts = (left.exponents.len(), right.exponents.len());
        if counts.0 == 0
            || counts.1 == 0
            || !left.exponents.iter().chain(right.exponents).all(valid)
            || (magnitudes.0.len(), magnitudes.1.len()) != counts
        {
            return None;
        }
        let right_order = right.angular_momentum;
        let highest = left_orders.end - 1 + right_order + if derivatives { 2 } else { 0 };
        let mut table: Vec<(PrimitivePair, f64, (usize, usize, f64))> = Vec::new();
        for (ia, &a) in left.exponents.iter().enumerate() {
            for (ib, &b) in right.exponents.iter().enumerate() {
                let p = a + b;
                let spread = std::f64::consts::PI / p;
                let factor = spread
                    * spread.sqrt()
                    * radial_normalization(a, left.angular_momentum)
                    * radial_normalization(b, right.angular_momentum);
                let raise = if derivatives { (4.0 * b * b).max(1.0) } else { 1.0 };
                let largest = factor * magnitudes.0[ia].abs() * magnitudes.1[ib].abs() * raise;
                if largest == 0.0 {
                    continue;
                }
                let half = 0.5 / p;
                let width = 1.0 + (highest as f64 * half).sqrt();
                table.push((
                    PrimitivePair {
                        reduced: a * b / p,
                        shift: [-b / p, a / p],
                        half,
                        limit: largest.ln() + highest as f64 * width.ln() - PRIMITIVE_LN_TOLERANCE,
                    },
                    2.0 * b,
                    (ia, ib, factor),
                ));
            }
        }
        table.sort_by(|x, y| x.0.reduced.total_cmp(&y.0.reduced));
        let pairs: Vec<PrimitivePair> = table.iter().map(|entry| entry.0).collect();
        let twice: Vec<f64> = table.iter().map(|entry| entry.1).collect();
        let left_monomials: Vec<[usize; 3]> = left_orders
            .clone()
            .flat_map(|order| monomials(order).iter().copied())
            .collect();
        let right_monomials = monomials(right_order);
        let chunks = pairs.len().div_ceil(LANES);
        Some(Self {
            primitives: pairs.chunks(LANES).map(PrimitiveLanes::new).collect(),
            twice_right: twice.chunks(LANES).map(|c| Lanes::load(c, 0.0)).collect(),
            lanes: table.iter().map(|entry| entry.2).collect(),
            sums: vec![
                [Lanes::ZERO; COMPONENTS];
                chunks * left_monomials.len() * right_monomials.len()
            ],
            left_orders,
            right_order,
            left: left_monomials,
            right: right_monomials,
            derivatives,
            counts,
        })
    }

    /// Adds the integrals at every `displacement = A − B`.
    pub(crate) fn add(&mut self, displacements: &[[f64; 3]]) {
        dispatch(CurvatureLoop {
            pair: self,
            displacements,
        });
    }

    /// Forgets the displacements added so far.
    pub(crate) fn clear(&mut self) {
        self.sums.fill([Lanes::ZERO; COMPONENTS]);
    }

    /// Zero [`PrimitiveScalars`] of this pair.
    pub(crate) fn scalars(&self) -> PrimitiveScalars {
        PrimitiveScalars {
            counts: self.counts,
            values: vec![[0.0; COMPONENTS]; self.counts.0 * self.counts.1],
        }
    }

    /// A zero weight for [`Self::contract`].
    pub(crate) fn weight(&self) -> MonomialWeight {
        MonomialWeight {
            first_order: self.left_orders.start,
            right_count: self.right.len(),
            values: vec![0.0; self.left.len() * self.right.len()],
        }
    }

    /// `Σ weight · integral` for every primitive pair.
    pub(crate) fn contract(&self, weight: &MonomialWeight) -> PrimitiveScalars {
        let mut out = vec![[0.0; COMPONENTS]; self.counts.0 * self.counts.1];
        let size = weight.values.len();
        for (chunk, lanes) in self.lanes.chunks(LANES).enumerate() {
            let sums = &self.sums[chunk * size..(chunk + 1) * size];
            let total = dispatch(WeightedSum {
                sums,
                weight: &weight.values,
            });
            for (lane, &(ia, ib, factor)) in lanes.iter().enumerate() {
                let target = &mut out[ia * self.counts.1 + ib];
                for (value, total) in target.iter_mut().zip(&total) {
                    *value = factor * total.0[lane];
                }
            }
        }
        PrimitiveScalars {
            counts: self.counts,
            values: out,
        }
    }
}

impl MonomialWeight {
    /// Adds `factor · Σ_mn block[m][n] · ⟨left m| |right n⟩`, `block` stored
    /// `[m · right.len() + n]`. `left` must be of an order of the pair and
    /// `right` of the order of its right shell.
    pub(crate) fn add(&mut self, block: &[f64], left: &Form, right: &Form, factor: f64) {
        let start: usize = (self.first_order..left.order).map(|o| monomials(o).len()).sum();
        let columns = right.len();
        for (row, terms) in left.rows().iter().enumerate() {
            let mut half = [0.0; 45];
            for (value, terms) in block[row * columns..(row + 1) * columns].iter().zip(right.rows())
            {
                for &(index, coefficient) in terms {
                    half[index] += coefficient * value;
                }
            }
            for &(index, coefficient) in terms {
                let first = (start + index) * self.right_count;
                let target = &mut self.values[first..first + self.right_count];
                for (value, half) in target.iter_mut().zip(&half) {
                    *value += factor * coefficient * half;
                }
            }
        }
    }
}

impl PrimitiveScalars {
    /// `rule(other, self)` for every primitive pair.
    pub(crate) fn accumulate(
        &mut self,
        other: &Self,
        rule: impl Fn(&[f64; COMPONENTS], &mut [f64; COMPONENTS]),
    ) {
        for (sum, value) in self.values.iter_mut().zip(&other.values) {
            rule(value, sum);
        }
    }

    fn sum<const M: usize>(&self, first: usize, left: &[f64], right: &[f64]) -> [f64; M] {
        let mut out = [0.0; M];
        for (a, row) in left.iter().zip(self.values.chunks(self.counts.1)) {
            for (b, values) in right.iter().zip(row) {
                let coefficient = a * b;
                for (sum, value) in out.iter_mut().zip(&values[first..]) {
                    *sum += coefficient * value;
                }
            }
        }
        out
    }

    /// The contracted value for the coefficients `left`, `right`.
    pub(crate) fn value(&self, left: &[f64], right: &[f64]) -> f64 {
        self.sum::<1>(0, left, right)[0]
    }

    /// Its gradient by the left centre.
    pub(crate) fn gradient(&self, left: &[f64], right: &[f64]) -> [f64; 3] {
        self.sum(1, left, right)
    }

    /// Its second derivative by the left centre.
    pub(crate) fn hessian(&self, left: &[f64], right: &[f64]) -> [[f64; 3]; 3] {
        let [xx, yy, zz, yz, xz, xy] = self.sum(4, left, right);
        [[xx, xy, xz], [xy, yy, yz], [xz, yz, zz]]
    }
}

struct CurvatureLoop<'a, 'b> {
    pair: &'a mut PairCurvature,
    displacements: &'b [[f64; 3]],
}

impl VectorLoop for CurvatureLoop<'_, '_> {
    type Output = ();

    #[inline(always)]
    fn run(self) {
        let pair = self.pair;
        let size = pair.left.len() * pair.right.len();
        let left_order = pair.left_orders.end - 1;
        let right_order = pair.right_order;
        let raised = right_order + if pair.derivatives { 2 } else { 0 };
        let mut table: [AxisTable; 3] = [[[Lanes::ZERO; WIDTH]; WIDTH]; 3];
        let mut first: [AxisTable; 3] = [[[Lanes::ZERO; WIDTH]; WIDTH]; 3];
        let mut second: [AxisTable; 3] = [[[Lanes::ZERO; WIDTH]; WIDTH]; 3];
        for displacement in self.displacements {
            let [x, y, z] = *displacement;
            let r2 = x * x + y * y + z * z;
            let growth = (left_order + raised) as f64 * r2.sqrt().ln_1p();
            for (index, lanes) in pair.primitives.iter().enumerate() {
                if lanes.nearest * r2 > lanes.limit + growth {
                    continue;
                }
                let gaussian = exp(-(lanes.reduced * Lanes::splat(r2)));
                for axis in 0..3 {
                    axis_overlaps(lanes, displacement[axis], left_order, raised, &mut table[axis]);
                }
                let sums = &mut pair.sums[index * size..(index + 1) * size];
                if !pair.derivatives {
                    for (l, row) in pair.left.iter().zip(sums.chunks_exact_mut(pair.right.len())) {
                        for (r, out) in pair.right.iter().zip(row) {
                            let value = table[0][l[0]][r[0]] * table[1][l[1]][r[1]]
                                * table[2][l[2]][r[2]];
                            out[0] = out[0] + gaussian * value;
                        }
                    }
                    continue;
                }
                let twice = pair.twice_right[index];
                for axis in 0..3 {
                    centre_derivatives(
                        &table[axis],
                        twice,
                        left_order,
                        right_order,
                        &mut first[axis],
                        &mut second[axis],
                    );
                }
                for (l, row) in pair.left.iter().zip(sums.chunks_exact_mut(pair.right.len())) {
                    for (r, out) in pair.right.iter().zip(row) {
                        let pick = |t: &[AxisTable; 3]| {
                            [t[0][l[0]][r[0]], t[1][l[1]][r[1]], t[2][l[2]][r[2]]]
                        };
                        let (f, d, s) = (pick(&table), pick(&first), pick(&second));
                        let gz = gaussian * f[2];
                        let fxy = f[0] * f[1];
                        let dz = gaussian * d[2];
                        let terms = [
                            fxy * gz,
                            d[0] * f[1] * gz,
                            f[0] * d[1] * gz,
                            fxy * dz,
                            s[0] * f[1] * gz,
                            f[0] * s[1] * gz,
                            fxy * (gaussian * s[2]),
                            f[0] * d[1] * dz,
                            d[0] * f[1] * dz,
                            d[0] * d[1] * gz,
                        ];
                        for (sum, term) in out.iter_mut().zip(terms) {
                            *sum = *sum + term;
                        }
                    }
                }
            }
        }
    }
}

/// The derivatives of a one-dimensional table by the displacement `A − B`.
/// The right function `(x − B)^j exp(−b (x − B)²)` alone feels it, with
/// `∂/∂B = 2b · raise − j · lower`, and `∂/∂(A − B) = −∂/∂B`.
#[inline(always)]
fn centre_derivatives(
    table: &AxisTable,
    twice: Lanes,
    left: usize,
    right: usize,
    first: &mut AxisTable,
    second: &mut AxisTable,
) {
    for i in 0..=left {
        for j in 0..=right {
            let power = j as f64;
            let mut slope = -(twice * table[i][j + 1]);
            let mut bend = twice
                * (twice * table[i][j + 2] - Lanes::splat(2.0 * power + 1.0) * table[i][j]);
            if j > 0 {
                slope = slope + Lanes::splat(power) * table[i][j - 1];
            }
            if j > 1 {
                bend = bend + Lanes::splat(power * (power - 1.0)) * table[i][j - 2];
            }
            first[i][j] = slope;
            second[i][j] = bend;
        }
    }
}

struct WeightedSum<'a> {
    sums: &'a [[Lanes; COMPONENTS]],
    weight: &'a [f64],
}

impl VectorLoop for WeightedSum<'_> {
    type Output = [Lanes; COMPONENTS];

    #[inline(always)]
    fn run(self) -> Self::Output {
        let mut total = [Lanes::ZERO; COMPONENTS];
        for (sums, &weight) in self.sums.iter().zip(self.weight) {
            if weight == 0.0 {
                continue;
            }
            let weight = Lanes::splat(weight);
            for (total, sum) in total.iter_mut().zip(sums) {
                *total = *total + weight * *sum;
            }
        }
        total
    }
}

/// The derivatives of the atomic parameters that move the coefficients:
/// `∂q`, `∂CN` as `[atom][3N]` and `∂²q`, `∂²CN` as `[atom][3N][3N]`.
#[derive(Clone, Copy)]
pub(crate) struct CoefficientDrivers<'a> {
    pub charge: &'a [Vec<f64>],
    pub coordination: &'a [Vec<f64>],
    pub charge_second: &'a [Vec<Vec<f64>>],
    pub coordination_second: &'a [Vec<Vec<f64>>],
}

impl CoefficientDrivers<'_> {
    /// `[∂q_0, ∂CN_0, ∂q_1, …]` as the rows of a `2N × 3N` matrix.
    pub(crate) fn rows(&self) -> Result<Matrix> {
        let mut rows = Vec::with_capacity(self.charge.len() * self.charge.len() * 6);
        for (charge, coordination) in self.charge.iter().zip(self.coordination) {
            rows.extend_from_slice(charge);
            rows.extend_from_slice(coordination);
        }
        Matrix::from_vec(2 * self.charge.len(), 3 * self.charge.len(), rows)
    }
}

/// The contribution of one shell pair (one weight).
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct PairSecond {
    /// `∂²/∂A∂A` at fixed coefficients.
    position: [[f64; 3]; 3],
    /// `∂/∂A` with one coefficient set of the left shell by charge and by
    /// coordination, then of the right one.
    mixed: [[f64; 3]; 4],
    /// The left coefficients by `qq`, `qc`, `cc`, then the right ones.
    pure: [[f64; 3]; 2],
    /// Left by charge, by coordination; right by charge, by coordination.
    first: [f64; 4],
    /// Left by charge with right by charge, by coordination; left by
    /// coordination with right by charge, by coordination.
    cross: [f64; 4],
}

impl PairSecond {
    /// From the scalars of the pair, for the regular coefficients of its
    /// shells or, with `h0`, those of the EHT. `None` when the shells carry no
    /// second derivatives of their coefficients.
    pub(crate) fn new(
        scalars: &PrimitiveScalars,
        left: &ShellBasis,
        right: &ShellBasis,
        h0: bool,
        derivatives: bool,
    ) -> Option<Self> {
        let (rl, sl) = coefficient_family(left, h0)?;
        let (rr, sr) = coefficient_family(right, h0)?;
        let mut out = Self::default();
        if derivatives {
            out.position = scalars.hessian(&rl.coeff, &rr.coeff);
            out.mixed = [
                scalars.gradient(&rl.dcoeff_dq, &rr.coeff),
                scalars.gradient(&rl.dcoeff_dcn, &rr.coeff),
                scalars.gradient(&rl.coeff, &rr.dcoeff_dq),
                scalars.gradient(&rl.coeff, &rr.dcoeff_dcn),
            ];
        }
        out.pure = [
            [&sl.d2coeff_dq2, &sl.d2coeff_dqdcn, &sl.d2coeff_dcn2]
                .map(|c| scalars.value(c, &rr.coeff)),
            [&sr.d2coeff_dq2, &sr.d2coeff_dqdcn, &sr.d2coeff_dcn2]
                .map(|c| scalars.value(&rl.coeff, c)),
        ];
        out.first = [
            scalars.value(&rl.dcoeff_dq, &rr.coeff),
            scalars.value(&rl.dcoeff_dcn, &rr.coeff),
            scalars.value(&rl.coeff, &rr.dcoeff_dq),
            scalars.value(&rl.coeff, &rr.dcoeff_dcn),
        ];
        out.cross = [
            scalars.value(&rl.dcoeff_dq, &rr.dcoeff_dq),
            scalars.value(&rl.dcoeff_dq, &rr.dcoeff_dcn),
            scalars.value(&rl.dcoeff_dcn, &rr.dcoeff_dq),
            scalars.value(&rl.dcoeff_dcn, &rr.dcoeff_dcn),
        ];
        Some(out)
    }
}

impl PairSecond {
    /// [`Self::new`] for a left function with one primitive and a coefficient
    /// that does not move.
    pub(crate) fn of_fixed_left(
        scalars: &PrimitiveScalars,
        right: &ShellBasis,
        h0: bool,
        derivatives: bool,
    ) -> Option<Self> {
        let (response, second) = coefficient_family(right, h0)?;
        let one = [1.0];
        let mut out = Self::default();
        if derivatives {
            out.position = scalars.hessian(&one, &response.coeff);
            out.mixed[2] = scalars.gradient(&one, &response.dcoeff_dq);
            out.mixed[3] = scalars.gradient(&one, &response.dcoeff_dcn);
        }
        out.pure[1] = [&second.d2coeff_dq2, &second.d2coeff_dqdcn, &second.d2coeff_dcn2]
            .map(|c| scalars.value(&one, c));
        out.first[2] = scalars.value(&one, &response.dcoeff_dq);
        out.first[3] = scalars.value(&one, &response.dcoeff_dcn);
        Some(out)
    }
}

fn coefficient_family(
    shell: &ShellBasis,
    h0: bool,
) -> Option<(&QvszpCoefficientResponse, &QvszpCoefficientSecondResponse)> {
    if h0 {
        Some((&shell.h0_response, shell.h0_second_response.as_ref()?))
    } else {
        Some((&shell.response, shell.second_response.as_ref()?))
    }
}

/// The largest coefficient of every primitive over the derivatives that
/// [`PairSecond`] takes.
pub(crate) fn coefficient_magnitudes(shell: &ShellBasis, h0: bool) -> Option<Vec<f64>> {
    let (response, second) = coefficient_family(shell, h0)?;
    let families = [
        &response.coeff,
        &response.dcoeff_dq,
        &response.dcoeff_dcn,
        &second.d2coeff_dq2,
        &second.d2coeff_dqdcn,
        &second.d2coeff_dcn2,
    ];
    let count = if h0 { shell.h0_exponents.len() } else { shell.exponents.len() };
    if families.iter().any(|f| f.len() != count) {
        return None;
    }
    Some(
        (0..count)
            .map(|p| families.iter().fold(0.0_f64, |m, f| m.max(f[p].abs())))
            .collect(),
    )
}

/// Collects [`PairSecond`]s into the second derivative of their sum.
///
/// The coefficients move through two numbers per atom, so with the drivers
/// `D = [∂q; ∂CN]` (`2N × 3N`) the result is
/// `P + K D + (K D)ᵀ + Dᵀ M D + Σ_I (u_I ∂²q_I + t_I ∂²CN_I)`: a pair only adds
/// to the small matrices.
pub(crate) struct SecondDerivatives {
    nat: usize,
    position: Matrix,
    mixed: Matrix,
    quadratic: Matrix,
    first: Vec<[f64; 2]>,
}

impl SecondDerivatives {
    pub(crate) fn new(nat: usize) -> Self {
        Self {
            nat,
            position: Matrix::zeros(3 * nat, 3 * nat),
            mixed: Matrix::zeros(3 * nat, 2 * nat),
            quadratic: Matrix::zeros(2 * nat, 2 * nat),
            first: vec![[0.0; 2]; nat],
        }
    }

    /// Adds the pair of a shell on atom `i` with one on atom `j`.
    pub(crate) fn add(&mut self, i: usize, j: usize, pair: &PairSecond) {
        if i != j {
            for a in 0..3 {
                for b in 0..3 {
                    let value = pair.position[a][b];
                    self.position[(3 * i + a, 3 * i + b)] += value;
                    self.position[(3 * j + a, 3 * j + b)] += value;
                    self.position[(3 * i + a, 3 * j + b)] -= value;
                    self.position[(3 * j + b, 3 * i + a)] -= value;
                }
            }
            for (gradient, driver) in
                pair.mixed.iter().zip([2 * i, 2 * i + 1, 2 * j, 2 * j + 1])
            {
                for (axis, value) in gradient.iter().enumerate() {
                    self.mixed[(3 * i + axis, driver)] += value;
                    self.mixed[(3 * j + axis, driver)] -= value;
                }
            }
        }
        let quadratic = &mut self.quadratic;
        for (atom, [qq, qc, cc]) in [i, j].into_iter().zip(pair.pure) {
            let (q, c) = (2 * atom, 2 * atom + 1);
            quadratic[(q, q)] += qq;
            quadratic[(q, c)] += qc;
            quadratic[(c, q)] += qc;
            quadratic[(c, c)] += cc;
        }
        for (left, row) in [2 * i, 2 * i + 1].into_iter().zip(pair.cross.chunks(2)) {
            for (right, value) in [2 * j, 2 * j + 1].into_iter().zip(row) {
                quadratic[(left, right)] += value;
                quadratic[(right, left)] += value;
            }
        }
        for (atom, values) in [i, j].into_iter().zip(pair.first.chunks(2)) {
            for (sum, value) in self.first[atom].iter_mut().zip(values) {
                *sum += value;
            }
        }
    }

    /// Adds `factor · Σ_mn K_mn u_m u_n`, a quadratic form in the first
    /// derivatives of the `3N` positions, then `q` and `CN` of every atom.
    pub(crate) fn add_quadratic_form(&mut self, form: &Matrix, factor: f64) {
        let ndof = 3 * self.nat;
        for m in 0..5 * self.nat {
            for n in 0..5 * self.nat {
                let value = factor * form[(m, n)];
                match (m < ndof, n < ndof) {
                    (true, true) => self.position[(m, n)] += value,
                    (true, false) => self.mixed[(m, n - ndof)] += value,
                    (false, false) => self.quadratic[(m - ndof, n - ndof)] += value,
                    // The transpose of the block above.
                    (false, true) => {}
                }
            }
        }
    }

    pub(crate) fn finish(self, drivers: CoefficientDrivers<'_>) -> Result<Matrix> {
        let ndof = 3 * self.nat;
        let rows = drivers.rows()?;
        // ½ Dᵀ M D + K D, then its transpose.
        let mut half = self.mixed.mul(&rows)?;
        half.add_scaled_assign(&rows.transpose().mul(&self.quadratic.mul(&rows)?)?, 0.5)?;
        let mut out = self.position;
        out.add_assign(&half)?;
        out.add_assign(&half.transpose())?;
        for (atom, weights) in self.first.iter().enumerate() {
            let seconds = [&drivers.charge_second[atom], &drivers.coordination_second[atom]];
            for (&weight, second) in weights.iter().zip(seconds) {
                if weight == 0.0 {
                    continue;
                }
                for (target, row) in out.data_mut().chunks_exact_mut(ndof).zip(second) {
                    for (sum, value) in target.iter_mut().zip(row) {
                        *sum += weight * value;
                    }
                }
            }
        }
        Ok(out)
    }
}

/// The rows of the pair's block of `W + Wᵀ`, or of `½(W + Wᵀ)` for a shell with
/// itself: the weight that counts the pair and its mirror image once.
pub(crate) fn symmetric_pair_weight(weight: &Matrix, left: &ShellBasis, right: &ShellBasis) -> Vec<f64> {
    let factor = if left.ao_offset == right.ao_offset { 0.5 } else { 1.0 };
    let mut out = Vec::with_capacity(left.ao_count * right.ao_count);
    for p in left.ao_offset..left.ao_offset + left.ao_count {
        for q in right.ao_offset..right.ao_offset + right.ao_count {
            out.push(factor * (weight[(p, q)] + weight[(q, p)]));
        }
    }
    out
}

/// `Σ_μν ½(W + Wᵀ)_μν ∂²S_μν/∂R∂R` for each of `weights`. `displacements`
/// lists the images of a pair. `None` when a pair needs the general route.
pub(crate) fn overlap_second_derivatives(
    shells: &[ShellBasis],
    nat: usize,
    weights: &[&Matrix],
    drivers: CoefficientDrivers<'_>,
    displacements: impl Fn(&ShellBasis, &ShellBasis) -> Vec<[f64; 3]> + Sync,
) -> Result<Option<Vec<Matrix>>> {
    use rayon::prelude::*;
    let Some(magnitudes) = shells
        .iter()
        .map(|shell| coefficient_magnitudes(shell, false))
        .collect::<Option<Vec<_>>>()
    else {
        return Ok(None);
    };
    let pairs: Vec<(usize, usize)> = (0..shells.len())
        .flat_map(|left| (left..shells.len()).map(move |right| (left, right)))
        .collect();
    let results: Option<Vec<Vec<Option<PairSecond>>>> = pairs
        .par_iter()
        .map(|&(left_index, right_index)| {
            let (left, right) = (&shells[left_index], &shells[right_index]);
            // Masks by atom or shell leave whole blocks of a weight empty.
            let blocks: Vec<Vec<f64>> = weights
                .iter()
                .map(|weight| symmetric_pair_weight(weight, left, right))
                .collect();
            let live = |block: &[f64]| block.iter().any(|&w| w != 0.0);
            if !blocks.iter().any(|block| live(block)) {
                return Some(vec![None; weights.len()]);
            }
            let order = left.angular_momentum;
            let derivatives = left.atom_index != right.atom_index;
            let mut pair = PairCurvature::new(
                base_shell(left),
                base_shell(right),
                order..order + 1,
                (&magnitudes[left_index], &magnitudes[right_index]),
                derivatives,
            )?;
            pair.add(&displacements(left, right));
            let forms =
                [left, right].map(|shell| &shell_forms(shell.angular_momentum).shell.value);
            blocks
                .iter()
                .map(|block| {
                    if !live(block) {
                        return Some(None);
                    }
                    let mut weight = pair.weight();
                    weight.add(block, forms[0], forms[1], 1.0);
                    let scalars = pair.contract(&weight);
                    PairSecond::new(&scalars, left, right, false, derivatives).map(Some)
                })
                .collect()
        })
        .collect();
    let Some(results) = results else {
        return Ok(None);
    };
    (0..weights.len())
        .map(|k| {
            let mut sum = SecondDerivatives::new(nat);
            for (&(left, right), result) in pairs.iter().zip(&results) {
                if let Some(pair) = &result[k] {
                    sum.add(shells[left].atom_index, shells[right].atom_index, pair);
                }
            }
            sum.finish(drivers)
        })
        .collect::<Result<Vec<_>>>()
        .map(Some)
}

/// `D_I = Σ_{μ ∈ I, ν} P_μν ⟨μ| r − R_I |ν⟩` of every atom and `∂D/∂R` as a
/// matrix `[3I + axis][3N]`. `P` must be symmetric. `None` when a pair needs the
/// general route.
pub(crate) fn atomic_dipole_derivatives(
    shells: &[ShellBasis],
    nat: usize,
    density: &Matrix,
    drivers: CoefficientDrivers<'_>,
    displacements: impl Fn(&ShellBasis, &ShellBasis) -> Vec<[f64; 3]> + Sync,
) -> Result<Option<(Vec<[f64; 3]>, Matrix)>> {
    use rayon::prelude::*;
    /// The value, the gradient by the displacement, and the slopes by the four
    /// coefficient numbers.
    type Dipole = ([f64; 3], [[f64; 3]; 3], [[f64; 4]; 3]);
    let Some(magnitudes) = shells
        .iter()
        .map(|shell| coefficient_magnitudes(shell, false))
        .collect::<Option<Vec<_>>>()
    else {
        return Ok(None);
    };
    let pairs: Vec<(usize, usize)> = (0..shells.len())
        .flat_map(|left| (0..shells.len()).map(move |right| (left, right)))
        .collect();
    let results: Option<Vec<Dipole>> = pairs
        .par_iter()
        .map(|&(left_index, right_index)| {
            let (left, right) = (&shells[left_index], &shells[right_index]);
            let order = left.angular_momentum + 1;
            let mut pair = PairCurvature::new(
                base_shell(left),
                base_shell(right),
                order..order + 1,
                (&magnitudes[left_index], &magnitudes[right_index]),
                left.atom_index != right.atom_index,
            )?;
            pair.add(&displacements(left, right));
            let block = density_block(density, left, right);
            let forms = [left, right].map(|shell| shell_forms(shell.angular_momentum));
            let (l, r) = (&left.response, &right.response);
            let mut out = Dipole::default();
            for axis in 0..3 {
                let mut weight = pair.weight();
                // The first three moments are the dipoles.
                weight.add(&block, &forms[0].moments[axis].value, &forms[1].shell.value, 1.0);
                let scalars = pair.contract(&weight);
                out.0[axis] = scalars.value(&l.coeff, &r.coeff);
                if left.atom_index != right.atom_index {
                    out.1[axis] = scalars.gradient(&l.coeff, &r.coeff);
                }
                out.2[axis] = [
                    scalars.value(&l.dcoeff_dq, &r.coeff),
                    scalars.value(&l.dcoeff_dcn, &r.coeff),
                    scalars.value(&l.coeff, &r.dcoeff_dq),
                    scalars.value(&l.coeff, &r.dcoeff_dcn),
                ];
            }
            Some(out)
        })
        .collect();
    let Some(results) = results else {
        return Ok(None);
    };
    let mut values = vec![[0.0; 3]; nat];
    let mut derivatives = Matrix::zeros(3 * nat, 3 * nat);
    let mut slopes = Matrix::zeros(3 * nat, 2 * nat);
    for (&(left, right), (value, gradient, coefficients)) in pairs.iter().zip(&results) {
        let [i, j] = [left, right].map(|shell| shells[shell].atom_index);
        for axis in 0..3 {
            values[i][axis] += value[axis];
            for moved in 0..3 {
                derivatives[(3 * i + axis, 3 * i + moved)] += gradient[axis][moved];
                derivatives[(3 * i + axis, 3 * j + moved)] -= gradient[axis][moved];
            }
            for (column, slope) in
                [2 * i, 2 * i + 1, 2 * j, 2 * j + 1].into_iter().zip(coefficients[axis])
            {
                slopes[(3 * i + axis, column)] += slope;
            }
        }
    }
    derivatives.add_assign(&slopes.mul(&drivers.rows()?)?)?;
    Ok(Some((values, derivatives)))
}

fn density_block(density: &Matrix, left: &ShellBasis, right: &ShellBasis) -> Vec<f64> {
    let mut block = Vec::with_capacity(left.ao_count * right.ao_count);
    for p in left.ao_offset..left.ao_offset + left.ao_count {
        for q in right.ao_offset..right.ao_offset + right.ao_count {
            block.push(density[(p, q)]);
        }
    }
    block
}

/// `Σ_I Σ_{μ ∈ I, ν} P_μν ∂²⟨μ| Σ_k w_Ik (r − R_I)^k |ν⟩/∂R∂R`, the operator of
/// atom `I` given by the powers and weights `operators[I]` (total power at most
/// two, one of [`AES_MOMENT_POWERS`] or none). `P` must be symmetric.
/// `displacements` lists the images of a pair. `None` when a pair needs the
/// general route.
pub(crate) fn moment_second_derivatives(
    shells: &[ShellBasis],
    nat: usize,
    density: &Matrix,
    operators: &[Vec<([usize; 3], f64)>],
    drivers: CoefficientDrivers<'_>,
    displacements: impl Fn(&ShellBasis, &ShellBasis) -> Vec<[f64; 3]> + Sync,
) -> Result<Option<Matrix>> {
    use rayon::prelude::*;
    let Some(magnitudes) = shells
        .iter()
        .map(|shell| coefficient_magnitudes(shell, false))
        .collect::<Option<Vec<_>>>()
    else {
        return Ok(None);
    };
    let pairs: Vec<(usize, usize)> = (0..shells.len())
        .flat_map(|left| (0..shells.len()).map(move |right| (left, right)))
        .collect();
    let results: Option<Vec<Option<PairSecond>>> = pairs
        .par_iter()
        .map(|&(left_index, right_index)| {
            let (left, right) = (&shells[left_index], &shells[right_index]);
            let block = density_block(density, left, right);
            if block.iter().all(|&w| w == 0.0) {
                return Some(None);
            }
            let order = left.angular_momentum;
            let derivatives = left.atom_index != right.atom_index;
            let mut pair = PairCurvature::new(
                base_shell(left),
                base_shell(right),
                order..order + 3,
                (&magnitudes[left_index], &magnitudes[right_index]),
                derivatives,
            )?;
            pair.add(&displacements(left, right));
            let forms = [left, right].map(|shell| shell_forms(shell.angular_momentum));
            let mut weight = pair.weight();
            for &(power, factor) in &operators[left.atom_index] {
                if factor == 0.0 {
                    continue;
                }
                let form = if power == [0; 3] {
                    &forms[0].shell.value
                } else {
                    let index = AES_MOMENT_POWERS.iter().position(|p| *p == power)?;
                    &forms[0].moments[index].value
                };
                weight.add(&block, form, &forms[1].shell.value, factor);
            }
            let scalars = pair.contract(&weight);
            PairSecond::new(&scalars, left, right, false, derivatives).map(Some)
        })
        .collect();
    let Some(results) = results else {
        return Ok(None);
    };
    let mut sum = SecondDerivatives::new(nat);
    for (&(left, right), result) in pairs.iter().zip(&results) {
        if let Some(pair) = result {
            sum.add(shells[left].atom_index, shells[right].atom_index, pair);
        }
    }
    sum.finish(drivers).map(Some)
}
