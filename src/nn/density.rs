// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! The density head: a correction that sees charge and spin.
//!
//! Every other head reads the geometry alone, so a molecule and its ion get
//! the same shifts at the same geometry. This head adds an energy that reads
//! the atomic charges `q` and spin moments `m` (`α − β` electrons) of the SCF:
//!
//! ```text
//! E_den = Σ_A s tanh(c x_A / s),    c = 1e-4,  s = DENSITY_BOUND
//! x_A   = MLP(z_A, q_A, μ_A, Σ_B q_B w^q_n(Z_B) R_n(r_AB), Σ_B μ_B w^m_n(Z_B) R_n(r_AB))
//! μ     = sqrt(1 + m²) − 1
//! ```
//!
//! `z_A` are the network's final scalars, `R_n` its enveloped radial functions
//! and `w` one weight per element and radial function. The last layer of the
//! MLP starts at zero, so an untrained head changes nothing.
//!
//! # Why the SCF populations
//!
//! * The total charge and multiplicity would act on every atom at any
//!   distance: a molecule would change its energy when an ion is placed far
//!   away. The populations are local, and beyond the cutoff the sum over atoms
//!   is a sum over fragments.
//! * The charges of the electronegativity model that g-xTB solves before the
//!   SCF know the total charge and not the spin, and share the charge of an ion
//!   with distant molecules.
//!
//! # Consistency
//!
//! `E_den` is part of the functional the SCF minimizes: `v_A = ∂E/∂q_A` and
//! `w_A = ∂E/∂m_A` ([`DensityFunctional::evaluate`]) enter the Fock matrices as
//! atomic potentials. The energy is therefore stationary in the density, and
//! its nuclear gradient is the derivative at fixed populations plus the overlap
//! term of any Mulliken potential. `∂²E/∂(q,m)²`
//! ([`DensityFunctional::kernel`]) is what a response calculation adds.
//!
//! `E_den` depends on `m²` only: reversing every spin changes nothing, and a
//! closed shell has `m = 0` with a zero spin potential.

use super::bound::{
    INNER_SCALE, bounded_shift, bounded_shift_derivative, bounded_shift_second_derivative,
};
use super::layers::{Mlp, MlpRowsCache, silu, silu_derivative, silu_second_derivative};
use crate::error::{GxtbError, Result};
use crate::jet::Jet;
use crate::matrix::Matrix;

/// Largest correction of one atom, Hartree. Electron affinities and second
/// ionization energies miss by up to 0.04 Eh.
pub const DENSITY_BOUND: f64 = 0.05;

/// The refusal of a calculation whose equations lack the head's charge and
/// spin response.
pub(crate) fn refusal(feature: &str) -> GxtbError {
    GxtbError::NotImplemented {
        feature: format!("{feature} with an NN-xTB model that reads charges and spins"),
        stage: "the second derivative of its density head in this calculation; a model without \
                the density head runs"
            .into(),
    }
}

/// Inputs of the head ahead of the neighbour sums: `q_A` and `μ_A`.
const OWN: usize = 2;

/// Number of inputs of the head for `channels` scalars and `basis` radial
/// functions.
pub(crate) fn head_inputs(channels: usize, basis: usize) -> usize {
    channels + OWN + 2 * basis
}

/// `μ(m) = sqrt(1 + m²) − 1`, written without cancellation at small `m`.
fn spin_feature(m: f64) -> f64 {
    m * m / (1.0 + (1.0 + m * m).sqrt())
}

/// One neighbour of the head's sums.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Neighbour {
    pub target: usize,
    pub source: usize,
    /// Index of the edge in the network's edge list.
    pub edge: usize,
}

/// `E_den(q, m)` of one geometry: everything that does not depend on the
/// density is evaluated.
#[derive(Clone, Debug, PartialEq)]
pub struct DensityFunctional {
    /// Atoms with a correction; an element outside the training set has none
    /// and is no neighbour either.
    pub(crate) active: Vec<bool>,
    /// `z`, `[atom][channel]`.
    pub(crate) scalars: Vec<f64>,
    pub(crate) channels: usize,
    pub(crate) basis: usize,
    pub(crate) neighbours: Vec<Neighbour>,
    /// `w^q_n(Z_B) R_n(r_AB)` then `w^m_n(Z_B) R_n(r_AB)` per neighbour.
    pub(crate) rows: Vec<f64>,
    /// The head's weights, starting at offset 0.
    pub(crate) weights: Vec<f64>,
    pub(crate) head: Mlp,
}

/// How the features of a [`DensityFunctional`] move along the directions of a
/// Jet: increments without a constant part, laid out as
/// [`DensityFunctional::scalars`] and [`DensityFunctional::rows`].
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct DensityMoves<J> {
    pub scalars: Vec<J>,
    pub rows: Vec<J>,
}

/// `E_den` and its first derivatives in the populations.
#[derive(Clone, Debug, PartialEq)]
pub struct DensityEnergy {
    /// `Σ_A` of [`Self::atoms`], Hartree.
    pub energy: f64,
    /// The correction of every atom, Hartree.
    pub atoms: Vec<f64>,
    /// `∂E/∂q_A`.
    pub charge_potential: Vec<f64>,
    /// `∂E/∂m_A`.
    pub spin_potential: Vec<f64>,
}

/// The derivative of `Σ_A f_A E_A` in what the geometry and the weights move.
pub(crate) struct DensityReverse {
    /// In `z`, `[atom][channel]`.
    pub scalars: Vec<f64>,
    /// In the row entries, laid out as [`DensityFunctional::rows`].
    pub rows: Vec<f64>,
}

impl DensityFunctional {
    /// Number of atoms.
    pub fn len(&self) -> usize {
        self.active.len()
    }

    /// Whether there are no atoms.
    pub fn is_empty(&self) -> bool {
        self.active.is_empty()
    }

    /// Number of features the head reads besides the populations: the scalars,
    /// then the rows.
    pub(crate) fn feature_count(&self) -> usize {
        self.scalars.len() + self.rows.len()
    }

    fn check(&self, charges: &[f64], moments: &[f64]) -> Result<()> {
        if charges.len() != self.len() || moments.len() != self.len() {
            return Err(GxtbError::DimensionMismatch {
                context: "the density head's populations".into(),
                expected: format!("{} atoms", self.len()),
                actual: format!("{} charges, {} moments", charges.len(), moments.len()),
            });
        }
        Ok(())
    }

    /// The rows `values` summed over neighbours: `[q, μ, Σ q w R, Σ μ w R]`
    /// into the density part of every atom's input.
    fn spread(&self, charge: &[f64], spin: &[f64], input: &mut [f64]) {
        let width = head_inputs(self.channels, self.basis);
        for (atom, row) in input.chunks_exact_mut(width).enumerate() {
            if self.active[atom] {
                row[self.channels] = charge[atom];
                row[self.channels + 1] = spin[atom];
            }
        }
        let start = self.channels + OWN;
        for (n, values) in self
            .neighbours
            .iter()
            .zip(self.rows.chunks_exact(2 * self.basis))
        {
            let row = &mut input[n.target * width + start..(n.target + 1) * width];
            let (for_charge, for_spin) = row.split_at_mut(self.basis);
            for (slot, v) in for_charge.iter_mut().zip(&values[..self.basis]) {
                *slot += v * charge[n.source];
            }
            for (slot, v) in for_spin.iter_mut().zip(&values[self.basis..]) {
                *slot += v * spin[n.source];
            }
        }
    }

    /// The transpose of [`Self::spread`].
    fn gather(&self, cotangent: &[f64]) -> (Vec<f64>, Vec<f64>) {
        let width = head_inputs(self.channels, self.basis);
        let mut charge = vec![0.0; self.len()];
        let mut spin = vec![0.0; self.len()];
        for (atom, row) in cotangent.chunks_exact(width).enumerate() {
            if self.active[atom] {
                charge[atom] = row[self.channels];
                spin[atom] = row[self.channels + 1];
            }
        }
        let start = self.channels + OWN;
        for (n, values) in self
            .neighbours
            .iter()
            .zip(self.rows.chunks_exact(2 * self.basis))
        {
            let row = &cotangent[n.target * width + start..(n.target + 1) * width];
            let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f64>();
            charge[n.source] += dot(&row[..self.basis], &values[..self.basis]);
            spin[n.source] += dot(&row[self.basis..], &values[self.basis..]);
        }
        (charge, spin)
    }

    fn inputs(&self, charges: &[f64], moments: &[f64]) -> Vec<f64> {
        let width = head_inputs(self.channels, self.basis);
        let mut input = vec![0.0; self.len() * width];
        for (row, z) in input
            .chunks_exact_mut(width)
            .zip(self.scalars.chunks_exact(self.channels))
        {
            row[..self.channels].copy_from_slice(z);
        }
        let spin: Vec<f64> = moments.iter().map(|&m| spin_feature(m)).collect();
        self.spread(charges, &spin, &mut input);
        input
    }

    fn energy_of(&self, raw: &[f64], cotangent: &[f64], moments: &[f64]) -> DensityEnergy {
        let atoms: Vec<f64> = raw
            .iter()
            .zip(&self.active)
            .map(|(&x, &on)| {
                if on {
                    bounded_shift(x, DENSITY_BOUND)
                } else {
                    0.0
                }
            })
            .collect();
        let (charge_potential, mut spin_potential) = self.gather(cotangent);
        for (w, &m) in spin_potential.iter_mut().zip(moments) {
            *w *= m / (1.0 + m * m).sqrt();
        }
        DensityEnergy {
            energy: atoms.iter().sum(),
            atoms,
            charge_potential,
            spin_potential,
        }
    }

    fn upstream(&self, raw: &[f64]) -> Vec<f64> {
        raw.iter()
            .zip(&self.active)
            .map(|(&x, &on)| {
                if on {
                    bounded_shift_derivative(x, DENSITY_BOUND)
                } else {
                    0.0
                }
            })
            .collect()
    }

    /// `E_den` and the potentials at the given populations.
    ///
    /// # Errors
    /// A population vector of another length.
    pub fn evaluate(&self, charges: &[f64], moments: &[f64]) -> Result<DensityEnergy> {
        self.check(charges, moments)?;
        let input = self.inputs(charges, moments);
        let (raw, cache) = self.head.forward_rows(&self.weights, &input, true);
        let cotangent =
            self.head
                .backward_rows::<false>(&self.weights, &cache, &self.upstream(&raw), &mut []);
        Ok(self.energy_of(&raw, &cotangent, moments))
    }

    /// The reverse pass of `Σ_A f_A E_A` (`factors`, all 1 when absent). With
    /// `head_gradient` the derivative in the head's own weights is added to it.
    pub(crate) fn reverse(
        &self,
        charges: &[f64],
        moments: &[f64],
        factors: Option<&[f64]>,
        head_gradient: Option<&mut [f64]>,
    ) -> Result<DensityReverse> {
        self.check(charges, moments)?;
        let width = head_inputs(self.channels, self.basis);
        let input = self.inputs(charges, moments);
        let (raw, cache): (Vec<f64>, MlpRowsCache) =
            self.head.forward_rows(&self.weights, &input, true);
        let mut upstream = self.upstream(&raw);
        if let Some(factors) = factors {
            upstream.iter_mut().zip(factors).for_each(|(u, f)| *u *= f);
        }
        let cotangent = match head_gradient {
            Some(gradient) => {
                self.head
                    .backward_rows::<true>(&self.weights, &cache, &upstream, gradient)
            }
            None => self
                .head
                .backward_rows::<false>(&self.weights, &cache, &upstream, &mut []),
        };
        let mut scalars = vec![0.0; self.scalars.len()];
        for (out, row) in scalars
            .chunks_exact_mut(self.channels)
            .zip(cotangent.chunks_exact(width))
        {
            out.copy_from_slice(&row[..self.channels]);
        }
        let start = self.channels + OWN;
        let mut rows = vec![0.0; self.rows.len()];
        for (n, out) in self
            .neighbours
            .iter()
            .zip(rows.chunks_exact_mut(2 * self.basis))
        {
            let row = &cotangent[n.target * width + start..(n.target + 1) * width];
            let source = [charges[n.source], spin_feature(moments[n.source])];
            for (i, slot) in out.iter_mut().enumerate() {
                *slot = row[i] * source[i / self.basis];
            }
        }
        Ok(DensityReverse { scalars, rows })
    }

    /// The change of both potentials for a change of the populations:
    /// `(δv, δw) = ∂²E/∂(q,m)² (δq, δm)`.
    ///
    /// # Errors
    /// A population vector of another length.
    pub fn kernel(
        &self,
        charges: &[f64],
        moments: &[f64],
        charge_change: &[f64],
        moment_change: &[f64],
    ) -> Result<(Vec<f64>, Vec<f64>)> {
        self.check(charges, moments)?;
        self.check(charge_change, moment_change)?;
        let width = head_inputs(self.channels, self.basis);
        let input = self.inputs(charges, moments);
        let mut tangent = vec![0.0; input.len()];
        let spin_change: Vec<f64> = moments
            .iter()
            .zip(moment_change)
            .map(|(&m, d)| d * m / (1.0 + m * m).sqrt())
            .collect();
        self.spread(charge_change, &spin_change, &mut tangent);
        let mut first = vec![0.0; input.len()];
        let mut second = vec![0.0; input.len()];
        for atom in (0..self.len()).filter(|&atom| self.active[atom]) {
            let range = atom * width..(atom + 1) * width;
            let (g, h) = self.head_second(&input[range.clone()], &tangent[range.clone()]);
            first[range.clone()].copy_from_slice(&g);
            second[range].copy_from_slice(&h);
        }
        let (_, spin_first) = self.gather(&first);
        let (charge, mut spin) = self.gather(&second);
        for (atom, w) in spin.iter_mut().enumerate() {
            let m = moments[atom];
            let root = (1.0 + m * m).sqrt();
            *w = *w * m / root + spin_first[atom] * moment_change[atom] / (root * root * root);
        }
        Ok((charge, spin))
    }

    /// `∂²E/∂c_a∂c_b` of a closed shell (`m = 0`) along the columns `c` of the
    /// charges' rates `[atom][c]` and the features' rates (`[scalars, then
    /// rows][c]`), without the terms of the charges' and features' own second
    /// derivatives.
    ///
    /// # Errors
    /// Rates of another shape.
    pub(crate) fn closed_shell_curvature(
        &self,
        charges: &[f64],
        charge_rates: &Matrix,
        feature_rates: &Matrix,
    ) -> Result<Matrix> {
        use rayon::prelude::*;
        let atoms = self.len();
        let n = charge_rates.ncols();
        let features = self.feature_count();
        if charges.len() != atoms
            || charge_rates.nrows() != atoms
            || feature_rates.nrows() != features
            || feature_rates.ncols() != n
        {
            return Err(GxtbError::DimensionMismatch {
                context: "the density head's rates".into(),
                expected: format!("{atoms} charges and {features} features in {n} columns"),
                actual: format!(
                    "{} charges and {} features in {} columns",
                    charge_rates.nrows(),
                    feature_rates.nrows(),
                    feature_rates.ncols()
                ),
            });
        }
        let width = head_inputs(self.channels, self.basis);
        let input = self.inputs(charges, &vec![0.0; atoms]);
        // The spin features are quadratic in `m`: no first and no second
        // derivative reaches them along a path of closed shells.
        let parts: Vec<Matrix> = (0..atoms)
            .into_par_iter()
            .filter(|&atom| self.active[atom])
            .map(|atom| {
                let neighbours: Vec<(usize, usize)> = self
                    .neighbours
                    .iter()
                    .enumerate()
                    .filter(|(_, neighbour)| neighbour.target == atom)
                    .map(|(index, neighbour)| (index, neighbour.source))
                    .collect();
                let row_rate = |index: usize, i: usize, c: usize| {
                    feature_rates[(self.scalars.len() + index * 2 * self.basis + i, c)]
                };
                // `[c][input]`: how the head's inputs move.
                let moves: Vec<Vec<f64>> = (0..n)
                    .map(|c| {
                        let mut x = vec![0.0; width];
                        for (i, slot) in x[..self.channels].iter_mut().enumerate() {
                            *slot = feature_rates[(atom * self.channels + i, c)];
                        }
                        x[self.channels] = charge_rates[(atom, c)];
                        for &(index, source) in &neighbours {
                            for i in 0..self.basis {
                                x[self.channels + OWN + i] += charge_rates[(source, c)]
                                    * self.rows[index * 2 * self.basis + i]
                                    + charges[source] * row_rate(index, i, c);
                            }
                        }
                        x
                    })
                    .collect();
                let mut part = Matrix::zeros(n, n);
                let mut slope = Vec::new();
                for (b, x) in moves.iter().enumerate() {
                    let (first, second) =
                        self.head_second(&input[atom * width..(atom + 1) * width], x);
                    for (a, y) in moves.iter().enumerate() {
                        part[(a, b)] = y.iter().zip(&second).map(|(y, h)| y * h).sum();
                    }
                    slope = first;
                }
                // `Σ_B q_B R_n`: both factors move.
                for &(index, source) in &neighbours {
                    let weighted: Vec<f64> = (0..n)
                        .map(|c| {
                            (0..self.basis)
                                .map(|i| slope[self.channels + OWN + i] * row_rate(index, i, c))
                                .sum()
                        })
                        .collect();
                    for a in 0..n {
                        for b in 0..n {
                            part[(a, b)] += charge_rates[(source, a)] * weighted[b]
                                + weighted[a] * charge_rates[(source, b)];
                        }
                    }
                }
                part
            })
            .collect();
        let mut total = Matrix::zeros(n, n);
        for part in &parts {
            total.add_assign(part)?;
        }
        Ok(total)
    }

    /// The second to fourth directional derivative of `(∂E/∂q, ∂E/∂m)`, one
    /// entry `(δq, δm)` of `directions` for each order.
    ///
    /// # Errors
    /// Any other number of directions; populations of another length.
    pub(crate) fn multilinear(
        &self,
        charges: &[f64],
        moments: &[f64],
        directions: &[(Vec<f64>, Vec<f64>)],
    ) -> Result<(Vec<f64>, Vec<f64>)> {
        match directions.len() {
            2 => self.mixed_coefficient::<2, 2, 6>(charges, moments, directions),
            3 => self.mixed_coefficient::<3, 3, 20>(charges, moments, directions),
            4 => self.mixed_coefficient::<4, 4, 70>(charges, moments, directions),
            n => Err(GxtbError::InvalidInput(format!(
                "the density head's response takes two to four directions, not {n}"
            ))),
        }
    }

    /// `∂^D (∂E/∂q, ∂E/∂m) / ∂t_1 … ∂t_D` at `(q, m) + Σ t_i · directions[i]`.
    fn mixed_coefficient<const D: usize, const O: usize, const N: usize>(
        &self,
        charges: &[f64],
        moments: &[f64],
        directions: &[(Vec<f64>, Vec<f64>)],
    ) -> Result<(Vec<f64>, Vec<f64>)> {
        self.check(charges, moments)?;
        for (charge, moment) in directions {
            self.check(charge, moment)?;
        }
        let line = |base: &[f64], pick: &dyn Fn(usize, usize) -> f64| -> Vec<Jet<D, O, N>> {
            base.iter()
                .enumerate()
                .map(|(atom, &x)| Jet::seeded(x, &std::array::from_fn(|i| pick(i, atom))))
                .collect()
        };
        let q = line(charges, &|i, atom| directions[i].0[atom]);
        let m = line(moments, &|i, atom| directions[i].1[atom]);
        let (charge, spin) = self.potentials_jet(&q, &m, None)?;
        let read = |values: Vec<Jet<D, O, N>>| -> Result<Vec<f64>> {
            values
                .iter()
                .map(|x| {
                    x.derivative(&[1; D]).ok_or_else(|| {
                        GxtbError::InvalidInput(format!(
                            "the density head's Jet of order {O} has no mixed derivative of \
                             order {D}"
                        ))
                    })
                })
                .collect()
        };
        Ok((read(charge)?, read(spin)?))
    }

    /// Gradient of one atom's bounded energy in the head's inputs, and its
    /// directional derivative along `tangent`.
    fn head_second(&self, input: &[f64], tangent: &[f64]) -> (Vec<f64>, Vec<f64>) {
        let layers = &self.head.layers;
        let last = layers.len() - 1;
        let (mut a, mut da) = (input.to_vec(), tangent.to_vec());
        let mut hidden = Vec::with_capacity(last);
        for (index, layer) in layers.iter().enumerate() {
            let weights = layer.weights(&self.weights);
            let biases = layer.biases(&self.weights);
            let mut z = vec![0.0; layer.out_features];
            let mut dz = vec![0.0; layer.out_features];
            for (row, w) in weights.chunks_exact(layer.in_features).enumerate() {
                z[row] = biases[row] + w.iter().zip(&a).map(|(w, x)| w * x).sum::<f64>();
                dz[row] = w.iter().zip(&da).map(|(w, x)| w * x).sum();
            }
            if index < last {
                a = z.iter().map(|&x| silu(x)).collect();
                da = z
                    .iter()
                    .zip(&dz)
                    .map(|(&x, d)| silu_derivative(x) * d)
                    .collect();
                hidden.push((z, dz));
            } else {
                (a, da) = (z, dz);
            }
        }
        let mut up = vec![bounded_shift_derivative(a[0], DENSITY_BOUND)];
        let mut dup = vec![bounded_shift_second_derivative(a[0], DENSITY_BOUND) * da[0]];
        for (index, layer) in layers.iter().enumerate().rev() {
            if index < last {
                let (z, dz) = &hidden[index];
                for i in 0..z.len() {
                    dup[i] = silu_derivative(z[i]) * dup[i]
                        + silu_second_derivative(z[i]) * dz[i] * up[i];
                    up[i] *= silu_derivative(z[i]);
                }
            }
            let mut down = vec![0.0; layer.in_features];
            let mut ddown = vec![0.0; layer.in_features];
            for (row, w) in layer
                .weights(&self.weights)
                .chunks_exact(layer.in_features)
                .enumerate()
            {
                for (i, w) in w.iter().enumerate() {
                    down[i] += w * up[row];
                    ddown[i] += w * dup[row];
                }
            }
            (up, dup) = (down, ddown);
        }
        (up, dup)
    }

    /// The Jet inputs of every atom, the Jet rows and the spin features.
    #[allow(clippy::type_complexity)]
    fn jet_inputs<const D: usize, const O: usize, const N: usize>(
        &self,
        charges: &[Jet<D, O, N>],
        moments: &[Jet<D, O, N>],
        moves: Option<&DensityMoves<Jet<D, O, N>>>,
    ) -> Result<(Vec<Jet<D, O, N>>, Vec<Jet<D, O, N>>)> {
        if charges.len() != self.len() || moments.len() != self.len() {
            return Err(GxtbError::DimensionMismatch {
                context: "the density head's Jet populations".into(),
                expected: format!("{} atoms", self.len()),
                actual: format!("{} charges, {} moments", charges.len(), moments.len()),
            });
        }
        let along = |values: &[f64],
                     moves: Option<&Vec<Jet<D, O, N>>>|
         -> Result<Vec<Jet<D, O, N>>> {
            match moves {
                Some(moves) if moves.len() != values.len() => Err(GxtbError::DimensionMismatch {
                    context: "the density head's moving features".into(),
                    expected: values.len().to_string(),
                    actual: moves.len().to_string(),
                }),
                Some(moves) => Ok(values.iter().zip(moves).map(|(&v, &m)| m + v).collect()),
                None => Ok(values.iter().map(|&v| Jet::constant(v)).collect()),
            }
        };
        let scalars = along(&self.scalars, moves.map(|m| &m.scalars))?;
        let rows = along(&self.rows, moves.map(|m| &m.rows))?;
        let one = Jet::constant(1.0);
        let spin: Vec<Jet<D, O, N>> = moments
            .iter()
            .map(|&m| m * m * (one + (one + m * m).sqrt()).recip())
            .collect();
        let width = head_inputs(self.channels, self.basis);
        let start = self.channels + OWN;
        let mut input = vec![Jet::constant(0.0); self.len() * width];
        for (atom, row) in input.chunks_exact_mut(width).enumerate() {
            row[..self.channels].copy_from_slice(&scalars[atom * self.channels..][..self.channels]);
            row[self.channels] = charges[atom];
            row[self.channels + 1] = spin[atom];
        }
        for (n, values) in self
            .neighbours
            .iter()
            .zip(rows.chunks_exact(2 * self.basis))
        {
            for (i, &v) in values.iter().enumerate() {
                let source = if i < self.basis {
                    charges[n.source]
                } else {
                    spin[n.source]
                };
                input[n.target * width + start + i] += source * v;
            }
        }
        Ok((input, rows))
    }

    /// One layer on Jets, before its activation.
    fn linear_jet<const D: usize, const O: usize, const N: usize>(
        &self,
        layer: &super::layers::Linear,
        input: &[Jet<D, O, N>],
    ) -> Vec<Jet<D, O, N>> {
        layer
            .weights(&self.weights)
            .chunks_exact(layer.in_features)
            .zip(layer.biases(&self.weights))
            .map(|(weights, &bias)| {
                weights
                    .iter()
                    .zip(input)
                    .fold(Jet::constant(bias), |sum, (&w, &x)| sum + x * w)
            })
            .collect()
    }

    /// `E_den` on Jet populations: every derivative in the populations and in
    /// what moves the features (`moves`; none at fixed features) up to the
    /// order of the Jet.
    pub(crate) fn energy_jet<const D: usize, const O: usize, const N: usize>(
        &self,
        charges: &[Jet<D, O, N>],
        moments: &[Jet<D, O, N>],
        moves: Option<&DensityMoves<Jet<D, O, N>>>,
    ) -> Result<Jet<D, O, N>> {
        let width = head_inputs(self.channels, self.basis);
        let (input, _) = self.jet_inputs(charges, moments, moves)?;
        let last = self.head.layers.len() - 1;
        let mut energy = Jet::constant(0.0);
        for (atom, row) in input.chunks_exact(width).enumerate() {
            if !self.active[atom] {
                continue;
            }
            let mut current = row.to_vec();
            for (index, layer) in self.head.layers.iter().enumerate() {
                current = self.linear_jet(layer, &current);
                if index < last {
                    current.iter_mut().for_each(|x| *x = silu_jet(*x, 0));
                }
            }
            let scale = INNER_SCALE / DENSITY_BOUND;
            energy += (current[0] * scale).tanh() * DENSITY_BOUND;
        }
        Ok(energy)
    }

    /// `∂E_den/∂q_A` and `∂E_den/∂m_A` on Jet populations: the reverse sweep
    /// of [`Self::energy_jet`], exact to the order of the Jet.
    #[allow(clippy::type_complexity)]
    pub(crate) fn potentials_jet<const D: usize, const O: usize, const N: usize>(
        &self,
        charges: &[Jet<D, O, N>],
        moments: &[Jet<D, O, N>],
        moves: Option<&DensityMoves<Jet<D, O, N>>>,
    ) -> Result<(Vec<Jet<D, O, N>>, Vec<Jet<D, O, N>>)> {
        let width = head_inputs(self.channels, self.basis);
        let start = self.channels + OWN;
        let (input, rows) = self.jet_inputs(charges, moments, moves)?;
        let layers = &self.head.layers;
        let last = layers.len() - 1;
        let one = Jet::constant(1.0);
        let mut cotangent = vec![Jet::constant(0.0); input.len()];
        for atom in (0..self.len()).filter(|&atom| self.active[atom]) {
            let mut current = input[atom * width..(atom + 1) * width].to_vec();
            let mut held = Vec::with_capacity(last);
            for (index, layer) in layers.iter().enumerate() {
                current = self.linear_jet(layer, &current);
                if index < last {
                    held.push(current.iter().map(|&x| silu_jet(x, 1)).collect::<Vec<_>>());
                    current.iter_mut().for_each(|x| *x = silu_jet(*x, 0));
                }
            }
            let t = (current[0] * (INNER_SCALE / DENSITY_BOUND)).tanh();
            let mut up = vec![(one - t * t) * INNER_SCALE];
            for (index, layer) in layers.iter().enumerate().rev() {
                if index < last {
                    for (u, &slope) in up.iter_mut().zip(&held[index]) {
                        *u = *u * slope;
                    }
                }
                let mut down = vec![Jet::constant(0.0); layer.in_features];
                for (&u, weights) in up
                    .iter()
                    .zip(layer.weights(&self.weights).chunks_exact(layer.in_features))
                {
                    for (d, &w) in down.iter_mut().zip(weights) {
                        *d += u * w;
                    }
                }
                up = down;
            }
            cotangent[atom * width..(atom + 1) * width].copy_from_slice(&up);
        }
        let mut charge = vec![Jet::constant(0.0); self.len()];
        let mut spin = vec![Jet::constant(0.0); self.len()];
        for (atom, row) in cotangent.chunks_exact(width).enumerate() {
            charge[atom] = row[self.channels];
            spin[atom] = row[self.channels + 1];
        }
        for (n, values) in self
            .neighbours
            .iter()
            .zip(rows.chunks_exact(2 * self.basis))
        {
            let row = &cotangent[n.target * width + start..(n.target + 1) * width];
            for (i, (&c, &v)) in row.iter().zip(values).enumerate() {
                let to = if i < self.basis {
                    &mut charge
                } else {
                    &mut spin
                };
                to[n.source] += c * v;
            }
        }
        for (w, &m) in spin.iter_mut().zip(moments) {
            *w = *w * m * (one + m * m).sqrt().recip();
        }
        Ok((charge, spin))
    }
}

/// The derivative number `from` (0 or 1) of `x σ(x)` on a Jet, with
/// `(x σ)⁽ᵏ⁾ = x σ⁽ᵏ⁾ + k σ⁽ᵏ⁻¹⁾`.
fn silu_jet<const D: usize, const O: usize, const N: usize>(
    x: Jet<D, O, N>,
    from: usize,
) -> Jet<D, O, N> {
    let at = x.value();
    let sigma = 1.0 / (1.0 + super::simd::exp(-at));
    let s = sigma * (1.0 - sigma);
    let odd = 1.0 - 2.0 * sigma;
    let table = [
        sigma,
        s,
        s * odd,
        s * (1.0 - 6.0 * s),
        s * odd * (1.0 - 12.0 * s),
        s * (1.0 - 30.0 * s + 120.0 * s * s),
    ];
    let mut derivatives = [0.0; 6];
    derivatives[0] = at * sigma;
    for k in 1..6 {
        derivatives[k] = at * table[k] + k as f64 * table[k - 1];
    }
    x.compose_table(&derivatives[from..])
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::molecule::{Atom, Molecule};
    use crate::nn::layers::SplitMix64;
    use crate::nn::model::{Architecture, NnModel};

    /// The Jet form against [`DensityFunctional::evaluate`] and
    /// [`DensityFunctional::kernel`], and its third derivative against a
    /// difference of the kernel.
    #[test]
    fn the_jet_form_has_the_energy_and_its_derivatives() {
        let architecture = Architecture {
            density_head: true,
            channels: 4,
            layers: 1,
            hidden_lmax: 0,
            ..Architecture::lite()
        };
        let mut model = NnModel::with_species(architecture, &[1, 8], 2).expect("model");
        let mut rng = SplitMix64::new(8);
        for tensor in model.tensor_layout() {
            if tensor.name.starts_with("density.2") {
                for value in &mut model.parameters[tensor.offset..tensor.offset + tensor.len] {
                    *value = 900.0 * rng.next_symmetric();
                }
            }
        }
        let atoms = [(8, [0.0, 0.0, 0.0]), (1, [0.0, 0.0, 1.8])]
            .map(|(atomic_number, position)| Atom {
                atomic_number,
                position,
            })
            .to_vec();
        let molecule = Molecule::with_charge_and_multiplicity(atoms, 0, 2).expect("OH");
        let shifts = model.predict(&molecule).expect("shifts");
        let density = shifts.density().expect("head");
        let (q, m) = ([-0.4, 0.4], [0.9, 0.1]);
        let (dq, dm) = ([0.7, -0.3], [-0.2, 0.5]);
        let direction = |at: &[f64; 2], step: &[f64; 2]| -> Vec<Jet<1, 3, 4>> {
            (0..2).map(|i| Jet::seeded(at[i], &[step[i]])).collect()
        };
        let jet = density
            .energy_jet(&direction(&q, &dq), &direction(&m, &dm), None)
            .expect("jet");
        let here = density.evaluate(&q, &m).expect("evaluate");
        let along =
            |v: &[f64], w: &[f64]| -> f64 { (0..2).map(|i| v[i] * dq[i] + w[i] * dm[i]).sum() };
        let second = |t: f64| {
            let q: Vec<f64> = (0..2).map(|i| q[i] + t * dq[i]).collect();
            let m: Vec<f64> = (0..2).map(|i| m[i] + t * dm[i]).collect();
            let (v, w) = density.kernel(&q, &m, &dq, &dm).expect("kernel");
            along(&v, &w)
        };
        let h = 1.0e-3;
        let expected = [
            here.energy,
            along(&here.charge_potential, &here.spin_potential),
            second(0.0),
            (second(h) - second(-h)) / (2.0 * h),
        ];
        for (order, (bar, expected)) in [1.0e-15, 1.0e-14, 1.0e-13, 1.0e-6]
            .into_iter()
            .zip(expected)
            .enumerate()
        {
            let found = jet.derivative(&[order as u8]).expect("order");
            assert!(expected.abs() > 1.0e-5, "order {order} says nothing");
            assert!(
                (found - expected).abs() < bar,
                "order {order}: {found} {expected}"
            );
        }

        // The responses along different directions, each against the difference
        // of the order below it.
        let steps = [
            (dq.to_vec(), dm.to_vec()),
            (vec![0.2, 0.6], vec![0.4, -0.1]),
            (vec![-0.5, 0.1], vec![0.3, 0.8]),
        ];
        let moved = |t: f64, along: usize| {
            let (dq, dm) = &steps[along];
            let line = |at: &[f64; 2], step: &[f64]| -> Vec<f64> {
                (0..2).map(|i| at[i] + t * step[i]).collect()
            };
            (line(&q, dq), line(&m, dm))
        };
        let concat = |(v, w): (Vec<f64>, Vec<f64>)| [v, w].concat();
        let first = |t: f64| {
            let (q, m) = moved(t, 1);
            concat(density.kernel(&q, &m, &dq, &dm).expect("kernel"))
        };
        let second = |t: f64| {
            let (q, m) = moved(t, 2);
            concat(density.multilinear(&q, &m, &steps[..2]).expect("second"))
        };
        let (value2, value3) = (
            concat(density.multilinear(&q, &m, &steps[..2]).expect("second")),
            concat(density.multilinear(&q, &m, &steps).expect("third")),
        );
        for (order, value, below) in [
            (2, value2, &first as &dyn Fn(f64) -> Vec<f64>),
            (3, value3, &second),
        ] {
            let (plus, minus) = (below(h), below(-h));
            let size = value.iter().fold(0.0f64, |m, x| m.max(x.abs()));
            assert!(size > 5.0e-5, "order {order} says nothing: {size:e}");
            for (i, x) in value.iter().enumerate() {
                let expected = (plus[i] - minus[i]) / (2.0 * h);
                assert!(
                    (x - expected).abs() < 1.0e-9,
                    "order {order}, {i}: {x} {expected}"
                );
            }
        }
        assert!(density.multilinear(&q, &m, &steps[..1]).is_err());
    }
}
