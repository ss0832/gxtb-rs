// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Image sums of the short-range charge kernels of a periodic cell.
//!
//! The second-order kernel `γ − 1/r` and the third-order `τ` depend on a pair
//! of shells through the harmonic average `h` of their hardnesses alone, and
//! on an image through its distance. The distances of an atom pair are formed
//! once, and the sums over them run in the lanes of [`crate::simd`].

use rayon::prelude::*;

use super::charge_kernels::add_sparse_shell_pair_derivatives;
use super::derivative_sink::{DerivativeFamily, DerivativeSink};
use super::*;
use crate::formula::charge::GXTB_EFFECTIVE_COULOMB_DAMPING_OMEGA as OMEGA;
use crate::formula::{harmonic_hubbard_average, harmonic_hubbard_average_deriv_eta_i};
use crate::formula::thirdorder::{TAU3_OFFSITE_DECAY, TAU3_OFFSITE_PREF};
use crate::simd::{LANES, Lanes, VectorLoop, dispatch, exp};

/// A radial kernel of the distance and the harmonic average.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum ChargeKernel {
    /// `γ(r, h) − 1/r` with the exponent of the parameter file.
    Gamma2 { gexp: f64 },
    /// The offsite `τ(r, h)`.
    Tau3,
}

/// `Σ f(|d|)`, `Σ ∂f/∂h` and `Σ f′(|d|) d/|d|` over the images of a pair.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(super) struct PairSum {
    pub value: f64,
    pub by_average: f64,
    pub gradient: [f64; 3],
}

/// The displacements of the images of one atom pair in lanes.
struct PairImages {
    distances: Vec<Lanes>,
    directions: [Vec<Lanes>; 3],
}

/// Distance of an unused lane: every kernel is far below the last digit of
/// any sum there, and none overflows.
const UNUSED: f64 = 1.0e3;

impl PairImages {
    /// The images of `r_a − r_b` within `cutoff`, without the pair itself for
    /// `same_atom`.
    fn new(
        base: [f64; 3],
        same_atom: bool,
        images: &[crate::periodic::LatticeImage],
        cutoff: f64,
    ) -> Self {
        let mut columns: [Vec<f64>; 4] = Default::default();
        for image in images {
            if same_atom && image.is_home() {
                continue;
            }
            let d: [f64; 3] = std::array::from_fn(|x| base[x] + image.translation[x]);
            let r = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
            if r <= 1.0e-12 || r > cutoff {
                continue;
            }
            columns[0].push(r);
            for axis in 0..3 {
                columns[1 + axis].push(d[axis] / r);
            }
        }
        let lanes = |column: &[f64], fill: f64| -> Vec<Lanes> {
            column.chunks(LANES).map(|chunk| Lanes::load(chunk, fill)).collect()
        };
        Self {
            distances: lanes(&columns[0], UNUSED),
            directions: std::array::from_fn(|axis| lanes(&columns[1 + axis], 0.0)),
        }
    }

    fn sum(&self, kernel: ChargeKernel, average: f64, derivatives: bool) -> PairSum {
        match kernel {
            ChargeKernel::Gamma2 { gexp } if gexp != 1.0 => self.general_gamma(gexp, average),
            _ => dispatch(SumLoop {
                images: self,
                kernel,
                average,
                derivatives,
            }),
        }
    }

    /// The second-order kernel for an exponent other than one.
    fn general_gamma(&self, gexp: f64, h: f64) -> PairSum {
        let mut out = PairSum::default();
        for (index, lanes) in self.distances.iter().enumerate() {
            for (lane, &r) in lanes.0.iter().enumerate() {
                if r == UNUSED {
                    continue;
                }
                out.value += gxtb_effective_coulomb_gamma(r, h, h, gexp) - 1.0 / r;
                // Both hardnesses equal h, whose average moves with half of each.
                out.by_average += 2.0 * gxtb_effective_coulomb_gamma_deriv_eta_i(r, h, h, gexp);
                let slope = gxtb_effective_coulomb_gamma_deriv_r(r, h, h, gexp) + 1.0 / (r * r);
                for (sum, direction) in out.gradient.iter_mut().zip(&self.directions) {
                    *sum += slope * direction[index].0[lane];
                }
            }
        }
        out
    }
}

struct SumLoop<'a> {
    images: &'a PairImages,
    kernel: ChargeKernel,
    average: f64,
    derivatives: bool,
}

impl VectorLoop for SumLoop<'_> {
    type Output = PairSum;

    #[inline(always)]
    fn run(self) -> PairSum {
        let inverse = Lanes::splat(1.0 / self.average);
        let one = Lanes::splat(1.0);
        let mut value = Lanes::ZERO;
        let mut by_average = Lanes::ZERO;
        let mut gradient = [Lanes::ZERO; 3];
        for (index, &r) in self.images.distances.iter().enumerate() {
            let (f, f_h, f_r) = match self.kernel {
                ChargeKernel::Gamma2 { .. } => {
                    // γ = 1/K, K = r + x, x = e^{−ωr}/h; the differences from
                    // 1/r are written without a cancellation.
                    let x = exp(Lanes::splat(-OMEGA) * r) * inverse;
                    let k = r + x;
                    let per_k = one / k;
                    let per_r = one / r;
                    let per_k2 = per_k * per_k;
                    (
                        -(x * per_r * per_k),
                        x * inverse * per_k2,
                        x * (r + k + Lanes::splat(OMEGA) * r * r) * per_r * per_r * per_k2,
                    )
                }
                ChargeKernel::Tau3 => {
                    // τ = A u e^{−x} (1 − x/2), u = r/h, x = c u.
                    let u = r * inverse;
                    let x = Lanes::splat(TAU3_OFFSITE_DECAY) * u;
                    let decay = Lanes::splat(TAU3_OFFSITE_PREF) * exp(-x);
                    let half = Lanes::splat(0.5);
                    let slope = decay * (one - (x + x) + half * x * x) * inverse;
                    (decay * u * (one - half * x), -(slope * u), slope)
                }
            };
            value = value + f;
            if self.derivatives {
                by_average = by_average + f_h;
                for (sum, direction) in gradient.iter_mut().zip(&self.images.directions) {
                    *sum = *sum + f_r * direction[index];
                }
            }
        }
        PairSum {
            value: value.sum(),
            by_average: by_average.sum(),
            gradient: gradient.map(Lanes::sum),
        }
    }
}

/// The shells of a cell as the charge kernels see them.
pub(super) struct ChargeShells<'a> {
    pub atoms: &'a [usize],
    pub active: &'a [bool],
    pub hardness: &'a [f64],
}

/// What a kernel adds to the image sum of an atom pair or of a shell pair of
/// one atom.
pub(super) trait PairExtras: Sync {
    /// Added to the value and to the gradient of every shell pair of the atoms
    /// `a ≤ b`.
    fn atoms(&self, a: usize, b: usize, displacement: [f64; 3]) -> (f64, [f64; 3]);
    /// The kernel of two shells of one atom at distance zero, as a function
    /// of the harmonic average, and its derivative.
    fn onsite(&self, average: f64) -> (f64, f64);
}

/// The matrix of `kernel` over the active shells with `extras` on it. With
/// `eta_derivatives`, the hardness response `(component, dη/dR)` of each shell,
/// its derivative goes to `sink` as `family`.
#[allow(clippy::too_many_arguments)]
pub(super) fn periodic_charge_matrix(
    kernel: ChargeKernel,
    family: DerivativeFamily,
    positions: &[[f64; 3]],
    shells: &ChargeShells<'_>,
    images: &[crate::periodic::LatticeImage],
    cutoff: f64,
    extras: &impl PairExtras,
    eta_derivatives: Option<&[Vec<(usize, f64)>]>,
    sink: &mut dyn DerivativeSink,
) -> Matrix {
    let nat = positions.len();
    let nshell = shells.atoms.len();
    let mut shells_of = vec![Vec::new(); nat];
    for (shell, &atom) in shells.atoms.iter().enumerate() {
        if shells.active[shell] {
            shells_of[atom].push(shell);
        }
    }
    let pairs: Vec<(usize, usize)> =
        (0..nat / sink.cells()).flat_map(|a| (a..nat).map(move |b| (a, b))).collect();
    let mut matrix = Matrix::zeros(nshell, nshell);
    for chunk in pairs.chunks(4096) {
        let sums: Vec<Vec<(usize, usize, PairSum)>> = chunk
            .par_iter()
            .map(|&(a, b)| {
                let base: [f64; 3] = std::array::from_fn(|x| positions[a][x] - positions[b][x]);
                let images = PairImages::new(base, a == b, images, cutoff);
                let (offset, field) = extras.atoms(a, b, base);
                let mut out = Vec::new();
                for &i in &shells_of[a] {
                    for &j in shells_of[b].iter().filter(|&&j| a != b || j >= i) {
                        let (eta_i, eta_j) = (shells.hardness[i], shells.hardness[j]);
                        if eta_i + eta_j <= 1.0e-12 {
                            continue;
                        }
                        let average = harmonic_hubbard_average(eta_i, eta_j);
                        let mut sum = images.sum(kernel, average, eta_derivatives.is_some());
                        sum.value += offset;
                        if a == b {
                            let (value, slope) = extras.onsite(average);
                            sum.value += value;
                            sum.by_average += slope;
                            // The images ±T of an atom pull on it equally.
                            sum.gradient = [0.0; 3];
                        } else {
                            for (total, field) in sum.gradient.iter_mut().zip(field) {
                                *total += field;
                            }
                        }
                        out.push((i, j, sum));
                    }
                }
                out
            })
            .collect();
        for (&(a, b), sums) in chunk.iter().zip(sums) {
            for (i, j, sum) in sums {
                matrix[(i, j)] = sum.value;
                matrix[(j, i)] = sum.value;
                let Some(eta) = eta_derivatives else {
                    continue;
                };
                if a != b {
                    for (axis, &slope) in sum.gradient.iter().enumerate() {
                        for (component, slope) in [(3 * a + axis, slope), (3 * b + axis, -slope)] {
                            sink.add_element(family, component, i, j, slope);
                            sink.add_element(family, component, j, i, slope);
                        }
                    }
                }
                let (eta_i, eta_j) = (shells.hardness[i], shells.hardness[j]);
                add_sparse_shell_pair_derivatives(
                    sink,
                    family,
                    i,
                    j,
                    i != j,
                    &eta[i],
                    sum.by_average * harmonic_hubbard_average_deriv_eta_i(eta_i, eta_j),
                    &eta[j],
                    sum.by_average * harmonic_hubbard_average_deriv_eta_i(eta_j, eta_i),
                    1.0,
                );
            }
        }
    }
    matrix
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::periodic::{Lattice, LatticeImage, Periodicity, lattice_translations_within};
    use crate::simd::{InstructionSet, set_instruction_set};

    /// The offsite `τ(r, h)` as the molecular builder writes it.
    fn tau(r: f64, h: f64) -> f64 {
        let u = r / h;
        let x = TAU3_OFFSITE_DECAY * u;
        TAU3_OFFSITE_PREF * u * (-x).exp() * (1.0 - 0.5 * x)
    }

    fn value(kernel: ChargeKernel, r: f64, h: f64) -> f64 {
        match kernel {
            ChargeKernel::Gamma2 { gexp } => gxtb_effective_coulomb_gamma(r, h, h, gexp) - 1.0 / r,
            ChargeKernel::Tau3 => tau(r, h),
        }
    }

    fn total(
        kernel: ChargeKernel,
        base: [f64; 3],
        same_atom: bool,
        images: &[LatticeImage],
        cutoff: f64,
        h: f64,
    ) -> f64 {
        images
            .iter()
            .filter(|image| !(same_atom && image.is_home()))
            .map(|image| {
                (0..3).map(|x| (base[x] + image.translation[x]).powi(2)).sum::<f64>().sqrt()
            })
            .filter(|&r| r > 1.0e-12 && r <= cutoff)
            .map(|r| value(kernel, r, h))
            .sum()
    }

    /// Every kernel, on lattices of each periodicity, for a pair and for an
    /// atom with its images, against plain sums and their differences.
    #[test]
    fn sums_match_plain_loops_and_their_differences() {
        let rows = [[7.3, 0.2, 0.0], [-0.4, 8.1, 0.3], [0.5, 0.0, 9.2]];
        let kernels = [
            ChargeKernel::Gamma2 { gexp: 1.0 },
            ChargeKernel::Gamma2 { gexp: 1.4 },
            ChargeKernel::Tau3,
        ];
        for mask in [[true; 3], [true, true, false], [false, true, false]] {
            let lattice =
                Lattice::with_periodicity(rows, Periodicity::new(mask).unwrap()).unwrap();
            // No image exactly at the cutoff, where a difference would jump.
            let cutoff = 24.3;
            let images = lattice_translations_within(&lattice, cutoff, 12.0).unwrap();
            for kernel in kernels {
                for (base, same_atom) in [([0.0; 3], true), ([2.1, -1.4, 0.9], false)] {
                    for h in [0.21, 0.47, 0.9] {
                        let label = format!("{kernel:?} {mask:?} {base:?} {h}");
                        let pair = PairImages::new(base, same_atom, &images, cutoff);
                        let sum = pair.sum(kernel, h, true);
                        let direct = |base, h| total(kernel, base, same_atom, &images, cutoff, h);
                        let expected = direct(base, h);
                        assert!(expected != 0.0, "{label}");
                        assert!(
                            (sum.value - expected).abs() <= 1.0e-13 * expected.abs().max(1.0e-3),
                            "{label}: {} {expected}",
                            sum.value
                        );
                        let only_value = pair.sum(kernel, h, false);
                        assert!((only_value.value - sum.value).abs() <= 1.0e-15 * expected.abs());
                        let step = 1.0e-5;
                        let slope = (direct(base, h + step) - direct(base, h - step)) / (2.0 * step);
                        assert!(
                            (sum.by_average - slope).abs() <= 1.0e-6 * slope.abs() + 1.0e-10,
                            "{label}: {} {slope}",
                            sum.by_average
                        );
                        for axis in 0..3 {
                            let mut moved = [base; 2];
                            moved[0][axis] += step;
                            moved[1][axis] -= step;
                            let slope = (direct(moved[0], h) - direct(moved[1], h)) / (2.0 * step);
                            assert!(
                                (sum.gradient[axis] - slope).abs() <= 1.0e-6 * slope.abs() + 1.0e-8,
                                "{label} axis {axis}: {} {slope}",
                                sum.gradient[axis]
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn sums_have_the_same_bits_on_every_instruction_set() {
        let lattice = Lattice::new([[6.1, 0.0, 0.0], [0.3, 5.9, 0.0], [0.0, 0.7, 6.6]]).unwrap();
        let images = lattice_translations_within(&lattice, 40.0, 6.0).unwrap();
        let pair = PairImages::new([1.2, 0.4, -2.0], false, &images, 40.0);
        for kernel in [ChargeKernel::Gamma2 { gexp: 1.0 }, ChargeKernel::Tau3] {
            let mut seen = Vec::new();
            for route in [InstructionSet::Baseline, InstructionSet::Avx2] {
                if set_instruction_set(route) {
                    let sum = pair.sum(kernel, 0.4, true);
                    let [x, y, z] = sum.gradient;
                    seen.push([sum.value, sum.by_average, x, y, z].map(f64::to_bits));
                }
            }
            assert!(seen.iter().all(|bits| *bits == seen[0]), "{kernel:?}");
        }
    }
}
