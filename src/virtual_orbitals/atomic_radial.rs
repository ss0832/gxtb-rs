// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Spherical closed-shell radial RHF in an orthogonal Gaussian basis.
//! Roothaan's variational equations (<https://doi.org/10.1103/RevModPhys.23.69>)
//! and Pulay DIIS (<https://doi.org/10.1016/0009-2614(80)80396-4>) are applied
//! to each fixed-occupation angular sector. All energies and physical
//! orbital gradients are in hartree. The Gaussian exponents are in bohr⁻².

use super::{atomic_eri::AtomicEri, gaussians::Integrals, invalid, symmetric_eigen};
use crate::formula::CoulombShell;
use crate::matrix::Matrix;
use crate::scf::{DiisMixer, EigenDecomposition, density_from_orbitals};
use crate::{Atom, Molecule, Result};

const ENERGY_TOLERANCE: f64 = 2e-12;
const GRADIENT_TOLERANCE: f64 = 5e-9;
const MAX_CYCLES: usize = 150;

/// Evaluation at one DIIS iteration.
#[derive(Clone, Debug)]
pub struct RadialIteration {
    pub energy_hartree: f64,
    pub energy_change_hartree: f64,
    pub orbital_gradient_hartree: f64,
}

/// Integer-occupied spherical core. Spatial shells are ordered by l, then
/// orbital eigenvalue. All (2l+1) components of each shell are occupied.
#[derive(Clone, Debug)]
pub struct AtomicSemicore {
    pub energy_hartree: f64,
    pub shells: Vec<CoulombShell>,
    pub orbital_energies_hartree: Vec<f64>,
    pub history: Vec<RadialIteration>,
    pub minimum_radial_overlap: f64,
}

#[derive(Clone, Copy)]
struct Pair(usize, usize);

impl Pair {
    fn weight(self) -> f64 {
        if self.0 == self.1 {
            1.0
        } else {
            std::f64::consts::SQRT_2
        }
    }
}

fn pack(m: &Matrix, pairs: &[Pair]) -> Vec<f64> {
    pairs.iter().map(|&p| m[(p.0, p.1)] * p.weight()).collect()
}

fn unpack(n: usize, values: &[f64], pairs: &[Pair]) -> Matrix {
    let mut m = Matrix::zeros(n, n);
    for (&p, &v) in pairs.iter().zip(values) {
        m[(p.0, p.1)] = v / p.weight();
        m[(p.1, p.0)] = m[(p.0, p.1)];
    }
    m
}

struct Block {
    l: usize,
    offset: usize,
    occupied: usize,
    orthogonalizer: Matrix,
    pair_transform: Matrix,
    h: Vec<f64>,
}

impl Block {
    fn new(
        l: usize,
        offset: usize,
        occupied: usize,
        integers: &Integrals,
        n: usize,
        pairs: &[Pair],
    ) -> Result<(Self, f64)> {
        let radial = |a: &Matrix| {
            let width = 2 * l + 1;
            let mut m = Matrix::zeros(n, n);
            for i in 0..n {
                for j in 0..n {
                    m[(i, j)] = a[(offset + width * i, offset + width * j)];
                }
            }
            m
        };
        let eig = symmetric_eigen(&radial(&integers.overlap))?;
        let min = eig.values[0];
        if min <= f64::EPSILON * n as f64 * eig.values[n - 1] {
            return Err(invalid(format!(
                "the l={l} semicore metric is rank deficient (smallest eigenvalue {min:.3e})"
            )));
        }
        let mut w = eig.vectors;
        for j in 0..n {
            for i in 0..n {
                w[(i, j)] /= eig.values[j].sqrt();
            }
        }
        // Frobenius-orthonormal coordinates for symmetric radial densities.
        let mut t = Matrix::zeros(pairs.len(), pairs.len());
        for (p, &Pair(i, j)) in pairs.iter().enumerate() {
            for (q, &Pair(k, l)) in pairs.iter().enumerate() {
                let mut value = w[(i, k)] * w[(j, l)];
                if k != l {
                    value += w[(i, l)] * w[(j, k)];
                }
                t[(p, q)] = pairs[p].weight() * value / pairs[q].weight();
            }
        }
        let h = pack(&super::congruence(&radial(&integers.core), &w)?, pairs);
        Ok((
            Self {
                l,
                offset,
                occupied,
                orthogonalizer: w,
                pair_transform: t,
                h,
            },
            min,
        ))
    }

    fn ao(&self, i: usize, m: usize) -> usize {
        self.offset + i * self.width() + m
    }

    fn width(&self) -> usize {
        2 * self.l + 1
    }
}

fn interaction(eri: &mut AtomicEri, bra: &Block, ket: &Block, pairs: &[Pair]) -> Result<Matrix> {
    let mut raw = Matrix::zeros(pairs.len(), pairs.len());
    for (p, &Pair(i, j)) in pairs.iter().enumerate() {
        let i = bra.ao(i, 0);
        let j = bra.ao(j, 0);
        for (q, &Pair(k, l)) in pairs.iter().enumerate() {
            let mut element = 0.0;
            for m in 0..ket.width() {
                let r = ket.ao(k, m);
                let s = ket.ao(l, m);
                let coulomb = eri.integral(i, j, r, s);
                let exchange = if k == l {
                    eri.integral(i, r, j, s)
                } else {
                    0.5 * (eri.integral(i, r, j, s) + eri.integral(i, s, j, r))
                };
                element += coulomb - 0.5 * exchange;
            }
            raw[(p, q)] = element * pairs[p].weight() * pairs[q].weight();
        }
    }
    eri.clear_radial_cache();
    bra.pair_transform
        .transpose()
        .mul(&raw.mul(&ket.pair_transform)?)
}

fn trace_dot(values: impl Iterator<Item = f64>) -> f64 {
    let mut sum = 0.0;
    let mut correction = 0.0;
    for value in values {
        let delta = value - correction;
        let next = sum + delta;
        correction = (next - sum) - delta;
        sum = next;
    }
    sum
}

/// Regenerate one frozen-core atom from the scalar q-vSZP ECP and an
/// element-independent common Gaussian mesh [0.025, 160] bohr⁻².
pub fn spherical_semicore(z: u8, radial_count: usize) -> Result<AtomicSemicore> {
    let fixed: &[usize] = match z {
        58..=71 | 89..=103 => &[2, 2, 1],
        87 | 88 => &[1, 1],
        _ => {
            return Err(invalid(
                "no additional semicore shells for the selected element",
            ));
        }
    };
    if !(3..=32).contains(&radial_count) {
        return Err(invalid(
            "the radial generator requires 3–32 primitives per angular momentum",
        ));
    }
    let n = radial_count;
    let potential = super::ecp::potential(z)?;
    let total_core: usize = fixed
        .iter()
        .enumerate()
        .map(|(l, &o)| 2 * (2 * l + 1) * o)
        .sum();
    let molecule = Molecule::new(
        vec![Atom {
            atomic_number: z,
            position: [0.0; 3],
        }],
        i32::from(z) - (potential.ncore + total_core) as i32,
    )?;
    let exponents: Vec<_> = (0..n)
        .map(|i| 160.0 * (0.025_f64 / 160.0).powf(i as f64 / (n - 1) as f64))
        .collect();
    let mut shells = Vec::new();
    for l in 0..fixed.len() {
        for (i, &exponent) in exponents.iter().enumerate() {
            shells.push(CoulombShell {
                center: [0.0; 3],
                angular_momentum: l,
                ao_offset: l * l * n + (2 * l + 1) * i,
                exponents: vec![exponent],
                coefficients: vec![1.0],
            });
        }
    }
    let ints = Integrals::build(&molecule, &shells, false)?;
    let mut eri = AtomicEri::new(&shells)?;
    let pairs: Vec<_> = (0..n)
        .flat_map(|i| (0..=i).map(move |j| Pair(i, j)))
        .collect();
    let mut minimum_radial_overlap = f64::INFINITY;
    let mut blocks = Vec::new();
    for (l, &occ) in fixed.iter().enumerate() {
        let (block, min) = Block::new(l, l * l * n, occ, &ints, n, &pairs)?;
        minimum_radial_overlap = minimum_radial_overlap.min(min);
        blocks.push(block);
    }
    let mut kernels = vec![vec![Matrix::zeros(0, 0); blocks.len()]; blocks.len()];
    for (a, bra) in blocks.iter().enumerate() {
        for (b, ket) in blocks[..=a].iter().enumerate() {
            let mut k = interaction(&mut eri, bra, ket, &pairs)?;
            if a == b {
                k.symmetrize();
            } else {
                kernels[b][a] = k
                    .transpose()
                    .scaled(bra.width() as f64 / ket.width() as f64);
            }
            kernels[a][b] = k;
        }
    }
    let diagonalize = |fock: &[Vec<f64>]| -> Result<(Vec<EigenDecomposition>, Vec<Matrix>)> {
        let mut orbitals = Vec::new();
        let mut densities = Vec::new();
        for (f, block) in fock.iter().zip(&blocks) {
            let eigen = symmetric_eigen(&unpack(n, f, &pairs))?;
            densities.push(density_from_orbitals(&eigen.vectors, 2 * block.occupied)?);
            orbitals.push(eigen);
        }
        Ok((orbitals, densities))
    };
    let physical = |densities: &[Matrix]| -> Result<Vec<Vec<f64>>> {
        let density: Vec<_> = densities.iter().map(|d| pack(d, &pairs)).collect();
        let mut fock = Vec::new();
        for (block, row) in blocks.iter().zip(&kernels) {
            let mut f = block.h.clone();
            for (k, d) in row.iter().zip(&density) {
                for (target, contribution) in f.iter_mut().zip(k.mul_vec(d)?) {
                    *target += contribution;
                }
            }
            fock.push(f);
        }
        Ok(fock)
    };
    let h: Vec<_> = blocks.iter().map(|b| b.h.clone()).collect();
    let (_, density) = diagonalize(&h)?;
    let (_, mut density) = diagonalize(&physical(&density)?)?;
    let mut fock = physical(&density)?;
    let mut diis = DiisMixer::new(8);
    let mut history = Vec::new();
    for _ in 0..MAX_CYCLES {
        let mut residual = Vec::new();
        for ((p, f), block) in density.iter().zip(&fock).zip(&blocks) {
            let f = unpack(n, f, &pairs);
            let commutator = f.mul(p)?.sub(&p.mul(&f)?)?;
            let weight = (block.width() as f64).sqrt();
            residual.extend(pack(&commutator, &pairs).into_iter().map(|v| weight * v));
        }
        diis.push(fock.iter().flatten().copied().collect(), residual)?;
        let candidate: Vec<_> = if let Some(v) = diis.extrapolate()? {
            v.chunks_exact(pairs.len()).map(<[f64]>::to_vec).collect()
        } else {
            fock.clone()
        };
        let (orbitals, next) = diagonalize(&candidate)?;
        let next_fock = physical(&next)?;
        let mut step = 0.0;
        let mut gradient_squared = 0.0;
        let mut energy = 0.0;
        for (l, block) in blocks.iter().enumerate() {
            let width = block.width() as f64;
            let d = pack(&next[l], &pairs);
            let dp = pack(&next[l].sub(&density[l])?, &pairs);
            step += 0.5
                * width
                * trace_dot(
                    dp.iter()
                        .zip(next_fock[l].iter().zip(&fock[l]))
                        .map(|(p, (fn_, fo))| p * (fn_ + fo)),
                );
            energy += 0.5
                * width
                * trace_dot(
                    d.iter()
                        .zip(next_fock[l].iter().zip(&h[l]))
                        .map(|(p, (f, h))| p * (f + h)),
                );
            let f = super::congruence(&unpack(n, &next_fock[l], &pairs), &orbitals[l].vectors)?;
            for i in 0..block.occupied {
                for a in block.occupied..n {
                    gradient_squared += width * f[(a, i)].powi(2);
                }
            }
        }
        let gradient = gradient_squared.sqrt();
        history.push(RadialIteration {
            energy_hartree: energy,
            energy_change_hartree: step,
            orbital_gradient_hartree: gradient,
        });
        if step.abs() < ENERGY_TOLERANCE && gradient < GRADIENT_TOLERANCE {
            let mut orbital_energies = Vec::new();
            let mut occupied_shells = Vec::new();
            let mut offset = 0;
            for (l, block) in blocks.iter().enumerate() {
                let mut c = Matrix::zeros(n, block.occupied);
                for i in 0..n {
                    for j in 0..block.occupied {
                        c[(i, j)] = orbitals[l].vectors[(i, j)];
                    }
                }
                let occupied = super::congruence(&unpack(n, &next_fock[l], &pairs), &c)?;
                let canonical = symmetric_eigen(&occupied)?;
                let coefficients = block.orthogonalizer.mul(&c.mul(&canonical.vectors)?)?;
                for j in 0..block.occupied {
                    let mut radial = (0..n).map(|i| coefficients[(i, j)]).collect::<Vec<_>>();
                    let pivot = radial
                        .iter()
                        .max_by(|a, b| a.abs().total_cmp(&b.abs()))
                        .unwrap();
                    let sign = pivot.signum();
                    radial.iter_mut().for_each(|v| *v *= sign);
                    orbital_energies.push(canonical.values[j]);
                    occupied_shells.push(CoulombShell {
                        center: [0.0; 3],
                        angular_momentum: l,
                        ao_offset: offset,
                        exponents: exponents.clone(),
                        coefficients: radial,
                    });
                    offset += block.width();
                }
            }
            return Ok(AtomicSemicore {
                energy_hartree: energy,
                shells: occupied_shells,
                orbital_energies_hartree: orbital_energies,
                history,
                minimum_radial_overlap,
            });
        }
        density = next;
        fock = next_fock;
    }
    let end = history.last().unwrap();
    Err(invalid(format!(
        "atomic semicore SCF for Z={z}, {n} primitives failed (energy step {:.3e} Eh, orbital gradient {:.3e} Eh)",
        end.energy_change_hartree, end.orbital_gradient_hartree
    )))
}
