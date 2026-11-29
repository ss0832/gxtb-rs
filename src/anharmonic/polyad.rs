// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Cubic Fermi couplings between harmonic occupation states.

use std::collections::{BTreeMap, BTreeSet};

use crate::error::{GxtbError, Result};
use crate::matrix::Matrix;
use crate::scf::generalized_symmetric_eigen;

use super::vpt2::RESONANCE_THRESHOLD_CM;

#[derive(Clone, Debug)]
pub struct FermiPolyad {
    /// Occupations in order of increasing uncoupled transition energy.
    pub occupations: Vec<Vec<usize>>,
    /// Eigenvalues relative to the ground state, in wavenumbers.
    pub energies_cm: Vec<f64>,
    /// Signed amplitude of each basis state in each eigenstate.
    pub amplitudes: Vec<Vec<f64>>,
}

pub(super) struct FermiCoupling {
    pub parent: usize,
    pub a: usize,
    pub b: usize,
    pub cubic: f64,
}

pub(super) fn fermi_gap(parent: usize, a: usize, b: usize, omega: &[f64]) -> f64 {
    omega[parent] - (omega[a] + omega[b])
}

pub(super) fn inverse_gap(parent: usize, a: usize, b: usize, omega: &[f64]) -> f64 {
    if parent == a {
        return -1.0 / omega[b];
    }
    if parent == b {
        return -1.0 / omega[a];
    }
    let gap = fermi_gap(parent, a, b, omega);
    if gap.abs() < RESONANCE_THRESHOLD_CM {
        0.0
    } else {
        gap.recip()
    }
}

impl FermiCoupling {
    fn neighbor(&self, state: &[usize], split: bool) -> Option<Vec<usize>> {
        let mut next = state.to_vec();
        if split {
            next[self.parent] = next[self.parent].checked_sub(1)?;
            next[self.a] += 1;
            next[self.b] += 1;
        } else {
            next[self.a] = next[self.a].checked_sub(1)?;
            next[self.b] = next[self.b].checked_sub(1)?;
            next[self.parent] += 1;
        }
        Some(next)
    }

    /// Matrix element of (1/6) sum Phi_ijk q_i q_j q_k for a parent quantum
    /// converted into two daughter quanta.
    fn element(&self, state: &[usize]) -> f64 {
        let repeated = self.a == self.b;
        let occupation = state[self.parent] as f64
            * (state[self.a] + 1) as f64
            * (state[self.b] + if repeated { 2 } else { 1 }) as f64;
        let multiplicity = if repeated { 0.5 } else { 1.0 };
        self.cubic * multiplicity * (occupation / 8.0).sqrt()
    }
}

fn deperturbed_energy(state: &[usize], omega: &[f64], x: &[Vec<f64>]) -> f64 {
    let mut energy = 0.0;
    for (i, &v) in state.iter().enumerate() {
        let vi = v as f64;
        energy += vi * omega[i] + vi * (vi + 1.0) * x[i][i];
        for j in i + 1..state.len() {
            let vj = state[j] as f64;
            energy += (vi * vj + 0.5 * (vi + vj)) * x[i][j];
        }
    }
    energy
}

pub(super) fn solve_polyads(
    omega: &[f64],
    x: &[Vec<f64>],
    couplings: &[FermiCoupling],
    fundamentals: &mut [f64],
) -> Result<Vec<FermiPolyad>> {
    let mut polyads = Vec::new();
    let mut seen = BTreeSet::new();
    for rule in couplings {
        let mut initial = vec![0; omega.len()];
        initial[rule.parent] = 1;
        if !seen.insert(initial.clone()) {
            continue;
        }
        let mut basis = vec![initial];
        let mut i = 0;
        while i < basis.len() {
            for coupling in couplings {
                for split in [true, false] {
                    if let Some(next) = coupling.neighbor(&basis[i], split) {
                        if seen.insert(next.clone()) {
                            if basis.len() >= 4096 {
                                return Err(GxtbError::InvalidInput(
                                    "the connected Fermi polyad exceeds 4096 states in the dense variational solver".into()
                                ));
                            }
                            basis.push(next);
                        }
                    }
                }
            }
            i += 1;
        }
        let mut basis: Vec<_> = basis
            .into_iter()
            .map(|s| (deperturbed_energy(&s, omega, x), s))
            .collect();
        basis.sort_by(|(e, a), (f, b)| e.total_cmp(f).then_with(|| a.cmp(b)));
        let size = basis.len();
        let indices: BTreeMap<&[usize], usize> = basis
            .iter()
            .enumerate()
            .map(|(i, (_, s))| (s.as_slice(), i))
            .collect();
        let mut h = Matrix::zeros(size, size);
        for (i, (diagonal, state)) in basis.iter().enumerate() {
            h[(i, i)] = *diagonal;
            for coupling in couplings {
                if let Some(next) = coupling.neighbor(state, true) {
                    let j = indices[next.as_slice()];
                    let element = coupling.element(state);
                    h[(i, j)] += element;
                    h[(j, i)] += element;
                }
            }
        }
        let eigen = generalized_symmetric_eigen(&h, &Matrix::identity(size))?;
        let mut amplitudes = Vec::with_capacity(size);
        for (i, (_, state)) in basis.iter().enumerate() {
            // Energy-order continuation assigns distinct levels to the basis
            // states. The full amplitudes quantify each state's actual character.
            if state.iter().sum::<usize>() == 1 {
                if let Some(mode) = state.iter().position(|&v| v == 1) {
                    fundamentals[mode] = eigen.values[i];
                }
            }
            amplitudes.push((0..size).map(|j| eigen.vectors[(i, j)]).collect());
        }
        polyads.push(FermiPolyad {
            occupations: basis.into_iter().map(|(_, s)| s).collect(),
            energies_cm: eigen.values,
            amplitudes,
        });
    }
    Ok(polyads)
}
