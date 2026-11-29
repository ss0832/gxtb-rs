// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Occupation-transfer selection for vibrational resonance polyads.
//!
//! The basis is a tensor product of dimensionless harmonic oscillators.
//! Quartic-order Darling–Dennison terms conserve excitation energy near the
//! 1:1, 2:2 or 1:3 harmonic condition. A one-quantum exchange also needs
//! quartic monomials with two spectator indices. See Rosnik and Polik,
//! [Mol. Phys. 112, 261–300 (2014)](https://doi.org/10.1080/00268976.2013.808386).

use std::collections::BTreeSet;

use super::vpt2::RESONANCE_THRESHOLD_CM;

#[derive(Clone, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub(super) struct Transfer {
    pub from: Vec<usize>,
    pub to: Vec<usize>,
}

impl Transfer {
    pub fn neighbor(&self, state: &[usize], forwards: bool) -> Option<Vec<usize>> {
        let (from, to) = if forwards {
            (&self.from, &self.to)
        } else {
            (&self.to, &self.from)
        };
        if from.iter().enumerate().any(|(index, &mode)| {
            state[mode]
                <= from[..index]
                    .iter()
                    .filter(|&&earlier| earlier == mode)
                    .count()
        }) {
            return None;
        }
        let mut next = state.to_vec();
        for &mode in from {
            next[mode] -= 1;
        }
        for &mode in to {
            next[mode] += 1;
        }
        Some(next)
    }
}

fn harmonic_energy(modes: &[usize], frequencies: &[f64]) -> f64 {
    modes.iter().map(|&mode| frequencies[mode]).sum()
}

fn add_transfer(transfers: &mut BTreeSet<Transfer>, from: &[usize], to: &[usize]) {
    // A common quantum is a spectator. Its lower-rank transfer is already
    // generated and its quartic monomial is included through that spectator.
    if from.iter().any(|mode| to.contains(mode)) {
        return;
    }
    let (from, to) = if from < to { (from, to) } else { (to, from) };
    transfers.insert(Transfer {
        from: from.to_vec(),
        to: to.to_vec(),
    });
}

pub(super) fn quartic_transfers(omega: &[f64]) -> Vec<Transfer> {
    let n = omega.len();
    let threshold = RESONANCE_THRESHOLD_CM;
    let mut transfers = BTreeSet::new();
    let mut single: Vec<_> = omega.iter().copied().enumerate().collect();
    single.sort_by(|a, b| a.1.total_cmp(&b.1).then(a.0.cmp(&b.0)));
    for (i, &(mode, value)) in single.iter().enumerate() {
        for &(other, energy) in &single[i + 1..] {
            if energy - value >= threshold {
                break;
            }
            add_transfer(&mut transfers, &[mode], &[other]);
        }
    }

    let mut pairs = Vec::new();
    for i in 0..n {
        for j in i..n {
            pairs.push(([i, j], omega[i] + omega[j]));
        }
    }
    pairs.sort_by(|a, b| a.1.total_cmp(&b.1).then(a.0.cmp(&b.0)));
    for (i, &(first, value)) in pairs.iter().enumerate() {
        for &(second, energy) in &pairs[i + 1..] {
            if energy - value >= threshold {
                break;
            }
            add_transfer(&mut transfers, &first, &second);
        }
    }

    let maximum = single.last().map_or(0.0, |&(_, e)| e) + threshold;
    for i in 0..n {
        for j in i..n {
            for k in j..n {
                let triple = [i, j, k];
                let energy = harmonic_energy(&triple, omega);
                if energy >= maximum {
                    continue;
                }
                let first = single.partition_point(|&(_, e)| e <= energy - threshold);
                for &(mode, value) in &single[first..] {
                    if value >= energy + threshold {
                        break;
                    }
                    add_transfer(&mut transfers, &[mode], &triple);
                }
            }
        }
    }
    transfers.into_iter().collect()
}

pub(super) fn extra_quartic_indices(transfers: &[Transfer], n: usize) -> Vec<[usize; 4]> {
    let mut result = BTreeSet::new();
    for transfer in transfers {
        match (transfer.from.as_slice(), transfer.to.as_slice()) {
            (&[from], &[to]) => {
                for spectator in 0..n {
                    let mut quartet = [from, to, spectator, spectator];
                    quartet.sort_unstable();
                    result.insert(quartet);
                }
            }
            (from, to) => {
                let mut quartet = [0; 4];
                for (slot, &mode) in quartet.iter_mut().zip(from.iter().chain(to)) {
                    *slot = mode;
                }
                quartet.sort_unstable();
                if quartet[0] != quartet[1] || quartet[2] != quartet[3] {
                    result.insert(quartet);
                }
            }
        }
    }
    result.into_iter().collect()
}
