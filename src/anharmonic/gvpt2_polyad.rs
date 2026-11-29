// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Second-order Van Vleck Hamiltonian in harmonic occupation states.
//!
//! For two states `a,b` in a selected block, the potential matrix is
//! `V3_ab + V4_ab + Σ_m V3_am V3_mb [(E_a-E_m)^−1+(E_b-E_m)^−1]/2`,
//! where the intermediate states lie outside the block. This expression
//! includes the first-order quartic and virtual cubic parts of the
//! Darling–Dennison interaction. The equilibrium J=0 angular-momentum
//! square is an additional operator of the same order. The Watson constant
//! cancels in energies relative to the ground state.
//! See [Rosnik and Polik](https://doi.org/10.1080/00268976.2013.808386)
//! and [Watson](https://doi.org/10.1080/00268976800101381).

use std::collections::{BTreeMap, BTreeSet};

use crate::error::{GxtbError, Result};
use crate::matrix::Matrix;
use crate::scf::generalized_symmetric_eigen;

use super::coriolis::CoriolisCorrection;
use super::polyad::FermiPolyad;
use super::resonance_transfer::Transfer;

type Wavefunction = BTreeMap<Vec<usize>, f64>;

#[derive(Clone, Copy)]
struct Operator {
    mode: usize,
    momentum: bool,
}

fn add_action(state: &[usize], operators: &[Operator], coefficient: f64, out: &mut Wavefunction) {
    if coefficient == 0.0 {
        return;
    }
    let mut current = vec![(state.to_vec(), coefficient)];
    for op in operators {
        let mut next = Vec::with_capacity(2 * current.len());
        for (mut ket, scale) in current {
            let occupation = ket[op.mode];
            ket[op.mode] += 1;
            next.push((ket.clone(), scale * ((occupation + 1) as f64 / 2.0).sqrt()));
            if occupation > 0 {
                ket[op.mode] -= 2;
                let sign = if op.momentum { -1.0 } else { 1.0 };
                next.push((ket, sign * scale * (occupation as f64 / 2.0).sqrt()));
            }
        }
        current = next;
    }
    for (ket, value) in current {
        *out.entry(ket).or_default() += value;
    }
}

fn excitation_energy(state: &[usize], omega: &[f64]) -> f64 {
    state
        .iter()
        .zip(omega)
        .map(|(&n, frequency)| n as f64 * frequency)
        .sum()
}

fn multiplicity_factor<const R: usize>(modes: [usize; R]) -> f64 {
    // The derivative is divided by the factorial of each repeated index.
    let mut factor = 1.0;
    let mut count = 1;
    for i in 1..R {
        if modes[i] == modes[i - 1] {
            count += 1;
            factor *= count as f64;
        } else {
            count = 1;
        }
    }
    factor
}

fn potential_action<const R: usize>(
    state: &[usize],
    derivatives: &[([usize; R], f64)],
) -> Wavefunction {
    let mut out = Wavefunction::new();
    for &(modes, derivative) in derivatives {
        let operators = modes.map(|mode| Operator {
            mode,
            momentum: false,
        });
        add_action(
            state,
            &operators,
            derivative / multiplicity_factor(modes),
            &mut out,
        );
    }
    out
}

fn angular_action(
    state: &[usize],
    omega: &[f64],
    correction: &CoriolisCorrection,
) -> [Wavefunction; 3] {
    let mut out: [_; 3] = std::array::from_fn(|_| Wavefunction::new());
    for &([i, j], generator) in &correction.angular_momenta {
        let ratio = (omega[j] / omega[i]).sqrt();
        let q_i_p_j = [
            Operator {
                mode: i,
                momentum: false,
            },
            Operator {
                mode: j,
                momentum: true,
            },
        ];
        let q_j_p_i = [
            Operator {
                mode: j,
                momentum: false,
            },
            Operator {
                mode: i,
                momentum: true,
            },
        ];
        for (axis, &value) in generator.iter().enumerate() {
            add_action(state, &q_i_p_j, value * ratio, &mut out[axis]);
            add_action(state, &q_j_p_i, -value / ratio, &mut out[axis]);
        }
    }
    out
}

fn overlap(a: &Wavefunction, b: &Wavefunction) -> f64 {
    a.iter()
        .filter_map(|(ket, value)| b.get(ket).map(|other| value * other))
        .sum()
}

struct StateOperators {
    cubic: Wavefunction,
    quartic: Wavefunction,
    angular: Option<[Wavefunction; 3]>,
}

pub(super) struct PolyadHamiltonian<'a> {
    pub omega: &'a [f64],
    pub cubic: Vec<([usize; 3], f64)>,
    pub quartic: Vec<([usize; 4], f64)>,
    pub coriolis: Option<&'a CoriolisCorrection>,
    /// The perturbative ground-state correction excluding the Watson constant.
    pub ground_shift_cm: f64,
}

impl PolyadHamiltonian<'_> {
    fn state_operators(&self, state: &[usize]) -> StateOperators {
        StateOperators {
            cubic: potential_action(state, &self.cubic),
            quartic: potential_action(state, &self.quartic),
            angular: self.coriolis.map(|c| angular_action(state, self.omega, c)),
        }
    }

    fn element(
        &self,
        b: &[usize],
        operators_a: &StateOperators,
        operators_b: &StateOperators,
        energy: [f64; 2],
        block: &BTreeSet<Vec<usize>>,
    ) -> Result<f64> {
        let mut value = operators_a.cubic.get(b).copied().unwrap_or(0.0)
            + operators_a.quartic.get(b).copied().unwrap_or(0.0);
        for (middle, left) in &operators_a.cubic {
            let Some(right) = operators_b.cubic.get(middle) else {
                continue;
            };
            let product = left * right;
            if product == 0.0 || block.contains(middle) {
                continue;
            }
            let middle_energy = excitation_energy(middle, self.omega);
            let [a, b] = energy.map(|e| e - middle_energy);
            let roundoff = 64.0 * f64::EPSILON * middle_energy.abs().max(1.0);
            if a.abs() <= roundoff || b.abs() <= roundoff {
                // A zero denominator involving an outside state means the
                // block is incomplete. In particular, arbitrary floors in
                // soft-mode spectra do not define a different Hamiltonian.
                return Err(GxtbError::InvalidInput(format!(
                    "a cubic-connected state {middle:?} is degenerate with the resonance block; its Van Vleck denominator is unresolved"
                )));
            }
            value += 0.5 * product * (a.recip() + b.recip());
        }
        if let (Some(c), Some(a), Some(b)) =
            (self.coriolis, &operators_a.angular, &operators_b.angular)
        {
            // The stored angular vectors have had a common factor i
            // removed. The adjoint on the left cancels it in L_a L_b.
            for i in 0..3 {
                for j in 0..3 {
                    value += c.rotational_cm[i][j] * overlap(&a[i], &b[j]);
                }
            }
        }
        Ok(value)
    }

    pub fn solve(
        &self,
        transfers: &[Transfer],
        fundamentals: &mut [f64],
    ) -> Result<Vec<FermiPolyad>> {
        let mut polyads = Vec::new();
        let mut visited = BTreeSet::new();
        let modes = self.omega.len();
        // Start from every reported band. Single-quantum exchange also
        // couples combination bands that share a spectator occupation.
        let seeds = (0..modes)
            .map(|i| (i, None))
            .chain((0..modes).flat_map(|i| (i..modes).map(move |j| (i, Some(j)))));
        for (first, second) in seeds {
            let mut seed = vec![0; modes];
            seed[first] = 1;
            if let Some(second) = second {
                seed[second] += 1;
            }
            if !visited.insert(seed.clone()) {
                continue;
            }
            let mut states = vec![seed];
            let mut position = 0;
            while position < states.len() {
                for rule in transfers {
                    for forwards in [true, false] {
                        if let Some(state) = rule.neighbor(&states[position], forwards)
                            && visited.insert(state.clone())
                        {
                            if states.len() == 4096 {
                                return Err(GxtbError::InvalidInput(
                                    "the connected vibrational resonance block exceeds 4096 states"
                                        .into(),
                                ));
                            }
                            states.push(state);
                        }
                    }
                }
                position += 1;
            }
            if states.len() == 1 {
                continue;
            }

            let block: BTreeSet<_> = states.iter().cloned().collect();
            let operators: Vec<_> = states.iter().map(|s| self.state_operators(s)).collect();
            let energies: Vec<_> = states
                .iter()
                .map(|s| excitation_energy(s, self.omega))
                .collect();
            let mut diagonal = Vec::with_capacity(states.len());
            for (i, ops) in operators.iter().enumerate() {
                diagonal.push(
                    energies[i] + self.element(&states[i], ops, ops, [energies[i]; 2], &block)?
                        - self.ground_shift_cm,
                );
            }
            let mut order: Vec<_> = (0..states.len()).collect();
            order.sort_by(|&i, &j| {
                diagonal[i]
                    .total_cmp(&diagonal[j])
                    .then(states[i].cmp(&states[j]))
            });
            let mut h = Matrix::zeros(states.len(), states.len());
            for (i, &a) in order.iter().enumerate() {
                h[(i, i)] = diagonal[a];
                for (j, &b) in order.iter().enumerate().skip(i + 1) {
                    let element = self.element(
                        &states[b],
                        &operators[a],
                        &operators[b],
                        [energies[a], energies[b]],
                        &block,
                    )?;
                    h[(i, j)] = element;
                    h[(j, i)] = element;
                }
            }
            let result = generalized_symmetric_eigen(&h, &Matrix::identity(states.len()))?;
            let mut amplitudes = Vec::with_capacity(states.len());
            let mut occupations = Vec::with_capacity(states.len());
            for (row, &index) in order.iter().enumerate() {
                let state = &states[index];
                if state.iter().sum::<usize>() == 1
                    && let Some(mode) = state.iter().position(|&n| n == 1)
                {
                    fundamentals[mode] = result.values[row];
                }
                occupations.push(state.clone());
                amplitudes.push(
                    (0..states.len())
                        .map(|col| result.vectors[(row, col)])
                        .collect(),
                );
            }
            polyads.push(FermiPolyad {
                occupations,
                energies_cm: result.values,
                amplitudes,
            });
        }
        Ok(polyads)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::anharmonic::resonance_transfer::{extra_quartic_indices, quartic_transfers};

    fn matrix_element(polyad: &FermiPolyad, i: usize, j: usize) -> f64 {
        polyad
            .energies_cm
            .iter()
            .zip(polyad.amplitudes[i].iter().zip(&polyad.amplitudes[j]))
            .map(|(energy, (u, v))| energy * u * v)
            .sum()
    }

    fn state_row(polyad: &FermiPolyad, state: &[usize]) -> usize {
        polyad.occupations.iter().position(|s| s == state).unwrap()
    }

    #[test]
    fn quartic_transfers_match_independent_harmonic_matrix_elements() {
        // Q0² Q1² with coefficient 4. The |20>–|02> element is 2.
        let h = PolyadHamiltonian {
            omega: &[1000.0, 1000.0],
            cubic: Vec::new(),
            quartic: vec![([0, 0, 1, 1], 16.0)],
            coriolis: None,
            ground_shift_cm: 1.0,
        };
        let transfer = Transfer {
            from: vec![0, 0],
            to: vec![1, 1],
        };
        let polyads = h.solve(&[transfer], &mut [0.0; 2]).unwrap();
        let polyad = &polyads[0];
        let a = state_row(polyad, &[2, 0]);
        let b = state_row(polyad, &[0, 2]);
        assert!((matrix_element(polyad, a, b) - 2.0).abs() < 1.0e-11);
        assert!((polyad.energies_cm[0] - 2002.0).abs() < 1.0e-11);
        assert!((polyad.energies_cm[1] - 2006.0).abs() < 1.0e-11);

        // Q0 Q1³ with coefficient 4 couples |10> and |03> by sqrt(6).
        let h = PolyadHamiltonian {
            omega: &[3001.0, 1000.0],
            quartic: vec![([0, 1, 1, 1], 24.0)],
            ground_shift_cm: 0.0,
            ..h
        };
        let transfers = quartic_transfers(h.omega);
        assert!(extra_quartic_indices(&transfers, 2).contains(&[0, 1, 1, 1]));
        let polyads = h.solve(&transfers, &mut [3001.0, 1000.0]).unwrap();
        let polyad = &polyads[0];
        let a = state_row(polyad, &[1, 0]);
        let b = state_row(polyad, &[0, 3]);
        assert!((matrix_element(polyad, a, b) - 6.0_f64.sqrt()).abs() < 1.0e-11);
        assert!((polyad.energies_cm[0] - 2998.0).abs() < 1.0e-11);
        assert!((polyad.energies_cm[1] - 3003.0).abs() < 1.0e-11);

        // The extra Q2² spectator contributes its ground expectation of 1/2.
        let h = PolyadHamiltonian {
            omega: &[1000.0, 1002.0, 1700.0],
            quartic: vec![([0, 0, 0, 1], 12.0), ([0, 1, 2, 2], 8.0)],
            ..h
        };
        let transfer = Transfer {
            from: vec![0],
            to: vec![1],
        };
        let polyads = h.solve(&[transfer], &mut [0.0; 3]).unwrap();
        let polyad = &polyads[0];
        let a = state_row(polyad, &[1, 0, 0]);
        let b = state_row(polyad, &[0, 1, 0]);
        assert!((matrix_element(polyad, a, b) - 2.5).abs() < 1.0e-11);
        let spectator = polyads
            .iter()
            .find(|block| block.occupations.iter().any(|s| s == &[1, 0, 1]))
            .unwrap();
        let a = state_row(spectator, &[1, 0, 1]);
        let b = state_row(spectator, &[0, 1, 1]);
        assert!((matrix_element(spectator, a, b) - 4.5).abs() < 1.0e-11);
    }

    #[test]
    fn virtual_cubic_and_coriolis_operators_couple_the_correct_states() {
        let [wa, wb] = [1000.0, 1002.0];
        let [a, b] = [20.0, 15.0];
        let h = PolyadHamiltonian {
            omega: &[wa, wb],
            cubic: vec![([0, 0, 0], 6.0 * a), ([0, 0, 1], 2.0 * b)],
            quartic: Vec::new(),
            coriolis: None,
            ground_shift_cm: 0.0,
        };
        let transfer = Transfer {
            from: vec![0],
            to: vec![1],
        };
        let polyads = h.solve(&[transfer], &mut [0.0; 2]).unwrap();
        let polyad = &polyads[0];
        let i = state_row(polyad, &[1, 0]);
        let j = state_row(polyad, &[0, 1]);
        // Independently enumerate the four common intermediate states.
        let expected = 0.5
            * a
            * b
            * [
                (0.0, 3.0 / 8.0),
                (2.0 * wa, 1.5),
                (wa + wb, 9.0 / 8.0),
                (3.0 * wa + wb, 0.75),
            ]
            .into_iter()
            .map(|(em, product)| product * ((wa - em).recip() + (wb - em).recip()))
            .sum::<f64>();
        assert!(expected.abs() > 0.1);
        assert!((matrix_element(polyad, i, j) - expected).abs() < 1.0e-11);

        // For equal frequencies Lz² maps |20> to 2|20>-2|02>.
        let cor = CoriolisCorrection {
            x_matrix: vec![vec![0.0; 2]; 2],
            zero_point_cm: 0.0,
            watson_zero_point_cm: None,
            rotational_cm: [[0.0; 3], [0.0; 3], [0.0, 0.0, 1.5]],
            angular_momenta: vec![([0, 1], [0.0, 0.0, 1.0])],
        };
        let h = PolyadHamiltonian {
            omega: &[wa, wa],
            cubic: Vec::new(),
            coriolis: Some(&cor),
            ..h
        };
        let transfer = Transfer {
            from: vec![0, 0],
            to: vec![1, 1],
        };
        let polyads = h.solve(&[transfer], &mut [0.0; 2]).unwrap();
        let polyad = &polyads[0];
        let i = state_row(polyad, &[2, 0]);
        let j = state_row(polyad, &[0, 2]);
        assert!((matrix_element(polyad, i, j) + 3.0).abs() < 1.0e-11);
        assert!((polyad.energies_cm[0] - 2000.0).abs() < 1.0e-11);
        assert!((polyad.energies_cm[1] - 2006.0).abs() < 1.0e-11);
    }
}
