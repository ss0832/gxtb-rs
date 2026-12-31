// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! The fifth density derivative of the molecular SCF energy, as the
//! quadrilinear Fock contraction `∂⁴F/∂P⁴[X, Y, Z, W]`.
//!
//! The polynomial charge terms end at `q⁴` and the exchange energy at `P³`.
//! Only the first-order onsite charge switch and the charge-dependent D4
//! weights reach this order. Both are the next member of the families in
//! [`super::fourth_kernel`]:
//!
//! ```text
//!   switch  d⁴v_t = μ_t S⁗ Π_i Σ_i + [ S⁗ Σ_i Σμ_i Π_{j≠i} Σ_j + mq S⁗′ Π_i Σ_i ]
//!   D4      d⁴v_A = Σ_j Σ_refs disp c6 Σ_{K ⊆ {x,y,z,w}}
//!                   W_A^(1+|K|) Π_{i∈K} i_A · W_j^(4−|K|) Π_{i∉K} i_j
//! ```

use crate::calculator::ElectronicState;
use crate::error::{GxtbError, Result};
use crate::formula::d4srev::{d4_screened_damping, d4srev_pairwise_reference_weight_values};
use crate::formula::{D4ElementReferenceTable, first_order_switch};
use crate::integrals::{GeneratedSccPotential, GeneratedScfOptions};
use crate::jet::Jet1x4;
use crate::matrix::Matrix;
use crate::scf::{
    add_shell_population_potential_to_ao, add_shell_potential_to_ao, mulliken_atomic_charges,
    mulliken_shell_charges,
};

/// `f, f′, …, f⁗′` from the value and a fourth-order Jet of the closed-form
/// first derivative.
fn orders(value: f64, first_derivative: Jet1x4) -> [f64; 6] {
    let c = first_derivative.taylor_coefficients();
    [value, c[0], c[1], 2.0 * c[2], 6.0 * c[3], 24.0 * c[4]]
}

/// The onsite switch `1 + ½ k_dis (erf(k_x(q−k_s)) + erf(k_x(q+k_s)))`, whose
/// first derivative is a pair of Gaussians.
fn switch_orders(q: f64, kdis: f64, kx: f64, ks: f64) -> [f64; 6] {
    let q_jet = Jet1x4::variable(q, 0);
    let gaussian = |shift: f64| {
        let u = (q_jet - shift) * kx;
        (-(u * u)).exp()
    };
    let slope = (gaussian(ks) + gaussian(-ks)) * (kdis * kx / std::f64::consts::PI.sqrt());
    orders(first_order_switch(q, kdis, kx, ks), slope)
}

/// The D4 pair weights at fixed coordination number, `G ζ(q)` with
/// `ζ = (a0 + a1 tanh(x0 + kq))/ζ_ref` and `ζ′ = a1 k (1 − tanh²)/ζ_ref`.
fn weight_orders(
    cn: f64,
    q: f64,
    table: &D4ElementReferenceTable,
    partner: u8,
) -> Vec<[f64; 6]> {
    let scaled = d4srev_pairwise_reference_weight_values(cn, q, table, partner, true);
    let bare = d4srev_pairwise_reference_weight_values(cn, q, table, partner, false);
    scaled
        .iter()
        .zip(&bare)
        .zip(&table.states)
        .map(|((&value, &gaussian), reference)| {
            let w = &reference.weight;
            let t = (Jet1x4::variable(q, 0) * w.k + w.x0).tanh();
            let denominator = w.a0 + w.a1 * (w.x0 + w.k * reference.charge).tanh();
            orders(value, (1.0 - t * t) * (gaussian * w.a1 * w.k / denominator))
        })
        .collect()
}

/// `∂⁴F/∂P⁴[X, Y, Z, W]` for four symmetric total-density directions.
///
/// # Errors
/// A shape mismatch or missing reference data.
pub(crate) fn quadrilinear(
    state: &ElectronicState,
    potential: &GeneratedSccPotential,
    options: &GeneratedScfOptions,
    directions: [&Matrix; 4],
) -> Result<Matrix> {
    let overlap = &potential.overlap;
    let ao_shell = &potential.ao_shell;
    let nao = overlap.nrows();
    let zero = vec![0.0; potential.reference_shell_populations.len()];
    let shells = directions
        .iter()
        .map(|direction| {
            if direction.nrows() != nao || direction.ncols() != nao {
                return Err(GxtbError::DimensionMismatch {
                    context: "quadrilinear density kernel".into(),
                    expected: format!("{nao}x{nao}"),
                    actual: format!("{}x{}", direction.nrows(), direction.ncols()),
                });
            }
            mulliken_shell_charges(&zero, direction, overlap, ao_shell)
        })
        .collect::<Result<Vec<_>>>()?;
    let mut fock = Matrix::zeros(nao, nao);
    let mut add = |vector: Option<Vec<f64>>, population_sign: bool| -> Result<()> {
        let Some(vector) = vector else {
            return Ok(());
        };
        if population_sign {
            add_shell_population_potential_to_ao(&mut fock, overlap, ao_shell, &vector)
        } else {
            add_shell_potential_to_ao(&mut fock, overlap, ao_shell, &vector)
        }
    };
    add(
        onsite_switch(state, options, &shells),
        options.use_population_sign_for_first_order_onsite_potential_ao_mapping,
    )?;
    if options.include_d4 {
        add(
            dispersion(state, potential, &shells)?,
            potential.use_population_sign_for_charge_potential_ao_mapping,
        )?;
    }
    fock.symmetrize();
    Ok(fock)
}

fn onsite_switch(
    state: &ElectronicState,
    options: &GeneratedScfOptions,
    shells: &[Vec<f64>],
) -> Option<Vec<f64>> {
    if !options.include_first_order_onsite_charge {
        return None;
    }
    let mu = state.charge_first_order_mu.as_ref()?;
    let (kdis, kx, ks) = (
        state.charge_first_order_kdis?,
        state.charge_first_order_kx?,
        state.charge_first_order_ks?,
    );
    let shell_atoms = state.charge_shell_atoms.as_ref()?;
    let charges = state.atomic_charges.as_ref()?;
    let shell_charges = state.charge_shell_charges.as_ref()?;
    let nat = charges.len();
    let mut sums = vec![[0.0; 4]; nat];
    let mut weighted = vec![[0.0; 4]; nat];
    let mut reference = vec![0.0; nat];
    for (shell, &atom) in shell_atoms.iter().enumerate() {
        reference[atom] += mu[shell] * shell_charges[shell];
        for (slot, direction) in shells.iter().enumerate() {
            sums[atom][slot] += direction[shell];
            weighted[atom][slot] += mu[shell] * direction[shell];
        }
    }
    let switches: Vec<_> = charges
        .iter()
        .map(|&q| switch_orders(q, kdis, kx, ks))
        .collect();
    Some(
        shell_atoms
            .iter()
            .enumerate()
            .map(|(shell, &atom)| {
                let switch = &switches[atom];
                let product: f64 = sums[atom].iter().product();
                let mut value = mu[shell] * switch[4] * product;
                if options.include_first_order_onsite_switch_derivative {
                    for slot in 0..4 {
                        let others: f64 =
                            (0..4).filter(|&i| i != slot).map(|i| sums[atom][i]).product();
                        value += switch[4] * weighted[atom][slot] * others;
                    }
                    value += reference[atom] * switch[5] * product;
                }
                value
            })
            .collect(),
    )
}

fn dispersion(
    state: &ElectronicState,
    potential: &GeneratedSccPotential,
    shells: &[Vec<f64>],
) -> Result<Option<Vec<f64>>> {
    let Some(bundle) = potential.d4srev() else {
        return Ok(None);
    };
    let (Some(frequencies), Some(reference_tables), Some(charges)) = (
        bundle.frequencies.as_ref(),
        bundle.reference_tables.as_ref(),
        state.atomic_charges.as_ref(),
    ) else {
        return Ok(None);
    };
    let molecule = &potential.molecule;
    let nat = molecule.len();
    let atoms = shells
        .iter()
        .map(|direction| mulliken_atomic_charges(direction, &potential.shell_atoms, nat))
        .collect::<Result<Vec<_>>>()?;
    let coordination = crate::coordination::d4_erf_coordination_numbers(
        &potential.parameters,
        molecule,
        7.5,
        40.0,
    )?;
    let positions: Vec<[f64; 3]> = molecule.atoms().iter().map(|atom| atom.position).collect();
    let numbers = molecule.atomic_numbers();
    let tables: Vec<&D4ElementReferenceTable> = numbers
        .iter()
        .map(|&number| {
            reference_tables
                .iter()
                .find(|table| table.atomic_number == number)
                .ok_or_else(|| {
                    GxtbError::MissingParameter(format!("D4 reference table for Z={number}"))
                })
        })
        .collect::<Result<_>>()?;
    let weights = |atom: usize, partner: usize| -> Vec<[f64; 6]> {
        weight_orders(coordination.values[atom], charges[atom], tables[atom], numbers[partner])
    };
    let radius = |atom: usize| tables[atom].states.first().map_or(0.0, |entry| entry.r4r2);
    // The pair screen and the image list of the lower charge derivatives.
    const WEIGHT_CUTOFF: f64 = 1.0e-7;
    let (images, cutoff) = super::third_derivative::d4_charge_channel_images(molecule)?;
    let mut out = vec![0.0; nat];
    for i in 0..nat {
        for j in 0..nat {
            let distances = super::third_derivative::d4_pair_image_distances(
                &positions, i, j, &images, cutoff,
            );
            if distances.is_empty() {
                continue;
            }
            let damping_radius = (3.0 * radius(i) * radius(j)).sqrt();
            let scale: f64 = distances
                .iter()
                .map(|&r| {
                    let damping = d4_screened_damping(r, damping_radius, bundle.parameters);
                    -(bundle.parameters.base.s6 * damping.inv_reff6
                        + bundle.parameters.base.s8 * damping.inv_reff8)
                })
                .sum();
            // The subset sum over the charge directions, by subset size.
            let mut subsets = [0.0; 5];
            for mask in 0_usize..16 {
                subsets[mask.count_ones() as usize] += (0..4)
                    .map(|slot| atoms[slot][if mask & (1 << slot) != 0 { i } else { j }])
                    .product::<f64>();
            }
            let weights_i = weights(i, j);
            let weights_j = weights(j, i);
            for (state_i, wi) in tables[i].states.iter().zip(&weights_i) {
                for (state_j, wj) in tables[j].states.iter().zip(&weights_j) {
                    if wi[0].abs() * wj[0].abs() < WEIGHT_CUTOFF {
                        continue;
                    }
                    let c6 = crate::formula::d4_dynamic_polarizability_integral(
                        frequencies,
                        &state_i.polarizability,
                        &state_j.polarizability,
                    )?;
                    for (size, subset) in subsets.iter().enumerate() {
                        out[i] += scale * c6 * wi[1 + size] * wj[4 - size] * subset;
                    }
                }
            }
        }
    }
    Ok(Some(
        potential.shell_atoms.iter().map(|&atom| out[atom]).collect(),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::molecule::{Atom, Molecule};
    use crate::response::fourth_kernel::restricted_h_trilinear;
    use crate::{GxtbCalculator, ParameterStore};

    /// The kernel is the density derivative of the trilinear one: central
    /// differences of `h[X, Y, Z]` along `W` on shifted electronic states.
    #[test]
    fn the_quadrilinear_kernel_differentiates_the_trilinear_one() {
        let calculator =
            GxtbCalculator::new(ParameterStore::from_path("data/parameters").unwrap());
        let atoms = [
            (8, [0.03, 0.07, -0.143]),
            (1, [0.08, 1.489, 1.136]),
            (1, [-0.04, -1.43, 1.10]),
        ]
        .map(|(atomic_number, position)| Atom { atomic_number, position });
        let molecule = Molecule::new(atoms.to_vec(), 0).unwrap();
        let options = GeneratedScfOptions::default();
        let state = calculator.generate_scf_state(&molecule, options.clone()).unwrap();
        let potential = &state.scc_potential;
        let nao = state.overlap.nrows();
        let direction = |seed: usize| {
            let mut m = Matrix::zeros(nao, nao);
            for i in 0..nao {
                for j in 0..=i {
                    let value = ((seed * 31 + i * 7 + j * 13) as f64).sin() * 0.3;
                    m[(i, j)] = value;
                    m[(j, i)] = value;
                }
            }
            m
        };
        let [x, y, z, w] = [1, 2, 3, 4].map(direction);
        let shell = mulliken_shell_charges(
            &vec![0.0; potential.reference_shell_populations.len()],
            &w,
            &potential.overlap,
            &potential.ao_shell,
        )
        .unwrap();
        let atom = mulliken_atomic_charges(&shell, &potential.shell_atoms, 3).unwrap();
        let shifted = |step: f64| {
            let mut moved = state.electronic_state.clone();
            for (q, d) in moved.atomic_charges.as_mut().unwrap().iter_mut().zip(&atom) {
                *q += step * d;
            }
            for (q, d) in moved.charge_shell_charges.as_mut().unwrap().iter_mut().zip(&shell) {
                *q += step * d;
            }
            restricted_h_trilinear(&moved, potential, &options, &x, &y, &z).unwrap()
        };
        let difference = |step: f64| {
            let mut value = shifted(step);
            value.add_scaled_assign(&shifted(-step), -1.0).unwrap();
            value.scaled(0.5 / step)
        };
        let mut reference = difference(5.0e-4).scaled(4.0 / 3.0);
        reference
            .add_scaled_assign(&difference(1.0e-3), -1.0 / 3.0)
            .unwrap();
        let value =
            quadrilinear(&state.electronic_state, potential, &options, [&x, &y, &z, &w]).unwrap();
        let mut error = value.clone();
        error.add_scaled_assign(&reference, -1.0).unwrap();
        println!("quadrilinear kernel: {:.3e} on {:.3e}", error.max_abs(), value.max_abs());
        assert!(value.max_abs() > 1.0e-6);
        assert!(error.max_abs() <= 1.0e-6 * value.max_abs());
        let swapped =
            quadrilinear(&state.electronic_state, potential, &options, [&w, &z, &x, &y]).unwrap();
        error = value.clone();
        error.add_scaled_assign(&swapped, -1.0).unwrap();
        assert!(error.max_abs() <= 1.0e-13 * value.max_abs());
    }
}
