// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! The periodic two-body D4 energy, split into its geometry and its charges.
//!
//! The energy is `½ Σ_ij C6_ij(q, CN) Σ_T f_ij(|R_i − R_j + T|)`. The image sum
//! of the damped powers `f` depends on the geometry and the elements alone, so
//! an SCF forms it once ([`D4PairImageSums`]) and reduces the `C6` of its
//! current charges in every iteration.

use super::*;
use rayon::prelude::*;

/// Products of reference weights below this are left out.
const WEIGHT_CUTOFF: f64 = 1.0e-7;

/// The image sums of one pair: `Σ f`, `Σ f′ u/|u|` and `Σ f′ u u/|u|` with
/// `u = R_i − R_j + T`.
#[derive(Clone, Copy, Debug, PartialEq)]
struct PairSums {
    value: f64,
    slope: [f64; 3],
    /// Packed `xx, yy, zz, xy, xz, yz`.
    virial: [f64; 6],
}

/// See the module text. The pairs `i ≤ j` are stored row by row.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct D4PairImageSums {
    positions: Vec<[f64; 3]>,
    /// The `√r⁴/√r²` radius of each atom.
    radii: Vec<f64>,
    params: D4SRevParameters,
    pairs: Vec<PairSums>,
}

/// The reference table of every atom.
pub(crate) fn atom_tables<'a>(
    atomic_numbers: &[u8],
    reference_tables: &'a [D4ElementReferenceTable],
) -> Result<Vec<&'a D4ElementReferenceTable>> {
    atomic_numbers
        .iter()
        .map(|&atomic_number| {
            reference_tables
                .iter()
                .find(|table| table.atomic_number == atomic_number)
                .ok_or_else(|| {
                    GxtbError::MissingParameter(format!("D4 reference table for Z={atomic_number}"))
                })
        })
        .collect()
}

fn atom_radii(tables: &[&D4ElementReferenceTable]) -> Vec<f64> {
    tables
        .iter()
        .map(|table| table.states.first().map_or(0.0, |state| state.r4r2))
        .collect()
}

impl PairSums {
    fn new(
        separation: [f64; 3],
        same_site: bool,
        rdamp: f64,
        params: D4SRevParameters,
        images: &[crate::periodic::LatticeImage],
        cutoff: f64,
    ) -> Self {
        let mut out = Self {
            value: 0.0,
            slope: [0.0; 3],
            virial: [0.0; 6],
        };
        let (s6, s8) = (params.base.s6, params.base.s8);
        for image in images {
            if same_site && image.is_home() {
                continue;
            }
            let u: [f64; 3] = std::array::from_fn(|c| separation[c] + image.translation[c]);
            let r = norm(u);
            if r <= 1.0e-14 || r > cutoff {
                continue;
            }
            let damp = d4_screened_damping(r, rdamp, params);
            out.value -= s6 * damp.inv_reff6 + s8 * damp.inv_reff8;
            let slope = (6.0 * s6 * damp.inv_reff6 + 8.0 * s8 * damp.inv_reff8)
                * damp.inv_reff
                * damp.dreff_dr
                / r;
            for axis in 0..3 {
                out.slope[axis] += slope * u[axis];
                out.virial[axis] += slope * u[axis] * u[axis];
            }
            out.virial[3] += slope * u[0] * u[1];
            out.virial[4] += slope * u[0] * u[2];
            out.virial[5] += slope * u[1] * u[2];
        }
        out
    }
}

/// `C6_ij` of one ordered pair and its derivatives by the charge and the
/// coordination number of `i`.
#[derive(Clone, Copy, Debug)]
struct PairCoefficient {
    c6: f64,
    d_q: f64,
    d_cn: f64,
}

/// The `C6` reduction over the reference states at given charges.
struct Coefficients {
    /// The element of each atom, counted over the distinct elements.
    element: Vec<usize>,
    elements: usize,
    /// `[atom · elements + partner element]`.
    weights: Vec<Vec<D4ReferenceWeight>>,
    /// `[element · elements + element][state · states + state]`.
    reference: Vec<Vec<f64>>,
}

impl Coefficients {
    fn new(
        tables: &[&D4ElementReferenceTable],
        charges: &[f64],
        coordination_numbers: &[f64],
        frequencies: &[f64],
    ) -> Result<Self> {
        let nat = tables.len();
        if charges.len() != nat || coordination_numbers.len() != nat {
            return Err(GxtbError::DimensionMismatch {
                context: "periodic D4S pairwise atom arrays".to_string(),
                expected: format!("{nat} atom values"),
                actual: format!(
                    "{} charges, {} CN values",
                    charges.len(),
                    coordination_numbers.len()
                ),
            });
        }
        let mut distinct: Vec<&D4ElementReferenceTable> = Vec::new();
        let element = tables
            .iter()
            .map(|table| {
                distinct
                    .iter()
                    .position(|known| known.atomic_number == table.atomic_number)
                    .unwrap_or_else(|| {
                        distinct.push(table);
                        distinct.len() - 1
                    })
            })
            .collect();
        let mut reference = Vec::with_capacity(distinct.len() * distinct.len());
        for a in &distinct {
            for b in &distinct {
                let mut block = Vec::with_capacity(a.states.len() * b.states.len());
                for state_a in &a.states {
                    for state_b in &b.states {
                        block.push(d4_dynamic_polarizability_integral(
                            frequencies,
                            &state_a.polarizability,
                            &state_b.polarizability,
                        )?);
                    }
                }
                reference.push(block);
            }
        }
        let mut weights = Vec::with_capacity(nat * distinct.len());
        for (atom, table) in tables.iter().enumerate() {
            for partner in &distinct {
                weights.push(d4srev_pairwise_reference_weights(
                    coordination_numbers[atom],
                    charges[atom],
                    table,
                    partner.atomic_number,
                ));
            }
        }
        Ok(Self {
            element,
            elements: distinct.len(),
            weights,
            reference,
        })
    }

    fn pair(&self, i: usize, j: usize) -> PairCoefficient {
        let (a, b) = (self.element[i], self.element[j]);
        let left = &self.weights[i * self.elements + b];
        let right = &self.weights[j * self.elements + a];
        let reference = &self.reference[a * self.elements + b];
        let mut out = PairCoefficient {
            c6: 0.0,
            d_q: 0.0,
            d_cn: 0.0,
        };
        for (wi, row) in left.iter().zip(reference.chunks_exact(right.len().max(1))) {
            for (wj, &c6) in right.iter().zip(row) {
                if wi.weight.abs() * wj.weight.abs() < WEIGHT_CUTOFF {
                    continue;
                }
                out.c6 += c6 * wi.weight * wj.weight;
                out.d_q += c6 * wi.d_q * wj.weight;
                out.d_cn += c6 * wi.d_cn * wj.weight;
            }
        }
        out
    }
}

impl D4PairImageSums {
    pub(crate) fn new(
        positions: &[[f64; 3]],
        tables: &[&D4ElementReferenceTable],
        params: D4SRevParameters,
        images: &[crate::periodic::LatticeImage],
        cutoff: f64,
    ) -> Result<Self> {
        validate_d4srev_parameters(params)?;
        if !(cutoff.is_finite() && cutoff > 0.0) {
            return Err(GxtbError::InvalidInput(format!(
                "periodic D4 pairwise cutoff must be positive and finite, got {cutoff}"
            )));
        }
        let nat = positions.len();
        if tables.len() != nat {
            return Err(GxtbError::DimensionMismatch {
                context: "periodic D4S pairwise atom arrays".to_string(),
                expected: format!("{nat} atoms"),
                actual: format!("{} atomic numbers", tables.len()),
            });
        }
        let radii = atom_radii(tables);
        let pairs = (0..nat)
            .flat_map(|i| (i..nat).map(move |j| (i, j)))
            .collect::<Vec<_>>()
            .into_par_iter()
            .map(|(i, j)| {
                PairSums::new(
                    std::array::from_fn(|c| positions[i][c] - positions[j][c]),
                    i == j,
                    (3.0 * radii[i] * radii[j]).sqrt(),
                    params,
                    images,
                    cutoff,
                )
            })
            .collect();
        Ok(Self {
            positions: positions.to_vec(),
            radii,
            params,
            pairs,
        })
    }

    /// Whether these sums belong to this geometry (on the same lattice).
    pub(crate) fn serves(
        &self,
        positions: &[[f64; 3]],
        tables: &[&D4ElementReferenceTable],
        params: D4SRevParameters,
    ) -> bool {
        self.positions == positions && self.params == params && self.radii == atom_radii(tables)
    }

    /// The sums of the ordered pair `(i, j)` and the sign of its slope.
    fn ordered(&self, i: usize, j: usize) -> (&PairSums, f64) {
        let (low, high) = (i.min(j), i.max(j));
        let index = low * (2 * self.positions.len() - low + 1) / 2 + (high - low);
        (&self.pairs[index], if i <= j { 1.0 } else { -1.0 })
    }

    /// Energy, `∂E/∂q`, `∂E/∂CN` and the gradient at fixed charges and
    /// coordination numbers.
    pub(crate) fn energy_potential(
        &self,
        tables: &[&D4ElementReferenceTable],
        charges: &[f64],
        coordination_numbers: &[f64],
        frequencies: &[f64],
    ) -> Result<D4SRevPairwiseScfResult> {
        let coefficients = Coefficients::new(tables, charges, coordination_numbers, frequencies)?;
        let nat = self.positions.len();
        let rows: Vec<_> = (0..nat)
            .into_par_iter()
            .map(|i| {
                let (mut energy, mut d_q, mut d_cn) = (0.0, 0.0, 0.0);
                let mut gradient = [0.0; 3];
                for j in 0..nat {
                    let pair = coefficients.pair(i, j);
                    let (sums, sign) = self.ordered(i, j);
                    energy += 0.5 * sums.value * pair.c6;
                    d_q += sums.value * pair.d_q;
                    d_cn += sums.value * pair.d_cn;
                    // The images of an atom move with it.
                    if i != j {
                        add_scaled(&mut gradient, sums.slope, sign * pair.c6);
                    }
                }
                (energy, d_q, d_cn, gradient)
            })
            .collect();
        let mut out = D4SRevPairwiseScfResult {
            energy: 0.0,
            charge_potential: Vec::with_capacity(nat),
            cn_adjoint: Vec::with_capacity(nat),
            gradient: Vec::with_capacity(nat),
        };
        for (energy, d_q, d_cn, gradient) in rows {
            out.energy += energy;
            out.charge_potential.push(d_q);
            out.cn_adjoint.push(d_cn);
            out.gradient.push(gradient);
        }
        Ok(out)
    }

    /// The strain derivative of the energy at fixed charges, with the
    /// coordination numbers following `cn_strain_derivatives`.
    pub(crate) fn virial(
        &self,
        tables: &[&D4ElementReferenceTable],
        charges: &[f64],
        coordination_numbers: &[f64],
        frequencies: &[f64],
        cn_strain_derivatives: &[[[f64; 3]; 3]],
    ) -> Result<[[f64; 3]; 3]> {
        const PACKED: [[usize; 3]; 3] = [[0, 3, 4], [3, 1, 5], [4, 5, 2]];
        let coefficients = Coefficients::new(tables, charges, coordination_numbers, frequencies)?;
        let nat = self.positions.len();
        let mut virial = [[0.0; 3]; 3];
        for (i, strain) in cn_strain_derivatives.iter().enumerate().take(nat) {
            let mut direct = [0.0; 6];
            let mut d_cn = 0.0;
            for j in 0..nat {
                let pair = coefficients.pair(i, j);
                let (sums, _) = self.ordered(i, j);
                d_cn += sums.value * pair.d_cn;
                for (out, value) in direct.iter_mut().zip(sums.virial) {
                    *out += 0.5 * pair.c6 * value;
                }
            }
            for a in 0..3 {
                for b in 0..3 {
                    virial[a][b] += direct[PACKED[a][b]] + d_cn * strain[a][b];
                }
            }
        }
        Ok(virial)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::periodic::{Lattice, LatticeImage, Periodicity, lattice_translations_within};

    /// The image loop over ordered pairs that the sums replace: the reduction
    /// of the reference states first, then one damping per image.
    #[allow(clippy::too_many_arguments)]
    fn ordered_pairs(
        atomic_numbers: &[u8],
        positions: &[[f64; 3]],
        charges: &[f64],
        coordination_numbers: &[f64],
        frequencies: &[f64],
        reference_tables: &[D4ElementReferenceTable],
        params: D4SRevParameters,
        images: &[crate::periodic::LatticeImage],
        cutoff: f64,
    ) -> Result<D4SRevPairwiseScfResult> {
        validate_d4srev_parameters(params)?;
        if !(cutoff.is_finite() && cutoff > 0.0) {
            return Err(GxtbError::InvalidInput(format!(
                "periodic D4 pairwise cutoff must be positive and finite, got {cutoff}"
            )));
        }
        let nat = atomic_numbers.len();
        if positions.len() != nat || charges.len() != nat || coordination_numbers.len() != nat {
            return Err(GxtbError::DimensionMismatch {
                context: "periodic D4S pairwise SCF atom arrays".to_string(),
                expected: format!("{nat} atom values"),
                actual: format!(
                    "{} positions, {} charges, {} CN values",
                    positions.len(),
                    charges.len(),
                    coordination_numbers.len()
                ),
            });
        }

        let tables: Vec<&D4ElementReferenceTable> = atomic_numbers
            .iter()
            .map(|&atomic_number| {
                reference_tables
                    .iter()
                    .find(|table| table.atomic_number == atomic_number)
                    .ok_or_else(|| {
                        GxtbError::MissingParameter(format!("D4 reference table for Z={atomic_number}"))
                    })
            })
            .collect::<Result<_>>()?;

        const GWCUT: f64 = 1.0e-7;

        let mut energy = 0.0;
        let mut charge_potential = vec![0.0; nat];
        let mut cn_adjoint = vec![0.0; nat];
        let mut gradient = vec![[0.0; 3]; nat];
        // design §12 (neighbour lists): the `(iat, jat, T)` triples come from the cell list in
        // EXACTLY the order the `for iat { for jat { for image { } } }` loop
        // produced them, so every reduction below sums the same products in the
        // same sequence (bit-identical). The saving here is larger than the image
        // walk alone: the `r`-INDEPENDENT reference reduction (`Σ_refs c6·w·w` and
        // its q/CN rows, `n_ref²` dynamic-polarizability integrals per ordered
        // pair) used to run for every one of the `N²` pairs, including the ones no
        // image can bring within the cutoff. Pairs the list does not hand back are
        // now skipped before that reduction — and skipping it is value-neutral,
        // because a pair with no in-range image contributed nothing.
        let neighbors = crate::periodic::PairNeighborList::new(
            positions,
            images,
            cutoff,
            crate::periodic::PairOrder::FullOrdered,
            crate::periodic::SelfPairs::ImagesExceptHome,
        )?;
        neighbors.for_each_pair(|iat, jat, in_range| {
            // r-independent per-pair data (also valid for self-pairs).
            let r4r2_i = tables[iat]
                .states
                .first()
                .map(|state| state.r4r2)
                .unwrap_or(0.0);
            let r4r2_j = tables[jat]
                .states
                .first()
                .map(|state| state.r4r2)
                .unwrap_or(0.0);
            let rdamp = (3.0 * r4r2_i * r4r2_j).sqrt();
            let weights_i = d4srev_pairwise_reference_weights(
                coordination_numbers[iat],
                charges[iat],
                tables[iat],
                atomic_numbers[jat],
            );
            let weights_j = d4srev_pairwise_reference_weights(
                coordination_numbers[jat],
                charges[jat],
                tables[jat],
                atomic_numbers[iat],
            );
            let mut c6_sum = 0.0;
            let mut c6_vq = 0.0;
            let mut c6_vcn = 0.0;
            for (iref, state_i) in tables[iat].states.iter().enumerate() {
                for (jref, state_j) in tables[jat].states.iter().enumerate() {
                    let wi = weights_i[iref];
                    let wj = weights_j[jref];
                    if wi.weight.abs() * wj.weight.abs() < GWCUT {
                        continue;
                    }
                    let ref_c6 = d4_dynamic_polarizability_integral(
                        frequencies,
                        &state_i.polarizability,
                        &state_j.polarizability,
                    )?;
                    c6_sum += ref_c6 * wi.weight * wj.weight;
                    c6_vq += ref_c6 * wi.d_q * wj.weight;
                    c6_vcn += ref_c6 * wi.d_cn * wj.weight;
                }
            }
            if c6_sum == 0.0 && c6_vq == 0.0 && c6_vcn == 0.0 {
                return Ok(());
            }

            for neighbor in in_range {
                let shifted = neighbor.delta;
                let r = neighbor.distance;
                let damp = d4_screened_damping(r, rdamp, params);
                let dispmat_scale =
                    -(params.base.s6 * damp.inv_reff6 + params.base.s8 * damp.inv_reff8);
                let d_dispmat_scale_dr = (6.0 * params.base.s6 * damp.inv_reff6 * damp.inv_reff
                    + 8.0 * params.base.s8 * damp.inv_reff8 * damp.inv_reff)
                    * damp.dreff_dr;
                energy += 0.5 * dispmat_scale * c6_sum;
                charge_potential[iat] += dispmat_scale * c6_vq;
                cn_adjoint[iat] += dispmat_scale * c6_vcn;
                let d_r = 0.5 * d_dispmat_scale_dr * c6_sum;
                let unit = scale(shifted, 1.0 / r);
                add_scaled(&mut gradient[iat], unit, d_r);
                add_scaled(&mut gradient[jat], unit, -d_r);
            }
            Ok(())
        })?;

        Ok(D4SRevPairwiseScfResult {
            energy,
            charge_potential,
            cn_adjoint,
            gradient,
        })
    }

    /// As [`ordered_pairs`], for the strain derivative.
    #[allow(clippy::too_many_arguments)]
    fn ordered_stress(
        atomic_numbers: &[u8],
        positions: &[[f64; 3]],
        charges: &[f64],
        coordination_numbers: &[f64],
        frequencies: &[f64],
        reference_tables: &[D4ElementReferenceTable],
        params: D4SRevParameters,
        images: &[crate::periodic::LatticeImage],
        cutoff: f64,
        cn_strain_derivatives: &[[[f64; 3]; 3]],
    ) -> Result<[[f64; 3]; 3]> {
        validate_d4srev_parameters(params)?;
        let nat = atomic_numbers.len();
        if positions.len() != nat
            || charges.len() != nat
            || coordination_numbers.len() != nat
            || cn_strain_derivatives.len() != nat
        {
            return Err(GxtbError::DimensionMismatch {
                context: "periodic D4S pairwise stress atom arrays".to_string(),
                expected: format!("{nat} atom values"),
                actual: format!(
                    "{} positions, {} charges, {} CN, {} CN-strain",
                    positions.len(),
                    charges.len(),
                    coordination_numbers.len(),
                    cn_strain_derivatives.len()
                ),
            });
        }
        let tables: Vec<&D4ElementReferenceTable> = atomic_numbers
            .iter()
            .map(|&atomic_number| {
                reference_tables
                    .iter()
                    .find(|table| table.atomic_number == atomic_number)
                    .ok_or_else(|| {
                        GxtbError::MissingParameter(format!("D4 reference table for Z={atomic_number}"))
                    })
            })
            .collect::<Result<_>>()?;

        const GWCUT: f64 = 1.0e-7;
        let mut virial = [[0.0; 3]; 3];
        let mut cn_adjoint = vec![0.0; nat];
        for iat in 0..nat {
            for jat in 0..nat {
                let r4r2_i = tables[iat]
                    .states
                    .first()
                    .map(|state| state.r4r2)
                    .unwrap_or(0.0);
                let r4r2_j = tables[jat]
                    .states
                    .first()
                    .map(|state| state.r4r2)
                    .unwrap_or(0.0);
                let rdamp = (3.0 * r4r2_i * r4r2_j).sqrt();
                let weights_i = d4srev_pairwise_reference_weights(
                    coordination_numbers[iat],
                    charges[iat],
                    tables[iat],
                    atomic_numbers[jat],
                );
                let weights_j = d4srev_pairwise_reference_weights(
                    coordination_numbers[jat],
                    charges[jat],
                    tables[jat],
                    atomic_numbers[iat],
                );
                let mut c6_sum = 0.0;
                let mut c6_vcn = 0.0;
                for (iref, state_i) in tables[iat].states.iter().enumerate() {
                    for (jref, state_j) in tables[jat].states.iter().enumerate() {
                        let wi = weights_i[iref];
                        let wj = weights_j[jref];
                        if wi.weight.abs() * wj.weight.abs() < GWCUT {
                            continue;
                        }
                        let ref_c6 = d4_dynamic_polarizability_integral(
                            frequencies,
                            &state_i.polarizability,
                            &state_j.polarizability,
                        )?;
                        c6_sum += ref_c6 * wi.weight * wj.weight;
                        c6_vcn += ref_c6 * wi.d_cn * wj.weight;
                    }
                }
                if c6_sum == 0.0 && c6_vcn == 0.0 {
                    continue;
                }
                let rij = [
                    positions[iat][0] - positions[jat][0],
                    positions[iat][1] - positions[jat][1],
                    positions[iat][2] - positions[jat][2],
                ];
                for image in images {
                    if iat == jat && image.is_home() {
                        continue;
                    }
                    let t = image.translation;
                    let shifted = [rij[0] + t[0], rij[1] + t[1], rij[2] + t[2]];
                    let r = norm(shifted);
                    if r <= 1.0e-14 || r > cutoff {
                        continue;
                    }
                    let damp = d4_screened_damping(r, rdamp, params);
                    let d_dispmat_scale_dr = (6.0 * params.base.s6 * damp.inv_reff6 * damp.inv_reff
                        + 8.0 * params.base.s8 * damp.inv_reff8 * damp.inv_reff)
                        * damp.dreff_dr;
                    let dispmat_scale =
                        -(params.base.s6 * damp.inv_reff6 + params.base.s8 * damp.inv_reff8);
                    cn_adjoint[iat] += dispmat_scale * c6_vcn;
                    let d_r = 0.5 * d_dispmat_scale_dr * c6_sum;
                    let scale = d_r / r;
                    for (a, row) in virial.iter_mut().enumerate() {
                        for (b, cell) in row.iter_mut().enumerate() {
                            *cell += scale * shifted[a] * shifted[b];
                        }
                    }
                }
            }
        }
        // CN strain chain: W_αβ += Σ_i (∂E/∂CN_i) · dCN_i/dε_αβ.
        for iat in 0..nat {
            let chain = cn_adjoint[iat];
            if chain == 0.0 {
                continue;
            }
            for (a, row) in virial.iter_mut().enumerate() {
                for (b, cell) in row.iter_mut().enumerate() {
                    *cell += chain * cn_strain_derivatives[iat][a][b];
                }
            }
        }
        Ok(virial)
    }

    struct Case {
        numbers: Vec<u8>,
        positions: Vec<[f64; 3]>,
        charges: Vec<f64>,
        cn: Vec<f64>,
        strain: Vec<[[f64; 3]; 3]>,
    }

    fn case(nat: usize) -> Case {
        let positions = [
            [0.1, -0.2, 0.3],
            [2.9, 1.7, 2.2],
            [-9.4, 14.6, 3.4],
            [1.9, 3.7, -2.8],
        ];
        let numbers = [8, 1, 17, 8];
        Case {
            numbers: numbers[..nat].to_vec(),
            positions: positions[..nat].to_vec(),
            charges: [-0.55, 0.3, -0.2, 0.45][..nat].to_vec(),
            cn: [1.85, 0.95, 0.4, 2.6][..nat].to_vec(),
            strain: (0..nat)
                .map(|a| {
                    std::array::from_fn(|b| std::array::from_fn(|c| 0.1 * ((a + 2 * b * c + c) as f64).sin()))
                })
                .collect(),
        }
    }

    fn close(what: &str, new: &[f64], old: &[f64]) {
        assert_eq!(new.len(), old.len());
        let scale = old.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
        assert!(scale > 1.0e-9, "{what}: nothing to compare");
        for (slot, (a, b)) in new.iter().zip(old).enumerate() {
            assert!((a - b).abs() <= 1.0e-13 * scale, "{what} slot {slot}: {a:e} against {b:e}");
        }
    }

    #[test]
    fn the_sums_match_the_ordered_image_loop() {
        let store = crate::parameters::ParameterStore::from_path("data/parameters").unwrap();
        let view = store.gxtb();
        let tables = crate::integrals::build_d4_reference_tables(&view).unwrap();
        let frequencies = store.float_array("freq").unwrap().to_vec();
        let params = view.d4srev_parameters().unwrap();
        let skew = [[5.1, 0.3, -0.4], [1.2, 6.7, 0.2], [-0.6, 0.9, 8.3]];
        for mask in [[true; 3], [true, true, false], [false, false, true]] {
            let lattice = Lattice::with_periodicity(skew, Periodicity::new(mask).unwrap()).unwrap();
            for cutoff in [9.0, 25.0] {
                let images: Vec<LatticeImage> = lattice_translations_within(&lattice, cutoff, 6.0).unwrap();
                for nat in 1..=4 {
                    let Case { numbers, positions, charges, cn, strain } = case(nat);
                    let label = format!("{mask:?} cutoff {cutoff}, {nat} atoms");
                    let new = d4srev_pairwise_scf_energy_potential_images(
                        &numbers, &positions, &charges, &cn, &frequencies, &tables, params, &images, cutoff,
                    )
                    .unwrap();
                    let old = ordered_pairs(
                        &numbers, &positions, &charges, &cn, &frequencies, &tables, params, &images, cutoff,
                    )
                    .unwrap();
                    close(&format!("energy {label}"), &[new.energy], &[old.energy]);
                    close(&format!("dE/dq {label}"), &new.charge_potential, &old.charge_potential);
                    close(&format!("dE/dCN {label}"), &new.cn_adjoint, &old.cn_adjoint);
                    let flat = |g: &[[f64; 3]]| g.iter().flatten().copied().collect::<Vec<_>>();
                    if nat == 1 {
                        assert_eq!(new.gradient, [[0.0; 3]]);
                    } else {
                        close(&format!("gradient {label}"), &flat(&new.gradient), &flat(&old.gradient));
                    }
                    let new = d4srev_pairwise_stress_images(
                        &numbers, &positions, &charges, &cn, &frequencies, &tables, params, &images, cutoff, &strain,
                    )
                    .unwrap();
                    let old = ordered_stress(
                        &numbers, &positions, &charges, &cn, &frequencies, &tables, params, &images, cutoff, &strain,
                    )
                    .unwrap();
                    close(&format!("virial {label}"), &flat(&new), &flat(&old));
                }
            }
        }
    }

    #[test]
    fn serves_rejects_each_changed_input() {
        let store = crate::parameters::ParameterStore::from_path("data/parameters").unwrap();
        let view = store.gxtb();
        let reference = crate::integrals::build_d4_reference_tables(&view).unwrap();
        let params = view.d4srev_parameters().unwrap();
        let Case { numbers, positions, .. } = case(3);
        let tables = atom_tables(&numbers, &reference).unwrap();
        let sums = D4PairImageSums::new(&positions, &tables, params, &crate::periodic::HOME_IMAGE, 20.0).unwrap();
        assert!(sums.serves(&positions, &tables, params));
        let mut moved = positions.clone();
        moved[2][1] += 1.0e-12;
        assert!(!sums.serves(&moved, &tables, params));
        let other = atom_tables(&[8, 1, 9], &reference).unwrap();
        assert!(!sums.serves(&positions, &other, params));
        let mut changed = params;
        changed.a4 *= 1.1;
        assert!(!sums.serves(&positions, &tables, changed));
    }
}
