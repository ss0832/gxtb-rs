// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Self-consistent (charge-dependent) two-body revD4 energy/potential/gradient.

use super::*;

pub fn d4srev_xtb_scf_energy_potential(
    atomic_numbers: &[u8],
    positions: &[[f64; 3]],
    charges: &[f64],
    coordination_numbers: &[f64],
    frequencies: &[f64],
    reference_tables: &[D4ElementReferenceTable],
    params: D4SRevParameters,
) -> Result<D4SRevPairwiseScfResult> {
    validate_d4srev_parameters(params)?;
    let nat = atomic_numbers.len();
    if positions.len() != nat || charges.len() != nat || coordination_numbers.len() != nat {
        return Err(GxtbError::DimensionMismatch {
            context: "D4S xTB SCF atom arrays".to_string(),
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
    for table in &tables {
        for state in &table.states {
            if state.polarizability.len() != frequencies.len() {
                return Err(GxtbError::DimensionMismatch {
                    context: "D4S xTB SCF reference polarizability grid".to_string(),
                    expected: format!("{} frequency-grid values", frequencies.len()),
                    actual: format!("{} polarizability values", state.polarizability.len()),
                });
            }
        }
    }

    let weights: Vec<Vec<D4ReferenceWeight>> = tables
        .iter()
        .zip(coordination_numbers.iter())
        .map(|(&table, &cn)| d4srev_xtb_neutral_cn_weights(cn, table, 6.0))
        .collect();
    let zeta: Vec<Vec<(f64, f64)>> = tables
        .iter()
        .zip(charges.iter())
        .map(|(&table, &q)| d4srev_xtb_charge_zeta(q, table))
        .collect();

    const GWCUT: f64 = 1.0e-7;
    const RTHR: f64 = 72.0;

    let mut energy = 0.0;
    let mut charge_potential = vec![0.0; nat];
    let mut cn_adjoint = vec![0.0; nat];
    let mut gradient = vec![[0.0; 3]; nat];
    for iat in 0..nat {
        for jat in (iat + 1)..nat {
            let rij = [
                positions[jat][0] - positions[iat][0],
                positions[jat][1] - positions[iat][1],
                positions[jat][2] - positions[iat][2],
            ];
            let r2 = rij[0] * rij[0] + rij[1] * rij[1] + rij[2] * rij[2];
            if r2 > RTHR * RTHR || r2 <= 1.0e-28 {
                continue;
            }
            let r4r2ij = 3.0
                * tables[iat]
                    .states
                    .first()
                    .map(|state| state.r4r2)
                    .unwrap_or(0.0)
                * tables[jat]
                    .states
                    .first()
                    .map(|state| state.r4r2)
                    .unwrap_or(0.0);
            let cutoff = params.base.a1 * r4r2ij.sqrt() + params.base.a2;
            let oor6 = 1.0 / (r2.powi(3) + cutoff.powi(6));
            let oor8 = 1.0 / (r2.powi(4) + cutoff.powi(8));
            let pair_scale = -(params.base.s6 * oor6 + params.base.s8 * r4r2ij * oor8);
            let r = r2.sqrt();
            let d_oor6_dr = -6.0 * r * r2.powi(2) * oor6 * oor6;
            let d_oor8_dr = -8.0 * r * r2.powi(3) * oor8 * oor8;
            let d_pair_scale_dr =
                -(params.base.s6 * d_oor6_dr + params.base.s8 * r4r2ij * d_oor8_dr);

            for (iref, state_i) in tables[iat].states.iter().enumerate() {
                let wi = weights[iat][iref].weight;
                if wi < GWCUT {
                    continue;
                }
                for (jref, state_j) in tables[jat].states.iter().enumerate() {
                    let wj = weights[jat][jref].weight;
                    let gwgw = wi * wj;
                    if wj < GWCUT || gwgw < GWCUT {
                        continue;
                    }
                    let ref_c6 = d4_dynamic_polarizability_integral(
                        frequencies,
                        &state_i.polarizability,
                        &state_j.polarizability,
                    )?;
                    let wdispmat = gwgw * pair_scale * ref_c6;
                    let (zi, dzi) = zeta[iat][iref];
                    let (zj, dzj) = zeta[jat][jref];
                    energy += wdispmat * zi * zj;
                    let d_r = gwgw * d_pair_scale_dr * ref_c6 * zi * zj;
                    let unit = scale(rij, 1.0 / r);
                    add_scaled(&mut gradient[iat], unit, -d_r);
                    add_scaled(&mut gradient[jat], unit, d_r);
                    charge_potential[iat] += wdispmat * dzi * zj;
                    charge_potential[jat] += wdispmat * zi * dzj;
                    cn_adjoint[iat] += weights[iat][iref].d_cn * wj * pair_scale * ref_c6 * zi * zj;
                    cn_adjoint[jat] += wi * weights[jat][jref].d_cn * pair_scale * ref_c6 * zi * zj;
                }
            }
        }
    }

    Ok(D4SRevPairwiseScfResult {
        energy,
        charge_potential,
        cn_adjoint,
        gradient,
    })
}

pub fn d4_xtb_two_body_dispersion_energy_gradient(
    atomic_numbers: &[u8],
    positions: &[[f64; 3]],
    charges: &[f64],
    coordination_numbers: &[f64],
    charge_derivatives: &[Vec<[f64; 3]>],
    coordination_derivatives: &[Vec<[f64; 3]>],
    frequencies: &[f64],
    reference_tables: &[D4ElementReferenceTable],
    params: D4SRevParameters,
) -> Result<D4XtbTwoBodyDispersionResult> {
    validate_d4srev_parameters(params)?;
    let nat = atomic_numbers.len();
    if positions.len() != nat || charges.len() != nat || coordination_numbers.len() != nat {
        return Err(GxtbError::DimensionMismatch {
            context: "D4 xTB two-body dispersion atom arrays".to_string(),
            expected: format!("{nat} atom values"),
            actual: format!(
                "{} positions, {} charges, {} CN values",
                positions.len(),
                charges.len(),
                coordination_numbers.len()
            ),
        });
    }
    validate_cn_derivatives(nat, coordination_derivatives)?;
    validate_cn_derivatives(nat, charge_derivatives)?;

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
    for table in &tables {
        for state in &table.states {
            if state.polarizability.len() != frequencies.len() {
                return Err(GxtbError::DimensionMismatch {
                    context: "D4 xTB two-body reference polarizability grid".to_string(),
                    expected: format!("{} frequency-grid values", frequencies.len()),
                    actual: format!("{} polarizability values", state.polarizability.len()),
                });
            }
        }
    }

    let weights: Vec<Vec<D4ReferenceWeight>> = tables
        .iter()
        .zip(coordination_numbers.iter())
        .map(|(&table, &cn)| d4srev_xtb_neutral_cn_weights(cn, table, 6.0))
        .collect();
    let zeta: Vec<Vec<(f64, f64)>> = tables
        .iter()
        .zip(charges.iter())
        .map(|(&table, &q)| d4srev_xtb_charge_zeta(q, table))
        .collect();

    const GWCUT: f64 = 1.0e-7;
    const RTHR: f64 = 60.0;

    let mut energy = 0.0;
    let mut charge_potential = vec![0.0; nat];
    let mut cn_adjoint = vec![0.0; nat];
    let mut gradient = vec![[0.0; 3]; nat];

    for iat in 0..nat {
        for jat in (iat + 1)..nat {
            let rij = [
                positions[iat][0] - positions[jat][0],
                positions[iat][1] - positions[jat][1],
                positions[iat][2] - positions[jat][2],
            ];
            let r2 = rij[0] * rij[0] + rij[1] * rij[1] + rij[2] * rij[2];
            if r2 > RTHR * RTHR || r2 <= 1.0e-28 {
                continue;
            }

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
            let r4r2ij = 3.0 * r4r2_i * r4r2_j;
            let r0 = params.base.a1 * r4r2ij.sqrt() + params.base.a2;
            let t6 = 1.0 / (r2.powi(3) + r0.powi(6));
            let t8 = 1.0 / (r2.powi(4) + r0.powi(8));
            let d6 = -6.0 * r2.powi(2) * t6.powi(2);
            let d8 = -8.0 * r2.powi(3) * t8.powi(2);
            let disp = params.base.s6 * t6 + params.base.s8 * r4r2ij * t8;
            let ddisp = params.base.s6 * d6 + params.base.s8 * r4r2ij * d8;

            let mut c6 = 0.0;
            let mut dc6_dq_i = 0.0;
            let mut dc6_dq_j = 0.0;
            let mut dc6_dcn_i = 0.0;
            let mut dc6_dcn_j = 0.0;
            for (iref, state_i) in tables[iat].states.iter().enumerate() {
                let wi = weights[iat][iref];
                let (zi, dzi) = zeta[iat][iref];
                let zetawi = wi.weight * zi;
                if zetawi.abs() < GWCUT {
                    continue;
                }
                for (jref, state_j) in tables[jat].states.iter().enumerate() {
                    let wj = weights[jat][jref];
                    let (zj, dzj) = zeta[jat][jref];
                    let zetawj = wj.weight * zj;
                    let gwgw = zetawi * zetawj;
                    if zetawj.abs() < GWCUT || gwgw.abs() < GWCUT {
                        continue;
                    }
                    let ref_c6 = d4_dynamic_polarizability_integral(
                        frequencies,
                        &state_i.polarizability,
                        &state_j.polarizability,
                    )?;
                    c6 += ref_c6 * gwgw;
                    dc6_dq_i += ref_c6 * wi.weight * dzi * zetawj;
                    dc6_dq_j += ref_c6 * zetawi * wj.weight * dzj;
                    dc6_dcn_i += ref_c6 * wi.d_cn * zi * zetawj;
                    dc6_dcn_j += ref_c6 * zetawi * wj.d_cn * zj;
                }
            }

            energy -= c6 * disp;
            let dgradient = -c6 * ddisp;
            for axis in 0..3 {
                let value = dgradient * rij[axis];
                gradient[iat][axis] += value;
                gradient[jat][axis] -= value;
            }
            charge_potential[iat] -= dc6_dq_i * disp;
            charge_potential[jat] -= dc6_dq_j * disp;
            cn_adjoint[iat] -= dc6_dcn_i * disp;
            cn_adjoint[jat] -= dc6_dcn_j * disp;
        }
    }

    add_cn_backprop(&mut gradient, &cn_adjoint, coordination_derivatives)?;
    add_cn_backprop(&mut gradient, &charge_potential, charge_derivatives)?;

    Ok(D4XtbTwoBodyDispersionResult {
        energy,
        charge_potential,
        cn_adjoint,
        gradient,
    })
}

pub fn d4srev_pairwise_scf_energy_potential(
    atomic_numbers: &[u8],
    positions: &[[f64; 3]],
    charges: &[f64],
    coordination_numbers: &[f64],
    frequencies: &[f64],
    reference_tables: &[D4ElementReferenceTable],
    params: D4SRevParameters,
) -> Result<D4SRevPairwiseScfResult> {
    validate_d4srev_parameters(params)?;
    let nat = atomic_numbers.len();
    if positions.len() != nat || charges.len() != nat || coordination_numbers.len() != nat {
        return Err(GxtbError::DimensionMismatch {
            context: "D4S pairwise SCF atom arrays".to_string(),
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
    // design §12 (neighbour lists): the ordered `(iat, jat)` pairs come from the molecular cell
    // list, in the same order the double loop produced them (bit-identical).
    // The cutoff is INFINITE here — this molecular route deliberately applies
    // none (the `1/r⁶` tail is kept in full; `frozen_d4two_molecular` records
    // that), so the grid degenerates to one cell and the enumeration is the
    // full `N(N−1)`. Routing it through the list is what makes the cutoff a
    // one-line change if the model ever gains one; it is not a saving today.
    let neighbors = crate::periodic::PairNeighborList::molecular(
        positions,
        f64::INFINITY,
        crate::periodic::PairOrder::FullOrdered,
    )?;
    neighbors.for_each_pair(|iat, jat, in_range| {
        for neighbor in in_range {
            let rij = neighbor.delta;
            let r = neighbor.distance;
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
            let damp = d4_screened_damping(r, rdamp, params);
            let dispmat_scale =
                -(params.base.s6 * damp.inv_reff6 + params.base.s8 * damp.inv_reff8);
            let d_dispmat_scale_dr = (6.0 * params.base.s6 * damp.inv_reff6 * damp.inv_reff
                + 8.0 * params.base.s8 * damp.inv_reff8 * damp.inv_reff)
                * damp.dreff_dr;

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
            let mut diag_pair_energy = 0.0;
            let mut diag_pair_vq = 0.0;
            let mut diag_pair_vcn = 0.0;
            let diag_dump = crate::diagnostics::flag("DIAG_DUMP_D4_PAIRWISE");
            let diag_refs = crate::diagnostics::flag("DIAG_DUMP_D4_PAIRWISE_REFS");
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
                    let dispmat = dispmat_scale * ref_c6;
                    let e_term = 0.5 * dispmat * wi.weight * wj.weight;
                    let vq_term = dispmat * wi.d_q * wj.weight;
                    let vcn_term = dispmat * wi.d_cn * wj.weight;
                    let d_r = 0.5 * d_dispmat_scale_dr * ref_c6 * wi.weight * wj.weight;
                    let unit = scale(rij, 1.0 / r);
                    add_scaled(&mut gradient[iat], unit, d_r);
                    add_scaled(&mut gradient[jat], unit, -d_r);
                    energy += e_term;
                    charge_potential[iat] += vq_term;
                    cn_adjoint[iat] += vcn_term;
                    if diag_dump {
                        diag_pair_energy += e_term;
                        diag_pair_vq += vq_term;
                        diag_pair_vcn += vcn_term;
                    }
                    if diag_refs {
                        eprintln!(
                            "D4_PAIR_REF i={} j={} iref={} jref={} c6={:.12e} wi={:.12e} wj={:.12e} dqi={:.12e} dcni={:.12e} w={:.12e} e={:.12e} vq={:.12e} vcn={:.12e}",
                            iat + 1,
                            jat + 1,
                            iref + 1,
                            jref + 1,
                            ref_c6,
                            wi.weight,
                            wj.weight,
                            wi.d_q,
                            wi.d_cn,
                            dispmat,
                            e_term,
                            vq_term,
                            vcn_term
                        );
                    }
                }
            }
            if diag_dump {
                eprintln!(
                    "D4_PAIRWISE i={} j={} r={:.12e} scale={:.12e} e={:.12e} vq={:.12e} vcn={:.12e}",
                    iat + 1,
                    jat + 1,
                    r,
                    dispmat_scale,
                    diag_pair_energy,
                    diag_pair_vq,
                    diag_pair_vcn
                );
            }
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

/// Periodic image-summed variant of [`d4srev_pairwise_scf_energy_potential`]:
/// ordered pairs with weight ½, self-images included, `images` within `cutoff`
/// of the pair separation. The geometry sums and the reduction over the
/// reference states are those of [`super::pair_images`].
#[allow(clippy::too_many_arguments)]
pub fn d4srev_pairwise_scf_energy_potential_images(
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
    let tables = super::pair_images::atom_tables(atomic_numbers, reference_tables)?;
    super::pair_images::D4PairImageSums::new(positions, &tables, params, images, cutoff)?
        .energy_potential(&tables, charges, coordination_numbers, frequencies)
}

/// Analytic STRESS virial of the periodic D4 2-body dispersion — the direct
/// geometric part (strain sibling of the radial force scatter in
/// [`d4srev_pairwise_scf_energy_potential_images`]) plus the `CN` chain
/// `Σ_i (∂E/∂CN_i) · dCN_i/dε` (`cn_strain_derivatives[i]` from
/// `coordination::periodic_coordination_strain_derivatives`). The charge
/// channel stays VARIATIONAL (fed to the SCF), exactly as it is excluded from
/// the geometric gradient. Self-images (`iat==jat`, `T≠0`) contribute to the
/// direct virial (`s⊗s` even in `T`). Returns `W_αβ`; caller forms `σ = W/V`.
#[allow(clippy::too_many_arguments)]
pub fn d4srev_pairwise_stress_images(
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
    let nat = atomic_numbers.len();
    if cn_strain_derivatives.len() != nat {
        return Err(GxtbError::DimensionMismatch {
            context: "periodic D4S pairwise stress atom arrays".to_string(),
            expected: format!("{nat} CN-strain values"),
            actual: format!("{} CN-strain values", cn_strain_derivatives.len()),
        });
    }
    let tables = super::pair_images::atom_tables(atomic_numbers, reference_tables)?;
    super::pair_images::D4PairImageSums::new(positions, &tables, params, images, cutoff)?.virial(
        &tables,
        charges,
        coordination_numbers,
        frequencies,
        cn_strain_derivatives,
    )
}
